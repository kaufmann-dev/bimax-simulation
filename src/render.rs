//! Shared onscreen/offscreen `wgpu` mesh & gizmo renderer with parallel terrain-orbit camera.

use std::collections::HashSet;

use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3, Mat4, Vec4};
use image::RgbaImage;
use wgpu::util::DeviceExt;

use crate::{
    error::{JawShiftError, Result},
    surfaces::Mesh,
};

pub const VIEW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_projection: [[f32; 4]; 4],
    eye: [f32; 4],
    camera_right: [f32; 4],
    camera_up: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ObjectUniform {
    model: [[f32; 4]; 4],
    normal_matrix: [[f32; 4]; 4],
    color_alpha: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MeshVertex {
    position: [f32; 3],
    normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GizmoVertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
}

/// Orthographic camera with upright terrain-style orbit in physical LPS mm.
#[derive(Clone, Copy, Debug)]
pub struct Camera3d {
    pub focal: DVec3,
    pub eye: DVec3,
    pub up: DVec3,
    /// Half-height of the orthographic frustum in millimetres.
    pub parallel_scale: f64,
}

impl Default for Camera3d {
    fn default() -> Self {
        Self {
            focal: DVec3::ZERO,
            eye: DVec3::new(200.0, 0.0, 0.0),
            up: DVec3::Z,
            parallel_scale: 120.0,
        }
    }
}

impl Camera3d {
    pub fn from_view(
        focal: DVec3,
        from_direction: DVec3,
        view_up: DVec3,
        parallel_scale: f64,
        distance: f64,
    ) -> Self {
        let dir = from_direction.normalize_or_zero();
        let dir = if dir.length_squared() < 0.5 {
            DVec3::X
        } else {
            dir
        };
        let eye = focal + dir * distance.max(10.0);
        let forward = (focal - eye).normalize();
        let mut right = forward.cross(view_up);
        if right.length_squared() < 1e-10 {
            let fallback = if forward.z.abs() < 0.9 {
                DVec3::Z
            } else {
                DVec3::Y
            };
            right = forward.cross(fallback);
        }
        right = right.normalize();
        let up = right.cross(forward).normalize();
        Self {
            focal,
            eye,
            up,
            parallel_scale: parallel_scale.max(1.0),
        }
    }

    pub fn basis(&self) -> (DVec3, DVec3, DVec3) {
        let forward = (self.focal - self.eye).normalize_or_zero();
        let right = forward.cross(self.up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        (right, up, forward)
    }

    /// Terrain-style orbit preserving anatomical `locked_up` without accumulating roll.
    pub fn orbit(&mut self, dx_rad: f64, dy_rad: f64, locked_up: DVec3) {
        let up_axis = locked_up.normalize_or_zero();
        let up_axis = if up_axis.length_squared() < 0.5 {
            DVec3::Z
        } else {
            up_axis
        };
        let offset = self.eye - self.focal;
        let dist = offset.length().max(1.0);
        let dir = offset / dist;

        // Azimuth around locked_up
        let yaw_q = glam::DQuat::from_axis_angle(up_axis, -dx_rad);
        let dir = yaw_q * dir;

        // Elevation clamped away from poles to keep upright orientation well-defined
        let current_elev = dir.dot(up_axis).clamp(-1.0, 1.0).asin();
        let max_elev = 88.0_f64.to_radians();
        let next_elev = (current_elev + dy_rad).clamp(-max_elev, max_elev);
        let horiz = (dir - up_axis * dir.dot(up_axis)).normalize_or_zero();
        let horiz = if horiz.length_squared() < 0.5 {
            let (right, _, _) = self.basis();
            right.cross(up_axis).normalize()
        } else {
            horiz
        };
        let new_dir = (horiz * next_elev.cos() + up_axis * next_elev.sin()).normalize();
        self.eye = self.focal + new_dir * dist;
        let forward = -new_dir;
        let right = forward.cross(up_axis).normalize();
        self.up = right.cross(forward).normalize();
    }

    pub fn pan(&mut self, dx_px: f64, dy_px: f64, height_px: f64) {
        let mm_per_px = 2.0 * self.parallel_scale / height_px.max(1.0);
        let (right, up, _) = self.basis();
        let delta = -right * (dx_px * mm_per_px) + up * (dy_px * mm_per_px);
        self.focal += delta;
        self.eye += delta;
    }

    pub fn zoom(&mut self, factor: f64) {
        self.parallel_scale = (self.parallel_scale / factor).clamp(0.5, 4000.0);
    }

    pub fn view_projection(&self, width: f64, height: f64, near: f64, far: f64) -> DMat4 {
        let aspect = width.max(1.0) / height.max(1.0);
        let half_h = self.parallel_scale;
        let half_w = half_h * aspect;
        let (right, up, forward) = self.basis();
        let view = DMat4::from_cols(
            glam::DVec4::new(right.x, up.x, -forward.x, 0.0),
            glam::DVec4::new(right.y, up.y, -forward.y, 0.0),
            glam::DVec4::new(right.z, up.z, -forward.z, 0.0),
            glam::DVec4::new(
                -right.dot(self.eye),
                -up.dot(self.eye),
                forward.dot(self.eye),
                1.0,
            ),
        );
        // Right-handed orthographic projection mapping z in [-far, -near] to wgpu NDC [0, 1].
        let inv_w = 1.0 / half_w.max(1e-6);
        let inv_h = 1.0 / half_h.max(1e-6);
        let inv_d = 1.0 / (far - near).max(1e-6);
        let proj = DMat4::from_cols(
            glam::DVec4::new(inv_w, 0.0, 0.0, 0.0),
            glam::DVec4::new(0.0, inv_h, 0.0, 0.0),
            glam::DVec4::new(0.0, 0.0, -inv_d, 0.0),
            glam::DVec4::new(0.0, 0.0, -near * inv_d, 1.0),
        );
        proj * view
    }

    /// World-LPS orthographic ray for top-left normalized coordinates `(u, v) in [0, 1]^2`.
    pub fn ray_for_normalized(&self, u: f64, v: f64, width: f64, height: f64) -> (DVec3, DVec3) {
        let aspect = width.max(1.0) / height.max(1.0);
        let half_h = self.parallel_scale;
        let half_w = half_h * aspect;
        let ndc_x = 2.0 * u - 1.0;
        let ndc_y = 1.0 - 2.0 * v;
        let (right, up, forward) = self.basis();
        let origin = self.eye + right * (ndc_x * half_w) + up * (ndc_y * half_h);
        (origin, forward)
    }

    /// Projects a world-LPS point to top-left normalized viewport coordinates `(u, v)`.
    pub fn project_normalized(&self, point: DVec3, width: f64, height: f64) -> Option<[f32; 2]> {
        let aspect = width.max(1.0) / height.max(1.0);
        let half_h = self.parallel_scale;
        let half_w = half_h * aspect;
        let (right, up, _) = self.basis();
        let rel = point - self.focal;
        let ndc_x = rel.dot(right) / half_w;
        let ndc_y = rel.dot(up) / half_h;
        if !ndc_x.is_finite() || !ndc_y.is_finite() {
            return None;
        }
        Some([((ndc_x + 1.0) * 0.5) as f32, ((1.0 - ndc_y) * 0.5) as f32])
    }
}

pub struct GpuMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    wire_index_buffer: Option<wgpu::Buffer>,
    wire_index_count: u32,
}

pub struct DrawCall<'a> {
    pub mesh: &'a GpuMesh,
    pub model: DMat4,
    pub color: [f32; 3],
    pub alpha: f32,
    pub wireframe: bool,
}

pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    solid_pipeline: wgpu::RenderPipeline,
    wire_pipeline: wgpu::RenderPipeline,
    gizmo_tri_pipeline: wgpu::RenderPipeline,
    gizmo_line_pipeline: wgpu::RenderPipeline,
    object_bgl: wgpu::BindGroupLayout,
    camera_buffer: wgpu::Buffer,
    camera_bg: wgpu::BindGroup,
}

impl Renderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jawshift camera bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let object_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jawshift object bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jawshift mesh layout"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&object_bgl)],
            immediate_size: 0,
        });

        let gizmo_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jawshift gizmo layout"),
            bind_group_layouts: &[Some(&camera_bgl)],
            immediate_size: 0,
        });

        let mesh_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jawshift mesh shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/mesh.wgsl").into()),
        });

        let gizmo_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jawshift gizmo shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/gizmo.wgsl").into()),
        });

        let mesh_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<MeshVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        };

        let solid_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("jawshift solid pipeline"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &mesh_module,
                entry_point: Some("vs_mesh"),
                compilation_options: Default::default(),
                buffers: &[Some(mesh_vertex_layout.clone())],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &mesh_module,
                entry_point: Some("fs_solid"),
                compilation_options: Default::default(),
                targets: &[Some(VIEW_FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });

        let wire_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("jawshift wire pipeline"),
            layout: Some(&mesh_layout),
            vertex: wgpu::VertexState {
                module: &mesh_module,
                entry_point: Some("vs_mesh"),
                compilation_options: Default::default(),
                buffers: &[Some(mesh_vertex_layout)],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &mesh_module,
                entry_point: Some("fs_wire"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: VIEW_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let gizmo_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<GizmoVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let make_gizmo_pipeline = |label, topology| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&gizmo_layout),
                vertex: wgpu::VertexState {
                    module: &gizmo_module,
                    entry_point: Some("vs_gizmo"),
                    compilation_options: Default::default(),
                    buffers: &[Some(gizmo_vertex_layout.clone())],
                },
                primitive: wgpu::PrimitiveState {
                    topology,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &gizmo_module,
                    entry_point: Some("fs_gizmo"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: VIEW_FORMAT,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let gizmo_tri_pipeline =
            make_gizmo_pipeline("jawshift gizmo tri", wgpu::PrimitiveTopology::TriangleList);
        let gizmo_line_pipeline =
            make_gizmo_pipeline("jawshift gizmo line", wgpu::PrimitiveTopology::LineList);

        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("jawshift camera uniform"),
            size: size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jawshift camera bg"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        Self {
            device: device.clone(),
            queue: queue.clone(),
            solid_pipeline,
            wire_pipeline,
            gizmo_tri_pipeline,
            gizmo_line_pipeline,
            object_bgl,
            camera_buffer,
            camera_bg,
        }
    }

    /// Initializes a standalone headless `wgpu` device (GPU or Lavapipe software fallback).
    pub fn new_headless() -> Result<Self> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .or_else(|_| {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                ..Default::default()
            }))
        })
        .map_err(|e| {
            JawShiftError::render(format!(
                "No usable GPU or software graphics adapter found: {e}"
            ))
        })?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("JawShift headless"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| JawShiftError::render(format!("Could not initialize graphics device: {e}")))?;

        Ok(Self::new(&device, &queue))
    }

    pub fn create_targets(&self, width: u32, height: u32) -> (wgpu::Texture, wgpu::Texture) {
        let width = width.max(1);
        let height = height.max(1);
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let color = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("jawshift color target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: VIEW_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("jawshift depth target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        (color, depth)
    }

    pub fn upload_mesh(&self, mesh: &Mesh, build_wireframe: bool) -> GpuMesh {
        let vertices: Vec<MeshVertex> = mesh
            .vertices
            .iter()
            .zip(mesh.normals.iter())
            .map(|(&position, &normal)| MeshVertex { position, normal })
            .collect();
        let indices: Vec<u32> = mesh.faces.iter().flat_map(|f| *f).collect();

        let vertex_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("jawshift mesh vb"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let index_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("jawshift mesh ib"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            });

        let (wire_index_buffer, wire_index_count) = if build_wireframe {
            let mut edges = HashSet::with_capacity(mesh.faces.len() * 2);
            let mut wire = Vec::with_capacity(mesh.faces.len() * 3);
            for &f in &mesh.faces {
                for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                    let key = if a < b { (a, b) } else { (b, a) };
                    if edges.insert(key) {
                        wire.push(key.0);
                        wire.push(key.1);
                    }
                }
            }
            let buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("jawshift wire ib"),
                    contents: bytemuck::cast_slice(&wire),
                    usage: wgpu::BufferUsages::INDEX,
                });
            (Some(buf), wire.len() as u32)
        } else {
            (None, 0)
        };

        GpuMesh {
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            wire_index_buffer,
            wire_index_count,
        }
    }

    pub fn render(
        &self,
        color_target: &wgpu::Texture,
        depth_target: &wgpu::Texture,
        camera: &Camera3d,
        draws: &[DrawCall<'_>],
        gizmo_tris: &[GizmoVertex],
        gizmo_lines: &[GizmoVertex],
    ) {
        let width = f64::from(color_target.width().max(1));
        let height = f64::from(color_target.height().max(1));
        let dist = camera.eye.distance(camera.focal).max(1.0);
        let near = (dist - camera.parallel_scale * 6.0)
            .max(0.1)
            .min(dist * 0.05);
        let far = dist + camera.parallel_scale * 8.0 + 1000.0;

        let vp = camera.view_projection(width, height, near, far).as_mat4();
        let (right, up, _) = camera.basis();
        let cam_uniform = CameraUniform {
            view_projection: vp.to_cols_array_2d(),
            eye: [
                camera.eye.x as f32,
                camera.eye.y as f32,
                camera.eye.z as f32,
                1.0,
            ],
            camera_right: [right.x as f32, right.y as f32, right.z as f32, 0.0],
            camera_up: [up.x as f32, up.y as f32, up.z as f32, 0.0],
        };
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_uniform));

        // Pre-create per-draw uniform buffers & bind groups
        let object_bgs: Vec<wgpu::BindGroup> = draws
            .iter()
            .map(|draw| {
                let model: Mat4 = draw.model.as_mat4();
                let normal_mat = model.inverse().transpose();
                let obj = ObjectUniform {
                    model: model.to_cols_array_2d(),
                    normal_matrix: normal_mat.to_cols_array_2d(),
                    color_alpha: [draw.color[0], draw.color[1], draw.color[2], draw.alpha],
                };
                let buf = self
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("jawshift obj uniform"),
                        contents: bytemuck::bytes_of(&obj),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("jawshift obj bg"),
                    layout: &self.object_bgl,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buf.as_entire_binding(),
                    }],
                })
            })
            .collect();

        let gizmo_tri_buf = (!gizmo_tris.is_empty()).then(|| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("jawshift gizmo tris"),
                    contents: bytemuck::cast_slice(gizmo_tris),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });
        let gizmo_line_buf = (!gizmo_lines.is_empty()).then(|| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("jawshift gizmo lines"),
                    contents: bytemuck::cast_slice(gizmo_lines),
                    usage: wgpu::BufferUsages::VERTEX,
                })
        });

        let color_view = color_target.create_view(&Default::default());
        let depth_view = depth_target.create_view(&Default::default());
        let mut encoder = self.device.create_command_encoder(&Default::default());

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("jawshift 3d pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            // Pass A: solid meshes
            pass.set_pipeline(&self.solid_pipeline);
            pass.set_bind_group(0, &self.camera_bg, &[]);
            for (draw, bg) in draws.iter().zip(object_bgs.iter()) {
                if draw.wireframe || draw.mesh.index_count == 0 {
                    continue;
                }
                pass.set_bind_group(1, bg, &[]);
                pass.set_vertex_buffer(0, draw.mesh.vertex_buffer.slice(..));
                pass.set_index_buffer(draw.mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..draw.mesh.index_count, 0, 0..1);
            }

            // Pass B: wireframe baseline overlays
            pass.set_pipeline(&self.wire_pipeline);
            pass.set_bind_group(0, &self.camera_bg, &[]);
            for (draw, bg) in draws.iter().zip(object_bgs.iter()) {
                if !draw.wireframe {
                    continue;
                }
                if let Some(wb) = &draw.mesh.wire_index_buffer
                    && draw.mesh.wire_index_count > 0
                {
                    pass.set_bind_group(1, bg, &[]);
                    pass.set_vertex_buffer(0, draw.mesh.vertex_buffer.slice(..));
                    pass.set_index_buffer(wb.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..draw.mesh.wire_index_count, 0, 0..1);
                }
            }

            // Pass C: translucent cut-plane gizmo triangles & outline/arrow lines
            if let Some(buf) = &gizmo_tri_buf {
                pass.set_pipeline(&self.gizmo_tri_pipeline);
                pass.set_bind_group(0, &self.camera_bg, &[]);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..gizmo_tris.len() as u32, 0..1);
            }
            if let Some(buf) = &gizmo_line_buf {
                pass.set_pipeline(&self.gizmo_line_pipeline);
                pass.set_bind_group(0, &self.camera_bg, &[]);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..gizmo_lines.len() as u32, 0..1);
            }
        }

        self.queue.submit([encoder.finish()]);
    }

    /// Reads back an `Rgba8Unorm` render target texture into an `RgbaImage`.
    pub fn read_rgba(&self, texture: &wgpu::Texture) -> Result<RgbaImage> {
        let width = texture.width();
        let height = texture.height();
        let bytes_per_row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("jawshift readback"),
            size: u64::from(bytes_per_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        self.queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (tx, rx) = crossbeam_channel::bounded(1);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| JawShiftError::render(format!("GPU poll failed: {e}")))?;
        rx.recv()
            .map_err(|_| JawShiftError::render("GPU readback channel closed."))?
            .map_err(|e| JawShiftError::render(format!("GPU buffer map failed: {e}")))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| JawShiftError::render(format!("GPU buffer map range failed: {e}")))?;
        let row_bytes = (width * 4) as usize;
        let mut pixels = Vec::with_capacity(row_bytes * height as usize);
        for row in data.chunks(bytes_per_row as usize).take(height as usize) {
            pixels.extend_from_slice(&row[..row_bytes]);
        }
        drop(data);
        buffer.unmap();
        RgbaImage::from_raw(width, height, pixels)
            .ok_or_else(|| JawShiftError::render("Could not assemble rendered RGBA image."))
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }
}

/// Keeps `Vec4` usage available if callers inspect camera frustums.
pub fn transform_box(mat: DMat4, low: DVec3, high: DVec3) -> (DVec3, DVec3) {
    let mut out_low = DVec3::splat(f64::INFINITY);
    let mut out_high = DVec3::splat(f64::NEG_INFINITY);
    for &x in &[low.x, high.x] {
        for &y in &[low.y, high.y] {
            for &z in &[low.z, high.z] {
                let p = mat.transform_point3(DVec3::new(x, y, z));
                out_low = out_low.min(p);
                out_high = out_high.max(p);
            }
        }
    }
    let _ = Vec4::ZERO;
    (out_low, out_high)
}
