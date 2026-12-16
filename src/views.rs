//! Linked axial/coronal/sagittal slice editors and embedded 3D `wgpu` fragment viewer with cut-plane gizmo.

use std::{
    collections::{BTreeMap, HashSet},
    sync::Arc,
};

use egui::{
    Align2, Color32, ColorImage, CornerRadius, FontId, Key, Painter, PointerButton, Pos2, Rect,
    RichText, Sense, Stroke, StrokeKind, TextureHandle, TextureId, TextureOptions, Ui, pos2, vec2,
};
use glam::{DMat4, DVec3};
use rayon::prelude::*;

use crate::{
    bvh::{Bvh, pick_scene},
    geometry::Geometry,
    model::{Document, anatomy_color, fragment_color},
    render::{Camera3d, DrawCall, GizmoVertex, GpuMesh, Renderer},
    scene::{export_direction, sample_voxel},
    surfaces::Mesh,
    theme,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceTool {
    Navigate,
    Pick,
    Seed,
    Unseed,
    Paint,
    Erase,
    Barrier,
    Unbarrier,
    Polygon,
    Component,
}

impl SliceTool {
    pub const ALL_SEPARATE: [(Self, &'static str); 9] = [
        (Self::Navigate, "Navigate / pick"),
        (Self::Seed, "Paint seeds"),
        (Self::Paint, "Paint assignments"),
        (Self::Erase, "Erase assignments"),
        (Self::Barrier, "Separation barrier"),
        (Self::Unbarrier, "Remove barrier"),
        (Self::Unseed, "Remove seeds"),
        (Self::Polygon, "Polygon assignment"),
        (Self::Component, "Assign connected piece"),
    ];

    pub fn is_brush(self) -> bool {
        matches!(
            self,
            Self::Seed | Self::Unseed | Self::Paint | Self::Erase | Self::Barrier | Self::Unbarrier
        )
    }

    pub fn can_pick_3d(self) -> bool {
        matches!(
            self,
            Self::Pick | Self::Seed | Self::Paint | Self::Component
        )
    }
}

#[derive(Clone, Debug)]
pub enum ViewEvent {
    PointPicked {
        world_lps: [f64; 3],
        fragment: Option<u8>,
    },
    StrokeFinished {
        tool: SliceTool,
        label: u8,
        indices: Vec<u32>,
    },
    PlaneChanged {
        origin_lps: [f64; 3],
        normal_lps: [f64; 3],
    },
}

struct OrientationSpec {
    title: &'static str,
    axis: usize,
    u: DVec3,
    v: DVec3,
    left: &'static str,
    right: &'static str,
    top: &'static str,
    bottom: &'static str,
}

const ORIENTATIONS: [OrientationSpec; 3] = [
    OrientationSpec {
        title: "Axial",
        axis: 2,
        u: DVec3::new(1.0, 0.0, 0.0),
        v: DVec3::new(0.0, 1.0, 0.0),
        left: "R",
        right: "L",
        top: "A",
        bottom: "P",
    },
    OrientationSpec {
        title: "Coronal",
        axis: 1,
        u: DVec3::new(1.0, 0.0, 0.0),
        v: DVec3::new(0.0, 0.0, -1.0),
        left: "R",
        right: "L",
        top: "S",
        bottom: "I",
    },
    OrientationSpec {
        title: "Sagittal · right profile",
        axis: 0,
        u: DVec3::new(0.0, -1.0, 0.0),
        v: DVec3::new(0.0, 0.0, -1.0),
        left: "P",
        right: "A",
        top: "S",
        bottom: "I",
    },
];

pub struct SliceView {
    orientation: usize,
    zoom: f64,
    pan: [f64; 2],
    uv_bounds: ([f64; 2], [f64; 2]),
    texture: Option<TextureHandle>,
    dirty: bool,
    cached_size: (usize, usize),
    dragging_stroke: bool,
    last_stroke_world: Option<DVec3>,
    stroke: HashSet<u32>,
    polygon_world: Vec<DVec3>,
}

impl SliceView {
    fn new(orientation: usize) -> Self {
        Self {
            orientation,
            zoom: 1.0,
            pan: [0.0, 0.0],
            uv_bounds: ([0.0, 0.0], [1.0, 1.0]),
            texture: None,
            dirty: true,
            cached_size: (0, 0),
            dragging_stroke: false,
            last_stroke_world: None,
            stroke: HashSet::new(),
            polygon_world: Vec::new(),
        }
    }

    fn spec(&self) -> &'static OrientationSpec {
        &ORIENTATIONS[self.orientation]
    }

    fn reset_for_geometry(&mut self, geometry: &Geometry) {
        let (low, high) = geometry.world_bounds();
        let spec = self.spec();
        let mut umin = f64::INFINITY;
        let mut vmin = f64::INFINITY;
        let mut umax = f64::NEG_INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for &x in &[low.x, high.x] {
            for &y in &[low.y, high.y] {
                for &z in &[low.z, high.z] {
                    let c = DVec3::new(x, y, z);
                    let u = c.dot(spec.u);
                    let v = c.dot(spec.v);
                    umin = umin.min(u);
                    vmin = vmin.min(v);
                    umax = umax.max(u);
                    vmax = vmax.max(v);
                }
            }
        }
        self.uv_bounds = ([umin, vmin], [umax.max(umin + 1e-6), vmax.max(vmin + 1e-6)]);
        self.zoom = 1.0;
        self.pan = [0.0, 0.0];
        self.polygon_world.clear();
        self.stroke.clear();
        self.dragging_stroke = false;
        self.dirty = true;
    }

    fn fit_volume(&mut self) {
        self.zoom = 1.0;
        self.pan = [0.0, 0.0];
        self.dirty = true;
    }

    fn image_rect(&self, content: Rect) -> Rect {
        let ext_u = (self.uv_bounds.1[0] - self.uv_bounds.0[0]).max(1e-6);
        let ext_v = (self.uv_bounds.1[1] - self.uv_bounds.0[1]).max(1e-6);
        let scale = (f64::from(content.width()) / ext_u).min(f64::from(content.height()) / ext_v)
            * self.zoom;
        let w = (ext_u * scale) as f32;
        let h = (ext_v * scale) as f32;
        let cx = content.center().x + self.pan[0] as f32;
        let cy = content.center().y + self.pan[1] as f32;
        Rect::from_center_size(pos2(cx, cy), vec2(w, h))
    }

    fn screen_to_world(&self, pos: Pos2, content: Rect, crosshair: DVec3) -> DVec3 {
        let rect = self.image_rect(content);
        let fu = f64::from(pos.x - rect.left()) / f64::from(rect.width().max(1.0));
        let fv = f64::from(pos.y - rect.top()) / f64::from(rect.height().max(1.0));
        let u = self.uv_bounds.0[0] + fu * (self.uv_bounds.1[0] - self.uv_bounds.0[0]);
        let v = self.uv_bounds.0[1] + fv * (self.uv_bounds.1[1] - self.uv_bounds.0[1]);
        let spec = self.spec();
        let mut world = spec.u * u + spec.v * v;
        world[spec.axis] = crosshair[spec.axis];
        world
    }

    fn world_to_screen(&self, world: DVec3, content: Rect) -> Pos2 {
        let spec = self.spec();
        let u = world.dot(spec.u);
        let v = world.dot(spec.v);
        let fu = (u - self.uv_bounds.0[0]) / (self.uv_bounds.1[0] - self.uv_bounds.0[0]).max(1e-6);
        let fv = (v - self.uv_bounds.0[1]) / (self.uv_bounds.1[1] - self.uv_bounds.0[1]).max(1e-6);
        let rect = self.image_rect(content);
        pos2(
            rect.left() + (fu * f64::from(rect.width())) as f32,
            rect.top() + (fv * f64::from(rect.height())) as f32,
        )
    }

    fn set_zoom(&mut self, zoom: f64, anchor: Pos2, content: Rect, crosshair: DVec3) {
        let world = self.screen_to_world(anchor, content, crosshair);
        self.zoom = zoom.clamp(1.0, 20.0);
        let moved = self.world_to_screen(world, content);
        self.pan[0] += f64::from(anchor.x - moved.x);
        self.pan[1] += f64::from(anchor.y - moved.y);
        self.dirty = true;
    }

    fn brush_indices(&self, doc: &Document, point: DVec3, brush_mm: f64) -> Vec<u32> {
        let spec = self.spec();
        let geom = &doc.geometry;
        let radius = brush_mm * 0.5;
        let affine = geom.affine();
        let row_axis = [
            affine.x_axis[spec.axis],
            affine.y_axis[spec.axis],
            affine.z_axis[spec.axis],
        ];
        let half_thickness = (row_axis[0].abs() + row_axis[1].abs() + row_axis[2].abs()) * 0.5;
        let mut ext = DVec3::splat(radius);
        ext[spec.axis] = half_thickness;

        let mut lo_f = DVec3::splat(f64::INFINITY);
        let mut hi_f = DVec3::splat(f64::NEG_INFINITY);
        let inv = geom.inverse_affine();
        for &sx in &[-ext.x, ext.x] {
            for &sy in &[-ext.y, ext.y] {
                for &sz in &[-ext.z, ext.z] {
                    let idx = inv.transform_point3(point + DVec3::new(sx, sy, sz));
                    lo_f = lo_f.min(idx);
                    hi_f = hi_f.max(idx);
                }
            }
        }
        let [nz, ny, nx] = geom.shape;
        let lx = lo_f.x.floor().max(0.0) as isize;
        let ly = lo_f.y.floor().max(0.0) as isize;
        let lz = lo_f.z.floor().max(0.0) as isize;
        let hx = hi_f.x.ceil().min(nx as f64 - 1.0) as isize;
        let hy = hi_f.y.ceil().min(ny as f64 - 1.0) as isize;
        let hz = hi_f.z.ceil().min(nz as f64 - 1.0) as isize;
        if lx > hx || ly > hy || lz > hz {
            return Vec::new();
        }
        let r_sq = radius * radius + 1e-7;
        let mut out = Vec::new();
        for z in lz..=hz {
            for y in ly..=hy {
                for x in lx..=hx {
                    let w = affine.transform_point3(DVec3::new(x as f64, y as f64, z as f64));
                    let d = w - point;
                    let du = d.dot(spec.u);
                    let dv = d.dot(spec.v);
                    if du * du + dv * dv <= r_sq && d[spec.axis].abs() <= half_thickness + 1e-7 {
                        out.push(geom.flat_index(z as usize, y as usize, x as usize) as u32);
                    }
                }
            }
        }
        out
    }

    fn append_stroke(&mut self, doc: &Document, point: DVec3, brush_mm: f64) {
        if let Some(prev) = self.last_stroke_world {
            let dist = prev.distance(point);
            let step = (brush_mm * 0.25).max(0.2);
            let steps = ((dist / step) as usize + 1).max(1);
            for i in 1..=steps {
                let t = i as f64 / steps as f64;
                let sample = prev.lerp(point, t);
                self.stroke
                    .extend(self.brush_indices(doc, sample, brush_mm));
            }
        } else {
            self.stroke.extend(self.brush_indices(doc, point, brush_mm));
        }
        self.last_stroke_world = Some(point);
    }

    fn rasterize_polygon(&self, doc: &Document, crosshair: DVec3) -> Vec<u32> {
        if self.polygon_world.len() < 3 {
            return Vec::new();
        }
        let spec = self.spec();
        let step = doc.geometry.min_spacing() * 0.5;
        let ext_u = self.uv_bounds.1[0] - self.uv_bounds.0[0];
        let ext_v = self.uv_bounds.1[1] - self.uv_bounds.0[1];
        let width = ((ext_u / step).ceil() as usize).max(1);
        let height = ((ext_v / step).ceil() as usize).max(1);

        let poly: Vec<(f64, f64)> = self
            .polygon_world
            .iter()
            .map(|p| {
                let u = (p.dot(spec.u) - self.uv_bounds.0[0]) / ext_u * width as f64 - 0.5;
                let v = (p.dot(spec.v) - self.uv_bounds.0[1]) / ext_v * height as f64 - 0.5;
                (u, v)
            })
            .collect();

        let min_y = poly
            .iter()
            .map(|p| p.1.floor().max(0.0) as usize)
            .min()
            .unwrap_or(0);
        let max_y = poly
            .iter()
            .map(|p| (p.1.ceil() as isize).clamp(0, height as isize - 1) as usize)
            .max()
            .unwrap_or(0);

        let inv = doc.geometry.inverse_affine();
        let mut indices = HashSet::new();
        let mut xs = Vec::new();
        let n = poly.len();
        for row in min_y..=max_y {
            let y = row as f64 + 0.5;
            xs.clear();
            for i in 0..n {
                let (x1, y1) = poly[i];
                let (x2, y2) = poly[(i + 1) % n];
                if (y1 > y) != (y2 > y) {
                    let x = x1 + (y - y1) * (x2 - x1) / (y2 - y1);
                    xs.push(x);
                }
            }
            xs.sort_by(|a, b| a.total_cmp(b));
            for span in xs.chunks_exact(2) {
                let c0 = span[0].ceil().max(0.0) as usize;
                let c1 = (span[1].floor() as isize).clamp(-1, width as isize - 1);
                if c1 < c0 as isize {
                    continue;
                }
                let v_coord = self.uv_bounds.0[1] + (row as f64 + 0.5) / height as f64 * ext_v;
                for col in c0..=c1 as usize {
                    let u_coord = self.uv_bounds.0[0] + (col as f64 + 0.5) / width as f64 * ext_u;
                    let mut w = spec.u * u_coord + spec.v * v_coord;
                    w[spec.axis] = crosshair[spec.axis];
                    if let Some(flat) = sample_voxel(&doc.geometry, &inv, w) {
                        indices.insert(flat as u32);
                    }
                }
            }
        }
        indices.into_iter().collect()
    }

    fn rebuild_texture(
        &mut self,
        ctx: &egui::Context,
        doc: &Document,
        labels: &[u8],
        fragment_mode: bool,
        (viewport, content): (Rect, Rect),
        crosshair: DVec3,
    ) {
        let w = (viewport.width().round() as usize).clamp(1, 2048);
        let h = (viewport.height().round() as usize).clamp(1, 2048);
        if !self.dirty && self.cached_size == (w, h) && self.texture.is_some() {
            return;
        }
        let spec = self.spec();
        let first = self.screen_to_world(viewport.left_top(), content, crosshair);
        let last = self.screen_to_world(viewport.right_bottom(), content, crosshair);
        let span_u = (last - first).dot(spec.u);
        let span_v = (last - first).dot(spec.v);
        let inv = doc.geometry.inverse_affine();

        // Pass 1: sample RGB + seed mask in parallel across scanlines
        let rows: Vec<(Vec<[u8; 3]>, Vec<u8>)> = (0..h)
            .into_par_iter()
            .map(|row| {
                let dv = (row as f64 + 0.5) / h as f64 * span_v;
                let row_origin = first + spec.v * dv;
                let mut rgb = vec![[0u8; 3]; w];
                let mut seeds = vec![0u8; w];
                for col in 0..w {
                    let du = (col as f64 + 0.5) / w as f64 * span_u;
                    let world = row_origin + spec.u * du;
                    if let Some(flat) = sample_voxel(&doc.geometry, &inv, world) {
                        let s = doc.source[flat];
                        if s != 0 {
                            let l = labels[flat];
                            let c = if l != 0 {
                                if fragment_mode {
                                    fragment_color(l)
                                } else {
                                    anatomy_color(l)
                                }
                            } else {
                                [175.0 / 255.0; 3]
                            };
                            rgb[col] = [
                                (c[0] * 255.0).round() as u8,
                                (c[1] * 255.0).round() as u8,
                                (c[2] * 255.0).round() as u8,
                            ];
                        }
                        seeds[col] = doc.seeds[flat];
                        if doc.barriers[flat] != 0 {
                            rgb[col] = [255, 60, 200];
                        }
                    }
                }
                (rgb, seeds)
            })
            .collect();

        // Pass 2: draw 1 px white outline around seeds, then seed fill on top
        let mut pixels = vec![Color32::BLACK; w * h];
        for r in 0..h {
            for c in 0..w {
                let seed = rows[r].1[c];
                let rgb = if seed != 0 {
                    let col = anatomy_color(seed);
                    [
                        (col[0] * 255.0).round() as u8,
                        (col[1] * 255.0).round() as u8,
                        (col[2] * 255.0).round() as u8,
                    ]
                } else {
                    let has_neighbor_seed = (r > 0 && rows[r - 1].1[c] != 0)
                        || (r + 1 < h && rows[r + 1].1[c] != 0)
                        || (c > 0 && rows[r].1[c - 1] != 0)
                        || (c + 1 < w && rows[r].1[c + 1] != 0);
                    if has_neighbor_seed {
                        [255, 255, 255]
                    } else {
                        rows[r].0[c]
                    }
                };
                pixels[r * w + c] = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
            }
        }

        let image = ColorImage::new([w, h], pixels);
        let handle = self.texture.get_or_insert_with(|| {
            ctx.load_texture(
                format!("jawshift-slice-{}", self.orientation),
                image.clone(),
                TextureOptions::NEAREST,
            )
        });
        handle.set(image, TextureOptions::NEAREST);
        self.cached_size = (w, h);
        self.dirty = false;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GizmoDrag {
    TranslateOrigin,
    RotateNormal,
}

pub struct PlaneGizmo {
    pub enabled: bool,
    pub origin_lps: DVec3,
    pub normal_lps: DVec3,
    drag: Option<GizmoDrag>,
    drag_start_ray_t: f64,
    drag_start_origin: DVec3,
}

impl Default for PlaneGizmo {
    fn default() -> Self {
        Self {
            enabled: false,
            origin_lps: DVec3::ZERO,
            normal_lps: DVec3::Z,
            drag: None,
            drag_start_ray_t: 0.0,
            drag_start_origin: DVec3::ZERO,
        }
    }
}

impl PlaneGizmo {
    fn handle_length(&self, bounds: (DVec3, DVec3)) -> f64 {
        (bounds.1 - bounds.0).length().max(10.0) * 0.24
    }

    fn tip_position(&self, bounds: (DVec3, DVec3)) -> DVec3 {
        self.origin_lps + self.normal_lps.normalize_or_zero() * self.handle_length(bounds)
    }

    fn build_geometry(&self, bounds: (DVec3, DVec3)) -> (Vec<GizmoVertex>, Vec<GizmoVertex>) {
        if !self.enabled {
            return (Vec::new(), Vec::new());
        }
        let n = self.normal_lps.normalize_or_zero();
        if n.length_squared() < 0.5 {
            return (Vec::new(), Vec::new());
        }
        let (low, high) = bounds;
        let pad = (high - low) * 0.05;
        let lo = low - pad;
        let hi = high + pad;
        let corners = [
            DVec3::new(lo.x, lo.y, lo.z),
            DVec3::new(hi.x, lo.y, lo.z),
            DVec3::new(lo.x, hi.y, lo.z),
            DVec3::new(hi.x, hi.y, lo.z),
            DVec3::new(lo.x, lo.y, hi.z),
            DVec3::new(hi.x, lo.y, hi.z),
            DVec3::new(lo.x, hi.y, hi.z),
            DVec3::new(hi.x, hi.y, hi.z),
        ];
        const EDGES: [(usize, usize); 12] = [
            (0, 1),
            (2, 3),
            (4, 5),
            (6, 7),
            (0, 2),
            (1, 3),
            (4, 6),
            (5, 7),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        let mut pts = Vec::new();
        for (a, b) in EDGES {
            let da = (corners[a] - self.origin_lps).dot(n);
            let db = (corners[b] - self.origin_lps).dot(n);
            if da * db <= 0.0 && (da - db).abs() > 1e-10 {
                let t = da / (da - db);
                let p = corners[a].lerp(corners[b], t);
                if !pts.iter().any(|q: &DVec3| q.distance_squared(p) < 1e-6) {
                    pts.push(p);
                }
            }
        }

        let mut tris = Vec::new();
        let mut lines = Vec::new();
        if pts.len() >= 3 {
            let center = pts.iter().copied().sum::<DVec3>() / pts.len() as f64;
            let ref_u = (pts[0] - center).normalize_or_zero();
            let ref_v = n.cross(ref_u).normalize_or_zero();
            pts.sort_by(|a, b| {
                let da = *a - center;
                let db = *b - center;
                da.dot(ref_v)
                    .atan2(da.dot(ref_u))
                    .total_cmp(&db.dot(ref_v).atan2(db.dot(ref_u)))
            });
            let quad_col = [1.0, 0.90, 0.22, 0.20];
            let border_col = [1.0, 0.92, 0.28, 0.92];
            for i in 1..pts.len() - 1 {
                for p in [pts[0], pts[i], pts[i + 1]] {
                    tris.push(GizmoVertex {
                        position: [p.x as f32, p.y as f32, p.z as f32],
                        color: quad_col,
                    });
                }
            }
            for i in 0..pts.len() {
                let a = pts[i];
                let b = pts[(i + 1) % pts.len()];
                lines.push(GizmoVertex {
                    position: [a.x as f32, a.y as f32, a.z as f32],
                    color: border_col,
                });
                lines.push(GizmoVertex {
                    position: [b.x as f32, b.y as f32, b.z as f32],
                    color: border_col,
                });
            }
        }

        // Normal shaft + arrowhead lines
        let tip = self.tip_position(bounds);
        let arrow_col = [1.0, 0.95, 0.35, 1.0];
        lines.push(GizmoVertex {
            position: [
                self.origin_lps.x as f32,
                self.origin_lps.y as f32,
                self.origin_lps.z as f32,
            ],
            color: arrow_col,
        });
        lines.push(GizmoVertex {
            position: [tip.x as f32, tip.y as f32, tip.z as f32],
            color: arrow_col,
        });

        (tris, lines)
    }
}

struct CachedGpuMode {
    meshes: BTreeMap<u8, Mesh>,
    gpu_meshes: BTreeMap<u8, GpuMesh>,
    bvhs: BTreeMap<u8, Bvh>,
}

pub struct FourViews {
    slices: [SliceView; 3],
    pub crosshair_lps: DVec3,
    pub tool: SliceTool,
    pub paint_label: u8,
    pub brush_mm: f64,
    pub fragment_mode: bool,
    pub show_baseline: bool,
    pub expanded_3d: bool,
    pub last_pick_fragment: Option<u8>,
    pub plane_gizmo: PlaneGizmo,
    pub pivot_lps: Option<DVec3>,
    pub landmarks: Vec<(String, DVec3)>,
    pub transforms: BTreeMap<u8, DMat4>,
    pub view_label: String,
    visibility: [BTreeMap<u8, bool>; 2],
    camera: Camera3d,
    camera_initialized: bool,
    renderer: Option<Renderer>,
    render_state: Option<egui_wgpu::RenderState>,
    color_tex: Option<wgpu::Texture>,
    depth_tex: Option<wgpu::Texture>,
    tex_id: Option<TextureId>,
    tex_size: (u32, u32),
    gpu_cache: [Option<CachedGpuMode>; 2],
    volume_bounds: (DVec3, DVec3),
}

impl FourViews {
    pub fn new(render_state: Option<egui_wgpu::RenderState>) -> Self {
        let renderer = render_state
            .as_ref()
            .map(|rs| Renderer::new(&rs.device, &rs.queue));
        Self {
            slices: [SliceView::new(0), SliceView::new(1), SliceView::new(2)],
            crosshair_lps: DVec3::ZERO,
            tool: SliceTool::Navigate,
            paint_label: 2,
            brush_mm: 3.0,
            fragment_mode: false,
            show_baseline: false,
            expanded_3d: false,
            last_pick_fragment: None,
            plane_gizmo: PlaneGizmo::default(),
            pivot_lps: None,
            landmarks: Vec::new(),
            transforms: BTreeMap::new(),
            view_label: "3D · drag to orbit · wheel to zoom".into(),
            visibility: [BTreeMap::new(), BTreeMap::new()],
            camera: Camera3d::default(),
            camera_initialized: false,
            renderer,
            render_state,
            color_tex: None,
            depth_tex: None,
            tex_id: None,
            tex_size: (0, 0),
            gpu_cache: [None, None],
            volume_bounds: (DVec3::ZERO, DVec3::ONE),
        }
    }

    pub fn set_document(&mut self, doc: &Document) {
        self.gpu_cache = [None, None];
        self.transforms.clear();
        self.visibility = [BTreeMap::new(), BTreeMap::new()];
        self.pivot_lps = None;
        self.landmarks.clear();
        self.camera_initialized = false;
        self.fragment_mode = false;
        self.plane_gizmo.enabled = false;
        self.volume_bounds = doc.geometry.world_bounds();
        self.crosshair_lps = (self.volume_bounds.0 + self.volume_bounds.1) * 0.5;
        for slice in &mut self.slices {
            slice.reset_for_geometry(&doc.geometry);
        }
    }

    pub fn invalidate_slices(&mut self) {
        for slice in &mut self.slices {
            slice.dirty = true;
        }
    }

    pub fn set_crosshair(&mut self, doc: &Document, world: DVec3) {
        let (low, high) = doc.geometry.world_bounds();
        let clamped = world.clamp(low, high);
        for slice in &mut self.slices {
            let axis = slice.spec().axis;
            if (self.crosshair_lps[axis] - clamped[axis]).abs() > 1e-9 {
                slice.dirty = true;
            }
        }
        self.crosshair_lps = clamped;
    }

    pub fn set_tool(&mut self, tool: SliceTool) {
        self.tool = tool;
        for slice in &mut self.slices {
            slice.polygon_world.clear();
            slice.stroke.clear();
            slice.dragging_stroke = false;
            slice.last_stroke_world = None;
        }
    }

    pub fn is_visible(&self, label: u8) -> bool {
        let idx = usize::from(self.fragment_mode);
        *self.visibility[idx].get(&label).unwrap_or(&true)
    }

    pub fn set_visibility(&mut self, label: u8, visible: bool) {
        let idx = usize::from(self.fragment_mode);
        self.visibility[idx].insert(label, visible);
    }

    pub fn hidden_labels(&self) -> std::collections::BTreeSet<u8> {
        let idx = usize::from(self.fragment_mode);
        let mut hidden = std::collections::BTreeSet::new();
        if let Some(cache) = &self.gpu_cache[idx] {
            for &label in cache.meshes.keys() {
                if !self.is_visible(label) {
                    hidden.insert(label);
                }
            }
        }
        hidden
    }

    pub fn active_meshes(&self) -> Option<&BTreeMap<u8, Mesh>> {
        self.gpu_cache[usize::from(self.fragment_mode)]
            .as_ref()
            .map(|c| &c.meshes)
    }

    pub fn invalidate_surfaces(&mut self, fragment_mode: bool) {
        self.gpu_cache[usize::from(fragment_mode)] = None;
    }

    pub fn set_surfaces(
        &mut self,
        doc: &Document,
        meshes: BTreeMap<u8, Mesh>,
        fragment_mode: bool,
    ) {
        self.fragment_mode = fragment_mode;
        let idx = usize::from(fragment_mode);
        let same = self.gpu_cache[idx]
            .as_ref()
            .is_some_and(|c| c.meshes == meshes);
        if !same {
            let gpu_meshes = if let Some(renderer) = &self.renderer {
                meshes
                    .iter()
                    .map(|(&label, mesh)| (label, renderer.upload_mesh(mesh, true)))
                    .collect()
            } else {
                BTreeMap::new()
            };
            let bvhs: BTreeMap<u8, Bvh> = meshes
                .par_iter()
                .map(|(&label, mesh)| (label, Bvh::build(mesh)))
                .collect();
            self.gpu_cache[idx] = Some(CachedGpuMode {
                meshes,
                gpu_meshes,
                bvhs,
            });
        }
        if !self.camera_initialized
            && self.gpu_cache[idx]
                .as_ref()
                .is_some_and(|c| !c.meshes.is_empty())
        {
            self.profile_view(doc);
            self.camera_initialized = true;
        }
        self.invalidate_slices();
    }

    pub fn profile_view(&mut self, doc: &Document) {
        let (low, high) = doc.geometry.world_bounds();
        let center = (low + high) * 0.5;
        let extent = high - low;
        let max_axis = extent.x.max(extent.y).max(extent.z).max(1.0);
        let right = export_direction(doc, [1.0, 0.0, 0.0]);
        let superior = export_direction(doc, [0.0, 0.0, 1.0]);
        self.camera = Camera3d::from_view(
            center,
            right,
            superior,
            extent.length().max(1.0) * 0.55,
            max_axis * 2.0,
        );
        self.view_label = "Right profile · anterior → · positive pitch: counterclockwise".into();
    }

    pub fn set_plane(&mut self, origin_lps: DVec3, normal_lps: DVec3, enabled: bool) {
        self.plane_gizmo.origin_lps = origin_lps;
        let n = normal_lps.normalize_or_zero();
        self.plane_gizmo.normal_lps = if n.length_squared() < 0.5 {
            DVec3::Z
        } else {
            n
        };
        self.plane_gizmo.enabled = enabled;
        if !enabled {
            self.plane_gizmo.drag = None;
        }
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        doc: Option<&Document>,
        override_labels: Option<&Arc<Vec<u8>>>,
        events: &mut Vec<ViewEvent>,
    ) {
        let avail = ui.available_rect_before_wrap();
        if self.expanded_3d {
            self.show_3d_pane(ui, avail, doc, events);
            return;
        }
        let gap = 2.0;
        let half_w = ((avail.width() - gap) * 0.5).max(120.0);
        let half_h = ((avail.height() - gap) * 0.5).max(100.0);
        let panes = [
            Rect::from_min_size(avail.min, vec2(half_w, half_h)),
            Rect::from_min_size(
                pos2(avail.min.x + half_w + gap, avail.min.y),
                vec2(half_w, half_h),
            ),
            Rect::from_min_size(
                pos2(avail.min.x, avail.min.y + half_h + gap),
                vec2(half_w, half_h),
            ),
            Rect::from_min_size(
                pos2(avail.min.x + half_w + gap, avail.min.y + half_h + gap),
                vec2(half_w, half_h),
            ),
        ];
        for (i, &pane) in panes.iter().enumerate().take(3) {
            self.show_slice_pane(ui, pane, i, doc, override_labels, events);
        }
        self.show_3d_pane(ui, panes[3], doc, events);
    }

    fn show_slice_pane(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        idx: usize,
        doc: Option<&Document>,
        override_labels: Option<&Arc<Vec<u8>>>,
        events: &mut Vec<ViewEvent>,
    ) {
        let header_h = 22.0;
        let slider_h = 20.0;
        let header_rect = Rect::from_min_size(rect.min, vec2(rect.width(), header_h));
        let slider_rect = Rect::from_min_size(
            pos2(rect.min.x, rect.max.y - slider_h),
            vec2(rect.width(), slider_h),
        );
        let content_rect = Rect::from_min_max(
            pos2(rect.min.x + 20.0, header_rect.max.y + 4.0),
            pos2(rect.max.x - 20.0, slider_rect.min.y - 14.0),
        );
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::ZERO, theme::CANVAS);
        painter.rect_filled(header_rect, CornerRadius::ZERO, theme::WELL);

        let spec = &ORIENTATIONS[idx];
        let accent = theme::plane_accent(idx);
        painter.rect_filled(
            Rect::from_min_size(
                pos2(header_rect.left() + 6.0, header_rect.center().y - 4.0),
                vec2(3.0, 8.0),
            ),
            CornerRadius::same(1),
            accent,
        );
        painter.text(
            pos2(header_rect.left() + 14.0, header_rect.center().y),
            Align2::LEFT_CENTER,
            spec.title,
            FontId::proportional(12.0),
            theme::TEXT,
        );

        let Some(doc) = doc else {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "Import a binary bone volume",
                FontId::proportional(13.0),
                theme::MUTED,
            );
            return;
        };

        let readout = format!(
            "{:.1} mm · {:.1}×",
            self.crosshair_lps[spec.axis], self.slices[idx].zoom
        );
        painter.text(
            pos2(header_rect.right() - 8.0, header_rect.center().y),
            Align2::RIGHT_CENTER,
            readout,
            FontId::monospace(11.0),
            theme::TEXT_SECONDARY,
        );

        let labels_slice: &[u8] = if let Some(ov) = override_labels {
            ov
        } else if self.fragment_mode
            && let Some(frags) = &doc.fragments
        {
            frags
        } else {
            &doc.anatomy
        };

        let image_rect = self.slices[idx].image_rect(content_rect);
        let viewport = image_rect.intersect(content_rect);
        if viewport.width() > 1.0 && viewport.height() > 1.0 {
            self.slices[idx].rebuild_texture(
                ui.ctx(),
                doc,
                labels_slice,
                self.fragment_mode,
                (viewport, content_rect),
                self.crosshair_lps,
            );
            if let Some(tex) = &self.slices[idx].texture {
                painter.image(
                    tex.id(),
                    viewport,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
        }

        // Clipped overlays inside content_rect
        let clipped = ui.painter_at(content_rect);
        let cross = self.slices[idx].world_to_screen(self.crosshair_lps, content_rect);
        let cross_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(240, 240, 240, 130));
        clipped.line_segment(
            [
                pos2(image_rect.left(), cross.y),
                pos2(image_rect.right(), cross.y),
            ],
            cross_stroke,
        );
        clipped.line_segment(
            [
                pos2(cross.x, image_rect.top()),
                pos2(cross.x, image_rect.bottom()),
            ],
            cross_stroke,
        );

        // Active cut plane intersection line
        if self.plane_gizmo.enabled && viewport.width() > 1.0 && viewport.height() > 1.0 {
            let verts = [
                viewport.left_top(),
                viewport.right_top(),
                viewport.right_bottom(),
                viewport.left_bottom(),
            ];
            let dists: [f64; 4] = verts.map(|p| {
                let w = self.slices[idx].screen_to_world(p, content_rect, self.crosshair_lps);
                (w - self.plane_gizmo.origin_lps).dot(self.plane_gizmo.normal_lps)
            });
            let mut crossings = Vec::new();
            for i in 0..4 {
                let j = (i + 1) % 4;
                let (a, b) = (dists[i], dists[j]);
                if a * b <= 0.0 && (a - b).abs() > 1e-10 {
                    let t = (a / (a - b)) as f32;
                    crossings.push(verts[i].lerp(verts[j], t));
                }
            }
            if crossings.len() >= 2 {
                clipped.line_segment(
                    [crossings[0], crossings[1]],
                    Stroke::new(2.0, Color32::from_rgb(255, 239, 98)),
                );
            }
        }

        // Landmarks & pivot markers
        for (name, world) in &self.landmarks {
            draw_slice_marker(
                &clipped,
                &self.slices[idx],
                content_rect,
                self.crosshair_lps,
                name,
                *world,
                Color32::WHITE,
            );
        }
        if let Some(pivot) = self.pivot_lps {
            draw_slice_marker(
                &clipped,
                &self.slices[idx],
                content_rect,
                self.crosshair_lps,
                "Pivot",
                pivot,
                Color32::from_rgb(255, 239, 98),
            );
        }

        // Active polygon outline
        if !self.slices[idx].polygon_world.is_empty() {
            let pts: Vec<Pos2> = self.slices[idx]
                .polygon_world
                .iter()
                .map(|&w| self.slices[idx].world_to_screen(w, content_rect))
                .collect();
            for pair in pts.windows(2) {
                clipped.line_segment([pair[0], pair[1]], Stroke::new(2.0, Color32::WHITE));
            }
        }

        // Orientation letters
        let label_font = FontId::monospace(11.0);
        painter.text(
            pos2(rect.left() + 10.0, content_rect.center().y),
            Align2::CENTER_CENTER,
            spec.left,
            label_font.clone(),
            theme::TEXT_SECONDARY,
        );
        painter.text(
            pos2(rect.right() - 10.0, content_rect.center().y),
            Align2::CENTER_CENTER,
            spec.right,
            label_font.clone(),
            theme::TEXT_SECONDARY,
        );
        painter.text(
            pos2(content_rect.center().x, content_rect.top() - 1.0),
            Align2::CENTER_BOTTOM,
            spec.top,
            label_font.clone(),
            theme::TEXT_SECONDARY,
        );
        painter.text(
            pos2(content_rect.center().x, content_rect.bottom() + 2.0),
            Align2::CENTER_TOP,
            spec.bottom,
            label_font,
            theme::TEXT_SECONDARY,
        );

        // Pointer & keyboard interaction
        let resp = ui.allocate_rect(content_rect, Sense::click_and_drag());
        if let Some(hover_pos) = resp.hover_pos() {
            if self.tool.is_brush() {
                let ext_u = self.slices[idx].uv_bounds.1[0] - self.slices[idx].uv_bounds.0[0];
                let r_px = (self.brush_mm * f64::from(image_rect.width()) / ext_u * 0.5) as f32;
                clipped.circle_stroke(hover_pos, r_px.max(1.5), Stroke::new(1.0, Color32::WHITE));
            }

            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
            let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
            if scroll_y.abs() > 0.1 {
                if ctrl {
                    let factor = 1.2_f64.powf(f64::from(scroll_y) / 40.0);
                    self.slices[idx].set_zoom(
                        self.slices[idx].zoom * factor,
                        hover_pos,
                        content_rect,
                        self.crosshair_lps,
                    );
                } else {
                    let step = doc.geometry.min_spacing() * if scroll_y > 0.0 { 1.0 } else { -1.0 };
                    let mut next = self.crosshair_lps;
                    next[spec.axis] += step;
                    self.set_crosshair(doc, next);
                }
            }

            // Keyboard shortcuts while hovering this slice pane
            let step = doc.geometry.min_spacing();
            if ui.input(|i| i.key_pressed(Key::Plus) || i.key_pressed(Key::Equals)) {
                self.slices[idx].set_zoom(
                    self.slices[idx].zoom * 1.2,
                    content_rect.center(),
                    content_rect,
                    self.crosshair_lps,
                );
            }
            if ui.input(|i| i.key_pressed(Key::Minus)) {
                self.slices[idx].set_zoom(
                    self.slices[idx].zoom / 1.2,
                    content_rect.center(),
                    content_rect,
                    self.crosshair_lps,
                );
            }
            if ui.input(|i| i.key_pressed(Key::Home)) {
                self.slices[idx].fit_volume();
            }
            if ui.input(|i| i.key_pressed(Key::PageUp)) {
                let mut next = self.crosshair_lps;
                next[spec.axis] += step;
                self.set_crosshair(doc, next);
            }
            if ui.input(|i| i.key_pressed(Key::PageDown)) {
                let mut next = self.crosshair_lps;
                next[spec.axis] -= step;
                self.set_crosshair(doc, next);
            }
            if ui.input(|i| i.key_pressed(Key::Escape)) {
                self.slices[idx].polygon_world.clear();
                self.slices[idx].stroke.clear();
                self.slices[idx].dragging_stroke = false;
            }
            if ui.input(|i| i.key_pressed(Key::Enter)) {
                if self.tool == SliceTool::Polygon && self.slices[idx].polygon_world.len() >= 3 {
                    let indices = self.slices[idx].rasterize_polygon(doc, self.crosshair_lps);
                    self.slices[idx].polygon_world.clear();
                    if !indices.is_empty() {
                        events.push(ViewEvent::StrokeFinished {
                            tool: SliceTool::Polygon,
                            label: self.paint_label,
                            indices,
                        });
                    }
                } else if self.tool.is_brush() {
                    let indices =
                        self.slices[idx].brush_indices(doc, self.crosshair_lps, self.brush_mm);
                    if !indices.is_empty() {
                        events.push(ViewEvent::StrokeFinished {
                            tool: self.tool,
                            label: self.paint_label,
                            indices,
                        });
                    }
                } else {
                    self.last_pick_fragment = None;
                    events.push(ViewEvent::PointPicked {
                        world_lps: self.crosshair_lps.to_array(),
                        fragment: None,
                    });
                }
            }
        }

        // Middle-drag or Shift+primary drag pans
        let shift = ui.input(|i| i.modifiers.shift);
        if resp.dragged_by(PointerButton::Middle)
            || (shift && resp.dragged_by(PointerButton::Primary))
        {
            let delta = resp.drag_delta();
            self.slices[idx].pan[0] += f64::from(delta.x);
            self.slices[idx].pan[1] += f64::from(delta.y);
            self.slices[idx].dirty = true;
        } else if resp.secondary_clicked() {
            self.slices[idx].polygon_world.clear();
        } else if !shift {
            if self.tool == SliceTool::Polygon {
                if resp.double_clicked() && self.slices[idx].polygon_world.len() >= 3 {
                    let indices = self.slices[idx].rasterize_polygon(doc, self.crosshair_lps);
                    self.slices[idx].polygon_world.clear();
                    if !indices.is_empty() {
                        events.push(ViewEvent::StrokeFinished {
                            tool: SliceTool::Polygon,
                            label: self.paint_label,
                            indices,
                        });
                    }
                } else if resp.clicked()
                    && let Some(pos) = resp.interact_pointer_pos()
                    && image_rect.contains(pos)
                {
                    let w = self.slices[idx].screen_to_world(pos, content_rect, self.crosshair_lps);
                    self.slices[idx].polygon_world.push(w);
                }
            } else if self.tool.is_brush() {
                if (resp.drag_started_by(PointerButton::Primary) || resp.clicked())
                    && let Some(pos) = resp.interact_pointer_pos()
                    && image_rect.contains(pos)
                {
                    self.slices[idx].dragging_stroke = true;
                    let w = self.slices[idx].screen_to_world(pos, content_rect, self.crosshair_lps);
                    self.slices[idx].append_stroke(doc, w, self.brush_mm);
                }
                if resp.dragged_by(PointerButton::Primary)
                    && self.slices[idx].dragging_stroke
                    && let Some(pos) = resp.interact_pointer_pos()
                    && image_rect.contains(pos)
                {
                    let w = self.slices[idx].screen_to_world(pos, content_rect, self.crosshair_lps);
                    self.slices[idx].append_stroke(doc, w, self.brush_mm);
                }
                if (resp.drag_stopped_by(PointerButton::Primary) || resp.clicked())
                    && self.slices[idx].dragging_stroke
                {
                    self.slices[idx].dragging_stroke = false;
                    self.slices[idx].last_stroke_world = None;
                    let indices: Vec<u32> = self.slices[idx].stroke.drain().collect();
                    if !indices.is_empty() {
                        events.push(ViewEvent::StrokeFinished {
                            tool: self.tool,
                            label: self.paint_label,
                            indices,
                        });
                    }
                }
            } else if (resp.clicked() || resp.dragged_by(PointerButton::Primary))
                && let Some(pos) = resp.interact_pointer_pos()
                && image_rect.contains(pos)
            {
                let w = self.slices[idx].screen_to_world(pos, content_rect, self.crosshair_lps);
                self.last_pick_fragment = None;
                self.set_crosshair(doc, w);
                if resp.clicked() || self.tool == SliceTool::Navigate {
                    events.push(ViewEvent::PointPicked {
                        world_lps: w.to_array(),
                        fragment: None,
                    });
                }
            }
        }

        // Bottom slice slider
        let (low, high) = doc.geometry.world_bounds();
        let mut slice_val = self.crosshair_lps[spec.axis];
        let mut slider_ui = ui.new_child(egui::UiBuilder::new().max_rect(slider_rect));
        slider_ui.horizontal(|ui| {
            ui.spacing_mut().slider_width = (slider_rect.width() - 16.0).max(40.0);
            let s = ui.add(
                egui::Slider::new(&mut slice_val, low[spec.axis]..=high[spec.axis])
                    .show_value(false),
            );
            if s.changed() {
                let mut next = self.crosshair_lps;
                next[spec.axis] = slice_val;
                self.set_crosshair(doc, next);
            }
        });

        painter.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0, theme::BORDER_SUBTLE),
            StrokeKind::Inside,
        );
    }

    fn show_3d_pane(
        &mut self,
        ui: &mut Ui,
        rect: Rect,
        doc: Option<&Document>,
        events: &mut Vec<ViewEvent>,
    ) {
        let footer_h = 22.0;
        let view_rect = Rect::from_min_max(rect.min, pos2(rect.max.x, rect.max.y - footer_h));
        let footer_rect = Rect::from_min_max(pos2(rect.min.x, view_rect.max.y), rect.max);

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, CornerRadius::ZERO, theme::CANVAS);
        painter.rect_filled(footer_rect, CornerRadius::ZERO, theme::WELL);
        painter.text(
            pos2(footer_rect.left() + 8.0, footer_rect.center().y),
            Align2::LEFT_CENTER,
            &self.view_label,
            FontId::proportional(11.5),
            theme::TEXT_SECONDARY,
        );

        let resp = ui.allocate_rect(view_rect, Sense::click_and_drag());

        if let Some(doc) = doc {
            // Handle 3D interactions (gizmo, pick, orbit, pan, zoom)
            let vw = f64::from(view_rect.width().max(1.0));
            let vh = f64::from(view_rect.height().max(1.0));

            let scroll_y = if resp.hovered() {
                ui.input(|i| i.smooth_scroll_delta.y)
            } else {
                0.0
            };
            if scroll_y.abs() > 0.1 {
                self.camera.zoom(1.21_f64.powf(f64::from(scroll_y) / 40.0));
            }

            // Cut-plane gizmo hit-testing & dragging
            let mut gizmo_consumed = false;
            if self.plane_gizmo.enabled {
                let bounds = doc.geometry.world_bounds();
                let origin_uv = self
                    .camera
                    .project_normalized(self.plane_gizmo.origin_lps, vw, vh);
                let tip_uv =
                    self.camera
                        .project_normalized(self.plane_gizmo.tip_position(bounds), vw, vh);
                let to_pos = |uv: [f32; 2]| {
                    pos2(
                        view_rect.left() + uv[0] * view_rect.width(),
                        view_rect.top() + uv[1] * view_rect.height(),
                    )
                };

                if resp.drag_started_by(PointerButton::Primary)
                    && let Some(pos) = resp.interact_pointer_pos()
                {
                    if let Some(tuv) = tip_uv
                        && to_pos(tuv).distance(pos) <= 14.0
                    {
                        self.plane_gizmo.drag = Some(GizmoDrag::RotateNormal);
                    } else if let Some(ouv) = origin_uv
                        && to_pos(ouv).distance(pos) <= 14.0
                    {
                        let u = f64::from(pos.x - view_rect.left()) / vw;
                        let v = f64::from(pos.y - view_rect.top()) / vh;
                        let (ro, rd) = self.camera.ray_for_normalized(u, v, vw, vh);
                        self.plane_gizmo.drag = Some(GizmoDrag::TranslateOrigin);
                        self.plane_gizmo.drag_start_origin = self.plane_gizmo.origin_lps;
                        self.plane_gizmo.drag_start_ray_t = closest_point_on_axis(
                            ro,
                            rd,
                            self.plane_gizmo.origin_lps,
                            self.plane_gizmo.normal_lps,
                        );
                    }
                }
                if let Some(mode) = self.plane_gizmo.drag {
                    gizmo_consumed = true;
                    if resp.dragged_by(PointerButton::Primary)
                        && let Some(pos) = resp.interact_pointer_pos()
                    {
                        let u = f64::from(pos.x - view_rect.left()) / vw;
                        let v = f64::from(pos.y - view_rect.top()) / vh;
                        let (ro, rd) = self.camera.ray_for_normalized(u, v, vw, vh);
                        match mode {
                            GizmoDrag::TranslateOrigin => {
                                let t = closest_point_on_axis(
                                    ro,
                                    rd,
                                    self.plane_gizmo.drag_start_origin,
                                    self.plane_gizmo.normal_lps,
                                );
                                let delta = t - self.plane_gizmo.drag_start_ray_t;
                                self.plane_gizmo.origin_lps = self.plane_gizmo.drag_start_origin
                                    + self.plane_gizmo.normal_lps.normalize_or_zero() * delta;
                            }
                            GizmoDrag::RotateNormal => {
                                // Project ray onto plane through origin perpendicular to camera forward
                                let (_, _, forward) = self.camera.basis();
                                let denom = rd.dot(forward);
                                if denom.abs() > 1e-8 {
                                    let s = (self.plane_gizmo.origin_lps - ro).dot(forward) / denom;
                                    let hit = ro + rd * s;
                                    let dir =
                                        (hit - self.plane_gizmo.origin_lps).normalize_or_zero();
                                    if dir.length_squared() > 0.5 {
                                        self.plane_gizmo.normal_lps = dir;
                                    }
                                }
                            }
                        }
                    }
                    if resp.drag_stopped_by(PointerButton::Primary) {
                        self.plane_gizmo.drag = None;
                        events.push(ViewEvent::PlaneChanged {
                            origin_lps: self.plane_gizmo.origin_lps.to_array(),
                            normal_lps: self.plane_gizmo.normal_lps.to_array(),
                        });
                    }
                }
            }

            if !gizmo_consumed {
                let shift = ui.input(|i| i.modifiers.shift);
                if resp.dragged_by(PointerButton::Middle)
                    || (shift && resp.dragged_by(PointerButton::Primary))
                {
                    let d = resp.drag_delta();
                    self.camera.pan(f64::from(d.x), f64::from(d.y), vh);
                } else if resp.dragged_by(PointerButton::Primary) {
                    let d = resp.drag_delta();
                    let up = export_direction(doc, [0.0, 0.0, 1.0]);
                    self.camera
                        .orbit(f64::from(d.x) * 0.008, f64::from(d.y) * 0.008, up);
                } else if resp.clicked_by(PointerButton::Primary)
                    && self.tool.can_pick_3d()
                    && let Some(pos) = resp.interact_pointer_pos()
                {
                    let u = f64::from(pos.x - view_rect.left()) / vw;
                    let v = f64::from(pos.y - view_rect.top()) / vh;
                    let (ro, rd) = self.camera.ray_for_normalized(u, v, vw, vh);
                    let idx = usize::from(self.fragment_mode);
                    if let Some(cache) = &self.gpu_cache[idx] {
                        let active_transforms = if self.fragment_mode {
                            &self.transforms
                        } else {
                            &BTreeMap::new()
                        };
                        let vis_map = &self.visibility[idx];
                        if let Some(hit) = pick_scene(
                            &cache.meshes,
                            &cache.bvhs,
                            active_transforms,
                            |l| *vis_map.get(&l).unwrap_or(&true),
                            ro,
                            rd,
                        ) {
                            self.last_pick_fragment = Some(hit.label);
                            self.set_crosshair(doc, hit.baseline_lps);
                            events.push(ViewEvent::PointPicked {
                                world_lps: hit.baseline_lps.to_array(),
                                fragment: Some(hit.label),
                            });
                        }
                    }
                }
            }

            // Render 3D scene via wgpu
            let ppp = ui.ctx().pixels_per_point();
            let px_w = ((view_rect.width() * ppp).round() as u32).clamp(1, 4096);
            let px_h = ((view_rect.height() * ppp).round() as u32).clamp(1, 4096);
            self.render_3d_texture(px_w, px_h, doc);
            if let Some(tid) = self.tex_id {
                painter.image(
                    tid,
                    view_rect,
                    Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }

            // Paint gizmo handles and 2D screen-space labels for pivot & landmarks
            let clipped = ui.painter_at(view_rect);
            if self.plane_gizmo.enabled {
                let bounds = doc.geometry.world_bounds();
                let to_pos = |uv: [f32; 2]| {
                    pos2(
                        view_rect.left() + uv[0] * view_rect.width(),
                        view_rect.top() + uv[1] * view_rect.height(),
                    )
                };
                if let Some(ouv) =
                    self.camera
                        .project_normalized(self.plane_gizmo.origin_lps, vw, vh)
                {
                    let p = to_pos(ouv);
                    clipped.circle_filled(p, 5.5, Color32::from_rgb(255, 235, 70));
                    clipped.circle_stroke(p, 5.5, Stroke::new(1.5, Color32::BLACK));
                }
                if let Some(tuv) =
                    self.camera
                        .project_normalized(self.plane_gizmo.tip_position(bounds), vw, vh)
                {
                    let p = to_pos(tuv);
                    clipped.circle_filled(p, 6.0, Color32::from_rgb(255, 196, 48));
                    clipped.circle_stroke(p, 6.0, Stroke::new(1.5, Color32::BLACK));
                }
            }
            for (name, world) in &self.landmarks {
                draw_3d_badge(
                    &clipped,
                    &self.camera,
                    view_rect,
                    name,
                    *world,
                    Color32::WHITE,
                );
            }
            if let Some(pivot) = self.pivot_lps {
                draw_3d_badge(
                    &clipped,
                    &self.camera,
                    view_rect,
                    "Pivot",
                    pivot,
                    Color32::from_rgb(255, 239, 98),
                );
            }
        }

        painter.rect_stroke(
            rect,
            CornerRadius::ZERO,
            Stroke::new(1.0, theme::BORDER_SUBTLE),
            StrokeKind::Inside,
        );
    }

    fn render_3d_texture(&mut self, width: u32, height: u32, doc: &Document) {
        let (Some(renderer), Some(rs)) = (&self.renderer, &self.render_state) else {
            return;
        };
        if self.tex_size != (width, height) || self.color_tex.is_none() {
            let (color, depth) = renderer.create_targets(width, height);
            let view = color.create_view(&Default::default());
            let mut egui_renderer = rs.renderer.write();
            if let Some(id) = self.tex_id {
                egui_renderer.update_egui_texture_from_wgpu_texture(
                    &rs.device,
                    &view,
                    wgpu::FilterMode::Linear,
                    id,
                );
            } else {
                self.tex_id = Some(egui_renderer.register_native_texture(
                    &rs.device,
                    &view,
                    wgpu::FilterMode::Linear,
                ));
            }
            self.color_tex = Some(color);
            self.depth_tex = Some(depth);
            self.tex_size = (width, height);
        }

        let (Some(color_tex), Some(depth_tex)) = (&self.color_tex, &self.depth_tex) else {
            return;
        };
        let idx = usize::from(self.fragment_mode);
        let mut draws: Vec<DrawCall<'_>> = Vec::new();
        if let Some(cache) = &self.gpu_cache[idx] {
            let vis = &self.visibility[idx];
            for (&label, gpu_mesh) in &cache.gpu_meshes {
                if !*vis.get(&label).unwrap_or(&true) {
                    continue;
                }
                let model = if self.fragment_mode {
                    self.transforms
                        .get(&label)
                        .copied()
                        .unwrap_or(DMat4::IDENTITY)
                } else {
                    DMat4::IDENTITY
                };
                let color = if self.fragment_mode {
                    fragment_color(label)
                } else {
                    anatomy_color(label)
                };
                draws.push(DrawCall {
                    mesh: gpu_mesh,
                    model,
                    color,
                    alpha: 1.0,
                    wireframe: false,
                });
                if self.show_baseline {
                    draws.push(DrawCall {
                        mesh: gpu_mesh,
                        model: DMat4::IDENTITY,
                        color: [0.85, 0.85, 0.85],
                        alpha: 0.22,
                        wireframe: true,
                    });
                }
            }
        }
        let (gizmo_tris, gizmo_lines) =
            self.plane_gizmo.build_geometry(doc.geometry.world_bounds());
        renderer.render(
            color_tex,
            depth_tex,
            &self.camera,
            &draws,
            &gizmo_tris,
            &gizmo_lines,
        );
    }
}

fn draw_slice_marker(
    painter: &Painter,
    slice: &SliceView,
    content: Rect,
    crosshair: DVec3,
    name: &str,
    world: DVec3,
    color: Color32,
) {
    let pos = slice.world_to_screen(world, content);
    if !content.contains(pos) {
        return;
    }
    let dist = world[slice.spec().axis] - crosshair[slice.spec().axis];
    let text = if dist.abs() < 0.05 {
        name.to_string()
    } else {
        format!("{name} ({dist:+.1} mm off slice)")
    };
    painter.circle_stroke(pos, 5.0, Stroke::new(3.0, Color32::BLACK));
    painter.circle_stroke(pos, 5.0, Stroke::new(1.8, color));
    let galley = painter.layout_no_wrap(text, FontId::proportional(11.0), color);
    let badge = Rect::from_min_size(pos + vec2(8.0, -9.0), galley.size() + vec2(8.0, 4.0));
    painter.rect_filled(badge, CornerRadius::same(3), theme::OVERLAY_BG);
    painter.galley(badge.min + vec2(4.0, 2.0), galley, color);
}

fn draw_3d_badge(
    painter: &Painter,
    camera: &Camera3d,
    rect: Rect,
    name: &str,
    world: DVec3,
    color: Color32,
) {
    let Some(uv) = camera.project_normalized(
        world,
        f64::from(rect.width().max(1.0)),
        f64::from(rect.height().max(1.0)),
    ) else {
        return;
    };
    let pos = pos2(
        rect.left() + uv[0] * rect.width(),
        rect.top() + uv[1] * rect.height(),
    );
    if !rect.contains(pos) {
        return;
    }
    painter.circle_filled(pos, 3.5, color);
    painter.circle_stroke(pos, 3.5, Stroke::new(1.2, Color32::BLACK));
    let galley = painter.layout_no_wrap(name.to_string(), FontId::proportional(11.5), color);
    let badge = Rect::from_min_size(pos + vec2(8.0, -10.0), galley.size() + vec2(8.0, 4.0));
    painter.rect_filled(badge, CornerRadius::same(3), theme::OVERLAY_BG);
    painter.galley(badge.min + vec2(4.0, 2.0), galley, color);
}

/// Closest parameter `t` along axis `(axis_origin + t * axis_dir)` to ray `(ray_origin + s * ray_dir)`.
fn closest_point_on_axis(
    ray_origin: DVec3,
    ray_dir: DVec3,
    axis_origin: DVec3,
    axis_dir: DVec3,
) -> f64 {
    let u = axis_dir.normalize_or_zero();
    let v = ray_dir.normalize_or_zero();
    let w0 = axis_origin - ray_origin;
    let b = u.dot(v);
    let d = u.dot(w0);
    let e = v.dot(w0);
    let denom = 1.0 - b * b;
    if denom.abs() < 1e-8 {
        -d
    } else {
        (b * e - d) / denom
    }
}

/// Suppresses unused warning if `RichText` is not needed inside this module.
#[allow(dead_code)]
fn _use_richtext(_: RichText) {}
