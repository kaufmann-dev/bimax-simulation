//! Offscreen scenario rendering, contact sheets, slice resampling, and 3D/slice picking.

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};
use glam::{DMat4, DVec3};
use image::{Rgba, RgbaImage};
use rayon::prelude::*;
use serde::Serialize;

use crate::{
    bvh::{Bvh, pick_scene},
    engine::fragment_transforms,
    error::{JawShiftError, Result},
    geometry::{Geometry, euler_xyz_to_mat3},
    model::{Document, fragment_color},
    render::{Camera3d, DrawCall, GpuMesh, Renderer, transform_box},
    surfaces::Mesh,
};

pub const EXPORT_IMAGE_SIZE: u32 = 2048;
pub const REPORT_IMAGE_SIZE: u32 = 1600;

#[derive(Clone, Copy, Debug)]
pub struct ViewSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub direction: [f64; 3],
    pub up: [f64; 3],
}

pub const EXPORT_VIEWS: [ViewSpec; 4] = [
    ViewSpec {
        id: "right",
        label: "Right",
        direction: [1.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
    },
    ViewSpec {
        id: "left",
        label: "Left",
        direction: [-1.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
    },
    ViewSpec {
        id: "front",
        label: "Front",
        direction: [0.0, 1.0, 0.0],
        up: [0.0, 0.0, 1.0],
    },
    ViewSpec {
        id: "birds-eye",
        label: "Bird's-eye",
        // cos(40°) ≈ 0.7660444431, sin(40°) ≈ 0.6427876097
        direction: [0.0, 0.766_044_443_118_978, 0.642_787_609_686_539_3],
        up: [0.0, 0.0, 1.0],
    },
];

pub const REPORT_VIEWS: [ViewSpec; 6] = [
    EXPORT_VIEWS[0],
    EXPORT_VIEWS[2],
    EXPORT_VIEWS[1],
    ViewSpec {
        id: "front-right",
        label: "Front-right oblique",
        direction: [
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
        ],
        up: [0.0, 0.0, 1.0],
    },
    ViewSpec {
        id: "front-left",
        label: "Front-left oblique",
        direction: [
            -std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
        ],
        up: [0.0, 0.0, 1.0],
    },
    ViewSpec {
        id: "inferior",
        label: "Inferior",
        direction: [0.0, 0.0, -1.0],
        up: [0.0, 1.0, 0.0],
    },
];

pub const VIEW_NAMES: [&str; 7] = [
    "right",
    "left",
    "front",
    "birds-eye",
    "axial",
    "coronal",
    "sagittal",
];

pub const PREVIEW_VIEWS: [&str; 8] = [
    "contact-sheet",
    "right",
    "left",
    "front",
    "birds-eye",
    "axial",
    "coronal",
    "sagittal",
];

/// Converts a planning-frame direction into a normalized LPS direction honoring `doc.view_angles`.
pub fn export_direction(doc: &Document, planning_vec: [f64; 3]) -> DVec3 {
    let origin = doc.plan_to_world(DVec3::ZERO);
    let rot = euler_xyz_to_mat3(doc.view_angles);
    let rotated = rot.transpose() * DVec3::from_array(planning_vec);
    let dir = doc.plan_to_world(rotated) - origin;
    dir.normalize_or_zero()
}

/// Nearest-neighbor voxel lookup without negative indexing outside the volume.
#[inline]
pub fn sample_voxel(geometry: &Geometry, inv_affine: &DMat4, world: DVec3) -> Option<usize> {
    let idx = inv_affine.transform_point3(world);
    let ix = (idx.x + 0.5).floor() as isize;
    let iy = (idx.y + 0.5).floor() as isize;
    let iz = (idx.z + 0.5).floor() as isize;
    let [nz, ny, nx] = geometry.shape;
    if ix < 0 || iy < 0 || iz < 0 || ix >= nx as isize || iy >= ny as isize || iz >= nz as isize {
        None
    } else {
        Some((iz as usize * ny + iy as usize) * nx + ix as usize)
    }
}

pub fn save_png(image: &RgbaImage, path: &Path) -> Result<()> {
    image
        .save(path)
        .map_err(|e| JawShiftError::render(format!("Could not write {}: {e}", path.display())))
}

/// Composes four equal-sized square views into a 2×2 labelled contact sheet.
pub fn contact_sheet(images: &[(String, RgbaImage)]) -> Result<RgbaImage> {
    if images.len() != 4 {
        return Err(JawShiftError::render(
            "Contact sheet requires exactly 4 views.",
        ));
    }
    let size = images[0].1.width();
    let mut sheet = RgbaImage::from_pixel(size * 2, size * 2, Rgba([0, 0, 0, 255]));
    let scale = f64::from(size) / f64::from(EXPORT_IMAGE_SIZE);
    let font_px = (38.0 * scale).round().max(12.0) as f32;
    let pad = (18.0 * scale).round().max(6.0) as u32;
    let box_w = (290.0 * scale).round().max(80.0) as u32;
    let box_h = (58.0 * scale).round().max(f64::from(font_px) + 8.0) as u32;

    let font = FontRef::try_from_slice(include_bytes!("../assets/fonts/Inter-Bold.ttf"))
        .map_err(|_| JawShiftError::render("Could not parse bundled Inter-Bold font."))?;

    for (index, (label, img)) in images.iter().enumerate() {
        let ox = ((index % 2) as u32) * size;
        let oy = ((index / 2) as u32) * size;
        image::imageops::overlay(&mut sheet, img, i64::from(ox), i64::from(oy));
        fill_rect_alpha(&mut sheet, ox + pad, oy + pad, box_w, box_h, [0, 0, 0, 190]);
        let tx = (ox + pad) as f32 + box_h as f32 * 0.24;
        let baseline_y = (oy + pad) as f32 + box_h as f32 * 0.71;
        draw_text_rgba(
            &mut sheet,
            &font,
            font_px,
            tx,
            baseline_y,
            label,
            [255, 255, 255],
        );
    }
    Ok(sheet)
}

fn fill_rect_alpha(img: &mut RgbaImage, x0: u32, y0: u32, w: u32, h: u32, rgba: [u8; 4]) {
    let a = f32::from(rgba[3]) / 255.0;
    let inv = 1.0 - a;
    let max_x = (x0 + w).min(img.width());
    let max_y = (y0 + h).min(img.height());
    for y in y0..max_y {
        for x in x0..max_x {
            let p = img.get_pixel_mut(x, y);
            p[0] = (f32::from(p[0]) * inv + f32::from(rgba[0]) * a).round() as u8;
            p[1] = (f32::from(p[1]) * inv + f32::from(rgba[1]) * a).round() as u8;
            p[2] = (f32::from(p[2]) * inv + f32::from(rgba[2]) * a).round() as u8;
            p[3] = 255;
        }
    }
}

fn draw_text_rgba(
    img: &mut RgbaImage,
    font: &FontRef<'_>,
    px: f32,
    start_x: f32,
    baseline_y: f32,
    text: &str,
    rgb: [u8; 3],
) {
    let scaled = font.as_scaled(PxScale::from(px));
    let mut caret = start_x;
    let mut prev = None;
    for ch in text.chars() {
        let gid = font.glyph_id(ch);
        if let Some(p) = prev {
            caret += scaled.kern(p, gid);
        }
        prev = Some(gid);
        let glyph = gid.with_scale_and_position(PxScale::from(px), point(caret, baseline_y));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            outlined.draw(|gx, gy, cov| {
                let x = bounds.min.x as i32 + gx as i32;
                let y = bounds.min.y as i32 + gy as i32;
                if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < img.height() {
                    let a = cov.clamp(0.0, 1.0);
                    let p = img.get_pixel_mut(x as u32, y as u32);
                    p[0] = (f32::from(p[0]) * (1.0 - a) + f32::from(rgb[0]) * a).round() as u8;
                    p[1] = (f32::from(p[1]) * (1.0 - a) + f32::from(rgb[1]) * a).round() as u8;
                    p[2] = (f32::from(p[2]) * (1.0 - a) + f32::from(rgb[2]) * a).round() as u8;
                    p[3] = 255;
                }
            });
        }
        caret += scaled.h_advance(gid);
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct PickResult {
    pub fragment: String,
    pub point: [f64; 3],
    pub coordinates: &'static str,
}

struct GpuState {
    renderer: Renderer,
    gpu_meshes: BTreeMap<u8, GpuMesh>,
}

/// Prepared fragment scene of the active scenario for offscreen renders and picking.
pub struct Scene {
    pub doc: Document,
    pub meshes: BTreeMap<u8, Mesh>,
    pub bvhs: BTreeMap<u8, Bvh>,
    pub transforms: BTreeMap<u8, DMat4>,
    pub hidden: BTreeSet<u8>,
    gpu: RefCell<Option<GpuState>>,
}

impl Scene {
    pub fn new_headless(
        doc: Document,
        meshes: BTreeMap<u8, Mesh>,
        hidden: BTreeSet<u8>,
    ) -> Result<Self> {
        if doc.fragments.is_none() {
            return Err(JawShiftError::validation(
                "Prepare the scenario's cut combination first.",
            ));
        }
        let transforms = fragment_transforms(&doc)?;
        let bvhs: BTreeMap<u8, Bvh> = meshes
            .par_iter()
            .map(|(&label, mesh)| (label, Bvh::build(mesh)))
            .collect();
        Ok(Self {
            doc,
            meshes,
            bvhs,
            transforms,
            hidden,
            gpu: RefCell::new(None),
        })
    }

    pub fn is_visible(&self, label: u8) -> bool {
        self.meshes.contains_key(&label) && !self.hidden.contains(&label)
    }

    pub fn visible_labels(&self) -> Result<Vec<u8>> {
        let labels: Vec<u8> = self
            .meshes
            .keys()
            .copied()
            .filter(|&l| !self.hidden.contains(&l))
            .collect();
        if labels.is_empty() {
            return Err(JawShiftError::validation(
                "Select at least one visible structure before rendering.",
            ));
        }
        Ok(labels)
    }

    pub fn visible_bounds(&self, baseline: bool) -> Result<(DVec3, DVec3)> {
        let labels = self.visible_labels()?;
        let mut low = DVec3::splat(f64::INFINITY);
        let mut high = DVec3::splat(f64::NEG_INFINITY);
        for label in labels {
            let (ml, mh) = self.meshes[&label].bounds();
            let mat = if baseline {
                DMat4::IDENTITY
            } else {
                self.transforms
                    .get(&label)
                    .copied()
                    .unwrap_or(DMat4::IDENTITY)
            };
            let (tl, th) = transform_box(mat, ml, mh);
            low = low.min(tl);
            high = high.max(th);
        }
        Ok((low, high))
    }

    /// Visible bounds covering both baseline and moved positions.
    pub fn comparison_bounds(&self) -> Result<(DVec3, DVec3)> {
        let (ml, mh) = self.visible_bounds(false)?;
        let (bl, bh) = self.visible_bounds(true)?;
        Ok((ml.min(bl), mh.max(bh)))
    }

    pub fn camera_for(&self, spec: ViewSpec, low: DVec3, high: DVec3) -> Camera3d {
        let center = (low + high) * 0.5;
        let extent = high - low;
        let max_axis = extent.x.max(extent.y).max(extent.z).max(1.0);
        let diag = extent.length().max(1.0);
        let dir = export_direction(&self.doc, spec.direction);
        let up = export_direction(&self.doc, spec.up);
        Camera3d::from_view(center, dir, up, diag * 0.55, max_axis * 2.0)
    }

    fn ensure_gpu(&self) -> Result<()> {
        let mut slot = self.gpu.borrow_mut();
        if slot.is_none() {
            let renderer = Renderer::new_headless()?;
            let gpu_meshes = self
                .meshes
                .iter()
                .map(|(&label, mesh)| (label, renderer.upload_mesh(mesh, false)))
                .collect();
            *slot = Some(GpuState {
                renderer,
                gpu_meshes,
            });
        }
        Ok(())
    }

    pub fn render_views(
        &self,
        views: &[ViewSpec],
        size: u32,
        baseline: bool,
        bounds: Option<(DVec3, DVec3)>,
    ) -> Result<Vec<(String, RgbaImage)>> {
        let (low, high) = match bounds {
            Some(b) => b,
            None => self.visible_bounds(baseline)?,
        };
        let visible = self.visible_labels()?;
        self.ensure_gpu()?;
        let guard = self.gpu.borrow();
        let state = guard.as_ref().unwrap();
        let (color_tex, depth_tex) = state.renderer.create_targets(size, size);

        let draws: Vec<DrawCall<'_>> = visible
            .iter()
            .map(|&label| DrawCall {
                mesh: &state.gpu_meshes[&label],
                model: if baseline {
                    DMat4::IDENTITY
                } else {
                    self.transforms
                        .get(&label)
                        .copied()
                        .unwrap_or(DMat4::IDENTITY)
                },
                color: fragment_color(label),
                alpha: 1.0,
                wireframe: false,
            })
            .collect();

        let mut rendered = Vec::with_capacity(views.len());
        for &spec in views {
            let camera = self.camera_for(spec, low, high);
            state
                .renderer
                .render(&color_tex, &depth_tex, &camera, &draws, &[], &[]);
            let img = state.renderer.read_rgba(&color_tex)?;
            rendered.push((spec.label.to_string(), img));
        }
        Ok(rendered)
    }

    pub fn export_scenario_images(&self, output_dir: &Path) -> Result<Vec<PathBuf>> {
        self.export_scenario_images_with_size(output_dir, EXPORT_IMAGE_SIZE)
    }

    pub fn export_scenario_images_with_size(
        &self,
        output_dir: &Path,
        size: u32,
    ) -> Result<Vec<PathBuf>> {
        let _ = self.visible_labels()?;
        let destination = if output_dir.is_absolute() {
            output_dir.to_path_buf()
        } else {
            std::env::current_dir()?.join(output_dir)
        };
        if fs::symlink_metadata(&destination).is_ok() {
            return Err(JawShiftError::validation(
                "Image export destination must be a new folder.",
            ));
        }
        let parent = destination
            .parent()
            .ok_or_else(|| JawShiftError::validation("Invalid image export folder."))?;
        fs::create_dir_all(parent)?;
        let temp_dir = tempfile::Builder::new()
            .prefix(".jawshift-image-export-")
            .tempdir_in(parent)?;

        let rendered = self.render_views(&EXPORT_VIEWS, size, false, None)?;
        for (spec, (_, image)) in EXPORT_VIEWS.iter().zip(rendered.iter()) {
            save_png(image, &temp_dir.path().join(format!("{}.png", spec.id)))?;
        }
        let sheet = contact_sheet(&rendered)?;
        save_png(&sheet, &temp_dir.path().join("contact-sheet.png"))?;

        let temp_path = temp_dir.keep();
        if let Err(err) = fs::rename(&temp_path, &destination) {
            let _ = fs::remove_dir_all(&temp_path);
            return Err(JawShiftError::Io(err));
        }

        let mut out: Vec<PathBuf> = EXPORT_VIEWS
            .iter()
            .map(|spec| destination.join(format!("{}.png", spec.id)))
            .collect();
        out.push(destination.join("contact-sheet.png"));
        Ok(out)
    }

    pub fn preview(&self, view: &str, size: u32, position: Option<f64>) -> Result<RgbaImage> {
        if view == "contact-sheet" {
            let rendered = self.render_views(&EXPORT_VIEWS, (size / 2).max(1), false, None)?;
            return contact_sheet(&rendered);
        }
        if matches!(view, "axial" | "coronal" | "sagittal") {
            return Ok(self.render_slice(view, size, position)?.0);
        }
        if let Some(&spec) = EXPORT_VIEWS.iter().find(|v| v.id == view) {
            return Ok(self.render_views(&[spec], size, false, None)?.remove(0).1);
        }
        Err(JawShiftError::validation(format!(
            "Unknown view {view:?}; use one of {}.",
            PREVIEW_VIEWS.join(", ")
        )))
    }

    pub fn pick(
        &self,
        view: &str,
        x: f64,
        y: f64,
        size: u32,
        position: Option<f64>,
    ) -> Result<PickResult> {
        if !VIEW_NAMES.contains(&view)
            || !x.is_finite()
            || !y.is_finite()
            || !(0.0..=1.0).contains(&x)
            || !(0.0..=1.0).contains(&y)
        {
            return Err(JawShiftError::validation(
                "Pick in a single view with normalized coordinates between 0 and 1.",
            ));
        }
        let (label, baseline_lps) = if matches!(view, "axial" | "coronal" | "sagittal") {
            let (_, labels, points) = self.render_slice(view, size, position)?;
            let row = ((y * f64::from(size)) as usize).min(size as usize - 1);
            let col = ((x * f64::from(size)) as usize).min(size as usize - 1);
            let idx = row * size as usize + col;
            (labels[idx], points[idx])
        } else {
            let spec = *EXPORT_VIEWS
                .iter()
                .find(|v| v.id == view)
                .ok_or_else(|| JawShiftError::validation("Unknown 3D view."))?;
            let (low, high) = self.visible_bounds(false)?;
            let camera = self.camera_for(spec, low, high);
            let (ray_origin, ray_dir) =
                camera.ray_for_normalized(x, y, f64::from(size), f64::from(size));
            let hit = pick_scene(
                &self.meshes,
                &self.bvhs,
                &self.transforms,
                |l| self.is_visible(l),
                ray_origin,
                ray_dir,
            )
            .ok_or_else(|| {
                JawShiftError::validation(
                    "No fragment at this image point. Pick a visible bone surface.",
                )
            })?;
            (hit.label, hit.baseline_lps)
        };
        if label == 0 {
            return Err(JawShiftError::validation(
                "No fragment at this image point.",
            ));
        }
        let descriptors = self.doc.fragment_descriptors()?;
        let desc = descriptors
            .get(&label)
            .ok_or_else(|| JawShiftError::validation("Unknown fragment label."))?;
        Ok(PickResult {
            fragment: desc.id.clone(),
            point: self.doc.world_to_plan(baseline_lps).to_array(),
            coordinates: "baseline planning Right/Anterior/Superior millimetres",
        })
    }

    fn render_slice(
        &self,
        name: &str,
        size: u32,
        position: Option<f64>,
    ) -> Result<(RgbaImage, Vec<u8>, Vec<DVec3>)> {
        let pos = position.filter(|p| p.is_finite()).ok_or_else(|| {
            JawShiftError::validation(
                "Slice views require a finite planning position in millimetres.",
            )
        })?;
        let (axis, u_axis, v_axis) = match name {
            "axial" => (2usize, 0usize, 1usize),
            "coronal" => (1, 0, 2),
            "sagittal" => (0, 1, 2),
            _ => return Err(JawShiftError::validation("Unknown slice view.")),
        };
        let rot = euler_xyz_to_mat3(self.doc.view_angles);
        let [nz, ny, nx] = self.doc.geometry.shape;
        let mut low = DVec3::splat(f64::INFINITY);
        let mut high = DVec3::splat(f64::NEG_INFINITY);
        for &cx in &[-0.5, nx as f64 - 0.5] {
            for &cy in &[-0.5, ny as f64 - 0.5] {
                for &cz in &[-0.5, nz as f64 - 0.5] {
                    let plan = self
                        .doc
                        .world_to_plan(self.doc.geometry.index_to_world(DVec3::new(cx, cy, cz)));
                    // Python: `corners @ rotation` = `rot.transpose() * plan`
                    let oriented = rot.transpose() * plan;
                    low = low.min(oriented);
                    high = high.max(oriented);
                }
            }
        }
        let extent = (high[u_axis] - low[u_axis])
            .max(high[v_axis] - low[v_axis])
            .max(1.0)
            * 1.2;
        let mid_u = 0.5 * (low[u_axis] + high[u_axis]);
        let mid_v = 0.5 * (low[v_axis] + high[v_axis]);
        let fragments = self.doc.fragments.as_ref().unwrap();
        let inv_geom = self.doc.geometry.inverse_affine();

        let visible_transforms: Vec<(u8, DMat4)> = self
            .meshes
            .keys()
            .copied()
            .filter(|&l| self.is_visible(l))
            .map(|l| {
                let inv = self
                    .transforms
                    .get(&l)
                    .copied()
                    .unwrap_or(DMat4::IDENTITY)
                    .inverse();
                (l, inv)
            })
            .collect();

        let doc = &self.doc;
        let sz = size as usize;
        let rows: Vec<(Vec<u8>, Vec<u8>, Vec<DVec3>)> = (0..sz)
            .into_par_iter()
            .map(|row| {
                let mut rgba = vec![0u8; sz * 4];
                let mut lbls = vec![0u8; sz];
                let mut pts = vec![DVec3::ZERO; sz];
                let cv = (row as f64 + 0.5) / sz as f64 * extent - extent * 0.5;
                for col in 0..sz {
                    let cu = (col as f64 + 0.5) / sz as f64 * extent - extent * 0.5;
                    let mut plane_pt = DVec3::ZERO;
                    plane_pt[axis] = pos;
                    plane_pt[u_axis] = mid_u + cu;
                    plane_pt[v_axis] = mid_v - cv;
                    // Python: `plane @ rotation.T` = `rot * plane_pt`
                    let moved_world = doc.plan_to_world(rot * plane_pt);
                    let mut chosen = 0u8;
                    let mut chosen_base = DVec3::ZERO;
                    for &(label, inv_mat) in &visible_transforms {
                        let base_lps = inv_mat.transform_point3(moved_world);
                        if let Some(flat) = sample_voxel(&doc.geometry, &inv_geom, base_lps)
                            && fragments[flat] == label
                        {
                            chosen = label;
                            chosen_base = base_lps;
                        }
                    }
                    lbls[col] = chosen;
                    pts[col] = chosen_base;
                    let off = col * 4;
                    if chosen != 0 {
                        let c = fragment_color(chosen);
                        rgba[off] = (c[0] * 255.0).round() as u8;
                        rgba[off + 1] = (c[1] * 255.0).round() as u8;
                        rgba[off + 2] = (c[2] * 255.0).round() as u8;
                    }
                    rgba[off + 3] = 255;
                }
                (rgba, lbls, pts)
            })
            .collect();

        let mut pixels = Vec::with_capacity(sz * sz * 4);
        let mut labels = Vec::with_capacity(sz * sz);
        let mut points = Vec::with_capacity(sz * sz);
        for (r_rgba, r_lbls, r_pts) in rows {
            pixels.extend_from_slice(&r_rgba);
            labels.extend_from_slice(&r_lbls);
            points.extend_from_slice(&r_pts);
        }
        let image = RgbaImage::from_raw(size, size, pixels)
            .ok_or_else(|| JawShiftError::render("Could not assemble slice image."))?;
        Ok((image, labels, points))
    }
}
