//! Volume operations in baseline LPS and planning RAS coordinates.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, BinaryHeap},
    ops::Range,
    path::Path,
};

use glam::{DMat4, DVec3};
use rayon::prelude::*;

use crate::{
    error::{CancellationToken, JawShiftError, MEMORY_BUDGET, Progress, Result, report},
    geometry::{euler_xyz_to_mat3, validate_frame, validate_vec3},
    model::{
        BoxRegion, BssoSide, Cut, CutGeometry, CutId, CutKind, Document, Motion, MotionTarget,
        Plane, ProximalId,
    },
    nifti::read_binary_nifti,
};

pub const CUT_SLAB_VOXELS: usize = 2_000_000;
const PLANE_EPS: f64 = 1e-8;

/// ZYX voxel region of interest (`start..end`, end-exclusive).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoxelRoi {
    pub z: Range<usize>,
    pub y: Range<usize>,
    pub x: Range<usize>,
}

impl VoxelRoi {
    pub fn validate(&self, shape: [usize; 3]) -> Result<()> {
        if self.z.start >= self.z.end
            || self.z.end > shape[0]
            || self.y.start >= self.y.end
            || self.y.end > shape[1]
            || self.x.start >= self.x.end
            || self.x.end > shape[2]
        {
            return Err(JawShiftError::validation(
                "Choose a nonempty region inside the volume with unit voxel steps.",
            ));
        }
        Ok(())
    }

    pub fn shape(&self) -> [usize; 3] {
        [
            self.z.end - self.z.start,
            self.y.end - self.y.start,
            self.x.end - self.x.start,
        ]
    }

    pub fn voxel_count(&self) -> usize {
        let s = self.shape();
        s[0] * s[1] * s[2]
    }
}

pub fn check_memory(doc: &Document, voxels: usize, bytes_per_voxel: u64) -> Result<()> {
    let mut baseline =
        (doc.source.len() + doc.anatomy.len() + doc.seeds.len() + doc.barriers.len()) as u64;
    if let Some(fragments) = &doc.fragments {
        baseline += fragments.len() as u64;
    }
    let estimate = baseline
        .saturating_add((doc.source.len() as u64).saturating_mul(2))
        .saturating_add((voxels as u64).saturating_mul(bytes_per_voxel));
    if estimate > MEMORY_BUDGET {
        return Err(JawShiftError::memory(
            "This operation exceeds the 16 GiB worker memory budget. \
             Select a smaller region and process it separately.",
        ));
    }
    Ok(())
}

pub fn foreground_bounds(mask: &[u8], shape: [usize; 3]) -> Result<VoxelRoi> {
    let [nz, ny, nx] = shape;
    let mut z_min = nz;
    let mut z_max = 0usize;
    let mut y_min = ny;
    let mut y_max = 0usize;
    let mut x_min = nx;
    let mut x_max = 0usize;
    let mut found = false;

    for z in 0..nz {
        let z_off = z * ny * nx;
        for y in 0..ny {
            let row = &mask[z_off + y * nx..z_off + (y + 1) * nx];
            if let Some(first) = row.iter().position(|&v| v != 0) {
                let last = row.iter().rposition(|&v| v != 0).unwrap();
                found = true;
                z_min = z_min.min(z);
                z_max = z_max.max(z);
                y_min = y_min.min(y);
                y_max = y_max.max(y);
                x_min = x_min.min(first);
                x_max = x_max.max(last);
            }
        }
    }
    if !found {
        return Err(JawShiftError::validation("The bone mask is empty."));
    }
    Ok(VoxelRoi {
        z: z_min..z_max + 1,
        y: y_min..y_max + 1,
        x: x_min..x_max + 1,
    })
}

/// Reads a scalar, nonempty 0/1 NIfTI volume and initializes a `Document` with default cuts.
pub fn load_volume(
    path: &Path,
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<Document> {
    let (geometry, source) = read_binary_nifti(path, progress, cancel)?;
    let anatomy = source.clone();
    let count = source.len();
    let source_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("volume.nii.gz")
        .to_string();
    let mut doc = Document::new(
        geometry,
        source,
        anatomy,
        vec![0u8; count],
        vec![0u8; count],
        source_name,
    );
    doc.cuts = default_cuts(&doc)?;
    report(progress, 1.0, "Binary bone volume ready");
    Ok(doc)
}

/// Axis-aligned planning RAS bounds of occupied voxel centres.
pub fn planning_bounds(doc: &Document) -> Result<(DVec3, DVec3)> {
    let roi = foreground_bounds(&doc.source, doc.geometry.shape)?;
    let mut low = DVec3::splat(f64::INFINITY);
    let mut high = DVec3::splat(f64::NEG_INFINITY);
    for &x in &[roi.x.start as f64, (roi.x.end - 1) as f64] {
        for &y in &[roi.y.start as f64, (roi.y.end - 1) as f64] {
            for &z in &[roi.z.start as f64, (roi.z.end - 1) as f64] {
                let p = doc.world_to_plan(doc.geometry.index_to_world(DVec3::new(x, y, z)));
                low = low.min(p);
                high = high.max(p);
            }
        }
    }
    Ok((low, high))
}

fn make_plane(origin: [f64; 3], normal: [f64; 3]) -> Plane {
    Plane { origin, normal }
}

fn default_lefort_geometry(low: DVec3, high: DVec3, level: u8) -> Result<CutGeometry> {
    let extent = high - low;
    let centre = (low + high) * 0.5;
    let region = BoxRegion {
        min: [low.x, low.y + extent.y * 0.35, low.z],
        max: [high.x, high.y, high.z],
    };
    let mut planes = BTreeMap::new();
    let mut groups = Vec::new();
    match level {
        1 => {
            planes.insert(
                "upper".into(),
                make_plane(
                    [centre.x, centre.y, low.z + extent.z * 0.43],
                    [0.0, 0.0, -1.0],
                ),
            );
            groups.push(vec!["upper".into()]);
        }
        2 | 3 => {
            let apex = low.z + extent.z * if level == 2 { 0.63 } else { 0.67 };
            let valley = low.z + extent.z * if level == 2 { 0.48 } else { 0.51 };
            let slope = (apex - valley) / (extent.x * 0.22).max(1e-6);
            let posterior_slope = extent.z * 0.24 / (extent.y * 0.28).max(1e-6);
            planes.insert(
                "left_oblique".into(),
                make_plane([centre.x, centre.y, apex], [slope, 0.0, -1.0]),
            );
            planes.insert(
                "right_oblique".into(),
                make_plane([centre.x, centre.y, apex], [-slope, 0.0, -1.0]),
            );
            planes.insert(
                "posterior".into(),
                make_plane(
                    [centre.x, low.y + extent.y * 0.35, low.z + extent.z * 0.43],
                    [0.0, posterior_slope, -1.0],
                ),
            );
            groups.push(vec![
                "left_oblique".into(),
                "right_oblique".into(),
                "posterior".into(),
            ]);
            if level == 3 {
                let wing_slope = extent.z * 0.16 / (extent.x * 0.22).max(1e-6);
                planes.insert(
                    "left_wing".into(),
                    make_plane(
                        [centre.x - extent.x * 0.22, centre.y, valley],
                        [-wing_slope, 0.0, -1.0],
                    ),
                );
                planes.insert(
                    "right_wing".into(),
                    make_plane(
                        [centre.x + extent.x * 0.22, centre.y, valley],
                        [wing_slope, 0.0, -1.0],
                    ),
                );
                planes.insert(
                    "wing_ceiling".into(),
                    make_plane(
                        [centre.x, centre.y, low.z + extent.z * 0.67],
                        [0.0, 0.0, -1.0],
                    ),
                );
                groups.push(vec![
                    "left_wing".into(),
                    "wing_ceiling".into(),
                    "posterior".into(),
                ]);
                groups.push(vec![
                    "right_wing".into(),
                    "wing_ceiling".into(),
                    "posterior".into(),
                ]);
            }
        }
        _ => {
            return Err(JawShiftError::validation(
                "Le Fort level must be I, II or III.",
            ));
        }
    }
    Ok(CutGeometry::Lefort {
        planes,
        groups,
        region,
    })
}

/// Seven project-local cut definitions; selecting them belongs to scenarios.
pub fn default_cuts(doc: &Document) -> Result<BTreeMap<CutId, Cut>> {
    let (low, high) = planning_bounds(doc)?;
    let extent = high - low;
    let centre = (low + high) * 0.5;

    let make_bsso_side = |sign: f64| BssoSide {
        front: make_plane(
            [centre.x, low.y + extent.y * 0.32, centre.z],
            [0.0, -1.0, 0.0],
        ),
        upper: make_plane(
            [centre.x, centre.y, low.z + extent.z * 0.28],
            [0.0, 0.0, 1.0],
        ),
        sagittal: make_plane(
            [centre.x + sign * extent.x * 0.23, centre.y, centre.z],
            [sign, 0.0, 0.0],
        ),
    };

    let bsso_geom = CutGeometry::Bsso {
        midline: centre.x,
        left: make_bsso_side(-1.0),
        right: make_bsso_side(1.0),
    };
    let genio_geom = CutGeometry::Genio {
        plane: make_plane(
            [centre.x, centre.y, low.z + extent.z * 0.13],
            [0.0, 0.0, -1.0],
        ),
        region: BoxRegion {
            min: [low.x, low.y + extent.y * 0.50, low.z],
            max: [high.x, high.y, high.z],
        },
    };

    let mut cuts = BTreeMap::new();
    for id in CutId::ALL {
        let geometry = match id.kind() {
            CutKind::Lefort => default_lefort_geometry(low, high, id.level())?,
            CutKind::Bsso => bsso_geom.clone(),
            CutKind::Genio => genio_geom.clone(),
        };
        cuts.insert(
            id,
            Cut {
                name: id.default_name().into(),
                kind: id.kind(),
                level: id.level(),
                geometry,
                confirmations: BTreeMap::new(),
                accepted: false,
                revision: 0,
            },
        );
    }
    Ok(cuts)
}

#[derive(Clone, Copy)]
struct ComponentInfo {
    z_min: usize,
    z_max: usize,
    y_min: usize,
    y_max: usize,
    x_min: usize,
    x_max: usize,
    /// Bitmask of seed labels (bit `c` set if seed label `c` appears in this component).
    seed_mask: u8,
}

#[derive(Clone, Copy, Debug)]
struct WatershedNode {
    dist: f32,
    seq: u64,
    index: usize,
    label: u8,
}

impl PartialEq for WatershedNode {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.seq == other.seq
    }
}

impl Eq for WatershedNode {}

impl PartialOrd for WatershedNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for WatershedNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by positive inside distance (= min-heap on -distance), FIFO on ties.
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// 1D Felzenszwalb-Huttenlocher exact squared Euclidean distance envelope with spacing `h`.
fn edt_1d(f: &[f64], out: &mut [f64], h: f64, v: &mut Vec<usize>, z: &mut Vec<f64>) {
    let w = h * h;
    v.clear();
    z.clear();
    for (q, &fq) in f.iter().enumerate() {
        if !fq.is_finite() {
            continue;
        }
        if v.is_empty() {
            v.push(q);
            z.push(f64::NEG_INFINITY);
            z.push(f64::INFINITY);
            continue;
        }
        loop {
            let p = *v.last().unwrap();
            let fp = f[p];
            let s =
                ((fq - fp) / w + (q * q) as f64 - (p * p) as f64) / (2.0 * (q as f64 - p as f64));
            if s <= *z.get(v.len() - 1).unwrap() {
                v.pop();
                z.pop();
                if v.is_empty() {
                    v.push(q);
                    z.clear();
                    z.push(f64::NEG_INFINITY);
                    z.push(f64::INFINITY);
                    break;
                }
            } else {
                v.push(q);
                *z.last_mut().unwrap() = s;
                z.push(f64::INFINITY);
                break;
            }
        }
    }
    if v.is_empty() {
        out.fill(f64::INFINITY);
        return;
    }
    let mut k = 0usize;
    for (q, dst) in out.iter_mut().enumerate() {
        let qf = q as f64;
        while z[k + 1] < qf {
            k += 1;
        }
        let p = v[k];
        let d = qf - p as f64;
        *dst = f[p] + w * d * d;
    }
}

/// Exact 3D anisotropic Euclidean distance transform (inside distance to background 0 in mm).
fn edt_3d_inside(mask: &[u8], shape: [usize; 3], spacing: [f64; 3]) -> Vec<f32> {
    let [nz, ny, nx] = shape;
    let total = nz * ny * nx;
    let mut d = vec![0.0f64; total];
    for (dst, &m) in d.iter_mut().zip(mask.iter()) {
        *dst = if m != 0 { f64::INFINITY } else { 0.0 };
    }

    // Pass 1: along X (spacing[0])
    d.par_chunks_mut(nx).for_each(|row| {
        let mut out = vec![0.0f64; nx];
        let mut v = Vec::with_capacity(nx);
        let mut z = Vec::with_capacity(nx + 1);
        edt_1d(row, &mut out, spacing[0], &mut v, &mut z);
        row.copy_from_slice(&out);
    });

    // Pass 2: along Y (spacing[1])
    let plane = ny * nx;
    d.par_chunks_mut(plane).for_each(|slice| {
        let mut col = vec![0.0f64; ny];
        let mut out = vec![0.0f64; ny];
        let mut v = Vec::with_capacity(ny);
        let mut z = Vec::with_capacity(ny + 1);
        for x in 0..nx {
            for y in 0..ny {
                col[y] = slice[y * nx + x];
            }
            edt_1d(&col, &mut out, spacing[1], &mut v, &mut z);
            for y in 0..ny {
                slice[y * nx + x] = out[y];
            }
        }
    });

    // Pass 3: along Z (spacing[2]), writing directly into f32 sqrt distances.
    let mut result = vec![0.0f32; total];
    let d_ref = &d;
    let rows_z: Vec<Vec<f32>> = (0..plane)
        .into_par_iter()
        .map(|xy| {
            let mut col = vec![0.0f64; nz];
            let mut out = vec![0.0f64; nz];
            let mut v = Vec::with_capacity(nz);
            let mut z_env = Vec::with_capacity(nz + 1);
            for z in 0..nz {
                col[z] = d_ref[z * plane + xy];
            }
            edt_1d(&col, &mut out, spacing[2], &mut v, &mut z_env);
            out.into_iter()
                .map(|sq| sq.max(0.0).sqrt() as f32)
                .collect()
        })
        .collect();
    for (xy, col) in rows_z.into_iter().enumerate() {
        for (z, val) in col.into_iter().enumerate() {
            result[z * plane + xy] = val;
        }
    }
    result
}

/// Preview seeded, face-connected anatomical separation on bone only.
pub fn separate(
    doc: &Document,
    roi: Option<VoxelRoi>,
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<Vec<u8>> {
    let shape = doc.geometry.shape;
    let roi = match roi {
        Some(r) => {
            r.validate(shape)?;
            r
        }
        None => foreground_bounds(&doc.source, shape)?,
    };
    let [rz, ry, rx] = roi.shape();
    let roi_count = roi.voxel_count();
    check_memory(doc, roi_count, 32)?;

    // Validate seeds inside ROI
    for z in roi.z.clone() {
        cancel.check()?;
        for y in roi.y.clone() {
            let base = (z * shape[1] + y) * shape[2];
            for x in roi.x.clone() {
                let idx = base + x;
                let seed = doc.seeds[idx];
                if !matches!(seed, 0 | 2 | 3 | 4) {
                    return Err(JawShiftError::validation(
                        "Separation seeds must identify skull, mandible, or excluded material.",
                    ));
                }
                if seed != 0 && doc.source[idx] == 0 {
                    return Err(JawShiftError::validation(
                        "Place separation seeds on bone voxels.",
                    ));
                }
            }
        }
    }

    report(progress, 0.05, "Finding connected bone components");
    let mut comp_labels = vec![0u32; roi_count];
    let mut components: Vec<ComponentInfo> = Vec::new();
    let mut stack: Vec<(usize, usize, usize)> = Vec::new();

    for lz in 0..rz {
        cancel.check()?;
        let gz = roi.z.start + lz;
        for ly in 0..ry {
            let gy = roi.y.start + ly;
            let g_row = (gz * shape[1] + gy) * shape[2];
            let l_row = (lz * ry + ly) * rx;
            for lx in 0..rx {
                let lidx = l_row + lx;
                if comp_labels[lidx] != 0 {
                    continue;
                }
                let gidx = g_row + roi.x.start + lx;
                if doc.source[gidx] == 0 || doc.barriers[gidx] != 0 {
                    continue;
                }
                let comp_id = (components.len() + 1) as u32;
                let mut info = ComponentInfo {
                    z_min: lz,
                    z_max: lz,
                    y_min: ly,
                    y_max: ly,
                    x_min: lx,
                    x_max: lx,
                    seed_mask: 0,
                };
                comp_labels[lidx] = comp_id;
                stack.push((lz, ly, lx));
                while let Some((cz, cy, cx)) = stack.pop() {
                    info.z_min = info.z_min.min(cz);
                    info.z_max = info.z_max.max(cz);
                    info.y_min = info.y_min.min(cy);
                    info.y_max = info.y_max.max(cy);
                    info.x_min = info.x_min.min(cx);
                    info.x_max = info.x_max.max(cx);
                    let cg = ((roi.z.start + cz) * shape[1] + (roi.y.start + cy)) * shape[2]
                        + (roi.x.start + cx);
                    let s = doc.seeds[cg];
                    if s != 0 {
                        info.seed_mask |= 1u8 << s;
                    }
                    let neighbors = [
                        (cz.wrapping_sub(1), cy, cx, cz > 0),
                        (cz + 1, cy, cx, cz + 1 < rz),
                        (cz, cy.wrapping_sub(1), cx, cy > 0),
                        (cz, cy + 1, cx, cy + 1 < ry),
                        (cz, cy, cx.wrapping_sub(1), cx > 0),
                        (cz, cy, cx + 1, cx + 1 < rx),
                    ];
                    for (nz, ny, nx, ok) in neighbors {
                        if !ok {
                            continue;
                        }
                        let nl = (nz * ry + ny) * rx + nx;
                        if comp_labels[nl] != 0 {
                            continue;
                        }
                        let ng = ((roi.z.start + nz) * shape[1] + (roi.y.start + ny)) * shape[2]
                            + (roi.x.start + nx);
                        if doc.source[ng] != 0 && doc.barriers[ng] == 0 {
                            comp_labels[nl] = comp_id;
                            stack.push((nz, ny, nx));
                        }
                    }
                }
                components.push(info);
            }
        }
    }

    let mut proposal = (*doc.anatomy).clone();
    // Inside ROI, reset to source (1 = unassigned bone, 0 = background)
    for z in roi.z.clone() {
        for y in roi.y.clone() {
            let base = (z * shape[1] + y) * shape[2];
            proposal[base + roi.x.start..base + roi.x.end]
                .copy_from_slice(&doc.source[base + roi.x.start..base + roi.x.end]);
        }
    }

    let total_comp = components.len().max(1);
    for (idx_comp, info) in components.iter().enumerate() {
        cancel.check()?;
        let comp_id = (idx_comp + 1) as u32;
        let classes = info.seed_mask.count_ones();
        if classes == 1 {
            let class_label = info.seed_mask.trailing_zeros() as u8;
            for lz in info.z_min..=info.z_max {
                for ly in info.y_min..=info.y_max {
                    let l_row = (lz * ry + ly) * rx;
                    let g_row = ((roi.z.start + lz) * shape[1] + (roi.y.start + ly)) * shape[2];
                    for lx in info.x_min..=info.x_max {
                        if comp_labels[l_row + lx] == comp_id {
                            proposal[g_row + roi.x.start + lx] = class_label;
                        }
                    }
                }
            }
        } else if classes > 1 {
            report(
                progress,
                0.15 + 0.75 * (idx_comp + 1) as f32 / total_comp as f32,
                "Separating competing anatomical seeds",
            );
            let bz = info.z_max - info.z_min + 1;
            let by = info.y_max - info.y_min + 1;
            let bx = info.x_max - info.x_min + 1;
            let pz = bz + 2;
            let py = by + 2;
            let px = bx + 2;
            let mut padded = vec![0u8; pz * py * px];
            for lz in 0..bz {
                for ly in 0..by {
                    let l_row = ((info.z_min + lz) * ry + (info.y_min + ly)) * rx + info.x_min;
                    let p_row = ((lz + 1) * py + (ly + 1)) * px + 1;
                    for lx in 0..bx {
                        if comp_labels[l_row + lx] == comp_id {
                            padded[p_row + lx] = 1;
                        }
                    }
                }
            }
            let dist_padded = edt_3d_inside(&padded, [pz, py, px], doc.geometry.spacing);
            drop(padded);

            // 6-connected marker-controlled watershed on -distance (max-heap on +distance)
            let box_len = bz * by * bx;
            let mut partition = vec![0u8; box_len];
            let mut heap: BinaryHeap<WatershedNode> = BinaryHeap::new();
            let mut seq = 0u64;

            for lz in 0..bz {
                for ly in 0..by {
                    let l_row = ((info.z_min + lz) * ry + (info.y_min + ly)) * rx + info.x_min;
                    let g_row = ((roi.z.start + info.z_min + lz) * shape[1]
                        + (roi.y.start + info.y_min + ly))
                        * shape[2]
                        + roi.x.start
                        + info.x_min;
                    let b_row = (lz * by + ly) * bx;
                    let p_row = ((lz + 1) * py + (ly + 1)) * px + 1;
                    for lx in 0..bx {
                        if comp_labels[l_row + lx] == comp_id {
                            let seed = doc.seeds[g_row + lx];
                            if seed != 0 {
                                let bidx = b_row + lx;
                                partition[bidx] = seed;
                                heap.push(WatershedNode {
                                    dist: dist_padded[p_row + lx],
                                    seq,
                                    index: bidx,
                                    label: seed,
                                });
                                seq += 1;
                            }
                        }
                    }
                }
            }

            while let Some(node) = heap.pop() {
                let cz = node.index / (by * bx);
                let rem = node.index % (by * bx);
                let cy = rem / bx;
                let cx = rem % bx;
                let neighbors = [
                    (cz.wrapping_sub(1), cy, cx, cz > 0),
                    (cz + 1, cy, cx, cz + 1 < bz),
                    (cz, cy.wrapping_sub(1), cx, cy > 0),
                    (cz, cy + 1, cx, cy + 1 < by),
                    (cz, cy, cx.wrapping_sub(1), cx > 0),
                    (cz, cy, cx + 1, cx + 1 < bx),
                ];
                for (nz, ny, nx, ok) in neighbors {
                    if !ok {
                        continue;
                    }
                    let nb = (nz * by + ny) * bx + nx;
                    if partition[nb] != 0 {
                        continue;
                    }
                    let nl = ((info.z_min + nz) * ry + (info.y_min + ny)) * rx + (info.x_min + nx);
                    if comp_labels[nl] != comp_id {
                        continue;
                    }
                    partition[nb] = node.label;
                    let np = ((nz + 1) * py + (ny + 1)) * px + (nx + 1);
                    heap.push(WatershedNode {
                        dist: dist_padded[np],
                        seq,
                        index: nb,
                        label: node.label,
                    });
                    seq += 1;
                }
            }

            for lz in 0..bz {
                for ly in 0..by {
                    let l_row = ((info.z_min + lz) * ry + (info.y_min + ly)) * rx + info.x_min;
                    let g_row = ((roi.z.start + info.z_min + lz) * shape[1]
                        + (roi.y.start + info.y_min + ly))
                        * shape[2]
                        + roi.x.start
                        + info.x_min;
                    let b_row = (lz * by + ly) * bx;
                    for lx in 0..bx {
                        if comp_labels[l_row + lx] == comp_id {
                            proposal[g_row + lx] = partition[b_row + lx];
                        }
                    }
                }
            }
        }
        if (idx_comp + 1) % 100 == 0 {
            report(
                progress,
                0.15 + 0.75 * (idx_comp + 1) as f32 / total_comp as f32,
                "Assigning bone islands",
            );
        }
    }

    assert_partition(&doc.source, &proposal, 4)?;
    report(progress, 1.0, "Separation preview ready");
    Ok(proposal)
}

/// Returns flat ZYX indices for the 6-connected bone component at voxel coordinate `xyz`.
pub fn component_indices(doc: &Document, xyz: [f64; 3]) -> Result<Vec<u32>> {
    validate_vec3(xyz, "Pick one finite XYZ voxel coordinate")?;
    let [nz, ny, nx] = doc.geometry.shape;
    let ix = xyz[0].round() as isize;
    let iy = xyz[1].round() as isize;
    let iz = xyz[2].round() as isize;
    if ix < 0 || iy < 0 || iz < 0 || ix >= nx as isize || iy >= ny as isize || iz >= nz as isize {
        return Err(JawShiftError::validation(
            "The selected voxel is outside the volume.",
        ));
    }
    let start = doc
        .geometry
        .flat_index(iz as usize, iy as usize, ix as usize);
    if doc.source[start] == 0 {
        return Ok(Vec::new());
    }
    check_memory(doc, doc.source.len(), 6)?;
    let mut visited = vec![false; doc.source.len()];
    let mut stack = vec![(iz as usize, iy as usize, ix as usize)];
    visited[start] = true;
    let mut indices = Vec::new();
    while let Some((z, y, x)) = stack.pop() {
        let flat = (z * ny + y) * nx + x;
        indices.push(flat as u32);
        let neighbors = [
            (z.wrapping_sub(1), y, x, z > 0),
            (z + 1, y, x, z + 1 < nz),
            (z, y.wrapping_sub(1), x, y > 0),
            (z, y + 1, x, y + 1 < ny),
            (z, y, x.wrapping_sub(1), x > 0),
            (z, y, x + 1, x + 1 < nx),
        ];
        for (nz_i, ny_i, nx_i, ok) in neighbors {
            if !ok {
                continue;
            }
            let nf = (nz_i * ny + ny_i) * nx + nx_i;
            if !visited[nf] && doc.source[nf] != 0 {
                visited[nf] = true;
                stack.push((nz_i, ny_i, nx_i));
            }
        }
    }
    indices.sort_unstable();
    Ok(indices)
}

/// Ensures `labels` owns every foreground voxel of `source` exactly once with values in `0..=max_label`.
pub fn assert_partition(source: &[u8], labels: &[u8], maximum_label: u8) -> Result<()> {
    if labels.len() != source.len() {
        return Err(JawShiftError::validation(
            "Partition labels must match the source grid.",
        ));
    }
    for (&s, &l) in source.iter().zip(labels.iter()) {
        if l > maximum_label {
            return Err(JawShiftError::validation(
                "The partition contains an invalid fragment label.",
            ));
        }
        if (s != 0) != (l != 0) {
            return Err(JawShiftError::validation(
                "The partition must preserve every source bone voxel and no background.",
            ));
        }
    }
    Ok(())
}

/// Counts occurrences of labels `0..=maximum_label` in parallel with bounded workspace.
pub fn label_counts(labels: &[u8], maximum_label: u8) -> Vec<u64> {
    let len = maximum_label as usize + 1;
    labels
        .par_chunks(1_000_000)
        .fold(
            || vec![0u64; len],
            |mut acc, chunk| {
                for &v in chunk {
                    if (v as usize) < len {
                        acc[v as usize] += 1;
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![0u64; len],
            |mut a, b| {
                for (dst, src) in a.iter_mut().zip(b) {
                    *dst += src;
                }
                a
            },
        )
}

pub fn validate_plane(plane: &Plane, name: &str) -> Result<(DVec3, DVec3)> {
    validate_vec3(plane.origin, &format!("{name} origin"))?;
    validate_vec3(plane.normal, &format!("{name} normal"))?;
    let n = DVec3::from_array(plane.normal);
    let len = n.length();
    if !len.is_finite() || len < 1e-8 {
        return Err(JawShiftError::validation(format!(
            "{name} normal must have a finite, nonzero length."
        )));
    }
    Ok((DVec3::from_array(plane.origin), n / len))
}

pub fn validate_region(region: &BoxRegion) -> Result<(DVec3, DVec3)> {
    validate_vec3(region.min, "Region minimum")?;
    validate_vec3(region.max, "Region maximum")?;
    if region.min[0] > region.max[0]
        || region.min[1] > region.max[1]
        || region.min[2] > region.max[2]
    {
        return Err(JawShiftError::validation(
            "Cut region minimum must not exceed maximum.",
        ));
    }
    Ok((DVec3::from_array(region.min), DVec3::from_array(region.max)))
}

pub fn validate_name(value: &str) -> bool {
    !value.trim().is_empty() && value.len() <= 256
}

pub fn validate_cut(cut: &Cut) -> Result<()> {
    match (cut.kind, &cut.geometry) {
        (
            CutKind::Lefort,
            CutGeometry::Lefort {
                planes,
                groups,
                region,
            },
        ) => {
            validate_region(region)?;
            if planes.is_empty() || planes.len() > 64 || !planes.keys().all(|k| validate_name(k)) {
                return Err(JawShiftError::validation(
                    "Le Fort cuts need between 1 and 64 named planes.",
                ));
            }
            for (k, p) in planes {
                validate_plane(p, &format!("Le Fort {k}"))?;
            }
            if groups.is_empty()
                || groups.len() > 64
                || groups
                    .iter()
                    .any(|g| g.is_empty() || g.iter().any(|k| !planes.contains_key(k)))
            {
                return Err(JawShiftError::validation(
                    "Le Fort groups must reference nonempty sets of named planes.",
                ));
            }
            Ok(())
        }
        (
            CutKind::Bsso,
            CutGeometry::Bsso {
                midline,
                left,
                right,
            },
        ) => {
            if !midline.is_finite() {
                return Err(JawShiftError::validation(
                    "The BSSO midline must be finite.",
                ));
            }
            for (side_name, side) in [("left", left), ("right", right)] {
                validate_plane(&side.front, &format!("BSSO {side_name} front"))?;
                validate_plane(&side.upper, &format!("BSSO {side_name} upper"))?;
                validate_plane(&side.sagittal, &format!("BSSO {side_name} sagittal"))?;
            }
            Ok(())
        }
        (CutKind::Genio, CutGeometry::Genio { plane, region }) => {
            validate_region(region)?;
            validate_plane(plane, "Genioplasty")?;
            Ok(())
        }
        _ => Err(JawShiftError::validation(format!(
            "Invalid {} cut definition.",
            cut.name
        ))),
    }
}

/// Pre-validated compiled representation of a single cut for fast point evaluation.
pub enum CompiledCut {
    Lefort {
        groups: Vec<Vec<(DVec3, DVec3)>>,
        min: DVec3,
        max: DVec3,
    },
    Bsso {
        midline: f64,
        left: [(DVec3, DVec3); 3],  // front, upper, sagittal
        right: [(DVec3, DVec3); 3], // front, upper, sagittal
    },
    Genio {
        plane: (DVec3, DVec3),
        min: DVec3,
        max: DVec3,
    },
}

impl CompiledCut {
    pub fn compile(cut: &Cut) -> Result<Self> {
        validate_cut(cut)?;
        match &cut.geometry {
            CutGeometry::Lefort {
                planes,
                groups,
                region,
            } => {
                let (min, max) = validate_region(region)?;
                let mut compiled_groups = Vec::with_capacity(groups.len());
                for group in groups {
                    let mut g = Vec::with_capacity(group.len());
                    for name in group {
                        g.push(validate_plane(&planes[name], name)?);
                    }
                    compiled_groups.push(g);
                }
                Ok(Self::Lefort {
                    groups: compiled_groups,
                    min,
                    max,
                })
            }
            CutGeometry::Bsso {
                midline,
                left,
                right,
            } => Ok(Self::Bsso {
                midline: *midline,
                left: [
                    validate_plane(&left.front, "BSSO left front")?,
                    validate_plane(&left.upper, "BSSO left upper")?,
                    validate_plane(&left.sagittal, "BSSO left sagittal")?,
                ],
                right: [
                    validate_plane(&right.front, "BSSO right front")?,
                    validate_plane(&right.upper, "BSSO right upper")?,
                    validate_plane(&right.sagittal, "BSSO right sagittal")?,
                ],
            }),
            CutGeometry::Genio { plane, region } => {
                let (min, max) = validate_region(region)?;
                Ok(Self::Genio {
                    plane: validate_plane(plane, "Genioplasty")?,
                    min,
                    max,
                })
            }
        }
    }

    #[inline]
    fn half_space(p: DVec3, origin: DVec3, normal: DVec3) -> bool {
        (p - origin).dot(normal) >= -PLANE_EPS
    }

    #[inline]
    fn in_region(p: DVec3, min: DVec3, max: DVec3) -> bool {
        p.x >= min.x - PLANE_EPS
            && p.x <= max.x + PLANE_EPS
            && p.y >= min.y - PLANE_EPS
            && p.y <= max.y + PLANE_EPS
            && p.z >= min.z - PLANE_EPS
            && p.z <= max.z + PLANE_EPS
    }

    #[inline]
    pub fn contains_inside(&self, p: DVec3) -> bool {
        match self {
            Self::Lefort { groups, min, max } => {
                Self::in_region(p, *min, *max)
                    && groups
                        .iter()
                        .any(|group| group.iter().all(|&(o, n)| Self::half_space(p, o, n)))
            }
            Self::Genio { plane, min, max } => {
                Self::in_region(p, *min, *max) && Self::half_space(p, plane.0, plane.1)
            }
            Self::Bsso { .. } => false,
        }
    }

    #[inline]
    pub fn bsso_sides(&self, p: DVec3) -> (bool, bool) {
        match self {
            Self::Bsso {
                midline,
                left,
                right,
            } => {
                let in_left = p.x < *midline
                    && Self::half_space(p, left[0].0, left[0].1)
                    && (Self::half_space(p, left[1].0, left[1].1)
                        || Self::half_space(p, left[2].0, left[2].1));
                let in_right = p.x >= *midline
                    && Self::half_space(p, right[0].0, right[0].1)
                    && (Self::half_space(p, right[1].0, right[1].1)
                        || Self::half_space(p, right[2].0, right[2].1));
                (in_left, in_right)
            }
            _ => (false, false),
        }
    }
}

pub fn required_fragment_labels(doc: &Document) -> Result<BTreeSet<u8>> {
    let upper = doc.upper_cuts()?;
    let descriptors = doc.fragment_descriptors()?;
    let mut required = BTreeSet::new();
    for (label, desc) in &descriptors {
        if let Some(cid) = &desc.cut_id
            && upper.iter().any(|u| u.as_str() == cid)
        {
            required.insert(*label);
        }
    }
    if doc.scenario().cut_ids.contains(&CutId::Bsso) {
        required.extend([3, 4, 5]);
    }
    if doc.scenario().cut_ids.contains(&CutId::Genio) {
        required.extend([5, 6]);
    }
    Ok(required)
}

#[inline]
pub fn anatomy_to_base_fragment(anatomy: u8) -> u8 {
    match anatomy {
        1 => 8,
        2 => 1,
        3 => 5,
        4 => 7,
        _ => 0,
    }
}

struct ActiveCompiledCuts {
    upper: Vec<(u8, CompiledCut)>,
    bsso: Option<CompiledCut>,
    genio: Option<CompiledCut>,
}

impl ActiveCompiledCuts {
    fn compile(doc: &Document) -> Result<Self> {
        let labels = doc.fragment_labels()?;
        let mut upper = Vec::new();
        for cid in doc.upper_cuts()? {
            let cut = doc
                .cuts
                .get(&cid)
                .ok_or_else(|| JawShiftError::validation("Missing cut definition."))?;
            let label = labels[&cid.fragment_id()];
            upper.push((label, CompiledCut::compile(cut)?));
        }
        let bsso = if doc.scenario().cut_ids.contains(&CutId::Bsso) {
            Some(CompiledCut::compile(&doc.cuts[&CutId::Bsso])?)
        } else {
            None
        };
        let genio = if doc.scenario().cut_ids.contains(&CutId::Genio) {
            Some(CompiledCut::compile(&doc.cuts[&CutId::Genio])?)
        } else {
            None
        };
        Ok(Self { upper, bsso, genio })
    }

    #[inline]
    fn apply(&self, base_label: u8, point: DVec3) -> Result<u8> {
        let mut label = base_label;
        if label == 1 && !self.upper.is_empty() {
            let mut prev_inside = false;
            let mut chosen = label;
            for (idx, (frag_label, cut)) in self.upper.iter().enumerate() {
                let inside = cut.contains_inside(point);
                if idx > 0 && prev_inside && !inside {
                    return Err(JawShiftError::validation(
                        "The selected Le Fort cuts cross: the lower-level cut must lie inside the higher-level cut.",
                    ));
                }
                if inside && chosen == 1 {
                    // Inner-most (lowest-level) cut claims the voxel first; higher levels fill around it.
                    chosen = *frag_label;
                }
                prev_inside = inside;
            }
            // Wait: verify precedence! In Python:
            // memberships = [(label_low, mask_low), ..., (label_high, mask_high)]
            // for label, mask in reversed(memberships): labels[mask] = label
            // Wait! Reversed means HIGHEST level writes first, then LOWER levels overwrite!
            // So the lowest-level (inner-most) cut that contains `point` wins!
            // That matches `if inside && chosen == 1 { chosen = *frag_label }` because `self.upper` is sorted ascending by level!
            label = chosen;
        }
        if label == 5
            && let Some(bsso) = &self.bsso
        {
            let (left, right) = bsso.bsso_sides(point);
            if left {
                label = 3;
            }
            if right {
                label = 4;
            }
        }
        if label == 5
            && let Some(genio) = &self.genio
            && genio.contains_inside(point)
        {
            label = 6;
        }
        Ok(label)
    }
}

/// Evaluates exact fragment ownership at nearest voxel centres for planning RAS points.
pub fn fragment_labels_at_points(doc: &Document, points: &[[f64; 3]]) -> Result<Vec<u8>> {
    for &p in points {
        validate_vec3(p, "Fragment sample")?;
    }
    let compiled = ActiveCompiledCuts::compile(doc)?;
    let [nz, ny, nx] = doc.geometry.shape;
    let mut out = vec![0u8; points.len()];
    for (dst, &pt) in out.iter_mut().zip(points.iter()) {
        let idx = doc
            .geometry
            .world_to_index(doc.plan_to_world(DVec3::from_array(pt)));
        let ix = idx.x.round() as isize;
        let iy = idx.y.round() as isize;
        let iz = idx.z.round() as isize;
        if ix < 0 || iy < 0 || iz < 0 || ix >= nx as isize || iy >= ny as isize || iz >= nz as isize
        {
            continue;
        }
        let flat = doc
            .geometry
            .flat_index(iz as usize, iy as usize, ix as usize);
        let anat = doc.anatomy[flat];
        if anat == 0 {
            continue;
        }
        let centre = doc.world_to_plan(
            doc.geometry
                .index_to_world(DVec3::new(ix as f64, iy as f64, iz as f64)),
        );
        *dst = compiled.apply(anatomy_to_base_fragment(anat), centre)?;
    }
    Ok(out)
}

/// Validates a pre-built fragment preview using cached counts and confirmation voxels.
pub fn validate_fragment_preview(
    doc: &mut Document,
    fragments: &[u8],
    fragment_counts: &[u64],
    anatomy_counts: &[u64],
) -> Result<()> {
    let total = doc.geometry.voxel_count();
    if fragments.len() != total || doc.source.len() != total {
        return Err(JawShiftError::validation(
            "Fragment preview must be a uint8 volume matching the source geometry.",
        ));
    }
    let descriptors = doc.fragment_descriptors()?;
    let max_label = descriptors.keys().copied().max().unwrap_or(8) as usize;
    if fragment_counts.len() != max_label + 1
        || anatomy_counts.len() != 5
        || fragment_counts.iter().sum::<u64>() != total as u64
        || anatomy_counts.iter().sum::<u64>() != total as u64
    {
        return Err(JawShiftError::validation(
            "Fragment preview counts are invalid. Preview fragments again.",
        ));
    }
    if anatomy_counts[1] > 0 {
        return Err(JawShiftError::validation(
            "Assign all bone to anatomy or explicitly exclude it before accepting cuts.",
        ));
    }
    let mut ownership = [0u64; 5];
    ownership[0] = fragment_counts[0];
    for (&label, desc) in &descriptors {
        ownership[desc.anatomy as usize] += fragment_counts[label as usize];
    }
    if ownership != anatomy_counts {
        return Err(JawShiftError::validation(
            "Fragment ownership does not match its anatomical parent; rebuild cuts.",
        ));
    }
    validate_frame(&doc.frame)?;
    doc.geometry.validate()?;

    let required = required_fragment_labels(doc)?;
    let confirmations = doc.review_mut()?.confirmations.clone();
    let [nz, ny, nx] = doc.geometry.shape;
    for label in required {
        let desc = &descriptors[&label];
        if fragment_counts[label as usize] == 0 {
            return Err(JawShiftError::validation(format!(
                "The cuts leave {} empty. Adjust the cut geometry.",
                desc.name
            )));
        }
        let Some(&point) = confirmations.get(&desc.id) else {
            return Err(JawShiftError::validation(format!(
                "Place a confirmation point inside {} before accepting cuts.",
                desc.name
            )));
        };
        validate_vec3(point, "Fragment confirmation")?;
        let xyz = doc
            .geometry
            .world_to_index(doc.plan_to_world(DVec3::from_array(point)));
        let ix = xyz.x.round() as isize;
        let iy = xyz.y.round() as isize;
        let iz = xyz.z.round() as isize;
        if !xyz.is_finite()
            || ix < 0
            || iy < 0
            || iz < 0
            || ix >= nx as isize
            || iy >= ny as isize
            || iz >= nz as isize
            || fragments[doc
                .geometry
                .flat_index(iz as usize, iy as usize, ix as usize)]
                != label
        {
            return Err(JawShiftError::validation(format!(
                "The confirmation point for {} is outside its fragment.",
                desc.name
            )));
        }
    }
    Ok(())
}

/// Partitions approved anatomy using zero-thickness baseline-space cuts.
pub fn build_fragments(
    doc: &mut Document,
    validate: bool,
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<Vec<u8>> {
    assert_partition(&doc.source, &doc.anatomy, 4)?;
    let anatomy_counts = if validate {
        let counts = label_counts(&doc.anatomy, 4);
        if counts[1] > 0 {
            return Err(JawShiftError::validation(
                "Assign all bone to anatomy or explicitly exclude it before accepting cuts.",
            ));
        }
        Some(counts)
    } else {
        None
    };
    check_memory(doc, doc.source.len(), 3)?;

    let mut fragments: Vec<u8> = doc
        .anatomy
        .par_iter()
        .map(|&a| anatomy_to_base_fragment(a))
        .collect();

    if !doc.scenario().cut_ids.is_empty() {
        let compiled = ActiveCompiledCuts::compile(doc)?;
        let affine = doc.frame * doc.geometry.affine();
        let geometry = doc.geometry.clone();
        let total = doc.source.len();
        for start in (0..total).step_by(CUT_SLAB_VOXELS) {
            cancel.check()?;
            let stop = (start + CUT_SLAB_VOXELS).min(total);
            let anat_slab = &doc.anatomy[start..stop];
            let frag_slab = &mut fragments[start..stop];
            frag_slab
                .par_iter_mut()
                .enumerate()
                .try_for_each(|(offset, frag)| -> Result<()> {
                    if anat_slab[offset] == 0 {
                        return Ok(());
                    }
                    let (z, y, x) = geometry.unravel(start + offset);
                    let p = affine.transform_point3(DVec3::new(x as f64, y as f64, z as f64));
                    *frag = compiled.apply(*frag, p)?;
                    Ok(())
                })?;
            report(
                progress,
                stop as f32 / total.max(1) as f32 * 0.9,
                "Partitioning bone fragments",
            );
        }
    }

    let max_label = doc
        .fragment_descriptors()?
        .keys()
        .copied()
        .max()
        .unwrap_or(8);
    assert_partition(&doc.source, &fragments, max_label)?;
    if validate {
        let frag_counts = label_counts(&fragments, max_label);
        validate_fragment_preview(
            doc,
            &fragments,
            &frag_counts,
            anatomy_counts.as_deref().unwrap(),
        )?;
    }
    report(progress, 1.0, "Fragment preview ready");
    Ok(fragments)
}

/// Absolute planning transform `T(t) T(p) Rz(yaw) Ry(roll) Rx(pitch) T(-p)`.
pub fn motion_matrix(motion: &Motion) -> Result<DMat4> {
    validate_vec3(motion.translation, "Translation")?;
    validate_vec3(motion.pivot, "Pivot")?;
    validate_vec3(motion.angles, "Rotation")?;
    if motion.angles.iter().any(|&a| a != 0.0) && !motion.pivot_set {
        return Err(JawShiftError::validation(
            "Place a visible rotation pivot before applying rotation.",
        ));
    }
    let rot = euler_xyz_to_mat3(motion.angles);
    let pivot = DVec3::from_array(motion.pivot);
    let translation = DVec3::from_array(motion.translation);
    let eff_t = translation + pivot - rot * pivot;
    Ok(DMat4::from_cols(
        rot.x_axis.extend(0.0),
        rot.y_axis.extend(0.0),
        rot.z_axis.extend(0.0),
        eff_t.extend(1.0),
    ))
}

/// Baseline LPS-to-moved-LPS 4×4 matrices; proximal rotations have no inheritance.
pub fn fragment_transforms(doc: &Document) -> Result<BTreeMap<u8, DMat4>> {
    let scenario = doc.scenario();
    let linked = motion_matrix(&scenario.motions[&MotionTarget::Linked])?;
    let mandible = linked * motion_matrix(&scenario.motions[&MotionTarget::Mandible])?;
    let mut planning: BTreeMap<u8, DMat4> = BTreeMap::new();
    planning.insert(5, mandible);

    if scenario.cut_ids.contains(&CutId::Bsso) {
        for pid in ProximalId::ALL {
            let rot = &scenario.proximal_rotations[&pid];
            let m = Motion {
                translation: [0.0; 3],
                angles: rot.angles,
                pivot: rot.pivot,
                pivot_set: rot.pivot_set,
            };
            planning.insert(pid.label(), motion_matrix(&m)?);
        }
    }

    let labels = doc.fragment_labels()?;
    let mut inherited = linked;
    for cid in doc.upper_cuts()?.into_iter().rev() {
        let target = cid
            .to_motion_target()
            .expect("lefort cut has motion target");
        inherited *= motion_matrix(&scenario.motions[&target])?;
        planning.insert(labels[&cid.fragment_id()], inherited);
    }

    if scenario.cut_ids.contains(&CutId::Genio) {
        planning.insert(
            6,
            mandible * motion_matrix(&scenario.motions[&MotionTarget::Chin])?,
        );
    }

    let inv_frame = doc.frame.inverse();
    let mut result = BTreeMap::new();
    for &label in doc.fragment_descriptors()?.keys() {
        let mat = planning
            .get(&label)
            .map_or(DMat4::IDENTITY, |&t| inv_frame * t * doc.frame);
        result.insert(label, mat);
    }
    Ok(result)
}
