//! Pure-Rust Discrete Surface Nets extraction, topology-preserving QEM decimation, and smooth normals.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BinaryHeap, HashMap},
};

use glam::{DMat3, DVec3, Vec3};
use rayon::prelude::*;

use crate::{
    error::{CancellationToken, JawShiftError, Progress, Result, report},
    geometry::Geometry,
};

pub const DISPLAY_TRIANGLE_TARGET: usize = 150_000;
pub const DISPLAY_ERROR_VOXEL_FRACTION: f64 = 0.25;

#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
    pub normals: Vec<[f32; 3]>,
}

impl Mesh {
    pub fn byte_size(&self) -> usize {
        self.vertices.len() * size_of::<[f32; 3]>()
            + self.faces.len() * size_of::<[u32; 3]>()
            + self.normals.len() * size_of::<[f32; 3]>()
    }

    pub fn validate(&self) -> Result<()> {
        if self.vertices.is_empty()
            || self.faces.is_empty()
            || self.normals.len() != self.vertices.len()
        {
            return Err(JawShiftError::validation(
                "Mesh arrays are empty or mismatched.",
            ));
        }
        if !self
            .vertices
            .iter()
            .chain(self.normals.iter())
            .all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite())
        {
            return Err(JawShiftError::validation(
                "Mesh contains nonfinite vertex or normal values.",
            ));
        }
        let n = self.vertices.len() as u32;
        if self
            .faces
            .iter()
            .any(|f| f[0] >= n || f[1] >= n || f[2] >= n)
        {
            return Err(JawShiftError::validation(
                "Mesh face indices exceed vertex count.",
            ));
        }
        Ok(())
    }

    pub fn bounds(&self) -> (DVec3, DVec3) {
        let mut low = DVec3::splat(f64::INFINITY);
        let mut high = DVec3::splat(f64::NEG_INFINITY);
        for v in &self.vertices {
            let p = DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
            low = low.min(p);
            high = high.max(p);
        }
        (low, high)
    }
}

/// Extracts simplified, shaded display surfaces in physical LPS mm for each non-zero label.
pub fn make_surfaces(
    labels: &[u8],
    geometry: &Geometry,
    progress: Progress<'_>,
    cancel: &CancellationToken,
) -> Result<BTreeMap<u8, Mesh>> {
    let expected = geometry.voxel_count();
    if labels.len() != expected {
        return Err(JawShiftError::validation(
            "Surface label shape does not match the volume geometry.",
        ));
    }
    let present = present_labels(labels);
    let mut result = BTreeMap::new();
    let total = present.len().max(1);
    for (idx, label) in present.into_iter().enumerate() {
        cancel.check()?;
        report(
            progress,
            idx as f32 / total as f32,
            &format!("Building surface {label}"),
        );
        if let Some(mut mesh) = extract_label_surface(labels, geometry, label, cancel)? {
            if mesh.faces.len() > DISPLAY_TRIANGLE_TARGET {
                report(
                    progress,
                    (idx as f32 + 0.5) / total as f32,
                    &format!("Preparing display surface {label}"),
                );
                mesh = decimate_mesh(
                    &mesh,
                    DISPLAY_TRIANGLE_TARGET,
                    geometry.min_spacing() * DISPLAY_ERROR_VOXEL_FRACTION,
                    cancel,
                )?;
            }
            mesh.normals = compute_normals(&mesh.vertices, &mesh.faces);
            result.insert(label, mesh);
        }
    }
    Ok(result)
}

fn present_labels(labels: &[u8]) -> Vec<u8> {
    let mask = labels
        .par_chunks(1_000_000)
        .fold(
            || 0u128,
            |mut bits, chunk| {
                for &v in chunk {
                    if v > 0 && v < 128 {
                        bits |= 1u128 << v;
                    }
                }
                bits
            },
        )
        .reduce(|| 0u128, |a, b| a | b);
    (1u8..128).filter(|&l| (mask & (1u128 << l)) != 0).collect()
}

/// 12 cube edges as pairs of corner indices `0..8` where corner `c` has `(dx = c&1, dy = (c>>1)&1, dz = (c>>2)&1)`.
const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7), // X edges
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7), // Y edges
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7), // Z edges
];

const CORNER_OFFSETS: [[f64; 3]; 8] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
];

#[inline]
fn sample_padded(
    labels: &[u8],
    shape: [usize; 3],
    pz: usize,
    py: usize,
    px: usize,
    target: u8,
) -> bool {
    let [nz, ny, nx] = shape;
    if pz == 0 || py == 0 || px == 0 || pz > nz || py > ny || px > nx {
        false
    } else {
        labels[((pz - 1) * ny + (py - 1)) * nx + (px - 1)] == target
    }
}

/// Extracts a closed Discrete Surface Nets triangle mesh for one label with virtual 1-voxel padding.
fn extract_label_surface(
    labels: &[u8],
    geometry: &Geometry,
    target: u8,
    cancel: &CancellationToken,
) -> Result<Option<Mesh>> {
    let shape = geometry.shape;
    let [nz, ny, nx] = shape;
    let affine = geometry.affine();
    let flip_winding = affine.determinant() < 0.0;
    let dny = ny + 1;
    let dnx = nx + 1;

    // Pass 1: discover active dual cells in parallel per Z layer (sparse storage).
    type DualLayer = Vec<(u32, [f32; 3])>;
    let slices: Result<Vec<DualLayer>> = (0..=nz)
        .into_par_iter()
        .map(|cz| {
            cancel.check()?;
            let mut active = Vec::new();
            for cy in 0..=ny {
                for cx in 0..=nx {
                    let mut mask = 0u8;
                    for dz in 0..=1 {
                        for dy in 0..=1 {
                            for dx in 0..=1 {
                                if sample_padded(labels, shape, cz + dz, cy + dy, cx + dx, target) {
                                    mask |= 1u8 << (dx | (dy << 1) | (dz << 2));
                                }
                            }
                        }
                    }
                    if mask == 0 || mask == 0xFF {
                        continue;
                    }
                    let mut sum = [0.0f64; 3];
                    let mut crossings = 0.0f64;
                    for (a, b) in CUBE_EDGES {
                        let ia = (mask >> a) & 1;
                        let ib = (mask >> b) & 1;
                        if ia != ib {
                            let ca = CORNER_OFFSETS[a];
                            let cb = CORNER_OFFSETS[b];
                            sum[0] += 0.5 * (ca[0] + cb[0]);
                            sum[1] += 0.5 * (ca[1] + cb[1]);
                            sum[2] += 0.5 * (ca[2] + cb[2]);
                            crossings += 1.0;
                        }
                    }
                    let ix = cx as f64 - 1.0 + sum[0] / crossings;
                    let iy = cy as f64 - 1.0 + sum[1] / crossings;
                    let iz = cz as f64 - 1.0 + sum[2] / crossings;
                    let world = affine.transform_point3(DVec3::new(ix, iy, iz));
                    active.push((
                        (cy * dnx + cx) as u32,
                        [world.x as f32, world.y as f32, world.z as f32],
                    ));
                }
            }
            Ok(active)
        })
        .collect();
    let slices = slices?;

    let total_verts: usize = slices.iter().map(Vec::len).sum();
    if total_verts == 0 {
        return Ok(None);
    }

    let mut vertices = Vec::with_capacity(total_verts);
    let mut faces: Vec<[u32; 3]> = Vec::with_capacity(total_verts * 2);

    let slice_len = dny * dnx;
    let mut prev_ids = vec![u32::MAX; slice_len];
    let mut curr_ids = vec![u32::MAX; slice_len];

    let emit_quad =
        |faces: &mut Vec<[u32; 3]>, verts: &[[f32; 3]], mut q: [u32; 4], invert: bool| {
            if q.contains(&u32::MAX) {
                return;
            }
            if invert ^ flip_winding {
                q.swap(1, 3);
            }
            let p0 = Vec3::from_array(verts[q[0] as usize]);
            let p1 = Vec3::from_array(verts[q[1] as usize]);
            let p2 = Vec3::from_array(verts[q[2] as usize]);
            let p3 = Vec3::from_array(verts[q[3] as usize]);
            if p0.distance_squared(p2) <= p1.distance_squared(p3) {
                faces.push([q[0], q[1], q[2]]);
                faces.push([q[0], q[2], q[3]]);
            } else {
                faces.push([q[0], q[1], q[3]]);
                faces.push([q[1], q[2], q[3]]);
            }
        };

    for (cz, slice_verts) in slices.into_iter().enumerate() {
        cancel.check()?;
        curr_ids.fill(u32::MAX);
        for &(cell_xy, pos) in &slice_verts {
            let vid = vertices.len() as u32;
            vertices.push(pos);
            curr_ids[cell_xy as usize] = vid;
        }

        // Emit Z-edges between padded voxel (cz, py, px) and (cz + 1, py, px)
        // Only cells in `curr_ids` (slice `cz`) are needed.
        for py in 1..=ny {
            for px in 1..=nx {
                let a = sample_padded(labels, shape, cz, py, px, target);
                let b = sample_padded(labels, shape, cz + 1, py, px, target);
                if a != b {
                    let v00 = curr_ids[(py - 1) * dnx + (px - 1)];
                    let v01 = curr_ids[(py - 1) * dnx + px];
                    let v11 = curr_ids[py * dnx + px];
                    let v10 = curr_ids[py * dnx + (px - 1)];
                    // Outward +Z when a is inside
                    emit_quad(&mut faces, &vertices, [v00, v01, v11, v10], !a);
                }
            }
        }

        // Emit X-edges and Y-edges on padded plane pz = cz (requires cz >= 1, uses prev_ids & curr_ids).
        if cz >= 1 && cz <= nz {
            let pz = cz;
            for py in 1..=ny {
                for px in 0..=nx {
                    let a = sample_padded(labels, shape, pz, py, px, target);
                    let b = sample_padded(labels, shape, pz, py, px + 1, target);
                    if a != b {
                        let v00 = prev_ids[(py - 1) * dnx + px];
                        let v01 = prev_ids[py * dnx + px];
                        let v11 = curr_ids[py * dnx + px];
                        let v10 = curr_ids[(py - 1) * dnx + px];
                        // Outward +X when a is inside
                        emit_quad(&mut faces, &vertices, [v00, v01, v11, v10], !a);
                    }
                }
            }
            for py in 0..=ny {
                for px in 1..=nx {
                    let a = sample_padded(labels, shape, pz, py, px, target);
                    let b = sample_padded(labels, shape, pz, py + 1, px, target);
                    if a != b {
                        let v00 = prev_ids[py * dnx + (px - 1)];
                        let v10 = curr_ids[py * dnx + (px - 1)];
                        let v11 = curr_ids[py * dnx + px];
                        let v01 = prev_ids[py * dnx + px];
                        // Outward +Y when a is inside
                        emit_quad(&mut faces, &vertices, [v00, v10, v11, v01], !a);
                    }
                }
            }
        }

        std::mem::swap(&mut prev_ids, &mut curr_ids);
    }

    if faces.is_empty() {
        return Ok(None);
    }

    Ok(Some(Mesh {
        normals: Vec::new(),
        vertices,
        faces,
    }))
}

/// Symmetric 4×4 error quadric stored as 10 upper-triangular elements:
/// `[q00, q01, q02, q03, q11, q12, q13, q22, q23, q33]`.
#[derive(Clone, Copy, Default)]
struct Quadric([f64; 10]);

impl Quadric {
    fn from_plane(a: f64, b: f64, c: f64, d: f64) -> Self {
        Self([
            a * a,
            a * b,
            a * c,
            a * d,
            b * b,
            b * c,
            b * d,
            c * c,
            c * d,
            d * d,
        ])
    }

    fn add(self, other: Self) -> Self {
        let mut out = [0.0; 10];
        for ((dst, a), b) in out.iter_mut().zip(self.0).zip(other.0) {
            *dst = a + b;
        }
        Self(out)
    }

    fn evaluate(self, p: DVec3) -> f64 {
        let q = self.0;
        let (x, y, z) = (p.x, p.y, p.z);
        (q[0] * x * x
            + 2.0 * q[1] * x * y
            + 2.0 * q[2] * x * z
            + 2.0 * q[3] * x
            + q[4] * y * y
            + 2.0 * q[5] * y * z
            + 2.0 * q[6] * y
            + q[7] * z * z
            + 2.0 * q[8] * z
            + q[9])
            .max(0.0)
    }

    fn optimal_point(self, p0: DVec3, p1: DVec3) -> (DVec3, f64) {
        let q = self.0;
        let m = DMat3::from_cols(
            DVec3::new(q[0], q[1], q[2]),
            DVec3::new(q[1], q[4], q[5]),
            DVec3::new(q[2], q[5], q[7]),
        );
        let det = m.determinant();
        if det.abs() > 1e-10 {
            let rhs = DVec3::new(-q[3], -q[6], -q[8]);
            let solved = m.inverse() * rhs;
            // Reject wild extrapolations far outside the edge span
            let mid = (p0 + p1) * 0.5;
            let edge_len = p0.distance(p1).max(1e-6);
            if solved.is_finite() && solved.distance(mid) <= edge_len * 1.5 {
                return (solved, self.evaluate(solved));
            }
        }
        let mid = (p0 + p1) * 0.5;
        let candidates = [p0, p1, mid];
        let mut best_p = mid;
        let mut best_e = f64::INFINITY;
        for c in candidates {
            let e = self.evaluate(c);
            if e < best_e {
                best_e = e;
                best_p = c;
            }
        }
        (best_p, best_e)
    }
}

#[derive(Clone, Copy)]
struct CollapseCandidate {
    error: f64,
    u: u32,
    v: u32,
    ver_u: u32,
    ver_v: u32,
    target_pos: [f32; 3],
}

impl PartialEq for CollapseCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.error.to_bits() == other.error.to_bits() && self.u == other.u && self.v == other.v
    }
}

impl Eq for CollapseCandidate {}

impl PartialOrd for CollapseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CollapseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap on error
        other
            .error
            .total_cmp(&self.error)
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
    }
}

/// Topology- and boundary-preserving QEM edge-collapse decimator.
pub fn decimate_mesh(
    mesh: &Mesh,
    target_faces: usize,
    max_abs_error: f64,
    cancel: &CancellationToken,
) -> Result<Mesh> {
    let n_verts = mesh.vertices.len();
    let n_faces = mesh.faces.len();
    if n_faces <= target_faces || max_abs_error <= 0.0 {
        return Ok(mesh.clone());
    }
    let max_error_sq = max_abs_error * max_abs_error;

    let mut positions: Vec<DVec3> = mesh
        .vertices
        .iter()
        .map(|v| DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2])))
        .collect();
    let mut faces = mesh.faces.clone();
    let mut face_alive = vec![true; n_faces];
    let mut vert_alive = vec![true; n_verts];
    let mut vert_ver = vec![0u32; n_verts];
    let mut vert_faces: Vec<Vec<u32>> = vec![Vec::new(); n_verts];
    let mut quadrics = vec![Quadric::default(); n_verts];
    let mut edge_counts: HashMap<(u32, u32), u32> = HashMap::with_capacity(n_faces * 2);

    for (fi, &f) in faces.iter().enumerate() {
        let p0 = positions[f[0] as usize];
        let p1 = positions[f[1] as usize];
        let p2 = positions[f[2] as usize];
        let n = (p1 - p0).cross(p2 - p0);
        let len = n.length();
        if len > 1e-12 {
            let u = n / len;
            let q = Quadric::from_plane(u.x, u.y, u.z, -u.dot(p0));
            for &vi in &f {
                quadrics[vi as usize] = quadrics[vi as usize].add(q);
            }
        }
        for &vi in &f {
            vert_faces[vi as usize].push(fi as u32);
        }
        for &(a, b) in &[(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            let key = if a < b { (a, b) } else { (b, a) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }

    // Pin any vertex touching a boundary or non-manifold edge so topology/boundaries are preserved.
    let mut pinned = vec![false; n_verts];
    for (&(a, b), &count) in &edge_counts {
        if count != 2 {
            pinned[a as usize] = true;
            pinned[b as usize] = true;
        }
    }

    let mut heap = BinaryHeap::with_capacity(edge_counts.len());
    for (&(u, v), &count) in &edge_counts {
        if count != 2 || pinned[u as usize] || pinned[v as usize] {
            continue;
        }
        let q = quadrics[u as usize].add(quadrics[v as usize]);
        let (pos, error) = q.optimal_point(positions[u as usize], positions[v as usize]);
        if error <= max_error_sq {
            heap.push(CollapseCandidate {
                error,
                u,
                v,
                ver_u: 0,
                ver_v: 0,
                target_pos: [pos.x as f32, pos.y as f32, pos.z as f32],
            });
        }
    }
    drop(edge_counts);

    let mut live_faces = n_faces;
    let mut steps = 0usize;
    let mut neigh_u: Vec<u32> = Vec::with_capacity(32);
    let mut neigh_v: Vec<u32> = Vec::with_capacity(32);

    while live_faces > target_faces {
        if steps.is_multiple_of(4096) {
            cancel.check()?;
        }
        steps += 1;
        let Some(cand) = heap.pop() else {
            break;
        };
        if cand.error > max_error_sq {
            break;
        }
        let (u, v) = (cand.u, cand.v);
        if !vert_alive[u as usize]
            || !vert_alive[v as usize]
            || pinned[u as usize]
            || pinned[v as usize]
            || vert_ver[u as usize] != cand.ver_u
            || vert_ver[v as usize] != cand.ver_v
        {
            continue;
        }

        // Link condition: shared vertices in 1-rings of u and v must equal exactly 2,
        // and exactly 2 live faces must contain edge (u, v).
        neigh_u.clear();
        let mut shared_faces = [u32::MAX; 2];
        let mut shared_count = 0usize;
        for &fi in &vert_faces[u as usize] {
            if !face_alive[fi as usize] {
                continue;
            }
            let f = faces[fi as usize];
            if f.contains(&v) {
                if shared_count < 2 {
                    shared_faces[shared_count] = fi;
                }
                shared_count += 1;
            }
            for &vi in &f {
                if vi != u && vi != v && !neigh_u.contains(&vi) {
                    neigh_u.push(vi);
                }
            }
        }
        if shared_count != 2 {
            continue;
        }
        neigh_v.clear();
        for &fi in &vert_faces[v as usize] {
            if !face_alive[fi as usize] {
                continue;
            }
            for &vi in &faces[fi as usize] {
                if vi != u && vi != v && !neigh_v.contains(&vi) {
                    neigh_v.push(vi);
                }
            }
        }
        let common_neighbors = neigh_u.iter().filter(|n| neigh_v.contains(n)).count();
        if common_neighbors != 2 {
            continue;
        }

        // Reject collapses that invert or degenerate any surviving neighbor face.
        let new_pos = DVec3::new(
            f64::from(cand.target_pos[0]),
            f64::from(cand.target_pos[1]),
            f64::from(cand.target_pos[2]),
        );
        let mut flipped = false;
        for &fi in vert_faces[u as usize]
            .iter()
            .chain(vert_faces[v as usize].iter())
        {
            if !face_alive[fi as usize] || fi == shared_faces[0] || fi == shared_faces[1] {
                continue;
            }
            let f = faces[fi as usize];
            let o0 = positions[f[0] as usize];
            let o1 = positions[f[1] as usize];
            let o2 = positions[f[2] as usize];
            let old_n = (o1 - o0).cross(o2 - o0);
            let n0 = if f[0] == u || f[0] == v { new_pos } else { o0 };
            let n1 = if f[1] == u || f[1] == v { new_pos } else { o1 };
            let n2 = if f[2] == u || f[2] == v { new_pos } else { o2 };
            let new_n = (n1 - n0).cross(n2 - n0);
            let old_len = old_n.length();
            let new_len = new_n.length();
            if new_len <= 1e-12 || old_n.dot(new_n) <= 0.1 * old_len * new_len {
                flipped = true;
                break;
            }
        }
        if flipped {
            continue;
        }

        // Execute collapse v -> u
        positions[u as usize] = new_pos;
        quadrics[u as usize] = quadrics[u as usize].add(quadrics[v as usize]);
        vert_ver[u as usize] = vert_ver[u as usize].wrapping_add(1);
        vert_alive[v as usize] = false;
        face_alive[shared_faces[0] as usize] = false;
        face_alive[shared_faces[1] as usize] = false;
        live_faces = live_faces.saturating_sub(2);

        let moved_faces = std::mem::take(&mut vert_faces[v as usize]);
        for fi in moved_faces {
            if !face_alive[fi as usize] {
                continue;
            }
            let f = &mut faces[fi as usize];
            for vi in f.iter_mut() {
                if *vi == v {
                    *vi = u;
                }
            }
            vert_faces[u as usize].push(fi);
        }
        vert_faces[u as usize].retain(|&fi| face_alive[fi as usize]);

        // Re-evaluate edges incident to u
        neigh_u.clear();
        for &fi in &vert_faces[u as usize] {
            for &vi in &faces[fi as usize] {
                if vi != u
                    && vert_alive[vi as usize]
                    && !pinned[vi as usize]
                    && !neigh_u.contains(&vi)
                {
                    neigh_u.push(vi);
                }
            }
        }
        let vu = vert_ver[u as usize];
        for &w in &neigh_u {
            let q = quadrics[u as usize].add(quadrics[w as usize]);
            let (pos, error) = q.optimal_point(positions[u as usize], positions[w as usize]);
            if error <= max_error_sq {
                let (a, b, va, vb) = if u < w {
                    (u, w, vu, vert_ver[w as usize])
                } else {
                    (w, u, vert_ver[w as usize], vu)
                };
                heap.push(CollapseCandidate {
                    error,
                    u: a,
                    v: b,
                    ver_u: va,
                    ver_v: vb,
                    target_pos: [pos.x as f32, pos.y as f32, pos.z as f32],
                });
            }
        }
    }

    // Compact vertices and surviving faces
    let mut remap = vec![u32::MAX; n_verts];
    let mut new_vertices = Vec::with_capacity(n_verts);
    let mut new_faces = Vec::with_capacity(live_faces);
    for (fi, &f) in faces.iter().enumerate() {
        if !face_alive[fi] {
            continue;
        }
        let mut nf = [0u32; 3];
        for (slot, &vi) in nf.iter_mut().zip(f.iter()) {
            let mapped = remap[vi as usize];
            if mapped == u32::MAX {
                let id = new_vertices.len() as u32;
                let p = positions[vi as usize];
                new_vertices.push([p.x as f32, p.y as f32, p.z as f32]);
                remap[vi as usize] = id;
                *slot = id;
            } else {
                *slot = mapped;
            }
        }
        new_faces.push(nf);
    }

    let normals = compute_normals(&new_vertices, &new_faces);
    Ok(Mesh {
        vertices: new_vertices,
        faces: new_faces,
        normals,
    })
}

/// Computes area-weighted smooth vertex normals.
pub fn compute_normals(vertices: &[[f32; 3]], faces: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut acc = vec![Vec3::ZERO; vertices.len()];
    for &f in faces {
        let p0 = Vec3::from_array(vertices[f[0] as usize]);
        let p1 = Vec3::from_array(vertices[f[1] as usize]);
        let p2 = Vec3::from_array(vertices[f[2] as usize]);
        let n = (p1 - p0).cross(p2 - p0);
        acc[f[0] as usize] += n;
        acc[f[1] as usize] += n;
        acc[f[2] as usize] += n;
    }
    acc.into_iter()
        .map(|n| {
            let len = n.length();
            if len > 1e-12 && len.is_finite() {
                (n / len).to_array()
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}
