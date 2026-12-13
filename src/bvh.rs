//! Flat BVH ray-triangle intersector for deterministic 3D fragment picking.

use std::collections::BTreeMap;

use glam::{DMat4, DVec3};

use crate::surfaces::Mesh;

const LEAF_TRIS: usize = 8;

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    min: [f32; 3],
    max: [f32; 3],
    /// When `count == 0`, index of left child (right child is `first + 1`).
    /// When `count > 0`, starting offset into `prim_indices`.
    first: u32,
    count: u32,
}

#[derive(Clone, Debug)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    prim_indices: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct PickHit {
    pub label: u8,
    pub world_lps: DVec3,
    pub baseline_lps: DVec3,
    pub t: f64,
}

impl Bvh {
    pub fn build(mesh: &Mesh) -> Self {
        let n = mesh.faces.len();
        let mut prim_indices: Vec<u32> = (0..n as u32).collect();
        let mut centroids: Vec<[f32; 3]> = Vec::with_capacity(n);
        let mut tri_bounds: Vec<([f32; 3], [f32; 3])> = Vec::with_capacity(n);

        for &f in &mesh.faces {
            let a = mesh.vertices[f[0] as usize];
            let b = mesh.vertices[f[1] as usize];
            let c = mesh.vertices[f[2] as usize];
            let min = [
                a[0].min(b[0]).min(c[0]),
                a[1].min(b[1]).min(c[1]),
                a[2].min(b[2]).min(c[2]),
            ];
            let max = [
                a[0].max(b[0]).max(c[0]),
                a[1].max(b[1]).max(c[1]),
                a[2].max(b[2]).max(c[2]),
            ];
            centroids.push([
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ]);
            tri_bounds.push((min, max));
        }

        let mut nodes = Vec::with_capacity((n / 4).max(1));
        if n > 0 {
            nodes.push(BvhNode {
                min: [0.0; 3],
                max: [0.0; 3],
                first: 0,
                count: n as u32,
            });
            build_node(
                &mut nodes,
                &mut prim_indices,
                &centroids,
                &tri_bounds,
                0,
                0,
                n,
            );
        }
        Self {
            nodes,
            prim_indices,
        }
    }

    pub fn ray_intersect(
        &self,
        mesh: &Mesh,
        origin: DVec3,
        dir: DVec3,
        mut t_max: f64,
    ) -> Option<(f64, u32)> {
        if self.nodes.is_empty() {
            return None;
        }
        let inv_dir = DVec3::new(
            if dir.x.abs() > 1e-18 {
                1.0 / dir.x
            } else {
                f64::INFINITY
            },
            if dir.y.abs() > 1e-18 {
                1.0 / dir.y
            } else {
                f64::INFINITY
            },
            if dir.z.abs() > 1e-18 {
                1.0 / dir.z
            } else {
                f64::INFINITY
            },
        );
        let mut best: Option<(f64, u32)> = None;
        let mut stack = [0u32; 64];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if !aabb_hit(node.min, node.max, origin, inv_dir, t_max) {
                continue;
            }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for &fi in &self.prim_indices[start..end] {
                    let f = mesh.faces[fi as usize];
                    let v0 = dvec(mesh.vertices[f[0] as usize]);
                    let v1 = dvec(mesh.vertices[f[1] as usize]);
                    let v2 = dvec(mesh.vertices[f[2] as usize]);
                    if let Some(t) = ray_triangle(origin, dir, v0, v1, v2, t_max) {
                        t_max = t;
                        best = Some((t, fi));
                    }
                }
            } else {
                let left = node.first;
                let right = left + 1;
                let l_node = self.nodes[left as usize];
                let r_node = self.nodes[right as usize];
                let lt = aabb_t_near(l_node.min, l_node.max, origin, inv_dir, t_max);
                let rt = aabb_t_near(r_node.min, r_node.max, origin, inv_dir, t_max);
                match (lt, rt) {
                    (Some(a), Some(b)) => {
                        // Push farther child first so nearer is popped first
                        if a <= b {
                            stack[sp] = right;
                            stack[sp + 1] = left;
                        } else {
                            stack[sp] = left;
                            stack[sp + 1] = right;
                        }
                        sp += 2;
                    }
                    (Some(_), None) => {
                        stack[sp] = left;
                        sp += 1;
                    }
                    (None, Some(_)) => {
                        stack[sp] = right;
                        sp += 1;
                    }
                    (None, None) => {}
                }
            }
        }
        best
    }
}

/// Picks the closest visible transformed fragment surface along a world-LPS ray.
pub fn pick_scene(
    meshes: &BTreeMap<u8, Mesh>,
    bvhs: &BTreeMap<u8, Bvh>,
    transforms: &BTreeMap<u8, DMat4>,
    visible: impl Fn(u8) -> bool,
    ray_origin_lps: DVec3,
    ray_dir_lps: DVec3,
) -> Option<PickHit> {
    let dir_norm = ray_dir_lps.normalize_or_zero();
    if dir_norm.length_squared() < 0.5 {
        return None;
    }
    let mut best: Option<PickHit> = None;
    let mut best_t = f64::INFINITY;
    for (&label, mesh) in meshes {
        if !visible(label) {
            continue;
        }
        let Some(bvh) = bvhs.get(&label) else {
            continue;
        };
        let mat = transforms.get(&label).copied().unwrap_or(DMat4::IDENTITY);
        let inv = mat.inverse();
        let local_origin = inv.transform_point3(ray_origin_lps);
        let local_dir = inv.transform_vector3(dir_norm);
        // Rigid transform preserves ray parameter `t` in world mm.
        if let Some((t, _)) = bvh.ray_intersect(mesh, local_origin, local_dir, best_t) {
            let baseline_lps = local_origin + local_dir * t;
            let world_lps = ray_origin_lps + dir_norm * t;
            best_t = t;
            best = Some(PickHit {
                label,
                world_lps,
                baseline_lps,
                t,
            });
        }
    }
    best
}

fn build_node(
    nodes: &mut Vec<BvhNode>,
    prim_indices: &mut [u32],
    centroids: &[[f32; 3]],
    tri_bounds: &[([f32; 3], [f32; 3])],
    node_idx: usize,
    start: usize,
    end: usize,
) {
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    let mut cmin = [f32::INFINITY; 3];
    let mut cmax = [f32::NEG_INFINITY; 3];
    for &pi in &prim_indices[start..end] {
        let (tmin, tmax) = tri_bounds[pi as usize];
        let c = centroids[pi as usize];
        for a in 0..3 {
            bmin[a] = bmin[a].min(tmin[a]);
            bmax[a] = bmax[a].max(tmax[a]);
            cmin[a] = cmin[a].min(c[a]);
            cmax[a] = cmax[a].max(c[a]);
        }
    }
    nodes[node_idx].min = bmin;
    nodes[node_idx].max = bmax;

    let count = end - start;
    if count <= LEAF_TRIS {
        nodes[node_idx].first = start as u32;
        nodes[node_idx].count = count as u32;
        return;
    }

    let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    if ext[axis] <= 1e-6 {
        nodes[node_idx].first = start as u32;
        nodes[node_idx].count = count as u32;
        return;
    }

    let split_pos = 0.5 * (cmin[axis] + cmax[axis]);
    let mut mid = start;
    for i in start..end {
        if centroids[prim_indices[i] as usize][axis] < split_pos {
            prim_indices.swap(i, mid);
            mid += 1;
        }
    }
    if mid == start || mid == end {
        mid = start + count / 2;
        prim_indices[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            centroids[a as usize][axis].total_cmp(&centroids[b as usize][axis])
        });
    }

    let left_idx = nodes.len();
    nodes.push(BvhNode {
        min: [0.0; 3],
        max: [0.0; 3],
        first: 0,
        count: 0,
    });
    nodes.push(BvhNode {
        min: [0.0; 3],
        max: [0.0; 3],
        first: 0,
        count: 0,
    });
    nodes[node_idx].first = left_idx as u32;
    nodes[node_idx].count = 0;

    build_node(
        nodes,
        prim_indices,
        centroids,
        tri_bounds,
        left_idx,
        start,
        mid,
    );
    build_node(
        nodes,
        prim_indices,
        centroids,
        tri_bounds,
        left_idx + 1,
        mid,
        end,
    );
}

#[inline]
fn dvec(v: [f32; 3]) -> DVec3 {
    DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))
}

#[inline]
fn aabb_t_near(
    min: [f32; 3],
    max: [f32; 3],
    origin: DVec3,
    inv_dir: DVec3,
    t_max: f64,
) -> Option<f64> {
    let mut tmin = 0.0f64;
    let mut tmax = t_max;
    for axis in 0..3 {
        if !inv_dir[axis].is_finite() {
            if origin[axis] < f64::from(min[axis]) - 1e-7
                || origin[axis] > f64::from(max[axis]) + 1e-7
            {
                return None;
            }
            continue;
        }
        let t1 = (f64::from(min[axis]) - origin[axis]) * inv_dir[axis];
        let t2 = (f64::from(max[axis]) - origin[axis]) * inv_dir[axis];
        let lo = t1.min(t2);
        let hi = t1.max(t2);
        tmin = tmin.max(lo);
        tmax = tmax.min(hi);
        if tmax < tmin {
            return None;
        }
    }
    Some(tmin)
}

#[inline]
fn aabb_hit(min: [f32; 3], max: [f32; 3], origin: DVec3, inv_dir: DVec3, t_max: f64) -> bool {
    aabb_t_near(min, max, origin, inv_dir, t_max).is_some()
}

/// Double-sided Möller-Trumbore ray-triangle intersection.
#[inline]
fn ray_triangle(
    origin: DVec3,
    dir: DVec3,
    v0: DVec3,
    v1: DVec3,
    v2: DVec3,
    t_max: f64,
) -> Option<f64> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = origin - v0;
    let u = f * s.dot(h);
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > 1e-7 && t < t_max { Some(t) } else { None }
}
