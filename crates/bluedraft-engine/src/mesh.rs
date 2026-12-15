use anyhow::{anyhow, bail, Context, Result};
use glam::{DMat4, DQuat, DVec2, DVec3};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Aabb {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl Aabb {
    pub fn empty() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
        }
    }

    pub fn from_center_size(c: DVec3, s: DVec3) -> Self {
        let h = s * 0.5;
        Self {
            min: (c - h).to_array(),
            max: (c + h).to_array(),
        }
    }

    pub fn is_valid(&self) -> bool {
        self.min[0] <= self.max[0] && self.min[1] <= self.max[1] && self.min[2] <= self.max[2]
    }

    pub fn expand_point(&mut self, p: DVec3) {
        self.min[0] = self.min[0].min(p.x);
        self.min[1] = self.min[1].min(p.y);
        self.min[2] = self.min[2].min(p.z);
        self.max[0] = self.max[0].max(p.x);
        self.max[1] = self.max[1].max(p.y);
        self.max[2] = self.max[2].max(p.z);
    }

    pub fn expand_aabb(&mut self, other: &Aabb) {
        if !other.is_valid() {
            return;
        }
        self.expand_point(DVec3::from_array(other.min));
        self.expand_point(DVec3::from_array(other.max));
    }

    pub fn center(&self) -> DVec3 {
        (DVec3::from_array(self.min) + DVec3::from_array(self.max)) * 0.5
    }

    pub fn size(&self) -> DVec3 {
        DVec3::from_array(self.max) - DVec3::from_array(self.min)
    }

    pub fn expanded_by(&self, pad: f64) -> Self {
        Self {
            min: [self.min[0] - pad, self.min[1] - pad, self.min[2] - pad],
            max: [self.max[0] + pad, self.max[1] + pad, self.max[2] + pad],
        }
    }

    pub fn overlaps(&self, other: &Aabb) -> bool {
        self.min[0] <= other.max[0]
            && self.max[0] >= other.min[0]
            && self.min[1] <= other.max[1]
            && self.max[1] >= other.min[1]
            && self.min[2] <= other.max[2]
            && self.max[2] >= other.min[2]
    }

    /// Signed distance between two AABBs (negative = penetration depth along shallowest overlap axis).
    pub fn signed_distance(&self, other: &Aabb) -> f64 {
        let dx = (self.min[0] - other.max[0]).max(other.min[0] - self.max[0]);
        let dy = (self.min[1] - other.max[1]).max(other.min[1] - self.max[1]);
        let dz = (self.min[2] - other.max[2]).max(other.min[2] - self.max[2]);
        let max_sep = dx.max(dy).max(dz);
        if max_sep <= 0.0 {
            max_sep
        } else {
            let ex = dx.max(0.0);
            let ey = dy.max(0.0);
            let ez = dz.max(0.0);
            (ex * ex + ey * ey + ez * ez).sqrt()
        }
    }

    pub fn dist_sq_to_aabb(&self, other: &Aabb) -> f64 {
        let dx = (self.min[0] - other.max[0])
            .max(other.min[0] - self.max[0])
            .max(0.0);
        let dy = (self.min[1] - other.max[1])
            .max(other.min[1] - self.max[1])
            .max(0.0);
        let dz = (self.min[2] - other.max[2])
            .max(other.min[2] - self.max[2])
            .max(0.0);
        dx * dx + dy * dy + dz * dz
    }

    pub fn dist_sq_to_point(&self, p: DVec3) -> f64 {
        let dx = (self.min[0] - p.x).max(p.x - self.max[0]).max(0.0);
        let dy = (self.min[1] - p.y).max(p.y - self.max[1]).max(0.0);
        let dz = (self.min[2] - p.z).max(p.z - self.max[2]).max(0.0);
        dx * dx + dy * dy + dz * dz
    }

    pub fn ray_intersects(&self, orig: DVec3, inv_dir: DVec3, t_max: f64) -> bool {
        let mut tmin = 0.0_f64;
        let mut tmax = t_max;
        for axis in 0..3 {
            let t1 = (self.min[axis] - orig[axis]) * inv_dir[axis];
            let t2 = (self.max[axis] - orig[axis]) * inv_dir[axis];
            tmin = tmin.max(t1.min(t2));
            tmax = tmax.min(t1.max(t2));
            if tmax < tmin {
                return false;
            }
        }
        true
    }
}

#[inline]
fn floor_f32(v: f64) -> f32 {
    if !v.is_finite() {
        return v as f32;
    }
    let f = v as f32;
    if (f as f64) > v {
        f.next_down()
    } else {
        f
    }
}

#[inline]
fn ceil_f32(v: f64) -> f32 {
    if !v.is_finite() {
        return v as f32;
    }
    let f = v as f32;
    if (f as f64) < v {
        f.next_up()
    } else {
        f
    }
}

/// Conservatively widened 24-byte `f32` bounding box for compact BVH nodes.
/// Every `f64` point inside the source `Aabb` is guaranteed to lie inside `Aabb32`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Aabb32 {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb32 {
    #[inline]
    pub fn from_aabb(b: &Aabb) -> Self {
        Self {
            min: [floor_f32(b.min[0]), floor_f32(b.min[1]), floor_f32(b.min[2])],
            max: [ceil_f32(b.max[0]), ceil_f32(b.max[1]), ceil_f32(b.max[2])],
        }
    }

    #[inline]
    pub fn overlaps(&self, other: &Self) -> bool {
        self.min[0] <= other.max[0]
            && self.max[0] >= other.min[0]
            && self.min[1] <= other.max[1]
            && self.max[1] >= other.min[1]
            && self.min[2] <= other.max[2]
            && self.max[2] >= other.min[2]
    }

    #[inline]
    pub fn overlaps_aabb(&self, other: &Aabb) -> bool {
        (self.min[0] as f64) <= other.max[0]
            && (self.max[0] as f64) >= other.min[0]
            && (self.min[1] as f64) <= other.max[1]
            && (self.max[1] as f64) >= other.min[1]
            && (self.min[2] as f64) <= other.max[2]
            && (self.max[2] as f64) >= other.min[2]
    }

    #[inline]
    pub fn overlaps_expanded(&self, other: &Self, pad: f64) -> bool {
        (self.min[0] as f64) - pad <= (other.max[0] as f64)
            && (self.max[0] as f64) + pad >= (other.min[0] as f64)
            && (self.min[1] as f64) - pad <= (other.max[1] as f64)
            && (self.max[1] as f64) + pad >= (other.min[1] as f64)
            && (self.min[2] as f64) - pad <= (other.max[2] as f64)
            && (self.max[2] as f64) + pad >= (other.min[2] as f64)
    }

    #[inline]
    pub fn dist_sq_to_aabb(&self, other: &Self) -> f64 {
        let dx = ((self.min[0] as f64) - (other.max[0] as f64))
            .max((other.min[0] as f64) - (self.max[0] as f64))
            .max(0.0);
        let dy = ((self.min[1] as f64) - (other.max[1] as f64))
            .max((other.min[1] as f64) - (self.max[1] as f64))
            .max(0.0);
        let dz = ((self.min[2] as f64) - (other.max[2] as f64))
            .max((other.min[2] as f64) - (self.max[2] as f64))
            .max(0.0);
        dx * dx + dy * dy + dz * dz
    }

    #[inline]
    pub fn dist_sq_to_point(&self, p: DVec3) -> f64 {
        let dx = ((self.min[0] as f64) - p.x)
            .max(p.x - (self.max[0] as f64))
            .max(0.0);
        let dy = ((self.min[1] as f64) - p.y)
            .max(p.y - (self.max[1] as f64))
            .max(0.0);
        let dz = ((self.min[2] as f64) - p.z)
            .max(p.z - (self.max[2] as f64))
            .max(0.0);
        dx * dx + dy * dy + dz * dz
    }

    #[inline]
    pub fn ray_intersects(&self, orig: DVec3, inv_dir: DVec3, t_max: f64) -> bool {
        let mut tmin = 0.0_f64;
        let mut tmax = t_max;
        for axis in 0..3 {
            let t1 = (self.min[axis] as f64 - orig[axis]) * inv_dir[axis];
            let t2 = (self.max[axis] as f64 - orig[axis]) * inv_dir[axis];
            tmin = tmin.max(t1.min(t2));
            tmax = tmax.min(t1.max(t2));
            if tmax < tmin {
                return false;
            }
        }
        true
    }
}

/// Compact 32-byte BVH node (2 nodes per 64-byte cache line; pre-order DFS layout).
/// - Leaf (`tri_count > 0`): triangles live in `tri_indices[first..first + tri_count]`.
/// - Internal (`tri_count == 0`): left child is `node_idx + 1`, right child is `first`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct BvhNode {
    pub aabb: Aabb32,
    pub first: u32,
    pub tri_count: u32,
}

const _: () = assert!(std::mem::size_of::<BvhNode>() == 32);

impl BvhNode {
    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.tri_count > 0
    }

    #[inline]
    pub fn left_child(node_idx: usize) -> usize {
        node_idx + 1
    }

    #[inline]
    pub fn right_child(&self) -> usize {
        self.first as usize
    }

    #[inline]
    pub fn tri_range(&self) -> std::ops::Range<usize> {
        let s = self.first as usize;
        s..s + self.tri_count as usize
    }
}

#[derive(Debug, Clone)]
pub struct Bvh {
    pub nodes: Vec<BvhNode>,
    pub tri_indices: Vec<usize>,
}

impl Bvh {
    pub fn build(verts: &[DVec3], tris: &[[usize; 3]]) -> Self {
        let mut tri_indices: Vec<usize> = (0..tris.len()).collect();
        let tri_aabbs: Vec<(Aabb, DVec3)> = tris
            .iter()
            .map(|t| {
                let mut b = Aabb::empty();
                let v0 = verts[t[0]];
                let v1 = verts[t[1]];
                let v2 = verts[t[2]];
                b.expand_point(v0);
                b.expand_point(v1);
                b.expand_point(v2);
                (b, (v0 + v1 + v2) / 3.0)
            })
            .collect();

        let mut nodes = Vec::with_capacity((tris.len() / 3).saturating_mul(2).max(1));
        if !tris.is_empty() {
            Self::build_node(&mut nodes, &mut tri_indices, &tri_aabbs, 0, tris.len());
        }
        Self { nodes, tri_indices }
    }

    fn build_node(
        nodes: &mut Vec<BvhNode>,
        tri_indices: &mut [usize],
        tri_aabbs: &[(Aabb, DVec3)],
        start: usize,
        end: usize,
    ) -> usize {
        let mut aabb = Aabb::empty();
        let mut cent_aabb = Aabb::empty();
        for &ti in &tri_indices[start..end] {
            aabb.expand_aabb(&tri_aabbs[ti].0);
            cent_aabb.expand_point(tri_aabbs[ti].1);
        }
        let node_idx = nodes.len();
        let count = end - start;
        nodes.push(BvhNode {
            aabb: Aabb32::from_aabb(&aabb),
            first: start as u32,
            tri_count: if count <= 6 { count as u32 } else { 0 },
        });

        if count <= 6 {
            return node_idx;
        }

        let sz = cent_aabb.size();
        let axis = if sz.x >= sz.y && sz.x >= sz.z {
            0
        } else if sz.y >= sz.z {
            1
        } else {
            2
        };

        let mid = start + count / 2;
        tri_indices[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            tri_aabbs[a].1[axis]
                .partial_cmp(&tri_aabbs[b].1[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let left = Self::build_node(nodes, tri_indices, tri_aabbs, start, mid);
        debug_assert_eq!(left, node_idx + 1);
        let right = Self::build_node(nodes, tri_indices, tri_aabbs, mid, end);
        nodes[node_idx].first = right as u32;
        node_idx
    }
}

#[derive(Debug, Clone)]
pub struct TriMesh {
    pub name: String,
    pub node_name: String,
    pub material_name: String,
    pub material_index: Option<usize>,
    pub verts: Vec<DVec3>,
    pub normals: Vec<DVec3>,
    pub uvs: Vec<DVec2>,
    pub tris: Vec<[usize; 3]>,
    pub aabb: Aabb,
    pub bvh: Bvh,
}

impl TriMesh {
    pub fn new(
        name: String,
        node_name: String,
        material_name: String,
        material_index: Option<usize>,
        verts: Vec<DVec3>,
        normals: Vec<DVec3>,
        uvs: Vec<DVec2>,
        tris: Vec<[usize; 3]>,
    ) -> Self {
        let mut aabb = Aabb::empty();
        for &v in &verts {
            aabb.expand_point(v);
        }
        let bvh = Bvh::build(&verts, &tris);
        Self {
            name,
            node_name,
            material_name,
            material_index,
            verts,
            normals,
            uvs,
            tris,
            aabb,
            bvh,
        }
    }

    /// Create a TriMesh with an empty BVH (useful for throwaway topology checks).
    pub fn without_bvh(
        name: String,
        node_name: String,
        material_name: String,
        material_index: Option<usize>,
        verts: Vec<DVec3>,
        normals: Vec<DVec3>,
        uvs: Vec<DVec2>,
        tris: Vec<[usize; 3]>,
    ) -> Self {
        let mut aabb = Aabb::empty();
        for &v in &verts {
            aabb.expand_point(v);
        }
        Self {
            name,
            node_name,
            material_name,
            material_index,
            verts,
            normals,
            uvs,
            tris,
            aabb,
            bvh: Bvh {
                nodes: Vec::new(),
                tri_indices: Vec::new(),
            },
        }
    }

    /// Uniformly scale vertices, AABB, and BVH node bounds in O(V + N) without rebuilding the BVH.
    pub fn scaled(&self, factor: f64) -> Self {
        if (factor - 1.0).abs() < 1e-12 {
            return self.clone();
        }
        let verts: Vec<DVec3> = self.verts.iter().map(|&v| v * factor).collect();
        let mut aabb = Aabb::empty();
        for &v in &verts {
            aabb.expand_point(v);
        }
        let nodes: Vec<BvhNode> = self
            .bvh
            .nodes
            .iter()
            .map(|n| {
                let b = Aabb {
                    min: [
                        (n.aabb.min[0] as f64) * factor,
                        (n.aabb.min[1] as f64) * factor,
                        (n.aabb.min[2] as f64) * factor,
                    ],
                    max: [
                        (n.aabb.max[0] as f64) * factor,
                        (n.aabb.max[1] as f64) * factor,
                        (n.aabb.max[2] as f64) * factor,
                    ],
                };
                BvhNode {
                    aabb: Aabb32::from_aabb(&b),
                    first: n.first,
                    tri_count: n.tri_count,
                }
            })
            .collect();
        Self {
            name: self.name.clone(),
            node_name: self.node_name.clone(),
            material_name: self.material_name.clone(),
            material_index: self.material_index,
            verts,
            normals: self.normals.clone(),
            uvs: self.uvs.clone(),
            tris: self.tris.clone(),
            aabb,
            bvh: Bvh {
                nodes,
                tri_indices: self.bvh.tri_indices.clone(),
            },
        }
    }

    /// Deterministic SHA-256 content fingerprint of world-space geometry (`verts`, `normals`, `tris`).
    pub fn content_sha256(&self) -> String {
        let mut h = crate::digest::Sha256::new();
        h.update(b"trimesh-v1:");
        h.update(&(self.verts.len() as u64).to_le_bytes());
        for v in &self.verts {
            h.update(&v.x.to_bits().to_le_bytes());
            h.update(&v.y.to_bits().to_le_bytes());
            h.update(&v.z.to_bits().to_le_bytes());
        }
        h.update(&(self.normals.len() as u64).to_le_bytes());
        for n in &self.normals {
            h.update(&n.x.to_bits().to_le_bytes());
            h.update(&n.y.to_bits().to_le_bytes());
            h.update(&n.z.to_bits().to_le_bytes());
        }
        h.update(&(self.tris.len() as u64).to_le_bytes());
        for t in &self.tris {
            h.update(&(t[0] as u64).to_le_bytes());
            h.update(&(t[1] as u64).to_le_bytes());
            h.update(&(t[2] as u64).to_le_bytes());
        }
        h.finish_hex()
    }

    pub fn transformed(&self, mat: DMat4) -> Self {
        let verts: Vec<DVec3> = self
            .verts
            .iter()
            .map(|&v| mat.transform_point3(v))
            .collect();
        let normal_mat = mat.inverse().transpose();
        let normals: Vec<DVec3> = self
            .normals
            .iter()
            .map(|&n| normal_mat.transform_vector3(n).normalize_or_zero())
            .collect();
        Self::new(
            self.name.clone(),
            self.node_name.clone(),
            self.material_name.clone(),
            self.material_index,
            verts,
            normals,
            self.uvs.clone(),
            self.tris.clone(),
        )
    }

    pub fn surface_area(&self) -> f64 {
        self.tris
            .iter()
            .map(|t| {
                let a = self.verts[t[0]];
                let b = self.verts[t[1]];
                let c = self.verts[t[2]];
                0.5 * (b - a).cross(c - a).length()
            })
            .sum()
    }

    pub fn signed_volume(&self) -> f64 {
        self.tris
            .iter()
            .map(|t| {
                let a = self.verts[t[0]];
                let b = self.verts[t[1]];
                let c = self.verts[t[2]];
                a.dot(b.cross(c)) / 6.0
            })
            .sum()
    }

    /// Raycast returning `(t, tri_index, normal)` for closest positive hit.
    pub fn raycast(&self, orig: DVec3, dir: DVec3, t_max: f64) -> Option<(f64, usize, DVec3)> {
        if self.bvh.nodes.is_empty() {
            return None;
        }
        let dir = dir.normalize_or_zero();
        if dir.length_squared() < 1e-12 {
            return None;
        }
        let inv_dir = DVec3::new(
            if dir.x.abs() > 1e-15 {
                1.0 / dir.x
            } else {
                f64::INFINITY
            },
            if dir.y.abs() > 1e-15 {
                1.0 / dir.y
            } else {
                f64::INFINITY
            },
            if dir.z.abs() > 1e-15 {
                1.0 / dir.z
            } else {
                f64::INFINITY
            },
        );

        let mut best_t = t_max;
        let mut best_hit: Option<(f64, usize, DVec3)> = None;
        let mut stack = [0usize; 64];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let ni = stack[sp];
            let node = &self.bvh.nodes[ni];
            if !node.aabb.ray_intersects(orig, inv_dir, best_t) {
                continue;
            }
            if node.is_leaf() {
                for &ti in &self.bvh.tri_indices[node.tri_range()] {
                    let t_idx = self.tris[ti];
                    let v0 = self.verts[t_idx[0]];
                    let v1 = self.verts[t_idx[1]];
                    let v2 = self.verts[t_idx[2]];
                    if let Some(t) = ray_triangle(orig, dir, v0, v1, v2) {
                        if t > 1e-7 && t < best_t {
                            best_t = t;
                            let n = (v1 - v0).cross(v2 - v0).normalize_or_zero();
                            best_hit = Some((t, ti, n));
                        }
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.right_child();
                stack[sp + 1] = BvhNode::left_child(ni);
                sp += 2;
            }
        }
        best_hit
    }

    /// Count ray hits (used for odd-even inside/outside parity on closed meshes).
    pub fn ray_hit_count(&self, orig: DVec3, dir: DVec3) -> usize {
        if self.bvh.nodes.is_empty() {
            return 0;
        }
        let dir = dir.normalize_or_zero();
        let inv_dir = DVec3::new(
            if dir.x.abs() > 1e-15 {
                1.0 / dir.x
            } else {
                f64::INFINITY
            },
            if dir.y.abs() > 1e-15 {
                1.0 / dir.y
            } else {
                f64::INFINITY
            },
            if dir.z.abs() > 1e-15 {
                1.0 / dir.z
            } else {
                f64::INFINITY
            },
        );
        let mut hits = Vec::new();
        let mut stack = [0usize; 64];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let ni = stack[sp];
            let node = &self.bvh.nodes[ni];
            if !node.aabb.ray_intersects(orig, inv_dir, f64::INFINITY) {
                continue;
            }
            if node.is_leaf() {
                for &ti in &self.bvh.tri_indices[node.tri_range()] {
                    let t_idx = self.tris[ti];
                    if let Some(t) = ray_triangle(
                        orig,
                        dir,
                        self.verts[t_idx[0]],
                        self.verts[t_idx[1]],
                        self.verts[t_idx[2]],
                    ) {
                        if t > 1e-7 {
                            hits.push(t);
                        }
                    }
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.right_child();
                stack[sp + 1] = BvhNode::left_child(ni);
                sp += 2;
            }
        }
        hits.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        // Deduplicate near-identical edge hits
        let mut count = 0usize;
        let mut last = -1.0_f64;
        for h in hits {
            if (h - last).abs() > 1e-5 {
                count += 1;
                last = h;
            }
        }
        count
    }

    /// Closest point on mesh surface `(distance, closest_pt, normal)`.
    pub fn closest_point(&self, p: DVec3) -> Option<(f64, DVec3, DVec3)> {
        if self.bvh.nodes.is_empty() {
            return None;
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_pt = DVec3::ZERO;
        let mut best_n = DVec3::Y;
        let mut stack = [0usize; 64];
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let ni = stack[sp];
            let node = &self.bvh.nodes[ni];
            if node.aabb.dist_sq_to_point(p) >= best_d2 {
                continue;
            }
            if node.is_leaf() {
                for &ti in &self.bvh.tri_indices[node.tri_range()] {
                    let t_idx = self.tris[ti];
                    let v0 = self.verts[t_idx[0]];
                    let v1 = self.verts[t_idx[1]];
                    let v2 = self.verts[t_idx[2]];
                    let q = closest_point_on_triangle(p, v0, v1, v2);
                    let d2 = p.distance_squared(q);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_pt = q;
                        best_n = (v1 - v0).cross(v2 - v0).normalize_or_zero();
                    }
                }
            } else if sp + 2 <= stack.len() {
                let left = BvhNode::left_child(ni);
                let right = node.right_child();
                let dl = self.bvh.nodes[left].aabb.dist_sq_to_point(p);
                let dr = self.bvh.nodes[right].aabb.dist_sq_to_point(p);
                if dl < dr {
                    stack[sp] = right;
                    stack[sp + 1] = left;
                } else {
                    stack[sp] = left;
                    stack[sp + 1] = right;
                }
                sp += 2;
            }
        }
        Some((best_d2.sqrt(), best_pt, best_n))
    }

    /// Approximate signed distance (negative inside watertight mesh, positive outside).
    pub fn signed_distance(&self, p: DVec3) -> f64 {
        let Some((dist, _, _)) = self.closest_point(p) else {
            return f64::INFINITY;
        };
        if !self
            .aabb
            .expanded_by(1e-4)
            .overlaps(&Aabb::from_center_size(p, DVec3::ZERO))
        {
            return dist;
        }
        // Majority vote of 3 skewed rays avoids grazing edge artifacts
        let dirs = [
            DVec3::new(0.8192, 0.3714, 0.4368),
            DVec3::new(-0.4123, 0.7891, 0.4553),
            DVec3::new(0.2891, -0.5123, 0.8087),
        ];
        let inside_votes = dirs
            .iter()
            .filter(|&&d| self.ray_hit_count(p, d) % 2 == 1)
            .count();
        if inside_votes >= 2 {
            -dist
        } else {
            dist
        }
    }

    /// Manifold & watertightness stats on welded vertex positions.
    pub fn topology_stats(&self) -> TopologyStats {
        let mut nan_verts = 0usize;
        let mut degenerate_tris = 0usize;
        let mut weld_map: HashMap<(i64, i64, i64), usize> = HashMap::new();
        let mut welded_ids = Vec::with_capacity(self.verts.len());
        let scale = 1e5_f64;

        for &v in &self.verts {
            if !v.is_finite() {
                nan_verts += 1;
                welded_ids.push(usize::MAX);
                continue;
            }
            let key = (
                (v.x * scale).round() as i64,
                (v.y * scale).round() as i64,
                (v.z * scale).round() as i64,
            );
            let next_id = weld_map.len();
            let id = *weld_map.entry(key).or_insert(next_id);
            welded_ids.push(id);
        }

        let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
        let mut uf = UnionFind::new(weld_map.len());
        let mut active_verts = HashSet::new();

        for t in &self.tris {
            let a = self.verts[t[0]];
            let b = self.verts[t[1]];
            let c = self.verts[t[2]];
            if 0.5 * (b - a).cross(c - a).length() < 1e-12 {
                degenerate_tris += 1;
                continue;
            }
            let w0 = welded_ids[t[0]];
            let w1 = welded_ids[t[1]];
            let w2 = welded_ids[t[2]];
            if w0 == usize::MAX
                || w1 == usize::MAX
                || w2 == usize::MAX
                || w0 == w1
                || w1 == w2
                || w2 == w0
            {
                degenerate_tris += 1;
                continue;
            }
            active_verts.insert(w0);
            active_verts.insert(w1);
            active_verts.insert(w2);
            uf.union(w0, w1);
            uf.union(w1, w2);
            for (u, v) in [(w0, w1), (w1, w2), (w2, w0)] {
                let e = if u < v { (u, v) } else { (v, u) };
                *edge_counts.entry(e).or_insert(0) += 1;
            }
        }

        let boundary_edges = edge_counts.values().filter(|&&c| c == 1).count();
        let non_manifold_edges = edge_counts.values().filter(|&&c| c > 2).count();
        let roots: HashSet<usize> = active_verts.iter().map(|&v| uf.find(v)).collect();

        // Check exterior sharp edges (> 85 deg dihedral angle) as craftsmanship signal
        let sharp_90_ratio = self.sharp_edge_ratio(&welded_ids);

        TopologyStats {
            verts: self.verts.len(),
            tris: self.tris.len(),
            nan_verts,
            degenerate_tris,
            boundary_edges,
            non_manifold_edges,
            watertight: boundary_edges == 0
                && non_manifold_edges == 0
                && nan_verts == 0
                && !self.tris.is_empty(),
            components: roots.len(),
            sharp_edge_ratio: sharp_90_ratio,
        }
    }

    fn sharp_edge_ratio(&self, welded_ids: &[usize]) -> f64 {
        let mut edge_normals: HashMap<(usize, usize), Vec<DVec3>> = HashMap::new();
        for t in &self.tris {
            let w0 = welded_ids[t[0]];
            let w1 = welded_ids[t[1]];
            let w2 = welded_ids[t[2]];
            if w0 == usize::MAX || w1 == usize::MAX || w2 == usize::MAX {
                continue;
            }
            let n = (self.verts[t[1]] - self.verts[t[0]])
                .cross(self.verts[t[2]] - self.verts[t[0]])
                .normalize_or_zero();
            if n.length_squared() < 0.5 {
                continue;
            }
            for (u, v) in [(w0, w1), (w1, w2), (w2, w0)] {
                let e = if u < v { (u, v) } else { (v, u) };
                edge_normals.entry(e).or_default().push(n);
            }
        }
        let mut non_coplanar = 0usize;
        let mut razor_sharp = 0usize;
        for ns in edge_normals.values() {
            if ns.len() == 2 {
                let dot = ns[0].dot(ns[1]).clamp(-1.0, 1.0);
                let angle_deg = dot.acos().to_degrees();
                if angle_deg > 10.0 {
                    non_coplanar += 1;
                    if angle_deg > 84.0 {
                        razor_sharp += 1;
                    }
                }
            }
        }
        if non_coplanar == 0 {
            0.0
        } else {
            razor_sharp as f64 / non_coplanar as f64
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopologyStats {
    pub verts: usize,
    pub tris: usize,
    pub nan_verts: usize,
    pub degenerate_tris: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub watertight: bool,
    pub components: usize,
    pub sharp_edge_ratio: f64,
}

pub struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    pub fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    pub fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[ra] = rb;
        }
    }
}

/// Möller-Trumbore ray-triangle intersection.
pub fn ray_triangle(orig: DVec3, dir: DVec3, v0: DVec3, v1: DVec3, v2: DVec3) -> Option<f64> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / a;
    let s = orig - v0;
    let u = f * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > 1e-9 {
        Some(t)
    } else {
        None
    }
}

/// Exact closest point on triangle `(a, b, c)` to point `p` (Ericson, Real-Time Collision Detection).
pub fn closest_point_on_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return a + ab * v;
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return a + ac * w;
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    a + ab * v + ac * w
}

/// Test whether two non-coplanar triangles intersect strictly inside their interiors/edges
/// (shrunk slightly by `eps` so intentional exact touching along a shared hinge/seam is not a false collision).
pub fn triangles_intersect_strict(
    a0: DVec3,
    a1: DVec3,
    a2: DVec3,
    b0: DVec3,
    b1: DVec3,
    b2: DVec3,
    eps: f64,
) -> Option<DVec3> {
    let na = (a1 - a0).cross(a2 - a0);
    let nb = (b1 - b0).cross(b2 - b0);
    let na_len = na.length();
    let nb_len = nb.length();
    if na_len < 1e-12 || nb_len < 1e-12 {
        return None;
    }
    let na = na / na_len;
    let nb = nb / nb_len;

    // Signed distances of B vertices to plane A
    let db = [(b0 - a0).dot(na), (b1 - a0).dot(na), (b2 - a0).dot(na)];
    if (db[0] > -eps && db[1] > -eps && db[2] > -eps) || (db[0] < eps && db[1] < eps && db[2] < eps)
    {
        return None;
    }
    // Signed distances of A vertices to plane B
    let da = [(a0 - b0).dot(nb), (a1 - b0).dot(nb), (a2 - b0).dot(nb)];
    if (da[0] > -eps && da[1] > -eps && da[2] > -eps) || (da[0] < eps && da[1] < eps && da[2] < eps)
    {
        return None;
    }

    // Check segment crossings of triangle B edges against triangle A, and vice versa
    let b_verts = [b0, b1, b2];
    let a_verts = [a0, a1, a2];
    for &(i, j) in &[(0, 1), (1, 2), (2, 0)] {
        if let Some(hit) = seg_tri_strict(b_verts[i], b_verts[j], db[i], db[j], a0, a1, a2, eps) {
            return Some(hit);
        }
        if let Some(hit) = seg_tri_strict(a_verts[i], a_verts[j], da[i], da[j], b0, b1, b2, eps) {
            return Some(hit);
        }
    }
    None
}

fn seg_tri_strict(
    p0: DVec3,
    p1: DVec3,
    d0: f64,
    d1: f64,
    t0: DVec3,
    t1: DVec3,
    t2: DVec3,
    eps: f64,
) -> Option<DVec3> {
    if (d0 >= -eps && d1 >= -eps) || (d0 <= eps && d1 <= eps) {
        return None;
    }
    let denom = d0 - d1;
    if denom.abs() < 1e-12 {
        return None;
    }
    let t = d0 / denom;
    if t <= 1e-4 || t >= 1.0 - 1e-4 {
        return None;
    }
    let p = p0 + (p1 - p0) * t;
    // Barycentric inside test
    let v0 = t1 - t0;
    let v1 = t2 - t0;
    let v2 = p - t0;
    let dot00 = v0.dot(v0);
    let dot01 = v0.dot(v1);
    let dot02 = v0.dot(v2);
    let dot11 = v1.dot(v1);
    let dot12 = v1.dot(v2);
    let inv = dot00 * dot11 - dot01 * dot01;
    if inv.abs() < 1e-15 {
        return None;
    }
    let u = (dot11 * dot02 - dot01 * dot12) / inv;
    let v = (dot00 * dot12 - dot01 * dot02) / inv;
    if u > 1e-3 && v > 1e-3 && (u + v) < 1.0 - 1e-3 {
        Some(p)
    } else {
        None
    }
}

/// Detect strict collision between two TriMeshes using dual-BVH traversal.
/// Returns first collision contact point if any strict penetration exceeds `eps`.
pub fn meshes_collide(a: &TriMesh, b: &TriMesh, eps: f64) -> Option<DVec3> {
    if a.bvh.nodes.is_empty() || b.bvh.nodes.is_empty() {
        return None;
    }
    if !a.aabb.overlaps(&b.aabb) {
        return None;
    }
    let mut stack = Vec::with_capacity(64);
    stack.push((0usize, 0usize));
    while let Some((na, nb)) = stack.pop() {
        let node_a = &a.bvh.nodes[na];
        let node_b = &b.bvh.nodes[nb];
        if !node_a.aabb.overlaps(&node_b.aabb) {
            continue;
        }
        if node_a.is_leaf() && node_b.is_leaf() {
            for &ta in &a.bvh.tri_indices[node_a.tri_range()] {
                let ia = a.tris[ta];
                let (a0, a1, a2) = (a.verts[ia[0]], a.verts[ia[1]], a.verts[ia[2]]);
                for &tb in &b.bvh.tri_indices[node_b.tri_range()] {
                    let ib = b.tris[tb];
                    let (b0, b1, b2) = (b.verts[ib[0]], b.verts[ib[1]], b.verts[ib[2]]);
                    if let Some(hit) = triangles_intersect_strict(a0, a1, a2, b0, b1, b2, eps) {
                        return Some(hit);
                    }
                }
            }
        } else if node_a.is_leaf() {
            stack.push((na, node_b.right_child()));
            stack.push((na, BvhNode::left_child(nb)));
        } else if node_b.is_leaf() {
            stack.push((node_a.right_child(), nb));
            stack.push((BvhNode::left_child(na), nb));
        } else {
            let la = BvhNode::left_child(na);
            let ra = node_a.right_child();
            let lb = BvhNode::left_child(nb);
            let rb = node_b.right_child();
            stack.push((ra, rb));
            stack.push((ra, lb));
            stack.push((la, rb));
            stack.push((la, lb));
        }
    }
    None
}

/// Minimum Euclidean distance between two TriMeshes (bounded fast check via BVH).
/// Returns `0.0` if their surfaces intersect or touch.
pub fn meshes_min_distance(a: &TriMesh, b: &TriMesh, max_query_dist: f64) -> f64 {
    if a.bvh.nodes.is_empty() || b.bvh.nodes.is_empty() {
        return f64::INFINITY;
    }
    let mut best_d2 = max_query_dist * max_query_dist;
    if a.aabb.dist_sq_to_aabb(&b.aabb) >= best_d2 {
        return max_query_dist;
    }
    if meshes_collide(a, b, 1e-4).is_some() {
        return 0.0;
    }
    let mut stack = Vec::with_capacity(64);
    stack.push((0usize, 0usize));
    while let Some((na, nb)) = stack.pop() {
        let node_a = &a.bvh.nodes[na];
        let node_b = &b.bvh.nodes[nb];
        if node_a.aabb.dist_sq_to_aabb(&node_b.aabb) >= best_d2 {
            continue;
        }
        if node_a.is_leaf() && node_b.is_leaf() {
            for &ta in &a.bvh.tri_indices[node_a.tri_range()] {
                let ia = a.tris[ta];
                let va = [a.verts[ia[0]], a.verts[ia[1]], a.verts[ia[2]]];
                for &tb in &b.bvh.tri_indices[node_b.tri_range()] {
                    let ib = b.tris[tb];
                    let vb = [b.verts[ib[0]], b.verts[ib[1]], b.verts[ib[2]]];
                    let d2 = tri_tri_dist_sq(va, vb);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        if best_d2 <= 1e-10 {
                            return 0.0;
                        }
                    }
                }
            }
        } else if node_a.is_leaf() {
            stack.push((na, node_b.right_child()));
            stack.push((na, BvhNode::left_child(nb)));
        } else if node_b.is_leaf() {
            stack.push((node_a.right_child(), nb));
            stack.push((BvhNode::left_child(na), nb));
        } else {
            let la = BvhNode::left_child(na);
            let ra = node_a.right_child();
            let lb = BvhNode::left_child(nb);
            let rb = node_b.right_child();
            let pairs = [(la, lb), (la, rb), (ra, lb), (ra, rb)];
            for p in pairs {
                if a.bvh.nodes[p.0]
                    .aabb
                    .dist_sq_to_aabb(&b.bvh.nodes[p.1].aabb)
                    < best_d2
                {
                    stack.push(p);
                }
            }
        }
    }
    best_d2.sqrt()
}

fn tri_tri_dist_sq(a: [DVec3; 3], b: [DVec3; 3]) -> f64 {
    let mut best = f64::INFINITY;
    for &p in &a {
        let q = closest_point_on_triangle(p, b[0], b[1], b[2]);
        best = best.min(p.distance_squared(q));
    }
    for &p in &b {
        let q = closest_point_on_triangle(p, a[0], a[1], a[2]);
        best = best.min(p.distance_squared(q));
    }
    // Also edge-edge closest distance
    for &(i0, i1) in &[(0, 1), (1, 2), (2, 0)] {
        for &(j0, j1) in &[(0, 1), (1, 2), (2, 0)] {
            best = best.min(seg_seg_dist_sq(a[i0], a[i1], b[j0], b[j1]));
        }
    }
    best
}

fn seg_seg_dist_sq(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> f64 {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let (s, t) = if a <= 1e-12 && e <= 1e-12 {
        (0.0, 0.0)
    } else if a <= 1e-12 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-12 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom != 0.0 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    let c1 = p1 + d1 * s;
    let c2 = p2 + d2 * t;
    c1.distance_squared(c2)
}

/// Detect coplanar same-facing overlapping faces between two meshes (Z-fighting detector).
/// Returns total overlapping area in squared blueprint units.
pub fn coplanar_zfight_area(a: &TriMesh, b: &TriMesh, plane_tol: f64) -> f64 {
    if a.bvh.nodes.is_empty() || b.bvh.nodes.is_empty() {
        return 0.0;
    }
    if !a.aabb.expanded_by(plane_tol).overlaps(&b.aabb) {
        return 0.0;
    }
    let mut total_area = 0.0;
    let mut stack = Vec::with_capacity(64);
    stack.push((0usize, 0usize));
    while let Some((na, nb)) = stack.pop() {
        let node_a = &a.bvh.nodes[na];
        let node_b = &b.bvh.nodes[nb];
        if !node_a.aabb.overlaps_expanded(&node_b.aabb, plane_tol) {
            continue;
        }
        if node_a.is_leaf() && node_b.is_leaf() {
            for &ta in &a.bvh.tri_indices[node_a.tri_range()] {
                let ia = a.tris[ta];
                let (a0, a1, a2) = (a.verts[ia[0]], a.verts[ia[1]], a.verts[ia[2]]);
                let na_vec = (a1 - a0).cross(a2 - a0);
                let na_len = na_vec.length();
                if na_len < 1e-12 {
                    continue;
                }
                let n_a = na_vec / na_len;
                for &tb in &b.bvh.tri_indices[node_b.tri_range()] {
                    let ib = b.tris[tb];
                    let (b0, b1, b2) = (b.verts[ib[0]], b.verts[ib[1]], b.verts[ib[2]]);
                    let nb_vec = (b1 - b0).cross(b2 - b0);
                    let nb_len = nb_vec.length();
                    if nb_len < 1e-12 {
                        continue;
                    }
                    let n_b = nb_vec / nb_len;
                    // Z-fighting happens on same-facing coplanar faces (dot > 0.995).
                    // Opposite-facing flush contact faces (dot < -0.995) are glued/mated solids, NOT Z-fighting!
                    if n_a.dot(n_b) < 0.995 {
                        continue;
                    }
                    let d0 = (b0 - a0).dot(n_a).abs();
                    let d1 = (b1 - a0).dot(n_a).abs();
                    let d2 = (b2 - a0).dot(n_a).abs();
                    if d0 <= plane_tol && d1 <= plane_tol && d2 <= plane_tol {
                        total_area += coplanar_tri_overlap_area(a0, a1, a2, b0, b1, b2, n_a);
                    }
                }
            }
        } else if node_a.is_leaf() {
            stack.push((na, node_b.right_child()));
            stack.push((na, BvhNode::left_child(nb)));
        } else if node_b.is_leaf() {
            stack.push((node_a.right_child(), nb));
            stack.push((BvhNode::left_child(na), nb));
        } else {
            let la = BvhNode::left_child(na);
            let ra = node_a.right_child();
            let lb = BvhNode::left_child(nb);
            let rb = node_b.right_child();
            stack.push((ra, rb));
            stack.push((ra, lb));
            stack.push((la, rb));
            stack.push((la, lb));
        }
    }
    total_area
}

fn coplanar_tri_overlap_area(
    a0: DVec3,
    a1: DVec3,
    a2: DVec3,
    b0: DVec3,
    b1: DVec3,
    b2: DVec3,
    n: DVec3,
) -> f64 {
    let ref_ax = if n.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
    let u = n.cross(ref_ax).normalize();
    let v = n.cross(u);
    let proj = |p: DVec3| DVec2::new((p - a0).dot(u), (p - a0).dot(v));
    let mut poly = vec![proj(b0), proj(b1), proj(b2)];
    let clip = [proj(a0), proj(a1), proj(a2)];

    // Ensure clip triangle is CCW
    let signed = (clip[1] - clip[0]).perp_dot(clip[2] - clip[0]);
    let clip = if signed < 0.0 {
        [clip[0], clip[2], clip[1]]
    } else {
        clip
    };

    for i in 0..3 {
        let c0 = clip[i];
        let c1 = clip[(i + 1) % 3];
        let edge = c1 - c0;
        let mut next = Vec::new();
        if poly.is_empty() {
            return 0.0;
        }
        let mut prev = *poly.last().unwrap();
        let mut prev_in = edge.perp_dot(prev - c0) >= -1e-9;
        for &curr in &poly {
            let curr_in = edge.perp_dot(curr - c0) >= -1e-9;
            if curr_in {
                if !prev_in {
                    if let Some(ip) = intersect_2d(prev, curr, c0, c1) {
                        next.push(ip);
                    }
                }
                next.push(curr);
            } else if prev_in {
                if let Some(ip) = intersect_2d(prev, curr, c0, c1) {
                    next.push(ip);
                }
            }
            prev = curr;
            prev_in = curr_in;
        }
        poly = next;
    }
    if poly.len() < 3 {
        return 0.0;
    }
    let mut area2 = 0.0;
    for i in 0..poly.len() {
        let p = poly[i];
        let q = poly[(i + 1) % poly.len()];
        area2 += p.x * q.y - q.x * p.y;
    }
    0.5 * area2.abs()
}

fn intersect_2d(p0: DVec2, p1: DVec2, c0: DVec2, c1: DVec2) -> Option<DVec2> {
    let d1 = p1 - p0;
    let d2 = c1 - c0;
    let denom = d1.perp_dot(d2);
    if denom.abs() < 1e-12 {
        return None;
    }
    let t = (c0 - p0).perp_dot(d2) / denom;
    Some(p0 + d1 * t)
}

/// Extract orthographic cross-section stations along Z (`[z, half_width, y_min, y_max]`).
pub fn extract_z_stations(meshes: &[TriMesh], num_slices: usize) -> Vec<[f64; 4]> {
    let mut total = Aabb::empty();
    for m in meshes {
        total.expand_aabb(&m.aabb);
    }
    if !total.is_valid() || num_slices < 2 {
        return Vec::new();
    }
    let z0 = total.min[2];
    let z1 = total.max[2];
    let dz = (z1 - z0) / (num_slices - 1) as f64;
    let band = dz * 0.65;
    let mut stations = Vec::new();
    for i in 0..num_slices {
        let z = z0 + dz * i as f64;
        let mut max_abs_x = 0.0_f64;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for m in meshes {
            for &v in &m.verts {
                if (v.z - z).abs() <= band {
                    max_abs_x = max_abs_x.max(v.x.abs());
                    y_min = y_min.min(v.y);
                    y_max = y_max.max(v.y);
                }
            }
        }
        if y_min <= y_max {
            stations.push([z, max_abs_x, y_min, y_max]);
        }
    }
    stations
}

/// Pre-parsed glTF/GLB scene shared across `verify_geo`, `dfm`, and `verify_mech`
/// so a build pipeline decodes the binary and builds BVHs once instead of 3 times.
pub struct LoadedGlbScene {
    pub glb_path: String,
    pub glb_sha256: String,
    pub scale_from_m: f64,
    pub meshes: Vec<TriMesh>,
    pub doc: gltf::Document,
    pub buffers: Vec<gltf::buffer::Data>,
}

impl LoadedGlbScene {
    /// Load and parse a GLB/glTF once into `scale_from_m` units (`1000.0` for `mm`, `1.0` for `m`).
    pub fn load(path: &Path, scale_from_m: f64) -> Result<Self> {
        let (doc, buffers, glb_sha256) = crate::gltf_input::verified_input(path)?;
        let meshes = meshes_from_scene(&doc, &buffers, scale_from_m);
        Ok(Self {
            glb_path: path.display().to_string(),
            glb_sha256,
            scale_from_m,
            meshes,
            doc,
            buffers,
        })
    }

    /// Return meshes scaled into `target_scale_from_m` without re-parsing or rebuilding BVHs.
    pub fn meshes_at_scale(&self, target_scale_from_m: f64) -> std::borrow::Cow<'_, [TriMesh]> {
        let ratio = target_scale_from_m / self.scale_from_m;
        if (ratio - 1.0).abs() < 1e-12 {
            std::borrow::Cow::Borrowed(&self.meshes)
        } else {
            std::borrow::Cow::Owned(self.meshes.iter().map(|m| m.scaled(ratio)).collect())
        }
    }
}

/// Load all meshes from a `.glb` / `.gltf` file, scaled from glTF meters into blueprint units
/// (`scale_from_meters`, e.g. `1000.0` for `mm`, `1.0` for `m`).
pub fn load_glb_meshes(path: &Path, scale_from_meters: f64) -> Result<Vec<TriMesh>> {
    let (doc, buffers) = crate::gltf_input::open(path)
        .with_context(|| format!("failed to import glTF/GLB {:?}", path))?;
    Ok(meshes_from_scene(&doc, &buffers, scale_from_meters))
}

pub(crate) fn meshes_from_scene(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    scale_from_meters: f64,
) -> Vec<TriMesh> {
    meshes_from_scene_inner(doc, buffers, scale_from_meters, true)
}

pub(crate) fn meshes_from_scene_without_bvh(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    scale_from_meters: f64,
) -> Vec<TriMesh> {
    meshes_from_scene_inner(doc, buffers, scale_from_meters, false)
}

fn meshes_from_scene_inner(
    doc: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    scale_from_meters: f64,
    build_bvh: bool,
) -> Vec<TriMesh> {
    let mut out = Vec::new();
    let root_scale = DMat4::from_scale(DVec3::splat(scale_from_meters));

    for scene in doc.scenes() {
        for node in scene.nodes() {
            collect_gltf_node(&node, root_scale, buffers, build_bvh, &mut out);
        }
    }
    if out.is_empty() {
        for node in doc.nodes() {
            collect_gltf_node(&node, root_scale, buffers, build_bvh, &mut out);
        }
    }
    out
}

fn collect_gltf_node(
    node: &gltf::Node,
    parent_xf: DMat4,
    buffers: &[gltf::buffer::Data],
    build_bvh: bool,
    out: &mut Vec<TriMesh>,
) {
    let local_m = match node.transform() {
        gltf::scene::Transform::Matrix { matrix } => DMat4::from_cols_array_2d(&[
            [
                matrix[0][0] as f64,
                matrix[0][1] as f64,
                matrix[0][2] as f64,
                matrix[0][3] as f64,
            ],
            [
                matrix[1][0] as f64,
                matrix[1][1] as f64,
                matrix[1][2] as f64,
                matrix[1][3] as f64,
            ],
            [
                matrix[2][0] as f64,
                matrix[2][1] as f64,
                matrix[2][2] as f64,
                matrix[2][3] as f64,
            ],
            [
                matrix[3][0] as f64,
                matrix[3][1] as f64,
                matrix[3][2] as f64,
                matrix[3][3] as f64,
            ],
        ]),
        gltf::scene::Transform::Decomposed {
            translation,
            rotation,
            scale,
        } => DMat4::from_scale_rotation_translation(
            DVec3::new(scale[0] as f64, scale[1] as f64, scale[2] as f64),
            DQuat::from_xyzw(
                rotation[0] as f64,
                rotation[1] as f64,
                rotation[2] as f64,
                rotation[3] as f64,
            ),
            DVec3::new(
                translation[0] as f64,
                translation[1] as f64,
                translation[2] as f64,
            ),
        ),
    };
    let world_xf = parent_xf * local_m;
    let normal_xf = world_xf.inverse().transpose();

    if let Some(mesh) = node.mesh() {
        let node_name = node
            .name()
            .or_else(|| mesh.name())
            .unwrap_or("unnamed")
            .to_string();
        for (pi, prim) in mesh.primitives().enumerate() {
            let reader = prim.reader(|b| Some(&buffers[b.index()]));
            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let verts: Vec<DVec3> = pos_iter
                .map(|p| {
                    world_xf.transform_point3(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64))
                })
                .collect();
            let normals: Vec<DVec3> = reader
                .read_normals()
                .map(|it| {
                    it.map(|n| {
                        normal_xf
                            .transform_vector3(DVec3::new(n[0] as f64, n[1] as f64, n[2] as f64))
                            .normalize_or_zero()
                    })
                    .collect()
                })
                .unwrap_or_else(|| vec![DVec3::Y; verts.len()]);
            let uvs: Vec<DVec2> = reader
                .read_tex_coords(0)
                .map(|tc| {
                    tc.into_f32()
                        .map(|u| DVec2::new(u[0] as f64, u[1] as f64))
                        .collect()
                })
                .unwrap_or_else(|| vec![DVec2::ZERO; verts.len()]);
            let indices: Vec<usize> = match reader.read_indices() {
                Some(idx) => idx.into_u32().map(|i| i as usize).collect(),
                None => (0..verts.len()).collect(),
            };
            let mut tris = Vec::with_capacity(indices.len() / 3);
            for chunk in indices.as_chunks::<3>().0 {
                tris.push([chunk[0], chunk[1], chunk[2]]);
            }
            let mat = prim.material();
            let mat_name = mat.name().unwrap_or("default").to_string();
            let mesh_label = if mesh.primitives().len() > 1 {
                format!("{node_name}__p{pi}")
            } else {
                node_name.clone()
            };
            out.push(if build_bvh {
                TriMesh::new(
                    mesh_label,
                    node_name.clone(),
                    mat_name,
                    mat.index(),
                    verts,
                    normals,
                    uvs,
                    tris,
                )
            } else {
                TriMesh::without_bvh(
                    mesh_label,
                    node_name.clone(),
                    mat_name,
                    mat.index(),
                    verts,
                    normals,
                    uvs,
                    tris,
                )
            });
        }
    }

    for child in node.children() {
        collect_gltf_node(&child, world_xf, buffers, build_bvh, out);
    }
}

/// Load a WZ2100 `.pie` file (PIE 2/3/4) into a TriMesh scaled by `scale`.
pub fn load_pie_mesh(path: &Path, scale: f64) -> Result<TriMesh> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read PIE file {:?}", path))?;
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let mut verts = Vec::new();
    let mut tris = Vec::new();

    while let Some(line) = lines.next() {
        if let Some(rest) = line.strip_prefix("POINTS ") {
            let n: usize = rest.trim().parse().unwrap_or(0);
            let base = verts.len();
            for _ in 0..n {
                if let Some(pl) = lines.next() {
                    let nums: Vec<f64> = pl
                        .split_whitespace()
                        .filter_map(|s| s.parse::<f64>().ok())
                        .collect();
                    if nums.len() >= 3 {
                        verts.push(DVec3::new(
                            nums[0] * scale,
                            nums[1] * scale,
                            nums[2] * scale,
                        ));
                    }
                }
            }
            // Keep base offset for next POLYGONS block
            if let Some(poly_hdr) = lines.next() {
                if let Some(prest) = poly_hdr.strip_prefix("POLYGONS ") {
                    let np: usize = prest.trim().parse().unwrap_or(0);
                    for _ in 0..np {
                        if let Some(pl) = lines.next() {
                            let toks: Vec<&str> = pl.split_whitespace().collect();
                            if toks.len() >= 5 {
                                let nv: usize = toks[1].parse().unwrap_or(0);
                                if nv >= 3 && toks.len() >= 2 + nv {
                                    let idx: Vec<usize> = (0..nv)
                                        .filter_map(|k| toks[2 + k].parse::<usize>().ok())
                                        .map(|i| base + i)
                                        .collect();
                                    for k in 1..idx.len().saturating_sub(1) {
                                        tris.push([idx[0], idx[k], idx[k + 1]]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if verts.is_empty() || tris.is_empty() {
        bail!("no geometry parsed from PIE file {:?}", path);
    }
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("pie_mesh")
        .to_string();
    let normals = vec![DVec3::Y; verts.len()];
    let uvs = vec![DVec2::ZERO; verts.len()];
    Ok(TriMesh::new(
        name.clone(),
        name,
        "pie".to_string(),
        None,
        verts,
        normals,
        uvs,
        tris,
    ))
}

/// Load a simple Wavefront `.obj` file.
pub fn load_obj_mesh(path: &Path, scale: f64) -> Result<TriMesh> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read OBJ file {:?}", path))?;
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    for line in text.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("v ") {
            let p: Vec<f64> = rest
                .split_whitespace()
                .filter_map(|s| s.parse::<f64>().ok())
                .collect();
            if p.len() >= 3 {
                verts.push(DVec3::new(p[0] * scale, p[1] * scale, p[2] * scale));
            }
        } else if let Some(rest) = l.strip_prefix("f ") {
            let idx: Vec<usize> = rest
                .split_whitespace()
                .filter_map(|tok| tok.split('/').next()?.parse::<isize>().ok())
                .map(|i| {
                    if i > 0 {
                        (i - 1) as usize
                    } else {
                        (verts.len() as isize + i) as usize
                    }
                })
                .collect();
            for k in 1..idx.len().saturating_sub(1) {
                tris.push([idx[0], idx[k], idx[k + 1]]);
            }
        }
    }
    if verts.is_empty() {
        return Err(anyhow!("no vertices in OBJ {:?}", path));
    }
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("obj_mesh")
        .to_string();
    let normals = vec![DVec3::Y; verts.len()];
    let uvs = vec![DVec2::ZERO; verts.len()];
    Ok(TriMesh::new(
        name.clone(),
        name,
        "obj".to_string(),
        None,
        verts,
        normals,
        uvs,
        tris,
    ))
}

/// Load any supported 3D mesh (`.glb`, `.gltf`, `.obj`, `.pie`) into blueprint units.
pub fn load_any_meshes(path: &Path, scale_from_meters: f64) -> Result<Vec<TriMesh>> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "glb" | "gltf" => load_glb_meshes(path, scale_from_meters),
        "obj" => Ok(vec![load_obj_mesh(path, scale_from_meters)?]),
        "pie" => Ok(vec![load_pie_mesh(path, 1.0)?]),
        _ => bail!(
            "unsupported 3D mesh format {:?} (expected glb, gltf, obj, or pie)",
            path
        ),
    }
}

/// Glob matcher (`*` wildcard) for matching mesh/node names against blueprint `mesh_patterns`.
pub fn glob_matches(pattern: &str, text: &str) -> bool {
    let pat = pattern.to_ascii_lowercase();
    let txt = text.to_ascii_lowercase();
    let p_bytes = pat.as_bytes();
    let t_bytes = txt.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None, 0usize);
    while ti < t_bytes.len() {
        if pi < p_bytes.len() && (p_bytes[pi] == b'?' || p_bytes[pi] == t_bytes[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p_bytes.len() && p_bytes[pi] == b'*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p_bytes.len() && p_bytes[pi] == b'*' {
        pi += 1;
    }
    pi == p_bytes.len()
}

/// Orthographic view direction for rasterizing silhouettes & wireframe/crease edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrthoView {
    Front, // +Z looking toward -Z (horizontal = X, vertical = Y)
    Back,  // -Z looking toward +Z
    Right, // +X looking toward -X (horizontal = -Z, vertical = Y)
    Left,  // -X looking toward +X (horizontal = Z, vertical = Y)
    Top,   // +Y looking toward -Y (horizontal = X, vertical = -Z)
}

impl OrthoView {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "front" => Ok(Self::Front),
            "back" => Ok(Self::Back),
            "right" | "side" => Ok(Self::Right),
            "left" => Ok(Self::Left),
            "top" | "plan" => Ok(Self::Top),
            _ => bail!("unknown ortho view {:?} (use front|back|right|left|top)", s),
        }
    }

    pub fn project(&self, p: DVec3) -> DVec3 {
        // Returns (u_right, v_up, depth_toward_camera)
        match self {
            OrthoView::Front => DVec3::new(p.x, p.y, p.z),
            OrthoView::Back => DVec3::new(-p.x, p.y, -p.z),
            OrthoView::Right => DVec3::new(-p.z, p.y, p.x),
            OrthoView::Left => DVec3::new(p.z, p.y, -p.x),
            OrthoView::Top => DVec3::new(p.x, -p.z, p.y),
        }
    }
}

/// Rasterize a set of meshes into an orthographic depth/normal/silhouette buffer `(width, height)`.
/// Returns `(mask: Vec<bool>, edge_map: Vec<bool>, width, height)`.
pub fn rasterize_ortho_silhouette_and_edges(
    meshes: &[TriMesh],
    view: OrthoView,
    size: u32,
    pad_frac: f64,
) -> (Vec<bool>, Vec<bool>, u32, u32) {
    let w = size as usize;
    let h = size as usize;
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;

    for m in meshes {
        for &pt in &m.verts {
            let pr = view.project(pt);
            u_min = u_min.min(pr.x);
            u_max = u_max.max(pr.x);
            v_min = v_min.min(pr.y);
            v_max = v_max.max(pr.y);
        }
    }
    if !(u_min < u_max && v_min < v_max) {
        return (vec![false; w * h], vec![false; w * h], size, size);
    }

    let span = (u_max - u_min).max(v_max - v_min) * (1.0 + 2.0 * pad_frac);
    let cu = 0.5 * (u_min + u_max);
    let cv = 0.5 * (v_min + v_max);
    let px_per_unit = (size as f64) / span;

    let mut depth = vec![f64::NEG_INFINITY; w * h];
    let mut normal_buf = vec![DVec3::ZERO; w * h];
    let mut mat_buf = vec![usize::MAX; w * h];

    for (mi, m) in meshes.iter().enumerate() {
        for t in &m.tris {
            let p0 = view.project(m.verts[t[0]]);
            let p1 = view.project(m.verts[t[1]]);
            let p2 = view.project(m.verts[t[2]]);
            let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
            let to_px = |p: DVec3| {
                (
                    (p.x - cu) * px_per_unit + (w as f64) * 0.5,
                    (h as f64) * 0.5 - (p.y - cv) * px_per_unit,
                    p.z,
                )
            };
            let (x0, y0, z0) = to_px(p0);
            let (x1, y1, z1) = to_px(p1);
            let (x2, y2, z2) = to_px(p2);

            let min_x = x0.min(x1).min(x2).floor().max(0.0) as usize;
            let max_x = x0.max(x1).max(x2).ceil().min((w - 1) as f64) as usize;
            let min_y = y0.min(y1).min(y2).floor().max(0.0) as usize;
            let max_y = y0.max(y1).max(y2).ceil().min((h - 1) as f64) as usize;

            let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
            if area.abs() < 1e-6 {
                continue;
            }
            let inv_area = 1.0 / area;

            for py in min_y..=max_y {
                let fy = py as f64 + 0.5;
                for px in min_x..=max_x {
                    let fx = px as f64 + 0.5;
                    let w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * inv_area;
                    let w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * inv_area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                        let z = w0 * z0 + w1 * z1 + w2 * z2;
                        let idx = py * w + px;
                        if z > depth[idx] {
                            depth[idx] = z;
                            normal_buf[idx] = if n.z < 0.0 { -n } else { n };
                            mat_buf[idx] = mi;
                        }
                    }
                }
            }
        }
    }

    let mask: Vec<bool> = depth.iter().map(|&z| z.is_finite()).collect();
    let mut edges = vec![false; w * h];
    let depth_jump = span * 0.012;

    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            if !mask[idx] {
                continue;
            }
            let mut is_edge = false;
            for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                let ni = ny * w + nx;
                if !mask[ni] {
                    is_edge = true;
                    break;
                }
                if mat_buf[ni] != mat_buf[idx] {
                    is_edge = true;
                    break;
                }
                if (depth[ni] - depth[idx]).abs() > depth_jump {
                    is_edge = true;
                    break;
                }
                if normal_buf[ni].dot(normal_buf[idx]) < 0.88 {
                    is_edge = true;
                    break;
                }
            }
            edges[idx] = is_edge;
        }
    }
    (mask, edges, size, size)
}
