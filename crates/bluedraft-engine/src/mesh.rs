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
    // Segment strictly straddles plane by > eps on both sides (checked above), so piercing
    // anywhere on the triangle including a quad's shared interior diagonal is a genuine crossing.
    if u >= -1e-6 && v >= -1e-6 && (u + v) <= 1.0 + 1e-6 {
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

/// Measured intersection / containment penetration between two meshes in mesh units.
///
/// Explicitly distinguishes confirmed triangle crossings (`crossing_tris`), measured Euclidean
/// interior depth (`measured_depth`), unknown depth (`measured_depth == None`, e.g. open-sheet
/// crossings), and safety-cap truncation (`truncated`).
#[derive(Debug, Clone, Copy)]
pub struct MeshPenetration {
    /// Representative world-space point of deepest penetration (or crossing).
    pub point: DVec3,
    /// Conservative separation-depth lower bound in mesh units (exact convex MTD for convex
    /// closed pairs; `max(hull_mtd_lb, surface_depth_lb)` for non-convex closed pairs; `None`
    /// when either mesh is open/non-watertight).
    pub measured_depth: Option<f64>,
    /// Rigorous conservative upper bound on separation depth:
    /// - Exact SAT / 3D GJK-EPA Minimum Translation Depth (MTD) for closed convex pairs.
    /// - Rigorous convex-hull GJK-EPA separation upper bound `MTD(conv(A), conv(B))` for closed
    ///   non-convex pairs (when EPA converges tightly and BnB is non-truncated & unambiguous).
    /// - `None` when either mesh is open/non-watertight, EPA fails to converge, initial overlap
    ///   overflowed, or medial-axis depth is ambiguous.
    pub depth_upper_bound: Option<f64>,
    /// Local BnB interior surface-depth lower bound (detects concave-pocket deepening even when
    /// outer convex-hull MTD remains constant).
    pub surface_depth_lb: Option<f64>,
    /// Local BnB interior surface-depth upper bound (for conservative concave-pocket deepening).
    pub surface_depth_ub: Option<f64>,
    /// True iff both meshes are strictly oriented 2-manifold watertight closed solids with
    /// zero duplicate/opposing faces and non-zero enclosed signed volume per component.
    pub both_closed: bool,
    /// True if a non-convex closed overlap shows medial-axis inversion ambiguity where surface
    /// distance can shrink with deeper overlap (approval must be withheld).
    pub depth_ambiguous: bool,
    /// Number of strictly crossing triangle pairs found via dual-BVH traversal.
    pub crossing_tris: usize,
    /// Number of sampled vertices/centroids strictly inside the opposing oriented solid.
    pub contained_verts: usize,
    /// True if crossing cap, initial-triangle cap, BnB split cap, or EPA cap was hit before convergence.
    pub truncated: bool,
}

/// Returns `true` iff `mesh` is a strictly oriented 2-manifold watertight closed solid:
/// - Zero duplicate or opposing triangles (`{q0, q1, q2}` appears at most once).
/// - Strict oriented 2-manifold half-edge pairing (`directed[(u, v)] == 1 && directed[(v, u)] == 1`).
/// - Non-zero enclosed signed volume per connected component (`|vol| > 1e-7 * comp_aabb_vol`),
///   rejecting zero-volume doubled open shells even with flipped diagonals or attached closed parts.
pub fn is_closed_watertight(mesh: &TriMesh) -> bool {
    if mesh.tris.len() < 4 {
        return false;
    }
    let ext = DVec3::from_array(mesh.aabb.max) - DVec3::from_array(mesh.aabb.min);
    if !ext.is_finite() || ext.x <= 1e-9 || ext.y <= 1e-9 || ext.z <= 1e-9 {
        return false;
    }
    let quant = |p: DVec3| -> [i64; 3] {
        let q = |v: f64| {
            let k = (v * 1e5).round() as i64;
            if k == 0 { 0 } else { k }
        };
        [q(p.x), q(p.y), q(p.z)]
    };

    let mut weld_map: HashMap<[i64; 3], usize> = HashMap::with_capacity(mesh.verts.len());
    let mut welded_ids: Vec<usize> = Vec::with_capacity(mesh.verts.len());
    for &v in &mesh.verts {
        if !v.is_finite() {
            return false;
        }
        let next_id = weld_map.len();
        let id = *weld_map.entry(quant(v)).or_insert(next_id);
        welded_ids.push(id);
    }

    let mut seen_faces: HashSet<[usize; 3]> = HashSet::with_capacity(mesh.tris.len());
    let mut directed: HashMap<(usize, usize), usize> = HashMap::with_capacity(mesh.tris.len() * 3);
    let mut uf = UnionFind::new(weld_map.len());
    let mut active_tris: Vec<([usize; 3], [DVec3; 3])> = Vec::with_capacity(mesh.tris.len());

    for &[i0, i1, i2] in &mesh.tris {
        let (v0, v1, v2) = (mesh.verts[i0], mesh.verts[i1], mesh.verts[i2]);
        let (w0, w1, w2) = (welded_ids[i0], welded_ids[i1], welded_ids[i2]);
        if w0 == w1 || w1 == w2 || w2 == w0 {
            continue;
        }
        if (v1 - v0).cross(v2 - v0).length() <= 1e-14 {
            continue;
        }
        let mut fkey = [w0, w1, w2];
        fkey.sort_unstable();
        // Reject duplicate or opposing faces (defeats doubled open shells immediately!).
        if !seen_faces.insert(fkey) {
            return false;
        }
        uf.union(w0, w1);
        uf.union(w1, w2);
        for (u, v) in [(w0, w1), (w1, w2), (w2, w0)] {
            let cnt = directed.entry((u, v)).or_insert(0);
            *cnt += 1;
            if *cnt > 1 {
                return false;
            }
        }
        active_tris.push(([w0, w1, w2], [v0, v1, v2]));
    }

    if active_tris.len() < 4 || directed.len() < 12 {
        return false;
    }
    // Every directed half-edge must have a unique opposite twin (strict oriented 2-manifold closure).
    for (&(u, v), &cnt) in &directed {
        if cnt != 1 || directed.get(&(v, u)).copied() != Some(1) {
            return false;
        }
    }

    // Require every connected component to enclose genuine non-zero 3D volume.
    struct CompAccum {
        ref_pt: DVec3,
        vol6: f64,
        tris: usize,
        min: DVec3,
        max: DVec3,
    }
    let mut comps: HashMap<usize, CompAccum> = HashMap::new();
    for &(w, v) in &active_tris {
        let root = uf.find(w[0]);
        let entry = comps.entry(root).or_insert_with(|| CompAccum {
            ref_pt: v[0],
            vol6: 0.0,
            tris: 0,
            min: v[0],
            max: v[0],
        });
        let a = v[0] - entry.ref_pt;
        let b = v[1] - entry.ref_pt;
        let c = v[2] - entry.ref_pt;
        entry.vol6 += a.dot(b.cross(c));
        entry.tris += 1;
        entry.min = entry.min.min(v[0]).min(v[1]).min(v[2]);
        entry.max = entry.max.max(v[0]).max(v[1]).max(v[2]);
    }
    if comps.is_empty() {
        return false;
    }
    for comp in comps.values() {
        if comp.tris < 4 {
            return false;
        }
        let ce = comp.max - comp.min;
        let aabb_vol = ce.x * ce.y * ce.z;
        if aabb_vol <= 1e-18 {
            return false;
        }
        let vol = (comp.vol6 / 6.0).abs();
        if vol <= 1e-7 * aabb_vol {
            return false;
        }
    }
    true
}

/// Returns `true` iff `mesh` is a watertight closed convex polyhedron (every face plane is a
/// supporting hyperplane of all vertices, regardless of global winding orientation).
pub fn is_convex_closed(mesh: &TriMesh) -> bool {
    if !is_closed_watertight(mesh) {
        return false;
    }
    let quant = |p: DVec3| -> [i64; 3] {
        let q = |v: f64| {
            let k = (v * 1e5).round() as i64;
            if k == 0 { 0 } else { k }
        };
        [q(p.x), q(p.y), q(p.z)]
    };
    let mut uniq_map: std::collections::BTreeMap<[i64; 3], DVec3> = std::collections::BTreeMap::new();
    for &v in &mesh.verts {
        uniq_map.entry(quant(v)).or_insert(v);
        if uniq_map.len() > 2048 {
            return false;
        }
    }
    let uniq_verts: Vec<DVec3> = uniq_map.into_values().collect();
    let diag = (DVec3::from_array(mesh.aabb.max) - DVec3::from_array(mesh.aabb.min)).length();
    let plane_tol = (diag * 1e-5).max(1e-9);

    let mut seen_planes: std::collections::BTreeSet<([i64; 3], i64)> =
        std::collections::BTreeSet::new();
    for &[i0, i1, i2] in &mesh.tris {
        let (v0, v1, v2) = (mesh.verts[i0], mesh.verts[i1], mesh.verts[i2]);
        let raw_n = (v1 - v0).cross(v2 - v0);
        let n_len = raw_n.length();
        if n_len <= 1e-12 {
            continue;
        }
        let mut n = raw_n / n_len;
        if n.x < -1e-9
            || (n.x.abs() <= 1e-9 && n.y < -1e-9)
            || (n.x.abs() <= 1e-9 && n.y.abs() <= 1e-9 && n.z < 0.0)
        {
            n = -n;
        }
        let d = n.dot(v0);
        let pk = (quant(n), (d * 1e5).round() as i64);
        if !seen_planes.insert(pk) {
            continue;
        }
        let mut min_s = f64::INFINITY;
        let mut max_s = f64::NEG_INFINITY;
        for &v in &uniq_verts {
            let s = n.dot(v) - d;
            if s < min_s { min_s = s; }
            if s > max_s { max_s = s; }
            if min_s < -plane_tol && max_s > plane_tol {
                return false;
            }
        }
    }
    !seen_planes.is_empty()
}

/// Exact Separating Axis Theorem (SAT) Minimum Translation Depth (MTD) for two closed convex
/// polyhedra. Filters coplanar interior triangulation diagonals before generating cross-product
/// axes so subdivided flat faces (e.g. 324-tri cubes) collapse back to true dihedral edge axes.
fn convex_sat_mtd(a: &TriMesh, b: &TriMesh, eps: f64) -> Option<(f64, DVec3)> {
    let quant_pos = |p: DVec3| -> [i64; 3] {
        let q = |v: f64| {
            let k = (v * 1e5).round() as i64;
            if k == 0 { 0 } else { k }
        };
        [q(p.x), q(p.y), q(p.z)]
    };
    let quant_dir = |mut u: DVec3| -> Option<([i64; 3], DVec3)> {
        let len = u.length();
        if len <= 1e-12 {
            return None;
        }
        u /= len;
        if u.x < -1e-9
            || (u.x.abs() <= 1e-9 && u.y < -1e-9)
            || (u.x.abs() <= 1e-9 && u.y.abs() <= 1e-9 && u.z < 0.0)
        {
            u = -u;
        }
        let q = |v: f64| {
            let k = (v * 1e4).round() as i64;
            if k == 0 { 0 } else { k }
        };
        Some(([q(u.x), q(u.y), q(u.z)], u))
    };

    let collect_axes = |m: &TriMesh| -> (Vec<DVec3>, Vec<DVec3>) {
        let mut face_map: std::collections::BTreeMap<[i64; 3], DVec3> =
            std::collections::BTreeMap::new();
        let mut edge_normals: HashMap<([i64; 3], [i64; 3]), (DVec3, Vec<DVec3>)> = HashMap::new();
        for &[i0, i1, i2] in &m.tris {
            let (v0, v1, v2) = (m.verts[i0], m.verts[i1], m.verts[i2]);
            let raw_n = (v1 - v0).cross(v2 - v0);
            let n_len = raw_n.length();
            if n_len <= 1e-12 {
                continue;
            }
            let fn_unit = raw_n / n_len;
            if let Some((k, u)) = quant_dir(fn_unit) {
                face_map.entry(k).or_insert(u);
            }
            let q0 = quant_pos(v0);
            let q1 = quant_pos(v1);
            let q2 = quant_pos(v2);
            for (qa, qb, ev) in [(q0, q1, v1 - v0), (q1, q2, v2 - v1), (q2, q0, v0 - v2)] {
                if qa == qb {
                    continue;
                }
                let ekey = if qa <= qb { (qa, qb) } else { (qb, qa) };
                let entry = edge_normals.entry(ekey).or_insert_with(|| (ev, Vec::with_capacity(2)));
                entry.1.push(fn_unit);
            }
        }
        let mut edge_map: std::collections::BTreeMap<[i64; 3], DVec3> =
            std::collections::BTreeMap::new();
        for (ev, ns) in edge_normals.into_values() {
            // Skip coplanar interior triangulation diagonals (dot >= 1 - 1e-5)!
            if ns.len() == 2 && ns[0].dot(ns[1]).abs() >= 1.0 - 1e-5 {
                continue;
            }
            if let Some((k, u)) = quant_dir(ev) {
                edge_map.entry(k).or_insert(u);
            }
        }
        (face_map.into_values().collect(), edge_map.into_values().collect())
    };

    let (fa, ea) = collect_axes(a);
    let (fb, eb) = collect_axes(b);
    if ea.len().saturating_mul(eb.len()) > 2048 {
        return None;
    }

    let mut axes_map: std::collections::BTreeMap<[i64; 3], DVec3> =
        std::collections::BTreeMap::new();
    for u in fa.into_iter().chain(fb.into_iter()) {
        if let Some((k, nu)) = quant_dir(u) {
            axes_map.entry(k).or_insert(nu);
        }
    }
    for &u1 in &ea {
        for &u2 in &eb {
            if let Some((k, nu)) = quant_dir(u1.cross(u2)) {
                axes_map.entry(k).or_insert(nu);
            }
        }
    }

    let proj = |m: &TriMesh, u: DVec3| -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in &m.verts {
            let p = v.dot(u);
            if p < lo { lo = p; }
            if p > hi { hi = p; }
        }
        (lo, hi)
    };

    let mut min_mtd = f64::INFINITY;
    for (_, u) in axes_map {
        let (alo, ahi) = proj(a, u);
        let (blo, bhi) = proj(b, u);
        let sep = (ahi - blo).min(bhi - alo);
        if sep <= eps {
            return Some((0.0, DVec3::ZERO));
        }
        if sep < min_mtd {
            min_mtd = sep;
        }
    }
    if !min_mtd.is_finite() {
        return None;
    }
    let ov_min = DVec3::from_array(a.aabb.min).max(DVec3::from_array(b.aabb.min));
    let ov_max = DVec3::from_array(a.aabb.max).min(DVec3::from_array(b.aabb.max));
    Some((min_mtd, (ov_min + ov_max) * 0.5))
}

#[derive(Debug, Clone, Copy)]
struct HullMtdResult {
    /// Proven lower bound on `MTD(conv(A), conv(B))`.
    lb: f64,
    /// Proven conservative upper bound on `MTD(conv(A), conv(B))` (and hence on true `MTD(A, B)`
    /// for ALL closed solids `A, B`, convex or non-convex, because `A ⊂ conv(A)` and `B ⊂ conv(B)`).
    ub: f64,
    /// True iff EPA converged tightly (`ub - lb <= tol`) or proved separation (`ub <= eps`).
    converged: bool,
    /// True iff the convex hulls are separated within `eps`.
    separated: bool,
}

fn origin_in_tetra(t: [DVec3; 4]) -> bool {
    let vol6 = (t[1] - t[0]).dot((t[2] - t[0]).cross(t[3] - t[0]));
    if vol6.abs() <= 1e-18 {
        return false;
    }
    let faces = [
        (t[0], t[1], t[2], t[3]),
        (t[0], t[3], t[1], t[2]),
        (t[0], t[2], t[3], t[1]),
        (t[1], t[3], t[2], t[0]),
    ];
    for (v0, v1, v2, opp) in faces {
        let mut n = (v1 - v0).cross(v2 - v0);
        let len = n.length();
        if len <= 1e-18 {
            return false;
        }
        n /= len;
        if n.dot(opp - v0) > 0.0 {
            n = -n;
        }
        // Outward normal `n`: origin is inside iff `n · (0 - v0) <= 1e-11`, i.e. `n · v0 >= -1e-11`.
        if n.dot(v0) < -1e-11 {
            return false;
        }
    }
    true
}

/// Collect up to `max_dirs` distinct canonicalized face normals from meshes `a` and `b`
/// (prioritizing largest face areas first so rotated extrusions/boxes test their primary planes first).
fn collect_candidate_face_normals(a: &TriMesh, b: &TriMesh, max_dirs: usize) -> Vec<DVec3> {
    let mut area_by_key: HashMap<[i64; 3], (f64, DVec3)> = HashMap::new();
    for m in [a, b] {
        for &[i0, i1, i2] in &m.tris {
            let (v0, v1, v2) = (m.verts[i0], m.verts[i1], m.verts[i2]);
            let cross = (v1 - v0).cross(v2 - v0);
            let len = cross.length();
            if len <= 1e-12 {
                continue;
            }
            let mut u = cross / len;
            if u.x < -1e-9
                || (u.x.abs() <= 1e-9 && u.y < -1e-9)
                || (u.x.abs() <= 1e-9 && u.y.abs() <= 1e-9 && u.z < 0.0)
            {
                u = -u;
            }
            let q = |v: f64| {
                let k = (v * 1e3).round() as i64;
                if k == 0 { 0 } else { k }
            };
            let key = [q(u.x), q(u.y), q(u.z)];
            let entry = area_by_key.entry(key).or_insert((0.0, u));
            entry.0 += len;
        }
    }
    let mut ranked: Vec<(f64, DVec3)> = area_by_key.into_values().collect();
    ranked.sort_by(|x, y| y.0.total_cmp(&x.0));
    ranked.into_iter().take(max_dirs).map(|(_, u)| u).collect()
}

/// Exact 3D GJK + EPA Minimum Translation Depth on vertex support functions for `conv(A) ⊖ conv(B)`.
///
/// Works for arbitrary vertex counts with zero edge-count cap:
/// - Exact `MTD(A, B)` when both `A` and `B` are closed convex solids.
/// - Strictly monotonic conservative upper bound `MTD(A, B) <= MTD(conv(A), conv(B))` for any
///   closed non-convex solid pair (defeats medial-axis surface-distance inversion completely).
fn convex_hull_epa_mtd(a: &TriMesh, b: &TriMesh, eps: f64) -> Option<HullMtdResult> {
    let dedup_verts = |m: &TriMesh| -> Vec<DVec3> {
        let mut seen: HashMap<[i64; 3], DVec3> = HashMap::with_capacity(m.verts.len());
        for &v in &m.verts {
            let k = [
                (v.x * 1e6).round() as i64,
                (v.y * 1e6).round() as i64,
                (v.z * 1e6).round() as i64,
            ];
            seen.entry(k).or_insert(v);
        }
        seen.into_values().collect()
    };
    let va = dedup_verts(a);
    let vb = dedup_verts(b);
    if va.is_empty() || vb.is_empty() {
        return None;
    }

    let support = |dir: DVec3| -> DVec3 {
        let mut best_a = va[0];
        let mut max_a = best_a.dot(dir);
        for &p in &va[1..] {
            let d = p.dot(dir);
            if d > max_a {
                max_a = d;
                best_a = p;
            }
        }
        let mut best_b = vb[0];
        let mut min_b = best_b.dot(dir);
        for &p in &vb[1..] {
            let d = p.dot(dir);
            if d < min_b {
                min_b = d;
                best_b = p;
            }
        }
        best_a - best_b
    };

    // Quick cardinal-axis + mesh face-normal directional projection bound & separation check
    // (certifies exact touch `ub == 0` even when both meshes are jointly rotated arbitrarily!).
    let mut best_ub = f64::INFINITY;
    let cardinals = [
        DVec3::X,
        DVec3::NEG_X,
        DVec3::Y,
        DVec3::NEG_Y,
        DVec3::Z,
        DVec3::NEG_Z,
    ];
    let mut cardinal_pts = [DVec3::ZERO; 6];
    for (ci, &axis) in cardinals.iter().enumerate() {
        let p = support(axis);
        cardinal_pts[ci] = p;
        let h = p.dot(axis);
        if h < best_ub {
            best_ub = h;
        }
        if h <= eps {
            return Some(HullMtdResult {
                lb: 0.0,
                ub: h.max(0.0),
                converged: true,
                separated: true,
            });
        }
    }
    for n in collect_candidate_face_normals(a, b, 24) {
        for axis in [n, -n] {
            let p = support(axis);
            let h = p.dot(axis);
            if h < best_ub {
                best_ub = h;
            }
            if h <= eps {
                return Some(HullMtdResult {
                    lb: 0.0,
                    ub: h.max(0.0),
                    converged: true,
                    separated: true,
                });
            }
        }
    }

    // Phase 1: 3D GJK to find a 4-vertex simplex containing the origin (or prove separation).
    let mut dir = (DVec3::from_array(a.aabb.min) + DVec3::from_array(a.aabb.max)) * 0.5
        - (DVec3::from_array(b.aabb.min) + DVec3::from_array(b.aabb.max)) * 0.5;
    if dir.length_squared() <= 1e-18 {
        dir = DVec3::X;
    }
    dir = dir.normalize();

    let mut simplex: Vec<DVec3> = Vec::with_capacity(4);
    let p0 = support(dir);
    if p0.dot(dir) <= eps {
        return Some(HullMtdResult {
            lb: 0.0,
            ub: p0.dot(dir).max(0.0),
            converged: true,
            separated: true,
        });
    }
    simplex.push(p0);
    dir = -p0;

    let mut tetra: Option<[DVec3; 4]> = None;
    for _ in 0..64 {
        let d_len = dir.length();
        if d_len <= 1e-14 {
            break;
        }
        let udir = dir / d_len;
        let p = support(udir);
        let h = p.dot(udir);
        if h < best_ub {
            best_ub = h;
        }
        if h <= eps {
            return Some(HullMtdResult {
                lb: 0.0,
                ub: h.max(0.0),
                converged: true,
                separated: true,
            });
        }
        // Duplicate support check (origin sits on current lower-dimensional simplex).
        if simplex.iter().any(|&s| s.distance_squared(p) <= 1e-20) {
            break;
        }
        simplex.insert(0, p);

        match simplex.len() {
            2 => {
                let (sa, sb) = (simplex[0], simplex[1]);
                let ab = sb - sa;
                let ao = -sa;
                if ab.dot(ao) > 0.0 {
                    let perp = ab.cross(ao).cross(ab);
                    if perp.length_squared() <= 1e-24 {
                        break;
                    }
                    dir = perp;
                } else {
                    simplex.truncate(1);
                    dir = ao;
                }
            }
            3 => {
                let (sa, sb, sc) = (simplex[0], simplex[1], simplex[2]);
                let ab = sb - sa;
                let ac = sc - sa;
                let ao = -sa;
                let abc = ab.cross(ac);
                if abc.length_squared() <= 1e-24 {
                    break;
                }
                if abc.cross(ac).dot(ao) > 0.0 {
                    if ac.dot(ao) > 0.0 {
                        simplex = vec![sa, sc];
                        dir = ac.cross(ao).cross(ac);
                    } else if ab.dot(ao) > 0.0 {
                        simplex = vec![sa, sb];
                        dir = ab.cross(ao).cross(ab);
                    } else {
                        simplex = vec![sa];
                        dir = ao;
                    }
                } else if ab.cross(abc).dot(ao) > 0.0 {
                    if ab.dot(ao) > 0.0 {
                        simplex = vec![sa, sb];
                        dir = ab.cross(ao).cross(ab);
                    } else {
                        simplex = vec![sa];
                        dir = ao;
                    }
                } else if abc.dot(ao) > 0.0 {
                    dir = abc;
                } else {
                    simplex = vec![sa, sc, sb];
                    dir = -abc;
                }
            }
            4 => {
                let (sa, sb, sc, sd) = (simplex[0], simplex[1], simplex[2], simplex[3]);
                let ab = sb - sa;
                let ac = sc - sa;
                let ad = sd - sa;
                let ao = -sa;
                let mut abc = ab.cross(ac);
                if abc.dot(ad) > 0.0 {
                    abc = -abc;
                }
                let mut acd = ac.cross(ad);
                if acd.dot(ab) > 0.0 {
                    acd = -acd;
                }
                let mut adb = ad.cross(ab);
                if adb.dot(ac) > 0.0 {
                    adb = -adb;
                }
                if abc.dot(ao) > 1e-12 {
                    simplex = vec![sa, sb, sc];
                    dir = abc;
                } else if acd.dot(ao) > 1e-12 {
                    simplex = vec![sa, sc, sd];
                    dir = acd;
                } else if adb.dot(ao) > 1e-12 {
                    simplex = vec![sa, sd, sb];
                    dir = adb;
                } else {
                    let cand = [sa, sb, sc, sd];
                    if origin_in_tetra(cand) {
                        tetra = Some(cand);
                    }
                    break;
                }
            }
            _ => break,
        }
    }

    // Degenerate-simplex recovery (origin on edge/face/vertex of simplex):
    // Combine GJK simplex points + cardinal/orthogonal support points and select any non-degenerate
    // Carathéodory tetrahedron containing the origin.
    if tetra.is_none() {
        let mut pool: Vec<DVec3> = Vec::with_capacity(14);
        let mut push_unique = |pt: DVec3| {
            if !pool.iter().any(|&q| q.distance_squared(pt) <= 1e-18) {
                pool.push(pt);
            }
        };
        for &pt in &simplex {
            push_unique(pt);
        }
        for &pt in &cardinal_pts {
            push_unique(pt);
        }
        // Also probe orthogonal directions to current 2/3-point simplex if present.
        if simplex.len() == 2 {
            let e = (simplex[1] - simplex[0]).normalize_or_zero();
            if e.length_squared() > 0.5 {
                let ref_ax = if e.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
                let u = e.cross(ref_ax).normalize();
                let v = e.cross(u).normalize();
                for ax in [u, -u, v, -v] {
                    let p = support(ax);
                    let h = p.dot(ax);
                    if h < best_ub { best_ub = h; }
                    if h <= eps {
                        return Some(HullMtdResult { lb: 0.0, ub: h.max(0.0), converged: true, separated: true });
                    }
                    push_unique(p);
                }
            }
        } else if simplex.len() == 3 {
            let n = (simplex[1] - simplex[0]).cross(simplex[2] - simplex[0]).normalize_or_zero();
            if n.length_squared() > 0.5 {
                for ax in [n, -n] {
                    let p = support(ax);
                    let h = p.dot(ax);
                    if h < best_ub { best_ub = h; }
                    if h <= eps {
                        return Some(HullMtdResult { lb: 0.0, ub: h.max(0.0), converged: true, separated: true });
                    }
                    push_unique(p);
                }
            }
        }
        let n_pool = pool.len();
        'find_tet: for i in 0..n_pool {
            for j in (i + 1)..n_pool {
                for k in (j + 1)..n_pool {
                    for l in (k + 1)..n_pool {
                        let cand = [pool[i], pool[j], pool[k], pool[l]];
                        if origin_in_tetra(cand) {
                            tetra = Some(cand);
                            break 'find_tet;
                        }
                    }
                }
            }
        }
    }

    let Some(t) = tetra else {
        return Some(HullMtdResult {
            lb: 0.0,
            ub: best_ub.max(0.0),
            converged: false,
            separated: false,
        });
    };

    // Phase 2: 3D EPA with outward orientation anchored to the strictly interior centroid of `t`.
    let interior_pt = (t[0] + t[1] + t[2] + t[3]) * 0.25;
    let mut verts: Vec<DVec3> = vec![t[0], t[1], t[2], t[3]];

    #[derive(Clone)]
    struct EpaFace {
        idx: [usize; 3],
        normal: DVec3,
        dist: f64,
        alive: bool,
    }

    let make_face = |verts: &[DVec3], mut idx: [usize; 3]| -> Option<EpaFace> {
        let (v0, v1, v2) = (verts[idx[0]], verts[idx[1]], verts[idx[2]]);
        let mut n = (v1 - v0).cross(v2 - v0);
        let len = n.length();
        if len <= 1e-16 {
            return None;
        }
        n /= len;
        if n.dot(v0 - interior_pt) < 0.0 {
            idx.swap(1, 2);
            n = -n;
        }
        if n.dot(v0 - interior_pt) <= 1e-14 {
            return None;
        }
        let dist = n.dot(v0);
        Some(EpaFace {
            idx,
            normal: n,
            dist,
            alive: true,
        })
    };

    let mut faces: Vec<EpaFace> = Vec::with_capacity(64);
    for tri in [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]] {
        faces.push(make_face(&verts, tri)?);
    }

    let tol = (eps * 0.25).max(1e-6);
    let loose_tol = (eps * 0.5).max(5e-5);
    const MAX_EPA_ITERS: usize = 160;

    let mut last_lb = 0.0_f64;
    for _ in 0..MAX_EPA_ITERS {
        let mut best_fi: Option<usize> = None;
        let mut best_d = f64::INFINITY;
        for (fi, f) in faces.iter().enumerate() {
            if f.alive && f.dist < best_d {
                best_d = f.dist;
                best_fi = Some(fi);
            }
        }
        let Some(fi) = best_fi else {
            break;
        };
        let f_norm = faces[fi].normal;
        let f_dist = faces[fi].dist.max(0.0);
        last_lb = f_dist;

        let p = support(f_norm);
        let h = p.dot(f_norm);
        if h < best_ub {
            best_ub = h;
        }
        if best_ub <= eps {
            return Some(HullMtdResult {
                lb: 0.0,
                ub: best_ub.max(0.0),
                converged: true,
                separated: true,
            });
        }
        if h - f_dist <= tol || best_ub - f_dist <= tol {
            let ub = best_ub.min(h).max(f_dist);
            return Some(HullMtdResult {
                lb: f_dist,
                ub,
                converged: true,
                separated: false,
            });
        }
        if verts.iter().any(|&v| v.distance_squared(p) <= 1e-20) {
            let ub = best_ub.min(h).max(f_dist);
            return Some(HullMtdResult {
                lb: f_dist,
                ub,
                converged: (ub - f_dist) <= loose_tol,
                separated: false,
            });
        }

        // Flood-fill visible faces starting from `fi` across shared edges so the removed patch is
        // guaranteed to be a single connected topological disk.
        let mut edge_to_face: HashMap<(usize, usize), usize> = HashMap::with_capacity(faces.len() * 3);
        for (idx_f, f) in faces.iter().enumerate() {
            if !f.alive {
                continue;
            }
            let [a, b, c] = f.idx;
            edge_to_face.insert((a, b), idx_f);
            edge_to_face.insert((b, c), idx_f);
            edge_to_face.insert((c, a), idx_f);
        }

        let mut visible: Vec<bool> = vec![false; faces.len()];
        let mut queue: Vec<usize> = vec![fi];
        visible[fi] = true;
        while let Some(cur) = queue.pop() {
            let [a, b, c] = faces[cur].idx;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if let Some(&nbr) = edge_to_face.get(&(v, u)) {
                    if !visible[nbr] && faces[nbr].alive {
                        let fv0 = verts[faces[nbr].idx[0]];
                        if faces[nbr].normal.dot(p - fv0) > 1e-11 {
                            visible[nbr] = true;
                            queue.push(nbr);
                        }
                    }
                }
            }
        }

        // Collect oriented horizon boundary edges `(u, v)` whose reverse neighbor is NOT visible.
        let mut horizon: Vec<(usize, usize)> = Vec::new();
        for (idx_f, f) in faces.iter().enumerate() {
            if !visible[idx_f] {
                continue;
            }
            let [a, b, c] = f.idx;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let nbr_visible = edge_to_face
                    .get(&(v, u))
                    .map(|&nbr| visible[nbr])
                    .unwrap_or(false);
                if !nbr_visible {
                    horizon.push((u, v));
                }
            }
        }

        if horizon.len() < 3 {
            break;
        }
        // Validate horizon forms a closed manifold loop (every vertex has in-degree 1, out-degree 1).
        let mut out_deg: HashMap<usize, usize> = HashMap::new();
        let mut in_deg: HashMap<usize, usize> = HashMap::new();
        for &(u, v) in &horizon {
            *out_deg.entry(u).or_insert(0) += 1;
            *in_deg.entry(v).or_insert(0) += 1;
        }
        let horizon_ok = out_deg.len() == in_deg.len()
            && out_deg.values().all(|&d| d == 1)
            && in_deg.values().all(|&d| d == 1);
        if !horizon_ok {
            break;
        }

        let new_vi = verts.len();
        verts.push(p);
        let mut new_faces: Vec<EpaFace> = Vec::with_capacity(horizon.len());
        let mut build_ok = true;
        for &(u, v) in &horizon {
            match make_face(&verts, [u, v, new_vi]) {
                Some(nf) => new_faces.push(nf),
                None => {
                    build_ok = false;
                    break;
                }
            }
        }
        if !build_ok {
            verts.pop();
            break;
        }

        for (idx_f, f) in faces.iter_mut().enumerate() {
            if visible[idx_f] {
                f.alive = false;
            }
        }
        faces.extend(new_faces);
    }

    let ub = best_ub.max(last_lb);
    Some(HullMtdResult {
        lb: last_lb,
        ub,
        converged: (ub - last_lb) <= loose_tol,
        separated: false,
    })
}

/// Exact 13-axis SAT triangle-vs-AABB overlap test (slightly expanded by `1e-12` so `false`
/// is a conservative proof that the triangle does not intersect the closed box `[lo, hi]`).
fn tri_intersects_aabb(v0: DVec3, v1: DVec3, v2: DVec3, lo: DVec3, hi: DVec3) -> bool {
    let tmin = v0.min(v1).min(v2);
    let tmax = v0.max(v1).max(v2);
    if tmax.x < lo.x - 1e-12
        || tmin.x > hi.x + 1e-12
        || tmax.y < lo.y - 1e-12
        || tmin.y > hi.y + 1e-12
        || tmax.z < lo.z - 1e-12
        || tmin.z > hi.z + 1e-12
    {
        return false;
    }
    let c = (lo + hi) * 0.5;
    let e = (hi - lo) * 0.5 + DVec3::splat(1e-12);
    let a = v0 - c;
    let b = v1 - c;
    let d = v2 - c;
    let f0 = b - a;
    let f1 = d - b;
    let f2 = a - d;

    // Triangle plane vs box
    let n = f0.cross(f1);
    let r = n.x.abs() * e.x + n.y.abs() * e.y + n.z.abs() * e.z;
    if n.dot(a).abs() > r + 1e-12 {
        return false;
    }

    // 9 edge x cardinal-axis cross-product separating axes
    for f in [f0, f1, f2] {
        let axes = [
            DVec3::new(0.0, -f.z, f.y),
            DVec3::new(f.z, 0.0, -f.x),
            DVec3::new(-f.y, f.x, 0.0),
        ];
        for ax in axes {
            let p0 = a.dot(ax);
            let p1 = b.dot(ax);
            let p2 = d.dot(ax);
            let rad = ax.x.abs() * e.x + ax.y.abs() * e.y + ax.z.abs() * e.z;
            let lp = p0.min(p1).min(p2);
            let hp = p0.max(p1).max(p2);
            if lp > rad + 1e-12 || hp < -rad - 1e-12 {
                return false;
            }
        }
    }
    true
}

/// Returns `true` if any triangle of `mesh` intersects `[lo, hi]`. Returning `false` certifies
/// that `[lo, hi]` is completely disjoint from `∂mesh`.
fn mesh_intersects_aabb(mesh: &TriMesh, lo: DVec3, hi: DVec3) -> bool {
    if mesh.bvh.nodes.is_empty() {
        return false;
    }
    let pad = DVec3::splat(1e-6);
    let qbox = Aabb32::from_aabb(&Aabb {
        min: (lo - pad).to_array(),
        max: (hi + pad).to_array(),
    });
    let mut stack = Vec::with_capacity(64);
    stack.push(0usize);
    while let Some(ni) = stack.pop() {
        let node = &mesh.bvh.nodes[ni];
        if !node.aabb.overlaps(&qbox) {
            continue;
        }
        if node.is_leaf() {
            for &ti in &mesh.bvh.tri_indices[node.tri_range()] {
                let tri = mesh.tris[ti];
                if tri_intersects_aabb(
                    mesh.verts[tri[0]],
                    mesh.verts[tri[1]],
                    mesh.verts[tri[2]],
                    lo,
                    hi,
                ) {
                    return true;
                }
            }
        } else {
            stack.push(node.right_child());
            stack.push(BvhNode::left_child(ni));
        }
    }
    false
}

/// Grow a maximal axis-aligned box `[lo, hi] ⊂ mesh°` around `seed_pt`, mathematically certified
/// by `point_inside_oriented_mesh(mesh, seed_pt)` + `!mesh_intersects_aabb(mesh, lo, hi)`.
fn grow_certified_inner_box(
    mesh: &TriMesh,
    seed_pt: DVec3,
    axis_order: [usize; 3],
) -> Option<(DVec3, DVec3)> {
    if !point_inside_oriented_mesh(mesh, seed_pt) {
        return None;
    }
    let eps = 1e-6;
    let mut lo = seed_pt - DVec3::splat(eps);
    let mut hi = seed_pt + DVec3::splat(eps);
    if mesh_intersects_aabb(mesh, lo, hi) {
        return None;
    }
    let amin = DVec3::from_array(mesh.aabb.min);
    let amax = DVec3::from_array(mesh.aabb.max);
    for _pass in 0..2 {
        for &ax in &axis_order {
            for side in 0..2 {
                let mut cur_lo = lo;
                let mut cur_hi = hi;
                let mut good = if side == 0 { lo[ax] } else { hi[ax] };
                let mut bad = if side == 0 { amin[ax] } else { amax[ax] };
                for _ in 0..14 {
                    let mid = 0.5 * (good + bad);
                    if side == 0 {
                        cur_lo[ax] = mid;
                    } else {
                        cur_hi[ax] = mid;
                    }
                    if !mesh_intersects_aabb(mesh, cur_lo, cur_hi) {
                        good = mid;
                    } else {
                        bad = mid;
                    }
                }
                if side == 0 {
                    lo[ax] = good;
                } else {
                    hi[ax] = good;
                }
            }
        }
    }
    let shrink = DVec3::splat(1e-7);
    lo += shrink;
    hi -= shrink;
    if lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z {
        return None;
    }
    if mesh_intersects_aabb(mesh, lo, hi) {
        return None;
    }
    Some((lo, hi))
}

/// Extract one representative vertex per connected component of `mesh` (for exact Jordan-Brouwer
/// nested containment checking when zero triangles cross).
fn component_representative_verts(mesh: &TriMesh) -> Vec<DVec3> {
    if mesh.verts.is_empty() {
        return Vec::new();
    }
    let mut uf = UnionFind::new(mesh.verts.len());
    for &[i0, i1, i2] in &mesh.tris {
        uf.union(i0, i1);
        uf.union(i1, i2);
    }
    let mut seen: HashSet<usize> = HashSet::new();
    let mut reps = Vec::new();
    for &[i0, _, _] in &mesh.tris {
        let r = uf.find(i0);
        if seen.insert(r) {
            reps.push(mesh.verts[i0]);
        }
    }
    if reps.is_empty() {
        reps.push(mesh.verts[0]);
    }
    reps
}

/// Exact zero-copy intersection test for `(A + shift_a)` vs `B`.
/// Returning `false` certifies strictly disjoint solids -> `true_MTD(A, B) <= shift_a.length()`.
fn meshes_intersect_shifted(
    a: &TriMesh,
    b: &TriMesh,
    shift_a: DVec3,
    rep_a: &[DVec3],
    rep_b: &[DVec3],
) -> bool {
    let a_min = DVec3::from_array(a.aabb.min) + shift_a;
    let a_max = DVec3::from_array(a.aabb.max) + shift_a;
    let b_min = DVec3::from_array(b.aabb.min);
    let b_max = DVec3::from_array(b.aabb.max);
    if a_max.x < b_min.x - 1e-9
        || a_min.x > b_max.x + 1e-9
        || a_max.y < b_min.y - 1e-9
        || a_min.y > b_max.y + 1e-9
        || a_max.z < b_min.z - 1e-9
        || a_min.z > b_max.z + 1e-9
    {
        return false;
    }

    let s32 = [shift_a.x as f32, shift_a.y as f32, shift_a.z as f32];
    let pad32 = 1e-5_f32;
    let mut stack = Vec::with_capacity(64);
    stack.push((0usize, 0usize));
    while let Some((na, nb)) = stack.pop() {
        let node_a = &a.bvh.nodes[na];
        let node_b = &b.bvh.nodes[nb];
        if node_a.aabb.max[0] + s32[0] + pad32 < node_b.aabb.min[0]
            || node_a.aabb.min[0] + s32[0] - pad32 > node_b.aabb.max[0]
            || node_a.aabb.max[1] + s32[1] + pad32 < node_b.aabb.min[1]
            || node_a.aabb.min[1] + s32[1] - pad32 > node_b.aabb.max[1]
            || node_a.aabb.max[2] + s32[2] + pad32 < node_b.aabb.min[2]
            || node_a.aabb.min[2] + s32[2] - pad32 > node_b.aabb.max[2]
        {
            continue;
        }
        if node_a.is_leaf() && node_b.is_leaf() {
            for &ta in &a.bvh.tri_indices[node_a.tri_range()] {
                let ia = a.tris[ta];
                let a0 = a.verts[ia[0]] + shift_a;
                let a1 = a.verts[ia[1]] + shift_a;
                let a2 = a.verts[ia[2]] + shift_a;
                for &tb in &b.bvh.tri_indices[node_b.tri_range()] {
                    let ib = b.tris[tb];
                    let (b0, b1, b2) = (b.verts[ib[0]], b.verts[ib[1]], b.verts[ib[2]]);
                    // Conservative strict-disjointness test: reject BOTH strict crossings AND
                    // any touching / coplanar overlapping triangle pair (`tri_tri_dist_sq <= 1e-14`),
                    // so returning `false` genuinely certifies `∂(A + shift_a) ∩ ∂B = ∅`!
                    if triangles_intersect_strict(a0, a1, a2, b0, b1, b2, 0.0).is_some()
                        || tri_tri_dist_sq([a0, a1, a2], [b0, b1, b2]) <= 1e-14
                    {
                        return true;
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

    // Zero boundary crossings: check nested component containment (exact by Jordan-Brouwer).
    for &va in rep_a {
        if point_inside_oriented_mesh(b, va + shift_a) {
            return true;
        }
    }
    for &vb in rep_b {
        if point_inside_oriented_mesh(a, vb - shift_a) {
            return true;
        }
    }
    // Guard against exact coplanar coincidence where boundary crossings are zero and vertices lie on ∂:
    let ov_min = a_min.max(b_min);
    let ov_max = a_max.min(b_max);
    if ov_min.x < ov_max.x && ov_min.y < ov_max.y && ov_min.z < ov_max.z {
        let mid = (ov_min + ov_max) * 0.5;
        if point_inside_oriented_mesh(a, mid - shift_a) && point_inside_oriented_mesh(b, mid) {
            return true;
        }
    }
    false
}

/// Find an interior witness point `w ∈ (A + shift_a)° ∩ B°` when `(A + shift_a)` and `B` intersect.
fn find_interior_witness_shifted(a: &TriMesh, b: &TriMesh, shift_a: DVec3) -> Option<DVec3> {
    let a_min = DVec3::from_array(a.aabb.min) + shift_a;
    let a_max = DVec3::from_array(a.aabb.max) + shift_a;
    let ov_min = a_min.max(DVec3::from_array(b.aabb.min));
    let ov_max = a_max.min(DVec3::from_array(b.aabb.max));
    if ov_min.x >= ov_max.x || ov_min.y >= ov_max.y || ov_min.z >= ov_max.z {
        return None;
    }
    let mid = (ov_min + ov_max) * 0.5;
    if point_inside_oriented_mesh(a, mid - shift_a) && point_inside_oriented_mesh(b, mid) {
        return Some(mid);
    }
    // 5x5x3 interior probe inside the shifted overlap AABB, returning the deepest interior witness.
    let mut best: Option<(f64, DVec3)> = None;
    let steps_xy = [0.125, 0.3125, 0.5, 0.6875, 0.875];
    let steps_z = [0.2, 0.5, 0.8];
    let ext = ov_max - ov_min;
    for &fz in &steps_z {
        for &fx in &steps_xy {
            for &fy in &steps_xy {
                let p = ov_min + DVec3::new(ext.x * fx, ext.y * fy, ext.z * fz);
                if point_inside_oriented_mesh(a, p - shift_a) && point_inside_oriented_mesh(b, p) {
                    let score =
                        point_to_mesh_distance(a, p - shift_a) + point_to_mesh_distance(b, p);
                    if best.map(|(s, _)| score > s).unwrap_or(true) {
                        best = Some((score, p));
                    }
                }
            }
        }
    }
    if let Some((_, p)) = best {
        return Some(p);
    }
    // Fallback for narrow boundary slivers: probe slightly inward from first crossing triangle pair.
    let s32 = [shift_a.x as f32, shift_a.y as f32, shift_a.z as f32];
    let pad32 = 1e-5_f32;
    let mut stack = Vec::with_capacity(64);
    stack.push((0usize, 0usize));
    while let Some((na, nb)) = stack.pop() {
        let node_a = &a.bvh.nodes[na];
        let node_b = &b.bvh.nodes[nb];
        if node_a.aabb.max[0] + s32[0] + pad32 < node_b.aabb.min[0]
            || node_a.aabb.min[0] + s32[0] - pad32 > node_b.aabb.max[0]
            || node_a.aabb.max[1] + s32[1] + pad32 < node_b.aabb.min[1]
            || node_a.aabb.min[1] + s32[1] - pad32 > node_b.aabb.max[1]
            || node_a.aabb.max[2] + s32[2] + pad32 < node_b.aabb.min[2]
            || node_a.aabb.min[2] + s32[2] - pad32 > node_b.aabb.max[2]
        {
            continue;
        }
        if node_a.is_leaf() && node_b.is_leaf() {
            for &ta in &a.bvh.tri_indices[node_a.tri_range()] {
                let ia = a.tris[ta];
                let a0 = a.verts[ia[0]] + shift_a;
                let a1 = a.verts[ia[1]] + shift_a;
                let a2 = a.verts[ia[2]] + shift_a;
                let na_u = (a1 - a0).cross(a2 - a0).normalize_or_zero();
                for &tb in &b.bvh.tri_indices[node_b.tri_range()] {
                    let ib = b.tris[tb];
                    let (b0, b1, b2) = (b.verts[ib[0]], b.verts[ib[1]], b.verts[ib[2]]);
                    if let Some(hit) = triangles_intersect_strict(a0, a1, a2, b0, b1, b2, 1e-9) {
                        let nb_u = (b1 - b0).cross(b2 - b0).normalize_or_zero();
                        for step in [1e-4, 5e-4, 2e-3] {
                            for dir in [-na_u - nb_u, -na_u + nb_u, na_u - nb_u, na_u + nb_u] {
                                let d = dir.normalize_or_zero();
                                if d.length_squared() < 0.5 {
                                    continue;
                                }
                                let p = hit + d * step;
                                if point_inside_oriented_mesh(a, p - shift_a)
                                    && point_inside_oriented_mesh(b, p)
                                {
                                    return Some(p);
                                }
                            }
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
            stack.push((ra, rb));
            stack.push((ra, lb));
            stack.push((la, rb));
            stack.push((la, lb));
        }
    }
    None
}

/// Exact CSG subtraction `C \ F` returning up to 6 disjoint axis-aligned remainder boxes.
fn box_subtract(c_lo: DVec3, c_hi: DVec3, f_lo: DVec3, f_hi: DVec3) -> Vec<(DVec3, DVec3)> {
    let o_lo = c_lo.max(f_lo);
    let o_hi = c_hi.min(f_hi);
    if o_lo.x >= o_hi.x || o_lo.y >= o_hi.y || o_lo.z >= o_hi.z {
        return vec![(c_lo, c_hi)];
    }
    let mut rem = Vec::with_capacity(6);
    let mut cur_lo = c_lo;
    let mut cur_hi = c_hi;
    for ax in 0..3 {
        if o_lo[ax] > cur_lo[ax] + 1e-12 {
            let mut nhi = cur_hi;
            nhi[ax] = o_lo[ax];
            rem.push((cur_lo, nhi));
            cur_lo[ax] = o_lo[ax];
        }
        if o_hi[ax] < cur_hi[ax] - 1e-12 {
            let mut nlo = cur_lo;
            nlo[ax] = o_hi[ax];
            rem.push((nlo, cur_hi));
            cur_hi[ax] = o_hi[ax];
        }
    }
    rem
}

#[derive(Debug, Clone, Copy)]
struct CertifiedMtd {
    /// Mathematically certified lower bound: `lb <= true_MTD(A, B)` unconditionally.
    lb: f64,
    /// Mathematically certified upper bound: `true_MTD(A, B) <= ub <= hull_ub` unconditionally.
    ub: f64,
    /// True iff `ub - lb <= tol`.
    converged: bool,
}

/// Formally certified Minimum Translation Depth sandwich `[lb, ub]` for arbitrary closed
/// non-convex solids `(A, B)`:
/// - `ub` is tightened from `hull_ub` via verified disjoint shifted-mesh witnesses `!(A+t ∩ B)`.
/// - `lb` is certified via exact CSG subtraction of forbidden translation boxes `Q_B ⊖ Q_A`
///   (where `Q_A ⊂ A°`, `Q_B ⊂ B°` are verified by 13-axis SAT) and certified sum-of-inradii
///   witness balls `B(t_c, r_A + r_B)` over `[-ub, ub]^3`.
/// - Even if the node budget runs out, `lb <= true_MTD(A, B) <= ub` holds unconditionally,
///   so inconclusive deltas stay wide and automatically withhold approval (zero false approvals).
fn certified_nonconvex_mtd(
    a: &TriMesh,
    b: &TriMesh,
    hull_ub: f64,
    surf_lb: f64,
    eps: f64,
) -> CertifiedMtd {
    let tol = (eps * 0.5).max(5e-5);
    let rep_a = component_representative_verts(a);
    let rep_b = component_representative_verts(b);

    // Step 1: 1D + multi-axis contact-normal tightening of certified upper bound `ub`, paired with
    // verified orthonormal coordinate relaxation so both symmetric AND asymmetric 2-wall / 3-wall
    // corner contacts (in any rotated orientation) tighten to true MTD immediately.
    let mut ub = hull_ub;
    let ca = (DVec3::from_array(a.aabb.min) + DVec3::from_array(a.aabb.max)) * 0.5;
    let cb = (DVec3::from_array(b.aabb.min) + DVec3::from_array(b.aabb.max)) * 0.5;
    let face_normals = collect_candidate_face_normals(a, b, 12);

    // Build orthonormal relaxation basis aligned with dominant mesh face normals (Gram-Schmidt).
    let mut basis_vec: Vec<DVec3> = Vec::with_capacity(3);
    for &cand in face_normals
        .iter()
        .chain([DVec3::X, DVec3::Y, DVec3::Z].iter())
    {
        if basis_vec.len() == 3 {
            break;
        }
        let mut v = cand;
        for &u in &basis_vec {
            v -= u * v.dot(u);
        }
        let len = v.length();
        if len > 0.1 {
            basis_vec.push(v / len);
        }
    }
    let basis = [
        basis_vec.first().copied().unwrap_or(DVec3::X),
        basis_vec.get(1).copied().unwrap_or(DVec3::Y),
        basis_vec.get(2).copied().unwrap_or(DVec3::Z),
    ];

    let relax_separating_witness = |mut t_sep: DVec3| -> DVec3 {
        for _pass in 0..2 {
            for &u in &basis {
                let c = t_sep.dot(u);
                if c.abs() <= 1e-7 {
                    continue;
                }
                let t_perp = t_sep - u * c;
                if !meshes_intersect_shifted(a, b, t_perp, &rep_a, &rep_b) {
                    t_sep = t_perp;
                    continue;
                }
                let mut lo = 0.0_f64;
                let mut hi = 1.0_f64;
                for _ in 0..14 {
                    let mid = 0.5 * (lo + hi);
                    let cand = t_perp + u * (c * mid);
                    if !meshes_intersect_shifted(a, b, cand, &rep_a, &rep_b) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                    if (hi - lo) * c.abs() <= 1e-7 {
                        break;
                    }
                }
                t_sep = t_perp + u * (c * hi);
            }
        }
        t_sep
    };

    let mut dirs = vec![
        DVec3::X,
        DVec3::NEG_X,
        DVec3::Y,
        DVec3::NEG_Y,
        DVec3::Z,
        DVec3::NEG_Z,
    ];
    let diff = (ca - cb).normalize_or_zero();
    if diff.length_squared() > 0.5 {
        dirs.push(diff);
        dirs.push(-diff);
    }
    let push_dir_pair = |dirs: &mut Vec<DVec3>, d: DVec3, cos_tol: f64| {
        let len = d.length();
        if len <= 1e-9 {
            return;
        }
        let u = d / len;
        if !dirs.iter().any(|&ex| ex.dot(u).abs() > cos_tol) {
            dirs.push(u);
            dirs.push(-u);
        }
    };
    for &n in &face_normals {
        push_dir_pair(&mut dirs, n, 0.9995);
    }
    // Probe simultaneous 2-wall and 3-wall contact-normal combinations whenever `surf_lb` is
    // within `2 * eps` (covering all flush touches, sub-tolerance corners, and near-threshold
    // multi-wall contacts without multiplying probe work on deep >2*eps overlaps).
    let near_policy = surf_lb <= (eps * 2.0).max(5e-4);
    if near_policy {
        let top_pair = face_normals.len().min(6);
        for i in 0..top_pair {
            for j in (i + 1)..top_pair {
                let (ni, nj) = (face_normals[i], face_normals[j]);
                if ni.dot(nj).abs() >= 0.98 {
                    continue;
                }
                push_dir_pair(&mut dirs, ni + nj, 0.995);
                push_dir_pair(&mut dirs, ni - nj, 0.995);
            }
        }
        let top_triple = face_normals.len().min(4);
        for i in 0..top_triple {
            for j in (i + 1)..top_triple {
                for k in (j + 1)..top_triple {
                    let (ni, nj, nk) = (face_normals[i], face_normals[j], face_normals[k]);
                    if ni.cross(nj).dot(nk).abs() <= 0.1 {
                        continue;
                    }
                    for sj in [-1.0_f64, 1.0] {
                        for sk in [-1.0_f64, 1.0] {
                            push_dir_pair(&mut dirs, ni + nj * sj + nk * sk, 0.995);
                        }
                    }
                }
            }
        }
    }

    let min_probe_s = (surf_lb - 1e-6).max(1e-9);
    for dir in dirs {
        // Probe an ascending schedule strictly above `surf_lb` (no shift `< surf_lb` can ever
        // separate!) up to `ub`, starting from micro-shifts (`2e-6..eps*2`) when near policy.
        let mut probes = if near_policy {
            vec![
                2e-6,
                1e-5,
                5e-5,
                eps * 0.25,
                eps * 0.5,
                eps,
                eps * 1.5,
                eps * 2.0,
                ub * 0.05,
                ub * 0.125,
                ub * 0.25,
                ub * 0.5,
                ub * 0.75,
                ub * 0.999,
            ]
        } else {
            vec![ub * 0.25, ub * 0.5, ub * 0.75, ub * 0.999]
        };
        probes.sort_by(|x, y| x.total_cmp(y));
        let mut clear_s: Option<f64> = None;
        let mut last_s = 0.0_f64;
        for s in probes {
            if s <= min_probe_s || s >= ub || (s - last_s).abs() <= 1e-9 {
                continue;
            }
            last_s = s;
            if !meshes_intersect_shifted(a, b, dir * s, &rep_a, &rep_b) {
                clear_s = Some(s);
                break;
            }
        }
        if let Some(mut hi_s) = clear_s {
            let mut lo_s = (surf_lb - 1e-6).max(0.0);
            for _ in 0..16 {
                let mid_s = 0.5 * (lo_s + hi_s);
                if !meshes_intersect_shifted(a, b, dir * mid_s, &rep_a, &rep_b) {
                    hi_s = mid_s;
                } else {
                    lo_s = mid_s;
                }
                if hi_s - lo_s <= 1e-7 {
                    break;
                }
            }
            let d_sep = if near_policy {
                let t_relaxed = relax_separating_witness(dir * hi_s);
                t_relaxed.length().min(hi_s)
            } else {
                hi_s
            };
            // Never accept a candidate upper bound below the already-certified interior `surf_lb`!
            if d_sep < ub && d_sep + 1e-5 >= surf_lb {
                ub = d_sep;
                if ub <= eps && surf_lb <= eps {
                    return CertifiedMtd {
                        lb: surf_lb,
                        ub: ub.max(surf_lb),
                        converged: true,
                    };
                }
            }
        }
    }

    if ub <= eps && surf_lb <= eps {
        return CertifiedMtd {
            lb: surf_lb,
            ub: ub.max(surf_lb),
            converged: true,
        };
    }

    // Step 2: Seed initial certified inner boxes in both meshes inside the `±ub` overlap neighborhood.
    let amin = DVec3::from_array(a.aabb.min);
    let amax = DVec3::from_array(a.aabb.max);
    let bmin = DVec3::from_array(b.aabb.min);
    let bmax = DVec3::from_array(b.aabb.max);

    let sample_boxes = |m: &TriMesh, rmin: DVec3, rmax: DVec3| -> Vec<(DVec3, DVec3)> {
        let mut boxes: Vec<(DVec3, DVec3)> = Vec::new();
        if rmin.x >= rmax.x || rmin.y >= rmax.y || rmin.z >= rmax.z {
            return boxes;
        }
        let mid = (rmin + rmax) * 0.5;
        let mut seeds = vec![mid];
        let ext = rmax - rmin;
        // Sample center Z-plane FIRST, then outer Z cheeks, with center XY included (5x5x3),
        // so pins/cores at 0.5 AND fork cheeks at 0.15/0.85 are ALL represented before any cap!
        for fz in [0.5, 0.15, 0.85] {
            for fx in [0.5, 0.2, 0.8, 0.35, 0.65] {
                for fy in [0.5, 0.2, 0.8, 0.35, 0.65] {
                    seeds.push(rmin + DVec3::new(ext.x * fx, ext.y * fy, ext.z * fz));
                }
            }
        }
        for pt in seeds {
            if boxes.len() >= 48 {
                break;
            }
            if boxes
                .iter()
                .any(|&(lo, hi)| pt.x >= lo.x && pt.x <= hi.x && pt.y >= lo.y && pt.y <= hi.y && pt.z >= lo.z && pt.z <= hi.z)
            {
                continue;
            }
            if let Some(bx1) = grow_certified_inner_box(m, pt, [2, 0, 1]) {
                boxes.push(bx1);
                if boxes.len() < 48 {
                    if let Some(bx2) = grow_certified_inner_box(m, pt, [0, 1, 2]) {
                        // Only keep second orientation if it meaningfully differs from bx1.
                        if (bx2.0 - bx1.0).length() + (bx2.1 - bx1.1).length() > 1e-4 {
                            boxes.push(bx2);
                        }
                    }
                }
            }
        }
        boxes
    };

    let pad_u = DVec3::splat(ub);
    let mut ba = sample_boxes(a, amin.max(bmin - pad_u), amax.min(bmax + pad_u));
    let mut bb = sample_boxes(b, bmin.max(amin - pad_u), bmax.min(amax + pad_u));

    let mut f_boxes: Vec<(DVec3, DVec3)> = Vec::new();
    for &(alo, ahi) in &ba {
        for &(blo, bhi) in &bb {
            let flo = blo - ahi;
            let fhi = bhi - alo;
            if fhi.x >= -ub && flo.x <= ub && fhi.y >= -ub && flo.y <= ub && fhi.z >= -ub && flo.z <= ub {
                f_boxes.push((flo, fhi));
            }
        }
    }
    let mut f_balls: Vec<(DVec3, f64)> = Vec::new();
    // Seed origin witness ball immediately (prunes central sphere in 1 check).
    if let Some(w0) = find_interior_witness_shifted(a, b, DVec3::ZERO) {
        let r0 = point_to_mesh_distance(a, w0) + point_to_mesh_distance(b, w0);
        if r0 > 1e-9 {
            f_balls.push((DVec3::ZERO, r0));
        }
    }

    // Step 3: Min-heap exact box-CSG + adaptive witness solver over `[-ub, ub]^3`.
    #[derive(Clone, Copy)]
    struct Cell {
        dmin: f64,
        uid: u64,
        lo: DVec3,
        hi: DVec3,
    }
    impl PartialEq for Cell {
        fn eq(&self, other: &Self) -> bool {
            self.dmin.to_bits() == other.dmin.to_bits() && self.uid == other.uid
        }
    }
    impl Eq for Cell {}
    impl PartialOrd for Cell {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    // Reverse order so BinaryHeap pops SMALLEST `dmin` first!
    impl Ord for Cell {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            other
                .dmin
                .total_cmp(&self.dmin)
                .then_with(|| other.uid.cmp(&self.uid))
        }
    }

    let box_dmin = |lo: DVec3, hi: DVec3| -> f64 {
        let clamped = DVec3::ZERO.clamp(lo, hi);
        clamped.length()
    };
    let max_corner_dist = |lo: DVec3, hi: DVec3, pt: DVec3| -> f64 {
        let dx = (lo.x - pt.x).abs().max((hi.x - pt.x).abs());
        let dy = (lo.y - pt.y).abs().max((hi.y - pt.y).abs());
        let dz = (lo.z - pt.z).abs().max((hi.z - pt.z).abs());
        (dx * dx + dy * dy + dz * dz).sqrt()
    };

    let mut uid = 1u64;
    let mut adaptive_grown = 0usize;
    let mut straddle_lb = 0.0_f64;

    let run_csg_pass = |bound_r: f64,
                            max_pops: usize,
                            stop_on_eps: bool,
                            ub: &mut f64,
                            ba: &mut Vec<(DVec3, DVec3)>,
                            bb: &mut Vec<(DVec3, DVec3)>,
                            f_boxes: &mut Vec<(DVec3, DVec3)>,
                            f_balls: &mut Vec<(DVec3, f64)>,
                            adaptive_grown: &mut usize,
                            uid: &mut u64|
     -> (f64, bool) {
        let mut pq: std::collections::BinaryHeap<Cell> = std::collections::BinaryHeap::new();
        *uid += 1;
        pq.push(Cell {
            dmin: 0.0,
            uid: *uid,
            lo: DVec3::splat(-bound_r),
            hi: DVec3::splat(bound_r),
        });
        let mut pops = 0usize;
        while let Some(cell) = pq.pop() {
            let cap = (*ub).min(bound_r);
            if cell.dmin >= cap - (if stop_on_eps { 1e-9 } else { tol }) {
                return (cell.dmin.min(bound_r), !stop_on_eps);
            }
            if pops >= max_pops {
                pq.push(cell);
                break;
            }
            pops += 1;

            // 1. Prune if completely covered by any forbidden box or certified witness ball.
            if f_boxes.iter().any(|&(flo, fhi)| {
                flo.x <= cell.lo.x
                    && fhi.x >= cell.hi.x
                    && flo.y <= cell.lo.y
                    && fhi.y >= cell.hi.y
                    && flo.z <= cell.lo.z
                    && fhi.z >= cell.hi.z
            }) {
                continue;
            }
            if f_balls
                .iter()
                .any(|&(bc, br)| max_corner_dist(cell.lo, cell.hi, bc) < br)
            {
                continue;
            }

            let tc = (cell.lo + cell.hi) * 0.5;

            // 2. If cell center `tc` is already inside a forbidden box, exact-subtract the largest covering box!
            let mut best_cover: Option<(f64, usize)> = None;
            for (fi, &(flo, fhi)) in f_boxes.iter().enumerate() {
                if flo.x <= tc.x
                    && fhi.x >= tc.x
                    && flo.y <= tc.y
                    && fhi.y >= tc.y
                    && flo.z <= tc.z
                    && fhi.z >= tc.z
                {
                    let olo = cell.lo.max(flo);
                    let ohi = cell.hi.min(fhi);
                    let d = (ohi - olo).max(DVec3::ZERO);
                    let vol = d.x * d.y * d.z;
                    if vol > 1e-21 && best_cover.map(|(v, _)| vol > v).unwrap_or(true) {
                        best_cover = Some((vol, fi));
                    }
                }
            }
            if let Some((_, fi)) = best_cover {
                let (flo, fhi) = f_boxes[fi];
                for (nlo, nhi) in box_subtract(cell.lo, cell.hi, flo, fhi) {
                    let ndmin = box_dmin(nlo, nhi);
                    if ndmin < (*ub).min(bound_r) {
                        *uid += 1;
                        pq.push(Cell {
                            dmin: ndmin,
                            uid: *uid,
                            lo: nlo,
                            hi: nhi,
                        });
                    }
                }
                continue;
            }

            // 3. `tc` is NOT covered by any forbidden box: query real shifted meshes at `tc`!
            if !meshes_intersect_shifted(a, b, tc, &rep_a, &rep_b) {
                let t_relaxed = relax_separating_witness(tc);
                let t_len = t_relaxed.length().min(tc.length());
                if t_len < *ub && t_len + 1e-5 >= surf_lb {
                    *ub = t_len;
                    if stop_on_eps && *ub <= eps {
                        return (cell.dmin.min(bound_r), true);
                    }
                }
                if cell.dmin < (*ub).min(bound_r) - tol {
                    let ext = cell.hi - cell.lo;
                    let ax = if ext.x >= ext.y && ext.x >= ext.z {
                        0
                    } else if ext.y >= ext.z {
                        1
                    } else {
                        2
                    };
                    let mid = 0.5 * (cell.lo[ax] + cell.hi[ax]);
                    for side in 0..2 {
                        let mut nlo = cell.lo;
                        let mut nhi = cell.hi;
                        if side == 0 {
                            nhi[ax] = mid;
                        } else {
                            nlo[ax] = mid;
                        }
                        let ndmin = box_dmin(nlo, nhi);
                        if ndmin < (*ub).min(bound_r) {
                            *uid += 1;
                            pq.push(Cell {
                                dmin: ndmin,
                                uid: *uid,
                                lo: nlo,
                                hi: nhi,
                            });
                        }
                    }
                }
                continue;
            }

            // Real meshes INTERSECT at `tc`: grow fresh certified witness box + ball around `tc`!
            let mut handled = false;
            if *adaptive_grown < 140 {
                if let Some(w) = find_interior_witness_shifted(a, b, tc) {
                    let ra = point_to_mesh_distance(a, w - tc);
                    let rb = point_to_mesh_distance(b, w);
                    let rad = ra + rb;
                    if rad > 1e-9 {
                        f_balls.push((tc, rad));
                    }
                    if max_corner_dist(cell.lo, cell.hi, tc) < rad {
                        handled = true;
                    } else {
                        let order = if tc.z.abs() >= tc.x.abs() && tc.z.abs() >= tc.y.abs() {
                            [2, 0, 1]
                        } else if tc.x.abs() >= tc.y.abs() {
                            [0, 1, 2]
                        } else {
                            [1, 0, 2]
                        };
                        if let (Some(qa), Some(qb)) = (
                            grow_certified_inner_box(a, w - tc, order),
                            grow_certified_inner_box(b, w, order),
                        ) {
                            *adaptive_grown += 1;
                            let cur_ub = *ub;
                            for &(blo, bhi) in bb.iter() {
                                let flo = blo - qa.1;
                                let fhi = bhi - qa.0;
                                if fhi.x >= -cur_ub && flo.x <= cur_ub && fhi.y >= -cur_ub && flo.y <= cur_ub && fhi.z >= -cur_ub && flo.z <= cur_ub {
                                    f_boxes.push((flo, fhi));
                                }
                            }
                            for &(alo, ahi) in ba.iter() {
                                let flo = qb.0 - ahi;
                                let fhi = qb.1 - alo;
                                if fhi.x >= -cur_ub && flo.x <= cur_ub && fhi.y >= -cur_ub && flo.y <= cur_ub && fhi.z >= -cur_ub && flo.z <= cur_ub {
                                    f_boxes.push((flo, fhi));
                                }
                            }
                            ba.push(qa);
                            bb.push(qb);
                            let nflo = qb.0 - qa.1;
                            let nfhi = qb.1 - qa.0;
                            f_boxes.push((nflo, nfhi));
                            let subs = box_subtract(cell.lo, cell.hi, nflo, nfhi);
                            if subs.len() != 1 || subs[0] != (cell.lo, cell.hi) {
                                for (nlo, nhi) in subs {
                                    let ndmin = box_dmin(nlo, nhi);
                                    if ndmin < (*ub).min(bound_r) {
                                        *uid += 1;
                                        pq.push(Cell {
                                            dmin: ndmin,
                                            uid: *uid,
                                            lo: nlo,
                                            hi: nhi,
                                        });
                                    }
                                }
                                handled = true;
                            }
                        }
                    }
                }
            }

            if !handled {
                let mut best_ov: Option<(f64, usize)> = None;
                let c_ext = cell.hi - cell.lo;
                let c_vol = c_ext.x * c_ext.y * c_ext.z;
                for (fi, &(flo, fhi)) in f_boxes.iter().enumerate() {
                    let olo = cell.lo.max(flo);
                    let ohi = cell.hi.min(fhi);
                    let d = (ohi - olo).max(DVec3::ZERO);
                    let vol = d.x * d.y * d.z;
                    if vol > 0.1 * c_vol && best_ov.map(|(v, _)| vol > v).unwrap_or(true) {
                        best_ov = Some((vol, fi));
                    }
                }
                if let Some((_, fi)) = best_ov {
                    let (flo, fhi) = f_boxes[fi];
                    for (nlo, nhi) in box_subtract(cell.lo, cell.hi, flo, fhi) {
                        let ndmin = box_dmin(nlo, nhi);
                        if ndmin < (*ub).min(bound_r) {
                            *uid += 1;
                            pq.push(Cell {
                                dmin: ndmin,
                                uid: *uid,
                                lo: nlo,
                                hi: nhi,
                            });
                        }
                    }
                } else {
                    let ax = if c_ext.x >= c_ext.y && c_ext.x >= c_ext.z {
                        0
                    } else if c_ext.y >= c_ext.z {
                        1
                    } else {
                        2
                    };
                    let mid = 0.5 * (cell.lo[ax] + cell.hi[ax]);
                    for side in 0..2 {
                        let mut nlo = cell.lo;
                        let mut nhi = cell.hi;
                        if side == 0 {
                            nhi[ax] = mid;
                        } else {
                            nlo[ax] = mid;
                        }
                        let ndmin = box_dmin(nlo, nhi);
                        if ndmin < (*ub).min(bound_r) {
                            *uid += 1;
                            pq.push(Cell {
                                dmin: ndmin,
                                uid: *uid,
                                lo: nlo,
                                hi: nhi,
                            });
                        }
                    }
                }
            }
        }
        let rem_lb = pq.peek().map(|c| c.dmin.min(bound_r)).unwrap_or(bound_r);
        (rem_lb, false)
    };

    // Step 3a: Policy-straddle refinement over `[-eps, +eps]^3` whenever `surf_lb <= eps < ub`
    // so arbitrary oblique/curved escapes `||t|| <= eps` are discovered (or `true_MTD >= eps` is
    // proven) without wasting node budget across the much larger `[-hull_ub, +hull_ub]^3` domain.
    if eps > 1e-7 && surf_lb <= eps && ub > eps {
        let (slb, cleared_eps) = run_csg_pass(
            eps,
            600,
            true,
            &mut ub,
            &mut ba,
            &mut bb,
            &mut f_boxes,
            &mut f_balls,
            &mut adaptive_grown,
            &mut uid,
        );
        straddle_lb = slb;
        if cleared_eps && ub <= eps {
            let lb = straddle_lb.max(surf_lb);
            let ub_safe = if lb > ub + 1e-5 { hull_ub.max(lb) } else { ub.max(lb) };
            return CertifiedMtd {
                lb,
                ub: ub_safe,
                converged: ub_safe <= eps || (ub_safe - lb) <= tol,
            };
        }
    }

    // Step 3b: Full exact box-CSG + adaptive witness pass over `[-ub, +ub]^3`.
    let (pq_lb, _) = run_csg_pass(
        ub,
        1600,
        false,
        &mut ub,
        &mut ba,
        &mut bb,
        &mut f_boxes,
        &mut f_balls,
        &mut adaptive_grown,
        &mut uid,
    );
    let lb = pq_lb.max(surf_lb).max(straddle_lb);
    let ub_safe = if lb > ub + 1e-5 { hull_ub.max(lb) } else { ub.max(lb) };
    CertifiedMtd {
        lb,
        ub: ub_safe,
        converged: (ub_safe - lb) <= tol,
    }
}

/// Exact Euclidean distance from `p` to the closest point on `mesh`'s surface using its BVH.
pub fn point_to_mesh_distance(mesh: &TriMesh, p: DVec3) -> f64 {
    if mesh.bvh.nodes.is_empty() {
        return f64::INFINITY;
    }
    let mut best_d2 = f64::INFINITY;
    let mut stack = Vec::with_capacity(64);
    stack.push(0usize);
    while let Some(ni) = stack.pop() {
        let node = &mesh.bvh.nodes[ni];
        if node.aabb.dist_sq_to_point(p) >= best_d2 {
            continue;
        }
        if node.is_leaf() {
            for &ti in &mesh.bvh.tri_indices[node.tri_range()] {
                let tri = mesh.tris[ti];
                let q = closest_point_on_triangle(
                    p,
                    mesh.verts[tri[0]],
                    mesh.verts[tri[1]],
                    mesh.verts[tri[2]],
                );
                let d2 = p.distance_squared(q);
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
        } else {
            let l = BvhNode::left_child(ni);
            let r = node.right_child();
            let dl = mesh.bvh.nodes[l].aabb.dist_sq_to_point(p);
            let dr = mesh.bvh.nodes[r].aabb.dist_sq_to_point(p);
            if dl < dr {
                if dr < best_d2 {
                    stack.push(r);
                }
                if dl < best_d2 {
                    stack.push(l);
                }
            } else {
                if dl < best_d2 {
                    stack.push(l);
                }
                if dr < best_d2 {
                    stack.push(r);
                }
            }
        }
    }
    best_d2.sqrt()
}

fn signed_ray_crossings(mesh: &TriMesh, orig: DVec3, dir: DVec3) -> i32 {
    if mesh.bvh.nodes.is_empty() {
        return 0;
    }
    let inv_dir = DVec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
    let mut signed = 0i32;
    let mut stack = Vec::with_capacity(64);
    stack.push(0usize);
    while let Some(ni) = stack.pop() {
        let node = &mesh.bvh.nodes[ni];
        if !node.aabb.ray_intersects(orig, inv_dir, f64::INFINITY) {
            continue;
        }
        if node.is_leaf() {
            for &ti in &mesh.bvh.tri_indices[node.tri_range()] {
                let tri = mesh.tris[ti];
                let v0 = mesh.verts[tri[0]];
                let v1 = mesh.verts[tri[1]];
                let v2 = mesh.verts[tri[2]];
                let e1 = v1 - v0;
                let e2 = v2 - v0;
                let h = dir.cross(e2);
                let det = e1.dot(h);
                if det.abs() < 1e-13 {
                    continue;
                }
                let inv_det = 1.0 / det;
                let s = orig - v0;
                let u = inv_det * s.dot(h);
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let q = s.cross(e1);
                let v = inv_det * dir.dot(q);
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let t = inv_det * e2.dot(q);
                if t > 1e-9 {
                    let n = e1.cross(e2);
                    // Exiting an outward face (`dot(dir, n) > 0`) adds +1; entering adds -1.
                    if dir.dot(n) > 0.0 {
                        signed += 1;
                    } else {
                        signed -= 1;
                    }
                }
            }
        } else {
            stack.push(node.right_child());
            stack.push(BvhNode::left_child(ni));
        }
    }
    signed
}

/// Oriented-face containment test along 3 genuinely non-coplanar axes (`±d0, ±d1, ±d2`).
///
/// Requires all 6 signed ray-crossing counts to share the same non-zero sign (`all > 0` for
/// outward-wound closed shells, or `all < 0` for reversed-winding closed shells), which
/// supports reversed-winding solids while guaranteeing zero false positives on open sheets
/// (where at least one ray in an opposite pair escapes with count 0).
pub fn point_inside_oriented_mesh(mesh: &TriMesh, p: DVec3) -> bool {
    if mesh.bvh.nodes.is_empty() {
        return false;
    }
    if p.x < mesh.aabb.min[0]
        || p.x > mesh.aabb.max[0]
        || p.y < mesh.aabb.min[1]
        || p.y > mesh.aabb.max[1]
        || p.z < mesh.aabb.min[2]
        || p.z > mesh.aabb.max[2]
    {
        return false;
    }
    let d0 = DVec3::new(0.92718, 0.27413, 0.25541).normalize();
    let d1 = DVec3::new(-0.24191, 0.91823, 0.31357).normalize();
    let d2 = DVec3::new(-0.18137, -0.34129, 0.92229).normalize();
    let c0p = signed_ray_crossings(mesh, p, d0);
    if c0p == 0 {
        return false;
    }
    let want_pos = c0p > 0;
    let check = |dir: DVec3| -> bool {
        let c = signed_ray_crossings(mesh, p, dir);
        if want_pos { c > 0 } else { c < 0 }
    };
    check(-d0) && check(d1) && check(-d1) && check(d2) && check(-d2)
}

/// Measure exact triangle-crossing + oriented-face containment penetration between `a` and `b`.
///
/// - Uses BVH overlap queries so sampling is order-independent even on re-indexed dense meshes.
/// - Separates confirmed crossings, exact measured depth (`measured_depth: Some(d)`), unknown
///   depth (`measured_depth: None`, e.g., open crossing sheets — never fabricates fake mm depth),
///   and safety-cap truncation (`truncated: true`).
/// - Returns `None` when separated or when measured interior depth (with no crossings) is `<= eps`.
pub fn meshes_penetration(a: &TriMesh, b: &TriMesh, eps: f64) -> Option<MeshPenetration> {
    if a.bvh.nodes.is_empty() || b.bvh.nodes.is_empty() || !a.aabb.overlaps(&b.aabb) {
        return None;
    }

    const MAX_CROSSINGS: usize = 4096;
    const MAX_INITIAL_TRIS: usize = 4096;
    const MAX_BNB_SPLITS: usize = 2048;

    let mut crossing_tris = 0usize;
    let mut truncated = false;
    let mut best_measured: Option<f64> = None;
    let mut best_pt = DVec3::ZERO;
    let mut cross_sum = DVec3::ZERO;
    let mut cross_pts_n = 0usize;

    // 1. Dual-BVH exact triangle-crossing pass (with explicit truncation flag).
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
                        crossing_tris += 1;
                        cross_sum += hit;
                        cross_pts_n += 1;
                        if best_measured.is_none() {
                            best_pt = hit;
                        }
                        if crossing_tris >= MAX_CROSSINGS {
                            truncated = true;
                            stack.clear();
                            break;
                        }
                    }
                }
                if crossing_tris >= MAX_CROSSINGS {
                    break;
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

    // 1b. Require BOTH solids to be strictly oriented 2-manifold watertight closed before
    //     computing any penetration depth or granting depth-cap waivers.
    let both_closed = is_closed_watertight(a) && is_closed_watertight(b);
    if !both_closed {
        return if crossing_tris > 0 {
            Some(MeshPenetration {
                point: best_pt,
                measured_depth: None,
                depth_upper_bound: None,
                surface_depth_lb: None,
                surface_depth_ub: None,
                both_closed: false,
                depth_ambiguous: false,
                crossing_tris,
                contained_verts: 0,
                truncated,
            })
        } else {
            None
        };
    }

    // 1c. Exact convex Minimum Translation Depth (coplanar-filtered SAT, with 3D GJK+EPA fallback
    //     for arbitrarily dense convex polyhedra with >2048 feature edge pairs).
    if is_convex_closed(a) && is_convex_closed(b) {
        if let Some((mtd, pt)) = convex_sat_mtd(a, b, eps) {
            return if mtd > eps {
                Some(MeshPenetration {
                    point: pt,
                    measured_depth: Some(mtd),
                    depth_upper_bound: Some(mtd),
                    surface_depth_lb: Some(mtd),
                    surface_depth_ub: Some(mtd),
                    both_closed: true,
                    depth_ambiguous: false,
                    crossing_tris,
                    contained_verts: 1,
                    truncated: false,
                })
            } else {
                None
            };
        }
        if let Some(hull) = convex_hull_epa_mtd(a, b, eps) {
            if hull.separated || hull.ub <= eps {
                return None;
            }
            let ov_min = DVec3::from_array(a.aabb.min).max(DVec3::from_array(b.aabb.min));
            let ov_max = DVec3::from_array(a.aabb.max).min(DVec3::from_array(b.aabb.max));
            return Some(MeshPenetration {
                point: (ov_min + ov_max) * 0.5,
                measured_depth: Some(hull.lb),
                depth_upper_bound: hull.converged.then_some(hull.ub),
                surface_depth_lb: Some(hull.lb),
                surface_depth_ub: hull.converged.then_some(hull.ub),
                both_closed: true,
                depth_ambiguous: false,
                crossing_tris,
                contained_verts: 1,
                truncated: !hull.converged,
            });
        }
    }

    // 1d. Exact Jordan-Brouwer disjointness fast-exit for non-convex closed pairs:
    //     When `crossing_tris == 0` AND `dist(∂A, ∂B) > eps`, ∂A and ∂B are strictly disjoint, so
    //     every connected component of A is either wholly inside B or wholly outside B (and vice
    //     versa). Testing one representative vertex per connected component whose position falls
    //     within the other mesh's AABB certifies complete separation without enumerating thousands
    //     of separated surface triangles in BnB.
    if crossing_tris == 0 && meshes_min_distance(a, b, eps + 1e-6) > eps {
        let a_in_b = component_representative_verts(a).into_iter().any(|v| {
            v.x >= b.aabb.min[0]
                && v.x <= b.aabb.max[0]
                && v.y >= b.aabb.min[1]
                && v.y <= b.aabb.max[1]
                && v.z >= b.aabb.min[2]
                && v.z <= b.aabb.max[2]
                && point_inside_oriented_mesh(b, v)
        });
        if !a_in_b {
            let b_in_a = component_representative_verts(b).into_iter().any(|v| {
                v.x >= a.aabb.min[0]
                    && v.x <= a.aabb.max[0]
                    && v.y >= a.aabb.min[1]
                    && v.y <= a.aabb.max[1]
                    && v.z >= a.aabb.min[2]
                    && v.z <= a.aabb.max[2]
                    && point_inside_oriented_mesh(a, v)
            });
            if !b_in_a {
                return None;
            }
        }
    }

    // 2. Non-convex closed pairs: triangulation-invariant 1-Lipschitz Branch-and-Bound depth &
    //    conservative upper bound, PLUS medial-axis inversion ambiguity detection.
    let mut contained_verts = 0usize;
    let mut any_confirmed_interior = false;
    let mut best_surf_measured = 0.0_f64;
    let mut best_interior_mid_depth = 0.0_f64;

    #[derive(Clone)]
    struct BnbTri {
        ub: f64,
        key: [i64; 3],
        v0: DVec3,
        v1: DVec3,
        v2: DVec3,
    }
    impl PartialEq for BnbTri {
        fn eq(&self, other: &Self) -> bool {
            self.ub.to_bits() == other.ub.to_bits() && self.key == other.key
        }
    }
    impl Eq for BnbTri {}
    impl PartialOrd for BnbTri {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for BnbTri {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.ub
                .total_cmp(&other.ub)
                .then_with(|| self.key.cmp(&other.key))
        }
    }

    let quant_key = |p: DVec3| -> [i64; 3] {
        let q = |v: f64| {
            let k = (v * 1e5).round() as i64;
            if k == 0 { 0 } else { k }
        };
        [q(p.x), q(p.y), q(p.z)]
    };

    let bnb_tol = (eps * 0.5).max(5e-5);
    let mut upper_bound_known = true;
    let mut max_dir_ub = eps;

    let mut bnb_containment = |src: &TriMesh, dst: &TriMesh| {
        let dst_min = DVec3::from_array(dst.aabb.min);
        let dst_max = DVec3::from_array(dst.aabb.max);
        let ov_min = DVec3::from_array(src.aabb.min).max(dst_min);
        let ov_max = DVec3::from_array(src.aabb.max).min(dst_max);
        if ov_min.x > ov_max.x + 1e-6 || ov_min.y > ov_max.y + 1e-6 || ov_min.z > ov_max.z + 1e-6 {
            return;
        }
        let ov_box = Aabb32::from_aabb(&Aabb {
            min: (ov_min - DVec3::splat(1e-6)).to_array(),
            max: (ov_max + DVec3::splat(1e-6)).to_array(),
        });

        let dst_coord_scale = dst_min
            .abs()
            .max(dst_max.abs())
            .max_element()
            .max(1.0);
        let bound_eps = (1e-12_f64).max(1e-13 * dst_coord_scale);
        let signed_dist = |p: DVec3| -> (f64, bool) {
            let d = point_to_mesh_distance(dst, p);
            if d <= bound_eps {
                (0.0, false)
            } else if point_inside_oriented_mesh(dst, p) {
                (d, true)
            } else {
                (-d, false)
            }
        };

        let box_ub = |v0: DVec3, v1: DVec3, v2: DVec3| -> Option<f64> {
            let tmin = v0.min(v1).min(v2);
            let tmax = v0.max(v1).max(v2);
            let cmin = tmin.max(ov_min);
            let cmax = tmax.min(ov_max);
            if cmin.x > cmax.x + 1e-6 || cmin.y > cmax.y + 1e-6 || cmin.z > cmax.z + 1e-6 {
                return None;
            }
            let clear = (cmax.x - dst_min.x)
                .min(dst_max.x - cmin.x)
                .min(cmax.y - dst_min.y)
                .min(dst_max.y - cmin.y)
                .min(cmax.z - dst_min.z)
                .min(dst_max.z - cmin.z)
                .max(0.0);
            Some(clear)
        };

        // Gather overlapping triangles of `src` via BVH in deterministic spatial order.
        let mut init_tris: Vec<([i64; 3], DVec3, DVec3, DVec3)> = Vec::new();
        let mut bstack = Vec::with_capacity(64);
        bstack.push(0usize);
        while let Some(ni) = bstack.pop() {
            let node = &src.bvh.nodes[ni];
            if !node.aabb.overlaps(&ov_box) {
                continue;
            }
            if node.is_leaf() {
                for &ti in &src.bvh.tri_indices[node.tri_range()] {
                    let tri = src.tris[ti];
                    let (v0, v1, v2) = (src.verts[tri[0]], src.verts[tri[1]], src.verts[tri[2]]);
                    if box_ub(v0, v1, v2).is_some() {
                        let c = (v0 + v1 + v2) / 3.0;
                        init_tris.push((quant_key(c), v0, v1, v2));
                    }
                }
            } else {
                bstack.push(node.right_child());
                bstack.push(BvhNode::left_child(ni));
            }
        }
        init_tris.sort_by(|a, b| a.0.cmp(&b.0));

        if init_tris.len() > MAX_INITIAL_TRIS {
            truncated = true;
            upper_bound_known = false;
            let stride = init_tris.len().div_ceil(MAX_INITIAL_TRIS);
            init_tris = init_tris.into_iter().step_by(stride).collect();
        }

        // Seed heap with initial overlapping triangles (evaluating vertices, edge midpoints, and centroids).
        let mut heap: std::collections::BinaryHeap<BnbTri> = std::collections::BinaryHeap::new();
        let mut seen_pts: std::collections::BTreeSet<[i64; 3]> = std::collections::BTreeSet::new();
        for (ckey, v0, v1, v2) in init_tris {
            let Some(b_ub) = box_ub(v0, v1, v2) else { continue };
            if b_ub <= eps {
                continue;
            }
            let m01 = (v0 + v1) * 0.5;
            let m12 = (v1 + v2) * 0.5;
            let m20 = (v2 + v0) * 0.5;
            for p in [v0, v1, v2, m01, m12, m20] {
                if seen_pts.insert(quant_key(p)) {
                    let (s, inside) = signed_dist(p);
                    if inside {
                        contained_verts += 1;
                        if s > 1e-9 {
                            any_confirmed_interior = true;
                            if s > best_surf_measured { best_surf_measured = s; }
                            if best_measured.map(|b| s > b).unwrap_or(true) {
                                best_measured = Some(s);
                                best_pt = p;
                            }
                        }
                    }
                }
            }
            let c = (v0 + v1 + v2) / 3.0;
            let (s_c, inside_c) = signed_dist(c);
            if inside_c {
                contained_verts += 1;
                if s_c > 1e-9 {
                    any_confirmed_interior = true;
                    if s_c > best_surf_measured { best_surf_measured = s_c; }
                    if best_measured.map(|b| s_c > b).unwrap_or(true) {
                        best_measured = Some(s_c);
                        best_pt = c;
                    }
                }
            }
            let r = (v0 - c).length().max((v1 - c).length()).max((v2 - c).length());
            let ub = (s_c + r).min(b_ub);
            if ub > eps {
                heap.push(BnbTri { ub, key: ckey, v0, v1, v2 });
            }
        }

        // Also test the midpoint of the AABB overlap to catch nested solids / past-halfway medial-axis overlap.
        let ov_mid = (ov_min + ov_max) * 0.5;
        if point_inside_oriented_mesh(src, ov_mid) && point_inside_oriented_mesh(dst, ov_mid) {
            contained_verts += 1;
            let d = point_to_mesh_distance(src, ov_mid).min(point_to_mesh_distance(dst, ov_mid));
            if d > 1e-9 {
                any_confirmed_interior = true;
                if d > best_interior_mid_depth { best_interior_mid_depth = d; }
                if best_measured.map(|b| d > b).unwrap_or(true) {
                    best_measured = Some(d);
                    best_pt = ov_mid;
                }
            }
        }

        // Branch-and-Bound refinement until global max is proven within `bnb_tol` (or split cap hit).
        let mut splits = 0usize;
        let mut dir_ub = best_measured.unwrap_or(0.0);
        while let Some(top) = heap.pop() {
            let cur_lb = best_measured.unwrap_or(0.0);
            if top.ub <= cur_lb + bnb_tol || top.ub <= eps {
                dir_ub = dir_ub.max(top.ub);
                break;
            }
            if splits >= MAX_BNB_SPLITS {
                truncated = true;
                dir_ub = dir_ub.max(top.ub);
                break;
            }
            splits += 1;
            let m01 = (top.v0 + top.v1) * 0.5;
            let m12 = (top.v1 + top.v2) * 0.5;
            let m20 = (top.v2 + top.v0) * 0.5;
            for sub in [
                (top.v0, m01, m20),
                (m01, top.v1, m12),
                (m20, m12, top.v2),
                (m01, m12, m20),
            ] {
                let Some(b_ub) = box_ub(sub.0, sub.1, sub.2) else { continue };
                let cur_lb2 = best_measured.unwrap_or(0.0);
                if b_ub <= cur_lb2 + bnb_tol || b_ub <= eps {
                    dir_ub = dir_ub.max(b_ub);
                    continue;
                }
                let c = (sub.0 + sub.1 + sub.2) / 3.0;
                let (s_c, inside_c) = signed_dist(c);
                if inside_c {
                    contained_verts += 1;
                    if s_c > 1e-9 {
                        any_confirmed_interior = true;
                        if s_c > best_surf_measured { best_surf_measured = s_c; }
                        if best_measured.map(|b| s_c > b).unwrap_or(true) {
                            best_measured = Some(s_c);
                            best_pt = c;
                        }
                    }
                }
                let r = (sub.0 - c)
                    .length()
                    .max((sub.1 - c).length())
                    .max((sub.2 - c).length());
                let ub = (s_c + r).min(b_ub);
                let cur_lb3 = best_measured.unwrap_or(0.0);
                if ub > cur_lb3 + bnb_tol && ub > eps {
                    heap.push(BnbTri {
                        ub,
                        key: quant_key(c),
                        v0: sub.0,
                        v1: sub.1,
                        v2: sub.2,
                    });
                } else {
                    dir_ub = dir_ub.max(ub);
                }
            }
        }
        max_dir_ub = max_dir_ub.max(dir_ub);
    };
    bnb_containment(a, b);
    bnb_containment(b, a);

    // 3. For vertex-free X-crossings (two perpendicular closed bars intersecting mid-span),
    //    probe the crossing centroid inside both oriented closed volumes. Never invent a
    //    synthetic fallback depth when no interior point exists (open sheets keep `measured_depth = None`).
    if cross_pts_n > 0 {
        let c_cross = cross_sum / (cross_pts_n as f64);
        if point_inside_oriented_mesh(a, c_cross) && point_inside_oriented_mesh(b, c_cross) {
            let d = point_to_mesh_distance(a, c_cross).min(point_to_mesh_distance(b, c_cross));
            if d > 1e-9 {
                any_confirmed_interior = true;
                if best_measured.map(|b| d > b).unwrap_or(true) {
                    best_measured = Some(d);
                    best_pt = c_cross;
                }
            }
        }
    }

    // 3b. Coplanar/coincident closed non-convex guard: when all faces lie coplanarly on each other
    //     (e.g. thin-walled identical U-channels where crossing_tris == 0, every boundary vertex has
    //     dist == 0, and ov_mid sits in the U void), probe interior points inside the overlap AABB
    //     and symmetric inward face-centroid nudges on BOTH meshes. Keep confirmed interior overlap
    //     strictly independent of policy `eps` (only `d > 1e-9`) so the separation solver runs and
    //     only a certified upper bound `<= eps` can clear the overlap!
    if crossing_tris == 0 && !any_confirmed_interior {
        let mut found_pt = find_interior_witness_shifted(a, b, DVec3::ZERO);
        if found_pt.is_none() {
            'nudge: for (src, dst) in [(a, b), (b, a)] {
                for tri in &src.tris {
                    let (v0, v1, v2) = (src.verts[tri[0]], src.verts[tri[1]], src.verts[tri[2]]);
                    let c = (v0 + v1 + v2) / 3.0;
                    if c.x < dst.aabb.min[0] - 1e-6
                        || c.x > dst.aabb.max[0] + 1e-6
                        || c.y < dst.aabb.min[1] - 1e-6
                        || c.y > dst.aabb.max[1] + 1e-6
                        || c.z < dst.aabb.min[2] - 1e-6
                        || c.z > dst.aabb.max[2] + 1e-6
                    {
                        continue;
                    }
                    let n = (v1 - v0).cross(v2 - v0).normalize_or_zero();
                    if n.length_squared() < 0.5 {
                        continue;
                    }
                    for step in [1e-5, 1e-4, 5e-4] {
                        for dir in [-n, n] {
                            let p = c + dir * step;
                            if point_inside_oriented_mesh(a, p) && point_inside_oriented_mesh(b, p)
                            {
                                found_pt = Some(p);
                                break 'nudge;
                            }
                        }
                    }
                }
            }
        }
        if let Some(p) = found_pt {
            let d = point_to_mesh_distance(a, p) + point_to_mesh_distance(b, p);
            if d > 1e-9 {
                any_confirmed_interior = true;
                contained_verts += 1;
                best_measured = Some(d);
                best_pt = p;
            }
        }
    }

    // If an interior overlap midpoint lies strictly deeper than every boundary point on either solid
    // (`best_interior_mid_depth > best_surf_measured + bnb_tol`), the solids have crossed past each
    // other's medial axis where surface distance shrinks as overlap deepens -> flag ambiguous!
    let depth_ambiguous = best_interior_mid_depth > best_surf_measured + bnb_tol;

    if crossing_tris > 0 || any_confirmed_interior {
        // Non-convex closed intersection confirmed above (zero false positives in concave cavities!).
        // 1. Compute convex-hull EPA upper bound `hull.ub >= true_MTD(A, B)` (using `1e-9` so EPA
        //    never bails out prematurely below policy `eps`!).
        // 2. Refine into a formally certified sandwich `cert.lb <= true_MTD(A, B) <= cert.ub <= hull.ub`
        //    via verified disjoint shifted-mesh witnesses + exact certified inner-box CSG & witness balls.
        // 3. Only clear a crossing-free overlap if we PROVE an upper bound `cert.ub <= eps`!
        let surf_lb = best_measured;
        let surf_ub = match (best_measured, upper_bound_known, depth_ambiguous) {
            (Some(d), true, false) => Some(d.max(max_dir_ub)),
            _ => None,
        };
        let hull = convex_hull_epa_mtd(a, b, 1e-9);
        let (measured_depth, depth_upper_bound, cert_truncated) = match hull {
            Some(h) if h.separated => {
                // EPA / directional face-normal projection proved a separating hyperplane for
                // `conv(A)` vs `conv(B)` with `true_MTD(A, B) <= h.ub <= 1e-9` (exact touch!).
                // Never override a contradicting confirmed interior lower bound!
                let slb = surf_lb.unwrap_or(0.0);
                if slb <= h.ub + 1e-5 {
                    (Some(0.0), Some(h.ub.max(0.0)), false)
                } else {
                    (surf_lb, None, true)
                }
            }
            Some(h) => {
                let cert = certified_nonconvex_mtd(a, b, h.ub, surf_lb.unwrap_or(0.0), eps);
                // Keep certified `cert.lb <= true_MTD <= cert.ub` unconditionally!
                // If contradictory or unconverged, withhold tight upper bound so waivers fail closed.
                let ub_opt = if cert.lb <= cert.ub + 1e-5 {
                    Some(cert.ub)
                } else {
                    None
                };
                (Some(cert.lb), ub_opt, !h.converged || !cert.converged || ub_opt.is_none())
            }
            None => (surf_lb, None, true),
        };
        // For strictly closed watertight solids (`both_closed == true`), a formally certified
        // separation upper bound `ub <= eps` proves `true_MTD(A, B) <= eps` regardless of
        // boundary/grazing crossing counts (open sheets & unknown bounds stay fail-closed!).
        if let Some(ub) = depth_upper_bound {
            if ub <= eps {
                return None;
            }
        }
        Some(MeshPenetration {
            point: best_pt,
            measured_depth,
            depth_upper_bound,
            surface_depth_lb: surf_lb,
            surface_depth_ub: surf_ub,
            both_closed: true,
            depth_ambiguous,
            crossing_tris,
            contained_verts,
            truncated: truncated || cert_truncated,
        })
    } else {
        None
    }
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

#[cfg(test)]
mod penetration_tests {
    use super::*;

    fn make_box_mesh(name: &str, min: DVec3, max: DVec3, invert_winding: bool, subdiv: usize) -> TriMesh {
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        let add_grid = |verts: &mut Vec<DVec3>,
                        tris: &mut Vec<[usize; 3]>,
                        origin: DVec3,
                        du: DVec3,
                        dv: DVec3| {
            let base = verts.len();
            let n = subdiv.max(1);
            for iy in 0..=n {
                for ix in 0..=n {
                    let u = ix as f64 / n as f64;
                    let v = iy as f64 / n as f64;
                    verts.push(origin + du * u + dv * v);
                }
            }
            for iy in 0..n {
                for ix in 0..n {
                    let i00 = base + iy * (n + 1) + ix;
                    let i10 = i00 + 1;
                    let i01 = i00 + (n + 1);
                    let i11 = i01 + 1;
                    if invert_winding {
                        tris.push([i00, i11, i10]);
                        tris.push([i00, i01, i11]);
                    } else {
                        tris.push([i00, i10, i11]);
                        tris.push([i00, i11, i01]);
                    }
                }
            }
        };
        let dx = DVec3::new(max.x - min.x, 0.0, 0.0);
        let dy = DVec3::new(0.0, max.y - min.y, 0.0);
        let dz = DVec3::new(0.0, 0.0, max.z - min.z);
        // 6 outward CCW faces
        add_grid(&mut verts, &mut tris, DVec3::new(min.x, min.y, max.z), dx, dy);
        add_grid(&mut verts, &mut tris, DVec3::new(max.x, min.y, min.z), -dx, dy);
        add_grid(&mut verts, &mut tris, DVec3::new(max.x, min.y, max.z), -dz, dy);
        add_grid(&mut verts, &mut tris, DVec3::new(min.x, min.y, min.z), dz, dy);
        add_grid(&mut verts, &mut tris, DVec3::new(min.x, max.y, max.z), dx, -dz);
        add_grid(&mut verts, &mut tris, DVec3::new(min.x, min.y, min.z), dx, dz);
        let normals = vec![DVec3::Y; verts.len()];
        TriMesh::new(name.to_string(), name.to_string(), "m".to_string(), None, verts, normals, Vec::new(), tris)
    }

    #[test]
    fn penetration_handles_reversed_winding_open_sheets_reindexed_dense_and_known_overlap() {
        // 1. Known overlap: box A [0, 1]^3 vs box B [0.95, 1.95] x [0.2, 0.8]^2 -> exact 0.05 depth!
        let a = make_box_mesh("a", DVec3::ZERO, DVec3::ONE, false, 1);
        let b = make_box_mesh("b", DVec3::new(0.95, 0.2, 0.2), DVec3::new(1.95, 0.8, 0.8), false, 1);
        let pen = meshes_penetration(&a, &b, 1e-4).expect("known overlap");
        assert!((pen.measured_depth.expect("measured") - 0.05).abs() < 1e-4);

        // 2. Reversed-winding nested solid must still be caught with exact convex MTD (0.7 separation depth)!
        let outer_inv = make_box_mesh("outer_inv", DVec3::ZERO, DVec3::ONE, true, 1);
        let inner = make_box_mesh("inner", DVec3::splat(0.3), DVec3::splat(0.7), false, 1);
        assert!(point_inside_oriented_mesh(&outer_inv, DVec3::splat(0.5)));
        let pen_inv = meshes_penetration(&outer_inv, &inner, 1e-4).expect("reversed winding containment");
        assert!(pen_inv.both_closed);
        assert!((pen_inv.measured_depth.expect("measured") - 0.7).abs() < 1e-4);

        // 3. Open sheet crossing another sheet OR crossing a closed cube MUST have `both_closed=false`,
        //    `measured_depth=None`, `depth_upper_bound=None` (never eligible for depth cap waivers!).
        let sheet_x = TriMesh::new(
            "sx".into(), "sx".into(), "m".into(), None,
            vec![DVec3::new(0.0, -5.0, -1.0), DVec3::new(0.0, 5.0, -1.0), DVec3::new(0.0, 5.0, 1.0), DVec3::new(0.0, -5.0, 1.0)],
            vec![DVec3::X; 4], Vec::new(), vec![[0, 1, 2], [0, 2, 3]],
        );
        let sheet_z = TriMesh::new(
            "sz".into(), "sz".into(), "m".into(), None,
            vec![DVec3::new(-1.0, -5.0, 0.0), DVec3::new(1.0, -5.0, 0.0), DVec3::new(1.0, 5.0, 0.0), DVec3::new(-1.0, 5.0, 0.0)],
            vec![DVec3::Z; 4], Vec::new(), vec![[0, 1, 2], [0, 2, 3]],
        );
        assert!(!point_inside_oriented_mesh(&sheet_x, DVec3::new(0.2, 0.0, 0.0)));
        let pen_sheets = meshes_penetration(&sheet_x, &sheet_z, 1e-4).expect("open sheets cross");
        assert!(pen_sheets.crossing_tris > 0);
        assert!(!pen_sheets.both_closed);
        assert_eq!(pen_sheets.measured_depth, None, "open sheets must NOT fabricate synthetic depth");
        assert_eq!(pen_sheets.depth_upper_bound, None);

        // Centered 10 mm cube crossed by 14 mm open XY quad at z=0:
        let cube10 = make_box_mesh("c10", DVec3::splat(-0.005), DVec3::splat(0.005), false, 1);
        let open_xy = TriMesh::new(
            "xy14".into(), "xy14".into(), "m".into(), None,
            vec![DVec3::new(-0.007, -0.007, 0.0), DVec3::new(0.007, -0.007, 0.0), DVec3::new(0.007, 0.007, 0.0), DVec3::new(-0.007, 0.007, 0.0)],
            vec![DVec3::Z; 4], Vec::new(), vec![[0, 1, 2], [0, 2, 3]],
        );
        let pen_open_cube = meshes_penetration(&cube10, &open_xy, 6e-5).expect("open quad crosses cube");
        assert!(pen_open_cube.crossing_tris > 0);
        assert!(!pen_open_cube.both_closed);
        assert_eq!(pen_open_cube.measured_depth, None);
        assert_eq!(pen_open_cube.depth_upper_bound, None);

        // 4. Past-halfway convex overlap grows monotonically (10mm cubes: X=5mm => 5mm, X=3mm => 7mm)!
        let c_x5 = make_box_mesh("cx5", DVec3::new(0.0, -0.005, -0.005), DVec3::new(0.010, 0.005, 0.005), false, 1);
        let c_x3 = make_box_mesh("cx3", DVec3::new(-0.002, -0.005, -0.005), DVec3::new(0.008, 0.005, 0.005), false, 1);
        let pen_5 = meshes_penetration(&cube10, &c_x5, 6e-5).unwrap();
        let pen_7 = meshes_penetration(&cube10, &c_x3, 6e-5).unwrap();
        assert!((pen_5.measured_depth.unwrap() - 0.005).abs() < 1e-5, "expected 5mm, got {:?}", pen_5.measured_depth);
        assert!((pen_7.measured_depth.unwrap() - 0.007).abs() < 1e-5, "expected 7mm (monotonic!), got {:?}", pen_7.measured_depth);

        // 4. Re-indexed dense mesh (15x15 per face = >1300 verts) gives identical depth regardless of vertex order!
        let dense = make_box_mesh("dense", DVec3::new(0.92, 0.15, 0.15), DVec3::new(1.92, 0.85, 0.85), false, 15);
        let n = dense.verts.len();
        let rev_verts: Vec<DVec3> = dense.verts.iter().rev().copied().collect();
        let rev_tris: Vec<[usize; 3]> = dense.tris.iter().rev().map(|t| [n - 1 - t[0], n - 1 - t[1], n - 1 - t[2]]).collect();
        let dense_reindexed = TriMesh::new(
            "dense_rev".into(), "dense_rev".into(), "m".into(), None,
            rev_verts, vec![DVec3::Y; n], Vec::new(), rev_tris,
        );
        let p1 = meshes_penetration(&a, &dense, 1e-4).unwrap();
        let p2 = meshes_penetration(&a, &dense_reindexed, 1e-4).unwrap();
        assert!((p1.measured_depth.unwrap() - 0.08).abs() < 1e-4);
        assert!((p1.measured_depth.unwrap() - p2.measured_depth.unwrap()).abs() < 1e-9);

        // 5. Identical coplanar-sided 10 mm cubes with centers 6 mm apart on X (true depth 4 mm):
        //    2-triangle faces AND center-fan X-end faces MUST BOTH report 4.0 mm (never 3.333 mm!)
        //    with tight conservative upper bound.
        let c_a = make_box_mesh("ca", DVec3::new(-0.005, -0.005, -0.005), DVec3::new(0.005, 0.005, 0.005), false, 1);
        let c_b = make_box_mesh("cb", DVec3::new(0.001, -0.005, -0.005), DVec3::new(0.011, 0.005, 0.005), false, 1);
        let pen_2tri = meshes_penetration(&c_a, &c_b, 6e-5).expect("coplanar 10mm cubes overlap");
        assert!(
            (pen_2tri.measured_depth.unwrap() - 0.004).abs() < 5e-5,
            "2-tri cube must measure 4.0 mm, got {:?}",
            pen_2tri.measured_depth
        );
        assert!(
            pen_2tri.depth_upper_bound.unwrap() >= 0.004 - 1e-6
                && pen_2tri.depth_upper_bound.unwrap() <= 0.00405,
            "conservative upper bound must bracket 4.0 mm tightly: {:?}",
            pen_2tri.depth_upper_bound
        );
        assert!(!pen_2tri.truncated);

        // Flush touching coplanar cubes (centers 10 mm apart on X): must return None quickly!
        let c_flush = make_box_mesh("cflush", DVec3::new(0.005, -0.005, -0.005), DVec3::new(0.015, 0.005, 0.005), false, 1);
        assert!(meshes_penetration(&c_a, &c_flush, 6e-5).is_none());

        // 6. Codex M2A-1 repro #1: Subdivided 324+ tri convex 10 mm cubes (X=5 -> 4 mm) must NOT
        //    overflow SAT edge limit or fall back to non-monotonic 4mm surface distance!
        let sub_a = make_box_mesh("sub_a", DVec3::splat(-0.005), DVec3::splat(0.005), false, 6); // 432 tris
        let sub_b5 = make_box_mesh("sub_b5", DVec3::new(0.0, -0.005, -0.005), DVec3::new(0.010, 0.005, 0.005), false, 6);
        let sub_b4 = make_box_mesh("sub_b4", DVec3::new(-0.001, -0.005, -0.005), DVec3::new(0.009, 0.005, 0.005), false, 6);
        assert!(is_closed_watertight(&sub_a) && is_convex_closed(&sub_a));
        let ps5 = meshes_penetration(&sub_a, &sub_b5, 6e-5).unwrap();
        let ps4 = meshes_penetration(&sub_a, &sub_b4, 6e-5).unwrap();
        assert!((ps5.depth_upper_bound.unwrap() - 0.005).abs() < 2e-5, "subdiv X=5 must be 5mm, got {:?}", ps5.depth_upper_bound);
        assert!((ps4.depth_upper_bound.unwrap() - 0.006).abs() < 2e-5, "subdiv X=4 must be 6mm (monotonic!), got {:?}", ps4.depth_upper_bound);

        // Also exercise direct 3D GJK+EPA on two high-poly convex UV-spheres overlapping by 3mm!
        let make_sphere = |name: &str, center: DVec3, r: f64, rings: usize, segs: usize| -> TriMesh {
            let mut verts = Vec::new();
            let mut tris = Vec::new();
            verts.push(center + DVec3::new(0.0, r, 0.0)); // top pole 0
            for ir in 1..rings {
                let phi = std::f64::consts::PI * (ir as f64) / (rings as f64);
                let y = r * phi.cos();
                let rr = r * phi.sin();
                for is in 0..segs {
                    let th = 2.0 * std::f64::consts::PI * (is as f64) / (segs as f64);
                    verts.push(center + DVec3::new(rr * th.cos(), y, rr * th.sin()));
                }
            }
            let bot = verts.len();
            verts.push(center + DVec3::new(0.0, -r, 0.0));
            for is in 0..segs {
                let nxt = (is + 1) % segs;
                tris.push([0, 1 + nxt, 1 + is]);
                let last_ring = 1 + (rings - 2) * segs;
                tris.push([bot, last_ring + is, last_ring + nxt]);
            }
            for ir in 0..(rings - 2) {
                let r0 = 1 + ir * segs;
                let r1 = 1 + (ir + 1) * segs;
                for is in 0..segs {
                    let nxt = (is + 1) % segs;
                    tris.push([r0 + is, r0 + nxt, r1 + nxt]);
                    tris.push([r0 + is, r1 + nxt, r1 + is]);
                }
            }
            TriMesh::new(name.into(), name.into(), "m".into(), None, verts.clone(), vec![DVec3::Y; verts.len()], Vec::new(), tris)
        };
        let sp_a = make_sphere("spa", DVec3::ZERO, 0.005, 10, 16);
        let sp_b = make_sphere("spb", DVec3::new(0.004, 0.0, 0.0), 0.005, 10, 16); // overlap 6.0 mm (past 5mm radius!)
        assert!(is_closed_watertight(&sp_a));
        let p_sp = meshes_penetration(&sp_a, &sp_b, 6e-5).unwrap();
        assert!((p_sp.depth_upper_bound.unwrap() - 0.006).abs() < 2e-4, "curved convex spheres past-halfway overlap must be ~6mm via EPA, got {:?}", p_sp.depth_upper_bound);

        // 7. Codex M2A-1 repro #2: Cube A with a 0.5mm center recess on its remote -X face
        //    (closed non-convex!) vs Cube B moving X=5 -> 4 mm must report monotonic 5 -> 6 mm!
        let make_recessed_cube = |name: &str| -> TriMesh {
            let mut m = make_box_mesh(name, DVec3::splat(-0.005), DVec3::splat(0.005), false, 2);
            // Push the center vertex on the -X face inward by +0.5 mm (non-convex dimple on remote -X face).
            for v in &mut m.verts {
                if (v.x - (-0.005)).abs() < 1e-6 && v.y.abs() < 1e-6 && v.z.abs() < 1e-6 {
                    v.x += 0.0005;
                }
            }
            TriMesh::new(name.into(), name.into(), "m".into(), None, m.verts, m.normals, m.uvs, m.tris)
        };
        let rec_a = make_recessed_cube("rec_a");
        assert!(is_closed_watertight(&rec_a), "recessed cube must be strictly watertight closed");
        assert!(!is_convex_closed(&rec_a), "recessed cube must be classified non-convex");
        let pr5 = meshes_penetration(&rec_a, &c_x5, 6e-5).unwrap();
        let c_x4 = make_box_mesh("cx4", DVec3::new(-0.001, -0.005, -0.005), DVec3::new(0.009, 0.005, 0.005), false, 1);
        let pr4 = meshes_penetration(&rec_a, &c_x4, 6e-5).unwrap();
        assert!((pr5.depth_upper_bound.unwrap() - 0.005).abs() < 2e-5, "recessed X=5 must have hull UB 5mm, got {:?}", pr5.depth_upper_bound);
        assert!((pr4.depth_upper_bound.unwrap() - 0.006).abs() < 2e-5, "recessed X=4 must have hull UB 6mm (never 4mm!), got {:?}", pr4.depth_upper_bound);

        // 8. Codex M2A-1 repro #3: Doubled open 5-face shell (removed +Z face + duplicated reversed faces)
        //    MUST fail `is_closed_watertight` and report `both_closed=false`, `depth_upper_bound=None`!
        let mut open5_tris: Vec<[usize; 3]> = cube10
            .tris
            .iter()
            .copied()
            .filter(|&[i0, i1, i2]| {
                let avg_z = (cube10.verts[i0].z + cube10.verts[i1].z + cube10.verts[i2].z) / 3.0;
                avg_z < 0.0049
            })
            .collect();
        let rev_copy: Vec<[usize; 3]> = open5_tris.iter().map(|&[i0, i1, i2]| [i0, i2, i1]).collect();
        open5_tris.extend(rev_copy);
        let doubled_open = TriMesh::new(
            "doubled_open".into(),
            "doubled_open".into(),
            "m".into(),
            None,
            cube10.verts.clone(),
            cube10.normals.clone(),
            Vec::new(),
            open5_tris,
        );
        assert!(!is_closed_watertight(&doubled_open), "doubled open 5-face shell MUST NOT pass watertightness!");
        let c_off = make_box_mesh("coff", DVec3::new(0.0, -0.004, -0.004), DVec3::new(0.010, 0.006, 0.006), false, 1);
        let p_doubled = meshes_penetration(&doubled_open, &c_off, 6e-5).unwrap();
        assert!(!p_doubled.both_closed);
        assert_eq!(p_doubled.measured_depth, None);
        assert_eq!(p_doubled.depth_upper_bound, None);
        assert!(p_doubled.crossing_tris > 0);
    }
}
