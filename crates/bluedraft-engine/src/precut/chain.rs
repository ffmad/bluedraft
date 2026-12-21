//! Wave 6B Multi-Cut Chained Precut with Concave/Reentrant Simple-Loop Caps
//! and Recursive Exterior/Cut-Cap Provenance (`bluedraft.precut-chain.v1`).
//!
//! Guarantees:
//! - Supports 1..=7 sequential authored planar cuts (2..=8 watertight manifold pieces),
//!   preserving existing single-cut `precut()` unchanged.
//! - Extracts cut-plane boundary loops strictly from unbalanced clipped half-edges
//!   (ZERO angle sorting!), triangulating convex and concave/reentrant simple loops
//!   via 2D ear-clipping with exact 1-to-1 manifold edge pairing.
//! - Recursively preserves exterior triangle barycentrics `{triangle, barycentric}` AND
//!   previously created cap provenance `{cut_surface_id, uv_m}` across chained cuts.
//! - Verifies closed single-component manifoldness, balanced half-edges, positive volume,
//!   and normalized volume + first-moment conservation <= 1e-8 at every cut step.
//! - Fails closed on non-manifold inputs, open seams, inverted/degenerate triangles,
//!   coplanar faces, nested/uncapped holes, disconnected cut islands, bowties, or
//!   non-splitting planes.

use anyhow::{bail, ensure, Context, Result};
use glam::DVec3;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub const PRECUT_CHAIN_SCHEMA: &str = "bluedraft.precut-chain.v1";

const MAX_SOURCE_TRIANGLES: usize = 2048;
const MAX_SOURCE_VERTICES: usize = 6144;
const MAX_CUTS: usize = 7;
const MAX_OUTPUT_TRIANGLES: usize = 100_000;
const MAX_SELF_CROSSING_CANDIDATE_PAIRS: usize = 500_000;
const SELF_CROSSING_BVH_LEAF_SIZE: usize = 8;
const CONSERVATION_TOL: f64 = 1e-8;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CutSpec {
    id: String,
    part: String,
    negative: String,
    positive: String,
    point: [f64; 3],
    normal: [f64; 3],
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChainInput {
    #[serde(default)]
    op: Option<String>,
    positions: Vec<[f64; 3]>,
    indices: Vec<[usize; 3]>,
    root: String,
    cuts: Vec<CutSpec>,
}

#[derive(Debug, Clone)]
enum FaceOrigin {
    Exterior {
        triangle: usize,
        bary: [DVec3; 3],
    },
    CutCap {
        cut_surface_id: String,
        uv_m: [[f64; 2]; 3],
    },
}

#[derive(Debug, Clone)]
struct CornerData {
    vert_id: usize,
    bary: DVec3,
    uv: [f64; 2],
}

#[derive(Debug, Clone)]
struct LivePiece {
    id: String,
    faces: Vec<[usize; 3]>,
    origins: Vec<FaceOrigin>,
    volume_m3: f64,
    center_m: DVec3,
}

#[derive(Debug, Clone)]
struct InterfaceRecord {
    id: String,
    normal: [f64; 3],
    anchor_m: [f64; 3],
    area_m2: f64,
}

fn is_valid_id(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes.len() > 80 {
        return false;
    }
    if !bytes[0].is_ascii_alphabetic() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-')
}

/// Strict closed single-component watertight manifold audit (supports BOTH convex and
/// concave/reentrant solids!). Checks:
/// - non-degenerate triangles & finite coordinates
/// - unique directed half-edges (no non-manifold edge fans)
/// - balanced twin half-edges `(i, j) <-> (j, i)` (zero open seams)
/// - manifold vertex umbrellas (no bowtie/pinch vertices)
/// - single connected triangle component (rejects disconnected islands)
/// - strictly positive signed tetrahedral volume (outward winding)
fn audit_closed_manifold(points: &[DVec3], faces: &[[usize; 3]], eps: f64) -> Result<(DVec3, f64)> {
    ensure!(faces.len() >= 4, "empty or planar piece");
    let mut active = BTreeSet::new();
    let mut edges: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut vert_tris: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for (ti, &[i, j, k]) in faces.iter().enumerate() {
        ensure!(
            i < points.len() && j < points.len() && k < points.len(),
            "triangle vertex out of range"
        );
        ensure!(i != j && j != k && k != i, "degenerate triangle indices");
        active.insert(i);
        active.insert(j);
        active.insert(k);
        vert_tris.entry(i).or_default().push(ti);
        vert_tris.entry(j).or_default().push(ti);
        vert_tris.entry(k).or_default().push(ti);
        for e in [(i, j), (j, k), (k, i)] {
            ensure!(edges.insert(e, ti).is_none(), "non-manifold directed edge");
        }
    }
    ensure!(active.len() >= 4, "insufficient active vertices");

    // Every directed edge must have an exact twin (closed, zero open seams)
    for &(i, j) in edges.keys() {
        ensure!(edges.contains_key(&(j, i)), "open boundary seam detected");
    }

    // Single connected component across face adjacency
    let mut visited = vec![false; faces.len()];
    let mut q = VecDeque::new();
    visited[0] = true;
    q.push_back(0usize);
    let mut seen = 0usize;
    while let Some(ti) = q.pop_front() {
        seen += 1;
        let [i, j, k] = faces[ti];
        for (a, b) in [(i, j), (j, k), (k, i)] {
            if let Some(&nb) = edges.get(&(b, a)) {
                if !visited[nb] {
                    visited[nb] = true;
                    q.push_back(nb);
                }
            }
        }
    }
    ensure!(
        seen == faces.len(),
        "disconnected surface component ({seen} of {} faces reached)",
        faces.len()
    );

    // Check vertex manifoldness (every vertex's incident triangles form one connected fan)
    for (&v, tris) in &vert_tris {
        let mut fan_vis = BTreeSet::new();
        let mut fq = VecDeque::new();
        fan_vis.insert(tris[0]);
        fq.push_back(tris[0]);
        while let Some(ti) = fq.pop_front() {
            let [a, b, c] = faces[ti];
            for (u, w) in [(a, b), (b, c), (c, a)] {
                if u == v || w == v {
                    if let Some(&nb) = edges.get(&(w, u)) {
                        if fan_vis.insert(nb) {
                            fq.push_back(nb);
                        }
                    }
                }
            }
        }
        ensure!(
            fan_vis.len() == tris.len(),
            "non-manifold pinch vertex detected at vertex {v}"
        );
    }

    // Exact signed tetrahedral volume & first moment relative to active centroid
    let origin = active.iter().map(|&i| points[i]).sum::<DVec3>() / (active.len() as f64);
    let mut vol = 0.0f64;
    let mut moment = DVec3::ZERO;
    for &[i, j, k] in faces {
        let a = points[i] - origin;
        let b = points[j] - origin;
        let c = points[k] - origin;
        let cross = (b - a).cross(c - a);
        ensure!(
            cross.length() > eps * eps,
            "degenerate zero-area triangle"
        );
        let dv = cross.dot(a) / 6.0;
        vol += dv;
        moment += dv * (a + b + c) * 0.25;
    }
    ensure!(
        vol.is_finite() && vol > eps.powi(3),
        "inverted or zero-volume mesh (signed volume={vol:.3e})"
    );
    audit_no_3d_self_crossing_with_budget(points, faces, eps, MAX_SELF_CROSSING_CANDIDATE_PAIRS)?;
    Ok((origin + moment / vol, vol))
}

#[derive(Clone, Copy)]
struct TriAabb3 {
    min: DVec3,
    max: DVec3,
    centroid: DVec3,
}

impl TriAabb3 {
    fn from_tri(a: DVec3, b: DVec3, c: DVec3) -> Self {
        let min = a.min(b).min(c);
        let max = a.max(b).max(c);
        Self {
            min,
            max,
            centroid: (a + b + c) / 3.0,
        }
    }

    fn union(&self, other: &Self) -> Self {
        let min = self.min.min(other.min);
        let max = self.max.max(other.max);
        Self {
            min,
            max,
            centroid: 0.5 * (min + max),
        }
    }

    fn overlaps(&self, other: &Self, pad: f64) -> bool {
        self.min.x <= other.max.x + pad
            && self.max.x + pad >= other.min.x
            && self.min.y <= other.max.y + pad
            && self.max.y + pad >= other.min.y
            && self.min.z <= other.max.z + pad
            && self.max.z + pad >= other.min.z
    }
}

struct ScBvhNode {
    bounds: TriAabb3,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

fn build_sc_bvh(aabbs: &[TriAabb3]) -> (Vec<ScBvhNode>, Vec<usize>) {
    let mut order: Vec<usize> = (0..aabbs.len()).collect();
    let mut nodes: Vec<ScBvhNode> = Vec::with_capacity(order.len().max(1) * 2);
    if order.is_empty() {
        return (nodes, order);
    }

    fn rec(order: &mut [usize], offset: usize, aabbs: &[TriAabb3], nodes: &mut Vec<ScBvhNode>) -> usize {
        let mut bounds = aabbs[order[0]];
        let mut cmin = bounds.centroid;
        let mut cmax = bounds.centroid;
        for &ti in &order[1..] {
            let b = aabbs[ti];
            bounds = bounds.union(&b);
            cmin = cmin.min(b.centroid);
            cmax = cmax.max(b.centroid);
        }
        let idx = nodes.len();
        nodes.push(ScBvhNode {
            bounds,
            left: 0,
            right: 0,
            start: offset,
            count: order.len(),
        });
        if order.len() <= SELF_CROSSING_BVH_LEAF_SIZE {
            return idx;
        }
        let ext = cmax - cmin;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        if ext[axis] <= 1e-12 {
            return idx;
        }
        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |&a, &b| {
            aabbs[a].centroid[axis].total_cmp(&aabbs[b].centroid[axis])
        });
        let left = rec(&mut order[..mid], offset, aabbs, nodes);
        let right = rec(&mut order[mid..], offset + mid, aabbs, nodes);
        nodes[idx].left = left;
        nodes[idx].right = right;
        nodes[idx].count = 0;
        idx
    }

    rec(&mut order, 0, aabbs, &mut nodes);
    (nodes, order)
}

fn coplanar_tri_tri_3d(n: DVec3, a0: DVec3, a1: DVec3, a2: DVec3, b0: DVec3, b1: DVec3, b2: DVec3, eps: f64) -> bool {
    let an = n.abs();
    let (ax, ay) = if an.x >= an.y && an.x >= an.z {
        (1, 2)
    } else if an.y >= an.z {
        (0, 2)
    } else {
        (0, 1)
    };
    let proj = |p: DVec3| [p[ax], p[ay]];
    let pa = [proj(a0), proj(a1), proj(a2)];
    let pb = [proj(b0), proj(b1), proj(b2)];
    let eps2 = (eps * eps).max(1e-18);
    for i in 0..3 {
        let a_s = pa[i];
        let a_e = pa[(i + 1) % 3];
        for j in 0..3 {
            if seg_intersect_strict_or_touch(a_s, a_e, pb[j], pb[(j + 1) % 3], eps2) {
                return true;
            }
        }
    }
    let in_tri = |p: [f64; 2], t: [[f64; 2]; 3]| {
        let d1 = cross_2d(t[0], t[1], p);
        let d2 = cross_2d(t[1], t[2], p);
        let d3 = cross_2d(t[2], t[0], p);
        (d1 >= -eps2 && d2 >= -eps2 && d3 >= -eps2) || (d1 <= eps2 && d2 <= eps2 && d3 <= eps2)
    };
    in_tri(pa[0], pb) || in_tri(pb[0], pa)
}

fn moller_interval(p0: f64, p1: f64, p2: f64, d0: f64, d1: f64, d2: f64) -> Option<(f64, f64)> {
    let split = |v_same0: f64, v_same1: f64, v_opp: f64, d_same0: f64, d_same1: f64, d_opp: f64| {
        let t0 = v_same0 + (v_opp - v_same0) * (d_same0 / (d_same0 - d_opp));
        let t1 = v_same1 + (v_opp - v_same1) * (d_same1 / (d_same1 - d_opp));
        if t0 <= t1 { (t0, t1) } else { (t1, t0) }
    };
    let s0 = d0 > 0.0;
    let s1 = d1 > 0.0;
    let s2 = d2 > 0.0;
    if d0 == 0.0 && d1 == 0.0 {
        return Some((p0.min(p1), p0.max(p1)));
    }
    if d1 == 0.0 && d2 == 0.0 {
        return Some((p1.min(p2), p1.max(p2)));
    }
    if d2 == 0.0 && d0 == 0.0 {
        return Some((p2.min(p0), p2.max(p0)));
    }
    if d0 == 0.0 {
        if (d1 > 0.0) != (d2 > 0.0) {
            let t = p1 + (p2 - p1) * (d1 / (d1 - d2));
            return Some((p0.min(t), p0.max(t)));
        }
        return Some((p0, p0));
    }
    if d1 == 0.0 {
        if (d2 > 0.0) != (d0 > 0.0) {
            let t = p2 + (p0 - p2) * (d2 / (d2 - d0));
            return Some((p1.min(t), p1.max(t)));
        }
        return Some((p1, p1));
    }
    if d2 == 0.0 {
        if (d0 > 0.0) != (d1 > 0.0) {
            let t = p0 + (p1 - p0) * (d0 / (d0 - d1));
            return Some((p2.min(t), p2.max(t)));
        }
        return Some((p2, p2));
    }
    if s0 == s1 && s1 != s2 {
        Some(split(p0, p1, p2, d0, d1, d2))
    } else if s1 == s2 && s2 != s0 {
        Some(split(p1, p2, p0, d1, d2, d0))
    } else if s2 == s0 && s0 != s1 {
        Some(split(p2, p0, p1, d2, d0, d1))
    } else {
        None
    }
}

/// Exact Möller 3D triangle-triangle intersection test for vertex-disjoint triangles.
fn disjoint_tri_tri_intersect(
    a0: DVec3,
    a1: DVec3,
    a2: DVec3,
    b0: DVec3,
    b1: DVec3,
    b2: DVec3,
    eps: f64,
) -> bool {
    let n1 = (a1 - a0).cross(a2 - a0);
    let n1_len = n1.length();
    if n1_len <= 1e-18 {
        return false;
    }
    let n1_u = n1 / n1_len;
    let snap = |d: f64| if d.abs() <= eps { 0.0 } else { d };
    let db0 = snap(n1_u.dot(b0 - a0));
    let db1 = snap(n1_u.dot(b1 - a0));
    let db2 = snap(n1_u.dot(b2 - a0));
    if (db0 > 0.0 && db1 > 0.0 && db2 > 0.0) || (db0 < 0.0 && db1 < 0.0 && db2 < 0.0) {
        return false;
    }

    let n2 = (b1 - b0).cross(b2 - b0);
    let n2_len = n2.length();
    if n2_len <= 1e-18 {
        return false;
    }
    let n2_u = n2 / n2_len;
    if db0 == 0.0 && db1 == 0.0 && db2 == 0.0 {
        return coplanar_tri_tri_3d(n1_u, a0, a1, a2, b0, b1, b2, eps);
    }

    let da0 = snap(n2_u.dot(a0 - b0));
    let da1 = snap(n2_u.dot(a1 - b0));
    let da2 = snap(n2_u.dot(a2 - b0));
    if (da0 > 0.0 && da1 > 0.0 && da2 > 0.0) || (da0 < 0.0 && da1 < 0.0 && da2 < 0.0) {
        return false;
    }

    let line_dir = n1_u.cross(n2_u);
    if line_dir.length_squared() <= 1e-18 {
        return coplanar_tri_tri_3d(n1_u, a0, a1, a2, b0, b1, b2, eps);
    }
    let ad = line_dir.abs();
    let proj = |p: DVec3| {
        if ad.x >= ad.y && ad.x >= ad.z {
            p.x
        } else if ad.y >= ad.z {
            p.y
        } else {
            p.z
        }
    };
    let Some((ia0, ia1)) = moller_interval(proj(a0), proj(a1), proj(a2), da0, da1, da2) else {
        return false;
    };
    let Some((ib0, ib1)) = moller_interval(proj(b0), proj(b1), proj(b2), db0, db1, db2) else {
        return false;
    };
    ia0 <= ib1 + eps && ib0 <= ia1 + eps
}

/// Exact Möller-Trumbore segment-vs-triangle piercing test (strict interior along segment `t in (eps, 1-eps)`).
fn segment_pierces_triangle(seg0: DVec3, seg1: DVec3, t0: DVec3, t1: DVec3, t2: DVec3, eps: f64) -> bool {
    let dir = seg1 - seg0;
    let e1 = t1 - t0;
    let e2 = t2 - t0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() <= 1e-15 {
        return false;
    }
    let f = 1.0 / a;
    let s = seg0 - t0;
    let u = f * s.dot(h);
    if u < -eps || u > 1.0 + eps {
        return false;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -eps || u + v > 1.0 + eps {
        return false;
    }
    let t = f * e2.dot(q);
    t > eps && t < 1.0 - eps
}

/// Bounded broad-phase AABB-BVH + exact 3-case (disjoint / 1-shared-vertex / shared-edge foldback)
/// 3D geometric self-crossing audit. Fails closed on ANY proved 3D self-intersection (`self_crossing_3d:`)
/// or when candidate pairs exceed the bounded broad-phase budget (`self_crossing_unknown:`).
fn audit_no_3d_self_crossing_with_budget(
    points: &[DVec3],
    faces: &[[usize; 3]],
    eps: f64,
    max_candidate_pairs: usize,
) -> Result<usize> {
    if faces.len() < 4 {
        return Ok(0);
    }
    let aabbs: Vec<TriAabb3> = faces
        .iter()
        .map(|&[i, j, k]| TriAabb3::from_tri(points[i], points[j], points[k]))
        .collect();
    let (nodes, order) = build_sc_bvh(&aabbs);
    if nodes.is_empty() {
        return Ok(0);
    }

    let pad = eps.max(1e-9);
    let mut candidate_pairs = 0usize;
    let mut stack: Vec<usize> = Vec::with_capacity(64);

    for ti in 0..faces.len() {
        let f_i = faces[ti];
        let aabb_i = aabbs[ti];
        stack.clear();
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &nodes[ni];
            if !aabb_i.overlaps(&node.bounds, pad) {
                continue;
            }
            if node.count > 0 {
                for &tj in &order[node.start..(node.start + node.count)] {
                    if tj <= ti {
                        continue;
                    }
                    if !aabb_i.overlaps(&aabbs[tj], pad) {
                        continue;
                    }
                    candidate_pairs += 1;
                    ensure!(
                        candidate_pairs <= max_candidate_pairs,
                        "self_crossing_unknown: bounded broad-phase candidate budget ({max_candidate_pairs}) exceeded on {} triangles (ambiguous_topology)",
                        faces.len()
                    );
                    let f_j = faces[tj];
                    let mut shared = [0usize; 3];
                    let mut n_shared = 0usize;
                    for &vi in &f_i {
                        if f_j.contains(&vi) {
                            shared[n_shared] = vi;
                            n_shared += 1;
                        }
                    }
                    let [a0, a1, a2] = [points[f_i[0]], points[f_i[1]], points[f_i[2]]];
                    let [b0, b1, b2] = [points[f_j[0]], points[f_j[1]], points[f_j[2]]];

                    match n_shared {
                        0 => {
                            ensure!(
                                !disjoint_tri_tri_intersect(a0, a1, a2, b0, b1, b2, eps),
                                "self_crossing_3d: non-adjacent triangles {ti} and {tj} intersect in 3D"
                            );
                        }
                        1 => {
                            let sv = shared[0];
                            let opp_i: Vec<usize> = f_i.into_iter().filter(|&v| v != sv).collect();
                            let opp_j: Vec<usize> = f_j.into_iter().filter(|&v| v != sv).collect();
                            if opp_i.len() == 2 && opp_j.len() == 2 {
                                let pierce = segment_pierces_triangle(
                                    points[opp_i[0]],
                                    points[opp_i[1]],
                                    b0,
                                    b1,
                                    b2,
                                    1e-7,
                                ) || segment_pierces_triangle(
                                    points[opp_j[0]],
                                    points[opp_j[1]],
                                    a0,
                                    a1,
                                    a2,
                                    1e-7,
                                );
                                ensure!(
                                    !pierce,
                                    "self_crossing_3d: triangles {ti} and {tj} sharing vertex {sv} pierce each other in 3D"
                                );
                            }
                        }
                        2 => {
                            // Shared edge: reject 180-deg foldback where opposite vertices lie on the same side of the edge
                            let n_a = (a1 - a0).cross(a2 - a0).normalize_or_zero();
                            let n_b = (b1 - b0).cross(b2 - b0).normalize_or_zero();
                            if n_a.dot(n_b) < -1.0 + 1e-6 {
                                let u = points[shared[0]];
                                let v = points[shared[1]];
                                let e_dir = (v - u).normalize_or_zero();
                                let free_a = f_i.into_iter().find(|&x| x != shared[0] && x != shared[1]);
                                let free_b = f_j.into_iter().find(|&x| x != shared[0] && x != shared[1]);
                                if let (Some(fa), Some(fb)) = (free_a, free_b) {
                                    let pa = (points[fa] - u) - e_dir * (points[fa] - u).dot(e_dir);
                                    let pb = (points[fb] - u) - e_dir * (points[fb] - u).dot(e_dir);
                                    ensure!(
                                        pa.dot(pb) <= 0.0,
                                        "self_crossing_3d: adjacent triangles {ti} and {tj} fold back 180 deg onto each other"
                                    );
                                }
                            }
                        }
                        _ => {
                            bail!("self_crossing_3d: duplicate/coincident triangles {ti} and {tj}");
                        }
                    }
                }
            } else {
                stack.push(node.left);
                stack.push(node.right);
            }
        }
    }
    Ok(candidate_pairs)
}

fn cross_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn seg_intersect_strict_or_touch(a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2], eps2: f64) -> bool {
    let o1 = cross_2d(a0, a1, b0);
    let o2 = cross_2d(a0, a1, b1);
    let o3 = cross_2d(b0, b1, a0);
    let o4 = cross_2d(b0, b1, a1);
    if (o1 > eps2 && o2 < -eps2 || o1 < -eps2 && o2 > eps2)
        && (o3 > eps2 && o4 < -eps2 || o3 < -eps2 && o4 > eps2)
    {
        return true;
    }
    let on_seg = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| -> bool {
        let pad = eps2.sqrt();
        r[0] >= p[0].min(q[0]) - pad
            && r[0] <= p[0].max(q[0]) + pad
            && r[1] >= p[1].min(q[1]) - pad
            && r[1] <= p[1].max(q[1]) + pad
    };
    if o1.abs() <= eps2 && on_seg(a0, a1, b0) {
        return true;
    }
    if o2.abs() <= eps2 && on_seg(a0, a1, b1) {
        return true;
    }
    if o3.abs() <= eps2 && on_seg(b0, b1, a0) {
        return true;
    }
    if o4.abs() <= eps2 && on_seg(b0, b1, a1) {
        return true;
    }
    false
}

fn point_in_or_on_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2], eps2: f64) -> bool {
    let d1 = cross_2d(a, b, p);
    let d2 = cross_2d(b, c, p);
    let d3 = cross_2d(c, a, p);
    d1 >= -eps2 && d2 >= -eps2 && d3 >= -eps2
}

fn polygon_area_and_centroid_2d(poly: &[[f64; 2]]) -> (f64, [f64; 2]) {
    let n = poly.len();
    let mut twice_area = 0.0f64;
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    for i in 0..n {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % n];
        let cr = p0[0] * p1[1] - p1[0] * p0[1];
        twice_area += cr;
        cx += (p0[0] + p1[0]) * cr;
        cy += (p0[1] + p1[1]) * cr;
    }
    let area = 0.5 * twice_area;
    if area.abs() > 1e-18 {
        (area, [cx / (3.0 * twice_area), cy / (3.0 * twice_area)])
    } else {
        (0.0, [0.0, 0.0])
    }
}

/// Exact 2D ear-clipping triangulation of a simple CCW polygon (convex OR arbitrarily concave/reentrant).
/// Preserves ALL boundary vertices (including collinear vertices on straight edges) with ZERO Steiner points
/// so every boundary half-edge matches the clipped 3D shell 1-to-1!
fn ear_clip_simple_ccw(loop_verts: &[usize], poly_2d: &[[f64; 2]], eps: f64) -> Result<Vec<[usize; 3]>> {
    let n = loop_verts.len();
    ensure!(n >= 3, "polygon needs >= 3 vertices");
    let eps2 = (eps * eps).max(1e-18);

    // Verify strict simplicity (no non-adjacent edge self-intersections)
    for i in 0..n {
        let i_next = (i + 1) % n;
        for j in (i + 2)..n {
            let j_next = (j + 1) % n;
            if i == 0 && j_next == 0 {
                continue;
            }
            if seg_intersect_strict_or_touch(poly_2d[i], poly_2d[i_next], poly_2d[j], poly_2d[j_next], eps2) {
                bail!("self-intersecting or pinched cut cross-section loop");
            }
        }
    }

    let mut rem: Vec<usize> = (0..n).collect();
    let mut tris: Vec<[usize; 3]> = Vec::with_capacity(n - 2);

    while rem.len() > 3 {
        let m = rem.len();
        let mut best_idx: Option<usize> = None;
        let mut best_score = f64::NEG_INFINITY;

        for k in 0..m {
            let ip = rem[(k + m - 1) % m];
            let ic = rem[k];
            let inx = rem[(k + 1) % m];
            let a = poly_2d[ip];
            let b = poly_2d[ic];
            let c = poly_2d[inx];
            let area2 = cross_2d(a, b, c);
            if area2 <= eps2 {
                // Reflex or collinear corner — cannot clip yet
                continue;
            }
            // Check no other remaining polygon vertex lies inside or on the closed triangle (a, b, c)
            let mut contains_other = false;
            for &io in &rem {
                if io == ip || io == ic || io == inx {
                    continue;
                }
                if point_in_or_on_tri_2d(poly_2d[io], a, b, c, eps2) {
                    contains_other = true;
                    break;
                }
            }
            if contains_other {
                continue;
            }
            // Prefer well-shaped ears (high area / perimeter^2 quality score)
            let l0 = (b[0] - a[0]).hypot(b[1] - a[1]);
            let l1 = (c[0] - b[0]).hypot(c[1] - b[1]);
            let l2 = (a[0] - c[0]).hypot(a[1] - c[1]);
            let denom = (l0 * l0 + l1 * l1 + l2 * l2).max(1e-18);
            let quality = area2 / denom;
            if quality > best_score {
                best_score = quality;
                best_idx = Some(k);
            }
        }

        let Some(k) = best_idx else {
            bail!("ambiguous or degenerate cut cap triangulation (no valid ear)");
        };
        let ip = rem[(k + m - 1) % m];
        let ic = rem[k];
        let inx = rem[(k + 1) % m];
        tris.push([loop_verts[ip], loop_verts[ic], loop_verts[inx]]);
        rem.remove(k);
    }

    let a = poly_2d[rem[0]];
    let b = poly_2d[rem[1]];
    let c = poly_2d[rem[2]];
    let final_area2 = cross_2d(a, b, c);
    ensure!(final_area2 > eps2, "degenerate terminal ear triangle in cut cap");
    tris.push([loop_verts[rem[0]], loop_verts[rem[1]], loop_verts[rem[2]]]);
    Ok(tris)
}

fn split_piece_by_plane(
    piece: &LivePiece,
    cut: &CutSpec,
    points: &mut Vec<DVec3>,
    eps: f64,
    scale: f64,
) -> Result<(LivePiece, LivePiece, InterfaceRecord)> {
    let normal = DVec3::from_array(cut.normal)
        .try_normalize()
        .context("bad cut plane normal")?;
    let point = DVec3::from_array(cut.point);
    ensure!(
        point.is_finite() && point.abs().max_element() <= 1e5,
        "cut '{}' has invalid point",
        cut.id
    );

    // Collect active vertices of this piece and compute snapped plane distances
    let mut active_verts = BTreeSet::new();
    for &[a, b, c] in &piece.faces {
        active_verts.insert(a);
        active_verts.insert(b);
        active_verts.insert(c);
    }
    let mut dists: BTreeMap<usize, f64> = BTreeMap::new();
    let mut has_neg = false;
    let mut has_pos = false;
    for &v in &active_verts {
        let d_raw = normal.dot(points[v] - point);
        let d = if d_raw.abs() <= eps { 0.0 } else { d_raw };
        if d < 0.0 {
            has_neg = true;
        } else if d > 0.0 {
            has_pos = true;
        }
        dists.insert(v, d);
    }
    ensure!(
        has_neg && has_pos,
        "cut '{}' plane does not strictly split part '{}'",
        cut.id,
        piece.id
    );

    let mut split_edge_cache: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut neg_faces: Vec<[usize; 3]> = Vec::new();
    let mut neg_origins: Vec<FaceOrigin> = Vec::new();
    let mut pos_faces: Vec<[usize; 3]> = Vec::new();
    let mut pos_origins: Vec<FaceOrigin> = Vec::new();

    for (fi, &f) in piece.faces.iter().enumerate() {
        let orig = &piece.origins[fi];
        let sd = [dists[&f[0]], dists[&f[1]], dists[&f[2]]];
        ensure!(
            !(sd[0] == 0.0 && sd[1] == 0.0 && sd[2] == 0.0),
            "cut '{}' plane is coplanar with an existing face on part '{}'",
            cut.id,
            piece.id
        );

        let corners: [CornerData; 3] = match orig {
            FaceOrigin::Exterior { bary, .. } => [
                CornerData { vert_id: f[0], bary: bary[0], uv: [0.0, 0.0] },
                CornerData { vert_id: f[1], bary: bary[1], uv: [0.0, 0.0] },
                CornerData { vert_id: f[2], bary: bary[2], uv: [0.0, 0.0] },
            ],
            FaceOrigin::CutCap { uv_m, .. } => [
                CornerData { vert_id: f[0], bary: DVec3::ZERO, uv: uv_m[0] },
                CornerData { vert_id: f[1], bary: DVec3::ZERO, uv: uv_m[1] },
                CornerData { vert_id: f[2], bary: DVec3::ZERO, uv: uv_m[2] },
            ],
        };

        let mut neg_ring: Vec<CornerData> = Vec::with_capacity(4);
        let mut pos_ring: Vec<CornerData> = Vec::with_capacity(4);

        for j in 0..3 {
            let k = (j + 1) % 3;
            let a = &corners[j];
            let b = &corners[k];
            let sa = sd[j];
            let sb = sd[k];
            if sa <= 0.0 {
                neg_ring.push(a.clone());
            }
            if sa >= 0.0 {
                pos_ring.push(a.clone());
            }
            if sa * sb < 0.0 {
                let (lo_v, hi_v, s_lo, s_hi) = if a.vert_id < b.vert_id {
                    (a.vert_id, b.vert_id, sa, sb)
                } else {
                    (b.vert_id, a.vert_id, sb, sa)
                };
                // Symmetrically computed welded 3D vertex for edge (lo_v, hi_v)
                let ix = *split_edge_cache.entry((lo_v, hi_v)).or_insert_with(|| {
                    let frac_sym = s_lo / (s_lo - s_hi);
                    let p_raw = points[lo_v].lerp(points[hi_v], frac_sym);
                    // Project onto exact cut plane to keep zero accumulated drift across chained cuts
                    let p_exact = p_raw - normal * normal.dot(p_raw - point);
                    points.push(p_exact);
                    points.len() - 1
                });
                let frac = sa / (sa - sb);
                let mid = CornerData {
                    vert_id: ix,
                    bary: a.bary.lerp(b.bary, frac),
                    uv: [
                        a.uv[0] + (b.uv[0] - a.uv[0]) * frac,
                        a.uv[1] + (b.uv[1] - a.uv[1]) * frac,
                    ],
                };
                neg_ring.push(mid.clone());
                pos_ring.push(mid);
            }
        }

        let push_ring = |ring: &[CornerData], out_f: &mut Vec<[usize; 3]>, out_o: &mut Vec<FaceOrigin>| {
            if ring.len() < 3 {
                return;
            }
            for j in 2..ring.len() {
                let tri_c = [&ring[0], &ring[j - 1], &ring[j]];
                let ids = [tri_c[0].vert_id, tri_c[1].vert_id, tri_c[2].vert_id];
                if ids[0] == ids[1] || ids[1] == ids[2] || ids[2] == ids[0] {
                    continue;
                }
                let area2 = (points[ids[1]] - points[ids[0]])
                    .cross(points[ids[2]] - points[ids[0]])
                    .length();
                if area2 <= eps * eps {
                    continue;
                }
                out_f.push(ids);
                match orig {
                    FaceOrigin::Exterior { triangle, .. } => out_o.push(FaceOrigin::Exterior {
                        triangle: *triangle,
                        bary: [tri_c[0].bary, tri_c[1].bary, tri_c[2].bary],
                    }),
                    FaceOrigin::CutCap { cut_surface_id, .. } => out_o.push(FaceOrigin::CutCap {
                        cut_surface_id: cut_surface_id.clone(),
                        uv_m: [tri_c[0].uv, tri_c[1].uv, tri_c[2].uv],
                    }),
                }
            }
        };

        push_ring(&neg_ring, &mut neg_faces, &mut neg_origins);
        push_ring(&pos_ring, &mut pos_faces, &mut pos_origins);
    }

    ensure!(
        !neg_faces.is_empty() && !pos_faces.is_empty(),
        "cut '{}' produced empty side",
        cut.id
    );

    // Extract exact directed open boundary half-edges from negative half-space shell (ZERO angle sort!)
    let mut neg_edges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &[a, b, c] in &neg_faces {
        for e in [(a, b), (b, c), (c, a)] {
            ensure!(
                neg_edges.insert(e),
                "cut '{}' produced duplicate directed half-edge on negative shell",
                cut.id
            );
        }
    }

    // Every open boundary edge (u -> v) on negative shell requires cap edge (v -> u)
    let mut out_adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut in_deg: BTreeMap<usize, usize> = BTreeMap::new();
    for &(u, v) in &neg_edges {
        if !neg_edges.contains(&(v, u)) {
            // Confirm boundary vertices lie strictly on cut plane
            ensure!(
                normal.dot(points[u] - point).abs() <= eps * 100.0
                    && normal.dot(points[v] - point).abs() <= eps * 100.0,
                "cut '{}' exposed non-planar open seam",
                cut.id
            );
            out_adj.entry(v).or_default().push(u);
            *in_deg.entry(u).or_insert(0) += 1;
            in_deg.entry(v).or_insert(0);
        }
    }
    ensure!(
        out_adj.len() >= 3,
        "cut '{}' produced degenerate cut boundary (< 3 vertices)",
        cut.id
    );

    // Enforce strict 1-manifold closed loop topology (no bowties/pinches/open chains)
    for (&v, outs) in &out_adj {
        let ind = in_deg.get(&v).copied().unwrap_or(0);
        ensure!(
            outs.len() == 1 && ind == 1,
            "cut '{}' produced ambiguous/non-manifold cut loop at vertex {v} (in={ind}, out={})",
            cut.id,
            outs.len()
        );
    }

    // Trace all closed boundary loops
    let mut visited_loop_v = BTreeSet::new();
    let mut loops: Vec<Vec<usize>> = Vec::new();
    for &start in out_adj.keys() {
        if visited_loop_v.contains(&start) {
            continue;
        }
        let mut cyc = Vec::new();
        let mut cur = start;
        loop {
            ensure!(visited_loop_v.insert(cur), "cut loop cycle error");
            cyc.push(cur);
            cur = out_adj[&cur][0];
            if cur == start {
                break;
            }
            ensure!(cyc.len() <= out_adj.len(), "cut loop runaway");
        }
        loops.push(cyc);
    }
    ensure!(
        loops.len() == 1,
        "cut '{}' produced {} loops (nested holes or disconnected cut islands are rejected)",
        cut.id,
        loops.len()
    );
    let cap_loop = &loops[0];

    // Orthonormal right-handed 2D plane frame (u x v_ax == +normal)
    let u_axis = normal.any_orthonormal_vector();
    let v_axis = normal.cross(u_axis);
    let raw_2d: Vec<[f64; 2]> = cap_loop
        .iter()
        .map(|&vi| {
            let d = points[vi] - point;
            [d.dot(u_axis), d.dot(v_axis)]
        })
        .collect();
    let (area_m2, centroid_2d) = polygon_area_and_centroid_2d(&raw_2d);
    ensure!(
        area_m2 > eps * eps,
        "cut '{}' cross-section has non-positive or degenerate area ({area_m2:.3e})",
        cut.id
    );
    let anchor_m = point + u_axis * centroid_2d[0] + v_axis * centroid_2d[1];

    // Shift 2D coordinates to exact cap centroid for clean metre UVs
    let cap_uv_2d: Vec<[f64; 2]> = raw_2d
        .iter()
        .map(|&[x, y]| [x - centroid_2d[0], y - centroid_2d[1]])
        .collect();
    let uv_of: BTreeMap<usize, [f64; 2]> = cap_loop
        .iter()
        .copied()
        .zip(cap_uv_2d.iter().copied())
        .collect();

    // Triangulate simple CCW loop (convex OR concave/reentrant!) via exact 2D ear-clipping
    let cap_tris = ear_clip_simple_ccw(cap_loop, &cap_uv_2d, eps)?;

    for &[a, b, c] in &cap_tris {
        // Negative half-space cap has outward normal +normal: [a, b, c]
        neg_faces.push([a, b, c]);
        neg_origins.push(FaceOrigin::CutCap {
            cut_surface_id: cut.id.clone(),
            uv_m: [uv_of[&a], uv_of[&b], uv_of[&c]],
        });
        // Positive half-space cap has outward normal -normal: [a, c, b]
        pos_faces.push([a, c, b]);
        pos_origins.push(FaceOrigin::CutCap {
            cut_surface_id: cut.id.clone(),
            uv_m: [uv_of[&a], uv_of[&c], uv_of[&b]],
        });
    }

    // Strict watertight closed manifold + conservation audit on BOTH halves!
    let (c_neg, v_neg) = audit_closed_manifold(points, &neg_faces, eps)
        .with_context(|| format!("negative piece '{}' failed manifold audit", cut.negative))?;
    let (c_pos, v_pos) = audit_closed_manifold(points, &pos_faces, eps)
        .with_context(|| format!("positive piece '{}' failed manifold audit", cut.positive))?;

    let vol_err = (v_neg + v_pos - piece.volume_m3).abs() / piece.volume_m3.max(1e-18);
    let mom_err = ((c_neg - piece.center_m) * v_neg + (c_pos - piece.center_m) * v_pos).length()
        / (piece.volume_m3 * scale).max(1e-18);
    ensure!(
        vol_err <= CONSERVATION_TOL && mom_err <= CONSERVATION_TOL,
        "cut '{}' failed conservation (vol_err={vol_err:.3e}, mom_err={mom_err:.3e})",
        cut.id
    );

    let neg_piece = LivePiece {
        id: cut.negative.clone(),
        faces: neg_faces,
        origins: neg_origins,
        volume_m3: v_neg,
        center_m: c_neg,
    };
    let pos_piece = LivePiece {
        id: cut.positive.clone(),
        faces: pos_faces,
        origins: pos_origins,
        volume_m3: v_pos,
        center_m: c_pos,
    };
    let iface = InterfaceRecord {
        id: cut.id.clone(),
        normal: normal.to_array(),
        anchor_m: anchor_m.to_array(),
        area_m2,
    };
    Ok((neg_piece, pos_piece, iface))
}

fn pack_piece(
    piece: &LivePiece,
    points: &[DVec3],
    orig_positions: &[DVec3],
    orig_indices: &[[usize; 3]],
    cut_planes: &BTreeMap<String, (DVec3, DVec3)>,
    scale: f64,
) -> Result<Value> {
    let mut id_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut out_pos: Vec<[f64; 3]> = Vec::new();
    let mut out_faces: Vec<[usize; 3]> = Vec::with_capacity(piece.faces.len());
    let mut out_origins: Vec<Value> = Vec::with_capacity(piece.origins.len());
    let check_tol = (scale * 1e-7).max(1e-9);

    for (fi, &f) in piece.faces.iter().enumerate() {
        let orig = &piece.origins[fi];
        // Verify provenance invariant: exterior points interpolate original triangle; cap points lie on cut plane
        match orig {
            FaceOrigin::Exterior { triangle, bary } => {
                let ot = orig_indices[*triangle];
                let o_pts = [orig_positions[ot[0]], orig_positions[ot[1]], orig_positions[ot[2]]];
                for c in 0..3 {
                    let interp = o_pts[0] * bary[c].x + o_pts[1] * bary[c].y + o_pts[2] * bary[c].z;
                    ensure!(
                        (interp - points[f[c]]).length() <= check_tol,
                        "exterior barycentric interpolation mismatch on piece '{}'",
                        piece.id
                    );
                }
                out_origins.push(json!({
                    "triangle": triangle,
                    "barycentric": [bary[0].to_array(), bary[1].to_array(), bary[2].to_array()],
                }));
            }
            FaceOrigin::CutCap { cut_surface_id, uv_m } => {
                let (cp_pt, cp_n) = cut_planes
                    .get(cut_surface_id)
                    .context("missing cut surface plane")?;
                for c in 0..3 {
                    ensure!(
                        cp_n.dot(points[f[c]] - *cp_pt).abs() <= check_tol,
                        "cut cap vertex drifted off cut plane '{}' on piece '{}'",
                        cut_surface_id,
                        piece.id
                    );
                }
                out_origins.push(json!({
                    "cut_surface_id": cut_surface_id,
                    "uv_m": uv_m,
                }));
            }
        }

        let mapped = f.map(|vi| {
            *id_map.entry(vi).or_insert_with(|| {
                out_pos.push(points[vi].to_array());
                out_pos.len() - 1
            })
        });
        out_faces.push(mapped);
    }

    Ok(json!({
        "id": piece.id,
        "positions": out_pos,
        "indices": out_faces,
        "origins": out_origins,
        "volume_m3": piece.volume_m3,
        "center_m": piece.center_m.to_array(),
    }))
}

/// Multi-cut chained precut (`bluedraft.precut-chain.v1`).
/// Replaces one live part per cut across 1..=7 authored planes, supporting convex AND
/// concave/reentrant single simple loops while preserving recursive UV & cut-cap provenance.
pub fn precut_chain(input: &Value) -> Result<Value> {
    let req: ChainInput =
        serde_json::from_value(input.clone()).context("invalid precut_chain request")?;
    if let Some(op) = req.op.as_deref() {
        ensure!(op == "precut_chain", "unexpected op '{op}', expected 'precut_chain'");
    }
    ensure!(is_valid_id(&req.root), "invalid root part id '{}'", req.root);
    ensure!(
        (1..=MAX_CUTS).contains(&req.cuts.len()),
        "cuts count must be in 1..={MAX_CUTS}, got {}",
        req.cuts.len()
    );
    ensure!(
        (4..=MAX_SOURCE_TRIANGLES).contains(&req.indices.len())
            && req.positions.len() <= MAX_SOURCE_VERTICES,
        "unsupported source mesh size ({} verts, {} tris)",
        req.positions.len(),
        req.indices.len()
    );

    // Validate original positions & weld identical spatial positions without reassigning UV seams
    let mut orig_positions_raw: Vec<DVec3> = Vec::with_capacity(req.positions.len());
    let mut points: Vec<DVec3> = Vec::new();
    let mut weld_map: BTreeMap<[u64; 3], usize> = BTreeMap::new();
    let mut remap: Vec<usize> = Vec::with_capacity(req.positions.len());
    for p in &req.positions {
        let v = DVec3::from_array(*p);
        ensure!(v.is_finite() && v.abs().max_element() <= 1e5, "invalid vertex coordinate");
        orig_positions_raw.push(v);
        let key = p.map(|x| if x == 0.0 { 0u64 } else { x.to_bits() });
        let id = *weld_map.entry(key).or_insert_with(|| {
            points.push(v);
            points.len() - 1
        });
        remap.push(id);
    }

    let mut root_faces: Vec<[usize; 3]> = Vec::with_capacity(req.indices.len());
    let mut root_origins: Vec<FaceOrigin> = Vec::with_capacity(req.indices.len());
    let mut used_welds = BTreeSet::new();
    for (ti, f) in req.indices.iter().enumerate() {
        ensure!(
            f[0] < remap.len() && f[1] < remap.len() && f[2] < remap.len(),
            "triangle {ti} index out of range"
        );
        let wf = [remap[f[0]], remap[f[1]], remap[f[2]]];
        used_welds.insert(wf[0]);
        used_welds.insert(wf[1]);
        used_welds.insert(wf[2]);
        root_faces.push(wf);
        root_origins.push(FaceOrigin::Exterior {
            triangle: ti,
            bary: [DVec3::X, DVec3::Y, DVec3::Z],
        });
    }
    ensure!(used_welds.len() == points.len(), "unused vertices in source mesh");

    let scale = points
        .iter()
        .map(|p| p.distance(points[0]))
        .fold(0.0f64, f64::max);
    ensure!(scale > 1e-9, "degenerate zero-extent source mesh");
    let eps = (scale * 1e-9).max(1e-12);

    let (root_com, root_vol) = audit_closed_manifold(&points, &root_faces, eps)
        .map_err(|e| anyhow::anyhow!("source mesh failed manifold audit: {e}"))?;

    // Validate all cut & part identifiers up front
    let mut cut_ids = BTreeSet::new();
    let mut all_part_ids = BTreeSet::new();
    all_part_ids.insert(req.root.clone());
    let mut cut_planes: BTreeMap<String, (DVec3, DVec3)> = BTreeMap::new();

    for c in &req.cuts {
        ensure!(is_valid_id(&c.id), "invalid cut id '{}'", c.id);
        ensure!(cut_ids.insert(c.id.clone()), "duplicate cut id '{}'", c.id);
        ensure!(is_valid_id(&c.part), "invalid target part id '{}'", c.part);
        ensure!(is_valid_id(&c.negative), "invalid negative part id '{}'", c.negative);
        ensure!(is_valid_id(&c.positive), "invalid positive part id '{}'", c.positive);
        ensure!(c.negative != c.positive, "cut '{}' negative and positive ids must differ", c.id);
        ensure!(
            all_part_ids.insert(c.negative.clone()),
            "duplicate part id '{}'",
            c.negative
        );
        ensure!(
            all_part_ids.insert(c.positive.clone()),
            "duplicate part id '{}'",
            c.positive
        );
        let n = DVec3::from_array(c.normal)
            .try_normalize()
            .with_context(|| format!("cut '{}' has zero or non-finite normal", c.id))?;
        let pt = DVec3::from_array(c.point);
        ensure!(pt.is_finite(), "cut '{}' has non-finite point", c.id);
        cut_planes.insert(c.id.clone(), (pt, n));
    }

    // Execute sequential cuts, replacing one live part per cut while preserving deterministic order
    let mut live_pieces: Vec<LivePiece> = vec![LivePiece {
        id: req.root.clone(),
        faces: root_faces,
        origins: root_origins,
        volume_m3: root_vol,
        center_m: root_com,
    }];
    let mut interfaces: Vec<InterfaceRecord> = Vec::with_capacity(req.cuts.len());

    for cut in &req.cuts {
        let pos_idx = live_pieces
            .iter()
            .position(|p| p.id == cut.part)
            .with_context(|| format!("cut '{}' references non-live part '{}'", cut.id, cut.part))?;
        let target = live_pieces.remove(pos_idx);
        let (neg_p, pos_p, iface) = split_piece_by_plane(&target, cut, &mut points, eps, scale)?;
        live_pieces.insert(pos_idx, pos_p);
        live_pieces.insert(pos_idx, neg_p);
        interfaces.push(iface);

        let total_tris: usize = live_pieces.iter().map(|p| p.faces.len()).sum();
        ensure!(
            total_tris <= MAX_OUTPUT_TRIANGLES,
            "output triangle count {total_tris} exceeds {MAX_OUTPUT_TRIANGLES} limit"
        );
    }

    // Final global conservation check across ALL resulting pieces vs original source solid
    let sum_vol: f64 = live_pieces.iter().map(|p| p.volume_m3).sum();
    let vol_err = (sum_vol - root_vol).abs() / root_vol.max(1e-18);
    let moment_diff: DVec3 = live_pieces
        .iter()
        .map(|p| (p.center_m - root_com) * p.volume_m3)
        .sum();
    let mom_err = moment_diff.length() / (root_vol * scale).max(1e-18);
    ensure!(
        vol_err <= CONSERVATION_TOL && mom_err <= CONSERVATION_TOL,
        "chained cuts failed global conservation (vol_err={vol_err:.3e}, mom_err={mom_err:.3e})"
    );

    let mut packed_pieces = Vec::with_capacity(live_pieces.len());
    for piece in &live_pieces {
        packed_pieces.push(pack_piece(
            piece,
            &points,
            &orig_positions_raw,
            &req.indices,
            &cut_planes,
            scale,
        )?);
    }

    let interfaces_json: Vec<Value> = interfaces
        .iter()
        .map(|iv| {
            json!({
                "id": iv.id,
                "normal": iv.normal,
                "anchor_m": iv.anchor_m,
                "area_m2": iv.area_m2,
            })
        })
        .collect();

    let shape_digest = crate::digest::sha256_hex(&serde_json::to_vec(input)?);
    Ok(json!({
        "schema": PRECUT_CHAIN_SCHEMA,
        "shape_digest": shape_digest,
        "volume_m3": root_vol,
        "volume_error": vol_err,
        "self_crossing_audit": {
            "checked": true,
            "method": "bounded_bvh_moller_3d",
            "max_candidate_pairs": MAX_SELF_CROSSING_CANDIDATE_PAIRS,
            "self_crossings_detected": 0,
        },
        "pieces": packed_pieces,
        "interfaces": interfaces_json,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_mesh(min: [f64; 3], max: [f64; 3]) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let pts = vec![
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ];
        // Outward CCW faces
        let tris = vec![
            [0, 2, 1], [0, 3, 2], // -Z
            [4, 5, 6], [4, 6, 7], // +Z
            [0, 1, 5], [0, 5, 4], // -Y
            [3, 7, 6], [3, 6, 2], // +Y
            [0, 4, 7], [0, 7, 3], // -X
            [1, 2, 6], [1, 6, 5], // +X
        ];
        (pts, tris)
    }

    /// Watertight extruded L-prism (concave/reentrant 6-vertex cross-section in XY, extruded along Z).
    fn l_prism_mesh() -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        // CCW L-shape in XY: (0,0)->(2,0)->(2,1)->(1,1)->(1,2)->(0,2), area = 3.0, z in [0, 1] -> vol = 3.0
        let poly = [
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [0.0, 2.0],
        ];
        let mut pts = Vec::new();
        for &[x, y] in &poly {
            pts.push([x, y, 0.0]);
        }
        for &[x, y] in &poly {
            pts.push([x, y, 1.0]);
        }
        let mut tris = Vec::new();
        // Bottom cap (-Z, CW in XY): decompose into 2 rectangles [0,1,2,3] + [0,3,4,5] -> outward -Z
        for &[a, b, c] in &[[0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 5, 4]] {
            tris.push([a, b, c]);
        }
        // Top cap (+Z, CCW in XY)
        for &[a, b, c] in &[[6, 7, 8], [6, 8, 9], [6, 9, 10], [6, 10, 11]] {
            tris.push([a, b, c]);
        }
        // Side quads
        for i in 0..6 {
            let j = (i + 1) % 6;
            tris.push([i, j, 6 + j]);
            tris.push([i, 6 + j, 6 + i]);
        }
        (pts, tris)
    }

    /// Watertight extruded square hollow frame (genus 1 -> slicing across Z produces nested outer+inner loops).
    fn hollow_frame_mesh() -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        // Outer square [-2,2]^2, inner hole [-1,1]^2, z in [0, 1] -> area = 12, vol = 12
        let outer = [[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]];
        let inner = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let mut pts = Vec::new();
        for &z in &[0.0, 1.0] {
            for &[x, y] in &outer {
                pts.push([x, y, z]);
            }
            for &[x, y] in &inner {
                pts.push([x, y, z]);
            }
        }
        // Indices: z=0 outer 0..4, inner 4..8; z=1 outer 8..12, inner 12..16
        let mut tris = Vec::new();
        for i in 0..4 {
            let j = (i + 1) % 4;
            // Outer side walls (+outward)
            tris.push([i, j, 8 + j]);
            tris.push([i, 8 + j, 8 + i]);
            // Inner hole side walls (normal pointing inward toward hole center)
            tris.push([4 + i, 12 + j, 4 + j]);
            tris.push([4 + i, 12 + i, 12 + j]);
            // Top annular ring (+Z)
            tris.push([8 + i, 8 + j, 12 + j]);
            tris.push([8 + i, 12 + j, 12 + i]);
            // Bottom annular ring (-Z)
            tris.push([i, 4 + j, j]);
            tris.push([i, 4 + i, 4 + j]);
        }
        (pts, tris)
    }

    #[test]
    fn precut_chain_recursive_cuts_preserve_uv_seams_caps_volume_and_moments() {
        // Duplicate vertices to simulate a UV seam along x=0..1!
        let (mut pts, mut tris) = box_mesh([0.0, 0.0, 0.0], [1.0, 2.0, 0.5]);
        let dup_idx = pts.len();
        pts.push(pts[0]); // duplicate spatial vertex at UV seam
        tris[0][0] = dup_idx;

        let req = json!({
            "op": "precut_chain",
            "positions": pts,
            "indices": tris,
            "root": "beam",
            "cuts": [
                {"id": "cut_mid_y", "part": "beam", "negative": "lower", "positive": "upper", "point": [0.5, 1.0, 0.25], "normal": [0.0, 1.0, 0.0]},
                {"id": "cut_diag_upper", "part": "upper", "negative": "upper_a", "positive": "upper_b", "point": [0.5, 1.5, 0.25], "normal": [0.6, 0.8, 0.0]},
                {"id": "cut_x_lower", "part": "lower", "negative": "lower_l", "positive": "lower_r", "point": [0.35, 0.5, 0.25], "normal": [1.0, 0.0, 0.0]}
            ]
        });

        let res = precut_chain(&req).expect("3-cut chain should succeed");
        assert_eq!(res["schema"], PRECUT_CHAIN_SCHEMA);
        assert!((res["volume_m3"].as_f64().unwrap() - 1.0).abs() < 1e-10);
        assert!(res["volume_error"].as_f64().unwrap() <= 1e-8);
        let pieces = res["pieces"].as_array().unwrap();
        assert_eq!(pieces.len(), 4);
        assert_eq!(res["interfaces"].as_array().unwrap().len(), 3);

        // Verify lower_l and lower_r carry recursively clipped cut_mid_y caps AND new cut_x_lower caps!
        let lower_l = pieces.iter().find(|p| p["id"] == "lower_l").unwrap();
        let origins = lower_l["origins"].as_array().unwrap();
        assert!(origins.iter().any(|o| o.get("cut_surface_id").and_then(|v| v.as_str()) == Some("cut_mid_y")));
        assert!(origins.iter().any(|o| o.get("cut_surface_id").and_then(|v| v.as_str()) == Some("cut_x_lower")));
        assert!(origins.iter().any(|o| o.get("triangle").is_some()));
    }

    #[test]
    fn precut_chain_concave_reentrant_l_prism_succeeds_without_angle_sort_and_rejects_hollow_and_bad_cuts() {
        let (pts, tris) = l_prism_mesh();
        // Cut 1 slices right through Z=0.5 producing a CONCAVE reentrant 6-vertex L-shaped cross-section!
        // Cut 2 slices the upper L-half across X=0.75 (also intersecting the previous concave cap!).
        let req = json!({
            "op": "precut_chain",
            "positions": pts,
            "indices": tris,
            "root": "bracket",
            "cuts": [
                {"id": "z_slice", "part": "bracket", "negative": "front", "positive": "back", "point": [0.5, 0.5, 0.5], "normal": [0.0, 0.0, 1.0]},
                {"id": "x_slice", "part": "back", "negative": "back_left", "positive": "back_right", "point": [0.75, 0.5, 0.75], "normal": [1.0, 0.0, 0.0]}
            ]
        });
        let res = precut_chain(&req).expect("concave L-prism multi-cut should succeed");
        assert!((res["volume_m3"].as_f64().unwrap() - 3.0).abs() < 1e-10);
        assert!(res["volume_error"].as_f64().unwrap() <= 1e-8);
        assert!((res["interfaces"][0]["area_m2"].as_f64().unwrap() - 3.0).abs() < 1e-10);
        assert_eq!(res["pieces"].as_array().unwrap().len(), 3);

        // Hollow genus-1 frame sliced across Z=0.5 produces nested outer+inner loops -> MUST reject!
        let (h_pts, h_tris) = hollow_frame_mesh();
        let hollow_req = json!({
            "op": "precut_chain",
            "positions": h_pts,
            "indices": h_tris,
            "root": "frame",
            "cuts": [
                {"id": "c1", "part": "frame", "negative": "a", "positive": "b", "point": [0.0, 0.0, 0.5], "normal": [0.0, 0.0, 1.0]}
            ]
        });
        assert!(precut_chain(&hollow_req).is_err(), "nested hole loop must fail closed");

        // Non-splitting plane MUST reject
        let mut miss = req.clone();
        miss["cuts"][0]["point"] = json!([0.5, 0.5, 5.0]);
        assert!(precut_chain(&miss).is_err());

        // Open seam (drop 1 triangle) MUST reject
        let mut open = req.clone();
        open["indices"].as_array_mut().unwrap().pop();
        assert!(precut_chain(&open).is_err());
    }

    #[test]
    fn precut_chain_rejects_offplane_3d_self_crossing_closed_manifold_and_budget_overflow_unknown() {
        // Construct a topologically closed, oriented, single-component, positive-volume mesh
        // whose lower-half corner pokes cleanly THROUGH the bottom face AWAY from the cut plane y=1.5!
        // Without 3D Möller self-crossing detection, 2D cut-section simplicity & combinatorial manifoldness
        // would both pass. With bounded BVH + 3D Möller, this MUST fail closed with `self_crossing_3d`!
        let (mut pts, tris) = box_mesh([0.0, 0.0, 0.0], [1.0, 2.0, 1.0]);
        // Push vertex 6 (1, 2, 1) straight down through the bottom face y=0 to (0.5, -0.4, 0.5)?
        // Better: subdivide top face slightly or pull vertex 2 (1, 2, 0) downward to (0.5, -0.35, 0.5)
        // Wait: keep top half above y=1.0 clean by subdividing a 2-tier stack, or push a lower spike!
        // On a 2x2x2 cube [0,2]^3: pull corner 6 (2,2,2) to (0.5, -0.4, 0.5) -> positive signed volume stays > 0
        // because 7 other corners span [0,2]^3 while corner 6 pierces bottom face y=0!
        pts[6] = [0.5, -0.4, 0.5];
        let self_cross_req = json!({
            "op": "precut_chain",
            "positions": pts,
            "indices": tris,
            "root": "stabbed_box",
            "cuts": [
                {"id": "c1", "part": "stabbed_box", "negative": "lo", "positive": "hi", "point": [0.5, 1.2, 0.5], "normal": [0.0, 1.0, 0.0]}
            ]
        });
        let err = precut_chain(&self_cross_req).unwrap_err();
        assert!(
            err.to_string().contains("self_crossing_3d"),
            "off-plane 3D self-crossing closed manifold must fail closed with self_crossing_3d, got: {err}"
        );

        // Verify bounded broad-phase budget exhaustion returns explicit `self_crossing_unknown`
        let (clean_pts, clean_tris) = l_prism_mesh();
        let dpts: Vec<DVec3> = clean_pts.iter().map(|&p| DVec3::from_array(p)).collect();
        let ok_pairs = audit_no_3d_self_crossing_with_budget(&dpts, &clean_tris, 1e-8, MAX_SELF_CROSSING_CANDIDATE_PAIRS)
            .expect("clean L-prism must pass 3D self-crossing audit");
        assert!(ok_pairs > 0);
        let budget_err = audit_no_3d_self_crossing_with_budget(&dpts, &clean_tris, 1e-8, 2).unwrap_err();
        assert!(
            budget_err.to_string().contains("self_crossing_unknown"),
            "exceeded broad-phase budget must fail closed with self_crossing_unknown, got: {budget_err}"
        );
    }
}
