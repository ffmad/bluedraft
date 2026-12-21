//! Phase 0 Local Skin Foldover, Pinch & Exact Self-Contact Gate (`op: "audit_skin_fold"`).
//!
//! Independent pure-Rust topological & geometric deformation verifier (`bluedraft.skin-fold.v1`).
//! Guarantees:
//! - Strict rigid-motion invariance (every metric depends purely on intrinsic/relative geometry).
//! - Local edge-dihedral foldover and pinch detection (never masked by global stretched-area ratios).
//! - Exact Möller triangle-triangle intersection accelerated by a flat BVH (subquadratic candidate
//!   rejection), excluding adjacent triangles and pre-existing rest-pose intersections, and never
//!   confusing close parallel sheets for geometric self-contact.

use glam::DVec3;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub const SKIN_FOLD_SCHEMA: &str = "bluedraft.skin-fold.v1";

const MAX_VERTICES: usize = 65_000;
const MAX_TRIANGLES: usize = 130_000;
const MAX_WITNESSES: usize = 24;
const MAX_BVH_CANDIDATE_PAIRS: usize = 4_000_000;
const BVH_LEAF_SIZE: usize = 8;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SkinFoldRequest {
    #[allow(dead_code)]
    op: String,
    positions: Vec<[f64; 3]>,
    posed: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
}

#[derive(Debug, Clone, Copy)]
struct TriAabb {
    min: DVec3,
    max: DVec3,
    centroid: DVec3,
}

impl TriAabb {
    fn from_tri(a: DVec3, b: DVec3, c: DVec3) -> Self {
        let min = a.min(b).min(c);
        let max = a.max(b).max(c);
        let centroid = (a + b + c) / 3.0;
        Self { min, max, centroid }
    }

    fn union(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
            centroid: 0.5 * (self.min.min(other.min) + self.max.max(other.max)),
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

#[derive(Debug, Clone)]
struct BvhNode {
    bounds: TriAabb,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

fn build_bvh(aabbs: &[TriAabb], valid_tris: &[usize]) -> (Vec<BvhNode>, Vec<usize>) {
    let mut order: Vec<usize> = valid_tris.to_vec();
    let mut nodes: Vec<BvhNode> = Vec::with_capacity(order.len().max(1) * 2);
    if order.is_empty() {
        return (nodes, order);
    }

    fn build_rec(
        order: &mut [usize],
        offset: usize,
        aabbs: &[TriAabb],
        nodes: &mut Vec<BvhNode>,
    ) -> usize {
        let mut bounds = aabbs[order[0]];
        let mut c_min = bounds.centroid;
        let mut c_max = bounds.centroid;
        for &ti in &order[1..] {
            let b = aabbs[ti];
            bounds = bounds.union(&b);
            c_min = c_min.min(b.centroid);
            c_max = c_max.max(b.centroid);
        }

        let node_idx = nodes.len();
        nodes.push(BvhNode {
            bounds,
            left: 0,
            right: 0,
            start: offset,
            count: order.len(),
        });

        if order.len() <= BVH_LEAF_SIZE {
            return node_idx;
        }

        let ext = c_max - c_min;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        if ext[axis] <= 1e-12 {
            return node_idx;
        }

        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |&a, &b| {
            aabbs[a].centroid[axis].total_cmp(&aabbs[b].centroid[axis])
        });

        let left = build_rec(&mut order[..mid], offset, aabbs, nodes);
        let right = build_rec(&mut order[mid..], offset + mid, aabbs, nodes);
        nodes[node_idx].left = left;
        nodes[node_idx].right = right;
        nodes[node_idx].count = 0;
        node_idx
    }

    build_rec(&mut order, 0, aabbs, &mut nodes);
    (nodes, order)
}

fn shares_vertex(a: [usize; 3], b: [usize; 3]) -> bool {
    a[0] == b[0]
        || a[0] == b[1]
        || a[0] == b[2]
        || a[1] == b[0]
        || a[1] == b[1]
        || a[1] == b[2]
        || a[2] == b[0]
        || a[2] == b[1]
        || a[2] == b[2]
}

fn orient_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn segments_intersect_2d(p0: [f64; 2], p1: [f64; 2], q0: [f64; 2], q1: [f64; 2], eps: f64) -> bool {
    let o1 = orient_2d(p0, p1, q0);
    let o2 = orient_2d(p0, p1, q1);
    let o3 = orient_2d(q0, q1, p0);
    let o4 = orient_2d(q0, q1, p1);
    if (o1 > eps && o2 < -eps || o1 < -eps && o2 > eps)
        && (o3 > eps && o4 < -eps || o3 < -eps && o4 > eps)
    {
        return true;
    }
    false
}

fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2], eps: f64) -> bool {
    let d1 = orient_2d(a, b, p);
    let d2 = orient_2d(b, c, p);
    let d3 = orient_2d(c, a, p);
    let all_pos = d1 >= -eps && d2 >= -eps && d3 >= -eps;
    let all_neg = d1 <= eps && d2 <= eps && d3 <= eps;
    all_pos || all_neg
}

fn coplanar_tri_tri_intersect(
    n: DVec3,
    u0: DVec3,
    u1: DVec3,
    u2: DVec3,
    v0: DVec3,
    v1: DVec3,
    v2: DVec3,
    eps: f64,
) -> bool {
    let ax = n.x.abs();
    let ay = n.y.abs();
    let az = n.z.abs();
    let proj = |p: DVec3| -> [f64; 2] {
        if ax >= ay && ax >= az {
            [p.y, p.z]
        } else if ay >= az {
            [p.x, p.z]
        } else {
            [p.x, p.y]
        }
    };
    let a = [proj(u0), proj(u1), proj(u2)];
    let b = [proj(v0), proj(v1), proj(v2)];
    let eps2 = eps * eps;

    for i in 0..3 {
        for j in 0..3 {
            if segments_intersect_2d(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3], eps2) {
                return true;
            }
        }
    }
    for &p in &a {
        if point_in_tri_2d(p, b[0], b[1], b[2], eps2) {
            return true;
        }
    }
    for &p in &b {
        if point_in_tri_2d(p, a[0], a[1], a[2], eps2) {
            return true;
        }
    }
    false
}

fn tri_interval_on_line(
    v: [DVec3; 3],
    d: [f64; 3],
    line_dir: DVec3,
    eps: f64,
) -> Option<(f64, f64)> {
    let mut ts = [0.0f64; 6];
    let mut cnt = 0usize;
    for i in 0..3 {
        let j = (i + 1) % 3;
        let di = d[i];
        let dj = d[j];
        if di.abs() <= eps {
            ts[cnt] = v[i].dot(line_dir);
            cnt += 1;
        }
        if (di > eps && dj < -eps) || (di < -eps && dj > eps) {
            let alpha = di / (di - dj);
            let p = v[i] + (v[j] - v[i]) * alpha;
            ts[cnt] = p.dot(line_dir);
            cnt += 1;
        }
    }
    if cnt < 2 {
        return None;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &x in &ts[..cnt] {
        lo = lo.min(x);
        hi = hi.max(x);
    }
    Some((lo, hi))
}

/// Exact Möller 1997 triangle-triangle intersection test (rotationally invariant).
/// Returns true strictly for geometric intersections (never proximity of separated sheets).
fn tri_tri_intersect(
    u0: DVec3,
    u1: DVec3,
    u2: DVec3,
    v0: DVec3,
    v1: DVec3,
    v2: DVec3,
) -> bool {
    let n1_raw = (u1 - u0).cross(u2 - u0);
    let n2_raw = (v1 - v0).cross(v2 - v0);
    let len1 = n1_raw.length();
    let len2 = n2_raw.length();
    if len1 <= 1e-14 || len2 <= 1e-14 {
        return false;
    }
    let n1 = n1_raw / len1;
    let n2 = n2_raw / len2;

    let scale = (u1 - u0)
        .length()
        .max((u2 - u0).length())
        .max((v1 - v0).length())
        .max((v2 - v0).length())
        .max(1e-6);
    let eps = 1e-7 * scale;

    // Signed distances of T1 vertices to T2 plane
    let d1 = [
        (u0 - v0).dot(n2),
        (u1 - v0).dot(n2),
        (u2 - v0).dot(n2),
    ];
    if (d1[0] > eps && d1[1] > eps && d1[2] > eps)
        || (d1[0] < -eps && d1[1] < -eps && d1[2] < -eps)
    {
        return false;
    }

    // Signed distances of T2 vertices to T1 plane
    let d2 = [
        (v0 - u0).dot(n1),
        (v1 - u0).dot(n1),
        (v2 - u0).dot(n1),
    ];
    if (d2[0] > eps && d2[1] > eps && d2[2] > eps)
        || (d2[0] < -eps && d2[1] < -eps && d2[2] < -eps)
    {
        return false;
    }

    let line_raw = n1.cross(n2);
    let line_len = line_raw.length();
    if line_len <= 1e-6 {
        // Coplanar triangles (only if distance between planes is within tolerance)
        if d1[0].abs().min(d1[1].abs()).min(d1[2].abs()) <= eps {
            return coplanar_tri_tri_intersect(n1, u0, u1, u2, v0, v1, v2, eps);
        }
        return false;
    }

    // Project both triangles onto exact unit intersection line (100% rotationally invariant!)
    let line_dir = line_raw / line_len;
    let Some((a0, a1)) = tri_interval_on_line([u0, u1, u2], d1, line_dir, eps) else {
        return false;
    };
    let Some((b0, b1)) = tri_interval_on_line([v0, v1, v2], d2, line_dir, eps) else {
        return false;
    };
    a1 > b0 + eps && b1 > a0 + eps
}

fn signed_dihedral_rad(n0: DVec3, n1: DVec3, edge_unit: DVec3) -> f64 {
    let sin_v = n0.cross(n1).dot(edge_unit);
    let cos_v = n0.dot(n1).clamp(-1.0, 1.0);
    sin_v.atan2(cos_v)
}

fn shortest_angle_diff_rad(a: f64, b: f64) -> f64 {
    let mut d = a - b;
    while d > std::f64::consts::PI {
        d -= std::f64::consts::TAU;
    }
    while d < -std::f64::consts::PI {
        d += std::f64::consts::TAU;
    }
    d.abs()
}

fn tri_min_altitude(a: DVec3, b: DVec3, c: DVec3) -> (f64, f64, f64) {
    let e0 = (b - a).length();
    let e1 = (c - b).length();
    let e2 = (a - c).length();
    let area = 0.5 * (b - a).cross(c - a).length();
    let max_e = e0.max(e1).max(e2);
    let min_alt = if max_e > 1e-12 {
        (2.0 * area) / max_e
    } else {
        0.0
    };
    (area, min_alt, max_e)
}

/// Entry point for `op: "audit_skin_fold"` (`bluedraft.skin-fold.v1`).
pub fn run_audit_skin_fold(request: &Value) -> Result<Value, String> {
    let req: SkinFoldRequest =
        serde_json::from_value(request.clone()).map_err(|e| format!("invalid audit_skin_fold schema: {e}"))?;
    let nv = req.positions.len();
    let nt = req.triangles.len();
    if nv == 0 || nv > MAX_VERTICES {
        return Err(format!("positions count must be in 1..={MAX_VERTICES}, got {nv}"));
    }
    if req.posed.len() != nv {
        return Err(format!(
            "posed vertex count ({}) must equal positions count ({nv})",
            req.posed.len()
        ));
    }
    if nt == 0 || nt > MAX_TRIANGLES {
        return Err(format!("triangles count must be in 1..={MAX_TRIANGLES}, got {nt}"));
    }

    let mut rest = Vec::with_capacity(nv);
    let mut posed = Vec::with_capacity(nv);
    let mut rest_min = DVec3::splat(f64::INFINITY);
    let mut rest_max = DVec3::splat(f64::NEG_INFINITY);
    for i in 0..nv {
        let r = DVec3::from_array(req.positions[i]);
        let p = DVec3::from_array(req.posed[i]);
        if !r.is_finite() || !p.is_finite() {
            return Err(format!("non-finite coordinate at vertex {i}"));
        }
        rest_min = rest_min.min(r);
        rest_max = rest_max.max(r);
        rest.push(r);
        posed.push(p);
    }
    let diag = (rest_max - rest_min).length().max(1e-6);

    for (ti, tri) in req.triangles.iter().enumerate() {
        if tri[0] >= nv || tri[1] >= nv || tri[2] >= nv {
            return Err(format!("triangle {ti} has out-of-range vertex index"));
        }
    }

    // 1. Precompute rest/posed normals, altitudes, valid triangle list, and edge adjacency
    let mut rest_normals = vec![DVec3::ZERO; nt];
    let mut posed_normals = vec![DVec3::ZERO; nt];
    let mut valid_tris: Vec<usize> = Vec::with_capacity(nt);
    let mut posed_aabbs = Vec::with_capacity(nt);

    // Map unordered edge -> list of (tri_idx, forward_oriented)
    let mut edge_adj: BTreeMap<(usize, usize), Vec<(usize, bool)>> = BTreeMap::new();

    let mut pinches = 0usize;
    let mut min_altitude_ratio = 1.0f64;
    let mut pinch_witnesses: Vec<Value> = Vec::new();
    let min_rest_alt = 1e-4 * diag;
    let min_rest_area = 1e-10 * diag * diag;

    for (ti, &tri) in req.triangles.iter().enumerate() {
        let [a, b, c] = tri;
        let ra = rest[a];
        let rb = rest[b];
        let rc = rest[c];
        let pa = posed[a];
        let pb = posed[b];
        let pc = posed[c];
        posed_aabbs.push(TriAabb::from_tri(pa, pb, pc));

        if a == b || b == c || c == a {
            continue;
        }
        let nr_raw = (rb - ra).cross(rc - ra);
        let np_raw = (pb - pa).cross(pc - pa);
        let (r_area, r_alt, r_max_e) = tri_min_altitude(ra, rb, rc);
        let (p_area, p_alt, _) = tri_min_altitude(pa, pb, pc);

        if r_area <= min_rest_area || nr_raw.length() <= 1e-14 {
            continue;
        }
        rest_normals[ti] = nr_raw.normalize();
        if np_raw.length() > 1e-14 {
            posed_normals[ti] = np_raw.normalize();
            valid_tris.push(ti);
        }

        // Register half-edges
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let (key, fwd) = if u < v { ((u, v), true) } else { ((v, u), false) };
            edge_adj.entry(key).or_default().push((ti, fwd));
        }

        // Triangle-level local crush / pinch detection (rigid-motion invariant!)
        if r_alt >= min_rest_alt && r_max_e / r_alt <= 25.0 {
            let alt_ratio = p_alt / r_alt;
            let area_ratio = p_area / r_area;
            min_altitude_ratio = min_altitude_ratio.min(alt_ratio);
            let e_r = [(rb - ra).length(), (rc - rb).length(), (ra - rc).length()];
            let e_p = [(pb - pa).length(), (pc - pb).length(), (pa - pc).length()];
            let min_e_ratio = (0..3)
                .map(|k| if e_r[k] > 1e-9 { e_p[k] / e_r[k] } else { 1.0 })
                .fold(f64::INFINITY, f64::min);
            if (alt_ratio < 0.22 && area_ratio < 0.25) || min_e_ratio < 0.25 {
                pinches += 1;
                if pinch_witnesses.len() < MAX_WITNESSES {
                    let ctr = (pa + pb + pc) / 3.0;
                    pinch_witnesses.push(json!({
                        "kind": "triangle_crush",
                        "triangle": ti,
                        "vertices": [a, b, c],
                        "location_m": [ctr.x, ctr.y, ctr.z],
                        "altitude_ratio": alt_ratio,
                        "area_ratio": area_ratio,
                        "min_edge_ratio": min_e_ratio,
                    }));
                }
            }
        }
    }

    // 2. Interior-edge dihedral foldover & sharp-crease pinch detection
    let mut interior_edges_checked = 0usize;
    let mut foldovers = 0usize;
    let mut max_dihedral_delta_deg = 0.0f64;
    let mut max_posed_dihedral_deg = 0.0f64;
    let mut foldover_witnesses: Vec<Value> = Vec::new();

    for (&(u, v), incident) in &edge_adj {
        if incident.len() != 2 {
            continue;
        }
        let (t0, fwd0) = incident[0];
        let (t1, fwd1) = incident[1];
        if fwd0 == fwd1 {
            // Inconsistent winding at rest — skip dihedral
            continue;
        }
        let (ta, tb) = if fwd0 { (t0, t1) } else { (t1, t0) };
        let e_r_raw = rest[v] - rest[u];
        let e_p_raw = posed[v] - posed[u];
        if e_r_raw.length() <= 1e-9 {
            continue;
        }
        interior_edges_checked += 1;

        let theta_r = signed_dihedral_rad(rest_normals[ta], rest_normals[tb], e_r_raw.normalize());
        let deg_r = theta_r.to_degrees().abs();

        // Degenerate posed face next to an originally open edge indicates collapse/fold
        if posed_normals[ta].length_squared() < 0.5 || posed_normals[tb].length_squared() < 0.5 || e_p_raw.length() <= 1e-11 {
            if deg_r < 120.0 {
                foldovers += 1;
                if foldover_witnesses.len() < MAX_WITNESSES {
                    let mid = 0.5 * (posed[u] + posed[v]);
                    foldover_witnesses.push(json!({
                        "kind": "degenerate_face_collapse",
                        "edge": [u, v],
                        "triangles": [ta, tb],
                        "location_m": [mid.x, mid.y, mid.z],
                        "rest_dihedral_deg": theta_r.to_degrees(),
                    }));
                }
            }
            continue;
        }

        let theta_p = signed_dihedral_rad(posed_normals[ta], posed_normals[tb], e_p_raw.normalize());
        let deg_p = theta_p.to_degrees().abs();
        let delta_deg = shortest_angle_diff_rad(theta_p, theta_r).to_degrees();
        max_dihedral_delta_deg = max_dihedral_delta_deg.max(delta_deg);
        max_posed_dihedral_deg = max_posed_dihedral_deg.max(deg_p);

        if deg_r < 120.0 && deg_p >= 135.0 && delta_deg >= 70.0 {
            foldovers += 1;
            if foldover_witnesses.len() < MAX_WITNESSES {
                let mid = 0.5 * (posed[u] + posed[v]);
                foldover_witnesses.push(json!({
                    "kind": "dihedral_foldover",
                    "edge": [u, v],
                    "triangles": [ta, tb],
                    "location_m": [mid.x, mid.y, mid.z],
                    "rest_dihedral_deg": theta_r.to_degrees(),
                    "posed_dihedral_deg": theta_p.to_degrees(),
                    "delta_deg": delta_deg,
                }));
            }
        } else if deg_r < 90.0 && deg_p >= 95.0 && delta_deg >= 60.0 {
            pinches += 1;
            if pinch_witnesses.len() < MAX_WITNESSES {
                let mid = 0.5 * (posed[u] + posed[v]);
                pinch_witnesses.push(json!({
                    "kind": "dihedral_crease_pinch",
                    "edge": [u, v],
                    "triangles": [ta, tb],
                    "location_m": [mid.x, mid.y, mid.z],
                    "rest_dihedral_deg": theta_r.to_degrees(),
                    "posed_dihedral_deg": theta_p.to_degrees(),
                    "delta_deg": delta_deg,
                }));
            }
        }
    }

    // 3. Subquadratic BVH + exact Möller triangle-triangle self-contact detection
    let (bvh_nodes, bvh_order) = build_bvh(&posed_aabbs, &valid_tris);
    let mut bvh_candidate_pairs = 0usize;
    let mut self_contacts = 0usize;
    let mut rest_preexisting_intersections = 0usize;
    let mut coverage_complete = !valid_tris.is_empty();
    let mut self_contact_witnesses: Vec<Value> = Vec::new();
    let bvh_pad = 1e-8 * diag;

    if !bvh_nodes.is_empty() {
        let mut stack: Vec<usize> = Vec::with_capacity(64);
        'outer: for &ti in &valid_tris {
            let tri_i = req.triangles[ti];
            let aabb_i = posed_aabbs[ti];
            stack.clear();
            stack.push(0);
            while let Some(ni) = stack.pop() {
                let node = &bvh_nodes[ni];
                if !aabb_i.overlaps(&node.bounds, bvh_pad) {
                    continue;
                }
                if node.count > 0 {
                    for &tj in &bvh_order[node.start..(node.start + node.count)] {
                        if tj <= ti {
                            continue;
                        }
                        let tri_j = req.triangles[tj];
                        if shares_vertex(tri_i, tri_j) {
                            continue;
                        }
                        if !aabb_i.overlaps(&posed_aabbs[tj], bvh_pad) {
                            continue;
                        }
                        bvh_candidate_pairs += 1;
                        if bvh_candidate_pairs > MAX_BVH_CANDIDATE_PAIRS {
                            coverage_complete = false;
                            break 'outer;
                        }

                        if tri_tri_intersect(
                            posed[tri_i[0]],
                            posed[tri_i[1]],
                            posed[tri_i[2]],
                            posed[tri_j[0]],
                            posed[tri_j[1]],
                            posed[tri_j[2]],
                        ) {
                            // Exclude pre-existing rest-pose intersections for strict rigid-motion invariance!
                            if tri_tri_intersect(
                                rest[tri_i[0]],
                                rest[tri_i[1]],
                                rest[tri_i[2]],
                                rest[tri_j[0]],
                                rest[tri_j[1]],
                                rest[tri_j[2]],
                            ) {
                                rest_preexisting_intersections += 1;
                            } else {
                                self_contacts += 1;
                                if self_contact_witnesses.len() < MAX_WITNESSES {
                                    let ci = (posed[tri_i[0]] + posed[tri_i[1]] + posed[tri_i[2]]) / 3.0;
                                    let cj = (posed[tri_j[0]] + posed[tri_j[1]] + posed[tri_j[2]]) / 3.0;
                                    let loc = 0.5 * (ci + cj);
                                    self_contact_witnesses.push(json!({
                                        "triangles": [ti, tj],
                                        "location_m": [loc.x, loc.y, loc.z],
                                    }));
                                }
                            }
                        }
                    }
                } else {
                    stack.push(node.left);
                    stack.push(node.right);
                }
            }
        }
    }

    let status = if !coverage_complete {
        "unknown"
    } else if foldovers > 0 || pinches > 0 || self_contacts > 0 {
        "failed"
    } else {
        "verified"
    };

    Ok(json!({
        "schema": SKIN_FOLD_SCHEMA,
        "status": status,
        "foldovers": foldovers,
        "pinches": pinches,
        "self_contacts": self_contacts,
        "diagnostics": {
            "vertex_count": nv,
            "triangle_count": nt,
            "valid_triangles_checked": valid_tris.len(),
            "interior_edges_checked": interior_edges_checked,
            "bvh_candidate_pairs": bvh_candidate_pairs,
            "rest_preexisting_intersections": rest_preexisting_intersections,
            "coverage_complete": coverage_complete,
            "max_dihedral_delta_deg": max_dihedral_delta_deg,
            "max_posed_dihedral_deg": max_posed_dihedral_deg,
            "min_altitude_ratio": min_altitude_ratio,
            "foldover_witnesses": foldover_witnesses,
            "pinch_witnesses": pinch_witnesses,
            "self_contact_witnesses": self_contact_witnesses,
            "limits": {
                "max_vertices": MAX_VERTICES,
                "max_triangles": MAX_TRIANGLES,
                "max_bvh_candidate_pairs": MAX_BVH_CANDIDATE_PAIRS,
                "max_witnesses_per_kind": MAX_WITNESSES,
                "method": "exact_moller_tri_tri_with_flat_bvh_plus_intrinsic_dihedral_and_altitude_ratios",
                "adjacent_triangles_excluded": true,
                "rigid_motion_invariant": true,
            },
        },
    }))
}
