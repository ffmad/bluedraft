//! Automatic Performance-Ready Rigging (`op: "auto_rig"`, `bluedraft.auto-rig.v1`).
//!
//! Generates performance-ready joint bindings, capability sets, and safe locomotion hints
//! for arbitrary rigid hierarchies or authored skeletons strictly from local geometry,
//! hierarchy topology, `facing`, and `ground_y` — with ZERO English label or model-name heuristics,
//! ZERO synthetic nodes, preserved stable node indices/scales, and preserved declared constraints.

use crate::crypto::sha256_canonical;
use crate::discover::{assign_geometric_gait_phases, discover_capabilities, SupportChainCap};
use crate::perform::{
    legged_walk_crouch_and_pitch, probe_chain_usable_half_stride, support_polygon_margin,
    wheel_effective_radius, wheel_roll_dir_world,
};
use crate::types::{
    round_dp, round_vec3, vec3_from_slice, CompiledRig, JointKind, LocalTrs, NodeJointSpec,
    RigInput, AUTO_RIG_SCHEMA,
};
use glam::{DVec2, DVec3};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

fn subtree_non_skin_size(u: usize, rig: &CompiledRig) -> usize {
    let self_ct = if rig.nodes[u].skin.is_none() { 1 } else { 0 };
    self_ct
        + rig.children[u]
            .iter()
            .map(|&c| subtree_non_skin_size(c, rig))
            .sum::<usize>()
}

/// 3x3 symmetric Jacobi eigensolver returning `(eigenvalue, unit_eigenvector)` pairs sorted ascending.
fn symmetric_eigen_3x3(mut a: [[f64; 3]; 3]) -> [(f64, DVec3); 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off < 1e-12 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vp = row[p];
            let vq = row[q];
            row[p] = c * vp - s * vq;
            row[q] = s * vp + c * vq;
        }
    }
    let mut pairs = [
        (a[0][0], DVec3::new(v[0][0], v[1][0], v[2][0]).normalize_or_zero()),
        (a[1][1], DVec3::new(v[0][1], v[1][1], v[2][1]).normalize_or_zero()),
        (a[2][2], DVec3::new(v[0][2], v[1][2], v[2][2]).normalize_or_zero()),
    ];
    pairs.sort_by(|x, y| x.0.total_cmp(&y.0));
    pairs
}

fn pca_min_axis(pts: &[[f64; 3]]) -> Option<DVec3> {
    if pts.len() < 12 {
        return None;
    }
    let mut mean = DVec3::ZERO;
    let mut count = 0usize;
    for p in pts {
        if let Ok(v) = vec3_from_slice(p) {
            mean += v;
            count += 1;
        }
    }
    if count < 12 {
        return None;
    }
    mean /= count as f64;
    let mut cov = [[0.0f64; 3]; 3];
    for p in pts {
        if let Ok(v) = vec3_from_slice(p) {
            let d = v - mean;
            let arr = d.to_array();
            for r in 0..3 {
                for c in 0..3 {
                    cov[r][c] += arr[r] * arr[c];
                }
            }
        }
    }
    let inv = 1.0 / (count as f64);
    for row in &mut cov {
        for val in row {
            *val *= inv;
        }
    }
    let eigs = symmetric_eigen_3x3(cov);
    // Require genuine flat/cylindrical distinction: smallest variance noticeably smaller than largest
    if eigs[2].0 > 1e-8 && eigs[0].0 < 0.75 * eigs[2].0 && eigs[0].1.length_squared() > 0.5 {
        Some(eigs[0].1.normalize())
    } else {
        None
    }
}

#[derive(Debug, Clone)]
struct VerifiedWheel {
    node_idx: usize,
    node_id: String,
    axis_local: DVec3,
    radius_local_m: f64,
    radius_world_m: f64,
    lateral_m: f64,
    longitudinal_m: f64,
    world_xz: DVec2,
    circle_verified: bool,
    radial_cv: Option<f64>,
    min_over_max_r: Option<f64>,
    declared: bool,
    confidence: f64,
    evidence: &'static str,
}

#[derive(Debug, Clone)]
struct CircleMetrics {
    axis_local: DVec3,
    radius_local_m: f64,
    center_local: DVec3,
    circle_verified: bool,
    radial_cv: Option<f64>,
    min_over_max_r: Option<f64>,
    thickness_ratio: f64,
}

/// Test a candidate local axle `axis_l` against mesh-local vertices (16-sector radial rim proof)
/// or AABB bounds. Deterministically rejects square blocks/plates (`min_r/max_r = 0.707`), spheres,
/// eccentric off-center pivots, vertical axles, and non-uniform orthogonal scales.
fn evaluate_wheel_axis(
    rig: &CompiledRig,
    node_idx: usize,
    axis_l_in: DVec3,
    lo: DVec3,
    hi: DVec3,
    pts: &[[f64; 3]],
    strict_circle: bool,
) -> Result<CircleMetrics, &'static str> {
    let mut axis_l = axis_l_in.normalize_or_zero();
    if axis_l.length_squared() < 0.5 {
        return Err("degenerate_wheel_axle");
    }
    let axis_w = (rig.rest_world[node_idx].r * axis_l).normalize_or_zero();
    // Axle must be nearly horizontal and transverse to travel facing
    if axis_w.y.abs() > 0.25 {
        return Err("axle_not_horizontal");
    }
    if axis_w.dot(rig.facing).abs() > 0.45 {
        return Err("axle_aligned_with_facing");
    }
    // Orient right-handed so positive spin rolls along +facing (`axis_w x +Y` aligns with +facing)
    if axis_w.cross(DVec3::Y).dot(rig.facing) < 0.0 {
        axis_l = -axis_l;
    }
    wheel_roll_dir_world(rig.rest_world[node_idx].r, axis_l)?;

    let ref_v = if axis_l.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
    let u = axis_l.cross(ref_v).normalize_or_zero();
    let v = axis_l.cross(u).normalize_or_zero();

    if pts.len() >= 8 {
        let mut a_min = f64::INFINITY;
        let mut a_max = f64::NEG_INFINITY;
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        let mut valid_pts: Vec<(f64, f64)> = Vec::with_capacity(pts.len());

        for p in pts {
            if let Ok(pv) = vec3_from_slice(p) {
                let pa = pv.dot(axis_l);
                let pu = pv.dot(u);
                let pv2 = pv.dot(v);
                a_min = a_min.min(pa);
                a_max = a_max.max(pa);
                u_min = u_min.min(pu);
                u_max = u_max.max(pu);
                v_min = v_min.min(pv2);
                v_max = v_max.max(pv2);
                valid_pts.push((pu, pv2));
            }
        }
        if valid_pts.len() < 8 {
            return Err("insufficient_wheel_vertices");
        }
        let du = (u_max - u_min).abs();
        let dv = (v_max - v_min).abs();
        let da = (a_max - a_min).abs();
        let diam = 0.5 * (du + dv);
        if diam < 0.02 || du.min(dv) < 1e-4 {
            return Err("wheel_too_small");
        }
        if du.max(dv) / du.min(dv) > 1.15 {
            return Err("non_circular_aspect");
        }
        let thickness_ratio = da / diam;
        if thickness_ratio > 0.95 {
            return Err("too_thick_or_spherical_for_wheel");
        }

        let cu = 0.5 * (u_min + u_max);
        let cv = 0.5 * (v_min + v_max);
        let ca = 0.5 * (a_min + a_max);
        let mut r_max = 0.0f64;
        for &(pu, pv2) in &valid_pts {
            r_max = r_max.max((pu - cu).hypot(pv2 - cv));
        }
        if r_max < 0.01 {
            return Err("wheel_radius_too_small");
        }
        // Pivot concentricity in the wheel plane (axial offset along axle is allowed!)
        if cu.hypot(cv) > 0.18 * r_max {
            return Err("eccentric_wheel_pivot");
        }

        // 16-sector outer-rim radial profile:
        // True circle / 8+-gon: min_r / max_r >= 0.86, cv <= 0.08, >= 12/16 sectors.
        // Square plate/block: 8 corners -> 4/16 sectors; dense square -> min/max = 0.707, cv ~ 0.115.
        let mut sec_max = [0.0f64; 16];
        let mut sec_hit = [false; 16];
        for &(pu, pv2) in &valid_pts {
            let x = pu - cu;
            let y = pv2 - cv;
            let r = x.hypot(y);
            if r < 0.65 * r_max {
                continue;
            }
            let ang = y.atan2(x) + PI;
            let idx = (((ang / (2.0 * PI)) * 16.0).floor() as usize).min(15);
            sec_hit[idx] = true;
            if r > sec_max[idx] {
                sec_max[idx] = r;
            }
        }
        let populated: Vec<f64> = (0..16)
            .filter(|&k| sec_hit[k])
            .map(|k| sec_max[k])
            .collect();
        if populated.len() < 12 {
            return Err("failed_wheel_circularity_sparse_sectors");
        }
        let min_r = populated.iter().copied().fold(f64::INFINITY, f64::min);
        let max_r = populated.iter().copied().fold(0.0f64, f64::max);
        let mean_r = populated.iter().sum::<f64>() / (populated.len() as f64);
        let var_r = populated
            .iter()
            .map(|&r| (r - mean_r).powi(2))
            .sum::<f64>()
            / (populated.len() as f64);
        let cv = var_r.sqrt() / mean_r.max(1e-9);
        let min_over_max = min_r / max_r.max(1e-9);
        if min_over_max < 0.86 || cv > 0.08 {
            return Err("failed_wheel_circularity");
        }

        // Validate isotropic orthogonal scale under rest world transform
        wheel_effective_radius(mean_r, rig.rest_world[node_idx].s, axis_l)?;
        let center_local = axis_l * ca + u * cu + v * cv;
        return Ok(CircleMetrics {
            axis_local: axis_l,
            radius_local_m: mean_r,
            center_local,
            circle_verified: true,
            radial_cv: Some(cv),
            min_over_max_r: Some(min_over_max),
            thickness_ratio,
        });
    }

    // AABB-only path when vertex samples were not provided
    if strict_circle {
        return Err("missing_vertex_circle_evidence");
    }
    let ext = (hi - lo).abs();
    let c_box = 0.5 * (lo + hi);
    let da = (ext * axis_l.abs()).length();
    let du = (ext * u.abs()).length();
    let dv = (ext * v.abs()).length();
    let diam = 0.5 * (du + dv);
    if diam < 0.02 || du.min(dv) < 1e-4 {
        return Err("wheel_too_small");
    }
    if du.max(dv) / du.min(dv) > 1.08 {
        return Err("non_circular_aabb_aspect");
    }
    let thickness_ratio = da / diam;
    if thickness_ratio > 0.65 {
        return Err("aabb_too_thick_for_wheel");
    }
    let r_local = 0.5 * diam;
    if c_box.dot(u).hypot(c_box.dot(v)) > 0.12 * r_local {
        return Err("eccentric_wheel_pivot");
    }
    wheel_effective_radius(r_local, rig.rest_world[node_idx].s, axis_l)?;
    Ok(CircleMetrics {
        axis_local: axis_l,
        radius_local_m: r_local,
        center_local: c_box,
        circle_verified: false,
        radial_cv: None,
        min_over_max_r: None,
        thickness_ratio,
    })
}

/// Infer node-local bottom ground contact tip (`tail_local`) when a ground-touching rigid leaf
/// lacks an explicit `tail_local` but its vertices or bounds extend downward to `ground_y`.
fn infer_leaf_ground_tip(rig: &CompiledRig, leaf: usize) -> (DVec3, Option<[f64; 3]>) {
    if rig.nodes[leaf].tail_local.is_some() {
        return (rig.node_tip_world(leaf, &rig.rest_world), None);
    }
    let pts = rig.node_local_points(leaf);
    if !pts.is_empty() {
        let mut min_wy = f64::INFINITY;
        let mut w_pts = Vec::with_capacity(pts.len());
        for p in pts {
            if let Ok(pv) = vec3_from_slice(p) {
                let wp = rig.rest_world[leaf].transform_point(pv);
                min_wy = min_wy.min(wp.y);
                w_pts.push(wp);
            }
        }
        if min_wy.is_finite() && !w_pts.is_empty() {
            let mut sum = DVec3::ZERO;
            let mut ct = 0usize;
            for &wp in &w_pts {
                if wp.y <= min_wy + 0.015 {
                    sum += wp;
                    ct += 1;
                }
            }
            if ct > 0 {
                let tip_w = sum / (ct as f64);
                let tail_l = rig.rest_world[leaf].inverse_transform_point(tip_w);
                if tail_l.length() > 0.015 {
                    return (tip_w, Some(round_vec3(tail_l, 6)));
                }
                return (tip_w, None);
            }
        }
    }
    if let Some((lo, hi)) = rig.node_local_bounds(leaf) {
        let mut corners = Vec::with_capacity(8);
        let mut min_wy = f64::INFINITY;
        for &cx in &[lo.x, hi.x] {
            for &cy in &[lo.y, hi.y] {
                for &cz in &[lo.z, hi.z] {
                    let wp = rig.rest_world[leaf].transform_point(DVec3::new(cx, cy, cz));
                    min_wy = min_wy.min(wp.y);
                    corners.push(wp);
                }
            }
        }
        let mut sum = DVec3::ZERO;
        let mut ct = 0usize;
        for &wp in &corners {
            if wp.y <= min_wy + 0.015 {
                sum += wp;
                ct += 1;
            }
        }
        if ct > 0 {
            let tip_w = sum / (ct as f64);
            let tail_l = rig.rest_world[leaf].inverse_transform_point(tip_w);
            if tail_l.length() > 0.015 {
                return (tip_w, Some(round_vec3(tail_l, 6)));
            }
            return (tip_w, None);
        }
    }
    (rig.rest_world[leaf].t, None)
}

fn node_min_world_y(rig: &CompiledRig, i: usize) -> f64 {
    let mut y = rig.rest_world[i].t.y;
    if rig.nodes[i].tail_local.is_some() {
        y = y.min(rig.node_tip_world(i, &rig.rest_world).y);
    }
    if let Some((w_min, _)) = rig.node_world_aabb(i) {
        y = y.min(w_min.y);
    }
    y
}

fn chain_span_m(rig: &CompiledRig, chain: &[usize], tip_w: DVec3) -> f64 {
    if chain.is_empty() {
        return 0.0;
    }
    let mut total = 0.0;
    for w in chain.windows(2) {
        total += (rig.rest_world[w[1]].t - rig.rest_world[w[0]].t).length();
    }
    let last = *chain.last().unwrap();
    total += (tip_w - rig.rest_world[last].t).length();
    total.max((tip_w - rig.rest_world[chain[0]].t).length())
}

pub fn run_auto_rig(request: &Value) -> Result<Value, String> {
    let rig_val = request
        .get("rig")
        .ok_or_else(|| "auto_rig request missing required 'rig' object".to_string())?;
    let rig_in: RigInput =
        serde_json::from_value(rig_val.clone()).map_err(|e| format!("invalid rig: {e}"))?;
    let rig = CompiledRig::compile(&rig_in)?;

    let source_digest = request
        .get("source_digest")
        .and_then(|v| v.as_str())
        .map(String::from);
    let strict_circle = request
        .get("strict_circle_verification")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let rig_digest = sha256_canonical(rig_val);
    let n = rig.nodes.len();

    // 1. Primary kinematic root (largest non-skin parentless subtree)
    let roots: Vec<usize> = (0..n).filter(|&i| rig.parent_idx[i].is_none()).collect();
    let root_idx = roots
        .iter()
        .copied()
        .max_by_key(|&r| {
            let non_skin_bonus = if rig.nodes[r].skin.is_none() { 10_000 } else { 0 };
            non_skin_bonus + subtree_non_skin_size(r, &rig)
        })
        .unwrap_or(0);
    let root_pos = rig.rest_world[root_idx].t;

    // Compute overall rig world span & mass-weighted CoM
    let mut lat_min = f64::INFINITY;
    let mut lat_max = f64::NEG_INFINITY;
    let mut long_min = f64::INFINITY;
    let mut long_max = f64::NEG_INFINITY;
    let mut m_tot = 0.0;
    let mut com_w = DVec3::ZERO;
    for i in 0..n {
        if rig.nodes[i].skin.is_some() {
            continue;
        }
        let m = rig.nodes[i].mass_kg.unwrap_or(1.0).max(0.01);
        m_tot += m;
        com_w += rig.rest_world[i].t * m;
        let off = rig.rest_world[i].t - root_pos;
        lat_min = lat_min.min(off.dot(rig.right));
        lat_max = lat_max.max(off.dot(rig.right));
        long_min = long_min.min(off.dot(rig.facing));
        long_max = long_max.max(off.dot(rig.facing));
        if let Some((w_min, w_max)) = rig.node_world_aabb(i) {
            for p in [w_min, w_max] {
                let d = p - root_pos;
                lat_min = lat_min.min(d.dot(rig.right));
                lat_max = lat_max.max(d.dot(rig.right));
                long_min = long_min.min(d.dot(rig.facing));
                long_max = long_max.max(d.dot(rig.facing));
            }
        }
    }
    let com_w = if m_tot > 0.0 { com_w / m_tot } else { root_pos };
    let com_xz = DVec2::new(com_w.x, com_w.z);
    let rig_width = (lat_max - lat_min).abs().max(0.05);
    let rig_length = (long_max - long_min).abs().max(0.05);

    // 2. Preserve all declared joints & constraints verbatim
    let mut bindings: BTreeMap<String, Value> = BTreeMap::new();
    let mut preserved_declared_joints = Vec::new();
    let mut declared_mech_nodes = Vec::new();
    for i in 0..n {
        if let Some(ref j) = rig.nodes[i].joint {
            let j_val = serde_json::to_value(j).unwrap_or(json!({ "kind": "fixed" }));
            preserved_declared_joints.push(json!({
                "node": rig.nodes[i].id,
                "joint": j_val,
            }));
            bindings.insert(
                rig.nodes[i].id.clone(),
                json!({
                    "joint": j_val,
                    "source": "declared",
                    "confidence": 1.0,
                    "evidence": "declared_joint_preserved",
                }),
            );
            if j.kind != JointKind::Fixed {
                declared_mech_nodes.push(i);
            }
        }
    }
    let preserved_constraints: Vec<Value> = rig
        .constraints
        .iter()
        .filter_map(|c| serde_json::to_value(c).ok())
        .collect();
    let contact_nodes: BTreeSet<usize> = rig
        .constraints
        .iter()
        .filter(|c| c.kind == "contact")
        .filter_map(|c| c.node.as_deref().and_then(|nid| rig.index_by_id.get(nid).copied()))
        .collect();

    let mut warnings: Vec<String> = Vec::new();
    let mut wheel_candidates_evaluated = 0usize;
    let mut wheel_candidates_rejected: Vec<Value> = Vec::new();
    let mut verified_wheels: Vec<VerifiedWheel> = Vec::new();
    let ground_wheel_tol = (0.045_f64).max(0.12 * rig.rig_height);

    // 3. Evaluate wheel candidates strictly from local geometry (zero name heuristics!)
    for i in 0..n {
        if i == root_idx || rig.nodes[i].skin.is_some() {
            continue;
        }
        // Multi-child branch hubs are structural trunk/limb roots, not leaf rolling wheels
        if rig.children[i].len() >= 2 {
            continue;
        }
        // Check declared joint first
        if let Some(ref j) = rig.nodes[i].joint {
            if j.kind != JointKind::Spin {
                continue;
            }
            wheel_candidates_evaluated += 1;
            let ax = j.axis_unit().unwrap_or(DVec3::X);
            let r_local = j
                .radius_m
                .filter(|r| r.is_finite() && *r > 0.005)
                .unwrap_or_else(|| rig.node_bounds_radius_m(i));
            match (
                wheel_roll_dir_world(rig.rest_world[i].r, ax),
                wheel_effective_radius(r_local, rig.rest_world[i].s, ax),
            ) {
                (Ok(_), Ok(r_w)) => {
                    let bottom_y = rig.rest_world[i].t.y - r_w;
                    if (bottom_y - rig.ground_y).abs() <= ground_wheel_tol || j.radius_m.is_some() {
                        let off = rig.rest_world[i].t - root_pos;
                        verified_wheels.push(VerifiedWheel {
                            node_idx: i,
                            node_id: rig.nodes[i].id.clone(),
                            axis_local: ax,
                            radius_local_m: r_local,
                            radius_world_m: r_w,
                            lateral_m: off.dot(rig.right),
                            longitudinal_m: off.dot(rig.facing),
                            world_xz: DVec2::new(rig.rest_world[i].t.x, rig.rest_world[i].t.z),
                            circle_verified: true,
                            radial_cv: None,
                            min_over_max_r: None,
                            declared: true,
                            confidence: 1.0,
                            evidence: "declared_spin_wheel_verified",
                        });
                    } else {
                        wheel_candidates_rejected.push(json!({
                            "node": rig.nodes[i].id,
                            "reason": "wheel_not_touching_ground",
                            "bottom_y_m": round_dp(bottom_y, 4),
                            "ground_y_m": round_dp(rig.ground_y, 4),
                        }));
                    }
                }
                (Err(code), _) | (_, Err(code)) => {
                    wheel_candidates_rejected.push(json!({
                        "node": rig.nodes[i].id,
                        "reason": code,
                    }));
                }
            }
            continue;
        }

        // Undeclared node: inspect local geometry for wheel disc / cylinder evidence
        let Some((lo, hi)) = rig.node_local_bounds(i) else {
            continue;
        };
        let ext = (hi - lo).abs();
        let mut dims = [ext.x, ext.y, ext.z];
        dims.sort_by(f64::total_cmp);
        // Pre-filter: must look roughly disc/wheel-like (two larger similar dims, one narrower dim)
        // and sit near the lower half of the rig before logging as an evaluated wheel candidate!
        let pre_aspect = dims[2] / dims[1].max(1e-6);
        let pre_thick = dims[0] / (0.5 * (dims[1] + dims[2])).max(1e-6);
        let near_bottom_pre = node_min_world_y(&rig, i) <= rig.ground_y + (0.08_f64).max(0.20 * rig.rig_height);
        if pre_aspect > 1.25 || pre_thick > 1.05 || !near_bottom_pre {
            continue;
        }

        wheel_candidates_evaluated += 1;
        let pts = rig.node_local_points(i);
        let mut cand_axes = vec![DVec3::X, DVec3::Y, DVec3::Z];
        if let Some(pca_ax) = pca_min_axis(pts) {
            cand_axes.push(pca_ax);
        }

        let mut best_ok: Option<CircleMetrics> = None;
        let mut last_err: &'static str = "no_valid_wheel_axis";
        for ax in cand_axes {
            match evaluate_wheel_axis(&rig, i, ax, lo, hi, pts, strict_circle) {
                Ok(cm) => {
                    let take = match &best_ok {
                        None => true,
                        Some(prev) => {
                            let cur_score = cm.min_over_max_r.unwrap_or(0.5) - cm.thickness_ratio * 0.2;
                            let prev_score = prev.min_over_max_r.unwrap_or(0.5) - prev.thickness_ratio * 0.2;
                            cur_score > prev_score
                        }
                    };
                    if take {
                        best_ok = Some(cm);
                    }
                }
                Err(code) => {
                    // Prioritize specific circularity / pivot failure over orientation mismatch
                    if matches!(
                        code,
                        "failed_wheel_circularity"
                            | "failed_wheel_circularity_sparse_sectors"
                            | "eccentric_wheel_pivot"
                            | "non_uniform_wheel_scale_unobservable"
                            | "missing_vertex_circle_evidence"
                    ) {
                        last_err = code;
                    } else if last_err == "no_valid_wheel_axis" {
                        last_err = code;
                    }
                }
            }
        }

        let Some(cm) = best_ok else {
            // Only log as a rejected wheel candidate if at least one horizontal-transverse wheel proof failed
            // (ignore flat horizontal pads/bases that simply had a vertical normal).
            if !matches!(last_err, "axle_not_horizontal" | "axle_aligned_with_facing" | "no_valid_wheel_axis") {
                wheel_candidates_rejected.push(json!({
                    "node": rig.nodes[i].id,
                    "reason": last_err,
                }));
            }
            continue;
        };

        let r_world = match wheel_effective_radius(cm.radius_local_m, rig.rest_world[i].s, cm.axis_local) {
            Ok(r) => r,
            Err(code) => {
                wheel_candidates_rejected.push(json!({ "node": rig.nodes[i].id, "reason": code }));
                continue;
            }
        };
        let world_center = rig.rest_world[i].transform_point(cm.center_local);
        let bottom_y = world_center.y - r_world;
        if (bottom_y - rig.ground_y).abs() > ground_wheel_tol {
            wheel_candidates_rejected.push(json!({
                "node": rig.nodes[i].id,
                "reason": "wheel_not_touching_ground",
                "bottom_y_m": round_dp(bottom_y, 4),
                "ground_y_m": round_dp(rig.ground_y, 4),
            }));
            continue;
        }

        if !cm.circle_verified && !warnings.iter().any(|w| w == "wheel_geometry_unverified_aabb_only") {
            warnings.push("wheel_geometry_unverified_aabb_only".to_string());
        }
        let off = world_center - root_pos;
        verified_wheels.push(VerifiedWheel {
            node_idx: i,
            node_id: rig.nodes[i].id.clone(),
            axis_local: cm.axis_local,
            radius_local_m: cm.radius_local_m,
            radius_world_m: r_world,
            lateral_m: off.dot(rig.right),
            longitudinal_m: off.dot(rig.facing),
            world_xz: DVec2::new(world_center.x, world_center.z),
            circle_verified: cm.circle_verified,
            radial_cv: cm.radial_cv,
            min_over_max_r: cm.min_over_max_r,
            declared: false,
            confidence: if cm.circle_verified { 0.94 } else { 0.72 },
            evidence: if cm.circle_verified {
                "verified_circular_wheel_mesh"
            } else {
                "aabb_disc_wheel_unverified"
            },
        });
    }

    // Verify wheel support topology (>= 2 wheels with stable ground support!)
    let mut wheel_support_margin: Option<f64> = None;
    let wheels_valid = if verified_wheels.len() >= 3 {
        let pts_xz: Vec<DVec2> = verified_wheels.iter().map(|w| w.world_xz).collect();
        let margin = support_polygon_margin(&pts_xz, com_xz);
        wheel_support_margin = margin;
        margin.is_some_and(|m| m >= -0.08 * rig.rig_height)
    } else if verified_wheels.len() == 2 {
        let sep = verified_wheels[0].world_xz.distance(verified_wheels[1].world_xz);
        let opposite_sides = verified_wheels[0].lateral_m * verified_wheels[1].lateral_m < 0.0;
        let inline_spread = (verified_wheels[0].longitudinal_m - verified_wheels[1].longitudinal_m).abs()
            >= 0.15 * rig.rig_height;
        sep >= 0.10 * rig.rig_height && (opposite_sides || inline_spread)
    } else {
        if verified_wheels.len() == 1 {
            wheel_candidates_rejected.push(json!({
                "node": verified_wheels[0].node_id,
                "reason": "single_wheel_insufficient_support_topology",
            }));
        }
        false
    };
    if !wheels_valid {
        verified_wheels.clear();
    }
    let wheel_idx_set: BTreeSet<usize> = verified_wheels.iter().map(|w| w.node_idx).collect();

    // 4. Discover articulated leg / support chains (for rigid hierarchies AND authored skeletons!)
    let foot_zone_y = rig.ground_y + (0.08_f64).max(0.16 * rig.rig_height);
    let mut is_hub = vec![false; n];
    is_hub[root_idx] = true;
    for i in 0..n {
        if rig.nodes[i].skin.is_some() {
            continue;
        }
        let non_skin_children = rig.children[i]
            .iter()
            .filter(|&&c| rig.nodes[c].skin.is_none())
            .count();
        // Branches down inside the foot zone (e.g. toes under an ankle) do NOT make an ankle a trunk hub!
        if non_skin_children >= 2 && rig.rest_world[i].t.y > foot_zone_y {
            let mut cur = Some(i);
            while let Some(u) = cur {
                is_hub[u] = true;
                cur = rig.parent_idx[u];
            }
        }
    }

    let ground_leg_tol = (0.06_f64).max(0.16 * rig.rig_height);
    let mut candidate_terminals: Vec<usize> = Vec::new();
    for i in 0..n {
        if i == root_idx || rig.nodes[i].skin.is_some() || wheel_idx_set.contains(&i) {
            continue;
        }
        let non_skin_ch: Vec<usize> = rig.children[i]
            .iter()
            .copied()
            .filter(|&c| rig.nodes[c].skin.is_none())
            .collect();
        if non_skin_ch.is_empty() {
            // Skip tiny toe leaves whose parent is already an ankle terminal inside foot_zone
            let parent_is_foot_branch = rig.parent_idx[i].is_some_and(|p| {
                p != root_idx
                    && !is_hub[p]
                    && rig.rest_world[p].t.y <= foot_zone_y
                    && rig.children[p]
                        .iter()
                        .filter(|&&c| rig.nodes[c].skin.is_none())
                        .count()
                        >= 2
            });
            if !parent_is_foot_branch {
                candidate_terminals.push(i);
            }
        } else if !is_hub[i]
            && rig.rest_world[i].t.y <= foot_zone_y
            && non_skin_ch.iter().all(|&c| rig.children[c].is_empty())
        {
            candidate_terminals.push(i);
        }
    }
    candidate_terminals.sort();

    let mut leg_chains: Vec<SupportChainCap> = Vec::new();
    let mut inferred_tails: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
    let mut claimed_leg_nodes: BTreeSet<usize> = BTreeSet::new();
    let mut rejected_rigid_posts = 0usize;

    for term in candidate_terminals {
        if claimed_leg_nodes.contains(&term) {
            continue;
        }
        let (tip_w, opt_tail) = infer_leaf_ground_tip(&rig, term);
        let near_ground = (tip_w.y - rig.ground_y).abs() <= ground_leg_tol || contact_nodes.contains(&term);
        if !near_ground {
            continue;
        }

        let mut rev = Vec::new();
        let mut cur = Some(term);
        while let Some(u) = cur {
            if is_hub[u] || wheel_idx_set.contains(&u) || claimed_leg_nodes.contains(&u) {
                break;
            }
            if let Some(ref j) = rig.nodes[u].joint {
                if matches!(j.kind, JointKind::Fixed | JointKind::Screw | JointKind::Bayonet | JointKind::Spin) {
                    break;
                }
            }
            rev.push(u);
            cur = rig.parent_idx[u];
        }
        rev.reverse();
        if rev.is_empty() {
            continue;
        }

        // Physical articulation check: require >= 2 real moving links so rigid 1-link static table posts
        // are NEVER misclassified as articulated walking legs!
        let has_tail = rig.nodes[term].tail_local.is_some() || opt_tail.is_some();
        let effective_links = (rev.len() - 1) + usize::from(has_tail);
        let reach = chain_span_m(&rig, &rev, tip_w);
        if effective_links < 2 || reach < 0.06 {
            rejected_rigid_posts += 1;
            continue;
        }

        if let Some(tl) = opt_tail {
            inferred_tails.insert(term, tl);
        }
        let foot_local = rig.rest_world[root_idx].inverse_transform_point(tip_w);
        let off = tip_w - root_pos;
        for &idx in &rev {
            claimed_leg_nodes.insert(idx);
        }
        let nodes: Vec<String> = rev.iter().map(|&idx| rig.nodes[idx].id.clone()).collect();
        leg_chains.push(SupportChainCap {
            id: format!("support_{}", leg_chains.len()),
            nodes,
            node_indices: rev,
            tip_node: rig.nodes[term].id.clone(),
            tip_idx: term,
            rest_foot_local_to_root: foot_local.to_array(),
            reach_m: reach,
            lateral_offset_m: off.dot(rig.right),
            longitudinal_offset_m: off.dot(rig.facing),
            phase_offset: 0.0,
            duty_factor: 0.58,
        });
    }

    // Verify leg support topology (>= 2 valid articulated legs with reasonable footprint!)
    let mut leg_support_margin: Option<f64> = None;
    let legs_valid = if leg_chains.len() >= 3 {
        let pts_xz: Vec<DVec2> = leg_chains
            .iter()
            .map(|c| {
                let p = rig.rest_world[root_idx].transform_point(DVec3::from_array(c.rest_foot_local_to_root));
                DVec2::new(p.x, p.z)
            })
            .collect();
        let margin = support_polygon_margin(&pts_xz, com_xz);
        leg_support_margin = margin;
        margin.is_some_and(|m| m >= -0.08 * rig.rig_height)
    } else if leg_chains.len() == 2 {
        let p0 = rig.rest_world[root_idx].transform_point(DVec3::from_array(leg_chains[0].rest_foot_local_to_root));
        let p1 = rig.rest_world[root_idx].transform_point(DVec3::from_array(leg_chains[1].rest_foot_local_to_root));
        let sep = DVec2::new(p0.x, p0.z).distance(DVec2::new(p1.x, p1.z));
        sep >= 0.05 * rig.rig_height
    } else {
        false
    };
    if !legs_valid {
        leg_chains.clear();
        claimed_leg_nodes.clear();
        inferred_tails.clear();
    } else {
        assign_geometric_gait_phases(&mut leg_chains);
    }

    // 5. Resolve overall locomotion & status (honest abstention on ambiguity!)
    let has_wheels = !verified_wheels.is_empty();
    let has_legs = !leg_chains.is_empty();
    let has_declared_mechs = !declared_mech_nodes.is_empty();

    let (status, locomotion, reason, ambiguities) = match (has_wheels, has_legs) {
        (true, false) => ("ok", "wheels", None, Vec::new()),
        (false, true) => ("ok", "legs", None, Vec::new()),
        (true, true) => (
            "abstained",
            "unknown",
            Some("ambiguous_hybrid_wheels_and_legs"),
            vec![json!({
                "kind": "ambiguous_hybrid_wheels_and_legs",
                "message": "Both ground-supporting wheels and articulated support leg chains were detected; specify primary locomotion mode or declared constraints.",
            })],
        ),
        (false, false) => {
            if !wheel_candidates_rejected.is_empty() && !has_declared_mechs {
                let first_reason = wheel_candidates_rejected[0]
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("wheel_verification_failed");
                let code = if first_reason.contains("circularity") {
                    "wheel_circularity_failed"
                } else {
                    "ambiguous_support_topology"
                };
                (
                    "abstained",
                    "unknown",
                    Some(code),
                    vec![json!({
                        "kind": code,
                        "message": format!("Candidate ground supports failed geometric verification ({first_reason}); abstaining rather than fabricating locomotion."),
                    })],
                )
            } else if has_declared_mechs {
                ("ok", "stationary", None, Vec::new())
            } else if rejected_rigid_posts > 0 {
                (
                    "abstained",
                    "stationary",
                    Some("rigid_unarticulated_supports_only"),
                    vec![json!({
                        "kind": "rigid_unarticulated_supports_only",
                        "message": "Detected only single-segment unarticulated support posts (no knees/ankles or circular wheels); asset is stationary.",
                    })],
                )
            } else {
                (
                    "abstained",
                    "stationary",
                    Some("no_articulated_locomotion_or_mechanism_evidence"),
                    vec![json!({
                        "kind": "no_articulated_locomotion_or_mechanism_evidence",
                        "message": "No verifiable wheels, articulated leg chains, or declared mechanisms found; abstaining cleanly.",
                    })],
                )
            }
        }
    };

    if status == "abstained" {
        return Ok(json!({
            "schema": AUTO_RIG_SCHEMA,
            "status": status,
            "source_digest": source_digest,
            "rig_digest": rig_digest,
            "locomotion": locomotion,
            "reason": reason,
            "root_node": rig.nodes[root_idx].id,
            "preserved_declared_joints": preserved_declared_joints,
            "preserved_constraints": preserved_constraints,
            "bindings": bindings,
            "capabilities": {
                "root_node": rig.nodes[root_idx].id,
                "locomotion_mode": "stationary",
                "wheels": [],
                "support_chains": [],
                "gaze_chains": [],
                "secondary_chains": [],
                "mechanisms": [],
                "controllable_bindings": [],
            },
            "motion_hints": {
                "recommended_half_stride_m": null,
                "recommended_stride_m": null,
                "recommended_max_speed_mps": null,
                "recommended_approach_distance_m": null,
            },
            "ambiguities": ambiguities,
            "diagnostics": {
                "node_count": n,
                "synthetic_nodes_added": 0,
                "wheel_candidates_evaluated": wheel_candidates_evaluated,
                "wheel_candidates_rejected": wheel_candidates_rejected,
                "rejected_rigid_posts": rejected_rigid_posts,
                "support_polygon_margin_m": wheel_support_margin.or(leg_support_margin).map(|m| round_dp(m, 5)),
                "warnings": warnings,
            },
        }));
    }

    // 6. Emit performance-ready bindings for inferred wheels or legs (preserving declared joints!)
    let mut claimed: BTreeSet<usize> = BTreeSet::new();
    claimed.insert(root_idx);
    let mut wheels_cap_json = Vec::new();
    for w in &verified_wheels {
        claimed.insert(w.node_idx);
        let ax_arr = round_vec3(w.axis_local, 6);
        let r_loc = round_dp(w.radius_local_m, 6);
        if !w.declared {
            bindings.insert(
                w.node_id.clone(),
                json!({
                    "joint": {
                        "kind": "spin",
                        "axis": ax_arr,
                        "radius_m": r_loc,
                    },
                    "source": "inferred",
                    "confidence": round_dp(w.confidence, 3),
                    "evidence": w.evidence,
                }),
            );
        }
        wheels_cap_json.push(json!({
            "node": w.node_id,
            "axis": ax_arr,
            "radius_m": r_loc,
            "circle_verified": w.circle_verified,
            "radial_cv": w.radial_cv.map(|v| round_dp(v, 4)),
            "min_over_max_r": w.min_over_max_r.map(|v| round_dp(v, 4)),
        }));
    }

    let mut support_cap_json = Vec::new();
    for sc in &leg_chains {
        let hip_pos = rig.rest_world[sc.node_indices[0]].t;
        let tip_world_sc = if let Some(&tl) = inferred_tails.get(&sc.tip_idx) {
            rig.rest_world[sc.tip_idx].transform_point(DVec3::from_array(tl))
        } else {
            rig.node_tip_world(sc.tip_idx, &rig.rest_world)
        };
        let leg_vec = tip_world_sc - hip_pos;
        let leg_horiz = DVec3::new(leg_vec.x, 0.0, leg_vec.z);
        let is_mostly_vertical = leg_vec.y.abs() >= 1.2 * leg_horiz.length();
        let link0_len = if sc.node_indices.len() >= 2 {
            (rig.rest_world[sc.node_indices[1]].t - hip_pos).length()
        } else {
            sc.reach_m
        };
        let has_short_proximal_link = sc.node_indices.len() >= 4 && link0_len < 0.25 * sc.reach_m;

        for (k, &idx) in sc.node_indices.iter().enumerate() {
            claimed.insert(idx);
            let tail_opt = inferred_tails.get(&idx).copied();
            if rig.nodes[idx].joint.is_none() {
                let joint_val = if k == 0 || (k == 1 && has_short_proximal_link) {
                    json!({
                        "kind": "ball",
                        "swing_limit_deg": 75.0,
                    })
                } else {
                    // Infer natural bend axis:
                    // - Vertical mammalian/humanoid limbs prefer sagittal `rig.right` unless `v_in x v_out`
                    //   genuinely aligns with sagittal pitch (avoids tiny lateral X-bow producing a roll axis!).
                    // - Splayed horizontal limbs (arachnids/hexapods) use vertical-plane `v_in x v_out` or `Y x leg_horiz`.
                    let prev_idx = sc.node_indices[k - 1];
                    let p_prev = rig.rest_world[prev_idx].t;
                    let p_cur = rig.rest_world[idx].t;
                    let p_next = if k + 1 < sc.node_indices.len() {
                        rig.rest_world[sc.node_indices[k + 1]].t
                    } else if let Some(tl) = tail_opt {
                        rig.rest_world[idx].transform_point(DVec3::from_array(tl))
                    } else {
                        rig.node_tip_world(idx, &rig.rest_world)
                    };
                    let v_in = p_cur - p_prev;
                    let v_out = p_next - p_cur;
                    let cross = v_in.cross(v_out);
                    let len_prod = v_in.length() * v_out.length();
                    let ax_w = if is_mostly_vertical {
                        if cross.length() > 0.15 * len_prod {
                            let c_u = cross.normalize();
                            if c_u.dot(rig.right).abs() >= 0.55 {
                                c_u
                            } else {
                                rig.right
                            }
                        } else {
                            rig.right
                        }
                    } else if cross.length() > 0.08 * len_prod {
                        cross.normalize()
                    } else {
                        let radial_ax = DVec3::Y.cross(leg_horiz).normalize_or_zero();
                        if radial_ax.length_squared() > 0.5 {
                            radial_ax
                        } else {
                            rig.right
                        }
                    };
                    let ax_l = (rig.rest_world[idx].r.conjugate() * ax_w).normalize_or_zero();
                    let ax_arr = round_vec3(if ax_l.length_squared() > 0.5 { ax_l } else { DVec3::X }, 6);
                    let lim = if k == 1 { [-95.0, 95.0] } else { [-80.0, 80.0] };
                    json!({
                        "kind": "hinge",
                        "axis": ax_arr,
                        "range_deg": lim,
                        "rest": 0.0,
                    })
                };
                let mut entry = json!({
                    "joint": joint_val,
                    "source": "inferred",
                    "confidence": 0.86,
                    "evidence": if k == 0 { "articulated_support_hip" } else { "articulated_support_limb_joint" },
                });
                if let Some(tl) = tail_opt {
                    entry["tail_local"] = json!(tl);
                }
                bindings.insert(rig.nodes[idx].id.clone(), entry);
            } else if let Some(tl) = tail_opt {
                if let Some(existing) = bindings.get_mut(&rig.nodes[idx].id).and_then(|v| v.as_object_mut()) {
                    existing.insert("tail_local".into(), json!(tl));
                }
            }
        }
        support_cap_json.push(json!({
            "id": sc.id,
            "nodes": sc.nodes,
            "tip_node": sc.tip_node,
            "reach_m": round_dp(sc.reach_m, 4),
            "phase_offset": round_dp(sc.phase_offset, 4),
            "duty_factor": round_dp(sc.duty_factor, 4),
        }));
    }

    // 7. Optional elevated gaze & passive secondary payload discovery (strictly from geometry!)
    let mut gaze_cap_json = Vec::new();
    let mut secondary_cap_json = Vec::new();
    let elevated_tol = rig.ground_y + (0.10_f64).max(0.22 * rig.rig_height);

    // Explicit role == "gaze" first
    for i in 0..n {
        if claimed.contains(&i) || rig.nodes[i].skin.is_some() {
            continue;
        }
        if rig.nodes[i].role.as_deref() == Some("gaze") || rig.nodes[i].tags.iter().any(|t| t == "gaze") {
            claimed.insert(i);
            let fwd_l = (rig.rest_world[i].r.conjugate() * rig.facing).normalize_or_zero();
            let fwd_arr = round_vec3(if fwd_l.length_squared() > 0.5 { fwd_l } else { DVec3::Z }, 6);
            if rig.nodes[i].joint.is_none() {
                bindings.insert(
                    rig.nodes[i].id.clone(),
                    json!({
                        "joint": { "kind": "ball", "swing_limit_deg": 52.0 },
                        "role": "gaze",
                        "source": "inferred",
                        "confidence": 0.90,
                        "evidence": "declared_gaze_role",
                    }),
                );
            }
            gaze_cap_json.push(json!({
                "id": format!("gaze_{}", gaze_cap_json.len()),
                "nodes": [rig.nodes[i].id],
                "forward_local": fwd_arr,
            }));
        }
    }

    let mut rem_leaves: Vec<usize> = (0..n)
        .filter(|&i| {
            i != root_idx
                && rig.nodes[i].skin.is_none()
                && rig.children[i].is_empty()
                && !claimed.contains(&i)
        })
        .collect();
    rem_leaves.sort();

    for leaf in rem_leaves {
        if claimed.contains(&leaf) {
            continue;
        }
        if matches!(rig.nodes[leaf].joint.as_ref().map(|j| j.kind), Some(JointKind::Fixed)) {
            continue;
        }
        let min_y = node_min_world_y(&rig, leaf);
        if min_y < elevated_tol {
            continue;
        }
        let mut rev = Vec::new();
        let mut cur = Some(leaf);
        while let Some(u) = cur {
            if is_hub[u] || claimed.contains(&u) {
                break;
            }
            if matches!(rig.nodes[u].joint.as_ref().map(|j| j.kind), Some(JointKind::Fixed)) {
                break;
            }
            rev.push(u);
            cur = rig.parent_idx[u];
        }
        rev.reverse();
        if rev.is_empty() {
            continue;
        }

        let tip_w = rig.node_tip_world(leaf, &rig.rest_world);
        let span = chain_span_m(&rig, &rev, tip_w).max(rig.node_bounds_radius_m(leaf) * 2.0);
        if span < (0.04_f64).max(0.08 * rig.rig_height) {
            continue;
        }

        let off = tip_w - root_pos;
        let lat = off.dot(rig.right).abs();
        let long = off.dot(rig.facing);
        let is_gaze_geom = gaze_cap_json.is_empty()
            && rev.len() <= 2
            && lat <= (0.25 * rig_width).max(0.15 * rig.rig_height)
            && long >= -0.15 * rig_length
            && tip_w.y >= root_pos.y + 0.08 * rig.rig_height;

        for &idx in &rev {
            claimed.insert(idx);
        }
        let chain_ids: Vec<String> = rev.iter().map(|&idx| rig.nodes[idx].id.clone()).collect();

        if is_gaze_geom {
            let head_idx = rev[0];
            let fwd_l = (rig.rest_world[head_idx].r.conjugate() * rig.facing).normalize_or_zero();
            let fwd_arr = round_vec3(if fwd_l.length_squared() > 0.5 { fwd_l } else { DVec3::Z }, 6);
            for &idx in &rev {
                if rig.nodes[idx].joint.is_none() {
                    bindings.insert(
                        rig.nodes[idx].id.clone(),
                        json!({
                            "joint": {
                                "kind": "ball",
                                "swing_limit_deg": 52.0,
                            },
                            "role": "gaze",
                            "source": "inferred",
                            "confidence": 0.78,
                            "evidence": "elevated_central_forward_appendage",
                        }),
                    );
                }
            }
            gaze_cap_json.push(json!({
                "id": format!("gaze_{}", gaze_cap_json.len()),
                "nodes": chain_ids,
                "forward_local": fwd_arr,
            }));
        } else {
            for &idx in &rev {
                if rig.nodes[idx].joint.is_none() {
                    bindings.insert(
                        rig.nodes[idx].id.clone(),
                        json!({
                            "joint": { "kind": "ball", "swing_limit_deg": 32.0 },
                            "source": "inferred",
                            "confidence": 0.75,
                            "evidence": "elevated_passive_appendage",
                        }),
                    );
                }
            }
            secondary_cap_json.push(json!({
                "id": format!("secondary_{}", secondary_cap_json.len()),
                "nodes": chain_ids,
                "stiffness": 40.0,
                "damping_ratio": 0.52,
            }));
        }
    }

    // 8. Build merged temporary CompiledRig, empirically verify inferred leg reach, and compute `motion_hints`!
    let compile_with_bindings = |bind_map: &BTreeMap<String, Value>| -> Result<CompiledRig, String> {
        let mut merged_in = rig_in.clone();
        for node in &mut merged_in.nodes {
            if let Some(entry) = bind_map.get(&node.id).and_then(|v| v.as_object()) {
                if node.joint.is_none() {
                    if let Some(jv) = entry.get("joint") {
                        if let Ok(parsed_j) = serde_json::from_value::<NodeJointSpec>(jv.clone()) {
                            node.joint = Some(parsed_j);
                        }
                    }
                }
                if node.tail_local.is_none() {
                    if let Some(tv) = entry.get("tail_local") {
                        if let Ok(parsed_t) = serde_json::from_value::<[f64; 3]>(tv.clone()) {
                            node.tail_local = Some(parsed_t);
                        }
                    }
                }
                if node.role.is_none() {
                    if let Some(rv) = entry.get("role").and_then(|v| v.as_str()) {
                        node.role = Some(rv.to_string());
                    }
                }
            }
        }
        CompiledRig::compile(&merged_in)
    };

    let mut merged_rig = compile_with_bindings(&bindings)?;

    let cap_override = json!({
        "wheels": wheels_cap_json,
        "support_chains": support_cap_json,
        "gaze_chains": gaze_cap_json,
        "secondary_chains": secondary_cap_json,
    });
    let mut discovered = discover_capabilities(&merged_rig, Some(&cap_override), &BTreeSet::new());

    // Empirical IK reach verification on inferred leg joints: if an inferred hinge axis constrains
    // fore/aft stride (< 6% of limb reach), test relaxing proximal inferred joints to sagittal/ball
    // and adopt ONLY when verified fore/aft IK reach strictly improves!
    if locomotion == "legs" && !discovered.support_chains.is_empty() {
        let (walk_crouch_m, _) = legged_walk_crouch_and_pitch(&discovered);
        let init_w = merged_rig.fk_world(&merged_rig.rest_local, LocalTrs::default());
        let mut upgraded = false;
        for sc in &discovered.support_chains {
            let cur_h = probe_chain_usable_half_stride(
                &merged_rig,
                discovered.root_idx,
                sc,
                &init_w,
                LocalTrs::default(),
                -walk_crouch_m,
            );
            if cur_h < 0.06 * sc.reach_m && sc.node_indices.len() >= 2 {
                // Only modify purely inferred (non-declared) joints in this chain
                let mut cand_bindings = bindings.clone();
                let mut touched = false;
                for (k, &idx) in sc.node_indices.iter().enumerate() {
                    if rig.nodes[idx].joint.is_some() {
                        continue;
                    }
                    if k == 1 {
                        if let Some(ent) = cand_bindings.get_mut(&rig.nodes[idx].id).and_then(|v| v.as_object_mut()) {
                            ent.insert("joint".into(), json!({ "kind": "ball", "swing_limit_deg": 75.0 }));
                            ent.insert("evidence".into(), json!("articulated_support_limb_ball_reach_verified"));
                            touched = true;
                        }
                    }
                }
                if touched {
                    if let Ok(cand_rig) = compile_with_bindings(&cand_bindings) {
                        let cand_init = cand_rig.fk_world(&cand_rig.rest_local, LocalTrs::default());
                        let cand_h = probe_chain_usable_half_stride(
                            &cand_rig,
                            discovered.root_idx,
                            sc,
                            &cand_init,
                            LocalTrs::default(),
                            -walk_crouch_m,
                        );
                        if cand_h > cur_h + 0.005 {
                            bindings = cand_bindings;
                            upgraded = true;
                        }
                    }
                }
            }
        }
        if upgraded {
            merged_rig = compile_with_bindings(&bindings)?;
            discovered = discover_capabilities(&merged_rig, Some(&cap_override), &BTreeSet::new());
        }
    }

    // Probe physically safe locomotion speed & stride hints (strict worst-case pitch/bob verified!)
    let motion_hints = if locomotion == "legs" && !discovered.support_chains.is_empty() {
        let (walk_crouch_m, _) = legged_walk_crouch_and_pitch(&discovered);
        let init_w = merged_rig.fk_world(&merged_rig.rest_local, LocalTrs::default());
        let min_half = discovered
            .support_chains
            .iter()
            .map(|sc| {
                probe_chain_usable_half_stride(
                    &merged_rig,
                    discovered.root_idx,
                    sc,
                    &init_w,
                    LocalTrs::default(),
                    -walk_crouch_m,
                )
            })
            .fold(f64::INFINITY, f64::min);
        let half_s = if min_half.is_finite() { min_half } else { 0.05 };
        let stride = (1.42 * half_s).clamp(0.04, 0.50);
        // Conservative alternating-gait speed budget: keeps 2-frame swing at 24-30 fps well inside
        // 42% of cycle duration so stance feet stay strictly within verified IK reach!
        let max_speed = (0.42 * stride / 0.085).min(stride * 2.8).clamp(0.08, 2.2);
        let avg_speed = max_speed / 1.875;
        let approach_dist = (avg_speed * 1.3).clamp(0.20, 1.8);
        json!({
            "recommended_half_stride_m": round_dp(half_s, 4),
            "recommended_stride_m": round_dp(stride, 4),
            "recommended_max_speed_mps": round_dp(max_speed, 3),
            "recommended_avg_speed_mps": round_dp(avg_speed, 3),
            "recommended_approach_distance_m": round_dp(approach_dist, 3),
        })
    } else if locomotion == "wheels" && !verified_wheels.is_empty() {
        let min_r_w = verified_wheels
            .iter()
            .map(|w| w.radius_world_m)
            .fold(f64::INFINITY, f64::min)
            .max(0.02);
        // Nyquist-safe linear speed at 24 fps (< 0.65 * PI rad/frame)
        let max_speed = (min_r_w * 0.65 * PI * 24.0).clamp(0.35, 5.0);
        let approach_dist = (2.2 * rig_length.max(merged_rig.rig_height)).clamp(0.45, 2.5);
        json!({
            "recommended_half_stride_m": null,
            "recommended_stride_m": null,
            "recommended_max_speed_mps": round_dp(max_speed, 3),
            "recommended_approach_distance_m": round_dp(approach_dist, 3),
        })
    } else {
        json!({
            "recommended_half_stride_m": null,
            "recommended_stride_m": null,
            "recommended_max_speed_mps": null,
            "recommended_approach_distance_m": null,
        })
    };

    let mut caps_out = discovered.to_json();
    // Preserve rich wheel verification telemetry inside capabilities.wheels
    caps_out["wheels"] = json!(wheels_cap_json);

    Ok(json!({
        "schema": AUTO_RIG_SCHEMA,
        "status": status,
        "source_digest": source_digest,
        "rig_digest": rig_digest,
        "locomotion": locomotion,
        "reason": reason,
        "root_node": merged_rig.nodes[discovered.root_idx].id,
        "preserved_declared_joints": preserved_declared_joints,
        "preserved_constraints": preserved_constraints,
        "bindings": bindings,
        "capabilities": caps_out,
        "motion_hints": motion_hints,
        "ambiguities": ambiguities,
        "diagnostics": {
            "node_count": n,
            "synthetic_nodes_added": 0,
            "wheel_candidates_evaluated": wheel_candidates_evaluated,
            "wheel_candidates_rejected": wheel_candidates_rejected,
            "rejected_rigid_posts": rejected_rigid_posts,
            "support_polygon_margin_m": wheel_support_margin.or(leg_support_margin).map(|m| round_dp(m, 5)),
            "warnings": warnings,
        },
    }))
}
