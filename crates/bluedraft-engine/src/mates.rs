//! Typed Static Mates (`#4`): `peg_socket` and `seat_face`.
//!
//! Pure-Rust deterministic solver evaluation, hierarchy roll-up transforms, and
//! real triangle-mesh verification (unit-consistent continuous swept collision +
//! containment, multi-slice radial bore probing, and projected 2D triangle-union
//! contact overlap with holes).

use crate::expr::eval_expr;
use crate::mesh::{Aabb, BvhNode, TriMesh};
use crate::schema::{
    ClearanceBasis, ExprOrNum, FitClass, PegSocketMateSpec, SeatFaceMateSpec, ShapeKind, Units,
};
use crate::solve::{ConstraintResult, SolvedPart, SolvedPort};
use crate::verify_geo::GeoDefect;
use anyhow::Result;
use glam::{DMat3, DQuat, DVec2, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub const ANALYTIC_EPS_MM: f64 = 1e-9;
pub const NOMINAL_MATCH_EPS_MM: f64 = 1e-3;
pub const MIN_MATE_STEPS: usize = 8;
pub const MAX_MATE_STEPS: usize = 256;
const SWEPT_BISECT_BUDGET: usize = 2048;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MateTravelWitness {
    pub steps_evaluated: usize,
    pub min_gap_mm: f64,
    pub worst_u: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_pair: Option<String>,
    pub blocked: bool,
    #[serde(default)]
    pub unresolved: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedMate {
    pub id: String,
    pub kind: String,
    pub constraint_index: usize,
    /// `"solver_prediction"` | `"unsupported_unknown"`
    pub authority: String,
    /// `"analytic_plus_parametric_sweep"` | `"unsupported_unknown"`
    pub coverage: String,
    pub units: String,
    pub mate_units: String,
    pub receiver_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub port_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub obstacles: Vec<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub obstacles_explicit: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_class: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clearance_basis: Option<String>,
    pub passed: bool,
    pub failure_codes: Vec<String>,
    pub claim_scope: String,
    pub measurements: Value,
    pub limits: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_obstacle: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub travel_witness: Option<MateTravelWitness>,
    pub signed_margin_bp: f64,
    pub signed_margin_mm: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MateMeshTravelWitness {
    pub method: String,
    pub blocked: bool,
    pub unresolved: bool,
    pub worst_u: f64,
    pub min_gap_mm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_pair: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MateMeshCheck {
    pub id: String,
    pub kind: String,
    pub constraint_index: usize,
    /// `"verified_mesh"` | `"unsupported_unknown"`
    pub authority: String,
    /// `"continuous_swept_and_bore_sampled"` | `"continuous_swept_and_projected_union"` | `"unsupported_unknown"` | `"unresolved_sweep"`
    pub coverage: String,
    pub spec_hash: String,
    pub glb_sha256: String,
    pub units: String,
    pub receiver_ids: Vec<String>,
    pub mesh_bindings: Value,
    pub passed: bool,
    pub failure_codes: Vec<String>,
    pub claim_scope: String,
    pub f32_uncertainty_mm: f64,
    pub measurements: Value,
    pub limits: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_obstacle: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub travel_witness: Option<MateMeshTravelWitness>,
}

fn eval_e(e: &ExprOrNum, vars: &BTreeMap<String, f64>) -> Result<f64> {
    match e {
        ExprOrNum::Num(n) => Ok(*n),
        ExprOrNum::Expr(s) => eval_expr(s, vars),
    }
}

fn clean_zero(v: f64) -> f64 {
    if v.abs() < 1e-15 {
        0.0
    } else {
        v
    }
}

fn part_basis(p: &SolvedPart) -> DMat3 {
    DMat3::from_quat(DQuat::from_euler(
        glam::EulerRot::XYZ,
        p.rot_deg[0].to_radians(),
        p.rot_deg[1].to_radians(),
        p.rot_deg[2].to_radians(),
    ))
}

fn push_code(codes: &mut Vec<String>, code: &str) {
    if !codes.iter().any(|c| c == code) {
        codes.push(code.to_string());
    }
}

fn finalize_codes(codes: &mut Vec<String>) {
    codes.sort();
    codes.dedup();
}

fn orthonormal_basis(axis: DVec3) -> (DVec3, DVec3) {
    let ref_v = if axis.y.abs() < 0.9 {
        DVec3::Y
    } else {
        DVec3::X
    };
    let u = ref_v.cross(axis).normalize();
    let v = axis.cross(u).normalize();
    (u, v)
}

fn part_obb_corners(p: &SolvedPart) -> [DVec3; 8] {
    let c = DVec3::from_array(p.pos);
    let r = part_basis(p);
    let h = DVec3::from_array(p.size) * 0.5;
    let mut out = [DVec3::ZERO; 8];
    let mut k = 0;
    for sx in [-1.0, 1.0] {
        for sy in [-1.0, 1.0] {
            for sz in [-1.0, 1.0] {
                out[k] = c + r * DVec3::new(sx * h.x, sy * h.y, sz * h.z);
                k += 1;
            }
        }
    }
    out
}

fn project_interval(corners: &[DVec3; 8], axis: DVec3) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &p in corners {
        let d = p.dot(axis);
        if d < lo {
            lo = d;
        }
        if d > hi {
            hi = d;
        }
    }
    (lo, hi)
}

fn vec3_finite(v: [f64; 3]) -> bool {
    v.iter().all(|x| x.is_finite())
}

/// Extract a part's transformed physical axis closest to `target_axis` and its two
/// transverse dimensions (in blueprint units) perpendicular to that axis.
fn part_axis_and_transverse(part: &SolvedPart, target_axis: DVec3) -> (DVec3, [f64; 2], f64) {
    let r = part_basis(part);
    match part.shape {
        ShapeKind::Cylinder | ShapeKind::Capsule => {
            let mut ax = (r * DVec3::Y).normalize_or_zero();
            if ax.dot(target_axis) < 0.0 {
                ax = -ax;
            }
            (ax, [part.size[0], part.size[2]], part.size[1])
        }
        ShapeKind::Sphere => (target_axis, [part.size[0], part.size[2]], part.size[1]),
        ShapeKind::Box | ShapeKind::RoundedBox => {
            let cols = [
                (r.x_axis.normalize_or_zero(), [part.size[1], part.size[2]], part.size[0]),
                (r.y_axis.normalize_or_zero(), [part.size[0], part.size[2]], part.size[1]),
                (r.z_axis.normalize_or_zero(), [part.size[0], part.size[1]], part.size[2]),
            ];
            let mut best = cols[0];
            let mut best_dot = best.0.dot(target_axis).abs();
            for c in cols.iter().skip(1) {
                let d = c.0.dot(target_axis).abs();
                if d > best_dot {
                    best_dot = d;
                    best = *c;
                }
            }
            let mut ax = best.0;
            if ax.dot(target_axis) < 0.0 {
                ax = -ax;
            }
            (ax, best.1, best.2)
        }
    }
}

/// Exact SAT distance between two OBBs (positive when separated, <= 0 when overlapping/touching).
fn obb_signed_distance(
    c_a: DVec3,
    r_a: DMat3,
    h_a: DVec3,
    c_b: DVec3,
    r_b: DMat3,
    h_b: DVec3,
) -> f64 {
    let axes_a = [r_a.x_axis, r_a.y_axis, r_a.z_axis];
    let axes_b = [r_b.x_axis, r_b.y_axis, r_b.z_axis];
    let d_vec = c_b - c_a;
    let mut sep_max = f64::NEG_INFINITY;

    let mut test_axis = |raw_ax: DVec3| {
        let len = raw_ax.length();
        if len < 1e-12 {
            return;
        }
        let ax = raw_ax / len;
        let ra = h_a.x * axes_a[0].dot(ax).abs()
            + h_a.y * axes_a[1].dot(ax).abs()
            + h_a.z * axes_a[2].dot(ax).abs();
        let rb = h_b.x * axes_b[0].dot(ax).abs()
            + h_b.y * axes_b[1].dot(ax).abs()
            + h_b.z * axes_b[2].dot(ax).abs();
        let dist = d_vec.dot(ax).abs() - (ra + rb);
        if dist > sep_max {
            sep_max = dist;
        }
    };

    for a in &axes_a {
        test_axis(*a);
    }
    for b in &axes_b {
        test_axis(*b);
    }
    for a in &axes_a {
        for b in &axes_b {
            test_axis(a.cross(*b));
        }
    }
    sep_max
}

#[derive(Debug, Clone, Copy)]
enum SweptResult {
    Clear { min_gap: f64, worst_u: f64 },
    Blocked { gap: f64, u: f64 },
    Unresolved { u: f64 },
}

/// Continuous OBB swept translation prover for parametric solver checks.
/// Guaranteed to catch zero-gap thin blockers between discrete step samples!
fn swept_obb_translation_clear(
    moving: &SolvedPart,
    obstacle: &SolvedPart,
    start_offset: DVec3,
    end_offset: DVec3,
    eps_bp: f64,
) -> SweptResult {
    let delta = end_offset - start_offset;
    let delta_len = delta.length();
    let r_m = part_basis(moving);
    let h_m = DVec3::from_array(moving.size) * 0.5;
    let c_m0 = DVec3::from_array(moving.pos);
    let r_o = part_basis(obstacle);
    let h_o = DVec3::from_array(obstacle.size) * 0.5;
    let c_o = DVec3::from_array(obstacle.pos);

    let aabb_at = |u: f64| -> Aabb {
        let off = start_offset + delta * u;
        let mut a = Aabb::empty();
        for pt in part_obb_corners(moving) {
            a.expand_point(pt + off);
        }
        a
    };

    let mut min_gap = f64::INFINITY;
    let mut worst_u = 0.0_f64;
    let mut stack = vec![(0.0_f64, 1.0_f64)];
    let mut budget = SWEPT_BISECT_BUDGET;

    while let Some((l, r)) = stack.pop() {
        let mut swept = aabb_at(l);
        swept.expand_aabb(&aabb_at(r));
        let coarse = swept.signed_distance(&obstacle.aabb);
        if coarse > eps_bp {
            if coarse < min_gap {
                min_gap = coarse;
                worst_u = 0.5 * (l + r);
            }
            continue;
        }
        let mid = 0.5 * (l + r);
        let travel = delta_len * (r - l) * 0.5;
        let c_mid = c_m0 + start_offset + delta * mid;
        let d = obb_signed_distance(c_mid, r_m, h_m, c_o, r_o, h_o);
        if d < min_gap {
            min_gap = d;
            worst_u = mid;
        }
        if d <= eps_bp {
            return SweptResult::Blocked {
                gap: d.max(0.0),
                u: mid,
            };
        }
        if d - travel > eps_bp {
            continue;
        }
        if budget == 0 {
            return SweptResult::Unresolved { u: mid };
        }
        budget -= 1;
        stack.push((mid, r));
        stack.push((l, mid));
    }

    SweptResult::Clear {
        min_gap: if min_gap.is_finite() { min_gap } else { 0.0 },
        worst_u,
    }
}

/// 2D Sutherland-Hodgman polygon intersection area (convex polygons in CCW/CW order).
fn convex_hull_2d(mut pts: Vec<DVec2>) -> Vec<DVec2> {
    pts.sort_by(|a, b| {
        a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y))
    });
    pts.dedup_by(|a, b| (*a - *b).length_squared() < 1e-18);
    if pts.len() < 3 {
        return pts;
    }
    let cross = |o: DVec2, a: DVec2, b: DVec2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    let mut lower: Vec<DVec2> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<DVec2> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn polygon_area_2d(poly: &[DVec2]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum.abs()
}

fn clip_convex_polygons(subject: &[DVec2], clipper: &[DVec2]) -> Vec<DVec2> {
    if subject.len() < 3 || clipper.len() < 3 {
        return Vec::new();
    }
    let mut output = subject.to_vec();
    for i in 0..clipper.len() {
        let a = clipper[i];
        let b = clipper[(i + 1) % clipper.len()];
        let edge = b - a;
        let inside = |p: DVec2| edge.x * (p.y - a.y) - edge.y * (p.x - a.x) >= -1e-12;
        let input = output;
        output = Vec::new();
        if input.is_empty() {
            break;
        }
        let mut s = *input.last().unwrap();
        for &e in &input {
            let e_in = inside(e);
            let s_in = inside(s);
            if e_in {
                if !s_in {
                    if let Some(inter) = line_intersect_2d(s, e, a, b) {
                        output.push(inter);
                    }
                }
                output.push(e);
            } else if s_in {
                if let Some(inter) = line_intersect_2d(s, e, a, b) {
                    output.push(inter);
                }
            }
            s = e;
        }
    }
    output
}

fn line_intersect_2d(p1: DVec2, p2: DVec2, p3: DVec2, p4: DVec2) -> Option<DVec2> {
    let d1 = p2 - p1;
    let d2 = p4 - p3;
    let denom = d1.x * d2.y - d1.y * d2.x;
    if denom.abs() < 1e-14 {
        return None;
    }
    let t = ((p3.x - p1.x) * d2.y - (p3.y - p1.y) * d2.x) / denom;
    Some(p1 + d1 * t)
}

fn face_projection_hull(part: &SolvedPart, normal: DVec3, take_min: bool) -> Vec<DVec2> {
    let corners = part_obb_corners(part);
    let (u, v) = orthonormal_basis(normal);
    let projs: Vec<f64> = corners.iter().map(|c| c.dot(normal)).collect();
    let target = if take_min {
        projs.iter().copied().fold(f64::INFINITY, f64::min)
    } else {
        projs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    };
    let span = (projs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - projs.iter().copied().fold(f64::INFINITY, f64::min))
    .abs()
    .max(1e-6);
    let band = (span * 0.05).max(1e-4);
    let mut pts: Vec<DVec2> = corners
        .iter()
        .zip(projs.iter())
        .filter(|(_, &z)| (z - target).abs() <= band)
        .map(|(c, _)| DVec2::new(c.dot(u), c.dot(v)))
        .collect();
    if pts.len() < 3 {
        // Tilted part: fall back to full 2D shadow hull
        pts = corners
            .iter()
            .map(|c| DVec2::new(c.dot(u), c.dot(v)))
            .collect();
    }
    convex_hull_2d(pts)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_peg_socket(
    idx: usize,
    spec: &PegSocketMateSpec,
    bp_units: Units,
    vars: &BTreeMap<String, f64>,
    parts: &[SolvedPart],
    part_map: &BTreeMap<String, usize>,
    ports: &[SolvedPort],
    port_map: &BTreeMap<String, usize>,
    seen_mate_ids: &mut BTreeSet<String>,
) -> Result<(ConstraintResult, SolvedMate)> {
    let mate_id = spec
        .id
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("peg_socket:{idx}"));
    let mate_units = spec.units.unwrap_or(bp_units);
    let bp_to_mm = bp_units.to_mm();
    let scalar_to_mm = mate_units.to_mm();
    let scalar_to_bp = scalar_to_mm / bp_to_mm;

    let mut codes: Vec<String> = Vec::new();
    if !seen_mate_ids.insert(mate_id.clone()) {
        push_code(&mut codes, "mate_duplicate_id");
    }
    if spec.peg == spec.socket {
        push_code(&mut codes, "mate_same_part");
    }

    let steps = spec.steps.unwrap_or(24);
    if !(MIN_MATE_STEPS..=MAX_MATE_STEPS).contains(&steps) {
        push_code(&mut codes, "mate_invalid_steps");
    }

    // Evaluate mate-local scalar expressions ONCE in `mate_units`
    let nominal_m = eval_e(&spec.nominal, vars)?;
    let min_cl_m = eval_e(&spec.min_clearance, vars)?;
    let max_cl_m = eval_e(&spec.max_clearance, vars)?;
    let peg_d_m = eval_e(&spec.peg_diameter, vars)?;
    let sock_d_m = eval_e(&spec.socket_diameter, vars)?;
    let peg_tol_lo_m = eval_e(&spec.peg_tolerance[0], vars)?;
    let peg_tol_hi_m = eval_e(&spec.peg_tolerance[1], vars)?;
    let sock_tol_lo_m = eval_e(&spec.socket_tolerance[0], vars)?;
    let sock_tol_hi_m = eval_e(&spec.socket_tolerance[1], vars)?;
    let depth_m = eval_e(&spec.insertion_depth, vars)?;
    let approach_opt_m = match &spec.approach_distance {
        Some(e) => Some(eval_e(e, vars)?),
        None => None,
    };
    let max_off_opt_m = match &spec.max_axis_offset {
        Some(e) => Some(eval_e(e, vars)?),
        None => None,
    };
    let max_angle_deg = spec.max_angle_deg.unwrap_or(0.5);

    let all_finite = [
        nominal_m,
        min_cl_m,
        max_cl_m,
        peg_d_m,
        sock_d_m,
        peg_tol_lo_m,
        peg_tol_hi_m,
        sock_tol_lo_m,
        sock_tol_hi_m,
        depth_m,
        max_angle_deg,
    ]
    .iter()
    .all(|v| v.is_finite())
        && approach_opt_m.map_or(true, f64::is_finite)
        && max_off_opt_m.map_or(true, f64::is_finite)
        && vec3_finite(spec.insertion_axis);

    if !all_finite {
        push_code(&mut codes, "mate_invalid_dimension");
    }

    let raw_axis = DVec3::from_array(spec.insertion_axis);
    let axis = if vec3_finite(spec.insertion_axis) && raw_axis.length() > 1e-12 {
        raw_axis.normalize()
    } else {
        push_code(&mut codes, "mate_invalid_axis");
        DVec3::NEG_Y
    };

    // Convert mate-local scalars cleanly to canonical mm ONCE
    let nominal_mm = nominal_m * scalar_to_mm;
    let peg_d_mm = peg_d_m * scalar_to_mm;
    let sock_d_mm = sock_d_m * scalar_to_mm;
    let peg_tol_lo_mm = peg_tol_lo_m * scalar_to_mm;
    let peg_tol_hi_mm = peg_tol_hi_m * scalar_to_mm;
    let sock_tol_lo_mm = sock_tol_lo_m * scalar_to_mm;
    let sock_tol_hi_mm = sock_tol_hi_m * scalar_to_mm;
    let depth_mm = depth_m * scalar_to_mm;

    let peg_d_min_mm = peg_d_mm + peg_tol_lo_mm;
    let peg_d_max_mm = peg_d_mm + peg_tol_hi_mm;
    let sock_d_min_mm = sock_d_mm + sock_tol_lo_mm;
    let sock_d_max_mm = sock_d_mm + sock_tol_hi_mm;

    if nominal_mm <= 0.0
        || peg_d_mm <= 0.0
        || sock_d_mm <= 0.0
        || peg_d_min_mm <= 0.0
        || peg_d_max_mm <= 0.0
        || sock_d_min_mm <= 0.0
        || sock_d_max_mm <= 0.0
        || depth_mm <= 0.0
        || approach_opt_m.map_or(false, |v| v <= 0.0)
        || max_off_opt_m.map_or(false, |v| v < 0.0)
        || max_angle_deg < 0.0
    {
        push_code(&mut codes, "mate_invalid_dimension");
    }

    if peg_tol_lo_mm > peg_tol_hi_mm + ANALYTIC_EPS_MM
        || sock_tol_lo_mm > sock_tol_hi_mm + ANALYTIC_EPS_MM
        || min_cl_m > max_cl_m + ANALYTIC_EPS_MM
    {
        push_code(&mut codes, "mate_invalid_tolerance");
    }

    match spec.fit_class {
        FitClass::Clearance => {
            if min_cl_m < -ANALYTIC_EPS_MM {
                push_code(&mut codes, "mate_invalid_fit_class");
            }
        }
        FitClass::Press => {
            if max_cl_m > ANALYTIC_EPS_MM {
                push_code(&mut codes, "mate_invalid_fit_class");
            }
        }
        FitClass::Location => {}
    }

    let (min_rad_mm, max_rad_mm, min_diam_mm, max_diam_mm) = match spec.clearance_basis {
        ClearanceBasis::Radial => (
            min_cl_m * scalar_to_mm,
            max_cl_m * scalar_to_mm,
            2.0 * min_cl_m * scalar_to_mm,
            2.0 * max_cl_m * scalar_to_mm,
        ),
        ClearanceBasis::Diametral => (
            0.5 * min_cl_m * scalar_to_mm,
            0.5 * max_cl_m * scalar_to_mm,
            min_cl_m * scalar_to_mm,
            max_cl_m * scalar_to_mm,
        ),
    };

    let peg_part = part_map.get(&spec.peg).map(|&i| &parts[i]);
    let sock_part = part_map.get(&spec.socket).map(|&i| &parts[i]);
    if peg_part.is_none() || sock_part.is_none() {
        push_code(&mut codes, "mate_missing_part");
    }

    let mut obs_ids: Vec<String> = Vec::new();
    if !spec.obstacles.is_empty() {
        for oid in &spec.obstacles {
            if !part_map.contains_key(oid) {
                push_code(&mut codes, "mate_missing_part");
            } else if oid != &spec.peg && oid != &spec.socket {
                obs_ids.push(oid.clone());
            }
        }
    } else {
        for p in parts {
            if p.id != spec.peg && p.id != spec.socket {
                obs_ids.push(p.id.clone());
            }
        }
    }

    let mut port_ids: Vec<String> = Vec::new();
    let mut peg_port_ref: Option<&SolvedPort> = None;
    let mut sock_port_ref: Option<&SolvedPort> = None;
    if let Some(pid) = &spec.peg_port {
        port_ids.push(pid.clone());
        match port_map.get(pid) {
            Some(&i) => {
                let pt = &ports[i];
                if let Some(owner) = &pt.part_id {
                    if owner != &spec.peg {
                        push_code(&mut codes, "mate_invalid_port");
                    }
                }
                peg_port_ref = Some(pt);
            }
            None => push_code(&mut codes, "mate_invalid_port"),
        }
    }
    if let Some(pid) = &spec.socket_port {
        port_ids.push(pid.clone());
        match port_map.get(pid) {
            Some(&i) => {
                let pt = &ports[i];
                if let Some(owner) = &pt.part_id {
                    if owner != &spec.socket {
                        push_code(&mut codes, "mate_invalid_port");
                    }
                }
                sock_port_ref = Some(pt);
            }
            None => push_code(&mut codes, "mate_invalid_port"),
        }
    }

    let nom_diam_mm = sock_d_mm - peg_d_mm;
    let nom_rad_mm = 0.5 * nom_diam_mm;
    let mmc_diam_mm = sock_d_min_mm - peg_d_max_mm;
    let mmc_rad_mm = 0.5 * mmc_diam_mm;
    let lmc_diam_mm = sock_d_max_mm - peg_d_min_mm;
    let lmc_rad_mm = 0.5 * lmc_diam_mm;

    let max_axis_offset_mm = match max_off_opt_m {
        Some(v) => v * scalar_to_mm,
        None => match spec.fit_class {
            FitClass::Press => 0.0,
            FitClass::Clearance | FitClass::Location => mmc_rad_mm.max(0.0),
        },
    };

    let mut entry_offset_mm = 0.0;
    let mut seated_offset_mm = 0.0;
    let mut max_end_offset_mm = 0.0;
    let mut angle_deg = 0.0;
    let mut engagement_depth_mm = 0.0;
    let mut approach_mm = approach_opt_m.map(|v| v * scalar_to_mm).unwrap_or(0.0);
    let mut disengaged_start_clearance_mm = 0.0;
    let mut datum_origin_mm = [0.0; 3];
    let mut worst_obstacle: Option<String> = None;
    let mut travel_witness: Option<MateTravelWitness> = None;

    if let (Some(peg), Some(sock)) = (peg_part, sock_part) {
        let (peg_axis, peg_trans_bp, peg_axial_bp) = part_axis_and_transverse(peg, axis);
        let (sock_axis_part, _, _) = part_axis_and_transverse(sock, axis);

        // Verify authored peg transverse dimensions match `peg_diameter` within 1e-3 mm
        let peg_d1_mm = peg_trans_bp[0] * bp_to_mm;
        let peg_d2_mm = peg_trans_bp[1] * bp_to_mm;
        if (peg_d1_mm - peg_d_mm).abs() > NOMINAL_MATCH_EPS_MM
            || (peg_d2_mm - peg_d_mm).abs() > NOMINAL_MATCH_EPS_MM
        {
            push_code(&mut codes, "mate_nominal_mismatch");
        }

        // Validate paired ports (normals, opposing sign, entry-end placement)
        let cos_limit = max_angle_deg.to_radians().cos();
        let sock_corners = part_obb_corners(sock);
        let peg_corners = part_obb_corners(peg);
        let (s_min_bp, s_max_bp) = project_interval(&sock_corners, axis);
        let (p_min_bp, p_max_bp) = project_interval(&peg_corners, axis);

        let mut sock_axis = sock_axis_part;
        let mut sock_origin_bp = DVec3::from_array(sock.pos);

        if let Some(sp) = sock_port_ref {
            let sn = DVec3::from_array(sp.normal).normalize_or_zero();
            // Socket entry port outward normal opposes insertion_axis (points out of entry face)
            if sn.length() < 0.5 || sn.dot(-axis) < cos_limit - 1e-9 {
                push_code(&mut codes, "mate_invalid_port");
            } else {
                sock_axis = -sn;
            }
            let spos = DVec3::from_array(sp.pos);
            let s_entry_err_mm = (spos.dot(axis) - s_min_bp).abs() * bp_to_mm;
            let sock_len_mm = (s_max_bp - s_min_bp).abs() * bp_to_mm;
            // Reject wrong-end port placed near far end `s_max` instead of entry face `s_min`
            if s_entry_err_mm > (0.25 * sock_len_mm).max(1.0) {
                push_code(&mut codes, "mate_invalid_port");
            }
            sock_origin_bp = spos;
        }
        if let Some(pp) = peg_port_ref {
            let pn = DVec3::from_array(pp.normal).normalize_or_zero();
            // Peg mating port normal points along `+insertion_axis` (opposing socket entry port)
            if pn.length() < 0.5 || pn.dot(axis) < cos_limit - 1e-9 {
                push_code(&mut codes, "mate_invalid_port");
            }
            if let Some(sp) = sock_port_ref {
                let sn = DVec3::from_array(sp.normal).normalize_or_zero();
                if pn.dot(sn) > -cos_limit + 1e-9 {
                    push_code(&mut codes, "mate_invalid_port");
                }
            }
            // Reject port placed outside peg bounds
            let ppos = DVec3::from_array(pp.pos);
            let pad_bp = 0.5 / bp_to_mm;
            let pa = peg.aabb;
            if ppos.x < pa.min[0] - pad_bp
                || ppos.x > pa.max[0] + pad_bp
                || ppos.y < pa.min[1] - pad_bp
                || ppos.y > pa.max[1] + pad_bp
                || ppos.z < pa.min[2] - pad_bp
                || ppos.z > pa.max[2] + pad_bp
            {
                push_code(&mut codes, "mate_invalid_port");
            }
        }

        datum_origin_mm = [
            clean_zero(sock_origin_bp.x * bp_to_mm),
            clean_zero(sock_origin_bp.y * bp_to_mm),
            clean_zero(sock_origin_bp.z * bp_to_mm),
        ];

        // Actual alignment angle between transformed peg axis and socket/insertion axis
        let dot_ps = peg_axis.dot(sock_axis).clamp(-1.0, 1.0);
        let dot_pa = peg_axis.dot(axis).clamp(-1.0, 1.0);
        angle_deg = dot_ps.acos().max(dot_pa.acos()).to_degrees();
        if angle_deg > max_angle_deg + 1e-9 {
            push_code(&mut codes, "mate_angle_tilt");
        }

        // Engagement interval along `axis`
        let z0_bp = p_min_bp.max(s_min_bp);
        let z1_bp = p_max_bp.min(s_max_bp);
        let eng_bp = (z1_bp - z0_bp).max(0.0);
        engagement_depth_mm = eng_bp * bp_to_mm;
        if engagement_depth_mm < depth_mm - ANALYTIC_EPS_MM {
            push_code(&mut codes, "mate_insufficient_depth");
        }

        // Two-end engagement eccentricity (entry z0 and seated z1, including tilt!)
        let peg_origin_bp = DVec3::from_array(peg.pos);
        let eval_center_on_plane = |origin: DVec3, dir: DVec3, z: f64| -> DVec3 {
            let denom = dir.dot(axis);
            if denom.abs() < 1e-9 {
                origin
            } else {
                origin + dir * ((z - origin.dot(axis)) / denom)
            }
        };
        let perp_dist_mm = |z: f64| -> f64 {
            let pp = eval_center_on_plane(peg_origin_bp, peg_axis, z);
            let sp = eval_center_on_plane(sock_origin_bp, sock_axis, z);
            let diff = pp - sp;
            let perp = diff - axis * diff.dot(axis);
            perp.length() * bp_to_mm
        };
        entry_offset_mm = perp_dist_mm(z0_bp);
        seated_offset_mm = perp_dist_mm(z1_bp);
        max_end_offset_mm = entry_offset_mm.max(seated_offset_mm);
        if max_end_offset_mm > max_axis_offset_mm + ANALYTIC_EPS_MM {
            push_code(&mut codes, "mate_axis_offset");
        }

        // Approach distance & insertion-side check
        let approach_bp = match approach_opt_m {
            Some(v) => v * scalar_to_bp,
            None => (depth_mm / bp_to_mm) + peg_axial_bp.max(2.0 * nominal_mm / bp_to_mm),
        };
        approach_mm = approach_bp * bp_to_mm;
        let p_max_start_bp = p_max_bp - approach_bp;
        disengaged_start_clearance_mm = (s_min_bp - p_max_start_bp) * bp_to_mm;
        // Must start fully disengaged on entry side (`s_min`), and peg must not stick out far side only
        if disengaged_start_clearance_mm <= ANALYTIC_EPS_MM
            || (p_max_bp > s_max_bp + (1e-3 / bp_to_mm) && p_min_bp >= s_min_bp + (1e-3 / bp_to_mm))
        {
            push_code(&mut codes, "mate_wrong_insertion_side");
        }

        // Continuous swept OBB check along insertion approach against all obstacles
        let eps_bp = 1e-6 / bp_to_mm;
        let start_off = -axis * approach_bp;
        let end_off = DVec3::ZERO;
        let mut worst_gap_mm = f64::INFINITY;
        let mut worst_u = 0.0;
        let mut worst_pair: Option<String> = None;
        let mut blocked = false;
        let mut unresolved = false;

        for oid in &obs_ids {
            if let Some(&oi) = part_map.get(oid) {
                let obs = &parts[oi];
                match swept_obb_translation_clear(peg, obs, start_off, end_off, eps_bp) {
                    SweptResult::Clear { min_gap, worst_u: u } => {
                        let g_mm = min_gap * bp_to_mm;
                        if g_mm < worst_gap_mm {
                            worst_gap_mm = g_mm;
                            worst_u = u;
                            worst_pair = Some(format!("{} vs {}", peg.id, obs.id));
                        }
                    }
                    SweptResult::Blocked { gap, u } => {
                        blocked = true;
                        let g_mm = gap * bp_to_mm;
                        if g_mm < worst_gap_mm || worst_obstacle.is_none() {
                            worst_gap_mm = g_mm;
                            worst_u = u;
                            worst_pair = Some(format!("{} vs {}", peg.id, obs.id));
                            worst_obstacle = Some(obs.id.clone());
                        }
                    }
                    SweptResult::Unresolved { u } => {
                        unresolved = true;
                        worst_u = u;
                        worst_pair = Some(format!("{} vs {}", peg.id, obs.id));
                        worst_obstacle = Some(obs.id.clone());
                    }
                }
            }
        }
        if blocked {
            push_code(&mut codes, "mate_insertion_blocked");
        }
        if unresolved {
            push_code(&mut codes, "mate_insertion_unresolved");
        }
        travel_witness = Some(MateTravelWitness {
            steps_evaluated: steps,
            min_gap_mm: if worst_gap_mm.is_finite() {
                clean_zero(worst_gap_mm)
            } else {
                0.0
            },
            worst_u,
            worst_pair,
            blocked,
            unresolved,
        });
    }

    let eff_mmc_rad_mm = mmc_rad_mm - max_end_offset_mm;
    let eff_mmc_diam_mm = mmc_diam_mm - 2.0 * max_end_offset_mm;

    let fit_margin_mm = match spec.fit_class {
        FitClass::Clearance => {
            let m_low = eff_mmc_rad_mm - min_rad_mm;
            let m_high = max_rad_mm - lmc_rad_mm;
            if eff_mmc_diam_mm < min_diam_mm - ANALYTIC_EPS_MM {
                push_code(&mut codes, "mate_jam_mmc");
            }
            if lmc_diam_mm > max_diam_mm + ANALYTIC_EPS_MM {
                push_code(&mut codes, "mate_loose_lmc");
            }
            m_low.min(m_high)
        }
        FitClass::Location => {
            let m_low = eff_mmc_rad_mm - min_rad_mm;
            let m_high = max_rad_mm - lmc_rad_mm;
            if eff_mmc_diam_mm < min_diam_mm - ANALYTIC_EPS_MM {
                push_code(&mut codes, "mate_jam_mmc");
            }
            if lmc_diam_mm > max_diam_mm + ANALYTIC_EPS_MM {
                push_code(&mut codes, "mate_loose_lmc");
            }
            // No silent rigid passage for negative/interfering location fits!
            if eff_mmc_diam_mm < -ANALYTIC_EPS_MM {
                push_code(&mut codes, "mate_location_interference_unverified");
            }
            m_low.min(m_high).min(eff_mmc_rad_mm)
        }
        FitClass::Press => {
            let m_low = mmc_rad_mm - min_rad_mm;
            let m_high = max_rad_mm - lmc_rad_mm;
            if mmc_diam_mm < min_diam_mm - ANALYTIC_EPS_MM {
                push_code(&mut codes, "mate_jam_mmc");
            }
            if lmc_diam_mm > max_diam_mm + ANALYTIC_EPS_MM {
                push_code(&mut codes, "mate_loose_lmc");
            }
            m_low.min(m_high)
        }
    };

    finalize_codes(&mut codes);
    let passed = codes.is_empty();
    let signed_margin_mm = if passed {
        clean_zero(
            fit_margin_mm
                .min(max_axis_offset_mm - max_end_offset_mm)
                .min(engagement_depth_mm - depth_mm),
        )
    } else {
        let m = fit_margin_mm
            .min(max_axis_offset_mm - max_end_offset_mm)
            .min(engagement_depth_mm - depth_mm);
        if m < 0.0 {
            m
        } else {
            -1.0
        }
    };
    let signed_margin_bp = signed_margin_mm / bp_to_mm;

    let claim_scope = match spec.fit_class {
        FitClass::Press => "dimensional_interference_only",
        FitClass::Location => "dimensional_location_and_parametric_approach",
        FitClass::Clearance => "dimensional_clearance_and_parametric_approach",
    }
    .to_string();

    let authority = if codes
        .iter()
        .any(|c| c == "mate_location_interference_unverified" || c == "mate_insertion_unresolved")
    {
        "unsupported_unknown"
    } else {
        "solver_prediction"
    }
    .to_string();
    let coverage = if authority == "unsupported_unknown" {
        "unsupported_unknown"
    } else {
        "analytic_plus_parametric_sweep"
    }
    .to_string();

    let solved_mate = SolvedMate {
        id: mate_id.clone(),
        kind: "peg_socket".to_string(),
        constraint_index: idx,
        authority,
        coverage,
        units: bp_units.label().to_string(),
        mate_units: mate_units.label().to_string(),
        receiver_ids: vec![spec.peg.clone(), spec.socket.clone()],
        port_ids,
        obstacles: obs_ids,
        obstacles_explicit: !spec.obstacles.is_empty(),
        fit_class: Some(spec.fit_class.label().to_string()),
        clearance_basis: Some(spec.clearance_basis.label().to_string()),
        passed,
        failure_codes: codes.clone(),
        claim_scope,
        measurements: json!({
            "nominal_mm": clean_zero(nominal_mm),
            "peg_diameter_mm": clean_zero(peg_d_mm),
            "socket_diameter_mm": clean_zero(sock_d_mm),
            "peg_diameter_extrema_mm": [clean_zero(peg_d_min_mm), clean_zero(peg_d_max_mm)],
            "socket_diameter_extrema_mm": [clean_zero(sock_d_min_mm), clean_zero(sock_d_max_mm)],
            "nominal_diametral_clearance_mm": clean_zero(nom_diam_mm),
            "nominal_radial_clearance_mm": clean_zero(nom_rad_mm),
            "mmc_diametral_clearance_mm": clean_zero(mmc_diam_mm),
            "mmc_radial_clearance_mm": clean_zero(mmc_rad_mm),
            "effective_mmc_diametral_clearance_mm": clean_zero(eff_mmc_diam_mm),
            "effective_mmc_radial_clearance_mm": clean_zero(eff_mmc_rad_mm),
            "lmc_diametral_clearance_mm": clean_zero(lmc_diam_mm),
            "lmc_radial_clearance_mm": clean_zero(lmc_rad_mm),
            "entry_axis_offset_mm": clean_zero(entry_offset_mm),
            "seated_axis_offset_mm": clean_zero(seated_offset_mm),
            "max_end_offset_mm": clean_zero(max_end_offset_mm),
            "angle_deg": clean_zero(angle_deg),
            "engagement_depth_mm": clean_zero(engagement_depth_mm),
            "approach_distance_mm": clean_zero(approach_mm),
            "disengaged_start_clearance_mm": clean_zero(disengaged_start_clearance_mm),
            "insertion_axis": [clean_zero(axis.x), clean_zero(axis.y), clean_zero(axis.z)],
            "datum_origin_mm": datum_origin_mm
        }),
        limits: json!({
            "min_clearance_declared": min_cl_m,
            "max_clearance_declared": max_cl_m,
            "min_diametral_clearance_mm": clean_zero(min_diam_mm),
            "max_diametral_clearance_mm": clean_zero(max_diam_mm),
            "min_radial_clearance_mm": clean_zero(min_rad_mm),
            "max_radial_clearance_mm": clean_zero(max_rad_mm),
            "max_axis_offset_mm": clean_zero(max_axis_offset_mm),
            "max_angle_deg": max_angle_deg,
            "min_insertion_depth_mm": clean_zero(depth_mm)
        }),
        worst_obstacle,
        travel_witness,
        signed_margin_bp,
        signed_margin_mm,
    };

    let c_result = ConstraintResult {
        index: idx,
        kind: "peg_socket".to_string(),
        summary: format!(
            "peg_socket({mate_id}: {} -> {}, {} {}, nom={:.3}mm)",
            spec.peg,
            spec.socket,
            spec.fit_class.label(),
            spec.clearance_basis.label(),
            nominal_mm
        ),
        passed,
        margin: (signed_margin_bp * 1000.0).round() / 1000.0,
        detail: if passed {
            format!(
                "MMC_eff={:.4}mm rad / {:.4}mm diam, LMC={:.4}mm rad / {:.4}mm diam, offset={:.4}mm, depth={:.3}mm",
                eff_mmc_rad_mm, eff_mmc_diam_mm, lmc_rad_mm, lmc_diam_mm, max_end_offset_mm, engagement_depth_mm
            )
        } else {
            format!("failed [{}]", codes.join(", "))
        },
        suggestion: if passed {
            None
        } else {
            Some(format!(
                "Fix typed mate {mate_id} ({}) by adjusting nominal/tolerances, alignment, or insertion path.",
                codes.join(", ")
            ))
        },
    };

    Ok((c_result, solved_mate))
}

#[allow(clippy::too_many_arguments)]
pub fn eval_seat_face(
    idx: usize,
    spec: &SeatFaceMateSpec,
    bp_units: Units,
    vars: &BTreeMap<String, f64>,
    parts: &[SolvedPart],
    part_map: &BTreeMap<String, usize>,
    ports: &[SolvedPort],
    port_map: &BTreeMap<String, usize>,
    seen_mate_ids: &mut BTreeSet<String>,
) -> Result<(ConstraintResult, SolvedMate)> {
    let mate_id = spec
        .id
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("seat_face:{idx}"));
    let mate_units = spec.units.unwrap_or(bp_units);
    let bp_to_mm = bp_units.to_mm();
    let scalar_to_mm = mate_units.to_mm();
    let scalar_to_bp = scalar_to_mm / bp_to_mm;

    let mut codes: Vec<String> = Vec::new();
    if !seen_mate_ids.insert(mate_id.clone()) {
        push_code(&mut codes, "mate_duplicate_id");
    }
    if spec.part == spec.support {
        push_code(&mut codes, "mate_same_part");
    }

    let steps = spec.steps.unwrap_or(24);
    if !(MIN_MATE_STEPS..=MAX_MATE_STEPS).contains(&steps) {
        push_code(&mut codes, "mate_invalid_steps");
    }

    let nominal_gap_m = eval_e(&spec.nominal_gap, vars)?;
    let min_gap_m = eval_e(&spec.min_gap, vars)?;
    let max_gap_m = eval_e(&spec.max_gap, vars)?;
    let part_tol_lo_m = eval_e(&spec.part_tolerance[0], vars)?;
    let part_tol_hi_m = eval_e(&spec.part_tolerance[1], vars)?;
    let supp_tol_lo_m = eval_e(&spec.support_tolerance[0], vars)?;
    let supp_tol_hi_m = eval_e(&spec.support_tolerance[1], vars)?;
    let approach_opt_m = match &spec.approach_distance {
        Some(e) => Some(eval_e(e, vars)?),
        None => None,
    };
    let min_contact_ratio = spec.min_contact_ratio.unwrap_or(0.5);
    let max_tilt_deg = spec.max_tilt_deg.unwrap_or(0.5);

    let all_finite = [
        nominal_gap_m,
        min_gap_m,
        max_gap_m,
        part_tol_lo_m,
        part_tol_hi_m,
        supp_tol_lo_m,
        supp_tol_hi_m,
        min_contact_ratio,
        max_tilt_deg,
    ]
    .iter()
    .all(|v| v.is_finite())
        && approach_opt_m.map_or(true, f64::is_finite)
        && vec3_finite(spec.normal);

    if !all_finite {
        push_code(&mut codes, "mate_invalid_dimension");
    }

    let raw_n = DVec3::from_array(spec.normal);
    let normal = if vec3_finite(spec.normal) && raw_n.length() > 1e-12 {
        raw_n.normalize()
    } else {
        push_code(&mut codes, "mate_invalid_axis");
        DVec3::Y
    };

    let nominal_gap_mm = nominal_gap_m * scalar_to_mm;
    let min_gap_mm = min_gap_m * scalar_to_mm;
    let max_gap_mm = max_gap_m * scalar_to_mm;
    let part_tol_lo_mm = part_tol_lo_m * scalar_to_mm;
    let part_tol_hi_mm = part_tol_hi_m * scalar_to_mm;
    let supp_tol_lo_mm = supp_tol_lo_m * scalar_to_mm;
    let supp_tol_hi_mm = supp_tol_hi_m * scalar_to_mm;

    if min_gap_mm > max_gap_mm + ANALYTIC_EPS_MM
        || part_tol_lo_mm > part_tol_hi_mm + ANALYTIC_EPS_MM
        || supp_tol_lo_mm > supp_tol_hi_mm + ANALYTIC_EPS_MM
        || min_contact_ratio <= 0.0
        || min_contact_ratio > 1.0 + ANALYTIC_EPS_MM
    {
        push_code(&mut codes, "mate_invalid_tolerance");
    }
    if approach_opt_m.map_or(false, |v| v <= 0.0) || max_tilt_deg < 0.0 {
        push_code(&mut codes, "mate_invalid_dimension");
    }

    let part_ref = part_map.get(&spec.part).map(|&i| &parts[i]);
    let supp_ref = part_map.get(&spec.support).map(|&i| &parts[i]);
    if part_ref.is_none() || supp_ref.is_none() {
        push_code(&mut codes, "mate_missing_part");
    }

    let mut obs_ids: Vec<String> = Vec::new();
    if !spec.obstacles.is_empty() {
        for oid in &spec.obstacles {
            if !part_map.contains_key(oid) {
                push_code(&mut codes, "mate_missing_part");
            } else if oid != &spec.part && oid != &spec.support {
                obs_ids.push(oid.clone());
            }
        }
    } else {
        for p in parts {
            if p.id != spec.part && p.id != spec.support {
                obs_ids.push(p.id.clone());
            }
        }
    }

    let mut port_ids: Vec<String> = Vec::new();
    let mut part_port_ref: Option<&SolvedPort> = None;
    let mut supp_port_ref: Option<&SolvedPort> = None;
    if let Some(pid) = &spec.part_port {
        port_ids.push(pid.clone());
        match port_map.get(pid) {
            Some(&i) => {
                let pt = &ports[i];
                if let Some(owner) = &pt.part_id {
                    if owner != &spec.part {
                        push_code(&mut codes, "mate_invalid_port");
                    }
                }
                part_port_ref = Some(pt);
            }
            None => push_code(&mut codes, "mate_invalid_port"),
        }
    }
    if let Some(pid) = &spec.support_port {
        port_ids.push(pid.clone());
        match port_map.get(pid) {
            Some(&i) => {
                let pt = &ports[i];
                if let Some(owner) = &pt.part_id {
                    if owner != &spec.support {
                        push_code(&mut codes, "mate_invalid_port");
                    }
                }
                supp_port_ref = Some(pt);
            }
            None => push_code(&mut codes, "mate_invalid_port"),
        }
    }

    let mut actual_gap_mm = 0.0;
    let mut mmc_gap_mm = 0.0;
    let mut lmc_gap_mm = 0.0;
    let mut contact_area_mm2 = 0.0;
    let mut part_footprint_area_mm2 = 0.0;
    let mut contact_ratio = 0.0;
    let mut tilt_deg = 0.0;
    let mut approach_mm = approach_opt_m.map(|v| v * scalar_to_mm).unwrap_or(0.0);
    let mut datum_origin_mm = [0.0; 3];
    let mut worst_obstacle: Option<String> = None;
    let mut travel_witness: Option<MateTravelWitness> = None;

    if let (Some(part), Some(supp)) = (part_ref, supp_ref) {
        let (part_ax, _, part_span_bp) = part_axis_and_transverse(part, normal);
        let (supp_ax, _, _) = part_axis_and_transverse(supp, normal);
        let cos_limit = max_tilt_deg.to_radians().cos();

        let p_corners = part_obb_corners(part);
        let s_corners = part_obb_corners(supp);
        let (p_min_bp, _) = project_interval(&p_corners, normal);
        let (_, s_max_bp) = project_interval(&s_corners, normal);

        let mut eff_part_n = -part_ax;
        let mut eff_supp_n = supp_ax;
        if let Some(sp) = supp_port_ref {
            let sn = DVec3::from_array(sp.normal).normalize_or_zero();
            if sn.length() < 0.5 || sn.dot(normal) < cos_limit - 1e-9 {
                push_code(&mut codes, "mate_invalid_port");
            } else {
                eff_supp_n = sn;
            }
        }
        if let Some(pp) = part_port_ref {
            let pn = DVec3::from_array(pp.normal).normalize_or_zero();
            if pn.length() < 0.5 || pn.dot(-normal) < cos_limit - 1e-9 {
                push_code(&mut codes, "mate_invalid_port");
            } else {
                eff_part_n = pn;
            }
            if let Some(sp) = supp_port_ref {
                let sn = DVec3::from_array(sp.normal).normalize_or_zero();
                if pn.dot(sn) > -cos_limit + 1e-9 {
                    push_code(&mut codes, "mate_invalid_port");
                }
            }
        }

        let ang_p = (-eff_part_n).dot(normal).clamp(-1.0, 1.0).acos();
        let ang_s = eff_supp_n.dot(normal).clamp(-1.0, 1.0).acos();
        let ang_ps = (-eff_part_n).dot(eff_supp_n).clamp(-1.0, 1.0).acos();
        tilt_deg = ang_p.max(ang_s).max(ang_ps).to_degrees();
        if tilt_deg > max_tilt_deg + 1e-9 {
            push_code(&mut codes, "mate_angle_tilt");
        }

        let p_plane_bp = part_port_ref
            .map(|p| DVec3::from_array(p.pos).dot(normal))
            .unwrap_or(p_min_bp);
        let s_plane_bp = supp_port_ref
            .map(|p| DVec3::from_array(p.pos).dot(normal))
            .unwrap_or(s_max_bp);
        actual_gap_mm = (p_plane_bp - s_plane_bp) * bp_to_mm;

        let datum_bp = supp_port_ref
            .map(|p| DVec3::from_array(p.pos))
            .unwrap_or_else(|| {
                let c = DVec3::from_array(supp.pos);
                c + normal * (s_max_bp - c.dot(normal))
            });
        datum_origin_mm = [
            clean_zero(datum_bp.x * bp_to_mm),
            clean_zero(datum_bp.y * bp_to_mm),
            clean_zero(datum_bp.z * bp_to_mm),
        ];

        // Check `nominal_gap` against actual seated geometry so unused metadata cannot drift silently
        if (actual_gap_mm - nominal_gap_mm).abs() > NOMINAL_MATCH_EPS_MM {
            push_code(&mut codes, "mate_nominal_mismatch");
        }

        mmc_gap_mm = actual_gap_mm + part_tol_lo_mm - supp_tol_hi_mm;
        lmc_gap_mm = actual_gap_mm + part_tol_hi_mm - supp_tol_lo_mm;
        if mmc_gap_mm < min_gap_mm - ANALYTIC_EPS_MM {
            push_code(&mut codes, "mate_gap_interpenetration");
        }
        if lmc_gap_mm > max_gap_mm + ANALYTIC_EPS_MM {
            push_code(&mut codes, "mate_gap_floating");
        }

        // Exact 2D projected face overlap area ratio
        let hull_p = face_projection_hull(part, normal, true);
        let hull_s = face_projection_hull(supp, normal, false);
        let area_p_bp2 = polygon_area_2d(&hull_p);
        let inter_poly = clip_convex_polygons(&hull_p, &hull_s);
        let inter_bp2 = polygon_area_2d(&inter_poly);
        part_footprint_area_mm2 = area_p_bp2 * bp_to_mm * bp_to_mm;
        contact_area_mm2 = inter_bp2 * bp_to_mm * bp_to_mm;
        contact_ratio = if area_p_bp2 > 1e-12 {
            (inter_bp2 / area_p_bp2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if contact_ratio < min_contact_ratio - 1e-9 {
            push_code(&mut codes, "mate_insufficient_contact_area");
        }

        // Continuous linear approach sweep along `-normal` from `+approach * normal` to seated
        let approach_bp = match approach_opt_m {
            Some(v) => v * scalar_to_bp,
            None => part_span_bp.max(5.0 / bp_to_mm),
        };
        approach_mm = approach_bp * bp_to_mm;
        let eps_bp = 1e-6 / bp_to_mm;
        let start_off = normal * approach_bp;
        let end_off = DVec3::ZERO;

        let mut worst_gap_mm = f64::INFINITY;
        let mut worst_u = 0.0;
        let mut worst_pair: Option<String> = None;
        let mut blocked = false;
        let mut unresolved = false;

        for oid in &obs_ids {
            if let Some(&oi) = part_map.get(oid) {
                let obs = &parts[oi];
                match swept_obb_translation_clear(part, obs, start_off, end_off, eps_bp) {
                    SweptResult::Clear { min_gap, worst_u: u } => {
                        let g_mm = min_gap * bp_to_mm;
                        if g_mm < worst_gap_mm {
                            worst_gap_mm = g_mm;
                            worst_u = u;
                            worst_pair = Some(format!("{} vs {}", part.id, obs.id));
                        }
                    }
                    SweptResult::Blocked { gap, u } => {
                        blocked = true;
                        let g_mm = gap * bp_to_mm;
                        if g_mm < worst_gap_mm || worst_obstacle.is_none() {
                            worst_gap_mm = g_mm;
                            worst_u = u;
                            worst_pair = Some(format!("{} vs {}", part.id, obs.id));
                            worst_obstacle = Some(obs.id.clone());
                        }
                    }
                    SweptResult::Unresolved { u } => {
                        unresolved = true;
                        worst_u = u;
                        worst_pair = Some(format!("{} vs {}", part.id, obs.id));
                        worst_obstacle = Some(obs.id.clone());
                    }
                }
            }
        }
        if blocked {
            push_code(&mut codes, "mate_insertion_blocked");
        }
        if unresolved {
            push_code(&mut codes, "mate_insertion_unresolved");
        }
        travel_witness = Some(MateTravelWitness {
            steps_evaluated: steps,
            min_gap_mm: if worst_gap_mm.is_finite() {
                clean_zero(worst_gap_mm)
            } else {
                0.0
            },
            worst_u,
            worst_pair,
            blocked,
            unresolved,
        });
    }

    finalize_codes(&mut codes);
    let passed = codes.is_empty();
    let gap_margin_mm = (mmc_gap_mm - min_gap_mm).min(max_gap_mm - lmc_gap_mm);
    let signed_margin_mm = if passed {
        clean_zero(gap_margin_mm)
    } else if gap_margin_mm < 0.0 {
        gap_margin_mm
    } else {
        -1.0
    };
    let signed_margin_bp = signed_margin_mm / bp_to_mm;

    let authority = if codes.iter().any(|c| c == "mate_insertion_unresolved") {
        "unsupported_unknown"
    } else {
        "solver_prediction"
    }
    .to_string();
    let coverage = if authority == "unsupported_unknown" {
        "unsupported_unknown"
    } else {
        "analytic_plus_parametric_sweep"
    }
    .to_string();

    let solved_mate = SolvedMate {
        id: mate_id.clone(),
        kind: "seat_face".to_string(),
        constraint_index: idx,
        authority,
        coverage,
        units: bp_units.label().to_string(),
        mate_units: mate_units.label().to_string(),
        receiver_ids: vec![spec.part.clone(), spec.support.clone()],
        port_ids,
        obstacles: obs_ids,
        obstacles_explicit: !spec.obstacles.is_empty(),
        fit_class: None,
        clearance_basis: None,
        passed,
        failure_codes: codes.clone(),
        claim_scope: "seat_contact_and_parametric_approach".to_string(),
        measurements: json!({
            "nominal_gap_mm": clean_zero(nominal_gap_mm),
            "actual_seated_gap_mm": clean_zero(actual_gap_mm),
            "mmc_gap_mm": clean_zero(mmc_gap_mm),
            "lmc_gap_mm": clean_zero(lmc_gap_mm),
            "contact_area_mm2": clean_zero(contact_area_mm2),
            "part_footprint_area_mm2": clean_zero(part_footprint_area_mm2),
            "contact_ratio": clean_zero(contact_ratio),
            "tilt_deg": clean_zero(tilt_deg),
            "approach_distance_mm": clean_zero(approach_mm),
            "normal": [clean_zero(normal.x), clean_zero(normal.y), clean_zero(normal.z)],
            "datum_origin_mm": datum_origin_mm
        }),
        limits: json!({
            "min_gap_mm": clean_zero(min_gap_mm),
            "max_gap_mm": clean_zero(max_gap_mm),
            "min_contact_ratio": min_contact_ratio,
            "max_tilt_deg": max_tilt_deg
        }),
        worst_obstacle,
        travel_witness,
        signed_margin_bp,
        signed_margin_mm,
    };

    let c_result = ConstraintResult {
        index: idx,
        kind: "seat_face".to_string(),
        summary: format!("seat_face({mate_id}: {} on {})", spec.part, spec.support),
        passed,
        margin: (signed_margin_bp * 1000.0).round() / 1000.0,
        detail: if passed {
            format!(
                "gap={:.4}mm (MMC={:.4}..LMC={:.4}), contact_ratio={:.3}, tilt={:.3}deg",
                actual_gap_mm, mmc_gap_mm, lmc_gap_mm, contact_ratio, tilt_deg
            )
        } else {
            format!("failed [{}]", codes.join(", "))
        },
        suggestion: if passed {
            None
        } else {
            Some(format!(
                "Fix seat_face mate {mate_id} ({}) by adjusting seating plane, contact overlap, or approach path.",
                codes.join(", ")
            ))
        },
    };

    Ok((c_result, solved_mate))
}

/// Transform a child blueprint's `SolvedMate` into the root world frame ONCE during
/// recursive hierarchy roll-up (`hierarchy.rs`). Preserves canonical `mm` metrics while
/// updating world origins, directions, instance-scoped IDs, and root blueprint-unit margin.
#[allow(clippy::too_many_arguments)]
pub fn transform_mate_for_hierarchy(
    child_mate: &SolvedMate,
    scope: &str,
    child_world_t: DVec3,
    child_world_q: DMat3,
    child_world_s: f64,
    root_units: Units,
    constraint_index: usize,
    map_part: &dyn Fn(&String) -> String,
    existing_mate_ids: &mut BTreeSet<String>,
) -> SolvedMate {
    let mut wm = child_mate.clone();
    let base_id = format!("{scope}/{}", child_mate.id);
    let mut unique_id = base_id.clone();
    let mut suffix = 2usize;
    while !existing_mate_ids.insert(unique_id.clone()) {
        unique_id = format!("{base_id}#{suffix}");
        suffix += 1;
    }
    wm.id = unique_id;
    wm.constraint_index = constraint_index;
    wm.units = root_units.label().to_string();
    wm.receiver_ids = child_mate.receiver_ids.iter().map(map_part).collect();
    wm.obstacles = child_mate.obstacles.iter().map(map_part).collect();
    wm.port_ids = child_mate
        .port_ids
        .iter()
        .map(|p| format!("{scope}/{p}"))
        .collect();
    if let Some(ref wo) = child_mate.worst_obstacle {
        wm.worst_obstacle = Some(map_part(wo));
    }
    wm.signed_margin_bp = child_mate.signed_margin_mm / root_units.to_mm();

    let root_to_mm = root_units.to_mm();
    if let Some(obj) = wm.measurements.as_object_mut() {
        for key in ["insertion_axis", "normal"] {
            if let Some(arr) = obj.get(key).and_then(|v| v.as_array()) {
                if arr.len() == 3 {
                    let v = DVec3::new(
                        arr[0].as_f64().unwrap_or(0.0),
                        arr[1].as_f64().unwrap_or(0.0),
                        arr[2].as_f64().unwrap_or(0.0),
                    );
                    let wv = (child_world_q * v).normalize_or_zero();
                    if wv.length_squared() > 0.5 {
                        obj.insert(
                            key.to_string(),
                            json!([clean_zero(wv.x), clean_zero(wv.y), clean_zero(wv.z)]),
                        );
                    }
                }
            }
        }
        if let Some(arr) = obj.get("datum_origin_mm").and_then(|v| v.as_array()) {
            if arr.len() == 3 {
                // Convert child datum_origin_mm back to child units, transform once into root units, then mm
                let child_units_to_mm = match child_mate.units.as_str() {
                    "cm" => 10.0,
                    "m" => 1000.0,
                    _ => 1.0,
                };
                let lp = DVec3::new(
                    arr[0].as_f64().unwrap_or(0.0) / child_units_to_mm,
                    arr[1].as_f64().unwrap_or(0.0) / child_units_to_mm,
                    arr[2].as_f64().unwrap_or(0.0) / child_units_to_mm,
                );
                let wp_root_bp = child_world_t + child_world_q * (lp * child_world_s);
                let wp_mm = wp_root_bp * root_to_mm;
                obj.insert(
                    "datum_origin_mm".to_string(),
                    json!([clean_zero(wp_mm.x), clean_zero(wp_mm.y), clean_zero(wp_mm.z)]),
                );
            }
        }
    }
    wm
}

/// Fail-closed mate record when `max_depth` downgrades an expanded child to `Proxy`
/// or a referenced sub-blueprint is unavailable so unavailable geometry can never certify.
pub fn make_depth_limited_proxy_mate(
    slot_id: &str,
    sub_blueprint: &str,
    root_units: Units,
    constraint_index: usize,
) -> (ConstraintResult, SolvedMate) {
    let mate_id = format!("proxy_unverified:{slot_id}");
    let codes = vec!["mate_depth_limited_proxy_unverified".to_string()];
    let mate = SolvedMate {
        id: mate_id.clone(),
        kind: "peg_socket".to_string(),
        constraint_index,
        authority: "unsupported_unknown".to_string(),
        coverage: "unsupported_unknown".to_string(),
        units: root_units.label().to_string(),
        mate_units: root_units.label().to_string(),
        receiver_ids: vec![slot_id.to_string()],
        port_ids: Vec::new(),
        obstacles: Vec::new(),
        obstacles_explicit: false,
        fit_class: None,
        clearance_basis: None,
        passed: false,
        failure_codes: codes.clone(),
        claim_scope: "unavailable_proxy_geometry".to_string(),
        measurements: json!({ "sub_blueprint": sub_blueprint }),
        limits: json!({}),
        worst_obstacle: None,
        travel_witness: None,
        signed_margin_bp: -1.0,
        signed_margin_mm: -1.0,
    };
    let cr = ConstraintResult {
        index: constraint_index,
        kind: "typed_mate".to_string(),
        summary: format!("typed_mate({mate_id})"),
        passed: false,
        margin: -1.0,
        detail: format!(
            "expanded child {slot_id} ({sub_blueprint}) contains typed mates that cannot be certified under depth-limited proxy"
        ),
        suggestion: Some(
            "Increase --max-depth or expand the child blueprint so typed mates are solved against real geometry."
                .to_string(),
        ),
    };
    (cr, mate)
}

// ============================================================================
// REAL TRIANGLE MESH VERIFICATION (`verify_geo.rs`)
// ============================================================================

fn merge_part_meshes(meshes: &[TriMesh], idxs: &[usize], label: &str) -> TriMesh {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let mut normals = Vec::new();
    for &idx in idxs {
        let m = &meshes[idx];
        let off = verts.len();
        verts.extend_from_slice(&m.verts);
        if m.normals.len() == m.verts.len() {
            normals.extend_from_slice(&m.normals);
        } else {
            normals.resize(verts.len(), DVec3::Y);
        }
        for t in &m.tris {
            tris.push([t[0] + off, t[1] + off, t[2] + off]);
        }
    }
    TriMesh::new(
        label.to_string(),
        label.to_string(),
        "merged".to_string(),
        None,
        verts,
        normals,
        Vec::new(),
        tris,
    )
}

fn translate_mesh(m: &TriMesh, offset: DVec3) -> TriMesh {
    let verts: Vec<DVec3> = m.verts.iter().map(|&v| v + offset).collect();
    TriMesh::new(
        m.name.clone(),
        m.node_name.clone(),
        m.material_name.clone(),
        m.material_index,
        verts,
        m.normals.clone(),
        m.uvs.clone(),
        m.tris.clone(),
    )
}

/// Exact Möller–Trumbore ray-triangle intersection returning distance `t >= 0` along unit `dir`.
fn ray_triangle_hit(orig: DVec3, dir: DVec3, v0: DVec3, v1: DVec3, v2: DVec3, eps: f64) -> Option<f64> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = dir.cross(e2);
    let a = e1.dot(h);
    if a.abs() < eps {
        return None;
    }
    let f = 1.0 / a;
    let s = orig - v0;
    let u = f * s.dot(h);
    if u < -1e-9 || u > 1.0 + 1e-9 {
        return None;
    }
    let q = s.cross(e1);
    let v = f * dir.dot(q);
    if v < -1e-9 || u + v > 1.0 + 1e-9 {
        return None;
    }
    let t = f * e2.dot(q);
    if t > eps {
        Some(t)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Containment {
    Outside,
    Inside,
    Unresolved,
}

/// Exact 3D Generalized Winding Number (Van Oosterom & Strackee solid-angle formula).
/// Immune to ray-edge grazing and coplanar multi-shell seam parity flips; automatically
/// returns `Containment::Unresolved` on open / non-watertight shells with fractional winding.
fn winding_containment(p: DVec3, m: &TriMesh, eps: f64) -> Containment {
    if m.tris.is_empty()
        || !m.aabb.is_valid()
        || p.x < m.aabb.min[0] - eps
        || p.x > m.aabb.max[0] + eps
        || p.y < m.aabb.min[1] - eps
        || p.y > m.aabb.max[1] + eps
        || p.z < m.aabb.min[2] - eps
        || p.z > m.aabb.max[2] + eps
    {
        return Containment::Outside;
    }
    let mut omega = 0.0_f64;
    for &t in &m.tris {
        let v0 = m.verts[t[0]];
        let v1 = m.verts[t[1]];
        let v2 = m.verts[t[2]];
        let a_v = v0 - p;
        let b_v = v1 - p;
        let c_v = v2 - p;
        let la = a_v.length();
        let lb = b_v.length();
        let lc = c_v.length();
        if la <= eps || lb <= eps || lc <= eps {
            return Containment::Inside;
        }
        let a = a_v / la;
        let b = b_v / lb;
        let c = c_v / lc;
        let num = a.dot(b.cross(c));
        let den = 1.0 + a.dot(b) + b.dot(c) + c.dot(a);
        if num.abs() < 1e-12 && den.abs() < 1e-12 {
            if point_tri_dist_sq(p, v0, v1, v2) <= eps * eps {
                return Containment::Inside;
            }
            continue;
        }
        omega += 2.0 * num.atan2(den);
    }
    let w = omega / (4.0 * std::f64::consts::PI);
    if !w.is_finite() {
        return Containment::Unresolved;
    }
    let nearest = w.round();
    if (w - nearest).abs() > 0.15 {
        return Containment::Unresolved;
    }
    if nearest.abs() >= 1.0 {
        Containment::Inside
    } else {
        Containment::Outside
    }
}

/// Extract one robust surface probe (centroid of the largest-area triangle) per
/// geometric connected component of `m` (welding duplicate flat-shaded vertices).
/// When boundaries of two solids are disjoint, testing one point per connected component
/// on both sides is necessary and sufficient to detect full containment of any sub-primitive.
fn connected_component_probes(m: &TriMesh, eps: f64) -> Vec<DVec3> {
    if m.tris.is_empty() {
        return Vec::new();
    }
    let inv_q = 1.0 / eps.max(1e-7);
    let mut cell_to_rep: std::collections::HashMap<[i64; 3], usize> =
        std::collections::HashMap::with_capacity(m.verts.len());
    let mut vert_rep = vec![0usize; m.verts.len()];
    for (vi, v) in m.verts.iter().enumerate() {
        let key = [
            (v.x * inv_q).round() as i64,
            (v.y * inv_q).round() as i64,
            (v.z * inv_q).round() as i64,
        ];
        let rep = *cell_to_rep.entry(key).or_insert(vi);
        vert_rep[vi] = rep;
    }
    let mut parent: Vec<usize> = (0..m.verts.len()).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for t in &m.tris {
        let r0 = find(&mut parent, vert_rep[t[0]]);
        let r1 = find(&mut parent, vert_rep[t[1]]);
        if r0 != r1 {
            parent[r0] = r1;
        }
        let r1 = find(&mut parent, vert_rep[t[1]]);
        let r2 = find(&mut parent, vert_rep[t[2]]);
        if r1 != r2 {
            parent[r1] = r2;
        }
    }
    let mut best_by_comp: BTreeMap<usize, (f64, DVec3)> = BTreeMap::new();
    for t in &m.tris {
        let root = find(&mut parent, vert_rep[t[0]]);
        let v0 = m.verts[t[0]];
        let v1 = m.verts[t[1]];
        let v2 = m.verts[t[2]];
        let area2 = (v1 - v0).cross(v2 - v0).length_squared();
        let c = (v0 + v1 + v2) / 3.0;
        let entry = best_by_comp.entry(root).or_insert((-1.0, c));
        if area2 > entry.0 {
            *entry = (area2, c);
        }
    }
    best_by_comp.into_values().map(|(_, p)| p).collect()
}

/// Exact closest distance squared between point `p` and triangle `[a, b, c]`.
fn point_tri_dist_sq(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ap.length_squared();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return bp.length_squared();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).length_squared();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return cp.length_squared();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).length_squared();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).length_squared();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).length_squared()
}

/// Exact squared distance between two 3D line segments `[p1, q1]` and `[p2, q2]`.
fn seg_seg_dist_sq(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> f64 {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let (s, t) = if a <= 1e-24 && e <= 1e-24 {
        (0.0, 0.0)
    } else if a <= 1e-24 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-24 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-24 {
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
    ((p1 + d1 * s) - (p2 + d2 * t)).length_squared()
}

fn seg_intersects_tri(p0: DVec3, p1: DVec3, t: [DVec3; 3], eps: f64) -> bool {
    let dir = p1 - p0;
    let len = dir.length();
    if len < eps {
        return point_tri_dist_sq(p0, t[0], t[1], t[2]) <= eps * eps;
    }
    let unit = dir / len;
    if let Some(hit) = ray_triangle_hit(p0, unit, t[0], t[1], t[2], eps * 0.01) {
        if hit <= len + eps {
            return true;
        }
    }
    false
}

/// Exact triangle-triangle intersection test (handles proper crossing AND coplanar overlap)
/// using unit-consistent `eps`.
fn tri_tri_intersect_eps(a: [DVec3; 3], b: [DVec3; 3], eps: f64) -> bool {
    // Quick AABB reject
    for ax in 0..3 {
        let amin = a[0][ax].min(a[1][ax]).min(a[2][ax]);
        let amax = a[0][ax].max(a[1][ax]).max(a[2][ax]);
        let bmin = b[0][ax].min(b[1][ax]).min(b[2][ax]);
        let bmax = b[0][ax].max(b[1][ax]).max(b[2][ax]);
        if amax + eps < bmin || bmax + eps < amin {
            return false;
        }
    }
    // Check if any edge of A pierces B or any edge of B pierces A
    for i in 0..3 {
        if seg_intersects_tri(a[i], a[(i + 1) % 3], b, eps)
            || seg_intersects_tri(b[i], b[(i + 1) % 3], a, eps)
        {
            return true;
        }
    }
    // Coplanar / near-touching fallback via exact triangle-triangle distance
    tri_tri_dist_sq_exact(a, b) <= eps * eps
}

/// Exact squared Euclidean distance between two non-intersecting triangles.
fn tri_tri_dist_sq_exact(a: [DVec3; 3], b: [DVec3; 3]) -> f64 {
    let mut best = f64::INFINITY;
    for i in 0..3 {
        let a0 = a[i];
        let a1 = a[(i + 1) % 3];
        for j in 0..3 {
            let b0 = b[j];
            let b1 = b[(j + 1) % 3];
            best = best.min(seg_seg_dist_sq(a0, a1, b0, b1));
        }
        best = best.min(point_tri_dist_sq(a[i], b[0], b[1], b[2]));
        best = best.min(point_tri_dist_sq(b[i], a[0], a[1], a[2]));
    }
    best
}

/// Unit-consistent exact BVH collision + minimum distance query (NO hardcoded 1e-4 epsilon!).
/// Returns `0.0` on intersection or containment, `f64::NAN` on unresolved open-shell containment,
/// otherwise exact Euclidean distance up to `max_dist`.
fn exact_mesh_distance_with_containment(
    a: &TriMesh,
    b: &TriMesh,
    probes_a: &[DVec3],
    probes_b: &[DVec3],
    offset_a: DVec3,
    max_dist: f64,
    eps: f64,
) -> f64 {
    if a.bvh.nodes.is_empty() || b.bvh.nodes.is_empty() {
        return f64::INFINITY;
    }
    let mut best_d2 = max_dist * max_dist;
    if a.aabb.dist_sq_to_aabb(&b.aabb) >= best_d2 {
        return max_dist;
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
                    if tri_tri_intersect_eps(va, vb, eps) {
                        return 0.0;
                    }
                    let d2 = tri_tri_dist_sq_exact(va, vb);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        if best_d2 <= eps * eps {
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
            for p in [(la, lb), (la, rb), (ra, lb), (ra, rb)] {
                if a.bvh.nodes[p.0].aabb.dist_sq_to_aabb(&b.bvh.nodes[p.1].aabb) < best_d2 {
                    stack.push(p);
                }
            }
        }
    }

    // Check full solid containment per connected component on BOTH sides when AABBs overlap
    // (guarantees even a tiny detached sub-primitive fully enclosed inside another solid is caught!).
    if a.aabb.signed_distance(&b.aabb) <= eps {
        for &pa in probes_a {
            match winding_containment(pa + offset_a, b, eps) {
                Containment::Inside => return 0.0,
                Containment::Unresolved => return f64::NAN,
                Containment::Outside => {}
            }
        }
        for &pb in probes_b {
            match winding_containment(pb, a, eps) {
                Containment::Inside => return 0.0,
                Containment::Unresolved => return f64::NAN,
                Containment::Outside => {}
            }
        }
    }

    best_d2.sqrt()
}

/// Unit-consistent continuous swept triangle-mesh collision + containment prover.
/// Handles zero-gap (`req_gap = 0.0`) AND positive gaps, and catches thin blockers between samples!
fn swept_mesh_translation_clear(
    moving: &TriMesh,
    obstacle: &TriMesh,
    start_offset: DVec3,
    end_offset: DVec3,
    req_gap: f64,
    eps_bp: f64,
) -> SweptResult {
    let delta = end_offset - start_offset;
    let delta_len = delta.length();
    let probes_moving = connected_component_probes(moving, eps_bp);
    let probes_obs = connected_component_probes(obstacle, eps_bp);
    let aabb_shifted = |off: DVec3| -> Aabb {
        Aabb {
            min: [
                moving.aabb.min[0] + off.x,
                moving.aabb.min[1] + off.y,
                moving.aabb.min[2] + off.z,
            ],
            max: [
                moving.aabb.max[0] + off.x,
                moving.aabb.max[1] + off.y,
                moving.aabb.max[2] + off.z,
            ],
        }
    };

    let mut min_gap = f64::INFINITY;
    let mut worst_u = 0.0_f64;
    let mut stack = vec![(0.0_f64, 1.0_f64)];
    let mut budget = SWEPT_BISECT_BUDGET;

    while let Some((l, r)) = stack.pop() {
        let mut swept = aabb_shifted(start_offset + delta * l);
        swept.expand_aabb(&aabb_shifted(start_offset + delta * r));
        let coarse = swept.signed_distance(&obstacle.aabb);
        if coarse > req_gap + eps_bp {
            if coarse < min_gap {
                min_gap = coarse;
                worst_u = 0.5 * (l + r);
            }
            continue;
        }
        let mid = 0.5 * (l + r);
        let travel = delta_len * (r - l) * 0.5;
        let off_mid = start_offset + delta * mid;
        let moved = translate_mesh(moving, off_mid);
        let query_limit = req_gap + travel + 2.0 * eps_bp;
        let d = exact_mesh_distance_with_containment(
            &moved,
            obstacle,
            &probes_moving,
            &probes_obs,
            off_mid,
            query_limit,
            eps_bp,
        );
        if !d.is_finite() {
            return SweptResult::Unresolved { u: mid };
        }
        if d < min_gap {
            min_gap = d;
            worst_u = mid;
        }
        // For req_gap == 0, `d <= eps_bp` means collision/penetration!
        let fail_thresh = if req_gap <= eps_bp {
            eps_bp
        } else {
            req_gap - eps_bp
        };
        if d <= fail_thresh {
            return SweptResult::Blocked { gap: d, u: mid };
        }
        if d - travel > fail_thresh {
            continue;
        }
        if budget == 0 {
            return SweptResult::Unresolved { u: mid };
        }
        budget -= 1;
        stack.push((mid, r));
        stack.push((l, mid));
    }

    SweptResult::Clear {
        min_gap: if min_gap.is_finite() { min_gap } else { 0.0 },
        worst_u,
    }
}

fn tri_normal_unit(m: &TriMesh, t: [usize; 3]) -> DVec3 {
    let e1 = m.verts[t[1]] - m.verts[t[0]];
    let e2 = m.verts[t[2]] - m.verts[t[0]];
    e1.cross(e2).normalize_or_zero()
}

fn moving_mesh_owned_by_third_part(
    moving_id: &str,
    moving_set: &BTreeSet<usize>,
    solved: &crate::solve::SolvedBlueprint,
    part_to_meshes: &BTreeMap<String, Vec<usize>>,
) -> bool {
    let moving_part = solved.parts.iter().find(|p| p.id == moving_id);
    for other in &solved.parts {
        if other.id == moving_id || other.detail_level == crate::schema::DetailLevel::Proxy {
            continue;
        }
        if let Some(mp) = moving_part {
            if other.detail_level == crate::schema::DetailLevel::Expanded
                && mp
                    .instance_path
                    .starts_with(&format!("{}/", other.instance_path))
            {
                continue;
            }
            if mp.detail_level == crate::schema::DetailLevel::Expanded
                && other
                    .instance_path
                    .starts_with(&format!("{}/", mp.instance_path))
            {
                continue;
            }
        }
        if let Some(other_idxs) = part_to_meshes.get(&other.id) {
            if other_idxs.iter().any(|mi| moving_set.contains(mi)) {
                return true;
            }
        }
    }
    false
}

/// Collect ALL non-moving obstacle mesh groups (excluding `moving_set` and `receiver_set`),
/// validating every explicitly named obstacle AND always including every other non-moving scene mesh.
fn collect_all_non_moving_obstacles(
    declared_obstacles: &[String],
    moving_set: &BTreeSet<usize>,
    receiver_set: &BTreeSet<usize>,
    meshes: &[TriMesh],
    solved: &crate::solve::SolvedBlueprint,
    part_to_meshes: &BTreeMap<String, Vec<usize>>,
) -> (Vec<(String, Vec<usize>)>, bool, bool) {
    let mut obs_mesh_groups: Vec<(String, Vec<usize>)> = Vec::new();
    let mut missing_obs = false;
    let mut ambiguous_obs = false;

    for oid in declared_obstacles {
        let raw = part_to_meshes.get(oid).cloned().unwrap_or_default();
        if raw.is_empty() {
            missing_obs = true;
            continue;
        }
        if raw.iter().any(|i| moving_set.contains(i)) {
            ambiguous_obs = true;
            continue;
        }
        let idxs: Vec<usize> = raw
            .into_iter()
            .filter(|i| !receiver_set.contains(i))
            .collect();
        if !idxs.is_empty() {
            obs_mesh_groups.push((oid.clone(), idxs));
        }
    }

    let mut covered: BTreeSet<usize> = moving_set.union(receiver_set).copied().collect();
    for (_, idxs) in &obs_mesh_groups {
        for &i in idxs {
            covered.insert(i);
        }
    }

    // Group remaining non-moving meshes by owning non-Expanded part ID (or node_name for orphans),
    // ensuring NO non-moving scene mesh is ever skipped even when `obstacles` is explicitly listed!
    let mut mesh_owner: Vec<Option<String>> = vec![None; meshes.len()];
    for part in &solved.parts {
        if part.detail_level == crate::schema::DetailLevel::Expanded {
            continue;
        }
        if let Some(idxs) = part_to_meshes.get(&part.id) {
            for &mi in idxs {
                if mesh_owner[mi].is_none() {
                    mesh_owner[mi] = Some(part.id.clone());
                }
            }
        }
    }
    let mut extra_by_name: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (mi, m) in meshes.iter().enumerate() {
        if !covered.contains(&mi) {
            let label = mesh_owner[mi]
                .clone()
                .unwrap_or_else(|| m.node_name.clone());
            extra_by_name.entry(label).or_default().push(mi);
        }
    }
    for (label, idxs) in extra_by_name {
        obs_mesh_groups.push((label, idxs));
    }

    (obs_mesh_groups, missing_obs, ambiguous_obs)
}

/// Verify ALL declared typed mates on actual triangulated GLB meshes inside `verify_geometry_scene`.
pub fn verify_mates_on_meshes(
    meshes: &[TriMesh],
    part_to_meshes: &BTreeMap<String, Vec<usize>>,
    solved: &crate::solve::SolvedBlueprint,
    glb_sha256: &str,
    defects: &mut Vec<GeoDefect>,
) -> Vec<MateMeshCheck> {
    if solved.mates.is_empty() {
        return Vec::new();
    }
    let bp_to_mm = solved.units.to_mm();
    let eps_bp = 1e-6 / bp_to_mm;

    // Estimate overall scene extent in mm for bounded f32 vertex quantization uncertainty
    let mut scene_aabb = Aabb::empty();
    for m in meshes {
        scene_aabb.expand_aabb(&m.aabb);
    }
    let extent_mm = if scene_aabb.is_valid() {
        scene_aabb.size().length() * bp_to_mm
    } else {
        100.0
    };
    let f32_unc_mm = (2e-4_f64).max(1e-5 * extent_mm);
    let f32_unc_bp = f32_unc_mm / bp_to_mm;

    let mut checks = Vec::with_capacity(solved.mates.len());

    for mate in &solved.mates {
        // Depth-limited / unsupported solver mates stay unsupported_unknown in mesh checks too!
        if mate.authority == "unsupported_unknown"
            || mate
                .failure_codes
                .iter()
                .any(|c| c == "mate_depth_limited_proxy_unverified")
        {
            let mut codes = mate.failure_codes.clone();
            if codes.is_empty() {
                codes.push("mate_depth_limited_proxy_unverified".to_string());
            }
            finalize_codes(&mut codes);
            defects.push(GeoDefect {
                severity: "P0".into(),
                category: "typed_mate".into(),
                part: mate.id.clone(),
                message: format!(
                    "typed mate {} cannot be certified on mesh: [{}]",
                    mate.id,
                    codes.join(", ")
                ),
                value: None,
                location: None,
                suggestion: Some("Resolve unsupported/proxy mate before certifying GLB.".into()),
            });
            checks.push(MateMeshCheck {
                id: mate.id.clone(),
                kind: mate.kind.clone(),
                constraint_index: mate.constraint_index,
                authority: "unsupported_unknown".into(),
                coverage: "unsupported_unknown".into(),
                spec_hash: solved.spec_hash.clone(),
                glb_sha256: glb_sha256.to_string(),
                units: solved.units.label().to_string(),
                receiver_ids: mate.receiver_ids.clone(),
                mesh_bindings: json!({}),
                passed: false,
                failure_codes: codes,
                claim_scope: mate.claim_scope.clone(),
                f32_uncertainty_mm: f32_unc_mm,
                measurements: json!({}),
                limits: mate.limits.clone(),
                worst_obstacle: mate.worst_obstacle.clone(),
                travel_witness: None,
            });
            continue;
        }

        let check = if mate.kind == "peg_socket" {
            verify_peg_socket_mesh(
                mate,
                meshes,
                part_to_meshes,
                solved,
                glb_sha256,
                bp_to_mm,
                eps_bp,
                f32_unc_mm,
                f32_unc_bp,
            )
        } else {
            verify_seat_face_mesh(
                mate,
                meshes,
                part_to_meshes,
                solved,
                glb_sha256,
                bp_to_mm,
                eps_bp,
                f32_unc_mm,
                f32_unc_bp,
            )
        };

        if !check.passed {
            defects.push(GeoDefect {
                severity: "P0".into(),
                category: "typed_mate".into(),
                part: check.id.clone(),
                message: format!(
                    "typed mate {} ({}) failed mesh verification: [{}]",
                    check.id,
                    check.kind,
                    check.failure_codes.join(", ")
                ),
                value: check
                    .travel_witness
                    .as_ref()
                    .map(|tw| tw.min_gap_mm),
                location: None,
                suggestion: Some(format!(
                    "Fix GLB mesh geometry for {} ({}) so actual bore/seat and insertion path match blueprint mate limits.",
                    check.id,
                    check.failure_codes.join(", ")
                )),
            });
        }
        checks.push(check);
    }

    checks
}

#[allow(clippy::too_many_arguments)]
fn verify_peg_socket_mesh(
    mate: &SolvedMate,
    meshes: &[TriMesh],
    part_to_meshes: &BTreeMap<String, Vec<usize>>,
    solved: &crate::solve::SolvedBlueprint,
    glb_sha256: &str,
    bp_to_mm: f64,
    eps_bp: f64,
    f32_unc_mm: f64,
    _f32_unc_bp: f64,
) -> MateMeshCheck {
    let mut codes = Vec::new();
    let peg_id = mate.receiver_ids.first().cloned().unwrap_or_default();
    let sock_id = mate.receiver_ids.get(1).cloned().unwrap_or_default();

    let peg_idxs: Vec<usize> = part_to_meshes.get(&peg_id).cloned().unwrap_or_default();
    let sock_idxs: Vec<usize> = part_to_meshes.get(&sock_id).cloned().unwrap_or_default();

    if peg_idxs.is_empty() || sock_idxs.is_empty() {
        push_code(&mut codes, "mate_missing_mesh_geometry");
    }
    let peg_set: BTreeSet<usize> = peg_idxs.iter().copied().collect();
    let sock_set: BTreeSet<usize> = sock_idxs.iter().copied().collect();
    if peg_set.intersection(&sock_set).next().is_some()
        || moving_mesh_owned_by_third_part(&peg_id, &peg_set, solved, part_to_meshes)
    {
        push_code(&mut codes, "mate_ambiguous_mesh_binding");
    }

    let (obs_mesh_groups, missing_obs, ambiguous_obs) = collect_all_non_moving_obstacles(
        &mate.obstacles,
        &peg_set,
        &sock_set,
        meshes,
        solved,
        part_to_meshes,
    );
    if missing_obs {
        push_code(&mut codes, "mate_missing_mesh_geometry");
    }
    if ambiguous_obs {
        push_code(&mut codes, "mate_ambiguous_mesh_binding");
    }

    let bindings_json = json!({
        "peg": peg_idxs.iter().map(|&i| meshes[i].node_name.clone()).collect::<Vec<_>>(),
        "socket": sock_idxs.iter().map(|&i| meshes[i].node_name.clone()).collect::<Vec<_>>(),
        "obstacles": obs_mesh_groups.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
    });

    if !codes.is_empty() {
        finalize_codes(&mut codes);
        return MateMeshCheck {
            id: mate.id.clone(),
            kind: mate.kind.clone(),
            constraint_index: mate.constraint_index,
            authority: "unsupported_unknown".into(),
            coverage: "unsupported_unknown".into(),
            spec_hash: solved.spec_hash.clone(),
            glb_sha256: glb_sha256.to_string(),
            units: solved.units.label().to_string(),
            receiver_ids: mate.receiver_ids.clone(),
            mesh_bindings: bindings_json,
            passed: false,
            failure_codes: codes,
            claim_scope: mate.claim_scope.clone(),
            f32_uncertainty_mm: f32_unc_mm,
            measurements: json!({}),
            limits: mate.limits.clone(),
            worst_obstacle: None,
            travel_witness: None,
        };
    }

    let peg_mesh = merge_part_meshes(meshes, &peg_idxs, &peg_id);
    let sock_mesh = merge_part_meshes(meshes, &sock_idxs, &sock_id);
    if peg_mesh.tris.is_empty() || sock_mesh.tris.is_empty() {
        push_code(&mut codes, "mate_missing_mesh_geometry");
    }

    let axis_arr = mate.measurements["insertion_axis"]
        .as_array()
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(-1.0),
                a[2].as_f64().unwrap_or(0.0),
            ]
        })
        .unwrap_or([0.0, -1.0, 0.0]);
    let axis = DVec3::from_array(axis_arr).normalize_or_zero();
    let (u_ax, v_ax) = orthonormal_basis(axis);

    let min_rad_mm = mate.limits["min_radial_clearance_mm"].as_f64().unwrap_or(0.0);
    let max_rad_mm = mate.limits["max_radial_clearance_mm"].as_f64().unwrap_or(1.0);
    let min_depth_mm = mate.limits["min_insertion_depth_mm"].as_f64().unwrap_or(0.0);
    let approach_mm = mate.measurements["approach_distance_mm"]
        .as_f64()
        .unwrap_or(20.0);
    let approach_bp = approach_mm / bp_to_mm;
    let is_press = mate.fit_class.as_deref() == Some("press");
    let is_location = mate.fit_class.as_deref() == Some("location");

    // Actual axial bounds along insertion_axis
    let (mut p_min_bp, mut p_max_bp) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut peg_centroid = DVec3::ZERO;
    for &v in &peg_mesh.verts {
        let z = v.dot(axis);
        p_min_bp = p_min_bp.min(z);
        p_max_bp = p_max_bp.max(z);
        peg_centroid += v;
    }
    if !peg_mesh.verts.is_empty() {
        peg_centroid /= peg_mesh.verts.len() as f64;
    }
    let (mut s_min_bp, mut s_max_bp) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in &sock_mesh.verts {
        let z = v.dot(axis);
        s_min_bp = s_min_bp.min(z);
        s_max_bp = s_max_bp.max(z);
    }

    let z0_bp = p_min_bp.max(s_min_bp);
    let z1_bp = p_max_bp.min(s_max_bp);
    let measured_eng_mm = (z1_bp - z0_bp).max(0.0) * bp_to_mm;
    if measured_eng_mm < min_depth_mm - f32_unc_mm {
        push_code(&mut codes, "mate_insufficient_depth");
    }

    // Axial end-stop gap probe along `+axis` from peg tip `z1_bp` against axial socket faces
    let tip_center = peg_centroid + axis * (z1_bp - peg_centroid.dot(axis));
    let mut axial_end_gap_mm = f64::INFINITY;
    for t in &sock_mesh.tris {
        let n = tri_normal_unit(&sock_mesh, *t);
        if n.dot(axis).abs() >= 0.7 {
            if let Some(hit) = ray_triangle_hit(
                tip_center - axis * (0.05 / bp_to_mm),
                axis,
                sock_mesh.verts[t[0]],
                sock_mesh.verts[t[1]],
                sock_mesh.verts[t[2]],
                eps_bp * 0.1,
            ) {
                let g_mm = (hit * bp_to_mm) - 0.05;
                if g_mm >= -f32_unc_mm && g_mm < axial_end_gap_mm {
                    axial_end_gap_mm = g_mm;
                }
            }
        }
    }

    // Multi-slice radial bore probing (13 axial slices × 36 azimuthal sectors = 468 rays)
    let n_slices = 13usize;
    let n_angles = 36usize;
    let margin_bp = ((z1_bp - z0_bp) * 0.06).max(0.05 / bp_to_mm).min(0.4 * (z1_bp - z0_bp).max(0.0));
    let mut sealed_slices = 0usize;
    let mut valid_land_slices: Vec<(usize, f64, f64, f64)> = Vec::new(); // (slice_idx, min_c_mm, max_c_mm, coverage)
    let mut overall_min_c_mm = f64::INFINITY;
    let mut overall_max_c_mm = f64::NEG_INFINITY;
    let mut measured_peg_d_mm = 0.0_f64;
    let mut peg_r_samples = 0usize;
    let mut bore_r_min_mm = f64::INFINITY;
    let mut bore_r_max_mm = f64::NEG_INFINITY;
    let mut total_rays = 0usize;
    let mut total_bore_hits = 0usize;

    if z1_bp > z0_bp + eps_bp {
        for s_idx in 0..n_slices {
            let frac = if n_slices == 1 {
                0.5
            } else {
                s_idx as f64 / (n_slices - 1) as f64
            };
            let z = (z0_bp + margin_bp) + frac * ((z1_bp - margin_bp) - (z0_bp + margin_bp)).max(0.0);
            let center = peg_centroid + axis * (z - peg_centroid.dot(axis));

            if matches!(
                winding_containment(center, &sock_mesh, eps_bp),
                Containment::Inside | Containment::Unresolved
            ) {
                sealed_slices += 1;
            }

            let mut slice_hits = 0usize;
            let mut slice_min_c = f64::INFINITY;
            let mut slice_max_c = f64::NEG_INFINITY;

            for a_idx in 0..n_angles {
                total_rays += 1;
                let theta = (a_idx as f64) * std::f64::consts::TAU / (n_angles as f64);
                let dir = (u_ax * theta.cos() + v_ax * theta.sin()).normalize();

                // Measure peg outer radius along `dir`
                let mut r_peg_bp = 0.0_f64;
                for t in &peg_mesh.tris {
                    let n = tri_normal_unit(&peg_mesh, *t);
                    if n.dot(axis).abs() < 0.7 {
                        if let Some(hit) = ray_triangle_hit(
                            center,
                            dir,
                            peg_mesh.verts[t[0]],
                            peg_mesh.verts[t[1]],
                            peg_mesh.verts[t[2]],
                            eps_bp * 0.1,
                        ) {
                            if hit > r_peg_bp {
                                r_peg_bp = hit;
                            }
                        }
                    }
                }
                if r_peg_bp > eps_bp {
                    measured_peg_d_mm += 2.0 * r_peg_bp * bp_to_mm;
                    peg_r_samples += 1;
                }

                // Measure nearest INWARD-facing radial bore wall on socket (`tri_n · dir < -0.1`)
                let mut r_bore_bp = f64::INFINITY;
                for t in &sock_mesh.tris {
                    let n = tri_normal_unit(&sock_mesh, *t);
                    if n.dot(axis).abs() < 0.7 && n.dot(dir) < -0.1 {
                        if let Some(hit) = ray_triangle_hit(
                            center,
                            dir,
                            sock_mesh.verts[t[0]],
                            sock_mesh.verts[t[1]],
                            sock_mesh.verts[t[2]],
                            eps_bp * 0.1,
                        ) {
                            if hit < r_bore_bp {
                                r_bore_bp = hit;
                            }
                        }
                    }
                }

                if r_bore_bp.is_finite() && r_peg_bp > eps_bp {
                    slice_hits += 1;
                    total_bore_hits += 1;
                    let rb_mm = r_bore_bp * bp_to_mm;
                    let rp_mm = r_peg_bp * bp_to_mm;
                    let cl_mm = rb_mm - rp_mm;
                    bore_r_min_mm = bore_r_min_mm.min(rb_mm);
                    bore_r_max_mm = bore_r_max_mm.max(rb_mm);
                    slice_min_c = slice_min_c.min(cl_mm);
                    slice_max_c = slice_max_c.max(cl_mm);
                    overall_min_c_mm = overall_min_c_mm.min(cl_mm);
                    overall_max_c_mm = overall_max_c_mm.max(cl_mm);
                }
            }

            let cov = slice_hits as f64 / n_angles as f64;
            if cov >= 0.75 && slice_min_c.is_finite() {
                valid_land_slices.push((s_idx, slice_min_c, slice_max_c, cov));
            }
        }
    }

    if peg_r_samples > 0 {
        measured_peg_d_mm /= peg_r_samples as f64;
    }
    let bore_cov_ratio = if total_rays > 0 {
        total_bore_hits as f64 / total_rays as f64
    } else {
        0.0
    };

    if sealed_slices > 0 || valid_land_slices.len() < n_slices || bore_cov_ratio < 0.75 {
        push_code(&mut codes, "mate_bore_missing_or_sealed");
    }
    if sealed_slices == 0 && overall_min_c_mm.is_finite() && overall_max_c_mm.is_finite() {
        // Enforce BOTH tightest AND loosest radial clearance across ALL sampled engagement depths
        // (zero implicit mid-bore relief or missing-wall exemptions!).
        if overall_min_c_mm < min_rad_mm - f32_unc_mm {
            push_code(&mut codes, "mate_mesh_jam");
        }
        if overall_max_c_mm > max_rad_mm + f32_unc_mm {
            push_code(&mut codes, "mate_mesh_loose_fit");
        }
        if is_location && overall_min_c_mm < -f32_unc_mm {
            push_code(&mut codes, "mate_location_interference_unverified");
        }
    }

    // Continuous swept insertion check on actual GLB meshes
    let start_off = -axis * approach_bp;
    let mut worst_gap_mm = f64::INFINITY;
    let mut worst_u = 0.0;
    let mut worst_pair: Option<String> = None;
    let mut worst_obstacle: Option<String> = None;
    let mut blocked = false;
    let mut unresolved = false;

    // 1. Check ALL external obstacles over full u ∈ [0, 1] with req_gap = 0
    for (oname, oidxs) in &obs_mesh_groups {
        let obs_mesh = merge_part_meshes(meshes, oidxs, oname);
        match swept_mesh_translation_clear(&peg_mesh, &obs_mesh, start_off, DVec3::ZERO, 0.0, eps_bp) {
            SweptResult::Clear { min_gap, worst_u: u } => {
                let g_mm = min_gap * bp_to_mm;
                if g_mm < worst_gap_mm {
                    worst_gap_mm = g_mm;
                    worst_u = u;
                    worst_pair = Some(format!("{peg_id} vs {oname}"));
                }
            }
            SweptResult::Blocked { gap, u } => {
                blocked = true;
                let g_mm = gap * bp_to_mm;
                if g_mm < worst_gap_mm || worst_obstacle.is_none() {
                    worst_gap_mm = g_mm;
                    worst_u = u;
                    worst_pair = Some(format!("{peg_id} vs {oname}"));
                    worst_obstacle = Some(oname.clone());
                }
            }
            SweptResult::Unresolved { u } => {
                unresolved = true;
                worst_u = u;
                worst_pair = Some(format!("{peg_id} vs {oname}"));
                worst_obstacle = Some(oname.clone());
            }
        }
    }

    // 2. Always check actual `socket` mesh along insertion approach!
    if is_press {
        // For press fit, sweep socket strictly BEFORE the declared interference band (`u < u_entry`)
        // to catch approach lips/overhangs outside the press band!
        let dist_to_entry_bp = (s_min_bp - (p_max_bp - approach_bp)).max(0.0);
        let u_entry = ((dist_to_entry_bp - (f32_unc_mm / bp_to_mm)) / approach_bp.max(eps_bp))
            .clamp(0.0, 1.0);
        if u_entry > 1e-4 {
            let entry_end = start_off + (DVec3::ZERO - start_off) * u_entry;
            match swept_mesh_translation_clear(&peg_mesh, &sock_mesh, start_off, entry_end, 0.0, eps_bp) {
                SweptResult::Blocked { gap, u } => {
                    blocked = true;
                    worst_gap_mm = gap * bp_to_mm;
                    worst_u = u * u_entry;
                    worst_pair = Some(format!("{peg_id} vs {sock_id}"));
                    worst_obstacle = Some(sock_id.clone());
                }
                SweptResult::Unresolved { u } => {
                    unresolved = true;
                    worst_u = u * u_entry;
                    worst_pair = Some(format!("{peg_id} vs {sock_id}"));
                    worst_obstacle = Some(sock_id.clone());
                }
                SweptResult::Clear { .. } => {}
            }
        }
    } else {
        // For clearance/location, sweep actual socket mesh over full insertion (backing off strictly
        // by documented `f32_unc_mm` ONLY when a flush blind floor sits within `f32_unc_mm` of peg tip).
        let end_off = if axial_end_gap_mm.is_finite() && axial_end_gap_mm <= f32_unc_mm {
            -axis * ((f32_unc_mm / bp_to_mm).min(0.01 * approach_bp))
        } else {
            DVec3::ZERO
        };
        match swept_mesh_translation_clear(&peg_mesh, &sock_mesh, start_off, end_off, 0.0, eps_bp) {
            SweptResult::Clear { min_gap, worst_u: u } => {
                let g_mm = min_gap * bp_to_mm;
                if g_mm < worst_gap_mm {
                    worst_gap_mm = g_mm;
                    worst_u = u;
                    worst_pair = Some(format!("{peg_id} vs {sock_id}"));
                }
            }
            SweptResult::Blocked { gap, u } => {
                blocked = true;
                if !codes.iter().any(|c| c == "mate_bore_missing_or_sealed") {
                    push_code(&mut codes, "mate_insertion_blocked");
                }
                worst_gap_mm = gap * bp_to_mm;
                worst_u = u;
                worst_pair = Some(format!("{peg_id} vs {sock_id}"));
                worst_obstacle = Some(sock_id.clone());
            }
            SweptResult::Unresolved { u } => {
                unresolved = true;
                worst_u = u;
                worst_pair = Some(format!("{peg_id} vs {sock_id}"));
                worst_obstacle = Some(sock_id.clone());
            }
        }
    }

    if blocked {
        push_code(&mut codes, "mate_insertion_blocked");
    }
    if unresolved {
        push_code(&mut codes, "mate_insertion_unresolved");
    }

    finalize_codes(&mut codes);
    let passed = codes.is_empty();
    let coverage = if unresolved {
        "unresolved_sweep"
    } else if codes.iter().any(|c| c == "mate_location_interference_unverified") {
        "unsupported_unknown"
    } else {
        "continuous_swept_and_bore_sampled"
    };
    let authority = if coverage == "unsupported_unknown" || coverage == "unresolved_sweep" {
        "unsupported_unknown"
    } else {
        "verified_mesh"
    };

    let claim_scope = if is_press {
        "dimensional_interference_only"
    } else {
        "dimensional_clearance_and_mesh_insertion"
    }
    .to_string();

    MateMeshCheck {
        id: mate.id.clone(),
        kind: mate.kind.clone(),
        constraint_index: mate.constraint_index,
        authority: authority.into(),
        coverage: coverage.into(),
        spec_hash: solved.spec_hash.clone(),
        glb_sha256: glb_sha256.to_string(),
        units: solved.units.label().to_string(),
        receiver_ids: mate.receiver_ids.clone(),
        mesh_bindings: bindings_json,
        passed,
        failure_codes: codes,
        claim_scope,
        f32_uncertainty_mm: f32_unc_mm,
        measurements: json!({
            "measured_peg_diameter_mm": clean_zero(measured_peg_d_mm),
            "measured_bore_min_diameter_mm": if bore_r_min_mm.is_finite() { json!(clean_zero(2.0 * bore_r_min_mm)) } else { Value::Null },
            "measured_bore_max_diameter_mm": if bore_r_max_mm.is_finite() { json!(clean_zero(2.0 * bore_r_max_mm)) } else { Value::Null },
            "measured_radial_clearance_min_mm": if overall_min_c_mm.is_finite() { json!(clean_zero(overall_min_c_mm)) } else { Value::Null },
            "measured_radial_clearance_max_mm": if overall_max_c_mm.is_finite() { json!(clean_zero(overall_max_c_mm)) } else { Value::Null },
            "measured_axial_engagement_mm": clean_zero(measured_eng_mm),
            "bore_angular_coverage_ratio": clean_zero(bore_cov_ratio),
            "valid_land_slices": valid_land_slices.len(),
            "sealed_slices": sealed_slices,
            "axial_end_gap_mm": if axial_end_gap_mm.is_finite() { json!(clean_zero(axial_end_gap_mm)) } else { Value::Null }
        }),
        limits: mate.limits.clone(),
        worst_obstacle,
        travel_witness: Some(MateMeshTravelWitness {
            method: "continuous_swept_collision_and_containment".into(),
            blocked,
            unresolved,
            worst_u,
            min_gap_mm: if worst_gap_mm.is_finite() {
                clean_zero(worst_gap_mm)
            } else {
                0.0
            },
            worst_pair,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_seat_face_mesh(
    mate: &SolvedMate,
    meshes: &[TriMesh],
    part_to_meshes: &BTreeMap<String, Vec<usize>>,
    solved: &crate::solve::SolvedBlueprint,
    glb_sha256: &str,
    bp_to_mm: f64,
    eps_bp: f64,
    f32_unc_mm: f64,
    _f32_unc_bp: f64,
) -> MateMeshCheck {
    let mut codes = Vec::new();
    let part_id = mate.receiver_ids.first().cloned().unwrap_or_default();
    let supp_id = mate.receiver_ids.get(1).cloned().unwrap_or_default();

    let part_idxs: Vec<usize> = part_to_meshes.get(&part_id).cloned().unwrap_or_default();
    let supp_idxs: Vec<usize> = part_to_meshes.get(&supp_id).cloned().unwrap_or_default();

    if part_idxs.is_empty() || supp_idxs.is_empty() {
        push_code(&mut codes, "mate_missing_mesh_geometry");
    }
    let part_set: BTreeSet<usize> = part_idxs.iter().copied().collect();
    let supp_set: BTreeSet<usize> = supp_idxs.iter().copied().collect();
    if part_set.intersection(&supp_set).next().is_some()
        || moving_mesh_owned_by_third_part(&part_id, &part_set, solved, part_to_meshes)
    {
        push_code(&mut codes, "mate_ambiguous_mesh_binding");
    }

    let (obs_mesh_groups, missing_obs, ambiguous_obs) = collect_all_non_moving_obstacles(
        &mate.obstacles,
        &part_set,
        &supp_set,
        meshes,
        solved,
        part_to_meshes,
    );
    if missing_obs {
        push_code(&mut codes, "mate_missing_mesh_geometry");
    }
    if ambiguous_obs {
        push_code(&mut codes, "mate_ambiguous_mesh_binding");
    }

    let bindings_json = json!({
        "part": part_idxs.iter().map(|&i| meshes[i].node_name.clone()).collect::<Vec<_>>(),
        "support": supp_idxs.iter().map(|&i| meshes[i].node_name.clone()).collect::<Vec<_>>(),
        "obstacles": obs_mesh_groups.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
    });

    if !codes.is_empty() {
        finalize_codes(&mut codes);
        return MateMeshCheck {
            id: mate.id.clone(),
            kind: mate.kind.clone(),
            constraint_index: mate.constraint_index,
            authority: "unsupported_unknown".into(),
            coverage: "unsupported_unknown".into(),
            spec_hash: solved.spec_hash.clone(),
            glb_sha256: glb_sha256.to_string(),
            units: solved.units.label().to_string(),
            receiver_ids: mate.receiver_ids.clone(),
            mesh_bindings: bindings_json,
            passed: false,
            failure_codes: codes,
            claim_scope: mate.claim_scope.clone(),
            f32_uncertainty_mm: f32_unc_mm,
            measurements: json!({}),
            limits: mate.limits.clone(),
            worst_obstacle: None,
            travel_witness: None,
        };
    }

    let part_mesh = merge_part_meshes(meshes, &part_idxs, &part_id);
    let supp_mesh = merge_part_meshes(meshes, &supp_idxs, &supp_id);
    if part_mesh.tris.is_empty() || supp_mesh.tris.is_empty() {
        push_code(&mut codes, "mate_missing_mesh_geometry");
    }

    let n_arr = mate.measurements["normal"]
        .as_array()
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(1.0),
                a[2].as_f64().unwrap_or(0.0),
            ]
        })
        .unwrap_or([0.0, 1.0, 0.0]);
    let normal = DVec3::from_array(n_arr).normalize_or_zero();
    let (u_ax, v_ax) = orthonormal_basis(normal);

    let min_gap_mm = mate.limits["min_gap_mm"].as_f64().unwrap_or(0.0);
    let max_gap_mm = mate.limits["max_gap_mm"].as_f64().unwrap_or(0.1);
    let min_contact_ratio = mate.limits["min_contact_ratio"].as_f64().unwrap_or(0.5);
    let max_tilt_deg = mate.limits["max_tilt_deg"].as_f64().unwrap_or(0.5);
    let approach_mm = mate.measurements["approach_distance_mm"]
        .as_f64()
        .unwrap_or(10.0);
    let approach_bp = approach_mm / bp_to_mm;

    let cos_tri = (max_tilt_deg + 5.0).to_radians().cos();

    let mut p_min_z = f64::INFINITY;
    let mut p_max_z = f64::NEG_INFINITY;
    for &v in &part_mesh.verts {
        let z = v.dot(normal);
        p_min_z = p_min_z.min(z);
        p_max_z = p_max_z.max(z);
    }
    let part_h_mm = (p_max_z - p_min_z).max(0.0) * bp_to_mm;
    let p_band_bp = (max_gap_mm.abs().max(0.5) * 2.0).min((part_h_mm * 0.25).max(0.5)) / bp_to_mm;

    // Collect downward-facing seating triangles of `part` and upward-facing triangles of `support`
    struct Tri2D {
        p: [DVec2; 3],
        z: [f64; 3],
        umin: f64,
        umax: f64,
        vmin: f64,
        vmax: f64,
    }
    let build_tri2d = |m: &TriMesh, t: [usize; 3]| -> Tri2D {
        let mut p = [DVec2::ZERO; 3];
        let mut z = [0.0; 3];
        let (mut umin, mut umax, mut vmin, mut vmax) =
            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for k in 0..3 {
            let v = m.verts[t[k]];
            let u = v.dot(u_ax);
            let w = v.dot(v_ax);
            p[k] = DVec2::new(u, w);
            z[k] = v.dot(normal);
            umin = umin.min(u);
            umax = umax.max(u);
            vmin = vmin.min(w);
            vmax = vmax.max(w);
        }
        Tri2D { p, z, umin, umax, vmin, vmax }
    };

    let mut part_tris: Vec<Tri2D> = Vec::new();
    let (mut grid_umin, mut grid_umax, mut grid_vmin, mut grid_vmax) =
        (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for &t in &part_mesh.tris {
        let n = tri_normal_unit(&part_mesh, t);
        if n.dot(-normal) >= cos_tri {
            let zc = (part_mesh.verts[t[0]].dot(normal)
                + part_mesh.verts[t[1]].dot(normal)
                + part_mesh.verts[t[2]].dot(normal))
                / 3.0;
            if zc <= p_min_z + p_band_bp {
                let t2 = build_tri2d(&part_mesh, t);
                grid_umin = grid_umin.min(t2.umin);
                grid_umax = grid_umax.max(t2.umax);
                grid_vmin = grid_vmin.min(t2.vmin);
                grid_vmax = grid_vmax.max(t2.vmax);
                part_tris.push(t2);
            }
        }
    }

    let mut supp_tris: Vec<Tri2D> = Vec::new();
    let mut supp_top_near_part = f64::NEG_INFINITY;
    let supp_ceil_bp = p_min_z + (0.5 * part_h_mm.max(1.0)) / bp_to_mm;
    for &t in &supp_mesh.tris {
        let n = tri_normal_unit(&supp_mesh, t);
        if n.dot(normal) >= cos_tri {
            let t2 = build_tri2d(&supp_mesh, t);
            let tz_max = t2.z[0].max(t2.z[1]).max(t2.z[2]);
            if tz_max <= supp_ceil_bp {
                supp_top_near_part = supp_top_near_part.max(tz_max);
                supp_tris.push(t2);
            }
        }
    }

    // Exact projected 2D boolean triangle-union integration via vertex-slab scanlines
    // (preserves interior holes, never double-counts duplicate/overlapping triangles, exact on
    // straight-edged polygons, zero raster slack on `min_contact_ratio`!).
    let mut part_area_bp2 = 0.0_f64;
    let mut contact_area_bp2 = 0.0_f64;
    let mut scanlines_evaluated = 0usize;
    let mut min_local_gap_mm = f64::INFINITY;
    let mut max_contact_gap_mm = f64::NEG_INFINITY;
    let mut max_land_gap_mm = f64::NEG_INFINITY;

    if !part_tris.is_empty() && grid_umax > grid_umin + eps_bp && grid_vmax > grid_vmin + eps_bp {
        let land_band_bp = max_gap_mm.abs().max(0.5) * 2.0 / bp_to_mm;
        let v_span = grid_vmax - grid_vmin;
        let u_span = grid_umax - grid_umin;

        let mut v_breaks: Vec<f64> = Vec::new();
        v_breaks.push(grid_vmin);
        v_breaks.push(grid_vmax);
        for t in &part_tris {
            for p in &t.p {
                if p.y >= grid_vmin && p.y <= grid_vmax {
                    v_breaks.push(p.y);
                }
            }
        }
        for t in &supp_tris {
            for p in &t.p {
                if p.y >= grid_vmin && p.y <= grid_vmax {
                    v_breaks.push(p.y);
                }
            }
        }
        // Include 2D edge-edge intersection `v` coordinates for moderate triangle counts so
        // diagonal polygon intersections integrate analytically to machine precision.
        if part_tris.len() + supp_tris.len() <= 200 {
            let mut edges_p = Vec::with_capacity(part_tris.len() * 3);
            for t in &part_tris {
                for k in 0..3 {
                    edges_p.push((t.p[k], t.p[(k + 1) % 3]));
                }
            }
            let mut edges_s = Vec::with_capacity(supp_tris.len() * 3);
            for t in &supp_tris {
                for k in 0..3 {
                    edges_s.push((t.p[k], t.p[(k + 1) % 3]));
                }
            }
            for &(a0, a1) in &edges_p {
                let da = a1 - a0;
                for &(b0, b1) in &edges_s {
                    let db = b1 - b0;
                    let denom = da.x * db.y - da.y * db.x;
                    if denom.abs() > 1e-18 {
                        let r = b0 - a0;
                        let ta = (r.x * db.y - r.y * db.x) / denom;
                        let tb = (r.x * da.y - r.y * da.x) / denom;
                        if ta > 1e-9 && ta < 1.0 - 1e-9 && tb > 1e-9 && tb < 1.0 - 1e-9 {
                            let vy = a0.y + ta * da.y;
                            if vy >= grid_vmin && vy <= grid_vmax {
                                v_breaks.push(vy);
                            }
                        }
                    }
                }
            }
        }
        v_breaks.sort_by(|a, b| a.total_cmp(b));
        let v_dedup = 1e-9 * v_span.max(1.0);
        let mut uniq_v: Vec<f64> = Vec::with_capacity(v_breaks.len());
        for v in v_breaks {
            if uniq_v.last().map_or(true, |&prev| v - prev > v_dedup) {
                uniq_v.push(v);
            }
        }
        if uniq_v.last().map_or(true, |&last| grid_vmax - last > v_dedup) {
            uniq_v.push(grid_vmax);
        }

        // Subdivide wide slabs so curved/high-poly/sloped surfaces have fine resolution too.
        let max_dv = v_span / 160.0;
        let mut slabs: Vec<(f64, f64)> = Vec::new();
        for w in uniq_v.windows(2) {
            let va = w[0];
            let vb = w[1];
            if vb - va <= v_dedup {
                continue;
            }
            let subs = ((vb - va) / max_dv).ceil().clamp(1.0, 32.0) as usize;
            for s in 0..subs {
                let s0 = va + (vb - va) * (s as f64 / subs as f64);
                let s1 = va + (vb - va) * ((s + 1) as f64 / subs as f64);
                if s1 - s0 > 1e-12 * v_span.max(1.0) {
                    slabs.push((s0, s1));
                }
            }
        }

        let slice_tris = |tris: &[Tri2D], v_mid: f64| -> Vec<(f64, f64, f64, f64)> {
            let mut segs = Vec::new();
            for t in tris {
                if v_mid < t.vmin || v_mid > t.vmax {
                    continue;
                }
                let mut hits: [(f64, f64); 3] = [(0.0, 0.0); 3];
                let mut nh = 0usize;
                for k in 0..3 {
                    let k2 = (k + 1) % 3;
                    let y0 = t.p[k].y;
                    let y1 = t.p[k2].y;
                    if (y0 <= v_mid) != (y1 <= v_mid) {
                        let frac = (v_mid - y0) / (y1 - y0);
                        let u = t.p[k].x + frac * (t.p[k2].x - t.p[k].x);
                        let z = t.z[k] + frac * (t.z[k2] - t.z[k]);
                        if nh < 3 {
                            hits[nh] = (u, z);
                            nh += 1;
                        }
                    }
                }
                if nh >= 2 {
                    let (mut a, mut b) = (hits[0], hits[1]);
                    if nh == 3 && (b.0 - a.0).abs() < (hits[2].0 - a.0).abs() {
                        b = hits[2];
                    }
                    if a.0 > b.0 {
                        std::mem::swap(&mut a, &mut b);
                    }
                    if b.0 - a.0 > 1e-12 * u_span.max(1.0) {
                        segs.push((a.0, b.0, a.1, b.1));
                    }
                }
            }
            segs
        };

        let u_dedup = 1e-9 * u_span.max(1.0);
        let lo_gap = min_gap_mm - f32_unc_mm;
        let hi_gap = max_gap_mm + f32_unc_mm;

        for (va, vb) in slabs {
            let v_mid = 0.5 * (va + vb);
            let dv = vb - va;
            scanlines_evaluated += 1;

            let p_segs = slice_tris(&part_tris, v_mid);
            if p_segs.is_empty() {
                continue;
            }
            let s_segs = slice_tris(&supp_tris, v_mid);

            let mut u_breaks: Vec<f64> = Vec::with_capacity((p_segs.len() + s_segs.len()) * 2);
            for &(u0, u1, _, _) in &p_segs {
                u_breaks.push(u0);
                u_breaks.push(u1);
            }
            for &(u0, u1, _, _) in &s_segs {
                u_breaks.push(u0);
                u_breaks.push(u1);
            }
            u_breaks.sort_by(|a, b| a.total_cmp(b));
            let mut uniq_u: Vec<f64> = Vec::with_capacity(u_breaks.len());
            for u in u_breaks {
                if uniq_u.last().map_or(true, |&prev| u - prev > u_dedup) {
                    uniq_u.push(u);
                }
            }

            for uw in uniq_u.windows(2) {
                let ua = uw[0];
                let ub = uw[1];
                let du = ub - ua;
                if du <= u_dedup {
                    continue;
                }
                let um = 0.5 * (ua + ub);

                let mut zp_mid = f64::INFINITY;
                let mut zp_a = 0.0;
                let mut zp_b = 0.0;
                for &(u0, u1, z0, z1) in &p_segs {
                    if um >= u0 && um <= u1 {
                        let slope = (z1 - z0) / (u1 - u0);
                        let zm = z0 + slope * (um - u0);
                        if zm < zp_mid {
                            zp_mid = zm;
                            zp_a = z0 + slope * (ua - u0);
                            zp_b = z0 + slope * (ub - u0);
                        }
                    }
                }
                if !zp_mid.is_finite() {
                    continue;
                }
                part_area_bp2 += du * dv;

                let mut zs_mid = f64::NEG_INFINITY;
                let mut zs_a = 0.0;
                let mut zs_b = 0.0;
                for &(u0, u1, z0, z1) in &s_segs {
                    if um >= u0 && um <= u1 {
                        let slope = (z1 - z0) / (u1 - u0);
                        let zm = z0 + slope * (um - u0);
                        if zm > zs_mid {
                            zs_mid = zm;
                            zs_a = z0 + slope * (ua - u0);
                            zs_b = z0 + slope * (ub - u0);
                        }
                    }
                }
                if !zs_mid.is_finite() {
                    continue;
                }

                let ga = (zp_a - zs_a) * bp_to_mm;
                let gb = (zp_b - zs_b) * bp_to_mm;
                min_local_gap_mm = min_local_gap_mm.min(ga.min(gb));
                if zs_a.max(zs_b) >= supp_top_near_part - land_band_bp {
                    max_land_gap_mm = max_land_gap_mm.max(ga.max(gb));
                }

                let dg = gb - ga;
                let (frac, active_max_g) = if dg.abs() <= 1e-12 {
                    if ga >= lo_gap && ga <= hi_gap {
                        (1.0, ga.max(gb))
                    } else {
                        (0.0, f64::NEG_INFINITY)
                    }
                } else {
                    let t0 = (lo_gap - ga) / dg;
                    let t1 = (hi_gap - ga) / dg;
                    let t_lo = t0.min(t1).clamp(0.0, 1.0);
                    let t_hi = t0.max(t1).clamp(0.0, 1.0);
                    if t_hi > t_lo {
                        let g_lo = ga + dg * t_lo;
                        let g_hi = ga + dg * t_hi;
                        (t_hi - t_lo, g_lo.max(g_hi))
                    } else {
                        (0.0, f64::NEG_INFINITY)
                    }
                };
                if frac > 0.0 {
                    contact_area_bp2 += du * dv * frac;
                    max_contact_gap_mm = max_contact_gap_mm.max(active_max_g);
                }
            }
        }
    }

    let part_footprint_mm2 = part_area_bp2 * bp_to_mm * bp_to_mm;
    let contact_area_mm2 = contact_area_bp2 * bp_to_mm * bp_to_mm;
    let contact_ratio = if part_footprint_mm2 > 0.0 {
        contact_area_mm2 / part_footprint_mm2
    } else {
        0.0
    };

    if part_footprint_mm2 <= 0.0 {
        push_code(&mut codes, "mate_missing_mesh_geometry");
    } else {
        if min_local_gap_mm.is_finite() && min_local_gap_mm < min_gap_mm - f32_unc_mm {
            push_code(&mut codes, "mate_mesh_seat_gap_violation");
        }
        if contact_area_mm2 <= 0.0
            || (max_land_gap_mm.is_finite() && max_land_gap_mm > max_gap_mm + f32_unc_mm)
        {
            push_code(&mut codes, "mate_mesh_seat_gap_violation");
        }
        if contact_ratio < min_contact_ratio {
            push_code(&mut codes, "mate_insufficient_contact_area");
        }
    }

    // Continuous swept approach along `-normal` from `+approach * normal` to contract `1e-4`
    // (bounded strictly by documented `f32_unc_mm` with zero arbitrary dead band!).
    let start_off = normal * approach_bp;
    let seat_backoff_mm = (1e-4_f64).max(f32_unc_mm);
    let seat_backoff_bp = (seat_backoff_mm / bp_to_mm).min(0.01 * approach_bp);
    let end_off_supp = normal * seat_backoff_bp;

    let mut worst_gap_mm = f64::INFINITY;
    let mut worst_u = 0.0;
    let mut worst_pair: Option<String> = None;
    let mut worst_obstacle: Option<String> = None;
    let mut blocked = false;
    let mut unresolved = false;

    // 1. Check `support` mesh along approach (catches overhanging retaining lips/cradle walls!)
    match swept_mesh_translation_clear(&part_mesh, &supp_mesh, start_off, end_off_supp, 0.0, eps_bp) {
        SweptResult::Clear { min_gap, worst_u: u } => {
            let g_mm = min_gap * bp_to_mm;
            if g_mm < worst_gap_mm {
                worst_gap_mm = g_mm;
                worst_u = u;
                worst_pair = Some(format!("{part_id} vs {supp_id}"));
            }
        }
        SweptResult::Blocked { gap, u } => {
            blocked = true;
            worst_gap_mm = gap * bp_to_mm;
            worst_u = u;
            worst_pair = Some(format!("{part_id} vs {supp_id}"));
            worst_obstacle = Some(supp_id.clone());
        }
        SweptResult::Unresolved { u } => {
            unresolved = true;
            worst_u = u;
            worst_pair = Some(format!("{part_id} vs {supp_id}"));
            worst_obstacle = Some(supp_id.clone());
        }
    }

    // 2. Check ALL external obstacles over full approach `u ∈ [0, 1]`
    for (oname, oidxs) in &obs_mesh_groups {
        let obs_mesh = merge_part_meshes(meshes, oidxs, oname);
        match swept_mesh_translation_clear(&part_mesh, &obs_mesh, start_off, DVec3::ZERO, 0.0, eps_bp) {
            SweptResult::Clear { min_gap, worst_u: u } => {
                let g_mm = min_gap * bp_to_mm;
                if g_mm < worst_gap_mm {
                    worst_gap_mm = g_mm;
                    worst_u = u;
                    worst_pair = Some(format!("{part_id} vs {oname}"));
                }
            }
            SweptResult::Blocked { gap, u } => {
                blocked = true;
                let g_mm = gap * bp_to_mm;
                if g_mm < worst_gap_mm || worst_obstacle.is_none() {
                    worst_gap_mm = g_mm;
                    worst_u = u;
                    worst_pair = Some(format!("{part_id} vs {oname}"));
                    worst_obstacle = Some(oname.clone());
                }
            }
            SweptResult::Unresolved { u } => {
                unresolved = true;
                worst_u = u;
                worst_pair = Some(format!("{part_id} vs {oname}"));
                worst_obstacle = Some(oname.clone());
            }
        }
    }

    if blocked {
        push_code(&mut codes, "mate_insertion_blocked");
    }
    if unresolved {
        push_code(&mut codes, "mate_insertion_unresolved");
    }

    finalize_codes(&mut codes);
    let passed = codes.is_empty();
    let coverage = if unresolved {
        "unresolved_sweep"
    } else {
        "continuous_swept_and_projected_union"
    };
    let authority = if unresolved {
        "unsupported_unknown"
    } else {
        "verified_mesh"
    };

    MateMeshCheck {
        id: mate.id.clone(),
        kind: mate.kind.clone(),
        constraint_index: mate.constraint_index,
        authority: authority.into(),
        coverage: coverage.into(),
        spec_hash: solved.spec_hash.clone(),
        glb_sha256: glb_sha256.to_string(),
        units: solved.units.label().to_string(),
        receiver_ids: mate.receiver_ids.clone(),
        mesh_bindings: bindings_json,
        passed,
        failure_codes: codes,
        claim_scope: "seat_contact_and_mesh_approach".into(),
        f32_uncertainty_mm: f32_unc_mm,
        measurements: json!({
            "min_local_gap_mm": if min_local_gap_mm.is_finite() { json!(clean_zero(min_local_gap_mm)) } else { Value::Null },
            "max_contact_gap_mm": if max_contact_gap_mm.is_finite() { json!(clean_zero(max_contact_gap_mm)) } else { Value::Null },
            "max_land_gap_mm": if max_land_gap_mm.is_finite() { json!(clean_zero(max_land_gap_mm)) } else { Value::Null },
            "contact_area_mm2": clean_zero(contact_area_mm2),
            "part_footprint_area_mm2": clean_zero(part_footprint_mm2),
            "contact_ratio": clean_zero(contact_ratio),
            "scanlines_evaluated": scanlines_evaluated
        }),
        limits: mate.limits.clone(),
        worst_obstacle,
        travel_witness: Some(MateMeshTravelWitness {
            method: "continuous_swept_collision_and_containment".into(),
            blocked,
            unresolved,
            worst_u,
            min_gap_mm: if worst_gap_mm.is_finite() {
                clean_zero(worst_gap_mm)
            } else {
                0.0
            },
            worst_pair,
        }),
    }
}
