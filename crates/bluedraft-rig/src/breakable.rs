//! Wave 6A Multi-Body Breakable Prop Solver (`op: "breakable_prop"`).
//!
//! Pure-Rust deterministic 6-DoF rigid-cluster tree equilibrium, bond failure,
//! velocity-inheriting split, OBB-vs-floor and OBB-vs-OBB contact solver with
//! exact sub-step event timestamps, 240/480 Hz dual-step convergence, and
//! claim-specific negative controls (`rated_hold`, `support_removed`, `zero_gravity`).
//!
//! Right-handed `+Y` up, SI metres, seconds, kg, N, Nm. Quaternions `[x, y, z, w]`.

use glam::{DMat3, DQuat, DVec3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub const BREAKABLE_PROP_SCHEMA: &str = "bluedraft.breakable-prop.v1";
pub const BREAKABLE_PROP_RESULT_SCHEMA: &str = "bluedraft.breakable-prop-result.v1";

const DT_COARSE: f64 = 1.0 / 240.0;
const DT_FINE: f64 = 1.0 / 480.0;
const MAX_PREBREAK_DRIFT_LIMIT_M: f64 = 1e-7;
const MAX_PENETRATION_VERIFY_M: f64 = 0.005;
const RESTITUTION_THRESHOLD_MPS: f64 = 0.45;
const RESTITUTION_COEFF: f64 = 0.12;
const FRICTION_MU: f64 = 0.45;
const CONTACT_SLOP_M: f64 = 0.0002;
const BAUMGARTE_BETA: f64 = 0.24;
const PGS_ITERS: usize = 16;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct BoxSpec {
    id: String,
    center_m: [f64; 3],
    half_m: [f64; 3],
    quat_xyzw: [f64; 4],
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct BodySpec {
    id: String,
    held: bool,
    mass_kg: f64,
    pos_m: [f64; 3],
    quat_xyzw: [f64; 4],
    boxes: Vec<BoxSpec>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct BondSpec {
    id: String,
    a: String,
    b: String,
    at_m: [f64; 3],
    max_force_n: f64,
    max_torque_nm: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct LoadSpec {
    body: String,
    at_m: [f64; 3],
    direction: [f64; 3],
    start_s: f64,
    duration_s: f64,
    rated_n: f64,
    overload_n: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct BreakableRequest {
    #[allow(dead_code)]
    op: String,
    schema: String,
    duration_s: f64,
    fps: f64,
    floor_y_m: f64,
    gravity_mps2: [f64; 3],
    bodies: Vec<BodySpec>,
    bonds: Vec<BondSpec>,
    load: LoadSpec,
}

#[derive(Debug, Clone)]
struct ParsedBox {
    center_local: DVec3,
    half: DVec3,
    quat_local: DQuat,
}

#[derive(Debug, Clone)]
struct ParsedBody {
    id: String,
    held: bool,
    mass: f64,
    rest_pos: DVec3,
    rest_quat: DQuat,
    rest_com_world: DVec3,
    rest_inertia_world: DMat3,
    boxes: Vec<ParsedBox>,
}

#[derive(Debug, Clone)]
struct ParsedBond {
    id: String,
    a: usize,
    b: usize,
    rest_anchor_world: DVec3,
    max_force_n: f64,
    max_torque_nm: f64,
}

#[derive(Debug, Clone)]
struct ParsedLoad {
    body: usize,
    rest_at_world: DVec3,
    direction: DVec3,
    start_s: f64,
    end_s: f64,
    rated_n: f64,
    overload_n: f64,
}

#[derive(Debug, Clone)]
struct WorldObb {
    body_idx: usize,
    center: DVec3,
    axes: [DVec3; 3],
    half: DVec3,
    aabb_min: DVec3,
    aabb_max: DVec3,
}

#[derive(Debug, Clone)]
struct ContactPoint {
    cluster_a: usize,
    cluster_b: Option<usize>, // None => floor
    body_a: usize,
    other_id: String,
    point: DVec3,
    normal: DVec3, // points from B (or floor) into A
    penetration: f64,
}

#[derive(Debug, Clone)]
struct ClusterState {
    members: Vec<usize>,
    anchored: bool,
    inv_mass: f64,
    rest_com: DVec3,
    rest_inertia: DMat3,
    rest_inv_inertia: DMat3,
    com: DVec3,
    delta_rot: DQuat,
    vel: DVec3,
    omega: DVec3,
    sleeping: bool,
}

#[derive(Debug, Clone)]
struct SimEvent {
    kind: &'static str,
    time_s: f64,
    bond_id: Option<String>,
    body_id: String,
    other_id: Option<String>,
}

#[derive(Debug, Clone)]
struct FramePose {
    pos: DVec3,
    quat: DQuat,
}

#[derive(Debug, Clone)]
struct SimFrame {
    time_s: f64,
    poses: Vec<FramePose>,
}

#[derive(Debug, Clone)]
struct BondPeakDiag {
    id: String,
    peak_force_n: f64,
    peak_torque_nm: f64,
    broken: bool,
    release_time_s: Option<f64>,
}

#[derive(Debug, Clone)]
struct SimOutput {
    frames: Vec<SimFrame>,
    events: Vec<SimEvent>,
    bond_peaks: Vec<BondPeakDiag>,
    first_broken_bond: Option<String>,
    first_release_time_s: Option<f64>,
    first_impact_time_s: Option<f64>,
    max_prebreak_drift_m: f64,
    max_penetration_m: f64,
    max_disp_m: f64,
    velocity_inheritance_err_mps: f64,
    velocity_inheritance_checked: bool,
    unsupported_contact: Option<String>,
    final_poses: Vec<FramePose>,
    impact_poses: Option<Vec<FramePose>>,
    final_max_speed_mps: f64,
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

fn parse_vec3(v: [f64; 3], label: &str) -> Result<DVec3, String> {
    let d = DVec3::from_array(v);
    if !d.is_finite() {
        return Err(format!("{label} must contain finite numbers"));
    }
    Ok(d)
}

fn parse_unit_quat(q: [f64; 4], label: &str) -> Result<DQuat, String> {
    if !q.iter().all(|x| x.is_finite()) {
        return Err(format!("{label} must contain finite numbers"));
    }
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if (len - 1.0).abs() > 1e-3 || len <= 1e-9 {
        return Err(format!("{label} must be a unit quaternion (length={len:.6})"));
    }
    Ok(DQuat::from_xyzw(q[0] / len, q[1] / len, q[2] / len, q[3] / len))
}

fn parse_unit_vec3(v: [f64; 3], label: &str) -> Result<DVec3, String> {
    let d = parse_vec3(v, label)?;
    let len = d.length();
    if (len - 1.0).abs() > 1e-3 || len <= 1e-9 {
        return Err(format!("{label} must be a unit vector (length={len:.6})"));
    }
    Ok(d / len)
}

fn mat3_outer_parallel_axis(r: DVec3, m: f64) -> DMat3 {
    let r2 = r.length_squared();
    DMat3::from_cols(
        DVec3::new(r2 - r.x * r.x, -r.x * r.y, -r.x * r.z) * m,
        DVec3::new(-r.y * r.x, r2 - r.y * r.y, -r.y * r.z) * m,
        DVec3::new(-r.z * r.x, -r.z * r.y, r2 - r.z * r.z) * m,
    )
}

fn invert_symmetric_inertia(inertia: DMat3) -> Result<DMat3, String> {
    let det = inertia.determinant();
    if !det.is_finite() || det.abs() <= 1e-18 {
        return Err("degenerate inertia tensor".into());
    }
    Ok(inertia.inverse())
}

fn make_world_obb(body_idx: usize, pos: DVec3, quat: DQuat, bx: &ParsedBox) -> WorldObb {
    let center = pos + quat * bx.center_local;
    let q = (quat * bx.quat_local).normalize();
    let axes = [q * DVec3::X, q * DVec3::Y, q * DVec3::Z];
    let ext = DVec3::new(
        axes[0].x.abs() * bx.half.x + axes[1].x.abs() * bx.half.y + axes[2].x.abs() * bx.half.z,
        axes[0].y.abs() * bx.half.x + axes[1].y.abs() * bx.half.y + axes[2].y.abs() * bx.half.z,
        axes[0].z.abs() * bx.half.x + axes[1].z.abs() * bx.half.y + axes[2].z.abs() * bx.half.z,
    );
    WorldObb {
        body_idx,
        center,
        axes,
        half: bx.half,
        aabb_min: center - ext,
        aabb_max: center + ext,
    }
}

fn obb_corners(obb: &WorldObb) -> [DVec3; 8] {
    let ax = obb.axes[0] * obb.half.x;
    let ay = obb.axes[1] * obb.half.y;
    let az = obb.axes[2] * obb.half.z;
    [
        obb.center - ax - ay - az,
        obb.center + ax - ay - az,
        obb.center - ax + ay - az,
        obb.center + ax + ay - az,
        obb.center - ax - ay + az,
        obb.center + ax - ay + az,
        obb.center - ax + ay + az,
        obb.center + ax + ay + az,
    ]
}

fn obb_project_radius(obb: &WorldObb, axis: DVec3) -> f64 {
    obb.half.x * obb.axes[0].dot(axis).abs()
        + obb.half.y * obb.axes[1].dot(axis).abs()
        + obb.half.z * obb.axes[2].dot(axis).abs()
}

fn point_distance_to_obb(p: DVec3, obb: &WorldObb) -> f64 {
    let d = p - obb.center;
    let lx = d.dot(obb.axes[0]);
    let ly = d.dot(obb.axes[1]);
    let lz = d.dot(obb.axes[2]);
    let dx = (lx.abs() - obb.half.x).max(0.0);
    let dy = (ly.abs() - obb.half.y).max(0.0);
    let dz = (lz.abs() - obb.half.z).max(0.0);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn min_distance_to_body_rest(p: DVec3, body: &ParsedBody, body_idx: usize) -> f64 {
    body.boxes
        .iter()
        .map(|bx| {
            let obb = make_world_obb(body_idx, body.rest_pos, body.rest_quat, bx);
            point_distance_to_obb(p, &obb)
        })
        .fold(f64::INFINITY, f64::min)
}

#[derive(Debug, Clone, Copy)]
struct SatResult {
    penetration: f64,
    normal_b_to_a: DVec3,
    axis_code: usize, // 0..3 => A face, 3..6 => B face, 6..15 => edge cross (i*3 + j)
}

fn obb_sat_overlap(a: &WorldObb, b: &WorldObb) -> Option<SatResult> {
    if a.aabb_max.x < b.aabb_min.x - 1e-6
        || b.aabb_max.x < a.aabb_min.x - 1e-6
        || a.aabb_max.y < b.aabb_min.y - 1e-6
        || b.aabb_max.y < a.aabb_min.y - 1e-6
        || a.aabb_max.z < b.aabb_min.z - 1e-6
        || b.aabb_max.z < a.aabb_min.z - 1e-6
    {
        return None;
    }

    let delta = a.center - b.center; // points B -> A
    let mut best_pen = f64::INFINITY;
    let mut best_normal = DVec3::Y;
    let mut best_code = 0usize;

    let mut test_axis = |axis_raw: DVec3, code: usize, bias: f64| -> bool {
        let len_sq = axis_raw.length_squared();
        if len_sq < 1e-12 {
            return true;
        }
        let mut n = axis_raw / len_sq.sqrt();
        if delta.dot(n) < 0.0 {
            n = -n;
        }
        let ra = obb_project_radius(a, n);
        let rb = obb_project_radius(b, n);
        let dist = delta.dot(n).abs();
        let pen = ra + rb - dist;
        if pen < 0.0 {
            return false;
        }
        // Slight bias favors face axes over edge-edge axes for contact stability
        if pen + bias < best_pen {
            best_pen = pen;
            best_normal = n;
            best_code = code;
        }
        true
    };

    for i in 0..3 {
        if !test_axis(a.axes[i], i, 0.0) {
            return None;
        }
    }
    for j in 0..3 {
        if !test_axis(b.axes[j], 3 + j, 0.0) {
            return None;
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            let cross = a.axes[i].cross(b.axes[j]);
            if cross.length_squared() < 1e-10 {
                continue;
            }
            if !test_axis(cross, 6 + i * 3 + j, 1e-4) {
                return None;
            }
        }
    }

    if !best_pen.is_finite() {
        return None;
    }
    Some(SatResult {
        penetration: best_pen,
        normal_b_to_a: best_normal,
        axis_code: best_code,
    })
}

fn clip_polygon_against_plane(poly: &[DVec3], plane_n: DVec3, plane_d: f64) -> Vec<DVec3> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let mut prev = *poly.last().unwrap();
    let mut prev_d = plane_n.dot(prev) - plane_d;
    for &curr in poly {
        let curr_d = plane_n.dot(curr) - plane_d;
        let prev_in = prev_d <= 1e-9;
        let curr_in = curr_d <= 1e-9;
        if prev_in != curr_in {
            let denom = prev_d - curr_d;
            if denom.abs() > 1e-12 {
                let t = (prev_d / denom).clamp(0.0, 1.0);
                out.push(prev + (curr - prev) * t);
            }
        }
        if curr_in {
            out.push(curr);
        }
        prev = curr;
        prev_d = curr_d;
    }
    out
}

fn obb_face_vertices(obb: &WorldObb, axis_idx: usize, sign: f64) -> [DVec3; 4] {
    let i1 = (axis_idx + 1) % 3;
    let i2 = (axis_idx + 2) % 3;
    let c = obb.center + obb.axes[axis_idx] * (sign * obb.half[axis_idx]);
    let u = obb.axes[i1] * obb.half[i1];
    let v = obb.axes[i2] * obb.half[i2];
    [c - u - v, c + u - v, c + u + v, c - u + v]
}

fn closest_points_segments(p0: DVec3, p1: DVec3, q0: DVec3, q1: DVec3) -> (DVec3, DVec3) {
    let d1 = p1 - p0;
    let d2 = q1 - q0;
    let r = p0 - q0;
    let a = d1.length_squared();
    let e = d2.length_squared();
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
            let mut s = if denom.abs() > 1e-12 {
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
    (p0 + d1 * s, q0 + d2 * t)
}

fn obb_support_edge(obb: &WorldObb, axis_idx: usize, dir: DVec3) -> (DVec3, DVec3) {
    let mut center = obb.center;
    for k in 0..3 {
        if k == axis_idx {
            continue;
        }
        let s = if obb.axes[k].dot(dir) >= 0.0 { 1.0 } else { -1.0 };
        center += obb.axes[k] * (s * obb.half[k]);
    }
    let ext = obb.axes[axis_idx] * obb.half[axis_idx];
    (center - ext, center + ext)
}

fn obb_obb_contacts(a: &WorldObb, b: &WorldObb) -> Vec<(DVec3, DVec3, f64)> {
    let Some(sat) = obb_sat_overlap(a, b) else {
        return Vec::new();
    };
    if sat.penetration < 0.0 {
        return Vec::new();
    }
    let n = sat.normal_b_to_a; // points B -> A

    if sat.axis_code < 6 {
        // Face-face / vertex-face manifold via clipping incident face onto reference face
        let ref_is_a = sat.axis_code < 3;
        let (ref_obb, inc_obb, ref_axis, ref_normal) = if ref_is_a {
            // Normal points B -> A, so A's reference face normal facing B is -n
            (a, b, sat.axis_code, -n)
        } else {
            // Normal points B -> A, so B's reference face normal facing A is +n
            (b, a, sat.axis_code - 3, n)
        };
        let ref_sign = if ref_obb.axes[ref_axis].dot(ref_normal) >= 0.0 {
            1.0
        } else {
            -1.0
        };
        let ref_n_unit = ref_obb.axes[ref_axis] * ref_sign;
        let ref_face_d = ref_n_unit.dot(ref_obb.center) + ref_obb.half[ref_axis];

        // Choose most anti-parallel face on incident OBB
        let mut best_inc_axis = 0usize;
        let mut best_inc_sign = 1.0f64;
        let mut min_dot = f64::INFINITY;
        for k in 0..3 {
            let d = inc_obb.axes[k].dot(ref_n_unit);
            if d < min_dot {
                min_dot = d;
                best_inc_axis = k;
                best_inc_sign = 1.0;
            }
            if -d < min_dot {
                min_dot = -d;
                best_inc_axis = k;
                best_inc_sign = -1.0;
            }
        }
        let mut poly = obb_face_vertices(inc_obb, best_inc_axis, best_inc_sign).to_vec();
        let s1 = (ref_axis + 1) % 3;
        let s2 = (ref_axis + 2) % 3;
        for &sa in &[s1, s2] {
            let u = ref_obb.axes[sa];
            let c_dot = u.dot(ref_obb.center);
            poly = clip_polygon_against_plane(&poly, u, c_dot + ref_obb.half[sa] + 1e-6);
            poly = clip_polygon_against_plane(&poly, -u, -(c_dot - ref_obb.half[sa]) + 1e-6);
        }

        let mut pts = Vec::new();
        for p in poly {
            let pen = ref_face_d - ref_n_unit.dot(p);
            if pen >= -1e-4 {
                let contact_p = p + ref_n_unit * (0.5 * pen.max(0.0));
                pts.push((contact_p, n, pen.max(0.0)));
            }
        }
        if !pts.is_empty() {
            // Keep up to 4 deepest/well-distributed contact points
            pts.sort_by(|x, y| y.2.total_cmp(&x.2));
            if pts.len() > 4 {
                pts.truncate(4);
            }
            return pts;
        }
        // Fallback single contact at midpoint if clipping degenerated
        let fallback_p = 0.5 * (a.center + b.center);
        return vec![(fallback_p, n, sat.penetration)];
    }

    // Edge-edge contact
    let code = sat.axis_code - 6;
    let ia = code / 3;
    let ib = code % 3;
    let (pa0, pa1) = obb_support_edge(a, ia, -n);
    let (pb0, pb1) = obb_support_edge(b, ib, n);
    let (ca, cb) = closest_points_segments(pa0, pa1, pb0, pb1);
    vec![(0.5 * (ca + cb), n, sat.penetration)]
}

fn parse_request(request: &Value) -> Result<(BreakableRequest, Vec<ParsedBody>, Vec<ParsedBond>, ParsedLoad, usize, DVec3), String> {
    let req: BreakableRequest =
        serde_json::from_value(request.clone()).map_err(|e| format!("invalid breakable_prop schema: {e}"))?;
    if req.op != "breakable_prop" {
        return Err(format!("invalid op '{}': expected 'breakable_prop'", req.op));
    }
    if req.schema != BREAKABLE_PROP_SCHEMA {
        return Err(format!(
            "invalid schema '{}': expected '{BREAKABLE_PROP_SCHEMA}'",
            req.schema
        ));
    }
    if !req.duration_s.is_finite() || !(0.5..=6.0).contains(&req.duration_s) {
        return Err("duration_s must be finite and within [0.5, 6.0]".into());
    }
    if !req.fps.is_finite() || (req.fps - 48.0).abs() > 1e-6 {
        return Err("fps must be 48".into());
    }
    if !req.floor_y_m.is_finite() {
        return Err("floor_y_m must be finite".into());
    }
    let gravity = parse_vec3(req.gravity_mps2, "gravity_mps2")?;
    if gravity.x.abs() > 1e-6 || gravity.z.abs() > 1e-6 || gravity.y >= -0.1 || gravity.y < -50.0 {
        return Err("gravity_mps2 must point downward along -Y with nominal strength".into());
    }
    if !(3..=8).contains(&req.bodies.len()) {
        return Err(format!("bodies count must be in 3..=8, got {}", req.bodies.len()));
    }
    if req.bonds.len() + 1 != req.bodies.len() {
        return Err(format!(
            "bonds count must be n-1 ({}) for a rooted tree, got {}",
            req.bodies.len() - 1,
            req.bonds.len()
        ));
    }

    let mut body_index: BTreeMap<String, usize> = BTreeMap::new();
    let mut parsed_bodies = Vec::with_capacity(req.bodies.len());
    let mut held_root: Option<usize> = None;

    for (bi, b) in req.bodies.iter().enumerate() {
        if !is_valid_id(&b.id) || b.id == "floor" {
            return Err(format!("invalid body id '{}'", b.id));
        }
        if body_index.insert(b.id.clone(), bi).is_some() {
            return Err(format!("duplicate body id '{}'", b.id));
        }
        if !b.mass_kg.is_finite() || b.mass_kg <= 0.0 || b.mass_kg > 1e5 {
            return Err(format!("body '{}' mass_kg must be finite in (0, 1e5]", b.id));
        }
        let rest_pos = parse_vec3(b.pos_m, &format!("bodies[{}].pos_m", b.id))?;
        let rest_quat = parse_unit_quat(b.quat_xyzw, &format!("bodies[{}].quat_xyzw", b.id))?;
        if !(1..=8).contains(&b.boxes.len()) {
            return Err(format!("body '{}' must have 1..=8 boxes", b.id));
        }

        let mut box_ids = BTreeSet::new();
        let mut pboxes = Vec::with_capacity(b.boxes.len());
        let mut volumes = Vec::with_capacity(b.boxes.len());
        let mut total_vol = 0.0f64;

        for bx in &b.boxes {
            if !is_valid_id(&bx.id) {
                return Err(format!("invalid box id '{}' on body '{}'", bx.id, b.id));
            }
            if !box_ids.insert(bx.id.clone()) {
                return Err(format!("duplicate box id '{}' on body '{}'", bx.id, b.id));
            }
            let c = parse_vec3(bx.center_m, &format!("box '{}'.center_m", bx.id))?;
            let h = parse_vec3(bx.half_m, &format!("box '{}'.half_m", bx.id))?;
            if h.x <= 0.0 || h.y <= 0.0 || h.z <= 0.0 || h.x > 100.0 || h.y > 100.0 || h.z > 100.0 {
                return Err(format!("box '{}' half_m must be finite positive <= 100", bx.id));
            }
            let q = parse_unit_quat(bx.quat_xyzw, &format!("box '{}'.quat_xyzw", bx.id))?;
            let vol = 8.0 * h.x * h.y * h.z;
            total_vol += vol;
            volumes.push(vol);
            pboxes.push(ParsedBox {
                center_local: c,
                half: h,
                quat_local: q,
            });
        }

        // Verify boxes inside each body are non-overlapping (allow flush touching seams <= 1e-4 m)
        let local_obbs: Vec<WorldObb> = pboxes
            .iter()
            .map(|bx| make_world_obb(bi, DVec3::ZERO, DQuat::IDENTITY, bx))
            .collect();
        for i in 0..local_obbs.len() {
            for j in (i + 1)..local_obbs.len() {
                if let Some(sat) = obb_sat_overlap(&local_obbs[i], &local_obbs[j]) {
                    if sat.penetration > 1e-4 {
                        return Err(format!(
                            "body '{}' has overlapping boxes (penetration={:.6} m)",
                            b.id, sat.penetration
                        ));
                    }
                }
            }
        }

        // Compute uniform-density CoM and inertia tensor in body-local then world-rest frame
        let mut com_local = DVec3::ZERO;
        for (bx, &vol) in pboxes.iter().zip(volumes.iter()) {
            let mk = b.mass_kg * (vol / total_vol);
            com_local += bx.center_local * mk;
        }
        com_local /= b.mass_kg;

        let mut inertia_local = DMat3::ZERO;
        for (bx, &vol) in pboxes.iter().zip(volumes.iter()) {
            let mk = b.mass_kg * (vol / total_vol);
            let ix = (mk / 3.0) * (bx.half.y * bx.half.y + bx.half.z * bx.half.z);
            let iy = (mk / 3.0) * (bx.half.x * bx.half.x + bx.half.z * bx.half.z);
            let iz = (mk / 3.0) * (bx.half.x * bx.half.x + bx.half.y * bx.half.y);
            let r_bx = DMat3::from_quat(bx.quat_local);
            let i_own = r_bx * DMat3::from_diagonal(DVec3::new(ix, iy, iz)) * r_bx.transpose();
            let offset = bx.center_local - com_local;
            inertia_local += i_own + mat3_outer_parallel_axis(offset, mk);
        }

        let r_body = DMat3::from_quat(rest_quat);
        let rest_com_world = rest_pos + rest_quat * com_local;
        let rest_inertia_world = r_body * inertia_local * r_body.transpose();
        let _ = invert_symmetric_inertia(rest_inertia_world)?;

        // Check world rest clearance against floor
        for bx in &pboxes {
            let obb = make_world_obb(bi, rest_pos, rest_quat, bx);
            let min_y = obb_corners(&obb)
                .iter()
                .map(|c| c.y)
                .fold(f64::INFINITY, f64::min);
            if min_y < req.floor_y_m - 1e-3 {
                return Err(format!(
                    "body '{}' starts below floor_y_m ({min_y:.5} < {:.5})",
                    b.id, req.floor_y_m
                ));
            }
        }

        if b.held {
            if held_root.is_some() {
                return Err("exactly one body must have held=true".into());
            }
            held_root = Some(bi);
        }

        parsed_bodies.push(ParsedBody {
            id: b.id.clone(),
            held: b.held,
            mass: b.mass_kg,
            rest_pos,
            rest_quat,
            rest_com_world,
            rest_inertia_world,
            boxes: pboxes,
        });
    }

    let root_idx = held_root.ok_or_else(|| "exactly one body must have held=true".to_string())?;

    // Parse & validate rooted tree bonds (a = parent, b = child)
    let mut bond_ids = BTreeSet::new();
    let mut parsed_bonds = Vec::with_capacity(req.bonds.len());
    let mut in_degree = vec![0usize; parsed_bodies.len()];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); parsed_bodies.len()];

    for bd in &req.bonds {
        if !is_valid_id(&bd.id) {
            return Err(format!("invalid bond id '{}'", bd.id));
        }
        if !bond_ids.insert(bd.id.clone()) {
            return Err(format!("duplicate bond id '{}'", bd.id));
        }
        let &a = body_index
            .get(&bd.a)
            .ok_or_else(|| format!("bond '{}' references unknown parent body '{}'", bd.id, bd.a))?;
        let &b = body_index
            .get(&bd.b)
            .ok_or_else(|| format!("bond '{}' references unknown child body '{}'", bd.id, bd.b))?;
        if a == b {
            return Err(format!("bond '{}' cannot connect body to itself", bd.id));
        }
        if b == root_idx {
            return Err(format!("bond '{}' cannot target held root as child", bd.id));
        }
        if !bd.max_force_n.is_finite() || bd.max_force_n <= 0.0 || !bd.max_torque_nm.is_finite() || bd.max_torque_nm <= 0.0 {
            return Err(format!("bond '{}' capacities must be finite positive numbers", bd.id));
        }
        let at_w = parse_vec3(bd.at_m, &format!("bond '{}'.at_m", bd.id))?;
        let da = min_distance_to_body_rest(at_w, &parsed_bodies[a], a);
        let db = min_distance_to_body_rest(at_w, &parsed_bodies[b], b);
        if da.min(db) > 0.15 {
            return Err(format!(
                "bond '{}' anchor is not on receiving parts (dist_a={da:.4}, dist_b={db:.4})",
                bd.id
            ));
        }
        in_degree[b] += 1;
        children[a].push(b);
        parsed_bonds.push(ParsedBond {
            id: bd.id.clone(),
            a,
            b,
            rest_anchor_world: at_w,
            max_force_n: bd.max_force_n,
            max_torque_nm: bd.max_torque_nm,
        });
    }

    for (bi, &deg) in in_degree.iter().enumerate() {
        if bi == root_idx && deg != 0 {
            return Err("held root must have in-degree 0".into());
        }
        if bi != root_idx && deg != 1 {
            return Err(format!(
                "body '{}' must have exactly 1 parent bond in rooted tree, got {deg}",
                parsed_bodies[bi].id
            ));
        }
    }
    let mut visited = vec![false; parsed_bodies.len()];
    let mut q = VecDeque::new();
    q.push_back(root_idx);
    visited[root_idx] = true;
    while let Some(u) = q.pop_front() {
        for &v in &children[u] {
            if visited[v] {
                return Err("bond graph contains a cycle".into());
            }
            visited[v] = true;
            q.push_back(v);
        }
    }
    if visited.iter().any(|&v| !v) {
        return Err("bond graph is disconnected from held root".into());
    }

    // Parse & validate load
    let &load_body = body_index
        .get(&req.load.body)
        .ok_or_else(|| format!("load references unknown body '{}'", req.load.body))?;
    if parsed_bodies[load_body].held {
        return Err("load cannot target held root body".into());
    }
    let load_at = parse_vec3(req.load.at_m, "load.at_m")?;
    let load_dist = min_distance_to_body_rest(load_at, &parsed_bodies[load_body], load_body);
    if load_dist > 0.15 {
        return Err(format!(
            "load.at_m is not on receiving body '{}' (dist={load_dist:.4})",
            req.load.body
        ));
    }
    let load_dir = parse_unit_vec3(req.load.direction, "load.direction")?;
    if !req.load.start_s.is_finite()
        || !req.load.duration_s.is_finite()
        || req.load.start_s < 0.0
        || req.load.duration_s <= 0.0
        || req.load.start_s >= req.duration_s
        || req.load.start_s + req.load.duration_s > req.duration_s + 1e-9
    {
        return Err("load timing window must lie inside [0, duration_s] with positive duration".into());
    }
    if !req.load.rated_n.is_finite()
        || !req.load.overload_n.is_finite()
        || req.load.rated_n < 0.0
        || req.load.overload_n <= req.load.rated_n
        || req.load.overload_n <= 0.0
    {
        return Err("load forces must satisfy 0 <= rated_n < overload_n".into());
    }
    let parsed_load = ParsedLoad {
        body: load_body,
        rest_at_world: load_at,
        direction: load_dir,
        start_s: req.load.start_s,
        end_s: (req.load.start_s + req.load.duration_s).min(req.duration_s),
        rated_n: req.load.rated_n,
        overload_n: req.load.overload_n,
    };

    Ok((req, parsed_bodies, parsed_bonds, parsed_load, root_idx, gravity))
}

fn build_cluster_from_members(
    members: Vec<usize>,
    bodies: &[ParsedBody],
    allow_held: bool,
    cur_poses: &[FramePose],
    cur_vels: &[DVec3],
    cur_omegas: &[DVec3],
) -> ClusterState {
    let anchored = allow_held && members.iter().any(|&bi| bodies[bi].held);
    let mut total_mass = 0.0f64;
    let mut rest_com = DVec3::ZERO;
    for &bi in &members {
        total_mass += bodies[bi].mass;
        rest_com += bodies[bi].rest_com_world * bodies[bi].mass;
    }
    rest_com /= total_mass;

    let mut rest_inertia = DMat3::ZERO;
    for &bi in &members {
        let r = bodies[bi].rest_com_world - rest_com;
        rest_inertia += bodies[bi].rest_inertia_world + mat3_outer_parallel_axis(r, bodies[bi].mass);
    }
    let rest_inv_inertia = invert_symmetric_inertia(rest_inertia).unwrap_or(DMat3::IDENTITY);

    // Derive exact current cluster frame & inherited velocity from first member (all members were rigidly locked!)
    let b0 = members[0];
    let delta_rot = (cur_poses[b0].quat * bodies[b0].rest_quat.inverse()).normalize();
    let com = cur_poses[b0].pos + delta_rot * (rest_com - bodies[b0].rest_pos);

    let (vel, omega) = if anchored {
        (DVec3::ZERO, DVec3::ZERO)
    } else {
        // Compute exact CoM velocity & angular velocity from member linear/angular velocities
        let mut p_lin = DVec3::ZERO;
        let omega0 = cur_omegas[b0];
        for &bi in &members {
            p_lin += cur_vels[bi] * bodies[bi].mass;
        }
        (p_lin / total_mass, omega0)
    };

    ClusterState {
        members,
        anchored,
        inv_mass: if anchored { 0.0 } else { 1.0 / total_mass },
        rest_com,
        rest_inertia,
        rest_inv_inertia,
        com,
        delta_rot,
        vel,
        omega,
        sleeping: false,
    }
}

fn cluster_world_inv_inertia(c: &ClusterState) -> DMat3 {
    if c.anchored {
        return DMat3::ZERO;
    }
    let r = DMat3::from_quat(c.delta_rot);
    r * c.rest_inv_inertia * r.transpose()
}

fn cluster_world_inertia(c: &ClusterState) -> DMat3 {
    let r = DMat3::from_quat(c.delta_rot);
    r * c.rest_inertia * r.transpose()
}

fn body_world_pose_in_cluster(c: &ClusterState, b: &ParsedBody) -> FramePose {
    if c.anchored {
        FramePose {
            pos: b.rest_pos,
            quat: b.rest_quat,
        }
    } else {
        FramePose {
            pos: c.com + c.delta_rot * (b.rest_pos - c.rest_com),
            quat: (c.delta_rot * b.rest_quat).normalize(),
        }
    }
}

fn body_world_com_in_cluster(c: &ClusterState, b: &ParsedBody) -> DVec3 {
    if c.anchored {
        b.rest_com_world
    } else {
        c.com + c.delta_rot * (b.rest_com_world - c.rest_com)
    }
}

fn world_point_on_body(c: &ClusterState, _b: &ParsedBody, rest_world_pt: DVec3) -> DVec3 {
    if c.anchored {
        rest_world_pt
    } else {
        c.com + c.delta_rot * (rest_world_pt - c.rest_com)
    }
}

fn rebuild_clusters(
    n_bodies: usize,
    bodies: &[ParsedBody],
    bonds: &[ParsedBond],
    bond_intact: &[bool],
    allow_held: bool,
    cur_poses: &[FramePose],
    cur_vels: &[DVec3],
    cur_omegas: &[DVec3],
) -> (Vec<ClusterState>, Vec<usize>) {
    let mut adj = vec![Vec::new(); n_bodies];
    for (ei, bd) in bonds.iter().enumerate() {
        if bond_intact[ei] {
            adj[bd.a].push(bd.b);
            adj[bd.b].push(bd.a);
        }
    }
    let mut visited = vec![false; n_bodies];
    let mut clusters = Vec::new();
    let mut body_to_cluster = vec![0usize; n_bodies];

    for start in 0..n_bodies {
        if visited[start] {
            continue;
        }
        let mut comp = Vec::new();
        let mut q = VecDeque::new();
        q.push_back(start);
        visited[start] = true;
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    q.push_back(v);
                }
            }
        }
        comp.sort_unstable();
        let cid = clusters.len();
        for &bi in &comp {
            body_to_cluster[bi] = cid;
        }
        clusters.push(build_cluster_from_members(
            comp, bodies, allow_held, cur_poses, cur_vels, cur_omegas,
        ));
    }
    (clusters, body_to_cluster)
}

fn collect_cluster_obbs(clusters: &[ClusterState], bodies: &[ParsedBody]) -> Vec<(usize, WorldObb)> {
    let mut out = Vec::new();
    for (ci, c) in clusters.iter().enumerate() {
        for &bi in &c.members {
            let pose = body_world_pose_in_cluster(c, &bodies[bi]);
            for bx in &bodies[bi].boxes {
                out.push((ci, make_world_obb(bi, pose.pos, pose.quat, bx)));
            }
        }
    }
    out
}

fn detect_contacts(
    clusters: &[ClusterState],
    bodies: &[ParsedBody],
    floor_y: f64,
    contact_margin: f64,
) -> Vec<ContactPoint> {
    let obbs = collect_cluster_obbs(clusters, bodies);
    let mut contacts = Vec::new();

    // 1. Dynamic cluster OBBs vs floor
    for (ci, obb) in &obbs {
        if clusters[*ci].anchored {
            continue;
        }
        if obb.aabb_min.y > floor_y + contact_margin {
            continue;
        }
        for corner in obb_corners(obb) {
            let pen = floor_y - corner.y;
            if pen >= -contact_margin {
                contacts.push(ContactPoint {
                    cluster_a: *ci,
                    cluster_b: None,
                    body_a: obb.body_idx,
                    other_id: "floor".to_string(),
                    point: DVec3::new(corner.x, corner.y.max(floor_y), corner.z),
                    normal: DVec3::Y,
                    penetration: pen.max(0.0),
                });
            }
        }
    }

    // 2. OBB vs OBB across distinct clusters (never whole-body hull bridging!)
    for i in 0..obbs.len() {
        let (ci, ref oa) = obbs[i];
        for j in (i + 1)..obbs.len() {
            let (cj, ref ob) = obbs[j];
            if ci == cj {
                continue;
            }
            if clusters[ci].anchored && clusters[cj].anchored {
                continue;
            }
            let hits = obb_obb_contacts(oa, ob);
            for (pt, n_b_to_a, pen) in hits {
                // Orient so cluster_a is dynamic whenever one is anchored
                if clusters[ci].anchored {
                    contacts.push(ContactPoint {
                        cluster_a: cj,
                        cluster_b: Some(ci),
                        body_a: ob.body_idx,
                        other_id: bodies[oa.body_idx].id.clone(),
                        point: pt,
                        normal: -n_b_to_a,
                        penetration: pen,
                    });
                } else {
                    contacts.push(ContactPoint {
                        cluster_a: ci,
                        cluster_b: Some(cj),
                        body_a: oa.body_idx,
                        other_id: bodies[ob.body_idx].id.clone(),
                        point: pt,
                        normal: n_b_to_a,
                        penetration: pen,
                    });
                }
            }
        }
    }

    contacts
}

fn min_floor_clearance_at(c: &ClusterState, com: DVec3, rot: DQuat, bodies: &[ParsedBody], floor_y: f64) -> f64 {
    let mut best_y = f64::INFINITY;
    for &bi in &c.members {
        let b = &bodies[bi];
        let pos = com + rot * (b.rest_pos - c.rest_com);
        let quat = (rot * b.rest_quat).normalize();
        for bx in &b.boxes {
            let obb = make_world_obb(bi, pos, quat, bx);
            for corner in obb_corners(&obb) {
                let clr = corner.y - floor_y;
                if clr < best_y {
                    best_y = clr;
                }
            }
        }
    }
    best_y
}

fn subtree_bodies_on_b_side(
    bond_idx: usize,
    bonds: &[ParsedBond],
    bond_intact: &[bool],
    n_bodies: usize,
) -> Vec<usize> {
    let mut adj = vec![Vec::new(); n_bodies];
    for (ei, bd) in bonds.iter().enumerate() {
        if ei != bond_idx && bond_intact[ei] {
            adj[bd.a].push(bd.b);
            adj[bd.b].push(bd.a);
        }
    }
    let start = bonds[bond_idx].b;
    let mut vis = vec![false; n_bodies];
    let mut out = Vec::new();
    let mut q = VecDeque::new();
    q.push_back(start);
    vis[start] = true;
    while let Some(u) = q.pop_front() {
        out.push(u);
        for &v in &adj[u] {
            if !vis[v] {
                vis[v] = true;
                q.push_back(v);
            }
        }
    }
    out
}

fn snapshot_poses(clusters: &[ClusterState], body_to_cluster: &[usize], bodies: &[ParsedBody]) -> Vec<FramePose> {
    (0..bodies.len())
        .map(|bi| body_world_pose_in_cluster(&clusters[body_to_cluster[bi]], &bodies[bi]))
        .collect()
}

fn snapshot_body_vels(
    clusters: &[ClusterState],
    body_to_cluster: &[usize],
    bodies: &[ParsedBody],
) -> (Vec<DVec3>, Vec<DVec3>) {
    let mut vels = Vec::with_capacity(bodies.len());
    let mut omegas = Vec::with_capacity(bodies.len());
    for (bi, b) in bodies.iter().enumerate() {
        let c = &clusters[body_to_cluster[bi]];
        if c.anchored {
            vels.push(DVec3::ZERO);
            omegas.push(DVec3::ZERO);
        } else {
            let com_b = body_world_com_in_cluster(c, b);
            vels.push(c.vel + c.omega.cross(com_b - c.com));
            omegas.push(c.omega);
        }
    }
    (vels, omegas)
}

#[allow(clippy::too_many_arguments)]
fn run_simulation(
    bodies: &[ParsedBody],
    bonds: &[ParsedBond],
    load: &ParsedLoad,
    load_force_n: f64,
    gravity: DVec3,
    floor_y: f64,
    duration_s: f64,
    dt_base: f64,
    allow_held: bool,
    record_frames: bool,
    fps: f64,
) -> SimOutput {
    let n = bodies.len();
    let mut bond_intact = vec![true; bonds.len()];
    let rest_poses: Vec<FramePose> = bodies
        .iter()
        .map(|b| FramePose {
            pos: b.rest_pos,
            quat: b.rest_quat,
        })
        .collect();
    let zero_v = vec![DVec3::ZERO; n];
    let (mut clusters, mut body_to_cluster) =
        rebuild_clusters(n, bodies, bonds, &bond_intact, allow_held, &rest_poses, &zero_v, &zero_v);

    let mut bond_peaks: Vec<BondPeakDiag> = bonds
        .iter()
        .map(|bd| BondPeakDiag {
            id: bd.id.clone(),
            peak_force_n: 0.0,
            peak_torque_nm: 0.0,
            broken: false,
            release_time_s: None,
        })
        .collect();

    let mut events: Vec<SimEvent> = Vec::new();
    let mut last_impact_time: BTreeMap<(usize, String), f64> = BTreeMap::new();
    let mut first_broken_bond: Option<String> = None;
    let mut first_release_time_s: Option<f64> = None;
    let mut first_impact_time_s: Option<f64> = None;
    let mut impact_poses: Option<Vec<FramePose>> = None;
    let mut max_prebreak_drift_m = 0.0f64;
    let mut max_penetration_m = 0.0f64;
    let mut max_disp_m = 0.0f64;
    let mut velocity_inheritance_err_mps = 0.0f64;
    let mut velocity_inheritance_checked = false;
    let mut unsupported_contact: Option<String> = None;

    // Build deterministic sample grid (48 Hz + 0 + duration + load edges)
    let mut sample_times: Vec<f64> = Vec::new();
    if record_frames {
        let n_frames = (duration_s * fps).round() as usize;
        for k in 0..=n_frames {
            let t = ((k as f64) / fps).min(duration_s);
            sample_times.push(t);
        }
        sample_times.push(duration_s);
        sample_times.push(load.start_s);
        sample_times.push(load.end_s);
        sample_times.sort_by(f64::total_cmp);
        sample_times.dedup_by(|a, b| (*a - *b).abs() < 1e-11);
    }
    let mut frames: Vec<SimFrame> = Vec::new();
    let mut next_sample_idx = 0usize;
    if record_frames && !sample_times.is_empty() && sample_times[0] == 0.0 {
        frames.push(SimFrame {
            time_s: 0.0,
            poses: snapshot_poses(&clusters, &body_to_cluster, bodies),
        });
        next_sample_idx = 1;
    }

    // Exact load-edge breakpoints so off-grid load windows align identically at 240 Hz & 480 Hz!
    let load_edges = [load.start_s, load.end_s];

    let mut t = 0.0f64;
    let mut step_guard = 0usize;
    let max_steps = ((duration_s / dt_base).ceil() as usize) * 4 + 256;

    while t < duration_s - 1e-11 && step_guard < max_steps {
        step_guard += 1;
        let mut t_target = (t + dt_base).min(duration_s);
        for &edge in &load_edges {
            if edge > t + 1e-11 && edge < t_target - 1e-11 {
                t_target = edge;
            }
        }
        if record_frames {
            while next_sample_idx < sample_times.len() && sample_times[next_sample_idx] <= t + 1e-11 {
                next_sample_idx += 1;
            }
            if next_sample_idx < sample_times.len() && sample_times[next_sample_idx] < t_target - 1e-11 {
                t_target = sample_times[next_sample_idx];
            }
        }
        let dt = t_target - t;
        if dt <= 1e-12 {
            t = t_target;
            continue;
        }

        // Load is active over [start_s, end_s) — inclusive start, exclusive end!
        let load_active = load_force_n > 0.0 && t >= load.start_s - 1e-11 && t < load.end_s - 1e-11;

        // 1. External forces and torques per body at time t
        let mut f_body = vec![DVec3::ZERO; n];
        let mut tau_body = vec![DVec3::ZERO; n];
        for (bi, b) in bodies.iter().enumerate() {
            f_body[bi] = gravity * b.mass;
        }
        if load_active {
            let bi = load.body;
            let c = &clusters[body_to_cluster[bi]];
            let pt_w = world_point_on_body(c, &bodies[bi], load.rest_at_world);
            let com_b = body_world_com_in_cluster(c, &bodies[bi]);
            let f_l = load.direction * load_force_n;
            f_body[bi] += f_l;
            tau_body[bi] += (pt_w - com_b).cross(f_l);
        }

        // Compute net cluster acceleration (for exact d'Alembert internal bond wrenches on free clusters!)
        let mut cluster_acc = vec![DVec3::ZERO; clusters.len()];
        let mut cluster_alpha = vec![DVec3::ZERO; clusters.len()];
        for (ci, c) in clusters.iter().enumerate() {
            if c.anchored {
                continue;
            }
            let mut f_net = DVec3::ZERO;
            let mut t_net = DVec3::ZERO;
            for &bi in &c.members {
                let com_b = body_world_com_in_cluster(c, &bodies[bi]);
                f_net += f_body[bi];
                t_net += tau_body[bi] + (com_b - c.com).cross(f_body[bi]);
            }
            let i_w = cluster_world_inertia(c);
            let inv_i_w = cluster_world_inv_inertia(c);
            cluster_acc[ci] = f_net * c.inv_mass;
            cluster_alpha[ci] = inv_i_w * (t_net - c.omega.cross(i_w * c.omega));
        }

        // 2. Evaluate all intact bonds using exact tree / d'Alembert equilibrium
        let mut newly_broken: Vec<usize> = Vec::new();
        for (ei, bd) in bonds.iter().enumerate() {
            if !bond_intact[ei] {
                continue;
            }
            let ci = body_to_cluster[bd.a];
            let c = &clusters[ci];
            let sub = subtree_bodies_on_b_side(ei, bonds, &bond_intact, n);
            let anchor_w = world_point_on_body(c, &bodies[bd.a], bd.rest_anchor_world);

            let mut f_bond = DVec3::ZERO;
            let mut m_bond = DVec3::ZERO;
            for &bi in &sub {
                let b = &bodies[bi];
                let com_b = body_world_com_in_cluster(c, b);
                let (fi, ti) = if c.anchored {
                    // Static equilibrium: bond reacts against external force & moment on downstream subtree
                    (-f_body[bi], -tau_body[bi])
                } else {
                    let r_c = com_b - c.com;
                    let a_b = cluster_acc[ci]
                        + cluster_alpha[ci].cross(r_c)
                        + c.omega.cross(c.omega.cross(r_c));
                    let r_q = DMat3::from_quat(c.delta_rot);
                    let i_b = r_q * b.rest_inertia_world * r_q.transpose();
                    let d_f = b.mass * a_b - f_body[bi];
                    let d_t = i_b * cluster_alpha[ci] + c.omega.cross(i_b * c.omega) - tau_body[bi];
                    (d_f, d_t)
                };
                f_bond += fi;
                m_bond += ti + (com_b - anchor_w).cross(fi);
            }

            let f_mag = f_bond.length();
            let m_mag = m_bond.length();
            bond_peaks[ei].peak_force_n = bond_peaks[ei].peak_force_n.max(f_mag);
            bond_peaks[ei].peak_torque_nm = bond_peaks[ei].peak_torque_nm.max(m_mag);

            if f_mag > bd.max_force_n || m_mag > bd.max_torque_nm {
                newly_broken.push(ei);
            }
        }

        if !newly_broken.is_empty() {
            let pre_poses = snapshot_poses(&clusters, &body_to_cluster, bodies);
            let (pre_vels, pre_omegas) = snapshot_body_vels(&clusters, &body_to_cluster, bodies);

            if record_frames {
                frames.push(SimFrame {
                    time_s: t,
                    poses: pre_poses.clone(),
                });
            }

            for &ei in &newly_broken {
                bond_intact[ei] = false;
                bond_peaks[ei].broken = true;
                bond_peaks[ei].release_time_s = Some(t);
                if first_broken_bond.is_none() {
                    first_broken_bond = Some(bonds[ei].id.clone());
                    first_release_time_s = Some(t);
                }
                events.push(SimEvent {
                    kind: "release",
                    time_s: t,
                    bond_id: Some(bonds[ei].id.clone()),
                    body_id: bodies[bonds[ei].b].id.clone(),
                    other_id: None,
                });
            }

            let (new_clusters, new_map) = rebuild_clusters(
                n,
                bodies,
                bonds,
                &bond_intact,
                allow_held,
                &pre_poses,
                &pre_vels,
                &pre_omegas,
            );

            // Verify exact velocity inheritance: child body velocity == parent v + omega x r
            let (post_vels, post_omegas) = snapshot_body_vels(&new_clusters, &new_map, bodies);
            for bi in 0..n {
                let dv = (post_vels[bi] - pre_vels[bi]).length();
                let dw = (post_omegas[bi] - pre_omegas[bi]).length();
                velocity_inheritance_err_mps = velocity_inheritance_err_mps.max(dv).max(dw);
            }
            velocity_inheritance_checked = true;

            clusters = new_clusters;
            body_to_cluster = new_map;
        }

        // Measure pre-break relative drift while all bonds remain intact
        if first_broken_bond.is_none() && allow_held {
            let cur_poses = snapshot_poses(&clusters, &body_to_cluster, bodies);
            for bi in 0..n {
                let dp = (cur_poses[bi].pos - bodies[bi].rest_pos).length();
                max_prebreak_drift_m = max_prebreak_drift_m.max(dp);
            }
        }

        // 3. Recompute cluster accelerations after any bond split (2nd-order midpoint kinematics!)
        let mut step_acc = vec![DVec3::ZERO; clusters.len()];
        let mut step_alpha = vec![DVec3::ZERO; clusters.len()];
        for (ci, c) in clusters.iter_mut().enumerate() {
            if c.anchored {
                c.vel = DVec3::ZERO;
                c.omega = DVec3::ZERO;
                continue;
            }
            if c.sleeping && load_active && c.members.contains(&load.body) {
                c.sleeping = false;
            }
            if c.sleeping {
                continue;
            }
            let mut f_net = DVec3::ZERO;
            let mut t_net = DVec3::ZERO;
            for &bi in &c.members {
                let com_b = body_world_com_in_cluster(c, &bodies[bi]);
                f_net += f_body[bi];
                t_net += tau_body[bi] + (com_b - c.com).cross(f_body[bi]);
            }
            let i_w = cluster_world_inertia(c);
            let inv_i_w = cluster_world_inv_inertia(c);
            step_acc[ci] = f_net * c.inv_mass;
            step_alpha[ci] = inv_i_w * (t_net - c.omega.cross(i_w * c.omega));
        }

        // Helper: 2nd-order midpoint kinematics over any sub-step h (exact for constant acceleration!)
        let advance_midpoint = |c: &ClusterState, acc: DVec3, alpha: DVec3, h: f64| -> (DVec3, DQuat, DVec3, DVec3) {
            if c.anchored || c.sleeping {
                return (c.com, c.delta_rot, DVec3::ZERO, DVec3::ZERO);
            }
            let v_mid = c.vel + acc * (0.5 * h);
            let w_mid = c.omega + alpha * (0.5 * h);
            let next_com = c.com + v_mid * h;
            let w_len = w_mid.length();
            let next_rot = if w_len * h > 1e-12 {
                (DQuat::from_axis_angle(w_mid / w_len, w_len * h) * c.delta_rot).normalize()
            } else {
                c.delta_rot
            };
            let next_v = (c.vel + acc * h) * (1.0 - 0.02 * h).max(0.0);
            let next_w = (c.omega + alpha * h) * (1.0 - 0.05 * h).max(0.0);
            (next_com, next_rot, next_v, next_w)
        };

        // 4. Exact sub-step TOI detection for BOTH floor and new OBB-vs-OBB impacts!
        let pre_contacts = detect_contacts(&clusters, bodies, floor_y, 2e-4);
        let pre_obb_pairs: BTreeSet<(usize, usize)> = pre_contacts
            .iter()
            .filter_map(|ct| {
                ct.cluster_b
                    .map(|cb| (ct.cluster_a.min(cb), ct.cluster_a.max(cb)))
            })
            .collect();

        let mut earliest_toi: Option<(f64, Option<usize>)> = None;
        for (ci, c) in clusters.iter().enumerate() {
            if c.anchored || c.sleeping {
                continue;
            }
            let clr0 = min_floor_clearance_at(c, c.com, c.delta_rot, bodies, floor_y);
            let (next_com, next_rot, _, _) = advance_midpoint(c, step_acc[ci], step_alpha[ci], dt);
            let clr1 = min_floor_clearance_at(c, next_com, next_rot, bodies, floor_y);
            if clr0 > 1e-4 && clr1 <= 0.0 {
                let mut lo = 0.0f64;
                let mut hi = dt;
                for _ in 0..16 {
                    let mid = 0.5 * (lo + hi);
                    let (mc, mr, _, _) = advance_midpoint(c, step_acc[ci], step_alpha[ci], mid);
                    let cm = min_floor_clearance_at(c, mc, mr, bodies, floor_y);
                    if cm > 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let hit_dt = hi;
                if earliest_toi.is_none_or(|(best_dt, _)| hit_dt < best_dt) {
                    earliest_toi = Some((hit_dt, Some(ci)));
                }
            }
        }

        // Check for newly-forming OBB-vs-OBB impact over dt and bisect its exact TOI
        let probe_dt = earliest_toi.map_or(dt, |(h, _)| h);
        let has_new_obb_hit = |h: f64| -> bool {
            let mut probe = clusters.clone();
            for (ci, c) in probe.iter_mut().enumerate() {
                if !c.anchored && !c.sleeping {
                    let (nc, nr, _, _) = advance_midpoint(c, step_acc[ci], step_alpha[ci], h);
                    c.com = nc;
                    c.delta_rot = nr;
                }
            }
            detect_contacts(&probe, bodies, floor_y, 0.0).iter().any(|ct| {
                ct.penetration > 1e-5
                    && ct.cluster_b.is_some_and(|cb| {
                        let pair = (ct.cluster_a.min(cb), ct.cluster_a.max(cb));
                        !pre_obb_pairs.contains(&pair)
                    })
            })
        };
        if clusters.len() > 1 && has_new_obb_hit(probe_dt) {
            let mut lo = 0.0f64;
            let mut hi = probe_dt;
            for _ in 0..14 {
                let mid = 0.5 * (lo + hi);
                if has_new_obb_hit(mid) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            if earliest_toi.is_none_or(|(best_dt, _)| hi < best_dt) {
                earliest_toi = Some((hi, None));
            }
        }

        let (step_dt, floor_hit_ci) = if let Some((hit_dt, fci)) = earliest_toi {
            (hit_dt.max(1e-7), fci)
        } else {
            (dt, None)
        };

        // 5. Advance cluster poses and velocities over exact step_dt
        for (ci, c) in clusters.iter_mut().enumerate() {
            if c.anchored || c.sleeping {
                continue;
            }
            let (nc, nr, nv, nw) = advance_midpoint(c, step_acc[ci], step_alpha[ci], step_dt);
            c.com = nc;
            c.delta_rot = nr;
            c.vel = nv;
            c.omega = nw;
        }
        t += step_dt;

        // 6. Detect & resolve OBB-vs-floor and OBB-vs-OBB contacts via PGS impulse + split position projection
        let contacts = detect_contacts(&clusters, bodies, floor_y, 2e-4);
        if !contacts.is_empty() {
            // Wake any sleeping cluster in contact with a moving cluster
            for ct in &contacts {
                if let Some(cb) = ct.cluster_b {
                    if !clusters[ct.cluster_a].sleeping || !clusters[cb].sleeping {
                        clusters[ct.cluster_a].sleeping = false;
                        clusters[cb].sleeping = false;
                    }
                }
            }

            let mut acc_jn = vec![0.0f64; contacts.len()];
            let mut acc_jt1 = vec![0.0f64; contacts.len()];
            let mut acc_jt2 = vec![0.0f64; contacts.len()];
            let mut init_vn = vec![0.0f64; contacts.len()];
            let mut tangents: Vec<(DVec3, DVec3)> = Vec::with_capacity(contacts.len());

            for (k, ct) in contacts.iter().enumerate() {
                let ca = &clusters[ct.cluster_a];
                let ra = ct.point - ca.com;
                let va = ca.vel + ca.omega.cross(ra);
                let vb = if let Some(cb_idx) = ct.cluster_b {
                    let cb = &clusters[cb_idx];
                    cb.vel + cb.omega.cross(ct.point - cb.com)
                } else {
                    DVec3::ZERO
                };
                init_vn[k] = (va - vb).dot(ct.normal);
                let ref_axis = if ct.normal.x.abs() < 0.8 { DVec3::X } else { DVec3::Z };
                let t1 = ct.normal.cross(ref_axis).normalize();
                let t2 = ct.normal.cross(t1).normalize();
                tangents.push((t1, t2));
            }

            // Record genuine approaching impacts BEFORE impulse wipes velocity
            let mut recorded_this_step = BTreeSet::new();
            for (k, ct) in contacts.iter().enumerate() {
                let is_floor_toi = floor_hit_ci.is_some_and(|hci| hci == ct.cluster_a && ct.other_id == "floor");
                let real_hit = init_vn[k] < -0.20 || (is_floor_toi && init_vn[k] < -0.05);
                if real_hit {
                    let key = (ct.body_a, ct.other_id.clone());
                    let debounced = last_impact_time
                        .get(&key)
                        .is_some_and(|&prev_t| t - prev_t < 0.08);
                    if !debounced && recorded_this_step.insert(key.clone()) {
                        last_impact_time.insert(key, t);
                        let snap = snapshot_poses(&clusters, &body_to_cluster, bodies);
                        if first_impact_time_s.is_none() {
                            first_impact_time_s = Some(t);
                            impact_poses = Some(snap.clone());
                        }
                        events.push(SimEvent {
                            kind: "impact",
                            time_s: t,
                            bond_id: None,
                            body_id: bodies[ct.body_a].id.clone(),
                            other_id: Some(ct.other_id.clone()),
                        });
                        if record_frames {
                            frames.push(SimFrame {
                                time_s: t,
                                poses: snap,
                            });
                        }
                    }
                }
            }

            let inv_inertias: Vec<DMat3> = clusters.iter().map(cluster_world_inv_inertia).collect();

            for _iter in 0..PGS_ITERS {
                for (k, ct) in contacts.iter().enumerate() {
                    let ia = ct.cluster_a;
                    let ib_opt = ct.cluster_b;
                    let ra = ct.point - clusters[ia].com;
                    let va = clusters[ia].vel + clusters[ia].omega.cross(ra);
                    let (rb, vb, inv_mb, inv_ib) = if let Some(ib) = ib_opt {
                        let rb = ct.point - clusters[ib].com;
                        let vb = clusters[ib].vel + clusters[ib].omega.cross(rb);
                        (rb, vb, clusters[ib].inv_mass, inv_inertias[ib])
                    } else {
                        (DVec3::ZERO, DVec3::ZERO, 0.0, DMat3::ZERO)
                    };
                    let inv_ma = clusters[ia].inv_mass;
                    let inv_ia = inv_inertias[ia];
                    let v_rel = va - vb;

                    // Normal impulse
                    let rn_a = ra.cross(ct.normal);
                    let rn_b = rb.cross(ct.normal);
                    let k_n = inv_ma
                        + inv_mb
                        + ct.normal.dot((inv_ia * rn_a).cross(ra) + (inv_ib * rn_b).cross(rb));
                    if k_n > 1e-12 {
                        let e = if -init_vn[k] > RESTITUTION_THRESHOLD_MPS {
                            RESTITUTION_COEFF
                        } else {
                            0.0
                        };
                        let bias = (BAUMGARTE_BETA / step_dt.max(1e-4))
                            * (ct.penetration - CONTACT_SLOP_M).max(0.0);
                        let vn = v_rel.dot(ct.normal);
                        let dj = (-(vn + e * init_vn[k].min(0.0)) + bias) / k_n;
                        let old = acc_jn[k];
                        acc_jn[k] = (old + dj).max(0.0);
                        let apply = acc_jn[k] - old;
                        if apply.abs() > 0.0 {
                            let imp = ct.normal * apply;
                            if !clusters[ia].anchored {
                                clusters[ia].vel += imp * inv_ma;
                                clusters[ia].omega += inv_ia * ra.cross(imp);
                            }
                            if let Some(ib) = ib_opt {
                                if !clusters[ib].anchored {
                                    clusters[ib].vel -= imp * inv_mb;
                                    clusters[ib].omega -= inv_ib * rb.cross(imp);
                                }
                            }
                        }
                    }

                    // Coulomb friction along orthogonal tangents
                    let (t1, t2) = tangents[k];
                    for (ti, acc_jt) in [(t1, &mut acc_jt1[k]), (t2, &mut acc_jt2[k])] {
                        let va_now = clusters[ia].vel + clusters[ia].omega.cross(ra);
                        let vb_now = if let Some(ib) = ib_opt {
                            clusters[ib].vel + clusters[ib].omega.cross(rb)
                        } else {
                            DVec3::ZERO
                        };
                        let vt = (va_now - vb_now).dot(ti);
                        let rt_a = ra.cross(ti);
                        let rt_b = rb.cross(ti);
                        let k_t = inv_ma
                            + inv_mb
                            + ti.dot((inv_ia * rt_a).cross(ra) + (inv_ib * rt_b).cross(rb));
                        if k_t > 1e-12 {
                            let max_f = FRICTION_MU * acc_jn[k];
                            let djt = -vt / k_t;
                            let old = *acc_jt;
                            *acc_jt = (old + djt).clamp(-max_f, max_f);
                            let apply = *acc_jt - old;
                            if apply.abs() > 0.0 {
                                let imp = ti * apply;
                                if !clusters[ia].anchored {
                                    clusters[ia].vel += imp * inv_ma;
                                    clusters[ia].omega += inv_ia * ra.cross(imp);
                                }
                                if let Some(ib) = ib_opt {
                                    if !clusters[ib].anchored {
                                        clusters[ib].vel -= imp * inv_mb;
                                        clusters[ib].omega -= inv_ib * rb.cross(imp);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Iterative positional projection pass to eliminate residual penetration cleanly without energy injection
            for _proj_iter in 0..4 {
                let proj_contacts = detect_contacts(&clusters, bodies, floor_y, 0.0);
                let mut any_corr = false;
                for ct in &proj_contacts {
                    let corr = (ct.penetration - 0.5 * CONTACT_SLOP_M).max(0.0);
                    if corr <= 1e-6 {
                        continue;
                    }
                    let ia = ct.cluster_a;
                    let inv_ma = clusters[ia].inv_mass;
                    let inv_mb = ct.cluster_b.map_or(0.0, |ib| clusters[ib].inv_mass);
                    let inv_sum = inv_ma + inv_mb;
                    if inv_sum <= 1e-12 {
                        continue;
                    }
                    let shift = ct.normal * (0.85 * corr / inv_sum);
                    if !clusters[ia].anchored {
                        clusters[ia].com += shift * inv_ma;
                    }
                    if let Some(ib) = ct.cluster_b {
                        if !clusters[ib].anchored {
                            clusters[ib].com -= shift * inv_mb;
                        }
                    }
                    any_corr = true;
                }
                if !any_corr {
                    break;
                }
            }

            // Re-evaluate post-projection residual penetration
            let post_contacts = detect_contacts(&clusters, bodies, floor_y, 0.0);
            for pc in &post_contacts {
                max_penetration_m = max_penetration_m.max(pc.penetration);
            }

            // Snap nearly-stopped grounded clusters to clean sleep
            for (ci, c) in clusters.iter_mut().enumerate() {
                if c.anchored || (load_active && c.members.contains(&load.body)) {
                    continue;
                }
                let touching = contacts.iter().any(|ct| ct.cluster_a == ci || ct.cluster_b == Some(ci));
                if touching && c.vel.length() < 3e-3 && c.omega.length() < 8e-3 {
                    c.vel = DVec3::ZERO;
                    c.omega = DVec3::ZERO;
                }
            }
        }

        // Check non-finite explosion
        for c in &clusters {
            if !c.com.is_finite() || !c.delta_rot.is_finite() || !c.vel.is_finite() || !c.omega.is_finite() {
                unsupported_contact = Some("non_finite_state_during_contact".into());
                break;
            }
        }
        if unsupported_contact.is_some() {
            break;
        }

        let cur_poses = snapshot_poses(&clusters, &body_to_cluster, bodies);
        for bi in 0..n {
            max_disp_m = max_disp_m.max((cur_poses[bi].pos - bodies[bi].rest_pos).length());
        }

        if record_frames {
            while next_sample_idx < sample_times.len() && sample_times[next_sample_idx] <= t + 1e-10 {
                if (sample_times[next_sample_idx] - t).abs() <= 1e-9 {
                    frames.push(SimFrame {
                        time_s: t,
                        poses: cur_poses.clone(),
                    });
                }
                next_sample_idx += 1;
            }
        }
    }

    let final_poses = snapshot_poses(&clusters, &body_to_cluster, bodies);
    let (final_vels, _) = snapshot_body_vels(&clusters, &body_to_cluster, bodies);
    let final_max_speed_mps = final_vels
        .iter()
        .map(|v| v.length())
        .fold(0.0f64, f64::max);

    if record_frames {
        frames.push(SimFrame {
            time_s: duration_s,
            poses: final_poses.clone(),
        });
        // Sort chronologically and ensure strictly increasing unique timestamps at f32 resolution
        // while keeping exact event frames!
        let event_times: Vec<f64> = events.iter().map(|e| e.time_s).collect();
        frames.sort_by(|a, b| a.time_s.total_cmp(&b.time_s));
        let mut deduped: Vec<SimFrame> = Vec::with_capacity(frames.len());
        for fr in frames {
            if let Some(last) = deduped.last_mut() {
                if (last.time_s as f32) == (fr.time_s as f32) {
                    let fr_is_event = event_times.iter().any(|&et| (et - fr.time_s).abs() < 1e-9);
                    let last_is_event = event_times.iter().any(|&et| (et - last.time_s).abs() < 1e-9);
                    if fr_is_event && !last_is_event {
                        *last = fr;
                    }
                    continue;
                }
            }
            deduped.push(fr);
        }
        frames = deduped;
    }

    SimOutput {
        frames,
        events,
        bond_peaks,
        first_broken_bond,
        first_release_time_s,
        first_impact_time_s,
        max_prebreak_drift_m,
        max_penetration_m,
        max_disp_m,
        velocity_inheritance_err_mps,
        velocity_inheritance_checked,
        unsupported_contact,
        final_poses,
        impact_poses,
        final_max_speed_mps,
    }
}

fn quat_angle_deg(a: DQuat, b: DQuat) -> f64 {
    let dot = a.dot(b).abs().clamp(0.0, 1.0);
    (2.0 * dot.acos()).to_degrees()
}

/// Entry point for `op: "breakable_prop"` (`bluedraft.breakable-prop.v1`).
pub fn run_breakable_prop(request: &Value) -> Result<Value, String> {
    let (req, bodies, bonds, load, _root_idx, gravity) = parse_request(request)?;

    // 1. Primary overload run at 240 Hz (recorded frames)
    let over_240 = run_simulation(
        &bodies,
        &bonds,
        &load,
        load.overload_n,
        gravity,
        req.floor_y_m,
        req.duration_s,
        DT_COARSE,
        true,
        true,
        req.fps,
    );

    // 2. Fine-step overload run at 480 Hz (convergence proof)
    let over_480 = run_simulation(
        &bodies,
        &bonds,
        &load,
        load.overload_n,
        gravity,
        req.floor_y_m,
        req.duration_s,
        DT_FINE,
        true,
        false,
        req.fps,
    );

    // 3. Rated hold run (no pose rows returned)
    let rated_240 = run_simulation(
        &bodies,
        &bonds,
        &load,
        load.rated_n,
        gravity,
        req.floor_y_m,
        req.duration_s,
        DT_COARSE,
        true,
        false,
        req.fps,
    );

    // 4. No-load hold diagnostic (gravity alone must keep assembly intact)
    let noload_240 = run_simulation(
        &bodies,
        &bonds,
        &load,
        0.0,
        gravity,
        req.floor_y_m,
        req.duration_s,
        DT_COARSE,
        true,
        false,
        req.fps,
    );

    // 5. Negative control: support removed (anchor + supporting floor removed under gravity + rated load)
    let support_removed_run = run_simulation(
        &bodies,
        &bonds,
        &load,
        load.rated_n,
        gravity,
        req.floor_y_m - 100.0,
        req.duration_s,
        DT_COARSE,
        false,
        false,
        req.fps,
    );

    // 6. Negative control: zero gravity (gravity removed only, external overload stays!)
    let zero_grav_run = run_simulation(
        &bodies,
        &bonds,
        &load,
        load.overload_n,
        DVec3::ZERO,
        req.floor_y_m,
        req.duration_s,
        DT_COARSE,
        true,
        false,
        req.fps,
    );

    // Evaluate convergence metrics
    let same_first_bond = over_240.first_broken_bond.is_some()
        && over_240.first_broken_bond == over_480.first_broken_bond;
    let release_delta_s = match (over_240.first_release_time_s, over_480.first_release_time_s) {
        (Some(a), Some(b)) => (a - b).abs(),
        _ => f64::INFINITY,
    };
    let impact_delta_s = match (over_240.first_impact_time_s, over_480.first_impact_time_s) {
        (Some(a), Some(b)) => Some((a - b).abs()),
        _ => None,
    };
    let mut impact_pos_diff_m = None;
    let mut impact_rot_diff_deg = None;
    if let (Some(p240), Some(p480)) = (&over_240.impact_poses, &over_480.impact_poses) {
        let mut ip = 0.0f64;
        let mut ir = 0.0f64;
        for i in 0..bodies.len() {
            ip = ip.max((p240[i].pos - p480[i].pos).length());
            ir = ir.max(quat_angle_deg(p240[i].quat, p480[i].quat));
        }
        impact_pos_diff_m = Some(ip);
        impact_rot_diff_deg = Some(ir);
    }
    let mut final_pos_diff_m = 0.0f64;
    let mut final_rot_diff_deg = 0.0f64;
    for i in 0..bodies.len() {
        final_pos_diff_m = final_pos_diff_m
            .max((over_240.final_poses[i].pos - over_480.final_poses[i].pos).length());
        final_rot_diff_deg = final_rot_diff_deg
            .max(quat_angle_deg(over_240.final_poses[i].quat, over_480.final_poses[i].quat));
    }
    let converged = same_first_bond
        && release_delta_s <= DT_COARSE + 1e-9
        && impact_delta_s.is_some_and(|d| d <= 0.02)
        && impact_pos_diff_m.is_some_and(|d| d <= 0.02)
        && impact_rot_diff_deg.is_some_and(|d| d <= 5.0);

    // Evaluate required checks
    let no_load_intact = noload_240.first_broken_bond.is_none()
        && noload_240.max_disp_m <= MAX_PREBREAK_DRIFT_LIMIT_M;
    let rated_hold = rated_240.first_broken_bond.is_none()
        && rated_240.max_disp_m <= MAX_PREBREAK_DRIFT_LIMIT_M;

    let support_removed_delta_m = (support_removed_run.max_disp_m - rated_240.max_disp_m).abs();
    let support_removed = support_removed_delta_m > 0.02
        || support_removed_run.first_broken_bond != rated_240.first_broken_bond;

    let mut zg_pos_delta_m = 0.0f64;
    for i in 0..bodies.len() {
        zg_pos_delta_m = zg_pos_delta_m
            .max((zero_grav_run.final_poses[i].pos - over_240.final_poses[i].pos).length());
    }
    let zg_impact_changed = match (over_240.first_impact_time_s, zero_grav_run.first_impact_time_s) {
        (Some(a), Some(b)) => (a - b).abs() > 0.015,
        (Some(_), None) | (None, Some(_)) => true,
        (None, None) => false,
    };
    let zero_gravity = zero_grav_run.first_broken_bond != over_240.first_broken_bond
        || zg_impact_changed
        || zg_pos_delta_m > 0.02;

    let velocity_inherited = over_240.velocity_inheritance_checked
        && over_240.velocity_inheritance_err_mps <= 1e-6;

    let has_impact = over_240.events.iter().any(|e| e.kind == "impact");
    let nonpenetration_ok = over_240.max_penetration_m <= MAX_PENETRATION_VERIFY_M;
    let secondary_contact = has_impact && nonpenetration_ok && over_240.max_disp_m > 0.01;

    let max_prebreak_drift_m = over_240.max_prebreak_drift_m.max(rated_240.max_disp_m);

    // Validate chronological ordering & finite output
    let events_ordered = over_240
        .events
        .windows(2)
        .all(|w| w[1].time_s >= w[0].time_s - 1e-12);
    let frames_valid = over_240.frames.len() >= 2
        && over_240
            .frames
            .windows(2)
            .all(|w| (w[1].time_s as f32) > (w[0].time_s as f32))
        && over_240.frames.iter().all(|fr| {
            fr.time_s.is_finite()
                && fr
                    .poses
                    .iter()
                    .all(|p| p.pos.is_finite() && p.quat.is_finite())
        });

    let status = if over_240.unsupported_contact.is_some()
        || over_480.unsupported_contact.is_some()
        || (over_240.first_broken_bond.is_some() && !has_impact)
    {
        "unknown"
    } else if rated_hold
        && no_load_intact
        && support_removed
        && zero_gravity
        && converged
        && velocity_inherited
        && secondary_contact
        && max_prebreak_drift_m <= MAX_PREBREAK_DRIFT_LIMIT_M
        && release_delta_s <= DT_COARSE + 1e-9
        && events_ordered
        && frames_valid
    {
        "verified"
    } else {
        "failed"
    };

    let body_ids: Vec<&str> = bodies.iter().map(|b| b.id.as_str()).collect();
    let frames_json: Vec<Value> = over_240
        .frames
        .iter()
        .map(|fr| {
            let poses: Vec<Value> = fr
                .poses
                .iter()
                .map(|p| {
                    let q = p.quat.normalize();
                    json!({
                        "pos_m": [p.pos.x, p.pos.y, p.pos.z],
                        "quat_xyzw": [q.x, q.y, q.z, q.w],
                    })
                })
                .collect();
            json!({
                "time_s": fr.time_s,
                "poses": poses,
            })
        })
        .collect();

    let events_json: Vec<Value> = over_240
        .events
        .iter()
        .map(|e| match e.kind {
            "release" => json!({
                "kind": "release",
                "time_s": e.time_s,
                "bond_id": e.bond_id,
                "body_id": e.body_id,
            }),
            _ => json!({
                "kind": "impact",
                "time_s": e.time_s,
                "body_id": e.body_id,
                "other_id": e.other_id,
            }),
        })
        .collect();

    let bond_diag_json = |peaks: &[BondPeakDiag]| -> Vec<Value> {
        peaks
            .iter()
            .map(|bp| {
                json!({
                    "id": bp.id,
                    "peak_force_n": bp.peak_force_n,
                    "peak_torque_nm": bp.peak_torque_nm,
                    "broken": bp.broken,
                    "release_time_s": bp.release_time_s,
                })
            })
            .collect()
    };

    let release_delta_out = if release_delta_s.is_finite() {
        release_delta_s
    } else {
        req.duration_s
    };

    Ok(json!({
        "schema": BREAKABLE_PROP_RESULT_SCHEMA,
        "status": status,
        "body_ids": body_ids,
        "frames": frames_json,
        "events": events_json,
        "checks": {
            "rated_hold": rated_hold,
            "support_removed": support_removed,
            "zero_gravity": zero_gravity,
            "converged": converged,
            "velocity_inherited": velocity_inherited,
            "secondary_contact": secondary_contact,
            "max_prebreak_drift_m": max_prebreak_drift_m,
            "release_delta_s": release_delta_out,
        },
        "diagnostics": {
            "no_load_intact": no_load_intact,
            "first_broken_bond_240": over_240.first_broken_bond,
            "first_broken_bond_480": over_480.first_broken_bond,
            "first_release_time_240_s": over_240.first_release_time_s,
            "first_release_time_480_s": over_480.first_release_time_s,
            "first_impact_time_240_s": over_240.first_impact_time_s,
            "first_impact_time_480_s": over_480.first_impact_time_s,
            "convergence": {
                "dt_coarse_s": DT_COARSE,
                "dt_fine_s": DT_FINE,
                "release_delta_s": release_delta_out,
                "impact_delta_s": impact_delta_s,
                "impact_pos_diff_m": impact_pos_diff_m,
                "impact_rot_diff_deg": impact_rot_diff_deg,
                "final_pos_diff_m": final_pos_diff_m,
                "final_rot_diff_deg": final_rot_diff_deg,
            },
            "controls": {
                "rated_hold_max_disp_m": rated_240.max_disp_m,
                "no_load_max_disp_m": noload_240.max_disp_m,
                "support_removed_delta_m": support_removed_delta_m,
                "zero_gravity_pos_delta_m": zg_pos_delta_m,
                "zero_gravity_first_impact_s": zero_grav_run.first_impact_time_s,
                "zero_gravity_first_broken_bond": zero_grav_run.first_broken_bond,
            },
            "residuals": {
                "max_penetration_m": over_240.max_penetration_m,
                "velocity_inheritance_err_mps": over_240.velocity_inheritance_err_mps,
                "overload_max_disp_m": over_240.max_disp_m,
                "final_max_speed_mps": over_240.final_max_speed_mps,
            },
            "overload_bonds": bond_diag_json(&over_240.bond_peaks),
            "rated_bonds": bond_diag_json(&rated_240.bond_peaks),
            "limits": {
                "max_prebreak_drift_m": MAX_PREBREAK_DRIFT_LIMIT_M,
                "max_release_delta_s": DT_COARSE,
                "max_penetration_m": MAX_PENETRATION_VERIFY_M,
                "collision_scope": "rigid_obb_compound_vs_floor_and_rigid_obb_compound_only_no_deformable_or_concave_trimesh",
                "unsupported_contact": over_240.unsupported_contact.or(over_480.unsupported_contact),
            },
        },
    }))
}
