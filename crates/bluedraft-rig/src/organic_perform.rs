//! Pure-Rust topology-driven organic character choreography compiler (`op: "organic_perform"`,
//! schema `bluedraft.organic-perform.v1`).
//!
//! Operates directly on world-SI, glTF Y-up, +Z-front joints emitted by `op: "organic_rig"` or
//! authored-pivot skeletons. Guarantees:
//! - Exact `sum(beats[i].frames) + 1` poses at `fps` (default 48 Hz) including frame 0 rest and endpoint.
//! - Unit local quaternions `[x, y, z, w]` indexed identically to `joints`, zero quaternion flips.
//! - Strict causal prefix determinism: frames `0..=sum(beats[0..m].frames)` are bit-identical
//!   regardless of any edits, additions, or removals in `beats[m..]`.
//! - Analytic 2-bone limb IK for zero-slip planted stance locks (static, raised, and moving
//!   surfaces) plus target-aware `tap` / `reach` and exact world-space head gaze.
//! - Honest reachability & support-step refusal (zero root-only cheating), variant timing diversity
//!   on unchanged beat clocks, explicit contact/stance window & sole telemetry, surface pin tracks,
//!   and strictly bounded `<= 14 deg` motion on ambiguous/low-confidence branches.

use crate::crypto::sha256_canonical;
use crate::types::{round_dp, round_vec3, ORGANIC_PERFORM_SCHEMA};
use glam::{DQuat, DVec3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

#[derive(Debug, Clone, Deserialize)]
struct OrganicJointInput {
    id: String,
    parent: Option<String>,
    position: [f64; 3],
    #[serde(default)]
    role: String,
    #[serde(default)]
    role_confidence: Option<f64>,
    #[serde(default)]
    topology_role: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct OrganicBeatInput {
    kind: String,
    frames: usize,
    #[serde(default)]
    distance_m: Option<f64>,
    #[serde(default)]
    angle_deg: Option<f64>,
    #[serde(default)]
    yaw_deg: Option<f64>,
    #[serde(default)]
    pitch_deg: Option<f64>,
    #[serde(default)]
    height_m: Option<f64>,
    #[serde(default)]
    side: Option<f64>,
    #[serde(default)]
    intensity: Option<f64>,
    #[serde(default)]
    target_world: Option<[f64; 3]>,
    #[serde(default)]
    gaze_world: Option<[f64; 3]>,
    #[serde(default)]
    support_height_m: Option<f64>,
    #[serde(default)]
    support_velocity_mps: Option<[f64; 3]>,
    #[serde(default)]
    anticipation: Option<f64>,
    #[serde(default)]
    recovery: Option<f64>,
    #[serde(default)]
    airborne_fraction: Option<f64>,
    #[serde(default)]
    attitude: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct PacingStyleInput {
    #[serde(default)]
    anticipation_scale: Option<f64>,
    #[serde(default)]
    recovery_scale: Option<f64>,
    #[serde(default)]
    tempo_scale: Option<f64>,
    #[serde(default)]
    spring_scale: Option<f64>,
    #[serde(default)]
    bounce_scale: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
struct PacingStyle {
    anticipation_scale: f64,
    recovery_scale: f64,
    tempo_scale: f64,
    spring_scale: f64,
    bounce_scale: f64,
}

impl Default for PacingStyle {
    fn default() -> Self {
        Self {
            anticipation_scale: 1.0,
            recovery_scale: 1.0,
            tempo_scale: 1.0,
            spring_scale: 1.0,
            bounce_scale: 1.0,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct SurfacePinInput {
    id: String,
    joint_id: String,
    #[serde(default)]
    local_offset: Option<[f64; 3]>,
    #[serde(default)]
    attach_beat: Option<usize>,
    #[serde(default)]
    release_beat: Option<usize>,
    #[serde(default)]
    world_rest: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Copy)]
struct VariantProfile {
    name: &'static str,
    speed: f64,
    amp: f64,
    cadence: f64,
    bounce: f64,
    spring_k: f64,
    spring_c: f64,
    perk: f64,
    anticipation_mul: f64,
    recovery_mul: f64,
    airborne_mul: f64,
}

fn variant_profile(name: &str) -> Option<VariantProfile> {
    match name {
        "measured" => Some(VariantProfile {
            name: "measured",
            speed: 0.85,
            amp: 0.84,
            cadence: 0.88,
            bounce: 0.74,
            spring_k: 28.0,
            spring_c: 9.8,
            perk: 0.0,
            anticipation_mul: 1.28,
            recovery_mul: 1.15,
            airborne_mul: 0.90,
        }),
        "alert" => Some(VariantProfile {
            name: "alert",
            speed: 1.14,
            amp: 1.04,
            cadence: 1.18,
            bounce: 0.92,
            spring_k: 52.0,
            spring_c: 12.6,
            perk: 0.14,
            anticipation_mul: 0.68,
            recovery_mul: 1.18,
            airborne_mul: 0.96,
        }),
        "playful" => Some(VariantProfile {
            name: "playful",
            speed: 1.06,
            amp: 1.22,
            cadence: 1.12,
            bounce: 1.32,
            spring_k: 36.0,
            spring_c: 7.4,
            perk: 0.08,
            anticipation_mul: 0.92,
            recovery_mul: 0.82,
            airborne_mul: 1.14,
        }),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
struct AttitudeMod {
    anticipation_mul: f64,
    recovery_mul: f64,
    posture_pitch: f64,
    head_tilt_roll: f64,
    ear_bias: f64,
    spring_mul: f64,
}

fn attitude_mod(attitude: Option<&str>) -> Result<AttitudeMod, String> {
    match attitude {
        None => Ok(AttitudeMod {
            anticipation_mul: 1.0,
            recovery_mul: 1.0,
            posture_pitch: 0.0,
            head_tilt_roll: 0.0,
            ear_bias: 0.0,
            spring_mul: 1.0,
        }),
        Some("curious") => Ok(AttitudeMod {
            anticipation_mul: 0.92,
            recovery_mul: 1.08,
            posture_pitch: 0.06,
            head_tilt_roll: 0.16,
            ear_bias: 0.20,
            spring_mul: 1.15,
        }),
        Some("cautious") => Ok(AttitudeMod {
            anticipation_mul: 1.26,
            recovery_mul: 1.18,
            posture_pitch: -0.05,
            head_tilt_roll: -0.05,
            ear_bias: -0.14,
            spring_mul: 0.85,
        }),
        Some("overconfident") => Ok(AttitudeMod {
            anticipation_mul: 0.78,
            recovery_mul: 0.85,
            posture_pitch: -0.10,
            head_tilt_roll: 0.06,
            ear_bias: 0.16,
            spring_mul: 1.22,
        }),
        Some("embarrassed") => Ok(AttitudeMod {
            anticipation_mul: 1.14,
            recovery_mul: 1.28,
            posture_pitch: 0.12,
            head_tilt_roll: -0.18,
            ear_bias: -0.26,
            spring_mul: 0.82,
        }),
        Some(other) => Err(format!("invalid_attitude: {other}")),
    }
}

fn is_valid_beat_kind(kind: &str) -> bool {
    matches!(
        kind,
        "approach"
            | "look"
            | "hesitate"
            | "recoil"
            | "retreat"
            | "settle"
            | "jump"
            | "glide"
            | "wave"
            | "crouch"
            | "turn"
            | "tap"
            | "reach"
    )
}

fn abstained(reason: &str, diagnostics: Value) -> Value {
    json!({
        "schema": ORGANIC_PERFORM_SCHEMA,
        "status": "abstained",
        "reason": reason,
        "poses": [],
        "diagnostics": diagnostics,
    })
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let span = edge1 - edge0;
    if span.abs() < 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn safe_rotation_arc(from_dir: DVec3, to_dir: DVec3, fallback_axis: DVec3) -> DQuat {
    let a = from_dir.normalize_or_zero();
    let b = to_dir.normalize_or_zero();
    if a.length_squared() < 1e-12 || b.length_squared() < 1e-12 {
        return DQuat::IDENTITY;
    }
    let d = a.dot(b).clamp(-1.0, 1.0);
    if d > 1.0 - 1e-12 {
        return DQuat::IDENTITY;
    }
    if d < -0.999_999 {
        let mut ax = fallback_axis - a * fallback_axis.dot(a);
        if ax.length_squared() < 1e-8 {
            ax = a.any_orthonormal_vector();
        }
        return DQuat::from_axis_angle(ax.normalize(), PI);
    }
    let c = a.cross(b);
    let s = ((1.0 + d) * 2.0).sqrt();
    let inv_s = 1.0 / s;
    DQuat::from_xyzw(c.x * inv_s, c.y * inv_s, c.z * inv_s, s * 0.5).normalize()
}

fn clamp_quat_angle(q: DQuat, max_rad: f64) -> DQuat {
    let qn = if q.w < 0.0 { -q.normalize() } else { q.normalize() };
    let (axis, angle) = qn.to_axis_angle();
    if angle > max_rad && axis.length_squared() > 1e-12 {
        DQuat::from_axis_angle(axis.normalize(), max_rad)
    } else {
        qn
    }
}

/// Exact analytical 2-bone IK in the hip/shoulder parent's local coordinate frame.
/// Given rest upper vector `u_rest = rest_pos[j1] - rest_pos[j0]`, rest lower vector
/// `v_rest = rest_pos[j_end] - rest_pos[j1]`, desired effector delta `d_local` from `j0` in
/// `p0`'s local frame, and preferred pole direction `pole_pref` in `p0`'s local frame:
/// returns `(local_q_j0, local_q_j1, reached_delta)`.
fn solve_two_bone_ik_local(
    u_rest: DVec3,
    v_rest: DVec3,
    d_local: DVec3,
    pole_pref: DVec3,
    max_q0_rad: f64,
    max_q1_rad: f64,
) -> (DQuat, DQuat, f64) {
    let l1 = u_rest.length();
    let l2 = v_rest.length();
    if l1 < 1e-6 || l2 < 1e-6 {
        let base_dir = (u_rest + v_rest).normalize_or(DVec3::NEG_Y);
        let t_dir = d_local.normalize_or(base_dir);
        let q0 = clamp_quat_angle(safe_rotation_arc(base_dir, t_dir, pole_pref), max_q0_rad);
        return (q0, DQuat::IDENTITY, (d_local.length() - (l1 + l2)).abs());
    }
    let dist = d_local.length();
    let min_d = ((l1 - l2).abs() + 0.04 * (l1 + l2)).min(0.95 * (l1 + l2));
    let max_d = 0.996 * (l1 + l2);
    let d_clamped = dist.clamp(min_d, max_d);
    let d_dir = if dist > 1e-8 {
        d_local / dist
    } else {
        (u_rest + v_rest).normalize_or(DVec3::NEG_Y)
    };

    let mut pole = pole_pref - d_dir * pole_pref.dot(d_dir);
    if pole.length_squared() < 1e-8 {
        let rest_tot = (u_rest + v_rest).normalize_or(DVec3::NEG_Y);
        let rest_bend = u_rest - rest_tot * u_rest.dot(rest_tot);
        pole = rest_bend - d_dir * rest_bend.dot(d_dir);
    }
    if pole.length_squared() < 1e-8 {
        pole = d_dir.any_orthonormal_vector();
    }
    let pole = pole.normalize();

    let cos_alpha = ((l1 * l1 + d_clamped * d_clamped - l2 * l2) / (2.0 * l1 * d_clamped)).clamp(-1.0, 1.0);
    let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();
    let u_des = (d_dir * cos_alpha + pole * sin_alpha) * l1;
    let v_des = d_dir * d_clamped - u_des;

    let bend_axis = d_dir.cross(pole).normalize_or(DVec3::X);
    let q0_raw = safe_rotation_arc(u_rest / l1, u_des / l1, bend_axis);
    let q0 = clamp_quat_angle(q0_raw, max_q0_rad);

    let v_tgt_in_j0 = q0.conjugate() * v_des;
    let q1_raw = safe_rotation_arc(v_rest / l2, v_tgt_in_j0.normalize_or(v_rest / l2), bend_axis);
    let q1 = clamp_quat_angle(q1_raw, max_q1_rad);

    let achieved = q0 * u_rest + (q0 * q1) * v_rest;
    let err = (achieved - d_local).length();
    (q0, q1, err)
}

#[derive(Debug, Clone, Copy)]
struct Spring1D {
    val: f64,
    vel: f64,
}

impl Spring1D {
    fn new() -> Self {
        Self { val: 0.0, vel: 0.0 }
    }

    fn step(&mut self, target: f64, impulse_accel: f64, k: f64, c: f64, dt: f64, clamp_lim: f64) -> f64 {
        let acc = k * (target - self.val) - c * self.vel + impulse_accel;
        self.vel += acc * dt;
        self.val += self.vel * dt;
        if self.val > clamp_lim {
            self.val = clamp_lim;
            if self.vel > 0.0 {
                self.vel = 0.0;
            }
        } else if self.val < -clamp_lim {
            self.val = -clamp_lim;
            if self.vel < 0.0 {
                self.vel = 0.0;
            }
        }
        self.val
    }
}

#[derive(Debug, Clone)]
enum JointMotionKind {
    Root,
    Spine {
        rank: usize,
        total_spine: usize,
    },
    Head {
        is_tip: bool,
    },
    SupportLeg {
        segment_rank: usize,
        is_tip: bool,
        is_anterior: bool,
        side_sign: f64,
        phase_offset: f64,
        wave_candidate: bool,
    },
    ReachArm {
        segment_rank: usize,
        is_tip: bool,
        side_sign: f64,
        wave_candidate: bool,
    },
    WingFin {
        segment_rank: usize,
        is_tip: bool,
        side_sign: f64,
        flap_axis: DVec3,
        wave_candidate: bool,
    },
    Tail {
        segment_rank: usize,
        is_tip: bool,
    },
    SecondarySpring {
        segment_rank: usize,
        is_tip: bool,
        side_sign: f64,
        flap_axis: DVec3,
    },
    ConservativeBranch {
        segment_rank: usize,
        is_tip: bool,
        side_sign: f64,
        flap_axis: DVec3,
    },
}

#[derive(Debug, Clone)]
struct LimbChain {
    chain_id: String,
    entry: usize,
    members: Vec<usize>,
    sole_j: usize,
    is_anterior: bool,
    side_sign: f64,
    phase_group: usize, // 0 or 1 alternating stance groups
    leg_len: f64,
    rest_sole_offset_y: f64,
    pole_pref_local: DVec3,
}

#[derive(Debug, Clone)]
struct StanceLegState {
    planted: bool,
    planted_world: DVec3,
    planted_yaw: f64,
    swing_elapsed: f64,
    swing_dur: f64,
    swing_start: DVec3,
    swing_target: DVec3,
    // Active window telemetry
    win_start_frame: Option<usize>,
    win_start_world: DVec3,
    win_start_support_delta: DVec3,
    win_support_height: f64,
    win_support_vel: DVec3,
    win_prev_sole_rel: Option<DVec3>,
    win_max_slip_mps: f64,
    win_max_drift_m: f64,
    win_max_height_err_m: f64,
}

#[derive(Debug, Clone)]
struct CompletedStanceWindow {
    chain_id: String,
    sole_joint_index: usize,
    joint_indices: Vec<usize>,
    start_frame: usize,
    end_frame: usize,
    support_height_m: f64,
    support_velocity_mps: DVec3,
    planted_sole_world_start: DVec3,
    max_slip_mps: f64,
    max_drift_m: f64,
    max_height_err_m: f64,
}

fn quat_to_rounded_array(q: DQuat) -> [f64; 4] {
    let qn = q.normalize();
    let arr = [
        round_dp(qn.x, 6),
        round_dp(qn.y, 6),
        round_dp(qn.z, 6),
        round_dp(qn.w, 6),
    ];
    let n = (arr[0] * arr[0] + arr[1] * arr[1] + arr[2] * arr[2] + arr[3] * arr[3]).sqrt();
    if n > 1e-12 && (n - 1.0).abs() > 1e-7 {
        [arr[0] / n, arr[1] / n, arr[2] / n, arr[3] / n]
    } else {
        arr
    }
}

fn compute_world_fk(
    topo_order: &[usize],
    parent_idx: &[Option<usize>],
    rest_pos: &[DVec3],
    root_delta: DVec3,
    locals: &[DQuat],
    w_pos: &mut [DVec3],
    w_rot: &mut [DQuat],
) {
    w_pos[0] = rest_pos[0] + root_delta;
    w_rot[0] = locals[0].normalize();
    for &j in topo_order.iter().skip(1) {
        let p = parent_idx[j].unwrap_or(0);
        w_pos[j] = w_pos[p] + w_rot[p] * (rest_pos[j] - rest_pos[p]);
        w_rot[j] = (w_rot[p] * locals[j]).normalize();
    }
}

fn compute_parabola_y(y0: f64, y1: f64, y_peak: f64, s: f64) -> f64 {
    let h0 = (y_peak - y0).max(0.005);
    let h1 = (y_peak - y1).max(0.005);
    let v0 = 2.0 * (h0 + (h0 * h1).sqrt());
    let half_g = v0 - (y1 - y0);
    y0 + v0 * s - half_g * s * s
}

/// Primary entry point for `op: "organic_perform"`.
pub fn run_organic_perform(request: &Value) -> Result<Value, String> {
    // --- Stage 0: Strict Fail-Closed Input Validation ---
    let joints_val = match request.get("joints") {
        Some(v) => v,
        None => return Ok(abstained("invalid_joints", json!({ "error": "missing_joints" }))),
    };
    let joints: Vec<OrganicJointInput> = match serde_json::from_value(joints_val.clone()) {
        Ok(j) => j,
        Err(e) => {
            return Ok(abstained(
                "invalid_joints",
                json!({ "error": format!("malformed_joints: {e}") }),
            ))
        }
    };
    if joints.is_empty() {
        return Ok(abstained("invalid_joints", json!({ "error": "empty_joints" })));
    }
    let nj = joints.len();
    let mut id_to_idx: HashMap<String, usize> = HashMap::with_capacity(nj);
    let mut rest_pos: Vec<DVec3> = Vec::with_capacity(nj);
    for (i, j) in joints.iter().enumerate() {
        if j.id.trim().is_empty() || id_to_idx.contains_key(&j.id) {
            return Ok(abstained(
                "invalid_joints",
                json!({ "error": "duplicate_or_empty_joint_id", "joint_index": i }),
            ));
        }
        let p = DVec3::from_array(j.position);
        if !p.is_finite() {
            return Ok(abstained(
                "invalid_joints",
                json!({ "error": "non_finite_joint_position", "joint_id": j.id }),
            ));
        }
        id_to_idx.insert(j.id.clone(), i);
        rest_pos.push(p);
    }
    if joints[0].parent.is_some() {
        return Ok(abstained(
            "invalid_joints",
            json!({ "error": "root_must_be_index_0_with_null_parent" }),
        ));
    }
    let mut parent_idx: Vec<Option<usize>> = vec![None; nj];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); nj];
    for i in 1..nj {
        let Some(ref pid) = joints[i].parent else {
            return Ok(abstained(
                "invalid_joints",
                json!({ "error": "multiple_roots", "joint_id": joints[i].id }),
            ));
        };
        let Some(&p) = id_to_idx.get(pid) else {
            return Ok(abstained(
                "invalid_joints",
                json!({ "error": "missing_parent_joint", "joint_id": joints[i].id, "parent": pid }),
            ));
        };
        if p == i {
            return Ok(abstained(
                "invalid_joints",
                json!({ "error": "self_parent_cycle", "joint_id": joints[i].id }),
            ));
        }
        parent_idx[i] = Some(p);
        children[p].push(i);
    }
    // Check cycle-free reachability and build parent-first topological order from root 0
    let mut topo_order: Vec<usize> = Vec::with_capacity(nj);
    let mut queue = std::collections::VecDeque::new();
    let mut visited = vec![false; nj];
    queue.push_back(0usize);
    visited[0] = true;
    while let Some(u) = queue.pop_front() {
        topo_order.push(u);
        for &ch in &children[u] {
            if !visited[ch] {
                visited[ch] = true;
                queue.push_back(ch);
            }
        }
    }
    if topo_order.len() != nj {
        return Ok(abstained(
            "invalid_joints",
            json!({ "error": "disconnected_or_cyclic_skeleton", "reachable": topo_order.len(), "total": nj }),
        ));
    }

    let bounds_arr: [[f64; 3]; 2] = match request
        .get("bounds")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
    {
        Some(b) => b,
        None => {
            return Ok(abstained("invalid_bounds", json!({ "error": "missing_or_malformed_bounds" })));
        }
    };
    let bmin = DVec3::from_array(bounds_arr[0]);
    let bmax = DVec3::from_array(bounds_arr[1]);
    if !bmin.is_finite()
        || !bmax.is_finite()
        || bmax.x < bmin.x
        || bmax.y < bmin.y
        || bmax.z < bmin.z
    {
        return Ok(abstained("invalid_bounds", json!({ "error": "invalid_bounds_extents" })));
    }
    let span = bmax - bmin;
    let char_diag = span.length();
    if !char_diag.is_finite() || char_diag < 1e-4 {
        return Ok(abstained("invalid_bounds", json!({ "error": "degenerate_bounds_diagonal" })));
    }
    let char_height = span.y.max(0.25 * char_diag);
    let ground_y = bmin.y;

    let fps = request.get("fps").and_then(|v| v.as_f64()).unwrap_or(48.0);
    if !fps.is_finite() || fps <= 0.0 || fps > 240.0 {
        return Ok(abstained("invalid_fps", json!({ "fps": fps })));
    }
    let dt = 1.0 / fps;

    let variant_str = request
        .get("variant")
        .and_then(|v| v.as_str())
        .unwrap_or("measured");
    let Some(vprof) = variant_profile(variant_str) else {
        return Ok(abstained("invalid_variant", json!({ "variant": variant_str })));
    };

    let strict_reach = request
        .get("strict_reach")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let initial_support_y = match request.get("support_height_m") {
        Some(v) if !v.is_null() => match v.as_f64() {
            Some(y) if y.is_finite() => y,
            _ => return Ok(abstained("invalid_support", json!({ "error": "non_finite_support_height_m" }))),
        },
        _ => ground_y,
    };
    let initial_support_vel = match request.get("support_velocity_mps") {
        Some(v) if !v.is_null() => match serde_json::from_value::<[f64; 3]>(v.clone()) {
            Ok(arr) => {
                let sv = DVec3::from_array(arr);
                if !sv.is_finite() {
                    return Ok(abstained("invalid_support", json!({ "error": "non_finite_support_velocity_mps" })));
                }
                sv
            }
            Err(_) => {
                return Ok(abstained("invalid_support", json!({ "error": "malformed_support_velocity_mps" })));
            }
        },
        _ => DVec3::ZERO,
    };

    let pacing = match request.get("pacing_style") {
        Some(v) if !v.is_null() => {
            let p_in: PacingStyleInput = match serde_json::from_value(v.clone()) {
                Ok(p) => p,
                Err(e) => {
                    return Ok(abstained(
                        "invalid_pacing_style",
                        json!({ "error": format!("malformed_pacing_style: {e}") }),
                    ))
                }
            };
            for (name, val) in [
                ("anticipation_scale", p_in.anticipation_scale),
                ("recovery_scale", p_in.recovery_scale),
                ("tempo_scale", p_in.tempo_scale),
                ("spring_scale", p_in.spring_scale),
                ("bounce_scale", p_in.bounce_scale),
            ] {
                if let Some(x) = val {
                    if !x.is_finite() || x <= 0.0 {
                        return Ok(abstained("invalid_pacing_style", json!({ "field": name })));
                    }
                }
            }
            PacingStyle {
                anticipation_scale: p_in.anticipation_scale.unwrap_or(1.0).clamp(0.65, 1.45),
                recovery_scale: p_in.recovery_scale.unwrap_or(1.0).clamp(0.65, 1.45),
                tempo_scale: p_in.tempo_scale.unwrap_or(1.0).clamp(0.75, 1.35),
                spring_scale: p_in.spring_scale.unwrap_or(1.0).clamp(0.60, 1.40),
                bounce_scale: p_in.bounce_scale.unwrap_or(1.0).clamp(0.65, 1.40),
            }
        }
        _ => PacingStyle::default(),
    };

    let surface_pins: Vec<SurfacePinInput> = match request.get("surface_pins") {
        Some(v) if !v.is_null() => match serde_json::from_value(v.clone()) {
            Ok(pins) => pins,
            Err(e) => {
                return Ok(abstained(
                    "invalid_surface_pins",
                    json!({ "error": format!("malformed_surface_pins: {e}") }),
                ))
            }
        },
        _ => Vec::new(),
    };
    let mut resolved_pins: Vec<(String, usize, String, DVec3, usize, Option<usize>, Option<DVec3>)> =
        Vec::with_capacity(surface_pins.len());
    for pin in &surface_pins {
        let Some(&ji) = id_to_idx.get(&pin.joint_id) else {
            return Ok(abstained(
                "invalid_surface_pins",
                json!({ "error": "unknown_pin_joint_id", "pin_id": pin.id, "joint_id": pin.joint_id }),
            ));
        };
        let off = DVec3::from_array(pin.local_offset.unwrap_or([0.0, 0.0, 0.0]));
        if !off.is_finite() {
            return Ok(abstained("invalid_surface_pins", json!({ "pin_id": pin.id })));
        }
        let wr = pin.world_rest.map(DVec3::from_array);
        if wr.is_some_and(|w| !w.is_finite()) {
            return Ok(abstained("invalid_surface_pins", json!({ "pin_id": pin.id })));
        }
        resolved_pins.push((
            pin.id.clone(),
            ji,
            pin.joint_id.clone(),
            off,
            pin.attach_beat.unwrap_or(0),
            pin.release_beat,
            wr,
        ));
    }

    let beats_val = match request.get("beats") {
        Some(v) => v,
        None => return Ok(abstained("invalid_beats", json!({ "error": "missing_beats" }))),
    };
    let beats: Vec<OrganicBeatInput> = match serde_json::from_value(beats_val.clone()) {
        Ok(b) => b,
        Err(e) => {
            return Ok(abstained(
                "invalid_beats",
                json!({ "error": format!("malformed_beats: {e}") }),
            ))
        }
    };
    if beats.is_empty() {
        return Ok(abstained("invalid_beats", json!({ "error": "empty_beats" })));
    }
    let mut total_frames = 0usize;
    for (bi, b) in beats.iter().enumerate() {
        if !is_valid_beat_kind(&b.kind) {
            return Ok(abstained(
                "invalid_beat_kind",
                json!({ "beat_index": bi, "kind": b.kind }),
            ));
        }
        if b.frames == 0 || b.frames > 240 * 300 {
            return Ok(abstained(
                "invalid_beat_frames",
                json!({ "beat_index": bi, "frames": b.frames }),
            ));
        }
        if let Some(tw) = b.target_world {
            if !DVec3::from_array(tw).is_finite() {
                return Ok(abstained("invalid_beats", json!({ "beat_index": bi, "field": "target_world" })));
            }
        }
        if let Some(gw) = b.gaze_world {
            if !DVec3::from_array(gw).is_finite() {
                return Ok(abstained("invalid_beats", json!({ "beat_index": bi, "field": "gaze_world" })));
            }
        }
        if let Some(sh) = b.support_height_m {
            if !sh.is_finite() {
                return Ok(abstained("invalid_beats", json!({ "beat_index": bi, "field": "support_height_m" })));
            }
        }
        if let Some(sv) = b.support_velocity_mps {
            if !DVec3::from_array(sv).is_finite() {
                return Ok(abstained("invalid_beats", json!({ "beat_index": bi, "field": "support_velocity_mps" })));
            }
        }
        if let Some(a) = b.anticipation {
            if !a.is_finite() || !(0.05..=0.45).contains(&a) {
                return Ok(abstained("invalid_beats", json!({ "beat_index": bi, "field": "anticipation" })));
            }
        }
        if let Some(r) = b.recovery {
            if !r.is_finite() || !(0.05..=0.45).contains(&r) {
                return Ok(abstained("invalid_beats", json!({ "beat_index": bi, "field": "recovery" })));
            }
        }
        if let (Some(a), Some(r)) = (b.anticipation, b.recovery) {
            if a + r > 0.85 {
                return Ok(abstained(
                    "invalid_beats",
                    json!({ "beat_index": bi, "error": "anticipation_plus_recovery_exceeds_0.85" }),
                ));
            }
        }
        if let Some(af) = b.airborne_fraction {
            if !af.is_finite() || !(0.15..=0.85).contains(&af) {
                return Ok(abstained("invalid_beats", json!({ "beat_index": bi, "field": "airborne_fraction" })));
            }
        }
        if let Err(err) = attitude_mod(b.attitude.as_deref()) {
            return Ok(abstained("invalid_beats", json!({ "beat_index": bi, "error": err })));
        }
        total_frames = total_frames.saturating_add(b.frames);
    }

    // --- Stage 1: Topology-Driven Capability Discovery (Zero Species/Name Cases!) ---
    let root_rest = rest_pos[0];
    let is_core_role = |j: usize| -> bool {
        let r = joints[j].role.as_str();
        j == 0 || r == "root" || r == "spine" || r == "neck" || r == "head" || r == "head_tip"
    };

    let joint_conf: Vec<f64> = joints
        .iter()
        .map(|j| {
            if let Some(c) = j.role_confidence {
                c.clamp(0.0, 1.0)
            } else if j.role.starts_with("branch") || j.role.is_empty() {
                0.45
            } else {
                0.85
            }
        })
        .collect();

    let spine_indices: Vec<usize> = (1..nj)
        .filter(|&j| matches!(joints[j].role.as_str(), "spine" | "neck"))
        .collect();
    let total_spine = spine_indices.len();

    let head_joint_idx: Option<usize> = (1..nj)
        .find(|&j| joints[j].role == "head" && joint_conf[j] >= 0.60);
    let has_confident_head = head_joint_idx.is_some();

    let mut chain_entry_of = vec![0usize; nj];
    let mut chain_rank = vec![0usize; nj];
    let mut chain_members: HashMap<usize, Vec<usize>> = HashMap::new();
    for j in 1..nj {
        if is_core_role(j) && !(joints[j].role.starts_with("head") && joint_conf[j] < 0.60) {
            continue;
        }
        let mut cur = j;
        let mut rank = 0usize;
        while let Some(p) = parent_idx[cur] {
            if is_core_role(p) && !(joints[p].role.starts_with("head") && joint_conf[p] < 0.60) {
                break;
            }
            cur = p;
            rank += 1;
        }
        chain_entry_of[j] = cur;
        chain_rank[j] = rank;
        chain_members.entry(cur).or_default().push(j);
    }

    let mut entries: Vec<usize> = chain_members.keys().copied().collect();
    entries.sort_unstable();
    for members in chain_members.values_mut() {
        members.sort_by_key(|&m| (chain_rank[m], m));
    }

    #[derive(Clone)]
    struct ChainMeta {
        kind: &'static str, // "support_leg" | "reach_arm" | "wing_fin" | "tail" | "secondary" | "ambiguous"
        is_anterior: bool,
        side_sign: f64,
        flap_axis: DVec3,
        tip_idx: usize,
        chain_len: f64,
    }
    let mut chain_metas: HashMap<usize, ChainMeta> = HashMap::new();
    let mut raw_limb_entries: Vec<usize> = Vec::new();
    let mut wing_entries: Vec<usize> = Vec::new();
    let mut tail_entries: Vec<usize> = Vec::new();
    let mut secondary_entries: Vec<usize> = Vec::new();
    let mut ambiguous_entries: Vec<usize> = Vec::new();

    for &entry in &entries {
        let members = &chain_members[&entry];
        let tip = *members.last().unwrap_or(&entry);
        let entry_role = joints[entry].role.as_str();
        let topo = joints[entry].topology_role.as_deref().unwrap_or("");
        let conf = joint_conf[entry];
        let delta = rest_pos[tip] - rest_pos[entry];
        let mut chain_len = 0.0;
        for w in members.windows(2) {
            chain_len += (rest_pos[w[1]] - rest_pos[w[0]]).length();
        }
        if chain_len < 1e-6 {
            chain_len = delta.length().max(0.05 * char_diag);
        }
        let bone_dir = if delta.length_squared() > 1e-8 {
            delta.normalize()
        } else if let Some(p) = parent_idx[entry] {
            (rest_pos[entry] - rest_pos[p]).normalize_or(DVec3::X)
        } else {
            DVec3::X
        };
        let bone_horiz = DVec3::new(bone_dir.x, 0.0, bone_dir.z);
        let mut flap_axis = if bone_horiz.length_squared() > 0.04 {
            bone_horiz.normalize().cross(DVec3::Y).normalize_or(DVec3::Z)
        } else {
            DVec3::Z
        };
        if flap_axis.cross(bone_dir).y < 0.0 {
            flap_axis = -flap_axis;
        }
        let mid_pos = 0.5 * (rest_pos[entry] + rest_pos[tip]);
        let dx = mid_pos.x - root_rest.x;
        let side_sign = if dx.abs() > 0.01 * char_diag {
            dx.signum()
        } else if entry % 2 == 0 {
            1.0
        } else {
            -1.0
        };
        let is_anterior = if entry_role.starts_with("forelimb") {
            true
        } else if entry_role.starts_with("hindlimb") {
            false
        } else {
            (mid_pos.z - root_rest.z) >= 0.0
        };

        let kind = if entry_role.starts_with("wing")
            || entry_role.starts_with("fin")
            || (topo == "bilateral_wing_fin"
                && !entry_role.starts_with("forelimb")
                && !entry_role.starts_with("hindlimb"))
        {
            "wing_fin"
        } else if entry_role.starts_with("tail") && conf >= 0.60 {
            "tail"
        } else if entry_role.starts_with("ear") || entry_role.starts_with("attachment") {
            "secondary"
        } else if entry_role.starts_with("branch") || conf < 0.60 {
            "ambiguous"
        } else if entry_role.starts_with("forelimb")
            || entry_role.starts_with("hindlimb")
            || entry_role.starts_with("limb")
        {
            let bone_delta = rest_pos[tip] - rest_pos[entry];
            let horiz_lat = bone_horiz.length();
            let vert_drop = (-bone_dir.y).max(0.0);
            if bone_delta.y > 0.25 * chain_len && rest_pos[tip].y > ground_y + 0.45 * char_height {
                "secondary"
            } else if entry_role.starts_with("limb")
                && horiz_lat > 1.4 * vert_drop
                && rest_pos[tip].y > ground_y + 0.35 * char_height
            {
                "wing_fin"
            } else {
                "support_leg"
            }
        } else {
            "ambiguous"
        };

        match kind {
            "support_leg" => raw_limb_entries.push(entry),
            "wing_fin" => wing_entries.push(entry),
            "tail" => tail_entries.push(entry),
            "secondary" => secondary_entries.push(entry),
            _ => ambiguous_entries.push(entry),
        }
        chain_metas.insert(
            entry,
            ChainMeta {
                kind,
                is_anterior,
                side_sign,
                flap_axis,
                tip_idx: tip,
                chain_len,
            },
        );
    }

    // Distinguish true ground-supporting stance legs from elevated upper reaching arms purely from
    // rest-pose sole heights! (e.g. Switch upright biped: 2 floor legs + 2 chest-height arms; Pip
    // quadruped: all 4 limbs reach the floor -> 4 ground support legs!)
    let mut support_entries: Vec<usize> = Vec::new();
    let mut reach_arm_entries: Vec<usize> = Vec::new();
    if !raw_limb_entries.is_empty() {
        let lowest_limb_tip_y = raw_limb_entries
            .iter()
            .map(|&e| rest_pos[chain_metas[&e].tip_idx].y)
            .fold(f64::INFINITY, f64::min);
        let has_grounded_limbs = lowest_limb_tip_y <= ground_y + 0.28 * char_height;
        let floor_band = support_band(ground_y, lowest_limb_tip_y, root_rest.y, char_height);
        for &e in &raw_limb_entries {
            let tip_y = rest_pos[chain_metas[&e].tip_idx].y;
            let entry_role = joints[e].role.as_str();
            if has_grounded_limbs
                && tip_y > floor_band
                && (entry_role.starts_with("forelimb") || chain_metas[&e].is_anterior)
            {
                if let Some(cm) = chain_metas.get_mut(&e) {
                    cm.kind = "reach_arm";
                }
                reach_arm_entries.push(e);
            } else {
                support_entries.push(e);
            }
        }
        // Fallback if all limbs were classified as arms
        if support_entries.is_empty() && !reach_arm_entries.is_empty() {
            for &e in &reach_arm_entries {
                if let Some(cm) = chain_metas.get_mut(&e) {
                    cm.kind = "support_leg";
                }
            }
            support_entries.append(&mut reach_arm_entries);
        }
    }

    // Build structured ground support limb chains for stance-locking + 2-bone IK
    let mut leg_phase: HashMap<usize, f64> = HashMap::new();
    let mut support_chains: Vec<LimbChain> = Vec::with_capacity(support_entries.len());
    let n_legs = support_entries.len();
    // Rank legs along +Z per lateral side so 2/4/6/8-legged creatures automatically get
    // biomechanically stable alternating gaits (bipedal, diagonal trot, hexapod tripod, etc.).
    let mut side_rank_map: HashMap<usize, usize> = HashMap::with_capacity(n_legs);
    for side_pos in [true, false] {
        let mut side_legs: Vec<usize> = support_entries
            .iter()
            .copied()
            .filter(|&e| (chain_metas[&e].side_sign >= 0.0) == side_pos)
            .collect();
        side_legs.sort_by(|&a, &b| {
            rest_pos[b]
                .z
                .partial_cmp(&rest_pos[a].z)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for (rank, e) in side_legs.into_iter().enumerate() {
            side_rank_map.insert(e, rank);
        }
    }
    for (idx, &entry) in support_entries.iter().enumerate() {
        let m = &chain_metas[&entry];
        let members = chain_members[&entry].clone();
        let sole_j = m.tip_idx;
        let group = if n_legs == 2 {
            if m.side_sign >= 0.0 { 0 } else { 1 }
        } else if n_legs == 4 {
            let diag = (m.is_anterior && m.side_sign >= 0.0) || (!m.is_anterior && m.side_sign < 0.0);
            if diag { 0 } else { 1 }
        } else if let Some(&s_rank) = side_rank_map.get(&entry) {
            (s_rank + if m.side_sign >= 0.0 { 0 } else { 1 }) % 2
        } else {
            idx % 2
        };
        let phase = if group == 0 { 0.0 } else { PI };
        leg_phase.insert(entry, phase);

        // Determine anatomical knee pole direction in entry's parent local frame
        let pole_pref = if members.len() >= 3 {
            let u_r = rest_pos[members[1]] - rest_pos[members[0]];
            let v_r = rest_pos[sole_j] - rest_pos[members[1]];
            let chord = (u_r + v_r).normalize_or(DVec3::NEG_Y);
            let bend = u_r - chord * u_r.dot(chord);
            if bend.length() > 0.04 * m.chain_len {
                bend.normalize()
            } else if m.is_anterior && n_legs >= 4 {
                DVec3::new(0.12 * m.side_sign, 0.0, -1.0).normalize()
            } else {
                DVec3::new(0.14 * m.side_sign, 0.0, 1.0).normalize()
            }
        } else {
            DVec3::new(0.14 * m.side_sign, 0.0, 1.0).normalize()
        };

        let chain_id = joints[entry].id.clone();
        support_chains.push(LimbChain {
            chain_id,
            entry,
            members,
            sole_j,
            is_anterior: m.is_anterior,
            side_sign: m.side_sign,
            phase_group: group,
            leg_len: m.chain_len,
            rest_sole_offset_y: (rest_pos[sole_j].y - ground_y).max(0.0),
            pole_pref_local: pole_pref,
        });
    }

    // Build structured reaching chains (prefer upper reach_arms, else anterior support legs on quadrupeds, else wings)
    let mut reach_chains: Vec<LimbChain> = Vec::new();
    for &entry in &reach_arm_entries {
        let m = &chain_metas[&entry];
        let members = chain_members[&entry].clone();
        let pole_pref = DVec3::new(0.28 * m.side_sign, -0.55, -0.78).normalize();
        reach_chains.push(LimbChain {
            chain_id: joints[entry].id.clone(),
            entry,
            members,
            sole_j: m.tip_idx,
            is_anterior: true,
            side_sign: m.side_sign,
            phase_group: 0,
            leg_len: m.chain_len,
            rest_sole_offset_y: (rest_pos[m.tip_idx].y - ground_y).max(0.0),
            pole_pref_local: pole_pref,
        });
    }
    if reach_chains.is_empty() && support_chains.len() >= 3 {
        for sc in &support_chains {
            if sc.is_anterior {
                reach_chains.push(sc.clone());
            }
        }
        if reach_chains.is_empty() {
            let mut by_front: Vec<&LimbChain> = support_chains.iter().collect();
            by_front.sort_by(|a, b| {
                rest_pos[b.entry]
                    .z
                    .partial_cmp(&rest_pos[a.entry].z)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for sc in by_front.into_iter().take(2) {
                reach_chains.push(sc.clone());
            }
        }
    }
    if reach_chains.is_empty() && !wing_entries.is_empty() {
        for &entry in &wing_entries {
            let m = &chain_metas[&entry];
            let members = chain_members[&entry].clone();
            reach_chains.push(LimbChain {
                chain_id: joints[entry].id.clone(),
                entry,
                members,
                sole_j: m.tip_idx,
                is_anterior: true,
                side_sign: m.side_sign,
                phase_group: 0,
                leg_len: m.chain_len,
                rest_sole_offset_y: (rest_pos[m.tip_idx].y - ground_y).max(0.0),
                pole_pref_local: DVec3::new(0.0, 0.7, -0.7).normalize(),
            });
        }
    }

    let max_leg_len = support_chains
        .iter()
        .map(|c| c.leg_len)
        .fold(0.25 * char_height, f64::max);

    // Pick canonical wave candidate: prefer right reach arm, else right anterior leg, else right wing
    let wave_entry: Option<usize> = reach_arm_entries
        .iter()
        .copied()
        .find(|&e| chain_metas[&e].side_sign > 0.0)
        .or_else(|| reach_arm_entries.first().copied())
        .or_else(|| {
            support_entries
                .iter()
                .copied()
                .find(|&e| chain_metas[&e].is_anterior && chain_metas[&e].side_sign > 0.0)
        })
        .or_else(|| support_entries.iter().copied().find(|&e| chain_metas[&e].is_anterior))
        .or_else(|| wing_entries.iter().copied().find(|&e| chain_metas[&e].side_sign > 0.0))
        .or_else(|| wing_entries.first().copied())
        .or_else(|| support_entries.first().copied());

    let mut joint_kinds: Vec<JointMotionKind> = Vec::with_capacity(nj);
    for j in 0..nj {
        if j == 0 {
            joint_kinds.push(JointMotionKind::Root);
        } else if let Some(s_rank) = spine_indices.iter().position(|&si| si == j) {
            joint_kinds.push(JointMotionKind::Spine {
                rank: s_rank,
                total_spine,
            });
        } else if joints[j].role == "head" && joint_conf[j] >= 0.60 {
            joint_kinds.push(JointMotionKind::Head { is_tip: false });
        } else if joints[j].role == "head_tip" && joint_conf[j] >= 0.60 {
            joint_kinds.push(JointMotionKind::Head { is_tip: true });
        } else {
            let entry = chain_entry_of[j];
            let rank = chain_rank[j];
            let is_tip = children[j].is_empty();
            if let Some(cm) = chain_metas.get(&entry) {
                match cm.kind {
                    "support_leg" => joint_kinds.push(JointMotionKind::SupportLeg {
                        segment_rank: rank,
                        is_tip,
                        is_anterior: cm.is_anterior,
                        side_sign: cm.side_sign,
                        phase_offset: *leg_phase.get(&entry).unwrap_or(&0.0),
                        wave_candidate: wave_entry == Some(entry),
                    }),
                    "reach_arm" => joint_kinds.push(JointMotionKind::ReachArm {
                        segment_rank: rank,
                        is_tip,
                        side_sign: cm.side_sign,
                        wave_candidate: wave_entry == Some(entry),
                    }),
                    "wing_fin" => joint_kinds.push(JointMotionKind::WingFin {
                        segment_rank: rank,
                        is_tip,
                        side_sign: cm.side_sign,
                        flap_axis: cm.flap_axis,
                        wave_candidate: wave_entry == Some(entry),
                    }),
                    "tail" => joint_kinds.push(JointMotionKind::Tail {
                        segment_rank: rank,
                        is_tip,
                    }),
                    "secondary" => joint_kinds.push(JointMotionKind::SecondarySpring {
                        segment_rank: rank,
                        is_tip,
                        side_sign: cm.side_sign,
                        flap_axis: cm.flap_axis,
                    }),
                    _ => joint_kinds.push(JointMotionKind::ConservativeBranch {
                        segment_rank: rank,
                        is_tip,
                        side_sign: cm.side_sign,
                        flap_axis: cm.flap_axis,
                    }),
                }
            } else {
                joint_kinds.push(JointMotionKind::ConservativeBranch {
                    segment_rank: 0,
                    is_tip,
                    side_sign: 1.0,
                    flap_axis: DVec3::Z,
                });
            }
        }
    }

    let is_aerial_or_swimmer = !wing_entries.is_empty() && support_chains.is_empty();
    let has_ground_support = !support_chains.is_empty();
    let locomotion_mode = if has_ground_support && !wing_entries.is_empty() {
        "hybrid_legged_winged"
    } else if !wing_entries.is_empty() {
        "winged_or_finned"
    } else if has_ground_support {
        "legged"
    } else if !tail_entries.is_empty() {
        "undulatory"
    } else {
        "conservative_body"
    };

    // --- Stage 2: Strict Causal Forward Simulation (`k = 0..=total_frames`) ---
    let mut poses_json: Vec<Value> = Vec::with_capacity(total_frames + 1);
    let mut sole_samples_json: Vec<Value> = Vec::with_capacity(total_frames + 1);
    let mut airborne_samples: Vec<usize> = Vec::new();
    let mut completed_windows: Vec<CompletedStanceWindow> = Vec::new();
    let mut released_support_windows_json: Vec<Value> = Vec::new();
    let mut target_checks_json: Vec<Value> = Vec::new();
    let mut unreachable_beats_json: Vec<Value> = Vec::new();
    let mut pin_samples_by_pin: Vec<Vec<Value>> = vec![Vec::with_capacity(total_frames + 1); resolved_pins.len()];

    let mut prev_quats = vec![DQuat::IDENTITY; nj];
    let mut max_joint_angle_per_j = vec![0.0f64; nj];
    let mut quat_flips = 0usize;
    let mut max_quat_norm_err = 0.0f64;
    let mut max_gaze_error_deg = 0.0f64;

    // Causal support surface & root state
    let mut active_support_y = initial_support_y;
    let mut active_support_vel = initial_support_vel;
    let mut support_delta = DVec3::ZERO;
    let mut root_pos = DVec3::new(0.0, active_support_y - ground_y, 0.0);
    let mut reach_lean_xz = DVec3::ZERO;
    let mut prev_root_vel = active_support_vel;
    let mut fwd_speed = 0.0f64;
    let mut root_yaw = 0.0f64;
    let mut gait_phase = 0.0f64;
    let mut flap_phase = 0.0f64;
    let mut idle_phase = 0.0f64;
    let mut total_travel_m = 0.0f64;
    let mut min_root_y_delta = root_pos.y;
    let mut max_root_y_delta = root_pos.y;
    let mut peak_root_y_frame = 0usize;

    // Initialize stance leg states at frame 0 (all ground-supporting legs planted!)
    let mut leg_states: Vec<StanceLegState> = support_chains
        .iter()
        .map(|sc| {
            let p0 = DVec3::new(
                rest_pos[sc.sole_j].x,
                active_support_y + sc.rest_sole_offset_y,
                rest_pos[sc.sole_j].z,
            );
            StanceLegState {
                planted: true,
                planted_world: p0,
                planted_yaw: 0.0,
                swing_elapsed: 0.0,
                swing_dur: 0.24,
                swing_start: p0,
                swing_target: p0,
                win_start_frame: Some(0),
                win_start_world: p0,
                win_start_support_delta: DVec3::ZERO,
                win_support_height: active_support_y,
                win_support_vel: active_support_vel,
                win_prev_sole_rel: Some(p0),
                win_max_slip_mps: 0.0,
                win_max_drift_m: 0.0,
                win_max_height_err_m: 0.0,
            }
        })
        .collect();

    // Frame 0: Exact neutral rest pose
    let rest_locals: Vec<[f64; 4]> = vec![[0.0, 0.0, 0.0, 1.0]; nj];
    poses_json.push(json!({
        "root": round_vec3(root_pos, 6),
        "sole_lift_m": 0.0,
        "airborne": false,
        "support_height_m": round_dp(active_support_y, 6),
        "support_delta": [0.0, 0.0, 0.0],
        "support_velocity_mps": round_vec3(active_support_vel, 6),
        "local": rest_locals,
    }));
    {
        let mut frame0_soles = Vec::with_capacity(support_chains.len());
        for (ci, sc) in support_chains.iter().enumerate() {
            frame0_soles.push(json!({
                "sole_joint_index": sc.sole_j,
                "world": round_vec3(leg_states[ci].planted_world, 6),
                "planted": true,
                "released_for_action": false,
                "support_height_m": round_dp(active_support_y, 6),
            }));
        }
        sole_samples_json.push(Value::Array(frame0_soles));
        for (pi, (_, ji, _, off, attach_b, _, wr)) in resolved_pins.iter().enumerate() {
            let attached = *attach_b == 0;
            let p_w = if attached {
                rest_pos[*ji] + root_pos + *off
            } else {
                wr.unwrap_or(rest_pos[*ji] + root_pos + *off)
            };
            pin_samples_by_pin[pi].push(json!({
                "position": round_vec3(p_w, 6),
                "rotation": [0.0, 0.0, 0.0, 1.0],
                "attached": attached,
            }));
        }
    }

    // Causal spring-filtered channels
    let mut sp_root_pitch = Spring1D::new();
    let mut sp_root_roll = Spring1D::new();
    let mut sp_root_y_rel = Spring1D::new(); // relative to active_support_y - ground_y
    let mut sp_head_yaw = Spring1D::new();
    let mut sp_head_pitch = Spring1D::new();
    let mut sp_head_roll = Spring1D::new();
    let mut sp_crouch = Spring1D::new();
    let mut sp_gait_amp = Spring1D::new();
    let mut sp_flap_amp = Spring1D::new();
    let mut sp_wave_amp = Spring1D::new();
    let mut sp_sec_pitch = Spring1D::new();
    let mut sp_sec_splay = Spring1D::new();
    let mut sp_tail_yaw = Spring1D::new();
    let mut sp_ambig_sway = Spring1D::new();

    let min_hip_height = if support_chains.is_empty() {
        char_height
    } else {
        support_chains
            .iter()
            .map(|c| (rest_pos[c.entry].y - ground_y).max(0.05 * char_height))
            .fold(f64::INFINITY, f64::min)
    };
    let leg_z_span = if support_chains.len() >= 2 {
        let (mn_z, mx_z) = support_chains
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(mn, mx), c| {
                let z = rest_pos[c.entry].z;
                (mn.min(z), mx.max(z))
            });
        (mx_z - mn_z).max(0.0)
    } else {
        0.0
    };
    // Multi-legged wide-wheelbase bodies pitch moderately during grounded crouches so rear/front
    // hips never yank off the ground and force excessive emergency pelvis drop!
    let grounded_pitch_scale = (min_hip_height / (min_hip_height + 0.55 * leg_z_span)).clamp(0.38, 1.0);
    let crouch_ref_h = char_height.min(2.2 * min_hip_height);
    let min_allowed_crouch_y = -(0.20 * char_height)
        .min(0.42 * max_leg_len)
        .min(0.30 * min_hip_height);
    let stride_len = (0.48 * max_leg_len).max(0.08).min(0.48 * char_diag);
    let base_cruise_speed = (0.64 * char_diag) * vprof.speed * pacing.tempo_scale;

    let mut w_pos = vec![DVec3::ZERO; nj];
    let mut w_rot = vec![DQuat::IDENTITY; nj];
    let mut locals_q = vec![DQuat::IDENTITY; nj];
    let mut glide_release = 0.0_f64;
    let mut global_frame = 0usize;

    let close_stance_window = |end_frame: usize,
                               sc: &LimbChain,
                               ls: &mut StanceLegState,
                               out: &mut Vec<CompletedStanceWindow>| {
        if let Some(sf) = ls.win_start_frame.take() {
            out.push(CompletedStanceWindow {
                chain_id: sc.chain_id.clone(),
                sole_joint_index: sc.sole_j,
                joint_indices: sc.members.clone(),
                start_frame: sf,
                end_frame: end_frame.max(sf),
                support_height_m: ls.win_support_height,
                support_velocity_mps: ls.win_support_vel,
                planted_sole_world_start: ls.win_start_world,
                max_slip_mps: ls.win_max_slip_mps,
                max_drift_m: ls.win_max_drift_m,
                max_height_err_m: ls.win_max_height_err_m,
            });
            ls.win_prev_sole_rel = None;
            ls.win_max_slip_mps = 0.0;
            ls.win_max_drift_m = 0.0;
            ls.win_max_height_err_m = 0.0;
        }
    };

    for (bi, beat) in beats.iter().enumerate() {
        let beat_dur_s = (beat.frames as f64) * dt;
        let previous_lift = glide_release;
        let att = attitude_mod(beat.attitude.as_deref())?;
        let intensity = beat.intensity.unwrap_or(1.0).clamp(0.2, 2.0) * vprof.amp;
        let side_hint = beat.side.map(|s| if s < 0.0 { -1.0 } else { 1.0 }).unwrap_or(1.0);

        let beat_start_support_y = active_support_y;
        let target_support_y = beat.support_height_m.unwrap_or(active_support_y);
        let beat_support_vel = beat
            .support_velocity_mps
            .map(DVec3::from_array)
            .unwrap_or(active_support_vel);
        let beat_target_world = beat.target_world.map(DVec3::from_array);
        let beat_gaze_world = beat.gaze_world.map(DVec3::from_array);

        // Compute beat-level anticipation / airborne / recovery timing with variant & pacing diversity!
        let raw_ant = beat.anticipation.unwrap_or(0.22)
            * vprof.anticipation_mul
            * pacing.anticipation_scale
            * att.anticipation_mul;
        let raw_rec = beat.recovery.unwrap_or(0.22)
            * vprof.recovery_mul
            * pacing.recovery_scale
            * att.recovery_mul;
        let mut t_ant = raw_ant.clamp(0.08, 0.42);
        let mut t_rec = raw_rec.clamp(0.08, 0.42);
        if let Some(af) = beat.airborne_fraction {
            let rem = (1.0 - af).clamp(0.15, 0.85);
            let sum_ar = (t_ant + t_rec).max(1e-6);
            t_ant = (rem * (t_ant / sum_ar)).clamp(0.06, 0.44);
            t_rec = (rem - t_ant).clamp(0.06, 0.44);
        } else if beat.kind == "jump" {
            let air_des = ((1.0 - t_ant - t_rec) * vprof.airborne_mul).clamp(0.32, 0.72);
            let rem = 1.0 - air_des;
            let sum_ar = (t_ant + t_rec).max(1e-6);
            t_ant = (rem * (t_ant / sum_ar)).clamp(0.08, 0.42);
            t_rec = (rem - t_ant).clamp(0.08, 0.42);
        } else if t_ant + t_rec > 0.84 {
            let sc = 0.84 / (t_ant + t_rec);
            t_ant *= sc;
            t_rec *= sc;
        }
        let t_land = (1.0 - t_rec).clamp(t_ant + 0.16, 0.92);

        // Check support elevation reachability at beat entry!
        let step_dy = target_support_y - beat_start_support_y;
        let mut beat_land_support_y = target_support_y;
        if beat.kind != "jump" && beat.kind != "glide" && step_dy.abs() > 0.35 * max_leg_len && has_ground_support {
            let limit = 0.35 * max_leg_len;
            unreachable_beats_json.push(json!({
                "beat_index": bi,
                "kind": beat.kind,
                "reason": "support_step_exceeds_grounded_limit",
                "required_m": round_dp(step_dy.abs(), 4),
                "limit_m": round_dp(limit, 4),
            }));
            if strict_reach {
                return Ok(abstained(
                    "unreachable_support",
                    json!({ "beat_index": bi, "required_m": round_dp(step_dy.abs(), 4), "limit_m": round_dp(limit, 4) }),
                ));
            }
            beat_land_support_y = beat_start_support_y + step_dy.clamp(-limit, limit);
        }

        // Jump ballistic parameters (locked at beat start causally, including moving target platform!)
        let max_phys_jump_h = (2.1 * char_height).max(0.35);
        let max_phys_jump_xz = (3.4 * char_diag).max(0.60);
        let mut jump_start_root = root_pos;
        let mut jump_target_xz = DVec3::ZERO;
        let mut jump_apex_y_delta = 0.0f64;
        let mut jump_land_y_delta = beat_land_support_y - ground_y;
        let mut jump_taken_off = false;
        let mut jump_landed = false;
        let mut jump_reachable = true;
        let mut jump_target_err = 0.0f64;

        if beat.kind == "jump" {
            let req_clear = beat
                .height_m
                .unwrap_or(0.40 * char_height * vprof.bounce * pacing.bounce_scale);
            if step_dy > max_phys_jump_h || req_clear > max_phys_jump_h * 1.25 {
                jump_reachable = false;
                let req = step_dy.max(req_clear);
                unreachable_beats_json.push(json!({
                    "beat_index": bi,
                    "kind": "jump",
                    "reason": "jump_height_exceeds_physical_limit",
                    "required_m": round_dp(req, 4),
                    "limit_m": round_dp(max_phys_jump_h, 4),
                }));
                if strict_reach {
                    return Ok(abstained(
                        "unreachable_support",
                        json!({ "beat_index": bi, "required_m": round_dp(req, 4), "limit_m": round_dp(max_phys_jump_h, 4) }),
                    ));
                }
                beat_land_support_y = beat_start_support_y + step_dy.clamp(-max_phys_jump_h, max_phys_jump_h);
            }
            jump_land_y_delta = beat_land_support_y - ground_y;
            let clear_h = req_clear.clamp(0.06 * char_height, max_phys_jump_h);
            let start_y_d = beat_start_support_y - ground_y;
            jump_apex_y_delta = start_y_d.max(jump_land_y_delta) + clear_h;
        }

        // Approach/turn/retreat target-relative causal plan computed strictly from current state!
        let cur_world_root = rest_pos[0] + root_pos;
        let mut beat_goal_yaw = root_yaw;
        let mut beat_goal_dist: Option<f64> = beat.distance_m;
        if let Some(tw) = beat_target_world {
            let d_xz = DVec3::new(tw.x - cur_world_root.x, 0.0, tw.z - cur_world_root.z);
            let d_len = d_xz.length();
            if d_len > 0.02 {
                let target_yaw = d_xz.x.atan2(d_xz.z);
                let mut dyaw = (target_yaw - root_yaw + PI).rem_euclid(TAU) - PI;
                if beat.kind == "retreat" {
                    dyaw = ((target_yaw + PI) - root_yaw + PI).rem_euclid(TAU) - PI;
                }
                beat_goal_yaw = root_yaw + dyaw;
                if beat.kind == "approach" && beat_goal_dist.is_none() {
                    // Stop cleanly one comfortable reach/interaction offset in front of target
                    let stop_standoff = (0.34 * char_diag).min(d_len * 0.5);
                    beat_goal_dist = Some((d_len - stop_standoff).max(0.0));
                } else if beat.kind == "turn" && beat.yaw_deg.is_none() && beat.angle_deg.is_none() {
                    beat_goal_dist = Some(dyaw); // store turn angle
                }
            }
        }

        // Select best reaching chain for `tap` / `reach` (closest confident articulated reach chain to target_world)
        let mut active_reach_chain: Option<LimbChain> = None;
        let mut reach_target_world_resolved = beat_target_world;
        let mut reach_is_reachable = true;
        let mut reach_best_err = f64::INFINITY;
        let mut reach_peak_frame: Option<usize> = None;
        let mut reach_used_support_leg_entry: Option<usize> = None;
        let wave_used_support_leg_entry: Option<usize> =
            if beat.kind == "wave" && reach_arm_entries.is_empty() {
                wave_entry.filter(|&we| support_chains.iter().any(|sc| sc.entry == we))
            } else {
                None
            };
        let mut beat_release_start_frame: Option<usize> = None;
        let mut beat_release_end_frame: Option<usize> = None;
        let mut jump_land_frame: Option<usize> = None;
        let mut look_peak_frame: Option<usize> = None;

        if matches!(beat.kind.as_str(), "tap" | "reach") {
            let tgt_w = beat_target_world.unwrap_or_else(|| {
                let fwd = DVec3::new(root_yaw.sin(), 0.0, root_yaw.cos());
                let side_v = DVec3::new(root_yaw.cos(), 0.0, -root_yaw.sin());
                rest_pos[0]
                    + root_pos
                    + fwd * (0.36 * char_diag)
                    + side_v * (0.12 * side_hint * char_diag)
                    + DVec3::new(0.0, 0.06 * char_height, 0.0)
            });
            reach_target_world_resolved = Some(tgt_w);

            if !reach_chains.is_empty() {
                let cur_rot_y = DQuat::from_rotation_y(root_yaw);
                let chain_shoulder_w = |rc: &LimbChain| -> DVec3 {
                    rest_pos[0] + root_pos + cur_rot_y * (rest_pos[rc.entry] - rest_pos[0])
                };
                let has_articulated_reach = reach_chains.iter().any(|rc| rc.members.len() >= 3);
                let candidates: Vec<&LimbChain> = reach_chains
                    .iter()
                    .filter(|rc| !has_articulated_reach || rc.members.len() >= 3)
                    .collect();
                // Pick chain matching side hint if provided, else closest articulated shoulder/hip to target_world
                let chosen = if beat.side.is_some() {
                    candidates
                        .iter()
                        .copied()
                        .filter(|rc| rc.side_sign * side_hint > 0.0)
                        .min_by(|a, b| {
                            let da = (chain_shoulder_w(a) - tgt_w).length_squared();
                            let db = (chain_shoulder_w(b) - tgt_w).length_squared();
                            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .or_else(|| candidates.first().copied())
                        .cloned()
                } else {
                    candidates
                        .iter()
                        .copied()
                        .min_by(|a, b| {
                            let da = (chain_shoulder_w(a) - tgt_w).length_squared();
                            let db = (chain_shoulder_w(b) - tgt_w).length_squared();
                            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .cloned()
                };
                if let Some(rc) = chosen {
                    let sh_w = chain_shoulder_w(&rc);
                    let req_d = (tgt_w - sh_w).length();
                    let limit_d = 0.99 * rc.leg_len + 0.14 * char_height;
                    if req_d > limit_d {
                        reach_is_reachable = false;
                        unreachable_beats_json.push(json!({
                            "beat_index": bi,
                            "kind": beat.kind,
                            "reason": "target_out_of_reach",
                            "required_m": round_dp(req_d, 4),
                            "limit_m": round_dp(limit_d, 4),
                        }));
                        if strict_reach {
                            return Ok(abstained(
                                "unreachable_target",
                                json!({ "beat_index": bi, "required_m": round_dp(req_d, 4), "limit_m": round_dp(limit_d, 4) }),
                            ));
                        }
                    }
                    if support_chains.iter().any(|sc| sc.entry == rc.entry) {
                        reach_used_support_leg_entry = Some(rc.entry);
                    }
                    active_reach_chain = Some(rc);
                }
            } else {
                // Armless / ambiguous rig: honest reachability check against body envelope
                let req_d = (tgt_w - (rest_pos[0] + root_pos)).length();
                let limit_d = 0.55 * char_diag;
                if req_d > limit_d {
                    reach_is_reachable = false;
                    unreachable_beats_json.push(json!({
                        "beat_index": bi,
                        "kind": beat.kind,
                        "reason": "no_reaching_appendage_within_range",
                        "required_m": round_dp(req_d, 4),
                        "limit_m": round_dp(limit_d, 4),
                    }));
                    if strict_reach {
                        return Ok(abstained(
                            "unreachable_target",
                            json!({ "beat_index": bi, "required_m": round_dp(req_d, 4), "limit_m": round_dp(limit_d, 4) }),
                        ));
                    }
                }
            }
        }

        let mut beat_peak_gaze_err: Option<f64> = None;

        for f_local in 1..=beat.frames {
            global_frame += 1;
            // Remove previous frame's reversible bounded reach-lean before advancing base root state.
            root_pos -= reach_lean_xz;
            reach_lean_xz = DVec3::ZERO;
            let u = (f_local as f64) / (beat.frames as f64);
            let env_bell = smoothstep(0.0, t_ant.min(0.24), u) * smoothstep(1.0, (1.0 - t_rec).max(0.76), u);
            let env_in = smoothstep(0.0, t_ant.min(0.25), u);

            // Instantaneous causal beat targets
            let mut tgt_speed = 0.0f64;
            let mut yaw_rate = 0.0f64;
            let mut tgt_y_rel = 0.0f64; // relative to active_support_y - ground_y
            let mut is_airborne = false;
            let mut tgt_root_pitch = att.posture_pitch * env_bell;
            let mut tgt_root_roll = 0.0f64;
            let mut tgt_head_yaw = 0.0f64;
            let mut tgt_head_pitch = 0.0f64;
            let mut tgt_head_roll = att.head_tilt_roll * env_bell;
            let mut tgt_crouch = 0.0f64;
            let mut tgt_gait = 0.0f64;
            let mut tgt_flap = if is_aerial_or_swimmer { 0.32 } else { 0.06 };
            let mut flap_freq = if is_aerial_or_swimmer {
                1.45 * vprof.cadence * pacing.tempo_scale
            } else {
                1.15 * vprof.cadence * pacing.tempo_scale
            };
            let mut tgt_wave = 0.0f64;
            let mut tgt_ear_perk = vprof.perk + att.ear_bias * env_bell;
            let mut reach_blend = 0.0f64;
            let mut reach_strike_offset = DVec3::ZERO;
            let mut active_gaze_world: Option<DVec3> = beat_gaze_world;
            let mut allow_locomotion_steps = false;

            // Update support velocity for grounded non-jump beats immediately
            if beat.kind != "jump" {
                active_support_vel = beat_support_vel;
                if (beat_land_support_y - active_support_y).abs() > 1e-6 {
                    active_support_y = beat_start_support_y + (beat_land_support_y - beat_start_support_y) * env_in;
                }
            }

            match beat.kind.as_str() {
                "approach" => {
                    allow_locomotion_steps = true;
                    let dist = beat_goal_dist.unwrap_or(base_cruise_speed * beat_dur_s);
                    let speed_nom = (dist / beat_dur_s.max(dt)).clamp(-3.2 * char_diag, 3.2 * char_diag);
                    tgt_speed = speed_nom * smoothstep(0.0, 0.14, u) * (0.20 + 0.80 * smoothstep(1.0, 0.86, u));
                    if beat_target_world.is_some() {
                        let dyaw = ((beat_goal_yaw - root_yaw + PI).rem_euclid(TAU) - PI).clamp(-0.6, 0.6);
                        yaw_rate = (dyaw * 4.5).clamp(-2.8, 2.8) * env_bell;
                        if active_gaze_world.is_none() {
                            active_gaze_world = beat_target_world;
                        }
                    }
                    tgt_gait = 1.0 * intensity.min(1.3);
                    tgt_flap = if is_aerial_or_swimmer { 0.90 * intensity.min(1.3) } else { 0.30 };
                    flap_freq = 1.85 * vprof.cadence * pacing.tempo_scale;
                    tgt_root_pitch += 0.08 * intensity.min(1.2);
                    tgt_head_pitch = -0.05 * intensity.min(1.2);
                }
                "retreat" => {
                    allow_locomotion_steps = true;
                    let dist = beat.distance_m.unwrap_or(0.68 * base_cruise_speed * beat_dur_s);
                    let speed_nom = (dist / beat_dur_s.max(dt)).clamp(0.0, 2.8 * char_diag);
                    tgt_speed = -speed_nom * smoothstep(0.0, 0.14, u) * (0.20 + 0.80 * smoothstep(1.0, 0.86, u));
                    if active_gaze_world.is_none() {
                        active_gaze_world = beat_target_world;
                    }
                    tgt_gait = 0.88 * intensity.min(1.2);
                    tgt_flap = if is_aerial_or_swimmer { 0.75 * intensity.min(1.2) } else { 0.25 };
                    flap_freq = 1.65 * vprof.cadence * pacing.tempo_scale;
                    tgt_root_pitch += -0.06 * intensity.min(1.2);
                    tgt_head_yaw = 0.22 * side_hint * env_bell;
                }
                "look" => {
                    if let Some(tw) = beat_target_world {
                        active_gaze_world = Some(tw);
                        // Gentle curiosity lean while keeping stance feet strictly locked!
                        tgt_head_roll += 0.10 * side_hint * env_bell;
                        tgt_root_roll = 0.03 * side_hint * env_bell;
                        tgt_ear_perk += 0.18 * env_bell;
                    } else {
                        let look_yaw = beat
                            .yaw_deg
                            .or(beat.angle_deg)
                            .map(|d| d.to_radians())
                            .unwrap_or(0.58 * side_hint)
                            .clamp(-1.05, 1.05);
                        let look_pitch = beat
                            .pitch_deg
                            .map(|d| d.to_radians())
                            .unwrap_or(0.18)
                            .clamp(-0.65, 0.65);
                        tgt_head_yaw = look_yaw * env_bell;
                        tgt_head_pitch = look_pitch * env_bell;
                        tgt_head_roll += 0.12 * side_hint * env_bell;
                        tgt_root_roll = 0.04 * side_hint * env_bell;
                        tgt_ear_perk += 0.18 * env_bell;
                    }
                }
                "tap" => {
                    if active_gaze_world.is_none() {
                        active_gaze_world = reach_target_world_resolved;
                    }
                    let t_hit = (t_ant + 0.42 * (t_land - t_ant)).clamp(t_ant + 0.08, t_land - 0.08);
                    if u < t_ant {
                        // Drawback anticipation
                        let a = smoothstep(0.0, t_ant, u);
                        reach_blend = 0.45 * a;
                        reach_strike_offset = DVec3::new(0.0, 0.07 * char_height * a, -0.06 * char_diag * a);
                        tgt_root_pitch += -0.07 * a;
                        tgt_crouch = 0.18 * a;
                        tgt_y_rel = -0.025 * char_height * a;
                        tgt_ear_perk += 0.16 * a;
                    } else if u <= t_hit {
                        // Crisp forward strike to contact peak at u == t_hit
                        let s = smoothstep(t_ant, t_hit, u);
                        reach_blend = 0.45 + 0.55 * s;
                        let rem = 1.0 - s;
                        reach_strike_offset = DVec3::new(0.0, 0.07 * char_height * rem, -0.06 * char_diag * rem);
                        tgt_root_pitch += -0.07 * rem + 0.14 * s * intensity.min(1.2);
                        tgt_crouch = 0.18 * rem + 0.24 * s;
                        tgt_y_rel = (-0.025 * rem - 0.03 * s) * char_height;
                        tgt_ear_perk += 0.22 * s;
                    } else {
                        // Quick recoil bounce & recovery
                        let r = smoothstep(t_hit, 1.0, u);
                        let pop = ((u - t_hit) / (1.0 - t_hit).max(1e-4) * PI).sin();
                        reach_blend = (1.0 - r).max(0.0);
                        reach_strike_offset = DVec3::new(0.0, 0.09 * char_height * pop, -0.04 * char_diag * pop);
                        tgt_root_pitch += 0.14 * (1.0 - r) - 0.06 * pop;
                        tgt_crouch = 0.24 * (1.0 - r);
                        tgt_y_rel = -0.03 * char_height * (1.0 - r);
                        tgt_ear_perk += -0.10 * pop;
                    }
                }
                "reach" => {
                    if active_gaze_world.is_none() {
                        active_gaze_world = reach_target_world_resolved;
                    }
                    let hold_in = smoothstep(0.0, t_ant.max(0.18), u);
                    let hold_out = smoothstep(1.0, (1.0 - t_rec).min(0.82), u);
                    reach_blend = hold_in * hold_out;
                    tgt_root_pitch += 0.12 * reach_blend * intensity.min(1.2);
                    tgt_crouch = 0.16 * reach_blend;
                    tgt_y_rel = -0.02 * char_height * reach_blend;
                    tgt_ear_perk += 0.14 * reach_blend;
                }
                "hesitate" => {
                    let pull = (u * PI).sin();
                    tgt_crouch = 0.28 * intensity.min(1.25) * env_bell;
                    tgt_y_rel = -0.045 * char_height * env_bell;
                    tgt_root_pitch += -0.07 * pull * intensity.min(1.2);
                    tgt_head_yaw = 0.22 * side_hint * (u * TAU).sin() * env_bell;
                    tgt_ear_perk += -0.14 * env_bell;
                    if active_gaze_world.is_none() {
                        active_gaze_world = beat_target_world;
                    }
                }
                "recoil" => {
                    let snap = smoothstep(0.0, t_ant.min(0.22), u) * smoothstep(1.0, 0.55, u);
                    let dist = beat.distance_m.unwrap_or(0.14 * char_diag);
                    if dist > 0.08 * max_leg_len {
                        allow_locomotion_steps = true;
                        let back_v = (dist / (0.38 * beat_dur_s).max(dt)).min(2.4 * char_diag);
                        tgt_speed = -back_v * smoothstep(0.0, 0.12, u) * smoothstep(0.48, 0.18, u);
                    }
                    tgt_root_pitch += -0.22 * intensity.min(1.25) * snap;
                    tgt_crouch = 0.42 * intensity.min(1.25) * snap;
                    tgt_y_rel = -0.065 * char_height * snap;
                    tgt_head_pitch = -0.20 * snap;
                    tgt_flap = 0.92 * snap;
                    flap_freq = 2.5 * vprof.cadence * pacing.tempo_scale;
                    tgt_ear_perk += -0.28 * snap;
                    if active_gaze_world.is_none() {
                        active_gaze_world = beat_target_world;
                    }
                }
                "settle" => {
                    tgt_speed = 0.0;
                    tgt_gait = 0.0;
                    tgt_crouch = 0.0;
                    tgt_flap = if is_aerial_or_swimmer { 0.22 } else { 0.04 };
                    tgt_ear_perk = vprof.perk * 0.5 + att.ear_bias * (1.0 - 0.5 * u);
                    if active_gaze_world.is_none() {
                        active_gaze_world = beat_target_world;
                    }
                }
                "crouch" => {
                    let hold = env_in * (0.25 + 0.75 * smoothstep(1.0, (1.0 - t_rec).max(0.84), u));
                    tgt_crouch = 0.85 * intensity.min(1.2) * hold;
                    tgt_y_rel = (-0.14 * crouch_ref_h * hold).max(min_allowed_crouch_y);
                    tgt_root_pitch += 0.15 * grounded_pitch_scale * intensity.min(1.2) * hold;
                    tgt_head_pitch = -0.13 * hold;
                    tgt_ear_perk += -0.18 * hold;
                    if active_gaze_world.is_none() {
                        active_gaze_world = beat_target_world;
                    }
                }
                "jump" => {
                    if u < t_ant {
                        // Grounded anticipation crouch on starting support surface (feet locked!)
                        let a = smoothstep(0.0, t_ant, u);
                        tgt_crouch = 0.82 * a;
                        tgt_y_rel = (-0.11 * crouch_ref_h * a).max(min_allowed_crouch_y);
                        tgt_root_pitch += 0.18 * grounded_pitch_scale * a;
                        tgt_flap = 0.35 * a;
                        if beat_target_world.is_some() {
                            let dyaw = ((beat_goal_yaw - root_yaw + PI).rem_euclid(TAU) - PI).clamp(-0.6, 0.6);
                            yaw_rate = (dyaw / (t_ant * beat_dur_s).max(dt)).clamp(-3.0, 3.0) * a;
                        }
                        if active_gaze_world.is_none() {
                            active_gaze_world = beat_target_world;
                        }
                    } else if u <= t_land {
                        is_airborne = true;
                        let air_dur = ((t_land - t_ant) * beat_dur_s).max(dt);
                        if !jump_taken_off {
                            jump_taken_off = true;
                            jump_start_root = root_pos;
                            // Close all active stance windows cleanly at liftoff!
                            for (ci, sc) in support_chains.iter().enumerate() {
                                close_stance_window(global_frame - 1, sc, &mut leg_states[ci], &mut completed_windows);
                                leg_states[ci].planted = false;
                            }
                            // Compute target landing root XZ (accounting for moving platform drift during flight!)
                            let default_dist = beat.distance_m.unwrap_or(0.45 * char_diag * vprof.speed);
                            let h_fwd = DVec3::new(root_yaw.sin(), 0.0, root_yaw.cos());
                            let desired_xz = if let Some(tw) = beat_target_world {
                                let d = DVec3::new(
                                    tw.x - (rest_pos[0].x + jump_start_root.x),
                                    0.0,
                                    tw.z - (rest_pos[0].z + jump_start_root.z),
                                );
                                // Platform continues moving during air time!
                                let d_moving = d + DVec3::new(beat_support_vel.x, 0.0, beat_support_vel.z) * air_dur;
                                if d_moving.length() > max_phys_jump_xz {
                                    jump_reachable = false;
                                    jump_target_err = d_moving.length() - max_phys_jump_xz;
                                    unreachable_beats_json.push(json!({
                                        "beat_index": bi,
                                        "kind": "jump",
                                        "reason": "jump_distance_exceeds_physical_limit",
                                        "required_m": round_dp(d_moving.length(), 4),
                                        "limit_m": round_dp(max_phys_jump_xz, 4),
                                    }));
                                    if strict_reach {
                                        return Ok(abstained(
                                            "unreachable_target",
                                            json!({ "beat_index": bi, "required_m": round_dp(d_moving.length(), 4), "limit_m": round_dp(max_phys_jump_xz, 4) }),
                                        ));
                                    }
                                    d_moving.normalize() * max_phys_jump_xz
                                } else {
                                    d_moving
                                }
                            } else {
                                h_fwd * default_dist.clamp(-max_phys_jump_xz, max_phys_jump_xz)
                                    + DVec3::new(beat_support_vel.x, 0.0, beat_support_vel.z) * air_dur
                            };
                            jump_target_xz = DVec3::new(jump_start_root.x + desired_xz.x, 0.0, jump_start_root.z + desired_xz.z);
                        }
                        let s = ((u - t_ant) / (t_land - t_ant).max(1e-4)).clamp(0.0, 1.0);
                        let arc = 4.0 * s * (1.0 - s);
                        tgt_root_pitch += 0.22 * (1.0 - 2.0 * s) * intensity.min(1.2);
                        tgt_crouch = 0.34 * arc;
                        tgt_flap = 1.08 * intensity.min(1.3);
                        flap_freq = 2.4 * vprof.cadence * pacing.tempo_scale;
                        tgt_ear_perk += 0.26 * arc;
                        if active_gaze_world.is_none() {
                            // Look toward the landing spot during ascent/mid-flight, then level off
                            // cleanly as the head arrives directly overhead (avoids 90-deg chin-tuck!).
                            if s < 0.72 {
                                active_gaze_world = beat_target_world;
                            }
                        }
                    } else {
                        // Grounded landing recovery on the (possibly raised & moving!) landing surface!
                        if !jump_landed {
                            jump_landed = true;
                            jump_land_frame = Some(global_frame);
                            active_support_y = beat_land_support_y;
                            active_support_vel = beat_support_vel;
                            // Ensure exact landing root height before planting feet
                            root_pos.y = jump_land_y_delta;
                            sp_root_y_rel.val = 0.0;
                            sp_root_y_rel.vel = 0.0;
                            // Plant every support foot cleanly onto the landing surface right under landed root!
                            let rot_y = DQuat::from_rotation_y(root_yaw);
                            for (ci, sc) in support_chains.iter().enumerate() {
                                let off_xz = rot_y * DVec3::new(
                                    rest_pos[sc.sole_j].x - root_rest.x,
                                    0.0,
                                    rest_pos[sc.sole_j].z - root_rest.z,
                                );
                                let land_sole = DVec3::new(
                                    root_rest.x + root_pos.x + off_xz.x,
                                    active_support_y + sc.rest_sole_offset_y,
                                    root_rest.z + root_pos.z + off_xz.z,
                                );
                                leg_states[ci].planted = true;
                                leg_states[ci].planted_world = land_sole;
                                leg_states[ci].planted_yaw = root_yaw;
                                leg_states[ci].win_start_frame = Some(global_frame);
                                leg_states[ci].win_start_world = land_sole;
                                leg_states[ci].win_start_support_delta = support_delta;
                                leg_states[ci].win_support_height = active_support_y;
                                leg_states[ci].win_support_vel = active_support_vel;
                                leg_states[ci].win_prev_sole_rel = Some(land_sole - support_delta);
                                leg_states[ci].win_max_slip_mps = 0.0;
                                leg_states[ci].win_max_drift_m = 0.0;
                                leg_states[ci].win_max_height_err_m = 0.0;
                            }
                        }
                        let l = ((u - t_land) / (1.0 - t_land).max(1e-4)).clamp(0.0, 1.0);
                        let bump = (l * PI).sin();
                        tgt_crouch = 0.62 * bump;
                        tgt_y_rel = (-0.085 * crouch_ref_h * bump).max(min_allowed_crouch_y);
                        tgt_root_pitch += 0.14 * bump;
                        tgt_ear_perk += -0.22 * bump;
                        if active_gaze_world.is_none() {
                            active_gaze_world = beat_gaze_world;
                        }
                    }
                }
                "glide" => {
                    is_airborne = true;
                    let rot_y_g = DQuat::from_rotation_y(root_yaw);
                    for (ci, sc) in support_chains.iter().enumerate() {
                        if leg_states[ci].planted {
                            close_stance_window(global_frame - 1, sc, &mut leg_states[ci], &mut completed_windows);
                            leg_states[ci].planted = false;
                        }
                        let off_xz = rot_y_g * DVec3::new(
                            rest_pos[sc.sole_j].x - root_rest.x,
                            0.0,
                            rest_pos[sc.sole_j].z - root_rest.z,
                        );
                        leg_states[ci].swing_elapsed = leg_states[ci].swing_dur;
                        leg_states[ci].swing_target = DVec3::new(
                            root_rest.x + root_pos.x + off_xz.x,
                            active_support_y + sc.rest_sole_offset_y,
                            root_rest.z + root_pos.z + off_xz.z,
                        );
                    }
                    let lift_h = beat
                        .height_m
                        .unwrap_or(0.24 * char_height * vprof.bounce * pacing.bounce_scale)
                        .clamp(0.04 * char_height, 1.5 * char_height);
                    let dist = beat.distance_m.unwrap_or(1.05 * base_cruise_speed * beat_dur_s);
                    let cruise = (dist / beat_dur_s.max(dt)).clamp(0.0, 4.5 * char_diag);
                    tgt_speed = cruise * env_in;
                    tgt_y_rel = lift_h * env_in + 0.035 * char_height * (flap_phase * 0.85).sin() * env_in;
                    tgt_root_pitch += -0.06 * env_in + 0.05 * (flap_phase * 0.85).cos();
                    tgt_root_roll = 0.10 * side_hint * (u * TAU).sin() * env_bell;
                    tgt_flap = 1.05 * intensity.min(1.3) * env_in;
                    flap_freq = 1.55 * vprof.cadence * pacing.tempo_scale;
                    tgt_gait = 0.22 * env_in;
                }
                "wave" => {
                    tgt_wave = 1.0 * intensity.min(1.25) * env_bell;
                    tgt_head_roll += -0.14 * side_hint * env_bell;
                    tgt_head_yaw = 0.16 * side_hint * env_bell;
                    tgt_root_roll = -0.05 * side_hint * env_bell;
                    tgt_ear_perk += 0.20 * env_bell;
                    if active_gaze_world.is_none() {
                        active_gaze_world = beat_target_world;
                    }
                }
                "turn" => {
                    allow_locomotion_steps = true;
                    let total_yaw = beat
                        .yaw_deg
                        .or(beat.angle_deg)
                        .map(|d| d.to_radians())
                        .or_else(|| if beat_target_world.is_some() { beat_goal_dist } else { None })
                        .unwrap_or(0.5 * PI * side_hint);
                    let smooth_deriv = 6.0 * u * (1.0 - u);
                    yaw_rate = (total_yaw / beat_dur_s.max(dt)) * smooth_deriv;
                    let bank_dir = total_yaw.signum();
                    tgt_root_roll = -0.12 * bank_dir * env_bell * intensity.min(1.15);
                    tgt_head_yaw = 0.26 * bank_dir * env_bell;
                    tgt_gait = 0.60 * env_bell;
                    tgt_flap = if is_aerial_or_swimmer { 0.72 * env_bell } else { 0.22 * env_bell };
                }
                _ => {}
            }

            // Advance cumulative moving-support displacement causally!
            let cur_surf_vel = if beat.kind == "jump" && is_airborne {
                beat_support_vel
            } else {
                active_support_vel
            };
            let surf_step = cur_surf_vel * dt;
            support_delta += surf_step;

            // Advect every currently planted stance sole & active swing endpoints with the moving support!
            for ls in &mut leg_states {
                if ls.planted {
                    ls.planted_world += surf_step;
                } else {
                    ls.swing_start += surf_step;
                    ls.swing_target += surf_step;
                }
            }

            // Integrate causal root translation & heading
            let prev_root_pos = root_pos;
            root_yaw += yaw_rate * dt;
            let heading_fwd = DVec3::new(root_yaw.sin(), 0.0, root_yaw.cos());
            let speed_alpha = 1.0 - (-11.0 * dt).exp();
            fwd_speed += (tgt_speed - fwd_speed) * speed_alpha;

            if beat.kind == "jump" && is_airborne {
                let s = ((u - t_ant) / (t_land - t_ant).max(1e-4)).clamp(0.0, 1.0);
                root_pos.x = jump_start_root.x + (jump_target_xz.x - jump_start_root.x) * s;
                root_pos.z = jump_start_root.z + (jump_target_xz.z - jump_start_root.z) * s;
                let y0_d = beat_start_support_y - ground_y;
                root_pos.y = compute_parabola_y(y0_d, jump_land_y_delta, jump_apex_y_delta, s);
                sp_root_y_rel.val = root_pos.y - y0_d;
                sp_root_y_rel.vel = (root_pos.y - prev_root_pos.y) / dt;
            } else {
                // Ride the moving support surface cleanly + character voluntary motion!
                let mut vol_dx = heading_fwd.x * fwd_speed * dt;
                let mut vol_dz = heading_fwd.z * fwd_speed * dt;

                // On grounded locomotion, prevent voluntary root step from ripping planted feet past reach!
                if has_ground_support && !is_airborne {
                    let next_rx = root_pos.x + surf_step.x + vol_dx;
                    let next_rz = root_pos.z + surf_step.z + vol_dz;
                    let mut clamped = false;
                    for (ci, sc) in support_chains.iter().enumerate() {
                        if !leg_states[ci].planted {
                            continue;
                        }
                        let hip_off = DQuat::from_rotation_y(root_yaw)
                            * DVec3::new(rest_pos[sc.entry].x - root_rest.x, 0.0, rest_pos[sc.entry].z - root_rest.z);
                        let cand_hip_xz = DVec3::new(root_rest.x + next_rx + hip_off.x, 0.0, root_rest.z + next_rz + hip_off.z);
                        let foot_xz = DVec3::new(leg_states[ci].planted_world.x, 0.0, leg_states[ci].planted_world.z);
                        let dy_hip = (rest_pos[sc.entry].y - root_rest.y) + (root_rest.y + root_pos.y) - leg_states[ci].planted_world.y;
                        let max_horiz = ((0.95 * sc.leg_len).powi(2) - dy_hip.powi(2)).max(0.01 * sc.leg_len * sc.leg_len).sqrt();
                        if (cand_hip_xz - foot_xz).length() > max_horiz {
                            clamped = true;
                        }
                    }
                    if clamped {
                        vol_dx *= 0.25;
                        vol_dz *= 0.25;
                        fwd_speed *= 0.65;
                    }
                }

                root_pos.x += surf_step.x + vol_dx;
                root_pos.z += surf_step.z + vol_dz;

                let base_y_delta = active_support_y - ground_y;
                // Keep subtle standing breath strictly <= 0 so straight-legged rest rigs never lift off the floor!
                let gait_bob = if !is_aerial_or_swimmer && !is_airborne && allow_locomotion_steps {
                    -0.012 * char_height * vprof.bounce.min(1.1) * sp_gait_amp.val * (1.0 - (gait_phase * 2.0).sin().abs())
                } else {
                    0.0
                };
                let breath_y = if is_airborne {
                    0.0
                } else {
                    -0.004 * char_height * (0.5 - 0.5 * (idle_phase * 1.4).cos())
                };
                let y_rel_cmd = if is_airborne {
                    tgt_y_rel
                } else {
                    (tgt_y_rel + gait_bob + breath_y).max(min_allowed_crouch_y)
                };
                let y_rel = sp_root_y_rel
                    .step(y_rel_cmd, 0.0, 48.0, 12.5, dt, 2.0 * char_height)
                    .max(if is_airborne { -char_height } else { min_allowed_crouch_y });
                root_pos.y = base_y_delta + y_rel;
            }

            let step_disp = root_pos - prev_root_pos;
            total_travel_m += DVec3::new(step_disp.x, 0.0, step_disp.z).length();
            min_root_y_delta = min_root_y_delta.min(root_pos.y);
            if root_pos.y > max_root_y_delta {
                max_root_y_delta = root_pos.y;
                peak_root_y_frame = global_frame;
            }

            let cur_root_vel = step_disp / dt;
            let raw_accel = (cur_root_vel - prev_root_vel) / dt;
            let root_accel = raw_accel.clamp_length_max(25.0);
            prev_root_vel = cur_root_vel;

            // Integrate causal oscillation phases
            let turn_step_rate = yaw_rate.abs() * 0.45;
            let fwd_step_rate = fwd_speed / stride_len;
            gait_phase += (fwd_step_rate + turn_step_rate * fwd_speed.signum().max(1.0)) * TAU * dt;
            flap_phase += flap_freq * TAU * dt;
            idle_phase += 1.0 * TAU * dt;

            // Step causal spring channels
            let root_pitch = sp_root_pitch.step(tgt_root_pitch, 0.0, 42.0, 11.5, dt, 0.50);
            let root_roll = sp_root_roll.step(tgt_root_roll, 0.0, 40.0, 11.0, dt, 0.44);
            let crouch = sp_crouch.step(tgt_crouch, 0.0, 46.0, 12.5, dt, 1.25).max(0.0);
            let gait_amp = sp_gait_amp.step(tgt_gait, 0.0, 32.0, 10.5, dt, 1.5).max(0.0);
            let flap_amp = sp_flap_amp.step(tgt_flap, 0.0, 26.0, 9.2, dt, 1.5).max(0.0);
            let wave_amp = sp_wave_amp.step(tgt_wave, 0.0, 44.0, 11.5, dt, 1.5).max(0.0);

            // Secondary spring coupling from local root acceleration (scaled by pacing_style & attitude)
            let fwd_accel = root_accel.dot(heading_fwd);
            let vert_accel = root_accel.y;
            let sec_impulse = (-0.08 * vert_accel - 0.06 * fwd_accel) / char_diag.max(0.1) * pacing.spring_scale * att.spring_mul;
            let sec_pitch = sp_sec_pitch.step(
                tgt_ear_perk,
                sec_impulse.clamp(-18.0, 18.0),
                vprof.spring_k * pacing.spring_scale,
                vprof.spring_c,
                dt,
                0.68,
            );
            let sec_splay = sp_sec_splay.step(
                0.08 * flap_amp + 0.05 * (idle_phase * 0.7).sin(),
                (-0.04 * vert_accel / char_diag.max(0.1)).clamp(-10.0, 10.0),
                vprof.spring_k * 0.85 * pacing.spring_scale,
                vprof.spring_c,
                dt,
                0.52,
            );
            let tail_yaw_base = sp_tail_yaw.step(
                -0.25 * yaw_rate.clamp(-2.0, 2.0),
                0.0,
                vprof.spring_k * 0.75 * pacing.spring_scale,
                vprof.spring_c * 0.9,
                dt,
                0.70,
            );
            let ambig_sway = sp_ambig_sway.step(
                -0.08 * yaw_rate.clamp(-1.5, 1.5)
                    + 0.06 * (flap_phase * 0.75).sin() * (0.3 + 0.7 * gait_amp.max(flap_amp)),
                (0.02 * sec_impulse).clamp(-4.0, 4.0),
                24.0,
                10.5,
                dt,
                0.24, // strictly bounded <= 13.7 deg for ambiguous branches!
            );

            // --- Analytical World-Space Gaze Solver (before torso/head quaternions!) ---
            if let (Some(gaze_w), Some(hj)) = (active_gaze_world, head_joint_idx) {
                // Estimate head world position from current root yaw/pitch/roll
                let r_q = (DQuat::from_rotation_y(root_yaw)
                    * DQuat::from_rotation_x(root_pitch)
                    * DQuat::from_rotation_z(root_roll))
                .normalize();
                let est_head_w = root_rest + root_pos + r_q * (rest_pos[hj] - root_rest);
                let to_tgt_w = (gaze_w - est_head_w).normalize_or(DVec3::Z);
                let to_tgt_local = r_q.conjugate() * to_tgt_w;
                let des_yaw = to_tgt_local.x.atan2(to_tgt_local.z).clamp(-1.25, 1.25);
                let horiz = (to_tgt_local.x * to_tgt_local.x + to_tgt_local.z * to_tgt_local.z)
                    .sqrt()
                    .max(1e-6);
                let des_pitch = (-to_tgt_local.y).atan2(horiz).clamp(-0.78, 0.78);
                tgt_head_yaw = des_yaw;
                tgt_head_pitch = des_pitch;
            }
            let head_yaw = sp_head_yaw.step(tgt_head_yaw, 0.0, 58.0, 14.5, dt, 1.25);
            let head_pitch = sp_head_pitch.step(tgt_head_pitch, 0.0, 58.0, 14.5, dt, 0.80);
            let head_roll = sp_head_roll.step(tgt_head_roll, 0.0, 44.0, 12.0, dt, 0.55);

            // --- Stage 2a: Base FK synthesis for Core (Root, Spine, Head) & Non-IK Appendages ---
            for j in 0..nj {
                locals_q[j] = match &joint_kinds[j] {
                    JointMotionKind::Root => {
                        let yaw_q = DQuat::from_rotation_y(root_yaw);
                        let pr_q = DQuat::from_rotation_x(root_pitch) * DQuat::from_rotation_z(root_roll);
                        (yaw_q * pr_q).normalize()
                    }
                    JointMotionKind::Spine { rank, total_spine } => {
                        let frac = 1.0 / ((*total_spine).max(1) as f64);
                        let sp_p = (0.30 * root_pitch + 0.16 * crouch + 0.025 * (idle_phase * 1.4).sin()) * frac;
                        let sp_y = (0.28 * head_yaw + 0.07 * gait_amp * gait_phase.sin()) * frac;
                        let sp_r = (0.24 * root_roll
                            + 0.04 * gait_amp * gait_phase.cos() * if rank % 2 == 0 { 1.0 } else { -1.0 })
                            * frac;
                        (DQuat::from_rotation_y(sp_y)
                            * DQuat::from_rotation_x(sp_p)
                            * DQuat::from_rotation_z(sp_r))
                        .normalize()
                    }
                    JointMotionKind::Head { is_tip } => {
                        if *is_tip {
                            DQuat::IDENTITY
                        } else {
                            // Compensate spine share so total world head gaze tracks `head_yaw`/`head_pitch` accurately!
                            let h_y = 0.72 * head_yaw;
                            let h_p = head_pitch - 0.28 * root_pitch + 0.015 * (idle_phase * 1.4).sin();
                            let h_r = head_roll;
                            (DQuat::from_rotation_y(h_y)
                                * DQuat::from_rotation_x(h_p)
                                * DQuat::from_rotation_z(h_r))
                            .normalize()
                        }
                    }
                    JointMotionKind::ReachArm {
                        segment_rank,
                        is_tip,
                        side_sign,
                        wave_candidate,
                    } => {
                        if *is_tip {
                            DQuat::IDENTITY
                        } else if *wave_candidate && wave_amp > 0.05 {
                            if *segment_rank == 0 {
                                let lift_z = -0.82 * side_sign * wave_amp;
                                let lift_x = -0.45 * wave_amp;
                                (DQuat::from_rotation_z(lift_z) * DQuat::from_rotation_x(lift_x)).normalize()
                            } else {
                                let wag = 0.42 * wave_amp * (idle_phase * 2.6).sin();
                                DQuat::from_rotation_z(wag * side_sign)
                            }
                        } else {
                            // Natural counter-swing during locomotion + expressive posture on jump/crouch
                            let ph = gait_phase + if *side_sign >= 0.0 { PI } else { 0.0 };
                            if *segment_rank == 0 {
                                let swing = 0.34 * gait_amp * ph.sin() - if is_airborne { 0.32 } else { 0.0 };
                                let abd = 0.08 * side_sign * (crouch + if is_airborne { 0.6 } else { 0.0 });
                                (DQuat::from_rotation_x(swing) * DQuat::from_rotation_z(abd)).normalize()
                            } else {
                                let flex = -0.25 * gait_amp * ph.sin().max(0.0) - 0.22 * crouch;
                                DQuat::from_rotation_x(flex)
                            }
                        }
                    }
                    JointMotionKind::SupportLeg {
                        segment_rank,
                        is_tip,
                        is_anterior,
                        side_sign,
                        phase_offset,
                        wave_candidate,
                    } => {
                        if *is_tip {
                            DQuat::IDENTITY
                        } else if *wave_candidate && wave_amp > 0.05 && reach_arm_entries.is_empty() {
                            if *segment_rank == 0 {
                                let lift_z = -0.78 * side_sign * wave_amp;
                                let lift_x = -0.42 * wave_amp;
                                (DQuat::from_rotation_z(lift_z) * DQuat::from_rotation_x(lift_x)).normalize()
                            } else {
                                let wag = 0.38 * wave_amp * (idle_phase * 2.6).sin();
                                DQuat::from_rotation_z(wag * side_sign)
                            }
                        } else if is_airborne {
                            // Airborne tuck & landing preparation (overridden by stance IK when grounded!)
                            if *segment_rank == 0 {
                                let tuck = -0.35 * crouch - 0.16;
                                (DQuat::from_rotation_x(tuck) * DQuat::from_rotation_z(0.05 * side_sign)).normalize()
                            } else {
                                let bend_sign = if *is_anterior { -1.0 } else { 1.0 };
                                DQuat::from_rotation_x(bend_sign * (0.55 * crouch + 0.25))
                            }
                        } else {
                            // Baseline neutral leg (overridden cleanly by exact 2-bone Stance/Swing IK below!)
                            let ph = gait_phase + phase_offset;
                            if *segment_rank == 0 {
                                DQuat::from_rotation_x(-0.18 * gait_amp * ph.sin() - 0.20 * crouch)
                            } else {
                                let bend_sign = if *is_anterior { -1.0 } else { 1.0 };
                                DQuat::from_rotation_x(bend_sign * 0.28 * crouch)
                            }
                        }
                    }
                    JointMotionKind::WingFin {
                        segment_rank,
                        is_tip,
                        side_sign,
                        flap_axis,
                        wave_candidate,
                    } => {
                        if *is_tip {
                            DQuat::IDENTITY
                        } else if *wave_candidate && wave_amp > 0.05 {
                            let w_ang = if *segment_rank == 0 {
                                0.58 * wave_amp + 0.25 * wave_amp * (idle_phase * 2.4).sin()
                            } else {
                                0.36 * wave_amp * (idle_phase * 2.4 - 0.5).sin()
                            };
                            DQuat::from_axis_angle(*flap_axis, w_ang)
                        } else {
                            let lag = 0.50 * (*segment_rank as f64);
                            let seg_scale = if *segment_rank == 0 { 0.52 } else { 0.38 };
                            let stroke = seg_scale * flap_amp * (flap_phase - lag).sin();
                            let sweep = 0.08 * side_sign * flap_amp * (flap_phase - lag).cos();
                            (DQuat::from_axis_angle(*flap_axis, stroke) * DQuat::from_rotation_y(sweep)).normalize()
                        }
                    }
                    JointMotionKind::Tail { segment_rank, is_tip } => {
                        if *is_tip {
                            DQuat::IDENTITY
                        } else {
                            let lag = 0.62 * (*segment_rank as f64);
                            let amp = (0.18 + 0.26 * gait_amp.max(flap_amp)) * vprof.amp.min(1.25);
                            let wag_y = tail_yaw_base * 0.55 + amp * (flap_phase * 1.15 - lag).sin();
                            let wag_p = 0.12 * sec_pitch + 0.10 * amp * (flap_phase * 1.15 - lag).cos();
                            (DQuat::from_rotation_y(wag_y) * DQuat::from_rotation_x(wag_p)).normalize()
                        }
                    }
                    JointMotionKind::SecondarySpring {
                        segment_rank,
                        is_tip,
                        side_sign,
                        flap_axis,
                    } => {
                        if *is_tip {
                            DQuat::IDENTITY
                        } else {
                            let mult = if *segment_rank == 0 { 0.72 } else { 0.58 };
                            let p_ang = sec_pitch * mult;
                            let s_ang = (sec_splay + 0.04 * *side_sign * (idle_phase * 1.4).sin()) * mult;
                            (DQuat::from_axis_angle(*flap_axis, p_ang) * DQuat::from_rotation_x(s_ang)).normalize()
                        }
                    }
                    JointMotionKind::ConservativeBranch {
                        segment_rank,
                        is_tip,
                        side_sign,
                        flap_axis,
                    } => {
                        if *is_tip {
                            DQuat::IDENTITY
                        } else {
                            let mult = if *segment_rank == 0 { 0.85 } else { 0.65 };
                            let ang = (ambig_sway * mult * *side_sign).clamp(-0.24, 0.24);
                            DQuat::from_axis_angle(*flap_axis, ang)
                        }
                    }
                };
            }

            // Compute core world FK so head gaze refinement & limb IK operate on exact world parents!
            compute_world_fk(&topo_order, &parent_idx, &rest_pos, root_pos, &locals_q, &mut w_pos, &mut w_rot);

            // --- Stage 2b: Exact Anatomical Neck + Head Gaze Refinement against actual parent world rotation ---
            if let (Some(gaze_w), Some(hj)) = (active_gaze_world, head_joint_idx) {
                let g_blend = smoothstep(0.0, 0.20, u) * if beat.kind == "look" {
                    smoothstep(1.0, 0.84, u).max(0.25)
                } else {
                    1.0
                };
                let p_h = parent_idx[hj].unwrap_or(0);
                // When a dedicated `neck` (or upper `spine` with no neck) parents `head`, share a
                // natural anatomical fraction of steep pitch/yaw across the neck so looking down at
                // floor targets under the chin stays smooth and never hits a hard single-joint clamp!
                if p_h != 0 && joints[p_h].role == "neck" {
                    let gp = parent_idx[p_h].unwrap_or(0);
                    let neck_w = w_pos[gp] + w_rot[gp] * (rest_pos[p_h] - rest_pos[gp]);
                    let to_tgt_gp = w_rot[gp].conjugate() * (gaze_w - neck_w).normalize_or(DVec3::Z);
                    let req_yaw_n = to_tgt_gp.x.atan2(to_tgt_gp.z);
                    let horiz_n = (to_tgt_gp.x * to_tgt_gp.x + to_tgt_gp.z * to_tgt_gp.z).sqrt().max(1e-6);
                    let req_pitch_n = (-to_tgt_gp.y).atan2(horiz_n);
                    let neck_yaw = (0.36 * req_yaw_n).clamp(-0.48, 0.48);
                    let neck_pitch = (0.36 * req_pitch_n).clamp(-0.38, 0.40);
                    let q_neck_gaze = (DQuat::from_rotation_y(neck_yaw) * DQuat::from_rotation_x(neck_pitch)).normalize();
                    locals_q[p_h] = locals_q[p_h].slerp(q_neck_gaze, g_blend).normalize();
                    compute_world_fk(&topo_order, &parent_idx, &rest_pos, root_pos, &locals_q, &mut w_pos, &mut w_rot);
                }

                let head_w = w_pos[p_h] + w_rot[p_h] * (rest_pos[hj] - rest_pos[p_h]);
                let to_tgt_w = (gaze_w - head_w).normalize_or(DVec3::Z);
                let to_tgt_p = w_rot[p_h].conjugate() * to_tgt_w;
                let exact_yaw = to_tgt_p.x.atan2(to_tgt_p.z).clamp(-1.20, 1.20);
                let horiz = (to_tgt_p.x * to_tgt_p.x + to_tgt_p.z * to_tgt_p.z).sqrt().max(1e-6);
                let exact_pitch = (-to_tgt_p.y).atan2(horiz).clamp(-0.72, 0.72);
                let q_gaze = (DQuat::from_rotation_y(exact_yaw)
                    * DQuat::from_rotation_x(exact_pitch)
                    * DQuat::from_rotation_z(head_roll))
                .normalize();
                locals_q[hj] = locals_q[hj].slerp(q_gaze, g_blend).normalize();
                compute_world_fk(&topo_order, &parent_idx, &rest_pos, root_pos, &locals_q, &mut w_pos, &mut w_rot);

                // Measure real world gaze error at beat peak (`0.30..=0.72`)!
                if (0.30..=0.72).contains(&u) {
                    let head_fwd_w = (w_rot[hj] * DVec3::Z).normalize_or(DVec3::Z);
                    let req_dir_w = (gaze_w - w_pos[hj]).normalize_or(DVec3::Z);
                    let err_deg = head_fwd_w.dot(req_dir_w).clamp(-1.0, 1.0).acos().to_degrees();
                    if beat_peak_gaze_err.is_none_or(|cur| err_deg < cur) {
                        beat_peak_gaze_err = Some(err_deg);
                        look_peak_frame = Some(global_frame);
                    }
                }
            }

            // --- Stage 2c: Ground Support Stance State Machine + Exact 2-Bone Leg IK ---
            let frame_released_entry: Option<usize> = if has_ground_support && !is_airborne {
                if let Some(re) = reach_used_support_leg_entry {
                    if reach_blend > 0.01 { Some(re) } else { None }
                } else if let Some(we) = wave_used_support_leg_entry {
                    if wave_amp > 0.05 { Some(we) } else { None }
                } else {
                    None
                }
            } else {
                None
            };
            if frame_released_entry.is_some() {
                if beat_release_start_frame.is_none() {
                    beat_release_start_frame = Some(global_frame);
                }
                beat_release_end_frame = Some(global_frame);
            }

            if has_ground_support && !is_airborne {
                let rot_y = DQuat::from_rotation_y(root_yaw);
                let step_trigger_d = (0.24 * max_leg_len).max(0.035);
                let swing_dur_nom = (0.24 / (vprof.cadence * pacing.tempo_scale)).clamp(0.14, 0.34);
                let step_lift_h = (0.14 * max_leg_len).clamp(0.02, 0.12);

                // First: advance any in-progress swings and check landings (including action-released support legs)
                for (ci, sc) in support_chains.iter().enumerate() {
                    if frame_released_entry == Some(sc.entry) {
                        if leg_states[ci].planted {
                            close_stance_window(global_frame - 1, sc, &mut leg_states[ci], &mut completed_windows);
                            leg_states[ci].planted = false;
                            leg_states[ci].swing_elapsed = leg_states[ci].swing_dur;
                            // Re-plant back onto the exact spot the foot lifted from when standing still!
                            leg_states[ci].swing_target = if allow_locomotion_steps {
                                let off_xz = rot_y * DVec3::new(
                                    rest_pos[sc.sole_j].x - root_rest.x,
                                    0.0,
                                    rest_pos[sc.sole_j].z - root_rest.z,
                                );
                                DVec3::new(
                                    root_rest.x + root_pos.x + off_xz.x,
                                    active_support_y + sc.rest_sole_offset_y,
                                    root_rest.z + root_pos.z + off_xz.z,
                                )
                            } else {
                                leg_states[ci].planted_world
                            };
                        }
                        continue;
                    }
                    if !leg_states[ci].planted {
                        leg_states[ci].swing_elapsed += dt;
                        if leg_states[ci].swing_elapsed >= leg_states[ci].swing_dur {
                            // Touchdown onto active support surface!
                            let land_p = DVec3::new(
                                leg_states[ci].swing_target.x,
                                active_support_y + sc.rest_sole_offset_y,
                                leg_states[ci].swing_target.z,
                            );
                            leg_states[ci].planted = true;
                            leg_states[ci].planted_world = land_p;
                            leg_states[ci].planted_yaw = root_yaw;
                            leg_states[ci].win_start_frame = Some(global_frame);
                            leg_states[ci].win_start_world = land_p;
                            leg_states[ci].win_start_support_delta = support_delta;
                            leg_states[ci].win_support_height = active_support_y;
                            leg_states[ci].win_support_vel = active_support_vel;
                            leg_states[ci].win_prev_sole_rel = Some(land_p - support_delta);
                            leg_states[ci].win_max_slip_mps = 0.0;
                            leg_states[ci].win_max_drift_m = 0.0;
                            leg_states[ci].win_max_height_err_m = 0.0;
                        }
                    }
                }

                // Gentle, strictly support-clamped forward torso lean during grounded `tap`/`reach`
                // whenever target lies just beyond the unshifted effector reach (never pulls planted feet!).
                if reach_blend > 0.01 {
                    if let (Some(ref rc), Some(tgt_w)) = (&active_reach_chain, reach_target_world_resolved) {
                        let j0 = rc.members[0];
                        let p0 = parent_idx[j0].unwrap_or(0);
                        let sh_w = w_pos[p0] + w_rot[p0] * (rest_pos[j0] - rest_pos[p0]);
                        let eff_max_r = if rc.members.len() >= 3 {
                            let l1 = (rest_pos[rc.members[1]] - rest_pos[j0]).length();
                            let l2 = (rest_pos[rc.sole_j] - rest_pos[rc.members[1]]).length();
                            0.96 * (l1 + l2)
                        } else {
                            0.96 * rc.leg_len
                        };
                        let cur_dist = (tgt_w - sh_w).length();
                        if cur_dist > eff_max_r {
                            let dir_xz = DVec3::new(tgt_w.x - sh_w.x, 0.0, tgt_w.z - sh_w.z);
                            if dir_xz.length() > 1e-5 {
                                let desired_lean = dir_xz.normalize()
                                    * ((cur_dist - eff_max_r).min(0.14 * char_height) * reach_blend);
                                let lean_fits = |alpha: f64| -> bool {
                                    let shift = desired_lean * alpha;
                                    for (ci, sc) in support_chains.iter().enumerate() {
                                        if !leg_states[ci].planted || frame_released_entry == Some(sc.entry) {
                                            continue;
                                        }
                                        let sj0 = sc.members[0];
                                        let sp0 = parent_idx[sj0].unwrap_or(0);
                                        let hip_w = w_pos[sp0] + w_rot[sp0] * (rest_pos[sj0] - rest_pos[sp0]) + shift;
                                        let sole_t = DVec3::new(
                                            leg_states[ci].planted_world.x,
                                            active_support_y + sc.rest_sole_offset_y,
                                            leg_states[ci].planted_world.z,
                                        );
                                        let leg_max_r = if sc.members.len() >= 3 {
                                            let l1 = (rest_pos[sc.members[1]] - rest_pos[sj0]).length();
                                            let l2 = (rest_pos[sc.sole_j] - rest_pos[sc.members[1]]).length();
                                            0.965 * (l1 + l2)
                                        } else {
                                            0.965 * sc.leg_len
                                        };
                                        if (sole_t - hip_w).length() > leg_max_r {
                                            return false;
                                        }
                                    }
                                    true
                                };
                                let safe_alpha = if lean_fits(1.0) {
                                    1.0
                                } else {
                                    let mut lo = 0.0f64;
                                    let mut hi = 1.0f64;
                                    for _ in 0..10 {
                                        let mid = 0.5 * (lo + hi);
                                        if lean_fits(mid) {
                                            lo = mid;
                                        } else {
                                            hi = mid;
                                        }
                                    }
                                    lo
                                };
                                if safe_alpha > 1e-4 {
                                    reach_lean_xz = desired_lean * safe_alpha;
                                    root_pos += reach_lean_xz;
                                    compute_world_fk(&topo_order, &parent_idx, &rest_pos, root_pos, &locals_q, &mut w_pos, &mut w_rot);
                                }
                            }
                        }
                    }
                }

                // Second: trigger new steps cleanly during locomotion/turn when partner group is planted!
                if allow_locomotion_steps {
                    let group0_swinging = support_chains
                        .iter()
                        .enumerate()
                        .any(|(ci, sc)| sc.phase_group == 0 && !leg_states[ci].planted);
                    let group1_swinging = support_chains
                        .iter()
                        .enumerate()
                        .any(|(ci, sc)| sc.phase_group == 1 && !leg_states[ci].planted);

                    for (ci, sc) in support_chains.iter().enumerate() {
                        if !leg_states[ci].planted || reach_used_support_leg_entry == Some(sc.entry) {
                            continue;
                        }
                        let other_swinging = if sc.phase_group == 0 { group1_swinging } else { group0_swinging };
                        if other_swinging {
                            continue;
                        }
                        let nom_off = rot_y
                            * DVec3::new(
                                rest_pos[sc.sole_j].x - root_rest.x,
                                0.0,
                                rest_pos[sc.sole_j].z - root_rest.z,
                            );
                        let nom_p = DVec3::new(
                            root_rest.x + root_pos.x + nom_off.x,
                            active_support_y + sc.rest_sole_offset_y,
                            root_rest.z + root_pos.z + nom_off.z,
                        );
                        let err_xz = DVec3::new(
                            nom_p.x - leg_states[ci].planted_world.x,
                            0.0,
                            nom_p.z - leg_states[ci].planted_world.z,
                        )
                        .length();
                        let dyaw = ((root_yaw - leg_states[ci].planted_yaw + PI).rem_euclid(TAU) - PI).abs();
                        if err_xz > step_trigger_d || dyaw > 0.34 {
                            // Close current stance window & initiate smooth swing!
                            close_stance_window(global_frame - 1, sc, &mut leg_states[ci], &mut completed_windows);
                            leg_states[ci].planted = false;
                            leg_states[ci].swing_elapsed = 0.0;
                            leg_states[ci].swing_dur = swing_dur_nom;
                            leg_states[ci].swing_start = leg_states[ci].planted_world;
                            let lead_v = heading_fwd * fwd_speed * (0.48 * swing_dur_nom);
                            let lead_clamped = lead_v.clamp_length_max(0.32 * sc.leg_len);
                            leg_states[ci].swing_target = DVec3::new(
                                nom_p.x + lead_clamped.x,
                                active_support_y + sc.rest_sole_offset_y,
                                nom_p.z + lead_clamped.z,
                            );
                        }
                    }
                }

                // Biomechanical pelvis reach-drop: if hip-to-planted-sole exceeds 0.992 * leg_len
                // (e.g. straight-legged character striding or leaning), lower pelvis just enough so
                // every planted leg reaches its locked sole cleanly without pulling off the floor!
                let mut required_pelvis_drop = 0.0f64;
                for (ci, sc) in support_chains.iter().enumerate() {
                    if !leg_states[ci].planted {
                        continue;
                    }
                    let j0 = sc.members[0];
                    let p0 = parent_idx[j0].unwrap_or(0);
                    let hip_w = w_pos[p0] + w_rot[p0] * (rest_pos[j0] - rest_pos[p0]);
                    let target_w = DVec3::new(
                        leg_states[ci].planted_world.x,
                        active_support_y + sc.rest_sole_offset_y,
                        leg_states[ci].planted_world.z,
                    );
                    let max_r = if sc.members.len() >= 3 {
                        let l1 = (rest_pos[sc.members[1]] - rest_pos[j0]).length();
                        let l2 = (rest_pos[sc.sole_j] - rest_pos[sc.members[1]]).length();
                        0.993 * (l1 + l2)
                    } else {
                        0.993 * sc.leg_len
                    };
                    let delta = target_w - hip_w;
                    let dist = delta.length();
                    if dist > max_r {
                        let horiz2 = delta.x * delta.x + delta.z * delta.z;
                        let max_dy = (max_r * max_r - horiz2).max(0.0).sqrt();
                        let cur_dy = (hip_w.y - target_w.y).max(0.0);
                        let drop = (cur_dy - max_dy).max(0.0);
                        required_pelvis_drop = required_pelvis_drop.max(drop);
                    }
                }
                if required_pelvis_drop > 1e-6 {
                    let drop_clamped = required_pelvis_drop.min(0.28 * char_height);
                    root_pos.y -= drop_clamped;
                    sp_root_y_rel.val = (root_pos.y - (active_support_y - ground_y)).max(min_allowed_crouch_y - 0.1 * char_height);
                    min_root_y_delta = min_root_y_delta.min(root_pos.y);
                    compute_world_fk(&topo_order, &parent_idx, &rest_pos, root_pos, &locals_q, &mut w_pos, &mut w_rot);
                }

                // Third: Solve exact 2-bone analytical leg IK for EVERY support leg!
                // For a support leg currently released for `tap`/`reach`, solve its floor stance pose
                // as the blend baseline so Stage 2d slerps smoothly from planted sole -> target -> planted sole!
                for (ci, sc) in support_chains.iter().enumerate() {
                    if wave_used_support_leg_entry == Some(sc.entry) && wave_amp > 0.05 {
                        continue;
                    }
                    let desired_sole_w = if reach_used_support_leg_entry == Some(sc.entry) && reach_blend > 0.01 {
                        DVec3::new(
                            leg_states[ci].swing_target.x,
                            active_support_y + sc.rest_sole_offset_y,
                            leg_states[ci].swing_target.z,
                        )
                    } else if leg_states[ci].planted {
                        DVec3::new(
                            leg_states[ci].planted_world.x,
                            active_support_y + sc.rest_sole_offset_y,
                            leg_states[ci].planted_world.z,
                        )
                    } else {
                        let s = (leg_states[ci].swing_elapsed / leg_states[ci].swing_dur.max(dt)).clamp(0.0, 1.0);
                        let ss = smoothstep(0.0, 1.0, s);
                        let p_h = leg_states[ci].swing_start.lerp(leg_states[ci].swing_target, ss);
                        DVec3::new(
                            p_h.x,
                            active_support_y + sc.rest_sole_offset_y + step_lift_h * (s * PI).sin(),
                            p_h.z,
                        )
                    };

                    let j0 = sc.members[0];
                    let p0 = parent_idx[j0].unwrap_or(0);
                    let hip_w = w_pos[p0] + w_rot[p0] * (rest_pos[j0] - rest_pos[p0]);
                    let d_local = w_rot[p0].conjugate() * (desired_sole_w - hip_w);
                    if sc.members.len() >= 3 {
                        let j1 = sc.members[1];
                        let u_rest = rest_pos[j1] - rest_pos[j0];
                        let v_rest = rest_pos[sc.sole_j] - rest_pos[j1];
                        let (q0, q1, _err) = solve_two_bone_ik_local(
                            u_rest,
                            v_rest,
                            d_local,
                            sc.pole_pref_local,
                            1.32, // ~75 deg hip safety cap
                            1.65, // ~95 deg knee safety cap
                        );
                        locals_q[j0] = q0;
                        locals_q[j1] = q1;
                        for &extra_j in &sc.members[2..] {
                            locals_q[extra_j] = DQuat::IDENTITY;
                        }
                    } else if sc.members.len() == 2 {
                        let u_rest = rest_pos[sc.sole_j] - rest_pos[j0];
                        let q0 = clamp_quat_angle(
                            safe_rotation_arc(u_rest.normalize_or(DVec3::NEG_Y), d_local.normalize_or(DVec3::NEG_Y), sc.pole_pref_local),
                            1.25,
                        );
                        locals_q[j0] = q0;
                    }
                }
            } else if has_ground_support && is_airborne {
                // Orientation-independent airborne leg tuck via 2-bone IK along each limb's true
                // anatomical plane (`pole_pref_local`), avoiding axial twist on splayed/oblique legs!
                let tuck_frac = (0.14 * crouch + 0.05).clamp(0.0, 0.24);
                for sc in &support_chains {
                    let j0 = sc.members[0];
                    if sc.members.len() >= 3 {
                        let j1 = sc.members[1];
                        let u_rest = rest_pos[j1] - rest_pos[j0];
                        let v_rest = rest_pos[sc.sole_j] - rest_pos[j1];
                        let rest_chord = u_rest + v_rest;
                        let lift_y = (0.12 * sc.leg_len * (crouch + 0.25)).min(0.16 * sc.leg_len);
                        let d_local = rest_chord * (1.0 - tuck_frac) + DVec3::new(0.0, lift_y, 0.0);
                        let (q0, q1, _) = solve_two_bone_ik_local(
                            u_rest,
                            v_rest,
                            d_local,
                            sc.pole_pref_local,
                            0.75,
                            0.95,
                        );
                        locals_q[j0] = q0;
                        locals_q[j1] = q1;
                        for &extra_j in &sc.members[2..] {
                            locals_q[extra_j] = DQuat::IDENTITY;
                        }
                    }
                }
            }

            // --- Stage 2d: Exact 2-Bone Reach / Tap Effector IK ---
            if let (Some(ref rc), Some(tgt_w)) = (&active_reach_chain, reach_target_world_resolved) {
                if reach_blend > 0.01 {
                    let j0 = rc.members[0];
                    let p0 = parent_idx[j0].unwrap_or(0);
                    let sh_w = w_pos[p0] + w_rot[p0] * (rest_pos[j0] - rest_pos[p0]);
                    let desired_tip_w = tgt_w + reach_strike_offset;
                    let d_local = w_rot[p0].conjugate() * (desired_tip_w - sh_w);
                    if rc.members.len() >= 3 {
                        let j1 = rc.members[1];
                        let u_rest = rest_pos[j1] - rest_pos[j0];
                        let v_rest = rest_pos[rc.sole_j] - rest_pos[j1];
                        let (q0_ik, q1_ik, _) = solve_two_bone_ik_local(
                            u_rest,
                            v_rest,
                            d_local,
                            rc.pole_pref_local,
                            1.48,
                            1.75,
                        );
                        locals_q[j0] = locals_q[j0].slerp(q0_ik, reach_blend).normalize();
                        locals_q[j1] = locals_q[j1].slerp(q1_ik, reach_blend).normalize();
                    } else if rc.members.len() == 2 {
                        let u_rest = rest_pos[rc.sole_j] - rest_pos[j0];
                        let q0_ik = clamp_quat_angle(
                            safe_rotation_arc(u_rest.normalize_or(DVec3::Z), d_local.normalize_or(DVec3::Z), rc.pole_pref_local),
                            1.40,
                        );
                        locals_q[j0] = locals_q[j0].slerp(q0_ik, reach_blend).normalize();
                    }
                }
            }

            // --- Stage 2e: Hemisphere Continuity, Rounding & Final Exact World FK Audit ---
            let mut locals_out: Vec<[f64; 4]> = Vec::with_capacity(nj);
            for j in 0..nj {
                let mut q = locals_q[j].normalize();
                if q.dot(prev_quats[j]) < 0.0 {
                    q = -q;
                }
                if q.dot(prev_quats[j]) < -1e-6 {
                    quat_flips += 1;
                }
                let ang_deg = (2.0 * q.w.abs().min(1.0).acos()).to_degrees();
                if ang_deg > max_joint_angle_per_j[j] {
                    max_joint_angle_per_j[j] = ang_deg;
                }
                let rounded = quat_to_rounded_array(q);
                let norm = (rounded[0] * rounded[0]
                    + rounded[1] * rounded[1]
                    + rounded[2] * rounded[2]
                    + rounded[3] * rounded[3])
                    .sqrt();
                max_quat_norm_err = max_quat_norm_err.max((norm - 1.0).abs());
                let q_final = DQuat::from_array(rounded).normalize();
                prev_quats[j] = q_final;
                locals_q[j] = q_final;
                locals_out.push(rounded);
            }

            // Recompute exact final world FK using the EXACT emitted rounded quaternions!
            compute_world_fk(&topo_order, &parent_idx, &rest_pos, root_pos, &locals_q, &mut w_pos, &mut w_rot);

            // Track reach/tap peak accuracy and exact peak frame on emitted poses!
            if let (Some(ref rc), Some(tgt_w)) = (&active_reach_chain, reach_target_world_resolved) {
                if reach_blend > 0.70 {
                    let tip_w = w_pos[rc.sole_j];
                    let err = (tip_w - tgt_w).length();
                    if err < reach_best_err {
                        reach_best_err = err;
                        reach_peak_frame = Some(global_frame);
                    }
                }
            }

            // Measure exact planted sole slip, drift & height error IN THE MOVING SUPPORT'S FRAME!
            let mut frame_soles = Vec::with_capacity(support_chains.len());
            for (ci, sc) in support_chains.iter().enumerate() {
                let sole_w = w_pos[sc.sole_j];
                let released_for_action = frame_released_entry == Some(sc.entry);
                let planted = leg_states[ci].planted && !is_airborne && !released_for_action;
                if planted {
                    let sole_rel = sole_w - support_delta;
                    let anchor_rel = leg_states[ci].win_start_world - leg_states[ci].win_start_support_delta;
                    let drift_xz = DVec3::new(sole_rel.x - anchor_rel.x, 0.0, sole_rel.z - anchor_rel.z).length();
                    let h_err = (sole_w.y - (active_support_y + sc.rest_sole_offset_y)).abs();
                    if let Some(prev_rel) = leg_states[ci].win_prev_sole_rel {
                        let slip_mps = DVec3::new(sole_rel.x - prev_rel.x, 0.0, sole_rel.z - prev_rel.z).length() / dt;
                        leg_states[ci].win_max_slip_mps = leg_states[ci].win_max_slip_mps.max(slip_mps);
                    }
                    leg_states[ci].win_prev_sole_rel = Some(sole_rel);
                    leg_states[ci].win_max_drift_m = leg_states[ci].win_max_drift_m.max(drift_xz);
                    leg_states[ci].win_max_height_err_m = leg_states[ci].win_max_height_err_m.max(h_err);
                }
                frame_soles.push(json!({
                    "sole_joint_index": sc.sole_j,
                    "world": round_vec3(sole_w, 6),
                    "planted": planted,
                    "released_for_action": released_for_action,
                    "support_height_m": round_dp(active_support_y, 6),
                }));
            }
            sole_samples_json.push(Value::Array(frame_soles));

            if is_airborne {
                airborne_samples.push(global_frame);
            }

            // Emit pin tracks for this frame
            for (pi, (_, ji, _, off, attach_b, release_b, wr)) in resolved_pins.iter().enumerate() {
                let attached = bi >= *attach_b && release_b.is_none_or(|rb| bi < rb);
                let (p_w, r_w) = if attached {
                    (w_pos[*ji] + w_rot[*ji] * *off, w_rot[*ji])
                } else {
                    (wr.unwrap_or(rest_pos[*ji] + *off), DQuat::IDENTITY)
                };
                pin_samples_by_pin[pi].push(json!({
                    "position": round_vec3(p_w, 6),
                    "rotation": quat_to_rounded_array(r_w),
                    "attached": attached,
                }));
            }

            let base_y_delta = active_support_y - ground_y;
            let cur_sole_lift = if beat.kind == "jump" && is_airborne {
                (root_pos.y - base_y_delta.max(jump_land_y_delta)).max(0.02)
            } else if beat.kind == "glide" {
                (root_pos.y - base_y_delta).max(0.0)
            } else {
                glide_release = previous_lift * (1.0 - smoothstep(0.0, 0.22, u));
                glide_release
            };
            if beat.kind == "glide" {
                glide_release = cur_sole_lift;
            }

            poses_json.push(json!({
                "sole_lift_m": round_dp(cur_sole_lift, 6),
                "airborne": is_airborne,
                "support_height_m": round_dp(active_support_y, 6),
                "support_delta": round_vec3(support_delta, 6),
                "support_velocity_mps": round_vec3(cur_surf_vel, 6),
                "root": round_vec3(root_pos, 6),
                "local": locals_out,
            }));
        }

        // Record released support leg action window if a ground support leg lifted for `tap`/`reach`/`wave`
        let beat_released_entry = reach_used_support_leg_entry.or(wave_used_support_leg_entry);
        if let (Some(rel_entry), Some(s_f), Some(e_f)) =
            (beat_released_entry, beat_release_start_frame, beat_release_end_frame)
        {
            if let Some(sc) = support_chains.iter().find(|sc| sc.entry == rel_entry) {
                released_support_windows_json.push(json!({
                    "beat_index": bi,
                    "kind": beat.kind,
                    "chain_id": sc.chain_id,
                    "joint_indices": sc.members,
                    "sole_joint_index": sc.sole_j,
                    "start_frame": s_f,
                    "end_frame": e_f,
                }));
            }
        }

        // Record beat target & gaze diagnostics (including exact peak `frame`, effector `joint_index`,
        // and explicit released-support-chain handoff fields for host engine ground clamping!)
        let beat_mid_frame = global_frame.saturating_sub(beat.frames / 2);
        if let Some(err_deg) = beat_peak_gaze_err {
            max_gaze_error_deg = max_gaze_error_deg.max(err_deg);
        }
        let is_released_reach = matches!(beat.kind.as_str(), "tap" | "reach")
            && reach_used_support_leg_entry.is_some()
            && beat_release_start_frame.is_some();
        if let Some(tw) = beat_target_world {
            let (reachable, err_m, reason, peak_frame, eff_joint, chain_id) = match beat.kind.as_str() {
                "tap" | "reach" => (
                    reach_is_reachable,
                    if reach_best_err.is_finite() { reach_best_err } else { 0.0 },
                    if reach_is_reachable { None } else { Some("target_out_of_reach") },
                    reach_peak_frame.unwrap_or(beat_mid_frame),
                    active_reach_chain.as_ref().map(|rc| rc.sole_j).unwrap_or(0),
                    active_reach_chain.as_ref().map(|rc| rc.chain_id.clone()),
                ),
                "jump" => (
                    jump_reachable,
                    jump_target_err,
                    if jump_reachable { None } else { Some("jump_target_unreachable") },
                    jump_land_frame.unwrap_or(global_frame),
                    0usize,
                    None,
                ),
                "look" => {
                    let g_ok = beat_peak_gaze_err.is_none_or(|e| e <= 12.0);
                    (
                        g_ok,
                        0.0,
                        if g_ok { None } else { Some("gaze_angle_clamped") },
                        look_peak_frame.unwrap_or(beat_mid_frame),
                        head_joint_idx.unwrap_or(0),
                        None,
                    )
                }
                _ => (true, 0.0, None, beat_mid_frame, 0usize, None),
            };
            target_checks_json.push(json!({
                "beat_index": bi,
                "kind": beat.kind,
                "frame": peak_frame,
                "joint_index": eff_joint,
                "chain_id": chain_id,
                "released_support_chain": is_released_reach,
                "release_start_frame": if is_released_reach { beat_release_start_frame } else { None },
                "release_end_frame": if is_released_reach { beat_release_end_frame } else { None },
                "target_world": round_vec3(tw, 6),
                "reachable": reachable,
                "error_m": round_dp(err_m, 5),
                "gaze_error_deg": beat_peak_gaze_err.map(|e| round_dp(e, 3)),
                "reason": reason,
            }));
        } else if let Some(gw) = beat_gaze_world {
            let g_ok = beat_peak_gaze_err.is_none_or(|e| e <= 12.0);
            target_checks_json.push(json!({
                "beat_index": bi,
                "kind": beat.kind,
                "frame": look_peak_frame.unwrap_or(beat_mid_frame),
                "joint_index": head_joint_idx.unwrap_or(0),
                "chain_id": Value::Null,
                "released_support_chain": false,
                "release_start_frame": Value::Null,
                "release_end_frame": Value::Null,
                "target_world": round_vec3(gw, 6),
                "reachable": g_ok,
                "error_m": 0.0,
                "gaze_error_deg": beat_peak_gaze_err.map(|e| round_dp(e, 3)),
                "reason": if g_ok { Value::Null } else { json!("gaze_angle_clamped") },
            }));
        }
    }

    // Close all open stance windows at total_frames
    for (ci, sc) in support_chains.iter().enumerate() {
        close_stance_window(total_frames, sc, &mut leg_states[ci], &mut completed_windows);
    }

    let max_stance_slip_mps = completed_windows
        .iter()
        .map(|w| w.max_slip_mps)
        .fold(0.0f64, f64::max);
    let max_stance_drift_m = completed_windows
        .iter()
        .map(|w| w.max_drift_m)
        .fold(0.0f64, f64::max);
    let max_support_height_err_m = completed_windows
        .iter()
        .map(|w| w.max_height_err_m)
        .fold(0.0f64, f64::max);

    let active_joint_count = (1..nj)
        .filter(|&j| max_joint_angle_per_j[j] > 3.0)
        .count();
    let max_joint_angle_deg = max_joint_angle_per_j
        .iter()
        .skip(1)
        .copied()
        .fold(0.0f64, f64::max);
    let prefix_digest = sha256_canonical(&Value::Array(poses_json.clone()));

    let support_chains_json: Vec<Value> = support_chains
        .iter()
        .map(|sc| {
            json!({
                "chain_id": sc.chain_id,
                "joint_indices": sc.members,
                "sole_joint_index": sc.sole_j,
                "rest_sole_offset_y_m": round_dp(sc.rest_sole_offset_y, 6),
            })
        })
        .collect();

    let stance_windows_json: Vec<Value> = completed_windows
        .iter()
        .map(|w| {
            json!({
                "chain_id": w.chain_id,
                "sole_joint_index": w.sole_joint_index,
                "joint_indices": w.joint_indices,
                "start_frame": w.start_frame,
                "end_frame": w.end_frame,
                "support_height_m": round_dp(w.support_height_m, 6),
                "support_velocity_mps": round_vec3(w.support_velocity_mps, 6),
                "planted_sole_world_start": round_vec3(w.planted_sole_world_start, 6),
                "max_slip_mps": round_dp(w.max_slip_mps, 6),
                "max_drift_m": round_dp(w.max_drift_m, 6),
                "max_height_err_m": round_dp(w.max_height_err_m, 6),
            })
        })
        .collect();

    let mut out = json!({
        "schema": ORGANIC_PERFORM_SCHEMA,
        "status": "ok",
        "fps": round_dp(fps, 4),
        "variant": vprof.name,
        "poses": poses_json,
        "contacts": {
            "support_chains": support_chains_json,
            "airborne_samples": airborne_samples,
            "stance_windows": stance_windows_json,
            "released_support_windows": released_support_windows_json,
            "sole_samples": sole_samples_json,
        },
        "diagnostics": {
            "pose_count": total_frames + 1,
            "total_frames": total_frames,
            "duration_s": round_dp((total_frames as f64) * dt, 6),
            "joint_count": nj,
            "active_joint_count": active_joint_count,
            "max_joint_angle_deg": round_dp(max_joint_angle_deg, 3),
            "quat_flips": quat_flips,
            "max_quat_norm_err": round_dp(max_quat_norm_err, 8),
            "min_root_y_delta": round_dp(min_root_y_delta, 6),
            "max_root_y_delta": round_dp(max_root_y_delta, 6),
            "peak_root_y_frame": peak_root_y_frame,
            "peak_root_y_time_s": round_dp((peak_root_y_frame as f64) * dt, 6),
            "total_travel_m": round_dp(total_travel_m, 5),
            "max_stance_slip_mps": round_dp(max_stance_slip_mps, 6),
            "max_stance_drift_m": round_dp(max_stance_drift_m, 6),
            "max_support_height_err_m": round_dp(max_support_height_err_m, 6),
            "max_gaze_error_deg": round_dp(max_gaze_error_deg, 3),
            "contact_window_count": completed_windows.len(),
            "airborne_sample_count": airborne_samples.len(),
            "target_checks": target_checks_json,
            "unreachable_beats": unreachable_beats_json,
            "prefix_digest": prefix_digest,
            "capabilities": {
                "locomotion_mode": locomotion_mode,
                "support_chain_count": support_chains.len(),
                "reach_arm_count": reach_arm_entries.len(),
                "wing_fin_chain_count": wing_entries.len(),
                "tail_chain_count": tail_entries.len(),
                "secondary_chain_count": secondary_entries.len(),
                "has_confident_head": has_confident_head,
                "ambiguous_branch_count": ambiguous_entries.len(),
            },
        },
    });

    if !resolved_pins.is_empty() {
        let pin_tracks: Vec<Value> = resolved_pins
            .iter()
            .enumerate()
            .map(|(pi, (pid, _, jid, _, _, _, _))| {
                json!({
                    "id": pid,
                    "joint_id": jid,
                    "samples": pin_samples_by_pin[pi],
                })
            })
            .collect();
        out["pin_tracks"] = Value::Array(pin_tracks);
    }

    Ok(out)
}

// Tall head ornaments must not turn a hanging hand into a support. Limit the
// height estimate using hip height, retaining a lower bound for low roots.
// The app places its reach target using the same support band in marks.mjs.
fn support_band(floor: f64, lowest_tip: f64, root_y: f64, height: f64) -> f64 {
    let body = height.min(2.5 * (root_y - floor).max(0.25 * height));
    (lowest_tip + 0.16 * body).max(floor + 0.22 * body)
}

#[cfg(test)]
mod stance_tests {
    use super::support_band;

    #[test]
    fn overhead_features_do_not_plant_hands() {
        for scale in [0.01, 1., 12.] {
            let floor = -2.0;
            let band = support_band(floor, floor + 0.02 * scale, floor + 0.60 * scale, 2.2 * scale);
            assert!(band < floor + 0.4 * scale);
            assert!(band > floor + 0.15 * scale);
        }
        // Forepaws on a short animal and an elevated contact with a raised toe.
        assert_eq!(support_band(0., 0.01, 0.51, 1.), 0.22);
        assert!(support_band(0., 0.12, 0.46, 1.) > 0.27);
    }
}
