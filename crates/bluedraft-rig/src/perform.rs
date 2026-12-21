//! Wave 5.0 / 5.1 Beat Compiler, Arbitrary-Oblique-Axis DLS IK, N-Leg Gait, Wheel Roll,
//! Gaze Aiming, Mechanical Interlocks, Secondary Springs, Lock Enforcement, and Independent Verifier.

use crate::crypto::sha256_canonical;
use crate::discover::{discover_capabilities, local_delta_axis_angle, DiscoveredCapabilities};
use crate::types::{
    align_hemisphere, quat_angle_deg, round_dp, round_quat, round_vec3, sample_parent_motion,
    BeatInput, ClearancePairInput, CompiledRig, JointKind, LocalTrs, LockInput, ParentKeyInput,
    PreviousTakeInput, RigInput, TrackOutput, RIG_PERFORM_SCHEMA,
};
use glam::{DMat3, DQuat, DVec2, DVec3};
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy)]
struct StyleProfile {
    id: &'static str,
    label: &'static str,
    style: &'static str,
    lean_gain: f64,
    step_height_frac: f64,
    hesitate_recoil_scale: f64,
    secondary_damping_scale: f64,
    bounce_scale: f64,
}

const STYLES: [StyleProfile; 2] = [
    StyleProfile {
        id: "take_measured",
        label: "Measured & deliberate",
        style: "measured",
        lean_gain: 0.05,
        step_height_frac: 0.20,
        hesitate_recoil_scale: 0.75,
        secondary_damping_scale: 1.15,
        bounce_scale: 0.75,
    },
    StyleProfile {
        id: "take_alert",
        label: "Alert & reactive",
        style: "alert",
        lean_gain: 0.11,
        step_height_frac: 0.30,
        hesitate_recoil_scale: 1.25,
        secondary_damping_scale: 0.78,
        bounce_scale: 1.15,
    },
];

#[inline]
fn quintic(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn smoothstep(u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn eval_ease(u: f64, ease: Option<&str>) -> f64 {
    let t = u.clamp(0.0, 1.0);
    match ease.unwrap_or("quintic") {
        "linear" => t,
        "smooth" | "smoothstep" => smoothstep(t),
        "accelerate" => t * t,
        "decelerate" => 1.0 - (1.0 - t) * (1.0 - t),
        _ => quintic(t),
    }
}

fn build_time_grid(
    duration_s: f64,
    fps: f64,
    extra: &[f64],
    beats: &[BeatInput],
    locks: &[LockInput],
) -> Vec<f64> {
    // 1. Collect explicit authoring timestamps (0, duration_s, sample_times, beat & lock boundaries)
    //    using raw f64 values without 6-dp pre-rounding, so exact fractions like 73/48, 107/48, 128/48
    //    never collide after rounding or emit duplicate glTF f32 accessor keys!
    let mut explicit = Vec::new();
    explicit.push(0.0);
    explicit.push(duration_s);
    for &t in extra {
        if t.is_finite() && t >= 0.0 && t <= duration_s {
            explicit.push(t);
        }
    }
    for b in beats {
        if b.start_s.is_finite() && b.start_s >= 0.0 && b.start_s <= duration_s {
            explicit.push(b.start_s);
        }
        if b.end_s.is_finite() && b.end_s >= 0.0 && b.end_s <= duration_s {
            explicit.push(b.end_s);
        }
    }
    for l in locks {
        if let Some(s) = l.start_s.filter(|v| v.is_finite() && *v >= 0.0 && *v <= duration_s) {
            explicit.push(s);
        }
        if let Some(e) = l.end_s.filter(|v| v.is_finite() && *v >= 0.0 && *v <= duration_s) {
            explicit.push(e);
        }
    }
    explicit.sort_by(f64::total_cmp);
    let mut dedup_explicit: Vec<f64> = Vec::with_capacity(explicit.len());
    for t in explicit {
        let distinct = dedup_explicit
            .last()
            .is_none_or(|&prev| (t - prev) > 1e-6 && (t as f32) > (prev as f32));
        if distinct {
            dedup_explicit.push(t);
        }
    }

    // 2. Add uniform fps samples only when strictly separated (in both f64 and glTF f32) from explicit keys.
    let mut combined = dedup_explicit.clone();
    let steps = (duration_s * fps).round().max(2.0) as usize;
    for i in 0..=steps {
        let t = (i as f64 / fps).min(duration_s);
        let collides = dedup_explicit
            .iter()
            .any(|&e| (t - e).abs() <= 1e-6 || (t as f32) == (e as f32));
        if !collides {
            combined.push(t);
        }
    }
    combined.sort_by(f64::total_cmp);
    let mut out: Vec<f64> = Vec::with_capacity(combined.len());
    for t in combined {
        let distinct = out
            .last()
            .is_none_or(|&prev| (t - prev) > 1e-6 && (t as f32) > (prev as f32));
        if distinct {
            out.push(t);
        }
    }
    out
}

/// Evaluate previous take tracks at exact time `t` via linear/slerp interpolation.
fn sample_previous_take(prev: &PreviousTakeInput, node_id: &str, t: f64, rest: LocalTrs) -> LocalTrs {
    let mut out = rest;
    for tr in &prev.tracks {
        if tr.node != node_id || tr.times.is_empty() || tr.times.len() != tr.values.len() {
            continue;
        }
        let val = interpolate_track_value(&tr.times, &tr.values, t, tr.path == "rotation");
        match tr.path.as_str() {
            "translation" if val.len() == 3 => out.t = DVec3::new(val[0], val[1], val[2]),
            "rotation" if val.len() == 4 => {
                out.r = DQuat::from_xyzw(val[0], val[1], val[2], val[3]).normalize();
            }
            "scale" if val.len() == 3 => out.s = DVec3::new(val[0], val[1], val[2]),
            _ => {}
        }
    }
    out
}

fn interpolate_track_value(times: &[f64], values: &[Vec<f64>], t: f64, is_quat: bool) -> Vec<f64> {
    if times.len() == 1 || t <= times[0] {
        return values[0].clone();
    }
    if t >= *times.last().unwrap() {
        return values.last().unwrap().clone();
    }
    for i in 0..(times.len() - 1) {
        if t >= times[i] && t <= times[i + 1] {
            let dt = (times[i + 1] - times[i]).max(1e-12);
            let u = ((t - times[i]) / dt).clamp(0.0, 1.0);
            if is_quat && values[i].len() == 4 && values[i + 1].len() == 4 {
                let q0 = DQuat::from_xyzw(values[i][0], values[i][1], values[i][2], values[i][3]).normalize();
                let mut q1 = DQuat::from_xyzw(values[i + 1][0], values[i + 1][1], values[i + 1][2], values[i + 1][3]).normalize();
                if q0.dot(q1) < 0.0 {
                    q1 = -q1;
                }
                let q = q0.slerp(q1, u).normalize();
                return vec![q.x, q.y, q.z, q.w];
            }
            return values[i]
                .iter()
                .zip(values[i + 1].iter())
                .map(|(&a, &b)| a + (b - a) * u)
                .collect();
        }
    }
    values.last().unwrap().clone()
}

/// Root trajectory planner: computes world-relative root horizontal displacement, yaw heading,
/// vertical bounce/settle, chassis pitch, and gaze target for every timestamp.
struct RootSample {
    pos_delta: DVec3,
    yaw_rad: f64,
    pitch_rad: f64,
    arc_dist: f64,
    speed_fwd: f64,
    yaw_rate: f64,
    accel_fwd: f64,
    gaze_target: Option<DVec3>,
    gaze_weight: f64,
    moving: bool,
}

/// True if any wheel has a non-fixed suspension joint between `caps.root_idx` and the wheel node.
fn has_wheel_suspension(rig: &CompiledRig, caps: &DiscoveredCapabilities) -> bool {
    for w in &caps.wheels {
        let mut cur = rig.parent_idx[w.node_idx];
        while let Some(p) = cur {
            if p == caps.root_idx {
                break;
            }
            if let Some(ref j) = rig.nodes[p].joint {
                if matches!(
                    j.kind,
                    JointKind::Slide | JointKind::Hinge | JointKind::Ball | JointKind::Oscillate | JointKind::PopPivot
                ) {
                    return true;
                }
            }
            cur = rig.parent_idx[p];
        }
    }
    false
}

/// Minimum world Y across actual mesh-local vertices on a leg tip (or its rigid non-skin children).
fn chain_sole_min_world_y(rig: &CompiledRig, tip_idx: usize, world: &[LocalTrs]) -> Option<f64> {
    let mut min_y = f64::INFINITY;
    let mut found = false;
    let pts = rig.node_local_points(tip_idx);
    if !pts.is_empty() {
        let tf = world[tip_idx];
        for p in pts {
            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                let wy = tf.transform_point(DVec3::from_array(*p)).y;
                min_y = min_y.min(wy);
                found = true;
            }
        }
    } else {
        for &ch in &rig.children[tip_idx] {
            if rig.nodes[ch].skin.is_some() {
                continue;
            }
            let cpts = rig.node_local_points(ch);
            if !cpts.is_empty() {
                let tf = world[ch];
                for p in cpts {
                    if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                        let wy = tf.transform_point(DVec3::from_array(*p)).y;
                        min_y = min_y.min(wy);
                        found = true;
                    }
                }
            }
        }
    }
    if found && min_y.is_finite() {
        Some(min_y)
    } else {
        None
    }
}

fn plan_root_trajectory(
    rig: &CompiledRig,
    caps: &DiscoveredCapabilities,
    beats: &[BeatInput],
    times: &[f64],
    style: StyleProfile,
    root_motion_in_clip: bool,
) -> Vec<RootSample> {
    let root_rest_w = rig.rest_world[caps.root_idx].t;
    let nf = times.len();
    let mut pos_xz = vec![DVec3::ZERO; nf];
    let mut yaw = vec![0.0f64; nf];
    let mut gaze_targets: Vec<Option<DVec3>> = vec![None; nf];
    let mut gaze_weights: Vec<f64> = vec![0.0; nf];
    let mut beat_kinds: Vec<String> = vec!["hold".to_string(); nf];
    let mut beat_env: Vec<f64> = vec![0.0; nf];

    // Sort beats by start_s for deterministic sequential state
    let mut ordered_beats: Vec<&BeatInput> = beats.iter().collect();
    ordered_beats.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));

    // Precompute waypoint (pos_delta, yaw) at start & end of each beat
    struct BeatSegment<'a> {
        b: &'a BeatInput,
        p0: DVec3,
        p1: DVec3,
        yaw0: f64,
        yaw1: f64,
        recoil_dir: DVec3,
        recoil_amp: f64,
    }
    let mut segs: Vec<BeatSegment> = Vec::with_capacity(ordered_beats.len());
    let mut cur_p = DVec3::ZERO;
    let mut cur_yaw = 0.0f64;

    for b in ordered_beats {
        let dir_fwd = DQuat::from_rotation_y(cur_yaw) * rig.facing;
        let intensity = b.intensity.unwrap_or(1.0).clamp(0.1, 2.5);
        let (p1, yaw1, recoil_dir, recoil_amp) = match b.kind.as_str() {
            "approach" => {
                if let Some(tgt) = b.target {
                    let t_w = DVec3::from_array(tgt);
                    let cur_w = root_rest_w + cur_p;
                    let delta_xz = DVec3::new(t_w.x - cur_w.x, 0.0, t_w.z - cur_w.z);
                    let dist = delta_xz.length();
                    let stop_gap = (0.35 * rig.rig_height).clamp(0.15, 0.55);
                    let travel = b
                        .distance_m
                        .unwrap_or_else(|| (dist - stop_gap).max(0.0));
                    if dist > 1e-4 {
                        let d_unit = delta_xz / dist;
                        let target_yaw = d_unit.x.atan2(d_unit.z) - rig.facing.x.atan2(rig.facing.z);
                        (cur_p + d_unit * travel, wrap_pi(target_yaw), DVec3::ZERO, 0.0)
                    } else {
                        (cur_p, cur_yaw, DVec3::ZERO, 0.0)
                    }
                } else {
                    let dist = b.distance_m.unwrap_or(0.8);
                    let next_yaw = b
                        .heading_deg
                        .map(|h| h.to_radians())
                        .unwrap_or(cur_yaw);
                    let d = DQuat::from_rotation_y(next_yaw) * rig.facing;
                    (cur_p + d * dist, next_yaw, DVec3::ZERO, 0.0)
                }
            }
            "retreat" => {
                let dist = b.distance_m.unwrap_or(0.55) * (0.9 + 0.15 * style.hesitate_recoil_scale);
                (cur_p - dir_fwd * dist, cur_yaw, DVec3::ZERO, 0.0)
            }
            "hesitate_recoil" => {
                let amp = b.distance_m.unwrap_or(0.07 * rig.rig_height.clamp(0.3, 1.8))
                    * style.hesitate_recoil_scale
                    * intensity;
                (cur_p - dir_fwd * (amp * 0.45), cur_yaw, -dir_fwd, amp)
            }
            "pause_notice" | "orient_gaze" => {
                let next_yaw = if let Some(tgt) = b.target {
                    let t_w = DVec3::from_array(tgt);
                    let cur_w = root_rest_w + cur_p;
                    let d = DVec3::new(t_w.x - cur_w.x, 0.0, t_w.z - cur_w.z);
                    if d.length_squared() > 1e-6 {
                        wrap_pi(d.x.atan2(d.z) - rig.facing.x.atan2(rig.facing.z))
                    } else {
                        cur_yaw
                    }
                } else if let Some(h) = b.heading_deg {
                    wrap_pi(h.to_radians())
                } else {
                    cur_yaw
                };
                // Slight orient turn toward target (body turns 50% of offset, head/gaze does the rest!)
                let body_yaw = cur_yaw + 0.5 * wrap_pi(next_yaw - cur_yaw);
                (cur_p, body_yaw, DVec3::ZERO, 0.0)
            }
            _ => (cur_p, cur_yaw, DVec3::ZERO, 0.0),
        };
        segs.push(BeatSegment {
            b,
            p0: cur_p,
            p1,
            yaw0: cur_yaw,
            yaw1,
            recoil_dir,
            recoil_amp,
        });
        cur_p = p1;
        cur_yaw = yaw1;
    }

    // Evaluate root horizontal pose & gaze at every sample time
    for (fi, &t) in times.iter().enumerate() {
        let mut p = DVec3::ZERO;
        let mut y_ang = 0.0;
        let mut bk = "hold";
        let mut g_tgt: Option<DVec3> = None;
        let mut g_wt = 0.0f64;
        let mut b_env = 0.0f64;

        for seg in &segs {
            if t < seg.b.start_s {
                // Strictly causal beat boundary: never peek backward across a future beat's start_s
                // so revising later beats leaves every earlier timestamp bit-for-bit invariant!
                break;
            }
            if t >= seg.b.end_s {
                p = seg.p1;
                y_ang = seg.yaw1;
                if let Some(gt) = seg.b.target {
                    g_tgt = Some(DVec3::from_array(gt));
                    g_wt = 1.0;
                }
                continue;
            }
            // Inside active segment [start_s, end_s]
            let dur = (seg.b.end_s - seg.b.start_s).max(1e-6);
            let u = ((t - seg.b.start_s) / dur).clamp(0.0, 1.0);
            let e = eval_ease(u, seg.b.ease.as_deref());
            bk = seg.b.kind.as_str();
            // Smooth onset/offset envelope: 0.0 at exact boundary `t == start_s` so changing a later
            // beat's kind or target at `start_s` leaves `t <= start_s` bit-for-bit invariant and snap-free!
            let ramp_in = smoothstep((u / 0.15).min(1.0));
            let ramp_out = smoothstep(((1.0 - u) / 0.15).min(1.0));
            b_env = ramp_in * ramp_out;
            if let Some(gt) = seg.b.target {
                let new_gt = DVec3::from_array(gt);
                let ramp_s = (0.14_f64).min(dur * 0.5).max(1e-4);
                let u_g = ((t - seg.b.start_s) / ramp_s).clamp(0.0, 1.0);
                match g_tgt {
                    Some(prev_gt) if u_g < 1.0 => {
                        g_tgt = Some(prev_gt.lerp(new_gt, smoothstep(u_g)));
                        g_wt = 1.0;
                    }
                    Some(_) => {
                        g_tgt = Some(new_gt);
                        g_wt = 1.0;
                    }
                    None => {
                        if u_g > 1e-9 {
                            g_tgt = Some(new_gt);
                            g_wt = smoothstep(u_g);
                        }
                    }
                }
            }
            if bk == "hesitate_recoil" {
                // Crisp pull-back peak at u=0.42 then partial settle
                let pulse = (PI * u.powf(0.85)).sin().powi(2);
                p = seg.p0.lerp(seg.p1, e) + seg.recoil_dir * (seg.recoil_amp * 0.55 * pulse);
                y_ang = seg.yaw0 + wrap_pi(seg.yaw1 - seg.yaw0) * e;
            } else {
                p = seg.p0.lerp(seg.p1, e);
                y_ang = seg.yaw0 + wrap_pi(seg.yaw1 - seg.yaw0) * e;
            }
            break;
        }
        pos_xz[fi] = if root_motion_in_clip { p } else { DVec3::ZERO };
        yaw[fi] = y_ang;
        gaze_targets[fi] = g_tgt;
        gaze_weights[fi] = g_wt;
        beat_kinds[fi] = bk.to_string();
        beat_env[fi] = b_env;
    }

    // Compute signed forward speed, arc distance, yaw rate, longitudinal acceleration, and pitch settle
    let mut out = Vec::with_capacity(nf);
    let mut arc = 0.0f64;
    let mut speeds = vec![0.0f64; nf];
    let mut yaw_rates = vec![0.0f64; nf];

    let is_legged = !caps.support_chains.is_empty();
    let rigid_wheels_no_suspension =
        !caps.wheels.is_empty() && !is_legged && !has_wheel_suspension(rig, caps);
    let (walk_crouch_m, max_legged_pitch_rad) = legged_walk_crouch_and_pitch(caps);

    for i in 0..nf {
        if i > 0 {
            let dt = (times[i] - times[i - 1]).max(1e-6);
            let dp = pos_xz[i] - pos_xz[i - 1];
            let fwd = DQuat::from_rotation_y(yaw[i]) * rig.facing;
            speeds[i] = dp.dot(fwd) / dt;
            yaw_rates[i] = wrap_pi(yaw[i] - yaw[i - 1]) / dt;
            arc += dp.length();
        }
        let accel = if i >= 2 {
            let dt = (times[i] - times[i - 1]).max(1e-6);
            (speeds[i] - speeds[i - 1]) / dt
        } else {
            0.0
        };
        let moving = speeds[i].abs() > 0.015 || yaw_rates[i].abs() > 0.04;
        // Rigid wheeled vehicles without suspension must keep zero chassis pitch & bounce so
        // physical wheel vertices never dip below ground_y!
        let notice_lean = if rigid_wheels_no_suspension {
            0.0
        } else if beat_kinds[i] == "pause_notice" {
            0.045 * style.bounce_scale * beat_env[i]
        } else if beat_kinds[i] == "hesitate_recoil" {
            -0.06 * style.hesitate_recoil_scale * beat_env[i]
        } else {
            0.0
        };
        let pitch_rad = if rigid_wheels_no_suspension {
            0.0
        } else {
            (-accel * 0.025 * style.lean_gain + notice_lean)
                .clamp(-max_legged_pitch_rad, max_legged_pitch_rad)
        };
        let bounce_y = if is_legged {
            let stride = (0.35 * rig.rig_height).clamp(0.18, 0.85);
            let bob = if moving {
                -(2.0 * PI * (arc / stride)).sin().powi(2)
                    * (0.25 * walk_crouch_m * style.bounce_scale)
            } else {
                0.0
            };
            -walk_crouch_m + bob
        } else if rigid_wheels_no_suspension {
            0.0
        } else if beat_kinds[i] == "pause_notice" {
            -0.012 * rig.rig_height * style.bounce_scale * beat_env[i]
        } else {
            0.0
        };
        out.push(RootSample {
            pos_delta: DVec3::new(pos_xz[i].x, bounce_y, pos_xz[i].z),
            yaw_rad: yaw[i],
            pitch_rad,
            arc_dist: arc,
            speed_fwd: speeds[i],
            yaw_rate: yaw_rates[i],
            accel_fwd: accel,
            gaze_target: gaze_targets[i],
            gaze_weight: gaze_weights[i],
            moving,
        });
    }
    out
}

fn wrap_pi(mut a: f64) -> f64 {
    while a > PI {
        a -= 2.0 * PI;
    }
    while a < -PI {
        a += 2.0 * PI;
    }
    a
}

/// World-space Damped Least Squares IK solver respecting exact arbitrary oblique local axes & limits!
/// Operates directly on `locals` for `chain.node_indices` so `node_tip_world(tip_idx)` hits `target_world`.
fn solve_chain_dls_ik(
    rig: &CompiledRig,
    chain_indices: &[usize],
    tip_idx: usize,
    target_world: DVec3,
    locals: &mut [LocalTrs],
    parent_world: LocalTrs,
    locked_nodes: &BTreeSet<usize>,
    iters: usize,
) {
    if chain_indices.is_empty() {
        return;
    }
    // Parameterize each movable joint in the chain:
    // - Explicit Hinge / PopPivot / Spin / Oscillate: 1 scalar angle around declared oblique local axis
    // - Explicit Slide: 1 scalar translation along declared local axis
    // - Ball or None (raw bone): 3-axis incremental local rotation (clamped to swing cone)
    // - Explicit Fixed or locked: 0 DoF
    #[derive(Clone)]
    enum Dof {
        Hinge1 { idx: usize, axis: DVec3, lo: f64, hi: f64, angle: f64 },
        Slide1 { idx: usize, axis: DVec3, lo: f64, hi: f64, dist: f64 },
        Ball3 { idx: usize, max_swing: f64 },
    }
    let mut dofs = Vec::new();
    for &idx in chain_indices {
        if locked_nodes.contains(&idx) {
            continue;
        }
        match rig.nodes[idx].joint.as_ref() {
            Some(j) if j.kind == JointKind::Fixed => {}
            Some(j) if j.kind == JointKind::Slide => {
                let axis = j.axis_unit().unwrap_or(DVec3::Y);
                let (lo, hi) = j.linear_limits_m().unwrap_or((-0.15, 0.15));
                let cur_d = (locals[idx].t - rig.rest_local[idx].t).dot(axis).clamp(lo, hi);
                dofs.push(Dof::Slide1 { idx, axis, lo, hi, dist: cur_d });
            }
            Some(j) if matches!(j.kind, JointKind::Hinge | JointKind::PopPivot | JointKind::Spin | JointKind::Oscillate) => {
                let axis = j.axis_unit().unwrap_or(DVec3::X);
                let (lo, hi) = j.angular_limits_rad().unwrap_or((-1.8, 1.8));
                let cur_a = local_delta_axis_angle(rig.rest_local[idx].r, locals[idx].r, axis).clamp(lo, hi);
                dofs.push(Dof::Hinge1 { idx, axis, lo, hi, angle: cur_a });
            }
            Some(j) if j.kind == JointKind::Ball => {
                let max_sw = j.swing_limit_deg.unwrap_or(80.0).to_radians();
                dofs.push(Dof::Ball3 { idx, max_swing: max_sw });
            }
            None => {
                dofs.push(Dof::Ball3 { idx, max_swing: 78.0f64.to_radians() });
            }
            _ => {}
        }
    }
    if dofs.is_empty() {
        return;
    }

    let mut world = rig.fk_world(locals, parent_world);

    for _ in 0..iters {
        let p_eff = rig.node_tip_world(tip_idx, &world);
        let err = target_world - p_eff;
        let err_sq = err.length_squared();
        if err_sq < 1e-11 {
            break;
        }
        let lambda2 = (1e-5 + 0.02 * err_sq).min(0.004);
        // Build J columns (each column is a DVec3 in world space)
        let mut cols: Vec<DVec3> = Vec::with_capacity(dofs.len() * 3);
        for d in &dofs {
            match *d {
                Dof::Hinge1 { idx, axis, .. } => {
                    let parent_r = rig.parent_idx[idx]
                        .map(|p| world[p].r)
                        .unwrap_or(parent_world.r);
                    // Local rotation applies as `rest_r * from_axis_angle(axis, theta)`, so axis in world = (parent_r * rest_r) * axis!
                    let w_axis = (parent_r * rig.rest_local[idx].r * axis).normalize_or_zero();
                    let r_arm = p_eff - world[idx].t;
                    cols.push(w_axis.cross(r_arm));
                }
                Dof::Slide1 { idx, axis, .. } => {
                    let parent_r = rig.parent_idx[idx]
                        .map(|p| world[p].r)
                        .unwrap_or(parent_world.r);
                    cols.push((parent_r * axis).normalize_or_zero());
                }
                Dof::Ball3 { idx, .. } => {
                    let r_arm = p_eff - world[idx].t;
                    let basis_r = world[idx].r;
                    for a in [DVec3::X, DVec3::Y, DVec3::Z] {
                        let w_axis = basis_r * a;
                        cols.push(w_axis.cross(r_arm));
                    }
                }
            }
        }
        // Break dead-point straight-leg singularity (collinear leg asked to shorten vertically):
        // if every Jacobian column is nearly orthogonal to `err`, seed a tiny 2.3-deg knee bend.
        let max_auth = cols
            .iter()
            .map(|c| c.dot(err).abs())
            .fold(0.0f64, f64::max);
        if max_auth < 1e-4 * err_sq.sqrt() && err_sq > 1e-8 {
            if let Some(Dof::Hinge1 { idx, axis, lo, hi, angle }) = dofs
                .iter_mut()
                .skip(1)
                .find(|d| matches!(d, Dof::Hinge1 { .. }))
            {
                let nudge = if (*angle + 0.04) <= *hi { 0.04 } else { -0.04 };
                *angle = (*angle + nudge).clamp(*lo, *hi);
                locals[*idx].r = (rig.rest_local[*idx].r * DQuat::from_axis_angle(*axis, *angle)).normalize();
                world = rig.fk_world(locals, parent_world);
                continue;
            } else if let Some(Dof::Ball3 { idx, max_swing }) = dofs
                .iter_mut()
                .skip(1)
                .find(|d| matches!(d, Dof::Ball3 { .. }))
            {
                let nudge_ax = (world[*idx].r.conjugate() * rig.right).normalize_or_zero();
                if nudge_ax.length_squared() > 0.5 {
                    let cand = (locals[*idx].r * DQuat::from_axis_angle(nudge_ax, 0.04_f64.min(*max_swing))).normalize();
                    locals[*idx].r = cand;
                    world = rig.fk_world(locals, parent_world);
                    continue;
                }
            }
        }

        // Form 3x3 A = J J^T + lambda^2 I
        let mut a_mat = DMat3::from_diagonal(DVec3::splat(lambda2));
        for c in &cols {
            a_mat.x_axis += *c * c.x;
            a_mat.y_axis += *c * c.y;
            a_mat.z_axis += *c * c.z;
        }
        if a_mat.determinant().abs() < 1e-12 {
            break;
        }
        let y = a_mat.inverse() * err;

        // Apply damped updates dq = J^T y
        let mut col_cursor = 0usize;
        for d in &mut dofs {
            match d {
                Dof::Hinge1 { idx, axis, lo, hi, angle } => {
                    let step = cols[col_cursor].dot(y).clamp(-0.35, 0.35);
                    col_cursor += 1;
                    *angle = (*angle + step).clamp(*lo, *hi);
                    locals[*idx].r = (rig.rest_local[*idx].r * DQuat::from_axis_angle(*axis, *angle)).normalize();
                }
                Dof::Slide1 { idx, axis, lo, hi, dist } => {
                    let step = cols[col_cursor].dot(y).clamp(-0.08, 0.08);
                    col_cursor += 1;
                    *dist = (*dist + step).clamp(*lo, *hi);
                    locals[*idx].t = rig.rest_local[*idx].t + *axis * (*dist);
                }
                Dof::Ball3 { idx, max_swing } => {
                    let wx = cols[col_cursor].dot(y).clamp(-0.30, 0.30);
                    let wy = cols[col_cursor + 1].dot(y).clamp(-0.30, 0.30);
                    let wz = cols[col_cursor + 2].dot(y).clamp(-0.30, 0.30);
                    col_cursor += 3;
                    let w = DVec3::new(wx, wy, wz);
                    let ang = w.length();
                    if ang > 1e-7 {
                        let dq = DQuat::from_axis_angle(w / ang, ang);
                        let cand = (locals[*idx].r * dq).normalize();
                        // Clamp total angular deviation from rest_local to max_swing
                        let rel = (rig.rest_local[*idx].r.conjugate() * cand).normalize();
                        let (ax, total_ang) = rel.to_axis_angle();
                        let clamped = if total_ang > *max_swing {
                            (rig.rest_local[*idx].r * DQuat::from_axis_angle(ax, *max_swing)).normalize()
                        } else {
                            cand
                        };
                        locals[*idx].r = clamped;
                    }
                }
            }
        }
        world = rig.fk_world(locals, parent_world);
    }
}

/// Evaluate mechanisms (hinges, slides, screws, bayonets, gears, gate interlocks) at time `t`.
fn eval_mechanisms(
    rig: &CompiledRig,
    caps: &DiscoveredCapabilities,
    beats: &[BeatInput],
    t: f64,
    style: StyleProfile,
    locals: &mut [LocalTrs],
    locked_nodes: &BTreeSet<usize>,
) {
    if caps.mechanisms.is_empty() {
        return;
    }
    let mut values_by_node: HashMap<String, f64> = HashMap::new();
    for m in &caps.mechanisms {
        values_by_node.insert(m.node.clone(), m.rest);
    }

    // 1. Primary (non-driven) mechanisms driven by beat joint_targets or deploy/actuate/settle beats
    let mut ordered_beats: Vec<&BeatInput> = beats.iter().collect();
    ordered_beats.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));

    for m in &caps.mechanisms {
        if m.driver.is_some() || locked_nodes.contains(&m.node_idx) {
            continue;
        }
        let mut cur_val = m.rest;
        for b in &ordered_beats {
            let target_opt = b.joint_targets.get(&m.node).copied().or_else(|| match b.kind.as_str() {
                "deploy" | "actuate" => {
                    let hi = m.range[1];
                    let lo = m.range[0];
                    Some(if (hi - m.rest).abs() >= (lo - m.rest).abs() { hi } else { lo })
                }
                "retreat" | "settle" => Some(m.rest),
                _ => None,
            });
            let Some(tgt_raw) = target_opt else { continue };
            let tgt = tgt_raw.clamp(m.range[0].min(m.range[1]), m.range[0].max(m.range[1]));
            if t >= b.end_s {
                cur_val = tgt;
            } else if t >= b.start_s {
                let dur = (b.end_s - b.start_s).max(1e-6);
                let mut u = ((t - b.start_s) / dur).clamp(0.0, 1.0);
                // Style differentiation: alert style starts slightly crisper, measured has gentler ease
                if style.style == "alert" {
                    u = u.powf(0.82);
                }
                cur_val = cur_val + (tgt - cur_val) * eval_ease(u, b.ease.as_deref());
                break;
            } else {
                break;
            }
        }
        values_by_node.insert(m.node.clone(), cur_val);
    }

    // 2. Enforce gate interlocks & gear ratios (two passes for chains)
    for _ in 0..2 {
        for m in &caps.mechanisms {
            if let Some(ref drv) = m.driver {
                if let Some(&dv) = values_by_node.get(drv) {
                    let v = (m.rest + (dv - 0.0) * m.ratio)
                        .clamp(m.range[0].min(m.range[1]), m.range[0].max(m.range[1]));
                    values_by_node.insert(m.node.clone(), v);
                }
            }
            if let (Some(ref gate), Some(gmin)) = (&m.gate_node, m.gate_min) {
                let gv = values_by_node.get(gate).copied().unwrap_or(0.0);
                if gv < gmin - 1e-6 {
                    // Interlock closed: hold dependent joint strictly at rest!
                    values_by_node.insert(m.node.clone(), m.rest);
                } else {
                    // Smooth ramp once gate clears threshold
                    let gate_span = (0.02_f64).max(gmin.abs() * 0.15);
                    let open_frac = ((gv - gmin) / gate_span).clamp(0.0, 1.0);
                    let raw = values_by_node.get(&m.node).copied().unwrap_or(m.rest);
                    values_by_node.insert(m.node.clone(), m.rest + (raw - m.rest) * smoothstep(open_frac));
                }
            }
        }
    }

    // 3. Apply solved values to local transforms
    for m in &caps.mechanisms {
        if locked_nodes.contains(&m.node_idx) {
            continue;
        }
        let val = values_by_node.get(&m.node).copied().unwrap_or(m.rest);
        let axis = DVec3::from_array(m.axis_local).normalize_or_zero();
        let rest_l = rig.rest_local[m.node_idx];
        match m.kind {
            JointKind::Slide => {
                locals[m.node_idx].t = rest_l.t + axis * val;
            }
            JointKind::Screw => {
                let rad = val.to_radians();
                let pitch = rig.nodes[m.node_idx]
                    .joint
                    .as_ref()
                    .and_then(|j| j.pitch_m_per_rev)
                    .unwrap_or(0.004);
                locals[m.node_idx].r = (rest_l.r * DQuat::from_axis_angle(axis, rad)).normalize();
                locals[m.node_idx].t = rest_l.t + axis * (pitch * (val / 360.0));
            }
            JointKind::Bayonet => {
                let rad = val.to_radians();
                let slide = rig.nodes[m.node_idx]
                    .joint
                    .as_ref()
                    .and_then(|j| j.bayonet_slide_m)
                    .unwrap_or(0.008);
                let u = ((val - m.range[0]) / (m.range[1] - m.range[0]).abs().max(1e-6)).clamp(0.0, 1.0);
                // First half axial push, second half twist-lock
                let axial = slide * (u * 2.0).min(1.0);
                let twist = rad * ((u - 0.5).max(0.0) * 2.0);
                locals[m.node_idx].t = rest_l.t + axis * axial;
                locals[m.node_idx].r = (rest_l.r * DQuat::from_axis_angle(axis, twist)).normalize();
            }
            _ => {
                let rad = val.to_radians();
                locals[m.node_idx].r = (rest_l.r * DQuat::from_axis_angle(axis, rad)).normalize();
            }
        }
    }
}

/// Pure rig-geometry crouch height and pitch clamp for legged rigs (zero beat dependence).
pub(crate) fn legged_walk_crouch_and_pitch(caps: &DiscoveredCapabilities) -> (f64, f64) {
    if caps.support_chains.is_empty() {
        return (0.0, 0.18);
    }
    let min_reach = caps
        .support_chains
        .iter()
        .map(|c| c.reach_m)
        .fold(f64::INFINITY, f64::min)
        .clamp(0.08, 4.0);
    let max_long = caps
        .support_chains
        .iter()
        .map(|c| c.longitudinal_offset_m.abs())
        .fold(0.10f64, f64::max);
    let crouch = (0.045 * min_reach).clamp(0.012, 0.05);
    let max_pitch = ((0.30 * crouch) / max_long).clamp(0.005, 0.03);
    (crouch, max_pitch)
}

/// 2D XZ convex hull + exact signed margin (positive = inside support polygon, negative = outside).
pub(crate) fn support_polygon_margin(pts: &[DVec2], com: DVec2) -> Option<f64> {
    if pts.is_empty() {
        return None;
    }
    if pts.len() == 1 {
        return Some(-(com - pts[0]).length());
    }
    if pts.len() == 2 {
        let ab = pts[1] - pts[0];
        let l2 = ab.length_squared().max(1e-12);
        let t = ((com - pts[0]).dot(ab) / l2).clamp(0.0, 1.0);
        return Some(0.04 - (com - (pts[0] + ab * t)).length());
    }
    let mut p = pts.to_vec();
    p.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    let cross = |o: DVec2, a: DVec2, b: DVec2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    let mut lower = Vec::new();
    for &pt in &p {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], pt) <= 0.0 {
            lower.pop();
        }
        lower.push(pt);
    }
    let mut upper = Vec::new();
    for &pt in p.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], pt) <= 0.0 {
            upper.pop();
        }
        upper.push(pt);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    if lower.len() < 3 {
        let ab = p.last().unwrap().to_owned() - p[0];
        let l2 = ab.length_squared().max(1e-12);
        let t = ((com - p[0]).dot(ab) / l2).clamp(0.0, 1.0);
        return Some(0.03 - (com - (p[0] + ab * t)).length());
    }
    // For CCW convex polygon, point is inside iff signed cross((b-a), (com-a)) >= 0 for all edges
    let mut min_signed = f64::INFINITY;
    for i in 0..lower.len() {
        let a = lower[i];
        let b = lower[(i + 1) % lower.len()];
        let edge = b - a;
        let len = edge.length().max(1e-12);
        let signed = cross(a, b, com) / len;
        if signed < min_signed {
            min_signed = signed;
        }
    }
    Some(min_signed)
}

/// Compute effective world rolling radius of a wheel under parent scaling.
/// Rejects degenerate or non-uniform orthogonal scale (which turns the wheel into an unobservable ellipse).
pub(crate) fn wheel_effective_radius(
    radius_m: f64,
    world_scale: DVec3,
    axis_local: DVec3,
) -> Result<f64, &'static str> {
    if !radius_m.is_finite() || radius_m <= 1e-4 {
        return Err("invalid_wheel_radius");
    }
    let ax = axis_local.normalize_or_zero();
    if ax.length_squared() < 0.5 {
        return Err("degenerate_wheel_axle");
    }
    let ref_v = if ax.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
    let u = ax.cross(ref_v).normalize_or_zero();
    let v = ax.cross(u).normalize_or_zero();
    let su = (world_scale * u).length();
    let sv = (world_scale * v).length();
    if !su.is_finite() || !sv.is_finite() || su < 1e-4 || sv < 1e-4 {
        return Err("degenerate_wheel_scale");
    }
    if (su - sv).abs() / su.max(sv) > 0.05 {
        return Err("non_uniform_wheel_scale_unobservable");
    }
    Ok(radius_m * 0.5 * (su + sv))
}

/// Signed world forward rolling direction for positive right-hand spin about `axis_local`:
/// `v_center = omega x (up * R) => roll_dir = normalize(axis_world x +Y)`.
/// Automatically flips sign on mirrored `-X` axles and rejects nearly-vertical unobservable axles.
pub(crate) fn wheel_roll_dir_world(wheel_world_rot: DQuat, axis_local: DVec3) -> Result<DVec3, &'static str> {
    let ax_w = (wheel_world_rot * axis_local).normalize_or_zero();
    let raw = ax_w.cross(DVec3::Y);
    if raw.length() < 0.25 {
        return Err("unobservable_vertical_wheel_axle");
    }
    Ok(raw.normalize())
}

/// True if `idx` is the root, an ancestor of root, or rigidly coupled to root (no Slide/Free6dof/support chain).
fn is_rigidly_coupled_to_root(rig: &CompiledRig, caps: &DiscoveredCapabilities, idx: usize) -> bool {
    if idx == caps.root_idx {
        return true;
    }
    if caps.support_chains.iter().any(|c| c.tip_idx == idx) {
        return false;
    }
    // Check if idx is an ancestor of root
    let mut cur = rig.parent_idx[caps.root_idx];
    while let Some(p) = cur {
        if p == idx {
            return true;
        }
        cur = rig.parent_idx[p];
    }
    // Check if idx descends from root with no translational joint (Slide / Screw / Bayonet / Free6dof)
    let mut cur = Some(idx);
    while let Some(node_i) = cur {
        if node_i == caps.root_idx {
            return true;
        }
        if let Some(ref j) = rig.nodes[node_i].joint {
            if matches!(j.kind, JointKind::Slide | JointKind::Free6dof) {
                return false;
            }
        }
        cur = rig.parent_idx[node_i];
    }
    false
}

/// True if `idx` is a fixed/hinge/spin non-root bone whose local translation MUST remain constant (no bone stretch).
fn must_preserve_bone_length(rig: &CompiledRig, idx: usize) -> bool {
    if rig.parent_idx[idx].is_none() {
        return false;
    }
    !matches!(
        rig.nodes[idx].joint.as_ref().map(|j| j.kind),
        Some(JointKind::Slide | JointKind::Screw | JointKind::Bayonet | JointKind::Free6dof)
    )
}

/// Primary Wave 5.0 / 5.1 `perform` implementation.
pub fn run_perform(request: &Value) -> Result<Value, String> {
    let rig_val = request
        .get("rig")
        .ok_or_else(|| "perform request missing required 'rig' object".to_string())?;
    let mut rig_in: RigInput =
        serde_json::from_value(rig_val.clone()).map_err(|e| format!("invalid rig: {e}"))?;
    // Optionally apply `auto_rig` bindings map onto rig nodes without overwriting any declared joint/tail/role!
    if let Some(bind_map) = request.get("bindings").and_then(|v| v.as_object()) {
        for node in &mut rig_in.nodes {
            if let Some(entry) = bind_map.get(&node.id).and_then(|v| v.as_object()) {
                if node.joint.is_none() {
                    if let Some(jv) = entry.get("joint") {
                        if let Ok(parsed_j) = serde_json::from_value(jv.clone()) {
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
    }
    let rig = CompiledRig::compile(&rig_in)?;

    let duration_s = request
        .get("duration_s")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 300.0)
        .ok_or_else(|| "duration_s must be finite in (0, 300]".to_string())?;
    let fps = request
        .get("fps")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v >= 1.0 && *v <= 240.0)
        .unwrap_or(30.0);
    let root_motion_mode = request
        .get("root_motion_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("clip");
    if root_motion_mode != "clip" && root_motion_mode != "scene" {
        return Err("root_motion_mode must be 'clip' or 'scene'".into());
    }
    let root_motion_in_clip = root_motion_mode == "clip";

    let beats: Vec<BeatInput> = match request.get("beats") {
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| format!("invalid beats: {e}"))?,
        None => Vec::new(),
    };
    for b in &beats {
        if !b.start_s.is_finite() || !b.end_s.is_finite() || b.start_s < 0.0 || b.end_s < b.start_s {
            return Err(format!("invalid beat interval [{}, {}]", b.start_s, b.end_s));
        }
    }
    let locks: Vec<LockInput> = match request.get("locks") {
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| format!("invalid locks: {e}"))?,
        None => Vec::new(),
    };
    let clearance_pairs: Vec<ClearancePairInput> = match request.get("clearance_pairs") {
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| format!("invalid clearance_pairs: {e}"))?,
        None => Vec::new(),
    };
    let parent_motion: Vec<ParentKeyInput> = match request.get("parent_motion") {
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| format!("invalid parent_motion: {e}"))?,
        None => Vec::new(),
    };
    let previous_take: Option<PreviousTakeInput> = match request.get("previous_take") {
        Some(v) if !v.is_null() => Some(serde_json::from_value(v.clone()).map_err(|e| format!("invalid previous_take: {e}"))?),
        _ => None,
    };
    let extra_times: Vec<f64> = request
        .get("sample_times")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();

    let mut targeted_joints = BTreeSet::new();
    for b in &beats {
        for k in b.joint_targets.keys() {
            targeted_joints.insert(k.clone());
        }
    }

    let caps = discover_capabilities(&rig, request.get("capabilities"), &targeted_joints);

    let input_digest = sha256_canonical(request);
    let rig_digest = sha256_canonical(rig_val);
    let source_digest = request
        .get("authority")
        .and_then(|a| a.get("source_digest"))
        .and_then(|v| v.as_str())
        .map(String::from);
    let seed = request
        .get("authority")
        .and_then(|a| a.get("seed"))
        .and_then(|v| v.as_u64())
        .unwrap_or(1);

    let authority_json = json!({
        "input_digest": input_digest,
        "rig_digest": rig_digest,
        "source_digest": source_digest,
        "units": "m",
        "up_axis": "+Y",
        "facing": round_vec3(rig.facing, 6),
        "root_motion_mode": root_motion_mode,
        "seed": seed,
    });

    // --- Ambiguity & Contradiction Gate (Abstain cleanly rather than fabricating bad motion!) ---
    let mut ambiguities = Vec::new();
    let mut declined_reasons = Vec::new();
    let allow_rigid_slide = request
        .get("allow_rigid_slide")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let fit_support = request
        .get("fit_support")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let needs_locomotion = beats
        .iter()
        .any(|b| matches!(b.kind.as_str(), "approach" | "retreat"));
    if needs_locomotion
        && caps.support_chains.is_empty()
        && caps.wheels.is_empty()
        && !allow_rigid_slide
    {
        ambiguities.push(json!({
            "kind": "no_locomotion_capability",
            "message": "Locomotion beats were requested on a rig with zero discovered support chains or wheels.",
            "question": "Should this rigid object slide freely across the floor, or should support legs/wheels be bound first?"
        }));
        declined_reasons.push("no_locomotion_capability".to_string());
    }

    // Unknown joint targets in beats
    for jt in &targeted_joints {
        if !rig.index_by_id.contains_key(jt) {
            ambiguities.push(json!({
                "kind": "unknown_joint_target",
                "node": jt,
                "message": format!("Beat targets unknown rig node '{jt}'."),
            }));
            declined_reasons.push(format!("unknown_joint_target:{jt}"));
        }
    }

    // Validate lock references, detect incompatible world-contact vs locomotion or bone-stretch contradictions
    let mut world_locks_on_rigid: Vec<(usize, DVec3, f64, f64, String)> = Vec::new();
    for lk in &locks {
        if let Some(nid) = lk.node.as_deref() {
            if !rig.index_by_id.contains_key(nid) {
                ambiguities.push(json!({
                    "kind": "unknown_lock_node",
                    "node": nid,
                    "message": format!("Lock references unknown node '{nid}'."),
                }));
                declined_reasons.push(format!("unknown_lock_node:{nid}"));
                continue;
            }
        }
        if lk.kind == "world_contact" {
            let Some(nid) = lk.node.as_deref() else { continue };
            let Some(&idx) = rig.index_by_id.get(nid) else { continue };
            let lk_start = lk.start_s.unwrap_or(0.0);
            let lk_end = lk.end_s.unwrap_or(duration_s);

            if let Some(sc) = caps.support_chains.iter().find(|c| c.tip_idx == idx) {
                if let Some(tw) = lk.target_world {
                    let hip_w = rig.rest_world[sc.node_indices[0]].t;
                    let dist = (DVec3::from_array(tw) - hip_w).length();
                    if dist > sc.reach_m * 1.6 + 1.5 {
                        ambiguities.push(json!({
                            "kind": "unreachable_world_contact_lock",
                            "node": nid,
                            "message": format!("World contact lock for '{nid}' lies beyond chain reach."),
                        }));
                        declined_reasons.push(format!("unreachable_world_contact_lock:{nid}"));
                    }
                }
                continue;
            }

            // Refuse incompatible world_contact on root or rigid-body child overlapping locomotion travel!
            if is_rigidly_coupled_to_root(&rig, &caps, idx) && root_motion_in_clip {
                let conflicting_beat = beats.iter().find(|b| {
                    matches!(b.kind.as_str(), "approach" | "retreat" | "hesitate_recoil")
                        && b.start_s < lk_end - 1e-6
                        && b.end_s > lk_start + 1e-6
                });
                if let Some(cb) = conflicting_beat {
                    ambiguities.push(json!({
                        "kind": "incompatible_world_contact_and_locomotion",
                        "node": nid,
                        "beat_kind": cb.kind,
                        "lock_window": [lk_start, lk_end],
                        "beat_window": [cb.start_s, cb.end_s],
                        "message": format!(
                            "World contact lock on rigidly coupled node '{nid}' [{lk_start:.3}s, {lk_end:.3}s] conflicts with locomotion beat '{}' [{:.3}s, {:.3}s] and would cause a release teleport.",
                            cb.kind, cb.start_s, cb.end_s
                        ),
                        "question": "Should the locomotion beat start after the world_contact lock ends, or should the lock be removed?",
                    }));
                    declined_reasons.push("incompatible_world_contact_and_locomotion".to_string());
                }
            }

            // Fixed non-root world_contact lock MUST NOT stretch bone length!
            if must_preserve_bone_length(&rig, idx) {
                let root_is_ancestor = {
                    let mut found = false;
                    let mut cur = rig.parent_idx[idx];
                    while let Some(p) = cur {
                        if p == caps.root_idx {
                            found = true;
                            break;
                        }
                        cur = rig.parent_idx[p];
                    }
                    found
                };
                let root_locked_overlapping = locks.iter().any(|other| {
                    other.kind == "local_pose"
                        && other.start_s.unwrap_or(0.0) < lk_end - 1e-6
                        && other.end_s.unwrap_or(duration_s) > lk_start + 1e-6
                        && (other.node.as_deref() == Some(rig.nodes[caps.root_idx].id.as_str())
                            || other.nodes.iter().any(|x| x == &rig.nodes[caps.root_idx].id))
                });
                if !root_is_ancestor || root_locked_overlapping {
                    ambiguities.push(json!({
                        "kind": "world_contact_lock_requires_bone_stretch",
                        "node": nid,
                        "message": format!("World contact lock on fixed non-root node '{nid}' cannot be satisfied without changing bone length."),
                    }));
                    declined_reasons.push("world_contact_lock_requires_bone_stretch".to_string());
                }
            }

            if is_rigidly_coupled_to_root(&rig, &caps, idx) {
                let tw = lk
                    .target_world
                    .map(DVec3::from_array)
                    .unwrap_or(rig.rest_world[idx].t);
                // Check pairwise rigid distance compatibility against other overlapping rigid world_contact locks
                for &(other_idx, other_tw, o_start, o_end, ref other_id) in &world_locks_on_rigid {
                    if o_start < lk_end - 1e-6 && o_end > lk_start + 1e-6 {
                        let rest_d = (rig.rest_world[idx].t - rig.rest_world[other_idx].t).length();
                        let tgt_d = (tw - other_tw).length();
                        if (rest_d - tgt_d).abs() > 0.001 {
                            ambiguities.push(json!({
                                "kind": "conflicting_rigid_world_contact_locks",
                                "nodes": [other_id, nid],
                                "message": format!("Overlapping rigid world_contact locks on '{other_id}' and '{nid}' disagree with rigid bone distance."),
                            }));
                            declined_reasons.push("conflicting_rigid_world_contact_locks".to_string());
                        }
                    }
                }
                world_locks_on_rigid.push((idx, tw, lk_start, lk_end, nid.to_string()));
            }
        }
    }

    if !ambiguities.is_empty() {
        return Ok(json!({
            "schema": RIG_PERFORM_SCHEMA,
            "status": "abstained",
            "authority": authority_json,
            "discovered_capabilities": caps.to_json(),
            "ambiguities": ambiguities,
            "declined_reasons": declined_reasons,
            "takes": [],
        }));
    }

    let times = build_time_grid(duration_s, fps, &extra_times, &beats, &locks);
    let mut takes_json = Vec::with_capacity(STYLES.len());

    for style in STYLES {
        let take_val = generate_and_verify_take(
            &rig,
            &caps,
            &beats,
            &locks,
            &clearance_pairs,
            &parent_motion,
            previous_take.as_ref(),
            &times,
            duration_s,
            fps,
            root_motion_mode,
            root_motion_in_clip,
            fit_support,
            style,
        );
        takes_json.push(take_val);
    }

    Ok(json!({
        "schema": RIG_PERFORM_SCHEMA,
        "status": "ok",
        "authority": authority_json,
        "discovered_capabilities": caps.to_json(),
        "ambiguities": [],
        "declined_reasons": [],
        "takes": takes_json,
    }))
}

/// Compute world transform of `root_idx`'s parent (identity when root has no parent & `parent_w == IDENTITY`).
fn root_parent_world(rig: &CompiledRig, root_idx: usize, locals: &[LocalTrs], parent_w: LocalTrs) -> LocalTrs {
    let mut anc = Vec::new();
    let mut cur = rig.parent_idx[root_idx];
    while let Some(p) = cur {
        anc.push(p);
        cur = rig.parent_idx[p];
    }
    let mut out = parent_w;
    for &p in anc.iter().rev() {
        out = out.compose(locals[p]);
    }
    out
}

/// Apply world-space root translation delta and world-space yaw/pitch cleanly into `root_idx`'s parent-local frame.
/// Exact for unparented unit-scale roots AND for roots nested under scaled/rotated parent armatures.
fn apply_world_root_delta(
    rig: &CompiledRig,
    root_idx: usize,
    locals: &mut [LocalTrs],
    parent_w: LocalTrs,
    pos_delta_w: DVec3,
    yaw_rad: f64,
    pitch_rad: f64,
) {
    let rest_root = rig.rest_local[root_idx];
    let q_yaw = DQuat::from_rotation_y(yaw_rad);
    let q_pitch = DQuat::from_axis_angle(rig.right, pitch_rad);
    let q_delta_w = (q_yaw * q_pitch).normalize();
    if rig.parent_idx[root_idx].is_none()
        && parent_w.t.length_squared() < 1e-14
        && (parent_w.r.w.abs() - 1.0).abs() < 1e-12
        && (parent_w.s - DVec3::ONE).length_squared() < 1e-14
    {
        locals[root_idx].t = rest_root.t + pos_delta_w;
        locals[root_idx].r = (q_delta_w * rest_root.r).normalize();
    } else {
        let p_w = root_parent_world(rig, root_idx, locals, parent_w);
        let rest_w_t = p_w.transform_point(rest_root.t);
        let rest_w_r = (p_w.r * rest_root.r).normalize();
        locals[root_idx].t = p_w.inverse_transform_point(rest_w_t + pos_delta_w);
        locals[root_idx].r = (p_w.r.conjugate() * q_delta_w * rest_w_r).normalize();
    }
}

/// Probe a support chain's true ground-plane fore/aft reach respecting its exact oblique axes, limits,
/// worst-case chassis pitch/bob vertical envelope, and rest foot height.
/// Morphology-agnostic: works for any N-leg rig at any scale without hardcoded geometry assumptions.
pub(crate) fn probe_chain_usable_half_stride(
    rig: &CompiledRig,
    root_idx: usize,
    sc: &crate::discover::SupportChainCap,
    init_world: &[LocalTrs],
    parent_t0: LocalTrs,
    probe_crouch_y: f64,
) -> f64 {
    let base_p = rig.node_tip_world(sc.tip_idx, init_world);
    // Preserve each foot's true rest standing plane (equals ground_y for floor-touching tips,
    // and ankle/paw height when a skinned sole mesh sits below the leaf skeleton joint).
    let base_ground = DVec3::new(base_p.x, base_p.y, base_p.z);
    let fwd = DVec3::new(rig.facing.x, 0.0, rig.facing.z).normalize_or_zero();
    let probe_max = (sc.reach_m * 0.95).clamp(0.05, 1.5);
    let steps = 24usize;
    let empty_lock = BTreeSet::new();

    // Probe at actual walking crouch envelope (`0.80 * crouch` to `1.25 * crouch`)
    // covering walking bob and gentle acceleration pitch without artificially collapsing stride!
    let vertical_bounds = [probe_crouch_y * 0.80, probe_crouch_y * 1.25];

    let measure_dir = |dir: DVec3, dy: f64| -> f64 {
        let mut locals = rig.rest_local.clone();
        apply_world_root_delta(
            rig,
            root_idx,
            &mut locals,
            parent_t0,
            DVec3::new(0.0, dy, 0.0),
            0.0,
            0.0,
        );
        let mut best_d = 0.0f64;
        for s in 1..=steps {
            let d = probe_max * (s as f64) / (steps as f64);
            let tgt = base_ground + dir * d;
            solve_chain_dls_ik(
                rig,
                &sc.node_indices,
                sc.tip_idx,
                tgt,
                &mut locals,
                parent_t0,
                &empty_lock,
                64,
            );
            let w = rig.fk_world(&locals, parent_t0);
            let achieved = rig.node_tip_world(sc.tip_idx, &w);
            // Strict 0.45 mm convergence tolerance guarantees <= 0.0135 m/s stance slip at 30 fps!
            if (achieved - tgt).length() <= 0.00045 {
                best_d = d;
            } else {
                break;
            }
        }
        best_d
    };

    let mut sym = f64::INFINITY;
    for &dy in &vertical_bounds {
        let fwd_r = measure_dir(fwd, dy);
        let back_r = measure_dir(-fwd, dy);
        sym = sym.min(fwd_r.min(back_r));
    }
    if sym.is_finite() && sym > 0.005 {
        (sym * 0.80).clamp(0.015, 0.40)
    } else {
        0.015
    }
}

/// Sample the planned root world transform at an arbitrary future timestamp `t_query`.
fn sample_planned_root_world(
    rig: &CompiledRig,
    caps: &DiscoveredCapabilities,
    times: &[f64],
    root_plan: &[RootSample],
    parent_motion: &[ParentKeyInput],
    t_query: f64,
) -> (LocalTrs, f64) {
    let nf = times.len();
    let (pos_delta, yaw_rad, pitch_rad, speed_fwd) = if t_query <= times[0] {
        let r = &root_plan[0];
        (r.pos_delta, r.yaw_rad, r.pitch_rad, r.speed_fwd)
    } else if t_query >= times[nf - 1] {
        let r = &root_plan[nf - 1];
        (r.pos_delta, r.yaw_rad, r.pitch_rad, r.speed_fwd)
    } else {
        let mut idx = 0usize;
        while idx + 1 < nf && times[idx + 1] < t_query {
            idx += 1;
        }
        let span = (times[idx + 1] - times[idx]).max(1e-9);
        let u = ((t_query - times[idx]) / span).clamp(0.0, 1.0);
        let a = &root_plan[idx];
        let b = &root_plan[idx + 1];
        (
            a.pos_delta.lerp(b.pos_delta, u),
            a.yaw_rad + wrap_pi(b.yaw_rad - a.yaw_rad) * u,
            a.pitch_rad + (b.pitch_rad - a.pitch_rad) * u,
            a.speed_fwd + (b.speed_fwd - a.speed_fwd) * u,
        )
    };
    let parent_w = sample_parent_motion(parent_motion, t_query);
    let mut locals = rig.rest_local.clone();
    apply_world_root_delta(rig, caps.root_idx, &mut locals, parent_w, pos_delta, yaw_rad, pitch_rad);
    let p_w = root_parent_world(rig, caps.root_idx, &locals, parent_w);
    (p_w.compose(locals[caps.root_idx]), speed_fwd)
}

#[allow(clippy::too_many_arguments)]
fn generate_and_verify_take(
    rig: &CompiledRig,
    caps: &DiscoveredCapabilities,
    beats: &[BeatInput],
    locks: &[LockInput],
    clearance_pairs: &[ClearancePairInput],
    parent_motion: &[ParentKeyInput],
    previous_take: Option<&PreviousTakeInput>,
    times: &[f64],
    duration_s: f64,
    fps: f64,
    root_motion_mode: &str,
    root_motion_in_clip: bool,
    fit_support: bool,
    style: StyleProfile,
) -> Value {
    let n = rig.nodes.len();
    let nf = times.len();
    let root_plan = plan_root_trajectory(rig, caps, beats, times, style, root_motion_in_clip);

    // Pre-allocate frame local transforms
    let mut frames_local: Vec<Vec<LocalTrs>> = vec![rig.rest_local.clone(); nf];

    // Persistent dynamic states across frames
    let mut wheel_angles = vec![0.0f64; caps.wheels.len()];
    let mut wheel_prev_pos: Vec<Option<DVec3>> = vec![None; caps.wheels.len()];

    // Secondary spring states (pitch/roll angle & angular velocity per secondary node)
    let mut sec_state: HashMap<usize, (DVec2, DVec2)> = HashMap::new();
    for sc in &caps.secondary_chains {
        for &idx in &sc.node_indices {
            sec_state.insert(idx, (DVec2::ZERO, DVec2::ZERO));
        }
    }

    // Event-driven foot plant state per support chain (guarantees near-zero stance slip!)
    struct FootState {
        planted_world: DVec3,
        in_swing: bool,
        swing_start_w: DVec3,
        swing_end_w: DVec3,
        swing_start_s: f64,
        swing_end_s: f64,
        stance_flags: Vec<bool>,
        stance_targets: Vec<DVec3>,
    }
    let parent_t0 = sample_parent_motion(parent_motion, times[0]);
    let init_world = rig.fk_world(&rig.rest_local, parent_t0);
    // Derive probe height strictly from rig geometry (-walk_crouch_m) so stride probing is
    // 100% invariant to future beat edits during prefix-locked revision!
    let (walk_crouch_m, _) = legged_walk_crouch_and_pitch(caps);
    let probe_y = -walk_crouch_m;
    let usable_half_strides: Vec<f64> = caps
        .support_chains
        .iter()
        .map(|sc| {
            probe_chain_usable_half_stride(
                rig,
                caps.root_idx,
                sc,
                &init_world,
                parent_t0,
                probe_y,
            )
        })
        .collect();
    let min_half_stride = usable_half_strides
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    // Single shared gait stride across all legs keeps asymmetric rigs phase-locked to one clock!
    let shared_half_stride = if min_half_stride.is_finite() {
        min_half_stride
    } else {
        0.10
    };
    let shared_stride = (1.42 * shared_half_stride).clamp(0.04, 0.50);

    // Centroid-relative lateral/longitudinal support footprint (invariant to root placement!)
    let (mean_lat, mean_long) = if !caps.support_chains.is_empty() {
        let nf_legs = caps.support_chains.len() as f64;
        (
            caps.support_chains.iter().map(|c| c.lateral_offset_m).sum::<f64>() / nf_legs,
            caps.support_chains.iter().map(|c| c.longitudinal_offset_m).sum::<f64>() / nf_legs,
        )
    } else {
        (0.0, 0.0)
    };

    // Rest mass-weighted CoM offset in root-local coordinates (exact under arbitrary root scale & rotation!)
    let rest_com_local_to_root = {
        let mut m_tot = 0.0;
        let mut com_w = DVec3::ZERO;
        for i in 0..n {
            if rig.nodes[i].skin.is_some() {
                continue;
            }
            let m = rig.nodes[i].mass_kg.unwrap_or(1.0).max(0.01);
            m_tot += m;
            com_w += init_world[i].t * m;
        }
        let com_w = com_w / m_tot.max(1e-6);
        init_world[caps.root_idx].inverse_transform_point(com_w)
    };

    // Check at rest whether alternating tripods statically enclose rest CoM (for n_legs >= 5)
    let rest_supports_static_tripod = if caps.support_chains.len() >= 5 {
        let rest_com_w = init_world[caps.root_idx].transform_point(rest_com_local_to_root);
        let rest_com_xz = DVec2::new(rest_com_w.x, rest_com_w.z);
        let grp_a: Vec<DVec2> = caps
            .support_chains
            .iter()
            .filter(|c| c.phase_offset < 0.25)
            .map(|c| {
                let p = rig.node_tip_world(c.tip_idx, &init_world);
                DVec2::new(p.x, p.z)
            })
            .collect();
        let grp_b: Vec<DVec2> = caps
            .support_chains
            .iter()
            .filter(|c| c.phase_offset >= 0.25)
            .map(|c| {
                let p = rig.node_tip_world(c.tip_idx, &init_world);
                DVec2::new(p.x, p.z)
            })
            .collect();
        support_polygon_margin(&grp_a, rest_com_xz).is_some_and(|m| m > 0.004)
            && support_polygon_margin(&grp_b, rest_com_xz).is_some_and(|m| m > 0.004)
    } else {
        false
    };

    let mut foot_states: Vec<FootState> = caps
        .support_chains
        .iter()
        .map(|sc| {
            let p0 = rig.node_tip_world(sc.tip_idx, &init_world);
            // Preserve each foot's true rest stance height (ground_y for floor-touching tips,
            // ankle/paw height when a skinned sole sits below the leaf joint).
            FootState {
                planted_world: p0,
                in_swing: false,
                swing_start_w: p0,
                swing_end_w: p0,
                swing_start_s: 0.0,
                swing_end_s: 0.0,
                stance_flags: vec![true; nf],
                stance_targets: vec![p0; nf],
            }
        })
        .collect();
    let foot_stance_y: Vec<f64> = caps
        .support_chains
        .iter()
        .map(|sc| rig.node_tip_world(sc.tip_idx, &init_world).y)
        .collect();

    // Helper: which nodes are local_pose locked at time `t`?
    let locked_local_at = |t: f64| -> BTreeSet<usize> {
        let mut s = BTreeSet::new();
        for lk in locks {
            if lk.kind == "local_pose" {
                let in_win = lk.start_s.is_none_or(|a| t >= a - 1e-7)
                    && lk.end_s.is_none_or(|b| t <= b + 1e-7);
                if in_win {
                    if let Some(nid) = lk.node.as_deref() {
                        if let Some(&idx) = rig.index_by_id.get(nid) {
                            s.insert(idx);
                        }
                    }
                    for nid in &lk.nodes {
                        if let Some(&idx) = rig.index_by_id.get(nid) {
                            s.insert(idx);
                        }
                    }
                }
            }
        }
        s
    };

    // Helper: is (node_idx, t) inside a time_interval lock with previous_take?
    let interval_locked_at = |node_id: &str, t: f64| -> bool {
        if previous_take.is_none() {
            return false;
        }
        locks.iter().any(|lk| {
            lk.kind == "time_interval"
                && lk.start_s.is_none_or(|a| t >= a - 1e-7)
                && lk.end_s.is_none_or(|b| t <= b + 1e-7)
                && (lk.nodes.is_empty() && lk.node.is_none()
                    || lk.node.as_deref() == Some(node_id)
                    || lk.nodes.iter().any(|x| x == node_id))
        })
    };

    let mut prev_locals = rig.rest_local.clone();

    for fi in 0..nf {
        let t = times[fi];
        let dt = if fi > 0 { (t - times[fi - 1]).max(1e-6) } else { 1.0 / fps };
        let parent_w = sample_parent_motion(parent_motion, t);
        let rp = &root_plan[fi];
        let locked_now = locked_local_at(t);

        let mut locals = rig.rest_local.clone();

        // 1. Root motion (unless locked by local_pose or stationary)
        if !locked_now.contains(&caps.root_idx)
            && matches!(caps.locomotion_mode.as_str(), "legged" | "wheeled" | "hybrid")
        {
            apply_world_root_delta(
                rig,
                caps.root_idx,
                &mut locals,
                parent_w,
                rp.pos_delta,
                rp.yaw_rad,
                rp.pitch_rad,
            );
        }

        // 2. Mechanisms (hinges, slides, screws, bayonets, gears, gate interlocks)
        eval_mechanisms(rig, caps, beats, t, style, &mut locals, &locked_now);

        // 2b. Apply rigid-body / root world_contact locks BEFORE wheels & children so locked bodies
        //     never spin wheels and fixed non-root bones NEVER change local translation (bone length)!
        for lk in locks {
            if lk.kind != "world_contact" {
                continue;
            }
            let in_win = lk.start_s.is_none_or(|a| t >= a - 1e-7)
                && lk.end_s.is_none_or(|b| t <= b + 1e-7);
            if !in_win {
                continue;
            }
            let Some(nid) = lk.node.as_deref() else { continue };
            let Some(&idx) = rig.index_by_id.get(nid) else { continue };
            if caps.support_chains.iter().any(|c| c.tip_idx == idx) {
                continue; // Handled in step 4 via IK
            }
            let target_w = lk
                .target_world
                .map(DVec3::from_array)
                .unwrap_or(init_world[idx].t);
            let cur_w = rig.fk_world(&locals, parent_w);
            if !must_preserve_bone_length(rig, idx) {
                let parent_tf = rig.parent_idx[idx].map(|p| cur_w[p]).unwrap_or(parent_w);
                locals[idx].t = parent_tf.inverse_transform_point(target_w);
            } else if is_rigidly_coupled_to_root(rig, caps, idx) && !locked_now.contains(&caps.root_idx) {
                // Shift the root rigidly so child hits target_w with ZERO change to child bone length!
                let delta_w = target_w - cur_w[idx].t;
                let root_parent_tf = rig.parent_idx[caps.root_idx]
                    .map(|p| cur_w[p])
                    .unwrap_or(parent_w);
                let new_root_w = cur_w[caps.root_idx].t + delta_w;
                locals[caps.root_idx].t = root_parent_tf.inverse_transform_point(new_root_w);
            }
        }

        // 3. Wheels (exact signed right-hand arc-length rotation around each wheel's signed axle & scaled radius!)
        let mut world_mid = rig.fk_world(&locals, parent_w);
        for (wi, w) in caps.wheels.iter().enumerate() {
            let cur_w_pos = world_mid[w.node_idx].t;
            let prev_p_opt = wheel_prev_pos[wi];
            wheel_prev_pos[wi] = Some(cur_w_pos);
            if locked_now.contains(&w.node_idx) {
                continue;
            }
            let axis_local = DVec3::from_array(w.axis_local).normalize_or_zero();
            if let (Some(prev_p), Ok(roll_dir_w), Ok(r_eff)) = (
                prev_p_opt,
                wheel_roll_dir_world(world_mid[w.node_idx].r, axis_local),
                wheel_effective_radius(w.radius_m, world_mid[w.node_idx].s, axis_local),
            ) {
                let dp = cur_w_pos - prev_p;
                let ds = dp.dot(roll_dir_w);
                wheel_angles[wi] += ds / r_eff;
            }
            locals[w.node_idx].r = (rig.rest_local[w.node_idx].r
                * DQuat::from_axis_angle(axis_local, wheel_angles[wi]))
            .normalize();
        }
        // When `fit_support: true` and rigid wheels supply mesh-local vertices, apply a pure Y-only
        // floor anti-penetration clamp if rolling polygon facets dip below `ground_y` (preserves horizontal XZ & wheel roll!).
        if fit_support
            && !caps.wheels.is_empty()
            && caps.support_chains.is_empty()
            && !locked_now.contains(&caps.root_idx)
        {
            let has_active_rigid_lock = locks.iter().any(|lk| {
                lk.kind == "world_contact"
                    && lk.start_s.is_none_or(|a| t >= a - 1e-7)
                    && lk.end_s.is_none_or(|b| t <= b + 1e-7)
            });
            if !has_active_rigid_lock {
                let w_rot = rig.fk_world(&locals, parent_w);
                let mut min_wy = f64::INFINITY;
                for w in &caps.wheels {
                    let pts = rig.node_local_points(w.node_idx);
                    if !pts.is_empty() {
                        let tf = w_rot[w.node_idx];
                        for p in pts {
                            if p[0].is_finite() && p[1].is_finite() && p[2].is_finite() {
                                min_wy = min_wy.min(tf.transform_point(DVec3::from_array(*p)).y);
                            }
                        }
                    }
                }
                if min_wy.is_finite() && min_wy < rig.ground_y - 1e-5 {
                    let dy = rig.ground_y - min_wy;
                    let p_w = root_parent_world(rig, caps.root_idx, &locals, parent_w);
                    let cur_root_w = p_w.transform_point(locals[caps.root_idx].t);
                    locals[caps.root_idx].t = p_w.inverse_transform_point(cur_root_w + DVec3::new(0.0, dy, 0.0));
                    world_mid = rig.fk_world(&locals, parent_w);
                }
            }
        }

        // 4. N-leg Support Chains (phase-locked shared-clock Raibert gait + arbitrary-axis DLS IK!)
        if !caps.support_chains.is_empty() {
            let root_w = world_mid[caps.root_idx];
            let n_legs = caps.support_chains.len();
            let min_support_legs = if n_legs >= 5 { 3 } else if n_legs >= 3 { 2 } else { 1 };
            let com_w_now = root_w.transform_point(rest_com_local_to_root);
            let com_xz_now = DVec2::new(com_w_now.x, com_w_now.z);

            // First update any legs completing swing at time `t` BEFORE deciding new lifts,
            // so landing feet immediately restore support for the complementary tripod on the same frame!
            for (ci, _sc) in caps.support_chains.iter().enumerate() {
                let fs = &mut foot_states[ci];
                if fs.in_swing {
                    let dur = (fs.swing_end_s - fs.swing_start_s).max(1e-4);
                    let s = ((t - fs.swing_start_s) / dur).clamp(0.0, 1.0);
                    if s >= 0.999 {
                        fs.in_swing = false;
                        fs.planted_world = fs.swing_end_w;
                    }
                }
            }

            for (ci, sc) in caps.support_chains.iter().enumerate() {
                // Warm-start leg joints from previous frame for smooth C^1 continuity
                for &idx in &sc.node_indices {
                    if !locked_now.contains(&idx) {
                        locals[idx] = prev_locals[idx];
                    }
                }
                let half_stride = usable_half_strides[ci].min(shared_half_stride);
                let stride = shared_stride;
                let stance_y = foot_stance_y[ci];
                let ideal_foot_w = root_w.transform_point(DVec3::from_array(sc.rest_foot_local_to_root));
                let ideal_ground = DVec3::new(ideal_foot_w.x, stance_y, ideal_foot_w.z);
                let step_lift = (style.step_height_frac * sc.reach_m)
                    .min(0.45 * half_stride)
                    .clamp(0.015, 0.10);

                // Check for explicit world_contact lock on this foot
                let explicit_lock_target = locks.iter().find_map(|lk| {
                    if lk.kind == "world_contact"
                        && lk.node.as_deref() == Some(sc.tip_node.as_str())
                        && lk.start_s.is_none_or(|a| t >= a - 1e-7)
                        && lk.end_s.is_none_or(|b| t <= b + 1e-7)
                    {
                        Some(
                            lk.target_world
                                .map(DVec3::from_array)
                                .unwrap_or(foot_states[ci].planted_world),
                        )
                    } else {
                        None
                    }
                });

                let (target_w, swing_lift_y) = if let Some(lt) = explicit_lock_target {
                    foot_states[ci].in_swing = false;
                    foot_states[ci].planted_world = lt;
                    foot_states[ci].stance_flags[fi] = true;
                    foot_states[ci].stance_targets[fi] = lt;
                    (lt, 0.0)
                } else {
                    let err_vec = ideal_ground - foot_states[ci].planted_world;
                    let err_from_ideal = err_vec.length();
                    let body_fwd_w = (root_w.r * rig.facing).normalize_or_zero();
                    let motion_dir = if rp.speed_fwd >= 0.0 { body_fwd_w } else { -body_fwd_w };
                    // Positive when planted foot trails BEHIND the direction of travel; negative when newly landed AHEAD!
                    let lag_along_motion = err_vec.dot(motion_dir);
                    let phase_u = (rp.arc_dist / stride + sc.phase_offset).rem_euclid(1.0);
                    let spd = rp.speed_fwd.abs();
                    let cycle_dur = if spd > 0.05 { stride / spd } else { 0.42 };
                    let target_swing = (cycle_dur * (1.0 - sc.duty_factor) * 0.90)
                        .clamp(dt, 0.18);
                    // Active beat end boundary for strict causal prefix invariance:
                    // never read `root_plan` or `times` past `active_beat_end_s` so revising any future beat
                    // starting at/after `active_beat_end_s` changes ZERO bits of earlier timestamps!
                    let active_beat_end_s = beats
                        .iter()
                        .filter(|b| b.start_s <= t + 1e-6 && b.end_s > t + 1e-6)
                        .map(|b| b.end_s)
                        .fold(f64::INFINITY, f64::min);
                    let mut land_fi = (fi + 2).min(nf - 1);
                    while land_fi + 1 < nf && (times[land_fi] - t) < target_swing - 1e-6 {
                        land_fi += 1;
                    }
                    if spd > 0.05 && land_fi > fi + 2 && (times[land_fi] - t) > 0.48 * cycle_dur {
                        land_fi -= 1;
                    }
                    let (t_land, fut_query_t) = if active_beat_end_s.is_finite()
                        && times[land_fi] > active_beat_end_s + 1e-6
                    {
                        let capped = if spd > 0.05 {
                            target_swing.min(0.48 * cycle_dur)
                        } else {
                            target_swing
                        };
                        let frames_n = (capped * fps).floor().max(2.0);
                        let causal_dur = (frames_n / fps) - 1e-4;
                        (t + causal_dur, active_beat_end_s)
                    } else {
                        (times[land_fi], times[land_fi])
                    };
                    let (fut_root_w, fut_spd) = sample_planned_root_world(
                        rig,
                        caps,
                        times,
                        &root_plan,
                        parent_motion,
                        fut_query_t,
                    );
                    let com_w_fut = fut_root_w.transform_point(rest_com_local_to_root);
                    let com_xz_fut = DVec2::new(com_w_fut.x, com_w_fut.z);

                    // Centroid-relative, scale-invariant support-polygon guard:
                    // - >= 5 legs (balanced hexapod+): strict static triangle enclosure at lift-off & landing
                    // - 4 legs (quadruped): diagonal trot guard relative to foot centroid (immune to pelvis root & heavy head/tail!)
                    // - <= 3 legs (biped/tripod): keep >= min_support_legs planted
                    let mut rem_pts = Vec::with_capacity(n_legs);
                    let mut rem_lats = Vec::with_capacity(n_legs);
                    let mut rem_longs = Vec::with_capacity(n_legs);
                    for (oj, ofs) in foot_states.iter().enumerate() {
                        if oj != ci && !ofs.in_swing {
                            rem_pts.push(DVec2::new(ofs.planted_world.x, ofs.planted_world.z));
                            rem_lats.push(caps.support_chains[oj].lateral_offset_m - mean_lat);
                            rem_longs.push(caps.support_chains[oj].longitudinal_offset_m - mean_long);
                        }
                    }
                    let has_both_sides = rem_lats.iter().any(|&x| x >= -1e-6)
                        && rem_lats.iter().any(|&x| x < 1e-6);
                    let has_both_ends = rem_longs.iter().any(|&z| z >= -1e-6)
                        && rem_longs.iter().any(|&z| z < 1e-6);
                    let support_ok = if n_legs >= 5 && rest_supports_static_tripod {
                        rem_pts.len() >= min_support_legs
                            && support_polygon_margin(&rem_pts, com_xz_now).is_some_and(|m| m > 0.004)
                            && support_polygon_margin(&rem_pts, com_xz_fut).is_some_and(|m| m > 0.004)
                    } else if n_legs >= 4 {
                        rem_pts.len() >= min_support_legs && has_both_sides && has_both_ends
                    } else {
                        rem_pts.len() >= min_support_legs
                    };

                    let is_trailing_or_turning = if spd > 0.02 {
                        lag_along_motion > 0.02 * half_stride
                    } else {
                        err_from_ideal > 0.02 * half_stride
                    };
                    let phase_trigger = rp.moving
                        && phase_u >= sc.duty_factor
                        && is_trailing_or_turning
                        && support_ok;
                    let settle_trigger = !rp.moving && err_from_ideal > 0.22 * half_stride && support_ok;
                    // Never trigger reach-lift on a foot that just landed ahead of the hip (lag < 0);
                    // trigger promptly when trailing past 58% half_stride or lateral overflow > 85%!
                    let reach_trigger =
                        (lag_along_motion > 0.58 * half_stride || err_from_ideal > 0.85 * half_stride)
                            && support_ok;
                    let emergency_reach =
                        (lag_along_motion > 0.86 * half_stride || err_from_ideal > 0.94 * half_stride)
                            && rem_pts.len() >= min_support_legs
                            && !(n_legs >= 5 && rest_supports_static_tripod);

                    let fs = &mut foot_states[ci];
                    if !fs.in_swing
                        && fi < nf - 1
                        && (phase_trigger || settle_trigger || reach_trigger || emergency_reach)
                    {
                        fs.in_swing = true;
                        fs.swing_start_w = fs.planted_world;
                        fs.swing_start_s = t;
                        fs.swing_end_s = t_land;

                        let fut_ideal_w =
                            fut_root_w.transform_point(DVec3::from_array(sc.rest_foot_local_to_root));
                        let fut_ideal_ground = DVec3::new(fut_ideal_w.x, stance_y, fut_ideal_w.z);
                        let fut_fwd_w = (fut_root_w.r * rig.facing).normalize_or_zero();
                        let stance_dur_est = (cycle_dur * sc.duty_factor).clamp(0.05, 0.35);
                        let lead_mag = (fut_spd * stance_dur_est * 0.55)
                            .clamp(-0.76 * half_stride, 0.76 * half_stride);
                        let mut end_w = fut_ideal_ground + fut_fwd_w * lead_mag;
                        end_w.y = stance_y;
                        fs.swing_end_w = end_w;
                    }

                    if fs.in_swing {
                        let dur = (fs.swing_end_s - fs.swing_start_s).max(1e-4);
                        let s = ((t - fs.swing_start_s) / dur).clamp(0.0, 1.0);
                        let horiz = fs.swing_start_w.lerp(fs.swing_end_w, quintic(s));
                        let lift = step_lift * (PI * s).sin().powi(2);
                        let tgt = DVec3::new(horiz.x, stance_y + lift, horiz.z);
                        fs.stance_flags[fi] = false;
                        fs.stance_targets[fi] = tgt;
                        (tgt, lift)
                    } else {
                        fs.stance_flags[fi] = true;
                        fs.stance_targets[fi] = fs.planted_world;
                        (fs.planted_world, 0.0)
                    }
                };

                solve_chain_dls_ik(
                    rig,
                    &sc.node_indices,
                    sc.tip_idx,
                    target_w,
                    &mut locals,
                    parent_w,
                    &locked_now,
                    64,
                );
                // Escape genuine warm-start stalls ONLY if rest-pose restart cuts error in half
                // without flipping the limb onto a discontinuous opposite IK branch!
                let w_chk = rig.fk_world(&locals, parent_w);
                let warm_err = (rig.node_tip_world(sc.tip_idx, &w_chk) - target_w).length();
                if warm_err > 0.002 {
                    let mut alt = locals.clone();
                    for &idx in &sc.node_indices {
                        if !locked_now.contains(&idx) {
                            alt[idx] = rig.rest_local[idx];
                        }
                    }
                    solve_chain_dls_ik(
                        rig,
                        &sc.node_indices,
                        sc.tip_idx,
                        target_w,
                        &mut alt,
                        parent_w,
                        &locked_now,
                        64,
                    );
                    let w_alt = rig.fk_world(&alt, parent_w);
                    let alt_err = (rig.node_tip_world(sc.tip_idx, &w_alt) - target_w).length();
                    let max_branch_jump_deg = sc
                        .node_indices
                        .iter()
                        .map(|&idx| quat_angle_deg(prev_locals[idx].r, alt[idx].r))
                        .fold(0.0f64, f64::max);
                    if alt_err < warm_err * 0.5 && max_branch_jump_deg < 45.0 {
                        for &idx in &sc.node_indices {
                            locals[idx] = alt[idx];
                        }
                    }
                }

                // Iterative Y-only mesh-vertex sole floor correction (`fit_support: true`):
                // adjusts `target_w.y` by `ground_y + swing_lift_y - min(actual world vertex y)`
                // while preserving horizontal XZ lock & never touching explicit world_contact locks!
                if fit_support && explicit_lock_target.is_none() {
                    let w_base = rig.fk_world(&locals, parent_w);
                    if chain_sole_min_world_y(rig, sc.tip_idx, &w_base).is_some() {
                        let desired_sole_y = rig.ground_y + swing_lift_y;
                        let base_tip = rig.node_tip_world(sc.tip_idx, &w_base);
                        let base_xz_err =
                            DVec2::new(base_tip.x - target_w.x, base_tip.z - target_w.z).length();
                        let mut adj_target = target_w;
                        for _sole_iter in 0..6 {
                            let w_cur = rig.fk_world(&locals, parent_w);
                            let Some(actual_min_y) = chain_sole_min_world_y(rig, sc.tip_idx, &w_cur)
                            else {
                                break;
                            };
                            let dy = desired_sole_y - actual_min_y;
                            if dy.abs() < 1e-4 {
                                break;
                            }
                            let mut step_dy = dy.clamp(-0.15, 0.15);
                            let mut accepted = false;
                            for _halve in 0..4 {
                                let cand_target =
                                    DVec3::new(target_w.x, adj_target.y + step_dy, target_w.z);
                                let mut cand_locals = locals.clone();
                                solve_chain_dls_ik(
                                    rig,
                                    &sc.node_indices,
                                    sc.tip_idx,
                                    cand_target,
                                    &mut cand_locals,
                                    parent_w,
                                    &locked_now,
                                    48,
                                );
                                let w_cand = rig.fk_world(&cand_locals, parent_w);
                                let tip_cand = rig.node_tip_world(sc.tip_idx, &w_cand);
                                let xz_err = DVec2::new(
                                    tip_cand.x - target_w.x,
                                    tip_cand.z - target_w.z,
                                )
                                .length();
                                let cand_min_y = chain_sole_min_world_y(rig, sc.tip_idx, &w_cand)
                                    .unwrap_or(actual_min_y);
                                let improves_floor =
                                    (desired_sole_y - cand_min_y).abs() < dy.abs() - 1e-5;
                                if improves_floor && xz_err <= base_xz_err.max(0.00035) {
                                    for &idx in &sc.node_indices {
                                        locals[idx] = cand_locals[idx];
                                    }
                                    adj_target = cand_target;
                                    accepted = true;
                                    break;
                                }
                                step_dy *= 0.5;
                            }
                            if !accepted {
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 5. Gaze chains (look toward beat target respecting exact joint axes & angular limits)
        if let Some(gt) = rp.gaze_target.filter(|_| rp.gaze_weight > 1e-6) {
            let gw = rp.gaze_weight.clamp(0.0, 1.0);
            let w_gaze = rig.fk_world(&locals, parent_w);
            for gc in &caps.gaze_chains {
                for &idx in &gc.node_indices {
                    if locked_now.contains(&idx) {
                        continue;
                    }
                    let origin = w_gaze[idx].t;
                    let to_t = (gt - origin).normalize_or_zero();
                    if to_t.length_squared() < 0.5 {
                        continue;
                    }
                    let parent_r = rig.parent_idx[idx]
                        .map(|p| w_gaze[p].r)
                        .unwrap_or(parent_w.r);
                    let fwd_rest_w = (parent_r * rig.rest_local[idx].r * DVec3::from_array(gc.forward_local)).normalize_or_zero();
                    if let Some(ref j) = rig.nodes[idx].joint {
                        if let Some(ax_l) = j.axis_unit() {
                            let ax_w = (parent_r * rig.rest_local[idx].r * ax_l).normalize_or_zero();
                            // Project fwd_rest_w and to_t onto plane perpendicular to ax_w
                            let f_p = (fwd_rest_w - ax_w * fwd_rest_w.dot(ax_w)).normalize_or_zero();
                            let t_p = (to_t - ax_w * to_t.dot(ax_w)).normalize_or_zero();
                            if f_p.length_squared() > 0.25 && t_p.length_squared() > 0.25 {
                                let sin_a = ax_w.dot(f_p.cross(t_p));
                                let cos_a = f_p.dot(t_p).clamp(-1.0, 1.0);
                                let raw_a = sin_a.atan2(cos_a);
                                let (lo, hi) = j.angular_limits_rad().unwrap_or((-0.9, 0.9));
                                let a = raw_a.clamp(lo, hi) * gw;
                                locals[idx].r = (rig.rest_local[idx].r * DQuat::from_axis_angle(ax_l, a)).normalize();
                            }
                            continue;
                        }
                    }
                    // Constrained ball-style gaze bone: level yaw + pitch (aims down AND up without roll!)
                    let max_ang = rig.nodes[idx]
                        .joint
                        .as_ref()
                        .and_then(|j| j.swing_limit_deg)
                        .map(|d| d.to_radians().clamp(0.05, 1.55))
                        .unwrap_or(0.88);
                    let fwd_h = DVec3::new(fwd_rest_w.x, 0.0, fwd_rest_w.z).normalize_or_zero();
                    let tgt_h = DVec3::new(to_t.x, 0.0, to_t.z).normalize_or_zero();
                    let dq_w = if fwd_h.length_squared() > 0.5 && tgt_h.length_squared() > 0.5 {
                        let yaw_raw = DVec3::Y
                            .dot(fwd_h.cross(tgt_h))
                            .atan2(fwd_h.dot(tgt_h).clamp(-1.0, 1.0));
                        let pitch_rest = fwd_rest_w.y.clamp(-1.0, 1.0).asin();
                        let pitch_tgt = to_t.y.clamp(-1.0, 1.0).asin();
                        let dpitch_raw = pitch_tgt - pitch_rest;
                        let mag = yaw_raw.hypot(dpitch_raw);
                        let scale = if mag > max_ang && mag > 1e-9 { max_ang / mag } else { 1.0 };
                        let yaw = yaw_raw * scale * gw;
                        let dpitch = dpitch_raw * scale * gw;
                        let q_yaw = DQuat::from_rotation_y(yaw);
                        let yawed_fwd = (q_yaw * fwd_h).normalize_or_zero();
                        let pitch_ax = yawed_fwd.cross(DVec3::Y).normalize_or_zero();
                        let q_pitch = if pitch_ax.length_squared() > 0.5 {
                            DQuat::from_axis_angle(pitch_ax, dpitch)
                        } else {
                            DQuat::IDENTITY
                        };
                        (q_pitch * q_yaw).normalize()
                    } else {
                        let raw_dq = DQuat::from_rotation_arc(fwd_rest_w, to_t);
                        let (ax_w, ang) = raw_dq.to_axis_angle();
                        DQuat::from_axis_angle(ax_w, ang.min(max_ang) * gw)
                    };
                    let cand_w = dq_w * (parent_r * rig.rest_local[idx].r);
                    locals[idx].r = (parent_r.conjugate() * cand_w).normalize();
                }
            }
        }

        // 6. Passive secondary spring chains (ears, tail, hanging mast/counterweight — 1-way damped spring!)
        for sc in &caps.secondary_chains {
            let k = sc.stiffness;
            let zeta = (sc.damping_ratio * style.secondary_damping_scale).clamp(0.15, 1.2);
            let c = 2.0 * zeta * k.sqrt();
            for (rank, &idx) in sc.node_indices.iter().enumerate() {
                if locked_now.contains(&idx) {
                    continue;
                }
                let (mut ang, mut vel) = sec_state.get(&idx).copied().unwrap_or((DVec2::ZERO, DVec2::ZERO));
                // Drive from root longitudinal accel, yaw rate, and subtle living breath/bounce
                let drive_x = (-rp.accel_fwd * 0.14 - rp.pitch_rad * 0.45) * (1.0 + 0.25 * rank as f64);
                let drive_z = (-rp.yaw_rate * 0.18 + 0.025 * (2.5 * t + rank as f64).sin()) * (1.0 + 0.2 * rank as f64);
                let drive = DVec2::new(drive_x, drive_z);
                // Symplectic semi-implicit Euler substeps (4 substeps -> unconditionally stable)
                let sub_dt = dt / 4.0;
                for _ in 0..4 {
                    let acc = drive * k * 0.18 - ang * k - vel * c;
                    vel += acc * sub_dt;
                    ang += vel * sub_dt;
                    ang = ang.clamp(DVec2::splat(-0.55), DVec2::splat(0.55));
                }
                sec_state.insert(idx, (ang, vel));
                if let Some(ax_l) = rig.nodes[idx].joint.as_ref().and_then(|j| j.axis_unit()) {
                    let (lo, hi) = rig.nodes[idx]
                        .joint
                        .as_ref()
                        .and_then(|j| j.angular_limits_rad())
                        .unwrap_or((-0.55, 0.55));
                    let a = ang.x.clamp(lo, hi);
                    locals[idx].r = (rig.rest_local[idx].r * DQuat::from_axis_angle(ax_l, a)).normalize();
                } else {
                    let dq = DQuat::from_rotation_x(ang.x) * DQuat::from_rotation_z(ang.y);
                    locals[idx].r = (rig.rest_local[idx].r * dq).normalize();
                }
            }
        }

        // 7. World contact locks already enforced rigidly in Step 2b (and Step 4 for support chains)
        //    so no post-wheel override can teleport a node or stretch a fixed bone length.

        // 8. Enforce time_interval locks strictly against `previous_take` (exact 0.0 delta inside window!)
        if let Some(prev_t) = previous_take {
            for i in 0..n {
                if interval_locked_at(&rig.nodes[i].id, t) {
                    locals[i] = sample_previous_take(prev_t, &rig.nodes[i].id, t, rig.rest_local[i]);
                }
            }
        }

        // Hemisphere-align every quaternion against previous frame (guarantees 0 QUAT_FLIP!)
        if fi > 0 {
            for i in 0..n {
                locals[i].r = align_hemisphere(locals[i].r, frames_local[fi - 1][i].r);
            }
        }

        prev_locals = locals.clone();
        frames_local[fi] = locals;
    }

    // --- Emit LOCAL glTF tracks for every moving or locked node ---
    let mut tracks = Vec::new();
    for i in 0..n {
        let rest = rig.rest_local[i];
        let mut t_changed = false;
        let mut r_changed = false;
        let mut s_changed = false;
        for fi in 0..nf {
            if (frames_local[fi][i].t - rest.t).length() > 1e-6 {
                t_changed = true;
            }
            if quat_angle_deg(frames_local[fi][i].r, rest.r) > 1e-4 {
                r_changed = true;
            }
            if (frames_local[fi][i].s - rest.s).length() > 1e-6 {
                s_changed = true;
            }
        }
        let is_bound = caps
            .controllable_bindings
            .iter()
            .any(|b| b.node == rig.nodes[i].id)
            || locks.iter().any(|lk| lk.node.as_deref() == Some(rig.nodes[i].id.as_str()));

        if t_changed || (is_bound && i == caps.root_idx) {
            tracks.push(TrackOutput {
                node: rig.nodes[i].id.clone(),
                path: "translation".into(),
                times: times.to_vec(),
                values: (0..nf)
                    .map(|fi| round_vec3(frames_local[fi][i].t, 6).to_vec())
                    .collect(),
            });
        }
        if r_changed || (is_bound && i == caps.root_idx) {
            tracks.push(TrackOutput {
                node: rig.nodes[i].id.clone(),
                path: "rotation".into(),
                times: times.to_vec(),
                values: (0..nf)
                    .map(|fi| round_quat(frames_local[fi][i].r, 6).to_vec())
                    .collect(),
            });
        }
        if s_changed {
            tracks.push(TrackOutput {
                node: rig.nodes[i].id.clone(),
                path: "scale".into(),
                times: times.to_vec(),
                values: (0..nf)
                    .map(|fi| round_vec3(frames_local[fi][i].s, 6).to_vec())
                    .collect(),
            });
        }
    }

    // --- Independent Post-Solve Physical & Lock Verification (re-evaluated strictly from emitted tracks!) ---
    let mut reconstructed: Vec<Vec<LocalTrs>> = vec![rig.rest_local.clone(); nf];
    for tr in &tracks {
        if let Some(&idx) = rig.index_by_id.get(&tr.node) {
            for fi in 0..nf {
                match tr.path.as_str() {
                    "translation" if tr.values[fi].len() == 3 => {
                        reconstructed[fi][idx].t =
                            DVec3::new(tr.values[fi][0], tr.values[fi][1], tr.values[fi][2]);
                    }
                    "rotation" if tr.values[fi].len() == 4 => {
                        reconstructed[fi][idx].r = DQuat::from_xyzw(
                            tr.values[fi][0],
                            tr.values[fi][1],
                            tr.values[fi][2],
                            tr.values[fi][3],
                        );
                    }
                    "scale" if tr.values[fi].len() == 3 => {
                        reconstructed[fi][idx].s =
                            DVec3::new(tr.values[fi][0], tr.values[fi][1], tr.values[fi][2]);
                    }
                    _ => {}
                }
            }
        }
    }
    let world_frames: Vec<Vec<LocalTrs>> = (0..nf)
        .map(|fi| {
            let pw = sample_parent_motion(parent_motion, times[fi]);
            rig.fk_world(&reconstructed[fi], pw)
        })
        .collect();

    // 1. Quaternion flip count
    let mut quat_flips = 0usize;
    for tr in &tracks {
        if tr.path == "rotation" {
            for w in tr.values.windows(2) {
                let d = w[0][0] * w[1][0] + w[0][1] * w[1][1] + w[0][2] * w[1][2] + w[0][3] * w[1][3];
                if d < 0.0 {
                    quat_flips += 1;
                }
            }
        }
    }

    // 2. Lock verification (world_contact, local_pose, time_interval)
    let mut max_pos_drift_m = 0.0f64;
    let mut max_rot_drift_deg = 0.0f64;
    let mut interval_max_delta = 0.0f64;
    let mut lock_violations = Vec::new();

    for lk in locks {
        let tol_m = lk.tolerance_m.unwrap_or(0.0001); // 0.1 mm per PLAN.md!
        let tol_deg = lk.tolerance_deg.unwrap_or(0.05); // 0.05 deg per PLAN.md!
        for fi in 0..nf {
            let t = times[fi];
            let in_win = lk.start_s.is_none_or(|a| t >= a - 1e-7)
                && lk.end_s.is_none_or(|b| t <= b + 1e-7);
            if !in_win {
                continue;
            }
            match lk.kind.as_str() {
                "world_contact" => {
                    if let Some(nid) = lk.node.as_deref() {
                        if let Some(&idx) = rig.index_by_id.get(nid) {
                            let actual = rig.node_tip_world(idx, &world_frames[fi]);
                            let tgt = lk
                                .target_world
                                .map(DVec3::from_array)
                                .unwrap_or_else(|| rig.node_tip_world(idx, &world_frames[0]));
                            let err = (actual - tgt).length();
                            if err > max_pos_drift_m {
                                max_pos_drift_m = err;
                            }
                            if err > tol_m {
                                lock_violations.push(json!({
                                    "kind": "world_contact",
                                    "node": nid,
                                    "time_s": t,
                                    "drift_m": round_dp(err, 6),
                                }));
                            }
                        }
                    }
                }
                "local_pose" => {
                    let targets: Vec<&str> = lk
                        .node
                        .as_deref()
                        .into_iter()
                        .chain(lk.nodes.iter().map(|s| s.as_str()))
                        .collect();
                    for nid in targets {
                        if let Some(&idx) = rig.index_by_id.get(nid) {
                            let dp = (reconstructed[fi][idx].t - rig.rest_local[idx].t).length();
                            let dr = quat_angle_deg(reconstructed[fi][idx].r, rig.rest_local[idx].r);
                            max_pos_drift_m = max_pos_drift_m.max(dp);
                            max_rot_drift_deg = max_rot_drift_deg.max(dr);
                            if dp > tol_m || dr > tol_deg {
                                lock_violations.push(json!({
                                    "kind": "local_pose",
                                    "node": nid,
                                    "time_s": t,
                                    "drift_m": round_dp(dp, 6),
                                    "drift_deg": round_dp(dr, 4),
                                }));
                            }
                        }
                    }
                }
                "time_interval" => {
                    if let Some(prev_t) = previous_take {
                        for i in 0..n {
                            let nid = &rig.nodes[i].id;
                            let covered = (lk.nodes.is_empty() && lk.node.is_none())
                                || lk.node.as_deref() == Some(nid.as_str())
                                || lk.nodes.iter().any(|x| x == nid);
                            if !covered {
                                continue;
                            }
                            let exp = sample_previous_take(prev_t, nid, t, rig.rest_local[i]);
                            let dp = (reconstructed[fi][i].t - exp.t).length();
                            let dr = quat_angle_deg(reconstructed[fi][i].r, exp.r);
                            interval_max_delta = interval_max_delta.max(dp).max(dr * 1e-3);
                            if dp > tol_m || dr > tol_deg {
                                lock_violations.push(json!({
                                    "kind": "time_interval",
                                    "node": nid,
                                    "time_s": t,
                                    "drift_m": round_dp(dp, 6),
                                    "drift_deg": round_dp(dr, 4),
                                }));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // 3. Stance slip, cumulative foot travel, and contacts report
    let mut contacts = Vec::new();
    let mut max_stance_slip_mps = 0.0f64;
    let mut max_cumulative_slip_m = 0.0f64;

    for (ci, sc) in caps.support_chains.iter().enumerate() {
        let mut chain_max_slip = 0.0f64;
        let mut chain_cum_slip = 0.0f64;
        for fi in 1..nf {
            if foot_states[ci].stance_flags[fi] && foot_states[ci].stance_flags[fi - 1] {
                let dt = (times[fi] - times[fi - 1]).max(1e-6);
                let p0 = rig.node_tip_world(sc.tip_idx, &world_frames[fi - 1]);
                let p1 = rig.node_tip_world(sc.tip_idx, &world_frames[fi]);
                let step_d = DVec2::new(p1.x - p0.x, p1.z - p0.z).length();
                let vel = step_d / dt;
                chain_max_slip = chain_max_slip.max(vel);
                chain_cum_slip += step_d;
            }
        }
        max_stance_slip_mps = max_stance_slip_mps.max(chain_max_slip);
        max_cumulative_slip_m = max_cumulative_slip_m.max(chain_cum_slip);
        contacts.push(json!({
            "node": sc.tip_node,
            "chain_id": sc.id,
            "contact_kind": "foot_plant",
            "max_slip_mps": round_dp(chain_max_slip, 5),
            "cumulative_slip_m": round_dp(chain_cum_slip, 5),
        }));
    }

    // 4. Independent signed per-interval wheel roll check strictly from emitted local rotations
    //    vs world travel about each wheel's signed axle and scaled radius (accumulating errors BEFORE
    //    any out-and-back cancellation, catching reversed axles, locked wheels, previous_take overrides,
    //    parent scale mismatch, non-uniform scale, vertical axles, and Nyquist aliasing!).
    let mut max_wheel_arc_err_frac = 0.0f64;
    let mut wheel_findings = Vec::new();
    for w in &caps.wheels {
        let axis_local = DVec3::from_array(w.axis_local).normalize_or_zero();
        let mut abs_expected_arc = 0.0f64;
        let mut abs_err_arc = 0.0f64;
        let mut unobservable_code: Option<&'static str> = None;
        let mut aliased_count = 0usize;
        let mut max_off_axis_deg = 0.0f64;

        for fi in 1..nf {
            let r_eff = match wheel_effective_radius(
                w.radius_m,
                world_frames[fi][w.node_idx].s,
                axis_local,
            ) {
                Ok(r) => r,
                Err(code) => {
                    unobservable_code = Some(code);
                    break;
                }
            };
            let roll_dir_0 = match wheel_roll_dir_world(world_frames[fi - 1][w.node_idx].r, axis_local) {
                Ok(d) => d,
                Err(code) => {
                    unobservable_code = Some(code);
                    break;
                }
            };
            let roll_dir_1 = match wheel_roll_dir_world(world_frames[fi][w.node_idx].r, axis_local) {
                Ok(d) => d,
                Err(code) => {
                    unobservable_code = Some(code);
                    break;
                }
            };
            let roll_dir_mid = (roll_dir_0 + roll_dir_1).normalize_or_zero();
            let roll_dir = if roll_dir_mid.length_squared() > 0.5 {
                roll_dir_mid
            } else {
                roll_dir_1
            };

            let dp = world_frames[fi][w.node_idx].t - world_frames[fi - 1][w.node_idx].t;
            let ds_signed = dp.dot(roll_dir);
            let dtheta_exp = ds_signed / r_eff;
            if dtheta_exp.abs() > PI * 0.85 {
                aliased_count += 1;
            }

            let q0 = reconstructed[fi - 1][w.node_idx].r;
            let q1 = reconstructed[fi][w.node_idx].r;
            let dtheta_actual = local_delta_axis_angle(q0, q1, axis_local);
            let dq_local = (q0.conjugate() * q1).normalize();
            let dq_pure = DQuat::from_axis_angle(axis_local, dtheta_actual);
            max_off_axis_deg = max_off_axis_deg.max(quat_angle_deg(dq_local, dq_pure));

            abs_expected_arc += ds_signed.abs();
            abs_err_arc += (dtheta_actual * r_eff - ds_signed).abs();
        }

        let err_frac = if abs_expected_arc > 1e-4 {
            abs_err_arc / abs_expected_arc
        } else if abs_err_arc > 1e-4 {
            1.0
        } else {
            0.0
        };
        max_wheel_arc_err_frac = max_wheel_arc_err_frac.max(err_frac);

        if let Some(code) = unobservable_code {
            wheel_findings.push(json!({
                "code": "wheel_unobservable",
                "node": w.node,
                "reason": code,
            }));
        }
        if aliased_count > 0 {
            wheel_findings.push(json!({
                "code": "wheel_spin_aliased",
                "node": w.node,
                "aliased_intervals": aliased_count,
            }));
        }
        if max_off_axis_deg > 2.0 {
            wheel_findings.push(json!({
                "code": "wheel_off_axis_rotation",
                "node": w.node,
                "max_off_axis_deg": round_dp(max_off_axis_deg, 3),
            }));
        }
        if unobservable_code.is_none() && (err_frac > 0.025 || (abs_expected_arc <= 1e-4 && abs_err_arc > 0.005)) {
            wheel_findings.push(json!({
                "code": "wheel_roll_mismatch",
                "node": w.node,
                "wheel_arc_err_frac": round_dp(err_frac, 6),
                "abs_expected_arc_m": round_dp(abs_expected_arc, 5),
                "abs_err_arc_m": round_dp(abs_err_arc, 5),
            }));
        }

        contacts.push(json!({
            "node": w.node,
            "contact_kind": "rolling",
            "start_s": times[0],
            "end_s": *times.last().unwrap(),
            "abs_expected_arc_m": round_dp(abs_expected_arc, 5),
            "abs_err_arc_m": round_dp(abs_err_arc, 5),
            "wheel_arc_err_frac": round_dp(err_frac, 6),
            "observable": unobservable_code.is_none() && aliased_count == 0,
        }));
    }

    // 5. Quasi-static CoM support-polygon tip margin during pause/stationary frames
    let mut min_com_margin: Option<f64> = None;
    for fi in 0..nf {
        let mut ground_pts = Vec::new();
        for (ci, sc) in caps.support_chains.iter().enumerate() {
            if foot_states[ci].stance_flags[fi] {
                let p = rig.node_tip_world(sc.tip_idx, &world_frames[fi]);
                ground_pts.push(DVec2::new(p.x, p.z));
            }
        }
        for w in &caps.wheels {
            let p = world_frames[fi][w.node_idx].t;
            ground_pts.push(DVec2::new(p.x, p.z));
        }
        if !ground_pts.is_empty() {
            let mut m_tot = 0.0;
            let mut com_acc = DVec3::ZERO;
            for i in 0..n {
                let m = rig.nodes[i].mass_kg.unwrap_or(1.0).max(0.01);
                m_tot += m;
                com_acc += world_frames[fi][i].t * m;
            }
            let com = com_acc / m_tot;
            if let Some(margin) = support_polygon_margin(&ground_pts, DVec2::new(com.x, com.z)) {
                min_com_margin = Some(min_com_margin.map_or(margin, |prev| prev.min(margin)));
            }
        }
    }

    // 6. Joint limit check (unwrapped continuously across frames so 0..360 screws & gears never wrap-false-fail!)
    let mut max_joint_limit_violation_deg = 0.0f64;
    for i in 0..n {
        if let Some(ref j) = rig.nodes[i].joint {
            if let (Some(ax), Some((lo, hi))) = (j.axis_unit(), j.angular_limits_rad()) {
                let mut unwrapped = j.rest.unwrap_or(0.0).to_radians().clamp(lo, hi);
                let mut prev_raw = unwrapped;
                for fi in 0..nf {
                    let raw = local_delta_axis_angle(rig.rest_local[i].r, reconstructed[fi][i].r, ax);
                    if fi == 0 {
                        // Choose the 2*pi branch nearest to rest
                        let mut best = raw;
                        for k in -2..=2 {
                            let cand = raw + (k as f64) * 2.0 * PI;
                            if (cand - unwrapped).abs() < (best - unwrapped).abs() {
                                best = cand;
                            }
                        }
                        unwrapped = best;
                    } else {
                        unwrapped += wrap_pi(raw - prev_raw);
                    }
                    prev_raw = raw;
                    let viol = if unwrapped < lo {
                        (lo - unwrapped).to_degrees()
                    } else if unwrapped > hi {
                        (unwrapped - hi).to_degrees()
                    } else {
                        0.0
                    };
                    max_joint_limit_violation_deg = max_joint_limit_violation_deg.max(viol);
                }
            }
        }
    }

    // 7. Declared clearance pairs (honoring intended_contact: true — intended meshing/seating is never flagged as a collision!)
    let mut min_clearance_m: Option<f64> = None;
    let mut findings = wheel_findings;
    for cp in clearance_pairs {
        let (Some(&ia), Some(&ib)) = (rig.index_by_id.get(&cp.a), rig.index_by_id.get(&cp.b)) else {
            continue;
        };
        let ra = rig.node_bounds_radius_m(ia);
        let rb = rig.node_bounds_radius_m(ib);
        let mut pair_min = f64::INFINITY;
        for fi in 0..nf {
            let d = (world_frames[fi][ia].t - world_frames[fi][ib].t).length() - (ra + rb);
            if d < pair_min {
                pair_min = d;
            }
        }
        if pair_min.is_finite() {
            min_clearance_m = Some(min_clearance_m.map_or(pair_min, |p| p.min(pair_min)));
            if !cp.intended_contact && pair_min < cp.min_gap_m {
                findings.push(json!({
                    "code": "clearance_violation",
                    "pair": [cp.a, cp.b],
                    "min_gap_m": round_dp(pair_min, 5),
                    "required_gap_m": cp.min_gap_m,
                }));
            }
        }
    }

    // 8. Smoothness proxy (dimensionless jerk on root translation)
    let mut max_ldlj = 0.0f64;
    if nf >= 4 {
        let mut peak_v = 1e-4f64;
        let mut j2_int = 0.0f64;
        for fi in 1..(nf - 2) {
            let dt = (times[fi] - times[fi - 1]).max(1e-4);
            let p0 = world_frames[fi - 1][caps.root_idx].t;
            let p1 = world_frames[fi][caps.root_idx].t;
            let p2 = world_frames[fi + 1][caps.root_idx].t;
            let p3 = world_frames[fi + 2][caps.root_idx].t;
            let v1 = (p1 - p0).length() / dt;
            peak_v = peak_v.max(v1);
            let jerk = (p3 - 3.0 * p2 + 3.0 * p1 - p0) / (dt * dt * dt);
            j2_int += jerk.length_squared() * dt;
        }
        let d_cubed = duration_s.powi(3);
        let dlj = (d_cubed / (peak_v * peak_v)) * j2_int;
        max_ldlj = if dlj > 1.0 { dlj.ln() } else { 0.0 };
    }

    // 9. Discontinuous teleport & fixed non-root bone-length preservation checks
    let mut max_teleport_step_m = 0.0f64;
    let mut max_bone_length_drift_m = 0.0f64;
    for i in 0..n {
        let check_bone = must_preserve_bone_length(rig, i);
        if check_bone {
            for fi in 0..nf {
                let drift = (reconstructed[fi][i].t - rig.rest_local[i].t).length();
                if drift > max_bone_length_drift_m {
                    max_bone_length_drift_m = drift;
                }
                if drift > 0.0001 {
                    findings.push(json!({
                        "code": "bone_length_violation",
                        "node": rig.nodes[i].id,
                        "time_s": times[fi],
                        "drift_m": round_dp(drift, 6),
                    }));
                    break;
                }
            }
        }
        let mut prev_vel = 0.0f64;
        for fi in 1..nf {
            let dt = (times[fi] - times[fi - 1]).max(1e-6);
            let step_d = (world_frames[fi][i].t - world_frames[fi - 1][i].t).length();
            let vel = step_d / dt;
            if step_d > 0.08 && vel > 6.0 && (fi == 1 || vel > 3.5 * prev_vel.max(1.0)) {
                max_teleport_step_m = max_teleport_step_m.max(step_d);
                findings.push(json!({
                    "code": "discontinuous_teleport",
                    "node": rig.nodes[i].id,
                    "time_s": times[fi],
                    "step_m": round_dp(step_d, 5),
                    "vel_mps": round_dp(vel, 3),
                }));
                break;
            }
            prev_vel = vel;
        }
    }

    if max_stance_slip_mps > 0.015 {
        findings.push(json!({
            "code": "excessive_stance_slip",
            "max_stance_slip_mps": round_dp(max_stance_slip_mps, 5),
        }));
    }
    if quat_flips > 0 {
        findings.push(json!({ "code": "quat_flip", "count": quat_flips }));
    }
    if max_joint_limit_violation_deg > 0.25 {
        findings.push(json!({
            "code": "joint_limit_violation",
            "max_deg": round_dp(max_joint_limit_violation_deg, 4),
        }));
    }

    let lock_passed = lock_violations.is_empty();
    let checks_passed = lock_passed && findings.is_empty();

    let take_body = json!({
        "id": style.id,
        "label": style.label,
        "style": style.style,
        "duration_s": round_dp(duration_s, 6),
        "fps": round_dp(fps, 3),
        "root_motion_mode": root_motion_mode,
        "tracks": tracks,
        "contacts": contacts,
        "lock_report": {
            "passed": lock_passed,
            "max_pos_drift_m": round_dp(max_pos_drift_m, 6),
            "max_rot_drift_deg": round_dp(max_rot_drift_deg, 4),
            "interval_max_delta": round_dp(interval_max_delta, 6),
            "violations": lock_violations,
        },
        "checks": {
            "passed": checks_passed,
            "max_stance_slip_mps": round_dp(max_stance_slip_mps, 5),
            "max_cumulative_slip_m": round_dp(max_cumulative_slip_m, 5),
            "max_wheel_arc_err_frac": round_dp(max_wheel_arc_err_frac, 6),
            "min_clearance_m": min_clearance_m.map(|v| round_dp(v, 5)),
            "com_tip_margin_m": min_com_margin.map(|v| round_dp(v, 5)),
            "quat_flips": quat_flips,
            "max_joint_limit_violation_deg": round_dp(max_joint_limit_violation_deg, 4),
            "max_teleport_step_m": round_dp(max_teleport_step_m, 5),
            "max_bone_length_drift_m": round_dp(max_bone_length_drift_m, 6),
            "max_ldlj": round_dp(max_ldlj, 3),
            "findings": findings,
        },
    });
    let take_digest = sha256_canonical(&take_body);
    let mut out = take_body;
    out["take_digest"] = json!(take_digest);
    out
}
