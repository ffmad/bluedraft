//! Phase 5.3 Strengthened Pure-Rust Camera-First Constrained Motion Observation (`op: "observe_video_motion"`).
//! Zero external weights, zero CoreML, zero Python, zero FFmpeg.
//!
//! Guarantees:
//! 1. Camera-first separation via per-frame Cauchy-IRLS `SO(3)` pure rotation vs 2D homography;
//!    exact `R(t)^T` ray derotation removes camera pan so pure pan NEVER invents a joint or motion.
//! 2. Strict zero-leakage blind held-out split (`train = [..split]`, `held = [split..]`):
//!    every parameter (PCA axis, oscillation period/damping, stroke curve, model choice) is fitted
//!    strictly on `train` without seeing `held`, and must beat a static-hold baseline on `held`.
//!    Also supports explicit `predict_times_s` where callers withhold future observations completely.
//! 3. Calibrated rig-conditioned multi-joint articulated recovery (`camera_pose` + `rig`):
//!    traverses `rig.topo_order`, propagates solved parent 3D FK into children, solves bounded 1-DoF
//!    joints via 3D->2D reprojection, rejects foreshortened/unobservable axes, and emits reusable
//!    absolute LOCAL glTF `recovered_tracks` and `recovered_beats`.

use crate::types::{
    align_hemisphere, quat_from_slice, round_dp, round_quat, round_vec3, vec3_from_slice,
    CompiledRig, JointKind, LocalTrs, RigInput, TrackOutput, VIDEO_OBSERVE_SCHEMA,
};
use glam::{DMat3, DQuat, DVec2, DVec3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

#[derive(Debug, Clone, Deserialize)]
struct IntrinsicsIn {
    width: u32,
    height: u32,
    #[serde(default = "default_fov")]
    fov_deg: f64,
    #[serde(default)]
    fx: Option<f64>,
    #[serde(default)]
    fy: Option<f64>,
    #[serde(default)]
    cx: Option<f64>,
    #[serde(default)]
    cy: Option<f64>,
}
fn default_fov() -> f64 {
    58.0
}

#[derive(Debug, Clone, Deserialize)]
struct CameraPoseIn {
    position: [f64; 3],
    #[serde(default)]
    target: Option<[f64; 3]>,
    #[serde(default)]
    rotation: Option<[f64; 4]>,
    #[serde(default)]
    up: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Copy)]
struct PinholeCamera {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    pos: DVec3,
    right: DVec3,
    up: DVec3,
    forward: DVec3,
}

impl PinholeCamera {
    fn from_inputs(intr: &IntrinsicsIn, pose: &CameraPoseIn) -> Result<Self, String> {
        let max_dim = intr.width.max(intr.height) as f64;
        let f_def = (0.5 * max_dim) / (0.5 * intr.fov_deg.clamp(15.0, 140.0).to_radians()).tan();
        let fx = intr.fx.filter(|v| v.is_finite() && *v > 1.0).unwrap_or(f_def);
        let fy = intr.fy.filter(|v| v.is_finite() && *v > 1.0).unwrap_or(fx);
        let cx = intr.cx.filter(|v| v.is_finite()).unwrap_or(intr.width as f64 * 0.5);
        let cy = intr.cy.filter(|v| v.is_finite()).unwrap_or(intr.height as f64 * 0.5);
        let pos = vec3_from_slice(&pose.position)?;

        let (right, up, forward) = if let Some(tgt_arr) = pose.target {
            let tgt = vec3_from_slice(&tgt_arr)?;
            let fwd = (tgt - pos).normalize_or_zero();
            if fwd.length_squared() < 0.5 {
                return Err("camera_pose target coincides with position".into());
            }
            let up_hint = pose
                .up
                .map(|a| vec3_from_slice(&a))
                .transpose()?
                .unwrap_or(DVec3::Y)
                .normalize_or_zero();
            let mut r = fwd.cross(up_hint).normalize_or_zero();
            if r.length_squared() < 0.5 {
                r = fwd.cross(DVec3::Z).normalize_or_zero();
            }
            let u = r.cross(fwd).normalize_or_zero();
            (r, u, fwd)
        } else if let Some(q_arr) = pose.rotation {
            let q = quat_from_slice(&q_arr)?;
            // Standard glTF camera frame: local -Z forward, +X right, +Y up
            let r = (q * DVec3::X).normalize_or_zero();
            let u = (q * DVec3::Y).normalize_or_zero();
            let fwd = (q * (-DVec3::Z)).normalize_or_zero();
            (r, u, fwd)
        } else {
            return Err("camera_pose requires either 'target' or 'rotation'".into());
        };

        Ok(Self {
            fx,
            fy,
            cx,
            cy,
            pos,
            right,
            up,
            forward,
        })
    }

    fn project(&self, p_world: DVec3) -> Option<DVec2> {
        let d = p_world - self.pos;
        let zc = d.dot(self.forward);
        if !zc.is_finite() || zc <= 1e-4 {
            return None;
        }
        let xc = d.dot(self.right);
        let yc = d.dot(self.up);
        Some(DVec2::new(
            self.cx + self.fx * (xc / zc),
            self.cy - self.fy * (yc / zc),
        ))
    }
}

#[derive(Debug, Clone, Deserialize)]
struct BgTrackIn {
    #[allow(dead_code)]
    track_id: usize,
    /// `[time_or_frame_idx, u_px, v_px]`
    obs: Vec<[f64; 3]>,
}

#[derive(Debug, Clone, Deserialize)]
struct SubjectTrackIn {
    part_id: String,
    joint_id: String,
    /// `[time_s, u_px, v_px]`
    obs: Vec<[f64; 3]>,
    #[serde(default)]
    tip_local: Option<[f64; 3]>,
    #[serde(default)]
    occluded_frac: f64,
}

#[derive(Debug, Clone, Copy)]
enum TemporalModel {
    DampedOsc {
        period: f64,
        damp: f64,
        a: f64,
        b: f64,
        c: f64,
    },
    ExpStroke {
        c0: f64,
        c1: f64,
        rate: f64,
    },
    LinearRamp {
        c0: f64,
        slope: f64,
    },
}

impl TemporalModel {
    fn eval(&self, dt_from_t0: f64) -> f64 {
        match *self {
            TemporalModel::DampedOsc { period, damp, a, b, c } => {
                let w = 2.0 * PI / period;
                let env = (-0.5 * damp * dt_from_t0).exp();
                c + env * (a * (w * dt_from_t0).cos() + b * (w * dt_from_t0).sin())
            }
            TemporalModel::ExpStroke { c0, c1, rate } => {
                c0 + c1 * (1.0 - (-rate * dt_from_t0.max(0.0)).exp())
            }
            TemporalModel::LinearRamp { c0, slope } => c0 + slope * dt_from_t0,
        }
    }

    fn name(&self) -> &'static str {
        match self {
            TemporalModel::DampedOsc { .. } => "damped_oscillation",
            TemporalModel::ExpStroke { .. } => "constrained_1dof_stroke",
            TemporalModel::LinearRamp { .. } => "constrained_1dof_ramp",
        }
    }
}

fn solve_linear(a_in: &[f64], b_in: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for k in 0..n {
        let mut piv = k;
        let mut max_v = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > max_v {
                max_v = v;
                piv = i;
            }
        }
        if !max_v.is_finite() || max_v < 1e-12 {
            return None;
        }
        if piv != k {
            for j in k..n {
                a.swap(k * n + j, piv * n + j);
            }
            b.swap(k, piv);
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let f = a[i * n + k] / diag;
            a[i * n + k] = 0.0;
            for j in (k + 1)..n {
                a[i * n + j] -= f * a[k * n + j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i * n + j] * x[j];
        }
        x[i] = s / a[i * n + i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

fn project_so3(m: DMat3) -> DMat3 {
    let mut x = m;
    for _ in 0..10 {
        let det = x.determinant();
        if !det.is_finite() || det.abs() < 1e-12 {
            return DMat3::IDENTITY;
        }
        x = (x + x.inverse().transpose()) * 0.5;
    }
    if x.determinant() < 0.0 {
        x = DMat3::from_cols(x.x_axis, x.y_axis, -x.z_axis);
    }
    x
}

fn fit_homography_w(pts: &[(DVec2, DVec2)], w: &[f64]) -> Option<DMat3> {
    let mut ata = [0.0f64; 64];
    let mut atb = [0.0f64; 8];
    for (&(p, q), &wt) in pts.iter().zip(w.iter()) {
        let rows = [
            ([p.x, p.y, 1.0, 0.0, 0.0, 0.0, -p.x * q.x, -p.y * q.x], q.x),
            ([0.0, 0.0, 0.0, p.x, p.y, 1.0, -p.x * q.y, -p.y * q.y], q.y),
        ];
        for (r, y) in rows {
            for i in 0..8 {
                atb[i] += wt * r[i] * y;
                for j in 0..8 {
                    ata[i * 8 + j] += wt * r[i] * r[j];
                }
            }
        }
    }
    let c = solve_linear(&ata, &atb, 8)?;
    Some(DMat3::from_cols(
        DVec3::new(c[0], c[3], c[6]),
        DVec3::new(c[1], c[4], c[7]),
        DVec3::new(c[2], c[5], 1.0),
    ))
}

fn fit_rotation_w(pts: &[(DVec2, DVec2)], w: &[f64]) -> Option<DMat3> {
    let mut cross = DMat3::ZERO;
    for (&(p, q), &wt) in pts.iter().zip(w.iter()) {
        let u = p.extend(1.0).normalize();
        let v = q.extend(1.0).normalize() * wt;
        cross += DMat3::from_cols(v * u.x, v * u.y, v * u.z);
    }
    Some(project_so3(cross))
}

fn cauchy_fit_matrix(
    pts: &[(DVec2, DVec2)],
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    solver: fn(&[(DVec2, DVec2)], &[f64]) -> Option<DMat3>,
) -> Option<(DMat3, f64)> {
    if pts.len() < 8 {
        return None;
    }
    let norm: Vec<(DVec2, DVec2)> = pts
        .iter()
        .map(|&(p, q)| {
            (
                DVec2::new((p.x - cx) / fx, (p.y - cy) / fy),
                DVec2::new((q.x - cx) / fx, (q.y - cy) / fy),
            )
        })
        .collect();
    let mut w = vec![1.0; norm.len()];
    let mut last_errs = vec![0.0; norm.len()];
    let mut last_h = DMat3::IDENTITY;
    for scale in [12.0, 6.0, 3.0, 1.5] {
        let h = solver(&norm, &w)?;
        last_h = h;
        for (i, &(p, q)) in norm.iter().enumerate() {
            let y = h * p.extend(1.0);
            if !y.is_finite() || y.z <= 1e-6 {
                return None;
            }
            let err = DVec2::new((y.x / y.z - q.x) * fx, (y.y / y.z - q.y) * fy).length();
            last_errs[i] = err;
            w[i] = 1.0 / (1.0 + (err / scale).powi(2));
        }
    }
    last_errs.sort_by(f64::total_cmp);
    Some((last_h, last_errs[last_errs.len() / 2]))
}

/// Derotate a pixel observation `(u, v)` back to frame-0 orientation using exact `R(t)^T`.
fn derotate_pixel(px: DVec2, r_0_to_t: DMat3, fx: f64, fy: f64, cx: f64, cy: f64) -> DVec2 {
    let ray_t = DVec3::new((px.x - cx) / fx, (px.y - cy) / fy, 1.0);
    let ray_0 = r_0_to_t.transpose() * ray_t;
    if !ray_0.is_finite() || ray_0.z.abs() < 1e-6 {
        return px;
    }
    DVec2::new(cx + fx * (ray_0.x / ray_0.z), cy + fy * (ray_0.y / ray_0.z))
}

fn interpolate_cam_rotation(rot_curve: &[(f64, DQuat)], t: f64) -> DMat3 {
    if rot_curve.is_empty() {
        return DMat3::IDENTITY;
    }
    if rot_curve.len() == 1 || t <= rot_curve[0].0 {
        return DMat3::from_quat(rot_curve[0].1);
    }
    let last = rot_curve.last().unwrap();
    if t >= last.0 {
        return DMat3::from_quat(last.1);
    }
    for w in rot_curve.windows(2) {
        if t >= w[0].0 && t <= w[1].0 {
            let span = (w[1].0 - w[0].0).max(1e-9);
            let u = ((t - w[0].0) / span).clamp(0.0, 1.0);
            let q0 = w[0].1;
            let mut q1 = w[1].1;
            if q0.dot(q1) < 0.0 {
                q1 = -q1;
            }
            return DMat3::from_quat(q0.slerp(q1, u).normalize());
        }
    }
    DMat3::from_quat(last.1)
}

/// Fit damped oscillation STRICTLY on `train` prefix (coarse + local fine search; ZERO access to held-out data!).
fn fit_damped_osc_train_only(train: &[(f64, f64)], min_amp: f64) -> Option<(TemporalModel, f64)> {
    if train.len() < 10 {
        return None;
    }
    let solve_pd = |period: f64, damp: f64| -> Option<(f64, f64, f64, f64)> {
        let omega = 2.0 * PI / period;
        let mut ata = [0.0f64; 9];
        let mut atb = [0.0f64; 3];
        for &(t, x) in train {
            let env = (-0.5 * damp * t).exp();
            let r = [env * (omega * t).cos(), env * (omega * t).sin(), 1.0];
            for i in 0..3 {
                atb[i] += r[i] * x;
                for j in 0..3 {
                    ata[i * 3 + j] += r[i] * r[j];
                }
            }
        }
        let sol = solve_linear(&ata, &atb, 3)?;
        let mse = train
            .iter()
            .map(|&(t, x)| {
                let env = (-0.5 * damp * t).exp();
                let pred = sol[2] + env * (sol[0] * (omega * t).cos() + sol[1] * (omega * t).sin());
                (x - pred).powi(2)
            })
            .sum::<f64>()
            / (train.len() as f64);
        Some((mse, sol[0], sol[1], sol[2]))
    };

    let mut best_mse = f64::INFINITY;
    let mut best = (1.0, 0.1, 0.0, 0.0, 0.0);

    // Stage 1: coarse grid
    for p_step in 0..56 {
        let period = 0.30 + (p_step as f64) * 0.06;
        for d_step in 0..16 {
            let damp = (d_step as f64) * 0.055;
            if let Some((mse, a, b, c)) = solve_pd(period, damp) {
                if mse < best_mse {
                    best_mse = mse;
                    best = (period, damp, a, b, c);
                }
            }
        }
    }
    // Stage 2: local refinement around coarse optimum
    let (p0, d0, _, _, _) = best;
    for pi in -6..=6 {
        let period = (p0 + (pi as f64) * 0.01).max(0.20);
        for di in -5..=5 {
            let damp = (d0 + (di as f64) * 0.012).max(0.0);
            if let Some((mse, a, b, c)) = solve_pd(period, damp) {
                if mse < best_mse {
                    best_mse = mse;
                    best = (period, damp, a, b, c);
                }
            }
        }
    }

    let (period, damp, a, b, c) = best;
    let amp = a.hypot(b);
    if !best_mse.is_finite() || amp < min_amp {
        return None;
    }
    // Guard against fitting a half-period disguised as a monotonic line: require train span >= 0.75 * period
    let t_span = (train.last().unwrap().0 - train.first().unwrap().0).max(1e-6);
    if t_span < 0.75 * period {
        return None;
    }
    Some((
        TemporalModel::DampedOsc {
            period,
            damp,
            a,
            b,
            c,
        },
        best_mse.sqrt(),
    ))
}

/// Fit smooth 1-DoF actuation stroke (`ExpStroke` vs `LinearRamp`) STRICTLY on `train` prefix!
fn fit_stroke_train_only(train: &[(f64, f64)], min_excursion: f64) -> Option<(TemporalModel, f64)> {
    if train.len() < 8 {
        return None;
    }
    let min_v = train.iter().map(|&(_, v)| v).fold(f64::INFINITY, f64::min);
    let max_v = train.iter().map(|&(_, v)| v).fold(f64::NEG_INFINITY, f64::max);
    if (max_v - min_v) < min_excursion {
        return None;
    }

    // 1. Linear ramp `c0 + slope * t`
    let mut best_model: Option<(TemporalModel, f64)> = None;
    {
        let mut ata = [0.0f64; 4];
        let mut atb = [0.0f64; 2];
        for &(t, x) in train {
            let r = [1.0, t];
            for i in 0..2 {
                atb[i] += r[i] * x;
                for j in 0..2 {
                    ata[i * 2 + j] += r[i] * r[j];
                }
            }
        }
        if let Some(sol) = solve_linear(&ata, &atb, 2) {
            let mse = train
                .iter()
                .map(|&(t, x)| (x - (sol[0] + sol[1] * t)).powi(2))
                .sum::<f64>()
                / (train.len() as f64);
            if mse.is_finite() {
                best_model = Some((
                    TemporalModel::LinearRamp {
                        c0: sol[0],
                        slope: sol[1],
                    },
                    mse.sqrt(),
                ));
            }
        }
    }

    // 2. Saturating exponential actuation `c0 + c1 * (1 - exp(-rate * t))`
    for step in 1..=40 {
        let rate = 0.15 * (step as f64);
        let mut ata = [0.0f64; 4];
        let mut atb = [0.0f64; 2];
        for &(t, x) in train {
            let b1 = 1.0 - (-rate * t.max(0.0)).exp();
            let r = [1.0, b1];
            for i in 0..2 {
                atb[i] += r[i] * x;
                for j in 0..2 {
                    ata[i * 2 + j] += r[i] * r[j];
                }
            }
        }
        if let Some(sol) = solve_linear(&ata, &atb, 2) {
            let rmse = (train
                .iter()
                .map(|&(t, x)| {
                    let pred = sol[0] + sol[1] * (1.0 - (-rate * t.max(0.0)).exp());
                    (x - pred).powi(2)
                })
                .sum::<f64>()
                / (train.len() as f64))
                .sqrt();
            if rmse.is_finite()
                && best_model
                    .as_ref()
                    .is_none_or(|&(_, prev_rmse)| rmse < prev_rmse * 0.98)
            {
                best_model = Some((
                    TemporalModel::ExpStroke {
                        c0: sol[0],
                        c1: sol[1],
                        rate,
                    },
                    rmse,
                ));
            }
        }
    }

    best_model
}

fn apply_joint_value(rig: &CompiledRig, idx: usize, kind: JointKind, axis: DVec3, val: f64, locals: &mut [LocalTrs]) {
    let rest = rig.rest_local[idx];
    match kind {
        JointKind::Slide => {
            locals[idx].t = rest.t + axis * val;
        }
        _ => {
            locals[idx].r = (rest.r * DQuat::from_axis_angle(axis, val)).normalize();
        }
    }
}

fn tip_world_with_override(rig: &CompiledRig, idx: usize, world: &[LocalTrs], tip_override: Option<DVec3>) -> DVec3 {
    if let Some(tl) = tip_override {
        world[idx].transform_point(tl)
    } else {
        rig.node_tip_world(idx, world)
    }
}

/// Solve bounded 1-DoF joint coordinate `q` in `[lo, hi]` minimizing 2D camera reprojection error
/// via global coarse sampling + golden-section refinement.
#[allow(clippy::too_many_arguments)]
fn solve_1dof_reproj(
    rig: &CompiledRig,
    idx: usize,
    kind: JointKind,
    axis: DVec3,
    lo: f64,
    hi: f64,
    base_locals: &[LocalTrs],
    tip_override: Option<DVec3>,
    cam: &PinholeCamera,
    target_px: DVec2,
) -> Option<(f64, f64)> {
    let eval_err2 = |q: f64| -> f64 {
        let mut loc = base_locals.to_vec();
        apply_joint_value(rig, idx, kind, axis, q, &mut loc);
        let w = rig.fk_world(&loc, LocalTrs::default());
        let tip = tip_world_with_override(rig, idx, &w, tip_override);
        match cam.project(tip) {
            Some(p) => (p - target_px).length_squared(),
            None => 1e12,
        }
    };

    let n_grid = 28usize;
    let mut best_q = lo;
    let mut best_e = f64::INFINITY;
    let step = (hi - lo) / (n_grid as f64);
    for g in 0..=n_grid {
        let q = lo + (g as f64) * step;
        let e = eval_err2(q);
        if e < best_e {
            best_e = e;
            best_q = q;
        }
    }
    if !best_e.is_finite() || best_e >= 1e11 {
        return None;
    }

    // Golden-section refinement on [best_q - step, best_q + step] clamped to [lo, hi]
    let mut a = (best_q - step).max(lo);
    let mut b = (best_q + step).min(hi);
    let phi = 0.618_033_988_749_895;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = eval_err2(c);
    let mut fd = eval_err2(d);
    for _ in 0..22 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = eval_err2(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = eval_err2(d);
        }
    }
    let q_opt = 0.5 * (a + b);
    let err_px = eval_err2(q_opt).sqrt();
    Some((q_opt, err_px))
}

fn sample_track_2d(obs: &[(f64, DVec2)], t: f64) -> Option<DVec2> {
    if obs.is_empty() {
        return None;
    }
    if t <= obs[0].0 {
        return Some(obs[0].1);
    }
    let last = obs.last().unwrap();
    if t >= last.0 {
        return Some(last.1);
    }
    for w in obs.windows(2) {
        if t >= w[0].0 && t <= w[1].0 {
            let span = (w[1].0 - w[0].0).max(1e-9);
            let u = ((t - w[0].0) / span).clamp(0.0, 1.0);
            return Some(w[0].1.lerp(w[1].1, u));
        }
    }
    Some(last.1)
}

fn single_target(k: &str, v: f64) -> Value {
    let mut m = serde_json::Map::new();
    m.insert(k.to_string(), json!(v));
    Value::Object(m)
}

pub fn run_observe_video_motion(request: &Value) -> Result<Value, String> {
    let intr: IntrinsicsIn = match request.get("intrinsics") {
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| format!("invalid intrinsics: {e}"))?,
        None => IntrinsicsIn {
            width: 640,
            height: 360,
            fov_deg: 58.0,
            fx: None,
            fy: None,
            cx: None,
            cy: None,
        },
    };
    let max_dim = intr.width.max(intr.height) as f64;
    let f_def = (0.5 * max_dim) / (0.5 * intr.fov_deg.clamp(15.0, 140.0).to_radians()).tan();
    let fx = intr.fx.filter(|v| v.is_finite() && *v > 1.0).unwrap_or(f_def);
    let fy = intr.fy.filter(|v| v.is_finite() && *v > 1.0).unwrap_or(fx);
    let cx = intr.cx.filter(|v| v.is_finite()).unwrap_or(intr.width as f64 * 0.5);
    let cy = intr.cy.filter(|v| v.is_finite()).unwrap_or(intr.height as f64 * 0.5);

    let cam_opt = match request.get("camera_pose") {
        Some(v) if !v.is_null() => {
            let pose: CameraPoseIn =
                serde_json::from_value(v.clone()).map_err(|e| format!("invalid camera_pose: {e}"))?;
            Some(PinholeCamera::from_inputs(&intr, &pose)?)
        }
        _ => None,
    };

    let heldout_frac = request
        .get("heldout_frac")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(0.20, 0.45))
        .unwrap_or(0.33);
    let predict_times: Vec<f64> = request
        .get("predict_times_s")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    let assume_static_cam = request
        .get("assume_static_camera")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let rig_opt = match request.get("rig") {
        Some(v) if !v.is_null() => {
            let r_in: RigInput = serde_json::from_value(v.clone()).map_err(|e| format!("invalid rig: {e}"))?;
            Some(CompiledRig::compile(&r_in)?)
        }
        _ => None,
    };

    let bg_tracks: Vec<BgTrackIn> = request
        .get("background_tracks")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();
    let subj_tracks: Vec<SubjectTrackIn> = request
        .get("subject_tracks")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();

    // 1. Camera-first separation on background feature tracks (supports multi-frame per-timestamp SO(3) rotation!)
    let mut pairs_fl: Vec<(DVec2, DVec2)> = Vec::new();
    let mut flows: Vec<f64> = Vec::new();
    let mut per_time_pairs: BTreeMap<i64, (f64, Vec<(DVec2, DVec2)>)> = BTreeMap::new();
    let mut bg_t0 = f64::INFINITY;
    let mut bg_t1 = f64::NEG_INFINITY;

    for tr in &bg_tracks {
        if tr.obs.len() >= 2 {
            let first = tr.obs.first().unwrap();
            let last = tr.obs.last().unwrap();
            bg_t0 = bg_t0.min(first[0]);
            bg_t1 = bg_t1.max(last[0]);
            let p0 = DVec2::new(first[1], first[2]);
            let q_last = DVec2::new(last[1], last[2]);
            pairs_fl.push((p0, q_last));
            flows.push(p0.distance(q_last));
            for o in &tr.obs[1..] {
                let key = (o[0] * 1000.0).round() as i64;
                let entry = per_time_pairs.entry(key).or_insert_with(|| (o[0], Vec::new()));
                entry.1.push((p0, DVec2::new(o[1], o[2])));
            }
        }
    }
    flows.sort_by(f64::total_cmp);
    let med_flow = if flows.is_empty() { 0.0 } else { flows[flows.len() / 2] };

    let mut cam_rot_curve: Vec<(f64, DQuat)> = Vec::new();
    let mut per_frame_rot_used = false;
    let (cam_class, rot_err, hom_err) = if pairs_fl.len() < 8 {
        if bg_tracks.is_empty() {
            ("static", 0.0, 0.0)
        } else {
            ("inconclusive", 99.0, 99.0)
        }
    } else if med_flow < 1.5 {
        ("static", 0.0, 0.0)
    } else {
        let rot_fit = cauchy_fit_matrix(&pairs_fl, fx, fy, cx, cy, fit_rotation_w);
        let hom_fit = cauchy_fit_matrix(&pairs_fl, fx, fy, cx, cy, fit_homography_w);
        let re = rot_fit.map_or(99.0, |(_, e)| e);
        let he = hom_fit.map_or(99.0, |(_, e)| e);
        let tol = (0.004 * max_dim).clamp(1.5, 4.0);
        if re <= tol {
            // Build per-timestamp SO(3) rotation curve for exact ray derotation across non-linear pans!
            cam_rot_curve.push((bg_t0, DQuat::IDENTITY));
            for (_, (t_k, pts_k)) in &per_time_pairs {
                if pts_k.len() >= 8 {
                    if let Some((r_k, _)) = cauchy_fit_matrix(pts_k, fx, fy, cx, cy, fit_rotation_w) {
                        let q_k = DQuat::from_mat3(&r_k).normalize();
                        cam_rot_curve.push((*t_k, q_k));
                    }
                }
            }
            if cam_rot_curve.len() <= 2 {
                if let Some((r_end, _)) = rot_fit {
                    cam_rot_curve.clear();
                    cam_rot_curve.push((bg_t0, DQuat::IDENTITY));
                    cam_rot_curve.push((bg_t1.max(bg_t0 + 1e-6), DQuat::from_mat3(&r_end).normalize()));
                }
            } else {
                per_frame_rot_used = true;
            }
            ("rotation_consistent", re, he)
        } else if he <= tol {
            ("planar_or_distant", re, he)
        } else {
            ("depth_variation", re, he)
        }
    };

    // Helper: derotate a subject track point at time `t` using SO(3) camera rotation when pure pan detected
    let derotate_subject = |obs: &[[f64; 3]]| -> Vec<(f64, DVec2)> {
        if cam_rot_curve.len() >= 2 && !obs.is_empty() {
            let st0 = obs.first().unwrap()[0];
            let st1 = obs.last().unwrap()[0];
            let s_span = (st1 - st0).max(1e-6);
            let b_span = (bg_t1 - bg_t0).max(1e-6);
            // If bg track timestamps look like frame indices vs seconds, map linearly when ranges differ
            let direct_time = (st0 - bg_t0).abs() <= 0.5 && (st1 - bg_t1).abs() <= 0.5;
            obs.iter()
                .map(|o| {
                    let t_query = if direct_time {
                        o[0]
                    } else {
                        bg_t0 + ((o[0] - st0) / s_span).clamp(0.0, 1.0) * b_span
                    };
                    let r_mat = interpolate_cam_rotation(&cam_rot_curve, t_query);
                    let p_derot = derotate_pixel(DVec2::new(o[1], o[2]), r_mat, fx, fy, cx, cy);
                    (o[0], p_derot)
                })
                .collect()
        } else {
            obs.iter().map(|o| (o[0], DVec2::new(o[1], o[2]))).collect()
        }
    };

    let mut fitted_axes = Vec::new();
    let mut withheld_axes = Vec::new();
    let mut recovered_tracks: Vec<TrackOutput> = Vec::new();
    let mut recovered_beats = Vec::new();
    let mut eval_held_errs: Vec<f64> = Vec::new();
    let mut eval_base_errs: Vec<f64> = Vec::new();

    // Order subject tracks in rig topological parent->child order (unknown joints processed cleanly too)
    let mut track_by_joint: HashMap<&str, &SubjectTrackIn> = HashMap::new();
    let mut ordered_tracks: Vec<&SubjectTrackIn> = Vec::new();
    for st in &subj_tracks {
        track_by_joint.insert(st.joint_id.as_str(), st);
    }
    if let Some(ref rig) = rig_opt {
        for &idx in &rig.topo_order {
            if let Some(&st) = track_by_joint.get(rig.nodes[idx].id.as_str()) {
                ordered_tracks.push(st);
            }
        }
    }
    for st in &subj_tracks {
        if !ordered_tracks.iter().any(|x| x.joint_id == st.joint_id && x.part_id == st.part_id) {
            ordered_tracks.push(st);
        }
    }

    // Store solved parent joint temporal models (for calibrated 3D FK chain propagation!)
    // and derotated 2D tracks (for uncalibrated parent-relative subtraction!).
    let mut solved_3d_models: HashMap<usize, (JointKind, DVec3, f64, TemporalModel, f64, f64)> = HashMap::new();
    let mut solved_2d_tracks: HashMap<usize, Vec<(f64, DVec2)>> = HashMap::new();

    for st in ordered_tracks {
        let rig_joint_info = rig_opt.as_ref().and_then(|r| {
            let &idx = r.index_by_id.get(&st.joint_id)?;
            let j = r.nodes[idx].joint.as_ref()?;
            if j.kind == JointKind::Fixed {
                return None;
            }
            Some((r, idx, j))
        });

        let Some((rig, idx, joint)) = rig_joint_info else {
            let reason = if cam_class == "rotation_consistent" {
                "pure_pan_no_joint_invented"
            } else {
                "unknown_rig_joint_not_invented"
            };
            withheld_axes.push(json!({
                "part_id": st.part_id,
                "joint_id": st.joint_id,
                "reason": reason,
            }));
            continue;
        };

        if st.occluded_frac > 0.35 || st.obs.len() < 15 {
            withheld_axes.push(json!({
                "part_id": st.part_id,
                "joint_id": st.joint_id,
                "reason": "occluded_or_underdetermined",
            }));
            continue;
        }
        if cam_class == "inconclusive" && !assume_static_cam {
            withheld_axes.push(json!({
                "part_id": st.part_id,
                "joint_id": st.joint_id,
                "reason": "unverified_camera_motion",
            }));
            continue;
        }

        let derot_obs = derotate_subject(&st.obs);
        let t0 = derot_obs[0].0;
        let split = (((derot_obs.len() as f64) * (1.0 - heldout_frac)).round() as usize)
            .clamp(10, derot_obs.len() - 4);
        let split_time_s = derot_obs[split].0;
        let train_obs = &derot_obs[..split];
        let held_obs = &derot_obs[split..];

        // Check if derotated motion on train is purely camera noise (prevents inventing motion on pure pan!)
        let train_mean_px =
            train_obs.iter().fold(DVec2::ZERO, |acc, &(_, p)| acc + p) / (train_obs.len() as f64);
        let train_rms_px = (train_obs
            .iter()
            .map(|&(_, p)| (p - train_mean_px).length_squared())
            .sum::<f64>()
            / (train_obs.len() as f64))
            .sqrt();
        let noise_floor_px = if cam_class == "rotation_consistent" {
            (2.5_f64).max(1.8 * rot_err)
        } else {
            2.0
        };
        if train_rms_px < noise_floor_px {
            withheld_axes.push(json!({
                "part_id": st.part_id,
                "joint_id": st.joint_id,
                "reason": if cam_class == "rotation_consistent" {
                    "pure_pan_no_joint_invented"
                } else {
                    "negligible_part_motion"
                },
            }));
            continue;
        }

        // Branch A: CALIBRATED 3D RIG-CONDITIONED ARTICULATED RECOVERY (`camera_pose` supplied!)
        if let Some(ref cam) = cam_opt {
            let axis_l = joint.axis_unit().unwrap_or(DVec3::Z);
            let (lo, hi) = match joint.kind {
                JointKind::Slide => joint.linear_limits_m().unwrap_or((-0.5, 0.5)),
                _ => joint.angular_limits_rad().unwrap_or((-1.4, 1.4)),
            };
            let tip_override = st.tip_local.and_then(|a| vec3_from_slice(&a).ok());

            // Helper: build rig local pose at time `t` with all ALREADY-SOLVED ancestor joints applied
            let locals_with_ancestors = |t_abs: f64| -> Vec<LocalTrs> {
                let mut loc = rig.rest_local.clone();
                let mut anc_chain = Vec::new();
                let mut cur = rig.parent_idx[idx];
                while let Some(p) = cur {
                    anc_chain.push(p);
                    cur = rig.parent_idx[p];
                }
                for &p in anc_chain.iter().rev() {
                    if let Some(&(pk, pax, pt0, pmodel, plo, phi)) = solved_3d_models.get(&p) {
                        let q_p = pmodel.eval(t_abs - pt0).clamp(plo, phi);
                        apply_joint_value(rig, p, pk, pax, q_p, &mut loc);
                    }
                }
                loc
            };

            // 1. Foreshortening / optical-axis observability check!
            let eps = if joint.kind == JointKind::Slide { 0.01 } else { 0.05 };
            let rest_q = match joint.kind {
                JointKind::Slide => joint.rest.unwrap_or(0.0),
                _ => joint.rest.unwrap_or(0.0).to_radians(),
            };
            let q_m = (rest_q - eps).clamp(lo, hi);
            let q_p = (rest_q + eps).clamp(lo, hi);
            let mut loc_m = locals_with_ancestors(t0);
            let mut loc_p = loc_m.clone();
            apply_joint_value(rig, idx, joint.kind, axis_l, q_m, &mut loc_m);
            apply_joint_value(rig, idx, joint.kind, axis_l, q_p, &mut loc_p);
            let wm = rig.fk_world(&loc_m, LocalTrs::default());
            let wp = rig.fk_world(&loc_p, LocalTrs::default());
            let pm = cam.project(tip_world_with_override(rig, idx, &wm, tip_override));
            let pp = cam.project(tip_world_with_override(rig, idx, &wp, tip_override));
            let jac_px = match (pm, pp) {
                (Some(a), Some(b)) => a.distance(b) / (q_p - q_m).abs().max(1e-6),
                _ => 0.0,
            };
            let min_jac = if joint.kind == JointKind::Slide { 40.0 } else { 8.0 };
            if jac_px < min_jac {
                withheld_axes.push(json!({
                    "part_id": st.part_id,
                    "joint_id": st.joint_id,
                    "reason": "foreshortened_or_unobservable_axis",
                    "jacobian_px_per_unit": round_dp(jac_px, 3),
                }));
                continue;
            }

            // 2. Solve per-frame 1-DoF articulated coordinate STRICTLY on `train_obs` ONLY!
            let mut train_q: Vec<(f64, f64)> = Vec::with_capacity(train_obs.len());
            let mut train_err_sq_sum = 0.0f64;
            let mut solve_failed = false;
            for &(t_abs, px) in train_obs {
                let base_loc = locals_with_ancestors(t_abs);
                match solve_1dof_reproj(rig, idx, joint.kind, axis_l, lo, hi, &base_loc, tip_override, cam, px) {
                    Some((q, err_px)) => {
                        train_q.push((t_abs - t0, q));
                        train_err_sq_sum += err_px * err_px;
                    }
                    None => {
                        solve_failed = true;
                        break;
                    }
                }
            }
            if solve_failed || train_q.len() < 10 {
                withheld_axes.push(json!({
                    "part_id": st.part_id,
                    "joint_id": st.joint_id,
                    "reason": "reprojection_solve_failed",
                }));
                continue;
            }
            let min_q_amp = if joint.kind == JointKind::Slide { 0.008 } else { 0.03 };
            let osc_cand = fit_damped_osc_train_only(&train_q, min_q_amp);
            let stroke_cand = fit_stroke_train_only(&train_q, min_q_amp * 1.5);
            let chosen = match (osc_cand, stroke_cand) {
                (Some((m_o, e_o)), Some((m_s, e_s))) => {
                    if e_o <= e_s * 1.05 { Some(m_o) } else { Some(m_s) }
                }
                (Some((m_o, _)), None) => Some(m_o),
                (None, Some((m_s, _))) => Some(m_s),
                (None, None) => None,
            };
            let Some(model) = chosen else {
                withheld_axes.push(json!({
                    "part_id": st.part_id,
                    "joint_id": st.joint_id,
                    "reason": "weak_heldout_validation",
                }));
                continue;
            };

            // 3. BLIND held-out pixel reprojection evaluation (NEVER touched held_obs during fit!)
            let q_last_train = train_q.last().unwrap().1;
            let mut held_err_sq = 0.0f64;
            let mut base_err_sq = 0.0f64;
            let mut held_preds_json = Vec::with_capacity(held_obs.len());
            let mut px_min = DVec2::splat(f64::INFINITY);
            let mut px_max = DVec2::splat(f64::NEG_INFINITY);
            for &(_, p) in held_obs {
                px_min = px_min.min(p);
                px_max = px_max.max(p);
            }
            for &(t_abs, px_obs) in held_obs {
                let q_hat = model.eval(t_abs - t0).clamp(lo, hi);
                let mut loc_hat = locals_with_ancestors(t_abs);
                let mut loc_base = loc_hat.clone();
                apply_joint_value(rig, idx, joint.kind, axis_l, q_hat, &mut loc_hat);
                apply_joint_value(rig, idx, joint.kind, axis_l, q_last_train, &mut loc_base);
                let w_hat = rig.fk_world(&loc_hat, LocalTrs::default());
                let w_base = rig.fk_world(&loc_base, LocalTrs::default());
                let Some(p_hat) = cam.project(tip_world_with_override(rig, idx, &w_hat, tip_override)) else {
                    held_err_sq = 1e12;
                    break;
                };
                let p_base = cam
                    .project(tip_world_with_override(rig, idx, &w_base, tip_override))
                    .unwrap_or(train_obs.last().unwrap().1);
                held_err_sq += (p_hat - px_obs).length_squared();
                base_err_sq += (p_base - px_obs).length_squared();
                held_preds_json.push(json!([round_dp(t_abs, 5), round_dp(p_hat.x, 3), round_dp(p_hat.y, 3)]));
            }
            let fit_err_px = (train_err_sq_sum / (train_obs.len() as f64)).sqrt();
            let held_err_px = (held_err_sq / (held_obs.len() as f64)).sqrt();
            let base_err_px = (base_err_sq / (held_obs.len() as f64)).sqrt();
            let px_span = px_max.distance(px_min).max(train_rms_px * 2.0);
            let passed = held_err_px.is_finite()
                && held_err_px <= (3.5_f64).max(0.25 * px_span)
                && (base_err_px < 1.5 || held_err_px < 0.55 * base_err_px);

            if !passed {
                withheld_axes.push(json!({
                    "part_id": st.part_id,
                    "joint_id": st.joint_id,
                    "reason": "weak_heldout_validation",
                    "heldout_err_px": round_dp(held_err_px, 3),
                    "heldout_baseline_err_px": round_dp(base_err_px, 3),
                }));
                continue;
            }

            // Record solved parent model for downstream articulated children!
            solved_3d_models.insert(idx, (joint.kind, axis_l, t0, model, lo, hi));
            eval_held_errs.push(held_err_px);
            eval_base_errs.push(base_err_px);

            // Emit reusable LOCAL glTF track over all sample timestamps + optional blind `predict_times_s`
            let times: Vec<f64> = derot_obs.iter().map(|&(t, _)| round_dp(t, 5)).collect();
            let q_vals: Vec<f64> = derot_obs
                .iter()
                .map(|&(t, _)| model.eval(t - t0).clamp(lo, hi))
                .collect();
            let q_abs_max = q_vals.iter().map(|v| v.abs()).fold(1e-6, f64::max);
            let norm_traj: Vec<f64> = q_vals.iter().map(|&v| round_dp(v / q_abs_max, 5)).collect();
            let pred_samples: Vec<Value> = predict_times
                .iter()
                .filter(|t| t.is_finite())
                .map(|&t| json!([round_dp(t, 5), round_dp(model.eval(t - t0).clamp(lo, hi), 6)]))
                .collect();

            if joint.kind == JointKind::Slide {
                let vals: Vec<Vec<f64>> = q_vals
                    .iter()
                    .map(|&q| round_vec3(rig.rest_local[idx].t + axis_l * q, 6).to_vec())
                    .collect();
                recovered_tracks.push(TrackOutput {
                    node: rig.nodes[idx].id.clone(),
                    path: "translation".into(),
                    times: times.clone(),
                    values: vals,
                });
            } else {
                let mut prev_q = rig.rest_local[idx].r;
                let mut vals = Vec::with_capacity(q_vals.len());
                for &q in &q_vals {
                    let cur_q = (rig.rest_local[idx].r * DQuat::from_axis_angle(axis_l, q)).normalize();
                    let aligned = align_hemisphere(cur_q, prev_q);
                    prev_q = aligned;
                    vals.push(round_quat(aligned, 6).to_vec());
                }
                recovered_tracks.push(TrackOutput {
                    node: rig.nodes[idx].id.clone(),
                    path: "rotation".into(),
                    times: times.clone(),
                    values: vals,
                });
            }

            let mut ax_obj = json!({
                "part_id": st.part_id,
                "joint_id": st.joint_id,
                "kind": format!("{:?}", joint.kind).to_ascii_lowercase(),
                "model": model.name(),
                "calibrated_3d": true,
                "fit_err_px": round_dp(fit_err_px, 3),
                "heldout_err_px": round_dp(held_err_px, 3),
                "heldout_baseline_err_px": round_dp(base_err_px, 3),
                "blind_split_time_s": round_dp(split_time_s, 5),
                "times": times,
                "values_rad_or_m": q_vals.iter().map(|&v| round_dp(v, 5)).collect::<Vec<_>>(),
                "normalized_trajectory": norm_traj,
                "heldout_predictions": held_preds_json,
            });
            if !pred_samples.is_empty() {
                ax_obj["predicted_samples"] = json!(pred_samples);
            }
            let t_end = *derot_obs.last().map(|(t, _)| t).unwrap_or(&t0);
            match model {
                TemporalModel::DampedOsc { period, damp, a, b, .. } => {
                    ax_obj["period_s"] = json!(round_dp(period, 4));
                    ax_obj["cadence_hz"] = json!(round_dp(1.0 / period, 4));
                    ax_obj["damping"] = json!(round_dp(damp, 4));
                    let peak_target = if joint.kind == JointKind::Slide {
                        round_dp(a.hypot(b), 5)
                    } else {
                        round_dp(a.hypot(b).to_degrees(), 3)
                    };
                    recovered_beats.push(json!({
                        "id": format!("rec_{}", st.joint_id),
                        "kind": "oscillate",
                        "start_s": round_dp(t0, 5),
                        "end_s": round_dp(t_end, 5),
                        "joint_targets": single_target(&st.joint_id, peak_target),
                        "period_s": round_dp(period, 4),
                        "cadence_hz": round_dp(1.0 / period, 4),
                        "damping": round_dp(damp, 4),
                    }));
                }
                _ => {
                    let final_q = *q_vals.last().unwrap_or(&0.0);
                    let tgt = if joint.kind == JointKind::Slide {
                        round_dp(final_q, 5)
                    } else {
                        round_dp(final_q.to_degrees(), 3)
                    };
                    ax_obj["duration_s"] = json!(round_dp((t_end - t0).max(0.0), 4));
                    recovered_beats.push(json!({
                        "id": format!("rec_{}", st.joint_id),
                        "kind": "actuate",
                        "start_s": round_dp(t0, 5),
                        "end_s": round_dp(t_end, 5),
                        "joint_targets": single_target(&st.joint_id, tgt),
                    }));
                }
            }
            fitted_axes.push(ax_obj);
            continue;
        }

        // Branch B: UNCALIBRATED 2D FALLBACK (strict train-only PCA + parent-relative subtraction + blind held-out!)
        // Subtract already-observed parent 2D track displacement if an ancestor was tracked!
        let parent_2d = {
            let mut found = None;
            let mut cur = rig.parent_idx[idx];
            while let Some(p) = cur {
                if let Some(tr_p) = solved_2d_tracks.get(&p) {
                    found = Some(tr_p);
                    break;
                }
                cur = rig.parent_idx[p];
            }
            found
        };
        let rel_obs: Vec<(f64, DVec2)> = if let Some(ptr) = parent_2d {
            let p0 = ptr[0].1;
            derot_obs
                .iter()
                .map(|&(t, p)| {
                    let dp_par = sample_track_2d(ptr, t).map_or(DVec2::ZERO, |pp| pp - p0);
                    (t, p - dp_par)
                })
                .collect()
        } else {
            derot_obs.clone()
        };

        let train_rel = &rel_obs[..split];
        let held_rel = &rel_obs[split..];

        // Compute PCA principal 1-D axis STRICTLY on `train_rel` ONLY (ZERO held-out leakage!)
        let mean_train =
            train_rel.iter().fold(DVec2::ZERO, |acc, &(_, p)| acc + p) / (train_rel.len() as f64);
        let mut sxx = 0.0;
        let mut syy = 0.0;
        let mut sxy = 0.0;
        for &(_, p) in train_rel {
            let d = p - mean_train;
            sxx += d.x * d.x;
            syy += d.y * d.y;
            sxy += d.x * d.y;
        }
        let tr_v = sxx + syy;
        let disc = ((sxx - syy).powi(2) + 4.0 * sxy * sxy).sqrt();
        let lam1 = 0.5 * (tr_v + disc);
        if lam1 < 16.0 {
            withheld_axes.push(json!({
                "part_id": st.part_id,
                "joint_id": st.joint_id,
                "reason": if cam_class == "rotation_consistent" {
                    "pure_pan_no_joint_invented"
                } else {
                    "negligible_part_motion"
                },
            }));
            continue;
        }
        let axis2 = if sxy.abs() > 1e-9 {
            DVec2::new(lam1 - syy, sxy).normalize()
        } else if sxx >= syy {
            DVec2::X
        } else {
            DVec2::Y
        };

        let train_1d: Vec<(f64, f64)> = train_rel
            .iter()
            .map(|&(t, p)| (t - t0, (p - mean_train).dot(axis2)))
            .collect();

        let osc_cand = fit_damped_osc_train_only(&train_1d, 2.5);
        let stroke_cand = fit_stroke_train_only(&train_1d, 6.0);
        let chosen = match (osc_cand, stroke_cand) {
            (Some((m_o, e_o)), Some((m_s, e_s))) => {
                if e_o <= e_s * 1.05 { Some((m_o, e_o)) } else { Some((m_s, e_s)) }
            }
            (Some(o), None) => Some(o),
            (None, Some(s)) => Some(s),
            (None, None) => None,
        };
        let Some((model, fit_err_px)) = chosen else {
            withheld_axes.push(json!({
                "part_id": st.part_id,
                "joint_id": st.joint_id,
                "reason": "weak_heldout_validation",
            }));
            continue;
        };

        // True blind held-out evaluation in 2D pixels against held_rel!
        let last_train_p = train_rel.last().unwrap().1;
        let mut held_err_sq = 0.0f64;
        let mut base_err_sq = 0.0f64;
        let mut held_preds_json = Vec::with_capacity(held_rel.len());
        let mut proj_min = f64::INFINITY;
        let mut proj_max = f64::NEG_INFINITY;
        for &(_, v) in &train_1d {
            proj_min = proj_min.min(v);
            proj_max = proj_max.max(v);
        }
        for &(t_abs, p_obs) in held_rel {
            let s_hat = model.eval(t_abs - t0);
            let p_hat = mean_train + axis2 * s_hat;
            held_err_sq += (p_hat - p_obs).length_squared();
            base_err_sq += (last_train_p - p_obs).length_squared();
            held_preds_json.push(json!([round_dp(t_abs, 5), round_dp(p_hat.x, 3), round_dp(p_hat.y, 3)]));
        }
        let held_err_px = (held_err_sq / (held_rel.len() as f64)).sqrt();
        let base_err_px = (base_err_sq / (held_rel.len() as f64)).sqrt();
        let amp_span = (proj_max - proj_min).max(1.0);
        let passed = held_err_px.is_finite()
            && held_err_px <= (4.0_f64).max(0.28 * amp_span)
            && (base_err_px < 1.5 || held_err_px < 0.55 * base_err_px);

        if !passed {
            withheld_axes.push(json!({
                "part_id": st.part_id,
                "joint_id": st.joint_id,
                "reason": "weak_heldout_validation",
                "heldout_err_px": round_dp(held_err_px, 3),
                "heldout_baseline_err_px": round_dp(base_err_px, 3),
            }));
            continue;
        }

        // Store model-predicted parent 2D curve (never raw held-out pixels!) so downstream
        // children stay 100% blind to parent held-out targets too.
        let pred_2d_curve: Vec<(f64, DVec2)> = rel_obs
            .iter()
            .map(|&(t_abs, _)| (t_abs, mean_train + axis2 * model.eval(t_abs - t0)))
            .collect();
        solved_2d_tracks.insert(idx, pred_2d_curve);
        eval_held_errs.push(held_err_px);
        eval_base_errs.push(base_err_px);

        let times: Vec<f64> = rel_obs.iter().map(|&(t, _)| round_dp(t, 5)).collect();
        let raw_vals: Vec<f64> = rel_obs.iter().map(|&(t, _)| model.eval(t - t0)).collect();
        let abs_max = raw_vals.iter().map(|v| v.abs()).fold(1.0, f64::max);
        let norm_traj: Vec<f64> = raw_vals.iter().map(|&v| round_dp(v / abs_max, 5)).collect();
        let pred_samples: Vec<Value> = predict_times
            .iter()
            .filter(|t| t.is_finite())
            .map(|&t| json!([round_dp(t, 5), round_dp(model.eval(t - t0) / abs_max, 5)]))
            .collect();

        // Map normalized trajectory into declared joint limits for reusable app playback
        let axis_l = joint.axis_unit().unwrap_or(DVec3::Z);
        let t_end = *rel_obs.last().map(|(t, _)| t).unwrap_or(&t0);
        if joint.kind == JointKind::Slide {
            let (lo, hi) = joint.linear_limits_m().unwrap_or((0.0, 0.2));
            let s0 = *raw_vals.first().unwrap_or(&0.0);
            let s1 = *raw_vals.last().unwrap_or(&1.0);
            let span_s = (s1 - s0).abs().max(1e-6);
            let vals: Vec<Vec<f64>> = raw_vals
                .iter()
                .map(|&v| {
                    let u = ((v - s0) / span_s).clamp(0.0, 1.0);
                    let d = lo + (hi - lo) * u;
                    round_vec3(rig.rest_local[idx].t + axis_l * d, 6).to_vec()
                })
                .collect();
            recovered_tracks.push(TrackOutput {
                node: rig.nodes[idx].id.clone(),
                path: "translation".into(),
                times: times.clone(),
                values: vals,
            });
            recovered_beats.push(json!({
                "id": format!("rec_{}", st.joint_id),
                "kind": "actuate",
                "start_s": round_dp(t0, 5),
                "end_s": round_dp(t_end, 5),
                "joint_targets": single_target(&st.joint_id, round_dp(hi, 4)),
                "relative_scale_uncalibrated": true,
            }));
        } else {
            let (lo, hi) = joint.angular_limits_rad().unwrap_or((-0.6, 0.6));
            let half_lim = 0.5 * (hi - lo);
            let mid_lim = 0.5 * (lo + hi);
            let mut prev_q = rig.rest_local[idx].r;
            let mut vals = Vec::with_capacity(norm_traj.len());
            for &nv in &norm_traj {
                let ang = (mid_lim + nv * half_lim * 0.75).clamp(lo, hi);
                let cur_q = (rig.rest_local[idx].r * DQuat::from_axis_angle(axis_l, ang)).normalize();
                let aligned = align_hemisphere(cur_q, prev_q);
                prev_q = aligned;
                vals.push(round_quat(aligned, 6).to_vec());
            }
            recovered_tracks.push(TrackOutput {
                node: rig.nodes[idx].id.clone(),
                path: "rotation".into(),
                times: times.clone(),
                values: vals,
            });
            match model {
                TemporalModel::DampedOsc { period, damp, .. } => {
                    recovered_beats.push(json!({
                        "id": format!("rec_{}", st.joint_id),
                        "kind": "oscillate",
                        "start_s": round_dp(t0, 5),
                        "end_s": round_dp(t_end, 5),
                        "joint_targets": single_target(&st.joint_id, round_dp((half_lim * 0.75).to_degrees(), 3)),
                        "period_s": round_dp(period, 4),
                        "cadence_hz": round_dp(1.0 / period, 4),
                        "damping": round_dp(damp, 4),
                        "relative_scale_uncalibrated": true,
                    }));
                }
                _ => {
                    recovered_beats.push(json!({
                        "id": format!("rec_{}", st.joint_id),
                        "kind": "actuate",
                        "start_s": round_dp(t0, 5),
                        "end_s": round_dp(t_end, 5),
                        "joint_targets": single_target(&st.joint_id, round_dp(hi.to_degrees(), 3)),
                        "relative_scale_uncalibrated": true,
                    }));
                }
            }
        }

        let mut ax_obj = json!({
            "part_id": st.part_id,
            "joint_id": st.joint_id,
            "kind": format!("{:?}", joint.kind).to_ascii_lowercase(),
            "model": model.name(),
            "calibrated_3d": false,
            "fit_err_px": round_dp(fit_err_px, 3),
            "heldout_err_px": round_dp(held_err_px, 3),
            "heldout_baseline_err_px": round_dp(base_err_px, 3),
            "blind_split_time_s": round_dp(split_time_s, 5),
            "times": times,
            "normalized_trajectory": norm_traj,
            "heldout_predictions": held_preds_json,
        });
        if !pred_samples.is_empty() {
            ax_obj["predicted_samples"] = json!(pred_samples);
        }
        if let TemporalModel::DampedOsc { period, damp, .. } = model {
            ax_obj["period_s"] = json!(round_dp(period, 4));
            ax_obj["cadence_hz"] = json!(round_dp(1.0 / period, 4));
            ax_obj["damping"] = json!(round_dp(damp, 4));
        } else {
            ax_obj["duration_s"] = json!(round_dp((t_end - t0).max(0.0), 4));
        }
        fitted_axes.push(ax_obj);
    }

    let status = if fitted_axes.is_empty() { "abstained" } else { "ok" };
    let mean_held = if eval_held_errs.is_empty() {
        None
    } else {
        Some(round_dp(
            eval_held_errs.iter().sum::<f64>() / (eval_held_errs.len() as f64),
            3,
        ))
    };
    let mean_base = if eval_base_errs.is_empty() {
        None
    } else {
        Some(round_dp(
            eval_base_errs.iter().sum::<f64>() / (eval_base_errs.len() as f64),
            3,
        ))
    };

    let mut limitations = vec![
        "Pure-Rust timestamped 2D track observation; raw MP4/MOV container demuxing and dense optical flow extraction remain host responsibilities.",
    ];
    if cam_opt.is_none() {
        limitations.push("uncalibrated_2d_scale_relative_only: without camera_pose, amplitudes are relative to declared joint limits rather than metric 3D angles.");
    }

    Ok(json!({
        "schema": VIDEO_OBSERVE_SCHEMA,
        "status": status,
        "calibrated": cam_opt.is_some(),
        "camera_motion": {
            "class": cam_class,
            "rotation_residual_px": round_dp(rot_err, 3),
            "homography_residual_px": round_dp(hom_err, 3),
            "median_bg_flow_px": round_dp(med_flow, 3),
            "per_frame_rotation_used": per_frame_rot_used,
        },
        "fitted_axes": fitted_axes,
        "withheld_axes": withheld_axes,
        "recovered_tracks": recovered_tracks,
        "recovered_beats": recovered_beats,
        "heldout_evaluation": {
            "blind_protocol": "strict_prefix_train_only",
            "heldout_frac": round_dp(heldout_frac, 3),
            "evaluated_axes": eval_held_errs.len(),
            "mean_heldout_err_px": mean_held,
            "mean_baseline_err_px": mean_base,
            "passed": !eval_held_errs.is_empty(),
        },
        "limitations": limitations,
        "decoder_note": "Pure-Rust timestamped track/frame observation path; container demuxing not claimed.",
    }))
}
