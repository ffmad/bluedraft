//! Pure-Rust incremental Structure-from-Motion (8-point Essential RANSAC, 4-way cheirality,
//! neighbor-seeded & DLT-RANSAC PnP, multi-view triangulation, and Schur-complement Huber LM BA).

use crate::video::{
    linalg::{project_so3, smallest_eigenvector_sym, so3_exp, solve_linear, solve_spd, svd_3x3},
    track::FeatureTrack,
};
use anyhow::{bail, ensure, Result};
use glam::{DMat3, DVec2, DVec3};
use std::collections::{HashMap, HashSet};

mod recovery;
pub use recovery::Recovery;

impl PoseSource {
    pub fn measured(self) -> bool {
        matches!(self, Self::Anchor | Self::KeyframePnp | Self::FramePnp)
    }
}

/// Pinhole camera intrinsics in working-resolution pixels.
#[derive(Debug, Clone, Copy)]
pub struct Intrinsics {
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub width: u32,
    pub height: u32,
}

impl Intrinsics {
    pub fn from_fov_deg(width: u32, height: u32, max_dim_fov_deg: f64) -> Self {
        let max_dim = width.max(height) as f64;
        let fov_rad = max_dim_fov_deg.clamp(25.0, 120.0).to_radians();
        let f = (0.5 * max_dim) / (0.5 * fov_rad).tan();
        Self {
            fx: f,
            fy: f,
            cx: width as f64 * 0.5,
            cy: height as f64 * 0.5,
            width,
            height,
        }
    }

    #[inline]
    pub fn unproject(&self, uv: DVec2) -> DVec2 {
        DVec2::new((uv.x - self.cx) / self.fx, (uv.y - self.cy) / self.fy)
    }

    #[inline]
    pub fn project(&self, p_cam: DVec3) -> Option<DVec2> {
        if p_cam.z <= 1e-6 || !p_cam.is_finite() {
            return None;
        }
        Some(DVec2::new(
            self.fx * (p_cam.x / p_cam.z) + self.cx,
            self.fy * (p_cam.y / p_cam.z) + self.cy,
        ))
    }
}

/// Rigid world-to-camera pose in CV coordinates (`+X right, +Y down, +Z forward`).
/// `X_cam = r * X_world + t`, camera center in world = `-r^T * t`.
#[derive(Debug, Clone, Copy)]
pub struct CameraPose {
    pub r: DMat3,
    pub t: DVec3,
}

impl CameraPose {
    pub const IDENTITY: Self = Self {
        r: DMat3::IDENTITY,
        t: DVec3::ZERO,
    };

    #[inline]
    pub fn world_to_cam(&self, x: DVec3) -> DVec3 {
        self.r * x + self.t
    }

    #[inline]
    pub fn center(&self) -> DVec3 {
        -(self.r.transpose() * self.t)
    }

    #[inline]
    pub fn forward_world(&self) -> DVec3 {
        self.r.transpose() * DVec3::Z
    }

    #[inline]
    pub fn up_world_cv(&self) -> DVec3 {
        // In CV camera space, -Y is camera-up.
        self.r.transpose() * DVec3::NEG_Y
    }

    #[inline]
    pub fn project(&self, k: &Intrinsics, x: DVec3) -> Option<DVec2> {
        k.project(self.world_to_cam(x))
    }
}

#[derive(Debug, Clone)]
pub struct MapPoint {
    pub track_id: usize,
    pub pos: DVec3,
    pub color: [u8; 3],
    pub obs: Vec<(usize, DVec2)>, // (frame_idx, uv)
    pub reproj_err_px: f64,
    pub max_parallax_deg: f64,
}

#[derive(Debug, Clone)]
pub struct SfmResult {
    pub intrinsics: Intrinsics,
    pub frame_poses: Vec<Option<CameraPose>>,
    pub frame_pose_source: Vec<PoseSource>,
    pub frame_inliers: Vec<usize>,
    pub frame_reproj_err_px: Vec<f64>,
    pub map_points: Vec<MapPoint>,
    pub anchor_pair: (usize, usize),
    pub anchor_parallax_deg: f64,
    pub median_reproj_err_px: f64,
    pub ba_iterations: usize,
    pub recovery: Recovery,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoseSource {
    Anchor,
    KeyframePnp,
    KeyframeRelativeFallback,
    FramePnp,
    InterpolatedFallback,
    Unregistered,
}

/// Deterministic xorshift64 PRNG for reproducible RANSAC.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn sample_distinct(&mut self, n: usize, k: usize, out: &mut [usize]) {
        let mut filled = 0;
        while filled < k {
            let idx = (self.next_u64() as usize) % n;
            if !out[..filled].contains(&idx) {
                out[filled] = idx;
                filled += 1;
            }
        }
    }
}

/// Hartley isotropic normalization for 2D points. Returns `(normalized, scale, mean)`.
fn normalize_pts_2d(pts: &[DVec2]) -> (Vec<DVec2>, f64, DVec2) {
    let n = pts.len().max(1) as f64;
    let mut mean = DVec2::ZERO;
    for &p in pts {
        mean += p;
    }
    mean /= n;
    let mut dist_sum = 0.0;
    for &p in pts {
        dist_sum += (p - mean).length();
    }
    let avg = (dist_sum / n).max(1e-9);
    let s = std::f64::consts::SQRT_2 / avg;
    let norm = pts.iter().map(|&p| (p - mean) * s).collect();
    (norm, s, mean)
}

fn norm_mat(s: f64, mean: DVec2) -> DMat3 {
    // Row-major: [s, 0, -s*mx; 0, s, -s*my; 0, 0, 1] -> glam is col-major.
    DMat3::from_cols(
        DVec3::new(s, 0.0, 0.0),
        DVec3::new(0.0, s, 0.0),
        DVec3::new(-s * mean.x, -s * mean.y, 1.0),
    )
}

/// Compute Essential Matrix from >= 8 normalized camera coordinate pairs using Hartley 8-point.
fn compute_essential_8pt(p1: &[DVec2], p2: &[DVec2]) -> Option<DMat3> {
    if p1.len() < 8 || p1.len() != p2.len() {
        return None;
    }
    let (n1, s1, m1) = normalize_pts_2d(p1);
    let (n2, s2, m2) = normalize_pts_2d(p2);
    let mut ata = [0.0f64; 81];
    for (&q1, &q2) in n1.iter().zip(n2.iter()) {
        // q2^T * E * q1 = 0
        let row = [
            q2.x * q1.x,
            q2.x * q1.y,
            q2.x,
            q2.y * q1.x,
            q2.y * q1.y,
            q2.y,
            q1.x,
            q1.y,
            1.0,
        ];
        for r in 0..9 {
            let vr = row[r];
            for c in r..9 {
                ata[r * 9 + c] += vr * row[c];
            }
        }
    }
    for r in 0..9 {
        for c in 0..r {
            ata[r * 9 + c] = ata[c * 9 + r];
        }
    }
    let v = smallest_eigenvector_sym(&ata, 9);
    // Row-major E_norm -> glam col-major
    let e_norm = DMat3::from_cols(
        DVec3::new(v[0], v[3], v[6]),
        DVec3::new(v[1], v[4], v[7]),
        DVec3::new(v[2], v[5], v[8]),
    );
    let t1 = norm_mat(s1, m1);
    let t2 = norm_mat(s2, m2);
    let e_raw = t2.transpose() * e_norm * t1;
    let (u, s, vt_src) = svd_3x3(e_raw);
    if !s[0].is_finite() || s[0] < 1e-12 {
        return None;
    }
    // Enforce Essential manifold singular values (1, 1, 0).
    let e = u * DMat3::from_diagonal(DVec3::new(1.0, 1.0, 0.0)) * vt_src.transpose();
    Some(e)
}

/// Sampson epipolar error in pixels for a normalized correspondence `(x1, x2)` under `E`.
#[inline]
fn sampson_error_px(e: DMat3, x1: DVec2, x2: DVec2, focal: f64) -> f64 {
    let p1 = DVec3::new(x1.x, x1.y, 1.0);
    let p2 = DVec3::new(x2.x, x2.y, 1.0);
    let ep1 = e * p1;
    let etp2 = e.transpose() * p2;
    let num = p2.dot(ep1);
    let den = (ep1.x * ep1.x + ep1.y * ep1.y + etp2.x * etp2.x + etp2.y * etp2.y).max(1e-18);
    focal * (num.abs() / den.sqrt())
}

/// RANSAC Essential Matrix estimation returning `(E, inlier_indices)`.
pub fn estimate_essential_ransac(
    uv1: &[DVec2],
    uv2: &[DVec2],
    k: &Intrinsics,
    thresh_px: f64,
    iters: usize,
) -> Option<(DMat3, Vec<usize>)> {
    let n = uv1.len();
    if n < 8 || uv2.len() != n {
        return None;
    }
    let x1: Vec<DVec2> = uv1.iter().map(|&p| k.unproject(p)).collect();
    let x2: Vec<DVec2> = uv2.iter().map(|&p| k.unproject(p)).collect();
    let focal = 0.5 * (k.fx + k.fy);
    let mut rng = Rng::new(0x9E37_79B9_7F4A_7C15 ^ (n as u64));
    let mut sample = [0usize; 8];
    let mut s1 = [DVec2::ZERO; 8];
    let mut s2 = [DVec2::ZERO; 8];

    let mut best_e = None;
    let mut best_inliers = Vec::new();
    let mut best_score = f64::INFINITY;
    let mut tried_full = false;
    let mut inliers = Vec::with_capacity(n);

    'sample: for _ in 0..iters {
        rng.sample_distinct(n, 8, &mut sample);
        for i in 0..8 {
            s1[i] = x1[sample[i]];
            s2[i] = x2[sample[i]];
        }
        let Some(e) = compute_essential_8pt(&s1, &s2) else {
            continue;
        };
        inliers.clear();
        let mut score = 0.0;
        for i in 0..n {
            let err = sampson_error_px(e, x1[i], x2[i], focal);
            if err < thresh_px {
                inliers.push(i);
                score += err * err;
            } else {
                score += thresh_px * thresh_px;
                // No completion can tie the current consensus.
                if inliers.len() + n - i - 1 < best_inliers.len() {
                    continue 'sample;
                }
            }
        }
        // All maximal hypotheses now share the same ordered inlier set.
        // Only stop when the final refit also keeps every correspondence.
        if !tried_full && inliers.len() == n {
            tried_full = true;
            if let Some(full) = compute_essential_8pt(&x1, &x2) {
                if (0..n).all(|i| sampson_error_px(full, x1[i], x2[i], focal) < thresh_px) {
                    return Some((full, inliers));
                }
            }
        }
        if inliers.len() > best_inliers.len()
            || (inliers.len() == best_inliers.len() && score < best_score)
        {
            best_score = score;
            std::mem::swap(&mut best_inliers, &mut inliers);
            best_e = Some(e);
        }
    }
    let e_init = best_e?;
    if best_inliers.len() < 8 {
        return None;
    }

    // Re-fit E on all inliers and re-evaluate inliers.
    let in1: Vec<DVec2> = best_inliers.iter().map(|&i| x1[i]).collect();
    let in2: Vec<DVec2> = best_inliers.iter().map(|&i| x2[i]).collect();
    let e_ref = compute_essential_8pt(&in1, &in2).unwrap_or(e_init);
    let ref_inliers: Vec<usize> = (0..n)
        .filter(|&i| sampson_error_px(e_ref, x1[i], x2[i], focal) < thresh_px)
        .collect();
    if ref_inliers.len() >= best_inliers.len() {
        Some((e_ref, ref_inliers))
    } else {
        Some((e_init, best_inliers))
    }
}

/// Linear DLT triangulation of a single 3D point from 2 or more `(CameraPose, normalized_xy)` views.
pub fn triangulate_multi_dlt(views: &[(CameraPose, DVec2)]) -> Option<DVec3> {
    if views.len() < 2 {
        return None;
    }
    let mut ata = [0.0f64; 16];
    for &(pose, xy) in views {
        // Projection rows p0, p1, p2 of [R | t]
        let r0 = DVec3::new(pose.r.x_axis.x, pose.r.y_axis.x, pose.r.z_axis.x);
        let r1 = DVec3::new(pose.r.x_axis.y, pose.r.y_axis.y, pose.r.z_axis.y);
        let r2 = DVec3::new(pose.r.x_axis.z, pose.r.y_axis.z, pose.r.z_axis.z);
        let row_a = [
            xy.x * r2.x - r0.x,
            xy.x * r2.y - r0.y,
            xy.x * r2.z - r0.z,
            xy.x * pose.t.z - pose.t.x,
        ];
        let row_b = [
            xy.y * r2.x - r1.x,
            xy.y * r2.y - r1.y,
            xy.y * r2.z - r1.z,
            xy.y * pose.t.z - pose.t.y,
        ];
        for row in [row_a, row_b] {
            let norm = (row[0] * row[0] + row[1] * row[1] + row[2] * row[2] + row[3] * row[3])
                .sqrt()
                .max(1e-12);
            let inv = 1.0 / norm;
            for r in 0..4 {
                let vr = row[r] * inv;
                for c in r..4 {
                    ata[r * 4 + c] += vr * row[c] * inv;
                }
            }
        }
    }
    for r in 0..4 {
        for c in 0..r {
            ata[r * 4 + c] = ata[c * 4 + r];
        }
    }
    let v = smallest_eigenvector_sym(&ata, 4);
    if v[3].abs() < 1e-12 || !v[3].is_finite() {
        return None;
    }
    let p = DVec3::new(v[0] / v[3], v[1] / v[3], v[2] / v[3]);
    if p.is_finite() { Some(p) } else { None }
}

/// Refine a single 3D point across multiple observations with 5 Gauss-Newton steps.
fn refine_point_gn(
    mut x: DVec3,
    views: &[(CameraPose, DVec2)],
    k: &Intrinsics,
) -> Option<DVec3> {
    let huber = 3.0;
    for _ in 0..5 {
        let mut h = [0.0f64; 9];
        let mut g = [0.0f64; 3];
        for &(pose, uv) in views {
            let pc = pose.world_to_cam(x);
            if pc.z <= 1e-4 {
                return None;
            }
            let inv_z = 1.0 / pc.z;
            let inv_z2 = inv_z * inv_z;
            let u_hat = k.fx * pc.x * inv_z + k.cx;
            let v_hat = k.fy * pc.y * inv_z + k.cy;
            let rx = u_hat - uv.x;
            let ry = v_hat - uv.y;
            let e = (rx * rx + ry * ry).sqrt();
            let w = if e <= huber { 1.0 } else { huber / e };
            // d(u,v)/d(pc) * R
            let du_dpc = DVec3::new(k.fx * inv_z, 0.0, -k.fx * pc.x * inv_z2);
            let dv_dpc = DVec3::new(0.0, k.fy * inv_z, -k.fy * pc.y * inv_z2);
            let ju = pose.r.transpose() * du_dpc;
            let jv = pose.r.transpose() * dv_dpc;
            let jrows = [[ju.x, ju.y, ju.z], [jv.x, jv.y, jv.z]];
            let res = [rx, ry];
            for m in 0..2 {
                let jr = jrows[m];
                let rm = res[m];
                for r in 0..3 {
                    g[r] -= w * jr[r] * rm;
                    for c in 0..3 {
                        h[r * 3 + c] += w * jr[r] * jr[c];
                    }
                }
            }
        }
        h[0] += 1e-6;
        h[4] += 1e-6;
        h[8] += 1e-6;
        let dx = solve_spd(&h, &g, 3)?;
        let step = DVec3::new(dx[0], dx[1], dx[2]);
        x += step;
        if step.length_squared() < 1e-10 {
            break;
        }
    }
    if x.is_finite() { Some(x) } else { None }
}

/// Decompose Essential Matrix `E` into the unique cheiral relative pose `(R, t)` (unit `|t|=1`)
/// along with valid triangulated points and median parallax angle in degrees.
fn decompose_essential_cheirality(
    e: DMat3,
    uv1: &[DVec2],
    uv2: &[DVec2],
    inliers: &[usize],
    k: &Intrinsics,
) -> Option<(CameraPose, Vec<(usize, DVec3, f64)>, f64)> {
    let (mut u, _s, mut v) = svd_3x3(e);
    if u.determinant() < 0.0 {
        u = DMat3::from_cols(u.x_axis, u.y_axis, -u.z_axis);
    }
    if v.determinant() < 0.0 {
        v = DMat3::from_cols(v.x_axis, v.y_axis, -v.z_axis);
    }
    let w_mat = DMat3::from_cols(
        DVec3::new(0.0, 1.0, 0.0),
        DVec3::new(-1.0, 0.0, 0.0),
        DVec3::new(0.0, 0.0, 1.0),
    );
    let r1 = project_so3(u * w_mat * v.transpose());
    let r2 = project_so3(u * w_mat.transpose() * v.transpose());
    let t_dir = u.z_axis.normalize();

    let candidates = [
        CameraPose { r: r1, t: t_dir },
        CameraPose { r: r1, t: -t_dir },
        CameraPose { r: r2, t: t_dir },
        CameraPose { r: r2, t: -t_dir },
    ];
    let p0 = CameraPose::IDENTITY;

    let mut best_pose = None;
    let mut best_pts: Vec<(usize, DVec3, f64)> = Vec::new();
    let mut best_med_par = 0.0;

    for cand in candidates {
        let c2 = cand.center();
        let mut pts = Vec::new();
        let mut parallaxes = Vec::new();
        for &idx in inliers {
            let n1 = k.unproject(uv1[idx]);
            let n2 = k.unproject(uv2[idx]);
            let Some(x) = triangulate_multi_dlt(&[(p0, n1), (cand, n2)]) else {
                continue;
            };
            let z1 = x.z;
            let pc2 = cand.world_to_cam(x);
            if z1 <= 0.05 || pc2.z <= 0.05 || z1 > 500.0 || pc2.z > 500.0 {
                continue;
            }
            let Some(pr1) = p0.project(k, x) else { continue };
            let Some(pr2) = cand.project(k, x) else { continue };
            let err1 = pr1.distance(uv1[idx]);
            let err2 = pr2.distance(uv2[idx]);
            if err1 > 4.5 || err2 > 4.5 {
                continue;
            }
            let ray1 = x.normalize();
            let ray2 = (x - c2).normalize();
            let par_deg = ray1.dot(ray2).clamp(-1.0, 1.0).acos().to_degrees();
            pts.push((idx, x, par_deg));
            parallaxes.push(par_deg);
        }
        if pts.len() > best_pts.len() {
            parallaxes.sort_by(f64::total_cmp);
            best_med_par = if parallaxes.is_empty() {
                0.0
            } else {
                parallaxes[parallaxes.len() / 2]
            };
            best_pts = pts;
            best_pose = Some(cand);
        }
    }
    Some((best_pose?, best_pts, best_med_par))
}

/// Huber-weighted Levenberg-Marquardt PnP refinement on SE(3) starting from `init`.
/// Returns `(refined_pose, inlier_count, median_reproj_err_px)`.
pub fn refine_pnp_lm(
    pts_3d: &[DVec3],
    uvs: &[DVec2],
    k: &Intrinsics,
    init: CameraPose,
    huber_px: f64,
    inlier_thresh_px: f64,
    max_iters: usize,
) -> (CameraPose, usize, f64) {
    let mut pose = init;
    let mut lambda = 1e-3;
    let eval_cost = |p: &CameraPose| -> f64 {
        let mut cost = 0.0;
        for (&x, &uv) in pts_3d.iter().zip(uvs.iter()) {
            let pc = p.world_to_cam(x);
            if pc.z <= 1e-4 {
                cost += huber_px * 100.0;
                continue;
            }
            let u_hat = k.fx * pc.x / pc.z + k.cx;
            let v_hat = k.fy * pc.y / pc.z + k.cy;
            let e = ((u_hat - uv.x).powi(2) + (v_hat - uv.y).powi(2)).sqrt();
            if e <= huber_px {
                cost += 0.5 * e * e;
            } else {
                cost += huber_px * (e - 0.5 * huber_px);
            }
        }
        cost
    };

    let mut cur_cost = eval_cost(&pose);
    for _ in 0..max_iters {
        let mut h = [0.0f64; 36];
        let mut g = [0.0f64; 6];
        let mut valid = 0usize;
        for (&x, &uv) in pts_3d.iter().zip(uvs.iter()) {
            let pc = pose.world_to_cam(x);
            if pc.z <= 1e-4 {
                continue;
            }
            valid += 1;
            let inv_z = 1.0 / pc.z;
            let inv_z2 = inv_z * inv_z;
            let rx = k.fx * pc.x * inv_z + k.cx - uv.x;
            let ry = k.fy * pc.y * inv_z + k.cy - uv.y;
            let e = (rx * rx + ry * ry).sqrt();
            let w = if e <= huber_px { 1.0 } else { huber_px / e };

            // Left perturbation in camera frame: pc' = exp([dw]x) pc + dt ≈ pc - [pc]x dw + dt
            let ju = [
                -k.fx * pc.x * pc.y * inv_z2,
                k.fx * (1.0 + pc.x * pc.x * inv_z2),
                -k.fx * pc.y * inv_z,
                k.fx * inv_z,
                0.0,
                -k.fx * pc.x * inv_z2,
            ];
            let jv = [
                -k.fy * (1.0 + pc.y * pc.y * inv_z2),
                k.fy * pc.x * pc.y * inv_z2,
                k.fy * pc.x * inv_z,
                0.0,
                k.fy * inv_z,
                -k.fy * pc.y * inv_z2,
            ];
            let rows = [ju, jv];
            let res = [rx, ry];
            for m in 0..2 {
                let jr = rows[m];
                let rm = res[m];
                for r in 0..6 {
                    g[r] -= w * jr[r] * rm;
                    for c in 0..6 {
                        h[r * 6 + c] += w * jr[r] * jr[c];
                    }
                }
            }
        }
        if valid < 4 {
            break;
        }
        let mut h_damp = h;
        for i in 0..6 {
            h_damp[i * 6 + i] += lambda * h[i * 6 + i].max(1e-3);
        }
        let Some(dx) = solve_spd(&h_damp, &g, 6) else {
            lambda *= 10.0;
            continue;
        };
        let dw = DVec3::new(dx[0], dx[1], dx[2]);
        let dt = DVec3::new(dx[3], dx[4], dx[5]);
        let dr = so3_exp(dw);
        let cand = CameraPose {
            r: project_so3(dr * pose.r),
            t: dr * pose.t + dt,
        };
        let cand_cost = eval_cost(&cand);
        if cand_cost < cur_cost {
            pose = cand;
            cur_cost = cand_cost;
            lambda = (lambda * 0.3).max(1e-6);
            if dw.length_squared() + dt.length_squared() < 1e-12 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e6);
        }
    }

    let mut errs = Vec::with_capacity(pts_3d.len());
    let mut inliers = 0usize;
    for (&x, &uv) in pts_3d.iter().zip(uvs.iter()) {
        if let Some(pr) = pose.project(k, x) {
            let e = pr.distance(uv);
            errs.push(e);
            if e < inlier_thresh_px {
                inliers += 1;
            }
        }
    }
    errs.sort_by(f64::total_cmp);
    let med = if errs.is_empty() {
        999.0
    } else {
        errs[errs.len() / 2]
    };
    (pose, inliers, med)
}

/// Linear 6-point normalized DLT PnP (used inside RANSAC as an independent global initializer).
fn pnp_dlt_6pt(pts: &[DVec3], norm_xy: &[DVec2]) -> Option<CameraPose> {
    if pts.len() < 6 || pts.len() != norm_xy.len() {
        return None;
    }
    // Center and scale 3D points for conditioning.
    let n = pts.len() as f64;
    let mean = pts.iter().copied().sum::<DVec3>() / n;
    let avg_r = (pts.iter().map(|&p| (p - mean).length()).sum::<f64>() / n).max(1e-9);
    let s3 = 3.0f64.sqrt() / avg_r;

    let mut ata = [0.0f64; 144];
    for (&p, &xy) in pts.iter().zip(norm_xy.iter()) {
        let q = (p - mean) * s3;
        let row_a = [
            q.x, q.y, q.z, 1.0, 0.0, 0.0, 0.0, 0.0, -xy.x * q.x, -xy.x * q.y, -xy.x * q.z, -xy.x,
        ];
        let row_b = [
            0.0, 0.0, 0.0, 0.0, q.x, q.y, q.z, 1.0, -xy.y * q.x, -xy.y * q.y, -xy.y * q.z, -xy.y,
        ];
        for row in [row_a, row_b] {
            for r in 0..12 {
                let vr = row[r];
                if vr == 0.0 {
                    continue;
                }
                for c in r..12 {
                    ata[r * 12 + c] += vr * row[c];
                }
            }
        }
    }
    for r in 0..12 {
        for c in 0..r {
            ata[r * 12 + c] = ata[c * 12 + r];
        }
    }
    let v = smallest_eigenvector_sym(&ata, 12);
    // Row-major 3x4 P_norm = [M | t_n]
    let m_raw = DMat3::from_cols(
        DVec3::new(v[0], v[4], v[8]),
        DVec3::new(v[1], v[5], v[9]),
        DVec3::new(v[2], v[6], v[10]),
    );
    let t_n = DVec3::new(v[3], v[7], v[11]);
    let (_u, s, _vt) = svd_3x3(m_raw);
    let scale = (s[0] + s[1] + s[2]) / 3.0;
    if !scale.is_finite() || scale < 1e-10 {
        return None;
    }
    let sign = if m_raw.determinant() < 0.0 { -1.0 } else { 1.0 };
    let r = project_so3(m_raw * (sign / scale));
    let t_scaled = t_n * (sign / scale);
    // Un-normalize: r * (s3 * (X - mean)) + t_scaled = s3 * (r * X + t_scaled/s3 - r * mean)
    let t = t_scaled / s3 - r * mean;
    let pose = CameraPose { r, t };
    let pos_z = pts.iter().filter(|&&p| pose.world_to_cam(p).z > 0.0).count();
    if pos_z * 2 >= pts.len() {
        Some(pose)
    } else {
        None
    }
}

/// Hybrid PnP estimator: tries warm-started Huber LM from neighbor pose AND 6-point DLT-RANSAC + LM,
/// returning the best pose `(pose, inlier_count, median_reproj_err_px)`.
pub fn estimate_pnp_robust(
    pts_3d: &[DVec3],
    uvs: &[DVec2],
    k: &Intrinsics,
    warm_start: Option<CameraPose>,
    inlier_thresh_px: f64,
) -> Option<(CameraPose, usize, f64)> {
    let n = pts_3d.len();
    if n < 6 || uvs.len() != n {
        return None;
    }
    let mut best: Option<(CameraPose, usize, f64)> = None;
    let pick_better = |cur: &mut Option<(CameraPose, usize, f64)>, cand: (CameraPose, usize, f64)| {
        let better = match *cur {
            None => true,
            Some((_, bi, bm)) => cand.1 > bi || (cand.1 == bi && cand.2 < bm),
        };
        if better {
            *cur = Some(cand);
        }
    };

    if let Some(ws) = warm_start {
        let (p1, in1, m1) = refine_pnp_lm(pts_3d, uvs, k, ws, 3.0, inlier_thresh_px, 18);
        // Second-stage polish on inliers only.
        if in1 >= 6 {
            let (ip, iu): (Vec<DVec3>, Vec<DVec2>) = pts_3d
                .iter()
                .zip(uvs.iter())
                .filter(|(&x, &uv)| p1.project(k, x).is_some_and(|pr| pr.distance(uv) < inlier_thresh_px))
                .map(|(&x, &uv)| (x, uv))
                .unzip();
            let (p2, _, _) = refine_pnp_lm(&ip, &iu, k, p1, 2.0, inlier_thresh_px, 10);
            let mut errs = Vec::new();
            let mut in2 = 0usize;
            for (&x, &uv) in pts_3d.iter().zip(uvs.iter()) {
                if let Some(pr) = p2.project(k, x) {
                    let e = pr.distance(uv);
                    errs.push(e);
                    if e < inlier_thresh_px {
                        in2 += 1;
                    }
                }
            }
            errs.sort_by(f64::total_cmp);
            let m2 = errs.get(errs.len() / 2).copied().unwrap_or(999.0);
            pick_better(&mut best, (p2, in2, m2));
        }
        pick_better(&mut best, (p1, in1, m1));
    }

    // If warm-start already achieved >= 75% inliers with low error, skip expensive DLT RANSAC.
    if let Some((_, bi, bm)) = best {
        if bi * 4 >= n * 3 && bm < 2.0 {
            return best;
        }
    }

    // Independent global DLT-RANSAC fallback.
    let norm_xy: Vec<DVec2> = uvs.iter().map(|&uv| k.unproject(uv)).collect();
    let mut rng = Rng::new(0xD1B5_4A32_D192_ED03 ^ (n as u64));
    let mut sample = [0usize; 6];
    let mut sp = [DVec3::ZERO; 6];
    let mut sxy = [DVec2::ZERO; 6];
    let mut best_dlt: Option<(CameraPose, usize)> = None;

    for _ in 0..80 {
        rng.sample_distinct(n, 6, &mut sample);
        for i in 0..6 {
            sp[i] = pts_3d[sample[i]];
            sxy[i] = norm_xy[sample[i]];
        }
        let Some(p) = pnp_dlt_6pt(&sp, &sxy) else {
            continue;
        };
        let inliers = pts_3d
            .iter()
            .zip(uvs.iter())
            .filter(|(&x, &uv)| p.project(k, x).is_some_and(|pr| pr.distance(uv) < inlier_thresh_px * 2.0))
            .count();
        if best_dlt.is_none_or(|(_, bi)| inliers > bi) {
            best_dlt = Some((p, inliers));
            // Ties always keep the first PnP hypothesis.
            if inliers == n {
                break;
            }
        }
    }
    if let Some((p_dlt, _)) = best_dlt {
        let res = refine_pnp_lm(pts_3d, uvs, k, p_dlt, 3.0, inlier_thresh_px, 18);
        pick_better(&mut best, res);
    }
    best
}

/// Global Schur-complement Huber Levenberg-Marquardt Bundle Adjustment over active keyframes and
/// triangulated 3D map points. Fixes `anchor_kf` (6 DOF) and gauges scale after convergence.
fn bundle_adjust_schur(
    kf_ids: &[usize],
    anchor_kf: usize,
    frame_poses: &mut [Option<CameraPose>],
    map_points: &mut [MapPoint],
    k: &Intrinsics,
    max_iters: usize,
) -> usize {
    let mut locked=*k;
    refine_schur(kf_ids, anchor_kf, frame_poses, map_points, &mut locked, max_iters, false)
}

/// The optional last unknown is one shared log focal length for a fixed
/// lens. It participates in every observation, including the gauge anchor.
/// Fitting separate per-frame lenses would absorb object motion into zoom.
fn refine_schur(
    kf_ids: &[usize],
    anchor_kf: usize,
    frame_poses: &mut [Option<CameraPose>],
    map_points: &mut [MapPoint],
    k: &mut Intrinsics,
    max_iters: usize,
    estimate_focal: bool,
) -> usize {
    // Active optimizable keyframes (all registered keyframes except `anchor_kf`).
    let mut cam_map: HashMap<usize, usize> = HashMap::new();
    let mut active_kfs: Vec<usize> = Vec::new();
    for &kf in kf_ids {
        if frame_poses[kf].is_some() && kf != anchor_kf {
            cam_map.insert(kf, active_kfs.len());
            active_kfs.push(kf);
        }
    }
    let nc = active_kfs.len();
    let np = map_points.len();
    if nc == 0 || np < 8 {
        return 0;
    }

    let huber = 2.5;
    let focal = nc * 6;
    let dim_c = focal + usize::from(estimate_focal);
    let prior = k.fx;
    let precision = 16.;
    let kf_set: HashSet<usize> = kf_ids.iter().copied().collect();

    // Filter observations to registered keyframes only.
    let pt_obs: Vec<Vec<(usize, Option<usize>, DVec2)>> = map_points
        .iter()
        .map(|mp| {
            mp.obs
                .iter()
                .filter(|&&(fi, _)| kf_set.contains(&fi) && frame_poses[fi].is_some())
                .map(|&(fi, uv)| (fi, cam_map.get(&fi).copied(), uv))
                .collect()
        })
        .collect();

    let eval_total_cost = |poses: &[Option<CameraPose>], pts: &[MapPoint], k:&Intrinsics| -> f64 {
        let mut cost = 0.5 * precision * (k.fx / prior).ln().powi(2);
        for (pi, obs_list) in pt_obs.iter().enumerate() {
            let x = pts[pi].pos;
            for &(fi, _, uv) in obs_list {
                let pose = poses[fi].unwrap();
                let pc = pose.world_to_cam(x);
                if pc.z <= 1e-4 {
                    cost += huber * 50.0;
                    continue;
                }
                let rx = k.fx * pc.x / pc.z + k.cx - uv.x;
                let ry = k.fy * pc.y / pc.z + k.cy - uv.y;
                let e = (rx * rx + ry * ry).sqrt();
                if e <= huber {
                    cost += 0.5 * e * e;
                } else {
                    cost += huber * (e - 0.5 * huber);
                }
            }
        }
        cost
    };

    let mut cur_cost = eval_total_cost(frame_poses, map_points, k);
    let mut lambda = 1e-3;
    let mut iters_done = 0usize;

    for _iter in 0..max_iters {
        // Normal equation blocks:
        // H_cc (dim_c x dim_c), g_c (dim_c)
        // Per point i: H_pp[i] (3x3), g_p[i] (3), and list of (cam_idx, H_cp_block (6x3))
        let mut h_cc = vec![0.0f64; dim_c * dim_c];
        let mut g_c = vec![0.0f64; dim_c];
        let mut h_pp = vec![[0.0f64; 9]; np];
        let mut g_p = vec![[0.0f64; 3]; np];
        let mut h_cp: Vec<Vec<(usize, [f64; 18])>> = vec![Vec::new(); np];

        let mut h_fp = if estimate_focal { vec![DVec3::ZERO; np] } else {vec![]};
        if estimate_focal {
            h_cc[focal * dim_c + focal] = precision;
            g_c[focal] = -precision * (k.fx / prior).ln();
        }
        for (pi, obs_list) in pt_obs.iter().enumerate() {
            if obs_list.len() < 2 {
                continue;
            }
            let x = map_points[pi].pos;
            for &(fi, cam_opt, uv) in obs_list {
                let pose = frame_poses[fi].unwrap();
                let pc = pose.world_to_cam(x);
                if pc.z <= 1e-4 {
                    continue;
                }
                let inv_z = 1.0 / pc.z;
                let inv_z2 = inv_z * inv_z;
                let rx = k.fx * pc.x * inv_z + k.cx - uv.x;
                let ry = k.fy * pc.y * inv_z + k.cy - uv.y;
                let e = (rx * rx + ry * ry).sqrt();
                let w = if e <= huber { 1.0 } else { huber / e };

                // Point Jacobian (2x3)
                let du_dpc = DVec3::new(k.fx * inv_z, 0.0, -k.fx * pc.x * inv_z2);
                let dv_dpc = DVec3::new(0.0, k.fy * inv_z, -k.fy * pc.y * inv_z2);
                let jpu = pose.r.transpose() * du_dpc;
                let jpv = pose.r.transpose() * dv_dpc;
                let jp = [[jpu.x, jpu.y, jpu.z], [jpv.x, jpv.y, jpv.z]];
                let res = [rx, ry];

                for m in 0..2 {
                    for r in 0..3 {
                        g_p[pi][r] -= w * jp[m][r] * res[m];
                        for c in 0..3 {
                            h_pp[pi][r * 3 + c] += w * jp[m][r] * jp[m][c];
                        }
                    }
                }

                let jf = [k.fx * pc.x * inv_z, k.fy * pc.y * inv_z];
                if estimate_focal {
                    h_cc[focal * dim_c + focal] += w * (jf[0]*jf[0]+jf[1]*jf[1]);
                    g_c[focal] -= w * (jf[0]*rx+jf[1]*ry);
                    h_fp[pi] += (jpu*jf[0]+jpv*jf[1])*w;
                }
                if let Some(ci) = cam_opt {
                    let jc = [
                        [
                            -k.fx * pc.x * pc.y * inv_z2,
                            k.fx * (1.0 + pc.x * pc.x * inv_z2),
                            -k.fx * pc.y * inv_z,
                            k.fx * inv_z,
                            0.0,
                            -k.fx * pc.x * inv_z2,
                        ],
                        [
                            -k.fy * (1.0 + pc.y * pc.y * inv_z2),
                            k.fy * pc.x * pc.y * inv_z2,
                            k.fy * pc.x * inv_z,
                            0.0,
                            k.fy * inv_z,
                            -k.fy * pc.y * inv_z2,
                        ],
                    ];
                    let base = ci * 6;
                    let mut e_blk = [0.0f64; 18];
                    for m in 0..2 {
                        for r in 0..6 {
                            g_c[base + r] -= w * jc[m][r] * res[m];
                            if estimate_focal {
                                let d=w*jc[m][r]*jf[m];
                                h_cc[(base + r) * dim_c + focal] += d;
                                h_cc[focal * dim_c + (base + r)] += d;
                            }
                            for c in 0..6 {
                                h_cc[(base + r) * dim_c + (base + c)] += w * jc[m][r] * jc[m][c];
                            }
                            for c in 0..3 {
                                e_blk[r * 3 + c] += w * jc[m][r] * jp[m][c];
                            }
                        }
                    }
                    h_cp[pi].push((ci, e_blk));
                }
            }
        }

        // Damp camera & point diagonals + eliminate points via Schur complement.
        let mut s_mat = h_cc;
        for i in 0..dim_c {
            let d = s_mat[i * dim_c + i];
            s_mat[i * dim_c + i] += lambda * d.max(1e-3) + 1e-6;
        }
        let mut rhs_c = g_c;
        let mut h_pp_inv: Vec<Option<DMat3>> = vec![None; np];

        for pi in 0..np {
            if h_cp[pi].is_empty() && g_p[pi].iter().all(|&v| v == 0.0) {
                continue;
            }
            let mut m = h_pp[pi];
            m[0] += lambda * m[0].max(1e-3) + 1e-6;
            m[4] += lambda * m[4].max(1e-3) + 1e-6;
            m[8] += lambda * m[8].max(1e-3) + 1e-6;
            let dm = DMat3::from_cols(
                DVec3::new(m[0], m[3], m[6]),
                DVec3::new(m[1], m[4], m[7]),
                DVec3::new(m[2], m[5], m[8]),
            );
            let det = dm.determinant();
            if !det.is_finite() || det.abs() < 1e-18 {
                continue;
            }
            let inv = dm.inverse();
            h_pp_inv[pi] = Some(inv);
            let gp_vec = DVec3::from_array(g_p[pi]);
            let inv_gp = inv * gp_vec;

            // Compute E_a * inv (6x3) for each observing camera a, subtract E_a * inv * E_b^T from S.
            let n_obs = h_cp[pi].len();
            let mut e_inv: Vec<(usize, [f64; 18])> = Vec::with_capacity(n_obs);
            for &(ci, e_blk) in &h_cp[pi] {
                let mut prod = [0.0f64; 18];
                let base = ci * 6;
                for r in 0..6 {
                    let row_v = DVec3::new(e_blk[r * 3], e_blk[r * 3 + 1], e_blk[r * 3 + 2]);
                    let pv = inv.transpose() * row_v; // inv is symmetric
                    prod[r * 3] = pv.x;
                    prod[r * 3 + 1] = pv.y;
                    prod[r * 3 + 2] = pv.z;
                    rhs_c[base + r] -= row_v.dot(inv_gp);
                }
                e_inv.push((ci, prod));
            }
            if estimate_focal {
                let jf=h_fp[pi];
                rhs_c[focal]-=jf.dot(inv_gp);
                s_mat[focal * dim_c + focal] -= jf.dot(inv * jf);
                for (ci, e) in &e_inv {
                    for (k, row) in e.as_chunks::<3>().0.iter().enumerate(){
                        let c=ci*6+k;
                        let value=DVec3::from_array(*row).dot(jf);
                        s_mat[c*dim_c+focal]-=value;
                        s_mat[focal*dim_c+c]-=value;
                    }
                }
            }
            for a in 0..n_obs {
                let (ca, pa) = e_inv[a];
                let ba = ca * 6;
                for b in 0..n_obs {
                    let (cb, eb) = h_cp[pi][b];
                    let bb = cb * 6;
                    for ra in 0..6 {
                        let a0 = pa[ra * 3];
                        let a1 = pa[ra * 3 + 1];
                        let a2 = pa[ra * 3 + 2];
                        let dst_row = (ba + ra) * dim_c + bb;
                        for rb in 0..6 {
                            s_mat[dst_row + rb] -=
                                a0 * eb[rb * 3] + a1 * eb[rb * 3 + 1] + a2 * eb[rb * 3 + 2];
                        }
                    }
                }
            }
        }

        let Some(dx_c) = solve_spd(&s_mat, &rhs_c, dim_c).or_else(|| solve_linear(&s_mat, &rhs_c, dim_c))
        else {
            lambda = (lambda * 10.0).min(1e7);
            continue;
        };

        // Back-substitute point updates dx_p = H_pp^-1 (g_p - sum_c E_c^T dx_c).
        let mut cand_poses = frame_poses.to_vec();
        let mut step_norm2 = 0.0;
        for (ci, &kf) in active_kfs.iter().enumerate() {
            let b = ci * 6;
            let dw = DVec3::new(dx_c[b], dx_c[b + 1], dx_c[b + 2]);
            let dt = DVec3::new(dx_c[b + 3], dx_c[b + 4], dx_c[b + 5]);
            step_norm2 += dw.length_squared() + dt.length_squared();
            let old = cand_poses[kf].unwrap();
            let dr = so3_exp(dw);
            cand_poses[kf] = Some(CameraPose {
                r: project_so3(dr * old.r),
                t: dr * old.t + dt,
            });
        }
        let mut cand_pts = map_points.to_vec();
        for pi in 0..np {
            let Some(inv) = h_pp_inv[pi] else { continue };
            let mut rhs_p = DVec3::from_array(g_p[pi]);
            if estimate_focal {
                rhs_p -= h_fp[pi]*dx_c[focal];
            }
            for &(ci, e_blk) in &h_cp[pi] {
                let b = ci * 6;
                for r in 0..6 {
                    let v = dx_c[b + r];
                    rhs_p.x -= e_blk[r * 3] * v;
                    rhs_p.y -= e_blk[r * 3 + 1] * v;
                    rhs_p.z -= e_blk[r * 3 + 2] * v;
                }
            }
            let dp = inv * rhs_p;
            if dp.is_finite() && dp.length() < 5.0 {
                cand_pts[pi].pos += dp;
            }
        }

        let mut candidate=*k;
        if estimate_focal {
            let factor=dx_c[focal].exp();
            candidate.fx*=factor;
            candidate.fy*=factor;
            if !(0.67..1.5).contains(&(candidate.fx/prior)) {
                lambda=(lambda*6.).min(1e7);
                continue;
            }
            step_norm2 += dx_c[focal].powi(2);
        }
        let cand_cost = eval_total_cost(&cand_poses, &cand_pts, &candidate);
        if cand_cost < cur_cost {
            *k=candidate;
            let rel_drop = (cur_cost - cand_cost) / cur_cost.max(1e-9);
            frame_poses.copy_from_slice(&cand_poses);
            map_points.clone_from_slice(&cand_pts);
            cur_cost = cand_cost;
            lambda = (lambda * 0.35).max(1e-6);
            iters_done += 1;
            if rel_drop < (if estimate_focal {1e-7} else {1e-4}) || step_norm2 < 1e-10 {
                break;
            }
        } else {
            lambda = (lambda * 6.0).min(1e7);
        }
    }
    iters_done
}

/// Triangulate a track from all registered keyframes that observe it.
fn triangulate_track_from_keyframes(
    track: &FeatureTrack,
    kf_set: &HashSet<usize>,
    frame_poses: &[Option<CameraPose>],
    k: &Intrinsics,
    min_parallax_deg: f64,
    max_reproj_px: f64,
) -> Option<MapPoint> {
    let obs: Vec<(usize, CameraPose, DVec2)> = track
        .obs
        .iter()
        .filter_map(|&(fi, uv)| {
            if !kf_set.contains(&fi) {
                return None;
            }
            frame_poses[fi].map(|p| (fi, p, uv))
        })
        .collect();
    if obs.len() < 2 {
        return None;
    }

    // Pick the pair with widest camera center baseline to seed DLT cleanly.
    let mut best_pair = (0usize, obs.len() - 1);
    let mut max_base2 = 0.0;
    for a in 0..obs.len() {
        let ca = obs[a].1.center();
        for b in (a + 1)..obs.len() {
            let d2 = ca.distance_squared(obs[b].1.center());
            if d2 > max_base2 {
                max_base2 = d2;
                best_pair = (a, b);
            }
        }
    }
    if max_base2 < 1e-8 {
        return None;
    }

    let dlt_views: Vec<(CameraPose, DVec2)> = vec![
        (obs[best_pair.0].1, k.unproject(obs[best_pair.0].2)),
        (obs[best_pair.1].1, k.unproject(obs[best_pair.1].2)),
    ];
    let x0 = triangulate_multi_dlt(&dlt_views)?;
    let all_views: Vec<(CameraPose, DVec2)> = obs.iter().map(|&(_, p, uv)| (p, uv)).collect();
    let x = refine_point_gn(x0, &all_views, k).unwrap_or(x0);

    // Check cheirality & compute max parallax angle & median reprojection error across all observing KFs.
    let mut valid_obs = Vec::new();
    let mut errs = Vec::new();
    let mut rays = Vec::new();
    for &(fi, pose, uv) in &obs {
        let pc = pose.world_to_cam(x);
        if pc.z <= 0.05 || pc.z > 500.0 {
            continue;
        }
        let Some(pr) = k.project(pc) else { continue };
        let err = pr.distance(uv);
        if err <= max_reproj_px {
            valid_obs.push((fi, uv));
            errs.push(err);
            rays.push((x - pose.center()).normalize());
        }
    }
    if valid_obs.len() < 2 {
        return None;
    }
    let mut max_par = 0.0f64;
    for a in 0..rays.len() {
        for b in (a + 1)..rays.len() {
            let ang = rays[a].dot(rays[b]).clamp(-1.0, 1.0).acos().to_degrees();
            max_par = max_par.max(ang);
        }
    }
    if max_par < min_parallax_deg {
        return None;
    }
    errs.sort_by(f64::total_cmp);
    Some(MapPoint {
        track_id: track.id,
        pos: x,
        color: track.color,
        obs: valid_obs,
        reproj_err_px: errs[errs.len() / 2],
        max_parallax_deg: max_par,
    })
}

struct Inputs<'a> {
    tracks: &'a [FeatureTrack],
    frame_obs: Vec<Vec<(usize, DVec2)>>,
    frame_maps: Vec<HashMap<usize, DVec2>>,
    k: Intrinsics,
}

/// Run complete incremental SfM + Global Schur-Complement BA + Dense per-frame PnP tracking.
pub fn run_incremental_sfm(
    n_frames: usize,
    keyframes: &[usize],
    tracks: &[FeatureTrack],
    k: Intrinsics,
) -> Result<SfmResult> {
    run_with_focal(n_frames,keyframes,tracks,k,false)
}

pub(super) fn run_with_focal(
    n_frames:usize,
    keyframes:&[usize],
    tracks:&[FeatureTrack],
    k:Intrinsics,
    estimate_focal:bool,
)->Result<SfmResult>{
    ensure!(n_frames >= 2 && keyframes.len() >= 2, "need at least 2 keyframes for SfM");
    ensure!(keyframes.iter().all(|&i| i<n_frames) && keyframes.windows(2).all(|p|p[0]<p[1]), "keyframes out of sequence");
    ensure!(tracks.iter().enumerate().all(|(i,t)|t.id==i), "track ID mismatch");

    // Index track observations by frame for fast lookup.
    let mut frame_obs: Vec<Vec<(usize, DVec2)>> = vec![Vec::new(); n_frames];
    for tr in tracks {
        for &(fi, uv) in &tr.obs {
            if fi < n_frames {
                frame_obs[fi].push((tr.id, uv));
            }
        }
    }
    let frame_maps: Vec<HashMap<usize, DVec2>> = frame_obs
        .iter()
        .map(|list| list.iter().copied().collect())
        .collect();

    let inputs = Inputs {tracks, frame_maps, frame_obs, k};
    let mut result = solve_component(&inputs, keyframes, None, 0..=n_frames-1)?;
    recovery::recover(&mut result, keyframes, &inputs);
    if estimate_focal {
        recovery::calibrate(&mut result,keyframes,&inputs);
    }
    let frame_poses = &mut result.frame_poses;
    let frame_pose_source = &mut result.frame_pose_source;
    let warnings = &mut result.warnings;
    // Playback only. Copied endpoints are never treated as measured camera poses.
    let mut interp_count = 0usize;
    for fi in 0..n_frames {
        if frame_poses[fi].is_some() {
            continue;
        }
        let prev = (0..fi).rev().find(|&j| frame_poses[j].is_some());
        let next = ((fi + 1)..n_frames).find(|&j| frame_poses[j].is_some());
        let interp = match (prev, next) {
            (Some(a), Some(b)) => {
                let pa = frame_poses[a].unwrap();
                let pb = frame_poses[b].unwrap();
                let alpha = (fi - a) as f64 / (b - a) as f64;
                let qa = glam::DQuat::from_mat3(&pa.r);
                let qb = glam::DQuat::from_mat3(&pb.r);
                let r = DMat3::from_quat(qa.slerp(qb, alpha));
                let c = pa.center().lerp(pb.center(), alpha);
                Some(CameraPose { r, t: -(r * c) })
            }
            (Some(a), None) => frame_poses[a],
            (None, Some(b)) => frame_poses[b],
            (None, None) => None,
        };
        if let Some(p) = interp {
            frame_poses[fi] = Some(p);
            frame_pose_source[fi] = PoseSource::InterpolatedFallback;
            interp_count += 1;
        }
    }
    if interp_count > 0 {
        warnings.push(format!(
            "interpolated_frames: {interp_count}/{n_frames} frames lacked >=6 3D PnP inliers and used neighbor pose interpolation"
        ));
    }

    Ok(result)
}

/// Independently seed a local solve using the cached tracks, with indices in
/// the original timeline. Never derive landmarks from playback-only poses.
fn solve_component(
    inputs:&Inputs,
    keyframes:&[usize],
    seed_range:Option<std::ops::RangeInclusive<usize>>,
    range:std::ops::RangeInclusive<usize>,
) -> Result<SfmResult> {
    let Inputs{frame_obs,frame_maps,tracks,..}=inputs;
    let n_frames=frame_obs.len();
    let k=inputs.k;
    let mut warnings=Vec::new();
    // The same RANSAC pairs are independent. Partition by the first keyframe
    // and reduce in input order, retaining the first maximum even on ties.
    let search = |lo:usize,hi:usize| {

    let mut best_anchor: Option<(usize, usize, CameraPose, Vec<(usize, DVec3, f64)>, f64, f64)> = None;
    for a_idx in lo..hi {
        let fa = keyframes[a_idx];
        let max_b = (a_idx + 10).min(keyframes.len());
        for b_idx in (a_idx + 1)..max_b {
            let fb = keyframes[b_idx];
            if seed_range.as_ref().is_some_and(|r| !r.contains(&fa) && !r.contains(&fb)) {continue;}
            let mut tids = Vec::new();
            let mut uv1 = Vec::new();
            let mut uv2 = Vec::new();
            for &(tid, p1) in &frame_obs[fa] {
                if let Some(&p2) = frame_maps[fb].get(&tid) {
                    tids.push(tid);
                    uv1.push(p1);
                    uv2.push(p2);
                }
            }
            if tids.len() < 24 {
                continue;
            }
            let Some((e, inliers)) = estimate_essential_ransac(&uv1, &uv2, &k, 2.5, 220) else {
                continue;
            };
            if inliers.len() < 16 {
                continue;
            }
            let Some((pose_b, pts_local, med_par)) =
                decompose_essential_cheirality(e, &uv1, &uv2, &inliers, &k)
            else {
                continue;
            };
            if pts_local.len() < 14 {
                continue;
            }
            let cheiral_ratio = pts_local.len() as f64 / inliers.len() as f64;
            let score = (pts_local.len() as f64) * med_par.clamp(0.4, 16.0) * cheiral_ratio;
            let mapped_pts: Vec<(usize, DVec3, f64)> = pts_local
                .into_iter()
                .map(|(local_i, p, ang)| (tids[local_i], p, ang))
                .collect();
            if best_anchor.as_ref().is_none_or(|b| score > b.5) {
                best_anchor = Some((a_idx, b_idx, pose_b, mapped_pts, med_par, score));
            }
        }
    }

    best_anchor
    };
    let n=keyframes.len();
    let threads=super::workers(6).min(n.div_ceil(2));
    let best_anchor=if threads>1 {
        std::thread::scope(|scope|{
            let chunk=n.div_ceil(threads);
            let jobs:Vec<_>=(0..n).step_by(chunk)
                .map(|i| scope.spawn(move||search(i,(i+chunk).min(n)))).collect();
            jobs.into_iter().filter_map(|j|j.join().expect("anchor worker"))
                .reduce(|a,b| if b.5>a.5{b}else{a})
        })
    } else { search(0,n) };

    let (anchor_a_idx, anchor_b_idx, pose_b, init_pts, anchor_par, _) = match best_anchor {
        Some(a) => a,
        None => bail!("insufficient two-view feature parallax across clip to initialize 3D camera poses"),
    };
    let fa = keyframes[anchor_a_idx];
    let fb = keyframes[anchor_b_idx];
    if anchor_par < 1.5 {
        warnings.push(format!(
            "low_parallax_initialization: anchor pair ({fa}->{fb}) median parallax is only {anchor_par:.2} deg; depth uncertainty is elevated"
        ));
    }

    let mut frame_poses: Vec<Option<CameraPose>> = vec![None; n_frames];
    let mut frame_pose_source = vec![PoseSource::Unregistered; n_frames];
    let mut frame_inliers = vec![0usize; n_frames];
    let mut frame_reproj_err_px = vec![0.0f64; n_frames];

    frame_poses[fa] = Some(CameraPose::IDENTITY);
    frame_pose_source[fa] = PoseSource::Anchor;
    frame_inliers[fa] = init_pts.len();
    frame_poses[fb] = Some(pose_b);
    frame_pose_source[fb] = PoseSource::Anchor;
    frame_inliers[fb] = init_pts.len();

    let mut track_to_mp: HashMap<usize, usize> = HashMap::new();
    let mut map_points: Vec<MapPoint> = Vec::new();
    for (tid, pos, ang) in init_pts {
        if ang < 0.6 {
            continue;
        }
        let mp_idx = map_points.len();
        track_to_mp.insert(tid, mp_idx);
        map_points.push(MapPoint {
            track_id: tid,
            pos,
            color: tracks[tid].color,
            obs: vec![(fa, frame_maps[fa][&tid]), (fb, frame_maps[fb][&tid])],
            reproj_err_px: 0.0,
            max_parallax_deg: ang,
        });
    }

    let mut registered_kfs: HashSet<usize> = HashSet::from([fa, fb]);

    // 2. Grow incrementally across ALL keyframes (between fa..fb, forward after fb, backward before fa).
    let mut growth_order: Vec<usize> = Vec::new();
    for i in (anchor_a_idx + 1)..anchor_b_idx {
        growth_order.push(keyframes[i]);
    }
    for i in (anchor_b_idx + 1)..keyframes.len() {
        growth_order.push(keyframes[i]);
    }
    for i in (0..anchor_a_idx).rev() {
        growth_order.push(keyframes[i]);
    }

    let mut added_since_ba = 0usize;
    let mut total_ba_iters = 0usize;

    for kf in growth_order {
        // Find nearest already-registered keyframe for warm start.
        let nearest_reg = registered_kfs
            .iter()
            .copied()
            .min_by_key(|&r| (r.abs_diff(kf), r));
        let warm = nearest_reg.and_then(|r| frame_poses[r]);

        // Gather 2D-3D correspondences for this keyframe.
        let mut pts3 = Vec::new();
        let mut uvs = Vec::new();
        let mut corresp_mp = Vec::new();
        for &(tid, uv) in &frame_obs[kf] {
            if let Some(&mpi) = track_to_mp.get(&tid) {
                pts3.push(map_points[mpi].pos);
                uvs.push(uv);
                corresp_mp.push(mpi);
            }
        }

        let mut registered = false;
        if pts3.len() >= 8 {
            if let Some((pose, inliers, med_err)) = estimate_pnp_robust(&pts3, &uvs, &k, warm, 4.0) {
                if inliers >= 8 && med_err < 6.0 {
                    frame_poses[kf] = Some(pose);
                    frame_pose_source[kf] = PoseSource::KeyframePnp;
                    frame_inliers[kf] = inliers;
                    frame_reproj_err_px[kf] = med_err;
                    // Attach inlier observations to existing map points.
                    for (ci, &mpi) in corresp_mp.iter().enumerate() {
                        if let Some(pr) = pose.project(&k, pts3[ci]) {
                            if pr.distance(uvs[ci]) < 4.0 {
                                map_points[mpi].obs.push((kf, uvs[ci]));
                            }
                        }
                    }
                    registered = true;
                }
            }
        }

        // An essential-matrix translation is direction-only. A guessed
        // length or frozen centre may seed a candidate, never a 3D point.
        if registered {
            registered_kfs.insert(kf);
            // Triangulate new tracks visible in this keyframe + any earlier registered keyframe.
            for &(tid, _) in &frame_obs[kf] {
                if track_to_mp.contains_key(&tid) {
                    continue;
                }
                if let Some(mp) =
                    triangulate_track_from_keyframes(&tracks[tid], &registered_kfs, &frame_poses, &k, 1.0, 3.5)
                {
                    let idx = map_points.len();
                    track_to_mp.insert(tid, idx);
                    map_points.push(mp);
                }
            }
            added_since_ba += 1;
            if added_since_ba >= 5 {
                total_ba_iters +=
                    bundle_adjust_schur(keyframes, fa, &mut frame_poses, &mut map_points, &k, 8);
                added_since_ba = 0;
            }
        }
    }

    // 3. Final global Bundle Adjustment + outlier pruning + second polish pass.
    total_ba_iters += bundle_adjust_schur(keyframes, fa, &mut frame_poses, &mut map_points, &k, 16);
    // Prune high-error 3D outliers (> 3.5 px median reprojection error) and re-polish.
    for mp in &mut map_points {
        let mut errs = Vec::new();
        for &(fi, uv) in &mp.obs {
            if let Some(pose) = frame_poses[fi] {
                if let Some(pr) = pose.project(&k, mp.pos) {
                    errs.push(pr.distance(uv));
                }
            }
        }
        errs.sort_by(f64::total_cmp);
        mp.reproj_err_px = errs.get(errs.len() / 2).copied().unwrap_or(999.0);
    }
    let before_prune = map_points.len();
    map_points.retain(|mp| mp.reproj_err_px <= 3.5 && mp.obs.len() >= 2 && mp.pos.is_finite());
    if map_points.len() < before_prune && map_points.len() >= 12 {
        total_ba_iters +=
            bundle_adjust_schur(keyframes, fa, &mut frame_poses, &mut map_points, &k, 10);
    }

    // 4. Register ALL remaining intermediate frames via warm-started Huber LM PnP.
    let mut result = SfmResult {
        intrinsics: k, frame_poses, frame_pose_source, frame_inliers, frame_reproj_err_px, map_points,
        anchor_pair: (fa, fb), anchor_parallax_deg: anchor_par, median_reproj_err_px:0.,
        ba_iterations: total_ba_iters, recovery: Recovery::default(), warnings,
    };
    register_frames(&mut result, inputs, range);
    Ok(result)
}

fn register_frames(res:&mut SfmResult,inputs:&Inputs,range:std::ops::RangeInclusive<usize>){
    let Inputs{frame_obs,..}=inputs;
    let SfmResult{frame_poses,frame_pose_source,frame_inliers,frame_reproj_err_px,map_points,..}=res;
    let n_frames=frame_poses.len();
    let k=res.intrinsics;
    let track_to_mp:HashMap<_,_>=map_points.iter().enumerate().map(|(i,p)|(p.track_id,i)).collect();
    let mut last_good: Option<CameraPose> = frame_poses[res.anchor_pair.0];
    for fi in range {
        if frame_poses[fi].is_some() {
            last_good = frame_poses[fi];
            // Recompute final reprojection error on keyframes.
            let pose = frame_poses[fi].unwrap();
            let mut errs = Vec::new();
            for &(tid, uv) in &frame_obs[fi] {
                if let Some(&mpi) = track_to_mp.get(&tid) {
                    if let Some(pr) = pose.project(&k, map_points[mpi].pos) {
                        let e = pr.distance(uv);
                        if e < 5.0 {
                            errs.push(e);
                        }
                    }
                }
            }
            errs.sort_by(f64::total_cmp);
            frame_inliers[fi] = errs.len();
            frame_reproj_err_px[fi] = errs.get(errs.len() / 2).copied().unwrap_or(0.0);
            continue;
        }
        let nearest = (0..n_frames)
            .filter(|&j| frame_poses[j].is_some())
            .min_by_key(|&j| j.abs_diff(fi))
            .and_then(|j| frame_poses[j])
            .or(last_good);

        let mut pts3 = Vec::new();
        let mut uvs = Vec::new();
        for &(tid, uv) in &frame_obs[fi] {
            if let Some(&mpi) = track_to_mp.get(&tid) {
                pts3.push(map_points[mpi].pos);
                uvs.push(uv);
            }
        }
        if pts3.len() >= 6 {
            if let Some((pose, inl, med)) = estimate_pnp_robust(&pts3, &uvs, &k, nearest, 4.0) {
                if inl >= 6 && med < 6.0 {
                    frame_poses[fi] = Some(pose);
                    frame_pose_source[fi] = PoseSource::FramePnp;
                    frame_inliers[fi] = inl;
                    frame_reproj_err_px[fi] = med;
                    last_good = Some(pose);
                }
            }
        }
    }

    // Recompute final map-point reprojection errors + global median.
    let mut all_errs = Vec::new();
    for mp in map_points.iter_mut() {
        let mut errs = Vec::new();
        for &(fi, uv) in &mp.obs {
            if let Some(pose) = frame_poses[fi] {
                if let Some(pr) = pose.project(&k, mp.pos) {
                    let e = pr.distance(uv);
                    errs.push(e);
                    all_errs.push(e);
                }
            }
        }
        errs.sort_by(f64::total_cmp);
        mp.reproj_err_px = errs.get(errs.len() / 2).copied().unwrap_or(999.0);
    }
    all_errs.sort_by(f64::total_cmp);
    res.median_reproj_err_px = all_errs.get(all_errs.len()/2).copied().unwrap_or(0.0);
}
