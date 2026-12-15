//! Rotation-constrained bundle adjustment for a rigid subject on a turntable.
//! A stationary camera sees a single axis at a fixed distance. A free 6-DOF
//! solution can walk off that circle even when its pixel residual is small.
//! The table may slow, stop and reverse. Every angle is a separate unknown.
use super::{
    linalg::{so3_exp, solve_spd},
    sfm::{CameraPose, Intrinsics, MapPoint, PoseSource, SfmResult},
    track::FeatureTrack,
};
use glam::{DMat3, DVec3};
use std::collections::HashSet;

#[derive(Clone)]
struct Axis {
    // Rotation from a frame with Y along the axle and Z the closest ray to
    // the axle. The distance of that ray is set to one (monocular gauge).
    basis: DMat3,
    theta: Vec<f64>,
}
impl Axis {
    fn cameras(&self) -> Vec<CameraPose> {
        self.theta
            .iter()
            .map(|&a| CameraPose {
                r: self.basis * DMat3::from_rotation_y(a),
                t: self.basis.z_axis,
            })
            .collect()
    }
}
fn median(x: &mut [f64]) -> f64 {
    let n = x.len();
    *x.select_nth_unstable_by(n / 2, f64::total_cmp).1
}
fn med_axis(q: &[DVec3]) -> DVec3 {
    let val = |k: usize| median(&mut q.iter().map(|p| p[k]).collect::<Vec<_>>());
    DVec3::new(val(0), val(1), val(2)).normalize_or_zero()
}
fn skew(m: DMat3) -> DVec3 {
    0.5 * DVec3::new(
        m.y_axis.z - m.z_axis.y,
        m.z_axis.x - m.x_axis.z,
        m.x_axis.y - m.y_axis.x,
    )
}
fn cosine(m: DMat3) -> f64 {
    ((m.x_axis.x + m.y_axis.y + m.z_axis.z - 1.) * 0.5).clamp(-1., 1.)
}
fn initialize(rec: &SfmResult, keys: &[usize]) -> Option<Axis> {
    let mut axes = Vec::new();
    let mut offsets = Vec::new();
    let n = rec.frame_poses.len();
    let supported = |i: usize| {
        rec.frame_pose_source[i].measured()
            && rec.frame_inliers[i] >= 10
            && rec.frame_reproj_err_px[i] < 2.
    };
    for (k, &i) in keys.iter().enumerate() {
        if !supported(i) {
            continue;
        }
        let a = rec.frame_poses[i]?;
        for &j in keys[k + 1..].iter().take(6) {
            if !supported(j) {
                continue;
            }
            let b = rec.frame_poses[j]?;
            let r = b.r * a.r.transpose();
            let mut y = skew(r).normalize_or_zero();
            let c = cosine(r);
            if !(0.0..0.98).contains(&c) || y.length() < 0.9 {
                continue;
            }
            // t = (I - R) o. Invert in the plane normal to the axle.
            let t = b.t - r * a.t;
            let z = (t - y * y.dot(t) + skew(r).cross(t) / (1. - c)).normalize_or_zero();
            if z.z < 0.35 {
                continue;
            }
            if y.y < 0. {
                y = -y;
            }
            axes.push(y);
            offsets.push(z);
        }
    }
    if axes.len() < 3 {
        return None;
    }
    let y = med_axis(&axes);
    let x = y.cross(med_axis(&offsets)).normalize_or_zero();
    let z = x.cross(y);
    if z.z < 0.35 {
        return None;
    }
    let basis = DMat3::from_cols(x, y, z);
    let mut known = Vec::new();
    for i in 0..n {
        if !supported(i) {
            continue;
        }
        let p = rec.frame_poses[i]?;
        if let Some(&(j, _)) = known.last() {
            let a: CameraPose = rec.frame_poses[j]?;
            let r = p.r * a.r.transpose();
            let step = skew(r).dot(y).atan2(cosine(r));
            let last = known.last()?.1;
            known.push((i, last + step));
        } else {
            known.push((i, 0.));
        }
    }
    if known.len() < 6 {
        return None;
    }
    let velocity = |sample: &[(usize, f64)]| {
        median(
            &mut sample
                .windows(2)
                .map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0) as f64)
                .collect::<Vec<_>>(),
        )
    };
    let pre = velocity(&known[..known.len().min(12)]);
    let post = velocity(&known[known.len().saturating_sub(12)..]);
    let mut theta = vec![0.; n];
    for (i, a) in theta.iter_mut().enumerate() {
        let j = known.partition_point(|p| p.0 < i);
        *a = if j == 0 {
            pre * (i as f64 - known[0].0 as f64)
        } else if j == known.len() {
            known[j - 1].1 + post * (i - known[j - 1].0) as f64
        } else {
            let (lo, l) = known[j - 1];
            let (hi, h) = known[j];
            l + (h - l) * (i - lo) as f64 / (hi - lo) as f64
        };
    }
    Some(Axis { basis, theta })
}
struct Point<'a> {
    track: &'a FeatureTrack,
    x: DVec3,
}
fn lift<'a>(c: &[CameraPose], k: &Intrinsics, tracks: &'a [FeatureTrack]) -> Vec<Point<'a>> {
    let mut res = vec![];
    for t in tracks {
        if t.obs.len() < 4 {
            continue;
        }
        let mut a = DMat3::ZERO;
        let mut b = DVec3::ZERO;
        for &(i, uv) in &t.obs {
            let v = (c[i].r.transpose() * k.unproject(uv).extend(1.)).normalize();
            let m = DMat3::IDENTITY - outer(v, v);
            a += m;
            b += m * c[i].center();
        }
        if a.determinant() < 1e-8 {
            continue;
        }
        let x = a.inverse() * b;
        if x.is_finite() && x.length() < 5. {
            let valid = t
                .obs
                .iter()
                .filter(|&&(i, p)| c[i].project(k, x).is_some_and(|u| u.distance(p) < 8.))
                .count();
            if valid * 2 >= t.obs.len() {
                res.push(Point { track: t, x })
            }
        }
    }
    res
}
fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}
struct Back {
    inv: DMat3,
    g: DVec3,
    couplings: Vec<(usize, DVec3)>,
}
fn cost(k: &Intrinsics, c: &[CameraPose], pts: &[Point], delta: &[DVec3], threshold: f64) -> f64 {
    let cost = pts
        .iter()
        .enumerate()
        .map(|(j, p)| {
            let x = p.x + delta.get(j).copied().unwrap_or_default();
            p.track
                .obs
                .iter()
                .map(|&(i, uv)| {
                    let a = c[i].project(k, x).map_or(1e6, |u| u.distance_squared(uv));
                    threshold * (1. + a / threshold).ln()
                })
                .sum::<f64>()
        })
        .sum::<f64>();
    cost
}
/// Eliminate the three coordinates of each point locally. Each row couples
/// the three shared axis parameters to just one angular coordinate per view.
fn refine(state: &mut Axis, k: &Intrinsics, pts: &mut [Point], iters: usize, sigma: f64) -> usize {
    let d = 3 + state.theta.len();
    let mut lm = 1e-4;
    let mut used = 0;
    let mut cameras = state.cameras();
    let th = sigma * sigma;
    let mut score = cost(k, &cameras, pts, &[], th);
    for _ in 0..iters {
        let mut h = vec![0.; d * d];
        let mut b = vec![0.; d];
        let mut back = Vec::with_capacity(pts.len());
        for p in pts.iter() {
            let mut couplings = vec![(0, DVec3::ZERO), (1, DVec3::ZERO), (2, DVec3::ZERO)];
            let mut a = DMat3::ZERO;
            let mut g = DVec3::ZERO;
            for &(i, uv) in &p.track.obs {
                let pose = cameras[i];
                let u = pose.world_to_cam(p.x);
                let Some(pred) = k.project(u) else { continue };
                let e = uv - pred;
                let w = th / (th + e.length_squared());
                let v = state.basis.y_axis.cross(u - pose.t);
                let mut cp = DVec3::ZERO;
                for (j, r) in [
                    (DVec3::new(k.fx, 0., k.cx - pred.x) / u.z, e.x),
                    (DVec3::new(0., k.fy, k.cy - pred.y) / u.z, e.y),
                ] {
                    let dr = u.cross(j);
                    let dj = [dr.x, dr.y, dr.z, v.dot(j)];
                    let ids = [0, 1, 2, 3 + i];
                    let dp = pose.r.transpose() * j;
                    a += outer(dp, dp * w);
                    g += dp * (w * r);
                    for (&l, &f) in ids.iter().zip(&dj) {
                        b[l] += w * f * r;
                        for (&m, &z) in ids.iter().zip(&dj) {
                            h[l * d + m] += w * f * z;
                        }
                        if l < 3 {
                            couplings[l].1 += dp * (w * f)
                        } else {
                            cp += dp * (w * f)
                        }
                    }
                }
                couplings.push((3 + i, cp));
            }
            a += DMat3::from_diagonal(
                DVec3::new(a.x_axis.x, a.y_axis.y, a.z_axis.z) * lm + DVec3::splat(1e-7),
            );
            let inv = a.inverse();
            for &(i, p) in &couplings {
                let q = inv * p;
                b[i] -= q.dot(g);
                for &(j, r) in &couplings {
                    h[i * d + j] -= q.dot(r);
                }
            }
            back.push(Back { inv, g, couplings });
        }
        for i in 0..d {
            h[i * d + i] += h[i * d + i].abs() * lm + 1e-7;
        }
        // Fix the gauge at one frame in the middle of the clip.
        let gauge = (d - 3) / 2 + 3;
        h[gauge * d + gauge] += 1e10;
        let Some(step) = solve_spd(&h, &b, d) else {
            break;
        };
        let dr = DVec3::from_slice(&step[..3]);
        if !dr.is_finite()
            || dr.length() > 0.4
            || step.iter().any(|x| !x.is_finite() || x.abs() > 0.8)
        {
            lm *= 8.;
            continue;
        }
        let mut trial = state.clone();
        trial.basis = so3_exp(dr) * state.basis;
        for (i, t) in trial.theta.iter_mut().enumerate() {
            *t += step[i + 3]
        }
        let dx: Vec<_> = back
            .iter()
            .map(|p| {
                let mut g = p.g;
                for &(i, q) in &p.couplings {
                    g -= q * step[i]
                }
                p.inv * g
            })
            .collect();
        let c = trial.cameras();
        let next = cost(k, &c, pts, &dx, th);
        if next < score {
            let drop = score - next;
            *state = trial;
            cameras = c;
            score = next;
            used += 1;
            for (p, x) in pts.iter_mut().zip(dx) {
                p.x += x
            }
            lm = (lm * 0.35).max(1e-8);
            if drop < 1e-5 * score {
                break;
            }
        } else {
            lm *= 6.;
        }
    }
    used
}
pub(super) fn constrain(rec: &mut SfmResult, tracks: &[FeatureTrack], keys: &[usize]) -> bool {
    let Some(mut state) = initialize(rec, keys) else {
        return false;
    };
    let k = rec.intrinsics;
    let mut iters = 0;
    let mut pts = lift(&state.cameras(), &k, tracks);
    if pts.len() < 16 {
        return false;
    }
    iters += refine(&mut state, &k, &mut pts, 13, 2.);
    let mut pts = lift(&state.cameras(), &k, tracks);
    iters += refine(&mut state, &k, &mut pts, 10, 0.85);
    let c = state.cameras();
    let n = c.len();
    let mut errs = vec![Vec::new(); n];
    let mut map = vec![];
    let kset: HashSet<_> = keys.iter().copied().collect();
    for p in pts {
        let mut obs = Vec::new();
        let mut errors = vec![];
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &(i, uv) in &p.track.obs {
            if let Some(err) = c[i]
                .project(&k, p.x)
                .map(|u| u.distance(uv))
                .filter(|&err| err < 2.5)
            {
                errors.push((i, err));
                if kset.contains(&i) {
                    obs.push((i, uv));
                }
                lo = lo.min(state.theta[i]);
                hi = hi.max(state.theta[i]);
            }
        }
        if errors.len() < 4 || errors.len() * 2 < p.track.obs.len() || hi - lo < 0.06 {
            continue;
        }
        for &(i, e) in &errors {
            errs[i].push(e);
        }
        if obs.len() >= 2 {
            map.push(MapPoint {
                track_id: p.track.id,
                pos: p.x,
                color: p.track.color,
                obs,
                reproj_err_px: median(&mut errors.iter().map(|v| v.1).collect::<Vec<_>>()),
                max_parallax_deg: (hi - lo).to_degrees().min(180.),
            });
        }
    }
    if map.len() < 12 || errs.iter().filter(|x| x.len() >= 8).count() * 10 < n * 9 {
        return false;
    }
    let mut total: Vec<f64> = errs.iter().flatten().copied().collect();
    let err = median(&mut total);
    if !err.is_finite() || err > 1.2 {
        return false;
    }
    if errs.iter().any(|e| e.len() < 6) {
        return false;
    }
    for i in 0..n {
        rec.frame_poses[i] = Some(c[i]);
        rec.frame_reproj_err_px[i] = median(&mut errs[i]);
        rec.frame_inliers[i] = errs[i].len();
        if !rec.frame_pose_source[i].measured() {
            rec.recovery.recovered_frames.push(i);
        }
        rec.frame_pose_source[i] = if rec.anchor_pair.0 == i || rec.anchor_pair.1 == i {
            PoseSource::Anchor
        } else if kset.contains(&i) {
            PoseSource::KeyframePnp
        } else {
            PoseSource::FramePnp
        };
    }
    rec.warnings
        .retain(|w| !w.starts_with("interpolated_frames:"));
    rec.recovery.recovered_frames.sort_unstable();
    rec.recovery.recovered_frames.dedup();
    rec.map_points = map;
    rec.median_reproj_err_px = err;
    rec.ba_iterations += iters;
    true
}
