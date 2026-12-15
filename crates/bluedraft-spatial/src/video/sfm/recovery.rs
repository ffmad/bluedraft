//! Reconstruct locally disconnected spans in the original track space.
//! Playback interpolation is deliberately the last step: an estimated or
//! copied camera must never vote on a landmark, alignment, or bundle solve.
use super::*;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Recovery {
    pub attempts: usize,
    pub merged: usize,
    pub recovered_frames: Vec<usize>,
    pub rejected: Vec<String>,
    pub elapsed_us: u64,
}

struct Similarity {
    r: DMat3,
    t: DVec3,
    s: f64,
}
impl Similarity {
    fn point(&self, p: DVec3) -> DVec3 {
        self.r * p * self.s + self.t
    }
    fn pose(&self, p: CameraPose) -> CameraPose {
        let r = p.r * self.r.transpose();
        CameraPose {
            r,
            t: -(r * self.point(p.center())),
        }
    }
}

/// Camera-to-camera rotations determine orientation even for near-linear walks.
/// Position-only Procrustes would have an unconstrained roll in this case.
fn alignment(pairs: &[(CameraPose, CameraPose)]) -> Result<Similarity, &'static str> {
    if pairs.len() < 5 {
        return Err("insufficient_overlap");
    }
    let n = pairs.len() as f64;
    let mut rotation = DMat3::ZERO;
    let (mut ca, mut cb) = (DVec3::ZERO, DVec3::ZERO);
    for (a, b) in pairs {
        rotation += b.r.transpose() * a.r;
        ca += a.center();
        cb += b.center();
    }
    ca /= n;
    cb /= n;
    let r = project_so3(rotation);
    let (mut cross, mut energy, mut diameter) = (0., 0., 0f64);
    let mut angle = Vec::with_capacity(pairs.len());
    for (a, b) in pairs {
        let x = a.center() - ca;
        let y = b.center() - cb;
        cross += (r * x).dot(y);
        energy += x.length_squared();
        diameter = diameter.max(y.length());
        let d = b.r * r * a.r.transpose();
        angle.push(
            ((d.x_axis.x + d.y_axis.y + d.z_axis.z - 1.) * 0.5)
                .clamp(-1., 1.)
                .acos()
                .to_degrees(),
        );
    }
    angle.sort_by(f64::total_cmp);
    if angle[(9 * angle.len() - 1) / 10] > 2.0 {
        return Err("rotation_disagreement");
    }
    let s = cross / energy;
    if !s.is_finite() || !(0.01..=100.).contains(&s) || diameter < 1e-4 {
        return Err("unstable_scale");
    }
    let t = cb - r * ca * s;
    let result = Similarity { r, t, s };
    // A single discontinuous pose can be hidden in a long, otherwise
    // accurate overlap. Bound both RMS and peak error in overlap units.
    let rms_limit = 0.05 * diameter;
    let mut err = 0.;
    for (a, b) in pairs {
        let d2 = result.point(a.center()).distance_squared(b.center());
        if !d2.is_finite() || d2 > (2. * rms_limit).powi(2) {
            return Err("position_disagreement");
        }
        err += d2;
    }
    if (err / n).sqrt() > rms_limit {
        return Err("position_disagreement");
    }
    Ok(result)
}

fn supported(rec: &SfmResult, i: usize) -> bool {
    rec.frame_pose_source[i].measured()
        && rec.frame_inliers[i] >= 8
        && rec.frame_reproj_err_px[i] <= 2.5
}
fn merge(
    base: &mut SfmResult,
    local: SfmResult,
    range: std::ops::RangeInclusive<usize>,
) -> Result<(), &'static str> {
    let shared: Vec<_> = range
        .clone()
        .filter(|&i| {
            supported(base, i)
                && supported(&local, i)
                && base.frame_reproj_err_px[i] < 1.5
                && local.frame_reproj_err_px[i] < 1.5
        })
        .filter_map(|i| Some((local.frame_poses[i]?, base.frame_poses[i]?)))
        .collect();
    let tf = alignment(&shared)?;
    let new: Vec<_> = range
        .filter(|&i| {
            (!supported(base, i)
                || (base.frame_pose_source[i] == PoseSource::FramePnp
                    && local.frame_inliers[i] >= base.frame_inliers[i] * 2
                    && local.frame_reproj_err_px[i] < base.frame_reproj_err_px[i]))
                && supported(&local, i)
        })
        .collect();
    if new.is_empty() {
        return Err("no_gain");
    }
    // Require independent geometric support across the join. A smooth but
    // wrong path can align over a short interval with repeated texture.
    let index: HashMap<_, _> = base
        .map_points
        .iter()
        .enumerate()
        .map(|(i, p)| (p.track_id, i))
        .collect();
    let mut common = 0;
    let mut consistent = 0;
    for p in &local.map_points {
        if let Some(&j) = index.get(&p.track_id) {
            let q = &base.map_points[j];
            let x = tf.point(p.pos);
            let mut seen = 0;
            let mut good = 0;
            for &(fi, uv) in &q.obs {
                if let Some(cam) = base.frame_poses[fi] {
                    seen += 1;
                    if cam
                        .project(&base.intrinsics, x)
                        .is_some_and(|v| v.distance(uv) < 4.)
                    {
                        good += 1;
                    }
                }
            }
            if seen >= 2 {
                common += 1;
                if good * 2 >= seen {
                    consistent += 1;
                }
            }
        }
    }

    if consistent < 8 || consistent * 2 < common {
        return Err("landmark_disagreement");
    }
    let mut changed = vec![false; base.frame_poses.len()];
    for &i in &new {
        changed[i] = true;
        base.frame_poses[i] = local.frame_poses[i].map(|p| tf.pose(p));
        base.frame_inliers[i] = local.frame_inliers[i];
        base.frame_reproj_err_px[i] = local.frame_reproj_err_px[i];
        base.frame_pose_source[i] = match local.frame_pose_source[i] {
            PoseSource::FramePnp => PoseSource::FramePnp,
            // The only gauge anchors belong to the original component.
            _ => PoseSource::KeyframePnp,
        };
    }
    for mut mp in local.map_points {
        if !mp.obs.iter().any(|&(i, _)| changed[i]) {
            continue;
        }
        if let Some(&j) = index.get(&mp.track_id) {
            let p = &mut base.map_points[j];
            for (i, uv) in mp.obs {
                if changed[i]
                    && base.frame_poses[i]
                        .and_then(|c| c.project(&base.intrinsics, p.pos))
                        .is_some_and(|v| v.distance(uv) < 3.5)
                {
                    p.obs.push((i, uv));
                }
            }
        } else {
            mp.pos = tf.point(mp.pos);
            mp.obs.retain(|&(i, uv)| {
                base.frame_poses[i]
                    .and_then(|c| c.project(&base.intrinsics, mp.pos))
                    .is_some_and(|v| v.distance(uv) < 3.5)
            });
            if mp.obs.len() >= 2 {
                base.map_points.push(mp);
            }
        }
    }
    base.recovery.recovered_frames.extend(new);
    base.ba_iterations += local.ba_iterations;
    base.recovery.merged += 1;
    Ok(())
}

fn bridge_frames(window: &[usize], frames: &[Vec<(usize, DVec2)>]) -> Vec<usize> {
    let mut local = Vec::with_capacity(2 * window.len());
    for pair in window.windows(2) {
        let [a, b] = [pair[0], pair[1]];
        local.push(a);
        let mid = a + (b - a) / 2;
        // Minimum correspondence count in solve_component.
        if mid > a && frames[mid].len() >= 24 {
            local.push(mid);
        }
    }
    if let Some(&last) = window.last() {
        local.push(last)
    }
    local
}

/// Retry at most two independent breaks. Request neighboring views in both
/// directions, so the same code handles an interrupted middle or either end.
pub(super) fn recover(base: &mut SfmResult, kfs: &[usize], inputs: &Inputs) {
    let started = std::time::Instant::now();
    let stable = |r: &SfmResult, i| {
        supported(r, i)
            && matches!(
                r.frame_pose_source[i],
                PoseSource::Anchor | PoseSource::KeyframePnp
            )
    };
    let mut runs = Vec::new();
    let mut i = 0;
    while i < kfs.len() {
        if stable(base, kfs[i]) {
            i += 1;
            continue;
        }
        let begin = i;
        while i < kfs.len() && !stable(base, kfs[i]) {
            i += 1;
        }
        if i - begin >= 2 {
            runs.push((begin, i));
        }
    }
    let single_gap = runs.len() == 1;
    runs.sort_by_key(|&(a, b)| std::cmp::Reverse(b - a));
    for (start, end) in runs.into_iter().take(2) {
        let window = &kfs[start.saturating_sub(6)..(end + 6).min(kfs.len())];
        let range = window[0]..=*window.last().unwrap();
        base.recovery.attempts += 1;
        let res = solve_component(
            inputs,
            window,
            Some(kfs[start]..=kfs[end - 1]),
            range.clone(),
        )
        .map_err(|_| "no_independent_anchor")
        .and_then(|local| merge(base, local, range.clone()));
        if let Err(why) = res {
            base.recovery.rejected.push(why.to_owned());
            // A bad rotational seed must never be spliced into the main
            // solution. When this is the only gap, use the remaining attempt
            // to bridge it with actual intermediate tracks. Allow the anchor
            // to fall in the overlap. The same similarity, rotation and
            // shared-landmark checks apply. No re-decoding or new KLT pass.
            if single_gap && why == "rotation_disagreement" && window.len() <= 12 {
                let local = bridge_frames(window, &inputs.frame_obs);
                if local.len() == window.len() {
                    continue;
                }
                base.recovery.attempts += 1;
                let alternate = solve_component(inputs, &local, None, range.clone())
                    .map_err(|_| "no_bridge_anchor")
                    .and_then(|new| merge(base, new, range));
                if let Err(reason) = alternate {
                    base.recovery.rejected.push(reason.into())
                }
            }
        }
    }
    if base.recovery.merged > 0 {
        base.recovery.recovered_frames.sort_unstable();
        base.recovery.recovered_frames.dedup();
        polish(base, kfs, inputs);
    }
    base.recovery.elapsed_us = started.elapsed().as_micros() as u64;
}

/// Refine the merged cameras and landmarks together. Refit intermediate
/// cameras with the corrected landmarks, never with an interpolated seed.
fn polish(base: &mut SfmResult, kfs: &[usize], inputs: &Inputs) {
    let ids: HashSet<usize> = kfs
        .iter()
        .copied()
        .filter(|&i| supported(base, i))
        .collect();
    let mut trial = base.clone();
    trial.map_points = inputs
        .tracks
        .iter()
        .filter_map(|t| {
            triangulate_track_from_keyframes(t, &ids, &base.frame_poses, &base.intrinsics, 1.0, 3.5)
        })
        .collect();
    if trial.map_points.len() < base.map_points.len() * 3 / 4 {
        return;
    }
    trial.ba_iterations += bundle_adjust_schur(
        kfs,
        trial.anchor_pair.0,
        &mut trial.frame_poses,
        &mut trial.map_points,
        &trial.intrinsics,
        8,
    );
    for i in 0..trial.frame_poses.len() {
        if !ids.contains(&i) {
            trial.frame_poses[i] = None;
            trial.frame_pose_source[i] = PoseSource::Unregistered;
            trial.frame_reproj_err_px[i] = 0.;
            trial.frame_inliers[i] = 0;
        }
    }
    let n = trial.frame_poses.len();
    register_frames(&mut trial, inputs, 0..=n - 1);
    if (0..n).all(|i| !supported(base, i) || supported(&trial, i))
        && trial.median_reproj_err_px <= base.median_reproj_err_px * 1.4
    {
        *base = trial;
    }
}

/// Use only well-tracked views to estimate a shared lens correction. The
/// intermediate frames are re-registered under both models and serve as an
/// independent reprojection check outside the keyframe adjustment.
pub(super) fn calibrate(base: &mut SfmResult, kfs: &[usize], inputs: &Inputs) {
    let active: Vec<_> = kfs
        .iter()
        .copied()
        .filter(|&i| supported(base, i))
        .collect();
    if active.len() < 5 || base.map_points.len() < 64 {
        return;
    }
    let mut trial = base.clone();
    let n = trial.frame_poses.len();
    let original = trial.intrinsics.fx;
    trial.ba_iterations += refine_schur(
        &active,
        trial.anchor_pair.0,
        &mut trial.frame_poses,
        &mut trial.map_points,
        &mut trial.intrinsics,
        16,
        true,
    );
    let ratio = trial.intrinsics.fx / original;
    if !(0.71..1.42).contains(&ratio) || (ratio - 1.).abs() < 0.005 {
        return;
    }
    let mut check = Vec::new();
    for i in 0..n {
        if active.binary_search(&i).is_ok() {
            continue;
        }
        if supported(base, i) {
            check.push(i);
        }
        trial.frame_poses[i] = None;
        trial.frame_pose_source[i] = PoseSource::Unregistered;
        trial.frame_inliers[i] = 0;
        trial.frame_reproj_err_px[i] = 0.;
    }
    if check.len() < 4 {
        return;
    }
    register_frames(&mut trial, inputs, 0..=n - 1);
    // Intermediate images have a different inlier set after each PnP
    // fit. Compare the same observations, including points dropped by
    // either fit, with squared loss clipped at the BA Huber transition.
    // Require support across time instead of one highly textured view.
    let mut by_track = vec![None; inputs.tracks.len()];
    for (a, b) in base.map_points.iter().zip(&trial.map_points) {
        debug_assert_eq!(a.track_id, b.track_id);
        by_track[a.track_id] = Some((a.pos, b.pos));
    }
    let mut costs = [[0.; 2]; 4];
    let mut hits = 0;
    let cost = |p: Option<CameraPose>, k: &Intrinsics, x: DVec3, u: DVec2| {
        p.and_then(|c| c.project(k, x))
            .map_or(6.25, |v| v.distance_squared(u).min(6.25))
    };
    for (j, &i) in check.iter().enumerate() {
        let loss = &mut costs[j * 4 / check.len()];
        let mut c = [0.; 2];
        for &(track, uv) in &inputs.frame_obs[i] {
            let Some((a, b)) = by_track[track] else {
                continue;
            };
            c[0] += cost(base.frame_poses[i], &base.intrinsics, a, uv);
            c[1] += cost(trial.frame_poses[i], &trial.intrinsics, b, uv);
        }
        hits += usize::from(c[1] < c[0]);
        loss[0] += c[0];
        loss[1] += c[1];
    }
    let total = costs.iter().fold([0.; 2], |[a, b], v| [a + v[0], b + v[1]]);
    let won = costs.iter().filter(|r| r[1] < r[0]).count();
    let reliable = won >= 3 && total[1] < total[0] && hits * 2 > check.len();
    // With a merged map reprojection gains can hide a change of gauge
    // across the join. Require agreement in every time interval.
    let reliable = reliable && (base.recovery.merged == 0 || won == costs.len());
    let count = |r: &SfmResult| check.iter().map(|&i| r.frame_inliers[i]).sum::<usize>();
    if (0..n).all(|i| !supported(base, i) || supported(&trial, i))
        && trial.median_reproj_err_px <= base.median_reproj_err_px * 1.01
        && count(&trial) * 100 >= count(base) * 99
        && reliable
    {
        *base = trial;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bridge_uses_unique_real_frames_and_skips_blanks() {
        let mut obs = vec![vec![(0, DVec2::ZERO); 32]; 14];
        obs[8].clear();
        assert_eq!(
            bridge_frames(&[0, 1, 5, 11, 13], &obs),
            [0, 1, 3, 5, 11, 12, 13]
        );
    }

    #[test]
    fn variable_focal_orbit_respects_locked_lenses() {
        // No image annotations or driver metadata enter the fit.
        let guess = Intrinsics::from_fov_deg(480, 360, 64.);
        let count = 25;
        let keyframes = (0..count).step_by(3).collect::<Vec<_>>();
        for fov in [55., 76.] {
            let lens = Intrinsics::from_fov_deg(480, 360, fov);
            let poses: Vec<_> = (0..count)
                .map(|i| {
                    let t = i as f64 / (count - 1) as f64;
                    let r = DMat3::from_rotation_x(0.2 * (4. * t).sin())
                        * DMat3::from_rotation_y(1.4 * t);
                    let center = r.transpose()
                        * DVec3::new(0.13 * t, 0.07 * t, -4.0 - 0.15 * (t * 5.).sin());
                    CameraPose {
                        r,
                        t: -(r * center),
                    }
                })
                .collect();
            let mut rng = Rng::new(91);
            let mut sample = || rng.next_u64() as f64 / u64::MAX as f64 - 0.5;
            let tracks: Vec<_> = (0..144)
                .map(|id| {
                    let p = DVec3::new(sample() * 2., sample() * 1.7, sample() * 2.);
                    FeatureTrack {
                        id,
                        color: [0; 3],
                        obs: poses
                            .iter()
                            .enumerate()
                            .map(|(i, cam)| {
                                (
                                    i,
                                    cam.project(&lens, p).unwrap()
                                        + DVec2::new(sample(), sample()) * 0.20,
                                )
                            })
                            .collect(),
                    }
                })
                .collect();
            let locked = run_incremental_sfm(count, &keyframes, &tracks, guess).unwrap();
            let fit = run_with_focal(count, &keyframes, &tracks, guess, true).unwrap();
            eprintln!(
                "{}° locked residual {:.3}px, refined {:.3}px, {:.2} vs {:.2}",
                fov,
                locked.median_reproj_err_px,
                fit.median_reproj_err_px,
                fit.intrinsics.fx,
                lens.fx
            );
            assert_eq!(locked.intrinsics.fx, guess.fx);
            assert!(fit.median_reproj_err_px < locked.median_reproj_err_px);
            assert!((fit.intrinsics.fx / lens.fx - 1.).abs() < 0.025);
        }
    }
    #[test]
    fn aligns_linear_translated_cameras_without_roll_or_unit_ambiguity() {
        let truth = Similarity {
            r: DMat3::from_rotation_x(0.9),
            t: DVec3::new(1., 2., 3.),
            s: 1.73,
        };
        let mut pairs: Vec<_> = (0..8)
            .map(|i| {
                let c = CameraPose {
                    r: DMat3::IDENTITY,
                    t: DVec3::X * (i as f64),
                };
                (c, truth.pose(c))
            })
            .collect();
        let got = alignment(&pairs).unwrap();
        assert!(got.point(DVec3::Z).distance(truth.point(DVec3::Z)) < 1e-8);
        assert!(alignment(&pairs[..4]).is_err());
        // A small isolated drift is allowed. One bad witness whose
        // displacement still passes RMS alone must fail the peak check.
        pairs[4].1.t.y += 0.06;
        assert!(alignment(&pairs).is_ok());
        pairs[4].1.t.y += 0.84;
        assert!(alignment(&pairs).is_err());
        let frozen = vec![(CameraPose::IDENTITY, CameraPose::IDENTITY); 6];
        assert!(alignment(&frozen).is_err());
    }
}
