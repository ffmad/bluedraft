//! Does the observed image motion require different depths?
//!
//! A wrong focal length can let a pan triangulate into a very convincing
//! spherical room. Test two simpler explanations on raw feature tracks,
//! independently of bundle adjustment, pose scale and any depth predictor.
use super::{
    linalg::{project_so3, solve_linear},
    sfm::Intrinsics,
    track::FeatureTrack,
};
use glam::{DMat3, DVec2};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionClass {
    RotationConsistent,
    PlanarOrDistant,
    DepthVariation,
    Inconclusive,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MotionEvidence {
    pub class: MotionClass,
    pub tested_pairs: usize,
    pub rotation_pairs: usize,
    pub depth_pairs: usize,
    pub homography_residual_px: f64,
    pub rotation_residual_px: f64,
    /// Nuisance parameter shared by all rotation fits. Never changes the camera.
    pub rotation_test_fov_deg: f64,
    pub tolerance_px: f64,
}

type Match = (DVec2, DVec2);

fn median(x: &mut [f64]) -> f64 {
    *x.select_nth_unstable_by(x.len() / 2, f64::total_cmp).1
}

fn grid_cell(p: DVec2, k: Intrinsics) -> u16 {
    let ix = (p.x * 4. / k.width as f64).clamp(0., 3.) as u32;
    let iy = (p.y * 4. / k.height as f64).clamp(0., 3.) as u32;
    1 << (4 * iy + ix)
}

// At most one overlapping baseline per sampled start time, including the
// initialization pair. Prefer large flow with support in both images.
fn sample_pairs(
    k: Intrinsics,
    keys: &[usize],
    tracks: &[FeatureTrack],
    anchor: (usize, usize),
    tol: f64,
) -> Vec<Vec<Match>> {
    if keys.len() < 2 {
        return Vec::new();
    }
    let mut by_frame = vec![Vec::new(); keys.len()];
    for t in tracks {
        for &(frame, p) in &t.obs {
            if let Ok(i) = keys.binary_search(&frame) {
                by_frame[i].push(t);
            }
            if !p.is_finite() {
                return Vec::new();
            }
        }
    }
    let mut pairs = Vec::new();
    let count = (keys.len() - 1).min(10);
    let mut starts = (0..count)
        .map(|n| n * (keys.len() - 1) / count)
        .collect::<Vec<_>>();
    if let Ok(i) = keys.binary_search(&anchor.0) {
        starts.push(i);
        starts.sort_unstable();
        starts.dedup();
    }
    for i in starts {
        let a = keys[i];
        let mut best = None;
        let mut score = 0.;
        let targets = if a == anchor.0 {
            [Some(anchor.1), None, None, None]
        } else {
            [1, 2, 4, 8].map(|step| keys.get(i + step).copied())
        };
        for b in targets.into_iter().flatten() {
            let mut matches = Vec::new();
            let (mut source, mut dest) = (0_u16, 0_u16);
            for track in &by_frame[i] {
                let at = |f| {
                    track
                        .obs
                        .binary_search_by_key(&f, |item| item.0)
                        .ok()
                        .map(|j| track.obs[j].1)
                };
                if let (Some(p), Some(q)) = (at(a), at(b)) {
                    matches.push((p, q));
                    source |= grid_cell(p, k);
                    dest |= grid_cell(q, k);
                }
            }
            if matches.len() < 24 || source.count_ones().min(dest.count_ones()) < 4 {
                continue;
            }
            let flow = median(
                &mut matches
                    .iter()
                    .map(|(p, q)| p.distance(*q))
                    .collect::<Vec<_>>(),
            );
            if flow < 4. * tol {
                continue;
            }
            let candidate = flow * (matches.len() as f64).sqrt();
            if candidate > score {
                score = candidate;
                best = Some(matches);
            }
        }
        if let Some(data) = best {
            pairs.push(data);
        }
    }
    pairs
}

fn fit_homography(points: &[Match], weights: &[f64]) -> Option<DMat3> {
    // Eight parameter normalized DLT, h33=1. A degenerate fit supplies no proof.
    let mut ata = [0.; 64];
    let mut atb = [0.; 8];
    for (&(p, q), &w) in points.iter().zip(weights) {
        for (b, y) in [
            ([p.x, p.y, 1., 0., 0., 0., -p.x * q.x, -p.y * q.x], q.x),
            ([0., 0., 0., p.x, p.y, 1., -p.x * q.y, -p.y * q.y], q.y),
        ] {
            for i in 0..8 {
                atb[i] += b[i] * w * y;
                for j in 0..8 {
                    ata[i * 8 + j] += w * b[i] * b[j];
                }
            }
        }
    }
    let c = solve_linear(&ata, &atb, 8)?;
    Some(DMat3::from_cols_array(&[c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], 1.]).transpose())
}

fn fit_rotation(points: &[Match], weights: &[f64]) -> Option<DMat3> {
    let mut cross = DMat3::ZERO;
    for (&(p, q), &w) in points.iter().zip(weights) {
        let u = p.extend(1.).normalize();
        let v = q.extend(1.).normalize() * w;
        cross += DMat3::from_cols(v * u.x, v * u.y, v * u.z);
    }
    Some(project_so3(cross))
}

type Fit = fn(&[Match], &[f64]) -> Option<DMat3>;

// Fit all tracks including those the 3D solver may have dropped. Decreasing
// Cauchy scale tolerates occlusions and small regions of independent motion.
fn residual(points: &[Match], k: Intrinsics, solve: Fit) -> Option<f64> {
    let norm = points
        .iter()
        .map(|&(p, q)| (k.unproject(p), k.unproject(q)))
        .collect::<Vec<_>>();
    let mut work = vec![1.; points.len()];
    for radius in [12., 6., 3., 1.5, 0.] {
        let h = solve(&norm, &work)?;
        for (&(p, q), w) in norm.iter().zip(&mut work) {
            let y = h * p.extend(1.);
            if !y.is_finite() || y.z <= 1e-8 {
                return None;
            }
            let d = (y.truncate() / y.z - q) * DVec2::new(k.fx, k.fy);
            *w = if radius == 0. {
                d.length()
            } else {
                1. / (1. + d.length_squared() / (radius * radius))
            };
        }
    }
    Some(median(&mut work))
}

pub(super) fn assess(
    k: Intrinsics,
    keys: &[usize],
    tracks: &[FeatureTrack],
    anchor: (usize, usize),
) -> Option<MotionEvidence> {
    // Same pixel scale as the essential-matrix inlier tolerance at default size.
    let tol = 2.5 * (k.width.max(k.height) as f64 / 480.).clamp(0.75, 1.5);
    let pairs = sample_pairs(k, keys, tracks, anchor, tol);
    if pairs.is_empty() {
        return None;
    }
    let n = pairs.len();
    let mut homography: Vec<_> = pairs
        .iter()
        .map(|p| residual(p, k, fit_homography))
        .collect::<Option<_>>()?;
    // Vary the focal length for the rotation test only. Fit one shared angle
    // to the whole clip, never a new lens for each view or an SfM correction.
    let fovs = (32..=112).step_by(4).map(f64::from);
    let given = 2.0
        * (k.width.max(k.height) as f64 / (2. * k.fx))
            .atan()
            .to_degrees();
    let (fov, rot, r50) = std::iter::once(given)
        .chain(fovs)
        .filter_map(|fov| {
            let candidate = Intrinsics::from_fov_deg(k.width, k.height, fov);
            let errors: Vec<_> = pairs
                .iter()
                .map(|p| residual(p, candidate, fit_rotation))
                .collect::<Option<_>>()?;
            let score = median(&mut errors.clone());
            Some((fov, errors, score))
        })
        .min_by(|a, b| a.2.total_cmp(&b.2))?;
    let rotation_pairs = homography
        .iter()
        .zip(&rot)
        .filter(|&(&h, &r)| h <= tol && r <= tol)
        .count();
    let depth_pairs = homography
        .iter()
        .zip(&rot)
        .filter(|&(&h, &r)| h > tol && r > 1.5 * tol)
        .count();
    let h50 = median(&mut homography);
    // A translating wall at constant depth also fits a very narrow lens
    // rotation to sub-pixel accuracy. Prefer the simpler 2D shift when
    // rolling all the tracked points together explains their motion.
    let common_shift = pairs
        .iter()
        .zip(&rot)
        .filter(|&(pair, &r)| {
            let xy = pair.iter().map(|(p, q)| *q - *p).collect::<Vec<_>>();
            let shift = DVec2::new(
                median(&mut xy.iter().map(|v| v.x).collect::<Vec<_>>()),
                median(&mut xy.iter().map(|v| v.y).collect::<Vec<_>>()),
            );
            let error = median(&mut xy.iter().map(|v| (*v - shift).length()).collect::<Vec<_>>());
            error <= tol && error <= r + 0.2 * tol
        })
        .count();
    let class = if depth_pairs == 0
        && common_shift * 2 < n
        && rotation_pairs * 2 > n
        && h50 <= tol * 0.65
    {
        MotionClass::RotationConsistent
    } else if depth_pairs == 0 && h50 <= tol * 0.65 {
        MotionClass::PlanarOrDistant
    } else if depth_pairs >= 2 || depth_pairs == n {
        MotionClass::DepthVariation
    } else {
        MotionClass::Inconclusive
    };
    Some(MotionEvidence {
        class,
        tested_pairs: n,
        rotation_pairs,
        depth_pairs,
        homography_residual_px: h50,
        rotation_residual_px: r50,
        rotation_test_fov_deg: fov,
        tolerance_px: tol,
    })
}

#[cfg(test)]
mod tests {
    use super::super::linalg::so3_exp;
    use super::*;
    use glam::DVec3;

    // The supplied camera is deliberately calibrated differently to the lens.
    fn tracks(fov: f64, pan: f64, dolly: f64, flat: bool) -> Vec<FeatureTrack> {
        let k = Intrinsics::from_fov_deg(480, 360, fov);
        (0..180)
            .map(|id| {
                let p = DVec2::new(55. + 25. * (id % 15) as f64, 50. + 23. * (id / 15) as f64);
                let z = if flat {
                    3.
                } else {
                    1.5 + ((id * 61) % 91) as f64 / 20.
                };
                let point = k.unproject(p).extend(1.) * z;
                let obs = (0..7)
                    .filter_map(|i| {
                        let a = i as f64 / 6.;
                        let r = so3_exp(DVec3::new(0., -a * pan, 0.));
                        let mut q = k.project(r * (point - DVec3::new(a * dolly, 0., 0.)))?;
                        if q.x < 0. || q.x >= 480. || q.y < 0. || q.y >= 360. {
                            return None;
                        }
                        // Deterministic noise plus independently moving outliers.
                        q.y += ((id * 53 + 19 * i) % 11) as f64 * 0.06;
                        if id % 13 == 0 {
                            q.x += 24. * a;
                        }
                        Some((i, q))
                    })
                    .collect();
                FeatureTrack {
                    id,
                    obs,
                    color: [0; 3],
                }
            })
            .collect()
    }

    fn evidence(fov: f64, pan: f64, dolly: f64, flat: bool) -> Option<MotionEvidence> {
        assess(
            Intrinsics::from_fov_deg(480, 360, 64.),
            &[0, 1, 2, 3, 4, 5, 6],
            &tracks(fov, pan, dolly, flat),
            (1, 5),
        )
    }
    #[test]
    fn rejects_false_baseline_across_lenses_without_recalibrating_camera() {
        for lens in [48., 64., 97.] {
            let report = evidence(lens, 0.25, 0., false).unwrap();
            assert_eq!(report.class, MotionClass::RotationConsistent, "{report:?}");
            assert_eq!(report.depth_pairs, 0);
        }
    }
    #[test]
    fn accepts_depth_variation_during_a_pan_with_translation() {
        let report = evidence(74., 0.06, 0.65, false).unwrap();
        assert_eq!(report.class, MotionClass::DepthVariation, "{report:?}");
    }
    #[test]
    fn a_translated_flat_view_does_not_prove_depth() {
        let report = evidence(64., 0., 0.65, true).unwrap();
        assert_eq!(report.class, MotionClass::PlanarOrDistant, "{report:?}");
        assert!(evidence(64., 0., 0., false).is_none());
        assert!(assess(
            Intrinsics::from_fov_deg(480, 360, 64.),
            &[0, 1, 2],
            &[],
            (0, 1)
        )
        .is_none());
    }
}
