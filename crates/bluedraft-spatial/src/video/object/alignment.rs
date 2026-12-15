//! Use the pencil of camera-right vectors to recover the axis of an orbit.
//! A low camera tilt remains ambiguous on short arcs. Never infer metric units.
use super::*;
use crate::video::{dense::cv_to_yup, linalg::jacobi_eigen_sym};

pub(in crate::video) fn vertical(poses: &SfmResult, fallback: DVec3) -> DVec3 {
    let mut vv = DMat3::ZERO;
    let mut count = 0.;
    for (i, p) in poses.frame_poses.iter().enumerate() {
        let Some(p) = p.filter(|_| poses.frame_pose_source[i].measured()) else {
            continue;
        };
        let r = cv_to_yup(p.r.transpose() * DVec3::X);
        vv += DMat3::from_cols(r * r.x, r * r.y, r * r.z);
        count += 1.;
    }
    if count < 6. {
        return fallback;
    }
    let (l, w) = jacobi_eigen_sym(&(vv * (1. / count)).to_cols_array(), 3);
    if l[1] < 0.035 || l[0] > 0.009 || l[0] > 0.1 * l[1] {
        return fallback;
    }
    let axis = DVec3::new(w[0], w[3], w[6]);
    let d = axis.dot(fallback.normalize_or_zero());
    if d.abs() < 0.5 {
        return fallback;
    }
    axis * d.signum()
}

/// A view from the measured arc with support on both sides, slightly off
/// centre so form remains legible. A near-complete turn favours early views.
pub(super) fn preview(samples: &[&Sample], bounds: &Region) -> [f64; 3] {
    let dirs: Vec<_> = samples
        .iter()
        .map(|s| (s.eye - bounds.center).normalize_or_zero())
        .collect();
    let mean = dirs.iter().copied().sum::<DVec3>() / dirs.len() as f64;
    let horizontal = DVec3::new(mean.x, 0., mean.z);
    let center = if horizontal.length() > 0.42 {
        mean.normalize_or_zero()
    } else {
        dirs[0]
    };
    let score = |i: usize| {
        let angle = center.dot(dirs[i]).clamp(-1., 1.).acos();
        let q = samples[i].weight;
        q - 0.65 * (angle - 0.33).abs() - 0.25 * (dirs[i].y - 0.33).abs()
    };
    let i = (0..samples.len())
        .max_by(|&a, &b| score(a).total_cmp(&score(b)))
        .unwrap_or(0);
    dirs[i].to_array()
}
