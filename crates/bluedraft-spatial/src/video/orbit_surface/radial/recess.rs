//! Test an open end with triangulated features seen through its aperture.
//! A flat print of a recess has no such parallax. Camera tracks can constrain
//! the floor of a recess. The connecting wall and its thickness remain inferred.
use super::{frame, quantile, Axis, DVec3};
use serde::Serialize;

pub(in crate::video) struct Track {
    pub point: DVec3,
    pub observations: Vec<(usize, DVec3)>,
}
#[derive(Debug, Serialize)]
pub(in crate::video) struct Recess {
    pub floor: f64,
    pub plane: f64,
    pub point_count: usize,
    pub frame_ids: Vec<usize>,
    pub inner_radius_by_height: Vec<[f64; 2]>,
    pub wall: &'static str,
}

fn support_plane(axis: &Axis, tracks: &[Track], bottom: f64, radius: f64) -> Option<f64> {
    let (u, w) = frame(axis.up);
    let mut local = vec![];
    for t in tracks {
        let p = t.point - axis.c;
        let y = axis.up.dot(p);
        let d = p.cross(axis.up).length();
        if (y - bottom).abs() < axis.h * 0.17 && d > radius * 1.35 && d < axis.h {
            local.push((DVec3::new(p.dot(u), p.dot(w), 1.), y));
        }
    }
    if local.len() < 16 {
        return None;
    }
    let mut ys = local.iter().map(|q| q.1).collect::<Vec<_>>();
    let mut f = DVec3::Z * quantile(&mut ys, 0.5);
    for band in [0.12, 0.065, 0.04, 0.025] {
        let mut a = glam::DMat3::ZERO;
        let mut b = DVec3::ZERO;
        let mut n = 0;
        let mut sectors = 0u32;
        for &(x, y) in &local {
            if (x.dot(f) - y).abs() > band * axis.h {
                continue;
            }
            a += glam::DMat3::from_cols(x * x.x, x * x.y, x);
            b += x * y;
            n += 1;
            sectors |= 1
                << ((x.y.atan2(x.x).rem_euclid(std::f64::consts::TAU) * 8. / std::f64::consts::TAU)
                    as usize);
        }
        if n < 12 || n * 2 < local.len() || sectors.count_ones() < 4 || a.determinant() <= 1e-12 {
            return None;
        }
        f = a.inverse() * b;
    }
    if !f.is_finite() || f.x.hypot(f.y) > 0.20 || (bottom - f.z).abs() > axis.h * 0.095 {
        return None;
    }
    Some(f.z)
}

fn through(track: &Track, axis: &Axis, wall: &[[f64; 2]]) -> Option<Vec<usize>> {
    let p = track.point - axis.c;
    let y = p.dot(axis.up);
    let top = wall.first()?[0];
    let mut seen = vec![];
    let mut rays: Vec<DVec3> = vec![];
    let mut span = 0f64;
    for &(id, eye) in &track.observations {
        let ray = eye - track.point;
        let rise = ray.dot(axis.up);
        if rise <= top - y {
            continue;
        }
        // Every station bounds the ray. A line through the top ring alone
        // may still be occluded by a neck or a flared lip.
        if wall.iter().any(|&[h, r]| {
            h >= y && {
                let at = p + ray * ((h - y) / rise);
                at.cross(axis.up).length() > r
            }
        }) {
            continue;
        }
        let dir = ray.normalize_or_zero();
        for q in &rays {
            span = span.max(dir.distance(*q))
        }
        rays.push(dir);
        seen.push(id);
    }
    (seen.len() >= 3 && span > 0.10).then_some(seen)
}

pub(super) fn estimate(
    axis: &Axis,
    tracks: &[Track],
    rows: &mut [[f64; 2]],
    cell: f64,
) -> Option<Recess> {
    let [base, r0] = rows[0];
    let [top, rt] = *rows.last()?;
    let support = support_plane(axis, tracks, base, r0)?;
    let width = (2. * cell).min(0.14 * rt);
    let mut wall = vec![[top, rt - width * 0.55], [top - 0.35 * width, rt - width]];
    for &[y, r] in rows.iter().rev().skip(3) {
        if y >= top - width {
            continue;
        }
        let r = (r - width).min(wall.last()?[1] + (wall.last()?[0] - y) * 0.45);
        if r <= width {
            return None;
        }
        wall.push([y, r]);
    }
    let mut evidence = vec![];
    let mut blocked = 0;
    for t in tracks {
        let q = t.point - axis.c;
        let y = q.dot(axis.up);
        if q.cross(axis.up).length() > 0.64 * rt || y > top + 0.06 * axis.h || y < support - cell {
            continue;
        }
        if y > top - 0.08 * axis.h {
            blocked += 1;
            continue;
        }
        if let Some(ids) = through(t, axis, &wall) {
            evidence.push((q, y, ids));
        }
    }
    if evidence.len() < 4 || blocked >= 3 {
        return None;
    }
    let mut ys = evidence.iter().map(|q| q.1).collect::<Vec<_>>();
    let start = quantile(&mut ys, 0.5);
    evidence.retain(|t| (t.1 - start).abs() <= 0.038 * axis.h);
    let mut frames = evidence
        .iter()
        .flat_map(|t| t.2.iter().copied())
        .collect::<Vec<_>>();
    frames.sort_unstable();
    frames.dedup();
    if frames.len() < 4 || evidence.len() < 4 || evidence.len() * 3 < ys.len() * 2 {
        return None;
    }
    let spread = evidence.iter().any(|p| {
        evidence
            .iter()
            .any(|q| (p.0 - q.0).cross(axis.up).length() > 0.28 * rt)
    });
    if !spread {
        return None;
    }
    let floor = evidence.iter().map(|t| t.1).sum::<f64>() / (evidence.len() as f64);
    if floor < support + cell || top - floor < 5. * cell || floor < base - 0.10 * axis.h {
        return None;
    }
    let foot = base.min(support);
    // The proxy thickness remains inferred. Its contour must leave
    // enough clearance for at least four of the tracked floor features.
    let mut inner = wall;
    inner.retain(|row| row[0] > floor + width);
    let radius = inner.last()?[1].min(r0 - width);
    if radius <= width {
        return None;
    }
    inner.push([floor + width * 0.45, radius]);
    inner.push([floor, radius - width * 0.45]);
    if evidence
        .iter()
        .filter(|p| p.0.cross(axis.up).length() <= inner.last().unwrap()[1])
        .count()
        < 4
    {
        return None;
    }
    for row in &mut rows[..3] {
        row[0] += foot - base;
    }
    Some(Recess {
        floor,
        plane: support,
        point_count: evidence.len(),
        frame_ids: frames,
        inner_radius_by_height: inner,
        wall: "inferred",
    })
}
