//! An untapped clip may follow several independent foreground components.
//! Isolate a connected 3D landmark group that stays in the subject masks
//! across the arc. Distances are relative to the camera footprint.
use super::{foreground, Intrinsics, Region, Sample};
use crate::video::dense::ColoredPoint3;
use glam::DVec3;
use image::GrayImage;

fn project(s: &Sample, p: DVec3) -> Option<[f64; 2]> {
    let [x, y, z] = s
        .projection
        .map(|r| r[0] * p.x + r[1] * p.y + r[2] * p.z + r[3]);
    (z > 1e-6).then(|| [x / z, y / z])
}

fn group(samples: &[&Sample], k: &Intrinsics, points: &[ColoredPoint3]) -> Option<Vec<DVec3>> {
    let w = samples[0].mask.width() as usize;
    let h = samples[0].mask.height() as usize;
    let width = w.min(h) as f64;
    let mut valid = Vec::new();
    let mut persistent = Vec::new();
    // Cap pairwise work and sample evenly in original track order.
    for p in points
        .iter()
        .step_by(points.len().div_ceil(1024).max(1))
        .map(|q| q.pos)
    {
        let mut weight = 0.;
        let mut count = 0;
        let mut footprint = 0.;
        for s in samples {
            let Some([u, v]) = project(s, p) else {
                continue;
            };
            if !((0.0..w as f64).contains(&u) && (0.0..h as f64).contains(&v)) {
                continue;
            }
            if s.mask.as_raw()[v as usize * w + u as usize] < 128 {
                continue;
            }
            count += 1;
            footprint += (p - s.eye).length() * width / k.fx;
            let r2 = ((u - k.cx).powi(2) + (v - k.cy).powi(2)) / (width * 0.25).powi(2);
            weight += (1. - r2).max(0.);
        }
        if count * 3 >= samples.len() * 2 {
            persistent.push(count * 6 >= samples.len() * 5);
            valid.push((p, footprint / count as f64, weight / samples.len() as f64));
        }
    }
    if valid.len() < 30 {
        return None;
    }
    let mut seen = vec![false; valid.len()];
    let mut best = Vec::new();
    let mut high = 0.;
    let mut runner = 0.;
    for start in 0..valid.len() {
        if seen[start] {
            continue;
        }
        let mut ids = vec![start];
        seen[start] = true;
        let mut score = 0.;
        let mut index = 0;
        while index < ids.len() {
            let (p, scale, w) = valid[ids[index]];
            index += 1;
            score += w;
            for (j, &(q, other, _)) in valid.iter().enumerate() {
                if !seen[j] && p.distance_squared(q) < (0.08 * scale.min(other)).powi(2) {
                    ids.push(j);
                    seen[j] = true;
                }
            }
        }
        if ids.len() < 12 {
            continue;
        }
        if score > high {
            runner = high;
            high = score;
            best = ids;
        } else if score > runner {
            runner = score;
        }
    }
    if high < 6. || high < runner * 1.5 || best.len() * 3 > valid.len() * 2 {
        return None;
    }
    let mut members = best.iter().map(|&i| valid[i].0).collect::<Vec<_>>();
    // Textureless stretches can split one vertically supported cluster.
    // Only bridge to measured points already in the footprint, seen in at
    // least five of every six foregrounds. Never mirror or extrude a part.
    let center = members.iter().copied().sum::<DVec3>() / (members.len() as f64);
    let radius = |p: DVec3| (p - center).cross(DVec3::Y).length();
    let mut radii = members.iter().copied().map(radius).collect::<Vec<_>>();
    let r = super::quantile(&mut radii, 0.9);
    let ends = members
        .iter()
        .fold([center.y; 2], |[lo, hi], v| [lo.min(v.y), hi.max(v.y)]);
    let gap = (ends[1] - ends[0]) * 0.6;
    for (i, &(p, _, _)) in valid.iter().enumerate() {
        if persistent[i]
            && radius(p) < r
            && p.y >= ends[0] - gap
            && p.y <= ends[1] + gap
            && !best.contains(&i)
        {
            members.push(p);
        }
    }
    Some(members)
}

// Form a robust directional envelope, then fit to actual local colour edges.
// Leave some room for surfaces with few trackable features at grazing angles.
fn envelope(s: &Sample, group: &[DVec3]) -> Option<GrayImage> {
    let (w, h) = s.mask.dimensions();
    let margin = w.min(h) as f32 * 0.025;
    let points = group
        .iter()
        .filter_map(|&p| project(s, p))
        .map(|p| p.map(|x| x as f32))
        .collect::<Vec<_>>();
    if points.len() < 12 {
        return None;
    }
    let bounds: [(f32, f32, f32); 16] = std::array::from_fn(|i| {
        let (dy, dx) = (i as f32 * std::f32::consts::TAU / 16.).sin_cos();
        let mut d = points
            .iter()
            .map(|[x, y]| dx * x + dy * y)
            .collect::<Vec<_>>();
        let j = d.len() - 1 - d.len() / 40;
        (
            dx,
            dy,
            *d.select_nth_unstable_by(j, f32::total_cmp).1 + margin,
        )
    });
    let left = (-bounds[8].2).max(0.) as u32;
    let right = (bounds[0].2 as u32).min(w);
    let top = (-bounds[12].2).max(0.) as u32;
    let bottom = (bounds[4].2 as u32).min(h);
    let mut mask = GrayImage::new(w, h);
    let (mut cx, mut cy, mut n, mut overlap) = (0f64, 0f64, 0usize, 0usize);
    for y in top..bottom {
        for x in left..right {
            if bounds
                .iter()
                .all(|(dx, dy, d)| dx * x as f32 + dy * y as f32 <= *d)
            {
                mask[(x, y)][0] = 255;
                cx += x as f64;
                cy += y as f64;
                n += 1;
                overlap += usize::from(s.mask[(x, y)][0] != 0);
            }
        }
    }
    if n * 60 < mask.as_raw().len() || overlap * 2 < n {
        return None;
    }
    foreground::refit(
        &s.fr.rgb,
        &mask,
        [(cx / n as f64) as f32, (cy / n as f64) as f32],
        (n as f32 / std::f32::consts::PI).sqrt(),
    )
}

pub(super) fn propose(
    samples: &[&Sample],
    k: &Intrinsics,
    points: &[ColoredPoint3],
) -> Option<(Vec<GrayImage>, Region)> {
    if samples.len() < 6 {
        return None;
    }
    let group = group(samples, k, points)?;
    let mut masks = vec![None; samples.len()];
    let chunk = samples.len().div_ceil(super::super::workers(6));
    std::thread::scope(|scope| {
        for (input, output) in samples.chunks(chunk).zip(masks.chunks_mut(chunk)) {
            let group = &group;
            scope.spawn(move || {
                for (s, m) in input.iter().zip(output) {
                    *m = envelope(s, group);
                }
            });
        }
    });
    let masks = masks.into_iter().collect::<Option<Vec<_>>>()?;
    let mut views = samples
        .iter()
        .zip(&masks)
        .map(|(s, m)| Sample::new(s.fr, m, s.pose, k))
        .collect::<Option<Vec<_>>>()?;
    let region = Region::estimate(&mut views, k.fx)?;
    if views.len() != samples.len() {
        return None;
    }
    Some((masks, region))
}
