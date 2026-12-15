//! Clutter retries for an unmarked subject persistently touching a frame edge.
//! Detection is per image, acceptance requires consistent rays across the arc.
use super::{foreground, Intrinsics, Region, Sample};
use image::GrayImage;

pub(super) fn border(samples: &[&Sample]) -> Option<(usize, bool)> {
    if samples.len() < 3 {
        return None;
    }
    let mut counts = [0usize; 4];
    let mut centered = 0;
    for s in samples {
        let (w, h) = s.mask.dimensions();
        let [x, y, r, b] = s.rect;
        for (i, c) in [x, w - r, y, h - b].into_iter().enumerate() {
            if c * 32 < w.max(h) {
                counts[i] += 1
            }
        }
        centered += usize::from(s.mask[(w / 2, h / 2)][0] != 0);
    }
    if centered != 0 && centered * 4 < samples.len() * 3 {
        return None;
    }
    let side = counts.iter().position(|&x| x * 4 >= samples.len() * 3)?;
    Some((side, centered == 0))
}

pub(super) fn attempt(
    samples: &[&Sample],
    k: &Intrinsics,
    side: usize,
    lost: bool,
) -> Option<(Vec<GrayImage>, Region)> {
    if samples.len() < 3 || side > 3 {
        return None;
    }
    let mut masks = vec![None; samples.len()];
    let chunk = samples.len().div_ceil(super::super::workers(6));
    std::thread::scope(|scope| {
        for (input, output) in samples.chunks(chunk).zip(masks.chunks_mut(chunk)) {
            scope.spawn(move || {
                for (s, m) in input.iter().zip(output) {
                    *m = if lost { basin(s) } else { seam(s, side) };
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

// A homogeneous connected interior may be overlooked when texture on the
// background dominates the border-distance segmentation.
fn basin(s: &Sample) -> Option<GrayImage> {
    let (grid, w, h, step) = foreground::grid(&s.fr.rgb, 240);
    let n = w * h;
    let mut queue = Vec::new();
    let mut seen = vec![0u8; n];
    let mut best = Vec::new();
    let mut high = 0.;
    for t in [3u8, 5, 7, 9, 12, 18, 27, 40] {
        for y in h / 3..h * 2 / 3 {
            for x in w / 3..w * 2 / 3 {
                let start = y * w + x;
                if seen[start] == t {
                    continue;
                }
                seen[start] = t;
                queue.clear();
                queue.push(start);
                let mut i = 0;
                let mut border = false;
                let (mut sx, mut sy, mut overlap) = (0, 0, 0usize);
                while i < queue.len() {
                    let a = queue[i];
                    i += 1;
                    let (x, y) = (a % w, a / w);
                    if x == 0 || x + 1 == w || y == 0 || y + 1 == h {
                        border = true;
                        continue;
                    }
                    sx += x;
                    sy += y;
                    overlap += usize::from(s.mask[((x * step) as u32, (y * step) as u32)][0] != 0);
                    for b in [a - 1, a + 1, a - w, a + w] {
                        if seen[b] != t && foreground::color_edge(grid[a], grid[b]) <= t {
                            seen[b] = t;
                            queue.push(b)
                        }
                    }
                }
                if border || i * 40 < n || i * 3 > n || overlap * 4 > i {
                    continue;
                }
                let x = sx as f32 / (i * w) as f32 - 0.5;
                let y = sy as f32 / (i * h) as f32 - 0.5;
                let score = i as f32 / (1. + 36. * (x * x + y * y));
                if score > high {
                    high = score;
                    std::mem::swap(&mut best, &mut queue);
                }
            }
        }
    }
    if best.is_empty() {
        return None;
    }
    let mut marks = vec![0u8; n];
    let mut cx = 0.;
    let mut cy = 0.;
    for &a in &best {
        marks[a] = 255;
        cx += (a % w) as f32;
        cy += (a / w) as f32;
    }
    let center = [cx, cy].map(|x| (x / best.len() as f32 + 0.5) * step as f32);
    // A smooth core stops at even faint interior shading. Walk outward only
    // to a nearby supported edge, then regularize the contour on the source.
    let radius = (best.len() as f32 / std::f32::consts::PI).sqrt();
    let limit = (radius * 0.34).ceil() as usize;
    let mut frontier = best;
    let mut begin = 0;
    for _ in 0..limit {
        let end = frontier.len();
        for i in begin..end {
            let a = frontier[i];
            if a % w == 0 || a % w + 1 == w || a < w || a + w >= n {
                continue;
            }
            for b in [a - 1, a + 1, a - w, a + w] {
                if marks[b] == 0 && foreground::color_edge(grid[a], grid[b]) <= 12 {
                    marks[b] = 255;
                    frontier.push(b);
                }
            }
        }
        begin = end;
    }
    let out = GrayImage::from_fn(s.mask.width(), s.mask.height(), |x, y| {
        image::Luma([marks[y as usize / step * w + x as usize / step]])
    });
    foreground::refit(
        &s.fr.rgb,
        &out,
        center,
        (frontier.len() as f32 / std::f32::consts::PI).sqrt() * step as f32,
    )
}

// Search for a straight separating contour between the image centre and
// the clipped edge. Insist on support along the length, not the peak alone.
fn seam(s: &Sample, side: usize) -> Option<GrayImage> {
    let (w, h) = (s.mask.width() as usize, s.mask.height() as usize);
    if w.min(h) < 24 {
        return None;
    }
    let [l, t, r, b] = s.rect.map(|k| k as usize);
    if r <= l || b <= t {
        return None;
    }
    let (length, lo, hi) = if side < 2 { (w, t, b) } else { (h, l, r) };
    let index = |u: usize, v: usize| match side {
        0 => v * w + u,
        1 => v * w + w - 1 - u,
        2 => u * w + v,
        _ => (h - 1 - u) * w + v,
    };
    let m = s.mask.as_raw();
    let rgb = s.fr.rgb.as_raw().as_chunks::<3>().0;
    let mut edge = vec![0u8; w * h];
    let gap = (length / 160).clamp(2, 5);
    for v in lo..hi {
        for u in gap..length / 2 + length / 6 {
            let a = index(u - gap, v);
            let b = index(u + gap, v);
            if m[a] != 0 && m[b] != 0 {
                edge[index(u, v)] = foreground::color_edge(rgb[a], rgb[b]);
            }
        }
    }
    let slope = |c: usize, dx: i32, v: usize| {
        c as i32 + dx * (2 * v as i32 - (hi + lo) as i32) / (2 * (hi - lo) as i32)
    };
    let mut best = (0usize, 0, 0i32);
    for dx in (-(hi as i32 - lo as i32) / 4..=(hi as i32 - lo as i32) / 4).step_by(gap) {
        for c in (length / 12..length / 2).step_by(gap) {
            let mut score = 0;
            let mut hits = 0;
            let mut total = 0;
            for v in (lo..hi).step_by(gap) {
                total += 1;
                let u = slope(c, dx, v);
                if u < (gap * 2) as i32 || u >= (length - gap * 2) as i32 {
                    continue;
                }
                let q = u as usize;
                let e = edge[index(q, v)]
                    .max(edge[index(q - 1, v)])
                    .max(edge[index(q + 1, v)]);
                hits += usize::from(e > 28);
                score += e.min(64) as usize;
            }
            if hits * 5 >= total * 3 && score > best.0 {
                best = (score, c, dx)
            }
        }
    }
    let (score, c, dx) = best;
    if score == 0 {
        return None;
    }
    let mut out = s.mask.clone();
    for v in lo..hi {
        for u in 0..slope(c, dx, v).clamp(0, length as i32) as usize {
            out.as_mut()[index(u, v)] = 0;
        }
    }
    if out[(w as u32 / 2, h as u32 / 2)][0] == 0 {
        return None;
    }
    Some(out)
}

// Re-localization does not select the views again. A greedy start in the
// middle of a short arc can miss a valid triple of separated cameras.
pub(super) fn baseline(views: &[Sample], region: &Region) -> Option<f64> {
    let dirs = views
        .iter()
        .map(|s| (s.eye - region.center).normalize_or_zero())
        .collect::<Vec<_>>();
    let arc = |a: usize, b: usize| dirs[a].dot(dirs[b]).clamp(-1., 1.).acos();
    let mut span = 0f64;
    for i in 0..dirs.len() {
        for j in 0..i {
            let d = arc(i, j);
            if d > span
                && (0..dirs.len()).any(|k| k != i && k != j && arc(i, k) > 0.1 && arc(j, k) > 0.1)
            {
                span = d;
            }
        }
    }
    (span.to_degrees() >= 22.).then_some(span.to_degrees())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::{decode::frames_from_rgb, VideoFramePose};
    use image::{Luma, Rgb, RgbImage};

    #[test]
    fn separation_requires_a_continuous_edge_and_measured_parallax() {
        let frames = frames_from_rgb(vec![
            (
                0,
                RgbImage::from_fn(128, 96, |x, _| Rgb([if x < 34 { 180 } else { 30 }; 3])),
            ),
            (1, RgbImage::from_pixel(128, 96, Rgb([90; 3]))),
        ]);
        let k = Intrinsics::from_fov_deg(128, 96, 56.);
        let pose = VideoFramePose {
            frame_index: 0,
            time_ms: 0,
            eye: [0., 0., 3.],
            target: [0.; 3],
            up: [0., 1., 0.],
            is_keyframe: true,
            pose_source: "measured".into(),
            inliers: 24,
            reproj_err_px: 0.,
            rgb_file: None,
            depth_file: None,
        };
        let mask = GrayImage::from_fn(128, 96, |x, y| {
            Luma([if x < 110 && (12..84).contains(&y) {
                255
            } else {
                0
            }])
        });
        let s = Sample::new(&frames[0], &mask, &pose, &k).unwrap();
        let plain = Sample::new(&frames[1], &mask, &pose, &k).unwrap();
        assert!(seam(&plain, 0).is_none());
        let cut = seam(&s, 0).unwrap();
        assert_eq!(cut[(18, 56)][0], 0);
        assert_eq!(cut[(64, 56)][0], 255);
        let region = Region {
            center: glam::DVec3::ZERO,
            radius: 1.,
        };
        let mut arc = vec![s.clone(), s.clone(), s.clone()];
        assert_eq!(border(&[&s, &s, &s]), Some((0, false)));
        assert!(baseline(&arc, &region).is_none());
        arc[0].eye.x = -0.9;
        arc[2].eye.x = 0.9;
        assert!(baseline(&arc, &region).is_some());
    }
}
