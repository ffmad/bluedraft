//! Project a small provisional visual hull into each measured keyframe.
//! A view never votes for its own corrections. A weak projection alone
//! cannot delete a thin part, a strong one cannot establish measured depth.
mod regions;
use super::{Refinement, Region, Sample};
use image::GrayImage;

const GRID: usize = 42;
const SIDE: usize = 88;
const PIXELS: usize = SIDE * SIDE;

type Color = [u8; 3];
type Histogram = [[u32; 2]; 4096];

// Colour alone may connect an adjacent object or a shadow. Only consider
// extending a silhouette after multiple views show evidence of artificial cuts.
pub(super) fn repeated_cuts(quality: &[super::foreground::quality::MaskQuality]) -> bool {
    let suspect = quality
        .iter()
        .filter(|q| q.grouped_cut >= 0.20 && q.flat_cut >= 0.05)
        .count();
    quality.len() >= 5 && suspect * 2 >= quality.len()
}

pub(super) fn pass(
    frames: &[&Sample],
    region: &Region,
    seed: Option<[f32; 2]>,
    stats: &mut Refinement,
    quality: &[super::foreground::quality::MaskQuality],
) -> Vec<Option<GrayImage>> {
    let mut out = vec![None; frames.len()];
    if !(4..=16).contains(&frames.len()) || !region.radius.is_finite() || region.radius <= 0. {
        return out;
    }
    // Strong existing contours — especially isolated thin components — should
    // not be reclassified solely by palette. Require evidence over the arc.
    let failed = quality.iter().filter(|q| q.flat_cut > 0.05).count();
    let weak = failed * 2 >= frames.len();
    if !weak && quality.iter().filter(|q| q.risk() >= 1.).count() * 4 < frames.len() {
        return out;
    }
    let fields = preview(frames, region);
    stats.projected_views = frames.len();
    let n = super::super::workers(6);
    let chunk = frames.len().div_ceil(n);
    std::thread::scope(|scope| {
        for ((inputs, maps), output) in frames
            .chunks(chunk)
            .zip(fields.chunks(chunk))
            .zip(out.chunks_mut(chunk))
        {
            scope.spawn(move || {
                for ((s, field), target) in inputs.iter().zip(maps).zip(output) {
                    *target = refine(s, field, seed, weak);
                }
            });
        }
    });
    // Freeze the first pass before comparing local disagreements. A
    // recovered extension must never vote for another extension.
    if !repeated_cuts(quality) {
        return out;
    }
    let calibrated: Vec<_> = frames
        .iter()
        .zip(&out)
        .map(|(&s, edited)| Sample {
            mask: edited.as_ref().unwrap_or(s.mask),
            ..s.clone()
        })
        .collect();
    let refs: Vec<_> = calibrated.iter().collect();
    let mut updates = vec![None; refs.len()];
    std::thread::scope(|scope| {
        for (inputs, output) in refs.chunks(chunk).zip(updates.chunks_mut(chunk)) {
            let views = &refs;
            scope.spawn(move || {
                for (s, target) in inputs.iter().zip(output) {
                    *target = regions::repair(s, s.mask, views, region);
                }
            });
        }
    });
    for (target, next) in out.iter_mut().zip(updates) {
        if next.is_some() {
            *target = next;
        }
    }
    out
}

// For every voxel, count the observations that see it inside and the ones
// that could see it at all. Keep the strongest possible other-view support
// along each ray. Invalid projections never become background evidence.
fn preview(samples: &[&Sample], region: &Region) -> Vec<Vec<u8>> {
    let mut maps = vec![vec![0u8; PIXELS]; samples.len()];
    let cameras: Vec<_> = samples
        .iter()
        .map(|s| {
            let p = s.projection.map(|r| {
                [
                    (r[0] * region.radius * 2. / GRID as f64) as f32,
                    (r[1] * region.radius * 2. / GRID as f64) as f32,
                    (r[2] * region.radius * 2. / GRID as f64) as f32,
                    (r[0] * region.center.x
                        + r[1] * region.center.y
                        + r[2] * region.center.z
                        + r[3]) as f32,
                ]
            });
            (
                p,
                s.mask.width() as usize,
                s.mask.height() as usize,
                s.mask.as_raw(),
            )
        })
        .collect();
    let mut xy = [(0usize, 0usize); 16];
    let off = (GRID as f32 - 1.) * 0.5;
    for z in 0..GRID {
        for y in 0..GRID {
            for x in 0..GRID {
                let mut count = 0;
                let mut total = 0;
                for (j, (p, w, h, mask)) in cameras.iter().enumerate() {
                    let [u, v, d] = p.map(|r| {
                        r[0] * (x as f32 - off)
                            + r[1] * (y as f32 - off)
                            + r[2] * (z as f32 - off)
                            + r[3]
                    });
                    let (a, b) = (u / d, v / d);
                    if !(d > 0. && a >= 0. && a < *w as f32 && b >= 0. && b < *h as f32) {
                        xy[j] = (PIXELS, 0);
                        continue;
                    }
                    let (a, b) = (a as usize, b as usize);
                    let vote = usize::from(mask[b * w + a] >= 128);
                    xy[j] = ((b * SIDE / h) * SIDE + a * SIDE / w, vote);
                    count += vote;
                    total += 1;
                }
                if total < 4 || count == 0 || total * 2 < samples.len() {
                    continue;
                }
                for (map, &(cell, own)) in maps.iter_mut().zip(&xy) {
                    if cell == PIXELS || count - own < 2 {
                        continue;
                    }
                    let votes = (((count - own) * 255) / (total - 1)) as u8;
                    map[cell] = map[cell].max(votes);
                }
            }
        }
    }
    for a in &mut maps {
        let src = a.clone();
        for (i, o) in a.iter_mut().enumerate() {
            let mut sum = 0;
            for k in (i / SIDE).saturating_sub(1)..=(i / SIDE + 1).min(SIDE - 1) {
                let l = k * SIDE + (i % SIDE).saturating_sub(1);
                let r = k * SIDE + (i % SIDE + 1).min(SIDE - 1);
                sum += src[l..=r].iter().copied().max().unwrap() as usize;
            }
            *o = (sum / 3) as u8;
        }
        // Close the gaps between adjacent projected voxel centres.
        for i in SIDE..PIXELS - SIDE {
            a[i] = a[i].max(src[i - SIDE]).max(src[i + SIDE]);
        }
    }
    maps
}

fn bin([r, g, b]: Color) -> usize {
    (r as usize >> 4) * 256 + (g as usize >> 4) * 16 + (b as usize >> 4)
}
fn contrast(p: Color, q: Color) -> u16 {
    let d = p[0]
        .abs_diff(q[0])
        .max(p[1].abs_diff(q[1]))
        .max(p[2].abs_diff(q[2])) as u16;
    1 + (d.saturating_sub(5).min(96).pow(2) / 10).min(240)
}
fn relax(i: usize, j: usize, pixels: &[Color], cost: &mut [[u16; 2]]) {
    let d = contrast(pixels[i], pixels[j]);
    for k in 0..2 {
        cost[i][k] = cost[i][k].min(cost[j][k].saturating_add(d));
    }
}
fn refine(s: &Sample, field: &[u8], seed: Option<[f32; 2]>, weak: bool) -> Option<GrayImage> {
    let (w, h) = (s.mask.width() as usize, s.mask.height() as usize);
    let m = s.mask.as_raw();
    let pixels = s.fr.rgb.as_raw().as_chunks::<3>().0;
    let project = |i: usize| field[(i / w * SIDE / h) * SIDE + (i % w) * SIDE / w];
    let mut count = [0u32; 2];
    let mut hist: Histogram = [[0; 2]; 4096];
    let mut common = 0;
    let mut area = 0;
    for i in (0..m.len()).step_by(3) {
        let q = project(i);
        let fg = m[i] >= 128;
        area += usize::from(fg);
        common += usize::from(fg && q >= 160);
        if (fg && q >= 205) || (!fg && q <= 72) {
            let k = usize::from(fg);
            hist[bin(pixels[i])][k] += 1;
            count[k] += 1;
        }
    }
    if common * 2 < area || count.iter().any(|&k| k < 100) {
        return None;
    }

    if weak {
        if let Some(separated) = separable(s, field, seed) {
            return Some(separated);
        }
    }
    let mut look = [0i32; 4096];
    for (score, [bg, fg]) in look.iter_mut().zip(hist) {
        let a = fg as f32 * 1e4 / count[1] as f32;
        let b = bg as f32 * 1e4 / count[0] as f32;
        *score = (120. * (a - b) / (a + b + 5.)) as i32;
    }
    let step = (s.span / 230.).clamp(0.65, 3.5) as f32;
    let mut cost = vec![[0u16; 2]; m.len()];
    for (i, c) in cost.iter_mut().enumerate() {
        let color = look[bin(pixels[i])];
        let q = project(i) as i32;
        let score = color + (q - 128) * 2 / 5 + if m[i] >= 128 { 55 } else { -55 };
        // Seed only confident combinations. Costs propagate along measured
        // colour continuity and rise rapidly at an actual local edge.
        let penalty = |v: i32| ((145 - v).max(0) as f32 * step * 1.45) as u16;
        *c = [penalty(-score), penalty(score)];
    }
    for y in 1..h {
        for i in y * w + 1..(y + 1) * w {
            relax(i, i - w, pixels, &mut cost);
            relax(i, i - 1, pixels, &mut cost);
        }
    }
    for y in (0..h - 1).rev() {
        for i in (y * w..(y + 1) * w - 1).rev() {
            relax(i, i + w, pixels, &mut cost);
            relax(i, i + 1, pixels, &mut cost);
        }
    }
    let mut out = s.mask.clone();

    for (i, v) in out.as_mut().iter_mut().enumerate() {
        let [b, f] = cost[i];
        let color = look[bin(pixels[i])];
        let q = project(i);
        if *v >= 128 && b + 14 < f && (color < -50 || q < 130) {
            *v = 0;
        } else if *v < 128 && f + 14 < b && (color > 65 || q > 190) {
            *v = 255;
        }
    }

    let out = regularize(s, out, Some(field));
    let delta = m.iter().zip(out.as_raw()).filter(|(a, b)| a != b).count();
    // area is sampled at one pixel in three. Reject an edit over a third of the full mask.
    if delta < area / 100 || delta > area {
        return None;
    }
    if !valid(s, &out, seed) {
        return None;
    }
    Some(out)
}

fn valid(s: &Sample, mask: &GrayImage, seed: Option<[f32; 2]>) -> bool {
    let (w, h) = mask.dimensions();
    s.i != 0
        || seed.is_none_or(|[x, y]| {
            mask[(
                (x * (w - 1) as f32).round() as u32,
                (y * (h - 1) as f32).round() as u32,
            )][0]
                >= 128
        })
}

// Compare actual edges for each connected edit in isolation. Penalize a
// jagged new border and reject unsupported islands, even if the apparent
// foreground colour repeats in the background.
pub(super) fn temporal_edits(
    s: &Sample,
    proposed: GrayImage,
    seed: Option<[f32; 2]>,
) -> Option<GrayImage> {
    if proposed == *s.mask {
        return None;
    }
    let edited = regularize(s, proposed, None);
    (edited != *s.mask && valid(s, &edited, seed)).then_some(edited)
}

fn regularize(s: &Sample, mut proposed: GrayImage, field: Option<&[u8]>) -> GrayImage {
    let m = s.mask.as_raw();
    let pixels = s.fr.rgb.as_raw().as_chunks::<3>().0;
    let (w, h) = (s.mask.width() as usize, s.mask.height() as usize);
    let raw = proposed.as_mut();
    let mut group = Vec::new();
    for i in 0..m.len() {
        if m[i] == raw[i] || raw[i] == 127 {
            continue;
        }
        let before = m[i];
        let after = raw[i];
        let mut old = 0.;
        let mut old_len = 0usize;
        let mut new_len = 0usize;
        let mut new = 0.;
        let mut support = 0usize;
        group.clear();
        group.push(i);
        raw[i] = 127;
        let mut step = 0;
        while step < group.len() {
            let a = group[step];
            step += 1;
            let x = a % w;
            let y = a / w;
            if let Some(map) = field {
                support += map[(y * SIDE / h) * SIDE + x * SIDE / w] as usize;
            }
            for b in [
                a.wrapping_sub(w),
                a + w,
                if x == 0 { a } else { a - 1 },
                if x + 1 == w { a } else { a + 1 },
            ] {
                if b >= m.len() || raw[b] == 127 {
                    continue;
                }
                if m[b] == before && raw[b] == after {
                    raw[b] = 127;
                    group.push(b);
                } else {
                    // A coarse temporal warp may place the edge one pixel
                    // either side of the observed transition. Look across it.
                    let mut edge = contrast(pixels[a], pixels[b]);
                    if field.is_none() && x > 1 && y > 1 && x + 2 < w && y + 2 < h {
                        edge = edge.max(contrast(pixels[2 * a - b], pixels[2 * b - a]));
                    }
                    let c = 1. / (1. + edge as f32 * 0.16);
                    if m[b] != before {
                        old += c;
                        old_len += 1;
                    } else {
                        new += c;
                        new_len += 1;
                    }
                }
            }
        }
        // Leave clipping along the sensor boundary alone when a proposed
        // region has no new boundary in the image.
        // Restoring a thin projection can make the perimeter far longer.
        // For track-supported additions allow a much clearer mean edge
        // provided the old boundary was weak and well sampled.
        let extension = field.is_none()
            && after != 0
            && old_len >= 8
            && old > 0.4 * old_len as f32
            && new * (old_len as f32) < old * new_len as f32 * 0.4;
        let ok = group.len() >= 4
            && (old > new * 1.15 || extension)
            && new > 0.
            && (field.is_none() || after == 0 || support > group.len() * 120);
        if !ok {
            for &a in &group {
                raw[a] = before;
            }
        }
    }
    for (a, &b) in raw.iter_mut().zip(m) {
        if *a == 127 {
            *a = 255 - b;
        }
    }
    proposed
}

fn separable(s: &Sample, field: &[u8], seed: Option<[f32; 2]>) -> Option<GrayImage> {
    let raw = s.mask.as_raw();
    let l = s.fr.gray.as_raw();
    let (w, h) = (s.mask.width() as usize, s.mask.height() as usize);
    let mut hist = [[0usize; 256]; 2];
    let mut area = 0;
    for i in (0..l.len()).step_by(4) {
        let k = usize::from(raw[i] != 0);
        area += k;
        hist[k][l[i] as usize] += 1;
    }
    let median = |p: &[usize; 256]| {
        let target = p.iter().sum::<usize>() / 2;
        let mut sum = 0;
        p.iter()
            .position(|&v| {
                sum += v;
                sum > target
            })
            .unwrap_or(0) as i32
    };
    let bg = median(&hist[0]);
    let fg = median(&hist[1]);
    let gap = (fg - bg).unsigned_abs() as usize;
    if gap < 55 {
        return None;
    }
    let is_object = |p: u8| (2 * p as i32 - bg - fg) * (fg - bg) > 0;
    let mut seen = vec![0u8; raw.len()];
    let mut group = Vec::new();
    let mut best = Vec::new();
    let mut highest = 0;
    for i in 0..raw.len() {
        if raw[i] == 0 || seen[i] != 0 || !is_object(l[i]) {
            continue;
        }
        let mut score = 0;
        group.clear();
        group.push(i);
        seen[i] = 1;
        let mut step = 0;
        while step < group.len() {
            let a = group[step];
            step += 1;
            let x = a % w;
            let y = a / w;
            if raw[a] != 0 {
                score += field[(y * SIDE / h) * SIDE + x * SIDE / w] as usize;
            }
            for b in [
                a.wrapping_sub(w),
                a + w,
                if x == 0 { a } else { a - 1 },
                if x + 1 == w { a } else { a + 1 },
            ] {
                if b < raw.len() && seen[b] == 0 && is_object(l[b]) {
                    seen[b] = 1;
                    group.push(b);
                }
            }
        }
        if score > highest {
            highest = score;
            std::mem::swap(&mut group, &mut best);
        }
    }
    if highest < area * 4 * 135 || best.len() < area * 2 || best.len() > area * 6 {
        return None;
    }
    let mut sum = 0.;
    let mut sq = 0.;
    let mut inter = 0;
    for &i in &best {
        let v = l[i] as f64;
        sum += v;
        sq += v * v;
        inter += usize::from(raw[i] != 0);
    }
    let n = best.len() as f64;
    let sd = (sq / n - (sum / n).powi(2)).sqrt();
    if inter * 10 < best.len() * 7 || inter * 10 < area * 4 * 7 || sd * 4. > gap as f64 {
        return None;
    }
    let mut mask = GrayImage::new(w as u32, h as u32);
    for &i in &best {
        mask.as_mut()[i] = 255;
    }
    if !valid(s, &mask, seed) {
        return None;
    }
    Some(mask)
}

/// Use coarse disagreement to predict a tighter border, then snap to
/// the actual image. A voxel projection is too coarse to use as a mask.
pub(super) fn trim(samples: &[&Sample], region: &Region, output: &mut [GrayImage]) {
    let fields = preview(samples, region);
    for (index, (m, field)) in output.iter_mut().zip(fields).enumerate() {
        let (w, h) = (m.width() as usize, m.height() as usize);
        let mut removed = 0;
        let mut area = 0;
        let mut candidate = m.clone();
        for (i, x) in candidate.as_mut().iter_mut().enumerate() {
            if *x < 128 {
                continue;
            }
            area += 1;
            let (x0, y0) = (i % w * SIDE / w, i / w * SIDE / h);
            if field[y0 * SIDE + x0] < 195 {
                *x = 0;
                removed += 1;
            }
        }
        if removed > 0 && removed * 3 < area {
            let (mut x, mut y) = (0., 0.);
            for (i, &p) in candidate.as_raw().iter().enumerate() {
                if p >= 128 {
                    x += (i % w) as f32;
                    y += (i / w) as f32;
                }
            }
            let count = (area - removed) as f32;
            if let Some(next) = super::foreground::refit(
                &samples[index].fr.rgb,
                &candidate,
                [x / count, y / count],
                (count / std::f32::consts::PI).sqrt(),
            ) {
                if next.as_raw().iter().filter(|&&a| a >= 128).count() < area {
                    *m = next;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::{decode::frames_from_rgb, VideoFramePose};
    use image::{Luma, Rgb, RgbImage};
    #[test]
    fn isolated_or_scattered_edges_do_not_relax_the_hull() {
        use crate::video::foreground::quality::MaskQuality;
        let mut q = [MaskQuality::default(); 8];
        let edge = MaskQuality {
            flat_cut: 0.12,
            grouped_cut: 0.42,
            ..Default::default()
        };
        q[0] = edge;
        assert!(!repeated_cuts(&q));
        for el in &mut q[1..] {
            el.flat_cut = 0.16;
        }
        assert!(!repeated_cuts(&q));
        q[1..5].fill(edge);
        assert!(repeated_cuts(&q));
        assert!(!repeated_cuts(&q[..4]));
    }

    #[test]
    fn projection_uses_other_views_and_preserves_tap() {
        let fr = frames_from_rgb(vec![(
            0,
            RgbImage::from_fn(96, 96, |x, y| {
                if (16..80).contains(&x) && (16..80).contains(&y) {
                    Rgb([20; 3])
                } else {
                    Rgb([210; 3])
                }
            }),
        )]);
        let k = super::super::Intrinsics::from_fov_deg(96, 96, 56.);
        let pose = VideoFramePose {
            frame_index: 0,
            time_ms: 0,
            eye: [0., 0., 3.],
            target: [0.; 3],
            up: [0., 1., 0.],
            is_keyframe: true,
            pose_source: "measured".into(),
            inliers: 16,
            reproj_err_px: 0.,
            rgb_file: None,
            depth_file: None,
        };
        let full = GrayImage::from_fn(96, 96, |x, y| {
            Luma([if (16..80).contains(&x) && (16..80).contains(&y) {
                255
            } else {
                0
            }])
        });
        let clipped =
            GrayImage::from_fn(96, 96, |x, y| if x < 30 { full[(x, y)] } else { Luma([0]) });
        let s = Sample::new(&fr[0], &full, &pose, &k).unwrap();
        let t = Sample::new(&fr[0], &clipped, &pose, &k).unwrap();
        let bounds = Region {
            center: glam::DVec3::ZERO,
            radius: 1.,
        };
        let a = preview(&[&s, &s, &s, &s], &bounds);
        let b = preview(&[&t, &s, &s, &s], &bounds);
        assert_eq!(a[0], b[0]);
        assert_ne!(a[1], b[1]);
        let center = SIDE / 2 * (SIDE + 1);
        assert_eq!(a[0][center], 255);
        assert_eq!(preview(&[&s, &s, &t, &t], &bounds)[0][center], 0);
        assert!(!valid(&s, &clipped, Some([0.5, 0.5])));
        let wrong = GrayImage::from_fn(96, 96, |x, y| {
            if (16..80).contains(&x) && (16..73).contains(&y) {
                Luma([255])
            } else {
                Luma([0])
            }
        });
        let u = Sample::new(&fr[0], &wrong, &pose, &k).unwrap();
        assert_eq!(separable(&u, &a[0], None), Some(full));
    }
}
