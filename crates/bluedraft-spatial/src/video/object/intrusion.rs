//! Conservative removal of attached, border-fed regions. A crop alone is
//! insufficient: require distinct appearance, an image edge, and recurrence.
use super::{foreground, Region, Sample};
use glam::Vec2;
use image::GrayImage;

fn distances(x: usize, y: usize, w: usize, h: usize) -> [usize; 4] {
    [x, w - 1 - x, y, h - 1 - y]
}

// Contact slightly inside the frame accounts for masks with a padded rim.
fn sides(s: &Sample) -> [bool; 4] {
    let (w, h) = (s.mask.width() as usize, s.mask.height() as usize);
    if w.min(h) < 48 {
        return [false; 4];
    }
    let b = w.min(h) / 32;
    let m = s.mask.as_raw();
    let n = (s.span as usize / 10).max(b);
    let edge = |start: usize, inc: usize, len: usize| {
        (0..len).filter(|&t| m[start + inc * t] >= 128).count() >= n
    };
    [
        edge(b, w, h),
        edge(w - 1 - b, w, h),
        edge(b * w, 1, w),
        edge((h - 1 - b) * w, 1, w),
    ]
}

fn chroma([r, g, b]: [u8; 3]) -> Vec2 {
    Vec2::new(r as f32 - g as f32, b as f32 - g as f32)
}
fn median(v: &mut [Vec2]) -> Vec2 {
    let n = v.len() / 2;
    let x = v.select_nth_unstable_by(n, |a, b| a.x.total_cmp(&b.x)).1.x;
    let y = v.select_nth_unstable_by(n, |a, b| a.y.total_cmp(&b.y)).1.y;
    Vec2::new(x, y)
}

fn middle(v: &mut [f32]) -> f32 {
    let i = v.len() / 2;
    *v.select_nth_unstable_by(i, f32::total_cmp).1
}
struct Cut {
    mask: GrayImage,
    axis: Vec2,
}
fn propose(s: &Sample, side: usize, bounds: &Region) -> Option<Cut> {
    let (w, h) = (s.mask.width() as usize, s.mask.height() as usize);
    let (p, z) = s.project(bounds.center);
    if z <= 0. || !p.is_finite() {
        return None;
    }
    let [l, t, r, b] = s.rect.map(|q| q as usize);
    let mid = distances(
        p.x.clamp(0., (w - 1) as f64) as usize,
        p.y.clamp(0., (h - 1) as f64) as usize,
        w,
        h,
    )[side];
    let range = [r, w - l, b, h - t][side];
    let band = w.min(h) / 16;
    if mid < band || range < 3 * band {
        return None;
    }
    let raw = s.mask.as_raw();
    // A full-width crop of a painted panel can produce a perfect internal
    // colour step. Without any narrowing at the border it is ambiguous.
    let stripe = w.min(h) / 32;
    let (start, stride, len) = match side {
        0 => (stripe, w, h),
        1 => (w - 1 - stripe, w, h),
        2 => (stripe * w, 1, w),
        _ => ((h - 1 - stripe) * w, 1, w),
    };
    let occupied = (0..len).filter(|&i| raw[start + stride * i] >= 128).count();
    if occupied * 8 >= 7 * if side < 2 { b - t } else { r - l } {
        return None;
    }

    let rgb = s.fr.rgb.as_raw().as_chunks::<3>().0;
    let mut outer_light = vec![];
    let mut outer = vec![];
    let mut inner = vec![];
    for y in (t..b).step_by(3) {
        for x in (l..r).step_by(3) {
            let i = y * w + x;
            if raw[i] < 128 {
                continue;
            }
            let d = distances(x, y, w, h)[side];
            if d <= band {
                outer_light.push(s.fr.gray.as_raw()[i] as f32);
                outer.push(chroma(rgb[i]))
            } else if d >= mid.min(range * 2 / 3).max(range / 2) {
                inner.push(chroma(rgb[i]))
            }
        }
    }
    if outer.len() < 24 || inner.len() < 32 {
        return None;
    }
    let outside = median(&mut outer);
    let core = median(&mut inner);
    let separation = outside.distance(core);
    if separation < 10. {
        return None;
    }
    let axis = (outside - core) / separation;
    let conf = |v: Vec2| (v - core).dot(axis) / separation;
    if outer.iter().filter(|&&v| conf(v) > 0.65).count() * 5 < outer.len() * 3
        || inner.iter().filter(|&&v| conf(v) < 0.35).count() * 5 < inner.len() * 3
    {
        return None;
    }

    // Two-source labelling. Anchor near the entering edge, charge for cuts
    // through uniform neighbours, and preserve ambiguous pixels in the core.
    let mut prob = vec![0f32; w * h];
    let mut label = vec![false; w * h];
    let mut total = 0;
    for y in t..b {
        for x in l..r {
            let i = y * w + x;
            if raw[i] < 128 {
                continue;
            }
            total += 1;
            let d = distances(x, y, w, h)[side];
            let score = (conf(chroma(rgb[i])) - 0.5).clamp(-0.75, 0.75) + 0.22
                - 0.42 * (d as f32 / mid as f32).min(1.5);
            prob[i] = score;
            label[i] = score > 0.;
        }
    }
    for rev in [false, true] {
        for yy in t.max(1)..b.min(h - 1) {
            for xx in l.max(1)..r.min(w - 1) {
                let i = if rev {
                    (b.min(h - 1) - 1 + t.max(1) - yy) * w + r.min(w - 1) - 1 + l.max(1) - xx
                } else {
                    yy * w + xx
                };
                if raw[i] < 128 {
                    continue;
                }
                let nb = [i - 1, i + 1, i - w, i + w];
                if nb.iter().all(|&j| raw[j] < 128 || label[i] == label[j]) {
                    continue;
                }
                let mut score = prob[i];
                for j in nb {
                    if raw[j] >= 128 {
                        let edge = foreground::color_edge(rgb[i], rgb[j]) as f32;
                        let smooth = 0.55 / (1. + (edge / 14.).powi(2));
                        score += if label[j] { smooth } else { -smooth };
                    }
                }
                label[i] = score > 0.;
            }
        }
    }

    // Open the proposed removal before flooding. Thin ridges can have the
    // same tint as the exterior. Do not let them carry a cut into the core.
    let rad = (w.min(h) / 55).clamp(3, 9);
    let solid = solid_cores(w, h, s.rect, rad, &label);
    let mut out = s.mask.clone();
    let dest = out.as_mut();
    let mut queue = flood(side, s.rect, (w, h), rad, &solid, &label, dest);
    if queue.len() * 20 < total {
        return None;
    }
    let center_y = middle(&mut outer_light);
    for y in &mut outer_light {
        *y = (*y - center_y).abs();
    }
    let y_band = (3. * middle(&mut outer_light)).max(24.);
    let mut dev = outer
        .iter()
        .map(|v| v.distance(outside))
        .collect::<Vec<_>>();
    let c_band = (3. * middle(&mut dev)).max(6.);
    restore(s, &queue, dest, rad, |i| {
        chroma(rgb[i]).distance_squared(outside) > c_band * c_band
            || (s.fr.gray.as_raw()[i] as f32 - center_y).abs() > y_band
    });
    queue.retain(|&i| dest[i] < 128);
    let removed = queue.len();
    if removed * 20 < total
        || removed * 5 > total * 3
        || (total - removed) * 60 <= w * h
        || !supported_edge(s, &queue, dest)
    {
        return None;
    }
    Some(Cut { mask: out, axis })
}

fn solid_cores(w: usize, h: usize, rect: [u32; 4], rad: usize, label: &[bool]) -> Vec<bool> {
    let [l, t, r, b] = rect.map(|x| x as usize);
    let mut row = vec![0u16; w * h];
    let mut col = vec![0u16; w];
    let mut solid = vec![false; w * h];
    let full = ((rad * 2 + 1) * (rad * 2 + 1)) as u16;
    for y in t..b {
        let mut n = 0;
        for x in 0..w {
            let i = y * w + x;
            n += u16::from(label[i]);
            if x > rad * 2 {
                n -= u16::from(label[i - 2 * rad - 1]);
            }
            if x >= 2 * rad {
                row[i - rad] = n
            }
        }
    }
    for y in 0..h {
        for (x, count) in col.iter_mut().enumerate().take(r).skip(l) {
            let i = y * w + x;
            *count += row[i];
            if y > 2 * rad {
                *count -= row[i - (2 * rad + 1) * w]
            }
            if y >= 2 * rad && *count * 10 >= full * 9 && label[i - rad * w] {
                solid[i - rad * w] = true;
            }
        }
    }
    solid
}

// Follow only marked regions directly connected to the crossing.
fn flood(
    side: usize,
    rect: [u32; 4],
    dims: (usize, usize),
    rad: usize,
    solid: &[bool],
    label: &[bool],
    dest: &mut [u8],
) -> Vec<usize> {
    let (w, h) = dims;
    let [l, t, r, b] = rect.map(|x| x as usize);
    let band = w.min(h) / 16;
    let mut queue = vec![];
    for y in t..b {
        for x in l..r {
            let i = y * w + x;
            if solid[i] && distances(x, y, w, h)[side] <= band {
                queue.push(i);
                dest[i] = 0;
            }
        }
    }
    let mut cur = 0;
    while cur < queue.len() {
        let i = queue[cur];
        cur += 1;
        let (x, y) = (i % w, i / w);
        for j in [
            i - usize::from(x > 0),
            i + usize::from(x + 1 < w),
            i - w * usize::from(y > 0),
            i + w * usize::from(y + 1 < h),
        ] {
            if dest[j] >= 128 && solid[j] {
                dest[j] = 0;
                queue.push(j)
            }
        }
    }
    // Only restore removed support from this same connected core.
    let mut start = 0;
    for _ in 0..rad {
        let end = queue.len();
        for j in start..end {
            let i = queue[j];
            let (x, y) = (i % w, i / w);
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                continue;
            }
            for k in [
                i - w - 1,
                i - w,
                i - w + 1,
                i - 1,
                i + 1,
                i + w - 1,
                i + w,
                i + w + 1,
            ] {
                if dest[k] >= 128 && label[k] {
                    dest[k] = 0;
                    queue.push(k)
                }
            }
        }
        start = end;
    }
    queue
}

// Restore uncertain pixels only along the existing cut, never add foreground.
fn restore(
    s: &Sample,
    queue: &[usize],
    dest: &mut [u8],
    rad: usize,
    uncertain: impl Fn(usize) -> bool,
) {
    let (w, h) = (s.mask.width() as usize, s.mask.height() as usize);
    let raw = s.mask.as_raw();
    let mut seeds = Vec::new();
    // Ignore isolated uncut flecks away from a continuous retained region.
    for &i in queue {
        let (x, y) = (i % w, i / w);
        if x < 2 || y < 2 || x + 2 >= w || y + 2 >= h {
            continue;
        }
        for j in [i - 1, i + 1, i - w, i + w] {
            if dest[j] >= 128
                && [j - 1, j + 1, j - w, j + w]
                    .iter()
                    .filter(|&&u| dest[u] >= 128)
                    .count()
                    >= 2
            {
                seeds.push(j);
                break;
            }
        }
    }
    let mut start = 0;
    for _ in 0..2 * rad {
        let end = seeds.len();
        for j in start..end {
            let i = seeds[j];
            let (x, y) = (i % w, i / w);
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                continue;
            }
            for k in [i - 1, i + 1, i - w, i + w] {
                if raw[k] < 128 || dest[k] >= 128 {
                    continue;
                }
                if uncertain(k) {
                    dest[k] = raw[k];
                    seeds.push(k)
                }
            }
        }
        start = end;
    }
}

// Require a real separating contour across the proposed cut.
fn supported_edge(s: &Sample, queue: &[usize], dest: &[u8]) -> bool {
    let (w, h) = (s.mask.width() as usize, s.mask.height() as usize);
    let rgb = s.fr.rgb.as_raw().as_chunks::<3>().0;
    let mut contact = 0;
    let mut strong = 0;
    let mut spans = 0;
    for &i in queue {
        let (x, y) = (i % w, i / w);
        if x < 2 || y < 2 || x + 2 >= w || y + 2 >= h {
            continue;
        }
        let mut cut = false;
        for j in [i - 1, i + 1, i - w, i + w] {
            if dest[j] < 128 {
                continue;
            }
            let a = 2 * i - j;
            let b = 2 * j - i;
            let edge =
                foreground::color_edge(rgb[i], rgb[j]).max(foreground::color_edge(rgb[a], rgb[b]));
            contact += 1;
            strong += usize::from(edge >= 20);
            cut = true;
        }
        spans += usize::from(cut);
    }

    spans * 5 >= s.span as usize && strong * 2 >= contact
}

pub(super) fn refine(samples: &[&Sample], bounds: &Region) -> Option<Vec<GrayImage>> {
    let n = samples.len();
    // Replaying an observation cannot supply a second view.
    if n < 3
        || samples
            .iter()
            .enumerate()
            .any(|(i, s)| samples[..i].iter().any(|p| p.i == s.i))
    {
        return None;
    }
    let touches = samples.iter().map(|s| sides(s)).collect::<Vec<_>>();
    let mut counts = [0usize; 4];
    for e in &touches {
        for (dst, &v) in counts.iter_mut().zip(e) {
            *dst += usize::from(v);
        }
    }
    let side = (0..4).max_by_key(|&k| counts[k])?;
    if counts[side] * 2 < n || counts.iter().filter(|&&c| c * 2 >= n).count() != 1 {
        return None;
    }
    let mut cuts: Vec<Option<Cut>> = (0..n).map(|_| None).collect();
    let step = n.div_ceil(super::super::workers(4));
    std::thread::scope(|sc| {
        for (k, rows) in cuts.chunks_mut(step).enumerate() {
            let contacts = &touches;
            sc.spawn(move || {
                for (j, row) in rows.iter_mut().enumerate() {
                    let i = k * step + j;
                    if contacts[i][side] {
                        *row = propose(samples[i], side, bounds);
                    }
                }
            });
        }
    });
    let shared = cuts
        .iter()
        .flatten()
        .map(|c| c.axis)
        .sum::<Vec2>()
        .try_normalize()?;
    for c in &mut cuts {
        if c.as_ref().is_some_and(|c| shared.dot(c.axis) < 0.8) {
            *c = None
        }
    }
    if cuts.iter().flatten().count() < 3 || cuts.iter().flatten().count() * 2 < counts[side] {
        return None;
    }
    Some(
        cuts.into_iter()
            .zip(samples)
            .map(|(cut, s)| cut.map_or_else(|| s.mask.clone(), |c| c.mask))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::{decode::frames_from_rgb, sfm::Intrinsics, VideoFramePose};
    use image::{Luma, Rgb, RgbImage};

    #[derive(Clone, Copy, PartialEq)]
    enum Edge {
        Clear,
        Flat,
        Shading,
        Gradual,
        Reverse,
        Interior,
        FullWidth,
    }

    // Synthetic fixture only. The protected patch has the same colour as
    // the entering material but is disconnected from it.
    fn trial(side: usize, kinds: &[Edge]) -> Option<Vec<GrayImage>> {
        let dims = if side < 2 { (160, 128) } else { (128, 160) };
        let (w, h) = dims;
        let k = Intrinsics::from_fov_deg(w, h, 60.);
        let coord = |x: u32, y: u32| {
            let d = distances(x as usize, y as usize, w as usize, h as usize);
            (d[side], if side < 2 { y as usize } else { x as usize })
        };
        let frames = frames_from_rgb(
            kinds
                .iter()
                .copied()
                .enumerate()
                .map(|(i, kind)| {
                    (
                        i as u64,
                        RgbImage::from_fn(w, h, |x, y| {
                            let (u, v) = coord(x, y);
                            let mut a = [90u8, 122, 152];
                            let mut b = [190u8, 130, 54];
                            if kind == Edge::Reverse {
                                std::mem::swap(&mut a, &mut b)
                            }
                            if kind == Edge::Flat {
                                b = a
                            }
                            if kind == Edge::Shading {
                                b = a.map(|c| c + 62)
                            }
                            let t = if kind == Edge::Gradual {
                                (u as f32 / 100.).min(1.)
                            } else if u < 44 || ((84..106).contains(&u) && (42..70).contains(&v)) {
                                0.
                            } else {
                                1.
                            };
                            Rgb(std::array::from_fn(|j| {
                                (t * a[j] as f32 + (1. - t) * b[j] as f32).round() as u8
                            }))
                        }),
                    )
                })
                .collect(),
        );
        let masks = kinds
            .iter()
            .map(|&kind| {
                GrayImage::from_fn(w, h, |x, y| {
                    let (u, v) = coord(x, y);
                    let inside = (32..116).contains(&v)
                        && u < 144
                        && (u > 30 || kind == Edge::FullWidth || (48..94).contains(&v))
                        && (kind != Edge::Interior || u > 25);
                    Luma([if inside { 255 } else { 0 }])
                })
            })
            .collect::<Vec<_>>();
        let poses = (0..frames.len())
            .map(|i| VideoFramePose {
                frame_index: i,
                time_ms: 0,
                eye: [(i as f64 - 1.) * 0.4, 0., 3.],
                target: [0.; 3],
                up: [0., 1., 0.],
                is_keyframe: true,
                inliers: 15,
                reproj_err_px: 0.,
                pose_source: "test".into(),
                rgb_file: None,
                depth_file: None,
            })
            .collect::<Vec<_>>();
        let samples = (0..frames.len())
            .map(|i| Sample::new(&frames[i], &masks[i], &poses[i], &k).unwrap())
            .collect::<Vec<_>>();
        let refs = samples.iter().collect::<Vec<_>>();
        let bounds = Region {
            center: glam::DVec3::ZERO,
            radius: 1.,
        };
        assert!(refine(&[refs[0], refs[0], refs[0]], &bounds).is_none());
        let result = refine(&refs, &bounds);
        if let Some(ref cuts) = result {
            assert_eq!(cuts.len(), frames.len());
            for (i, mask) in cuts.iter().enumerate() {
                for (x, y, p) in mask.enumerate_pixels() {
                    let (u, _) = coord(x, y);
                    let orig = masks[i][(x, y)];
                    assert!(p[0] <= orig[0]);
                    if u >= 44 || kinds[i] != Edge::Clear {
                        assert_eq!(*p, orig);
                    }
                }
            }
        }
        result
    }
    #[test]
    fn repeated_edge_is_symmetric_and_keeps_unrelated_views() {
        for side in 0..4 {
            let kinds = [
                Edge::Clear,
                Edge::Clear,
                Edge::Clear,
                Edge::Flat,
                Edge::Interior,
            ];
            let a = trial(side, &kinds).unwrap();
            assert_eq!(a, trial(side, &kinds).unwrap());
            let p = [(16, 60), (143, 60), (60, 16), (60, 143)][side];
            assert_eq!(a[0][p][0], 0);
            assert_eq!(a[3][p][0], 255);
        }
    }

    #[test]
    fn no_replacement_without_both_colour_separation_and_edge() {
        for kind in [Edge::Flat, Edge::Shading, Edge::Gradual, Edge::Interior] {
            assert!(trial(1, &[kind; 4]).is_none());
        }
    }

    #[test]
    fn inconsistent_and_insufficient_evidence_abstains() {
        use Edge::*;
        assert!(trial(0, &[Clear, Clear]).is_none());
        assert!(trial(0, &[Clear, Flat, Flat, Flat]).is_none());
        assert!(trial(0, &[Clear, Clear, Reverse, Reverse]).is_none());
    }

    #[test]
    fn crop_of_a_two_tone_panel_is_ambiguous() {
        assert!(trial(0, &[Edge::FullWidth; 4]).is_none());
    }
}
