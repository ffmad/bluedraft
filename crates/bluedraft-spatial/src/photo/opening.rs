//! A contrast mask intentionally keeps enclosed artwork. A through-opening
//! is a separate hypothesis: look for backdrop colour AND relative depth
//! in an enclosed region, with independently nearer material on all sides.
//! Monocular disparity remains an inference, never a physical measurement.
use super::Field;
use image::{GrayImage, RgbImage};

fn delta(a: [u8; 3], b: [u8; 3]) -> u8 {
    (0..3).map(|k| a[k].abs_diff(b[k])).max().unwrap()
}

pub(super) fn recover(
    image: &RgbImage,
    source: &GrayImage,
    field: &Field,
    focus: Option<[f32; 2]>,
) -> Option<(GrayImage, usize)> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    if w < 32 || h < 32 || field.w.min(field.h) < 32 {
        return None;
    }
    let scale = field.high - field.low;
    if scale < 1e-4 {
        return None;
    }
    let matte = source.as_raw();
    let area = matte.iter().filter(|&&a| a > 0).count();
    let protected = focus.map(|[x, y]| {
        ((y * h as f32) as usize).min(h - 1) * w + ((x * w as f32) as usize).min(w - 1)
    });
    let color = |x: usize, y: usize| image.get_pixel(x as u32, y as u32).0;
    let d = |x: usize, y: usize| field.at((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
    let mut accepted = None;
    let mut active = vec![false; w * h];
    // Use both flanks at the same height, allowing a smooth vertical
    // lighting gradient without learning a foreground colour as a backdrop.
    let mut background = vec![None; h];
    let border = (w / 32).max(2);
    for y in 1..h - 1 {
        let left = color(border, y);
        let right = color(w - 1 - border, y);
        if delta(left, right) > 46 {
            continue;
        }
        let lo = d(border, y);
        let hi = d(w - 1 - border, y);
        if (lo - hi).abs() > 0.15 * scale || lo.max(hi) > field.low + 0.46 * scale {
            continue;
        }
        let mut flat = true;
        for x in [
            1,
            border,
            2 * border,
            w - 2,
            w - 1 - border,
            w - 1 - 2 * border,
        ] {
            let (c, z) = if x < w / 2 { (left, lo) } else { (right, hi) };
            if matte[y * w + x] > 0
                || delta(c, color(x, y)) > 24
                || (z - d(x, y)).abs() > 0.08 * scale
            {
                flat = false;
                break;
            }
        }
        if !flat {
            continue;
        }
        // A close floor or another subject can dominate the global percentile
        // range. Estimate separation from foreground on this row only, using
        // a bounded number of samples. Never accept a row with no contrast.
        let mut depths = [0.0; 128];
        let mut n = 0;
        for x in (border..w - border).step_by(w.div_ceil(128)) {
            if matte[y * w + x] != 0 {
                depths[n] = d(x, y);
                n += 1;
            }
        }
        if n < 4 {
            continue;
        }
        let (_, q, _) = depths[..n].select_nth_unstable_by(3 * n / 4, f32::total_cmp);
        let contrast = (*q - lo.max(hi)).min(scale);
        if contrast < 0.18 * scale {
            continue;
        }
        background[y] = Some((left, right, lo, hi, contrast));
        for x in border..w - border {
            let i = y * w + x;
            if matte[i] == 0 {
                continue;
            }
            let t = x as f32 / w as f32;
            let reference = std::array::from_fn(|k| {
                (left[k] as f32 * (1. - t) + right[k] as f32 * t).round() as u8
            });
            if delta(color(x, y), reference) > 38 {
                continue;
            }
            active[i] = (d(x, y) - (lo * (1. - t) + hi * t)).abs() < 0.12 * contrast;
        }
    }
    let mut count = 0;
    let mut removed = 0;
    let mut region = Vec::new();
    let mut seen = vec![false; w * h];
    for p in 0..w * h {
        if !active[p] || seen[p] {
            continue;
        }
        region.clear();
        seen[p] = true;
        region.push(p);
        let (mut x0, mut x1, mut y0, mut y1) = (p % w, p % w, p / w, p / w);
        let mut cursor = 0;
        let mut open = false;
        while cursor < region.len() {
            let i = region[cursor];
            cursor += 1;
            let x = i % w;
            let y = i / w;
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
            if Some(i) == protected {
                open = true
            }
            for j in [
                i - 1,
                i + 1,
                i - w,
                i + w,
                i - w - 1,
                i - w + 1,
                i + w - 1,
                i + w + 1,
            ] {
                if matte[j] == 0 {
                    open = true
                }
                if active[j] && !seen[j] {
                    seen[j] = true;
                    region.push(j);
                }
            }
        }
        if open
            || region.len() < (area / 500).max(15)
            || region.len() > area / 3
            || (x1 - x0).min(y1 - y0) < (w.min(h) / 60).max(4)
            || region.len() * 4 < (x1 - x0 + 1) * (y1 - y0 + 1)
        {
            continue;
        }
        // Verify a nearer rim on every side. Fail closed at cropped or
        // unsupported edges. Test from the region, not a bounding-box centre.
        let mut edges = [0usize; 4];
        let mut nearer = [0usize; 4];
        let mut same = 0usize;
        for &i in &region {
            let x = i % w;
            let y = i / w;
            let (left, right, _, _, contrast) = background[y]?;
            let c = color(x, y);
            if delta(c, left).min(delta(c, right)) <= 22 {
                same += 1
            }
            let depth = d(x, y);
            for (k, (dx, dy)) in [(-1, 0), (1, 0), (0, -1), (0, 1)].into_iter().enumerate() {
                if active[(i as isize + dx + dy * w as isize) as usize] {
                    continue;
                }
                edges[k] += 1;
                for step in 1..=(w.min(h) / 40).clamp(3, 12) as isize {
                    let xx = x as isize + step * dx;
                    let yy = y as isize + step * dy;
                    if xx < 0 || yy < 0 || xx >= w as isize || yy >= h as isize {
                        break;
                    }
                    let (u, v) = (xx as usize, yy as usize);
                    if matte[v * w + u] == 0 {
                        break;
                    }
                    if d(u, v) > depth + 0.38 * contrast && delta(c, color(u, v)) >= 32 {
                        nearer[k] += 1;
                        break;
                    }
                }
            }
        }
        if same * 2 < region.len() || (0..4).any(|k| edges[k] < 3 || nearer[k] * 2 < edges[k]) {
            continue;
        }
        removed += region.len();
        if removed > area / 3 || count >= 16 {
            return None;
        }
        let out = accepted.get_or_insert_with(|| source.clone());
        for &i in &region {
            out.as_mut()[i] = 0;
        }
        count += 1;
    }
    accepted.map(|m| (m, count))
}
