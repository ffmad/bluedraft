//! Gradient-guided line hypotheses for a cluttered first view. Never feed
//! these back as confirmed gaps or connect endpoints across an occlusion.
use super::{round, Line};
use image::GrayImage;

pub(crate) fn candidates(im: &GrayImage) -> Vec<Line> {
    let (w, h) = (im.width() as usize, im.height() as usize);
    let data = im.as_raw();
    let p = |i: usize| data[i] as i32;
    const BINS: usize = 90;
    let step = std::f64::consts::PI / BINS as f64;
    let dirs: Vec<_> = (0..BINS).map(|b| (b as f64 * step).sin_cos()).collect();
    let offset = ((w * w + h * h) as f64).sqrt().ceil() as usize + 1;
    let stride = 2 * offset + 1;
    let mut votes = vec![0_u32; stride * BINS];
    let mut gradients = vec![(0_i16, 0_i16); w * h];
    let mut mag = vec![0_i32; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            let gx = (p(i - w + 1) - p(i - w - 1))
                + 2 * (p(i + 1) - p(i - 1))
                + (p(i + w + 1) - p(i + w - 1));
            let gy = (p(i + w - 1) - p(i - w - 1))
                + 2 * (p(i + w) - p(i - w))
                + (p(i + w + 1) - p(i - w + 1));
            mag[i] = gx * gx + gy * gy;
            gradients[i] = (gx as i16, gy as i16);
        }
    }
    // Thin broad shading ramps before voting, otherwise the strongest
    // gradients in a photo can dominate every candidate direction.
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            let (gx, gy) = gradients[i];
            let d = if gx.abs() > gy.abs() { 1 } else { w };
            if mag[i] < 28 * 28 {
                gradients[i] = (0, 0);
                continue;
            }
            if mag[i] <= mag[i - d] || mag[i] < mag[i + d] {
                gradients[i] = (0, 0);
                continue;
            }
            let b = ((gy as f64).atan2(gx as f64) / step).round() as i32;
            for a in b - 3..=b + 3 {
                let k = a.rem_euclid(BINS as i32) as usize;
                let (s, c) = dirs[k];
                let rho = (x as f64 * c + y as f64 * s).round() + offset as f64;
                votes[k * stride + rho as usize] += 1;
            }
        }
    }
    let min_len = (w.min(h) / 20).max(8);
    let mut peaks: Vec<_> = votes
        .iter()
        .enumerate()
        .filter(|&(i, &v)| v as usize >= min_len / 2 && v > votes[i - 1] && v >= votes[i + 1])
        .map(|(i, &v)| (v, i))
        .collect();
    peaks.sort_unstable_by(|a, b| b.cmp(a));
    let mut lines = vec![];
    for &(_, bin) in peaks.iter().take(1024) {
        let (s, c) = dirs[bin / stride];
        let rho = (bin % stride) as f64 - offset as f64;
        let along_x = s.abs() >= c.abs();
        let mut first = None;
        let mut last = 0;
        let mut hits = 0;
        let point = |t: usize| {
            let t = t as f64;
            if along_x {
                [t as i32, ((rho - t * c) / s).round() as i32]
            } else {
                [((rho - t * s) / c).round() as i32, t as i32]
            }
        };
        let pixel = |t| point(t).map(|v| v.max(0) as u32);
        let length = if along_x { w } else { h };
        for t in 1..=length {
            let [x, y] = point(t);
            let hit = t < length
                && x >= 1
                && x < w as i32 - 1
                && y >= 1
                && y < h as i32 - 1
                && (-1..=1).any(|d| {
                    let idx = if along_x {
                        (y + d) as usize * w + x as usize
                    } else {
                        y as usize * w + (x + d) as usize
                    };
                    let (gx, gy) = gradients[idx];
                    let (gx, gy) = (gx as f64, gy as f64);
                    (gx * c + gy * s).powi(2) > 0.90 * (gx * gx + gy * gy)
                });
            if hit {
                first.get_or_insert(t);
                last = t;
                hits += 1;
            } else if t == length || t > last + 2 {
                if let Some(start) = first.take() {
                    let len = last - start + 1;
                    if len >= min_len && 4 * hits >= 3 * len {
                        lines.push((
                            hits,
                            Line {
                                start_px: pixel(start),
                                end_px: pixel(last),
                                support: round(hits as f64 / len as f64),
                            },
                        ));
                    }
                }
                hits = 0;
            }
        }
    }
    lines.sort_by_key(|(hits, _)| std::cmp::Reverse(*hits));
    let mut result = Vec::new();
    // Keep short features in other parts of the image even when a
    // large border or a foreground silhouette dominates the votes.
    let mut per_cell = [0_u8; 36];
    for (_, line) in lines {
        if result.iter().any(|other| covers(other, &line)) {
            continue;
        }
        let cell = (line.start_px[0] + line.end_px[0]) as usize * 3 / w
            + ((line.start_px[1] + line.end_px[1]) as usize * 3 / h) * 6;
        let dx = line.end_px[0] as f64 - line.start_px[0] as f64;
        let dy = line.end_px[1] as f64 - line.start_px[1] as f64;
        let bin = (dy.atan2(dx) * 6. / std::f64::consts::PI).round() as i32;
        let direction = 1 << bin.rem_euclid(6);
        if per_cell[cell] & direction != 0 || per_cell[cell].count_ones() >= 4 {
            continue;
        }
        per_cell[cell] |= direction;
        result.push(line);
        if result.len() == 64 {
            break;
        }
    }
    result
}

fn covers(a: &Line, b: &Line) -> bool {
    let [x, y] = a.start_px.map(f64::from);
    let dx = a.end_px[0] as f64 - x;
    let dy = a.end_px[1] as f64 - y;
    let len = dx.hypot(dy);
    let du = b.end_px[0] as f64 - b.start_px[0] as f64;
    let dv = b.end_px[1] as f64 - b.start_px[1] as f64;
    let u = b.start_px[0] as f64 + du * 0.5 - x;
    let v = b.start_px[1] as f64 + dv * 0.5 - y;
    let along = (u * dx + v * dy) / len;
    (0.0..=len).contains(&along)
        && (du * dy - dv * dx).abs() < 0.13 * len * du.hypot(dv)
        && (u * dy - v * dx).abs() < 4.5 * len
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interrupted_edge_does_not_span_occluder() {
        let g = GrayImage::from_fn(144, 90, |x, y| {
            image::Luma([if y > 40 && !(53..79).contains(&x) {
                200
            } else {
                30
            }])
        });
        let l = candidates(&g);
        let horizontal =
            |l: &&Line| l.start_px[1].abs_diff(40) <= 2 && l.end_px[1].abs_diff(40) <= 2;
        assert!(l
            .iter()
            .filter(horizontal)
            .any(|a| a.start_px[0] <= 3 && a.end_px[0].abs_diff(53) <= 3));
        assert!(l
            .iter()
            .filter(horizontal)
            .any(|a| a.start_px[0].abs_diff(79) <= 3 && a.end_px[0] >= 140));
        assert!(!l
            .iter()
            .filter(horizontal)
            .any(|a| a.start_px[0] < 50 && a.end_px[0] > 82));
    }
}
