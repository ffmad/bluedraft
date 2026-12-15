//! Infer only low-frequency colour on the hidden side. No front artwork is sampled
//! beyond the inner silhouette band. Observed maps always take precedence.
use super::{neighbours, GrayImage, RgbImage};
use std::{collections::VecDeque, sync::OnceLock};
mod harmonic;
struct SrgbLut {
    to_lin: [f32; 256],
    to_srgb: [u8; 4097],
}

impl SrgbLut {
    fn get() -> &'static Self {
        static LUT: OnceLock<SrgbLut> = OnceLock::new();
        LUT.get_or_init(Self::new)
    }

    fn new() -> Self {
        let mut to_lin = [0.0f32; 256];
        for (i, slot) in to_lin.iter_mut().enumerate() {
            let s = i as f32 / 255.0;
            *slot = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
        }
        let mut to_srgb = [0u8; 4097];
        for (i, slot) in to_srgb.iter_mut().enumerate() {
            let l = i as f32 / 4096.0;
            let s = if l <= 0.0031308 {
                l * 12.92
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            };
            *slot = (s * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        Self { to_lin, to_srgb }
    }

    #[inline(always)]
    fn rgb_to_lin(&self, c: [u8; 3]) -> [f32; 3] {
        [
            self.to_lin[c[0] as usize],
            self.to_lin[c[1] as usize],
            self.to_lin[c[2] as usize],
        ]
    }

    #[inline(always)]
    fn lin_to_rgb(&self, c: [f32; 3]) -> [u8; 3] {
        let f = |v: f32| self.to_srgb[(v.clamp(0.0, 1.0) * 4096.0).round() as usize];
        [f(c[0]), f(c[1]), f(c[2])]
    }

    #[inline(always)]
    fn lin_to_srgb_unit(&self, c: [f32; 3]) -> [f32; 3] {
        let f = |v: f32| self.to_srgb[(v.clamp(0.0, 1.0) * 4096.0).round() as usize] as f32 / 255.0;
        [f(c[0]), f(c[1]), f(c[2])]
    }
}

#[inline]
fn median_u8(v: &mut [u8]) -> u8 {
    let mid = v.len() / 2;
    *v.select_nth_unstable(mid).1
}

#[inline]
fn median_f32(v: &mut [f32]) -> f32 {
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, f32::total_cmp).1
}

/// Spatially varying positive conductivity `(wx, wy)` from opposing-rim chord
/// coherence in illumination-tolerant luma+chroma coordinates. Symmetric under
/// 90-degree transpose; collapses to `(1.0, 1.0)` on monochrome rims or
/// one-sided markings while continuing coherent wrapping bands across curved
/// silhouettes.
fn local_band_conductivity(
    w: usize,
    h: usize,
    fixed: &[bool],
    inside: &[bool],
    vals: &[[f32; 3]],
    lut: &SrgbLut,
) -> (Vec<f32>, Vec<f32>) {
    let n = w * h;
    let mut luv = vec![[0.0f32; 3]; n];
    let mut mean = [0.0f32; 3];
    let mut cnt = 0.0f32;
    for i in 0..n {
        if fixed[i] {
            let c = lut.lin_to_srgb_unit(vals[i]);
            let lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
            let p = [lum, c[0] - lum, c[2] - lum];
            luv[i] = p;
            mean[0] += p[0];
            mean[1] += p[1];
            mean[2] += p[2];
            cnt += 1.0;
        }
    }
    let mut wx = vec![1.0f32; n];
    let mut wy = vec![1.0f32; n];
    if cnt < 8.0 {
        return (wx, wy);
    }
    for k in 0..3 {
        mean[k] /= cnt;
    }

    let mat_dist2 = |a: [f32; 3], b: [f32; 3]| -> f32 {
        let dl = a[0] - b[0];
        let du = a[1] - b[1];
        let dv = a[2] - b[2];
        0.45 * dl * dl + 2.0 * (du * du + dv * dv)
    };
    let contrast_mag = |a: [f32; 3], b: [f32; 3]| -> f32 {
        let dl = a[0] - b[0];
        let du = a[1] - b[1];
        let dv = a[2] - b[2];
        (dl * dl + 2.0 * (du * du + dv * dv)).sqrt()
    };
    let inv_2sig2 = 1.0 / (2.0 * 0.12 * 0.12);

    let mut ex = vec![0.0f32; n];
    for y in 0..h {
        let row = y * w;
        let mut x = 0;
        while x < w {
            while x < w && !inside[row + x] {
                x += 1;
            }
            let x0 = x;
            while x < w && inside[row + x] {
                x += 1;
            }
            if x >= x0 + 5 {
                let l = row + x0;
                let r = row + x - 1;
                if fixed[l] && fixed[r] {
                    let cl = luv[l];
                    let cr = luv[r];
                    let mid = [
                        0.5 * (cl[0] + cr[0]),
                        0.5 * (cl[1] + cr[1]),
                        0.5 * (cl[2] + cr[2]),
                    ];
                    let contrast = (contrast_mag(mid, mean) - 0.05).max(0.0);
                    if contrast > 0.0 {
                        let agree = (-mat_dist2(cl, cr) * inv_2sig2).exp();
                        let s = agree * contrast;
                        for xx in x0..x {
                            ex[row + xx] = s;
                        }
                    }
                }
            }
        }
    }

    let mut ey = vec![0.0f32; n];
    for x in 0..w {
        let mut y = 0;
        while y < h {
            while y < h && !inside[y * w + x] {
                y += 1;
            }
            let y0 = y;
            while y < h && inside[y * w + x] {
                y += 1;
            }
            if y >= y0 + 5 {
                let t = y0 * w + x;
                let b = (y - 1) * w + x;
                if fixed[t] && fixed[b] {
                    let ct = luv[t];
                    let cb = luv[b];
                    let mid = [
                        0.5 * (ct[0] + cb[0]),
                        0.5 * (ct[1] + cb[1]),
                        0.5 * (ct[2] + cb[2]),
                    ];
                    let contrast = (contrast_mag(mid, mean) - 0.05).max(0.0);
                    if contrast > 0.0 {
                        let agree = (-mat_dist2(ct, cb) * inv_2sig2).exp();
                        let s = agree * contrast;
                        for yy in y0..y {
                            ey[yy * w + x] = s;
                        }
                    }
                }
            }
        }
    }

    for i in 0..n {
        if !inside[i] {
            continue;
        }
        let diff = ex[i] - ey[i];
        let net = (diff.abs() - 0.04).max(0.0);
        if net > 0.0 {
            let t = (net / 0.22).min(1.0);
            let boost = 1.0 + 19.0 * t * t;
            if diff > 0.0 {
                wx[i] = boost;
            } else {
                wy[i] = boost;
            }
        }
    }
    (wx, wy)
}

fn build_rear_field(
    img: &RgbImage,
    away: &[u16],
    [l, t, _r, _bt]: [u32; 4],
    w: usize,
    h: usize,
    lut: &SrgbLut,
) -> Option<(usize, usize, Vec<[f32; 3]>)> {
    const MAX_GRID: usize = 80;
    let max_dim = w.max(h);
    let (cw, ch) = if max_dim <= MAX_GRID {
        (w, h)
    } else {
        (
            ((w * MAX_GRID) / max_dim).max(16),
            ((h * MAX_GRID) / max_dim).max(16),
        )
    };
    let scale = (max_dim as f32 / MAX_GRID as f32).max(1.0);
    // Stay strictly inside away >= 3 (zero background bleed) and tight to the
    // observed rim so interior front-only markings never enter the rear prior.
    let rim_hi = (5.0 + scale * 0.25).round().clamp(5.0, 8.0) as u16;

    let mut inside = vec![false; cw * ch];
    let mut rim_idx = vec![u32::MAX; cw * ch];
    let mut rim_cells: Vec<usize> = Vec::with_capacity(cw * 4);
    let mut rim_counts: Vec<u32> = Vec::with_capacity(cw * 4);

    for y in 8..h - 8 {
        let cy = y * ch / h;
        let row = y * w;
        for x in 8..w - 8 {
            let d = away[row + x];
            if d < 3 {
                continue;
            }
            let c = cy * cw + (x * cw / w);
            inside[c] = true;
            if d <= rim_hi {
                if rim_idx[c] == u32::MAX {
                    rim_idx[c] = rim_cells.len() as u32;
                    rim_cells.push(c);
                    rim_counts.push(1);
                } else {
                    rim_counts[rim_idx[c] as usize] += 1;
                }
            }
        }
    }
    if rim_cells.is_empty() {
        return None;
    }

    let n_rim = rim_cells.len();
    let mut offsets = vec![0usize; n_rim + 1];
    for r in 0..n_rim {
        offsets[r + 1] = offsets[r] + rim_counts[r] as usize;
    }
    let total = offsets[n_rim];
    let mut flat_r = vec![0u8; total];
    let mut flat_g = vec![0u8; total];
    let mut flat_b = vec![0u8; total];
    let mut cursor = offsets[..n_rim].to_vec();

    let iw = img.width() as usize;
    let iraw = img.as_raw();
    for y in 8..h - 8 {
        let cy = y * ch / h;
        let row = y * w;
        let irow = (y + t as usize - 8) * iw;
        for x in 8..w - 8 {
            let d = away[row + x];
            if d >= 3 && d <= rim_hi {
                let c = cy * cw + (x * cw / w);
                let s = rim_idx[c] as usize;
                let pos = cursor[s];
                cursor[s] = pos + 1;
                let off = (irow + (x + l as usize - 8)) * 3;
                flat_r[pos] = iraw[off];
                flat_g[pos] = iraw[off + 1];
                flat_b[pos] = iraw[off + 2];
            }
        }
    }

    let mut rim_lin = vec![[0.0f32; 3]; n_rim];
    for r in 0..n_rim {
        let a = offsets[r];
        let b = offsets[r + 1];
        let med = [
            median_u8(&mut flat_r[a..b]),
            median_u8(&mut flat_g[a..b]),
            median_u8(&mut flat_b[a..b]),
        ];
        rim_lin[r] = lut.rgb_to_lin(med);
    }

    // Geodesic-rim robust median filter along the 8-connected boundary graph.
    // Suppresses localized rim markings, logos, glints and occlusions while
    // preserving monotone bands and gradients along curved silhouettes.
    let rad = ((cw.min(ch) as f32 * 0.12).round() as usize).clamp(3, 10);
    let mut stamp = vec![0u32; n_rim];
    let mut cur_stamp = 0u32;
    let mut queue: Vec<(usize, usize)> = Vec::with_capacity(64);
    let mut buf_r: Vec<f32> = Vec::with_capacity(64);
    let mut buf_g: Vec<f32> = Vec::with_capacity(64);
    let mut buf_b: Vec<f32> = Vec::with_capacity(64);
    let mut med_rim = vec![[0.0f32; 3]; n_rim];

    for start in 0..n_rim {
        cur_stamp += 1;
        queue.clear();
        buf_r.clear();
        buf_g.clear();
        buf_b.clear();
        stamp[start] = cur_stamp;
        queue.push((start, 0));
        let mut head = 0;
        while head < queue.len() {
            let (u, dist) = queue[head];
            head += 1;
            let col = rim_lin[u];
            buf_r.push(col[0]);
            buf_g.push(col[1]);
            buf_b.push(col[2]);
            if dist >= rad {
                continue;
            }
            let ci = rim_cells[u];
            let cx = ci % cw;
            let cy = ci / cw;
            for ny in cy.saturating_sub(1)..=(cy + 1).min(ch - 1) {
                let nrow = ny * cw;
                for nx in cx.saturating_sub(1)..=(cx + 1).min(cw - 1) {
                    let v = rim_idx[nrow + nx];
                    if v != u32::MAX {
                        let vi = v as usize;
                        if stamp[vi] != cur_stamp {
                            stamp[vi] = cur_stamp;
                            queue.push((vi, dist + 1));
                        }
                    }
                }
            }
        }
        med_rim[start] = [
            median_f32(&mut buf_r),
            median_f32(&mut buf_g),
            median_f32(&mut buf_b),
        ];
    }

    let mut smooth_rim = vec![[0.0f32; 3]; n_rim];
    for r in 0..n_rim {
        let ci = rim_cells[r];
        let cx = ci % cw;
        let cy = ci / cw;
        let mut sum = [
            med_rim[r][0] * 2.0,
            med_rim[r][1] * 2.0,
            med_rim[r][2] * 2.0,
        ];
        let mut wt = 2.0f32;
        for ny in cy.saturating_sub(1)..=(cy + 1).min(ch - 1) {
            for nx in cx.saturating_sub(1)..=(cx + 1).min(cw - 1) {
                let v = rim_idx[ny * cw + nx];
                if v != u32::MAX && v as usize != r {
                    let c = med_rim[v as usize];
                    sum[0] += c[0];
                    sum[1] += c[1];
                    sum[2] += c[2];
                    wt += 1.0;
                }
            }
        }
        smooth_rim[r] = [sum[0] / wt, sum[1] / wt, sum[2] / wt];
    }

    let mut fixed = vec![false; cw * ch];
    let mut solve = vec![false; cw * ch];
    let mut vals = vec![[0.0f32; 3]; cw * ch];
    for (r, &ci) in rim_cells.iter().enumerate() {
        fixed[ci] = true;
        vals[ci] = smooth_rim[r];
    }
    for i in 0..cw * ch {
        if inside[i] && !fixed[i] {
            solve[i] = true;
        }
    }

    let (wx, wy) = local_band_conductivity(cw, ch, &fixed, &inside, &vals, lut);
    harmonic::solve(cw, ch, &fixed, &solve, &wx, &wy, &mut vals);

    // Dilate coarse boundary outward into padding/holes so bilinear upsampling
    // near the silhouette rim never blends with zero-initialized cells.
    let mut ready = vec![false; cw * ch];
    let mut q = VecDeque::with_capacity(n_rim * 2);
    for i in 0..cw * ch {
        if fixed[i] || solve[i] {
            ready[i] = true;
            if fixed[i] {
                q.push_back(i);
            }
        }
    }
    while let Some(i) = q.pop_front() {
        for k in neighbours(i, cw, ch) {
            if !ready[k] {
                vals[k] = vals[i];
                ready[k] = true;
                q.push_back(k);
            }
        }
    }

    Some((cw, ch, vals))
}

/// Exact two-pass L1 (Manhattan) distance transform from `away == 0`.
/// Matches 4-connected BFS bit-for-bit given the 8px zero border.
fn manhattan_away(mask: &GrayImage, [l, t, _r, _bt]: [u32; 4], w: usize, h: usize) -> Vec<u16> {
    let mut away = vec![0u16; w * h];
    let mw = mask.width() as usize;
    let mraw = mask.as_raw();
    let max_d = (w + h).min(u16::MAX as usize - 1) as u16;
    for y in 8..h - 8 {
        let mrow = (y + t as usize - 8) * mw;
        let row = y * w;
        for x in 8..w - 8 {
            if mraw[mrow + (x + l as usize - 8)] >= 128 {
                let d = away[row + x - 1].min(away[row - w + x]).saturating_add(1);
                away[row + x] = d.min(max_d);
            }
        }
    }
    for y in (8..h - 8).rev() {
        let row = y * w;
        for x in (8..w - 8).rev() {
            let cur = away[row + x];
            if cur > 0 {
                let d = away[row + x + 1].min(away[row + w + x]).saturating_add(1);
                if d < cur {
                    away[row + x] = d;
                }
            }
        }
    }
    away
}

pub(in crate::photo) fn projection(
    img: &RgbImage,
    mask: &GrayImage,
    b: [u32; 4],
    include_back: bool,
) -> RgbImage {
    let [l, t, r, bt] = b;
    let (w, h) = ((r - l + 16) as usize, (bt - t + 16) as usize);
    let away = manhattan_away(mask, b, w, h);

    let mut a = vec![[0u8; 3]; w * h];
    let mut ready = vec![false; w * h];
    let mut near = VecDeque::with_capacity((w + h) * 2);
    let iw = img.width() as usize;
    let iraw = img.as_raw();
    for y in 8..h - 8 {
        let row = y * w;
        let irow = (y + t as usize - 8) * iw;
        for x in 8..w - 8 {
            let i = row + x;
            let d = away[i];
            if d >= 3 {
                let off = (irow + (x + l as usize - 8)) * 3;
                a[i] = [iraw[off], iraw[off + 1], iraw[off + 2]];
                ready[i] = true;
                if d == 3 {
                    near.push_back(i);
                }
            }
        }
    }
    // Dilation stops the background from leaking into the silhouette at grazing angles.
    while let Some(i) = near.pop_front() {
        let col = a[i];
        let x = i % w;
        let y = i / w;
        if x > 0 && !ready[i - 1] {
            a[i - 1] = col;
            ready[i - 1] = true;
            near.push_back(i - 1);
        }
        if x + 1 < w && !ready[i + 1] {
            a[i + 1] = col;
            ready[i + 1] = true;
            near.push_back(i + 1);
        }
        if y > 0 && !ready[i - w] {
            a[i - w] = col;
            ready[i - w] = true;
            near.push_back(i - w);
        }
        if y + 1 < h && !ready[i + w] {
            a[i + w] = col;
            ready[i + w] = true;
            near.push_back(i + w);
        }
    }
    if !include_back {
        return RgbImage::from_raw(w as u32, h as u32, a.into_flattened()).unwrap();
    }

    // Complete unseen rear colour via robust geodesic-rim filtering and
    // chord-coherent multigrid harmonic extension in linear RGB.
    let lut = SrgbLut::get();
    let rear_field = build_rear_field(img, &away, b, w, h, lut);
    let out_w = 2 * w;
    let mut out = vec![0u8; out_w * h * 3];

    for (src, row) in a
        .as_flattened()
        .chunks_exact(3 * w)
        .zip(out.chunks_exact_mut(out_w * 3))
    {
        row[..3 * w].copy_from_slice(src);
    }

    if let Some((cw, ch, vals)) = rear_field {
        let mut x_idx = Vec::with_capacity(w);
        let sx = cw as f32 / w as f32;
        for x in 0..w {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (cw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(cw - 1);
            x_idx.push((x0, x1, fx - x0 as f32));
        }
        let sy = ch as f32 / h as f32;
        for y in 0..h {
            let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (ch - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(ch - 1);
            let ty = fy - y0 as f32;
            let r0 = y0 * cw;
            let r1 = y1 * cw;
            let dst_row = (y * out_w + w) * 3;
            for (x, &(x0, x1, tx)) in x_idx.iter().enumerate() {
                let c00 = vals[r0 + x0];
                let c10 = vals[r0 + x1];
                let c01 = vals[r1 + x0];
                let c11 = vals[r1 + x1];
                let mut lin = [0.0f32; 3];
                for k in 0..3 {
                    let top = c00[k] + (c10[k] - c00[k]) * tx;
                    let bot = c01[k] + (c11[k] - c01[k]) * tx;
                    lin[k] = top + (bot - top) * ty;
                }
                let rgb = lut.lin_to_rgb(lin);
                let o = dst_row + x * 3;
                out[o] = rgb[0];
                out[o + 1] = rgb[1];
                out[o + 2] = rgb[2];
            }
        }
    }
    RgbImage::from_raw(out_w as u32, h as u32, out).unwrap()
}

#[cfg(test)]
mod tests {
    use super::super::{atlas, bounds};
    use super::*;
    use image::{Luma, Rgb};

    fn bfs_front_reference(img: &RgbImage, mask: &GrayImage, b: [u32; 4]) -> (Vec<u16>, RgbImage) {
        let [l, t, r, bt] = b;
        let (w, h) = ((r - l + 16) as usize, (bt - t + 16) as usize);
        let mut away = vec![0u16; w * h];
        let mut near = VecDeque::new();
        for i in 0..w * h {
            let (x, y) = (i % w, i / w);
            if x < 8
                || x >= w - 8
                || y < 8
                || y >= h - 8
                || mask.get_pixel(x as u32 + l - 8, y as u32 + t - 8)[0] < 128
            {
                near.push_back(i);
            } else {
                away[i] = u16::MAX;
            }
        }
        while let Some(i) = near.pop_front() {
            for k in neighbours(i, w, h) {
                if away[k] == u16::MAX {
                    away[k] = away[i] + 1;
                    near.push_back(k);
                }
            }
        }
        let mut a = vec![Rgb([0; 3]); w * h];
        let mut ready = vec![false; w * h];
        for i in 0..w * h {
            if away[i] >= 3 {
                a[i] = *img.get_pixel((i % w) as u32 + l - 8, (i / w) as u32 + t - 8);
                ready[i] = true;
                near.push_back(i);
            }
        }
        while let Some(i) = near.pop_front() {
            for k in neighbours(i, w, h) {
                if !ready[k] {
                    a[k] = a[i];
                    ready[k] = true;
                    near.push_back(k);
                }
            }
        }
        let front = RgbImage::from_fn(w as u32, h as u32, |x, y| a[y as usize * w + x as usize]);
        (away, front)
    }

    #[test]
    fn front_chart_and_no_back_are_bit_exact_and_rim_markings_do_not_streak() {
        let sz = 160u32;
        let mut img = RgbImage::from_pixel(sz, sz, Rgb([0, 240, 240]));
        let mut mask = GrayImage::from_pixel(sz, sz, Luma([0]));
        let c = sz as f32 * 0.5;
        let rad = sz as f32 * 0.38;
        for y in 0..sz {
            for x in 0..sz {
                let dx = x as f32 - c;
                let dy = y as f32 - c;
                let d = (dx * dx + dy * dy).sqrt();
                if d <= rad {
                    mask.put_pixel(x, y, Luma([255]));
                    let mut col = Rgb([215, 210, 205]);
                    if dx.abs() < rad * 0.28 && dy.abs() < rad * 0.14 {
                        col = Rgb([210, 30, 30]); // front-only logo
                    }
                    let ang = dy.atan2(dx);
                    if d > rad * 0.80 && ang.abs() < 0.12 {
                        col = Rgb([20, 20, 20]); // localized rim mark
                    }
                    img.put_pixel(x, y, col);
                }
            }
        }
        let b = bounds(&mask).unwrap();
        let w = (b[2] - b[0] + 16) as usize;
        let h = (b[3] - b[1] + 16) as usize;
        let (bfs_away, ref_front) = bfs_front_reference(&img, &mask, b);
        assert_eq!(manhattan_away(&mask, b, w, h), bfs_away);

        let front_only = projection(&img, &mask, b, false);
        assert_eq!(front_only.as_raw(), ref_front.as_raw());

        let full = atlas(&img, &mask, b);
        assert_eq!(full.dimensions(), ((2 * w) as u32, h as u32));
        for y in 0..h as u32 {
            for x in 0..w as u32 {
                assert_eq!(full.get_pixel(x, y), ref_front.get_pixel(x, y));
            }
        }
        for y in 8..h - 8 {
            for x in 8..w - 8 {
                if mask.get_pixel(x as u32 + b[0] - 8, y as u32 + b[1] - 8)[0] >= 128 {
                    let p = full.get_pixel((w + x) as u32, y as u32).0;
                    for (got, exp) in p.into_iter().zip([215u8, 210, 205]) {
                        assert!(got.abs_diff(exp) <= 1, "expected clean rear, got {p:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn curved_bands_are_symmetric_under_90_degree_rotation_and_deterministic() {
        let sz = 160u32;
        let mut h_img = RgbImage::from_pixel(sz, sz, Rgb([20, 220, 40]));
        let mut h_mask = GrayImage::from_pixel(sz, sz, Luma([0]));
        let (l, r, t, bt) = (sz / 5, sz - sz / 5, sz / 8, sz - sz / 8);
        for y in t..bt {
            let fy = (y - t) as f32 / (bt - t) as f32;
            let col = if fy < 0.34 {
                Rgb([175, 88, 60])
            } else if fy < 0.67 {
                Rgb([220, 212, 194])
            } else {
                Rgb([68, 84, 108])
            };
            for x in l..r {
                h_mask.put_pixel(x, y, Luma([255]));
                let mut c = col;
                if x > sz * 2 / 5 && x < sz * 3 / 5 && fy > 0.42 && fy < 0.58 {
                    c = Rgb([20, 20, 25]); // front-only central mark
                }
                h_img.put_pixel(x, y, c);
            }
        }
        let v_img = RgbImage::from_fn(sz, sz, |x, y| *h_img.get_pixel(y, x));
        let v_mask = GrayImage::from_fn(sz, sz, |x, y| *h_mask.get_pixel(y, x));
        let bh = bounds(&h_mask).unwrap();
        let bv = bounds(&v_mask).unwrap();
        let ah = atlas(&h_img, &h_mask, bh);
        let ah2 = atlas(&h_img, &h_mask, bh);
        assert_eq!(ah.as_raw(), ah2.as_raw());

        let av = atlas(&v_img, &v_mask, bv);
        let wh = ah.width() / 2;
        let hh = ah.height();
        let wv = av.width() / 2;
        for y in 0..hh {
            for x in 0..wh {
                let p1 = ah.get_pixel(wh + x, y).0;
                let p2 = av.get_pixel(wv + y, x).0;
                for k in 0..3 {
                    assert!(
                        p1[k].abs_diff(p2[k]) <= 1,
                        "90-deg symmetry drift at ({x},{y}): {p1:?} vs {p2:?}"
                    );
                }
            }
        }
        // Centre of middle band should stay light cream, never blackened by front mark.
        let mid_rear = ah.get_pixel(wh + wh / 2, hh / 2).0;
        assert!(
            mid_rear[0] > 180 && mid_rear[1] > 175 && mid_rear[2] > 160,
            "mid={mid_rear:?}"
        );
    }

    #[test]
    fn narrow_sliver_and_disconnected_islands_do_not_leak_or_panic() {
        // 2px thin sliver has no pixels with away >= 3: hits clean fallback.
        let mut smask = GrayImage::from_pixel(64, 64, Luma([0]));
        let mut simg = RgbImage::from_pixel(64, 64, Rgb([255, 0, 255]));
        for y in 16..48 {
            for x in 31..33 {
                smask.put_pixel(x, y, Luma([255]));
                simg.put_pixel(x, y, Rgb([120, 130, 140]));
            }
        }
        let bs = [31, 16, 33, 48];
        let s_out = atlas(&simg, &smask, bs);
        assert_eq!(s_out.dimensions(), ((2 * (33 - 31 + 16)) as u32, 48));

        // Disconnected red and blue islands stay color-isolated with zero magenta bg leak.
        let mut dmask = GrayImage::from_pixel(160, 120, Luma([0]));
        let mut dimg = RgbImage::from_pixel(160, 120, Rgb([255, 0, 255]));
        for y in 25..95 {
            for x in 20..65 {
                dmask.put_pixel(x, y, Luma([255]));
                dimg.put_pixel(x, y, Rgb([190, 70, 60]));
            }
            for x in 95..140 {
                dmask.put_pixel(x, y, Luma([255]));
                dimg.put_pixel(x, y, Rgb([60, 90, 190]));
            }
        }
        let bd = bounds(&dmask).unwrap();
        let w = (bd[2] - bd[0] + 16) as u32;
        let out = atlas(&dimg, &dmask, bd);
        let left_mid = out.get_pixel(w + 25, 60).0;
        let right_mid = out.get_pixel(w + 100, 60).0;
        assert!(left_mid[0] > 180 && left_mid[2] < 70, "left={left_mid:?}");
        assert!(
            right_mid[2] > 180 && right_mid[0] < 70,
            "right={right_mid:?}"
        );

        // Subject touching image border (l = 0, t = 0) must not underflow index math.
        let bmask = GrayImage::from_pixel(48, 48, Luma([255]));
        let bimg = RgbImage::from_pixel(48, 48, Rgb([140, 150, 160]));
        let bb = bounds(&bmask).unwrap();
        assert_eq!(bb, [0, 0, 48, 48]);
        let bout = atlas(&bimg, &bmask, bb);
        assert_eq!(bout.dimensions(), (128, 64));
        assert_eq!(bout.get_pixel(64 + 32, 32).0, [140, 150, 160]);
    }
}
