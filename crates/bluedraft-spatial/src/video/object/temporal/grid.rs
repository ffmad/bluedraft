use super::*;
/// Build a compact coarse frame (`step = 2` for small frames, `step = 3` for ~480px)
/// using fast 2x2 subsampling inside each block + interior/exterior RGB color model.
pub(super) fn build_coarse(
    frame: &DecodedVideoFrame,
    mask: &GrayImage,
    step: usize,
) -> CoarseFrame {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let cw = (w / step).max(4);
    let ch = (h / step).max(4);
    let raw = frame.rgb.as_raw();
    let mraw = mask.as_raw();
    let mut rgb = vec![[0u8; 3]; cw * ch];
    let mut cm = vec![0u8; cw * ch];
    let half = step / 2;

    for cy in 0..ch {
        let y0 = cy * step;
        let yc = (y0 + half).min(h - 1);
        let y1 = (y0 + step - 1).min(h - 1);
        let row0 = y0 * w;
        let rowc = yc * w;
        let row1 = y1 * w;
        let crow = cy * cw;
        for cx in 0..cw {
            let x0 = cx * step;
            let xc = (x0 + half).min(w - 1);
            let x1 = (x0 + step - 1).min(w - 1);
            let i0 = row0 + x0;
            let i1 = row0 + x1;
            let i2 = row1 + x0;
            let i3 = row1 + x1;
            let ic = rowc + xc;
            // Fast 4-corner + center blend (5 taps = ~0.04 ms/frame).
            let r = (raw[i0 * 3] as u16
                + raw[i1 * 3] as u16
                + raw[i2 * 3] as u16
                + raw[i3 * 3] as u16
                + 2)
                >> 2;
            let g = (raw[i0 * 3 + 1] as u16
                + raw[i1 * 3 + 1] as u16
                + raw[i2 * 3 + 1] as u16
                + raw[i3 * 3 + 1] as u16
                + 2)
                >> 2;
            let b = (raw[i0 * 3 + 2] as u16
                + raw[i1 * 3 + 2] as u16
                + raw[i2 * 3 + 2] as u16
                + raw[i3 * 3 + 2] as u16
                + 2)
                >> 2;
            rgb[crow + cx] = [r as u8, g as u8, b as u8];
            let cnt = u8::from(mraw[i0] >= 128)
                + u8::from(mraw[i1] >= 128)
                + u8::from(mraw[i2] >= 128)
                + u8::from(mraw[i3] >= 128)
                + u8::from(mraw[ic] >= 128);
            cm[crow + cx] = u8::from(cnt >= 3);
        }
    }

    // Build FG core & BG exterior color histograms away from the mask boundary.
    let mut fg_hist = [0.0f32; 512];
    let mut bg_hist = [0.0f32; 512];
    let mut fg_tot = 0.0f32;
    let mut bg_tot = 0.0f32;
    let pad = 2usize;
    for cy in pad..ch.saturating_sub(pad) {
        let crow = cy * cw;
        for cx in pad..cw.saturating_sub(pad) {
            let i = crow + cx;
            let v = cm[i];
            if cm[i - 2] == v && cm[i + 2] == v && cm[i - 2 * cw] == v && cm[i + 2 * cw] == v {
                let bin = color_bin(rgb[i]);
                if v != 0 {
                    fg_hist[bin] += 1.0;
                    fg_tot += 1.0;
                } else {
                    bg_hist[bin] += 1.0;
                    bg_tot += 1.0;
                }
            }
        }
    }

    let mut log_odds = [0.0f32; 512];
    let mut bg_prob = [0.0f32; 512];
    let has_color_model = fg_tot >= 25.0 && bg_tot >= 50.0;
    if has_color_model {
        let mut fg_s = [0.0f32; 512];
        let mut bg_s = [0.0f32; 512];
        for r in 0..8usize {
            for g in 0..8usize {
                for b in 0..8usize {
                    let idx = (r << 6) | (g << 3) | b;
                    let mut fs = fg_hist[idx] * 4.0;
                    let mut bs = bg_hist[idx] * 4.0;
                    let mut ws = 4.0f32;
                    for &(dr, dg, db) in &[
                        (-1isize, 0, 0),
                        (1, 0, 0),
                        (0, -1, 0),
                        (0, 1, 0),
                        (0, 0, -1),
                        (0, 0, 1),
                    ] {
                        let nr = r as isize + dr;
                        let ng = g as isize + dg;
                        let nb = b as isize + db;
                        if (0..8).contains(&nr) && (0..8).contains(&ng) && (0..8).contains(&nb) {
                            let ni = ((nr as usize) << 6) | ((ng as usize) << 3) | (nb as usize);
                            fs += fg_hist[ni];
                            bs += bg_hist[ni];
                            ws += 1.0;
                        }
                    }
                    fg_s[idx] = fs / ws;
                    bg_s[idx] = bs / ws;
                }
            }
        }
        let inv_fg = 1.0 / (fg_tot + 1e-3);
        let inv_bg = 1.0 / (bg_tot + 1e-3);
        for i in 0..512 {
            let pf = fg_s[i] * inv_fg;
            let pb = bg_s[i] * inv_bg;
            bg_prob[i] = pb;
            log_odds[i] = (pf - pb) / (pf + pb + 0.0008);
        }
    }

    CoarseFrame {
        cw,
        ch,
        step,
        rgb,
        mask: cm,
        log_odds,
        bg_prob,
        has_color_model,
    }
}

/// Fast separable morphological dilation (square radius `r`) on a binary coarse grid.
pub(super) fn dilate_box(src: &[u8], w: usize, h: usize, r: usize) -> Vec<u8> {
    let n = w * h;
    let mut tmp = vec![0u8; n];
    let mut dst = vec![0u8; n];
    if r == 0 || w == 0 || h == 0 {
        dst.copy_from_slice(src);
        return dst;
    }
    for y in 0..h {
        let row = y * w;
        let mut count = 0usize;
        let init_end = r.min(w - 1);
        for x in 0..=init_end {
            count += usize::from(src[row + x] != 0);
        }
        for x in 0..w {
            tmp[row + x] = u8::from(count > 0);
            if x + r + 1 < w {
                count += usize::from(src[row + x + r + 1] != 0);
            }
            if x >= r {
                count -= usize::from(src[row + x - r] != 0);
            }
        }
    }
    for x in 0..w {
        let mut count = 0usize;
        let init_end = r.min(h - 1);
        for y in 0..=init_end {
            count += usize::from(tmp[y * w + x] != 0);
        }
        for y in 0..h {
            dst[y * w + x] = u8::from(count > 0);
            if y + r + 1 < h {
                count += usize::from(tmp[(y + r + 1) * w + x] != 0);
            }
            if y >= r {
                count -= usize::from(tmp[(y - r) * w + x] != 0);
            }
        }
    }
    dst
}

/// Fast 5-tap (center + 4-cross) check for mask occupancy and photometric match.
/// Returns `(any_mask_hit, best_color_diff)` where `best_color_diff == u16::MAX` if no hit.
#[inline]
pub(super) fn match_cross(
    cf: &CoarseFrame,
    qx: f32,
    qy: f32,
    target_rgb: [u8; 3],
    want_fg: bool,
) -> (bool, u16) {
    let ix = qx.round() as isize;
    let iy = qy.round() as isize;
    let cw = cf.cw as isize;
    let ch = cf.ch as isize;
    if ix < 0 || iy < 0 || ix >= cw || iy >= ch {
        return (false, u16::MAX);
    }
    let idx = iy as usize * cf.cw + ix as usize;
    let mut hit = false;
    let mut best = u16::MAX;
    if (cf.mask[idx] != 0) == want_fg {
        hit = true;
        best = color_diff(target_rgb, cf.rgb[idx]);
        if best <= 12 {
            return (true, best);
        }
    }
    if ix > 0 {
        let j = idx - 1;
        if (cf.mask[j] != 0) == want_fg {
            hit = true;
            best = best.min(color_diff(target_rgb, cf.rgb[j]));
        }
    }
    if ix + 1 < cw {
        let j = idx + 1;
        if (cf.mask[j] != 0) == want_fg {
            hit = true;
            best = best.min(color_diff(target_rgb, cf.rgb[j]));
        }
    }
    if iy > 0 {
        let j = idx - cf.cw;
        if (cf.mask[j] != 0) == want_fg {
            hit = true;
            best = best.min(color_diff(target_rgb, cf.rgb[j]));
        }
    }
    if iy + 1 < ch {
        let j = idx + cf.cw;
        if (cf.mask[j] != 0) == want_fg {
            hit = true;
            best = best.min(color_diff(target_rgb, cf.rgb[j]));
        }
    }
    (hit, best)
}

/// Fast mask-only 3x3 presence check (tolerates +/-1 coarse cell of 3D perspective parallax).
#[inline]
pub(super) fn has_mask_3x3(cf: &CoarseFrame, qx: f32, qy: f32, want_fg: bool) -> bool {
    let ix = qx.round() as isize;
    let iy = qy.round() as isize;
    let cw = cf.cw as isize;
    let ch = cf.ch as isize;
    if ix < 0 || iy < 0 || ix >= cw || iy >= ch {
        return false;
    }
    let y0 = (iy - 1).max(0) as usize;
    let y1 = (iy + 1).min(ch - 1) as usize;
    let x0 = (ix - 1).max(0) as usize;
    let x1 = (ix + 1).min(cw - 1) as usize;
    for y in y0..=y1 {
        let row = y * cf.cw;
        for x in x0..=x1 {
            if (cf.mask[row + x] != 0) == want_fg {
                return true;
            }
        }
    }
    false
}
