use super::*;
/// Restrict the full-resolution boundary search to edited coarse blocks.
pub(super) fn apply(
    frame: &DecodedVideoFrame,
    cf: &CoarseFrame,
    new_c: &[u8],
    mask: &mut GrayImage,
    tap_px: Option<(usize, usize)>,
) {
    let (cw, ch, step) = (cf.cw, cf.ch, cf.step);
    let f = frame.index;
    let old_c = &cf.mask;

    let mut changed_blocks = Vec::new();
    for cy in 0..ch {
        let crow = cy * cw;
        for cx in 0..cw {
            let ci = crow + cx;
            if old_c[ci] != new_c[ci] {
                let val = if new_c[ci] != 0 { 255u8 } else { 0u8 };
                changed_blocks.push((cx, cy, val));
            }
        }
    }
    if changed_blocks.is_empty() {
        return;
    }

    let fw = frame.width as usize;
    let fh = frame.height as usize;
    let rgb_raw = frame.rgb.as_raw();
    let mraw = mask.as_mut();

    for &(cx, cy, val) in &changed_blocks {
        let y0 = cy * step;
        let y1 = if cy + 1 == ch {
            fh
        } else {
            (y0 + step).min(fh)
        };
        let x0 = cx * step;
        let x1 = if cx + 1 == cw {
            fw
        } else {
            (x0 + step).min(fw)
        };
        for y in y0..y1 {
            let row = y * fw;
            mraw[row + x0..row + x1].fill(val);
        }
        // Clear dangling sub-threshold full-res boundary pixels in adjacent coarse=0
        // blocks when a block is removed (prevents 1px dotted halo remnants).
        if val == 0 {
            for &(dx, dy) in &[
                (-1isize, 0),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (1, -1),
                (-1, 1),
                (1, 1),
            ] {
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx < 0 || ny < 0 || nx >= cw as isize || ny >= ch as isize {
                    continue;
                }
                let ux = nx as usize;
                let uy = ny as usize;
                let ni = uy * cw + ux;
                if new_c[ni] != 0 {
                    continue;
                }
                // Only clear this neighbor coarse=0 block if it does NOT touch any
                // surviving foreground block in new_c.
                let mut near_surviving = false;
                for &(sx, sy) in &[(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let ax = nx + sx;
                    let ay = ny + sy;
                    if ax >= 0
                        && ay >= 0
                        && ax < cw as isize
                        && ay < ch as isize
                        && new_c[ay as usize * cw + ax as usize] != 0
                    {
                        near_surviving = true;
                        break;
                    }
                }
                if !near_surviving {
                    let ny0 = uy * step;
                    let ny1 = if uy + 1 == ch {
                        fh
                    } else {
                        (ny0 + step).min(fh)
                    };
                    let nx0 = ux * step;
                    let nx1 = if ux + 1 == cw {
                        fw
                    } else {
                        (nx0 + step).min(fw)
                    };
                    for y in ny0..ny1 {
                        let row = y * fw;
                        mraw[row + nx0..row + nx1].fill(0);
                    }
                }
            }
        }
    }

    // Full-res edge-aware snap along boundaries of changed blocks.
    let mut snap_edits: Vec<(usize, u8)> = Vec::new();
    for &(cx, cy, _val) in &changed_blocks {
        let y0 = (cy * step).saturating_sub(1).max(1);
        let y1 = ((cy + 1) * step).min(fh - 2);
        let x0 = (cx * step).saturating_sub(1).max(1);
        let x1 = ((cx + 1) * step).min(fw - 2);
        for y in y0..=y1 {
            let row = y * fw;
            for x in x0..=x1 {
                let pi = row + x;
                let cur_fg = mraw[pi] >= 128;
                let mut fg_n = 0u8;
                let mut bg_n = 0u8;
                let p_rgb = [rgb_raw[pi * 3], rgb_raw[pi * 3 + 1], rgb_raw[pi * 3 + 2]];
                let mut fg_min_d = u16::MAX;
                let mut bg_min_d = u16::MAX;
                for &ni in &[pi - 1, pi + 1, pi - fw, pi + fw] {
                    let n_rgb = [rgb_raw[ni * 3], rgb_raw[ni * 3 + 1], rgb_raw[ni * 3 + 2]];
                    let d = color_diff(p_rgb, n_rgb);
                    if mraw[ni] >= 128 {
                        fg_n += 1;
                        fg_min_d = fg_min_d.min(d);
                    } else {
                        bg_n += 1;
                        bg_min_d = bg_min_d.min(d);
                    }
                }
                if fg_n > 0 && bg_n > 0 {
                    if cur_fg && bg_n >= 2 && bg_min_d + 10 < fg_min_d {
                        snap_edits.push((pi, 0));
                    } else if !cur_fg && fg_n >= 2 && fg_min_d + 10 < bg_min_d {
                        snap_edits.push((pi, 255));
                    }
                }
            }
        }
    }
    for (pi, val) in snap_edits {
        if f == 0 {
            if let Some((tx, ty)) = tap_px {
                if pi == ty * fw + tx && val == 0 {
                    continue;
                }
            }
        }
        mraw[pi] = val;
    }

    // Absolute final tap guarantee on frame 0.
    if f == 0 {
        if let Some((tx, ty)) = tap_px {
            let ti = ty * fw + tx;
            if mraw[ti] < 128 {
                mraw[ti] = 255;
            }
        }
    }
}
