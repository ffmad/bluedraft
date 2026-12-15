use super::grid::{dilate_box, has_mask_3x3, match_cross};
use super::motion::compose_warp;
use super::*;

pub(super) fn propose(
    f: usize,
    (seg_s, seg_e): (usize, usize),
    context: &Clip<'_>,
) -> Option<Vec<u8>> {
    let Clip {
        coarse,
        motion,
        pins,
        tap_px,
        ..
    } = context;
    let Motion {
        step_fg_fwd,
        step_fg_bwd,
        step_bg_fwd,
        step_bg_bwd,
    } = motion;
    let Pins {
        fg_track_pts,
        bg_track_pts,
    } = pins;
    let tap_px = *tap_px;
    let offsets = [-3isize, -1, 1, 3];
    let first_cf = coarse[seg_s].as_ref().unwrap();
    let cw = first_cf.cw;
    let ch = first_cf.ch;
    let step = first_cf.step;
    let inv_step = 1.0 / step as f64;
    let cn = cw * ch;
    let cf = coarse[f].as_ref().unwrap();
    let orig = &cf.mask;
    let mut refined = orig.clone();

    // Collect up to 4 symmetric temporal neighbors (fall back to -2/+2 near segment edges).
    let mut neighbors: Vec<(usize, bool, Sim2F32, Sim2F32)> = Vec::with_capacity(4);
    for &off in &offsets {
        let ki = f as isize + off;
        let k = if ki < seg_s as isize {
            if off == -3 && f >= seg_s + 2 {
                f - 2
            } else {
                continue;
            }
        } else if ki >= seg_e as isize {
            if off == 3 && f + 2 < seg_e {
                f + 2
            } else {
                continue;
            }
        } else {
            ki as usize
        };
        if k == f || neighbors.iter().any(|x| x.0 == k) {
            continue;
        }
        let wfg = compose_warp(step_fg_fwd, step_fg_bwd, f, k).scaled_f32(inv_step);
        let wbg = compose_warp(step_bg_fwd, step_bg_bwd, f, k).scaled_f32(inv_step);
        if wfg.valid || wbg.valid {
            neighbors.push((k, k < f, wfg, wbg));
        }
    }
    if neighbors.is_empty() {
        return None;
    }

    // Build FG-pin map (radius 1 coarse cell; exclude strongly exterior-BG colored pixels so
    // bloated-mask tracks on white shelves don't leave confetti islands).
    let mut fg_pin = vec![0u8; cn];
    for &(tx, ty) in &fg_track_pts[f] {
        let idx = ty * cw + tx;
        if cf.has_color_model && cf.log_odds[color_bin(cf.rgb[idx])] < -0.45 {
            continue;
        }
        let y0 = ty.saturating_sub(1);
        let y1 = (ty + 1).min(ch - 1);
        let x0 = tx.saturating_sub(1);
        let x1 = (tx + 1).min(cw - 1);
        for y in y0..=y1 {
            let row = y * cw;
            for x in x0..=x1 {
                fg_pin[row + x] = 1;
            }
        }
    }

    // Hard tap protection on frame 0.
    let mut tap_c: Option<(usize, usize)> = None;
    if f == 0 {
        if let Some((tx, ty)) = tap_px {
            let tcx = (tx / step).min(cw - 1);
            let tcy = (ty / step).min(ch - 1);
            tap_c = Some((tcx, tcy));
            let y0 = tcy.saturating_sub(2);
            let y1 = (tcy + 2).min(ch - 1);
            let x0 = tcx.saturating_sub(2);
            let x1 = (tcx + 2).min(cw - 1);
            for y in y0..=y1 {
                let row = y * cw;
                for x in x0..=x1 {
                    fg_pin[row + x] = 2;
                }
            }
        }
    }

    let outer_r = (cw.max(ch) / 6).clamp(10, 24);
    let dilated = dilate_box(orig, cw, ch, outer_r);
    let has_before = neighbors.iter().any(|x| x.1);
    let has_after = neighbors.iter().any(|x| !x.1);
    let two_sided = has_before && has_after;

    // --- Pass A: Disocclusion-guarded temporal missing-part recovery (0 -> 1) ---
    let mut added_flag = vec![0u8; cn];
    for cy in 1..(ch - 1) {
        let row = cy * cw;
        let py = cy as f32;
        for cx in 1..(cw - 1) {
            let idx = row + cx;
            if orig[idx] != 0 || (dilated[idx] == 0 && fg_pin[idx] == 0) {
                continue;
            }
            let pin = fg_pin[idx] != 0;
            let c_t = cf.rgb[idx];
            let lo = if cf.has_color_model {
                cf.log_odds[color_bin(c_t)]
            } else {
                0.0
            };
            if !pin && lo < -0.50 {
                continue;
            }

            let px = cx as f32;
            // Ultra-fast mask-presence prefilter: require the EXACT warped center
            // (no +/-1 dilation) to land inside neighbor foreground on >= 2 frames
            // so smooth silhouettes never bloat outward by 1 coarse cell.
            let mut raw_fg_hits = 0u8;
            for &(k, _, wfg, _) in &neighbors {
                if wfg.valid {
                    let (qx, qy) = wfg.apply(px, py);
                    let ck = coarse[k].as_ref().unwrap();
                    let ix = qx.round() as isize;
                    let iy = qy.round() as isize;
                    if ix >= 0
                        && iy >= 0
                        && ix < ck.cw as isize
                        && iy < ck.ch as isize
                        && ck.mask[iy as usize * ck.cw + ix as usize] != 0
                    {
                        raw_fg_hits += 1;
                    }
                }
            }
            if raw_fg_hits < 2 {
                continue;
            }

            let mut fg_before = 0u8;
            let mut fg_after = 0u8;
            let mut bg_votes = 0u8;
            let mut disocc_votes = 0u8;

            for &(k, is_before, wfg, wbg) in &neighbors {
                let ck = coarse[k].as_ref().unwrap();
                let (fg_hit, fg_d) = if wfg.valid {
                    let (qx, qy) = wfg.apply(px, py);
                    let ix = qx.round() as isize;
                    let iy = qy.round() as isize;
                    if ix >= 0
                        && iy >= 0
                        && ix < ck.cw as isize
                        && iy < ck.ch as isize
                        && ck.mask[iy as usize * ck.cw + ix as usize] != 0
                    {
                        match_cross(ck, qx, qy, c_t, true)
                    } else {
                        (false, u16::MAX)
                    }
                } else {
                    (false, u16::MAX)
                };

                // Disocclusion check via W_bg when FG and BG motions separate.
                let mut explained_by_bg = false;
                if wbg.valid {
                    let (bx, by) = wbg.apply(px, py);
                    let sep2 = if wfg.valid {
                        let (fx, fy) = wfg.apply(px, py);
                        (bx - fx) * (bx - fx) + (by - fy) * (by - fy)
                    } else {
                        100.0
                    };
                    if sep2 >= 0.64 {
                        let (bg_hit, bd) = match_cross(ck, bx, by, c_t, false);
                        if bg_hit && bd <= 20 && bd <= fg_d.saturating_add(4) {
                            explained_by_bg = true;
                            disocc_votes += 1;
                        }
                    }
                }
                if explained_by_bg {
                    bg_votes += 1;
                    continue;
                }

                if fg_hit && fg_d <= 24 {
                    if is_before {
                        fg_before += 1;
                    } else {
                        fg_after += 1;
                    }
                    continue;
                }

                if wfg.valid {
                    let (qx, qy) = wfg.apply(px, py);
                    let (bg_hit, bd) = match_cross(ck, qx, qy, c_t, false);
                    if bg_hit && bd <= 20 {
                        bg_votes += 1;
                    }
                }
            }

            let fg_votes = fg_before + fg_after;
            if disocc_votes >= 2 || fg_votes < 2 {
                continue;
            }
            let pass = if pin {
                fg_votes >= 2 && bg_votes == 0
            } else if two_sided {
                (fg_before >= 1 && fg_after >= 1 && bg_votes == 0)
                    || (fg_before >= 1 && fg_after >= 1 && fg_votes >= 3 && bg_votes <= 1)
            } else {
                fg_votes >= 2 && bg_votes == 0 && lo > -0.15
            };
            if pass {
                added_flag[idx] = 1;
            }
        }
    }

    // Retain only recovered pixels 4-connected to original mask (or pinned by ConfirmedFg).
    let mut keep_add = vec![0u8; cn];
    let mut queue: Vec<usize> = Vec::new();
    for cy in 1..(ch - 1) {
        let row = cy * cw;
        for cx in 1..(cw - 1) {
            let idx = row + cx;
            if added_flag[idx] == 0 {
                continue;
            }
            let touches = orig[idx - 1] != 0
                || orig[idx + 1] != 0
                || orig[idx - cw] != 0
                || orig[idx + cw] != 0;
            if touches || fg_pin[idx] != 0 {
                keep_add[idx] = 1;
                queue.push(idx);
            }
        }
    }
    let mut qhead = 0usize;
    while qhead < queue.len() {
        let cur = queue[qhead];
        qhead += 1;
        let cx = cur % cw;
        let cy = cur / cw;
        for &(dx, dy) in &[(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx >= 1 && nx < (cw as isize - 1) && ny >= 1 && ny < (ch as isize - 1) {
                let ni = ny as usize * cw + nx as usize;
                if added_flag[ni] != 0 && keep_add[ni] == 0 {
                    keep_add[ni] = 1;
                    queue.push(ni);
                }
            }
        }
    }
    for i in 0..cn {
        if keep_add[i] != 0 {
            refined[i] = 1;
        }
    }

    // --- Pass B1: Fast disagreement-prefiltered transient background-bleed pruning ---
    // Never prunes a pixel that is inside neighbor masks under W_fg (protects 3D object
    // shoulders/toes/rims with perspective foreshortening from false W_bg erosion).
    let mut removed = vec![0u8; cn];
    for cy in 1..(ch - 1) {
        let row = cy * cw;
        let py = cy as f32;
        for cx in 1..(cw - 1) {
            let idx = row + cx;
            if orig[idx] == 0 || fg_pin[idx] != 0 {
                continue;
            }
            let px = cx as f32;

            // Ultra-fast prefilter: if >= 2 neighbors contain foreground near W_fg(p),
            // this pixel is temporally stable foreground — skip immediately!
            let mut fg_present = 0u8;
            for &(k, _, wfg, _) in &neighbors {
                if wfg.valid {
                    let (fx, fy) = wfg.apply(px, py);
                    if has_mask_3x3(coarse[k].as_ref().unwrap(), fx, fy, true) {
                        fg_present += 1;
                        if fg_present >= 2 {
                            break;
                        }
                    }
                }
            }
            if fg_present >= 2 {
                continue;
            }

            // Do not prune distinctive foreground-colored features (e.g., thin bright rim
            // or logo whose color does not occur in exterior background).
            let c_t = cf.rgb[idx];
            let bin = color_bin(c_t);
            let lo = if cf.has_color_model {
                cf.log_odds[bin]
            } else {
                -0.25
            };
            if cf.has_color_model && (lo > -0.25 || cf.bg_prob[bin] < 0.0025) {
                continue;
            }

            let mut bg_before = 0u8;
            let mut bg_after = 0u8;
            let mut fg_votes = 0u8;

            for &(k, is_before, wfg, wbg) in &neighbors {
                let ck = coarse[k].as_ref().unwrap();
                if wfg.valid {
                    let (fx, fy) = wfg.apply(px, py);
                    let (fg_hit, fg_d) = match_cross(ck, fx, fy, c_t, true);
                    if fg_hit && fg_d <= 24 {
                        fg_votes += 1;
                        continue;
                    }
                }
                let mut bg_confirmed = false;
                if wbg.valid {
                    let (bx, by) = wbg.apply(px, py);
                    let (bg_hit, bd) = match_cross(ck, bx, by, c_t, false);
                    if bg_hit && bd <= 20 {
                        bg_confirmed = true;
                    }
                }
                if !bg_confirmed && wfg.valid {
                    let (fx, fy) = wfg.apply(px, py);
                    let (bg_hit, bd) = match_cross(ck, fx, fy, c_t, false);
                    if bg_hit && bd <= 20 {
                        bg_confirmed = true;
                    }
                }
                if bg_confirmed {
                    if is_before {
                        bg_before += 1;
                    } else {
                        bg_after += 1;
                    }
                }
            }

            let bg_votes = bg_before + bg_after;
            let trim_ok = if two_sided {
                (bg_before >= 1 && bg_after >= 1 && bg_votes >= 2 && fg_votes == 0)
                    || (bg_before >= 1 && bg_after >= 1 && bg_votes >= 3 && fg_votes <= 1)
            } else {
                bg_votes >= 2 && fg_votes == 0 && lo < -0.10
            };
            if trim_ok {
                removed[idx] = 1;
            }
        }
    }

    // --- Pass B2: ConfirmedBg track-seeded edge-stopped peel ---
    // Peels attached background clutter & bridged background wedges containing ConfirmedBg
    // tracks (temporally outside in majority of frames OR moving strictly with W_bg +
    // exterior-background color).
    let orig_area = orig.iter().filter(|&&v| v != 0).count();
    if orig_area >= 30 && !bg_track_pts[f].is_empty() {
        let mut peel_visited = vec![0u8; cn];
        let mut peel_queue: Vec<(usize, [u8; 3])> = Vec::new();
        for &(bx, by) in &bg_track_pts[f] {
            if bx < 1 || bx + 1 >= cw || by < 1 || by + 1 >= ch {
                continue;
            }
            let idx = by * cw + bx;
            if refined[idx] == 0 || fg_pin[idx] != 0 || peel_visited[idx] != 0 {
                continue;
            }
            let seed_c = cf.rgb[idx];
            let sbin = color_bin(seed_c);
            if cf.has_color_model && (cf.log_odds[sbin] > -0.30 || cf.bg_prob[sbin] < 0.0025) {
                continue;
            }
            peel_visited[idx] = 1;
            peel_queue.push((idx, seed_c));
        }

        let mut peeled = Vec::new();
        let max_peel = (orig_area * 42) / 100;
        let mut head = 0usize;
        while head < peel_queue.len() && peeled.len() < max_peel {
            let (cur, seed_c) = peel_queue[head];
            head += 1;
            peeled.push(cur);
            let cur_c = cf.rgb[cur];
            let cx = cur % cw;
            let cy = cur / cw;
            for &(dx, dy) in &[(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx < 1 || nx >= cw as isize - 1 || ny < 1 || ny >= ch as isize - 1 {
                    continue;
                }
                let ni = ny as usize * cw + nx as usize;
                if refined[ni] == 0 || peel_visited[ni] != 0 || fg_pin[ni] != 0 {
                    continue;
                }
                let nc = cf.rgb[ni];
                let nbin = color_bin(nc);
                let nlo = if cf.has_color_model {
                    cf.log_odds[nbin]
                } else {
                    -0.4
                };
                if cf.has_color_model && (nlo > -0.25 || cf.bg_prob[nbin] < 0.0020) {
                    continue;
                }
                // Allow slightly wider edge tolerance inside strongly exterior-background
                // textured regions (e.g., checkerboards / woven fabric / printed shelf cards),
                // while staying razor-tight wherever appearance is ambiguous.
                let (step_lim, seed_lim) = if nlo < -0.50 { (34, 44) } else { (14, 22) };
                if color_diff(cur_c, nc) > step_lim || color_diff(seed_c, nc) > seed_lim {
                    continue;
                }
                peel_visited[ni] = 1;
                peel_queue.push((ni, seed_c));
            }
        }
        if !peeled.is_empty() && peeled.len() < max_peel {
            for idx in peeled {
                removed[idx] = 1;
            }
        }
    }

    // Apply removals with strict area guard (never shrink below 52% of original area).
    let mut rem_count = 0usize;
    for i in 0..cn {
        if removed[i] != 0 && fg_pin[i] != 2 {
            rem_count += 1;
        }
    }
    if rem_count * 100 <= orig_area.max(1) * 48 {
        for i in 0..cn {
            if removed[i] != 0 && fg_pin[i] != 2 {
                refined[i] = 0;
            }
        }
    }

    // Clean up detached background-colored confetti islands while preserving
    // distinctive foreground-colored parts (e.g., thin separated rim arcs) that
    // already existed in the original mask.
    let mut comp_id = vec![0u32; cn];
    let mut comp_sizes: Vec<usize> = vec![0];
    let mut comp_has_tap: Vec<bool> = vec![false];
    let mut comp_fg_color: Vec<usize> = vec![0];
    let mut next_id = 1u32;
    let mut bfs = Vec::new();
    for start in 0..cn {
        if refined[start] == 0 || comp_id[start] != 0 {
            continue;
        }
        let id = next_id;
        next_id += 1;
        comp_sizes.push(0);
        comp_has_tap.push(false);
        comp_fg_color.push(0);
        comp_id[start] = id;
        bfs.clear();
        bfs.push(start);
        let mut h = 0usize;
        while h < bfs.len() {
            let cur = bfs[h];
            h += 1;
            comp_sizes[id as usize] += 1;
            if cf.has_color_model {
                let b = color_bin(cf.rgb[cur]);
                if cf.bg_prob[b] < 0.0020 || cf.log_odds[b] > 0.15 {
                    comp_fg_color[id as usize] += 1;
                }
            }
            if tap_c == Some((cur % cw, cur / cw)) {
                comp_has_tap[id as usize] = true;
            }
            let cx = cur % cw;
            let cy = cur / cw;
            for &(dx, dy) in &[(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx >= 0 && nx < cw as isize && ny >= 0 && ny < ch as isize {
                    let ni = ny as usize * cw + nx as usize;
                    if refined[ni] != 0 && comp_id[ni] == 0 {
                        comp_id[ni] = id;
                        bfs.push(ni);
                    }
                }
            }
        }
    }
    if next_id > 2 {
        let primary = (1..next_id as usize)
            .max_by_key(|&id| (comp_has_tap[id], comp_sizes[id]))
            .unwrap_or(1);
        for i in 0..cn {
            let id = comp_id[i] as usize;
            if id == 0 || id == primary || comp_has_tap[id] {
                continue;
            }
            let distinct_fg =
                comp_sizes[id] >= 4 && comp_fg_color[id] * 2 >= comp_sizes[id] && orig[i] != 0;
            let substantial = comp_sizes[id] * 8 >= comp_sizes[primary] && orig[i] != 0;
            if !distinct_fg && !substantial {
                refined[i] = 0;
            }
        }
    }

    // Light 3x3 speckle cleanup ONLY on changed coarse cells (removes isolated 1-cell specks).
    let mut smooth_edits: Vec<(usize, u8)> = Vec::new();
    for cy in 1..(ch - 1) {
        let row = cy * cw;
        for cx in 1..(cw - 1) {
            let i = row + cx;
            if refined[i] == orig[i] {
                continue;
            }
            let fg_n = refined[i - 1] + refined[i + 1] + refined[i - cw] + refined[i + cw];
            if refined[i] != 0 && fg_n <= 1 && fg_pin[i] != 2 {
                smooth_edits.push((i, 0));
            } else if refined[i] == 0 && fg_n >= 3 {
                smooth_edits.push((i, 1));
            }
        }
    }
    for (i, v) in smooth_edits {
        refined[i] = v;
    }

    // Hard safeguard: never turn a non-empty frame empty.
    if !refined.iter().any(|&v| v != 0) {
        refined.copy_from_slice(orig);
    }

    Some(refined)
}
