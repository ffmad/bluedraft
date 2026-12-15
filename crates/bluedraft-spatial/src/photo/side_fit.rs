//! Multi-view orthographic/weak-perspective side-profile registration and fusion.
//!
//! Aligns a side binary mask (`>= 128` foreground) vertically to the front binary mask's
//! tight bounding box (`0..rows` from top to bottom), automatically infers the relative
//! front-to-side vertical scale while resisting mask speckles and thin tip outliers,
//! preserves row-by-row front/back asymmetry in units of FRONT WIDTH, and rejects
//! incompatible masks via `Err(...)` so single-view callers can fall back safely.
//!
//! Orientation convention:
//! By default (`fit`), follows BlueDraft's canonical right-side (`+90 deg` / `SideFacing::Left`)
//! profile convention where the LEFT edge of `side` (`min_x`) faces the front camera (`+Z`)
//! and the RIGHT edge (`max_x`) is the rear (`-Z`). Call `fit_with_facing(..., true)` when
//! the subject's front faces the RIGHT edge (`max_x`) of `side`.

use anyhow::{bail, ensure, Result};
use image::GrayImage;
use std::collections::VecDeque;

const FG_THRESH: u8 = 128;

/// Registered side-view depth envelope aligned to the front silhouette's tight vertical bbox.
#[derive(Debug, Clone)]
pub(super) struct Profile {
    /// Per-row `[back_z, front_z]` in units of FRONT WIDTH, centered at object mid-depth
    /// (`0.5 * (min_back_z + max_front_z) == 0.0`, `front_z >= back_z`, larger `z` faces camera).
    /// `None` on rows with no foreground support.
    pub bounds: Vec<Option<[f32; 2]>>,
    /// Registration confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Concise human-readable diagnostic summary.
    pub note: String,
}

#[derive(Debug, Clone)]
struct CleanedMask {
    w: usize,
    h: usize,
    bits: Vec<bool>,
    /// Raw foreground bbox `[l, t, r, b]` (exclusive `r, b`) matching `volume::bounds`.
    raw_bbox: [usize; 4],
    /// Denoised primary-subject bbox `[l, t, r, b]` (exclusive `r, b`).
    core_bbox: [usize; 4],
    /// Tip-trimmed vertical body span `[t_body, b_body]` inside `core_bbox`.
    body_y: [usize; 2],
    /// Robust horizontal core width (98th percentile row span inside `core_bbox`, or bbox width).
    core_width: f32,
    primary_fraction: f32,
    top_clipped: bool,
    bottom_clipped: bool,
    speckle_pixels_removed: usize,
}

#[derive(Debug, Clone, Copy)]
struct RowSpan {
    min_x: f32,
    max_x: f32,
}

fn clean_mask(mask: &GrayImage, label: &str) -> Result<CleanedMask> {
    let w = mask.width() as usize;
    let h = mask.height() as usize;
    ensure!(w >= 8 && h >= 8, "{label} mask is too small ({w}x{h})");

    let raw = mask.as_raw();
    let total_px = w * h;
    let mut raw_fg = vec![false; total_px];
    let mut raw_pixels = 0usize;
    let (mut rl, mut rt, mut rr, mut rb) = (w, h, 0usize, 0usize);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if raw[row + x] >= FG_THRESH {
                raw_fg[row + x] = true;
                raw_pixels += 1;
                rl = rl.min(x);
                rr = rr.max(x + 1);
                rt = rt.min(y);
                rb = rb.max(y + 1);
            }
        }
    }
    ensure!(
        raw_pixels >= 64 && rr > rl + 7 && rb > rt + 7,
        "{label} mask has insufficient foreground ({raw_pixels} px)"
    );
    let fg_ratio = raw_pixels as f32 / total_px as f32;
    ensure!(
        fg_ratio <= 0.94,
        "{label} mask fills {:.0}% of frame (unsegmented background)",
        fg_ratio * 100.0
    );

    // 4-connected component labeling to isolate the subject from floating speckles/mask debris.
    let mut comp_id = vec![u32::MAX; total_px];
    let mut comps: Vec<(usize, [usize; 4])> = Vec::new(); // (area, [l, t, r, b])
    let mut q = VecDeque::new();
    for start in 0..total_px {
        if !raw_fg[start] || comp_id[start] != u32::MAX {
            continue;
        }
        let cid = comps.len() as u32;
        comp_id[start] = cid;
        q.push_back(start);
        let mut area = 0usize;
        let (mut cl, mut ct, mut cr, mut cb) = (w, h, 0usize, 0usize);
        while let Some(i) = q.pop_front() {
            let x = i % w;
            let y = i / w;
            area += 1;
            cl = cl.min(x);
            cr = cr.max(x + 1);
            ct = ct.min(y);
            cb = cb.max(y + 1);
            if x > 0 && raw_fg[i - 1] && comp_id[i - 1] == u32::MAX {
                comp_id[i - 1] = cid;
                q.push_back(i - 1);
            }
            if x + 1 < w && raw_fg[i + 1] && comp_id[i + 1] == u32::MAX {
                comp_id[i + 1] = cid;
                q.push_back(i + 1);
            }
            if y > 0 && raw_fg[i - w] && comp_id[i - w] == u32::MAX {
                comp_id[i - w] = cid;
                q.push_back(i - w);
            }
            if y + 1 < h && raw_fg[i + w] && comp_id[i + w] == u32::MAX {
                comp_id[i + w] = cid;
                q.push_back(i + w);
            }
        }
        comps.push((area, [cl, ct, cr, cb]));
    }

    let (primary_idx, &(primary_area, primary_box)) = comps
        .iter()
        .enumerate()
        .max_by_key(|(_, (area, _))| *area)
        .ok_or_else(|| anyhow::anyhow!("{label} mask has no foreground components"))?;
    let primary_fraction = primary_area as f32 / raw_pixels as f32;
    ensure!(
        primary_area >= 64 && (primary_fraction >= 0.45 || comps.len() <= 8),
        "{label} mask is excessively fragmented ({} components, primary {:.0}%)",
        comps.len(),
        primary_fraction * 100.0
    );

    let ph = (primary_box[3] - primary_box[1]) as f32;
    let pw = (primary_box[2] - primary_box[0]) as f32;
    let margin = (ph.max(pw) * 0.14).max(6.0);
    let mut keep_comp = vec![false; comps.len()];
    keep_comp[primary_idx] = true;
    for (cid, &(area, cbox)) in comps.iter().enumerate() {
        if cid == primary_idx {
            continue;
        }
        // Retain legitimate nearby sub-parts (>= 6% of primary area and within margin);
        // drop detached noise specks / stray dots.
        if area * 100 < primary_area * 6 || area < 24 {
            continue;
        }
        let dx = if cbox[2] < primary_box[0] {
            (primary_box[0] - cbox[2]) as f32
        } else if cbox[0] > primary_box[2] {
            (cbox[0] - primary_box[2]) as f32
        } else {
            0.0
        };
        let dy = if cbox[3] < primary_box[1] {
            (primary_box[1] - cbox[3]) as f32
        } else if cbox[1] > primary_box[3] {
            (cbox[1] - primary_box[3]) as f32
        } else {
            0.0
        };
        if (dx * dx + dy * dy).sqrt() <= margin {
            keep_comp[cid] = true;
        }
    }

    let mut bits = vec![false; total_px];
    let mut kept_pixels = 0usize;
    let (mut kl, mut kt, mut kr, mut kb) = (w, h, 0usize, 0usize);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let cid = comp_id[row + x];
            if cid != u32::MAX && keep_comp[cid as usize] {
                bits[row + x] = true;
                kept_pixels += 1;
                kl = kl.min(x);
                kr = kr.max(x + 1);
                kt = kt.min(y);
                kb = kb.max(y + 1);
            }
        }
    }
    ensure!(
        kept_pixels >= 64 && kr > kl + 7 && kb > kt + 7,
        "{label} denoised subject is too small ({kept_pixels} px)"
    );

    // Compute per-row pixel counts inside core bbox to identify thin tip outliers and border clipping.
    let core_h = kb - kt;
    let core_w_bbox = (kr - kl) as f32;
    let mut row_counts = vec![0usize; core_h];
    let mut row_widths = Vec::with_capacity(core_h);
    for (dy, rc) in row_counts.iter_mut().enumerate() {
        let y = kt + dy;
        let row = y * w;
        let (mut min_x, mut max_x) = (w, 0usize);
        for x in kl..kr {
            if bits[row + x] {
                *rc += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x + 1);
            }
        }
        if *rc > 0 {
            row_widths.push((max_x - min_x) as f32);
        }
    }
    row_widths.sort_by(f32::total_cmp);
    let w_med = row_widths
        .get(row_widths.len() / 2)
        .copied()
        .unwrap_or(core_w_bbox)
        .max(1.0);
    let core_width = row_widths
        .get((row_widths.len() * 98) / 100)
        .copied()
        .unwrap_or(core_w_bbox)
        .max(w_med);

    // Detect thin tip tails at the extreme top/bottom (e.g., 1-3px antenna/mask hair < 8% of median width
    // containing < 0.8% cumulative area). Preserve them in `bits`, but anchor body scale to `[t_body, b_body]`.
    let tip_px_thresh = (w_med * 0.08).max(2.5);
    let tip_area_budget = ((kept_pixels as f32) * 0.008).max(4.0) as usize;
    let mut t_body = kt;
    let mut acc = 0usize;
    for (dy, &cnt) in row_counts.iter().enumerate() {
        if (cnt as f32) <= tip_px_thresh && acc + cnt <= tip_area_budget && dy * 4 < core_h {
            acc += cnt;
            t_body = kt + dy + 1;
        } else {
            break;
        }
    }
    let mut b_body = kb;
    acc = 0;
    for (rev_dy, &cnt) in row_counts.iter().rev().enumerate() {
        if (cnt as f32) <= tip_px_thresh && acc + cnt <= tip_area_budget && rev_dy * 4 < core_h {
            acc += cnt;
            b_body = kb.saturating_sub(rev_dy + 1);
        } else {
            break;
        }
    }
    if b_body <= t_body + 6 {
        t_body = kt;
        b_body = kb;
    }

    // Border clipping detection: check if a substantial top or bottom horizontal edge hits image boundary.
    let top_edge_px = (kl..kr).filter(|&x| bits[x]).count() as f32;
    let bot_edge_px = (kl..kr).filter(|&x| bits[(h - 1) * w + x]).count() as f32;
    let top_clipped = kt == 0 && top_edge_px >= w_med * 0.35;
    let bottom_clipped = kb == h && bot_edge_px >= w_med * 0.35;

    Ok(CleanedMask {
        w,
        h,
        bits,
        raw_bbox: [rl, rt, rr, rb],
        core_bbox: [kl, kt, kr, kb],
        body_y: [t_body, b_body],
        core_width,
        primary_fraction,
        top_clipped,
        bottom_clipped,
        speckle_pixels_removed: raw_pixels.saturating_sub(kept_pixels),
    })
}

/// Extract denoised horizontal `[min_x, max_x]` span for a single mask row `y`.
/// Drops isolated tiny 1-2px horizontal outlier dots separated by a wide gap from the main span.
fn row_span(m: &CleanedMask, y: usize) -> Option<RowSpan> {
    if y >= m.h {
        return None;
    }
    let row = y * m.w;
    let mut segs: Vec<(usize, usize)> = Vec::new();
    let mut x = m.core_bbox[0];
    let x_end = m.core_bbox[2];
    while x < x_end {
        if !m.bits[row + x] {
            x += 1;
            continue;
        }
        let s = x;
        while x < x_end && m.bits[row + x] {
            x += 1;
        }
        segs.push((s, x));
    }
    if segs.is_empty() {
        return None;
    }
    if segs.len() == 1 {
        return Some(RowSpan {
            min_x: segs[0].0 as f32,
            max_x: segs[0].1 as f32,
        });
    }
    let main_len = segs.iter().map(|&(a, b)| b - a).max().unwrap_or(0);
    let max_gap_for_tiny = ((m.core_width * 0.08).max(4.0)) as usize;
    let mut kept_min = usize::MAX;
    let mut kept_max = 0usize;
    // Find main segment bounds to check gap for tiny 1-2px specks.
    let &(ma, mb) = segs.iter().max_by_key(|&&(a, b)| b - a).unwrap();
    for &(a, b) in &segs {
        let len = b - a;
        let is_tiny = len <= 2 && len * 10 < main_len;
        let gap = if b < ma {
            ma - b
        } else if a > mb {
            a - mb
        } else {
            0
        };
        if is_tiny && gap > max_gap_for_tiny {
            continue;
        }
        kept_min = kept_min.min(a);
        kept_max = kept_max.max(b);
    }
    if kept_min < kept_max {
        Some(RowSpan {
            min_x: kept_min as f32,
            max_x: kept_max as f32,
        })
    } else {
        Some(RowSpan {
            min_x: ma as f32,
            max_x: mb as f32,
        })
    }
}

/// Build resampled normalized 1D silhouette occupancy & width-derivative signatures over `n` bins
/// spanning `[y0, y1)`.
fn vertical_signature(m: &CleanedMask, y0: f32, y1: f32, n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut occ = vec![0.0f32; n];
    let mut width = vec![0.0f32; n];
    let inv_w = 1.0 / m.core_width.max(1.0);
    for i in 0..n {
        let frac = (i as f32 + 0.5) / n as f32;
        let yf = y0 + frac * (y1 - y0);
        let yi = yf.floor() as isize;
        if yi < 0 || yi >= m.h as isize {
            continue;
        }
        if let Some(sp) = row_span(m, yi as usize) {
            occ[i] = 1.0;
            width[i] = ((sp.max_x - sp.min_x) * inv_w).clamp(0.0, 1.5);
        }
    }
    // Light 3-tap smooth on width before computing vertical derivative `|dw/dy|`.
    let mut ws = width.clone();
    for i in 1..(n.saturating_sub(1)) {
        ws[i] = 0.25 * width[i - 1] + 0.5 * width[i] + 0.25 * width[i + 1];
    }
    let mut grad = vec![0.0f32; n];
    for i in 1..(n.saturating_sub(1)) {
        grad[i] = (ws[i + 1] - ws[i - 1]).abs();
    }
    (occ, ws, grad)
}

#[derive(Debug, Clone, Copy)]
struct VerticalRegistration {
    /// Mapping `y_side = s_center + (y_front - f_center) / scale_side_to_front + dy_side_px`.
    /// Equivalently `1 side_px == scale_side_to_front front_px`.
    scale_side_to_front: f32,
    s_center: f32,
    f_center: f32,
    dy_side_px: f32,
    occ_iou: f32,
    scale_mult: f32,
    dy_frac: f32,
}

fn register_vertical(front: &CleanedMask, side: &CleanedMask) -> VerticalRegistration {
    let f_top = front.body_y[0] as f32;
    let f_bot = front.body_y[1] as f32;
    let s_top = side.body_y[0] as f32;
    let s_bot = side.body_y[1] as f32;
    let fh = (f_bot - f_top).max(1.0);
    let sh = (s_bot - s_top).max(1.0);
    let f_center = 0.5 * (f_top + f_bot);
    let s_center = 0.5 * (s_top + s_bot);
    let base_scale = fh / sh; // front_px per side_px

    // Evaluate over a padded vertical window `[-0.12, 1.12]` of `front`'s body height so
    // overhangs above top or below bottom are explicitly penalized in `occ_iou`.
    let n_bins = 72usize;
    let pad = fh * 0.12;
    let (f_occ, _f_w, f_grad) = vertical_signature(front, f_top - pad, f_bot + pad, n_bins);
    let f_grad_norm = f_grad.iter().map(|v| v * v).sum::<f32>().sqrt();

    let mut best = VerticalRegistration {
        scale_side_to_front: base_scale,
        s_center,
        f_center,
        dy_side_px: 0.0,
        occ_iou: 0.0,
        scale_mult: 1.0,
        dy_frac: 0.0,
    };
    let mut best_obj = f32::NEG_INFINITY;

    // Coarse-to-fine deterministic search over `(scale_mult, dy_frac)`.
    // Regularization gently favors exact `(1.0, 0.0)` when profiles are flat/symmetric.
    let score_candidate = |scale_mult: f32, dy_frac: f32| -> (f32, VerticalRegistration) {
        let scale = base_scale * scale_mult;
        let dy_side_px = dy_frac * sh;
        let sy0 = s_center + ((f_top - pad) - f_center) / scale + dy_side_px;
        let sy1 = s_center + ((f_bot + pad) - f_center) / scale + dy_side_px;
        let (s_occ, _s_w, s_grad) = vertical_signature(side, sy0, sy1, n_bins);

        let mut inter = 0.0f32;
        let mut union = 0.0f32;
        let mut dot = 0.0f32;
        let mut s_g2 = 0.0f32;
        for i in 0..n_bins {
            let fo = f_occ[i] > 0.5;
            let so = s_occ[i] > 0.5;
            if fo && so {
                inter += 1.0;
            }
            if fo || so {
                union += 1.0;
            }
            dot += f_grad[i] * s_grad[i];
            s_g2 += s_grad[i] * s_grad[i];
        }
        let occ_iou = if union > 0.0 { inter / union } else { 0.0 };
        let grad_corr = if f_grad_norm > 1e-4 && s_g2.sqrt() > 1e-4 {
            (dot / (f_grad_norm * s_g2.sqrt())).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let prior = -0.35 * ((scale_mult - 1.0) / 0.12).powi(2) - 0.30 * (dy_frac / 0.08).powi(2);
        let obj = occ_iou + 0.12 * grad_corr + prior;
        (
            obj,
            VerticalRegistration {
                scale_side_to_front: scale,
                s_center,
                f_center,
                dy_side_px,
                occ_iou,
                scale_mult,
                dy_frac,
            },
        )
    };

    for si in -8..=8 {
        let sm = 1.0 + si as f32 * 0.015;
        for di in -8..=8 {
            let df = di as f32 * 0.010;
            let (obj, cand) = score_candidate(sm, df);
            if obj > best_obj {
                best_obj = obj;
                best = cand;
            }
        }
    }
    // Fine polish around coarse optimum.
    let sm0 = best.scale_mult;
    let df0 = best.dy_frac;
    for si in -3..=3 {
        let sm = (sm0 + si as f32 * 0.004).clamp(0.85, 1.15);
        for di in -3..=3 {
            let df = (df0 + di as f32 * 0.003).clamp(-0.10, 0.10);
            let (obj, cand) = score_candidate(sm, df);
            if obj > best_obj {
                best_obj = obj;
                best = cand;
            }
        }
    }

    best
}

/// Edge-preserving median-3 + light bilateral smoothing along valid contiguous runs so 1px
/// segmentation jitter is removed without washing out crisp mechanical steps or asymmetry.
fn smooth_profile_edge_preserving(bounds: &mut [Option<[f32; 2]>]) {
    let n = bounds.len();
    if n < 3 {
        return;
    }
    // Pass 1: 3-point median on each bound independently (kills 1px spikes, keeps exact step edges).
    let src = bounds.to_vec();
    for i in 1..(n - 1) {
        if let (Some(a), Some(b), Some(c)) = (src[i - 1], src[i], src[i + 1]) {
            let med = |x: f32, y: f32, z: f32| {
                let mut arr = [x, y, z];
                arr.sort_by(f32::total_cmp);
                arr[1]
            };
            let lo = med(a[0], b[0], c[0]);
            let hi = med(a[1], b[1], c[1]);
            bounds[i] = Some([lo.min(hi), lo.max(hi)]);
        }
    }
    // Pass 2: Light edge-preserving bilateral smooth (sigma_val = 0.025 front-width units).
    let src2 = bounds.to_vec();
    let sigma = 0.025f32;
    let inv_2s2 = 0.5 / (sigma * sigma);
    for i in 1..(n - 1) {
        let Some(cur) = src2[i] else {
            continue;
        };
        let mut out = [0.0f32; 2];
        for ch in 0..2 {
            let mut w_sum = 1.0f32;
            let mut v_sum = cur[ch];
            for nb in [src2[i - 1], src2[i + 1]].into_iter().flatten() {
                let diff = nb[ch] - cur[ch];
                let w = 0.45 * (-diff * diff * inv_2s2).exp();
                w_sum += w;
                v_sum += w * nb[ch];
            }
            out[ch] = v_sum / w_sum;
        }
        bounds[i] = Some([out[0].min(out[1]), out[0].max(out[1])]);
    }
}

/// Fit an asymmetric per-row `[back_z, front_z]` side profile aligned to `front`'s tight bbox
/// (`0..rows` top to bottom) in units of FRONT WIDTH, using BlueDraft's canonical right-side
/// (`+90 deg` / front facing LEFT edge of `side`) orientation.
pub(super) fn fit(front: &GrayImage, side: &GrayImage, rows: usize) -> Result<Profile> {
    fit_with_facing(front, side, rows, false)
}

/// Same as `fit`, with explicit control over whether the front of the subject faces the
/// RIGHT edge of `side` (`front_faces_right = true`, i.e., `-90 deg` / left-side photo) or
/// the LEFT edge of `side` (`front_faces_right = false`, i.e., `+90 deg` / right-side photo).
#[allow(dead_code)]
pub(super) fn fit_with_facing(
    front: &GrayImage,
    side: &GrayImage,
    rows: usize,
    front_faces_right: bool,
) -> Result<Profile> {
    ensure!(
        (2..=16384).contains(&rows),
        "Invalid profile row count ({rows})"
    );

    let f = clean_mask(front, "front")?;
    let s = clean_mask(side, "side")?;

    // Reject severely mismatched border clipping (e.g. one photo cut off halfway across top/bottom
    // while the other captures the complete vertical height of the object).
    if f.top_clipped != s.top_clipped && (f.top_clipped || s.top_clipped) {
        bail!(
            "Incompatible vertical framing: {} mask is clipped at top border while the other is unclipped",
            if s.top_clipped { "side" } else { "front" }
        );
    }
    if f.bottom_clipped != s.bottom_clipped && (f.bottom_clipped || s.bottom_clipped) {
        bail!(
            "Incompatible vertical framing: {} mask is clipped at bottom border while the other is unclipped",
            if s.bottom_clipped { "side" } else { "front" }
        );
    }

    let reg = register_vertical(&f, &s);
    ensure!(
        reg.occ_iou >= 0.70,
        "Incompatible side silhouette: vertical row overlap IoU {:.2} is below 0.70",
        reg.occ_iou
    );

    // Map every output row `0..rows` across `front`'s exact raw tight bbox `[ft_raw..fb_raw)`.
    let [fl_raw, ft_raw, fr_raw, fb_raw] = f.raw_bbox;
    let front_width_px = (fr_raw - fl_raw) as f32;
    let front_height_px = (fb_raw - ft_raw) as f32;
    // Scale from 1 side pixel -> FRONT WIDTH units (`1.0 == front tight bbox width`).
    // Use denoised core front width if raw width was massively inflated by detached noise specks.
    let effective_front_w = if f.speckle_pixels_removed > 0 && front_width_px > f.core_width * 1.12
    {
        f.core_width
    } else {
        front_width_px
    };
    let side_px_to_fw = reg.scale_side_to_front / effective_front_w.max(1.0);

    // Sample `[back_z, front_z]` per row with sub-pixel vertical interpolation in `side`.
    let mut raw_bounds: Vec<Option<[f32; 2]>> = vec![None; rows];
    let mut front_active_rows = 0usize;
    let mut matched_rows = 0usize;

    for (r, slot) in raw_bounds.iter_mut().enumerate() {
        let t = r as f32 / (rows - 1) as f32;
        let yf = ft_raw as f32 + t * (front_height_px - 1.0).max(0.0);
        let yi = (yf.round() as usize).min(f.h - 1);

        // Check whether cleaned `front` has foreground on this row (or immediate ±1px neighbor for thin tips).
        let f_has = row_span(&f, yi).is_some()
            || (yi > 0 && row_span(&f, yi - 1).is_some() && yi + 1 < f.h && row_span(&f, yi + 1).is_some());
        if !f_has {
            continue;
        }
        front_active_rows += 1;

        let ys = reg.s_center + (yf - reg.f_center) / reg.scale_side_to_front + reg.dy_side_px;
        let y0 = ys.floor() as isize;
        let frac = ys - y0 as f32;
        let sp = match (
            (y0 >= 0 && y0 < s.h as isize).then(|| row_span(&s, y0 as usize)).flatten(),
            (y0 + 1 >= 0 && y0 + 1 < s.h as isize)
                .then(|| row_span(&s, (y0 + 1) as usize))
                .flatten(),
        ) {
            (Some(a), Some(b)) => Some(RowSpan {
                min_x: a.min_x * (1.0 - frac) + b.min_x * frac,
                max_x: a.max_x * (1.0 - frac) + b.max_x * frac,
            }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        if let Some(sp) = sp {
            matched_rows += 1;
            // Convert side image x coordinates into uncentered Z where larger Z faces camera.
            let (back_z, front_z) = if front_faces_right {
                (sp.min_x * side_px_to_fw, sp.max_x * side_px_to_fw)
            } else {
                // Canonical BlueDraft right-side (+90 deg): left (`min_x`) faces camera (`+Z`),
                // right (`max_x`) is rear (`-Z`).
                (-sp.max_x * side_px_to_fw, -sp.min_x * side_px_to_fw)
            };
            *slot = Some([back_z.min(front_z), back_z.max(front_z)]);
        }
    }

    ensure!(
        front_active_rows >= 2 && matched_rows >= 2,
        "No overlapping foreground rows between front and side silhouettes"
    );
    let row_match_ratio = matched_rows as f32 / front_active_rows as f32;
    ensure!(
        row_match_ratio >= 0.72,
        "Insufficient row coverage from side mask ({:.0}% of front rows matched)",
        row_match_ratio * 100.0
    );

    // Fill tiny boundary tip gaps (rows where front has a thin tip and side fell 1-2 rows short)
    // by conservative nearest-row taper rather than abrupt zero drop, ONLY for short tip gaps.
    let max_tip_fill = ((rows as f32) * 0.08).ceil() as usize;
    if let Some(first_valid) = raw_bounds.iter().position(|b| b.is_some()) {
        if first_valid > 0 && first_valid <= max_tip_fill {
            let anchor = raw_bounds[first_valid].unwrap();
            let mid = 0.5 * (anchor[0] + anchor[1]);
            let half = 0.5 * (anchor[1] - anchor[0]);
            for r in 0..first_valid {
                let yf = ft_raw as f32 + (r as f32 / (rows - 1) as f32) * (front_height_px - 1.0).max(0.0);
                if row_span(&f, (yf.round() as usize).min(f.h - 1)).is_some() {
                    let taper = ((r + 1) as f32 / (first_valid + 1) as f32).sqrt();
                    raw_bounds[r] = Some([mid - half * taper, mid + half * taper]);
                }
            }
        }
    }
    if let Some(last_valid) = raw_bounds.iter().rposition(|b| b.is_some()) {
        let gap = (rows - 1).saturating_sub(last_valid);
        if gap > 0 && gap <= max_tip_fill {
            let anchor = raw_bounds[last_valid].unwrap();
            let mid = 0.5 * (anchor[0] + anchor[1]);
            let half = 0.5 * (anchor[1] - anchor[0]);
            for r in (last_valid + 1)..rows {
                let yf = ft_raw as f32 + (r as f32 / (rows - 1) as f32) * (front_height_px - 1.0).max(0.0);
                if row_span(&f, (yf.round() as usize).min(f.h - 1)).is_some() {
                    let taper = ((rows - r) as f32 / (gap + 1) as f32).sqrt();
                    raw_bounds[r] = Some([mid - half * taper, mid + half * taper]);
                }
            }
        }
    }

    // Edge-preserving denoising along rows.
    smooth_profile_edge_preserving(&mut raw_bounds);

    // Center globally at object mid-depth: `0.5 * (min_back_z + max_front_z) == 0.0`.
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    let mut max_row_depth = 0.0f32;
    for b in raw_bounds.iter().flatten() {
        min_z = min_z.min(b[0]);
        max_z = max_z.max(b[1]);
        max_row_depth = max_row_depth.max(b[1] - b[0]);
    }
    let total_depth = max_z - min_z;
    ensure!(
        total_depth.is_finite() && (0.025..=4.5).contains(&total_depth),
        "Implausible inferred side depth ratio ({total_depth:.3} of front width); rejecting incompatible side view"
    );

    let mid_z = 0.5 * (min_z + max_z);
    let mut asym_accum = 0.0f32;
    let mut asym_count = 0usize;
    for b in raw_bounds.iter_mut().flatten() {
        b[0] -= mid_z;
        b[1] -= mid_z;
        if b[1] < b[0] {
            let m = 0.5 * (b[0] + b[1]);
            b[0] = m;
            b[1] = m;
        }
        asym_accum += (0.5 * (b[0] + b[1])).abs();
        asym_count += 1;
    }
    let mean_asymmetry = if asym_count > 0 {
        asym_accum / asym_count as f32
    } else {
        0.0
    };

    // Confidence score in [0, 1] reflecting alignment IoU, row match ratio, mask cleanliness, and warp stability.
    let warp_pen = ((reg.scale_mult - 1.0).abs() * 1.5 + reg.dy_frac.abs() * 2.0).clamp(0.0, 0.35);
    let clean_score = (f.primary_fraction.min(s.primary_fraction)).clamp(0.5, 1.0);
    let confidence = (0.50 * reg.occ_iou + 0.35 * row_match_ratio + 0.15 * clean_score - warp_pen)
        .clamp(0.05, 0.99);

    let mut notes = vec![
        format!("depth_ratio={total_depth:.3}"),
        format!("peak_row={max_row_depth:.3}"),
        format!("scale={:.3}x", reg.scale_mult),
        format!("dy={:+.1}%", reg.dy_frac * 100.0),
        format!("iou={:.2}", reg.occ_iou),
        format!("asym={mean_asymmetry:.3}"),
        format!(
            "facing={}",
            if front_faces_right { "right" } else { "left" }
        ),
    ];
    if f.speckle_pixels_removed > 0 || s.speckle_pixels_removed > 0 {
        notes.push(format!(
            "denoised_px=f:{}/s:{}",
            f.speckle_pixels_removed, s.speckle_pixels_removed
        ));
    }
    if f.body_y != [f.core_bbox[1], f.core_bbox[3]] || s.body_y != [s.core_bbox[1], s.core_bbox[3]]
    {
        notes.push("tip_trimmed_scale".to_owned());
    }

    Ok(Profile {
        bounds: raw_bounds,
        confidence,
        note: notes.join(" "),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn rect_mask(w: u32, h: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            Luma([if x >= x0 && x < x1 && y >= y0 && y < y1 { 255 } else { 0 }])
        })
    }

    #[test]
    fn exact_box_recovers_depth_and_centered_bounds_under_scale_and_offset() {
        // Front: width=100, height=160 (aspect 1.6)
        let front = rect_mask(200, 240, 50, 40, 150, 200);
        // Side at DIFFERENT scale (0.75x) and shifted vertically: width=30, height=120 -> true depth = 0.40 of front width!
        let side = rect_mask(200, 240, 90, 80, 120, 200);
        let prof = fit(&front, &side, 80).expect("compatible box");
        assert_eq!(prof.bounds.len(), 80);
        assert!(prof.confidence > 0.90, "low confidence: {}", prof.confidence);
        let mid = prof.bounds[40].expect("mid row");
        let depth = mid[1] - mid[0];
        assert!((depth - 0.40).abs() < 0.01, "expected depth 0.40, got {depth} ({})", prof.note);
        assert!((mid[0] + 0.20).abs() < 0.01 && (mid[1] - 0.20).abs() < 0.01, "expected centered [-0.2, +0.2], got {mid:?}");
    }

    #[test]
    fn preserves_measured_front_and_rear_asymmetry() {
        // Front: width=100, height=200 (y in 20..220)
        let front = rect_mask(160, 240, 30, 20, 130, 220);
        // Side (canonical +90 deg: LEFT x_min = +Z front, RIGHT x_max = -Z back):
        // Upper half (y in 20..120): front protrudes left to x=40, back at x=80 (span=40 -> 0.40)
        // Lower half (y in 120..220): front recessed at x=60, back protrudes right to x=100 (span=40 -> 0.40)
        // Global x range is [40..100] (total depth = 0.60, mid at x=70):
        //   Upper half -> z in [-0.10, +0.30] (front protrudes +Z!)
        //   Lower half -> z in [-0.30, +0.10] (back protrudes -Z!)
        let side = GrayImage::from_fn(160, 240, |x, y| {
            let on = (y >= 20 && y < 120 && x >= 40 && x < 80)
                || (y >= 120 && y < 220 && x >= 60 && x < 100);
            Luma([if on { 255 } else { 0 }])
        });
        let prof = fit(&front, &side, 100).expect("asymmetric profile");
        let upper = prof.bounds[25].expect("upper");
        let lower = prof.bounds[75].expect("lower");
        assert!(
            upper[1] > 0.25 && upper[0] > -0.15,
            "upper should protrude +Z (front), got {upper:?}"
        );
        assert!(
            lower[0] < -0.25 && lower[1] < 0.15,
            "lower should protrude -Z (back), got {lower:?}"
        );
        // Verify facing_right mirrors Z cleanly.
        let prof_r = fit_with_facing(&front, &side, 100, true).expect("facing right");
        let upper_r = prof_r.bounds[25].expect("upper_r");
        assert!(
            (upper_r[0] - (-upper[1])).abs() < 0.01 && (upper_r[1] - (-upper[0])).abs() < 0.01,
            "facing_right must mirror Z: {upper:?} vs {upper_r:?}"
        );
    }

    #[test]
    fn resists_mask_speckles_and_thin_tip_outliers() {
        let mut front = rect_mask(200, 240, 50, 50, 150, 210); // 100x160 body
        let mut side = rect_mask(200, 240, 85, 50, 115, 210); // 30x160 -> true depth 0.30
        // Add detached floating dust speckles far above/below in both views.
        for dy in 0..3 {
            for dx in 0..3 {
                front.put_pixel(10 + dx, 5 + dy, Luma([255]));
                side.put_pixel(180 + dx, 230 + dy, Luma([255]));
            }
        }
        // Add a 2px-wide thin antenna tip outlier on top of side ONLY (20px tall).
        for y in 30..50 {
            side.put_pixel(100, y, Luma([255]));
            side.put_pixel(101, y, Luma([255]));
        }
        let prof = fit(&front, &side, 80).expect("noisy mask with tip outlier");
        // Find midpoint of core body rows (front raw bbox is y=5..210, core body is y=50..210 -> row ~50).
        let mid = prof.bounds[52].expect("body mid row");
        let depth = mid[1] - mid[0];
        assert!(
            (depth - 0.30).abs() < 0.02,
            "speckles/tip outlier corrupted depth: expected ~0.30, got {depth:.3} ({})",
            prof.note
        );
        // Dust-only rows at very top should remain None.
        assert!(prof.bounds[0].is_none(), "dust-only row should be None");
    }

    #[test]
    fn rejects_incompatible_and_garbage_inputs() {
        let front = rect_mask(160, 200, 30, 30, 130, 170);
        // 1. Empty side mask.
        let empty = GrayImage::new(160, 200);
        assert!(fit(&front, &empty, 64).is_err());

        // 2. Unsegmented full-frame side mask.
        let full = GrayImage::from_pixel(160, 200, Luma([255]));
        assert!(fit(&front, &full, 64).is_err());

        // 3. Incompatible border-clipped side mask (hits top border solidly while front is unclipped).
        let clipped = rect_mask(160, 200, 60, 0, 100, 120);
        assert!(fit(&front, &clipped, 64).is_err());

        // 4. Implausibly deep/wide side mask (depth > 4.5x front width).
        let ultra_deep = rect_mask(400, 200, 10, 80, 390, 130); // width 380, height 50 -> depth = 380/50 * 1.4 = 10.6x!
        assert!(fit(&front, &ultra_deep, 64).is_err());

        // 5. Invalid rows == 0.
        let ok_side = rect_mask(160, 200, 60, 30, 100, 170);
        assert!(fit(&front, &ok_side, 0).is_err());
    }

    #[test]
    fn handles_existing_photo_circle_and_ear_fixture() {
        // Mirrors photo/tests.rs synthetic() circle+ear front vs slightly shorter side rect.
        let front = GrayImage::from_fn(96, 112, |x, y| {
            let inside = (x as i32 - 48).pow(2) + (y as i32 - 56).pow(2) < 31 * 31
                || ((27..40).contains(&x) && (9..40).contains(&y));
            Luma([if inside { 255 } else { 0 }])
        });
        let side = GrayImage::from_fn(96, 112, |x, y| {
            Luma([if (38..57).contains(&x) && (13..87).contains(&y) { 255 } else { 0 }])
        });
        let prof = fit(&front, &side, 78).expect("circle+ear fixture");
        let mid = prof.bounds[45].expect("mid");
        let depth = mid[1] - mid[0];
        assert!((depth - 0.32).abs() < 0.05, "expected ~0.32 depth, got {depth:.3} ({})", prof.note);
    }
}
