//! Learned generic single-view 3D shape prior (silhouette + optional monocular depth).
//!
//! Pure-Rust, zero-external-runtime-dependency, `wasm32-unknown-unknown`-compatible
//! inference predicting object-frame thickness ratio (`depth / front_width`),
//! cross-sectional `roundness` in `[0, 1]`, per-row centered `[back_z, front_z]`
//! bounds aligned to `front`'s tight bounding box, and calibrated ensemble confidence.
//!
//! No subject-, brand-, or project-specific rules are encoded. The embedded 3-member
//! SiLU MLP ensembles in `prior/weights.rs` are trained purely on generic analytical
//! 3D solids (8 geometric families) by the deterministic Rust trainer in `prior/train.rs`
//! (reproducible via `reproduce_prior_training`), calling the exact same canonical
//! `extract_features_grid` implementation used at inference time.

use anyhow::{bail, ensure, Result};
use image::GrayImage;
use std::collections::VecDeque;

mod weights {
    include!("prior/weights.rs");
}
#[cfg(test)]
mod train {
    include!("prior/train.rs");
}

/// Canonical tight-bounding-box grid resolution for feature extraction.
pub(self) const GRID: usize = 64;
/// Number of canonical silhouette geometry features (`Model S` input dimension).
pub(self) const S_DIM: usize = 18;
/// Number of strictly affine-invariant eroded-core depth features.
pub(self) const D_EXTRA: usize = 17;
/// Combined silhouette + depth input dimension (`Model D` input dimension).
pub(self) const D_DIM: usize = S_DIM + D_EXTRA;

/// Hidden layer widths matching `prior/weights.rs` and `prior/train.rs`.
pub(self) const S_H1: usize = 48;
pub(self) const S_H2: usize = 24;
pub(self) const D_H1: usize = 56;
pub(self) const D_H2: usize = 28;
pub(self) const ENSEMBLE_K: usize = 3;

const FG_THRESHOLD: u8 = 128;

/// Single-view learned depth/profile prediction aligned to `front`'s tight bounding box.
#[derive(Clone, Debug)]
pub(super) struct Prediction {
    /// Predicted intrinsic object thickness (`depth / front_width`).
    pub thickness_ratio: f32,
    /// Per-row `[back_z, front_z]` in units of front width, top (`0`) to bottom (`rows - 1`),
    /// centered at mid-depth (`min_back + max_front == 0`), with `front_z >= back_z` and
    /// `None` on empty rows.
    pub bounds: Vec<Option<[f32; 2]>>,
    /// Predicted cross-sectional roundness in `[0.0, 1.0]` (`0` = boxy/flat, `1` = round/organic).
    pub roundness: f32,
    /// Calibrated prediction confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Concise human-readable diagnostic summary.
    pub note: String,
}

/// Predict thickness ratio, cross-sectional roundness, and per-row centered Z bounds
/// from a single foreground mask and optional monocular inverse-depth buffer.
///
/// `depth`, when provided, is `(values, width, height)` in row-major order where larger
/// values are closer to the camera (matching Depth-Anything-V2 / `photo::Field`). All depth
/// features are strictly invariant to positive affine transforms `d -> a*d + b (a > 0)`.
pub(super) fn predict(
    front: &GrayImage,
    depth: Option<(&[f32], usize, usize)>,
    rows: usize,
) -> Result<Prediction> {
    ensure!(rows > 0, "prior::predict requires rows > 0");
    let fw = front.width() as usize;
    let fh = front.height() as usize;
    ensure!(
        fw >= 8 && fh >= 8,
        "front mask is too small ({fw}x{fh}) for single-view shape prediction"
    );

    let (clean, [l, t, r, b], kept_pixels) = clean_mask(front)?;
    let bbox_w = (r - l) as f32;
    let bbox_h = (b - t) as f32;
    let aspect = (bbox_h / bbox_w).clamp(0.05, 20.0);

    // Resample cleaned tight bbox onto canonical 64x64 grid.
    let mut mask64 = [false; GRID * GRID];
    let mut fg64 = 0usize;
    for gy in 0..GRID {
        let fy = t + ((b - t - 1) as f32 * gy as f32 / (GRID - 1) as f32).round() as usize;
        let fy = fy.min(fh - 1);
        for gx in 0..GRID {
            let fx = l + ((r - l - 1) as f32 * gx as f32 / (GRID - 1) as f32).round() as usize;
            let fx = fx.min(fw - 1);
            if clean[fy * fw + fx] {
                mask64[gy * GRID + gx] = true;
                fg64 += 1;
            }
        }
    }
    ensure!(
        fg64 >= 24,
        "foreground silhouette is too sparse on canonical grid ({fg64} cells, {kept_pixels} px)"
    );

    // Validate and sample optional depth buffer.
    let mut depth_note = "sil_only";
    let depth_input = if let Some((vals, dw, dh)) = depth {
        ensure!(
            dw >= 4 && dh >= 4 && vals.len() == dw * dh,
            "depth buffer size mismatch: got {} values for {dw}x{dh}",
            vals.len()
        );
        match sample_depth_grid(vals, dw, dh, &clean, fw, fh, [l, t, r, b]) {
            Some(sampled) => {
                depth_note = "sil+depth";
                Some(sampled)
            }
            None => {
                depth_note = "sil_only(flat_or_nonfinite_depth)";
                None
            }
        }
    } else {
        None
    };

    let (f_sil, f_dep_opt) = match depth_input.as_ref() {
        Some(ds) => {
            let (fs, fd) =
                extract_features_grid(&mask64, aspect, Some((&ds.depth64, ds.full_span, ds.bg_med)))
                    .ok_or_else(|| anyhow::anyhow!("failed to extract canonical shape features"))?;
            (fs, fd)
        }
        None => {
            let (fs, _) = extract_features_grid(&mask64, aspect, None)
                .ok_or_else(|| anyhow::anyhow!("failed to extract canonical silhouette features"))?;
            (fs, None)
        }
    };

    // Run 3-member ensemble inference.
    let (log_d_mean, log_d_std, round_mean, round_std, max_z, used_depth) =
        if let Some(f_dep) = f_dep_opt {
            let mut x = [0.0f32; D_DIM];
            x[..S_DIM].copy_from_slice(&f_sil);
            x[S_DIM..].copy_from_slice(&f_dep);
            let (ld_m, ld_s, r_m, r_s, mz) = infer_depth_ensemble(&x);
            (ld_m, ld_s, r_m, r_s, mz, true)
        } else {
            let (ld_m, ld_s, r_m, r_s, mz) = infer_sil_ensemble(&f_sil);
            (ld_m, ld_s, r_m, r_s, mz, false)
        };

    let thickness_ratio = log_d_mean.exp().clamp(0.05, 1.85);
    let roundness = round_mean.clamp(0.0, 1.0);

    // Calibrate confidence from:
    //  1) whether depth evidence was available,
    //  2) ensemble epistemic spread in log-depth (`log_d_std`) and roundness (`round_std`),
    //  3) feature-space in-distribution score (`max_z`),
    //  4) genuine geometric observability (flat frontal faces with tiny interior relief are
    //     inherently more depth-ambiguous than strongly curved or angled 3D surfaces).
    let base_conf = if used_depth { 0.88f32 } else { 0.56f32 };
    let spread_pen = (log_d_std * 1.45 + round_std * 0.35).clamp(0.0, 0.38);
    let ood_pen = ((max_z - 3.5).max(0.0) * 0.05).clamp(0.0, 0.25);
    let flat_ambiguity_pen = if let Some(fd) = f_dep_opt {
        // core_to_full (fd[0]), h_dome_scene (fd[2]), plane_resid_scene (fd[7]), |tx| (fd[12])
        let relief_signal = fd[0].max(fd[2].abs() * 2.5).max(fd[7] * 3.0).max(fd[12] * 0.8);
        if roundness < 0.35 && relief_signal < 0.08 {
            ((0.08 - relief_signal) / 0.08 * 0.16).clamp(0.0, 0.16)
        } else {
            0.0
        }
    } else if roundness < 0.45 {
        0.08
    } else {
        0.0
    };
    let confidence = (base_conf - spread_pen - ood_pen - flat_ambiguity_pen).clamp(0.15, 0.96);

    // Construct per-row centered `[back_z, front_z]` bounds aligned to `front`'s tight bbox.
    let bounds = build_row_bounds(
        &clean,
        fw,
        [l, t, r, b],
        rows,
        thickness_ratio,
        roundness,
        depth_input.as_ref().map(|ds| (&ds.depth64, f_dep_opt.unwrap()[0])),
    )?;

    let note = format!(
        "mode={depth_note} thickness={thickness_ratio:.3} round={roundness:.2} conf={confidence:.2} ens_std={log_d_std:.3} aspect={aspect:.2}"
    );

    Ok(Prediction {
        thickness_ratio,
        bounds,
        roundness,
        confidence,
        note,
    })
}

struct SampledDepth {
    depth64: [f32; GRID * GRID],
    full_span: f32,
    bg_med: f32,
}

/// Resample full-image inverse depth onto the 64x64 tight-bbox grid and compute
/// strided full-frame `p95 - p05` span and outside-mask background median.
fn sample_depth_grid(
    vals: &[f32],
    dw: usize,
    dh: usize,
    clean: &[bool],
    fw: usize,
    fh: usize,
    [l, t, r, b]: [usize; 4],
) -> Option<SampledDepth> {
    // Strided scan of full depth map (~4096 samples) for O(1) runtime even on 4K buffers.
    let stride_x = (dw / 64).max(1);
    let stride_y = (dh / 64).max(1);
    let mut all_samples = Vec::with_capacity(4225);
    let mut bg_samples = Vec::with_capacity(2048);

    for dy in (0..dh).step_by(stride_y) {
        let fy = ((dy as f32 + 0.5) * fh as f32 / dh as f32).floor() as usize;
        let fy = fy.min(fh - 1);
        for dx in (0..dw).step_by(stride_x) {
            let v = vals[dy * dw + dx];
            if !v.is_finite() {
                continue;
            }
            all_samples.push(v);
            let fx = ((dx as f32 + 0.5) * fw as f32 / dw as f32).floor() as usize;
            let fx = fx.min(fw - 1);
            if !clean[fy * fw + fx] {
                bg_samples.push(v);
            }
        }
    }
    if all_samples.len() < 32 {
        return None;
    }
    all_samples.sort_by(f32::total_cmp);
    let p05 = quantile_sorted(&all_samples, 0.05);
    let p95 = quantile_sorted(&all_samples, 0.95);
    let full_span = p95 - p05;
    if !full_span.is_finite() || full_span <= 1e-6 {
        return None;
    }
    let bg_med = if bg_samples.len() >= 8 {
        bg_samples.sort_by(f32::total_cmp);
        quantile_sorted(&bg_samples, 0.50)
    } else {
        quantile_sorted(&all_samples, 0.50)
    };

    // Bilinear resample of tight bbox `[l, r) x [t, b)` onto canonical 64x64 grid.
    let mut depth64 = [0.0f32; GRID * GRID];
    let mut finite_count = 0usize;
    let mut fallback_sum = 0.0f64;
    for gy in 0..GRID {
        let fy = t as f32 + (b - t - 1) as f32 * gy as f32 / (GRID - 1) as f32;
        let v_norm = (fy + 0.5) / fh as f32;
        let dy_f = (v_norm * dw_max_coord(dh)).clamp(0.0, (dh - 1) as f32);
        for gx in 0..GRID {
            let fx = l as f32 + (r - l - 1) as f32 * gx as f32 / (GRID - 1) as f32;
            let u_norm = (fx + 0.5) / fw as f32;
            let dx_f = (u_norm * dw_max_coord(dw)).clamp(0.0, (dw - 1) as f32);
            let s = bilinear_depth(vals, dw, dh, dx_f, dy_f);
            if s.is_finite() {
                depth64[gy * GRID + gx] = s;
                finite_count += 1;
                fallback_sum += s as f64;
            } else {
                depth64[gy * GRID + gx] = f32::NAN;
            }
        }
    }
    if finite_count < (GRID * GRID) / 2 {
        return None;
    }
    let fill = (fallback_sum / finite_count as f64) as f32;
    for v in &mut depth64 {
        if !v.is_finite() {
            *v = fill;
        }
    }

    Some(SampledDepth {
        depth64,
        full_span,
        bg_med,
    })
}

#[inline]
fn dw_max_coord(dim: usize) -> f32 {
    dim.saturating_sub(1) as f32
}

fn bilinear_depth(vals: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let x0 = (x.floor() as usize).min(w - 1);
    let y0 = (y.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = (x - x0 as f32).clamp(0.0, 1.0);
    let ty = (y - y0 as f32).clamp(0.0, 1.0);
    let c00 = vals[y0 * w + x0];
    let c10 = vals[y0 * w + x1];
    let c01 = vals[y1 * w + x0];
    let c11 = vals[y1 * w + x1];
    if c00.is_finite() && c10.is_finite() && c01.is_finite() && c11.is_finite() {
        let a = c00 + (c10 - c00) * tx;
        let b = c01 + (c11 - c01) * tx;
        a + (b - a) * ty
    } else {
        // Nearest finite fallback
        let rx = (x.round() as usize).min(w - 1);
        let ry = (y.round() as usize).min(h - 1);
        vals[ry * w + rx]
    }
}

/// Remove tiny disconnected mask speckles and return `(clean_mask, [l, t, r, b], kept_pixels)`.
fn clean_mask(mask: &GrayImage) -> Result<(Vec<bool>, [usize; 4], usize)> {
    let w = mask.width() as usize;
    let h = mask.height() as usize;
    let raw = mask.as_raw();
    let total = w * h;
    let mut visited = vec![false; total];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();

    for i in 0..total {
        if raw[i] < FG_THRESHOLD || visited[i] {
            continue;
        }
        visited[i] = true;
        queue.push_back(i);
        let mut pixels = Vec::new();
        while let Some(cur) = queue.pop_front() {
            pixels.push(cur);
            let x = cur % w;
            let y = cur / w;
            if x > 0 {
                let n = cur - 1;
                if raw[n] >= FG_THRESHOLD && !visited[n] {
                    visited[n] = true;
                    queue.push_back(n);
                }
            }
            if x + 1 < w {
                let n = cur + 1;
                if raw[n] >= FG_THRESHOLD && !visited[n] {
                    visited[n] = true;
                    queue.push_back(n);
                }
            }
            if y > 0 {
                let n = cur - w;
                if raw[n] >= FG_THRESHOLD && !visited[n] {
                    visited[n] = true;
                    queue.push_back(n);
                }
            }
            if y + 1 < h {
                let n = cur + w;
                if raw[n] >= FG_THRESHOLD && !visited[n] {
                    visited[n] = true;
                    queue.push_back(n);
                }
            }
        }
        comps.push(pixels);
    }

    if comps.is_empty() {
        bail!("front mask contains no foreground pixels");
    }

    comps.sort_unstable_by_key(|c| std::cmp::Reverse(c.len()));
    let main_len = comps[0].len();
    ensure!(
        main_len >= 64,
        "front mask main component is too small ({main_len} px)"
    );

    // Keep the dominant component plus secondary components that are genuinely substantial
    // (>= 10% of dominant area) and close to the main bounding box.
    let (mut ml, mut mt, mut mr, mut mb) = (w, h, 0usize, 0usize);
    for &idx in &comps[0] {
        let x = idx % w;
        let y = idx / w;
        ml = ml.min(x);
        mr = mr.max(x + 1);
        mt = mt.min(y);
        mb = mb.max(y + 1);
    }
    let main_diag = (((mr - ml) as f32).hypot((mb - mt) as f32)).max(8.0);
    let pad = (main_diag * 0.15).ceil() as usize;

    let mut clean = vec![false; total];
    let mut kept = 0usize;
    let (mut l, mut t, mut r, mut b) = (w, h, 0usize, 0usize);
    for (ci, comp) in comps.iter().enumerate() {
        let keep = if ci == 0 {
            true
        } else if comp.len() * 10 >= main_len {
            // Check proximity to main bbox so far-away noise blobs don't stretch the bbox.
            let mut near = false;
            for &idx in comp {
                let x = idx % w;
                let y = idx / w;
                if x + pad >= ml && x <= mr + pad && y + pad >= mt && y <= mb + pad {
                    near = true;
                    break;
                }
            }
            near
        } else {
            false
        };
        if keep {
            for &idx in comp {
                clean[idx] = true;
                kept += 1;
                let x = idx % w;
                let y = idx / w;
                l = l.min(x);
                r = r.max(x + 1);
                t = t.min(y);
                b = b.max(y + 1);
            }
        }
    }

    ensure!(
        r > l + 5 && b > t + 5,
        "front mask bounding box is degenerate ({}x{})",
        r.saturating_sub(l),
        b.saturating_sub(t)
    );
    Ok((clean, [l, t, r, b], kept))
}

/// 2-pass chamfer Euclidean distance transform on the canonical `64x64` grid.
pub(self) fn edt_2d(mask: &[bool; GRID * GRID], scale_x: f32, scale_y: f32) -> [f32; GRID * GRID] {
    let mut d = [0.0f32; GRID * GRID];
    let inf = 1e9f32;
    for i in 0..GRID * GRID {
        if mask[i] {
            d[i] = inf;
        }
    }
    let diag = scale_x.hypot(scale_y);
    for y in 0..GRID {
        for x in 0..GRID {
            let idx = y * GRID + x;
            let mut v = d[idx];
            if v == 0.0 {
                continue;
            }
            if x > 0 {
                v = v.min(d[idx - 1] + scale_x);
            }
            if y > 0 {
                let up = idx - GRID;
                v = v.min(d[up] + scale_y);
                if x > 0 {
                    v = v.min(d[up - 1] + diag);
                }
                if x + 1 < GRID {
                    v = v.min(d[up + 1] + diag);
                }
            }
            d[idx] = v;
        }
    }
    for y in (0..GRID).rev() {
        for x in (0..GRID).rev() {
            let idx = y * GRID + x;
            let mut v = d[idx];
            if v == 0.0 {
                continue;
            }
            if x + 1 < GRID {
                v = v.min(d[idx + 1] + scale_x);
            }
            if y + 1 < GRID {
                let dn = idx + GRID;
                v = v.min(d[dn] + scale_y);
                if x > 0 {
                    v = v.min(d[dn - 1] + diag);
                }
                if x + 1 < GRID {
                    v = v.min(d[dn + 1] + diag);
                }
            }
            d[idx] = v;
        }
    }
    d
}

/// Andrew's monotone chain convex hull area on 2D grid boundary coordinates.
fn convex_hull_area(mut pts: Vec<[i32; 2]>) -> f32 {
    if pts.len() < 3 {
        return pts.len() as f32;
    }
    pts.sort_unstable_by(|a, b| a[0].cmp(&b[0]).then(a[1].cmp(&b[1])));
    pts.dedup();
    if pts.len() < 3 {
        return pts.len() as f32;
    }
    let cross = |o: [i32; 2], a: [i32; 2], b: [i32; 2]| -> i64 {
        (a[0] as i64 - o[0] as i64) * (b[1] as i64 - o[1] as i64)
            - (a[1] as i64 - o[1] as i64) * (b[0] as i64 - o[0] as i64)
    };
    let mut lower: Vec<[i32; 2]> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<[i32; 2]> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    if lower.len() < 3 {
        return 1.0;
    }
    let mut twice_area = 0i64;
    let n = lower.len();
    for i in 0..n {
        let a = lower[i];
        let b = lower[(i + 1) % n];
        twice_area += a[0] as i64 * b[1] as i64 - a[1] as i64 * b[0] as i64;
    }
    0.5 * (twice_area.abs() as f32)
}

#[inline]
fn quantile_sorted(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * (sorted.len() - 1) as f32;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let t = pos - lo as f32;
    sorted[lo] + (sorted[hi] - sorted[lo]) * t
}

fn median_vec(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f32::total_cmp);
    quantile_sorted(vals, 0.5)
}

/// Solve symmetric 3x3 linear system `A x = b` with tiny diagonal ridge for stability.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for i in 0..3 {
        a[i][i] += 1e-6;
    }
    for col in 0..3 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for row in (col + 1)..3 {
            let v = a[row][col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        if diag.abs() < 1e-12 {
            return [0.0; 3];
        }
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            for k in col..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; 3];
    for row in (0..3).rev() {
        let mut s = b[row];
        for k in (row + 1)..3 {
            s -= a[row][k] * x[k];
        }
        x[row] = s / a[row][row];
    }
    x
}

/// Shared canonical feature extractor called identically by BOTH runtime `predict` AND `train.rs`.
pub(self) fn extract_features_grid(
    mask64: &[bool; GRID * GRID],
    aspect: f32,
    depth_opt: Option<(&[f32; GRID * GRID], f32, f32)>,
) -> Option<([f32; S_DIM], Option<[f32; D_EXTRA]>)> {
    let fg_count = mask64.iter().filter(|&&v| v).count();
    if fg_count < 16 {
        return None;
    }

    let log_aspect = aspect.max(0.05).ln().clamp(-2.5, 2.5);
    let area_fill = fg_count as f32 / (GRID * GRID) as f32;

    let dx = 1.0f32 / GRID as f32;
    let dy = aspect / GRID as f32;

    // Exposed perimeter edges & boundary points for convex hull solidity.
    let mut up_dn_edges = 0usize;
    let mut lf_rt_edges = 0usize;
    let mut boundary_pts = Vec::with_capacity(256);
    for y in 0..GRID {
        for x in 0..GRID {
            let i = y * GRID + x;
            if !mask64[i] {
                continue;
            }
            let up = y == 0 || !mask64[i - GRID];
            let dn = y + 1 == GRID || !mask64[i + GRID];
            let lf = x == 0 || !mask64[i - 1];
            let rt = x + 1 == GRID || !mask64[i + 1];
            if up {
                up_dn_edges += 1;
            }
            if dn {
                up_dn_edges += 1;
            }
            if lf {
                lf_rt_edges += 1;
            }
            if rt {
                lf_rt_edges += 1;
            }
            if up || dn || lf || rt {
                boundary_pts.push([x as i32, y as i32]);
            }
        }
    }
    let perim_iso = up_dn_edges as f32 * dx + lf_rt_edges as f32 * dy;
    let area_iso = fg_count as f32 * dx * dy;
    let circularity = ((4.0 * std::f32::consts::PI * area_iso) / (perim_iso * perim_iso).max(1e-8))
        .clamp(0.0, 1.2);

    let hull_a = convex_hull_area(boundary_pts);
    let solidity = (fg_count as f32 / hull_a.max(fg_count as f32)).clamp(0.0, 1.0);

    // Four 8x8 corner occupancy.
    let c = 8usize;
    let mut corner_hits = 0usize;
    for y in 0..c {
        for x in 0..c {
            if mask64[y * GRID + x] {
                corner_hits += 1;
            }
            if mask64[y * GRID + (GRID - 1 - x)] {
                corner_hits += 1;
            }
            if mask64[(GRID - 1 - y) * GRID + x] {
                corner_hits += 1;
            }
            if mask64[(GRID - 1 - y) * GRID + (GRID - 1 - x)] {
                corner_hits += 1;
            }
        }
    }
    let corner_occ = corner_hits as f32 / (4 * c * c) as f32;

    // Row widths, width distribution, multi-span fraction, top/bottom taper, and vertical straightness.
    let mut widths = Vec::with_capacity(GRID);
    let mut multi_rows = 0usize;
    let mut l_mid = Vec::with_capacity(GRID);
    let mut r_mid = Vec::with_capacity(GRID);
    for y in 0..GRID {
        let mut first: Option<usize> = None;
        let mut last = 0usize;
        let mut in_seg = false;
        let mut segs = 0usize;
        for x in 0..GRID {
            if mask64[y * GRID + x] {
                if first.is_none() {
                    first = Some(x);
                }
                last = x;
                if !in_seg {
                    segs += 1;
                    in_seg = true;
                }
            } else {
                in_seg = false;
            }
        }
        if let Some(x0) = first {
            widths.push((last - x0 + 1) as f32 / GRID as f32);
            if segs > 1 {
                multi_rows += 1;
            }
            if (6..GRID - 6).contains(&y) {
                l_mid.push(x0 as f32);
                r_mid.push((last + 1) as f32);
            }
        }
    }
    let valid_rows = widths.len().max(1);
    let multi_span_frac = multi_rows as f32 / valid_rows as f32;

    let q_top_n = (widths.len() / 4).max(1);
    let top_w = widths[..q_top_n].iter().sum::<f32>() / q_top_n as f32;
    let bot_start = (widths.len() * 3) / 4;
    let bot_slice = &widths[bot_start.min(widths.len().saturating_sub(1))..];
    let bot_w = bot_slice.iter().sum::<f32>() / bot_slice.len().max(1) as f32;
    let top_bot_ratio = (top_w.max(0.05) / bot_w.max(0.05)).ln().clamp(-2.0, 2.0);

    let w_mean = widths.iter().sum::<f32>() / widths.len().max(1) as f32;
    let w_var = widths
        .iter()
        .map(|&v| {
            let d = v - w_mean;
            d * d
        })
        .sum::<f32>()
        / widths.len().max(1) as f32;
    let width_cv = w_var.sqrt() / w_mean.max(1e-4);

    widths.sort_by(f32::total_cmp);
    let w_q25 = quantile_sorted(&widths, 0.25);
    let w_q50 = quantile_sorted(&widths, 0.50);
    let w_q75 = quantile_sorted(&widths, 0.75);
    let w_q90 = quantile_sorted(&widths, 0.90);

    let side_straight_v = if !l_mid.is_empty() {
        let mut ls = l_mid.clone();
        let mut rs = r_mid.clone();
        let lm = median_vec(&mut ls);
        let rm = median_vec(&mut rs);
        let ok = l_mid
            .iter()
            .zip(r_mid.iter())
            .filter(|&(&a, &b)| (a - lm).abs() <= 1.5 && (b - rm).abs() <= 1.5)
            .count();
        ok as f32 / l_mid.len() as f32
    } else {
        0.0
    };

    // Horizontal edge straightness (cols 6..58).
    let mut t_mid = Vec::with_capacity(GRID);
    let mut b_mid = Vec::with_capacity(GRID);
    for x in 6..GRID - 6 {
        let mut first: Option<usize> = None;
        let mut last = 0usize;
        for y in 0..GRID {
            if mask64[y * GRID + x] {
                if first.is_none() {
                    first = Some(y);
                }
                last = y;
            }
        }
        if let Some(y0) = first {
            t_mid.push(y0 as f32);
            b_mid.push((last + 1) as f32);
        }
    }
    let side_straight_h = if !t_mid.is_empty() {
        let mut ts = t_mid.clone();
        let mut bs = b_mid.clone();
        let tm = median_vec(&mut ts);
        let bm = median_vec(&mut bs);
        let ok = t_mid
            .iter()
            .zip(b_mid.iter())
            .filter(|&(&a, &b)| (a - tm).abs() <= 1.5 && (b - bm).abs() <= 1.5)
            .count();
        ok as f32 / t_mid.len() as f32
    } else {
        0.0
    };

    // Horizontal and vertical reflection symmetry IoU.
    let (mut h_inter, mut h_union, mut v_inter, mut v_union) = (0usize, 0usize, 0usize, 0usize);
    for y in 0..GRID {
        for x in 0..GRID {
            let a = mask64[y * GRID + x];
            let bh = mask64[y * GRID + (GRID - 1 - x)];
            let bv = mask64[(GRID - 1 - y) * GRID + x];
            if a && bh {
                h_inter += 1;
            }
            if a || bh {
                h_union += 1;
            }
            if a && bv {
                v_inter += 1;
            }
            if a || bv {
                v_union += 1;
            }
        }
    }
    let horiz_sym = h_inter as f32 / h_union.max(1) as f32;
    let vert_sym = v_inter as f32 / v_union.max(1) as f32;

    // Isotropic medial distance transform (in front-width units: 1.0 == front width).
    let edt_iso = edt_2d(mask64, dx, dy);
    let mut max_edt = 0.0f32;
    let mut sum_edt = 0.0f32;
    for i in 0..GRID * GRID {
        if mask64[i] {
            let v = edt_iso[i];
            if v > max_edt {
                max_edt = v;
            }
            sum_edt += v;
        }
    }
    let medial_peak = (2.0 * max_edt).clamp(0.0, 2.0);
    let medial_mean = (2.0 * sum_edt / fg_count as f32).clamp(0.0, 2.0);

    let f_sil = [
        log_aspect,
        area_fill,
        circularity,
        solidity,
        corner_occ,
        side_straight_v,
        side_straight_h,
        w_q25,
        w_q50,
        w_q75,
        w_q90,
        width_cv,
        medial_peak,
        medial_mean,
        horiz_sym,
        vert_sym,
        multi_span_frac,
        top_bot_ratio,
    ];

    let Some((depth64, full_span, bg_med)) = depth_opt else {
        return Some((f_sil, None));
    };

    // Deep interior erosion (>= 4 grid cells = ~6% of bbox width) to eliminate ViT-14 boundary halo.
    let edt_px = edt_2d(mask64, 1.0, 1.0);
    let mut core = [false; GRID * GRID];
    let mut core_count = 0usize;
    for &min_r in &[4.0f32, 2.0, 1.0, 0.0] {
        core_count = 0;
        for i in 0..GRID * GRID {
            let ok = mask64[i] && edt_px[i] >= min_r;
            core[i] = ok;
            if ok {
                core_count += 1;
            }
        }
        if core_count >= 48 || min_r == 0.0 {
            break;
        }
    }
    if core_count < 16 {
        return Some((f_sil, None));
    }

    let mut d_core = Vec::with_capacity(core_count);
    for i in 0..GRID * GRID {
        if core[i] {
            d_core.push(depth64[i]);
        }
    }
    d_core.sort_by(f32::total_cmp);
    let c_p10 = quantile_sorted(&d_core, 0.10);
    let c_p50 = quantile_sorted(&d_core, 0.50);
    let c_p90 = quantile_sorted(&d_core, 0.90);
    let core_span = (c_p90 - c_p10).max(1e-6);
    let f_span = full_span.max(core_span).max(1e-6);
    let bg_step = (c_p50 - bg_med).abs();
    let scene_ref = f_span.max(bg_step).max(core_span).max(1e-6);

    let core_to_full = (core_span / f_span).clamp(0.0, 1.5);
    let core_to_step = (core_span / (bg_step + core_span).max(1e-6)).clamp(0.0, 1.0);
    let depth_skew = (((c_p90 - c_p50) - (c_p50 - c_p10)) / core_span).clamp(-1.0, 1.0);

    let mut ds = [0.0f32; GRID * GRID];
    let mut dn = [0.0f32; GRID * GRID];
    for i in 0..GRID * GRID {
        let diff = depth64[i] - c_p50;
        ds[i] = diff / scene_ref;
        dn[i] = diff / core_span;
    }

    // Horizontal dome, concave quadratic R^2, and horizontal variance across core rows.
    let mut h_domes_s = Vec::with_capacity(GRID);
    let mut h_domes_n = Vec::with_capacity(GRID);
    let mut h_r2s = Vec::with_capacity(GRID);
    let mut h_vars = Vec::with_capacity(GRID);
    let mut row_xs = Vec::with_capacity(GRID);
    for y in 4..GRID - 4 {
        row_xs.clear();
        for x in 0..GRID {
            if core[y * GRID + x] {
                row_xs.push(x);
            }
        }
        if row_xs.len() < 8 {
            continue;
        }
        let x0 = row_xs[0];
        let x1 = *row_xs.last().unwrap();
        let span_x = x1 - x0;
        if span_x < 7 {
            continue;
        }
        let xm = (x0 + x1) / 2;
        let off = ((span_x as f32 * 0.10).round() as usize).max(1);
        let xl = (x0 + off).min(x1);
        let xr = x1.saturating_sub(off).max(x0);
        h_domes_s.push(ds[y * GRID + xm] - 0.5 * (ds[y * GRID + xl] + ds[y * GRID + xr]));
        h_domes_n.push(dn[y * GRID + xm] - 0.5 * (dn[y * GRID + xl] + dn[y * GRID + xr]));

        let n_f = row_xs.len() as f32;
        let mean_s = row_xs.iter().map(|&x| ds[y * GRID + x]).sum::<f32>() / n_f;
        let var_s = row_xs
            .iter()
            .map(|&x| {
                let d = ds[y * GRID + x] - mean_s;
                d * d
            })
            .sum::<f32>()
            / n_f;
        h_vars.push(var_s);

        let mid_x = 0.5 * (x0 + x1) as f32;
        let half_x = (0.5 * span_x as f32).max(1.0);
        let mut q_sum = 0.0f32;
        let mut y_sum = 0.0f32;
        for &x in &row_xs {
            let u = (x as f32 - mid_x) / half_x;
            q_sum += -(u * u);
            y_sum += dn[y * GRID + x];
        }
        let qm = q_sum / n_f;
        let ym = y_sum / n_f;
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        let mut ss_tot = 0.0f32;
        for &x in &row_xs {
            let u = (x as f32 - mid_x) / half_x;
            let dq = -(u * u) - qm;
            let dy_v = dn[y * GRID + x] - ym;
            num += dq * dy_v;
            den += dq * dq;
            ss_tot += dy_v * dy_v;
        }
        if den > 1e-6 && ss_tot > 1e-5 {
            let b_coef = (num / den).max(0.0);
            let a_coef = ym - b_coef * qm;
            let mut ss_res = 0.0f32;
            for &x in &row_xs {
                let u = (x as f32 - mid_x) / half_x;
                let pred = a_coef + b_coef * (-(u * u));
                let r = dn[y * GRID + x] - pred;
                ss_res += r * r;
            }
            h_r2s.push((1.0 - ss_res / ss_tot).max(0.0));
        } else {
            h_r2s.push(0.0);
        }
    }
    let h_dome_scene = median_vec(&mut h_domes_s).clamp(-0.8, 1.0);
    let h_dome_norm = median_vec(&mut h_domes_n).clamp(-1.5, 2.0);
    let h_quad_r2 = median_vec(&mut h_r2s).clamp(0.0, 1.0);
    let h_quad_r2_w = h_quad_r2 * (core_to_full / 0.12).min(1.0);

    // Vertical dome and vertical variance across core columns.
    let mut v_domes_s = Vec::with_capacity(GRID);
    let mut v_domes_n = Vec::with_capacity(GRID);
    let mut v_vars = Vec::with_capacity(GRID);
    let mut col_ys = Vec::with_capacity(GRID);
    for x in 4..GRID - 4 {
        col_ys.clear();
        for y in 0..GRID {
            if core[y * GRID + x] {
                col_ys.push(y);
            }
        }
        if col_ys.len() < 8 {
            continue;
        }
        let y0 = col_ys[0];
        let y1 = *col_ys.last().unwrap();
        let span_y = y1 - y0;
        if span_y < 7 {
            continue;
        }
        let ym = (y0 + y1) / 2;
        let off = ((span_y as f32 * 0.10).round() as usize).max(1);
        let yt = (y0 + off).min(y1);
        let yb = y1.saturating_sub(off).max(y0);
        v_domes_s.push(ds[ym * GRID + x] - 0.5 * (ds[yt * GRID + x] + ds[yb * GRID + x]));
        v_domes_n.push(dn[ym * GRID + x] - 0.5 * (dn[yt * GRID + x] + dn[yb * GRID + x]));

        let n_f = col_ys.len() as f32;
        let mean_s = col_ys.iter().map(|&y| ds[y * GRID + x]).sum::<f32>() / n_f;
        let var_s = col_ys
            .iter()
            .map(|&y| {
                let d = ds[y * GRID + x] - mean_s;
                d * d
            })
            .sum::<f32>()
            / n_f;
        v_vars.push(var_s);
    }
    let v_dome_scene = median_vec(&mut v_domes_s).clamp(-0.8, 1.0);
    let v_dome_norm = median_vec(&mut v_domes_n).clamp(-1.5, 2.0);

    let mean_hv = if h_vars.is_empty() {
        0.0
    } else {
        h_vars.iter().sum::<f32>() / h_vars.len() as f32
    };
    let mean_vv = if v_vars.is_empty() {
        0.0
    } else {
        v_vars.iter().sum::<f32>() / v_vars.len() as f32
    };
    let horiz_var_share = (mean_hv / (mean_hv + mean_vv).max(1e-8)).clamp(0.0, 1.0);

    // Linear plane fit on `ds` over core pixels + Pearson correlation with isotropic EDT.
    let mut ata = [[0.0f64; 3]; 3];
    let mut atb = [0.0f64; 3];
    let mut sum_e = 0.0f64;
    let mut sum_z = 0.0f64;
    for y in 0..GRID {
        let ny = y as f64 / (GRID - 1) as f64 - 0.5;
        for x in 0..GRID {
            let i = y * GRID + x;
            if !core[i] {
                continue;
            }
            let nx = x as f64 / (GRID - 1) as f64 - 0.5;
            let zv = ds[i] as f64;
            let row = [nx, ny, 1.0];
            for r in 0..3 {
                atb[r] += row[r] * zv;
                for c_idx in 0..3 {
                    ata[r][c_idx] += row[r] * row[c_idx];
                }
            }
            sum_e += edt_iso[i] as f64;
            sum_z += zv;
        }
    }
    let coef = solve_3x3(ata, atb);
    let em = sum_e / core_count as f64;
    let zm = sum_z / core_count as f64;
    let mut res_abs = Vec::with_capacity(core_count);
    let mut res_sq_sum = 0.0f64;
    let mut cov_ez = 0.0f64;
    let mut var_e = 0.0f64;
    let mut var_z = 0.0f64;
    let (mut inner_sum, mut inner_n, mut outer_sum, mut outer_n) = (0.0f32, 0usize, 0.0f32, 0usize);
    for y in 0..GRID {
        let ny = y as f64 / (GRID - 1) as f64 - 0.5;
        for x in 0..GRID {
            let i = y * GRID + x;
            if !core[i] {
                continue;
            }
            let nx = x as f64 / (GRID - 1) as f64 - 0.5;
            let zv = ds[i] as f64;
            let pred = coef[0] * nx + coef[1] * ny + coef[2];
            let err = zv - pred;
            res_abs.push(err.abs() as f32);
            res_sq_sum += err * err;

            let de = edt_iso[i] as f64 - em;
            let dz = zv - zm;
            cov_ez += de * dz;
            var_e += de * de;
            var_z += dz * dz;

            if edt_px[i] >= 9.0 {
                inner_sum += ds[i];
                inner_n += 1;
            } else {
                outer_sum += ds[i];
                outer_n += 1;
            }
        }
    }
    let plane_resid_scene = median_vec(&mut res_abs).clamp(0.0, 0.5);
    let plane_rmse_scene = ((res_sq_sum / core_count as f64).sqrt() as f32).clamp(0.0, 0.5);
    let abs_tilt_x = (coef[0].abs() as f32).clamp(0.0, 2.0);
    let abs_tilt_y = (coef[1].abs() as f32).clamp(0.0, 2.0);
    let depth_edt_corr = ((cov_ez / (var_e * var_z).sqrt().max(1e-7)) as f32).clamp(-1.0, 1.0);
    let rim_drop_scene = if inner_n >= 12 && outer_n >= 12 {
        (inner_sum / inner_n as f32 - outer_sum / outer_n as f32).clamp(-0.8, 1.0)
    } else {
        0.0
    };

    // Fit a reference plane to the inner central region and measure asymmetric depth drops
    // on opposite outer strips (`2.0 <= edt_px < 9.0`). A yawed/pitched thick box exposes a
    // receding side or top face on one side only, producing strong opposite-strip hinge asymmetry.
    let (mut lf_sum, mut lf_n, mut rt_sum, mut rt_n) = (0.0f64, 0usize, 0.0f64, 0usize);
    let (mut tp_sum, mut tp_n, mut bt_sum, mut bt_n) = (0.0f64, 0usize, 0.0f64, 0usize);
    for y in 0..GRID {
        let ny = y as f64 / (GRID - 1) as f64 - 0.5;
        for x in 0..GRID {
            let i = y * GRID + x;
            if !mask64[i] || edt_px[i] < 2.0 || edt_px[i] >= 9.0 {
                continue;
            }
            let nx = x as f64 / (GRID - 1) as f64 - 0.5;
            let pred = coef[0] * nx + coef[1] * ny + coef[2];
            let drop = pred - ds[i] as f64;
            if x < GRID / 3 {
                lf_sum += drop;
                lf_n += 1;
            } else if x >= (GRID * 2) / 3 {
                rt_sum += drop;
                rt_n += 1;
            }
            if y < GRID / 3 {
                tp_sum += drop;
                tp_n += 1;
            } else if y >= (GRID * 2) / 3 {
                bt_sum += drop;
                bt_n += 1;
            }
        }
    }
    let side_hinge_asym = if lf_n >= 6 && rt_n >= 6 {
        ((lf_sum / lf_n as f64 - rt_sum / rt_n as f64).abs() as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let vert_hinge_asym = if tp_n >= 6 && bt_n >= 6 {
        ((tp_sum / tp_n as f64 - bt_sum / bt_n as f64).abs() as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let f_dep = [
        core_to_full,
        core_to_step,
        h_dome_scene,
        v_dome_scene,
        h_dome_norm,
        v_dome_norm,
        h_quad_r2_w,
        plane_resid_scene,
        plane_rmse_scene,
        horiz_var_share,
        depth_edt_corr,
        rim_drop_scene,
        abs_tilt_x,
        abs_tilt_y,
        depth_skew,
        side_hinge_asym,
        vert_hinge_asym,
    ];

    Some((f_sil, Some(f_dep)))
}

#[inline]
pub(self) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

fn mlp_forward<const IN: usize, const H1: usize, const H2: usize>(
    x: &[f32; IN],
    mean: &[f32; IN],
    std: &[f32; IN],
    w1: &[f32],
    b1: &[f32; H1],
    w2: &[f32],
    b2: &[f32; H2],
    w3: &[f32],
    b3: &[f32; 2],
) -> ([f32; 2], f32) {
    let mut xn = [0.0f32; IN];
    let mut max_z = 0.0f32;
    for i in 0..IN {
        let z = (x[i] - mean[i]) / std[i];
        max_z = max_z.max(z.abs());
        // Soft-clamp extreme out-of-distribution features to prevent wild extrapolation.
        xn[i] = z.clamp(-6.0, 6.0);
    }
    let mut a1 = [0.0f32; H1];
    for j in 0..H1 {
        let mut s = b1[j];
        for i in 0..IN {
            s += xn[i] * w1[i * H1 + j];
        }
        a1[j] = silu(s);
    }
    let mut a2 = [0.0f32; H2];
    for k in 0..H2 {
        let mut s = b2[k];
        for j in 0..H1 {
            s += a1[j] * w2[j * H2 + k];
        }
        a2[k] = silu(s);
    }
    let mut out = *b3;
    for o in 0..2 {
        for k in 0..H2 {
            out[o] += a2[k] * w3[k * 2 + o];
        }
    }
    (out, max_z)
}

fn summarize_ensemble(preds: &[[f32; 2]; ENSEMBLE_K]) -> (f32, f32, f32, f32) {
    let n = ENSEMBLE_K as f32;
    let ld_mean = preds.iter().map(|p| p[0]).sum::<f32>() / n;
    let r_mean = preds.iter().map(|p| p[1].clamp(0.0, 1.0)).sum::<f32>() / n;
    let ld_var = preds
        .iter()
        .map(|p| (p[0] - ld_mean).powi(2))
        .sum::<f32>()
        / n;
    let r_var = preds
        .iter()
        .map(|p| (p[1].clamp(0.0, 1.0) - r_mean).powi(2))
        .sum::<f32>()
        / n;
    (ld_mean, ld_var.sqrt(), r_mean, r_var.sqrt())
}

fn infer_sil_ensemble(x: &[f32; S_DIM]) -> (f32, f32, f32, f32, f32) {
    let (p0, mz) = mlp_forward::<S_DIM, S_H1, S_H2>(
        x,
        &weights::MS_MEAN,
        &weights::MS_STD,
        &weights::MS0_W1,
        &weights::MS0_B1,
        &weights::MS0_W2,
        &weights::MS0_B2,
        &weights::MS0_W3,
        &weights::MS0_B3,
    );
    let (p1, _) = mlp_forward::<S_DIM, S_H1, S_H2>(
        x,
        &weights::MS_MEAN,
        &weights::MS_STD,
        &weights::MS1_W1,
        &weights::MS1_B1,
        &weights::MS1_W2,
        &weights::MS1_B2,
        &weights::MS1_W3,
        &weights::MS1_B3,
    );
    let (p2, _) = mlp_forward::<S_DIM, S_H1, S_H2>(
        x,
        &weights::MS_MEAN,
        &weights::MS_STD,
        &weights::MS2_W1,
        &weights::MS2_B1,
        &weights::MS2_W2,
        &weights::MS2_B2,
        &weights::MS2_W3,
        &weights::MS2_B3,
    );
    let (lm, ls, rm, rs) = summarize_ensemble(&[p0, p1, p2]);
    (lm, ls, rm, rs, mz)
}

fn infer_depth_ensemble(x: &[f32; D_DIM]) -> (f32, f32, f32, f32, f32) {
    let (p0, mz) = mlp_forward::<D_DIM, D_H1, D_H2>(
        x,
        &weights::MD_MEAN,
        &weights::MD_STD,
        &weights::MD0_W1,
        &weights::MD0_B1,
        &weights::MD0_W2,
        &weights::MD0_B2,
        &weights::MD0_W3,
        &weights::MD0_B3,
    );
    let (p1, _) = mlp_forward::<D_DIM, D_H1, D_H2>(
        x,
        &weights::MD_MEAN,
        &weights::MD_STD,
        &weights::MD1_W1,
        &weights::MD1_B1,
        &weights::MD1_W2,
        &weights::MD1_B2,
        &weights::MD1_W3,
        &weights::MD1_B3,
    );
    let (p2, _) = mlp_forward::<D_DIM, D_H1, D_H2>(
        x,
        &weights::MD_MEAN,
        &weights::MD_STD,
        &weights::MD2_W1,
        &weights::MD2_B1,
        &weights::MD2_W2,
        &weights::MD2_B2,
        &weights::MD2_W3,
        &weights::MD2_B3,
    );
    let (lm, ls, rm, rs) = summarize_ensemble(&[p0, p1, p2]);
    (lm, ls, rm, rs, mz)
}

/// Build smooth, mid-depth-centered per-row `[back_z, front_z]` bounds matching
/// `thickness_ratio` and `roundness`, gently modulated by per-row depth relief when available.
fn build_row_bounds(
    clean: &[bool],
    fw: usize,
    [l, t, r, b]: [usize; 4],
    rows: usize,
    thickness_ratio: f32,
    roundness: f32,
    depth_relief: Option<(&[f32; GRID * GRID], f32)>,
) -> Result<Vec<Option<[f32; 2]>>> {
    let bbox_w = (r - l) as f32;
    let bbox_h = (b - t) as f32;
    let mut row_w = vec![None::<f32>; rows];
    for row in 0..rows {
        let v = if rows == 1 {
            0.5
        } else {
            row as f32 / (rows - 1) as f32
        };
        let fy = t + ((bbox_h - 1.0) * v).round() as usize;
        let fy = fy.min(b - 1);
        let mut first = None;
        let mut last = 0usize;
        for fx in l..r {
            if clean[fy * fw + fx] {
                if first.is_none() {
                    first = Some(fx);
                }
                last = fx;
            }
        }
        if let Some(x0) = first {
            row_w[row] = Some(((last - x0 + 1) as f32 / bbox_w).clamp(0.02, 1.0));
        }
    }

    // Optional gently smoothed per-row front-depth offset from the 64x64 depth grid.
    let mut row_front_shift = vec![0.0f32; rows];
    if let Some((depth64, core_to_full)) = depth_relief {
        if core_to_full > 0.06 {
            let mut g_row_med = [None::<f32>; GRID];
            let mut all_fg = Vec::with_capacity(GRID * GRID);
            let mut buf = Vec::with_capacity(GRID);
            for gy in 0..GRID {
                buf.clear();
                let fy = t + ((b - t - 1) as f32 * gy as f32 / (GRID - 1) as f32).round() as usize;
                for gx in 2..GRID - 2 {
                    let fx =
                        l + ((r - l - 1) as f32 * gx as f32 / (GRID - 1) as f32).round() as usize;
                    if clean[fy * fw + fx] {
                        let d = depth64[gy * GRID + gx];
                        buf.push(d);
                        all_fg.push(d);
                    }
                }
                if buf.len() >= 4 {
                    g_row_med[gy] = Some(median_vec(&mut buf));
                }
            }
            if all_fg.len() >= 32 {
                all_fg.sort_by(f32::total_cmp);
                let med = quantile_sorted(&all_fg, 0.50);
                let span = (quantile_sorted(&all_fg, 0.90) - quantile_sorted(&all_fg, 0.10)).max(1e-5);
                // Bounded relief strength proportional to observed interior signal.
                let strength = ((core_to_full - 0.06) / 0.25).clamp(0.0, 1.0) * 0.16 * thickness_ratio;
                for row in 0..rows {
                    let v = if rows == 1 {
                        0.5
                    } else {
                        row as f32 / (rows - 1) as f32
                    };
                    let gy = (v * (GRID - 1) as f32).round() as usize;
                    if let Some(rm) = g_row_med[gy] {
                        row_front_shift[row] = (((rm - med) / span).clamp(-1.0, 1.0)) * strength;
                    }
                }
                // Light 3-pass smoothing to suppress row-to-row jitter.
                for _ in 0..3 {
                    let prev = row_front_shift.clone();
                    for i in 1..rows.saturating_sub(1) {
                        row_front_shift[i] = 0.25 * prev[i - 1] + 0.5 * prev[i] + 0.25 * prev[i + 1];
                    }
                }
            }
        }
    }

    // Compute per-row local thickness envelope:
    // - Boxy (`roundness = 0`): nearly constant thickness across the height, gentle taper only on very narrow tips.
    // - Round (`roundness = 1`): thickness scales smoothly with local silhouette width `w^0.75` and subtle end taper.
    let mut local_thick = vec![None::<f32>; rows];
    for row in 0..rows {
        let Some(w) = row_w[row] else {
            continue;
        };
        let v = if rows == 1 {
            0.5
        } else {
            row as f32 / (rows - 1) as f32
        };
        let end_dist = (v.min(1.0 - v) * 2.0).clamp(0.0, 1.0); // 0 at top/bottom, 1 at center
        let boxy_factor = (0.72 + 0.28 * (w / 0.35).min(1.0)) * (0.90 + 0.10 * (end_dist / 0.08).min(1.0));
        let round_taper = (end_dist / 0.18).min(1.0).powf(0.32);
        let round_factor = (w.powf(0.75) * (0.35 + 0.65 * round_taper)).clamp(0.18, 1.0);
        let f = boxy_factor * (1.0 - roundness) + round_factor * roundness;
        local_thick[row] = Some(f.clamp(0.12, 1.0));
    }

    // Smooth occupied local thickness factors slightly.
    for _ in 0..2 {
        let prev = local_thick.clone();
        for i in 1..rows.saturating_sub(1) {
            if let (Some(a), Some(b_v), Some(c)) = (prev[i - 1], prev[i], prev[i + 1]) {
                local_thick[i] = Some(0.2 * a + 0.6 * b_v + 0.2 * c);
            }
        }
    }

    // Assemble raw `[back_z, front_z]`, then rescale globally so `max_front - min_back == thickness_ratio`
    // and shift so exact mid-depth is `0.0`.
    let mut raw_bounds = vec![None::<[f32; 2]>; rows];
    let mut min_z = f32::INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    for row in 0..rows {
        let Some(tf) = local_thick[row] else {
            continue;
        };
        let half = 0.5 * thickness_ratio * tf;
        let shift = row_front_shift[row].clamp(-0.35 * half, 0.35 * half);
        let bz = (-half + 0.35 * shift).min(half + shift - 1e-4);
        let fz = (half + shift).max(bz + 1e-4);
        min_z = min_z.min(bz);
        max_z = max_z.max(fz);
        raw_bounds[row] = Some([bz, fz]);
    }
    ensure!(
        min_z.is_finite() && max_z.is_finite() && max_z > min_z,
        "prior::predict produced no valid occupied rows"
    );

    let span = max_z - min_z;
    let scale = thickness_ratio / span;
    let mid = 0.5 * (min_z + max_z);
    for slot in &mut raw_bounds {
        if let Some([bz, fz]) = slot {
            *bz = (*bz - mid) * scale;
            *fz = (*fz - mid) * scale;
        }
    }
    Ok(raw_bounds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn rect_mask(w: u32, h: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            let inside = x >= x0 && x < x1 && y >= y0 && y < y1;
            Luma([if inside { 255 } else { 0 }])
        })
    }

    fn ellipse_mask(w: u32, h: u32, cx: f32, cy: f32, rx: f32, ry: f32) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            let dx = (x as f32 - cx) / rx;
            let dy = (y as f32 - cy) / ry;
            Luma([if dx * dx + dy * dy <= 1.0 { 255 } else { 0 }])
        })
    }

    fn sphere_depth(w: usize, h: usize, cx: f32, cy: f32, r: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; w * h];
        let cam_dist = 4.0 * (2.0 * r);
        let bg_z = -1.6 * (2.0 * r);
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 - cx) / r;
                let dy = (y as f32 - cy) / r;
                let r2 = dx * dx + dy * dy;
                let z = if r2 <= 1.0 {
                    r * (1.0 - r2).sqrt()
                } else {
                    bg_z
                };
                out[y * w + x] = 1.0 / (cam_dist - z);
            }
        }
        out
    }

    fn flat_disc_depth(w: usize, h: usize, cx: f32, cy: f32, r: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; w * h];
        let cam_dist = 4.0 * (2.0 * r);
        let bg_z = -1.6 * (2.0 * r);
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 - cx) / r;
                let dy = (y as f32 - cy) / r;
                let z = if dx * dx + dy * dy <= 1.0 {
                    0.05 * r
                } else {
                    bg_z
                };
                out[y * w + x] = 1.0 / (cam_dist - z);
            }
        }
        out
    }

    fn assert_bounds_invariants(pred: &Prediction, rows: usize) {
        assert_eq!(pred.bounds.len(), rows);
        assert!(pred.thickness_ratio.is_finite() && pred.thickness_ratio > 0.04);
        assert!((0.0..=1.0).contains(&pred.roundness));
        assert!((0.0..=1.0).contains(&pred.confidence));
        let mut min_b = f32::INFINITY;
        let mut max_f = f32::NEG_INFINITY;
        for b in pred.bounds.iter().flatten() {
            assert!(b[0].is_finite() && b[1].is_finite());
            assert!(b[1] >= b[0], "front_z must be >= back_z: {b:?}");
            min_b = min_b.min(b[0]);
            max_f = max_f.max(b[1]);
        }
        assert!(min_b.is_finite() && max_f.is_finite());
        assert!(
            (min_b + max_f).abs() < 1e-3,
            "bounds must be centered at mid-depth: min={min_b}, max={max_f}"
        );
        assert!(
            ((max_f - min_b) - pred.thickness_ratio).abs() < 1e-3,
            "bounds span ({}) must match thickness_ratio ({})",
            max_f - min_b,
            pred.thickness_ratio
        );
    }

    #[test]
    fn depth_features_and_predictions_are_strictly_affine_invariant() {
        let mask = ellipse_mask(160, 160, 80.0, 80.0, 44.0, 44.0);
        let d1 = sphere_depth(160, 160, 80.0, 80.0, 44.0);
        let d2: Vec<f32> = d1.iter().map(|&v| v * 37.5 - 12.25).collect();
        let p1 = predict(&mask, Some((&d1, 160, 160)), 64).expect("p1");
        let p2 = predict(&mask, Some((&d2, 160, 160)), 64).expect("p2");
        assert_bounds_invariants(&p1, 64);
        assert_bounds_invariants(&p2, 64);
        assert!(
            (p1.thickness_ratio - p2.thickness_ratio).abs() < 1e-3,
            "affine scale/shift changed thickness: {} vs {}",
            p1.thickness_ratio,
            p2.thickness_ratio
        );
        assert!(
            (p1.roundness - p2.roundness).abs() < 1e-3,
            "affine scale/shift changed roundness: {} vs {}",
            p1.roundness,
            p2.roundness
        );
    }

    #[test]
    fn depth_separates_plump_sphere_from_flat_disc_with_identical_silhouette() {
        let mask = ellipse_mask(180, 180, 90.0, 90.0, 50.0, 50.0);
        let d_sphere = sphere_depth(180, 180, 90.0, 90.0, 50.0);
        let d_disc = flat_disc_depth(180, 180, 90.0, 90.0, 50.0);

        let p_sphere = predict(&mask, Some((&d_sphere, 180, 180)), 64).expect("sphere");
        let p_disc = predict(&mask, Some((&d_disc, 180, 180)), 64).expect("disc");
        assert_bounds_invariants(&p_sphere, 64);
        assert_bounds_invariants(&p_disc, 64);

        // Sphere true thickness ratio is 1.0; flat disc is 0.05..0.15.
        assert!(
            p_sphere.thickness_ratio > 0.75 && p_sphere.thickness_ratio < 1.20,
            "sphere prediction out of expected range: {}",
            p_sphere.note
        );
        assert!(
            p_disc.thickness_ratio < 0.30,
            "flat disc prediction should be thin: {}",
            p_disc.note
        );
        assert!(
            p_sphere.roundness > 0.65 && p_disc.roundness < 0.45,
            "roundness should separate sphere ({:.2}) from flat disc ({:.2})",
            p_sphere.roundness,
            p_disc.roundness
        );
    }

    #[test]
    fn depth_separates_vertical_cylinder_from_flat_slab_with_identical_rect_silhouette() {
        let mask = rect_mask(180, 220, 50, 30, 130, 190);
        let w = 180usize;
        let h = 220usize;
        let r = 40.0f32;
        let cam_dist = 4.0 * (2.0 * r);
        let bg_z = -1.6 * (2.0 * r);
        let mut d_cyl = vec![0.0f32; w * h];
        let mut d_slab = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let inside = x >= 50 && x < 130 && y >= 30 && y < 190;
                let zc = if inside {
                    let u = ((x as f32 - 90.0) / r).clamp(-1.0, 1.0);
                    r * (1.0 - u * u).sqrt()
                } else {
                    bg_z
                };
                let zs = if inside { 0.15 * r } else { bg_z };
                d_cyl[y * w + x] = 1.0 / (cam_dist - zc);
                d_slab[y * w + x] = 1.0 / (cam_dist - zs);
            }
        }
        let p_cyl = predict(&mask, Some((&d_cyl, w, h)), 64).expect("cylinder");
        let p_slab = predict(&mask, Some((&d_slab, w, h)), 64).expect("slab");
        assert_bounds_invariants(&p_cyl, 64);
        assert_bounds_invariants(&p_slab, 64);

        assert!(
            p_cyl.thickness_ratio > 0.80 && p_cyl.thickness_ratio < 1.22,
            "vertical cylinder should predict ~1.0 thickness: {}",
            p_cyl.note
        );
        assert!(
            p_slab.thickness_ratio < 0.62 && p_slab.roundness < 0.35,
            "flat slab should predict flat/thinner than cylinder: {}",
            p_slab.note
        );
        assert!(
            p_cyl.roundness > p_slab.roundness + 0.35,
            "cylinder roundness ({:.2}) should strongly exceed slab ({:.2})",
            p_cyl.roundness,
            p_slab.roundness
        );
    }

    #[test]
    fn rejects_invalid_inputs_and_handles_degenerate_depth_gracefully() {
        let empty = GrayImage::new(64, 64);
        assert!(predict(&empty, None, 32).is_err());

        let valid = rect_mask(128, 128, 32, 24, 96, 104);
        assert!(predict(&valid, None, 0).is_err());
        assert!(predict(&valid, Some((&[1.0; 10], 16, 16)), 32).is_err());

        // Constant flat depth buffer has zero span -> falls back cleanly to Model S.
        let flat = vec![5.0f32; 64 * 64];
        let p = predict(&valid, Some((&flat, 64, 64)), 32).expect("graceful fallback");
        assert_bounds_invariants(&p, 32);
        assert!(p.note.contains("sil_only"), "expected fallback note, got {}", p.note);
    }

    #[test]
    fn boxy_vs_round_bounds_shape_and_multilobe_accuracy() {
        // 1. Compare row thickness profile of a flat slab vs sphere:
        //    slab should keep near-uniform thickness near top/bottom, sphere should taper smoothly.
        let r_mask = rect_mask(160, 200, 40, 20, 120, 180);
        let s_mask = ellipse_mask(160, 160, 80.0, 80.0, 50.0, 50.0);
        let s_dep = sphere_depth(160, 160, 80.0, 80.0, 50.0);
        let mut r_dep = vec![0.0f32; 160 * 200];
        for y in 0..200 {
            for x in 0..160 {
                let z = if (40..120).contains(&x) && (20..180).contains(&y) {
                    10.0
                } else {
                    -160.0
                };
                r_dep[y * 160 + x] = 1.0 / (360.0 - z);
            }
        }
        let p_rect = predict(&r_mask, Some((&r_dep, 160, 200)), 64).expect("rect");
        let p_sph = predict(&s_mask, Some((&s_dep, 160, 160)), 64).expect("sphere");
        assert_bounds_invariants(&p_rect, 64);
        assert_bounds_invariants(&p_sph, 64);

        let depth_at = |p: &Prediction, idx: usize| {
            let b = p.bounds[idx].unwrap();
            b[1] - b[0]
        };
        let rect_end_ratio = depth_at(&p_rect, 4) / depth_at(&p_rect, 32);
        let sph_end_ratio = depth_at(&p_sph, 4) / depth_at(&p_sph, 32);
        assert!(
            rect_end_ratio > sph_end_ratio + 0.15,
            "boxy slab end ratio ({rect_end_ratio:.2}) should stay flatter than sphere ({sph_end_ratio:.2})"
        );

        // 2. Unseen 3-lobe organic snowman/figurine (torso + head + side arms)
        let w = 180usize;
        let h = 220usize;
        let blobs: &[(f32, f32, f32, f32, f32, f32)] = &[
            (90.0, 138.0, 0.0, 34.0, 44.0, 32.0), // torso
            (90.0, 74.0, 2.0, 26.0, 26.0, 25.0),  // head
            (52.0, 132.0, 0.0, 14.0, 22.0, 13.0), // left arm
            (128.0, 132.0, 0.0, 14.0, 22.0, 13.0), // right arm
        ];
        // True intrinsic ratio: total width = (128+14) - (52-14) = 104 px; total depth = 64 px -> 0.615
        let true_ratio = 64.0f32 / 104.0f32;
        let cam_dist = 420.0f32;
        let bg_z = -180.0f32;
        let mut o_mask = GrayImage::new(w as u32, h as u32);
        let mut o_dep = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut best_z = f32::NEG_INFINITY;
                for &(cx, cy, cz, rx, ry, rz) in blobs {
                    let dx = (x as f32 - cx) / rx;
                    let dy = (y as f32 - cy) / ry;
                    let r2 = dx * dx + dy * dy;
                    if r2 <= 1.0 {
                        best_z = best_z.max(cz + rz * (1.0 - r2).sqrt());
                    }
                }
                if best_z.is_finite() {
                    o_mask.put_pixel(x as u32, y as u32, Luma([255]));
                    o_dep[y * w + x] = 1.0 / (cam_dist - best_z);
                } else {
                    o_dep[y * w + x] = 1.0 / (cam_dist - bg_z);
                }
            }
        }
        let p_org = predict(&o_mask, Some((&o_dep, w, h)), 64).expect("organic");
        assert_bounds_invariants(&p_org, 64);
        let org_err = (p_org.thickness_ratio - true_ratio).abs() / true_ratio;
        assert!(
            org_err < 0.25,
            "multi-lobe organic error {:.1}% >= 25% (pred={:.3}, true={:.3}): {}",
            org_err * 100.0,
            p_org.thickness_ratio,
            true_ratio,
            p_org.note
        );
        assert!(
            p_org.roundness > 0.65,
            "multi-lobe organic should predict high roundness: {}",
            p_org.note
        );

        // 3. Unseen cone/vase (surface of revolution: circular cross-section -> true ratio = 1.0)
        let mut v_mask = GrayImage::new(180, 220);
        let mut v_dep = vec![0.0f32; 180 * 220];
        for y in 0..220usize {
            let inside_y = (30..190).contains(&y);
            let t = ((y as f32 - 30.0) / 160.0).clamp(0.0, 1.0);
            let rad = 22.0 + 30.0 * (std::f32::consts::PI * t).sin().powf(0.8);
            for x in 0..180usize {
                let dx = x as f32 - 90.0;
                if inside_y && dx.abs() <= rad {
                    v_mask.put_pixel(x as u32, y as u32, Luma([255]));
                    let z = (rad * rad - dx * dx).max(0.0).sqrt();
                    v_dep[y * 180 + x] = 1.0 / (420.0 - z);
                } else {
                    v_dep[y * 180 + x] = 1.0 / (420.0 + 180.0);
                }
            }
        }
        let p_vase = predict(&v_mask, Some((&v_dep, 180, 220)), 64).expect("vase");
        assert_bounds_invariants(&p_vase, 64);
        let vase_err = (p_vase.thickness_ratio - 1.0).abs();
        let sph_err = (p_sph.thickness_ratio - 1.0).abs();
        let mut errs = [org_err, vase_err, sph_err];
        errs.sort_by(f32::total_cmp);
        assert!(
            errs[1] < 0.20,
            "unseen 3D shape suite median error {:.1}% >= 20% (org={:.1}%, vase={:.1}%, sph={:.1}%)",
            errs[1] * 100.0,
            org_err * 100.0,
            vase_err * 100.0,
            sph_err * 100.0
        );
    }
}
