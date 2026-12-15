//! Conservative, affine-invariant x–z slant / correlation solver from two
//! approximately orthographic 90° views (+Z front seeing (x,y), +X side seeing (-z,y))
//! plus one affine-ambiguous front inverse-depth map d(x,y) ≈ a * z_front(x,y) + b (a > 0).
//!
//! Design invariant: fail closed (zero slant) whenever affine identifiability,
//! single-piece convexity, or cross-row sign/model consensus is not established.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectReason {
    InsufficientValidRows,
    FlatOrWeakDepth,
    RoundedOrAxisAligned,
    UnidentifiableSingleFace,
    SignDisagreement,
    NonConvexOrLowFit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvelopeKind {
    None,
    ObliqueEllipse,
    ObliqueBox,
}

#[derive(Debug, Clone, Copy)]
pub struct SlantEstimate {
    /// Accepted oblique cross-section model (EnvelopeKind::None when failed closed).
    pub kind: EnvelopeKind,
    /// Rejection reason when kind == EnvelopeKind::None.
    pub reject: Option<RejectReason>,
    /// Correlation sign (+1: +x correlates with +z; -1: +x correlates with -z; 0: rejected).
    pub sign: f32,
    /// Conservative ellipse correlation rho in [-0.88, 0.88] (0 when rejected).
    pub rho: f32,
    /// Conservative wedge boundary touch points (alpha_x, alpha_z) in [-0.72, 0.72].
    pub alpha_x: f32,
    pub alpha_z: f32,
    /// Actionable confidence score in [0, 1] (0 when rejected).
    pub confidence: f32,
    /// Diagnostics for caller telemetry.
    pub valid_rows: usize,
    pub solid_rows: usize,
    pub total_rows: usize,
    pub med_r2_ellipse: f32,
    pub med_r2_wedge: f32,
    pub sign_agreement: f32,
}

impl SlantEstimate {
    fn rejected(
        reason: RejectReason,
        valid_rows: usize,
        solid_rows: usize,
        total_rows: usize,
        med_r2_ellipse: f32,
        med_r2_wedge: f32,
        sign_agreement: f32,
    ) -> Self {
        Self {
            kind: EnvelopeKind::None,
            reject: Some(reason),
            sign: 0.0,
            rho: 0.0,
            alpha_x: 0.0,
            alpha_z: 0.0,
            confidence: 0.0,
            valid_rows,
            solid_rows,
            total_rows,
            med_r2_ellipse,
            med_r2_wedge,
            sign_agreement,
        }
    }

    /// Test whether normalized visual-hull coordinate (tx, tz) in [-1, 1]^2 lies inside
    /// the inferred conservative oblique cross-section envelope.
    ///
    /// When `row_has_gaps` is true (multi-segment articulated rows such as legs/limbs),
    /// only the off-axis side band is enforced so phantom cross-intersections at (-1,+s)/(+1,-s)
    /// are pruned without clipping genuine limbs at the extreme diagonal tips (+1,+s)/(-1,-s).
    ///
    /// Guarantees:
    /// 1. When rejected (EnvelopeKind::None), returns true for all (tx, tz) in [-1, 1]^2.
    /// 2. Always preserves exact front projection tx in [-1, 1] and side projection tz in [-1, 1].
    #[inline]
    pub fn contains_normalized(&self, tx: f32, tz: f32, row_has_gaps: bool) -> bool {
        match self.kind {
            EnvelopeKind::None => true,
            EnvelopeKind::ObliqueEllipse => {
                let r = self.rho;
                if row_has_gaps {
                    // Side band bounding the inscribed ellipse: max |tx - s*tz| = sqrt(2*(1-|r|))
                    let band = (2.0 * (1.0 - r.abs())).max(0.08).sqrt() * 1.06;
                    (tx - self.sign * tz).abs() <= band
                } else {
                    let rhs = (1.0 - r * r).max(0.06) * 1.12;
                    (tx * tx - 2.0 * r * tx * tz + tz * tz) <= rhs
                }
            }
            EnvelopeKind::ObliqueBox => {
                // Exact 4-face inscribed rotated rectangle in [-1, 1]^2 with conservative safety margin:
                // 1) Side/width faces (cutting opposite empty side corners (-1,+s) and (+1,-s)):
                //      |(1 + |az|)*tx - s*(1 + |ax|)*tz| <= (1 - |ax*az|) + margin
                // 2) End-cap faces (cutting opposite empty tip corners (+1,+s) and (-1,-s)):
                //      |(1 - |az|)*tx + s*(1 - |ax|)*tz| <= (1 - |ax*az|) + margin
                let ax = self.alpha_x.abs();
                let az = self.alpha_z.abs();
                let s = self.sign;
                let rhs = (1.0 - ax * az) + 0.08 + 0.14 * (1.0 - self.confidence);
                let side_ok = ((1.0 + az) * tx - s * (1.0 + ax) * tz).abs() <= rhs;
                if row_has_gaps {
                    side_ok
                } else {
                    let cap_ok = ((1.0 - az) * tx + s * (1.0 - ax) * tz).abs() <= rhs;
                    side_ok && cap_ok
                }
            }
        }
    }
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        for r in col + 1..3 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let d = a[col][col];
        for r in col + 1..3 {
            let f = a[r][col] / d;
            for k in col..3 {
                a[r][k] -= f * a[col][k];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 3];
    for r in (0..3).rev() {
        let mut s = b[r];
        for k in r + 1..3 {
            s -= a[r][k] * x[k];
        }
        x[r] = s / a[r][r];
        if !x[r].is_finite() {
            return None;
        }
    }
    Some(x)
}

fn weighted_median(items: &[(f64, f64)]) -> f64 {
    if items.is_empty() {
        return 0.0;
    }
    let mut v = items.to_vec();
    v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let half = 0.5 * v.iter().map(|p| p.1).sum::<f64>();
    let mut acc = 0.0;
    for (val, w) in v {
        acc += w;
        if acc >= half {
            return val;
        }
    }
    0.0
}

fn fit_ols3(xs: &[f64], f1: &[f64], f2: &[f64], y: &[f64]) -> Option<([f64; 3], f64)> {
    let n = xs.len();
    if n < 6 {
        return None;
    }
    let mut ata = [[0.0f64; 3]; 3];
    let mut aty = [0.0f64; 3];
    let mut y_sum = 0.0;
    for i in 0..n {
        let v = [1.0, f1[i], f2[i]];
        let yi = y[i];
        y_sum += yi;
        for r in 0..3 {
            aty[r] += v[r] * yi;
            for c in 0..3 {
                ata[r][c] += v[r] * v[c];
            }
        }
    }
    let coef = solve_3x3(ata, aty)?;
    let y_mean = y_sum / n as f64;
    let mut ss_res = 0.0;
    let mut ss_tot = 0.0;
    for i in 0..n {
        let pred = coef[0] + coef[1] * f1[i] + coef[2] * f2[i];
        let er = y[i] - pred;
        let dt = y[i] - y_mean;
        ss_res += er * er;
        ss_tot += dt * dt;
    }
    let r2 = if ss_tot > 1e-12 {
        (1.0 - ss_res / ss_tot).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    Some((coef, r2))
}

#[derive(Clone, Copy)]
struct RowFit {
    rho_e: f64,
    r2_e: f64,
    alpha_x: f64,
    alpha_z: f64,
    r2_w: f64,
    weight: f64,
}

/// Estimate bounded x–z slant/correlation from front (+Z) mask, side (+X, u=-z) mask,
/// and affine-ambiguous front inverse-depth map (higher value = closer to +Z camera).
pub fn estimate_xz_slant(
    front_mask: &[u8],
    side_mask: &[u8],
    w: usize,
    h: usize,
    depth: &[f32],
    dw: usize,
    dh: usize,
) -> SlantEstimate {
    if w < 16
        || h < 16
        || dw < 2
        || dh < 2
        || front_mask.len() != w * h
        || side_mask.len() != w * h
        || depth.len() != dw * dh
    {
        return SlantEstimate::rejected(
            RejectReason::InsufficientValidRows,
            0,
            0,
            0,
            0.0,
            0.0,
            0.0,
        );
    }

    // Sample depth onto (w, h) grid with bilinear lookup
    let sample_d = |ix: usize, iy: usize| -> f64 {
        let fx = (ix as f64 / (w - 1) as f64) * (dw - 1) as f64;
        let fy = (iy as f64 / (h - 1) as f64) * (dh - 1) as f64;
        let x0 = (fx.floor() as usize).min(dw - 1);
        let y0 = (fy.floor() as usize).min(dh - 1);
        let x1 = (x0 + 1).min(dw - 1);
        let y1 = (y0 + 1).min(dh - 1);
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;
        let a = depth[y0 * dw + x0] as f64 * (1.0 - tx) + depth[y0 * dw + x1] as f64 * tx;
        let b = depth[y1 * dw + x0] as f64 * (1.0 - tx) + depth[y1 * dw + x1] as f64 * tx;
        a * (1.0 - ty) + b * ty
    };

    // Measure foreground depth spread for flat-depth guard
    let mut fg_depths = Vec::with_capacity(w * h / 4);
    for iy in 0..h {
        for ix in 0..w {
            if front_mask[iy * w + ix] > 0 {
                let d = sample_d(ix, iy);
                if d.is_finite() {
                    fg_depths.push(d);
                }
            }
        }
    }
    if fg_depths.len() < 64 {
        return SlantEstimate::rejected(
            RejectReason::InsufficientValidRows,
            0,
            0,
            0,
            0.0,
            0.0,
            0.0,
        );
    }
    fg_depths.sort_unstable_by(f64::total_cmp);
    let d_iqr = fg_depths[fg_depths.len() * 90 / 100] - fg_depths[fg_depths.len() * 10 / 100];
    if d_iqr < 1e-4 {
        return SlantEstimate::rejected(RejectReason::FlatOrWeakDepth, 0, 0, 0, 0.0, 0.0, 0.0);
    }

    let mut total_rows = 0usize;
    let mut solid_rows = 0usize;
    let mut single_face_rows = 0usize;
    let mut low_fit_rows = 0usize;
    let mut fits: Vec<RowFit> = Vec::new();
    let mut all_r2_e = Vec::new();
    let mut all_r2_w = Vec::new();

    // Preallocate row scratch buffers
    let mut tx_buf = Vec::with_capacity(w);
    let mut arch_buf = Vec::with_capacity(w);
    let mut dv_buf = Vec::with_capacity(w);
    let mut fl_buf = Vec::with_capacity(w);
    let mut fr_buf = Vec::with_capacity(w);

    for iy in 0..h {
        let f_row = &front_mask[iy * w..(iy + 1) * w];
        let s_row = &side_mask[iy * w..(iy + 1) * w];
        let (mut fx0, mut fx1, mut f_cnt, mut f_gaps) = (usize::MAX, 0usize, 0usize, 0usize);
        let mut prev_on = false;
        for (ix, &m) in f_row.iter().enumerate() {
            let on = m > 0;
            if on {
                if fx0 == usize::MAX {
                    fx0 = ix;
                }
                fx1 = ix;
                f_cnt += 1;
                if !prev_on && f_cnt > 1 {
                    f_gaps += 1;
                }
            }
            prev_on = on;
        }
        let (mut sx0, mut sx1, mut s_cnt, mut s_gaps) = (usize::MAX, 0usize, 0usize, 0usize);
        prev_on = false;
        for (iu, &m) in s_row.iter().enumerate() {
            let on = m > 0;
            if on {
                if sx0 == usize::MAX {
                    sx0 = iu;
                }
                sx1 = iu;
                s_cnt += 1;
                if !prev_on && s_cnt > 1 {
                    s_gaps += 1;
                }
            }
            prev_on = on;
        }
        if f_cnt < 12 || s_cnt < 12 {
            continue;
        }
        total_rows += 1;
        // Estimate slant strictly on single-span rows (no holes/handles/legs poisoning the fit)
        if f_gaps > 0 || s_gaps > 0 {
            continue;
        }
        solid_rows += 1;

        let wf = (fx1 - fx0 + 1) as f64;
        let ws = (sx1 - sx0 + 1) as f64;
        let aspect = wf / ws;
        if !(0.28..=3.6).contains(&aspect) {
            continue;
        }
        // Trim 2px from each silhouette edge to exclude monocular mask-bleed artifacts
        let pad = 2usize.min((fx1 - fx0) / 6);
        let x_start = fx0 + pad;
        let x_end = fx1.saturating_sub(pad);
        if x_end <= x_start + 7 {
            continue;
        }
        let xc = 0.5 * (fx0 as f64 + fx1 as f64);
        let hx = 0.5 * (fx1 as f64 - fx0 as f64);

        tx_buf.clear();
        arch_buf.clear();
        dv_buf.clear();
        let (mut d_min, mut d_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for ix in x_start..=x_end {
            let tx = ((ix as f64 - xc) / hx).clamp(-0.98, 0.98);
            let d = sample_d(ix, iy);
            if !d.is_finite() {
                continue;
            }
            tx_buf.push(tx);
            arch_buf.push((1.0 - tx * tx).max(0.0).sqrt());
            dv_buf.push(d);
            if d < d_min {
                d_min = d;
            }
            if d > d_max {
                d_max = d;
            }
        }
        if dv_buf.len() < 8 || (d_max - d_min) < 0.08 * d_iqr {
            continue;
        }

        // Pure 1-face linear fit R^2 (Theorem 2: single tilted face is affine-unidentifiable!)
        let n_pts = tx_buf.len();
        let (mut mx, mut md) = (0.0, 0.0);
        for i in 0..n_pts {
            mx += tx_buf[i];
            md += dv_buf[i];
        }
        mx /= n_pts as f64;
        md /= n_pts as f64;
        let (mut sxx, mut sxd, mut sdd) = (0.0, 0.0, 0.0);
        for i in 0..n_pts {
            let dx = tx_buf[i] - mx;
            let dd = dv_buf[i] - md;
            sxx += dx * dx;
            sxd += dx * dd;
            sdd += dd * dd;
        }
        let r2_lin = if sxx > 1e-12 && sdd > 1e-12 {
            (sxd * sxd / (sxx * sdd)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Model E: d(tx) ≈ b0 + b1*tx + b2*sqrt(1 - tx^2)
        let Some(([_, b1, b2], r2_e)) = fit_ols3(&tx_buf, &tx_buf, &arch_buf, &dv_buf) else {
            continue;
        };

        // Model W: 2-face convex tent peaking strictly inside (-0.85, +0.85) with positive drops on BOTH sides
        let mut best_r2_w = -1.0f64;
        let mut best_xk = 0.0f64;
        let mut best_cl = 0.0f64;
        let mut best_cr = 0.0f64;
        fl_buf.resize(n_pts, 0.0);
        fr_buf.resize(n_pts, 0.0);
        for k in -17..=17 {
            let xk = k as f64 * 0.05; // [-0.85, +0.85]
            let inv_l = -1.0 / (xk + 1.0);
            let inv_r = -1.0 / (1.0 - xk);
            let (mut nl, mut nr) = (0usize, 0usize);
            for i in 0..n_pts {
                let t = tx_buf[i];
                if t < xk {
                    fl_buf[i] = (xk - t) * inv_l;
                    fr_buf[i] = 0.0;
                    nl += 1;
                } else {
                    fl_buf[i] = 0.0;
                    fr_buf[i] = (t - xk) * inv_r;
                    nr += 1;
                }
            }
            if nl < 2 || nr < 2 {
                continue;
            }
            if let Some(([_, cl, cr], r2_w)) = fit_ols3(&tx_buf, &fl_buf, &fr_buf, &dv_buf) {
                if cl > 0.0 && cr > 0.0 && r2_w > best_r2_w {
                    best_r2_w = r2_w;
                    best_xk = xk;
                    best_cl = cl;
                    best_cr = cr;
                }
            }
        }

        all_r2_e.push((r2_e.max(0.0), wf));
        all_r2_w.push((best_r2_w.max(0.0), wf));

        // Theorem 2 affine identifiability gate:
        // 1. Must exhibit genuine convex turnover beyond a single flat tilted plane (r2_best - r2_lin >= 0.08, r2_lin <= 0.88).
        // 2. Must have positive convexity b2 > 0, and either a smooth bounded ellipse fit (r2_e >= 0.90, |rho_e| <= 0.84)
        //    OR an interior 2-face peak (|xk| <= 0.72) with meaningful recession on BOTH sides (min_drop >= 0.08).
        let r2_best = r2_e.max(best_r2_w);
        if b2 <= 1e-6 || r2_lin > 0.94 || (r2_best - r2_lin) < 0.05 {
            single_face_rows += 1;
            continue;
        }
        let rho_e = (b1 / b1.hypot(b2)).clamp(-0.92, 0.92);
        let smooth_ell_ok = r2_e >= 0.92 && rho_e.abs() <= 0.84 && r2_e >= best_r2_w - 0.01;
        let min_drop_frac = if best_cl + best_cr > 1e-9 {
            best_cl.min(best_cr) / (best_cl + best_cr)
        } else {
            0.0
        };
        let wedge_ok = best_r2_w >= 0.72 && best_xk.abs() <= 0.72 && min_drop_frac >= 0.08;
        if !smooth_ell_ok && !wedge_ok {
            single_face_rows += 1;
            continue;
        }
        if r2_best < 0.72 {
            low_fit_rows += 1;
            continue;
        }
        // For smooth ellipses whose peak is near 0.72..0.82 where a coarse wedge drops near the border,
        // fall back to analytical ellipse peak/asymmetry (rho_e) when Model E strictly dominates Model W.
        let (alpha_x, alpha_z) = if wedge_ok {
            (
                best_xk,
                ((best_cl - best_cr) / (best_cl + best_cr)).clamp(-0.92, 0.92),
            )
        } else {
            (rho_e, rho_e)
        };
        fits.push(RowFit {
            rho_e,
            r2_e: r2_e.max(0.0),
            alpha_x,
            alpha_z,
            r2_w: best_r2_w.max(0.0),
            weight: wf,
        });
    }

    let med_r2_e = weighted_median(&all_r2_e) as f32;
    let med_r2_w = weighted_median(&all_r2_w) as f32;

    if solid_rows < 6 || fits.len() < 5 {
        let reason = if single_face_rows > low_fit_rows && single_face_rows >= 4 {
            RejectReason::UnidentifiableSingleFace
        } else if low_fit_rows >= 4 {
            RejectReason::NonConvexOrLowFit
        } else {
            RejectReason::InsufficientValidRows
        };
        return SlantEstimate::rejected(
            reason,
            fits.len(),
            solid_rows,
            total_rows,
            med_r2_e,
            med_r2_w,
            0.0,
        );
    }
    if (fits.len() as f64) < 0.40 * (solid_rows as f64) {
        let reason = if single_face_rows >= low_fit_rows {
            RejectReason::UnidentifiableSingleFace
        } else {
            RejectReason::NonConvexOrLowFit
        };
        return SlantEstimate::rejected(
            reason,
            fits.len(),
            solid_rows,
            total_rows,
            med_r2_e,
            med_r2_w,
            0.0,
        );
    }

    let rho_w: Vec<(f64, f64)> = fits.iter().map(|f| (f.rho_e, f.weight)).collect();
    let ax_w: Vec<(f64, f64)> = fits.iter().map(|f| (f.alpha_x, f.weight)).collect();
    let az_w: Vec<(f64, f64)> = fits.iter().map(|f| (f.alpha_z, f.weight)).collect();
    let r2e_w: Vec<(f64, f64)> = fits.iter().map(|f| (f.r2_e, f.weight)).collect();
    let r2w_w: Vec<(f64, f64)> = fits.iter().map(|f| (f.r2_w, f.weight)).collect();

    let rho_med = weighted_median(&rho_w);
    let ax_med = weighted_median(&ax_w);
    let az_med = weighted_median(&az_w);
    let valid_r2_e = weighted_median(&r2e_w) as f32;
    let valid_r2_w = weighted_median(&r2w_w) as f32;

    // Deadzone for rounded / axis-aligned objects (spheres, cylinders, apples, pears, head-on boxes)
    if rho_med.abs() < 0.22 || ax_med.abs() < 0.14 || az_med.abs() < 0.14 {
        return SlantEstimate::rejected(
            RejectReason::RoundedOrAxisAligned,
            fits.len(),
            solid_rows,
            total_rows,
            valid_r2_e,
            valid_r2_w,
            0.0,
        );
    }

    // Tri-signal sign agreement: ellipse slant, peak location, and edge-drop asymmetry MUST agree!
    // Immediately rejects asymmetric single-side protrusions (e.g. mug handle, L-brackets).
    let s = rho_med.signum();
    if ax_med.signum() != s || az_med.signum() != s {
        return SlantEstimate::rejected(
            RejectReason::SignDisagreement,
            fits.len(),
            solid_rows,
            total_rows,
            valid_r2_e,
            valid_r2_w,
            0.0,
        );
    }

    // Cross-row consistency: require >= 75% of tilted rows to agree on sign AND avoid wild flip
    let mut w_agree = 0.0;
    let mut w_tot = 0.0;
    let mut w_tri_agree = 0.0;
    for f in &fits {
        if f.rho_e.abs() >= 0.12 {
            w_tot += f.weight;
            if f.rho_e.signum() == s {
                w_agree += f.weight;
                if f.alpha_x.signum() == s && f.alpha_z.signum() == s {
                    w_tri_agree += f.weight;
                }
            }
        }
    }
    let sign_agreement = if w_tot > 0.0 {
        (w_agree / w_tot) as f32
    } else {
        0.0
    };
    let tri_agreement = if w_tot > 0.0 {
        (w_tri_agree / w_tot) as f32
    } else {
        0.0
    };
    if sign_agreement < 0.75 || tri_agreement < 0.55 {
        return SlantEstimate::rejected(
            RejectReason::SignDisagreement,
            fits.len(),
            solid_rows,
            total_rows,
            valid_r2_e,
            valid_r2_w,
            sign_agreement,
        );
    }

    // Overall convex fit quality gate
    let best_r2 = valid_r2_e.max(valid_r2_w);
    if best_r2 < 0.80 {
        return SlantEstimate::rejected(
            RejectReason::NonConvexOrLowFit,
            fits.len(),
            solid_rows,
            total_rows,
            valid_r2_e,
            valid_r2_w,
            sign_agreement,
        );
    }

    // Confidence in [0, 1] from fit R^2, valid-row ratio, and cross-row tri-signal agreement
    let fit_q = ((best_r2 - 0.78) / 0.18).clamp(0.0, 1.0);
    let cov_q = (((fits.len() as f32 / solid_rows as f32) - 0.35) / 0.40).clamp(0.0, 1.0);
    let agr_q = ((sign_agreement - 0.70) / 0.25).clamp(0.0, 1.0);
    let confidence = (fit_q * cov_q * agr_q).clamp(0.15, 1.0);

    // Choose conservative envelope model:
    // Use sharp ObliqueBox ONLY when 2-face wedge decisively beats smooth ellipse fit
    // AND the smooth ellipse fit itself is not already near-exact (< 0.95);
    // otherwise use smooth ObliqueEllipse (strictly safer on organic/curved bodies).
    let kind = if valid_r2_w >= valid_r2_e + 0.04 && valid_r2_e < 0.95 && valid_r2_w >= 0.94 {
        EnvelopeKind::ObliqueBox
    } else {
        EnvelopeKind::ObliqueEllipse
    };

    // Bounded, confidence-damped conservative estimates (never collapse to zero thickness!)
    let damp = 0.75 + 0.25 * confidence as f64;
    let rho = (rho_med * damp).clamp(-0.84, 0.84) as f32;
    let alpha_x = (ax_med * damp).clamp(-0.68, 0.68) as f32;
    let alpha_z = (az_med * damp).clamp(-0.68, 0.68) as f32;

    SlantEstimate {
        kind,
        reject: None,
        sign: s as f32,
        rho,
        alpha_x,
        alpha_z,
        confidence,
        valid_rows: fits.len(),
        solid_rows,
        total_rows,
        med_r2_ellipse: valid_r2_e,
        med_r2_wedge: valid_r2_w,
        sign_agreement,
    }
}

#[test]
fn paired_section_uses_shape_not_absolute_depth_or_a_single_face() {
    // Parallel projection of an ellipse with the same extent on both axes.
    let n = 96;
    let mut mask = vec![0u8; n * n];
    let mut depth = vec![0f32; n * n];
    for y in 16..80 {
        for x in 8..88 {
            mask[x + y * n] = 255;
        }
    }
    let mut fit = |rho: f64, scale: f64, shift: f64, curved: bool| {
        for (i, d) in depth.iter_mut().enumerate() {
            let u = ((i % n) as f64 - 47.5) / 40.;
            let z = if curved {
                ((1. - rho * rho) * (1. - u * u)).max(0.).sqrt()
            } else {
                0.
            };
            *d = (shift + scale * (rho * u + z)) as f32;
        }
        estimate_xz_slant(&mask, &mask, n, n, &depth, n, n)
    };
    let first = fit(0.76, 1., 0., true);
    let next = fit(0.76, 0.35, -4., true);
    assert_eq!(first.kind, EnvelopeKind::ObliqueEllipse);
    assert!((first.rho - next.rho).abs() < 1e-4);
    assert!(first.rho > 0.45 && fit(-0.76, 1., 0., true).rho < -0.45);
    assert_eq!(fit(0.7, 1., 1., false).kind, EnvelopeKind::None);
    assert_eq!(fit(0., 1., 1., false).kind, EnvelopeKind::None);
}
