use super::{contour::check_silhouette_axes, eval_p, OrthoSupport, PlanarGuard};
/// Purely geometric verification of orthogonal face scale `lambda`, convex lower envelope,
/// silhouette-edge ridge alignment, and rim-pinned opposing parallel back planes.
pub(super) fn analyze_oblique_geometry(
    out: &mut PlanarGuard,
    planes: &[[f64; 3]; 3],
    p_cnt: &[usize; 3],
    pts: &[(f64, f64, f64)],
    sst: f64,
    contour: &[[f32; 2]],
    poly: &[[f32; 2]],
    diag: f32,
    inside: &[bool],
    w: usize,
    h: usize,
) {
    let n_pts = pts.len().max(1) as f64;
    let fracs = [
        p_cnt[0] as f64 / n_pts,
        p_cnt[1] as f64 / n_pts,
        p_cnt[2] as f64 / n_pts,
    ];
    let sw = w.saturating_sub(5).max(1) as f64;
    let sh = h.saturating_sub(5).max(1) as f64;
    let asp = out.aspect as f64;

    // Collect orthogonal pairs among supported faces: N_i · N_j = 0  <=>  lambda^2 * (g_i · g_j) + 1 = 0
    let mut ortho_pairs: Vec<(usize, usize, f64)> = Vec::new();
    for (i, j) in [(0usize, 1usize), (1, 2), (2, 0)] {
        if fracs[i] < 0.05 || fracs[j] < 0.05 {
            continue;
        }
        // Require distinct gradients (avoid near-parallel slices)
        let dg = (planes[i][0] - planes[j][0]).hypot(planes[i][1] - planes[j][1]);
        if dg < 0.35 {
            continue;
        }
        let dot = planes[i][0] * planes[j][0] + planes[i][1] * planes[j][1];
        if dot < -0.10 {
            let lam = 1.0 / (-dot).sqrt();
            if lam.is_finite() && lam > 0.02 && lam < 4.0 {
                ortho_pairs.push((i, j, lam));
            }
        }
    }
    if ortho_pairs.is_empty() {
        return;
    }

    // Helper: compute robust 2nd-percentile outer-contour rim offsets `c_back[k]` for active planes `act`
    // (uses strictly the outer contour so interior through-holes cannot contaminate back-plane offsets).
    let solve_rim_back = |act: &[usize], lam: f64| -> ([f64; 3], f64, f64) {
        let mut rim_vals: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for &[cx, cy] in contour {
            let (px, py) = (cx as f64, cy as f64);
            let zf = act
                .iter()
                .map(|&c| eval_p(&planes[c], px, py))
                .fold(f64::INFINITY, f64::min);
            for &c in act {
                rim_vals[c].push(zf - (planes[c][0] * px + planes[c][1] * py));
            }
        }
        let mut cb = [0.0f64; 3];
        for &c in act {
            if !rim_vals[c].is_empty() {
                rim_vals[c].sort_by(f64::total_cmp);
                // The second percentile limits the influence of pixel staircasing.
                let q = (rim_vals[c].len() / 50).min(rim_vals[c].len() - 1);
                cb[c] = rim_vals[c][q];
            }
        }
        let (mut f_min, mut f_max, mut z_lo, mut z_hi) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        for y in 2..h - 2 {
            let py = (0.5 - (y - 2) as f64 / sh) * asp;
            for x in 2..w - 2 {
                if !inside[y * w + x] {
                    continue;
                }
                let px = (x - 2) as f64 / sw - 0.5;
                let zf = act
                    .iter()
                    .map(|&c| eval_p(&planes[c], px, py))
                    .fold(f64::INFINITY, f64::min);
                let zb = act
                    .iter()
                    .map(|&c| planes[c][0] * px + planes[c][1] * py + cb[c])
                    .fold(f64::NEG_INFINITY, f64::max);
                f_min = f_min.min(zf);
                f_max = f_max.max(zf);
                z_hi = z_hi.max(zf);
                z_lo = z_lo.min(zb.min(zf));
            }
        }
        (
            cb,
            ((f_max - f_min) * lam).max(0.0),
            ((z_hi - z_lo) * lam).max(0.0),
        )
    };

    // Case A: All 3 pairs orthogonal (overdetermined 3-equation trihedral corner)
    if ortho_pairs.len() == 3 {
        let mut lams = [ortho_pairs[0].2, ortho_pairs[1].2, ortho_pairs[2].2];
        lams.sort_by(f64::total_cmp);
        let spread = lams[2] / lams[0].max(1e-6);
        let lam_geom = (lams[0] * lams[1] * lams[2]).cbrt();
        out.lambda = lam_geom as f32;
        out.lambda_spread = spread as f32;

        // Verify convex lower-envelope consistency (rejects concave inside corners & recessed bays)
        // Use 92%-trimmed squared residual so small raised bosses (~4% area) do not trigger false rejection.
        let mut sq_min: Vec<f64> = pts
            .iter()
            .map(|&(px, py, zv)| {
                let z_env = (0..3)
                    .map(|c| eval_p(&planes[c], px, py))
                    .fold(f64::INFINITY, f64::min);
                (zv - z_env).powi(2)
            })
            .collect();
        sq_min.sort_by(f64::total_cmp);
        let keep_n = (sq_min.len() * 92 / 100).max(1);
        let trim_ss: f64 = sq_min[..keep_n].iter().sum();
        let r2_convex = 1.0 - (trim_ss * (sq_min.len() as f64 / keep_n as f64)) / sst.max(1e-9);

        // Verify 2D silhouette edges align with the 3 scale-invariant plane-ridge directions
        // AND appear in opposing parallel pairs (rejects corner-cut pyramids / tetrahedra).
        let mut ridge_axes = Vec::with_capacity(3);
        for (i, j) in [(0usize, 1usize), (1, 2), (2, 0)] {
            let (dp, dq) = (planes[i][0] - planes[j][0], planes[i][1] - planes[j][1]);
            let l = dp.hypot(dq);
            if l > 1e-6 {
                ridge_axes.push([-dq / l, dp / l]);
            }
        }
        let (align_frac, par_pairs) = check_silhouette_axes(poly, &ridge_axes, diag);
        out.axis_align_frac = align_frac;
        out.parallel_pairs = par_pairs;

        if spread <= 1.38 && r2_convex >= 0.88 && align_frac >= 0.78 && par_pairs >= 2 {
            let (cb, front_d, total_d) = solve_rim_back(&[0, 1, 2], lam_geom);
            if front_d >= 0.15 && total_d >= front_d && total_d <= 2.4 {
                out.ortho = OrthoSupport::OrthoBox3;
                out.active_planes = [true, true, true];
                out.c_back = [cb[0] as f32, cb[1] as f32, cb[2] as f32];
                out.geom_front_span = front_d as f32;
                out.geom_total_depth = total_d as f32;
                let s_sp = ((1.42 - spread) / 0.35).clamp(0.0, 1.0) as f32;
                let s_cv = ((r2_convex - 0.84) / 0.14).clamp(0.0, 1.0) as f32;
                let s_ax = ((align_frac - 0.72) / 0.24).clamp(0.0, 1.0);
                out.ortho_conf = (0.70 + 0.30 * (s_sp * s_cv * s_ax).cbrt()).clamp(0.70, 1.0);
                out.reason = "orthogonal_3face_parallelepiped";
                return;
            }
        }
        // Even if silhouette parallelism failed (e.g., corner-cut pyramid/tetrahedron),
        // consistent 3-face orthogonality still calibrates the visible front relief scale
        if spread <= 1.45 {
            let (_cb, front_d, _td) = solve_rim_back(&[0, 1, 2], lam_geom);
            if front_d >= 0.15 && front_d <= 1.6 {
                out.ortho = OrthoSupport::PartialFrontScale;
                out.geom_front_span = front_d as f32;
                out.ortho_conf = ((1.50 - spread) / 0.45).clamp(0.35, 0.85) as f32;
            }
        }
        return;
    }

    // Case B: 1 or 2 orthogonal pairs (pure 2-face oblique prism OR sloped wedge / camera with side wall)
    let mut lams: Vec<f64> = ortho_pairs.iter().map(|t| t.2).collect();
    lams.sort_by(f64::total_cmp);
    let spread = lams[lams.len() - 1] / lams[0].max(1e-6);
    if lams.len() == 2 && spread > 1.45 {
        return;
    }
    let lam = if lams.len() == 2 {
        (lams[0] * lams[1]).sqrt()
    } else {
        lams[0]
    };
    out.lambda = lam as f32;
    out.lambda_spread = spread as f32;

    // Check if this is a clean 2-face orthogonal prism (2 dominant orthogonal faces + negligible 3rd face)
    if ortho_pairs.len() == 1 {
        let (i, j, _) = ortho_pairs[0];
        let k_rem = 3 - i - j;
        if fracs[i] >= 0.14 && fracs[j] >= 0.14 && fracs[k_rem] < 0.08 {
            // Verify convex lower envelope of the 2 faces + silhouette alignment with ridge & its orthogonal
            let mut sq_min: Vec<f64> = pts
                .iter()
                .map(|&(px, py, zv)| {
                    let z_env = eval_p(&planes[i], px, py).min(eval_p(&planes[j], px, py));
                    (zv - z_env).powi(2)
                })
                .collect();
            sq_min.sort_by(f64::total_cmp);
            let keep_n = (sq_min.len() * 92 / 100).max(1);
            let trim_ss: f64 = sq_min[..keep_n].iter().sum();
            let r2_conv2 = 1.0 - (trim_ss * (sq_min.len() as f64 / keep_n as f64)) / sst.max(1e-9);

            let (dp, dq) = (planes[i][0] - planes[j][0], planes[i][1] - planes[j][1]);
            let l = dp.hypot(dq);
            if l > 1e-6 && r2_conv2 >= 0.90 {
                // 2D axes for a pure-yaw 2-face prism: ridge direction v_r AND perpendicular horizon direction
                let axes2 = [[-dq / l, dp / l], [dp / l, dq / l]];
                let (align_frac, par_pairs) = check_silhouette_axes(poly, &axes2, diag);
                out.axis_align_frac = align_frac;
                out.parallel_pairs = par_pairs;
                if align_frac >= 0.85 && par_pairs == 2 {
                    let (cb, front_d, total_d) = solve_rim_back(&[i, j], lam);
                    if front_d >= 0.12 && total_d >= front_d && total_d <= 2.2 {
                        out.ortho = OrthoSupport::OrthoPrism2;
                        out.active_planes = [false; 3];
                        out.active_planes[i] = true;
                        out.active_planes[j] = true;
                        out.c_back = [cb[0] as f32, cb[1] as f32, cb[2] as f32];
                        out.geom_front_span = front_d as f32;
                        out.geom_total_depth = total_d as f32;
                        out.ortho_conf = (0.72
                            + 0.28 * ((r2_conv2 - 0.88) / 0.10).clamp(0.0, 1.0) as f32)
                            .clamp(0.72, 0.96);
                        out.reason = "orthogonal_2face_prism";
                        return;
                    }
                }
            }
        }
    }

    // Otherwise: partial orthogonal support (e.g., sloped wedge or folding camera with perpendicular side wall).
    // Compute metric front relief span directly from core disparity spread scaled by `lambda`.
    let (mut z_lo, mut z_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &(px, py, _zv) in pts {
        let best_v = (0..3)
            .filter(|&c| fracs[c] >= 0.05)
            .map(|c| eval_p(&planes[c], px, py))
            .fold(f64::INFINITY, f64::min);
        if best_v.is_finite() {
            z_lo = z_lo.min(best_v);
            z_hi = z_hi.max(best_v);
        }
    }
    let front_d = ((z_hi - z_lo) * lam).clamp(0.0, 1.6);
    if front_d >= 0.18 {
        out.ortho = OrthoSupport::PartialFrontScale;
        out.geom_front_span = front_d as f32;
        out.ortho_conf = if lams.len() == 2 {
            ((1.50 - spread) / 0.55).clamp(0.45, 0.85) as f32
        } else {
            0.45
        };
    }
}
