use super::{OrthoSupport, PlanarGuard, Regime};
#[inline]
fn bevel_cap(dist: f32, unit: f32, bevel: f32) -> f32 {
    let bend = (1.0 - (dist - 0.45) * unit / bevel.max(unit)).clamp(0.0, 1.0);
    (1.0 - (1.0 - (1.0 - bend * bend).max(0.0).sqrt())).clamp(0.0, 1.0)
}

/// Apply planar relief and inferred back faces to `(front, rear)` in-place.
pub(in super::super) fn apply_surface(
    guard: &PlanarGuard,
    inside: &[bool],
    dep: &[f32],
    distance: &[f32],
    tone_detail: &[f32],
    w: usize,
    h: usize,
    slab: f32,
    depth_goal: f32,
    thickness: f32,
    front: &mut [f32],
    rear: &mut [f32],
) {
    if !guard.is_active() {
        return;
    }
    let (span, unit) = (
        (guard.d_p90 - guard.d_p10).max(1e-5),
        1.0 / w.saturating_sub(4).max(1) as f32,
    );
    let (sw, sh, s, asp) = (
        w.saturating_sub(5).max(1) as f32,
        h.saturating_sub(5).max(1) as f32,
        guard.strength,
        guard.aspect,
    );

    // Use the inferred prism only when the silhouette supports the fitted planes.

    if guard.regime == Regime::MultiFacet
        && matches!(
            guard.ortho,
            OrthoSupport::OrthoBox3 | OrthoSupport::OrthoPrism2
        )
        && guard.lambda > 0.0
    {
        let lam = guard.lambda;
        let mut d_clean = vec![0.0f32; w * h];
        let mut valid = vec![false; w * h];
        let mut pf = vec![0.0f32; w * h];
        let mut pr = vec![0.0f32; w * h];

        // Evaluate exact convex front envelope + preserve genuine local relief (e.g., raised bosses)
        for y in 2..h - 2 {
            let py = (0.5 - (y - 2) as f32 / sh) * asp;
            for x in 2..w - 2 {
                let i = y * w + x;
                if !inside[i] {
                    continue;
                }
                let px = (x - 2) as f32 / sw - 0.5;
                let mut f_mod = f32::INFINITY;
                for c in 0..3 {
                    if guard.active_planes[c] {
                        f_mod = f_mod.min(
                            guard.planes[c][0] * px + guard.planes[c][1] * py + guard.planes[c][2],
                        );
                    }
                }
                if distance[i] >= 3.5 && dep[i].is_finite() {
                    let raw = ((dep[i] - guard.d_p50) / span).clamp(-1.6, 1.6);
                    let res = raw - f_mod;
                    // Soft-threshold residual: suppresses depth noise while preserving real raised bosses/recesses
                    let keep_res = res.signum() * (res.abs() - 0.055).max(0.0);
                    d_clean[i] = f_mod + keep_res.clamp(-0.35, 0.35);
                    valid[i] = true;
                } else {
                    d_clean[i] = f_mod;
                }
            }
        }
        // Mild single edge-preserving bilateral pass on core residuals only (keeps creases razor-sharp)
        let mut d_sm = d_clean.clone();
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                let i = y * w + x;
                if !inside[i] || !valid[i] {
                    continue;
                }
                let (c, mut num, mut den) = (d_clean[i], d_clean[i] * 2.0, 2.0f32);
                for j in [i - 1, i + 1, i - w, i + w] {
                    if inside[j] {
                        let wt = (-0.5 * ((d_clean[j] - c) / 0.06).powi(2)).exp();
                        num += wt * d_clean[j];
                        den += wt;
                    }
                }
                d_sm[i] = num / den;
            }
        }
        d_clean = d_sm;

        let (mut z_lo, mut z_hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for y in 2..h - 2 {
            let py = (0.5 - (y - 2) as f32 / sh) * asp;
            for x in 2..w - 2 {
                let i = y * w + x;
                if !inside[i] {
                    continue;
                }
                let px = (x - 2) as f32 / sw - 0.5;
                let mut b_mod = f32::NEG_INFINITY;
                for c in 0..3 {
                    if guard.active_planes[c] {
                        b_mod = b_mod.max(
                            guard.planes[c][0] * px + guard.planes[c][1] * py + guard.c_back[c],
                        );
                    }
                }
                let zf = d_clean[i] * lam + tone_detail[i] * (distance[i] / 4.0).clamp(0.0, 1.0);
                let zb = (b_mod * lam).min(zf - unit * 0.9);
                pf[i] = zf;
                pr[i] = zb;
                z_hi = z_hi.max(zf);
                z_lo = z_lo.min(zb);
            }
        }
        let z_mid = 0.5 * (z_hi + z_lo);
        let got_span = (z_hi - z_lo).max(1e-4);
        // Scale to depth_goal (which equals geom_total_depth at full confidence -> scale ≈ 1.0)
        let z_scale = (depth_goal / got_span).clamp(0.75, 1.35);
        for i in 0..w * h {
            if !inside[i] {
                continue;
            }
            let zf = (pf[i] - z_mid) * z_scale * thickness;
            let zb = (pr[i] - z_mid) * z_scale * thickness;
            front[i] = front[i] * (1.0 - s) + zf * s;
            rear[i] = rear[i] * (1.0 - s) + zb * s;
        }
        return;
    }

    // General SinglePlane or Non-Parallelepiped MultiFacet (Conservative Rim-Anchored Back)

    let (mut d_clean, mut valid) = (vec![0.0f32; w * h], vec![false; w * h]);
    for y in 2..h - 2 {
        let py = (0.5 - (y - 2) as f32 / sh) * asp;
        for x in 2..w - 2 {
            let i = y * w + x;
            if !inside[i] || distance[i] < 3.5 {
                continue;
            }
            let px = (x - 2) as f32 / sw - 0.5;
            let raw = ((dep[i] - guard.d_p50) / span).clamp(-1.15, 1.15);
            let model = match guard.regime {
                Regime::SinglePlane => {
                    guard.plane1[0] * px + guard.plane1[1] * py + guard.plane1[2]
                }
                Regime::MultiFacet => {
                    let (mut num, mut den) = (0.0f32, 0.0f32);
                    for c in 0..3 {
                        if !guard.active_planes[c] {
                            continue;
                        }
                        let v = (guard.planes[c][0] * px
                            + guard.planes[c][1] * py
                            + guard.planes[c][2])
                            .clamp(-1.15, 1.15);
                        let wt = (-((raw - v).abs() / 0.055)).exp();
                        num += wt * v;
                        den += wt;
                    }
                    if den > 1e-6 {
                        num / den
                    } else {
                        raw
                    }
                }
                Regime::Inactive => raw,
            };
            let res = raw - model;
            d_clean[i] = model + res.signum() * (res.abs() - 0.05).max(0.0);
            valid[i] = true;
        }
    }
    let (mut next_d, mut next_v) = (d_clean.clone(), valid.clone());
    for _ in 0..5 {
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                let i = y * w + x;
                if !inside[i] || valid[i] {
                    continue;
                }
                let (mut sum, mut cnt) = (0.0f32, 0.0f32);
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
                    if valid[j] {
                        sum += d_clean[j];
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 {
                    next_d[i] = sum / cnt;
                    next_v[i] = true;
                }
            }
        }
        d_clean.copy_from_slice(&next_d);
        valid.copy_from_slice(&next_v);
    }
    for i in 0..w * h {
        if inside[i] && !valid[i] {
            d_clean[i] = ((dep[i] - guard.d_p50) / span).clamp(-1.15, 1.15);
        }
    }
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let i = y * w + x;
            if !inside[i] {
                continue;
            }
            let (c, mut num, mut den) = (d_clean[i], d_clean[i] * 1.5, 1.5f32);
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
                if inside[j] {
                    let wt = (-0.5 * ((d_clean[j] - c) / 0.08).powi(2)).exp();
                    num += wt * d_clean[j];
                    den += wt;
                }
            }
            next_d[i] = num / den;
        }
    }
    d_clean = next_d;
    let (mut d_min, mut d_max) = (f32::INFINITY, f32::NEG_INFINITY);
    for i in 0..w * h {
        if inside[i] {
            d_min = d_min.min(d_clean[i]);
            d_max = d_max.max(d_clean[i]);
        }
    }
    let d_range = (d_max - d_min).max(1e-4);

    match guard.regime {
        Regime::SinglePlane => {
            let perp = if slab > 0.75 {
                depth_goal
            } else {
                (depth_goal * 0.42).clamp(0.18, 0.28)
            };
            let (half_t, bevel, tilt_span) = (
                0.5 * perp,
                (0.5 * perp * 0.22).min(0.025),
                if slab > 0.75 {
                    0.03
                } else {
                    (depth_goal - perp).clamp(0.18, 0.48)
                },
            );
            for y in 2..h - 2 {
                let py = (0.5 - (y - 2) as f32 / sh) * asp;
                for x in 2..w - 2 {
                    let i = y * w + x;
                    if !inside[i] {
                        continue;
                    }
                    let px = (x - 2) as f32 / sw - 0.5;
                    let p_val = guard.plane1[0] * px + guard.plane1[1] * py + guard.plane1[2];
                    let tilt = ((p_val - d_min) / d_range - 0.5).clamp(-0.6, 0.6) * tilt_span;
                    let relief = (d_clean[i] - p_val).clamp(-0.45, 0.45)
                        * 0.14
                        * (distance[i] / 4.0).clamp(0.0, 1.0);
                    let shell = (half_t - bevel * (1.0 - bevel_cap(distance[i], unit, bevel)))
                        .max(unit * 0.45);
                    front[i] = front[i] * (1.0 - s)
                        + ((tilt + shell + relief + tone_detail[i]) * thickness) * s;
                    rear[i] = rear[i] * (1.0 - s) + ((tilt - shell) * thickness) * s;
                }
            }
        }
        Regime::MultiFacet => {
            let front_span =
                if guard.ortho == OrthoSupport::PartialFrontScale && guard.geom_front_span > 0.15 {
                    guard
                        .geom_front_span
                        .min(depth_goal * 0.80)
                        .max(depth_goal * 0.48)
                } else {
                    depth_goal * 0.58
                };
            let back_pad = (depth_goal - front_span).max(depth_goal * 0.20);
            let (mut pf, mut z_rim, mut is_rim) =
                (vec![0.0f32; w * h], vec![0.0f32; w * h], vec![false; w * h]);
            for i in 0..w * h {
                if !inside[i] {
                    continue;
                }
                pf[i] = ((d_clean[i] - d_min) / d_range - 0.5) * front_span
                    + tone_detail[i] * (distance[i] / 4.0).clamp(0.0, 1.0);
                if distance[i] <= 1.55 {
                    is_rim[i] = true;
                    z_rim[i] = pf[i];
                } else {
                    z_rim[i] = -0.25 * front_span;
                }
            }
            let mut next = z_rim.clone();
            for _ in 0..48 {
                for y in 2..h - 2 {
                    for x in 2..w - 2 {
                        let i = y * w + x;
                        if !inside[i] || is_rim[i] {
                            continue;
                        }
                        let (mut sum, mut cnt) = (0.0f32, 0.0f32);
                        for j in [i - 1, i + 1, i - w, i + w] {
                            if inside[j] {
                                sum += z_rim[j];
                                cnt += 1.0;
                            }
                        }
                        if cnt > 0.0 {
                            next[i] = sum / cnt;
                        }
                    }
                }
                std::mem::swap(&mut z_rim, &mut next);
            }
            let (back_floor, bevel) = (-0.5 * front_span - back_pad, (back_pad * 0.30).min(0.028));
            for y in 2..h - 2 {
                let py = (0.5 - (y - 2) as f32 / sh) * asp;
                for x in 2..w - 2 {
                    let i = y * w + x;
                    if !inside[i] {
                        continue;
                    }
                    let px = (x - 2) as f32 / sw - 0.5;
                    let p_tilt = (guard.plane1[0] * px + guard.plane1[1] * py).clamp(-0.6, 0.6);
                    let flat_cap = bevel_cap(distance[i], unit, bevel);
                    let pr = (z_rim[i] - back_pad * flat_cap
                        + 0.18 * p_tilt * front_span * flat_cap)
                        .max(back_floor)
                        .min(pf[i] - (0.05 * depth_goal * flat_cap).max(unit * 0.9));
                    front[i] = front[i] * (1.0 - s) + (pf[i] * thickness) * s;
                    rear[i] = rear[i] * (1.0 - s) + (pr * thickness) * s;
                }
            }
        }
        Regime::Inactive => {}
    }
}
