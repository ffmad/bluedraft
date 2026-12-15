//! Compare a bright patch to its diffuse surround, then inspect radial
//! pixel ramps before treating it as a dielectric reflection.
use super::*;

const DIRS: [(isize, isize); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (-1, 1),
    (1, -1),
    (-1, -1),
];

impl Chart {
    fn ramp(
        self,
        raw: &[u8],
        luts: &Luts,
        pixel: (usize, usize),
        peak_rgb: [f32; 3],
        peak: (f32, f32),
        base_rgb: [f32; 3],
        base: (f32, f32),
    ) -> Option<(f32, f32)> {
        let Self { w, h, front_w, .. } = self;
        let (y_pk, sat_pk) = peak;
        let (yb, sb) = base;
        let dy = y_pk - yb;
        let (px0, py0) = pixel;

        // Dichromatic additive-chroma invariance check (Shafer model):
        // Under additive dielectric reflection I = D + s*W, linear channel span (I_hi - I_lo)
        // stays near (D_hi - D_lo) along the unclipped ramp even under mild camera highlight
        // rolloff. Under white paint, blurred lettering or soft spots I = (1-a)*D + a*W,
        // channel span collapses toward 0 proportionally to (1-a) well before clipping.
        let mut hi_ch = 0usize;
        let mut lo_ch = 0usize;
        for c in 1..3 {
            if base_rgb[c] > base_rgb[hi_ch] {
                hi_ch = c;
            }
            if base_rgb[c] < base_rgb[lo_ch] {
                lo_ch = c;
            }
        }
        let b_span = (base_rgb[hi_ch] - base_rgb[lo_ch]).max(0.0);
        let val_pk = peak_rgb[0].max(peak_rgb[1]).max(peak_rgb[2]);
        let crr_pk = if b_span > 0.045 {
            (peak_rgb[hi_ch] - peak_rgb[lo_ch]) / b_span
        } else {
            1.0
        };
        let mut max_jump_ratios = [0.0f32; 8];
        let mut ramp_px_counts = [0.0f32; 8];
        let mut crr_samples = [0.0f32; 64];
        let mut crr_n = 0usize;
        let mut flat_top_rays = 0usize;
        let mut wide = 0usize;
        let mut miss_mask = 0u8;
        let mut shoulder = 0usize;
        let mut stepped = 0usize;
        // A white material can clip as thoroughly as reflected light. Reject
        // broad plateaux even if some samples along their boundary are soft.
        // Use the size of the observed object, excluding unrelated UV charts.
        let probe = (front_w.min(h) / 40).clamp(4, 21) as isize;
        let mut rays_done = 0usize;
        let y_mid = yb + dy * 0.50;
        let y_low = yb + dy * 0.18;
        let y_high = yb + dy * 0.85;

        for (ri, &(dx, dy_dir)) in DIRS.iter().enumerate() {
            let mut prev_y = y_pk;
            let mut max_jump = 0.0f32;
            let mut ramp_px = 0.0f32;
            let mut flat_px = 0usize;
            let mut hit_bg = false;
            let mut plateau = true;
            for step in 1..=26isize {
                let qx = px0 as isize + dx * step;
                let qy = py0 as isize + dy_dir * step;
                if qx < 0 || qy < 0 || qx >= front_w as isize || qy >= h as isize {
                    break;
                }
                let o = (qy as usize * w + qx as usize) * 3;
                let ql = luts.rgb_to_lin([raw[o], raw[o + 1], raw[o + 2]]);
                let qy_val = lin_luma(ql);
                let (_, qs_val) = chroma_sat(ql);
                let qmax = ql[0].max(ql[1]).max(ql[2]);
                if b_span > 0.045 && qmax < 0.95 && crr_n < 64 && ql[lo_ch] - base_rgb[lo_ch] > 0.03
                {
                    crr_samples[crr_n] = (ql[hi_ch] - ql[lo_ch]) / b_span;
                    crr_n += 1;
                }
                plateau &= qy_val > yb + dy * 0.77;
                if plateau && step == probe {
                    wide += 1;
                }
                if step == probe && qy_val > y_mid {
                    shoulder += 1;
                }
                let jump = (prev_y - qy_val).max(0.0);
                if jump > max_jump {
                    max_jump = jump;
                }
                if qy_val > y_high && (prev_y - qy_val).abs() < 0.012 {
                    flat_px += 1;
                }
                if qy_val > y_low
                    && qy_val < y_high
                    && qs_val > sat_pk + (sb - sat_pk) * 0.12
                    && qs_val < sb - (sb - sat_pk) * 0.12
                {
                    ramp_px += 1.0;
                }
                prev_y = qy_val;
                if qy_val <= y_mid && step >= 2 {
                    if qy_val <= y_low || (step >= 4 && qmax < 0.95) {
                        hit_bg = true;
                        break;
                    }
                }
            }
            if hit_bg {
                max_jump_ratios[rays_done] = (max_jump / dy.max(0.05)).clamp(0.0, 1.5);
                ramp_px_counts[rays_done] = ramp_px;
                if flat_px >= 3 && max_jump / dy.max(0.05) > 0.55 {
                    flat_top_rays += 1;
                }
                if max_jump > dy * 0.48 && ramp_px < 1.5 {
                    stepped += 1;
                }
                rays_done += 1;
            } else {
                miss_mask |= 1u8 << ri;
            }
        }
        let (p25_crr, med_crr) = if crr_n >= 4 {
            crr_samples[..crr_n].sort_unstable_by(f32::total_cmp);
            (crr_samples[crr_n / 4], crr_samples[crr_n / 2])
        } else {
            (crr_pk, crr_pk)
        };
        if b_span > 0.045 {
            // Thresholds sit cleanly between convex white paint/text/spots (p25<=0.21, med<=0.36)
            // and tone-mapped real camera specular lobes (p25>=0.45, med>=0.60).
            let paint_ramp = crr_n >= 4 && (p25_crr < 0.32 || med_crr < 0.48);
            let paint_peak = val_pk < 0.88 && crr_pk < 0.32 && med_crr < 0.56;
            let paint_thin = crr_n < 4 && val_pk < 0.95 && crr_pk < 0.48;
            if paint_ramp || paint_peak || paint_thin {
                return None;
            }
        }
        let additive_verified = b_span > 0.045
            && crr_n >= 4
            && p25_crr >= 0.62
            && med_crr >= 0.72
            && (val_pk >= 0.88 || crr_pk >= 0.60);

        if rays_done < 5 || stepped >= 5 {
            return None;
        }
        let med_jump = median_small(&mut max_jump_ratios[..rays_done]);
        let med_ramp = median_small(&mut ramp_px_counts[..rays_done]);

        // Anisotropic specular ribbon (curved cylinder/vessel): at most one opposing axis
        // extends past 26px while transverse rays roll off smoothly and CRR rules out paint.
        let axis_masks: [u8; 4] = [
            (1 << 0) | (1 << 1),
            (1 << 2) | (1 << 3),
            (1 << 4) | (1 << 7),
            (1 << 5) | (1 << 6),
        ];
        let is_single_ribbon = additive_verified
            && rays_done >= 6
            && flat_top_rays <= 1
            && med_ramp >= 1.5
            && med_jump <= 0.42
            && axis_masks.iter().any(|&am| (miss_mask & !am) == 0);

        if wide > 0 && !is_single_ribbon && (flat_top_rays >= 2 || rays_done < 7) {
            return None;
        }

        // Broad glossy dome vs clipped flat paint plateau.
        let smooth_broad_dome = additive_verified
            && flat_top_rays == 0
            && med_ramp >= 2.2
            && med_jump <= 0.24
            && rays_done >= 7;
        if (wide >= 3 || (wide >= 1 && shoulder >= 3))
            && !is_single_ribbon
            && !smooth_broad_dome
            && (med_ramp < 2.0 || med_jump > 0.32 || wide >= 6)
        {
            return None;
        }
        // Near-binary steps often indicate paint.
        let is_binary_decal = (med_jump > 0.52 && med_ramp < 1.5 && y_pk < 0.94)
            || (flat_top_rays >= 3 && med_ramp < 1.5 && y_pk < 0.94)
            || (med_jump > 0.72 && med_ramp < 0.5);
        if is_binary_decal {
            return None;
        }

        let crr_boost = if additive_verified {
            1.0
        } else {
            ((med_crr - 0.44) / 0.28).clamp(0.50, 1.0)
        };
        let smooth_lobe = ((((0.72 - med_jump) / 0.35).clamp(0.0, 1.0) * 0.6
            + (med_ramp / 2.5).clamp(0.0, 1.0) * 0.4
            + ((y_pk - 0.91) * 5.0).clamp(0.0, 0.55))
            * crr_boost)
            .clamp(0.0, 1.0);
        Some((smooth_lobe, med_ramp))
    }

    fn peak(
        self,
        samples: &Samples,
        cov_mask: &[f32],
        raw: &[u8],
        luts: &Luts,
        i: usize,
    ) -> Option<([f32; 3], f32, f32, f32)> {
        let Self { gw, gh, .. } = self;
        let (gx, gy) = (i % gw, i / gw);
        let Samples {
            c_sat,
            c_rgb,
            c_luma,
            c_ch,
            c_peak_luma,
            c_peak_rgb,
            c_peak_xy,
            ..
        } = samples;
        let radii: [isize; 4] = [2, 4, 7, 11];
        // Screen bright peaks using both channel maxima and luminance.
        let y_pk = c_peak_luma[i];
        let rgb_pk = c_peak_rgb[i];
        let val_pk = rgb_pk[0].max(rgb_pk[1]).max(rgb_pk[2]);
        if val_pk < 0.84 || y_pk < 0.56 {
            return None;
        }
        // Do not borrow diffuse colour across a narrow silhouette or
        // across several material boundaries in a high-frequency pattern.
        if gx < 2 || gy < 2 || gx + 2 >= gw || gy + 2 >= gh {
            return None;
        }
        let mut sharp = 0;
        let mut covered = 0;
        for y in gy - 2..=gy + 2 {
            for x in gx - 2..=gx + 2 {
                let j = y * gw + x;
                covered += usize::from(cov_mask[j] > 0.);
                sharp += usize::from(samples.c_step_edge[j] > 0.42);
            }
        }
        if covered < 22 {
            return None;
        }
        let (ch_pk, sat_pk) = chroma_sat(rgb_pk);

        // Sample 8 compass directions to find the surrounding diffuse material anchor per ray
        let mut anchors = [[0.0f32; 3]; 8];
        let mut anchor_ch = [[0.0f32; 3]; 8];
        let mut anchor_y = [0.0f32; 8];
        let mut anchor_s = [0.0f32; 8];
        let mut n_valid = 0usize;

        for &(dx, dy) in &DIRS {
            // Along each ray, look for the closest covered non-highlight anchor (dimmer & more chromatic)
            let mut best_j = None;
            let mut best_score = f32::NEG_INFINITY;
            for &r in &radii {
                let nx = gx as isize + dx * r;
                let ny = gy as isize + dy * r;
                if nx < 0 || ny < 0 || nx >= gw as isize || ny >= gh as isize {
                    break;
                }
                let j = ny as usize * gw + nx as usize;
                if cov_mask[j] <= 0.0 {
                    break;
                }
                let yj = c_luma[j];
                let sj = c_sat[j];
                let sc = (y_pk - yj) * 1.4 + sj * 1.2 - (r as f32) * 0.045;
                if sc > best_score {
                    best_score = sc;
                    best_j = Some(j);
                }
            }
            if let Some(j) = best_j {
                anchors[n_valid] = c_rgb[j];
                anchor_ch[n_valid] = c_ch[j];
                anchor_y[n_valid] = c_luma[j];
                anchor_s[n_valid] = c_sat[j];
                n_valid += 1;
            }
        }
        if n_valid < 5 {
            return None;
        }

        // Consensus surround color = channel-wise median of valid ray anchors
        let mut rs = [0.0f32; 8];
        let mut gs = [0.0f32; 8];
        let mut bs = [0.0f32; 8];
        for k in 0..n_valid {
            rs[k] = anchors[k][0];
            gs[k] = anchors[k][1];
            bs[k] = anchors[k][2];
        }
        let b = [
            median_small(&mut rs[..n_valid]),
            median_small(&mut gs[..n_valid]),
            median_small(&mut bs[..n_valid]),
        ];
        let yb = lin_luma(b);
        let (chb, sb) = chroma_sat(b);

        // Achromatic surroundings cannot constrain reflection colour.
        if sb < 0.09 {
            return None;
        }
        // Require excess in each channel relative to exposure headroom.
        let dr = rgb_pk[0] - b[0];
        let dg = rgb_pk[1] - b[1];
        let db = rgb_pk[2] - b[2];
        let d_min = dr.min(dg).min(db);
        let dy = y_pk - yb;
        let m_pk = (rgb_pk[0] + rgb_pk[1] + rgb_pk[2]) * (1.0 / 3.0);
        let m_b = (b[0] + b[1] + b[2]) * (1.0 / 3.0);
        let headroom = ((m_pk - m_b) / (1.0 - m_b).max(0.08)).max(dy / (1.0 - yb).max(0.08));
        if d_min <= 0.03 || dy <= 0.14 || headroom < 0.60 {
            return None;
        }
        let desat_ratio = ((sb - sat_pk) / sb).clamp(0.0, 1.0);
        if desat_ratio < 0.22 {
            return None;
        }

        // Guard against dense multi-coloured print in the neighbourhood.
        let mut local_hue_bins = 0u16;
        let mut foreign_chroma_cnt = 0usize;
        let mut local_cov_cnt = 0usize;
        for oy in -4isize..=4 {
            let ny = gy as isize + oy;
            if ny < 0 || ny >= gh as isize {
                continue;
            }
            for ox in -4isize..=4 {
                let nx = gx as isize + ox;
                if nx < 0 || nx >= gw as isize {
                    continue;
                }
                let j = ny as usize * gw + nx as usize;
                if cov_mask[j] <= 0.0 {
                    continue;
                }
                local_cov_cnt += 1;
                if c_sat[j] > 0.18 {
                    let dch2 = (c_ch[j][0] - chb[0]).powi(2)
                        + (c_ch[j][1] - chb[1]).powi(2)
                        + (c_ch[j][2] - chb[2]).powi(2);
                    if dch2 > 0.075 * 0.075 {
                        foreign_chroma_cnt += 1;
                        local_hue_bins |= 1u16 << hue_bin(c_rgb[j]);
                    }
                }
            }
        }
        let foreign_frac = foreign_chroma_cnt as f32 / local_cov_cnt.max(1) as f32;
        if local_hue_bins.count_ones() >= 3 && foreign_frac > 0.08 {
            return None;
        }

        // At least four rays and a majority should agree on the darker colour.
        let mut agree = 0usize;
        let mut disagree_mask = 0u8;
        for k in 0..n_valid {
            let dch2 = (anchor_ch[k][0] - chb[0]).powi(2)
                + (anchor_ch[k][1] - chb[1]).powi(2)
                + (anchor_ch[k][2] - chb[2]).powi(2);
            if dch2 < 0.055 * 0.055 && anchor_y[k] < y_pk - 0.08 && anchor_s[k] > sat_pk + 0.03 {
                agree += 1;
            } else {
                disagree_mask |= 1u8 << k;
            }
        }
        // Along an elongated specular ribbon, the 2 opposing rays along the ridge stay bright
        // while all 6 transverse rays agree on the surrounding diffuse material.
        let axis_masks: [u8; 4] = [
            (1 << 0) | (1 << 1),
            (1 << 2) | (1 << 3),
            (1 << 4) | (1 << 7),
            (1 << 5) | (1 << 6),
        ];
        let single_ridge_disagree =
            n_valid == 8 && agree >= 6 && axis_masks.iter().any(|&am| (disagree_mask & !am) == 0);
        if (sharp > 5 && agree < 7 && !single_ridge_disagree)
            || (agree as f32 / n_valid as f32) < 0.62
            || agree < 4
        {
            return None;
        }

        // Check chromaticity vector moves from `b` directly toward neutral white [1/3,1/3,1/3]
        let to_w = [1.0 / 3.0 - chb[0], 1.0 / 3.0 - chb[1], 1.0 / 3.0 - chb[2]];
        let to_p = [ch_pk[0] - chb[0], ch_pk[1] - chb[1], ch_pk[2] - chb[2]];
        let tw_l = (to_w[0] * to_w[0] + to_w[1] * to_w[1] + to_w[2] * to_w[2]).sqrt();
        let tp_l = (to_p[0] * to_p[0] + to_p[1] * to_p[1] + to_p[2] * to_p[2]).sqrt();
        let white_align = if tw_l > 1e-4 && tp_l > 1e-4 {
            let dot = (to_w[0] * to_p[0] + to_w[1] * to_p[1] + to_w[2] * to_p[2]) / (tw_l * tp_l);
            ((dot - 0.60) / 0.32).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if white_align < 0.25 {
            return None;
        }

        let (smooth_lobe, med_ramp) =
            self.ramp(raw, luts, c_peak_xy[i], rgb_pk, (y_pk, sat_pk), b, (yb, sb))?;
        let chroma_ok = ((sb - 0.08) / 0.10).clamp(0.0, 1.0);
        let luma_ok = ((dy - 0.06) / 0.18).clamp(0.0, 1.0);
        let desat_ok = ((desat_ratio - 0.16) / 0.34).clamp(0.0, 1.0);
        let sc = (chroma_ok * white_align * luma_ok * desat_ok * smooth_lobe).clamp(0.0, 1.0);
        if sc <= 0.08 {
            return None;
        }
        // Narrower + brighter specular lobe -> sharper gloss (lower roughness)
        let sharpness = ((dy / 0.45).clamp(0.0, 1.0) * 0.65
            + ((10.0 - med_ramp) / 9.0).clamp(0.0, 1.0) * 0.35)
            .clamp(0.0, 1.0);
        Some((b, sc, dy, sharpness))
    }

    pub(super) fn highlights(
        self,
        samples: &Samples,
        cov_mask: &[f32],
        raw: &[u8],
        luts: &Luts,
    ) -> Finish {
        let Self { gw, gh, .. } = self;
        let gn = gw * gh;
        let Samples { c_rgb, c_sat, .. } = samples;
        let mut bg_rgb = c_rgb.clone();
        let mut spec_conf = vec![0.0f32; gn];
        let mut hue_cov_sum = [0.0f32; 16];
        let mut hue_spec_cells = [0.0f32; 16];
        let mut hue_peak_list: [Vec<f32>; 16] = std::array::from_fn(|_| Vec::new());
        let mut hue_sharp_sum = [0.0f32; 16];
        let mut total_cov_cells = 0.0f32;
        let mut total_spec_cells = 0.0f32;
        for gy in 0..gh {
            for gx in 0..gw {
                let i = gy * gw + gx;
                if cov_mask[i] <= 0.0 {
                    continue;
                }
                total_cov_cells += 1.0;
                let sat_cell = c_sat[i];
                let sat_cov = ((sat_cell - 0.065) / 0.08).clamp(0.0, 1.0);
                if sat_cov > 0.0 {
                    hue_cov_sum[hue_bin(c_rgb[i])] += sat_cov;
                }

                if let Some((b, sc, dy, sharpness)) = self.peak(samples, cov_mask, raw, luts, i) {
                    bg_rgb[i] = b;
                    spec_conf[i] = sc;
                    total_spec_cells += sc;
                    let hb = hue_bin(b);
                    hue_spec_cells[hb] += sc;
                    hue_sharp_sum[hb] += sc * sharpness;
                    hue_peak_list[hb].push(dy);
                }
            }
        }
        // Propagate only from connected, strong verified specular cores (never from isolated
        // 1-2 cell noise specks on matte fabrics, hats, or embroidery).
        let spec_conf_orig = spec_conf.clone();
        let mut grow_seed = vec![false; gn];
        if total_spec_cells >= 2.5 {
            for gy in 0..gh {
                for gx in 0..gw {
                    let i = gy * gw + gx;
                    if spec_conf_orig[i] < 0.24 {
                        continue;
                    }
                    let mut nb_strong = 0usize;
                    for &(dx, dy) in &DIRS {
                        let nx = gx as isize + dx;
                        let ny = gy as isize + dy;
                        if nx >= 0 && ny >= 0 && nx < gw as isize && ny < gh as isize {
                            if spec_conf_orig[ny as usize * gw + nx as usize] >= 0.16 {
                                nb_strong += 1;
                            }
                        }
                    }
                    if nb_strong >= 2 {
                        grow_seed[i] = true;
                    }
                }
            }
        }
        let mut active_grow = grow_seed;
        for _iter in 0..6 {
            let prev_conf = spec_conf.clone();
            let prev_bg = bg_rgb.clone();
            let prev_active = active_grow.clone();
            let mut changed = false;
            for gy in 0..gh {
                for gx in 0..gw {
                    let i = gy * gw + gx;
                    if prev_conf[i] > 0.10 || cov_mask[i] <= 0.0 || samples.c_step_edge[i] > 0.35 {
                        continue;
                    }
                    let mut wsum = 0.0f32;
                    let mut bsum = [0.0f32; 3];
                    let mut s_max = 0.0f32;
                    let mut max_nb_y = 0.0f32;
                    for &(dx, dy) in &DIRS {
                        let nx = gx as isize + dx;
                        let ny = gy as isize + dy;
                        if nx >= 0 && ny >= 0 && nx < gw as isize && ny < gh as isize {
                            let j = ny as usize * gw + nx as usize;
                            if prev_active[j] && prev_conf[j] > 0.14 {
                                let wj = prev_conf[j];
                                wsum += wj;
                                bsum[0] += prev_bg[j][0] * wj;
                                bsum[1] += prev_bg[j][1] * wj;
                                bsum[2] += prev_bg[j][2] * wj;
                                s_max = s_max.max(wj);
                                max_nb_y = max_nb_y.max(samples.c_luma[j]);
                            }
                        }
                    }
                    if wsum <= 0.0 {
                        continue;
                    }
                    let bg = [bsum[0] / wsum, bsum[1] / wsum, bsum[2] / wsum];
                    let yb = lin_luma(bg);
                    let (chb, sb) = chroma_sat(bg);
                    if sb < 0.085 {
                        continue;
                    }
                    let c = samples.c_rgb[i];
                    let yc = samples.c_luma[i];
                    let (chc, sc_sat) = chroma_sat(c);
                    // Require monotonic decay from confirmed core + positive neutral excess
                    let d_min = (c[0] - bg[0]).min(c[1] - bg[1]).min(c[2] - bg[2]);
                    let dy = yc - yb;
                    if yc > max_nb_y + 0.045 || d_min <= 0.02 || dy <= 0.035 || sc_sat >= sb * 0.94
                    {
                        continue;
                    }
                    // Verify additive chroma invariance on unclipped shoulder cell
                    let mut hi_c = 0usize;
                    let mut lo_c = 0usize;
                    for ch in 1..3 {
                        if bg[ch] > bg[hi_c] {
                            hi_c = ch;
                        }
                        if bg[ch] < bg[lo_c] {
                            lo_c = ch;
                        }
                    }
                    let b_span = bg[hi_c] - bg[lo_c];
                    let cmax = c[0].max(c[1]).max(c[2]);
                    if cmax < 0.89 && b_span > 0.045 {
                        let crr = (c[hi_c] - c[lo_c]) / b_span;
                        if crr < 0.48 {
                            continue;
                        }
                    }
                    // Chromaticity shift must align toward neutral white
                    let to_w = [1.0 / 3.0 - chb[0], 1.0 / 3.0 - chb[1], 1.0 / 3.0 - chb[2]];
                    let to_c = [chc[0] - chb[0], chc[1] - chb[1], chc[2] - chb[2]];
                    let tw_l = (to_w[0] * to_w[0] + to_w[1] * to_w[1] + to_w[2] * to_w[2]).sqrt();
                    let tc_l = (to_c[0] * to_c[0] + to_c[1] * to_c[1] + to_c[2] * to_c[2]).sqrt();
                    if tw_l > 1e-4 && tc_l > 1e-4 {
                        let dot = (to_w[0] * to_c[0] + to_w[1] * to_c[1] + to_w[2] * to_c[2])
                            / (tw_l * tc_l);
                        if dot < 0.55 {
                            continue;
                        }
                    }
                    let shoulder_w = ((dy - 0.03) / 0.14).clamp(0.30, 1.0);
                    let next_conf = (s_max * 0.90 * shoulder_w).min(0.88);
                    if next_conf > 0.10 {
                        bg_rgb[i] = bg;
                        spec_conf[i] = next_conf;
                        active_grow[i] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        // Final 1-cell border feather for clean subpixel bilinear interpolation
        {
            let prev_conf = spec_conf.clone();
            let prev_bg = bg_rgb.clone();
            for gy in 0..gh {
                for gx in 0..gw {
                    let i = gy * gw + gx;
                    if prev_conf[i] > 0.08 {
                        continue;
                    }
                    let mut wsum = 0.0f32;
                    let mut bsum = [0.0f32; 3];
                    let mut s_max = 0.0f32;
                    for &(dx, dy) in &DIRS {
                        let nx = gx as isize + dx;
                        let ny = gy as isize + dy;
                        if nx >= 0 && ny >= 0 && nx < gw as isize && ny < gh as isize {
                            let j = ny as usize * gw + nx as usize;
                            if prev_conf[j] > 0.12 {
                                let wj = prev_conf[j];
                                wsum += wj;
                                bsum[0] += prev_bg[j][0] * wj;
                                bsum[1] += prev_bg[j][1] * wj;
                                bsum[2] += prev_bg[j][2] * wj;
                                s_max = s_max.max(wj);
                            }
                        }
                    }
                    if wsum > 0.0 {
                        bg_rgb[i] = [bsum[0] / wsum, bsum[1] / wsum, bsum[2] / wsum];
                        spec_conf[i] = (s_max * 0.65).min(0.65);
                    }
                }
            }
        }
        let mut hue_gloss = [0.0f32; 16];
        let mut global_peaks: Vec<f32> = Vec::new();
        let mut global_sharp_num = 0.0f32;
        let mut global_spec_den = 0.0f32;

        for b in 0..16 {
            let prev = (b + 15) & 15;
            let next = (b + 1) & 15;
            let cov_b = hue_cov_sum[b] + 0.35 * (hue_cov_sum[prev] + hue_cov_sum[next]);
            let spec_b = hue_spec_cells[b] + 0.35 * (hue_spec_cells[prev] + hue_spec_cells[next]);
            let sharp_b = hue_sharp_sum[b] + 0.35 * (hue_sharp_sum[prev] + hue_sharp_sum[next]);
            global_sharp_num += hue_sharp_sum[b];
            global_spec_den += hue_spec_cells[b];
            global_peaks.extend_from_slice(&hue_peak_list[b]);

            if cov_b >= 6.0 && spec_b >= 2.2 {
                let frac_b = spec_b / cov_b;
                let mut peaks = hue_peak_list[b].clone();
                if peaks.len() < 3 {
                    peaks.extend_from_slice(&hue_peak_list[prev]);
                    peaks.extend_from_slice(&hue_peak_list[next]);
                }
                peaks.sort_unstable_by(f32::total_cmp);
                let p85_peak = peaks.get((peaks.len() * 85) / 100).copied().unwrap_or(0.0);
                let avg_sharp = (sharp_b / spec_b).clamp(0.0, 1.0);

                let count_ok = ((spec_b - 1.8) / 4.5).clamp(0.0, 1.0);
                let frac_ok = ((frac_b - 0.0018) / 0.0038).clamp(0.0, 1.0);
                let present = count_ok * frac_ok;
                let peak_mag = ((p85_peak - 0.12) / 0.34).clamp(0.0, 1.0);
                hue_gloss[b] = (present * (0.45 * peak_mag + 0.55 * avg_sharp)).clamp(0.0, 1.0);
            }
        }
        let spec_frac = total_spec_cells / total_cov_cells.max(1.0);
        let global_gloss =
            if total_spec_cells >= 4.0 && spec_frac >= 0.0025 && !global_peaks.is_empty() {
                global_peaks.sort_unstable_by(f32::total_cmp);
                let p85 = global_peaks[(global_peaks.len() * 85) / 100];
                let avg_sharp = (global_sharp_num / global_spec_den.max(1e-5)).clamp(0.0, 1.0);
                let present = (((total_spec_cells - 3.5) / 8.0).clamp(0.0, 1.0)
                    * ((spec_frac - 0.0025) / 0.005).clamp(0.0, 1.0))
                .clamp(0.0, 1.0);
                let peak_mag = ((p85 - 0.12) / 0.36).clamp(0.0, 1.0);
                (present * (0.45 * peak_mag + 0.55 * avg_sharp)).clamp(0.0, 1.0)
            } else {
                0.0
            };
        Finish {
            spec_conf,
            bg_rgb,
            hue_gloss,
            global_gloss,
            highlight_fraction: spec_frac,
            original: spec_conf_orig,
        }
    }
}
