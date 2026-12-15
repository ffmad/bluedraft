//! Regress lateral log irradiance only between similarly coloured, smooth
//! regions. Constrain the correction using independent surface normals.
use super::*;

fn separable_scalar_mean(
    src: &[f32],
    mask: &[f32],
    gw: usize,
    gh: usize,
    radius: usize,
) -> Vec<f32> {
    let n = gw * gh;
    let mut tmp = vec![0.0f32; n];
    let mut tmp_m = vec![0.0f32; n];
    let r = radius as isize;
    let mut pv = vec![0.0f32; gw + 1];
    let mut pm = vec![0.0f32; gw + 1];
    for y in 0..gh {
        let row = y * gw;
        pv[0] = 0.0;
        pm[0] = 0.0;
        for x in 0..gw {
            let m = mask[row + x];
            pv[x + 1] = pv[x] + src[row + x] * m;
            pm[x + 1] = pm[x] + m;
        }
        for x in 0..gw {
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = ((x as isize + r + 1).min(gw as isize)) as usize;
            tmp[row + x] = pv[x1] - pv[x0];
            tmp_m[row + x] = pm[x1] - pm[x0];
        }
    }
    let mut out = vec![0.0f32; n];
    let mut vv = vec![0.0f32; gh + 1];
    let mut vm = vec![0.0f32; gh + 1];
    for x in 0..gw {
        vv[0] = 0.0;
        vm[0] = 0.0;
        for y in 0..gh {
            let i = y * gw + x;
            vv[y + 1] = vv[y] + tmp[i];
            vm[y + 1] = vm[y] + tmp_m[i];
        }
        for y in 0..gh {
            let y0 = (y as isize - r).max(0) as usize;
            let y1 = ((y as isize + r + 1).min(gh as isize)) as usize;
            let msum = vm[y1] - vm[y0];
            out[y * gw + x] = if msum > 1e-6 {
                (vv[y1] - vv[y0]) / msum
            } else {
                src[y * gw + x]
            };
        }
    }
    out
}

impl Chart {
    pub(super) fn shading(
        self,
        samples: &Samples,
        cov_mask: &[f32],
        normals: &[Vec3],
        spec_conf_orig: &[f32],
    ) -> (Vec<f32>, f32) {
        let Self { gw, gh, .. } = self;
        let gn = gw * gh;
        let Samples {
            c_step_edge,
            c_luma,
            c_ch,
            ..
        } = samples;
        let mut pairs: Vec<([f32; 2], f32, f32)> = Vec::with_capacity(gn * 3);
        let offsets: [(isize, isize); 6] = [(4, 0), (0, 4), (6, 6), (6, -6), (10, 0), (0, 10)];
        let mut nx_vals: Vec<f32> = Vec::with_capacity(gn);
        let mut ny_vals: Vec<f32> = Vec::with_capacity(gn);
        for y in 0..gh {
            for x in 0..gw {
                let i = y * gw + x;
                if cov_mask[i] <= 0.0 {
                    continue;
                }
                nx_vals.push(normals[i].x);
                ny_vals.push(normals[i].y);
                if spec_conf_orig[i] > 0.10 || c_step_edge[i] > 0.28 {
                    continue;
                }
                let yi = c_luma[i];
                if !(0.018..=0.84).contains(&yi) {
                    continue;
                }
                let chi = c_ch[i];
                let ni = normals[i];
                let li = yi.ln();

                for &(dx, dy) in &offsets {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0 || ny < 0 || nx >= gw as isize || ny >= gh as isize {
                        continue;
                    }
                    let j = ny as usize * gw + nx as usize;
                    if cov_mask[j] <= 0.0 || spec_conf_orig[j] > 0.10 || c_step_edge[j] > 0.28 {
                        continue;
                    }
                    let yj = c_luma[j];
                    if !(0.018..=0.84).contains(&yj) {
                        continue;
                    }
                    let mx = (x as isize + dx / 2) as usize;
                    let my = (y as isize + dy / 2) as usize;
                    let m = my * gw + mx;
                    if cov_mask[m] <= 0.0 || c_step_edge[m] > 0.32 {
                        continue;
                    }
                    let chj = c_ch[j];
                    let chm = c_ch[m];
                    let dch2 = (chi[0] - chj[0]).powi(2)
                        + (chi[1] - chj[1]).powi(2)
                        + (chi[2] - chj[2]).powi(2);
                    let dchm2 = (chi[0] - chm[0]).powi(2)
                        + (chi[1] - chm[1]).powi(2)
                        + (chi[2] - chm[2]).powi(2);
                    if dch2 > 0.026 * 0.026 || dchm2 > 0.030 * 0.030 {
                        continue;
                    }
                    let dlog = li - yj.ln();
                    if dlog.abs() > 0.85 {
                        continue;
                    }
                    let dnx = ni.x - normals[j].x;
                    let dny = ni.y - normals[j].y;
                    if dnx * dnx + dny * dny < 0.08 * 0.08 {
                        continue;
                    }
                    let w_pair = (-dch2 / (2.0 * 0.014 * 0.014)).exp()
                        * (1.0 - c_step_edge[i])
                        * (1.0 - c_step_edge[j]);
                    pairs.push(([dnx, dny], dlog, w_pair));
                }
            }
        }

        // Gate on interior curvature so a bevel alone cannot drive the fit.
        let (nx_med, ny_med, var_xy) = if !nx_vals.is_empty() {
            let mx = nx_vals.iter().sum::<f32>() / nx_vals.len() as f32;
            let my = ny_vals.iter().sum::<f32>() / ny_vals.len() as f32;
            let vxy = nx_vals.iter().map(|&v| (v - mx).powi(2)).sum::<f32>() / nx_vals.len() as f32
                + ny_vals.iter().map(|&v| (v - my).powi(2)).sum::<f32>() / ny_vals.len() as f32;
            nx_vals.sort_unstable_by(f32::total_cmp);
            ny_vals.sort_unstable_by(f32::total_cmp);
            (nx_vals[nx_vals.len() / 2], ny_vals[ny_vals.len() / 2], vxy)
        } else {
            (0.0, 0.0, 0.0)
        };

        let mut g_xy = [0.0f32; 2];
        let mut light_conf = 0.0f32;
        let curv_gate = ((var_xy - 0.04) / 0.10).clamp(0.0, 1.0);
        if pairs.len() >= 50 && curv_gate > 0.05 {
            let mut weights: Vec<f32> = pairs.iter().map(|p| p.2).collect();
            let lambda = 4.0f64;
            for iter in 0..2 {
                let (mut a00, mut a01, mut a11) = (lambda, 0.0f64, lambda);
                let (mut b0, mut b1) = (0.0f64, 0.0f64);
                for (k, &(dn, dlog, _)) in pairs.iter().enumerate() {
                    let w = weights[k] as f64;
                    let (x, y) = (dn[0] as f64, dn[1] as f64);
                    a00 += w * x * x;
                    a01 += w * x * y;
                    a11 += w * y * y;
                    b0 += w * x * dlog as f64;
                    b1 += w * y * dlog as f64;
                }
                let det = a00 * a11 - a01 * a01;
                if det.abs() < 1e-12 {
                    g_xy = [0.0, 0.0];
                    break;
                }
                g_xy = [
                    ((a11 * b0 - a01 * b1) / det) as f32,
                    ((a00 * b1 - a01 * b0) / det) as f32,
                ];
                if iter == 0 {
                    let delta = 0.14f32;
                    for (k, &(dn, dlog, base_w)) in pairs.iter().enumerate() {
                        let pred = g_xy[0] * dn[0] + g_xy[1] * dn[1];
                        let err = (dlog - pred).abs();
                        let huber = if err <= delta { 1.0 } else { delta / err };
                        weights[k] = base_w * huber;
                    }
                }
            }
            let (mut s_xy, mut s_xx, mut s_yy, mut w_sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (k, &(dn, dlog, _)) in pairs.iter().enumerate() {
                let w = weights[k] as f64;
                let pred = (g_xy[0] * dn[0] + g_xy[1] * dn[1]) as f64;
                let y = dlog as f64;
                s_xy += w * pred * y;
                s_xx += w * pred * pred;
                s_yy += w * y * y;
                w_sum += w;
            }
            let corr = if s_xx > 1e-8 && s_yy > 1e-8 {
                (s_xy / (s_xx * s_yy).sqrt()).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            let support_conf = ((w_sum as f32) / 140.0).clamp(0.0, 1.0);
            light_conf = ((corr - 0.25) / 0.42).clamp(0.0, 1.0) * support_conf * curv_gate;
        }

        let mut delight_log_grid = vec![0.0f32; gn];
        if light_conf > 0.02 {
            for i in 0..gn {
                let shade = g_xy[0] * (normals[i].x - nx_med) + g_xy[1] * (normals[i].y - ny_med);
                // Bounded zero-mean linear gain in [0.74x, 1.38x]
                delight_log_grid[i] = (-shade * 0.70 * light_conf).clamp(-0.30, 0.32);
            }
        }
        (delight_log_grid, light_conf)
    }
    pub(super) fn microtexture(self, samples: &Samples, cov_mask: &[f32]) -> Vec<f32> {
        let Self { gw, gh, .. } = self;
        let gn = gw * gh;
        let Samples {
            c_micro_var,
            c_step_edge,
            ..
        } = samples;
        // High-frequency fibrous/pebbled micro-texture roughness cue (excludes sharp macro edges)
        let mut micro_tex_only = vec![0.0f32; gn];
        for i in 0..gn {
            micro_tex_only[i] = c_micro_var[i] * (1.0 - c_step_edge[i]);
        }
        separable_scalar_mean(&micro_tex_only, cov_mask, gw, gh, 2)
    }
}
