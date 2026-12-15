//! Estimate dielectric appearance from one projected exposure. Work on a bounded
//! grid, reject unsupported highlights and apply corrections to observed pixels
//! only. Neither roughness nor diffuse colour is a measured physical quantity.
use super::Mesh;
use glam::Vec3;
use image::{Rgb, RgbImage};
use serde_json::{json, Value};

mod peaks;
mod shading;

const SRGB_TO_LIN_LEN: usize = 256;
const LIN_TO_SRGB_LEN: usize = 4096;

struct Luts {
    to_lin: [f32; SRGB_TO_LIN_LEN],
    to_srgb: [u8; LIN_TO_SRGB_LEN + 1],
}

impl Luts {
    fn new() -> Self {
        let mut to_lin = [0.0f32; SRGB_TO_LIN_LEN];
        for i in 0..SRGB_TO_LIN_LEN {
            let s = i as f32 / 255.0;
            to_lin[i] = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
        }
        let mut to_srgb = [0u8; LIN_TO_SRGB_LEN + 1];
        for i in 0..=LIN_TO_SRGB_LEN {
            let l = i as f32 / LIN_TO_SRGB_LEN as f32;
            let s = if l <= 0.0031308 {
                l * 12.92
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            };
            to_srgb[i] = (s * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        Self { to_lin, to_srgb }
    }

    #[inline(always)]
    fn rgb_to_lin(&self, c: [u8; 3]) -> [f32; 3] {
        [
            self.to_lin[c[0] as usize],
            self.to_lin[c[1] as usize],
            self.to_lin[c[2] as usize],
        ]
    }

    #[inline(always)]
    fn lin_to_u8(&self, v: f32) -> u8 {
        let idx = (v.clamp(0.0, 1.0) * LIN_TO_SRGB_LEN as f32).round() as usize;
        self.to_srgb[idx.min(LIN_TO_SRGB_LEN)]
    }
}

#[inline(always)]
fn lin_luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

#[inline(always)]
fn chroma_sat(c: [f32; 3]) -> ([f32; 3], f32) {
    let sum = c[0] + c[1] + c[2] + 0.02;
    let ch = [c[0] / sum, c[1] / sum, c[2] / sum];
    let hi = c[0].max(c[1]).max(c[2]);
    let lo = c[0].min(c[1]).min(c[2]);
    let sat = (hi - lo) / (hi + 0.035);
    (ch, sat)
}

#[inline(always)]
fn hue_bin(c: [f32; 3]) -> usize {
    let rg = c[0] - c[1];
    let yb = 0.5 * (c[0] + c[1]) - c[2];
    let ang = yb.atan2(rg) + std::f32::consts::PI;
    ((ang * (16.0 / std::f32::consts::TAU)).floor() as usize) & 15
}

#[inline(always)]
fn bilerp_f32(grid: &[f32], gw: usize, gh: usize, fx: f32, fy: f32) -> f32 {
    let x = fx.clamp(0.0, (gw - 1) as f32);
    let y = fy.clamp(0.0, (gh - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(gw - 1);
    let y1 = (y0 + 1).min(gh - 1);
    let tx = x - x0 as f32;
    let ty = y - y0 as f32;
    let a = grid[y0 * gw + x0] * (1.0 - tx) + grid[y0 * gw + x1] * tx;
    let b = grid[y1 * gw + x0] * (1.0 - tx) + grid[y1 * gw + x1] * tx;
    a * (1.0 - ty) + b * ty
}

#[inline(always)]
fn bilerp_rgb(grid: &[[f32; 3]], gw: usize, gh: usize, fx: f32, fy: f32) -> [f32; 3] {
    let x = fx.clamp(0.0, (gw - 1) as f32);
    let y = fy.clamp(0.0, (gh - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(gw - 1);
    let y1 = (y0 + 1).min(gh - 1);
    let tx = x - x0 as f32;
    let ty = y - y0 as f32;
    let c00 = grid[y0 * gw + x0];
    let c10 = grid[y0 * gw + x1];
    let c01 = grid[y1 * gw + x0];
    let c11 = grid[y1 * gw + x1];
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        let a = c00[k] * (1.0 - tx) + c10[k] * tx;
        let b = c01[k] * (1.0 - tx) + c11[k] * tx;
        out[k] = a * (1.0 - ty) + b * ty;
    }
    out
}

fn median_small(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable_by(f32::total_cmp);
    vals[vals.len() / 2]
}

#[derive(Clone, Copy)]
struct Chart {
    w: usize,
    h: usize,
    front_w: usize,
    gw: usize,
    gh: usize,
}

struct Samples {
    c_rgb: Vec<[f32; 3]>,
    c_luma: Vec<f32>,
    c_sat: Vec<f32>,
    c_ch: Vec<[f32; 3]>,
    c_step_edge: Vec<f32>,
    c_micro_var: Vec<f32>,
    c_peak_luma: Vec<f32>,
    c_peak_rgb: Vec<[f32; 3]>,
    c_peak_xy: Vec<(usize, usize)>,
}

struct Finish {
    spec_conf: Vec<f32>,
    bg_rgb: Vec<[f32; 3]>,
    hue_gloss: [f32; 16],
    global_gloss: f32,
    highlight_fraction: f32,
    original: Vec<f32>,
}

impl Chart {
    // UVs still describe two equal charts here. The side chart is applied on export.
    fn support(self, mesh: &Mesh) -> (Vec<f32>, Vec<Vec3>) {
        let Self { gw, gh, .. } = self;
        let gn = gw * gh;
        let mut norm_sum = vec![Vec3::ZERO; gn];
        let mut cov_cnt = vec![0.0f32; gn];
        if !mesh.idx.is_empty() && mesh.uv.len() == mesh.xyz.len() {
            for tri in mesh.idx.chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= mesh.xyz.len() || i1 >= mesh.xyz.len() || i2 >= mesh.xyz.len() {
                    continue;
                }
                let u_mid = (mesh.uv[i0][0] + mesh.uv[i1][0] + mesh.uv[i2][0]) * (1.0 / 3.0);
                if u_mid >= 0.5 {
                    continue;
                }
                let v_mid = (mesh.uv[i0][1] + mesh.uv[i1][1] + mesh.uv[i2][1]) * (1.0 / 3.0);
                let p0 = mesh.xyz[i0];
                let p1 = mesh.xyz[i1];
                let p2 = mesh.xyz[i2];
                let fnrm = (p1 - p0).cross(p2 - p0);
                if mesh.sampled_volume && fnrm.z <= 0. {
                    continue;
                }
                let area = fnrm.length();
                if !(area > 1e-12) {
                    continue;
                }
                let gx = ((u_mid * 2.0) * gw as f32).clamp(0.0, (gw - 1) as f32) as usize;
                let gy = (v_mid * gh as f32).clamp(0.0, (gh - 1) as f32) as usize;
                let cell = gy * gw + gx;
                norm_sum[cell] += fnrm;
                cov_cnt[cell] += area;
            }
        }

        let has_geo_cov = cov_cnt.iter().any(|&c| c > 0.0);
        let mut cov_mask = vec![0.0f32; gn];
        let mut normals = vec![Vec3::Z; gn];
        if has_geo_cov {
            let mut n_cur = norm_sum.clone();
            let mut c_cur = cov_cnt.clone();
            for _ in 0..2 {
                let n_prev = n_cur.clone();
                let c_prev = c_cur.clone();
                for y in 0..gh {
                    for x in 0..gw {
                        let i = y * gw + x;
                        let mut ns = n_prev[i] * 2.0;
                        let mut cs = c_prev[i] * 2.0;
                        for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                            let nx = x as isize + dx;
                            let ny = y as isize + dy;
                            if nx >= 0 && nx < gw as isize && ny >= 0 && ny < gh as isize {
                                let j = ny as usize * gw + nx as usize;
                                ns += n_prev[j];
                                cs += c_prev[j];
                            }
                        }
                        n_cur[i] = ns;
                        c_cur[i] = cs;
                    }
                }
            }
            for i in 0..gn {
                if cov_cnt[i] > 0.0 {
                    cov_mask[i] = 1.0;
                }
                if c_cur[i] > 1e-12 {
                    normals[i] = n_cur[i].try_normalize().unwrap_or(Vec3::Z);
                }
            }
            // Erode 1 coarse cell from silhouette boundary so atlas dilation padding never enters stats
            let raw_cov = cov_mask.clone();
            for y in 0..gh {
                for x in 0..gw {
                    let i = y * gw + x;
                    if raw_cov[i] <= 0.0 {
                        continue;
                    }
                    if x == 0
                        || y == 0
                        || x + 1 == gw
                        || y + 1 == gh
                        || raw_cov[i - 1] <= 0.0
                        || raw_cov[i + 1] <= 0.0
                        || raw_cov[i - gw] <= 0.0
                        || raw_cov[i + gw] <= 0.0
                    {
                        cov_mask[i] = 0.0;
                    }
                }
            }
        } else {
            for y in 1..gh.saturating_sub(1) {
                for x in 1..gw.saturating_sub(1) {
                    cov_mask[y * gw + x] = 1.0;
                }
            }
        }
        (cov_mask, normals)
    }
    fn sample(self, raw: &[u8], luts: &Luts) -> Samples {
        let Self {
            gw,
            gh,
            w,
            h,
            front_w,
        } = self;
        let gn = gw * gh;
        let mut c_rgb = vec![[0.0f32; 3]; gn];
        let mut c_luma = vec![0.0f32; gn];
        let mut c_sat = vec![0.0f32; gn];
        let mut c_ch = vec![[0.0f32; 3]; gn];
        let mut c_step_edge = vec![0.0f32; gn];
        let mut c_micro_var = vec![0.0f32; gn];
        let mut c_peak_luma = vec![0.0f32; gn];
        let mut c_peak_rgb = vec![[0.0f32; 3]; gn];
        let mut c_peak_xy = vec![(0usize, 0usize); gn];

        let cell_w = front_w as f32 / gw as f32;
        let cell_h = h as f32 / gh as f32;
        for gy in 0..gh {
            let y0 = (gy as f32 * cell_h).floor() as usize;
            let y1 = (((gy + 1) as f32 * cell_h).ceil() as usize)
                .min(h)
                .max(y0 + 1);
            for gx in 0..gw {
                let x0 = (gx as f32 * cell_w).floor() as usize;
                let x1 = (((gx + 1) as f32 * cell_w).ceil() as usize)
                    .min(front_w)
                    .max(x0 + 1);
                let mut sr = 0.0f32;
                let mut sg = 0.0f32;
                let mut sb = 0.0f32;
                let mut sy = 0.0f32;
                let mut sy2 = 0.0f32;
                let mut max_step = 0.0f32;
                let mut step_hits = 0.0f32;
                let mut peak_y = -1.0f32;
                let mut peak_c = [0.0f32; 3];
                let mut peak_xy = ((x0 + x1) / 2, (y0 + y1) / 2);
                let mut cnt = 0.0f32;
                for py in y0..y1 {
                    let row = py * w * 3;
                    for px in x0..x1 {
                        let o = row + px * 3;
                        let lin = luts.rgb_to_lin([raw[o], raw[o + 1], raw[o + 2]]);
                        let yv = lin_luma(lin);
                        sr += lin[0];
                        sg += lin[1];
                        sb += lin[2];
                        sy += yv;
                        sy2 += yv * yv;
                        cnt += 1.0;
                        if yv > peak_y {
                            peak_y = yv;
                            peak_c = lin;
                            peak_xy = (px, py);
                        }
                        if px + 1 < front_w && py + 1 < h {
                            let orx = row + (px + 1) * 3;
                            let ory = (py + 1) * w * 3 + px * 3;
                            let lx = luts.rgb_to_lin([raw[orx], raw[orx + 1], raw[orx + 2]]);
                            let ly = luts.rgb_to_lin([raw[ory], raw[ory + 1], raw[ory + 2]]);
                            let dy_step = (yv - lin_luma(lx)).abs().max((yv - lin_luma(ly)).abs());
                            let (_, s0) = chroma_sat(lin);
                            let (_, sx) = chroma_sat(lx);
                            let (_, sy_) = chroma_sat(ly);
                            let ds_step = (s0 - sx).abs().max((s0 - sy_).abs());
                            if dy_step > max_step {
                                max_step = dy_step;
                            }
                            if dy_step > 0.24 || (dy_step > 0.14 && ds_step > 0.22) {
                                step_hits += 1.0;
                            }
                        }
                    }
                }
                let inv = 1.0 / cnt.max(1.0);
                let rgb = [sr * inv, sg * inv, sb * inv];
                let ym = sy * inv;
                let var = (sy2 * inv - ym * ym).max(0.0).sqrt();
                let (ch, sat) = chroma_sat(rgb);
                let i = gy * gw + gx;
                c_rgb[i] = rgb;
                c_luma[i] = ym;
                c_sat[i] = sat;
                c_ch[i] = ch;
                c_peak_luma[i] = peak_y;
                c_peak_rgb[i] = peak_c;
                c_peak_xy[i] = peak_xy;
                c_step_edge[i] =
                    ((step_hits * inv) * 4.0 + ((max_step - 0.22) * 2.0).max(0.0)).clamp(0.0, 1.0);
                c_micro_var[i] = var;
            }
        }

        Samples {
            c_rgb,
            c_luma,
            c_sat,
            c_ch,
            c_step_edge,
            c_micro_var,
            c_peak_luma,
            c_peak_rgb,
            c_peak_xy,
        }
    }

    fn apply(
        self,
        mesh: &mut Mesh,
        luts: &Luts,
        finish: Finish,
        delight_log_grid: Vec<f32>,
        micro_tex_smooth: Vec<f32>,
    ) {
        let Self {
            gw,
            gh,
            w,
            h,
            front_w,
        } = self;
        let Finish {
            spec_conf,
            bg_rgb,
            hue_gloss,
            global_gloss,
            ..
        } = finish;
        let mut mr = RgbImage::from_pixel(w as u32, h as u32, Rgb([255, 209, 0]));
        let inv_fw = gw as f32 / front_w as f32;
        let inv_h = gh as f32 / h as f32;

        // A mostly matte image does not need a polar hue conversion per pixel.
        let tinted = hue_gloss.iter().any(|&g| g > 0.);
        let gloss = |rgb, sat: f32| {
            let affinity = ((sat - 0.065) / 0.09).clamp(0., 1.);
            let colour = if tinted && affinity > 0. {
                hue_gloss[hue_bin(rgb)] * affinity
            } else {
                0.
            };
            colour + global_gloss * (1. - affinity) * 0.30
        };
        let img_mut = &mut mesh.fabric;
        for y in 0..h {
            let fy = (y as f32 + 0.5) * inv_h - 0.5;
            let extent = if tinted || global_gloss > 0.0 {
                w
            } else {
                front_w
            };
            for x in 0..extent {
                let pix = img_mut.get_pixel_mut(x as u32, y as u32);
                let mut lin = luts.rgb_to_lin(pix.0);
                let y0 = lin_luma(lin);
                let (_, sat0) = chroma_sat(lin);

                let rough = if x < front_w {
                    let fx = (x as f32 + 0.5) * inv_fw - 0.5;
                    let sc = bilerp_f32(&spec_conf, gw, gh, fx, fy);
                    let bg = bilerp_rgb(&bg_rgb, gw, gh, fx, fy);
                    let yb = lin_luma(bg);
                    let (_, sb) = chroma_sat(bg);
                    let dlog = bilerp_f32(&delight_log_grid, gw, gh, fx, fy);
                    let mtex = bilerp_f32(&micro_tex_smooth, gw, gh, fx, fy);

                    // Attenuate only locally desaturated, positive neutral excess.
                    // Subtract neutral excess directly on unclipped pixels to preserve fine
                    // surface texture/speckles; blend toward surround diffuse chroma on clipped cores.
                    if sc > 0.06 && sb > 0.075 {
                        let dr = lin[0] - bg[0];
                        let dg = lin[1] - bg[1];
                        let db = lin[2] - bg[2];
                        let d_min = dr.min(dg).min(db);
                        let dy = y0 - yb;
                        if d_min > 0.015 && dy > 0.030 && sat0 < sb * 0.92 {
                            let pix_desat = ((sb - sat0) / sb).clamp(0.0, 1.0);
                            let pix_gate = (((dy - 0.030) / 0.10).clamp(0.0, 1.0)
                                * ((pix_desat - 0.07) / 0.25).clamp(0.0, 1.0))
                            .clamp(0.0, 1.0);
                            let atten = (sc * pix_gate * 0.92).clamp(0.0, 0.92);
                            if atten > 0.01 {
                                let lin_max = lin[0].max(lin[1]).max(lin[2]);
                                let clip_w = ((lin_max - 0.88) / 0.10).clamp(0.0, 1.0);
                                let target_y = (yb + dy * 0.06).min(0.92);
                                let scale = target_y / yb.max(0.015);
                                let spec_sub = (d_min * 0.94).max(0.0);
                                for k in 0..3 {
                                    let sub_target = (lin[k] - spec_sub).clamp(0.0, 1.0);
                                    let bg_target = (bg[k] * scale).clamp(0.0, 1.0);
                                    let diff_target =
                                        sub_target * (1.0 - clip_w) + bg_target * clip_w;
                                    lin[k] = lin[k] * (1.0 - atten) + diff_target * atten;
                                }
                            }
                        }
                    }

                    // Apply the bounded, zero-mean illumination correction in linear light.
                    if dlog.abs() > 1e-4 {
                        let dark_guard = ((y0 - 0.008) / 0.025).clamp(0.0, 1.0);
                        let gain = (dlog * dark_guard).exp();
                        for k in 0..3 {
                            lin[k] = (lin[k] * gain).clamp(0.0, 1.0);
                        }
                    }

                    pix.0 = [
                        luts.lin_to_u8(lin[0]),
                        luts.lin_to_u8(lin[1]),
                        luts.lin_to_u8(lin[2]),
                    ];

                    // Infer roughness conservatively. There is no evidence for metalness.
                    let mat_rgb = if sc > 0.15 { bg } else { lin };
                    let (_, mat_sat) = chroma_sat(mat_rgb);
                    let mat_gloss = gloss(mat_rgb, mat_sat);
                    // Do not count a reflection's own high-frequency edges
                    // as surface texture under that same reflection.
                    let texture = mtex * (1.0 - sc).powi(2);
                    let micro_rough = ((texture - 0.012) * 3.8).clamp(0.0, 0.13);
                    let smooth_gate = (1.0 - micro_rough * 4.5).clamp(0.20, 1.0);
                    (0.82 + micro_rough - 0.54 * mat_gloss * smooth_gate - 0.08 * sc)
                        .clamp(0.24, 0.94)
                } else {
                    let mat_gloss = gloss(lin, sat0);
                    (0.82 - 0.52 * mat_gloss).clamp(0.28, 0.92)
                };

                mr.put_pixel(
                    x as u32,
                    y as u32,
                    Rgb([255, (rough * 255.0).round() as u8, 0]),
                );
            }
        }

        mesh.mr = Some(mr);
    }
}

pub(in super::super) fn finish(mesh: &mut Mesh) -> Value {
    let luts = Luts::new();
    let (w_u32, h_u32) = mesh.fabric.dimensions();
    let (w, h) = (w_u32 as usize, h_u32 as usize);
    if w < 4 || h < 4 {
        mesh.mr = Some(RgbImage::from_pixel(w_u32, h_u32, Rgb([255, 204, 0])));
        return json!({"mode":"neutral","reason":"insufficient_pixels"});
    }
    let split = mesh.profile.as_ref().map_or(1.0f32, |p| p.0);
    let front_w = ((w as f32 * split * 0.5).round() as usize).clamp(1, w);
    let gw = (front_w / 4).clamp(48, 112);
    let gh = (h / 4).clamp(48, 112);
    let chart = Chart {
        gw,
        gh,
        w,
        h,
        front_w,
    };
    let (coverage, normals) = chart.support(mesh);
    let raw = mesh.fabric.as_raw();
    let samples = chart.sample(raw, &luts);
    let layers = chart.highlights(&samples, &coverage, raw, &luts);
    let (light, confidence) = chart.shading(&samples, &coverage, &normals, &layers.original);
    let texture = chart.microtexture(&samples, &coverage);
    let report = json!({"mode":"single_view_dielectric","roughness":"inferred","corrected_chart":"front","highlight_fraction":layers.highlight_fraction, "shading_support":confidence});
    chart.apply(mesh, &luts, layers, light, texture);
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(glint: bool) -> Mesh {
        // Linear additive reflection and flat printed inlay of comparable
        // footprint on a coloured panel, next to a black/white boundary.
        let lut = Luts::new();
        let base = [135, 72, 52];
        let fabric = RgbImage::from_fn(384, 192, |x, y| {
            if x >= 192 {
                return Rgb([33, 67, 101]);
            }
            if x > 150 {
                return Rgb(if y < 96 { [255; 3] } else { [4; 3] });
            }
            let r2 = (x as f32 - 91.).powi(2) + (y as f32 - 100.).powi(2);
            if !glint {
                return Rgb(if r2 < 80. { [253; 3] } else { base });
            }
            let rise = 0.94 * (-r2 / 66.).exp();
            Rgb(lut.rgb_to_lin(base).map(|v| lut.lin_to_u8(v + rise)))
        });
        Mesh {
            fabric,
            ..Default::default()
        }
    }
    #[test]
    fn blurred_paint_is_not_additive_light() {
        let lut = Luts::new();
        let base = lut.rgb_to_lin([88, 109, 164]);
        let mut paint = Mesh {
            fabric: RgbImage::from_fn(384, 192, |x, y| {
                let r2 = (x as f32 - 83.).powi(2) + (y as f32 - 102.).powi(2);
                let mix = 0.93 * (-r2 / 99.).exp();
                Rgb(base.map(|v| lut.lin_to_u8(v * (1. - mix) + mix)))
            }),
            ..Default::default()
        };
        let old = paint.fabric.get_pixel(83, 102).0;
        let report = finish(&mut paint);
        assert_eq!(report["highlight_fraction"], 0.0);
        let new = paint.fabric.get_pixel(83, 102).0;
        assert!((0..3).all(|c| old[c].abs_diff(new[c]) <= 10));
    }

    #[test]
    fn distinguish_additive_glint_from_crisp_inlay() {
        let mut paint = sample(false);
        let mut gloss = sample(true);
        let paint0 = paint.fabric.clone();
        let gloss0 = gloss.fabric.clone();
        let a = finish(&mut paint);
        let b = finish(&mut gloss);
        assert_eq!(a["highlight_fraction"], 0.0);
        assert!(paint0 == paint.fabric);
        assert!(b["highlight_fraction"].as_f64().unwrap() > 0.0, "{b}");
        assert!(gloss.fabric.get_pixel(91, 100)[2] + 30 < gloss0.get_pixel(91, 100)[2]);
        let rough = gloss.mr.as_ref().unwrap();
        assert!(rough
            .pixels()
            .all(|c| c[0] == 255 && c[2] == 0 && (60..=240).contains(&c[1])));
        assert!(rough.get_pixel(91, 100)[1] < paint.mr.unwrap().get_pixel(91, 100)[1]);
        for (x, y, c) in gloss.fabric.enumerate_pixels() {
            if x > 150 {
                assert_eq!(c, gloss0.get_pixel(x, y));
            }
        }
        assert_eq!(b["shading_support"], 0.0);
    }

    #[test]
    fn preserve_broad_clipped_paint_with_a_soft_boundary() {
        let fabric = RgbImage::from_fn(512, 256, |x, y| {
            let edge = ((x as f32 - 96.).hypot(y as f32 - 133.) - 36.)
                .mul_add(-0.24, 0.5)
                .clamp(0., 1.);
            Rgb([76., 63., 21.].map(|v| (v + (255. - v) * edge).round() as u8))
        });
        let mut m = Mesh {
            fabric: fabric.clone(),
            ..Default::default()
        };
        let info = finish(&mut m);
        let worst = fabric
            .as_raw()
            .iter()
            .zip(m.fabric.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert!(worst <= 2, "changed paint by {worst} at {info}");
    }

    #[test]
    fn profile_and_rear_never_receive_primary_light_correction() {
        let mut model = sample(true);
        let input = model.fabric.clone();
        model.fabric = RgbImage::from_fn(512, 192, |x, y| *input.get_pixel(x % 384, y));
        model.profile = Some((0.75, Vec::new()));
        let initial = model.fabric.clone();
        finish(&mut model);
        for (x, y, c) in model.fabric.enumerate_pixels() {
            if x >= 192 {
                assert_eq!(c, initial.get_pixel(x, y));
            }
        }
        assert_ne!(
            model.fabric.get_pixel(91, 100),
            model.fabric.get_pixel(475, 100)
        );
    }
    #[test]
    fn insufficient_and_flat_charts_stay_neutral() {
        for (w, h) in [(3, 1), (4, 4), (11, 9), (120, 704)] {
            let fabric = RgbImage::from_pixel(w, h, Rgb([124, 124, 124]));
            let mut m = Mesh {
                fabric: fabric.clone(),
                ..Default::default()
            };
            let report = finish(&mut m);
            assert!(m.fabric == fabric);
            assert!(m.mr.unwrap().pixels().all(|p| p[1] > 190 && p[2] == 0));
            assert!(report["highlight_fraction"].is_null() || report["highlight_fraction"] == 0.);
        }
    }
}
