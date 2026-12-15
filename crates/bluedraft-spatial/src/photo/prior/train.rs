// Reproducible pure-Rust offline synthetic training recipe for `photo::prior`.
//
// Zero external dependencies, zero private data, zero subject-specific rules.
// Calls `super::extract_features_grid` directly so training and inference features
// are bit-for-bit identical by construction.
//
// To reproduce weights and held-out benchmarks:
//   cargo test --release reproduce_prior_training -- --ignored --nocapture
// Set `BLUEDRAFT_WRITE_PRIOR_WEIGHTS=/path/to/prior/weights.rs` to write the generated
// weight constants file directly.

use super::{extract_features_grid, silu, D_DIM, D_H1, D_H2, ENSEMBLE_K, GRID, S_DIM, S_H1, S_H2};
use std::f32::consts::PI;
use std::fmt::Write as _;
use std::time::Instant;

const FAMILIES: usize = 8;
const SAMPLES_PER_FAMILY: usize = 1000;
const FAMILY_NAMES: [&str; FAMILIES] = [
    "rounded_slab",
    "thick_box",
    "cylinder_vessel",
    "sphere_ellipsoid",
    "organic_multilobe",
    "cone_vase",
    "asymmetric_wedge",
    "thin_curved_cutout",
];

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline]
    fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / (1u64 << 24) as f32)
    }
    #[inline]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
    #[inline]
    fn log_uniform(&mut self, lo: f32, hi: f32) -> f32 {
        (lo.ln() + (hi.ln() - lo.ln()) * self.f32()).exp()
    }
    #[inline]
    fn usize(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.f32().max(1e-7);
        let u2 = self.f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
    fn shuffle(&mut self, slice: &mut [usize]) {
        for i in (1..slice.len()).rev() {
            let j = self.usize(i + 1);
            slice.swap(i, j);
        }
    }
}

#[derive(Clone)]
struct Sample {
    family: usize,
    f_sil: [f32; S_DIM],
    f_dep: [f32; D_DIM],
    log_depth: f32,
    roundness: f32,
}

enum Solid {
    RoundedSlab {
        hx: f32,
        hy: f32,
        hz: f32,
        corner_r: f32,
        bevel: f32,
        step_y: f32,
        step_hz: f32,
        relief_y: f32,
        relief_dz: f32,
    },
    ThickBox {
        hx: f32,
        hy: f32,
        hz: f32,
        corner_r: f32,
        relief_y: f32,
        relief_dz: f32,
    },
    Cylinder {
        rx: f32,
        hy: f32,
        rz: f32,
        has_neck: bool,
        neck_y: f32,
        neck_r: f32,
    },
    SuperEllipsoid {
        hx: f32,
        hy: f32,
        hz: f32,
        p_exp: f32,
        egg: f32,
    },
    MultiLobe {
        blobs: Vec<[f32; 6]>, // [cx, cy, cz, rx, ry, rz]
    },
    ConeVase {
        hy: f32,
        r_bot: f32,
        r_mid: f32,
        r_top: f32,
        ellip: f32,
    },
    AsymWedge {
        hx: f32,
        hy: f32,
        hz_bot: f32,
        hz_top: f32,
        step_mode: bool,
        step_y: f32,
        taper_x: f32,
    },
    ThinCutout {
        hx: f32,
        hy: f32,
        hz: f32,
        lobe_k: f32,
        lobe_a: f32,
        phase: f32,
    },
}

impl Solid {
    #[inline]
    fn contains(&self, x: f32, y: f32, z: f32) -> bool {
        match *self {
            Solid::RoundedSlab {
                hx,
                hy,
                hz,
                corner_r,
                bevel,
                step_y,
                step_hz,
                relief_y,
                relief_dz,
            } => {
                let rx = (x.abs() - (hx - corner_r)).max(0.0);
                let ry = (y.abs() - (hy - corner_r)).max(0.0);
                let d_xy = rx.hypot(ry) - corner_r;
                if d_xy > 0.0 {
                    return false;
                }
                let b_drop = if bevel > 1e-4 {
                    bevel * ((d_xy + bevel) / bevel).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let z_front = hz + if y < relief_y { relief_dz } else { 0.0 } - b_drop;
                let z_back = -(hz + if y < step_y { step_hz } else { 0.0 } - b_drop);
                z >= z_back && z <= z_front
            }
            Solid::ThickBox {
                hx,
                hy,
                hz,
                corner_r,
                relief_y,
                relief_dz,
            } => {
                let z_eff = z - if y < relief_y { relief_dz * 0.5 } else { 0.0 };
                let hz_eff = hz + if y < relief_y { relief_dz * 0.5 } else { 0.0 };
                let rx = (x.abs() - (hx - corner_r)).max(0.0);
                let ry = (y.abs() - (hy - corner_r)).max(0.0);
                let rz = (z_eff.abs() - (hz_eff - corner_r * 0.6)).max(0.0);
                (rx * rx + ry * ry + rz * rz).sqrt() <= corner_r
            }
            Solid::Cylinder {
                rx,
                hy,
                rz,
                has_neck,
                neck_y,
                neck_r,
            } => {
                if y.abs() > hy {
                    return false;
                }
                let s = if has_neck {
                    let t = ((y - neck_y) / (0.22 * hy).max(0.05)).clamp(0.0, 1.0);
                    1.0 - (1.0 - neck_r) * (t * t * (3.0 - 2.0 * t))
                } else {
                    1.0
                };
                let nx = x / (rx * s);
                let nz = z / (rz * s);
                nx * nx + nz * nz <= 1.0
            }
            Solid::SuperEllipsoid {
                hx,
                hy,
                hz,
                p_exp,
                egg,
            } => {
                let sx = (1.0 + egg * (y / hy.max(0.1))).clamp(0.65, 1.35);
                (x.abs() / (hx * sx)).powf(p_exp)
                    + (y.abs() / hy).powf(p_exp)
                    + (z.abs() / hz).powf(p_exp)
                    <= 1.0
            }
            Solid::MultiLobe { ref blobs } => {
                for b in blobs {
                    let dx = (x - b[0]) / b[3];
                    let dy = (y - b[1]) / b[4];
                    let dz = (z - b[2]) / b[5];
                    if dx * dx + dy * dy + dz * dz <= 1.0 {
                        return true;
                    }
                }
                false
            }
            Solid::ConeVase {
                hy,
                r_bot,
                r_mid,
                r_top,
                ellip,
            } => {
                if y.abs() > hy {
                    return false;
                }
                let t = ((y + hy) / (2.0 * hy)).clamp(0.0, 1.0);
                let u = 1.0 - t;
                let r = (u * u * r_bot + 2.0 * u * t * r_mid + t * t * r_top).max(0.03);
                let nx = x / r;
                let nz = z / (r * ellip);
                nx * nx + nz * nz <= 1.0
            }
            Solid::AsymWedge {
                hx,
                hy,
                hz_bot,
                hz_top,
                step_mode,
                step_y,
                taper_x,
            } => {
                if y.abs() > hy {
                    return false;
                }
                let t = ((y + hy) / (2.0 * hy)).clamp(0.0, 1.0);
                let hx_loc = hx * (1.0 - taper_x * t);
                if x.abs() > hx_loc {
                    return false;
                }
                if step_mode {
                    let hz_loc = if y < step_y { hz_bot } else { hz_top };
                    z >= -hz_bot && z <= -hz_bot + 2.0 * hz_loc
                } else {
                    let hz_loc = hz_bot * (1.0 - t) + hz_top * t;
                    z.abs() <= hz_loc
                }
            }
            Solid::ThinCutout {
                hx,
                hy,
                hz,
                lobe_k,
                lobe_a,
                phase,
            } => {
                if z.abs() > hz {
                    return false;
                }
                let ux = x / hx;
                let uy = y / hy;
                let rad = ux.hypot(uy);
                let ang = uy.atan2(ux);
                rad <= 1.0 + lobe_a * (lobe_k * ang + phase).cos()
            }
        }
    }
}

fn box_blur_2d(img: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 {
        return img.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let k = (2 * radius + 1) as f32;
    for y in 0..h {
        let row = &img[y * w..(y + 1) * w];
        for x in 0..w {
            let mut sum = 0.0f32;
            for d in -(radius as isize)..=(radius as isize) {
                let xx = (x as isize + d).clamp(0, (w - 1) as isize) as usize;
                sum += row[xx];
            }
            tmp[y * w + x] = sum / k;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f32;
            for d in -(radius as isize)..=(radius as isize) {
                let yy = (y as isize + d).clamp(0, (h - 1) as isize) as usize;
                sum += tmp[yy * w + x];
            }
            out[y * w + x] = sum / k;
        }
    }
    out
}

fn quantile_clone(vals: &[f32], q: f32) -> f32 {
    let mut v = vals.to_vec();
    v.sort_by(f32::total_cmp);
    super::quantile_sorted(&v, q)
}

mod review {
    include!("review.rs");
}

fn sample_family(rng: &mut Rng, family: usize) -> Option<Sample> {
    sample_with_solid(rng, family).map(|(s, _, _)| s)
}

fn sample_with_solid(rng: &mut Rng, family: usize) -> Option<(Sample, Solid, [f32; 3])> {
    // Build generic 3D solid AND exact object-frame intrinsic (obj_w, obj_d, bbox_bound, roundness).
    let (solid, bbox, true_depth_ratio, roundness) = match family {
        0 => {
            // Thin to medium rounded/beveled rectangular slab (log-uniform 0.08..0.38 depth)
            let hx = 0.5f32;
            let hy = rng.range(0.30, 1.08);
            let hz = rng.log_uniform(0.04, 0.18);
            let corner_r = rng.range(0.0, 0.16);
            let bevel = rng.range(0.0, 0.035);
            let step_y = rng.range(-0.35 * hy, 0.35 * hy);
            let step_hz = if rng.f32() < 0.45 {
                hz * rng.range(0.10, 0.35)
            } else {
                0.0
            };
            let relief_y = rng.range(-0.30 * hy, 0.30 * hy);
            let relief_dz = if rng.f32() < 0.50 {
                hz * rng.range(0.04, 0.14)
            } else {
                0.0
            };
            let obj_d = (hz + relief_dz) + (hz + step_hz);
            let rnd = (0.05 + corner_r * 0.8 + bevel * 1.4).clamp(0.04, 0.26);
            (
                Solid::RoundedSlab {
                    hx,
                    hy,
                    hz,
                    corner_r,
                    bevel,
                    step_y,
                    step_hz,
                    relief_y,
                    relief_dz,
                },
                [hx, hy, hz + step_hz.max(relief_dz)],
                obj_d / (2.0 * hx),
                rnd,
            )
        }
        1 => {
            // General rectangular box / housing (log-uniform 0.22..0.90 depth)
            let hx = 0.5f32;
            let hy = rng.range(0.32, 0.95);
            let hz = rng.log_uniform(0.11, 0.44);
            let corner_r = rng.range(0.0, 0.12);
            let relief_y = rng.range(-0.3 * hy, 0.3 * hy);
            let relief_dz = if rng.f32() < 0.35 {
                hz * rng.range(0.03, 0.10)
            } else {
                0.0
            };
            let obj_d = 2.0 * hz + relief_dz;
            let rnd = (0.05 + corner_r * 1.0).clamp(0.05, 0.24);
            (
                Solid::ThickBox {
                    hx,
                    hy,
                    hz,
                    corner_r,
                    relief_y,
                    relief_dz,
                },
                [hx, hy, hz + relief_dz],
                obj_d / (2.0 * hx),
                rnd,
            )
        }
        2 => {
            // Vertical cylinder / bottle / can / vessel
            let rx = 0.5f32;
            let hy = rng.range(0.35, 1.35);
            let ellip = rng.range(0.82, 1.18);
            let rz = rx * ellip;
            let has_neck = rng.f32() < 0.50;
            let neck_y = rng.range(0.22 * hy, 0.55 * hy);
            let neck_r = rng.range(0.28, 0.58);
            let rnd = rng.range(0.76, 0.95);
            (
                Solid::Cylinder {
                    rx,
                    hy,
                    rz,
                    has_neck,
                    neck_y,
                    neck_r,
                },
                [rx, hy, rz],
                rz / rx,
                rnd,
            )
        }
        3 => {
            // Sphere / ellipsoid / egg / rounded cushion
            let hx = 0.5f32;
            let hy = rng.range(0.35, 0.95);
            let hz = rng.range(0.24, 0.56);
            let p_exp = rng.range(1.85, 3.1);
            let egg = rng.range(-0.18, 0.18);
            // Exact max half-width occurs near y where (1 + egg*y/hy) * (1 - |y/hy|^p)^(1/p) peaks.
            let mut max_x = hx;
            for k in 0..=40 {
                let u = -1.0 + 2.0 * (k as f32 / 40.0);
                let rem = (1.0 - u.abs().powf(p_exp)).max(0.0).powf(1.0 / p_exp);
                let sx = (1.0 + egg * u).clamp(0.65, 1.35);
                max_x = max_x.max(hx * sx * rem);
            }
            let rnd = (1.0 - (p_exp - 2.0) * 0.14).clamp(0.72, 0.99);
            (
                Solid::SuperEllipsoid {
                    hx,
                    hy,
                    hz,
                    p_exp,
                    egg,
                },
                [max_x * 1.02, hy, hz],
                hz / max_x,
                rnd,
            )
        }
        4 => {
            // Multi-lobe organic articulated volume (3..8 ellipsoids)
            let torso_rx = rng.range(0.36, 0.48);
            let torso_ry = rng.range(0.35, 0.58);
            let torso_rz = torso_rx * rng.range(0.72, 1.08);
            let head_r = torso_rx * rng.range(0.62, 1.05);
            let head_ry = head_r * rng.range(0.80, 1.12);
            let head_rz = head_r * rng.range(0.78, 1.08);
            let head_y = torso_ry * rng.range(0.70, 1.06);
            let mut blobs = vec![
                [0.0, -0.18 * torso_ry, 0.0, torso_rx, torso_ry, torso_rz],
                [
                    0.0,
                    head_y,
                    rng.range(-0.04, 0.08),
                    head_r,
                    head_ry,
                    head_rz,
                ],
            ];
            if rng.f32() < 0.78 {
                let ex = head_r * rng.range(0.42, 0.85);
                let ey = head_y + head_ry * rng.range(0.65, 1.15);
                let erx = head_r * rng.range(0.18, 0.38);
                let ery = head_r * rng.range(0.28, 0.78);
                let erz = erx * rng.range(0.55, 0.95);
                blobs.push([-ex, ey, 0.0, erx, ery, erz]);
                blobs.push([ex, ey, 0.0, erx, ery, erz]);
            }
            if rng.f32() < 0.75 {
                let ax = torso_rx * rng.range(0.72, 1.12);
                let ay = rng.range(-0.15, 0.25) * torso_ry;
                let arx = torso_rx * rng.range(0.24, 0.45);
                let ary = torso_ry * rng.range(0.25, 0.55);
                let arz = arx * rng.range(0.65, 1.0);
                let az = rng.range(-0.04, 0.08);
                blobs.push([-ax, ay, az, arx, ary, arz]);
                blobs.push([ax, ay, az, arx, ary, arz]);
            }
            if rng.f32() < 0.70 {
                let fx = torso_rx * rng.range(0.35, 0.65);
                let fy = -torso_ry * rng.range(0.85, 1.15);
                let frx = torso_rx * rng.range(0.24, 0.42);
                let fry = torso_ry * rng.range(0.22, 0.45);
                let frz = frx * rng.range(0.85, 1.35);
                let fz = rng.range(0.0, 0.14);
                blobs.push([-fx, fy, fz, frx, fry, frz]);
                blobs.push([fx, fy, fz, frx, fry, frz]);
            }
            if rng.f32() < 0.45 {
                let sr = head_r * rng.range(0.22, 0.40);
                blobs.push([0.0, head_y - 0.12 * head_ry, head_rz * 0.75, sr, sr * 0.85, sr * 0.9]);
            }
            let min_x = blobs.iter().map(|b| b[0] - b[3]).fold(f32::INFINITY, f32::min);
            let max_x = blobs.iter().map(|b| b[0] + b[3]).fold(f32::NEG_INFINITY, f32::max);
            let min_z = blobs.iter().map(|b| b[2] - b[5]).fold(f32::INFINITY, f32::min);
            let max_z = blobs.iter().map(|b| b[2] + b[5]).fold(f32::NEG_INFINITY, f32::max);
            let bx = blobs.iter().map(|b| b[0].abs() + b[3]).fold(0.0f32, f32::max);
            let by = blobs.iter().map(|b| b[1].abs() + b[4]).fold(0.0f32, f32::max);
            let bz = blobs.iter().map(|b| b[2].abs() + b[5]).fold(0.0f32, f32::max);
            let rnd = rng.range(0.78, 0.98);
            (
                Solid::MultiLobe { blobs },
                [bx, by, bz],
                (max_z - min_z) / (max_x - min_x).max(1e-4),
                rnd,
            )
        }
        5 => {
            // Surface of revolution: cone / frustum / vase / hourglass
            let hy = rng.range(0.40, 1.25);
            let r_bot = rng.range(0.26, 0.52);
            let r_mid = rng.range(0.20, 0.55);
            let r_top = rng.range(0.10, 0.50);
            let ellip = rng.range(0.84, 1.16);
            let mut max_r = 0.03f32;
            for k in 0..=40 {
                let t = k as f32 / 40.0;
                let u = 1.0 - t;
                max_r = max_r.max(u * u * r_bot + 2.0 * u * t * r_mid + t * t * r_top);
            }
            let rnd = rng.range(0.75, 0.95);
            (
                Solid::ConeVase {
                    hy,
                    r_bot,
                    r_mid,
                    r_top,
                    ellip,
                },
                [max_r, hy, max_r * ellip],
                ellip,
                rnd,
            )
        }
        6 => {
            // Asymmetric stepped / wedged / tapered mechanical solid (log-uniform 0.16..0.68 depth)
            let hx = 0.5f32;
            let hy = rng.range(0.35, 1.05);
            let hz_bot = rng.log_uniform(0.08, 0.34);
            let hz_top = hz_bot * rng.range(0.28, 0.92);
            let step_mode = rng.f32() < 0.55;
            let step_y = rng.range(-0.25 * hy, 0.35 * hy);
            let taper_x = if rng.f32() < 0.65 {
                rng.range(0.10, 0.48)
            } else {
                0.0
            };
            let max_hz = hz_bot.max(hz_top);
            let rnd = rng.range(0.08, 0.30);
            (
                Solid::AsymWedge {
                    hx,
                    hy,
                    hz_bot,
                    hz_top,
                    step_mode,
                    step_y,
                    taper_x,
                },
                [hx, hy, max_hz],
                (2.0 * max_hz) / (2.0 * hx),
                rnd,
            )
        }
        _ => {
            // Thin flat curved cutout / disc / plate (curved silhouette + FLAT thin depth)
            let hx = 0.5f32;
            let hy = rng.range(0.35, 0.95);
            let hz = rng.range(0.025, 0.095);
            let lobe_k = (2 + rng.usize(4)) as f32;
            let lobe_a = rng.range(0.0, 0.20);
            let phase = rng.range(0.0, 2.0 * PI);
            let mut min_x = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            for k in 0..128 {
                let ang = 2.0 * PI * (k as f32 / 128.0);
                let lim = 1.0 + lobe_a * (lobe_k * ang + phase).cos();
                let x = hx * lim * ang.cos();
                min_x = min_x.min(x);
                max_x = max_x.max(x);
            }
            let obj_w = (max_x - min_x).max(0.2);
            let rnd = rng.range(0.05, 0.20);
            (
                Solid::ThinCutout {
                    hx,
                    hy,
                    hz,
                    lobe_k,
                    lobe_a,
                    phase,
                },
                [hx * (1.0 + lobe_a), hy * (1.0 + lobe_a), hz],
                (2.0 * hz) / obj_w,
                rnd,
            )
        }
    };

    if !(0.04..=2.2).contains(&true_depth_ratio) {
        return None;
    }

    // Viewpoint jitter: 45% near-frontal, 55% moderate 3D yaw/pitch/roll.
    let (yaw, pitch, roll) = if rng.f32() < 0.45 {
        (
            (rng.normal() * 2.2).to_radians().clamp(-0.26, 0.26),
            (rng.normal() * 2.2).to_radians().clamp(-0.22, 0.22),
            (rng.normal() * 1.2).to_radians().clamp(-0.08, 0.08),
        )
    } else {
        (
            rng.range(-14.0, 14.0).to_radians(),
            rng.range(-11.0, 11.0).to_radians(),
            rng.range(-4.0, 4.0).to_radians(),
        )
    };
    let (cy, sy) = (yaw.cos(), yaw.sin());
    let (cp, sp) = (pitch.cos(), pitch.sin());
    let (cr, sr) = (roll.cos(), roll.sin());
    // R = Rz * Rx * Ry (object -> camera), R_inv = R^T
    let r00 = cr * cy - sr * sp * sy;
    let r01 = -sr * cp;
    let r02 = cr * sy + sr * sp * cy;
    let r10 = sr * cy + cr * sp * sy;
    let r11 = cr * cp;
    let r12 = sr * sy - cr * sp * cy;
    let r20 = -cp * sy;
    let r21 = sp;
    let r22 = cp * cy;

    let [bx, by, bz] = bbox;
    let rad_max = (bx * bx + by * by + bz * bz).sqrt();
    let ex = rad_max.min(r00.abs() * bx + r01.abs() * by + r02.abs() * bz) * 1.05;
    let ey = rad_max.min(r10.abs() * bx + r11.abs() * by + r12.abs() * bz) * 1.05;
    let ez = rad_max.min(r20.abs() * bx + r21.abs() * by + r22.abs() * bz) * 1.05;

    // Ray-march front Z and silhouette on 64x64x44 camera grid (fast front-to-back early exit!).
    const NX: usize = 64;
    const NY: usize = 64;
    const NZ: usize = 44;
    let mut sil = [false; NX * NY];
    let mut z_front = [0.0f32; NX * NY];
    let mut x_min = NX;
    let mut x_max = 0usize;
    let mut y_min = NY;
    let mut y_max = 0usize;
    let mut fg_cnt = 0usize;
    let mut z_min_cam = f32::INFINITY;
    let mut z_max_cam = f32::NEG_INFINITY;

    for iy in 0..NY {
        let cy_v = ey - 2.0 * ey * (iy as f32 / (NY - 1) as f32);
        for ix in 0..NX {
            let cx_v = -ex + 2.0 * ex * (ix as f32 / (NX - 1) as f32);
            // Front-to-back scan to find z_front quickly.
            for iz in (0..NZ).rev() {
                let cz_v = -ez + 2.0 * ez * (iz as f32 / (NZ - 1) as f32);
                let ox = r00 * cx_v + r10 * cy_v + r20 * cz_v;
                let oy = r01 * cx_v + r11 * cy_v + r21 * cz_v;
                let oz = r02 * cx_v + r12 * cy_v + r22 * cz_v;
                if solid.contains(ox, oy, oz) {
                    sil[iy * NX + ix] = true;
                    z_front[iy * NX + ix] = cz_v;
                    x_min = x_min.min(ix);
                    x_max = x_max.max(ix);
                    y_min = y_min.min(iy);
                    y_max = y_max.max(iy);
                    z_min_cam = z_min_cam.min(cz_v);
                    z_max_cam = z_max_cam.max(cz_v);
                    fg_cnt += 1;
                    break;
                }
            }
        }
    }
    if fg_cnt < 40 || x_max <= x_min + 2 || y_max <= y_min + 2 {
        return None;
    }

    let step_x = 2.0 * ex / (NX - 1) as f32;
    let step_y = 2.0 * ey / (NY - 1) as f32;
    let w_phys = (x_max - x_min + 1) as f32 * step_x;
    let h_phys = (y_max - y_min + 1) as f32 * step_y;
    let aspect = (h_phys / w_phys).clamp(0.08, 12.0);

    // Resample tight bbox silhouette onto canonical 64x64 grid.
    let mut mask64 = [false; GRID * GRID];
    let mut fg64 = 0usize;
    for gy in 0..GRID {
        let vy = (y_min as f32 + (y_max - y_min) as f32 * (gy as f32 / (GRID - 1) as f32))
            .round() as usize;
        for gx in 0..GRID {
            let ux = (x_min as f32 + (x_max - x_min) as f32 * (gx as f32 / (GRID - 1) as f32))
                .round() as usize;
            if sil[vy * NX + ux] {
                mask64[gy * GRID + gx] = true;
                fg64 += 1;
            }
        }
    }
    if fg64 < 40 {
        return None;
    }

    // Embed into a realistic FULL 96x96 CAMERA FRAME with randomized background + ViT blur.
    const F: usize = 96;
    let occ_frac = rng.range(0.30, 0.78);
    let mut obj_fw = ((F as f32 * occ_frac).round() as usize).clamp(22, 74);
    let mut obj_fh = ((obj_fw as f32 * aspect.clamp(0.55, 1.85)).round() as usize).clamp(22, 74);
    let max_dim = obj_fw.max(obj_fh);
    if max_dim > 76 {
        let sc = 76.0 / max_dim as f32;
        obj_fw = ((obj_fw as f32 * sc).round() as usize).max(20);
        obj_fh = ((obj_fh as f32 * sc).round() as usize).max(20);
    }
    let ox0 = (F - obj_fw) / 2;
    let oy0 = (F - obj_fh) / 2;

    let cam_dist = rng.range(2.6, 8.0) * w_phys;
    let bg_mode = rng.usize(3);
    let mut z_frame = vec![0.0f32; F * F];
    match bg_mode {
        0 => {
            // Clean studio backdrop
            let bg_z = z_min_cam - rng.range(0.6, 4.5) * w_phys;
            let tilt = rng.range(-0.15, 0.15) * w_phys;
            for y in 0..F {
                let yn = y as f32 / (F - 1) as f32 - 0.5;
                let v = bg_z + tilt * yn;
                for x in 0..F {
                    z_frame[y * F + x] = v;
                }
            }
        }
        1 => {
            // Table/floor surface below + distant wall behind
            let wall_z = z_min_cam - rng.range(0.5, 3.2) * w_phys;
            let horizon = oy0 + ((obj_fh as f32 * rng.range(0.55, 0.95)).round() as usize);
            let floor_extra = rng.range(0.0, 0.6) * w_phys;
            for y in 0..F {
                let v = if y < horizon {
                    wall_z
                } else {
                    let t = (y - horizon) as f32 / (F - horizon).max(1) as f32;
                    wall_z + (z_max_cam - wall_z + floor_extra) * t.powf(0.75)
                };
                for x in 0..F {
                    z_frame[y * F + x] = v;
                }
            }
        }
        _ => {
            // Angled background wall / room corner
            let bg_z = z_min_cam - rng.range(0.35, 2.8) * w_phys;
            let tx = rng.range(-0.8, 0.8) * w_phys;
            let ty = rng.range(-0.5, 0.8) * w_phys;
            for y in 0..F {
                let yn = y as f32 / (F - 1) as f32 - 0.5;
                for x in 0..F {
                    let xn = x as f32 / (F - 1) as f32 - 0.5;
                    z_frame[y * F + x] = bg_z + tx * xn + ty * yn;
                }
            }
        }
    }

    // Paste object front Z into full frame.
    let mut frame_mask = vec![false; F * F];
    for fy in 0..obj_fh {
        let vy = (y_min as f32 + (y_max - y_min) as f32 * (fy as f32 / (obj_fh - 1).max(1) as f32))
            .round() as usize;
        for fx in 0..obj_fw {
            let ux = (x_min as f32
                + (x_max - x_min) as f32 * (fx as f32 / (obj_fw - 1).max(1) as f32))
                .round() as usize;
            if sil[vy * NX + ux] {
                let dst = (oy0 + fy) * F + (ox0 + fx);
                frame_mask[dst] = true;
                z_frame[dst] = z_front[vy * NX + ux];
            }
        }
    }

    // Inverse depth + full-frame ViT-like blur + gamma + low-freq drift + noise + affine transform.
    let mut disp_frame = vec![0.0f32; F * F];
    for i in 0..F * F {
        disp_frame[i] = 1.0 / (cam_dist - z_frame[i]).max(0.35 * w_phys);
    }
    let blur_r = [0usize, 1, 1, 2][rng.usize(4)];
    let disp_frame = box_blur_2d(&disp_frame, F, F, blur_r);

    let d_lo = quantile_clone(&disp_frame, 0.02);
    let d_hi = quantile_clone(&disp_frame, 0.98);
    let d_rng = (d_hi - d_lo).max(1e-6);
    let gamma = rng.range(0.75, 1.35);
    let dx_drift = rng.range(-0.045, 0.045);
    let dy_drift = rng.range(-0.06, 0.06);
    let noise_sd = rng.range(0.0015, 0.010);
    let aff_scale = rng.range(1.0, 60.0);
    let aff_shift = rng.range(-30.0, 60.0);

    let mut depth_frame = vec![0.0f32; F * F];
    let mut bg_vals = Vec::with_capacity(F * F);
    for y in 0..F {
        let yn = y as f32 / (F - 1) as f32 - 0.5;
        for x in 0..F {
            let xn = x as f32 / (F - 1) as f32 - 0.5;
            let i = y * F + x;
            let unit = ((disp_frame[i] - d_lo) / d_rng).clamp(0.0, 1.0).powf(gamma);
            let drift = dx_drift * xn + dy_drift * yn;
            let v = (unit + drift + rng.normal() * noise_sd) * aff_scale + aff_shift;
            depth_frame[i] = v;
            if !frame_mask[i] {
                bg_vals.push(v);
            }
        }
    }
    let full_span = (quantile_clone(&depth_frame, 0.95) - quantile_clone(&depth_frame, 0.05)).max(1e-6);
    let bg_med = if !bg_vals.is_empty() {
        quantile_clone(&bg_vals, 0.50)
    } else {
        quantile_clone(&depth_frame, 0.50)
    };

    let mut depth64 = [0.0f32; GRID * GRID];
    for gy in 0..GRID {
        let fy = (oy0 as f32 + (obj_fh - 1) as f32 * (gy as f32 / (GRID - 1) as f32))
            .round() as usize;
        for gx in 0..GRID {
            let fx = (ox0 as f32 + (obj_fw - 1) as f32 * (gx as f32 / (GRID - 1) as f32))
                .round() as usize;
            depth64[gy * GRID + gx] = depth_frame[fy * F + fx];
        }
    }

    // Slight mask boundary jitter on 35% of samples (segmentation noise).
    if rng.f32() < 0.35 {
        let orig = mask64;
        for y in 0..GRID {
            for x in 0..GRID {
                let i = y * GRID + x;
                if !orig[i] {
                    continue;
                }
                let edge = y == 0
                    || y + 1 == GRID
                    || x == 0
                    || x + 1 == GRID
                    || !orig[i - GRID]
                    || !orig[i + GRID]
                    || !orig[i - 1]
                    || !orig[i + 1];
                if edge && rng.f32() < 0.14 {
                    mask64[i] = false;
                }
            }
        }
    }

    let (f_sil, f_dep_opt) = extract_features_grid(&mask64, aspect, Some((&depth64, full_span, bg_med)))?;
    let f_dep_extra = f_dep_opt?;
    let mut f_dep = [0.0f32; D_DIM];
    f_dep[..S_DIM].copy_from_slice(&f_sil);
    f_dep[S_DIM..].copy_from_slice(&f_dep_extra);

    Some((
        Sample {
            family,
            f_sil,
            f_dep,
            log_depth: true_depth_ratio.ln(),
            roundness,
        },
        solid,
        bbox,
    ))
}

#[derive(Clone)]
struct MlpWeights {
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    w3: Vec<f32>,
    b3: Vec<f32>,
}

#[inline]
fn silu_grad(x: f32) -> f32 {
    let xc = x.clamp(-20.0, 20.0);
    let s = 1.0 / (1.0 + (-xc).exp());
    s * (1.0 + xc * (1.0 - s))
}

fn train_mlp(
    x_tr: &[Vec<f32>],
    y_tr: &[[f32; 2]],
    x_va: &[Vec<f32>],
    y_va: &[[f32; 2]],
    d_in: usize,
    h1: usize,
    h2: usize,
    epochs: usize,
    lr: f32,
    wd: f32,
    seed: u64,
) -> MlpWeights {
    let mut rng = Rng::new(seed);
    let mut w1: Vec<f32> = (0..d_in * h1)
        .map(|_| rng.normal() * (2.0 / d_in as f32).sqrt())
        .collect();
    let mut b1 = vec![0.0f32; h1];
    let mut w2: Vec<f32> = (0..h1 * h2)
        .map(|_| rng.normal() * (2.0 / h1 as f32).sqrt())
        .collect();
    let mut b2 = vec![0.0f32; h2];
    let mut w3: Vec<f32> = (0..h2 * 2)
        .map(|_| rng.normal() * (1.0 / h2 as f32).sqrt())
        .collect();
    let mean_y0 = y_tr.iter().map(|y| y[0]).sum::<f32>() / y_tr.len() as f32;
    let mean_y1 = y_tr.iter().map(|y| y[1]).sum::<f32>() / y_tr.len() as f32;
    let mut b3 = vec![mean_y0, mean_y1];

    let mut m_w1 = vec![0.0f32; w1.len()];
    let mut v_w1 = vec![0.0f32; w1.len()];
    let mut m_b1 = vec![0.0f32; b1.len()];
    let mut v_b1 = vec![0.0f32; b1.len()];
    let mut m_w2 = vec![0.0f32; w2.len()];
    let mut v_w2 = vec![0.0f32; w2.len()];
    let mut m_b2 = vec![0.0f32; b2.len()];
    let mut v_b2 = vec![0.0f32; b2.len()];
    let mut m_w3 = vec![0.0f32; w3.len()];
    let mut v_w3 = vec![0.0f32; w3.len()];
    let mut m_b3 = vec![0.0f32; b3.len()];
    let mut v_b3 = vec![0.0f32; b3.len()];

    let mut gw1 = vec![0.0f32; w1.len()];
    let mut gb1 = vec![0.0f32; b1.len()];
    let mut gw2 = vec![0.0f32; w2.len()];
    let mut gb2 = vec![0.0f32; b2.len()];
    let mut gw3 = vec![0.0f32; w3.len()];
    let mut gb3 = vec![0.0f32; b3.len()];

    let mut z1 = vec![0.0f32; h1];
    let mut a1 = vec![0.0f32; h1];
    let mut z2 = vec![0.0f32; h2];
    let mut a2 = vec![0.0f32; h2];
    let mut gz2 = vec![0.0f32; h2];
    let mut gz1 = vec![0.0f32; h1];

    let mut perm: Vec<usize> = (0..x_tr.len()).collect();
    let mut step = 0i32;
    let mut best_val = f32::INFINITY;
    let mut best = MlpWeights {
        w1: w1.clone(),
        b1: b1.clone(),
        w2: w2.clone(),
        b2: b2.clone(),
        w3: w3.clone(),
        b3: b3.clone(),
    };

    let adamw = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], cur_lr: f32, wd_v: f32, bc1: f32, bc2: f32| {
        for i in 0..p.len() {
            let gi = g[i] + wd_v * p[i];
            m[i] = 0.9 * m[i] + 0.1 * gi;
            v[i] = 0.999 * v[i] + 0.001 * gi * gi;
            let mh = m[i] / bc1;
            let vh = v[i] / bc2;
            p[i] -= cur_lr * mh / (vh.sqrt() + 1e-8);
        }
    };

    for ep in 0..epochs {
        let cur_lr = lr * 0.5 * (1.0 + (PI * ep as f32 / epochs as f32).cos());
        rng.shuffle(&mut perm);
        for chunk in perm.chunks(128) {
            gw1.fill(0.0);
            gb1.fill(0.0);
            gw2.fill(0.0);
            gb2.fill(0.0);
            gw3.fill(0.0);
            gb3.fill(0.0);
            let inv_nb = 1.0 / chunk.len() as f32;

            for &idx in chunk {
                let x = &x_tr[idx];
                let y = y_tr[idx];
                for j in 0..h1 {
                    let mut s = b1[j];
                    for i in 0..d_in {
                        s += x[i] * w1[i * h1 + j];
                    }
                    z1[j] = s;
                    a1[j] = silu(s);
                }
                for k in 0..h2 {
                    let mut s = b2[k];
                    for j in 0..h1 {
                        s += a1[j] * w2[j * h2 + k];
                    }
                    z2[k] = s;
                    a2[k] = silu(s);
                }
                let mut out = [b3[0], b3[1]];
                for k in 0..h2 {
                    out[0] += a2[k] * w3[k * 2];
                    out[1] += a2[k] * w3[k * 2 + 1];
                }
                let delta = 0.16f32;
                let loss_w = [2.2f32, 0.7f32];
                let mut g_out = [0.0f32; 2];
                for o in 0..2 {
                    let d = out[o] - y[o];
                    let dl = if d.abs() <= delta { d } else { delta * d.signum() };
                    g_out[o] = dl * loss_w[o] * inv_nb;
                }
                gb3[0] += g_out[0];
                gb3[1] += g_out[1];
                for k in 0..h2 {
                    gw3[k * 2] += a2[k] * g_out[0];
                    gw3[k * 2 + 1] += a2[k] * g_out[1];
                    let ga2 = g_out[0] * w3[k * 2] + g_out[1] * w3[k * 2 + 1];
                    gz2[k] = ga2 * silu_grad(z2[k]);
                    gb2[k] += gz2[k];
                }
                for j in 0..h1 {
                    let mut ga1 = 0.0f32;
                    for k in 0..h2 {
                        gw2[j * h2 + k] += a1[j] * gz2[k];
                        ga1 += gz2[k] * w2[j * h2 + k];
                    }
                    gz1[j] = ga1 * silu_grad(z1[j]);
                    gb1[j] += gz1[j];
                }
                for i in 0..d_in {
                    let xi = x[i];
                    let row = i * h1;
                    for j in 0..h1 {
                        gw1[row + j] += xi * gz1[j];
                    }
                }
            }

            step += 1;
            let bc1 = 1.0 - 0.9f32.powi(step);
            let bc2 = 1.0 - 0.999f32.powi(step);
            adamw(&mut w1, &gw1, &mut m_w1, &mut v_w1, cur_lr, wd, bc1, bc2);
            adamw(&mut b1, &gb1, &mut m_b1, &mut v_b1, cur_lr, 0.0, bc1, bc2);
            adamw(&mut w2, &gw2, &mut m_w2, &mut v_w2, cur_lr, wd, bc1, bc2);
            adamw(&mut b2, &gb2, &mut m_b2, &mut v_b2, cur_lr, 0.0, bc1, bc2);
            adamw(&mut w3, &gw3, &mut m_w3, &mut v_w3, cur_lr, wd, bc1, bc2);
            adamw(&mut b3, &gb3, &mut m_b3, &mut v_b3, cur_lr, 0.0, bc1, bc2);
        }

        if (ep + 1) % 10 == 0 || ep + 1 == epochs {
            let mut rels = Vec::with_capacity(x_va.len());
            for (x, y) in x_va.iter().zip(y_va.iter()) {
                let p = eval_mlp_vec(x, &w1, &b1, &w2, &b2, &w3, &b3, d_in, h1, h2);
                let td = y[0].exp();
                let pd = p[0].exp();
                rels.push((pd - td).abs() / td);
            }
            let med = quantile_clone(&rels, 0.50);
            let mean = rels.iter().sum::<f32>() / rels.len() as f32;
            let sc = med + 0.35 * mean;
            if sc < best_val {
                best_val = sc;
                best = MlpWeights {
                    w1: w1.clone(),
                    b1: b1.clone(),
                    w2: w2.clone(),
                    b2: b2.clone(),
                    w3: w3.clone(),
                    b3: b3.clone(),
                };
            }
        }
    }
    best
}

fn eval_mlp_vec(
    x: &[f32],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    w3: &[f32],
    b3: &[f32],
    d_in: usize,
    h1: usize,
    h2: usize,
) -> [f32; 2] {
    let mut a1 = vec![0.0f32; h1];
    for j in 0..h1 {
        let mut s = b1[j];
        for i in 0..d_in {
            s += x[i] * w1[i * h1 + j];
        }
        a1[j] = silu(s);
    }
    let mut a2 = vec![0.0f32; h2];
    for k in 0..h2 {
        let mut s = b2[k];
        for j in 0..h1 {
            s += a1[j] * w2[j * h2 + k];
        }
        a2[k] = silu(s);
    }
    let mut out = [b3[0], b3[1]];
    for k in 0..h2 {
        out[0] += a2[k] * w3[k * 2];
        out[1] += a2[k] * w3[k * 2 + 1];
    }
    out
}

fn fmt_const(out: &mut String, name: &str, ty_len: &str, vals: &[f32]) {
    let _ = writeln!(out, "pub(super) const {name}: [f32; {ty_len}] = [");
    for chunk in vals.chunks(10) {
        out.push_str("    ");
        for (i, v) in chunk.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{v:.6}");
        }
        out.push_str(",\n");
    }
    out.push_str("];\n\n");
}

#[test]
#[ignore = "offline weight trainer; run with --release -- --ignored --nocapture"]
fn reproduce_prior_training() {
    let t0 = Instant::now();
    // Generate 8,000 generic synthetic 3D shapes across 8 families in parallel.
    let per_fam_samples: Vec<Vec<Sample>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..FAMILIES)
            .map(|fam| {
                s.spawn(move || {
                    let mut rng = Rng::new(2026_1214_000 + fam as u64 * 997);
                    let mut out = Vec::with_capacity(SAMPLES_PER_FAMILY);
                    while out.len() < SAMPLES_PER_FAMILY {
                        if let Some(smp) = sample_family(&mut rng, fam) {
                            out.push(smp);
                        }
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let samples: Vec<Sample> = per_fam_samples.into_iter().flatten().collect();
    let dt_gen = t0.elapsed().as_secs_f32();
    println!(
        "Generated {} generic 3D shapes across {FAMILIES} families in {dt_gen:.2}s",
        samples.len()
    );

    // Stratified 75% train / 10% early-stop val / 15% untouched held-out test.
    let mut split_rng = Rng::new(2026_1214);
    let (mut tr_idx, mut va_idx, mut te_idx) = (Vec::new(), Vec::new(), Vec::new());
    for fam in 0..FAMILIES {
        let mut idxs: Vec<usize> = samples
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (s.family == fam).then_some(i))
            .collect();
        split_rng.shuffle(&mut idxs);
        let c1 = (idxs.len() * 75) / 100;
        let c2 = (idxs.len() * 85) / 100;
        tr_idx.extend_from_slice(&idxs[..c1]);
        va_idx.extend_from_slice(&idxs[c1..c2]);
        te_idx.extend_from_slice(&idxs[c2..]);
    }

    // Only the opt-in laboratory run reweights the training population.
    // The fixed validation and test sets can never enter this pool.
    let experiment = review::resample(&mut tr_idx, &samples);
    // Compute normalization stats strictly on train split.
    let compute_norm = |dim: usize, get: &dyn Fn(&Sample) -> &[f32]| -> (Vec<f32>, Vec<f32>) {
        let n = tr_idx.len() as f64;
        let mut mean = vec![0.0f64; dim];
        for &i in &tr_idx {
            let v = get(&samples[i]);
            for d in 0..dim {
                mean[d] += v[d] as f64;
            }
        }
        for d in 0..dim {
            mean[d] /= n;
        }
        let mut var = vec![0.0f64; dim];
        for &i in &tr_idx {
            let v = get(&samples[i]);
            for d in 0..dim {
                let diff = v[d] as f64 - mean[d];
                var[d] += diff * diff;
            }
        }
        let m32: Vec<f32> = mean.into_iter().map(|v| v as f32).collect();
        let s32: Vec<f32> = var
            .into_iter()
            .map(|v| ((v / n).sqrt() as f32).max(1e-4))
            .collect();
        (m32, s32)
    };
    let (s_mean, s_std) = compute_norm(S_DIM, &|s| &s.f_sil);
    let (d_mean, d_std) = compute_norm(D_DIM, &|s| &s.f_dep);

    let norm_rows = |idxs: &[usize], mean: &[f32], std: &[f32], get: &dyn Fn(&Sample) -> &[f32]| -> (Vec<Vec<f32>>, Vec<[f32; 2]>) {
        let mut xs = Vec::with_capacity(idxs.len());
        let mut ys = Vec::with_capacity(idxs.len());
        for &i in idxs {
            let raw = get(&samples[i]);
            let xn: Vec<f32> = (0..mean.len())
                .map(|d| ((raw[d] - mean[d]) / std[d]).clamp(-6.0, 6.0))
                .collect();
            xs.push(xn);
            ys.push([samples[i].log_depth, samples[i].roundness]);
        }
        (xs, ys)
    };
    let (xs_tr, y_tr) = norm_rows(&tr_idx, &s_mean, &s_std, &|s| &s.f_sil);
    let (xs_va, y_va) = norm_rows(&va_idx, &s_mean, &s_std, &|s| &s.f_sil);
    let (xs_te, y_te) = norm_rows(&te_idx, &s_mean, &s_std, &|s| &s.f_sil);
    let (xd_tr, _) = norm_rows(&tr_idx, &d_mean, &d_std, &|s| &s.f_dep);
    let (xd_va, _) = norm_rows(&va_idx, &d_mean, &d_std, &|s| &s.f_dep);
    let (xd_te, _) = norm_rows(&te_idx, &d_mean, &d_std, &|s| &s.f_dep);

    // Train 3x Model S and 3x Model D ensemble members in parallel.
    let t1 = Instant::now();
    let seeds = [101u64, 202, 303];
    let (s_models, d_models): (Vec<MlpWeights>, Vec<MlpWeights>) = std::thread::scope(|sc| {
        let sh: Vec<_> = seeds
            .iter()
            .map(|&seed| {
                let xs_tr = &xs_tr;
                let y_tr = &y_tr;
                let xs_va = &xs_va;
                let y_va = &y_va;
                sc.spawn(move || {
                    let mut br = Rng::new(seed);
                    let mut bx = Vec::with_capacity(xs_tr.len());
                    let mut by = Vec::with_capacity(y_tr.len());
                    for _ in 0..xs_tr.len() {
                        let k = br.usize(xs_tr.len());
                        bx.push(xs_tr[k].clone());
                        by.push(y_tr[k]);
                    }
                    train_mlp(&bx, &by, xs_va, y_va, S_DIM, S_H1, S_H2, 260, 3.4e-3, 1.8e-3, seed)
                })
            })
            .collect();
        let dh: Vec<_> = seeds
            .iter()
            .map(|&seed| {
                let xd_tr = &xd_tr;
                let y_tr = &y_tr;
                let xd_va = &xd_va;
                let y_va = &y_va;
                sc.spawn(move || {
                    let mut br = Rng::new(seed + 17);
                    let mut bx = Vec::with_capacity(xd_tr.len());
                    let mut by = Vec::with_capacity(y_tr.len());
                    for _ in 0..xd_tr.len() {
                        let k = br.usize(xd_tr.len());
                        bx.push(xd_tr[k].clone());
                        by.push(y_tr[k]);
                    }
                    train_mlp(&bx, &by, xd_va, y_va, D_DIM, D_H1, D_H2, 280, 3.2e-3, 1.8e-3, seed + 17)
                })
            })
            .collect();
        (
            sh.into_iter().map(|h| h.join().unwrap()).collect(),
            dh.into_iter().map(|h| h.join().unwrap()).collect(),
        )
    });
    let dt_train = t1.elapsed().as_secs_f32();
    println!("Trained {ENSEMBLE_K}x Model S + {ENSEMBLE_K}x Model D in {dt_train:.2}s");

    // Evaluate on untouched held-out test split (n = 1,200).
    let eval_suite = |label: &str, xs: &[Vec<f32>], models: &[MlpWeights], d_in: usize, h1: usize, h2: usize| -> (f32, f32, f32, f32) {
        let mut rels = Vec::with_capacity(xs.len());
        let mut rnd_errs = Vec::with_capacity(xs.len());
        let mut fam_rels: Vec<Vec<f32>> = vec![Vec::new(); FAMILIES];
        for (idx_pos, (x, y)) in xs.iter().zip(y_te.iter()).enumerate() {
            let mut p0 = 0.0f32;
            let mut p1 = 0.0f32;
            for m in models {
                let p = eval_mlp_vec(x, &m.w1, &m.b1, &m.w2, &m.b2, &m.w3, &m.b3, d_in, h1, h2);
                p0 += p[0];
                p1 += p[1].clamp(0.0, 1.0);
            }
            p0 /= models.len() as f32;
            p1 /= models.len() as f32;
            let td = y[0].exp();
            let pd = p0.exp();
            let rel = (pd - td).abs() / td;
            rels.push(rel);
            rnd_errs.push((p1 - y[1]).abs());
            fam_rels[samples[te_idx[idx_pos]].family].push(rel);
        }
        let med = quantile_clone(&rels, 0.50) * 100.0;
        let mean = (rels.iter().sum::<f32>() / rels.len() as f32) * 100.0;
        let p90 = quantile_clone(&rels, 0.90) * 100.0;
        let le20 = (rels.iter().filter(|&&r| r <= 0.20).count() as f32 / rels.len() as f32) * 100.0;
        let r_mae = rnd_errs.iter().sum::<f32>() / rnd_errs.len() as f32;
        println!(
            "\n[{label}] Untouched held-out (n={}): median={med:.2}% mean={mean:.2}% p90={p90:.2}% <=20%: {le20:.1}% roundness_mae={r_mae:.3}",
            xs.len()
        );
        for fam in 0..FAMILIES {
            let fmed = quantile_clone(&fam_rels[fam], 0.50) * 100.0;
            let fmean = (fam_rels[fam].iter().sum::<f32>() / fam_rels[fam].len() as f32) * 100.0;
            let fp90 = quantile_clone(&fam_rels[fam], 0.90) * 100.0;
            println!(
                "  {:20}: med={fmed:5.1}%  mean={fmean:5.1}%  p90={fp90:5.1}%",
                FAMILY_NAMES[fam]
            );
        }
        (med, mean, p90, le20)
    };

    let (s_med, s_mean_e, _, _) = eval_suite("silhouette_only", &xs_te, &s_models, S_DIM, S_H1, S_H2);
    let (d_med, d_mean_e, d_p90, d_le20) = eval_suite("silhouette_plus_depth", &xd_te, &d_models, D_DIM, D_H1, D_H2);

    assert!(
        d_med < 20.0,
        "held-out sil+depth median error {d_med:.2}% exceeded 20% target"
    );

    // Emit pure-Rust weights file.
    let mut code = String::with_capacity(140_000);
    let _ = writeln!(
        code,
        "// Trained 3-member SiLU MLP ensemble weights for `photo::prior`.\n\
         // Generated deterministically by `photo::prior::train::reproduce_prior_training`\n\
         // on {} synthetic 3D solids across {FAMILIES} generic geometric families\n\
         // (0 external data, 0 subject-specific rules).\n\
         // Untouched held-out (n={}): sil+depth median={d_med:.2}% mean={d_mean_e:.2}% p90={d_p90:.2}% (<=20%: {d_le20:.1}%);\n\
         // sil-only median={s_med:.2}% mean={s_mean_e:.2}%.\n\n\
         use super::{{D_DIM, D_H1, D_H2, S_DIM, S_H1, S_H2}};\n",
        samples.len(),
        te_idx.len()
    );
    fmt_const(&mut code, "MS_MEAN", "S_DIM", &s_mean);
    fmt_const(&mut code, "MS_STD", "S_DIM", &s_std);
    for (k, m) in s_models.iter().enumerate() {
        fmt_const(&mut code, &format!("MS{k}_W1"), "S_DIM * S_H1", &m.w1);
        fmt_const(&mut code, &format!("MS{k}_B1"), "S_H1", &m.b1);
        fmt_const(&mut code, &format!("MS{k}_W2"), "S_H1 * S_H2", &m.w2);
        fmt_const(&mut code, &format!("MS{k}_B2"), "S_H2", &m.b2);
        fmt_const(&mut code, &format!("MS{k}_W3"), "S_H2 * 2", &m.w3);
        fmt_const(&mut code, &format!("MS{k}_B3"), "2", &m.b3);
    }
    fmt_const(&mut code, "MD_MEAN", "D_DIM", &d_mean);
    fmt_const(&mut code, "MD_STD", "D_DIM", &d_std);
    for (k, m) in d_models.iter().enumerate() {
        fmt_const(&mut code, &format!("MD{k}_W1"), "D_DIM * D_H1", &m.w1);
        fmt_const(&mut code, &format!("MD{k}_B1"), "D_H1", &m.b1);
        fmt_const(&mut code, &format!("MD{k}_W2"), "D_H1 * D_H2", &m.w2);
        fmt_const(&mut code, &format!("MD{k}_B2"), "D_H2", &m.b2);
        fmt_const(&mut code, &format!("MD{k}_W3"), "D_H2 * 2", &m.w3);
        fmt_const(&mut code, &format!("MD{k}_B3"), "2", &m.b3);
    }

    if experiment {
        println!("Review experiment only. Production weights untouched.");
        return;
    }
    if let Ok(out_path) = std::env::var("BLUEDRAFT_WRITE_PRIOR_WEIGHTS") {
        std::fs::write(&out_path, &code).expect("write weights.rs");
        println!("\nWrote trained Rust weights ({} bytes) to {out_path}", code.len());
    } else {
        println!(
            "\nTrained weights ready ({} bytes). Set BLUEDRAFT_WRITE_PRIOR_WEIGHTS=<path> to emit weights.rs.",
            code.len()
        );
    }
}
