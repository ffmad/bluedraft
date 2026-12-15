//! Compare native-resolution foreground samples. Background is never a free
//! contribution to similarity. Tile weights sum to the foreground union.
//! Supports both alpha-cutout fast renders and matched subject-mask path-traced studio renders,
//! plus a supplemental CIELAB perceptual diagnostic alongside the primary pixel/SSIM/IoU gates.
use anyhow::{ensure, Result};
use serde::Serialize;
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub(super) struct Score {
    pub iou: f64,
    pub ssim: f64,
    pub over10_pct: f64,
    pub mae: f64,
    pub peak: u8,
    /// Supplemental perceptual diagnostic (CIE76 Delta-E over foreground union; never replaces primary gates).
    pub delta_e_mean: f64,
    pub delta_e_p95: f64,
    pub delta_e_over3_pct: f64,
    /// Fraction of total image pixels belonging to the evaluated foreground union.
    pub fg_pct: f64,
}

impl Score {
    pub(super) fn failure_cause(&self, min_iou: f64, min_ssim: f64, max_over10_pct: f64) -> &'static str {
        let sil_fail = self.iou < min_iou;
        let shade_fail = self.ssim < min_ssim || self.over10_pct > max_over10_pct;
        match (sil_fail, shade_fail) {
            (false, false) => "pass",
            (true, false) => "silhouette",
            (false, true) => "shading",
            (true, true) => "silhouette+shading",
        }
    }
}

pub(super) fn compare_masked(
    a: &Path,
    b: &Path,
    mask_a: Option<&Path>,
    mask_b: Option<&Path>,
) -> Result<Score> {
    let img_a = image::open(a)?.into_rgba8();
    let img_b = image::open(b)?.into_rgba8();
    let ma = match mask_a {
        Some(p) => Some(image::open(p)?.into_luma8()),
        None => None,
    };
    let mb = match mask_b {
        Some(p) => Some(image::open(p)?.into_luma8()),
        None => None,
    };
    pixels_masked(&img_a, &img_b, ma.as_ref(), mb.as_ref())
}

fn srgb_to_linear_lut() -> [f64; 256] {
    let mut lut = [0.0f64; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let c = i as f64 / 255.0;
        *slot = if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        };
    }
    lut
}

#[inline]
fn lab_f(t: f64) -> f64 {
    const DELTA3: f64 = 6.0 / 29.0 * 6.0 / 29.0 * 6.0 / 29.0;
    if t > DELTA3 {
        t.cbrt()
    } else {
        t / (3.0 * (6.0 / 29.0) * (6.0 / 29.0)) + 4.0 / 29.0
    }
}

#[inline]
fn rgb_to_lab(rgb: [u8; 3], lut: &[f64; 256]) -> [f64; 3] {
    let r = lut[rgb[0] as usize];
    let g = lut[rgb[1] as usize];
    let b = lut[rgb[2] as usize];
    // D65 sRGB -> XYZ normalized by reference white (0.95047, 1.0, 1.08883)
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

fn pixels_masked(
    a: &image::RgbaImage,
    b: &image::RgbaImage,
    mask_a: Option<&image::GrayImage>,
    mask_b: Option<&image::GrayImage>,
) -> Result<Score> {
    let (w, h) = a.dimensions();
    ensure!(a.dimensions() == b.dimensions(), "resolution mismatch");
    if let Some(m) = mask_a {
        ensure!(m.dimensions() == (w, h), "reference mask resolution mismatch");
    }
    if let Some(m) = mask_b {
        ensure!(m.dimensions() == (w, h), "candidate mask resolution mismatch");
    }

    let lut = srgb_to_linear_lut();
    let (mut union, mut both, mut out, mut total, mut peak) = (0u64, 0u64, 0u64, 0u64, 0u8);
    let mut score = 0.0f64;
    let mut de_sum = 0.0f64;
    let mut de_over3 = 0u64;
    // Histogram for O(1) memory exact-percentile Delta-E (0.0..=100.0 in 0.25-unit bins).
    let mut de_hist = [0u64; 401];

    for y in (0..h).step_by(8) {
        for x in (0..w).step_by(8) {
            let (mut sum, mut sq, mut xy, mut n) = ([0.; 2], [0.; 2], 0., 0.);
            for j in y..h.min(y + 8) {
                for i in x..w.min(x + 8) {
                    let mut p = a[(i, j)].0;
                    let mut q = b[(i, j)].0;
                    let fg_a = mask_a.map_or(p[3] >= 128, |m| m[(i, j)].0[0] >= 128);
                    let fg_b = mask_b.map_or(q[3] >= 128, |m| m[(i, j)].0[0] >= 128);
                    if !fg_a && !fg_b {
                        continue;
                    }
                    union += 1;
                    if !fg_a {
                        p = [0; 4];
                    } else if !fg_b {
                        q = [0; 4];
                    } else {
                        both += 1;
                    }
                    let mut d = 0u8;
                    for k in 0..3 {
                        let z = p[k].abs_diff(q[k]);
                        total += z as u64;
                        d = d.max(z);
                    }
                    peak = peak.max(d);
                    out += (d > 10) as u64;

                    let de = if p[0] == q[0] && p[1] == q[1] && p[2] == q[2] {
                        0.0
                    } else {
                        let la = rgb_to_lab([p[0], p[1], p[2]], &lut);
                        let lb = rgb_to_lab([q[0], q[1], q[2]], &lut);
                        ((la[0] - lb[0]).powi(2)
                            + (la[1] - lb[1]).powi(2)
                            + (la[2] - lb[2]).powi(2))
                        .sqrt()
                    };
                    de_sum += de;
                    if de > 3.0 {
                        de_over3 += 1;
                    }
                    let bin = ((de * 4.0).round() as usize).min(400);
                    de_hist[bin] += 1;

                    let l = [p, q].map(|v| {
                        0.2126 * v[0] as f64 + 0.7152 * v[1] as f64 + 0.0722 * v[2] as f64
                    });
                    for k in 0..2 {
                        sum[k] += l[k];
                        sq[k] += l[k] * l[k];
                    }
                    xy += l[0] * l[1];
                    n += 1.0;
                }
            }
            if n > 0.0 {
                let [u, v] = sum.map(|s| s / n);
                let var = sq[0] / n - u * u + sq[1] / n - v * v;
                let cov = xy / n - u * v;
                score += n * (2.0 * u * v + 6.5025) * (2.0 * cov + 58.5225)
                    / ((u * u + v * v + 6.5025) * (var + 58.5225));
            }
        }
    }
    ensure!(union > 0 && both > 0, "empty or disjoint foreground");
    let n = union as f64;
    let total_px = (w as u64 * h as u64).max(1) as f64;
    let target95 = ((n * 0.95).ceil() as u64).max(1);
    let mut acc = 0u64;
    let mut de_p95 = 0.0f64;
    for (bin, &cnt) in de_hist.iter().enumerate() {
        acc += cnt;
        if acc >= target95 {
            de_p95 = bin as f64 * 0.25;
            break;
        }
    }
    Ok(Score {
        iou: both as f64 / n,
        ssim: score / n,
        over10_pct: 100.0 * out as f64 / n,
        mae: total as f64 / (3.0 * n),
        peak,
        delta_e_mean: de_sum / n,
        delta_e_p95: de_p95,
        delta_e_over3_pct: 100.0 * de_over3 as f64 / n,
        fg_pct: 100.0 * n / total_px,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_silhouette_and_ignores_background() {
        let mut a = image::RgbaImage::new(9, 9);
        a[(8, 8)] = image::Rgba([110, 88, 100, 255]);
        let mut b = a.clone();
        b[(0, 0)] = image::Rgba([255, 99, 1, 0]);
        let s = pixels_masked(&a, &b, None, None).unwrap();
        assert_eq!(s.iou, 1.);
        assert_eq!(s.over10_pct, 0.);
        assert_eq!(s.delta_e_mean, 0.);
        b[(0, 0)][3] = 255;
        let s = pixels_masked(&a, &b, None, None).unwrap();
        assert_eq!(s.iou, 0.5);
        assert_eq!(s.over10_pct, 50.);
        assert!(s.ssim < 0.6);
        assert_eq!(s.failure_cause(0.9999, 0.999, 0.05), "silhouette+shading");
    }

    #[test]
    fn matched_subject_masks_exclude_opaque_studio_background() {
        // Both renders are opaque (alpha=255 everywhere like PT studio cyclorama),
        // with differing background colors outside the subject mask and 1 mismatched fg pixel.
        let mut a = image::RgbaImage::from_pixel(10, 10, image::Rgba([20, 25, 30, 255]));
        let mut b = image::RgbaImage::from_pixel(10, 10, image::Rgba([180, 180, 180, 255]));
        let mut ma = image::GrayImage::from_pixel(10, 10, image::Luma([0]));
        let mut mb = image::GrayImage::from_pixel(10, 10, image::Luma([0]));
        for y in 2..6 {
            for x in 2..6 {
                a[(x, y)] = image::Rgba([120, 120, 120, 255]);
                b[(x, y)] = image::Rgba([120, 120, 120, 255]);
                ma[(x, y)] = image::Luma([255]);
                mb[(x, y)] = image::Luma([255]);
            }
        }
        // Background differences outside mask must be completely ignored.
        let exact = pixels_masked(&a, &b, Some(&ma), Some(&mb)).unwrap();
        assert_eq!(exact.iou, 1.0);
        assert_eq!(exact.over10_pct, 0.0);
        assert!((exact.fg_pct - 16.0).abs() < 1e-6);

        // One silhouette pixel lost on candidate must drop IoU strictly below 1.0.
        mb[(2, 2)] = image::Luma([0]);
        let sil = pixels_masked(&a, &b, Some(&ma), Some(&mb)).unwrap();
        assert!((sil.iou - 15.0 / 16.0).abs() < 1e-6);
        assert_eq!(sil.failure_cause(0.9999, 0.999, 0.05), "silhouette+shading");
    }
}
