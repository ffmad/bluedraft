//! Align a relative inverse-depth field to the video reconstruction's camera Z.
//! video/mod.rs applies the same scene scale to Z and the camera trajectory.
//! video/dense.rs stores floor(1000 * Z) in Luma16, with zero for missing
//! samples and 65535 for saturation. These are relative scene units.

use super::Field;
use anyhow::{ensure, Result};
use image::{codecs::png::PngDecoder, ColorType, DynamicImage, ImageDecoder};
use std::{fs::File, io::BufReader, path::Path};

#[derive(Clone, Copy, Debug)]
pub(super) struct Fit {
    pub(super) slope: f32,
    pub(super) intercept: f32,
    /// Number of valid PNG samples within 20% of their measured camera Z.
    pub(super) support: usize,
    /// Median absolute relative Z error over all valid samples, including outliers.
    pub(super) median_error: f32,
}

const INLIER: f64 = 0.20;
type Sample = (f64, f64); // (field value, measured inverse Z)

#[derive(Clone, Copy)]
struct Line {
    slope: f64,
    intercept: f64,
}

impl Line {
    fn error(self, (x, y): Sample) -> f64 {
        let inv_z = self.slope * x + self.intercept;
        if inv_z > 0. {
            (y / inv_z - 1.).abs()
        } else {
            f64::INFINITY
        }
    }

    fn loss(self, samples: &[Sample]) -> f64 {
        samples
            .iter()
            .map(|&p| self.error(p).min(INLIER).powi(2))
            .sum()
    }

    // Tukey weights discard gross triangulation errors. Centering x prevents
    // cancellation for disparity fields with a large arbitrary offset.
    fn refine(self, samples: &[Sample], center: f64) -> Option<Self> {
        let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0., 0., 0., 0., 0.);
        for &(x, y) in samples {
            let w = (1. - (self.error((x, y)) / 0.25).powi(2)).max(0.).powi(2);
            let dx = x - center;
            sw += w;
            sx += w * dx;
            sy += w * y;
            sxx += w * dx * dx;
            sxy += w * dx * y;
        }
        let denom = sw * sxx - sx * sx;
        if sw < 4. || denom <= 0. {
            return None;
        }
        let slope = (sw * sxy - sx * sy) / denom;
        let intercept = (sy - slope * sx) / sw - slope * center;
        Some(Self { slope, intercept })
    }
}

fn median_inverse(samples: &mut [Sample]) -> f64 {
    let (_, point, _) =
        samples.select_nth_unstable_by(samples.len() / 2, |a, b| a.1.total_cmp(&b.1));
    point.1
}

fn estimate(samples: &mut [Sample], low: f64, high: f64) -> Option<Line> {
    let n = samples.len();
    if n < 24 || high <= low {
        return None;
    }
    samples.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let span = samples[n * 9 / 10].0 - samples[n / 10].0;
    if span < 0.05 * (high - low) {
        return None;
    }

    // Use deterministic hypotheses across the observed disparity range. A
    // clipped loss prevents a few near-camera mismatches dominating the fit.
    let center = samples[n / 2].0;
    // Median anchors within quantile bins avoid selecting a periodic outlier
    // at every fixed stride through the disparity-sorted samples.
    let count = n.min(32);
    let anchors: Vec<_> = (0..count)
        .map(|i| {
            let bin = &mut samples[i * n / count..(i + 1) * n / count];
            (bin[bin.len() / 2].0, median_inverse(bin))
        })
        .collect();
    let mut best = None;
    let mut cost = f64::INFINITY;
    for (i, &(x0, y0)) in anchors.iter().enumerate() {
        for &(x1, y1) in &anchors[i + 1..] {
            if x1 - x0 < 0.12 * span {
                continue;
            }
            let slope = (y1 - y0) / (x1 - x0);
            let intercept = y0 - slope * x0;
            if slope <= 0. || slope * low + intercept <= 0. {
                continue;
            }
            let line = Line { slope, intercept };
            let loss = line.loss(samples);
            if loss < cost {
                cost = loss;
                best = Some(line);
            }
        }
    }
    let mut line = best?;
    for _ in 0..5 {
        line = line.refine(samples, center)?;
    }
    // Check the coefficients at the precision actually used for projection.
    line.slope = line.slope as f32 as f64;
    line.intercept = line.intercept as f32 as f64;
    let median = median_inverse(samples);
    let flat = Line {
        slope: 0.,
        intercept: median,
    };
    // A mostly planar or mismatched view can have small absolute residuals.
    // Require visible variation and a meaningful improvement over a flat plane.
    (line.slope > 0.
        && line.intercept.is_finite()
        && line.slope.is_finite()
        && line.slope * low + line.intercept > 0.
        && line.slope * span > 0.10 * median
        && line.loss(samples) < 0.85 * flat.loss(samples))
    .then_some(line)
}

pub(super) fn fit(field: &Field, png: &Path) -> Result<Option<Fit>> {
    let decoder = PngDecoder::new(BufReader::new(File::open(png)?))?;
    let (w, h) = decoder.dimensions();
    ensure!(
        decoder.color_type() == ColorType::L16,
        "Camera depth requires a 16-bit grayscale PNG"
    );
    ensure!(
        w.min(h) >= 2 && w.max(h) <= 8192 && u64::from(w) * u64::from(h) <= 8_000_000,
        "Invalid camera depth dimensions"
    );
    let aspect = (w as f64 * field.h as f64) / (h as f64 * field.w as f64);
    ensure!(
        (0.95..=1.05).contains(&aspect),
        "Camera depth aspect disagrees with the field"
    );
    let depth = DynamicImage::from_decoder(decoder)?.into_luma16();
    let valid = || {
        depth
            .enumerate_pixels()
            .filter(|(_, _, p)| p[0] != 0 && p[0] != u16::MAX)
    };
    let sample = |(x, y, p): (u32, u32, &image::Luma<u16>)| {
        let u = x as f32 / (w - 1) as f32;
        let v = y as f32 / (h - 1) as f32;
        (field.at(u, v) as f64, 1000. / f64::from(p[0]))
    };
    // Bound hypothesis scoring while reporting support and residuals against
    // every observation, even for unusually dense inputs.
    let count = valid().count();
    let mut points: Vec<_> = valid()
        .step_by(count.div_ceil(8192).max(1))
        .map(sample)
        .collect();
    let Some(line) = estimate(&mut points, field.low.into(), field.high.into()) else {
        return Ok(None);
    };
    let mut errors: Vec<_> = valid().map(sample).map(|p| line.error(p) as f32).collect();
    let support = errors.iter().filter(|&&e| e <= INLIER as f32).count();
    let median_error = *errors.select_nth_unstable_by(count / 2, f32::total_cmp).1;
    if support * 5 < count * 3 || median_error > 0.15 {
        return Ok(None);
    }
    Ok(Some(Fit {
        slope: line.slope as f32,
        intercept: line.intercept as f32,
        support,
        median_error,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Luma};

    fn field(w: usize, h: usize) -> Field {
        let data = (0..w * h)
            .map(|i| 1. + (i % w) as f32 / (w - 1) as f32)
            .collect();
        Field {
            w,
            h,
            data,
            low: 1.,
            high: 2.,
        }
    }

    #[test]
    fn sparse_png_recovers_relative_scale_despite_outliers() -> Result<()> {
        let path = std::env::temp_dir().join(format!("bd-calibration-{}.png", std::process::id()));
        let depth = ImageBuffer::from_fn(60, 45, |x, y| {
            let d = 1. + x as f32 / 59.;
            let raw = match y % 5 {
                0 => 0,
                1 => u16::MAX,
                2 => 450,
                _ => (1000. / (0.30 * d + 0.2)) as u16,
            };
            Luma([raw])
        });
        depth.save(&path)?;
        let result = fit(&field(120, 90), &path);
        let aspect = fit(&field(90, 120), &path);
        std::fs::remove_file(&path)?;
        let fit = result?.unwrap();
        assert!(
            (fit.slope - 0.30).abs() < 0.002 && (fit.intercept - 0.2).abs() < 0.002,
            "{fit:?}"
        );
        assert_eq!(fit.support, 1080);
        assert!(fit.median_error < 0.001);
        assert!(aspect.is_err());
        Ok(())
    }

    #[test]
    fn survives_regular_outliers_in_depth_order() {
        let mut samples: Vec<_> = (0..128)
            .map(|i| {
                let x = i as f64;
                (x, if i % 4 == 0 { 9. } else { 0.2 + 0.01 * x })
            })
            .collect();
        let line = estimate(&mut samples, 0., 127.).unwrap();
        assert!((line.slope - 0.01).abs() < 1e-6 && (line.intercept - 0.2).abs() < 1e-6);
    }

    #[test]
    fn rejects_flat_reversed_or_unrelated_depth() {
        let rejected = |f: fn(f64) -> f64| {
            let mut samples: Vec<_> = (0..128).map(|i| (i as f64, f(i as f64))).collect();
            estimate(&mut samples, 0., 127.).is_none()
        };
        assert!(rejected(|_| 1.));
        assert!(rejected(|x| 2. - 0.005 * x));
        assert!(rejected(|x| 0.2 + (x * 73. % 127.) / 127.));
        assert!(estimate(&mut [(1., 0.5); 64], 0., 2.).is_none());
        assert!(estimate(&mut [(1., 0.5); 12], 0., 2.).is_none());
    }
}
