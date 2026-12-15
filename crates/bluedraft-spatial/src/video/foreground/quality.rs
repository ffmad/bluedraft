//! Local diagnostics for a foreground on a smooth support surface. They have
//! no access to object identity, how a mask was made, or the reference matte.
use super::border;
use image::{GrayImage, RgbImage};

#[derive(Debug, Copy, Clone, Default, serde::Serialize)]
pub(crate) struct MaskQuality {
    pub stable_fraction: f32,
    pub flat_cut: f32,
    pub grouped_cut: f32,
    pub internal_backdrop: f32,
    pub darkened_backdrop: f32,
}
impl MaskQuality {
    // Expose as a prioritization score. Not an object probability.
    pub fn risk(&self) -> f32 {
        let contour = (self.flat_cut / 0.05).max(self.grouped_cut / 0.20);
        if self.stable_fraction < 0.7 {
            return contour;
        }
        contour.max((self.internal_backdrop + self.darkened_backdrop) / 0.035)
    }
}

pub(crate) fn measure(rgb: &RgbImage, mask: &GrayImage) -> MaskQuality {
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    if mask.dimensions() != rgb.dimensions() || w.min(h) < 16 {
        return MaskQuality::default();
    }
    let pixels = rgb.as_raw().as_chunks::<3>().0;
    let mask = mask.as_raw();
    let margin = (w / 14).max(4);
    let mut interior = 0usize;
    let mut contact = 0usize;
    let mut foreground = 0usize;
    let mut valid = 0usize;
    let mut contour = 0usize;
    let mut flat = 0usize;
    // Preserve short but coherent contour breaks. A small missing support
    // would have little weight in a global perimeter average.
    let mut cuts = [[0u16; 16]; 16];
    let mean = |[a, b, c]: [f32; 3]| (a + b + c) / 3.;
    for y in 2..h - 2 {
        let row = &rgb.as_raw()[3 * w * y..3 * w * (y + 1)];
        let (a, da) = border(&row[..3 * margin]);
        let (b, db) = border(&row[3 * (w - margin)..]);
        let same_hue = (0..3).all(|k| ((a[k] - mean(a)) - (b[k] - mean(b))).abs() < 12.);
        let reference = if mean(a) > mean(b) { a } else { b };
        let light = mean(reference);
        let stable = da + db < 30. && light > 50. && same_hue;
        valid += usize::from(stable);
        for i in y * w + 2..(y + 1) * w - 2 {
            if mask[i] < 128 {
                continue;
            }
            foreground += 1;
            if [i - 1, i + 1, i - w, i + w].iter().any(|&j| mask[j] < 128) {
                contour += 1;
                // A straight cut across a continuous surface has almost no
                // contrast in ANY direction. Allow naturally weak boundaries.
                let strength = [2, 2 * w, 2 * w + 2, 2 * w - 2]
                    .iter()
                    .map(|&d| {
                        (0..3)
                            .map(|k| pixels[i - d][k].abs_diff(pixels[i + d][k]) as u16)
                            .sum::<u16>()
                    })
                    .max()
                    .unwrap_or(0);
                let unsupported = strength < 34
                    && (!stable
                        || (0..3).any(|k| (pixels[i][k] as f32 - reference[k]).abs() > 30.));
                if unsupported {
                    // Require a core which is almost identical across the
                    // split. Do not count every weak edge as a hard cut.
                    if strength < 20 {
                        cuts[16 * y / h][16 * (i % w) / w] += 1;
                    }
                    flat += 1;
                }
                continue;
            }
            if !stable {
                continue;
            }
            // A filled opening has no inner contour left. Look INSIDE the
            // matte for the margin colour under multiplicative attenuation.
            let p = [0, 1, 2].map(|k| {
                [i - 1, i + 1, i - w, i + w, i]
                    .iter()
                    .map(|&j| pixels[j][k] as f32)
                    .sum::<f32>()
                    * 0.2
            });
            let ratio = mean(p) / light;
            if !(0.6..=1.11).contains(&ratio)
                || (0..3).any(|k| (p[k] - ratio * reference[k]).abs() > 5. * ratio)
            {
                continue;
            }
            if ratio < 0.88 {
                contact += 1
            } else {
                interior += 1
            }
        }
    }
    let longest = cuts.into_iter().flatten().max().unwrap_or(0) as f32;
    let local_run = longest / (w.min(h) as f32 / 16.).max(1.);
    MaskQuality {
        stable_fraction: valid as f32 / (h - 4) as f32,
        flat_cut: flat as f32 / contour.max(1) as f32,
        grouped_cut: local_run,
        darkened_backdrop: contact as f32 / foreground.max(1) as f32,
        internal_backdrop: interior as f32 / foreground.max(1) as f32,
    }
}
