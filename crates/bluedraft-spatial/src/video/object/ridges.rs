// Recover narrow continuations where a large solid region ends. Straight
// ridges must touch the segmented surface, stay sharp along their length,
// and reproject into other frames. No extrapolation across an empty image.
use super::{Region, Sample};
use glam::{DMat3, DVec3};
use image::GrayImage;

#[derive(Clone, Copy)]
struct Run {
    x: f32,
    slope: f32,
    y: i32,
    b: i32,
    score: f32,
}
impl Run {
    fn col(self, y: i32) -> i32 {
        (self.x + self.slope * (y - self.y) as f32).round() as i32
    }
    fn paint(self, m: &mut GrayImage, half: i32) {
        let w = m.width() as i32;
        for y in (self.y - half * 2).max(0)..=self.b {
            let x = self.col(y);
            // The attachment is less localised than the shaft. Permit
            // a narrow taper through the contact search radius.
            let pad = half + ((self.y + 4 * half - y).max(0) / 4).min(half);
            for x in (x - pad).max(0)..=(x + pad).min(w - 1) {
                m.as_mut()[(y * w + x) as usize] = 255
            }
        }
    }
}
fn attached(gray: &GrayImage, m: &GrayImage) -> Vec<Run> {
    let w = m.width() as i32;
    let h = m.height() as i32;
    if w.min(h) < 96 || w.max(h) > 1280 || gray.dimensions() != m.dimensions() {
        return vec![];
    }
    let Some(bottom) = m
        .as_raw()
        .iter()
        .rposition(|&v| v != 0)
        .map(|i| i as i32 / w)
    else {
        return vec![];
    };
    let stride = (w.min(h) / 180).max(1);
    let span = w.min(h) / 8;
    if bottom + span >= h - 3 {
        return vec![];
    }
    let mut ridge = vec![0u8; (w * h) as usize];
    let l = gray.as_raw();
    let first = (bottom - span).max(3);
    let last = (bottom + span * 3).min(h - 2);
    for y in first..=last {
        for x in 5 * stride..w - 5 * stride {
            let i = (y * w + x) as usize;
            let mut peak = 0;
            for u in 2..=4 {
                let d = (stride * u) as usize;
                let a = l[i - d];
                let b = l[i + d];
                let k = l[i]
                    .saturating_sub(a.max(b))
                    .max(a.min(b).saturating_sub(l[i]));
                peak = peak.max(k);
            }
            for cell in &mut ridge[i - stride as usize..=i + stride as usize] {
                *cell = (*cell).max(peak.min(55))
            }
        }
    }
    let mut out = vec![];
    for x in (6 * stride..w - 6 * stride).step_by(stride as usize) {
        for d in -15..=15 {
            let mut r = Run {
                x: x as f32,
                slope: d as f32 * 0.04,
                y: bottom,
                b: bottom,
                score: 0.,
            };
            let pos = |y: i32| (y * w + r.col(y).clamp(0, w - 1)) as usize;
            let Some(y0) = (first..=bottom).rev().find(|&j| {
                let i = pos(j);
                let x = i % w as usize;
                let y = i - x;
                let reach = stride as usize * 4;
                m.as_raw()[y + x.saturating_sub(reach)..y + (x + reach + 1).min(w as usize)]
                    .iter()
                    .any(|&p| p != 0)
            }) else {
                continue;
            };
            let mut sum = 0.;
            let mut best = 0.;
            let mut stop = y0;
            for y in y0 + 1..=last {
                let x = r.col(y);
                if x < 4 * stride || x >= w - 4 * stride {
                    break;
                }
                sum += ridge[pos(y)] as f32 - 24.;
                if sum > best {
                    best = sum;
                    stop = y
                }
                if best - sum > 420. {
                    break;
                }
            }
            if stop - y0 < span || stop < bottom + span / 2 || best < 11. * (stop - y0) as f32 {
                continue;
            }
            r.x = r.col(y0) as f32;
            r.y = y0;
            r.b = stop;
            r.score = best;
            out.push(r)
        }
    }
    out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Run> = vec![];
    for r in out {
        if keep.iter().all(|q| {
            (q.col(bottom) - r.col(bottom)).abs()
                + (q.col(bottom + span) - r.col(bottom + span)).abs()
                >= 9 * stride
        }) {
            keep.push(r)
        }
        if keep.len() == 9 {
            break;
        }
    }
    keep
}
pub(super) fn extend(samples: &[&Sample], masks: &mut [GrayImage], bounds: Region) {
    let lines = samples
        .iter()
        .zip(masks.iter())
        .map(|(s, m)| attached(&s.fr.gray, m))
        .collect::<Vec<_>>();
    if lines.iter().filter(|v| !v.is_empty()).count() * 4 < 3 * samples.len() {
        return;
    }
    let mut dilated = masks.to_vec();
    for (m, rows) in dilated.iter_mut().zip(&lines) {
        let d = (m.width().min(m.height()) / 55).max(3) as i32;
        for r in rows {
            r.paint(m, d)
        }
    }
    for (i, s) in samples.iter().enumerate() {
        let basis =
            DMat3::from_cols_array_2d(&s.projection.map(|p| [p[0], p[1], p[2]])).transpose();
        if basis.determinant().abs() < 1e-10 {
            continue;
        }
        let inv = basis.inverse();
        let dist = bounds.center.distance(s.eye);
        for &r in &lines[i] {
            let mut supported = 0;
            for t in 1..=4 {
                let y = r.y + (r.b - r.y) * t / 5;
                let ray = (inv * DVec3::new(r.col(y) as f64, y as f64, 1.)).normalize_or_zero();
                if (-40..=40).any(|j| {
                    let p = s.eye + ray * (dist + bounds.radius * j as f64 / 33.);
                    let n = samples
                        .iter()
                        .zip(&dilated)
                        .filter(|(s, m)| {
                            let (q, z) = s.project(p);
                            z > 0.
                                && q.x >= 0.
                                && q.y >= 0.
                                && q.x < m.width() as f64
                                && q.y < m.height() as f64
                                && m[(q.x as u32, q.y as u32)][0] > 0
                        })
                        .count();
                    n * 4 >= 3 * samples.len()
                }) {
                    supported += 1
                }
            }
            if supported >= 3 {
                let w = (s.mask.width().min(s.mask.height()) / 72).max(1) as i32;
                r.paint(&mut masks[i], w)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;
    #[test]
    fn ignore_distant_ridges_and_stop_at_contrast_loss() {
        let mask = GrayImage::from_fn(240, 320, |x, y| {
            Luma([if (60..180).contains(&x) && (80..155).contains(&y) {
                255
            } else {
                0
            }])
        });
        let image = GrayImage::from_fn(240, 320, |x, y| {
            Luma([
                if ((95..98).contains(&x) || (213..216).contains(&x)) && (150..212).contains(&y) {
                    20
                } else {
                    192
                },
            ])
        });
        let lines = attached(&image, &mask);
        assert!(!lines.is_empty());
        for r in lines {
            assert!((91..101).contains(&r.col(181)));
            assert!((201..218).contains(&r.b))
        }
        assert!(attached(&GrayImage::new(240, 320), &mask).is_empty());
    }
}
