//! Reacquire two compact, similarly coloured pieces separated by a real
//! opening. Erosion removes slender colour bridges to background clutter.
//! Require camera agreement on both centres before replacing any masks.
use super::{Intrinsics, Region, Sample};
use image::GrayImage;

struct Core {
    cells: Vec<usize>,
    center: [f32; 2],
    mean: [f32; 3],
    inside: f32,
    span: [f32; 2],
}
struct Pair {
    parts: [Core; 2],
    width: usize,
    step: usize,
    invert: bool,
    threshold: u8,
}
fn parts(rgb: &image::RgbImage, mask: &GrayImage, invert: bool) -> Option<Pair> {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    if rgb.dimensions() != mask.dimensions() || w.min(h) < 96 || w.max(h) > 1280 {
        return None;
    }
    let step = (w.min(h) / 88).max(2);
    let (nx, ny) = (w / step, h / step);
    let raw = rgb.as_raw().as_chunks::<3>().0;
    let idx = |i: usize| (i % nx + i / nx * w) * step;
    let mut hist = [0usize; 256];
    let values = (0..nx * ny)
        .map(|i| {
            let u = level(raw[idx(i)], invert);
            hist[u as usize] += 1;
            u
        })
        .collect::<Vec<_>>();
    let percentile = |q: usize| {
        let mut n = 0;
        hist.iter()
            .position(|&c| {
                n += c;
                n * 100 >= values.len() * q
            })
            .unwrap() as u8
    };
    let low = percentile(10);
    let mid = percentile(50);
    if mid - low < 63 {
        return None;
    }
    let threshold = low + (mid - low) / 3;
    // Two separable max filters amount to a seven-cell square erosion.
    let mut across = vec![false; nx * ny];
    for (a, row) in across.chunks_mut(nx).zip(values.chunks(nx)) {
        for (u, k) in a[3..].iter_mut().zip(row.windows(7)) {
            *u = k.iter().all(|&v| v < threshold)
        }
    }
    let mut open = vec![false; nx * ny];
    for i in 3 * nx..(ny - 3) * nx {
        open[i] = across[i] && (0..7).all(|j| across[i + j * nx - 3 * nx]);
    }
    let mut list = vec![];
    for i in 0..open.len() {
        if !open[i] {
            continue;
        }
        open[i] = false;
        let mut cells = vec![i];
        let mut head = 0;
        while head < cells.len() {
            let j = cells[head];
            head += 1;
            for k in [j - 1, j + 1, j - nx, j + nx] {
                if open[k] {
                    open[k] = false;
                    cells.push(k)
                }
            }
        }
        let count = cells.len() as f32;
        if cells.len() * 100 < nx * ny {
            continue;
        }
        let mut lo = [nx, ny];
        let mut hi = [0, 0];
        let mut center = [0.; 2];
        let mut mean = [0.; 3];
        let mut inside = 0.;
        for &j in &cells {
            for (i, c) in [j % nx, j / nx].into_iter().enumerate() {
                lo[i] = lo[i].min(c);
                hi[i] = hi[i].max(c);
                center[i] += c as f32 / count;
            }
            let pos = idx(j);
            for (c, v) in mean.iter_mut().zip(raw[pos]) {
                *c += v as f32 / count
            }
            inside += f32::from(mask.as_raw()[pos]) / 255. / count;
        }
        let span = [(hi[0] + 1 - lo[0]) as f32, (hi[1] + 1 - lo[1]) as f32];
        if lo[0] < 5
            || lo[1] < 5
            || hi[0] + 5 >= nx
            || hi[1] + 5 >= ny
            || span[0].min(span[1]) < 6.
            || count < 0.51 * span[0] * span[1]
        {
            continue;
        }
        list.push(Core {
            cells,
            center,
            mean,
            inside,
            span,
        });
    }
    let mut parts: [Core; 2] = list.try_into().ok()?;
    parts.sort_by(|a, b| b.inside.total_cmp(&a.inside));
    let [a, b] = &parts;
    let gap = |k: usize| (a.center[k] - b.center[k]).abs() - (a.span[k] + b.span[k]) * 0.5;
    let ratio = a.cells.len() as f32 / b.cells.len() as f32;
    if a.inside < 0.77
        || b.inside > 0.20
        || !(0.3..3.4).contains(&ratio)
        || gap(0).min(gap(1)) > -4.
        || gap(0).max(gap(1)) > 18.
        || a.mean.iter().zip(b.mean).any(|(v, u)| (v - u).abs() > 56.)
    {
        return None;
    }
    let p = Pair {
        parts,
        width: nx,
        step,
        invert,
        threshold,
    };
    Some(p)
}
fn level([r, g, b]: [u8; 3], invert: bool) -> u8 {
    let y = ((r as u16 + 2 * g as u16 + b as u16) / 4) as u8;
    if invert {
        255 - y
    } else {
        y
    }
}
impl Pair {
    fn masks(&self, s: &Sample) -> [GrayImage; 2] {
        let (w, h) = s.mask.dimensions();
        let step = self.step as i32;
        let rgb = s.fr.rgb.as_raw().as_chunks::<3>().0;
        self.parts.each_ref().map(|piece| {
            let mut img = GrayImage::new(w, h);
            let m = img.as_mut();
            let mut front = vec![];
            for &j in &piece.cells {
                let i = ((j % self.width) + j / self.width * w as usize) * self.step;
                m[i] = 255;
                front.push(i)
            }
            let mut begin = 0;
            // Restore the material removed by erosion without following a
            // colour bridge into a wall. Keep the flood local to the core.
            for layer in 1..=(step * 6) {
                let end = front.len();
                for pos in begin..end {
                    let i = front[pos];
                    if i < w as usize
                        || i + w as usize >= m.len()
                        || i % w as usize == 0
                        || (i + 1) % w as usize == 0
                    {
                        continue;
                    }
                    for k in [i - 1, i + 1, i - w as usize, i + w as usize] {
                        if m[k] != 0 {
                            continue;
                        }
                        let v = level(rgb[k], self.invert);
                        let dx = (k % w as usize) as f32 / step as f32 - piece.center[0];
                        let dy = (k / w as usize) as f32 / step as f32 - piece.center[1];
                        if dx.abs() > piece.span[0] * 0.5 + 4.
                            || dy.abs() > piece.span[1] * 0.5 + 5.
                        {
                            continue;
                        }
                        if v > self.threshold.saturating_add(28)
                            || layer > step * 5 && v > self.threshold
                        {
                            continue;
                        }
                        m[k] = 255;
                        front.push(k);
                    }
                }
                begin = end;
            }
            let center = piece.center.map(|v| v * step as f32);
            let radius = (front.len() as f32 / std::f32::consts::PI).sqrt();
            if let Some(refit) = super::foreground::refit(&s.fr.rgb, &img, center, radius) {
                let mut overlap = 0;
                let mut area = 0;
                for (&a, &b) in img.as_raw().iter().zip(refit.as_raw()) {
                    overlap += usize::from(a != 0 && b != 0);
                    area += usize::from(b != 0);
                }
                if overlap * 10 >= front.len() * 9 && area * 2 < 3 * front.len() {
                    return refit;
                }
            }
            img
        })
    }
}
pub(super) fn propose(samples: &[&Sample], k: &Intrinsics) -> Option<(Vec<GrayImage>, Region)> {
    if samples.len() < 5 {
        return None;
    }
    for inv in [false, true] {
        let Some(pairs) = samples
            .iter()
            .map(|s| parts(&s.fr.rgb, s.mask, inv))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };

        let mut masks = pairs
            .into_iter()
            .zip(samples)
            .map(|(p, s)| p.masks(s))
            .collect::<Vec<_>>();
        let estimate = |i: usize| {
            let mut views = samples
                .iter()
                .zip(&masks)
                .map(|(s, m)| Sample::new(s.fr, &m[i], s.pose, k))
                .collect::<Option<Vec<_>>>()?;
            let region = Region::estimate(&mut views, k.fx)?;
            (views.len() == samples.len()).then_some(region)
        };
        let a = estimate(0)?;
        let b = estimate(1)?;
        let gap = (a.center - b.center).length() / (a.radius + b.radius);
        if !(0.35..=1.4).contains(&gap) {
            return None;
        }
        for [a, b] in &mut masks {
            for (p, q) in a.as_mut().iter_mut().zip(b.as_raw()) {
                *p = (*p).max(*q)
            }
        }
        let mut masks = masks.into_iter().map(|[m, _]| m).collect::<Vec<_>>();
        let mut views = samples
            .iter()
            .zip(&masks)
            .map(|(s, m)| Sample::new(s.fr, m, s.pose, k))
            .collect::<Option<Vec<_>>>()?;
        let region = Region::estimate(&mut views, k.fx)?;
        if views.len() != samples.len() {
            return None;
        }
        super::ridges::extend(samples, &mut masks, region);
        let mut views = samples
            .iter()
            .zip(&masks)
            .map(|(s, m)| Sample::new(s.fr, m, s.pose, k))
            .collect::<Option<Vec<_>>>()?;
        let region = Region::estimate(&mut views, k.fx)?;
        if views.len() != samples.len() {
            return None;
        }
        return Some((masks, region));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb, RgbImage};
    #[test]
    fn only_reunite_separated_and_similar_components() {
        let mask = GrayImage::from_fn(256, 256, |x, y| {
            Luma([if (63..190).contains(&x) && (140..204).contains(&y) {
                255
            } else {
                0
            }])
        });
        for invert in [false, true] {
            let make = |color: u8| {
                RgbImage::from_fn(256, 256, |x, y| {
                    let v = if mask[(x, y)][0] > 0 {
                        24
                    } else if (63..190).contains(&x) && (57..120).contains(&y) {
                        color
                    } else {
                        210
                    };
                    Rgb([if invert { 255 - v } else { v }; 3])
                })
            };
            assert!(parts(&make(35), &mask, invert).is_some());
            assert!(parts(&make(170), &mask, invert).is_none());
            let both = GrayImage::from_pixel(256, 256, Luma([255]));
            assert!(parts(&make(35), &both, invert).is_none());
        }
    }
}
