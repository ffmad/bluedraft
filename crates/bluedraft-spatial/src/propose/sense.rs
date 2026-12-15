//! Local, translation-invariant repetition and cross-section measurements.
//! A peak seeds a search. It can never indicate condition or connectivity.
use glam::DVec2 as P;
use image::GrayImage;

#[derive(Clone, Debug)]
pub(super) struct Repeat {
    pub center: P,
    pub radius: f64,
    pub pitch: f64,
    pub score: f64,
    pub windows: usize,
    min: P,
    max: P,
}
#[derive(Clone, Copy)]
struct Peak {
    p: P,
    quality: f64,
    delta: f64,
}

pub(super) fn repeat(im: &GrayImage) -> Option<Repeat> {
    let (w, h) = (im.width() as usize, im.height() as usize);
    // Keep texture windows proportional as the same capture is sampled at different resolutions.
    let r = (w.min(h) / 20).clamp(9, 24);
    if w.min(h) < 2 * r + 1 {
        return None;
    }
    let b = im.as_raw();
    let mut z = vec![0f32; b.len()];
    for i in w + 1..b.len() - w - 1 {
        z[i] = b[i] as f32
            - (b[i - w] as f32 + b[i + w] as f32 + b[i - 1] as f32 + b[i + 1] as f32) * 0.25;
    }
    let step = (r / 2).max(w.max(h) / 56);
    let mut candidates = vec![];
    for y in (r..h - r).step_by(step) {
        for x in (r..w - r).step_by(step) {
            let mut energy = 0.;
            for v in y - r..y + r {
                for &s in &z[v * w + x - r..v * w + x + r] {
                    energy += s * s;
                }
            }
            if energy < (8 * r * r) as f32 {
                continue;
            }
            // An L corner correlates independently along both axes too.
            // Require several complete oscillations across the interior.
            let noise = (energy.sqrt() / (10 * r) as f32).max(1.);
            let oscillates = |start: usize, stride: usize| {
                let mut sign = 0i8;
                let mut changes = 0;
                for k in 0..2 * r {
                    let v = z[start + k * stride];
                    if v.abs() < noise {
                        continue;
                    }
                    let next = if v > 0. { 1 } else { -1 };
                    if sign != 0 && sign != next {
                        changes += 1;
                    }
                    sign = next;
                }
                changes >= 4
            };
            let origin = (y - r) * w + x - r;
            if (0..2 * r)
                .filter(|&k| oscillates(origin + k * w, 1))
                .count()
                < r
                || (0..2 * r).filter(|&k| oscillates(origin + k, w)).count() < r
            {
                continue;
            }
            let corr = |dx: isize, dy: usize| {
                let mut c = 0f32;
                let mut norm = 0f32;
                let left = (x - r) + (-dx).max(0) as usize;
                let right = (x + r) - dx.max(0) as usize;
                let off = (dy * w) as isize + dx;
                for v in y - r..y + r - dy {
                    let start = v * w + left;
                    let j = (start as isize + off) as usize;
                    for (&a, &b) in z[start..v * w + right].iter().zip(&z[j..]) {
                        c += a * b;
                        norm += a * a + b * b;
                    }
                }
                2. * c / norm.max(1.)
            };
            let mut best = 0f32;
            let mut delta = 0.;
            for dx in 0..r {
                for dy in 1..r {
                    let d = ((dx * dx + dy * dy) as f64).sqrt();
                    if d < 2.5 || d > r as f64 * 0.86 {
                        continue;
                    }
                    let a = corr(dx as isize, dy);
                    if a <= best {
                        continue;
                    }
                    let q = a.min(corr(-(dy as isize), dx));
                    if q > best {
                        best = q;
                        delta = d
                    }
                }
            }
            if best >= 0.28 {
                candidates.push(Peak {
                    p: P::new(x as f64, y as f64),
                    quality: best as f64,
                    delta,
                });
            }
        }
    }
    // Reject isolated peaks. Use the highest local concentration of evidence.
    let weight = |a: &Peak| {
        candidates
            .iter()
            .filter(|b| a.p.distance(b.p) < 2. * r as f64)
            .map(|b| b.quality.powi(2))
            .sum::<f64>()
    };
    let best = candidates
        .iter()
        .map(|a| (a, weight(a)))
        .max_by(|a, b| a.1.total_cmp(&b.1))?
        .0;
    let mut patch: Vec<_> = candidates
        .iter()
        .filter(|b| best.p.distance(b.p) < 2.5 * r as f64)
        .collect();
    if patch.len() < 4 {
        return None;
    }
    let center = patch.iter().map(|a| a.p).sum::<P>() / patch.len() as f64;
    patch.sort_by(|a, b| a.delta.total_cmp(&b.delta));
    let min = patch.iter().fold(center, |p, b| p.min(b.p));
    let max = patch.iter().fold(center, |p, b| p.max(b.p));
    let pitch = patch[patch.len() / 2].delta * std::f64::consts::SQRT_2;
    Some(Repeat {
        min,
        max,
        center,
        radius: r as f64,
        pitch,
        score: best.quality,
        windows: patch.len(),
    })
}

#[derive(Clone, Debug)]
pub(super) struct Rib {
    pub x: usize,
    pub lo: usize,
    pub hi: usize,
    pub score: f64,
}
pub(super) struct Field {
    pub w: usize,
    pub h: usize,
    pub unit: usize,
    // longitudinal and transverse ridge maps
    pub horizontal: Vec<f32>,
    pub vertical: Vec<f32>,
}
impl Field {
    pub fn new(im: &GrayImage, transpose: bool, inverse: bool) -> Self {
        let (w0, h0) = (im.width() as usize, im.height() as usize);
        let (w, h) = if transpose { (h0, w0) } else { (w0, h0) };
        let unit = ((w.min(h) as f64 / 240.).round() as usize).max(1);
        let raw = im.as_raw();
        let at = |x: usize, y: usize| {
            let p = if transpose {
                raw[x * w0 + y]
            } else {
                raw[y * w0 + x]
            };
            if inverse {
                255. - p as f32
            } else {
                p as f32
            }
        };
        let mut values = raw.clone();
        if inverse {
            for p in &mut values {
                *p = 255 - *p
            }
        }
        let n = values.len();
        let gate = *values.select_nth_unstable(n * 3 / 4).1 as f32;
        let high = *values.select_nth_unstable(n * 99 / 100).1 as f32;
        let mut horizontal = vec![0.; w * h];
        let mut vertical = horizontal.clone();
        let margin = unit * 4;
        // Two-sided local contrast weights thin features more highly than
        // one-sided step edges. Both highlight and shadow polarity are tried.
        for y in margin..h.saturating_sub(margin) {
            for x in margin..w.saturating_sub(margin) {
                let v = at(x, y);
                if v < gate {
                    continue;
                }
                let gain = ((v - gate) / (high - gate).max(10.)).clamp(0.15, 1.);
                let response = |a: f32, b: f32| {
                    let lo = v - a.max(b);
                    let mean = v - (a + b) * 0.5;
                    (0.68 * lo + 0.32 * mean).clamp(0., 40.) * gain
                };
                let d = unit * 3;
                horizontal[y * w + x] = response(at(x, y - d), at(x, y + d));
                vertical[y * w + x] = response(at(x - d, y), at(x + d, y));
            }
        }
        Self {
            w,
            h,
            unit,
            horizontal,
            vertical,
        }
    }
    pub fn ribs(&self) -> Vec<Rib> {
        let (w, h, u) = (self.w, self.h, self.unit);
        let mut columns = Vec::new();
        for x in u..w - u {
            let mut start = 0;
            let mut last = 0;
            let mut score = 0.;
            for y in 0..h {
                let i = y * w + x;
                let val = self.vertical[i - u..=i + u]
                    .iter()
                    .copied()
                    .fold(0f32, f32::max);
                if val > 6. {
                    if score == 0. {
                        start = y
                    }
                    last = y;
                    score += (val / 16.).min(1.) as f64;
                } else if y - last > u * 3 || y + 1 == h {
                    let len = last + 1 - start;
                    if len >= h / 11 && score > 0.55 * len as f64 {
                        // Estimate the actual ridge centre after allowing lateral drift.
                        let fitted = (x - u..=x + u)
                            .map(|j| {
                                (
                                    j,
                                    (start..=last)
                                        .map(|k| self.vertical[k * w + j])
                                        .sum::<f32>(),
                                )
                            })
                            .max_by(|a, b| a.1.total_cmp(&b.1))
                            .unwrap()
                            .0;
                        columns.push(Rib {
                            x: fitted,
                            lo: start,
                            hi: last,
                            score,
                        });
                    }
                    score = 0.;
                }
            }
        }
        columns.sort_by(|a, b| b.score.total_cmp(&a.score));
        let mut out: Vec<Rib> = vec![];
        for c in columns {
            if !out
                .iter()
                .any(|j| c.x.abs_diff(j.x) < u * 6 && c.lo < j.hi && j.lo < c.hi)
            {
                out.push(c)
            }
            if out.len() >= 16 {
                break;
            }
        }
        out
    }
}

impl Repeat {
    pub fn lo(&self, t: bool) -> f64 {
        (super::swap(self.min, t).x - self.radius * 0.4).max(0.)
    }
    pub fn hi(&self, t: bool) -> f64 {
        super::swap(self.max, t).x + self.radius * 0.4
    }
}

/// Validate BOTH strand families separately from the periodic seed. A row
/// of dots, a stamped texture and a pair of orthogonal seams can all give
/// high autocorrelation. Only the two diagonals generate this draft's weave.
pub(super) fn crossings(im: &GrayImage, seed: &Repeat) -> [f64; 2] {
    let (w, h) = im.dimensions();
    let mut pos = 0.;
    let mut neg = 0.;
    let mut mass = 0.;
    let mut hits = [0; 2];
    let r = seed.radius as u32;
    let x = seed.center.x as u32;
    let y = seed.center.y as u32;
    let p = |u: u32, v: u32| im[(u, v)][0] as f64;
    for v in y.saturating_sub(r).max(2)..(y + r).min(h - 2) {
        for u in x.saturating_sub(r).max(2)..(x + r).min(w - 2) {
            let gx = p(u + 1, v) - p(u - 1, v);
            let gy = p(u, v + 1) - p(u, v - 1);
            let mag = gx.hypot(gy);
            if mag < 3. {
                continue;
            }
            // Short-range contour continuation, with a bounded weight to
            // avoid allowing a single reflective edge to dominate.
            let q = mag.min(28.);
            mass += q;
            let oblique = 2. * gx * gy / (mag * mag);
            if oblique.abs() < 0.76 {
                continue;
            }
            let dir = if oblique > 0. { -1 } else { 1 };
            let along =
                (p(u + 1, (v as i32 + dir) as u32) - p(u - 1, (v as i32 - dir) as u32)).abs();
            if along > mag * 0.8 {
                continue;
            }
            if oblique > 0. {
                pos += q;
                hits[0] += 1
            } else {
                neg += q;
                hits[1] += 1
            }
        }
    }
    let score = |q: f64, n: u32| q / (mass + 1.) * (n as f64 / (r * r) as f64 * 5.).min(1.);
    [score(pos, hits[0]), score(neg, hits[1])]
}
