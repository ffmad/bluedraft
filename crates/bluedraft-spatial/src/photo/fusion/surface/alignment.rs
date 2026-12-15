//! Align monocular disparity to camera-space Z with independent views.
//! All incoming depth samples stay in the reconstruction's relative units.
use super::*;

#[derive(Clone, Copy)]
struct Line {
    slope: f64,
    bias: f64,
}
type Pair = (f64, f64);
impl Line {
    fn at(self, x: f64) -> f64 {
        self.slope * x + self.bias
    }
    fn error(self, (x, y): Pair) -> f64 {
        let z = self.at(x);
        if z > 0. {
            (y / z - 1.).abs()
        } else {
            f64::INFINITY
        }
    }
    fn loss(self, pairs: &[Pair]) -> f64 {
        pairs.iter().map(|&p| self.error(p).min(0.22).powi(2)).sum()
    }
    // Robust anchor fit. Cross-view correspondences can regularize it, but
    // the combined contribution of those synthetic observations is bounded.
    fn refine(self, anchors: &[Pair], matches: &[(f64, f64, f64)]) -> Option<Self> {
        let center = anchors[anchors.len() / 2].0;
        let scale = (1.4 * anchors.len() as f64 / matches.len().max(1) as f64).min(1.);
        let (mut sw, mut sx, mut sy, mut sxx, mut sxy) = (0., 0., 0., 0., 0.);
        let mut add = |x: f64, y: f64, w: f64| {
            let d = x - center;
            sw += w;
            sx += w * d;
            sy += w * y;
            sxx += w * d * d;
            sxy += w * d * y;
        };
        for &(x, y) in anchors {
            let u = self.error((x, y)) / 0.25;
            if u < 1. {
                add(x, y, (1. - u * u).powi(2));
            }
        }
        for &(x, y, weight) in matches {
            let e = self.error((x, y));
            if e <= 1.2 {
                add(x, y, scale * weight / (1. + (e / 0.35).powi(2)));
            }
        }
        let det = sw * sxx - sx * sx;
        if det <= 0. || sw < if matches.is_empty() { 4. } else { 10. } {
            return None;
        }
        let slope = (sw * sxy - sx * sy) / det;
        let bias = (sy - slope * sx) / sw - slope * center;
        (slope.is_finite() && bias.is_finite()).then_some(Self { slope, bias })
    }
}

pub(super) struct Fit {
    line: Line,
    initial_error: f64,
    anchors: Vec<Pair>,
}
impl Fit {
    pub(super) fn predict(&self, x: f64) -> f64 {
        self.line.at(x)
    }
}

// Spearman ranks with ties averaged, so a constant plane has zero
// correlation regardless of the pixel enumeration order.
fn corr(pairs: &[Pair]) -> f64 {
    fn ranks(data: &[Pair], f: fn(Pair) -> f64) -> Vec<f64> {
        let mut order: Vec<_> = (0..data.len()).collect();
        order.sort_unstable_by(|&i, &j| f(data[i]).total_cmp(&f(data[j])));
        let mut r = vec![0.; data.len()];
        let mut i = 0;
        while i < data.len() {
            let mut j = i + 1;
            while j < data.len() && f(data[order[j]]) == f(data[order[i]]) {
                j += 1;
            }
            let mid = ((i + j) as f64 - data.len() as f64) * 0.5;
            for &x in &order[i..j] {
                r[x] = mid;
            }
            i = j;
        }
        r
    }
    let rx = ranks(pairs, |p| p.0);
    let ry = ranks(pairs, |p| p.1);
    let den =
        (rx.iter().map(|x| x * x).sum::<f64>() * ry.iter().map(|y| y * y).sum::<f64>()).sqrt();
    if den <= 0. {
        return 0.;
    }
    rx.iter().zip(ry).map(|(x, y)| x * y).sum::<f64>() / den
}

fn subset(samples: &[Pair], n: usize) -> Vec<Pair> {
    (0..n).map(|i| samples[i * samples.len() / n]).collect()
}

fn fit(raw: &Input, depth: &[f32]) -> Option<Fit> {
    let mut samples: Vec<_> = raw
        .disparity
        .iter()
        .zip(depth)
        .filter_map(|(&d, &z)| (z > 0.2).then_some((d as f64, 1. / z as f64)))
        .collect();
    if samples.len() < 20 {
        return None;
    }
    if samples.len() > 4000 {
        samples = subset(&samples, 4000);
    }
    if corr(&samples) < 0.22 {
        return None;
    }
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n = samples.len();
    let span = samples[9 * n / 10].0 - samples[n / 10].0;
    if span < 0.05 * (raw.range[1] - raw.range[0]) {
        return None;
    }
    let mid_y = |a: &[Pair]| median(a.iter().map(|p| p.1).collect());
    let count = n.min(32);
    let anchors: Vec<_> = (0..count)
        .map(|i| {
            let bin = &samples[i * n / count..(i + 1) * n / count];
            (bin[bin.len() / 2].0, mid_y(bin))
        })
        .collect();
    let mut best = f64::INFINITY;
    let mut guess = None;
    for (i, &(x, y)) in anchors.iter().enumerate() {
        for &(u, v) in &anchors[i + 1..] {
            if u - x < 0.12 * span {
                continue;
            }
            let slope = (v - y) / (u - x);
            let trial = Line {
                slope,
                bias: y - slope * x,
            };
            if slope <= 0. || trial.at(raw.range[0]) <= 0. {
                continue;
            }
            let cost = trial.loss(&samples);
            if cost < best {
                best = cost;
                guess = Some(trial);
            }
        }
    }
    let mut line = guess?;
    for _ in 0..5 {
        line = line.refine(&samples, &[])?;
    }
    let flat = Line {
        slope: 0.,
        bias: mid_y(&samples),
    };
    if line.slope * span <= 0.08 * flat.bias
        || line.at(raw.range[0]) <= 0.
        || line.loss(&samples) >= 0.85 * flat.loss(&samples)
    {
        return None;
    }
    let errors: Vec<_> = samples.iter().map(|&p| line.error(p)).collect();
    if errors.iter().filter(|&&e| e <= 0.22).count() < 20 {
        return None;
    }
    let initial_error = median(errors);
    if initial_error > 0.16 {
        return None;
    }
    let anchors = if n <= 600 {
        samples
    } else {
        subset(&samples, 600)
    };
    Some(Fit {
        line,
        anchors,
        initial_error,
    })
}

fn compatible(a: DVec3, b: DVec3, range: std::ops::RangeInclusive<f64>, limit: f64) -> bool {
    let gain = (luminance(a) + 8.) / (luminance(b) + 8.);
    range.contains(&gain) && (a / gain - b).abs().max_element() <= limit
}

fn estimate(raw: Input, cloud: &[Point], k: &Lens, near: f64) -> Option<Key> {
    let dense = raw.measured_count * 20 >= raw.measured.len();
    let mut zbuf = raw.measured.clone();
    if !dense {
        let w = k.width as usize;
        for &(x, y, z, r, g, b) in cloud {
            let Some((p, z)) = raw.camera.project(k, DVec3::new(x, y, z)) else {
                continue;
            };
            if z < 0.2 {
                continue;
            }
            let i = p.x.round() as usize + (p.y.round() as usize) * w;
            if raw.measured[i] > 0. || (zbuf[i] > 0. && zbuf[i] <= z as f32) {
                continue;
            }
            let c = DVec3::new(r as f64, g as f64, b as f64);
            if [i - w, i, i + w].iter().any(|&row| {
                (row - 1..=row + 1).any(|j| compatible(raw.color(j), c, 0.52..=1.95, 34.))
            }) {
                zbuf[i] = z as f32;
            }
        }
    }
    let fit = fit(&raw, &zbuf).or_else(|| {
        if !dense && raw.measured_count >= 20 {
            fit(&raw, &raw.measured)
        } else {
            None
        }
    });
    if !dense && fit.is_none() {
        return None;
    }
    let sigma = if raw.measured_count * 2 >= raw.measured.len() {
        0.02
    } else {
        fit.as_ref()
            .map_or(0.08, |f| f.initial_error.clamp(0.045, 0.14))
    };
    let mut view = Key {
        raw,
        fit,
        sigma,
        gain: 1.,
        depth: zbuf,
    };
    view.rebuild(near);
    Some(view)
}

// Estimate every update from one frozen iteration. Applying the proposal
// in place would make the result depend on camera order.
fn joint(v: &Key, keys: &[Key], k: &Lens, near: f64, changes: bool) -> Option<(Line, f64)> {
    let fit = v.fit.as_ref()?;
    let w = k.width as usize;
    let mut matches = Vec::new();
    for other in keys {
        if other.fit.is_none() || other.raw.index == v.raw.index {
            continue;
        }
        let weight = other.trust() / (other.trust() + v.trust());
        for gy in 1..22 {
            let y = gy * k.height as usize / 22;
            for gx in 1..30 {
                let x = gx * w / 30;
                let i = x + w * y;
                let z = other.depth[i] as f64;
                if z <= near {
                    continue;
                }
                let xyz = other.raw.camera.unproject(k, center(i, w), z);
                let Some((p, z)) = v.raw.camera.project(k, xyz) else {
                    continue;
                };
                if z <= near
                    || !compatible(
                        v.raw.color_at(p),
                        other.raw.color(i),
                        if changes { 0.40..=2.50 } else { 0.55..=1.85 },
                        36.,
                    )
                {
                    continue;
                }
                let a = p.x as usize + w * p.y as usize;
                let d = |i: usize| v.raw.disparity[i] as f64;
                let u = d(a) + (d(a + 1) - d(a)) * p.x.fract();
                let l = d(a + w) + (d(a + w + 1) - d(a + w)) * p.x.fract();
                matches.push((u + (l - u) * p.y.fract(), 1. / z, weight));
            }
        }
    }
    if matches.len() < 40 {
        return None;
    }
    let mut proposal = fit.line;
    for _ in 0..4 {
        proposal = proposal.refine(&fit.anchors, &matches)?;
    }
    if proposal.slope <= 0. || proposal.at(v.raw.range[0]) <= 0. {
        return None;
    }
    let error = median(fit.anchors.iter().map(|&p| proposal.error(p)).collect());
    // Views without direct depth measurements rely solely on projected cloud anchors;
    // permit wider consensus drift toward calibrated neighbors under the same 0.145 cap.
    let slack = if changes && v.raw.measured_count == 0 {
        0.055
    } else {
        0.022
    };
    if error > (fit.initial_error + slack).min(0.145) {
        return None;
    }
    let line = Line {
        slope: 0.45 * fit.line.slope + 0.55 * proposal.slope,
        bias: 0.45 * fit.line.bias + 0.55 * proposal.bias,
    };
    Some((line, error.clamp(0.045, 0.14)))
}

pub(super) fn calibrate(
    inputs: Vec<Input>,
    points: &[Point],
    k: &Lens,
    near: f64,
) -> (Vec<Key>, bool) {
    let mut cloud = points.to_vec();
    // Sample valid hits, never a fixed raster stride. Sparse 1px anchors
    // would vanish at the wrong phase of a strided image walk.
    for raw in &inputs {
        if raw.measured_count < 20 || raw.measured_count * 20 >= raw.measured.len() {
            continue;
        }
        let stride = (raw.measured_count / 900).max(1);
        for (i, &z) in raw
            .measured
            .iter()
            .enumerate()
            .filter(|(_, z)| **z > 0.2)
            .step_by(stride)
        {
            let p = raw
                .camera
                .unproject(k, center(i, k.width as usize), z as f64);
            let c = raw.color(i);
            cloud.push((p.x, p.y, p.z, c.x as u8, c.y as u8, c.z as u8));
        }
    }
    let mut keys: Vec<_> = inputs
        .into_iter()
        .filter_map(|r| estimate(r, &cloud, k, near))
        .collect();
    let changes = exposure::needs_adjustment(&keys, k);
    for _ in 0..3 {
        let proposals: Vec<_> = keys
            .iter()
            .map(|v| joint(v, &keys, k, near, changes))
            .collect();
        for (v, update) in keys.iter_mut().zip(proposals) {
            if let (Some(fit), Some((line, sigma))) = (&mut v.fit, update) {
                fit.line = line;
                v.sigma = sigma;
                v.rebuild(near);
            }
        }
    }
    for v in &mut keys {
        for (z, &measured) in v.depth.iter_mut().zip(&v.raw.measured) {
            if measured > 0. {
                *z = measured;
            }
        }
    }
    (keys, changes)
}
