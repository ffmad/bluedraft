//! Projected motion on a fixed view. Work in image space until export.
//! Changing illumination, repetition and opposing edge motion are separate hypotheses.
mod contour;
use crate::{analyze::round, propose::Answer, Observations};
use anyhow::{ensure, Context, Result};
use image::GrayImage;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Evidence {
    pub kind: String,
    /// Normalized support, not a calibrated probability.
    pub support: f64,
    pub signal: String,
}
impl Evidence {
    pub fn new(kind: &str, score: f64, why: &str) -> Self {
        Self {
            kind: kind.into(),
            support: round(score.clamp(0., 1.)),
            signal: why.into(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Motion {
    pub size: [u32; 2],
    pub transpose: bool,
    /// Left/right endpoints at the top and bottom, in canonical image axes.
    pub boundary: [f64; 6],
    pub aperture: [f64; 6],
    /// Fractional projected scale change per row, inferred from paired widths.
    pub perspective: f64,
    pub center: f64,
    pub separation: f64,
    pub travel: f64,
    pub start_ms: u64,
    pub end_ms: u64,
    pub duration_ms: u64,
    /// Piecewise-constant dividing profile, [y_end,x]. Use only supported steps.
    pub profile: Vec<[f64; 2]>,
    pub accents: Vec<[f64; 6]>,
    pub samples: Vec<Sample>,
    pub light_inside: bool,
    pub threshold: f64,
    pub alignment: f64,
    pub stepped: bool,
    pub animate: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub time_ms: u64,
    pub low: f64,
    pub high: f64,
    pub accepted: bool,
    /// Lateral drift of the dividing profile at this sample, in projected pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Offer {
    pub questions: BTreeMap<String, String>,
    pub hypotheses: Vec<Evidence>,
    pub projection: Motion,
}
impl Offer {
    pub fn resolve(&self, a: &BTreeMap<String, Answer>) -> Result<Motion> {
        ensure!(
            a.keys().eq(self.questions.keys()),
            "answer only the offered IDs"
        );
        for k in ["relative", "surround", "opening"] {
            ensure!(
                a.get(k).is_none_or(|v| *v == Answer::Yes),
                "unresolved {k}. Obtain another view or use a proxy"
            );
        }
        ensure!(
            a.get("motion") != Some(&Answer::Unknown),
            "unresolved motion. Request another view or explicitly choose the static pose"
        );
        let mut m = self.projection.clone();
        m.animate = a.get("motion") == Some(&Answer::Yes);
        if a.get("steps") != Some(&Answer::Yes) {
            m.stepped = false;
            m.profile = vec![[m.aperture[1], m.center]];
        }
        m.validate()?;
        Ok(m)
    }
}
impl Motion {
    pub fn validate(&self) -> Result<()> {
        let [w, h] = self.size;
        let (u, v) = if self.transpose { (h, w) } else { (w, h) };
        ensure!(
            (16..=1024).contains(&u) && (16..=1024).contains(&v),
            "invalid raster"
        );
        let [t, b, l, r, x, y] = self.boundary;
        let [a, z, i, j, m, n] = self.aperture;
        ensure!(
            t >= 0.
                && t < a
                && a < z
                && z <= b
                && b <= v as f64
                && l >= 0.
                && x >= 0.
                && r <= u as f64
                && y <= u as f64
                && l < r
                && x < y
                && i < j
                && m < n
                && self.center > i.max(m)
                && self.center < j.min(n),
            "invalid nested boundaries"
        );
        ensure!(
            self.duration_ms > 0
                && self.duration_ms <= 3600000
                && self.start_ms < self.end_ms
                && self.end_ms <= self.duration_ms
                && self.separation > 0.
                && self.travel > 0.
                && self.travel < u as f64
                && self.profile.len() <= 64
                && self.samples.len() <= 64,
            "invalid motion"
        );
        ensure!(
            self.perspective.abs() * (b - t) <= 0.65,
            "unsafe projective slope"
        );
        let mut prev = a;
        for &[end, p] in &self.profile {
            ensure!(
                end > prev && end <= z && p > i.max(m) && p < j.min(n),
                "invalid profile"
            );
            prev = end;
        }
        ensure!(
            prev == z && self.stepped == (self.profile.len() > 1),
            "incomplete profile"
        );
        ensure!(
            self.accents.len() <= 24
                && self.accents.iter().all(|&[y0, y1, p, q, r, s]| y0 >= a
                    && y0 < y1
                    && y1 <= z
                    && p >= 0.
                    && p < q
                    && q <= 1.
                    && r >= 0.
                    && r < s
                    && s <= 1.),
            "invalid contrast islands"
        );
        ensure!(
            self.samples.first().is_some_and(|s| s.time_ms == 0)
                && self
                    .samples
                    .last()
                    .is_some_and(|s| s.time_ms == self.duration_ms)
                && self.samples.windows(2).all(|s| s[0].time_ms < s[1].time_ms)
                && self.samples.iter().filter(|s| s.accepted).count() >= 3
                && self.samples.iter().all(|s| s.low >= 0.
                    && s.high >= s.low
                    && s.high <= u as f64
                    && s.drift.is_none_or(|v| v.abs() <= self.travel * 0.25)),
            "invalid tracks"
        );
        Ok(())
    }
    pub fn axes(&self) -> (usize, usize) {
        let [w, h] = self.size.map(|v| v as usize);
        if self.transpose {
            (h, w)
        } else {
            (w, h)
        }
    }
    pub fn origin_span(&self) -> (f64, f64, f64) {
        let [t, b, l, r, x, y] = self.boundary;
        let (lo, hi) = (l.min(x), r.max(y));
        if self.transpose {
            ((t + b) * 0.5, hi, b - t)
        } else {
            ((lo + hi) * 0.5, b, hi - lo)
        }
    }
    fn magnification(&self, v: f64) -> f64 {
        1. + self.perspective * (v - (self.aperture[0] + self.aperture[1]) * 0.5)
    }
    pub fn travel_scale(&self) -> f64 {
        self.magnification(self.boundary[1])
    }
    fn principal(&self) -> f64 {
        let [_, _, l, r, x, y] = self.boundary;
        (l.min(x) + r.max(y)) * 0.5
    }
    /// Rectify a single plane. Preserve bottom width and front height,
    /// making both contours rigid during a translation behind the frame.
    pub fn xy(&self, u: f64, v: f64) -> [f64; 2] {
        let (x, y, _) = self.origin_span();
        let [t, b, ..] = self.boundary;
        let q = self.magnification(v);
        let c = self.principal();
        let u = c + (u - c) * self.travel_scale() / q;
        let v = b - (b - v) * self.magnification(t) / q;
        if self.transpose {
            [v - x, y - u]
        } else {
            [u - x, y - v]
        }
    }
    /// A quantized step represents a single rigid edge in rectified space.
    pub fn edge_xy(&self, u: f64, v: f64) -> [f64; 2] {
        let c = self.principal();
        self.xy(c + (u - c) * self.magnification(v), v)
    }
    /// Inverse rectification for a mesh point in local model units / pixel.
    pub fn raster(&self, dx: f64, dy: f64) -> [f64; 2] {
        let (x, y, _) = self.origin_span();
        let (u, v) = if self.transpose {
            (y - dy, x + dx)
        } else {
            (x + dx, y - dy)
        };
        let [t, b, ..] = self.boundary;
        let v = b
            - (b - v) * self.travel_scale() / (self.magnification(t) + self.perspective * (b - v));
        let c = self.principal();
        [c + (u - c) * self.magnification(v) / self.travel_scale(), v]
    }
    pub fn midpoint(&self, v: f64) -> f64 {
        self.profile
            .iter()
            .find(|p| v < p[0])
            .map_or(self.center, |p| p[1])
    }
    pub fn travel_at(&self, t: u64) -> f64 {
        if !self.animate {
            return 0.;
        }
        self.travel
            * (t.saturating_sub(self.start_ms) as f64 / (self.end_ms - self.start_ms) as f64)
                .min(1.)
    }
}

fn median(mut a: Vec<f64>) -> f64 {
    if a.is_empty() {
        return 0.;
    }
    let i = a.len() / 2;
    *a.select_nth_unstable_by(i, f64::total_cmp).1
}
fn quantile(im: &[u8], q: f64) -> f64 {
    let mut hist = [0usize; 256];
    for v in im {
        hist[*v as usize] += 1;
    }
    let mut sum = 0;
    for (i, n) in hist.iter().enumerate() {
        sum += n;
        if sum as f64 > q * im.len() as f64 {
            return i as f64;
        }
    }
    255.
}

/// Return the dominant connected temporal excursion after removing global exposure
/// offsets. A single bright flash cannot supply persistent change.
fn change(images: &[GrayImage]) -> Result<([usize; 4], bool, Vec<bool>, f64)> {
    let im = &images[0];
    let (w, h) = (im.width() as usize, im.height() as usize);
    let base = quantile(im.as_raw(), 0.5);
    let keep: Vec<_> = images
        .iter()
        .map(|f| (quantile(f.as_raw(), 0.5) - base).abs() < 55.)
        .collect();
    let frames: Vec<_> = images
        .iter()
        .zip(&keep)
        .filter(|(_, ok)| **ok)
        .map(|(f, _)| f.as_raw())
        .collect();
    ensure!(
        frames.len() >= 3,
        "need three views at comparable exposures"
    );
    let mut diff = vec![0u8; w * h];
    let mut sign = vec![false; w * h];
    for i in 0..w * h {
        let mut ds = [0i16; 64];
        for (j, f) in frames.iter().enumerate() {
            ds[j] = f[i] as i16 - frames[0][i] as i16
        }
        let k = frames.len().saturating_sub(1 + (frames.len() / 5).max(1));
        let d = ds[..frames.len()]
            .select_nth_unstable_by_key(k, |v| v.abs())
            .1;
        diff[i] = d.unsigned_abs() as u8;
        sign[i] = *d > 0;
    }
    let contrast = quantile(&diff, 0.98);
    ensure!(contrast >= 18., "no sustained change");
    let cutoff = (contrast * 0.53).max(14.) as u8;
    // A thin pre-existing seam is unchanged in every exposure. Bridge short
    // same-sign holes only for finding the connected search region. The
    // front estimator still has to observe both sides in the original frames.
    for (rows, cols, step, line) in [(h, w, 1, w), (w, h, w, 1)] {
        let gap = (cols / 40).clamp(2, 12);
        for y in 0..rows {
            let mut previous = None;
            for x in 0..cols {
                let i = y * line + x * step;
                if diff[i] < cutoff {
                    continue;
                }
                if let Some(x0) = previous {
                    if x - x0 <= gap + 1 && sign[y * line + x0 * step] == sign[i] {
                        for z in x0 + 1..x {
                            let j = y * line + z * step;
                            diff[j] = cutoff;
                            sign[j] = sign[i]
                        }
                    }
                }
                previous = Some(x);
            }
        }
    }
    let mut best = None;
    let mut stack = vec![];
    for i in 0..w * h {
        if diff[i] < cutoff {
            continue;
        }
        let mut ext = [w, h, 0, 0];
        let mut count = 0;
        stack.push(i);
        diff[i] = 0;
        while let Some(j) = stack.pop() {
            count += 1;
            let (x, y) = (j % w, j / w);
            ext = [
                ext[0].min(x),
                ext[1].min(y),
                ext[2].max(x + 1),
                ext[3].max(y + 1),
            ];
            for k in [j.saturating_sub(w), j + w, j.saturating_sub(1), j + 1] {
                if k < diff.len()
                    && (k % w).abs_diff(x) <= 1
                    && diff[k] >= cutoff
                    && sign[k] == sign[i]
                {
                    stack.push(k);
                    diff[k] = 0;
                }
            }
        }
        if best.is_none_or(|(n, _, _)| count > n) {
            best = Some((count, ext, sign[i]))
        }
    }
    let (n, e, s) = best.context("no connected change")?;
    ensure!(
        n > w * h / 250 && n < w * h * 3 / 5 && e[2] - e[0] >= 8 && e[3] - e[1] >= 8,
        "insufficient localized motion"
    );
    Ok((e, s, keep, contrast))
}
/// Find the two high-contrast fronts on a row. Score continuity across the
/// center, allowing narrow interruptions from grain and glints.
fn fronts(row: &[u8], center: f64, radius: f64, threshold: f64, bright: bool) -> Option<[f64; 2]> {
    let lo = (center - radius).max(0.) as usize;
    let hi = ((center + radius) as usize).min(row.len());
    let active = |i: usize| (row[i] as f64 > threshold) == bright;
    let mut best = None;
    let mut start = None;
    let mut last = lo;
    for i in lo..=hi {
        if i < hi && active(i) {
            start.get_or_insert(i);
            last = i;
            continue;
        }
        if let Some(first) = start {
            if i - last <= 2 && i < hi {
                continue;
            }
            let len = (last + 1 - first) as f64;
            let offset = ((last + first + 1) as f64 * 0.5 - center).abs();
            let score = len - offset * 1.5;
            if offset < radius * 0.32 && best.is_none_or(|(q, _)| score > q) {
                best = Some((score, [first as f64, last as f64 + 1.]));
            }
            start = None;
        }
    }
    best.map(|(_, pair)| pair)
}

pub fn detect(obs: &Observations, images: &[GrayImage], relative: bool) -> Result<Offer> {
    ensure!(
        (3..=64).contains(&images.len()) && images.len() == obs.frames.len(),
        "supply 3..64 co-registered frames"
    );
    let (w, h) = images[0].dimensions();
    ensure!(
        w.min(h) >= 48 && w.max(h) <= 1024 && images.iter().all(|im| im.dimensions() == (w, h)),
        "use equal working rasters of at least 48 px"
    );
    let times = obs
        .frames
        .iter()
        .map(|f| f.time_ms.context("temporal fitting needs time_ms"))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        times[0] == 0 && times.windows(2).all(|v| v[1] > v[0]),
        "timestamps must start at zero and increase"
    );
    let (box2, light, keep, contrast) = change(images)?;
    let mut choices = vec![];
    let mut rejected = Vec::new();
    for transpose in [false, true] {
        let transposed;
        let (images, rect) = if transpose {
            transposed = images
                .iter()
                .map(|im| GrayImage::from_fn(h, w, |x, y| im[(y, x)]))
                .collect::<Vec<_>>();
            (transposed.as_slice(), [box2[1], box2[0], box2[3], box2[2]])
        } else {
            (images, box2)
        };
        let res = fit(
            images,
            rect,
            &keep,
            light,
            contrast,
            &times,
            transpose,
            [w, h],
        );
        match res {
            Ok(m) => choices.push(m),
            Err(why) => rejected.push(why.to_string()),
        }
    }
    let m = choices
        .into_iter()
        .max_by(|a, b| a.alignment.total_cmp(&b.alignment))
        .with_context(||format!("no stable surround with paired translating contours (horizontal {}, vertical {}). Check camera motion and coverage",rejected[0],rejected[1]))?;
    let mut questions = BTreeMap::from([
        (
            "surround".into(),
            "Keep the stable outer boundary as a solid surround?".into(),
        ),
        (
            "opening".into(),
            "Keep the expanding gap clear through the surround?".into(),
        ),
        (
            "motion".into(),
            "Reproduce the opposed movement as two sliding surfaces?".into(),
        ),
    ]);
    if relative {
        questions.insert(
            "relative".into(),
            "Use relative proportions for this uncalibrated sequence?".into(),
        );
    }
    if m.stepped {
        questions.insert(
            "steps".into(),
            "Preserve the repeated offsets along the moving edges?".into(),
        );
    }
    let hypotheses = rank(&m);
    ensure!(
        hypotheses[0].kind == "opposed_translation"
            && hypotheses[0].support > hypotheses[1].support + 0.06,
        "one fixed edge, a surface marking or paired motion are unresolved"
    );
    Ok(Offer {
        questions,
        hypotheses,
        projection: m,
    })
}

/// Independently fit the same front observations to a constant pair, two
/// one-sided alternatives and joint movement. L1 residuals are in pixels.
/// No labels or subject-specific priors participate in this choice.
fn rank(m: &Motion) -> Vec<Evidence> {
    let valid: Vec<_> = m.samples.iter().filter(|s| s.accepted).collect();
    // A missing pair at the start carries no evidence of the start position.
    let valid: Vec<_> = valid.into_iter().filter(|s| s.high > s.low).collect();
    let left = median(valid.iter().map(|s| s.low).collect());
    let right = median(valid.iter().map(|s| s.high).collect());
    let mut out = vec![];
    for (kind, signal, a, b) in [
        (
            "stationary_surface",
            "Two independently fixed edges or a surface marking",
            false,
            false,
        ),
        (
            "first_edge_only",
            "One moving edge and a stationary second boundary",
            true,
            false,
        ),
        (
            "second_edge_only",
            "One stationary boundary and a moving second edge",
            false,
            true,
        ),
        (
            "opposed_translation",
            "Two separating fronts within a stationary surround",
            true,
            true,
        ),
    ] {
        let error = valid
            .iter()
            .map(|s| {
                let d = m.separation * 0.5 + m.travel_at(s.time_ms);
                let lo = if a { m.center - d } else { left };
                let hi = if b { m.center + d } else { right };
                (s.low - lo).abs() + (s.high - hi).abs()
            })
            .sum::<f64>()
            / valid.len() as f64;
        out.push(Evidence::new(kind, (-error / m.travel).exp(), signal));
    }
    out.sort_by(|a, b| b.support.total_cmp(&a.support));
    out
}

fn fit(
    images: &[GrayImage],
    rect: [usize; 4],
    keep: &[bool],
    light: bool,
    contrast: f64,
    times: &[u64],
    transpose: bool,
    size: [u32; 2],
) -> Result<Motion> {
    let [l, t, r, b] = rect;
    let w = images[0].width() as usize;
    let h = images[0].height() as usize;
    let radius = ((r - l) as f64 * 0.75).min(w as f64 / 2.);
    let mut center = (l + r) as f64 * 0.5;
    let base = median(
        (t..b)
            .step_by(3)
            .flat_map(|y| {
                (l..r)
                    .step_by(2)
                    .map(move |x| images[0].as_raw()[y * w + x] as f64)
            })
            .collect(),
    );
    let threshold = (base + contrast * 0.41 * if light { 1. } else { -1. }).clamp(5., 250.);
    let mut data = vec![];
    let mut samples = vec![];
    let mut mids = vec![];
    for (idx, im) in images.iter().enumerate() {
        let rows: Vec<_> = im
            .as_raw()
            .chunks_exact(w)
            .map(|row| fronts(row, center, radius, threshold, light))
            .collect();
        let mut good: Vec<_> = rows[t..b].iter().flatten().copied().collect();
        let accepted = keep[idx] && (good.len() * 2 >= b - t || idx == 0);
        if good.is_empty() {
            good.push([center, center])
        }
        // Preserve matched pairs. Differencing two independent medians
        // underestimates a narrow opening with a staggered edge.
        let mid = median(good.iter().map(|p| (p[0] + p[1]) * 0.5).collect());
        let half = median(good.iter().map(|p| (p[1] - p[0]) * 0.5).collect());
        let (low, high) = (mid - half, mid + half);
        if accepted {
            mids.push((low + high) * 0.5)
        }
        samples.push(Sample {
            drift: None,
            time_ms: times[idx],
            low,
            high,
            accepted,
        });
        data.push(rows);
    }
    ensure!(mids.len() >= 3, "insufficient paired fronts");
    center = median(mids);
    let observed: Vec<_> = samples
        .iter()
        .filter(|s| s.accepted && s.high > s.low)
        .collect();
    ensure!(observed.len() >= 2, "need at least two observed pairs");
    let first = observed[0];
    let last = observed.last().unwrap();
    let left = first.low - last.low;
    let right = last.high - first.high;
    ensure!(
        left.min(right) >= 1. && left.min(right) > left.max(right) * 0.35,
        "one edge is stationary or the camera moved"
    );
    let start = &samples[0];
    let baseline = (start.high - start.low).max(0.);
    let max = samples
        .iter()
        .filter(|p| p.accepted)
        .map(|p| p.high - p.low)
        .fold(0., f64::max);
    ensure!(
        max - baseline > radius * 0.45 && baseline < max * 0.35,
        "shared boundary not observed"
    );
    // Robust line with a stationary tail. Reject translation of the whole
    // image, one-sided changes and isolated jumps in either direction.
    let duration = *times.last().unwrap();
    let mut best = None;
    for &end in &times[2..] {
        for travel in ((max * 0.34) as usize).max(3)..=((max * 0.64) as usize) {
            let errors: Vec<_> = samples
                .iter()
                .filter(|p| p.accepted)
                .map(|p| {
                    let pred =
                        baseline * 0.5 + travel as f64 * (p.time_ms as f64 / end as f64).min(1.);
                    ((p.low - center + pred).abs() + (p.high - center - pred).abs()).min(max * 0.4)
                })
                .collect();
            let score = errors.iter().sum::<f64>() / errors.len() as f64;
            if best.is_none_or(|(s, _, _)| score < s) {
                best = Some((score, end, travel as f64))
            }
        }
    }
    let (loss, end, travel) = best.context("no track")?;
    let alignment = 1. - loss / max;
    ensure!(
        alignment > 0.79
            && samples
                .iter()
                .any(|p| p.accepted && p.high - p.low > max * 0.25 && p.high - p.low < max * 0.85),
        "inconsistent motion"
    );
    let (boundary, mut aperture) = contour::outlines(images, keep, center, t, b, max)?;
    // Find the first sustained exposed row, excluding a stationary return
    // or a highlight across the upper trim. Carry the two slopes through.
    let starts: Vec<_> = images
        .iter()
        .zip(&samples)
        .filter(|(_, s)| s.accepted && s.high - s.low > max * 0.35)
        .filter_map(|(im, s)| {
            let l = s.low as usize;
            let r = (s.high as usize).min(w);
            // Upper return often lies in shadow. Require sustained contrast
            // across a majority of the tracked width, including several rows.
            let cut = base + contrast * 0.30 * if light { 1. } else { -1. };
            let visible = |y: usize| {
                im.as_raw()[y * w + l..y * w + r]
                    .iter()
                    .filter(|&&p| (p as f64 > cut) == light)
                    .count()
                    * 2
                    > r - l
            };
            (aperture[0] as usize..b.saturating_sub(3))
                .find(|&y| (y..y + 4).all(visible))
                .map(|i| i as f64)
        })
        .collect();
    if starts.len() >= 3 {
        let delta = median(starts) - aperture[0];
        let f = delta / (aperture[1] - aperture[0]);
        if f > 0. && f < 0.16 {
            aperture[0] += delta;
            aperture[2] += f * (aperture[4] - aperture[2]);
            aperture[3] += f * (aperture[5] - aperture[3]);
        }
    }
    let a = aperture[0] as usize;
    let z = aperture[1] as usize;
    ensure!(a < z && z <= h && z - a >= 12, "short aperture");
    // Cancel translation by averaging the two edges. Only accept offsets
    // that recur in several independent views at the same scanline.
    // In low contrast, near-edge gradients can recover a wide range of
    // shading levels where a global threshold truncates the two fronts.
    for (k, rows) in data.iter_mut().enumerate() {
        if !samples[k].accepted || samples[k].high - samples[k].low < max * 0.13 {
            continue;
        }
        for (y, pair) in rows.iter_mut().enumerate().take(z).skip(a) {
            let row = &images[k].as_raw()[y * w..(y + 1) * w];
            let near = |p: f64, dir: f64| {
                let radius = (0.15 * max).max(3.);
                let start = (p - radius).max(2.) as usize;
                let end = ((p + radius) as usize).min(w - 2);
                (start..end)
                    .map(|i| {
                        let diff = (row[i] as f64 + row[i + 1] as f64
                            - row[i - 2] as f64
                            - row[i - 1] as f64)
                            * 0.5;
                        (
                            diff * dir * if light { 1. } else { -1. } - (i as f64 - p).abs() * 0.8,
                            i,
                        )
                    })
                    .max_by(|a, b| a.0.total_cmp(&b.0))
            };
            if let (Some((dl, left)), Some((dr, right))) =
                (near(samples[k].low, 1.), near(samples[k].high, -1.))
            {
                if left < right && dl.min(dr) > contrast * 0.20 {
                    *pair = Some([left as f64, right as f64])
                }
            }
        }
    }
    // Offset of the pair can drift by a few pixels with perspective.
    // Register each cross-section to the first view before voting.
    let centers: Vec<_> = data
        .iter()
        .zip(&samples)
        .map(|(rows, s)| {
            let mut q: Vec<_> = rows[a..z]
                .iter()
                .flatten()
                .map(|p| (p[0] + p[1]) * 0.5)
                .filter(|v| (*v - center).abs() < max * 0.12)
                .collect();
            if q.len() < (z - a) / 4 {
                return (s.low + s.high) * 0.5;
            }
            q.sort_by(f64::total_cmp);
            (q[q.len() / 5] + q[q.len() * 4 / 5]) * 0.5
        })
        .collect();
    let mut signal = vec![];
    for y in a..z {
        let offsets: Vec<_> = data
            .iter()
            .zip(&samples)
            .zip(&centers)
            .filter_map(|((rows, s), cx)| {
                let [x, u] = rows[y]?;
                let width = s.high - s.low;
                let mid = (x + u) * 0.5;
                (s.accepted
                    && width < max * 0.88
                    && (u - x - width).abs() < 0.19 * max
                    && (mid - center).abs() < max * 0.15)
                    .then_some(mid - cx + center)
            })
            .collect();
        let dim = median(offsets.clone());
        let early = data.iter().zip(&samples).find_map(|(rows, s)| {
            let [l, r] = rows[y]?;
            let mid = (l + r) * 0.5;
            (s.accepted
                && s.high - s.low < max * 0.16
                && (mid - center).abs() < max * 0.10
                && r - l >= 2.)
                .then_some(mid)
        });
        signal.push(if offsets.len() >= 2 && (dim - center).abs() > 1. {
            dim
        } else {
            early.unwrap_or(center)
        });
    }
    let mut profile = contour::steps(&signal, a, center, max);
    // Estimate perspective only when the same fractional width gradient
    // recurs across several exposures. Ignore the edges where cropping,
    // depth and occlusion bias the apparent width.
    let mut slopes = vec![];
    for (rows, sample) in data.iter().zip(&samples) {
        let span = sample.high - sample.low;
        if !sample.accepted || span < max * 0.22 || span > max * 0.94 {
            continue;
        }
        let len = z - a;
        let band = |p: usize, q: usize| {
            let widths: Vec<_> = rows[a + len * p / 10..a + len * q / 10]
                .iter()
                .flatten()
                .map(|[a, b]| b - a)
                .filter(|w| (w - span).abs() <= span * 0.26)
                .collect();
            (widths.len() >= len / 12).then(|| median(widths))
        };
        if let (Some(near), Some(far)) = (band(1, 4), band(6, 9)) {
            slopes.push((far - near) / (0.5 * len as f64 * span))
        }
    }
    let rate = median(slopes.clone());
    let perspective = if slopes.len() >= 3
        && slopes.iter().filter(|&&d| d * rate > 0.).count() * 4 >= slopes.len() * 3
        && rate.abs() * (z - a) as f64 > 0.045
        && rate.abs() * (boundary[1] - boundary[0]) <= 0.65
    {
        rate
    } else {
        0.
    };
    let stepped = profile.len() > 1;
    // A pair may move at slightly different rates. At the start a small
    // offset is comparable to the entire separation. Anchor the profile to
    // the actual first view, then use the measured pair centers at each time.
    let initial = if baseline > 0. && data[0][a..z].iter().flatten().count() >= (z - a) / 3 {
        centers[0].clamp(center - max * 0.08, center + max * 0.08)
    } else {
        center
    };
    for p in &mut profile {
        p[1] += initial - center;
    }
    for (s, &observed) in samples.iter_mut().zip(&centers) {
        if !s.accepted || s.time_ms == 0 {
            continue;
        }
        let limit = ((s.high - s.low - baseline).max(0.) * 0.2).min(max * 0.08);
        let d = (observed - initial).clamp(-limit, limit);
        if d.abs() >= 0.25 {
            s.drift = Some(d)
        }
    }
    let separation = baseline.clamp((max * 0.008).max(1.), (max * 0.045).max(1.));
    let m = Motion {
        perspective,
        accents: contour::islands(&images[0], aperture, center),
        size,
        transpose,
        boundary,
        aperture,
        center,
        travel,
        start_ms: 0,
        end_ms: end,
        duration_ms: duration,
        profile,
        samples,
        light_inside: light,
        threshold: round(threshold),
        alignment: round(alignment),
        stepped,
        animate: true,
        separation,
    };
    m.validate()?;
    Ok(m)
}
