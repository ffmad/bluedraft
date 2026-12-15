//! Recover a rigid profile above repeated, co-moving circular contacts.
//! The axis count is inferred. The template is a set of measured regions,
//! never a catalogue model. All dimensions remain relative to the view.
use image::{GrayImage, RgbImage};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Disc {
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub score: f64,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Patch {
    pub rect: [usize; 4],
    pub count: usize,
    pub rgb: [u8; 3],
}

fn smooth(im: &GrayImage) -> Vec<i32> {
    let w = im.width() as usize;
    if w < 3 || im.height() < 3 {
        return vec![0; im.as_raw().len()];
    }
    let mut buf = im.as_raw().iter().map(|v| *v as i32).collect::<Vec<_>>();
    for (i, p) in buf
        .iter_mut()
        .enumerate()
        .take(im.as_raw().len() - w - 1)
        .skip(w + 1)
    {
        if i % w == 0 || i % w == w - 1 {
            continue;
        }
        let mut vs = [0u8; 9];
        for j in 0..3 {
            let start = i + j * w - w - 1;
            vs[3 * j..3 * j + 3].copy_from_slice(&im.as_raw()[start..start + 3])
        }
        *p = *vs.select_nth_unstable(4).1 as i32;
    }
    buf
}
pub fn contacts(im: &GrayImage) -> Vec<Disc> {
    let (w, h) = (im.width() as i32, im.height() as i32);
    if w.min(h) < 48 || w.max(h) > 512 {
        return vec![];
    }
    let a = smooth(im);
    let idx = |x: i32, y: i32| (y * w + x) as usize;
    let r_min = (w.min(h) / 46).max(4);
    let r_max = (w.min(h) / 6).min(64);
    let scan_radius = |r: i32, a_ref: &[i32]| -> Vec<Disc> {
        let mut local = Vec::new();
        let step = (r as f64 * 0.13).round().max(2.) as i32;
        let extent = r + step + 1;
        let track = |i: i32| {
            let d = i as f64 * std::f64::consts::PI / 20.;
            let at = |rad: i32| {
                (rad as f64 * d.sin()).round() as isize
                    + w as isize * (rad as f64 * d.cos()).round() as isize
            };
            [at(r + step), at(r - step), at(r / 2)]
        };
        let tests: Vec<_> = (-10..=10).map(track).collect();
        for bottom in extent + r..h - step - 1 {
            for x in extent..w - extent {
                let y = bottom - r;
                let bottom_d = a_ref[idx(x, bottom + step)] - a_ref[idx(x, bottom - step)];
                if bottom_d < 5 {
                    continue;
                }
                let center = idx(x, y) as isize;
                let mut sides = [0.; 2];
                let mut hits = 0;
                let mut flank = 0;
                for (k, &[u, v, t]) in tests.iter().enumerate() {
                    let sample = |d: isize| a_ref[(center + d) as usize];
                    let diff = sample(u) - sample(v);
                    let far = sample(u) - sample(t);
                    let q = diff.min(far + 4);
                    if q >= 6 {
                        hits += 1;
                        if !(4..=16).contains(&k) {
                            flank += 1
                        }
                    }
                    let f = (q as f64).clamp(-10., 32.);
                    sides[usize::from(k > 10)] += f;
                }
                if hits < 12 || flank < 3 {
                    continue;
                }
                let score = (sides[0] + sides[1] + sides[0].min(sides[1])) / 31.5
                    * (hits as f64 / 21.)
                    * (1. + (r as f64 / r_max as f64) * 0.4);
                if score > 5. {
                    local.push(Disc {
                        x: x as f64,
                        y: y as f64,
                        radius: r as f64,
                        score,
                    })
                }
            }
        }
        local
    };
    let radii: Vec<i32> = (r_min..=r_max).collect();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(12)
        .max(1);
    let mut all = if threads > 1 && radii.len() >= 8 {
        let chunk = radii.len().div_ceil(threads);
        let a_ref = &a;
        std::thread::scope(|s| {
            let handles: Vec<_> = radii
                .chunks(chunk)
                .map(|slice| {
                    s.spawn(move || {
                        let mut out = Vec::new();
                        for &r in slice {
                            out.extend(scan_radius(r, a_ref));
                        }
                        out
                    })
                })
                .collect();
            let mut merged = Vec::new();
            for h in handles {
                merged.extend(h.join().unwrap());
            }
            merged
        })
    } else {
        let mut merged = Vec::new();
        for &r in &radii {
            merged.extend(scan_radius(r, &a));
        }
        merged
    };
    all.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.radius.total_cmp(&b.radius))
            .then_with(|| a.x.total_cmp(&b.x))
            .then_with(|| a.y.total_cmp(&b.y))
    });
    let mut out = vec![];
    for d in all {
        if out.iter().all(|p: &Disc| {
            (p.x - d.x).hypot(p.y - d.y) > 0.54 * (d.radius + p.radius)
                || p.radius.max(d.radius) > 1.45 * p.radius.min(d.radius)
        }) {
            out.push(d)
        }
        if out.len() == 64 {
            break;
        }
    }
    out
}
/// Saturation or an intense positive excursion, independent of hue.
/// Components of a single pixel are not sufficient evidence.
pub fn islands(im: &RgbImage) -> Vec<Patch> {
    let (w, h) = (im.width() as usize, im.height() as usize);
    if w.min(h) < 3 || w.max(h) > 512 {
        return vec![];
    }
    let mut mask = vec![0u8; w * h];
    // Remove the prevailing chromatic cast without assuming a fixed hue.
    let mut cast = [0usize; 3];
    for px in im.pixels() {
        let c = px.0;
        let high = *c.iter().max().unwrap();
        if high - c.iter().min().unwrap() >= 18 {
            cast[c.iter().position(|v| *v == high).unwrap()] += 1;
        }
    }
    let common = (0..3).max_by_key(|&i| cast[i]).unwrap();
    let dominant = cast[common] * 4 > 3 * cast.iter().sum::<usize>();
    for (p, v) in im.pixels().zip(&mut mask) {
        let lo = *p.0.iter().min().unwrap();
        let hi = *p.0.iter().max().unwrap();
        *v = if hi >= 100 && hi - lo >= 18 && (!dominant || p[common] != hi) {
            1
        } else if lo >= 180 {
            2
        } else {
            0
        };
    }
    let mut out = vec![];
    for i in 0..w * h {
        let kind = mask[i];
        if kind == 0 {
            continue;
        }
        let mut work = vec![i];
        mask[i] = 0;
        let (mut rect, mut count, mut sums) = ([w, h, 0, 0], 0, [0usize; 3]);
        while let Some(j) = work.pop() {
            let (x, y) = (j % w, j / w);
            rect = [
                x.min(rect[0]),
                y.min(rect[1]),
                (x + 1).max(rect[2]),
                (y + 1).max(rect[3]),
            ];
            count += 1;
            for (s, c) in sums.iter_mut().zip(&im.as_raw()[3 * j..3 * j + 3]) {
                *s += *c as usize
            }
            for n in [j.wrapping_sub(1), j + 1, j.wrapping_sub(w), j + w] {
                if n < mask.len() && mask[n] == kind && (n % w).abs_diff(x) <= 1 {
                    mask[n] = 0;
                    work.push(n)
                }
            }
        }
        if count >= 3
            && count < w * h / 12
            && count * 4 >= (rect[2] - rect[0]) * (rect[3] - rect[1])
        {
            out.push(Patch {
                rect,
                count,
                rgb: sums.map(|q| (q / count) as u8),
            })
        }
    }
    out.sort_by_key(|p| std::cmp::Reverse(p.count));
    out.truncate(48);
    out
}

impl Patch {
    pub fn x(&self) -> f64 {
        (self.rect[0] + self.rect[2]) as f64 * 0.5
    }
    pub fn y(&self) -> f64 {
        (self.rect[1] + self.rect[3]) as f64 * 0.5
    }
    pub fn w(&self) -> f64 {
        (self.rect[2] - self.rect[0]) as f64
    }
    pub fn h(&self) -> f64 {
        (self.rect[3] - self.rect[1]) as f64
    }
    fn chroma(&self) -> i32 {
        (*self.rgb.iter().max().unwrap() - *self.rgb.iter().min().unwrap()) as i32
    }
    // Cosine between the two chromaticity vectors in the opponent plane.
    pub fn affinity(&self, other: &Self) -> f64 {
        let chrom = |p: &Patch| {
            let [r, g, b] = p.rgb.map(f64::from);
            (r - g, (r + g - 2. * b) / 3f64.sqrt())
        };
        let (x, y) = chrom(self);
        let (u, v) = chrom(other);
        (x * u + y * v) / (x.hypot(y) * u.hypot(v)).max(1.)
    }
}
#[derive(Debug, Clone)]
pub struct View {
    pub discs: Vec<Disc>,
    pub patches: Vec<Patch>,
    pub time: u64,
    light: Vec<i32>,
    w: usize,
    h: usize,
}
impl View {
    pub fn new(im: &RgbImage, time: u64) -> Self {
        let gray = image::imageops::grayscale(im);
        Self {
            discs: contacts(&gray),
            patches: islands(im),
            time,
            light: smooth(&gray),
            w: im.width() as usize,
            h: im.height() as usize,
        }
    }
    fn at(&self, x: f64, y: f64) -> f64 {
        self.light[y.round().clamp(0., self.h as f64 - 1.) as usize * self.w
            + x.round().clamp(0., self.w as f64 - 1.) as usize] as f64
    }
    fn colored(&self) -> impl Iterator<Item = &Patch> {
        self.patches.iter().filter(|p| {
            p.chroma() >= 16
                && p.w() >= p.h()
                && p.count >= (self.w * self.h / 4800).max(10)
                && p.count < self.w * self.h / 22
        })
    }
    // Find a row of similarly scaled circles under a broad, continuous mass.
    // Grow a run from the colored endpoint. Keep only the nearest coherent row.
    pub fn train(&self, p: &Patch, sign: f64) -> Option<(f64, Vec<Disc>)> {
        let mut best = None;
        for d in &self.discs {
            let r = d.radius;
            let u = (p.x() - d.x) * sign / r;
            let v = (d.y - p.y()) / r;
            if !(0.55..3.6).contains(&u)
                || !(0.58..1.8).contains(&v)
                || p.h() > 1.25 * r
                || p.w() < r * 0.40
                || p.w() > r * 2.6
            {
                continue;
            }
            let mut run = vec![*d];
            loop {
                let prev = run.last().unwrap();
                let next = self
                    .discs
                    .iter()
                    .filter(|n| {
                        let spacing = (prev.x - n.x) * sign / r;
                        (1.58..2.85).contains(&spacing)
                            && (n.radius - r).abs() < r * 0.32
                            && (n.y - d.y).abs() < r * 0.35
                    })
                    .max_by(|a, b| a.score.total_cmp(&b.score));
                if let Some(n) = next {
                    run.push(*n)
                } else {
                    break;
                }
            }
            if run.len() < 2 {
                continue;
            }
            let field = |v: f64| {
                run.iter().map(|q| self.at(q.x, q.y + v * r)).sum::<f64>() / run.len() as f64
            };
            let delta = field(1.25) - field(-2.);
            if delta < 14. || field(1.25) - field(0.) < 7. {
                continue;
            }
            let q = run.iter().map(|p| p.score).sum::<f64>() * r.sqrt() * (delta / 45.).min(1.);
            if best.as_ref().is_none_or(|(s, _)| q > *s) {
                best = Some((q, run))
            }
        }
        best
    }
    pub fn single(&self, p: &Patch) -> Option<Disc> {
        self.discs
            .iter()
            .filter(|d| {
                let dx = (d.x - p.x()).abs();
                let dy = d.y - p.y();
                dx <= p.w() * 1.0
                    && d.radius > p.h() * 0.48
                    && d.radius <= p.h() * 1.55
                    && dy >= d.radius * 1.68
                    && dy <= d.radius * 4.9
                    && self.at(d.x, d.y + d.radius * 1.35) > self.at(d.x, d.y) + 7.
            })
            .max_by(|a, b| {
                let q = |d: &Disc| d.score / (1. + (d.x - p.x()).abs() / p.w() * 0.4);
                q(a).total_cmp(&q(b))
            })
            .copied()
    }
    pub fn twins(&self, p: &Patch, sign: f64) -> Option<[Patch; 2]> {
        let mut best = None;
        for a in &self.patches {
            if a.rgb.iter().min().unwrap() < &175
                || a.count < 3
                || a.w() > p.w() * 0.48
                || a.h() > p.h() * 0.8
                || a.y() < p.y()
                || a.y() > p.y() + p.h() * 2.3
            {
                continue;
            }
            for b in &self.patches {
                let gap = (b.x() - a.x()) * sign;
                if b.rgb.iter().min().unwrap() < &175
                    || b.h() > p.h()
                    || b.w() > p.w() * 0.48
                    || (b.y() - a.y()).abs() > 0.24 * p.h()
                    || (p.x() - b.x()) * sign < 0.2 * p.w()
                    || (p.x() - a.x()) * sign > 3.5 * p.w()
                    || gap < 0.32 * p.w()
                    || gap > 2. * p.w()
                {
                    continue;
                }
                let q = a.count.min(b.count) as f64 / (1. + (a.y() - b.y()).abs());
                if best.as_ref().is_none_or(|(s, _)| q > *s) {
                    best = Some((q, [*a, *b]))
                }
            }
        }
        best.map(|(_, v)| v)
    }
}

use crate::{propose::Answer, series::Evidence};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Track {
    pub time_ms: u64,
    pub field: Option<Patch>,
    pub end: Option<Patch>,
    pub pair: Option<[Patch; 2]>,
    pub isolated: Option<Disc>,
    pub repeated: Vec<Disc>,
    pub ridge: Option<f64>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assembly {
    pub size: [u32; 2],
    pub orientation: i8,
    pub tracks: Vec<Track>,
    /// Dimensions relative to median circular radius. No distance calibration.
    pub span: f64,
    pub depth: f64,
    pub levels: [f64; 3],
    pub breaks: [f64; 2],
    pub stations: Vec<f64>,
    pub band: f64,
    pub separation: f64,
    pub field_color: [u8; 3],
    pub end_color: [u8; 3],
    pub animate: bool,
}
#[derive(Debug, Serialize)]
pub struct Offer {
    pub hypotheses: Vec<Evidence>,
    pub questions: BTreeMap<String, String>,
    pub assembly: Assembly,
}
impl Offer {
    pub fn resolve(&self, answers: &BTreeMap<String, Answer>) -> Result<Assembly> {
        ensure!(
            answers.keys().eq(self.questions.keys()),
            "answer exactly the offered decisions"
        );
        for (key, v) in answers {
            ensure!(
                *v == Answer::Yes || (key == "rotation" && *v == Answer::No),
                "unresolved structural choice {key}. Retain a proxy or supply another view"
            );
        }
        let mut a = self.assembly.clone();
        a.animate = answers.get("rotation") == Some(&Answer::Yes);
        a.validate()?;
        Ok(a)
    }
}
impl Assembly {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.orientation.abs_diff(0) == 1 && self.size.iter().all(|s| (64..=1024).contains(s)),
            "bad view"
        );
        ensure!(
            (3..=64).contains(&self.tracks.len())
                && self.tracks.windows(2).all(|t| t[0].time_ms < t[1].time_ms),
            "invalid capture time"
        );
        ensure!(
            (3..=12).contains(&self.stations.len())
                && self.stations[0] > 1.
                && self.stations.windows(2).all(|p| p[1] - p[0] > 2.)
                && self.stations.last().unwrap() + 1. < self.span
                && self.span <= 80.,
            "insufficient clearance or conflicting contacts"
        );
        ensure!(
            (2.2..=16.).contains(&self.depth)
                && self.breaks[0] > 0.6
                && self.breaks[1] > self.breaks[0] + 1.
                && self.span > self.breaks[1] + 1.
                && self.levels.iter().all(|h| *h > 2.3 && *h < 20.)
                && self.band > 0.25
                && self.band < self.levels[1] - 2.,
            "conflicting region heights"
        );
        ensure!(
            self.separation.is_finite()
                && self.separation > 0.
                && self.tracks.iter().all(|t| t.repeated.len() <= 12),
            "invalid track or separation"
        );
        for t in &self.tracks {
            let [w, h] = self.size;
            ensure!(
                t.repeated.is_empty() || t.repeated.len() + 1 == self.stations.len(),
                "inconsistent support counts"
            );
            for d in t.repeated.iter().chain(&t.isolated) {
                ensure!(
                    (0.0..w as f64).contains(&d.x)
                        && (0.0..h as f64).contains(&d.y)
                        && (1.0..=64.).contains(&d.radius)
                        && d.score.is_finite(),
                    "invalid contact"
                );
            }
            for p in t.field.iter().chain(&t.end).chain(t.pair.iter().flatten()) {
                let [x, y, r, b] = p.rect;
                ensure!(
                    r <= w as usize
                        && b <= h as usize
                        && r > x
                        && b > y
                        && (3..=(r - x) * (b - y)).contains(&p.count),
                    "invalid image support"
                );
            }
        }
        Ok(())
    }
}
fn median(iter: impl Iterator<Item = f64>) -> Result<f64> {
    let mut v: Vec<_> = iter.filter(|v| v.is_finite()).collect();
    ensure!(!v.is_empty(), "missing measurements");
    v.sort_by(f64::total_cmp);
    Ok((v[(v.len() - 1) / 2] + v[v.len() / 2]) * 0.5)
}
fn round(v: f64) -> f64 {
    (v * 1000.).round() / 1000.
}
impl View {
    fn ridge(&self, row: &[Disc]) -> Option<f64> {
        let right = *row.first()?;
        let r = right.radius;
        let left = row.last()?;
        let y0 = (right.y - r * 7.).max(2.) as usize;
        let y1 = (right.y - r * 2.).max(2.) as usize;
        let mut best = 0f64;
        let mut top = None;
        for y in y0..y1 {
            let s = (0..=12)
                .map(|i| {
                    let x = left.x + (right.x - left.x) * i as f64 / 12.;
                    (self.at(x, y as f64 - 2.) - self.at(x, y as f64 + 2.)).clamp(-24., 35.)
                })
                .sum::<f64>();
            if s > best.max(12. * 5.) {
                best = s;
                top = Some(y as f64);
            }
        }
        top
    }
}
/// Two distinct surface tracks, seen together at least once. Link an
/// isolated circular contact and a repeated set in complementary views.
pub fn analyze(views: &[View], relative: bool) -> Result<Offer> {
    ensure!(
        (5..=64).contains(&views.len()),
        "need at least five aligned samples of a rigid pass"
    );
    ensure!(
        views.iter().all(|v| v.w == views[0].w
            && v.h == views[0].h
            && v.w.max(v.h) <= 512
            && v.w.min(v.h) >= 64),
        "use consistent working views of 64..512px"
    );
    ensure!(
        views.windows(2).all(|p| p[0].time < p[1].time),
        "ordered capture timestamps required"
    );
    let mut groups = vec![];
    for sign in [1., -1.] {
        for (i, v) in views.iter().enumerate() {
            for p in v.colored() {
                if let Some((q, run)) = v.train(p, sign) {
                    groups.push((i, *p, sign, q, run));
                }
            }
        }
    }
    let support = |p: &Patch, s: f64, n: usize| {
        groups
            .iter()
            .filter(|(_, b, d, _, run)| *d == s && b.affinity(p) > 0.65 && run.len() == n)
            .map(|t| t.3)
            .sum::<f64>()
    };
    let (_, ep, dir, _, rep) = groups
        .iter()
        .max_by(|a, b| support(&a.1, a.2, a.4.len()).total_cmp(&support(&b.1, b.2, b.4.len())))
        .context("no supported circular repeat")?;
    let sign = *dir;
    let mut arrivals = vec![];
    for (i, v) in views.iter().enumerate() {
        for p in v.colored() {
            if p.affinity(ep) > 0.94 || p.count < 20 || p.w() < 1.18 * p.h() {
                continue;
            }
            if let (Some(d), Some(pair)) = (v.single(p), v.twins(p, sign)) {
                if d.y <= pair[1].y() || (d.x - pair[1].x()) * sign < d.radius {
                    continue;
                }
                arrivals.push((i, *p, d, pair));
            }
        }
    }
    let score = |p: &Patch| {
        arrivals
            .iter()
            .filter(|a| a.1.affinity(p) > 0.88)
            .map(|a| a.1.count)
            .sum::<usize>()
    };
    let (_, anchor, ..) = arrivals
        .iter()
        .max_by_key(|a| (score(&a.1), a.1.count))
        .context("no second face with paired features")?;
    let fronts = arrivals
        .iter()
        .filter(|a| a.1.affinity(anchor) > 0.88)
        .collect::<Vec<_>>();
    let mut tracks = vec![];
    for (i, v) in views.iter().enumerate() {
        let near = fronts.iter().find(|p| p.0 == i);
        let field = near
            .map(|a| a.1)
            .or_else(|| v.colored().find(|p| p.affinity(anchor) > 0.92).copied());
        let end = v
            .colored()
            .filter(|p| {
                p.affinity(ep) > 0.65
                    && p.w() >= p.h()
                    && field.is_none_or(|a| {
                        (p.x() - a.x()) * sign > a.w()
                            && p.y() > a.y() + a.h() * 0.5
                            && (p.x() - a.x()).abs() < a.w() * 3.6
                    })
            })
            .max_by_key(|p| p.count)
            .copied();
        let isolated = near
            .map(|a| a.2)
            .or_else(|| field.and_then(|p| v.single(&p)));
        let repeated = groups
            .iter()
            .filter(|(k, p, s, _, run)| {
                *k == i && *s == sign && p.affinity(ep) > 0.65 && run.len() == rep.len()
            })
            .max_by(|a, b| a.3.total_cmp(&b.3))
            .map(|a| a.4.clone())
            .unwrap_or_default();
        let ridge = v.ridge(&repeated);
        tracks.push(Track {
            time_ms: v.time,
            field,
            end,
            pair: near.map(|a| a.3),
            isolated,
            repeated,
            ridge,
        });
    }
    let repeated: Vec<_> = tracks
        .iter()
        .filter(|t| !t.repeated.is_empty() && t.end.is_some())
        .collect();
    ensure!(
        fronts.len() >= 2 && repeated.len() >= 2,
        "stationary or unsupported bearing groups"
    );
    // Both tracks must drift coherently across the image. Points may be
    // lost in the crossover, so allow gaps but no direction reversal.
    let progress = |v: Vec<f64>| {
        (v[v.len() - 1] - v[0])
            / v.windows(2)
                .map(|p| (p[1] - p[0]).abs())
                .sum::<f64>()
                .max(1.)
    };
    let lead = progress(fronts.iter().map(|a| a.2.x).collect());
    let follow = progress(repeated.iter().map(|t| t.repeated[0].x).collect());
    ensure!(
        lead * follow >= 0.5,
        "inconsistent movement of support tracks"
    );
    let travel = |v: Vec<f64>| {
        v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - v.iter().copied().fold(f64::INFINITY, f64::min)
    };
    ensure!(
        travel(fronts.iter().map(|a| a.2.x).collect()) > anchor.w() * 0.6
            && travel(repeated.iter().map(|t| t.repeated[0].x).collect()) > ep.w(),
        "insufficient parallax or feature travel"
    );
    // Local pixel-to-radius ratios avoid assuming a single scale on a pass.
    let front_run = median(
        fronts
            .iter()
            .map(|a| (a.2.x - a.3[1].x()).abs() / a.2.radius),
    )?;
    let band = median(fronts.iter().map(|a| a.1.h() / a.2.radius))?;
    let mut skew = vec![];
    for t in &tracks {
        if let (Some(d), Some(f), Some(endpoint)) = (t.isolated, t.field, t.end) {
            let offset = (endpoint.x() - d.x) * sign / d.radius;
            if offset > 2. && f.w() > d.radius && (d.x - f.x()).abs() < f.w() {
                skew.push(offset);
            }
        }
    }
    ensure!(
        skew.len() >= 2,
        "insufficient views tying both regions together"
    );
    let separation = median(
        fronts
            .iter()
            .map(|a| (a.3[1].x() - a.3[0].x()).abs() / a.2.radius),
    )?;
    let mut across = vec![];
    for a in &fronts {
        let d = a.2;
        if let Some(far) = views[a.0]
            .discs
            .iter()
            .filter(|p| {
                let dist = (d.x - p.x) * sign / d.radius;
                (p.y - d.y).abs() < d.radius * 0.6
                    && (p.radius - d.radius).abs() < d.radius * 0.4
                    && dist > 1.5
                    && dist < 8.
            })
            .max_by(|p, q| p.score.total_cmp(&q.score))
        {
            across.push((d.x - far.x).abs() / d.radius);
        }
    }
    let depth = median(across.into_iter())?;
    // Opposed projections of the crosswise and longitudinal axes. This
    // corrects moderate foreshortening but cannot recover absolute depth.
    let cosine = (1. - (separation / depth).powi(2)).max(0.35).sqrt();
    let front = front_run / cosine;
    let span = front + median(skew.into_iter())? / cosine;
    let step = median(repeated.iter().map(|t| {
        let r = t.repeated[0];
        (r.x - t.repeated.last().unwrap().x).abs() / (t.repeated.len() - 1) as f64 / r.radius
    }))?;
    // Touching projected circles need a small running clearance.
    let pitch = step.max(2.08);
    let overhang = median(repeated.iter().map(|t| {
        let d = t.repeated[0];
        (t.end.unwrap().x() - d.x).abs() / d.radius
    }))?;
    let mut stations = vec![round(front)];
    for j in (0..rep.len()).rev() {
        stations.push(round(span - overhang - j as f64 * pitch))
    }
    let height = median(
        fronts
            .iter()
            .map(|a| 1. + (a.2.y - a.1.rect[1] as f64) / a.2.radius),
    )?;
    let low = median(
        fronts
            .iter()
            .map(|a| 1. + (a.2.y - a.3[1].y()) / a.2.radius),
    )?;
    let rear = median(repeated.iter().filter_map(|t| {
        t.ridge
            .map(|y| 1. + (t.repeated[0].y - y) / t.repeated[0].radius)
    }))?;
    // Independent radii on the near and far ends can disagree by several
    // pixels. In crossover views we see both upper edges simultaneously.
    // Fit the two heights to their shared signed difference with equal
    // weights, keeping their mean. This preserves a step of either sign.
    let shared = tracks.iter().filter_map(|t| {
        let p = t.field?;
        let r = t.repeated.first()?;
        let ridge = t.ridge?;
        if p.rect[0] == 0 || p.rect[2] == views[0].w || (r.x - p.x()) * sign < 0.5 * p.w() {
            return None;
        }
        Some((p.rect[1] as f64 - ridge) / r.radius)
    });
    let (height, low, band, rear) = if let Ok(delta) = median(shared) {
        let joint = (height + rear - delta) * 0.5;
        let gain = (joint - 1.) / (height - 1.);
        ensure!(
            (0.75..=1.25).contains(&gain)
                && (0.75..=1.25).contains(&((joint + delta - 1.) / (rear - 1.))),
            "conflicting cross-view profile heights"
        );
        (joint, 1. + (low - 1.) * gain, band * gain, joint + delta)
    } else {
        (height, low, band, rear)
    };
    // Foreshortening hides one edge of the panel on approach. Weight its
    // center by actual pixel support, while keeping the more robust median
    // of normalized spans (the frontal and side spans can blend).
    let mass = fronts.iter().map(|a| a.1.count as f64).sum::<f64>();
    let center = fronts
        .iter()
        .map(|a| (a.1.x() - a.2.x) * sign / a.2.radius * a.1.count as f64)
        .sum::<f64>()
        / mass
        / cosine
        + front;
    let aperture = median(fronts.iter().map(|a| a.1.w() / a.2.radius))? / cosine;
    let breaks = [center - aperture * 0.5, center + aperture * 0.5].map(round);
    let assembly = Assembly {
        orientation: sign as i8,
        size: [views[0].w as u32, views[0].h as u32],
        tracks: tracks.clone(),
        stations,
        span: round(span),
        depth: round(depth),
        levels: [low + 0.35 * band, height + 0.35 * band, rear].map(round),
        band: round(band),
        breaks,
        separation: round(separation),
        field_color: anchor.rgb,
        end_color: ep.rgb,
        animate: false,
    };
    assembly.validate()?;
    let mut questions = BTreeMap::from([
        (
            "volumes".into(),
            "Preserve the height changes and the contrasting upper panel as separate solids?"
                .into(),
        ),
        (
            "supports".into(),
            format!(
                "Keep {} longitudinal support positions including the repeated contacts?",
                rep.len() + 1
            ),
        ),
        (
            "mirror".into(),
            "Infer a matching row on the hidden side and retain relative depth?".into(),
        ),
        (
            "rotation".into(),
            "Include a demonstrative rotation about each shared axis?".into(),
        ),
    ]);
    if relative {
        questions.insert(
            "relative".into(),
            "Keep the overall span relative without a metric anchor?".into(),
        );
    }
    let n = tracks
        .iter()
        .filter(|t| t.pair.is_some() || !t.repeated.is_empty())
        .count();
    let hypotheses = vec![
        Evidence::new(
            "rolling_assembly",
            n as f64 / views.len() as f64,
            "Isolated and repeated contacts co-move with distinct surface features",
        ),
        Evidence::new(
            "fixed_supports",
            1. / (1. + travel(repeated.iter().map(|t| t.repeated[0].x).collect()) / rep[0].radius),
            "Constant positions compared with the measured displacement",
        ),
    ];
    Ok(Offer {
        hypotheses,
        questions,
        assembly,
    })
}
