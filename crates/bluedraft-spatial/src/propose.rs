mod sense;
pub mod shape;
mod trace;
use super::marks::{Mark, MarkKind};
use anyhow::{ensure, Result};
use glam::DVec2 as P;
use image::{GrayImage, RgbImage};
use sense::{Field, Repeat, Rib};
use serde::{Deserialize, Serialize};
use trace::Strip;

struct Fit {
    field: Field,
    left: Rib,
    right: Rib,
    center: P,
    transpose: bool,
    pair: Strip,
    score: f64,
    inverse: bool,
}
fn swap(p: P, transpose: bool) -> P {
    if transpose {
        P::new(p.y, p.x)
    } else {
        p
    }
}
fn select(im: &GrayImage, seed: &Repeat) -> Option<Fit> {
    let mut best = None;
    for transpose in [false, true] {
        let center = swap(seed.center, transpose);
        for inverse in [false, true] {
            let field = Field::new(im, transpose, inverse);
            let mut ribs = field.ribs();
            ribs.sort_by_key(|r| r.x);
            let mut fits = vec![];
            for (i, a) in ribs.iter().enumerate() {
                for b in &ribs[i + 1..] {
                    let overlap = a.hi.min(b.hi).saturating_sub(a.lo.max(b.lo)) as f64;
                    let widest = (a.hi - a.lo).max(b.hi - b.lo) as f64;
                    let span = (b.x - a.x) as f64;
                    if overlap < 0.56 * widest || span < 0.37 * widest || span > 7. * widest {
                        continue;
                    }
                    let dy = (center.y - (a.hi.max(b.hi) as f64))
                        .max((a.lo.min(b.lo) as f64) - center.y)
                        .max(0.);
                    let dx = (center.x - b.x as f64).max(a.x as f64 - center.x).max(0.);
                    if dy > seed.radius || dx > widest * 2. {
                        continue;
                    }
                    let coarse = a.score.min(b.score) * overlap / widest / (1. + dx / widest * 0.3);
                    fits.push((coarse, a, b))
                }
            }
            fits.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut found = None;
            for (coarse, a, b) in fits.into_iter().take(6) {
                let Some(pair) = field.strip(a, b) else {
                    continue;
                };
                let score = coarse * pair.quality;
                if best.as_ref().is_none_or(|f: &Fit| score > f.score)
                    && found.as_ref().is_none_or(|(prev, _, _, _)| score > *prev)
                {
                    found = Some((score, a.clone(), b.clone(), pair))
                }
            }
            if let Some((score, left, right, pair)) = found {
                best = Some(Fit {
                    field,
                    left,
                    right,
                    center,
                    transpose,
                    pair,
                    score,
                    inverse,
                });
            }
        }
    }
    best
}
mod island;
use crate::interpret::Interpretation;
use std::collections::BTreeMap;
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Answer {
    Yes,
    No,
    Unknown,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub projection: Option<crate::series::Motion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assembly: Option<crate::rolling::Assembly>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<shape::ShapeProfile>,
    pub method: String,
    pub proposal_id: String,
    pub image_digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_digest: Option<String>,
    pub shape_digest: String,
    pub answers: BTreeMap<String, Answer>,
}
#[derive(Debug, Serialize)]
pub struct OptionSet {
    pub questions: BTreeMap<String, String>,
    pub hypotheses: Vec<crate::series::Evidence>,
    pub crossing_support: [f64; 2],
    pub seed_px: [f64; 2],
    pub repeating_windows: usize,
    pub autocorrelation: f64,
    pub pitch_px: f64,
    pub support_score: f64,
    pub transverse: bool,
    pub dark_ridges: bool,
    pub supported: Vec<Mark>,
    pub inferred_fill: Vec<Mark>,
    pub inferred_cut: Vec<Mark>,
    pub island: Vec<Mark>,
    pub inferred_tips: Vec<Mark>,
}
impl OptionSet {
    pub fn resolve(&self, answers: &BTreeMap<String, Answer>) -> Result<Vec<Mark>> {
        use Answer::*;
        ensure!(
            answers.keys().eq(self.questions.keys()),
            "answer only the current decision IDs, once each"
        );
        for id in ["relative", "split", "damage"] {
            ensure!(
                answers.get(id) != Some(&Unknown),
                "unresolved structural decision {id}. Keep a proxy or collect more evidence"
            );
        }
        ensure!(
            answers.get("relative") != Some(&No),
            "supply a width to ground metric scale"
        );
        let mut out = self.supported.clone();
        if answers.get("repeat") == Some(&Yes) {
            out.extend(self.inferred_fill.clone())
        }
        if answers.get("split") == Some(&Yes) {
            out.extend(self.inferred_cut.clone())
        }
        if ["split", "repeat", "damage"]
            .iter()
            .all(|id| answers.get(*id) == Some(&Yes))
        {
            out.extend(self.inferred_tips.clone())
        }
        if answers.get("plate") == Some(&Yes) {
            out.extend(self.island.clone())
        }
        Ok(out)
    }
}
fn round(x: f64) -> f64 {
    (x * 1000.).round() / 1000.
}
fn to_point(p: P) -> [f64; 2] {
    [round(p.x), round(p.y)]
}
impl Fit {
    fn mark(&self, kind: MarkKind, pts: &[P], width: f64) -> Mark {
        let points_px = pts
            .iter()
            .map(|&p| to_point(swap(p, self.transpose)))
            .collect();
        Mark {
            kind,
            points_px,
            radius_px: (!matches!(kind, MarkKind::Lattice | MarkKind::Unknown))
                .then_some(round(width)),
            pitch_px: (kind == MarkKind::Lattice).then_some(round(width)),
        }
    }
    fn shapes(
        &self,
        seed: &Repeat,
        gray: &GrayImage,
        im: &RgbImage,
        r: &Interpretation,
    ) -> Result<OptionSet> {
        use MarkKind::*;
        let mut questions = BTreeMap::new();
        for c in &r.claims {
            if !c.blocking {
                continue;
            }
            match c.id.as_str() {
                "scale" => {
                    questions.insert(
                        "relative".to_owned(),
                        "Use relative scale for this uncalibrated view?".into(),
                    );
                }
                "condition" => {
                    questions.insert(
                        "damage".to_owned(),
                        "Preserve the irregular profile as damage?".into(),
                    );
                }
                _ => anyhow::bail!("review the {} claim first", c.id),
            }
        }
        let (a, b) = (&self.left, &self.right);
        let x0 = a.x as f64;
        let x1 = b.x as f64;
        let u = self.field.unit as f64;
        let pitch = seed.pitch.clamp(u * 3., u * 18.);
        let radius = (pitch * 0.20).clamp(0.7 * u, 1.25 * u);
        let mark = |kind, pts: &[P], w| self.mark(kind, pts, w);
        let mut supported = vec![];
        let mut island = vec![];
        let mut inferred_fill = vec![];
        let mut inferred_cut = vec![];
        let pair = &self.pair;
        let mut face = pair.top.clone();
        face.extend(pair.bottom.iter().rev());
        for path in [&pair.top, &pair.bottom] {
            supported.push(mark(Edge, path, radius))
        }
        let mut bounds = (
            P::new(x0, a.lo.min(b.lo) as f64),
            P::new(x1, a.hi.max(b.hi) as f64),
        );
        let primary = self.center.x >= x0 && self.center.x <= x1;
        let exterior_left = self.center.x < x0;
        for (left, rib) in [(true, a), (false, b)] {
            let x = rib.x as f64;
            let y0 = rib.lo as f64;
            let y1 = rib.hi as f64;
            if primary || exterior_left != left {
                supported.push(mark(Edge, &[P::new(x, y0), P::new(x, y1)], radius));
                // A transverse end fitting needs returns on BOTH sides of
                // the axial ridge. An isolated tip has no implied foot.
                let reach = 5 * self.field.unit;
                for end in [rib.lo, rib.hi] {
                    if let Some((y, l, h, q)) = self.field.transverse(
                        rib.x.saturating_sub(reach),
                        (rib.x + reach).min(self.field.w - 1),
                        end,
                        2 * self.field.unit,
                    ) {
                        let wing = 3 * self.field.unit;
                        if q > 7. && l + wing <= rib.x && h >= rib.x + wing {
                            supported.push(mark(
                                Edge,
                                &[P::new(l as f64, y as f64), P::new(h as f64, y as f64)],
                                radius,
                            ));
                        }
                    }
                }
                continue;
            }
            // Recover a continuation only where two parallel, separated
            // ridges bracket the repeat seed. The far side is unsupported.
            let dir = if left { -1. } else { 1. };
            let end = (self.center.x + dir * 3. * seed.radius).clamp(0., self.field.w as f64 - 1.)
                as usize;
            let scan = |y| {
                self.field
                    .transverse(end.min(rib.x), end.max(rib.x), y, (rib.hi - rib.lo) / 5)
            };
            let upper = scan(rib.lo);
            let lower = scan(rib.hi);
            let (Some((yt, l1, r1, s1)), Some((yb, l2, r2, s2))) = (upper, lower) else {
                anyhow::bail!("missing paired transverse support")
            };
            ensure!(
                s1.min(s2) > 2.5 && yb > yt + 6 * self.field.unit,
                "insufficient boundary support"
            );
            let limit = if left { l1.min(l2) } else { r1.max(r2) } as f64;
            let far = if left {
                limit.min(seed.lo(self.transpose))
            } else {
                limit
                    .max(seed.hi(self.transpose))
                    .min(self.field.w as f64 - 1.)
            };
            let y0 = yt as f64;
            let y1 = yb as f64;
            let bevel = radius * 4.;
            ensure!(
                (far - x).abs() > 2.5 * bevel && y1 - y0 > 2.5 * bevel,
                "field too narrow"
            );
            let outline = [
                P::new(far, y0),
                P::new(x + dir * bevel, y0),
                P::new(x + dir * bevel * 0.3, y0 + bevel * 0.3),
                P::new(x, y0 + bevel),
                P::new(x, y1 - bevel),
                P::new(x + dir * bevel * 0.3, y1 - bevel * 0.3),
                P::new(x + dir * bevel, y1),
                P::new(far, y1),
            ];
            supported.push(mark(Edge, &outline, radius));
            supported.push(mark(Lattice, &outline, pitch));
            bounds = (P::new(far.min(x), y0), P::new(far.max(x), y1));
            let gap = (far + dir * radius * 1.6).clamp(0., self.field.w as f64 - 1.);
            let tail = (far + dir * seed.radius).clamp(0., self.field.w as f64 - 1.);
            if (gap - tail).abs() > u {
                supported.push(mark(
                    Unknown,
                    &[
                        P::new(gap, y0),
                        P::new(gap, y1),
                        P::new(tail, y1),
                        P::new(tail, y0),
                    ],
                    0.,
                ));
            }
        }
        if let Some(rect) = island::find(
            im,
            swap(bounds.0, self.transpose),
            swap(bounds.1, self.transpose),
        ) {
            let m = Mark {
                kind: Plate,
                points_px: rect.map(to_point).to_vec(),
                radius_px: Some(round(radius * 0.4)),
                pitch_px: None,
            };
            island.push(m);
            questions.insert(
                "plate".to_owned(),
                "Include the contrasting rectangular insert?".into(),
            );
        }
        if primary {
            supported.push(mark(Lattice, &face, pitch));
        } else {
            inferred_fill.push(mark(Lattice, &face, pitch));
            questions.insert(
                "repeat".to_owned(),
                "Carry the nearby repeat into the low-contrast field?".into(),
            );
        }
        self.discontinuities(
            &mut supported,
            &mut inferred_cut,
            exterior_left,
            primary,
            pitch,
            radius,
        )?;
        if !inferred_cut.is_empty() {
            questions.insert(
                "split".to_owned(),
                "Keep the narrowed junction physically separated?".into(),
            );
        }
        let mut inferred_tips = vec![];
        if let Some(cut) = inferred_cut.first().filter(|_| !inferred_fill.is_empty()) {
            let size = [im.width(), im.height()];
            let mut exclusions: Vec<_> = supported
                .iter()
                .filter(|m| matches!(m.kind, KeepOpen | Unknown))
                .cloned()
                .collect();
            exclusions.push(cut.clone());
            for tip in fray(&inferred_fill, cut, size)? {
                exclusions.push(tip.clone());
                let checked = crate::marks::fit(&exclusions, size)?;
                // Do not leave an unsupported island on the far side of a cut.
                if checked.split_count == 0 {
                    inferred_tips.push(tip)
                }
                exclusions.pop();
            }
        }
        use crate::series::Evidence;
        let crossing_support = sense::crossings(gray, seed).map(round);
        let strength = (crossing_support[0].min(crossing_support[1]) * 4.).min(1.);
        let hypotheses = vec![
            Evidence::new(
                "crossing_strands",
                strength,
                "Both diagonal gradient families must continue through a periodic field",
            ),
            Evidence::new(
                "surface_marking",
                1. - strength,
                "Repetition without sustained diagonal support",
            ),
        ];
        Ok(OptionSet {
            hypotheses,
            crossing_support,
            inferred_tips,
            questions,
            seed_px: to_point(seed.center),
            repeating_windows: seed.windows,
            autocorrelation: round(seed.score),
            pitch_px: round(pitch),
            support_score: round(pair.quality),
            transverse: self.transpose,
            dark_ridges: self.inverse,
            supported,
            inferred_fill,
            inferred_cut,
            island,
        })
    }

    // Protect negative space above/below a recessed boundary. A local
    // contraction alone is not a fracture. Expose separation as an alternative.
    fn discontinuities(
        &self,
        base: &mut Vec<Mark>,
        cut: &mut Vec<Mark>,
        near_left: bool,
        primary: bool,
        pitch: f64,
        radius: f64,
    ) -> Result<()> {
        let (a, b) = (&self.left, &self.right);
        let pair = &self.pair;
        let (lo, hi) = (a.lo.max(b.lo) as f64, a.hi.min(b.hi) as f64);
        let (x0, x1) = (a.x as f64, b.x as f64);
        let top = pair.top.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        let bottom = pair
            .bottom
            .iter()
            .map(|p| p.y)
            .fold(f64::NEG_INFINITY, f64::max);
        for (outside, inner) in [(lo, top), (hi, bottom)] {
            let depth = (inner - outside).abs();
            if depth > pitch * 2.
                && ((outside == lo && inner > outside) || (outside == hi && inner < outside))
            {
                let r = depth * 0.29;
                let mid = (inner + outside) * 0.5;
                let pad = r + radius * 3.;
                if x1 - x0 > 2. * pad + radius {
                    base.push(self.mark(
                        MarkKind::KeepOpen,
                        &[P::new(x0 + pad, mid), P::new(x1 - pad, mid)],
                        r.min(64.),
                    ));
                }
            }
        }
        let extent = bottom - top;
        let at = |path: &[P]| {
            if near_left {
                path[0]
            } else {
                *path.last().unwrap()
            }
        };
        let low = at(&pair.top);
        let high = at(&pair.bottom);
        let throat = high.y - low.y;
        if primary
            || throat <= 0.
            || throat >= extent * 0.48
            || extent < 0.32 * pair.height
            || x1 - x0 < pitch * 6.
        {
            return Ok(());
        }
        // Use the tangent of the more displaced boundary for the prior.
        // Search for weak cross-sections around it, one sample per period.
        let tangent = |path: &[P]| {
            let q = if near_left {
                path[1]
            } else {
                path[path.len() - 2]
            };
            (q - at(path)).normalize_or_zero().y
        };
        let slope = tangent(&pair.top) + tangent(&pair.bottom);
        let dir = if near_left { 1. } else { -1. };
        let span = (x1 - x0).min(extent);
        let collar = throat.max(pitch * 2.).min(span * 0.4);
        let y0 = (top - pitch).max(0.);
        let y1 = (bottom + pitch).min(self.field.h as f64 - 1.);
        let count = (((y1 - y0) / pitch).ceil() as usize).clamp(3, 29);
        let mut trace = vec![];
        for i in 0..=count {
            let y = y0 + (y1 - y0) * (i as f64 / count as f64);
            let distance = (collar + (y - low.y) * slope * 0.5).clamp(1.7 * pitch, span * 0.56);
            let prior = low.x + dir * distance;
            let cost = |x: f64| {
                let col = x.round().clamp(x0, x1) as usize;
                let j = y.round() as usize * self.field.w + col;
                (self.field.vertical[j] + self.field.horizontal[j]) as f64
                    + 4. * ((x - prior) / pitch).powi(2)
            };
            let mut best = prior;
            for k in -4..=4 {
                let x = (prior + k as f64 * pitch / 8.).clamp(x0 + pitch, x1 - pitch);
                if cost(x) < cost(best) {
                    best = x
                }
            }
            trace.push(P::new(best, y))
        }
        cut.push(self.mark(MarkKind::KeepOpen, &trace, 0.42 * pitch));
        Ok(())
    }
}

/// Propose geometry without access to previous drawings, filenames or model outputs.
pub fn detect(im: &GrayImage, color: &RgbImage, r: &Interpretation) -> Result<OptionSet> {
    ensure!(
        im.dimensions() == color.dimensions() && im.width().max(im.height()) <= 1024,
        "mismatched working raster"
    );
    let seed = sense::repeat(im)
        .ok_or_else(|| anyhow::anyhow!("insufficient repeat evidence. Keep the view unresolved"))?;
    let crossing = sense::crossings(im, &seed);
    // A period is also compatible with a row of surface marks. Do not generate
    // physical strands unless both families and several cells are visible.
    ensure!(crossing[0].min(crossing[1])>=0.12 && seed.windows>=6,
        "insufficient continuous crossing evidence for a lattice. Keep the surface unresolved or supply a sequence");
    let f = select(im, &seed)
        .ok_or_else(|| anyhow::anyhow!("no supported boundary pair near the repeat"))?;
    let proposal = f.shapes(&seed, im, color, r)?;
    let all = proposal
        .questions
        .keys()
        .map(|key| (key.clone(), Answer::Yes))
        .collect();
    crate::marks::validate(&proposal.resolve(&all)?, [im.width(), im.height()])?;
    Ok(proposal)
}
// A broken patterned field can leave short unsupported ends. These are
// explicitly optional visual inference. Continue the fitted strands at
// their existing pitch, never span the protected corridor or an occlusion.
fn fray(marks: &[Mark], cut: &Mark, size: [u32; 2]) -> Result<Vec<Mark>> {
    let Some(surface) = marks.iter().rfind(|m| m.kind == MarkKind::Lattice) else {
        return Ok(vec![]);
    };
    let pitch = surface.pitch_px.unwrap_or_default();
    let path = cut.points();
    let axis = (*path.last().unwrap() - path[0]).normalize();
    let sections = crate::marks::fit(std::slice::from_ref(surface), size)?;
    let mut tips = vec![];
    let mut out = vec![];
    for run in sections.runs {
        for (origin, inside) in [(run.a, run.b), (run.b, run.a)] {
            let dp = origin - path[0];
            let side = axis.perp_dot(dp);
            let d = side.abs() / pitch;
            if !(1.1..=3.9).contains(&d) || origin.distance(inside) < pitch {
                continue;
            }
            let tangent = (origin - inside).normalize();
            let outward = axis * tangent.dot(axis).signum();
            let offset = axis.perp() * side.signum();
            if tangent.dot(outward) < 0.45 || tangent.dot(offset) > 0. {
                continue;
            }
            if tips.iter().any(|p: &P| p.distance(origin) < pitch * 0.78) {
                continue;
            }
            // Shift the free ends by the residual phase of each strand at
            // the tear. Similar positions remain stable under translation.
            let phase = (dp.dot(axis) / pitch * std::f64::consts::TAU).sin();
            let reach = pitch * (1.9 - (d / 4.).sqrt() + 0.36 * phase);
            let mid = origin + tangent * reach * (0.42 + phase * 0.12);
            let bend = mid + outward * reach * 0.36 + offset * reach * (0.16 - phase * 0.25);
            let end = bend + outward * reach * 0.34 + tangent * reach * (0.4 + phase * 0.22);
            let pts = [origin, mid, bend, end];
            if pts
                .iter()
                .any(|p| p.x < 0. || p.y < 0. || p.x >= size[0] as f64 || p.y >= size[1] as f64)
            {
                continue;
            }
            out.push(Mark {
                kind: MarkKind::Edge,
                points_px: pts.map(to_point).to_vec(),
                radius_px: Some(round(run.radius)),
                pitch_px: None,
            });
            tips.push(origin);
            if out.len() >= 8 {
                return Ok(out);
            }
        }
    }
    Ok(out)
}
