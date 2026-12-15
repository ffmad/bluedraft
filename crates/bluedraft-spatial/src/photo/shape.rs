//! Fit the observed projection first. A profile describes support along the view
//! axis. For one photograph the choice of cross section is always a hypothesis.
use super::*;

pub(super) struct Fit {
    pub rows: Vec<Option<[f32; 2]>>,
    pub planar: f32,
    pub roundness: f32,
    pub depth: f32,
    pub evidence: Value,
    pub registered: bool,
}

pub(super) fn solve(
    mask: &GrayImage,
    side: Option<&GrayImage>,
    depth: Option<&Field>,
    rows: usize,
) -> Result<Fit> {
    let [l, t, r, b] = volume::bounds(mask)?;
    let w = (r - l) as f32;
    let h = (b - t) as f32;
    let mut fill = 0f32;
    let mut regular = 0f32;
    for y in t..b {
        let mut left = r;
        let mut right = l;
        for x in l..r {
            if mask[(x, y)][0] >= 128 {
                fill += 1.;
                left = left.min(x);
                right = right.max(x + 1);
            }
        }
        if left < right && (right - left) as f32 > 0.91 * w {
            regular += 1.;
        }
    }
    let density = fill / (w * h);
    let slab = (((density - 0.8) / 0.14).clamp(0., 1.)
        * ((regular / h - 0.54) / 0.32).clamp(0., 1.))
    .sqrt();
    let learned = prior::predict(mask, depth.map(|f| (f.data.as_slice(), f.w, f.h)), rows)
        .ok()
        .filter(|p| {
            p.thickness_ratio.is_finite() && p.thickness_ratio > 0. && p.bounds.len() == rows
        });
    let roundness = learned.as_ref().map_or(1., |p| p.roundness.clamp(0., 1.)) * (1. - slab);
    let confidence = learned.as_ref().map_or(0., |p| p.confidence.clamp(0., 1.));
    // A thin plate and a long box can have identical outlines. Back off to a
    // broad structural prior at low support, leave the ratio editable.
    let base = (w.min(h) / w) * (1. - slab * 0.7);
    // A near-full silhouette has little information about the hidden axis.
    // Use the learned residual sparingly on constant-width extrusions.
    let weight = (0.25 + 0.60 * confidence) * (1. - 0.75 * slab);
    let ratio = learned.as_ref().map_or(base, |p| {
        (p.thickness_ratio * weight + base * (1. - weight)).clamp(0.025, 2.5)
    });
    let measured = side
        .and_then(|s| side_fit::fit(mask, s, rows).ok())
        .filter(|p| {
            p.bounds.len() == rows
                && p.bounds.iter().flatten().count() > rows / 3
                && p.bounds
                    .iter()
                    .flatten()
                    .all(|[a, b]| a.is_finite() && b.is_finite() && a < b && b - a < 4.)
        });
    let registered = measured.is_some();
    let mut sweep = vec![None; rows];
    let mut front = f32::NEG_INFINITY;
    let mut back = f32::INFINITY;
    for (j, v) in sweep.iter_mut().enumerate() {
        if let Some(p) = &measured {
            *v = p.bounds[j];
        } else if let Some(pred) = &learned {
            if let Some([a, b]) = pred.bounds[j] {
                let q = ratio / pred.thickness_ratio;
                let center = 0.5 * (a + b) * q;
                let span = ((b - a) * q).clamp(0.002, ratio);
                let rad = 0.5 * (slab * (ratio * 0.83 + span * 0.17) + (1. - slab) * span);
                let range = (0.5 * ratio - rad).max(0.);
                let offset = center.clamp(-range, range);
                *v = Some([offset - rad, offset + rad]);
            }
        }
        if let Some([a, b]) = *v {
            front = front.max(b);
            back = back.min(a)
        }
    }
    let peak = if registered { front - back } else { ratio };
    // Distinguish agreement of the regressors from observation of the
    // thickness. Several shapes project to the same frontal outline even
    // when the ensemble has low variance.
    let silhouette = if !registered && depth.is_some() {
        prior::predict(mask, None, rows)
            .ok()
            .map(|p| p.thickness_ratio)
    } else {
        None
    };
    let mut alternatives = vec![base, ratio];
    alternatives.extend(learned.as_ref().map(|p| p.thickness_ratio));
    alternatives.extend(silhouette);
    let lo = alternatives.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = alternatives.iter().copied().fold(0., f32::max);
    let ambiguity = if registered {
        "profile"
    } else if slab > 0.75 {
        "flat_outline"
    } else if hi > lo * 1.5 || confidence < 0.5 {
        "conflicting_estimates"
    } else {
        "hidden_back"
    };
    let evidence = json!({
        "depth_support":ambiguity,
        "hypotheses":if registered { Value::Null } else {json!({"structural":base,"silhouette":silhouette,"combined":ratio})},
        "profile":if registered {"registered"} else if side.is_some() {"rejected"} else {"inferred"},
        "family":if slab>0.7 {"bevelled_extrusion"} else if roundness>0.65 {"rounded"} else {"freeform"},
        "prior":learned.as_ref().map(|p|&p.note),"prior_support":confidence,
        "profile_support":measured.as_ref().map(|m|m.confidence),
        "registration":measured.as_ref().map(|m|&m.note),
        "predicted_ratio":learned.as_ref().map(|p|p.thickness_ratio),
        "rectangularity":density,"thickness_observed":false,
        "depth_constraint":if registered {"profile_relative"}else{"estimated"},
        "roundness":roundness, "surface_model":"dielectric_estimate"
    });
    Ok(Fit {
        rows: sweep,
        planar: slab,
        roundness,
        depth: peak,
        registered,
        evidence,
    })
}

// Distance to the first missing pixel, in samples. Only the silhouette is
// bevelled. Interior planar regions do not inherit inflation from large discs.
pub(super) fn distance(active: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut v: Vec<_> = active
        .iter()
        .map(|b| if *b { 1e4f32 } else { 0. })
        .collect();
    for i in w + 1..w * (h - 1) - 1 {
        v[i] = v[i]
            .min(1. + v[i - w].min(v[i - 1]))
            .min(std::f32::consts::SQRT_2 + v[i - w - 1].min(v[i - w + 1]));
    }
    for i in (w + 1..w * (h - 1) - 1).rev() {
        v[i] = v[i]
            .min(1. + v[i + w].min(v[i + 1]))
            .min(std::f32::consts::SQRT_2 + v[i + w - 1].min(v[i + w + 1]));
    }
    v
}
