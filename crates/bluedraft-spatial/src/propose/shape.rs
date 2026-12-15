//! General offline silhouette-to-primitive proposer (`general_shape_v1`) for
//! unmarked still images that lack a repeating crossing lattice.
//!
//! Epistemic boundaries:
//! - Only activates on coherent filled foreground silhouettes (`raw_fill >= 0.30`),
//!   refusing hollow wireframes, border-spanning clutter, or low-contrast noise.
//! - Never fabricates physical scale or unseen back-side features; depth is
//!   exposed explicitly as an inferred parametric ratio and bounded choices
//!   keep structural intent under explicit human/caller control.
use super::Answer;
use crate::interpret::Interpretation;
use crate::series::Evidence;
use anyhow::{ensure, Result};
use image::{GrayImage, RgbImage};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SideFacing {
    /// Subject front faces image left (`OrthoView::Right`, default).
    #[default]
    Left,
    /// Subject front faces image right (`OrthoView::Left`).
    Right,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ShapeKind {
    RevolvedProfile,
    RoundedEnclosure,
    LayeredSilhouette,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColorSplit {
    /// Normalized split height measured from bottom of silhouette (`0.0` = bottom, `1.0` = top).
    pub y_split_frac: f64,
    pub top_rgb: [u8; 3],
    pub bottom_rgb: [u8; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tier {
    pub x_lo_px: f64,
    pub x_hi_px: f64,
    pub y_lo_px: f64,
    pub y_hi_px: f64,
    pub color_rgb: [u8; 3],
    /// Optional normalized depth interval in `[-0.5, +0.5]` measured from a side ortho view
    /// (`+0.5` = front `+Z`, `-0.5` = back `-Z`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_lo_frac: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_hi_frac: Option<f64>,
    /// Optional disjoint horizontal solid runs `[x_lo_px, x_hi_px]` when a tier is split
    /// by genuine open gaps (e.g. watch lugs, table legs, arches, twin brackets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runs_px: Option<Vec<[f64; 2]>>,
    /// True when the tier's front silhouette is a circular disc (extruded along Z as `cz`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circular: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureRegion {
    pub x_lo_px: f64,
    pub y_lo_px: f64,
    pub x_hi_px: f64,
    pub y_hi_px: f64,
    pub circular: bool,
    pub is_cutout: bool,
    pub color_rgb: [u8; 3],
    /// Optional forward `+Z` protrusion in fractions of total `depth`, lifted when a side
    /// ortho silhouette shows a localized forward projection aligned with this feature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protrusion_z_frac: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShapeProfile {
    pub size: [u32; 2],
    pub kind: ShapeKind,
    pub bounds_px: [f64; 4],
    pub fill_ratio: f64,
    pub symmetry_x: f64,
    pub corner_radius_px: f64,
    pub depth_ratio: f64,
    pub body_rgb: [u8; 3],
    pub tiers: Vec<Tier>,
    pub features: Vec<FeatureRegion>,
    pub include_features: bool,
    pub use_revolved: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_split: Option<ColorSplit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side_depth_measured: Option<bool>,
    /// Optional normalized CCW plan-view `(x, z)` contour in `[-0.5, 0.5] x [-0.5, 0.5]`
    /// extracted from `--top` when the top silhouette is non-rectangular.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_contour_norm: Option<Vec<[f64; 2]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_measured: Option<bool>,
}

impl ShapeProfile {
    pub fn validate(&self) -> Result<()> {
        let [w, h] = self.size;
        ensure!(w >= 16 && h >= 16 && w.max(h) <= 2048, "invalid shape raster size");
        let [x0, y0, x1, y1] = self.bounds_px;
        ensure!(
            x0.is_finite()
                && y0.is_finite()
                && x1.is_finite()
                && y1.is_finite()
                && x0 >= 0.
                && y0 >= 0.
                && x1 > x0 + 4.
                && y1 > y0 + 4.
                && x1 <= w as f64
                && y1 <= h as f64,
            "invalid shape bounds"
        );
        ensure!(
            self.depth_ratio.is_finite() && (0.04..=2.5).contains(&self.depth_ratio),
            "invalid shape depth ratio"
        );
        ensure!(
            self.corner_radius_px.is_finite() && self.corner_radius_px >= 0.,
            "invalid corner radius"
        );
        ensure!(
            !self.tiers.is_empty() && self.tiers.len() <= 16,
            "invalid shape tier count"
        );
        for t in &self.tiers {
            ensure!(
                t.x_hi_px > t.x_lo_px + 1. && t.y_hi_px > t.y_lo_px + 1.,
                "degenerate shape tier"
            );
            match (t.z_lo_frac, t.z_hi_frac) {
                (Some(zlo), Some(zhi)) => ensure!(
                    zlo.is_finite()
                        && zhi.is_finite()
                        && (-0.55..=0.55).contains(&zlo)
                        && (-0.55..=0.55).contains(&zhi)
                        && zhi > zlo + 0.02,
                    "invalid tier depth interval"
                ),
                (None, None) => {}
                _ => anyhow::bail!("incomplete tier depth interval"),
            }
            if let Some(runs) = &t.runs_px {
                ensure!(!runs.is_empty() && runs.len() <= 4, "invalid tier run count");
                for &[a, b] in runs {
                    ensure!(a.is_finite() && b.is_finite() && b > a + 1., "degenerate tier run");
                }
            }
        }
        if let Some(cs) = &self.color_split {
            ensure!(
                cs.y_split_frac.is_finite() && (0.12..=0.88).contains(&cs.y_split_frac),
                "invalid shape color split"
            );
        }
        if let Some(poly) = &self.top_contour_norm {
            ensure!((3..=48).contains(&poly.len()), "invalid top contour vertex count");
            for &[x, z] in poly {
                ensure!(
                    x.is_finite() && z.is_finite() && (-0.55..=0.55).contains(&x) && (-0.55..=0.55).contains(&z),
                    "out-of-range top contour vertex"
                );
            }
        }
        ensure!(self.features.len() <= 12, "too many shape features");
        for f in &self.features {
            ensure!(
                f.x_hi_px > f.x_lo_px + 1. && f.y_hi_px > f.y_lo_px + 1.,
                "degenerate shape feature"
            );
            if let Some(pz) = f.protrusion_z_frac {
                ensure!(pz.is_finite() && (0.02..=1.2).contains(&pz), "invalid feature protrusion");
            }
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct Offer {
    pub method: String,
    pub questions: BTreeMap<String, String>,
    pub hypotheses: Vec<Evidence>,
    pub shape: ShapeProfile,
}

impl Offer {
    pub fn resolve(&self, answers: &BTreeMap<String, Answer>) -> Result<ShapeProfile> {
        use Answer::*;
        ensure!(
            answers.keys().eq(self.questions.keys()),
            "answer only the current decision IDs, once each"
        );
        for id in ["relative", "damage"] {
            ensure!(
                answers.get(id) != Some(&Unknown),
                "unresolved structural decision {id}. Keep a proxy or collect more evidence"
            );
        }
        ensure!(
            answers.get("relative") != Some(&No),
            "supply a width to ground metric scale"
        );
        let mut out = self.shape.clone();
        if let Some(ans) = answers.get("revolved") {
            out.use_revolved = *ans == Yes;
            if !out.use_revolved && out.kind == ShapeKind::RevolvedProfile {
                out.depth_ratio = round(out.depth_ratio.min(0.35));
            }
        }
        if let Some(ans) = answers.get("features") {
            out.include_features = *ans == Yes;
        }
        out.validate()?;
        Ok(out)
    }
}

fn round(x: f64) -> f64 {
    (x * 1000.).round() / 1000.
}

fn rgb_dist(a: [u8; 3], b: [u8; 3]) -> f64 {
    let dr = a[0] as f64 - b[0] as f64;
    let dg = a[1] as f64 - b[1] as f64;
    let db = a[2] as f64 - b[2] as f64;
    (dr * dr + dg * dg + db * db).sqrt()
}

fn median_rgb(samples: &[[u8; 3]]) -> [u8; 3] {
    if samples.is_empty() {
        return [140, 144, 150];
    }
    let mid: Vec<[u8; 3]> = samples
        .iter()
        .copied()
        .filter(|&[r, g, b]| {
            let luma = (77 * r as u32 + 150 * g as u32 + 29 * b as u32) >> 8;
            (16..=244).contains(&luma)
        })
        .collect();
    let pool = if mid.len() >= 12 { &mid[..] } else { samples };
    let mut rs: Vec<u8> = pool.iter().map(|c| c[0]).collect();
    let mut gs: Vec<u8> = pool.iter().map(|c| c[1]).collect();
    let mut bs: Vec<u8> = pool.iter().map(|c| c[2]).collect();
    let m = pool.len() / 2;
    [
        *rs.select_nth_unstable(m).1,
        *gs.select_nth_unstable(m).1,
        *bs.select_nth_unstable(m).1,
    ]
}

fn border_background(rgb: &RgbImage) -> ([u8; 3], f64) {
    let (w, h) = rgb.dimensions();
    let mut border = Vec::with_capacity(((w + h) * 4) as usize);
    for x in 0..w {
        for y in [0, 1.min(h - 1), h.saturating_sub(2), h - 1] {
            border.push(rgb[(x, y)].0);
        }
    }
    for y in 0..h {
        for x in [0, 1.min(w - 1), w.saturating_sub(2), w - 1] {
            border.push(rgb[(x, y)].0);
        }
    }
    let bg = median_rgb(&border);
    let mut dists: Vec<f64> = border.iter().map(|&c| rgb_dist(c, bg)).collect();
    let mid = dists.len() / 2;
    let mad = *dists
        .select_nth_unstable_by(mid, |a, b| a.total_cmp(b))
        .1;
    (bg, mad)
}

struct Silhouette {
    w: usize,
    h: usize,
    bg_rgb: [u8; 3],
    thresh: f64,
    raw_fg: Vec<bool>,
    fg_mask: Vec<bool>,
    bbox: [usize; 4],
    area: usize,
    fill_ratio: f64,
    body_rgb: [u8; 3],
}

fn extract_silhouette(rgb: &RgbImage) -> Result<Silhouette> {
    let (w_u32, h_u32) = rgb.dimensions();
    ensure!(
        w_u32 >= 24 && h_u32 >= 24 && w_u32.max(h_u32) <= 1024,
        "out-of-range working raster"
    );
    let (w, h) = (w_u32 as usize, h_u32 as usize);
    let (bg_rgb, bg_mad) = border_background(rgb);
    // Reject heavily cluttered/textured borders where background cannot be separated cleanly.
    ensure!(
        bg_mad <= 42.0,
        "background border is too cluttered for automatic still shape fitting"
    );
    let thresh = (bg_mad * 3.2).clamp(24.0, 74.0);

    let mut raw_fg = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let d = rgb_dist(rgb[(x as u32, y as u32)].0, bg_rgb);
            raw_fg[y * w + x] = d >= thresh;
        }
    }

    // Flood-fill exterior background from the image border so internal highlights/labels
    // inside a closed silhouette stay part of the foreground object.
    let mut ext_bg = vec![false; w * h];
    let mut queue = VecDeque::new();
    let seed_bg = |x: usize, y: usize, ext: &mut [bool], q: &mut VecDeque<usize>| {
        let i = y * w + x;
        if !raw_fg[i] && !ext[i] {
            ext[i] = true;
            q.push_back(i);
        }
    };
    for x in 0..w {
        seed_bg(x, 0, &mut ext_bg, &mut queue);
        seed_bg(x, h - 1, &mut ext_bg, &mut queue);
    }
    for y in 0..h {
        seed_bg(0, y, &mut ext_bg, &mut queue);
        seed_bg(w - 1, y, &mut ext_bg, &mut queue);
    }
    while let Some(i) = queue.pop_front() {
        let x = i % w;
        let y = i / w;
        let nbrs = [
            (x > 0).then(|| i - 1),
            (x + 1 < w).then(|| i + 1),
            (y > 0).then(|| i - w),
            (y + 1 < h).then(|| i + w),
        ];
        for n in nbrs.into_iter().flatten() {
            if !raw_fg[n] && !ext_bg[n] {
                ext_bg[n] = true;
                queue.push_back(n);
            }
        }
    }

    // Extract the largest coherent foreground component (!ext_bg).
    let mut labels = vec![0u32; w * h];
    let mut best_label = 0u32;
    let mut best_area = 0usize;
    let mut best_box = [w, h, 0usize, 0usize];
    let mut best_border_touches = 0usize;
    let mut next_label = 1u32;

    for idx in 0..w * h {
        if ext_bg[idx] || labels[idx] != 0 {
            continue;
        }
        let id = next_label;
        next_label += 1;
        labels[idx] = id;
        queue.push_back(idx);
        let mut area = 0usize;
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
        let mut touches = 0usize;
        while let Some(i) = queue.pop_front() {
            let x = i % w;
            let y = i / w;
            area += 1;
            x0 = x0.min(x);
            x1 = x1.max(x + 1);
            y0 = y0.min(y);
            y1 = y1.max(y + 1);
            if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                touches += 1;
            }
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h {
                        let ni = ny as usize * w + nx as usize;
                        if !ext_bg[ni] && labels[ni] == 0 {
                            labels[ni] = id;
                            queue.push_back(ni);
                        }
                    }
                }
            }
        }
        if area > best_area {
            best_area = area;
            best_label = id;
            best_box = [x0, y0, x1, y1];
            best_border_touches = touches;
        }
    }

    let [x0, y0, x1, y1] = best_box;
    let bw = x1.saturating_sub(x0);
    let bh = y1.saturating_sub(y0);
    ensure!(
        best_label != 0 && bw >= 20 && bh >= 20 && best_area * 50 >= w * h,
        "no coherent foreground silhouette found for general shape fitting"
    );
    let perim = 2 * (w + h);
    ensure!(
        best_border_touches * 5 <= perim,
        "foreground spans too much of the frame border to isolate cleanly"
    );

    // Crucial hollow-frame guard: verify the silhouette interior is genuinely filled
    // by non-background pixels (refuses thin empty outline frames / wireframes).
    let mut raw_inside = 0usize;
    let mut fg_mask = vec![false; w * h];
    let mut body_samples = Vec::new();
    for y in y0..y1 {
        for x in x0..x1 {
            let i = y * w + x;
            if labels[i] == best_label {
                fg_mask[i] = true;
                if raw_fg[i] {
                    raw_inside += 1;
                    body_samples.push(rgb[(x as u32, y as u32)].0);
                }
            }
        }
    }
    let bbox_area = (bw * bh).max(1);
    let fill_ratio = best_area as f64 / bbox_area as f64;
    let raw_fill_ratio = raw_inside as f64 / bbox_area as f64;
    ensure!(
        fill_ratio >= 0.28 && raw_fill_ratio >= 0.30,
        "silhouette lacks filled solid mass (thin outline or hollow frame)"
    );
    let body_rgb = median_rgb(&body_samples);

    Ok(Silhouette {
        w,
        h,
        bg_rgb,
        thresh,
        raw_fg,
        fg_mask,
        bbox: best_box,
        area: best_area,
        fill_ratio,
        body_rgb,
    })
}

/// Extract per-row normalized `(z_lo, z_hi)` in `[-0.5, +0.5]` from a side ortho view.
/// `SideFacing::Left` matches `OrthoView::Right` (`u = 0` is `+Z` front, `u = 1` is `-Z` back);
/// `SideFacing::Right` matches `OrthoView::Left` (`u = 1` is `+Z` front, `u = 0` is `-Z` back).
fn extract_side_depth_spans(
    side: &Silhouette,
    front_rows: &[(usize, usize, usize)],
    front_y0: usize,
    front_bh: usize,
    facing: SideFacing,
) -> (Vec<(f64, f64)>, Vec<f64>) {
    let [sx0, sy0, sx1, sy1] = side.bbox;
    let sbw = (sx1 - sx0).max(1) as f64;
    let sbh = (sy1 - sy0).max(1);
    let max_highlight_gap = (sbw * 0.04).max(3.0).ceil() as usize;
    let min_cantilever_run = (sbw * 0.06).max(6.0).ceil() as usize;

    let mut raw: Vec<(f64, f64)> = Vec::with_capacity(front_rows.len());
    let mut raw_outer: Vec<f64> = Vec::with_capacity(front_rows.len());
    for &(y, _, _) in front_rows {
        let v = ((y.saturating_sub(front_y0)) as f64 + 0.5) / front_bh.max(1) as f64;
        let sy = (sy0 + ((v * sbh as f64).floor() as usize).min(sbh - 1)).clamp(sy0, sy1 - 1);
        // Scan `raw_fg & fg_mask` so open background alcoves enclosed by thin handles/wands
        // stay open instead of getting filled solid by exterior flood-fill, while bridging
        // narrow specular highlights (`<= 4%` of side width).
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut x = sx0;
        while x < sx1 {
            let idx = sy * side.w + x;
            if side.fg_mask[idx] && side.raw_fg[idx] {
                let start = x;
                while x < sx1 {
                    let ii = sy * side.w + x;
                    if side.fg_mask[ii] && side.raw_fg[ii] {
                        x += 1;
                    } else {
                        break;
                    }
                }
                if let Some(prev) = runs.last_mut() {
                    if start.saturating_sub(prev.1) <= max_highlight_gap {
                        prev.1 = x;
                        continue;
                    }
                }
                runs.push((start, x));
            } else {
                x += 1;
            }
        }
        if runs.is_empty() {
            raw.push((-0.5, 0.5));
            raw_outer.push(0.5);
            continue;
        }
        // Keep the dominant contiguous structural run rather than bridging across wide
        // open alcoves to detached handles, wands, or cables.
        let &(best_lo, best_hi) = runs
            .iter()
            .max_by_key(|(a, b)| b.saturating_sub(*a))
            .unwrap();
        let u_lo = (best_lo - sx0) as f64 / sbw;
        let u_hi = (best_hi - sx0) as f64 / sbw;
        let (z_lo, z_hi) = match facing {
            SideFacing::Left => ((0.5 - u_hi).clamp(-0.5, 0.5), (0.5 - u_lo).clamp(-0.5, 0.5)),
            SideFacing::Right => ((u_lo - 0.5).clamp(-0.5, 0.5), (u_hi - 0.5).clamp(-0.5, 0.5)),
        };
        let span = if z_hi > z_lo + 0.02 {
            (z_lo, z_hi)
        } else {
            (-0.5, 0.5)
        };
        raw.push(span);

        // Separately record the outermost substantive front run (`>= 6%` of side width) so
        // cantilevered appendages (handles, spouts, levers) separated by an alcove remain visible
        // to localized protrusion lifting without filling the open alcove across the full chassis.
        let outer_front = match facing {
            SideFacing::Left => runs
                .iter()
                .filter(|(a, b)| b.saturating_sub(*a) >= min_cantilever_run)
                .map(|&(a, _)| (0.5 - (a - sx0) as f64 / sbw).clamp(-0.5, 0.5))
                .fold(span.1, f64::max),
            SideFacing::Right => runs
                .iter()
                .filter(|(a, b)| b.saturating_sub(*a) >= min_cantilever_run)
                .map(|&(_, b)| ((b - sx0) as f64 / sbw - 0.5).clamp(-0.5, 0.5))
                .fold(span.1, f64::max),
        };
        raw_outer.push(outer_front);
    }

    // 5-row median filter rejects single-row horizontal wisps/specular spikes.
    let mut out = Vec::with_capacity(raw.len());
    let mut out_outer = Vec::with_capacity(raw.len());
    for i in 0..raw.len() {
        let lo = i.saturating_sub(2);
        let hi = (i + 2).min(raw.len() - 1);
        let mut zlos: Vec<f64> = raw[lo..=hi].iter().map(|s| s.0).collect();
        let mut zhis: Vec<f64> = raw[lo..=hi].iter().map(|s| s.1).collect();
        let mut ofs: Vec<f64> = raw_outer[lo..=hi].to_vec();
        let m = zlos.len() / 2;
        let zlo = *zlos.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1;
        let zhi = *zhis.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1;
        let of = *ofs.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1;
        out.push((zlo, zhi));
        out_outer.push(of);
    }
    (out, out_outer)
}

/// Detect a sharp horizontal two-tone shell split on a single rounded enclosure.
fn detect_color_split(
    rgb: &RgbImage,
    sil: &Silhouette,
) -> Option<ColorSplit> {
    let [x0, y0, x1, y1] = sil.bbox;
    let bh = y1.saturating_sub(y0);
    let bw = x1.saturating_sub(x0);
    if bh < 24 || bw < 20 {
        return None;
    }
    let edge_inset = (bw / 14).clamp(2, 6);
    let mut row_rgbs: Vec<Option<[u8; 3]>> = Vec::with_capacity(bh);
    for y in y0..y1 {
        let mut samples = Vec::new();
        for x in (x0 + edge_inset)..x1.saturating_sub(edge_inset) {
            let i = y * sil.w + x;
            if sil.fg_mask[i] && sil.raw_fg[i] {
                samples.push(rgb[(x as u32, y as u32)].0);
            }
        }
        if samples.len() >= 6 {
            row_rgbs.push(Some(median_rgb(&samples)));
        } else {
            row_rgbs.push(None);
        }
    }

    let lo = ((bh as f64 * 0.16).round() as usize).max(5);
    let hi = ((bh as f64 * 0.84).round() as usize).min(bh.saturating_sub(5));
    if hi <= lo + 2 {
        return None;
    }

    // Find the exact split row `k` minimizing two-band RGB sum of squared errors (exact 1D step fit).
    let mut best_k = None;
    let mut best_sse = f64::INFINITY;
    for k in lo..hi {
        let mut t_sum = [0.0f64; 3];
        let mut t_n = 0.0f64;
        for c in row_rgbs[..k].iter().flatten() {
            t_sum[0] += c[0] as f64;
            t_sum[1] += c[1] as f64;
            t_sum[2] += c[2] as f64;
            t_n += 1.0;
        }
        let mut b_sum = [0.0f64; 3];
        let mut b_n = 0.0f64;
        for c in row_rgbs[k..].iter().flatten() {
            b_sum[0] += c[0] as f64;
            b_sum[1] += c[1] as f64;
            b_sum[2] += c[2] as f64;
            b_n += 1.0;
        }
        if t_n < 4.0 || b_n < 4.0 {
            continue;
        }
        let tm = [t_sum[0] / t_n, t_sum[1] / t_n, t_sum[2] / t_n];
        let bm = [b_sum[0] / b_n, b_sum[1] / b_n, b_sum[2] / b_n];
        let mut sse = 0.0f64;
        for c in row_rgbs[..k].iter().flatten() {
            let dr = c[0] as f64 - tm[0];
            let dg = c[1] as f64 - tm[1];
            let db = c[2] as f64 - tm[2];
            sse += dr * dr + dg * dg + db * db;
        }
        for c in row_rgbs[k..].iter().flatten() {
            let dr = c[0] as f64 - bm[0];
            let dg = c[1] as f64 - bm[1];
            let db = c[2] as f64 - bm[2];
            sse += dr * dr + dg * dg + db * db;
        }
        if sse < best_sse {
            best_sse = sse;
            best_k = Some(k);
        }
    }
    let k = best_k?;

    // Verify a genuinely sharp material seam at `k` (rejects smooth shading gradients).
    let above_loc: Vec<[u8; 3]> = row_rgbs[k.saturating_sub(5)..k]
        .iter()
        .flatten()
        .copied()
        .collect();
    let below_loc: Vec<[u8; 3]> = row_rgbs[k..(k + 5).min(bh)]
        .iter()
        .flatten()
        .copied()
        .collect();
    if above_loc.len() < 2 || below_loc.len() < 2 {
        return None;
    }
    if rgb_dist(median_rgb(&above_loc), median_rgb(&below_loc)) < 36.0 {
        return None;
    }

    let cap_margin = (bh / 16).max(2);
    let top_rows: Vec<[u8; 3]> = row_rgbs[cap_margin..k.saturating_sub(2).max(cap_margin)]
        .iter()
        .flatten()
        .copied()
        .collect();
    let bot_rows: Vec<[u8; 3]> = row_rgbs[(k + 2).min(bh - cap_margin)..(bh - cap_margin)]
        .iter()
        .flatten()
        .copied()
        .collect();
    if top_rows.len() < 4 || bot_rows.len() < 4 {
        return None;
    }
    let top_rgb = median_rgb(&top_rows);
    let bot_rgb = median_rgb(&bot_rows);
    if rgb_dist(top_rgb, bot_rgb) < 42.0 {
        return None;
    }

    let band_mad = |rows: &[[u8; 3]], med: [u8; 3]| -> f64 {
        let mut ds: Vec<f64> = rows.iter().map(|&c| rgb_dist(c, med)).collect();
        let m = ds.len() / 2;
        *ds.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1
    };
    if band_mad(&top_rows, top_rgb) > 28.0 || band_mad(&bot_rows, bot_rgb) > 28.0 {
        return None;
    }

    // Bottom-up normalized height (0 = bottom y1, 1 = top y0).
    let y_split_frac = round((1.0 - (k as f64 / bh as f64)).clamp(0.14, 0.86));
    Some(ColorSplit {
        y_split_frac,
        top_rgb,
        bottom_rgb: bot_rgb,
    })
}

/// Analyze an unmarked still image into a parametric primitive proposal.
pub fn detect(gray: &GrayImage, rgb: &RgbImage, r: &Interpretation) -> Result<Offer> {
    detect_with_side(gray, rgb, None, r)
}

/// Analyze an unmarked front still image, optionally paired with a left-facing right-side ortho view
/// to measure real depth ratio and carve stepped visual-hull tiers (`front ∩ side`).
pub fn detect_with_side(
    gray: &GrayImage,
    rgb: &RgbImage,
    side_rgb: Option<&RgbImage>,
    r: &Interpretation,
) -> Result<Offer> {
    detect_with_side_facing(gray, rgb, side_rgb, SideFacing::Left, r)
}

/// Analyze an unmarked front still image with an optional side ortho view of explicit handedness.
pub fn detect_with_side_facing(
    gray: &GrayImage,
    rgb: &RgbImage,
    side_rgb: Option<&RgbImage>,
    side_facing: SideFacing,
    r: &Interpretation,
) -> Result<Offer> {
    detect_with_views(gray, rgb, side_rgb, side_facing, None, r)
}

/// Analyze an unmarked front still image with optional side (`--side`) and top (`--top`) ortho views
/// to recover true 3D visual hulls, localized cylindrical protrusions, split cross-sections,
/// circular cores, and non-rectangular plan contours.
pub fn detect_with_views(
    gray: &GrayImage,
    rgb: &RgbImage,
    side_rgb: Option<&RgbImage>,
    side_facing: SideFacing,
    top_rgb: Option<&RgbImage>,
    r: &Interpretation,
) -> Result<Offer> {
    let (w_u32, h_u32) = rgb.dimensions();
    ensure!(
        gray.dimensions() == (w_u32, h_u32) && w_u32 >= 24 && h_u32 >= 24 && w_u32.max(h_u32) <= 1024,
        "mismatched or out-of-range working raster"
    );
    let sil = extract_silhouette(rgb)?;
    let (w, h) = (sil.w, sil.h);
    let [x0, y0, x1, y1] = sil.bbox;
    let bw = x1 - x0;
    let bh = y1 - y0;
    let fill_ratio = sil.fill_ratio;
    let body_rgb = sil.body_rgb;

    // Measure bilateral X-symmetry across the bounding-box vertical midline.
    let mut sym_inter = 0usize;
    let mut sym_union = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let mx = x0 + x1 - 1 - x;
            let a = sil.fg_mask[y * w + x];
            let b = sil.fg_mask[y * w + mx];
            if a && b {
                sym_inter += 1;
            }
            if a || b {
                sym_union += 1;
            }
        }
    }
    let symmetry_x = sym_inter as f64 / sym_union.max(1) as f64;

    // Estimate corner rounding radius from diagonal distance at the 4 bbox corners.
    let diag_max = (bw.min(bh) / 2).max(1);
    let corner_insets = [
        (x0, y0, 1isize, 1isize),
        (x1 - 1, y0, -1isize, 1isize),
        (x0, y1 - 1, 1isize, -1isize),
        (x1 - 1, y1 - 1, -1isize, -1isize),
    ]
    .map(|(sx, sy, dx, dy)| {
        let mut steps = 0usize;
        for k in 0..diag_max {
            let px = (sx as isize + dx * k as isize) as usize;
            let py = (sy as isize + dy * k as isize) as usize;
            if sil.fg_mask[py * w + px] {
                break;
            }
            steps += 1;
        }
        // For a circular corner of radius r, diagonal empty distance is r * (sqrt(2) - 1) ≈ 0.4142 * r.
        let d_diag = steps as f64 * std::f64::consts::SQRT_2;
        d_diag / (std::f64::consts::SQRT_2 - 1.0)
    });
    let mut sorted_insets = corner_insets;
    sorted_insets.sort_by(|a, b| a.total_cmp(b));
    let raw_corner_r = 0.5 * (sorted_insets[1] + sorted_insets[2]);
    let max_legal_r = (bw.min(bh) as f64) * 0.46;
    let corner_radius_px = if raw_corner_r < 2.0 {
        0.0
    } else {
        raw_corner_r.min(max_legal_r)
    };

    // Measure exact analytical IoU against a single rounded rectangle `(bw, bh, corner_radius_px)`
    // so pill/rounded enclosures (e.g. cases, phones, consoles) are never shattered into fake
    // multi-tier revolved stacks just because their corners curve inward.
    let rr_iou = rounded_rect_iou(&sil.fg_mask, w, x0, y0, x1, y1, corner_radius_px);

    // Row-wise span extraction for multi-tier decomposition.
    let mut row_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(bh);
    for y in y0..y1 {
        let mut rl = x1;
        let mut rr = x0;
        for x in x0..x1 {
            if sil.fg_mask[y * w + x] {
                rl = rl.min(x);
                rr = rr.max(x + 1);
            }
        }
        if rr > rl {
            row_spans.push((y, rl, rr));
        }
    }
    ensure!(row_spans.len() >= 12, "insufficient vertical profile height");

    // Optional second orthographic side view: measure physical depth ratio (height-normalized,
    // zoom-invariant) and extract per-row Z-intervals for true 3D visual-hull tier carving.
    let side_info = if let Some(s_rgb) = side_rgb {
        let side_sil = extract_silhouette(s_rgb)?;
        let [sx0, sy0, sx1, sy1] = side_sil.bbox;
        let sbw = (sx1 - sx0).max(1) as f64;
        let sbh = (sy1 - sy0).max(1) as f64;
        let raw_depth_ratio = ((sbw / sbh) / (bw as f64 / bh as f64)).clamp(0.06, 2.4);
        let (z_spans, outer_front_z) = extract_side_depth_spans(&side_sil, &row_spans, y0, bh, side_facing);
        // Check if side depth profile is uniform across the central 76% of height.
        let m0 = z_spans.len() / 8;
        let m1 = z_spans.len().saturating_sub(m0).max(m0 + 1);
        let (mut zlo_min, mut zlo_max) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut zhi_min, mut zhi_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for &(a, b) in &z_spans[m0..m1] {
            zlo_min = zlo_min.min(a);
            zlo_max = zlo_max.max(a);
            zhi_min = zhi_min.min(b);
            zhi_max = zhi_max.max(b);
        }
        let side_uniform = (zlo_max - zlo_min) <= 0.14 && (zhi_max - zhi_min) <= 0.14;
        Some((raw_depth_ratio, z_spans, outer_front_z, side_uniform))
    } else {
        None
    };

    let mut side_cantilevers: Vec<FeatureRegion> = Vec::new();
    let (mut tiers, measured_depth_ratio) = if let Some((raw_dr, ref z_spans, ref outer_front_z, side_uniform)) = side_info {
        if rr_iou >= 0.945 && side_uniform {
            (
                vec![Tier {
                    x_lo_px: x0 as f64,
                    x_hi_px: x1 as f64,
                    y_lo_px: y0 as f64,
                    y_hi_px: y1 as f64,
                    color_rgb: body_rgb,
                    z_lo_frac: Some(-0.5),
                    z_hi_frac: Some(0.5),
                    runs_px: None,
                    circular: None,
                }],
                Some(raw_dr),
            )
        } else {
            let mut ts = segment_tiers(
                &row_spans,
                Some(z_spans),
                rgb,
                &sil.fg_mask,
                w,
                bw as f64,
                bh as f64,
            );
            // Detect thin localized forward cantilevers (e.g. handles, spouts, triggers, levers)
            // that protrude beyond their host tier's median front plane in the side silhouette.
            let raw_cants = detect_side_cantilevers(
                &row_spans,
                outer_front_z,
                &ts,
                rgb,
                &sil,
                bw as f64,
                bh as f64,
            );
            // Re-center retained tiers + detected cantilevers into `[-0.5, +0.5]` and rescale
            // `depth_ratio` so only genuine 3D extents set the physical depth envelope.
            let min_z = ts
                .iter()
                .filter_map(|t| t.z_lo_frac)
                .fold(f64::INFINITY, f64::min);
            let mut max_z = ts
                .iter()
                .filter_map(|t| t.z_hi_frac)
                .fold(f64::NEG_INFINITY, f64::max);
            for &(_, _, band_z_hi) in &raw_cants {
                max_z = max_z.max(band_z_hi);
            }
            let z_span = (max_z - min_z).max(0.05);
            let z_mid = 0.5 * (min_z + max_z);
            let eff_dr = (raw_dr * z_span).clamp(0.06, 2.4);
            for t in &mut ts {
                if let (Some(a), Some(b)) = (t.z_lo_frac, t.z_hi_frac) {
                    let na = round(((a - z_mid) / z_span).clamp(-0.5, 0.5));
                    let nb = round(((b - z_mid) / z_span).clamp(-0.5, 0.5));
                    if nb > na + 0.03 {
                        t.z_lo_frac = Some(na);
                        t.z_hi_frac = Some(nb);
                    } else {
                        t.z_lo_frac = Some(-0.5);
                        t.z_hi_frac = Some(0.5);
                    }
                }
            }
            for (mut feat, host_ti, band_z_hi) in raw_cants {
                if let Some(host_z_hi) = ts.get(host_ti).and_then(|t| t.z_hi_frac) {
                    let norm_tip = ((band_z_hi - z_mid) / z_span).clamp(-0.5, 0.5);
                    let pz = round(norm_tip - host_z_hi);
                    if (0.08..=1.15).contains(&pz) {
                        feat.protrusion_z_frac = Some(pz);
                        side_cantilevers.push(feat);
                    }
                }
            }
            (ts, Some(eff_dr))
        }
    } else if rr_iou >= 0.945 {
        (
            vec![Tier {
                x_lo_px: x0 as f64,
                x_hi_px: x1 as f64,
                y_lo_px: y0 as f64,
                y_hi_px: y1 as f64,
                color_rgb: body_rgb,
                z_lo_frac: None,
                z_hi_frac: None,
                runs_px: None,
                circular: None,
            }],
            None,
        )
    } else {
        (
            segment_tiers(&row_spans, None, rgb, &sil.fg_mask, w, bw as f64, bh as f64),
            None,
        )
    };

    // Optional third orthographic top plan view (`--top`): measure depth ratio when side is absent
    // and extract a clean non-rectangular plan contour when top_rect_iou < 0.94.
    let (top_depth_ratio, top_contour_norm) = if let Some(t_rgb) = top_rgb {
        let top_sil = extract_silhouette(t_rgb)?;
        let [tx0, ty0, tx1, ty1] = top_sil.bbox;
        let tbw = (tx1 - tx0).max(1) as f64;
        let tbh = (ty1 - ty0).max(1) as f64;
        let dr = (tbh / tbw).clamp(0.06, 2.4);
        let contour = extract_top_contour(&top_sil);
        (Some(dr), contour)
    } else {
        (None, None)
    };
    let effective_measured_dr = measured_depth_ratio.or(top_depth_ratio);

    // Multi-run cross-section splitting (separates twin lugs, legs, arches, or U-handles
    // from adjacent solid body bands at exact row boundaries).
    if !tiers.is_empty() {
        extract_tier_runs(&mut tiers, rgb, &sil, bw as f64);
    }

    // Detect circular central disc flanked by narrower lugs/brackets (e.g. round dial/gauge/watch).
    if tiers.len() >= 2 {
        collapse_circular_core(&mut tiers, rgb, &sil, bh as f64);
    }

    // Classify primary geometric hypothesis.
    let is_disc = symmetry_x >= 0.90
        && (bw as f64 / bh as f64 - 1.0).abs() <= 0.14
        && (0.72..=0.84).contains(&fill_ratio)
        && corner_radius_px >= (bw.min(bh) as f64) * 0.30;
    let min_tier_w = tiers
        .iter()
        .map(|t| t.x_hi_px - t.x_lo_px)
        .fold(f64::INFINITY, f64::min);
    let max_tier_w = tiers
        .iter()
        .map(|t| t.x_hi_px - t.x_lo_px)
        .fold(0.0f64, f64::max)
        .max(1.0);
    // When a side view is available, only treat as revolved if Z-profile is symmetric and ~circular.
    let side_allows_revolved = match effective_measured_dr {
        Some(dr) => {
            (0.80..=1.24).contains(&dr)
                && tiers.iter().all(|t| match (t.z_lo_frac, t.z_hi_frac) {
                    (Some(a), Some(b)) => (a + b).abs() <= 0.14,
                    _ => true,
                })
        }
        None => true,
    };
    let has_split_or_circ = tiers
        .iter()
        .any(|t| t.runs_px.is_some() || t.circular == Some(true));
    let has_stepped_revolved = side_allows_revolved
        && !has_split_or_circ
        && symmetry_x >= 0.87
        && tiers.len() >= 2
        && rr_iou < 0.92
        && (min_tier_w / max_tier_w) <= 0.78;
    let kind = if (is_disc && side_allows_revolved && !has_split_or_circ) || has_stepped_revolved {
        ShapeKind::RevolvedProfile
    } else if tiers.len() == 1 && fill_ratio >= 0.72 {
        ShapeKind::RoundedEnclosure
    } else {
        ShapeKind::LayeredSilhouette
    };

    // Detect clean two-tone horizontal shell split on a single rounded enclosure.
    let color_split = if kind == ShapeKind::RoundedEnclosure && tiers.len() == 1 && top_contour_norm.is_none() {
        detect_color_split(rgb, &sil)
    } else {
        None
    };
    if let Some(ref cs) = color_split {
        tiers[0].color_rgb = cs.bottom_rgb;
    }

    // Detect contrasting internal features (panels, lenses, screens, buttons, cutouts)
    // measured against each pixel's local tier / color-split shell albedo.
    let mut features = detect_features(
        rgb,
        &sil.fg_mask,
        &sil.raw_fg,
        w,
        h,
        x0,
        y0,
        x1,
        y1,
        sil.area,
        &tiers,
        color_split.as_ref(),
        body_rgb,
        sil.bg_rgb,
        sil.thresh,
    );

    let use_revolved = kind == ShapeKind::RevolvedProfile;

    // Cross-view localized protrusion lifting: when an interior tier protrudes forward in Z
    // beyond both flanking host body tiers, match or Hough-detect the circular front protrusion
    // and lift it as a localized 3D cylinder rather than stretching the entire host body width.
    if measured_depth_ratio.is_some() && !use_revolved && tiers.len() >= 3 {
        lift_localized_protrusions(gray, rgb, sil.bbox, &mut tiers, &mut features);
    }
    if !use_revolved && !side_cantilevers.is_empty() {
        for cant in side_cantilevers {
            // Avoid duplicating a protrusion already lifted in the same vertical band.
            let already_lifted = features.iter().any(|f| {
                f.protrusion_z_frac.is_some()
                    && (f.y_hi_px.min(cant.y_hi_px) - f.y_lo_px.max(cant.y_lo_px))
                        >= 0.4 * (cant.y_hi_px - cant.y_lo_px)
            });
            if !already_lifted && features.len() < 12 {
                // Drop smaller flush features fully overlapped by the protruding cantilever.
                features.retain(|f| {
                    f.protrusion_z_frac.is_some()
                        || !(f.x_lo_px >= cant.x_lo_px - 4.0
                            && f.x_hi_px <= cant.x_hi_px + 4.0
                            && f.y_lo_px >= cant.y_lo_px - 4.0
                            && f.y_hi_px <= cant.y_hi_px + 4.0)
                });
                features.push(cant);
            }
        }
    }

    let depth_ratio = if let Some(dr) = effective_measured_dr {
        dr
    } else if use_revolved {
        1.0
    } else if bh > bw {
        // Upright enclosure default (e.g. handheld / phone / console)
        0.24
    } else {
        // Landscape enclosure default (e.g. camera / speaker / module)
        0.32
    };

    let shape = ShapeProfile {
        size: [w_u32, h_u32],
        kind,
        bounds_px: [x0 as f64, y0 as f64, x1 as f64, y1 as f64],
        fill_ratio: round(fill_ratio),
        symmetry_x: round(symmetry_x),
        corner_radius_px: round(corner_radius_px),
        depth_ratio: round(depth_ratio),
        body_rgb,
        tiers,
        features,
        include_features: true,
        use_revolved,
        color_split,
        side_depth_measured: measured_depth_ratio.map(|_| true),
        top_contour_norm,
        top_measured: top_depth_ratio.map(|_| true),
    };
    shape.validate()?;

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
    if kind == ShapeKind::RevolvedProfile {
        questions.insert(
            "revolved".to_owned(),
            "Model the symmetric silhouette as a revolved circular profile (yes) or flat-depth enclosure (no)?".into(),
        );
    }
    if !shape.features.is_empty() {
        questions.insert(
            "features".to_owned(),
            format!(
                "Include the {} detected contrasting front surface feature(s)?",
                shape.features.len()
            ),
        );
    }

    let rev_conf = if kind == ShapeKind::RevolvedProfile {
        (symmetry_x * 0.85).clamp(0.0, 0.95)
    } else {
        (symmetry_x * 0.35).clamp(0.0, 0.45)
    };
    let enc_conf = if kind == ShapeKind::RoundedEnclosure {
        (fill_ratio * 0.9).clamp(0.0, 0.95)
    } else {
        (1.0 - rev_conf).clamp(0.1, 0.85)
    };
    let hypotheses = vec![
        Evidence::new(
            "revolved_profile",
            round(rev_conf),
            "Bilateral symmetry with stepped or circular cross-section suggests rotational volume; depth remains unmeasured from a single view",
        ),
        Evidence::new(
            "rounded_enclosure",
            round(enc_conf),
            "Coherent filled silhouette with bounded corner radius suggests a slab or housing; thickness is an editable inferred ratio",
        ),
    ];

    Ok(Offer {
        method: "general_shape_v1".into(),
        questions,
        hypotheses,
        shape,
    })
}

fn rounded_rect_iou(
    fg_mask: &[bool],
    w: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    radius: f64,
) -> f64 {
    let fx0 = x0 as f64;
    let fy0 = y0 as f64;
    let fx1 = (x1 - 1) as f64;
    let fy1 = (y1 - 1) as f64;
    let r = radius.max(0.0);
    let mut inter = 0usize;
    let mut union = 0usize;
    for y in y0..y1 {
        let fy = y as f64;
        let cy = if fy < fy0 + r {
            fy0 + r
        } else if fy > fy1 - r {
            fy1 - r
        } else {
            fy
        };
        for x in x0..x1 {
            let fx = x as f64;
            let cx = if fx < fx0 + r {
                fx0 + r
            } else if fx > fx1 - r {
                fx1 - r
            } else {
                fx
            };
            let inside_rr = (fx - cx).hypot(fy - cy) <= r + 0.5;
            let inside_fg = fg_mask[y * w + x];
            if inside_rr && inside_fg {
                inter += 1;
            }
            if inside_rr || inside_fg {
                union += 1;
            }
        }
    }
    inter as f64 / union.max(1) as f64
}

fn band_median_z(slice: &[(f64, f64)]) -> (f64, f64) {
    let mut ls: Vec<f64> = slice.iter().map(|s| s.0).collect();
    let mut rs: Vec<f64> = slice.iter().map(|s| s.1).collect();
    let m = slice.len() / 2;
    let l = *ls.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1;
    let r = *rs.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1;
    (l, r)
}

#[allow(clippy::too_many_arguments)]
fn segment_tiers(
    rows: &[(usize, usize, usize)],
    side_z: Option<&[(f64, f64)]>,
    rgb: &RgbImage,
    fg_mask: &[bool],
    w: usize,
    total_w: f64,
    total_h: f64,
) -> Vec<Tier> {
    let min_band_rows = if side_z.is_some() {
        ((total_h * 0.065).round() as usize).max(4)
    } else {
        ((total_h * 0.055).round() as usize).max(4)
    };
    let width_tol = (total_w * 0.085).max(3.5);
    let center_tol = (total_w * 0.085).max(3.5);
    let z_tol = 0.11_f64;

    // Smooth row spans with a small 3-row median filter to reject single-pixel bevel steps.
    let smooth: Vec<(usize, f64, f64)> = (0..rows.len())
        .map(|i| {
            let lo = i.saturating_sub(1);
            let hi = (i + 1).min(rows.len() - 1);
            let mut ls: Vec<usize> = rows[lo..=hi].iter().map(|r| r.1).collect();
            let mut rs: Vec<usize> = rows[lo..=hi].iter().map(|r| r.2).collect();
            ls.sort_unstable();
            rs.sort_unstable();
            (rows[i].0, ls[ls.len() / 2] as f64, rs[rs.len() / 2] as f64)
        })
        .collect();

    // Group contiguous rows with similar front width/center AND optional side depth interval.
    let mut raw_bands: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    let mut ref_w = smooth[0].2 - smooth[0].1;
    let mut ref_c = 0.5 * (smooth[0].1 + smooth[0].2);
    let mut ref_zlo = side_z.map_or(-0.5, |s| s[0].0);
    let mut ref_zhi = side_z.map_or(0.5, |s| s[0].1);
    for i in 1..smooth.len() {
        let cw = smooth[i].2 - smooth[i].1;
        let cc = 0.5 * (smooth[i].1 + smooth[i].2);
        let z_jump = side_z.is_some_and(|s| {
            (s[i].0 - ref_zlo).abs() > z_tol || (s[i].1 - ref_zhi).abs() > z_tol
        });
        if (cw - ref_w).abs() > width_tol || (cc - ref_c).abs() > center_tol || z_jump {
            raw_bands.push((start, i));
            start = i;
            ref_w = cw;
            ref_c = cc;
            if let Some(s) = side_z {
                ref_zlo = s[i].0;
                ref_zhi = s[i].1;
            }
        } else {
            let n = (i - start + 1) as f64;
            ref_w += (cw - ref_w) / n;
            ref_c += (cc - ref_c) / n;
            if let Some(s) = side_z {
                ref_zlo += (s[i].0 - ref_zlo) / n;
                ref_zhi += (s[i].1 - ref_zhi) / n;
            }
        }
    }
    raw_bands.push((start, smooth.len()));

    // Merge narrow transition slivers into whichever adjacent neighbor has the closest
    // width + center + Z signature (rather than blindly swallowing wide bulges into narrow stems).
    let mut bands: Vec<(usize, usize)> = raw_bands;
    while bands.len() > 1 {
        let Some((idx, _)) = bands
            .iter()
            .enumerate()
            .filter(|(_, &(a, b))| b - a < min_band_rows)
            .min_by_key(|(_, &(a, b))| b - a)
        else {
            break;
        };
        let (a, b) = bands[idx];
        let (l_cur, r_cur) = band_median_lr(&smooth[a..b]);
        let w_cur = r_cur - l_cur;
        let c_cur = 0.5 * (l_cur + r_cur);
        let z_cur = side_z.map(|s| band_median_z(&s[a..b]));
        let diff_to = |ni: usize| -> f64 {
            let (na, nb) = bands[ni];
            let (ln, rn) = band_median_lr(&smooth[na..nb]);
            let mut d = ((rn - ln) - w_cur).abs() + (0.5 * (ln + rn) - c_cur).abs();
            if let (Some(s), Some((za, zb))) = (side_z, z_cur) {
                let (nza, nzb) = band_median_z(&s[na..nb]);
                d += ((nza - za).abs() + (nzb - zb).abs()) * total_w;
            }
            d
        };
        let merge_left = if idx == 0 {
            false
        } else if idx + 1 == bands.len() {
            true
        } else {
            diff_to(idx - 1) <= diff_to(idx + 1)
        };
        if merge_left {
            bands[idx - 1].1 = b;
            bands.remove(idx);
        } else {
            bands[idx + 1].0 = a;
            bands.remove(idx);
        }
    }
    // Cap at 8 cleanest tiers by merging adjacent bands with smallest combined front+side difference.
    while bands.len() > 8 {
        let mut merge_idx = 0usize;
        let mut best_diff = f64::INFINITY;
        for i in 0..bands.len() - 1 {
            let w0 = band_median_width(&smooth[bands[i].0..bands[i].1]);
            let w1 = band_median_width(&smooth[bands[i + 1].0..bands[i + 1].1]);
            let mut d = (w0 - w1).abs();
            if let Some(s) = side_z {
                let (za0, zb0) = band_median_z(&s[bands[i].0..bands[i].1]);
                let (za1, zb1) = band_median_z(&s[bands[i + 1].0..bands[i + 1].1]);
                d += ((za0 - za1).abs() + (zb0 - zb1).abs()) * total_w;
            }
            if d < best_diff {
                best_diff = d;
                merge_idx = i;
            }
        }
        bands[merge_idx].1 = bands[merge_idx + 1].1;
        bands.remove(merge_idx + 1);
    }

    // Merge adjacent bands that ended up statistically identical after sliver absorption.
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (a, b) in bands {
        if let Some(prev) = merged.last_mut() {
            let (l0, r0) = band_median_lr(&smooth[prev.0..prev.1]);
            let (l1, r1) = band_median_lr(&smooth[a..b]);
            let z_close = match side_z {
                Some(s) => {
                    let (za0, zb0) = band_median_z(&s[prev.0..prev.1]);
                    let (za1, zb1) = band_median_z(&s[a..b]);
                    (za0 - za1).abs() <= z_tol * 0.9 && (zb0 - zb1).abs() <= z_tol * 0.9
                }
                None => true,
            };
            if ((r0 - l0) - (r1 - l1)).abs() <= width_tol * 0.9
                && (0.5 * (l0 + r0) - 0.5 * (l1 + r1)).abs() <= center_tol * 0.9
                && z_close
            {
                prev.1 = b;
                continue;
            }
        }
        merged.push((a, b));
    }

    merged
        .into_iter()
        .map(|(a, b)| {
            let (xl, xr) = band_median_lr(&smooth[a..b]);
            let y_lo = smooth[a].0 as f64;
            let y_hi = (smooth[b - 1].0 + 1) as f64;
            let (z_lo_frac, z_hi_frac) = match side_z {
                Some(s) => {
                    let (za, zb) = band_median_z(&s[a..b]);
                    if zb > za + 0.03 {
                        (Some(round(za)), Some(round(zb)))
                    } else {
                        (Some(-0.5), Some(0.5))
                    }
                }
                None => (None, None),
            };
            let mut samples = Vec::new();
            for row in &smooth[a..b] {
                let y = row.0;
                let x_start = (xl.floor() as usize).min(w.saturating_sub(1));
                let x_end = (xr.ceil() as usize).min(w);
                for x in x_start..x_end {
                    if fg_mask[y * w + x] {
                        samples.push(rgb[(x as u32, y as u32)].0);
                    }
                }
            }
            Tier {
                x_lo_px: round(xl),
                x_hi_px: round(xr),
                y_lo_px: round(y_lo),
                y_hi_px: round(y_hi),
                color_rgb: median_rgb(&samples),
                z_lo_frac,
                z_hi_frac,
                runs_px: None,
                circular: None,
            }
        })
        .collect()
}

fn band_median_lr(slice: &[(usize, f64, f64)]) -> (f64, f64) {
    let mut ls: Vec<f64> = slice.iter().map(|s| s.1).collect();
    let mut rs: Vec<f64> = slice.iter().map(|s| s.2).collect();
    let m = slice.len() / 2;
    let l = *ls.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1;
    let r = *rs.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1;
    (l, r)
}

fn band_median_width(slice: &[(usize, f64, f64)]) -> f64 {
    let (l, r) = band_median_lr(slice);
    r - l
}

#[allow(clippy::too_many_arguments)]
fn detect_features(
    rgb: &RgbImage,
    fg_mask: &[bool],
    raw_fg: &[bool],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    fg_area: usize,
    tiers: &[Tier],
    color_split: Option<&ColorSplit>,
    body_rgb: [u8; 3],
    bg_rgb: [u8; 3],
    bg_thresh: f64,
) -> Vec<FeatureRegion> {
    let bh = y1.saturating_sub(y0).max(1) as f64;
    let y_split_px = color_split.map(|cs| y0 as f64 + (1.0 - cs.y_split_frac) * bh);

    // Precompute local reference shell RGB per row so contrasting sub-bands/tiers don't
    // spawn false full-band features while real dials, lenses, screens, and controls pop cleanly.
    let mut row_ref_rgb = vec![body_rgb; h];
    for y in y0..y1 {
        let fy = y as f64 + 0.5;
        if let (Some(cs), Some(ys)) = (color_split, y_split_px) {
            row_ref_rgb[y] = if fy < ys { cs.top_rgb } else { cs.bottom_rgb };
        } else if let Some(t) = tiers.iter().find(|t| fy >= t.y_lo_px && fy <= t.y_hi_px) {
            row_ref_rgb[y] = t.color_rgb;
        }
    }

    let inset = (((x1 - x0).min(y1 - y0)) / 24).clamp(2, 6);
    let mut interior_contrast = vec![false; w * h];
    for y in (y0 + inset)..y1.saturating_sub(inset) {
        let ref_c = row_ref_rgb[y];
        for x in (x0 + inset)..x1.saturating_sub(inset) {
            let i = y * w + x;
            if !fg_mask[i] {
                continue;
            }
            // Ensure pixel is strictly inside the eroded silhouette (away from anti-aliased edge).
            if !fg_mask[i - inset]
                || !fg_mask[i + inset]
                || !fg_mask[i - inset * w]
                || !fg_mask[i + inset * w]
            {
                continue;
            }
            let px = rgb[(x as u32, y as u32)].0;
            if !raw_fg[i] || rgb_dist(px, ref_c) >= 44.0 {
                interior_contrast[i] = true;
            }
        }
    }

    let min_feat_area = ((fg_area as f64 * 0.008) as usize).max(18);
    let max_feat_area = (fg_area as f64 * 0.45) as usize;
    let mut visited = vec![false; w * h];
    let mut q = VecDeque::new();
    let mut found: Vec<(usize, FeatureRegion)> = Vec::new();

    for y in (y0 + inset)..y1.saturating_sub(inset) {
        for x in (x0 + inset)..x1.saturating_sub(inset) {
            let seed = y * w + x;
            if !interior_contrast[seed] || visited[seed] {
                continue;
            }
            visited[seed] = true;
            q.push_back(seed);
            let mut area = 0usize;
            let mut hole_px = 0usize;
            let (mut fx0, mut fy0, mut fx1, mut fy1) = (w, h, 0usize, 0usize);
            let mut samples = Vec::new();
            let mut comp_pts: Vec<(usize, usize)> = Vec::new();
            while let Some(i) = q.pop_front() {
                let cx = i % w;
                let cy = i / w;
                area += 1;
                if !raw_fg[i] {
                    hole_px += 1;
                }
                fx0 = fx0.min(cx);
                fx1 = fx1.max(cx + 1);
                fy0 = fy0.min(cy);
                fy1 = fy1.max(cy + 1);
                comp_pts.push((cx, cy));
                samples.push(rgb[(cx as u32, cy as u32)].0);
                for n in [
                    (cx > 0).then(|| i - 1),
                    (cx + 1 < w).then(|| i + 1),
                    (cy > 0).then(|| i - w),
                    (cy + 1 < h).then(|| i + w),
                ]
                .into_iter()
                .flatten()
                {
                    if interior_contrast[n] && !visited[n] {
                        visited[n] = true;
                        q.push_back(n);
                    }
                }
            }
            let fw = fx1.saturating_sub(fx0);
            let fh = fy1.saturating_sub(fy0);
            if fw < 4 || fh < 4 {
                continue;
            }

            // Fill interior holes inside the local component bbox so dials/gauges/lenses
            // containing dark needles, tick marks, or specular glints classify cleanly as circular.
            let lw = fw + 2;
            let lh = fh + 2;
            let mut local = vec![false; lw * lh];
            for &(px, py) in &comp_pts {
                local[(py - fy0 + 1) * lw + (px - fx0 + 1)] = true;
            }
            let mut ext = vec![false; lw * lh];
            let mut lq = VecDeque::new();
            ext[0] = true;
            lq.push_back(0usize);
            while let Some(li) = lq.pop_front() {
                let lx = li % lw;
                let ly = li / lw;
                for n in [
                    (lx > 0).then(|| li - 1),
                    (lx + 1 < lw).then(|| li + 1),
                    (ly > 0).then(|| li - lw),
                    (ly + 1 < lh).then(|| li + lw),
                ]
                .into_iter()
                .flatten()
                {
                    if !local[n] && !ext[n] {
                        ext[n] = true;
                        lq.push_back(n);
                    }
                }
            }
            let mut filled_area = 0usize;
            let mut circ_inter = 0usize;
            let mut circ_union = 0usize;
            let ecx = (fw as f64 - 1.0) * 0.5;
            let ecy = (fh as f64 - 1.0) * 0.5;
            let erx = (fw as f64 * 0.5).max(1.0);
            let ery = (fh as f64 * 0.5).max(1.0);
            for ly in 0..fh {
                let dy = (ly as f64 - ecy) / ery;
                for lx in 0..fw {
                    let dx = (lx as f64 - ecx) / erx;
                    let inside_filled = !ext[(ly + 1) * lw + (lx + 1)];
                    let inside_ellipse = dx * dx + dy * dy <= 1.04;
                    if inside_filled {
                        filled_area += 1;
                    }
                    if inside_filled && inside_ellipse {
                        circ_inter += 1;
                    }
                    if inside_filled || inside_ellipse {
                        circ_union += 1;
                    }
                }
            }

            if filled_area < min_feat_area || filled_area > max_feat_area {
                continue;
            }
            let rect_fill = filled_area as f64 / (fw * fh) as f64;
            let aspect = (fw as f64 / fh as f64).min(fh as f64 / fw as f64);
            let circ_iou = circ_inter as f64 / circ_union.max(1) as f64;
            let circular = aspect >= 0.78
                && (0.64..=0.87).contains(&rect_fill)
                && circ_iou >= 0.74;
            if !circular && rect_fill < 0.55 {
                continue;
            }
            let color = median_rgb(&samples);
            let is_cutout =
                hole_px * 2 >= area && rgb_dist(color, bg_rgb) <= bg_thresh * 0.9;
            // A non-cutout flush feature must sit cleanly inside the foreground silhouette
            // so irregular connected blobs across width steps never protrude as background wings.
            if !is_cutout {
                let mut shape_px = 0usize;
                let mut shape_fg = 0usize;
                for ly in 0..fh {
                    let dy = (ly as f64 - ecy) / ery;
                    let gy = fy0 + ly;
                    for lx in 0..fw {
                        if circular {
                            let dx = (lx as f64 - ecx) / erx;
                            if dx * dx + dy * dy > 1.04 {
                                continue;
                            }
                        }
                        shape_px += 1;
                        if fg_mask[gy * w + (fx0 + lx)] {
                            shape_fg += 1;
                        }
                    }
                }
                let fg_cov = shape_fg as f64 / shape_px.max(1) as f64;
                if fg_cov < 0.88 {
                    continue;
                }
            }
            found.push((
                filled_area,
                FeatureRegion {
                    x_lo_px: fx0 as f64,
                    y_lo_px: fy0 as f64,
                    x_hi_px: fx1 as f64,
                    y_hi_px: fy1 as f64,
                    circular,
                    is_cutout,
                    color_rgb: color,
                    protrusion_z_frac: None,
                },
            ));
        }
    }

    found.sort_by_key(|(a, _)| std::cmp::Reverse(*a));
    found.into_iter().take(8).map(|(_, f)| f).collect()
}

/// Split tiers whose horizontal cross-sections contain multiple disjoint foreground runs
/// separated by genuine open background gaps (e.g. twin lugs, legs, arches, or U-handles),
/// cleanly bisecting mixed tiers at the exact transition row between gap-split and solid bands.
fn extract_tier_runs(tiers: &mut Vec<Tier>, rgb: &RgbImage, sil: &Silhouette, total_bw: f64) {
    let max_highlight_gap = (total_bw * 0.04).max(3.0).ceil() as usize;
    let min_run_w = (total_bw * 0.045).max(3.0);
    let min_open_gap = (total_bw * 0.16).max(6.0);
    let [bx0, _, bx1, _] = sil.bbox;

    let mut out: Vec<Tier> = Vec::with_capacity(tiers.len() + 4);
    for t in tiers.drain(..) {
        let y0 = (t.y_lo_px.floor() as usize).min(sil.h);
        let y1 = (t.y_hi_px.ceil() as usize).min(sil.h);
        let total_rows = y1.saturating_sub(y0);
        if total_rows < 4 {
            out.push(t);
            continue;
        }
        let mut row_split: Vec<Option<((f64, f64), (f64, f64))>> = Vec::with_capacity(total_rows);
        let mut row_outer: Vec<Option<(f64, f64)>> = Vec::with_capacity(total_rows);
        for y in y0..y1 {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let mut x = bx0;
            while x < bx1 {
                let idx = y * sil.w + x;
                if sil.fg_mask[idx] && sil.raw_fg[idx] {
                    let start = x;
                    while x < bx1 {
                        let ii = y * sil.w + x;
                        if sil.fg_mask[ii] && sil.raw_fg[ii] {
                            x += 1;
                        } else {
                            break;
                        }
                    }
                    if let Some(prev) = runs.last_mut() {
                        if start.saturating_sub(prev.1) <= max_highlight_gap {
                            prev.1 = x;
                            continue;
                        }
                    }
                    runs.push((start, x));
                } else {
                    x += 1;
                }
            }
            if let (Some(f), Some(l)) = (runs.first(), runs.last()) {
                row_outer.push(Some((f.0 as f64, l.1 as f64)));
            } else {
                row_outer.push(None);
            }
            let substantial: Vec<(usize, usize)> = runs
                .into_iter()
                .filter(|(a, b)| (b - a) as f64 >= min_run_w)
                .collect();
            if substantial.len() >= 2 {
                let first = substantial[0];
                let last = *substantial.last().unwrap();
                if (last.0.saturating_sub(first.1)) as f64 >= min_open_gap {
                    row_split.push(Some((
                        (first.0 as f64, first.1 as f64),
                        (last.0 as f64, last.1 as f64),
                    )));
                    continue;
                }
            }
            row_split.push(None);
        }

        let split_count = row_split.iter().filter(|r| r.is_some()).count();
        if split_count < 4 {
            out.push(t);
            continue;
        }

        // Group contiguous rows of `is_split` (filtering 1–2 row noise flickers).
        let mut flags: Vec<bool> = row_split.iter().map(|r| r.is_some()).collect();
        if flags.len() >= 3 {
            let orig = flags.clone();
            for i in 1..flags.len() - 1 {
                if orig[i - 1] == orig[i + 1] {
                    flags[i] = orig[i - 1];
                }
            }
        }
        let mut segs: Vec<(usize, usize, bool)> = Vec::new();
        let mut s_start = 0usize;
        for i in 1..=flags.len() {
            if i == flags.len() || flags[i] != flags[s_start] {
                segs.push((s_start, i, flags[s_start]));
                s_start = i;
            }
        }
        // Absorb tiny (< 4 row) slivers into neighbors.
        let mut clean_segs: Vec<(usize, usize, bool)> = Vec::new();
        for seg in segs {
            if seg.1 - seg.0 < 4 {
                if let Some(prev) = clean_segs.last_mut() {
                    prev.1 = seg.1;
                } else {
                    clean_segs.push(seg);
                }
            } else {
                if let Some(prev) = clean_segs.last_mut() {
                    if prev.1 - prev.0 < 4 {
                        prev.1 = seg.1;
                        prev.2 = seg.2;
                        continue;
                    }
                    if prev.2 == seg.2 {
                        prev.1 = seg.1;
                        continue;
                    }
                }
                clean_segs.push(seg);
            }
        }

        if clean_segs.len() == 1 {
            let mut single = t;
            if clean_segs[0].2 {
                let lefts: Vec<(f64, f64)> = row_split.iter().filter_map(|r| r.map(|v| v.0)).collect();
                let rights: Vec<(f64, f64)> = row_split.iter().filter_map(|r| r.map(|v| v.1)).collect();
                if lefts.len() >= 4 {
                    let (l0, r0) = band_median_z(&lefts);
                    let (l1, r1) = band_median_z(&rights);
                    if l1 - r0 >= total_bw * 0.14 && r0 - l0 >= min_run_w && r1 - l1 >= min_run_w {
                        single.runs_px = Some(vec![[round(l0), round(r0)], [round(l1), round(r1)]]);
                    }
                }
            }
            out.push(single);
        } else {
            for (a, b, is_sp) in clean_segs {
                let seg_y0 = (y0 + a) as f64;
                let seg_y1 = (y0 + b) as f64;
                let outer: Vec<(f64, f64)> = row_outer[a..b].iter().filter_map(|&v| v).collect();
                let (xl, xr) = if !outer.is_empty() {
                    band_median_z(&outer)
                } else {
                    (t.x_lo_px, t.x_hi_px)
                };
                let runs_px = if is_sp {
                    let lefts: Vec<(f64, f64)> = row_split[a..b].iter().filter_map(|r| r.map(|v| v.0)).collect();
                    let rights: Vec<(f64, f64)> = row_split[a..b].iter().filter_map(|r| r.map(|v| v.1)).collect();
                    if lefts.len() >= 4 {
                        let (l0, r0) = band_median_z(&lefts);
                        let (l1, r1) = band_median_z(&rights);
                        if l1 - r0 >= total_bw * 0.14 && r0 - l0 >= min_run_w && r1 - l1 >= min_run_w {
                            Some(vec![[round(l0), round(r0)], [round(l1), round(r1)]])
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                let mut samples = Vec::new();
                for y in (y0 + a)..(y0 + b) {
                    let x_start = (xl.floor() as usize).min(sil.w.saturating_sub(1));
                    let x_end = (xr.ceil() as usize).min(sil.w);
                    for x in x_start..x_end {
                        if sil.fg_mask[y * sil.w + x] && sil.raw_fg[y * sil.w + x] {
                            samples.push(rgb[(x as u32, y as u32)].0);
                        }
                    }
                }
                out.push(Tier {
                    x_lo_px: round(xl),
                    x_hi_px: round(xr),
                    y_lo_px: round(seg_y0),
                    y_hi_px: round(seg_y1),
                    color_rgb: if samples.is_empty() { t.color_rgb } else { median_rgb(&samples) },
                    z_lo_frac: t.z_lo_frac,
                    z_hi_frac: t.z_hi_frac,
                    runs_px,
                    circular: None,
                });
            }
        }
    }
    *tiers = out;
}

/// Detect when a contiguous block of single-run central tiers approximates a circular disc
/// (e.g. round dial/watch case flanked by narrower lugs or brackets) and collapse it into
/// a single crisp `circular = true` cylinder (`cz`).
fn collapse_circular_core(
    tiers: &mut Vec<Tier>,
    rgb: &RgbImage,
    sil: &Silhouette,
    total_bh: f64,
) {
    // Find longest contiguous block of single-run tiers (`runs_px.is_none()`).
    let (mut best_a, mut best_b) = (0usize, 0usize);
    let mut cur_a = 0usize;
    for i in 0..=tiers.len() {
        let is_single = i < tiers.len() && tiers[i].runs_px.is_none();
        if !is_single {
            if i.saturating_sub(cur_a) > best_b.saturating_sub(best_a) {
                best_a = cur_a;
                best_b = i;
            }
            cur_a = i + 1;
        }
    }
    let mut did_collapse = false;
    let flanked_by_split = best_a > 0 || best_b < tiers.len();
    if best_b.saturating_sub(best_a) >= if flanked_by_split { 1 } else { 2 } {
        let y_a = tiers[best_a].y_lo_px;
        let y_b = tiers[best_b - 1].y_hi_px;
        let ch = y_b - y_a;
        let x_min = tiers[best_a..best_b]
            .iter()
            .map(|t| t.x_lo_px)
            .fold(f64::INFINITY, f64::min);
        let x_max = tiers[best_a..best_b]
            .iter()
            .map(|t| t.x_hi_px)
            .fold(f64::NEG_INFINITY, f64::max);
        let cw = (x_max - x_min).max(1.0);
        let aspect = cw / ch.max(1.0);
        if ch >= total_bh * 0.42 && (0.76..=1.32).contains(&aspect) {
            if let Some(core) = fit_circular_tier(tiers, best_a, best_b, rgb, sil) {
                tiers.splice(best_a..best_b, std::iter::once(core));
                did_collapse = true;
            }
        }
    }
    if did_collapse {
        return;
    }
    // Also detect any isolated wider circular head (1..=3 contiguous tiers) flanked above and below
    // by narrower stems (e.g. a watch head between narrow straps, round gauge on a post, or knob on a handle).
    if tiers.len() >= 3 {
        let mut a = 1usize;
        while a + 1 < tiers.len() {
            if tiers[a].runs_px.is_some() || tiers[a].circular == Some(true) {
                a += 1;
                continue;
            }
            let w_prev = tiers[a - 1].x_hi_px - tiers[a - 1].x_lo_px;
            let mut matched: Option<(usize, Tier)> = None;
            let max_b = (a + 3).min(tiers.len() - 1);
            for b in (a + 1)..=max_b {
                if tiers[b - 1].runs_px.is_some() || tiers[b - 1].circular == Some(true) {
                    break;
                }
                let w_next = tiers[b].x_hi_px - tiers[b].x_lo_px;
                let max_w = tiers[a..b]
                    .iter()
                    .map(|t| t.x_hi_px - t.x_lo_px)
                    .fold(0.0_f64, f64::max);
                let min_w = tiers[a..b]
                    .iter()
                    .map(|t| t.x_hi_px - t.x_lo_px)
                    .fold(f64::INFINITY, f64::min);
                let ch = (tiers[b - 1].y_hi_px - tiers[a].y_lo_px).max(1.0);
                let aspect = max_w / ch;
                if max_w >= w_prev * 1.24
                    && max_w >= w_next * 1.24
                    && min_w >= w_prev.min(w_next) * 1.12
                    && (0.70..=1.42).contains(&aspect)
                {
                    if let Some(mut core) = fit_circular_tier(tiers, a, b, rgb, sil) {
                        // Preserve full Z-thickness of the bulge when multi-tier side depth spans it.
                        let zs: Vec<(f64, f64)> = tiers[a..b]
                            .iter()
                            .filter_map(|t| t.z_lo_frac.zip(t.z_hi_frac))
                            .collect();
                        if zs.len() >= 2 {
                            let zlo = zs.iter().map(|z| z.0).fold(f64::INFINITY, f64::min);
                            let zhi = zs.iter().map(|z| z.1).fold(f64::NEG_INFINITY, f64::max);
                            core.z_lo_frac = Some(round(zlo));
                            core.z_hi_frac = Some(round(zhi));
                        }
                        matched = Some((b, core));
                        break;
                    }
                }
            }
            if let Some((b, core)) = matched {
                tiers.splice(a..b, std::iter::once(core));
                a += 1;
            } else {
                a += 1;
            }
        }
    }
}

fn fit_circular_tier(
    tiers: &[Tier],
    best_a: usize,
    best_b: usize,
    rgb: &RgbImage,
    sil: &Silhouette,
) -> Option<Tier> {
    let y_a = tiers[best_a].y_lo_px;
    let y_b = tiers[best_b - 1].y_hi_px;
    let ch = (y_b - y_a).max(1.0);
    let x_min = tiers[best_a..best_b]
        .iter()
        .map(|t| t.x_lo_px)
        .fold(f64::INFINITY, f64::min);
    let x_max = tiers[best_a..best_b]
        .iter()
        .map(|t| t.x_hi_px)
        .fold(f64::NEG_INFINITY, f64::max);
    let cw = (x_max - x_min).max(1.0);

    let ix0 = (x_min.floor() as usize).min(sil.w);
    let ix1 = (x_max.ceil() as usize).min(sil.w);
    let iy0 = (y_a.floor() as usize).min(sil.h);
    let iy1 = (y_b.ceil() as usize).min(sil.h);
    let stride = (((iy1 - iy0) / 80).max(1)) as usize;

    let mut fg_cnt = 0usize;
    let mut box_cnt = 0usize;
    for y in (iy0..iy1).step_by(stride) {
        for x in (ix0..ix1).step_by(stride) {
            box_cnt += 1;
            if sil.fg_mask[y * sil.w + x] {
                fg_cnt += 1;
            }
        }
    }
    let rect_iou = fg_cnt as f64 / box_cnt.max(1) as f64;

    let cy = 0.5 * (y_a + y_b);
    let base_r = 0.5 * ch.min(cw);
    let mut cx_cands: Vec<f64> = vec![
        0.5 * (x_min + x_max),
        x_min + base_r,
        x_max - base_r,
    ];
    if best_a > 0 {
        let prev = &tiers[best_a - 1];
        cx_cands.push(0.5 * (prev.x_lo_px + prev.x_hi_px));
    }
    if best_b < tiers.len() {
        let next = &tiers[best_b];
        cx_cands.push(0.5 * (next.x_lo_px + next.x_hi_px));
    }
    for k in 0..=4 {
        let f = k as f64 / 4.0;
        let lo = (x_min + base_r * 0.85).min(0.5 * (x_min + x_max));
        let hi = (x_max - base_r * 0.85).max(0.5 * (x_min + x_max));
        cx_cands.push(lo + (hi - lo) * f);
    }
    let mut best_iou = 0.0f64;
    let mut best_cx = 0.5 * (x_min + x_max);
    let mut best_r = base_r;
    for &cx in &cx_cands {
        for scale in [0.92, 0.96, 1.00, 1.04, 1.08, 1.12] {
            let r = (base_r * scale).min(cw * 0.52);
            let r2 = r * r;
            let mut inter = 0usize;
            let mut union = 0usize;
            for y in (iy0..iy1).step_by(stride) {
                let dy = y as f64 - cy;
                for x in (ix0..ix1).step_by(stride) {
                    let dx = x as f64 - cx;
                    let in_c = dx * dx + dy * dy <= r2;
                    let in_fg = sil.fg_mask[y * sil.w + x];
                    if in_c && in_fg {
                        inter += 1;
                    }
                    if in_c || in_fg {
                        union += 1;
                    }
                }
            }
            let iou = inter as f64 / union.max(1) as f64;
            if iou > best_iou {
                best_iou = iou;
                best_cx = cx;
                best_r = r;
            }
        }
    }

    if best_iou < 0.78 || best_iou < rect_iou + 0.035 {
        return None;
    }

    let z_pairs: Vec<(f64, f64)> = tiers[best_a..best_b]
        .iter()
        .filter_map(|t| t.z_lo_frac.zip(t.z_hi_frac))
        .collect();
    let (z_lo_frac, z_hi_frac) = if !z_pairs.is_empty() {
        let (a, b) = band_median_z(&z_pairs);
        (Some(round(a)), Some(round(b)))
    } else {
        (None, None)
    };
    let mut samples = Vec::new();
    let r2 = best_r * best_r;
    for y in (iy0..iy1).step_by(stride) {
        let dy = y as f64 - cy;
        for x in (ix0..ix1).step_by(stride) {
            let dx = x as f64 - best_cx;
            if dx * dx + dy * dy <= r2 && sil.fg_mask[y * sil.w + x] {
                samples.push(rgb[(x as u32, y as u32)].0);
            }
        }
    }

    Some(Tier {
        x_lo_px: round((best_cx - best_r).max(0.0)),
        x_hi_px: round((best_cx + best_r).min(sil.w as f64)),
        y_lo_px: round(y_a),
        y_hi_px: round(y_b),
        color_rgb: median_rgb(&samples),
        z_lo_frac,
        z_hi_frac,
        runs_px: None,
        circular: Some(true),
    })
}

/// Fast Circle Hough gradient-ring detector anchored to a side-protruding tier's measured
/// vertical diameter `th`, scanning slightly beyond color-split tier borders so concentric outer
/// barrels/bezels are never clipped in favor of smaller inner openings.
fn detect_circle_in_band(
    gray: &GrayImage,
    rgb: &RgbImage,
    sil_bbox: [usize; 4],
    t: &Tier,
) -> Option<FeatureRegion> {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let [sx0, sy0, sx1, sy1] = sil_bbox;
    let tw = (t.x_hi_px - t.x_lo_px).max(1.0);
    let th = (t.y_hi_px - t.y_lo_px).max(1.0);
    if th < 20.0 || tw < 24.0 {
        return None;
    }

    // Pad vertical scan window slightly into adjacent tiers (clamped to full silhouette bbox)
    // so outer circular barrels crossing a color-split seam keep full top/bottom arc support.
    let y_pad = (th * 0.16).max(10.0);
    let scan_y_lo = (t.y_lo_px - y_pad).max(sy0 as f64);
    let scan_y_hi = (t.y_hi_px + y_pad).min(sy1 as f64);
    let x0 = (t.x_lo_px.floor() as usize).clamp(1, w.saturating_sub(2));
    let x1 = (t.x_hi_px.ceil() as usize).clamp(x0 + 2, w.saturating_sub(1));
    let y0 = (scan_y_lo.floor() as usize).clamp(1, h.saturating_sub(2));
    let y1 = (scan_y_hi.ceil() as usize).clamp(y0 + 2, h.saturating_sub(1));

    let stride = ((th / 96.0).floor() as usize).max(1);
    // Anchor radius search around the side-measured protrusion vertical span (`2*r ≈ th`),
    // avoiding tiny concentric inner openings (`r = 0.34*th`) when the real outer barrel is ~0.50*th.
    let r_min = (th * 0.42).max(8.0);
    let r_max = (th * 0.56).min(tw * 0.44);
    if r_max <= r_min + 2.0 {
        return None;
    }
    let n_r = 13usize;
    let radii: Vec<f64> = (0..n_r)
        .map(|i| r_min + (r_max - r_min) * (i as f64 / (n_r - 1) as f64))
        .collect();
    let dr = (r_max - r_min) / (n_r - 1) as f64;

    let cell = (th / 32.0).max(2.0);
    let scan_h = (scan_y_hi - scan_y_lo).max(th);
    let gx_n = ((tw / cell).ceil() as usize).max(4);
    let gy_n = ((scan_h / cell).ceil() as usize).max(4);
    let mut acc = vec![0u32; n_r * gy_n * gx_n];

    let mut edges: Vec<(f64, f64, f64, f64)> = Vec::new();
    for y in (y0..y1).step_by(stride) {
        for x in (x0..x1).step_by(stride) {
            let p = |px: usize, py: usize| gray.get_pixel(px as u32, py as u32).0[0] as f64;
            let gx = -p(x - 1, y - 1) + p(x + 1, y - 1)
                - 2.0 * p(x - 1, y)
                + 2.0 * p(x + 1, y)
                - p(x - 1, y + 1)
                + p(x + 1, y + 1);
            let gy = -p(x - 1, y - 1)
                - 2.0 * p(x, y - 1)
                - p(x + 1, y - 1)
                + p(x - 1, y + 1)
                + 2.0 * p(x, y + 1)
                + p(x + 1, y + 1);
            let mag = gx.hypot(gy);
            if mag < 32.0 {
                continue;
            }
            let nx = gx / mag;
            let ny = gy / mag;
            edges.push((x as f64, y as f64, nx, ny));
            for (ri, &r) in radii.iter().enumerate() {
                for sign in [-1.0_f64, 1.0_f64] {
                    let cx = x as f64 + sign * nx * r;
                    let cy = y as f64 + sign * ny * r;
                    if cx >= t.x_lo_px + r * 0.65
                        && cx <= t.x_hi_px - r * 0.65
                        && cy >= t.y_lo_px + th * 0.25
                        && cy <= t.y_hi_px - th * 0.25
                    {
                        let bx = (((cx - t.x_lo_px) / cell) as usize).min(gx_n - 1);
                        let by = (((cy - scan_y_lo) / cell) as usize).min(gy_n - 1);
                        acc[(ri * gy_n + by) * gx_n + bx] += 1;
                    }
                }
            }
        }
    }
    if edges.len() < 32 {
        return None;
    }

    // Collect top peaks across all radius bins (including top-per-radius so large outer rings
    // are always evaluated alongside high-contrast concentric inner rings).
    let mut ranked: Vec<(u32, usize, usize, usize)> = Vec::new();
    for ri in 0..n_r {
        let mut r_best: Vec<(u32, usize, usize)> = Vec::new();
        for by in 0..gy_n {
            for bx in 0..gx_n {
                let v = acc[(ri * gy_n + by) * gx_n + bx];
                if v >= 10 {
                    r_best.push((v, by, bx));
                }
            }
        }
        r_best.sort_by_key(|e| std::cmp::Reverse(e.0));
        for (v, by, bx) in r_best.into_iter().take(4) {
            ranked.push((v, ri, by, bx));
        }
    }
    ranked.sort_by_key(|e| std::cmp::Reverse(e.0));

    let target_cy = 0.5 * (t.y_lo_px + t.y_hi_px);
    let band_tol = (cell * 1.15).max(3.0);
    let eval_circle = |cx: f64, cy: f64, r: f64| -> (usize, u32) {
        let mut sectors = [false; 16];
        let mut aligned = 0u32;
        for &(ex, ey, nx, ny) in &edges {
            let dx = ex - cx;
            let dy = ey - cy;
            let dist = dx.hypot(dy);
            if (dist - r).abs() <= band_tol && dist > 1.0 {
                let align = ((dx * nx + dy * ny) / dist).abs();
                if align >= 0.72 {
                    aligned += 1;
                    let ang = dy.atan2(dx) + std::f64::consts::PI;
                    let sec = (((ang / std::f64::consts::TAU) * 16.0).floor() as usize) % 16;
                    sectors[sec] = true;
                }
            }
        }
        (sectors.iter().filter(|&&b| b).count(), aligned)
    };

    let mut best_cand: Option<(f64, f64, f64, f64)> = None;
    for &(_, ri, by, bx) in ranked.iter().take(48) {
        let cx = t.x_lo_px + (bx as f64 + 0.5) * cell;
        let cy = scan_y_lo + (by as f64 + 0.5) * cell;
        let r = radii[ri];
        let (hits, aligned) = eval_circle(cx, cy, r);
        if hits < 10 {
            continue;
        }
        let diam_err = ((2.0 * r - th).abs() / th).clamp(0.0, 1.0);
        let cy_err = ((cy - target_cy).abs() / th).clamp(0.0, 1.0);
        // Prefer full outer barrels matching the side-measured vertical diameter `2*r ≈ th`
        // while allowing 2-3 low-contrast top/bottom sectors where silver-on-silver rims blend.
        let score = (hits.min(13) as f64) * 1.6
            + (hits as f64) * 0.25
            + (aligned as f64).ln_1p() * 1.15
            + (r / r_max) * 3.0
            - diam_err * 9.0
            - cy_err * 5.0;
        if best_cand.as_ref().is_none_or(|b| score > b.0) {
            best_cand = Some((score, cx, cy, r));
        }
    }
    let (_, mut best_cx, mut best_cy, mut best_r) = best_cand?;

    // Local sub-cell refinement for <= 2 px center and radius lock.
    let step_xy = (cell * 0.35).max(1.0);
    let step_r = (dr * 0.45).max(1.0);
    let mut best_ref_score = f64::NEG_INFINITY;
    let (base_cx, base_cy, base_r) = (best_cx, best_cy, best_r);
    for iy in -2..=2 {
        let cy = base_cy + iy as f64 * step_xy;
        for ix in -2..=2 {
            let cx = base_cx + ix as f64 * step_xy;
            for ir in -1..=1 {
                let r = (base_r + ir as f64 * step_r).clamp(r_min, r_max);
                let (hits, aligned) = eval_circle(cx, cy, r);
                if hits < 10 {
                    continue;
                }
                let diam_err = ((2.0 * r - th).abs() / th).clamp(0.0, 1.0);
                let cy_err = ((cy - target_cy).abs() / th).clamp(0.0, 1.0);
                let s = (hits.min(13) as f64) * 1.6
                    + (hits as f64) * 0.25
                    + (aligned as f64).ln_1p() * 1.15
                    + (r / r_max) * 3.0
                    - diam_err * 9.0
                    - cy_err * 5.0;
                if s > best_ref_score {
                    best_ref_score = s;
                    best_cx = cx;
                    best_cy = cy;
                    best_r = r;
                }
            }
        }
    }

    let mut samples = Vec::new();
    let ix0 = ((best_cx - best_r).floor().max(0.0) as usize).min(w);
    let ix1 = ((best_cx + best_r).ceil().min(w as f64) as usize).min(w);
    let iy0 = ((best_cy - best_r).floor().max(0.0) as usize).min(h);
    let iy1 = ((best_cy + best_r).ceil().min(h as f64) as usize).min(h);
    let r2 = best_r * best_r;
    for y in (iy0..iy1).step_by(stride) {
        let dy = y as f64 - best_cy;
        for x in (ix0..ix1).step_by(stride) {
            let dx = x as f64 - best_cx;
            if dx * dx + dy * dy <= r2 {
                samples.push(rgb[(x as u32, y as u32)].0);
            }
        }
    }
    Some(FeatureRegion {
        x_lo_px: round((best_cx - best_r).max(sx0 as f64)),
        y_lo_px: round((best_cy - best_r).max(sy0 as f64)),
        x_hi_px: round((best_cx + best_r).min(sx1 as f64)),
        y_hi_px: round((best_cy + best_r).min(sy1 as f64)),
        circular: true,
        is_cutout: false,
        color_rgb: median_rgb(&samples),
        protrusion_z_frac: None,
    })
}

/// Detect thin localized forward cantilevers (e.g., spouts, handles, triggers, levers)
/// that stick forward in the side view (`raw_z_hi > tier_z_hi + 0.14`) over a compact vertical
/// band (3%–30% of silhouette height) where median tier smoothing pruned them from the chassis.
/// Locates the horizontal attachment span via front-view color contrast against the host tier.
#[allow(clippy::too_many_arguments)]
fn detect_side_cantilevers(
    row_spans: &[(usize, usize, usize)],
    outer_front_z: &[f64],
    tiers: &[Tier],
    rgb: &RgbImage,
    sil: &Silhouette,
    bw: f64,
    bh: f64,
) -> Vec<(FeatureRegion, usize, f64)> {
    let fg_mask = &sil.fg_mask;
    let w = sil.w;
    if tiers.len() < 2 || row_spans.len() != outer_front_z.len() || row_spans.is_empty() {
        return Vec::new();
    }
    let find_tier = |y: f64| -> usize {
        tiers
            .iter()
            .position(|t| y >= t.y_lo_px && y <= t.y_hi_px)
            .unwrap_or_else(|| {
                tiers
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        let da = (0.5 * (a.y_lo_px + a.y_hi_px) - y).abs();
                        let db = (0.5 * (b.y_lo_px + b.y_hi_px) - y).abs();
                        da.total_cmp(&db)
                    })
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            })
    };
    let max_tier_zhi = tiers
        .iter()
        .filter_map(|t| t.z_hi_frac)
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_tier_zhi.is_finite() {
        return Vec::new();
    }
    // Flag scanlines protruding forward past BOTH their own host tier AND the overall max tier
    // front (or significantly past a recessed interior alcove tier).
    let mut active = vec![false; row_spans.len()];
    for (r, &(y, _, _)) in row_spans.iter().enumerate() {
        let ti = find_tier(y as f64);
        let tz = tiers[ti].z_hi_frac.unwrap_or(0.5);
        let raw_zhi = outer_front_z[r];
        if raw_zhi - tz >= 0.14 && raw_zhi - max_tier_zhi >= 0.08 {
            active[r] = true;
        }
    }
    // Bridge 1–2px micro-gaps inside a protruding band.
    for r in 1..active.len().saturating_sub(1) {
        if !active[r] && active[r - 1] && active[r + 1] {
            active[r] = true;
        }
    }

    // Collect contiguous bands `[r0, r1]` with compact vertical thickness.
    let mut best: Option<(usize, usize, f64, f64)> = None; // (r0, r1, band_z_hi, score)
    let mut r = 0usize;
    while r < active.len() {
        if !active[r] {
            r += 1;
            continue;
        }
        let r0 = r;
        while r + 1 < active.len() && active[r + 1] {
            r += 1;
        }
        let r1 = r;
        r += 1;
        let band_h = (row_spans[r1].0 as f64 + 1.0) - row_spans[r0].0 as f64;
        if band_h < 8.0 || band_h < bh * 0.03 || band_h > bh * 0.30 {
            continue;
        }
        let mut zhis: Vec<f64> = (r0..=r1).map(|i| outer_front_z[i]).collect();
        zhis.sort_by(|a, b| a.total_cmp(b));
        let p75 = zhis[(zhis.len() * 3) / 4];
        let band_cy = 0.5 * (row_spans[r0].0 as f64 + row_spans[r1].0 as f64 + 1.0);
        let host_ti = find_tier(band_cy);
        let host_zhi = tiers[host_ti].z_hi_frac.unwrap_or(0.5);
        let excess = p75 - host_zhi;
        if excess < 0.14 {
            continue;
        }
        let score = band_h * excess;
        if best.map_or(true, |b| score > b.3) {
            best = Some((r0, r1, p75, score));
        }
    }

    let Some((r0, r1, band_z_hi, _)) = best else {
        return Vec::new();
    };
    let y_lo = row_spans[r0].0 as f64;
    let y_hi = row_spans[r1].0 as f64 + 1.0;
    let band_cy = 0.5 * (y_lo + y_hi);
    let host_ti = find_tier(band_cy);
    let host = &tiers[host_ti];
    let raw_tw = (host.x_hi_px - host.x_lo_px).max(1.0);
    // Inset 12% from outer silhouette edges so background anti-aliasing or rim highlights
    // never hijack the horizontal attachment search of an interior front cantilever.
    let edge_pad = raw_tw * 0.12;
    let tx0 = ((host.x_lo_px + edge_pad).ceil() as usize).min(w.saturating_sub(1));
    let tx1 = ((host.x_hi_px - edge_pad).floor() as usize).clamp(tx0 + 1, w);
    let tw = (tx1 - tx0) as f64;

    // Localize the horizontal anchor `[fx0, fx1]` on the front view via per-column contrast
    // against the host tier's median RGB, ignoring bright near-background rim pixels.
    let mut col_e = vec![0.0f64; tx1 - tx0];
    let y0u = row_spans[r0].0;
    let y1u = row_spans[r1].0 + 1;
    let host_mid = 0.5 * (host.x_lo_px + host.x_hi_px);
    for (ci, x) in (tx0..tx1).enumerate() {
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for y in y0u..y1u {
            if fg_mask[y * w + x] {
                let px = rgb[(x as u32, y as u32)].0;
                // Skip pixels close to studio background (e.g. open alcove gaps or edge halos).
                if rgb_dist(px, sil.bg_rgb) < sil.thresh * 1.35 {
                    continue;
                }
                sum += rgb_dist(px, host.color_rgb);
                cnt += 1;
            }
        }
        if cnt > 0 {
            // Mild Gaussian centrality prior (0.85..1.0) breaks ties in favor of central mounts
            // while still allowing genuinely off-center high-contrast cantilevers to win.
            let dx_norm = ((x as f64 - host_mid) / (0.5 * raw_tw)).abs().min(1.0);
            let prior = 1.0 - 0.15 * dx_norm * dx_norm;
            col_e[ci] = (sum / cnt as f64) * prior;
        }
    }
    let rad = ((tw * 0.03).round() as usize).max(2);
    let mut smooth = vec![0.0f64; col_e.len()];
    for i in 0..col_e.len() {
        let a = i.saturating_sub(rad);
        let b = (i + rad + 1).min(col_e.len());
        smooth[i] = col_e[a..b].iter().sum::<f64>() / (b - a) as f64;
    }
    let (peak_i, &peak_v) = smooth
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap_or((smooth.len() / 2, &0.0));
    let min_w = (bw * 0.07).max(6.0);
    let max_w = (bw * 0.36).max(min_w + 4.0);
    let (fx0, fx1) = if peak_v >= 16.0 {
        let thr = peak_v * 0.45;
        let mut lo = peak_i;
        while lo > 0 && smooth[lo - 1] >= thr {
            lo -= 1;
        }
        let mut hi = peak_i;
        while hi + 1 < smooth.len() && smooth[hi + 1] >= thr {
            hi += 1;
        }
        let mut x_a = (tx0 + lo) as f64;
        let mut x_b = (tx0 + hi + 1) as f64;
        let span = x_b - x_a;
        let mid = 0.5 * (x_a + x_b);
        if span < min_w {
            x_a = (mid - 0.5 * min_w).max(host.x_lo_px);
            x_b = (mid + 0.5 * min_w).min(host.x_hi_px);
        } else if span > max_w {
            x_a = (mid - 0.5 * max_w).max(host.x_lo_px);
            x_b = (mid + 0.5 * max_w).min(host.x_hi_px);
        }
        (x_a, x_b)
    } else {
        let mid = 0.5 * (host.x_lo_px + host.x_hi_px);
        let hw = 0.5 * (bw * 0.14).clamp(min_w, max_w);
        ((mid - hw).max(host.x_lo_px), (mid + hw).min(host.x_hi_px))
    };

    let mut samples = Vec::new();
    for y in y0u..y1u {
        for x in (fx0.floor() as usize)..(fx1.ceil() as usize).min(w) {
            if fg_mask[y * w + x] {
                samples.push(rgb[(x as u32, y as u32)].0);
            }
        }
    }
    let color_rgb = if samples.is_empty() {
        host.color_rgb
    } else {
        median_rgb(&samples)
    };
    let fw = (fx1 - fx0).max(2.0);
    let fh = (y_hi - y_lo).max(2.0);
    let aspect = fw / fh;
    let circular = (0.55..=1.85).contains(&aspect);
    vec![(
        FeatureRegion {
            x_lo_px: round(fx0),
            y_lo_px: round(y_lo),
            x_hi_px: round(fx1),
            y_hi_px: round(y_hi),
            circular,
            is_cutout: false,
            color_rgb,
            protrusion_z_frac: None,
        },
        host_ti,
        band_z_hi,
    )]
}

/// Lift forward Z-protrusions on interior tiers into localized front features instead of
/// extruding the full chassis width forward.
fn lift_localized_protrusions(
    gray: &GrayImage,
    rgb: &RgbImage,
    sil_bbox: [usize; 4],
    tiers: &mut [Tier],
    features: &mut Vec<FeatureRegion>,
) {
    if tiers.len() < 3 {
        return;
    }
    for ti in 1..tiers.len() - 1 {
        let (Some(zlo), Some(zhi)) = (tiers[ti].z_lo_frac, tiers[ti].z_hi_frac) else {
            continue;
        };
        let (Some(prev_zlo), Some(prev_zhi)) = (tiers[ti - 1].z_lo_frac, tiers[ti - 1].z_hi_frac) else {
            continue;
        };
        let (Some(next_zlo), Some(next_zhi)) = (tiers[ti + 1].z_lo_frac, tiers[ti + 1].z_hi_frac) else {
            continue;
        };
        let host_z_lo = prev_zlo.min(next_zlo);
        let host_z_hi = prev_zhi.max(next_zhi);
        let eff_z_lo = zlo.min(host_z_lo);
        let excess_z = zhi - host_z_hi;
        if excess_z < 0.18 || host_z_hi <= eff_z_lo + 0.08 {
            continue;
        }
        let t = &tiers[ti];
        let tw = (t.x_hi_px - t.x_lo_px).max(1.0);
        let th = (t.y_hi_px - t.y_lo_px).max(1.0);

        // First check if an existing front feature spans nearly all of this tier's vertical band
        // (requiring >= 72% vertical span so small concentric inner holes never hijack an outer barrel).
        let mut matched_idx = None;
        for (fi, f) in features.iter().enumerate() {
            if f.is_cutout || f.protrusion_z_frac.is_some() {
                continue;
            }
            let ov_y = (f.y_hi_px.min(t.y_hi_px) - f.y_lo_px.max(t.y_lo_px)).max(0.0);
            let fw = f.x_hi_px - f.x_lo_px;
            if ov_y >= th * 0.72 && fw <= tw * 0.72 {
                matched_idx = Some(fi);
                break;
            }
        }

        if let Some(fi) = matched_idx {
            features[fi].protrusion_z_frac = Some(round(excess_z));
            tiers[ti].z_lo_frac = Some(round(eff_z_lo));
            tiers[ti].z_hi_frac = Some(round(host_z_hi));
        } else if let Some(mut circ) = detect_circle_in_band(gray, rgb, sil_bbox, t) {
            circ.protrusion_z_frac = Some(round(excess_z));
            // Drop any smaller features fully contained inside the lifted circular protrusion
            features.retain(|f| {
                !(f.x_lo_px >= circ.x_lo_px - 4.0
                    && f.x_hi_px <= circ.x_hi_px + 4.0
                    && f.y_lo_px >= circ.y_lo_px - 4.0
                    && f.y_hi_px <= circ.y_hi_px + 4.0)
            });
            features.push(circ);
            tiers[ti].z_lo_frac = Some(round(eff_z_lo));
            tiers[ti].z_hi_frac = Some(round(host_z_hi));
        }
    }
}

/// Extract a guaranteed-simple CCW normalized plan-view `(x, z)` contour in `[-0.5, 0.5]^2`
/// from `--top` when the plan silhouette is meaningfully non-rectangular (`rect_iou < 0.94`).
fn extract_top_contour(top_sil: &Silhouette) -> Option<Vec<[f64; 2]>> {
    let [tx0, ty0, tx1, ty1] = top_sil.bbox;
    let tbw = (tx1 - tx0).max(1) as f64;
    let tbh = (ty1 - ty0).max(1) as f64;
    let rect_iou = top_sil.area as f64 / (tbw * tbh);
    if rect_iou >= 0.94 {
        return None;
    }

    // Collect boundary pixels of the top silhouette.
    let mut bpts: Vec<[f64; 2]> = Vec::new();
    for y in ty0..ty1 {
        for x in tx0..tx1 {
            let i = y * top_sil.w + x;
            if !top_sil.fg_mask[i] {
                continue;
            }
            let is_edge = x == tx0
                || x + 1 == tx1
                || y == ty0
                || y + 1 == ty1
                || !top_sil.fg_mask[i - 1]
                || !top_sil.fg_mask[i + 1]
                || !top_sil.fg_mask[i - top_sil.w]
                || !top_sil.fg_mask[i + top_sil.w];
            if is_edge {
                let nx = ((x as f64 + 0.5) - 0.5 * (tx0 as f64 + tx1 as f64)) / tbw;
                let nz = ((y as f64 + 0.5) - 0.5 * (ty0 as f64 + ty1 as f64)) / tbh;
                bpts.push([nx, nz]);
            }
        }
    }
    if bpts.len() < 8 {
        return None;
    }

    // Andrew's monotone-chain convex hull (guaranteed simple, zero self-intersections).
    bpts.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower: Vec<[f64; 2]> = Vec::new();
    for &p in &bpts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<[f64; 2]> = Vec::new();
    for &p in bpts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    let mut hull = lower;
    hull.extend(upper);
    if hull.len() < 4 {
        return None;
    }

    // Simplify hull by dropping vertices whose chord edge is < 0.055 or collinear, capping at 24 verts.
    let mut simp: Vec<[f64; 2]> = Vec::new();
    for p in hull {
        if let Some(&last) = simp.last() {
            if (p[0] - last[0]).hypot(p[1] - last[1]) < 0.055 {
                continue;
            }
        }
        simp.push(p);
    }
    while simp.len() >= 2 {
        let a = simp[0];
        let b = *simp.last().unwrap();
        if (a[0] - b[0]).hypot(a[1] - b[1]) < 0.055 {
            simp.pop();
        } else {
            break;
        }
    }
    while simp.len() > 24 {
        // Remove vertex forming smallest triangle area with its neighbors
        let n = simp.len();
        let mut drop_i = 0usize;
        let mut min_area = f64::INFINITY;
        for i in 0..n {
            let p0 = simp[(i + n - 1) % n];
            let p1 = simp[i];
            let p2 = simp[(i + 1) % n];
            let a = cross(p0, p1, p2).abs();
            if a < min_area {
                min_area = a;
                drop_i = i;
            }
        }
        simp.remove(drop_i);
    }
    if simp.len() < 4 {
        return None;
    }
    Some(
        simp.into_iter()
            .map(|[x, z]| [round(x.clamp(-0.5, 0.5)), round(z.clamp(-0.5, 0.5))])
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        interpret::{interpret, Decisions},
        Observations, Source, VERSION,
    };
    use image::Rgb;

    fn dummy_interp(size: [u32; 2]) -> Interpretation {
        let obs = Observations {
            schema: VERSION,
            analysis_version: Some(2),
            subject: "subject".into(),
            source: Source::Image,
            width_mm: Some(120.0),
            frames: vec![crate::analyze::Frame {
                index: 0,
                time_ms: None,
                size,
                digest: "0".into(),
                sharpness: 100.0,
                change: None,
                clipped_fraction: 0.0,
                silhouette_residual: None,
                low_detail: false,
                duplicate: false,
                mask_reliable: true,
                asymmetric: Some(false),
                structural: Default::default(),
            }],
            keyframes: vec![0],
            depth: None,
        };
        let dec = Decisions {
            schema: VERSION,
            evidence_id: "e".into(),
            answers: Default::default(),
            marks: vec![],
            automatic: None,
        };
        interpret(&obs, &dec, "rev".into()).unwrap()
    }

    #[test]
    fn fits_rounded_enclosure_with_screen_and_circular_lens() {
        let (w, h) = (240u32, 180u32);
        let rgb = RgbImage::from_fn(w, h, |x, y| {
            let bg = Rgb([235, 236, 238]);
            // Rounded rectangle enclosure in [40..200, 30..150]
            if !(40..200).contains(&x) || !(30..150).contains(&y) {
                return bg;
            }
            // Round corners r=16
            let r = 16.0f64;
            let cx = if x < 56 {
                56.0
            } else if x >= 184 {
                183.0
            } else {
                x as f64
            };
            let cy = if y < 46 {
                46.0
            } else if y >= 134 {
                133.0
            } else {
                y as f64
            };
            if (x as f64 - cx).hypot(y as f64 - cy) > r {
                return bg;
            }
            // Circular dark lens at (145, 92), r=24
            if (x as f64 - 145.0).hypot(y as f64 - 92.0) <= 24.0 {
                return Rgb([28, 34, 46]);
            }
            // Rectangular viewfinder screen at [56..98, 48..76]
            if (56..98).contains(&x) && (48..76).contains(&y) {
                return Rgb([52, 132, 186]);
            }
            Rgb([184, 188, 194])
        });
        let gray = image::DynamicImage::ImageRgb8(rgb.clone()).to_luma8();
        let offer = detect(&gray, &rgb, &dummy_interp([w, h])).unwrap();
        assert_eq!(offer.shape.kind, ShapeKind::RoundedEnclosure);
        assert!(offer.shape.corner_radius_px >= 8.0, "{:?}", offer.shape);
        assert!(offer.shape.features.len() >= 2, "{:?}", offer.shape.features);
        assert!(offer.shape.features.iter().any(|f| f.circular));
        assert!(offer.shape.features.iter().any(|f| !f.circular));
    }

    #[test]
    fn fits_stepped_revolved_bottle_profile() {
        let (w, h) = (180u32, 240u32);
        let rgb = RgbImage::from_fn(w, h, |x, y| {
            let dx = (x as i32 - 90).abs();
            // Neck [25..70], r=14; body [70..215], r=44
            if (25..70).contains(&y) && dx <= 14 {
                Rgb([64, 72, 82])
            } else if (70..215).contains(&y) && dx <= 44 {
                Rgb([46, 118, 92])
            } else {
                Rgb([240, 240, 240])
            }
        });
        let gray = image::DynamicImage::ImageRgb8(rgb.clone()).to_luma8();
        let offer = detect(&gray, &rgb, &dummy_interp([w, h])).unwrap();
        assert_eq!(offer.shape.kind, ShapeKind::RevolvedProfile);
        assert!(offer.shape.symmetry_x >= 0.95);
        assert_eq!(offer.shape.tiers.len(), 2, "{:?}", offer.shape.tiers);
        assert!(offer.questions.contains_key("revolved"));
    }

    #[test]
    fn rejects_thin_hollow_outline_frame() {
        let rgb = RgbImage::from_fn(184, 120, |x, y| {
            let mut p = 32u8;
            if (26..=154).contains(&x) && (23..=91).contains(&y)
                && (!(28..=152).contains(&x) || !(25..=89).contains(&y))
            {
                p = 238;
            }
            Rgb([p, p, p])
        });
        let gray = image::DynamicImage::ImageRgb8(rgb.clone()).to_luma8();
        assert!(detect(&gray, &rgb, &dummy_interp([184, 120])).is_err());
    }

    #[test]
    fn detects_circular_dial_with_interior_needle_via_hole_fill() {
        let (w, h) = (220u32, 180u32);
        let rgb = RgbImage::from_fn(w, h, |x, y| {
            if !(30..190).contains(&x) || !(25..155).contains(&y) {
                return Rgb([242, 242, 242]);
            }
            let d = (x as f64 - 110.0).hypot(y as f64 - 88.0);
            if d <= 22.0 {
                // Dark annular bezel + white center + dark horizontal needle/hub
                if d >= 13.0 {
                    return Rgb([36, 40, 46]);
                }
                if (y as i32 - 88).abs() <= 2 && x <= 114 {
                    return Rgb([36, 40, 46]);
                }
                // Center matches body tone so without hole-fill this is a hollow ring
                return Rgb([152, 154, 158]);
            }
            Rgb([152, 154, 158])
        });
        let gray = image::DynamicImage::ImageRgb8(rgb.clone()).to_luma8();
        let offer = detect(&gray, &rgb, &dummy_interp([w, h])).unwrap();
        assert!(
            offer.shape.features.iter().any(|f| f.circular),
            "expected circular dial feature, got {:?}",
            offer.shape.features
        );
    }

    #[test]
    fn detects_two_tone_horizontal_color_split_on_rounded_enclosure() {
        let (w, h) = (240u32, 180u32);
        let rgb = RgbImage::from_fn(w, h, |x, y| {
            let bg = Rgb([248, 248, 248]);
            if !(40..200).contains(&x) || !(30..150).contains(&y) {
                return bg;
            }
            let r = 20.0f64;
            let cx = if x < 60 { 60.0 } else if x >= 180 { 179.0 } else { x as f64 };
            let cy = if y < 50 { 50.0 } else if y >= 130 { 129.0 } else { y as f64 };
            if (x as f64 - cx).hypot(y as f64 - cy) > r {
                return bg;
            }
            if y < 68 {
                Rgb([64, 68, 72])
            } else {
                Rgb([172, 168, 156])
            }
        });
        let gray = image::DynamicImage::ImageRgb8(rgb.clone()).to_luma8();
        let offer = detect(&gray, &rgb, &dummy_interp([w, h])).unwrap();
        assert_eq!(offer.shape.kind, ShapeKind::RoundedEnclosure);
        let cs = offer.shape.color_split.expect("expected 2-tone color split");
        assert!(
            (cs.y_split_frac - 0.683).abs() <= 0.04,
            "unexpected split frac: {:?}",
            cs
        );
        assert!(cs.top_rgb[0] < 90 && cs.bottom_rgb[0] > 140, "{:?}", cs);
    }

    #[test]
    fn carves_c_shaped_visual_hull_from_front_and_side_views() {
        let (w, h) = (200u32, 200u32);
        // Front view: full rectangular housing [40..160, 20..180] (W=120, H=160)
        let front = RgbImage::from_fn(w, h, |x, y| {
            if (40..160).contains(&x) && (20..180).contains(&y) {
                Rgb([180, 176, 168])
            } else {
                Rgb([248, 248, 248])
            }
        });
        // Side view (OrthoView::Right: left = +Z front, right = -Z back):
        // C-shape with top hood [40..160], recessed mid tower [100..160], protruding base [30..160]
        let side = RgbImage::from_fn(w, h, |x, y| {
            let in_top = (20..65).contains(&y) && (40..160).contains(&x);
            let in_mid = (65..135).contains(&y) && (100..160).contains(&x);
            let in_bot = (135..180).contains(&y) && (30..160).contains(&x);
            if in_top || in_mid || in_bot {
                Rgb([180, 176, 168])
            } else {
                Rgb([248, 248, 248])
            }
        });
        let gray = image::DynamicImage::ImageRgb8(front.clone()).to_luma8();
        let offer = detect_with_side(&gray, &front, Some(&side), &dummy_interp([w, h])).unwrap();
        assert_eq!(offer.shape.kind, ShapeKind::LayeredSilhouette);
        assert_eq!(offer.shape.side_depth_measured, Some(true));
        assert_eq!(offer.shape.tiers.len(), 3, "expected 3 C-shape tiers: {:?}", offer.shape.tiers);
        let top_zhi = offer.shape.tiers[0].z_hi_frac.unwrap();
        let mid_zhi = offer.shape.tiers[1].z_hi_frac.unwrap();
        let bot_zhi = offer.shape.tiers[2].z_hi_frac.unwrap();
        assert!(
            top_zhi > mid_zhi + 0.35 && bot_zhi > mid_zhi + 0.35,
            "expected recessed middle tier between hood and base: top={top_zhi}, mid={mid_zhi}, bot={bot_zhi}"
        );
        // Physical depth ratio = side_bw(130)/front_bw(120) ≈ 1.083
        assert!(
            (offer.shape.depth_ratio - 1.083).abs() <= 0.08,
            "unexpected measured depth_ratio: {}",
            offer.shape.depth_ratio
        );

        // Mirror the side image horizontally (now subject front faces RIGHT = SideFacing::Right)
        // and confirm the recovered +Z front intervals match identically.
        let side_mirrored = RgbImage::from_fn(w, h, |x, y| *side.get_pixel(w - 1 - x, y));
        let offer_r = detect_with_side_facing(
            &gray,
            &front,
            Some(&side_mirrored),
            SideFacing::Right,
            &dummy_interp([w, h]),
        )
        .unwrap();
        assert_eq!(offer_r.shape.tiers.len(), 3);
        for (a, b) in offer.shape.tiers.iter().zip(&offer_r.shape.tiers) {
            assert!(
                (a.z_lo_frac.unwrap() - b.z_lo_frac.unwrap()).abs() <= 0.02
                    && (a.z_hi_frac.unwrap() - b.z_hi_frac.unwrap()).abs() <= 0.02,
                "SideFacing::Right should recover identical +Z orientation: {:?} vs {:?}",
                a,
                b
            );
        }
    }

    #[test]
    fn lifts_localized_circular_protrusion_and_pulls_host_body_back() {
        let (w, h) = (260u32, 180u32);
        let front = RgbImage::from_fn(w, h, |x, y| {
            // Wide horizontal body [30..230, 35..155] with silver top strip [35..65], dark leather [65..155],
            // and a centered circular silver+black lens ring (r=34) centered at (130, 108).
            if !(30..230).contains(&x) || !(35..155).contains(&y) {
                return Rgb([246, 246, 246]);
            }
            let dx = x as f64 - 130.0;
            let dy = y as f64 - 108.0;
            let d = dx.hypot(dy);
            if d <= 20.0 {
                Rgb([20, 26, 36])
            } else if d <= 34.0 {
                Rgb([190, 194, 200])
            } else if y < 65 {
                Rgb([188, 190, 194])
            } else {
                Rgb([36, 38, 42])
            }
        });
        // Side view facing RIGHT: main slab at x=[40..105] over y=[35..155], forward barrel at x=[105..195] over y=[74..142]
        let side = RgbImage::from_fn(w, h, |x, y| {
            let in_slab = (35..155).contains(&y) && (40..105).contains(&x);
            let in_lens = (74..142).contains(&y) && (105..195).contains(&x);
            if in_lens {
                Rgb([175, 178, 182])
            } else if in_slab {
                Rgb([42, 44, 48])
            } else {
                Rgb([246, 246, 246])
            }
        });
        let gray = image::DynamicImage::ImageRgb8(front.clone()).to_luma8();
        let offer = detect_with_views(
            &gray,
            &front,
            Some(&side),
            SideFacing::Right,
            None,
            &dummy_interp([w, h]),
        )
        .unwrap();
        let lifted: Vec<&FeatureRegion> = offer
            .shape
            .features
            .iter()
            .filter(|f| f.protrusion_z_frac.is_some())
            .collect();
        assert!(
            !lifted.is_empty(),
            "expected a localized protruding feature from interior side protrusion; tiers={:?}, features={:?}",
            offer.shape.tiers,
            offer.shape.features
        );
        assert!(lifted[0].circular, "lifted protrusion should be circular");
        assert!(
            lifted[0].protrusion_z_frac.unwrap() >= 0.40,
            "unexpected protrusion_z_frac: {:?}",
            lifted[0].protrusion_z_frac
        );
        // Host middle tier should have been pulled back flush with upper/lower body tiers.
        let z_hi_spread = offer
            .shape
            .tiers
            .iter()
            .filter_map(|t| t.z_hi_frac)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        assert!(
            z_hi_spread.1 - z_hi_spread.0 <= 0.15,
            "host tiers should now align flush: {:?}",
            offer.shape.tiers
        );
    }

    #[test]
    fn splits_multi_run_lugs_and_collapses_circular_core() {
        let (w, h) = (220u32, 260u32);
        let front = RgbImage::from_fn(w, h, |x, y| {
            // Circular case centered at (110, 130) with r=62 + twin upper lugs + twin lower lugs
            let dx = x as f64 - 110.0;
            let dy = y as f64 - 130.0;
            let in_circle = dx * dx + dy * dy <= 62.0 * 62.0;
            let in_top_lugs = (34..78).contains(&y) && ((64..82).contains(&x) || (138..156).contains(&x));
            let in_bot_lugs = (182..226).contains(&y) && ((64..82).contains(&x) || (138..156).contains(&x));
            if in_circle || in_top_lugs || in_bot_lugs {
                Rgb([178, 182, 188])
            } else {
                Rgb([248, 248, 248])
            }
        });
        let gray = image::DynamicImage::ImageRgb8(front.clone()).to_luma8();
        let offer = detect_with_views(&gray, &front, None, SideFacing::Left, None, &dummy_interp([w, h])).unwrap();
        let split_tiers = offer.shape.tiers.iter().filter(|t| t.runs_px.is_some()).count();
        let circ_tiers = offer.shape.tiers.iter().filter(|t| t.circular == Some(true)).count();
        assert!(
            split_tiers >= 2,
            "expected top and bottom split-run lug tiers, got {:?}",
            offer.shape.tiers
        );
        assert_eq!(
            circ_tiers, 1,
            "expected 1 circular core tier between lugs, got {:?}",
            offer.shape.tiers
        );
    }

    #[test]
    fn extracts_top_view_plan_contour_for_non_rectangular_plan() {
        let (w, h) = (200u32, 200u32);
        let front = RgbImage::from_fn(w, h, |x, y| {
            if (40..160).contains(&x) && (50..150).contains(&y) {
                Rgb([110, 128, 148])
            } else {
                Rgb([248, 248, 248])
            }
        });
        // Elliptical / pill plan silhouette from --top
        let top = RgbImage::from_fn(w, h, |x, y| {
            let dx = (x as f64 - 100.0) / 60.0;
            let dy = (y as f64 - 100.0) / 36.0;
            if dx * dx + dy * dy <= 1.0 {
                Rgb([110, 128, 148])
            } else {
                Rgb([248, 248, 248])
            }
        });
        let gray = image::DynamicImage::ImageRgb8(front.clone()).to_luma8();
        let offer = detect_with_views(
            &gray,
            &front,
            None,
            SideFacing::Left,
            Some(&top),
            &dummy_interp([w, h]),
        )
        .unwrap();
        assert_eq!(offer.shape.top_measured, Some(true));
        let contour = offer.shape.top_contour_norm.as_ref().expect("expected top_contour_norm");
        assert!(
            (6..=24).contains(&contour.len()),
            "expected smooth elliptical hull contour, got {} verts",
            contour.len()
        );
        // depth_ratio measured from top view = (2*36)/(2*60) = 0.60
        assert!(
            (offer.shape.depth_ratio - 0.60).abs() <= 0.08,
            "unexpected top-measured depth_ratio: {}",
            offer.shape.depth_ratio
        );
    }

    #[test]
    fn lifts_thin_side_cantilever_across_alcove() {
        let (w, h) = (240u32, 240u32);
        // Front view: uniform cream chassis + dark contrasting centered handle inside the alcove band
        let front = RgbImage::from_fn(w, h, |x, y| {
            let in_body = (60..180).contains(&x) && (30..210).contains(&y);
            let in_handle = (108..132).contains(&x) && (112..136).contains(&y);
            if in_handle {
                Rgb([95, 58, 34])
            } else if in_body {
                Rgb([212, 206, 192])
            } else {
                Rgb([248, 248, 248])
            }
        });
        // Side view (facing left): C-shaped hull (hood x=70..200, recessed column x=135..200, base x=70..200)
        // PLUS a thin horizontal cantilever (x=25..112, y=114..134) attached via an upper neck (x=84..112, y=96..120)!
        let side = RgbImage::from_fn(w, h, |x, y| {
            let in_hood = (70..200).contains(&x) && (30..98).contains(&y);
            let in_back = (135..200).contains(&x) && (98..172).contains(&y);
            let in_base = (70..200).contains(&x) && (172..210).contains(&y);
            let in_neck = (84..112).contains(&x) && (96..120).contains(&y);
            let in_cant = (25..112).contains(&x) && (114..134).contains(&y);
            if in_cant || in_neck {
                Rgb([95, 58, 34])
            } else if in_hood || in_back || in_base {
                Rgb([212, 206, 192])
            } else {
                Rgb([248, 248, 248])
            }
        });
        let gray = image::DynamicImage::ImageRgb8(front.clone()).to_luma8();
        let offer = detect_with_views(
            &gray,
            &front,
            Some(&side),
            SideFacing::Left,
            None,
            &dummy_interp([w, h]),
        )
        .unwrap();
        let lifted = offer
            .shape
            .features
            .iter()
            .find(|f| f.protrusion_z_frac.unwrap_or(0.0) >= 0.30);
        assert!(
            lifted.is_some(),
            "expected cantilevered protrusion to be lifted, features={:?}, tiers={:?}",
            offer.shape.features,
            offer.shape.tiers
        );
        let f = lifted.unwrap();
        let fcx = 0.5 * (f.x_lo_px + f.x_hi_px);
        assert!(
            (fcx - 120.0).abs() <= 14.0,
            "cantilever should localize horizontally near x=120, got {fcx}"
        );
    }
}
