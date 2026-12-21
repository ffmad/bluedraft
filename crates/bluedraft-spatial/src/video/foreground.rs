//! Independent foreground evidence for object video. No trained models, object
//! labels or assumed turntable axis. A mask is a hypothesis; motion needs
//! multiple tracks inside AND outside it in the same frames.
pub(super) mod quality;
use super::track::FeatureTrack;
use anyhow::{ensure, Result};
use glam::DVec2;
use image::{GrayImage, RgbImage};

/// Foreground = 255. Keep the background visible through apertures. The tap
/// selects a connected subject; it is not permission to fill an arbitrary area.
fn rows(
    rgb: &RgbImage,
    seed: Option<[f32; 2]>,
    prior: Option<&Prior>,
    mut fragments: Option<&mut Vec<Vec<usize>>>,
) -> Result<GrayImage> {
    let (width, height) = rgb.dimensions();
    ensure!(
        width.min(height) >= 16,
        "frame too small for foreground evidence"
    );
    let (w, h) = (width as usize, height as usize);
    let tap = if let Some([x, y]) = seed {
        ensure!(
            (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y),
            "object tap must be normalized to [0,1]"
        );
        Some((x * (w - 1) as f32).round() as usize + (y * (h - 1) as f32).round() as usize * w)
    } else {
        None
    };
    let n = w * h;
    let mut evidence = vec![0u8; n];
    // A wall above a tabletop, or a softly lit sweep, does not have one
    // background color. Measure each row's margins independently and account
    // for the normal variation within those samples.
    let margin = (w / 14).max(4);
    let backing = backdrop(rgb);
    for (y, row) in rgb.as_raw().chunks_exact(w * 3).enumerate() {
        let (l, dl) = border(&row[..margin * 3]);
        let (r, dr) = border(&row[(w - margin) * 3..]);
        let grad = [
            (r[0] - l[0]) / (w - margin) as f32,
            (r[1] - l[1]) / (w - margin) as f32,
            (r[2] - l[2]) / (w - margin) as f32,
        ];
        let light = (22.0 + 1.8 * (dl + dr)).min(65.0);
        let chroma = (13.0 + 0.35 * (dl + dr)).min(26.0);
        for (x, p) in row.as_chunks::<3>().0.iter().enumerate() {
            let at = x as f32 - 0.5 * margin as f32;
            let a = p[0] as f32 - l[0] - grad[0] * at;
            let b = p[1] as f32 - l[1] - grad[1] * at;
            let c = p[2] as f32 - l[2] - grad[2] * at;
            let foreground =
                (a + b + c).abs() > light * 3.0 || a.max(b).max(c) - a.min(b).min(c) > chroma;
            let matches = if let Some([u, v, s]) = backing {
                let a = p[0] as f32 - p[1] as f32;
                let b = p[2] as f32 - p[1] as f32;
                let proj = a * u + b * v;
                proj > 0.50 * s && proj < 1.8 * s && (a * v - b * u).abs() < 18.
            } else {
                false
            };
            evidence[y * w + x] = u8::from(foreground && !matches);
        }
    }
    let mut mask = vec![0u8; n];
    // Suppress isolated noise without eroding one-pixel stems and edges.
    for y in 1..h - 1 {
        for i in y * w + 1..(y + 1) * w - 1 {
            if evidence[i] != 0 {
                let nearby = evidence[i - w - 1]
                    + evidence[i - w]
                    + evidence[i - w + 1]
                    + evidence[i - 1]
                    + evidence[i + 1]
                    + evidence[i + w - 1]
                    + evidence[i + w]
                    + evidence[i + w + 1];
                mask[i] = u8::from(nearby >= 3);
            }
        }
    }
    let mut region = Vec::new();
    let mut selected = Vec::new();
    let mut best = 0.0;
    let mut runner_up = 0.0;
    for start in w + 1..n - w - 1 {
        if mask[start] == 0 {
            continue;
        }
        region.clear();
        region.push(start);
        mask[start] = 0;
        let mut cursor = 0;
        let mut sx = 0usize;
        let mut sy = 0usize;
        let mut hit = false;
        let mut fringe = 0;
        while cursor < region.len() {
            let i = region[cursor];
            cursor += 1;
            let (x, y) = (i % w, i / w);
            sx += x;
            sy += y;
            hit |= Some(i) == tap;
            fringe += usize::from(x == 1 || x == w - 2 || y == 1 || y == h - 2);
            for j in [
                i - w - 1,
                i - w,
                i - w + 1,
                i - 1,
                i + 1,
                i + w - 1,
                i + w,
                i + w + 1,
            ] {
                if mask[j] != 0 {
                    mask[j] = 0;
                    region.push(j);
                }
            }
        }
        let count = region.len();
        if count >= 24.max(n / 6000) && count < n / 50 && fringe == 0 {
            if let Some(parts) = fragments.as_deref_mut() {
                parts.push(std::mem::take(&mut region));
            }
        }
        if count < n / 50 || count > n * 17 / 20 || fringe > (w + h) / 8 || (tap.is_some() && !hit)
        {
            continue;
        }
        let x = sx as f32 / (w * count) as f32 - 0.5;
        let y = sy as f32 / (h * count) as f32 - 0.5;
        let score = if let Some(p) = prior {
            let dx = (sx as f32 / count as f32 - p.center[0]) / p.radius;
            let dy = (sy as f32 / count as f32 - p.center[1]) / p.radius;
            let d = dx * dx + dy * dy;
            let area = count as f32 / (std::f32::consts::PI * p.radius * p.radius);
            if d > 0.85 || !(0.30..=2.5).contains(&area) {
                continue;
            }
            area.min(1. / area) / (1.0 + 4.0 * d)
        } else {
            count as f32 / (1.0 + 12.0 * (x * x + y * y))
        };
        if score > best {
            runner_up = best;
            best = score;
            std::mem::swap(&mut selected, &mut region);
        } else {
            runner_up = runner_up.max(score);
        }
    }
    ensure!(
        !selected.is_empty(),
        "no isolated foreground; keep margins clear and tap inside the object"
    );
    ensure!(
        runner_up < best * 0.72,
        "multiple possible subjects; tap the intended object"
    );
    for &i in &selected {
        mask[i] = 255;
    }
    if backing.is_none() {
        trim_shade(rgb, &selected, &mut mask, tap);
    }
    if let Some(parts) = fragments {
        parts.retain(|part| {
            part.iter().any(|&i| {
                let (x, y) = (i % w, i / w);
                x >= 2
                    && y >= 2
                    && x + 2 < w
                    && y + 2 < h
                    && [i - 2 * w, i + 2 * w, i - 2, i + 2]
                        .into_iter()
                        .any(|j| mask[j] != 0)
            })
        });
    }
    Ok(GrayImage::from_vec(width, height, mask).unwrap())
}

/// An attached cast shadow can be a large, well-edged part of a segmentation.
/// Look for broad, low-contrast continuations of a stable backdrop underneath
/// a chromatically distinct subject. Abstain on greyscale subjects or when
/// the two sides disagree in hue. Never remove an explicitly tapped region.
fn trim_shade(rgb: &RgbImage, selected: &[usize], mask: &mut [u8], tap: Option<usize>) {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let raw = rgb.as_raw().as_chunks::<3>().0;
    let margin = (w / 14).max(4);
    let mut reference = vec![None; h];
    let mut bounds = [w, h, 0, 0];
    for &i in selected {
        bounds[0] = bounds[0].min(i % w);
        bounds[1] = bounds[1].min(i / w);
        bounds[2] = bounds[2].max(i % w);
        bounds[3] = bounds[3].max(i / w);
    }
    let [left, top, right, bottom] = bounds;
    if right - left < 24 || bottom - top < 24 {
        return;
    }
    let span = right - left + 1;
    let mut distinct = 0usize;
    let mut total = 0;
    let chroma = |p: [f32; 3]| [p[0] - p[1], p[2] - p[1]];
    let mean = |v: [f32; 3]| (v[0] + v[1] + v[2]) / 3.;
    for (y, entry) in reference.iter_mut().enumerate().take(bottom + 1).skip(top) {
        let row = &rgb.as_raw()[3 * w * y..3 * w * (y + 1)];
        let (a, ad) = border(&row[..3 * margin]);
        let (b, bd) = border(&row[(w - margin) * 3..]);
        if ad.max(bd) > 14. || mean(a).max(mean(b)) < 80. {
            continue;
        }
        let [u, v] = chroma(a);
        let [u1, v1] = chroma(b);
        if (u - u1).abs() + (v - v1).abs() > 16. {
            continue;
        }
        let bright = if mean(a) > mean(b) { a } else { b };
        let light = mean(bright);
        let [u, v] = chroma(bright);
        *entry = Some((light, u, v));
        for i in (w * y + left..=w * y + right).step_by(3) {
            if mask[i] != 0 {
                let p = raw[i].map(f32::from);
                let [m, n] = chroma(p);
                let r = mean(p) / light;
                distinct += usize::from((m - r * u).abs().max((n - r * v).abs()) > 26.);
                total += 1;
            }
        }
    }
    if total * 5 < selected.len() || distinct * 5 < total * 3 {
        return;
    }
    let mut remove = Vec::new();
    for (y, &entry) in reference
        .iter()
        .enumerate()
        .take(bottom + 1)
        .skip(top + (bottom - top) / 2)
    {
        let Some((l, u, v)) = entry else {
            continue;
        };
        let mut start = 0;
        for x in left..=right + 1 {
            let i = y * w + x;
            let candidate = if x <= right && mask[i] != 0 {
                let p = raw[i].map(f32::from);
                let [m, n] = chroma(p);
                let r = mean(p) / l;
                (0.52..=1.10).contains(&r) && (m - r * u).abs().max((n - r * v).abs()) < 13.
            } else {
                false
            };
            if candidate {
                if start == 0 {
                    start = x;
                }
            } else if start > 0 {
                if x - start >= (span / 14).max(5) {
                    remove.extend(y * w + start..i);
                }
                start = 0;
            }
        }
    }
    // A grey foot, a white decal or an attached plate can share the
    // backdrop's chromaticity. Require a soft transition back to the
    // unoccluded background before stripping any neutral component.
    let mut ramp = 0usize;
    for &i in &remove {
        let x = i % w;
        let y = i / w;
        let Some((l, _, _)) = reference[y] else {
            continue;
        };
        if x < 4 || x + 4 >= w || y < 4 || y + 4 >= h {
            continue;
        }
        let a = mean(raw[i].map(f32::from));
        if a > l - 20. {
            continue;
        }
        for d in [-1isize, 1, -(w as isize), w as isize] {
            let q = |k: isize| (i as isize + d * k) as usize;
            if mask[q(4)] != 0 {
                continue;
            }
            let b = mean(raw[q(2)].map(f32::from));
            let c = mean(raw[q(4)].map(f32::from));
            if b > a + 4. && c > b + 4. && (c - l).abs() < 18. {
                ramp += 1;
                break;
            }
        }
    }
    if ramp >= span.div_ceil(12)
        && remove.len() * 60 >= selected.len()
        && remove.len() * 3 <= selected.len()
        && !tap.is_some_and(|i| remove.contains(&i))
    {
        for i in remove {
            mask[i] = 0;
        }
    }
}

fn border(data: &[u8]) -> ([f32; 3], f32) {
    let n = (data.len() / 3) as f32;
    let mut avg = [0f32; 3];
    for p in data.as_chunks::<3>().0 {
        for c in 0..3 {
            avg[c] += p[c] as f32;
        }
    }
    for v in &mut avg {
        *v /= n;
    }
    let mut variation = 0.0;
    for p in data.as_chunks::<3>().0 {
        for c in 0..3 {
            variation += (p[c] as f32 - avg[c]).abs();
        }
    }
    (avg, variation / (n * 3.0))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Motion {
    Orbit,
    Turntable,
    Uncertain,
}

// Reject observations touching the moving boundary. A KLT patch straddling
// the background can follow the wrong surface even with a good FB error.
fn side(m: &GrayImage, p: DVec2, r: usize) -> i8 {
    let (w, h) = (m.width() as usize, m.height() as usize);
    if !p.is_finite() || p.x < 0.0 || p.y < 0.0 || p.x >= w as f64 || p.y >= h as f64 {
        return 0;
    }
    let (x, y) = (p.x.round() as usize, p.y.round() as usize);
    if x < r || y < r || x + r >= w || y + r >= h {
        return 0;
    }
    let i = x + y * w;
    let b = m.as_raw();
    let fg = b[i] > 127;
    if [i - r, i + r, i - r * w, i + r * w]
        .into_iter()
        .all(|k| (b[k] > 127) == fg)
    {
        if fg {
            1
        } else {
            -1
        }
    } else {
        0
    }
}

fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    *values
        .select_nth_unstable_by(values.len() / 2, f64::total_cmp)
        .1
}

#[derive(Default)]
struct Pair {
    subject: Vec<DVec2>,
    background: Vec<DVec2>,
}

#[derive(Debug, Default)]
pub struct Evidence {
    pub turntable_pairs: usize,
    pub orbit_pairs: usize,
    pub unresolved_pairs: usize,
}

/// Compare matched short baselines. Votes are per time interval, not per
/// observation, so that a textured wall cannot outvote a moving object.
/// The caller must still verify parallax and camera registration with SfM.
pub fn motion_evidence(tracks: &[FeatureTrack], masks: &[GrayImage]) -> Evidence {
    let mut report = Evidence::default();
    if masks.len() < 3 {
        return report;
    }
    let lag = (masks.len() / 4).clamp(1, 4);
    let mut pairs: Vec<Pair> = (0..masks.len() - lag).map(|_| Pair::default()).collect();
    for track in tracks {
        for obs in track.obs.windows(lag + 1) {
            let (a, p) = obs[0];
            let (b, q) = obs[lag];
            if b >= masks.len()
                || a >= pairs.len()
                || a + lag != b
                || masks[a].dimensions() != masks[b].dimensions()
            {
                continue;
            }
            let r = side(&masks[a], p, 2);
            if r == 0 || r != side(&masks[b], q, 2) {
                continue;
            }
            let scale = (masks[a].width().max(masks[a].height()) as f64 / 480.0).clamp(0.5, 4.0);
            let d = (q - p) / scale;
            if r > 0 {
                pairs[a].subject.push(d)
            } else {
                pairs[a].background.push(d)
            }
        }
    }
    for pair in pairs {
        if pair.subject.len() < 5 || pair.background.len() < 8 {
            continue;
        }
        let speeds = |v: &[DVec2]| median(&mut v.iter().map(|d| d.length()).collect::<Vec<_>>());
        let fg = speeds(&pair.subject);
        let bg = speeds(&pair.background);
        if fg >= 1.5 && bg <= 0.65 && fg >= 4.0 * bg {
            report.turntable_pairs += 1;
            continue;
        }
        let component = |coord: usize| {
            median(&mut pair.background.iter().map(|d| d[coord]).collect::<Vec<_>>())
        };
        let common = DVec2::new(component(0), component(1));
        let residual = median(
            &mut pair
                .subject
                .iter()
                .map(|d| d.distance(common))
                .collect::<Vec<_>>(),
        );
        if bg >= 1.5 && fg >= 0.6 && residual >= 1.0 {
            report.orbit_pairs += 1
        } else {
            report.unresolved_pairs += 1
        }
    }
    report
}

pub fn motion(tracks: &[FeatureTrack], masks: &[GrayImage]) -> Motion {
    let e = motion_evidence(tracks, masks);
    let total = e.turntable_pairs + e.orbit_pairs + e.unresolved_pairs;
    let sufficient = |k| k >= 2 && k * 2 > total && k * 4 >= masks.len();
    if sufficient(e.turntable_pairs) {
        Motion::Turntable
    } else if sufficient(e.orbit_pairs) {
        Motion::Orbit
    } else {
        Motion::Uncertain
    }
}

/// Turntable only. Require an interior birth (the source of the RGB), stop
/// at the first visibility loss, and discard static points. Never join across
/// an occlusion or copy a background RGB onto a newly exposed surface.
pub fn foreground_tracks(tracks: &[FeatureTrack], masks: &[GrayImage]) -> Vec<FeatureTrack> {
    let mut out = Vec::new();
    for t in tracks {
        let mut kept = 0usize;
        let mut span = 0.0f64;
        for &(f, p) in &t.obs {
            let Some(m) = masks.get(f) else { break };
            if side(m, p, 1) != 1
                || (kept > 0
                    && (t.obs[kept - 1].0 + 1 != f
                        || m.dimensions() != masks[t.obs[0].0].dimensions()))
            {
                break;
            }
            let scale = (m.width().max(m.height()) as f64 / 480.0).clamp(0.5, 4.0);
            span = span.max(p.distance(t.obs[0].1) / scale);
            kept += 1;
        }
        if kept >= 3 && span >= 1.5 {
            out.push(FeatureTrack {
                id: out.len(),
                color: t.color,
                obs: t.obs[..kept].to_vec(),
            })
        }
    }
    out
}

/// Recompute displacement keyframes after masking. Full-frame keyframes can
/// all disappear when a motionless background dominates the median. Only
/// include frames with enough actual object observations to attempt geometry.
pub fn keyframes(tracks: &[FeatureTrack], masks: &[GrayImage]) -> Vec<usize> {
    let mut views = vec![Vec::new(); masks.len()];
    for (i, t) in tracks.iter().enumerate() {
        for &(f, p) in &t.obs {
            if f < masks.len() && p.is_finite() {
                views[f].push((i, p))
            }
        }
    }
    let mut anchor = vec![None; tracks.len()];
    let mut keyframes = Vec::new();
    let mut displacement = Vec::new();
    let mut anchor_count = 0usize;
    for (f, visible) in views.iter().enumerate() {
        if visible.len() < 8 {
            continue;
        }
        displacement.clear();
        for &(i, p) in visible {
            if let Some(a) = anchor[i] {
                displacement.push(p.distance(a));
            }
        }
        let m = &masks[f];
        let threshold = (m.width().min(m.height()) as f64 * 0.085).clamp(14.0, 32.0);
        let flow = median(&mut displacement);
        if keyframes.is_empty()
            || flow >= threshold
            || displacement.len() * 100 < 45 * anchor_count
            || (f + 1 == views.len() && flow >= 4.0)
        {
            anchor.fill(None);
            for &(i, p) in visible {
                anchor[i] = Some(p);
            }
            anchor_count = visible.len();
            keyframes.push(f);
        }
    }
    keyframes
}

#[inline]
pub(super) fn color_edge(a: [u8; 3], b: [u8; 3]) -> u8 {
    let d = [0, 1, 2].map(|i| a[i] as i16 - b[i] as i16);
    let c = d[0].max(d[1]).max(d[2]) - d[0].min(d[1]).min(d[2]);
    let y = (d[0] + d[1] * 2 + d[2]).abs();
    ((2 * c + y) / 4).min(255) as u8
}

// Estimate contrast on a coarser grid to suppress texture and bound the work.
pub(super) fn grid(rgb: &RgbImage, size: usize) -> (Vec<[u8; 3]>, usize, usize, usize) {
    let (w, h) = (rgb.width() as usize, rgb.height() as usize);
    let step = w.max(h).div_ceil(size);
    let (gw, gh) = (w.div_ceil(step), h.div_ceil(step));
    let mut px = vec![[0; 3]; gw * gh];
    let mut row = vec![[0u32; 3]; gw];
    for (y, rows) in rgb.as_raw().chunks(w * 3 * step).enumerate() {
        row.fill([0; 3]);
        for line in rows.chunks_exact(w * 3) {
            for (x, cluster) in line.chunks(3 * step).enumerate() {
                for p in cluster.as_chunks::<3>().0 {
                    row[x][0] += p[0] as u32;
                    row[x][1] += p[1] as u32;
                    row[x][2] += p[2] as u32;
                }
            }
        }
        for (x, v) in row.iter().enumerate() {
            let k = ((w - x * step).min(step) * (h - y * step).min(step)) as u32;
            px[y * gw + x] = v.map(|c| ((c + k / 2) / k) as u8);
        }
    }
    (px, gw, gh, step)
}

fn locate(rgb: &RgbImage, seed: Option<[f32; 2]>) -> Result<(GrayImage, [f32; 2], f32)> {
    let (pix, w, h, step) = grid(rgb, 128);
    ensure!(w.min(h) >= 8, "narrow aspect");
    let tap = seed.map(|[x, y]| {
        (x * (w - 1) as f32).round() as usize + (y * (h - 1) as f32).round() as usize * w
    });
    let n = w * h;
    let mut cost = vec![255u8; n];
    let mut lists: [Vec<usize>; 64] = std::array::from_fn(|_| Vec::new());
    for (i, c) in cost.iter_mut().enumerate() {
        if i < w || i >= n - w || i % w == 0 || i % w == w - 1 {
            *c = 0;
            lists[0].push(i);
        }
    }
    for j in 0..lists.len() {
        while let Some(i) = lists[j].pop() {
            if cost[i] as usize != j {
                continue;
            }
            for k in [i.wrapping_sub(w), i.wrapping_sub(1), i + 1, i + w] {
                if k >= n || cost[k] as usize <= j {
                    continue;
                }
                let c = (color_edge(pix[i], pix[k]) as usize).max(j);
                if c < lists.len() && c < cost[k] as usize {
                    cost[k] = c as u8;
                    lists[c].push(k);
                }
            }
        }
    }
    let mut seen = vec![0u8; n];
    let mut region = Vec::new();
    let mut best = Vec::new();
    let mut best_score = 0f32;
    for t in [5, 8, 12, 16, 24, 36, 50] {
        for start in tap.map_or(w + 1..n - w - 1, |k| k..k + 1) {
            if cost[start] < t || seen[start] == t {
                continue;
            }
            seen[start] = t;
            region.clear();
            region.push(start);
            let mut p = 0;
            let mut edge = 0;
            let mut strength = 0usize;
            let mut sx = 0;
            let mut sy = 0;
            let mut contact = 0;
            while p < region.len() {
                let i = region[p];
                p += 1;
                sx += i % w;
                sy += i / w;
                if i % w == 1 || i % w == w - 2 || i / w == 1 || i / w == h - 2 {
                    contact += 1;
                }
                for j in [i - 1, i + 1, i - w, i + w] {
                    if cost[j] < t {
                        edge += 1;
                        strength += color_edge(pix[i], pix[j]).min(36) as usize;
                    } else if seen[j] != t {
                        region.push(j);
                        seen[j] = t;
                    }
                }
            }
            if p < n / 50 || p > n * 4 / 5 || contact > (w + h) / 12 {
                continue;
            }
            let x = sx as f32 / (w * p) as f32 - 0.5;
            let y = sy as f32 / (h * p) as f32 - 0.5;
            let irregular = (edge * edge) as f32 / p as f32;
            let signal = strength as f32 / edge as f32;
            if irregular > 180.0 || signal < 8.0 {
                continue;
            }
            let area = p as f32 / n as f32;
            let score = area.powf(0.65) * signal.sqrt()
                / irregular.sqrt()
                / (1.
                    + if tap.is_some() {
                        0.0
                    } else {
                        10.0 * (x * x + y * y)
                    });
            if score > best_score {
                best_score = score;
                std::mem::swap(&mut region, &mut best);
            }
        }
    }
    ensure!(!best.is_empty(), "weak or unclosed subject contour");
    let mx = best.iter().map(|i| i % w).sum::<usize>() as f32 / best.len() as f32;
    let my = best.iter().map(|i| i / w).sum::<usize>() as f32 / best.len() as f32;
    let radius = (best.len() as f32 / std::f32::consts::PI).sqrt() * step as f32;
    let center = [(mx + 0.5) * step as f32, (my + 0.5) * step as f32];
    seen.fill(0);
    for i in best {
        seen[i] = 255;
    }
    let mut out = GrayImage::new(rgb.width(), rgb.height());
    for (y, row) in out
        .as_mut()
        .chunks_exact_mut(rgb.width() as usize)
        .enumerate()
    {
        for (x, chunk) in row.chunks_mut(step).enumerate() {
            chunk.fill(seen[y / step * w + x]);
        }
    }
    Ok((out, center, radius))
}
fn outline(
    rgb: &RgbImage,
    coarse: &GrayImage,
    [cx, cy]: [f32; 2],
    radius: f32,
    prior: Option<Prior>,
) -> Result<GrayImage> {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let scale = (w.max(h) as f32 / 320.0).max(1.0);
    let samples = ((radius * 2.6 / scale).ceil() as usize).clamp(16, 480);
    let rays = 96;
    let pixels = rgb.as_raw().as_chunks::<3>().0;
    let mut unary = vec![-1000f32; rays * samples];
    let mut row = vec![0; samples];
    let mut dirs = Vec::new();
    let intensity = 24.;
    let radial = 0.45;
    let weight = 0.35;
    let smooth = 4.5 * scale / radius;
    let balance = balance(pixels, coarse.as_raw(), w, h, cx, cy, prior.as_ref());
    let lambda = 6.0;
    for (a, values) in unary.chunks_exact_mut(samples).enumerate() {
        let (sy, sx) = (a as f32 * std::f32::consts::TAU / rays as f32).sin_cos();
        dirs.push([sx * scale, sy * scale]);
        let mut n = 0usize;
        for (j, idx) in row.iter_mut().enumerate() {
            let x = (cx + sx * j as f32 * scale).round() as usize;
            let y = (cy + sy * j as f32 * scale).round() as usize;
            if x < 1 || x >= w - 1 || y < 1 || y >= h - 1 {
                break;
            }
            *idx = x + y * w;
            n += 1;
        }
        let mask = coarse.as_raw();
        let mut predicted = radius;
        if let Some(history) = prior.as_ref() {
            let mut extent = 0;
            for k in 0..n {
                let x = (history.from[0] + sx * k as f32 * scale / history.scale).round() as usize;
                let y = (history.from[1] + sy * k as f32 * scale / history.scale).round() as usize;
                if x >= w || y >= h {
                    break;
                }
                if mask[x + y * w] != 0 {
                    extent = k;
                }
            }
            if extent > 2 {
                predicted = extent as f32 * scale;
            }
        }
        let mut accumulated = 0.;
        for j in 3..n.saturating_sub(3) {
            let edge = |d: usize| color_edge(pixels[row[j - d]], pixels[row[j + d]]) as f32;
            let d = (edge(1) * 2. + edge(2) + edge(3)) / 4.0;
            let fg = mask[row[j - 3]] as f32 / 255.0;
            let bg = mask[row[j + 3]] as f32 / 255.0;
            let r = j as f32 * scale / radius;
            accumulated += balance[tint(pixels[row[j]])] * scale / radius;
            values[j] = accumulated * lambda
                + if prior.is_some() {
                    (d / intensity).min(2.0).sqrt()
                        - radial * 14.0 * ((j as f32 * scale - predicted) / radius).powi(2)
                } else {
                    (d / intensity).min(2.0).sqrt() - radial * (r - 1.0).powi(2)
                        + weight * (fg - bg)
                };
        }
    }
    let mut prev = vec![0.0; samples];
    let mut paths = vec![0u16; rays * samples];
    for a in (0..rays).cycle().take(2 * rays) {
        let path = &mut paths[a * samples..][..samples];
        path[0] = 0;
        for j in 1..samples {
            if prev[j] < prev[j - 1] - smooth {
                prev[j] = prev[j - 1] - smooth;
                path[j] = path[j - 1];
            } else {
                path[j] = j as u16;
            }
        }
        for j in (0..samples - 1).rev() {
            if prev[j] < prev[j + 1] - smooth {
                prev[j] = prev[j + 1] - smooth;
                path[j] = path[j + 1];
            }
        }
        for (j, v) in prev.iter_mut().enumerate() {
            *v += unary[a * samples + j];
        }
    }
    let mut anchors = vec![[0., 0.]; rays];
    let mut i = (0..samples)
        .max_by(|&x, &y| prev[x].total_cmp(&prev[y]))
        .unwrap();
    for a in (0..rays).rev() {
        anchors[a] = [cx + dirs[a][0] * i as f32, cy + dirs[a][1] * i as f32];
        i = paths[a * samples + i] as usize;
    }
    let mut support = 0usize;
    let mut strong = 0;
    let mut near = 0;
    for (k, &[x, y]) in anchors.iter().enumerate() {
        let col = |u: f32| {
            let a = (x + dirs[k][0] * u).round() as usize;
            let b = (y + dirs[k][1] * u).round() as usize;
            pixels[b.min(h - 1) * w + a.min(w - 1)]
        };
        let ed = color_edge(col(-2.0), col(2.0)) as usize;
        let noise = color_edge(col(-8.), col(-4.)) as usize + color_edge(col(4.), col(8.)) as usize;
        support += usize::from(ed >= 10 && ed * 2 > noise);
        strong += usize::from(ed >= 24);
        near += usize::from(x < 5.0 || y < 5.0 || x > w as f32 - 5.0 || y > h as f32 - 5.0);
    }
    ensure!(
        support * 2 >= rays && strong * 3 >= rays && near * 5 <= rays,
        "insufficient edge evidence"
    );
    let mut out = GrayImage::new(w as u32, h as u32);
    let mut xs = Vec::new();
    for y in 0..h {
        xs.clear();
        let sy = y as f32 + 0.5;
        for i in 0..rays {
            let [x1, y1] = anchors[i];
            let [x2, y2] = anchors[(i + 1) % rays];
            if (y1 > sy) != (y2 > sy) {
                xs.push((x1 + (sy - y1) * (x2 - x1) / (y2 - y1)).round() as usize);
            }
        }
        xs.sort_unstable();
        for p in xs.as_chunks::<2>().0 {
            out.as_mut()[y * w + p[0].min(w)..y * w + p[1].min(w)].fill(255);
        }
    }
    let area = out.as_raw().iter().filter(|v| **v != 0).count();
    ensure!(
        area >= w * h / 50 && area <= w * h * 4 / 5,
        "object is too small or clipped"
    );
    Ok(out)
}
/// Snap a compact approximate foreground to a new closed contour, using
/// its radial extents as a soft prior in the input image's own coordinates.
pub(super) fn refit(rgb: &RgbImage, mask: &GrayImage, center: [f32; 2], radius: f32) -> Option<GrayImage> {
    let prior = Prior { from: center, center, radius, scale: 1. };
    outline(rgb, mask, center, radius, Some(prior)).ok()
}
fn tint([r, g, b]: [u8; 3]) -> usize {
    let y = (r as usize + 2 * g as usize + b as usize) / 128;
    let a = ((r as isize - g as isize + 128).clamp(0, 255) / 8) as usize;
    let c = ((b as isize - g as isize + 128).clamp(0, 255) / 8) as usize;
    y + 8 * a + 256 * c
}
fn balance(
    pixels: &[[u8; 3]],
    mask: &[u8],
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    prior: Option<&Prior>,
) -> Vec<f32> {
    let mut counts = vec![[0f32; 2]; 8192];
    let mut total = [0.0f32; 2];
    let step = (w.max(h) / 144).max(1);
    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
            let idx = y * w + x;
            let m = if let Some(p) = prior {
                let u = ((x as f32 - cx) / p.scale + p.from[0]).round() as usize;
                let v = ((y as f32 - cy) / p.scale + p.from[1]).round() as usize;
                if u >= w || v >= h {
                    0
                } else {
                    mask[u + w * v]
                }
            } else {
                mask[idx]
            };
            let class = usize::from(m > 127);
            counts[tint(pixels[idx])][class] += 1.;
            total[class] += 1.;
        }
    }
    let mut v = vec![0.; 8192];
    for (i, r) in counts.into_iter().enumerate() {
        let a = r[1] / total[1].max(1.);
        let b = r[0] / total[0].max(1.);
        v[i] = (a - b) / (a + b + 0.0005);
    }
    v
}
use super::decode::DecodedVideoFrame;

fn coherent_frame(image: &RgbImage) -> bool {
    let w = image.width() as usize;
    let mut stable = 0;
    let margin = (w / 14).max(4);
    let mut total = 0;
    for row in image.as_raw().chunks_exact(w * 3).step_by(4) {
        let (l, dl) = border(&row[..margin * 3]);
        let (r, dr) = border(&row[(w - margin) * 3..]);
        let [a, b, c] = [0, 1, 2].map(|i| l[i] - r[i]);
        // A broad cast shadow may reach a frame edge. Only tolerate this
        // variation for a low-texture margin with matching chromaticity.
        let lo = l.into_iter().sum::<f32>();
        let hi = r.into_iter().sum::<f32>();
        let dark_margin = lo.min(hi) > lo.max(hi) * 0.60
            && dl + dr < 18.0
            && (a.max(b).max(c) - a.min(b).min(c)) < 10.;
        if ((a + b + c).abs() < 3.0 * 42.0 || dark_margin)
            && a.max(b).max(c) - a.min(b).min(c) < 20.0
            && dl + dr < 38.0
        {
            stable += 1;
        }
        total += 1;
    }
    stable * 100 > total * 92 || backdrop(image).is_some()
}
fn clutter(rgb: &RgbImage, seed: Option<[f32; 2]>) -> Result<GrayImage> {
    let (proposal, center, radius) = locate(rgb, seed)?;
    outline(rgb, &proposal, center, radius, None)
}
#[cfg(test)]
pub fn segment(rgb: &RgbImage, seed: Option<[f32; 2]>) -> Result<GrayImage> {
    validate(rgb, seed)?;
    if coherent_frame(rgb) {
        rows(rgb, seed, None, None)
    } else {
        let found = clutter(rgb, seed)?;
        check_tap(&found, seed)?;
        Ok(found)
    }
}
fn validate(rgb: &RgbImage, seed: Option<[f32; 2]>) -> Result<()> {
    ensure!(rgb.width().min(rgb.height()) >= 16, "short frame");
    ensure!(
        seed.is_none_or(|s| s.into_iter().all(|v| (0.0..=1.0).contains(&v))),
        "invalid tap"
    );
    Ok(())
}
fn check_tap(mask: &GrayImage, seed: Option<[f32; 2]>) -> Result<()> {
    if let Some([x, y]) = seed {
        let p = (x * (mask.width() - 1) as f32).round() as u32;
        let q = (y * (mask.height() - 1) as f32).round() as u32;
        ensure!(mask[(p, q)][0] > 127, "tap outside foreground");
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Prior {
    center: [f32; 2],
    radius: f32,
    from: [f32; 2],
    scale: f32,
}
fn predict(mask: &GrayImage, flow: &[(DVec2, DVec2)]) -> Option<Prior> {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    let mut sx = 0;
    let mut sy = 0;
    let mut count = 0usize;
    for i in (0..w * h).step_by(5) {
        if mask.as_raw()[i] != 0 {
            sx += i % w;
            sy += i / w;
            count += 1;
        }
    }
    if count < 10 {
        return None;
    }
    let center = DVec2::new(sx as f64 / count as f64, sy as f64 / count as f64);
    let radius = (count as f64 * 5.0 / std::f64::consts::PI).sqrt();
    let valid = flow
        .iter()
        .copied()
        .filter(|(a, b)| side(mask, *a, 2) > 0 && b.is_finite())
        .collect::<Vec<_>>();

    let delta = |c: usize| median(&mut valid.iter().map(|(a, b)| b[c] - a[c]).collect::<Vec<_>>());
    let movement = if valid.len() >= 4 {
        DVec2::new(delta(0), delta(1))
    } else {
        DVec2::ZERO
    };
    if movement.length() > radius {
        return None;
    }
    let projected = center + movement;
    let mut scales = valid
        .iter()
        .filter_map(|(a, b)| {
            let d = a.distance(center);
            (d > radius * 0.35).then(|| b.distance(projected) / d)
        })
        .collect::<Vec<_>>();
    let scale = if scales.len() >= 6 {
        median(&mut scales).clamp(0.95, 1.05)
    } else {
        1.0
    };
    Some(Prior {
        center: projected.as_vec2().to_array(),
        radius: (radius * scale) as f32,
        from: center.as_vec2().to_array(),
        scale: scale as f32,
    })
}
pub fn segment_video(
    frames: &[DecodedVideoFrame],
    tracks: &[FeatureTrack],
    seed: Option<[f32; 2]>,
) -> Vec<GrayImage> {
    segment_video_with_mask(frames, tracks, seed, None)
}

/// Segment an object video using an optional Brain-refined frame-0 binary mask (`0` / `255`).
/// When supplied, frame 0 starts directly from the verified mask instead of blind heuristics,
/// and subsequent frames track/propagate forward from it.
pub fn segment_video_with_mask(
    frames: &[DecodedVideoFrame],
    tracks: &[FeatureTrack],
    seed: Option<[f32; 2]>,
    initial_mask: Option<&GrayImage>,
) -> Vec<GrayImage> {
    let mut pairs = vec![Vec::new(); frames.len()];
    for t in tracks {
        for obs in t.obs.windows(2) {
            let [(a, p), (b, q)] = [obs[0], obs[1]];
            if b < frames.len() && b.checked_sub(1) == Some(a) {
                pairs[b].push((p, q));
            }
        }
    }
    let mut masks: Vec<GrayImage> = Vec::with_capacity(frames.len());
    let mut fragments = Vec::new();
    let mut previous_clutter = false;
    let mut tap_lost = false;
    for (i, f) in frames.iter().enumerate() {
        let im = &f.rgb;
        if i == 0 {
            if let Some(ext) = initial_mask {
                let mut m0 = GrayImage::new(im.width(), im.height());
                let (ew, eh) = ext.dimensions();
                let (iw, ih) = im.dimensions();
                if ew > 0 && eh > 0 && iw > 0 && ih > 0 {
                    for y in 0..ih {
                        let sy = ((y as u64 * eh as u64) / ih as u64).min(eh as u64 - 1) as u32;
                        for x in 0..iw {
                            let sx = ((x as u64 * ew as u64) / iw as u64).min(ew as u64 - 1) as u32;
                            m0.put_pixel(x, y, image::Luma([if ext.get_pixel(sx, sy)[0] >= 128 { 255 } else { 0 }]));
                        }
                    }
                }
                if m0.as_raw().iter().any(|&v| v == 255) {
                    previous_clutter = !coherent_frame(im);
                    masks.push(m0);
                    continue;
                }
            }
        }
        let tap = if i == 0 { seed } else { None };
        let mut small = Vec::new();
        let mask = (|| -> Result<GrayImage> {
            validate(im, tap)?;
            ensure!(!tap_lost, "the selected target was lost");
            let previous = masks.last().filter(|m| m.dimensions() == im.dimensions());
            let prior = previous.and_then(|p| predict(p, &pairs[i]));
            if !previous_clutter && coherent_frame(im) {
                return rows(im, tap, prior.as_ref(), Some(&mut small));
            }
            previous_clutter = true;
            if let (Some(p), Some(hint)) = (previous, prior) {
                return outline(im, p, hint.center, hint.radius, Some(hint));
            }
            ensure!(
                tap.is_some() || seed.is_none(),
                "selected foreground cannot be verified"
            );
            let mask = clutter(im, tap)?;
            check_tap(&mask, tap)?;
            Ok(mask)
        })();
        if mask.is_ok() {
            fragments.extend(small.into_iter().map(|p| (i, p)));
        }
        tap_lost = seed.is_some() && mask.is_err();
        masks.push(mask.unwrap_or_else(|_| GrayImage::new(im.width(), im.height())));
    }
    fragments.retain(|(i, p)| confirmed_fragment(frames, &masks, *i, p));
    for (i, pts) in fragments {
        for j in pts {
            masks[i].as_mut()[j] = 255;
        }
    }
    masks
}
// A single subpixel seam can disconnect a long narrow piece from the rest
// of a moving silhouette. Retain only actually measured candidate pixels
// supported by the same small displacement in both adjacent frames.
fn confirmed_fragment(
    frames: &[DecodedVideoFrame],
    masks: &[GrayImage],
    index: usize,
    fragment: &[usize],
) -> bool {
    if index == 0 || index + 1 >= masks.len() {
        return false;
    }
    let mask = &masks[index];
    let (before, after) = (&masks[index - 1], &masks[index + 1]);
    if before.dimensions() != mask.dimensions() || after.dimensions() != mask.dimensions() {
        return false;
    }
    let (w, h) = (mask.width() as isize, mask.height() as isize);
    let span = (w.max(h) / 40).clamp(4, 16);
    let sample = fragment
        .iter()
        .step_by(fragment.len().div_ceil(48))
        .copied()
        .collect::<Vec<_>>();
    let colors = [index - 1, index, index + 1].map(|i| frames[i].rgb.as_raw().as_chunks::<3>().0);
    let required = (sample.len() * 3).div_ceil(5);
    for y in -span..=span {
        for x in -span..=span {
            let shift = y * w + x;
            let mut votes = 0;
            for (j, &p) in sample.iter().enumerate() {
                if votes + sample.len() - j < required {
                    break;
                }
                let px = p as isize % w;
                let py = p as isize / w;
                if px < x.abs() || px + x.abs() >= w || py < y.abs() || py + y.abs() >= h {
                    continue;
                }
                let (a, b) = ((p as isize - shift) as usize, (p as isize + shift) as usize);
                if before.as_raw()[a] > 127
                    && after.as_raw()[b] > 127
                    && color_edge(colors[0][a], colors[1][p]) < 52
                    && color_edge(colors[2][b], colors[1][p]) < 52
                {
                    votes += 1;
                    if votes >= required {
                        return true;
                    }
                }
            }
        }
    }
    false
}
#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};
    #[test]
    fn segmented_aperture_thin_supports_and_ambiguous_tap() {
        // No particular backdrop color, horizon or center required.
        let desired = |x: u32, y: u32| {
            let legs = (38..=40).contains(&x) || (78..=80).contains(&x);
            ((36..83).contains(&x)
                && (18..56).contains(&y)
                && !((48..72).contains(&x) && (26..47).contains(&y)))
                || legs && (56..86).contains(&y)
        };
        let image = RgbImage::from_fn(128, 96, |x, y| {
            if desired(x, y) {
                Rgb([41, 30, 17])
            } else {
                let c = 130 + (x / 5 + (x + y) % 7) as u8;
                if y < 64 {
                    Rgb([c, c - 20, c])
                } else {
                    Rgb([c - 20, c + 10, c])
                }
            }
        });
        let mask = segment(&image, None).unwrap();
        for (x, y, p) in mask.enumerate_pixels() {
            assert_eq!(p[0], if desired(x, y) { 255 } else { 0 });
        }
        let pair = RgbImage::from_fn(128, 96, |x, y| {
            Rgb(
                [if (20..70).contains(&y) && ((20..50).contains(&x) || (78..108).contains(&x)) {
                    202
                } else {
                    30
                }; 3],
            )
        });
        assert!(segment(&pair, None).is_err());
        let selected = segment(&pair, Some([0.72, 0.45])).unwrap();
        assert_eq!(selected[(33, 42)][0], 0);
        assert_eq!(selected[(93, 42)][0], 255);
        assert!(segment(&pair, Some([0.5, 0.8])).is_err());
    }
    #[test]
    fn distinct_neutral_parts_and_taps_survive_shadow_cleanup() {
        // Single-piece, two-tone silhouette against a clean, lighter sweep.
        let scene = RgbImage::from_fn(176, 154, |x, y| {
            image::Rgb(if (45..128).contains(&x) && (19..105).contains(&y) {
                [30, 115, 174]
            } else if (39..134).contains(&x) && (105..125).contains(&y) {
                [141, 141, 141]
            } else {
                [197; 3]
            })
        });
        for tap in [None, Some([0.5, 0.75])] {
            let result = segment(&scene, tap).unwrap();
            assert_eq!(result[(53, 116)][0], 255);
            assert_eq!(result[(107, 95)][0], 255);
            assert_eq!(result[(80, 140)][0], 0);
        }
    }

    #[test]
    fn no_signal_invalid_tap_and_noise_are_not_foregrounds() {
        let blank = RgbImage::new(160, 128);
        assert!(segment(&blank, None).is_err());
        for xy in [[f32::NAN, 0.0], [-0.1, 0.0], [0.0, 1.5], [0.5, 0.5]] {
            assert!(segment(&blank, Some(xy)).is_err());
        }
        assert!(segment(&RgbImage::new(0, 12), None).is_err());
        let mut s = 4u32;
        let noise = RgbImage::from_fn(160, 128, |_, _| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            Rgb(s.to_le_bytes()[1..].try_into().unwrap())
        });
        assert!(segment(&noise, None).is_err());
    }
    fn scene(front: f64, back: f64) -> (Vec<FeatureTrack>, Vec<GrayImage>) {
        let masks = (0..15)
            .map(|_| {
                GrayImage::from_fn(240, 160, |x, y| {
                    Luma([if (56..184).contains(&x) && (40..120).contains(&y) {
                        255
                    } else {
                        0
                    }])
                })
            })
            .collect();
        let tracks = (0..45)
            .map(|i| {
                let subject = i >= 30;
                let start = DVec2::new(
                    75.0 + 12.0 * (i % 5) as f64,
                    if subject {
                        65.0 + 9.0 * (i % 3) as f64
                    } else {
                        6.0 + 4.0 * (i % 6) as f64
                    },
                );
                let d = DVec2::new(if subject { front } else { back }, 0.0);
                FeatureTrack {
                    id: 2 * i + 17,
                    color: [i as u8, 42, 99],
                    obs: (0..15).map(|f| (f, start + f as f64 * d)).collect(),
                }
            })
            .collect();
        (tracks, masks)
    }
    #[test]
    fn masks_and_relative_flow_disambiguate_modes() {
        for (front, back, expected) in [
            (2.0, 0.0, Motion::Turntable),
            (1.0, -2.0, Motion::Orbit),
            (0.0, 0.0, Motion::Uncertain),
            (0.001, 0.01, Motion::Uncertain),
            (1.0, 1.0, Motion::Uncertain),
        ] {
            let (tracks, masks) = scene(front, back);
            assert_eq!(motion(&tracks, &masks), expected);
            assert_eq!(motion(&tracks[30..], &masks), Motion::Uncertain);
            assert_eq!(motion(&tracks[..30], &masks), Motion::Uncertain);
            assert_eq!(motion(&tracks, &[]), Motion::Uncertain);
        }
    }
    #[test]
    fn object_tracks_retain_rgb_exclude_static_and_break_at_loss() {
        let (mut tracks, masks) = scene(2.0, 0.0);
        let still = tracks[31].obs[0].1;
        for (_, xy) in &mut tracks[31].obs {
            *xy = still;
        }
        tracks[30].obs[0].1.y = 7.0; // Background birth RGB cannot follow the object.
        tracks[32].obs[5].1.y = 120.0;
        tracks[33].obs[4].1.x = f64::NAN;
        let kept = foreground_tracks(&tracks, &masks);
        assert_eq!(kept.len(), 13);
        assert_eq!(kept[0].obs.len(), 5);
        assert_eq!(kept[1].obs.len(), 4);
        for (i, t) in kept.iter().enumerate() {
            assert_eq!(t.id, i);
            assert_eq!(t.color, tracks[i + 32].color);
            for &(f, p) in &t.obs {
                assert_eq!(side(&masks[f], p, 1), 1)
            }
        }
        let frames = keyframes(&kept, &masks);
        assert_eq!(frames[0], 0);
        assert_eq!(*frames.last().unwrap(), 14);
        assert!(frames.len() >= 2);
        assert!(keyframes(&[], &masks).is_empty());
    }
    fn frame(i: usize, rgb: RgbImage) -> DecodedVideoFrame {
        let (gray, sharpness) = super::super::decode::rgb_to_gray_and_sharpness(&rgb);
        DecodedVideoFrame {
            index: i,
            time_ms: i as u64 * 80,
            width: rgb.width(),
            height: rgb.height(),
            rgb,
            gray,
            sharpness,
        }
    }
    #[test]
    fn first_tap_tracks_selected_region_and_abstains_after_loss() {
        let frames = (0..10)
            .map(|i| {
                frame(
                    i,
                    RgbImage::from_fn(200, 144, |x, y| {
                        let start = 22 + 6 * i as u32;
                        let small =
                            (start..start + 38).contains(&x) && (43..91).contains(&y) && i != 7;
                        let large = (122..174).contains(&x) && (25..115).contains(&y);
                        Rgb([if small {
                            177
                        } else if large {
                            213
                        } else {
                            39
                        }; 3])
                    }),
                )
            })
            .collect::<Vec<_>>();
        let masks = segment_video(&frames, &[], Some([0.20, 0.43]));
        assert_eq!(masks.len(), frames.len());
        for (i, m) in masks.iter().enumerate() {
            assert_eq!(m[(40 + 6 * i as u32, 61)][0], if i < 7 { 255 } else { 0 });
            assert_eq!(m[(150, 65)][0], 0);
        }
        for tap in [[0.02, 0.1], [f32::INFINITY, 0.2], [0.5, -0.1]] {
            let masks = segment_video(&frames, &[], Some(tap));
            assert_eq!(masks.len(), frames.len());
            assert!(masks.iter().all(|m| m.as_raw().iter().all(|v| *v == 0)));
        }
    }

    #[test]
    fn existing_tracker_recovers_relative_motion_without_using_reference_masks() {
        // A drifting textured patch on a stationary textured backdrop, and a
        // second sequence in which background and patch move independently.
        let texture = |x: u32, y: u32| {
            let mut z = x.wrapping_mul(0x9e3779b9) ^ y.wrapping_mul(0x85ebca6b);
            z = z.wrapping_mul(0x9e3779b9);
            (z >> 24) as u8
        };
        for (bg, kind) in [(0, Motion::Turntable), (1, Motion::Orbit)] {
            let frames = (0..16)
                .map(|i| {
                    frame(
                        i,
                        RgbImage::from_fn(240, 180, |x, y| {
                            let dx = 2 * i as u32;
                            if (57 + dx..151 + dx).contains(&x) && (44..136).contains(&y) {
                                let t = texture((x - dx) / 3, y / 3) / 4;
                                Rgb([25 + t, 42 + t, 33 + t])
                            } else {
                                let t = texture((x + bg * i as u32) / 3, y / 3) / 12;
                                Rgb([169 + t, 173 + t, 189 + t])
                            }
                        }),
                    )
                })
                .collect::<Vec<_>>();
            let tracking = super::super::track::track_video_features(&frames, 280);
            let masks = segment_video(&frames, &tracking.tracks, None);
            assert_eq!(motion(&tracking.tracks, &masks), kind);
            if kind == Motion::Turntable {
                let tracks = foreground_tracks(&tracking.tracks, &masks);
                assert!(keyframes(&tracks, &masks).len() >= 2);
                for t in tracks {
                    for (f, p) in t.obs {
                        let dx = 2.0 * f as f64;
                        assert!(
                            (57.0 + dx..151.0 + dx).contains(&p.x) && (44.0..136.0).contains(&p.y)
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn disconnected_support_requires_two_neighbors_and_never_bridges_the_break() {
        fn sequence(extra: bool, last_support: bool, wrong_color: bool) -> Vec<DecodedVideoFrame> {
            (0..3)
                .map(|i| {
                    frame(
                        i,
                        RgbImage::from_fn(180, 136, |x, y| {
                            let stem_x = 59 + 2 * i as u32;
                            let body = (45..135).contains(&x) && (23..66).contains(&y);
                            let stem = (stem_x..stem_x + 4).contains(&x)
                                && (66..117).contains(&y)
                                && (i != 1 || y != 66)
                                && (i != 2 || last_support);
                            let debris = extra
                                && i == 1
                                && (111..115).contains(&x)
                                && (67..119).contains(&y);
                            if body {
                                Rgb([26, 29, 31])
                            } else if stem && wrong_color && i == 1 {
                                Rgb([42, 78, 143])
                            } else if stem || debris {
                                Rgb([235, 148, 74])
                            } else {
                                Rgb([175, 186, 192])
                            }
                        }),
                    )
                })
                .collect()
        }
        let frames = sequence(true, true, false);
        let direct = segment(&frames[1].rgb, None).unwrap();
        assert_eq!(direct[(62, 90)][0], 0);
        let masks = segment_video(&frames, &[], None);
        for y in 67..117 {
            assert_eq!(masks[1][(62, y)][0], 255, "supported fragment y={y}");
            assert_eq!(masks[1][(112, y)][0], 0, "transient debris y={y}");
        }
        assert_eq!(masks[1][(62, 66)][0], 0, "preserve actual one-row gap");
        assert_eq!(
            segment_video(&sequence(false, false, false), &[], None)[1][(62, 90)][0],
            0
        );
        assert_eq!(
            segment_video(&sequence(false, true, true), &[], None)[1][(62, 90)][0],
            0
        );
    }

    #[test]
    fn clutter_contour_follows_a_tap_then_rejects_a_blank_exposure() {
        let frames = (0..5)
            .map(|i| {
                frame(
                    i,
                    RgbImage::from_fn(240, 168, |x, y| {
                        if i == 4 {
                            return Rgb([124; 3]);
                        }
                        let dx = x as i32 - (98 + 5 * i as i32);
                        let dy = y as i32 - 80;
                        if dx * dx + dy * dy < 43 * 43 {
                            Rgb([56, 134, 202])
                        } else if x + y / 3 < 130 {
                            Rgb([192, 152, 103])
                        } else {
                            Rgb([103, 105, 91])
                        }
                    }),
                )
            })
            .collect::<Vec<_>>();
        let masks = segment_video(&frames, &[], Some([0.40, 0.46]));
        for (i, m) in masks.iter().enumerate() {
            if i == 4 {
                assert!(m.as_raw().iter().all(|v| *v == 0));
                continue;
            }
            let mut mismatch = 0usize;
            for (x, y, pixel) in m.enumerate_pixels() {
                let dx = x as i32 - (98 + 5 * i as i32);
                let dy = y as i32 - 80;
                mismatch += usize::from((pixel[0] != 0) != (dx * dx + dy * dy < 43 * 43));
            }
            assert!(mismatch < 550, "frame {i} mask has {mismatch} errors");
        }
    }

    #[test]
    fn motion_requires_repeated_temporal_support_and_finite_observations() {
        let (mut tracks, mut masks) = scene(1.0, 0.0);
        let valid = masks[0].clone();
        for m in &mut masks[5..] {
            m.as_mut().fill(0);
        }
        assert_eq!(motion(&tracks, &masks), Motion::Uncertain);
        for t in &mut tracks {
            t.obs[0].0 = usize::MAX;
            t.obs[1].1.x = f64::NAN;
        }
        assert_eq!(motion(&tracks, &masks), Motion::Uncertain);
        assert!(foreground_tracks(&tracks, &masks).is_empty());
        assert_eq!(side(&valid, DVec2::new(-0.1, 60.), 1), 0);
        assert_eq!(side(&valid, DVec2::new(f64::INFINITY, 60.), 1), 0);
    }
}
// A consistently saturated backing can pass through several different
// lighting levels. Test the direction of its opponent colors, without
// assuming which hue it has. Never invoke this on an achromatic wall.
fn backdrop(rgb: &RgbImage) -> Option<[f32; 3]> {
    let mut uv = [0f32; 2];
    let mut total = 0usize;
    let w = rgb.width() as usize;
    for row in rgb.as_raw().chunks_exact(w * 3).step_by(4) {
        for i in [w / 32, w - w / 32 - 1] {
            let [r, g, b] = row.as_chunks::<3>().0[i].map(|q| q as f32);
            uv[0] += r - g;
            uv[1] += b - g;
            total += 1;
        }
    }
    let [u, v] = uv.map(|a| a / total as f32);
    let mag = (u * u + v * v).sqrt();
    if mag < 32.0 {
        return None;
    }
    let mut agrees = 0;
    for row in rgb.as_raw().chunks_exact(w * 3).step_by(4) {
        for i in [w / 32, w - w / 32 - 1] {
            let [r, g, b] = row.as_chunks::<3>().0[i].map(|q| q as f32);
            let dp = (r - g) * u + (b - g) * v;
            let tangent = ((r - g) * v - (b - g) * u).abs();
            agrees += usize::from(dp > 0.55 * mag * mag && tangent < 16. * mag);
        }
    }
    (agrees * 5 >= total * 4).then_some([u / mag, v / mag, mag])
}
