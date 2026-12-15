//! Temporal refinement of per-frame foreground masks using measured image color
//! and KLT feature-track evidence across continuous time intervals.
//!
//! Runs on CPU using only observed frames and existing tracks.
//! Guards against shot cuts, empty/lost frames, disocclusion smears,
//! occlusion erosion, 3D-perspective edge over-trimming, and removal of an
//! explicit tap seed.

use crate::video::{decode::DecodedVideoFrame, track::FeatureTrack};
use glam::DVec2;
use image::GrayImage;

mod consensus;
mod grid;
mod motion;
mod snap;
#[cfg(test)]
mod tests;

struct Motion {
    step_fg_fwd: Vec<Sim2>,
    step_fg_bwd: Vec<Sim2>,
    step_bg_fwd: Vec<Sim2>,
    step_bg_bwd: Vec<Sim2>,
}
struct Pins {
    fg_track_pts: Vec<Vec<(usize, usize)>>,
    bg_track_pts: Vec<Vec<(usize, usize)>>,
}
struct Clip<'a> {
    coarse: &'a [Option<CoarseFrame>],
    motion: &'a Motion,
    pins: &'a Pins,
    tap_px: Option<(usize, usize)>,
}

/// 2D similarity transform mapping point `p` -> `[a*x - b*y + tx, b*x + a*y + ty]`.
#[derive(Clone, Copy, Debug)]
struct Sim2 {
    a: f64,
    b: f64,
    tx: f64,
    ty: f64,
    valid: bool,
    inlier_err: f64,
    inliers: usize,
}

impl Sim2 {
    fn invalid() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            tx: 0.0,
            ty: 0.0,
            valid: false,
            inlier_err: f64::INFINITY,
            inliers: 0,
        }
    }

    fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            tx: 0.0,
            ty: 0.0,
            valid: true,
            inlier_err: 0.0,
            inliers: 0,
        }
    }

    #[inline]
    fn apply(self, x: f64, y: f64) -> (f64, f64) {
        (
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        )
    }

    #[inline]
    fn apply_vec(self, p: DVec2) -> DVec2 {
        let (x, y) = self.apply(p.x, p.y);
        DVec2::new(x, y)
    }

    /// Compose `self` after `first`: `p -> self(first(p))`.
    fn compose(self, first: Self) -> Self {
        if !self.valid || !first.valid {
            return Self::invalid();
        }
        let a = self.a * first.a - self.b * first.b;
        let b = self.b * first.a + self.a * first.b;
        let tx = self.a * first.tx - self.b * first.ty + self.tx;
        let ty = self.b * first.tx + self.a * first.ty + self.ty;
        Self {
            a,
            b,
            tx,
            ty,
            valid: true,
            inlier_err: self.inlier_err + first.inlier_err,
            inliers: self.inliers.min(first.inliers),
        }
    }

    fn invert(self) -> Self {
        if !self.valid {
            return Self::invalid();
        }
        let det = self.a * self.a + self.b * self.b;
        if det < 1e-6 {
            return Self::invalid();
        }
        let ia = self.a / det;
        let ib = -self.b / det;
        let itx = -(ia * self.tx - ib * self.ty);
        let ity = -(ib * self.tx + ia * self.ty);
        Self {
            a: ia,
            b: ib,
            tx: itx,
            ty: ity,
            valid: true,
            inlier_err: self.inlier_err,
            inliers: self.inliers,
        }
    }

    #[inline]
    fn scaled_f32(self, inv_step: f64) -> Sim2F32 {
        Sim2F32 {
            a: self.a as f32,
            b: self.b as f32,
            tx: (self.tx * inv_step) as f32,
            ty: (self.ty * inv_step) as f32,
            valid: self.valid,
        }
    }
}

#[derive(Clone, Copy)]
struct Sim2F32 {
    a: f32,
    b: f32,
    tx: f32,
    ty: f32,
    valid: bool,
}

impl Sim2F32 {
    #[inline]
    fn apply(self, x: f32, y: f32) -> (f32, f32) {
        (
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrackClass {
    Neutral,
    ConfirmedFg,
    ConfirmedBg,
}

#[derive(Clone, Copy)]
struct FrameStats {
    valid: bool,
    w: usize,
    h: usize,
    cx: f64,
    cy: f64,
    radius: f64,
}

struct CoarseFrame {
    cw: usize,
    ch: usize,
    step: usize,
    rgb: Vec<[u8; 3]>,
    mask: Vec<u8>,
    /// 8x8x8 quantized color log-odds in [-1.0, +1.0]: >0 favors FG, <0 favors BG.
    log_odds: [f32; 512],
    /// Exterior background probability per quantized RGB bin.
    bg_prob: [f32; 512],
    has_color_model: bool,
}

#[inline]
fn color_diff(a: [u8; 3], b: [u8; 3]) -> u16 {
    let dr = a[0] as i16 - b[0] as i16;
    let dg = a[1] as i16 - b[1] as i16;
    let db = a[2] as i16 - b[2] as i16;
    let c = dr.max(dg).max(db) - dr.min(dg).min(db);
    let y = (dr + 2 * dg + db).abs();
    ((2 * c + y) / 4) as u16
}

#[inline]
fn color_bin(rgb: [u8; 3]) -> usize {
    ((rgb[0] as usize >> 5) << 6) | ((rgb[1] as usize >> 5) << 3) | (rgb[2] as usize >> 5)
}

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mid = vals.len() / 2;
    *vals.select_nth_unstable_by(mid, f64::total_cmp).1
}

/// Interior/exterior mask check with radius `r` pixels (1 = strictly FG, -1 = strictly BG, 0 = boundary/oob).
#[inline]
fn mask_side(m: &GrayImage, p: DVec2, r: usize) -> i8 {
    let (w, h) = (m.width() as usize, m.height() as usize);
    if !p.is_finite() || p.x < 0.0 || p.y < 0.0 || p.x >= w as f64 || p.y >= h as f64 {
        return 0;
    }
    let x = p.x.round() as usize;
    let y = p.y.round() as usize;
    if x < r || y < r || x + r >= w || y + r >= h {
        return 0;
    }
    let raw = m.as_raw();
    let i = y * w + x;
    let fg = raw[i] >= 128;
    if (raw[i - r] >= 128) == fg
        && (raw[i + r] >= 128) == fg
        && (raw[i - r * w] >= 128) == fg
        && (raw[i + r * w] >= 128) == fg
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

/// Fast 16x16 RGB signature for shot-cut detection.
fn frame_thumb(frame: &DecodedVideoFrame) -> [[u8; 3]; 256] {
    let mut out = [[0u8; 3]; 256];
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w == 0 || h == 0 {
        return out;
    }
    let raw = frame.rgb.as_raw();
    for gy in 0..16 {
        let y = ((gy * h + h / 2) / 16).min(h - 1);
        for gx in 0..16 {
            let x = ((gx * w + w / 2) / 16).min(w - 1);
            let idx = (y * w + x) * 3;
            out[gy * 16 + gx] = [raw[idx], raw[idx + 1], raw[idx + 2]];
        }
    }
    out
}

fn thumb_l1(a: &[[u8; 3]; 256], b: &[[u8; 3]; 256]) -> f64 {
    let mut sum = 0u64;
    for i in 0..256 {
        sum += a[i][0].abs_diff(b[i][0]) as u64
            + a[i][1].abs_diff(b[i][1]) as u64
            + a[i][2].abs_diff(b[i][2]) as u64;
    }
    sum as f64 / (256.0 * 3.0)
}

fn mask_iou(a: &GrayImage, b: &GrayImage) -> f64 {
    if a.dimensions() != b.dimensions() {
        return 0.0;
    }
    let ra = a.as_raw();
    let rb = b.as_raw();
    let (mut inter, mut uni) = (0usize, 0usize);
    for i in (0..ra.len()).step_by(4) {
        let fa = ra[i] >= 128;
        let fb = rb[i] >= 128;
        if fa && fb {
            inter += 1;
        }
        if fa || fb {
            uni += 1;
        }
    }
    if uni == 0 {
        0.0
    } else {
        inter as f64 / uni as f64
    }
}

/// Refine per-frame foreground masks using measured image color and KLT track evidence across time.
pub(super) fn refine(
    frames: &[DecodedVideoFrame],
    tracks: &[FeatureTrack],
    masks: &[GrayImage],
    // Read the full track context, but only refine the independent fusion set.
    output: &mut [Option<GrayImage>],
    seed: Option<[f32; 2]>,
) {
    let n = frames.len();
    if n < 2 || masks.len() != n || output.len() != n {
        return;
    }

    // --- Stage 0: Frame stats, tap anchor, and shot-cut / empty-frame segmentation ---
    let mut stats = Vec::with_capacity(n);
    for f in 0..n {
        let (fw, fh) = (frames[f].width as usize, frames[f].height as usize);
        let m = &masks[f];
        if fw < 16 || fh < 16 || m.width() as usize != fw || m.height() as usize != fh {
            stats.push(FrameStats {
                valid: false,
                w: fw,
                h: fh,
                cx: 0.0,
                cy: 0.0,
                radius: 0.0,
            });
            continue;
        }
        let raw = m.as_raw();
        let mut cnt = 0usize;
        let mut sx = 0usize;
        let mut sy = 0usize;
        for i in (0..raw.len()).step_by(4) {
            if raw[i] >= 128 {
                cnt += 1;
                sx += i % fw;
                sy += i / fw;
            }
        }
        if cnt == 0 {
            if let Some(pos) = raw.iter().position(|&v| v >= 128) {
                cnt = 1;
                sx = pos % fw;
                sy = pos / fw;
            }
        }
        if cnt == 0 {
            stats.push(FrameStats {
                valid: false,
                w: fw,
                h: fh,
                cx: 0.0,
                cy: 0.0,
                radius: 0.0,
            });
        } else {
            let est_fg = cnt * 4;
            let cx = sx as f64 / cnt as f64;
            let cy = sy as f64 / cnt as f64;
            let radius = (est_fg as f64 / std::f64::consts::PI).sqrt().max(6.0);
            stats.push(FrameStats {
                valid: true,
                w: fw,
                h: fh,
                cx,
                cy,
                radius,
            });
        }
    }

    // Tap pixel protection on frame 0 (only if valid and initially inside mask).
    let tap_px: Option<(usize, usize)> = seed.and_then(|[sx, sy]| {
        if !stats[0].valid || !(0.0..=1.0).contains(&sx) || !(0.0..=1.0).contains(&sy) {
            return None;
        }
        let tx = (sx * (stats[0].w - 1) as f32).round() as usize;
        let ty = (sy * (stats[0].h - 1) as f32).round() as usize;
        if masks[0].as_raw()[ty * stats[0].w + tx] >= 128 {
            Some((tx, ty))
        } else {
            None
        }
    });

    // Track observation counts and consecutive-step link counts for cut detection.
    let mut obs_per_frame = vec![0usize; n];
    let mut step_links = vec![0usize; n];
    let mut fg_step_links = vec![0usize; n];
    for tr in tracks {
        for &(f, p) in &tr.obs {
            if f < n && p.is_finite() {
                obs_per_frame[f] += 1;
            }
        }
        for win in tr.obs.windows(2) {
            let (a, pa) = win[0];
            let (b, pb) = win[1];
            if b < n && a + 1 == b && pa.is_finite() && pb.is_finite() {
                step_links[a] += 1;
                if stats[a].valid
                    && stats[b].valid
                    && mask_side(&masks[a], pa, 1) > 0
                    && mask_side(&masks[b], pb, 1) > 0
                {
                    fg_step_links[a] += 1;
                }
            }
        }
    }

    let mut dts: Vec<f64> = frames
        .windows(2)
        .filter_map(|w| {
            let dt = w[1].time_ms.saturating_sub(w[0].time_ms);
            (dt > 0).then_some(dt as f64)
        })
        .collect();
    let med_dt = median_f64(&mut dts);
    let thumbs: Vec<[[u8; 3]; 256]> = frames.iter().map(frame_thumb).collect();

    let mut connected = vec![false; n.saturating_sub(1)];
    for f in 0..(n - 1) {
        if !stats[f].valid
            || !stats[f + 1].valid
            || stats[f].w != stats[f + 1].w
            || stats[f].h != stats[f + 1].h
        {
            continue;
        }
        let dt = frames[f + 1].time_ms.saturating_sub(frames[f].time_ms) as f64;
        if med_dt > 0.0 && dt > med_dt * 5.5 {
            continue;
        }
        let active_min = obs_per_frame[f].min(obs_per_frame[f + 1]);
        let links = step_links[f];
        let diff = thumb_l1(&thumbs[f], &thumbs[f + 1]);
        if active_min >= 12 && (links < 4 || links * 10 < active_min) {
            continue;
        }
        let iou = mask_iou(&masks[f], &masks[f + 1]);
        if diff > 38.0 && (links * 3 < active_min || iou < 0.35) {
            continue;
        }
        let cdist = ((stats[f].cx - stats[f + 1].cx).powi(2)
            + (stats[f].cy - stats[f + 1].cy).powi(2))
        .sqrt();
        let rmax = stats[f].radius.max(stats[f + 1].radius);
        if iou < 0.12 && fg_step_links[f] < 3 && cdist > 0.55 * rmax {
            continue;
        }
        connected[f] = true;
    }

    let mut segments: Vec<(usize, usize)> = Vec::new();
    let mut s = 0usize;
    while s < n {
        if !stats[s].valid {
            s += 1;
            continue;
        }
        let mut e = s + 1;
        while e < n && connected[e - 1] {
            e += 1;
        }
        if e - s >= 2 {
            segments.push((s, e));
        }
        s = e;
    }
    if segments.is_empty() {
        return;
    }

    let mut frame_seg = vec![usize::MAX; n];
    for (si, &(a, b)) in segments.iter().enumerate() {
        frame_seg[a..b].fill(si);
    }

    let motion = motion::fit(tracks, masks, &stats, &connected);
    // Coarse colour models are independent. No worker may read a corrected
    // neighbour. Limit both passes by the same CPU policy as the tracker.
    let mut coarse: Vec<Option<CoarseFrame>> = (0..n).map(|_| None).collect();
    let chunk = n.div_ceil(crate::video::workers(6));
    std::thread::scope(|scope| {
        for (part, group) in coarse.chunks_mut(chunk).enumerate() {
            let frame_seg = &frame_seg;
            let stats = &stats;
            scope.spawn(move || {
                for (i, cell) in group.iter_mut().enumerate() {
                    let f = part * chunk + i;
                    if frame_seg[f] == usize::MAX {
                        continue;
                    }
                    let step = (stats[f].w.max(stats[f].h) / 160).clamp(2, 3);
                    *cell = Some(grid::build_coarse(&frames[f], &masks[f], step));
                }
            });
        }
    });
    let pins = motion::classify(tracks, masks, &stats, &frame_seg, &coarse, &motion);
    let context = &Clip {
        coarse: &coarse,
        motion: &motion,
        pins: &pins,
        tap_px,
    };
    std::thread::scope(|scope| {
        for (part, group) in output.chunks_mut(chunk).enumerate() {
            let frame_seg = &frame_seg;
            let segments = &segments;
            scope.spawn(move || {
                for (i, out) in group.iter_mut().enumerate() {
                    let Some(mask) = out else { continue };
                    let f = part * chunk + i;
                    let Some(&interval) = segments.get(frame_seg[f]) else {
                        continue;
                    };
                    if let Some(proposal) = consensus::propose(f, interval, context) {
                        snap::apply(
                            &frames[f],
                            context.coarse[f].as_ref().unwrap(),
                            &proposal,
                            mask,
                            tap_px,
                        );
                    }
                }
            });
        }
    });
}
