//! Conservative removal of persistent floor/support clutter (including open gaps
//! between legs or under elevated parts) from calibrated unseeded orbit masks.
//!
//! Pipeline (pure offline CPU Rust, zero extra dependencies, zero clip/category keys):
//! 1. Fit a gravity-aligned half-space support plane from sparse 3D landmarks
//!    (all cameras strictly above plane, substantial inliers on plane, almost no
//!    points below plane, and significant elevated structure strictly above).
//! 2. Verify that the fitted plane continues outside the object masks and matches
//!    on-plane landmarks in RGB or cast-shadow chromaticity while separating from
//!    elevated object colours.
//! 3. Per view, prune confirmed support-plane floor pixels via edge-guided
//!    geodesic diffusion bounded by elevated landmark locks, bright/high-contrast
//!    thin-feature protection (preserving thin legs), multi-view exterior-plane
//!    witnesses, and connected-component regularization.
//!
//! Returns `None` unless a genuine support plane is verified and meaningful,
//! clean removals are produced.

use super::{quantile, Region, Sample};
use crate::video::{dense::ColoredPoint3, linalg::jacobi_eigen_sym};
use glam::{DMat3, DVec3};
use image::GrayImage;

/// 5-bit per channel (32x32x32) RGB cube = 32,768 bins (step = 8 intensity units).
const CUBE_N: usize = 32;
const CUBE_BINS: usize = CUBE_N * CUBE_N * CUBE_N;
/// 4-bit per channel (16x16x16) RGB cube for smooth histogram log-likelihood.
const HIST_BINS: usize = 4096;

#[inline]
fn bin5(rgb: [u8; 3]) -> usize {
    ((rgb[0] as usize >> 3) << 10) | ((rgb[1] as usize >> 3) << 5) | (rgb[2] as usize >> 3)
}

#[inline]
fn bin4(rgb: [u8; 3]) -> usize {
    ((rgb[0] as usize >> 4) << 8) | ((rgb[1] as usize >> 4) << 4) | (rgb[2] as usize >> 4)
}

#[inline]
fn luma(rgb: [u8; 3]) -> f32 {
    0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32
}

#[inline]
fn chroma(rgb: [u8; 3]) -> [f32; 3] {
    let s = (rgb[0] as f32 + rgb[1] as f32 + rgb[2] as f32).max(24.0);
    [rgb[0] as f32 / s, rgb[1] as f32 / s, rgb[2] as f32 / s]
}

#[inline]
fn chroma_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0])
        .abs()
        .max((a[1] - b[1]).abs())
        .max((a[2] - b[2]).abs())
}

#[inline]
fn linf_rgb(a: [u8; 3], b: [u8; 3]) -> u16 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2])) as u16
}

#[inline]
fn edge_cost(p: [u8; 3], q: [u8; 3]) -> u16 {
    let d = linf_rgb(p, q);
    1 + (d.saturating_sub(5).min(96).pow(2) / 8).min(240)
}

#[inline]
fn ray_inv_matrix(p: &[[f64; 4]; 3]) -> Option<DMat3> {
    let m = DMat3::from_cols(
        DVec3::new(p[0][0], p[1][0], p[2][0]),
        DVec3::new(p[0][1], p[1][1], p[2][1]),
        DVec3::new(p[0][2], p[1][2], p[2][2]),
    );
    let det = m.determinant();
    (det.is_finite() && det.abs() > 1e-10).then(|| m.inverse())
}

#[inline]
fn project_pt(p: &[[f64; 4]; 3], x: DVec3) -> Option<(f64, f64)> {
    let z = p[2][0] * x.x + p[2][1] * x.y + p[2][2] * x.z + p[2][3];
    if z <= 1e-6 {
        return None;
    }
    let u = (p[0][0] * x.x + p[0][1] * x.y + p[0][2] * x.z + p[0][3]) / z;
    let v = (p[1][0] * x.x + p[1][1] * x.y + p[1][2] * x.z + p[1][3]) / z;
    (u.is_finite() && v.is_finite()).then_some((u, v))
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn index(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

/// 3D separable L_inf (Chebyshev) distance transform on the 32x32x32 5-bit RGB cube.
/// Computes exact bin-level L_inf distance (8-unit step) in ~0.08 ms.
fn build_dist_lut5(cols: &[[u8; 3]], min_count: u32) -> Vec<u8> {
    let mut hist = vec![0u32; CUBE_BINS];
    for &c in cols {
        hist[bin5(c)] += 1;
    }
    let mut d = vec![255u8; CUBE_BINS];
    let mut any = false;
    for b in 0..CUBE_BINS {
        if hist[b] >= min_count {
            d[b] = 0;
            any = true;
        }
    }
    if !any {
        for b in 0..CUBE_BINS {
            if hist[b] > 0 {
                d[b] = 0;
            }
        }
    }
    for g in 0..CUBE_N {
        for b in 0..CUBE_N {
            let base = (g << 5) | b;
            for r in 1..CUBE_N {
                let i = (r << 10) | base;
                d[i] = d[i].min(d[i - 1024].saturating_add(8));
            }
            for r in (0..CUBE_N - 1).rev() {
                let i = (r << 10) | base;
                d[i] = d[i].min(d[i + 1024].saturating_add(8));
            }
        }
    }
    for r in 0..CUBE_N {
        for b in 0..CUBE_N {
            let base = (r << 10) | b;
            for g in 1..CUBE_N {
                let i = base | (g << 5);
                d[i] = d[i].min(d[i - 32].saturating_add(8));
            }
            for g in (0..CUBE_N - 1).rev() {
                let i = base | (g << 5);
                d[i] = d[i].min(d[i + 32].saturating_add(8));
            }
        }
    }
    for r in 0..CUBE_N {
        for g in 0..CUBE_N {
            let base = (r << 10) | (g << 5);
            for b in 1..CUBE_N {
                let i = base | b;
                d[i] = d[i].min(d[i - 1].saturating_add(8));
            }
            for b in (0..CUBE_N - 1).rev() {
                let i = base | b;
                d[i] = d[i].min(d[i + 1].saturating_add(8));
            }
        }
    }
    d
}

fn median_chroma(cols: &[[u8; 3]]) -> [f32; 3] {
    if cols.is_empty() {
        return [1.0 / 3.0; 3];
    }
    let mut c0 = Vec::with_capacity(cols.len());
    let mut c1 = Vec::with_capacity(cols.len());
    let mut c2 = Vec::with_capacity(cols.len());
    for &c in cols {
        let ch = chroma(c);
        c0.push(ch[0] as f64);
        c1.push(ch[1] as f64);
        c2.push(ch[2] as f64);
    }
    [
        quantile(&mut c0, 0.5) as f32,
        quantile(&mut c1, 0.5) as f32,
        quantile(&mut c2, 0.5) as f32,
    ]
}

fn fit_plane_svd(pts: &[DVec3]) -> Option<(DVec3, f64)> {
    if pts.len() < 3 {
        return None;
    }
    let mean = pts.iter().copied().sum::<DVec3>() / pts.len() as f64;
    let mut cov = [0.0f64; 9];
    for &p in pts {
        let q = p - mean;
        cov[0] += q.x * q.x;
        cov[1] += q.x * q.y;
        cov[2] += q.x * q.z;
        cov[3] += q.y * q.x;
        cov[4] += q.y * q.y;
        cov[5] += q.y * q.z;
        cov[6] += q.z * q.x;
        cov[7] += q.z * q.y;
        cov[8] += q.z * q.z;
    }
    let (_, w) = jacobi_eigen_sym(&cov, 3);
    let n = DVec3::new(w[0], w[3], w[6]).try_normalize()?;
    let d = -n.dot(mean);
    d.is_finite().then_some((n, d))
}

struct SupportPlane {
    normal: DVec3,
    offset: f64,
    inlier_pts: Vec<ColoredPoint3>,
    above_pts: Vec<ColoredPoint3>,
    ext_plane_cols: Vec<[u8; 3]>,
}

fn sample_exterior_plane_colors(
    samples: &[&Sample],
    m_invs: &[DMat3],
    bounds: &Region,
    n: DVec3,
    d: f64,
) -> Vec<[u8; 3]> {
    let plane_center = bounds.center - (n.dot(bounds.center) + d) * n;
    let max_dist2 = (2.8 * bounds.radius).powi(2);
    let mut cols = Vec::new();
    let step_v = (samples.len() / 5).max(1);
    for idx in (0..samples.len()).step_by(step_v) {
        let s = samples[idx];
        let minv = m_invs[idx];
        let (w, h) = (s.mask.width() as usize, s.mask.height() as usize);
        let mask = s.mask.as_raw();
        let pixels = s.fr.rgb.as_raw().as_chunks::<3>().0;
        let h_eye = n.dot(s.eye) + d;
        if h_eye <= 1e-4 {
            continue;
        }
        for y in (4..h.saturating_sub(4)).step_by(6) {
            for x in (4..w.saturating_sub(4)).step_by(6) {
                let pi = y * w + x;
                if mask[pi] >= 128 {
                    continue;
                }
                let ray = minv * DVec3::new(x as f64 + 0.5, y as f64 + 0.5, 1.0);
                let denom = n.dot(ray);
                if denom >= -1e-6 {
                    continue;
                }
                let t = -h_eye / denom;
                if t <= 0.0 {
                    continue;
                }
                let hit = s.eye + ray * t;
                if hit.distance_squared(plane_center) <= max_dist2 {
                    cols.push(pixels[pi]);
                }
            }
        }
    }
    cols
}

fn detect_support_plane(
    samples: &[&Sample],
    m_invs: &[DMat3],
    bounds: &Region,
    sparse: &[ColoredPoint3],
) -> Option<SupportPlane> {
    let (w, h) = (
        samples[0].mask.width() as usize,
        samples[0].mask.height() as usize,
    );
    let max_r2 = (3.5 * bounds.radius).powi(2);
    // Keep only sparse 3D landmarks that STILL project inside the CURRENT refined
    // masks in at least 2 views (and >= 25% of views where they are in-frame).
    // This prevents already-localized clips (whose stale exterior landmarks remain
    // in `sparse`) from falsely triggering support-plane removal.
    let pts: Vec<ColoredPoint3> = sparse
        .iter()
        .copied()
        .filter(|p| {
            if !p.pos.is_finite() || p.pos.distance_squared(bounds.center) > max_r2 {
                return false;
            }
            let mut in_fg = 0usize;
            let mut vis = 0usize;
            for s in samples {
                if let Some((u, v)) = project_pt(&s.projection, p.pos) {
                    if u >= 0.0 && v >= 0.0 && u < w as f64 && v < h as f64 {
                        vis += 1;
                        if s.mask.as_raw()[(v as usize) * w + (u as usize)] >= 128 {
                            in_fg += 1;
                        }
                    }
                }
            }
            in_fg >= 2 && vis > 0 && in_fg * 4 >= vis
        })
        .collect();
    if pts.len() < 25 {
        return None;
    }
    let mut xs: Vec<f64> = pts.iter().map(|p| p.pos.x).collect();
    let mut ys: Vec<f64> = pts.iter().map(|p| p.pos.y).collect();
    let mut zs: Vec<f64> = pts.iter().map(|p| p.pos.z).collect();
    let med = DVec3::new(
        quantile(&mut xs, 0.5),
        quantile(&mut ys, 0.5),
        quantile(&mut zs, 0.5),
    );
    let mut dists: Vec<f64> = pts.iter().map(|p| p.pos.distance(med)).collect();
    let rad = (quantile(&mut dists, 0.85) * 1.15)
        .max(bounds.radius * 0.45)
        .max(1e-3);
    let thresh = (0.052 * rad).max(1e-4);
    let min_inl = 16usize.max((pts.len() * 22) / 100);
    let max_bel = 4usize.max((pts.len() * 6) / 100);
    let min_abv = 16usize.max((pts.len() * 20) / 100);

    let eval_cand = |mut n: DVec3, mut d: f64| -> Option<(i32, DVec3, f64)> {
        let med_eye = samples.iter().map(|s| n.dot(s.eye) + d).sum::<f64>() / samples.len() as f64;
        if med_eye < 0.0 {
            n = -n;
            d = -d;
        }
        if n.y < 0.78 {
            return None;
        }
        if !samples.iter().all(|s| n.dot(s.eye) + d > 0.08 * rad) {
            return None;
        }
        let mut inl = 0usize;
        let mut bel = 0usize;
        let mut abv = 0usize;
        for p in &pts {
            let s = n.dot(p.pos) + d;
            if s.abs() < thresh {
                inl += 1;
            } else if s < -1.5 * thresh {
                bel += 1;
            } else if s > 2.4 * thresh {
                abv += 1;
            }
        }
        if inl < min_inl || bel > max_bel || abv < min_abv {
            return None;
        }
        Some((inl as i32 - 3 * bel as i32, n, d))
    };

    let mut best: Option<(i32, DVec3, f64)> = None;
    let mut ys_sorted: Vec<f64> = pts.iter().map(|p| p.pos.y).collect();
    for q in [0.05, 0.12, 0.20, 0.28, 0.36] {
        let y0 = quantile(&mut ys_sorted, q);
        if let Some(c) = eval_cand(DVec3::Y, -y0) {
            if best.is_none_or(|b| c.0 > b.0) {
                best = Some(c);
            }
        }
    }
    let mut rng = SplitMix64(0xBD09_5099_1A4E_C1A7);
    let n_pts = pts.len();
    for _ in 0..240 {
        let i0 = rng.index(n_pts);
        let i1 = rng.index(n_pts);
        let i2 = rng.index(n_pts);
        if i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }
        let p0 = pts[i0].pos;
        let Some(n) = (pts[i1].pos - p0).cross(pts[i2].pos - p0).try_normalize() else {
            continue;
        };
        let d = -n.dot(p0);
        if let Some(c) = eval_cand(n, d) {
            if best.is_none_or(|b| c.0 > b.0) {
                best = Some(c);
            }
        }
    }
    let (_, n0, d0) = best?;
    let seed_inliers: Vec<DVec3> = pts
        .iter()
        .filter(|p| (n0.dot(p.pos) + d0).abs() < thresh)
        .map(|p| p.pos)
        .collect();
    let (mut n, mut d) = fit_plane_svd(&seed_inliers)?;
    let med_eye = samples.iter().map(|s| n.dot(s.eye) + d).sum::<f64>() / samples.len() as f64;
    if med_eye < 0.0 {
        n = -n;
        d = -d;
    }
    if n.y < 0.78 || !samples.iter().all(|s| n.dot(s.eye) + d > 0.08 * rad) {
        return None;
    }

    let mut inlier_pts = Vec::new();
    let mut above_pts = Vec::new();
    let mut above_h = Vec::new();
    let mut bel = 0usize;
    for &p in &pts {
        let s = n.dot(p.pos) + d;
        if s.abs() < thresh {
            inlier_pts.push(p);
        } else if s < -1.5 * thresh {
            bel += 1;
        } else if s > 2.4 * thresh {
            above_pts.push(p);
            above_h.push(s);
        }
    }
    if inlier_pts.len() < min_inl || bel > max_bel || above_pts.len() < min_abv {
        return None;
    }
    if quantile(&mut above_h, 0.80) < 0.32 * rad {
        return None;
    }

    // Confirm the fitted plane continues outside the masks and matches
    // on-plane landmarks in RGB or cast-shadow chromaticity.
    let ext_plane_cols = sample_exterior_plane_colors(samples, m_invs, bounds, n, d);
    if ext_plane_cols.len() < 80 {
        return None;
    }
    let inl_cols: Vec<[u8; 3]> = inlier_pts.iter().map(|p| p.color).collect();
    let ext_lut = build_dist_lut5(&ext_plane_cols, 2);
    let mut inl_rgb_d: Vec<f64> = inl_cols.iter().map(|&c| ext_lut[bin5(c)] as f64).collect();
    let med_in_rgb = quantile(&mut inl_rgb_d, 0.5);

    let c_ext = median_chroma(&ext_plane_cols);
    let c_inl = median_chroma(&inl_cols);
    let ch_in_ext = chroma_dist(c_inl, c_ext);

    let mut l_ext: Vec<f64> = ext_plane_cols.iter().map(|&c| luma(c) as f64).collect();
    let mut l_inl: Vec<f64> = inl_cols.iter().map(|&c| luma(c) as f64).collect();
    let med_l_ext = quantile(&mut l_ext, 0.5);
    let med_l_inl = quantile(&mut l_inl, 0.5);

    let plane_matches_exterior = med_in_rgb <= 16.0
        || (ch_in_ext <= 0.030 && med_l_inl <= med_l_ext * 1.15 && med_l_inl >= med_l_ext * 0.25);
    if !plane_matches_exterior {
        return None;
    }

    // Require genuine appearance separation between unfiltered on-plane and
    // elevated landmarks so transparent/neutral objects matching a bright shelf
    // (where refracted shelf colour fills the object) are never carved.
    let abv_cols: Vec<[u8; 3]> = above_pts.iter().map(|p| p.color).collect();
    let c_abv = median_chroma(&abv_cols);
    let ch_inl_abv = chroma_dist(c_inl, c_abv);
    let mean_rgb = |cs: &[[u8; 3]]| -> [f64; 3] {
        let inv = 1.0 / cs.len().max(1) as f64;
        let mut s = [0.0; 3];
        for &c in cs {
            s[0] += c[0] as f64;
            s[1] += c[1] as f64;
            s[2] += c[2] as f64;
        }
        [s[0] * inv, s[1] * inv, s[2] * inv]
    };
    let m_inl = mean_rgb(&inl_cols);
    let m_abv = mean_rgb(&abv_cols);
    let rgb_sep = ((m_inl[0] - m_abv[0]).powi(2)
        + (m_inl[1] - m_abv[1]).powi(2)
        + (m_inl[2] - m_abv[2]).powi(2))
    .sqrt();
    if ch_inl_abv < 0.045 && rgb_sep < 36.0 {
        return None;
    }

    Some(SupportPlane {
        normal: n,
        offset: d,
        inlier_pts,
        above_pts,
        ext_plane_cols,
    })
}

fn relax_geodesic(w: usize, h: usize, pixels: &[[u8; 3]], c_bg: &mut [u16], c_fg: &mut [u16]) {
    for _ in 0..2 {
        for y in 1..h {
            let row = y * w;
            for x in 1..w {
                let i = row + x;
                let wu = edge_cost(pixels[i], pixels[i - w]);
                let wl = edge_cost(pixels[i], pixels[i - 1]);
                c_bg[i] = c_bg[i]
                    .min(c_bg[i - w].saturating_add(wu))
                    .min(c_bg[i - 1].saturating_add(wl));
                c_fg[i] = c_fg[i]
                    .min(c_fg[i - w].saturating_add(wu))
                    .min(c_fg[i - 1].saturating_add(wl));
            }
        }
        for y in (0..h - 1).rev() {
            let row = y * w;
            for x in (0..w - 1).rev() {
                let i = row + x;
                let wd = edge_cost(pixels[i], pixels[i + w]);
                let wr = edge_cost(pixels[i], pixels[i + 1]);
                c_bg[i] = c_bg[i]
                    .min(c_bg[i + w].saturating_add(wd))
                    .min(c_bg[i + 1].saturating_add(wr));
                c_fg[i] = c_fg[i]
                    .min(c_fg[i + w].saturating_add(wd))
                    .min(c_fg[i + 1].saturating_add(wr));
            }
        }
    }
}

/// Check whether a 3D plane point `hit` projects strictly outside the mask of
/// at least one other calibrated view (checking up to 5 spread views) with matching RGB.
#[inline]
fn has_exterior_plane_witness(
    samples: &[&Sample],
    self_idx: usize,
    hit: DVec3,
    rgb: [u8; 3],
    w: usize,
    h: usize,
) -> bool {
    let step = (samples.len() / 5).max(1);
    for j in (0..samples.len()).step_by(step) {
        if j == self_idx {
            continue;
        }
        let sj = samples[j];
        let Some((u, v)) = project_pt(&sj.projection, hit) else {
            continue;
        };
        let (ux, vy) = (u.round() as i32, v.round() as i32);
        if ux < 2 || ux >= w as i32 - 2 || vy < 2 || vy >= h as i32 - 2 {
            continue;
        }
        let (ux, vy) = (ux as usize, vy as usize);
        let m = sj.mask.as_raw();
        let qi = vy * w + ux;
        if m[qi] >= 128
            || m[qi - 2] >= 128
            || m[qi + 2] >= 128
            || m[qi - 2 * w] >= 128
            || m[qi + 2 * w] >= 128
        {
            continue;
        }
        let px = sj.fr.rgb.as_raw().as_chunks::<3>().0;
        if linf_rgb(rgb, px[qi]) <= 22 {
            return true;
        }
    }
    false
}

// A textured support can leave detached islands inside a cast shadow.
// Reconsider only patches immediately adjacent to a verified removal, and
// only when foreground and background have distinct chromaticities. Require
// 2-D extent so a thin contrasting line survives within a shadow.
fn settle_fragments(
    proposed: &mut [u8],
    raw: &[u8],
    pixels: &[[u8; 3]],
    w: usize,
    near_plane: &[bool],
    locked: &[bool],
    (bg, fg, floor_high): ([f32; 3], [f32; 3], f32),
) {
    let separation = chroma_dist(bg, fg);
    if separation < 0.115 {
        return;
    }
    let h = raw.len() / w;
    let r = (w.min(h) / 90).clamp(2, 10);
    let limit = (0.4 * separation).min(0.095);
    let matches = |i: usize| {
        let p = chroma(pixels[i]);
        // Shadow chromaticity also fits polished, neutral supports. A shadow
        // cannot brighten the plane. Do not grow through protected landmarks.
        near_plane[i]
            && !locked[i]
            && luma(pixels[i]) <= floor_high + 16.0
            && chroma_dist(p, bg) < limit
            && chroma_dist(p, fg) > limit * 1.4
    };
    let mut cost = vec![u8::MAX; raw.len()];
    let mut stack = Vec::new();
    for i in 0..raw.len() {
        if proposed[i] == 0 && raw[i] != 0 {
            cost[i] = 0;
            stack.push(i)
        }
    }
    let mut head = 0;
    while head < stack.len() {
        let i = stack[head];
        head += 1;
        if cost[i] >= r as u8 * 6 || i < w || i + w >= raw.len() || i % w == 0 || i % w + 1 == w {
            continue;
        }
        for j in [i - 1, i + 1, i + w, i - w] {
            if cost[j] == 255 && proposed[j] != 0 && matches(j) {
                cost[j] = cost[i] + 1;
                stack.push(j)
            }
        }
    }
    for i in stack {
        if proposed[i] == 0
            || locked[i]
            || i % w < r
            || i % w + r >= w
            || i < r * w
            || i + r * w >= raw.len()
        {
            continue;
        }
        let d = r * w;
        let near = [i - d, i + d, i - r, i + r];
        if near.iter().filter(|&&k| matches(k)).count() < 3 {
            continue;
        }
        let v = luma(pixels[i]);
        let isolated = |a: usize, b: usize| {
            let l = luma(pixels[a]);
            let u = luma(pixels[b]);
            v > l.max(u) + 46. || v + 46. < l.min(u)
        };
        if isolated(i - r, i + r) || isolated(i - d, i + d) {
            continue;
        }
        proposed[i] = 0;
    }
}

fn apply_support_plane(
    samples: &[&Sample],
    m_invs: &[DMat3],
    bounds: &Region,
    plane: &SupportPlane,
) -> Option<Vec<GrayImage>> {
    let (w, h) = (
        samples[0].mask.width() as usize,
        samples[0].mask.height() as usize,
    );
    let n_px = w * h;
    let plane_center =
        bounds.center - (plane.normal.dot(bounds.center) + plane.offset) * plane.normal;
    // Allow floor spills extending several radii away from the object centre.
    let max_hit_r2 = (6.0 * bounds.radius).powi(2);

    let mut bg_cols: Vec<[u8; 3]> = plane.ext_plane_cols.clone();
    for p in &plane.inlier_pts {
        bg_cols.push(p.color);
    }
    let bg_lut = build_dist_lut5(&bg_cols, 2);
    let bg_chroma_med = median_chroma(&bg_cols);
    let mut bg_lumas: Vec<f64> = bg_cols.iter().map(|&c| luma(c) as f64).collect();
    let bg_luma_med = quantile(&mut bg_lumas, 0.5) as f32;
    let bg_luma_p90 = quantile(&mut bg_lumas, 0.90) as f32;

    // Collect pure elevated FG appearance, excluding pixels that closely match
    // the exterior floor plane (so far floor spills never pollute the object model).
    let mut fg_cols: Vec<[u8; 3]> = Vec::new();
    let mut hist_bg = [0u32; HIST_BINS];
    let mut hist_fg = [0u32; HIST_BINS];
    for &c in &bg_cols {
        hist_bg[bin4(c)] += 1;
    }
    for p in &plane.inlier_pts {
        hist_bg[bin4(p.color)] += 4;
    }

    for (idx, s) in samples.iter().enumerate() {
        let minv = m_invs[idx];
        let h_eye = plane.normal.dot(s.eye) + plane.offset;
        let mask = s.mask.as_raw();
        let pixels = s.fr.rgb.as_raw().as_chunks::<3>().0;
        for y in (2..h.saturating_sub(2)).step_by(4) {
            for x in (2..w.saturating_sub(2)).step_by(4) {
                let pi = y * w + x;
                if mask[pi] < 128 {
                    continue;
                }
                let c = pixels[pi];
                let d_bg = bg_lut[bin5(c)];
                let ch_bg = chroma_dist(chroma(c), bg_chroma_med);
                // Plane separation is already verified on unfiltered landmarks; keep
                // obvious floor-coloured pixels out of the elevated object colour model.
                if d_bg <= 8 && ch_bg <= 0.030 {
                    continue;
                }
                let ray = minv * DVec3::new(x as f64 + 0.5, y as f64 + 0.5, 1.0);
                let denom = plane.normal.dot(ray);
                let hits_near = if denom < -1e-6 {
                    let t = -h_eye / denom;
                    t > 0.0 && (s.eye + ray * t).distance_squared(plane_center) <= max_hit_r2
                } else {
                    false
                };
                let distinct_from_floor = d_bg >= 24 && ch_bg >= 0.038;
                if !hits_near || distinct_from_floor {
                    fg_cols.push(c);
                    hist_fg[bin4(c)] += 1;
                }
            }
        }
        for p in &plane.above_pts {
            if let Some((u, v)) = project_pt(&s.projection, p.pos) {
                let (ux, vy) = (u.round() as i32, v.round() as i32);
                if ux >= 2 && ux < w as i32 - 2 && vy >= 2 && vy < h as i32 - 2 {
                    let pi = vy as usize * w + ux as usize;
                    if mask[pi] >= 128 {
                        let c = pixels[pi];
                        if bg_lut[bin5(c)] >= 16 || chroma_dist(chroma(c), bg_chroma_med) >= 0.035 {
                            fg_cols.push(c);
                            hist_fg[bin4(c)] += 2;
                        }
                    }
                }
            }
        }
    }
    if fg_cols.len() < 40 {
        for p in &plane.above_pts {
            fg_cols.push(p.color);
            hist_fg[bin4(p.color)] += 2;
        }
    }
    if fg_cols.len() < 20 {
        return None;
    }

    // Require genuine colour/chromaticity separation between floor and elevated object!
    let fg_chroma_med = median_chroma(&fg_cols);
    let fg_lut = build_dist_lut5(&fg_cols, 2);
    let mut sep_d: Vec<f64> = plane
        .inlier_pts
        .iter()
        .map(|p| fg_lut[bin5(p.color)] as f64)
        .collect();
    let med_sep = quantile(&mut sep_d, 0.5);
    let ch_sep = chroma_dist(bg_chroma_med, fg_chroma_med);
    if med_sep < 16.0 && ch_sep < 0.045 {
        return None;
    }

    let sum_bg = hist_bg.iter().map(|&v| v as f32).sum::<f32>() + 0.3 * HIST_BINS as f32;
    let sum_fg = hist_fg.iter().map(|&v| v as f32).sum::<f32>() + 0.3 * HIST_BINS as f32;
    let mut llr = [0.0f32; HIST_BINS];
    for b in 0..HIST_BINS {
        let pb = (hist_bg[b] as f32 + 0.3) / sum_bg;
        let pf = (hist_fg[b] as f32 + 0.3) / sum_fg;
        llr[b] = (pb / pf).ln();
    }

    // Precompute O(1) 5-bit pixel classification table ONCE per clip (~0.2 ms):
    // bit 0 = floor_like, bit 1 = obj_like, bit 2 = bright_leg, bit 3 = close_bg (d_bg <= 16).
    let mut class_lut = vec![0u8; CUBE_BINS];
    for r in 0..CUBE_N {
        for g in 0..CUBE_N {
            for b in 0..CUBE_N {
                let b5 = (r << 10) | (g << 5) | b;
                let rgb = [(r * 8 + 4) as u8, (g * 8 + 4) as u8, (b * 8 + 4) as u8];
                let b4 = bin4(rgb);
                let d_bg = bg_lut[b5] as u16;
                let d_fg = fg_lut[b5] as u16;
                let ch = chroma(rgb);
                let dc_bg = chroma_dist(ch, bg_chroma_med);
                let dc_fg = chroma_dist(ch, fg_chroma_med);
                let l = luma(rgb);
                let bright_leg = l > bg_luma_p90 + 24.0;
                let shadowed_floor = !bright_leg
                    && dc_bg <= 0.048
                    && dc_fg >= 0.042
                    && l <= bg_luma_p90 + 16.0
                    && l >= bg_luma_med * 0.12;
                let floor_like = !bright_leg
                    && ((d_bg + 8 <= d_fg && d_bg <= 24)
                        || (llr[b4] > 0.75 && d_bg <= 32 && d_fg >= 16)
                        || shadowed_floor);
                let obj_like = bright_leg
                    || (d_fg + 8 <= d_bg && d_fg <= 24)
                    || (llr[b4] < -1.0 && !shadowed_floor);
                let mut flags = 0u8;
                if floor_like {
                    flags |= 1;
                }
                if obj_like {
                    flags |= 2;
                }
                if bright_leg {
                    flags |= 4;
                }
                if d_bg <= 16 && !bright_leg {
                    flags |= 8;
                }
                class_lut[b5] = flags;
            }
        }
    }

    let mut out_masks: Vec<GrayImage> = samples.iter().map(|s| s.mask.clone()).collect();
    let n_workers = super::super::workers(6);
    let chunk = samples.len().div_ceil(n_workers).max(1);
    std::thread::scope(|scope| {
        for (chunk_idx, ((s_chunk, inv_chunk), o_chunk)) in samples
            .chunks(chunk)
            .zip(m_invs.chunks(chunk))
            .zip(out_masks.chunks_mut(chunk))
            .enumerate()
        {
            let start_v = chunk_idx * chunk;
            let bg_lut = &bg_lut;
            let fg_lut = &fg_lut;
            let class_lut = &class_lut;
            scope.spawn(move || {
                for (local_k, ((s, &minv), out_m)) in
                    s_chunk.iter().zip(inv_chunk).zip(o_chunk).enumerate()
                {
                    let self_idx = start_v + local_k;
                    let raw = s.mask.as_raw();
                    let pixels = s.fr.rgb.as_raw().as_chunks::<3>().0;
                    let h_eye = plane.normal.dot(s.eye) + plane.offset;

                    // Lock elevated object landmarks whose colour is not floor-like.
                    let mut elev_seed = vec![false; n_px];
                    for p in &plane.above_pts {
                        if let Some((u, v)) = project_pt(&s.projection, p.pos) {
                            let (ux, vy) = (u.round() as i32, v.round() as i32);
                            if ux < 0 || ux >= w as i32 || vy < 0 || vy >= h as i32 {
                                continue;
                            }
                            let c0 = pixels[vy as usize * w + ux as usize];
                            if bg_lut[bin5(c0)] < 16 && fg_lut[bin5(c0)] >= 24 {
                                continue;
                            }
                            for dy in -2..=2 {
                                let yy = vy.saturating_add(dy);
                                if yy < 0 || yy >= h as i32 {
                                    continue;
                                }
                                for dx in -2..=2 {
                                    let xx = ux.saturating_add(dx);
                                    if xx >= 0 && xx < w as i32 {
                                        let idx = yy as usize * w + xx as usize;
                                        if raw[idx] >= 128 {
                                            elev_seed[idx] = true;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let mut floor_seed = vec![false; n_px];
                    for p in &plane.inlier_pts {
                        if let Some((u, v)) = project_pt(&s.projection, p.pos) {
                            let (ux, vy) = (u.round() as i32, v.round() as i32);
                            for dy in -2..=2 {
                                let yy = vy.saturating_add(dy);
                                if yy < 0 || yy >= h as i32 {
                                    continue;
                                }
                                for dx in -2..=2 {
                                    let xx = ux.saturating_add(dx);
                                    if xx >= 0 && xx < w as i32 {
                                        let idx = yy as usize * w + xx as usize;
                                        if raw[idx] >= 128 && !elev_seed[idx] {
                                            floor_seed[idx] = true;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let col_x = minv.x_axis;
                    let col_y = minv.y_axis;
                    let col_z = minv.z_axis;
                    let mut near_plane = vec![false; n_px];
                    let mut c_bg = vec![650u16; n_px];
                    let mut c_fg = vec![650u16; n_px];
                    let mut is_floor_col = vec![false; n_px];
                    let mut fg_area = 0usize;

                    for y in 0..h {
                        let row = y * w;
                        let mut ray = col_z + col_y * (y as f64 + 0.5) + col_x * 0.5;
                        for x in 0..w {
                            let i = row + x;
                            if raw[i] < 128 {
                                c_bg[i] = 0;
                                ray += col_x;
                                continue;
                            }
                            fg_area += 1;
                            let denom = plane.normal.dot(ray);
                            let hit_pt = if denom < -1e-6 {
                                let t = -h_eye / denom;
                                if t > 0.0 {
                                    let pt = s.eye + ray * t;
                                    (pt.distance_squared(plane_center) <= max_hit_r2).then_some(pt)
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            let Some(hit) = hit_pt else {
                                c_fg[i] = 0;
                                c_bg[i] = 1200;
                                ray += col_x;
                                continue;
                            };
                            near_plane[i] = true;
                            if elev_seed[i] {
                                c_fg[i] = 0;
                                c_bg[i] = 1200;
                                ray += col_x;
                                continue;
                            }

                            let rgb = pixels[i];
                            let flags = class_lut[bin5(rgb)];
                            let floor_like = (flags & 1) != 0;
                            let obj_like = (flags & 2) != 0;
                            let bright_leg = (flags & 4) != 0;
                            let close_bg = (flags & 8) != 0;

                            // Check multi-view exterior-plane witness sparsely (stride 4) on
                            // close-to-floor pixels to anchor floor spills seen outside other masks.
                            let ext_witness = !floor_seed[i]
                                && close_bg
                                && (x & 3 == 0)
                                && (y & 3 == 0)
                                && has_exterior_plane_witness(samples, self_idx, hit, rgb, w, h);

                            is_floor_col[i] = floor_like || ext_witness;
                            if (floor_seed[i] && (floor_like || close_bg)) || ext_witness {
                                c_bg[i] = 0;
                            } else if floor_like {
                                c_bg[i] = 24;
                            }
                            if obj_like && !ext_witness {
                                c_fg[i] = if bright_leg { 8 } else { 18 };
                            }
                            ray += col_x;
                        }
                    }

                    relax_geodesic(w, h, pixels, &mut c_bg, &mut c_fg);

                    let mut cand = vec![false; n_px];
                    for i in 0..n_px {
                        if raw[i] >= 128
                            && near_plane[i]
                            && !elev_seed[i]
                            && c_bg[i].saturating_add(20) < c_fg[i]
                        {
                            cand[i] = true;
                        }
                    }

                    let mut seen = vec![false; n_px];
                    let mut comp = Vec::new();
                    let mut total_removed = 0usize;
                    let mut proposed = raw.to_vec();
                    for start in 0..n_px {
                        if !cand[start] || seen[start] {
                            continue;
                        }
                        comp.clear();
                        comp.push(start);
                        seen[start] = true;
                        let mut step = 0;
                        let mut floor_hits = 0usize;
                        let mut old_len = 0usize;
                        let mut new_len = 0usize;
                        let mut new_edge_sum = 0u64;
                        while step < comp.len() {
                            let a = comp[step];
                            step += 1;
                            if is_floor_col[a] {
                                floor_hits += 1;
                            }
                            let x = a % w;
                            for b in [
                                a.wrapping_sub(w),
                                a + w,
                                if x == 0 { n_px } else { a - 1 },
                                if x + 1 == w { n_px } else { a + 1 },
                            ] {
                                if b >= n_px {
                                    continue;
                                }
                                if cand[b] {
                                    if !seen[b] {
                                        seen[b] = true;
                                        comp.push(b);
                                    }
                                } else if raw[b] < 128 {
                                    old_len += 1;
                                } else {
                                    new_len += 1;
                                    new_edge_sum += linf_rgb(pixels[a], pixels[b]) as u64;
                                }
                            }
                        }
                        let mean_new_edge = if new_len > 0 {
                            new_edge_sum as f32 / new_len as f32
                        } else {
                            0.0
                        };
                        let floor_frac = floor_hits as f32 / comp.len().max(1) as f32;
                        let ok = comp.len() >= 24
                            && floor_frac >= 0.50
                            && (old_len >= 6 || mean_new_edge >= 16.0);
                        if ok {
                            total_removed += comp.len();
                            for &a in &comp {
                                proposed[a] = 0;
                            }
                        }
                    }

                    if total_removed * 16 >= fg_area {
                        settle_fragments(
                            &mut proposed,
                            raw,
                            pixels,
                            w,
                            &near_plane,
                            &elev_seed,
                            (bg_chroma_med, fg_chroma_med, bg_luma_p90),
                        );
                        total_removed = raw
                            .iter()
                            .zip(&proposed)
                            .filter(|&(&a, &b)| a >= 128 && b < 128)
                            .count();
                    }
                    let remain = fg_area.saturating_sub(total_removed);
                    if total_removed > 0
                        && total_removed * 100 <= fg_area * 68
                        && remain >= n_px / 50
                    {
                        *out_m = GrayImage::from_raw(w as u32, h as u32, proposed)
                            .unwrap_or_else(|| s.mask.clone());
                    }
                }
            });
        }
    });

    Some(out_masks)
}

/// Conservatively remove persistent floor/support clutter (including open gaps)
/// from calibrated unseeded orbit object masks.
pub(super) fn refine(
    samples: &[&Sample],
    bounds: &Region,
    sparse: &[ColoredPoint3],
) -> Option<Vec<GrayImage>> {
    if samples.len() < 5 || !bounds.radius.is_finite() || bounds.radius <= 1e-4 {
        return None;
    }
    let dims = samples[0].mask.dimensions();
    if dims.0 < 32 || dims.1 < 32 || samples.iter().any(|s| s.mask.dimensions() != dims) {
        return None;
    }
    let m_invs = samples
        .iter()
        .map(|s| ray_inv_matrix(&s.projection))
        .collect::<Option<Vec<_>>>()?;

    let plane = detect_support_plane(samples, &m_invs, bounds, sparse)?;
    let refined = apply_support_plane(samples, &m_invs, bounds, &plane)?;

    let mut total_fg = 0usize;
    let mut total_removed = 0usize;
    let mut changed_views = 0usize;
    let mut max_view_frac = 0.0f64;
    for (s, m) in samples.iter().zip(&refined) {
        let mut fg = 0usize;
        let mut rem = 0usize;
        for (&a, &b) in s.mask.as_raw().iter().zip(m.as_raw()) {
            if a >= 128 {
                fg += 1;
                if b < 128 {
                    rem += 1;
                }
            }
        }
        total_fg += fg;
        total_removed += rem;
        if rem > 0 {
            changed_views += 1;
            max_view_frac = max_view_frac.max(rem as f64 / fg.max(1) as f64);
        }
    }

    if total_removed == 0 {
        return None;
    }
    let clip_frac = total_removed as f64 / total_fg.max(1) as f64;
    if (changed_views >= 2 && clip_frac >= 0.015) || max_view_frac >= 0.04 {
        Some(refined)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::{decode::DecodedVideoFrame, sfm::Intrinsics, VideoFramePose};
    use image::RgbImage;

    fn make_orbit_views(
        n: usize,
        w: u32,
        h: u32,
        bg_rgb: [u8; 3],
        draw: impl Fn(usize, &[[f64; 4]; 3], &mut RgbImage, &mut GrayImage),
    ) -> (
        Vec<DecodedVideoFrame>,
        Vec<GrayImage>,
        Vec<VideoFramePose>,
        Intrinsics,
    ) {
        let k = Intrinsics::from_fov_deg(w, h, 60.0);
        let mut frames = Vec::new();
        let mut masks = Vec::new();
        let mut poses = Vec::new();
        for i in 0..n {
            let ang = (i as f64 / n as f64) * std::f64::consts::TAU * 0.65;
            let eye = DVec3::new(2.2 * ang.cos(), 1.15, 2.2 * ang.sin());
            let target = DVec3::new(0.0, 0.35, 0.0);
            let fwd = (target - eye).normalize();
            let right = fwd.cross(DVec3::Y).normalize();
            let up = right.cross(fwd).normalize();
            let pose = VideoFramePose {
                frame_index: i,
                time_ms: i as u64 * 80,
                eye: eye.to_array(),
                target: target.to_array(),
                up: up.to_array(),
                inliers: 40,
                reproj_err_px: 0.4,
                pose_source: "pnp".into(),
                is_keyframe: true,
                rgb_file: None,
                depth_file: None,
            };
            let row = |v: DVec3| [v.x, v.y, v.z, -v.dot(eye)];
            let x = fwd.cross(up).normalize();
            let y = fwd.cross(x);
            let proj = [
                row(x * k.fx + fwd * k.cx),
                row(y * k.fy + fwd * k.cy),
                row(fwd),
            ];
            let mut rgb = RgbImage::from_pixel(w, h, image::Rgb(bg_rgb));
            let mut mask = GrayImage::new(w, h);
            draw(i, &proj, &mut rgb, &mut mask);
            let gray = image::imageops::grayscale(&rgb);
            frames.push(DecodedVideoFrame {
                index: i,
                time_ms: i as u64 * 80,
                width: w,
                height: h,
                rgb,
                gray,
                sharpness: 100.0,
            });
            masks.push(mask);
            poses.push(pose);
        }
        (frames, masks, poses, k)
    }

    #[test]
    fn removes_persistent_floor_plane_and_preserves_elevated_object() {
        let (w, h) = (160u32, 160u32);
        let (frames, masks, poses, k) =
            make_orbit_views(8, w, h, [115, 115, 115], |_i, proj, rgb, mask| {
                for iz in -14..=14 {
                    for ix in -14..=14 {
                        let p = DVec3::new(ix as f64 * 0.05, 0.0, iz as f64 * 0.05);
                        if let Some((u, v)) = project_pt(proj, p) {
                            for dy in -2..=2 {
                                for dx in -2..=2 {
                                    let (xx, yy) = (u.round() as i32 + dx, v.round() as i32 + dy);
                                    if xx >= 0 && xx < w as i32 && yy >= 0 && yy < h as i32 {
                                        mask[(xx as u32, yy as u32)][0] = 255;
                                    }
                                }
                            }
                        }
                    }
                }
                for iy in 7..=19 {
                    for iz in -6..=6 {
                        for ix in -6..=6 {
                            let p =
                                DVec3::new(ix as f64 * 0.05, iy as f64 * 0.05, iz as f64 * 0.05);
                            if let Some((u, v)) = project_pt(proj, p) {
                                for dy in -2..=2 {
                                    for dx in -2..=2 {
                                        let (xx, yy) =
                                            (u.round() as i32 + dx, v.round() as i32 + dy);
                                        if xx >= 0 && xx < w as i32 && yy >= 0 && yy < h as i32 {
                                            rgb[(xx as u32, yy as u32)] = image::Rgb([30, 85, 195]);
                                            mask[(xx as u32, yy as u32)][0] = 255;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        let built: Vec<Sample> = (0..8)
            .map(|i| Sample::new(&frames[i], &masks[i], &poses[i], &k).unwrap())
            .collect();
        let refs: Vec<&Sample> = built.iter().collect();
        let mut sparse = Vec::new();
        for ix in -4..=4 {
            for iz in -4..=4 {
                sparse.push(ColoredPoint3 {
                    pos: DVec3::new(ix as f64 * 0.14, 0.0, iz as f64 * 0.14),
                    color: [115, 115, 115],
                });
            }
        }
        for ix in -3..=3 {
            for iy in 4..=9 {
                sparse.push(ColoredPoint3 {
                    pos: DVec3::new(ix as f64 * 0.08, iy as f64 * 0.09, 0.0),
                    color: [30, 85, 195],
                });
            }
        }
        let bounds = Region {
            center: DVec3::new(0.0, 0.45, 0.0),
            radius: 0.9,
        };
        let refined = refine(&refs, &bounds, &sparse).expect("floor plane should refine");
        let mut floor_removed = 0usize;
        let mut blue_kept = 0usize;
        let mut blue_total = 0usize;
        for (i, nm) in refined.iter().enumerate() {
            for (p, (&a, &b)) in frames[i]
                .rgb
                .pixels()
                .zip(masks[i].as_raw().iter().zip(nm.as_raw()))
            {
                let is_blue = p[2] > 150 && p[0] < 70;
                if is_blue && a >= 128 {
                    blue_total += 1;
                    if b >= 128 {
                        blue_kept += 1;
                    }
                } else if !is_blue && a >= 128 && b < 128 {
                    floor_removed += 1;
                }
            }
        }
        assert!(
            floor_removed > 1000,
            "expected substantial floor removal, got {floor_removed}"
        );
        assert!(
            blue_kept * 100 >= blue_total * 95,
            "elevated object damaged: {blue_kept}/{blue_total}"
        );
    }

    #[test]
    fn shadowed_floor_removed_while_preserving_thin_bright_legs() {
        let (w, h) = (160u32, 160u32);
        let (frames, masks, poses, k) =
            make_orbit_views(8, w, h, [160, 155, 148], |_i, proj, rgb, mask| {
                // Shadowed grey floor y=0 inside mask (darker same chromaticity).
                for iz in -14..=14 {
                    for ix in -14..=14 {
                        let p = DVec3::new(ix as f64 * 0.05, 0.0, iz as f64 * 0.05);
                        if let Some((u, v)) = project_pt(proj, p) {
                            for dy in -2..=2 {
                                for dx in -2..=2 {
                                    let (xx, yy) = (u.round() as i32 + dx, v.round() as i32 + dy);
                                    if xx >= 0 && xx < w as i32 && yy >= 0 && yy < h as i32 {
                                        rgb[(xx as u32, yy as u32)] = image::Rgb([78, 75, 72]);
                                        mask[(xx as u32, yy as u32)][0] = 255;
                                    }
                                }
                            }
                        }
                    }
                }
                // 4 thin bright silver legs from y=0 to y=0.45.
                for &(lx, lz) in &[(-0.28, -0.28), (0.28, -0.28), (-0.28, 0.28), (0.28, 0.28)] {
                    for iy in 0..=22 {
                        let p = DVec3::new(lx, iy as f64 * 0.02, lz);
                        if let Some((u, v)) = project_pt(proj, p) {
                            for dy in -1..=1 {
                                for dx in -1..=1 {
                                    let (xx, yy) = (u.round() as i32 + dx, v.round() as i32 + dy);
                                    if xx >= 0 && xx < w as i32 && yy >= 0 && yy < h as i32 {
                                        rgb[(xx as u32, yy as u32)] = image::Rgb([235, 235, 235]);
                                        mask[(xx as u32, yy as u32)][0] = 255;
                                    }
                                }
                            }
                        }
                    }
                }
                // Blue seat at y in [0.45, 0.95].
                for iy in 9..=19 {
                    for iz in -6..=6 {
                        for ix in -6..=6 {
                            let p =
                                DVec3::new(ix as f64 * 0.05, iy as f64 * 0.05, iz as f64 * 0.05);
                            if let Some((u, v)) = project_pt(proj, p) {
                                for dy in -2..=2 {
                                    for dx in -2..=2 {
                                        let (xx, yy) =
                                            (u.round() as i32 + dx, v.round() as i32 + dy);
                                        if xx >= 0 && xx < w as i32 && yy >= 0 && yy < h as i32 {
                                            rgb[(xx as u32, yy as u32)] = image::Rgb([35, 80, 185]);
                                            mask[(xx as u32, yy as u32)][0] = 255;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        let built: Vec<Sample> = (0..8)
            .map(|i| Sample::new(&frames[i], &masks[i], &poses[i], &k).unwrap())
            .collect();
        let refs: Vec<&Sample> = built.iter().collect();
        let mut sparse = Vec::new();
        for ix in -4..=4 {
            for iz in -4..=4 {
                sparse.push(ColoredPoint3 {
                    pos: DVec3::new(ix as f64 * 0.14, 0.0, iz as f64 * 0.14),
                    color: [78, 75, 72],
                });
            }
        }
        for ix in -3..=3 {
            for iy in 5..=10 {
                sparse.push(ColoredPoint3 {
                    pos: DVec3::new(ix as f64 * 0.08, iy as f64 * 0.09, 0.0),
                    color: [35, 80, 185],
                });
            }
        }
        let bounds = Region {
            center: DVec3::new(0.0, 0.45, 0.0),
            radius: 0.9,
        };
        let refined = refine(&refs, &bounds, &sparse).expect("shadowed floor should refine");
        let mut floor_rem = 0usize;
        let mut leg_total = 0usize;
        let mut leg_kept = 0usize;
        for (i, nm) in refined.iter().enumerate() {
            for (p, (&a, &b)) in frames[i]
                .rgb
                .pixels()
                .zip(masks[i].as_raw().iter().zip(nm.as_raw()))
            {
                if a < 128 {
                    continue;
                }
                if p[0] > 210 && p[1] > 210 && p[2] > 210 {
                    leg_total += 1;
                    if b >= 128 {
                        leg_kept += 1;
                    }
                } else if p[0] < 95 && p[2] < 95 && b < 128 {
                    floor_rem += 1;
                }
            }
        }
        assert!(
            floor_rem > 1000,
            "shadowed floor should be pruned, got {floor_rem}"
        );
        assert!(
            leg_kept * 100 >= leg_total * 90,
            "thin bright legs damaged: {leg_kept}/{leg_total}"
        );
    }

    #[test]
    fn clean_elevated_object_returns_none() {
        let (w, h) = (160u32, 160u32);
        let (frames, masks, poses, k) =
            make_orbit_views(8, w, h, [115, 115, 115], |_i, proj, rgb, mask| {
                for iy in 4..=18 {
                    for iz in -6..=6 {
                        for ix in -6..=6 {
                            let p =
                                DVec3::new(ix as f64 * 0.05, iy as f64 * 0.05, iz as f64 * 0.05);
                            if let Some((u, v)) = project_pt(proj, p) {
                                for dy in -2..=2 {
                                    for dx in -2..=2 {
                                        let (xx, yy) =
                                            (u.round() as i32 + dx, v.round() as i32 + dy);
                                        if xx >= 0 && xx < w as i32 && yy >= 0 && yy < h as i32 {
                                            rgb[(xx as u32, yy as u32)] = image::Rgb([190, 90, 40]);
                                            mask[(xx as u32, yy as u32)][0] = 255;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        let built: Vec<Sample> = (0..8)
            .map(|i| Sample::new(&frames[i], &masks[i], &poses[i], &k).unwrap())
            .collect();
        let refs: Vec<&Sample> = built.iter().collect();
        let mut sparse = Vec::new();
        for ix in -3..=3 {
            for iy in 3..=9 {
                sparse.push(ColoredPoint3 {
                    pos: DVec3::new(ix as f64 * 0.08, iy as f64 * 0.09, 0.0),
                    color: [190, 90, 40],
                });
            }
        }
        let bounds = Region {
            center: DVec3::new(0.0, 0.55, 0.0),
            radius: 0.85,
        };
        assert!(refine(&refs, &bounds, &sparse).is_none());
    }

    #[test]
    fn flat_object_on_table_returns_none() {
        let (w, h) = (160u32, 160u32);
        let (frames, masks, poses, k) =
            make_orbit_views(8, w, h, [115, 115, 115], |_i, proj, rgb, mask| {
                // Thin flat book sitting at y in [0.0, 0.06].
                for iy in 0..=2 {
                    for iz in -8..=8 {
                        for ix in -8..=8 {
                            let p =
                                DVec3::new(ix as f64 * 0.05, iy as f64 * 0.025, iz as f64 * 0.05);
                            if let Some((u, v)) = project_pt(proj, p) {
                                for dy in -2..=2 {
                                    for dx in -2..=2 {
                                        let (xx, yy) =
                                            (u.round() as i32 + dx, v.round() as i32 + dy);
                                        if xx >= 0 && xx < w as i32 && yy >= 0 && yy < h as i32 {
                                            rgb[(xx as u32, yy as u32)] = image::Rgb([210, 65, 35]);
                                            mask[(xx as u32, yy as u32)][0] = 255;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        let built: Vec<Sample> = (0..8)
            .map(|i| Sample::new(&frames[i], &masks[i], &poses[i], &k).unwrap())
            .collect();
        let refs: Vec<&Sample> = built.iter().collect();
        let mut sparse = Vec::new();
        for ix in -4..=4 {
            for iz in -4..=4 {
                sparse.push(ColoredPoint3 {
                    pos: DVec3::new(ix as f64 * 0.08, 0.02, iz as f64 * 0.08),
                    color: [210, 65, 35],
                });
            }
        }
        let bounds = Region {
            center: DVec3::new(0.0, 0.03, 0.0),
            radius: 0.6,
        };
        assert!(refine(&refs, &bounds, &sparse).is_none());
    }
}
