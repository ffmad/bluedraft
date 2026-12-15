//! Per-view 2D mask signed distance fields, depth-edge guards, coarse-to-fine
//! multi-view SDF fusion (visual hull + unexplained-silhouette thin-structure recovery
//! + zero-dead-zone local depth cavity carving).

use super::{PreparedCamera, View};
use anyhow::{ensure, Result};

/// Only tracked cameras with recurring evidence of artificial cuts can
/// override one silhouette. Known calibrated depth keeps the original rules.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Fusion {
    Calibrated,
    Tracked,
    TrackedWithCuts,
}

/// Padded contiguous scalar volume (`> 0` inside solid, `< 0` free space).
///
/// Compact contiguous layout with 2-level `4×4×4` brick skipping keeps L1-cache-linear
/// Surface Nets stencils while skipping ~80% of empty outer voxels. At `resolution <= 160`
/// this uses <= 16 MB RAM and avoids hash-table probe overhead on every neighbor lookup.
pub(crate) struct Volume {
    pub dims: [usize; 3],
    pub origin: [f64; 3],
    pub voxel_size: f32,
    pub values: Vec<f32>,
}

/// Precomputed per-view 2D SDF, border-crop flags, and optional depth-edge guard buffers.
pub(crate) struct PreparedView<'a> {
    pub cam: PreparedCamera,
    pub mask: &'a [u8],
    pub depth: Option<&'a [f32]>,
    /// Signed Euclidean distance in pixels (`> 0` inside mask, `< 0` outside), sub-pixel at alpha edges.
    pub mask_sdf_px: Vec<f32>,
    /// True if foreground mask touches `[left, right, top, bottom]` image border (partial-crop safety).
    pub border_touches: [bool; 4],
    /// Local `(2r+1)×(2r+1)` minimum valid axial depth (guards thin walls/rims from pose-jitter carving).
    pub depth_min_r: Vec<f32>,
    /// Local 3×3 max axial depth jump (`f32::INFINITY` near discontinuities/missing neighbors).
    pub depth_jump3: Vec<f32>,
    /// True if this view provides at least some finite positive depth samples inside its mask.
    pub has_valid_depth: bool,
    /// Scale-invariant thinness reference in pixels (`~2%` of min image dimension, clamped `[4, 12]`).
    pub thin_ref_px: f32,
}

impl<'a> PreparedView<'a> {
    pub fn build(view: &View<'a>, cam: &PreparedCamera) -> Self {
        let w = view.width;
        let h = view.height;
        let n = w * h;

        let mut fg = vec![false; n];
        let mut border_touches = [false; 4]; // L, R, T, B
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let inside = view.mask[row + x] >= 128;
                fg[row + x] = inside;
                if inside {
                    if x == 0 {
                        border_touches[0] = true;
                    }
                    if x + 1 == w {
                        border_touches[1] = true;
                    }
                    if y == 0 {
                        border_touches[2] = true;
                    }
                    if y + 1 == h {
                        border_touches[3] = true;
                    }
                }
            }
        }

        // Exact O(W*H) Euclidean signed distance field of foreground mask in pixels.
        let d_to_out = edt_2d(&fg, w, h, false);
        let d_to_in = edt_2d(&fg, w, h, true);
        let mut mask_sdf_px = vec![0.0f32; n];
        for i in 0..n {
            let m = view.mask[i];
            let base = if fg[i] {
                (d_to_out[i] - 0.5).max(0.05)
            } else {
                -((d_to_in[i] - 0.5).max(0.05))
            };
            // Preserve sub-pixel precision for continuous-alpha masks along the contour.
            mask_sdf_px[i] = if m > 0 && m < 255 && base.abs() <= 1.25 {
                (m as f32 / 255.0) - 0.5
            } else {
                base
            };
        }

        let mut depth_min_r = Vec::new();
        let mut depth_jump3 = Vec::new();
        let mut has_valid_depth = false;
        if let Some(d_arr) = view.depth {
            depth_min_r = vec![0.0f32; n];
            depth_jump3 = vec![f32::INFINITY; n];
            let valid = |v: f32| v.is_finite() && v > 1e-6;
            // Scale min-depth guard window with image resolution: 3x3 at <=256px, 5x5 at >=320px.
            let r_min = ((w.max(h) as f32 / 200.0).round() as usize).clamp(1, 2);

            // Fast separable horizontal + vertical sliding min for depth_min_r.
            let mut hmin = vec![f32::INFINITY; n];
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    let x0 = x.saturating_sub(r_min);
                    let x1 = (x + r_min).min(w - 1);
                    let mut m = f32::INFINITY;
                    for nx in x0..=x1 {
                        let dv = d_arr[row + nx];
                        if valid(dv) && dv < m {
                            m = dv;
                        }
                    }
                    hmin[row + x] = m;
                }
            }

            for y in 0..h {
                let y0_r = y.saturating_sub(r_min);
                let y1_r = (y + r_min).min(h - 1);
                let y0_1 = y.saturating_sub(1);
                let y1_1 = (y + 1).min(h - 1);
                for x in 0..w {
                    let i = y * w + x;
                    let dc = d_arr[i];
                    if !valid(dc) {
                        continue;
                    }
                    if fg[i] {
                        has_valid_depth = true;
                    }
                    let mut vmin = dc;
                    for ny in y0_r..=y1_r {
                        let v = hmin[ny * w + x];
                        if v < vmin {
                            vmin = v;
                        }
                    }
                    depth_min_r[i] = vmin;

                    let x0_1 = x.saturating_sub(1);
                    let x1_1 = (x + 1).min(w - 1);
                    let mut dmin3 = dc;
                    let mut dmax3 = dc;
                    let mut all_valid = true;
                    for ny in y0_1..=y1_1 {
                        let nrow = ny * w;
                        for nx in x0_1..=x1_1 {
                            let dv = d_arr[nrow + nx];
                            if valid(dv) {
                                dmin3 = dmin3.min(dv);
                                dmax3 = dmax3.max(dv);
                            } else {
                                all_valid = false;
                            }
                        }
                    }
                    depth_jump3[i] = if all_valid {
                        dmax3 - dmin3
                    } else {
                        f32::INFINITY
                    };
                }
            }
        }

        let thin_ref_px = (0.020 * w.min(h) as f32).clamp(4.0, 12.0);

        Self {
            cam: PreparedCamera {
                p: cam.p,
                center: cam.center,
                r2_norm: cam.r2_norm,
                f_px_scaled: cam.f_px_scaled,
                width: cam.width,
                height: cam.height,
                weight: cam.weight,
            },
            mask: view.mask,
            depth: view.depth,
            mask_sdf_px,
            border_touches,
            depth_min_r,
            depth_jump3,
            has_valid_depth,
            thin_ref_px,
        }
    }

    /// Sample continuous mask alpha in `[0, 1]` using pixel-center coordinates `(i + 0.5, j + 0.5)`.
    #[inline]
    pub fn sample_mask_alpha(&self, u: f64, v: f64) -> f32 {
        let w = self.cam.width;
        let h = self.cam.height;
        let fx = (u - 0.5).clamp(0.0, (w - 1) as f64);
        let fy = (v - 0.5).clamp(0.0, (h - 1) as f64);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = (fx - x0 as f64) as f32;
        let ty = (fy - y0 as f64) as f32;
        let m00 = self.mask[y0 * w + x0] as f32;
        let m10 = self.mask[y0 * w + x1] as f32;
        let m01 = self.mask[y1 * w + x0] as f32;
        let m11 = self.mask[y1 * w + x1] as f32;
        let top = m00 + (m10 - m00) * tx;
        let bot = m01 + (m11 - m01) * tx;
        (top + (bot - top) * ty) / 255.0
    }

    /// Sample signed mask distance in pixels at `(u, v)`.
    /// Returns `None` if `(u, v)` leaves the frame across a cropped border where the mask touches the edge.
    #[inline]
    pub fn sample_sdf_px(&self, u: f64, v: f64) -> Option<f32> {
        let w = self.cam.width as f64;
        let h = self.cam.height as f64;
        let out_l = u < 0.0;
        let out_r = u >= w;
        let out_t = v < 0.0;
        let out_b = v >= h;
        if out_l || out_r || out_t || out_b {
            if (out_l && self.border_touches[0])
                || (out_r && self.border_touches[1])
                || (out_t && self.border_touches[2])
                || (out_b && self.border_touches[3])
            {
                return None;
            }
            let cx = u.clamp(0.5, w - 0.5);
            let cy = v.clamp(0.5, h - 0.5);
            let extra = ((u - cx).hypot(v - cy)) as f32;
            let border_sdf = self.bilinear_sdf(cx, cy).min(0.0);
            return Some(border_sdf - extra);
        }
        Some(self.bilinear_sdf(u, v))
    }

    #[inline]
    fn bilinear_sdf(&self, u: f64, v: f64) -> f32 {
        let w = self.cam.width;
        let h = self.cam.height;
        let fx = (u - 0.5).clamp(0.0, (w - 1) as f64);
        let fy = (v - 0.5).clamp(0.0, (h - 1) as f64);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = (fx - x0 as f64) as f32;
        let ty = (fy - y0 as f64) as f32;
        let s00 = self.mask_sdf_px[y0 * w + x0];
        let s10 = self.mask_sdf_px[y0 * w + x1];
        let s01 = self.mask_sdf_px[y1 * w + x0];
        let s11 = self.mask_sdf_px[y1 * w + x1];
        let top = s00 + (s10 - s00) * tx;
        let bot = s01 + (s11 - s01) * tx;
        top + (bot - top) * ty
    }

    /// Fast `f32` bilinear mask SDF sample for hot voxel rows.
    #[inline(always)]
    fn sample_sdf_px_f32(&self, u: f32, v: f32) -> Option<f32> {
        let w = self.cam.width as f32;
        let h = self.cam.height as f32;
        let out_l = u < 0.0;
        let out_r = u >= w;
        let out_t = v < 0.0;
        let out_b = v >= h;
        if out_l || out_r || out_t || out_b {
            if (out_l && self.border_touches[0])
                || (out_r && self.border_touches[1])
                || (out_t && self.border_touches[2])
                || (out_b && self.border_touches[3])
            {
                return None;
            }
            let cx = u.clamp(0.5, w - 0.5);
            let cy = v.clamp(0.5, h - 0.5);
            let extra = (u - cx).hypot(v - cy);
            let border_sdf = self.bilinear_sdf_f32(cx, cy).min(0.0);
            return Some(border_sdf - extra);
        }
        Some(self.bilinear_sdf_f32(u, v))
    }

    #[inline(always)]
    fn bilinear_sdf_f32(&self, u: f32, v: f32) -> f32 {
        let w = self.cam.width;
        let h = self.cam.height;
        let fx = (u - 0.5).clamp(0.0, (w - 1) as f32);
        let fy = (v - 0.5).clamp(0.0, (h - 1) as f32);
        let x0 = fx as usize;
        let y0 = fy as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let r0 = y0 * w;
        let r1 = y1 * w;
        let s00 = self.mask_sdf_px[r0 + x0];
        let s10 = self.mask_sdf_px[r0 + x1];
        let s01 = self.mask_sdf_px[r1 + x0];
        let s11 = self.mask_sdf_px[r1 + x1];
        let top = s00 + (s10 - s00) * tx;
        let bot = s01 + (s11 - s01) * tx;
        top + (bot - top) * ty
    }

    /// Sample raw nearest-pixel depth, local neighborhood min depth, and 3×3 jump (no cross-edge blur).
    #[inline]
    pub fn sample_depth_guarded(&self, u: f64, v: f64) -> Option<(f32, f32, f32)> {
        self.sample_depth_guarded_f32(u as f32, v as f32)
    }

    #[inline(always)]
    fn sample_depth_guarded_f32(&self, u: f32, v: f32) -> Option<(f32, f32, f32)> {
        let d_arr = self.depth?;
        if u < 0.0 || v < 0.0 || u >= self.cam.width as f32 || v >= self.cam.height as f32 {
            return None;
        }
        let ix = (u as usize).min(self.cam.width - 1);
        let iy = (v as usize).min(self.cam.height - 1);
        let idx = iy * self.cam.width + ix;
        let d0 = d_arr[idx];
        if !d0.is_finite() || d0 <= 1e-6 {
            return None;
        }
        Some((d0, self.depth_min_r[idx], self.depth_jump3[idx]))
    }
}

/// Bilinearly sample an unexplained-foreground buffer (`0.0..=1.0`) at `(u, v)`.
#[inline(always)]
fn sample_unexp_f32(buf: &[f32], w: usize, h: usize, u: f32, v: f32) -> f32 {
    if u < 0.0 || v < 0.0 || u >= w as f32 || v >= h as f32 {
        return 0.0;
    }
    let fx = (u - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let r0 = y0 * w;
    let r1 = y1 * w;
    let a00 = buf[r0 + x0];
    let a10 = buf[r0 + x1];
    let a01 = buf[r1 + x0];
    let a11 = buf[r1 + x1];
    let top = a00 + (a10 - a00) * tx;
    let bot = a01 + (a11 - a01) * tx;
    top + (bot - top) * ty
}

/// Hot SoA projection data separated from cold `PreparedView` buffers for cache-linear voxel loops.
struct HotCams {
    n: usize,
    /// Full `f64` 3×4 projection matrices for exact row-start evaluation.
    p: Vec<[[f64; 4]; 3]>,
    /// Linear X-step deltas (`P[*][0] * vs`) in `f32` for 4-wide SIMD stepping across brick rows.
    dx0: Vec<f32>,
    dx1: Vec<f32>,
    dx2: Vec<f32>,
    inv_f_px: Vec<f32>,
    inv_r2: Vec<f32>,
    weight: Vec<f32>,
    thin_ref_px: Vec<f32>,
    width: Vec<usize>,
    height: Vec<usize>,
    has_valid_depth: Vec<bool>,
}

impl HotCams {
    fn from_views(views: &[PreparedView<'_>], vs: f64) -> Self {
        let n = views.len();
        let mut p = Vec::with_capacity(n);
        let mut dx0 = Vec::with_capacity(n);
        let mut dx1 = Vec::with_capacity(n);
        let mut dx2 = Vec::with_capacity(n);
        let mut inv_f_px = Vec::with_capacity(n);
        let mut inv_r2 = Vec::with_capacity(n);
        let mut weight = Vec::with_capacity(n);
        let mut thin_ref_px = Vec::with_capacity(n);
        let mut width = Vec::with_capacity(n);
        let mut height = Vec::with_capacity(n);
        let mut has_valid_depth = Vec::with_capacity(n);
        for pv in views {
            p.push(pv.cam.p);
            dx0.push((pv.cam.p[0][0] * vs) as f32);
            dx1.push((pv.cam.p[1][0] * vs) as f32);
            dx2.push((pv.cam.p[2][0] * vs) as f32);
            inv_f_px.push((1.0 / pv.cam.f_px_scaled) as f32);
            inv_r2.push((1.0 / pv.cam.r2_norm) as f32);
            weight.push(pv.cam.weight);
            thin_ref_px.push(pv.thin_ref_px);
            width.push(pv.cam.width);
            height.push(pv.cam.height);
            has_valid_depth.push(pv.has_valid_depth);
        }
        Self {
            n,
            p,
            dx0,
            dx1,
            dx2,
            inv_f_px,
            inv_r2,
            weight,
            thin_ref_px,
            width,
            height,
            has_valid_depth,
        }
    }
}

/// Project 4 contiguous voxels along X (`k = 0..4`) for one view using linear stepping.
/// Returns `(u[4], v[4], p2[4], px_to_world[4])`.
#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline(always)]
fn project_row4_scalar(
    b0: f32,
    b1: f32,
    b2: f32,
    dx0: f32,
    dx1: f32,
    dx2: f32,
    inv_f_px: f32,
) -> ([f32; 4], [f32; 4], [f32; 4], [f32; 4]) {
    let mut u = [0.0f32; 4];
    let mut v = [0.0f32; 4];
    let mut p2 = [0.0f32; 4];
    let mut sc = [0.0f32; 4];
    let (mut c0, mut c1, mut c2) = (b0, b1, b2);
    for k in 0..4 {
        p2[k] = c2;
        if c2 > 1e-6 {
            let inv = 1.0 / c2;
            u[k] = c0 * inv;
            v[k] = c1 * inv;
            sc[k] = c2 * inv_f_px;
        }
        c0 += dx0;
        c1 += dx1;
        c2 += dx2;
    }
    (u, v, p2, sc)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn project_row4(
    b0: f32,
    b1: f32,
    b2: f32,
    dx0: f32,
    dx1: f32,
    dx2: f32,
    inv_f_px: f32,
) -> ([f32; 4], [f32; 4], [f32; 4], [f32; 4]) {
    use std::arch::aarch64::*;
    unsafe {
        let step_arr: [f32; 4] = [0.0, 1.0, 2.0, 3.0];
        let k = vld1q_f32(step_arr.as_ptr());
        let p0 = vfmaq_f32(vdupq_n_f32(b0), vdupq_n_f32(dx0), k);
        let p1 = vfmaq_f32(vdupq_n_f32(b1), vdupq_n_f32(dx1), k);
        let p2v = vfmaq_f32(vdupq_n_f32(b2), vdupq_n_f32(dx2), k);
        let inv_p2 = vdivq_f32(vdupq_n_f32(1.0), p2v);
        let uv_u = vmulq_f32(p0, inv_p2);
        let uv_v = vmulq_f32(p1, inv_p2);
        let scv = vmulq_f32(p2v, vdupq_n_f32(inv_f_px));
        let mut u = [0.0f32; 4];
        let mut v = [0.0f32; 4];
        let mut p2 = [0.0f32; 4];
        let mut sc = [0.0f32; 4];
        vst1q_f32(u.as_mut_ptr(), uv_u);
        vst1q_f32(v.as_mut_ptr(), uv_v);
        vst1q_f32(p2.as_mut_ptr(), p2v);
        vst1q_f32(sc.as_mut_ptr(), scv);
        (u, v, p2, sc)
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn project_row4(
    b0: f32,
    b1: f32,
    b2: f32,
    dx0: f32,
    dx1: f32,
    dx2: f32,
    inv_f_px: f32,
) -> ([f32; 4], [f32; 4], [f32; 4], [f32; 4]) {
    project_row4_scalar(b0, b1, b2, dx0, dx1, dx2, inv_f_px)
}

/// Exact Felzenszwalb-Huttenlocher O(W*H) 2D Euclidean distance transform to pixels matching `target`.
fn edt_2d(fg: &[bool], w: usize, h: usize, target: bool) -> Vec<f32> {
    const INF: f32 = 1e15;
    let mut tmp = vec![INF; w * h];
    let max_dim = w.max(h);
    let mut f = vec![0.0f32; max_dim];
    let mut v = vec![0usize; max_dim];
    let mut z = vec![0.0f32; max_dim + 1];

    // Pass 1: along X rows.
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            f[x] = if fg[row + x] == target { 0.0 } else { INF };
        }
        edt_1d(&f[..w], &mut tmp[row..row + w], &mut v, &mut z);
    }

    // Pass 2: along Y columns.
    let mut col_out = vec![0.0f32; h];
    let mut out = vec![0.0f32; w * h];
    for x in 0..w {
        for y in 0..h {
            f[y] = tmp[y * w + x];
        }
        edt_1d(&f[..h], &mut col_out, &mut v, &mut z);
        for y in 0..h {
            out[y * w + x] = col_out[y].sqrt();
        }
    }
    out
}

#[inline]
fn edt_1d(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    let Some(first) = f[..n].iter().position(|&val| val < 1e14) else {
        d[..n].fill(1e15);
        return;
    };
    let mut k = 0usize;
    v[0] = first;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in (first + 1)..n {
        let fq = f[q];
        if fq >= 1e14 {
            continue;
        }
        loop {
            let vk = v[k];
            let s = ((fq + (q * q) as f32) - (f[vk] + (vk * vk) as f32))
                / (2.0 * (q as f32 - vk as f32));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    let mut idx = 0usize;
    for (q, dst) in d.iter_mut().enumerate().take(n) {
        let qf = q as f32;
        while z[idx + 1] < qf {
            idx += 1;
        }
        let dq = qf - v[idx] as f32;
        *dst = dq * dq + f[v[idx]];
    }
}

/// Fast unclamped coarse silhouette lower bound for `4×4×4` brick pruning.
/// Returns the conservative bound matching `eval_point_full`: worst-view distance for `< 6` views,
/// and second-worst-view distance for `>= 6` views so a single corrupted/occluded view cannot
/// brick-prune genuine limbs before Stage 2 residual recovery.
#[inline]
fn eval_coarse_bound(views: &[PreparedView<'_>], x: f64, y: f64, z: f64) -> f32 {
    let mut m = 0usize;
    let mut min1 = f32::INFINITY;
    let mut min2 = f32::INFINITY;
    for pv in views {
        let Some((u, v, p2)) = pv.cam.project(x, y, z) else {
            continue;
        };
        let Some(s_px) = pv.sample_sdf_px(u, v) else {
            continue;
        };
        let px_to_world = (p2 / pv.cam.f_px_scaled) as f32;
        // Add +5.0 px slack in coarse test so noisy thin structures (up to ±4.5px shift) are never pruned.
        // Because 2D Euclidean mask SDF is 1-Lipschitz along image planes, bound > -brick_radius
        // is a conservative lower bound with zero false brick rejections.
        let s_w = (s_px + 5.0) * px_to_world;
        if s_w < min1 {
            min2 = min1;
            min1 = s_w;
        } else if s_w < min2 {
            min2 = s_w;
        }
        m += 1;
    }
    if m == 0 || (views.len() >= 3 && m < 2) {
        return f32::NEG_INFINITY;
    }
    if m >= 6 {
        min2
    } else {
        min1
    }
}

/// Compact 8-byte sort key (`(s_world, view_idx)`) replacing the 40-byte/640-byte stack tuple.
/// Keeps insertion-sort swaps strictly in registers and fetches depth lazily only when gated on.
#[derive(Clone, Copy, Default)]
struct VoteKey {
    s_world: f32,
    vi: u8,
}

/// Stage 1: Fast 4-wide SIMD early-exit visual-hull test for `len <= 4` contiguous voxels along X.
/// Breaks out of the view loop the instant all lanes fail `s_px > 0.0` (skips ~75-80% of views on
/// exterior voxels and skips world-scale multiplies entirely).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn collect_row4_stage1(
    views: &[PreparedView<'_>],
    cams: &HotCams,
    wx0: f64,
    wy: f64,
    wz: f64,
    vs: f64,
    len: usize,
    solid_pts: &mut Vec<[f32; 3]>,
) {
    let mut alive: u8 = (1u8 << len) - 1;
    let mut m = [0u8; 4];

    for vi in 0..cams.n {
        let p = &cams.p[vi];
        let b0 = (p[0][0] * wx0 + p[0][1] * wy + p[0][2] * wz + p[0][3]) as f32;
        let b1 = (p[1][0] * wx0 + p[1][1] * wy + p[1][2] * wz + p[1][3]) as f32;
        let b2 = (p[2][0] * wx0 + p[2][1] * wy + p[2][2] * wz + p[2][3]) as f32;
        let (u4, v4, p2_4, _) = project_row4(
            b0,
            b1,
            b2,
            cams.dx0[vi],
            cams.dx1[vi],
            cams.dx2[vi],
            cams.inv_f_px[vi],
        );
        let pv = &views[vi];
        for k in 0..len {
            let bit = 1u8 << k;
            if (alive & bit) == 0 || p2_4[k] <= 1e-6 {
                continue;
            }
            let Some(s_px) = pv.sample_sdf_px_f32(u4[k], v4[k]) else {
                continue;
            };
            if s_px <= 0.0 {
                alive &= !bit;
            } else {
                m[k] += 1;
            }
        }
        if alive == 0 {
            return;
        }
    }

    let min_views = if cams.n >= 3 { 2u8 } else { 1u8 };
    for k in 0..len {
        if (alive & (1u8 << k)) != 0 && m[k] >= min_views {
            solid_pts.push([(wx0 + (k as f64) * vs) as f32, wy as f32, wz as f32]);
        }
    }
}

/// Evaluate a contiguous chunk of `len <= 4` voxels along X starting at `(wx0, wy, wz)` for Stage 2
/// fused SDF using 4-wide linear-stepped SIMD projection, SoA camera tables, compact 8-byte
/// `(s_world, vi)` vote sorting, and lazy depth lookup.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_row4_full(
    views: &[PreparedView<'_>],
    cams: &HotCams,
    unexp_maps: Option<&[Vec<f32>]>,
    wx0: f64,
    wy: f64,
    wz: f64,
    len: usize,
    voxel_size: f32,
    trunc: f32,
    use_depth: bool,
    mode: Fusion,
    out_row: &mut [f32],
) {
    // Per-lane compact SoA buffers (for <= 4 voxels × <= 16 views).
    let mut keys = [[VoteKey::default(); 16]; 4];
    let mut s_px_tab = [[0.0f32; 16]; 4];
    let mut u_tab = [[0.0f32; 16]; 4];
    let mut v_tab = [[0.0f32; 16]; 4];
    let mut p2_tab = [[0.0f32; 16]; 4];
    let mut m = [0usize; 4];
    let mut w_total = [0.0f32; 4];
    let mut u_weight = [0.0f32; 4];
    let mut mp_sum = [0.0f32; 4];
    let mut neg2_sum = [0.0f32; 4];
    let mut worst_s_px = [f32::INFINITY; 4];
    let mut second_s_px = [f32::INFINITY; 4];
    let mut worst_s_w = [f32::INFINITY; 4];
    let mut thin_ref_sum = [0.0f32; 4];
    let mut px_scale_sum = [0.0f32; 4];

    for vi in 0..cams.n {
        let p = &cams.p[vi];
        let b0 = (p[0][0] * wx0 + p[0][1] * wy + p[0][2] * wz + p[0][3]) as f32;
        let b1 = (p[1][0] * wx0 + p[1][1] * wy + p[1][2] * wz + p[1][3]) as f32;
        let b2 = (p[2][0] * wx0 + p[2][1] * wy + p[2][2] * wz + p[2][3]) as f32;
        let (u4, v4, p2_4, sc4) = project_row4(
            b0,
            b1,
            b2,
            cams.dx0[vi],
            cams.dx1[vi],
            cams.dx2[vi],
            cams.inv_f_px[vi],
        );
        let pv = &views[vi];
        let w_k = cams.weight[vi];
        let thin_k = cams.thin_ref_px[vi];
        let vw = cams.width[vi];
        let vh = cams.height[vi];
        let umap = unexp_maps.map(|maps| maps[vi].as_slice());

        for k in 0..len {
            let p2 = p2_4[k];
            if p2 <= 1e-6 {
                continue;
            }
            let u = u4[k];
            let v = v4[k];
            let Some(s_px) = pv.sample_sdf_px_f32(u, v) else {
                continue;
            };
            let px_to_world = sc4[k];
            let s_world = s_px * px_to_world;
            if s_world < worst_s_w[k] {
                worst_s_w[k] = s_world;
            }
            if s_px < worst_s_px[k] {
                second_s_px[k] = worst_s_px[k];
                worst_s_px[k] = s_px;
            } else if s_px < second_s_px[k] {
                second_s_px[k] = s_px;
            }
            mp_sum[k] += w_k * s_px.clamp(0.0, 3.0);
            if s_px < 0.0 {
                let neg_c = (-s_px).min(5.0);
                neg2_sum[k] += w_k * neg_c * neg_c;
            }
            thin_ref_sum[k] += w_k * thin_k;
            px_scale_sum[k] += w_k * px_to_world;
            if let Some(buf) = umap {
                u_weight[k] += w_k * sample_unexp_f32(buf, vw, vh, u, v);
            }
            let mk = m[k];
            keys[k][mk] = VoteKey {
                s_world,
                vi: vi as u8,
            };
            s_px_tab[k][vi] = s_px;
            if use_depth {
                u_tab[k][vi] = u;
                v_tab[k][vi] = v;
                p2_tab[k][vi] = p2;
            }
            w_total[k] += w_k;
            m[k] = mk + 1;
        }
    }

    let band = 3.0 * voxel_size;
    let min_views = if cams.n >= 3 { 2 } else { 1 };

    for k in 0..len {
        let mk = m[k];
        if mk < min_views {
            out_row[k] = -4.0 * voxel_size;
            continue;
        }
        // Fast exterior early-out: deep outside silhouette with neither rescue nor thin-tip nor
        // depth-gate eligibility skips insertion sort and depth evaluation cleanly.
        if worst_s_w[k] <= -band && worst_s_px[k] <= -4.5 && second_s_px[k] <= -5.0 {
            out_row[k] = -band;
            continue;
        }
        let kv = &mut keys[k];
        for i in 1..mk {
            let key = kv[i];
            let mut j = i;
            while j > 0 && kv[j - 1].s_world > key.s_world {
                kv[j] = kv[j - 1];
                j -= 1;
            }
            kv[j] = key;
        }

        let s_base = kv[0].s_world.clamp(-band, band);
        let v0_px = s_px_tab[k][kv[0].vi as usize];
        let second_worst_s_px = if mk >= 2 {
            s_px_tab[k][kv[1].vi as usize]
        } else {
            worst_s_px[k]
        };
        let rescue_margin_ok = worst_s_px[k] > -4.5 || (mk >= 6 && second_worst_s_px > -3.5);
        let med_px = s_px_tab[k][kv[mk / 2].vi as usize];
        let mut rescue_active = 0.0f32;
        let s_sil = if mk >= 4 && unexp_maps.is_some() && rescue_margin_ok {
            let u_frac = u_weight[k] / w_total[k];
            if u_frac > 0.12 {
                let thin_ref = thin_ref_sum[k] / w_total[k];
                let thin = ((thin_ref - med_px) / (0.60 * thin_ref)).clamp(0.0, 1.0);
                let g_broad = ((u_frac - 0.25) / 0.15).clamp(0.0, 1.0);
                let g_thin = ((u_frac - 0.12) / 0.16).clamp(0.0, 1.0) * thin;
                let g_rescue = g_broad.max(g_thin);
                if g_rescue > 0.0 {
                    let mp = mp_sum[k] / w_total[k];
                    let rms_neg = (neg2_sum[k] / w_total[k]).sqrt();
                    let cap_ref = if mk >= 6 && (u_frac >= 0.30 || second_worst_s_px > 0.0) {
                        second_worst_s_px
                    } else {
                        worst_s_px[k]
                    };
                    let s_rms_px = (mp - 1.55 * rms_neg).min(cap_ref + 4.2);
                    let px_scale = px_scale_sum[k] / w_total[k];
                    let s_rms_world = (s_rms_px * px_scale).clamp(-band, band);
                    if s_rms_world > s_base {
                        rescue_active = g_rescue;
                        s_base + g_rescue * (s_rms_world - s_base)
                    } else {
                        s_base
                    }
                } else {
                    s_base
                }
            } else {
                s_base
            }
        } else {
            s_base
        };

        let s_sil = if mode == Fusion::TrackedWithCuts
            && mk >= 7
            && v0_px < 0.0
            && second_worst_s_px > -1.0
            && s_px_tab[k][kv[2].vi as usize] >= 1.0
            && u_weight[k] > 0.14 * w_total[k]
        {
            let alpha = ((u_weight[k] / w_total[k] - 0.14) / 0.13).clamp(0.0, 1.0);
            let cap = kv[1].s_world.min(band);
            s_sil + alpha * (cap - s_sil).max(0.0)
        } else {
            s_sil
        };

        let s_sil = if mode != Fusion::Calibrated
            && mk >= 10
            && med_px < 4.0
            && s_px_tab[k][kv[(mk * 2) / 3].vi as usize] < 6.0
            && second_worst_s_px > -5.0
        {
            let anchor = kv[mk / 4].s_world;
            let margin = (px_scale_sum[k] / w_total[k]).min(voxel_size * 0.5);
            let slack = ((4.0 - med_px) / 1.5).clamp(0.0, 1.0);
            let candidate = (anchor + 0.85 * margin).min(kv[1].s_world + 3.0 * margin);
            s_sil + slack * (candidate - s_sil).max(0.0)
        } else {
            s_sil
        };

        let thin_depth_att = ((med_px - 1.5) / 2.5).clamp(0.0, 1.0);
        let depth_gate = (1.0 - rescue_active) * thin_depth_att;
        if !use_depth || s_sil <= -band || depth_gate <= 0.05 {
            out_row[k] = s_sil;
            continue;
        }

        let mut surf_sum = 0.0f32;
        let mut surf_w = 0.0f32;
        let mut carve_sum = 0.0f32;
        let mut carve_w = 0.0f32;
        let mut carve_count = 0u8;
        let mut surf_count = 0u8;
        let mut coherent = 0u8;

        for vote in kv.iter().take(mk) {
            let vi = vote.vi as usize;
            let s_px = s_px_tab[k][vi];
            if s_px <= 0.5 || !cams.has_valid_depth[vi] {
                continue;
            }
            let Some((d0, dmin_r, djump3)) =
                views[vi].sample_depth_guarded_f32(u_tab[k][vi], v_tab[k][vi])
            else {
                continue;
            };
            let inv_r2 = cams.inv_r2[vi];
            let p2 = p2_tab[k][vi];
            let phi = (p2 - d0) * inv_r2;
            if phi > trunc {
                continue;
            }
            let jump_w = djump3 * inv_r2;
            let w_k = cams.weight[vi];

            if phi >= -trunc {
                if jump_w < 3.0 * trunc {
                    let rim_w = ((s_px - 0.5) / 2.0).clamp(0.0, 1.0);
                    let back_w = if phi > 0.5 * trunc {
                        ((trunc - phi) / (0.5 * trunc)).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let w = w_k * rim_w * back_w;
                    if w > 1e-4 {
                        surf_sum += w * phi;
                        surf_w += w;
                        surf_count += 1;
                    }
                }
            } else {
                let rim_start = if jump_w < 3.0 * trunc { 0.5 } else { 1.5 };
                let carve_rim_w = ((s_px - rim_start) / 1.5).clamp(0.0, 1.0);
                if carve_rim_w > 0.0 {
                    let phi_min = (p2 - dmin_r) * inv_r2;
                    if phi_min < -0.15 * trunc {
                        let w = w_k * carve_rim_w;
                        carve_sum += w * phi_min.max(-band);
                        carve_w += w;
                        carve_count += 1;
                        coherent += u8::from(jump_w < 3.0 * trunc);
                    }
                }
            }
        }

        if mode != Fusion::Calibrated {
            if carve_count < 2 || (carve_count == 2 && coherent == 0) {
                carve_w = 0.0;
            }
            if surf_count + carve_count < 2 {
                out_row[k] = s_sil;
                continue;
            }
        }
        if surf_w > 0.0 {
            if carve_w > surf_w * 1.5 {
                let alpha = (carve_w / (carve_w + 0.15)).clamp(0.0, 1.0) * depth_gate;
                let target = s_sil.min(carve_sum / carve_w);
                out_row[k] = s_sil + alpha * (target - s_sil);
            } else {
                let d_surf = surf_sum / surf_w;
                let alpha = (surf_w / (surf_w + 0.25)).clamp(0.0, 1.0) * depth_gate;
                let target = s_sil.min(d_surf);
                out_row[k] = s_sil + alpha * (target - s_sil);
            }
        } else if carve_w > 0.0 {
            let alpha = (carve_w / (carve_w + 0.15)).clamp(0.0, 1.0) * depth_gate;
            let target = s_sil.min(carve_sum / carve_w);
            out_row[k] = s_sil + alpha * (target - s_sil);
        } else {
            out_row[k] = s_sil;
        }
    }
}

/// Stage 2 single-point wrapper (used by unit tests).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn eval_point_full(
    views: &[PreparedView<'_>],
    unexp_maps: Option<&[Vec<f32>]>,
    x: f64,
    y: f64,
    z: f64,
    voxel_size: f32,
    trunc: f32,
    use_depth: bool,
    mode: Fusion,
) -> f32 {
    let cams = HotCams::from_views(views, voxel_size as f64);
    let mut out = [0.0f32; 4];
    eval_row4_full(
        views,
        &cams,
        unexp_maps,
        x,
        y,
        z,
        1,
        voxel_size,
        trunc,
        use_depth,
        mode,
        &mut out,
    );
    out[0]
}

/// Evaluate the padded multi-view volume using 2-level `4×4×4` brick skipping,
/// explained-silhouette residual thin-structure recovery, and Metal GPU / multi-threaded SIMD.
pub(super) fn evaluate_volume(
    views: &[PreparedView<'_>],
    min: [f64; 3],
    max: [f64; 3],
    resolution: usize,
    mode: Fusion,
) -> Result<Volume> {
    evaluate_volume_inner(views, min, max, resolution, mode, true)
}

fn evaluate_volume_inner(
    views: &[PreparedView<'_>],
    min: [f64; 3],
    max: [f64; 3],
    resolution: usize,
    mode: Fusion,
    allow_gpu: bool,
) -> Result<Volume> {
    let extent = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    let longest = extent[0].max(extent[1]).max(extent[2]);
    let voxel_size = (longest / resolution as f64) as f32;
    let vs = voxel_size as f64;
    let trunc = (2.0 * voxel_size).max(0.008 * longest as f32);
    let any_depth = views.iter().any(|v| v.has_valid_depth);

    // Pad by 2 empty cells on every side so Surface Nets closes cleanly even if object touches bounds.
    const PAD: usize = 2;
    let nx = ((extent[0] / vs).ceil() as usize).max(4) + 2 * PAD;
    let ny = ((extent[1] / vs).ceil() as usize).max(4) + 2 * PAD;
    let nz = ((extent[2] / vs).ceil() as usize).max(4) + 2 * PAD;
    let origin = [
        min[0] - PAD as f64 * vs,
        min[1] - PAD as f64 * vs,
        min[2] - PAD as f64 * vs,
    ];
    let total_voxels = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .unwrap_or(usize::MAX);
    ensure!(
        total_voxels <= 200_000_000,
        "volume grid {nx}x{ny}x{nz} exceeds safe memory limit"
    );

    let threads = super::super::workers(8);
    // Coarse 4×4×4 brick classification using unclamped silhouette bound (with +5 px thin-noise slack).
    const BRICK: usize = 4;
    let bx_n = nx.div_ceil(BRICK);
    let by_n = ny.div_ceil(BRICK);
    let bz_n = nz.div_ceil(BRICK);
    let brick_radius = (0.5 * 3.0f32.sqrt() * BRICK as f32 + 2.5) * voxel_size;
    let brick_slice = bx_n * by_n;
    let mut brick_active = vec![false; brick_slice * bz_n];

    let classify_bz_slab = |bz_start: usize, slab: &mut [bool]| {
        let bz_count = slab.len() / brick_slice;
        for local_bz in 0..bz_count {
            let bz = bz_start + local_bz;
            let z0 = bz * BRICK;
            let z1 = (z0 + BRICK).min(nz);
            let cz = origin[2] + (0.5 * (z0 + z1 - 1) as f64 + 0.5) * vs;
            let z_off = local_bz * brick_slice;
            for by in 0..by_n {
                let y0 = by * BRICK;
                let y1 = (y0 + BRICK).min(ny);
                let cy = origin[1] + (0.5 * (y0 + y1 - 1) as f64 + 0.5) * vs;
                let row_off = z_off + by * bx_n;
                for bx in 0..bx_n {
                    let x0 = bx * BRICK;
                    let x1 = (x0 + BRICK).min(nx);
                    if x1 <= 1
                        || y1 <= 1
                        || z1 <= 1
                        || x0 + 1 >= nx
                        || y0 + 1 >= ny
                        || z0 + 1 >= nz
                    {
                        continue;
                    }
                    let cx = origin[0] + (0.5 * (x0 + x1 - 1) as f64 + 0.5) * vs;
                    let coarse_s = eval_coarse_bound(views, cx, cy, cz);
                    if coarse_s > -brick_radius {
                        slab[row_off + bx] = true;
                    }
                }
            }
        }
    };
    if threads > 1 && bz_n >= 8 {
        let bz_per = bz_n.div_ceil(threads);
        std::thread::scope(|s| {
            for (ci, slab) in brick_active.chunks_mut(bz_per * brick_slice).enumerate() {
                let bz_start = ci * bz_per;
                s.spawn(move || classify_bz_slab(bz_start, slab));
            }
        });
    } else {
        classify_bz_slab(0, &mut brick_active);
    }

    // Dilate active bricks by 1 neighbor so Surface Nets zero-crossings have exact fine gradients.
    let mut active_dilated = brick_active.clone();
    for bz in 0..bz_n {
        for by in 0..by_n {
            for bx in 0..bx_n {
                if !brick_active[(bz * by_n + by) * bx_n + bx] {
                    continue;
                }
                for dz in bz.saturating_sub(1)..=(bz + 1).min(bz_n - 1) {
                    for dy in by.saturating_sub(1)..=(by + 1).min(by_n - 1) {
                        for dx in bx.saturating_sub(1)..=(bx + 1).min(bx_n - 1) {
                            active_dilated[(dz * by_n + dy) * bx_n + dx] = true;
                        }
                    }
                }
            }
        }
    }

    let cams = HotCams::from_views(views, vs);
    let cams_ref = &cams;

    // Optional Apple Metal GPU session sharing uploaded view SDF/depth buffers across Stage 1 & 2.
    let mut active_bricks = Vec::new();
    let mut metal_views = Vec::new();
    let mut metal_session = if allow_gpu && super::super::metal::gpu_enabled() {
        for bz in 0..bz_n {
            let z0 = bz * BRICK;
            if z0 + 1 >= nz {
                continue;
            }
            for by in 0..by_n {
                let y0 = by * BRICK;
                if y0 + 1 >= ny {
                    continue;
                }
                let brow = (bz * by_n + by) * bx_n;
                for bx in 0..bx_n {
                    if !active_dilated[brow + bx] {
                        continue;
                    }
                    let x0 = bx * BRICK;
                    if x0 + 1 >= nx {
                        continue;
                    }
                    active_bricks.push(super::super::metal::BrickCoord {
                        x0: x0 as u16,
                        y0: y0 as u16,
                        z0: z0 as u16,
                        _pad: 0,
                    });
                }
            }
        }
        if active_bricks.len() >= 32 {
            let total_sdf: usize = views.iter().map(|v| v.mask_sdf_px.len()).sum();
            let mut sdf_buf = Vec::with_capacity(total_sdf);
            let mut depth_buf = Vec::new();
            let mut depth_min_buf = Vec::new();
            let mut depth_jump_buf = Vec::new();
            metal_views.reserve(views.len());
            let o0 = origin[0] + 0.5 * vs;
            let o1 = origin[1] + 0.5 * vs;
            let o2 = origin[2] + 0.5 * vs;
            for pv in views {
                let p = pv.cam.p;
                let row_grid = |r: usize| -> [f32; 4] {
                    [
                        (p[r][0] * vs) as f32,
                        (p[r][1] * vs) as f32,
                        (p[r][2] * vs) as f32,
                        (p[r][0] * o0 + p[r][1] * o1 + p[r][2] * o2 + p[r][3]) as f32,
                    ]
                };
                let sdf_offset = sdf_buf.len() as u32;
                sdf_buf.extend_from_slice(&pv.mask_sdf_px);
                let (depth_offset, has_d) = if pv.has_valid_depth {
                    if let Some(d_arr) = pv.depth {
                        let off = depth_buf.len() as u32;
                        depth_buf.extend_from_slice(d_arr);
                        depth_min_buf.extend_from_slice(&pv.depth_min_r);
                        depth_jump_buf.extend_from_slice(&pv.depth_jump3);
                        (off, 1u32)
                    } else {
                        (u32::MAX, 0u32)
                    }
                } else {
                    (u32::MAX, 0u32)
                };
                let mut border_mask = 0u32;
                if pv.border_touches[0] {
                    border_mask |= 1;
                }
                if pv.border_touches[1] {
                    border_mask |= 2;
                }
                if pv.border_touches[2] {
                    border_mask |= 4;
                }
                if pv.border_touches[3] {
                    border_mask |= 8;
                }
                metal_views.push(super::super::metal::FieldViewParam {
                    p0: row_grid(0),
                    p1: row_grid(1),
                    p2: row_grid(2),
                    width: pv.cam.width as u32,
                    height: pv.cam.height as u32,
                    sdf_offset,
                    unexp_offset: u32::MAX,
                    depth_offset,
                    border_mask,
                    inv_f_px: (1.0 / pv.cam.f_px_scaled) as f32,
                    weight: pv.cam.weight as f32,
                    thin_ref_px: pv.thin_ref_px,
                    inv_r2: (1.0 / pv.cam.r2_norm) as f32,
                    has_depth: has_d,
                    _pad0: 0,
                });
            }
            super::super::metal::FieldMetalSession::new(
                &metal_views,
                &active_bricks,
                &sdf_buf,
                &depth_buf,
                &depth_min_buf,
                &depth_jump_buf,
            )
        } else {
            None
        }
    } else {
        None
    };

    let mode_u32 = match mode {
        Fusion::Calibrated => 0u32,
        Fusion::Tracked => 1u32,
        Fusion::TrackedWithCuts => 2u32,
    };

    // Stage 1 (when >= 4 views): Metal GPU or 4-wide SIMD early-exit visual-hull solid collection.
    let unexp_maps: Option<Vec<Vec<f32>>> = if views.len() >= 4 {
        let gpu_solid = metal_session.as_mut().and_then(|sess| {
            let max_pts = active_bricks.len() * 64;
            let vol_param = super::super::metal::FieldVolumeParam {
                nx: nx as u32,
                ny: ny as u32,
                nz: nz as u32,
                n_views: views.len() as u32,
                n_bricks: active_bricks.len() as u32,
                mode: mode_u32,
                has_unexp: 0,
                use_depth: 0,
                voxel_size,
                trunc,
                origin_x: origin[0] as f32,
                origin_y: origin[1] as f32,
                origin_z: origin[2] as f32,
                max_solid_pts: max_pts as u32,
                _pad0: 0,
                _pad1: 0,
            };
            sess.stage1_solid(&vol_param, max_pts)
        });

        let solid_pts: Vec<[f32; 3]> = if let Some(pts) = gpu_solid {
            pts
        } else {
            let z_chunks = threads.min(bz_n.max(1));
            let bz_per = bz_n.div_ceil(z_chunks);
            if z_chunks > 1 && bz_n >= 4 {
                let chunk_pts: Vec<Vec<[f32; 3]>> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(z_chunks);
                    let active_ref = &active_dilated;
                    for c in 0..z_chunks {
                        let bz0 = c * bz_per;
                        let bz1 = (bz0 + bz_per).min(bz_n);
                        if bz0 >= bz1 {
                            break;
                        }
                        handles.push(s.spawn(move || {
                            collect_stage1_solid_points(
                                views, cams_ref, active_ref, origin, vs, nx, ny, nz, bx_n, by_n,
                                bz0, bz1, BRICK,
                            )
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let total: usize = chunk_pts.iter().map(Vec::len).sum();
                let mut out = Vec::with_capacity(total);
                for mut part in chunk_pts {
                    out.append(&mut part);
                }
                out
            } else {
                collect_stage1_solid_points(
                    views,
                    cams_ref,
                    &active_dilated,
                    origin,
                    vs,
                    nx,
                    ny,
                    nz,
                    bx_n,
                    by_n,
                    0,
                    bz_n,
                    BRICK,
                )
            }
        };

        // Build per-view unexplained-foreground maps in parallel.
        let pts_ref = &solid_pts;
        let maps: Vec<Vec<f32>> = if threads > 1 {
            std::thread::scope(|s| {
                let handles: Vec<_> = views
                    .chunks(views.len().div_ceil(threads))
                    .map(|batch| {
                        s.spawn(move || {
                            batch
                                .iter()
                                .map(|pv| build_unexplained_map(pv, pts_ref, voxel_size))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().unwrap())
                    .collect()
            })
        } else {
            views
                .iter()
                .map(|pv| build_unexplained_map(pv, pts_ref, voxel_size))
                .collect()
        };

        // Only enable Stage 2 residual rescue if at least one view actually has unexplained foreground.
        let any_unexp = maps.iter().any(|m| m.iter().any(|&v| v > 0.5));
        if any_unexp {
            Some(maps)
        } else {
            None
        }
    } else {
        None
    };

    // Stage 2: Apple Metal GPU or parallel 4-wide SIMD fine evaluation across active bricks.
    let mut values = if metal_session.is_some() {
        vec![0.0f32; total_voxels]
    } else {
        vec![-4.0 * voxel_size; total_voxels]
    };
    let gpu_stage2_ok = if let Some(sess) = metal_session.as_mut() {
        let mut unexp_buf = Vec::new();
        if let Some(maps) = unexp_maps.as_ref() {
            let total_u: usize = maps.iter().map(Vec::len).sum();
            unexp_buf.reserve(total_u);
            for (vp, um) in metal_views.iter_mut().zip(maps) {
                vp.unexp_offset = unexp_buf.len() as u32;
                unexp_buf.extend_from_slice(um);
            }
        }
        let vol_param = super::super::metal::FieldVolumeParam {
            nx: nx as u32,
            ny: ny as u32,
            nz: nz as u32,
            n_views: views.len() as u32,
            n_bricks: active_bricks.len() as u32,
            mode: mode_u32,
            has_unexp: u32::from(unexp_maps.is_some()),
            use_depth: u32::from(any_depth),
            voxel_size,
            trunc,
            origin_x: origin[0] as f32,
            origin_y: origin[1] as f32,
            origin_z: origin[2] as f32,
            max_solid_pts: 0,
            _pad0: 0,
            _pad1: 0,
        };
        let ok = sess.stage2_fuse(&vol_param, &metal_views, &unexp_buf, &mut values);
        if !ok {
            values.fill(-4.0 * voxel_size);
        }
        ok
    } else {
        false
    };

    if !gpu_stage2_ok {
        let slice_len = nx * ny;
        let unexp_ref = unexp_maps.as_deref();
        let active_ref = &active_dilated;

        let eval_z_slab = |z_start: usize, slab: &mut [f32]| {
            let z_count = slab.len() / slice_len;
            for dz in 0..z_count {
                let z = z_start + dz;
                if z == 0 || z + 1 >= nz {
                    continue;
                }
                let bz = z / BRICK;
                let wz = origin[2] + (z as f64 + 0.5) * vs;
                let z_off = dz * slice_len;
                for by in 0..by_n {
                    let y0 = (by * BRICK).max(1);
                    let y1 = ((by + 1) * BRICK).min(ny - 1);
                    if y0 >= y1 {
                        continue;
                    }
                    let brow = (bz * by_n + by) * bx_n;
                    for bx in 0..bx_n {
                        if !active_ref[brow + bx] {
                            continue;
                        }
                        let x0 = (bx * BRICK).max(1);
                        let x1 = ((bx + 1) * BRICK).min(nx - 1);
                        if x0 >= x1 {
                            continue;
                        }
                        let len = x1 - x0;
                        let wx0 = origin[0] + (x0 as f64 + 0.5) * vs;
                        for y in y0..y1 {
                            let wy = origin[1] + (y as f64 + 0.5) * vs;
                            let row_off = z_off + y * nx + x0;
                            eval_row4_full(
                                views,
                                cams_ref,
                                unexp_ref,
                                wx0,
                                wy,
                                wz,
                                len,
                                voxel_size,
                                trunc,
                                any_depth,
                                mode,
                                &mut slab[row_off..row_off + len],
                            );
                        }
                    }
                }
            }
        };

        if threads > 1 && nz >= 16 {
            let z_per_chunk = nz.div_ceil(threads);
            std::thread::scope(|s| {
                for (ci, slab) in values.chunks_mut(z_per_chunk * slice_len).enumerate() {
                    let z_start = ci * z_per_chunk;
                    s.spawn(move || eval_z_slab(z_start, slab));
                }
            });
        } else {
            eval_z_slab(0, &mut values);
        }
    }

    Ok(Volume {
        dims: [nx, ny, nz],
        origin,
        voxel_size,
        values,
    })
}

#[allow(clippy::too_many_arguments)]
fn collect_stage1_solid_points(
    views: &[PreparedView<'_>],
    cams: &HotCams,
    active_dilated: &[bool],
    origin: [f64; 3],
    vs: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    bx_n: usize,
    by_n: usize,
    bz0: usize,
    bz1: usize,
    brick: usize,
) -> Vec<[f32; 3]> {
    let mut out = Vec::new();
    for bz in bz0..bz1 {
        let z0 = (bz * brick).max(1);
        let z1 = ((bz + 1) * brick).min(nz - 1);
        if z0 >= z1 {
            continue;
        }
        for by in 0..by_n {
            let y0 = (by * brick).max(1);
            let y1 = ((by + 1) * brick).min(ny - 1);
            if y0 >= y1 {
                continue;
            }
            let brow = (bz * by_n + by) * bx_n;
            for bx in 0..bx_n {
                if !active_dilated[brow + bx] {
                    continue;
                }
                let x0 = (bx * brick).max(1);
                let x1 = ((bx + 1) * brick).min(nx - 1);
                if x0 >= x1 {
                    continue;
                }
                let len = x1 - x0;
                let wx0 = origin[0] + (x0 as f64 + 0.5) * vs;
                for z in z0..z1 {
                    let wz = origin[2] + (z as f64 + 0.5) * vs;
                    for y in y0..y1 {
                        let wy = origin[1] + (y as f64 + 0.5) * vs;
                        collect_row4_stage1(views, cams, wx0, wy, wz, vs, len, &mut out);
                    }
                }
            }
        }
    }
    out
}

/// Clip in signed coordinates. A centre just outside the sensor can
/// contribute zero pixels when the splat is smaller than the culling margin.
#[inline]
fn splat_range(center: isize, radius: isize, limit: usize) -> std::ops::Range<usize> {
    let lo = (center - radius).max(0) as usize;
    let hi = (center + radius + 1).max(0) as usize;
    lo.min(limit)..hi.min(limit)
}

/// Project strict base solid voxels into view `pv` and return a `0.0 / 1.0` unexplained foreground map.
fn build_unexplained_map(
    pv: &PreparedView<'_>,
    solid_pts: &[[f32; 3]],
    voxel_size: f32,
) -> Vec<f32> {
    let w = pv.cam.width;
    let h = pv.cam.height;
    let mut covered = vec![false; w * h];
    let p = pv.cam.p;
    let p00 = p[0][0] as f32;
    let p01 = p[0][1] as f32;
    let p02 = p[0][2] as f32;
    let p03 = p[0][3] as f32;
    let p10 = p[1][0] as f32;
    let p11 = p[1][1] as f32;
    let p12 = p[1][2] as f32;
    let p13 = p[1][3] as f32;
    let p20 = p[2][0] as f32;
    let p21 = p[2][1] as f32;
    let p22 = p[2][2] as f32;
    let p23 = p[2][3] as f32;
    let wf = w as f32 + 2.0;
    let hf = h as f32 + 2.0;
    let half_scale = 0.45 * voxel_size * (pv.cam.f_px_scaled as f32);

    for &[wx, wy, wz] in solid_pts {
        let p2 = p20 * wx + p21 * wy + p22 * wz + p23;
        if p2 <= 1e-6 {
            continue;
        }
        let inv = 1.0 / p2;
        let u = (p00 * wx + p01 * wy + p02 * wz + p03) * inv;
        let v = (p10 * wx + p11 * wy + p12 * wz + p13) * inv;
        if u < -2.0 || v < -2.0 || u > wf || v > hf {
            continue;
        }
        // Splat the voxel's projected half-width (rounded, clamped to [1, 2] px) so intact surfaces
        // cover their own silhouette without swallowing adjacent missing thin features.
        let half_px = (half_scale * inv).round() as isize;
        let rad = half_px.clamp(1, 2);
        let cx = u.floor() as isize;
        let cy = v.floor() as isize;
        let xs = splat_range(cx, rad, w);
        for py in splat_range(cy, rad, h) {
            let row = py * w;
            covered[row + xs.start..row + xs.end].fill(true);
        }
    }

    let mut raw = vec![0.0f32; w * h];
    for i in 0..(w * h) {
        if pv.mask[i] >= 128 && !covered[i] {
            raw[i] = 1.0;
        }
    }
    // Foreground-normalized separable [1, 2, 1] smooth strictly inside mask pixels so
    // transitions between base-covered and residual-rescued segments stay smooth without
    // diluting thin-strut signal at mask edges or leaking into background air gaps.
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if pv.mask[row + x] < 128 {
                continue;
            }
            let mut sum = 2.0 * raw[row + x];
            let mut wt = 2.0f32;
            if x > 0 && pv.mask[row + x - 1] >= 128 {
                sum += raw[row + x - 1];
                wt += 1.0;
            }
            if x + 1 < w && pv.mask[row + x + 1] >= 128 {
                sum += raw[row + x + 1];
                wt += 1.0;
            }
            tmp[row + x] = sum / wt;
        }
    }
    let mut unexp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if pv.mask[row + x] < 128 {
                continue;
            }
            let mut sum = 2.0 * tmp[row + x];
            let mut wt = 2.0f32;
            if y > 0 && pv.mask[(y - 1) * w + x] >= 128 {
                sum += tmp[(y - 1) * w + x];
                wt += 1.0;
            }
            if y + 1 < h && pv.mask[(y + 1) * w + x] >= 128 {
                sum += tmp[(y + 1) * w + x];
                wt += 1.0;
            }
            unexp[row + x] = sum / wt;
        }
    }
    unexp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracked_carving_needs_two_targets_but_calibrated_depth_is_preserved() {
        let mask = vec![255; 32 * 32];
        let d = vec![3.6; 32 * 32];
        let run = |n: usize, tracked| {
            let views: Vec<_> = (0..3)
                .map(|i| {
                    let view = View {
                        width: 32,
                        height: 32,
                        mask: &mask,
                        weight: 1.,
                        projection: [
                            [20., 0., 16., 48. - i as f64],
                            [0., 20., 16., 48.],
                            [0., 0., 1., 3.],
                        ],
                        depth: (i < n).then_some(d.as_slice()),
                    };
                    PreparedView::build(&view, &PreparedCamera::from_view(&view, i).unwrap())
                })
                .collect();
            eval_point_full(
                &views,
                None,
                0.,
                0.,
                0.,
                0.02,
                0.07,
                true,
                if tracked {
                    Fusion::Tracked
                } else {
                    Fusion::Calibrated
                },
            )
        };
        assert!(run(1, true) > 0.);
        assert!(run(2, true) < 0.);
        assert!(run(1, false) < 0.);
    }
    #[test]
    fn cropped_splats_stay_inside_their_own_scanline() {
        assert_eq!(splat_range(-2, 1, 4), 0..0);
        assert_eq!(splat_range(-2, 2, 4), 0..1);
        assert_eq!(splat_range(-1, 1, 4), 0..1);
        assert_eq!(splat_range(3, 2, 4), 1..4);
        assert_eq!(splat_range(5, 1, 4), 4..4);
    }

    #[test]
    fn edt_2d_exact_inside_and_outside_off_center_square() {
        let w = 24usize;
        let h = 24usize;
        let mut fg = vec![false; w * h];
        for y in 8..16 {
            for x in 10..18 {
                fg[y * w + x] = true;
            }
        }
        // Outside pixel distance to foreground (row 0, col 0 are background => tests first-finite init)
        let d_to_in = edt_2d(&fg, w, h, true);
        // Inside pixel distance to background
        let d_to_out = edt_2d(&fg, w, h, false);

        assert!((d_to_in[8 * w + 9] - 1.0).abs() < 1e-4);
        assert!((d_to_in[8 * w + 7] - 3.0).abs() < 1e-4);
        assert!((d_to_in[5 * w + 6] - 5.0).abs() < 1e-4); // 3-4-5 triangle to (10, 8)
        assert!((d_to_in[10 * w + 12] - 0.0).abs() < 1e-4);
        assert!((d_to_out[8 * w + 10] - 1.0).abs() < 1e-4);
        assert!((d_to_out[11 * w + 13] - 4.0).abs() < 1e-4);
    }

    #[test]
    fn neon_and_scalar_row4_projection_match_identically() {
        let (u_a, v_a, p2_a, sc_a) = project_row4(120.5, 84.25, 3.25, 1.75, -0.45, 0.03, 0.002);
        let (u_b, v_b, p2_b, sc_b) =
            project_row4_scalar(120.5, 84.25, 3.25, 1.75, -0.45, 0.03, 0.002);
        for k in 0..4 {
            assert!((u_a[k] - u_b[k]).abs() < 1e-5, "u[{k}] mismatch");
            assert!((v_a[k] - v_b[k]).abs() < 1e-5, "v[{k}] mismatch");
            assert!((p2_a[k] - p2_b[k]).abs() < 1e-6, "p2[{k}] mismatch");
            assert!((sc_a[k] - sc_b[k]).abs() < 1e-7, "sc[{k}] mismatch");
        }
    }

    #[test]
    fn metal_gpu_matches_cpu_neon_volume_with_depth_and_unexp() {
        let w = 96usize;
        let h = 96usize;
        let f = 90.0f64;
        let cx = w as f64 * 0.5;
        let cy = h as f64 * 0.5;
        let n_views = 8usize;
        let mut masks = Vec::with_capacity(n_views);
        let mut depths = Vec::with_capacity(n_views);
        let mut projs = Vec::with_capacity(n_views);
        for i in 0..n_views {
            let ang = (i as f64) * std::f64::consts::TAU / (n_views as f64);
            let eye = glam::DVec3::new(2.2 * ang.cos(), 0.25, 2.2 * ang.sin());
            let fwd = (-eye).normalize();
            let right = fwd.cross(glam::DVec3::Y).normalize();
            let down = fwd.cross(right).normalize();
            let row = |a: glam::DVec3, c: f64, f_val: f64| -> [f64; 4] {
                let r = a * f_val + fwd * c;
                [r.x, r.y, r.z, -r.dot(eye)]
            };
            let p = [
                row(right, cx, f),
                row(down, cy, f),
                [fwd.x, fwd.y, fwd.z, -fwd.dot(eye)],
            ];
            let mut mask = vec![0u8; w * h];
            let mut depth = vec![0.0f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    let dx = (x as f64 + 0.5 - cx) / f;
                    let dy = (y as f64 + 0.5 - cy) / f;
                    let dir = (right * dx + down * dy + fwd).normalize();
                    let b = eye.dot(dir);
                    let c = eye.length_squared() - 0.55 * 0.55;
                    let disc = b * b - c;
                    if disc >= 0.0 {
                        let t = -b - disc.sqrt();
                        if t > 0.0 {
                            mask[y * w + x] = 255;
                            let hit = eye + dir * t;
                            depth[y * w + x] = (hit - eye).dot(fwd) as f32;
                        }
                    }
                }
            }
            projs.push(p);
            masks.push(mask);
            depths.push(depth);
        }
        let prepared: Vec<PreparedView<'_>> = (0..n_views)
            .map(|i| {
                let view = View {
                    width: w,
                    height: h,
                    projection: projs[i],
                    mask: &masks[i],
                    depth: Some(&depths[i]),
                    weight: 1.0,
                };
                PreparedView::build(&view, &PreparedCamera::from_view(&view, i).unwrap())
            })
            .collect();

        let min = [-0.7, -0.7, -0.7];
        let max = [0.7, 0.7, 0.7];
        let cpu = evaluate_volume_inner(&prepared, min, max, 44, Fusion::Tracked, false).unwrap();
        let gpu = evaluate_volume_inner(&prepared, min, max, 44, Fusion::Tracked, true).unwrap();
        assert_eq!(cpu.dims, gpu.dims);
        assert_eq!(cpu.values.len(), gpu.values.len());
        let mut max_diff = 0.0f32;
        let mut sign_mismatch = 0usize;
        let mut solid = 0usize;
        for (&a, &b) in cpu.values.iter().zip(&gpu.values) {
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
            }
            if (a > 0.0) != (b > 0.0) {
                sign_mismatch += 1;
            }
            if a > 0.0 {
                solid += 1;
            }
        }
        assert!(solid > 1000, "expected substantial solid volume, got {solid}");
        assert!(
            max_diff < 5e-4,
            "Metal GPU vs CPU volume max_diff={max_diff} (sign_mismatch={sign_mismatch}/{})",
            cpu.values.len()
        );
        assert!(
            sign_mismatch <= 4,
            "unexpected sign mismatches: {sign_mismatch}"
        );
    }
}
