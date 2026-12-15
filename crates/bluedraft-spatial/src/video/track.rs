//! Multi-level Pyramidal Kanade-Lucas-Tomasi (KLT) feature tracker with Shi-Tomasi grid-bucketed
//! detection and forward-backward consistency filtering.

use crate::video::decode::DecodedVideoFrame;
use glam::DVec2;
use image::GrayImage;

const PYR_LEVELS: usize = 5;
const WIN_RADIUS: i32 = 4; // 9x9 patch
const KLT_ITERS: usize = 12;

/// One image pyramid (grayscale f32 levels from full-res `[0]` down by 2x per level).
#[derive(Debug, Clone)]
pub struct Pyramid {
    pub levels: Vec<PyrLevel>,
}

#[derive(Debug, Clone)]
pub struct PyrLevel {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl PyrLevel {
    #[inline]
    pub fn sample_bilinear(&self, x: f64, y: f64) -> Option<f64> {
        if x < 0.0 || y < 0.0 || x >= (self.w as f64 - 1.0001) || y >= (self.h as f64 - 1.0001) {
            return None;
        }
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let fx = x - x0 as f64;
        let fy = y - y0 as f64;
        let row0 = y0 * self.w + x0;
        let row1 = row0 + self.w;
        let v00 = self.data[row0] as f64;
        let v10 = self.data[row0 + 1] as f64;
        let v01 = self.data[row1] as f64;
        let v11 = self.data[row1 + 1] as f64;
        Some((1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11))
    }

    #[inline]
    pub fn sample_grad(&self, x: f64, y: f64) -> Option<(f64, f64, f64)> {
        let v = self.sample_bilinear(x, y)?;
        let vx1 = self.sample_bilinear(x + 1.0, y)?;
        let vx0 = self.sample_bilinear(x - 1.0, y)?;
        let vy1 = self.sample_bilinear(x, y + 1.0)?;
        let vy0 = self.sample_bilinear(x, y - 1.0)?;
        Some((v, 0.5 * (vx1 - vx0), 0.5 * (vy1 - vy0)))
    }
}

#[cfg(any(not(target_arch = "aarch64"), test))]
fn downsample_2x2_scalar(prev: &PyrLevel, nw: usize, nh: usize) -> Vec<f32> {
    let mut next = vec![0.0f32; nw * nh];
    let pw = prev.w;
    for y in 0..nh {
        let row0 = &prev.data[(2 * y) * pw..][..2 * nw];
        let row1 = &prev.data[(2 * y + 1) * pw..][..2 * nw];
        let out = &mut next[y * nw..][..nw];
        for x in 0..nw {
            let sx = 2 * x;
            let s0 = row0[sx] + row0[sx + 1];
            let s1 = row1[sx] + row1[sx + 1];
            out[x] = 0.25 * (s0 + s1);
        }
    }
    next
}

#[cfg(target_arch = "aarch64")]
fn downsample_2x2_neon(prev: &PyrLevel, nw: usize, nh: usize) -> Vec<f32> {
    use std::arch::aarch64::*;
    let mut next = vec![0.0f32; nw * nh];
    let pw = prev.w;
    unsafe {
        let quarter = vdupq_n_f32(0.25);
        for y in 0..nh {
            let row0 = prev.data.as_ptr().add((2 * y) * pw);
            let row1 = prev.data.as_ptr().add((2 * y + 1) * pw);
            let out = next.as_mut_ptr().add(y * nw);
            let mut x = 0usize;
            while x + 4 <= nw {
                let p0 = vld2q_f32(row0.add(2 * x));
                let p1 = vld2q_f32(row1.add(2 * x));
                let s0 = vaddq_f32(p0.0, p0.1);
                let s1 = vaddq_f32(p1.0, p1.1);
                vst1q_f32(out.add(x), vmulq_f32(vaddq_f32(s0, s1), quarter));
                x += 4;
            }
            while x < nw {
                let sx = 2 * x;
                let s0 = *row0.add(sx) + *row0.add(sx + 1);
                let s1 = *row1.add(sx) + *row1.add(sx + 1);
                *out.add(x) = 0.25 * (s0 + s1);
                x += 1;
            }
        }
    }
    next
}

pub fn build_pyramid(gray: &GrayImage) -> Pyramid {
    let w = gray.width() as usize;
    let h = gray.height() as usize;
    let base: Vec<f32> = gray.as_raw().iter().map(|&p| p as f32).collect();
    let mut levels = Vec::with_capacity(PYR_LEVELS);
    levels.push(PyrLevel { w, h, data: base });
    for _ in 1..PYR_LEVELS {
        let prev = levels.last().unwrap();
        if prev.w < 44 || prev.h < 44 {
            break;
        }
        let nw = prev.w / 2;
        let nh = prev.h / 2;
        #[cfg(target_arch = "aarch64")]
        let next = downsample_2x2_neon(prev, nw, nh);
        #[cfg(not(target_arch = "aarch64"))]
        let next = downsample_2x2_scalar(prev, nw, nh);
        levels.push(PyrLevel {
            w: nw,
            h: nh,
            data: next,
        });
    }
    Pyramid { levels }
}

/// Detect well-distributed Shi-Tomasi corners avoiding `existing` positions within `min_dist`.
pub fn detect_shi_tomasi_grid(
    level: &PyrLevel,
    existing: &[DVec2],
    target_count: usize,
    min_dist: f64,
) -> Vec<DVec2> {
    let w = level.w;
    let h = level.h;
    if w < 16 || h < 16 {
        return Vec::new();
    }
    let border = (WIN_RADIUS as usize) + 3;
    if w <= 2 * border || h <= 2 * border {
        return Vec::new();
    }

    // Score every 2nd pixel with a 5x5 structure tensor using a 5-row L1 ring buffer
    // of horizontal 5-tap sums (avoids full-frame gx/gy allocations and reuses row sums).
    let nx = (w - 2 * border).div_ceil(2);
    let mut row_xx = vec![0.0f32; w];
    let mut row_yy = vec![0.0f32; w];
    let mut row_xy = vec![0.0f32; w];
    let mut ring_xx = [
        vec![0.0f32; nx],
        vec![0.0f32; nx],
        vec![0.0f32; nx],
        vec![0.0f32; nx],
        vec![0.0f32; nx],
    ];
    let mut ring_yy = [
        vec![0.0f32; nx],
        vec![0.0f32; nx],
        vec![0.0f32; nx],
        vec![0.0f32; nx],
        vec![0.0f32; nx],
    ];
    let mut ring_xy = [
        vec![0.0f32; nx],
        vec![0.0f32; nx],
        vec![0.0f32; nx],
        vec![0.0f32; nx],
        vec![0.0f32; nx],
    ];

    let x_min = border - 2;
    let x_max = border + 2 * (nx - 1) + 2; // <= w - border + 1 < w - 1
    let y_max = border + 2 * ((h - 2 * border).div_ceil(2) - 1);
    let mut cands: Vec<(f32, usize, usize)> = Vec::new();

    for r in (border - 2)..=(y_max + 2) {
        let above = &level.data[(r - 1) * w..][..w];
        let curr = &level.data[r * w..][..w];
        let below = &level.data[(r + 1) * w..][..w];
        for x in x_min..=x_max {
            let ix = 0.5 * (curr[x + 1] - curr[x - 1]);
            let iy = 0.5 * (below[x] - above[x]);
            row_xx[x] = ix * ix;
            row_yy[x] = iy * iy;
            row_xy[x] = ix * iy;
        }
        let slot = r % 5;
        let hxx = &mut ring_xx[slot];
        let hyy = &mut ring_yy[slot];
        let hxy = &mut ring_xy[slot];
        for j in 0..nx {
            let x = border + 2 * j;
            hxx[j] = row_xx[x - 2] + row_xx[x - 1] + row_xx[x] + row_xx[x + 1] + row_xx[x + 2];
            hyy[j] = row_yy[x - 2] + row_yy[x - 1] + row_yy[x] + row_yy[x + 1] + row_yy[x + 2];
            hxy[j] = row_xy[x - 2] + row_xy[x - 1] + row_xy[x] + row_xy[x + 1] + row_xy[x + 2];
        }
        if r >= border + 2 && (r - (border + 2)) % 2 == 0 {
            let y = r - 2;
            let [r0x, r1x, r2x, r3x, r4x] = &ring_xx;
            let [r0y, r1y, r2y, r3y, r4y] = &ring_yy;
            let [r0xy, r1xy, r2xy, r3xy, r4xy] = &ring_xy;
            for j in 0..nx {
                let sxx = r0x[j] + r1x[j] + r2x[j] + r3x[j] + r4x[j];
                let syy = r0y[j] + r1y[j] + r2y[j] + r3y[j] + r4y[j];
                let sxy = r0xy[j] + r1xy[j] + r2xy[j] + r3xy[j] + r4xy[j];
                let tr = sxx + syy;
                let diff = sxx - syy;
                let disc = (diff * diff + 4.0 * sxy * sxy).max(0.0).sqrt();
                let min_eig = 0.5 * (tr - disc);
                if min_eig > 80.0 {
                    cands.push((min_eig, border + 2 * j, y));
                }
            }
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));

    // Spatial occupancy grid (cell size = min_dist) + 8x8 tile balancing so corners span the image.
    let cell = min_dist.max(4.0);
    let gw = ((w as f64 / cell).ceil() as usize).max(1);
    let gh = ((h as f64 / cell).ceil() as usize).max(1);
    let mut occupied = vec![false; gw * gh];
    let mark = |occ: &mut [bool], p: DVec2| {
        let cx = ((p.x / cell) as isize).clamp(0, gw as isize - 1) as usize;
        let cy = ((p.y / cell) as isize).clamp(0, gh as isize - 1) as usize;
        occ[cy * gw + cx] = true;
    };
    for &p in existing {
        mark(&mut occupied, p);
    }

    let min_d2 = min_dist * min_dist;
    let mut accepted: Vec<DVec2> = Vec::new();
    let tiles_x = 6usize;
    let tiles_y = 8usize;
    let mut tile_counts = vec![0usize; tiles_x * tiles_y];
    let max_per_tile = (target_count / (tiles_x * tiles_y)).max(4) + 6;
    for &p in existing {
        let tx = ((p.x / w as f64) * tiles_x as f64).floor().clamp(0.0, (tiles_x - 1) as f64) as usize;
        let ty = ((p.y / h as f64) * tiles_y as f64).floor().clamp(0.0, (tiles_y - 1) as f64) as usize;
        tile_counts[ty * tiles_x + tx] += 1;
    }

    for &(_score, x, y) in &cands {
        if existing.len() + accepted.len() >= target_count {
            break;
        }
        let p = DVec2::new(x as f64, y as f64);
        let tx = ((p.x / w as f64) * tiles_x as f64).floor().clamp(0.0, (tiles_x - 1) as f64) as usize;
        let ty = ((p.y / h as f64) * tiles_y as f64).floor().clamp(0.0, (tiles_y - 1) as f64) as usize;
        if tile_counts[ty * tiles_x + tx] >= max_per_tile {
            continue;
        }
        let cx = ((p.x / cell) as isize).clamp(0, gw as isize - 1);
        let cy = ((p.y / cell) as isize).clamp(0, gh as isize - 1);
        let mut too_close = false;
        for ny in (cy - 1).max(0)..=(cy + 1).min(gh as isize - 1) {
            for nx in (cx - 1).max(0)..=(cx + 1).min(gw as isize - 1) {
                if occupied[ny as usize * gw + nx as usize] {
                    too_close = true;
                    break;
                }
            }
            if too_close {
                break;
            }
        }
        if too_close {
            // Double-check exact distance only if grid cell neighbor was set (fast rejection).
            if existing.iter().chain(accepted.iter()).any(|q| q.distance_squared(p) < min_d2) {
                continue;
            }
        }
        accepted.push(p);
        mark(&mut occupied, p);
        tile_counts[ty * tiles_x + tx] += 1;
    }
    accepted
}

/// Precomputed 9x9 zero-mean reference patch and spatial gradients for one KLT pyramid level.
struct RefPatch {
    zm: [f32; 81],
    gx: [f32; 81],
    gy: [f32; 81],
    p_gx: f64,
    p_gy: f64,
    gx_sum: f64,
    gy_sum: f64,
    gxx: f64,
    gyy: f64,
    gxy: f64,
    dp2: f64,
}

#[inline]
fn finalize_ref_patch_from_grid(grid: &[[f32; 12]; 11]) -> RefPatch {
    let mut val = [0.0f32; 81];
    let mut gx = [0.0f32; 81];
    let mut gy = [0.0f32; 81];
    let mut sum_p = 0.0f64;
    let mut gxx = 0.0f64;
    let mut gyy = 0.0f64;
    let mut gxy = 0.0f64;
    let mut gx_sum = 0.0f64;
    let mut gy_sum = 0.0f64;
    let mut k = 0usize;
    for ry in 1..=9 {
        let up = &grid[ry - 1];
        let mid = &grid[ry];
        let dn = &grid[ry + 1];
        for rx in 1..=9 {
            let v = mid[rx];
            let ix = 0.5 * (mid[rx + 1] - mid[rx - 1]);
            let iy = 0.5 * (dn[rx] - up[rx]);
            val[k] = v;
            gx[k] = ix;
            gy[k] = iy;
            sum_p += v as f64;
            let ix64 = ix as f64;
            let iy64 = iy as f64;
            gxx += ix64 * ix64;
            gyy += iy64 * iy64;
            gxy += ix64 * iy64;
            gx_sum += ix64;
            gy_sum += iy64;
            k += 1;
        }
    }
    let mean_p = (sum_p / 81.0) as f32;
    let mut zm = [0.0f32; 81];
    let mut p_gx = 0.0f64;
    let mut p_gy = 0.0f64;
    let mut dp2 = 0.0f64;
    for idx in 0..81 {
        let z = val[idx] - mean_p;
        zm[idx] = z;
        let z64 = z as f64;
        p_gx += z64 * gx[idx] as f64;
        p_gy += z64 * gy[idx] as f64;
        dp2 += z64 * z64;
    }
    RefPatch {
        zm,
        gx,
        gy,
        p_gx,
        p_gy,
        gx_sum,
        gy_sum,
        gxx,
        gyy,
        gxy,
        dp2,
    }
}

/// Sample the 11x11 integer-offset reference grid once (121 bilinear taps instead of 405)
/// using a 12-row horizontal sliding mix — portable scalar fallback.
#[cfg(any(not(target_arch = "aarch64"), test))]
fn build_ref_patch_11x11_scalar(img: &PyrLevel, px: f64, py: f64) -> Option<RefPatch> {
    if px < 5.0 || py < 5.0 || px >= img.w as f64 - 6.0001 || py >= img.h as f64 - 6.0001 {
        return None;
    }
    let x0 = px.floor() as usize;
    let y0 = py.floor() as usize;
    if x0 < 5 || y0 < 5 || x0 + 6 >= img.w || y0 + 6 >= img.h {
        return None;
    }
    let fx = (px - x0 as f64) as f32;
    let fy = (py - y0 as f64) as f32;
    let wx0 = 1.0 - fx;
    let wy0 = 1.0 - fy;

    let w = img.w;
    let cx = x0 - 5;
    let mut prev_h = [0.0f32; 11];
    let mut curr_h = [0.0f32; 11];
    let mut grid = [[0.0f32; 12]; 11];

    let r0 = &img.data[(y0 - 5) * w + cx..][..12];
    for c in 0..11 {
        prev_h[c] = wx0 * r0[c] + fx * r0[c + 1];
    }
    for dy in 0..11 {
        let r = &img.data[(y0 - 4 + dy) * w + cx..][..12];
        for c in 0..11 {
            let h = wx0 * r[c] + fx * r[c + 1];
            curr_h[c] = h;
            grid[dy][c] = wy0 * prev_h[c] + fy * h;
        }
        prev_h = curr_h;
    }
    Some(finalize_ref_patch_from_grid(&grid))
}

#[cfg(target_arch = "aarch64")]
fn build_ref_patch_11x11_neon(img: &PyrLevel, px: f64, py: f64) -> Option<RefPatch> {
    use std::arch::aarch64::*;
    if px < 5.0 || py < 5.0 || px >= img.w as f64 - 6.0001 || py >= img.h as f64 - 6.0001 {
        return None;
    }
    let x0 = px.floor() as usize;
    let y0 = py.floor() as usize;
    if x0 < 5 || y0 < 5 || x0 + 6 >= img.w || y0 + 6 >= img.h {
        return None;
    }
    let fx = (px - x0 as f64) as f32;
    let fy = (py - y0 as f64) as f32;
    let wx0 = 1.0 - fx;
    let wy0 = 1.0 - fy;

    let w = img.w;
    let cx = x0 - 5;
    let mut grid = [[0.0f32; 12]; 11];

    unsafe {
        let v_wx0 = vdupq_n_f32(wx0);
        let v_wx1 = vdupq_n_f32(fx);
        let v_wy0 = vdupq_n_f32(wy0);
        let v_wy1 = vdupq_n_f32(fy);

        let load_horiz = |row_ptr: *const f32| -> (float32x4_t, float32x4_t, float32x4_t) {
            let a0 = vld1q_f32(row_ptr);
            let a1 = vld1q_f32(row_ptr.add(4));
            let a2 = vld1q_f32(row_ptr.add(8));
            let b0 = vextq_f32::<1>(a0, a1);
            let b1 = vextq_f32::<1>(a1, a2);
            let b2 = vextq_f32::<1>(a2, a2);
            (
                vfmaq_f32(vmulq_f32(a0, v_wx0), b0, v_wx1),
                vfmaq_f32(vmulq_f32(a1, v_wx0), b1, v_wx1),
                vfmaq_f32(vmulq_f32(a2, v_wx0), b2, v_wx1),
            )
        };

        let base = img.data.as_ptr().add((y0 - 5) * w + cx);
        let (mut p0, mut p1, mut p2) = load_horiz(base);
        for dy in 0..11 {
            let (c0, c1, c2) = load_horiz(base.add((dy + 1) * w));
            let g0 = vfmaq_f32(vmulq_f32(p0, v_wy0), c0, v_wy1);
            let g1 = vfmaq_f32(vmulq_f32(p1, v_wy0), c1, v_wy1);
            let g2 = vfmaq_f32(vmulq_f32(p2, v_wy0), c2, v_wy1);
            let dst = grid[dy].as_mut_ptr();
            vst1q_f32(dst, g0);
            vst1q_f32(dst.add(4), g1);
            vst1q_f32(dst.add(8), g2);
            p0 = c0;
            p1 = c1;
            p2 = c2;
        }
    }
    Some(finalize_ref_patch_from_grid(&grid))
}

#[inline]
fn build_ref_patch_11x11(img: &PyrLevel, px: f64, py: f64) -> Option<RefPatch> {
    #[cfg(target_arch = "aarch64")]
    {
        build_ref_patch_11x11_neon(img, px, py)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        build_ref_patch_11x11_scalar(img, px, py)
    }
}

/// Fused 9x9 bilinear sample + gradient dot product `(bx, by)` in one pass — scalar fallback.
#[cfg(any(not(target_arch = "aarch64"), test))]
fn eval_klt_step_9x9_scalar(
    img: &PyrLevel,
    qx: f64,
    qy: f64,
    patch: &RefPatch,
) -> Option<(f64, f64)> {
    if qx < 4.0 || qy < 4.0 || qx >= img.w as f64 - 5.0001 || qy >= img.h as f64 - 5.0001 {
        return None;
    }
    let qx0 = qx.floor() as usize;
    let qy0 = qy.floor() as usize;
    if qx0 < 4 || qy0 < 4 || qx0 + 5 >= img.w || qy0 + 5 >= img.h {
        return None;
    }
    let fx = (qx - qx0 as f64) as f32;
    let fy = (qy - qy0 as f64) as f32;
    let wx0 = 1.0 - fx;
    let wy0 = 1.0 - fy;
    let w = img.w;
    let cx = qx0 - 4;
    let qc = img.data[qy0 * w + qx0];

    let mut prev_h = [0.0f32; 9];
    let mut curr_h = [0.0f32; 9];
    let r0 = &img.data[(qy0 - 4) * w + cx..][..10];
    for c in 0..9 {
        prev_h[c] = wx0 * r0[c] + fx * r0[c + 1];
    }
    let mut dq_sum = 0.0f32;
    let mut dq_gx = 0.0f32;
    let mut dq_gy = 0.0f32;
    for ry in 0..9 {
        let r = &img.data[(qy0 - 3 + ry) * w + cx..][..10];
        let gx_row = &patch.gx[ry * 9..][..9];
        let gy_row = &patch.gy[ry * 9..][..9];
        for c in 0..9 {
            let h = wx0 * r[c] + fx * r[c + 1];
            curr_h[c] = h;
            let dq = (wy0 * prev_h[c] + fy * h) - qc;
            dq_sum += dq;
            dq_gx += dq * gx_row[c];
            dq_gy += dq * gy_row[c];
        }
        prev_h = curr_h;
    }
    let mean_dq = dq_sum as f64 / 81.0;
    let bx = (patch.p_gx - dq_gx as f64) + mean_dq * patch.gx_sum;
    let by = (patch.p_gy - dq_gy as f64) + mean_dq * patch.gy_sum;
    Some((bx, by))
}

#[cfg(target_arch = "aarch64")]
fn eval_klt_step_9x9_neon(
    img: &PyrLevel,
    qx: f64,
    qy: f64,
    patch: &RefPatch,
) -> Option<(f64, f64)> {
    use std::arch::aarch64::*;
    if qx < 4.0 || qy < 4.0 || qx >= img.w as f64 - 5.0001 || qy >= img.h as f64 - 5.0001 {
        return None;
    }
    let qx0 = qx.floor() as usize;
    let qy0 = qy.floor() as usize;
    if qx0 < 4 || qy0 < 4 || qx0 + 5 >= img.w || qy0 + 5 >= img.h {
        return None;
    }
    let fx = (qx - qx0 as f64) as f32;
    let fy = (qy - qy0 as f64) as f32;
    let wx0 = 1.0 - fx;
    let wy0 = 1.0 - fy;
    let w = img.w;
    let cx = qx0 - 4;
    let qc = img.data[qy0 * w + qx0];

    let (dq_sum, dq_gx, dq_gy) = unsafe {
        let v_wx0 = vdupq_n_f32(wx0);
        let v_wx1 = vdupq_n_f32(fx);
        let v_wy0 = vdupq_n_f32(wy0);
        let v_wy1 = vdupq_n_f32(fy);
        let v_qc = vdupq_n_f32(qc);

        let load_horiz9 = |row_ptr: *const f32| -> (float32x4_t, float32x4_t, f32) {
            let a0 = vld1q_f32(row_ptr);
            let b0 = vld1q_f32(row_ptr.add(1));
            let a1 = vld1q_f32(row_ptr.add(4));
            let b1 = vld1q_f32(row_ptr.add(5));
            let h0 = vfmaq_f32(vmulq_f32(a0, v_wx0), b0, v_wx1);
            let h1 = vfmaq_f32(vmulq_f32(a1, v_wx0), b1, v_wx1);
            let h8 = wx0 * *row_ptr.add(8) + fx * *row_ptr.add(9);
            (h0, h1, h8)
        };

        let base = img.data.as_ptr().add((qy0 - 4) * w + cx);
        let (mut p0, mut p1, mut p8) = load_horiz9(base);
        let mut acc_sum = vdupq_n_f32(0.0);
        let mut acc_gx = vdupq_n_f32(0.0);
        let mut acc_gy = vdupq_n_f32(0.0);
        let mut sum_s = 0.0f32;
        let mut gx_s = 0.0f32;
        let mut gy_s = 0.0f32;

        let gx_base = patch.gx.as_ptr();
        let gy_base = patch.gy.as_ptr();
        for ry in 0..9 {
            let (c0, c1, c8) = load_horiz9(base.add((ry + 1) * w));
            let dq0 = vsubq_f32(vfmaq_f32(vmulq_f32(p0, v_wy0), c0, v_wy1), v_qc);
            let dq1 = vsubq_f32(vfmaq_f32(vmulq_f32(p1, v_wy0), c1, v_wy1), v_qc);
            let dq8 = (wy0 * p8 + fy * c8) - qc;

            let off = ry * 9;
            let gx_ptr = gx_base.add(off);
            let gy_ptr = gy_base.add(off);
            acc_sum = vaddq_f32(acc_sum, vaddq_f32(dq0, dq1));
            acc_gx = vfmaq_f32(acc_gx, dq0, vld1q_f32(gx_ptr));
            acc_gx = vfmaq_f32(acc_gx, dq1, vld1q_f32(gx_ptr.add(4)));
            acc_gy = vfmaq_f32(acc_gy, dq0, vld1q_f32(gy_ptr));
            acc_gy = vfmaq_f32(acc_gy, dq1, vld1q_f32(gy_ptr.add(4)));

            sum_s += dq8;
            gx_s += dq8 * *gx_ptr.add(8);
            gy_s += dq8 * *gy_ptr.add(8);

            p0 = c0;
            p1 = c1;
            p8 = c8;
        }
        (
            vaddvq_f32(acc_sum) as f64 + sum_s as f64,
            vaddvq_f32(acc_gx) as f64 + gx_s as f64,
            vaddvq_f32(acc_gy) as f64 + gy_s as f64,
        )
    };
    let mean_dq = dq_sum / 81.0;
    let bx = (patch.p_gx - dq_gx) + mean_dq * patch.gx_sum;
    let by = (patch.p_gy - dq_gy) + mean_dq * patch.gy_sum;
    Some((bx, by))
}

#[inline]
fn eval_klt_step_9x9(
    img: &PyrLevel,
    qx: f64,
    qy: f64,
    patch: &RefPatch,
) -> Option<(f64, f64)> {
    #[cfg(target_arch = "aarch64")]
    {
        eval_klt_step_9x9_neon(img, qx, qy, patch)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        eval_klt_step_9x9_scalar(img, qx, qy, patch)
    }
}

/// Fused 9x9 ZNCC at level 0 against precomputed zero-mean reference patch — scalar fallback.
#[cfg(any(not(target_arch = "aarch64"), test))]
fn eval_klt_zncc_9x9_scalar(img: &PyrLevel, qx: f64, qy: f64, patch: &RefPatch) -> Option<f64> {
    if qx < 4.0 || qy < 4.0 || qx >= img.w as f64 - 5.0001 || qy >= img.h as f64 - 5.0001 {
        return None;
    }
    let qx0 = qx.floor() as usize;
    let qy0 = qy.floor() as usize;
    if qx0 < 4 || qy0 < 4 || qx0 + 5 >= img.w || qy0 + 5 >= img.h {
        return None;
    }
    let fx = (qx - qx0 as f64) as f32;
    let fy = (qy - qy0 as f64) as f32;
    let wx0 = 1.0 - fx;
    let wy0 = 1.0 - fy;
    let w = img.w;
    let cx = qx0 - 4;
    let qc = img.data[qy0 * w + qx0];

    let mut prev_h = [0.0f32; 9];
    let mut curr_h = [0.0f32; 9];
    let r0 = &img.data[(qy0 - 4) * w + cx..][..10];
    for c in 0..9 {
        prev_h[c] = wx0 * r0[c] + fx * r0[c + 1];
    }
    let mut dq_sum = 0.0f32;
    let mut dq2_sum = 0.0f32;
    let mut num = 0.0f32;
    for ry in 0..9 {
        let r = &img.data[(qy0 - 3 + ry) * w + cx..][..10];
        let zm_row = &patch.zm[ry * 9..][..9];
        for c in 0..9 {
            let h = wx0 * r[c] + fx * r[c + 1];
            curr_h[c] = h;
            let dq = (wy0 * prev_h[c] + fy * h) - qc;
            dq_sum += dq;
            dq2_sum += dq * dq;
            num += zm_row[c] * dq;
        }
        prev_h = curr_h;
    }
    let dq_sum64 = dq_sum as f64;
    let dq2 = (dq2_sum as f64 - dq_sum64 * dq_sum64 / 81.0).max(0.0);
    let denom = (patch.dp2 * dq2).sqrt();
    if denom < 1e-3 {
        None
    } else {
        Some(num as f64 / denom)
    }
}

#[cfg(target_arch = "aarch64")]
fn eval_klt_zncc_9x9_neon(img: &PyrLevel, qx: f64, qy: f64, patch: &RefPatch) -> Option<f64> {
    use std::arch::aarch64::*;
    if qx < 4.0 || qy < 4.0 || qx >= img.w as f64 - 5.0001 || qy >= img.h as f64 - 5.0001 {
        return None;
    }
    let qx0 = qx.floor() as usize;
    let qy0 = qy.floor() as usize;
    if qx0 < 4 || qy0 < 4 || qx0 + 5 >= img.w || qy0 + 5 >= img.h {
        return None;
    }
    let fx = (qx - qx0 as f64) as f32;
    let fy = (qy - qy0 as f64) as f32;
    let wx0 = 1.0 - fx;
    let wy0 = 1.0 - fy;
    let w = img.w;
    let cx = qx0 - 4;
    let qc = img.data[qy0 * w + qx0];

    let (dq_sum, dq2_sum, num) = unsafe {
        let v_wx0 = vdupq_n_f32(wx0);
        let v_wx1 = vdupq_n_f32(fx);
        let v_wy0 = vdupq_n_f32(wy0);
        let v_wy1 = vdupq_n_f32(fy);
        let v_qc = vdupq_n_f32(qc);

        let load_horiz9 = |row_ptr: *const f32| -> (float32x4_t, float32x4_t, f32) {
            let a0 = vld1q_f32(row_ptr);
            let b0 = vld1q_f32(row_ptr.add(1));
            let a1 = vld1q_f32(row_ptr.add(4));
            let b1 = vld1q_f32(row_ptr.add(5));
            let h0 = vfmaq_f32(vmulq_f32(a0, v_wx0), b0, v_wx1);
            let h1 = vfmaq_f32(vmulq_f32(a1, v_wx0), b1, v_wx1);
            let h8 = wx0 * *row_ptr.add(8) + fx * *row_ptr.add(9);
            (h0, h1, h8)
        };

        let base = img.data.as_ptr().add((qy0 - 4) * w + cx);
        let (mut p0, mut p1, mut p8) = load_horiz9(base);
        let mut acc_sum = vdupq_n_f32(0.0);
        let mut acc_sq = vdupq_n_f32(0.0);
        let mut acc_num = vdupq_n_f32(0.0);
        let mut sum_s = 0.0f32;
        let mut sq_s = 0.0f32;
        let mut num_s = 0.0f32;

        let zm_base = patch.zm.as_ptr();
        for ry in 0..9 {
            let (c0, c1, c8) = load_horiz9(base.add((ry + 1) * w));
            let dq0 = vsubq_f32(vfmaq_f32(vmulq_f32(p0, v_wy0), c0, v_wy1), v_qc);
            let dq1 = vsubq_f32(vfmaq_f32(vmulq_f32(p1, v_wy0), c1, v_wy1), v_qc);
            let dq8 = (wy0 * p8 + fy * c8) - qc;

            let zm_ptr = zm_base.add(ry * 9);
            acc_sum = vaddq_f32(acc_sum, vaddq_f32(dq0, dq1));
            acc_sq = vfmaq_f32(acc_sq, dq0, dq0);
            acc_sq = vfmaq_f32(acc_sq, dq1, dq1);
            acc_num = vfmaq_f32(acc_num, dq0, vld1q_f32(zm_ptr));
            acc_num = vfmaq_f32(acc_num, dq1, vld1q_f32(zm_ptr.add(4)));

            sum_s += dq8;
            sq_s += dq8 * dq8;
            num_s += dq8 * *zm_ptr.add(8);

            p0 = c0;
            p1 = c1;
            p8 = c8;
        }
        (
            vaddvq_f32(acc_sum) as f64 + sum_s as f64,
            vaddvq_f32(acc_sq) as f64 + sq_s as f64,
            vaddvq_f32(acc_num) as f64 + num_s as f64,
        )
    };
    let dq2 = (dq2_sum - dq_sum * dq_sum / 81.0).max(0.0);
    let denom = (patch.dp2 * dq2).sqrt();
    if denom < 1e-3 {
        None
    } else {
        Some(num / denom)
    }
}

#[inline]
fn eval_klt_zncc_9x9(img: &PyrLevel, qx: f64, qy: f64, patch: &RefPatch) -> Option<f64> {
    #[cfg(target_arch = "aarch64")]
    {
        eval_klt_zncc_9x9_neon(img, qx, qy, patch)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        eval_klt_zncc_9x9_scalar(img, qx, qy, patch)
    }
}

/// Track a single point from `prev` pyramid to `next` pyramid via inverse-compositional pyramidal KLT.
fn track_point_single(prev: &Pyramid, next: &Pyramid, pt: DVec2) -> Option<DVec2> {
    track_point_seeded(prev, next, pt, pt, PYR_LEVELS)
}

fn track_point_seeded(
    prev: &Pyramid,
    next: &Pyramid,
    pt: DVec2,
    seed: DVec2,
    levels: usize,
) -> Option<DVec2> {
    let n_levels = prev.levels.len().min(next.levels.len()).min(levels);
    let top_scale = (1u32 << (n_levels - 1)) as f64;
    let mut g = DVec2::new(seed.x / top_scale, seed.y / top_scale);

    for lvl in (0..n_levels).rev() {
        let p_img = &prev.levels[lvl];
        let n_img = &next.levels[lvl];
        let scale = (1u32 << lvl) as f64;
        let p = DVec2::new(pt.x / scale, pt.y / scale);
        let margin = (WIN_RADIUS as f64) + 2.0;
        if p.x < margin || p.y < margin || p.x >= p_img.w as f64 - margin || p.y >= p_img.h as f64 - margin {
            if lvl > 0 {
                g *= 2.0;
                continue;
            }
            return None;
        }

        // Precompute reference 9x9 zero-mean patch and gradients from a single 11x11 bilinear grid.
        let Some(patch) = build_ref_patch_11x11(p_img, p.x, p.y) else {
            if lvl > 0 {
                g *= 2.0;
                continue;
            }
            return None;
        };
        let det = patch.gxx * patch.gyy - patch.gxy * patch.gxy;
        if det < 1e-4 {
            if lvl > 0 {
                g *= 2.0;
                continue;
            }
            return None;
        }
        let inv_det = 1.0 / det;

        let mut q = g;
        let mut q_valid = true;
        for _ in 0..KLT_ITERS {
            if q.x < margin || q.y < margin || q.x >= n_img.w as f64 - margin || q.y >= n_img.h as f64 - margin {
                q_valid = false;
                break;
            }
            let Some((bx, by)) = eval_klt_step_9x9(n_img, q.x, q.y, &patch) else {
                q_valid = false;
                break;
            };
            let du = (patch.gyy * bx - patch.gxy * by) * inv_det;
            let dv = (-patch.gxy * bx + patch.gxx * by) * inv_det;
            q.x += du;
            q.y += dv;
            if du * du + dv * dv < 1e-4 {
                break;
            }
        }
        if !q_valid {
            if lvl > 0 {
                g *= 2.0;
                continue;
            }
            return None;
        }

        // Reject patches with poor normalized correlation at the finest level.
        if lvl == 0 {
            if q.x < margin || q.y < margin || q.x >= n_img.w as f64 - margin || q.y >= n_img.h as f64 - margin {
                return None;
            }
            let Some(zncc) = eval_klt_zncc_9x9(n_img, q.x, q.y, &patch) else {
                return None;
            };
            if zncc < 0.66 {
                return None;
            }
        }

        g = if lvl > 0 { q * 2.0 } else { q };
    }
    Some(g)
}

/// Forward-backward verified pyramidal KLT track step.
pub fn track_point_fb(prev: &Pyramid, next: &Pyramid, pt: DVec2, max_fb_err_px: f64) -> Option<DVec2> {
    let fwd = track_point_single(prev, next, pt)?;
    let back = track_point_single(next, prev, fwd)?;
    if back.distance(pt) <= max_fb_err_px {
        Some(fwd)
    } else {
        None
    }
}

// A blackout is missing data. Sub-intervals are linked only when the actual
// endpoint images agree. Never propagate a feature onto a skipped image.
const MAX_TRACK_DROPOUT: usize = 6;

fn has_signal(frame: &DecodedVideoFrame, level: &PyrLevel) -> bool {
    // Avoid another image pass for ordinary frames. On a nearly featureless
    // frame check for local corners rather than assuming low exposure means
    // a gap (including clients which do not supply a sharpness measurement).
    frame.sharpness > 1.0 || detect_shi_tomasi_grid(level, &[], 8, 6.0).len() >= 8
}

fn patch_similarity(a: &PyrLevel, b: &PyrLevel, p: DVec2, q: DVec2) -> Option<f64> {
    let (mut ax, mut bx, mut aa, mut ab, mut bb) = (0., 0., 0., 0., 0.);
    for y in -4..=4 {
        for x in -4..=4 {
            let a = a.sample_bilinear(p.x + x as f64, p.y + y as f64)?;
            let b = b.sample_bilinear(q.x + x as f64, q.y + y as f64)?;
            ax += a;
            bx += b;
            aa += a * a;
            ab += a * b;
            bb += b * b;
        }
    }
    let (va, vb) = (aa - ax * ax / 81., bb - bx * bx / 81.);
    // At least 1.5 gray levels of local contrast at both endpoints.
    (va > 182.25 && vb > 182.25).then(|| (ab - ax * bx / 81.) / (va * vb).sqrt())
}

fn gap_link(a: &Pyramid, b: &Pyramid, p: DVec2, delta: DVec2) -> Option<DVec2> {
    let mut best = None;
    let mut score = 0.0;
    let mut attempt = |shift: DVec2, levels: usize| -> Option<()> {
        let q = track_point_seeded(a, b, p, p + shift, levels)?;
        let back = track_point_seeded(b, a, q, q - shift, levels)?;
        let residual = back.distance(p);
        if residual > 1.0 {
            return None;
        }
        let detail = patch_similarity(&a.levels[0], &b.levels[0], p, q)?;
        if detail < 0.78 {
            return None;
        }
        let coarse = if a.levels.len() > 1 && b.levels.len() > 1 {
            patch_similarity(&a.levels[1], &b.levels[1], p * 0.5, q * 0.5)?
        } else {
            detail
        };
        if coarse < 0.66 {
            return None;
        }
        let merit = detail + 0.5 * coarse - 0.05 * residual;
        if merit > score {
            score = merit;
            best = Some(q);
        }
        Some(())
    };
    // Constant velocity is a search initializer only. The reverse search
    // starts with the inverse velocity, not the point to be verified.
    if delta.length_squared() > 1.0 {
        attempt(delta, 4);
    }
    attempt(DVec2::ZERO, PYR_LEVELS);
    best
}

fn track_gap(
    a: &Pyramid,
    b: &Pyramid,
    tracks: &[FeatureTrack],
    active: &[(usize, DVec2)],
    step: usize,
    workers: usize,
) -> Vec<Option<(usize, DVec2, f64)>> {
    if step > 1 + MAX_TRACK_DROPOUT
        || active.len() < 8
        || a.levels[0].w != b.levels[0].w
        || a.levels[0].h != b.levels[0].h
    {
        return Vec::new();
    }
    let motion = active
        .iter()
        .map(|&(id, p)| {
            let history = &tracks[id].obs;
            let &(i, q) = history.get(history.len().checked_sub(2)?)?;
            (i + 1 == history.last()?.0).then(|| p - q)
        })
        .collect::<Vec<_>>();
    let link = |i: usize| {
        let (id, p) = active[i];
        let delta = motion[i]
            .or_else(|| {
                // Newly detected points can share an initializer with a nearby
                // observed feature. Its correspondence is still tested afresh.
                let mut dist = 64f64.powi(2);
                let mut nearest = None;
                for (j, &(_, other)) in active.iter().enumerate() {
                    if motion[j].is_some() && other.distance_squared(p) < dist {
                        dist = other.distance_squared(p);
                        nearest = motion[j];
                    }
                }
                nearest
            })
            .unwrap_or(DVec2::ZERO);
        let q = gap_link(a, b, p, delta * step as f64)?;
        Some((id, q, p.distance(q)))
    };
    let mut found: Vec<_> = if workers > 1 && active.len() >= 64 {
        let chunk = active.len().div_ceil(workers);
        std::thread::scope(|s| {
            let jobs = (0..active.len())
                .step_by(chunk)
                .map(|start| {
                    s.spawn(move || {
                        (start..(start + chunk).min(active.len()))
                            .map(link)
                            .collect::<Vec<_>>()
                    })
                })
                .collect::<Vec<_>>();
            jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
        })
    } else {
        (0..active.len()).map(link).collect()
    };

    // Require a distributed group of mutually plausible tracks. An isolated
    // look-alike patch across a cut must not reconnect two unrelated scenes.
    let dim = a.levels[0].w.max(a.levels[0].h) as f64;
    let mut occupied = 0u16;
    let mut accepted = 0;
    let keep = found
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let &Some((_, q, _)) = m else { return false };
            let p = active[i].1;
            let mut support = 0;
            for (j, &candidate) in found.iter().enumerate() {
                let Some((_, r, _)) = candidate else { continue };
                if i == j {
                    continue;
                }
                let d = active[j].1;
                let baseline = d.distance(p);
                if baseline <= dim * 0.20 && (q - p).distance(r - d) <= 3.0 + 0.2 * baseline {
                    support += 1;
                    if support >= 2 {
                        let x = ((q.x * 4. / a.levels[0].w as f64) as usize).min(3);
                        let y = ((q.y * 4. / a.levels[0].h as f64) as usize).min(3);
                        occupied |= 1u16 << (4 * y + x);
                        accepted += 1;
                        return true;
                    }
                }
            }
            false
        })
        .collect::<Vec<_>>();
    if accepted < (active.len() / 12).clamp(8, 20) || occupied.count_ones() < 4 {
        return Vec::new();
    }
    for (m, good) in found.iter_mut().zip(keep) {
        if !good {
            *m = None
        }
    }
    found
}

/// One persistent 2D feature track observed across a sequence of video frames.
#[derive(Debug, Clone)]
pub struct FeatureTrack {
    pub id: usize,
    /// `(frame_idx, (u, v))` in working-resolution pixel coordinates.
    pub obs: Vec<(usize, DVec2)>,
    /// RGB sample at the track's birth frame (`0..=255`).
    pub color: [u8; 3],
}

/// Summary statistics of the 2D KLT tracking stage.
#[derive(Debug, Clone)]
pub struct TrackingSummary {
    pub tracks: Vec<FeatureTrack>,
    pub per_frame_tracked: Vec<usize>,
    pub per_frame_median_flow_px: Vec<f64>,
    pub keyframes: Vec<usize>,
    pub pyramids: Vec<Pyramid>,
}

/// Run dense pyramidal KLT feature tracking across all decoded frames and select parallax keyframes.
pub fn track_video_features(
    frames: &[DecodedVideoFrame],
    target_features: usize,
) -> TrackingSummary {
    track_with_spacing(frames, target_features, 28.)
}

pub(super) fn track_with_spacing(
    frames: &[DecodedVideoFrame],
    target_features: usize,
    spacing: f64,
) -> TrackingSummary {
    let n = frames.len();
    // Build all pyramids in parallel across threads.
    let threads = super::workers(8);
    let pyramids: Vec<Pyramid> = if threads > 1 && n >= 8 {
        let chunk = n.div_ceil(threads);
        std::thread::scope(|s| {
            let handles: Vec<_> = frames
                .chunks(chunk)
                .map(|sl| s.spawn(move || sl.iter().map(|f| build_pyramid(&f.gray)).collect::<Vec<_>>()))
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        })
    } else {
        frames.iter().map(|f| build_pyramid(&f.gray)).collect()
    };

    let mut result = follow(
        frames.iter().zip(&pyramids),
        target_features,
        spacing,
        threads,
    );
    result.pyramids = pyramids;
    result
}

/// Both the public in-memory tracker and the object stream use this loop.
/// Look ahead one usable frame to give the final keyframe the same test.
/// Frame indices include blank intervals. Skipping their texture must not
/// shorten an observed baseline or renumber later measurements.
pub(super) fn follow<F, P>(
    input: impl Iterator<Item = (F, P)>,
    target_features: usize,
    spacing: f64,
    threads: usize,
) -> TrackingSummary
where
    F: std::borrow::Borrow<DecodedVideoFrame>,
    P: std::borrow::Borrow<Pyramid>,
{
    let mut n = 0;
    let mut usable = input
        .enumerate()
        .filter(|(i, (f, p))| {
            n = *i + 1;
            has_signal(f.borrow(), &p.borrow().levels[0])
        })
        .peekable();
    let mut tracks: Vec<FeatureTrack> = Vec::new();
    let mut active: Vec<(usize, DVec2)> = Vec::new(); // (track_id, current_uv)
    let mut per_frame_tracked = Vec::new();
    let mut per_frame_median_flow_px = Vec::new();

    let sample_rgb = |f: &DecodedVideoFrame, p: DVec2| -> [u8; 3] {
        let x = (p.x.round() as i32).clamp(0, f.width as i32 - 1) as u32;
        let y = (p.y.round() as i32).clamp(0, f.height as i32 - 1) as u32;
        f.rgb.get_pixel(x, y).0
    };

    let Some((first, (head, mut prior))) = usable.next() else {
        return TrackingSummary {
            tracks,
            per_frame_tracked: vec![0; n],
            per_frame_median_flow_px: vec![0.; n],
            keyframes: Vec::new(),
            pyramids: Vec::new(),
        };
    };
    let first_frame = head.borrow();
    per_frame_tracked.resize(first + 1, 0);
    let min_dist = (first_frame.width.min(first_frame.height) as f64 / spacing).clamp(8.0, 18.0);
    let init_pts =
        detect_shi_tomasi_grid(&prior.borrow().levels[0], &[], target_features, min_dist);
    for p in init_pts {
        let id = tracks.len();
        tracks.push(FeatureTrack {
            id,
            obs: vec![(first, p)],
            color: sample_rgb(first_frame, p),
        });
        active.push((id, p));
    }
    per_frame_tracked[first] = active.len();

    // Keyframe selection state.
    let mut keyframes: Vec<usize> = vec![first];
    let mut kf_anchor_pos: Vec<(usize, DVec2)> = active.clone();
    let kf_disp_thresh =
        (first_frame.width.min(first_frame.height) as f64 * 0.085).clamp(14.0, 32.0);

    let mut previous = first;
    while let Some((fi, (frame, current))) = usable.next() {
        per_frame_tracked.resize(fi + 1, 0);
        per_frame_median_flow_px.resize(fi + 1, 0.);

        let gap = fi - previous > 1;
        let prev_pyr = prior.borrow();
        let curr_pyr = current.borrow();
        let mut next_active = Vec::with_capacity(active.len());
        let mut step_flows = Vec::with_capacity(active.len());

        // Track active features in parallel chunks for fast multi-core execution.
        let tracked_batch: Vec<Option<(usize, DVec2, f64)>> = if gap {
            track_gap(prev_pyr, curr_pyr, &tracks, &active, fi - previous, threads)
        } else if threads > 1 && active.len() >= 64 {
            let chunk = active.len().div_ceil(threads);
            std::thread::scope(|s| {
                let handles: Vec<_> = active
                    .chunks(chunk)
                    .map(|sl| {
                        s.spawn(move || {
                            sl.iter()
                                .map(|&(tid, p)| {
                                    track_point_fb(prev_pyr, curr_pyr, p, 1.8)
                                        .map(|q| (tid, q, q.distance(p)))
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
            })
        } else {
            active
                .iter()
                .map(|&(tid, p)| {
                    track_point_fb(prev_pyr, curr_pyr, p, 1.8).map(|q| (tid, q, q.distance(p)))
                })
                .collect()
        };

        for item in tracked_batch.into_iter().flatten() {
            let (tid, q, flow) = item;
            tracks[tid].obs.push((fi, q));
            next_active.push((tid, q));
            step_flows.push(flow);
        }

        per_frame_tracked[fi] = next_active.len();
        if !step_flows.is_empty() {
            step_flows.sort_by(f64::total_cmp);
            per_frame_median_flow_px[fi] = step_flows[step_flows.len() / 2];
        }

        // Check displacement relative to last keyframe anchor to pick crisp parallax keyframes.
        let mut kf_disps = Vec::new();
        // Map active by track_id (linear scan avoided via direct lookup on tracks[tid].obs.last()).
        for &(tid, anchor_uv) in &kf_anchor_pos {
            if let Some(&(last_f, last_uv)) = tracks[tid].obs.last() {
                if last_f == fi {
                    kf_disps.push(last_uv.distance(anchor_uv));
                }
            }
        }
        let median_kf_disp = if !kf_disps.is_empty() {
            kf_disps.sort_by(f64::total_cmp);
            kf_disps[kf_disps.len() / 2]
        } else {
            kf_disp_thresh + 1.0
        };
        let survived_ratio = if kf_anchor_pos.is_empty() {
            0.0
        } else {
            kf_disps.len() as f64 / kf_anchor_pos.len() as f64
        };
        if gap && !step_flows.is_empty() && keyframes.last() != Some(&previous) {
            keyframes.push(previous);
        }
        let is_last = usable.peek().is_none();
        let need_kf = gap
            || median_kf_disp >= kf_disp_thresh
            || survived_ratio < 0.45
            || (is_last && *keyframes.last().unwrap() != fi && median_kf_disp >= 4.0);

        // Replenish features when count drops or on keyframes.
        if need_kf || next_active.len() < (target_features * 3) / 4 {
            let existing_uvs: Vec<DVec2> = next_active.iter().map(|&(_, p)| p).collect();
            let fresh = detect_shi_tomasi_grid(
                &curr_pyr.levels[0],
                &existing_uvs,
                target_features,
                min_dist,
            );
            for p in fresh {
                let id = tracks.len();
                tracks.push(FeatureTrack {
                    id,
                    obs: vec![(fi, p)],
                    color: sample_rgb(frame.borrow(), p),
                });
                next_active.push((id, p));
            }
        }

        if need_kf {
            keyframes.push(fi);
            kf_anchor_pos = next_active.clone();
        }
        active = next_active;
        previous = fi;
        prior = current;
    }
    per_frame_tracked.resize(n, 0);
    per_frame_median_flow_px.resize(n, 0.);

    TrackingSummary {
        tracks,
        per_frame_tracked,
        per_frame_median_flow_px,
        keyframes,
        pyramids: Vec::new(),
    }
}

#[cfg(test)]
mod gap_tests {
    use super::*;
    use image::RgbImage;

    // Synthetic planar motion with a controlled missing interval. The second
    // scene can be a different exposure of the same texture or a clean cut.
    fn sample(i: usize, drop: usize, change_scene: bool) -> DecodedVideoFrame {
        let (width, height) = (240, 180);
        let blank = (6..6 + drop).contains(&i);
        let after = i >= 6 + drop;
        let rgb = RgbImage::from_fn(width, height, |x, y| {
            let a = (x + 256 - 3 * i as u32) / 3;
            let b = (y + i as u32) / 3;
            let mut hash = a.wrapping_mul(0x9e3779b9) ^ b.wrapping_mul(0x85ebca6b);
            if after && change_scene {
                hash ^= 0xd12b71af;
            }
            hash = hash.wrapping_mul(0x51f2b85b);
            let t = (hash >> 24) as u8;
            let gray = if blank {
                126
            } else if after {
                52 + t / 2
            } else {
                12 + (t as u16 * 3 / 4) as u8
            };
            image::Rgb([gray; 3])
        });
        let (gray, sharpness) = super::super::decode::rgb_to_gray_and_sharpness(&rgb);
        DecodedVideoFrame {
            index: i,
            time_ms: 80 * i as u64,
            width,
            height,
            rgb,
            gray,
            sharpness,
        }
    }

    #[test]
    fn streamed_pyramids_match_retained_tracking_including_empty_ends() {
        use std::sync::Arc;
        for span in [0..0, 6..10, 0..17] {
            let frames = span.map(|i| sample(i, 4, false)).collect::<Vec<_>>();
            let retained = track_with_spacing(&frames, 125, 40.);
            let streamed = follow(
                frames.iter().cloned().map(|f| {
                    let p = build_pyramid(&f.gray);
                    (Arc::new(f), p)
                }),
                125,
                40.,
                1,
            );
            assert!(streamed.pyramids.is_empty());
            assert_eq!(retained.pyramids.len(), frames.len());
            assert_eq!(streamed.keyframes, retained.keyframes);
            assert_eq!(streamed.per_frame_tracked, retained.per_frame_tracked);
            assert_eq!(
                streamed.per_frame_median_flow_px,
                retained.per_frame_median_flow_px
            );
            assert_eq!(streamed.tracks.len(), retained.tracks.len());
            for (a, b) in streamed.tracks.iter().zip(retained.tracks) {
                assert_eq!(a.obs, b.obs);
                assert_eq!(a.id, b.id);
                assert_eq!(a.color, b.color);
            }
        }
    }

    #[test]
    fn bridges_short_drops_across_contrast_change_without_inventing_positions() {
        for missing in [1usize, 4, 6] {
            let frames = (0..12 + missing)
                .map(|i| sample(i, missing, false))
                .collect::<Vec<_>>();
            let summary = track_video_features(&frames, 220);
            let mut strong = 0;
            let mut bad = 0;
            for (id, t) in summary.tracks.iter().enumerate() {
                assert_eq!(id, t.id);
                assert!(t.obs.iter().all(|(f, _)| !(6..6 + missing).contains(f)));
                for pair in t.obs.windows(2) {
                    let (a, p) = pair[0];
                    let (b, q) = pair[1];
                    assert!(a < b);
                    if b == a + 1 {
                        continue;
                    }
                    assert_eq!((a, b), (5, 6 + missing));
                    let error = (q - p).distance(DVec2::new(3., -1.) * (b - a) as f64);
                    strong += 1;
                    bad += usize::from(error > 0.75);
                }
            }
            assert!(strong >= 24, "gap {missing} found {strong} matches");
            assert_eq!(bad, 0, "gap {missing} yielded {bad}/{strong} bad matches");
            for i in 6..6 + missing {
                assert_eq!(summary.per_frame_tracked[i], 0);
                assert!(!summary.keyframes.contains(&i));
            }
            assert!(summary.keyframes.contains(&5) && summary.keyframes.contains(&(6 + missing)));
        }
    }

    #[test]
    fn unrelated_cut_and_long_dropout_remain_disjoint() {
        for (missing, cut) in [(4, true), (7, false)] {
            let frames = (0..12 + missing)
                .map(|i| sample(i, missing, cut))
                .collect::<Vec<_>>();
            let summary = track_video_features(&frames, 220);
            assert!(summary
                .tracks
                .iter()
                .all(|t| t.obs.last().unwrap().0 < 6 || t.obs.first().unwrap().0 >= 6 + missing));
            assert!(summary.per_frame_tracked[7 + missing] > 8);
        }
    }

    #[test]
    fn leading_trailing_or_all_blank_frames_are_never_keyframes() {
        let blank = sample(6, 4, false);
        let all = track_video_features(&[blank.clone(), blank.clone()], 160);
        assert!(all.tracks.is_empty() && all.keyframes.is_empty());
        let summary = track_video_features(
            &[
                blank.clone(),
                sample(1, 4, false),
                sample(2, 4, false),
                blank,
            ],
            160,
        );
        assert_eq!(summary.keyframes[0], 1);
        assert!(summary.keyframes.iter().all(|i| *i == 1 || *i == 2));
    }

    #[test]
    fn klt_neon_scalar_and_f64_reference_match_tightly() {
        let f0 = sample(0, 0, false);
        let f1 = sample(1, 0, false);
        let p0 = build_pyramid(&f0.gray);
        let p1 = build_pyramid(&f1.gray);

        // Verify 2x2 downsample NEON vs scalar bit-exactness.
        let prev = &p0.levels[0];
        let ds_scalar = downsample_2x2_scalar(prev, prev.w / 2, prev.h / 2);
        assert_eq!(ds_scalar, p0.levels[1].data);

        // Compare 11x11 ref patch, 9x9 KLT step, and 9x9 ZNCC against exact f64 sample_grad/sample_bilinear.
        let img0 = &p0.levels[0];
        let img1 = &p1.levels[0];
        let test_pts = [
            (47.35_f64, 52.72_f64, 50.11_f64, 51.89_f64),
            (120.6_f64, 91.25_f64, 123.4_f64, 90.3_f64),
            (189.9_f64, 134.1_f64, 192.2_f64, 133.5_f64),
        ];
        for (px, py, qx, qy) in test_pts {
            let ref_sc = build_ref_patch_11x11_scalar(img0, px, py).expect("scalar ref");
            let ref_act = build_ref_patch_11x11(img0, px, py).expect("active ref");
            for i in 0..81 {
                assert!((ref_sc.zm[i] - ref_act.zm[i]).abs() < 1e-4);
                assert!((ref_sc.gx[i] - ref_act.gx[i]).abs() < 1e-4);
                assert!((ref_sc.gy[i] - ref_act.gy[i]).abs() < 1e-4);
            }

            // Reference f64 computation via PyrLevel::sample_grad + sample_bilinear.
            let mut pv = [0.0f64; 81];
            let mut pgx = [0.0f64; 81];
            let mut pgy = [0.0f64; 81];
            let mut mp = 0.0f64;
            let mut k = 0;
            for dy in -4..=4 {
                for dx in -4..=4 {
                    let (v, ix, iy) = img0.sample_grad(px + dx as f64, py + dy as f64).unwrap();
                    pv[k] = v;
                    pgx[k] = ix;
                    pgy[k] = iy;
                    mp += v;
                    k += 1;
                }
            }
            mp /= 81.0;
            let mut qv = [0.0f64; 81];
            let mut mq = 0.0f64;
            let mut kk = 0;
            for dy in -4..=4 {
                for dx in -4..=4 {
                    let v = img1.sample_bilinear(qx + dx as f64, qy + dy as f64).unwrap();
                    qv[kk] = v;
                    mq += v;
                    kk += 1;
                }
            }
            mq /= 81.0;
            let (mut bx64, mut by64, mut num64, mut dp2, mut dq2) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for i in 0..81 {
                let a = pv[i] - mp;
                let b = qv[i] - mq;
                bx64 += (a - b) * pgx[i];
                by64 += (a - b) * pgy[i];
                num64 += a * b;
                dp2 += a * a;
                dq2 += b * b;
            }
            let zncc64 = num64 / (dp2 * dq2).sqrt();

            let (bx_sc, by_sc) = eval_klt_step_9x9_scalar(img1, qx, qy, &ref_sc).unwrap();
            let (bx_act, by_act) = eval_klt_step_9x9(img1, qx, qy, &ref_act).unwrap();
            let bx_tol = 1e-5 * bx64.abs().max(1.0);
            let by_tol = 1e-5 * by64.abs().max(1.0);
            assert!((bx_sc - bx_act).abs() <= bx_tol, "bx sc={bx_sc} act={bx_act}");
            assert!((by_sc - by_act).abs() <= by_tol, "by sc={by_sc} act={by_act}");
            assert!((bx_act - bx64).abs() <= bx_tol, "bx act={bx_act} f64={bx64}");
            assert!((by_act - by64).abs() <= by_tol, "by act={by_act} f64={by64}");

            let z_sc = eval_klt_zncc_9x9_scalar(img1, qx, qy, &ref_sc).unwrap();
            let z_act = eval_klt_zncc_9x9(img1, qx, qy, &ref_act).unwrap();
            assert!((z_sc - z_act).abs() < 1e-5, "zncc sc={z_sc} act={z_act}");
            assert!((z_act - zncc64).abs() < 1e-4, "zncc act={z_act} f64={zncc64}");
        }

        // Verify tracked planar shift (+3, -1) with < 0.05 px accuracy.
        let corners = detect_shi_tomasi_grid(&p0.levels[0], &[], 40, 14.0);
        assert!(corners.len() >= 20);
        let mut good = 0usize;
        for c in &corners {
            if let Some(q) = track_point_fb(&p0, &p1, *c, 1.0) {
                let err = (q - *c).distance(DVec2::new(3.0, -1.0));
                if err < 0.05 {
                    good += 1;
                }
            }
        }
        assert!(good >= 15, "expected >=15 tight subpixel tracks, got {good}");
    }
}
