/// Cascadic multigrid solver for positive-weight anisotropic Laplace
/// `div(diag(wx, wy) grad u) = 0` on `solve` cells given Dirichlet `fixed`
/// rim values, finishing with pure Gauss-Seidel sweeps to uphold the strict
/// discrete maximum principle (no overshoot or ringing).
pub(super) fn solve(
    w: usize,
    h: usize,
    fixed: &[bool],
    solve: &[bool],
    wx: &[f32],
    wy: &[f32],
    vals: &mut [[f32; 3]],
) {
    struct Level {
        w: usize,
        h: usize,
        fixed: Vec<bool>,
        solve: Vec<bool>,
        wx: Vec<f32>,
        wy: Vec<f32>,
        vals: Vec<[f32; 3]>,
    }

    let mut levels = Vec::new();
    let mut cur_w = w;
    let mut cur_h = h;
    let mut cur_fixed = fixed.to_vec();
    let mut cur_solve = solve.to_vec();
    let mut cur_wx = wx.to_vec();
    let mut cur_wy = wy.to_vec();
    let mut cur_vals = vals.to_vec();

    while cur_w.max(cur_h) > 8 && cur_w >= 4 && cur_h >= 4 {
        let nw = cur_w.div_ceil(2);
        let nh = cur_h.div_ceil(2);
        let mut nf = vec![false; nw * nh];
        let mut ns = vec![false; nw * nh];
        let mut nwx = vec![1.0f32; nw * nh];
        let mut nwy = vec![1.0f32; nw * nh];
        let mut nv = vec![[0.0f32; 3]; nw * nh];
        for cy in 0..nh {
            for cx in 0..nw {
                let mut fsum = [0.0f32; 3];
                let mut fcnt = 0u32;
                let mut any_solve = false;
                let mut wx_sum = 0.0f32;
                let mut wy_sum = 0.0f32;
                let mut w_cnt = 0u32;
                for dy in 0..2 {
                    let y = cy * 2 + dy;
                    if y >= cur_h {
                        continue;
                    }
                    for dx in 0..2 {
                        let x = cx * 2 + dx;
                        if x >= cur_w {
                            continue;
                        }
                        let i = y * cur_w + x;
                        if cur_fixed[i] {
                            fcnt += 1;
                            for k in 0..3 {
                                fsum[k] += cur_vals[i][k];
                            }
                            wx_sum += cur_wx[i];
                            wy_sum += cur_wy[i];
                            w_cnt += 1;
                        } else if cur_solve[i] {
                            any_solve = true;
                            wx_sum += cur_wx[i];
                            wy_sum += cur_wy[i];
                            w_cnt += 1;
                        }
                    }
                }
                let ci = cy * nw + cx;
                if w_cnt > 0 {
                    let inv = 1.0 / w_cnt as f32;
                    nwx[ci] = wx_sum * inv;
                    nwy[ci] = wy_sum * inv;
                }
                if fcnt > 0 {
                    nf[ci] = true;
                    let inv = 1.0 / fcnt as f32;
                    nv[ci] = [fsum[0] * inv, fsum[1] * inv, fsum[2] * inv];
                } else if any_solve {
                    ns[ci] = true;
                }
            }
        }
        levels.push(Level {
            w: cur_w,
            h: cur_h,
            fixed: cur_fixed,
            solve: cur_solve,
            wx: cur_wx,
            wy: cur_wy,
            vals: cur_vals,
        });
        cur_w = nw;
        cur_h = nh;
        cur_fixed = nf;
        cur_solve = ns;
        cur_wx = nwx;
        cur_wy = nwy;
        cur_vals = nv;
    }

    let mut mean = [0.0f32; 3];
    let mut mcnt = 0u32;
    for i in 0..cur_w * cur_h {
        if cur_fixed[i] {
            mcnt += 1;
            for k in 0..3 {
                mean[k] += cur_vals[i][k];
            }
        }
    }
    if mcnt > 0 {
        let inv = 1.0 / mcnt as f32;
        for k in 0..3 {
            mean[k] *= inv;
        }
    }
    for i in 0..cur_w * cur_h {
        if cur_solve[i] {
            cur_vals[i] = mean;
        }
    }

    let relax_rb = |lw: usize,
                    lh: usize,
                    lfixed: &[bool],
                    lsolve: &[bool],
                    lwx: &[f32],
                    lwy: &[f32],
                    lvals: &mut [[f32; 3]],
                    iters: usize,
                    omega: f32| {
        for _ in 0..iters {
            for parity in 0..2 {
                for y in 0..lh {
                    let row = y * lw;
                    let mut x = (y + parity) & 1;
                    while x < lw {
                        let i = row + x;
                        if lsolve[i] {
                            let wxi = lwx[i];
                            let wyi = lwy[i];
                            let mut s0 = 0.0f32;
                            let mut s1 = 0.0f32;
                            let mut s2 = 0.0f32;
                            let mut wsum = 0.0f32;
                            if x > 0 && (lfixed[i - 1] || lsolve[i - 1]) {
                                let wt = 0.5 * (wxi + lwx[i - 1]);
                                let c = lvals[i - 1];
                                s0 += c[0] * wt;
                                s1 += c[1] * wt;
                                s2 += c[2] * wt;
                                wsum += wt;
                            }
                            if x + 1 < lw && (lfixed[i + 1] || lsolve[i + 1]) {
                                let wt = 0.5 * (wxi + lwx[i + 1]);
                                let c = lvals[i + 1];
                                s0 += c[0] * wt;
                                s1 += c[1] * wt;
                                s2 += c[2] * wt;
                                wsum += wt;
                            }
                            if y > 0 && (lfixed[i - lw] || lsolve[i - lw]) {
                                let wt = 0.5 * (wyi + lwy[i - lw]);
                                let c = lvals[i - lw];
                                s0 += c[0] * wt;
                                s1 += c[1] * wt;
                                s2 += c[2] * wt;
                                wsum += wt;
                            }
                            if y + 1 < lh && (lfixed[i + lw] || lsolve[i + lw]) {
                                let wt = 0.5 * (wyi + lwy[i + lw]);
                                let c = lvals[i + lw];
                                s0 += c[0] * wt;
                                s1 += c[1] * wt;
                                s2 += c[2] * wt;
                                wsum += wt;
                            }
                            if wsum > 0.0 {
                                let inv = 1.0 / wsum;
                                let old = lvals[i];
                                lvals[i] = [
                                    old[0] + omega * (s0 * inv - old[0]),
                                    old[1] + omega * (s1 * inv - old[1]),
                                    old[2] + omega * (s2 * inv - old[2]),
                                ];
                            }
                        }
                        x += 2;
                    }
                }
            }
        }
    };

    relax_rb(
        cur_w,
        cur_h,
        &cur_fixed,
        &cur_solve,
        &cur_wx,
        &cur_wy,
        &mut cur_vals,
        36,
        1.55,
    );
    relax_rb(
        cur_w,
        cur_h,
        &cur_fixed,
        &cur_solve,
        &cur_wx,
        &cur_wy,
        &mut cur_vals,
        6,
        1.0,
    );

    while let Some(mut fine) = levels.pop() {
        for y in 0..fine.h {
            let fy = (y as f32 + 0.5) * 0.5 - 0.5;
            let y0 = fy.floor().max(0.0) as usize;
            let y1 = (y0 + 1).min(cur_h - 1);
            let ty = (fy - y0 as f32).clamp(0.0, 1.0);
            for x in 0..fine.w {
                let i = y * fine.w + x;
                if !fine.solve[i] {
                    continue;
                }
                let fx = (x as f32 + 0.5) * 0.5 - 0.5;
                let x0 = fx.floor().max(0.0) as usize;
                let x1 = (x0 + 1).min(cur_w - 1);
                let tx = (fx - x0 as f32).clamp(0.0, 1.0);
                let coords = [
                    (y0 * cur_w + x0, (1.0 - tx) * (1.0 - ty)),
                    (y0 * cur_w + x1, tx * (1.0 - ty)),
                    (y1 * cur_w + x0, (1.0 - tx) * ty),
                    (y1 * cur_w + x1, tx * ty),
                ];
                let mut sum = [0.0f32; 3];
                let mut wsum = 0.0f32;
                for (ci, wt) in coords {
                    if cur_fixed[ci] || cur_solve[ci] {
                        wsum += wt;
                        for k in 0..3 {
                            sum[k] += cur_vals[ci][k] * wt;
                        }
                    }
                }
                if wsum > 1e-6 {
                    let inv = 1.0 / wsum;
                    fine.vals[i] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                } else {
                    fine.vals[i] = mean;
                }
            }
        }
        let is_finest = levels.is_empty();
        relax_rb(
            fine.w,
            fine.h,
            &fine.fixed,
            &fine.solve,
            &fine.wx,
            &fine.wy,
            &mut fine.vals,
            if is_finest { 28 } else { 18 },
            1.65,
        );
        if is_finest {
            relax_rb(
                fine.w,
                fine.h,
                &fine.fixed,
                &fine.solve,
                &fine.wx,
                &fine.wy,
                &mut fine.vals,
                6,
                1.0,
            );
        }
        cur_w = fine.w;
        cur_h = fine.h;
        cur_fixed = fine.fixed;
        cur_solve = fine.solve;
        cur_vals = fine.vals;
    }

    vals.copy_from_slice(&cur_vals);
}
