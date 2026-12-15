use super::{accum, eval_p, solve_lin};
fn fit_plane(pts: &[(f64, f64, f64)], fallback: [f64; 3]) -> [f64; 3] {
    if pts.len() < 8 {
        return fallback;
    }
    let (mut a, mut b) = ([[0.0f64; 3]; 3], [0.0f64; 3]);
    for &(px, py, zv) in pts {
        accum(&mut a, &mut b, [px, py, 1.0], zv);
    }
    solve_lin::<3>(a, b)
}

/// Residual-splitting K=3 fallback fit (kept for completeness when gradient patches are sparse).
fn fit_piecewise_3_residual(
    pts: &[(f64, f64, f64)],
    p0: [f64; 3],
) -> ([[f64; 3]; 3], [usize; 3], f64) {
    let (pos, neg): (Vec<_>, Vec<_>) = pts
        .iter()
        .copied()
        .partition(|&(px, py, zv)| zv >= eval_p(&p0, px, py));
    let mut planes = [fit_plane(&pos, p0), fit_plane(&neg, p0), p0];
    let mut cnt = [0usize; 3];
    for step in 0..8 {
        let k_act = if step < 3 { 2 } else { 3 };
        if step == 3 {
            let (mut sse, mut bkt) = ([0.0f64; 2], [Vec::new(), Vec::new()]);
            for &(px, py, zv) in pts {
                let (e0, e1) = (
                    zv - eval_p(&planes[0], px, py),
                    zv - eval_p(&planes[1], px, py),
                );
                let (c, e) = if e0.abs() <= e1.abs() {
                    (0, e0)
                } else {
                    (1, e1)
                };
                sse[c] += e * e;
                bkt[c].push((px, py, zv, e));
            }
            let worst = usize::from(sse[1] > sse[0]);
            let (sa, sb): (Vec<_>, Vec<_>) = bkt[worst].iter().copied().partition(|t| t.3 >= 0.0);
            planes[worst] = fit_plane(
                &sa.iter().map(|t| (t.0, t.1, t.2)).collect::<Vec<_>>(),
                planes[worst],
            );
            planes[2] = fit_plane(&sb.iter().map(|t| (t.0, t.1, t.2)).collect::<Vec<_>>(), p0);
        }
        let (mut aa, mut bb) = ([[[0.0f64; 3]; 3]; 3], [[0.0f64; 3]; 3]);
        cnt = [0; 3];
        for &(px, py, zv) in pts {
            let best = (0..k_act)
                .min_by(|&a, &b| {
                    (zv - eval_p(&planes[a], px, py))
                        .abs()
                        .total_cmp(&(zv - eval_p(&planes[b], px, py)).abs())
                })
                .unwrap_or(0);
            accum(&mut aa[best], &mut bb[best], [px, py, 1.0], zv);
            cnt[best] += 1;
        }
        for c in 0..k_act {
            if cnt[c] >= 10 {
                planes[c] = solve_lin::<3>(aa[c], bb[c]);
            }
        }
    }
    let sspw = pts
        .iter()
        .map(|&(px, py, zv)| {
            (0..3)
                .map(|c| (zv - eval_p(&planes[c], px, py)).abs())
                .fold(f64::INFINITY, f64::min)
                .powi(2)
        })
        .sum();
    (planes, cnt, sspw)
}

/// Deterministic isotropic local-gradient clustered K=3 piecewise-planar fit.
/// Segments genuine planar faces by surface normal `(∂z/∂x, ∂z/∂y)` instead of depth-slice terraces.
pub(super) fn fit_piecewise_3_gradient(
    grid_z: &[f32],
    g: usize,
    pts: &[(f64, f64, f64)],
    aspect: f64,
    p0: [f64; 3],
) -> ([[f64; 3]; 3], [usize; 3], f64) {
    let fallback = fit_piecewise_3_residual(pts, p0);
    let dx = 1.0 / (g - 1) as f64;
    let dy = aspect / (g - 1) as f64;
    let mut grads: Vec<(f64, f64, f64, f64, f64)> = Vec::with_capacity(g * g / 2);
    for gy in 2..g - 2 {
        let py = (0.5 - gy as f64 / (g - 1) as f64) * aspect;
        for gx in 2..g - 2 {
            let zc = grid_z[gy * g + gx];
            if !zc.is_finite() {
                continue;
            }
            let (mut a, mut b, mut n) = ([[0.0f64; 3]; 3], [0.0f64; 3], 0usize);
            for oy in -2i32..=2 {
                let row = (gy as i32 + oy) as usize * g;
                let ly = -(oy as f64) * dy;
                for ox in -2i32..=2 {
                    let v = grid_z[row + (gx as i32 + ox) as usize];
                    if v.is_finite() {
                        accum(&mut a, &mut b, [ox as f64 * dx, ly, 1.0], v as f64);
                        n += 1;
                    }
                }
            }
            if n < 18 {
                continue;
            }
            let lp = solve_lin::<3>(a, b);
            let mut ss = 0.0f64;
            for oy in -2i32..=2 {
                let row = (gy as i32 + oy) as usize * g;
                let ly = -(oy as f64) * dy;
                for ox in -2i32..=2 {
                    let v = grid_z[row + (gx as i32 + ox) as usize];
                    if v.is_finite() {
                        ss += (v as f64 - (lp[0] * (ox as f64 * dx) + lp[1] * ly + lp[2])).powi(2);
                    }
                }
            }
            if (ss / n as f64).sqrt() < 0.042 {
                let px = gx as f64 / (g - 1) as f64 - 0.5;
                grads.push((lp[0], lp[1], px, py, zc as f64));
            }
        }
    }
    if grads.len() < 36 {
        return fallback;
    }

    // Density-weighted deterministic K=3 seeding in 2D gradient space (avoids edge outliers)
    let stride0 = (grads.len() / 120).max(1);
    let (mut best0, mut best_c) = (0usize, 0usize);
    for (i, &(g0x, g0y, ..)) in grads.iter().enumerate().step_by(stride0) {
        let c = grads
            .iter()
            .filter(|&&(x, y, ..)| (x - g0x).hypot(y - g0y) < 0.38)
            .count();
        if c > best_c {
            best_c = c;
            best0 = i;
        }
    }
    let mut centers = [[grads[best0].0, grads[best0].1]; 3];
    let stride1 = (grads.len() / 150).max(1);
    for k in 1..3 {
        let (mut bi, mut bs) = (0usize, -1.0f64);
        for (i, &(gx, gy, ..)) in grads.iter().enumerate().step_by(stride1) {
            let min_d = (0..k)
                .map(|c| (gx - centers[c][0]).hypot(gy - centers[c][1]))
                .fold(f64::INFINITY, f64::min);
            if min_d < 0.35 {
                continue;
            }
            let dens = grads
                .iter()
                .filter(|&&(x, y, ..)| (x - gx).hypot(y - gy) < 0.38)
                .count() as f64;
            let score = dens * min_d.min(3.5);
            if score > bs {
                bs = score;
                bi = i;
            }
        }
        if bs > 0.0 {
            centers[k] = [grads[bi].0, grads[bi].1];
        }
    }
    for _ in 0..10 {
        let (mut sx, mut sy, mut cnt) = ([0.0; 3], [0.0; 3], [0usize; 3]);
        for &(gx, gy, ..) in &grads {
            let c = (0..3)
                .min_by(|&a, &b| {
                    (gx - centers[a][0])
                        .hypot(gy - centers[a][1])
                        .total_cmp(&(gx - centers[b][0]).hypot(gy - centers[b][1]))
                })
                .unwrap_or(0);
            sx[c] += gx;
            sy[c] += gy;
            cnt[c] += 1;
        }
        for c in 0..3 {
            if cnt[c] >= 8 {
                centers[c] = [sx[c] / cnt[c] as f64, sy[c] / cnt[c] as f64];
            }
        }
    }

    let mut planes = [p0; 3];
    for c in 0..3 {
        let cl: Vec<_> = grads
            .iter()
            .filter(|&&(gx, gy, ..)| {
                let best = (0..3)
                    .min_by(|&a, &b| {
                        (gx - centers[a][0])
                            .hypot(gy - centers[a][1])
                            .total_cmp(&(gx - centers[b][0]).hypot(gy - centers[b][1]))
                    })
                    .unwrap_or(0);
                best == c
            })
            .map(|&(_, _, px, py, z)| (px, py, z))
            .collect();
        if cl.len() >= 8 {
            planes[c] = fit_plane(&cl, p0);
        }
    }

    let mut cnt = [0usize; 3];
    for _ in 0..8 {
        let (mut aa, mut bb) = ([[[0.0f64; 3]; 3]; 3], [[0.0f64; 3]; 3]);
        cnt = [0; 3];
        for &(px, py, zv) in pts {
            let best = (0..3)
                .min_by(|&a, &b| {
                    (zv - eval_p(&planes[a], px, py))
                        .abs()
                        .total_cmp(&(zv - eval_p(&planes[b], px, py)).abs())
                })
                .unwrap_or(0);
            accum(&mut aa[best], &mut bb[best], [px, py, 1.0], zv);
            cnt[best] += 1;
        }
        for c in 0..3 {
            if cnt[c] >= 12 {
                planes[c] = solve_lin::<3>(aa[c], bb[c]);
            }
        }
    }
    let sspw: f64 = pts
        .iter()
        .map(|&(px, py, zv)| {
            (0..3)
                .map(|c| (zv - eval_p(&planes[c], px, py)).abs())
                .fold(f64::INFINITY, f64::min)
                .powi(2)
        })
        .sum();
    if sspw <= fallback.2 * 1.02 {
        (planes, cnt, sspw)
    } else {
        fallback
    }
}

/// A third cluster can split the noise on a single face. Require the two
/// populations to be interleaved in the image. Real steps can have the
/// same gradients but occupy separate regions.
pub(super) fn interleaved_pair(
    planes: &[[f64; 3]; 3],
    pts: &[(f64, f64, f64)],
    aspect: f64,
) -> Option<([[f64; 3]; 3], [usize; 3])> {
    for (i, j, k) in [(0, 1, 2), (0, 2, 1), (1, 2, 0)] {
        let (a, b, c) = (planes[i], planes[j], planes[k]);
        if (a[0] - b[0]).hypot(a[1] - b[1]) > 0.16 || (a[2] - b[2]).abs() > 0.07 {
            continue;
        }
        let mut bins = [[0usize; 2]; 64];
        let mut side = Vec::new();
        for &(x, y, z) in pts {
            let da = (z - eval_p(&a, x, y)).abs();
            let db = (z - eval_p(&b, x, y)).abs();
            if da.min(db) > (z - eval_p(&c, x, y)).abs() {
                continue;
            }
            let cell = |v: f64| (((v + 0.5) * 8.0) as usize).min(7);
            bins[8 * cell(y / aspect) + cell(x)][usize::from(db < da)] += 1;
            side.push((x, y, z));
        }
        let shared: usize = bins.iter().map(|[u, v]| u.min(v)).sum();
        if side.len() < 48 || shared * 5 < side.len() {
            continue;
        }
        let face = fit_plane(&side, a);
        let prod = face[0].hypot(face[1]) * c[0].hypot(c[1]);
        if prod < 0.10 || (face[0] * c[0] + face[1] * c[1]) > -0.99 * prod {
            continue;
        }
        // Geometry must still pass convexity, contour and depth checks.
        return Some(([face, c, face], [side.len(), pts.len() - side.len(), 0]));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_noise_against_spatially_separate_steps() {
        let planes = [[-2., 0., 0.25], [-2., 0., 0.29], [4., 0., 1.3]];
        for stepped in [false, true] {
            let mut pts = vec![];
            for y in 0..64 {
                for x in 0..64 {
                    let (u, v) = (x as f64 / 64. - 0.5, y as f64 / 64. - 0.5);
                    let shelf = if stepped { y >= 32 } else { (x + y) % 2 == 1 };
                    let z = eval_p(&planes[usize::from(shelf)], u, v).min(eval_p(&planes[2], u, v));
                    pts.push((u, v, z));
                }
            }
            let merged = interleaved_pair(&planes, &pts, 1.);
            assert_eq!(merged.is_some(), !stepped);
            if let Some((p, c)) = merged {
                assert!((p[0][2] - 0.27).abs() < 0.01);
                assert_eq!(c.iter().sum::<usize>(), pts.len());
            }
        }
    }
}
