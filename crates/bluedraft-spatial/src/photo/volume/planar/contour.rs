/// Trace outer silhouette contour in isotropic camera coordinates:
/// `x in [-0.5, +0.5]`, `y in [-0.5*aspect, +0.5*aspect]` (Y pointing UP).
pub(super) fn trace_outer_contour(
    inside: &[bool],
    w: usize,
    h: usize,
    aspect: f32,
) -> Vec<[f32; 2]> {
    let start = (1..h.saturating_sub(1)).find_map(|y| {
        (1..w.saturating_sub(1))
            .find(|&x| inside[y * w + x])
            .map(|x| (x as i32, y as i32))
    });
    let Some((sx, sy)) = start else {
        return Vec::new();
    };
    let dirs = [
        (-1i32, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
    ];
    let (sw, sh) = (
        w.saturating_sub(5).max(1) as f32,
        h.saturating_sub(5).max(1) as f32,
    );
    let fg = |x: i32, y: i32| {
        x >= 0
            && y >= 0
            && (x as usize) < w
            && (y as usize) < h
            && inside[y as usize * w + x as usize]
    };
    let (mut pts, mut cx, mut cy, mut back) = (Vec::with_capacity(512), sx, sy, 0usize);
    for _ in 0..(w * h * 2).min(16384) {
        let px = (cx as f32 - 2.0) / sw - 0.5;
        let py = (0.5 - (cy as f32 - 2.0) / sh) * aspect;
        pts.push([px, py]);
        let Some((nx, ny, nb)) = (0..8).find_map(|s| {
            let d = (back + 1 + s) % 8;
            let (nx, ny) = (cx + dirs[d].0, cy + dirs[d].1);
            fg(nx, ny).then_some((nx, ny, (d + 4) % 8))
        }) else {
            break;
        };
        if nx == sx && ny == sy && pts.len() > 4 {
            break;
        }
        cx = nx;
        cy = ny;
        back = nb;
    }
    pts
}

fn dp_simplify(pts: &[[f32; 2]], eps: f32, out: &mut Vec<[f32; 2]>) {
    if pts.len() <= 2 {
        out.push(pts[0]);
        return;
    }
    let (a, b) = (pts[0], *pts.last().unwrap());
    let (abx, aby) = (b[0] - a[0], b[1] - a[1]);
    let abl = abx.hypot(aby).max(1e-6);
    let (mut idx, mut maxd) = (0usize, -1.0f32);
    for (i, p) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
        let d = ((p[0] - a[0]) * aby - (p[1] - a[1]) * abx).abs() / abl;
        if d > maxd {
            maxd = d;
            idx = i;
        }
    }
    if maxd > eps {
        dp_simplify(&pts[..=idx], eps, out);
        dp_simplify(&pts[idx..], eps, out);
    } else {
        out.push(a);
    }
}

pub(super) fn boundary_metrics(
    contour: &[[f32; 2]],
    diag: f32,
) -> (f32, f32, f32, usize, usize, Vec<[f32; 2]>) {
    if contour.len() < 16 {
        return (0.0, 0.0, 1.0, 0, 0, Vec::new());
    }
    let mut arc = vec![0.0f32; contour.len() + 1];
    for i in 0..contour.len() {
        let (a, b) = (contour[i], contour[(i + 1) % contour.len()]);
        arc[i + 1] = arc[i] + (b[0] - a[0]).hypot(b[1] - a[1]);
    }
    const M: usize = 200;
    let (perim, mut ring, mut cur) = (arc[contour.len()].max(1e-5), [[0.0f32; 2]; M], 0usize);
    for k in 0..M {
        let tgt = perim * k as f32 / M as f32;
        while cur + 1 < contour.len() && arc[cur + 1] < tgt {
            cur += 1;
        }
        let a = contour[cur];
        let b = contour[(cur + 1) % contour.len()];
        let f = (tgt - arc[cur]) / (arc[cur + 1] - arc[cur]).max(1e-7);
        ring[k] = [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])];
    }
    let (mut straight, mut curvs, mut ba, mut bb, mut bd2) =
        (0usize, [0.0f32; M], 0, M / 2, -1.0f32);
    for i in 0..M {
        let (a, p, b) = (ring[(i + M - 5) % M], ring[i], ring[(i + 5) % M]);
        let (abx, aby) = (b[0] - a[0], b[1] - a[1]);
        let dist = ((p[0] - a[0]) * aby - (p[1] - a[1]) * abx).abs() / abx.hypot(aby).max(1e-6);
        let (v1x, v1y, v2x, v2y) = (p[0] - a[0], p[1] - a[1], b[0] - p[0], b[1] - p[1]);
        let ang = ((v1x * v2x + v1y * v2y) / (v1x.hypot(v1y) * v2x.hypot(v2y)).max(1e-6))
            .clamp(-1.0, 1.0)
            .acos();
        curvs[i] = ang;
        if dist < 0.0085 * diag && ang < 0.145 {
            straight += 1;
        }
        let j = (i + M / 2) % M;
        let d2 = (ring[i][0] - ring[j][0]).powi(2) + (ring[i][1] - ring[j][1]).powi(2);
        if d2 > bd2 {
            bd2 = d2;
            ba = i;
            bb = j;
        }
    }
    curvs.sort_by(f32::total_cmp);
    let curv_ratio = (curvs[M / 2] / curvs[M * 9 / 10].max(1e-4)).clamp(0.0, 1.0);
    let collect = |s: usize, e: usize| {
        let (mut v, mut k) = (Vec::with_capacity(M / 2 + 2), s);
        loop {
            v.push(ring[k]);
            if k == e {
                break v;
            }
            k = (k + 1) % M;
        }
    };
    let mut poly = Vec::with_capacity(32);
    dp_simplify(&collect(ba, bb), 0.015 * diag, &mut poly);
    dp_simplify(&collect(bb, ba), 0.015 * diag, &mut poly);
    let (n, mut long_len, mut p_len, mut corners) = (poly.len(), 0.0f32, 0.0f32, 0usize);
    for i in 0..n {
        let (p0, p1, p2) = (poly[(i + n - 1) % n], poly[i], poly[(i + 1) % n]);
        let l = (p2[0] - p1[0]).hypot(p2[1] - p1[1]);
        p_len += l;
        if l >= 0.14 * diag {
            long_len += l;
        }
        let (v1, v2) = (
            [p1[0] - p0[0], p1[1] - p0[1]],
            [p2[0] - p1[0], p2[1] - p1[1]],
        );
        let (l1, l2) = (v1[0].hypot(v1[1]).max(1e-6), v2[0].hypot(v2[1]).max(1e-6));
        if ((v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
            >= 24.0
            && l1 >= 0.095 * diag
            && l2 >= 0.095 * diag
        {
            corners += 1;
        }
    }
    (
        straight as f32 / M as f32,
        (long_len / p_len.max(1e-5)).clamp(0.0, 1.0),
        curv_ratio,
        corners,
        n,
        poly,
    )
}

/// Check alignment & opposing parallelism of outer silhouette polygon edges against projected
/// 2D face-ridge directions `axes` (unit vectors in isotropic `(x, y)` camera coordinates).
pub(super) fn check_silhouette_axes(
    poly: &[[f32; 2]],
    axes: &[[f64; 2]],
    diag: f32,
) -> (f32, usize) {
    let n = poly.len();
    if n < 4 || axes.is_empty() {
        return (0.0, 0);
    }
    // Determine polygon signed winding so outward normal is consistent
    let mut area2 = 0.0f64;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        area2 += a[0] as f64 * b[1] as f64 - b[0] as f64 * a[1] as f64;
    }
    let ccw = area2 >= 0.0;

    let mut perim = 0.0f64;
    let mut aligned = 0.0f64;
    let mut side_pos = vec![0.0f64; axes.len()];
    let mut side_neg = vec![0.0f64; axes.len()];
    let cos_thresh = 16.0f64.to_radians().cos();

    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let (ex, ey) = (b[0] as f64 - a[0] as f64, b[1] as f64 - a[1] as f64);
        let len = ex.hypot(ey);
        if len < 1e-6 {
            continue;
        }
        perim += len;
        let (ux, uy) = (ex / len, ey / len);
        // Outward normal of edge `(a -> b)`
        let (nx, ny) = if ccw { (uy, -ux) } else { (-uy, ux) };
        let (mut best_k, mut best_c) = (0usize, 0.0f64);
        for (k, ax) in axes.iter().enumerate() {
            let c = (ux * ax[0] + uy * ax[1]).abs();
            if c > best_c {
                best_c = c;
                best_k = k;
            }
        }
        if best_c >= cos_thresh {
            aligned += len;
            // Side of axis `best_k` determined by sign of outward normal projected onto `perp(axis)`
            let ax = axes[best_k];
            let s = nx * (-ax[1]) + ny * ax[0];
            if s >= 0.0 {
                side_pos[best_k] += len;
            } else {
                side_neg[best_k] += len;
            }
        }
    }
    let min_edge = 0.08 * diag as f64;
    let parallel_pairs = (0..axes.len())
        .filter(|&k| side_pos[k] >= min_edge && side_neg[k] >= min_edge)
        .count();
    (
        (aligned / perim.max(1e-6)).clamp(0.0, 1.0) as f32,
        parallel_pairs,
    )
}
