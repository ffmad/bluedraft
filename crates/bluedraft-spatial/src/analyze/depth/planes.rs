//! Robustly fit planes on a bounded subsample. Use the original rays for
//! patch boundaries and free-space queries, never the RANSAC subset alone.
use super::{mix, round, Plane, Ray, V};
pub(super) const RANGE: f64 = 0.015;

fn cell_key(p: V) -> [i32; 3] {
    [
        (p.x / 1.5).floor() as i32,
        (p.y / 1.5).floor() as i32,
        (p.z / 1.5).floor() as i32,
    ]
}

fn sort_spatially(pts: &mut [V]) {
    pts.sort_unstable_by_key(|p| cell_key(*p));
}

#[inline]
fn sample_triplet(pts: &[V], trial: u64) -> Option<(V, f64)> {
    let n = pts.len();
    let a_idx = (mix(trial * 3) as usize) % n;
    let (b_idx, c_idx) = if trial % 3 != 0 && n > 64 {
        // Local spatial-neighborhood sampling: because `pts` is sorted by 1.5m
        // spatial cell, nearby indices belong to the same room/surface cluster,
        // avoiding the O(1/K^2) triplet-hit collapse on multi-room scans.
        let win = (n / 16).clamp(24, 384);
        let lo = a_idx.saturating_sub(win);
        let hi = (a_idx + win).min(n - 1);
        let span = (hi - lo + 1).max(1);
        (
            lo + (mix(trial * 3 + 1) as usize) % span,
            lo + (mix(trial * 3 + 2) as usize) % span,
        )
    } else {
        (
            (mix(trial * 3 + 1) as usize) % n,
            (mix(trial * 3 + 2) as usize) % n,
        )
    };
    let a = pts[a_idx];
    let mut normal = (pts[b_idx] - a).cross(pts[c_idx] - a).try_normalize()?;
    let mut d = normal.dot(a);
    if d < 0. {
        d = -d;
        normal = -normal;
    }
    Some((normal, d))
}

pub(super) fn fit(rays: &[Ray]) -> Vec<Plane> {
    let mut pts = vec![];
    for (i, r) in rays.iter().enumerate() {
        super::retain(&mut pts, r.point, i + 1, 16_384);
    }
    sort_spatially(&mut pts);
    let all_pts = pts.clone();
    let mut result: Vec<Plane> = vec![];
    let mut refreshed = false;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(12)
        .max(1);
    while pts.len() >= 32 && result.len() < 64 {
        let best = if threads > 1 && pts.len() >= 512 {
            let chunk = 240usize.div_ceil(threads);
            let pts_ref = &pts;
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(threads);
                for t in 0..threads {
                    let lo = (t * chunk) as u64 + 1;
                    let hi = ((t + 1) * chunk).min(240) as u64;
                    if lo > hi {
                        continue;
                    }
                    handles.push(s.spawn(move || {
                        let mut local = (0.0f64, u64::MAX, V::ZERO, 0.0f64);
                        for i in lo..=hi {
                            let Some((n, d)) = sample_triplet(pts_ref, i) else {
                                continue;
                            };
                            let mut score = 0.;
                            for p in pts_ref {
                                let e = (n.dot(*p) - d).abs();
                                if e <= RANGE {
                                    score += 1. - (e / RANGE).powi(2);
                                }
                            }
                            if score > local.0 || (score == local.0 && i < local.1) {
                                local = (score, i, n, d);
                            }
                        }
                        local
                    }));
                }
                let mut agg = (0.0f64, u64::MAX, V::ZERO, 0.0f64);
                for h in handles {
                    let c = h.join().unwrap();
                    if c.0 > agg.0 || (c.0 == agg.0 && c.1 < agg.1) {
                        agg = c;
                    }
                }
                (agg.0, agg.2, agg.3)
            })
        } else {
            let mut local = (0., V::ZERO, 0.);
            for i in 1u64..=240 {
                let Some((n, d)) = sample_triplet(&pts, i) else {
                    continue;
                };
                let mut score = 0.;
                for p in &pts {
                    let e = (n.dot(*p) - d).abs();
                    if e <= RANGE {
                        score += 1. - (e / RANGE).powi(2);
                    }
                }
                if score > local.0 {
                    local = (score, n, d);
                }
            }
            local
        };
        let (score, n, d) = best;
        if score < 32_f64.max(pts.len() as f64 / 64.) {
            if refreshed || result.is_empty() {
                break;
            }
            refreshed = true;
            pts.clear();
            let mut n = 0;
            for r in rays {
                if result
                    .iter()
                    .all(|p| (V::from(p.normal).dot(r.point) - p.offset_m).abs() > RANGE)
                {
                    n += 1;
                    super::retain(&mut pts, r.point, n, 4096);
                }
            }
            sort_spatially(&mut pts);
            continue;
        }
        let (n, d) = refit(&pts, n, d, RANGE);
        let (n, d) = refit(&pts, n, d, RANGE / 3.);
        // Reject tangent ribbons on curved objects (columns, pipes, domes) using
        // rotation-invariant 2D principal axes + one-sided near-band curvature check.
        let u0 = n.any_orthonormal_vector();
        let v0 = n.cross(u0);
        let mut err = 0.;
        let mut inliers = 0usize;
        let mut su = 0.0f64;
        let mut sv = 0.0f64;
        for &p in &pts {
            let e = (n.dot(p) - d).abs();
            if e <= RANGE {
                err += e;
                inliers += 1;
                su += u0.dot(p);
                sv += v0.dot(p);
            }
        }
        if inliers < 32 {
            break;
        }
        let mae = err / inliers as f64;
        let mu = su / inliers as f64;
        let mv = sv / inliers as f64;
        let (mut cxx, mut cxy, mut cyy) = (0.0f64, 0.0f64, 0.0f64);
        for &p in &pts {
            if (n.dot(p) - d).abs() <= RANGE {
                let du = u0.dot(p) - mu;
                let dv = v0.dot(p) - mv;
                cxx += du * du;
                cxy += du * dv;
                cyy += dv * dv;
            }
        }
        let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let (ct, st) = (theta.cos(), theta.sin());
        let e1 = u0 * ct + v0 * st;
        let e2 = -u0 * st + v0 * ct;
        let mut a_lo = f64::INFINITY;
        let mut a_hi = f64::NEG_INFINITY;
        let mut b_lo = f64::INFINITY;
        let mut b_hi = f64::NEG_INFINITY;
        for &p in &pts {
            if (n.dot(p) - d).abs() <= RANGE {
                let pa = e1.dot(p);
                let pb = e2.dot(p);
                a_lo = a_lo.min(pa);
                a_hi = a_hi.max(pa);
                b_lo = b_lo.min(pb);
                b_hi = b_hi.max(pb);
            }
        }
        let a_span = a_hi - a_lo;
        let b_span = b_hi - b_lo;
        let (min_axis, maj_axis, min_lo, min_hi, maj_lo, maj_hi) = if a_span <= b_span {
            (e1, e2, a_lo, a_hi, b_lo, b_hi)
        } else {
            (e2, e1, b_lo, b_hi, a_lo, a_hi)
        };
        let min_span = min_hi - min_lo;
        let maj_span = maj_hi - maj_lo;
        let mut inner_shell = 0usize;
        let mut outer_shell = 0usize;
        let mut band_inliers = 0usize;
        if maj_span > 0.12 {
            // Use 5.25 cm / 9.75 cm off-plane bands so both dense depth maps and sparser
            // (~4-6 cm spacing) LiDAR/PLY curved objects populate both off-plane shells cleanly
            // while true flat walls have near-zero off-plane returns in both bands.
            let shell_mid = RANGE * 3.5;
            let shell_max = RANGE * 6.5;
            // Local occupied-cell curvature test: check whether points in the 16 cm tangent
            // neighborhood of actual inliers curve continuously through both inner (1.5..3.75 cm)
            // and outer (3.75..6.75 cm) off-plane shells. Works for standalone cylinders, domes,
            // AND secant planes slicing across multiple curved objects of any height, while staying
            // strictly interior along Y so adjacent floors/ceilings never contaminate.
            let (exp_axis, clip_axis) = if n.y.abs() < 0.2 {
                (V::Y.cross(n).normalize_or_zero(), V::Y)
            } else {
                (min_axis, maj_axis)
            };
            let cell = 0.14_f64;
            let mut occupied = std::collections::BTreeSet::<(i32, i32)>::new();
            let mut clip_lo = f64::INFINITY;
            let mut clip_hi = f64::NEG_INFINITY;
            for &p in &pts {
                if (n.dot(p) - d).abs() <= RANGE {
                    let pe = exp_axis.dot(p);
                    let pc = clip_axis.dot(p);
                    clip_lo = clip_lo.min(pc);
                    clip_hi = clip_hi.max(pc);
                    occupied.insert(((pe / cell).floor() as i32, (pc / cell).floor() as i32));
                }
            }
            let clip_inset = ((clip_hi - clip_lo) * 0.08).min(0.08);
            for &p in &all_pts {
                let pc = clip_axis.dot(p);
                if pc < clip_lo + clip_inset || pc > clip_hi - clip_inset {
                    continue;
                }
                let pe = exp_axis.dot(p);
                let ce = (pe / cell).floor() as i32;
                let cc = (pc / cell).floor() as i32;
                let near_inlier = (-2..=2).any(|de| occupied.contains(&(ce + de, cc)));
                if !near_inlier {
                    continue;
                }
                let abs_s = (n.dot(p) - d).abs();
                if abs_s <= RANGE {
                    band_inliers += 1;
                } else if abs_s <= shell_mid {
                    inner_shell += 1;
                } else if abs_s <= shell_max {
                    outer_shell += 1;
                }
            }
        }
        let denom = band_inliers.max(inliers);
        // A continuous curved surface (or secant slice grazing curved objects) populates BOTH
        // inner (1.5..5.25cm) and outer (5.25..9.75cm) off-plane bands around its inlier cells,
        // unlike flat walls or flat architectural partitions.
        let is_thin_edge = min_span < 0.14;
        // Reject fake cross-section planes slicing perpendicularly through walls/columns
        // (e.g. a mid-height horizontal slice in a dense .glb/.obj mesh where every inlier cell
        // has continuous orthogonal surfaces extending equally into both off-plane bands).
        let is_through_slice = inner_shell * 100 >= denom * 45 && outer_shell * 100 >= denom * 45;
        let is_curved_strip = (min_span < 0.55 || inliers < 400)
            && inner_shell * 100 >= denom * 22
            && outer_shell * 100 >= denom * 22
            && (inner_shell + outer_shell) * 100 >= denom * 55;
        // Reject narrow chordal strips across polygonal cylinders/columns (e.g. 24-segment .glb/.obj
        // meshes) where sagittal curvature gives MAE >= 3.2 mm alongside both off-plane shells,
        // while flat furniture panels (MAE <= 1.5 mm) and room walls (min_span >= 1 m) stay intact.
        let is_curved_chord = min_span < 0.48
            && inliers < 300
            && mae >= 0.0032
            && inner_shell * 100 >= denom * 12
            && outer_shell * 100 >= denom * 10;

        pts.retain(|p| (n.dot(*p) - d).abs() > RANGE);
        if is_thin_edge || is_through_slice || is_curved_strip || is_curved_chord {
            continue;
        }
        result.push(Plane {
            normal: n.to_array().map(round),
            offset_m: round(d),
            inliers,
            mae_m: round(mae),
        });
    }
    result
}

// Least-squares normal correction in a local tangent frame. Normalize to
// a gravity or horizontal surface only within the measured distance band.
fn refit(pts: &[V], n: V, d: f64, radius_m: f64) -> (V, f64) {
    let u = n.any_orthonormal_vector();
    let v = n.cross(u);
    let mut center = V::ZERO;
    let mut count = 0;
    let inliers = || pts.iter().filter(|p| (n.dot(**p) - d).abs() <= radius_m);
    for p in inliers() {
        center += *p;
        count += 1;
    }
    if count < 12 {
        return (n, d);
    }
    center /= count as f64;
    let (mut a, mut b, mut c, mut e, mut f, mut radius) = (0., 0., 0., 0., 0., 0_f64);
    for p in inliers() {
        let q = *p - center;
        let (x, y, z) = (u.dot(q), v.dot(q), n.dot(q));
        a += x * x;
        b += x * y;
        c += y * y;
        e += x * z;
        f += y * z;
        radius = radius.max(q.length());
    }
    let det = a * c - b * b;
    if det <= 1e-12 {
        return (n, d);
    }
    let mut normal = (n - u * ((c * e - b * f) / det) - v * ((a * f - b * e) / det)).normalize();
    let guard = |axis: V| axis.distance(normal) <= 0.002 && axis.distance(normal) * radius <= 0.005;
    for axis in [V::X, V::Y, V::Z] {
        let axis = axis * normal.dot(axis).signum();
        if guard(axis) {
            normal = axis;
            break;
        }
    }
    let flat = V::new(normal.x, 0., normal.z).normalize_or_zero();
    if flat.distance(normal) <= 0.002 && flat.distance(normal) * radius <= 0.005 {
        normal = flat;
    }
    if normal.dot(center) < 0. {
        normal = -normal;
    }
    (normal, normal.dot(center))
}
