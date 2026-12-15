//! Semi-dense epipolar ZNCC multi-view depth triangulation, Y-up gravity alignment,
//! multi-plane sequential RANSAC surface extraction, and optional depth-map / `.bp.toml` emission.

use crate::video::{
    decode::DecodedVideoFrame,
    linalg::{jacobi_eigen_sym, project_so3},
    sfm::{CameraPose, Intrinsics, MapPoint},
};
use glam::{DMat3, DVec2, DVec3};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;

fn default_merged_patches() -> usize {
    1
}

/// One colored 3D point in Y-up coordinates (`[x, y, z]` + RGB `0..=255`).
#[derive(Debug, Clone, Copy)]
pub struct ColoredPoint3 {
    pub pos: DVec3,
    pub color: [u8; 3],
}

/// Fitted planar surface in Y-up world coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconstructedSurface {
    pub id: String,
    pub role: String,
    pub normal: [f64; 3],
    pub offset: f64,
    pub centroid: [f64; 3],
    pub u_axis: [f64; 3],
    pub v_axis: [f64; 3],
    pub extent_uv: [f64; 2],
    pub area: f64,
    pub corners: [[f64; 3]; 4],
    pub inliers: usize,
    pub median_residual: f64,
    pub color: [u8; 3],
    #[serde(default = "default_merged_patches")]
    pub merged_patches: usize,
    #[serde(default)]
    pub support_coverage: f64,
    #[serde(default)]
    pub density_contrast: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classification_note: Option<String>,
}

/// Optional per-keyframe semi-dense depth map in relative units (also exportable as 16-bit PNG).
#[derive(Debug, Clone)]
pub struct KeyframeDepthMap {
    pub frame_idx: usize,
    pub width: u32,
    pub height: u32,
    /// Depth along camera +Z in scene units (`0.0` = unknown).
    pub depth: Vec<f32>,
    pub valid_count: usize,
}

/// Semi-dense epipolar ZNCC triangulation across consecutive keyframe pairs with sufficient baseline.
/// Returns `(dense_points_cv, keyframe_depth_maps)`.
pub fn densify_keyframes_epipolar(
    frames: &[DecodedVideoFrame],
    keyframes: &[usize],
    poses: &[Option<CameraPose>],
    k: &Intrinsics,
    sparse_points: &[MapPoint],
    max_dense_points: usize,
) -> (Vec<ColoredPoint3>, Vec<KeyframeDepthMap>) {
    if keyframes.len() < 2 || sparse_points.is_empty() {
        return (Vec::new(), Vec::new());
    }
    // Estimate valid scene depth bounds from sparse 3D points.
    let mut sparse_depths = Vec::new();
    for mp in sparse_points {
        for &(fi, _) in &mp.obs {
            if let Some(p) = poses[fi] {
                let z = p.world_to_cam(mp.pos).z;
                if z > 0.1 && z < 200.0 {
                    sparse_depths.push(z);
                }
            }
        }
    }
    if sparse_depths.is_empty() {
        return (Vec::new(), Vec::new());
    }
    sparse_depths.sort_by(f64::total_cmp);
    let d_min = (sparse_depths[sparse_depths.len() / 20] * 0.45).max(0.2);
    let d_max = (sparse_depths[(sparse_depths.len() * 19) / 20] * 1.8).min(80.0);
    if d_max <= d_min * 1.2 {
        return (Vec::new(), Vec::new());
    }

    // Choose up to 16 well-spaced keyframe pairs with genuine stereo baseline and shared view direction.
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..(keyframes.len() - 1) {
        let fa = keyframes[i];
        let Some(pa) = poses[fa] else {
            continue;
        };
        let ca = pa.center();
        let fwd_a = pa.r.transpose() * DVec3::Z;
        let mut best_fb: Option<(usize, f64)> = None;
        for &fb in keyframes.iter().skip(i + 1).take(10) {
            let Some(pb) = poses[fb] else {
                continue;
            };
            let base = ca.distance(pb.center());
            if base < 0.08 || base > 0.75 {
                continue;
            }
            let fwd_b = pb.r.transpose() * DVec3::Z;
            let angle_deg = fwd_a.dot(fwd_b).clamp(-1.0, 1.0).acos().to_degrees();
            if angle_deg > 32.0 {
                continue;
            }
            // Prefer baseline near ~0.18 scene units with modest view angle change.
            let score = -((base - 0.18).abs()) - 0.005 * angle_deg;
            if best_fb.is_none_or(|(_, bs)| score > bs) {
                best_fb = Some((fb, score));
            }
        }
        if let Some((fb, _)) = best_fb {
            pairs.push((fa, fb));
        }
    }
    if pairs.len() > 16 {
        let step = pairs.len() as f64 / 16.0;
        pairs = (0..16)
            .map(|i| pairs[((i as f64 * step) as usize).min(pairs.len() - 1)])
            .collect();
    }

    let stride = 4usize;
    let rad = 2i32; // 5x5 patch
    let n_steps = 48usize;
    let inv_d_min = 1.0 / d_max;
    let inv_d_max = 1.0 / d_min;

    let process_pair = |fa: usize, fb: usize| -> (Vec<ColoredPoint3>, KeyframeDepthMap) {
        let fr_a = &frames[fa];
        let fr_b = &frames[fb];
        let pa = poses[fa].unwrap();
        let pb = poses[fb].unwrap();
        let w = fr_a.width as usize;
        let h = fr_a.height as usize;
        let ga = fr_a.gray.as_raw();
        let gb = fr_b.gray.as_raw();
        let rgb_a = fr_a.rgb.as_raw();

        let r_ba = pb.r * pa.r.transpose();
        let t_ba = pb.t - r_ba * pa.t;
        let r_a_t = pa.r.transpose();
        let ca = pa.center();
        let cb = pb.center();

        let mut depth_buf = vec![0.0f32; w * h];
        let mut pts = Vec::new();
        let mut valid_count = 0usize;

        let sample_b = |u: f64, v: f64| -> Option<f64> {
            if u < 0.0 || v < 0.0 || u >= (w as f64 - 1.001) || v >= (h as f64 - 1.001) {
                return None;
            }
            let x0 = u as usize;
            let y0 = v as usize;
            let fx = u - x0 as f64;
            let fy = v - y0 as f64;
            let r0 = y0 * w + x0;
            let r1 = r0 + w;
            Some(
                (1.0 - fy) * ((1.0 - fx) * gb[r0] as f64 + fx * gb[r0 + 1] as f64)
                    + fy * ((1.0 - fx) * gb[r1] as f64 + fx * gb[r1 + 1] as f64),
            )
        };

        for y in (4..(h.saturating_sub(4))).step_by(stride) {
            for x in (4..(w.saturating_sub(4))).step_by(stride) {
                // Only match textured pixels with meaningful gradient energy.
                let gx = ga[y * w + x + 1] as f64 - ga[y * w + x - 1] as f64;
                let gy = ga[(y + 1) * w + x] as f64 - ga[(y - 1) * w + x] as f64;
                if gx * gx + gy * gy < 160.0 {
                    continue;
                }

                // Extract 5x5 zero-mean reference patch in frame A.
                let mut ref_p = [0.0f64; 25];
                let mut mean_a = 0.0;
                let mut kk = 0;
                for dy in -rad..=rad {
                    let row = (y as i32 + dy) as usize * w;
                    for dx in -rad..=rad {
                        let v = ga[row + (x as i32 + dx) as usize] as f64;
                        ref_p[kk] = v;
                        mean_a += v;
                        kk += 1;
                    }
                }
                mean_a /= 25.0;
                let mut norm_a2 = 0.0;
                for v in &mut ref_p {
                    *v -= mean_a;
                    norm_a2 += *v * *v;
                }
                if norm_a2 < 300.0 {
                    continue;
                }

                let ray_a = DVec3::new(
                    (x as f64 - k.cx) / k.fx,
                    (y as f64 - k.cy) / k.fy,
                    1.0,
                );
                let ray_rot = r_ba * ray_a;

                let mut best_ncc = -1.0;
                let mut second_ncc = -1.0;
                let mut best_inv_d = 0.0;
                let mut best_s = 0usize;
                let mut scores = [-1.0f64; 48];

                for s in 0..n_steps {
                    let frac = s as f64 / (n_steps - 1) as f64;
                    let inv_d = inv_d_min + frac * (inv_d_max - inv_d_min);
                    let z = 1.0 / inv_d;
                    let pb_cam = ray_rot * z + t_ba;
                    if pb_cam.z <= 0.1 {
                        continue;
                    }
                    let ub = k.fx * (pb_cam.x / pb_cam.z) + k.cx;
                    let vb = k.fy * (pb_cam.y / pb_cam.z) + k.cy;
                    if ub < 3.0 || vb < 3.0 || ub >= w as f64 - 3.0 || vb >= h as f64 - 3.0 {
                        continue;
                    }
                    let mut mean_b = 0.0;
                    let mut p_b = [0.0f64; 25];
                    let mut ok = true;
                    let mut idx = 0;
                    for dy in -rad..=rad {
                        for dx in -rad..=rad {
                            if let Some(val) = sample_b(ub + dx as f64, vb + dy as f64) {
                                p_b[idx] = val;
                                mean_b += val;
                                idx += 1;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    mean_b /= 25.0;
                    let mut dot_ab = 0.0;
                    let mut norm_b2 = 0.0;
                    for i in 0..25 {
                        let db = p_b[i] - mean_b;
                        dot_ab += ref_p[i] * db;
                        norm_b2 += db * db;
                    }
                    if norm_b2 < 200.0 {
                        continue;
                    }
                    let ncc = dot_ab / (norm_a2 * norm_b2).sqrt();
                    scores[s] = ncc;
                    if ncc > best_ncc {
                        best_ncc = ncc;
                        best_inv_d = inv_d;
                        best_s = s;
                    }
                }

                if best_ncc < 0.84 {
                    continue;
                }
                // Distinctness check: reject ambiguous repeating textures (must beat distant non-neighbor peaks).
                for s in 0..n_steps {
                    if s.abs_diff(best_s) >= 4 && scores[s] > second_ncc {
                        second_ncc = scores[s];
                    }
                }
                if best_ncc - second_ncc < 0.06 {
                    continue;
                }
                // Parabolic sub-step refinement in inverse-depth space.
                let refined_inv_d = if best_s > 0 && best_s + 1 < n_steps {
                    let y0 = scores[best_s - 1];
                    let y1 = scores[best_s];
                    let y2 = scores[best_s + 1];
                    let denom = 2.0 * (y0 - 2.0 * y1 + y2);
                    if denom.abs() > 1e-6 && y0 > 0.0 && y2 > 0.0 {
                        let delta = ((y0 - y2) / denom).clamp(-0.5, 0.5);
                        let step = (inv_d_max - inv_d_min) / (n_steps - 1) as f64;
                        (best_inv_d + delta * step).clamp(inv_d_min, inv_d_max)
                    } else {
                        best_inv_d
                    }
                } else {
                    best_inv_d
                };
                let z = 1.0 / refined_inv_d;
                let p_world = r_a_t * (ray_a * z - pa.t);
                let par_deg = (p_world - ca)
                    .normalize()
                    .dot((p_world - cb).normalize())
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees();
                if par_deg < 1.2 {
                    continue;
                }
                depth_buf[y * w + x] = z as f32;
                valid_count += 1;
                let c_off = (y * w + x) * 3;
                pts.push(ColoredPoint3 {
                    pos: p_world,
                    color: [rgb_a[c_off], rgb_a[c_off + 1], rgb_a[c_off + 2]],
                });
            }
        }
        (
            pts,
            KeyframeDepthMap {
                frame_idx: fa,
                width: fr_a.width,
                height: fr_a.height,
                depth: depth_buf,
                valid_count,
            },
        )
    };

    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1)
        .min(8)
        .max(1);
    let results: Vec<(Vec<ColoredPoint3>, KeyframeDepthMap)> = if threads > 1 && pairs.len() >= 2 {
        let chunk = pairs.len().div_ceil(threads);
        std::thread::scope(|s| {
            let handles: Vec<_> = pairs
                .chunks(chunk)
                .map(|sl| s.spawn(move || sl.iter().map(|&(a, b)| process_pair(a, b)).collect::<Vec<_>>()))
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        })
    } else {
        pairs.iter().map(|&(a, b)| process_pair(a, b)).collect()
    };

    let mut all_pts = Vec::new();
    let mut depth_maps = Vec::with_capacity(results.len());
    for (pts, dm) in results {
        all_pts.extend(pts);
        depth_maps.push(dm);
    }

    // Deterministic voxel/stride decimation if dense point count exceeds budget.
    if all_pts.len() > max_dense_points && max_dense_points > 0 {
        let step = all_pts.len() as f64 / max_dense_points as f64;
        all_pts = (0..max_dense_points)
            .map(|i| all_pts[((i as f64 * step) as usize).min(all_pts.len() - 1)])
            .collect();
    }
    (all_pts, depth_maps)
}

/// Convert CV world coordinates (`+X right, +Y down, +Z forward`) into right-handed Y-up
/// (`+X right, +Y up, -Z forward`) via 180-degree X-axis rotation `diag(1, -1, -1)`.
#[inline]
pub fn cv_to_yup(v: DVec3) -> DVec3 {
    DVec3::new(v.x, -v.y, -v.z)
}

/// Compute a right-handed alignment rotation `R_align` that maps `avg_up` onto `+Y = (0, 1, 0)`.
pub fn rotation_align_up_to_y(avg_up: DVec3) -> DMat3 {
    let u = avg_up.normalize_or_zero();
    if u.length_squared() < 0.5 {
        return DMat3::IDENTITY;
    }
    let target = DVec3::Y;
    let dot = u.dot(target).clamp(-1.0, 1.0);
    if dot > 0.999_999 {
        return DMat3::IDENTITY;
    }
    if dot < -0.999_999 {
        return DMat3::from_cols(DVec3::X, DVec3::NEG_Y, DVec3::NEG_Z);
    }
    let axis = u.cross(target).normalize();
    let angle = dot.acos();
    project_so3(DMat3::from_axis_angle(axis, angle))
}

/// Internal supported planar patch before conservative coplanar merging and final role labeling.
#[derive(Debug, Clone)]
struct PlanarPatch {
    point_indices: Vec<usize>,
    normal: DVec3,
    offset: f64,
    centroid: DVec3,
    u_axis: DVec3,
    v_axis: DVec3,
    extent_uv: [f64; 2],
    corners: [[f64; 3]; 4],
    median_residual: f64,
    p90_residual: f64,
    color: [u8; 3],
    support_coverage: f64,
    density_contrast: f64,
    score: f64,
    merged_patches: usize,
}

fn fit_pca_plane(points: &[ColoredPoint3], indices: &[usize]) -> Option<(DVec3, DVec3, f64, DVec3, DVec3)> {
    if indices.len() < 3 {
        return None;
    }
    let inv_n = 1.0 / indices.len() as f64;
    let mean = indices.iter().map(|&i| points[i].pos).sum::<DVec3>() * inv_n;
    let mut cov = [0.0f64; 9];
    for &i in indices {
        let q = points[i].pos - mean;
        cov[0] += q.x * q.x;
        cov[1] += q.x * q.y;
        cov[2] += q.x * q.z;
        cov[4] += q.y * q.y;
        cov[5] += q.y * q.z;
        cov[8] += q.z * q.z;
    }
    cov[3] = cov[1];
    cov[6] = cov[2];
    cov[7] = cov[5];
    let (_vals, vecs) = jacobi_eigen_sym(&cov, 3);
    let mut n = DVec3::new(vecs[0], vecs[3], vecs[6]).normalize_or_zero();
    if n.length_squared() < 0.5 {
        return None;
    }
    // Canonical sign convention: near-horizontal -> +Y, otherwise deterministic dominant axis.
    if n.y.abs() >= 0.72 {
        if n.y < 0.0 {
            n = -n;
        }
    } else if n.x.abs() >= n.z.abs() {
        if n.x < 0.0 {
            n = -n;
        }
    } else if n.z < 0.0 {
        n = -n;
    }
    let raw_u = DVec3::new(vecs[2], vecs[5], vecs[8]).normalize_or_zero();
    let u_proj = (raw_u - n * n.dot(raw_u)).normalize_or_zero();
    let u_axis = if u_proj.length_squared() < 0.5 {
        let r = if n.y.abs() < 0.9 { DVec3::Y } else { DVec3::X };
        n.cross(r).normalize()
    } else {
        u_proj
    };
    let v_axis = n.cross(u_axis).normalize();
    let offset = -n.dot(mean);
    Some((mean, n, offset, u_axis, v_axis))
}

/// Filter a plane's candidate inliers onto a 2D support grid, prune unsupported outlier cells,
/// and return the largest 8-connected supported component with tight outlier-bounded extent.
fn build_supported_patch(
    points: &[ColoredPoint3],
    cand_indices: &[usize],
    inlier_tol: f64,
    min_inliers: usize,
    cell_size: f64,
    merged_patches: usize,
    re_filter_tol: Option<f64>,
) -> Option<PlanarPatch> {
    if cand_indices.len() < min_inliers {
        return None;
    }
    let (mean0, n0, d0, u0, v0) = fit_pca_plane(points, cand_indices)?;
    let working: Vec<usize> = if let Some(tol) = re_filter_tol {
        cand_indices
            .iter()
            .copied()
            .filter(|&i| (n0.dot(points[i].pos) + d0).abs() <= tol)
            .collect()
    } else {
        cand_indices.to_vec()
    };
    if working.len() < min_inliers {
        return None;
    }

    // Project into the plane's 2D `(u, v)` frame and quantize onto the support grid.
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for &idx in &working {
        let q = points[idx].pos - mean0;
        let gx = (q.dot(u0) / cell_size).floor() as i32;
        let gy = (q.dot(v0) / cell_size).floor() as i32;
        grid.entry((gx, gy)).or_default().push(idx);
    }

    let cells_ge2 = grid.values().filter(|v| v.len() >= 2).count();
    let dense_mode = working.len() >= 180 && cells_ge2 * 3 >= grid.len();

    let select_largest_component = |min_nbrs_for_single: usize, require_dense_nbrs: bool| -> Vec<usize> {
        let mut supported: HashMap<(i32, i32), &[usize]> = HashMap::new();
        for (&(cx, cy), idxs) in &grid {
            if idxs.len() >= 2 {
                supported.insert((cx, cy), idxs.as_slice());
            } else {
                let mut occ_nbrs = 0usize;
                let mut dense_nbrs = 0usize;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        if let Some(n_idxs) = grid.get(&(cx + dx, cy + dy)) {
                            occ_nbrs += 1;
                            if n_idxs.len() >= 2 {
                                dense_nbrs += 1;
                            }
                        }
                    }
                }
                let ok = if require_dense_nbrs {
                    dense_nbrs >= 2 || occ_nbrs >= min_nbrs_for_single
                } else {
                    occ_nbrs >= min_nbrs_for_single
                };
                if ok {
                    supported.insert((cx, cy), idxs.as_slice());
                }
            }
        }
        let mut visited: HashSet<(i32, i32)> = HashSet::with_capacity(supported.len());
        let mut best_pts: Vec<usize> = Vec::new();
        for &start in supported.keys() {
            if !visited.insert(start) {
                continue;
            }
            let mut comp_pts = Vec::new();
            let mut q = VecDeque::new();
            q.push_back(start);
            while let Some((cx, cy)) = q.pop_front() {
                if let Some(sl) = supported.get(&(cx, cy)) {
                    comp_pts.extend_from_slice(sl);
                }
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nb = (cx + dx, cy + dy);
                        if supported.contains_key(&nb) && visited.insert(nb) {
                            q.push_back(nb);
                        }
                    }
                }
            }
            if comp_pts.len() > best_pts.len() {
                best_pts = comp_pts;
            }
        }
        best_pts
    };

    // First try strict outlier-cell pruning; if a very sparse clean plane falls short, relax
    // to 1-neighbor support (still discarding isolated distant outliers).
    let mut comp_pts = if dense_mode {
        select_largest_component(3, true)
    } else {
        select_largest_component(2, false)
    };
    if comp_pts.len() < min_inliers {
        comp_pts = select_largest_component(1, false);
    }
    if comp_pts.len() < min_inliers {
        return None;
    }

    // Refit exact 3x3 PCA strictly on the connected supported component.
    let (mean, n, offset, u_axis, v_axis) = fit_pca_plane(points, &comp_pts)?;

    let mut us = Vec::with_capacity(comp_pts.len());
    let mut vs = Vec::with_capacity(comp_pts.len());
    let mut res = Vec::with_capacity(comp_pts.len());
    let mut r_vals = Vec::with_capacity(comp_pts.len());
    let mut g_vals = Vec::with_capacity(comp_pts.len());
    let mut b_vals = Vec::with_capacity(comp_pts.len());
    for &i in &comp_pts {
        let q = points[i].pos - mean;
        us.push(q.dot(u_axis));
        vs.push(q.dot(v_axis));
        res.push((n.dot(points[i].pos) + offset).abs());
        r_vals.push(points[i].color[0]);
        g_vals.push(points[i].color[1]);
        b_vals.push(points[i].color[2]);
    }
    us.sort_by(f64::total_cmp);
    vs.sort_by(f64::total_cmp);
    res.sort_by(f64::total_cmp);
    r_vals.sort_unstable();
    g_vals.sort_unstable();
    b_vals.sort_unstable();

    // Tight 2%-98% bounds on the already-pruned connected component prevent stray edge points
    // from inflating extent while retaining 96%+ of crisp synthetic/real planes.
    let trim = comp_pts.len() / 50;
    let hi = (comp_pts.len() - 1).saturating_sub(trim);
    let u_min = us[trim];
    let u_max = us[hi];
    let v_min = vs[trim];
    let v_max = vs[hi];
    let ext_u = (u_max - u_min).max(1e-3);
    let ext_v = (v_max - v_min).max(1e-3);
    let c_mid = mean + u_axis * (0.5 * (u_min + u_max)) + v_axis * (0.5 * (v_min + v_max));
    let corners = [
        (mean + u_axis * u_min + v_axis * v_min).to_array(),
        (mean + u_axis * u_max + v_axis * v_min).to_array(),
        (mean + u_axis * u_max + v_axis * v_max).to_array(),
        (mean + u_axis * u_min + v_axis * v_max).to_array(),
    ];

    // Measure 2D grid support coverage within the final bounding rectangle.
    let mut occ_cells: HashSet<(i32, i32)> = HashSet::new();
    for &i in &comp_pts {
        let q = points[i].pos - mean;
        let pu = q.dot(u_axis);
        let pv = q.dot(v_axis);
        if pu >= u_min && pu <= u_max && pv >= v_min && pv <= v_max {
            let gx = ((pu - u_min) / cell_size).floor() as i32;
            let gy = ((pv - v_min) / cell_size).floor() as i32;
            occ_cells.insert((gx, gy));
        }
    }
    let nx_cells = ((ext_u / cell_size).ceil() as usize).max(1);
    let ny_cells = ((ext_v / cell_size).ceil() as usize).max(1);
    let support_coverage = (occ_cells.len() as f64 / (nx_cells * ny_cells) as f64).clamp(0.0, 1.0);

    // Measure local density contrast (core `[-tol, +tol]` vs flanking `[tol, 2.5*tol]`) inside
    // this component's 2D footprint to distinguish true planes from volumetric clutter slices.
    let mut n_core = 0usize;
    let mut n_flank = 0usize;
    let half_u = ext_u * 0.5;
    let half_v = ext_v * 0.5;
    let flank_limit = inlier_tol * 2.5;
    for pt in points {
        let dist = (n.dot(pt.pos) + offset).abs();
        if dist <= flank_limit {
            let q = pt.pos - c_mid;
            if q.dot(u_axis).abs() <= half_u && q.dot(v_axis).abs() <= half_v {
                if dist <= inlier_tol {
                    n_core += 1;
                } else {
                    n_flank += 1;
                }
            }
        }
    }
    let density_contrast = (n_core as f64 / 2.0) / (n_flank as f64 / 3.0).max(1.0);
    let median_residual = res[res.len() / 2];
    let p90_residual = res[(res.len() * 9) / 10];

    let score = (comp_pts.len() as f64)
        * (0.35 + 0.65 * support_coverage)
        * density_contrast.clamp(0.5, 3.0)
        * (1.2 - 0.8 * (median_residual / inlier_tol.max(1e-6)).min(1.0));

    Some(PlanarPatch {
        point_indices: comp_pts,
        normal: n,
        offset,
        centroid: c_mid,
        u_axis,
        v_axis,
        extent_uv: [ext_u, ext_v],
        corners,
        median_residual,
        p90_residual,
        color: [
            r_vals[r_vals.len() / 2],
            g_vals[g_vals.len() / 2],
            b_vals[b_vals.len() / 2],
        ],
        support_coverage,
        density_contrast,
        score,
        merged_patches,
    })
}

/// Minimum 2D Euclidean distance between supported grid cell centers of patches `a` and `b`
/// projected into `a`'s `(u_axis, v_axis)` frame (`0.0` if any supported cells overlap).
fn min_supported_cell_gap_2d(
    points: &[ColoredPoint3],
    a: &PlanarPatch,
    b: &PlanarPatch,
    cell_size: f64,
) -> f64 {
    let mut cells_a: HashSet<(i32, i32)> = HashSet::new();
    for &i in &a.point_indices {
        let q = points[i].pos - a.centroid;
        cells_a.insert((
            (q.dot(a.u_axis) / cell_size).floor() as i32,
            (q.dot(a.v_axis) / cell_size).floor() as i32,
        ));
    }
    let mut cells_b: Vec<(i32, i32)> = Vec::new();
    let mut seen_b: HashSet<(i32, i32)> = HashSet::new();
    for &i in &b.point_indices {
        let q = points[i].pos - a.centroid;
        let key = (
            (q.dot(a.u_axis) / cell_size).floor() as i32,
            (q.dot(a.v_axis) / cell_size).floor() as i32,
        );
        if cells_a.contains(&key) {
            return 0.0;
        }
        if seen_b.insert(key) {
            cells_b.push(key);
        }
    }
    let mut best_d2 = f64::INFINITY;
    for &(ax, ay) in &cells_a {
        for &(bx, by) in &cells_b {
            let dx = (ax - bx) as f64;
            let dy = (ay - by) as f64;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
            }
        }
    }
    if best_d2.is_finite() {
        best_d2.sqrt() * cell_size
    } else {
        f64::INFINITY
    }
}

/// Conservatively merge coplanar, contiguous or overlapping supported patches while strictly
/// preserving distinct elevation levels (`offset` gap) and genuine 2D gaps.
fn merge_coplanar_patches(
    points: &[ColoredPoint3],
    mut patches: Vec<PlanarPatch>,
    inlier_tol: f64,
    min_inliers: usize,
    cell_size: f64,
) -> Vec<PlanarPatch> {
    let max_normal_angle_deg = 12.0;
    let merge_plane_tol = (inlier_tol * 1.6).max(0.085);
    let max_cell_gap = cell_size * 1.5;

    let mut changed = true;
    while changed {
        changed = false;
        'outer: for i in 0..patches.len() {
            for j in (i + 1)..patches.len() {
                let pa = &patches[i];
                let pb = &patches[j];
                let ang_deg = pa.normal.dot(pb.normal).abs().clamp(0.0, 1.0).acos().to_degrees();
                if ang_deg > max_normal_angle_deg {
                    continue;
                }
                let d_ba = (pa.normal.dot(pb.centroid) + pa.offset).abs();
                let d_ab = (pb.normal.dot(pa.centroid) + pb.offset).abs();
                if d_ba.max(d_ab) > merge_plane_tol {
                    continue;
                }
                let gap = min_supported_cell_gap_2d(points, pa, pb, cell_size);
                if gap > max_cell_gap {
                    continue;
                }
                // Build candidate merged patch and roll back if residuals degrade (e.g. slight step).
                let mut combined_set: HashSet<usize> =
                    HashSet::with_capacity(pa.point_indices.len() + pb.point_indices.len());
                combined_set.extend(pa.point_indices.iter().copied());
                combined_set.extend(pb.point_indices.iter().copied());
                let mut combined_pts: Vec<usize> = combined_set.into_iter().collect();
                combined_pts.sort_unstable();

                let Some(merged) = build_supported_patch(
                    points,
                    &combined_pts,
                    inlier_tol,
                    min_inliers,
                    cell_size,
                    pa.merged_patches + pb.merged_patches,
                    None,
                ) else {
                    continue;
                };
                if merged.median_residual <= inlier_tol * 0.95
                    && merged.p90_residual <= inlier_tol * 2.15
                {
                    patches[i] = merged;
                    patches.remove(j);
                    changed = true;
                    break 'outer;
                }
            }
        }
    }
    patches
}

/// Suppress weaker near-parallel volumetric cross-slices that intersect or sit right inside
/// an already-accepted stronger surface's supported footprint, while strictly preserving
/// distinct parallel elevation levels lying cleanly on one side.
fn suppress_overlapping_cross_slices(
    points: &[ColoredPoint3],
    mut patches: Vec<PlanarPatch>,
    inlier_tol: f64,
) -> Vec<PlanarPatch> {
    patches.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<PlanarPatch> = Vec::new();
    for p in patches {
        // Drop pure volumetric clutter slices (flat core-vs-flank density and sparse support).
        if p.density_contrast < 1.15 && p.support_coverage < 0.50 {
            continue;
        }
        let mut is_spurious = false;
        for k in &kept {
            let ang_deg = p.normal.dot(k.normal).abs().clamp(0.0, 1.0).acos().to_degrees();
            if ang_deg > 28.0 {
                continue;
            }
            let half_u = k.extent_uv[0] * 0.55;
            let half_v = k.extent_uv[1] * 0.55;
            let mut near_core_count = 0usize;
            let mut pos_in_uv = 0usize;
            let mut neg_in_uv = 0usize;
            let mut in_uv_count = 0usize;
            for &idx in &p.point_indices {
                let pt = points[idx].pos;
                let q = pt - k.centroid;
                if q.dot(k.u_axis).abs() <= half_u && q.dot(k.v_axis).abs() <= half_v {
                    in_uv_count += 1;
                    let signed_d = k.normal.dot(pt) + k.offset;
                    if signed_d.abs() <= inlier_tol * 1.8 {
                        near_core_count += 1;
                    }
                    if signed_d > 0.0 && signed_d <= inlier_tol * 2.5 {
                        pos_in_uv += 1;
                    } else if signed_d < 0.0 && -signed_d <= inlier_tol * 2.5 {
                        neg_in_uv += 1;
                    }
                }
            }
            let total = p.point_indices.len().max(1) as f64;
            let near_frac = near_core_count as f64 / total;
            // Crosses through both sides of plane `k` inside `k`'s UV footprint (spurious tilted slice).
            let crosses_both_sides = in_uv_count * 2 >= p.point_indices.len()
                && pos_in_uv as f64 >= 0.20 * total
                && neg_in_uv as f64 >= 0.20 * total;

            // Symmetric check: because sequential extraction removes `k`'s core points before
            // extracting `p`, a wider tilted halo slice `p` can wrap right through `k`'s core.
            let p_half_u = p.extent_uv[0] * 0.55;
            let p_half_v = p.extent_uv[1] * 0.55;
            let mut k_near_p = 0usize;
            for &idx in &k.point_indices {
                let pt = points[idx].pos;
                let q = pt - p.centroid;
                if q.dot(p.u_axis).abs() <= p_half_u
                    && q.dot(p.v_axis).abs() <= p_half_v
                    && (p.normal.dot(pt) + p.offset).abs() <= inlier_tol * 1.8
                {
                    k_near_p += 1;
                }
            }
            let k_near_frac = k_near_p as f64 / k.point_indices.len().max(1) as f64;

            if near_frac >= 0.35 || crosses_both_sides || k_near_frac >= 0.45 {
                is_spurious = true;
                break;
            }
        }
        if !is_spurious {
            kept.push(p);
        }
    }
    kept
}

/// Local-neighborhood-seeded MSAC + 2D connected-component multi-plane surface extractor on Y-up
/// 3D points, with conservative coplanar patch merging, outlier-bounded extents, and candid
/// ambiguity reporting.
pub fn extract_planar_surfaces(
    points: &[ColoredPoint3],
    max_planes: usize,
    inlier_tol: f64,
    min_inliers: usize,
) -> Vec<ReconstructedSurface> {
    if max_planes == 0 || points.len() < min_inliers.max(24) {
        return Vec::new();
    }
    let cell_size = (inlier_tol * 4.5).clamp(0.18, 0.40);
    let voxel_size = (inlier_tol * 6.0).clamp(0.25, 0.50);
    let raw_budget = (max_planes * 2 + 2).min(16);

    let mut remaining: Vec<usize> = (0..points.len()).collect();
    let mut raw_patches: Vec<PlanarPatch> = Vec::new();
    let mut rng_state = 0xA5A5_1234_5678_9ABCu64 ^ (points.len() as u64);
    let mut next_rand = || -> usize {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rng_state as usize
    };

    for _round in 0..raw_budget {
        let nr = remaining.len();
        if nr < min_inliers {
            break;
        }
        // Build 3D voxel hash over remaining points for local surface-seeded RANSAC trials.
        let mut voxels: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
        for (local_i, &pt_idx) in remaining.iter().enumerate() {
            let p = points[pt_idx].pos;
            let key = (
                (p.x / voxel_size).floor() as i32,
                (p.y / voxel_size).floor() as i32,
                (p.z / voxel_size).floor() as i32,
            );
            voxels.entry(key).or_default().push(local_i);
        }
        let mut pop_keys: Vec<(i32, i32, i32)> = voxels
            .iter()
            .filter_map(|(&k, v)| (v.len() >= 6).then_some(k))
            .collect();
        pop_keys.sort_unstable();

        // Collect MSAC-scored hypotheses (65% local-voxel seeded, 35% global).
        let mut hyps: Vec<(f64, DVec3, f64, Vec<usize>)> = Vec::new();
        let inv_tol2 = 1.0 / (inlier_tol * inlier_tol).max(1e-12);
        let mut local_pool: Vec<usize> = Vec::new();
        for trial in 0..280usize {
            let (i0, i1, i2) = if !pop_keys.is_empty() && trial < 185 {
                let k = pop_keys[next_rand() % pop_keys.len()];
                local_pool.clear();
                if let Some(v) = voxels.get(&k) {
                    local_pool.extend_from_slice(v);
                }
                if local_pool.len() < 12 {
                    for dx in -1..=1 {
                        for dy in -1..=1 {
                            for dz in -1..=1 {
                                if dx == 0 && dy == 0 && dz == 0 {
                                    continue;
                                }
                                if let Some(v) = voxels.get(&(k.0 + dx, k.1 + dy, k.2 + dz)) {
                                    local_pool.extend_from_slice(v);
                                }
                            }
                        }
                    }
                }
                if local_pool.len() < 3 {
                    continue;
                }
                let a = local_pool[next_rand() % local_pool.len()];
                let b = local_pool[next_rand() % local_pool.len()];
                let c = local_pool[next_rand() % local_pool.len()];
                (remaining[a], remaining[b], remaining[c])
            } else {
                (
                    remaining[next_rand() % nr],
                    remaining[next_rand() % nr],
                    remaining[next_rand() % nr],
                )
            };
            if i0 == i1 || i1 == i2 || i0 == i2 {
                continue;
            }
            let p0 = points[i0].pos;
            let p1 = points[i1].pos;
            let p2 = points[i2].pos;
            let n = (p1 - p0).cross(p2 - p0);
            let nl = n.length();
            if nl < 1e-6 {
                continue;
            }
            let mut n = n / nl;
            if n.y.abs() >= 0.72 {
                if n.y < 0.0 {
                    n = -n;
                }
            } else if n.x < 0.0 {
                n = -n;
            }
            let d = -n.dot(p0);
            let mut msac = 0.0f64;
            let mut inl = Vec::new();
            for &idx in &remaining {
                let r = (n.dot(points[idx].pos) + d).abs();
                if r <= inlier_tol {
                    msac += 1.0 - r * r * inv_tol2;
                    inl.push(idx);
                }
            }
            if inl.len() >= min_inliers {
                hyps.push((msac, n, d, inl));
            }
        }
        if hyps.is_empty() {
            break;
        }
        hyps.sort_by(|a, b| b.0.total_cmp(&a.0));

        // Evaluate up to 12 diverse top hypotheses with connected-component support + contrast scoring.
        let mut chosen_planes: Vec<(DVec3, f64)> = Vec::new();
        let mut best_patch: Option<PlanarPatch> = None;
        for (_msac, n, d, inl) in hyps {
            let duplicate = chosen_planes
                .iter()
                .any(|&(cn, cd)| n.dot(cn).abs() > 0.96 && (d - cd).abs() < inlier_tol * 2.0);
            if duplicate {
                continue;
            }
            chosen_planes.push((n, d));
            if let Some(patch) = build_supported_patch(
                points,
                &inl,
                inlier_tol,
                min_inliers,
                cell_size,
                1,
                Some(inlier_tol),
            ) {
                if best_patch.as_ref().is_none_or(|bp| patch.score > bp.score) {
                    best_patch = Some(patch);
                }
            }
            if chosen_planes.len() >= 12 {
                break;
            }
        }

        let Some(winner) = best_patch else {
            break;
        };
        let used: HashSet<usize> = winner.point_indices.iter().copied().collect();
        remaining.retain(|i| !used.contains(i));
        raw_patches.push(winner);
    }

    // Conservatively merge coplanar contiguous/overlapping patches, then suppress spurious cross-slices.
    let merged = merge_coplanar_patches(points, raw_patches, inlier_tol, min_inliers, cell_size);
    let mut final_patches = suppress_overlapping_cross_slices(points, merged, inlier_tol);
    final_patches.truncate(max_planes);

    // Determine lowest clearly-horizontal surface elevation for candid floor vs elevated level labeling.
    let min_horiz_y = final_patches
        .iter()
        .filter(|p| p.normal.y.abs().clamp(0.0, 1.0).acos().to_degrees() <= 15.0)
        .map(|p| p.centroid.y)
        .fold(f64::INFINITY, f64::min);

    let total_pts_f = points.len().max(1) as f64;
    let mut surfaces = Vec::with_capacity(final_patches.len());
    for (idx, p) in final_patches.into_iter().enumerate() {
        let tilt_from_horiz_deg = p.normal.y.abs().clamp(0.0, 1.0).acos().to_degrees();
        let (role, classification_note) = if tilt_from_horiz_deg <= 15.0 {
            let is_lowest_level = min_horiz_y.is_finite() && (p.centroid.y - min_horiz_y) <= 0.15;
            let pts_far_below = points
                .iter()
                .filter(|pt| pt.pos.y < p.centroid.y - 0.35)
                .count() as f64
                / total_pts_f;
            if is_lowest_level && pts_far_below <= 0.25 && p.support_coverage >= 0.35 {
                let mut notes = Vec::new();
                if tilt_from_horiz_deg > 8.0 {
                    notes.push(format!("mild_tilt={tilt_from_horiz_deg:.1}deg"));
                }
                if p.support_coverage < 0.50 {
                    notes.push(format!(
                        "partial_grid_support={:.0}%",
                        p.support_coverage * 100.0
                    ));
                }
                let note = if notes.is_empty() {
                    None
                } else {
                    Some(format!("floor_with_caveats: {}", notes.join("; ")))
                };
                ("floor", note)
            } else if !is_lowest_level {
                (
                    "horizontal_surface",
                    Some(format!(
                        "elevated_horizontal_level: +{:.2} units above lowest horizontal plane; relative scale cannot confirm table vs counter vs ceiling",
                        p.centroid.y - min_horiz_y
                    )),
                )
            } else {
                (
                    "horizontal_surface",
                    Some(format!(
                        "ambiguous_floor_elevation: {:.0}% of scene points lie below this plane (coverage {:.0}%); could be partial floor or elevated surface under relative scale",
                        pts_far_below * 100.0,
                        p.support_coverage * 100.0
                    )),
                )
            }
        } else if tilt_from_horiz_deg >= 75.0 {
            let off_vert = (90.0 - tilt_from_horiz_deg).abs();
            let note = if off_vert > 8.0 || p.support_coverage < 0.45 {
                Some(format!(
                    "wall_with_caveats: tilted {off_vert:.1} deg from vertical; grid support {:.0}%",
                    p.support_coverage * 100.0
                ))
            } else {
                None
            };
            ("wall", note)
        } else if tilt_from_horiz_deg <= 28.0 {
            (
                "ambiguous_surface",
                Some(format!(
                    "ambiguous_horizontal_tilt: normal tilted {tilt_from_horiz_deg:.1} deg from +Y; could be sloped floor, ramp, or noisy horizontal fit"
                )),
            )
        } else if tilt_from_horiz_deg >= 62.0 {
            (
                "ambiguous_surface",
                Some(format!(
                    "ambiguous_vertical_tilt: normal tilted {:.1} deg from vertical; could be slanted wall or noisy vertical fit",
                    90.0 - tilt_from_horiz_deg
                )),
            )
        } else {
            (
                "sloped_surface",
                Some(format!(
                    "oblique_plane: normal tilted {tilt_from_horiz_deg:.1} deg from horizontal"
                )),
            )
        };

        let area = p.extent_uv[0] * p.extent_uv[1];
        surfaces.push(ReconstructedSurface {
            id: format!("plane_{idx}"),
            role: role.to_owned(),
            normal: p.normal.to_array(),
            offset: p.offset,
            centroid: p.centroid.to_array(),
            u_axis: p.u_axis.to_array(),
            v_axis: p.v_axis.to_array(),
            extent_uv: p.extent_uv,
            area,
            corners: p.corners,
            inliers: p.point_indices.len(),
            median_residual: p.median_residual,
            color: p.color,
            merged_patches: p.merged_patches,
            support_coverage: p.support_coverage,
            density_contrast: p.density_contrast,
            classification_note,
        });
    }
    surfaces
}

/// Write a 16-bit PNG depth map (`millimetres_rel = depth * 1000`, clamped to `u16::MAX`).
pub fn write_depth_png_16(dm: &KeyframeDepthMap, path: &Path) -> anyhow::Result<()> {
    let mut raw = vec![0u16; (dm.width * dm.height) as usize];
    for (dst, &z) in raw.iter_mut().zip(dm.depth.iter()) {
        if z > 0.0 && z.is_finite() {
            *dst = (z * 1000.0).clamp(1.0, 65535.0) as u16;
        }
    }
    let img = image::ImageBuffer::<image::Luma<u16>, Vec<u16>>::from_raw(dm.width, dm.height, raw)
        .ok_or_else(|| anyhow::anyhow!("depth image buffer mismatch"))?;
    img.save(path)?;
    Ok(())
}

const DISPLAY_SKIN: f64 = 0.025;

// Sculta rotates around Z before converting (x,y,z) to glTF (x,z,-y).
fn layout_yaw(axis: DVec2) -> f64 {
    (-axis.y).atan2(axis.x).to_degrees()
}

struct DisplayWall {
    centre: DVec2,
    tangent: DVec2,
    width: f64,
    caps: [f64; 2],
}

impl DisplayWall {
    fn overlaps(&self, other: &Self) -> bool {
        let support = |w: &Self, axis: DVec2| {
            (w.width * w.tangent.dot(axis).abs()
                + DISPLAY_SKIN * w.tangent.perp_dot(axis).abs())
                * 0.5
        };
        [self.tangent, other.tangent].into_iter().all(|t| {
            [t, t.perp()].into_iter().all(|axis| {
                (self.centre - other.centre).dot(axis).abs()
                    < support(self, axis) + support(other, axis)
            })
        })
    }

    // Thickening intersecting fitted planes creates coincident horizontal end
    // caps at common floor/ceiling heights. Inset only the conflicting display
    // cap, preserving the surveyed points, plane and opposite end.
    fn inset_shared_caps(&mut self, previous: &[Self]) {
        let intersections: Vec<_> = previous.iter().filter(|w| self.overlaps(w)).collect();
        for (i, direction) in [1.0, -1.0].into_iter().enumerate() {
            while self.caps[1] - self.caps[0] > 0.01
                && intersections.iter().any(|w| (self.caps[i] - w.caps[i]).abs() < 0.0008)
            {
                self.caps[i] += direction * 0.001;
            }
        }
    }
}

/// Emit a native BlueDraft `[layout]` `.bp.toml` scene in Y-up relative units (`units = "m"`)
/// directly from extracted planar surfaces so the user can solve, edit, or build it in BlueDraft.
pub fn emit_starter_blueprint_toml(
    surfaces: &[ReconstructedSurface],
    scale_label: &str,
    path: &Path,
) -> anyhow::Result<()> {
    let mut palette_entries = Vec::new();
    let mut solids = String::new();
    let mut walls = Vec::new();

    for (idx, s) in surfaces.iter().enumerate() {
        let key = format!("p{idx}");
        let hex = format!("{:02x}{:02x}{:02x}", s.color[0], s.color[1], s.color[2]);
        palette_entries.push(format!("{key}=\"{hex}\""));

        let eu = s.extent_uv[0].max(0.05);
        let ev = s.extent_uv[1].max(0.05);
        let horizontal = s.normal[1].abs() >= 0.72;
        let mut centre_y = s.centroid[1];
        let (sizes, yaw_deg) = if horizontal {
            let yaw = layout_yaw(DVec2::new(s.u_axis[0], s.u_axis[2]));
            (format!("{eu:.4},skin,{ev:.4}"), yaw)
        } else {
            // Project the plane's tangent onto XZ for horizontal wall span and yaw.
            let n_xz = DVec2::new(s.normal[0], s.normal[2]);
            let t_xz = if n_xz.length_squared() > 1e-6 {
                let nn = n_xz.normalize();
                DVec2::new(-nn.y, nn.x)
            } else {
                DVec2::X
            };
            let u3 = DVec3::from_array(s.u_axis);
            let v3 = DVec3::from_array(s.v_axis);
            let horiz_span = (u3.x * t_xz.x + u3.z * t_xz.y).abs() * eu
                + (v3.x * t_xz.x + v3.z * t_xz.y).abs() * ev;
            let vert_span = u3.y.abs() * eu + v3.y.abs() * ev;
            let half = vert_span.max(0.05) * 0.5;
            let mut wall = DisplayWall {
                centre: DVec2::new(s.centroid[0], s.centroid[2]),
                tangent: t_xz,
                width: horiz_span.max(0.05),
                caps: [centre_y - half, centre_y + half],
            };
            wall.inset_shared_caps(&walls);
            let [bottom, top] = wall.caps;
            centre_y = (bottom + top) * 0.5;
            let size = format!("{:.4},{:.4},skin", wall.width, top - bottom);
            walls.push(wall);
            (size, layout_yaw(t_xz))
        };
        solids.push_str(&format!(
            ":{}\n{}_{} {} box {} x={:.4} y={:.4} z={:.4} yaw={:.3} r=0\n",
            s.id,
            s.role,
            idx,
            key,
            sizes,
            s.centroid[0],
            centre_y,
            s.centroid[2],
            yaw_deg
        ));
    }

    if palette_entries.is_empty() {
        palette_entries.push("base=\"8e969e\"".to_owned());
        solids.push_str(":fallback\nproxy0 base box 1.0000,skin,1.0000 x=0.0000 y=0.0000 z=0.0000 yaw=0 r=0\n");
    }

    let mut header_notes = String::new();
    for s in surfaces {
        let note = s.classification_note.as_deref().unwrap_or("clear");
        header_notes.push_str(&format!(
            "#   {}: role={} inliers={} merged={} coverage={:.0}% contrast={:.2} note={}\n",
            s.id,
            s.role,
            s.inliers,
            s.merged_patches,
            s.support_coverage * 100.0,
            s.density_contrast,
            note
        ));
    }

    let text = format!(
        "# Auto-generated native BlueDraft layout from offline video SfM reconstruction.\n\
# Coordinate convention: right-handed +Y up; scale = \"{scale_label}\".\n\
# Extracted surfaces:\n\
{header_notes}\
[meta]\n\
name=\"video-reconstructed-scene\"\n\
category=\"set\"\n\
units=\"m\"\n\
[meta.budget]\n\
max_tris=250000\n\
max_draw_calls=512\n\
max_materials=16\n\
max_vram_mb=256\n\
max_texel_density_ratio=2.5\n\
min_decal_px_per_mm=0.5\n\
\n\
[vars]\n\
# Display slab thickness in scene units (relative scale unless calibrated).\n\
# Intersecting display slabs may have a small cap inset to prevent coplanar faces.\n\
skin={DISPLAY_SKIN}\n\
\n\
[layout]\n\
merge_layers=true\n\
lock_faces=true\n\
resolution=1024\n\
palette={{{}}}\n\
solids=\"\"\"\n\
{}\"\"\"\n",
        palette_entries.join(", "),
        solids
    );
    std::fs::write(path, text)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_preserves_xz_direction_and_separates_only_overlapping_caps() {
        let axis = DVec2::new(0.6, 0.8);
        let yaw = layout_yaw(axis).to_radians();
        assert!(DVec2::new(yaw.cos(), -yaw.sin()).distance(axis) < 1e-10);
        let panel = |centre, tangent, top| DisplayWall {
            centre, tangent, width: 2.0, caps: [0.0, top],
        };
        let first = [panel(DVec2::ZERO, axis, 1.9)];
        let mut crossing = panel(DVec2::ZERO, axis.perp(), 1.8);
        crossing.inset_shared_caps(&first);
        assert_eq!(crossing.caps, [0.001, 1.8]);
        let mut separate = panel(axis.perp() * 0.1, axis, 1.9);
        separate.inset_shared_caps(&first);
        assert_eq!(separate.caps, [0.0, 1.9]);
    }

    fn make_horiz_grid(
        x0: f64,
        x1: f64,
        z0: f64,
        z1: f64,
        y: f64,
        nx: usize,
        nz: usize,
        noise_amp: f64,
        color: [u8; 3],
    ) -> Vec<ColoredPoint3> {
        let mut pts = Vec::with_capacity(nx * nz);
        for ix in 0..nx {
            let fx = ix as f64 / (nx.saturating_sub(1).max(1)) as f64;
            let x = x0 + (x1 - x0) * fx;
            for iz in 0..nz {
                let fz = iz as f64 / (nz.saturating_sub(1).max(1)) as f64;
                let z = z0 + (z1 - z0) * fz;
                let n = ((ix * 37 + iz * 17) as f64).sin() * noise_amp;
                pts.push(ColoredPoint3 {
                    pos: DVec3::new(x, y + n, z),
                    color,
                });
            }
        }
        pts
    }

    #[test]
    fn merges_coplanar_contiguous_and_overlapping_patches_conservatively() {
        // Two overlapping/contiguous coplanar horizontal sub-patches on y = 0.0 with mild noise.
        let mut pts = make_horiz_grid(-1.5, 0.1, -1.0, 1.0, 0.0, 14, 14, 0.012, [160, 130, 100]);
        pts.extend(make_horiz_grid(
            -0.1,
            1.5,
            -1.0,
            1.0,
            0.015,
            14,
            14,
            0.012,
            [155, 128, 98],
        ));

        let surfaces = extract_planar_surfaces(&pts, 6, 0.06, 40);
        assert_eq!(
            surfaces.len(),
            1,
            "coplanar overlapping patches must produce 1 unified surface, got {:?}",
            surfaces
                .iter()
                .map(|s| (&s.id, &s.role, s.centroid, s.extent_uv))
                .collect::<Vec<_>>()
        );
        let s = &surfaces[0];
        assert_eq!(s.role, "floor");
        assert!(s.extent_uv[0].max(s.extent_uv[1]) >= 2.6, "expected merged span >= 2.6, got {:?}", s.extent_uv);
        assert!(s.support_coverage >= 0.70, "expected solid coverage, got {}", s.support_coverage);

        // Directly verify conservative merge on two explicitly split contiguous patches.
        let left_pts = make_horiz_grid(-1.5, -0.05, -0.9, 0.9, 0.0, 12, 12, 0.008, [160, 130, 100]);
        let right_pts = make_horiz_grid(0.05, 1.5, -0.9, 0.9, 0.01, 12, 12, 0.008, [160, 130, 100]);
        let split_n = left_pts.len();
        let mut all = left_pts;
        all.extend(right_pts);
        let p_left = build_supported_patch(&all, &(0..split_n).collect::<Vec<_>>(), 0.06, 40, 0.27, 1, None)
            .expect("left patch");
        let p_right = build_supported_patch(&all, &(split_n..all.len()).collect::<Vec<_>>(), 0.06, 40, 0.27, 1, None)
            .expect("right patch");
        let merged = merge_coplanar_patches(&all, vec![p_left, p_right], 0.06, 40, 0.27);
        assert_eq!(merged.len(), 1, "contiguous coplanar patches should merge");
        assert_eq!(merged[0].merged_patches, 2);
    }

    #[test]
    fn preserves_distinct_horizontal_elevation_levels() {
        // Floor at y = 0.0 AND overlapping tabletop directly above at y = 0.75 (100% XZ overlap),
        // plus a lower step at y = 0.24 (4 * inlier_tol) to test tight distinct-level preservation.
        let mut pts = make_horiz_grid(-1.6, 1.6, -1.6, 1.6, 0.0, 16, 16, 0.008, [140, 110, 80]);
        pts.extend(make_horiz_grid(
            -0.8,
            0.8,
            -0.8,
            0.8,
            0.75,
            12,
            12,
            0.008,
            [190, 175, 155],
        ));
        pts.extend(make_horiz_grid(
            0.9,
            1.7,
            -0.8,
            0.8,
            0.24,
            10,
            12,
            0.008,
            [170, 160, 145],
        ));

        let surfaces = extract_planar_surfaces(&pts, 6, 0.06, 40);
        let mut ys: Vec<f64> = surfaces.iter().map(|s| s.centroid[1]).collect();
        ys.sort_by(f64::total_cmp);
        assert_eq!(
            surfaces.len(),
            3,
            "all 3 distinct horizontal levels (0.0, 0.24, 0.75) must be preserved, got ys={ys:?}"
        );
        assert!((ys[0] - 0.0).abs() < 0.05, "floor y mismatch: {ys:?}");
        assert!((ys[1] - 0.24).abs() < 0.05, "step y mismatch: {ys:?}");
        assert!((ys[2] - 0.75).abs() < 0.05, "tabletop y mismatch: {ys:?}");

        let lowest = surfaces
            .iter()
            .min_by(|a, b| a.centroid[1].total_cmp(&b.centroid[1]))
            .unwrap();
        let highest = surfaces
            .iter()
            .max_by(|a, b| a.centroid[1].total_cmp(&b.centroid[1]))
            .unwrap();
        assert_eq!(lowest.role, "floor");
        assert_eq!(highest.role, "horizontal_surface");
        assert!(
            highest
                .classification_note
                .as_deref()
                .unwrap_or_default()
                .contains("elevated_horizontal_level"),
            "expected candid elevated level note, got {:?}",
            highest.classification_note
        );
    }

    #[test]
    fn preserves_genuine_coplanar_gap() {
        // Two coplanar patches on the exact same plane y = 0.0 separated by a 1.6-unit gap in X.
        let mut pts = make_horiz_grid(-2.6, -0.8, -1.0, 1.0, 0.0, 13, 13, 0.008, [150, 120, 90]);
        pts.extend(make_horiz_grid(
            0.8,
            2.6,
            -1.0,
            1.0,
            0.0,
            13,
            13,
            0.008,
            [150, 120, 90],
        ));

        let surfaces = extract_planar_surfaces(&pts, 6, 0.06, 40);
        assert_eq!(
            surfaces.len(),
            2,
            "coplanar islands separated by a 1.6-unit gap must NOT be bridged, got {:?}",
            surfaces
                .iter()
                .map(|s| (s.centroid, s.extent_uv))
                .collect::<Vec<_>>()
        );
        let mut xs: Vec<f64> = surfaces.iter().map(|s| s.centroid[0]).collect();
        xs.sort_by(f64::total_cmp);
        assert!((xs[0] - (-1.7)).abs() < 0.20, "left island centroid mismatch: {xs:?}");
        assert!((xs[1] - 1.7).abs() < 0.20, "right island centroid mismatch: {xs:?}");
        for s in &surfaces {
            assert!(
                s.extent_uv[0].max(s.extent_uv[1]) <= 2.25,
                "island extent unexpectedly bridged gap: {:?}",
                s.extent_uv
            );
        }
    }

    #[test]
    fn limits_unsupported_plane_extent_from_outliers() {
        // Dense 1.8x1.8 floor at y = 0 plus 20 distant coplanar outliers at x in [3.5, 7.5].
        let mut pts = make_horiz_grid(-0.9, 0.9, -0.9, 0.9, 0.0, 15, 15, 0.008, [145, 125, 105]);
        for k in 0..20usize {
            let x = 3.5 + (k as f64) * 0.21;
            let z = ((k * 7) as f64).sin() * 0.5;
            pts.push(ColoredPoint3 {
                pos: DVec3::new(x, 0.0, z),
                color: [145, 125, 105],
            });
        }

        let surfaces = extract_planar_surfaces(&pts, 6, 0.06, 40);
        assert_eq!(surfaces.len(), 1, "distant coplanar outliers must not form a second surface");
        let s = &surfaces[0];
        assert!(
            s.extent_uv[0] <= 2.1 && s.extent_uv[1] <= 2.1,
            "unsupported coplanar outliers inflated extent: {:?}",
            s.extent_uv
        );
        assert!(
            s.centroid[0].abs() <= 0.20,
            "unsupported outliers pulled centroid away from core patch: {:?}",
            s.centroid
        );
    }

    #[test]
    fn suppresses_overlapping_volumetric_cross_slices() {
        // Real floor at y = 0 surrounded by uniform volumetric clutter in y in [-0.14, +0.14].
        let mut pts = make_horiz_grid(-1.8, 1.8, -1.8, 1.8, 0.0, 18, 18, 0.008, [150, 130, 110]);
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut rand01 = || -> f64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state & 0xFFFF) as f64 / 65535.0
        };
        for _ in 0..260 {
            let x = -1.8 + 3.6 * rand01();
            let z = -1.8 + 3.6 * rand01();
            let y = -0.14 + 0.28 * rand01();
            pts.push(ColoredPoint3 {
                pos: DVec3::new(x, y, z),
                color: [120, 115, 110],
            });
        }

        let surfaces = extract_planar_surfaces(&pts, 6, 0.06, 40);
        assert_eq!(
            surfaces.len(),
            1,
            "volumetric clutter around a floor must not spawn stacked duplicate horizontal planes, got {:?}",
            surfaces
                .iter()
                .map(|s| (&s.role, s.centroid, s.normal, s.density_contrast))
                .collect::<Vec<_>>()
        );
        assert_eq!(surfaces[0].role, "floor");
    }

    #[test]
    fn reports_ambiguous_tilt_and_elevation_candidly() {
        // Case A: 22-degree tilted ramp -> must NOT be falsely labeled "floor" or "wall".
        let tilt_rad = 22.0f64.to_radians();
        let mut ramp = Vec::new();
        for ix in 0..14usize {
            let x = -1.2 + 2.4 * (ix as f64 / 13.0);
            for iz in 0..14usize {
                let z = -1.0 + 2.0 * (iz as f64 / 13.0);
                let y = x * tilt_rad.tan();
                ramp.push(ColoredPoint3 {
                    pos: DVec3::new(x, y, z),
                    color: [130, 135, 140],
                });
            }
        }
        let ramp_surfs = extract_planar_surfaces(&ramp, 4, 0.06, 40);
        assert_eq!(ramp_surfs.len(), 1);
        assert_eq!(ramp_surfs[0].role, "ambiguous_surface");
        assert!(
            ramp_surfs[0]
                .classification_note
                .as_deref()
                .unwrap_or_default()
                .contains("ambiguous_horizontal_tilt"),
            "expected candid tilt warning, got {:?}",
            ramp_surfs[0].classification_note
        );

        // Case B: Horizontal plane at y = 0.8 with >30% non-planar scattered scene points far below it.
        let mut pts = make_horiz_grid(-1.2, 1.2, -1.2, 1.2, 0.8, 12, 12, 0.008, [175, 165, 150]);
        let mut state = 0xCAFE_BABE_1111_2222u64;
        let mut rand01 = || -> f64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state & 0xFFFF) as f64 / 65535.0
        };
        for _ in 0..120 {
            pts.push(ColoredPoint3 {
                pos: DVec3::new(
                    -2.0 + 4.0 * rand01(),
                    -0.8 + 1.0 * rand01(),
                    -2.0 + 4.0 * rand01(),
                ),
                color: [90, 85, 80],
            });
        }
        let surfs = extract_planar_surfaces(&pts, 4, 0.06, 40);
        let top = surfs
            .iter()
            .find(|s| (s.centroid[1] - 0.8).abs() < 0.15)
            .expect("expected horizontal surface at y=0.8");
        assert_eq!(
            top.role, "horizontal_surface",
            "plane with substantial geometry below it must not be blindly claimed as floor"
        );
        assert!(
            top.classification_note
                .as_deref()
                .unwrap_or_default()
                .contains("ambiguous_floor_elevation"),
            "expected candid floor-elevation ambiguity note, got {:?}",
            top.classification_note
        );
    }

    #[test]
    fn refuses_merge_across_angle_break_and_emits_layout_notes() {
        // Flat floor on x in [-1.8, 0.0] meeting a 22-degree sloped ramp on x in [0.0, 1.8]
        // right at the x = 0 seam: contiguous in 2D, but 22 deg > 12 deg merge angle limit.
        let mut pts = make_horiz_grid(-1.8, 0.0, -1.0, 1.0, 0.0, 13, 13, 0.006, [150, 130, 110]);
        let slope = 22.0f64.to_radians().tan();
        for ix in 1..=13usize {
            let x = 1.8 * (ix as f64 / 13.0);
            for iz in 0..13usize {
                let z = -1.0 + 2.0 * (iz as f64 / 12.0);
                pts.push(ColoredPoint3 {
                    pos: DVec3::new(x, x * slope, z),
                    color: [130, 135, 145],
                });
            }
        }
        let surfaces = extract_planar_surfaces(&pts, 6, 0.06, 40);
        assert_eq!(
            surfaces.len(),
            2,
            "contiguous flat floor + 22 deg ramp must stay separate, got {:?}",
            surfaces.iter().map(|s| (&s.role, s.normal)).collect::<Vec<_>>()
        );
        assert!(surfaces.iter().any(|s| s.role == "floor"));
        assert!(surfaces.iter().any(|s| s.role == "ambiguous_surface"));

        let tmp = std::env::temp_dir().join(format!("bd-dense-bp-{}.bp.toml", std::process::id()));
        emit_starter_blueprint_toml(&surfaces, "relative", &tmp).expect("emit blueprint");
        let text = std::fs::read_to_string(&tmp).expect("read blueprint");
        let _ = std::fs::remove_file(&tmp);
        assert!(text.contains("ambiguous_horizontal_tilt"));
        assert!(text.contains("[layout]"));
    }
}
