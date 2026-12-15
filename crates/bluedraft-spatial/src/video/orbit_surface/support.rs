//! Exact per-view Z-buffer visibility & optional depth-consistency `support: Vec<u16>` bitset.
//!
//! Bit `k` (`1u16 << k`) is set on triangle `t` iff view `k`:
//! 1. Views `t` front-facing (`dot(outward_normal, dir_to_camera) > 0.12`),
//! 2. Projects `t`'s centroid strictly in front of camera `k` (`p2 > 0`) and inside the image,
//! 3. Sees `t` inside `views[k].mask` (`alpha >= 0.5`),
//! 4. Has an unoccluded line of sight to `t` in the reconstructed mesh's Z-buffer, AND
//! 5. If `views[k].depth` provides a valid measurement at that pixel, agrees with `p2` within
//!    surface depth tolerance (preventing occluded or hallucinated depth layers from claiming support).
//!
//! When `views[k].depth` is `None` (or missing at that pixel), bit `k` records unoccluded
//! front-facing silhouette visibility only — never a depth-measured surface claim.

use super::field::PreparedView;
use glam::{DVec3, Vec2, Vec3};

pub(crate) fn compute_support(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    views: &[PreparedView<'_>],
    voxel_size: f64,
    require_depth_match: bool,
) -> Vec<u16> {
    let n_tri = triangles.len();
    let mut support = vec![0u16; n_tri];
    if n_tri == 0 || views.is_empty() {
        return support;
    }

    // Precompute triangle centroids and outward unit normals once.
    let mut centroids = Vec::with_capacity(n_tri);
    let mut normals = Vec::with_capacity(n_tri);
    for &[a, b, c] in triangles {
        let va = Vec3::from_array(vertices[a as usize]);
        let vb = Vec3::from_array(vertices[b as usize]);
        let vc = Vec3::from_array(vertices[c as usize]);
        centroids.push((va + vb + vc) * (1.0 / 3.0));
        normals.push((vb - va).cross(vc - va).normalize_or_zero());
    }

    // Compute per-view masks independently in parallel, then OR into the u16 bitset.
    let eval_view = |pv: &PreparedView<'_>| -> Vec<bool> {
        let cam = &pv.cam;
        // Cap Z-buffer working resolution at 512px max dimension for fast portable CPU execution.
        let max_d = cam.width.max(cam.height);
        let scale = if max_d > 512 {
            512.0 / max_d as f64
        } else {
            1.0
        };
        let zw = ((cam.width as f64 * scale).round() as usize).max(4);
        let zh = ((cam.height as f64 * scale).round() as usize).max(4);
        let sx = zw as f64 / cam.width as f64;
        let sy = zh as f64 / cam.height as f64;

        let zbuf = project_buffer(vertices, triangles, cam, zw, zh);
        let mut flags = vec![false; n_tri];
        let depth_tol_world = (3.5 * voxel_size).max(1e-4);

        for t in 0..n_tri {
            let n = normals[t];
            if n.length_squared() < 0.25 {
                continue;
            }
            let c = centroids[t];
            let c_d = DVec3::new(c.x as f64, c.y as f64, c.z as f64);
            let to_cam = (cam.center - c_d).normalize_or_zero();
            let cos_inc = to_cam.dot(DVec3::new(n.x as f64, n.y as f64, n.z as f64));
            if cos_inc <= 0.12 {
                continue;
            }
            let Some((u, vv, p2)) = cam.project(c_d.x, c_d.y, c_d.z) else {
                continue;
            };
            if u < 0.0 || vv < 0.0 || u >= cam.width as f64 || vv >= cam.height as f64 {
                continue;
            }
            if pv.sample_mask_alpha(u, vv) < 0.5 {
                continue;
            }

            // Occlusion check in Z-buffer (tolerance accounts for grazing slope & voxel quantization).
            let zx = ((u * sx).floor() as usize).min(zw - 1);
            let zy = ((vv * sy).floor() as usize).min(zh - 1);
            let z_front = zbuf[zy * zw + zx] as f64;
            let occ_tol = (2.2 * voxel_size * cam.r2_norm) / cos_inc.max(0.25);
            if z_front.is_finite() && p2 > z_front + occ_tol {
                continue;
            }

            // Optional depth-consistency gate: if view k has a valid depth reading at (u, v),
            // require the triangle to match that observed depth layer.
            if let Some((d0, _dmin3, djump3)) = pv
                .sample_depth_guarded(u, vv)
                .filter(|_| require_depth_match)
            {
                let err_world = (p2 - d0 as f64).abs() / cam.r2_norm;
                let jump_world = djump3 as f64 / cam.r2_norm;
                let tol = depth_tol_world + (0.25 * jump_world).min(2.0 * depth_tol_world);
                if err_world > tol {
                    continue;
                }
            }

            flags[t] = true;
        }
        flags
    };

    let threads = super::super::workers(views.len());

    let per_view: Vec<Vec<bool>> = if threads > 1 && views.len() >= 2 {
        std::thread::scope(|s| {
            let handles: Vec<_> = views
                .chunks(views.len().div_ceil(threads))
                .map(|batch| s.spawn(move || batch.iter().map(eval_view).collect::<Vec<_>>()))
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        })
    } else {
        views.iter().map(eval_view).collect()
    };

    for (vi, flags) in per_view.iter().enumerate() {
        let bit = 1u16 << vi;
        for (t, &ok) in flags.iter().enumerate() {
            if ok {
                support[t] |= bit;
            }
        }
    }

    support
}

#[inline]
fn rasterize_z(
    zbuf: &mut [f32],
    w: usize,
    h: usize,
    p0: (f32, f32, f32),
    p1: (f32, f32, f32),
    p2: (f32, f32, f32),
) {
    let a = Vec2::new(p0.0, p0.1);
    let b = Vec2::new(p1.0, p1.1);
    let c = Vec2::new(p2.0, p2.1);
    let e0 = b - a;
    let e1 = c - a;
    let det = e0.perp_dot(e1);
    if det.abs() < 1e-6 {
        return;
    }
    let inv_det = 1.0 / det;
    let min_x = a.x.min(b.x).min(c.x).floor().max(0.0) as isize;
    let max_x = a.x.max(b.x).max(c.x).ceil().min((w - 1) as f32) as isize;
    let min_y = a.y.min(b.y).min(c.y).floor().max(0.0) as isize;
    let max_y = a.y.max(b.y).max(c.y).ceil().min((h - 1) as f32) as isize;
    if min_x > max_x || min_y > max_y {
        return;
    }

    // Reciprocal axial depth varies linearly over an image triangle.
    let base = p0.2.recip();
    let dz1 = p1.2.recip() - base;
    let dz2 = p2.2.recip() - base;
    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        let row = y as usize * w;
        for x in min_x..=max_x {
            let p = Vec2::new(x as f32 + 0.5, py) - a;
            let u = p.perp_dot(e1) * inv_det;
            let v = e0.perp_dot(p) * inv_det;
            if u >= -1e-4 && v >= -1e-4 && u + v <= 1.0001 {
                let z = (base + u * dz1 + v * dz2).recip();
                let idx = row + x as usize;
                if z < zbuf[idx] {
                    zbuf[idx] = z;
                }
            }
        }
    }
}

pub(super) fn project_buffer(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    cam: &super::PreparedCamera,
    zw: usize,
    zh: usize,
) -> Vec<f32> {
    let sx = zw as f64 / cam.width as f64;
    let sy = zh as f64 / cam.height as f64;
    let projected: Vec<_> = vertices
        .iter()
        .map(|&[x, y, z]| {
            cam.project(x as f64, y as f64, z as f64)
                .map(|(u, v, d)| ((u * sx) as f32, (v * sy) as f32, d as f32))
        })
        .collect();
    let mut zbuf = vec![f32::INFINITY; zw * zh];
    for &face in triangles {
        if let [Some(a), Some(b), Some(c)] = face.map(|i| projected[i as usize]) {
            rasterize_z(&mut zbuf, zw, zh, a, b, c);
        }
    }
    zbuf
}

/// Compare an output surface to another decoded mask. These are consistency
/// checks conditioned on the same estimated trajectory, never accuracy labels.
pub(super) fn compare(
    vertices: &[[f32; 3]],
    triangles: &[[u32; 3]],
    v: &super::View<'_>,
) -> Option<f32> {
    let cam = super::PreparedCamera::from_view(v, 0).ok()?;
    let scale = (224. / cam.width.max(cam.height) as f64).min(1.);
    let w = ((cam.width as f64 * scale).round() as usize).max(4);
    let h = ((cam.height as f64 * scale).round() as usize).max(4);
    let z = project_buffer(vertices, triangles, &cam, w, h);
    let (mut intersection, mut union) = (0, 0);
    let cols: Vec<_> = (0..w)
        .map(|x| ((2 * x + 1) * cam.width) / (2 * w))
        .collect();
    for (y, row) in z.chunks_exact(w).enumerate() {
        let start = ((2 * y + 1) * cam.height / (2 * h)) * cam.width;
        for (&x, d) in cols.iter().zip(row) {
            let inside = v.mask[start + x] >= 128;
            let pred = d.is_finite();
            intersection += u32::from(pred && inside);
            union += u32::from(pred || inside);
        }
    }
    (union > 0).then(|| intersection as f32 / union as f32)
}
