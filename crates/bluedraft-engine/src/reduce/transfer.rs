//! True 3D high-to-low tangent-space normal transfer with BVH cage raycasting,
//! closest-point fallback, 2x2 sub-texel supersampling, bilinear source-map composition,
//! conflict-aware shared/overlapping UV chart handling, and UV gutter padding dilation.
use super::{data, index, Adapter, DVec2, Face, Geometry, V};
use crate::mesh::{closest_point_on_triangle, ray_triangle, Bvh};
use anyhow::{ensure, Context, Result};
use image::{ImageEncoder, RgbImage};
use std::collections::{BTreeMap, HashSet, VecDeque};

#[derive(Default)]
pub(super) struct Maps(BTreeMap<usize, Map>);

const UV_GRID_N: usize = 64;

pub(super) struct HighBvh {
    pub(super) bvh: Bvh,
    face_normals: Vec<V>,
    /// Coarse 64x64 UV acceleration grid of high-poly exterior triangles for grazing-bevel fallback.
    uv_grid: Vec<Vec<usize>>,
    diag: f64,
}

impl HighBvh {
    pub(super) fn build(high: &Geometry) -> Self {
        let mut min = V::splat(f64::INFINITY);
        let mut max = -min;
        for &p in &high.pos {
            min = min.min(p);
            max = max.max(p);
        }
        let diag = if min.x.is_finite() {
            (max - min).length().max(1e-6)
        } else {
            1.0
        };
        let face_normals: Vec<V> = high
            .faces
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|k| high.pos[k]);
                (b - a).cross(c - a).normalize_or_zero()
            })
            .collect();
        let mut uv_grid = vec![Vec::new(); UV_GRID_N * UV_GRID_N];
        if high.uv.len() == high.pos.len() {
            let gn = UV_GRID_N as f64;
            for (ti, &t) in high.faces.iter().enumerate() {
                let [a, b, c] = t.map(|k| high.uv[k]);
                let lo = a.min(b).min(c) * gn;
                let hi = a.max(b).max(c) * gn;
                let x0 = (lo.x.floor() as isize).clamp(0, (UV_GRID_N - 1) as isize) as usize;
                let y0 = (lo.y.floor() as isize).clamp(0, (UV_GRID_N - 1) as isize) as usize;
                let x1 = (hi.x.floor() as isize).clamp(0, (UV_GRID_N - 1) as isize) as usize;
                let y1 = (hi.y.floor() as isize).clamp(0, (UV_GRID_N - 1) as isize) as usize;
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        uv_grid[y * UV_GRID_N + x].push(ti);
                    }
                }
            }
        }
        let bvh = Bvh::build(&high.pos, &high.faces);
        Self {
            bvh,
            face_normals,
            uv_grid,
            diag,
        }
    }

    /// Project a low-poly 3D point `p` (with shading normal `n_low` and UV `p_uv`) onto the
    /// high-poly exterior surface using UV-chart-consistent bidirectional cage raycasting along
    /// `+-n_low`, falling back to UV-consistent closest-point and then local 2D UV containment.
    fn project(
        &self,
        high: &Geometry,
        p: V,
        n_low: V,
        p_uv: DVec2,
        max_uv_dist: f64,
        max_cage: f64,
    ) -> Option<(usize, V)> {
        let dir = -n_low;
        let orig = p + n_low * max_cage;
        let inv_dir = V::new(
            if dir.x.abs() > 1e-12 { 1.0 / dir.x } else { f64::INFINITY },
            if dir.y.abs() > 1e-12 { 1.0 / dir.y } else { f64::INFINITY },
            if dir.z.abs() > 1e-12 { 1.0 / dir.z } else { f64::INFINITY },
        );
        let max_ray = max_cage * 2.0;
        let max_uv_d2 = max_uv_dist * max_uv_dist;
        let has_uv = high.uv.len() == high.pos.len();

        let mut best_ray_score = f64::INFINITY;
        let mut best_ray_hit: Option<(usize, V)> = None;

        if !self.bvh.nodes.is_empty() {
            let mut stack = [0usize; 64];
            let mut sp = 1usize;
            while sp > 0 {
                sp -= 1;
                let ni = stack[sp];
                let node = &self.bvh.nodes[ni];
                if !node.aabb.ray_intersects(orig, inv_dir, max_ray) {
                    continue;
                }
                if node.is_leaf() {
                    for &ti in &self.bvh.tri_indices[node.tri_range()] {
                        if self.face_normals[ti].dot(n_low) < 0.45 {
                            continue;
                        }
                        let tri = high.faces[ti];
                        let [a, b, c] = tri.map(|k| high.pos[k]);
                        if let Some(t) = ray_triangle(orig, dir, a, b, c) {
                            if t >= 0.0 && t <= max_ray {
                                let d = (t - max_cage).abs();
                                if d >= best_ray_score {
                                    continue;
                                }
                                let hit_p = orig + dir * t;
                                if let Some(w) = bary3d(hit_p, a, b, c) {
                                    let uv_pen = if has_uv {
                                        let uvh = high.uv[tri[0]] * w.x
                                            + high.uv[tri[1]] * w.y
                                            + high.uv[tri[2]] * w.z;
                                        let uvd2 = uvh.distance_squared(p_uv);
                                        if uvd2 > max_uv_d2 {
                                            continue;
                                        }
                                        uvd2.sqrt() / max_uv_dist.max(1e-6) * max_cage * 0.20
                                    } else {
                                        0.0
                                    };
                                    let nh = (high.normals[tri[0]] * w.x
                                        + high.normals[tri[1]] * w.y
                                        + high.normals[tri[2]] * w.z)
                                        .normalize_or_zero();
                                    if nh.dot(n_low) < 0.40 {
                                        continue;
                                    }
                                    let score = d + uv_pen;
                                    if score < best_ray_score {
                                        best_ray_score = score;
                                        best_ray_hit = Some((ti, w));
                                    }
                                }
                            }
                        }
                    }
                } else if sp + 2 <= stack.len() {
                    stack[sp] = node.right_child();
                    stack[sp + 1] = crate::mesh::BvhNode::left_child(ni);
                    sp += 2;
                }
            }
        }
        if best_ray_hit.is_some() {
            return best_ray_hit;
        }

        // UV-consistent bounded closest-point fallback for bevel corners / grazing transitions.
        let mut best_d2 = max_cage * max_cage * 2.25;
        let mut best_cp: Option<(usize, V)> = None;
        if !self.bvh.nodes.is_empty() {
            let mut stack = [0usize; 64];
            let mut sp = 1usize;
            while sp > 0 {
                sp -= 1;
                let ni = stack[sp];
                let node = &self.bvh.nodes[ni];
                if node.aabb.dist_sq_to_point(p) >= best_d2 {
                    continue;
                }
                if node.is_leaf() {
                    for &ti in &self.bvh.tri_indices[node.tri_range()] {
                        if self.face_normals[ti].dot(n_low) < 0.40 {
                            continue;
                        }
                        let tri = high.faces[ti];
                        let [a, b, c] = tri.map(|k| high.pos[k]);
                        let q = closest_point_on_triangle(p, a, b, c);
                        let d2 = q.distance_squared(p);
                        if d2 < best_d2 {
                            if let Some(w) = bary3d(q, a, b, c) {
                                if has_uv {
                                    let uvh = high.uv[tri[0]] * w.x
                                        + high.uv[tri[1]] * w.y
                                        + high.uv[tri[2]] * w.z;
                                    if uvh.distance_squared(p_uv) > max_uv_d2 {
                                        continue;
                                    }
                                }
                                let nh = (high.normals[tri[0]] * w.x
                                    + high.normals[tri[1]] * w.y
                                    + high.normals[tri[2]] * w.z)
                                    .normalize_or_zero();
                                if nh.dot(n_low) < 0.35 {
                                    continue;
                                }
                                best_d2 = d2;
                                best_cp = Some((ti, w));
                            }
                        }
                    }
                } else if sp + 2 <= stack.len() {
                    let left = crate::mesh::BvhNode::left_child(ni);
                    let right = node.right_child();
                    let dl = self.bvh.nodes[left].aabb.dist_sq_to_point(p);
                    let dr = self.bvh.nodes[right].aabb.dist_sq_to_point(p);
                    if dl < dr {
                        stack[sp] = right;
                        stack[sp + 1] = left;
                    } else {
                        stack[sp] = left;
                        stack[sp + 1] = right;
                    }
                    sp += 2;
                }
            }
        }
        if best_cp.is_some() {
            return best_cp;
        }

        // Final UV-chart containment fallback for sharp bevel lips where 3D projection missed.
        if has_uv {
            let gx = ((p_uv.x * UV_GRID_N as f64).floor() as isize)
                .clamp(0, (UV_GRID_N - 1) as isize) as usize;
            let gy = ((p_uv.y * UV_GRID_N as f64).floor() as isize)
                .clamp(0, (UV_GRID_N - 1) as isize) as usize;
            let mut best_uv_d2 = f64::INFINITY;
            let mut best_uv_hit = None;
            for &ti in &self.uv_grid[gy * UV_GRID_N + gx] {
                let tri = high.faces[ti];
                if let Some(w) = bary_uv(high.uv[tri[0]], high.uv[tri[1]], high.uv[tri[2]], p_uv) {
                    let p_h = high.pos[tri[0]] * w.x
                        + high.pos[tri[1]] * w.y
                        + high.pos[tri[2]] * w.z;
                    let d2 = p_h.distance_squared(p);
                    if d2 < best_uv_d2 {
                        best_uv_d2 = d2;
                        best_uv_hit = Some((ti, w));
                    }
                }
            }
            return best_uv_hit;
        }
        None
    }
}

struct Map {
    source: RgbImage,
    image: RgbImage,
    occupied: Vec<bool>,
    baked_sum: Vec<V>,
    baked_w: Vec<f64>,
    first_n: Vec<V>,
    conflict: Vec<bool>,
    dirty: bool,
}

impl Map {
    fn new(image: RgbImage) -> Self {
        let n = image.width() as usize * image.height() as usize;
        Self {
            source: image.clone(),
            image,
            occupied: vec![false; n],
            baked_sum: vec![V::ZERO; n],
            baked_w: vec![0.0; n],
            first_n: vec![V::ZERO; n],
            conflict: vec![false; n],
            dirty: false,
        }
    }

    fn accumulate(&mut self, idx: usize, n: V, w: f64) {
        if self.conflict[idx] {
            return;
        }
        if self.baked_w[idx] == 0.0 {
            self.first_n[idx] = n;
            self.baked_sum[idx] = n * w;
            self.baked_w[idx] = w;
        } else if n.dot(self.first_n[idx]) > 0.85 {
            self.baked_sum[idx] += n * w;
            self.baked_w[idx] += w;
        } else {
            // Incompatible shared/overlapping UV chart — keep original source texel intact.
            self.conflict[idx] = true;
            self.baked_w[idx] = 0.0;
            self.baked_sum[idx] = V::ZERO;
        }
    }

    fn transfer(&mut self, g: &Geometry, original: &Geometry, hbvh: &HighBvh) -> Result<usize> {
        ensure!(
            g.uv.len() == g.pos.len()
                && g.normals.len() == g.pos.len()
                && g.tangents.len() == g.pos.len(),
            "normal transfer requires UV0, normals and tangents"
        );
        ensure!(
            g.uv.iter()
                .all(|uv| uv.min_element() >= -1e-6 && uv.max_element() <= 1.000001),
            "use a packed 0..1 atlas"
        );
        let w = self.image.width() as usize;
        let h = self.image.height() as usize;
        let size = DVec2::new(w as f64, h as f64);

        let unchanged: HashSet<Face> = original.faces.iter().copied().collect();
        const SS_OFFSETS: [(f64, f64); 4] = [
            (0.25, 0.25),
            (0.75, 0.25),
            (0.25, 0.75),
            (0.75, 0.75),
        ];

        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(16)
            .max(1);
        let chunk_len = ((g.faces.len() + threads - 1) / threads).max(64);

        struct ChunkOut {
            occupied: Vec<usize>,
            samples: Vec<(usize, V, f64)>,
        }

        let source_ref = &self.source;
        let decode_px = |x: usize, y: usize| -> V {
            let sw = source_ref.width() as usize;
            let raw = source_ref.as_raw();
            let o = (y * sw + x) * 3;
            let v = V::new(raw[o] as f64, raw[o + 1] as f64, raw[o + 2] as f64) / 127.5 - V::ONE;
            if v.length_squared() < 0.25 || v.z <= 0.0 {
                V::Z
            } else {
                v.normalize()
            }
        };
        let sample_src = |uv: DVec2| -> V {
            let sw = source_ref.width() as usize;
            let sh = source_ref.height() as usize;
            if sw == 0 || sh == 0 {
                return V::Z;
            }
            let fx = (uv.x.clamp(0.0, 1.0) * sw as f64 - 0.5).clamp(0.0, (sw - 1) as f64);
            let fy = (uv.y.clamp(0.0, 1.0) * sh as f64 - 0.5).clamp(0.0, (sh - 1) as f64);
            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let y1 = (y0 + 1).min(sh - 1);
            let tx = fx - x0 as f64;
            let ty = fy - y0 as f64;
            let top = decode_px(x0, y0) * (1.0 - tx) + decode_px(x1, y0) * tx;
            let bot = decode_px(x0, y1) * (1.0 - tx) + decode_px(x1, y1) * tx;
            let out = (top * (1.0 - ty) + bot * ty).normalize_or_zero();
            if out.length_squared() < 0.25 || out.z <= 0.0 {
                V::Z
            } else {
                out
            }
        };

        let unchanged_ref = &unchanged;
        let sample_ref = &sample_src;
        let decode_ref = &decode_px;
        let chunk_results: Vec<ChunkOut> = std::thread::scope(|scope| {
            let handles: Vec<_> = g
                .faces
                .chunks(chunk_len)
                .map(|chunk| {
                    scope.spawn(move || {
                        let mut out = ChunkOut {
                            occupied: Vec::new(),
                            samples: Vec::new(),
                        };
                        for &t in chunk {
                            let [a_uv, b_uv, c_uv] = t.map(|i| g.uv[i]);
                            let lo = a_uv.min(b_uv).min(c_uv) * size;
                            let hi = a_uv.max(b_uv).max(c_uv) * size;
                            let x0 = (lo.x.floor() as isize).clamp(0, (w - 1) as isize) as usize;
                            let y0 = (lo.y.floor() as isize).clamp(0, (h - 1) as isize) as usize;
                            let x1 = (hi.x.ceil() as isize).clamp(0, (w - 1) as isize) as usize;
                            let y1 = (hi.y.ceil() as isize).clamp(0, (h - 1) as isize) as usize;

                            let is_unchanged = unchanged_ref.contains(&t)
                                && t.iter().all(|&k| {
                                    g.pos[k] == original.pos[k]
                                        && g.normals[k] == original.normals[k]
                                        && g.tangents[k] == original.tangents[k]
                                        && g.uv[k] == original.uv[k]
                                });
                            if is_unchanged {
                                for y in y0..=y1 {
                                    for x in x0..=x1 {
                                        let p = DVec2::new(x as f64 + 0.5, y as f64 + 0.5) / size;
                                        if bary_uv(a_uv, b_uv, c_uv, p).is_some() {
                                            out.occupied.push(y * w + x);
                                        }
                                    }
                                }
                                continue;
                            }

                            let [p0, p1, p2] = t.map(|i| g.pos[i]);
                            let edge_max = (p1 - p0)
                                .length()
                                .max((p2 - p1).length())
                                .max((p0 - p2).length());
                            // Local triangle-scaled cage prevents rays on thin mechanical rims/walls
                            // from punching through to unrelated neighboring surfaces.
                            let max_cage = (edge_max * 0.45)
                                .clamp(hbvh.diag * 0.0005, hbvh.diag * 0.010);
                            let uv_edge_max = (b_uv - a_uv)
                                .length()
                                .max((c_uv - b_uv).length())
                                .max((a_uv - c_uv).length());
                            let max_uv_dist = (uv_edge_max * 2.5).max(0.020);

                            for y in y0..=y1 {
                                for x in x0..=x1 {
                                    let idx = y * w + x;
                                    let center_uv = DVec2::new(x as f64 + 0.5, y as f64 + 0.5) / size;
                                    let n_src_exact = decode_ref(x, y);
                                    let mut sum = V::ZERO;
                                    let mut hits = 0u32;
                                    let mut frame_changed = false;
                                    let mut covered = false;
                                    for &(ox, oy) in &SS_OFFSETS {
                                        let p_uv = DVec2::new(x as f64 + ox, y as f64 + oy) / size;
                                        let Some(q) = bary_uv(a_uv, b_uv, c_uv, p_uv) else {
                                            continue;
                                        };
                                        covered = true;
                                        let Some(low_frame) = frame(g, t, q) else {
                                            continue;
                                        };
                                        let p_low = p0 * q.x + p1 * q.y + p2 * q.z;
                                        let n_low = low_frame.z_axis;
                                        let Some((src_ti, sw)) = hbvh.project(
                                            original,
                                            p_low,
                                            n_low,
                                            p_uv,
                                            max_uv_dist,
                                            max_cage,
                                        ) else {
                                            continue;
                                        };
                                        let src_tri = original.faces[src_ti];
                                        let Some(high_frame) = frame(original, src_tri, sw) else {
                                            continue;
                                        };
                                        let uv_h = original.uv[src_tri[0]] * sw.x
                                            + original.uv[src_tri[1]] * sw.y
                                            + original.uv[src_tri[2]] * sw.z;
                                        let uv_shift_px = ((uv_h - p_uv) * size).length();
                                        let same_frame = low_frame.z_axis.dot(high_frame.z_axis) > 0.9999
                                            && low_frame.x_axis.dot(high_frame.x_axis) > 0.9999;
                                        if !same_frame || uv_shift_px > 0.35 {
                                            frame_changed = true;
                                        }
                                        // Use exact source texel when UV stayed aligned to avoid
                                        // 2x2 sub-texel Gaussian blur softening crisp micro-normals.
                                        let n_src = if uv_shift_px <= 0.35
                                            && ((uv_h - center_uv) * size).length() <= 0.75
                                        {
                                            n_src_exact
                                        } else {
                                            sample_ref(uv_h)
                                        };
                                        let n_world = (high_frame * n_src).normalize_or_zero();
                                        let mut n_baked =
                                            (low_frame.transpose() * n_world).normalize_or_zero();
                                        if n_baked.length_squared() < 0.25 {
                                            continue;
                                        }
                                        if n_baked.z < 0.15 {
                                            n_baked.z = 0.15;
                                            n_baked = n_baked.normalize();
                                        }
                                        sum += n_baked;
                                        hits += 1;
                                    }
                                    if covered {
                                        out.occupied.push(idx);
                                    }
                                    if hits > 0 && frame_changed {
                                        let avg = sum.normalize_or_zero();
                                        if avg.length_squared() >= 0.25 {
                                            out.samples.push((idx, avg, hits as f64 * 0.25));
                                        }
                                    }
                                }
                            }
                        }
                        out
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let mut count = 0usize;
        for chunk in chunk_results {
            for idx in chunk.occupied {
                self.occupied[idx] = true;
            }
            for (idx, avg, wt) in chunk.samples {
                self.accumulate(idx, avg, wt);
                self.dirty = true;
                count += 1;
            }
        }
        Ok(count)
    }

    /// Finalize accumulated normals into RGB8 pixels and run 4-pixel UV seam gutter dilation
    /// into uncovered atlas margin pixels only (never overwriting any surviving triangle's texel).
    fn finalize(&mut self) -> bool {
        if !self.dirty {
            return false;
        }
        let w = self.image.width() as usize;
        let h = self.image.height() as usize;
        let n = w * h;
        let mut any_changed = false;
        let mut seed_queue: VecDeque<(usize, usize, u8)> = VecDeque::new();
        let mut written = vec![false; n];
        let raw = self.image.as_mut();

        for i in 0..n {
            if self.baked_w[i] > 0.0 && !self.conflict[i] {
                let v = self.baked_sum[i].normalize_or_zero();
                if v.length_squared() >= 0.25 && v.z > 0.0 {
                    let value = v
                        .to_array()
                        .map(|x| ((x + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8);
                    let pixel = &mut raw[3 * i..3 * i + 3];
                    if value != pixel {
                        pixel.copy_from_slice(&value);
                        any_changed = true;
                    }
                    written[i] = true;
                    seed_queue.push_back((i % w, i / w, 0));
                }
            }
        }

        // 4-ring BFS UV gutter padding so bilinear/mip filtering never bleeds stale seam normals.
        const MAX_PAD: u8 = 4;
        const DIRS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
        while let Some((x, y, dist)) = seed_queue.pop_front() {
            if dist >= MAX_PAD {
                continue;
            }
            let src_i = y * w + x;
            let src_rgb = [raw[3 * src_i], raw[3 * src_i + 1], raw[3 * src_i + 2]];
            for &(dx, dy) in &DIRS {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let ni = ny as usize * w + nx as usize;
                if self.occupied[ni] || written[ni] {
                    continue;
                }
                written[ni] = true;
                let dst = &mut raw[3 * ni..3 * ni + 3];
                if dst != src_rgb {
                    dst.copy_from_slice(&src_rgb);
                    any_changed = true;
                }
                seed_queue.push_back((nx as usize, ny as usize, dist + 1));
            }
        }
        any_changed
    }
}

fn bary_uv(a: DVec2, b: DVec2, c: DVec2, p: DVec2) -> Option<V> {
    let e = b - a;
    let f = c - a;
    let denom = e.perp_dot(f);
    if denom.abs() < 1e-18 {
        return None;
    }
    let u = (p - a).perp_dot(f) / denom;
    let v = e.perp_dot(p - a) / denom;
    let w = V::new(1.0 - u - v, u, v);
    (w.min_element() >= -1e-6).then_some(w)
}

fn bary3d(p: V, a: V, b: V, c: V) -> Option<V> {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-24 {
        return None;
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let u = 1.0 - v - w;
    Some(V::new(u.clamp(0.0, 1.0), v.clamp(0.0, 1.0), w.clamp(0.0, 1.0)))
}

fn frame(g: &Geometry, t: Face, q: V) -> Option<glam::DMat3> {
    let [a, b, c] = t.map(|i| g.normals[i]);
    let n = (a * q.x + b * q.y + c * q.z).try_normalize()?;
    let [a, b, c] = t.map(|i| V::from_slice(&g.tangents[i][..3]));
    let raw = a * q.x + b * q.y + c * q.z;
    let u = (raw - n * n.dot(raw)).try_normalize()?;
    let v = n.cross(u) * g.tangents[t[0]][3].signum();
    Some(glam::DMat3::from_cols(u, v, n))
}

impl Adapter<'_> {
    pub(super) fn preload_normal_map(&self, material: usize) -> Result<(usize, RgbImage)> {
        let n = &self.root["materials"][material]["normalTexture"];
        ensure!(
            n.get("scale").is_none_or(|s| s.as_f64() == Some(1.))
                && n.get("texCoord").is_none_or(|s| s.as_u64() == Some(0)),
            "normal transfer requires unit scale and UV0"
        );
        let tex = index(&n["index"]).context("need an embedded normal atlas")?;
        let img = index(&self.root["textures"][tex]["source"])?;
        let im = &self.root["images"][img];
        let view = index(&im["bufferView"])?;
        ensure!(
            im["mimeType"] == "image/png" && self.refs[view] == 1,
            "use a dedicated embedded normal PNG"
        );
        for m in self.root["materials"].as_array().context("materials")? {
            for ptr in [
                "/emissiveTexture/index",
                "/occlusionTexture/index",
                "/pbrMetallicRoughness/baseColorTexture/index",
                "/pbrMetallicRoughness/metallicRoughnessTexture/index",
            ] {
                if let Some(t) = m.pointer(ptr) {
                    ensure!(
                        index(&self.root["textures"][index(t)?]["source"])? != img,
                        "normal map aliases a colour or channel atlas"
                    );
                }
            }
        }
        let bytes = data(&self.root["bufferViews"][view], self.bin)?;
        let reader = image::ImageReader::with_format(
            std::io::Cursor::new(bytes),
            image::ImageFormat::Png,
        );
        let (w, h) = reader.into_dimensions()?;
        ensure!(
            (w as u64) * (h as u64) <= 4096 * 4096,
            "normal atlas exceeds 16 megapixels"
        );
        let image =
            image::load_from_memory_with_format(bytes, image::ImageFormat::Png)?.into_rgb8();
        Ok((view, image))
    }

    pub(super) fn seed_normal_map(&mut self, view: usize, image: RgbImage) {
        self.maps.0.entry(view).or_insert_with(|| Map::new(image));
    }

    pub(super) fn bake_normals(
        &mut self,
        material: usize,
        g: &Geometry,
        old: &Geometry,
        pre_bvh: Option<&HighBvh>,
    ) -> Result<usize> {
        let n = &self.root["materials"][material]["normalTexture"];
        let tex = index(&n["index"]).context("need an embedded normal atlas")?;
        let img = index(&self.root["textures"][tex]["source"])?;
        let view = index(&self.root["images"][img]["bufferView"])?;
        if !self.maps.0.contains_key(&view) {
            let (v, image) = self.preload_normal_map(material)?;
            self.maps.0.insert(v, Map::new(image));
        }
        let owned_bvh;
        let hbvh = match pre_bvh {
            Some(b) => b,
            None => {
                owned_bvh = HighBvh::build(old);
                &owned_bvh
            }
        };
        self.maps.0.get_mut(&view).unwrap().transfer(g, old, hbvh)
    }

    pub(super) fn finish_maps(&mut self) -> Result<()> {
        for (view, mut map) in std::mem::take(&mut self.maps.0) {
            if !map.finalize() {
                continue;
            }
            let mut png = vec![];
            image::codecs::png::PngEncoder::new(&mut png).write_image(
                &map.image,
                map.image.width(),
                map.image.height(),
                image::ExtendedColorType::Rgb8,
            )?;
            self.updates[view] = Some(png);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_3d_projects_curved_dome_and_pads_uv_gutter() {
        // Low-poly flat quad covering UV [0.25..0.75]^2; high-poly raises the center vertex in +Z
        // with a tilted normal so 3D projection must bake non-flat tangent-space normals AND pad
        // the surrounding UV gutter without overwriting pixels.
        let uv_low = vec![
            DVec2::new(0.25, 0.25),
            DVec2::new(0.75, 0.25),
            DVec2::new(0.75, 0.75),
            DVec2::new(0.25, 0.75),
        ];
        let low = Geometry {
            pos: uv_low.iter().map(|p| p.extend(0.0)).collect(),
            point: (0..4).collect(),
            uv: uv_low.clone(),
            normals: vec![V::Z; 4],
            tangents: vec![[1.0, 0.0, 0.0, 1.0]; 4],
            faces: vec![[0, 1, 2], [0, 2, 3]],
        };
        let mut high = low.clone();
        high.pos.push(V::new(0.5, 0.5, 0.05));
        high.point.push(4);
        high.uv.push(DVec2::new(0.5, 0.5));
        high.normals.push(V::new(0.6, 0.0, 0.8));
        high.tangents.push([1.0, 0.0, 0.0, 1.0]);
        high.faces = vec![[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];

        let flat = image::Rgb([128, 128, 255]);
        let mut m = Map::new(RgbImage::from_pixel(16, 16, flat));
        let hbvh = HighBvh::build(&high);
        assert!(m.transfer(&low, &high, &hbvh).unwrap() > 0);
        assert!(m.finalize());
        // Interior baked pixel near center reflects tilted +X normal (>140).
        assert!(m.image[(8, 8)][0] > 140);
        // Gutter pixel just outside [4..12) got padded from the boundary.
        assert!(m.image[(3, 8)][0] > 128 || m.image[(12, 8)][0] > 128);
    }

    #[test]
    fn shared_conflicting_uv_chart_preserves_original_texel() {
        let uv = vec![
            DVec2::new(0.1, 0.1),
            DVec2::new(0.9, 0.1),
            DVec2::new(0.9, 0.9),
            DVec2::new(0.1, 0.9),
        ];
        let low = Geometry {
            pos: uv.iter().map(|p| p.extend(0.0)).collect(),
            point: (0..4).collect(),
            uv: uv.clone(),
            normals: vec![V::Z; 4],
            tangents: vec![[1.0, 0.0, 0.0, 1.0]; 4],
            faces: vec![[0, 1, 2], [0, 2, 3]],
        };
        let mut high_a = low.clone();
        high_a.normals = vec![V::new(0.6, 0.0, 0.8); 4];
        let mut high_b = low.clone();
        high_b.normals = vec![V::new(-0.6, 0.0, 0.8); 4];

        let flat = image::Rgb([128, 128, 255]);
        let mut m = Map::new(RgbImage::from_pixel(8, 8, flat));
        m.transfer(&low, &high_a, &HighBvh::build(&high_a)).unwrap();
        m.transfer(&low, &high_b, &HighBvh::build(&high_b)).unwrap();
        m.finalize();
        // Conflicting normals on the exact same shared texels should NOT corrupt the atlas.
        assert_eq!(m.image[(4, 4)], flat);
    }
}
