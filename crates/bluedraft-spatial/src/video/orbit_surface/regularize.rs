//! Constraints for estimated cameras. A short arc has a long, unbounded
//! silhouette cone. Bound its closure from reliable point tracks. Samples
//! used for this regularization never become measured stereo or texture.
use super::field::{PreparedView, Volume};
use glam::{DVec3, Vec3};

mod front;
const GRID: usize = 44;
#[derive(Clone, Copy, Default)]
struct Cell {
    sum: f32,
    weight: f32,
    second: f32,
}
impl Cell {
    fn add(&mut self, z: f32, w: f32) {
        self.weight += w;
        self.sum += z * w;
        self.second += z * z * w;
    }
    fn mean(self) -> f32 {
        self.sum / self.weight.max(1e-6)
    }
}
struct Bound {
    c: Vec3,
    u: Vec3,
    v: Vec3,
    w: Vec3,
    scale: f32,
    front: f32,
    back: f32,
    high: Option<[f32; 3]>,
    map: Vec<[f32; 2]>,
    constraint: Option<front::Front>,
}
fn quantile(a: &mut [f32], q: f32) -> f32 {
    let k = (((a.len() - 1) as f32) * q).round() as usize;
    *a.select_nth_unstable_by(k, f32::total_cmp).1
}
impl Bound {
    fn estimate(
        views: &[PreparedView],
        center: DVec3,
        span: f64,
        points: &[DVec3],
    ) -> Option<Self> {
        let mean = views
            .iter()
            .map(|v| (v.cam.center - center).normalize_or_zero())
            .sum::<DVec3>()
            / views.len() as f64;
        if mean.length() < 0.82 {
            return None;
        }
        let w = mean.normalize();
        let u = DVec3::Y
            .cross(w)
            .try_normalize()
            .unwrap_or_else(|| w.any_orthonormal_vector());
        let v = w.cross(u);
        let mut hull = Self {
            c: center.as_vec3(),
            scale: span as f32,
            u: u.as_vec3(),
            v: v.as_vec3(),
            w: w.as_vec3(),
            front: 0.,
            back: 0.,
            high: None,
            map: vec![[0.; 2]; GRID * GRID],
            constraint: None,
        };
        let mut local = Vec::new();
        for &p in points {
            if (p - center).length() > 0.65 * span {
                continue;
            }
            // Avoid tracks on the floor or crossing in front of the subject.
            let votes = views
                .iter()
                .filter(|s| {
                    let Some((x, y, _)) = s.cam.project(p.x, p.y, p.z) else {
                        return false;
                    };
                    s.sample_sdf_px(x, y).is_some_and(|d| d >= 1.5)
                })
                .count();
            if votes * 4 < views.len() * 3 {
                continue;
            }
            local.push(hull.project(p.as_vec3()));
        }
        if local.len() < 24 {
            return None;
        }
        let mut z = local.iter().map(|p| p.z).collect::<Vec<_>>();
        let far = quantile(&mut z, 0.06);
        let near = quantile(&mut z, 0.97);
        // Back closure is an inference, not a back-surface observation.
        // Admit large uncertainty behind the far tracks and never push a
        // surface towards the camera beyond the silhouette.
        let margin = (near - far).clamp(0.13, 0.42);
        hull.back = (far - margin * 0.58).min(-0.14);
        hull.front = (near + 0.07).max(0.10);
        // On oblique arcs a cap perpendicular to the optical axis becomes
        // a wedge. Use separate horizontal and support-plane bounds if
        // sufficient vertical extent is observed. Both remain inferred.
        let sin = hull.w.y;
        let cos = (1. - sin * sin).max(0.).sqrt();
        let mut horiz = local
            .iter()
            .map(|p| p.z * cos - p.y * sin)
            .collect::<Vec<_>>();
        let mut elev = local
            .iter()
            .map(|p| p.y * cos + p.z * sin)
            .collect::<Vec<_>>();
        let low = quantile(&mut elev, 0.015);
        let rear = quantile(&mut horiz, 0.025);
        if sin > 0.32 && cos > 0.42 && low < -0.18 && rear < -0.03 {
            let pad = (margin * 0.24).max(0.06);
            let top = quantile(&mut elev, 0.995);
            hull.high = Some([rear - pad, (low - pad).min(-0.34), top + pad]);
        }
        let mut grid = vec![Cell::default(); GRID * GRID];
        for p in local {
            if p.z < far - 0.025 || p.z > near + 0.03 {
                continue;
            }
            let x0 = ((p.x + 0.5) * GRID as f32 - 0.5).round() as i32;
            let y0 = ((p.y + 0.5) * GRID as f32 - 0.5).round() as i32;
            for y in (y0 - 6).max(0)..=(y0 + 6).min(GRID as i32 - 1) {
                for x in (x0 - 6).max(0)..=(x0 + 6).min(GRID as i32 - 1) {
                    let dx = (x as f32 + 0.5) / GRID as f32 - 0.5 - p.x;
                    let dy = (y as f32 + 0.5) / GRID as f32 - 0.5 - p.y;
                    let weight = (1. - (dx * dx + dy * dy) / 0.0196).max(0.).powi(2);
                    grid[y as usize * GRID + x as usize].add(p.z, weight);
                }
            }
        }
        for (cell, out) in grid.into_iter().zip(&mut hull.map) {
            if cell.weight <= 0. {
                continue;
            }
            let avg = cell.mean();
            let scatter = (cell.second / cell.weight - avg * avg).max(0.).sqrt();
            // At a discontinuity keep the foreground, and fall back to
            // coarse bounds if the local support is too sparse.
            let strength = ((cell.weight - 0.18) / 0.9).clamp(0., 1.);
            out[0] = strength * (avg + scatter * 1.15 + 0.022 - hull.front).min(0.);
            out[1] = strength * (avg - scatter * 1.5 - margin * 0.95 - hull.back).max(0.);
        }
        hull.constraint = front::Front::build(views, &hull);
        Some(hull)
    }
    fn project(&self, p: Vec3) -> Vec3 {
        let p = (p - self.c) / self.scale;
        Vec3::new(p.dot(self.u), p.dot(self.v), p.dot(self.w))
    }
    fn signed(&self, p: Vec3) -> f32 {
        let p = self.project(p);
        let coord = |q: f32| ((q + 0.5) * GRID as f32 - 0.5).clamp(0., GRID as f32 - 1.001);
        let x = coord(p.x);
        let y = coord(p.y);
        let i = y as usize * GRID + x as usize;
        let tx = x.fract();
        let ty = y.fract();
        let sample = |k: usize| {
            let row = |i: usize| self.map[i][k] * (1. - tx) + self.map[i + 1][k] * tx;
            row(i) * (1. - ty) + row(i + GRID) * ty
        };
        let front = (self.front + sample(0)).min(self.constraint.as_ref().map_or(1., |c| c.at(p)));
        let closure = if let Some([rear, floor, top]) = self.high {
            let sin = self.w.y;
            let cos = self.v.y;
            let y = p.y * cos + p.z * sin;
            let h = p.z * cos - p.y * sin;
            (h - rear).min((y - floor).min(top - y))
        } else {
            p.z - self.back - sample(1)
        };
        (front - p.z).min(closure) * self.scale
    }
}
pub(super) fn condition(
    vol: &mut Volume,
    views: &[PreparedView],
    center: DVec3,
    span: f64,
    points: &[DVec3],
) {
    let [nx, ny, nz] = vol.dims;
    let unit = vol.voxel_size;
    let stride = nx * ny;
    if let Some(hull) = Bound::estimate(views, center, span, points) {
        let origin = DVec3::from_array(vol.origin).as_vec3() + Vec3::splat(0.5 * unit);
        for z in 1..nz - 1 {
            for y in 1..ny - 1 {
                let o = origin + Vec3::new(0., y as f32, z as f32) * unit;
                let start = z * stride + y * nx;
                for x in 1..nx - 1 {
                    let distance = &mut vol.values[start + x];
                    if *distance > -3. * unit {
                        *distance = distance
                            .min(hull.signed(o + Vec3::X * (x as f32 * unit)).max(-3. * unit));
                    }
                }
            }
        }
    }
    let mean = views
        .iter()
        .map(|v| (v.cam.center - center).normalize_or_zero())
        .sum::<DVec3>()
        / views.len() as f64;
    filter(vol, views, mean.length() > 0.7);
}

/// Coherent sub-voxel surface estimates from sparse stereo. Stereo patches
/// often form a broken grid. A scalar-field average removes that imprint.
/// Restrict the change near a clear silhouette and protect long thin runs.
fn filter(vol: &mut Volume, views: &[PreparedView], partial: bool) {
    let [nx, ny, nz] = vol.dims;
    let xy = nx * ny;
    let original = vol.values.clone();
    let mut smooth = original.clone();
    let mut temp = original.clone();
    // Two binomial passes give a one-voxel standard deviation.
    for _ in 0..if partial { 4 } else { 2 } {
        for d in [1, nx, xy] {
            let n = original.len() - d;
            for i in d..n {
                temp[i] = smooth[i] * 0.5 + (smooth[i - d] + smooth[i + d]) * 0.25;
            }
            std::mem::swap(&mut smooth, &mut temp);
        }
    }
    let unit = vol.voxel_size;
    let p0 = DVec3::from_array(vol.origin) + DVec3::splat(unit as f64 * 0.5);
    for z in 1..nz - 1 {
        for y in 1..ny - 1 {
            let start = z * xy + y * nx;
            for x in 1..nx - 1 {
                let i = start + x;
                let old = original[i];
                let new = smooth[i];
                if old < -3. * unit || (new - old).abs() < unit * 0.05 {
                    continue;
                }
                if old < -unit && new < 0. || old > unit && new > 0. {
                    continue;
                }
                let p = p0 + DVec3::new(x as f64, y as f64, z as f64) * unit as f64;
                let mut near = 0;
                for s in views {
                    if let Some((u, v, _)) = s.cam.project(p.x, p.y, p.z) {
                        if s.sample_sdf_px(u, v).is_some_and(|d| d.abs() < 5.) {
                            near += 1;
                            if near * 3 >= views.len() {
                                break;
                            }
                        }
                    }
                }
                let amount = if near * 3 >= views.len() {
                    0.
                } else if partial {
                    0.96
                } else {
                    0.78
                };
                vol.values[i] = old + amount * (new - old);
            }
        }
    }
}
