//! Conservative space carving for short arcs. Accumulate triangulated
//! depths from separate frames in the same virtual camera. A covered bin
//! votes once per frame. No interpolated sample becomes a stereo observation.
use super::{Bound, PreparedView};
use glam::{DMat3, DVec3, Vec3};
const N: usize = 64;
const EMPTY: f32 = -1.;

pub(super) struct Front {
    distance: f32,
    limits: Vec<f32>,
}

fn bin(p: Vec3, distance: f32) -> (f32, f32) {
    let k = N as f32 * distance / (distance - p.z).max(0.05);
    (
        k * p.x + (N as f32 - 1.) * 0.5,
        k * p.y + (N as f32 - 1.) * 0.5,
    )
}

impl Front {
    pub(super) fn build(views: &[PreparedView], bound: &Bound) -> Option<Self> {
        let mut ranges = views
            .iter()
            .map(|v| bound.project(v.cam.center.as_vec3()).z)
            .collect::<Vec<_>>();
        let distance = super::quantile(&mut ranges, 0.5);
        if distance < 0.85 {
            return None;
        }
        let mut maps = vec![];
        for view in views {
            let Some(depth) = view.depth else { continue };
            let c = &view.cam;
            let [a, b, d] = c.p.map(|m| DVec3::new(m[0], m[1], m[2]));
            let inv = DMat3::from_cols(a, b, d).transpose().inverse();
            if !inv.is_finite() {
                continue;
            }
            let mut top = vec![EMPTY; N * N];
            for (i, &z) in depth.iter().enumerate() {
                if z <= 0. || !z.is_finite() {
                    continue;
                }
                let uv = DVec3::new((i % c.width) as f64 + 0.5, (i / c.width) as f64 + 0.5, 1.);
                let p = bound.project((c.center + (inv * uv) * z as f64).as_vec3());
                if !p.is_finite() || p.abs().max_element() > 0.5 {
                    continue;
                }
                let (u, v) = bin(p, distance);
                let (x, y) = (u.round() as i32, v.round() as i32);
                if (0..N as i32).contains(&x) && (0..N as i32).contains(&y) {
                    let k = y as usize * N + x as usize;
                    top[k] = top[k].max(p.z);
                }
            }
            maps.push(top);
        }
        if maps.len() < 3 {
            return None;
        }
        let mut limits = vec![bound.front; N * N];
        let mut strength = vec![0f32; N * N];
        let mut count = 0;
        for y in 4..N - 4 {
            for x in 4..N - 4 {
                let k = y * N + x;
                let mut votes = [EMPTY; 16];
                let mut n = 0;
                for map in &maps {
                    let mut nearest = EMPTY;
                    for row in (y - 2)..=(y + 2) {
                        for &v in &map[row * N + x - 2..=row * N + x + 2] {
                            nearest = nearest.max(v)
                        }
                    }
                    if nearest > EMPTY {
                        votes[n] = nearest;
                        n += 1
                    }
                }
                if n < 3 {
                    continue;
                }
                let v = &mut votes[..n];
                v.sort_unstable_by(f32::total_cmp);
                let median = v[n / 2];
                let robust = v[n * 3 / 4];
                if robust - v[n / 4] > 0.08 {
                    continue;
                }
                limits[k] = (robust + 0.008 + (robust - median)).min(bound.front);
                strength[k] = 1.;
                count += 1;
            }
        }
        if count < 50 {
            return None;
        }
        let limits = interpolate(limits, &strength, bound.front);
        Some(Front { distance, limits })
    }
    pub(super) fn at(&self, p: Vec3) -> f32 {
        let (x, y) = bin(p, self.distance);
        if x < 1. || y < 1. || x > N as f32 - 2. || y > N as f32 - 2. {
            return 1.;
        }
        let i = y as usize * N + x as usize;
        let r = |a: usize| self.limits[a] * (1. - x.fract()) + self.limits[a + 1] * x.fract();
        r(i) * (1. - y.fract()) + r(i + N) * y.fract()
    }
}

fn interpolate(limits: Vec<f32>, strength: &[f32], front: f32) -> Vec<f32> {
    // Solve a screened Laplace problem. A missing sample inside a patch
    // carries no depth information, so never pull it to the near clip.
    // Taper to the original bound beyond the supported region.
    // Solve depth times confidence and confidence together. Dividing them
    // preserves constant depth inside a ring even if the ring is sparse.
    // The normalization also lets us distinguish an enclosed gap from
    // extrapolation off one edge. Zero confidence on the outer border.
    let mut filled = vec![0.; N * N];
    let mut mass = vec![0.; N * N];
    for _ in 0..48 {
        for y in 1..N - 1 {
            for x in 1..N - 1 {
                let i = y * N + x;
                let w = 2. * strength[i];
                let relax = |field: &mut [f32], anchor: f32| {
                    let d = field[i - 1] + field[i + 1] + field[i - N] + field[i + N];
                    let mean = (d + w * anchor) / (4. + w);
                    field[i] += 1.6 * (mean - field[i]);
                };
                relax(&mut filled, limits[i]);
                relax(&mut mass, 1.);
            }
        }
    }
    for (i, v) in filled.iter_mut().enumerate() {
        let w = ((mass[i] - 0.30) / 0.55).clamp(0., 1.);
        let support = w * w * (3. - 2. * w);
        *v = front + support * (*v / mass[i].max(0.30) - front).min(0.);
        if strength[i] > 0. {
            *v = v.max(limits[i]);
        }
    }
    filled
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gap_between_depth_samples_is_constrained_without_spreading_to_unknown_exterior() {
        let mut depth = vec![0.4; N * N];
        let mut support = vec![0.; N * N];
        for x in 23..=41 {
            for y in 23..=41 {
                if x == 23 || x == 41 || y == 23 || y == 41 {
                    let i = y * N + x;
                    depth[i] = 0.1;
                    support[i] = 1.;
                }
            }
        }
        let field = interpolate(depth.clone(), &support, 0.4);
        assert!((field[N * 32 + 32] - 0.1).abs() < 0.01);
        assert_eq!(field[N * 3 + 32], 0.4);
        assert!(field.iter().all(|v| v.is_finite()));
        assert!(field
            .iter()
            .zip(&support)
            .zip(&depth)
            .all(|((&out, &s), &z)| s == 0. || out >= z));
    }
}
