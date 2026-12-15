//! Resolve occlusions across ALL supporting views. Keep credit for inferred
//! triangles separate from priority when two cameras compete for one patch.
use super::*;

pub(super) const MAX_JUMP: f64 = 0.11;
#[derive(Default, Clone, Copy)]
pub(super) struct Sample {
    pub pos: Vec3,
    pub z: f32,
    pub direct: bool,
    pub normal: Vec3,
    weight: f32,
}
impl Sample {
    fn agrees(&self, other: &Self, cutoff: f32) -> bool {
        self.normal.length_squared() < 0.25
            || other.normal.length_squared() < 0.25
            || self.normal.dot(other.normal) >= cutoff
    }
}
#[derive(Default, Clone, Copy)]
pub(super) struct Hit {
    pub pos: Vec3,
    pub valid: bool,
    pub owned: bool,
}
pub(super) struct Grid {
    pub keys: Vec<Key>,
    pub w: usize,
    pub h: usize,
    pub samples: Vec<Vec<Sample>>,
    pub hits: Vec<Vec<Hit>>,
    pub pair_gain: Vec<DVec3>,
    pub changes: bool,
}

fn layer(v: &Key, k: &Lens, eyes: &[DVec3], near: f64, pose_max: f64) -> Vec<Sample> {
    let w = k.width as usize;
    let h = k.height as usize;
    let (nx, ny) = (w.div_ceil(STEP), h.div_ceil(STEP));
    let mut out = vec![Sample::default(); nx * ny];
    let pose = 0.65 + 0.35 * v.raw.quality / pose_max;
    for (i, s) in out.iter_mut().enumerate() {
        let j = STEP * (i / nx * w + i % nx);
        let z = v.depth[j] as f64;
        if z <= near {
            continue;
        }
        let pos = v.raw.camera.unproject(k, center(j, w), z);
        let direct = v.raw.measured[j] > 0.;
        if !direct && eyes.iter().any(|e| e.distance_squared(pos) < near * near) {
            continue;
        }
        s.pos = pos.as_vec3();
        s.z = z as f32;
        s.direct = direct;
    }
    let edge = |x: usize, n: usize| x.min(n - 1 - x) as f64 / (0.12 * n as f64);
    for i in 0..out.len() {
        let s = out[i];
        if s.z == 0. {
            continue;
        }
        let (x, y) = (i % nx, i / nx);
        let sample = |j| {
            let o: Sample = out[j];
            if (o.z / s.z - 1.).abs() < MAX_JUMP as f32 {
                o.pos
            } else {
                s.pos
            }
        };
        let right =
            sample(if x + 1 < nx { i + 1 } else { i }) - sample(if x > 0 { i - 1 } else { i });
        let down =
            sample(if y + 1 < ny { i + nx } else { i }) - sample(if y > 0 { i - nx } else { i });
        let mut incidence = 0.7f64;
        if let Some(n) = down.cross(right).try_normalize() {
            let cosine = n
                .as_dvec3()
                .dot((v.raw.camera.eye - s.pos.as_dvec3()).normalize_or_zero());
            incidence = cosine.abs();
            out[i].normal = if cosine < 0. { -n } else { n };
        }
        let margin = edge(x * STEP, w).min(edge(y * STEP, h)).clamp(0.15, 1.);
        out[i].weight = (incidence.max(0.06).powf(1.4) * margin * pose * v.trust()
            / (s.z as f64 * s.z as f64 + 1e-6)) as f32;
    }
    out
}

pub(super) fn nearest(depth: &[f32], w: usize, p: DVec2) -> f64 {
    let at = p.y.round() as usize * w + p.x.round() as usize;
    let mut min = f32::INFINITY;
    for j in [at - w, at, at + w] {
        for &z in &depth[j - 1..=j + 1] {
            if z > 0. {
                min = min.min(z);
            }
        }
    }
    if min.is_finite() {
        min as f64
    } else {
        0.
    }
}
fn better(a: f32, b: f32, i: usize, j: usize) -> bool {
    let eps = a.max(b) * 1e-4;
    b - a > eps || ((b - a).abs() <= eps && j < i)
}
fn lookup(p: DVec2, nx: usize) -> usize {
    (p.y / STEP as f64).round() as usize * nx + (p.x / STEP as f64).round() as usize
}

// Accept cross-view support either from transverse angular parallax or, near the
// focus of expansion during forward/backward motion, from well-posed radial
// looming on front-facing surfaces (strictly zero under pure rotation).
fn parallax_supported(
    ray: DVec3,
    other_ray: DVec3,
    normal: Vec3,
    error: f64,
    agree: f64,
    minimum_angle_sin2: f64,
) -> bool {
    let ray_len2 = ray.length_squared();
    let other_len2 = other_ray.length_squared();
    if ray.cross(other_ray).length_squared() >= minimum_angle_sin2 * ray_len2 * other_len2 {
        return true;
    }
    if error > 0.75 * agree || normal.length_squared() < 0.25 {
        return false;
    }
    let ray_len = ray_len2.sqrt();
    let other_len = other_len2.sqrt();
    let radial_min = (2.0 * agree).max(0.14);
    normal.as_dvec3().dot(-ray / ray_len.max(1e-6)) >= 0.35
        && (ray_len - other_len).abs() >= radial_min * ray_len.max(other_len)
}

pub(super) struct Bounds {
    pub agree: f64,
    pub duplicate: f64,
    pub veto: f64,
}
impl Bounds {
    pub(super) fn between(a: &Key, b: &Key) -> Self {
        let uncertainty = a.sigma.hypot(b.sigma);
        let agree = (1.35 * uncertainty).clamp(0.05, 0.135);
        Self {
            agree,
            duplicate: (1.75 * uncertainty).clamp(agree, 0.175),
            veto: (1. + 2.4 * uncertainty).max(1.18),
        }
    }
}

fn confirm(
    i: usize,
    keys: &[Key],
    layers: &[Vec<Sample>],
    pair_gain: &[DVec3],
    changes: bool,
    k: &Lens,
    nx: usize,
) -> Vec<Hit> {
    let a = &keys[i];
    let n = keys.len();
    let w_img = k.width as usize;
    let tol: Vec<_> = keys.iter().map(|other| Bounds::between(a, other)).collect();
    let minimum_angle = 1.2_f64.to_radians().sin().powi(2);
    layers[i]
        .iter()
        .enumerate()
        .map(|(cell, &s)| {
            let mut hit = Hit::default();
            if s.z <= 0. {
                return hit;
            }
            let xyz = s.pos.as_dvec3();
            let ray = xyz - a.raw.camera.eye;
            let color_raw = a.raw.color(STEP * (cell / nx * w_img + cell % nx));
            let mut weight = s.weight as f64;
            let mut total = weight * xyz;
            let mut support = 0.;
            let mut veto = 0.;
            for (j, b) in keys.iter().enumerate() {
                if i == j {
                    continue;
                }
                let Some((p, z)) = b.raw.camera.project(k, xyz) else {
                    continue;
                };
                let obs = b.at(p, 0.08);
                if obs <= 0. {
                    continue;
                }
                let limit = &tol[j];
                if obs > z * limit.veto {
                    let near = nearest(&b.depth, w_img, p);
                    if near > z * limit.veto {
                        if nearest(&b.raw.measured, w_img, p) > z * 1.15 {
                            return hit;
                        }
                        // When the walker has moved much nearer to a proposed point, a
                        // clear line of sight through it outranks far, correlated matches.
                        // A foreground edge in that closer view cancels the veto.
                        if !s.direct && z < 0.75 * s.z as f64 && near > z * 1.45 {
                            return hit;
                        }
                        veto += b.trust() * if near > z * 1.45 { 1.8 } else { 1. };
                    }
                }
                let error = (obs - z).abs() / obs.min(z);
                if error > limit.duplicate {
                    continue;
                }
                let other_ray = xyz - b.raw.camera.eye;
                let parallax_ok =
                    parallax_supported(ray, other_ray, s.normal, error, limit.agree, minimum_angle);
                let neighbor = layers[j][lookup(p, nx)];
                if !s.direct
                    && error <= limit.agree
                    && s.agrees(&neighbor, 0.25)
                    && parallax_ok
                    && if changes {
                        exposure::color_matches(color_raw, b.raw.color_at(p), pair_gain[i * n + j])
                    } else {
                        (color_raw * a.gain - b.gain * b.raw.color_at(p))
                            .abs()
                            .max_element()
                            <= 48.
                    }
                {
                    support += b.trust();
                }
                if neighbor.weight > 0.
                    && s.agrees(
                        &neighbor,
                        if s.direct && neighbor.direct {
                            0.45
                        } else {
                            0.25
                        },
                    )
                {
                    let w = neighbor.weight as f64 * if neighbor.direct { 1. } else { 0.55 };
                    total += b.raw.camera.unproject(k, p, obs) * w;
                    weight += w;
                }
            }
            if !s.direct && (support <= 0. || veto > support) {
                return hit;
            }
            hit.valid = true;
            hit.owned = true;
            let avg = total / weight;
            hit.pos = if !s.direct && avg.distance(xyz) <= 0.065 * s.z as f64 {
                avg.as_vec3()
            } else {
                s.pos
            };
            hit
        })
        .collect()
}

// Keep at most four bounded workers and join in source order. All passes
// read immutable input, each worker owns a complete output layer.
pub(super) fn parallel<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let width = std::thread::available_parallelism()
        .map_or(1, |v| v.get())
        .min(4);
    if width == 1 {
        return (0..n).map(f).collect();
    }
    std::thread::scope(|scope| {
        let f = &f;
        let mut threads = vec![];
        for start in (0..n).step_by(n.div_ceil(width)) {
            let end = (start + n.div_ceil(width)).min(n);
            threads.push(scope.spawn(move || (start..end).map(f).collect::<Vec<_>>()));
        }
        threads
            .into_iter()
            .flat_map(|t| t.join().expect("survey worker"))
            .collect()
    })
}

pub(super) fn evaluate(
    mut keys: Vec<Key>,
    k: &Lens,
    eyes: &[DVec3],
    near: f64,
    changes: bool,
) -> Grid {
    let w = (k.width as usize).div_ceil(STEP);
    let h = (k.height as usize).div_ceil(STEP);
    let max = keys.iter().map(|v| v.raw.quality).fold(1., f64::max);
    let samples = parallel(keys.len(), |i| layer(&keys[i], k, eyes, near, max));
    let pair_gain = exposure::balance(&mut keys, &samples, k, w, changes);
    let hits = parallel(keys.len(), |i| {
        confirm(i, &keys, &samples, &pair_gain, changes, k, w)
    });
    Grid {
        keys,
        w,
        h,
        samples,
        hits,
        pair_gain,
        changes,
    }
}

// Assign single-view ownership only after visibility and walk-corridor filtering,
// letting a competing view take over only when its sample actually survived.
pub(super) fn resolve_ownership(grid: &mut Grid, k: &Lens) {
    let n = grid.keys.len();
    let w = grid.w;
    let h = grid.h;
    let owned_p1: Vec<Vec<bool>> = parallel(n, |i| {
        let tol: Vec<_> = grid
            .keys
            .iter()
            .map(|other| Bounds::between(&grid.keys[i], other))
            .collect();
        let mut owned = vec![false; w * h];
        for c in 0..w * h {
            if !grid.hits[i][c].valid {
                continue;
            }
            let a = grid.samples[i][c];
            let xyz = a.pos.as_dvec3();
            let mut beaten = false;
            for (j, b) in grid.keys.iter().enumerate() {
                if i == j {
                    continue;
                }
                let Some((p, z)) = b.raw.camera.project(k, xyz) else {
                    continue;
                };
                let obs = b.at(p, 0.08);
                if obs <= 0. || (obs - z).abs() > tol[j].duplicate * obs.min(z) {
                    continue;
                }
                let s = lookup(p, w);
                if !grid.hits[j][s].valid {
                    continue;
                }
                let neighbor = grid.samples[j][s];
                if neighbor.weight > 0.
                    && a.agrees(
                        &neighbor,
                        if a.direct && neighbor.direct {
                            0.45
                        } else {
                            0.25
                        },
                    )
                    && better(a.weight, neighbor.weight, i, j)
                {
                    beaten = true;
                    break;
                }
            }
            owned[c] = !beaten;
        }
        owned
    });
    // Resolve residual overlapping skirts against the frozen pass-1 ownership
    // snapshot and fused positions so chained handoffs cannot leave double sheets.
    let owned_p2: Vec<Vec<bool>> = parallel(n, |i| {
        let mut owned = owned_p1[i].clone();
        for c in 0..w * h {
            if !owned[c] || grid.samples[i][c].direct {
                continue;
            }
            let point = grid.hits[i][c].pos.as_dvec3();
            let a = grid.samples[i][c];
            for (j, b) in grid.keys.iter().enumerate() {
                if i == j {
                    continue;
                }
                let Some((p, z)) = b.raw.camera.project(k, point) else {
                    continue;
                };
                let s = lookup(p, w);
                if !owned_p1[j][s] {
                    continue;
                }
                let other = grid.samples[j][s];
                let oz = b
                    .raw
                    .camera
                    .project(k, grid.hits[j][s].pos.as_dvec3())
                    .map_or(other.z as f64, |(_, d)| d);
                if (oz - z).abs() <= 0.22 * oz.min(z)
                    && a.agrees(&other, 0.2)
                    && better(a.weight, other.weight, i, j)
                {
                    owned[c] = false;
                    break;
                }
            }
        }
        owned
    });
    for (hits, owned) in grid.hits.iter_mut().zip(owned_p2) {
        for (hit, is_owned) in hits.iter_mut().zip(owned) {
            hit.owned = is_owned;
        }
    }
}

// Test the entire registered walk, including poses between RGB samples.
// Don't carve a tube around the path. Nearby walls behind the viewer and
// points seen from close range by their source camera can be legitimate.
pub(super) fn guard_walk(grid: &mut Grid, k: &Lens, cameras: &[Camera], near: f64) {
    for (hits, samples) in grid.hits.iter_mut().zip(&grid.samples) {
        for (hit, s) in hits.iter_mut().zip(samples) {
            if !hit.valid || s.direct {
                continue;
            }
            let point = hit.pos.as_dvec3();
            let limit = near.min(s.z as f64 * 0.75);
            if cameras.iter().any(|c| {
                c.eye.distance_squared(point) <= 2.5 * limit * limit
                    && c.project(k, point).is_some_and(|(_, z)| z < limit)
            }) {
                hit.valid = false;
                hit.owned = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn better_is_strictly_antisymmetric() {
        for (a, b) in [
            (1.0_f32, 1.0_f32),
            (1.0, 1.00005),
            (1.0, 1.0001),
            (1.0, 1.0002),
            (0.5, 2.0),
        ] {
            assert_ne!(better(a, b, 0, 1), better(b, a, 1, 0));
            assert_ne!(better(a, b, 2, 0), better(b, a, 0, 2));
        }
    }

    #[test]
    fn parallax_accepts_front_facing_radial_looming_but_rejects_pure_rotation() {
        let min_sin2 = 1.2_f64.to_radians().sin().powi(2);
        let front = Vec3::new(0., 0., 1.);
        let grazing = Vec3::new(0.98, 0., 0.2);
        // Pure rotation: identical eye -> identical rays -> never supported.
        assert!(!parallax_supported(
            DVec3::new(0., 0., -3.),
            DVec3::new(0., 0., -3.),
            front,
            0.02,
            0.08,
            min_sin2,
        ));
        // Forward walk along focus of expansion with >20% radial looming -> supported.
        assert!(parallax_supported(
            DVec3::new(0., 0., -3.0),
            DVec3::new(0., 0., -2.2),
            front,
            0.03,
            0.08,
            min_sin2,
        ));
        // Weak radial looming smaller than depth agreement tolerance -> rejected.
        assert!(!parallax_supported(
            DVec3::new(0., 0., -3.0),
            DVec3::new(0., 0., -2.8),
            front,
            0.03,
            0.08,
            min_sin2,
        ));
        // Grazing surface along focus of expansion -> rejected.
        assert!(!parallax_supported(
            DVec3::new(0., 0., -3.0),
            DVec3::new(0., 0., -2.2),
            grazing,
            0.03,
            0.08,
            min_sin2,
        ));
        // Transverse angular parallax (>= 1.2 deg) -> supported even on oblique surfaces.
        assert!(parallax_supported(
            DVec3::new(0., 0., -3.0),
            DVec3::new(-0.2, 0., -3.0),
            grazing,
            0.07,
            0.08,
            min_sin2,
        ));
    }
}
