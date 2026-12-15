//! Estimate a useful next camera angle from the actual missing triangles.
//! This is a coverage preview on the provisional mesh. A new recording may
//! expose different geometry or suffer from the same occlusion.
use super::orbit_surface::Surface;
use glam::{DVec3, Vec3};

struct Face {
    p: Vec3,
    normal: Vec3,
    area: f32,
    missing: bool,
}

// Bin samples along the proposed viewing axis. Only the nearest samples
// vote; a missing surface behind a visible one is not a reason to go there.
// This coarse orthographic estimate is advisory, never measurement evidence.
fn visible(faces: &[Face], dir: Vec3) -> f32 {
    const N: usize = 72;
    let x = dir.any_orthonormal_vector();
    let y = dir.cross(x);
    let mut z = [f32::NEG_INFINITY; N * N];
    let bin = |p: Vec3| {
        let idx = |v: f32| (((v + 1.) * 0.499 * N as f32) as usize).min(N - 1);
        idx(p.dot(x)) + N * idx(p.dot(y))
    };
    for f in faces {
        let k = bin(f.p);
        z[k] = z[k].max(dir.dot(f.p));
    }
    faces
        .iter()
        .filter(|f| f.missing && dir.dot(f.p) + 2. / (N as f32) >= z[bin(f.p)])
        .map(|f| f.area * f.normal.dot(dir).max(0.).powi(2))
        .sum()
}

/// Score differently elevated arcs. Exclude below-table positions and
/// directions already covered, then recheck the best in each band for
/// occlusion. Return a direction only when there is a useful target.
pub(super) fn suggest(
    mesh: &Surface,
    primary: &[u8],
    eyes: &[DVec3],
) -> Option<(&'static str, [f64; 3])> {
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = -min;
    for &v in &mesh.vertices {
        min = min.min(Vec3::from_array(v));
        max = max.max(Vec3::from_array(v));
    }
    let center = (min + max) * 0.5;
    let half = (max - min).length() * 0.5;
    if !half.is_finite() || half <= 1e-8 {
        return None;
    }
    let dirs: Vec<_> = eyes
        .iter()
        .map(|e| (*e - center.as_dvec3()).normalize_or_zero().as_vec3())
        .collect();
    let mut area = 0.;
    let mut faces = Vec::with_capacity(primary.len());
    for (&t, &source) in mesh.triangles.iter().zip(primary) {
        let [a, b, c] = t.map(|i| (Vec3::from_array(mesh.vertices[i as usize]) - center) / half);
        let n = (b - a).cross(c - a);
        let weight = n.length();
        area += weight;
        faces.push(Face {
            p: (a + b + c) / 3.,
            normal: n.normalize_or_zero(),
            area: weight,
            missing: source == 255,
        });
    }
    let missing: Vec<_> = faces.iter().filter(|f| f.missing).collect();
    if missing.is_empty() {
        return None;
    }
    let mut best = 0.004 * area;
    let mut next = None;
    let average = dirs.iter().copied().sum::<Vec3>().normalize_or_zero();
    for elevation in [5f32, 27., 62.] {
        let (rise, flat) = elevation.to_radians().sin_cos();
        let mut candidates = Vec::new();
        for a in 0..12 {
            let (sin, cos) = (std::f32::consts::TAU * a as f32 / 12.).sin_cos();
            let dir = Vec3::new(flat * sin, rise, flat * cos);
            let nearest = dirs.iter().map(|d| dir.dot(*d)).fold(-1., f32::max);
            // Encourage a fresh baseline with a little overlap for tracking.
            let diversity = ((0.98 - nearest) * 4.).clamp(0., 1.) * (1. + 0.15 * nearest);
            if diversity <= 0. {
                continue;
            }
            let s = missing
                .iter()
                .map(|f| f.area * f.normal.dot(dir).max(0.).powi(2))
                .sum::<f32>();
            candidates.push((diversity * s, dir, diversity));
        }
        candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for (_, dir, diversity) in candidates.into_iter().take(2) {
            let score = diversity * visible(&faces, dir);
            if score > best {
                let kind = if elevation > 45. {
                    "higher_angle"
                } else if elevation < 10. && average.dot(dir) > 0.25 {
                    "underside"
                } else {
                    "opposite_side"
                };
                best = score;
                next = Some((kind, dir.as_dvec3().to_array()));
            }
        }
    }
    next
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefers_missing_side_and_abstains_with_full_coverage() {
        let mesh = Surface {
            vertices: vec![
                [-1., -1., 1.],
                [1., -1., 1.],
                [0., 1., 1.],
                [-1., -1., -1.],
                [1., -1., -1.],
                [0., 1., -1.],
            ],
            triangles: vec![[0, 1, 2], [3, 5, 4]],
            support: vec![1, 0],
        };
        let eyes = [3. * DVec3::Z];
        assert!(suggest(&mesh, &[0, 0], &eyes).is_none());
        let (kind, d) = suggest(&mesh, &[0, 255], &eyes).unwrap();
        assert!(d[2] < -0.85 && d[1] > 0.);
        assert_eq!(kind, "opposite_side");
        let outer = Face {
            p: Vec3::Z,
            normal: Vec3::Z,
            missing: false,
            area: 1.,
        };
        let inner = Face {
            p: Vec3::ZERO,
            normal: Vec3::Z,
            missing: true,
            area: 1.,
        };
        assert_eq!(visible(&[outer, inner], Vec3::Z), 0.);
    }
}
