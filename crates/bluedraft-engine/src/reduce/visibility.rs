//! Orthographic visibility over an object-local spherical sample set.
//! This is an approximate exterior LOD. A closed component in a different
//! primitive or animation node can never be an occluder here.
use super::{Geometry, V};
use std::f64::consts::PI;
fn shot(
    g: &Geometry,
    dir: V,
    center: V,
    scale: f64,
    n: usize,
    zbuf: &mut [(f32, u32)],
    counts: &mut [u32],
) {
    let x = dir.any_orthonormal_vector();
    let y = dir.cross(x);
    let p = g
        .pos
        .iter()
        .map(|v| {
            let q = (*v - center) * scale;
            V::new(
                x.dot(q) + n as f64 / 2.,
                y.dot(q) + n as f64 / 2.,
                dir.dot(q),
            )
        })
        .collect::<Vec<_>>();
    zbuf.fill((f32::NEG_INFINITY, u32::MAX));
    for (id, tri) in g.faces.iter().enumerate() {
        let [a, b, c] = tri.map(|k| p[k]);
        let e = b - a;
        let f = c - a;
        let den = e.truncate().perp_dot(f.truncate());
        if den <= 1e-16 {
            continue;
        }
        let low = a.min(b).min(c);
        let high = a.max(b).max(c);
        let x0 = low.x.ceil() as usize;
        let x1 = (high.x.floor() as usize).min(n - 1);
        for j in low.y.ceil() as usize..=(high.y.floor() as usize).min(n - 1) {
            let dy = j as f64 - a.y;
            for i in x0..=x1 {
                let dx = i as f64 - a.x;
                let s = dx * f.y - dy * f.x;
                let t = e.x * dy - e.y * dx;
                if s < 0. || t < 0. || s + t > den {
                    continue;
                }
                let z = (a.z + (s * e.z + t * f.z) / den) as f32;
                let dst = &mut zbuf[j * n + i];
                if z > dst.0 {
                    *dst = (z, id as u32);
                }
            }
        }
    }
    for &(_, k) in zbuf.iter() {
        if k != u32::MAX {
            counts[k as usize] += 1;
        }
    }
}
pub(super) fn coverage(g: &Geometry, samples: usize, n: usize) -> Vec<u32> {
    let (min, max) = g.faces.iter().flatten().map(|&k| g.pos[k]).fold(
        (V::splat(f64::INFINITY), V::splat(f64::NEG_INFINITY)),
        |(a, b), x| (a.min(x), b.max(x)),
    );
    let center = (min + max) * 0.5;
    let scale = (n - 4) as f64 / (max - min).length().max(1e-15);
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(10)
        .min(samples);
    let mut totals = vec![0u32; g.faces.len()];
    std::thread::scope(|scope| {
        let mut handles = vec![];
        for w in 0..workers {
            handles.push(scope.spawn(move || {
                let mut counts = vec![0u32; g.faces.len()];
                let mut buf = vec![(0f32, 0u32); n * n];
                for k in (w..samples).step_by(workers) {
                    let z = 1. - 2. * (k as f64 + 0.5) / samples as f64;
                    let r = (1. - z * z).sqrt();
                    let (s, c) = (k as f64 * PI * (3. - 5f64.sqrt())).sin_cos();
                    shot(
                        g,
                        V::new(r * c, r * s, z),
                        center,
                        scale,
                        n,
                        &mut buf,
                        &mut counts,
                    );
                }
                counts
            }));
        }
        for h in handles {
            for (v, c) in totals.iter_mut().zip(h.join().unwrap()) {
                *v += c
            }
        }
    });
    totals
}
pub(super) fn prune(g: &mut Geometry, samples: usize, n: usize, min_pixels: u32) {
    let coverage = coverage(g, samples, n);
    let mut i = 0;
    g.faces.retain(|_| {
        let keep = coverage[i] >= min_pixels;
        i += 1;
        keep
    });
}
