//! Project the original shading field onto the new vertex basis. Solve a
//! regularized surface integral using interior quadrature, never camera images.
use super::{Geometry, State, V, VOID};
use crate::mesh::closest_point_on_triangle;

const Q: [[f64; 3]; 7] = [
    [1. / 3., 1. / 3., 1. / 3.],
    [0.76, 0.12, 0.12],
    [0.12, 0.76, 0.12],
    [0.12, 0.12, 0.76],
    [0.46, 0.46, 0.08],
    [0.46, 0.08, 0.46],
    [0.08, 0.46, 0.46],
];
fn interp(v: [V; 3], w: [f64; 3]) -> V {
    v[0] * w[0] + v[1] * w[1] + v[2] * w[2]
}

fn target(old: &Geometry, p: V, n: V, source: &[usize], prior: V) -> V {
    let mut best = f64::INFINITY;
    let mut field = prior;
    for &id in source {
        let tri = old.faces[id];
        let [a, b, c] = tri.map(|k| old.pos[k]);
        let x = b - a;
        let y = c - a;
        let axis = x.cross(y);
        if axis.dot(n) <= 0. {
            continue;
        }
        let q = closest_point_on_triangle(p, a, b, c);
        let d = p.distance_squared(q);
        if d >= best {
            continue;
        }
        let div = axis.length_squared();
        let u = (q - a).cross(y).dot(axis) / div;
        let v = x.cross(q - a).dot(axis) / div;
        let candidate = interp(tri.map(|k| old.normals[k]), [1. - u - v, u, v]);
        if candidate.dot(prior) < 0.45 {
            continue;
        }
        best = d;
        field = candidate;
    }
    field
}

pub(super) fn project(state: &State, old: &Geometry, g: &mut Geometry, strength: f64) {
    if g.normals.is_empty() || strength == 0. {
        return;
    }
    let init_normals = g.normals.clone();
    let mut area = vec![0.; g.pos.len()];
    let mut targets = Vec::new();
    let mut refs = vec![];
    for (id, &t) in g.faces.iter().enumerate() {
        if t == VOID {
            continue;
        }
        let pos = t.map(|k| g.pos[k]);
        let n = (pos[1] - pos[0]).cross(pos[2] - pos[0]);
        let weight = n.length();
        if weight < 1e-19 {
            continue;
        }
        for i in t {
            area[i] += weight;
        }
        let same = t == old.faces[id] && t.iter().all(|&i| old.pos[i] == g.pos[i]);
        let mut values = [V::ZERO; 7];
        if !same {
            refs.clear();
            for i in t {
                refs.extend_from_slice(&state.fan[g.point[i]].planes);
            }
            refs.sort_unstable();
            refs.dedup();
        }
        let prior = t.map(|k| g.normals[k]);
        for (i, w) in Q.into_iter().enumerate() {
            let v = interp(prior, w);
            values[i] = if same {
                v
            } else {
                target(old, interp(pos, w), n, &refs, v)
            }
            .normalize_or_zero();
        }
        targets.push((t, weight, values));
    }
    let mut step = vec![V::ZERO; g.pos.len()];
    for _ in 0..6 {
        step.fill(V::ZERO);
        for &(f, weight, values) in &targets {
            let cur = f.map(|k| g.normals[k]);
            for (i, w) in Q.into_iter().enumerate() {
                let err = values[i] - interp(cur, w).normalize_or_zero();
                for j in 0..3 {
                    step[f[j]] += err * (weight * w[j]);
                }
            }
        }
        for (k, d) in step.iter().enumerate() {
            if area[k] <= 0. {
                continue;
            }
            let prior = init_normals[k];
            let raw = g.normals[k] + (*d * (0.52 / area[k])) + (prior - g.normals[k]) * 0.065;
            if raw.dot(prior) > 0.7 {
                g.normals[k] = raw.normalize_or_zero()
            }
        }
    }
    for k in 0..g.pos.len() {
        let n = init_normals[k];
        let delta = g.normals[k] - n;
        if delta.length() < 0.001 || delta.length() > 0.42 {
            g.normals[k] = n;
            continue;
        }
        let new = (n + delta * strength).normalize_or_zero();
        if !g.tangents.is_empty() {
            let a = &mut g.tangents[k];
            let v = V::from_slice(&a[..3]);
            let Some(t) = (v - new * new.dot(v)).try_normalize() else {
                g.normals[k] = n;
                continue;
            };
            a[..3].copy_from_slice(&t.to_array());
        }
        g.normals[k] = new;
    }
}
