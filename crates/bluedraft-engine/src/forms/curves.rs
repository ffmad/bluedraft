//! Two swept, closed surfaces. Geometry is evaluated in local blueprint units.
//! No recipes, target names, material semantics or camera assumptions live here.
use super::Surface;
use anyhow::{ensure, Result};
use glam::{DQuat, DVec3 as V};
use serde::Deserialize;
use std::f64::consts::{PI, TAU};

/// Interpolating cubic through each station. Reflect the end handles so the
/// derivative at either end follows the first/last segment.
fn curve<const N: usize>(p: &[[f64; N]], t: f64) -> [f64; N] {
    let x = t.clamp(0., 1.) * (p.len() - 1) as f64;
    let i = (x as usize).min(p.len() - 2);
    let u = x - i as f64;
    std::array::from_fn(|d| {
        let (a, b) = (p[i][d], p[i + 1][d]);
        let m = if i == 0 {
            b - a
        } else {
            (b - p[i - 1][d]) / 2.
        };
        let n = if i + 2 == p.len() {
            b - a
        } else {
            (p[i + 2][d] - a) / 2.
        };
        a + u * (m + u * (3. * (b - a) - 2. * m - n + u * (m + n - 2. * (b - a))))
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Panel {
    /// Each row describes an open rail. With mirror_x, supply its positive half.
    rails: Vec<Vec<[f64; 3]>>,
    #[serde(default)]
    mirror_x: bool,
    /// Front and rear offsets, one pair per rail.
    offsets: Vec<[f64; 2]>,
    /// Distance for the soft turn at sides, bottom and top.
    roll: [f64; 3],
    /// Normalized corner radii [bottom u, bottom v, top u, top v].
    #[serde(default)]
    corners: [f64; 4],
    #[serde(default)]
    channels: usize,
    /// Extra relief on the front and reverse, and a scalloped top edge.
    #[serde(default)]
    relief: [f64; 3],
    /// Surface dimensions in blueprint units per texture repeat.
    repeat: f64,
    resolution: [usize; 2],
}
fn arc(t: f64) -> f64 {
    let t = t.clamp(0., 1.);
    (t * (2. - t)).sqrt()
}

pub(super) fn panel(mut p: Panel) -> Result<Surface> {
    let [nx, ny] = p.resolution;
    let n = p.rails.len();
    ensure!(
        (2..=32).contains(&n) && n == p.offsets.len(),
        "supply 2..32 rails and one pair of offsets per rail"
    );
    ensure!(
        (8..=1024).contains(&nx) && (8..=512).contains(&ny) && nx * ny <= 120_000,
        "panel grid out of bounds"
    );
    ensure!(
        p.channels <= nx / 8 && (p.channels == 0 || nx.is_multiple_of(p.channels)),
        "use at least eight samples per channel and a whole number of periods"
    );
    ensure!(
        p.offsets.iter().flatten().all(|x| *x > 0.)
            && p.roll.iter().all(|x| *x > 0.)
            && p.repeat > 0.,
        "positive offsets, roll and texture repeat required"
    );
    ensure!(
        p.corners.iter().all(|x| (0.0..=0.5).contains(x)) && p.relief.iter().all(|x| *x >= 0.),
        "invalid corner fractions or relief"
    );
    let cols = p.rails[0].len();
    for row in &mut p.rails {
        ensure!(
            (2..=64).contains(&cols) && row.len() == cols,
            "rails must share 2..64 columns"
        );
        if p.mirror_x {
            ensure!(row[0][0].abs() < 1e-9, "mirror rail must start on X=0");
            let mut left: Vec<_> = row[1..].iter().rev().map(|&[x, y, z]| [-x, y, z]).collect();
            left.append(row);
            *row = left;
        }
    }
    let at = |s: f64, t: f64| {
        let points: Vec<_> = p.rails.iter().map(|r| curve(r, s)).collect();
        V::from(curve(&points, t))
    };
    let width = nx + 1;
    let count = width * (ny + 1);
    let mut center = Vec::with_capacity(count);
    let mut normals = Vec::with_capacity(count);
    let mut span = vec![0.; count];
    let mut rise = vec![0.; count];
    let mut weights = Vec::with_capacity(count);
    // Shift the two outside columns into a round return, including the
    // front and rear skins. Refine sampling near seams and edge rollovers.
    let cycles = p.channels.max(1) as f64;
    for i in 0..=ny {
        let v = (1. - (PI * i as f64 / ny as f64).cos()) * 0.5;
        for j in 0..=nx {
            let phase = j as f64 / nx as f64 * cycles;
            let u = if p.channels == 0 {
                j as f64 / nx as f64
            } else {
                (phase - 0.50 * (TAU * phase).sin() / TAU) / cycles
            };
            let (mut s, mut t) = (u, v);
            let [bu, bv, tu, tv] = p.corners;
            for (du, dv, top) in [(bu, bv, false), (tu, tv, true)] {
                if du * dv == 0. {
                    continue;
                }
                let a = (1. - u.min(1. - u) / du).max(0.);
                let b = (1. - (if top { 1. - v } else { v }) / dv).max(0.);
                s += (if u < 0.5 { 1. } else { -1. }) * du * a * (1. - (1. - 0.5 * b * b).sqrt());
                t += (if top { -1. } else { 1. }) * dv * b * (1. - (1. - 0.5 * a * a).sqrt());
            }
            let tangent = at(s + 1e-5, t) - at(s - 1e-5, t);
            let face = tangent
                .cross(V::Y)
                .try_normalize()
                .ok_or_else(|| anyhow::anyhow!("vertical or collapsed rail tangent"))?;
            let flute = if p.channels == 0 {
                0.
            } else {
                (PI * u * cycles).sin().abs().powf(0.62)
            };
            let point = at(s, t) - V::Y * (p.relief[2] * (1. - flute) * v.powi(5));
            let k = center.len();
            if i > 0 {
                let below = center[k - width];
                ensure!(
                    point.y > V::from(below).y,
                    "rails must rise without folding (column {j}, row {i})"
                );
                rise[k] = rise[k - width] + point.distance(below);
            }
            if j > 0 {
                span[k] = span[k - 1] + point.distance(center[k - 1]);
            }
            center.push(point);
            normals.push(face);
            let [f, b] = curve(&p.offsets, t);
            ensure!(
                f > 0. && b > 0.,
                "interpolated thickness must stay positive"
            );
            weights.push([f + p.relief[0] * flute, b + p.relief[1] * flute]);
        }
    }
    let mut mesh = Surface::default();
    let mut front = vec![0; count];
    let mut back = vec![0; count];
    for side in 0..2 {
        let mut previous = vec![V::ZERO; width];
        let mut along = vec![0.; width];
        for i in 0..=ny {
            let mut length = 0.;
            let mut last = V::ZERO;
            for j in 0..=nx {
                let k = i * width + j;
                let turn = arc(span[k].min(span[i * width + nx] - span[k]) / p.roll[0])
                    * arc(rise[k] / p.roll[1])
                    * arc((rise[ny * width + j] - rise[k]) / p.roll[2]);
                let point = center[k]
                    + normals[k] * turn * weights[k][side] * (if side == 0 { 1. } else { -1. });
                if j > 0 {
                    length += point.distance(last);
                }
                if i > 0 {
                    along[j] += point.distance(previous[j]);
                }
                previous[j] = point;
                last = point;
                let id = mesh.vertex(point, [length / p.repeat, along[j] / p.repeat]);
                if side == 0 {
                    front[k] = id;
                } else {
                    back[k] = id;
                }
            }
            // Independent charts at the turn, welded in position and normal.
            // Centre U on the rail so the fabric does not fan from one end.
            let start = side * count + i * width;
            let row = &mut mesh.uv[start..start + width];
            let mid = (row[nx / 2][0] + row[nx - nx / 2][0]) * 0.5;
            for uv in row {
                uv[0] -= mid;
            }
        }
    }
    for (side, ids) in [front, back].iter().enumerate() {
        for i in 0..ny {
            for j in 0..nx {
                let k = i * width + j;
                let [a, b, c, d] = [k, k + 1, k + width + 1, k + width].map(|n| ids[n]);
                // Each corner triangle must include an interior point,
                // otherwise the two skins coincide at a diagonal.
                let pair = if (i == 0 && j == nx - 1) || (i == ny - 1 && j == 0) {
                    [[a, b, d], [b, c, d]]
                } else {
                    [[a, b, c], [a, c, d]]
                };
                for mut tri in pair {
                    if side == 1 {
                        tri.swap(1, 2);
                    }
                    mesh.triangles.push(tri);
                }
            }
        }
    }
    Ok(mesh)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Sweep {
    /// Center and the two radii at each station.
    path: Vec<[f64; 5]>,
    up: [f64; 3],
    segments: usize,
    steps: usize,
    #[serde(default = "round")]
    exponent: f64,
}
fn round() -> f64 {
    2.
}
/// Parallel-transport frame avoids the Frenet normal flipping at an inflection.
pub(super) fn sweep(p: Sweep) -> Result<Surface> {
    let n = p.path.len();
    ensure!(
        (2..=256).contains(&n) && (6..=256).contains(&p.segments) && (1..=64).contains(&p.steps),
        "invalid sweep budget"
    );
    let rings = (n - 1) * p.steps;
    ensure!(
        rings * p.segments <= 120_000 && (1.25..=6.0).contains(&p.exponent),
        "invalid sweep resolution or section exponent"
    );
    ensure!(
        p.path.windows(2).all(|w| w[0][..3] != w[1][..3]),
        "duplicate path centers"
    );
    let pos = |t: f64| {
        let [x, y, z, ..] = curve(&p.path, t);
        V::new(x, y, z)
    };
    let mut mesh = Surface::default();
    let mut prev = None;
    let mut axis = V::from(p.up);
    let m = p.segments;
    for i in 0..=rings {
        let t = i as f64 / rings as f64;
        let center = pos(t);
        let dir = (pos(t + 1e-6) - pos(t - 1e-6))
            .try_normalize()
            .ok_or_else(|| anyhow::anyhow!("collapsed sweep segment"))?;
        if let Some(v) = prev {
            ensure!(dir.dot(v) > -0.9999, "sweep doubles back");
            axis = DQuat::from_rotation_arc(v, dir) * axis;
        }
        axis = (axis - dir * axis.dot(dir))
            .try_normalize()
            .ok_or_else(|| anyhow::anyhow!("up parallel to sweep"))?;
        prev = Some(dir);
        let other = dir.cross(axis);
        let [_, _, _, a, b] = curve(&p.path, t);
        ensure!(a > 0. && b > 0., "sweep radii must stay positive");
        let shape = |x: f64| x.signum() * x.abs().powf(2. / p.exponent);
        for j in 0..=m {
            let th = TAU * (j % m) as f64 / m as f64;
            let q = center + axis * a * shape(th.cos()) + other * b * shape(th.sin());
            mesh.vertex(q, [j as f64 / m as f64, t]);
            if i > 0 && j < m {
                let l = (i - 1) * (m + 1);
                let [e, f, g, h] =
                    [l + j, l + j + 1, l + j + m + 2, l + j + m + 1].map(|k| k as u32);
                mesh.triangles.extend([[e, f, g], [e, g, h]]);
            }
        }
    }
    for end in [0, rings] {
        let center = mesh.vertex(pos(end as f64 / rings as f64), [0.5, 0.5]);
        for j in 0..m {
            let th = TAU * j as f64 / m as f64;
            let q = V::from(mesh.positions[end * (m + 1) + j]);
            mesh.vertex(q, [0.5 + 0.5 * th.cos(), 0.5 + 0.5 * th.sin()]);
        }
        for j in 0..m {
            let a = center + 1 + j as u32;
            let b = center + 1 + ((j + 1) % m) as u32;
            mesh.triangles.push(if end == 0 {
                [center, b, a]
            } else {
                [center, a, b]
            });
        }
    }
    Ok(mesh)
}
