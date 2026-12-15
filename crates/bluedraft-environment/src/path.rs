use crate::{noise::mix, PathSpec};
use serde::Serialize;
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Station {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    /// Horizontal chainage in metres, measured from the first knot.
    pub s: f32,
    pub tx: f32,
    pub tz: f32,
    pub grade: f32,
}
pub(crate) fn station_at(a: Station, b: Station, t: f32) -> Station {
    let tx = mix(a.tx, b.tx, t);
    let tz = mix(a.tz, b.tz, t);
    let d = (tx * tx + tz * tz).sqrt().max(1e-6);
    Station {
        x: mix(a.x, b.x, t),
        y: mix(a.y, b.y, t),
        z: mix(a.z, b.z, t),
        s: mix(a.s, b.s, t),
        tx: tx / d,
        tz: tz / d,
        grade: mix(a.grade, b.grade, t),
    }
}
pub fn station(p: &[Station], s: f32) -> Option<Station> {
    if p.is_empty() || !s.is_finite() {
        return None;
    }
    let i = p.partition_point(|pt| pt.s < s);
    if i == 0 {
        return Some(p[0]);
    }
    if i == p.len() {
        return p.last().copied();
    }
    Some(station_at(
        p[i - 1],
        p[i],
        (s - p[i - 1].s) / (p[i].s - p[i - 1].s),
    ))
}
fn distances(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((b[0] - a[0]).powi(2) + (b[2] - a[2]).powi(2))
        .sqrt()
        .max(1e-6)
}
fn hermite(a: f32, b: f32, m0: f32, m1: f32, t: f32) -> f32 {
    let u = 1. - t;
    a * (1. + 2. * t) * u * u + b * (1. + 2. * u) * t * t + u * t * (m0 * u - m1 * t)
}
// Unit directions keep short spans local. Monotone cubic elevations never
// overshoot a crest, terrace or transition between different grades.
fn tangent(p: &[[f32; 3]], i: usize) -> [f32; 3] {
    let a = p[i.saturating_sub(1)];
    let b = p[i];
    let c = p[(i + 1).min(p.len() - 1)];
    let u = distances(a, b);
    let v = distances(b, c);
    let dx = (b[0] - a[0]) / u + (c[0] - b[0]) / v;
    let dz = (b[2] - a[2]) / u + (c[2] - b[2]) / v;
    let d = (dx * dx + dz * dz).sqrt().max(1e-6);
    let g0 = (b[1] - a[1]) / u;
    let g1 = (c[1] - b[1]) / v;
    let dy = if i == 0 {
        g1
    } else if i == p.len() - 1 {
        g0
    } else if g0 * g1 > 0. {
        2. * g0 * g1 / (g0 + g1)
    } else {
        0.
    };
    [dx / d, dy, dz / d]
}
pub(crate) fn sample(p: &PathSpec, step: f32) -> Vec<Station> {
    let pts = &p.points;
    let mut out: Vec<Station> = vec![];
    let mut s = 0.;
    for (i, ab) in pts.windows(2).enumerate() {
        let a = ab[0];
        let b = ab[1];
        let len = distances(a, b);
        let n = ((len / step).ceil() as usize).max(3);
        let u = tangent(pts, i);
        let v = tangent(pts, i + 1);
        for j in (if i == 0 { 0 } else { 1 })..=n {
            let t = j as f32 / n as f32;
            let f = |k: usize| hermite(a[k], b[k], len * u[k], len * v[k], t);
            let (x, y, z) = (f(0), f(1), f(2));
            if let Some(last) = out.last() {
                let dx = x - last.x;
                let dz = z - last.z;
                let d = (dx * dx + dz * dz).sqrt();
                if d < 1e-6 {
                    continue;
                }
                s += d;
            }
            out.push(Station {
                x,
                y,
                z,
                s,
                tx: 0.,
                tz: 0.,
                grade: 0.,
            });
        }
    }
    for i in 0..out.len() {
        let a = out[i.saturating_sub(1)];
        let b = out[(i + 1).min(out.len() - 1)];
        let dx = b.x - a.x;
        let dz = b.z - a.z;
        let d = (dx * dx + dz * dz).sqrt().max(1e-7);
        out[i].tx = dx / d;
        out[i].tz = dz / d;
        out[i].grade = (b.y - a.y) / (b.s - a.s).max(1e-6);
    }
    out
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Hit {
    pub sq: f32,
    pub station: f32,
    pub y: f32,
    pub side: f32,
}
pub(crate) fn project(a: Station, b: Station, x: f32, z: f32) -> Hit {
    let dx = b.x - a.x;
    let dz = b.z - a.z;
    let u = x - a.x;
    let v = z - a.z;
    let t = ((dx * u + dz * v) / (dx * dx + dz * dz).max(1e-12)).clamp(0., 1.);
    let side = u * dz - v * dx;
    Hit {
        sq: (u - dx * t).powi(2) + (v - dz * t).powi(2),
        station: mix(a.s, b.s, t),
        y: mix(a.y, b.y, t),
        side,
    }
}
