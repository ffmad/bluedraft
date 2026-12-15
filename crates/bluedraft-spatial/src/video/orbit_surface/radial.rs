//! A low-parameter exterior hypothesis. A ring is a geometric constraint,
//! not a class label or a claim that the object is solid inside.
use super::{support, DVec3, PreparedCamera, Surface, View};
use serde::Serialize;
pub(in crate::video) mod recess;

#[derive(Debug, Serialize)]
pub(in crate::video) struct Profile {
    pub(in crate::video) origin: [f64; 3],
    pub(in crate::video) axis: [f64; 3],
    radius_by_height: Vec<[f64; 2]>,
    ends: &'static str,
    pub(in crate::video) recess: Option<recess::Recess>,
    before_agreement: f64,
    after_agreement: f64,
}

const SLICES: usize = 32;
fn quantile(v: &mut [f64], t: f64) -> f64 {
    let k = ((v.len() - 1) as f64 * t).round() as usize;
    *v.select_nth_unstable_by(k, f64::total_cmp).1
}
fn frame(axis: DVec3) -> (DVec3, DVec3) {
    let x = axis.any_orthonormal_vector();
    (x, x.cross(axis))
}

struct Axis {
    c: DVec3,
    up: DVec3,
    h: f64,
}

impl Axis {
    /// A bank of horizontal sections gives a straight line of centres. Large
    /// displacements, flat sections and multiple components invalidate it.
    fn estimate(p: &[DVec3]) -> Option<Self> {
        let mut ys: Vec<_> = p.iter().map(|p| p.y).collect();
        let lo = quantile(&mut ys, 0.005);
        let h = quantile(&mut ys, 0.995) - lo;
        if h < 1e-7 {
            return None;
        }
        let mut layers: [Vec<DVec3>; SLICES] = std::array::from_fn(|_| vec![]);
        for &p in p {
            let i = (((p.y - lo) / h * SLICES as f64) as usize).min(SLICES - 1);
            layers[i].push(p);
        }
        let mut centered = Vec::new();
        for layer in &layers[6..SLICES - 6] {
            if layer.len() < 16 {
                return None;
            }
            let bounds = |k| {
                let mut v = layer.iter().map(|p| p[k]).collect::<Vec<f64>>();
                let a = quantile(&mut v, 0.02);
                let b = quantile(&mut v, 0.98);
                ((a + b) * 0.5, b - a)
            };
            let (x, w) = bounds(0);
            let (z, d) = bounds(2);
            if w.min(d) < h * 0.14 || w.max(d) > 1.30 * w.min(d) || w > h * 1.4 {
                return None;
            }
            centered.push(DVec3::new(x, bounds(1).0, z));
        }
        let c = centered.iter().sum::<DVec3>() / centered.len() as f64;
        let up = centered
            .iter()
            .map(|p| (*p - c) * (p.y - c.y))
            .sum::<DVec3>()
            .try_normalize()?;
        if up.y < 0.974
            || centered
                .iter()
                .any(|p| (*p - c).cross(up).length() > 0.052 * h)
        {
            return None;
        }
        Some(Self { c, up, h })
    }

    fn sections(&self, p: &[DVec3]) -> Option<Vec<[f64; 2]>> {
        let mut layers: [Vec<f64>; SLICES] = std::array::from_fn(|_| vec![]);
        for p in p {
            let q = (*p - self.c) / self.h;
            let y = q.dot(self.up);
            let r = q.cross(self.up).length();
            let i = ((y + 0.5) * SLICES as f64).floor();
            if (0.0..SLICES as f64).contains(&i) {
                layers[i as usize].push(r);
            }
        }
        let mut radii = [0.; SLICES];
        let mut spread = [1.; SLICES];
        for (i, row) in layers.iter_mut().enumerate() {
            if row.len() < 20 {
                continue;
            }
            let r = quantile(row, 0.50);
            if r < 0.05 {
                continue;
            }
            radii[i] = r;
            spread[i] = (quantile(row, 0.90) - quantile(row, 0.10)) / r;
            if (6..SLICES - 6).contains(&i)
                && (spread[i] > 0.21
                    || quantile(row, 0.99) > 1.25 * r
                    || quantile(row, 0.01) < 0.69 * r)
            {
                return None;
            }
        }
        let mid = &spread[6..SLICES - 6];
        if mid.iter().sum::<f64>() / mid.len() as f64 > 0.125 {
            return None;
        }
        let start = (1..=6).find(|&i| spread[i] < 0.18 && spread[i + 1] < 0.18)?;
        let end = (SLICES - 7..SLICES - 1)
            .rev()
            .find(|&i| spread[i] < 0.18 && spread[i - 1] < 0.18)?;
        let mut rows = vec![];
        for i in start..=end {
            let r = radii[i];
            if r == 0.0 || spread[i] > 0.24 {
                return None;
            }
            let smooth = if i == start || i == end {
                r
            } else {
                (radii[i - 1] + 2. * r + radii[i + 1]) * 0.25
            };
            rows.push([
                ((i as f64 + 0.5) / SLICES as f64 - 0.5) * self.h,
                smooth * self.h,
            ]);
        }
        Some(rows)
    }
    /// For each view, lift a silhouette support line to its plane through the
    /// camera. For a ring at height y, centre c and radius r, contact requires
    /// n·(c + up*y) + d + r*|n×up| = 0. Use the robust consensus over views.
    fn terminal(&self, views: &[View], sign: f64, radius: f64) -> Option<f64> {
        let mut ys = vec![];
        for v in views {
            let q = |m: [f64; 4], p: DVec3| m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3];
            let project = |p: DVec3| {
                let [x, y, z] = v.projection.map(|m| q(m, p));
                glam::DVec2::new(x, y) / z
            };
            let Some(u) = (project(self.c + self.up * (0.2 * self.h * sign)) - project(self.c))
                .try_normalize()
            else {
                continue;
            };
            let mut lines = Vec::new();
            for (j, row) in v.mask.chunks_exact(v.width).enumerate() {
                let Some(i) = (if u.x > 0. {
                    row.iter().rposition(|&v| v >= 128)
                } else {
                    row.iter().position(|&v| v >= 128)
                }) else {
                    continue;
                };
                lines.push((i as f64 + 0.5) * u.x + (j as f64 + 0.5) * u.y);
            }
            if lines.len() < 20 {
                continue;
            }
            let s = quantile(&mut lines, 0.995) + 0.5;
            let t = |i: usize| {
                v.projection[0][i] * u.x + v.projection[1][i] * u.y - v.projection[2][i] * s
            };
            let n = DVec3::new(t(0), t(1), t(2));
            let dot = n.dot(self.up);
            if sign * dot < 0.29 * n.length() {
                continue;
            }
            let y = -(t(3) + n.dot(self.c) + radius * n.cross(self.up).length()) / dot;
            if y.is_finite() {
                ys.push(y)
            }
        }
        if ys.len() < 4 {
            return None;
        }
        let y = quantile(&mut ys, 0.5);
        let dev = quantile(&mut ys, 0.8) - quantile(&mut ys, 0.2);
        if dev > 0.11 * self.h || !(0.28..0.60).contains(&(sign * y / self.h)) {
            return None;
        }
        Some(y)
    }
    /// Refine radial stations using triangulated surface points. Take one
    /// vote per view so that one textured patch cannot dominate an arc.
    /// Do not move a station to match the opposite side of a hollow shell.
    fn anchor(&self, views: &[View], rows: &mut [[f64; 2]], cell: f64) {
        let h = self.h;
        let mut votes = vec![Vec::new(); rows.len()];
        for v in views {
            let Some(z) = v.depth else { continue };
            let [a, b, d] = v.projection;
            let row = |q: [f64; 4]| DVec3::new(q[0], q[1], q[2]);
            let inverse = super::DMat3::from_cols(row(a), row(b), row(d))
                .transpose()
                .inverse();
            let position = -(inverse * DVec3::new(a[3], b[3], d[3]));
            let mut bins = vec![Vec::new(); rows.len()];
            for (i, &depth) in z.iter().enumerate() {
                if depth <= 0. || !depth.is_finite() {
                    continue;
                }
                let q = DVec3::new((i % v.width) as f64 + 0.5, (i / v.width) as f64 + 0.5, 1.);
                let p = position - self.c + (inverse * q) * depth as f64;
                let y = p.dot(self.up);
                let r = p.cross(self.up).length();
                let j = rows.partition_point(|&[c, _]| c < y);
                for k in j.saturating_sub(2)..(j + 2).min(rows.len()) {
                    let [test_y, test_r] = rows[k];
                    if (test_y - y).abs() < 0.032 * h && (r - test_r).abs() < 4.5 * cell {
                        bins[k].push(r)
                    }
                }
            }
            for (dst, mut values) in votes.iter_mut().zip(bins) {
                if values.len() >= 4 {
                    dst.push(quantile(&mut values, 0.5));
                }
            }
        }
        for (i, mut v) in votes.into_iter().enumerate() {
            if v.len() < 2 {
                continue;
            }
            let target = quantile(&mut v, 0.50);
            let spread = quantile(&mut v, 0.85) - quantile(&mut v, 0.15);
            if spread > 4. * cell {
                continue;
            }
            let factor = (v.len() as f64 / 3.).min(0.90);
            rows[i][1] += factor * (target - rows[i][1]);
        }
    }

    fn end(&self, views: &[View], sign: f64, rows: &mut Vec<[f64; 2]>) -> Option<()> {
        if sign < 0. {
            rows.reverse();
        }
        let n = rows.len();
        let [y0, r0] = rows[n - 1];
        let [y1, r1] = rows[n - 3];
        // Project from a stable edge station. A shrinking mask near the
        // end of a short orbit should not be extrapolated to an apex.
        let slope = ((r0 - r1) / (y0 - y1)).clamp(-0.30, 0.30);
        let slope = sign * (slope * sign).max(0.);
        if r0 < 0.72 * r1 || r0 > 1.28 * r1 {
            return None;
        }
        let y = self.terminal(views, sign, r0)?;
        let r = r0 + slope * (y - y0);
        let y = self.terminal(views, sign, r)?;
        if (y - y0) * sign > 0.16 * self.h || (y - y0) * sign < -0.065 * self.h {
            return None;
        }
        while (y - rows.last()?[0]) * sign < 0.014 * self.h {
            rows.pop()?;
        }
        // The sub-cell transition avoids an artificial crease. The end is
        // always a provisional closure until supported by real depth.
        let bevel = 0.007 * self.h;
        rows.push([y - sign * bevel, r]);
        rows.push([y - sign * 0.30 * bevel, r - 0.30 * bevel]);
        rows.push([y, r - bevel]);
        if sign < 0. {
            rows.reverse();
        }
        Some(())
    }
}

impl Profile {
    fn surface(&self) -> Surface {
        let c = DVec3::from(self.origin);
        let up = DVec3::from(self.axis);
        let (u, w) = frame(up);
        const N: u32 = 72;
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        let mut layers = Vec::new();
        let rows = &self.radius_by_height;
        let [y0, r0] = rows[0];
        let wall = self
            .recess
            .as_ref()
            .map(|q| q.inner_radius_by_height.as_slice())
            .unwrap_or_default();
        let [y1, r1] = *wall.last().unwrap_or_else(|| rows.last().unwrap());
        let cap_steps = 12;
        for i in 1..cap_steps {
            layers.push([y0, r0 * i as f64 / cap_steps as f64]);
        }
        layers.extend_from_slice(rows);
        layers.extend_from_slice(wall);
        for i in (1..cap_steps).rev() {
            layers.push([y1, r1 * i as f64 / cap_steps as f64]);
        }
        for [y, r] in layers {
            let base = vertices.len() as u32;
            for i in 0..N {
                let (sn, cs) = (std::f64::consts::TAU * i as f64 / N as f64).sin_cos();
                let p = c + up * y + u * (cs * r) + w * (sn * r);
                vertices.push(p.as_vec3().to_array());
                if base > 0 {
                    let a = base - N + i;
                    let b = base - N + (i + 1) % N;
                    triangles.push([a, a + N, b]);
                    triangles.push([a + N, b + N, b]);
                }
            }
        }
        let start = vertices.len() as u32;
        vertices.push((c + up * y0).as_vec3().to_array());
        vertices.push((c + up * y1).as_vec3().to_array());
        for i in 0..N {
            let j = (i + 1) % N;
            triangles.push([start, i, j]);
            triangles.push([start + 1, start - N + j, start - N + i]);
        }
        Surface {
            vertices,
            triangles,
            support: vec![],
        }
    }
}

fn score(surface: &Surface, extra: &[(usize, View)]) -> Option<Vec<f64>> {
    extra
        .iter()
        .map(|(_, v)| super::agreement(surface, v).map(f64::from))
        .collect()
}

// A high global silhouette score can hide the loss of a small through-hole.
// Compare a common background run inside both the observed mask and the
// original silhouette. A one-pixel mask defect or external notch is not a
// supported aperture. Use span crossings in both axes to reject border noise.
fn closes_gap(mask: &[u8], width: usize, before: &[f32], after: &[f32]) -> bool {
    let h = mask.len() / width;
    let mut vertical = vec![(h, 0); width];
    let mut horizontal = vec![(width, 0); h];
    for (y, row) in mask.chunks_exact(width).enumerate() {
        for (x, &m) in row.iter().enumerate() {
            if m >= 128 && before[y * width + x].is_finite() {
                horizontal[y].0 = horizontal[y].0.min(x);
                horizontal[y].1 = x;
                vertical[x].0 = vertical[x].0.min(y);
                vertical[x].1 = y;
            }
        }
    }
    let mut prev = vec![0usize; width];
    for (y, &(left, right)) in horizontal.iter().enumerate() {
        let mut run = 0;
        for x in 0..width {
            let (top, bottom) = vertical[x];
            let i = y * width + x;
            let lost = x > left
                && x < right
                && y > top
                && y < bottom
                && mask[i] < 128
                && !before[i].is_finite()
                && after[i].is_finite();
            prev[x] = if lost { prev[x] + 1 } else { 0 };
            run = if prev[x] >= 3 { run + 1 } else { 0 };
            if run >= 3 {
                return true;
            }
        }
    }
    false
}

fn preserves_evidence(
    src: &Surface,
    dst: &Surface,
    cam: &PreparedCamera,
    v: &View,
    margin: f32,
) -> bool {
    let draw =
        |s: &Surface| support::project_buffer(&s.vertices, &s.triangles, cam, v.width, v.height);
    let before = draw(src);
    let after = draw(dst);
    if closes_gap(v.mask, v.width, &before, &after) {
        return false;
    }
    let Some(map) = v.depth else { return true };
    let mut known = 0;
    let mut erased = 0;
    for (i, &z) in map.iter().enumerate() {
        if z.is_finite() && z > 0. && (z - before[i]).abs() < margin {
            known += 1;
            erased += usize::from((z - after[i]).abs() > 2. * margin);
        }
    }
    erased <= 4 || erased * 20 <= known
}

/// Compare to the original, keeping its multi-interval geometry on disagreement.
/// This simplification is intentionally opt-out on incomplete evidence.
pub(in crate::video) fn propose(
    src: &mut Surface,
    views: &[View],
    extra: &[(usize, View)],
    cell: f64,
    tracks: impl FnOnce() -> Vec<recess::Track>,
) -> Option<Profile> {
    if views.len() < 6 || extra.len() < 3 || src.vertices.len() < 4096 {
        return None;
    }
    let pts: Vec<_> = src
        .vertices
        .iter()
        .map(|&p| glam::Vec3::from_array(p).as_dvec3())
        .collect();
    let axis = Axis::estimate(&pts)?;
    let mut rows = axis.sections(&pts)?;
    axis.anchor(views, &mut rows, cell);
    axis.end(views, 1., &mut rows)?;
    axis.end(views, -1., &mut rows)?;
    let recess = recess::estimate(&axis, &tracks(), &mut rows, cell);
    let mut result = Profile {
        origin: axis.c.to_array(),
        axis: axis.up.to_array(),
        radius_by_height: rows,
        ends: if recess.is_some() {
            "inferred_recess"
        } else {
            "inferred_closures"
        },
        recess,
        before_agreement: 0.,
        after_agreement: 0.,
    };
    let mut surface = result.surface();
    if surface.triangles.len() * 2 > src.triangles.len() {
        return None;
    }
    let old = score(src, extra)?;
    let new = score(&surface, extra)?;
    result.before_agreement = old.iter().sum::<f64>() / old.len() as f64;
    result.after_agreement = new.iter().sum::<f64>() / new.len() as f64;
    if result.after_agreement < 0.88
        || result.after_agreement + 0.01 < result.before_agreement
        || old.iter().zip(&new).any(|(a, b)| a - b > 0.035)
    {
        return None;
    }
    let cameras = views
        .iter()
        .enumerate()
        .map(|(i, v)| PreparedCamera::from_view(v, i).ok())
        .collect::<Option<Vec<_>>>()?;
    for (v, c) in views.iter().zip(&cameras) {
        if !preserves_evidence(src, &surface, c, v, (2. * cell) as f32) {
            return None;
        }
    }
    let prepared: Vec<_> = views
        .iter()
        .zip(&cameras)
        .map(|(v, c)| super::field::PreparedView::build(v, c))
        .collect();
    surface.support = support::compute_support(
        &surface.vertices,
        &surface.triangles,
        &prepared,
        cell,
        false,
    );
    *src = surface;
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::recess::{estimate, Track};
    use super::*;

    #[test]
    fn a_small_supported_aperture_outweighs_high_global_iou() {
        let mut src = vec![1.; 64 * 64];
        let flat = src.clone();
        let mut mask = vec![255; src.len()];
        for y in 20..24 {
            for x in 17..21 {
                src[y * 64 + x] = f32::INFINITY;
                mask[y * 64 + x] = 0;
            }
        }
        assert!(closes_gap(&mask, 64, &src, &flat));
        assert!(!closes_gap(&mask, 64, &src, &src));
        assert!(!closes_gap(&mask, 64, &flat, &flat));
        mask.fill(255);
        assert!(!closes_gap(&mask, 64, &src, &flat));
        src.fill(1.);
        src[20 * 64 + 17] = f32::INFINITY;
        mask[20 * 64 + 17] = 0;
        assert!(!closes_gap(&mask, 64, &src, &flat));
    }

    fn orbit(y: f64, off: f64) -> Vec<(usize, DVec3)> {
        (0..6)
            .map(|i| {
                let theta = i as f64 * 1.04;
                (i, DVec3::new(off * theta.sin(), y, off * theta.cos()))
            })
            .collect()
    }

    // A series of stacked circular sections is not evidence of a recess.
    // Compare the same rays hitting a flat print, passing through the lip,
    // meeting behind it from the side, and degenerating to a single view.
    #[test]
    fn observed_floor_requires_parallax_through_aperture() {
        let axis = Axis {
            up: DVec3::Y,
            c: DVec3::ZERO,
            h: 1.,
        };
        let mut rows: Vec<_> = (0..=32).map(|i| [i as f64 / 32. - 0.5, 0.32]).collect();
        let mut tracks = vec![];
        for i in 0..32 {
            let a = std::f64::consts::TAU * i as f64 / 32.;
            tracks.push(Track {
                point: DVec3::new(0.8 * a.cos(), -0.5, 0.8 * a.sin()),
                observations: orbit(2., 0.45),
            });
        }
        let append = |points: &mut Vec<Track>, y, off| {
            points.truncate(32);
            for i in 0..8 {
                let a = std::f64::consts::TAU * i as f64 / 8.;
                points.push(Track {
                    point: DVec3::new(0.11 * a.cos(), y, 0.09 * a.sin()),
                    observations: orbit(2.5, off),
                });
            }
        };
        append(&mut tracks, 0.5, 0.46);
        assert!(estimate(&axis, &tracks, &mut rows, 0.01).is_none());
        append(&mut tracks, -0.28, 3.);
        assert!(estimate(&axis, &tracks, &mut rows, 0.01).is_none());
        append(&mut tracks, -0.28, 0.);
        assert!(estimate(&axis, &tracks, &mut rows, 0.01).is_none());
        append(&mut tracks, -0.28, 0.46);
        let shell = estimate(&axis, &tracks, &mut rows, 0.01).unwrap();
        assert_eq!(shell.point_count, 8);
        assert!((shell.floor + 0.28).abs() < 1e-6);
        assert_eq!(shell.frame_ids.len(), 6);
        assert!(shell
            .inner_radius_by_height
            .iter()
            .all(|p| p[1] < 0.32 && p[1] > 0.));
        let p = Profile {
            origin: [0.; 3],
            axis: [0., 1., 0.],
            recess: Some(shell),
            ends: "inferred_recess",
            radius_by_height: rows,
            before_agreement: 0.,
            after_agreement: 0.,
        };
        let geo = p.surface();
        let mut edge = std::collections::HashMap::new();
        for &[a, b, c] in &geo.triangles {
            for (i, j) in [(a, b), (b, c), (c, a)] {
                let counts = edge.entry((i.min(j), i.max(j))).or_insert([0usize; 2]);
                counts[usize::from(i > j)] += 1;
            }
        }
        assert!(edge.values().all(|e| *e == [1, 1]));
        assert!(geo
            .vertices
            .iter()
            .filter(|&&[x, _, z]| x.hypot(z) < 0.21)
            .all(|&[_, y, _]| y < -0.27));
    }
    #[test]
    fn tapered_sections_and_eccentric_paddle() {
        let case = |stretch: f64| {
            (0..128)
                .flat_map(|i| {
                    (0..72).map(move |j| {
                        let y = i as f64 / 127. - 0.5;
                        let r = 0.29 + y * 0.065 + if y < -0.38 { 0.024 } else { 0. };
                        let t = std::f64::consts::TAU * j as f64 / 72.;
                        DVec3::new(0.02 * y + r * t.cos() * stretch, y, r * t.sin())
                    })
                })
                .collect::<Vec<_>>()
        };
        let taper = case(1.);
        assert!(Axis::estimate(&taper).unwrap().sections(&taper).is_some());
        let paddle = case(1.75);
        assert!(Axis::estimate(&paddle).is_none());
    }
}
