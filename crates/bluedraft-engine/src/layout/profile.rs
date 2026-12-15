//! Shared planar paths. A rail and all its infill runs consume the same
//! filleted contour, including after an edit to any of the vertices.
use anyhow::{ensure, Result};
use glam::DVec2;
use std::fmt::Write;

#[derive(Debug, Clone)]
pub(super) struct Contour {
    points: Vec<DVec2>,
    runs: Vec<(DVec2, DVec2)>,
    pub center: [f64; 3],
    extent: DVec2,
    radius: f64,
}

impl Contour {
    pub fn new(dims: &[f64], round: f64) -> Result<Self> {
        ensure!(
            (7..=129).contains(&dims.len()) && dims.len() % 2 == 1,
            "expected frame radius,x0,y0,x1,y1,... with 3..64 vertices"
        );
        let radius = dims[0];
        ensure!(
            radius > 0. && round >= 0. && dims.iter().all(|v| v.abs() <= 1e8),
            "invalid frame radius or coordinates"
        );
        let mut xy: Vec<_> = dims[1..]
            .chunks_exact(2)
            .map(|v| DVec2::new(v[0], v[1]))
            .collect();
        let n = xy.len();
        let cross = |a: DVec2, b: DVec2, p: DVec2| (b - a).perp_dot(p - a);
        if cross(xy[0], xy[1], xy[2]) < 0. {
            xy.reverse();
        }
        let mut corners = Vec::new();
        for (i, &b) in xy.iter().enumerate() {
            let a = xy[(i + n - 1) % n];
            let c = xy[(i + 1) % n];
            ensure!(
                xy.iter()
                    .enumerate()
                    .all(|(j, &q)| j == i || j == (i + 1) % n || cross(b, c, q) > 0.),
                "frame requires ordered strictly convex points without repeated endpoints"
            );
            let u = (b - a).normalize();
            let v = (c - b).normalize();
            let theta = u.perp_dot(v).atan2(u.dot(v));
            corners.push((u, theta, round * (theta * 0.5).tan()));
        }
        let mut points = vec![];
        let mut runs = Vec::new();
        for (i, &p) in xy.iter().enumerate() {
            let next = (i + 1) % n;
            let (u, theta, run) = corners[i];
            let (v, _, end) = corners[next];
            runs.push((p + v * run, xy[next] - v * end));
            ensure!(
                p.distance(xy[next]) > run + corners[next].2,
                "fillet too large for edge {}",
                i + 1
            );
            if round == 0. {
                points.push(p);
                continue;
            }
            let spoke = -u.perp() * round;
            let hub = p - u * run - spoke;
            let steps = (theta.to_degrees() / 15.).ceil() as usize;
            for j in 0..=steps {
                points.push(hub + DVec2::from_angle(theta * j as f64 / steps as f64).rotate(spoke));
            }
        }
        let lo = points.iter().copied().reduce(DVec2::min).unwrap();
        let hi = points.iter().copied().reduce(DVec2::max).unwrap();
        let mid = (lo + hi) * 0.5;
        for p in &mut points {
            *p -= mid;
        }
        for (start, end) in &mut runs {
            *start -= mid;
            *end -= mid;
        }
        ensure!(
            (hi - lo).min_element() > 2. * radius,
            "frame too narrow for rail diameter"
        );
        Ok(Self {
            center: [mid.x, mid.y, 0.],
            extent: hi - lo,
            points,
            runs,
            radius,
        })
    }
    pub fn rail(&self) -> ([f64; 3], String) {
        let mut code = "tube([".to_string();
        for p in &self.points {
            write!(code, "({},0,{}),", p.x, p.y).unwrap();
        }
        let p = self.points[0];
        write!(code, "({},0,{})],r={},segs=20)", p.x, p.y, self.radius).unwrap();
        let d = 2. * self.radius;
        ([self.extent.x + d, self.extent.y + d, d], code)
    }
    /// Repeat round collars along the straight portions only, centered in
    /// equal intervals. Keep the same local origin as the parent frame.
    pub fn bands(&self, gauge: f64, pitch: f64) -> Result<([f64; 3], String)> {
        ensure!(
            gauge > 0. && gauge < self.radius && pitch > 4. * gauge,
            "invalid ring gauge or pitch"
        );
        let mut shapes = Vec::new();
        let mut total = 0;
        let radius = self.radius + 0.25 * gauge;
        for &(p, q) in &self.runs {
            let v = q - p;
            let count = (v.length() / pitch).round();
            if count < 1. {
                continue;
            }
            ensure!(count <= 512., "too many bands per edge");
            let n = count as usize;
            total += n;
            ensure!(total <= 1024, "too many bands per frame");
            let step = v / count;
            let first = p + step * 0.5;
            let tilt = v.x.atan2(v.y).to_degrees();
            let mut run = format!(
                "(torus({radius},{gauge},segs=12,rings=4) | rot(0,{tilt},0) | move({},0,{})",
                first.x, first.y
            );
            if n > 1 {
                write!(run, " | array({n},step=({},0,{}))", step.x, step.y)?;
            }
            run.push(')');
            shapes.push(run);
        }
        ensure!(total > 0, "no straight segment long enough for this pitch");
        let d = 2. * (radius + gauge);
        Ok((
            [self.extent.x + d, self.extent.y + d, d],
            format!("union([{}])", shapes.join(",")),
        ))
    }
    pub fn grille(&self, r: f64, pitch: f64, angle: f64) -> Result<([f64; 3], String)> {
        ensure!(
            r > 0. && r < self.radius && pitch > 0. && angle.abs() < 90.,
            "grille requires radius below rail radius, positive pitch, tilt between -90 and 90"
        );
        let (sin, cos) = angle.to_radians().sin_cos();
        let span = self.extent.x + self.extent.y * (sin / cos).abs();
        let n = (span / pitch).ceil() + 1.;
        ensure!(
            n <= 512. && pitch * cos > 2. * r,
            "grille exceeds 512 runs or adjacent bars intersect"
        );
        let length = (self.extent.y + 4. * r) / cos;
        let mut outline = String::new();
        for p in &self.points {
            if !outline.is_empty() {
                outline.push(',');
            }
            write!(outline, "({},{})", p.x, p.y)?;
        }
        let start = -(n - 1.) * pitch * 0.5;
        let clip = 2. * r;
        let src=format!("cyl({r},{length},segs=8) | rot(0,{angle},0) | move({start},0,0) | array({n},step=({pitch},0,0)) | intersect((extrude2d([{outline}],-{clip},{clip}) | rot(90,0,0)))");
        Ok(([self.extent.x, self.extent.y, r * 2.], src))
    }
}

/// A simple, possibly concave, face. Coordinates live in the same projection
/// as bars and frames. Reject crossings before asking the kernel to triangulate.
pub(super) fn extrusion(
    depth: f64,
    pts: &[f64],
    bevel: f64,
) -> Result<([f64; 3], [f64; 3], String)> {
    ensure!(
        (6..=512).contains(&pts.len())
            && pts.len() % 2 == 0
            && pts.iter().all(|x| x.abs() < 1e8)
            && depth > 0.
            && depth < 1e8
            && bevel >= 0.
            && bevel * 2. < depth,
        "profile expects thickness and 3..256 ordered xy pairs"
    );
    let mut v: Vec<_> = pts
        .chunks_exact(2)
        .map(|p| DVec2::new(p[0], p[1]))
        .collect();
    let n = v.len();
    let mut area = 0.;
    for i in 0..n {
        let (a, b) = (v[i], v[(i + 1) % n]);
        ensure!(
            a.distance(b) > 2. * bevel + 1e-9,
            "duplicate or short profile edge"
        );
        area += a.perp_dot(b);
        for j in i + 2..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let (c, d) = (v[j], v[(j + 1) % n]);
            let side = |x: DVec2, y: DVec2, z: DVec2| (y - x).perp_dot(z - x);
            let overlap = a.min(b).max(c.min(d)).cmple(a.max(b).min(c.max(d))).all();
            ensure!(
                !overlap
                    || side(a, b, c) * side(a, b, d) > 0.
                    || side(c, d, a) * side(c, d, b) > 0.,
                "self-intersecting profile"
            )
        }
    }
    ensure!(area.abs() > 1e-12, "degenerate profile");
    if area < 0. {
        v.reverse()
    }
    let lo = v.iter().copied().reduce(DVec2::min).unwrap();
    let hi = v.iter().copied().reduce(DVec2::max).unwrap();
    let mid = (lo + hi) / 2.;
    let mut src = String::from("extrude2d([");
    for (i, &a) in v.iter().enumerate() {
        let p = a - mid;
        if i > 0 {
            src.push(',')
        }
        write!(src, "({},{})", p.x, p.y)?;
    }
    write!(src, "],{},{})", -depth / 2., depth / 2.)?;
    if bevel > 0. {
        write!(src, " | bevel(all,{bevel},segs=1)")?
    }
    src.push_str(" | rot(90,0,0)");
    Ok(([mid.x, mid.y, 0.], [(hi - lo).x, (hi - lo).y, depth], src))
}

/// Horizontal plan-view contour in world `(x, z)` extruded vertically along `Y` by `height`.
pub(super) fn plan_extrusion(
    height: f64,
    pts: &[f64],
    bevel: f64,
) -> Result<([f64; 3], [f64; 3], String)> {
    ensure!(
        (6..=512).contains(&pts.len())
            && pts.len() % 2 == 0
            && pts.iter().all(|x| x.abs() < 1e8)
            && height > 0.
            && height < 1e8
            && bevel >= 0.
            && bevel * 2. < height,
        "plan expects height and 3..256 ordered xz pairs"
    );
    let mut v: Vec<_> = pts
        .chunks_exact(2)
        .map(|p| DVec2::new(p[0], -p[1]))
        .collect();
    let n = v.len();
    let mut area = 0.;
    for i in 0..n {
        let (a, b) = (v[i], v[(i + 1) % n]);
        ensure!(
            a.distance(b) > 2. * bevel + 1e-9,
            "duplicate or short plan edge"
        );
        area += a.perp_dot(b);
        for j in i + 2..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let (c, d) = (v[j], v[(j + 1) % n]);
            let side = |x: DVec2, y: DVec2, z: DVec2| (y - x).perp_dot(z - x);
            let overlap = a.min(b).max(c.min(d)).cmple(a.max(b).min(c.max(d))).all();
            ensure!(
                !overlap
                    || side(a, b, c) * side(a, b, d) > 0.
                    || side(c, d, a) * side(c, d, b) > 0.,
                "self-intersecting plan contour"
            )
        }
    }
    ensure!(area.abs() > 1e-12, "degenerate plan contour");
    if area < 0. {
        v.reverse()
    }
    let lo = v.iter().copied().reduce(DVec2::min).unwrap();
    let hi = v.iter().copied().reduce(DVec2::max).unwrap();
    let mid = (lo + hi) / 2.;
    let mut src = String::from("extrude2d([");
    for (i, &a) in v.iter().enumerate() {
        let p = a - mid;
        if i > 0 {
            src.push(',')
        }
        write!(src, "({},{})", p.x, p.y)?;
    }
    write!(src, "],{},{})", -height / 2., height / 2.)?;
    if bevel > 0. {
        write!(src, " | bevel(all,{bevel},segs=1)")?
    }
    // Note: Sculta (x, y_sc, z_sc) maps to glTF (x, z_sc, -y_sc), so origin z = -mid.y.
    Ok(([mid.x, 0., -mid.y], [(hi - lo).x, height, (hi - lo).y], src))
}
