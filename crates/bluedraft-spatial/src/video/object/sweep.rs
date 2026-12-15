//! Search for paired exterior contours that persist across an orbit.
//! A narrow mask can cover only the most conspicuous surface. Check for
//! longer wall segments before accepting a border as a physical endpoint.
use super::Sample;
use glam::{DMat3, DVec3};
use image::GrayImage;
#[derive(Clone, Copy, Debug, Default)]
struct Pair {
    left: f32,
    right: f32,
    tilt: f32,
    y: f32,
    score: f32,
}
impl Pair {
    fn radius(&self) -> f32 {
        (self.right - self.left) * 0.5
    }
    fn mid(&self, y: f32) -> f32 {
        (self.left + self.right) * 0.5 + (y - self.y) * self.tilt
    }
}
#[derive(Debug)]
struct Edges {
    w: usize,
    h: usize,
    step: usize,
    e: Vec<f32>,
    cross: Vec<f32>,
}
impl Edges {
    fn new(rgb: &image::RgbImage) -> Self {
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let step = (h / 145).clamp(2, 6);
        let mut e = vec![0.; w * h.div_ceil(step)];
        let mut cross = e.clone();
        let raw = rgb.as_raw().as_chunks::<3>().0;
        let strength = |p: [u8; 3], q: [u8; 3]| -> f32 {
            p[0].abs_diff(q[0])
                .max(p[1].abs_diff(q[1]))
                .max(p[2].abs_diff(q[2])) as f32
        };
        for y in (step..h - step).step_by(step) {
            for x in 2..w - 2 {
                let i = y * w + x;
                let j = y / step * w + x;
                let dx = strength(raw[i - 2], raw[i + 1]);
                let dy = strength(raw[i - w * 2], raw[i + w]);
                e[j] = dx / (14. + dx + dy * 0.75);
                cross[j] = dy / (14. + dy + dx * 0.75);
            }
        }
        Self {
            w,
            h,
            step,
            e,
            cross,
        }
    }
    fn proposal(&self, sample: &Sample) -> Pair {
        let (w, h) = (self.w as f32, self.h as f32);
        let p = &sample.projection;
        let mut best = Pair::default();
        let mut lines = vec![(0f32, 0f32); self.w];
        let n = (self.h / (10 * self.step)).clamp(6, 22) as i32;
        for level in 2..=5 {
            let y0 = (self.h * level / 7 / self.step) as i32;
            let y = (y0 as usize * self.step) as f32;
            let vy = p[1][1] as f32 - y * p[2][1] as f32;
            if vy.abs() < h * 0.28 {
                continue;
            }
            let slope = |x: f32| ((p[0][1] as f32 - x * p[2][1] as f32) / vy).clamp(-0.6, 0.6);
            let wh = (n * self.step as i32) as f32;
            // Matched lines need not be parallel in the image. Use the recovered
            // vertical vanishing point as a guide and allow modest camera roll.
            lines.fill((0., 0.));
            for x in (self.w / 10..self.w * 9 / 10).step_by(2) {
                let m = slope(x as f32);
                for rot in -4i32..=4 {
                    let v = m + rot as f32 * 2. / wh;
                    let mut a = 0.;
                    let mut b = 0.;
                    for dy in -n..=n {
                        let u = (x as f32 + dy as f32 * v * self.step as f32 + 0.5) as usize;
                        if u <= 2 || u >= self.w - 2 {
                            continue;
                        }
                        let j = (y0 + dy) as usize * self.w + u;
                        let s = self.e[j]
                            .max(self.e[j - 1] * 0.91)
                            .max(self.e[j + 1] * 0.91);
                        if dy < 0 {
                            a += s
                        } else if dy > 0 {
                            b += s
                        }
                    }
                    let q = (0.7 * (a + b) * 0.5 + 0.3 * a.min(b)) / n as f32
                        - rot.abs() as f32 * 0.006;
                    if q > lines[x].0 {
                        lines[x] = (q, v)
                    }
                }
            }
            for l in (self.w / 10..self.w * 6 / 10).step_by(2) {
                let (a, m) = lines[l];
                if a < 0.34 {
                    continue;
                }
                for r in ((self.w / 10)..(self.w * 9 / 10)).step_by(2) {
                    let width = r as f32 - l as f32;
                    if width < 0.135 * w || width > 0.48 * w {
                        continue;
                    }
                    let (b, v) = lines[r];
                    let center = (l + r) as f32 * 0.5;
                    let offset = ((center / w) - 0.5).abs();
                    let skew = (m - v - (slope(l as f32) - slope(r as f32))).abs();
                    if b < 0.34 || offset > 0.205 || skew > 0.19 {
                        continue;
                    }
                    let score = 0.6 * a.min(b) + 0.2 * (a + b)
                        - offset * 0.51
                        - skew * 0.43
                        - (width / w - 0.28).abs() * 0.27
                        - ((y / h) - 0.5).abs() * 0.13;
                    if score > best.score {
                        best = Pair {
                            left: l as f32,
                            right: r as f32,
                            tilt: (m + v) * 0.5,
                            y,
                            score,
                        }
                    }
                }
            }
        }
        best
    }
}
fn median(mut v: Vec<f64>) -> f64 {
    let n = v.len() / 2;
    *v.select_nth_unstable_by(n, f64::total_cmp).1
}
fn normal(s: &Sample, x: f64, y: f64, m: f64) -> DVec3 {
    let row = |i: usize| {
        let a = s.projection[i];
        DVec3::new(a[0], a[1], a[2])
    };
    (row(0) - row(1) * m - row(2) * (x - y * m)).normalize_or_zero()
}
#[derive(Clone, Copy, Debug)]
struct Axis {
    c: DVec3,
    u: DVec3,
    r: f64,
}
struct View<'a> {
    s: &'a Sample<'a>,
    edge: Edges,
    pair: Pair,
}
fn initial(v: &[View], mask: bool) -> Option<Axis> {
    let mut lines = Vec::new();
    for view in v {
        let s = view.s;
        let p = view.pair;
        let [l, t, r, b] = s.rect;
        let (cx, y, rx, m) = if mask {
            (
                ((l + r) as f64) * 0.5,
                (t + b) as f64 * 0.5,
                (r - l) as f64 * 0.5,
                0.,
            )
        } else {
            if p.score < 0.39 {
                continue;
            }
            let y = view.edge.h as f32 * 0.54;
            (p.mid(y) as f64, y as f64, p.radius() as f64, p.tilt as f64)
        };
        let proj = &s.projection;
        let focal = DVec3::new(proj[0][0], proj[0][1], proj[0][2])
            .cross(DVec3::new(proj[2][0], proj[2][1], proj[2][2]))
            .length();
        let basis = DMat3::from_cols_array_2d(&proj.map(|p| [p[0], p[1], p[2]])).transpose();
        if basis.determinant().abs() < 1e-10 || focal <= 0. {
            return None;
        }
        let inv = basis.inverse();
        let ray = (inv * DVec3::new(cx, y, 1.)).try_normalize()?;
        let n = normal(s, cx, y, m);
        lines.push((s, ray, n, rx / focal));
    }
    if lines.len() < 4 || lines.len() * 3 < v.len() * 2 {
        return None;
    }
    let mut c = DVec3::ZERO;
    let mut u = DVec3::Y;
    for i in 0..5 {
        let mut a = DMat3::ZERO;
        let mut b = DVec3::ZERO;
        let mut uu = DMat3::IDENTITY * 0.12;
        for &(s, ray, n, scale) in &lines {
            let err = (c - s.eye).dot(n).abs() / ((c - s.eye).dot(ray) * scale).max(1e-8);
            let w = if i == 0 {
                1.
            } else {
                1. / (1. + (err / 0.23).powi(2))
            };
            let plane = outer(n) * w;
            let z = if mask || i == 0 { 0.45 } else { 0.02 };
            let m = plane + (DMat3::IDENTITY - outer(ray)) * (z * w);
            a += m;
            b += m * s.eye;
            uu += plane;
        }
        if a.determinant() < 1e-9 {
            return None;
        }
        c = a.inverse() * b;
        if !mask {
            u = (uu.inverse() * DVec3::Y).try_normalize()?
        }
    }
    let r = median(
        lines
            .iter()
            .map(|(s, ray, _, scale)| (c - s.eye).dot(*ray) * scale)
            .collect(),
    );
    if !c.is_finite() || r <= 1e-8 || !r.is_finite() || u.y < 0.94 {
        return None;
    }
    Some(Axis { c, u, r })
}
fn outer(d: DVec3) -> DMat3 {
    DMat3::from_cols(d * d.x, d * d.y, d * d.z)
}
fn sides(s: &Sample, a: Axis, r: f64) -> Option<[DVec3; 2]> {
    let d = s.eye - a.c;
    let q = d - a.u * d.dot(a.u);
    let r = r * a.r;
    let n = r / q.length();
    if !n.is_finite() || n > 0.85 {
        return None;
    }
    let x = q.normalize();
    let y = a.u.cross(x) * (1. - n * n).sqrt();
    Some([(x * n - y) * r, (x * n + y) * r])
}
impl Edges {
    #[inline]
    fn peak(&self, x: f64, y: f64, blur: usize) -> f32 {
        let yi = (y / self.step as f64).round() as usize;
        let xi = x.round() as usize;
        if xi < blur + 1 || xi >= self.w - blur - 1 || yi == 0 || yi >= self.e.len() / self.w {
            return 0.;
        }
        let row = &self.e[yi * self.w..][..self.w];
        let mut e = row[xi];
        for di in 1..=blur {
            e = e.max((row[xi - di].max(row[xi + di])) * (1. - 0.24 * di as f32 / blur as f32));
        }
        e
    }
}
fn fit(v: &[View], mut a: Axis) -> (Axis, f32) {
    let r = a.r;
    let cost = |a: Axis, blur: usize| {
        let mut total = 0.;
        for view in v {
            let s = view.s;
            let Some(offsets) = sides(s, a, 1.) else {
                continue;
            };
            let mut pair = [0.; 2];
            for (j, d) in offsets.into_iter().enumerate() {
                let (p, z) = s.project(a.c + d);
                if z <= 0. {
                    continue;
                }
                let (q, _) = s.project(a.c + d + a.u * r);
                for id in -5..=5 {
                    let u = p + (q - p) * (id as f64 * 0.15);
                    pair[j] += view.edge.peak(u.x, u.y, blur);
                }
            }
            total += 0.32 * (pair[0] + pair[1]) + 0.36 * pair[0].min(pair[1]);
        }
        total / (v.len() * 11) as f32
    };
    let mut best = 0.;
    for (step, blur) in [(0.15, 6), (0.085, 4), (0.05, 3), (0.026, 2), (0.014, 1)] {
        best = cost(a, blur);
        for dim in [0, 1, 2, 0, 1, 2, 3, 4] {
            let cur = a;
            for sign in [-1., 1.] {
                let mut z = cur;
                let s = step * sign;
                match dim {
                    0 => z.c.x += s * r,
                    1 => z.c.z += s * r,
                    2 => z.r += s * r,
                    3 => z.u = (cur.u + DVec3::X * s * 0.5).normalize(),
                    _ => z.u = (cur.u + DVec3::Z * s * 0.5).normalize(),
                }
                if z.r < r * 0.65 || z.r > r * 1.35 || z.u.y < 0.94 {
                    continue;
                }
                let sc = cost(z, blur);
                if sc > best {
                    best = sc;
                    a = z;
                }
            }
        }
    }
    (a, best)
}
const N: usize = 32;
const STEP: f64 = 0.10;
fn scale(k: usize) -> f64 {
    (k + 5) as f64 * 0.04
}
fn evidence(v: &[View], a: Axis, y: f64, k: usize) -> f32 {
    let mut sum = 0.;
    for view in v {
        let s = view.s;
        let Some(off) = sides(s, a, scale(k)) else {
            continue;
        };
        let [l, r] = off.map(|d| {
            let (p, z) = s.project(a.c + d + a.u * (a.r * y));
            if z <= 0. {
                return 0.;
            }
            let mid = view.edge.peak(p.x, p.y, 3);
            let bg = (view.edge.peak(p.x - 9., p.y, 2) + view.edge.peak(p.x + 9., p.y, 2)) * 0.5;
            mid - 0.52 * bg
        });
        sum += 0.28 * (l + r) + 0.44 * l.min(r)
    }
    sum / v.len() as f32
}
fn end(v: &[View], a: Axis, y: f64, k: usize) -> f32 {
    let mut sum = 0.;
    for view in v {
        let s = view.s;
        let r = scale(k) * a.r;
        let d = s.eye - a.c;
        let axis = (d - a.u * d.dot(a.u)).normalize_or_zero();
        let tangent = axis.cross(a.u);
        let origin = a.c + a.u * (a.r * y);
        let mut total = 0.;
        for i in -3..=3 {
            let u = i as f64 * 0.22;
            let sign = if (s.eye - origin).dot(a.u) * y > 0. {
                -1.
            } else {
                1.
            };
            let p = origin + (axis * (1. - u * u).sqrt() * sign + tangent * u) * r;
            let (px, z) = s.project(p);
            if z <= 0. {
                continue;
            }
            let e = &view.edge;
            let x = px.x as isize;
            let y = (px.y / e.step as f64).round() as isize;
            if x < 1 || x >= e.w as isize - 1 || y < 4 || y >= (e.cross.len() / e.w) as isize - 4 {
                continue;
            }
            let j = y as usize * e.w + x as usize;
            let peak = e.cross[j]
                .max(e.cross[j - e.w] * 0.89)
                .max(e.cross[j + e.w] * 0.89);
            total += peak - 0.35 * (e.cross[j - 4 * e.w] + e.cross[j + 4 * e.w]);
        }
        sum += total / 7.
    }
    sum / v.len() as f32
}
// An interior pattern can supply stronger local gradients than the object
// edge. Seek corroboration for a wider boundary from the existing masks.
// A vote requires a closed span on both sides of a projected axis point.
// Clipped or badly off-centre runs (often a connected prop) do not vote.
fn exterior_radius(views: &[View], a: Axis, y: f64) -> Option<f64> {
    let mut radii = [0.; 16];
    let mut count = 0;
    if views.len() > radii.len() {
        return None;
    }
    for view in views {
        let s = view.s;
        let Some(sides) = sides(s, a, 1.) else {
            continue;
        };
        let point = a.c + a.u * (a.r * y);
        let [(p, z), (q, t)] = sides.map(|off| s.project(point + off));
        if z <= 0. || t <= 0. || !p.is_finite() || !q.is_finite() {
            continue;
        }
        let center = (p + q) * 0.5;
        let half = (p - q) * 0.5;
        if half.length_squared() < 144. {
            continue;
        }
        let occupied = |r: f64| {
            let u = center + half * r;
            if u.x < 0. || u.y < 0. || u.x >= view.edge.w as f64 || u.y >= view.edge.h as f64 {
                return None;
            }
            Some(s.mask.as_raw()[u.y as usize * view.edge.w + u.x as usize] >= 128)
        };
        if occupied(0.) != Some(true) {
            continue;
        }
        let span = |sign: f64| -> Option<f64> {
            for i in 1..=20 {
                let r = i as f64 / 12.;
                if !occupied(sign * r)? {
                    return Some(r - 1. / 24.);
                }
            }
            None
        };
        if let (Some(l), Some(r)) = (span(-1.), span(1.)) {
            if l.min(r) > l.max(r) * 0.5 {
                radii[count] = (l + r) * 0.5;
                count += 1;
            }
        }
    }
    let radii = &mut radii[..count];
    if radii.len() * 2 < views.len() || radii.is_empty() {
        return None;
    }
    let n = radii.len() / 2;
    let r = *radii.select_nth_unstable_by(n, f64::total_cmp).1;
    (radii.iter().filter(|&&x| (x - r).abs() < 0.2).count() * 2 >= views.len()).then_some(r)
}

// Use the wider boundary only to resolve competition between visible
// edges. A prior by itself must not extend a profile or raise its score.
fn interior_penalty(r: f64, support: Option<f64>) -> f32 {
    let Some(s) = support else { return 0. };
    ((s - r - 0.16).clamp(0., 0.25) * 0.65) as f32
}

fn path(v: &[View], a: Axis, sign: f64) -> Vec<(usize, f32)> {
    let mut prev = [f32::NEG_INFINITY; N];
    prev[20] = 0.;
    let mut links = Vec::new();
    let mut best = (f32::NEG_INFINITY, 0, 0);
    // A short dropout in the previous mask should not abruptly remove
    // all support. Taper the penalty over at most one radius, only across
    // missing observations. A directly supported narrowing takes priority.
    let radii: [_; 62] =
        std::array::from_fn(|j| exterior_radius(v, a, sign * STEP * (j + 1) as f64));
    for i in 1..=62_usize {
        let y = sign * STEP * i as f64;
        let prior = radii[i - 1].or_else(|| {
            let j = i - 1;
            let lo = j.saturating_sub(10);
            let hi = (j + 11).min(radii.len());
            radii[lo..hi]
                .iter()
                .enumerate()
                .filter_map(|(k, r)| r.map(|q| q - 0.035 * (k + lo).abs_diff(j) as f64))
                .max_by(f64::total_cmp)
        });
        let mut row = [(0, f32::NEG_INFINITY); N];
        let mut scores = [f32::NEG_INFINITY; N];
        for k in 0..N {
            let mut c = f32::NEG_INFINITY;
            let mut link = 0;
            for (j, &p) in prev
                .iter()
                .enumerate()
                .take(k + 4)
                .skip(k.saturating_sub(3))
            {
                let delta = j.abs_diff(k) as f32;
                let sc = p - delta * 0.042 - delta * delta * 0.007;
                if sc > c {
                    link = j;
                    c = sc
                }
            }
            if !c.is_finite() {
                continue;
            }
            let strength = evidence(v, a, y, k);
            let score = c + strength - 0.225 - interior_penalty(scale(k), prior);
            row[k] = (link, strength);
            scores[k] = score;
            let terminal = if score + 2. > best.0 {
                score + end(v, a, y, k) * 2.8
            } else {
                score
            };
            if terminal > best.0 {
                best = (terminal, i, k)
            }
        }
        links.push(row);
        prev = scores;
        if scores.into_iter().fold(f32::NEG_INFINITY, f32::max) < best.0 - 2.5 {
            break;
        }
    }
    let mut p = Vec::new();
    let mut k = best.2;
    for row in links[..best.1].iter().rev() {
        p.push((k, row[k].1));
        k = row[k].0;
    }
    p.reverse();
    p
}
fn orient(v: &[View], a: Axis) -> Axis {
    let quality = |z: Axis| {
        let mut score = 0.;
        for iy in [-23, -18, -12, -6, 6, 12, 18, 23, 28, 33, 38, 43] {
            let y = iy as f64 * 0.1;
            let mut best = 0f32;
            for k in (2..28).step_by(2) {
                let q = evidence(v, z, y, k);
                best = best.max(q);
            }
            score += (best - 0.26).max(0.);
        }
        score
    };
    let mut b = a;
    let mut best = quality(a);
    for delta in [0.057, 0.023] {
        let start = b.u;
        for x in -2..=2 {
            for z in -2..=2 {
                if x == 0 && z == 0 {
                    continue;
                }
                let u = (start + DVec3::new(x as f64 * delta, 0., z as f64 * delta)).normalize();
                if u.y < 0.94 {
                    continue;
                }
                let s = Axis { u, ..a };
                let q = quality(s);
                if q > best {
                    best = q;
                    b = s
                }
            }
        }
    }
    b
}
// Project the rings into the source frame. The outer envelope is a
// candidate foreground boundary only. It contributes no stereo evidence.
fn raster(s: &Sample, a: Axis, profile: &[(f64, f64)]) -> Option<GrayImage> {
    let (w, h) = s.mask.dimensions();
    let mut ext = vec![(w, 0u32); h as usize];
    let dir = a.u.any_orthonormal_vector();
    let ortho = a.u.cross(dir);
    const SIDES: usize = 40;
    let mut old = [glam::DVec2::ZERO; SIDES];
    let mut line = |p: glam::DVec2, q: glam::DVec2| {
        let (p, q) = if p.y <= q.y { (p, q) } else { (q, p) };
        let start = ((p.y - 0.5).ceil() as u32).min(h);
        let end = ((q.y - 0.5).ceil() as u32).min(h);
        if start == end {
            return;
        }
        let slope = (q.x - p.x) / (q.y - p.y);
        for y in start..end {
            let x = ((p.x + slope * (y as f64 + 0.5 - p.y)).round() as u32).min(w);
            let e = &mut ext[y as usize];
            e.0 = e.0.min(x);
            e.1 = e.1.max(x);
        }
    };
    let circle: [DVec3; SIDES] = std::array::from_fn(|k| {
        let (sn, cs) = (k as f64 * std::f64::consts::TAU / SIDES as f64).sin_cos();
        ortho * sn + dir * cs
    });
    for (i, &(y, r)) in profile.iter().enumerate() {
        let mut row = old;
        for (j, off) in circle.iter().enumerate() {
            let (p, z) = s.project(a.c + (a.u * y + *off * r) * a.r);
            if !p.is_finite() || z <= 0. {
                return None;
            }
            row[j] = p;
            if i > 0 {
                line(old[j], p)
            }
        }
        for j in 0..SIDES {
            line(row[j], row[(j + 1) % SIDES])
        }
        old = row;
    }
    let mut img = GrayImage::new(w, h);
    for (row, (x, y)) in img.as_mut().chunks_exact_mut(w as usize).zip(ext) {
        if x < y {
            row[x as usize..y as usize].fill(255)
        }
    }
    Some(img)
}
pub(super) fn propose(samples: &[&Sample]) -> Option<(Vec<GrayImage>, super::Region)> {
    if samples.len() < 5
        || samples.iter().any(|s| {
            s.mask.width() < 96
                || s.mask.height() < 96
                || s.mask.dimensions() != s.fr.rgb.dimensions()
                || s.mask.width().max(s.mask.height()) > 1280
        })
    {
        return None;
    }
    // A short or moving edge in one camera is not enough to
    // justify a fit. Run independent projections on the bounded video pool.
    let chunk = samples.len().div_ceil(super::super::workers(4));
    let views: Vec<View> = std::thread::scope(|scope| {
        let jobs = samples
            .chunks(chunk)
            .map(|group| {
                scope.spawn(move || {
                    group
                        .iter()
                        .map(|s| {
                            let edge = Edges::new(&s.fr.rgb);
                            let pair = edge.proposal(s);
                            View { s, edge, pair }
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>();
        jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
    });
    let v = &views;
    let (a, q) = [false, true]
        .into_iter()
        .filter_map(|m| initial(v, m))
        .map(|a| fit(v, a))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    if q < 0.50 {
        return None;
    }
    // A fitted camera tilt can come from a printed band instead of the silhouette.
    // Test the gravity direction against the oblique fit using both ends and
    // both sidewalls. Do not reward extending through unobserved rows.
    let fitted = orient(v, a);
    let (_, a, down, up) = [fitted, Axis { u: DVec3::Y, ..a }]
        .into_iter()
        .filter_map(|a| {
            let down = path(v, a, -1.);
            let up = path(v, a, 1.);
            if up.len() + down.len() < 52 || up.len().min(down.len()) < 9 {
                return None;
            }
            let score = |seq: &[(usize, f32)], sign: f64| {
                let term = end(v, a, sign * STEP * seq.len() as f64, seq.last().unwrap().0);
                seq.iter().map(|l| l.1 - 0.225).sum::<f32>() + term * 2.8
            };
            Some((score(&up, 1.) + score(&down, -1.), a, down, up))
        })
        .max_by(|x, y| x.0.total_cmp(&y.0))?;
    let length = up.len() + down.len();

    let mut profile = Vec::new();
    for (i, (k, _)) in down.iter().enumerate().rev() {
        profile.push((-((i + 1) as f64) * STEP, scale(*k)))
    }
    profile.push((0., 1.));
    for (i, (k, _)) in up.iter().enumerate() {
        profile.push((((i + 1) as f64) * STEP, scale(*k)))
    }
    let average = up.iter().chain(&down).map(|x| x.1).sum::<f32>() / length as f32;
    let cap1 = end(v, a, STEP * up.len() as f64, up.last()?.0);
    let cap2 = end(v, a, -STEP * down.len() as f64, down.last()?.0);
    if average < 0.30 || cap1.max(cap2) < 0.29 {
        return None;
    }
    let mut interior_cuts = 0;
    let mut gaps = 0;
    let mut rival_sides = 0;
    let mut supported = 0;
    let masks = samples
        .iter()
        .map(|s| raster(s, a, &profile))
        .collect::<Option<Vec<_>>>()?;
    for (view, mask) in v.iter().zip(&masks) {
        interior_cuts += usize::from(loses_foreground(&view.s.fr.rgb, view.s.mask, mask));
        let (q, void, rival) = contours(mask, view.s.mask, &view.edge);
        rival_sides += usize::from(rival);
        if void {
            gaps += 1
        }
        supported += usize::from(q >= 0.30);
    }

    if interior_cuts * 2 >= v.len()
        || rival_sides * 2 >= v.len()
        || gaps * 2 >= v.len()
        || supported * 3 < v.len() * 2
    {
        return None;
    }
    let cy = (up.len() as f64 - down.len() as f64) * STEP * 0.5;
    let region = super::Region {
        center: a.c + a.u * a.r * cy,
        radius: profile
            .iter()
            .map(|&(y, r)| (y - cy).hypot(r))
            .fold(0., f64::max)
            * a.r
            * 1.09,
    };

    Some((masks, region))
}

// A strong interior marking can resemble two walls and two end caps.
// When the current mask separates a consistent backdrop, score the
// proposed *change* against that evidence. Ignore ambiguous colours
// and a narrow band on the outline. This is a veto, never a new mask.
fn loses_foreground(rgb: &image::RgbImage, old: &GrayImage, proposed: &GrayImage) -> bool {
    // Normalise against intensity to include cast shadows in the backdrop.
    fn tone([r, g, b]: [u8; 3]) -> [i32; 3] {
        let total = i32::from(r) + i32::from(g) + i32::from(b) + 24;
        [r, g, b].map(|v| (8 + i32::from(v)) * 256 / total)
    }
    let w = old.width() as usize;
    let h = old.height() as usize;
    let stride = (w.min(h) / 80).max(2);
    let before = old.as_raw();
    let after = proposed.as_raw();
    let src = rgb.as_raw().as_chunks::<3>().0;
    let mut hist = [[0usize; 256]; 3];
    let mut exterior = 0;
    let coords = || {
        (stride..h - stride)
            .step_by(stride)
            .flat_map(|y| (stride..w - stride).step_by(stride).map(move |x| y * w + x))
    };
    for i in coords() {
        if before[i] < 128 && after[i] < 128 {
            for (channel, v) in hist.iter_mut().zip(tone(src[i])) {
                channel[v as usize] += 1
            }
            exterior += 1;
        }
    }
    if exterior * stride * stride < w * h / 4 {
        return false;
    }
    let bg = hist.map(|row| {
        let mut n = 0;
        row.iter()
            .position(|v| {
                n += v;
                n * 2 >= exterior
            })
            .unwrap() as i32
    });
    let mut agreed = 0;
    let mut foreground = 0;
    let mut distinct = 0;
    let mut lost = 0;
    let mut saved = 0;
    for i in coords() {
        let d = tone(src[i])
            .into_iter()
            .zip(bg)
            .map(|(x, y)| (x - y).abs())
            .max()
            .unwrap();
        let stay = d <= 14;
        let separate = d >= 26;
        match (before[i] >= 128, after[i] >= 128) {
            (false, false) => agreed += usize::from(stay),
            (true, now) => {
                foreground += 1;
                distinct += usize::from(separate);
                if !now {
                    saved += usize::from(stay);
                    if separate
                        && [i - stride, i + stride, i - stride * w, i + stride * w]
                            .iter()
                            .all(|&k| before[k] >= 128)
                    {
                        lost += 1;
                    }
                }
            }
            (false, true) => saved += usize::from(separate),
        }
    }
    agreed * 5 >= 4 * exterior
        && distinct * 4 >= 3 * foreground
        && lost > saved
        && (lost - saved) * 20 >= foreground
}

// Require agreement on individual views too. A solid silhouette cannot
// explain a repeated hole, or two disconnected foreground supports.
fn contours(mask: &GrayImage, previous: &GrayImage, e: &Edges) -> (f32, bool, bool) {
    // A compact fit can quietly select one of two adjacent solids. Look
    // for a substantial, already supported outer span beyond either side.
    // Do not veto a disjoint recovery or compete with weak background cuts.
    let mut rival_rows = 0;
    let mut overlap_rows = 0;
    let mut count = 0;
    let mut score = 0.;
    let mut hollow = 0;
    for (i, row) in mask.as_raw().chunks_exact(e.w).enumerate().step_by(e.step) {
        let Some(l) = row.iter().position(|&x| x != 0) else {
            continue;
        };
        let r = row.iter().rposition(|&x| x != 0).unwrap() + 1;
        if r - l < 12 {
            continue;
        }
        let line = &previous.as_raw()[i * e.w..(i + 1) * e.w];
        let old = &line[l..r];
        if let (Some(x), Some(y)) = (
            old.iter().position(|&x| x != 0),
            old.iter().rposition(|&x| x != 0),
        ) {
            if old[x..=y]
                .split(|&v| v != 0)
                .any(|gap| gap.len() > (r - l) / 6)
            {
                hollow += 1
            }
        }
        let a = e.peak(l as f64, i as f64, 4);
        let b = e.peak(r as f64, i as f64, 4);
        if old.iter().filter(|&&v| v >= 128).count() * 4 >= 3 * old.len() {
            overlap_rows += 1;
            let first = line.iter().position(|&v| v >= 128).unwrap();
            let last = line.iter().rposition(|&v| v >= 128).unwrap() + 1;
            let credible = |x: usize, cut: f32| {
                let original = e.peak(x as f64, i as f64, 4);
                original >= 0.45 && original + 0.10 >= cut
            };
            // Require connected foreground extending far past the cut.
            let span = (r - l) / 3;
            if (first + span < l
                && line[l - span..l].iter().all(|&v| v >= 128)
                && credible(first, a))
                || (last > r + span
                    && line[r..r + span].iter().all(|&v| v >= 128)
                    && credible(last, b))
            {
                rival_rows += 1;
            }
        }
        score += 0.25 * (a + b) + 0.5 * a.min(b);
        count += 1;
    }
    (
        score / count.max(1) as f32,
        hollow * 10 > count,
        overlap_rows * 3 >= count * 2 && rival_rows * 2 > count,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::{decode::frames_from_rgb, sfm::Intrinsics, VideoFramePose};
    use image::{Luma, Rgb, RgbImage};

    #[test]
    fn opposed_walls_extend_a_band_but_do_not_cover_an_aperture() {
        let k = Intrinsics::from_fov_deg(240, 320, 57.);
        let image = RgbImage::from_fn(240, 320, |x, y| {
            let val = if (88..152).contains(&x) && (57..263).contains(&y) {
                42
            } else {
                211
            };
            Rgb([val; 3])
        });
        let images = frames_from_rgb((0..7).map(|i| (i * 80, image.clone())).collect());
        let poses = (0..7)
            .map(|i| {
                let angle = (i as f64 - 3.) * 0.17;
                VideoFramePose {
                    frame_index: i,
                    time_ms: i as u64 * 80,
                    eye: [6. * angle.sin(), 0., 6. * angle.cos()],
                    target: [0.; 3],
                    up: [0., 1., 0.],
                    is_keyframe: true,
                    pose_source: "measured".into(),
                    inliers: 24,
                    reproj_err_px: 0.,
                    rgb_file: None,
                    depth_file: None,
                }
            })
            .collect::<Vec<_>>();
        let band = GrayImage::from_fn(240, 320, |x, y| {
            Luma([if (88..152).contains(&x) && (110..210).contains(&y) {
                255
            } else {
                0
            }])
        });
        let gap = GrayImage::from_fn(240, 320, |x, y| {
            Luma([if (109..131).contains(&x) {
                0
            } else {
                band[(x, y)][0]
            }])
        });
        for (m, should_extend) in [(&band, true), (&gap, false)] {
            let samples = poses
                .iter()
                .zip(&images)
                .map(|(p, f)| Sample::new(f, m, p, &k).unwrap())
                .collect::<Vec<_>>();
            let views = samples.iter().collect::<Vec<_>>();
            assert!(propose(&views[..4]).is_none());
            let found = propose(&views);
            assert_eq!(found.is_some(), should_extend);
            if let Some((out, bounds)) = found {
                assert!(bounds.radius.is_finite() && bounds.radius > 1.5);
                assert!(out.iter().all(|a| a[(120, 85)][0] == 255
                    && a[(120, 246)][0] == 255
                    && a[(75, 150)][0] == 0));
            }
        }
    }
    #[test]
    fn reject_print_inside_intact_silhouette_but_allow_recapture() {
        let frame = RgbImage::from_fn(180, 260, |x, y| {
            if (65..115).contains(&x) && (80..220).contains(&y) {
                Rgb([240, 245, 180])
            } else if (40..140).contains(&x) && (30..230).contains(&y) {
                Rgb([119, 78, 50])
            } else if x > 128 {
                Rgb([38, 49, 76])
            } else {
                Rgb([98, 129, 201])
            }
        });
        let print = GrayImage::from_fn(180, 260, |x, y| {
            Luma([if (65..115).contains(&x) && (80..220).contains(&y) {
                255
            } else {
                0
            }])
        });
        let shell = GrayImage::from_fn(180, 260, |x, y| {
            Luma([if (40..140).contains(&x) && (30..230).contains(&y) {
                255
            } else {
                0
            }])
        });
        assert!(loses_foreground(&frame, &shell, &print));
        assert!(!loses_foreground(&frame, &print, &shell));
        assert!(!loses_foreground(&frame, &shell, &shell));
        assert!(!loses_foreground(&RgbImage::new(180, 260), &shell, &print));
    }
    #[test]
    fn only_a_wider_supported_edge_can_penalise_an_internal_cut() {
        assert!(interior_penalty(0.5, Some(1.)) > 0.1);
        assert_eq!(interior_penalty(0.95, Some(1.)), 0.);
        assert_eq!(interior_penalty(1.0, Some(0.5)), 0.);
        assert_eq!(interior_penalty(0.5, None), 0.);
    }
    #[test]
    fn supported_outer_wall_prevents_selecting_one_lobe() {
        let part = |r| {
            GrayImage::from_fn(156, 204, |x, y| {
                Luma([if (20..r).contains(&x) && (12..180).contains(&y) {
                    255
                } else {
                    0
                }])
            })
        };
        let (both, half) = (part(132), part(76));
        let frame = |outer| {
            Edges::new(&RgbImage::from_fn(156, 204, |x, y| {
                let v = if half[(x, y)][0] != 0 {
                    210
                } else if outer && both[(x, y)][0] != 0 {
                    102
                } else {
                    42
                };
                Rgb([v; 3])
            }))
        };
        assert!(contours(&half, &both, &frame(true)).2);
        assert!(!contours(&half, &both, &frame(false)).2);
        assert!(!contours(&both, &half, &frame(true)).2);
    }
    #[test]
    fn missing_or_clipped_image_edges_supply_no_support() {
        let e = Edges::new(&RgbImage::from_pixel(96, 96, Rgb([55; 3])));
        let mask = GrayImage::from_pixel(96, 96, Luma([255]));
        assert_eq!(e.peak(-12., 4., 2), 0.);
        assert_eq!(e.peak(f64::INFINITY, 3., 2), 0.);
        assert_eq!(contours(&mask, &mask, &e), (0., false, false));
    }
}
