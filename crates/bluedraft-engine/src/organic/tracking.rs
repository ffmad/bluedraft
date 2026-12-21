//! Rig-conditioned capture. Orthographic Y-up views. Frame zero supplies
//! magnification and offsets. In one view we only fit image-plane degrees
//! of freedom. A synchronized orthogonal view observes Z and out-of-plane bends.
//! The residual uses a z-buffer of actual skin triangles at each iteration.
use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use glam::DVec2;
use image::ImageReader;
use std::io::Cursor;

struct Mask {
    w: usize,
    h: usize,
    fg: Vec<bool>,
    luma: Vec<u8>,
    rgb: Vec<u8>,
    area: usize,
    center: DVec2,
    min: DVec2,
    max: DVec2,
}
fn median(mut xs: Vec<u8>) -> u8 {
    let mid = xs.len() / 2;
    *xs.select_nth_unstable(mid).1
}
impl Mask {
    fn decode(s: &str) -> Result<Self> {
        ensure!(s.len() < 1_600_000, "video frame too large");
        let bytes = STANDARD.decode(s)?;
        let reader = || ImageReader::new(Cursor::new(&bytes)).with_guessed_format();
        let (w, h) = reader()?.into_dimensions()?;
        ensure!(
            (72..=512).contains(&w) && (72..=512).contains(&h),
            "scale video frames to 72–512 pixels per side"
        );
        let img = reader()?.decode()?.to_rgb8();
        let (w, h) = (w as usize, h as usize);
        let border = (0..w * h)
            .filter(|&i| {
                let (x, y) = (i % w, i / w);
                x < 3 || x + 3 >= w || y < 3 || y + 3 >= h
            })
            .collect::<Vec<_>>();
        let b: [i32; 3] = std::array::from_fn(|k| {
            median(border.iter().map(|&i| img.as_raw()[i * 3 + k]).collect()) as i32
        });
        let mut fg = img
            .pixels()
            .map(|px| {
                let diff = (0..3).map(|k| (b[k] - px.0[k] as i32).pow(2)).sum::<i32>();
                diff > 34 * 34
            })
            .collect::<Vec<_>>();
        ensure!(border.iter().filter(|&&i|fg[i]).count()*40<border.len(),"Use a locked camera and a plain background. Leave a clear border around the whole character.");
        // A tiny disconnected island can otherwise define the entire frame scale.
        let mut used = vec![false; fg.len()];
        let mut queue = vec![];
        for i in 0..fg.len() {
            if used[i] || !fg[i] {
                continue;
            }
            queue.clear();
            queue.push(i);
            used[i] = true;
            let mut head = 0;
            while head < queue.len() {
                let v = queue[head];
                head += 1;
                for n in [v.wrapping_sub(1), v + 1, v.wrapping_sub(w), v + w] {
                    if n < fg.len() && fg[n] && !used[n] && (v % w).abs_diff(n % w) <= 1 {
                        used[n] = true;
                        queue.push(n)
                    }
                }
            }
            if queue.len() < 9 {
                for &v in &queue {
                    fg[v] = false
                }
            }
        }
        let mut m = Self::new(w, h, fg);
        m.rgb = img.as_raw().clone();
        m.luma = img
            .pixels()
            .map(|p| ((p[0] as u16 + 2 * p[1] as u16 + p[2] as u16) / 4) as u8)
            .collect();
        ensure!(
            m.area >= w * h / 50 && m.area * 10 < w * h * 9 && (m.max - m.min).min_element() > 20.,
            "The whole character must be visible against a contrasting backdrop."
        );
        ensure!(
            m.min.min_element() >= 1.
                && (DVec2::new(w as f64, h as f64) - m.max).min_element() > 1.,
            "The character leaves the frame."
        );
        Ok(m)
    }
    fn new(w: usize, h: usize, fg: Vec<bool>) -> Self {
        let mut area = 0;
        let mut center = DVec2::ZERO;
        let (mut min, mut max) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
        for (i, &on) in fg.iter().enumerate() {
            if on {
                let p = DVec2::new((i % w) as f64, (i / w) as f64);
                min = min.min(p);
                max = max.max(p);
                area += 1;
                center += p;
            }
        }
        Self {
            w,
            h,
            fg,
            luma: Vec::new(),
            rgb: Vec::new(),
            area,
            center: center / (area.max(1) as f64),
            min,
            max,
        }
    }
    fn iou(&self, b: &Self) -> f64 {
        let overlap = self
            .fg
            .iter()
            .zip(&b.fg)
            .filter(|(x, y)| **x && **y)
            .count();
        overlap as f64 / (self.area + b.area - overlap).max(1) as f64
    }
    fn contour(&self) -> impl Iterator<Item = usize> + '_ {
        self.fg.iter().enumerate().filter_map(move |(i, &v)| {
            (v && i >= self.w
                && i + self.w < self.fg.len()
                && i % self.w > 0
                && i % self.w + 1 < self.w
                && (!self.fg[i - 1]
                    || !self.fg[i + 1]
                    || !self.fg[i - self.w]
                    || !self.fg[i + self.w]))
                .then_some(i)
        })
    }
    fn pixel(&self, i: usize) -> DVec2 {
        DVec2::new((i % self.w) as f64, (i / self.w) as f64)
    }
    fn normal(&self, i: usize) -> DVec2 {
        let mut n = DVec2::ZERO;
        let (x, y) = (i % self.w, i / self.w);
        for a in y.saturating_sub(3)..=(y + 3).min(self.h - 1) {
            for b in x.saturating_sub(3)..=(x + 3).min(self.w - 1) {
                if self.fg[a * self.w + b] {
                    n += DVec2::new(b as f64 - x as f64, a as f64 - y as f64)
                }
            }
        }
        n.normalize_or_zero()
    }
}
struct Field {
    near: Vec<usize>,
    normal: Vec<DVec2>,
}
impl Field {
    fn new(m: &Mask) -> Self {
        let mut near = vec![usize::MAX; m.w * m.h];
        let mut normal = vec![DVec2::ZERO; m.w * m.h];
        for i in m.contour() {
            near[i] = i;
            normal[i] = m.normal(i)
        }
        for rev in [false, true] {
            for j in 0..near.len() {
                let i = if rev { near.len() - 1 - j } else { j };
                if near[i] == i {
                    continue;
                }
                let mut best = if near[i] == usize::MAX {
                    usize::MAX
                } else {
                    dist(m.w, i, near[i])
                };
                for off in [1, m.w - 1, m.w, m.w + 1] {
                    let n = if rev { i + off } else { i.wrapping_sub(off) };
                    if n >= near.len() || near[n] == usize::MAX || (n % m.w).abs_diff(i % m.w) > 1 {
                        continue;
                    }
                    let d = dist(m.w, i, near[n]);
                    if d < best {
                        best = d;
                        near[i] = near[n]
                    }
                }
            }
        }
        Self { near, normal }
    }
}
fn dist(w: usize, i: usize, j: usize) -> usize {
    (i % w).abs_diff(j % w).pow(2) + (i / w).abs_diff(j / w).pow(2)
}

#[derive(Clone, Copy)]
struct Camera {
    right: DVec3,
    forward: DVec3,
    scale: f64,
    offset: DVec2,
}
impl Camera {
    fn axes(side: bool) -> Self {
        Self {
            right: if side { -DVec3::Z } else { DVec3::X },
            forward: if side { DVec3::X } else { DVec3::Z },
            scale: 1.,
            offset: DVec2::ZERO,
        }
    }
    fn at(self, p: DVec3) -> DVec2 {
        DVec2::new(self.right.dot(p), -p.y) * self.scale + self.offset
    }
    fn align(mut self, r: &Rig, first: &Mask) -> Result<Self> {
        let a = self.at(r.lo);
        let b = self.at(r.hi);
        let span = (a - b).abs();
        ensure!(span.min_element() > 1e-7, "no volume from this view");
        let scale = (first.max - first.min + DVec2::ONE) / span;
        ensure!(
            scale.max_element() / scale.min_element() < 1.30,
            "Start at the model's neutral pose in the matching view."
        );
        self.scale = span.dot(first.max - first.min + DVec2::ONE) / span.length_squared();
        self.offset = (first.min + first.max - (a + b) * self.scale) * 0.5;
        Ok(self)
    }
}
struct Raster {
    mask: Mask,
    index: Vec<usize>,
}
fn raster(r: &Rig, points: &[DVec3], cam: Camera, w: usize, h: usize) -> Result<Raster> {
    let mut remaining = 16_000_000usize;
    let mut z = vec![f64::NEG_INFINITY; w * h];
    let mut index = vec![usize::MAX; w * h];
    let screen = points
        .iter()
        .map(|&p| (cam.at(p), cam.forward.dot(p)))
        .collect::<Vec<_>>();
    for &[i, j, k] in &r.faces {
        let ((a, za), (b, zb), (c, zc)) = (screen[i], screen[j], screen[k]);
        let u = b - a;
        let v = c - a;
        let d = u.perp_dot(v);
        if d.abs() < 1e-8 {
            continue;
        }
        let min = a.min(b).min(c).ceil().max(DVec2::ZERO);
        let max = a
            .max(b)
            .max(c)
            .floor()
            .min(DVec2::new((w - 1) as f64, (h - 1) as f64));
        if min.x > max.x || min.y > max.y {
            continue;
        }
        remaining = remaining
            .checked_sub(((max.x - min.x + 1.) * (max.y - min.y + 1.)) as usize)
            .context("too much projected geometry")?;
        for y in min.y as usize..=max.y as usize {
            for x in min.x as usize..=max.x as usize {
                let p = DVec2::new(x as f64, y as f64) - a;
                let beta = p.perp_dot(v) / d;
                let gamma = u.perp_dot(p) / d;
                let alpha = 1. - beta - gamma;
                if beta < 0. || gamma < 0. || alpha < 0. {
                    continue;
                }
                let depth = za * alpha + zb * beta + zc * gamma;
                let n = y * w + x;
                if depth > z[n] {
                    z[n] = depth;
                    index[n] = if alpha >= beta && alpha >= gamma {
                        i
                    } else if beta >= gamma {
                        j
                    } else {
                        k
                    }
                }
            }
        }
    }
    let fg = index.iter().map(|&v| v != usize::MAX).collect();
    Ok(Raster {
        mask: Mask::new(w, h, fg),
        index,
    })
}

fn deformed(r: &Rig, pose: &Pose) -> Vec<DVec3> {
    let w = pose.world(r);
    r.points.iter().map(|v| w.skin(r, v)).collect()
}
// Linearized normal equations for the whole tree. A rotation affects every
// descendant with its actual bind weight. The derivative is the projection
// of the weighted lever arm about the current joint, including blend zones.
struct System {
    n: usize,
    h: Vec<f64>,
    g: Vec<f64>,
    mono: bool,
    span: f64,
}
impl System {
    fn new(count: usize, mono: bool, span: f64) -> Self {
        let n = 3 + count * 3;
        Self {
            n,
            h: vec![0.; n * n],
            g: vec![0.; n],
            mono,
            span,
        }
    }
    fn add(&mut self, r: &Rig, w: &World, v: &Point, dir: DVec3, err: f64, weight: f64) {
        let mut jac = [0.; 243];
        let mut indices = [0usize; 243];
        let mut size = 0;
        let mut add = |k: usize, val: f64| {
            if val.abs() < 1e-10 {
                return;
            }
            if jac[k] == 0. && !indices[..size].contains(&k) {
                indices[size] = k;
                size += 1
            }
            jac[k] += val;
        };
        for k in 0..3 {
            if !self.mono || k != 2 {
                add(k, dir[k] * self.span)
            }
        }
        for k in 0..4 {
            if v.w[k] <= 0. {
                break;
            }
            let mut j = v.j[k] as usize;
            let s = w.influence(r, j, v.p);
            loop {
                let a = (s - w.p[j]).cross(dir) * v.w[k];
                if !self.mono {
                    add(3 + j * 3, a.x);
                    add(4 + j * 3, a.y)
                }
                add(5 + j * 3, a.z);
                if j == 0 {
                    break;
                }
                j = r.parent[j];
            }
        }
        for &i in &indices[..size] {
            self.g[i] += weight * err * jac[i];
            for &j in &indices[..size] {
                if i >= j {
                    self.h[i * self.n + j] += jac[i] * jac[j] * weight
                }
            }
        }
    }
    fn update(
        mut self,
        pose: &mut Pose,
        w: &World,
        prior: &Pose,
        scale: f64,
        stiffness: f64,
    ) -> Result<()> {
        let n = self.n;
        // Gaussian regularization stabilises flat and fully occluded directions.
        for i in 0..n {
            let rot = i >= 3;
            let k = i / 3;
            let (prev, rest) = if !rot {
                ((prior.root - pose.root) / self.span, DVec3::ZERO)
            } else {
                // current local to world parent equals R_world * inverse(R_local)
                let c = pose.local[k - 1];
                let parent = if k == 1 {
                    DQuat::IDENTITY
                } else {
                    w.rot[k - 1] * c.conjugate()
                };
                (
                    parent * (prior.local[k - 1] * c.conjugate()).to_scaled_axis(),
                    parent * c.conjugate().to_scaled_axis(),
                )
            };
            // A contour has O(projected span) samples and the rotation
            // Jacobian is O(span). Keep evidence/regularization invariant
            // to image resolution and avoid fitting occluded joints to noise.
            let s = scale.powi(3) / 220. * if self.mono { 1. } else { 2. };
            let a = s * if rot { 0.38 } else { 0.08 };
            let b = if k == 0 {
                0.
            } else if k == 1 {
                s * 0.016
            } else {
                s * 0.066 * stiffness
            };
            self.h[i * n + i] += a + b + 0.000001;
            self.g[i] += a * prev[i % 3] + b * rest[i % 3]
        }
        for i in 0..n {
            for j in 0..=i {
                let mut sum = self.h[i * n + j];
                for k in 0..j {
                    sum -= self.h[i * n + k] * self.h[j * n + k]
                }
                if i == j {
                    ensure!(sum > 0., "indeterminate fit");
                    self.h[i * n + i] = sum.sqrt()
                } else {
                    self.h[i * n + j] = sum / self.h[j * n + j]
                }
            }
            for k in 0..i {
                let add = self.h[i * n + k] * self.g[k];
                self.g[i] -= add;
            }
            self.g[i] /= self.h[i * n + i];
        }
        for i in (0..n).rev() {
            for k in i + 1..n {
                let add = self.h[k * n + i] * self.g[k];
                self.g[i] -= add;
            }
            self.g[i] /= self.h[i * n + i]
        }
        let dx = |i: usize| DVec3::new(self.g[i], self.g[i + 1], self.g[i + 2]);
        pose.root += dx(0).clamp_length_max(0.08) * self.span;
        for (i, q) in pose.local.iter_mut().enumerate() {
            let parent = w.rot[i] * q.conjugate();
            let local = parent.conjugate() * dx(3 + i * 3);
            let next = (DQuat::from_scaled_axis(local.clamp_length_max(0.115)) * *q).normalize();
            *q = DQuat::from_scaled_axis(next.to_scaled_axis().clamp_length_max(if i == 0 {
                0.85
            } else {
                1.42
            }));
        }
        Ok(())
    }
}

// Match distinctive interior marks back to the calibration image. Bind each
// landmark to the visible neutral surface. Bidirectional nearest-patch checks
// reject repeated patterns. Flat or occluded areas supply no observations.
#[derive(Clone)]
struct Mark {
    id: usize,
    pixel: usize,
    offset: DVec2,
}
struct Match {
    id: usize,
    target: DVec2,
}
fn interior(m: &Mask, x: usize, y: usize) -> bool {
    if x < 5 || y < 5 || x + 5 >= m.w || y + 5 >= m.h {
        return false;
    }
    (y - 4..=y + 4).all(|j| m.fg[j * m.w + x - 4..=j * m.w + x + 4].iter().all(|&v| v))
}
fn marks(reference: &Mask, cam: Camera, image: &Raster, rig: &Rig) -> Vec<Mark> {
    let w = reference.w;
    let mut options = vec![];
    let intensity = |i: usize| reference.luma[i] as f64;
    for y in (5..reference.h - 5).step_by(2) {
        for x in (5..w - 5).step_by(2) {
            let p = y * w + x;
            if image.index[p] == usize::MAX || !interior(reference, x, y) {
                continue;
            }
            let (mut xx, mut xy, mut yy) = (0., 0., 0.);
            for j in y - 3..=y + 3 {
                for i in j * w + x - 3..=j * w + x + 3 {
                    let dx = intensity(i + 1) - intensity(i - 1);
                    let dy = intensity(i + w) - intensity(i - w);
                    xx += dx * dx;
                    xy += dx * dy;
                    yy += dy * dy;
                }
            }
            let eigen = (xx + yy - (xx - yy).hypot(2. * xy)) * 0.5;
            if eigen > 7000. {
                options.push((eigen, p))
            }
        }
    }
    options.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut selected: Vec<Mark> = vec![];
    for (_, pixel) in options {
        let id = image.index[pixel];
        if selected
            .iter()
            .any(|m| m.id == id || dist(w, pixel, m.pixel) < 10 * 10)
        {
            continue;
        }
        let offset = reference.pixel(pixel) - cam.at(rig.points[id].p);
        if offset.length() < 5. {
            selected.push(Mark { id, pixel, offset })
        }
        if selected.len() == 48 {
            break;
        }
    }
    selected
}
fn search(template: &Mask, p: usize, image: &Mask, center: DVec2, radius: i32) -> Option<usize> {
    let w = image.w;
    let (x, y) = (center.x.round() as i32, center.y.round() as i32);
    let mut best = (f64::INFINITY, 0);
    let mut alternatives = vec![];
    for v in (y - radius).max(5)..=(y + radius).min(image.h as i32 - 6) {
        for u in (x - radius).max(5)..=(x + radius).min(w as i32 - 6) {
            if !interior(image, u as usize, v as usize) {
                continue;
            }
            let q = v as usize * w + u as usize;
            let (mut sq, mut mean) = (0., 0.);
            let (mut sa, mut sb, mut aa, mut bb, mut ab, mut chroma) = (0., 0., 0., 0., 0., 0.);
            for j in 0..9 {
                let o = (j + 1) * w - 4;
                for k in 0..9 {
                    let delta = template.luma[p - 5 * w + o + k] as f64
                        - image.luma[q - 5 * w + o + k] as f64;
                    let (i1, i2) = (p - 5 * w + o + k, q - 5 * w + o + k);
                    let (a, b) = (template.luma[i1] as f64, image.luma[i2] as f64);
                    sa += a;
                    sb += b;
                    aa += a * a;
                    bb += b * b;
                    ab += a * b;
                    for c in [0, 2] {
                        chroma += (template.rgb[i1 * 3 + c] as f64
                            - image.rgb[i2 * 3 + c] as f64
                            - delta)
                            .powi(2);
                    }
                    sq += delta * delta;
                    mean += delta;
                }
            }
            let norm = ((aa - sa * sa / 81.) * (bb - sb * sb / 81.)).max(0.).sqrt();
            let ncc = if norm > 81. * 16. {
                ((ab - sa * sb / 81.) / norm).clamp(-1., 1.)
            } else {
                0.
            };
            let score = (sq - 0.92 * mean * mean / 81. + 0.15 * chroma) / 81. + (1. - ncc) * 36.;
            if score < best.0 {
                best = (score, q)
            }
            alternatives.push((score, q));
        }
    }
    if best.0 > 625.
        || alternatives
            .iter()
            .any(|&(score, q)| dist(w, best.1, q) > 9 && score < best.0 * 1.30 + 8.)
    {
        return None;
    }
    Some(best.1)
}
fn landmarks(
    keys: &[Mark],
    reference: &Mask,
    observed: &Mask,
    cam: Camera,
    w: &World,
    rig: &Rig,
) -> Vec<Match> {
    let mut out = vec![];
    for m in keys {
        let guess = cam.at(w.skin(rig, &rig.points[m.id])) + m.offset;
        let Some(p) = search(reference, m.pixel, observed, guess, 12) else {
            continue;
        };
        let Some(q) = search(observed, p, reference, reference.pixel(m.pixel), 8) else {
            continue;
        };
        if dist(reference.w, m.pixel, q) > 4 {
            continue;
        }
        out.push(Match {
            id: m.id,
            target: observed.pixel(p) - m.offset,
        })
    }
    out
}

fn fit_frame(
    r: &Rig,
    prev: &Pose,
    older: Option<&Pose>,
    views: &[(Camera, &Mask)],
    features: &[Vec<Match>],
    stiffness: f64,
) -> Result<Pose> {
    let span = (r.hi - r.lo).max_element();
    let mut pose = prev.clone();
    // Use a damped angular velocity predictor only for nearby frames.
    // A soft prior keeps short, near-occluded branches from flapping.
    if let Some(last) = older {
        for (i, q) in pose.local.iter_mut().enumerate() {
            let delta = (*q * last.local[i].conjugate())
                .to_scaled_axis()
                .clamp_length_max(0.09);
            *q = DQuat::from_scaled_axis(delta * 0.58) * *q;
        }
    }
    let forecast = pose.clone();
    let scale = views[0].0.scale * span;
    let front_root = views[0].1.center;
    let fields = views.iter().map(|(_, m)| Field::new(m)).collect::<Vec<_>>();
    for iteration in 0..6 {
        let world = pose.world(r);
        let points = r
            .points
            .iter()
            .map(|v| world.skin(r, v))
            .collect::<Vec<_>>();
        let mut system = System::new(r.p.len(), views.len() == 1, span);
        for (((cam, obs), field), marks) in views.iter().zip(fields.iter()).zip(features) {
            let model = raster(r, &points, *cam, obs.w, obs.h)?;
            ensure!(model.mask.area > 16, "lost the projected body");
            if iteration == 0 {
                let delta = (obs.center - model.mask.center) / cam.scale;
                let off = cam.right * delta.x - DVec3::Y * delta.y / (views.len() as f64);
                pose.root += off.clamp_length_max(span * 0.06);
                continue;
            }
            for mark in marks {
                let err = mark.target - cam.at(points[mark.id]);
                let weight = 12. / (1. + err.length_squared() / 64.);
                system.add(
                    r,
                    &world,
                    &r.points[mark.id],
                    cam.right * cam.scale,
                    err.x,
                    weight,
                );
                system.add(
                    r,
                    &world,
                    &r.points[mark.id],
                    -DVec3::Y * cam.scale,
                    err.y,
                    weight,
                );
            }
            let reverse = Field::new(&model.mask);
            let mut pair = |a: usize, b: usize, normal: DVec2| {
                if a == usize::MAX || b == usize::MAX || normal.length_squared() < 0.5 {
                    return;
                }
                let delta = obs.pixel(b) - model.mask.pixel(a);
                let error = delta.dot(normal);
                if delta.length() > scale * 0.24 {
                    return;
                }
                let w = 1. / (1. + (delta.length() / (scale * 0.046).max(4.)).powi(2));
                let dir = (cam.right * normal.x - DVec3::Y * normal.y) * cam.scale;
                system.add(r, &world, &r.points[model.index[a]], dir, error, w);
            };
            for a in model.mask.contour() {
                let b = field.near[a];
                if b != usize::MAX {
                    pair(a, b, field.normal[b])
                }
            }
            for b in obs.contour() {
                let a = reverse.near[b];
                if a != usize::MAX {
                    pair(a, b, reverse.normal[a])
                }
            }
        }
        if iteration > 0 {
            // Regularize only the mixed-weight edges that are actually stretching.
            // Equal and opposite corrections have zero net translation.
            for &[a, b, c] in r.faces.iter().step_by((r.faces.len() / 3500).max(1)) {
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let rest = r.points[u].p.distance(r.points[v].p);
                    let edge = points[v] - points[u];
                    if rest < span * 0.0001 || (edge.length() - rest).abs() < rest * 0.14 {
                        continue;
                    }
                    let dir = edge.normalize_or_zero() * (scale / span);
                    let correction = (edge.length() - rest) * 0.5 * scale / span;
                    system.add(r, &world, &r.points[u], dir, correction, 0.45);
                    system.add(r, &world, &r.points[v], -dir, correction, 0.45);
                }
            }
            system.update(&mut pose, &world, &forecast, scale, stiffness)?
        }
    }
    ensure!(
        front_root.is_finite() && pose.root.is_finite(),
        "lost subject"
    );
    Ok(pose)
}

fn read(s: &Value) -> Result<Vec<Mask>> {
    let frames = s.as_array().context("choose a video of the character")?;
    ensure!((12..=145).contains(&frames.len()), "use 12–145 samples");
    let mut out: Vec<Mask> = vec![];
    for f in frames {
        let mask = Mask::decode(f.as_str().context("expected video frame")?)?;
        if let Some(first) = out.first() {
            ensure!(
                first.w == mask.w && first.h == mask.h,
                "frame dimensions changed"
            );
            ensure!(
                mask.area * 2 > first.area && mask.area * 2 < first.area * 3,
                "subject size changed too much"
            );
        }
        out.push(mask)
    }
    Ok(out)
}
// Fit the simpler hypothesis with the very same camera, rasterizer and
// robust estimator. Never infer a rigid pose using a reference skeleton.
fn rigid_hypothesis(r: &Rig) -> Rig {
    Rig {
        p: vec![r.p[0]],
        parent: vec![0],
        points: r
            .points
            .iter()
            .map(|v| Point {
                p: v.p,
                j: [0; 4],
                w: [1., 0., 0., 0.],
            })
            .collect(),
        faces: r.faces.clone(),
        lo: r.lo,
        hi: r.hi,
    }
}
fn smooth_capture(poses: &mut [Pose]) {
    let raw = poses.to_vec();
    for i in 1..poses.len() - 1 {
        poses[i].root = raw[i].root * 0.5 + (raw[i - 1].root + raw[i + 1].root) * 0.25;
        for (k, q) in poses[i].local.iter_mut().enumerate() {
            *q = q.slerp(raw[i - 1].local[k].slerp(raw[i + 1].local[k], 0.5), 0.5)
        }
    }
}
// Symmetric silhouette residual plus an explicit cost for extra moving
// joints. This is in-sample model selection. Independent cameras are QA only.
fn fit_cost(r: &Rig, poses: &[Pose], views: &[(Camera, Vec<Mask>)]) -> Result<(f64, f64)> {
    let mut residual = 0.;
    let mut count = 0;
    let mut active = vec![0f64; r.p.len()];
    for (i, p) in poses.iter().enumerate().skip(1) {
        for (j, q) in p.local.iter().enumerate().skip(1) {
            active[j] = active[j].max(q.to_scaled_axis().length())
        }
        let points = deformed(r, p);
        for (cam, seq) in views {
            let m = &seq[i];
            let a = raster(r, &points, *cam, m.w, m.h)?;
            residual += 1. - a.mask.iou(m);
            count += 1;
        }
    }
    let raw = residual / count as f64;
    let extra = active.iter().filter(|&&a| a > 0.035).count() as f64;
    Ok((raw, raw + 0.00065 * extra.min(12.)))
}
pub(super) fn solve(r: &Rig, req: &Value) -> Result<(Vec<Pose>, Vec<f64>, Value)> {
    let seconds = req["duration_s"]
        .as_f64()
        .context("missing clip duration")?;
    ensure!(
        (0.5..=8.).contains(&seconds),
        "clip duration outside 0.5–8 seconds"
    );
    let front = read(&req["front"])?;
    let side = if req["side"].is_null() {
        None
    } else {
        Some(read(&req["side"])?)
    };
    let mut views = vec![(Camera::axes(false).align(r, &front[0])?, front)];
    if let Some(s) = side {
        ensure!(
            s.len() == views[0].1.len(),
            "synchronize camera frame counts"
        );
        views.push((Camera::axes(true).align(r, &s[0])?, s));
    }
    let n = views[0].1.len();
    let mut poses = vec![Pose::rest(r)];
    let simple = rigid_hypothesis(r);
    let mut rigid = vec![Pose::rest(&simple)];
    let rest = r.points.iter().map(|v| v.p).collect::<Vec<_>>();
    let original = views
        .iter()
        .map(|(c, v)| raster(r, &rest, *c, v[0].w, v[0].h))
        .collect::<Result<Vec<_>>>()?;
    for (i, (_, v)) in views.iter().enumerate() {
        ensure!(original[i].mask.iou(&v[0])>0.75,"Start the video in the neutral pose. Check the viewing angle, lighting and background.");
    }
    let keys = views
        .iter()
        .zip(&original)
        .map(|((cam, m), raster)| marks(&m[0], *cam, raster, r))
        .collect::<Vec<_>>();
    let mut matches = 0;
    let mut moving = false;
    for t in 1..n {
        let obs = views.iter().map(|(c, m)| (*c, &m[t])).collect::<Vec<_>>();
        if views.iter().any(|(_, v)| v[t].iou(&v[0]) < 0.965) {
            moving = true
        }
        let world = poses.last().unwrap().world(r);
        let features = views
            .iter()
            .zip(&keys)
            .map(|((c, m), key)| landmarks(key, &m[0], &m[t], *c, &world, r))
            .collect::<Vec<_>>();
        matches += features.iter().map(Vec::len).sum::<usize>();
        if views.len() == 2 && !rigid.is_empty() {
            let w = rigid.last().unwrap().world(&simple);
            let features = views
                .iter()
                .zip(&keys)
                .map(|((c, m), k)| landmarks(k, &m[0], &m[t], *c, &w, &simple))
                .collect::<Vec<_>>();
            match fit_frame(
                &simple,
                rigid.last().unwrap(),
                t.checked_sub(2).map(|i| &rigid[i]),
                &obs,
                &features,
                1.,
            ) {
                Ok(p) => rigid.push(p),
                Err(_) => rigid.clear(),
            }
        }
        poses.push(fit_frame(
            r,
            poses.last().unwrap(),
            t.checked_sub(2).map(|i| &poses[i]),
            &obs,
            &features,
            1.,
        )?);
    }
    ensure!(moving, "No visible motion to recover.");
    // Smooth measurement jitter symmetrically, keeping the neutral frame exact.
    smooth_capture(&mut poses);
    let mut rigid_selected = false;
    let mut selection = json!({"selected":"articulated","compared":false});
    if rigid.len() == n {
        smooth_capture(&mut rigid);
        let (deformed_raw, deformed_cost) = fit_cost(r, &poses, &views)?;
        if let Ok((raw, cost)) = fit_cost(&simple, &rigid, &views) {
            let angle = rigid
                .iter()
                .map(|p| p.local[0].to_scaled_axis().length())
                .fold(0., f64::max);
            rigid_selected = angle > 0.055 && cost <= deformed_cost && raw < 0.085;
            selection = json!({"selected":if rigid_selected{"rigid"}else{"articulated"},
              "compared":true,"metric":"silhouette residual with complexity penalty","rigid_residual":raw,
              "articulated_residual":deformed_raw,"articulated_penalty":deformed_cost-deformed_raw});
            // In near-rigid pairs a few limbs can explain the difference.
            // Use the rigid consensus as a fresh root prior, then recover
            // only residual articulation supported by both silhouettes.
            if !rigid_selected && raw < 0.085 && angle > 0.055 {
                let mut sparse = vec![Pose::rest(r)];
                for i in 1..n {
                    let mut previous = sparse[i - 1].clone();
                    previous.local[0] = rigid[i].local[0];
                    previous.root = rigid[i].root;
                    let world = previous.world(r);
                    let obs = views.iter().map(|(c, m)| (*c, &m[i])).collect::<Vec<_>>();
                    let features = views
                        .iter()
                        .zip(&keys)
                        .map(|((c, m), key)| landmarks(key, &m[0], &m[i], *c, &world, r))
                        .collect::<Vec<_>>();
                    if let Ok(p) = fit_frame(r, &previous, None, &obs, &features, 10.) {
                        sparse.push(p)
                    } else {
                        break;
                    }
                }
                if sparse.len() == n {
                    smooth_capture(&mut sparse);
                    let (residual, sparse_cost) = fit_cost(r, &sparse, &views)?;
                    selection["regularized_residual"] = json!(residual);
                    selection["regularized_penalty"] = json!(sparse_cost - residual);
                    // Prefer low-complexity motion within one pixel of
                    // contour uncertainty (half a pixel per side).
                    let noise = 1. / (views[0].0.scale * (r.hi - r.lo).max_element());
                    if sparse_cost < deformed_cost + noise && residual < raw {
                        selection["regularized"] = json!(true);
                        poses = sparse;
                    }
                }
            }
            if rigid_selected {
                for (p, a) in poses.iter_mut().zip(rigid) {
                    *p = Pose::rest(r);
                    p.root = a.root;
                    p.local[0] = a.local[0]
                }
            }
        }
    }
    let mut overlap = vec![];
    let mut neutral = vec![];
    let mut translated = vec![];
    let (mut lo, mut hi) = (r.lo, r.hi);
    let mut tracks = vec![];
    let mut hidden = vec![Vec::new(); r.p.len()];
    let mut max_delta = vec![0.0_f64; r.p.len()];
    for (i, pose) in poses.iter().enumerate() {
        let vertices = deformed(r, pose);
        let (a, b) = extent(vertices.iter().copied());
        lo = lo.min(a);
        hi = hi.max(b);
        let mut frame = vec![];
        let mut base = vec![];
        let mut shift = vec![];
        let mut visible = vec![0usize; r.p.len()];
        for ((cam, seq), ori) in views.iter().zip(&original) {
            let m = &seq[i];
            let current = raster(r, &vertices, *cam, m.w, m.h)?;
            if cam.right.z.abs() > 0.5 {
                for (pix, &k) in current.index.iter().enumerate() {
                    if k < r.points.len() && current.mask.fg[pix] && m.fg[pix] {
                        for (&id, &weight) in r.points[k].j.iter().zip(&r.points[k].w) {
                            if weight > 0.2 {
                                visible[id as usize] += 1
                            }
                        }
                    }
                }
            }
            frame.push(current.mask.iou(m));
            base.push(ori.mask.iou(m));
            let d = m.center - ori.mask.center;
            let (dx, dy) = (d.x.round() as i32, d.y.round() as i32);
            let mut n = 0;
            for (k, &on) in ori.mask.fg.iter().enumerate() {
                if !on {
                    continue;
                }
                let (x, y) = ((k % m.w) as i32 + dx, (k / m.w) as i32 + dy);
                if x >= 0
                    && x < m.w as i32
                    && y >= 0
                    && y < m.h as i32
                    && m.fg[y as usize * m.w + x as usize]
                {
                    n += 1
                }
            }
            shift.push(n as f64 / (ori.mask.area + m.area - n) as f64)
        }
        for (k, &pixels) in visible.iter().enumerate() {
            if pixels < 12 {
                hidden[k].push(i)
            }
        }
        for (a, q) in max_delta.iter_mut().zip(&pose.local) {
            *a = a.max(q.to_scaled_axis().length().to_degrees())
        }
        overlap.push(frame);
        neutral.push(base);
        translated.push(shift);
        tracks.push(
            pose.world(r)
                .p
                .iter()
                .map(|v| v.to_array())
                .collect::<Vec<_>>(),
        );
    }
    let avg = |x: &Vec<Vec<f64>>| x.iter().flatten().sum::<f64>() / ((n * views.len()) as f64);
    let worst = overlap.iter().flatten().copied().fold(1., f64::min);
    let active = max_delta.iter().skip(1).filter(|&&a| a > 3.).count();
    ensure!(
        avg(&overlap) >= 0.77 && worst >= 0.60,
        "Lost the character. Keep all limbs in frame, with a plain, contrasting backdrop."
    );
    ensure!(avg(&overlap)>avg(&neutral)+0.008&&avg(&overlap)>avg(&translated)+0.004&&(active>=2||rigid_selected&&max_delta[0]>3.),
 "Only whole-frame drift or weak articulation is visible. Use a fixed camera with a clearly moving character.");
    let mut weak = vec![];
    for (joint, frames) in hidden.iter().enumerate() {
        let mut i = 0;
        while i < frames.len() {
            let a = frames[i];
            i += 1;
            while i < frames.len() && frames[i] == frames[i - 1] + 1 {
                i += 1
            }
            weak.push(json!({"joint":joint,"first":a,"last":frames[i-1],"reason":if views.len()==1{"no_depth_view"}else{"insufficient_visible_depth_pixels"}}));
        }
    }
    let report = json!({"model_selection":selection,"low_observability":weak,"schema":"bluedraft.character-capture.v1","views":views.len(),"samples":n,"seconds":seconds,
  "projection":if views.len()==1{"image_plane_only"}else{"orthogonal_pair"},"absolute_pose_verified":false,
  "motion_bounds":[lo.to_array(),hi.to_array()],"joints_active":active,"rotation_span_deg":max_delta,
  "mean_iou":avg(&overlap),"worst_iou":worst,"rest_iou":avg(&neutral),"translated_iou":avg(&translated),
  "landmark_observations":matches, "per_frame_iou":overlap,"world_positions":tracks,
  "cameras":views.iter().map(|(c,v)|json!({"offset":c.offset.to_array(),"scale":c.scale,"width":v[0].w,"height":v[0].h})).collect::<Vec<_>>()});
    Ok((
        poses,
        (0..n)
            .map(|i| seconds * i as f64 / (n - 1) as f64)
            .collect(),
        report,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normals_and_nearest_contours_agree_in_rectangular_frame() {
        let (w, h) = (77, 103);
        let m = Mask::new(
            w,
            h,
            (0..w * h)
                .map(|i| (14..63).contains(&(i % w)) && (21..80).contains(&(i / w)))
                .collect(),
        );
        let field = Field::new(&m);
        assert_eq!(field.near[55 * w + 6], 55 * w + 14);
        assert!(field.normal[55 * w + 14].x > 0.95);
        assert!(field.normal[21 * w + 45].y > 0.95);
        assert!(field.near.iter().all(|&v| v != usize::MAX));
        assert!(read(&json!(["bad"])).is_err());
    }
    #[test]
    fn visible_articulation_requires_more_than_a_camera_pan() {
        let mut rig = Rig {
            p: vec![DVec3::ZERO, DVec3::X * 0.25, -DVec3::X * 0.25],
            parent: vec![0; 3],
            points: vec![],
            faces: vec![],
            lo: DVec3::ZERO,
            hi: DVec3::ZERO,
        };
        for (j, x, y, x1, y1) in [
            (0, -0.30, -0.46, 0.30, 0.46),
            (1, 0.25, -0.07, 0.92, 0.07),
            (2, -0.92, -0.07, -0.25, 0.07),
        ] {
            let i = rig.points.len();
            for (a, b) in [(x, y), (x1, y), (x1, y1), (x, y1)] {
                rig.points.push(Point {
                    p: DVec3::new(a, b, 0.),
                    j: [j, 0, 0, 0],
                    w: [1., 0., 0., 0.],
                })
            }
            rig.faces.push([i, i + 1, i + 2]);
            rig.faces.push([i, i + 2, i + 3]);
        }
        (rig.lo, rig.hi) = extent(rig.points.iter().map(|v| v.p));
        let mut cam = Camera::axes(false);
        cam.scale = 65.;
        cam.offset = DVec2::splat(79.);
        let mut req = json!({"duration_s":1.});
        for moving in [false, true] {
            let mut frames = vec![];
            for i in 0..17 {
                let mut p = Pose::rest(&rig);
                let t = i as f64 / 16.;
                p.root.x += t * 0.1;
                if moving {
                    p.local[1] = DQuat::from_rotation_z(t * 0.56);
                    p.local[2] = DQuat::from_rotation_z(t * 0.37);
                }
                let m = raster(&rig, &deformed(&rig, &p), cam, 160, 160)
                    .unwrap()
                    .mask;
                let frame = image::RgbImage::from_fn(160, 160, |x, y| {
                    image::Rgb(if m.fg[(y * 160 + x) as usize] {
                        [200; 3]
                    } else {
                        [0; 3]
                    })
                });
                let mut buf = Cursor::new(vec![]);
                frame.write_to(&mut buf, image::ImageFormat::Png).unwrap();
                frames.push(STANDARD.encode(buf.into_inner()));
            }
            req["front"] = json!(frames);
            if !moving {
                assert!(solve(&rig, &req).is_err());
                continue;
            }
            let (poses, _, report) = solve(&rig, &req).unwrap();
            assert_eq!(report["projection"], "image_plane_only");
            assert!((poses.last().unwrap().local[1].to_scaled_axis().z - 0.56).abs() < 0.13);
            assert!(poses
                .iter()
                .all(|p| p.root.z == 0. && p.local.iter().all(|q| q.x == 0. && q.y == 0.)));
        }
    }
}
