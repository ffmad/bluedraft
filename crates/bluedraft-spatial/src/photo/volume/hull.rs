//! Paired calibrated silhouettes as intersecting viewing volumes.
//! They bound material, but do not identify hidden surfaces. Keep multiple
//! intervals in each scanline, so a cutout can pass through either side.
use super::*;
mod slant;
use glam::Vec2;
mod branch;
fn tilt(
    mask: &GrayImage,
    b: [u32; 4],
    side: &GrayImage,
    p: [u32; 4],
    depth: Option<&Field>,
) -> Option<slant::SlantEstimate> {
    let field = depth?;
    const N: usize = 96;
    let mut a = vec![0u8; N * N];
    let mut c = a.clone();
    let mut values = vec![0.; N * N];
    let xy = |bb: [u32; 4], x: usize, y: usize| {
        let [l, t, r, b] = bb;
        let x = l as f32 + (x as f32 + 0.5) * (r - l) as f32 / N as f32;
        let y = t as f32 + (y as f32 + 0.5) * (b - t) as f32 / N as f32;
        (x, y)
    };
    for i in 0..N * N {
        let (x, y) = xy(b, i % N, i / N);
        let (u, v) = xy(p, i % N, i / N);
        a[i] = mask[(x as u32, y as u32)][0];
        c[i] = side[(u as u32, v as u32)][0];
        values[i] = field.at(x / mask.width() as f32, y / mask.height() as f32);
    }
    let r = slant::estimate_xz_slant(&a, &c, N, N, &values, N, N);
    Some(r)
}

#[derive(Clone, Copy, Default)]
struct Support {
    offset: f32,
    radius: f32,
    cluster: usize,
    disparity: f32,
}

fn sections(
    mask: &GrayImage,
    b: [u32; 4],
    width: usize,
    height: usize,
    flip: bool,
    estimate: Option<&Field>,
) -> Vec<Support> {
    let [l, t, r, d] = b;
    let mut out = vec![Support::default(); width * height];
    let pixel =
        |k: usize, n: usize, len: u32| ((2 * (k - 2) + 1) * len as usize / (2 * (n - 4))) as u32;
    let mut occupied = vec![false; width * height];
    for y in 2..height - 2 {
        let py = d - 1 - pixel(y, height, d - t);
        for x in 2..width - 2 {
            let a = pixel(x, width, r - l);
            let px = if flip { r - 1 - a } else { l + a };
            occupied[x + y * width] = mask.get_pixel(px, py)[0] >= 128;
        }
    }
    repair_pinches(&mut occupied, width, height);
    for y in 2..height - 2 {
        let mut x = 2;
        let mut cluster = 0usize;
        while x < width - 2 {
            if !occupied[y * width + x] {
                x += 1;
                continue;
            }
            let start = x;
            while occupied[y * width + x] {
                x += 1;
            }
            let radius = 0.5 * (x - start) as f32;
            let disparity = estimate.map_or(0., |e| {
                let mut samples = Vec::new();
                for u in start..x {
                    let a = pixel(u, width, r - l);
                    let px = if flip { r - 1 - a } else { l + a };
                    let py = d - 1 - pixel(y, height, d - t);
                    samples.push(
                        (e.at(
                            (px as f32 + 0.5) / mask.width() as f32,
                            (py as f32 + 0.5) / mask.height() as f32,
                        ) - e.low)
                            / (e.high - e.low),
                    );
                }
                samples.sort_unstable_by(f32::total_cmp);
                samples[3 * samples.len() / 4]
            });
            for k in start..x {
                out[y * width + k] = Support {
                    offset: (k - start) as f32 + 0.5 - radius,
                    radius,
                    cluster,
                    disparity,
                };
            }
            cluster += 1;
        }
    }
    out
}

fn assign(front: &[Support], profile: &[Support]) -> Vec<Vec<bool>> {
    let clusters = |s: &[Support]| -> Vec<_> {
        s.iter()
            .enumerate()
            .filter(|(_, a)| a.radius > 0. && a.offset == 0.5 - a.radius)
            .map(|(u, a)| {
                (
                    (u as f32 + a.radius) / (s.len() - 4) as f32,
                    a.radius,
                    a.disparity,
                )
            })
            .collect()
    };
    let a = clusters(front);
    let b = clusters(profile);
    let both = a.len() >= 2 && b.len() >= 2;
    let mut keep = vec![vec![!both; b.len()]; a.len()];
    if !both {
        return keep;
    }
    // At a given height observations multiply into phantom components.
    // Compare their thicknesses, and check the inferred front/back order
    // against the ordering of intervals in the other projection.
    let gap = |x: &[(f32, f32, f32)], y: &[(f32, f32, f32)], i: usize, j: usize| -> f32 {
        let rank = |q: &[(f32, f32, f32)], k: usize, data: bool| {
            let v = |a: usize| if data { q[a].2 } else { q[a].0 };
            (0..q.len())
                .map(|t| ((v(k) - v(t)) / if data { 0.075 } else { 0.08 }).clamp(-1., 1.))
                .sum::<f32>()
                / q.len() as f32
        };
        let score = |q: &[(f32, f32, f32)], k: usize, r: &[(f32, f32, f32)], u: usize| {
            let delta = rank(q, k, true);
            (delta - rank(r, u, false)).abs() * delta.abs()
        };
        score(x, i, y, j) + score(y, j, x, i) + 0.48 * (x[i].1 / y[j].1).ln().abs()
    };
    let mut entries = Vec::new();
    for i in 0..a.len() {
        for j in 0..b.len() {
            entries.push((gap(&a, &b, i, j), i, j));
        }
    }
    entries.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut mx = vec![false; a.len()];
    let mut mz = vec![false; b.len()];
    for skip_used in [true, false] {
        for &(_, i, j) in &entries {
            if (mx[i] && mz[j]) || skip_used && (mx[i] || mz[j]) {
                continue;
            }
            keep[i][j] = true;
            mx[i] = true;
            mz[j] = true;
        }
    }
    keep
}

struct Grid {
    size: [usize; 3],
    field: Vec<f32>,
}

impl Grid {
    fn fill(
        &mut self,
        front: &[Support],
        profile: &[Support],
        persistent_gaps: bool,
        flat: f32,
        slant: Option<slant::SlantEstimate>,
    ) {
        let [w, h, d] = self.size;
        let core = flat.clamp(0., 0.97);
        // A rounded section must still touch all four support lines.
        let coordinate =
            |s: Support| ((s.offset.abs() / s.radius - core).max(0.) / (1. - core)).powi(2);
        let branch = branch::Attachment::find(front, w, profile, d);
        for y in 2..h - 2 {
            let slice = branch
                .as_ref()
                .and_then(|b| b.slice(&front[y * w..y * w + w], &profile[y * d..y * d + d]));
            let pairs = assign(&front[y * w..y * w + w], &profile[y * d..y * d + d]);
            let gaps = pairs.len() > 1 || pairs.first().is_some_and(|t| t.len() > 1);
            let range = |s: &[Support]| {
                let a = s.iter().position(|q| q.radius > 0.).unwrap_or(0) as f32 - 0.5;
                let b = s.iter().rposition(|q| q.radius > 0.).unwrap_or(0) as f32 + 0.5;
                (a, b)
            };
            let (x0, x1) = range(&front[y * w..y * w + w]);
            let (z0, z1) = range(&profile[y * d..y * d + d]);
            for z in 2..d - 2 {
                let b = profile[y * d + z];
                if b.radius == 0. {
                    continue;
                }
                let z2 = coordinate(b);
                let row = w * (y + h * z);
                for x in 2..w - 2 {
                    let a = front[y * w + x];
                    if a.radius == 0. || !pairs[a.cluster][b.cluster] {
                        continue;
                    }
                    if let Some(ref s) = slice {
                        self.field[row + x] =
                            s.distance(Vec2::new(x as f32, z as f32)).clamp(-0.8, 0.8);
                        continue;
                    }
                    if let Some(m) = slant.filter(|_| !gaps || !persistent_gaps) {
                        let (tx, tz) = (
                            2. * (x as f32 - x0) / (x1 - x0) - 1.,
                            2. * (z as f32 - z0) / (z1 - z0) - 1.,
                        );
                        if !m.contains_normalized(tx, tz, false) {
                            continue;
                        }
                        if !gaps {
                            self.field[row + x] = 0.8;
                            continue;
                        }
                    }
                    let sdf =
                        (1. - (coordinate(a) + z2).sqrt()) * a.radius.min(b.radius) * (1. - core);
                    self.field[row + x] = sdf.max(0.04).min(0.8);
                    if sdf <= 0. && a.offset.abs() > 0.5 && b.offset.abs() > 0.5 {
                        self.field[row + x] = sdf.min(-0.04).max(-0.8);
                    }
                }
            }
        }
    }
    // Suppress one-slice islands before creating surface vertices. Keep the
    // largest 6-connected solid only, checking its support in both pictures.
    fn continuous(&mut self, front: &[Support], profile: &[Support]) -> bool {
        let [w, h, d] = self.size;
        let steps = self.steps();
        let mut tmp = vec![0.; self.field.len()];
        for a in [w, 1, w * h, w, w] {
            for i in a..self.field.len() - a {
                tmp[i] = 0.25 * (self.field[i - a] + 2. * self.field[i] + self.field[i + a]);
            }
            for i in w * h..self.field.len() - w * h {
                let x = i % w;
                let y = i / w % h;
                let z = i / w / h;
                if x < 2 || x + 2 >= w || y < 2 || y + 2 >= h || z < 2 || z + 2 >= d {
                    continue;
                }
                // Retain thin features seen at an extremity.
                if self.field[i] > 0.
                    && (front[y * w + x].radius <= 2. || profile[y * d + z].radius <= 2.)
                {
                    tmp[i] = tmp[i].max(0.05);
                }
                self.field[i] = tmp[i];
            }
        }
        let mut best = Vec::new();
        let mut q = Vec::new();
        let mut cells = 0;
        for start in 0..self.field.len() {
            if self.field[start] <= 0. {
                continue;
            }
            q.clear();
            q.push(start);
            self.field[start] = -0.5;
            let mut i = 0;
            while i < q.len() {
                let u = q[i];
                i += 1;
                for a in steps {
                    for k in [u - a, u + a] {
                        if self.field[k] > 0. {
                            self.field[k] = -0.5;
                            q.push(k);
                        }
                    }
                }
            }
            cells += q.len();
            if q.len() > best.len() {
                std::mem::swap(&mut best, &mut q);
            }
        }
        if best.len() < 64 || best.len() * 100 < cells * 97 {
            return false;
        }
        let mut left = vec![false; w * h];
        let mut right = vec![false; d * h];
        for i in best {
            self.field[i] = tmp[i].max(0.03);
            left[i % (w * h)] = true;
            right[i / w % h * d + i / w / h] = true;
        }
        let consistent = |mat: &[Support], candidate: &[bool]| {
            let width = mat.len() / h;
            let margin = |n: usize| (n as f32 * 0.025).ceil() as usize + 1;
            let mut extent = [usize::MAX, usize::MAX, 0usize, 0usize];
            for (i, &occupied) in candidate.iter().enumerate() {
                if occupied {
                    let (x, y) = (i % width, i / width);
                    extent = [
                        extent[0].min(x),
                        extent[1].min(y),
                        extent[2].max(x),
                        extent[3].max(y),
                    ];
                }
            }
            if extent[0] > margin(width)
                || extent[1] > margin(h)
                || extent[2] + 1 + margin(width) < width
                || extent[3] + 1 + margin(h) < h
            {
                return false;
            }

            let mut total = 0;
            let mut ok = 0;
            for (a, &v) in mat.iter().zip(candidate) {
                if a.radius > 0. || v {
                    total += 1;
                }
                if a.radius > 0. && v {
                    ok += 1;
                }
            }
            ok * 100 >= total * 93
        };
        consistent(front, &left) && consistent(profile, &right)
    }
    fn steps(&self) -> [usize; 3] {
        [1, self.size[0], self.size[0] * self.size[1]]
    }
    // Mixed cells must have a single contour loop. Reject diagonal-only
    // contacts and checkerboard faces rather than emitting non-manifold edges.
    fn resolve(&mut self) -> bool {
        let [w, h, d] = self.size;

        let mut repaired = 0usize;
        for _ in 0..6 {
            let start = repaired;
            for z in 1..d - 1 {
                for y in 1..h - 1 {
                    for x in 1..w - 1 {
                        let i = x + w * (y + h * z);
                        let inside = self.field[i] > 0.;
                        for (a, b) in [(1, w), (w, w * h), (1, w * h)] {
                            if (self.field[i + a] > 0.) == inside
                                || (self.field[i + b] > 0.) == inside
                                || (self.field[i + a + b] > 0.) != inside
                            {
                                continue;
                            }
                            let (p, q) = if inside {
                                (i + a, i + b)
                            } else {
                                (i, i + a + b)
                            };
                            let k = if self.field[p] >= self.field[q] { p } else { q };
                            self.field[k] = 0.2;
                            repaired += 1;
                        }
                        // Opposite-corner contacts can occur at the tips of thin
                        // structures. Join through two face neighbours before
                        // checking the six faces once more.
                        let diag = 1 + w + w * h;
                        if (self.field[i + diag] > 0.) != inside
                            && (self.field[i + 1] > 0.) != (self.field[i + w + w * h] > 0.)
                        {
                            continue;
                        }
                        let offsets = [0, 1, w, w + 1, w * h, w * h + 1, w * h + w, diag];
                        let mut bits = 0u8;
                        for j in 0..8 {
                            bits |= ((self.field[i + offsets[j]] > 0.) as u8) << j;
                        }
                        let minority = if bits.count_ones() == 2 {
                            bits
                        } else if bits.count_zeros() == 2 {
                            !bits
                        } else {
                            continue;
                        };
                        if !matches!(minority, 0x81 | 0x42 | 0x24 | 0x18) {
                            continue;
                        }
                        let c = minority.trailing_zeros() as usize;
                        if minority != bits {
                            self.field[i + offsets[c]] = 0.2;
                            repaired += 1;
                            continue;
                        }
                        self.field[i + offsets[c ^ 1]] = 0.2;
                        self.field[i + offsets[c ^ 3]] = 0.2;
                        repaired += 2;
                    }
                }
            }
            if repaired > 2000 {
                return false;
            }
            if start == repaired {
                return true;
            }
        }

        false
    }
    fn extract(&self) -> Option<Mesh> {
        let [w, h, d] = self.size;
        let steps = self.steps();
        let offsets = [0, 1, w, w + 1, w * h, w * h + 1, w * h + w, w * h + w + 1];
        let mut ids = vec![u32::MAX; self.field.len()];
        let mut mesh = Mesh {
            name: "Subject",
            sampled_volume: true,
            ..Default::default()
        };
        for z in 1..d - 1 {
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    let i = x + w * (y + h * z);
                    let f = offsets.map(|k| self.field[i + k]);
                    let mut bits = 0u8;
                    for j in 0..8 {
                        if f[j] > 0. {
                            bits |= 1 << j;
                        }
                    }
                    if bits == 0 || bits == 255 {
                        continue;
                    }
                    if matches!(bits, 0x81 | 0x42 | 0x24 | 0x18 | 0x7e | 0xbd | 0xdb | 0xe7) {
                        return None;
                    }
                    let mut sum = Vec3::ZERO;
                    let mut count = 0;
                    for (axis, mask) in [1usize, 2, 4].into_iter().enumerate() {
                        for j in 0..8 {
                            if j & mask != 0 || (f[j] > 0.) == (f[j + mask] > 0.) {
                                continue;
                            }
                            let mut p = Vec3::new(
                                (j & 1) as f32,
                                ((j >> 1) & 1) as f32,
                                ((j >> 2) & 1) as f32,
                            );
                            p[axis] = (f[j] / (f[j] - f[j + mask])).clamp(0.15, 0.85);
                            sum += p;
                            count += 1;
                        }
                    }
                    let point = Vec3::new(x as f32, y as f32, z as f32) + sum / count as f32;
                    let a = mesh.xyz.len() as u32;
                    mesh.xyz.push(point);
                    ids[i] = a;
                    for axis in 0..3 {
                        if (f[0] > 0.) == (f[1 << axis] > 0.) {
                            continue;
                        }
                        let u = steps[(axis + 1) % 3];
                        let v = steps[(axis + 2) % 3];
                        let b = ids[i - u];
                        let c = ids[i - u - v];
                        let d = ids[i - v];
                        if b.max(c).max(d) == u32::MAX {
                            return None;
                        }
                        if f[0] > 0. {
                            mesh.idx.extend([a, b, c, a, c, d]);
                        } else {
                            mesh.idx.extend([a, d, c, a, c, b]);
                        }
                    }
                }
            }
        }
        if mesh.idx.len() < 96 || mesh.idx.len() > 600_000 {
            return None;
        }
        Some(mesh)
    }
}

fn finish(mesh: &mut Mesh, aspect: f32, depth: f32, bounds: [u32; 4]) -> Option<()> {
    let [l, t, r, b] = bounds;
    // Uniform Laplacian with half-strength relaxation suppresses the pixel staircase.
    let mut avg = vec![(Vec3::ZERO, 0.); mesh.xyz.len()];
    for _ in 0..4 {
        avg.fill((Vec3::ZERO, 0.));
        for q in mesh.idx.chunks_exact(6) {
            let [a, b, c, d] = [q[0], q[1], q[2], q[5]];
            let [a, b, c, d] = [a, b, c, d].map(|i| i as usize);
            for (v, peer) in [(a, b), (b, c), (c, d), (d, a)] {
                avg[v].0 += mesh.xyz[peer];
                avg[v].1 += 1.;
            }
        }
        for (p, (sum, n)) in mesh.xyz.iter_mut().zip(&avg) {
            if *n == 0. {
                return None;
            }
            *p = p.lerp(*sum / *n, 0.5);
        }
    }
    let min = mesh
        .xyz
        .iter()
        .copied()
        .fold(Vec3::splat(f32::INFINITY), Vec3::min);
    let max = mesh
        .xyz
        .iter()
        .copied()
        .fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max);
    if (max - min).min_element() <= 1. {
        return None;
    }
    for p in &mut mesh.xyz {
        let s = (*p - min) / (max - min);
        *p = (s - Vec3::splat(0.5)) * Vec3::new(1., aspect, depth);
        mesh.uv.push([
            (8. + s.x * (r - l) as f32) / (2. * (16 + r - l) as f32),
            (8. + (1. - s.y) * (b - t) as f32) / (16 + b - t) as f32,
        ]);
    }
    for ids in mesh.idx.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|k| mesh.xyz[ids[k] as usize]);
        if (b - a).cross(c - a).length_squared() < 1e-20 {
            return None;
        }
    }
    Some(())
}

fn separated(s: &[Support], width: usize) -> usize {
    let mut consecutive = 0;
    let mut best = 0;
    for row in s.chunks(width) {
        let parts = row
            .iter()
            .filter(|c| c.radius >= 1. && c.offset == 0.5 - c.radius)
            .count();
        consecutive = if parts >= 2 { consecutive + 1 } else { 0 };
        best = consecutive.max(best);
    }
    best
}

// An inferred transverse section is only a possible explanation of
// visible splits. It has neither a camera, measured depths nor a texture.
pub(super) fn separated_hull(
    img: &RgbImage,
    mask: &GrayImage,
    profile: &GrayImage,
    shape: &shape::Fit,
    thickness: f32,
) -> Option<(Mesh, [usize; 2])> {
    let b = bounds(mask).ok()?;
    let p = bounds(profile).ok()?;
    let aspect = (b[3] - b[1]) as f32 / (b[2] - b[0]) as f32;
    let size = Vec3::new(1., aspect, shape.depth);
    if size.min_element() / size.max_element() < 0.10 {
        return None;
    }
    let [w, h, d] = size
        .to_array()
        .map(|v| (v * 106. / size.max_element()).round() as usize + 4);
    let front = sections(mask, b, w, h, false, None);
    let side = sections(profile, p, d, h, true, None);
    let gaps = [separated(&front, w), separated(&side, d)];
    if gaps[0].min(gaps[1]) < (h / 10).max(5) || front.iter().chain(&side).any(|s| s.cluster >= 8) {
        return None;
    }
    let mut grid = Grid {
        size: [w, h, d],
        field: vec![-0.8; w * h * d],
    };
    grid.fill(&front, &side, true, shape.planar, None);
    if !grid.continuous(&front, &side) || !grid.resolve() {
        return None;
    }
    let mut mesh = grid.extract()?;
    finish(&mut mesh, aspect, shape.depth * thickness, b)?;
    mesh.fabric = atlas(img, mask, b);
    Some((mesh, gaps))
}

pub(super) fn reconstruct(
    img: &RgbImage,
    mask: &GrayImage,
    side: &Subject,
    shape: &shape::Fit,
    thickness: f32,
    _estimates: [Option<&Field>; 2],
) -> Option<(Mesh, Option<Value>)> {
    let b = bounds(mask).ok()?;
    let p = bounds(&side.mask).ok()?;
    let aspect = (b[3] - b[1]) as f32 / (b[2] - b[0]) as f32;
    let depth = shape.depth;
    let dimensions = Vec3::new(1., aspect, depth);
    if dimensions.min_element() / dimensions.max_element() < 0.08 {
        return None;
    }
    let [w, h, d] = dimensions
        .to_array()
        .map(|v| (v * 82. / dimensions.max_element()).round() as usize + 4);
    let front = sections(mask, b, w, h, false, _estimates[0]);
    let profile = sections(&side.mask, p, d, h, true, _estimates[1]);
    let mut g = Grid {
        size: [w, h, d],
        field: vec![-0.8; w * h * d],
    };
    let xz = tilt(mask, b, &side.mask, p, _estimates[0]);
    let zx = tilt(&side.mask, p, mask, b, _estimates[1]);
    let valid = |m: &slant::SlantEstimate| m.reject.is_none();
    let (a, r) = (xz.filter(valid), zx.filter(valid));
    let mut slant = a;
    if let (Some(mut m), Some(other)) = (a, r) {
        if m.sign == other.sign {
            return None;
        }
        // The +X camera looks along -X, so the second estimate has its
        // camera axes exchanged and its image X reversed.
        m.rho = (m.rho - other.rho) * 0.5;
        m.alpha_x = (m.alpha_x - other.alpha_z) * 0.5;
        m.alpha_z = (m.alpha_z - other.alpha_x) * 0.5;
        slant = Some(m);
    }
    let gaps = [separated(&front, w), separated(&profile, d)];
    // Avoid spending a second solve on round forms. A short change at a
    // silhouette tip is a poor reason to carve the whole object.
    if slant.is_none() && gaps[0].min(gaps[1]) < (h / 10).max(5) {
        return None;
    }
    let detail = |m: slant::SlantEstimate| {
        json!({
           "model":format!("{:?}",m.kind),"confidence":m.confidence,
           "rho":m.rho,"contact":[m.alpha_x,m.alpha_z],
           "valid_rows":m.valid_rows,"solid_rows":m.solid_rows,"total_rows":m.total_rows,
           "fit":[m.med_r2_ellipse,m.med_r2_wedge],"sign_agreement":m.sign_agreement
        })
    };
    let section = json!({"estimate":slant.map(detail),"paired":a.is_some()&&r.is_some(),"separated_rows":gaps,"provenance":"inferred"});
    g.fill(
        &front,
        &profile,
        gaps[0].max(gaps[1]) >= (h / 10).max(4),
        shape.planar,
        slant,
    );
    if !g.continuous(&front, &profile) || !g.resolve() {
        return None;
    }
    let mut mesh = g.extract()?;
    finish(&mut mesh, aspect, depth * thickness, b)?;
    mesh.fabric = atlas(img, mask, b);
    Some((mesh, Some(section)))
}
