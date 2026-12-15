use crate::{
    noise::*,
    path::{project, sample, Hit},
    *,
};
/// Square Y-up height grid with linear paint weights and corridor coordinates.
/// North is -Z. Row zero starts at the north-west edge of the square.
pub struct Field {
    pub n: usize,
    pub span: f32,
    pub y: Vec<f32>,
    /// distance to edge (negative inside), signed offset, station, style.
    pub path: Vec<[f32; 4]>,
    /// Rock, soil, snow, water paint. Positive weights sum to at most one.
    pub paint: Vec<[f32; 4]>,
    /// Apertures in the terrain, placement exclusions and cavity light.
    pub mask: Vec<f32>,
    pub block: Vec<f32>,
    pub ao: Vec<f32>,
    pub routes: Vec<Vec<Station>>,
    /// kind, x,y,z, scale, rotation about Y, variation, stable random.
    pub dressing: Vec<[f32; 8]>,
}
#[derive(Debug, Copy, Clone)]
pub struct Surface {
    pub y: f32,
    pub gradient: [f32; 2],
    pub path: [f32; 4],
    pub blocked: f32,
    pub cut: bool,
}
#[derive(Copy, Clone)]
struct Grid {
    n: usize,
    step: f32,
    half: f32,
}
impl Grid {
    fn new(t: &Terrain) -> Self {
        Self {
            n: t.cells + 1,
            step: t.span / t.cells as f32,
            half: t.span * 0.5,
        }
    }
    fn at(self, i: usize) -> f32 {
        i as f32 * self.step - self.half
    }
    fn range(self, a: f32, b: f32, r: f32) -> std::ops::RangeInclusive<usize> {
        let lo = ((a.min(b) - r + self.half) / self.step).floor() as usize;
        let hi = (((a.max(b) + r + self.half) / self.step).ceil() as usize).min(self.n - 1);
        lo..=hi
    }
}
impl Field {
    pub fn pitch(&self) -> f32 {
        self.span / (self.n - 1) as f32
    }
    /// Interpolate the same triangle used by the renderer. This avoids bobbing
    /// when navigation and rendering disagree about a non-planar quad.
    pub fn surface(&self, x: f32, z: f32) -> Option<Surface> {
        if !(x.abs() <= self.span * 0.5 && z.abs() <= self.span * 0.5) {
            return None;
        }
        let step = self.pitch();
        let u = (x + self.span * 0.5) / step;
        let v = (z + self.span * 0.5) / step;
        let col = (u as usize).min(self.n - 2);
        let row = (v as usize).min(self.n - 2);
        let i = row * self.n + col;
        let a = (u - col as f32).min(1.);
        let b = (v - row as f32).min(1.);
        let ids = if a + b <= 1. {
            [i, i + 1, i + self.n]
        } else {
            [i + self.n + 1, i + self.n, i + 1]
        };
        let [ia, ib, ic] = ids;
        let dir = if ia == i { 1. } else { -1. };
        let gx = (self.y[ib] - self.y[ia]) / step * dir;
        let gz = (self.y[ic] - self.y[ia]) / step * dir;
        let mix3 = |p: f32, q: f32, r: f32| {
            if ia == i {
                p + (q - p) * a + (r - p) * b
            } else {
                p + (q - p) * (1. - a) + (r - p) * (1. - b)
            }
        };
        let path =
            std::array::from_fn(|k| mix3(self.path[ia][k], self.path[ib][k], self.path[ic][k]));
        Some(Surface {
            y: mix3(self.y[ia], self.y[ib], self.y[ic]),
            gradient: [gx, gz],
            path,
            blocked: mix3(self.block[ia], self.block[ib], self.block[ic]),
            cut: ids.iter().any(|&j| self.mask[j] > 0.),
        })
    }
}
fn elevation(e: &Elevation, u: f32, v: f32) -> f32 {
    let x = u * (e.width - 1) as f32;
    let z = v * (e.depth - 1) as f32;
    let a = (x as usize).min(e.width - 2);
    let b = (z as usize).min(e.depth - 2);
    let sample = |i| mix(e.heights[i], e.heights[i + 1], x - a as f32);
    let i = b * e.width + a;
    mix(sample(i), sample(i + e.width), z - b as f32)
}
fn init(t: &Terrain, g: Grid) -> Vec<f32> {
    let mut y = Vec::with_capacity(g.n * g.n);
    let peaks: Vec<_> = t
        .peaks
        .iter()
        .map(|p| {
            let (s, c) = p.yaw.to_radians().sin_cos();
            (p, s, c)
        })
        .collect();
    let k = t.frequency / t.span;
    for row in 0..g.n {
        let z = g.at(row);
        for col in 0..g.n {
            let x = g.at(col);
            let rough = if t.relief > 0. || !peaks.is_empty() {
                relief(x * k, z * k, t.seed, t.roughness)
            } else {
                0.
            };
            let mut height = t.datum + rough * t.relief;
            if let Some(e) = &t.elevation {
                height += elevation(e, col as f32 / t.cells as f32, row as f32 / t.cells as f32)
            }
            for &(p, s, c) in &peaks {
                let a = x - p.at[0];
                let b = z - p.at[1];
                let u = (a * c - b * s) / p.size[0];
                let v = (a * s + b * c) / p.size[1];
                let q = u * u + v * v;
                if q < 1. {
                    let shoulder = 1. - q.sqrt();
                    height += p.rise
                        * shoulder
                        * shoulder
                        * (1.6 - 0.6 * shoulder)
                        * (1. + 0.48 * t.roughness * rough);
                }
            }
            y.push(height);
        }
    }
    y
}
/// Conservative talus transport. Every transfer is split equally across
/// an edge and accumulated before writing either endpoint.
fn erode(y: &mut [f32], g: Grid, steps: u32) {
    if steps == 0 {
        return;
    }
    let mut delta = vec![0.; y.len()];
    for _ in 0..steps {
        for z in 0..g.n {
            for x in 0..g.n {
                let i = z * g.n + x;
                let mut edge = |j: usize| {
                    let h = y[i] - y[j];
                    let excess = h.abs() - g.step * 0.69;
                    if excess > 0. {
                        let flux = (excess * 0.16).copysign(h);
                        delta[i] -= flux;
                        delta[j] += flux;
                    }
                };
                if x + 1 < g.n {
                    edge(i + 1)
                }
                if z + 1 < g.n {
                    edge(i + g.n)
                }
            }
        }
        for (a, d) in y.iter_mut().zip(delta.iter_mut()) {
            *a += *d;
            *d = 0.;
        }
    }
}
/// Fracture exposed slopes, then let human edits, grading and pads override
/// the result. The unmodified surface controls the mask, so traversal order
/// cannot feed the previous vertex's displacement into the next one.
fn outcrops(y: &mut [f32], t: &Terrain, g: Grid) {
    if t.crags <= 0. {
        return;
    }
    let smooth_y = y.to_vec();
    let relief_scale = (g.half / 128.).clamp(0.08, 6.);
    let sample = ((1.7 * relief_scale / g.step).round() as usize).max(1);
    for row in 0..g.n {
        let z = g.at(row) / relief_scale;
        let below = row.saturating_sub(sample);
        let above = (row + sample).min(g.n - 1);
        for col in 0..g.n {
            let a = col.saturating_sub(sample);
            let b = (col + sample).min(g.n - 1);
            let i = row * g.n + col;
            let dx =
                (smooth_y[row * g.n + b] - smooth_y[row * g.n + a]) / ((b - a) as f32 * g.step);
            let dz = (smooth_y[above * g.n + col] - smooth_y[below * g.n + col])
                / ((above - below) as f32 * g.step);
            let amount = smooth(0.005, 0.85, dx * dx + dz * dz);
            if amount <= 0. {
                continue;
            }
            let x = g.at(col) / relief_scale;
            let h = (smooth_y[i] - t.datum) / relief_scale;
            let r = t.seed;
            let p = x + 6.8 * (noise(x * 0.059, z * 0.059, r ^ 144) - 0.5);
            let q = z + 5.9 * (noise(x * 0.056, z * 0.052, r ^ 145) - 0.5);
            let mut u = (p - 0.41 * q) * 0.066;
            let mut v = (q + 0.41 * p) * 0.04;
            let mut jag = 0.;
            let mut gain = 2.8;
            for k in 0..4 {
                let d = noise(u, v, r ^ 0x2ff0 ^ k) - 0.5;
                jag += gain * (0.52 - d.abs() * 2.24);
                gain *= 0.52;
                (u, v) = (1.81 * u + 0.84 * v + 1., -0.84 * u + 1.81 * v - 3.);
            }
            // Interrupted ledges follow geological bedding, not grid rows.
            let height = h + 0.17 * p - 0.09 * q + 1.7 * noise(0.14 * x, 0.14 * z, r ^ 881);
            let ledge = height * 0.29;
            let tooth = ledge - ledge.floor();
            let face = smooth(0.4, 0.58, tooth) - tooth;
            let chips = noise(x * 0.68 + 0.15 * h, z * 0.67 + 0.12 * h, r ^ 146) - 0.5;
            y[i] += t.crags * amount * relief_scale * (jag + 1.54 * face + 0.68 * chips);
        }
    }
}

// A stroke contributes once per vertex regardless of input sample rate.
fn brush(f: &mut Field, g: Grid, strokes: &[Stroke]) {
    let mut cover = vec![0f32; g.n * g.n];
    let mut touched = Vec::new();
    for s in strokes {
        let r2 = s.radius * s.radius;
        for (j, &[ax, az]) in s.points.iter().enumerate() {
            let [bx, bz] = s.points[(j + 1).min(s.points.len() - 1)];
            let dx = bx - ax;
            let dz = bz - az;
            let inv = 1. / (dx * dx + dz * dz).max(1e-12);
            for row in g.range(az, bz, s.radius) {
                let z = g.at(row) - az;
                for col in g.range(ax, bx, s.radius) {
                    let x = g.at(col) - ax;
                    let t = ((dx * x + dz * z) * inv).clamp(0., 1.);
                    let d = (x - t * dx).powi(2) + (z - t * dz).powi(2);
                    if d >= r2 {
                        continue;
                    }
                    let amount = (1. - smooth(0.03, 1., d / r2)).max(0.);
                    let i = row * g.n + col;
                    if amount > 0. && cover[i] == 0. {
                        touched.push(i)
                    }
                    cover[i] = cover[i].max(amount);
                }
            }
        }
        let previous = if s.op == Op::Smooth {
            Some(f.y.clone())
        } else {
            None
        };
        for i in touched.drain(..) {
            let delta = cover[i] * s.strength;
            let weight = delta.min(1.);
            cover[i] = 0.;
            match s.op {
                Op::Raise => f.y[i] += delta,
                Op::Lower => f.y[i] -= delta,
                Op::Level => f.y[i] = mix(f.y[i], s.level, weight),
                Op::Smooth => {
                    let y = previous.as_ref().unwrap();
                    let d = ((s.radius / g.step * 0.2) as usize).max(1);
                    let r = i / g.n;
                    let c = i % g.n;
                    let mut sum = 0.;
                    for row in [r.saturating_sub(d), r, (r + d).min(g.n - 1)] {
                        for col in [c.saturating_sub(d), c, (c + d).min(g.n - 1)] {
                            sum += y[row * g.n + col]
                        }
                    }
                    f.y[i] = mix(y[i], sum / 9., weight);
                }
                Op::Exclude => f.block[i] = f.block[i].max(weight),
                op => {
                    let k = match op {
                        Op::Rock => 0,
                        Op::Soil => 1,
                        Op::Snow => 2,
                        Op::Water => 3,
                        _ => 4,
                    };
                    for (j, value) in f.paint[i].iter_mut().enumerate() {
                        *value = mix(*value, (k == j) as u8 as f32, weight)
                    }
                    if k == 4 {
                        f.block[i] *= 1. - weight;
                    }
                }
            }
        }
    }
}
// Sweep each short chord through a band of grid cells. This bounds work to
// the area of a corridor, with an explicit cap for pathological input.
fn path_layer(
    f: &mut Field,
    g: Grid,
    p: &PathSpec,
    budget: &mut usize,
    seed: u32,
) -> Result<(), String> {
    let line = sample(p, (g.step * 2.).max(f.span / 400.));
    let r = p.width * 0.5;
    let band = r + p.shoulder.max(g.step * 2.) + g.step * 2.;
    let mut hits = vec![
        Hit {
            sq: band * band,
            ..Hit::default()
        };
        f.n * f.n
    ];
    for ab in line.windows(2) {
        let a = ab[0];
        let b = ab[1];
        let rows = g.range(a.z, b.z, band);
        let cols = g.range(a.x, b.x, band);
        let cost = rows.clone().count() * cols.clone().count();
        *budget = budget
            .checked_sub(cost)
            .ok_or("Road grading budget exceeded. Shorten or narrow the paths")?;
        for row in rows {
            let z = g.at(row);
            for col in cols.clone() {
                let idx = row * g.n + col;
                let hit = project(a, b, g.at(col), z);
                if hit.sq < hits[idx].sq {
                    hits[idx] = hit;
                }
            }
        }
    }
    for (i, hit) in hits.iter().enumerate() {
        if hit.sq >= band * band {
            continue;
        }
        let x = g.at(i % g.n);
        let z = g.at(i / g.n);
        let d = hit.sq.sqrt();
        let edge = d - r;
        let ramp = smooth(0.12 * g.step, p.shoulder.max(1.4 * g.step), edge);
        let bank =
            (0.5 + noise(x * 0.55, z * 0.55, seed)) * 0.18 * smooth(0., 1.2, edge) * (1. - ramp);
        let y = match p.kind {
            PathKind::Stream => hit.y - p.crown.abs() * (1. - smooth(0., r, d)),
            _ => hit.y - p.crown * (d / r).min(1.).powi(2),
        };
        f.y[i] = mix(y, f.y[i], ramp) + bank;
        if edge <= f.path[i][0] || edge <= 0. {
            let id = match p.kind {
                PathKind::Road => 1.,
                PathKind::Trail => 2.,
                PathKind::Stream => 3.,
            };
            f.path[i] = [edge, d.copysign(hit.side), hit.station, id];
        }
        f.block[i] = f.block[i].max(1. - smooth(0., p.shoulder.max(2. * g.step), edge));
    }
    f.routes.push(line);
    Ok(())
}

fn pads(f: &mut Field, g: Grid, pads: &[Pad]) {
    for p in pads {
        let [cx, y, cz] = p.at;
        let [w, d] = p.size.map(|a| a * 0.5);
        let (s, c) = p.yaw.to_radians().sin_cos();
        let pad = p.feather.max(1e-5);
        let r = w.hypot(d) + pad + 2. * g.step;
        for row in g.range(cz, cz, r) {
            let dz = g.at(row) - cz;
            for col in g.range(cx, cx, r) {
                let dx = g.at(col) - cx;
                let i = row * f.n + col;
                let u = dx * c - dz * s;
                let v = dx * s + dz * c;
                let edge = (u.abs() - w).max(v.abs() - d);
                if edge > pad + 1.5 * g.step {
                    continue;
                }
                let amount = 1. - smooth(0., pad, edge);
                f.y[i] = mix(f.y[i], y, amount);
                if p.cut && edge < 0. {
                    f.mask[i] = 1.;
                }
                if p.hardscape && (edge <= 0. || edge < f.path[i][0]) {
                    f.path[i] = [edge, u, v, 4.];
                }
                f.block[i] = f.block[i].max(amount);
            }
        }
    }
}

fn light(f: &mut Field) {
    // Multi-scale concavity is stored in the field so both renderers get
    // contact shade around shelves, gullies and the inside of steep cuts.
    let step = f.pitch();
    let n = f.n;
    for i in 0..n * n {
        let x = i % n;
        let z = i / n;
        let mut shade = 0.;
        for d in [1usize, 3, 9, 21] {
            let u = d.min(x).min(n - x - 1);
            let v = d.min(z).min(n - z - 1) * n;
            let d2 = (f.y[i - u] + f.y[i + u]) + (f.y[i - v] + f.y[i + v]) - 4. * f.y[i];
            shade += (d2 / (step * d as f32)).clamp(0., 2.) * 0.076;
        }
        f.ao[i] = (1. - shade).max(0.42);
    }
}
fn scatter(f: &mut Field, t: &Terrain, d: &Scatter) {
    let kinds = [(0, d.rocks), (1, d.trees), (2, d.grass)];
    for (kind, count) in kinds {
        let mut points = vec![];
        for i in 0..count * 5 {
            if points.len() >= count as usize {
                break;
            }
            let key = t.seed ^ (i + 1).wrapping_mul(1942871) ^ ((kind + 17) * 39283);
            let x = (random(key) - 0.5) * f.span * 0.992;
            let z = (random(key ^ 733) - 0.5) * f.span * 0.992;
            let Some(a) = f.surface(x, z) else { continue };
            let k = random(key ^ 9397);
            let size = match kind {
                0 => 0.11 + 2.9 * k.powi(4),
                1 => 2. + 7.5 * k,
                _ => 0.35 + 1.45 * k,
            };
            let radius = size
                * match kind {
                    0 => 1.2,
                    1 => 0.25,
                    _ => 0.23,
                };
            if a.cut || a.blocked > 0.45 || a.path[0] < radius + d.gap {
                continue;
            }
            let slope = a.gradient[0].powi(2) + a.gradient[1].powi(2);
            let grove = noise(x * 0.039, z * 0.039, t.seed ^ 432001);
            let roll = random(key ^ 8327);
            if kind == 1 && (slope > 0.81 || grove < 0.25 + roll * 0.38) {
                continue;
            }
            if kind == 2 && (slope > 0.71 || grove > 0.45 + roll * 0.42) {
                continue;
            }
            if kind == 0 && slope > 5. {
                continue;
            }
            let mut intersects = false;
            for [u, v] in [[1., 0.], [-1., 0.], [0., 1.], [0., -1.]] {
                if let Some(b) = f.surface(x + u * radius, z + v * radius) {
                    if b.blocked > 0.56 || b.cut || b.path[0] < d.gap {
                        intersects = true;
                        break;
                    }
                }
            }
            if intersects {
                continue;
            }
            points.push([
                kind as f32,
                x,
                a.y,
                z,
                size,
                random(key ^ 0xf73) * std::f32::consts::TAU,
                roll,
                random(key ^ 6803),
            ]);
        }
        f.dressing.extend(points);
    }
}
pub fn build(r: &Recipe) -> Result<Field, String> {
    r.validate()?;
    let t = &r.terrain;
    let g = Grid::new(t);
    let size = g.n * g.n;
    let mut f = Field {
        n: g.n,
        span: t.span,
        y: init(t, g),
        path: vec![[t.span * 3., 0., 0., 0.]; size],
        paint: vec![[0.; 4]; size],
        mask: vec![0.; size],
        block: vec![0.; size],
        ao: vec![1.; size],
        routes: vec![],
        dressing: vec![],
    };
    erode(&mut f.y, g, t.erosion);
    outcrops(&mut f.y, t, g);
    brush(&mut f, g, &r.strokes);
    let mut budget = 100_000_000usize;
    for p in &r.paths {
        path_layer(&mut f, g, p, &mut budget, t.seed)?;
    }
    pads(&mut f, g, &r.pads);
    crate::cover::apply(&mut f, &r.stage)?;
    light(&mut f);
    scatter(&mut f, t, &r.scatter);
    Ok(f)
}
