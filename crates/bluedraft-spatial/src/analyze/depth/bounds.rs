//! Partition each fitted surface into observed, traversed and unseen cells.
//! Unsupported cells are never closed by regularization. We report only
//! bounded gaps between supporting returns, not guessed rooms behind walls.
use super::{planes::RANGE, round, DepthReport, ObjectProxy, Patch, Plane, Ray, V};
use std::collections::{BTreeMap, BTreeSet};

fn median_rgb(samples: &[[u8; 3]]) -> Option<[u8; 3]> {
    if samples.is_empty() {
        return None;
    }
    // Reject deep shadow (<18) and blown highlight (>242) when enough mid-tone samples exist.
    let mid: Vec<[u8; 3]> = samples
        .iter()
        .copied()
        .filter(|&[r, g, b]| {
            let luma = (77 * r as u32 + 150 * g as u32 + 29 * b as u32) >> 8;
            (18..=242).contains(&luma)
        })
        .collect();
    let pool = if mid.len() >= 8 { &mid[..] } else { samples };
    let mut rs: Vec<u8> = pool.iter().map(|c| c[0]).collect();
    let mut gs: Vec<u8> = pool.iter().map(|c| c[1]).collect();
    let mut bs: Vec<u8> = pool.iter().map(|c| c[2]).collect();
    let m = pool.len() / 2;
    let r = *rs.select_nth_unstable(m).1;
    let g = *gs.select_nth_unstable(m).1;
    let b = *bs.select_nth_unstable(m).1;
    Some([r, g, b])
}

fn extract_objects(report: &DepthReport, rays: &[Ray], owner: &[Option<usize>]) -> Vec<ObjectProxy> {
    // Cluster residual non-planar rays (excluding contradiction zones) into bounded 15 cm voxel
    // groups to expose furniture/columns/curved objects as explicit L1 proxy slots.
    let mut grid: BTreeMap<[i32; 3], Vec<usize>> = BTreeMap::new();
    for (idx, (r, &own)) in rays.iter().zip(owner).enumerate() {
        if own.is_some() {
            continue;
        }
        let in_conflict = report.conflict_regions.iter().any(|c| {
            r.point.cmpge(V::from(c.min_m)).all() && r.point.cmple(V::from(c.max_m)).all()
        });
        if in_conflict {
            continue;
        }
        let key = (r.point / 0.15).floor().to_array().map(|x| x as i32);
        grid.entry(key).or_default().push(idx);
    }
    let mut clusters: Vec<(V, V, Vec<usize>)> = Vec::new();
    while let Some((start_k, mut pts_idx)) = grid.pop_first() {
        let mut todo = vec![start_k];
        let mut lo = V::splat(f64::INFINITY);
        let mut hi = V::splat(f64::NEG_INFINITY);
        for &i in &pts_idx {
            lo = lo.min(rays[i].point);
            hi = hi.max(rays[i].point);
        }
        while let Some([a, b, c]) = todo.pop() {
            for x in a - 1..=a + 1 {
                for y in b - 1..=b + 1 {
                    for z in c - 1..=c + 1 {
                        if let Some(more) = grid.remove(&[x, y, z]) {
                            for &i in &more {
                                lo = lo.min(rays[i].point);
                                hi = hi.max(rays[i].point);
                            }
                            pts_idx.extend(more);
                            todo.push([x, y, z]);
                        }
                    }
                }
            }
        }
        let span = hi - lo;
        if pts_idx.len() >= 24
            && span.min_element() >= 0.04
            && span.max_element() >= 0.08
            && span.max_element() <= 4.5
        {
            clusters.push((lo, hi, pts_idx));
        }
    }
    clusters.sort_by_key(|(_, _, idx)| std::cmp::Reverse(idx.len()));
    clusters
        .into_iter()
        .take(32)
        .enumerate()
        .map(|(k, (lo, hi, idxs))| {
            let mut views = BTreeSet::new();
            let mut rgbs = Vec::new();
            let cx = 0.5 * (lo.x + hi.x);
            let cz = 0.5 * (lo.z + hi.z);
            let mut rads = Vec::with_capacity(idxs.len());
            for &i in &idxs {
                let r = &rays[i];
                views.insert(r.view);
                if let Some(c) = r.rgb {
                    rgbs.push(c);
                }
                rads.push((r.point.x - cx).hypot(r.point.z - cz));
            }
            let mean_r = rads.iter().sum::<f64>() / rads.len().max(1) as f64;
            let cyl = if mean_r > 0.025 {
                let var = rads
                    .iter()
                    .map(|&v| (v - mean_r).powi(2))
                    .sum::<f64>()
                    / rads.len() as f64;
                let cv = var.sqrt() / mean_r;
                let aspect = ((hi.x - lo.x) / (hi.z - lo.z).max(1e-6))
                    .min((hi.z - lo.z) / (hi.x - lo.x).max(1e-6));
                ((1.0 - cv * 2.5).clamp(0.0, 1.0) * aspect).clamp(0.0, 1.0)
            } else {
                0.0
            };
            ObjectProxy {
                id: format!("object_{}", k + 1),
                min_m: lo.to_array().map(round),
                max_m: hi.to_array().map(round),
                rays: idxs.len(),
                views: views.len(),
                cylindrical_score: round(cyl),
                color_rgb: median_rgb(&rgbs),
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Basis {
    n: V,
    d: f64,
    u: V,
    v: V,
}
impl Basis {
    fn new(p: &Plane) -> Option<Self> {
        let n = V::from(p.normal).try_normalize()?;
        let (u, v) = if n.y == 0. {
            (V::Y.cross(n), V::Y)
        } else if n.x == 0. && n.z == 0. {
            (V::X, V::Z)
        } else {
            return None;
        };
        Some(Self {
            n,
            d: p.offset_m,
            u,
            v,
        })
    }
    fn project(self, p: V) -> [f64; 2] {
        [self.u.dot(p), self.v.dot(p)]
    }
    fn signed(self, p: V) -> f64 {
        self.n.dot(p) - self.d
    }
}

#[derive(Default)]
struct Cell {
    returns: Witness,
    traversals: Witness,
    hits: usize,
    crossings: usize,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Surface,
    Through,
    Unknown,
    Skip,
}

#[derive(Clone, Copy, Default, Debug)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

#[derive(Clone, Copy)]
struct Witness {
    // Low/high continuous bounds of projected returns and through-rays,
    // retained independently when both occur in one mixed boundary cell.
    min: [f64; 2],
    max: [f64; 2],
}
impl Default for Witness {
    fn default() -> Self {
        Self {
            min: [f64::INFINITY; 2],
            max: [f64::NEG_INFINITY; 2],
        }
    }
}
impl Witness {
    fn add(&mut self, x: f64, y: f64) {
        for (j, p) in [x, y].into_iter().enumerate() {
            self.min[j] = self.min[j].min(p);
            self.max[j] = self.max[j].max(p);
        }
    }
}

struct Grid<'a> {
    width: usize,
    height: usize,
    map: &'a [Class],
    cells: &'a [Cell],
}

// A mixed cell is never evidence of a solid. Move its boundary to the
// first traversing ray instead of quantizing a doorway to cell centres.
fn ruler(g: &Grid<'_>, axis: usize, start: f64, step: f64) -> Vec<f64> {
    let (n, m, across, along) = if axis == 0 {
        (g.width, g.height, 1, g.width)
    } else {
        (g.height, g.width, g.width, 1)
    };
    let mut out: Vec<_> = (0..=n).map(|i| start + i as f64 * step).collect();
    for i in 1..n {
        let mut left = f64::INFINITY;
        let mut right = f64::NEG_INFINITY;
        let mut left_hit = f64::NEG_INFINITY;
        let mut right_hit = f64::INFINITY;
        for j in 0..m {
            let b = i * across + j * along;
            let a = b - across;
            match (g.map[a], g.map[b]) {
                (Class::Surface, Class::Through | Class::Skip) if g.cells[b].crossings > 0 => {
                    let edge = g.cells[b].traversals.min[axis];
                    if g.cells[b].returns.max[axis] < edge {
                        left_hit = left_hit.max(g.cells[b].returns.max[axis]);
                    }
                    left = left.min(edge);
                }
                (Class::Through | Class::Skip, Class::Surface) if g.cells[a].crossings > 0 => {
                    let edge = g.cells[a].traversals.max[axis];
                    if g.cells[a].returns.min[axis] > edge {
                        right_hit = right_hit.min(g.cells[a].returns.min[axis]);
                    }
                    right = right.max(edge);
                }
                (Class::Surface, Class::Unknown) => {
                    left_hit = left_hit.max(g.cells[a].returns.max[axis])
                }
                (Class::Unknown, Class::Surface) => {
                    right_hit = right_hit.min(g.cells[b].returns.min[axis])
                }
                _ => {}
            }
        }
        let next = match (
            left.is_finite(),
            right.is_finite(),
            left_hit.is_finite(),
            right_hit.is_finite(),
        ) {
            (true, false, true, _) => left_hit.min(left - 0.0001),
            (true, false, _, _) => left - 0.0001,
            (false, true, _, true) => right_hit.max(right + 0.0001),
            (false, true, _, _) => right + 0.0001,
            (false, false, true, false) => left_hit,
            (false, false, false, true) => right_hit,
            _ => continue,
        };
        out[i] = next.clamp(out[i - 1] + 0.0001, out[i + 1] - 0.0001);
    }
    out
}
impl Rect {
    fn area(self) -> usize {
        self.w * self.h
    }
}

// Find a maximal all-supported rectangle with the histogram algorithm.
// A compact rectangular cover is useful to edit. Unlike a bounding box
// it also preserves a notch in an otherwise continuous surface.
fn largest(map: &[Class], width: usize, which: Class) -> Rect {
    let mut heights = vec![0usize; width + 1];
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(width);
    let mut best = Rect::default();
    for (y, row) in map.chunks_exact(width).enumerate() {
        for (x, c) in row.iter().enumerate() {
            heights[x] = if *c == which { heights[x] + 1 } else { 0 };
        }
        stack.clear();
        for (x, &height) in heights.iter().enumerate() {
            let mut start = x;
            while let Some(&(i, h)) = stack.last() {
                if h <= height {
                    break;
                }
                start = i;
                stack.pop();
                let r = Rect {
                    x: i,
                    y: y + 1 - h,
                    w: x - i,
                    h,
                };
                if (r.w.min(r.h) >= 2 || which != Class::Unknown) && r.area() > best.area() {
                    best = r;
                }
            }
            if height > 0 && stack.last().is_none_or(|&(_, h)| h < height) {
                stack.push((start, height))
            }
        }
    }
    best
}

fn extract_plane_patches(
    plane: usize,
    b: Basis,
    rays: &[Ray],
    owner: &[Option<usize>],
) -> (Vec<Patch>, Vec<Patch>, Vec<Patch>) {
    let mut patches = Vec::new();
    let mut openings = Vec::new();
    let mut unknown = Vec::new();
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    let mut count = 0usize;
    for (ray, &id) in rays.iter().zip(owner) {
        if id != Some(plane) {
            continue;
        }
        let p = b.project(ray.point);
        for i in 0..2 {
            lo[i] = lo[i].min(p[i]);
            hi[i] = hi[i].max(p[i]);
        }
        count += 1;
    }
    let span = [hi[0] - lo[0], hi[1] - lo[1]];
    if count < 32 || span.iter().any(|&s| s < 0.03) {
        return (patches, openings, unknown);
    }
    // Target ~49 rays per cell. Keep metric limits independent of
    // sample rate and cap memory even for sparse outdoor surveys.
    let pitch = (7. * (span[0] * span[1] / count as f64).sqrt())
        .max(span[0].min(span[1]) / 18.)
        .clamp(0.025, 0.2);
    let [w, h] = span.map(|s| (s / pitch).round().clamp(2., 160.) as usize);
    let step = [span[0] / w as f64, span[1] / h as f64];
    let mut cells: Vec<Cell> = (0..w * h).map(|_| Cell::default()).collect();
    let mut votes = vec![];
    for (r, &id) in rays.iter().zip(owner) {
        let hit = id == Some(plane);
        let point = if hit {
            r.point
        } else {
            let a = b.signed(r.origin);
            let d = b.signed(r.point);
            if a.abs() < 0.01 || d.abs() < 0.06 || a * d >= 0. {
                continue;
            }
            r.origin.lerp(r.point, a / (a - d))
        };
        let [x, y] = b.project(point);
        if x < lo[0] || y < lo[1] || x > hi[0] || y > hi[1] {
            continue;
        }
        let ix = (((x - lo[0]) / step[0]) as usize).min(w - 1);
        let iy = (((y - lo[1]) / step[1]) as usize).min(h - 1);
        let cell = &mut cells[iy * w + ix];
        if hit {
            cell.hits += 1;
            cell.returns.add(x, y);
        } else {
            cell.crossings += 1;
            cell.traversals.add(x, y);
        }
        votes.push((x, y, hit, r.view, b.signed(r.origin), r.rgb));
    }
    let mut row_bound = vec![(w, 0); h];
    let mut col_bound = vec![(h, 0); w];
    let mut map: Vec<_> = cells
        .iter()
        .enumerate()
        .map(|(i, c)| {
            if c.hits > 0 && c.crossings == 0 {
                let (x, y) = (i % w, i / w);
                row_bound[y].0 = row_bound[y].0.min(x);
                row_bound[y].1 = row_bound[y].1.max(x);
                col_bound[x].0 = col_bound[x].0.min(y);
                col_bound[x].1 = col_bound[x].1.max(y);
                Class::Surface
            } else if c.crossings > 0 {
                Class::Through
            } else {
                Class::Unknown
            }
        })
        .collect();
    for (i, c) in map.iter_mut().enumerate() {
        let (x, y) = (i % w, i / w);
        let (l, r) = row_bound[y];
        let (t, b) = col_bound[x];
        if *c != Class::Surface && !(l < x && x < r || t < y && y < b) {
            *c = Class::Skip;
        }
    }
    let g = Grid {
        width: w,
        height: h,
        map: &map,
        cells: &cells,
    };
    let axes = [0, 1].map(|axis| ruler(&g, axis, lo[axis], step[axis]));
    for class in [Class::Surface, Class::Through, Class::Unknown] {
        for _ in 0..24 {
            let rect = largest(&map, w, class);
            if rect.area() < 4 {
                break;
            }
            for y in rect.y..rect.y + rect.h {
                map[y * w + rect.x..y * w + rect.x + rect.w].fill(Class::Skip);
            }
            let x0 = axes[0][rect.x];
            let x1 = axes[0][rect.x + rect.w];
            let y0 = axes[1][rect.y];
            let y1 = axes[1][rect.y + rect.h];
            let mut views = BTreeSet::new();
            let mut sides = [false; 2];
            let mut n = 0;
            let mut rgbs: Vec<[u8; 3]> = Vec::new();
            if class != Class::Unknown {
                for &(x, y, hit, view, distance, rgb) in &votes {
                    if hit == (class == Class::Surface)
                        && x >= x0
                        && x <= x1
                        && y >= y0
                        && y <= y1
                    {
                        if distance.abs() > 0.015 {
                            sides[usize::from(distance > 0.)] = true;
                        }
                        if class == Class::Surface {
                            if let Some(c) = rgb {
                                rgbs.push(c);
                            }
                        }
                        views.insert(view);
                        n += 1;
                    }
                }
                if n < if class == Class::Surface { 32 } else { 8 } {
                    continue;
                }
            }
            let size = [x1 - x0, y1 - y0];
            // Reject razor-thin cross-section strips (e.g. 1.2 cm slab thickness rims
            // sliced by a perpendicular plane) while keeping thin Opening/Unknown gaps intact.
            if class == Class::Surface && size[0].min(size[1]) < 0.10 {
                continue;
            }
            let center = b.n * b.d + b.u * ((x1 + x0) / 2.) + b.v * ((y1 + y0) / 2.);
            let p = Patch {
                plane,
                center_m: center.to_array().map(round),
                u: b.u.to_array().map(round),
                v: b.v.to_array().map(round),
                size_m: size.map(round),
                rays: n,
                views: views.len(),
                toward_camera: match (class, sides) {
                    (Class::Surface, [true, false]) => Some((-b.n).to_array().map(round)),
                    (Class::Surface, [false, true]) => Some(b.n.to_array().map(round)),
                    _ => None,
                },
                color_rgb: if class == Class::Surface {
                    median_rgb(&rgbs)
                } else {
                    None
                },
            };
            match class {
                Class::Surface => patches.push(p),
                Class::Through => openings.push(p),
                Class::Unknown => unknown.push(p),
                Class::Skip => unreachable!(),
            }
        }
    }
    (patches, openings, unknown)
}

pub(super) fn extract(report: &mut DepthReport, rays: &[Ray]) {
    let frames: Vec<_> = report.planes.iter().map(Basis::new).collect();
    // A ray can support just one surface, even at wall/floor intersections.
    let owner: Vec<_> = rays
        .iter()
        .map(|r| {
            let mut assigned = None;
            let mut best = RANGE;
            for (i, f) in frames.iter().enumerate() {
                if let Some(b) = f {
                    let e = b.signed(r.point).abs();
                    if e < best {
                        assigned = Some(i);
                        best = e;
                    }
                }
            }
            assigned
        })
        .collect();

    let jobs: Vec<(usize, Basis)> = frames
        .into_iter()
        .enumerate()
        .filter_map(|(plane, f)| f.map(|b| (plane, b)))
        .collect();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(12)
        .max(1);

    let per_plane: Vec<(Vec<Patch>, Vec<Patch>, Vec<Patch>)> =
        if threads > 1 && jobs.len() >= 4 && rays.len() >= 1024 {
            let chunk = jobs.len().div_ceil(threads);
            let owner_ref = &owner;
            std::thread::scope(|s| {
                let handles: Vec<_> = jobs
                    .chunks(chunk)
                    .map(|slice| {
                        s.spawn(move || {
                            slice
                                .iter()
                                .map(|&(plane, b)| extract_plane_patches(plane, b, rays, owner_ref))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().unwrap())
                    .collect()
            })
        } else {
            jobs.iter()
                .map(|&(plane, b)| extract_plane_patches(plane, b, rays, &owner))
                .collect()
        };

    for (patches, openings, unknown) in per_plane {
        report.patches.extend(patches);
        report.openings.extend(openings);
        report.unknown.extend(unknown);
    }
    report.objects = extract_objects(report, rays, &owner);

    // Absorb small horizontal cap patches (e.g. flat circular top/bottom caps on scanned
    // columns, drums, or stools) into their owning ObjectProxy instead of emitting a floating
    // square architectural slab colliding through the column.
    if !report.objects.is_empty() {
        let mut absorbed_planes: BTreeSet<usize> = BTreeSet::new();
        let mut keep_patch = vec![true; report.patches.len()];
        for (pi, p) in report.patches.iter().enumerate() {
            let is_horiz = p.v[2].abs() > 0.99;
            if !is_horiz || p.size_m[0] > 1.05 || p.size_m[1] > 1.05 {
                continue;
            }
            let px0 = p.center_m[0] - p.size_m[0] * 0.5;
            let px1 = p.center_m[0] + p.size_m[0] * 0.5;
            let pz0 = p.center_m[2] - p.size_m[1] * 0.5;
            let pz1 = p.center_m[2] + p.size_m[1] * 0.5;
            let p_area = (p.size_m[0] * p.size_m[1]).max(1e-6);
            let py = p.center_m[1];
            for obj in &mut report.objects {
                let near_top = (py - obj.min_m[1]).abs() <= 0.18;
                let near_bot = (py - obj.max_m[1]).abs() <= 0.18;
                if !near_top && !near_bot {
                    continue;
                }
                let ox = (px1.min(obj.max_m[0] + 0.06) - px0.max(obj.min_m[0] - 0.06)).max(0.0);
                let oz = (pz1.min(obj.max_m[2] + 0.06) - pz0.max(obj.min_m[2] - 0.06)).max(0.0);
                if (ox * oz) >= p_area * 0.45 {
                    obj.min_m[1] = round(obj.min_m[1].min(py));
                    obj.max_m[1] = round(obj.max_m[1].max(py));
                    obj.rays += p.rays;
                    keep_patch[pi] = false;
                    absorbed_planes.insert(p.plane);
                    break;
                }
            }
        }
        if !absorbed_planes.is_empty() {
            let mut idx = 0usize;
            report.patches.retain(|_| {
                let keep = keep_patch[idx];
                idx += 1;
                keep
            });
            // Drop orphan unknown patches sitting on an absorbed object-cap plane inside the object.
            let objs = &report.objects;
            report.unknown.retain(|u| {
                if !absorbed_planes.contains(&u.plane) {
                    return true;
                }
                !objs.iter().any(|o| {
                    u.center_m[0] >= o.min_m[0] - 0.25
                        && u.center_m[0] <= o.max_m[0] + 0.25
                        && u.center_m[2] >= o.min_m[2] - 0.25
                        && u.center_m[2] <= o.max_m[2] + 0.25
                })
            });
        }
    }
}
