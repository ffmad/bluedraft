//! Build an embedded, foreground-only atlas. Visibility chooses eligible
//! frames, surface incidence and projected resolution select a sharp source.
//! Pick large supported charts, then move their cuts towards compatible colours.
mod balance;
mod charts;
use super::orbit_surface::Surface;
use super::*;
use glam::{Vec2, Vec3};
use image::{Rgb, RgbImage};

pub(super) struct Atlas {
    pub coverage: f64,
    pub balanced_pixels: u32,
    pub depth_coverage: f64,
    pub primary: Vec<u8>,
    pub depths: Vec<u16>,
    pub conflicts: Vec<u16>,
    pub gains: Vec<f32>,
    pub coords: Vec<[[f32; 2]; 3]>,
    pub image: RgbImage,
}
const NONE: u8 = 255;
type Scores = [f32; 16];

/// Compute a bounded log exposure graph from co-visible samples. Dark noise,
/// saturation and unsupported pairs have no vote. A single fixed gain per
/// camera changes broad exposure while keeping the original local detail.
fn exposure(pairs: &[Vec<f32>], count: usize) -> Vec<f32> {
    let mut edges = vec![];
    for a in 0..count {
        for b in a + 1..count {
            let values = &pairs[a * 16 + b];
            if values.len() < 24 {
                continue;
            }
            let mut v = values.clone();
            let n = v.len();
            let mid = *v.select_nth_unstable_by(n / 2, f32::total_cmp).1;
            let mut dev: Vec<_> = v.iter().map(|&x| (x - mid).abs()).collect();
            let mad = *dev.select_nth_unstable_by(n / 2, f32::total_cmp).1;
            if mad < 0.22 {
                edges.push((a, b, mid.clamp(-0.4, 0.4), (n as f32).sqrt().min(32.)))
            }
        }
    }
    let mut values = vec![0f32; count];
    for _ in 0..12 {
        let mut sum = vec![0.; count];
        let mut w = vec![1.; count];
        for &(a, b, d, weight) in &edges {
            sum[a] += weight * (values[b] + d);
            sum[b] += weight * (values[a] - d);
            w[a] += weight;
            w[b] += weight;
        }
        for i in 0..count {
            values[i] = 0.5 * (values[i] + sum[i] / w[i])
        }
    }
    values.iter().map(|x| x.clamp(-0.25, 0.25).exp()).collect()
}
fn apply(rgb: Rgb<u8>, gain: f32) -> Rgb<u8> {
    Rgb(rgb.0.map(|x| (x as f32 * gain + 0.5).clamp(0., 255.) as u8))
}
fn projected(s: &Sample, p: Vec3) -> Vec2 {
    s.project(p.as_dvec3()).0.as_vec2()
}
fn choose(score: &Scores) -> u8 {
    let mut best = 0.;
    let mut index = NONE;
    for (j, &v) in score.iter().enumerate() {
        if v > best {
            best = v;
            index = j as u8;
        }
    }
    index
}
/// Rasterize only selected triangles. Padding is copied from their accepted
/// colour samples, never the room behind them or unreferenced video frames.
fn stamp(
    rgb: &mut RgbImage,
    used: &mut [u8],
    s: &Sample,
    p: [Vec2; 3],
    base: [u32; 2],
    gain: f32,
    depth: Option<(&[f32], [f32; 3], f32)>,
) {
    let lo = p[0].min(p[1]).min(p[2]);
    let hi = p[0].max(p[1]).max(p[2]);
    let u = p[1] - p[0];
    let v = p[2] - p[0];
    let det = u.perp_dot(v);
    let w = rgb.width() as usize;
    if det.abs() < 1e-6 {
        return;
    }
    for y in (lo.y.floor() as u32).max(s.rect[1])..(hi.y.ceil() as u32).min(s.rect[3]) {
        for x in (lo.x.floor() as u32).max(s.rect[0])..(hi.x.ceil() as u32).min(s.rect[2]) {
            let d = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - p[0];
            let r = d.perp_dot(v) / det;
            let t = u.perp_dot(d) / det;
            if r.min(t).min(1. - r - t) < -0.10 {
                continue;
            }
            // Keep the margin for filtering inside the mask. Never stamp unseen background.
            let q = (base[0] + x - s.rect[0], base[1] + y - s.rect[1]);
            let slot = q.1 as usize * w + q.0 as usize;
            if used[slot] != 0 || s.mask[(x, y)][0] < 128 {
                continue;
            }
            if let Some((z, inv, tolerance)) = depth {
                let observed = z[(y * s.mask.width() + x) as usize];
                if observed > 0. && observed.is_finite() {
                    let here = ((1. - r - t) * inv[0] + r * inv[1] + t * inv[2]).recip();
                    if (observed - here).abs() > tolerance {
                        continue;
                    }
                }
            }
            rgb[q] = apply(s.fr.rgb[(x, y)], gain);
            used[slot] = if charts::interior(s.mask, x, y) { 1 } else { 2 };
        }
    }
}
// Two pixels at the fringe can contain a mix of foreground and floor.
// Pad those inwards from actual stamped interior samples. If no nearby
// interior exists (e.g. a thin leg), keep the observed pixel, not a hole.
fn trim(rgb: &mut RgbImage, used: &mut [u8]) {
    let w = rgb.width() as usize;
    let data = rgb.as_mut();
    for (k, chunk) in used.as_chunks::<8>().0.iter().enumerate() {
        if u64::from_ne_bytes(*chunk) & 0x0202020202020202 == 0 {
            continue;
        }
        for (j, &mark) in chunk.iter().enumerate() {
            if mark != 2 {
                continue;
            }
            let i = k * 8 + j;
            for h in [
                1,
                w,
                2,
                2 * w,
                w + 1,
                w - 1,
                2 * w + 1,
                2 * w - 1,
                w + 2,
                w - 2,
            ] {
                let src = if used[i + h] == 1 {
                    i + h
                } else if used[i - h] == 1 {
                    i - h
                } else {
                    continue;
                };
                data.copy_within(3 * src..3 * src + 3, 3 * i);
                break;
            }
        }
    }
}
fn extend(rgb: &mut RgbImage, used: &mut [u8]) {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let mut frontier = Vec::new();
    for (k, chunk) in used.chunks(8).enumerate() {
        if chunk.len() == 8 && chunk == [0; 8] {
            continue;
        }
        for (j, &mark) in chunk.iter().enumerate() {
            if mark == 0 {
                continue;
            }
            let i = k * 8 + j;
            if used[i - 1] == 0 || used[i + 1] == 0 || used[i - w] == 0 || used[i + w] == 0 {
                frontier.push(i)
            }
        }
    }
    let buf = rgb.as_mut();
    for _ in 0..5 {
        let mut next = Vec::new();
        for &i in &frontier {
            if i <= w || i + 1 >= w * (h - 1) || i % w == 0 || i % w + 1 == w {
                continue;
            }
            for j in [i - 1, i + 1, i - w, i + w] {
                if used[j] == 0 {
                    used[j] = 1;
                    buf.copy_within(3 * i..3 * i + 3, 3 * j);
                    next.push(j)
                }
            }
        }
        frontier = next;
    }
}
pub(super) fn bake(
    mesh: &Surface,
    samples: &[&Sample],
    views: &[View],
    radius: f64,
) -> Result<Atlas> {
    let vertices: Vec<_> = mesh
        .vertices
        .iter()
        .copied()
        .map(Vec3::from_array)
        .collect();
    let n = samples.len();
    ensure!(
        (1..=16).contains(&n) && views.len() == n,
        "invalid texture camera count"
    );
    let len = mesh.triangles.len();
    let quality = charts::quality(samples);
    let mut costs = vec![[0.; 16]; len];
    let mut areas = vec![0.; len];
    let mut depths = vec![0u16; len];
    let mut conflicts = vec![0u16; len];
    // Parallelize only independent projections. Each block writes to disjoint
    // slices. Reduce exposure votes and areas in camera/face order so even
    // changing the worker budget cannot change the selected charts.
    let evaluate = |first: usize,
                    costs: &mut [Scores],
                    areas: &mut [f32],
                    depths: &mut [u16],
                    conflicts: &mut [u16]| {
        let mut pairs: Vec<Vec<f32>> = (0..256).map(|_| Vec::new()).collect();
        for slot in 0..costs.len() {
            let idx = first + slot;
            let t = mesh.triangles[idx];
            let [a, b, c] = t.map(|v| vertices[v as usize]);
            let center = ((a + b + c) / 3.).as_dvec3();
            let normal = (b - a).cross(c - a);
            let da = normal.length() as f64;
            areas[slot] = da as f32;
            if mesh.support[idx] == 0 {
                continue;
            }
            let unit = normal.normalize_or_zero().as_dvec3();
            let mut score = [0f32; 16];
            let mut light = [0f32; 16];
            let mut supported = mesh.support[idx] & (u16::MAX >> (16 - n));
            while supported != 0 {
                let j = supported.trailing_zeros() as usize;
                supported &= supported - 1;
                let s = samples[j];
                let bit = 1u16 << j;
                let (uv, z) = s.project(center);
                if !inside(s.mask, uv) || z <= 0. {
                    continue;
                }
                let (x, y) = (uv.x as u32, uv.y as u32);
                if let Some(d) = views[j].depth {
                    let measured = d[(y * s.mask.width() + x) as usize];
                    if measured.is_finite() && measured > 0. {
                        if (z - measured as f64).abs() <= 0.035 * radius {
                            depths[slot] |= bit;
                        } else {
                            conflicts[slot] |= bit;
                            continue;
                        }
                    }
                }
                let facing = unit.dot((s.eye - center).normalize_or_zero());
                if facing <= 0.18 {
                    continue;
                }
                let q = facing * quality[j] / z.max(radius * 0.1);
                let margin = if charts::interior(s.mask, x, y) {
                    1.
                } else {
                    0.36
                };
                score[j] = q as f32 * margin * if depths[slot] & bit != 0 { 1.18 } else { 1. };
                if idx % 3 == 0 && facing >= 0.30 {
                    let l = s.fr.gray[(x, y)][0];
                    if (22..235).contains(&l) {
                        light[j] = (l as f32).ln();
                        for k in 0..j {
                            if light[k] != 0. {
                                pairs[k * 16 + j].push(light[j] - light[k]);
                            }
                        }
                    }
                }
            }

            costs[slot] = score;
        }
        pairs
    };
    let threads = super::super::workers(len.div_ceil(12000).clamp(1, 4));
    let pairs = if threads == 1 {
        evaluate(0, &mut costs, &mut areas, &mut depths, &mut conflicts)
    } else {
        let step = len.div_ceil(threads);
        std::thread::scope(|scope| {
            let mut jobs = Vec::new();
            let blocks = costs
                .chunks_mut(step)
                .zip(areas.chunks_mut(step))
                .zip(depths.chunks_mut(step))
                .zip(conflicts.chunks_mut(step));
            for (k, (((cs, ar), ds), xs)) in blocks.enumerate() {
                let compute = &evaluate;
                jobs.push(scope.spawn(move || compute(k * step, cs, ar, ds, xs)));
            }
            let mut results = jobs
                .into_iter()
                .map(|handle| handle.join().expect("texture projection worker"));
            let mut merged = results.next().expect("nonempty camera blocks");
            for block in results {
                for (dst, src) in merged.iter_mut().zip(block) {
                    dst.extend_from_slice(&src);
                }
            }
            merged
        })
    };
    let mut area = 0.;
    let mut area_photo = 0.;
    let mut area_z = 0.;
    for (idx, &a) in areas.iter().enumerate() {
        area += a as f64;
        if costs[idx][..n].iter().any(|&q| q > 0.) {
            area_photo += a as f64
        }
        if depths[idx] != 0 {
            area_z += a as f64
        }
    }
    ensure!(area.is_finite() && area > 0., "degenerate object area");
    let gains = exposure(&pairs, n);
    let primary = charts::assign(mesh, &vertices, &mut costs, &areas, samples, &gains);
    let cols = (n as f64).sqrt().ceil() as u32;
    let rows = (n as u32).div_ceil(cols);
    let width = samples.iter().map(|s| s.rect[2] - s.rect[0]).max().unwrap() + 16;
    let height = samples.iter().map(|s| s.rect[3] - s.rect[1]).max().unwrap() + 16;
    let (w, h) = (width * cols, height * rows + 16);
    let div = Vec2::new(w as f32, h as f32);
    let mut image = RgbImage::from_pixel(w, h, Rgb([145, 143, 139]));
    let mut used = vec![0; w as usize * h as usize];
    let mut coords = Vec::with_capacity(mesh.triangles.len());
    for (idx, &t) in mesh.triangles.iter().enumerate() {
        let source = primary[idx];
        if source == NONE {
            let uv = (Vec2::new(8., h as f32 - 8.) / div).to_array();
            coords.push([uv; 3]);
            continue;
        }
        let j = source as usize;
        let s = samples[j];
        let pv = t.map(|v| s.project(vertices[v as usize].as_dvec3()));
        let p = pv.map(|(xy, _)| xy.as_vec2());
        let tile = [
            width * (j as u32 % cols) + 8,
            height * (j as u32 / cols) + 8,
        ];
        let depth = views[j]
            .depth
            .map(|d| (d, pv.map(|(_, z)| z.recip() as f32), 0.035 * radius as f32));
        stamp(&mut image, &mut used, s, p, tile, gains[j], depth);
        let origin = Vec2::new(s.rect[0] as f32, s.rect[1] as f32);
        let extent = Vec2::new(
            (s.rect[2] - s.rect[0]) as f32,
            (s.rect[3] - s.rect[1]) as f32,
        );
        let offset = Vec2::new(tile[0] as f32, tile[1] as f32);
        coords
            .push(p.map(|v| (((v - origin).clamp(Vec2::ZERO, extent) + offset) / div).to_array()));
    }
    trim(&mut image, &mut used);
    let balanced_pixels = balance::balance(&mut image, &used, &coords, &primary, mesh, n);
    extend(&mut image, &mut used);
    Ok(Atlas {
        balanced_pixels,
        image,
        coords,
        primary,
        depths,
        conflicts,
        gains,
        coverage: (area_photo / area).clamp(0., 1.),
        depth_coverage: (area_z / area).clamp(0., 1.),
    })
}

pub(super) fn export(out: &Path, mesh: &Surface, atlas: &Atlas) -> Result<()> {
    crate::photo::save_observed_mesh(
        &out.join("object.glb"),
        &mesh.vertices,
        &mesh.triangles,
        &atlas.coords,
        &atlas.image,
    )
}
