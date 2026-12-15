//! Each covered patch borrows colour from one view. Holes are supported
//! boundaries, not polygons to cap. Keep a gutter around each atlas tile.
use super::{
    visibility::{nearest, Bounds, Grid, MAX_JUMP},
    *,
};

struct Patch {
    key: usize,
    min: [usize; 2],
    max: [usize; 2],
    faces: Vec<[usize; 3]>,
}
fn pixel(i: usize, w: usize) -> [usize; 2] {
    [i % w * STEP, i / w * STEP]
}

fn valid_tri(
    g: &Grid,
    k: &Lens,
    key: usize,
    tol: &[Bounds],
    direct: bool,
    tri: [usize; 3],
) -> bool {
    let v = &g.keys[key];
    let samples = &g.samples[key];
    let hits = &g.hits[key];
    let w_img = k.width as usize;
    let [a, b, c] = tri.map(|i| hits[i].pos.as_dvec3());
    let [za, zb, zc] = tri.map(|i| samples[i].z as f64);
    let lo = za.min(zb).min(zc);
    let hi = za.max(zb).max(zc);
    if hi > lo * (1. + MAX_JUMP) {
        return false;
    }
    let [fa, fb, fc] = [a, b, c].map(|p| (p - v.raw.camera.eye).length());
    let flo = fa.min(fb).min(fc);
    let fhi = fa.max(fb).max(fc);
    if fhi > flo * (1. + MAX_JUMP) {
        return false;
    }
    let px_step = STEP as f64 * lo / k.fx;
    let base_max_edge = 6.2 * px_step;
    let ext_max_edge = 11.5 * px_step;
    let edge2 = (b - a)
        .length_squared()
        .max((c - a).length_squared())
        .max((b - c).length_squared());
    if edge2 > ext_max_edge * ext_max_edge {
        return false;
    }
    let n = (b - a).cross(c - a);
    let mid = (a + b + c) / 3.;
    let eye = v.raw.camera.eye - mid;
    if n.length_squared() <= 1e-24 {
        return false;
    }
    let tri_n = n.normalize();
    let cos_inc = tri_n.dot(eye.normalize_or_zero());
    if cos_inc < 0.06 {
        return false;
    }
    let planar = tri.iter().all(|&i| {
        let vn = samples[i].normal;
        vn.length_squared() >= 0.25 && tri_n.dot(vn.as_dvec3()) >= 0.80
    });
    let stretched = edge2 > base_max_edge * base_max_edge;
    if stretched && (direct || !planar || cos_inc < 0.10 || hi > lo * 1.08 || fhi > flo * 1.08) {
        return false;
    }
    if !direct && (stretched || cos_inc < 0.25 || edge2 > (2.6 * px_step).powi(2)) {
        let mid_px = tri
            .into_iter()
            .map(|i| {
                let p = pixel(i, g.w);
                DVec2::new(p[0] as f64, p[1] as f64)
            })
            .sum::<DVec2>()
            / 3.;
        let mid_color = v.raw.color_at(mid_px);
        let mut support = 0.;
        let mut color_support = 0.;
        let mut veto = 0.;
        let mut front_support = 0.;
        for (j, other) in g.keys.iter().enumerate() {
            if j == key {
                continue;
            }
            let Some((p, z)) = other.raw.camera.project(k, mid) else {
                continue;
            };
            let obs = other.at(p, 0.08);
            if obs <= 0. {
                continue;
            }
            let limit = &tol[j];
            if obs > z * limit.veto {
                let near = nearest(&other.depth, w_img, p);
                if near > z * limit.veto {
                    veto += other.trust() * if near > z * 1.45 { 1.8 } else { 1. };
                    continue;
                }
            }
            if (obs - z).abs() <= limit.agree * obs.min(z) {
                support += other.trust();
                let col_ok = if g.changes {
                    exposure::color_matches(
                        mid_color,
                        other.raw.color_at(p),
                        g.pair_gain[key * g.keys.len() + j],
                    )
                } else {
                    (mid_color * v.gain - other.gain * other.raw.color_at(p))
                        .abs()
                        .max_element()
                        <= 48.
                };
                if col_ok {
                    color_support += other.trust();
                    let other_dir = (other.raw.camera.eye - mid).normalize_or_zero();
                    if tri_n.dot(other_dir).abs() >= 0.22 {
                        front_support += other.trust();
                    }
                }
            }
        }
        if veto > support
            || (stretched && (color_support <= 0. || veto > 0.))
            || (cos_inc < 0.20 && (color_support <= 0. || (!planar && front_support <= 0.)))
            || (cos_inc < 0.14 && (!planar || veto > 0.))
        {
            return false;
        }
    }
    true
}

fn quad_tris(
    samples: &[visibility::Sample],
    keep: [bool; 4],
    cells: [usize; 4],
    mut f: impl FnMut([usize; 3]),
) {
    let [a, b, c, d] = cells;
    match keep {
        [true, true, true, true]
            if (samples[a].z - samples[d].z).abs() <= (samples[b].z - samples[c].z).abs() =>
        {
            f([a, c, d]);
            f([a, d, b]);
        }
        [true, true, true, true] => {
            f([a, c, b]);
            f([b, c, d]);
        }
        [true, true, true, false] => f([a, c, b]),
        [false, true, true, true] => f([b, c, d]),
        [true, false, true, true] => f([a, c, d]),
        [true, true, false, true] => f([a, d, b]),
        _ => {}
    }
}

fn patch(g: &Grid, k: &Lens, key: usize, direct: bool) -> Option<Patch> {
    let v = &g.keys[key];
    let samples = &g.samples[key];
    let hits = &g.hits[key];
    let tol: Vec<_> = g
        .keys
        .iter()
        .map(|other| Bounds::between(v, other))
        .collect();
    let mut patch = Patch {
        key,
        min: [usize::MAX; 2],
        max: [0; 2],
        faces: vec![],
    };
    let mut emit = |tri: [usize; 3]| {
        // Mixed triangles belong only to the estimated layer. Avoid
        // coplanar duplicate patches where sparse anchors touch it.
        if direct != tri.iter().all(|&i| samples[i].direct) {
            return;
        }
        if !valid_tri(g, k, key, &tol, direct, tri) {
            return;
        }
        patch.faces.push(tri);
        for i in tri {
            for (axis, x) in pixel(i, g.w).into_iter().enumerate() {
                patch.min[axis] = patch.min[axis].min(x);
                patch.max[axis] = patch.max[axis].max(x);
            }
        }
    };
    for y in 0..g.h - 1 {
        for x in 0..g.w - 1 {
            let a = y * g.w + x;
            let cells = [a, a + 1, a + g.w, a + g.w + 1];
            // A view may borrow immediately adjacent confirmed samples
            // to close a one-cell ownership seam. Do not bridge unmapped space.
            if !cells
                .iter()
                .any(|&i| hits[i].owned && (samples[i].direct || !direct))
            {
                continue;
            }
            let keep = cells.map(|i| hits[i].valid && (samples[i].direct || !direct));
            quad_tris(samples, keep, cells, &mut emit);
        }
    }
    (!patch.faces.is_empty()).then_some(patch)
}

fn bake(g: &Grid, k: &Lens, direct: bool) -> Option<(Mesh, Value)> {
    let patches: Vec<_> = visibility::parallel(g.keys.len(), |key| patch(g, k, key, direct))
        .into_iter()
        .flatten()
        .collect();
    if patches.is_empty() {
        return None;
    }
    let cols = (patches.len() as f64).sqrt().ceil() as usize;
    let rows = patches.len().div_ceil(cols);
    let side = if direct && patches.iter().map(|p| p.faces.len()).sum::<usize>() < 1024 {
        512
    } else {
        1024
    };
    let cell = [side / cols, side / rows];
    let size = [cell[0] * cols, cell[1] * rows];
    let mut mesh = Mesh {
        name: if direct {
            "Survey triangulated surface"
        } else {
            "Survey inferred surface"
        },
        fabric: RgbImage::from_pixel(size[0] as u32, size[1] as u32, image::Rgb([40; 3])),
        ..Default::default()
    };
    let mut frames = vec![];
    const BORDER: usize = 4;
    for (i, p) in patches.into_iter().enumerate() {
        let v = &g.keys[p.key];
        frames.push(v.raw.index);
        let anchor = [i % cols * cell[0], i / cols * cell[1]];
        let span = [0, 1].map(|j| p.max[j] - p.min[j]);
        let scale = [0, 1]
            .map(|j| (cell[j] - 2 * BORDER) as f64 / (span[j] + 1) as f64)
            .into_iter()
            .fold(1., f64::min);
        let target = span.map(|v| (((v + 1) as f64 * scale) as usize).max(2));
        let coord = |j: usize, x: usize| {
            p.min[j] as f64
                + x.saturating_sub(BORDER).min(target[j] - 1) as f64 * span[j] as f64
                    / (target[j] - 1) as f64
        };
        for y in 0..target[1] + 2 * BORDER {
            for x in 0..target[0] + 2 * BORDER {
                let rgb = v.gain * v.raw.color_at(DVec2::new(coord(0, x), coord(1, y)));
                let value = image::Rgb(rgb.to_array().map(|c| c.round() as u8));
                mesh.fabric
                    .put_pixel((anchor[0] + x) as u32, (anchor[1] + y) as u32, value);
            }
        }
        let mut ids = vec![u32::MAX; g.w * g.h];
        for tri in p.faces {
            for i in tri {
                if ids[i] == u32::MAX {
                    let xy = pixel(i, g.w);
                    let uv = [0, 1].map(|j| {
                        let f = (xy[j] - p.min[j]) as f64 / span[j].max(1) as f64;
                        (((anchor[j] + BORDER) as f64 + f * (target[j] - 1) as f64 + 0.5)
                            / size[j] as f64) as f32
                    });
                    ids[i] = mesh.point(g.hits[p.key][i].pos, uv);
                }
                mesh.idx.push(ids[i]);
            }
        }
    }
    let meta = json!({"provenance":if direct{"triangulated_video"}else{"inferred_multiview_depth"},
        "depth_tested":true,"relative_scale":true,"appearance":"observed_rgb_with_lighting","frames":frames,
        "triangles":mesh.idx.len()/3,"vertices":mesh.xyz.len()});
    Some((mesh, meta))
}

pub(super) fn layers(g: &Grid, k: &Lens) -> Vec<(Mesh, Value)> {
    let available = g.samples.iter().flatten().filter(|s| s.z > 0.).count();
    let confirmed = g.hits.iter().flatten().filter(|s| s.valid).count();
    if confirmed * 25 < available {
        return vec![];
    }
    let mut layers: Vec<_> = [true, false]
        .into_iter()
        .filter_map(|direct| bake(g, k, direct))
        .collect();
    if layers.iter().map(|(m, _)| m.idx.len()).sum::<usize>() < 750 {
        layers.clear();
    }
    layers
}
