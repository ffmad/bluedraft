//! Unroll the wall between the two height fields. Each quad is ruled
//! along Z. Its XY arc length and Z are intrinsic coordinates, including
//! around holes. A projected photograph has no area on these walls.
use super::*;
use crate::photo::export::RimChart;
use image::Rgb;

struct Edge {
    slot: usize,
    u: [f32; 2],
    verts: [usize; 4],
}

fn contours(mesh: &Mesh) -> Vec<Vec<Edge>> {
    // Follow the oriented front boundary, using mesh order for a deterministic seam.
    let mut next = vec![usize::MAX; mesh.xyz.len()];
    for s in mesh.rim.chunks_exact(3) {
        let slot = s[0] as usize - 1;
        next[mesh.idx[slot] as usize] = slot;
    }
    let mut result = Vec::new();
    for s in mesh.rim.chunks_exact(3) {
        let mut a = mesh.idx[s[0] as usize - 1] as usize;
        let mut edges = Vec::new();
        let mut u = 0.;
        while next[a] != usize::MAX {
            let slot = std::mem::replace(&mut next[a], usize::MAX);
            let verts = [0, 1, 2, 5].map(|j| mesh.idx[slot + j] as usize);
            let c = verts[3];
            let dist = (mesh.xyz[c] - mesh.xyz[a]).truncate().length().max(1e-5);
            edges.push(Edge {
                slot,
                u: [u, u + dist],
                verts,
            });
            u += dist;
            a = c;
        }
        if !edges.is_empty() {
            result.push(edges);
        }
    }
    result
}

#[derive(Clone, Copy)]
struct End {
    z: f32,
    color: Vec3,
    rough: f32,
}
impl End {
    fn at(m: &Mesh, i: usize, front_width: u32) -> Self {
        let [u, v] = m.uv[i];
        let x = ((u * (2 * front_width) as f32) as u32).min(2 * front_width - 1);
        let y = ((v * m.fabric.height() as f32) as u32).min(m.fabric.height() - 1);
        let color = Vec3::from_array(m.fabric.get_pixel(x, y).0.map(|c| c as f32));
        let rough = m.mr.as_ref().map_or(210., |m| m.get_pixel(x, y)[1] as f32);
        Self {
            z: m.xyz[i].z,
            color,
            rough,
        }
    }
    fn mix(self, r: Self, t: f32) -> Self {
        Self {
            z: self.z + (r.z - self.z) * t,
            color: self.color.lerp(r.color, t),
            rough: self.rough + (r.rough - self.rough) * t,
        }
    }
}

pub(in super::super) fn bake(mesh: &mut Mesh) -> Value {
    let mut paths = contours(mesh);
    if paths.is_empty() {
        return Value::Null;
    }
    let (w, h) = mesh.fabric.dimensions();
    let front_width = (w as f32 * 0.5 * mesh.profile.as_ref().map_or(1., |p| p.0)).round() as u32;
    let lo = mesh.xyz.iter().map(|p| p.z).fold(f32::INFINITY, f32::min);
    let hi = mesh
        .xyz
        .iter()
        .map(|p| p.z)
        .fold(f32::NEG_INFINITY, f32::max);
    let depth = (hi - lo).max(1e-4);
    let n = paths.len();
    let width = front_width as f32;
    let gap = (width / (4. * n as f32)).min(5.);
    let arc = paths.iter().map(|v| v.last().unwrap().u[1]).sum::<f32>();
    let density = ((width - 2. * gap * n as f32) / arc)
        .min(h.max(96) as f32 * 0.65 / depth)
        .min(256.);
    // Keep all inferred UVs within the existing horizontal provenance band.
    // Append only below the original images, preserving every observed texel.
    let extra = ((depth * density).ceil() as u32 + 12).div_ceil(8) * 8;
    let height = h + extra;
    let mut paint = RgbImage::from_pixel(w, height, Rgb([112, 112, 112]));
    imageops::replace(&mut paint, &mesh.fabric, 0, 0);
    let mut material = mesh.mr.as_ref().map(|orig| {
        let mut out = RgbImage::from_pixel(w, height, Rgb([255, 210, 0]));
        imageops::replace(&mut out, orig, 0, 0);
        out
    });
    let mut coords = vec![[[0.; 2]; 4]; mesh.rim.len() / 3];
    let mut x0 = width + gap;
    for edges in &mut paths {
        let first = x0;
        let span = edges.last().unwrap().u[1] * density;
        let mut ends = Vec::with_capacity(edges.len());
        for e in edges.iter_mut() {
            e.u = e.u.map(|s| x0 + density * s);
            let a = End::at(mesh, e.verts[0], front_width);
            let b = End::at(mesh, e.verts[1], front_width);
            ends.push([a, b]);
            let id = mesh.rim.binary_search(&((e.slot + 1) as u32)).unwrap() / 3;
            for j in 0..4 {
                let z = mesh.xyz[e.verts[j]].z;
                coords[id][j] = [
                    e.u[j / 2] / w as f32,
                    (h as f32 + 6. + density * (hi - z)) / height as f32,
                ];
            }
        }
        // Diffuse colour around each loop separately. The measured boundary
        // stays sharp at contact and loses fine markings deeper into the wall.
        let len = edges.len();
        let mut blurred = ends.clone();
        for offset in [1, 2, 4, 8] {
            if 2 * offset >= len {
                break;
            }
            let mut next = blurred.clone();
            for j in 0..len {
                for k in 0..2 {
                    next[j][k] = blurred[j][k].mix(
                        blurred[(j + len - offset) % len][k]
                            .mix(blurred[(j + offset) % len][k], 0.5),
                        0.5,
                    );
                }
            }
            blurred = next;
        }
        let mut q = 0;
        let right = (first + span + gap).ceil() as u32;
        for x in (first - gap).floor() as u32..right.min(2 * front_width) {
            let u = x as f32 + 0.5;
            while q + 1 < len && edges[q].u[1] < u {
                q += 1;
            }
            let [a, b] = edges[q].u;
            let t = ((u - a) / (b - a).max(1e-6)).clamp(0., 1.);
            let sample = |array: &[[End; 2]], j: usize| array[q][j].mix(array[(q + 1) % len][j], t);
            let f = sample(&ends, 0);
            let back = sample(&ends, 1);
            let soft = [sample(&blurred, 0), sample(&blurred, 1)];
            for y in h..height {
                let z = hi - ((y - h) as f32 + 0.5 - 6.) / density;
                let t = ((f.z - z) / (f.z - back.z).max(1e-6)).clamp(0., 1.);
                let blend = 4. * t * (1. - t);
                let c = f.mix(back, t).mix(soft[0].mix(soft[1], t), blend);
                paint.put_pixel(x, y, Rgb(c.color.to_array().map(|s| s.round() as u8)));
                if let Some(ref mut m) = material {
                    m.put_pixel(x, y, Rgb([255, c.rough.round() as u8, 0]));
                }
            }
        }
        x0 += span + gap * 2.;
    }
    mesh.fabric = paint;
    mesh.mr = material;
    mesh.wall = Some(RimChart {
        original_height: h as f32 / height as f32,
        coords,
    });
    json!({"source":"inferred","loops":n,"arc_length":arc,"texels_per_subject_width":density})
}
