//! Select the visible part of the registered +X photograph. A row envelope
//! cannot tell a recess that is visible from an occluded one.
use super::*;
use glam::Vec2;

struct Depth {
    w: usize,
    h: usize,
    front: Vec<f32>,
}

impl Depth {
    fn new(aspect: f32) -> Self {
        let w = (320. * aspect).clamp(128., 384.) as usize;
        let h = (320. / aspect).clamp(128., 384.) as usize;
        Self {
            w,
            h,
            front: vec![f32::NEG_INFINITY; w * h],
        }
    }

    // Pixel centres. X on the camera is -Z in the mesh, top is +Y.
    fn pixel(&self, v: Vec3) -> Vec2 {
        Vec2::new(v.x * self.w as f32 - 0.5, v.y * self.h as f32 - 0.5)
    }

    fn cover(&mut self, t: [Vec3; 3]) {
        let [a, b, c] = t.map(|p| self.pixel(p));
        let e = b - a;
        let f = c - a;
        let det = e.perp_dot(f);
        if det.abs() < 1e-8 {
            return;
        }
        let lo = a.min(b).min(c).ceil();
        let hi = a.max(b).max(c).floor();
        let (du, dv) = (t[1].z - t[0].z, t[2].z - t[0].z);
        for y in lo.y as usize..=(hi.y as usize).min(self.h - 1) {
            for x in lo.x as usize..=(hi.x as usize).min(self.w - 1) {
                let p = Vec2::new(x as f32, y as f32) - a;
                let u = p.perp_dot(f) / det;
                let v = e.perp_dot(p) / det;
                if u >= -1e-5 && v >= -1e-5 && u + v <= 1.00001 {
                    let index = y * self.w + x;
                    self.front[index] = self.front[index].max(t[0].z + u * du + v * dv);
                }
            }
        }
    }
    fn visible(&self, p: Vec3, tol: f32) -> bool {
        let pt = self.pixel(p).round();
        let i = (pt.y as usize).min(self.h - 1) * self.w + (pt.x as usize).min(self.w - 1);
        p.z + tol >= self.front[i]
    }
}

pub(in crate::photo) fn attach(m: &mut Mesh, side: &Subject, limits: [f32; 2]) -> Result<()> {
    let b = volume::bounds(&side.mask)?;
    let face = volume::projection(&side.image, &side.mask, b, false);
    let (w, h) = m.fabric.dimensions();
    let (sw, sh) = face.dimensions();
    let mut atlas = RgbImage::new(w + sw, h);
    imageops::replace(&mut atlas, &m.fabric, 0, 0);
    let face = imageops::resize(&face, sw, h, imageops::FilterType::Triangle);
    imageops::replace(&mut atlas, &face, w as i64, 0);
    let near = limits[1];
    let depth = (near - limits[0]).max(1e-6);
    let split = w as f32 / (w + sw) as f32;
    let (sx, sy) = ((sw - 16) as f32, (sh - 16) as f32);
    let (bottom, top) = m
        .xyz
        .iter()
        .map(|p| p.y)
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), y| {
            (l.min(y), h.max(y))
        });
    let height = (top - bottom).max(1e-6);
    let projected: Vec<_> = m
        .xyz
        .iter()
        .map(|v| Vec3::new((near - v.z) / depth, (top - v.y) / height, v.x))
        .collect();
    let mut zbuf = Depth::new(sx / sy);
    for idx in m.idx.chunks_exact(3) {
        zbuf.cover([0, 1, 2].map(|k| projected[idx[k] as usize]));
    }
    let mut uv = Vec::new();
    let hull = m.sampled_volume;
    let mut primary = Depth::new(1. / height);
    let cam = |p: Vec3| Vec3::new(p.x + 0.5, (top - p.y) / height, p.z);
    if hull {
        for f in m.idx.chunks_exact(3) {
            primary.cover([0, 1, 2].map(|k| cam(m.xyz[f[k] as usize])));
        }
    }
    let pitch = depth / zbuf.w as f32 + height / zbuf.h as f32;
    for (face, idx) in m.idx.chunks_exact(3).enumerate() {
        let [a, c, d] = [0, 1, 2].map(|k| m.xyz[idx[k] as usize]);
        let n = (c - a).cross(d - a).normalize_or_zero();
        let visible_front =
            !hull || (n.z > 0.11 && primary.visible(cam((a + c + d) / 3.), 0.004 / n.z.max(0.35)));
        if !visible_front {
            // Reuse only the diffuse inferred chart on unseen triangles.
            // Shear across the dominant projected axis at grazing angles.
            for k in 0..3 {
                let p = m.xyz[idx[k] as usize];
                let [s, t] = m.uv[idx[k] as usize];
                let mut v = Vec2::new(s, t);
                if n.z.abs() < 0.25 {
                    let dz = (p.z / depth) * 0.045;
                    let sign = if n.z < 0. { -1. } else { 1. };
                    let f = if n.x.abs() > n.y.abs() {
                        Vec2::new(-0.5 * n.x.signum(), 0.)
                    } else {
                        Vec2::new(0., n.y.signum())
                    };
                    v = (v - Vec2::new(0.25, 0.5)) * 0.95 + Vec2::new(0.25, 0.5) + f * (dz * sign);
                }
                uv.push((face * 3 + k, [(v.x + 0.5) * split, v.y]));
            }
        }
        // At similar foreshortening prefer the primary. Its projection
        // fixed the geometry and avoids breaking continuous detail.
        if n.x < 0.23 || visible_front && n.x < 2.6 * n.z {
            continue;
        }
        let tri = [0, 1, 2].map(|k| projected[idx[k] as usize]);
        let centre = tri.iter().copied().sum::<Vec3>() / 3.;
        let mx = b[0] + (centre.x * sx) as u32;
        let my = b[1] + (centre.y * sy) as u32;
        if mx >= b[2] || my >= b[3] || side.mask.get_pixel(mx, my)[0] < 128 {
            continue;
        }
        let tol = pitch * 0.6 / n.x;
        if !zbuf.visible(centre, tol)
            || tri
                .iter()
                .any(|q| !zbuf.visible(centre.lerp(*q, 0.65), tol))
        {
            continue;
        }
        if !visible_front {
            uv.truncate(uv.len() - 3);
        }
        for (k, p) in tri.iter().enumerate() {
            uv.push((
                face * 3 + k,
                [
                    (w as f32 + 8. + sx * p.x) / (w + sw) as f32,
                    (8. + sy * p.y) / sh as f32,
                ],
            ));
        }
    }
    m.fabric = atlas;
    m.profile = Some((split, uv));
    Ok(())
}
