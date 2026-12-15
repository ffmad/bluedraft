//! Comprehensive unit tests & clean-vs-noisy synthetic evaluation suite for `orbit_surface`.
//!
//! Uses exact analytical ray-marching through real pinhole `[[f64; 4]; 3]` projection matrices
//! (Y-up world, pixel centers `(i+0.5, j+0.5)`, `v` down) with zero external datasets/weights.

use bluedraft_spatial::video::orbit_surface::{reconstruct, Surface, View};
use glam::{DMat3, DVec3, Vec2, Vec3};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Deterministic PRNG + analytical SDF primitives (pure procedural test shapes)
// ---------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }
}

/// Signed distance (`< 0` inside, `> 0` outside — standard CSG SDF convention for raymarching).
fn sd_box(p: DVec3, center: DVec3, half: DVec3) -> f64 {
    let q = (p - center).abs() - half;
    q.max(DVec3::ZERO).length() + q.x.max(q.y.max(q.z)).min(0.0)
}

fn sd_cylinder_y(p: DVec3, cx: f64, cz: f64, y0: f64, y1: f64, r: f64) -> f64 {
    let d_rad = (p.x - cx).hypot(p.z - cz) - r;
    let cy = 0.5 * (y0 + y1);
    let hy = 0.5 * (y1 - y0);
    let d_y = (p.y - cy).abs() - hy;
    d_rad.max(0.0).hypot(d_y.max(0.0)) + d_rad.max(d_y).min(0.0)
}

fn sd_torus_z(p: DVec3, center: DVec3, major_r: f64, minor_r: f64) -> f64 {
    let q = p - center;
    let ring = q.x.hypot(q.y) - major_r;
    ring.hypot(q.z) - minor_r
}

/// Shape 1: Hollow thick-walled vessel with open top cavity (`y in [0.012, 0.090]`, `r < 0.036`)
/// and genus-1 curved loop handle on `+X`.
fn sdf_hollow_vessel(p: DVec3) -> f64 {
    let outer = sd_cylinder_y(p, 0.0, 0.0, 0.0, 0.090, 0.045);
    // Open interior cavity extending past top rim so top is completely open.
    let cavity = sd_cylinder_y(p, 0.0, 0.0, 0.012, 0.120, 0.036);
    let cup_body = outer.max(-cavity);
    // Curved loop handle protruding on +X, trimmed so it never intrudes into the hollow cavity.
    let handle_ring = sd_torus_z(p, DVec3::new(0.045, 0.048, 0.0), 0.022, 0.0055);
    let handle_clip = handle_ring.max(0.039 - p.x);
    cup_body.min(handle_clip)
}

/// Shape 2: Thin-legged chair with 4 separate legs, wide under-seat air gaps, and 2 slatted backrest gaps.
fn sdf_legged_chair(p: DVec3) -> f64 {
    let seat = sd_box(p, DVec3::new(0.0, 0.44, 0.0), DVec3::new(0.20, 0.022, 0.18));
    let mut d = seat;
    for &sx in &[-0.165, 0.165] {
        for &sz in &[-0.145, 0.145] {
            let leg = sd_box(p, DVec3::new(sx, 0.21, sz), DVec3::new(0.019, 0.21, 0.019));
            d = d.min(leg);
        }
    }
    // Backrest side posts
    for &sx in &[-0.165, 0.165] {
        let post = sd_box(
            p,
            DVec3::new(sx, 0.65, -0.155),
            DVec3::new(0.019, 0.21, 0.019),
        );
        d = d.min(post);
    }
    // Two horizontal backrest slats leaving open slots between seat/slat1 and slat1/slat2
    let slat1 = sd_box(
        p,
        DVec3::new(0.0, 0.61, -0.155),
        DVec3::new(0.165, 0.028, 0.014),
    );
    let slat2 = sd_box(
        p,
        DVec3::new(0.0, 0.80, -0.155),
        DVec3::new(0.165, 0.032, 0.014),
    );
    d.min(slat1).min(slat2)
}

/// Shape 3 (generalization control): Slotted L-bracket with recessed pocket & through-bore.
fn sdf_slotted_bracket(p: DVec3) -> f64 {
    let base = sd_box(
        p,
        DVec3::new(0.0, 0.015, 0.0),
        DVec3::new(0.075, 0.015, 0.060),
    );
    let wall = sd_box(
        p,
        DVec3::new(0.0, 0.065, -0.045),
        DVec3::new(0.075, 0.065, 0.015),
    );
    let body = base.min(wall);
    // Through-bore along Z through the vertical wall
    let bore_r = (p.x).hypot(p.y - 0.075) - 0.022;
    let bore_z = (p.z + 0.045).abs() - 0.035;
    let bore = bore_r.max(0.0).hypot(bore_z.max(0.0)) + bore_r.max(bore_z).min(0.0);
    // Recessed pocket on base top
    let pocket = sd_box(
        p,
        DVec3::new(0.0, 0.026, 0.015),
        DVec3::new(0.035, 0.014, 0.022),
    );
    body.max(-bore).max(-pocket)
}

// ---------------------------------------------------------------------------
// Exact pinhole camera construction, raymarch renderer, noise injection & IoU scorer
// ---------------------------------------------------------------------------

struct CamSpec {
    eye: DVec3,
    right: DVec3,
    down: DVec3,
    forward: DVec3,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    width: usize,
    height: usize,
}

impl CamSpec {
    fn look_at(eye: DVec3, target: DVec3, fov_deg: f64, width: usize, height: usize) -> Self {
        let forward = (target - eye).normalize();
        let world_up = if forward.y.abs() > 0.99 {
            DVec3::NEG_Z
        } else {
            DVec3::Y
        };
        let right = forward.cross(world_up).normalize();
        let up = right.cross(forward).normalize();
        let down = -up;
        let max_dim = width.max(height) as f64;
        let f = (0.5 * max_dim) / (0.5 * fov_deg.to_radians()).tan();
        Self {
            eye,
            right,
            down,
            forward,
            fx: f,
            fy: f,
            cx: width as f64 * 0.5,
            cy: height as f64 * 0.5,
            width,
            height,
        }
    }

    fn projection(&self) -> [[f64; 4]; 3] {
        // X_cam = [right, down, forward]^T * (X - eye)
        let r0 = self.right;
        let r1 = self.down;
        let r2 = self.forward;
        let tx = -r0.dot(self.eye);
        let ty = -r1.dot(self.eye);
        let tz = -r2.dot(self.eye);
        [
            [
                self.fx * r0.x + self.cx * r2.x,
                self.fx * r0.y + self.cx * r2.y,
                self.fx * r0.z + self.cx * r2.z,
                self.fx * tx + self.cx * tz,
            ],
            [
                self.fy * r1.x + self.cy * r2.x,
                self.fy * r1.y + self.cy * r2.y,
                self.fy * r1.z + self.cy * r2.z,
                self.fy * ty + self.cy * tz,
            ],
            [r2.x, r2.y, r2.z, tz],
        ]
    }

    /// Perturb camera orbit pose by azimuth/elevation/in-plane-roll noise (deg).
    fn with_pose_noise(&self, target: DVec3, daz_deg: f64, del_deg: f64, droll_deg: f64) -> Self {
        let offset = self.eye - target;
        let ry = DMat3::from_rotation_y(daz_deg.to_radians());
        let off_az = ry * offset;
        let horiz_axis = off_az.cross(DVec3::Y).normalize_or_zero();
        let off_rot = if horiz_axis.length_squared() > 0.5 {
            glam::DQuat::from_axis_angle(horiz_axis, del_deg.to_radians()) * off_az
        } else {
            off_az
        };
        let new_eye = target + off_rot;
        let mut c = Self::look_at(new_eye, target, 42.0, self.width, self.height);
        // Preserve exact original focal length and apply small in-plane roll only (not world Z).
        c.fx = self.fx;
        c.fy = self.fy;
        let cr = droll_deg.to_radians().cos();
        let sr = droll_deg.to_radians().sin();
        let nr = c.right * cr + c.down * sr;
        let nd = -c.right * sr + c.down * cr;
        c.right = nr;
        c.down = nd;
        c
    }
}

/// Sphere-trace an analytical SDF through `cam` to produce ground-truth mask + axial depth `p2`.
fn render_sdf_view<F: Fn(DVec3) -> f64>(cam: &CamSpec, sdf: &F, t_max: f64) -> (Vec<u8>, Vec<f32>) {
    let n = cam.width * cam.height;
    let mut mask = vec![0u8; n];
    let mut depth = vec![0.0f32; n];
    for j in 0..cam.height {
        let ny = ((j as f64 + 0.5) - cam.cy) / cam.fy;
        for i in 0..cam.width {
            let nx = ((i as f64 + 0.5) - cam.cx) / cam.fx;
            let dir = (cam.forward + cam.right * nx + cam.down * ny).normalize();
            let cos_ax = dir.dot(cam.forward);
            let mut t = 0.01;
            let mut hit = false;
            for _ in 0..80 {
                let p = cam.eye + dir * t;
                let d = sdf(p);
                if d < 1e-4 {
                    hit = true;
                    break;
                }
                t += d.max(1e-4);
                if t > t_max {
                    break;
                }
            }
            if hit {
                let idx = j * cam.width + i;
                mask[idx] = 255;
                depth[idx] = (t * cos_ax) as f32;
            }
        }
    }
    (mask, depth)
}

/// Apply morphological erosion (`radius < 0`) or dilation (`radius > 0`) in pixels to simulate mask noise.
fn morph_mask(mask: &[u8], w: usize, h: usize, radius: i32) -> Vec<u8> {
    if radius == 0 {
        return mask.to_vec();
    }
    let r = radius.abs();
    let r2 = r * r;
    let dilate = radius > 0;
    let mut out = vec![0u8; w * h];
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let mut acc = !dilate;
            'outer: for dy in -r..=r {
                let ny = y + dy;
                if ny < 0 || ny >= h as i32 {
                    if !dilate {
                        acc = false;
                        break;
                    }
                    continue;
                }
                for dx in -r..=r {
                    if dx * dx + dy * dy > r2 {
                        continue;
                    }
                    let nx = x + dx;
                    if nx < 0 || nx >= w as i32 {
                        if !dilate {
                            acc = false;
                            break 'outer;
                        }
                        continue;
                    }
                    let inside = mask[ny as usize * w + nx as usize] >= 128;
                    if dilate && inside {
                        acc = true;
                        break 'outer;
                    }
                    if !dilate && !inside {
                        acc = false;
                        break 'outer;
                    }
                }
            }
            out[y as usize * w + x as usize] = if acc { 255 } else { 0 };
        }
    }
    out
}

/// Rasterize reconstructed `Surface` through exact pinhole `cam` into binary silhouette mask.
fn render_surface_mask(surf: &Surface, cam: &CamSpec) -> Vec<u8> {
    let p = cam.projection();
    let w = cam.width;
    let h = cam.height;
    let mut proj = vec![(0.0f32, 0.0f32, -1.0f32); surf.vertices.len()];
    for (i, v) in surf.vertices.iter().enumerate() {
        let (x, y, z) = (v[0] as f64, v[1] as f64, v[2] as f64);
        let p2 = p[2][0] * x + p[2][1] * y + p[2][2] * z + p[2][3];
        if p2 > 1e-6 {
            let p0 = p[0][0] * x + p[0][1] * y + p[0][2] * z + p[0][3];
            let p1 = p[1][0] * x + p[1][1] * y + p[1][2] * z + p[1][3];
            proj[i] = ((p0 / p2) as f32, (p1 / p2) as f32, p2 as f32);
        }
    }
    let mut mask = vec![0u8; w * h];
    for &[a, b, c] in &surf.triangles {
        let p0 = proj[a as usize];
        let p1 = proj[b as usize];
        let p2 = proj[c as usize];
        if p0.2 <= 0.0 || p1.2 <= 0.0 || p2.2 <= 0.0 {
            continue;
        }
        let va = Vec2::new(p0.0, p0.1);
        let vb = Vec2::new(p1.0, p1.1);
        let vc = Vec2::new(p2.0, p2.1);
        let e0 = vb - va;
        let e1 = vc - va;
        let det = e0.perp_dot(e1);
        if det.abs() < 1e-7 {
            continue;
        }
        let inv = 1.0 / det;
        let x0 = va.x.min(vb.x).min(vc.x).floor().max(0.0) as isize;
        let x1 = va.x.max(vb.x).max(vc.x).ceil().min((w - 1) as f32) as isize;
        let y0 = va.y.min(vb.y).min(vc.y).floor().max(0.0) as isize;
        let y1 = va.y.max(vb.y).max(vc.y).ceil().min((h - 1) as f32) as isize;
        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            let row = y as usize * w;
            for x in x0..=x1 {
                let q = Vec2::new(x as f32 + 0.5, py) - va;
                let u = q.perp_dot(e1) * inv;
                let v = e0.perp_dot(q) * inv;
                if u >= -1e-4 && v >= -1e-4 && u + v <= 1.0001 {
                    mask[row + x as usize] = 255;
                }
            }
        }
    }
    mask
}

fn mask_iou(a: &[u8], b: &[u8]) -> f64 {
    let mut inter = 0usize;
    let mut union = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xa = x >= 128;
        let yb = y >= 128;
        inter += usize::from(xa && yb);
        union += usize::from(xa || yb);
    }
    if union == 0 {
        1.0
    } else {
        inter as f64 / union as f64
    }
}

/// Ray-parity inside-mesh test along `+X` (with tiny irrational Y/Z jitter to avoid edge hits).
fn point_inside_mesh(surf: &Surface, pt: Vec3) -> bool {
    let o = pt + Vec3::new(0.0, 1.317e-5, 2.719e-5);
    let mut hits = 0usize;
    for &[a, b, c] in &surf.triangles {
        let v0 = Vec3::from_array(surf.vertices[a as usize]);
        let v1 = Vec3::from_array(surf.vertices[b as usize]);
        let v2 = Vec3::from_array(surf.vertices[c as usize]);
        // Fast YZ bbox reject
        if o.y < v0.y.min(v1.y).min(v2.y)
            || o.y > v0.y.max(v1.y).max(v2.y)
            || o.z < v0.z.min(v1.z).min(v2.z)
            || o.z > v0.z.max(v1.z).max(v2.z)
        {
            continue;
        }
        // Möller–Trumbore for ray dir = (+1, 0, 0)
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let h = Vec3::new(0.0, -e2.z, e2.y); // dir x e2
        let det = e1.dot(h);
        if det.abs() < 1e-12 {
            continue;
        }
        let inv = 1.0 / det;
        let s = o - v0;
        let u = s.dot(h) * inv;
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = s.cross(e1);
        let v = q.x * inv; // dir . q
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let t = e2.dot(q) * inv;
        if t > 0.0 {
            hits += 1;
        }
    }
    hits % 2 == 1
}

fn signed_volume(surf: &Surface) -> f64 {
    let mut vol = 0.0;
    for &[a, b, c] in &surf.triangles {
        let v0 = DVec3::from_array(surf.vertices[a as usize].map(f64::from));
        let v1 = DVec3::from_array(surf.vertices[b as usize].map(f64::from));
        let v2 = DVec3::from_array(surf.vertices[c as usize].map(f64::from));
        vol += v0.dot(v1.cross(v2)) / 6.0;
    }
    vol
}

fn make_orbit_cams(
    target: DVec3,
    radius: f64,
    az_el_deg: &[(f64, f64)],
    fov_deg: f64,
    size: usize,
) -> Vec<CamSpec> {
    az_el_deg
        .iter()
        .map(|&(az, el)| {
            let a = az.to_radians();
            let e = el.to_radians();
            let eye = target
                + DVec3::new(
                    radius * e.cos() * a.sin(),
                    radius * e.sin(),
                    radius * e.cos() * a.cos(),
                );
            CamSpec::look_at(eye, target, fov_deg, size, size)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Unit tests: contract validation, winding, support semantics, edge cases
// ---------------------------------------------------------------------------

#[test]
fn validates_inputs_and_rejects_bad_configs() {
    let w = 32;
    let h = 32;
    let mask = vec![255u8; w * h];
    let cam0 = CamSpec::look_at(DVec3::new(0.0, 0.0, 1.0), DVec3::ZERO, 45.0, w, h);
    let cam1 = CamSpec::look_at(DVec3::new(1.0, 0.0, 0.0), DVec3::ZERO, 45.0, w, h);
    let p0 = cam0.projection();
    let p1 = cam1.projection();

    // < 2 views
    let v0 = View {
        width: w,
        height: h,
        mask: &mask,
        projection: p0,
        weight: 1.0,
        depth: None,
    };
    assert!(reconstruct(&[v0], [-0.2; 3], [0.2; 3], 24).is_err());

    // Duplicate projection (including scaled 2.0 * P0)
    let mut p0_scaled = p0;
    for row in &mut p0_scaled {
        for val in row {
            *val *= 2.0;
        }
    }
    let dup_views = [
        View {
            width: w,
            height: h,
            mask: &mask,
            projection: p0,
            weight: 1.0,
            depth: None,
        },
        View {
            width: w,
            height: h,
            mask: &mask,
            projection: p0_scaled,
            weight: 1.0,
            depth: None,
        },
    ];
    assert!(reconstruct(&dup_views, [-0.2; 3], [0.2; 3], 24).is_err());

    // > 16 views rejected
    let many_cams = make_orbit_cams(
        DVec3::ZERO,
        1.0,
        &(0..17).map(|i| (i as f64 * 20.0, 15.0)).collect::<Vec<_>>(),
        45.0,
        w,
    );
    let many_views: Vec<View<'_>> = many_cams
        .iter()
        .map(|c| View {
            width: w,
            height: h,
            mask: &mask,
            projection: c.projection(),
            weight: 1.0,
            depth: None,
        })
        .collect();
    assert!(reconstruct(&many_views, [-0.2; 3], [0.2; 3], 24).is_err());

    // Bad weight
    let bad_w = [
        View {
            width: w,
            height: h,
            mask: &mask,
            projection: p0,
            weight: 0.0,
            depth: None,
        },
        View {
            width: w,
            height: h,
            mask: &mask,
            projection: p1,
            weight: 1.0,
            depth: None,
        },
    ];
    assert!(reconstruct(&bad_w, [-0.2; 3], [0.2; 3], 24).is_err());

    // Bad depth length
    let short_depth = vec![1.0f32; 10];
    let bad_d = [
        View {
            width: w,
            height: h,
            mask: &mask,
            projection: p0,
            weight: 1.0,
            depth: Some(&short_depth),
        },
        View {
            width: w,
            height: h,
            mask: &mask,
            projection: p1,
            weight: 1.0,
            depth: None,
        },
    ];
    assert!(reconstruct(&bad_d, [-0.2; 3], [0.2; 3], 24).is_err());
}

#[test]
fn sphere_outward_winding_scaled_projection_and_support_semantics() {
    let sdf = |p: DVec3| p.length() - 0.12;
    let cams = make_orbit_cams(
        DVec3::ZERO,
        0.55,
        &[
            (0.0, 0.0),
            (90.0, 0.0),
            (180.0, 0.0),
            (270.0, 0.0),
            (45.0, 45.0),
            (225.0, 45.0),
        ],
        42.0,
        128,
    );
    let renders: Vec<_> = cams.iter().map(|c| render_sdf_view(c, &sdf, 2.0)).collect();
    // Scale view 0 projection & depth by 2.5x AND inject NaN/0 missing depth pixels to prove robustness.
    let mut p0 = cams[0].projection();
    for row in &mut p0 {
        for val in row {
            *val *= 2.5;
        }
    }
    let mut d0: Vec<f32> = renders[0]
        .1
        .iter()
        .map(|&z| if z > 0.0 { z * 2.5 } else { 0.0 })
        .collect();
    for (i, d) in d0.iter_mut().enumerate() {
        if i % 11 == 0 {
            *d = f32::NAN;
        } else if i % 13 == 0 {
            *d = 0.0;
        }
    }

    let mut views = Vec::new();
    for (i, c) in cams.iter().enumerate() {
        let proj = if i == 0 { p0 } else { c.projection() };
        let depth = if i == 0 {
            Some(d0.as_slice())
        } else {
            Some(renders[i].1.as_slice())
        };
        views.push(View {
            width: c.width,
            height: c.height,
            mask: &renders[i].0,
            projection: proj,
            weight: 1.0,
            depth,
        });
    }

    let surf = reconstruct(&views, [-0.16; 3], [0.16; 3], 64).expect("sphere reconstruct");
    assert!(!surf.triangles.is_empty());
    assert_eq!(surf.support.len(), surf.triangles.len());

    // 1. Outward CCW winding: positive signed volume close to (4/3)*pi*0.12^3 = 0.007238.
    let vol = signed_volume(&surf);
    let true_vol = (4.0 / 3.0) * std::f64::consts::PI * 0.12f64.powi(3);
    assert!(
        vol > true_vol * 0.85 && vol < true_vol * 1.15,
        "unexpected signed volume {vol:.6} vs true {true_vol:.6}"
    );

    // 2. Outward normals on every triangle align positively with radial vector from sphere center.
    let mut outward = 0usize;
    let mut aligned = 0usize;
    for &[a, b, c] in &surf.triangles {
        let va = Vec3::from_array(surf.vertices[a as usize]);
        let vb = Vec3::from_array(surf.vertices[b as usize]);
        let vc = Vec3::from_array(surf.vertices[c as usize]);
        let n = (vb - va).cross(vc - va).normalize_or_zero();
        let ctr = ((va + vb + vc) / 3.0).normalize_or_zero();
        if n.dot(ctr) > 0.0 {
            outward += 1;
        }
        if n.dot(ctr) > 0.6 {
            aligned += 1;
        }
    }
    let out_frac = outward as f64 / surf.triangles.len() as f64;
    let align_frac = aligned as f64 / surf.triangles.len() as f64;
    // Closed outward winding verified by signed volume + >99% radial normal alignment
    // (tiny undercut ridge can occur where 4 equatorial + 2 upper-hemisphere views meet).
    assert!(
        out_frac > 0.99,
        "expected >99% outward radial normals, got {out_frac:.4}"
    );
    assert!(
        align_frac > 0.97,
        "expected well-aligned outward normals, got {align_frac:.3}"
    );

    // Also verify 100.0% outward radial normals on a full-coverage 8-view silhouette sphere (no unobservable underside ridge).
    let full_cams = make_orbit_cams(
        DVec3::ZERO,
        0.55,
        &[
            (0.0, 20.0),
            (90.0, -20.0),
            (180.0, 20.0),
            (270.0, -20.0),
            (45.0, -35.0),
            (135.0, 35.0),
            (225.0, -35.0),
            (315.0, 35.0),
        ],
        42.0,
        128,
    );
    let full_renders: Vec<_> = full_cams
        .iter()
        .map(|c| render_sdf_view(c, &sdf, 2.0))
        .collect();
    let full_views: Vec<View<'_>> = full_cams
        .iter()
        .enumerate()
        .map(|(i, c)| View {
            width: c.width,
            height: c.height,
            mask: &full_renders[i].0,
            projection: c.projection(),
            weight: 1.0,
            depth: None,
        })
        .collect();
    let full_surf = reconstruct(&full_views, [-0.16; 3], [0.16; 3], 64).expect("full sphere");
    assert!(signed_volume(&full_surf) > true_vol * 0.90);
    let full_out = full_surf
        .triangles
        .iter()
        .filter(|&&[a, b, c]| {
            let va = Vec3::from_array(full_surf.vertices[a as usize]);
            let vb = Vec3::from_array(full_surf.vertices[b as usize]);
            let vc = Vec3::from_array(full_surf.vertices[c as usize]);
            (vb - va).cross(vc - va).dot(va + vb + vc) > 0.0
        })
        .count();
    assert_eq!(
        full_out,
        full_surf.triangles.len(),
        "expected 100.0% outward normals on full-coverage sphere ({full_out}/{})",
        full_surf.triangles.len()
    );

    // 3. Support bitset semantics: triangles facing +Z should have bit 0 set and NOT bit 2 (-Z camera).
    let mut plus_z_ok = 0usize;
    let mut plus_z_tot = 0usize;
    for (t, &[a, b, c]) in surf.triangles.iter().enumerate() {
        let ctr = (Vec3::from_array(surf.vertices[a as usize])
            + Vec3::from_array(surf.vertices[b as usize])
            + Vec3::from_array(surf.vertices[c as usize]))
            / 3.0;
        if ctr.z > 0.105 && ctr.y.abs() < 0.04 && ctr.x.abs() < 0.04 {
            plus_z_tot += 1;
            let bits = surf.support[t];
            assert_eq!(
                bits & (1 << 2),
                0,
                "back -Z camera must not support +Z front face"
            );
            if (bits & 1) != 0 {
                plus_z_ok += 1;
            }
        }
    }
    assert!(plus_z_tot > 0 && plus_z_ok * 2 >= plus_z_tot);
}

#[test]
fn partial_crop_and_behind_camera_do_not_slice_object() {
    let sdf = |p: DVec3| p.length() - 0.12;
    // 5 full views + 1 very close view where the sphere overflows the top/bottom image border!
    let mut cams = make_orbit_cams(
        DVec3::ZERO,
        0.55,
        &[
            (0.0, 10.0),
            (72.0, 10.0),
            (144.0, 10.0),
            (216.0, 10.0),
            (288.0, 10.0),
        ],
        42.0,
        128,
    );
    // Close-up camera whose frustum crops the top & bottom of the sphere and sits right near +Z.
    cams.push(CamSpec::look_at(
        DVec3::new(0.0, 0.0, 0.24),
        DVec3::ZERO,
        35.0,
        128,
        128,
    ));
    let renders: Vec<_> = cams.iter().map(|c| render_sdf_view(c, &sdf, 2.0)).collect();
    let views: Vec<View<'_>> = cams
        .iter()
        .enumerate()
        .map(|(i, c)| View {
            width: c.width,
            height: c.height,
            mask: &renders[i].0,
            projection: c.projection(),
            weight: 1.0,
            depth: None,
        })
        .collect();
    let surf = reconstruct(&views, [-0.18; 3], [0.18; 3], 64).expect("cropped reconstruct");
    let vol = signed_volume(&surf);
    let true_vol = (4.0 / 3.0) * std::f64::consts::PI * 0.12f64.powi(3);
    assert!(
        vol > true_vol * 0.85,
        "cropped close-up view sliced sphere volume: {vol:.6} vs {true_vol:.6}"
    );
}

// ---------------------------------------------------------------------------
// Core Milestone Benchmark Tests: Clean vs ±2°/±3px Noise on Hollow Vessel & Legged Chair
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_shape_benchmark<F: Fn(DVec3) -> f64>(
    name: &str,
    sdf: &F,
    target: DVec3,
    min: [f64; 3],
    max: [f64; 3],
    radius: f64,
    resolution: usize,
    use_depth: bool,
    noisy: bool,
    seed: u64,
) -> (Surface, f64, f64) {
    // 8 mixed-elevation input views: 4 low (el=14 deg) + 2 mid (el=37 deg) + 2 high (el=63 deg)
    // so both side silhouettes and deep top cavities are physically observable.
    let input_angles = [
        (0.0, 14.0),
        (45.0, 37.0),
        (90.0, 14.0),
        (135.0, 63.0),
        (180.0, 14.0),
        (225.0, 37.0),
        (270.0, 14.0),
        (315.0, 63.0),
    ];
    // 8 completely withheld evaluation viewpoints (distinct azimuths & elevations)
    let held_angles = [
        (23.0, 5.0),
        (67.0, 28.0),
        (113.0, 8.0),
        (157.0, 32.0),
        (203.0, 18.0),
        (247.0, 36.0),
        (293.0, 14.0),
        (337.0, 62.0),
    ];

    let img_sz = 384;
    let true_cams = make_orbit_cams(target, radius, &input_angles, 42.0, img_sz);
    let held_cams = make_orbit_cams(target, radius, &held_angles, 42.0, img_sz);

    let mut rng = Rng::new(seed);
    let mut masks = Vec::with_capacity(true_cams.len());
    let mut depths: Vec<Option<Vec<f32>>> = Vec::with_capacity(true_cams.len());
    let mut passed_projs = Vec::with_capacity(true_cams.len());

    let extent_scale = (max[0] - min[0]).max(max[1] - min[1]).max(max[2] - min[2]);

    // Pre-draw zero-mean-centered ±2.0° pose perturbations so individual views have full ±2° error
    // without introducing a random global frame offset against the fixed withheld cameras.
    let mut pose_err = vec![(0.0f64, 0.0f64, 0.0f64); true_cams.len()];
    if noisy {
        for e in &mut pose_err {
            *e = (
                rng.range(-2.0, 2.0),
                rng.range(-1.5, 1.5),
                rng.range(-1.5, 1.5),
            );
        }
        let n = pose_err.len() as f64;
        let m0 = pose_err.iter().map(|e| e.0).sum::<f64>() / n;
        let m1 = pose_err.iter().map(|e| e.1).sum::<f64>() / n;
        let m2 = pose_err.iter().map(|e| e.2).sum::<f64>() / n;
        for e in &mut pose_err {
            e.0 = (e.0 - m0).clamp(-2.0, 2.0);
            e.1 = (e.1 - m1).clamp(-1.5, 1.5);
            e.2 = (e.2 - m2).clamp(-1.5, 1.5);
        }
    }

    for (vi, c) in true_cams.iter().enumerate() {
        let (mut m, mut d) = render_sdf_view(c, sdf, radius * 3.0);
        let proj = if noisy {
            let (dy, dp, dr) = pose_err[vi];
            let mr = match (rng.next_u64() % 5) as i32 {
                0 => -2,
                1 => -1,
                2 => 0,
                3 => 1,
                _ => 2,
            };
            m = morph_mask(&m, img_sz, img_sz, mr);
            if use_depth {
                for v in &mut d {
                    if *v > 0.0 {
                        let r = rng.f64();
                        if r < 0.08 {
                            *v = f32::NAN;
                        } else if r < 0.12 {
                            *v = 0.0;
                        } else {
                            *v += rng.range(-0.012 * extent_scale, 0.012 * extent_scale) as f32;
                        }
                    }
                }
            }
            c.with_pose_noise(target, dy, dp, dr).projection()
        } else {
            c.projection()
        };
        masks.push(m);
        depths.push(if use_depth { Some(d) } else { None });
        passed_projs.push(proj);
    }

    let views: Vec<View<'_>> = (0..true_cams.len())
        .map(|i| View {
            width: img_sz,
            height: img_sz,
            mask: &masks[i],
            projection: passed_projs[i],
            weight: 1.0,
            depth: depths[i].as_deref(),
        })
        .collect();

    let t0 = Instant::now();
    let surf = reconstruct(&views, min, max, resolution).expect(name);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut ious = Vec::with_capacity(held_cams.len());
    for hc in &held_cams {
        let (gt_m, _) = render_sdf_view(hc, sdf, radius * 3.0);
        let pr_m = render_surface_mask(&surf, hc);
        ious.push(mask_iou(&pr_m, &gt_m));
    }
    let mean_iou = ious.iter().sum::<f64>() / ious.len() as f64;
    (surf, mean_iou, ms)
}

#[test]
fn hollow_vessel_clean_and_noisy_cavity_and_handle() {
    let target = DVec3::new(0.01, 0.045, 0.0);
    let min = [-0.06, -0.01, -0.06];
    let max = [0.085, 0.105, 0.06];

    // Probe points strictly inside true empty cup cavity (Y 16..84 mm, r <= 28 mm)
    let mut cavity_probes = Vec::new();
    for iy in 0..9 {
        let y = 0.018 + iy as f32 * 0.008;
        for &(x, z) in &[
            (0.0f32, 0.0f32),
            (0.018, 0.0),
            (-0.018, 0.0),
            (0.0, 0.018),
            (0.0, -0.018),
        ] {
            cavity_probes.push(Vec3::new(x, y, z));
        }
    }
    // Probe points strictly inside the genus-1 handle through-hole
    let handle_hole_probes = [
        Vec3::new(0.052, 0.048, 0.0),
        Vec3::new(0.056, 0.048, 0.0),
        Vec3::new(0.054, 0.042, 0.0),
        Vec3::new(0.054, 0.054, 0.0),
    ];

    // 1. Clean with depth
    let (s_clean, iou_clean, ms_clean) = run_shape_benchmark(
        "vessel_clean_depth",
        &sdf_hollow_vessel,
        target,
        min,
        max,
        0.34,
        96,
        true,
        false,
        101,
    );
    let cav_clear_clean = cavity_probes
        .iter()
        .filter(|&&p| !point_inside_mesh(&s_clean, p))
        .count() as f64
        / cavity_probes.len() as f64;
    let hole_clear_clean = handle_hole_probes
        .iter()
        .filter(|&&p| !point_inside_mesh(&s_clean, p))
        .count() as f64
        / handle_hole_probes.len() as f64;
    eprintln!(
        "VESSEL CLEAN (depth): withheld_iou={iou_clean:.4} cavity_clear={cav_clear_clean:.3} handle_hole_clear={hole_clear_clean:.3} tris={} ms={ms_clean:.1}",
        s_clean.triangles.len()
    );
    assert!(
        iou_clean >= 0.90,
        "vessel clean withheld IoU {iou_clean:.4} < 0.90"
    );
    assert!(
        cav_clear_clean >= 0.85,
        "vessel clean cavity clear {cav_clear_clean:.3} < 0.85"
    );
    assert!(
        hole_clear_clean >= 0.75,
        "vessel clean handle hole clear {hole_clear_clean:.3} < 0.75"
    );

    // 2. Noisy (±2° pose + ±3px mask + depth noise/dropouts)
    let (s_noisy, iou_noisy, ms_noisy) = run_shape_benchmark(
        "vessel_noisy_depth",
        &sdf_hollow_vessel,
        target,
        min,
        max,
        0.34,
        96,
        true,
        true,
        202,
    );
    let cav_clear_noisy = cavity_probes
        .iter()
        .filter(|&&p| !point_inside_mesh(&s_noisy, p))
        .count() as f64
        / cavity_probes.len() as f64;
    let hole_clear_noisy = handle_hole_probes
        .iter()
        .filter(|&&p| !point_inside_mesh(&s_noisy, p))
        .count() as f64
        / handle_hole_probes.len() as f64;
    eprintln!(
        "VESSEL NOISY (±2° ±3px): withheld_iou={iou_noisy:.4} cavity_clear={cav_clear_noisy:.3} handle_hole_clear={hole_clear_noisy:.3} tris={} ms={ms_noisy:.1}",
        s_noisy.triangles.len()
    );
    assert!(
        iou_noisy >= 0.88,
        "vessel noisy withheld IoU {iou_noisy:.4} < 0.88"
    );
    assert!(
        cav_clear_noisy >= 0.70,
        "vessel noisy cavity clear {cav_clear_noisy:.3} < 0.70"
    );

    // 3. Silhouette-only (depth = None): must NOT invent a fake cavity (interior remains filled visual hull)
    let (s_sil, iou_sil, ms_sil) = run_shape_benchmark(
        "vessel_sil_only",
        &sdf_hollow_vessel,
        target,
        min,
        max,
        0.34,
        96,
        false,
        false,
        303,
    );
    let cav_clear_sil = cavity_probes
        .iter()
        .filter(|&&p| !point_inside_mesh(&s_sil, p))
        .count() as f64
        / cavity_probes.len() as f64;
    eprintln!(
        "VESSEL SIL-ONLY (no depth): withheld_iou={iou_sil:.4} cavity_clear={cav_clear_sil:.3} (expected ~0) tris={} ms={ms_sil:.1}",
        s_sil.triangles.len()
    );
    assert!(iou_sil >= 0.92, "vessel sil-only IoU {iou_sil:.4} < 0.92");
    assert!(
        cav_clear_sil < 0.10,
        "silhouette-only must not hallucinate interior cavity (got {cav_clear_sil:.3})"
    );
}

#[test]
fn legged_chair_clean_and_noisy_thin_legs_and_gaps() {
    let target = DVec3::new(0.0, 0.42, 0.0);
    let min = [-0.26, -0.03, -0.24];
    let max = [0.26, 0.90, 0.24];

    // 3D probes strictly inside the 4 thin legs
    let mut leg_probes = Vec::new();
    for &sx in &[-0.165f32, 0.165] {
        for &sz in &[-0.145f32, 0.145] {
            for &y in &[0.08f32, 0.16, 0.24, 0.32, 0.38] {
                leg_probes.push(Vec3::new(sx, y, sz));
            }
        }
    }
    // 3D probes strictly inside the open under-seat air gap and backrest slat gaps
    let mut gap_probes = Vec::new();
    for &x in &[-0.08f32, 0.0, 0.08] {
        for &z in &[-0.06f32, 0.0, 0.06] {
            for &y in &[0.10f32, 0.22, 0.34] {
                gap_probes.push(Vec3::new(x, y, z));
            }
        }
    }
    // Backrest slat gaps
    for &x in &[-0.08f32, 0.0, 0.08] {
        gap_probes.push(Vec3::new(x, 0.52, -0.155));
        gap_probes.push(Vec3::new(x, 0.70, -0.155));
    }

    let (s_clean, iou_clean, ms_clean) = run_shape_benchmark(
        "chair_clean",
        &sdf_legged_chair,
        target,
        min,
        max,
        1.75,
        112,
        false,
        false,
        404,
    );
    let leg_rec_clean = leg_probes
        .iter()
        .filter(|&&p| point_inside_mesh(&s_clean, p))
        .count() as f64
        / leg_probes.len() as f64;
    let gap_clr_clean = gap_probes
        .iter()
        .filter(|&&p| !point_inside_mesh(&s_clean, p))
        .count() as f64
        / gap_probes.len() as f64;
    eprintln!(
        "CHAIR CLEAN (sil): withheld_iou={iou_clean:.4} leg_recall={leg_rec_clean:.3} gap_clear={gap_clr_clean:.3} tris={} ms={ms_clean:.1}",
        s_clean.triangles.len()
    );
    assert!(iou_clean >= 0.90, "chair clean IoU {iou_clean:.4} < 0.90");
    assert!(
        leg_rec_clean >= 0.95,
        "chair clean leg recall {leg_rec_clean:.3} < 0.95"
    );
    assert!(
        gap_clr_clean >= 0.95,
        "chair clean gap clear {gap_clr_clean:.3} < 0.95"
    );

    let (s_noisy_d, iou_noisy_d, ms_noisy_d) = run_shape_benchmark(
        "chair_noisy_depth",
        &sdf_legged_chair,
        target,
        min,
        max,
        1.75,
        112,
        true,
        true,
        505,
    );
    let leg_rec_noisy_d = leg_probes
        .iter()
        .filter(|&&p| point_inside_mesh(&s_noisy_d, p))
        .count() as f64
        / leg_probes.len() as f64;
    let gap_clr_noisy_d = gap_probes
        .iter()
        .filter(|&&p| !point_inside_mesh(&s_noisy_d, p))
        .count() as f64
        / gap_probes.len() as f64;
    eprintln!(
        "CHAIR NOISY (depth, ±2° ±3px): withheld_iou={iou_noisy_d:.4} leg_recall={leg_rec_noisy_d:.3} gap_clear={gap_clr_noisy_d:.3} tris={} ms={ms_noisy_d:.1}",
        s_noisy_d.triangles.len()
    );
    assert!(
        iou_noisy_d >= 0.88,
        "chair noisy (depth) IoU {iou_noisy_d:.4} < 0.88"
    );
    assert!(
        leg_rec_noisy_d >= 0.90,
        "chair noisy (depth) leg recall {leg_rec_noisy_d:.3} < 0.90"
    );
    assert!(
        gap_clr_noisy_d >= 0.95,
        "chair noisy (depth) gap clear {gap_clr_noisy_d:.3} < 0.95"
    );

    let (s_noisy, iou_noisy, ms_noisy) = run_shape_benchmark(
        "chair_noisy_sil",
        &sdf_legged_chair,
        target,
        min,
        max,
        1.75,
        112,
        false,
        true,
        505,
    );
    let leg_rec_noisy = leg_probes
        .iter()
        .filter(|&&p| point_inside_mesh(&s_noisy, p))
        .count() as f64
        / leg_probes.len() as f64;
    let gap_clr_noisy = gap_probes
        .iter()
        .filter(|&&p| !point_inside_mesh(&s_noisy, p))
        .count() as f64
        / gap_probes.len() as f64;
    eprintln!(
        "CHAIR NOISY (sil, ±2° ±3px): withheld_iou={iou_noisy:.4} leg_recall={leg_rec_noisy:.3} gap_clear={gap_clr_noisy:.3} tris={} ms={ms_noisy:.1}",
        s_noisy.triangles.len()
    );
    assert!(
        iou_noisy >= 0.85,
        "chair noisy (sil) IoU {iou_noisy:.4} < 0.85"
    );
    assert!(
        leg_rec_noisy >= 0.90,
        "chair noisy (sil) leg recall {leg_rec_noisy:.3} < 0.90"
    );
    assert!(
        gap_clr_noisy >= 0.95,
        "chair noisy (sil) gap clear {gap_clr_noisy:.3} < 0.95"
    );
}

#[test]
fn slotted_bracket_generalization_clean_and_noisy() {
    let target = DVec3::new(0.0, 0.055, -0.005);
    let min = [-0.095, -0.015, -0.080];
    let max = [0.095, 0.145, 0.080];

    let bore_probes = [
        Vec3::new(0.0, 0.075, -0.045),
        Vec3::new(0.008, 0.075, -0.045),
        Vec3::new(-0.008, 0.075, -0.045),
        Vec3::new(0.0, 0.083, -0.045),
    ];
    let pocket_probes = [
        Vec3::new(0.0, 0.024, 0.015),
        Vec3::new(0.015, 0.024, 0.015),
        Vec3::new(-0.015, 0.024, 0.015),
    ];

    let (s_clean, iou_clean, ms_clean) = run_shape_benchmark(
        "bracket_clean",
        &sdf_slotted_bracket,
        target,
        min,
        max,
        0.38,
        96,
        true,
        false,
        606,
    );
    let bore_c = bore_probes
        .iter()
        .filter(|&&p| !point_inside_mesh(&s_clean, p))
        .count() as f64
        / bore_probes.len() as f64;
    let pock_c = pocket_probes
        .iter()
        .filter(|&&p| !point_inside_mesh(&s_clean, p))
        .count() as f64
        / pocket_probes.len() as f64;
    eprintln!(
        "BRACKET CLEAN: withheld_iou={iou_clean:.4} bore_clear={bore_c:.3} pocket_clear={pock_c:.3} tris={} ms={ms_clean:.1}",
        s_clean.triangles.len()
    );
    assert!(iou_clean >= 0.90);
    assert!(bore_c >= 0.75);

    let (s_noisy, iou_noisy, ms_noisy) = run_shape_benchmark(
        "bracket_noisy",
        &sdf_slotted_bracket,
        target,
        min,
        max,
        0.38,
        96,
        true,
        true,
        707,
    );
    let bore_n = bore_probes
        .iter()
        .filter(|&&p| !point_inside_mesh(&s_noisy, p))
        .count() as f64
        / bore_probes.len() as f64;
    let pock_n = pocket_probes
        .iter()
        .filter(|&&p| !point_inside_mesh(&s_noisy, p))
        .count() as f64
        / pocket_probes.len() as f64;
    eprintln!(
        "BRACKET NOISY: withheld_iou={iou_noisy:.4} bore_clear={bore_n:.3} pocket_clear={pock_n:.3} tris={} ms={ms_noisy:.1}",
        s_noisy.triangles.len()
    );
    assert!(iou_noisy >= 0.88);
}

// ---------------------------------------------------------------------------
// Adversarial Stress Tests: 2..=16 views, weights, continuous alpha, dropouts,
// depth-contradiction support safety, multi-border crops, resolution scaling
// ---------------------------------------------------------------------------

#[test]
fn minimum_2_views_and_maximum_16_views_with_support_bits() {
    let sdf = |p: DVec3| p.length() - 0.11;
    let min = [-0.15; 3];
    let max = [0.15; 3];
    let true_vol = (4.0 / 3.0) * std::f64::consts::PI * 0.11f64.powi(3);

    // 1. Exact minimum: 2 orthogonal views
    let cams2 = make_orbit_cams(DVec3::ZERO, 0.55, &[(0.0, 0.0), (90.0, 0.0)], 42.0, 128);
    let r2: Vec<_> = cams2
        .iter()
        .map(|c| render_sdf_view(c, &sdf, 2.0))
        .collect();
    let v2: Vec<View<'_>> = cams2
        .iter()
        .enumerate()
        .map(|(i, c)| View {
            width: c.width,
            height: c.height,
            mask: &r2[i].0,
            projection: c.projection(),
            weight: 1.0,
            depth: Some(&r2[i].1),
        })
        .collect();
    let s2 = reconstruct(&v2, min, max, 64).expect("2-view reconstruct");
    assert!(!s2.triangles.is_empty());
    assert!(signed_volume(&s2) > true_vol * 0.75);
    assert!(s2.support.iter().all(|&b| (b & !0b11) == 0));

    // 2. Exact maximum: 16 views spanning full sphere, exercising bit 15 (`1u16 << 15`)
    let mut ang16 = Vec::with_capacity(16);
    for i in 0..16 {
        let az = i as f64 * 22.5;
        let el = if i % 2 == 0 {
            15.0
        } else {
            -20.0 + (i % 4) as f64 * 20.0
        };
        ang16.push((az, el));
    }
    let cams16 = make_orbit_cams(DVec3::ZERO, 0.55, &ang16, 42.0, 192);
    let r16: Vec<_> = cams16
        .iter()
        .map(|c| render_sdf_view(c, &sdf, 2.0))
        .collect();
    let v16: Vec<View<'_>> = cams16
        .iter()
        .enumerate()
        .map(|(i, c)| View {
            width: c.width,
            height: c.height,
            mask: &r16[i].0,
            projection: c.projection(),
            weight: 0.4 + 0.6 * ((i % 4) as f32 / 3.0),
            depth: Some(&r16[i].1),
        })
        .collect();
    let t0 = Instant::now();
    let s16 = reconstruct(&v16, min, max, 96).expect("16-view reconstruct");
    let ms16 = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "STRESS 16-VIEW: tris={} vol={:.6} (true {true_vol:.6}) ms={ms16:.1}",
        s16.triangles.len(),
        signed_volume(&s16)
    );
    // Timing gates are opt-in on a dedicated machine. Shared CI still
    // checks geometry, depth and the bit layout.
    if std::env::var_os("BLUEDRAFT_ORBIT_BENCH").is_some() {
        assert!(
            ms16 < 400.0,
            "16-view reconstruct took {ms16:.1} ms >= 400 ms"
        );
    }
    assert!((signed_volume(&s16) - true_vol).abs() / true_vol < 0.08);
    // Verify high bit (view 15) is actually populated on triangles facing view 15!
    let bit15_count = s16
        .support
        .iter()
        .filter(|&&b| (b & (1u16 << 15)) != 0)
        .count();
    assert!(
        bit15_count > 100,
        "expected bit 15 populated, got {bit15_count}"
    );
}

#[test]
fn non_uniform_weights_and_continuous_alpha_masks() {
    let sdf = |p: DVec3| p.length() - 0.12;
    let cams = make_orbit_cams(
        DVec3::ZERO,
        0.55,
        &[
            (0.0, 15.0),
            (45.0, 35.0),
            (90.0, 15.0),
            (135.0, -25.0),
            (180.0, 15.0),
            (225.0, 35.0),
            (270.0, 15.0),
            (315.0, -25.0),
        ],
        42.0,
        192,
    );
    let weights = [0.2f32, 0.4, 0.6, 0.8, 1.0, 0.9, 0.5, 0.3];
    // Generate true continuous anti-aliased alpha masks (2x2 supersampled -> 0/64/128/191/255).
    let mut aa_masks = Vec::with_capacity(cams.len());
    for c in &cams {
        let mut mask = vec![0u8; c.width * c.height];
        for j in 0..c.height {
            for i in 0..c.width {
                let mut hits = 0u32;
                for sy in [0.25f64, 0.75] {
                    for sx in [0.25f64, 0.75] {
                        let nx = ((i as f64 + sx) - c.cx) / c.fx;
                        let ny = ((j as f64 + sy) - c.cy) / c.fy;
                        let dir = (c.forward + c.right * nx + c.down * ny).normalize();
                        // Analytical ray-sphere intersection
                        let b = c.eye.dot(dir);
                        let cc = c.eye.length_squared() - 0.12 * 0.12;
                        if b * b - cc >= 0.0 {
                            hits += 1;
                        }
                    }
                }
                mask[j * c.width + i] = ((hits * 255) / 4) as u8;
            }
        }
        aa_masks.push(mask);
    }
    let views: Vec<View<'_>> = cams
        .iter()
        .enumerate()
        .map(|(i, c)| View {
            width: c.width,
            height: c.height,
            mask: &aa_masks[i],
            projection: c.projection(),
            weight: weights[i],
            depth: None,
        })
        .collect();
    let surf = reconstruct(&views, [-0.16; 3], [0.16; 3], 80).expect("aa + weighted");
    let held = make_orbit_cams(
        DVec3::ZERO,
        0.55,
        &[(22.0, -10.0), (112.0, 25.0), (202.0, 5.0), (292.0, -15.0)],
        42.0,
        192,
    );
    let mut mean_iou = 0.0;
    for hc in &held {
        let (gt, _) = render_sdf_view(hc, &sdf, 2.0);
        let pr = render_surface_mask(&surf, hc);
        mean_iou += mask_iou(&pr, &gt);
    }
    mean_iou /= held.len() as f64;
    eprintln!(
        "STRESS CONTINUOUS-ALPHA + WEIGHTS: withheld_iou={mean_iou:.4} tris={}",
        surf.triangles.len()
    );
    assert!(
        mean_iou >= 0.95,
        "continuous alpha + weights IoU {mean_iou:.4} < 0.95"
    );
}

#[test]
fn single_corrupted_view_dropout_resilience_on_thin_legs() {
    let target = DVec3::new(0.0, 0.42, 0.0);
    let min = [-0.26, -0.03, -0.24];
    let max = [0.26, 0.90, 0.24];
    let cams = make_orbit_cams(
        target,
        1.75,
        &[
            (0.0, 14.0),
            (45.0, 37.0),
            (90.0, 14.0),
            (135.0, 37.0),
            (180.0, 14.0),
            (225.0, 37.0),
            (270.0, 14.0),
            (315.0, 37.0),
        ],
        42.0,
        320,
    );
    let mut masks: Vec<Vec<u8>> = cams
        .iter()
        .map(|c| render_sdf_view(c, &sdf_legged_chair, 5.0).0)
        .collect();
    // Corrupt view 0 by completely wiping its lower-left half (erasing two legs in view 0!)
    for y in 180..320 {
        for x in 0..180 {
            masks[0][y * 320 + x] = 0;
        }
    }
    let views: Vec<View<'_>> = cams
        .iter()
        .enumerate()
        .map(|(i, c)| View {
            width: 320,
            height: 320,
            mask: &masks[i],
            projection: c.projection(),
            weight: if i == 0 { 0.35 } else { 1.0 },
            depth: None,
        })
        .collect();
    let surf = reconstruct(&views, min, max, 112).expect("dropout chair");

    let mut leg_ok = 0usize;
    let mut leg_tot = 0usize;
    for &sx in &[-0.165f32, 0.165] {
        for &sz in &[-0.145f32, 0.145] {
            for &y in &[0.08f32, 0.18, 0.28, 0.36] {
                leg_tot += 1;
                if point_inside_mesh(&surf, Vec3::new(sx, y, sz)) {
                    leg_ok += 1;
                }
            }
        }
    }
    let rec = leg_ok as f64 / leg_tot as f64;
    let gap_ok = !point_inside_mesh(&surf, Vec3::new(0.0, 0.20, 0.0));
    eprintln!("STRESS SINGLE-VIEW DROPOUT: leg_recall={rec:.3} ({leg_ok}/{leg_tot}) center_gap_clear={gap_ok}");
    // All exposed leg segments recover cleanly; the very top junction tucked behind the intact seat
    // silhouette in 6/7 clean views has zero unexplained 2D silhouette residual -> >= 85% recall expected.
    assert!(
        rec >= 0.85,
        "single corrupted view wiped thin legs: {rec:.3}"
    );
    assert!(gap_ok, "center air gap filled under dropout");
}

#[test]
fn support_bitset_rejects_depth_contradiction_and_multi_border_crop_safe() {
    let sdf = |p: DVec3| p.length() - 0.12;
    let mut cams = make_orbit_cams(
        DVec3::ZERO,
        0.55,
        &[
            (0.0, 10.0),
            (72.0, 10.0),
            (144.0, 10.0),
            (216.0, 10.0),
            (288.0, 10.0),
        ],
        42.0,
        128,
    );
    // Add an extreme close-up camera whose frustum crops ALL 4 borders and puts rear sphere behind camera.
    cams.push(CamSpec::look_at(
        DVec3::new(0.0, 0.0, 0.16),
        DVec3::ZERO,
        35.0,
        128,
        128,
    ));
    let renders: Vec<_> = cams.iter().map(|c| render_sdf_view(c, &sdf, 2.0)).collect();

    // Give view 0 a deliberately contradicted depth (+0.20m behind the real sphere front, low weight 0.2)
    // while views 1..5 provide accurate depth so the front sphere surface survives; view 0 must NOT claim
    // support on +Z front triangles that contradict its measured depth!
    let bad_d0: Vec<f32> = renders[0]
        .1
        .iter()
        .map(|&z| if z > 0.0 { z + 0.20 } else { 0.0 })
        .collect();
    let views: Vec<View<'_>> = cams
        .iter()
        .enumerate()
        .map(|(i, c)| View {
            width: c.width,
            height: c.height,
            mask: &renders[i].0,
            projection: c.projection(),
            weight: if i == 0 { 0.2 } else { 1.0 },
            depth: if i == 0 {
                Some(&bad_d0)
            } else {
                Some(&renders[i].1)
            },
        })
        .collect();
    let surf = reconstruct(&views, [-0.18; 3], [0.18; 3], 64).expect("crop + bad depth");
    assert!(surf
        .vertices
        .iter()
        .all(|v| v.iter().all(|x| x.is_finite())));
    // Front triangles facing view 0 (+Z) must have view 0's support bit == 0
    // because view 0's measured depth contradicts the surface depth by 0.20 m!
    let mut front_tested = 0usize;
    let mut false_claims = 0usize;
    for (t, &[a, b, c]) in surf.triangles.iter().enumerate() {
        let ctr = (Vec3::from_array(surf.vertices[a as usize])
            + Vec3::from_array(surf.vertices[b as usize])
            + Vec3::from_array(surf.vertices[c as usize]))
            / 3.0;
        if ctr.z > 0.09 && ctr.x.abs() < 0.04 && ctr.y.abs() < 0.04 {
            front_tested += 1;
            if (surf.support[t] & 1) != 0 {
                false_claims += 1;
            }
        }
    }
    eprintln!("STRESS DEPTH-CONTRADICTION & 4-BORDER CROP: tris={} front_tested={front_tested} false_claims={false_claims}", surf.triangles.len());
    assert!(
        front_tested > 40,
        "expected >40 front triangles tested, got {front_tested}"
    );
    assert_eq!(
        false_claims, 0,
        "view with contradicted depth claimed support on {false_claims} triangles"
    );
}

#[test]
#[ignore = "benchmark on a quiet host with --release --test-threads=1"]
fn resolution_scaling_stays_under_budget() {
    let target = DVec3::new(0.01, 0.045, 0.0);
    let min = [-0.06, -0.01, -0.06];
    let max = [0.085, 0.105, 0.06];
    let cams = make_orbit_cams(
        target,
        0.34,
        &[
            (0.0, 14.0),
            (45.0, 37.0),
            (90.0, 14.0),
            (135.0, 63.0),
            (180.0, 14.0),
            (225.0, 37.0),
            (270.0, 14.0),
            (315.0, 63.0),
        ],
        42.0,
        320,
    );
    let renders: Vec<_> = cams
        .iter()
        .map(|c| render_sdf_view(c, &sdf_hollow_vessel, 1.2))
        .collect();
    let views: Vec<View<'_>> = cams
        .iter()
        .enumerate()
        .map(|(i, c)| View {
            width: c.width,
            height: c.height,
            mask: &renders[i].0,
            projection: c.projection(),
            weight: 1.0,
            depth: Some(&renders[i].1),
        })
        .collect();

    let mut prev_tris = 0usize;
    for res in [64usize, 96, 112, 128] {
        let t0 = Instant::now();
        let surf = reconstruct(&views, min, max, res).expect("scale res");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "RES SCALE {res:3}: verts={:6} tris={:6} ms={ms:6.1}",
            surf.vertices.len(),
            surf.triangles.len()
        );
        assert!(surf.triangles.len() > prev_tris);
        assert!(
            ms < 400.0,
            "resolution {res} exceeded 400 ms budget ({ms:.1} ms)"
        );
        prev_tris = surf.triangles.len();
    }
}

fn assert_watertight_manifold(surf: &Surface, label: &str) {
    use std::collections::HashMap;
    let mut dir_edges: HashMap<(u32, u32), u32> = HashMap::with_capacity(surf.triangles.len() * 3);
    let mut undir_edges: HashMap<(u32, u32), u32> =
        HashMap::with_capacity(surf.triangles.len() * 2);
    for &[a, b, c] in &surf.triangles {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *dir_edges.entry((u, v)).or_insert(0) += 1;
            let key = if u < v { (u, v) } else { (v, u) };
            *undir_edges.entry(key).or_insert(0) += 1;
        }
    }
    let open = undir_edges.values().filter(|&&c| c == 1).count();
    let nonman = undir_edges.values().filter(|&&c| c > 2).count();
    let mismatch = dir_edges
        .iter()
        .filter(|&(&(u, v), &c)| dir_edges.get(&(v, u)).copied().unwrap_or(0) != c)
        .count();
    assert_eq!(open, 0, "{label}: expected 0 open edges, got {open}");
    assert_eq!(
        nonman, 0,
        "{label}: expected 0 non-manifold edges, got {nonman}"
    );
    assert_eq!(
        mismatch, 0,
        "{label}: expected 0 orientation mismatches, got {mismatch}"
    );
}

#[test]
fn watertight_two_manifold_invariant_clean_and_noisy() {
    let target = DVec3::new(0.01, 0.045, 0.0);
    let (s_vessel, _, _) = run_shape_benchmark(
        "topo_vessel_noisy",
        &sdf_hollow_vessel,
        target,
        [-0.06, -0.01, -0.06],
        [0.085, 0.105, 0.06],
        0.34,
        96,
        true,
        true,
        909,
    );
    assert_watertight_manifold(&s_vessel, "vessel_noisy");

    let (s_chair, _, _) = run_shape_benchmark(
        "topo_chair_noisy",
        &sdf_legged_chair,
        DVec3::new(0.0, 0.42, 0.0),
        [-0.26, -0.03, -0.24],
        [0.26, 0.90, 0.24],
        1.75,
        112,
        true,
        true,
        910,
    );
    assert_watertight_manifold(&s_chair, "chair_noisy");
}
