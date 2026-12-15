//! Reproducible, camera-independent development controls for mask review.
//! No input files, downloaded weights, or project-specific meshes.
mod sequence;
use glam::{Vec2, Vec3};
use image::{GrayImage, Luma, Rgb, RgbImage};
use serde_json::json;
use std::{fs, path::PathBuf};

const W: u32 = 352;
fn cuboid(p: Vec3, b: Vec3, r: f32) -> f32 {
    let q = p.abs() - b;
    q.max(Vec3::ZERO).length() + q.max_element().min(0.) - r
}

fn sdf(p: Vec3, scene: usize) -> f32 {
    let x = p.x;
    let y = p.y;
    let z = p.z;
    let q = Vec2::new(x, z).length();
    match scene {
        // Tapered cup with a loop. Its visible inner wall belongs to the object.
        0 | 1 => {
            let r = 0.50 + 0.09 * y;
            let cup = (q - r)
                .max(y.abs() - 0.60)
                .max((r - q - 0.055).min(y + 0.50))
                - 0.012;
            let ring = Vec2::new(
                (Vec2::new((x - 0.53) * 1.02, y * 0.91).length() - 318.0 / 1000.0).abs(),
                z,
            )
            .length()
                - 0.069;
            cup.min(ring)
        }
        // Slender supports, opening below a padded back
        2 | 3 => {
            let seat = cuboid(
                p - Vec3::new(0., 0.01, 0.),
                Vec3::new(0.49, 0.036, 0.363),
                0.068,
            );
            let foot = Vec3::new(
                x.abs() - 0.45 + y * 0.072,
                y + 0.38,
                z.abs() - 318.0 / 1000.0 + y * 0.046,
            );
            let legs = cuboid(foot, Vec3::new(0.026, 0.36, 0.028), 0.013);
            let back = cuboid(
                p - Vec3::new(0., 0.553, -0.325),
                Vec3::new(0.478, 0.154, 0.028),
                0.069,
            );
            let bars = cuboid(
                Vec3::new(x.abs() - 0.436, y - 0.29, z + 0.32),
                Vec3::new(0.02, 0.264, 0.023),
                0.021,
            );
            seat.min(legs).min(back).min(bars)
        }
        // Flat loop with substantial negative space, including a low, oblique view
        4 | 5 => {
            let hoop = Vec2::new(Vec2::new(x * 0.85, y).length() - 0.47, z).length() - 0.14;
            let foot = cuboid(
                p + Vec3::new(0., 0.614, 0.),
                Vec3::new(0.40, 0.025, 0.23),
                0.053,
            );
            hoop.min(foot)
        }
        // Independent topology with an open central span and an offset mast
        6 | 7 => {
            let arch = cuboid(p, Vec3::new(0.644, 0.46, 0.28), 0.07).max(-cuboid(
                p + Vec3::new(0., 0.30, 0.),
                Vec3::new(0.303, 0.47, 0.66),
                0.105,
            ));
            let mast = cuboid(
                p - Vec3::new(-0.55, 0.60, 0.),
                Vec3::new(0.018, 0.23, 0.053),
                0.017,
            );
            arch.min(mast)
        }
        // Fresh structures. No case identifiers appear in the questions.
        8 => {
            // Radial rim with a hollow axle and crossing spokes.
            let h = Vec2::new(x, y).length();
            let rim = Vec2::new(h - 0.59, z).length() - 0.084;
            let axle = (h - 0.142).max(z.abs() - 0.18);
            let spar = (x.abs().min(y.abs()) - 0.036)
                .max(z.abs() - 0.045)
                .max(h - 0.586);
            rim.min(axle).min(spar).max(0.065 - h)
        }
        9 => {
            // Rounded grille, three slots.
            let body = cuboid(p, Vec3::new(0.62, 0.43, 0.105), 0.086);
            let slot = cuboid(
                Vec3::new((x - 0.393 * (x / 0.393).round()).abs(), y, z),
                Vec3::new(0.046, 0.255, 0.45),
                0.081,
            );
            body.max(-slot)
        }
        10 => {
            // Low contrast trestle and a shelf.
            let beam = cuboid(p - Vec3::Y * 0.39, Vec3::new(0.76, 0.031, 0.284), 0.027);
            let strut = cuboid(
                Vec3::new((x.abs() - 0.42) + y * 0.34, y + 0.075, z.abs() - 0.19),
                Vec3::new(0.047, 0.47, 0.044),
                0.014,
            );
            beam.min(strut)
        }
        _ => {
            // Hollow oval with an off-centre pedestal, open lid.
            let h = Vec2::new(x * 0.72, y - 0.065).length();
            let shell = (h - 0.568).max(z.abs() - 0.153).max(0.41 - h);
            let base = cuboid(p + Vec3::Y * 0.572, Vec3::new(0.34, 0.089, 0.306), 0.045);
            shell.min(base)
        }
    }
}
fn source(scene: usize) -> (RgbImage, GrayImage, GrayImage) {
    source_at(scene, 0.)
}
fn source_at(scene: usize, yaw_delta: f32) -> (RgbImage, GrayImage, GrayImage) {
    let mut rgb = RgbImage::new(W, W);
    let mut truth = GrayImage::new(W, W);
    let mut shade = truth.clone();
    let odd = scene % 2 == 1;
    let yaw = [
        0.23f32, -0.404, 0.51, -0.32, 0.22, 0.79, -0.45, 0.21, 0.34, -0.24, -0.57, 0.79,
    ][scene]
        + yaw_delta;
    let front = Vec3::new(yaw.sin(), if odd { 0.36 } else { 0.21 }, yaw.cos()).normalize();
    let x = Vec3::Y.cross(front).normalize();
    let y = front.cross(x);
    let centre = if scene < 2 {
        Vec3::X * 0.156
    } else {
        Vec3::ZERO
    };
    let floor = [
        -0.614, -0.614, -0.753, -0.753, -0.693, -0.693, -0.53, -0.53, -0.674, -0.516, -0.559,
        -0.706,
    ][scene];
    let light = Vec3::new(if scene >= 8 { 0.56 } else { -0.83 }, 1.24, 0.54).normalize();
    let diffuse = if scene >= 8 {
        [
            Vec3::new(151., 68., 94.),
            Vec3::new(85., 123., 65.),
            Vec3::new(186., 165., 146.),
            Vec3::new(72., 75., 78.),
        ][scene - 8]
    } else if odd {
        Vec3::new(195., 137., 62.)
    } else {
        Vec3::new(55., 128., 148.)
    };
    for j in 0..W {
        for i in 0..W {
            let ray = centre
                + ((i as f32 + 0.5) / W as f32 - 0.5) * 2.32 * x
                + (0.5 - (j as f32 + 0.5) / W as f32) * 2.32 * y;
            let mut p = ray + front * 1.6;
            let mut hit = false;
            for _ in 0..84 {
                let gap = sdf(p, scene);
                if gap < 0.0008 {
                    hit = true;
                    break;
                }
                p -= front * gap;
                if p.y < floor || p.length_squared() > 6.0 {
                    break;
                }
            }
            let mut col;
            if hit {
                truth.put_pixel(i, j, Luma([255]));
                let grad = |d: Vec3| sdf(p + d * 0.002, scene) - sdf(p - d * 0.002, scene);
                let normal =
                    Vec3::new(grad(Vec3::X), grad(Vec3::Y), grad(Vec3::Z)).normalize_or_zero();
                let spec = normal
                    .dot((light + front).normalize())
                    .max(0.)
                    .powf(if odd { 76. } else { 12. });
                col = diffuse * (0.50 + 0.50 * normal.dot(light).max(0.) + 0.08 * normal.y)
                    + Vec3::splat(spec * if odd { 180. } else { 34. });
            } else {
                let q = ray + front * ((floor - ray.y) / front.y);
                let t = (q.x * 4. + q.z * 2.2).sin() * 4. + (34. * q.z + q.x * 3.6).sin() * 2.;
                let mut v = q + light * 0.002;
                let mut shadow = 1f32;
                for _ in 0..30 {
                    let d = sdf(v, scene);
                    if d < 0.003 {
                        shadow = 0.;
                        break;
                    }
                    shadow = shadow.min(9. * d / (v - q).length().max(0.003));
                    v += d * light;
                    if v.y > 1. || v.length_squared() > 10. {
                        break;
                    }
                }
                let dark = (1. - shadow) * 0.29;
                if dark > 0.125 {
                    shade.put_pixel(i, j, Luma([255]));
                }
                let base = if scene >= 8 {
                    Vec3::new(168., 160., 147.)
                } else if odd {
                    Vec3::new(189., 187., 176.)
                } else {
                    Vec3::new(185., 161., 134.)
                };
                col = (base + Vec3::splat(t)) * (1. - dark + 0.04 * q.z.tanh());
            }
            let noise = (i + W * j).wrapping_mul(0x95a4_57f3).rotate_left(7);
            col += Vec3::splat((noise % 9) as f32 - 4.);
            rgb.put_pixel(i, j, Rgb(col.to_array().map(|v| v as u8)));
        }
    }
    (rgb, truth, shade)
}
fn compare(a: &GrayImage, b: &GrayImage) -> f32 {
    let mut yes = 0;
    let mut either = 0;
    for (&x, &y) in a.as_raw().iter().zip(b.as_raw()) {
        yes += i32::from(x >= 128 && y >= 128);
        either += i32::from(x >= 128 || y >= 128);
    }
    yes as f32 / either.max(1) as f32
}

// Cheap alternative: what fraction of the proposed contour lacks a nearby RGB edge?
fn unsupported(rgb: &RgbImage, proposed: &GrayImage) -> (f32, [u32; 2]) {
    let mut border = 0;
    let mut missing = 0;
    let mut bins = [0u32; 64];
    let mut possible = [0u32; 64];
    let mut worst = (0, 0);
    for y in 2..W - 2 {
        for x in 2..W - 2 {
            if proposed[(x, y)][0] < 128 {
                continue;
            }
            if [(x - 1, y), (x + 1, y), (x, y + 1), (x, y - 1)]
                .iter()
                .all(|&p| proposed[p][0] >= 128)
            {
                continue;
            }
            let idx = ((y * 8 / W) * 8 + x * 8 / W) as usize;
            possible[idx] += 1;
            border += 1;
            let mut contrast = 0;
            for (a, b) in [
                ((x - 2, y), (x + 2, y)),
                ((x, y - 2), (x, y + 2)),
                ((x - 2, y - 2), (x + 2, y + 2)),
                ((x - 2, y + 2), (x + 2, y - 2)),
            ] {
                let delta = (0..3)
                    .map(|k| i32::from(rgb[a][k].abs_diff(rgb[b][k])))
                    .sum::<i32>();
                contrast = contrast.max(delta);
            }
            if contrast < 68 {
                missing += 1;
                bins[idx] += 1;
            }
        }
    }
    for (i, &v) in bins.iter().enumerate() {
        let score = v * v / possible[i].max(1);
        if score > worst.0 {
            worst = (score, i as u32);
        }
    }
    let delta = (worst.1 % 8, worst.1 / 8);
    let position = if worst.0 == 0 {
        [W / 2, W / 2]
    } else {
        [delta.0 * W / 8 + W / 16, delta.1 * W / 8 + W / 16]
    };
    (missing as f32 / border.max(1) as f32, position)
}
#[test]
#[ignore = "development controls for offline capture review"]
fn prepare_mask_review() {
    let path = PathBuf::from(std::env::var_os("BLUEDRAFT_REVIEW_DIR").unwrap());
    fs::create_dir(&path).unwrap();
    let mut rows = Vec::new();
    for scene in 0..12 {
        let (rgb, truth, shade) = source(scene);
        let found = super::foreground::segment(&rgb, None).unwrap_or_else(|_| GrayImage::new(W, W));
        rgb.save(path.join(format!("source-{scene}.png"))).unwrap();
        let mut cut = truth.clone();
        let mut bleed = truth.clone();
        let mut close = truth.clone();
        for y in 0..W {
            let first = (0..W).find(|&x| truth[(x, y)][0] > 0).unwrap_or(W);
            let last = (0..W).rev().find(|&x| truth[(x, y)][0] > 0).unwrap_or(0);
            for x in 0..W {
                if shade[(x, y)][0] > 0 {
                    bleed.put_pixel(x, y, Luma([255]));
                }
                if first <= x && x <= last {
                    close.put_pixel(x, y, Luma([255]));
                }
                if (scene < 2 && x > W * 72 / 100) || (scene >= 2 && y > W * 69 / 100) {
                    cut.put_pixel(x, y, Luma([0]));
                }
            }
        }
        for (kind, mask) in [&truth, &cut, &bleed, &close, &found]
            .into_iter()
            .enumerate()
        {
            let id = 5 * scene + kind;
            let start = std::time::Instant::now();
            let local = super::foreground::quality::measure(&rgb, mask);
            let cpu_us = start.elapsed().as_micros() as u64;
            let (risk, centre) = unsupported(&rgb, mask);
            let overlay = RgbImage::from_fn(W, W, |x, y| {
                if mask[(x, y)][0] < 128 {
                    return Rgb([30, 33, 39]);
                }
                rgb[(x, y)]
            });
            overlay.save(path.join(format!("cutout-{id}.png"))).unwrap();
            let [left, top] = centre.map(|c| c.saturating_sub(60).min(W - 120));
            let zoom = RgbImage::from_fn(480, 240, |x, y| {
                let pt = (left + (x % 240) / 2, top + y / 2);
                if x < 240 {
                    rgb[pt]
                } else {
                    overlay[pt]
                }
            });
            zoom.save(path.join(format!("detail-{id}.png"))).unwrap();
            rows.push(json!({"id":id,"scene":scene,"kind":kind,"iou":compare(mask,&truth),"edge_risk":risk,"cpu":local,"cpu_us":cpu_us,"cpu_risk":local.risk(),"crop":[left,top,120,120]}));
        }
    }
    fs::write(
        path.join("cases.json"),
        serde_json::to_vec_pretty(&rows).unwrap(),
    )
    .unwrap();
}

// Independent local-only stress case. Two hooks with an achromatic insert
// on a sweep. Different silhouette, lighting, colours and object structure.
#[test]
fn hooked_part_preserves_openings_and_neutral_insert() {
    use super::foreground::{quality::measure, segment};
    for shift in [-0.35f32, 0.23] {
        let mut truth = GrayImage::new(W, W);
        let mut shadowed = GrayImage::new(W, W);
        let image = RgbImage::from_fn(W, W, |x, y| {
            let u = x as f32 / W as f32;
            let v = y as f32 / W as f32;
            let a = Vec2::new((u - 0.399) * 0.90, v - 0.39);
            let b = Vec2::new(u - 0.629, (v - 0.526) * 1.13);
            let first = (a.length() - 0.187).abs() < 0.038 && (a.y < 0. || a.x < 0.053);
            let second = (b.length() - 0.181).abs() < 0.054 && (b.y > 0. || b.x > (-0.045));
            let connector = (u - 0.51).abs() < 0.093 && (v - 0.439).abs() < 0.057;
            let object = first || second || connector;
            let shade = Vec2::new((u - 0.57 - shift * 0.31) * 1.1, (v - 0.698) * 4.4).length();
            let in_shadow = shade < 0.297;
            if object || in_shadow {
                shadowed[(x, y)] = Luma([255]);
            }
            let tone = 1. + 0.16 * (u - 0.50) + shift * (v - 0.4);
            if object {
                truth[(x, y)] = Luma([255]);
                let colour = if connector {
                    [82., 83., 84.]
                } else if first {
                    [29., 122., 76.]
                } else {
                    [179., 54., 29.]
                };
                Rgb(colour.map(|c| (c * tone) as u8))
            } else {
                let light = 1. - 0.34 * ((0.323 - shade) * 16.).clamp(0., 1.);
                Rgb([184., 182., 189.].map(|c| (c * light * (1. + shift * (v - 0.4))) as u8))
            }
        });
        let found = segment(&image, None).expect("connected hooks");
        let iou = compare(&found, &truth);
        let clean = measure(&image, &truth);
        let contam = measure(&image, &shadowed);
        println!(
            "hooks {shift} IoU {iou:.4}, clean {:.3}, contaminated {:.3}",
            clean.risk(),
            contam.risk()
        );
        assert!(iou > 0.95);
        assert!(clean.risk() < 1.);
        assert!(contam.risk() >= 1.);
        assert_eq!(found[(180, 154)][0], 255);
    }
}
