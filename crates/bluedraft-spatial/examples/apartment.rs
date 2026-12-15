//! Reproducible measurement fixture, never used as input by the solver.
//! cargo run --release --example apartment -- <new output directory>
//! Pass only bundle.json to capture. held-out.json and truth.json are controls.
use anyhow::{ensure, Context, Result};
use glam::DVec3 as V;
use image::{ImageBuffer, Luma, Rgb, RgbImage};
use serde_json::{json, Value};
use std::{env, fs, path::Path};

const W: u32 = 144;
const H: u32 = 108;
const F: f64 = 67.;

struct Surface {
    name: &'static str,
    corner: V,
    across: V,
    along: V,
    color: [u8; 3],
}

impl Surface {
    fn hit(&self, origin: V, dir: V) -> Option<(f64, V)> {
        let n = self.across.cross(self.along);
        let t = n.dot(self.corner - origin) / n.dot(dir);
        if !t.is_finite() || t <= 0.05 {
            return None;
        }
        let p = origin + dir * t;
        for d in [self.across, self.along] {
            if !(0. ..=d.length_squared()).contains(&d.dot(p - self.corner)) {
                return None;
            }
        }
        Some((t, p))
    }
}

// Two connected rooms, an open slab and a loose floor block. The back
// recess is visible in RGB but the optical surface has no usable depth.
// Omit the ceiling so the reconstructed surfaces can be viewed from above.
fn scene() -> Vec<Surface> {
    let stone = [187, 192, 185];
    let wood = [173, 106, 64];
    let pale = [229, 220, 195];
    let blue = [80, 138, 166];
    let mut s = vec![];
    let mut add = |name, corner, across, along, color| {
        s.push(Surface {
            name,
            corner,
            across,
            along,
            color,
        })
    };
    let x = V::X;
    let y = V::Y;
    let z = V::Z;
    let corner = V::new(-2.9, -1.3, -2.);
    add("floor", corner + 2.7 * y, 5.8 * x, 7.6 * z, [154, 131, 97]);
    add("west", corner, 7.6 * z, 2.7 * y, stone);
    add("east", corner + 5.8 * x, 7.6 * z, 2.7 * y, stone);
    add("front", corner, 5.8 * x, 2.7 * y, pale);
    add("back", corner + 7.6 * z, 5.8 * x, 2.7 * y, pale);
    let partition = corner + 3.6 * z;
    add("partition_l", partition, 2.2 * x, 2.7 * y, pale);
    add("partition_r", partition + 3.6 * x, 2.2 * x, 2.7 * y, pale);
    add("header", partition + 2.2 * x, 1.4 * x, 0.60 * y, pale);
    let angle = 62_f64.to_radians();
    add(
        "angled_panel",
        partition + 2.2 * x + 0.60 * y,
        1.37 * (x * angle.cos() - z * angle.sin()),
        2.1 * y,
        blue,
    );
    let top = V::new(1.2, 0.7, -0.45);
    add("block_top", top, 0.80 * x, 0.65 * z, wood);
    add("block_front", top, 0.80 * x, 0.7 * y, wood);
    add("block_back", top + 0.65 * z, 0.80 * x, 0.7 * y, wood);
    add("block_left", top, 0.65 * z, 0.7 * y, wood);
    add("block_right", top + 0.8 * x, 0.65 * z, 0.7 * y, wood);
    s
}

fn observe(dir: &Path, id: usize, cam: V, yaw: f64, surfaces: &[Surface]) -> Result<Value> {
    let (s, c) = yaw.to_radians().sin_cos();
    let right = V::new(c, 0., -s);
    let forward = V::new(s, 0., c);
    let (cx, cy) = ((W - 1) as f64 / 2., (H - 1) as f64 / 2.);
    let mut rgb = RgbImage::new(W, H);
    let mut depth = ImageBuffer::from_pixel(W, H, Luma([0u16]));
    for v in 0..H {
        for u in 0..W {
            let ray = forward + right * ((u as f64 - cx) / F) + V::Y * ((v as f64 - cy) / F);
            let hit = surfaces
                .iter()
                .filter_map(|surface| surface.hit(cam, ray).map(|(t, p)| (t, p, surface)))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((d, p, face)) = hit {
                let dropout = face.name == "back" && p.x > 1.25 && p.x < 2.35 && p.y > -0.68;
                let joint = p
                    .to_array()
                    .iter()
                    .any(|x| (x * 2.4).rem_euclid(1.) < 0.025);
                let shade = if joint { 0.7 } else { 1.0 };
                rgb[(u, v)] = Rgb(if dropout {
                    [31, 53, 66]
                } else {
                    face.color.map(|n| (shade * n as f64) as u8)
                });
                if !dropout {
                    depth[(u, v)] = Luma([(d * 1000.).round() as u16]);
                }
            } else {
                rgb[(u, v)] = Rgb([156, 175, 178]);
            }
        }
    }
    let label = format!("view-{id:02}");
    let color = format!("{label}.png");
    let range = format!("{label}-mm.png");
    rgb.save(dir.join(&color))?;
    depth.save(dir.join(&range))?;
    Ok(json!({"rgb":color,"depth":range,"time_ms":id*500,
    "intrinsics":[F,F,cx,cy],"camera_to_world":[
        [c,0.,s,cam.x],[0.,1.,0.,cam.y],[-s,0.,c,cam.z],[0.,0.,0.,1.]
    ]}))
}

#[derive(serde::Deserialize)]
struct Control {
    frames: Vec<Sample>,
}
#[derive(serde::Deserialize)]
struct Sample {
    depth: String,
    intrinsics: [f64; 4],
    camera_to_world: [[f64; 4]; 4],
}

// Project patch evidence into an independent sensor frame. The solver never
// sees this frame or the analytic surfaces used to synthesize the fixture.
// Missing and excess surfaces are both charged against the same denominator.
fn check(report: &bluedraft_spatial::analyze::DepthReport, file: &Path) -> Result<Value> {
    let control: Control = serde_json::from_slice(&fs::read(file)?)?;
    let dir = file.parent().context("missing path")?.canonicalize()?;
    let surfaces: Vec<_> = report
        .patches
        .iter()
        .map(|p| {
            let across = V::from(p.u) * p.size_m[0];
            let along = V::from(p.v) * p.size_m[1];
            Surface {
                name: "",
                corner: V::from(p.center_m) - (across + along) / 2.,
                across,
                along,
                color: [0; 3],
            }
        })
        .collect();
    let mut visible = 0usize;
    let mut missing = 0usize;
    let mut nearer = 0usize;
    let mut farther = 0usize;
    let mut agree = 0usize;
    let mut error = 0.;
    for sample in control.frames {
        let pose = sample.camera_to_world;
        let axis = |i| V::new(pose[0][i], pose[1][i], pose[2][i]);
        let [fx, fy, cx, cy] = sample.intrinsics;
        let file = dir.join(sample.depth).canonicalize()?;
        ensure!(file.starts_with(&dir), "expected a local sample");
        let image::DynamicImage::ImageLuma16(depth) = image::open(file)? else {
            anyhow::bail!("expected 16-bit depth")
        };
        for (i, j, &Luma([d])) in depth.enumerate_pixels() {
            if d == 0 {
                continue;
            }
            visible += 1;
            let ray = axis(2) + axis(0) * ((i as f64 - cx) / fx) + axis(1) * ((j as f64 - cy) / fy);
            let hit = surfaces
                .iter()
                .filter_map(|s| s.hit(axis(3), ray).map(|a| a.0))
                .min_by(f64::total_cmp);
            let Some(z) = hit else {
                missing += 1;
                continue;
            };
            let delta = z - d as f64 * 0.001;
            if delta < -0.02 {
                nearer += 1;
            } else if delta > 0.02 {
                farther += 1;
            } else {
                agree += 1;
            }
            error += delta.abs();
        }
    }
    ensure!(visible > 0, "held-out capture has no depth");
    let overlap = visible - missing;
    Ok(
        json!({"observed_rays":visible,"uncovered":missing,"unexpected_nearer":nearer,
        "unexpected_farther":farther,"within_20mm":agree,"fraction_within_20mm":agree as f64/visible as f64,
        "covered_mae_m":(overlap>0).then(||error/overlap as f64)}),
    )
}

fn verify(args: &mut impl Iterator<Item = std::ffi::OsString>) -> Result<()> {
    let arg = args
        .next()
        .context("supply the observations.json or fixture directory")?;
    let input = Path::new(&arg);
    let fixture = input.is_dir();
    let started = std::time::Instant::now();
    let obs: bluedraft_spatial::Observations = if fixture {
        // In-memory diagnostic only, never used to persist review metadata.
        bluedraft_spatial::intake::capture(&input.join("bundle.json"), "room", None, |_| {
            String::new()
        })?
    } else {
        serde_json::from_slice(&fs::read(input)?)?
    };
    let elapsed = started.elapsed().as_millis();
    let report = obs.depth.context("missing depth")?;
    let held = if fixture {
        input.join("held-out.json")
    } else {
        args.next().context("supply held-out.json")?.into()
    };
    let metrics = check(&report, &held)?;
    let result = if fixture {
        json!({"diagnostic_ms":elapsed,"survey":report,"held_out":metrics})
    } else {
        metrics
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let dir = args.next().context("supply an empty output directory")?;
    if dir == "--verify" {
        return verify(&mut args);
    }
    let dir = Path::new(&dir);
    fs::create_dir_all(dir)?;
    ensure!(
        dir.read_dir()?.next().is_none(),
        "output directory must be empty"
    );
    let surfaces = scene();
    let mut observations = vec![];
    for (x, z) in [
        (-2.2, -1.40),
        (2.20, -1.30),
        (-2.15, 1.15),
        (2.15, 1.15),
        (-2.10, 2.12),
        (2.10, 2.12),
        (-2.15, 5.05),
        (2.15, 5.05),
    ] {
        let cam = V::new(x, 0.05, z);
        for yaw in [0., 90., 180., 270.] {
            observations.push(observe(dir, observations.len(), cam, yaw, &surfaces)?);
        }
    }
    let held = observe(
        dir,
        observations.len(),
        V::new(0.43, 0.12, -1.55),
        -6.5,
        &surfaces,
    )?;
    let ground:Vec<_>=surfaces.iter().map(|s|json!({
        "id":s.name,"corner_m":s.corner.to_array(),"across_m":s.across.to_array(),"along_m":s.along.to_array()
    })).collect();
    for (name, data) in [
        ("bundle", json!({"frames":observations})),
        ("held-out", json!({"frames":[held]})),
        (
            "truth",
            json!({"description":"Synthetic two-room, open ceiling, mm axial depth, +Y down. No depth on a recessed panel. Ground truth only.",
            "surfaces":ground,"opening_m":{"min":[-0.70,-0.70,1.60],"max":[0.70,1.40,1.60]},
            "depth_dropout_m":{"min":[1.25,-0.68,5.60],"max":[2.35,1.4,5.60]}}),
        ),
    ] {
        fs::write(
            dir.join(format!("{name}.json")),
            serde_json::to_vec_pretty(&data)?,
        )?;
    }
    Ok(())
}
