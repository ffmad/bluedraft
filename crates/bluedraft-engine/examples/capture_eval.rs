//! Local control for object video. Split the clip before tracking and render
//! the actual GLB at cameras interpolated *without* the reserved observations.
//! See SPATIAL.md. This tool never trains or changes reconstruction parameters.
use anyhow::{bail, ensure, Context, Result};
use bluedraft_engine::digest::sha256_hex;
use bluedraft_spatial::video::decode::{decode_local_video, MAX_VIDEO_FRAMES};
use glam::{DMat3, DQuat, DVec3, Vec2, Vec3};
use image::{GrayImage, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

#[derive(Serialize, Deserialize)]
struct Slot {
    id: usize,
}
#[derive(Serialize, Deserialize)]
struct Split {
    n: usize,
    w: u32,
    h: u32,
    hold: [Slot; 2],
    frame_hashes: Vec<String>,
}
fn split(movie: &Path, out: &Path, ids: [usize; 2]) -> Result<()> {
    let frames = decode_local_video(movie, 12., 480, MAX_VIDEO_FRAMES)?;
    let n = frames.len();
    ensure!(
        ids[0] > 0 && ids[1] < n.saturating_sub(1) && ids[1].saturating_sub(ids[0]) >= 2,
        "choose two separated, interior frames"
    );
    let (w, h) = frames[0].rgb.dimensions();
    let held = |i| ids.contains(&i);
    for &i in &ids {
        ensure!(
            frames
                .iter()
                .enumerate()
                .all(|(j, s)| i == j || s.rgb != frames[i].rgb),
            "duplicate frame at {i}"
        );
    }
    let train = out.join("train.mkv");
    fs::create_dir(out)?;
    let mut child = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-n",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{w}x{h}"),
            "-r",
            "12",
            "-i",
            "pipe:0",
            "-filter_threads",
            "1",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgr0",
        ])
        .arg(&train)
        .stdin(Stdio::piped())
        .spawn()?;
    let written = (|| -> Result<()> {
        let mut sink = child.stdin.take().context("ffmpeg stdin")?;
        for (i, f) in frames.iter().enumerate() {
            if held(i) {
                f.rgb.save(out.join(format!("source_{i:04}.png")))?
            } else {
                sink.write_all(f.rgb.as_raw())?
            }
        }
        Ok(())
    })();
    let status = child.wait()?;
    written?;
    ensure!(status.success(), "lossless video failed");
    let check = decode_local_video(&train, 12., 480, MAX_VIDEO_FRAMES)?;
    ensure!(
        check.len() == n - 2
            && frames
                .iter()
                .enumerate()
                .filter(|(i, _)| !held(*i))
                .zip(check)
                .all(|((_, a), b)| a.rgb == b.rgb),
        "RGB roundtrip mismatch"
    );
    fs::write(
        out.join("manifest.json"),
        serde_json::to_vec_pretty(&Split {
            n,
            w,
            h,
            hold: ids.map(|id| Slot { id }),
            frame_hashes: frames.iter().map(|f| sha256_hex(f.rgb.as_raw())).collect(),
        })?,
    )?;
    Ok(())
}
#[derive(Deserialize)]
struct Frame {
    frame_index: usize,
    eye: [f64; 3],
    target: [f64; 3],
    up: [f64; 3],
    pose_source: String,
}
#[derive(Deserialize)]
struct Lens {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    width: u32,
    height: u32,
}
#[derive(Deserialize)]
struct Capture {
    intrinsics: Lens,
    frames: Vec<Frame>,
}
impl Frame {
    fn rotation(&self) -> DQuat {
        let z = (DVec3::from(self.target) - DVec3::from(self.eye)).normalize();
        let x = z.cross(DVec3::from(self.up)).normalize();
        DQuat::from_mat3(&DMat3::from_cols(x, z.cross(x), z))
    }
}
fn view(c: &Capture, i: usize, withheld: bool) -> Result<(DVec3, DMat3, bool)> {
    let find = |j| {
        c.frames
            .iter()
            .find(|f| f.frame_index == j)
            .context("missing recorded camera")
    };
    let (a, b) = if withheld {
        (
            find(i.checked_sub(1).context("missing preceding camera")?)?,
            find(i)?,
        )
    } else {
        (find(i)?, find(i)?)
    };
    let direct = |f: &Frame| {
        matches!(
            f.pose_source.as_str(),
            "anchor" | "keyframe_pnp" | "frame_pnp"
        )
    };
    let r = a.rotation().slerp(b.rotation(), 0.5);
    ensure!(r.is_finite(), "invalid rotation");
    Ok((
        (DVec3::from(a.eye) + DVec3::from(b.eye)) * 0.5,
        DMat3::from_quat(r).transpose(),
        direct(a) && direct(b),
    ))
}
struct Model {
    v: Vec<[f32; 3]>,
    uv: Vec<[f32; 2]>,
    indices: Vec<u32>,
    atlas: RgbImage,
}
fn load(path: &Path) -> Result<Model> {
    let g = gltf::Gltf::open(path)?;
    let bin = g.blob.as_deref().context("expected an embedded capture")?;
    ensure!(
        g.nodes().len() == 1 && g.meshes().len() == 1 && g.buffers().len() == 1,
        "expected single object"
    );
    let node = g.nodes().next().context("missing root")?;
    ensure!(
        node.transform().matrix() == glam::Mat4::IDENTITY.to_cols_array_2d(),
        "non-identity transform"
    );
    let mesh = node.mesh().context("root needs mesh")?;
    ensure!(
        mesh.primitives().len() == 1,
        "expected single capture primitive"
    );
    let p = mesh.primitives().next().context("missing primitive")?;
    ensure!(
        p.mode() == gltf::mesh::Mode::Triangles,
        "expected triangles"
    );
    let reader = p.reader(|_| Some(bin));
    let v: Vec<_> = reader.read_positions().context("positions")?.collect();
    let uv: Vec<_> = reader
        .read_tex_coords(0)
        .context("uv")?
        .into_f32()
        .collect();
    let indices: Vec<_> = reader
        .read_indices()
        .context("indices")?
        .into_u32()
        .collect();
    ensure!(
        indices.len() % 3 == 0
            && uv.len() == v.len()
            && indices.iter().all(|&i| (i as usize) < v.len()),
        "inconsistent indices"
    );
    let img = p
        .material()
        .pbr_metallic_roughness()
        .base_color_texture()
        .context("atlas")?
        .texture()
        .source();
    let gltf::image::Source::View { view, .. } = img.source() else {
        bail!("external image")
    };
    let atlas = image::load_from_memory(
        bin.get(view.offset()..view.offset().checked_add(view.length()).context("length")?)
            .context("texture bounds")?,
    )?
    .to_rgb8();
    Ok(Model {
        v,
        uv,
        indices,
        atlas,
    })
}
fn bilinear(tex: &RgbImage, uv: Vec2) -> Rgb<u8> {
    let x = (uv.x * tex.width() as f32 - 0.5).clamp(0., (tex.width() - 1) as f32);
    let y = (uv.y * tex.height() as f32 - 0.5).clamp(0., (tex.height() - 1) as f32);
    let x0 = x as u32;
    let y0 = y as u32;
    let x1 = (x0 + 1).min(tex.width() - 1);
    let y1 = (y0 + 1).min(tex.height() - 1);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    Rgb(std::array::from_fn(|i| {
        let row = |j| mix(tex[(x0, j)][i] as f32, tex[(x1, j)][i] as f32, x.fract());
        mix(row(y0), row(y1), y.fract()).round() as u8
    }))
}
fn project(m: &Model, l: &Lens, eye: DVec3, r: DMat3) -> (RgbImage, GrayImage) {
    let (w, h) = (l.width, l.height);
    let mut zbuf = vec![0f32; (w * h) as usize];
    let mut rgb = RgbImage::from_pixel(w, h, Rgb([22, 26, 31]));
    let mut mask = GrayImage::new(w, h);
    let points: Vec<_> =
        m.v.iter()
            .map(|p| {
                let v = r * (Vec3::from_array(*p).as_dvec3() - eye);
                (
                    Vec2::new(
                        (l.cx + v.x * l.fx / v.z) as f32,
                        (l.cy + v.y * l.fy / v.z) as f32,
                    ),
                    1. / v.z as f32,
                )
            })
            .collect();
    for t in m.indices.chunks_exact(3) {
        let ids = [t[0] as usize, t[1] as usize, t[2] as usize];
        let [(a, az), (b, bz), (c, cz)] = ids.map(|i| points[i]);
        if az.min(bz).min(cz) <= 0. {
            continue;
        }
        let u = b - a;
        let v = c - a;
        let det = u.perp_dot(v);
        if det.abs() < 1e-9 {
            continue;
        }
        let lo = a.min(b).min(c).floor().as_uvec2();
        let hi = a.max(b).max(c).ceil().as_uvec2();
        let [i, j, k] = ids.map(|q| Vec2::from(m.uv[q]));
        for y in lo.y..hi.y.min(h) {
            for x in lo.x..hi.x.min(w) {
                let d = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - a;
                let s = d.perp_dot(v) / det;
                let t = u.perp_dot(d) / det;
                if s.min(t).min(1. - s - t) < -1e-6 {
                    continue;
                }
                let weights = Vec3::new((1. - s - t) * az, s * bz, t * cz);
                let z = weights.element_sum();
                let old = &mut zbuf[(y * w + x) as usize];
                if z <= *old {
                    continue;
                }
                *old = z;
                mask[(x, y)].0[0] = 255;
                rgb[(x, y)] = bilinear(
                    &m.atlas,
                    (i * weights.x + j * weights.y + k * weights.z) / z,
                );
            }
        }
    }
    (rgb, mask)
}
// Average local structural agreement on 8x8 windows over overlapping foreground.
// Keep a fixed-domain loss too. Ignoring misses would reward a shrinking mesh.
fn measure(a: &RgbImage, am: &GrayImage, b: &RgbImage, bm: &GrayImage) -> Result<Value> {
    let (w, h) = am.dimensions();
    ensure!(
        [a.dimensions(), b.dimensions(), bm.dimensions()]
            .iter()
            .all(|&d| d == (w, h)),
        "image size mismatch"
    );
    let (mut hits, mut extra, mut miss, mut abs, mut ssim, mut blocks) =
        (0usize, 0usize, 0usize, 0u64, 0., 0);
    let luminance = |p: Rgb<u8>| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
    for r in (0..h).step_by(8) {
        for c in (0..w).step_by(8) {
            let (mut n, mut x, mut y, mut xx, mut yy, mut xy) = (0., 0., 0., 0., 0., 0.);
            for j in r..(r + 8).min(h) {
                for i in c..(c + 8).min(w) {
                    let p = (i, j);
                    match (am[p][0] >= 128, bm[p][0] >= 128) {
                        (true, true) => {
                            hits += 1;
                            for ch in 0..3 {
                                abs += a[p][ch].abs_diff(b[p][ch]) as u64;
                            }
                            let (s, t) = (luminance(a[p]), luminance(b[p]));
                            n += 1.;
                            x += s;
                            y += t;
                            xx += s * s;
                            yy += t * t;
                            xy += s * t;
                        }
                        (false, true) => extra += 1,
                        (true, false) => miss += 1,
                        _ => (),
                    }
                }
            }
            if n >= 32. {
                x /= n;
                y /= n;
                ssim += (2. * x * y + 6.5025) * (2. * (xy / n - x * y) + 58.5225)
                    / ((x * x + y * y + 6.5025) * (xx / n - x * x + yy / n - y * y + 58.5225));
                blocks += 1;
            }
        }
    }
    let fg = hits + miss;
    ensure!(fg > 0, "empty annotation");
    Ok(
        json!({"iou":hits as f64/(fg+extra) as f64,"recall":hits as f64/fg as f64,
 "reference_pixels":fg,"intersection":hits,"extra":extra,
 "foreground_l1":(abs as f64/3.+miss as f64*255.)/fg as f64,
 "intersection_l1":(hits>0).then(||abs as f64/(3*hits) as f64),
 "overlap_ssim":(blocks>0).then(||ssim/blocks as f64),"blocks":blocks}),
    )
}
fn original_index(train: usize, held: &[Slot; 2]) -> usize {
    // The indices in the manifest are from the uncut video.
    held.iter()
        .fold(train, |ix, h| ix + usize::from(h.id <= ix))
}

fn verify_split(s: &Split) -> Result<()> {
    let [a, b] = s.hold.each_ref().map(|h| h.id);
    ensure!(
        s.n == s.frame_hashes.len()
            && a > 0
            && b < s.n.saturating_sub(1)
            && b.saturating_sub(a) >= 2,
        "invalid held frame indices or digest count"
    );
    for k in [a, b] {
        ensure!(
            s.frame_hashes
                .iter()
                .filter(|h| **h == s.frame_hashes[k])
                .count()
                == 1,
            "repeated reserved frame"
        );
    }
    Ok(())
}

fn score(control: &Path, dir: &Path, held: bool, renders: Option<&Path>) -> Result<Value> {
    let s: Split = serde_json::from_slice(&fs::read(control.join("manifest.json"))?)?;
    let j: Value = serde_json::from_slice(&fs::read(dir.join("video.json"))?)?;
    verify_split(&s)?;
    let obj = &j["object"];
    if obj["status"] == "rejected" {
        return Ok(json!({"status":"rejected","reason":obj["reason"]}));
    }
    ensure!(obj["status"] == "ok", "incomplete capture");
    let glb = dir.join("object.glb");
    let sha = sha256_hex(&fs::read(&glb)?);
    let obs: Value = serde_json::from_slice(&fs::read(dir.join("observations/index.json"))?)?;
    ensure!(
        obs["glb_sha256"].as_str() == Some(sha.as_str()),
        "observation digest does not match the mesh"
    );
    let retained = obs["frames"].as_array().context("no observation frames")?;
    ensure!(!retained.is_empty(), "missing frame evidence");
    for f in retained {
        let ord = f["frame_index"]
            .as_u64()
            .context("invalid observation index")? as usize;
        ensure!(ord < s.n, "invalid frame index");
        let i = if held {
            original_index(ord, &s.hold)
        } else {
            ord
        };
        let expected = s.frame_hashes.get(i).context("observation outside split")?;
        ensure!(
            f["rgb8_sha256"].as_str() == Some(expected.as_str()),
            "capture and split differ at frame {i}"
        );
    }
    let m = load(&glb)?;
    let n = j["metrics"]["frames_decoded"]
        .as_u64()
        .context("missing count")? as usize;
    let c: Capture = serde_json::from_value(j)?;
    ensure!(
        s.n == n + if held { 2 } else { 0 }
            && (s.w, s.h) == (c.intrinsics.width, c.intrinsics.height),
        "wrong clip dimensions or frame count"
    );
    let mut views = Vec::new();
    if let Some(r) = renders {
        fs::create_dir(r)?
    }
    for (pos, t) in s.hold.iter().enumerate() {
        let i = t.id;
        let src = image::open(control.join(format!("source_{i:04}.png")))?.into_rgb8();
        ensure!(
            sha256_hex(src.as_raw()) == s.frame_hashes[i],
            "source changed at frame {i}"
        );
        let reference = image::open(control.join(format!("mask_{i:04}.png")))?.into_luma8();
        let (eye, r, direct) = view(
            &c,
            if held {
                i.checked_sub(pos).context("invalid frame id")?
            } else {
                i
            },
            held,
        )?;
        let (rgb, mask) = project(&m, &c.intrinsics, eye, r);
        let mut rec = measure(&src, &reference, &rgb, &mask)?;
        rec["frame"] = json!(i);
        rec["mask8_sha256"] = json!(sha256_hex(reference.as_raw()));
        rec["direct_neighbors"] = json!(direct);
        if let Some(out) = renders {
            rgb.save(out.join(format!("rgb_{i:04}.png")))?;
            mask.save(out.join(format!("mask_{i:04}.png")))?;
        }
        views.push(rec);
    }
    Ok(json!({"status":"ok","glb_sha256":sha,"withheld":held,"views":views}))
}
fn main() -> Result<()> {
    let a = std::env::args().collect::<Vec<_>>();
    match (a.get(1).map(String::as_str), a.len()) {
        (Some("split"), 6) => split(
            Path::new(&a[2]),
            Path::new(&a[3]),
            [a[4].parse()?, a[5].parse()?],
        )?,
        (Some("held" | "full"), 4 | 5) => println!(
            "{}",
            score(
                Path::new(&a[2]),
                Path::new(&a[3]),
                a[1] == "held",
                a.get(4).map(Path::new)
            )?
        ),
        _ => bail!(
            "split VIDEO NEW_FOLDER INDEX INDEX | held|full FIXTURE CAPTURE [NEW_RENDER_FOLDER]"
        ),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn adjacent_to_both_exclusions_is_never_a_reserved_sample() {
        let mut split = Split {
            n: 7,
            w: 80,
            h: 80,
            hold: [Slot { id: 1 }, Slot { id: 3 }],
            frame_hashes: (0..7).map(|i| i.to_string()).collect(),
        };
        verify_split(&split).unwrap();
        assert_eq!(
            [0, 1, 2, 3, 4].map(|i| original_index(i, &split.hold)),
            [0, 2, 4, 5, 6]
        );
        split.frame_hashes[5] = "1".to_string();
        assert!(verify_split(&split).is_err());
    }
    #[test]
    fn loss_charges_missing_pixels_even_if_remaining_pixels_are_perfect() {
        let rgb = RgbImage::new(8, 8);
        let fg = GrayImage::from_pixel(8, 8, image::Luma([255]));
        let half = GrayImage::from_fn(8, 8, |i, _| image::Luma([if i < 4 { 255 } else { 0 }]));
        let m = measure(&rgb, &fg, &rgb, &half).unwrap();
        assert_eq!(m["intersection_l1"], 0.);
        assert_eq!(m["foreground_l1"], 127.5);
        assert_eq!(m["iou"], 0.5);
        assert_eq!(m["overlap_ssim"], 1.);
    }
}
