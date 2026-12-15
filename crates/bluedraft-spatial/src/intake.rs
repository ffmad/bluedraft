mod scan;

use crate::{
    analyze::{self, Region, Survey},
    validate_id, Observations, Source, VERSION,
};
use anyhow::{bail, ensure, Context, Result};
use image::{DynamicImage, GrayImage, ImageReader};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

const MAX_FRAMES: usize = 1200;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    frames: Vec<Sample>,
    #[serde(default)]
    regions: Vec<Region>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    rgb: String,
    time_ms: Option<u64>,
    depth: Option<String>,
    intrinsics: Option<[f64; 4]>,
    camera_to_world: Option<[[f64; 4]; 4]>,
}

fn under(base: &Path, name: &str) -> Result<PathBuf> {
    let p = base.join(name).canonicalize()?;
    ensure!(
        p.starts_with(base) && p.is_file() && !Path::new(name).is_absolute(),
        "frame must be local to the bundle"
    );
    Ok(p)
}
fn image(path: &Path) -> Result<DynamicImage> {
    let mut reader = ImageReader::open(path)?.with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(256 * 1024 * 1024);
    limits.max_image_height = Some(16384);
    limits.max_image_width = Some(16384);
    reader.limits(limits);
    Ok(reader.decode()?)
}
pub fn working_image(path: &Path) -> Result<DynamicImage> {
    let im = image(path)?;
    Ok(if im.width().max(im.height()) > 1024 {
        im.thumbnail(1024, 1024)
    } else {
        im
    })
}
fn gray(path: &Path) -> Result<GrayImage> {
    Ok(working_image(path)?.into_luma8())
}

pub fn still_signature(path: &Path, hash: fn(&[u8]) -> String) -> Result<([u32; 2], String)> {
    let im = gray(path)?;
    Ok(([im.width(), im.height()], hash(im.as_raw())))
}

/// The host supplies a digest for the sampled evidence to bind replay to a capture.
/// Pixel buffers and original paths do not leave this call.
pub fn capture(
    input: &Path,
    subject: &str,
    width_mm: Option<f64>,
    hash: fn(&[u8]) -> String,
) -> Result<Observations> {
    read_capture(input, subject, width_mm, hash, None)
}

/// Only called during an explicit proposal or an independent RGB check.
/// Retain a bounded number of decoded working rasters in memory, never in the review.
pub fn rasters(input: &Path, hash: fn(&[u8]) -> String) -> Result<(Observations, Vec<GrayImage>)> {
    let mut pixels = vec![];
    let obs = read_capture(input, "capture", None, hash, Some(&mut pixels))?;
    ensure!(
        obs.depth.is_none(),
        "use the registered depth path for calibrated bundles"
    );
    Ok((obs, pixels))
}

fn read_capture(
    input: &Path,
    subject: &str,
    width_mm: Option<f64>,
    hash: fn(&[u8]) -> String,
    mut images: Option<&mut Vec<GrayImage>>,
) -> Result<Observations> {
    validate_id(subject)?;
    if let Some(v) = width_mm {
        ensure!(v.is_finite() && v > 0., "expected positive width in mm");
    }
    let input = input.canonicalize()?;
    ensure!(input.is_file(), "expected a file");
    let mut frames = vec![];
    let mut previous = None;
    let mut survey = Survey::default();
    let mut push = |im: GrayImage, time: Option<u64>, extra: &[u8]| -> Result<()> {
        ensure!(im.width() >= 8 && im.height() >= 8, "frame too small");
        let mut digest = hash(im.as_raw());
        if !extra.is_empty() {
            digest = hash(&[digest.as_bytes(), extra].concat());
        }
        let (m, thumb) = analyze::measure(&im, previous.as_ref(), frames.len(), time, digest);
        previous = Some(thumb);
        if let Some(list) = images.as_mut() {
            ensure!(
                list.len() < 64
                    && list
                        .first()
                        .is_none_or(|f| f.dimensions() == im.dimensions()),
                "use at most 64 aligned RGB frames of the same size"
            );
            list.push(im);
        }
        frames.push(m);
        Ok(())
    };
    let source = match input
        .extension()
        .and_then(|v| v.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "json" => {
            ensure!(
                fs::metadata(&input)?.len() <= 8 * 1024 * 1024,
                "capture manifest too large"
            );
            let bundle: Bundle = serde_json::from_slice(&fs::read(&input)?)?;
            ensure!(
                (1..=MAX_FRAMES).contains(&bundle.frames.len()),
                "expected 1..={MAX_FRAMES} frames"
            );
            let base = input.parent().context("missing directory")?;
            survey = Survey::new(bundle.regions)?;
            let mut last = None;
            for sample in &bundle.frames {
                if let Some(t) = sample.time_ms {
                    ensure!(last.is_none_or(|l| t > l), "timestamps must increase");
                    last = Some(t);
                }
            }
            // Decode RGB and depth frames in parallel batches across CPU cores while preserving
            // exact deterministic frame order for temporal diffing and depth survey integration.
            struct DecodedFrame {
                gray: GrayImage,
                rgb: Option<image::RgbImage>,
                time_ms: Option<u64>,
                depth: Option<(image::ImageBuffer<image::Luma<u16>, Vec<u16>>, [f64; 4], [[f64; 4]; 4], Vec<u8>)>,
            }
            let decode_one = |sample: &Sample| -> Result<DecodedFrame> {
                let rgb_dyn = working_image(&under(base, &sample.rgb)?)?;
                let gray_im = rgb_dyn.to_luma8();
                let depth_rec = match (&sample.depth, sample.intrinsics, sample.camera_to_world) {
                    (None, None, None) => None,
                    (Some(path), Some(k), Some(pose)) => {
                        let path = under(base, path)?;
                        let DynamicImage::ImageLuma16(im) = image(&path)? else {
                            bail!("expected single-channel u16 depth in millimetres")
                        };
                        let extra = serde_json::to_vec(&(
                            k,
                            pose,
                            im.dimensions(),
                            hash(
                                im.as_raw()
                                    .iter()
                                    .flat_map(|v| v.to_le_bytes())
                                    .collect::<Vec<_>>()
                                    .as_slice(),
                            ),
                        ))?;
                        Some((im, k, pose, extra))
                    }
                    _ => bail!("depth, intrinsics and camera_to_world must be supplied together"),
                };
                let rgb_im = depth_rec.as_ref().map(|_| rgb_dyn.to_rgb8());
                Ok(DecodedFrame {
                    gray: gray_im,
                    rgb: rgb_im,
                    time_ms: sample.time_ms,
                    depth: depth_rec,
                })
            };
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(8)
                .max(1);
            // Process in bounded batches of 32 frames so memory stays capped even on 1,200-frame bundles.
            for batch in bundle.frames.chunks(32) {
                let decoded: Vec<Result<DecodedFrame>> = if threads > 1 && batch.len() >= 4 {
                    let chunk = batch.len().div_ceil(threads);
                    std::thread::scope(|s| {
                        let handles: Vec<_> = batch
                            .chunks(chunk)
                            .map(|slice| {
                                s.spawn(move || slice.iter().map(decode_one).collect::<Vec<_>>())
                            })
                            .collect();
                        handles
                            .into_iter()
                            .flat_map(|h| h.join().unwrap())
                            .collect()
                    })
                } else {
                    batch.iter().map(decode_one).collect()
                };
                for item in decoded {
                    let d = item?;
                    let extra = if let Some((im, k, pose, ex)) = d.depth {
                        survey.integrate_with_rgb(&im, d.rgb.as_ref(), k, pose)?;
                        ex
                    } else {
                        vec![]
                    };
                    push(d.gray, d.time_ms, &extra)?;
                }
            }
            Source::Bundle
        }
        "ply" | "obj" | "glb" => {
            let (pts, raw) = scan::load_scan_points(&input)?;
            survey.integrate_point_cloud(&pts)?;
            frames.push(analyze::Frame {
                index: 0,
                time_ms: None,
                digest: hash(&raw),
                size: [1, 1],
                sharpness: 100.0,
                clipped_fraction: 0.0,
                low_detail: false,
                duplicate: false,
                change: None,
                mask_reliable: true,
                asymmetric: None,
                silhouette_residual: None,
                structural: None,
            });
            Source::Bundle
        }
        "mp4" | "m4v" | "mov" | "mkv" | "webm" => {
            decode(&input, |frame, index| {
                push(frame, Some(index as u64 * 500), &[])
            })?;
            Source::Video
        }
        _ => {
            push(gray(&input)?, None, &[])?;
            Source::Image
        }
    };
    ensure!(!frames.is_empty(), "no frames decoded");
    if frames.len() >= 5 {
        // Exposure and scene texture vary widely. Compare Laplacian energy to
        // the clip's median too, without using a low score as a semantic claim.
        let mut energies: Vec<_> = frames.iter().map(|f| f.sharpness).collect();
        energies.sort_by(f64::total_cmp);
        for frame in &mut frames {
            frame.low_detail |= frame.sharpness < energies[energies.len() / 2] * 0.35;
        }
    }
    let keyframes = analyze::select_frames(&frames);
    Ok(Observations {
        schema: VERSION,
        analysis_version: Some(2),
        subject: subject.to_owned(),
        source,
        width_mm,
        frames,
        keyframes,
        depth: survey.report(),
    })
}

// Restrict formats to local media containers. No playlist, shell or network input.
// fps samples by presentation time, even on variable-frame-rate phone footage.
fn decode(path: &Path, mut emit: impl FnMut(GrayImage, usize) -> Result<()>) -> Result<()> {
    let bin = bluedraft_toolchain::find_in_path("ffmpeg")
        .context("install ffmpeg for video, or provide a local JSON frame bundle")?;
    let mut child = Command::new(bin)
        .args(["-hide_banner", "-nostdin", "-loglevel", "error"])
        .args(["-protocol_whitelist", "file,pipe"])
        .args(["-format_whitelist", "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm"])
        .arg("-i")
        .arg(path)
        .args(["-map", "0:v:0", "-an", "-sn", "-dn", "-vf"])
        .arg(concat!(
            "setpts=PTS-STARTPTS,fps=2:start_time=0:round=up,",
            "scale=480:480:force_original_aspect_ratio=decrease:flags=area,format=gray"
        ))
        .args(["-frames:v", &(MAX_FRAMES + 1).to_string()])
        .args(["-f", "image2pipe", "-vcodec", "pgm", "pipe:1"])
        .stdout(Stdio::piped())
        .stdin(Stdio::null())
        .spawn()?;
    let result = (|| -> Result<()> {
        let mut stream = BufReader::new(child.stdout.take().context("missing video stream")?);
        let mut line = String::new();
        let mut index = 0;
        while stream.read_line(&mut line)? > 0 {
            ensure!(
                index < MAX_FRAMES,
                "clip exceeds 10 minutes, select a shorter segment"
            );
            ensure!(line.trim() == "P5", "unexpected frame encoding");
            line.clear();
            stream.read_line(&mut line)?;
            let mut fields = line.split_whitespace();
            let w: u32 = fields.next().context("missing width")?.parse()?;
            let h: u32 = fields.next().context("missing height")?.parse()?;
            ensure!(
                (8..=480).contains(&w) && (8..=480).contains(&h),
                "unexpected dimensions"
            );
            line.clear();
            stream.read_line(&mut line)?;
            ensure!(line.trim() == "255", "unexpected bit depth");
            let mut frame = GrayImage::new(w, h);
            std::io::Read::read_exact(&mut stream, &mut frame)?;
            emit(frame, index)?;
            index += 1;
            line.clear();
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    result?;
    ensure!(
        status.success(),
        "ffmpeg failed to decode local video ({status})"
    );
    Ok(())
}

/// Compare rendered axial depth to different observations from the same world.
/// The callback takes the unnormalised pixel ray. Ignore zero sensor returns.
pub fn compare_depth(
    path: &Path,
    training: &Observations,
    hash: fn(&[u8]) -> String,
    ray: impl Fn(glam::DVec3, glam::DVec3) -> Option<f64>,
) -> Result<serde_json::Value> {
    use glam::DVec3 as V;
    ensure!(
        path.extension().is_some_and(|s| s == "json") && path.metadata()?.len() <= 8 * 1024 * 1024,
        "expected a local held-out bundle"
    );
    let base = path.canonicalize()?;
    let bundle: Bundle = serde_json::from_slice(&fs::read(&base)?)?;
    ensure!(
        (1..=32).contains(&bundle.frames.len()),
        "use 1..32 independent verification views"
    );
    let dir = base.parent().context("missing camera directory")?;
    let (mut count, mut missing, mut near, mut far, mut sum) = (0usize, 0usize, 0usize, 0usize, 0.);
    let mut seen = std::collections::BTreeSet::new();
    for f in bundle.frames {
        let k = f.intrinsics.context("missing intrinsics")?;
        let t = f.camera_to_world.context("missing pose")?;
        let DynamicImage::ImageLuma16(depth) =
            image(&under(dir, &f.depth.context("missing depth")?)?)?
        else {
            bail!("expected 16-bit axial mm")
        };
        Survey::default().integrate(&depth, k, t)?;
        let extra = serde_json::to_vec(&(
            k,
            t,
            depth.dimensions(),
            hash(
                depth
                    .as_raw()
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>()
                    .as_slice(),
            ),
        ))?;
        let im = gray(&under(dir, &f.rgb)?)?;
        let key = hash(&[hash(im.as_raw()).as_bytes(), &extra].concat());
        ensure!(
            !training.frames.iter().any(|v| v.digest == key) && seen.insert(extra),
            "validation view overlaps training or a repeated sample"
        );
        let axis = |i| V::new(t[0][i], t[1][i], t[2][i]);
        let [fx, fy, cx, cy] = k;
        let step = depth.width().max(depth.height()).div_ceil(512) as usize;
        for y in (0..depth.height()).step_by(step) {
            for x in (0..depth.width()).step_by(step) {
                let mm = depth[(x, y)][0];
                if mm == 0 {
                    continue;
                }
                count += 1;
                let v =
                    axis(2) + axis(0) * ((x as f64 - cx) / fx) + axis(1) * ((y as f64 - cy) / fy);
                if let Some(z) = ray(axis(3), v) {
                    let err = z - mm as f64 * 0.001;
                    near += usize::from(err < -0.02);
                    far += usize::from(err > 0.02);
                    sum += err.abs();
                } else {
                    missing += 1;
                }
            }
        }
    }
    ensure!(count > 0, "no validation returns");
    let matches = count - missing - near - far;
    Ok(
        serde_json::json!({"observed_rays":count,"uncovered":missing,"unexpected_nearer":near,"unexpected_farther":far,
        "within_20mm":matches,"fraction_within_20mm":matches as f64/count as f64,
        "covered_mae_m":(missing<count).then(||sum/(count-missing) as f64)}),
    )
}

/// Local, time-indexed colour attachments. Geometry code has no path access.
/// Bind all channels, since luma alone cannot identify a changed surface.
pub fn color_bundle(
    path: &Path,
    obs: &Observations,
    hash: fn(&[u8]) -> String,
) -> Result<(Vec<image::RgbImage>, String)> {
    let file = path.canonicalize()?;
    ensure!(
        obs.source == Source::Bundle
            && obs.depth.is_none()
            && (5..=64).contains(&obs.frames.len())
            && fs::metadata(&file)?.len() <= 8 * 1024 * 1024,
        "use a timed local RGB bundle"
    );
    let input: Bundle = serde_json::from_slice(&fs::read(&file)?)?;
    let dir = file.parent().context("missing capture folder")?;
    ensure!(
        input.frames.len() == obs.frames.len(),
        "changed image count"
    );
    let mut colors = Vec::new();
    let mut keys = Vec::new();
    for (p, f) in input.frames.iter().zip(&obs.frames) {
        let im = working_image(&under(dir, &p.rgb)?)?;
        ensure!(
            p.time_ms.is_some()
                && p.time_ms == f.time_ms
                && im.width().max(im.height()) <= 512
                && f.size == [im.width(), im.height()]
                && hash(im.to_luma8().as_raw()) == f.digest,
            "expected unchanged timed RGB images at most 512px"
        );
        let rgb = im.into_rgb8();
        keys.push(hash(rgb.as_raw()));
        colors.push(rgb)
    }
    Ok((colors, hash(keys.concat().as_bytes())))
}
