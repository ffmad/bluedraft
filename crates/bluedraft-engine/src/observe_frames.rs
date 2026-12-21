//! Local, calibrated, planar motion from actual raster frames.
//! A track is evidence about an explicit axis, never a new DOF. Fixed reference patches
//! prevent drift. A non-translational background, lost track or bad prediction abstains.
use crate::digest::sha256_hex;
use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use glam::{DVec2, IVec2};
use image::{GrayImage, ImageFormat, ImageReader};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::Cursor;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    #[serde(rename = "op")]
    _op: String,
    background_px: Vec<[i32; 2]>,
    marker_px: [i32; 2],
    joint: String,
    calibration: Axis,
    frames: Option<Vec<Frame>>,
    mjpeg_base64: Option<String>,
    fps: Option<f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    time_s: f64,
    png_base64: String,
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Axis {
    Rhythm,
    Slide {
        axis_px: [f64; 2],
        pixels_per_m: f64,
    },
    Hinge {
        pivot_px: [f64; 2],
        clockwise_positive: bool,
    },
}
const R: i32 = 5;
const N: usize = 121;
fn patch(im: &GrayImage, p: IVec2) -> Option<[f32; N]> {
    let [x, y] = p.to_array();
    if x < R || y < R || x >= im.width() as i32 - R || y >= im.height() as i32 - R {
        return None;
    }
    let mut a = [0f32; N];
    let mut sum = 0.;
    for (i, val) in a.iter_mut().enumerate() {
        *val = im.get_pixel(
            (x + i as i32 % 11 - R) as u32,
            (y + i as i32 / 11 - R) as u32,
        )[0] as f32;
        sum += *val;
    }
    let mut norm = 0.;
    for v in &mut a {
        *v -= sum / N as f32;
        norm += *v * *v
    }
    if norm < 100. * N as f32 {
        return None;
    }
    for v in &mut a {
        *v /= norm.sqrt()
    }
    Some(a)
}
fn follow(im: &GrayImage, prev: IVec2, reference: &[f32; N]) -> Option<IVec2> {
    let mut best = (-1f32, prev);
    let mut scores = Vec::with_capacity(289);
    for y in -8..=8 {
        for x in -8..=8 {
            let p = prev + IVec2::new(x, y);
            if let Some(t) = patch(im, p) {
                let c = t.iter().zip(reference).map(|(u, v)| u * v).sum::<f32>();
                if c > best.0 {
                    best = (c, p)
                }
                scores.push((c, p));
            }
        }
    }
    if best.0 < 0.84
        || (best.1 - prev).abs().max_element() >= 8
        || scores
            .iter()
            .any(|&(c, p)| c > best.0 - 0.075 && (p - best.1).length_squared() > 4)
    {
        return None;
    }
    Some(best.1)
}
fn raster(bytes: &[u8], fmt: ImageFormat) -> Result<GrayImage> {
    let rdr = || ImageReader::with_format(Cursor::new(bytes), fmt);
    let (w, h) = rdr().into_dimensions()?;
    ensure!(
        (48..=1920).contains(&w) && (48..=1920).contains(&h),
        "motion frame dimensions out of bounds"
    );
    let mut decoder = rdr();
    let mut lim = image::Limits::default();
    lim.max_image_width = Some(w);
    lim.max_image_height = Some(h);
    lim.max_alloc = Some(40 << 20);
    decoder.limits(lim);
    Ok(decoder.decode()?.into_luma8())
}
fn data(input: &Input) -> Result<Vec<(f64, Vec<u8>, ImageFormat)>> {
    if let (Some(fs), None, None) = (&input.frames, &input.mjpeg_base64, input.fps) {
        ensure!((12..=144).contains(&fs.len()), "need 12–144 frames");
        return fs
            .iter()
            .map(|f| Ok((f.time_s, STANDARD.decode(&f.png_base64)?, ImageFormat::Png)))
            .collect();
    }
    let (None, Some(s), Some(fps)) = (&input.frames, &input.mjpeg_base64, input.fps) else {
        anyhow::bail!("use timed PNG frames or a constant-rate JPEG elementary stream with fps")
    };
    ensure!((1.0..=120.).contains(&fps), "invalid frame rate");
    let bytes = STANDARD.decode(s)?;
    let mut buf = bytes.as_slice();
    let mut out = Vec::new();
    while !buf.is_empty() {
        ensure!(
            buf.starts_with(&[0xff, 0xd8]) && out.len() < 144,
            "invalid MJPEG or too many frames"
        );
        let end = buf
            .windows(2)
            .position(|p| p == [0xff, 0xd9])
            .context("truncated JPEG")?
            + 2;
        out.push((
            out.len() as f64 / fps,
            buf[..end].to_vec(),
            ImageFormat::Jpeg,
        ));
        buf = &buf[end..];
    }
    ensure!(out.len() >= 12, "need 12–144 frames");
    Ok(out)
}

pub fn observe(req: &Value) -> Result<Value> {
    let raw = serde_json::to_vec(req)?;
    ensure!(raw.len() <= 16 << 20, "observation too large");
    let input: Input = serde_json::from_value(req.clone())?;
    ensure!(
        input._op == "observe_frames" && !input.joint.trim().is_empty() && input.joint.len() < 129,
        "name a known joint"
    );
    let frames = data(&input)?;
    ensure!(
        frames[0].0 == 0.
            && frames
                .windows(2)
                .all(|w| w[1].0 - w[0].0 >= 0.001 && w[1].0 <= 60.),
        "monotone timestamps from zero required"
    );
    let m = input.background_px.len();
    ensure!(
        (4..=12).contains(&m),
        "choose 4–12 distributed background landmarks"
    );
    let mut seeds = input
        .background_px
        .iter()
        .copied()
        .map(IVec2::from)
        .collect::<Vec<_>>();
    let marker = IVec2::from(input.marker_px);
    seeds.push(marker);
    let mut report = json!({"schema":"bluedraft.motion-observation.v1","request_digest":sha256_hex(&raw),"status":"abstained","joint":input.joint,"fitted_axes":[],"frame_count":frames.len(),"camera_model":"image_translation","projection":"calibrated_frontoparallel","absolute_pose_verified":false});
    if matches!(input.calibration, Axis::Rhythm) {
        report["projection"] = json!("relative_image_motion");
    }
    macro_rules! abstain {
        ($reason:expr) => {{
            report["reason"] = json!($reason);
            return Ok(report);
        }};
    }
    let (_, ref bytes, fmt) = frames[0];
    let im = raster(bytes, fmt)?;
    let (w, h) = im.dimensions();
    ensure!(
        w as usize * h as usize * frames.len() <= 64_000_000,
        "motion sequence exceeds pixel budget"
    );
    let mut templates = vec![];
    for (i, &p) in seeds.iter().enumerate() {
        let Some(a) = patch(&im, p) else {
            abstain!("low_texture_or_outside")
        };
        if seeds[..i].iter().any(|&q| (q - p).length_squared() < 144) {
            abstain!("overlapping_marks")
        }
        templates.push(a);
    }
    let centre = seeds[..m].iter().map(|s| s.as_dvec2()).sum::<DVec2>() / m as f64;
    let arms = seeds[..m]
        .iter()
        .map(|s| s.as_dvec2() - centre)
        .collect::<Vec<_>>();
    if !arms.iter().any(|a| {
        arms.iter()
            .any(|b| a.perp_dot(*b).abs() > 0.04 * w as f64 * h as f64)
    }) {
        abstain!("insufficient_camera_coverage")
    }
    let mut last = seeds.clone();
    let mut trajectory = Vec::new();
    let mut rhythm = Vec::new();
    let mut camera = Vec::new();
    let mut basis = None;
    let mut prev_angle = 0.;
    for (i, (_, bytes, fmt)) in frames.iter().enumerate() {
        let next = if i == 0 {
            None
        } else {
            Some(raster(bytes, *fmt)?)
        };
        let frame = next.as_ref().unwrap_or(&im);
        ensure!(frame.dimensions() == (w, h), "mixed frame sizes");
        for j in 0..=m {
            let Some(p) = follow(frame, last[j], &templates[j]) else {
                report["lost_at"] = json!(i);
                abstain!("lost_or_ambiguous_marker")
            };
            last[j] = p;
        }
        let pan = (0..m)
            .map(|j| (last[j] - seeds[j]).as_dvec2())
            .sum::<DVec2>()
            / m as f64;
        if (0..m).any(|j| ((last[j] - seeds[j]).as_dvec2() - pan).length() > 0.95) {
            abstain!("parallax_rotation_or_unstable_camera")
        }
        camera.push(pan.to_array());
        let d = (last[m] - marker).as_dvec2() - pan;
        let (q, factor, unit) = match input.calibration {
            Axis::Rhythm => {
                // Only a registered pixel trajectory. No physical amplitude
                // or new rig axis is implied by a point in an image.
                let xy = last[m].as_dvec2() - pan;
                rhythm.push([frames[i].0, xy.x, xy.y]);
                continue;
            }
            Axis::Slide {
                axis_px,
                pixels_per_m,
            } => {
                ensure!(
                    (1.0..=1e7).contains(&pixels_per_m),
                    "invalid slide calibration"
                );
                let v = DVec2::from(axis_px)
                    .try_normalize()
                    .context("invalid axis")?;
                if v.perp_dot(d).abs() > 1.5 {
                    abstain!("off_axis_motion")
                }
                (d.dot(v) / pixels_per_m, pixels_per_m, "m")
            }
            Axis::Hinge {
                pivot_px,
                clockwise_positive,
            } => {
                let v = marker.as_dvec2() - DVec2::from(pivot_px);
                let radius = v.length();
                ensure!(
                    (16.0..=4096.0).contains(&radius),
                    "unsupported pivot distance"
                );
                if ((v + d).length() - radius).abs() > 1.5 {
                    abstain!("changing_projected_radius")
                }
                let raw_angle = v.perp_dot(v + d).atan2(v.dot(v + d))
                    * if clockwise_positive { 1. } else { -1. };
                prev_angle += (raw_angle - prev_angle + std::f64::consts::PI)
                    .rem_euclid(std::f64::consts::TAU)
                    - std::f64::consts::PI;
                (prev_angle, radius, "rad")
            }
        };
        basis = Some((factor, unit));
        trajectory.push(q);
    }
    report["camera_displacement_px"] = json!(camera);
    if matches!(input.calibration, Axis::Rhythm) {
        report["observations"] = json!(rhythm);
        report["status"] = json!("tracked");
        report["dimensions"] = json!([w, h]);
        return Ok(report);
    }
    let (factor, unit) = basis.context("missing axis")?;
    if trajectory.iter().map(|x| x.abs()).fold(0., f64::max) * factor < 4. {
        abstain!("no_resolvable_relative_motion")
    }
    // Fit only on earlier frames, including the known origin. Do not estimate cadence,
    // amplitude or the range from held-out samples.
    let split = frames.len() * 2 / 3;
    let speed = frames[..split]
        .iter()
        .zip(&trajectory)
        .map(|(p, q)| p.0 * q)
        .sum::<f64>()
        / frames[..split].iter().map(|p| p.0 * p.0).sum::<f64>();
    let predicted: Vec<_> = frames.iter().map(|p| p.0 * speed).collect();
    let rms = |start, end| {
        (trajectory[start..end]
            .iter()
            .zip(&predicted[start..end])
            .map(|(x, y)| f64::powi(x - y, 2))
            .sum::<f64>()
            / (end - start) as f64)
            .sqrt()
    };
    let held = rms(split, frames.len());
    report["heldout_rms_px"] = json!(held * factor);
    if held * factor > 1.5 || rms(0, split) * factor > 1.5 {
        abstain!("constant_rate_model_rejected")
    }
    report["fitted_axes"] = json!([{"joint":input.joint,"kind":req["calibration"]["kind"],"unit":unit,"model":"relative_constant_rate","rate_per_s":speed,"observed_delta":trajectory,"predicted_delta":predicted,"heldout_start":split,"heldout_rms":held,"times":frames.iter().map(|f|f.0).collect::<Vec<_>>()}]);
    report["status"] = json!("ok");
    Ok(report)
}
