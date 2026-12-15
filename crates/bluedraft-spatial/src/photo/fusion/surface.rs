//! Build a partial photographic survey from overlapping keyframes. World space,
//! relative scale and the point observation path are shared with point fusion.
//! A pixel's inferred depth is never enough to make a triangle on its own.
mod alignment;
mod exposure;
mod mesh;
mod visibility;

use super::super::export::{self, Mesh};
use super::{Camera, Field, Lens, Track, VideoFramePose};
use anyhow::{ensure, Result};
use glam::{DVec2, DVec3, Vec3};
use image::{ImageDecoder, RgbImage};
use serde_json::{json, Value};
use std::{fs, io::BufReader, path::Path, time::Instant};

const STEP: usize = 2;
type Point = (f64, f64, f64, u8, u8, u8);

pub(super) struct Input {
    index: usize,
    camera: Camera,
    rgb: RgbImage,
    measured: Vec<f32>,
    measured_count: usize,
    disparity: Vec<f32>,
    range: [f64; 2],
    quality: f64,
}

impl Input {
    pub(super) fn new(
        frame: &VideoFramePose,
        camera: Camera,
        field: &Field,
        rgb: &RgbImage,
        depth: Option<&Path>,
    ) -> Result<Self> {
        let w = rgb.width() as usize;
        let h = rgb.height() as usize;
        let measured = if let Some(path) = depth {
            let input = image::codecs::png::PngDecoder::new(BufReader::new(fs::File::open(path)?))?;
            ensure!(
                input.dimensions() == rgb.dimensions()
                    && input.color_type() == image::ColorType::L16,
                "Unexpected depth layout"
            );
            image::DynamicImage::from_decoder(input)?
                .into_luma16()
                .into_raw()
                .into_iter()
                .map(|z| if z == u16::MAX { 0. } else { z as f32 * 0.001 })
                .collect()
        } else {
            vec![0.; w * h]
        };
        let measured_count = measured.iter().filter(|&&z| z > 0.).count();
        let disparity = (0..w * h)
            .map(|i| {
                field.at(
                    (i % w) as f32 / (w - 1) as f32,
                    (i / w) as f32 / (h - 1) as f32,
                )
            })
            .collect();
        let lo = field.data.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = field.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        Ok(Self {
            index: frame.frame_index,
            camera,
            measured,
            measured_count,
            disparity,
            range: [lo as f64, hi as f64],
            rgb: rgb.clone(),
            quality: frame.inliers as f64 / (1. + frame.reproj_err_px.powi(2)),
        })
    }

    fn color(&self, i: usize) -> DVec3 {
        let b = self.rgb.as_raw();
        DVec3::new(b[i * 3] as f64, b[i * 3 + 1] as f64, b[i * 3 + 2] as f64)
    }
    fn color_at(&self, p: DVec2) -> DVec3 {
        let w = self.rgb.width() as usize;
        let h = self.rgb.height() as usize;
        let x = p.x.clamp(0., (w - 1) as f64);
        let y = p.y.clamp(0., (h - 1) as f64);
        let a = y as usize * w;
        let b = (y as usize + 1).min(h - 1) * w;
        let row = |j| {
            self.color(j + x as usize)
                .lerp(self.color(j + (x as usize + 1).min(w - 1)), x.fract())
        };
        row(a).lerp(row(b), y.fract())
    }
}

fn luminance(c: DVec3) -> f64 {
    c.dot(DVec3::new(0.299, 0.587, 0.114))
}
fn median(mut a: Vec<f64>) -> f64 {
    let i = a.len() / 2;
    *a.select_nth_unstable_by(i, f64::total_cmp).1
}
fn center(i: usize, w: usize) -> DVec2 {
    DVec2::new((i % w) as f64, (i / w) as f64)
}

struct Key {
    raw: Input,
    fit: Option<alignment::Fit>,
    depth: Vec<f32>,
    sigma: f64,
    gain: f64,
}
impl Key {
    fn trust(&self) -> f64 {
        1. / (self.sigma * self.sigma + 0.0025)
    }
    fn rebuild(&mut self, near: f64) {
        // Never extrapolate onto the lens or use clipped depths as support.
        let Some(fit) = &self.fit else { return };
        let bound = fit.predict(self.raw.range[1]);
        self.depth.clear();
        self.depth.extend(self.raw.disparity.iter().map(|&x| {
            let inv = fit.predict(x as f64);
            if inv > bound / 20. && inv <= (1.8 * bound).min(1. / near) {
                (1. / inv) as f32
            } else {
                0.
            }
        }));
    }
    // Projection is already clipped to the inner image by Camera::project.
    fn at(&self, p: DVec2, max_spread: f64) -> f64 {
        let w = self.raw.rgb.width() as usize;
        let i = p.y as usize * w + p.x as usize;
        let [a, b, c, d] = [i, i + 1, i + w, i + w + 1].map(|j| self.depth[j] as f64);
        let lo = a.min(b).min(c).min(d);
        let hi = a.max(b).max(c).max(d);
        if lo <= 0. || hi - lo > max_spread * lo {
            return self.depth[p.y.round() as usize * w + p.x.round() as usize] as f64;
        }
        let tx = p.x.fract();
        let ty = p.y.fract();
        (a * (1. - tx) + b * tx) * (1. - ty) + (c * (1. - tx) + d * tx) * ty
    }
}

fn reject(reason: &str) -> Value {
    json!({"status":"rejected","reason":reason})
}

pub(super) fn build(track: &Track, inputs: Vec<Input>, dest: &Path) -> Result<Value> {
    use crate::video::motion::MotionClass;
    let start = Instant::now();
    let k = &track.intrinsics;
    if matches!(
        track
            .metrics
            .as_ref()
            .and_then(|m| m.motion_evidence.as_ref())
            .map(|m| m.class),
        Some(MotionClass::RotationConsistent)
    ) {
        return Ok(reject("rotation_consistent"));
    }
    if inputs.len() < 2 {
        return Ok(reject("insufficient_views"));
    }
    let eyes: Vec<_> = track
        .frames
        .iter()
        .filter(|f| {
            matches!(
                f.pose_source.as_str(),
                "anchor" | "keyframe_pnp" | "frame_pnp"
            )
        })
        .map(|f| DVec3::from_array(f.eye))
        .collect();
    let mut distances = vec![];
    for view in &inputs {
        for &(x, y, z, ..) in track
            .points
            .iter()
            .step_by((track.points.len() / 512).max(1))
        {
            if let Some((_, z)) = view.camera.project(k, DVec3::new(x, y, z)) {
                distances.push(z);
            }
        }
    }
    let typical = if distances.is_empty() {
        1.5
    } else {
        median(distances)
    };
    // Scene units are relative. Camera positions normalized by the video solver.
    let clearance = (0.08 * typical).clamp(0.14, 0.24);
    let mut near_limit = clearance;
    // With no semi-dense anchor, near-camera depth is extrapolated and
    // whole wall fragments can block the subsequent walk. Use a lower
    // quantile of actual landmark-to-path distances to bound that tail.
    if track.points.len() >= 40 && !eyes.is_empty() && inputs.iter().all(|v| v.measured_count == 0)
    {
        let mut nearest: Vec<f64> = track
            .points
            .iter()
            .step_by((track.points.len() / 512).max(1))
            .map(|&(x, y, z, ..)| {
                let p = DVec3::new(x, y, z);
                eyes.iter()
                    .map(|e| e.distance_squared(p))
                    .fold(f64::INFINITY, f64::min)
                    .sqrt()
            })
            .collect();
        let q = nearest.len() / 20;
        let support = *nearest.select_nth_unstable_by(q, f64::total_cmp).1;
        near_limit = clearance.max((1.1 * support).min(0.22 * typical).min(0.35));
    }
    let baseline = inputs
        .iter()
        .flat_map(|a| {
            inputs
                .iter()
                .map(move |b| a.camera.eye.distance(b.camera.eye))
        })
        .fold(0., f64::max);
    if baseline / typical < 0.035 {
        return Ok(reject("insufficient_baseline"));
    }
    let (keys, changes) = alignment::calibrate(inputs, &track.points, k, clearance);
    if keys.len() < 2 {
        return Ok(reject("insufficient_depth_agreement"));
    }
    let after_alignment = start.elapsed();
    let mut grid = visibility::evaluate(keys, k, &eyes, clearance, changes);
    if near_limit > clearance {
        let corridor: Vec<_> = track.frames.iter().filter_map(Camera::new).collect();
        visibility::guard_walk(&mut grid, k, &corridor, near_limit);
    }
    visibility::resolve_ownership(&mut grid, k);
    let after_views = start.elapsed();
    let layers = mesh::layers(&grid, k);
    if layers.is_empty() {
        return Ok(reject("insufficient_continuous_surface"));
    }
    let refs = layers
        .iter()
        .map(|(mesh, _)| (mesh, Vec3::ZERO, 1.))
        .collect::<Vec<_>>();
    let labels = layers
        .iter()
        .map(|(_, meta)| meta.clone())
        .collect::<Vec<_>>();
    export::save_tagged(dest, &refs, Some(&labels))?;
    let total = start.elapsed();
    Ok(
        json!({"status":"ok","scale":"relative","triangles":layers.iter().map(|(m,_)|m.idx.len()/3).sum::<usize>(),
        "layers":labels,"keyframes":grid.keys.iter().map(|v|v.raw.index).collect::<Vec<_>>(),
        "exposure_compensation":changes,"camera_clearance":clearance,"inferred_near_limit":near_limit,"alignment_ms":after_alignment.as_millis(),"visibility_ms":(after_views-after_alignment).as_millis(),
        "mesh_export_ms":(total-after_views).as_millis(),"surface_ms":total.as_millis()}),
    )
}
