//! Cross-view validation for independently calibrated keyframe depth fields.
//! The added points are inferred in the relative world of the video solver.

use super::{calibration, read_img, write_new, Field};
use crate::video::{VideoFramePose, VideoIntrinsicsJson as Lens};
use anyhow::{ensure, Result};
use glam::{DVec2, DVec3};
use image::RgbImage;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{BTreeSet, HashSet},
    fs,
    path::Path,
};

mod surface;

const LIMIT: usize = 120_000;
type Point = (f32, f32, f32, u8, u8, u8);

#[derive(Deserialize)]
struct Track {
    intrinsics: Lens,
    frames: Vec<VideoFramePose>,
    #[serde(default)]
    points: Vec<(f64, f64, f64, u8, u8, u8)>,
    #[serde(default)]
    metrics: Option<Motion>,
}
#[derive(Deserialize)]
struct Motion {
    motion_evidence: Option<crate::video::motion::MotionEvidence>,
}

#[derive(Clone, Copy)]
struct Camera {
    eye: DVec3,
    forward: DVec3,
    right: DVec3,
    down: DVec3,
}

impl Camera {
    fn new(frame: &VideoFramePose) -> Option<Self> {
        if (!frame.is_keyframe && frame.pose_source != "frame_pnp")
            || !matches!(
                frame.pose_source.as_str(),
                "anchor" | "keyframe_pnp" | "frame_pnp"
            )
            || frame.inliers < 6
        {
            return None;
        }
        let eye = DVec3::from_array(frame.eye);
        let forward = (DVec3::from_array(frame.target) - eye).try_normalize()?;
        let right = forward.cross(DVec3::from_array(frame.up)).try_normalize()?;
        Some(Self {
            eye,
            forward,
            right,
            down: forward.cross(right),
        })
    }

    // Camera Z is the forward component. The ray must retain unit forward
    // component, even away from the principal point.
    fn unproject(&self, k: &Lens, p: DVec2, z: f64) -> DVec3 {
        self.eye
            + z * (self.forward
                + self.right * ((p.x - k.cx) / k.fx)
                + self.down * ((p.y - k.cy) / k.fy))
    }
    fn project(&self, k: &Lens, p: DVec3) -> Option<(DVec2, f64)> {
        let d = p - self.eye;
        let z = d.dot(self.forward);
        if z <= 0. {
            return None;
        }
        let pixel = DVec2::new(
            k.cx + k.fx * d.dot(self.right) / z,
            k.cy + k.fy * d.dot(self.down) / z,
        );
        // Leave a complete one-pixel colour neighbourhood in the image.
        (pixel.x >= 1.
            && pixel.x <= (k.width - 2) as f64
            && pixel.y >= 1.
            && pixel.y <= (k.height - 2) as f64)
            .then_some((pixel, z))
    }
}

struct View {
    index: usize,
    camera: Camera,
    field: Field,
    fit: calibration::Fit,
    rgb: RgbImage,
}
impl View {
    fn depth(&self, p: DVec2, k: &Lens) -> Option<f64> {
        let v = self.field.at(
            p.x as f32 / (k.width - 1) as f32,
            p.y as f32 / (k.height - 1) as f32,
        );
        let inverse = self.fit.slope * v + self.fit.intercept;
        let near_inverse = self.fit.slope * self.field.high + self.fit.intercept;
        // Reject large extrapolations instead of clamping them to a surface.
        (inverse > near_inverse / 24. && inverse < near_inverse * 2.).then(|| 1. / inverse as f64)
    }
    fn color(&self, p: DVec2) -> DVec3 {
        let (x, y) = (p.x.round() as u32, p.y.round() as u32);
        let mut sum = DVec3::ZERO;
        for j in y - 1..=y + 1 {
            for i in x - 1..=x + 1 {
                sum += DVec3::from_array(self.rgb[(i, j)].0.map(f64::from));
            }
        }
        sum / 9.
    }

    fn confirm(&self, k: &Lens, pixel: DVec2, views: &[View]) -> Option<(DVec3, usize)> {
        let point = self.camera.unproject(k, pixel, self.depth(pixel, k)?);
        let ray = point - self.camera.eye;
        let mut best = None;
        let mut error = f64::INFINITY;
        for other in views {
            if self.index == other.index {
                continue;
            }
            let Some((q, z)) = other.camera.project(k, point) else {
                continue;
            };
            let other_ray = point - other.camera.eye;
            // Pure rotation and sub-degree parallax cannot confirm geometry.
            if ray.cross(other_ray).length_squared()
                < 1f64.to_radians().sin().powi(2)
                    * ray.length_squared()
                    * other_ray.length_squared()
            {
                continue;
            }
            let Some(observed) = other.depth(q, k) else {
                continue;
            };
            let discrepancy = (observed - z) / z;
            // A closer surface occludes the sample. A much farther surface
            // puts the sample in observed free space and contradicts it.
            if discrepancy > 0.20 {
                return None;
            }
            if discrepancy.abs() > 0.12 {
                continue;
            }
            let back = other.camera.unproject(k, q, observed);
            let Some((check, _)) = self.camera.project(k, back) else {
                continue;
            };
            let residual = check.distance(pixel);
            if residual > 2.0 {
                continue;
            }
            let delta = (self.color(pixel) - other.color(q)).abs();
            if delta.max_element() > 42. || delta.element_sum() > 75. {
                continue;
            }
            let score = discrepancy.abs() + 0.025 * residual;
            if score < error {
                error = score;
                best = Some(((point + back) * 0.5, other.index));
            }
        }
        best
    }
}

fn merge(k: &Lens, views: &[View]) -> (Vec<Point>, BTreeSet<usize>) {
    let mut accepted = BTreeSet::new();
    let mut points = Vec::new();
    if views.len() < 2 {
        return (points, accepted);
    }
    let mut occupied = HashSet::new();
    let step = ((k.width as f64 * k.height as f64 * views.len() as f64 / 800_000.)
        .sqrt()
        .ceil() as usize)
        .max(1);
    // One voxel at the typical pixel footprint reduces duplicate surfaces.
    let mut depths: Vec<_> = views
        .iter()
        .filter_map(|v| v.depth(DVec2::new(k.cx, k.cy), k))
        .collect();
    depths.sort_by(f64::total_cmp);
    let voxel = depths.get(depths.len() / 2).copied().unwrap_or(1.) / k.fx.max(k.fy);
    for v in views {
        for y in (1..k.height - 1).step_by(step) {
            for x in (1..k.width - 1).step_by(step) {
                let pixel = DVec2::new(x as f64, y as f64);
                let Some((p, witness)) = v.confirm(k, pixel, views) else {
                    continue;
                };
                if !p.is_finite()
                    || p.length() > 120.
                    || !occupied.insert((p / voxel).round().as_ivec3())
                {
                    continue;
                }
                let [r, g, b] = v.rgb[(x, y)].0;
                points.push((p.x as f32, p.y as f32, p.z as f32, r, g, b));
                accepted.insert(v.index);
                accepted.insert(witness);
            }
        }
    }
    // Preserve temporal coverage instead of truncating later viewpoints.
    if points.len() > LIMIT {
        points = (0..LIMIT)
            .map(|i| points[i * points.len() / LIMIT])
            .collect();
    }
    (points, accepted)
}

fn regular(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|m| m.is_file())
        && path
            .parent()
            .is_some_and(|dir| dir.symlink_metadata().is_ok_and(|m| m.is_dir()))
}

/// Write a separate inferred point set. Never modify the original video map.
pub fn fuse(video_path: &Path, fields_dir: &Path, out: &Path) -> Result<Value> {
    fuse_with_surface(video_path, fields_dir, out, None)
}

/// Also construct a separate, partial surface. Surface refusal never makes
/// its absence evidence for a point or changes the measured camera path.
pub fn fuse_with_surface(
    video_path: &Path,
    fields_dir: &Path,
    out: &Path,
    surface_path: Option<&Path>,
) -> Result<Value> {
    if let Some(dest) = surface_path {
        ensure!(
            dest != out && !dest.try_exists()? && !out.try_exists()?,
            "Use new, distinct output paths"
        );
    }
    let root = video_path.parent().unwrap_or(Path::new("."));
    let track: Track = serde_json::from_slice(&fs::read(video_path)?)?;
    let k = &track.intrinsics;
    ensure!(
        k.width.min(k.height) >= 3 && k.fx > 0. && k.fy > 0.,
        "Invalid video intrinsics"
    );
    let mut views = Vec::new();
    let mut tested = BTreeSet::new();
    let mut inputs = Vec::new();
    if surface_path.is_some() {
        ensure!(
            k.width.min(k.height) >= 8
                && k.width.max(k.height) <= 1920
                && u64::from(k.width) * u64::from(k.height) <= 1_500_000,
            "Unsupported survey resolution"
        );
    }
    for frame in &track.frames {
        // The untrusted JSON may contain paths. Only the numeric index selects
        // generated siblings of the video report and local field directory.
        let index = frame.frame_index;
        let stem = format!("kf_{index:04}");
        let dpt = fields_dir.join(format!("{stem}.dpt"));
        if !regular(&dpt) || !tested.insert(index) {
            continue;
        }
        if !frame.is_keyframe && (surface_path.is_none() || frame.rgb_file.is_none()) {
            continue;
        }
        let Some(camera) = Camera::new(frame) else {
            continue;
        };
        let rgb_file = root.join("keyframes").join(format!("{stem}.png"));
        let png = root.join("depth").join(format!("{stem}.png"));
        let measured = regular(&png);
        if !regular(&rgb_file) || (!measured && surface_path.is_none()) {
            continue;
        }
        let rgb = read_img(&rgb_file)?;
        if rgb.dimensions() != (k.width, k.height) {
            continue;
        }
        let field = Field::read(&dpt, &rgb)?;
        if surface_path.is_some() {
            ensure!(
                inputs.len() < 16
                    && (inputs.len() + 1) * k.width as usize * k.height as usize <= 6_400_000,
                "Too many samples for one survey. Select fewer keyframes or reduce resolution."
            );
            inputs.push(surface::Input::new(
                frame,
                camera,
                &field,
                &rgb,
                measured.then_some(png.as_path()),
            )?);
        }
        if !measured {
            continue;
        }
        let Some(fit) = calibration::fit(&field, &png)? else {
            continue;
        };
        views.push(View {
            index,
            camera,
            field,
            fit,
            rgb,
        });
    }
    let (points, accepted) = merge(k, &views);
    // Reuse the same calibrated fields to rank keyframes without exporting
    // a discarded room mesh for every view. Keep this distinct from the
    // stricter cross-view agreement used to accept individual fused points.
    let alignments: Vec<_> = views
        .iter()
        .map(|v| {
            json!({
                "frame_index":v.index,
                "method":"sparse_inverse_depth",
                "support":v.fit.support,
                "median_relative_error":v.fit.median_error,
                "slope":v.fit.slope,
                "intercept":v.fit.intercept,
            })
        })
        .collect();
    let mut summary = json!({"schema":1,"provenance":"inferred_multiview","scale":"relative",
        "tested_frames":tested.len(),"calibrated_frames":views.iter().map(|v|v.index).collect::<Vec<_>>(),
        "accepted_frames":accepted,"point_count":points.len(),"alignments":alignments});
    if let Some(dest) = surface_path {
        summary["surface"] = surface::build(&track, inputs, dest)?;
    }
    #[derive(serde::Serialize)]
    struct Output<'a> {
        #[serde(flatten)]
        metadata: &'a Value,
        points: &'a [Point],
    }
    write_new(
        out,
        &serde_json::to_vec(&Output {
            metadata: &summary,
            points: &points,
        })?,
    )?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Luma, Rgb};

    fn lens() -> Lens {
        Lens {
            width: 64,
            height: 48,
            fx: 64.,
            fy: 64.,
            cx: 32.,
            cy: 24.,
            fov_x_deg: 53.,
            fov_y_deg: 41.,
            max_dim_fov_deg: 53.,
        }
    }
    fn pose(index: usize, x: f64) -> VideoFramePose {
        VideoFramePose {
            frame_index: index,
            time_ms: index as u64 * 100,
            eye: [x, 0., 0.],
            target: [x, 0., -1.],
            up: [0., 1., 0.],
            is_keyframe: true,
            pose_source: "keyframe_pnp".into(),
            inliers: 60,
            reproj_err_px: 0.3,
            rgb_file: Some("../ignore.png".into()),
            depth_file: Some("../ignore.png".into()),
        }
    }
    fn view(index: usize, x: f64, z: f32, color: u8) -> View {
        let field = Field {
            w: 2,
            h: 2,
            low: 0.,
            high: 1.,
            data: vec![1. / z; 4],
        };
        let fit = calibration::Fit {
            slope: 1.,
            intercept: 0.,
            support: 100,
            median_error: 0.01,
        };
        let rgb = RgbImage::from_pixel(64, 48, Rgb([color; 3]));
        View {
            index,
            camera: Camera::new(&pose(index, x)).unwrap(),
            field,
            fit,
            rgb,
        }
    }

    #[test]
    fn respects_world_axes_and_camera_z() {
        let k = lens();
        let camera = Camera::new(&pose(1, 0.5)).unwrap();
        let p = DVec2::new(48., 8.);
        let world = camera.unproject(&k, p, 4.);
        assert_eq!(world, DVec3::new(1.5, 1., -4.));
        assert_eq!(camera.project(&k, world), Some((p, 4.)));
        assert!(camera.project(&k, DVec3::Z).is_none());
        assert!(camera.project(&k, DVec3::new(6., 1., -1.)).is_none());
    }

    #[test]
    fn requires_independent_pose_and_depth_and_color_agreement() {
        let k = lens();
        for other in [
            view(2, 0., 3., 80),
            view(2, 0.25, 1., 80),
            view(2, 0.25, 3., 180),
            view(2, 12., 3., 80),
        ] {
            let (points, used) = merge(&k, &[view(1, 0., 3., 80), other]);
            assert!(points.is_empty() && used.is_empty());
        }
        let views = [
            view(1, 0., 3., 80),
            view(2, 0.25, 3., 84),
            view(3, -0.25, 5., 80),
        ];
        let center = DVec2::new(k.cx, k.cy);
        assert!(views[0].confirm(&k, center, &views[..2]).is_some());
        assert!(views[0].confirm(&k, center, &views).is_none());
        let mut fallback = pose(4, 0.);
        for label in [
            "interpolated_fallback",
            "keyframe_relative_fallback",
            "unregistered",
        ] {
            fallback.pose_source = label.into();
            assert!(Camera::new(&fallback).is_none());
        }
    }

    #[test]
    fn fuses_two_calibrated_images_and_preserves_inputs() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("bd-fusion-{}", std::process::id()));
        fs::create_dir(&dir)?;
        for sub in ["depth", "keyframes", "fields"] {
            fs::create_dir(dir.join(sub))?;
        }
        let track = dir.join("video.json");
        let output = dir.join("points.json");
        let fields = dir.join("fields");
        let mut first = pose(1, 0.);
        first.pose_source = "anchor".into();
        let data = serde_json::to_vec(&json!({"intrinsics":lens(),"frames":[first,pose(2,0.25)]}))?;
        fs::write(&track, &data)?;
        // Inverse depth varies only vertically, so the projection of this
        // sloped plane is identical under horizontal camera translation.
        let mut dpt = [64u32.to_le_bytes(), 48u32.to_le_bytes()].concat();
        let depth = ImageBuffer::from_fn(64, 48, |x, y| {
            let d = y as f32 / 47.;
            dpt.extend_from_slice(&d.to_le_bytes());
            Luma([if x % 4 == 0 {
                (1000. / (0.2 + 0.3 * d)) as u16
            } else {
                0
            }])
        });
        let image = RgbImage::from_pixel(64, 48, Rgb([48, 128, 180]));
        for n in 1..=2 {
            let stem = format!("kf_{n:04}");
            depth.save(dir.join(format!("depth/{stem}.png")))?;
            image.save(dir.join(format!("keyframes/{stem}.png")))?;
            fs::write(fields.join(format!("{stem}.dpt")), &dpt)?;
            if n == 1 {
                let empty = dir.join("empty.json");
                let summary = fuse(&track, &fields, &empty)?;
                assert_eq!(summary["point_count"], 0);
                assert_eq!(
                    serde_json::from_slice::<Value>(&fs::read(empty)?)?["points"],
                    json!([])
                );
            }
        }
        let summary = fuse(&track, &fields, &output)?;
        assert_eq!(summary["tested_frames"], 2);
        assert_eq!(summary["accepted_frames"], json!([1, 2]));
        assert_eq!(summary["alignments"][0]["frame_index"], 1);
        assert_eq!(summary["alignments"][1]["support"], 64 * 48 / 4);
        assert!(
            summary["alignments"][0]["median_relative_error"]
                .as_f64()
                .unwrap()
                < 0.001
        );
        assert!(summary.get("points").is_none());
        let result: Value = serde_json::from_slice(&fs::read(&output)?)?;
        let count = result["points"].as_array().unwrap().len();
        assert!(count > 1000 && count <= LIMIT);
        assert_eq!(summary["point_count"], count);
        assert_eq!(result["provenance"], "inferred_multiview");
        assert!(fuse(&track, &fields, &output).is_err());
        let survey = dir.join("survey.glb");
        let points2 = dir.join("with_surface.json");
        let extra = fuse_with_surface(&track, &fields, &points2, Some(&survey))?;
        assert_eq!(extra["surface"]["status"], "ok", "{extra}");
        assert_eq!(extra["surface"]["keyframes"].as_array().unwrap().len(), 2);
        assert_eq!(extra["surface"]["scale"], "relative");
        assert_eq!(
            serde_json::from_slice::<Value>(&fs::read(&points2)?)?["points"],
            result["points"]
        );
        let bytes = fs::read(&survey)?;
        assert_eq!(&bytes[..4], b"glTF");
        let end = 20 + u32::from_le_bytes(bytes[12..16].try_into()?) as usize;
        let root: Value = serde_json::from_slice(&bytes[20..end])?;
        assert!(root["images"]
            .as_array()
            .unwrap()
            .iter()
            .all(|i| i["mimeType"] == "image/png"));
        assert_eq!(root["nodes"][0]["extras"], extra["surface"]["layers"][0]);
        assert!(
            fuse_with_surface(&track, &fields, &dir.join("unused.json"), Some(&survey)).is_err()
        );
        assert_eq!(fs::read(&survey)?, bytes);
        let stationary = dir.join("still.json");
        fs::write(
            &stationary,
            serde_json::to_vec(&json!({"intrinsics":lens(),"frames":[pose(1,0.),pose(2,0.)]}))?,
        )?;
        let absent = dir.join("still.glb");
        let refused = fuse_with_surface(
            &stationary,
            &fields,
            &dir.join("stationary_points.json"),
            Some(&absent),
        )?;
        assert_eq!(refused["surface"]["reason"], "insufficient_baseline");
        assert!(!absent.exists());
        assert_eq!(fs::read(track)?, data);
        fs::remove_dir_all(dir)?;
        Ok(())
    }
}
