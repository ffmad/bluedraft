//! Offline native-Rust phone video -> 3D camera poses + sparse/semi-dense 3D point cloud +
//! planar surfaces reconstruction (`bluedraft spatial reconstruct-video <input.mp4> --out <dir>`).
//!
//! Zero network calls, zero external AI/ML dependencies, 100% deterministic local geometry.

pub mod decode;
mod foreground;
#[cfg(test)]
mod mask_review;
pub(crate) mod metal;
pub mod object;
pub use object::{
    reconstruct_object_video, reconstruct_object_video_with_options, video_first_frame,
    ObjectVideoOptions, SubjectCheck, SubjectCheckMetrics,
};
pub mod orbit_surface;
mod turntable;
pub mod dense;
pub mod linalg;
pub mod motion;
pub mod sfm;
pub mod track;

// Limit parallel work by stage so a local capture can leave room for the
// interactive viewer. A worker limit is not a CPU affinity or hardware claim.
fn worker_limit() -> Option<usize> {
    std::env::var("BLUEDRAFT_VIDEO_WORKERS")
        .ok()?.parse::<usize>().ok().filter(|&n| (1..=64).contains(&n))
}

fn workers(cap: usize) -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
        .min(worker_limit().unwrap_or(cap)).clamp(1, cap.max(1))
}


use anyhow::{Context, Result};
use decode::{decode_local_video, DecodedVideoFrame};
use dense::{
    cv_to_yup, emit_starter_blueprint_toml, extract_planar_surfaces,
    rotation_align_up_to_y, write_depth_png_16, ColoredPoint3, ReconstructedSurface,
};
use glam::{DMat3, DVec3};
use serde::{Deserialize, Serialize};
use sfm::{run_incremental_sfm, CameraPose, Intrinsics, PoseSource};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use track::track_video_features;

pub const VIDEO_SCHEMA_VERSION: u32 = 1;

/// Configuration options for offline video reconstruction.
#[derive(Debug, Clone)]
pub struct ReconstructVideoOptions {
    /// Uniform presentation-time frame sampling rate (default `8.0` fps).
    pub sample_fps: f64,
    /// Maximum working image dimension in pixels (default `480`).
    pub max_dim: u32,
    /// Hard upper cap on decoded frames (default `360`).
    pub max_frames: usize,
    /// Assumed field of view along the longest image axis in degrees (default `64.0`, typical phone main lens).
    pub max_dim_fov_deg: f64,
    /// Target number of active KLT corners tracked per frame (default `420`).
    pub target_features: usize,
    /// Emit semi-dense 16-bit depth PNGs for keyframe pairs into `<out>/depth/`.
    pub emit_depth: bool,
    /// Save keyframe RGB reference PNGs into `<out>/keyframes/` for downstream dense depth alignment.
    pub emit_keyframe_rgb: bool,
    /// Emit an editable starter `<out>/scene.bp.toml` from detected planar surfaces.
    pub emit_blueprint: bool,
    /// Maximum number of semi-dense epipolar points appended to sparse triangulated points.
    pub max_dense_points: usize,
}

impl Default for ReconstructVideoOptions {
    fn default() -> Self {
        Self {
            sample_fps: 12.0,
            max_dim: 480,
            max_frames: 360,
            max_dim_fov_deg: 64.0,
            target_features: 460,
            emit_depth: true,
            emit_keyframe_rgb: true,
            emit_blueprint: true,
            max_dense_points: 15_000,
        }
    }
}

/// Camera coordinate convention metadata for downstream consumers (e.g. dense depth alignment).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoordinateConvention {
    pub up: String,
    pub handedness: String,
    pub camera_forward: String,
    pub depth_convention: String,
    pub color_range: [u8; 2],
}

/// Working-resolution camera intrinsics recorded in `video.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoIntrinsicsJson {
    pub width: u32,
    pub height: u32,
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub fov_x_deg: f64,
    pub fov_y_deg: f64,
    pub max_dim_fov_deg: f64,
}

/// One camera frame pose in Y-up world coordinates (`video.json` `frames[]` entry).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoFramePose {
    pub time_ms: u64,
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub frame_index: usize,
    pub is_keyframe: bool,
    pub pose_source: String,
    pub inliers: usize,
    pub reproj_err_px: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rgb_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_file: Option<String>,
}

/// Explicit keyframe reference entry for offline dense depth alignment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyframeReference {
    pub frame_index: usize,
    pub time_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rgb_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_file: Option<String>,
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub sharpness: f64,
}

/// Quantitative tracking, SfM, and geometric verification summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoReconstructionMetrics {
    pub frames_decoded: usize,
    pub frames_registered: usize,
    #[serde(default)]
    pub recovery: sfm::Recovery,
    pub frames_pnp: usize,
    pub frames_interpolated: usize,
    pub keyframes_count: usize,
    pub tracks_total: usize,
    pub sparse_points: usize,
    pub dense_points: usize,
    pub total_points: usize,
    pub surfaces_count: usize,
    /// Independent check for a low-error camera fit with unobservable depth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion_evidence: Option<motion::MotionEvidence>,
    pub anchor_pair: [usize; 2],
    pub anchor_parallax_deg: f64,
    pub median_reproj_err_px: f64,
    pub median_step_flow_px: f64,
    pub ba_iterations: usize,
    pub trajectory_length: f64,
    pub elapsed_ms: u64,
}

/// Top-level `video.json` schema (`schema: 1`, Y-up, RGB `0..255`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoReconstruction {
    pub schema: u32,
    pub scale: String,
    pub coordinate_convention: CoordinateConvention,
    pub intrinsics: VideoIntrinsicsJson,
    pub frames: Vec<VideoFramePose>,
    /// Colored 3D points `[x, y, z, r, g, b]` in Y-up coordinates (`r,g,b` in `0..=255`).
    pub points: Vec<(f64, f64, f64, u8, u8, u8)>,
    pub surfaces: Vec<ReconstructedSurface>,
    pub warnings: Vec<String>,
    pub keyframes: Vec<usize>,
    pub keyframe_refs: Vec<KeyframeReference>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blueprint_file: Option<String>,
    pub metrics: VideoReconstructionMetrics,
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub object:Option<object::ObjectReport>,
}

fn pose_source_label(s: PoseSource) -> &'static str {
    match s {
        PoseSource::Anchor => "anchor",
        PoseSource::KeyframePnp => "keyframe_pnp",
        PoseSource::KeyframeRelativeFallback => "keyframe_relative_fallback",
        PoseSource::FramePnp => "frame_pnp",
        PoseSource::InterpolatedFallback => "interpolated_fallback",
        PoseSource::Unregistered => "unregistered",
    }
}

/// Run offline video reconstruction on a local video file and write `<out_dir>/video.json`
/// plus optional `<out_dir>/keyframes/`, `<out_dir>/depth/`, and `<out_dir>/scene.bp.toml`.
pub fn reconstruct_video(
    input: &Path,
    out_dir: &Path,
    opts: &ReconstructVideoOptions,
) -> Result<VideoReconstruction> {
    let t0 = Instant::now();
    let frames = decode_local_video(input, opts.sample_fps, opts.max_dim, opts.max_frames)?;
    let mut rec = reconstruct_from_frames(&frames, opts, Some(out_dir))?;
    rec.metrics.elapsed_ms = t0.elapsed().as_millis() as u64;

    fs::create_dir_all(out_dir)
        .with_context(|| format!("creating output directory {}", out_dir.display()))?;
    let json_path = out_dir.join("video.json");
    let json_bytes = serde_json::to_vec_pretty(&rec)?;
    fs::write(&json_path, json_bytes)
        .with_context(|| format!("writing {}", json_path.display()))?;
    Ok(rec)
}

// Tracking chooses keyframes to solve poses. A smooth forward walk may have
// very few of them even where intermediate cameras are well constrained.
// Supplement only RGB observations. Never promote these to bundle adjustment
// anchors, depth observations or tracked landmarks.
fn survey_rgb_frames(
    anchors: &[usize],
    poses: &[Option<CameraPose>],
    sources: &[PoseSource],
    support: &[usize],
    errors: &[f64],
) -> Vec<usize> {
    const BUDGET: usize = 8;
    let mut ids = anchors.to_vec();
    if ids.len() < 2 || ids.len() >= BUDGET {
        return ids;
    }
    let centers = poses
        .iter()
        .map(|p| p.map(|p| p.center()))
        .collect::<Vec<_>>();
    let mut chosen: Vec<_> = anchors.iter().filter_map(|&i| centers[i]).collect();
    if chosen.len() < 2 {
        return ids;
    }
    let span = chosen
        .iter()
        .flat_map(|p| chosen.iter().map(|q| p.distance_squared(*q)))
        .fold(0., f64::max);
    if span <= 1e-12 {
        return ids;
    }
    while ids.len() < BUDGET {
        let best = centers
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                if sources[i] != PoseSource::FramePnp
                    || support[i] < 20
                    || !errors[i].is_finite()
                    || errors[i] > 1.0
                {
                    return None;
                }
                let center = (*p)?;
                let gap = chosen
                    .iter()
                    .map(|c| c.distance_squared(center))
                    .fold(f64::INFINITY, f64::min);
                (gap > 0.06 * 0.06 * span).then_some((i, center, gap))
            })
            .max_by(|a, b| a.2.total_cmp(&b.2));
        let Some((i, c, _)) = best else { break };
        chosen.push(c);
        ids.push(i);
    }
    ids.sort_unstable();
    ids
}

/// Core deterministic reconstruction from already-decoded frames (also used directly in unit tests).
pub fn reconstruct_from_frames(
    frames: &[DecodedVideoFrame],
    opts: &ReconstructVideoOptions,
    out_dir: Option<&Path>,
) -> Result<VideoReconstruction> {
    let t0 = Instant::now();
    anyhow::ensure!(frames.len()>=2,"at least two frames required");
    let w = frames[0].width;
    let h = frames[0].height;
    let k = Intrinsics::from_fov_deg(w, h, opts.max_dim_fov_deg);

    // 1. Pyramidal KLT feature tracking & parallax keyframe selection.
    let tracking = track_video_features(frames, opts.target_features);
    let sfm_res = run_incremental_sfm(frames.len(), &tracking.keyframes, &tracking.tracks, k)?;
    assemble(frames,opts,out_dir,tracking,sfm_res,t0,None)
}

fn assemble(
    frames:&[DecodedVideoFrame], opts:&ReconstructVideoOptions,
    out_dir:Option<&Path>,mut tracking:track::TrackingSummary,
    sfm_res:sfm::SfmResult,t0:Instant,
    object:Option<&mut object::Capture>,
)->Result<VideoReconstruction>{
    let k=sfm_res.intrinsics;
    let(w,h)=(k.width,k.height);
    let kf_set:HashSet<usize>=tracking.keyframes.iter().copied().collect();
    // Pyramids dominate peak memory and are no longer needed after pose recovery.
    tracking.pyramids.clear();
    let mut warnings = sfm_res.warnings.clone();
    let motion_evidence=motion::assess(k, &tracking.keyframes, &tracking.tracks, sfm_res.anchor_pair);
    match motion_evidence.as_ref().map(|m|m.class) {
        Some(motion::MotionClass::RotationConsistent) => warnings.push(
            "rotation_consistent: a camera pan explains the tracks. Treat the recovered depth, surfaces and translation as unreliable. Move sideways with both near and distant features in view.".to_owned(),
        ),
        Some(motion::MotionClass::PlanarOrDistant) => warnings.push(
            "planar_or_distant: a single plane can explain the motion. Include more depth variation to estimate the surrounding geometry.".to_owned(),
        ),
        _ => {}
    }
    warnings.push(
        "relative_monocular_scale: monocular phone video has no metric calibration; scale is normalized to relative scene units".to_owned(),
    );

    // Estimated playback poses cannot justify a stereo baseline or a depth map.
    let measured:Vec<usize>=tracking.keyframes.iter().copied()
        .filter(|&i| sfm_res.frame_pose_source[i].measured()).collect();

    // 3. Semi-dense epipolar ZNCC depth densification across keyframe pairs.
    // Object capture estimates depth after selecting the object views. Do not
    // also run room stereo on the background or on discarded keyframes.
    let (dense_cv, depth_maps) = if object.is_some() {
        (Vec::new(), Vec::new())
    } else {
        dense::densify_keyframes_epipolar(
            frames, &measured, &sfm_res.frame_poses, &k, &sfm_res.map_points,
            opts.max_dense_points,
        )
    };

    // 4. Convert CV world frame to right-handed +Y-up and align average camera up to +Y.
    let mut up_sum = DVec3::ZERO;
    for (&source,pose) in sfm_res.frame_pose_source.iter().zip(&sfm_res.frame_poses) {
        if source.measured(){
            if let Some(p)=pose {up_sum+=cv_to_yup(p.up_world_cv());}
        }
    }
    if let Some(cap)=&object{
        up_sum=if cap.report.axis_fit{DVec3::Y}else{object::alignment::vertical(&sfm_res,up_sum)};
    }
    let r_align = rotation_align_up_to_y(up_sum);

    // Normalize relative scale so median sparse point distance from camera trajectory is ~2.5 units.
    let raw_centers: Vec<DVec3> = sfm_res
        .frame_poses
        .iter()
        .flatten()
        .map(|p| r_align * cv_to_yup(p.center()))
        .collect();
    let origin_shift = sfm_res.frame_pose_source.iter().position(|s|s.measured())
        .and_then(|i|raw_centers.get(i).copied()).unwrap_or(DVec3::ZERO);

    let mut point_dists: Vec<f64> = sfm_res
        .map_points
        .iter()
        .map(|mp| {
            let p = r_align * cv_to_yup(mp.pos) - origin_shift;
            p.length()
        })
        .filter(|&d| d.is_finite() && d > 1e-4)
        .collect();
    point_dists.sort_by(f64::total_cmp);
    let med_dist = point_dists
        .get(point_dists.len() / 2)
        .copied()
        .unwrap_or(2.5)
        .max(1e-3);
    let unit_scale = 2.5 / med_dist;

    let xform_pt = |p_cv: DVec3| -> DVec3 { (r_align * cv_to_yup(p_cv) - origin_shift) * unit_scale };
    let xform_dir = |d_cv: DVec3| -> DVec3 { (r_align * cv_to_yup(d_cv)).normalize_or_zero() };

    let mut colored_pts: Vec<ColoredPoint3> =
        Vec::with_capacity(sfm_res.map_points.len() + dense_cv.len());
    for mp in &sfm_res.map_points {
        if object.as_ref().is_some_and(|cap| !cap.includes(&mp.obs)){continue}
        let p = xform_pt(mp.pos);
        if p.is_finite() && p.length() < 120.0 {
            colored_pts.push(ColoredPoint3 {
                pos: p,
                color: mp.color,
            });
        }
    }
    let sparse_count = colored_pts.len();
    for dp in &dense_cv {
        let p = xform_pt(dp.pos);
        if p.is_finite() && p.length() < 120.0 {
            colored_pts.push(ColoredPoint3 {
                pos: p,
                color: dp.color,
            });
        }
    }
    let dense_count = colored_pts.len() - sparse_count;

    // 5. Multi-plane RANSAC surface extraction & optional gravity refinement onto dominant floor.
    let mut surfaces = if object.is_none(){extract_planar_surfaces(&colored_pts, 6, 0.06, 40)}else{Vec::new()};
    // If a dominant near-horizontal floor plane was detected (within 25 deg of +Y), snap it strictly to +Y
    // and shift y so the floor lies at y = 0.0.
    let mut final_rot = DMat3::IDENTITY;
    let mut y_shift = 0.0;
    if let Some(floor) = surfaces
        .iter()
        .filter(|s| s.normal[1].abs() >= 0.90 && s.inliers >= 60)
        .min_by(|a, b| a.centroid[1].total_cmp(&b.centroid[1]))
    {
        let fnrm = DVec3::from_array(floor.normal);
        let fnrm = if fnrm.y < 0.0 { -fnrm } else { fnrm };
        final_rot = rotation_align_up_to_y(fnrm);
        let fc = final_rot * DVec3::from_array(floor.centroid);
        y_shift = -fc.y;
        for pt in &mut colored_pts {
            pt.pos = final_rot * pt.pos + DVec3::new(0.0, y_shift, 0.0);
        }
        surfaces = extract_planar_surfaces(&colored_pts, 6, 0.06, 40);
    }

    // 6. Optional disk artifact outputs (keyframe RGBs, 16-bit depth maps, starter .bp.toml).
    let mut kf_rgb_rel: std::collections::HashMap<usize, String> = std::collections::HashMap::new();
    let mut kf_depth_rel: std::collections::HashMap<usize, String> = std::collections::HashMap::new();
    let mut blueprint_file = None;

    if let Some(dir) = out_dir.filter(|_|object.is_none()) {
        fs::create_dir_all(dir)?;
        if opts.emit_keyframe_rgb {
            let kf_dir = dir.join("keyframes");
            fs::create_dir_all(&kf_dir)?;
            let rgb_ids = if matches!(
                motion_evidence.as_ref().map(|e| e.class),
                Some(motion::MotionClass::DepthVariation)
            ) && depth_maps.iter().all(|d| d.valid_count == 0)
            {
                survey_rgb_frames(
                    &tracking.keyframes,
                    &sfm_res.frame_poses,
                    &sfm_res.frame_pose_source,
                    &sfm_res.frame_inliers,
                    &sfm_res.frame_reproj_err_px,
                )
            } else {
                tracking.keyframes.clone()
            };
            for fi in rgb_ids {
                let rel = format!("keyframes/kf_{fi:04}.png");
                frames[fi].rgb.save(dir.join(&rel))?;
                kf_rgb_rel.insert(fi, rel);
            }
        }
        if opts.emit_depth && !depth_maps.is_empty() {
            let d_dir = dir.join("depth");
            fs::create_dir_all(&d_dir)?;
            for dm in &depth_maps {
                if dm.valid_count == 0 {
                    continue;
                }
                let mut scaled_dm = dm.clone();
                for z in &mut scaled_dm.depth {
                    if *z > 0.0 {
                        *z = (*z as f64 * unit_scale) as f32;
                    }
                }
                let rel = format!("depth/kf_{:04}.png", dm.frame_idx);
                write_depth_png_16(&scaled_dm, &dir.join(&rel))?;
                kf_depth_rel.insert(dm.frame_idx, rel);
            }
        }
        if opts.emit_blueprint && !surfaces.is_empty() {
            let rel = "scene.bp.toml".to_owned();
            emit_starter_blueprint_toml(&surfaces, "relative", &dir.join(&rel))?;
            blueprint_file = Some(rel);
        }
    }

    // 7. Assemble Y-up camera trajectory (`eye`, `target`, `up`) for every frame.
    let look_dist = 1.0;
    let mut frame_poses_out = Vec::with_capacity(frames.len());
    let mut keyframe_refs = Vec::with_capacity(tracking.keyframes.len());
    let mut prev_eye: Option<DVec3> = None;
    let mut traj_len = 0.0;
    let mut frames_registered = 0usize;
    let mut frames_pnp = 0usize;
    let mut frames_interp = 0usize;

    let pose_to_yup = |p: CameraPose| -> ([f64; 3], [f64; 3], [f64; 3]) {
        let eye = final_rot * xform_pt(p.center()) + DVec3::new(0.0, y_shift, 0.0);
        let fwd = (final_rot * xform_dir(p.forward_world())).normalize_or_zero();
        let up = (final_rot * xform_dir(p.up_world_cv())).normalize_or_zero();
        let target = eye + fwd * look_dist;
        (eye.to_array(), target.to_array(), up.to_array())
    };

    for (fi, fr) in frames.iter().enumerate() {
        let Some(p) = sfm_res.frame_poses[fi] else {
            continue;
        };
        frames_registered += 1;
        match sfm_res.frame_pose_source[fi] {
            PoseSource::Anchor | PoseSource::KeyframePnp | PoseSource::FramePnp => frames_pnp += 1,
            PoseSource::InterpolatedFallback => frames_interp += 1,
            _ => {}
        }
        let (eye, target, up) = pose_to_yup(p);
        let eye_v = DVec3::from_array(eye);
        if let Some(pe) = prev_eye {
            traj_len += eye_v.distance(pe);
        }
        prev_eye = Some(eye_v);

        let is_kf = kf_set.contains(&fi);
        let rgb_file = kf_rgb_rel.get(&fi).cloned();
        let depth_file = kf_depth_rel.get(&fi).cloned();

        if is_kf {
            keyframe_refs.push(KeyframeReference {
                frame_index: fi,
                time_ms: fr.time_ms,
                rgb_file: rgb_file.clone(),
                depth_file: depth_file.clone(),
                eye,
                target,
                up,
                sharpness: fr.sharpness,
            });
        }
        frame_poses_out.push(VideoFramePose {
            time_ms: fr.time_ms,
            eye,
            target,
            up,
            frame_index: fi,
            is_keyframe: is_kf,
            pose_source: pose_source_label(sfm_res.frame_pose_source[fi]).to_owned(),
            inliers: sfm_res.frame_inliers[fi],
            reproj_err_px: sfm_res.frame_reproj_err_px[fi],
            rgb_file,
            depth_file,
        });
    }

    let mut non_zero_flows: Vec<f64> = tracking
        .per_frame_median_flow_px
        .iter()
        .copied()
        .filter(|&v| v > 0.0)
        .collect();
    non_zero_flows.sort_by(f64::total_cmp);
    let median_step_flow_px = non_zero_flows
        .get(non_zero_flows.len() / 2)
        .copied()
        .unwrap_or(0.0);

    let fov_x_deg = 2.0 * ((0.5 * w as f64) / k.fx).atan().to_degrees();
    let fov_y_deg = 2.0 * ((0.5 * h as f64) / k.fy).atan().to_degrees();

    let points_out: Vec<(f64, f64, f64, u8, u8, u8)> = colored_pts
        .iter()
        .map(|p| (p.pos.x, p.pos.y, p.pos.z, p.color[0], p.color[1], p.color[2]))
        .collect();

    let object=if let Some(cap)=object{
        cap.report.recovered_frames=sfm_res.recovery.recovered_frames.len();
        cap.build(object::Evidence {
            frames, tracks: &tracking.tracks, poses: &frame_poses_out, sparse: &colored_pts, rec: &sfm_res,
            motion: motion_evidence.as_ref(), opts,
        }, xform_pt)?;
        cap.report.elapsed_ms=t0.elapsed().as_millis()as u64;
        Some(cap.report.clone())
    }else{None};
    let keyframes_count = keyframe_refs.len();
    let surfaces_count = surfaces.len();
    Ok(VideoReconstruction {
        schema: VIDEO_SCHEMA_VERSION,
        scale: "relative".to_owned(),
        coordinate_convention: CoordinateConvention {
            up: "+Y".to_owned(),
            handedness: "right".to_owned(),
            camera_forward: "target - eye".to_owned(),
            depth_convention: "camera_z_forward".to_owned(),
            color_range: [0, 255],
        },
        intrinsics: VideoIntrinsicsJson {
            width: w,
            height: h,
            fx: k.fx,
            fy: k.fy,
            cx: k.cx,
            cy: k.cy,
            fov_x_deg,
            fov_y_deg,
            max_dim_fov_deg: if k.fx == Intrinsics::from_fov_deg(w,h,opts.max_dim_fov_deg).fx {opts.max_dim_fov_deg} else { fov_x_deg.max(fov_y_deg) },
        },
        frames: frame_poses_out,
        points: points_out,
        surfaces,
        warnings,
        keyframes: tracking.keyframes,
        keyframe_refs,
        blueprint_file,
        object,
        metrics: VideoReconstructionMetrics {
            frames_decoded: frames.len(),
            frames_registered,
            recovery:sfm_res.recovery,
            frames_pnp,
            frames_interpolated: frames_interp,
            keyframes_count,
            tracks_total: tracking.tracks.len(),
            sparse_points: sparse_count,
            dense_points: dense_count,
            total_points: colored_pts.len(),
            surfaces_count,
            motion_evidence,
            anchor_pair: [sfm_res.anchor_pair.0, sfm_res.anchor_pair.1],
            anchor_parallax_deg: sfm_res.anchor_parallax_deg,
            median_reproj_err_px: sfm_res.median_reproj_err_px,
            median_step_flow_px,
            ba_iterations: sfm_res.ba_iterations,
            trajectory_length: traj_len,
            elapsed_ms: t0.elapsed().as_millis() as u64,
        },
    })
}

/// Output paths summary returned cleanly to CLI callers.
#[derive(Debug, Clone, Serialize)]
pub struct ReconstructVideoCliOutput {
    pub video_json: PathBuf,
    pub scale: String,
    pub frames: usize,
    pub points: usize,
    pub surfaces: usize,
    pub median_reproj_err_px: f64,
    pub anchor_parallax_deg: f64,
    pub trajectory_length: f64,
    pub blueprint_file: Option<PathBuf>,
    pub warnings: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use decode::frames_from_rgb;
    use image::{Rgb, RgbImage};

    #[test]
    fn sparse_walk_supplements_rgb_only_from_accurate_supported_poses() {
        let origins = (0..41)
            .map(|i| {
                Some(CameraPose {
                    t: DVec3::Z * (i as f64 / 40.0),
                    ..CameraPose::IDENTITY
                })
            })
            .collect::<Vec<_>>();
        let mut source = vec![PoseSource::FramePnp; 41];
        let mut support = vec![60; 41];
        let mut errors = vec![0.5; 41];
        source[20] = PoseSource::InterpolatedFallback;
        support[19] = 7;
        errors[21] = 5.;
        let ids = survey_rgb_frames(&[0, 40], &origins, &source, &support, &errors);
        assert_eq!(ids.len(), 8);
        assert_eq!((ids[0], ids[7]), (0, 40));
        assert!(ids.iter().all(|i| !(19..=21).contains(i)));
        assert!(ids.windows(2).all(|p| p[1] > p[0] + 2));
        let fixed = vec![Some(CameraPose::IDENTITY); 41];
        assert_eq!(
            survey_rgb_frames(&[0, 40], &fixed, &source, &support, &errors),
            [0, 40]
        );
    }

    /// Synthesize a textured 3D corner room (floor + back wall + side wall + floating box)
    /// rendered with an exact software pinhole rasterizer along a smooth translating camera path,
    /// then verify the full KLT -> SfM -> BA -> Plane-fit pipeline recovers camera motion, low
    /// reprojection error, and orthogonal planar surfaces end-to-end.
    #[test]
    fn synthetic_textured_room_video_reconstructs_poses_points_and_planes() {
        let w = 240u32;
        let h = 180u32;
        let k = Intrinsics::from_fov_deg(w, h, 64.0);
        let n_frames = 12usize;

        // Deterministic procedural checkerboard + multi-frequency texture per plane.
        let tex_color = |u: f64, v: f64, base: [f64; 3]| -> [u8; 3] {
            let c1 = ((u * 4.0).sin() * (v * 4.0).cos()) * 0.35;
            let c2 = ((u * 11.0 + 0.7).cos() * (v * 9.0 - 0.3).sin()) * 0.25;
            let c3 = if ((u * 3.0).floor() as i32 + (v * 3.0).floor() as i32) & 1 == 0 {
                0.20
            } else {
                -0.20
            };
            let m = (0.55 + c1 + c2 + c3).clamp(0.08, 0.98);
            [
                (base[0] * m * 255.0) as u8,
                (base[1] * m * 255.0) as u8,
                (base[2] * m * 255.0) as u8,
            ]
        };

        let mut gt_eyes = Vec::new();
        let mut raw_frames = Vec::new();

        for fi in 0..n_frames {
            let frac = fi as f64 / (n_frames - 1) as f64;
            // Camera arcs smoothly rightward and slightly forward looking at the room corner (0, 0.6, -2.8)
            let eye = DVec3::new(-0.9 + 1.8 * frac, 1.15 + 0.08 * (frac * 3.0).sin(), 0.2 - 0.35 * frac);
            let target = DVec3::new(0.0, 0.75, -2.8);
            let fwd = (target - eye).normalize();
            let right = fwd.cross(DVec3::Y).normalize();
            let up = right.cross(fwd).normalize();
            gt_eyes.push(eye);

            let mut img = RgbImage::from_pixel(w, h, Rgb([28, 34, 42]));
            for py in 0..h {
                for px in 0..w {
                    let nx = (px as f64 + 0.5 - k.cx) / k.fx;
                    let ny = (py as f64 + 0.5 - k.cy) / k.fy;
                    let dir = (right * nx - up * ny + fwd).normalize();

                    let mut best_t = f64::INFINITY;
                    let mut col = [28u8, 34, 42];

                    // Floor: y = 0, x in [-3, 3], z in [-5, 1]
                    if dir.y.abs() > 1e-6 {
                        let t = (0.0 - eye.y) / dir.y;
                        if t > 0.2 && t < best_t {
                            let p = eye + dir * t;
                            if p.x.abs() <= 3.5 && (-5.0..=1.0).contains(&p.z) {
                                best_t = t;
                                col = tex_color(p.x, p.z, [0.85, 0.72, 0.56]);
                            }
                        }
                    }
                    // Back wall: z = -3.2, x in [-3.5, 3.5], y in [0, 3]
                    if dir.z.abs() > 1e-6 {
                        let t = (-3.2 - eye.z) / dir.z;
                        if t > 0.2 && t < best_t {
                            let p = eye + dir * t;
                            if p.x.abs() <= 3.5 && (0.0..=3.0).contains(&p.y) {
                                best_t = t;
                                col = tex_color(p.x, p.y, [0.76, 0.80, 0.86]);
                            }
                        }
                    }
                    // Left wall: x = -2.2, z in [-5, 1], y in [0, 3]
                    if dir.x.abs() > 1e-6 {
                        let t = (-2.2 - eye.x) / dir.x;
                        if t > 0.2 && t < best_t {
                            let p = eye + dir * t;
                            if (-5.0..=1.0).contains(&p.z) && (0.0..=3.0).contains(&p.y) {
                                best_t = t;
                                col = tex_color(p.z, p.y, [0.70, 0.78, 0.72]);
                            }
                        }
                    }
                    // Foreground textured pillar face: z = -1.9, x in [-0.45, 0.45], y in [0, 1.3]
                    if dir.z.abs() > 1e-6 {
                        let t = (-1.9 - eye.z) / dir.z;
                        if t > 0.2 && t < best_t {
                            let p = eye + dir * t;
                            if p.x.abs() <= 0.45 && (0.0..=1.3).contains(&p.y) {
                                col = tex_color(p.x * 1.8, p.y * 1.8, [0.88, 0.55, 0.45]);
                            }
                        }
                    }
                    img.put_pixel(px, py, Rgb(col));
                }
            }
            raw_frames.push((fi as u64 * 125, img));
        }

        let decoded = frames_from_rgb(raw_frames);
        let opts = ReconstructVideoOptions {
            max_dim: 240,
            max_dim_fov_deg: 64.0,
            target_features: 260,
            emit_depth: false,
            emit_keyframe_rgb: false,
            emit_blueprint: false,
            max_dense_points: 2000,
            ..ReconstructVideoOptions::default()
        };
        let rec = reconstruct_from_frames(&decoded, &opts, None).expect("synthetic video SfM");

        assert_eq!(rec.schema, 1);
        assert_eq!(rec.scale, "relative");
        assert_eq!(rec.frames.len(), n_frames);
        assert!(rec.metrics.sparse_points >= 40, "expected >=40 sparse points, got {}", rec.metrics.sparse_points);
        assert!(rec.metrics.median_reproj_err_px < 1.5, "expected <1.5px reproj err, got {}", rec.metrics.median_reproj_err_px);
        assert!(rec.metrics.trajectory_length > 0.3, "expected non-zero trajectory, got {}", rec.metrics.trajectory_length);
        assert!(!rec.surfaces.is_empty(), "expected at least one planar surface fitted");

        // Verify camera trajectory shape matches ground-truth motion up to similarity (correlation > 0.98).
        let gt_span = gt_eyes.last().unwrap().distance(gt_eyes[0]);
        let rec_eyes: Vec<DVec3> = rec.frames.iter().map(|f| DVec3::from_array(f.eye)).collect();
        let rec_span = rec_eyes.last().unwrap().distance(rec_eyes[0]);
        assert!(rec_span > 0.2, "reconstructed span too small: {rec_span}");
        let mut max_rel_prog_err = 0.0f64;
        for i in 0..n_frames {
            let gt_p = gt_eyes[i].distance(gt_eyes[0]) / gt_span;
            let rec_p = rec_eyes[i].distance(rec_eyes[0]) / rec_span;
            max_rel_prog_err = max_rel_prog_err.max((gt_p - rec_p).abs());
        }
        assert!(
            max_rel_prog_err < 0.08,
            "trajectory progression mismatch vs ground truth: max_rel_prog_err={max_rel_prog_err:.3}"
        );
    }
}
