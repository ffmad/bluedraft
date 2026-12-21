//! Offline multiview capture of a rigid subject. A camera moving around a
//! scene and an object rotating against a static background require different
//! tracks. Both produce the same calibrated, revision-bound observations.
mod aim;
pub(super) mod alignment;
mod anchor;
mod feedback;
mod intrusion;
mod islands;
mod observations;
mod parts;
mod reacquire;
mod ridges;
mod stereo;
mod support_plane;
mod sweep;
mod temporal;
mod texture;
use super::{
    assemble,
    decode::{self, DecodedVideoFrame},
    foreground::{self, Motion},
    motion::{MotionClass, MotionEvidence},
    orbit_surface::{self, View},
    sfm::{self, Intrinsics, SfmResult},
    track, turntable, ReconstructVideoOptions, VideoFramePose,
};
use anyhow::{ensure, Context, Result};
use glam::{DMat3, DVec2, DVec3};
use image::GrayImage;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub struct StageTimes {
    pub decode_us: u64,
    pub tracking_us: u64,
    /// Wall time for both overlapping stages. Decode includes frame
    /// preparation but excludes backpressure. Tracking excludes input waits.
    #[serde(default)]
    pub decode_tracking_us: u64,
    pub masking_us: u64,
    #[serde(default)]
    pub temporal_us: u64,
    #[serde(default)]
    pub feedback_us: u64,
    pub poses_us: u64,
    pub axis_us: u64,
    pub stereo_us: u64,
    pub selection_us: u64,
    pub fusion_us: u64,
    pub texture_us: u64,
    #[serde(default)]
    pub guidance_us: u64,
    pub evidence_us: u64,
}

/// Coverage values are triangle area fractions. A colour sample does not
/// prove depth, material identity, scale or the topology of a hidden surface.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ObjectReport {
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub mode: String,
    pub axis_fit: bool,
    #[serde(default)]
    pub focal_refined: bool,
    #[serde(default)]
    pub radial_exterior: bool,
    #[serde(default)]
    pub inferred_recess: bool,
    pub frames: Vec<usize>,
    pub triangles: usize,
    pub vertices: usize,
    pub coverage: f64,
    pub depth_coverage: f64,
    pub scale: String,
    pub recovered_frames: usize,
    pub elapsed_ms: u64,
    pub timing: StageTimes,
    pub span_deg: f64,
    pub valid_masks: usize,
    #[serde(default)]
    pub refinement: Refinement,
    /// Mean silhouette agreement on additional frames of this same clip.
    pub check_iou: Option<f64>,
    #[serde(default)]
    pub check_frames: Vec<usize>,
    pub next_view: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_direction: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_direction: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_check: Option<SubjectCheck>,
}

#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub struct SubjectCheckMetrics {
    pub fg_tracks_tested: usize,
    pub fg_median_parallax_deg: f64,
    pub fg_vs_bg_rot_err_px: f64,
    pub fg_ray_diam_ratio: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_iou: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_in_frame0_mask: Option<bool>,
}

#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub struct SubjectCheck {
    pub status: String,
    pub action: String,
    #[serde(default)]
    pub findings: Vec<String>,
    pub metrics: SubjectCheckMetrics,
}

#[derive(Clone, Default, Debug)]
pub struct ObjectVideoOptions {
    pub seed: Option<[f32; 2]>,
    pub initial_mask: Option<GrayImage>,
    pub estimate_focal: bool,
    pub check_subject: bool,
    pub check_outlines: bool,
}
/// Amount of mask work, not an accuracy score. Temporal counts span all
/// selected frames. Geometry counts are relative to the temporal pass.
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
pub struct Refinement {
    pub temporal_pixels: usize,
    #[serde(default)]
    pub localized: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub localization: Option<String>,
    /// Secondary pruning when re-localization did not run. Only present when a proposed
    /// cut was accepted for the actual views sent to fusion.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub removal: Option<String>,
    pub projected_views: usize,
    pub changed_views: usize,
    pub added_pixels: usize,
    pub removed_pixels: usize,
}
type Digest = fn(&[u8]) -> String;
pub(super) struct Capture {
    pub report: ObjectReport,
    pub masks: Vec<GrayImage>,
    dir: PathBuf,
    hash: Digest,
    seed: Option<[f32; 2]>,
    check_subject: bool,
    check_outlines: bool,
}

fn write(path: &Path, data: &[u8]) -> Result<()> {
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create {} in a new output directory", path.display()))?;
    f.write_all(data)?;
    Ok(())
}
fn us(start: Instant) -> u64 {
    start.elapsed().as_micros() as u64
}

/// Extract frame 0 (+ optional seed outline & evenly spaced checkpoint frames)
/// using the exact bounded local decoder and `bluedraft.video-first-frame.v1` contract.
pub fn video_first_frame(
    input: &Path,
    out: &Path,
    seed: Option<[f32; 2]>,
    outline_out: Option<&Path>,
    checkpoints: bool,
    fps: f64,
    max_dim: u32,
    hash: Digest,
) -> Result<serde_json::Value> {
    ensure!(
        seed.is_none_or(|p| p.iter().all(|v| (0.0..=1.0).contains(v))),
        "object seed must be normalized x,y"
    );
    let max_frames = if checkpoints { 360 } else { 1 };
    let frames = decode::decode_local_video(input, fps, max_dim, max_frames)?;
    ensure!(!frames.is_empty(), "video produced no decodable frames");
    let f0 = &frames[0];
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    f0.rgb.save(out).with_context(|| format!("saving first frame {}", out.display()))?;
    let rgb8_sha256 = hash(f0.rgb.as_raw());

    let mut outline_sha256: Option<String> = None;
    if let (Some(pt), Some(out_mask)) = (seed, outline_out) {
        let masks = foreground::segment_video(&frames[..1], &[], Some(pt));
        if let Some(m0) = masks.first() {
            if let Some(parent) = out_mask.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)?;
            }
            m0.save(out_mask)
                .with_context(|| format!("saving seed outline {}", out_mask.display()))?;
            outline_sha256 = Some(hash(m0.as_raw()));
        }
    }

    let mut ck_json = Vec::new();
    if checkpoints && frames.len() >= 4 {
        let n = frames.len();
        let mut indices = vec![n / 4, n / 2, (n * 3) / 4];
        indices.sort_unstable();
        indices.dedup();
        indices.retain(|&idx| idx > 0 && idx < n && idx < 360);
        for idx in indices.into_iter().take(3) {
            let ck = &frames[idx];
            let ck_path = PathBuf::from(format!("{}.{}.png", out.display(), idx));
            ck.rgb
                .save(&ck_path)
                .with_context(|| format!("saving checkpoint frame {}", ck_path.display()))?;
            ck_json.push(json!({
                "frame": idx,
                "time_ms": ck.time_ms,
                "rgb8_sha256": hash(ck.rgb.as_raw()),
            }));
        }
    }

    let mut payload = json!({
        "schema": "bluedraft.video-first-frame.v1",
        "frame": 0,
        "width": f0.width,
        "height": f0.height,
        "rgb8_sha256": rgb8_sha256,
    });
    if let Some(os) = outline_sha256 {
        payload["outline_sha256"] = json!(os);
    }
    if checkpoints {
        payload["checkpoints"] = json!(ck_json);
    }
    Ok(payload)
}

/// Select one subject on the first upright frame. Decode uses the same bounded
/// local ffmpeg path as a walkthrough. No depth predictor or lab helper runs.
/// Expected refusals are serialized, never replaced by a single-photo model.
pub fn reconstruct_object_video(
    input: &Path,
    out: &Path,
    opts: &ReconstructVideoOptions,
    seed: Option<[f32; 2]>,
    estimate_focal: bool,
    hash: Digest,
) -> Result<ObjectReport> {
    reconstruct_object_video_with_options(
        input,
        out,
        opts,
        ObjectVideoOptions {
            seed,
            initial_mask: None,
            estimate_focal,
            check_subject: false,
            check_outlines: false,
        },
        hash,
    )
}

pub fn reconstruct_object_video_with_options(
    input: &Path,
    out: &Path,
    opts: &ReconstructVideoOptions,
    obj_opts: ObjectVideoOptions,
    hash: Digest,
) -> Result<ObjectReport> {
    let ObjectVideoOptions {
        seed,
        initial_mask,
        estimate_focal,
        check_subject,
        check_outlines,
    } = obj_opts;
    let start = Instant::now();
    // Overlap one-time Metal PSO startup (~25-35ms) with video decode + KLT.
    super::metal::warm_up_async();
    ensure!(
        seed.is_none_or(|p| p.iter().all(|v| (0.0..=1.0).contains(v))),
        "object seed must be normalized x,y"
    );
    ensure!(
        opts.max_dim_fov_deg.is_finite() && (25.0..=120.0).contains(&opts.max_dim_fov_deg),
        "object FOV must be between 25 and 120 degrees"
    );
    fs::create_dir_all(out)?;
    for name in ["video.json", "object.glb", "observations"] {
        ensure!(
            fs::symlink_metadata(out.join(name)).is_err(),
            "use a new output directory for object reconstruction"
        );
    }
    let (frames, mut tracking, mut timing) = track_clip(input, opts)?;
    let t = Instant::now();
    let masks = foreground::segment_video_with_mask(&frames, &tracking.tracks, seed, initial_mask.as_ref());
    let valid_masks = masks
        .iter()
        .filter(|m| m.as_raw().iter().any(|&v| v >= 128))
        .count();
    let mode = foreground::motion(&tracking.tracks, &masks);
    timing.masking_us = us(t);
    let mut cap = Capture {
        masks,
        dir: out.into(),
        hash,
        seed,
        check_subject,
        check_outlines,
        report: ObjectReport {
            status: "rejected".into(),
            reason: None,
            mode: match mode {
                Motion::Orbit => "orbit",
                Motion::Turntable => "turntable",
                Motion::Uncertain => "uncertain",
            }
            .into(),
            axis_fit: false,
            focal_refined: false,
            radial_exterior: false,
            inferred_recess: false,
            frames: vec![],
            triangles: 0,
            vertices: 0,
            coverage: 0.,
            depth_coverage: 0.,
            scale: "relative".into(),
            recovered_frames: 0,
            elapsed_ms: 0,
            timing,
            span_deg: 0.,
            valid_masks,
            refinement: Refinement::default(),
            check_iou: None,
            check_frames: vec![],
            next_view: None,
            preview_direction: None,
            suggested_direction: None,
            subject_check: None,
        },
    };
    if valid_masks < 3 {
        return cap.refuse("unclear_subject", start);
    }
    if mode == Motion::Turntable {
        tracking.tracks = foreground::foreground_tracks(&tracking.tracks, &cap.masks);
        tracking.keyframes = foreground::keyframes(&tracking.tracks, &cap.masks);
        tracking.per_frame_median_flow_px = step_flows(&tracking.tracks, frames.len());
    }
    if tracking.keyframes.len() < 2 {
        return cap.refuse("insufficient_motion", start);
    }
    if tracking.tracks.len() < 16 {
        return cap.refuse("unstable_tracking", start);
    }
    let k = Intrinsics::from_fov_deg(frames[0].width, frames[0].height, opts.max_dim_fov_deg);
    let t = Instant::now();
    let Ok(mut result) = sfm::run_with_focal(
        frames.len(),
        &tracking.keyframes,
        &tracking.tracks,
        k,
        estimate_focal && mode == Motion::Orbit,
    ) else {
        return cap.refuse("unstable_tracking", start);
    };
    cap.report.timing.poses_us = us(t);
    cap.report.focal_refined = result.intrinsics.fx != k.fx;
    if mode == Motion::Turntable {
        let t = Instant::now();
        cap.report.axis_fit =
            turntable::constrain(&mut result, &tracking.tracks, &tracking.keyframes);
        cap.report.timing.axis_us = us(t);
        if !cap.report.axis_fit {
            return cap.refuse("unstable_tracking", start);
        }
    }
    if !result.median_reproj_err_px.is_finite() || result.median_reproj_err_px > 2.5 {
        return cap.refuse("unstable_tracking", start);
    }
    let rec = assemble(
        &frames,
        opts,
        Some(out),
        tracking,
        result,
        start,
        Some(&mut cap),
    )?;
    write(&out.join("video.json"), &serde_json::to_vec(&rec)?)?;
    Ok(cap.report)
}

/// Retain RGB for later visibility tests but discard the floating-point
/// pyramid as soon as its last track has moved forward. A bounded queue
/// keeps the decoder ahead of KLT without buffering the entire clip twice.
fn track_clip(
    input: &Path,
    opts: &ReconstructVideoOptions,
) -> Result<(Vec<DecodedVideoFrame>, track::TrackingSummary, StageTimes)> {
    use std::{
        sync::{mpsc::sync_channel, Arc},
        time::Duration,
    };
    let start = Instant::now();
    let workers = super::workers(8);
    let (frames, tracking, decode, waiting) = std::thread::scope(|s| -> Result<_> {
        let (tx, rx) = sync_channel(2);
        let producer = s.spawn(move || -> Result<_> {
            let mut frames = Vec::new();
            let mut blocked = Duration::ZERO;
            decode::visit(
                input,
                opts.sample_fps,
                opts.max_dim,
                opts.max_frames,
                |frame| {
                    let pyramid = track::build_pyramid(&frame.gray);
                    let frame = Arc::new(frame);
                    frames.push(Arc::clone(&frame));
                    let t = Instant::now();
                    if tx.send((frame, pyramid)).is_err() {
                        anyhow::bail!("tracking cancelled")
                    }
                    blocked += t.elapsed();
                    Ok(())
                },
            )?;
            Ok((frames, start.elapsed().saturating_sub(blocked)))
        });
        let mut waiting = Duration::ZERO;
        let stream = std::iter::from_fn(|| {
            let t = Instant::now();
            let sample = rx.recv().ok();
            waiting += t.elapsed();
            sample
        });
        let tracking = track::follow(stream, opts.target_features, 40., workers);
        let (frames, decode) = producer
            .join()
            .map_err(|_| anyhow::anyhow!("video reader stopped"))??;
        Ok((frames, tracking, decode, waiting))
    })?;
    let frames = frames
        .into_iter()
        .map(|p| Arc::try_unwrap(p).map_err(|_| anyhow::anyhow!("retained tracking frame")))
        .collect::<Result<Vec<_>>>()?;
    let elapsed = start.elapsed();
    let timing = StageTimes {
        decode_us: decode.as_micros() as u64,
        tracking_us: elapsed.saturating_sub(waiting).as_micros() as u64,
        decode_tracking_us: elapsed.as_micros() as u64,
        ..Default::default()
    };
    Ok((frames, tracking, timing))
}

fn step_flows(tracks: &[track::FeatureTrack], n: usize) -> Vec<f64> {
    let mut values = vec![Vec::new(); n];
    for t in tracks {
        for p in t.obs.windows(2) {
            if p[0].0 + 1 == p[1].0 {
                values[p[1].0].push(p[1].1.distance(p[0].1))
            }
        }
    }
    values
        .into_iter()
        .map(|mut x| {
            if x.is_empty() {
                0.
            } else {
                quantile(&mut x, 0.5)
            }
        })
        .collect()
}

pub(super) struct Evidence<'a> {
    pub frames: &'a [DecodedVideoFrame],
    pub poses: &'a [VideoFramePose],
    pub tracks: &'a [track::FeatureTrack],
    pub sparse: &'a [super::dense::ColoredPoint3],
    pub rec: &'a SfmResult,
    pub motion: Option<&'a MotionEvidence>,
    pub opts: &'a ReconstructVideoOptions,
}

impl Capture {
    fn reject(&mut self, reason: &str) {
        self.report.status = "rejected".into();
        self.report.reason = Some(reason.into());
        self.report.next_view = Some(
            match reason {
                "unclear_subject" => "mark_subject",
                "insufficient_motion" => "move_sideways",
                "unstable_tracking" => "slow_down",
                _ => "keep_subject_in_frame",
            }
            .into(),
        );
    }
    fn refuse(mut self, reason: &str, start: Instant) -> Result<ObjectReport> {
        self.reject(reason);
        self.report.elapsed_ms = start.elapsed().as_millis() as u64;
        write(
            &self.dir.join("video.json"),
            &serde_json::to_vec(&json!({
                "schema":1,"scale":"relative","frames":[],"object":self.report,
            }))?,
        )?;
        Ok(self.report)
    }
    pub(super) fn includes(&self, obs: &[(usize, DVec2)]) -> bool {
        obs.iter()
            .filter(|&&(i, p)| inside(&self.masks[i], p))
            .count()
            >= 2
    }
    pub(super) fn build(
        &mut self,
        evidence: Evidence<'_>,
        aligned: impl Fn(DVec3) -> DVec3,
    ) -> Result<()> {
        let Evidence {
            frames,
            tracks,
            poses,
            sparse,
            rec,
            motion,
            opts,
        } = evidence;
        if !self.report.axis_fit
            && matches!(
                motion.map(|m| m.class),
                Some(MotionClass::RotationConsistent | MotionClass::PlanarOrDistant)
            )
        {
            self.reject("insufficient_motion");
            return Ok(());
        }
        let t = Instant::now();
        let mut candidates = Vec::new();
        for pose in poses {
            let i = pose.frame_index;
            if !rec.frame_pose_source[i].measured() || pose.inliers < 8 || pose.reproj_err_px > 2.5
            {
                continue;
            }
            if let Some(view) = Sample::new(&frames[i], &self.masks[i], pose, &rec.intrinsics) {
                candidates.push(view)
            }
        }
        if candidates.len() < 3 {
            self.reject("unclear_subject");
            return Ok(());
        }
        let Some(bounds) = Region::estimate(&mut candidates, rec.intrinsics.fx) else {
            self.reject("inconsistent_views");
            return Ok(());
        };
        let selection = select(&candidates, &bounds, 14);
        self.report.span_deg = selection.span;
        if selection.span < 22. || selection.chosen.len() < 3 {
            self.reject("insufficient_motion");
            return Ok(());
        }
        self.report.timing.selection_us = us(t);
        // Freeze the independently chosen views before segmentation feedback.
        // Rectangles, stereo, atlas, evidence and its digest use the same final pixels.
        let t = Instant::now();
        let quality: Vec<_> = selection
            .chosen
            .iter()
            .map(|&slot| {
                let s = &candidates[slot];
                foreground::quality::measure(&s.fr.rgb, s.mask)
            })
            .collect();
        // Clean contours on a consistent backdrop retain their thin parts.
        // An unstable border or repeated unsupported cuts warrant more work.
        let protect = quality
            .iter()
            .filter(|q| q.stable_fraction >= 0.7 && q.flat_cut <= 0.05)
            .count()
            * 4
            >= quality.len() * 3
            && quality.iter().all(|q| q.flat_cut < 0.10);
        let mut temporal = vec![None; frames.len()];
        // Reserve the temporal warp for unstable observations and short
        // baselines. Well supported views get direct geometric feedback.
        let unstable = quality.iter().any(|q| q.stable_fraction < 0.25)
            && quality
                .iter()
                .any(|q| q.stable_fraction >= 0.75 && q.grouped_cut > 0.4);
        if !protect && (selection.chosen.len() < 4 || self.report.axis_fit || unstable) {
            for &slot in &selection.chosen {
                let s = &candidates[slot];
                temporal[s.i] = Some(s.mask.clone());
            }
            temporal::refine(frames, tracks, &self.masks, &mut temporal, self.seed);
        }
        let mut inputs = candidates.clone();
        for &slot in &selection.chosen {
            let s = &candidates[slot];
            if let Some(m) = temporal[s.i].take() {
                temporal[s.i] = feedback::temporal_edits(s, m, self.seed);
            }
        }
        for &slot in &selection.chosen {
            let s = &candidates[slot];
            if let Some(next) = temporal[s.i]
                .as_ref()
                .and_then(|m| Sample::new(s.fr, m, s.pose, &rec.intrinsics))
            {
                self.report.refinement.temporal_pixels += next
                    .mask
                    .as_raw()
                    .iter()
                    .zip(s.mask.as_raw())
                    .filter(|(a, b)| a != b)
                    .count();
                inputs[slot] = Sample {
                    weight: s.weight,
                    ..next
                };
            }
        }
        self.report.timing.temporal_us = us(t);
        let samples: Vec<_> = selection.chosen.iter().map(|&i| &inputs[i]).collect();
        let t = Instant::now();
        // A user mark takes precedence over all automatic re-localization.
        // Keep the capture poses fixed. Recheck the baseline relative to
        // the proposed subject rather than carrying the old extent across.
        // When clutter dominates both borders and contour gaps, propagating
        // foreground colour can reinforce a neighboring object. Require a
        // supported re-localization before changing those masks further.
        let clutter = quality.iter().filter(|q| q.stable_fraction < 0.5).count() * 2
            >= quality.len()
            && quality.iter().filter(|q| q.flat_cut > 0.05).count() * 2 >= quality.len();
        let automatic_orbit =
            self.seed.is_none() && !self.report.axis_fit && self.report.mode == "orbit";
        let accept = |method: &'static str, (masks, region): (Vec<GrayImage>, Region)| {
            if masks.len() != samples.len() {
                return None;
            }
            let proposed = samples
                .iter()
                .zip(&masks)
                .map(|(s, m)| Sample::new(s.fr, m, s.pose, &rec.intrinsics))
                .collect::<Option<Vec<_>>>()?;
            let span = reacquire::baseline(&proposed, &region)?;
            Some((method, masks, region, span))
        };
        let localized = if self.seed.is_none() {
            anchor::propose(&samples, &rec.intrinsics, &quality)
                .map(|candidate| ("palette", candidate))
                .or_else(|| {
                    let (side, lost) = reacquire::border(&samples)?;
                    let masks = reacquire::attempt(&samples, &rec.intrinsics, side, lost)?;
                    Some((if lost { "interior" } else { "separating_edge" }, masks))
                })
                .or_else(|| {
                    if !clutter {
                        return None;
                    }
                    islands::propose(&samples, &rec.intrinsics, sparse).map(|m| ("landmarks", m))
                })
                .or_else(|| {
                    if !automatic_orbit {
                        return None;
                    }
                    parts::propose(&samples, &rec.intrinsics).map(|m| ("separate_surfaces", m))
                })
                .and_then(|(method, candidate)| accept(method, candidate))
        } else {
            None
        };
        // A compact tracked patch can occupy only part of a longer
        // outline. Search beyond it, keeping the earlier result on doubt.
        let paired = if automatic_orbit {
            if let Some((_, masks, _, _)) = &localized {
                let updated = samples
                    .iter()
                    .zip(masks)
                    .filter_map(|(s, m)| Sample::new(s.fr, m, s.pose, &rec.intrinsics))
                    .collect::<Vec<_>>();
                (updated.len() == samples.len())
                    .then(|| sweep::propose(&updated.iter().collect::<Vec<_>>()))
                    .flatten()
            } else {
                sweep::propose(&samples)
            }
        } else {
            None
        };
        let localized = paired
            .and_then(|candidate| accept("paired_contours", candidate))
            .or(localized);
        let extended = matches!(
            localized,
            Some(("paired_contours" | "separate_surfaces", ..))
        );
        let (mut refined, bounds) = if let Some((method, masks, region, span)) = localized {
            self.report.refinement.localized = true;
            self.report.refinement.localization = Some(method.into());
            self.report.span_deg = span;
            if method == "palette" {
                self.report.refinement.projected_views = samples.len();
            }
            (masks.into_iter().map(Some).collect(), region)
        } else if protect || clutter {
            (vec![None; samples.len()], bounds)
        } else {
            (
                feedback::pass(
                    &samples,
                    &bounds,
                    self.seed,
                    &mut self.report.refinement,
                    &quality,
                ),
                bounds,
            )
        };
        // Test the latest outlines, and apply the set together. Partial
        // changes to other cameras after a rejected mask cause false carving.
        if automatic_orbit && !self.report.refinement.localized {
            let clean = || {
                let updated = samples
                    .iter()
                    .zip(&refined)
                    .map(|(s, m)| {
                        if let Some(mask) = m {
                            Sample::new(s.fr, mask, s.pose, &rec.intrinsics).map(|v| Sample {
                                weight: s.weight,
                                ..v
                            })
                        } else {
                            Some((*s).clone())
                        }
                    })
                    .collect::<Option<Vec<_>>>()?;
                let views = updated.iter().collect::<Vec<_>>();
                support_plane::refine(&views, &bounds, sparse)
                    .map(|m| ("support_plane", m))
                    .or_else(|| {
                        intrusion::refine(&views, &bounds).map(|m| ("border_attachment", m))
                    })
            };
            if let Some((method, masks)) = clean() {
                // A subtraction preserves the focus and volume of the
                // earlier estimate. Re-centering here can shift an unseen side.
                if masks.len() == samples.len()
                    && samples.iter().zip(&masks).all(|(s, m)| {
                        m.dimensions() == s.mask.dimensions()
                            && Sample::new(s.fr, m, s.pose, &rec.intrinsics).is_some()
                    })
                {
                    refined = masks.into_iter().map(Some).collect();
                    self.report.refinement.removal = Some(method.into());
                }
            }
        }
        for (&slot, mask) in selection.chosen.iter().zip(&refined) {
            let s = &candidates[slot];
            if let Some(next) = mask
                .as_ref()
                .filter(|m| *m != inputs[slot].mask)
                .and_then(|m| Sample::new(s.fr, m, s.pose, &rec.intrinsics))
            {
                self.report.refinement.changed_views += 1;
                for (&a, &b) in inputs[slot].mask.as_raw().iter().zip(next.mask.as_raw()) {
                    self.report.refinement.added_pixels += usize::from(b > a);
                    self.report.refinement.removed_pixels += usize::from(a > b);
                }
                inputs[slot] = Sample {
                    weight: s.weight,
                    ..next
                };
            }
        }
        // Optional interactive Brain outline check over binary `BDVIEW1` pipe (`--check-outlines`).
        let mut checked_outlines: Vec<Option<GrayImage>> = vec![None; selection.chosen.len()];
        if self.check_outlines {
            let mut stdin = io::stdin().lock();
            let mut stdout = io::stdout().lock();
            let mut magic = [0u8; 8];
            if stdin.read_exact(&mut magic).is_ok() && &magic == b"BDVIEW1\n" {
                let mut sent = 0usize;
                for (k, &slot) in selection.chosen.iter().enumerate() {
                    if sent >= 16 {
                        break;
                    }
                    let s = &inputs[slot];
                    if s.i == 0 || s.i >= 360 {
                        continue;
                    }
                    let (w, h) = s.mask.dimensions();
                    if w == 0 || h == 0 || w > 1280 || h > 1280 {
                        continue;
                    }
                    let rgb = s.fr.rgb.as_raw();
                    let mask = s.mask.as_raw();
                    let rgb_sha = (self.hash)(rgb);
                    let mask_sha = (self.hash)(mask);
                    let header = format!("BDVIEW1 {} {} {} {} {}\n", s.i, w, h, rgb_sha, mask_sha);
                    let expected_tok = (self.hash)(header.as_bytes());
                    if stdout.write_all(header.as_bytes()).is_err()
                        || stdout.write_all(rgb).is_err()
                        || stdout.write_all(mask).is_err()
                        || stdout.flush().is_err()
                    {
                        break;
                    }
                    sent += 1;
                    let mut tok_buf = [0u8; 64];
                    let mut flag = [0u8; 1];
                    if stdin.read_exact(&mut tok_buf).is_err() || stdin.read_exact(&mut flag).is_err() {
                        break;
                    }
                    if tok_buf.as_slice() != expected_tok.as_bytes() {
                        break;
                    }
                    if flag[0] == 1 {
                        let mut next_raw = vec![0u8; (w as usize) * (h as usize)];
                        if stdin.read_exact(&mut next_raw).is_err() {
                            break;
                        }
                        if next_raw.iter().all(|&v| v == 0 || v == 255) {
                            if let Some(next_img) = GrayImage::from_raw(w, h, next_raw) {
                                checked_outlines[k] = Some(next_img);
                            }
                        }
                    }
                }
            }
        }
        for (&slot, next_img_opt) in selection.chosen.iter().zip(&checked_outlines) {
            if let Some(next_img) = next_img_opt {
                let base_s = &candidates[slot];
                if let Some(next_sample) = Sample::new(base_s.fr, next_img, base_s.pose, &rec.intrinsics) {
                    self.report.refinement.changed_views += 1;
                    for (&a, &b) in inputs[slot].mask.as_raw().iter().zip(next_sample.mask.as_raw()) {
                        self.report.refinement.added_pixels += usize::from(b > a);
                        self.report.refinement.removed_pixels += usize::from(a > b);
                    }
                    inputs[slot] = Sample {
                        weight: base_s.weight,
                        ..next_sample
                    };
                }
            }
        }
        let samples: Vec<_> = selection.chosen.iter().map(|&i| &inputs[i]).collect();
        self.report.timing.feedback_us = us(t);
        self.report.preview_direction = Some(alignment::preview(&samples, &bounds));
        let t = Instant::now();
        let maps = stereo::estimate(&samples, &inputs, &bounds);
        self.report.timing.stereo_us += us(t);
        let views: Vec<View<'_>> = samples
            .iter()
            .zip(&maps)
            .map(|(s, d)| View {
                width: s.mask.width() as usize,
                height: s.mask.height() as usize,
                mask: s.mask.as_raw(),
                weight: s.weight as f32,
                projection: s.projection,
                depth: d.as_deref(),
            })
            .collect();
        let t = Instant::now();
        let lo = bounds.center - DVec3::splat(bounds.radius);
        let hi = bounds.center + DVec3::splat(bounds.radius);
        // Sparse features from the original patch can crop away the
        // recovered ends. Retain stereo carving and the measured poses.
        let landmarks = if extended {
            Vec::new()
        } else {
            sparse.iter().map(|q| q.pos).collect::<Vec<_>>()
        };
        let result = orbit_surface::tracked(
            &views,
            lo.to_array(),
            hi.to_array(),
            112,
            &landmarks,
            self.report.refinement.projected_views > 0
                && !self.report.refinement.localized
                && feedback::repeated_cuts(&quality),
        );
        self.report.timing.fusion_us = us(t);
        let Ok(mut mesh) = result else {
            self.reject("no_surface");
            return Ok(());
        };
        let extra = checks(&candidates, &selection.chosen, &bounds);
        let profile = orbit_surface::radial::propose(
            &mut mesh,
            &views,
            &extra,
            2. * bounds.radius / 112.,
            || {
                rec.map_points
                    .iter()
                    .filter_map(|mp| {
                        if mp.max_parallax_deg < 5. || mp.reproj_err_px > 1.25 || mp.obs.len() < 3 {
                            return None;
                        }
                        let observations = mp
                            .obs
                            .iter()
                            .filter_map(|&(i, uv)| {
                                if !rec.frame_pose_source[i].measured() {
                                    return None;
                                }
                                let cam = rec.frame_poses[i]?;
                                (cam.project(&rec.intrinsics, mp.pos)?.distance(uv) <= 2.)
                                    .then(|| (i, aligned(cam.center())))
                            })
                            .collect::<Vec<_>>();
                        (observations.len() >= 3).then(|| orbit_surface::radial::recess::Track {
                            point: aligned(mp.pos),
                            observations,
                        })
                    })
                    .collect()
            },
        );
        self.report.inferred_recess = profile.as_ref().is_some_and(|p| p.recess.is_some());
        self.report.radial_exterior = profile.is_some();
        let scores: Vec<_> = extra
            .iter()
            .filter_map(|(id, v)| orbit_surface::agreement(&mesh, v).map(|x| (*id, x as f64)))
            .collect();
        self.report.check_frames = scores.iter().map(|p| p.0).collect();
        if !scores.is_empty() {
            self.report.check_iou =
                Some(scores.iter().map(|p| p.1).sum::<f64>() / scores.len() as f64);
        }
        if self.check_subject {
            let mut fg_reproj_errs: Vec<f64> = Vec::new();
            let mut fg_parallaxes: Vec<f64> = Vec::new();
            let mut fg_ray_misses: Vec<f64> = Vec::new();
            let mut fg_tracks_tested = 0usize;
            for tr in tracks {
                let mut views: Vec<(sfm::CameraPose, DVec2)> = Vec::new();
                for &(fi, uv) in &tr.obs {
                    if fi >= self.masks.len() || !rec.frame_pose_source.get(fi).copied().is_some_and(|s| s.measured()) {
                        continue;
                    }
                    if !inside(&self.masks[fi], uv) {
                        continue;
                    }
                    if let Some(pose) = rec.frame_poses.get(fi).and_then(|p| *p) {
                        views.push((pose, uv));
                    }
                }
                if views.len() < 2 {
                    continue;
                }
                fg_tracks_tested += 1;
                let norm_views: Vec<(sfm::CameraPose, DVec2)> = views
                    .iter()
                    .map(|&(p, uv)| (p, rec.intrinsics.unproject(uv)))
                    .collect();
                if let Some(pt3) = sfm::triangulate_multi_dlt(&norm_views) {
                    let mut errs = Vec::new();
                    let mut rays = Vec::new();
                    for &(p, uv) in &views {
                        if let Some(proj) = p.project(&rec.intrinsics, pt3) {
                            errs.push(proj.distance(uv));
                        }
                        let c = p.center();
                        let dir = (pt3 - c).normalize_or_zero();
                        if dir.length_squared() > 0.5 {
                            rays.push((c, dir));
                        }
                    }
                    if !errs.is_empty() {
                        errs.sort_by(|a, b| a.total_cmp(b));
                        fg_reproj_errs.push(errs[errs.len() / 2]);
                    }
                    let mut max_par = 0.0_f64;
                    let mut max_miss = 0.0_f64;
                    for a in 0..rays.len() {
                        for b in (a + 1)..rays.len() {
                            let cos_a = rays[a].1.dot(rays[b].1).clamp(-1.0, 1.0);
                            max_par = max_par.max(cos_a.acos().to_degrees());
                            let cross = rays[a].1.cross(rays[b].1);
                            let cn = cross.length();
                            if cn > 1e-4 {
                                let miss = ((rays[b].0 - rays[a].0).dot(cross)).abs() / cn;
                                max_miss = max_miss.max(miss);
                            }
                        }
                    }
                    fg_parallaxes.push(max_par);
                    fg_ray_misses.push(max_miss);
                }
            }
            fg_reproj_errs.sort_by(|a, b| a.total_cmp(b));
            fg_parallaxes.sort_by(|a, b| a.total_cmp(b));
            fg_ray_misses.sort_by(|a, b| a.total_cmp(b));
            let med = |v: &[f64]| if v.is_empty() { 0.0 } else { v[v.len() / 2] };
            let p90 = |v: &[f64]| if v.is_empty() { 0.0 } else { v[(v.len() * 9) / 10] };
            let fg_median_parallax_deg = med(&fg_parallaxes);
            let fg_vs_bg_rot_err_px = med(&fg_reproj_errs);
            let diam = (bounds.radius * 2.0).max(1e-3);
            let fg_ray_diam_ratio = p90(&fg_ray_misses) / diam;
            let seed_in_frame0_mask = self.seed.and_then(|s| {
                self.masks.first().map(|m0| {
                    let x = ((s[0] as f64) * (m0.width().saturating_sub(1) as f64)).round() as u32;
                    let y = ((s[1] as f64) * (m0.height().saturating_sub(1) as f64)).round() as u32;
                    x < m0.width() && y < m0.height() && m0.get_pixel(x, y)[0] >= 128
                })
            });
            let mut findings = Vec::new();
            if fg_tracks_tested < 8 {
                findings.push("insufficient_subject_tracks".to_string());
            }
            if seed_in_frame0_mask == Some(false) {
                findings.push("tap_off_surface".to_string());
            }
            if fg_median_parallax_deg < 2.0 {
                findings.push("low_subject_parallax".to_string());
            }
            if self.report.check_iou.is_some_and(|v| v < 0.35) {
                findings.push("unstable_outline".to_string());
            }
            let motion_violation = fg_ray_diam_ratio > 2.2
                || fg_vs_bg_rot_err_px > 120.0
                || (fg_median_parallax_deg < 1.0 && fg_vs_bg_rot_err_px > 60.0);
            if motion_violation {
                findings.push("subject_motion_vs_camera".to_string());
            }
            let (status, action) = if motion_violation || findings.iter().any(|f| f == "tap_off_surface") {
                ("rejected", "reject")
            } else if fg_tracks_tested < 8 {
                ("weak_evidence", "none")
            } else if !findings.is_empty() {
                ("warn", "none")
            } else {
                ("consistent", "none")
            };
            self.report.subject_check = Some(SubjectCheck {
                status: status.to_string(),
                action: action.to_string(),
                findings,
                metrics: SubjectCheckMetrics {
                    fg_tracks_tested,
                    fg_median_parallax_deg,
                    fg_vs_bg_rot_err_px,
                    fg_ray_diam_ratio,
                    check_iou: self.report.check_iou,
                    seed_in_frame0_mask,
                },
            });
        }
        self.report.timing.fusion_us = us(t);
        self.report.frames = samples.iter().map(|s| s.i).collect();
        self.report.triangles = mesh.triangles.len();
        self.report.vertices = mesh.vertices.len();
        if mesh.triangles.len() < 64 {
            self.reject("no_surface");
            return Ok(());
        }
        let t = Instant::now();
        let stats = texture::bake(&mesh, &samples, &views, bounds.radius)?;
        self.report.coverage = stats.coverage;
        self.report.depth_coverage = stats.depth_coverage;
        if self.report.coverage < 0.12 {
            self.reject("inconsistent_views");
            return Ok(());
        }
        texture::export(&self.dir, &mesh, &stats)?;
        self.report.timing.texture_us = us(t);
        let t = Instant::now();
        let eyes = samples.iter().map(|s| s.eye).collect::<Vec<_>>();
        if let Some((kind, dir)) = aim::suggest(&mesh, &stats.primary, &eyes) {
            self.report.suggested_direction = Some(dir);
            self.report.next_view = Some(kind.into());
        } else {
            self.report.next_view = Some(selection.next.into());
        }
        self.report.timing.guidance_us = us(t);
        let t = Instant::now();
        observations::save(
            self,
            &samples,
            rec,
            &stats,
            &mesh,
            (opts, &maps),
            profile.as_ref(),
        )?;
        self.report.timing.evidence_us = us(t);
        self.report.status = "ok".into();
        Ok(())
    }
}

fn inside(mask: &GrayImage, p: DVec2) -> bool {
    p.is_finite()
        && p.x >= 0.
        && p.y >= 0.
        && p.x < (mask.width() as f64)
        && p.y < (mask.height() as f64)
        && mask[(p.x as u32, p.y as u32)][0] >= 128
}

#[derive(Clone)]
struct Sample<'a> {
    i: usize,
    fr: &'a DecodedVideoFrame,
    mask: &'a GrayImage,
    pose: &'a VideoFramePose,
    eye: DVec3,
    ray: DVec3,
    span: f64,
    rect: [u32; 4],
    projection: [[f64; 4]; 3],
    weight: f64,
    clipped: f64,
    sharpness: f64,
}
impl<'a> Sample<'a> {
    fn new(
        fr: &'a DecodedVideoFrame,
        mask: &'a GrayImage,
        pose: &'a VideoFramePose,
        k: &Intrinsics,
    ) -> Option<Self> {
        let (w, h) = mask.dimensions();
        let (mut left, mut top, mut right, mut bottom) = (w, h, 0, 0);
        let mut pixels = 0;
        let mut saturated = 0;
        let mut sharp = 0.;
        let gray = fr.gray.as_raw();
        let stride = w as usize;
        for (index, &v) in mask.as_raw().iter().enumerate() {
            if v < 128 {
                continue;
            }
            let (x, y) = (index as u32 % w, index as u32 / w);
            left = left.min(x);
            top = top.min(y);
            right = right.max(x + 1);
            bottom = bottom.max(y + 1);
            pixels += 1;
            let l = gray[index];
            if !(5..=250).contains(&l) {
                saturated += 1;
            }
            if x > 0 && x + 1 < w && y > 0 && y + 1 < h {
                let lap = 4. * l as f64
                    - gray[index - 1] as f64
                    - gray[index + 1] as f64
                    - gray[index - stride] as f64
                    - gray[index + stride] as f64;
                sharp += lap * lap;
            }
        }
        if pixels < w * h / 60 || pixels * 10 > w * h * 9 || right - left < 10 || bottom - top < 10
        {
            return None;
        }
        let clipped = saturated as f64 / pixels as f64;
        let sharpness = sharp / pixels as f64;
        let eye = DVec3::from_array(pose.eye);
        let forward = (DVec3::from_array(pose.target) - eye).try_normalize()?;
        let x = forward.cross(DVec3::from_array(pose.up)).try_normalize()?;
        let y = forward.cross(x);
        let ray = (forward
            + x * ((left + right) as f64 * 0.5 - k.cx) / k.fx
            + y * ((top + bottom) as f64 * 0.5 - k.cy) / k.fy)
            .try_normalize()?;
        let row = |v: DVec3| [v.x, v.y, v.z, -v.dot(eye)];
        let projection = [
            row(x * k.fx + forward * k.cx),
            row(y * k.fy + forward * k.cy),
            row(forward),
        ];
        let edge = if left == 0 || top == 0 || right == w || bottom == h {
            0.6
        } else {
            1.
        };
        let weight = (1. - clipped * 0.7) * edge * (1. - (pose.reproj_err_px * 0.16).min(0.5));
        Some(Self {
            i: pose.frame_index,
            fr,
            pose,
            mask,
            eye,
            ray,
            rect: [left, top, right, bottom],
            span: (right - left).max(bottom - top) as f64,
            projection,
            weight,
            clipped,
            sharpness,
        })
    }
    fn project(&self, p: DVec3) -> (DVec2, f64) {
        let r = |m: [f64; 4]| m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3];
        let [x, y, z] = self.projection.map(r);
        (DVec2::new(x / z, y / z), z)
    }
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    let i = ((v.len() - 1) as f64 * q).round() as usize;
    *v.select_nth_unstable_by(i, f64::total_cmp).1
}

struct Region {
    center: DVec3,
    radius: f64,
}
impl Region {
    /// Robust closest point of the subject rays, then reject inconsistent
    /// masks. The room, table and floor stay out of the size estimate.
    fn estimate(all: &mut Vec<Sample>, focal: f64) -> Option<Self> {
        let mut center = DVec3::ZERO;
        for iter in 0..4 {
            let mut a = DMat3::ZERO;
            let mut b = DVec3::ZERO;
            for s in all.iter() {
                let p = s.ray;
                let m = DMat3::IDENTITY - DMat3::from_cols(p * p.x, p * p.y, p * p.z);
                let w = if iter == 0 {
                    s.weight
                } else {
                    let v = center - s.eye;
                    let relative = (m * v).length() * focal / (s.span * v.dot(p)).max(1e-6);
                    s.weight / (1. + (relative / 0.12).powi(2))
                };
                a += m * w;
                b += m * s.eye * w;
            }
            if a.determinant() <= 1e-8 {
                return None;
            }
            center = a.inverse() * b;
            if !center.is_finite() {
                return None;
            }
        }
        let diam = |s: &Sample| s.span * (center - s.eye).dot(s.ray) / focal;
        let mut sizes: Vec<_> = all.iter().map(diam).filter(|&v| v > 1e-6).collect();
        if sizes.len() * 2 < all.len() {
            return None;
        }
        let median = quantile(&mut sizes, 0.5);
        let sharp = quantile(
            &mut all.iter().map(|s| s.sharpness).collect::<Vec<_>>(),
            0.5,
        )
        .max(1.);
        all.retain_mut(|s| {
            let d = diam(s);
            let offset = (center - s.eye).cross(s.ray).length() / d.max(1e-6);
            if !(0.5..1.8).contains(&(d / median)) || offset > 0.35 {
                return false;
            }
            s.weight *=
                (s.sharpness / sharp).sqrt().clamp(0.5, 1.) / (1. + (offset / 0.24).powi(2));
            s.weight >= 0.3
        });
        if all.len() < 3 {
            return None;
        }
        sizes = all.iter().map(diam).collect();
        Some(Self {
            center,
            radius: 0.59 * quantile(&mut sizes, 0.85),
        })
    }
}
struct Selection {
    chosen: Vec<usize>,
    span: f64,
    next: &'static str,
}
fn select(all: &[Sample], bounds: &Region, budget: usize) -> Selection {
    // Compare actual sightlines from subject to camera. Frame intervals,
    // stationary pauses and crops are not independent baselines.
    let dirs: Vec<_> = all
        .iter()
        .map(|s| (s.eye - bounds.center).normalize_or_zero())
        .collect();
    let mut chosen: Vec<usize> = Vec::new();
    let mut span = 0f64;
    let mut nearest = vec![std::f64::consts::PI; all.len()];
    while chosen.len() < budget {
        let best = (0..all.len())
            .filter(|&i| nearest[i] > 0.10)
            .max_by(|&i, &j| {
                let score =
                    |x: usize| nearest[x] * all[x].weight.sqrt() * (1. + 0.25 * dirs[x].y.abs());
                score(i).total_cmp(&score(j))
            });
        // If the baseline is short, close gaps with additional registered
        // views. Keep the minimum arc check even with a denser sample.
        let best = best.or_else(|| {
            (chosen.len() < 6 && span.to_degrees() >= 22.)
                .then(|| {
                    (0..all.len())
                        .filter(|&i| nearest[i] > 0.055)
                        .max_by(|&i, &j| {
                            (nearest[i] * all[i].weight).total_cmp(&(nearest[j] * all[j].weight))
                        })
                })
                .flatten()
        });
        let Some(i) = best else { break };
        chosen.push(i);
        for (j, u) in dirs.iter().enumerate() {
            let arc = u.dot(dirs[i]).clamp(-1., 1.).acos();
            span = span.max(arc);
            nearest[j] = nearest[j].min(arc);
        }
    }
    chosen.sort_unstable();
    let next = if span.to_degrees() < 110. {
        "opposite_side"
    } else if chosen.iter().all(|&i| dirs[i].y < 0.60) {
        "higher_angle"
    } else {
        "underside"
    };
    Selection {
        chosen,
        span: span.to_degrees(),
        next,
    }
}
/// Compare against other silhouettes sampled along the estimated path.
/// These frames may have contributed tracks or stereo matches. They are not
/// independent references, and the score cannot verify occluded structure.
fn checks<'a>(
    all: &'a [Sample<'a>],
    selected: &[usize],
    bounds: &Region,
) -> Vec<(usize, View<'a>)> {
    let dirs: Vec<_> = all
        .iter()
        .map(|s| (s.eye - bounds.center).normalize_or_zero())
        .collect();
    let mut nearest = vec![4f64; all.len()];
    let mut out = vec![];
    let update = |i: usize, nearest: &mut [f64]| {
        for (j, d) in dirs.iter().enumerate() {
            nearest[j] = nearest[j].min(d.distance_squared(dirs[i]));
        }
    };
    for &i in selected {
        update(i, &mut nearest)
    }
    for _ in 0..5 {
        let Some(i) = (0..all.len())
            .filter(|&i| nearest[i] > 0.0003)
            .max_by(|&i, &j| (nearest[i] * all[i].weight).total_cmp(&(nearest[j] * all[j].weight)))
        else {
            break;
        };
        let s = &all[i];
        out.push((
            s.i,
            View {
                width: s.mask.width() as usize,
                height: s.mask.height() as usize,
                mask: s.mask.as_raw(),
                weight: s.weight as f32,
                projection: s.projection,
                depth: None,
            },
        ));
        update(i, &mut nearest);
    }
    out
}
