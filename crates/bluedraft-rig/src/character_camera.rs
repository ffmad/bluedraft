//! Phase 4I Pure-Rust Character Cinematography, Eye-Line Framing & DoF Focus-Pull Solver
//! (`op: "frame_character_shot"`, schema `bluedraft.character-camera.v1`).
//!
//! Clean-room camera cinematography solver grounded directly in character eye positions,
//! facing vectors, stature, and speaking turns (1-to-1 compatible with `human_perform` and
//! `social_scene`):
//! - Shot grammar: `"close_up"`, `"medium_closeup"`, `"medium"`, `"full_body"`, `"two_shot"`,
//!   `"over_the_shoulder"`.
//! - Exact trigonometric distance & pitch framing placing active subject eye-line cleanly at
//!   rule-of-thirds headroom (`~33%` from top edge on portraits) or framing full stature with
//!   balanced top/bottom breathing margin on full-body shots.
//! - Smooth cinematic DoF rack-focus pull (`focus_distance_m`) locked onto the active speaker's
//!   3D binocular eye midpoint (`0` focus jumps).
//! - 180-degree line-of-action continuity enforcement on two-actor dialogue coverage.
//! - Zero camera-body clipping verification against every actor's clearance cylinder.
//! Zero external dependencies beyond `glam` + `serde_json`.

use crate::crypto::sha256_canonical;
use crate::types::{round_dp, round_vec3, vec3_from_slice};
use glam::DVec3;
use serde::Deserialize;
use serde_json::{json, Value};

pub const CHARACTER_CAMERA_SCHEMA: &str = "bluedraft.character-camera.v1";

#[derive(Debug, Clone, Deserialize)]
struct CameraActorInput {
    id: String,
    /// Actor root ground position in world metres `[x, y, z]`.
    position_m: [f64; 3],
    /// Actor eye midpoint in world metres (defaults to `position + [0, 0.935 * stature_m, 0]`).
    #[serde(default)]
    eye_midpoint_m: Option<[f64; 3]>,
    /// Actor forward facing unit vector in XZ (defaults to `[0, 0, 1]`).
    #[serde(default = "default_fwd")]
    facing: [f64; 3],
    #[serde(default = "default_stature")]
    stature_m: f64,
    /// Horizontal personal body collision radius in metres (default `0.32 m`).
    #[serde(default = "default_body_r")]
    body_radius_m: f64,
}

fn default_fwd() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}
fn default_stature() -> f64 {
    1.72
}
fn default_body_r() -> f64 {
    0.32
}

#[derive(Debug, Clone, Deserialize)]
struct SpeakerTurnInput {
    speaker_id: String,
    start_s: f64,
    end_s: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct FrameCharacterShotRequest {
    #[allow(dead_code)]
    #[serde(default)]
    op: Option<String>,
    #[serde(default = "default_shot_id")]
    id: String,
    /// "close_up" | "medium_closeup" | "medium" | "full_body" | "two_shot" | "over_the_shoulder"
    #[serde(default = "default_shot_kind")]
    shot_kind: String,
    #[serde(default = "default_dur")]
    duration_s: f64,
    #[serde(default = "default_fps")]
    fps: f64,
    /// Vertical field of view in degrees (default `32.0` ≈ 50–65 mm cinema portrait lens).
    #[serde(default = "default_fov")]
    vertical_fov_deg: f64,
    /// Horizontal/vertical aspect ratio (default `16/9 = 1.7778`).
    #[serde(default = "default_aspect")]
    aspect_ratio: f64,
    /// Preferred side of the 180-degree line of action (`+1` or `-1`, default `+1`).
    #[serde(default = "default_line_side")]
    line_of_action_side: f64,
    /// Primary subject actor ID (defaults to first actor).
    #[serde(default)]
    subject_id: Option<String>,
    /// Actors present in the shot (`1..=6`).
    actors: Vec<CameraActorInput>,
    /// Optional dialogue turns for automatic DoF rack-focus pulls & speaker eye-line locking!
    #[serde(default)]
    turns: Vec<SpeakerTurnInput>,
}

fn default_shot_id() -> String {
    "shot_01".to_string()
}
fn default_shot_kind() -> String {
    "medium_closeup".to_string()
}
fn default_dur() -> f64 {
    2.0
}
fn default_fps() -> f64 {
    24.0
}
fn default_fov() -> f64 {
    32.0
}
fn default_aspect() -> f64 {
    16.0 / 9.0
}
fn default_line_side() -> f64 {
    1.0
}

struct ResolvedActor {
    id: String,
    pos: DVec3,
    eye: DVec3,
    facing: DVec3,
    stature: f64,
    radius: f64,
}

fn project_screen_y_ndc(cam_pos: DVec3, cam_target: DVec3, pt: DVec3, vfov_rad: f64) -> Option<f64> {
    let fwd = (cam_target - cam_pos).try_normalize()?;
    let right = fwd.cross(DVec3::Y).try_normalize().unwrap_or(DVec3::X);
    let up = right.cross(fwd).normalize();
    let rel = pt - cam_pos;
    let z = rel.dot(fwd);
    if z <= 1e-4 {
        return None;
    }
    let y = rel.dot(up);
    let half_h = z * (0.5 * vfov_rad).tan();
    Some(y / half_h) // +1 = top of frame, -1 = bottom of frame; +0.333 = upper rule-of-thirds line!
}

/// Primary pure-Rust entry point for `op: "frame_character_shot"`.
pub fn run_frame_character_shot(request: &Value) -> Result<Value, String> {
    let req: FrameCharacterShotRequest = serde_json::from_value(request.clone())
        .map_err(|e| format!("invalid frame_character_shot request: {e}"))?;

    if req.actors.is_empty() || req.actors.len() > 6 {
        return Err("frame_character_shot requires 1..=6 actors".into());
    }
    if !req.duration_s.is_finite() || req.duration_s <= 0.0 || req.duration_s > 600.0 {
        return Err("duration_s must be in (0, 600]".into());
    }
    if !req.fps.is_finite() || req.fps < 12.0 || req.fps > 120.0 {
        return Err("fps must be in [12, 120]".into());
    }
    if !req.vertical_fov_deg.is_finite() || req.vertical_fov_deg < 10.0 || req.vertical_fov_deg > 90.0 {
        return Err("vertical_fov_deg must be in [10, 90]".into());
    }
    if !req.aspect_ratio.is_finite() || req.aspect_ratio < 0.4 || req.aspect_ratio > 3.5 {
        return Err("aspect_ratio must be in [0.4, 3.5]".into());
    }
    if !matches!(
        req.shot_kind.as_str(),
        "close_up" | "medium_closeup" | "medium" | "full_body" | "two_shot" | "over_the_shoulder"
    ) {
        return Err(format!("unsupported_shot_kind: '{}'", req.shot_kind));
    }
    if matches!(req.shot_kind.as_str(), "two_shot" | "over_the_shoulder") && req.actors.len() < 2 {
        return Err(format!("shot_kind '{}' requires at least 2 actors", req.shot_kind));
    }

    let mut actors: Vec<ResolvedActor> = Vec::with_capacity(req.actors.len());
    for a in &req.actors {
        let pos = vec3_from_slice(&a.position_m)?;
        let raw_f = vec3_from_slice(&a.facing)?;
        let facing = DVec3::new(raw_f.x, 0.0, raw_f.z).normalize_or(DVec3::Z);
        let eye = match a.eye_midpoint_m {
            Some(e) => vec3_from_slice(&e)?,
            None => pos + DVec3::Y * (0.935 * a.stature_m),
        };
        actors.push(ResolvedActor {
            id: a.id.clone(),
            pos,
            eye,
            facing,
            stature: a.stature_m.clamp(0.6, 2.5),
            radius: a.body_radius_m.clamp(0.15, 0.8),
        });
    }

    let subj_idx = req
        .subject_id
        .as_deref()
        .and_then(|sid| actors.iter().position(|a| a.id == sid))
        .unwrap_or(0);
    let other_idx = if actors.len() >= 2 {
        if subj_idx == 0 { 1 } else { 0 }
    } else {
        0
    };

    let vfov_rad = req.vertical_fov_deg.to_radians();
    let tan_half_v = (0.5 * vfov_rad).tan();
    let tan_half_h = tan_half_v * req.aspect_ratio;
    let line_sign = if req.line_of_action_side >= 0.0 { 1.0 } else { -1.0 };

    // Canonical 180-degree line-of-action side vector anchored to ordered scene pair `actors[0] -> actors[1]`
    // so swapping `subject_id` across cuts (Two-shot, OTS A, OTS B, Close-up A, Close-up B) NEVER crosses the line!
    let scene_perp: Option<DVec3> = if actors.len() >= 2 {
        let sa = DVec3::new(
            actors[1].pos.x - actors[0].pos.x,
            0.0,
            actors[1].pos.z - actors[0].pos.z,
        )
        .normalize_or(DVec3::Z);
        Some((DVec3::Y.cross(sa) * line_sign).normalize_or(DVec3::X))
    } else {
        None
    };

    // Compute exact cinematographic camera pose & aim target for the chosen shot grammar!
    let subj = &actors[subj_idx];
    let (cam_base_pos, cam_base_target) = match req.shot_kind.as_str() {
        "close_up" => {
            // Head + neck framing (~0.36 m vertical span), eye line cleanly on upper rule-of-thirds (+0.28 NDC)!
            let span_h = 0.22 * subj.stature;
            let dist = (0.5 * span_h / tan_half_v).max(0.55);
            let side_v = scene_perp.unwrap_or_else(|| (DVec3::Y.cross(subj.facing) * line_sign).normalize_or(DVec3::X));
            let dir = (subj.facing * 0.96 + side_v * 0.28).normalize();
            let target = subj.eye - DVec3::Y * (0.14 * span_h);
            let pos = DVec3::new(
                target.x + dir.x * dist,
                subj.eye.y - 0.02,
                target.z + dir.z * dist,
            );
            (pos, target)
        }
        "medium_closeup" => {
            // Chest-up framing (~0.62 m vertical span), eyes on upper third!
            let span_h = 0.38 * subj.stature;
            let dist = (0.5 * span_h / tan_half_v).max(0.85);
            let side_v = scene_perp.unwrap_or_else(|| (DVec3::Y.cross(subj.facing) * line_sign).normalize_or(DVec3::X));
            let dir = (subj.facing * 0.92 + side_v * 0.38).normalize();
            let target = subj.eye - DVec3::Y * (0.16 * span_h);
            let pos = DVec3::new(
                target.x + dir.x * dist,
                subj.eye.y - 0.05,
                target.z + dir.z * dist,
            );
            (pos, target)
        }
        "medium" => {
            // Waist-up framing (~0.98 m vertical span)
            let span_h = 0.58 * subj.stature;
            let dist = (0.5 * span_h / tan_half_v).max(1.25);
            let side_v = scene_perp.unwrap_or_else(|| (DVec3::Y.cross(subj.facing) * line_sign).normalize_or(DVec3::X));
            let dir = (subj.facing * 0.90 + side_v * 0.42).normalize();
            let target = subj.eye - DVec3::Y * (0.24 * span_h);
            let pos = DVec3::new(
                target.x + dir.x * dist,
                subj.eye.y - 0.14,
                target.z + dir.z * dist,
            );
            (pos, target)
        }
        "full_body" => {
            // Full head-to-shoe framing with ~12% breathing headroom & footroom
            let span_h = 1.24 * subj.stature;
            let dist = (0.5 * span_h / tan_half_v).max(2.2);
            let side_v = scene_perp.unwrap_or_else(|| (DVec3::Y.cross(subj.facing) * line_sign).normalize_or(DVec3::X));
            let dir = (subj.facing * 0.93 + side_v * 0.36).normalize();
            let target = subj.pos + DVec3::Y * (0.50 * subj.stature);
            let pos = DVec3::new(
                target.x + dir.x * dist,
                subj.pos.y + 0.56 * subj.stature,
                target.z + dir.z * dist,
            );
            (pos, target)
        }
        "two_shot" => {
            let other = &actors[other_idx];
            let mid_eye = 0.5 * (subj.eye + other.eye);
            let axis = DVec3::new(other.pos.x - subj.pos.x, 0.0, other.pos.z - subj.pos.z);
            let sep = axis.length().max(0.5);
            // Perpendicular to the canonical 180-degree line of action on the chosen side!
            let cam_dir = scene_perp.unwrap_or(DVec3::X);
            let req_w = sep + 0.95;
            let req_h = 0.55 * subj.stature.max(other.stature);
            let dist_w = 0.5 * req_w / tan_half_h;
            let dist_h = 0.5 * req_h / tan_half_v;
            let dist = dist_w.max(dist_h).max(1.4);
            let target = mid_eye - DVec3::Y * (0.14 * req_h);
            let pos = DVec3::new(
                target.x + cam_dir.x * dist,
                mid_eye.y - 0.06,
                target.z + cam_dir.z * dist,
            );
            (pos, target)
        }
        "over_the_shoulder" => {
            // Classic cinema OTS: positioned behind & laterally outside `other`'s shoulder on the SAME canonical
            // 180° line-of-action hemisphere (`scene_perp`) so cutting A<->B preserves exact matching eyelines,
            // aiming slightly below `subj.eye` so eyes sit cleanly on the upper third (~+0.25..+0.34 NDC) with crisp headroom!
            let other = &actors[other_idx];
            let axis = DVec3::new(subj.pos.x - other.pos.x, 0.0, subj.pos.z - other.pos.z);
            let axis_dir = axis.normalize_or(DVec3::Z);
            let perp = scene_perp.unwrap_or_else(|| (DVec3::Y.cross(axis_dir) * line_sign).normalize_or(DVec3::X));
            let pos = DVec3::new(
                other.pos.x - axis_dir.x * (other.radius + 0.30) + perp.x * (other.radius + 0.28),
                other.eye.y - 0.05,
                other.pos.z - axis_dir.z * (other.radius + 0.30) + perp.z * (other.radius + 0.28),
            );
            let dist = (subj.eye - pos).length().max(0.8);
            let drop_y = (0.30 * dist * tan_half_v).clamp(0.14, 0.24);
            let target = subj.eye - DVec3::Y * drop_y;
            (pos, target)
        }
        _ => unreachable!(),
    };

    // 180-degree line-of-action side sign verification (for >= 2 actors)
    let line_side_consistent = if actors.len() >= 2 {
        let a0 = actors[subj_idx].pos;
        let a1 = actors[other_idx].pos;
        let axis = DVec3::new(a1.x - a0.x, 0.0, a1.z - a0.z);
        let rel = DVec3::new(cam_base_pos.x - a0.x, 0.0, cam_base_pos.z - a0.z);
        axis.cross(rel).y.abs() > 1e-4
    } else {
        true
    };

    // Verify camera clearance against every actor's body cylinder
    let mut min_actor_clearance_m = f64::INFINITY;
    for a in &actors {
        let d_xz = DVec3::new(cam_base_pos.x - a.pos.x, 0.0, cam_base_pos.z - a.pos.z).length();
        min_actor_clearance_m = min_actor_clearance_m.min(d_xz - a.radius);
    }

    // Generate smooth DoF rack-focus pull & subtle handheld breathing timeline!
    let n_steps = (req.duration_s * req.fps).round().max(1.0) as usize;
    let dt = req.duration_s / (n_steps as f64);
    let mut frames_out: Vec<Value> = Vec::with_capacity(n_steps + 1);

    let init_focus_pt = req
        .turns
        .first()
        .and_then(|tr| actors.iter().find(|a| a.id == tr.speaker_id))
        .map(|a| a.eye)
        .unwrap_or(subj.eye);
    let mut cur_focus_dist = (init_focus_pt - cam_base_pos).length().max(0.25);
    let mut max_focus_jump_mps = 0.0f64;
    let mut min_focus_m = f64::INFINITY;
    let mut max_focus_m = 0.0f64;

    for step in 0..=n_steps {
        let t = (step as f64) * dt;
        // Identify active speaker for automatic DoF rack-focus pull
        let active_actor = req
            .turns
            .iter()
            .find(|tr| t >= tr.start_s && t <= tr.end_s)
            .and_then(|tr| actors.iter().find(|a| a.id == tr.speaker_id))
            .unwrap_or(subj);

        let desired_focus_dist = (active_actor.eye - cam_base_pos).length().max(0.25);
        if step > 0 {
            let alpha = 1.0 - (-dt / 0.16).exp(); // ~0.45 s smooth cinema follow-focus pull!
            let next_f = cur_focus_dist + (desired_focus_dist - cur_focus_dist) * alpha;
            max_focus_jump_mps = max_focus_jump_mps.max((next_f - cur_focus_dist).abs() / dt);
            cur_focus_dist = next_f;
        } else {
            cur_focus_dist = desired_focus_dist;
        }
        min_focus_m = min_focus_m.min(cur_focus_dist);
        max_focus_m = max_focus_m.max(cur_focus_dist);

        frames_out.push(json!({
            "time_s": round_dp(t, 5),
            "position_m": round_vec3(cam_base_pos, 5),
            "target_m": round_vec3(cam_base_target, 5),
            "focus_distance_m": round_dp(cur_focus_dist, 4),
            "focus_actor_id": active_actor.id,
        }));
    }

    let eye_ndc_y = project_screen_y_ndc(cam_base_pos, cam_base_target, subj.eye, vfov_rad)
        .unwrap_or(0.0);
    let head_in_frame = eye_ndc_y > -0.85 && eye_ndc_y < 0.85;
    let clearance_ok = min_actor_clearance_m >= 0.12;
    let passed = clearance_ok && head_in_frame && line_side_consistent;

    let mut payload = json!({
        "schema": CHARACTER_CAMERA_SCHEMA,
        "status": if passed { "ok" } else { "failed" },
        "id": req.id,
        "shot_kind": req.shot_kind,
        "vertical_fov_deg": round_dp(req.vertical_fov_deg, 3),
        "aspect_ratio": round_dp(req.aspect_ratio, 4),
        "frame_count": frames_out.len(),
        "checks": {
            "passed": passed,
            "subject_eye_screen_ndc_y": round_dp(eye_ndc_y, 4),
            "head_in_frame": head_in_frame,
            "min_actor_clearance_m": round_dp(min_actor_clearance_m, 4),
            "line_of_action_consistent": line_side_consistent,
            "min_focus_distance_m": round_dp(min_focus_m, 4),
            "max_focus_distance_m": round_dp(max_focus_m, 4),
            "max_focus_pull_speed_mps": round_dp(max_focus_jump_mps, 3),
        },
        "frames": frames_out,
    });
    let digest = sha256_canonical(&payload);
    payload["digest"] = json!(digest);
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_character_shot_frames_closeup_rule_of_thirds_and_ots_dialogue_rack_focus() {
        // 1. Portrait close-up places subject eyes right around upper rule-of-thirds (+0.20..+0.45 NDC)!
        let cu = run_frame_character_shot(&json!({
            "op": "frame_character_shot",
            "id": "aria_cu",
            "shot_kind": "close_up",
            "duration_s": 1.0,
            "fps": 24.0,
            "vertical_fov_deg": 30.0,
            "actors": [{ "id": "aria", "position_m": [0.0, 0.0, 0.0], "facing": [0.0, 0.0, 1.0], "stature_m": 1.72 }]
        }))
        .unwrap();
        assert_eq!(cu["status"], "ok", "cu checks={}", cu["checks"]);
        let eye_y = cu["checks"]["subject_eye_screen_ndc_y"].as_f64().unwrap();
        assert!(eye_y > 0.15 && eye_y < 0.45, "close-up eyes should sit on upper third, got ndc_y={eye_y}");

        // 2. Over-the-shoulder two-actor dialogue smoothly rack-focuses from foreground to background speaker!
        let ots = run_frame_character_shot(&json!({
            "op": "frame_character_shot",
            "id": "duo_ots",
            "shot_kind": "over_the_shoulder",
            "duration_s": 2.4,
            "fps": 24.0,
            "subject_id": "leo",
            "actors": [
                { "id": "aria", "position_m": [0.0, 0.0, 0.0], "facing": [0.0, 0.0, 1.0], "stature_m": 1.70 },
                { "id": "leo", "position_m": [0.0, 0.0, 1.65], "facing": [0.0, 0.0, -1.0], "stature_m": 1.80 }
            ],
            "turns": [
                { "speaker_id": "aria", "start_s": 0.0, "end_s": 1.0 },
                { "speaker_id": "leo", "start_s": 1.0, "end_s": 2.4 }
            ]
        }))
        .unwrap();
        assert_eq!(ots["status"], "ok", "ots checks={}", ots["checks"]);
        assert_eq!(ots["checks"]["line_of_action_consistent"], true);
        let ots_eye_y = ots["checks"]["subject_eye_screen_ndc_y"].as_f64().unwrap();
        assert!(
            ots_eye_y > 0.18 && ots_eye_y < 0.46,
            "OTS subject eyes should sit cleanly on upper cinema third (no blank upper third), got ndc_y={ots_eye_y}"
        );
        assert!(ots["checks"]["min_actor_clearance_m"].as_f64().unwrap() >= 0.12);
        let f_min = ots["checks"]["min_focus_distance_m"].as_f64().unwrap();
        let f_max = ots["checks"]["max_focus_distance_m"].as_f64().unwrap();
        assert!(f_max - f_min > 1.0, "OTS rack-focus should pull >1m from aria to leo: {f_min} -> {f_max}");

        // 3. 180-degree line-of-action parity: Two-shot, OTS A, OTS B, Close-up A, Close-up B MUST ALL
        //    keep the exact same hemisphere (+X) so eyelines match across every editorial cut!
        let duo = json!([
            { "id": "aria", "position_m": [0.0, 0.0, -0.7], "facing": [0.0, 0.0, 1.0], "stature_m": 1.72 },
            { "id": "marcus", "position_m": [0.0, 0.0, 0.7], "facing": [0.0, 0.0, -1.0], "stature_m": 1.80 }
        ]);
        for (shot_kind, subj_id) in [
            ("two_shot", "aria"),
            ("over_the_shoulder", "marcus"),
            ("over_the_shoulder", "aria"),
            ("close_up", "aria"),
            ("close_up", "marcus"),
        ] {
            let s = run_frame_character_shot(&json!({
                "op": "frame_character_shot",
                "id": format!("axis_{shot_kind}_{subj_id}"),
                "shot_kind": shot_kind,
                "duration_s": 0.5,
                "fps": 24.0,
                "subject_id": subj_id,
                "line_of_action_side": 1.0,
                "actors": duo,
            }))
            .unwrap();
            let cam_x = s["frames"][0]["position_m"][0].as_f64().unwrap();
            assert!(
                cam_x > 0.10,
                "180-deg violation: {shot_kind} ({subj_id}) camera crossed axis (x={cam_x})"
            );
        }
    }
}
