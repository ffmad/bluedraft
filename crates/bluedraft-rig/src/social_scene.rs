//! Phase 4F Pure-Rust Multi-Actor Social Scene, Argyle-Cook Social Gaze & Turn-Taking Engine
//! (`op: "social_scene"`, schema `bluedraft.social-scene.v1`).
//!
//! Coordinates `2..=6` human characters conversing and interacting in one shared world SI scene:
//! - Enforces interpersonal proxemic collision clearance (`min_interpersonal_clearance_m >= 0.42 m`).
//! - Implements Argyle & Cook speaker/listener gaze psychology: speakers briefly avert gaze during
//!   clause formulation and return eye contact to the listener's exact 3D eye midpoint to yield the
//!   floor; listeners hold sustained binocular eye contact with VOR + empathetic backchannel cues.
//! - Compiles synchronized dialogue visemes, prosody, eye mechanics, and full-body posture across
//!   every actor on one unified world timeline.
//! Zero external dependencies beyond `glam` + `serde_json`.

use crate::crypto::sha256_canonical;
use crate::types::round_dp;
use glam::DVec3;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub const SOCIAL_SCENE_SCHEMA: &str = "bluedraft.social-scene.v1";
const MIN_INTERPERSONAL_CLEARANCE_M: f64 = 0.42;

#[derive(Debug, Clone, Deserialize)]
struct SceneActorInput {
    id: String,
    position_m: [f64; 3],
    #[serde(default)]
    facing_yaw_deg: f64,
    #[serde(default = "default_stature")]
    stature_m: f64,
    #[serde(default = "default_preset")]
    preset: String,
    #[serde(default = "default_posture")]
    posture: String,
    /// Social attitude shaping gaze aversion fraction: "warm" | "confident" | "shy" | "skeptical"
    #[serde(default = "default_attitude")]
    attitude: String,
}

fn default_stature() -> f64 {
    1.72
}
fn default_preset() -> String {
    "adult_average".to_string()
}
fn default_posture() -> String {
    "neutral".to_string()
}
fn default_attitude() -> String {
    "warm".to_string()
}

#[derive(Debug, Clone, Deserialize)]
struct DialogueTurnInput {
    speaker_id: String,
    listener_id: String,
    text: String,
    #[serde(default = "default_wpm")]
    wpm: f64,
    #[serde(default = "default_emotion")]
    emotion: String,
    #[serde(default = "default_listener_emotion")]
    listener_emotion: String,
    #[serde(default = "default_gap")]
    turn_gap_s: f64,
}

fn default_wpm() -> f64 {
    155.0
}
fn default_emotion() -> String {
    "warm_smile".to_string()
}
fn default_listener_emotion() -> String {
    "focused".to_string()
}
fn default_gap() -> f64 {
    0.22
}

#[derive(Debug, Clone, Deserialize)]
struct SocialSceneRequest {
    #[allow(dead_code)]
    #[serde(default)]
    op: Option<String>,
    #[serde(default = "default_scene_id")]
    id: String,
    #[serde(default = "default_fps")]
    fps: f64,
    #[serde(default = "default_seed")]
    seed: u64,
    actors: Vec<SceneActorInput>,
    turns: Vec<DialogueTurnInput>,
}

fn default_scene_id() -> String {
    "social_scene_01".to_string()
}
fn default_fps() -> f64 {
    48.0
}
fn default_seed() -> u64 {
    902_101
}

/// Approximate 3D eye midpoint of an actor standing at `position_m` with `stature_m` and `facing_yaw_deg`.
fn actor_eye_midpoint_world(a: &SceneActorInput) -> DVec3 {
    let yaw = a.facing_yaw_deg.to_radians();
    let fwd = DVec3::new(yaw.sin(), 0.0, yaw.cos());
    DVec3::new(a.position_m[0], a.position_m[1] + a.stature_m * 0.935, a.position_m[2])
        + fwd * (a.stature_m * 0.052)
}

/// Off-axis cognitive gaze-aversion world point (Argyle & Cook: speaker glances gently off-axis while
/// formulating an utterance, or slightly downward if shy!).
fn aversion_target_world(speaker: &SceneActorInput, listener_eye: DVec3, turn_idx: usize) -> DVec3 {
    let sp_eye = actor_eye_midpoint_world(speaker);
    let to_l = listener_eye - sp_eye;
    let dist = to_l.length().max(0.6);
    let dir = to_l / dist;
    let right = DVec3::Y.cross(dir).normalize_or(DVec3::X);
    let side = if (turn_idx % 2) == 0 { 1.0 } else { -1.0 };
    let (lat_deg, vert_deg): (f64, f64) = match speaker.attitude.as_str() {
        "shy" => (18.0 * side, -14.0),
        "confident" => (11.0 * side, 4.0),
        "skeptical" => (15.0 * side, 7.0),
        _ => (14.0 * side, 6.0),
    };
    let lat = lat_deg.to_radians().tan();
    let vert = vert_deg.to_radians().tan();
    sp_eye + (dir + right * lat + DVec3::Y * vert).normalize() * dist
}

pub fn run_social_scene(request: &Value) -> Result<Value, String> {
    let req: SocialSceneRequest = serde_json::from_value(request.clone())
        .map_err(|e| format!("invalid social_scene request: {e}"))?;
    if req.actors.len() < 2 || req.actors.len() > 6 {
        return Err("social_scene requires between 2 and 6 actors".into());
    }
    if req.turns.is_empty() {
        return Err("social_scene requires at least 1 dialogue turn".into());
    }
    if !req.fps.is_finite() || req.fps < 12.0 || req.fps > 120.0 {
        return Err("fps must be finite in [12, 120]".into());
    }

    let mut actor_by_id: BTreeMap<String, &SceneActorInput> = BTreeMap::new();
    for a in &req.actors {
        if actor_by_id.insert(a.id.clone(), a).is_some() {
            return Err(format!("duplicate actor id '{}'", a.id));
        }
    }

    // 1. Proxemic interpersonal clearance audit
    let mut min_clearance_m = f64::INFINITY;
    let mut clearance_violations: Vec<String> = Vec::new();
    for i in 0..req.actors.len() {
        for j in (i + 1)..req.actors.len() {
            let a = &req.actors[i];
            let b = &req.actors[j];
            let dx = a.position_m[0] - b.position_m[0];
            let dz = a.position_m[2] - b.position_m[2];
            let dist = dx.hypot(dz);
            min_clearance_m = min_clearance_m.min(dist);
            if dist < MIN_INTERPERSONAL_CLEARANCE_M {
                clearance_violations.push(format!(
                    "personal_space_collision:{}_{} ({:.3}m < {:.2}m)",
                    a.id, b.id, dist, MIN_INTERPERSONAL_CLEARANCE_M
                ));
            }
        }
    }

    // 2. Compile turn durations & per-actor Argyle-Cook gaze/viseme/emotion timelines!
    struct ScheduledTurn {
        idx: usize,
        speaker_id: String,
        listener_id: String,
        text: String,
        start_s: f64,
        end_s: f64,
        emotion: String,
        listener_emotion: String,
        visemes: Vec<Value>,
        accents: Vec<Value>,
    }

    let mut schedule: Vec<ScheduledTurn> = Vec::with_capacity(req.turns.len());
    let mut cursor = 0.0f64;

    for (ti, turn) in req.turns.iter().enumerate() {
        if !actor_by_id.contains_key(&turn.speaker_id) {
            return Err(format!("turn[{ti}] unknown speaker_id '{}'", turn.speaker_id));
        }
        if !actor_by_id.contains_key(&turn.listener_id) {
            return Err(format!("turn[{ti}] unknown listener_id '{}'", turn.listener_id));
        }
        if turn.speaker_id == turn.listener_id {
            return Err(format!("turn[{ti}] speaker_id and listener_id must differ"));
        }
        // Compile speech visemes & duration via `direct_dialogue`
        let dlg = crate::speech_prosody::run_direct_dialogue(&json!({
            "text": turn.text,
            "wpm": turn.wpm,
            "fps": req.fps,
            "emotion": turn.emotion,
        }))?;
        let dur = dlg["duration_s"].as_f64().unwrap_or(1.0);
        let start_s = cursor;
        let end_s = start_s + dur;

        let mut shifted_vis = Vec::new();
        if let Some(arr) = dlg["visemes"].as_array() {
            for v in arr {
                shifted_vis.push(json!({
                    "viseme": v["viseme"],
                    "start_s": round_dp(start_s + v["start_s"].as_f64().unwrap_or(0.0), 4),
                    "end_s": round_dp(start_s + v["end_s"].as_f64().unwrap_or(0.0), 4),
                    "strength": v["strength"],
                }));
            }
        }
        let mut shifted_acc = Vec::new();
        if let Some(arr) = dlg["prosody_accents"].as_array() {
            for a in arr {
                shifted_acc.push(json!({
                    "kind": a["kind"],
                    "start_s": round_dp(start_s + a["start_s"].as_f64().unwrap_or(0.0), 4),
                    "end_s": round_dp(start_s + a["end_s"].as_f64().unwrap_or(0.0), 4),
                    "strength": a["strength"],
                }));
            }
        }

        let turn_text = turn.text.clone();
        schedule.push(ScheduledTurn {
            idx: ti,
            speaker_id: turn.speaker_id.clone(),
            listener_id: turn.listener_id.clone(),
            text: turn_text,
            start_s,
            end_s,
            emotion: turn.emotion.clone(),
            listener_emotion: turn.listener_emotion.clone(),
            visemes: shifted_vis,
            accents: shifted_acc,
        });
        cursor = end_s + turn.turn_gap_s.clamp(0.05, 2.0);
    }
    let total_duration_s = cursor.max(0.5);

    // 3. Generate per-actor synchronized face + gaze + body performances
    let mut actors_out: Vec<Value> = Vec::with_capacity(req.actors.len());
    let mut all_actors_passed = true;
    let mut mutual_contact_time_s = 0.0f64;

    for (ai, actor) in req.actors.iter().enumerate() {
        let mut face_beats: Vec<Value> = Vec::new();
        let mut actor_visemes: Vec<Value> = Vec::new();
        let mut body_beats: Vec<Value> = Vec::new();

        // Actor head world pose (facing along actor.facing_yaw_deg)
        let yaw_rad = actor.facing_yaw_deg.to_radians();
        let head_q = glam::DQuat::from_rotation_y(yaw_rad);
        let head_pos = DVec3::new(
            actor.position_m[0],
            actor.position_m[1] + actor.stature_m * 0.89,
            actor.position_m[2],
        );

        let mut last_end = 0.0f64;
        for st in &schedule {
            let gap_before = st.start_s - last_end;
            if gap_before > 0.02 {
                body_beats.push(json!({
                    "id": format!("listen_gap_{}", st.idx),
                    "kind": "idle_breathe",
                    "duration_s": round_dp(gap_before, 4),
                    "posture": actor.posture,
                }));
            }
            let turn_dur = st.end_s - st.start_s;
            if st.speaker_id == actor.id {
                let listener = actor_by_id[&st.listener_id];
                let l_eye = actor_eye_midpoint_world(listener);
                let avert = aversion_target_world(actor, l_eye, st.idx);
                // Argyle & Cook: first ~32% formulation gaze aversion, remaining ~68% direct eye contact!
                let avert_frac = match actor.attitude.as_str() {
                    "shy" => 0.55,
                    "confident" => 0.22,
                    _ => 0.32,
                };
                let split_t = st.start_s + turn_dur * avert_frac;
                face_beats.push(json!({
                    "id": format!("speak_avert_{}", st.idx),
                    "start_s": round_dp(st.start_s, 4),
                    "end_s": round_dp(split_t, 4),
                    "emotion": st.emotion,
                    "intensity": 0.65,
                    "gaze_world_m": [avert.x, avert.y, avert.z],
                }));
                face_beats.push(json!({
                    "id": format!("speak_contact_{}", st.idx),
                    "start_s": round_dp(split_t, 4),
                    "end_s": round_dp(st.end_s, 4),
                    "emotion": st.emotion,
                    "intensity": 0.78,
                    "gaze_world_m": [l_eye.x, l_eye.y, l_eye.z],
                }));
                mutual_contact_time_s += st.end_s - split_t;

                // Attach prosody accents & speech visemes
                for (acci, acc) in st.accents.iter().enumerate() {
                    if acc["kind"] == "question_lift" {
                        face_beats.push(json!({
                            "id": format!("q_lift_{}_{}", st.idx, acci),
                            "start_s": acc["start_s"],
                            "end_s": acc["end_s"],
                            "channel_overrides": { "browInnerUp": 0.52, "browOuterUpLeft": 0.48, "browOuterUpRight": 0.48 },
                        }));
                    }
                }
                actor_visemes.extend(st.visemes.clone());
                body_beats.push(json!({
                    "id": format!("speak_body_{}", st.idx),
                    "kind": "gesture_explain",
                    "duration_s": round_dp(turn_dur, 4),
                    "posture": actor.posture,
                    "intensity": 0.80,
                }));
            } else {
                // Listener maintains warm sustained eye contact on the active speaker's exact 3D eye midpoint!
                let speaker = actor_by_id[&st.speaker_id];
                let s_eye = actor_eye_midpoint_world(speaker);
                face_beats.push(json!({
                    "id": format!("listen_contact_{}", st.idx),
                    "start_s": round_dp(st.start_s, 4),
                    "end_s": round_dp(st.end_s, 4),
                    "emotion": st.listener_emotion,
                    "intensity": 0.60,
                    "gaze_world_m": [s_eye.x, s_eye.y, s_eye.z],
                }));
                // Backchannel empathetic micro-smile & brow acknowledgment near end of speaker's turn
                if turn_dur > 0.6 {
                    face_beats.push(json!({
                        "id": format!("backchannel_{}", st.idx),
                        "start_s": round_dp(st.end_s - 0.35, 4),
                        "end_s": round_dp(st.end_s, 4),
                        "emotion": "warm_smile",
                        "intensity": 0.45,
                    }));
                }
                body_beats.push(json!({
                    "id": format!("listen_body_{}", st.idx),
                    "kind": if turn_dur > 0.9 { "listen_nod" } else { "idle_breathe" },
                    "duration_s": round_dp(turn_dur, 4),
                    "posture": actor.posture,
                }));
            }
            last_end = st.end_s;
        }
        if total_duration_s - last_end > 0.02 {
            body_beats.push(json!({
                "id": "tail_breathe",
                "kind": "idle_breathe",
                "duration_s": round_dp(total_duration_s - last_end, 4),
                "posture": actor.posture,
            }));
        }

        let face_res = crate::face_expr::run_face_perform(&json!({
            "op": "face_perform",
            "duration_s": total_duration_s,
            "fps": req.fps,
            "seed": req.seed + (ai as u64) * 97,
            "rig": {
                "id": format!("{}_head", actor.id),
                "left_eye": { "center_local_m": [-0.032, 0.04, 0.085], "radius_m": 0.012 },
                "right_eye": { "center_local_m": [0.032, 0.04, 0.085], "radius_m": 0.012 },
                "has_lids": true,
                "has_brows": true,
                "has_mouth": true,
                "has_glints": true,
            },
            "head_poses": [{
                "time_s": 0.0,
                "position_m": [head_pos.x, head_pos.y, head_pos.z],
                "rotation_xyzw": [head_q.x, head_q.y, head_q.z, head_q.w],
            }],
            "beats": face_beats,
            "visemes": actor_visemes,
        }))?;

        let body_res = crate::human_body::run_human_perform(&json!({
            "op": "human_perform",
            "id": actor.id,
            "fps": req.fps,
            "body": { "stature_m": actor.stature_m, "preset": actor.preset },
            "beats": body_beats,
        }))?;

        let f_ok = face_res["checks"]["passed"].as_bool() == Some(true);
        let b_ok = body_res["checks"]["passed"].as_bool() == Some(true);
        if !f_ok || !b_ok {
            all_actors_passed = false;
        }

        actors_out.push(json!({
            "id": actor.id,
            "position_m": actor.position_m,
            "facing_yaw_deg": actor.facing_yaw_deg,
            "stature_m": actor.stature_m,
            "preset": actor.preset,
            "eye_midpoint_world_m": [
                round_dp(actor_eye_midpoint_world(actor).x, 4),
                round_dp(actor_eye_midpoint_world(actor).y, 4),
                round_dp(actor_eye_midpoint_world(actor).z, 4),
            ],
            "body_beats": body_beats,
            "face_beats": face_beats,
            "visemes": actor_visemes,
            "face_checks": face_res["checks"],
            "body_checks": body_res["checks"],
            "face_digest": face_res["digest"],
            "body_digest": body_res["digest"],
            "face_frame_count": face_res["frame_count"],
            "body_frame_count": body_res["frame_count"],
        }));
    }

    let mutual_frac = (mutual_contact_time_s / total_duration_s).clamp(0.0, 1.0);
    let passed = all_actors_passed && clearance_violations.is_empty();

    let schedule_out: Vec<Value> = schedule
        .iter()
        .map(|st| {
            json!({
                "speaker_id": st.speaker_id,
                "listener_id": st.listener_id,
                "text": st.text,
                "start_s": round_dp(st.start_s, 4),
                "end_s": round_dp(st.end_s, 4),
                "emotion": st.emotion,
            })
        })
        .collect();

    let mut payload = json!({
        "schema": SOCIAL_SCENE_SCHEMA,
        "status": if passed { "ok" } else { "failed" },
        "id": req.id,
        "duration_s": round_dp(total_duration_s, 4),
        "fps": round_dp(req.fps, 3),
        "turn_count": schedule.len(),
        "schedule": schedule_out,
        "checks": {
            "passed": passed,
            "all_actors_passed": all_actors_passed,
            "min_interpersonal_clearance_m": round_dp(min_clearance_m, 4),
            "clearance_violations": clearance_violations,
            "mutual_eye_contact_fraction": round_dp(mutual_frac, 4),
        },
        "actors": actors_out,
    });
    let digest = sha256_canonical(&payload);
    payload["digest"] = json!(digest);
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn social_scene_coordinates_two_person_dialogue_with_argyle_cook_gaze_and_rejects_overlap() {
        let req = json!({
            "op": "social_scene",
            "id": "studio_chat",
            "fps": 30.0,
            "actors": [
                { "id": "aria", "position_m": [0.0, 0.0, 0.0], "facing_yaw_deg": 0.0, "stature_m": 1.72, "attitude": "confident" },
                { "id": "liam", "position_m": [0.0, 0.0, 1.35], "facing_yaw_deg": 180.0, "stature_m": 1.80, "attitude": "shy" }
            ],
            "turns": [
                { "speaker_id": "aria", "listener_id": "liam", "text": "Did you check the new sketch?", "emotion": "warm_smile", "listener_emotion": "focused" },
                { "speaker_id": "liam", "listener_id": "aria", "text": "Yes, the bore fits cleanly!", "emotion": "warm_smile", "listener_emotion": "warm_smile" }
            ]
        });
        let res = run_social_scene(&req).expect("social_scene must succeed");
        assert_eq!(res["status"], "ok", "checks={}", res["checks"]);
        assert_eq!(res["checks"]["passed"], true);
        assert!(res["checks"]["min_interpersonal_clearance_m"].as_f64().unwrap() > 1.30);
        // Argyle-Cook gaze aversion produces realistic ~40%-75% mutual eye contact (neither 0% nor creepy 100%!)
        let mc = res["checks"]["mutual_eye_contact_fraction"].as_f64().unwrap();
        assert!(mc > 0.30 && mc < 0.85, "mutual eye contact fraction out of physiological band: {mc}");
        // Both actors execute saccades during gaze aversion <-> eye contact transitions!
        let actors = res["actors"].as_array().unwrap();
        assert!(actors[0]["face_checks"]["saccade_count"].as_u64().unwrap() >= 1);
        assert!(actors[1]["face_checks"]["saccade_count"].as_u64().unwrap() >= 1);

        // Personal-space collision check: actors 0.20 m apart MUST fail clearance check!
        let mut crowded = req.clone();
        crowded["actors"][1]["position_m"] = json!([0.0, 0.0, 0.20]);
        let bad = run_social_scene(&crowded).unwrap();
        assert_eq!(bad["status"], "failed");
        assert_eq!(bad["checks"]["passed"], false);
        assert!(!bad["checks"]["clearance_violations"].as_array().unwrap().is_empty());
    }
}
