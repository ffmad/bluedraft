//! `bluedraft-rig`: Canonical pure-Rust structural-kinematic rig IR, capability & beat
//! performance compiler (5.0/5.1), tentative rig inference & deforming triangle surface pins (5.2),
//! camera-first pure-Rust constrained video motion observation (5.3), and authored pre-cut rigid
//! link load & failure evaluation (6.1).
//!
//! All coordinates use SI metres, seconds, right-handed +Y up, declared facing (default glTF +Z),
//! and absolute LOCAL glTF node frames (`translation`, unit `rotation`, `scale`).

pub mod auto_rig;
pub mod breakable;
pub mod character_camera;
pub mod crypto;
pub mod discover;
pub mod face_expr;
pub mod human_body;
pub mod human_glb;
pub mod human_hands;
pub mod infer;
pub mod loads;
pub mod observe;
mod organic_anatomy;
pub mod organic_perform;
pub mod organic_rig;
pub mod perform;
pub mod pins;
pub mod secondary_chain;
pub mod skin_fold;
pub mod social_scene;
pub mod speech_prosody;
pub mod types;

use serde_json::Value;

/// Primary entry point required by `bd-motion-1220` CONTRACT.md.
/// Handles `op: "perform"` (default if `op` is omitted) and routes extension ops cleanly.
pub fn perform(request: &Value) -> Result<Value, String> {
    dispatch(request)
}

/// Unified op dispatcher across all Wave 5.0–6.1 operations.
pub fn dispatch(request: &Value) -> Result<Value, String> {
    let op = request
        .get("op")
        .and_then(|v| v.as_str())
        .unwrap_or("perform");
    match op {
        "perform" => perform::run_perform(request),
        "auto_rig" => auto_rig::run_auto_rig(request),
        "organic_rig" => organic_rig::run_organic_rig(request),
        "organic_perform" => organic_perform::run_organic_perform(request),
        "infer_rig" => infer::run_infer_rig(request),
        "bind_surface_pins" => pins::run_bind_surface_pins(request),
        "eval_surface_pins" => pins::run_eval_surface_pins(request),
        "observe_video_motion" => observe::run_observe_video_motion(request),
        "evaluate_loads" => loads::run_evaluate_loads(request),
        "breakable_prop" => breakable::run_breakable_prop(request),
        "audit_skin_fold" => skin_fold::run_audit_skin_fold(request),
        "face_perform" => face_expr::run_face_perform(request),
        "audit_human_proportions" => human_body::run_audit_human_proportions(request),
        "human_perform" => human_body::run_human_perform(request),
        "hand_perform" => human_hands::run_hand_perform(request),
        "direct_dialogue" => speech_prosody::run_direct_dialogue(request),
        "social_scene" => social_scene::run_social_scene(request),
        "export_human_glb" => human_glb::run_export_human_glb(request),
        "simulate_secondary_chain" => secondary_chain::run_simulate_secondary_chain(request),
        "frame_character_shot" => character_camera::run_frame_character_shot(request),
        other => Err(format!("unsupported bluedraft-rig op '{other}'")),
    }
}

pub fn auto_rig(request: &Value) -> Result<Value, String> {
    auto_rig::run_auto_rig(request)
}

pub fn organic_rig(request: &Value) -> Result<Value, String> {
    organic_rig::run_organic_rig(request)
}

pub fn organic_perform(request: &Value) -> Result<Value, String> {
    organic_perform::run_organic_perform(request)
}

pub fn infer_rig(request: &Value) -> Result<Value, String> {
    infer::run_infer_rig(request)
}

pub fn bind_surface_pins(request: &Value) -> Result<Value, String> {
    pins::run_bind_surface_pins(request)
}

pub fn eval_surface_pins(request: &Value) -> Result<Value, String> {
    pins::run_eval_surface_pins(request)
}

pub fn observe_video_motion(request: &Value) -> Result<Value, String> {
    observe::run_observe_video_motion(request)
}

pub fn evaluate_loads(request: &Value) -> Result<Value, String> {
    loads::run_evaluate_loads(request)
}

pub fn breakable_prop(request: &Value) -> Result<Value, String> {
    breakable::run_breakable_prop(request)
}

pub fn audit_skin_fold(request: &Value) -> Result<Value, String> {
    skin_fold::run_audit_skin_fold(request)
}

pub fn face_perform(request: &Value) -> Result<Value, String> {
    face_expr::run_face_perform(request)
}

pub fn audit_human_proportions(request: &Value) -> Result<Value, String> {
    human_body::run_audit_human_proportions(request)
}

pub fn human_perform(request: &Value) -> Result<Value, String> {
    human_body::run_human_perform(request)
}

pub fn hand_perform(request: &Value) -> Result<Value, String> {
    human_hands::run_hand_perform(request)
}

pub fn direct_dialogue(request: &Value) -> Result<Value, String> {
    speech_prosody::run_direct_dialogue(request)
}

pub fn social_scene(request: &Value) -> Result<Value, String> {
    social_scene::run_social_scene(request)
}

pub fn export_human_glb(request: &Value) -> Result<Value, String> {
    human_glb::run_export_human_glb(request)
}

pub fn export_human_glb_bytes(request: &Value) -> Result<(Vec<u8>, Value), String> {
    human_glb::export_human_glb_bytes(request)
}

pub fn simulate_secondary_chain(request: &Value) -> Result<Value, String> {
    secondary_chain::run_simulate_secondary_chain(request)
}

pub fn frame_character_shot(request: &Value) -> Result<Value, String> {
    character_camera::run_frame_character_shot(request)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;
    use serde_json::json;

    fn make_rover_req() -> Value {
        json!({
            "op": "perform",
            "duration_s": 3.0,
            "fps": 30,
            "sample_times": [1.10],
            "authority": { "source_digest": "1".repeat(64), "seed": 42 },
            "rig": {
                "id": "rover_01",
                "facing": [0.0, 0.0, 1.0],
                "ground_y": 0.0,
                "nodes": [
                    { "id": "root", "parent": null, "translation": [0.0, 0.25, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1] },
                    { "id": "chassis", "parent": "root", "translation": [0.0, 0.05, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1] },
                    { "id": "w_fl", "parent": "chassis", "translation": [-0.28, -0.15, 0.22], "rotation": [0,0,0,1], "scale": [1,1,1], "joint": { "kind": "spin", "axis": [1,0,0], "radius_m": 0.15 } },
                    { "id": "w_fr", "parent": "chassis", "translation": [0.28, -0.15, 0.22], "rotation": [0,0,0,1], "scale": [1,1,1], "joint": { "kind": "spin", "axis": [1,0,0], "radius_m": 0.15 } },
                    { "id": "w_rl", "parent": "chassis", "translation": [-0.28, -0.15, -0.22], "rotation": [0,0,0,1], "scale": [1,1,1], "joint": { "kind": "spin", "axis": [1,0,0], "radius_m": 0.15 } },
                    { "id": "w_rr", "parent": "chassis", "translation": [0.28, -0.15, -0.22], "rotation": [0,0,0,1], "scale": [1,1,1], "joint": { "kind": "spin", "axis": [1,0,0], "radius_m": 0.15 } },
                    { "id": "gaze_head", "parent": "chassis", "translation": [0.0, 0.22, 0.18], "rotation": [0,0,0,1], "scale": [1,1,1], "joint": { "kind": "hinge", "axis": [1,0,0], "range_deg": [-35, 55] }, "role": "gaze" }
                ]
            },
            "beats": [
                { "id": "b1", "kind": "approach", "start_s": 0.0, "end_s": 1.1, "target": [0.0, 0.0, 1.4] },
                { "id": "b2", "kind": "pause_notice", "start_s": 1.1, "end_s": 1.7, "target": [0.0, 0.0, 1.8] },
                { "id": "b3", "kind": "hesitate_recoil", "start_s": 1.7, "end_s": 2.1, "target": [0.0, 0.0, 1.8] },
                { "id": "b4", "kind": "retreat", "start_s": 2.1, "end_s": 3.0, "distance_m": 0.55 }
            ]
        })
    }

    #[test]
    fn rover_perform_produces_two_distinct_takes_with_wheel_roll_gaze_and_exact_1_10s_sample() {
        let res = perform(&make_rover_req()).unwrap();
        assert_eq!(res["status"], "ok");
        assert_eq!(res["discovered_capabilities"]["locomotion_mode"], "wheeled");
        let takes = res["takes"].as_array().unwrap();
        assert_eq!(takes.len(), 2);
        assert_ne!(takes[0]["take_digest"], takes[1]["take_digest"]);
        for t in takes {
            assert_eq!(t["checks"]["passed"], true, "checks failed: {}", t["checks"]);
            assert_eq!(t["checks"]["quat_flips"], 0);
            assert!(t["checks"]["max_wheel_arc_err_frac"].as_f64().unwrap() <= 0.02);
            // Verify exact 1.10 s timestamp present in emitted track times
            let times = t["tracks"][0]["times"].as_array().unwrap();
            assert!(times.iter().any(|v| (v.as_f64().unwrap() - 1.10).abs() < 1e-6));
        }
    }

    #[test]
    fn interval_lock_and_moving_parent_world_lock_survive_edit() {
        let req1 = make_rover_req();
        let res1 = perform(&req1).unwrap();
        let prev_take = res1["takes"][0].clone();

        // Edit beat 4 (faster/longer retreat) while locking [0.0, 1.1] interval!
        let mut req2 = make_rover_req();
        req2["beats"][3]["distance_m"] = json!(0.95);
        req2["locks"] = json!([{ "kind": "time_interval", "start_s": 0.0, "end_s": 1.1 }]);
        req2["previous_take"] = json!({ "tracks": prev_take["tracks"] });

        let res2 = perform(&req2).unwrap();
        assert_eq!(res2["status"], "ok");
        let t2 = &res2["takes"][0];
        assert_eq!(t2["lock_report"]["passed"], true);
        assert!(t2["lock_report"]["interval_max_delta"].as_f64().unwrap() <= 1e-6);

        // Moving parent world_contact lock on a pinned node must hold within 0.1 mm!
        let mut req3 = json!({
            "op": "perform",
            "duration_s": 1.5,
            "fps": 24,
            "parent_motion": [
                { "time_s": 0.0, "translation": [0.0, 0.0, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1] },
                { "time_s": 1.5, "translation": [0.6, 0.0, -0.2], "rotation": [0,0,0,1], "scale": [1,1,1] }
            ],
            "rig": {
                "nodes": [
                    { "id": "anchor_prop", "parent": null, "translation": [0.2, 0.0, 0.3], "rotation": [0,0,0,1], "scale": [1,1,1] }
                ]
            },
            "beats": [{ "kind": "hold", "start_s": 0.0, "end_s": 1.5 }],
            "locks": [{ "kind": "world_contact", "node": "anchor_prop", "target_world": [0.2, 0.0, 0.3], "start_s": 0.0, "end_s": 1.5 }]
        });
        let res3 = perform(&req3).unwrap();
        assert_eq!(res3["status"], "ok");
        assert_eq!(res3["takes"][0]["lock_report"]["passed"], true);
        assert!(res3["takes"][0]["lock_report"]["max_pos_drift_m"].as_f64().unwrap() <= 0.0001);
        let _ = &mut req3;
    }

    #[test]
    fn mechanical_slide_and_hinge_interlock_holds_until_gate_clears() {
        let req = json!({
            "op": "perform",
            "duration_s": 2.0,
            "fps": 30,
            "rig": {
                "id": "deploy_sat",
                "nodes": [
                    { "id": "bus", "parent": null, "translation": [0,0.5,0], "rotation": [0,0,0,1], "scale": [1,1,1] },
                    { "id": "boom_slide", "parent": "bus", "translation": [0,0,0.2], "rotation": [0,0,0,1], "scale": [1,1,1], "joint": { "kind": "slide", "axis": [0,0,1], "range_m": [0.0, 0.25], "rest": 0.0 } },
                    { "id": "wing_hinge", "parent": "boom_slide", "translation": [0.1,0,0.1], "rotation": [0,0,0,1], "scale": [1,1,1], "joint": { "kind": "hinge", "axis": [0,1,0], "range_deg": [0.0, 90.0], "rest": 0.0, "gate_node": "boom_slide", "gate_min": 0.15 } }
                ]
            },
            "beats": [
                { "kind": "deploy", "start_s": 0.0, "end_s": 2.0, "joint_targets": { "boom_slide": 0.25, "wing_hinge": 90.0 } }
            ]
        });
        let res = perform(&req).unwrap();
        assert_eq!(res["status"], "ok");
        let take = &res["takes"][0];
        assert_eq!(take["checks"]["passed"], true);
        let wing_rot = take["tracks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["node"] == "wing_hinge" && t["path"] == "rotation")
            .unwrap();
        // Early frame (t ~ 0.3s, before boom clears 0.15m) must hold wing at rest [0,0,0,1]!
        let early_q = &wing_rot["values"][6];
        assert!((early_q[3].as_f64().unwrap().abs() - 1.0).abs() < 1e-4);
        // Final frame must have deployed to ~90 deg (w ~ cos(45 deg) = 0.7071)
        let last_q = wing_rot["values"].as_array().unwrap().last().unwrap();
        assert!((last_q[3].as_f64().unwrap().abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.03);
    }

    #[test]
    fn ambiguous_rigid_box_abstains_cleanly_on_locomotion() {
        let req = json!({
            "op": "perform",
            "duration_s": 2.0,
            "fps": 24,
            "rig": {
                "nodes": [
                    { "id": "block_0", "parent": null, "translation": [0,0.2,0], "rotation": [0,0,0,1], "scale": [1,1,1] }
                ]
            },
            "beats": [{ "kind": "approach", "start_s": 0.0, "end_s": 2.0, "distance_m": 1.0 }]
        });
        let res = perform(&req).unwrap();
        assert_eq!(res["status"], "abstained");
        assert_eq!(res["takes"].as_array().unwrap().len(), 0);
        assert!(res["declined_reasons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "no_locomotion_capability"));
    }

    /// Reserved held-out unseen transfer case (PLAN.md 5.1 / CONTRACT.md):
    /// Asymmetric 6-legged walker with strictly opaque IDs (`n0..n21`), oblique local joint axes,
    /// and a rear elevated secondary counterweight mast — zero tuning or name heuristics!
    #[test]
    fn heldout_opaque_asymmetric_six_legged_walker_with_oblique_axes_performs_cleanly() {
        let mut nodes = vec![json!({
            "id": "n0",
            "parent": null,
            "translation": [0.0, 0.34, 0.0],
            "rotation": [0, 0, 0, 1],
            "scale": [1, 1, 1],
            "mass_kg": 4.5
        })];

        // 6 asymmetric ground-reaching 3-link legs with oblique axes!
        let leg_specs: [(f64, f64, [f64; 3]); 6] = [
            (-0.18, 0.24, [0.15, 0.96, 0.23]),
            (0.21, 0.20, [-0.18, 0.95, 0.25]),
            (-0.22, -0.02, [0.10, 0.98, -0.17]),
            (0.20, -0.05, [-0.12, 0.97, 0.21]),
            (-0.19, -0.25, [0.20, 0.95, -0.24]),
            (0.23, -0.22, [-0.15, 0.96, -0.23]),
        ];
        let mut id_counter = 1usize;
        for (lx, lz, yaw_ax) in leg_specs {
            let side = if lx < 0.0 { -1.0 } else { 1.0 };
            let a_id = format!("n{id_counter}");
            id_counter += 1;
            let b_id = format!("n{id_counter}");
            id_counter += 1;
            let c_id = format!("n{id_counter}");
            id_counter += 1;
            // Oblique pitch axis tilted slightly in XZ
            let pitch_ax = DVec3::new(0.18 * side, 0.12, 0.97).normalize().to_array();
            nodes.push(json!({
                "id": a_id,
                "parent": "n0",
                "translation": [lx, -0.02, lz],
                "rotation": [0,0,0,1],
                "scale": [1,1,1],
                "joint": { "kind": "hinge", "axis": yaw_ax, "range_deg": [-55, 55] }
            }));
            nodes.push(json!({
                "id": b_id,
                "parent": a_id,
                "translation": [0.12 * side, -0.04, 0.0],
                "rotation": [0,0,0,1],
                "scale": [1,1,1],
                "joint": { "kind": "hinge", "axis": pitch_ax, "range_deg": [-70, 70] }
            }));
            nodes.push(json!({
                "id": c_id,
                "parent": b_id,
                "translation": [0.06 * side, -0.14, 0.0],
                "rotation": [0,0,0,1],
                "scale": [1,1,1],
                "tail_local": [0.0, -0.14, 0.0],
                "joint": { "kind": "hinge", "axis": pitch_ax, "range_deg": [-75, 75] }
            }));
        }
        // Elevated rear passive secondary counterweight/antenna chain (n19 -> n20)
        nodes.push(json!({
            "id": "n19",
            "parent": "n0",
            "translation": [0.0, 0.08, -0.26],
            "rotation": [0,0,0,1],
            "scale": [1,1,1],
            "tail_local": [0.0, 0.14, -0.10]
        }));
        nodes.push(json!({
            "id": "n20",
            "parent": "n19",
            "translation": [0.0, 0.14, -0.10],
            "rotation": [0,0,0,1],
            "scale": [1,1,1],
            "tail_local": [0.0, 0.12, -0.08]
        }));

        let req = json!({
            "op": "perform",
            "duration_s": 3.0,
            "fps": 30,
            "rig": { "id": "opaque_hexapod", "facing": [0,0,1], "ground_y": 0.0, "nodes": nodes },
            "beats": [
                { "kind": "approach", "start_s": 0.0, "end_s": 1.2, "target": [0.0, 0.0, 1.0] },
                { "kind": "pause_notice", "start_s": 1.2, "end_s": 1.8, "target": [0.0, 0.0, 1.3] },
                { "kind": "hesitate_recoil", "start_s": 1.8, "end_s": 2.2, "target": [0.0, 0.0, 1.3] },
                { "kind": "retreat", "start_s": 2.2, "end_s": 3.0, "distance_m": 0.35 }
            ]
        });

        let res = perform(&req).unwrap();
        assert_eq!(res["status"], "ok", "hexapod should perform, got: {}", res);
        assert_eq!(res["discovered_capabilities"]["locomotion_mode"], "legged");
        assert_eq!(res["discovered_capabilities"]["support_chains"].as_array().unwrap().len(), 6);
        assert_eq!(res["discovered_capabilities"]["secondary_chains"].as_array().unwrap().len(), 1);
        for t in res["takes"].as_array().unwrap() {
            assert_eq!(t["checks"]["passed"], true, "hexapod {} checks: {} contacts: {}", t["id"], t["checks"], t["contacts"]);
            assert!(t["checks"]["max_stance_slip_mps"].as_f64().unwrap() <= 0.015);
            assert!(t["checks"]["com_tip_margin_m"].as_f64().unwrap() > 0.0);
            assert_eq!(t["checks"]["quat_flips"], 0);
        }
    }

    #[test]
    fn surface_pins_follow_deforming_strap_swing_and_invalidate_on_remesh() {
        let verts0 = vec![
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.1, 0.3, 0.0],
            [0.0, 0.3, 0.0],
        ];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        let rev1 = "a".repeat(64);
        let bind_res = bind_surface_pins(&json!({
            "mesh_revision": rev1,
            "vertices": verts0,
            "triangles": tris,
            "pins": [{
                "id": "badge_01",
                "world_pos": [0.05, 0.15, 0.01],
                "world_rot": [0,0,0,1],
                "swing_length_m": 0.06,
                "swing_damping": 0.2
            }]
        }))
        .unwrap();

        // Flex strap forward + rotate through vertical normal
        let verts1 = vec![
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.1, 0.28, 0.12],
            [0.0, 0.28, 0.12],
        ];
        let eval_ok = eval_surface_pins(&json!({
            "mesh_revision": rev1,
            "binding": bind_res,
            "triangles": tris,
            "frames": [
                { "time_s": 0.0, "vertices": verts0 },
                { "time_s": 0.1, "vertices": verts1 }
            ]
        }))
        .unwrap();
        assert_eq!(eval_ok["status"], "ok");
        assert_eq!(eval_ok["tracks"].as_array().unwrap().len(), 2);

        // Remesh / revision bump must explicitly invalidate!
        let eval_stale = eval_surface_pins(&json!({
            "mesh_revision": "b".repeat(64),
            "binding": bind_res,
            "triangles": tris,
            "frames": [{ "time_s": 0.0, "vertices": verts0 }]
        }))
        .unwrap();
        assert_eq!(eval_stale["status"], "invalidated");
        assert_eq!(eval_stale["invalidation_reason"], "mesh_revision_mismatch");
    }

    #[test]
    fn video_observation_pure_pan_invents_no_joint_and_fits_known_swing() {
        // 1. Pure camera pan -> rotation_consistent, zero joints invented!
        let mut bg = Vec::new();
        for k in 0..12 {
            let u = 80.0 + (k as f64) * 40.0;
            let v = 90.0 + ((k % 3) as f64) * 70.0;
            // Small pure yaw shifts pixels ~uniformly in +u
            bg.push(json!({ "track_id": k, "obs": [[0.0, u, v], [1.0, u + 22.0, v]] }));
        }
        let pan_res = observe_video_motion(&json!({
            "intrinsics": { "width": 640, "height": 360, "fov_deg": 58.0 },
            "background_tracks": bg,
            "subject_tracks": [{ "part_id": "wall_lamp", "joint_id": "invented_hinge", "obs": [[0.0, 300.0, 180.0], [1.0, 322.0, 180.0]] }]
        }))
        .unwrap();
        assert_eq!(pan_res["status"], "abstained");
        assert_eq!(pan_res["camera_motion"]["class"], "rotation_consistent");
        assert_eq!(pan_res["withheld_axes"][0]["reason"], "pure_pan_no_joint_invented");

        // 2. Known hanging hinge oscillating with period 1.2 s -> fitted accurately!
        let mut obs = Vec::new();
        for i in 0..36 {
            let t = (i as f64) * 0.1;
            let x = 320.0 + 48.0 * (-0.10 * t).exp() * (2.0 * std::f64::consts::PI * t / 1.2).sin();
            obs.push(json!([t, x, 200.0]));
        }
        let swing_res = observe_video_motion(&json!({
            "intrinsics": { "width": 640, "height": 360, "fov_deg": 58.0 },
            "rig": {
                "nodes": [
                    { "id": "frame", "parent": null, "translation": [0,1,0], "rotation": [0,0,0,1], "scale": [1,1,1] },
                    { "id": "pend", "parent": "frame", "translation": [0,-0.3,0], "rotation": [0,0,0,1], "scale": [1,1,1], "joint": { "kind": "hinge", "axis": [0,0,1], "range_deg": [-45,45] } }
                ]
            },
            "subject_tracks": [{ "part_id": "pend", "joint_id": "pend", "obs": obs }]
        }))
        .unwrap();
        assert_eq!(swing_res["status"], "ok");
        let p_fit = swing_res["fitted_axes"][0]["period_s"].as_f64().unwrap();
        assert!((p_fit - 1.2).abs() < 0.08, "expected period ~1.2s, got {p_fit}");
    }

    #[test]
    fn evaluate_loads_distinguishes_hold_overload_deliberate_break_and_unknowns() {
        // Suspended hanger: anchor `base` above at y = 0.60, dynamic `mast` suspended below at y = 0.30,
        // bond anchor at y = 0.55 => explicit anchor->free normal is [0, -1, 0], so downward force is TRUE TENSION!
        let base_req = |load_y: f64, prov: &str, deliberate: Option<f64>| {
            json!({
                "op": "evaluate_loads",
                "source_digest": "2".repeat(64),
                "rig_digest": "3".repeat(64),
                "duration_s": 1.0,
                "bodies": [
                    { "id": "base", "kind": "anchor", "mass_kg": 10.0, "com_m": [0,0.60,0.10], "mass_provenance": "authored" },
                    { "id": "mast", "kind": "dynamic", "mass_kg": 1.0, "com_m": [0,0.30,0.10], "bounds_min": [-0.04,0.05,0.06], "bounds_max": [0.04,0.55,0.14], "mass_provenance": "authored" }
                ],
                "breakable_bonds": [{
                    "id": "bond_mount",
                    "a": "base",
                    "b": "mast",
                    "anchor_m": [0,0.55,0.10],
                    "max_tension_n": 100.0,
                    "max_shear_n": 80.0,
                    "max_torque_nm": 15.0,
                    "strength_provenance": prov,
                    "deliberately_broken_at_s": deliberate
                }],
                "loads": [{
                    "id": "payload",
                    "body": "mast",
                    "at_m": [0,0.05,0.22],
                    "force_n": [0, load_y, 0],
                    "start_s": 0.0,
                    "end_s": 1.0,
                    "provenance": "authored"
                }],
                "controls": ["support_removed", "zero_gravity"]
            })
        };

        // 1. Rated tensile load (-20 N + 9.81 N gravity = 29.81 N tension < 100 N) holds intact cleanly!
        let hold = evaluate_loads(&base_req(-20.0, "authored", None)).unwrap();
        assert_eq!(hold["overall_state"], "intact_held");
        assert_eq!(hold["convergence"]["verdict_stable"], true);
        assert_eq!(hold["certified_eligible"], true);
        assert_eq!(hold["negative_controls"]["support_removed"]["changed_outcome"], true);
        assert!(hold["bond_reports"][0]["peak_tension_n"].as_f64().unwrap() > 29.0);
        assert_eq!(hold["bond_reports"][0]["peak_compression_n"].as_f64().unwrap(), 0.0);

        // 2. Compressive load (+40 N upward pushing mast INTO base) is excluded from max_tension_n
        //    and marks compression capacity unknown without max_compression_n!
        let comp = evaluate_loads(&base_req(40.0, "authored", None)).unwrap();
        assert_eq!(comp["bond_reports"][0]["peak_tension_n"].as_f64().unwrap(), 0.0);
        assert!(comp["bond_reports"][0]["peak_compression_n"].as_f64().unwrap() > 29.0);
        assert_eq!(comp["certified_eligible"], false);
        assert!(comp["unknowns"]
            .as_array()
            .unwrap()
            .iter()
            .any(|u| u["kind"] == "unmeasured_compression_capacity"));

        // 3. Overload tensile/torque (-200 N -> 209.81 N tension > 100 N & 24 Nm > 15 Nm) snaps bond_mount cleanly!
        let over = evaluate_loads(&base_req(-200.0, "authored", None)).unwrap();
        assert_eq!(over["overall_state"], "overload_failed");
        assert_eq!(over["first_failed_bond"], "bond_mount");
        assert_eq!(over["convergence"]["verdict_stable"], true, "conv={}", over["convergence"]);

        // 4. Deliberate scripted break is labeled distinctly and NEVER certified as strength proof!
        let scripted = evaluate_loads(&base_req(-10.0, "authored", Some(0.25))).unwrap();
        assert_eq!(scripted["overall_state"], "deliberately_broken");
        assert_eq!(scripted["certified_eligible"], false);

        // 5. Fallback strength records explicit unknown and blocks certification!
        let unk = evaluate_loads(&base_req(-20.0, "fallback", None)).unwrap();
        assert_eq!(unk["certified_eligible"], false);
        assert!(!unk["unknowns"].as_array().unwrap().is_empty());

        // 6. Empty controls blocks certification cleanly!
        let mut no_ctrl = base_req(-20.0, "authored", None);
        no_ctrl["controls"] = json!([]);
        let no_ctrl_res = evaluate_loads(&no_ctrl).unwrap();
        assert_eq!(no_ctrl_res["certified_eligible"], false);
        assert!(no_ctrl_res["unknowns"]
            .as_array()
            .unwrap()
            .iter()
            .any(|u| u["kind"] == "missing_negative_controls"));

        // 7. Fail-closed rejections: nonpositive strength, multi-dynamic chain, missing load path, inverted normal!
        let mut bad_str = base_req(-20.0, "authored", None);
        bad_str["breakable_bonds"][0]["max_tension_n"] = json!(-5.0);
        assert!(evaluate_loads(&bad_str).is_err());

        let mut bad_norm = base_req(-20.0, "authored", None);
        bad_norm["breakable_bonds"][0]["normal"] = json!([0.0, 1.0, 0.0]); // points free->anchor!
        assert!(evaluate_loads(&bad_norm).unwrap_err().contains("invalid_bond_normal"));

        let multi_dyn = json!({
            "op": "evaluate_loads", "duration_s": 0.5,
            "bodies": [
                { "id": "d1", "kind": "dynamic", "mass_kg": 1.0, "com_m": [0,0.4,0] },
                { "id": "d2", "kind": "dynamic", "mass_kg": 1.0, "com_m": [0,0.2,0] }
            ],
            "breakable_bonds": [{ "id": "b1", "a": "d1", "b": "d2", "anchor_m": [0,0.3,0], "max_tension_n": 50.0 }]
        });
        assert!(evaluate_loads(&multi_dyn).unwrap_err().contains("unsupported_topology"));

        let no_path = json!({
            "op": "evaluate_loads", "duration_s": 0.5,
            "bodies": [
                { "id": "a0", "kind": "anchor", "mass_kg": 5.0, "com_m": [0,0,0] },
                { "id": "d1", "kind": "dynamic", "mass_kg": 1.0, "com_m": [0,0.5,0] }
            ],
            "loads": [{ "id": "l1", "body": "d1", "at_m": [0,0.5,0], "force_n": [0,-10,0] }]
        });
        assert!(evaluate_loads(&no_path).unwrap_err().contains("missing_load_path"));

        // 8. Checkpoint save at 0.5 s + resume to 1.0 s matches clean 1.0 s replay identically,
        //    and stale rig_digest OR stale bond_digest checkpoints are rejected cleanly!
        let mut full_req = base_req(-200.0, "authored", None);
        full_req["duration_s"] = json!(1.0);
        let full_res = evaluate_loads(&full_req).unwrap();

        let mut half_req = base_req(-200.0, "authored", None);
        half_req["duration_s"] = json!(0.5);
        let half_res = evaluate_loads(&half_req).unwrap();

        let mut resumed_req = base_req(-200.0, "authored", None);
        resumed_req["duration_s"] = json!(1.0);
        resumed_req["checkpoint"] = half_res["checkpoint"].clone();
        let resumed_res = evaluate_loads(&resumed_req).unwrap();

        assert_eq!(resumed_res["overall_state"], full_res["overall_state"]);
        assert_eq!(resumed_res["first_failed_bond"], full_res["first_failed_bond"]);
        assert_eq!(resumed_res["first_release_time_s"], full_res["first_release_time_s"]);
        assert_eq!(resumed_res["final_disp_by_body"], full_res["final_disp_by_body"]);
        assert_eq!(resumed_res["checkpoint"]["rng_state"], full_res["checkpoint"]["rng_state"]);

        let mut stale_req = resumed_req.clone();
        stale_req["rig_digest"] = json!("9".repeat(64));
        assert!(evaluate_loads(&stale_req).unwrap_err().contains("rig_digest mismatch"));

        let mut stale_bond = resumed_req.clone();
        stale_bond["breakable_bonds"][0]["max_tension_n"] = json!(150.0);
        assert!(evaluate_loads(&stale_bond).unwrap_err().contains("bond_digest mismatch"));
    }

    #[test]
    fn wheel_roll_handles_mirrored_axle_parent_scale_and_rejects_locked_or_aliased_wheels() {
        // 1. Mirrored -X left wheel + +X right wheel under uniform 2x parent scale must roll accurately!
        let mut req_mirror = make_rover_req();
        req_mirror["rig"]["nodes"][0]["scale"] = json!([2.0, 2.0, 2.0]);
        req_mirror["rig"]["nodes"][2]["joint"]["axis"] = json!([-1.0, 0.0, 0.0]); // mirrored -X axle
        let res_m = perform(&req_mirror).unwrap();
        assert_eq!(res_m["status"], "ok");
        let t_m = &res_m["takes"][0];
        assert_eq!(t_m["checks"]["passed"], true, "mirrored/scaled rover checks: {}", t_m["checks"]);
        assert!(t_m["checks"]["max_wheel_arc_err_frac"].as_f64().unwrap() <= 0.02);

        // 2. Negative: locking one wheel while chassis travels MUST fail independent wheel verification!
        let mut req_locked = make_rover_req();
        req_locked["locks"] = json!([{ "kind": "local_pose", "node": "w_fl", "start_s": 0.0, "end_s": 3.0 }]);
        let res_l = perform(&req_locked).unwrap();
        assert_eq!(res_l["status"], "ok");
        let t_l = &res_l["takes"][0];
        assert_eq!(t_l["checks"]["passed"], false);
        assert!(t_l["checks"]["max_wheel_arc_err_frac"].as_f64().unwrap() >= 0.95);
        assert!(t_l["checks"]["findings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["code"] == "wheel_roll_mismatch"));

        // 3. Negative: aliased high-speed tiny wheel (> pi rad/frame) MUST be refused as wheel_spin_aliased!
        let mut req_alias = make_rover_req();
        req_alias["fps"] = json!(10);
        req_alias["rig"]["nodes"][2]["joint"]["radius_m"] = json!(0.004);
        let res_a = perform(&req_alias).unwrap();
        assert_eq!(res_a["status"], "ok");
        let t_a = &res_a["takes"][0];
        assert_eq!(t_a["checks"]["passed"], false);
        assert!(t_a["checks"]["findings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["code"] == "wheel_spin_aliased"));
    }

    #[test]
    fn world_contact_lock_refuses_locomotion_teleport_and_preserves_fixed_bone_lengths() {
        // 1. Codex blocked drifter case: world_contact lock on root [0..1.0] overlapping approach [0..1.1]
        //    MUST abstain rather than teleporting on lock release or spinning wheels while locked!
        let mut blocked = make_rover_req();
        blocked["fps"] = json!(48);
        blocked["locks"] = json!([{ "kind": "world_contact", "node": "root", "start_s": 0.0, "end_s": 1.0 }]);
        let res_b = perform(&blocked).unwrap();
        assert_eq!(res_b["status"], "abstained");
        assert!(res_b["declined_reasons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r == "incompatible_world_contact_and_locomotion"));

        // 2. Fixed non-root child world_contact lock under moving parent_motion with hold beat:
        //    shifts root rigidly while keeping child local translation (bone length) strictly unchanged!
        let child_pin = json!({
            "op": "perform",
            "duration_s": 1.2,
            "fps": 24,
            "parent_motion": [
                { "time_s": 0.0, "translation": [0.0, 0.0, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1] },
                { "time_s": 1.2, "translation": [0.5, 0.0, -0.3], "rotation": [0,0,0,1], "scale": [1,1,1] }
            ],
            "rig": {
                "nodes": [
                    { "id": "root", "parent": null, "translation": [0.0, 0.2, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1] },
                    { "id": "foot_pad", "parent": "root", "translation": [0.0, -0.2, 0.15], "rotation": [0,0,0,1], "scale": [1,1,1], "joint": { "kind": "fixed" } }
                ]
            },
            "beats": [{ "kind": "hold", "start_s": 0.0, "end_s": 1.2 }],
            "locks": [{ "kind": "world_contact", "node": "foot_pad", "target_world": [0.0, 0.0, 0.15], "start_s": 0.0, "end_s": 1.2 }]
        });
        let res_c = perform(&child_pin).unwrap();
        assert_eq!(res_c["status"], "ok");
        let t_c = &res_c["takes"][0];
        assert_eq!(t_c["lock_report"]["passed"], true);
        assert_eq!(t_c["checks"]["passed"], true, "child pin checks: {}", t_c["checks"]);
        assert_eq!(t_c["checks"]["max_bone_length_drift_m"].as_f64().unwrap(), 0.0);

        // 3. Fixed non-root child world_contact lock when root is ALSO local_pose-locked MUST refuse
        //    instead of stretching the child bone!
        let mut stretched = child_pin.clone();
        stretched["locks"] = json!([
            { "kind": "local_pose", "node": "root", "start_s": 0.0, "end_s": 1.2 },
            { "kind": "world_contact", "node": "foot_pad", "target_world": [0.0, 0.0, 0.15], "start_s": 0.0, "end_s": 1.2 }
        ]);
        let res_s = perform(&stretched).unwrap();
        assert_eq!(res_s["status"], "abstained");
        assert!(res_s["declined_reasons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r == "world_contact_lock_requires_bone_stretch"));
    }

    #[test]
    fn articulated_latch_distinguishes_intact_passive_driven_and_latch_removed_control() {
        let latch_req = |force_y: f64, driven: Option<f64>| {
            json!({
                "op": "evaluate_loads",
                "source_digest": "4".repeat(64),
                "rig_digest": "5".repeat(64),
                "duration_s": 0.6,
                "bodies": [
                    { "id": "frame", "kind": "anchor", "mass_kg": 8.0, "com_m": [0,0,0], "mass_provenance": "authored" },
                    { "id": "slider", "kind": "dynamic", "mass_kg": 1.0, "com_m": [0,0.3,0], "bounds_min": [-0.05,0.25,-0.05], "bounds_max": [0.05,0.35,0.05], "mass_provenance": "authored" }
                ],
                "articulations": [{
                    "id": "j_latch",
                    "kind": "slide",
                    "body": "slider",
                    "parent": "frame",
                    "axis": [0, -1, 0],
                    "stroke_m": 0.14,
                    "detent_n": 25.0,
                    "detent_m": 0.004,
                    "driven_effort_n": driven
                }],
                "loads": [{
                    "id": "pull",
                    "body": "slider",
                    "at_m": [0,0.3,0],
                    "force_n": [0, force_y, 0],
                    "start_s": 0.0,
                    "end_s": 0.6,
                    "provenance": "authored"
                }],
                "controls": ["latch_removed"]
            })
        };

        // Held below 25 N detent (weight 9.81 N + 5 N = 14.81 N < 25 N), but removing latch releases it!
        let held = evaluate_loads(&latch_req(-5.0, None)).unwrap();
        assert_eq!(held["overall_state"], "intact_held");
        assert_eq!(held["negative_controls"]["latch_removed"]["changed_outcome"], true);
        assert_eq!(held["negative_controls"]["latch_removed"]["control_state"], "passive_released");

        // Passive release above 25 N detent (9.81 + 30 = 39.81 N > 25 N)
        let passive = evaluate_loads(&latch_req(-30.0, None)).unwrap();
        assert_eq!(passive["overall_state"], "passive_released");

        // Driven actuator effort (35 N) labeled distinctly as "driven"
        let driven = evaluate_loads(&latch_req(0.0, Some(35.0))).unwrap();
        assert_eq!(driven["overall_state"], "driven");
    }

    #[test]
    fn infer_rig_preserves_declared_joints_and_abstains_on_single_rigid_blob() {
        let blob = infer_rig(&json!({
            "parts": [{ "id": "p0", "bounds_min": [-0.1, 0.0, -0.1], "bounds_max": [0.1, 0.2, 0.1] }]
        }))
        .unwrap();
        assert_eq!(blob["status"], "abstained");

        let multi = infer_rig(&json!({
            "declared_joints": [{ "node": "door", "kind": "hinge", "axis": [0, 1, 0], "range_deg": [0, 110] }],
            "parts": [
                { "id": "body", "bounds_min": [-0.3, 0.0, -0.3], "bounds_max": [0.3, 0.6, 0.3] },
                { "id": "door", "parent": "body", "bounds_min": [0.3, 0.05, -0.25], "bounds_max": [0.34, 0.55, 0.25] },
                { "id": "roller", "parent": "body", "bounds_min": [-0.34, 0.0, 0.1], "bounds_max": [-0.30, 0.16, 0.26] }
            ]
        }))
        .unwrap();
        assert_eq!(multi["status"], "ok");
        assert_eq!(multi["preserved_declared_joints"].as_array().unwrap().len(), 1);
        let door_node = multi["inferred_nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|n| n["id"] == "door")
            .unwrap();
        assert_eq!(door_node["joint"]["declared"], true);
    }

    #[test]
    fn gear_screw_bayonet_and_clearance_intended_contact_checks_work() {
        let req = json!({
            "op": "perform",
            "duration_s": 1.5,
            "fps": 24,
            "rig": {
                "id": "gearbox_mech",
                "nodes": [
                    { "id": "housing", "parent": null, "translation": [0,0.4,0], "rotation": [0,0,0,1], "scale": [1,1,1], "bounds_min": [-0.2,-0.2,-0.2], "bounds_max": [0.2,0.2,0.2] },
                    { "id": "drive_gear", "parent": "housing", "translation": [-0.08,0.0,0.0], "rotation": [0,0,0,1], "scale": [1,1,1], "bounds_min": [-0.05,-0.05,-0.02], "bounds_max": [0.05,0.05,0.02], "joint": { "kind": "hinge", "axis": [0,0,1], "range_deg": [-180, 180], "rest": 0.0 } },
                    { "id": "driven_gear", "parent": "housing", "translation": [0.02,0.0,0.0], "rotation": [0,0,0,1], "scale": [1,1,1], "bounds_min": [-0.05,-0.05,-0.02], "bounds_max": [0.05,0.05,0.02], "joint": { "kind": "hinge", "axis": [0,0,1], "range_deg": [-360, 360], "rest": 0.0 } },
                    { "id": "cap_screw", "parent": "housing", "translation": [0.0,0.22,0.0], "rotation": [0,0,0,1], "scale": [1,1,1], "joint": { "kind": "screw", "axis": [0,1,0], "range_deg": [0, 360], "pitch_m_per_rev": 0.012 } }
                ],
                "constraints": [
                    { "kind": "gear", "driver": "drive_gear", "driven": "driven_gear", "ratio": -2.0 }
                ]
            },
            "beats": [
                { "kind": "actuate", "start_s": 0.0, "end_s": 1.5, "joint_targets": { "drive_gear": 60.0, "cap_screw": 360.0 } }
            ],
            "clearance_pairs": [
                { "a": "drive_gear", "b": "driven_gear", "min_gap_m": 0.01, "intended_contact": true }
            ]
        });
        let res = perform(&req).unwrap();
        assert_eq!(res["status"], "ok");
        let take = &res["takes"][0];
        assert_eq!(take["checks"]["passed"], true, "gearbox checks: {}", take["checks"]);
        // Driven gear should rotate -120 deg (ratio -2.0 * 60 deg)
        let driven_tr = take["tracks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["node"] == "driven_gear" && t["path"] == "rotation")
            .unwrap();
        let last_q = driven_tr["values"].as_array().unwrap().last().unwrap();
        // cos(-120/2) = cos(-60 deg) = 0.5
        assert!((last_q[3].as_f64().unwrap().abs() - 0.5).abs() < 0.02);
        // Screw should advance +0.012 m along +Y
        let screw_t = take["tracks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["node"] == "cap_screw" && t["path"] == "translation")
            .unwrap();
        let last_t = screw_t["values"].as_array().unwrap().last().unwrap();
        assert!((last_t[1].as_f64().unwrap() - 0.232).abs() < 0.001);
    }

    fn make_cylinder_wheel_vertices(radius: f64, half_width: f64, segs: usize) -> Vec<[f64; 3]> {
        let mut pts = Vec::with_capacity(segs * 2);
        for k in 0..segs {
            let ang = 2.0 * std::f64::consts::PI * (k as f64) / (segs as f64);
            let y = radius * ang.cos();
            let z = radius * ang.sin();
            pts.push([-half_width, y, z]);
            pts.push([half_width, y, z]);
        }
        pts
    }

    fn make_square_plate_vertices(half_ext: f64, half_width: f64, per_edge: usize) -> Vec<[f64; 3]> {
        let mut pts = Vec::new();
        for s in 0..per_edge {
            let u = -half_ext + 2.0 * half_ext * (s as f64) / (per_edge as f64);
            for &x in &[-half_width, half_width] {
                pts.push([x, u, half_ext]);
                pts.push([x, u, -half_ext]);
                pts.push([x, half_ext, u]);
                pts.push([x, -half_ext, u]);
            }
        }
        pts
    }

    #[test]
    fn auto_rig_wheeled_with_circle_proof_feeds_perform_and_preserves_prefix_on_revision() {
        let wheel_pts = make_cylinder_wheel_vertices(0.12, 0.035, 24);
        // Uniform parent scale 1.5 -> world wheel radius = 0.18 m, wheel center y = 0.18 m => touches ground_y = 0.0!
        let rig_json = json!({
            "id": "opaque_w_01",
            "facing": [0.0, 0.0, 1.0],
            "ground_y": 0.0,
            "nodes": [
                { "id": "n0", "parent": null, "translation": [0.0, 0.27, 0.0], "rotation": [0,0,0,1], "scale": [1.5,1.5,1.5], "mesh": 0, "bounds_min": [-0.20, -0.06, -0.28], "bounds_max": [0.20, 0.10, 0.28] },
                { "id": "n1", "parent": "n0", "translation": [-0.22, -0.06, 0.18], "rotation": [0,0,0,1], "scale": [1,1,1], "mesh": 1, "bounds_min": [-0.035, -0.12, -0.12], "bounds_max": [0.035, 0.12, 0.12], "vertices": wheel_pts },
                { "id": "n2", "parent": "n0", "translation": [0.22, -0.06, 0.18], "rotation": [0,0,0,1], "scale": [1,1,1], "mesh": 1, "bounds_min": [-0.035, -0.12, -0.12], "bounds_max": [0.035, 0.12, 0.12], "vertices": wheel_pts },
                { "id": "n3", "parent": "n0", "translation": [-0.22, -0.06, -0.18], "rotation": [0,0,0,1], "scale": [1,1,1], "mesh": 1, "bounds_min": [-0.035, -0.12, -0.12], "bounds_max": [0.035, 0.12, 0.12], "vertices": wheel_pts },
                { "id": "n4", "parent": "n0", "translation": [0.22, -0.06, -0.18], "rotation": [0,0,0,1], "scale": [1,1,1], "mesh": 1, "bounds_min": [-0.035, -0.12, -0.12], "bounds_max": [0.035, 0.12, 0.12], "vertices": wheel_pts },
                { "id": "n5", "parent": "n0", "translation": [0.0, 0.16, 0.14], "rotation": [0,0,0,1], "scale": [1,1,1], "mesh": 2, "bounds_min": [-0.05, 0.0, -0.05], "bounds_max": [0.05, 0.12, 0.05] }
            ]
        });

        let ar = perform(&json!({
            "op": "auto_rig",
            "source_digest": "a".repeat(64),
            "rig": rig_json
        }))
        .unwrap();
        assert_eq!(ar["status"], "ok", "auto_rig failed: {ar}");
        assert_eq!(ar["locomotion"], "wheels");
        assert_eq!(ar["diagnostics"]["synthetic_nodes_added"], 0);
        let wheels = ar["capabilities"]["wheels"].as_array().unwrap();
        assert_eq!(wheels.len(), 4);
        assert!(wheels.iter().all(|w| w["circle_verified"] == true));
        assert!(ar["motion_hints"]["recommended_max_speed_mps"].as_f64().unwrap() > 0.3);
        assert_eq!(ar["capabilities"]["gaze_chains"].as_array().unwrap().len(), 1);

        // Feed auto_rig output directly into perform with 4-beat sequence!
        // Include a LOW ground target in pause_notice so inferred ball gaze MUST pitch downward!
        let beats_v1 = json!([
            { "id": "b1", "kind": "approach", "start_s": 0.0, "end_s": 1.1, "target": [0.0, 0.0, 1.4] },
            { "id": "b2", "kind": "pause_notice", "start_s": 1.1, "end_s": 1.7, "target": [0.4, 0.0, 1.8] },
            { "id": "b3", "kind": "hesitate_recoil", "start_s": 1.7, "end_s": 2.1, "target": [0.4, 0.0, 1.8] },
            { "id": "b4", "kind": "retreat", "start_s": 2.1, "end_s": 3.0, "distance_m": 0.50 }
        ]);
        let p1 = perform(&json!({
            "op": "perform",
            "duration_s": 3.0,
            "fps": 30,
            "rig": rig_json,
            "bindings": ar["bindings"],
            "capabilities": ar["capabilities"],
            "beats": beats_v1
        }))
        .unwrap();
        assert_eq!(p1["status"], "ok");
        for take in p1["takes"].as_array().unwrap() {
            assert_eq!(take["checks"]["passed"], true, "auto_rig wheeled perform failed: {}", take["checks"]);
            assert!(take["checks"]["max_wheel_arc_err_frac"].as_f64().unwrap() <= 0.02);
        }
        // Verify inferred gaze ball joint genuinely pitches DOWNWARD when looking at y=0.0 target!
        let gaze_tr1 = p1["takes"][0]["tracks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["node"] == "n5" && t["path"] == "rotation")
            .unwrap();
        let g_idx_mid = gaze_tr1["times"]
            .as_array()
            .unwrap()
            .iter()
            .position(|v| (v.as_f64().unwrap() - 1.4).abs() < 0.04)
            .unwrap();
        let gq1 = &gaze_tr1["values"][g_idx_mid];
        let q_down = glam::DQuat::from_xyzw(
            gq1[0].as_f64().unwrap(),
            gq1[1].as_f64().unwrap(),
            gq1[2].as_f64().unwrap(),
            gq1[3].as_f64().unwrap(),
        );
        assert!(
            (q_down * DVec3::Z).y < -0.15,
            "expected inferred gaze to pitch downward toward y=0 target, got fwd={:?}",
            q_down * DVec3::Z
        );

        // Strict causal revision check: edit beats starting at t >= 1.1s WITHOUT passing previous_take
        // AND aim gaze UPWARD at y=1.5m; prefix t <= 1.10 s MUST remain bit-for-bit identical while
        // revised gaze pitches upward!
        let beats_v2 = json!([
            { "id": "b1", "kind": "approach", "start_s": 0.0, "end_s": 1.1, "target": [0.0, 0.0, 1.4] },
            { "id": "b2", "kind": "pause_notice", "start_s": 1.1, "end_s": 1.6, "target": [-0.6, 1.5, 1.6] },
            { "id": "b3", "kind": "hesitate_recoil", "start_s": 1.6, "end_s": 2.0, "target": [-0.6, 1.5, 1.6] },
            { "id": "b4", "kind": "retreat", "start_s": 2.0, "end_s": 3.2, "distance_m": 0.95 }
        ]);
        let p2 = perform(&json!({
            "op": "perform",
            "duration_s": 3.2,
            "fps": 30,
            "rig": rig_json,
            "bindings": ar["bindings"],
            "capabilities": ar["capabilities"],
            "beats": beats_v2
        }))
        .unwrap();
        assert_eq!(p2["status"], "ok");
        let gaze_tr2 = p2["takes"][0]["tracks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["node"] == "n5" && t["path"] == "rotation")
            .unwrap();
        let g_idx_up = gaze_tr2["times"]
            .as_array()
            .unwrap()
            .iter()
            .position(|v| (v.as_f64().unwrap() - 1.4).abs() < 0.04)
            .unwrap();
        let gq2 = &gaze_tr2["values"][g_idx_up];
        let q_up = glam::DQuat::from_xyzw(
            gq2[0].as_f64().unwrap(),
            gq2[1].as_f64().unwrap(),
            gq2[2].as_f64().unwrap(),
            gq2[3].as_f64().unwrap(),
        );
        assert!(
            (q_up * DVec3::Z).y > 0.15,
            "expected revised gaze to pitch upward toward y=1.5 target, got fwd={:?}",
            q_up * DVec3::Z
        );

        let trs1 = p1["takes"][0]["tracks"].as_array().unwrap();
        let trs2 = p2["takes"][0]["tracks"].as_array().unwrap();
        for t1 in trs1 {
            let t2 = trs2
                .iter()
                .find(|x| x["node"] == t1["node"] && x["path"] == t1["path"])
                .unwrap();
            let times1 = t1["times"].as_array().unwrap();
            let vals1 = t1["values"].as_array().unwrap();
            let times2 = t2["times"].as_array().unwrap();
            let vals2 = t2["values"].as_array().unwrap();
            for (k, tv) in times1.iter().enumerate() {
                if tv.as_f64().unwrap() <= 1.10 + 1e-6 {
                    assert_eq!(times2[k], *tv, "prefix timestamp drift on {}", t1["node"]);
                    assert_eq!(vals2[k], vals1[k], "prefix value drift at t={} on {}", tv, t1["node"]);
                }
            }
        }
    }

    #[test]
    fn auto_rig_articulated_skeleton_with_skin_node_feeds_perform_cleanly() {
        let mut nodes = vec![
            // Sibling skinned mesh carrier must be ignored as a rigid limb/foot!
            json!({ "id": "n_skin", "parent": null, "translation": [0,0,0], "rotation": [0,0,0,1], "scale": [1,1,1], "mesh": 0, "skin": 0 }),
            json!({ "id": "n0", "parent": null, "translation": [0.0, 0.42, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1], "mass_kg": 4.0 }),
        ];
        // 4 articulated 3-bone skeleton legs (no bounds, no declared joints, opaque IDs)
        let hips: [(f64, f64); 4] = [(-0.18, 0.22), (0.18, 0.22), (-0.18, -0.22), (0.18, -0.22)];
        let mut cid = 1usize;
        for (hx, hz) in hips {
            let h_id = format!("n{cid}");
            cid += 1;
            let k_id = format!("n{cid}");
            cid += 1;
            let f_id = format!("n{cid}");
            cid += 1;
            nodes.push(json!({ "id": h_id, "parent": "n0", "translation": [hx, -0.02, hz], "rotation": [0,0,0,1], "scale": [1,1,1] }));
            nodes.push(json!({ "id": k_id, "parent": h_id, "translation": [0.0, -0.20, 0.04], "rotation": [0,0,0,1], "scale": [1,1,1] }));
            nodes.push(json!({ "id": f_id, "parent": k_id, "translation": [0.0, -0.20, -0.04], "rotation": [0,0,0,1], "scale": [1,1,1] }));
        }
        // Rear elevated passive tail chain
        nodes.push(json!({ "id": "n13", "parent": "n0", "translation": [0.0, 0.06, -0.26], "rotation": [0,0,0,1], "scale": [1,1,1], "tail_local": [0.0, 0.05, -0.18] }));

        let rig_json = json!({ "id": "opaque_quad_skel", "facing": [0,0,1], "ground_y": 0.0, "nodes": nodes });
        let ar = auto_rig(&json!({ "op": "auto_rig", "source_digest": "b".repeat(64), "rig": rig_json })).unwrap();
        assert_eq!(ar["status"], "ok", "auto_rig skeleton failed: {ar}");
        assert_eq!(ar["locomotion"], "legs");
        assert_eq!(ar["root_node"], "n0");
        assert_eq!(ar["capabilities"]["support_chains"].as_array().unwrap().len(), 4);
        assert_eq!(ar["capabilities"]["secondary_chains"].as_array().unwrap().len(), 1);
        let safe_dist = ar["motion_hints"]["recommended_approach_distance_m"]
            .as_f64()
            .unwrap()
            .min(0.65);

        let perf = perform(&json!({
            "op": "perform",
            "duration_s": 3.0,
            "fps": 30,
            "rig": rig_json,
            "bindings": ar["bindings"],
            "capabilities": ar["capabilities"],
            "beats": [
                { "kind": "approach", "start_s": 0.0, "end_s": 1.3, "distance_m": safe_dist },
                { "kind": "pause_notice", "start_s": 1.3, "end_s": 1.9, "target": [0.0, 0.4, 1.6] },
                { "kind": "hesitate_recoil", "start_s": 1.9, "end_s": 2.3, "target": [0.0, 0.4, 1.6] },
                { "kind": "retreat", "start_s": 2.3, "end_s": 3.0, "distance_m": safe_dist * 0.45 }
            ]
        }))
        .unwrap();
        assert_eq!(perf["status"], "ok");
        for take in perf["takes"].as_array().unwrap() {
            assert_eq!(take["checks"]["passed"], true, "auto_rig skeleton perform failed: {} contacts: {} hints: {}", take["checks"], take["contacts"], ar["motion_hints"]);
            assert!(take["checks"]["max_stance_slip_mps"].as_f64().unwrap() <= 0.015);
            assert_eq!(take["checks"]["max_bone_length_drift_m"].as_f64().unwrap(), 0.0);
        }
    }

    #[test]
    fn auto_rig_negative_cases_reject_square_wheels_static_table_and_monolithic_block() {
        // 1. Square plates at wheel positions MUST fail 16-sector circularity proof!
        let sq_pts = make_square_plate_vertices(0.15, 0.04, 12);
        let sq_res = auto_rig(&json!({
            "op": "auto_rig",
            "source_digest": "c".repeat(64),
            "rig": {
                "facing": [0,0,1],
                "ground_y": 0.0,
                "nodes": [
                    { "id": "n0", "parent": null, "translation": [0, 0.25, 0], "bounds_min": [-0.25,-0.08,-0.3], "bounds_max": [0.25,0.08,0.3] },
                    { "id": "n1", "parent": "n0", "translation": [-0.28, -0.10, 0.2], "bounds_min": [-0.04,-0.15,-0.15], "bounds_max": [0.04,0.15,0.15], "vertices": sq_pts },
                    { "id": "n2", "parent": "n0", "translation": [0.28, -0.10, 0.2], "bounds_min": [-0.04,-0.15,-0.15], "bounds_max": [0.04,0.15,0.15], "vertices": sq_pts },
                    { "id": "n3", "parent": "n0", "translation": [-0.28, -0.10, -0.2], "bounds_min": [-0.04,-0.15,-0.15], "bounds_max": [0.04,0.15,0.15], "vertices": sq_pts },
                    { "id": "n4", "parent": "n0", "translation": [0.28, -0.10, -0.2], "bounds_min": [-0.04,-0.15,-0.15], "bounds_max": [0.04,0.15,0.15], "vertices": sq_pts }
                ]
            }
        }))
        .unwrap();
        assert_eq!(sq_res["status"], "abstained");
        assert_eq!(sq_res["locomotion"], "unknown");
        assert_eq!(sq_res["reason"], "wheel_circularity_failed");

        // 2. Rigid 1-segment static table legs MUST NOT be classified as articulated walking legs!
        let table_res = auto_rig(&json!({
            "op": "auto_rig",
            "source_digest": "d".repeat(64),
            "rig": {
                "facing": [0,0,1],
                "ground_y": 0.0,
                "nodes": [
                    { "id": "n0", "parent": null, "translation": [0, 0.75, 0], "bounds_min": [-0.5,-0.03,-0.4], "bounds_max": [0.5,0.03,0.4] },
                    { "id": "n1", "parent": "n0", "translation": [-0.45, 0.0, 0.35], "bounds_min": [-0.03,-0.75,-0.03], "bounds_max": [0.03,0.0,0.03] },
                    { "id": "n2", "parent": "n0", "translation": [0.45, 0.0, 0.35], "bounds_min": [-0.03,-0.75,-0.03], "bounds_max": [0.03,0.0,0.03] },
                    { "id": "n3", "parent": "n0", "translation": [-0.45, 0.0, -0.35], "bounds_min": [-0.03,-0.75,-0.03], "bounds_max": [0.03,0.0,0.03] },
                    { "id": "n4", "parent": "n0", "translation": [0.45, 0.0, -0.35], "bounds_min": [-0.03,-0.75,-0.03], "bounds_max": [0.03,0.0,0.03] }
                ]
            }
        }))
        .unwrap();
        assert_eq!(table_res["status"], "abstained");
        assert_eq!(table_res["locomotion"], "stationary");
        assert_eq!(table_res["reason"], "rigid_unarticulated_supports_only");

        // 3. Monolithic rigid block abstains cleanly
        let mono_res = auto_rig(&json!({
            "op": "auto_rig",
            "source_digest": "e".repeat(64),
            "rig": {
                "nodes": [{ "id": "n0", "parent": null, "translation": [0,0.2,0], "bounds_min": [-0.2,-0.2,-0.2], "bounds_max": [0.2,0.2,0.2] }]
            }
        }))
        .unwrap();
        assert_eq!(mono_res["status"], "abstained");

        // 4. Stationary hinged prop preserves declared joints & constraints cleanly
        let prop_res = auto_rig(&json!({
            "op": "auto_rig",
            "source_digest": "f".repeat(64),
            "rig": {
                "nodes": [
                    { "id": "n0", "parent": null, "translation": [0, 0.3, 0], "bounds_min": [-0.2,-0.3,-0.2], "bounds_max": [0.2,0.3,0.2] },
                    { "id": "n1", "parent": "n0", "translation": [0.2, 0.0, 0.0], "joint": { "kind": "hinge", "axis": [0,1,0], "range_deg": [0, 110] } }
                ]
            }
        }))
        .unwrap();
        assert_eq!(prop_res["status"], "ok");
        assert_eq!(prop_res["locomotion"], "stationary");
        assert_eq!(prop_res["bindings"]["n1"]["source"], "declared");
    }

    #[test]
    fn observe_video_motion_calibrated_articulated_chain_blind_prediction_and_negative_controls() {
        // Synthetic pinhole camera at [0, 0.7, 2.5] looking at [0, 0.7, 0] -> right=+X, up=+Y, forward=-Z
        let width = 640.0;
        let height = 360.0;
        let fov_deg = 58.0f64;
        let f = (0.5 * width) / (0.5 * fov_deg.to_radians()).tan();
        let cx = 0.5 * width;
        let cy = 0.5 * height;
        let cam_pos = DVec3::new(0.0, 0.7, 2.5);
        let project = |p: DVec3| -> (f64, f64) {
            let d = p - cam_pos;
            let zc = -d.z;
            (cx + f * (d.x / zc), cy - f * (d.y / zc))
        };

        // 2-joint articulated pendulum arm: upper_arm (L=0.35, T=1.2s) -> forearm (L=0.30, T=0.85s)
        let base_p = DVec3::new(0.0, 1.0, 0.0);
        let q1_true = |t: f64| 0.45 * (-0.08 * t).exp() * (2.0 * std::f64::consts::PI * t / 1.2).sin();
        let q2_true = |t: f64| 0.38 * (-0.06 * t).exp() * (2.0 * std::f64::consts::PI * t / 0.85).cos();

        let mut obs1 = Vec::new();
        let mut obs2 = Vec::new();
        for i in 0..36 {
            let t = (i as f64) * 0.1;
            let r1 = glam::DQuat::from_axis_angle(DVec3::Z, q1_true(t));
            let r2 = r1 * glam::DQuat::from_axis_angle(DVec3::Z, q2_true(t));
            let p1 = base_p + r1 * DVec3::new(0.0, -0.35, 0.0);
            let p2 = p1 + r2 * DVec3::new(0.0, -0.30, 0.0);
            let (u1, v1) = project(p1);
            let (u2, v2) = project(p2);
            obs1.push(json!([t, u1, v1]));
            obs2.push(json!([t, u2, v2]));
        }

        let res = observe_video_motion(&json!({
            "intrinsics": { "width": 640, "height": 360, "fov_deg": fov_deg },
            "camera_pose": { "position": [0.0, 0.7, 2.5], "target": [0.0, 0.7, 0.0], "up": [0.0, 1.0, 0.0] },
            "predict_times_s": [3.6, 3.8, 4.0],
            "rig": {
                "nodes": [
                    { "id": "base", "parent": null, "translation": [0.0, 1.0, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1] },
                    { "id": "j1", "parent": "base", "translation": [0.0, 0.0, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1], "tail_local": [0.0, -0.35, 0.0], "joint": { "kind": "hinge", "axis": [0,0,1], "range_deg": [-70, 70] } },
                    { "id": "j2", "parent": "j1", "translation": [0.0, -0.35, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1], "tail_local": [0.0, -0.30, 0.0], "joint": { "kind": "hinge", "axis": [0,0,1], "range_deg": [-75, 75] } }
                ]
            },
            "subject_tracks": [
                { "part_id": "j1", "joint_id": "j1", "obs": obs1 },
                { "part_id": "j2", "joint_id": "j2", "obs": obs2 }
            ]
        }))
        .unwrap();
        assert_eq!(res["status"], "ok", "articulated recovery failed: {res}");
        assert_eq!(res["calibrated"], true);
        assert_eq!(res["fitted_axes"].as_array().unwrap().len(), 2);
        assert_eq!(res["recovered_tracks"].as_array().unwrap().len(), 2);
        assert_eq!(res["recovered_beats"].as_array().unwrap().len(), 2);
        assert_eq!(res["heldout_evaluation"]["passed"], true);
        // Verify blind future predictions at t=3.6, 3.8, 4.0 (never passed in obs!) match true analytic curves
        let j1_preds = res["fitted_axes"][0]["predicted_samples"].as_array().unwrap();
        assert_eq!(j1_preds.len(), 3);
        for (idx_p, &tp) in [3.6f64, 3.8, 4.0].iter().enumerate() {
            let pred_q = j1_preds[idx_p][1].as_f64().unwrap();
            assert!((pred_q - q1_true(tp)).abs() < 0.08, "blind prediction drift on j1 at t={tp}");
        }

        // Negative 1: Foreshortened depth-only slide along camera optical Z axis MUST be withheld!
        let mut depth_obs = Vec::new();
        for i in 0..24 {
            let t = (i as f64) * 0.1;
            let p = DVec3::new(0.0, 0.7, 0.15 * t);
            let (u, v) = project(p);
            depth_obs.push(json!([t, u, v]));
        }
        let foreshort = observe_video_motion(&json!({
            "intrinsics": { "width": 640, "height": 360, "fov_deg": fov_deg },
            "camera_pose": { "position": [0.0, 0.7, 2.5], "target": [0.0, 0.7, 0.0], "up": [0.0, 1.0, 0.0] },
            "rig": {
                "nodes": [
                    { "id": "base", "parent": null, "translation": [0.0, 0.7, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1] },
                    { "id": "piston_z", "parent": "base", "translation": [0.0, 0.0, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1], "joint": { "kind": "slide", "axis": [0,0,1], "range_m": [0.0, 0.5] } }
                ]
            },
            "subject_tracks": [{ "part_id": "piston_z", "joint_id": "piston_z", "obs": depth_obs }]
        }))
        .unwrap();
        assert_eq!(foreshort["status"], "abstained");
        assert!(foreshort["withheld_axes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|w| w["reason"] == "negligible_part_motion" || w["reason"] == "foreshortened_or_unobservable_axis"));

        // Negative 2: Discontinuous held-out jump MUST fail blind held-out gate!
        let mut broken_obs = Vec::new();
        for i in 0..30 {
            let t = (i as f64) * 0.1;
            let x = if i < 20 {
                320.0 + 40.0 * (2.0 * std::f64::consts::PI * t / 1.2).sin()
            } else {
                520.0 // Abrupt jump in held-out third!
            };
            broken_obs.push(json!([t, x, 200.0]));
        }
        let bad_held = observe_video_motion(&json!({
            "intrinsics": { "width": 640, "height": 360, "fov_deg": 58.0 },
            "rig": {
                "nodes": [
                    { "id": "f0", "parent": null, "translation": [0,1,0], "rotation": [0,0,0,1], "scale": [1,1,1] },
                    { "id": "p0", "parent": "f0", "translation": [0,-0.3,0], "rotation": [0,0,0,1], "scale": [1,1,1], "joint": { "kind": "hinge", "axis": [0,0,1], "range_deg": [-45, 45] } }
                ]
            },
            "subject_tracks": [{ "part_id": "p0", "joint_id": "p0", "obs": broken_obs }]
        }))
        .unwrap();
        assert_eq!(bad_held["status"], "abstained");
        assert_eq!(bad_held["withheld_axes"][0]["reason"], "weak_heldout_validation");
    }

    #[test]
    fn build_time_grid_48fps_fractional_endpoints_never_duplicate_keys_in_f64_or_f32() {
        let t1 = 73.0 / 48.0;
        let t2 = 107.0 / 48.0;
        let t3 = 128.0 / 48.0;
        let wheel_pts = make_cylinder_wheel_vertices(0.15, 0.04, 20);
        let rig_json = json!({
            "id": "frac_time_rover",
            "facing": [0.0, 0.0, 1.0],
            "ground_y": 0.0,
            "nodes": [
                { "id": "b0", "parent": null, "translation": [0.0, 0.22, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1], "bounds_min": [-0.2,-0.07,-0.25], "bounds_max": [0.2,0.07,0.25] },
                { "id": "w0", "parent": "b0", "translation": [-0.24, -0.07, 0.18], "rotation": [0,0,0,1], "scale": [1,1,1], "vertices": wheel_pts },
                { "id": "w1", "parent": "b0", "translation": [0.24, -0.07, 0.18], "rotation": [0,0,0,1], "scale": [1,1,1], "vertices": wheel_pts },
                { "id": "w2", "parent": "b0", "translation": [-0.24, -0.07, -0.18], "rotation": [0,0,0,1], "scale": [1,1,1], "vertices": wheel_pts },
                { "id": "w3", "parent": "b0", "translation": [0.24, -0.07, -0.18], "rotation": [0,0,0,1], "scale": [1,1,1], "vertices": wheel_pts }
            ]
        });
        let ar = auto_rig(&json!({ "op": "auto_rig", "source_digest": "1".repeat(64), "rig": rig_json })).unwrap();
        assert_eq!(ar["status"], "ok");
        let perf = perform(&json!({
            "op": "perform",
            "duration_s": 4.0,
            "fps": 48,
            // Include raw fractions AND 6-dp rounded near-duplicates AND 1/3 repeating fraction
            "sample_times": [1.0 / 3.0, 0.333333, t1, 1.520833, t2, 2.229167, t3, 2.666667],
            "rig": rig_json,
            "bindings": ar["bindings"],
            "capabilities": ar["capabilities"],
            "beats": [
                { "kind": "approach", "start_s": 0.0, "end_s": t1, "distance_m": 0.90 },
                { "kind": "pause_notice", "start_s": t1, "end_s": t2, "target": [0.3, 0.3, 1.5] },
                { "kind": "hesitate_recoil", "start_s": t2, "end_s": t3 },
                { "kind": "retreat", "start_s": t3, "end_s": 4.0, "distance_m": 0.485 }
            ]
        }))
        .unwrap();
        assert_eq!(perf["status"], "ok");
        for take in perf["takes"].as_array().unwrap() {
            assert_eq!(take["checks"]["passed"], true, "48fps checks: {}", take["checks"]);
            for tr in take["tracks"].as_array().unwrap() {
                let ts: Vec<f64> = tr["times"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect();
                assert!(ts.len() > 150);
                for w in ts.windows(2) {
                    assert!(
                        w[1] > w[0] + 1e-6,
                        "non-monotonic or duplicate f64 timestamp: {} -> {}",
                        w[0],
                        w[1]
                    );
                    assert!(
                        (w[1] as f32) > (w[0] as f32),
                        "duplicate glTF f32 timestamp: {} -> {}",
                        w[0],
                        w[1]
                    );
                }
                // Explicit fractional endpoints must be preserved accurately
                for &ep in &[t1, t2, t3] {
                    assert!(
                        ts.iter().any(|&v| (v - ep).abs() <= 1e-6),
                        "missing beat endpoint {ep}"
                    );
                }
            }
        }
    }

    #[test]
    fn auto_rig_scaled_pelvis_root_quadruped_with_bowed_knees_and_48fps_transfer_passes_cleanly() {
        // Stress-tests real-world glTF skeleton traits (opaque IDs, cm->m 0.01 scale root,
        // rear pelvis root, multi-bone head/tail shifting raw mass CoM, ankle joints 4cm above
        // skinned sole mesh y=0.0, slight lateral X-bow in knees, 48fps fractional endpoints,
        // 0.90m approach + 0.485m retreat over 4.0s).
        let t1 = 73.0 / 48.0;
        let t2 = 107.0 / 48.0;
        let t3 = 128.0 / 48.0;
        let mut nodes = vec![
            // Skinned mesh carrier whose sole touches y = 0.0 (sets rig.ground_y = 0.0)
            json!({ "id": "m_skin", "parent": null, "translation": [0,0,0], "rotation": [0,0,0,1], "scale": [1,1,1], "mesh": 0, "skin": 0, "bounds_min": [-0.30, 0.0, -0.50], "bounds_max": [0.30, 0.95, 0.65] }),
            // cm-scaled Armature root at world origin
            json!({ "id": "a0", "parent": null, "translation": [0.0, 0.0, 0.0], "rotation": [0,0,0,1], "scale": [0.01, 0.01, 0.01] }),
            // Pelvis hub at rear (z = -25 cm, y = 62 cm)
            json!({ "id": "b_pelvis", "parent": "a0", "translation": [0.0, 62.0, -25.0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
            // Spine -> Chest hub at front (z = +25 cm -> +50 cm ahead of pelvis!)
            json!({ "id": "b_spine", "parent": "b_pelvis", "translation": [0.0, 2.0, 25.0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
            json!({ "id": "b_chest", "parent": "b_spine", "translation": [0.0, 2.0, 25.0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
            // Multi-bone neck & head forward of shoulders (shifts naive node-count CoM forward!)
            json!({ "id": "b_neck", "parent": "b_chest", "translation": [0.0, 12.0, 14.0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
            json!({ "id": "b_head", "parent": "b_neck", "translation": [0.0, 10.0, 12.0], "rotation": [0,0,0,1], "scale": [1,1,1], "tail_local": [0.0, 0.0, 14.0] }),
            // Multi-bone tail behind pelvis
            json!({ "id": "b_tail0", "parent": "b_pelvis", "translation": [0.0, 4.0, -14.0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
            json!({ "id": "b_tail1", "parent": "b_tail0", "translation": [0.0, 4.0, -16.0], "rotation": [0,0,0,1], "scale": [1,1,1], "tail_local": [0.0, 2.0, -14.0] }),
        ];
        // 4 articulated legs (front from b_chest, rear from b_pelvis), with 3cm lateral X-bow and ankle at y = 4cm!
        let leg_defs: [(&str, f64, f64); 4] = [
            ("b_chest", -18.0, 1.0),
            ("b_chest", 18.0, -1.0),
            ("b_pelvis", -18.0, 1.0),
            ("b_pelvis", 18.0, -1.0),
        ];
        for (li, &(hub, hx, bow_s)) in leg_defs.iter().enumerate() {
            let h_id = format!("l{li}_0");
            let k_id = format!("l{li}_1");
            let f_id = format!("l{li}_2");
            let hip_y_off = if hub == "b_chest" { -6.0 } else { -2.0 };
            nodes.push(json!({ "id": h_id, "parent": hub, "translation": [hx, hip_y_off, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1] }));
            // Slight lateral X-bow (3cm) so naive v_in x v_out would point along +Z roll!
            nodes.push(json!({ "id": k_id, "parent": h_id, "translation": [bow_s * 3.0, -28.0, 4.0], "rotation": [0,0,0,1], "scale": [1,1,1] }));
            // Ankle rests at y = 4 cm above ground_y = 0.0 (representing skinned paw thickness)
            nodes.push(json!({ "id": f_id, "parent": k_id, "translation": [-bow_s * 3.0, -28.0, -4.0], "rotation": [0,0,0,1], "scale": [1,1,1] }));
        }

        let rig_json = json!({ "id": "scaled_cm_quad", "facing": [0,0,1], "ground_y": 0.0, "nodes": nodes });
        let ar = auto_rig(&json!({ "op": "auto_rig", "source_digest": "9".repeat(64), "rig": rig_json })).unwrap();
        assert_eq!(ar["status"], "ok", "scaled quadruped auto_rig failed: {ar}");
        assert_eq!(ar["locomotion"], "legs");
        assert_eq!(ar["capabilities"]["support_chains"].as_array().unwrap().len(), 4);

        let perf = perform(&json!({
            "op": "perform",
            "duration_s": 4.0,
            "fps": 48,
            "rig": rig_json,
            "bindings": ar["bindings"],
            "capabilities": ar["capabilities"],
            "beats": [
                { "kind": "approach", "start_s": 0.0, "end_s": t1, "distance_m": 0.90 },
                { "kind": "pause_notice", "start_s": t1, "end_s": t2, "target": [0.0, 0.5, 2.2] },
                { "kind": "hesitate_recoil", "start_s": t2, "end_s": t3, "target": [0.0, 0.5, 2.2] },
                { "kind": "retreat", "start_s": t3, "end_s": 4.0, "distance_m": 0.485 }
            ]
        }))
        .unwrap();
        assert_eq!(perf["status"], "ok");
        for take in perf["takes"].as_array().unwrap() {
            assert_eq!(
                take["checks"]["passed"],
                true,
                "scaled quad 48fps failed: {} contacts: {} hints: {}",
                take["checks"],
                take["contacts"],
                ar["motion_hints"]
            );
            assert!(take["checks"]["max_stance_slip_mps"].as_f64().unwrap() <= 0.015);
            assert!(take["checks"]["max_cumulative_slip_m"].as_f64().unwrap() <= 0.02);
            assert_eq!(take["checks"]["max_bone_length_drift_m"].as_f64().unwrap(), 0.0);
        }
    }

    #[test]
    fn auto_rig_rotated_scaled_biped_walks_and_preserves_legged_prefix_on_revision() {
        // Real-world glTF biped: SceneRoot -> SkinnedMesh(skin:0) + Armature(rot +90 deg X, scale 0.01)
        // -> Pelvis -> 2 articulated 3-bone legs (with non-identity bone rotations, ankles 5cm above floor)
        // + Spine -> Head gaze + 2 elevated arms!
        let t1 = 73.0 / 48.0;
        let t2 = 107.0 / 48.0;
        let t3 = 128.0 / 48.0;
        let q_x90 = glam::DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2);
        let q_xn90 = glam::DQuat::from_rotation_x(-std::f64::consts::FRAC_PI_2);
        let q_arr = |q: glam::DQuat| [q.x, q.y, q.z, q.w];

        // Under Armature(rot +90X, scale 0.01): local +Z maps to world -Y, local +Y maps to world +Z!
        // Put Pelvis with inverse -90X so Pelvis frame is back to standard +Y up, +Z forward (classic Blender FBX->GLB!).
        let nodes = vec![
            json!({ "id": "s0", "parent": null, "translation": [0,0,0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
            json!({ "id": "m0", "parent": "s0", "translation": [0,0,0], "rotation": [0,0,0,1], "scale": [1,1,1], "mesh": 0, "skin": 0, "bounds_min": [-0.35, 0.0, -0.25], "bounds_max": [0.35, 1.70, 0.25] }),
            json!({ "id": "arm", "parent": "s0", "translation": [0,0,0], "rotation": q_arr(q_x90), "scale": [0.01, 0.01, 0.01] }),
            // In Armature local: (0, 0, -90) -> world (0, +0.90, 0)!
            json!({ "id": "pelvis", "parent": "arm", "translation": [0.0, 0.0, -90.0], "rotation": q_arr(q_xn90), "scale": [1,1,1] }),
            // Spine -> Chest -> Head (elevated forward gaze!) + Arms
            json!({ "id": "spine", "parent": "pelvis", "translation": [0.0, 28.0, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
            json!({ "id": "chest", "parent": "spine", "translation": [0.0, 24.0, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
            json!({ "id": "head", "parent": "chest", "translation": [0.0, 20.0, 4.0], "rotation": [0,0,0,1], "scale": [1,1,1], "tail_local": [0.0, 12.0, 8.0] }),
            json!({ "id": "arm_l", "parent": "chest", "translation": [-22.0, 6.0, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1], "tail_local": [-6.0, -32.0, 0.0] }),
            json!({ "id": "arm_r", "parent": "chest", "translation": [22.0, 6.0, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1], "tail_local": [6.0, -32.0, 0.0] }),
            // Left leg (3 bones, ankles at world y = 0.05 m above mesh sole y = 0.0)
            json!({ "id": "hip_l", "parent": "pelvis", "translation": [-12.0, -5.0, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
            json!({ "id": "knee_l", "parent": "hip_l", "translation": [0.0, -40.0, 3.0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
            json!({ "id": "foot_l", "parent": "knee_l", "translation": [0.0, -40.0, -3.0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
            // Right leg
            json!({ "id": "hip_r", "parent": "pelvis", "translation": [12.0, -5.0, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
            json!({ "id": "knee_r", "parent": "hip_r", "translation": [0.0, -40.0, 3.0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
            json!({ "id": "foot_r", "parent": "knee_r", "translation": [0.0, -40.0, -3.0], "rotation": [0,0,0,1], "scale": [1,1,1] }),
        ];
        let rig_json = json!({ "id": "opaque_biped_rot_cm", "facing": [0,0,1], "ground_y": 0.0, "nodes": nodes });
        let ar = auto_rig(&json!({ "op": "auto_rig", "source_digest": "8".repeat(64), "rig": rig_json })).unwrap();
        assert_eq!(ar["status"], "ok", "biped auto_rig failed: {ar}");
        assert_eq!(ar["locomotion"], "legs");
        assert_eq!(ar["capabilities"]["support_chains"].as_array().unwrap().len(), 2);

        let beats_v1 = json!([
            { "kind": "approach", "start_s": 0.0, "end_s": t1, "distance_m": 0.90 },
            { "kind": "pause_notice", "start_s": t1, "end_s": t2, "target": [0.4, 0.2, 2.2] },
            { "kind": "hesitate_recoil", "start_s": t2, "end_s": t3, "target": [0.4, 0.2, 2.2] },
            { "kind": "retreat", "start_s": t3, "end_s": 4.0, "distance_m": 0.485 }
        ]);
        let p1 = perform(&json!({
            "op": "perform",
            "duration_s": 4.0,
            "fps": 48,
            "rig": rig_json,
            "bindings": ar["bindings"],
            "capabilities": ar["capabilities"],
            "beats": beats_v1
        }))
        .unwrap();
        assert_eq!(p1["status"], "ok");
        for take in p1["takes"].as_array().unwrap() {
            assert_eq!(
                take["checks"]["passed"],
                true,
                "biped 48fps failed: {} contacts: {} hints: {}",
                take["checks"],
                take["contacts"],
                ar["motion_hints"]
            );
            assert!(take["checks"]["max_stance_slip_mps"].as_f64().unwrap() <= 0.015);
            assert!(take["checks"]["max_cumulative_slip_m"].as_f64().unwrap() <= 0.02);
            assert_eq!(take["checks"]["max_bone_length_drift_m"].as_f64().unwrap(), 0.0);
        }

        // Revise later beats AFTER t1 and verify bit-for-bit causal prefix invariance for t <= t1!
        let beats_v2 = json!([
            { "kind": "approach", "start_s": 0.0, "end_s": t1, "distance_m": 0.90 },
            { "kind": "pause_notice", "start_s": t1, "end_s": 2.4, "target": [-0.8, 2.2, 1.8] },
            { "kind": "retreat", "start_s": 2.4, "end_s": 4.0, "distance_m": 0.70 }
        ]);
        let p2 = perform(&json!({
            "op": "perform",
            "duration_s": 4.0,
            "fps": 48,
            "rig": rig_json,
            "bindings": ar["bindings"],
            "capabilities": ar["capabilities"],
            "beats": beats_v2
        }))
        .unwrap();
        assert_eq!(p2["status"], "ok");
        let trs1 = p1["takes"][0]["tracks"].as_array().unwrap();
        let trs2 = p2["takes"][0]["tracks"].as_array().unwrap();
        for t_a in trs1 {
            let t_b = trs2
                .iter()
                .find(|x| x["node"] == t_a["node"] && x["path"] == t_a["path"])
                .unwrap();
            let ts1 = t_a["times"].as_array().unwrap();
            let vs1 = t_a["values"].as_array().unwrap();
            let ts2 = t_b["times"].as_array().unwrap();
            let vs2 = t_b["values"].as_array().unwrap();
            for (k, tv) in ts1.iter().enumerate() {
                if tv.as_f64().unwrap() <= t1 + 1e-6 {
                    assert_eq!(ts2[k], *tv, "legged prefix timestamp drift on {}", t_a["node"]);
                    assert_eq!(vs2[k], vs1[k], "legged prefix value drift at t={} on {}", tv, t_a["node"]);
                }
            }
        }
    }

    #[test]
    fn fit_support_zeroes_rigid_wheel_floor_dip_and_corrects_tilted_leg_soles_without_xz_slip() {
        use crate::types::{CompiledRig, LocalTrs, RigInput};

        // Helper: reconstruct per-frame world transforms from emitted local glTF tracks
        let eval_min_vertex_y = |rig_json: &Value, take: &Value, node_ids: &[&str]| -> f64 {
            let rig_in: RigInput = serde_json::from_value(rig_json.clone()).unwrap();
            let rig = CompiledRig::compile(&rig_in).unwrap();
            let tracks = take["tracks"].as_array().unwrap();
            let nf = tracks[0]["times"].as_array().unwrap().len();
            let mut min_y = f64::INFINITY;
            for fi in 0..nf {
                let mut locals = rig.rest_local.clone();
                for tr in tracks {
                    let nid = tr["node"].as_str().unwrap();
                    let Some(&idx) = rig.index_by_id.get(nid) else { continue };
                    let v = tr["values"][fi].as_array().unwrap();
                    match tr["path"].as_str().unwrap() {
                        "translation" => {
                            locals[idx].t = DVec3::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap());
                        }
                        "rotation" => {
                            locals[idx].r = glam::DQuat::from_xyzw(
                                v[0].as_f64().unwrap(),
                                v[1].as_f64().unwrap(),
                                v[2].as_f64().unwrap(),
                                v[3].as_f64().unwrap(),
                            )
                            .normalize();
                        }
                        "scale" => {
                            locals[idx].s = DVec3::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap());
                        }
                        _ => {}
                    }
                }
                let world = rig.fk_world(&locals, LocalTrs::default());
                for &nid in node_ids {
                    let idx = rig.index_by_id[nid];
                    for p in rig.node_local_points(idx) {
                        let wy = world[idx].transform_point(DVec3::from_array(*p)).y;
                        min_y = min_y.min(wy);
                    }
                }
            }
            min_y
        };

        // 1. Rigid wheeled rover without suspension: ZERO pitch/bounce floor dip across all beats!
        let wheel_pts = make_cylinder_wheel_vertices(0.15, 0.04, 24);
        let rover_rig = json!({
            "id": "rigid_wheel_floor_check",
            "facing": [0, 0, 1],
            "ground_y": 0.0,
            "nodes": [
                { "id": "body", "parent": null, "translation": [0.0, 0.25, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1], "bounds_min": [-0.25,-0.08,-0.32], "bounds_max": [0.25,0.08,0.32] },
                { "id": "w0", "parent": "body", "translation": [-0.28, -0.10, 0.24], "rotation": [0,0,0,1], "scale": [1,1,1], "vertices": wheel_pts },
                { "id": "w1", "parent": "body", "translation": [0.28, -0.10, 0.24], "rotation": [0,0,0,1], "scale": [1,1,1], "vertices": wheel_pts },
                { "id": "w2", "parent": "body", "translation": [-0.28, -0.10, -0.24], "rotation": [0,0,0,1], "scale": [1,1,1], "vertices": wheel_pts },
                { "id": "w3", "parent": "body", "translation": [0.28, -0.10, -0.24], "rotation": [0,0,0,1], "scale": [1,1,1], "vertices": wheel_pts }
            ]
        });
        let ar_w = auto_rig(&json!({ "op": "auto_rig", "source_digest": "7".repeat(64), "rig": rover_rig })).unwrap();
        assert_eq!(ar_w["status"], "ok");
        let perf_w = perform(&json!({
            "op": "perform",
            "duration_s": 3.0,
            "fps": 30,
            "fit_support": true,
            "rig": rover_rig,
            "bindings": ar_w["bindings"],
            "capabilities": ar_w["capabilities"],
            "beats": [
                { "kind": "approach", "start_s": 0.0, "end_s": 1.1, "distance_m": 0.90 },
                { "kind": "pause_notice", "start_s": 1.1, "end_s": 1.8, "target": [0.2, 0.1, 2.0] },
                { "kind": "hesitate_recoil", "start_s": 1.8, "end_s": 2.2 },
                { "kind": "retreat", "start_s": 2.2, "end_s": 3.0, "distance_m": 0.50 }
            ]
        }))
        .unwrap();
        assert_eq!(perf_w["status"], "ok");
        for take in perf_w["takes"].as_array().unwrap() {
            assert_eq!(take["checks"]["passed"], true);
            let min_wheel_y = eval_min_vertex_y(&rover_rig, take, &["w0", "w1", "w2", "w3"]);
            assert!(
                min_wheel_y >= -0.0005,
                "rigid wheel vertices dipped below floor: min_wheel_y = {min_wheel_y}"
            );
        }

        // 2. Rigid-foot 4-legged walker with wide 16 cm flat sole vertices on every foot tip:
        //    fit_support:false dips > 10 mm when lower leg tilts; fit_support:true eliminates dip
        //    without violating XZ stance slip or bone lengths!
        let sole_pts: Vec<[f64; 3]> = vec![
            [-0.04, 0.0, -0.08],
            [0.04, 0.0, -0.08],
            [-0.04, 0.0, 0.08],
            [0.04, 0.0, 0.08],
            [-0.04, 0.04, -0.08],
            [0.04, 0.04, 0.08],
        ];
        let mut nodes = vec![
            json!({ "id": "b0", "parent": null, "translation": [0.0, 0.50, 0.0], "rotation": [0,0,0,1], "scale": [1,1,1], "mass_kg": 4.0 }),
        ];
        let hips = [(-0.20, 0.24), (0.20, 0.24), (-0.20, -0.24), (0.20, -0.24)];
        let mut foot_ids = Vec::new();
        for (li, &(hx, hz)) in hips.iter().enumerate() {
            let h = format!("h{li}");
            let k = format!("k{li}");
            let f = format!("f{li}");
            foot_ids.push(f.clone());
            nodes.push(json!({ "id": h, "parent": "b0", "translation": [hx, -0.02, hz], "rotation": [0,0,0,1], "scale": [1,1,1] }));
            nodes.push(json!({ "id": k, "parent": h, "translation": [0.0, -0.24, 0.05], "rotation": [0,0,0,1], "scale": [1,1,1] }));
            nodes.push(json!({ "id": f, "parent": k, "translation": [0.0, -0.24, -0.05], "rotation": [0,0,0,1], "scale": [1,1,1], "vertices": sole_pts }));
        }
        let leg_rig = json!({ "id": "flat_sole_walker", "facing": [0,0,1], "ground_y": 0.0, "nodes": nodes });
        let ar_l = auto_rig(&json!({ "op": "auto_rig", "source_digest": "6".repeat(64), "rig": leg_rig })).unwrap();
        assert_eq!(ar_l["status"], "ok");
        let beats = json!([
            { "kind": "approach", "start_s": 0.0, "end_s": 1.4, "distance_m": 0.55 },
            { "kind": "pause_notice", "start_s": 1.4, "end_s": 2.0 },
            { "kind": "retreat", "start_s": 2.0, "end_s": 3.0, "distance_m": 0.30 }
        ]);
        let f_refs: Vec<&str> = foot_ids.iter().map(|s| s.as_str()).collect();

        // Baseline without fit_support: wide rigid sole dips meaningfully below ground when tilted
        let perf_raw = perform(&json!({
            "op": "perform",
            "duration_s": 3.0,
            "fps": 30,
            "fit_support": false,
            "rig": leg_rig,
            "bindings": ar_l["bindings"],
            "capabilities": ar_l["capabilities"],
            "beats": beats
        }))
        .unwrap();
        let raw_min_y = eval_min_vertex_y(&leg_rig, &perf_raw["takes"][0], &f_refs);
        assert!(
            raw_min_y < -0.008,
            "test fixture should exhibit > 8mm tilted-sole dip without fit_support, got {raw_min_y}"
        );

        // With fit_support: true -> Y-only iterative sole correction eliminates penetration with zero XZ slip!
        let perf_fit = perform(&json!({
            "op": "perform",
            "duration_s": 3.0,
            "fps": 30,
            "fit_support": true,
            "rig": leg_rig,
            "bindings": ar_l["bindings"],
            "capabilities": ar_l["capabilities"],
            "beats": beats
        }))
        .unwrap();
        assert_eq!(perf_fit["status"], "ok");
        for take in perf_fit["takes"].as_array().unwrap() {
            assert_eq!(take["checks"]["passed"], true, "fit_support checks: {}", take["checks"]);
            assert!(take["checks"]["max_stance_slip_mps"].as_f64().unwrap() <= 0.015);
            assert_eq!(take["checks"]["max_bone_length_drift_m"].as_f64().unwrap(), 0.0);
            let fit_min_y = eval_min_vertex_y(&leg_rig, take, &f_refs);
            assert!(
                fit_min_y >= -0.001,
                "fit_support sole vertices still penetrated floor: fit_min_y = {fit_min_y} (raw was {raw_min_y})"
            );
        }
    }

    // --- Organic Auto-Rigging Geometry Builders & Verification Tests (bd-organic-1220) ---

    fn build_uv_sphere(center: DVec3, radii: DVec3, stacks: usize, slices: usize) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        for i in 0..=stacks {
            let phi = std::f64::consts::PI * (i as f64) / (stacks as f64);
            let sp = phi.sin();
            let cp = phi.cos();
            for j in 0..slices {
                let theta = 2.0 * std::f64::consts::PI * (j as f64) / (slices as f64);
                let p = center + DVec3::new(radii.x * sp * theta.cos(), radii.y * cp, radii.z * sp * theta.sin());
                verts.push(p.to_array());
            }
        }
        for i in 0..stacks {
            for j in 0..slices {
                let jn = (j + 1) % slices;
                let a = (i * slices + j) as u32;
                let b = (i * slices + jn) as u32;
                let c = ((i + 1) * slices + j) as u32;
                let d = ((i + 1) * slices + jn) as u32;
                tris.push([a, c, b]);
                tris.push([b, c, d]);
            }
        }
        (verts, tris)
    }

    fn build_tapered_capsule(
        a: DVec3,
        b: DVec3,
        r_a: f64,
        r_b: f64,
        rings: usize,
        segs: usize,
    ) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let axis = (b - a).normalize_or_zero();
        let ref_v = if axis.y.abs() < 0.85 { DVec3::Y } else { DVec3::X };
        let u_ax = axis.cross(ref_v).normalize();
        let v_ax = axis.cross(u_ax).normalize();
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        // Start cap center
        verts.push((a - axis * (0.4 * r_a)).to_array());
        for i in 0..=rings {
            let t = (i as f64) / (rings as f64);
            let c = a.lerp(b, t);
            let r = r_a + (r_b - r_a) * t;
            for j in 0..segs {
                let ang = 2.0 * std::f64::consts::PI * (j as f64) / (segs as f64);
                let p = c + (u_ax * ang.cos() + v_ax * ang.sin()) * r;
                verts.push(p.to_array());
            }
        }
        let end_cap = verts.len() as u32;
        verts.push((b + axis * (0.4 * r_b)).to_array());
        for j in 0..segs {
            let jn = (j + 1) % segs;
            tris.push([0, (1 + jn) as u32, (1 + j) as u32]);
        }
        for i in 0..rings {
            let row0 = 1 + i * segs;
            let row1 = 1 + (i + 1) * segs;
            for j in 0..segs {
                let jn = (j + 1) % segs;
                let v00 = (row0 + j) as u32;
                let v01 = (row0 + jn) as u32;
                let v10 = (row1 + j) as u32;
                let v11 = (row1 + jn) as u32;
                tris.push([v00, v01, v10]);
                tris.push([v01, v11, v10]);
            }
        }
        let last_row = 1 + rings * segs;
        for j in 0..segs {
            let jn = (j + 1) % segs;
            tris.push([end_cap, (last_row + j) as u32, (last_row + jn) as u32]);
        }
        (verts, tris)
    }

    fn build_box_mesh(min_p: DVec3, max_p: DVec3) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let v = vec![
            [min_p.x, min_p.y, min_p.z],
            [max_p.x, min_p.y, min_p.z],
            [max_p.x, max_p.y, min_p.z],
            [min_p.x, max_p.y, min_p.z],
            [min_p.x, min_p.y, max_p.z],
            [max_p.x, min_p.y, max_p.z],
            [max_p.x, max_p.y, max_p.z],
            [min_p.x, max_p.y, max_p.z],
        ];
        let t = vec![
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ];
        (v, t)
    }

    fn capsule_sdf(p: DVec3, a: DVec3, b: DVec3, r: f64) -> f64 {
        let ab = b - a;
        let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
        (p - (a + ab * t)).length() - r
    }

    /// Build a genuine single-surface watertight fused organic character mesh via voxel-boundary
    /// surface extraction on a smooth-union capsule SDF + Laplacian smoothing (1 single manifold!).
    fn build_fused_sdf_character_mesh(rotate_y_rad: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let sdf = |p: DVec3| -> f64 {
            let smin = |a: f64, b: f64, k: f64| -> f64 {
                let h = (k - (a - b).abs()).max(0.0) / k;
                a.min(b) - h * h * k * 0.25
            };
            // Torso (pelvis to chest)
            let torso = capsule_sdf(p, DVec3::new(0.0, 0.56, 0.0), DVec3::new(0.0, 0.88, 0.0), 0.145);
            // Neck + Head
            let neck = capsule_sdf(p, DVec3::new(0.0, 0.88, 0.0), DVec3::new(0.0, 1.06, 0.0), 0.068);
            let head = (p - DVec3::new(0.0, 1.15, 0.02)).length() - 0.125;
            // Two arms extending outward & slightly down
            let arm_l = capsule_sdf(p, DVec3::new(-0.14, 0.86, 0.0), DVec3::new(-0.48, 0.72, 0.02), 0.052);
            let arm_r = capsule_sdf(p, DVec3::new(0.14, 0.86, 0.0), DVec3::new(0.48, 0.72, 0.02), 0.052);
            // Two CLOSE parallel legs (guaranteed clean 2-voxel separation ~3.2 cm gap in Euclidean space!)
            let leg_l = capsule_sdf(p, DVec3::new(-0.088, 0.54, 0.0), DVec3::new(-0.088, 0.06, 0.0), 0.064);
            let leg_r = capsule_sdf(p, DVec3::new(0.088, 0.54, 0.0), DVec3::new(0.088, 0.06, 0.0), 0.064);
            // Rear tail
            let tail = capsule_sdf(p, DVec3::new(0.0, 0.56, -0.10), DVec3::new(0.0, 0.62, -0.34), 0.038);

            let mut d = smin(torso, neck, 0.04);
            d = smin(d, head, 0.03);
            d = smin(d, arm_l, 0.035);
            d = smin(d, arm_r, 0.035);
            // Hard min between left & right legs so they stay topologically separated by the air gap!
            let legs = leg_l.min(leg_r);
            d = smin(d, legs, 0.02);
            d = smin(d, tail, 0.025);
            d
        };

        let h = 0.028f64;
        let ox = -0.588f64;
        let oy = -0.04f64;
        let oz = -0.44f64;
        let nx = 42usize;
        let ny = 50usize;
        let nz = 24usize;
        let idx3 = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;
        let mut solid = vec![false; nx * ny * nz];
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let p = DVec3::new(
                        ox + (ix as f64 + 0.5) * h,
                        oy + (iy as f64 + 0.5) * h,
                        oz + (iz as f64 + 0.5) * h,
                    );
                    solid[idx3(ix, iy, iz)] = sdf(p) <= 0.0;
                }
            }
        }

        let mut v_map: std::collections::HashMap<(usize, usize, usize), u32> = std::collections::HashMap::new();
        let mut verts: Vec<DVec3> = Vec::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        let mut get_v = |gx: usize, gy: usize, gz: usize| -> u32 {
            *v_map.entry((gx, gy, gz)).or_insert_with(|| {
                let id = verts.len() as u32;
                verts.push(DVec3::new(ox + (gx as f64) * h, oy + (gy as f64) * h, oz + (gz as f64) * h));
                id
            })
        };

        let is_in = |ix: isize, iy: isize, iz: isize| -> bool {
            if ix < 0 || iy < 0 || iz < 0 || ix >= nx as isize || iy >= ny as isize || iz >= nz as isize {
                false
            } else {
                solid[idx3(ix as usize, iy as usize, iz as usize)]
            }
        };

        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    if !solid[idx3(ix, iy, iz)] {
                        continue;
                    }
                    let (x, y, z) = (ix as isize, iy as isize, iz as isize);
                    // +X face
                    if !is_in(x + 1, y, z) {
                        let q = [get_v(ix + 1, iy, iz), get_v(ix + 1, iy + 1, iz), get_v(ix + 1, iy + 1, iz + 1), get_v(ix + 1, iy, iz + 1)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    // -X face
                    if !is_in(x - 1, y, z) {
                        let q = [get_v(ix, iy, iz), get_v(ix, iy, iz + 1), get_v(ix, iy + 1, iz + 1), get_v(ix, iy + 1, iz)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    // +Y face
                    if !is_in(x, y + 1, z) {
                        let q = [get_v(ix, iy + 1, iz), get_v(ix, iy + 1, iz + 1), get_v(ix + 1, iy + 1, iz + 1), get_v(ix + 1, iy + 1, iz)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    // -Y face
                    if !is_in(x, y - 1, z) {
                        let q = [get_v(ix, iy, iz), get_v(ix + 1, iy, iz), get_v(ix + 1, iy, iz + 1), get_v(ix, iy, iz + 1)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    // +Z face
                    if !is_in(x, y, z + 1) {
                        let q = [get_v(ix, iy, iz + 1), get_v(ix + 1, iy, iz + 1), get_v(ix + 1, iy + 1, iz + 1), get_v(ix, iy + 1, iz + 1)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    // -Z face
                    if !is_in(x, y, z - 1) {
                        let q = [get_v(ix, iy, iz), get_v(ix, iy + 1, iz), get_v(ix + 1, iy + 1, iz), get_v(ix + 1, iy, iz)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                }
            }
        }

        // 4 smoothing passes so the voxel boundary becomes a smooth organic surface
        let nv = verts.len();
        let mut adj = vec![Vec::new(); nv];
        for t in &tris {
            for &(a, b) in &[(t[0] as usize, t[1] as usize), (t[1] as usize, t[2] as usize), (t[2] as usize, t[0] as usize)] {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
        for _ in 0..4 {
            let prev = verts.clone();
            for i in 0..nv {
                if adj[i].is_empty() {
                    continue;
                }
                let mut sum = DVec3::ZERO;
                for &nb in &adj[i] {
                    sum += prev[nb];
                }
                let mean = sum / (adj[i].len() as f64);
                verts[i] = prev[i].lerp(mean, 0.45);
            }
        }

        let rot = glam::DQuat::from_rotation_y(rotate_y_rad);
        let out_v: Vec<[f64; 3]> = verts.into_iter().map(|p| (rot * p).to_array()).collect();
        (out_v, tris)
    }

    /// Evaluate Linear Blend Skinning on world vertices under a local-rotation pose map `joint_rotations`.
    fn apply_lbs_pose(
        joints_json: &[Value],
        verts: &[[f64; 3]],
        v_joints: &[Value],
        v_weights: &[Value],
        local_rots: &std::collections::HashMap<String, glam::DQuat>,
    ) -> Vec<DVec3> {
        let nj = joints_json.len();
        let mut rest_pos = vec![DVec3::ZERO; nj];
        let mut parent_idx: Vec<Option<usize>> = vec![None; nj];
        let mut id_map = std::collections::HashMap::new();
        for (i, j) in joints_json.iter().enumerate() {
            let id = j["id"].as_str().unwrap().to_string();
            let p = j["position"].as_array().unwrap();
            rest_pos[i] = DVec3::new(p[0].as_f64().unwrap(), p[1].as_f64().unwrap(), p[2].as_f64().unwrap());
            id_map.insert(id, i);
        }
        for (i, j) in joints_json.iter().enumerate() {
            if let Some(pid) = j["parent"].as_str() {
                parent_idx[i] = Some(id_map[pid]);
            }
        }
        let mut world_pos = vec![DVec3::ZERO; nj];
        let mut world_rot = vec![glam::DQuat::IDENTITY; nj];
        for i in 0..nj {
            let id = joints_json[i]["id"].as_str().unwrap();
            let lr = local_rots.get(id).copied().unwrap_or(glam::DQuat::IDENTITY);
            if let Some(p) = parent_idx[i] {
                let rel_t = rest_pos[i] - rest_pos[p];
                world_pos[i] = world_pos[p] + world_rot[p] * rel_t;
                world_rot[i] = (world_rot[p] * lr).normalize();
            } else {
                world_pos[i] = rest_pos[i];
                world_rot[i] = lr;
            }
        }
        let mut out = Vec::with_capacity(verts.len());
        for vi in 0..verts.len() {
            let p = DVec3::from_array(verts[vi]);
            let j4 = v_joints[vi].as_array().unwrap();
            let w4 = v_weights[vi].as_array().unwrap();
            let mut acc = DVec3::ZERO;
            for k in 0..4 {
                let w = w4[k].as_f64().unwrap();
                if w > 0.0 {
                    let ji = j4[k].as_u64().unwrap() as usize;
                    let skin_p = world_pos[ji] + world_rot[ji] * (p - rest_pos[ji]);
                    acc += skin_p * w;
                }
            }
            out.push(acc);
        }
        out
    }

    #[test]
    fn organic_rig_fused_one_surface_character_extracts_compact_skeleton_and_zero_cross_limb_leak() {
        // Rotate 90 deg into profile (+X facing) to prove zero anatomical +Z assumption!
        let (mut verts, mut tris) = build_fused_sdf_character_mesh(std::f64::consts::FRAC_PI_2);
        // Split a UV seam by duplicating triangles with z > 0.0 into duplicate coincident vertices
        let orig_nv = verts.len();
        let mut dup_pairs: Vec<(usize, usize)> = Vec::new();
        let mut split_map: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for tri in &mut tris {
            let c_z = (verts[tri[0] as usize][2] + verts[tri[1] as usize][2] + verts[tri[2] as usize][2]) / 3.0;
            if c_z > 0.0 {
                for idx in tri.iter_mut() {
                    let old_i = *idx;
                    let new_i = *split_map.entry(old_i).or_insert_with(|| {
                        let nid = verts.len() as u32;
                        verts.push(verts[old_i as usize]);
                        dup_pairs.push((old_i as usize, nid as usize));
                        nid
                    });
                    *idx = new_i;
                }
            }
        }
        assert!(verts.len() > orig_nv && !dup_pairs.is_empty(), "expected UV seam duplicates");

        let res = perform(&json!({
            "op": "organic_rig",
            "source_digest": "a".repeat(64),
            "meshes": [{ "id": "m_fused", "vertices": verts, "triangles": tris }],
            "view_axis": [0, 0, 1],
            "up": [0, 1, 0]
        }))
        .unwrap();
        assert_eq!(res["schema"], "bluedraft.organic-rig.v1");
        assert_eq!(res["status"], "ok", "fused organic_rig failed: {res}");

        let joints = res["joints"].as_array().unwrap();
        assert!(
            (10..=26).contains(&joints.len()),
            "expected compact 10..=26 joints, got {}: {:?}",
            joints.len(),
            joints
        );
        // Verify single root at index 0 & strict parent-first topological ordering
        assert!(joints[0]["parent"].is_null());
        let mut seen = std::collections::HashMap::new();
        seen.insert(joints[0]["id"].as_str().unwrap().to_string(), 0usize);
        for (i, j) in joints.iter().enumerate().skip(1) {
            let pid = j["parent"].as_str().expect("non-root must have parent");
            let p_idx = *seen.get(pid).expect("parent must precede child (parent-first order)");
            assert!(p_idx < i);
            let p_pos = DVec3::new(
                joints[p_idx]["position"][0].as_f64().unwrap(),
                joints[p_idx]["position"][1].as_f64().unwrap(),
                joints[p_idx]["position"][2].as_f64().unwrap(),
            );
            let c_pos = DVec3::new(
                j["position"][0].as_f64().unwrap(),
                j["position"][1].as_f64().unwrap(),
                j["position"][2].as_f64().unwrap(),
            );
            assert!((c_pos - p_pos).length() >= 0.015, "zero/degenerate bone length on {}", j["id"]);
            seen.insert(j["id"].as_str().unwrap().to_string(), i);
        }

        // Verify diagnostics: 1 structural component, 0 seam diff, 0 cross-limb leak, exact sum-to-1
        assert_eq!(res["diagnostics"]["structural_component_count"], 1);
        assert_eq!(res["diagnostics"]["max_seam_weight_diff"].as_f64().unwrap(), 0.0);
        assert!(res["diagnostics"]["max_weight_sum_err"].as_f64().unwrap() <= 1e-6);
        assert_eq!(res["diagnostics"]["cross_limb_leak_max"].as_f64().unwrap(), 0.0);

        let m_out = &res["meshes"][0];
        assert_eq!(m_out["id"], "m_fused");
        let mj = m_out["joints"].as_array().unwrap();
        let mw = m_out["weights"].as_array().unwrap();
        assert_eq!(mj.len(), verts.len());
        assert_eq!(mw.len(), verts.len());

        // Seam coherence check: every duplicated UV-seam pair has identical weights
        for &(a, b) in &dup_pairs {
            assert_eq!(mj[a], mj[b], "UV seam joint index mismatch");
            assert_eq!(mw[a], mw[b], "UV seam weight mismatch");
        }

        // Verify smooth blending (no pure hard Voronoi cuts: meaningful fraction of vertices have >= 2 non-zero weights!)
        let multi_weight_count = mw
            .iter()
            .filter(|w| w.as_array().unwrap()[1].as_f64().unwrap() > 0.05)
            .count();
        assert!(
            multi_weight_count > verts.len() / 12,
            "weights look like hard cuts: only {multi_weight_count}/{} vertices blended",
            verts.len()
        );

        // Pose-deformation LBS check: bend one hindlimb 45 deg and verify:
        // (1) opposite close leg (1.6 cm gap!) suffers ZERO pull (< 1 mm!),
        // (2) UV seam stays closed (0.0000 m gap!),
        // (3) active leg actually moves meaningfully!
        let hind_uppers: Vec<String> = joints
            .iter()
            .filter(|j| j["role"] == "hindlimb_upper")
            .map(|j| j["id"].as_str().unwrap().to_string())
            .collect();
        assert!(hind_uppers.len() >= 2, "expected >= 2 hindlimbs, got {:?}", hind_uppers);
        let moving_leg_id = hind_uppers[0].clone();
        let moving_idx = seen[&moving_leg_id];
        let moving_side_z = joints[moving_idx]["position"][2].as_f64().unwrap().signum();

        let mut pose = std::collections::HashMap::new();
        pose.insert(moving_leg_id, glam::DQuat::from_rotation_z(0.75));
        let posed = apply_lbs_pose(joints, &verts, mj, mw, &pose);

        for &(a, b) in &dup_pairs {
            assert!(
                (posed[a] - posed[b]).length() < 1e-6,
                "UV seam cracked during LBS deformation!"
            );
        }
        let mut opp_calf_max_drift = 0.0f64;
        let mut worst_opp_info = String::new();
        let mut active_calf_max_move = 0.0f64;
        for (vi, v) in verts.iter().enumerate() {
            // Calf region: y in [0.08, 0.34] (rotated 90 deg Y -> legs separate along Z!)
            if v[1] >= 0.08 && v[1] <= 0.34 {
                let disp = (posed[vi] - DVec3::from_array(*v)).length();
                if v[2] * moving_side_z < -0.02 {
                    if disp > opp_calf_max_drift {
                        opp_calf_max_drift = disp;
                        worst_opp_info = format!("v={:?} mj={} mw={} moving_idx={moving_idx}", v, mj[vi], mw[vi]);
                    }
                } else if v[2] * moving_side_z > 0.02 {
                    active_calf_max_move = active_calf_max_move.max(disp);
                }
            }
        }
        assert!(
            active_calf_max_move > 0.12,
            "active leg barely moved under 43-deg pose: {active_calf_max_move}"
        );
        assert!(
            opp_calf_max_drift < 1e-4,
            "cross-limb leak pulled stationary close leg by {opp_calf_max_drift} m! ({worst_opp_info}) joints={:?}",
            joints
        );
    }

    #[test]
    fn organic_rig_segmented_profile_mascot_binds_eyes_and_smile_without_eye_limbs_and_rigs_ears_limbs_tail() {
        // Asymmetric airborne mascot in profile (+X facing, floating above ground),
        // segmented across opaque mesh IDs p0..p13:
        // torso, head, 2 long ears, 2 forelimbs, 2 hindlimbs, small trailing tail,
        // PLUS 2 detached eyeballs, 2 detached pupils, and 1 detached curved flat smile inlay!
        let mut meshes_json = Vec::new();
        let mut raw_meshes: Vec<(String, Vec<[f64; 3]>, Vec<[u32; 3]>)> = Vec::new();
        let mut push_m = |id: &str, (v, t): (Vec<[f64; 3]>, Vec<[u32; 3]>)| {
            meshes_json.push(json!({ "id": id, "vertices": v, "triangles": t }));
            raw_meshes.push((id.to_string(), v, t));
        };

        // p0: torso (airborne, angled slightly in profile along +X)
        push_m("p0", build_tapered_capsule(DVec3::new(-0.18, 0.58, 0.0), DVec3::new(0.14, 0.68, 0.0), 0.15, 0.16, 8, 14));
        // p1: head (front/upper along +X)
        push_m("p1", build_uv_sphere(DVec3::new(0.28, 0.88, 0.0), DVec3::new(0.14, 0.135, 0.13), 10, 16));
        // p2, p3: TWO LONG EARS attached to top of head
        let ear0_tip = DVec3::new(0.08, 1.38, 0.16);
        let ear1_tip = DVec3::new(0.08, 1.38, -0.16);
        push_m("p2", build_tapered_capsule(DVec3::new(0.24, 0.99, 0.07), ear0_tip, 0.044, 0.024, 8, 10));
        push_m("p3", build_tapered_capsule(DVec3::new(0.24, 0.99, -0.07), ear1_tip, 0.044, 0.024, 8, 10));
        // p4, p5: TWO FORELIMBS
        push_m("p4", build_tapered_capsule(DVec3::new(0.12, 0.62, 0.13), DVec3::new(0.28, 0.42, 0.22), 0.048, 0.032, 7, 10));
        push_m("p5", build_tapered_capsule(DVec3::new(0.12, 0.62, -0.13), DVec3::new(0.28, 0.42, -0.22), 0.048, 0.032, 7, 10));
        // p6, p7: TWO HINDLIMBS
        push_m("p6", build_tapered_capsule(DVec3::new(-0.14, 0.54, 0.12), DVec3::new(-0.24, 0.24, 0.20), 0.055, 0.036, 7, 10));
        push_m("p7", build_tapered_capsule(DVec3::new(-0.14, 0.54, -0.12), DVec3::new(-0.24, 0.24, -0.20), 0.055, 0.036, 7, 10));
        // p8: SMALL TRAILING TAIL
        let tail_tip = DVec3::new(-0.42, 0.70, 0.0);
        push_m("p8", build_tapered_capsule(DVec3::new(-0.26, 0.61, 0.0), tail_tip, 0.036, 0.018, 6, 10));
        // p9, p10: TWO DETACHED EYEBALLS (flush/embedded on head face!)
        push_m("p9", build_uv_sphere(DVec3::new(0.39, 0.91, 0.055), DVec3::splat(0.030), 6, 10));
        push_m("p10", build_uv_sphere(DVec3::new(0.39, 0.91, -0.055), DVec3::splat(0.030), 6, 10));
        // p11, p12: TWO DETACHED PUPILS
        push_m("p11", build_uv_sphere(DVec3::new(0.415, 0.91, 0.055), DVec3::splat(0.013), 5, 8));
        push_m("p12", build_uv_sphere(DVec3::new(0.415, 0.91, -0.055), DVec3::splat(0.013), 5, 8));
        // p13: DETACHED FLAT SMILE INLAY on lower face
        push_m("p13", build_box_mesh(DVec3::new(0.395, 0.815, -0.055), DVec3::new(0.408, 0.835, 0.055)));

        let res = organic_rig(&json!({
            "op": "organic_rig",
            "source_digest": "b".repeat(64),
            "meshes": meshes_json,
            "view_axis": [0, 0, 1],
            "up": [0, 1, 0]
        }))
        .unwrap();
        assert_eq!(res["status"], "ok", "segmented mascot organic_rig failed: {res}");

        let joints = res["joints"].as_array().unwrap();
        assert!(
            (10..=26).contains(&joints.len()),
            "expected 10..=26 joints, got {}: {:?}",
            joints.len(),
            joints
        );
        // Verify exact origin-index agreement across all 14 meshes
        let out_meshes = res["meshes"].as_array().unwrap();
        assert_eq!(out_meshes.len(), raw_meshes.len());
        for (mi, (mid, mv, _)) in raw_meshes.iter().enumerate() {
            assert_eq!(out_meshes[mi]["id"], *mid);
            assert_eq!(out_meshes[mi]["joints"].as_array().unwrap().len(), mv.len());
            assert_eq!(out_meshes[mi]["weights"].as_array().unwrap().len(), mv.len());
        }

        // Verify detached facial ornaments (2 eyes + 2 pupils + 1 smile = 5) were bound rigidly without creating eye limbs!
        assert_eq!(
            res["diagnostics"]["ornament_component_count"].as_u64().unwrap(),
            5,
            "expected 5 facial ornaments, diagnostics: {}",
            res["diagnostics"]
        );
        assert_eq!(res["diagnostics"]["ornament_bound_rigidly_count"].as_u64().unwrap(), 5);

        // Verify head + 2 ears + 4 limbs + tail all exist and active tips reach real geometry!
        let head_j_idx = joints
            .iter()
            .position(|j| j["role"] == "head")
            .expect("must have head joint");
        let head_id = joints[head_j_idx]["id"].as_str().unwrap().to_string();
        let ear_tips: Vec<DVec3> = joints
            .iter()
            .filter(|j| j["role"] == "ear_tip")
            .map(|j| {
                DVec3::new(
                    j["position"][0].as_f64().unwrap(),
                    j["position"][1].as_f64().unwrap(),
                    j["position"][2].as_f64().unwrap(),
                )
            })
            .collect();
        assert_eq!(ear_tips.len(), 2, "expected 2 active ear tips, got joints: {:?}", joints);
        assert!(
            ear_tips.iter().any(|&p| (p - ear0_tip).length() < 0.08)
                && ear_tips.iter().any(|&p| (p - ear1_tip).length() < 0.08),
            "ear tips did not reach ear geometry: {:?}",
            ear_tips
        );
        let tail_tips: Vec<DVec3> = joints
            .iter()
            .filter(|j| j["role"] == "tail_tip")
            .map(|j| {
                DVec3::new(
                    j["position"][0].as_f64().unwrap(),
                    j["position"][1].as_f64().unwrap(),
                    j["position"][2].as_f64().unwrap(),
                )
            })
            .collect();
        assert_eq!(tail_tips.len(), 1, "expected 1 active tail tip");
        assert!(
            (tail_tips[0] - tail_tip).length() < 0.09,
            "tail tip {:?} did not reach tail geometry {:?}; all joints: {:?}",
            tail_tips[0],
            tail_tip,
            joints
        );
        let limb_tip_count = joints
            .iter()
            .filter(|j| matches!(j["role"].as_str(), Some("forelimb_tip" | "hindlimb_tip" | "limb_tip")))
            .count();
        assert_eq!(limb_tip_count, 4, "expected 4 limb tips (2 fore + 2 hind)");

        // Verify ALL 5 facial ornaments (p9..p13) bind coherently & rigidly to `head`!
        for om_idx in 9..=13 {
            let om_j = out_meshes[om_idx]["joints"].as_array().unwrap();
            let om_w = out_meshes[om_idx]["weights"].as_array().unwrap();
            let first_j = &om_j[0];
            let first_w = &om_w[0];
            assert_eq!(
                first_j[0].as_u64().unwrap() as usize,
                head_j_idx,
                "facial ornament p{om_idx} should bind to head (idx {head_j_idx}), got {first_j} {first_w}"
            );
            assert!(
                first_w[0].as_f64().unwrap() >= 0.90,
                "facial ornament p{om_idx} had weak head weight: first_j={first_j} first_w={first_w} head_j_idx={head_j_idx} joints={:?}",
                joints
            );
            for k in 1..om_j.len() {
                assert_eq!(&om_j[k], first_j, "ornament p{om_idx} weights must be rigid/uniform");
                assert_eq!(&om_w[k], first_w, "ornament p{om_idx} weights must be rigid/uniform");
            }
        }

        // LBS pose check: rotating `head` by 35 deg moves eyeballs & smile rigidly with zero distortion!
        let mut head_pose = std::collections::HashMap::new();
        head_pose.insert(head_id, glam::DQuat::from_rotation_z(0.60));
        for om_idx in [9usize, 13usize] {
            let verts_o = &raw_meshes[om_idx].1;
            let posed_o = apply_lbs_pose(
                joints,
                verts_o,
                out_meshes[om_idx]["joints"].as_array().unwrap(),
                out_meshes[om_idx]["weights"].as_array().unwrap(),
                &head_pose,
            );
            let rest_d = (DVec3::from_array(verts_o[0]) - DVec3::from_array(verts_o[verts_o.len() - 1])).length();
            let posed_d = (posed_o[0] - posed_o[posed_o.len() - 1]).length();
            assert!((posed_d - rest_d).abs() < 1e-5, "facial ornament distorted under head rotation");
            assert!((posed_o[0] - DVec3::from_array(verts_o[0])).length() > 0.04, "facial ornament failed to follow head");
        }
    }

    #[test]
    fn organic_rig_abstains_fail_closed_on_monolithic_sphere_box_cylinder_and_invalid_inputs() {
        // 1. Monolithic sphere -> abstain
        let (sv, st) = build_uv_sphere(DVec3::new(0.0, 0.5, 0.0), DVec3::splat(0.45), 14, 20);
        let sp = organic_rig(&json!({
            "op": "organic_rig",
            "meshes": [{ "id": "sphere", "vertices": sv, "triangles": st }]
        }))
        .unwrap();
        assert_eq!(sp["status"], "abstained", "sphere should abstain: {sp}");
        assert_eq!(sp["joints"].as_array().unwrap().len(), 0);

        // 2. Monolithic cube (coarse 8-vert AND subdivided dense 150-vert cube) -> abstain
        let (bv, bt) = build_box_mesh(DVec3::splat(-0.25), DVec3::splat(0.25));
        let bx = organic_rig(&json!({
            "op": "organic_rig",
            "meshes": [{ "id": "box", "vertices": bv, "triangles": bt }]
        }))
        .unwrap();
        assert_eq!(bx["status"], "abstained", "box should abstain: {bx}");

        // Subdivided 6x6 per-face cube (218 unique verts) -> must also abstain!
        let mut sub_v = Vec::new();
        let mut sub_t = Vec::new();
        let n_seg = 6usize;
        let faces: [(DVec3, DVec3, DVec3); 6] = [
            (DVec3::new(0.25, 0.0, 0.0), DVec3::new(0.0, 0.25, 0.0), DVec3::new(0.0, 0.0, 0.25)),
            (DVec3::new(-0.25, 0.0, 0.0), DVec3::new(0.0, 0.0, 0.25), DVec3::new(0.0, 0.25, 0.0)),
            (DVec3::new(0.0, 0.25, 0.0), DVec3::new(0.0, 0.0, 0.25), DVec3::new(0.25, 0.0, 0.0)),
            (DVec3::new(0.0, -0.25, 0.0), DVec3::new(0.25, 0.0, 0.0), DVec3::new(0.0, 0.0, 0.25)),
            (DVec3::new(0.0, 0.0, 0.25), DVec3::new(0.25, 0.0, 0.0), DVec3::new(0.0, 0.25, 0.0)),
            (DVec3::new(0.0, 0.0, -0.25), DVec3::new(0.0, 0.25, 0.0), DVec3::new(0.25, 0.0, 0.0)),
        ];
        for (o, u, v) in faces {
            let base = sub_v.len() as u32;
            for i in 0..=n_seg {
                let fu = -1.0 + 2.0 * (i as f64) / (n_seg as f64);
                for j in 0..=n_seg {
                    let fv = -1.0 + 2.0 * (j as f64) / (n_seg as f64);
                    sub_v.push((o + u * fu + v * fv).to_array());
                }
            }
            let stride = (n_seg + 1) as u32;
            for i in 0..n_seg as u32 {
                for j in 0..n_seg as u32 {
                    let a = base + i * stride + j;
                    let b = a + 1;
                    let c = a + stride;
                    let d = c + 1;
                    sub_t.push([a, b, d]);
                    sub_t.push([a, d, c]);
                }
            }
        }
        let sbx = organic_rig(&json!({
            "op": "organic_rig",
            "meshes": [{ "id": "subdiv_box", "vertices": sub_v, "triangles": sub_t }]
        }))
        .unwrap();
        assert_eq!(sbx["status"], "abstained", "subdivided dense cube should abstain: {sbx}");

        // 3. Single featureless straight cylinder/capsule -> abstain (only 2 opposite uniform poles!)
        let (cv, ct) = build_tapered_capsule(DVec3::new(0.0, 0.0, 0.0), DVec3::new(0.0, 1.0, 0.0), 0.14, 0.14, 16, 16);
        let cy = organic_rig(&json!({
            "op": "organic_rig",
            "meshes": [{ "id": "cyl", "vertices": cv, "triangles": ct }]
        }))
        .unwrap();
        assert_eq!(cy["status"], "abstained", "uniform cylinder should abstain: {cy}");

        // 4. Empty meshes / out-of-bounds triangle / non-finite vertex -> fail closed
        let empty = organic_rig(&json!({ "op": "organic_rig", "meshes": [] })).unwrap();
        assert_eq!(empty["status"], "abstained");
        assert_eq!(empty["reason"], "invalid_mesh_input");

        let oob = organic_rig(&json!({
            "op": "organic_rig",
            "meshes": [{ "id": "bad", "vertices": [[0,0,0],[1,0,0],[0,1,0]], "triangles": [[0,1,9]] }]
        }))
        .unwrap();
        assert_eq!(oob["status"], "abstained");
        assert_eq!(oob["reason"], "invalid_mesh_input");
    }

    #[test]
    fn organic_rig_negative_weight_audit_catches_seam_crack_sum_error_and_oob_joint() {
        // Negative control on audit_skin_weights: verify corrupted seam weights, non-unit sum,
        // and out-of-bounds joint indices are faithfully caught (never silently reported as 0.0)!
        let verts = vec![vec![
            [0.0, 0.5, 0.0],
            [0.0, 0.5, 0.0], // coincident UV seam vertex!
            [0.1, 0.5, 0.0],
        ]];
        let corrupt_joints = vec![vec![
            [0u16, 1, 0, 0],
            [0u16, 2, 0, 0], // mismatched bone across identical seam vertex!
            [99u16, 0, 0, 0], // out-of-range joint index!
        ]];
        let corrupt_weights = vec![vec![
            [0.6, 0.4, 0.0, 0.0],
            [0.6, 0.4, 0.0, 0.0],
            [0.7, 0.0, 0.0, 0.0], // does not sum to 1.0!
        ]];
        let (seam_diff, sum_err, oob) =
            organic_rig::audit_skin_weights(&verts, &corrupt_joints, &corrupt_weights, 12, 1e-4);
        assert!(seam_diff > 0.79, "expected audit to catch seam mismatch, got {seam_diff}");
        assert!((sum_err - 0.3).abs() < 1e-6, "expected audit to catch 0.3 sum error, got {sum_err}");
        assert_eq!(oob, 1, "expected audit to catch 1 out-of-range joint");
    }

    #[test]
    fn organic_rig_equal_mass_blocky_head_with_curved_ear_lining_and_rotation_invariance() {
        // Synthetic multi-part segmented character where:
        // - Head (`m1`) is a boxy solid block with SLIGHTLY LARGER surface area than torso (`m0`)
        // - Two long ears (`m2`, `m3`) attach to head, with a curved thin inner-ear lining (`m4`) flush on `m2`
        // - Four limbs (`m5..m8`) attach to torso in an asymmetric bounding stride (NO protruding tail, plus a compact flush rump nub `m9`)
        // - Three flush facial features (`m10` eyeball, `m11` pupil on eyeball, `m12` thin flat wink/smile strip) sit on the flat boxy face!
        // Tested at 0 deg AND 137 deg Y-rotation to guarantee zero axis/file/name assumptions!
        let build_case = |rot_rad: f64| {
            let rot = glam::DQuat::from_rotation_y(rot_rad);
            let xform = |(vs, ts): (Vec<[f64; 3]>, Vec<[u32; 3]>)| {
                let rvs: Vec<[f64; 3]> = vs
                    .into_iter()
                    .map(|p| (rot * DVec3::from_array(p)).to_array())
                    .collect();
                (rvs, ts)
            };
            let mut meshes = Vec::new();
            let mut raw = Vec::new();
            let mut push = |id: &str, m: (Vec<[f64; 3]>, Vec<[u32; 3]>)| {
                let xm = xform(m);
                meshes.push(json!({ "id": id, "vertices": xm.0, "triangles": xm.1 }));
                raw.push((id.to_string(), xm.0, xm.1));
            };
            // m0: torso ellipsoid
            push("m0", build_uv_sphere(DVec3::new(0.0, 0.060, 0.0), DVec3::new(0.044, 0.028, 0.036), 10, 14));
            // m1: blocky boxy head slightly larger in surface area than m0, resting atop front of torso
            push("m1", build_box_mesh(DVec3::new(0.005, 0.080, -0.046), DVec3::new(0.095, 0.140, 0.046)));
            // m2: curved floppy ear attached to top-left of head
            push("m2", build_tapered_capsule(DVec3::new(0.025, 0.138, 0.028), DVec3::new(-0.065, 0.153, 0.048), 0.017, 0.009, 10, 12));
            // m3: upright ear attached to top-right of head
            push("m3", build_tapered_capsule(DVec3::new(0.035, 0.138, -0.025), DVec3::new(0.005, 0.223, -0.035), 0.018, 0.010, 10, 12));
            // m4: thin flat inner-ear lining hugging m2 along its underside (must deform strictly with m2!)
            push("m4", build_tapered_capsule(DVec3::new(0.015, 0.133, 0.035), DVec3::new(-0.042, 0.144, 0.049), 0.005, 0.003, 8, 8));
            // m5, m6: two forelimbs attached to anterior torso
            push("m5", build_tapered_capsule(DVec3::new(0.024, 0.056, 0.026), DVec3::new(0.070, 0.052, 0.055), 0.013, 0.009, 8, 10));
            push("m6", build_tapered_capsule(DVec3::new(0.024, 0.056, -0.026), DVec3::new(0.074, 0.060, -0.048), 0.013, 0.009, 8, 10));
            // m7, m8: two hindlimbs in asymmetric mid-stride attached to posterior torso
            push("m7", build_tapered_capsule(DVec3::new(-0.026, 0.048, 0.024), DVec3::new(-0.072, 0.008, 0.034), 0.015, 0.010, 8, 10));
            push("m8", build_tapered_capsule(DVec3::new(-0.028, 0.048, -0.020), DVec3::new(-0.068, 0.016, -0.052), 0.015, 0.010, 8, 10));
            // m9: compact spherical rump nub flush on rear torso
            push("m9", build_uv_sphere(DVec3::new(-0.046, 0.066, 0.0), DVec3::splat(0.011), 6, 8));
            // m10: eyeball flush on flat +X face of m1
            push("m10", build_uv_sphere(DVec3::new(0.097, 0.114, 0.018), DVec3::splat(0.006), 6, 8));
            // m11: pupil sitting ON eyeball m10 (transitive host -> m1 head!)
            push("m11", build_uv_sphere(DVec3::new(0.1025, 0.115, 0.018), DVec3::splat(0.0022), 5, 6));
            // m12: thin flat smile strip flush on flat +X face of m1
            push("m12", build_box_mesh(DVec3::new(0.0955, 0.096, -0.012), DVec3::new(0.0975, 0.100, 0.012)));
            (meshes, raw)
        };

        for &ang in &[0.0f64, 137.0f64.to_radians()] {
            let (meshes_json, raw) = build_case(ang);
            let res = organic_rig(&json!({
                "op": "organic_rig",
                "meshes": meshes_json,
                "view_axis": [0, 0, 1],
                "up": [0, 1, 0]
            }))
            .unwrap();
            assert_eq!(res["status"], "ok", "equal-mass segmented case failed at ang={ang}: {res}");
            let diag = &res["diagnostics"];
            assert_eq!(diag["structural_component_count"], 8, "expected 8 structural parts: {diag}");
            assert_eq!(diag["max_seam_weight_diff"].as_f64().unwrap(), 0.0);
            assert!(diag["max_weight_sum_err"].as_f64().unwrap() <= 1e-6);
            assert_eq!(diag["cross_limb_leak_max"].as_f64().unwrap(), 0.0);

            let joints = res["joints"].as_array().unwrap();
            assert!((14..=26).contains(&joints.len()));
            let head_idx = joints.iter().position(|j| j["role"] == "head").expect("head joint");
            let ear_tips = joints.iter().filter(|j| j["role"] == "ear_tip").count();
            let fore_tips = joints.iter().filter(|j| j["role"] == "forelimb_tip").count();
            let hind_tips = joints.iter().filter(|j| j["role"] == "hindlimb_tip").count();
            assert_eq!(ear_tips, 2, "expected 2 ear tips at ang={ang}: {joints:?}");
            assert_eq!(fore_tips, 2, "expected 2 forelimb tips at ang={ang}: {joints:?}");
            assert_eq!(hind_tips, 2, "expected 2 hindlimb tips at ang={ang}: {joints:?}");

            let out_m = res["meshes"].as_array().unwrap();
            // Solid head m1 AND all 3 facial ornaments m10, m11, m12 must be 100% rigid on `head`!
            for mi in [1usize, 10, 11, 12] {
                let mj = out_m[mi]["joints"].as_array().unwrap();
                let mw = out_m[mi]["weights"].as_array().unwrap();
                for vi in 0..mj.len() {
                    assert_eq!(mj[vi][0].as_u64().unwrap() as usize, head_idx, "mesh m{mi} must bind to head");
                    assert!((mw[vi][0].as_f64().unwrap() - 1.0).abs() < 1e-6, "mesh m{mi} must be 100% head");
                }
            }
            // Rump nub m9 must bind 100% rigidly to `root` (joint 0)
            let m9j = out_m[9]["joints"].as_array().unwrap();
            let m9w = out_m[9]["weights"].as_array().unwrap();
            assert_eq!(m9j[0][0].as_u64().unwrap(), 0);
            assert!((m9w[0][0].as_f64().unwrap() - 1.0).abs() < 1e-6);

            // Inner-ear lining m4 must bind to ear joints (NOT torso/limbs!) and adhere < 1 mm under 35-deg ear bend!
            let m4j = out_m[4]["joints"].as_array().unwrap();
            let m4w = out_m[4]["weights"].as_array().unwrap();
            let mut ear_share = 0.0f64;
            for vi in 0..m4j.len() {
                for k in 0..4 {
                    let ji = m4j[vi][k].as_u64().unwrap() as usize;
                    let w = m4w[vi][k].as_f64().unwrap();
                    if w > 0.0 {
                        let role = joints[ji]["role"].as_str().unwrap();
                        assert!(
                            role.starts_with("ear_") || role == "head",
                            "ear lining m4 leaked onto non-ear joint {role}!"
                        );
                        if role.starts_with("ear_") {
                            ear_share += w;
                        }
                    }
                }
            }
            assert!(
                ear_share / (m4j.len() as f64) > 0.85,
                "ear lining m4 should follow ear joints (>85%), got {:.3}",
                ear_share / (m4j.len() as f64)
            );
            // Verify ear lining stays locked to m2 under compound ear bend
            let ear_id = joints[m4j[m4j.len() / 2][0].as_u64().unwrap() as usize]["id"]
                .as_str()
                .unwrap()
                .to_string();
            let mut pose = std::collections::HashMap::new();
            pose.insert(ear_id, glam::DQuat::from_rotation_z(0.60));
            let posed_ear = apply_lbs_pose(joints, &raw[2].1, out_m[2]["joints"].as_array().unwrap(), out_m[2]["weights"].as_array().unwrap(), &pose);
            let posed_lin = apply_lbs_pose(joints, &raw[4].1, m4j, m4w, &pose);
            let v_l = DVec3::from_array(raw[4].1[raw[4].1.len() / 2]);
            let near_ei = (0..raw[2].1.len())
                .min_by(|&a, &b| {
                    (DVec3::from_array(raw[2].1[a]) - v_l)
                        .length_squared()
                        .total_cmp(&(DVec3::from_array(raw[2].1[b]) - v_l).length_squared())
                })
                .unwrap();
            let d0 = (v_l - DVec3::from_array(raw[2].1[near_ei])).length();
            let d1 = (posed_lin[raw[4].1.len() / 2] - posed_ear[near_ei]).length();
            assert!(
                (d1 - d0).abs() < 1e-3,
                "ear lining drifted from host ear under bend: rest={d0} posed={d1}"
            );
        }
    }

    /// Build a continuous SDF winged/finned swimmer (manta/whale-like mantle with wide paired lateral
    /// wings/fins, two short anterior feelers, one narrow horizontal rear tail, and NO separate elevated
    /// head stalk — head integrated into the broad central core). Optionally paints high-contrast eyes on +Z front.
    fn build_fused_winged_swimmer_mesh(with_painted_eyes: bool) -> (Vec<[f64; 3]>, Vec<[u32; 3]>, Option<Vec<[f64; 3]>>) {
        let sdf = |p: DVec3| -> f64 {
            let smin = |a: f64, b: f64, k: f64| -> f64 {
                let h = (k - (a - b).abs()).max(0.0) / k;
                a.min(b) - h * h * k * 0.25
            };
            // Broad flat central mantle core
            let body = capsule_sdf(p, DVec3::new(0.0, 0.40, -0.10), DVec3::new(0.0, 0.40, 0.16), 0.155);
            // Two wide lateral wing/fin lobes extending along +/- X
            let fin_l = capsule_sdf(p, DVec3::new(-0.12, 0.40, 0.02), DVec3::new(-0.62, 0.42, -0.06), 0.062);
            let fin_r = capsule_sdf(p, DVec3::new(0.12, 0.40, 0.02), DVec3::new(0.62, 0.42, -0.06), 0.062);
            // Narrow horizontal rear tail along -Z
            let tail = capsule_sdf(p, DVec3::new(0.0, 0.39, -0.14), DVec3::new(0.0, 0.38, -0.62), 0.036);
            // Two short paired anterior feelers along +Z
            let feel_l = capsule_sdf(p, DVec3::new(-0.07, 0.41, 0.14), DVec3::new(-0.16, 0.44, 0.34), 0.028);
            let feel_r = capsule_sdf(p, DVec3::new(0.07, 0.41, 0.14), DVec3::new(0.16, 0.44, 0.34), 0.028);

            let mut d = smin(body, fin_l, 0.045);
            d = smin(d, fin_r, 0.045);
            d = smin(d, tail, 0.030);
            d = smin(d, feel_l, 0.025);
            d = smin(d, feel_r, 0.025);
            d
        };

        let h = 0.030f64;
        let ox = -0.72f64;
        let oy = 0.16f64;
        let oz = -0.72f64;
        let nx = 48usize;
        let ny = 18usize;
        let nz = 40usize;
        let idx3 = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;
        let mut solid = vec![false; nx * ny * nz];
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let p = DVec3::new(
                        ox + (ix as f64 + 0.5) * h,
                        oy + (iy as f64 + 0.5) * h,
                        oz + (iz as f64 + 0.5) * h,
                    );
                    solid[idx3(ix, iy, iz)] = sdf(p) <= 0.0;
                }
            }
        }

        let mut v_map: std::collections::HashMap<(usize, usize, usize), u32> = std::collections::HashMap::new();
        let mut verts: Vec<DVec3> = Vec::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        let mut get_v = |gx: usize, gy: usize, gz: usize| -> u32 {
            *v_map.entry((gx, gy, gz)).or_insert_with(|| {
                let id = verts.len() as u32;
                verts.push(DVec3::new(ox + (gx as f64) * h, oy + (gy as f64) * h, oz + (gz as f64) * h));
                id
            })
        };
        let is_in = |ix: isize, iy: isize, iz: isize| -> bool {
            if ix < 0 || iy < 0 || iz < 0 || ix >= nx as isize || iy >= ny as isize || iz >= nz as isize {
                false
            } else {
                solid[idx3(ix as usize, iy as usize, iz as usize)]
            }
        };
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    if !solid[idx3(ix, iy, iz)] {
                        continue;
                    }
                    let (x, y, z) = (ix as isize, iy as isize, iz as isize);
                    if !is_in(x + 1, y, z) {
                        let q = [get_v(ix + 1, iy, iz), get_v(ix + 1, iy + 1, iz), get_v(ix + 1, iy + 1, iz + 1), get_v(ix + 1, iy, iz + 1)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x - 1, y, z) {
                        let q = [get_v(ix, iy, iz), get_v(ix, iy, iz + 1), get_v(ix, iy + 1, iz + 1), get_v(ix, iy + 1, iz)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y + 1, z) {
                        let q = [get_v(ix, iy + 1, iz), get_v(ix, iy + 1, iz + 1), get_v(ix + 1, iy + 1, iz + 1), get_v(ix + 1, iy + 1, iz)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y - 1, z) {
                        let q = [get_v(ix, iy, iz), get_v(ix + 1, iy, iz), get_v(ix + 1, iy, iz + 1), get_v(ix, iy, iz + 1)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y, z + 1) {
                        let q = [get_v(ix, iy, iz + 1), get_v(ix + 1, iy, iz + 1), get_v(ix + 1, iy + 1, iz + 1), get_v(ix, iy + 1, iz + 1)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y, z - 1) {
                        let q = [get_v(ix, iy, iz), get_v(ix, iy + 1, iz), get_v(ix + 1, iy + 1, iz), get_v(ix + 1, iy, iz)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                }
            }
        }
        let nv = verts.len();
        let mut adj = vec![Vec::new(); nv];
        for t in &tris {
            for &(a, b) in &[(t[0] as usize, t[1] as usize), (t[1] as usize, t[2] as usize), (t[2] as usize, t[0] as usize)] {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
        for _ in 0..4 {
            let prev = verts.clone();
            for i in 0..nv {
                if adj[i].is_empty() {
                    continue;
                }
                let mean = adj[i].iter().map(|&nb| prev[nb]).sum::<DVec3>() / (adj[i].len() as f64);
                verts[i] = prev[i].lerp(mean, 0.45);
            }
        }
        let colors = if with_painted_eyes {
            Some(
                verts
                    .iter()
                    .map(|&p| {
                        // Paint dark high-contrast bilateral eyes on +Z anterior face of the central mantle!
                        let eye_l = (p - DVec3::new(-0.06, 0.46, 0.22)).length();
                        let eye_r = (p - DVec3::new(0.06, 0.46, 0.22)).length();
                        if eye_l < 0.045 || eye_r < 0.045 {
                            [0.04, 0.04, 0.08]
                        } else {
                            [0.55, 0.85, 0.92]
                        }
                    })
                    .collect(),
            )
        } else {
            None
        };
        let out_v: Vec<[f64; 3]> = verts.into_iter().map(|p| p.to_array()).collect();
        (out_v, tris, colors)
    }

    #[test]
    fn organic_rig_winged_swimmer_defaults_uncertain_over_tail_as_head_supports_colors_and_role_overrides() {
        // 1. Uncolored Lumi-like continuous winged swimmer: narrow horizontal tail MUST NOT be mislabeled `head`!
        let (verts, tris, _) = build_fused_winged_swimmer_mesh(false);
        let res = organic_rig(&json!({
            "op": "organic_rig",
            "meshes": [{ "id": "swimmer", "vertices": verts, "triangles": tris }],
            "view_axis": [0, 0, 1],
            "up": [0, 1, 0]
        }))
        .unwrap();
        assert_eq!(res["status"], "ok", "swimmer rig failed: {res}");
        let joints = res["joints"].as_array().unwrap();
        // Zero false confident `head` tag on the slender horizontal tail!
        assert!(
            joints.iter().all(|j| j["role"].as_str() != Some("head")),
            "narrow horizontal tail must NOT be tagged as head on headless winged swimmer: {joints:?}"
        );
        let uncertain = res["uncertain_roles"].as_array().unwrap();
        assert!(
            !uncertain.is_empty(),
            "expected explicit uncertain_roles entries on ambiguous uncolored swimmer"
        );
        // Verify skin_stretch diagnostics are present and healthy (<= 2% stretched area under 35-deg probe)
        let stretch = &res["diagnostics"]["skin_stretch"];
        assert!(
            stretch["stretched_area_fraction"].as_f64().unwrap() <= 0.02,
            "excessive stretched_area_fraction: {stretch:?}"
        );
        assert!(
            stretch["face_core_max_stretch_ratio"].as_f64().unwrap() < 1.55,
            "excessive face_core_max_stretch_ratio: {stretch:?}"
        );

        // 2. Apply validated `role_overrides` on the first uncertain branch: joint IDs stay deterministic,
        // role updates cleanly, confidence becomes 1.0, and that branch leaves `uncertain_roles`!
        let target_jid = uncertain[0]["joint_id"].as_str().unwrap().to_string();
        let orig_ids: Vec<String> = joints.iter().map(|j| j["id"].as_str().unwrap().to_string()).collect();
        let mut ov_map = serde_json::Map::new();
        ov_map.insert(target_jid.clone(), json!("tail"));
        let res_ov = organic_rig(&json!({
            "op": "organic_rig",
            "meshes": [{ "id": "swimmer", "vertices": verts, "triangles": tris }],
            "role_overrides": Value::Object(ov_map),
            "view_axis": [0, 0, 1],
            "up": [0, 1, 0]
        }))
        .unwrap();
        assert_eq!(res_ov["status"], "ok");
        let ov_joints = res_ov["joints"].as_array().unwrap();
        let ov_ids: Vec<String> = ov_joints.iter().map(|j| j["id"].as_str().unwrap().to_string()).collect();
        assert_eq!(orig_ids, ov_ids, "role_overrides must preserve deterministic joint IDs");
        let ov_target = ov_joints.iter().find(|j| j["id"] == target_jid).unwrap();
        assert!(ov_target["role"].as_str().unwrap().starts_with("tail"));
        assert_eq!(ov_target["role_confidence"].as_f64().unwrap(), 1.0);
        assert!(
            res_ov["uncertain_roles"]
                .as_array()
                .unwrap()
                .iter()
                .all(|u| u["joint_id"] != target_jid),
            "overridden branch must be cleared from uncertain_roles"
        );

        // 3. Invalid role override fails closed!
        let mut bad_ov_map = serde_json::Map::new();
        bad_ov_map.insert(target_jid.clone(), json!("bogus_species_role"));
        let bad_ov = organic_rig(&json!({
            "op": "organic_rig",
            "meshes": [{ "id": "swimmer", "vertices": verts, "triangles": tris }],
            "role_overrides": Value::Object(bad_ov_map)
        }))
        .unwrap();
        assert_eq!(bad_ov["status"], "abstained");
        assert_eq!(bad_ov["reason"], "invalid_role_override");

        // 4. Painted high-contrast front eyes (`colors`) identify anterior face, avoid tail->head,
        // and protect anterior core/face triangles under 35-deg wing stroke probe!
        let (verts_c, tris_c, cols_c) = build_fused_winged_swimmer_mesh(true);
        let res_c = organic_rig(&json!({
            "op": "organic_rig",
            "meshes": [{ "id": "swimmer_c", "vertices": verts_c, "triangles": tris_c, "colors": cols_c.unwrap() }],
            "view_axis": [0, 0, 1],
            "up": [0, 1, 0]
        }))
        .unwrap();
        assert_eq!(res_c["status"], "ok");
        assert_eq!(res_c["diagnostics"]["used_vertex_colors"], true);
        assert!(
            res_c["joints"].as_array().unwrap().iter().all(|j| j["role"].as_str() != Some("head")),
            "painted anterior core must still never mislabel rear tail as head"
        );
        let stretch_c = &res_c["diagnostics"]["skin_stretch"];
        assert!(
            stretch_c["stretched_area_fraction"].as_f64().unwrap() <= 0.02,
            "excessive colored stretched_area_fraction: {stretch_c:?}"
        );
        assert!(
            stretch_c["face_core_max_stretch_ratio"].as_f64().unwrap() < 1.55,
            "excessive colored face_core_max_stretch_ratio: {stretch_c:?}"
        );

        // 5. Direct chaining: feed `organic_rig` output joints + bounds straight into `organic_perform`!
        let swim_perf = organic_perform(&json!({
            "op": "organic_perform",
            "joints": res_ov["joints"],
            "bounds": [res_ov["diagnostics"]["bounds_min"], res_ov["diagnostics"]["bounds_max"]],
            "fps": 48,
            "variant": "playful",
            "beats": [
                { "kind": "glide", "frames": 24 },
                { "kind": "turn", "frames": 18 },
                { "kind": "settle", "frames": 12 }
            ]
        }))
        .unwrap();
        assert_eq!(swim_perf["status"], "ok", "chained swimmer organic_perform failed: {swim_perf}");
        assert_eq!(swim_perf["poses"].as_array().unwrap().len(), 24 + 18 + 12 + 1);
        assert_eq!(swim_perf["diagnostics"]["quat_flips"].as_u64().unwrap(), 0);
        assert!(swim_perf["diagnostics"]["active_joint_count"].as_u64().unwrap() >= 3);
    }

    #[test]
    fn organic_perform_drives_all_11_beats_3_variants_with_bit_identical_causal_prefix_and_conservative_ambiguity() {
        let joints = json!([
            { "id": "root", "parent": null, "position": [0.0, 0.35, 0.0], "role": "root", "role_confidence": 0.96 },
            { "id": "spine", "parent": "root", "position": [0.0, 0.42, 0.10], "role": "spine", "role_confidence": 0.94 },
            { "id": "head", "parent": "spine", "position": [0.0, 0.52, 0.20], "role": "head", "role_confidence": 0.95 },
            { "id": "ear_0_base", "parent": "head", "position": [0.05, 0.62, 0.18], "role": "ear_base", "role_confidence": 0.92 },
            { "id": "ear_0_tip", "parent": "ear_0_base", "position": [0.08, 0.80, 0.14], "role": "ear_tip", "role_confidence": 0.92 },
            { "id": "forelimb_0_upper", "parent": "spine", "position": [0.10, 0.38, 0.12], "role": "forelimb_upper", "role_confidence": 0.90 },
            { "id": "forelimb_0_lower", "parent": "forelimb_0_upper", "position": [0.11, 0.22, 0.14], "role": "forelimb_lower", "role_confidence": 0.90 },
            { "id": "forelimb_0_tip", "parent": "forelimb_0_lower", "position": [0.11, 0.04, 0.16], "role": "forelimb_tip", "role_confidence": 0.90 },
            { "id": "forelimb_1_upper", "parent": "spine", "position": [-0.10, 0.38, 0.12], "role": "forelimb_upper", "role_confidence": 0.90 },
            { "id": "forelimb_1_lower", "parent": "forelimb_1_upper", "position": [-0.11, 0.22, 0.14], "role": "forelimb_lower", "role_confidence": 0.90 },
            { "id": "forelimb_1_tip", "parent": "forelimb_1_lower", "position": [-0.11, 0.04, 0.16], "role": "forelimb_tip", "role_confidence": 0.90 },
            { "id": "hindlimb_0_upper", "parent": "root", "position": [0.09, 0.30, -0.10], "role": "hindlimb_upper", "role_confidence": 0.90 },
            { "id": "hindlimb_0_lower", "parent": "hindlimb_0_upper", "position": [0.10, 0.16, -0.12], "role": "hindlimb_lower", "role_confidence": 0.90 },
            { "id": "hindlimb_0_tip", "parent": "hindlimb_0_lower", "position": [0.10, 0.02, -0.12], "role": "hindlimb_tip", "role_confidence": 0.90 },
            { "id": "hindlimb_1_upper", "parent": "root", "position": [-0.09, 0.30, -0.10], "role": "hindlimb_upper", "role_confidence": 0.90 },
            { "id": "hindlimb_1_lower", "parent": "hindlimb_1_upper", "position": [-0.10, 0.16, -0.12], "role": "hindlimb_lower", "role_confidence": 0.90 },
            { "id": "hindlimb_1_tip", "parent": "hindlimb_1_lower", "position": [-0.10, 0.02, -0.12], "role": "hindlimb_tip", "role_confidence": 0.90 },
            { "id": "tail_base", "parent": "root", "position": [0.0, 0.35, -0.16], "role": "tail_base", "role_confidence": 0.88 },
            { "id": "tail_tip", "parent": "tail_base", "position": [0.0, 0.42, -0.34], "role": "tail_tip", "role_confidence": 0.88 },
            { "id": "wing_0_base", "parent": "spine", "position": [0.12, 0.44, 0.04], "role": "wing_base", "role_confidence": 0.85 },
            { "id": "wing_0_tip", "parent": "wing_0_base", "position": [0.46, 0.46, -0.02], "role": "wing_tip", "role_confidence": 0.85 },
            { "id": "branch_0_base", "parent": "root", "position": [0.0, 0.32, -0.18], "role": "branch_base", "role_confidence": 0.38 }
        ]);
        let bounds = json!([[-0.48, 0.0, -0.36], [0.48, 0.82, 0.28]]);
        let all_beats = json!([
            { "kind": "approach", "frames": 24 },
            { "kind": "look", "frames": 18 },
            { "kind": "hesitate", "frames": 16 },
            { "kind": "recoil", "frames": 16 },
            { "kind": "retreat", "frames": 24 },
            { "kind": "crouch", "frames": 16 },
            { "kind": "jump", "frames": 24 },
            { "kind": "glide", "frames": 24 },
            { "kind": "wave", "frames": 20 },
            { "kind": "turn", "frames": 20 },
            { "kind": "settle", "frames": 18 }
        ]);
        let expected_sum: usize = 24 + 18 + 16 + 16 + 24 + 16 + 24 + 24 + 20 + 20 + 18;

        let mut digests = Vec::new();
        for variant in ["measured", "alert", "playful"] {
            let res = perform(&json!({
                "op": "organic_perform",
                "joints": joints,
                "bounds": bounds,
                "fps": 48,
                "variant": variant,
                "beats": all_beats
            }))
            .unwrap();
            assert_eq!(res["status"], "ok", "variant {variant} failed: {res}");
            assert_eq!(res["schema"], "bluedraft.organic-perform.v1");
            let poses = res["poses"].as_array().unwrap();
            assert_eq!(poses.len(), expected_sum + 1, "must return sum(frames)+1 poses including endpoint");
            assert_eq!(res["diagnostics"]["quat_flips"].as_u64().unwrap(), 0);
            assert!(res["diagnostics"]["max_quat_norm_err"].as_f64().unwrap() <= 1e-6);
            assert!(res["diagnostics"]["active_joint_count"].as_u64().unwrap() >= 8);
            assert!(res["diagnostics"]["max_root_y_delta"].as_f64().unwrap() > 0.12, "jump/glide must lift root");
            assert!(res["diagnostics"]["total_travel_m"].as_f64().unwrap() > 0.30, "locomotion must travel");

            // Ambiguous branch (`branch_0_base`, index 21) must stay conservatively bounded <= 14.5 deg!
            let ambig_idx = 21usize;
            for p in poses {
                let q = p["local"][ambig_idx].as_array().unwrap();
                let w = q[3].as_f64().unwrap().abs().min(1.0);
                let deg = (2.0 * w.acos()).to_degrees();
                assert!(deg <= 14.5, "ambiguous branch exceeded conservative bound: {deg} deg");
            }
            digests.push(res["diagnostics"]["prefix_digest"].as_str().unwrap().to_string());
        }
        // All 3 variants must produce distinct choreography
        assert_ne!(digests[0], digests[1]);
        assert_ne!(digests[1], digests[2]);

        // Strict causal prefix determinism: altering suffix beats MUST leave frames `0..=42` bit-for-bit identical!
        let a = organic_perform(&json!({
            "op": "organic_perform",
            "joints": joints,
            "bounds": bounds,
            "fps": 48,
            "variant": "alert",
            "beats": [
                { "kind": "approach", "frames": 24 },
                { "kind": "look", "frames": 18 },
                { "kind": "jump", "frames": 30 },
                { "kind": "turn", "frames": 24 }
            ]
        }))
        .unwrap();
        let b = organic_perform(&json!({
            "op": "organic_perform",
            "joints": joints,
            "bounds": bounds,
            "fps": 48,
            "variant": "alert",
            "beats": [
                { "kind": "approach", "frames": 24 },
                { "kind": "look", "frames": 18 },
                { "kind": "recoil", "frames": 12 },
                { "kind": "retreat", "frames": 48 },
                { "kind": "settle", "frames": 16 }
            ]
        }))
        .unwrap();
        let pa = a["poses"].as_array().unwrap();
        let pb = b["poses"].as_array().unwrap();
        for k in 0..=42 {
            assert_eq!(pa[k], pb[k], "causal prefix mismatch at frame {k} after suffix change!");
        }
        assert_ne!(pa[50], pb[50], "suffixes should diverge after frame 42");

        // Fail-closed validation checks
        let bad_kind = organic_perform(&json!({
            "op": "organic_perform",
            "joints": joints,
            "bounds": bounds,
            "fps": 48,
            "variant": "measured",
            "beats": [{ "kind": "backflip_unknown", "frames": 10 }]
        }))
        .unwrap();
        assert_eq!(bad_kind["status"], "abstained");
        assert_eq!(bad_kind["reason"], "invalid_beat_kind");

        let zero_frames = organic_perform(&json!({
            "op": "organic_perform",
            "joints": joints,
            "bounds": bounds,
            "fps": 48,
            "variant": "measured",
            "beats": [{ "kind": "approach", "frames": 0 }]
        }))
        .unwrap();
        assert_eq!(zero_frames["status"], "abstained");
        assert_eq!(zero_frames["reason"], "invalid_beat_frames");
    }

    #[test]
    fn organic_perform_stance_lock_moving_raised_surface_target_tap_gaze_pins_and_timing_diversity() {
        // Upright armed biped (2 floor legs + 2 chest-height reaching arms, like Switch)
        let biped_joints = json!([
            { "id": "root", "parent": null, "position": [0.0, 0.42, 0.0], "role": "root", "role_confidence": 1.0 },
            { "id": "spine", "parent": "root", "position": [0.0, 0.58, 0.0], "role": "spine", "role_confidence": 0.98 },
            { "id": "head", "parent": "spine", "position": [0.0, 0.74, 0.02], "role": "head", "role_confidence": 0.98 },
            { "id": "ear_0_base", "parent": "head", "position": [0.06, 0.84, 0.0], "role": "ear_base", "role_confidence": 0.95 },
            { "id": "ear_0_tip", "parent": "ear_0_base", "position": [0.08, 1.02, -0.02], "role": "ear_tip", "role_confidence": 0.95 },
            { "id": "forelimb_0_upper", "parent": "spine", "position": [0.14, 0.60, 0.02], "role": "forelimb", "role_confidence": 0.95 },
            { "id": "forelimb_0_lower", "parent": "forelimb_0_upper", "position": [0.22, 0.48, 0.08], "role": "forelimb", "role_confidence": 0.95 },
            { "id": "forelimb_0_tip", "parent": "forelimb_0_lower", "position": [0.24, 0.36, 0.16], "role": "forelimb", "role_confidence": 0.95 },
            { "id": "forelimb_1_upper", "parent": "spine", "position": [-0.14, 0.60, 0.02], "role": "forelimb", "role_confidence": 0.95 },
            { "id": "forelimb_1_lower", "parent": "forelimb_1_upper", "position": [-0.22, 0.48, 0.08], "role": "forelimb", "role_confidence": 0.95 },
            { "id": "forelimb_1_tip", "parent": "forelimb_1_lower", "position": [-0.24, 0.36, 0.16], "role": "forelimb", "role_confidence": 0.95 },
            { "id": "hindlimb_0_upper", "parent": "root", "position": [0.09, 0.38, 0.0], "role": "hindlimb", "role_confidence": 0.95 },
            { "id": "hindlimb_0_lower", "parent": "hindlimb_0_upper", "position": [0.09, 0.20, 0.02], "role": "hindlimb", "role_confidence": 0.95 },
            { "id": "hindlimb_0_tip", "parent": "hindlimb_0_lower", "position": [0.09, 0.02, 0.03], "role": "hindlimb", "role_confidence": 0.95 },
            { "id": "hindlimb_1_upper", "parent": "root", "position": [-0.09, 0.38, 0.0], "role": "hindlimb", "role_confidence": 0.95 },
            { "id": "hindlimb_1_lower", "parent": "hindlimb_1_upper", "position": [-0.09, 0.20, 0.02], "role": "hindlimb", "role_confidence": 0.95 },
            { "id": "hindlimb_1_tip", "parent": "hindlimb_1_lower", "position": [-0.09, 0.02, 0.03], "role": "hindlimb", "role_confidence": 0.95 },
            { "id": "tail_base", "parent": "root", "position": [0.0, 0.38, -0.10], "role": "tail_base", "role_confidence": 0.92 },
            { "id": "tail_tip", "parent": "tail_base", "position": [0.0, 0.40, -0.22], "role": "tail_tip", "role_confidence": 0.92 }
        ]);
        let bounds = json!([[-0.28, 0.0, -0.24], [0.28, 1.04, 0.22]]);
        let shot_beats = json!([
            { "kind": "look", "frames": 24, "target_world": [0.22, 0.56, 0.42], "attitude": "curious" },
            { "kind": "tap", "frames": 28, "target_world": [0.22, 0.52, 0.34], "side": 1.0 },
            {
                "kind": "jump",
                "frames": 48,
                "target_world": [0.18, 0.24, 0.62],
                "support_height_m": 0.24,
                "support_velocity_mps": [0.18, 0.0, 0.0],
                "height_m": 0.42,
                "gaze_world": [0.0, 0.85, 2.5],
                "attitude": "embarrassed"
            },
            { "kind": "settle", "frames": 24, "gaze_world": [0.0, 0.85, 2.5] }
        ]);

        // 1. Verify all 3 variants on IDENTICAL beat clocks achieve strict contact/gaze gates AND distinct peak timing!
        let mut peak_frames = Vec::new();
        for variant in ["measured", "alert", "playful"] {
            let res = organic_perform(&json!({
                "op": "organic_perform",
                "joints": biped_joints,
                "bounds": bounds,
                "fps": 48,
                "variant": variant,
                "surface_pins": [
                    { "id": "ink_dot", "joint_id": "forelimb_0_tip", "local_offset": [0.0, 0.0, 0.02], "attach_beat": 1, "release_beat": 2 }
                ],
                "beats": shot_beats
            }))
            .unwrap();
            assert_eq!(res["status"], "ok", "variant {variant} failed: {res}");
            let diag = &res["diagnostics"];
            assert_eq!(diag["capabilities"]["support_chain_count"].as_u64().unwrap(), 2);
            assert_eq!(diag["capabilities"]["reach_arm_count"].as_u64().unwrap(), 2);
            assert_eq!(diag["quat_flips"].as_u64().unwrap(), 0);
            assert!(
                diag["max_stance_slip_mps"].as_f64().unwrap() <= 0.015,
                "variant {variant} stance slip > 15 mm/s: {diag}"
            );
            assert!(
                diag["max_stance_drift_m"].as_f64().unwrap() <= 0.002,
                "variant {variant} stance drift > 2 mm: {diag}"
            );
            assert!(
                diag["max_support_height_err_m"].as_f64().unwrap() <= 0.001,
                "variant {variant} support height err > 1 mm: {diag}"
            );
            assert!(
                diag["max_gaze_error_deg"].as_f64().unwrap() <= 12.0,
                "variant {variant} gaze error > 12 deg: {diag}"
            );
            assert!(diag["unreachable_beats"].as_array().unwrap().is_empty());
            // Verify tap target_check reports exact peak frame and effector joint_index (forelimb_0_tip == 7)
            let tap_check = diag["target_checks"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["kind"] == "tap")
                .expect("expected tap target_check");
            assert_eq!(tap_check["joint_index"].as_u64().unwrap(), 7);
            let tap_frame = tap_check["frame"].as_u64().unwrap();
            assert!((25..=52).contains(&tap_frame), "unexpected tap peak frame {tap_frame}");
            assert!(res["contacts"]["stance_windows"].as_array().unwrap().len() >= 4);
            assert!(!res["contacts"]["airborne_samples"].as_array().unwrap().is_empty());
            assert_eq!(res["contacts"]["sole_samples"].as_array().unwrap().len(), 125);
            assert_eq!(res["pin_tracks"][0]["samples"].as_array().unwrap().len(), 125);
            // Final pose sits cleanly on the raised 0.24 m moving platform!
            let last_pose = res["poses"].as_array().unwrap().last().unwrap();
            assert!((last_pose["support_height_m"].as_f64().unwrap() - 0.24).abs() < 1e-5);
            assert!(last_pose["support_delta"][0].as_f64().unwrap() > 0.05);
            peak_frames.push(diag["peak_root_y_frame"].as_u64().unwrap());
        }
        assert_ne!(
            peak_frames[0], peak_frames[1],
            "measured and alert must produce distinct peak timing on identical clocks: {peak_frames:?}"
        );

        // 2. Causal prefix invariance when editing ONLY the ending ("Keep the tap. Make only the landing embarrassed.")
        let revised = organic_perform(&json!({
            "op": "organic_perform",
            "joints": biped_joints,
            "bounds": bounds,
            "fps": 48,
            "variant": "alert",
            "beats": [
                { "kind": "look", "frames": 24, "target_world": [0.22, 0.56, 0.42], "attitude": "curious" },
                { "kind": "tap", "frames": 28, "target_world": [0.22, 0.52, 0.34], "side": 1.0 },
                { "kind": "recoil", "frames": 30, "attitude": "embarrassed" },
                { "kind": "wave", "frames": 24 }
            ]
        }))
        .unwrap();
        let orig_alert = organic_perform(&json!({
            "op": "organic_perform",
            "joints": biped_joints,
            "bounds": bounds,
            "fps": 48,
            "variant": "alert",
            "beats": shot_beats
        }))
        .unwrap();
        let pa = orig_alert["poses"].as_array().unwrap();
        let pb = revised["poses"].as_array().unwrap();
        for k in 0..=52 {
            assert_eq!(pa[k], pb[k], "protected prefix drifted at frame {k}!");
        }
        assert_ne!(pa[70], pb[70]);

        // 3. Impossible / unreachable target & impossible jump height refuse honestly (never silently cheat!)
        let far_warn = organic_perform(&json!({
            "op": "organic_perform",
            "joints": biped_joints,
            "bounds": bounds,
            "fps": 48,
            "variant": "measured",
            "beats": [{ "kind": "tap", "frames": 24, "target_world": [4.5, 2.2, 4.5] }]
        }))
        .unwrap();
        assert_eq!(far_warn["status"], "ok");
        assert!(!far_warn["diagnostics"]["unreachable_beats"].as_array().unwrap().is_empty());
        assert_eq!(far_warn["diagnostics"]["target_checks"][0]["reachable"], false);

        let far_strict = organic_perform(&json!({
            "op": "organic_perform",
            "joints": biped_joints,
            "bounds": bounds,
            "fps": 48,
            "variant": "measured",
            "strict_reach": true,
            "beats": [{ "kind": "tap", "frames": 24, "target_world": [4.5, 2.2, 4.5] }]
        }))
        .unwrap();
        assert_eq!(far_strict["status"], "abstained");
        assert_eq!(far_strict["reason"], "unreachable_target");
    }

    #[test]
    fn evaluate_loads_eccentric_cantilever_shear_bending_and_freestanding_tip_over() {
        // 1. Cantilever plank anchored at x = 0, dynamic plank extends to x = +0.60, loaded at x = +0.50
        let cantilever_req = |load_y: f64, with_torque_cap: bool| {
            let mut bond = json!({
                "id": "plank_mount",
                "a": "wall",
                "b": "plank",
                "anchor_m": [0.0, 0.50, 0.0],
                "normal": [1.0, 0.0, 0.0],
                "max_tension_n": 200.0,
                "max_shear_n": 150.0,
                "strength_provenance": "authored"
            });
            if with_torque_cap {
                bond["max_torque_nm"] = json!(25.0);
            }
            json!({
                "op": "evaluate_loads",
                "source_digest": "4".repeat(64),
                "rig_digest": "5".repeat(64),
                "duration_s": 0.6,
                "bodies": [
                    { "id": "wall", "kind": "anchor", "mass_kg": 50.0, "com_m": [-0.10, 0.50, 0.0], "mass_provenance": "authored" },
                    { "id": "plank", "kind": "dynamic", "mass_kg": 1.0, "com_m": [0.30, 0.50, 0.0], "bounds_min": [0.0, 0.46, -0.08], "bounds_max": [0.60, 0.54, 0.08], "mass_provenance": "authored" }
                ],
                "breakable_bonds": [bond],
                "loads": [{
                    "id": "actor_step",
                    "body": "plank",
                    "at_m": [0.50, 0.54, 0.0],
                    "force_n": [0.0, load_y, 0.0],
                    "start_s": 0.1,
                    "end_s": 0.6,
                    "provenance": "authored"
                }],
                "controls": ["support_removed", "zero_gravity", "bond_weakened"]
            })
        };

        // Rated load (-25 N at 0.50 m => 12.5 Nm + 2.94 Nm self-weight = 15.44 Nm < 25 Nm) holds intact;
        // bond_weakened (0.25x = 6.25 Nm) snaps cleanly!
        let rated = evaluate_loads(&cantilever_req(-25.0, true)).unwrap();
        assert_eq!(rated["overall_state"], "intact_held");
        assert_eq!(rated["max_disp_m"].as_f64().unwrap(), 0.0);
        assert_eq!(rated["convergence"]["verdict_stable"], true);
        assert_eq!(rated["certified_eligible"], true);
        assert_eq!(rated["negative_controls"]["bond_weakened"]["changed_outcome"], true);
        assert!(rated["bond_reports"][0]["peak_eccentricity_m"].as_f64().unwrap() >= 0.49);
        assert!(rated["bond_reports"][0]["peak_bending_nm"].as_f64().unwrap() > 14.0);
        assert!(rated["bond_reports"][0]["peak_shear_n"].as_f64().unwrap() > 30.0);

        // Overload (-65 N at 0.50 m => 32.5 Nm + 2.94 Nm = 35.44 Nm > 25 Nm) fails via torque & tilts cleanly!
        let over = evaluate_loads(&cantilever_req(-65.0, true)).unwrap();
        assert_eq!(over["overall_state"], "overload_failed");
        assert_eq!(over["first_failed_bond"], "plank_mount");
        assert_eq!(over["bond_reports"][0]["dominant_failure_mode"], "torque");
        assert!(over["max_tilt_deg"].as_f64().unwrap() > 5.0);
        assert_eq!(over["convergence"]["verdict_stable"], true, "conv={}", over["convergence"]);

        // Missing torque capacity on eccentric cantilever records unmeasured_torque_capacity unknown & blocks cert!
        let unmeas = evaluate_loads(&cantilever_req(-25.0, false)).unwrap();
        assert_eq!(unmeas["certified_eligible"], false);
        assert!(unmeas["unknowns"]
            .as_array()
            .unwrap()
            .iter()
            .any(|u| u["kind"] == "unmeasured_torque_capacity"));

        // 2. Freestanding tall crate tip-over stability: light lateral push holds; strong high lateral push tips!
        let tip_req = |push_x: f64| {
            json!({
                "op": "evaluate_loads",
                "source_digest": "6".repeat(64),
                "rig_digest": "7".repeat(64),
                "duration_s": 0.6,
                "allow_freestanding_tip": true,
                "support_plane_y_m": 0.0,
                "bodies": [{
                    "id": "tower",
                    "kind": "dynamic",
                    "mass_kg": 4.0,
                    "com_m": [0.0, 0.30, 0.0],
                    "bounds_min": [-0.10, 0.0, -0.10],
                    "bounds_max": [0.10, 0.60, 0.10],
                    "support_footprint_min": [-0.10, 0.0, -0.10],
                    "support_footprint_max": [0.10, 0.0, 0.10],
                    "mass_provenance": "authored"
                }],
                "loads": [{
                    "id": "side_push",
                    "body": "tower",
                    "at_m": [0.0, 0.55, 0.0],
                    "force_n": [push_x, 0.0, 0.0],
                    "start_s": 0.05,
                    "end_s": 0.6,
                    "provenance": "authored"
                }],
                "controls": ["support_removed", "zero_gravity"]
            })
        };
        // Restoring gravity moment = 4*9.81*0.10 = 3.924 Nm. 3 N * 0.55 m = 1.65 Nm < 3.924 Nm -> holds!
        let stable = evaluate_loads(&tip_req(3.0)).unwrap();
        assert_eq!(stable["overall_state"], "intact_held");
        assert_eq!(stable["body_reports"][0]["tipped"], false);
        assert!(stable["body_reports"][0]["tip_margin_m"].as_f64().unwrap() > 0.03);
        assert_eq!(stable["certified_eligible"], true);

        // 15 N * 0.55 m = 8.25 Nm > 3.924 Nm -> tips over cleanly with verified 240/480 Hz convergence!
        let tipped = evaluate_loads(&tip_req(15.0)).unwrap();
        assert_eq!(tipped["overall_state"], "tipped_over");
        assert_eq!(tipped["body_reports"][0]["tipped"], true);
        assert!(tipped["max_tilt_deg"].as_f64().unwrap() >= 5.0);
        assert_eq!(tipped["convergence"]["verdict_stable"], true);
        assert_eq!(tipped["certified_eligible"], true);
    }

    #[test]
    fn organic_rig_and_perform_six_legged_antennate_continuous_mesh_front_orientation_seams_knees_and_ground_tap_release() {
        // Synthesize a continuous single-surface 6-legged creature facing +Z with:
        // - wide bilateral torso, anterior raised head with painted +Z face (`colors`),
        // - two upward bulbous-tipped antennae/ears on the head crown,
        // - 6 splayed ground-supporting legs with natural knees touching y ~= 0,
        // - UV-seam duplicate vertex chains within weld_eps (testing Union-Find seam closure).
        let capsule_sdf = |p: DVec3, a: DVec3, b: DVec3, r: f64| -> f64 {
            let ab = b - a;
            let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
            (p - (a + ab * t)).length() - r
        };
        let smin = |a: f64, b: f64, k: f64| -> f64 {
            let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
            b * (1.0 - h) + a * h - k * h * (1.0 - h)
        };
        let sdf = |p: DVec3| -> f64 {
            // Smooth continuous oval torso from z=-0.26 to z=+0.10 flowing cleanly into anterior neck + head
            let torso = capsule_sdf(p, DVec3::new(0.0, 0.36, -0.24), DVec3::new(0.0, 0.40, 0.10), 0.145);
            // Slender posterior tail extending straight back along -Z (tests front-vs-rear orientation!)
            let tail = capsule_sdf(p, DVec3::new(0.0, 0.38, -0.24), DVec3::new(0.0, 0.46, -0.56), 0.048);
            // Anterior neck + head dome on +Z (smoothly blended above front torso)
            let neck = capsule_sdf(p, DVec3::new(0.0, 0.44, 0.10), DVec3::new(0.0, 0.64, 0.24), 0.115);
            let head = (p - DVec3::new(0.0, 0.70, 0.30)).length() - 0.165;
            // Two tall upward bulbous-tipped antennae/ears rising from the head crown
            let ant_l_s = capsule_sdf(p, DVec3::new(-0.08, 0.82, 0.32), DVec3::new(-0.28, 1.06, 0.48), 0.044);
            let ant_l_b = (p - DVec3::new(-0.30, 1.08, 0.50)).length() - 0.068;
            let ant_r_s = capsule_sdf(p, DVec3::new(0.08, 0.82, 0.32), DVec3::new(0.28, 1.06, 0.48), 0.044);
            let ant_r_b = (p - DVec3::new(0.30, 1.08, 0.50)).length() - 0.068;
            // 6 splayed bent ground legs (front z=+0.24, mid z=-0.06, rear z=-0.38; left/right X=+-0.46)
            let legs_spec = [
                (DVec3::new(-0.12, 0.38, 0.10), DVec3::new(-0.35, 0.28, 0.22), DVec3::new(-0.46, 0.04, 0.28)),
                (DVec3::new(0.12, 0.38, 0.10), DVec3::new(0.35, 0.28, 0.22), DVec3::new(0.46, 0.04, 0.28)),
                (DVec3::new(-0.13, 0.36, -0.07), DVec3::new(-0.37, 0.27, -0.08), DVec3::new(-0.48, 0.04, -0.08)),
                (DVec3::new(0.13, 0.36, -0.07), DVec3::new(0.37, 0.27, -0.08), DVec3::new(0.48, 0.04, -0.08)),
                (DVec3::new(-0.12, 0.36, -0.23), DVec3::new(-0.34, 0.27, -0.36), DVec3::new(-0.45, 0.04, -0.46)),
                (DVec3::new(0.12, 0.36, -0.23), DVec3::new(0.34, 0.27, -0.36), DVec3::new(0.45, 0.04, -0.46)),
            ];
            let mut d_legs = f64::INFINITY;
            for (hip, knee, foot) in legs_spec {
                let seg1 = capsule_sdf(p, hip, knee, 0.056);
                let seg2 = capsule_sdf(p, knee, foot, 0.048);
                let leg = smin(seg1, seg2, 0.025);
                d_legs = d_legs.min(leg);
            }
            let mut d = smin(torso, neck, 0.05);
            d = smin(d, head, 0.04);
            d = smin(d, tail, 0.03);
            d = smin(d, ant_l_s.min(ant_l_b), 0.025);
            d = smin(d, ant_r_s.min(ant_r_b), 0.025);
            smin(d, d_legs, 0.03)
        };

        let h = 0.038f64;
        let ox = -0.57f64;
        let oy = -0.02f64;
        let oz = -0.57f64;
        let nx = 30usize;
        let ny = 33usize;
        let nz = 32usize;
        let idx3 = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;
        let mut solid = vec![false; nx * ny * nz];
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let p = DVec3::new(
                        ox + (ix as f64 + 0.5) * h,
                        oy + (iy as f64 + 0.5) * h,
                        oz + (iz as f64 + 0.5) * h,
                    );
                    solid[idx3(ix, iy, iz)] = sdf(p) <= 0.0;
                }
            }
        }
        let mut v_map: std::collections::HashMap<(usize, usize, usize), u32> = std::collections::HashMap::new();
        let mut verts: Vec<DVec3> = Vec::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        let mut get_v = |gx: usize, gy: usize, gz: usize| -> u32 {
            *v_map.entry((gx, gy, gz)).or_insert_with(|| {
                let id = verts.len() as u32;
                verts.push(DVec3::new(ox + (gx as f64) * h, oy + (gy as f64) * h, oz + (gz as f64) * h));
                id
            })
        };
        let is_in = |ix: isize, iy: isize, iz: isize| -> bool {
            if ix < 0 || iy < 0 || iz < 0 || ix >= nx as isize || iy >= ny as isize || iz >= nz as isize {
                false
            } else {
                solid[idx3(ix as usize, iy as usize, iz as usize)]
            }
        };
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    if !solid[idx3(ix, iy, iz)] {
                        continue;
                    }
                    let (x, y, z) = (ix as isize, iy as isize, iz as isize);
                    if !is_in(x + 1, y, z) {
                        let q = [get_v(ix + 1, iy, iz), get_v(ix + 1, iy + 1, iz), get_v(ix + 1, iy + 1, iz + 1), get_v(ix + 1, iy, iz + 1)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x - 1, y, z) {
                        let q = [get_v(ix, iy, iz), get_v(ix, iy, iz + 1), get_v(ix, iy + 1, iz + 1), get_v(ix, iy + 1, iz)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y + 1, z) {
                        let q = [get_v(ix, iy + 1, iz), get_v(ix, iy + 1, iz + 1), get_v(ix + 1, iy + 1, iz + 1), get_v(ix + 1, iy + 1, iz)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y - 1, z) {
                        let q = [get_v(ix, iy, iz), get_v(ix + 1, iy, iz), get_v(ix + 1, iy, iz + 1), get_v(ix, iy, iz + 1)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y, z + 1) {
                        let q = [get_v(ix, iy, iz + 1), get_v(ix + 1, iy, iz + 1), get_v(ix + 1, iy + 1, iz + 1), get_v(ix, iy + 1, iz + 1)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y, z - 1) {
                        let q = [get_v(ix, iy, iz), get_v(ix, iy + 1, iz), get_v(ix + 1, iy + 1, iz), get_v(ix + 1, iy, iz)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                }
            }
        }
        let nv = verts.len();
        let mut adj = vec![Vec::new(); nv];
        for t in &tris {
            for &(a, b) in &[(t[0] as usize, t[1] as usize), (t[1] as usize, t[2] as usize), (t[2] as usize, t[0] as usize)] {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
        for _ in 0..4 {
            let prev = verts.clone();
            for i in 0..nv {
                if adj[i].is_empty() {
                    continue;
                }
                let mean = adj[i].iter().fold(DVec3::ZERO, |acc, &nb| acc + prev[nb]) / (adj[i].len() as f64);
                verts[i] = prev[i].lerp(mean, 0.45);
            }
        }
        let mut raw_verts: Vec<[f64; 3]> = verts.iter().map(|p| p.to_array()).collect();
        // Paint orange body + bright cream/dark-eye anterior face on +Z head front
        let mut colors: Vec<[f64; 3]> = verts
            .iter()
            .map(|p| {
                let on_face = p.z > 0.42 && p.y > 0.56 && p.y < 0.84 && p.x.abs() < 0.16;
                let on_eye = p.z > 0.45 && (p.y - 0.74).abs() < 0.05 && (p.x.abs() - 0.075).abs() < 0.035;
                if on_eye {
                    [0.05, 0.05, 0.08]
                } else if on_face {
                    [0.98, 0.94, 0.84]
                } else {
                    [0.88, 0.42, 0.12]
                }
            })
            .collect();

        // Inject UV-seam splits across x > 0 with sub-weld-eps micro-offset (testing Union-Find closure!)
        let mut split_map: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        for tri in &mut tris {
            let cx = (raw_verts[tri[0] as usize][0] + raw_verts[tri[1] as usize][0] + raw_verts[tri[2] as usize][0]) / 3.0;
            if cx > 0.0 {
                for idx in tri.iter_mut() {
                    let old_i = *idx;
                    let new_i = *split_map.entry(old_i).or_insert_with(|| {
                        let nid = raw_verts.len() as u32;
                        let mut p = raw_verts[old_i as usize];
                        p[0] += 1.2e-4; // strictly inside weld_eps (~3.5e-4)
                        raw_verts.push(p);
                        colors.push(colors[old_i as usize]);
                        nid
                    });
                    *idx = new_i;
                }
            }
        }

        let rig = organic_rig(&json!({
            "op": "organic_rig",
            "source_digest": "b".repeat(64),
            "meshes": [{
                "id": "hexapod_antennate",
                "vertices": raw_verts,
                "triangles": tris,
                "colors": colors,
            }]
        }))
        .unwrap();
        assert_eq!(rig["status"], "ok", "rig failed: {rig}");
        let rdiag = &rig["diagnostics"];
        assert_eq!(rdiag["max_seam_weight_diff"].as_f64().unwrap(), 0.0, "seam diff must be exact 0.0: {rdiag}");
        assert!(rdiag["max_weight_sum_err"].as_f64().unwrap() < 1e-6);
        assert_eq!(rdiag["cross_limb_leak_max"].as_f64().unwrap(), 0.0);
        assert_eq!(rdiag["used_vertex_colors"], true);

        let joints = rig["joints"].as_array().unwrap();
        let root_pos = joints[0]["position"].as_array().unwrap();
        assert!(
            root_pos[0].as_f64().unwrap().abs() < 0.08,
            "root should be centered on bilateral X midline, got {:?}",
            root_pos
        );
        let head_j = joints
            .iter()
            .find(|j| j["role"] == "head")
            .expect("expected confident head joint");
        assert!(
            head_j["position"][2].as_f64().unwrap() > root_pos[2].as_f64().unwrap() + 0.05,
            "head must face anterior +Z, got head={head_j} root={:?}",
            root_pos
        );

        let branches = rdiag["branches"].as_array().unwrap();
        let ear_branches: Vec<&Value> = branches.iter().filter(|b| b["role_group"] == "ear").collect();
        let tall_ear_tips: usize = ear_branches
            .iter()
            .filter(|b| b["tip_position"][1].as_f64().unwrap() > 1.0)
            .count();
        assert_eq!(tall_ear_tips, 2, "expected both upward bulbous antennae as ear, got {branches:?}");
        let tail_j = joints.iter().find(|j| j["role"] == "tail_tip").expect("expected posterior tail");
        assert!(
            tail_j["position"][2].as_f64().unwrap() < root_pos[2].as_f64().unwrap() - 0.15,
            "tail must lie posterior (-Z), got {tail_j}"
        );
        let leg_branches: Vec<&Value> = branches
            .iter()
            .filter(|b| matches!(b["role_group"].as_str(), Some("forelimb" | "hindlimb")))
            .collect();
        assert_eq!(leg_branches.len(), 6, "expected 6 ground legs, got {branches:?}");
        for lb in &leg_branches {
            let jids = lb["joint_ids"].as_array().unwrap();
            assert!(
                jids.len() >= 3,
                "every ground leg on 6-legged mesh must receive 3 joints (upper/lower/tip), got {lb}"
            );
            let tip_y = lb["tip_position"][1].as_f64().unwrap();
            assert!(tip_y < 0.15, "upward appendage must never be classed as ground leg: {lb}");
        }
        // Anterior legs (+Z) must be forelimb, posterior legs (-Z) must be hindlimb
        let mean_fore_z: f64 = leg_branches
            .iter()
            .filter(|b| b["role_group"] == "forelimb")
            .map(|b| b["tip_position"][2].as_f64().unwrap())
            .sum::<f64>()
            / 3.0;
        let mean_hind_z: f64 = leg_branches
            .iter()
            .filter(|b| b["role_group"] == "hindlimb")
            .map(|b| b["tip_position"][2].as_f64().unwrap())
            .sum::<f64>()
            / 3.0;
        assert!(
            mean_fore_z > mean_hind_z + 0.15,
            "forelimbs ({mean_fore_z:.3}) must lie anterior to hindlimbs ({mean_hind_z:.3})"
        );

        // Chain straight into `organic_perform` with look + front-foot tap + crouch + jump onto moving raised surface + settle
        let base_beats = json!([
            { "kind": "look", "frames": 36, "target_world": [-0.20, 0.12, 0.54] },
            { "kind": "tap", "frames": 48, "target_world": [-0.26, 0.12, 0.46] },
            { "kind": "crouch", "frames": 28 },
            { "kind": "jump", "frames": 56, "target_world": [0.42, 0.22, 0.30], "landing_support_height_m": 0.22, "support_velocity_mps": [0.08, 0.0, 0.0] },
            { "kind": "settle", "frames": 32, "support_height_m": 0.22, "support_velocity_mps": [0.08, 0.0, 0.0] }
        ]);
        let perf = organic_perform(&json!({
            "op": "organic_perform",
            "fps": 48.0,
            "variant": "measured",
            "joints": rig["joints"],
            "bounds": [rdiag["bounds_min"], rdiag["bounds_max"]],
            "beats": base_beats,
        }))
        .unwrap();
        assert_eq!(perf["status"], "ok", "perform failed: {perf}");
        let pdiag = &perf["diagnostics"];
        assert_eq!(pdiag["capabilities"]["support_chain_count"], 6);
        assert!(pdiag["capabilities"]["secondary_chain_count"].as_u64().unwrap() >= 2);
        assert_eq!(pdiag["quat_flips"], 0);
        assert!(pdiag["max_quat_norm_err"].as_f64().unwrap() < 1e-5);
        assert!(
            pdiag["max_support_height_err_m"].as_f64().unwrap() <= 0.001,
            "3-joint legs must keep support height error <= 1 mm: {pdiag}"
        );
        assert!(
            pdiag["max_stance_drift_m"].as_f64().unwrap() <= 0.002,
            "stance drift must stay <= 2 mm: {pdiag}"
        );
        assert!(
            pdiag["max_stance_slip_mps"].as_f64().unwrap() <= 0.015,
            "stance slip must stay <= 15 mm/s: {pdiag}"
        );

        // Verify exact released-support-leg tap API contract for host engine ground pass!
        let rel_wins = perf["contacts"]["released_support_windows"]
            .as_array()
            .expect("contacts.released_support_windows must be array");
        assert_eq!(rel_wins.len(), 1, "expected 1 released support leg window for tap: {rel_wins:?}");
        let rw = &rel_wins[0];
        assert_eq!(rw["beat_index"], 1);
        assert_eq!(rw["kind"], "tap");
        let rel_chain_id = rw["chain_id"].as_str().unwrap();
        let rel_sole_j = rw["sole_joint_index"].as_u64().unwrap();
        let rel_start = rw["start_frame"].as_u64().unwrap() as usize;
        let rel_end = rw["end_frame"].as_u64().unwrap() as usize;
        assert_eq!(rw["joint_indices"].as_array().unwrap().len(), 3);
        assert!(rel_start < rel_end);

        let tap_tc = pdiag["target_checks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|tc| tc["kind"] == "tap")
            .expect("expected tap target_check");
        assert_eq!(tap_tc["reachable"], true);
        assert!(
            tap_tc["error_m"].as_f64().unwrap() <= 0.015,
            "front-foot tap must reach target within 15 mm: {tap_tc}"
        );
        assert_eq!(tap_tc["chain_id"], rel_chain_id);
        assert_eq!(tap_tc["joint_index"], rel_sole_j);
        assert_eq!(tap_tc["released_support_chain"], true);
        assert_eq!(tap_tc["release_start_frame"], rel_start);
        assert_eq!(tap_tc["release_end_frame"], rel_end);
        let tap_peak_f = tap_tc["frame"].as_u64().unwrap() as usize;
        assert!((rel_start..=rel_end).contains(&tap_peak_f));

        // Verify sole_samples flags during release window (released leg unplanted + released_for_action=true;
        // remaining 5 legs stay planted + released_for_action=false)
        let sole_samples = perf["contacts"]["sole_samples"].as_array().unwrap();
        for f in rel_start..=rel_end {
            let row = sole_samples[f].as_array().unwrap();
            assert_eq!(row.len(), 6);
            let mut released_count = 0usize;
            let mut planted_count = 0usize;
            for entry in row {
                let sj = entry["sole_joint_index"].as_u64().unwrap();
                if sj == rel_sole_j {
                    assert_eq!(entry["planted"], false, "released leg must be unplanted at frame {f}");
                    assert_eq!(entry["released_for_action"], true, "released leg must flag released_for_action at frame {f}");
                    released_count += 1;
                } else {
                    assert_eq!(entry["planted"], true, "other 5 legs must stay planted at frame {f}");
                    assert_eq!(entry["released_for_action"], false);
                    planted_count += 1;
                }
            }
            assert_eq!(released_count, 1);
            assert_eq!(planted_count, 5);
        }
        // Verify stance_windows for released leg close before rel_start and reopen after rel_end
        let rel_stance_wins: Vec<&Value> = perf["contacts"]["stance_windows"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|w| w["chain_id"] == rel_chain_id)
            .collect();
        assert!(
            rel_stance_wins.iter().any(|w| w["end_frame"].as_u64().unwrap() as usize == rel_start - 1),
            "released leg stance window must close right before lift: {rel_stance_wins:?}"
        );
        assert!(
            rel_stance_wins.iter().any(|w| w["start_frame"].as_u64().unwrap() as usize == rel_end + 1),
            "released leg stance window must reopen cleanly upon re-plant: {rel_stance_wins:?}"
        );

        // Verify bit-identical causal prefix when appending a trailing beat
        let mut ext_beats = base_beats.as_array().unwrap().clone();
        ext_beats.push(json!({
            "kind": "look",
            "frames": 30,
            "target_world": [0.4, 0.9, 1.5],
            "support_height_m": 0.22,
            "support_velocity_mps": [0.08, 0.0, 0.0]
        }));
        let perf_ext = organic_perform(&json!({
            "op": "organic_perform",
            "fps": 48.0,
            "variant": "measured",
            "joints": rig["joints"],
            "bounds": [rdiag["bounds_min"], rdiag["bounds_max"]],
            "beats": ext_beats,
        }))
        .unwrap();
        let n_base = perf["poses"].as_array().unwrap().len();
        assert_eq!(
            &perf["poses"].as_array().unwrap()[..n_base],
            &perf_ext["poses"].as_array().unwrap()[..n_base],
            "causal prefix must stay bit-identical when appending trailing beat"
        );
    }

    #[test]
    fn organic_rig_multipart_biped_collapses_boot_and_two_segment_tail_and_demotes_collar() {
        let rot = glam::DQuat::from_rotation_y(0.42);
        let xform = |verts: Vec<[f64; 3]>| -> Vec<[f64; 3]> {
            verts
                .into_iter()
                .map(|p| (rot * DVec3::from_array(p)).to_array())
                .collect()
        };

        let mut meshes = Vec::new();
        let mut add_part = |id: &str, (v, t): (Vec<[f64; 3]>, Vec<[u32; 3]>), bc: [f64; 3], rough: f64| {
            meshes.push(json!({
                "id": id,
                "vertices": xform(v),
                "triangles": t,
                "base_color": bc,
                "roughness": rough,
            }));
        };

        // Torso + Head + bilateral eyes/nose + 2 upright ears + neck collar ring
        add_part("p0", build_uv_sphere(DVec3::new(0.0, 0.48, 0.0), DVec3::new(0.16, 0.21, 0.14), 10, 14), [0.75, 0.32, 0.14], 0.82);
        add_part("p1", build_uv_sphere(DVec3::new(0.0, 0.84, 0.01), DVec3::new(0.17, 0.16, 0.16), 10, 14), [0.78, 0.34, 0.16], 0.82);
        add_part("p2", build_uv_sphere(DVec3::new(-0.065, 0.86, 0.165), DVec3::splat(0.024), 6, 8), [0.05, 0.05, 0.06], 0.12);
        add_part("p3", build_uv_sphere(DVec3::new(0.065, 0.86, 0.165), DVec3::splat(0.024), 6, 8), [0.05, 0.05, 0.06], 0.12);
        add_part("p4", build_uv_sphere(DVec3::new(0.0, 0.81, 0.185), DVec3::new(0.028, 0.020, 0.026), 6, 8), [0.08, 0.06, 0.06], 0.25);
        add_part("p5", build_tapered_capsule(DVec3::new(-0.11, 0.96, 0.0), DVec3::new(-0.16, 1.13, 0.0), 0.048, 0.024, 6, 10), [0.75, 0.32, 0.14], 0.82);
        add_part("p6", build_tapered_capsule(DVec3::new(0.11, 0.96, 0.0), DVec3::new(0.16, 1.13, 0.0), 0.048, 0.024, 6, 10), [0.75, 0.32, 0.14], 0.82);
        // Neck collar ring right at torso-head junction (must NOT become an ear or limb!)
        add_part("p7", build_uv_sphere(DVec3::new(0.0, 0.68, 0.01), DVec3::new(0.115, 0.032, 0.105), 8, 12), [0.10, 0.72, 0.74], 0.55);

        // Two elevated arms
        add_part("p8", build_tapered_capsule(DVec3::new(-0.15, 0.58, 0.0), DVec3::new(-0.40, 0.42, 0.04), 0.054, 0.040, 8, 10), [0.75, 0.32, 0.14], 0.82);
        add_part("p9", build_tapered_capsule(DVec3::new(0.15, 0.58, 0.0), DVec3::new(0.40, 0.42, 0.04), 0.054, 0.040, 8, 10), [0.75, 0.32, 0.14], 0.82);

        // Left single-piece grounded leg; right leg + separate distal boot touching at ankle
        add_part("p10", build_tapered_capsule(DVec3::new(-0.095, 0.30, 0.0), DVec3::new(-0.10, 0.035, 0.01), 0.058, 0.048, 8, 10), [0.22, 0.16, 0.14], 0.80);
        add_part("p11", build_tapered_capsule(DVec3::new(0.095, 0.30, 0.0), DVec3::new(0.10, 0.105, 0.01), 0.058, 0.048, 7, 10), [0.22, 0.16, 0.14], 0.80);
        add_part("p12", build_uv_sphere(DVec3::new(0.10, 0.055, 0.025), DVec3::new(0.055, 0.055, 0.072), 8, 10), [0.18, 0.14, 0.12], 0.60);

        // 2-segment fluffy posterior tail dipping low posteriorly
        add_part("p13", build_tapered_capsule(DVec3::new(0.0, 0.33, -0.12), DVec3::new(0.01, 0.22, -0.34), 0.062, 0.068, 7, 10), [0.76, 0.34, 0.16], 0.85);
        add_part("p14", build_tapered_capsule(DVec3::new(0.01, 0.22, -0.34), DVec3::new(0.03, 0.12, -0.56), 0.068, 0.044, 7, 10), [0.92, 0.86, 0.78], 0.85);

        let rig = organic_rig(&json!({
            "op": "organic_rig",
            "source_digest": "c".repeat(64),
            "meshes": meshes,
        }))
        .unwrap();
        assert_eq!(rig["status"], "ok", "rig failed: {rig}");
        let rdiag = &rig["diagnostics"];
        assert_eq!(rdiag["max_seam_weight_diff"].as_f64().unwrap(), 0.0);
        assert!(rdiag["max_weight_sum_err"].as_f64().unwrap() < 1e-6);
        assert_eq!(rdiag["cross_limb_leak_max"].as_f64().unwrap(), 0.0);
        assert!(
            rig["uncertain_roles"].as_array().unwrap().is_empty(),
            "expected 0 uncertain roles on clean segmented biped, got {}",
            rig["uncertain_roles"]
        );

        let branches = rdiag["branches"].as_array().unwrap();
        let count_role = |g: &str| branches.iter().filter(|b| b["role_group"] == g).count();
        assert_eq!(count_role("head"), 1, "branches={branches:?}");
        assert_eq!(count_role("ear"), 2, "collar must not become a 3rd ear: {branches:?}");
        assert_eq!(count_role("forelimb"), 2, "branches={branches:?}");
        assert_eq!(count_role("hindlimb"), 2, "boot and tail must not become extra hindlimbs: {branches:?}");
        assert_eq!(count_role("tail"), 1, "2-segment tail must collapse into 1 tail branch: {branches:?}");

        let tail_br = branches.iter().find(|b| b["role_group"] == "tail").unwrap();
        assert!(
            tail_br["joint_ids"].as_array().unwrap().len() >= 3,
            "2-segment tail must retain base/mid/tip chain: {tail_br}"
        );

        let perf = organic_perform(&json!({
            "op": "organic_perform",
            "fps": 48.0,
            "variant": "measured",
            "joints": rig["joints"],
            "bounds": [rdiag["bounds_min"], rdiag["bounds_max"]],
            "beats": [
                { "kind": "look", "frames": 24, "target_world": [0.35, 0.90, 1.2] },
                { "kind": "approach", "frames": 36, "distance_m": 0.25 }
            ]
        }))
        .unwrap();
        assert_eq!(perf["status"], "ok", "perform failed: {perf}");
        assert_eq!(perf["diagnostics"]["capabilities"]["support_chain_count"], 2);
        assert_eq!(perf["diagnostics"]["quat_flips"], 0);
    }

    #[test]
    fn organic_rig_multipart_winged_biped_ignores_spotted_belly_shell_and_eye_discs() {
        let mut meshes = Vec::new();
        let mut add_part = |id: &str, (v, t): (Vec<[f64; 3]>, Vec<[u32; 3]>), bc: [f64; 3], rough: f64| {
            meshes.push(json!({
                "id": id,
                "vertices": v,
                "triangles": t,
                "base_color": bc,
                "roughness": rough,
            }));
        };

        // Torso + large curved flush belly patch (> 6% area) hugging the front of torso + 6 tiny spots on belly
        let torso_c = DVec3::new(0.0, 0.44, 0.0);
        let torso_r = DVec3::new(0.21, 0.25, 0.19);
        add_part("m_torso", build_uv_sphere(torso_c, torso_r, 12, 16), [0.46, 0.30, 0.18], 0.84);

        // Curved flush belly patch sitting 5 mm outside front torso surface (`theta` in [0.22*PI, 0.78*PI])
        {
            let stacks = 8usize;
            let slices = 10usize;
            let mut bv = Vec::new();
            let mut bt = Vec::new();
            let br = torso_r + DVec3::splat(0.006);
            for i in 0..=stacks {
                let phi = std::f64::consts::PI * (0.26 + 0.48 * (i as f64) / (stacks as f64));
                for j in 0..=slices {
                    let theta = std::f64::consts::PI * (0.20 + 0.60 * (j as f64) / (slices as f64));
                    let p = torso_c
                        + DVec3::new(
                            br.x * phi.sin() * theta.cos(),
                            br.y * phi.cos(),
                            br.z * phi.sin() * theta.sin(),
                        );
                    bv.push(p.to_array());
                }
            }
            let stride = slices + 1;
            for i in 0..stacks {
                for j in 0..slices {
                    let a = (i * stride + j) as u32;
                    let b = (i * stride + j + 1) as u32;
                    let c = ((i + 1) * stride + j) as u32;
                    let d = ((i + 1) * stride + j + 1) as u32;
                    bt.push([a, c, b]);
                    bt.push([b, c, d]);
                }
            }
            add_part("m_belly_patch", (bv, bt), [0.94, 0.90, 0.80], 0.80);
        }
        // 6 small dark spots sitting flush on the belly patch
        for (si, &(sx, sy)) in [
            (-0.075, 0.50),
            (0.0, 0.52),
            (0.075, 0.50),
            (-0.065, 0.39),
            (0.0, 0.37),
            (0.065, 0.39),
        ]
        .iter()
        .enumerate()
        {
            let nx = sx / torso_r.x;
            let ny = (sy - torso_c.y) / torso_r.y;
            let sz = (1.0 - nx * nx - ny * ny).max(0.05).sqrt() * (torso_r.z + 0.011);
            add_part(
                &format!("m_spot_{si}"),
                build_uv_sphere(DVec3::new(sx, sy, sz), DVec3::new(0.020, 0.016, 0.008), 5, 8),
                [0.36, 0.22, 0.12],
                0.85,
            );
        }

        // Real upper volumetric head + 2 flush cream facial eye-discs + 2 dark eyes + midline beak
        add_part("m_head", build_uv_sphere(DVec3::new(0.0, 0.82, 0.01), DVec3::new(0.18, 0.16, 0.17), 12, 16), [0.46, 0.30, 0.18], 0.84);
        add_part("m_disc_l", build_uv_sphere(DVec3::new(-0.072, 0.84, 0.168), DVec3::new(0.064, 0.064, 0.012), 6, 10), [0.95, 0.92, 0.84], 0.78);
        add_part("m_disc_r", build_uv_sphere(DVec3::new(0.072, 0.84, 0.168), DVec3::new(0.064, 0.064, 0.012), 6, 10), [0.95, 0.92, 0.84], 0.78);
        add_part("m_eye_l", build_uv_sphere(DVec3::new(-0.072, 0.84, 0.184), DVec3::splat(0.023), 6, 8), [0.04, 0.04, 0.05], 0.10);
        add_part("m_eye_r", build_uv_sphere(DVec3::new(0.072, 0.84, 0.184), DVec3::splat(0.023), 6, 8), [0.04, 0.04, 0.05], 0.10);
        add_part("m_beak", build_uv_sphere(DVec3::new(0.0, 0.78, 0.195), DVec3::new(0.028, 0.022, 0.036), 6, 8), [0.94, 0.66, 0.12], 0.35);

        // Two protruding lateral wings (ungrounded) + two grounded feet
        add_part("m_wing_l", build_tapered_capsule(DVec3::new(-0.20, 0.54, 0.0), DVec3::new(-0.52, 0.36, -0.02), 0.082, 0.044, 8, 10), [0.42, 0.27, 0.16], 0.84);
        add_part("m_wing_r", build_tapered_capsule(DVec3::new(0.20, 0.54, 0.0), DVec3::new(0.52, 0.36, -0.02), 0.082, 0.044, 8, 10), [0.42, 0.27, 0.16], 0.84);
        add_part("m_foot_l", build_tapered_capsule(DVec3::new(-0.10, 0.22, 0.0), DVec3::new(-0.11, 0.04, 0.02), 0.060, 0.050, 7, 10), [0.92, 0.64, 0.14], 0.55);
        add_part("m_foot_r", build_tapered_capsule(DVec3::new(0.10, 0.22, 0.0), DVec3::new(0.11, 0.04, 0.02), 0.060, 0.050, 7, 10), [0.92, 0.64, 0.14], 0.55);

        let rig = organic_rig(&json!({
            "op": "organic_rig",
            "source_digest": "d".repeat(64),
            "meshes": meshes,
        }))
        .unwrap();
        assert_eq!(rig["status"], "ok", "rig failed: {rig}");
        let rdiag = &rig["diagnostics"];
        assert_eq!(rdiag["max_seam_weight_diff"].as_f64().unwrap(), 0.0);
        assert_eq!(rdiag["cross_limb_leak_max"].as_f64().unwrap(), 0.0);
        assert!(
            rig["uncertain_roles"].as_array().unwrap().is_empty(),
            "expected 0 uncertain roles on winged biped, got {}",
            rig["uncertain_roles"]
        );

        let joints = rig["joints"].as_array().unwrap();
        let head_j = joints.iter().find(|j| j["role"] == "head").expect("missing head joint");
        assert!(
            head_j["position"][1].as_f64().unwrap() > 0.65,
            "head must sit on upper skull rather than belly patch, got {head_j}"
        );

        let branches = rdiag["branches"].as_array().unwrap();
        let count_role = |g: &str| branches.iter().filter(|b| b["role_group"] == g).count();
        assert_eq!(count_role("head"), 1, "branches={branches:?}");
        assert_eq!(count_role("ear"), 0, "wings/eye-discs/beak must not become ears: {branches:?}");
        assert_eq!(count_role("forelimb"), 2, "expected 2 upper wing forelimbs: {branches:?}");
        assert_eq!(count_role("hindlimb"), 2, "expected 2 grounded hindlimb feet: {branches:?}");
        assert!(
            rdiag["ornament_component_count"].as_u64().unwrap() >= 11,
            "belly patch, spots, facial discs, eyes, and beak should bind as ornaments: {rdiag}"
        );
    }

    #[test]
    fn organic_rig_continuous_quadruped_with_curved_tail_and_crown_horn_keeps_four_legs() {
        let sdf = |p: DVec3| -> f64 {
            let smin = |a: f64, b: f64, k: f64| -> f64 {
                let h = (k - (a - b).abs()).max(0.0) / k;
                a.min(b) - h * h * k * 0.25
            };
            let torso = capsule_sdf(p, DVec3::new(0.0, 0.42, -0.22), DVec3::new(0.0, 0.44, 0.20), 0.135);
            let neck = capsule_sdf(p, DVec3::new(0.0, 0.48, 0.18), DVec3::new(0.0, 0.64, 0.34), 0.095);
            let head = (p - DVec3::new(0.0, 0.68, 0.40)).length() - 0.145;
            // Single bright red dorsal horn on top of head
            let horn = capsule_sdf(p, DVec3::new(0.0, 0.78, 0.36), DVec3::new(0.0, 0.96, 0.33), 0.038);
            // Slightly off-center elevated rear tail
            let tail_a = capsule_sdf(p, DVec3::new(0.0, 0.48, -0.30), DVec3::new(0.04, 0.56, -0.46), 0.042);
            let tail_b = capsule_sdf(p, DVec3::new(0.04, 0.56, -0.46), DVec3::new(0.10, 0.64, -0.58), 0.036);
            let tail = smin(tail_a, tail_b, 0.02);
            let legs_spec = [
                (DVec3::new(-0.15, 0.38, 0.18), DVec3::new(-0.17, 0.04, 0.19)),
                (DVec3::new(0.15, 0.38, 0.18), DVec3::new(0.17, 0.04, 0.19)),
                (DVec3::new(-0.15, 0.38, -0.20), DVec3::new(-0.17, 0.04, -0.21)),
                (DVec3::new(0.15, 0.38, -0.20), DVec3::new(0.17, 0.04, -0.21)),
            ];
            let mut d_legs = f64::INFINITY;
            for (hip, foot) in legs_spec {
                d_legs = d_legs.min(capsule_sdf(p, hip, foot, 0.050));
            }
            let mut d = smin(torso, neck, 0.04);
            d = smin(d, head, 0.04);
            d = smin(d, horn, 0.02);
            d = smin(d, tail, 0.025);
            smin(d, d_legs, 0.025)
        };

        let h = 0.034f64;
        let ox = -0.34f64;
        let oy = -0.04f64;
        let oz = -0.68f64;
        let nx = 20usize;
        let ny = 32usize;
        let nz = 40usize;
        let idx3 = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;
        let mut solid = vec![false; nx * ny * nz];
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let p = DVec3::new(
                        ox + (ix as f64 + 0.5) * h,
                        oy + (iy as f64 + 0.5) * h,
                        oz + (iz as f64 + 0.5) * h,
                    );
                    solid[idx3(ix, iy, iz)] = sdf(p) <= 0.0;
                }
            }
        }
        let mut v_map: std::collections::HashMap<(usize, usize, usize), u32> = std::collections::HashMap::new();
        let mut verts: Vec<DVec3> = Vec::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        let mut get_v = |gx: usize, gy: usize, gz: usize| -> u32 {
            *v_map.entry((gx, gy, gz)).or_insert_with(|| {
                let id = verts.len() as u32;
                verts.push(DVec3::new(ox + (gx as f64) * h, oy + (gy as f64) * h, oz + (gz as f64) * h));
                id
            })
        };
        let is_in = |ix: isize, iy: isize, iz: isize| -> bool {
            if ix < 0 || iy < 0 || iz < 0 || ix >= nx as isize || iy >= ny as isize || iz >= nz as isize {
                false
            } else {
                solid[idx3(ix as usize, iy as usize, iz as usize)]
            }
        };
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    if !solid[idx3(ix, iy, iz)] {
                        continue;
                    }
                    let (x, y, z) = (ix as isize, iy as isize, iz as isize);
                    if !is_in(x + 1, y, z) {
                        let q = [get_v(ix + 1, iy, iz), get_v(ix + 1, iy + 1, iz), get_v(ix + 1, iy + 1, iz + 1), get_v(ix + 1, iy, iz + 1)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x - 1, y, z) {
                        let q = [get_v(ix, iy, iz), get_v(ix, iy, iz + 1), get_v(ix, iy + 1, iz + 1), get_v(ix, iy + 1, iz)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y + 1, z) {
                        let q = [get_v(ix, iy + 1, iz), get_v(ix, iy + 1, iz + 1), get_v(ix + 1, iy + 1, iz + 1), get_v(ix + 1, iy + 1, iz)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y - 1, z) {
                        let q = [get_v(ix, iy, iz), get_v(ix + 1, iy, iz), get_v(ix + 1, iy, iz + 1), get_v(ix, iy, iz + 1)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y, z + 1) {
                        let q = [get_v(ix, iy, iz + 1), get_v(ix + 1, iy, iz + 1), get_v(ix + 1, iy + 1, iz + 1), get_v(ix, iy + 1, iz + 1)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y, z - 1) {
                        let q = [get_v(ix, iy, iz), get_v(ix, iy + 1, iz), get_v(ix + 1, iy + 1, iz), get_v(ix + 1, iy, iz)];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                }
            }
        }
        let nv = verts.len();
        let mut adj = vec![Vec::new(); nv];
        for t in &tris {
            for &(a, b) in &[(t[0] as usize, t[1] as usize), (t[1] as usize, t[2] as usize), (t[2] as usize, t[0] as usize)] {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
        for _ in 0..4 {
            let prev = verts.clone();
            for i in 0..nv {
                if adj[i].is_empty() {
                    continue;
                }
                let mean = adj[i].iter().fold(DVec3::ZERO, |acc, &nb| acc + prev[nb]) / (adj[i].len() as f64);
                verts[i] = prev[i].lerp(mean, 0.45);
            }
        }
        let raw_verts: Vec<[f64; 3]> = verts.iter().map(|p| p.to_array()).collect();
        let colors: Vec<[f64; 3]> = verts
            .iter()
            .map(|p| {
                let on_horn = p.y > 0.80 && p.z > 0.28 && p.z < 0.42 && p.x.abs() < 0.07;
                let on_eye = p.z > 0.48 && (p.y - 0.71).abs() < 0.042 && (p.x.abs() - 0.062).abs() < 0.030;
                let on_snout = p.z > 0.50 && (p.y - 0.64).abs() < 0.036 && p.x.abs() < 0.055;
                if on_eye {
                    [0.04, 0.04, 0.06]
                } else if on_snout {
                    [0.96, 0.90, 0.80]
                } else if on_horn {
                    [0.92, 0.14, 0.14]
                } else {
                    [0.20, 0.44, 0.82]
                }
            })
            .collect();

        let rig = organic_rig(&json!({
            "op": "organic_rig",
            "source_digest": "e".repeat(64),
            "meshes": [{
                "id": "quad_horn_tail",
                "vertices": raw_verts,
                "triangles": tris,
                "colors": colors,
            }]
        }))
        .unwrap();
        assert_eq!(rig["status"], "ok", "rig failed: {rig}");
        let rdiag = &rig["diagnostics"];
        assert_eq!(rdiag["max_seam_weight_diff"].as_f64().unwrap(), 0.0);
        assert_eq!(rdiag["cross_limb_leak_max"].as_f64().unwrap(), 0.0);

        let joints = rig["joints"].as_array().unwrap();
        let root_z = joints[0]["position"][2].as_f64().unwrap();
        let head_j = joints.iter().find(|j| j["role"] == "head").expect("expected confident head joint");
        assert!(head_j["position"][2].as_f64().unwrap() > root_z + 0.08, "head={head_j}");

        let branches = rdiag["branches"].as_array().unwrap();
        let fore_cnt = branches.iter().filter(|b| b["role_group"] == "forelimb").count();
        let hind_cnt = branches.iter().filter(|b| b["role_group"] == "hindlimb").count();
        let tail_cnt = branches.iter().filter(|b| b["role_group"] == "tail").count();
        assert_eq!(fore_cnt, 2, "expected 2 forelimbs (not nuked to uncertain!): {branches:?}");
        assert_eq!(hind_cnt, 2, "expected 2 hindlimbs (not nuked to uncertain!): {branches:?}");
        assert_eq!(tail_cnt, 1, "expected 1 posterior curved tail: {branches:?}");
        for lb in branches.iter().filter(|b| matches!(b["role_group"].as_str(), Some("forelimb" | "hindlimb"))) {
            assert!(lb["joint_ids"].as_array().unwrap().len() >= 3, "expected 3-joint ground leg: {lb}");
            assert!(lb["tip_position"][1].as_f64().unwrap() < 0.16, "horn must not become a leg: {lb}");
        }

        let perf = organic_perform(&json!({
            "op": "organic_perform",
            "fps": 48.0,
            "variant": "measured",
            "joints": rig["joints"],
            "bounds": [rdiag["bounds_min"], rdiag["bounds_max"]],
            "beats": [{ "kind": "approach", "frames": 36, "distance_m": 0.24 }]
        }))
        .unwrap();
        assert_eq!(perf["status"], "ok", "perform failed: {perf}");
        assert_eq!(perf["diagnostics"]["capabilities"]["support_chain_count"], 4);
    }

    #[test]
    fn organic_rig_preserves_uncertainty_on_unpaired_asymmetric_third_leg() {
        let mut meshes = Vec::new();
        let mut add_part = |id: &str, (v, t): (Vec<[f64; 3]>, Vec<[u32; 3]>), bc: [f64; 3]| {
            meshes.push(json!({
                "id": id,
                "vertices": v,
                "triangles": t,
                "base_color": bc,
            }));
        };
        add_part("a0", build_uv_sphere(DVec3::new(0.0, 0.50, 0.0), DVec3::new(0.17, 0.22, 0.15), 10, 14), [0.5, 0.5, 0.55]);
        add_part("a1", build_uv_sphere(DVec3::new(0.0, 0.86, 0.01), DVec3::new(0.16, 0.15, 0.15), 10, 14), [0.5, 0.5, 0.55]);
        add_part("a2", build_uv_sphere(DVec3::new(-0.06, 0.88, 0.155), DVec3::splat(0.022), 6, 8), [0.05, 0.05, 0.05]);
        add_part("a3", build_uv_sphere(DVec3::new(0.06, 0.88, 0.155), DVec3::splat(0.022), 6, 8), [0.05, 0.05, 0.05]);
        // Two symmetric arms
        add_part("a4", build_tapered_capsule(DVec3::new(-0.16, 0.60, 0.0), DVec3::new(-0.42, 0.46, 0.0), 0.05, 0.038, 7, 10), [0.5, 0.5, 0.55]);
        add_part("a5", build_tapered_capsule(DVec3::new(0.16, 0.60, 0.0), DVec3::new(0.42, 0.46, 0.0), 0.05, 0.038, 7, 10), [0.5, 0.5, 0.55]);
        // Two symmetric grounded legs
        add_part("a6", build_tapered_capsule(DVec3::new(-0.10, 0.30, -0.02), DVec3::new(-0.10, 0.03, -0.02), 0.056, 0.048, 7, 10), [0.5, 0.5, 0.55]);
        add_part("a7", build_tapered_capsule(DVec3::new(0.10, 0.30, -0.02), DVec3::new(0.10, 0.03, -0.02), 0.056, 0.048, 7, 10), [0.5, 0.5, 0.55]);
        // Unpaired asymmetric 3rd grounded leg sticking straight down off the right anterior flank
        add_part("a8", build_tapered_capsule(DVec3::new(0.12, 0.36, 0.08), DVec3::new(0.24, 0.03, 0.16), 0.052, 0.045, 7, 10), [0.5, 0.5, 0.55]);

        let rig = organic_rig(&json!({
            "op": "organic_rig",
            "source_digest": "f".repeat(64),
            "meshes": meshes,
        }))
        .unwrap();
        assert_eq!(rig["status"], "ok", "rig failed: {rig}");
        let rdiag = &rig["diagnostics"];
        let branches = rdiag["branches"].as_array().unwrap();
        let fore_cnt = branches.iter().filter(|b| b["role_group"] == "forelimb").count();
        let hind_cnt = branches.iter().filter(|b| b["role_group"] == "hindlimb").count();
        let tail_cnt = branches.iter().filter(|b| b["role_group"] == "tail").count();
        let branch_cnt = branches.iter().filter(|b| b["role_group"] == "branch").count();
        assert_eq!(fore_cnt, 2, "symmetric arms should remain confident: {branches:?}");
        assert_eq!(hind_cnt, 2, "symmetric legs should remain confident: {branches:?}");
        assert_eq!(tail_cnt, 0, "steep anterior-lateral 3rd leg must not be mislabeled as tail: {branches:?}");
        assert_eq!(branch_cnt, 1, "unpaired asymmetric 3rd leg must stay uncertain branch: {branches:?}");
        assert!(
            !rig["uncertain_roles"].as_array().unwrap().is_empty(),
            "unpaired asymmetric 3rd leg must surface in uncertain_roles: {rig}"
        );
    }

    #[test]
    fn organic_rig_multipart_embedded_belly_and_eye_discs_selects_real_head() {
        let mut meshes = Vec::new();
        let mut add_part = |id: &str, (v, t): (Vec<[f64; 3]>, Vec<[u32; 3]>), bc: [f64; 3], rough: f64| {
            meshes.push(json!({
                "id": id,
                "vertices": v,
                "triangles": t,
                "base_color": bc,
                "roughness": rough,
            }));
        };

        // Torso + deeply-embedded closed-ellipsoid belly (back half buried inside torso, front protrudes ~1.2 cm!)
        add_part("e_torso", build_uv_sphere(DVec3::new(0.0, 0.405, 0.010), DVec3::new(0.21, 0.222, 0.21), 12, 16), [0.28, 0.11, 0.05], 0.85);
        add_part("e_belly", build_uv_sphere(DVec3::new(0.0, 0.414, 0.093), DVec3::new(0.16, 0.186, 0.141), 12, 16), [0.92, 0.73, 0.54], 0.80);
        // 6 symmetric spots sitting on the belly front (must NOT trick belly into head!)
        for (si, &(sx, sy)) in [
            (-0.038, 0.340),
            (-0.047, 0.395),
            (-0.056, 0.450),
            (0.038, 0.340),
            (0.047, 0.395),
            (0.056, 0.450),
        ]
        .iter()
        .enumerate()
        {
            add_part(
                &format!("e_spot_{si}"),
                build_uv_sphere(DVec3::new(sx, sy, 0.229), DVec3::new(0.012, 0.012, 0.009), 5, 8),
                [0.28, 0.11, 0.05],
                0.85,
            );
        }

        // Larger upper volumetric head + 2 embedded closed-ellipsoid facial eye-discs + nested eyes/pupils/glints + beak
        add_part("e_head", build_uv_sphere(DVec3::new(0.0, 0.803, 0.017), DVec3::new(0.24, 0.228, 0.227), 12, 16), [0.28, 0.11, 0.05], 0.85);
        for (tag, sgn) in [("l", -1.0f64), ("r", 1.0f64)] {
            add_part(&format!("e_disc_{tag}"), build_uv_sphere(DVec3::new(sgn * 0.105, 0.805, 0.145), DVec3::new(0.092, 0.125, 0.080), 10, 12), [0.92, 0.73, 0.54], 0.80);
            add_part(&format!("e_iris_{tag}"), build_uv_sphere(DVec3::new(sgn * 0.108, 0.820, 0.210), DVec3::new(0.068, 0.078, 0.032), 8, 10), [0.99, 0.40, 0.06], 0.40);
            add_part(&format!("e_pupil_{tag}"), build_uv_sphere(DVec3::new(sgn * 0.108, 0.820, 0.232), DVec3::new(0.050, 0.062, 0.022), 8, 10), [0.01, 0.01, 0.01], 0.12);
            add_part(&format!("e_glint_{tag}"), build_uv_sphere(DVec3::new(sgn * 0.088, 0.844, 0.250), DVec3::splat(0.015), 5, 8), [0.98, 0.99, 0.96], 0.05);
        }
        add_part("e_beak", build_uv_sphere(DVec3::new(0.0, 0.752, 0.245), DVec3::new(0.030, 0.055, 0.042), 6, 8), [0.99, 0.40, 0.06], 0.45);

        // Two protruding lateral wings + two grounded feet
        add_part("e_wing_l", build_tapered_capsule(DVec3::new(-0.19, 0.44, 0.0), DVec3::new(-0.40, 0.42, -0.01), 0.105, 0.052, 8, 12), [0.13, 0.04, 0.02], 0.85);
        add_part("e_wing_r", build_tapered_capsule(DVec3::new(0.19, 0.44, 0.0), DVec3::new(0.40, 0.42, -0.01), 0.105, 0.052, 8, 12), [0.13, 0.04, 0.02], 0.85);
        add_part("e_foot_l", build_tapered_capsule(DVec3::new(-0.126, 0.22, 0.02), DVec3::new(-0.126, 0.035, 0.02), 0.062, 0.054, 7, 10), [0.99, 0.40, 0.06], 0.55);
        add_part("e_foot_r", build_tapered_capsule(DVec3::new(0.126, 0.22, 0.02), DVec3::new(0.126, 0.035, 0.02), 0.062, 0.054, 7, 10), [0.99, 0.40, 0.06], 0.55);

        let rig = organic_rig(&json!({
            "op": "organic_rig",
            "source_digest": "1".repeat(64),
            "meshes": meshes,
        }))
        .unwrap();
        assert_eq!(rig["status"], "ok", "rig failed: {rig}");
        let rdiag = &rig["diagnostics"];
        assert_eq!(rdiag["max_seam_weight_diff"].as_f64().unwrap(), 0.0);
        assert_eq!(rdiag["cross_limb_leak_max"].as_f64().unwrap(), 0.0);
        assert!(rig["uncertain_roles"].as_array().unwrap().is_empty());

        let joints = rig["joints"].as_array().unwrap();
        let head_idx = joints.iter().position(|j| j["role"] == "head").expect("missing head joint");
        let head_y = joints[head_idx]["position"][1].as_f64().unwrap();
        assert!(
            head_y > 0.62,
            "head must be on real upper skull (not embedded belly at y~0.42), got y={head_y:.4} joints={joints:?}"
        );

        let branches = rdiag["branches"].as_array().unwrap();
        let count_role = |g: &str| branches.iter().filter(|b| b["role_group"] == g).count();
        assert_eq!(count_role("head"), 1, "branches={branches:?}");
        assert_eq!(count_role("ear"), 0, "embedded eye-discs & real head must not become ears: {branches:?}");
        assert_eq!(count_role("forelimb"), 2, "expected 2 wing forelimbs: {branches:?}");
        assert_eq!(count_role("hindlimb"), 2, "expected 2 grounded hindlimb feet: {branches:?}");

        // Verify eyes, pupils, and glints are bound 100% rigidly to `head`!
        let out_meshes = rig["meshes"].as_array().unwrap();
        for fid in ["e_pupil_l", "e_pupil_r", "e_glint_l", "e_glint_r", "e_beak"] {
            let fm = out_meshes.iter().find(|m| m["id"] == fid).unwrap();
            let js = fm["joints"].as_array().unwrap();
            let ws = fm["weights"].as_array().unwrap();
            for (jv, wv) in js.iter().zip(ws.iter()) {
                assert_eq!(
                    jv[0].as_u64().unwrap() as usize,
                    head_idx,
                    "{fid} must bind to head joint {head_idx}, got {jv:?} {wv:?}"
                );
                assert!(wv[0].as_f64().unwrap() > 0.99);
            }
        }
    }

    #[test]
    fn organic_rig_multipart_tucked_two_segment_arms_and_three_segment_legs_offaxis() {
        let rot = glam::DQuat::from_rotation_y(137.0_f64.to_radians());
        let xform = |verts: Vec<[f64; 3]>| -> Vec<[f64; 3]> {
            verts
                .into_iter()
                .map(|p| (rot * DVec3::from_array(p)).to_array())
                .collect()
        };

        let mut meshes = Vec::new();
        let mut add_part = |id: &str, (v, t): (Vec<[f64; 3]>, Vec<[u32; 3]>), bc: [f64; 3]| {
            meshes.push(json!({
                "id": id,
                "vertices": xform(v),
                "triangles": t,
                "base_color": bc,
            }));
        };

        // Torso + large head + bilateral eyes/glints/mouth + 2 ears with inner linings + compact rear pom-pom
        add_part("b_torso", build_uv_sphere(DVec3::new(0.0, 0.70, 0.0), DVec3::new(0.24, 0.36, 0.22), 12, 16), [0.0, 0.33, 0.19]);
        add_part("b_pom", build_uv_sphere(DVec3::new(0.0, 0.56, -0.24), DVec3::new(0.11, 0.12, 0.11), 8, 10), [0.95, 0.95, 0.95]);
        add_part("b_head", build_uv_sphere(DVec3::new(0.0, 1.18, 0.04), DVec3::new(0.32, 0.31, 0.30), 12, 16), [0.09, 0.87, 0.51]);
        for (tag, sgn) in [("l", -1.0f64), ("r", 1.0f64)] {
            add_part(&format!("b_eye_{tag}"), build_uv_sphere(DVec3::new(sgn * 0.14, 1.19, 0.33), DVec3::new(0.055, 0.075, 0.025), 6, 8), [0.0, 0.0, 0.02]);
            add_part(&format!("b_glint_{tag}"), build_uv_sphere(DVec3::new(sgn * 0.13, 1.23, 0.35), DVec3::splat(0.014), 5, 6), [1.0, 1.0, 1.0]);
            add_part(&format!("b_ear_{tag}"), build_tapered_capsule(DVec3::new(sgn * 0.18, 1.44, 0.02), DVec3::new(sgn * 0.30, 2.08, -0.04), 0.11, 0.06, 8, 12), [0.0, 0.51, 0.28]);
            add_part(&format!("b_ear_in_{tag}"), build_uv_sphere(DVec3::new(sgn * 0.24, 1.78, 0.04), DVec3::new(0.055, 0.26, 0.015), 8, 10), [0.95, 0.15, 0.12]);
        }
        add_part("b_mouth", build_uv_sphere(DVec3::new(0.0, 1.07, 0.34), DVec3::new(0.065, 0.018, 0.014), 6, 8), [0.0, 0.0, 0.02]);

        // 3-segment grounded legs (thigh -> shin -> foot) interlocking at hip, knee, and ankle
        for (tag, sgn) in [("l", -1.0f64), ("r", 1.0f64)] {
            add_part(&format!("b_thigh_{tag}"), build_tapered_capsule(DVec3::new(sgn * 0.16, 0.56, 0.02), DVec3::new(sgn * 0.18, 0.32, 0.03), 0.13, 0.095, 8, 12), [0.0, 0.51, 0.28]);
            add_part(&format!("b_shin_{tag}"), build_tapered_capsule(DVec3::new(sgn * 0.18, 0.36, 0.03), DVec3::new(sgn * 0.18, 0.11, 0.03), 0.088, 0.070, 8, 12), [0.0, 0.33, 0.19]);
            add_part(&format!("b_foot_{tag}"), build_uv_sphere(DVec3::new(sgn * 0.18, 0.08, 0.09), DVec3::new(0.095, 0.080, 0.165), 8, 12), [0.09, 0.87, 0.51]);
        }

        // 2-segment tucked arms resting close alongside torso & grazing thigh (upper_arm -> forearm)
        for (tag, sgn) in [("l", -1.0f64), ("r", 1.0f64)] {
            add_part(&format!("b_uarm_{tag}"), build_tapered_capsule(DVec3::new(sgn * 0.21, 0.86, 0.05), DVec3::new(sgn * 0.24, 0.58, 0.09), 0.074, 0.066, 8, 12), [0.0, 0.33, 0.19]);
            add_part(&format!("b_farm_{tag}"), build_tapered_capsule(DVec3::new(sgn * 0.24, 0.64, 0.09), DVec3::new(sgn * 0.26, 0.38, 0.18), 0.072, 0.076, 8, 12), [0.09, 0.87, 0.51]);
        }

        let rig = organic_rig(&json!({
            "op": "organic_rig",
            "source_digest": "2".repeat(64),
            "meshes": meshes,
        }))
        .unwrap();
        assert_eq!(rig["status"], "ok", "rig failed: {rig}");
        let rdiag = &rig["diagnostics"];
        assert_eq!(rdiag["max_seam_weight_diff"].as_f64().unwrap(), 0.0);
        assert_eq!(rdiag["cross_limb_leak_max"].as_f64().unwrap(), 0.0);
        assert!(rig["uncertain_roles"].as_array().unwrap().is_empty());

        let branches = rdiag["branches"].as_array().unwrap();
        let count_role = |g: &str| branches.iter().filter(|b| b["role_group"] == g).count();
        assert_eq!(count_role("head"), 1, "branches={branches:?}");
        assert_eq!(count_role("ear"), 2, "branches={branches:?}");
        assert_eq!(count_role("forelimb"), 2, "tucked 2-segment arms must survive Stage 1 and emit 2 forelimbs: {branches:?}");
        assert_eq!(count_role("hindlimb"), 2, "3-segment legs must collapse into 2 hindlimbs: {branches:?}");
        for fb in branches.iter().filter(|b| b["role_group"] == "forelimb") {
            assert!(fb["joint_ids"].as_array().unwrap().len() >= 3, "tucked arm must keep upper/lower/tip: {fb}");
        }
        for hb in branches.iter().filter(|b| b["role_group"] == "hindlimb") {
            assert!(hb["joint_ids"].as_array().unwrap().len() >= 3, "3-segment leg must keep upper/lower/tip: {hb}");
        }

        // Facial eyes, glints, and mouth must bind rigidly to head
        let joints = rig["joints"].as_array().unwrap();
        let head_idx = joints.iter().position(|j| j["role"] == "head").unwrap();
        let out_meshes = rig["meshes"].as_array().unwrap();
        for fid in ["b_eye_l", "b_eye_r", "b_glint_l", "b_glint_r", "b_mouth"] {
            let fm = out_meshes.iter().find(|m| m["id"] == fid).unwrap();
            let js = fm["joints"].as_array().unwrap();
            let ws = fm["weights"].as_array().unwrap();
            assert_eq!(js[0][0].as_u64().unwrap() as usize, head_idx, "{fid} not bound to head");
            assert!(ws[0][0].as_f64().unwrap() > 0.99);
        }
    }

    /// Build a smoothed watertight single-surface mesh from an analytic SDF on a regular grid.
    fn voxelize_sdf_mesh<F: Fn(DVec3) -> f64>(
        sdf: F,
        origin: DVec3,
        step: f64,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let idx3 = |ix: usize, iy: usize, iz: usize| (ix * ny + iy) * nz + iz;
        let mut solid = vec![false; nx * ny * nz];
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let p = origin
                        + DVec3::new(
                            (ix as f64 + 0.5) * step,
                            (iy as f64 + 0.5) * step,
                            (iz as f64 + 0.5) * step,
                        );
                    solid[idx3(ix, iy, iz)] = sdf(p) <= 0.0;
                }
            }
        }
        let mut v_map: std::collections::HashMap<(usize, usize, usize), u32> =
            std::collections::HashMap::new();
        let mut verts: Vec<DVec3> = Vec::new();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        let mut get_v = |gx: usize, gy: usize, gz: usize| -> u32 {
            *v_map.entry((gx, gy, gz)).or_insert_with(|| {
                let id = verts.len() as u32;
                verts.push(
                    origin
                        + DVec3::new(
                            (gx as f64) * step,
                            (gy as f64) * step,
                            (gz as f64) * step,
                        ),
                );
                id
            })
        };
        let is_in = |ix: isize, iy: isize, iz: isize| -> bool {
            if ix < 0
                || iy < 0
                || iz < 0
                || ix >= nx as isize
                || iy >= ny as isize
                || iz >= nz as isize
            {
                false
            } else {
                solid[idx3(ix as usize, iy as usize, iz as usize)]
            }
        };
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    if !solid[idx3(ix, iy, iz)] {
                        continue;
                    }
                    let (x, y, z) = (ix as isize, iy as isize, iz as isize);
                    if !is_in(x + 1, y, z) {
                        let q = [
                            get_v(ix + 1, iy, iz),
                            get_v(ix + 1, iy + 1, iz),
                            get_v(ix + 1, iy + 1, iz + 1),
                            get_v(ix + 1, iy, iz + 1),
                        ];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x - 1, y, z) {
                        let q = [
                            get_v(ix, iy, iz),
                            get_v(ix, iy, iz + 1),
                            get_v(ix, iy + 1, iz + 1),
                            get_v(ix, iy + 1, iz),
                        ];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y + 1, z) {
                        let q = [
                            get_v(ix, iy + 1, iz),
                            get_v(ix, iy + 1, iz + 1),
                            get_v(ix + 1, iy + 1, iz + 1),
                            get_v(ix + 1, iy + 1, iz),
                        ];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y - 1, z) {
                        let q = [
                            get_v(ix, iy, iz),
                            get_v(ix + 1, iy, iz),
                            get_v(ix + 1, iy, iz + 1),
                            get_v(ix, iy, iz + 1),
                        ];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y, z + 1) {
                        let q = [
                            get_v(ix, iy, iz + 1),
                            get_v(ix + 1, iy, iz + 1),
                            get_v(ix + 1, iy + 1, iz + 1),
                            get_v(ix, iy + 1, iz + 1),
                        ];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                    if !is_in(x, y, z - 1) {
                        let q = [
                            get_v(ix, iy, iz),
                            get_v(ix, iy + 1, iz),
                            get_v(ix + 1, iy + 1, iz),
                            get_v(ix + 1, iy, iz),
                        ];
                        tris.push([q[0], q[1], q[2]]);
                        tris.push([q[0], q[2], q[3]]);
                    }
                }
            }
        }
        let nv = verts.len();
        let mut adj = vec![Vec::new(); nv];
        for t in &tris {
            for &(a, b) in &[
                (t[0] as usize, t[1] as usize),
                (t[1] as usize, t[2] as usize),
                (t[2] as usize, t[0] as usize),
            ] {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
        for _ in 0..4 {
            let prev = verts.clone();
            for i in 0..nv {
                if adj[i].is_empty() {
                    continue;
                }
                let mean =
                    adj[i].iter().map(|&nb| prev[nb]).sum::<DVec3>() / (adj[i].len() as f64);
                verts[i] = prev[i].lerp(mean, 0.45);
            }
        }
        (verts.into_iter().map(|p| p.to_array()).collect(), tris)
    }

    /// Measure global stretched triangle area fraction (`max(l/l0, l0/l) > 1.48`) and painted-face
    /// edge stretch ratio range under an LBS pose.
    fn measure_lbs_stretch_and_face_rigidity(
        rest: &[[f64; 3]],
        posed: &[DVec3],
        tris: &[[u32; 3]],
        is_face_vert: &[bool],
    ) -> (f64, f64, f64, DVec3, f64, [usize; 3]) {
        let mut total_area = 0.0f64;
        let mut stretched_area = 0.0f64;
        let mut face_min_ratio = f64::INFINITY;
        let mut face_max_ratio = 0.0f64;
        let mut worst_pos = DVec3::ZERO;
        let mut worst_err = 1.0f64;
        let mut worst_tri = [0usize; 3];
        for t in tris {
            let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let a0 = DVec3::from_array(rest[i0]);
            let b0 = DVec3::from_array(rest[i1]);
            let c0 = DVec3::from_array(rest[i2]);
            let area = 0.5 * (b0 - a0).cross(c0 - a0).length();
            if area <= 1e-12 {
                continue;
            }
            total_area += area;
            let a1 = posed[i0];
            let b1 = posed[i1];
            let c1 = posed[i2];
            let edges = [
                ((b0 - a0).length(), (b1 - a1).length()),
                ((c0 - b0).length(), (c1 - b1).length()),
                ((a0 - c0).length(), (a1 - c1).length()),
            ];
            let mut tri_max_err = 1.0f64;
            let all_face = is_face_vert[i0] && is_face_vert[i1] && is_face_vert[i2];
            for (l0, l1) in edges {
                if l0 <= 1e-9 {
                    continue;
                }
                let r = l1 / l0;
                let err = r.max(1.0 / r.max(1e-9));
                if err > tri_max_err {
                    tri_max_err = err;
                }
                if all_face {
                    face_min_ratio = face_min_ratio.min(r);
                    face_max_ratio = face_max_ratio.max(r);
                }
            }
            if tri_max_err > worst_err {
                worst_err = tri_max_err;
                worst_pos = (a0 + b0 + c0) / 3.0;
                worst_tri = [i0, i1, i2];
            }
            if tri_max_err > 1.48 {
                stretched_area += area;
            }
        }
        let frac = if total_area > 1e-12 {
            stretched_area / total_area
        } else {
            0.0
        };
        (frac, face_min_ratio, face_max_ratio, worst_pos, worst_err, worst_tri)
    }

    #[test]
    fn organic_rig_continuous_thick_necked_quadruped_with_face_mask_crest_and_grounded_feet() {
        let smin = |a: f64, b: f64, k: f64| -> f64 {
            let h = (k - (a - b).abs()).max(0.0) / k;
            a.min(b) - h * h * k * 0.25
        };
        let sdf = |p: DVec3| -> f64 {
            // Thick tailless horizontal torso + thick neck + forward skull dome + short dorsal crest
            let torso = capsule_sdf(
                p,
                DVec3::new(0.0, 0.44, -0.22),
                DVec3::new(0.0, 0.46, 0.22),
                0.175,
            );
            let neck = capsule_sdf(
                p,
                DVec3::new(0.0, 0.48, 0.20),
                DVec3::new(0.0, 0.62, 0.40),
                0.155,
            );
            let skull = (p - DVec3::new(0.0, 0.66, 0.46)).length() - 0.165;
            let crest = capsule_sdf(
                p,
                DVec3::new(0.0, 0.80, 0.40),
                DVec3::new(0.0, 0.83, 0.28),
                0.045,
            );
            let mut d = smin(torso, neck, 0.06);
            d = smin(d, skull, 0.05);
            d = smin(d, crest, 0.03);
            // 4 bent grounded legs with distinct foot pads
            for s in [-1.0f64, 1.0f64] {
                let f_up = capsule_sdf(
                    p,
                    DVec3::new(s * 0.14, 0.42, 0.18),
                    DVec3::new(s * 0.18, 0.22, 0.23),
                    0.056,
                );
                let f_lo = capsule_sdf(
                    p,
                    DVec3::new(s * 0.18, 0.22, 0.23),
                    DVec3::new(s * 0.18, 0.05, 0.20),
                    0.048,
                );
                let f_pad = capsule_sdf(
                    p,
                    DVec3::new(s * 0.18, 0.045, 0.20),
                    DVec3::new(s * 0.18, 0.045, 0.27),
                    0.045,
                );
                let h_up = capsule_sdf(
                    p,
                    DVec3::new(s * 0.14, 0.42, -0.20),
                    DVec3::new(s * 0.18, 0.22, -0.25),
                    0.058,
                );
                let h_lo = capsule_sdf(
                    p,
                    DVec3::new(s * 0.18, 0.22, -0.25),
                    DVec3::new(s * 0.18, 0.05, -0.22),
                    0.048,
                );
                let h_pad = capsule_sdf(
                    p,
                    DVec3::new(s * 0.18, 0.045, -0.22),
                    DVec3::new(s * 0.18, 0.045, -0.15),
                    0.045,
                );
                d = smin(d, f_up, 0.035);
                d = smin(d, f_lo, 0.025);
                d = smin(d, f_pad, 0.02);
                d = smin(d, h_up, 0.035);
                d = smin(d, h_lo, 0.025);
                d = smin(d, h_pad, 0.02);
            }
            d
        };

        let (base_verts, tris) =
            voxelize_sdf_mesh(sdf, DVec3::new(-0.36, -0.02, -0.46), 0.036, 20, 27, 32);
        let mut is_face_vert = vec![false; base_verts.len()];
        let colors: Vec<[f64; 3]> = base_verts
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let p = DVec3::from_array(*v);
                let in_mask = p.z >= 0.50 && p.x.abs() <= 0.155 && (p.y - 0.66).abs() <= 0.125;
                let eye_l = (p - DVec3::new(-0.062, 0.68, 0.61)).length() < 0.046;
                let eye_r = (p - DVec3::new(0.062, 0.68, 0.61)).length() < 0.046;
                if in_mask {
                    is_face_vert[i] = true;
                    if eye_l || eye_r {
                        // Dark eyes matching body tone enclosed as holes inside the bright mask
                        [0.06, 0.08, 0.14]
                    } else {
                        [0.92, 0.90, 0.84]
                    }
                } else if p.y > 0.78 && p.z > 0.22 && p.z < 0.46 {
                    [0.82, 0.14, 0.12]
                } else {
                    [0.06, 0.08, 0.14]
                }
            })
            .collect();

        for &ang in &[0.0f64, 113.0f64.to_radians()] {
            let rot = glam::DQuat::from_rotation_y(ang);
            let verts: Vec<[f64; 3]> = base_verts
                .iter()
                .map(|v| (rot * DVec3::from_array(*v)).to_array())
                .collect();
            let rig = organic_rig(&json!({
                "op": "organic_rig",
                "source_digest": "3".repeat(64),
                "meshes": [{ "id": "quad_cont", "vertices": verts, "triangles": tris, "colors": colors }],
                "up": [0, 1, 0],
            }))
            .unwrap();
            assert_eq!(rig["status"], "ok", "thick-necked quadruped failed at ang={ang}: {rig}");
            let diag = &rig["diagnostics"];
            assert_eq!(diag["structural_component_count"], 1);
            assert_eq!(diag["max_seam_weight_diff"].as_f64().unwrap(), 0.0);
            assert_eq!(diag["cross_limb_leak_max"].as_f64().unwrap(), 0.0);

            let joints = rig["joints"].as_array().unwrap();
            let head_j = joints.iter().find(|j| j["role"] == "head").expect("missing head");
            let neck_j = joints.iter().find(|j| j["role"] == "neck").expect("missing neck");
            let expected_fwd = rot * DVec3::Z;
            let rf_arr = head_j["rest_front"]
                .as_array()
                .expect("head joint must emit rest_front on continuous mesh");
            let rf = DVec3::new(
                rf_arr[0].as_f64().unwrap(),
                rf_arr[1].as_f64().unwrap(),
                rf_arr[2].as_f64().unwrap(),
            );
            assert!(
                rf.dot(expected_fwd) > 0.92,
                "head rest_front misaligned at ang={ang}: got {rf:?}, expected {expected_fwd:?}"
            );

            let branches = diag["branches"].as_array().unwrap();
            let tail_cnt = branches.iter().filter(|b| b["role_group"] == "tail").count();
            let leg_branches: Vec<&Value> = branches
                .iter()
                .filter(|b| matches!(b["role_group"].as_str(), Some("forelimb" | "hindlimb" | "limb")))
                .collect();
            assert_eq!(tail_cnt, 0, "tailless quadruped must not hallucinate tail: {branches:?}");
            assert_eq!(leg_branches.len(), 4, "expected 4 grounded legs: {branches:?}");
            for lb in &leg_branches {
                assert!(
                    lb["joint_ids"].as_array().unwrap().len() >= 3,
                    "each grounded leg must emit 3 joints (upper/lower/tip): {lb}"
                );
            }

            // Verify optional `diagnostics.head_face` detected internal dark eyes & 100% rigid face
            let hf = &diag["head_face"];
            assert!(hf.is_object(), "expected diagnostics.head_face: {diag}");
            assert_eq!(hf["has_eye_pair"], true, "expected enclosed eye pair detection: {hf}");
            assert!(
                hf["min_head_weight"].as_f64().unwrap() >= 0.98,
                "painted face must bind rigidly to head: {hf}"
            );
            assert!(!hf["samples"].as_array().unwrap().is_empty());

            // Live LBS compound gaze turns:
            // (a) 45-deg pure cervical turn (`20 deg neck + 25 deg head`, spine held at 0), and
            // (b) 55-deg full upper-body gaze (`12 deg spine + 19 deg neck + 24 deg head`):
            // BOTH must keep total stretched area < 0.5% AND painted face 100% rigid!
            let mj = rig["meshes"][0]["joints"].as_array().unwrap();
            let mw = rig["meshes"][0]["weights"].as_array().unwrap();
            let neck_parent_id = neck_j["parent"].as_str().unwrap().to_string();
            for (label, sp_deg, nk_deg, hd_deg) in [
                ("45-deg cervical", 0.0f64, 20.0f64, 25.0f64),
                ("55-deg spine+cervical", 12.0f64, 19.0f64, 24.0f64),
            ] {
                let mut pose = std::collections::HashMap::new();
                if sp_deg.abs() > 0.0 && neck_parent_id != "root" {
                    pose.insert(
                        neck_parent_id.clone(),
                        glam::DQuat::from_rotation_y(sp_deg.to_radians()),
                    );
                }
                pose.insert(
                    neck_j["id"].as_str().unwrap().to_string(),
                    glam::DQuat::from_rotation_y(nk_deg.to_radians()),
                );
                pose.insert(
                    head_j["id"].as_str().unwrap().to_string(),
                    glam::DQuat::from_rotation_y(hd_deg.to_radians()),
                );
                let posed = apply_lbs_pose(joints, &verts, mj, mw, &pose);
                let (stretch_frac, face_min_r, face_max_r, worst_p, worst_err, wt) =
                    measure_lbs_stretch_and_face_rigidity(&verts, &posed, &tris, &is_face_vert);
                assert!(
                    stretch_frac < 0.005,
                    "{label} gaze turn stretched {stretch_frac:.4} (> 0.005) at ang={ang}, worst_err={worst_err:.3} at {worst_p:?}, wt_j=[{},{},{}], wt_w=[{},{},{}]",
                    mj[wt[0]], mj[wt[1]], mj[wt[2]], mw[wt[0]], mw[wt[1]], mw[wt[2]]
                );
                assert!(
                    face_min_r >= 0.99 && face_max_r <= 1.01,
                    "painted face sheared during {label} gaze turn: [{face_min_r:.4}, {face_max_r:.4}]"
                );
            }

            // Live LBS 50-deg forelimb tap-lift + 35-deg knee-flex (pre-aim tap pose alone):
            // armpit/shoulder transition across `root <-> spine <-> forelimb` must stay < 0.5%!
            let fore_upper = joints
                .iter()
                .find(|j| j["role"] == "forelimb_upper")
                .expect("missing forelimb_upper");
            let fore_lower = joints
                .iter()
                .find(|j| j["parent"] == fore_upper["id"])
                .expect("missing forelimb_lower");
            let tap_axis = (rot * DVec3::X).normalize();
            let mut tap_pose = std::collections::HashMap::new();
            tap_pose.insert(
                fore_upper["id"].as_str().unwrap().to_string(),
                glam::DQuat::from_axis_angle(tap_axis, -50.0f64.to_radians()),
            );
            tap_pose.insert(
                fore_lower["id"].as_str().unwrap().to_string(),
                glam::DQuat::from_axis_angle(tap_axis, 35.0f64.to_radians()),
            );
            let tap_posed = apply_lbs_pose(joints, &verts, mj, mw, &tap_pose);
            let (tap_stretch, _, _, tap_wp, tap_we, tap_wt) =
                measure_lbs_stretch_and_face_rigidity(&verts, &tap_posed, &tris, &is_face_vert);
            assert!(
                tap_stretch < 0.005,
                "50-deg forelimb tap alone stretched {tap_stretch:.4} (> 0.005) at ang={ang}, worst_err={tap_we:.3} at {tap_wp:?}, wt_j=[{},{},{}], wt_w=[{},{},{}], fu={} fl={}",
                mj[tap_wt[0]], mj[tap_wt[1]], mj[tap_wt[2]], mw[tap_wt[0]], mw[tap_wt[1]], mw[tap_wt[2]],
                fore_upper["position"], fore_lower["position"]
            );

            // Grounded sole vertices must bind solidly to `*_tip` foot joints
            let min_y = verts
                .iter()
                .map(|v| v[1])
                .fold(f64::INFINITY, f64::min);
            let mut sole_cnt = 0usize;
            let mut sole_tip_w = 0.0f64;
            for (vi, v) in verts.iter().enumerate() {
                if v[1] <= min_y + 0.025 {
                    sole_cnt += 1;
                    let j4 = mj[vi].as_array().unwrap();
                    let w4 = mw[vi].as_array().unwrap();
                    for k in 0..4 {
                        let ji = j4[k].as_u64().unwrap() as usize;
                        if joints[ji]["role"].as_str().unwrap().ends_with("_tip") {
                            sole_tip_w += w4[k].as_f64().unwrap();
                        }
                    }
                }
            }
            assert!(sole_cnt >= 8);
            let mean_sole_tip = sole_tip_w / (sole_cnt as f64);
            assert!(
                mean_sole_tip >= 0.88,
                "grounded soles must bind solidly to foot tips (>=0.88), got {mean_sole_tip:.3}"
            );
        }
    }

    #[test]
    fn organic_rig_continuous_broad_domed_hexapod_with_antennae_turns_head_without_face_shear_or_neck_pinch() {
        let smin = |a: f64, b: f64, k: f64| -> f64 {
            let h = (k - (a - b).abs()).max(0.0) / k;
            a.min(b) - h * h * k * 0.25
        };
        let sdf = |p: DVec3| -> f64 {
            // Broad fused thorax + elevated anterior skull dome
            let thorax = capsule_sdf(
                p,
                DVec3::new(0.0, 0.36, -0.22),
                DVec3::new(0.0, 0.42, 0.08),
                0.185,
            );
            let head_dome = (p - DVec3::new(0.0, 0.56, 0.24)).length() - 0.185;
            let mut d = smin(thorax, head_dome, 0.075);
            // Two tall upward crown antennae (with bright contrasting dorsal tips!)
            for s in [-1.0f64, 1.0f64] {
                let ant = capsule_sdf(
                    p,
                    DVec3::new(s * 0.07, 0.70, 0.24),
                    DVec3::new(s * 0.15, 0.98, 0.28),
                    0.036,
                );
                d = smin(d, ant, 0.025);
            }
            // Six bent arched grounded legs
            for s in [-1.0f64, 1.0f64] {
                for &z_row in &[-0.24f64, -0.02f64, 0.18f64] {
                    let hip = DVec3::new(s * 0.16, 0.34, z_row);
                    let knee = DVec3::new(s * 0.35, 0.24, z_row + 0.03);
                    let foot = DVec3::new(s * 0.37, 0.045, z_row + 0.04);
                    let u_seg = capsule_sdf(p, hip, knee, 0.046);
                    let l_seg = capsule_sdf(p, knee, foot, 0.042);
                    d = smin(d, u_seg, 0.025);
                    d = smin(d, l_seg, 0.02);
                }
            }
            d
        };

        let (verts, tris) =
            voxelize_sdf_mesh(sdf, DVec3::new(-0.475, -0.02, -0.44), 0.038, 25, 29, 26);
        let mut is_face_vert = vec![false; verts.len()];
        let colors: Vec<[f64; 3]> = verts
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let p = DVec3::from_array(*v);
                let in_mask = p.z >= 0.33 && p.x.abs() <= 0.145 && (p.y - 0.58).abs() <= 0.105;
                let eye_l = (p - DVec3::new(-0.062, 0.60, 0.415)).length() < 0.046;
                let eye_r = (p - DVec3::new(0.062, 0.60, 0.415)).length() < 0.046;
                if in_mask {
                    is_face_vert[i] = true;
                    if eye_l || eye_r {
                        [0.07, 0.09, 0.15]
                    } else {
                        [0.92, 0.91, 0.86]
                    }
                } else if p.y > 0.86 {
                    // Bright contrasting dorsal antenna tips (must NOT spoof eye-pair detection!)
                    [0.12, 0.88, 0.96]
                } else {
                    [0.07, 0.09, 0.15]
                }
            })
            .collect();

        let rig = organic_rig(&json!({
            "op": "organic_rig",
            "source_digest": "4".repeat(64),
            "meshes": [{ "id": "hex_dome", "vertices": verts, "triangles": tris, "colors": colors }],
            "up": [0, 1, 0],
        }))
        .unwrap();
        assert_eq!(rig["status"], "ok", "broad-domed hexapod rig failed: {rig}");
        let diag = &rig["diagnostics"];
        assert_eq!(diag["structural_component_count"], 1);
        assert_eq!(diag["max_seam_weight_diff"].as_f64().unwrap(), 0.0);
        assert_eq!(diag["cross_limb_leak_max"].as_f64().unwrap(), 0.0);

        let joints = rig["joints"].as_array().unwrap();
        let head_j = joints.iter().find(|j| j["role"] == "head").expect("missing head");
        let neck_j = joints.iter().find(|j| j["role"] == "neck").expect("missing neck");
        let rf_arr = head_j["rest_front"]
            .as_array()
            .expect("head joint must emit rest_front");
        let rf = DVec3::new(
            rf_arr[0].as_f64().unwrap(),
            rf_arr[1].as_f64().unwrap(),
            rf_arr[2].as_f64().unwrap(),
        );
        assert!(
            rf.dot(DVec3::Z) > 0.92,
            "cyan crown antennae must not hijack head rest_front: got {rf:?}"
        );

        let branches = diag["branches"].as_array().unwrap();
        let ear_cnt = branches.iter().filter(|b| b["role_group"] == "ear").count();
        let leg_branches: Vec<&Value> = branches
            .iter()
            .filter(|b| matches!(b["role_group"].as_str(), Some("forelimb" | "hindlimb" | "limb")))
            .collect();
        assert_eq!(ear_cnt, 2, "expected 2 crown antennae ears: {branches:?}");
        assert_eq!(leg_branches.len(), 6, "expected 6 grounded legs: {branches:?}");
        for lb in &leg_branches {
            assert!(
                lb["joint_ids"].as_array().unwrap().len() >= 3,
                "every hexapod leg must preserve upper/lower/tip joints: {lb}"
            );
        }

        let hf = &diag["head_face"];
        assert!(hf.is_object(), "expected diagnostics.head_face: {diag}");
        assert_eq!(hf["has_eye_pair"], true, "expected internal eye pair on face mask: {hf}");
        assert!(
            hf["min_head_weight"].as_f64().unwrap() >= 0.98,
            "hexapod painted face must bind rigidly to head: {hf}"
        );

        // Live LBS compound dome gaze turns:
        // (a) +36-deg & -36-deg pure cervical turns (`16 deg neck + 20 deg head`), and
        // (b) 42-deg full upper-body gaze (`6 deg spine + 16 deg neck + 20 deg head`):
        // ALL must keep total stretched area < 0.5% AND painted face 100% rigid!
        let mj = rig["meshes"][0]["joints"].as_array().unwrap();
        let mw = rig["meshes"][0]["weights"].as_array().unwrap();
        let neck_parent_id = neck_j["parent"].as_str().unwrap().to_string();
        for (label, sp_deg, nk_deg, hd_deg) in [
            ("+36-deg dome cervical", 0.0f64, 16.0f64, 20.0f64),
            ("-36-deg dome cervical", 0.0f64, -16.0f64, -20.0f64),
            ("42-deg dome spine+cervical", 6.0f64, 16.0f64, 20.0f64),
        ] {
            let mut pose = std::collections::HashMap::new();
            if sp_deg.abs() > 0.0 && neck_parent_id != "root" {
                pose.insert(
                    neck_parent_id.clone(),
                    glam::DQuat::from_rotation_y(sp_deg.to_radians()),
                );
            }
            pose.insert(
                neck_j["id"].as_str().unwrap().to_string(),
                glam::DQuat::from_rotation_y(nk_deg.to_radians()),
            );
            pose.insert(
                head_j["id"].as_str().unwrap().to_string(),
                glam::DQuat::from_rotation_y(hd_deg.to_radians()),
            );
            let posed = apply_lbs_pose(joints, &verts, mj, mw, &pose);
            let (stretch_frac, face_min_r, face_max_r, worst_p, worst_err, wt) =
                measure_lbs_stretch_and_face_rigidity(&verts, &posed, &tris, &is_face_vert);
            assert!(
                stretch_frac < 0.005,
                "{label} gaze turn stretched {stretch_frac:.4} (> 0.005), worst_err={worst_err:.3} at {worst_p:?}, wt_j=[{},{},{}], wt_w=[{},{},{}]",
                mj[wt[0]], mj[wt[1]], mj[wt[2]], mw[wt[0]], mw[wt[1]], mw[wt[2]]
            );
            assert!(
                face_min_r >= 0.99 && face_max_r <= 1.01,
                "dome painted face sheared during {label} gaze turn: [{face_min_r:.4}, {face_max_r:.4}]"
            );
        }
    }

    #[test]
    fn breakable_prop_light_mast_rated_hold_overload_release_secondary_contact_and_controls() {
        let req = json!({
            "op": "breakable_prop",
            "schema": "bluedraft.breakable-prop.v1",
            "duration_s": 2.5,
            "fps": 48,
            "floor_y_m": 0.0,
            "gravity_mps2": [0.0, -9.81, 0.0],
            "bodies": [
                {
                    "id": "mast",
                    "held": true,
                    "mass_kg": 12.0,
                    "pos_m": [0.0, 1.0, 0.0],
                    "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "boxes": [
                        {"id": "post", "center_m": [0.0, 0.0, 0.0], "half_m": [0.1, 1.0, 0.1], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
                    ]
                },
                {
                    "id": "arm",
                    "held": false,
                    "mass_kg": 2.0,
                    "pos_m": [0.55, 1.8, 0.0],
                    "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "boxes": [
                        {"id": "rail", "center_m": [0.0, 0.0, 0.0], "half_m": [0.45, 0.07, 0.08], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
                    ]
                },
                {
                    "id": "lamp",
                    "held": false,
                    "mass_kg": 1.0,
                    "pos_m": [0.86, 1.63, 0.0],
                    "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "boxes": [
                        {"id": "housing", "center_m": [0.0, 0.0, 0.0], "half_m": [0.12, 0.10, 0.08], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
                    ]
                }
            ],
            "bonds": [
                {"id": "socket", "a": "mast", "b": "arm", "at_m": [0.1, 1.8, 0.0], "max_force_n": 150.0, "max_torque_nm": 70.0},
                {"id": "clip", "a": "arm", "b": "lamp", "at_m": [0.86, 1.73, 0.0], "max_force_n": 2000.0, "max_torque_nm": 500.0}
            ],
            "load": {
                "body": "lamp",
                "at_m": [0.93, 1.63, 0.0],
                "direction": [0.0, -1.0, 0.0],
                "start_s": 0.35,
                "duration_s": 0.05,
                "rated_n": 10.0,
                "overload_n": 200.0
            }
        });

        let res = perform(&req).expect("light mast breakable_prop should succeed");
        assert_eq!(res["schema"], "bluedraft.breakable-prop-result.v1");
        assert_eq!(res["status"], "verified", "unexpected status: {res}");
        assert_eq!(res["body_ids"], json!(["mast", "arm", "lamp"]));

        let checks = &res["checks"];
        assert_eq!(checks["rated_hold"], true);
        assert_eq!(checks["support_removed"], true);
        assert_eq!(checks["zero_gravity"], true);
        assert_eq!(checks["converged"], true);
        assert_eq!(checks["velocity_inherited"], true);
        assert_eq!(checks["secondary_contact"], true);
        assert!(checks["max_prebreak_drift_m"].as_f64().unwrap() <= 1e-7);
        assert!(checks["release_delta_s"].as_f64().unwrap() <= 1.0 / 240.0 + 1e-9);
        assert!(res["diagnostics"]["convergence"]["impact_delta_s"].as_f64().unwrap() < 0.01);
        assert!(res["diagnostics"]["convergence"]["impact_pos_diff_m"].as_f64().unwrap() < 0.01);
        assert!(res["diagnostics"]["convergence"]["impact_rot_diff_deg"].as_f64().unwrap() < 2.5);
        assert!(res["diagnostics"]["residuals"]["max_penetration_m"].as_f64().unwrap() < 0.002);

        let events = res["events"].as_array().unwrap();
        let rel = events.iter().find(|e| e["kind"] == "release").expect("release event");
        assert_eq!(rel["bond_id"], "socket");
        assert_eq!(rel["body_id"], "arm");
        assert!((rel["time_s"].as_f64().unwrap() - 0.35).abs() < 1e-6);
        let imp = events.iter().find(|e| e["kind"] == "impact").expect("impact event");
        assert!(imp["time_s"].as_f64().unwrap() > 0.35);

        let frames = res["frames"].as_array().unwrap();
        assert!(frames.len() >= 120);
        assert_eq!(frames[0]["time_s"].as_f64().unwrap(), 0.0);
        assert!((frames.last().unwrap()["time_s"].as_f64().unwrap() - 2.5).abs() < 1e-9);
        for w in frames.windows(2) {
            let t0 = w[0]["time_s"].as_f64().unwrap() as f32;
            let t1 = w[1]["time_s"].as_f64().unwrap() as f32;
            assert!(t1 > t0, "frames must be strictly increasing at f32: {t0} -> {t1}");
        }
        // Eccentric load must impart real rotation (non-identity quaternion after release)
        let last_q = frames.last().unwrap()["poses"][1]["quat_xyzw"].as_array().unwrap();
        let q_last = glam::DQuat::from_xyzw(
            last_q[0].as_f64().unwrap(),
            last_q[1].as_f64().unwrap(),
            last_q[2].as_f64().unwrap(),
            last_q[3].as_f64().unwrap(),
        );
        let rot_deg = (2.0 * q_last.w.abs().clamp(0.0, 1.0).acos()).to_degrees();
        assert!(rot_deg > 5.0, "expected real angular pitching after eccentric release, got {rot_deg} deg");
    }

    #[test]
    fn breakable_prop_transformed_u_compound_offgrid_load_and_rejects_bad_inputs() {
        // Rotated assembly with a 3-box flush U-shaped compound body and off-grid load start
        let rot_y = glam::DQuat::from_rotation_y(37.0_f64.to_radians());
        let tx = |p: DVec3| -> [f64; 3] {
            let w = rot_y * p + DVec3::new(0.4, 0.0, -0.3);
            [w.x, w.y, w.z]
        };
        let q_arr = [rot_y.x, rot_y.y, rot_y.z, rot_y.w];
        let req = json!({
            "op": "breakable_prop",
            "schema": "bluedraft.breakable-prop.v1",
            "duration_s": 2.2,
            "fps": 48,
            "floor_y_m": 0.0,
            "gravity_mps2": [0.0, -9.81, 0.0],
            "bodies": [
                {
                    "id": "stand",
                    "held": true,
                    "mass_kg": 15.0,
                    "pos_m": tx(DVec3::new(0.0, 0.9, 0.0)),
                    "quat_xyzw": q_arr,
                    "boxes": [
                        {"id": "column", "center_m": [0.0, 0.0, 0.0], "half_m": [0.12, 0.9, 0.12], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
                    ]
                },
                {
                    "id": "u_yoke",
                    "held": false,
                    "mass_kg": 2.5,
                    "pos_m": tx(DVec3::new(0.42, 1.5, 0.0)),
                    "quat_xyzw": q_arr,
                    "boxes": [
                        {"id": "spine", "center_m": [-0.25, 0.0, 0.0], "half_m": [0.05, 0.08, 0.18], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
                        {"id": "prong_l", "center_m": [0.05, 0.0, -0.14], "half_m": [0.25, 0.08, 0.04], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
                        {"id": "prong_r", "center_m": [0.05, 0.0, 0.14], "half_m": [0.25, 0.08, 0.04], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
                    ]
                },
                {
                    "id": "payload",
                    "held": false,
                    "mass_kg": 1.2,
                    "pos_m": tx(DVec3::new(0.76, 1.5, 0.14)),
                    "quat_xyzw": q_arr,
                    "boxes": [
                        {"id": "block", "center_m": [0.0, 0.0, 0.0], "half_m": [0.06, 0.08, 0.06], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
                    ]
                }
            ],
            "bonds": [
                {"id": "mount", "a": "stand", "b": "u_yoke", "at_m": tx(DVec3::new(0.12, 1.5, 0.0)), "max_force_n": 180.0, "max_torque_nm": 65.0},
                {"id": "bolt", "a": "u_yoke", "b": "payload", "at_m": tx(DVec3::new(0.72, 1.5, 0.14)), "max_force_n": 2500.0, "max_torque_nm": 600.0}
            ],
            "load": {
                "body": "payload",
                "at_m": tx(DVec3::new(0.78, 1.5, 0.14)),
                "direction": [0.0, -1.0, 0.0],
                "start_s": 0.333,
                "duration_s": 0.06,
                "rated_n": 8.0,
                "overload_n": 180.0
            }
        });

        let res = perform(&req).expect("rotated U-compound breakable_prop should succeed");
        assert_eq!(res["status"], "verified", "rotated U-compound failed: {res}");
        let rel = res["events"].as_array().unwrap().iter().find(|e| e["kind"] == "release").unwrap();
        assert!((rel["time_s"].as_f64().unwrap() - 0.333).abs() < 1e-6);

        // Reject overlapping internal boxes
        let mut overlap = req.clone();
        overlap["bodies"][1]["boxes"][1]["center_m"] = json!([-0.22, 0.0, -0.14]);
        assert!(perform(&overlap).is_err(), "overlapping compound boxes must be rejected");

        // Reject bad schema
        let mut bad_schema = req.clone();
        bad_schema["schema"] = json!("bluedraft.breakable-prop.v99");
        assert!(perform(&bad_schema).is_err());

        // Reject two held roots
        let mut two_held = req.clone();
        two_held["bodies"][1]["held"] = json!(true);
        assert!(perform(&two_held).is_err());
    }

    #[test]
    fn audit_skin_fold_rigid_invariance_parallel_sheets_local_crease_and_self_contact() {
        // Build a clean 4x4 planar skin patch (two sheets separated by 2 mm to test non-intersecting parallel sheets!)
        let mut rest: Vec<[f64; 3]> = Vec::new();
        let mut tris: Vec<[usize; 3]> = Vec::new();
        for sheet in 0..2 {
            let y = (sheet as f64) * 0.002;
            let base = rest.len();
            for iz in 0..5 {
                for ix in 0..5 {
                    rest.push([ix as f64 * 0.05, y, iz as f64 * 0.05]);
                }
            }
            for iz in 0..4 {
                for ix in 0..4 {
                    let i00 = base + iz * 5 + ix;
                    let i10 = i00 + 1;
                    let i01 = i00 + 5;
                    let i11 = i01 + 1;
                    tris.push([i00, i01, i10]);
                    tris.push([i10, i01, i11]);
                }
            }
        }

        // 1. Arbitrary 3D rigid rotation + translation must produce 0 foldovers, 0 pinches, 0 self_contacts!
        let r_rigid = glam::DQuat::from_euler(glam::EulerRot::YXZ, 1.13, -0.47, 0.62);
        let t_rigid = DVec3::new(-1.3, 2.7, 0.85);
        let posed_rigid: Vec<[f64; 3]> = rest
            .iter()
            .map(|&p| {
                let q = r_rigid * DVec3::from_array(p) + t_rigid;
                [q.x, q.y, q.z]
            })
            .collect();
        let ok_res = perform(&json!({
            "op": "audit_skin_fold",
            "positions": rest,
            "posed": posed_rigid,
            "triangles": tris,
        }))
        .expect("rigid audit_skin_fold should succeed");
        assert_eq!(ok_res["schema"], "bluedraft.skin-fold.v1");
        assert_eq!(ok_res["status"], "verified", "rigid + 2mm parallel sheets should pass: {ok_res}");
        assert_eq!(ok_res["foldovers"], 0);
        assert_eq!(ok_res["pinches"], 0);
        assert_eq!(ok_res["self_contacts"], 0);

        // 2. Synthetic localized crease foldover (fold one interior flap back 160 deg onto its neighbor)
        let mut posed_fold = rest.clone();
        // Fold row iz=0 on upper sheet back over row iz=1 -> sharp >150 deg dihedral foldover
        for ix in 0..5 {
            let idx = 25 + ix;
            posed_fold[idx] = [ix as f64 * 0.05, 0.008, 0.095];
        }
        let fold_res = perform(&json!({
            "op": "audit_skin_fold",
            "positions": rest,
            "posed": posed_fold,
            "triangles": tris,
        }))
        .expect("foldover audit_skin_fold should succeed");
        assert_eq!(fold_res["status"], "failed");
        assert!(fold_res["foldovers"].as_u64().unwrap() > 0, "expected foldover detection: {fold_res}");

        // 3. True non-adjacent self-contact (poke one non-adjacent sheet through the other sheet)
        let mut posed_pierce = rest.clone();
        // Push center vertex of upper sheet (sheet 1, ix=2, iz=2) cleanly through lower sheet (y = 0.0) to y = -0.02
        posed_pierce[25 + 2 * 5 + 2][1] = -0.02;
        let pierce_res = perform(&json!({
            "op": "audit_skin_fold",
            "positions": rest,
            "posed": posed_pierce,
            "triangles": tris,
        }))
        .expect("pierce audit_skin_fold should succeed");
        assert_eq!(pierce_res["status"], "failed");
        assert!(pierce_res["self_contacts"].as_u64().unwrap() > 0, "expected self_contact detection: {pierce_res}");

        // 4. Rest-pose pre-existing intersection rotated rigidly MUST stay verified with 0 new self_contacts
        let mut rest_x = rest.clone();
        rest_x[25 + 2 * 5 + 2][1] = -0.02;
        let posed_x_rigid: Vec<[f64; 3]> = rest_x
            .iter()
            .map(|&p| {
                let q = r_rigid * DVec3::from_array(p) + t_rigid;
                [q.x, q.y, q.z]
            })
            .collect();
        let pre_res = perform(&json!({
            "op": "audit_skin_fold",
            "positions": rest_x,
            "posed": posed_x_rigid,
            "triangles": tris,
        }))
        .expect("rest-preexisting rigid audit should succeed");
        assert_eq!(pre_res["status"], "verified");
        assert_eq!(pre_res["self_contacts"], 0);
        assert!(pre_res["diagnostics"]["rest_preexisting_intersections"].as_u64().unwrap() > 0);
    }

    #[test]
    fn breakable_prop_u_gap_no_envelope_collision_and_failure_unknown_states() {
        // Place a fixed vertical pin strictly inside the hollow U-gap of a 3-box U-bracket!
        // A naive whole-body AABB/convex-hull collider would falsely snag the pin; exact OBB compounds pass cleanly!
        let req = json!({
            "op": "breakable_prop",
            "schema": "bluedraft.breakable-prop.v1",
            "duration_s": 2.0,
            "fps": 48,
            "floor_y_m": 0.0,
            "gravity_mps2": [0.0, -9.81, 0.0],
            "bodies": [
                {
                    "id": "frame",
                    "held": true,
                    "mass_kg": 20.0,
                    "pos_m": [0.0, 0.0, 0.0],
                    "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "boxes": [
                        {"id": "tower", "center_m": [0.0, 1.0, 0.0], "half_m": [0.1, 1.0, 0.1], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
                        {"id": "gap_pin", "center_m": [0.50, 0.55, 0.0], "half_m": [0.03, 0.55, 0.03], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
                    ]
                },
                {
                    "id": "u_carrier",
                    "held": false,
                    "mass_kg": 3.0,
                    "pos_m": [0.45, 1.6, 0.0],
                    "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "boxes": [
                        {"id": "back", "center_m": [-0.30, 0.0, 0.0], "half_m": [0.05, 0.06, 0.22], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
                        {"id": "arm_neg", "center_m": [0.05, 0.0, -0.18], "half_m": [0.30, 0.06, 0.04], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
                        {"id": "arm_pos", "center_m": [0.05, 0.0, 0.18], "half_m": [0.30, 0.06, 0.04], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
                    ]
                },
                {
                    "id": "cap",
                    "held": false,
                    "mass_kg": 0.5,
                    "pos_m": [0.15, 1.71, 0.0],
                    "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "boxes": [
                        {"id": "top", "center_m": [0.0, 0.0, 0.0], "half_m": [0.05, 0.05, 0.05], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
                    ]
                }
            ],
            "bonds": [
                {"id": "shear_pin", "a": "frame", "b": "u_carrier", "at_m": [0.10, 1.6, 0.0], "max_force_n": 100.0, "max_torque_nm": 80.0},
                {"id": "cap_weld", "a": "u_carrier", "b": "cap", "at_m": [0.15, 1.66, 0.0], "max_force_n": 2000.0, "max_torque_nm": 500.0}
            ],
            "load": {
                "body": "u_carrier",
                "at_m": [0.45, 1.6, 0.0],
                "direction": [0.0, -1.0, 0.0],
                "start_s": 0.25,
                "duration_s": 0.05,
                "rated_n": 5.0,
                "overload_n": 160.0
            }
        });
        let res = perform(&req).expect("U-gap pin test should run");
        assert_eq!(res["status"], "verified", "U-gap pin should verify cleanly: {res}");
        // Carrier must fall cleanly past gap_pin (top y=1.10 m) without envelope-hull snagging!
        let final_y = res["frames"].as_array().unwrap().last().unwrap()["poses"][1]["pos_m"][1]
            .as_f64()
            .unwrap();
        assert!(
            final_y < 0.50,
            "U-carrier should pass around pin (top y=1.10) in hollow gap and settle near floor, got y={final_y}"
        );

        // Rated hold failure (rated_n exceeds capacity) MUST return status == "failed"
        let mut rated_fail = req.clone();
        rated_fail["load"]["rated_n"] = json!(140.0);
        let rf_res = perform(&rated_fail).expect("rated_fail runs");
        assert_eq!(rf_res["status"], "failed");
        assert_eq!(rf_res["checks"]["rated_hold"], false);

        // Short duration before floor impact MUST return status == "unknown" (no secondary contact measured!)
        let mut short_run = req.clone();
        short_run["duration_s"] = json!(0.5);
        short_run["load"]["start_s"] = json!(0.40);
        let sr_res = perform(&short_run).expect("short_run runs");
        assert_eq!(sr_res["status"], "unknown");
        assert_eq!(sr_res["checks"]["secondary_contact"], false);
    }

    #[test]
    fn audit_skin_fold_subquadratic_bvh_on_large_mesh() {
        // 72x72 grid = 5,184 verts, 10,082 triangles -> O(N^2) would be ~50.8M pairs; BVH must test << 200k!
        let g = 72usize;
        let mut rest = Vec::with_capacity(g * g);
        let mut tris = Vec::with_capacity(2 * (g - 1) * (g - 1));
        for iz in 0..g {
            for ix in 0..g {
                rest.push([ix as f64 * 0.01, 0.0, iz as f64 * 0.01]);
            }
        }
        for iz in 0..(g - 1) {
            for ix in 0..(g - 1) {
                let i00 = iz * g + ix;
                tris.push([i00, i00 + g, i00 + 1]);
                tris.push([i00 + 1, i00 + g, i00 + g + 1]);
            }
        }
        let res = perform(&json!({
            "op": "audit_skin_fold",
            "positions": rest,
            "posed": rest,
            "triangles": tris,
        }))
        .expect("large mesh skin_fold should run");
        assert_eq!(res["status"], "verified");
        let pairs = res["diagnostics"]["bvh_candidate_pairs"].as_u64().unwrap();
        assert!(pairs < 50_000, "BVH candidate rejection must be subquadratic, got {pairs} pairs on 10,082 tris");
    }
}
