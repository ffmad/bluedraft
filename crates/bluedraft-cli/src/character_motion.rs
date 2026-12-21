//! Common, path-free character requests for CLI motion and read-only MCP motion.
//! Only the CLI owns the decision to persist the returned bytes.
use anyhow::{ensure, Context, Result};
use bluedraft_core::digest::sha256_hex;
use bluedraft_rig::{
    character_camera::CHARACTER_CAMERA_SCHEMA,
    face_expr::FACE_PERFORM_SCHEMA,
    human_body::{HUMAN_PERFORM_SCHEMA, HUMAN_PROPORTIONS_SCHEMA},
    human_glb::HUMAN_GLB_SCHEMA,
    human_hands::HAND_PERFORM_SCHEMA,
    secondary_chain::SECONDARY_CHAIN_SCHEMA,
    social_scene::SOCIAL_SCENE_SCHEMA,
    speech_prosody::DIALOGUE_DIRECTOR_SCHEMA,
};
use serde_json::{json, Value};

pub const OPS: &[(&str, &str)] = &[
    ("face_perform", FACE_PERFORM_SCHEMA),
    ("audit_human_proportions", HUMAN_PROPORTIONS_SCHEMA),
    ("human_perform", HUMAN_PERFORM_SCHEMA),
    ("hand_perform", HAND_PERFORM_SCHEMA),
    ("direct_dialogue", DIALOGUE_DIRECTOR_SCHEMA),
    ("social_scene", SOCIAL_SCENE_SCHEMA),
    ("simulate_secondary_chain", SECONDARY_CHAIN_SCHEMA),
    ("frame_character_shot", CHARACTER_CAMERA_SCHEMA),
    ("export_human_glb", HUMAN_GLB_SCHEMA),
];

const MAX_SAMPLES: usize = 4096;
const MAX_BYTES: usize = 32 * 1024 * 1024;

pub fn capabilities() -> Value {
    let mut result = json!({
        "schema":"bluedraft.motion-capabilities.v1",
        "breakable_prop":"bluedraft.breakable-prop-result.v1",
        "audit_skin_fold":"bluedraft.skin-fold.v1",
        "precut_chain":"bluedraft.precut-chain.v1"
    });
    for &(op, schema) in OPS {
        result[op] = json!(schema);
    }
    result
}

pub fn supports(op: &str) -> bool {
    OPS.iter().any(|&(name, _)| name == op)
}

// Do not forward output destinations, including nested performance requests.
// The CLI output path is deliberately absent from both JSON and receipts.
fn check_fields(v: &Value) -> Result<()> {
    match v {
        Value::Object(obj) => {
            for (key, value) in obj {
                ensure!(
                    !matches!(
                        key.as_str(),
                        "file" | "out_glb_path" | "output_path" | "out_path" | "out" | "path"
                    ),
                    "file destinations are not allowed in motion JSON"
                );
                if key == "id" || key.ends_with("_id") {
                    ensure!(
                        value.as_str().is_none_or(|s| s.len() <= 256),
                        "identifier exceeds 256 bytes"
                    );
                }
                if matches!(key.as_str(), "beats" | "turns" | "colliders") {
                    ensure!(
                        value.as_array().is_none_or(|a| a.len() <= 256),
                        "split this shot into fewer {key}"
                    );
                }
                check_fields(value)?;
            }
        }
        Value::Array(items) => {
            for item in items {
                check_fields(item)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn count(v: &Value) -> usize {
    v.as_array().map_or(0, Vec::len)
}

fn dialogue_upper_seconds(text: &str) -> f64 {
    // The director spends at most 0.95 s per word plus punctuation and
    // minimum viseme durations. Include the silent lead and tail.
    text.split_whitespace().count() as f64 * 1.4 + text.len() as f64 * 0.032 + 0.5
}

// Bound allocation before dispatch. Long scenes are split into shots. Enforce
// a serialized limit too, since some per-frame diagnostics are variable-size.
fn budget(op: &str, request: &Value) -> Result<()> {
    ensure!(
        request.to_string().len() <= 2 * 1024 * 1024,
        "character request exceeds 2 MiB"
    );
    check_fields(request)?;
    let v = if op == "export_human_glb" {
        &request["performance"]
    } else {
        request
    };
    if matches!(op, "export_human_glb" | "human_perform") {
        ensure!(v["body"].is_object(), "supply a human body object");
        ensure!(
            v["coupled_face"].is_null() || v["coupled_face"].is_object(),
            "coupled_face must be a character face object"
        );
        if op == "export_human_glb" {
            ensure!(
                v.get("op").is_none_or(|kind| kind == "human_perform"),
                "performance must be a human_perform request"
            );
        }
    }
    let fps = v["fps"].as_f64().unwrap_or(match op {
        "face_perform" | "direct_dialogue" => 60.0,
        "frame_character_shot" => 24.0,
        _ => 48.0,
    });
    let frames = match op {
        "export_human_glb" | "human_perform" => {
            let beats = v["beats"].as_array().context("performance needs beats")?;
            1.0 + beats
                .iter()
                .map(|b| {
                    (b["duration_s"].as_f64().unwrap_or_default() * fps)
                        .round()
                        .max(1.0)
                })
                .sum::<f64>()
        }
        "simulate_secondary_chain" => {
            let n = count(&v["anchor_poses"]);
            let work =
                n * count(&v["segment_rest_local_m"]).min(64) * count(&v["colliders"]).max(1);
            ensure!(
                work <= 2_000_000,
                "split secondary motion into shorter shots or use fewer colliders"
            );
            n as f64
        }
        "face_perform" | "hand_perform" | "frame_character_shot" => {
            v["duration_s"].as_f64().unwrap_or(2.0) * fps + 1.0
        }
        "direct_dialogue" => dialogue_upper_seconds(v["text"].as_str().unwrap_or("")) * fps,
        "social_scene" => {
            let turns = v["turns"].as_array().context("supply dialogue turns")?;
            let total_text: usize = turns
                .iter()
                .filter_map(|t| t["text"].as_str())
                .map(str::len)
                .sum();
            ensure!(
                turns.len() <= 32 && total_text <= 2000,
                "split the conversation into shorter shots"
            );
            // Each character receives a full timeline, even while listening.
            // Include silent gaps in the bound.
            let seconds = turns
                .iter()
                .map(|t| {
                    let text = t["text"].as_str().unwrap_or("");
                    dialogue_upper_seconds(text)
                        + t["turn_gap_s"].as_f64().unwrap_or(0.22).clamp(0.05, 2.0)
                })
                .sum::<f64>();
            seconds * fps * count(&v["actors"]) as f64
        }
        _ => 0.0,
    };
    ensure!(frames.is_finite()&&frames<=MAX_SAMPLES as f64,
        "split the performance into shorter shots or lower the frame rate (host budget {MAX_SAMPLES} actor samples)");
    Ok(())
}

// A morph target is geometry, not proof the requested take animates it.
// Check actual channels by their semantic target, independent of node order.
fn check_face_tracks(bytes: &[u8]) -> Result<()> {
    let header = bytes.get(12..20).context("missing character JSON chunk")?;
    let n = u32::from_le_bytes(header[..4].try_into()?) as usize;
    ensure!(&header[4..] == b"JSON", "missing character JSON chunk");
    let doc: Value = serde_json::from_slice(
        bytes
            .get(20..)
            .and_then(|b| b.get(..n))
            .context("truncated character JSON chunk")?,
    )?;
    let clip = &doc["animations"][0];
    let channels = clip["channels"]
        .as_array()
        .context("missing character animation")?;
    for (node, path) in [
        ("sculpted_head_mesh", "weights"),
        ("eyeball_left", "rotation"),
        ("eyeball_right", "rotation"),
    ] {
        let animated = channels.iter().any(|ch| {
            let target = &ch["target"];
            let Some(i) = target["node"].as_u64() else {
                return false;
            };
            target["path"] == path && doc["nodes"][i as usize]["name"] == node
        });
        ensure!(
            animated,
            "missing requested face animation for {node} ({path})"
        );
    }
    Ok(())
}

pub fn run(request: &Value) -> Result<(String, Option<Vec<u8>>)> {
    let op = request["op"]
        .as_str()
        .context("missing character operation")?;
    let schema = OPS
        .iter()
        .find(|(name, _)| *name == op)
        .context("unknown character operation")?
        .1;
    budget(op, request)?;
    let (report, bytes) = if op == "export_human_glb" {
        let anatomy = bluedraft_rig::audit_human_proportions(&request["performance"])
            .map_err(anyhow::Error::msg)?;
        ensure!(
            anatomy["passed"] == true,
            "human proportions failed. Run audit_human_proportions to inspect the joints"
        );
        let (bytes, report) = bluedraft_rig::human_glb::export_human_glb_bytes(request)
            .map_err(anyhow::Error::msg)?;
        ensure!(
            (20..=MAX_BYTES).contains(&bytes.len())
                && bytes.starts_with(b"glTF\x02\0\0\0")
                && u32::from_le_bytes(bytes[8..12].try_into()?) as usize == bytes.len()
                && report["glb_bytes"] == bytes.len(),
            "invalid character GLB or byte count"
        );
        if let Some(i) = request["static_frame"].as_u64() {
            ensure!(
                i < report["counts"]["frames"]
                    .as_u64()
                    .context("missing frame count")?,
                "static_frame lies outside the performance"
            );
        }
        ensure!(
            report["glb_sha256"] == sha256_hex(&bytes),
            "character GLB digest mismatch"
        );
        if !request["performance"]["coupled_face"].is_null() {
            check_face_tracks(&bytes)?;
        }
        (report, Some(bytes))
    } else {
        (
            bluedraft_rig::perform(request).map_err(anyhow::Error::msg)?,
            None,
        )
    };
    ensure!(report["schema"] == schema, "unexpected {op} result schema");
    let output = serde_json::to_string(&report)?;
    ensure!(
        output.len() <= MAX_BYTES,
        "character result exceeds 32 MiB; split the shot or lower fps"
    );
    Ok((output, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn character_audits_are_path_free_and_bounded() {
        for key in ["out_glb_path", "out", "output_path", "path", "file"] {
            let mut q = json!({"op":"export_human_glb","performance":{"body":{},"beats":[]}});
            q["performance"][key] = json!("untrusted-file");
            assert!(run(&q).unwrap_err().to_string().contains("destinations"));
        }
        let malformed = json!({"op":"human_perform","body":{},"coupled_face":false,
            "beats":[{"kind":"idle_breathe","duration_s":0.3}]});
        assert!(run(&malformed)
            .unwrap_err()
            .to_string()
            .contains("coupled_face"));
        let long = json!({"op":"human_perform","body":{},"fps":240,"beats":[{"kind":"idle_breathe","duration_s":120}]});
        assert!(run(&long).unwrap_err().to_string().contains("budget"));
    }

    #[test]
    fn coupled_face_includes_both_eye_rotations_and_expression_channels() {
        let req = json!({"op":"export_human_glb","performance":{
            "fps":24,"body":{"stature_m":1.7},"beats":[{"kind":"idle_breathe","duration_s":1.0}],
            "coupled_face":{"beats":[{"start_s":0.0,"end_s":1.0,"emotion":"joy"}]}}});
        let (_, bytes) = run(&req).unwrap();
        let mut damaged = bytes.unwrap();
        let name = b"eyeball_right";
        let start = damaged.windows(name.len()).position(|w| w == name).unwrap();
        damaged[start] = b'X';
        assert!(check_face_tracks(&damaged)
            .unwrap_err()
            .to_string()
            .contains("eyeball_right"));
    }

    #[test]
    fn export_reports_bind_actual_bytes_and_reject_clamped_snapshot_indices() {
        let mut req = json!({"op":"export_human_glb","performance":{
            "fps":24,"body":{"stature_m":1.7},"beats":[{"kind":"idle_breathe","duration_s":0.5}]}});
        let (json, bytes) = run(&req).unwrap();
        let bytes = bytes.unwrap();
        let report: Value = serde_json::from_str(&json).unwrap();
        assert_eq!(report["schema"], capabilities()["export_human_glb"]);
        assert_eq!(report["glb_sha256"], sha256_hex(&bytes));
        assert_eq!(report["glb_bytes"], bytes.len());
        assert_eq!(report["checks"]["passed"], true);
        assert!(check_face_tracks(&bytes).is_err());
        req["static_frame"] = report["counts"]["frames"].clone();
        assert!(run(&req).unwrap_err().to_string().contains("static_frame"));
    }
}
