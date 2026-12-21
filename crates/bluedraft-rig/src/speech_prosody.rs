//! Phase 4E Pure-Rust Dialogue-to-Viseme & Expressive Prosody Director
//! (`op: "direct_dialogue"`, schema `bluedraft.dialogue-director.v1`).
//!
//! Deterministically compiles natural English dialogue text into synchronized:
//! - Timed Cohen-Massaro speech visemes (`PP`, `FF`, `TH`, `DD`, `kk`, `CH`, `SS`, `nn`, `RR`,
//!   `aa`, `E`, `ih`, `oh`, `ou`, `sil`) with punctuation pause & breath-intake scheduling.
//! - Prosodic facial cues (question `?` brow lift, exclamation `!` eye widen + emphasis,
//!   clause-stress brow accents, natural conversational blinks).
//! - Live synchronized `face_perform` output (and optional coupled `human_perform` + `hand_perform`
//!   conversational body & gesture choreography!).
//! Zero external dependencies beyond `glam` + `serde_json`.

use crate::crypto::sha256_canonical;
use crate::types::round_dp;
use serde::Deserialize;
use serde_json::{json, Value};

pub const DIALOGUE_DIRECTOR_SCHEMA: &str = "bluedraft.dialogue-director.v1";

#[derive(Debug, Clone, Deserialize)]
struct DialogueRequest {
    #[allow(dead_code)]
    #[serde(default)]
    op: Option<String>,
    text: String,
    /// Speaking rate in words per minute (default 150 WPM, clamped `[70, 260]`).
    #[serde(default = "default_wpm")]
    wpm: f64,
    #[serde(default = "default_fps")]
    fps: f64,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default = "default_emotion")]
    emotion: String,
    #[serde(default = "default_intensity")]
    emotion_intensity: f64,
    #[serde(default)]
    gaze_world_m: Option<[f64; 3]>,
    #[serde(default)]
    rig: Option<Value>,
    /// When true, also compiles coupled human breathing/head-nods/conversational hand gestures!
    #[serde(default)]
    include_body: bool,
    #[serde(default)]
    posture: Option<String>,
    #[serde(default = "default_stature")]
    stature_m: f64,
}

fn default_wpm() -> f64 {
    150.0
}
fn default_fps() -> f64 {
    60.0
}
fn default_seed() -> u64 {
    202_621
}
fn default_emotion() -> String {
    "warm_smile".to_string()
}
fn default_intensity() -> f64 {
    0.55
}
fn default_stature() -> f64 {
    1.72
}

#[derive(Debug, Clone)]
struct TimedViseme {
    viseme: &'static str,
    start_s: f64,
    end_s: f64,
    strength: f64,
}

#[derive(Debug, Clone)]
struct ProsodyAccent {
    kind: &'static str, // "question_lift" | "emphasis_burst" | "breath_pause" | "stress_nod"
    start_s: f64,
    end_s: f64,
    strength: f64,
}

/// Convert a single ASCII lowercase word into an ordered sequence of `(viseme, relative_weight)`.
fn word_to_visemes(word: &str) -> Vec<(&'static str, f64)> {
    let bytes: Vec<u8> = word
        .bytes()
        .filter(|b| b.is_ascii_alphabetic())
        .map(|b| b.to_ascii_lowercase())
        .collect();
    let n = bytes.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out: Vec<(&'static str, f64)> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let cur = bytes[i];
        let next = if i + 1 < n { bytes[i + 1] } else { 0 };
        let next2 = if i + 2 < n { bytes[i + 2] } else { 0 };

        // Silent trailing 'e' on multi-syllable/CVC words (e.g. "make", "smile")
        if i == n - 1 && cur == b'e' && n >= 3 && !matches!(bytes[i - 1], b'a' | b'e' | b'i' | b'o' | b'u') {
            break;
        }

        // Digraphs & common English phoneme clusters
        let (vis, step, weight) = match (cur, next) {
            (b't', b'h') => ("TH", 2, 0.90),
            (b's', b'h') | (b'c', b'h') => ("CH", 2, 1.00),
            (b'p', b'h') => ("FF", 2, 0.95),
            (b'w', b'h') => ("ou", 2, 0.85),
            (b'n', b'g') => ("nn", 2, 0.85),
            (b'c', b'k') => ("kk", 2, 0.80),
            (b'q', b'u') => ("ou", 2, 1.00),
            (b'o', b'o') | (b'o', b'u') | (b'o', b'w') => ("ou", 2, 1.30),
            (b'e', b'e') | (b'e', b'a') => ("ih", 2, 1.25),
            (b'a', b'i') | (b'a', b'y') => ("E", 2, 1.20),
            (b'o', b'i') | (b'o', b'y') | (b'o', b'a') => ("oh", 2, 1.25),
            (b'a', b'u') | (b'a', b'w') => ("aa", 2, 1.25),
            (b't', b'i') if next2 == b'o' => ("CH", 2, 0.95),
            _ => match cur {
                b'p' | b'b' | b'm' => ("PP", 1, 0.85),
                b'f' | b'v' => ("FF", 1, 0.90),
                b't' | b'd' | b'l' => ("DD", 1, 0.78),
                b'k' | b'g' | b'q' => ("kk", 1, 0.82),
                b'c' => {
                    if matches!(next, b'e' | b'i' | b'y') {
                        ("SS", 1, 0.90)
                    } else {
                        ("kk", 1, 0.82)
                    }
                }
                b's' | b'z' | b'x' => ("SS", 1, 0.90),
                b'j' => ("CH", 1, 0.95),
                b'n' => ("nn", 1, 0.78),
                b'r' => ("RR", 1, 0.85),
                b'w' => ("ou", 1, 0.88),
                b'y' => ("ih", 1, 0.90),
                b'h' => ("aa", 1, 0.55),
                b'a' => ("aa", 1, 1.20),
                b'e' => ("E", 1, 1.15),
                b'i' => ("ih", 1, 1.10),
                b'o' => ("oh", 1, 1.22),
                b'u' => ("ou", 1, 1.18),
                _ => ("sil", 1, 0.40),
            },
        };

        // Collapse immediate identical duplicate consonants (e.g. "tt", "ss", "mm")
        if out.last().is_some_and(|&(prev, _)| prev == vis && matches!(vis, "PP" | "FF" | "DD" | "kk" | "SS" | "nn" | "RR")) {
            if let Some(last) = out.last_mut() {
                last.1 = (last.1 * 1.18).min(1.5);
            }
        } else {
            out.push((vis, weight));
        }
        i += step;
    }
    out
}

/// Compile dialogue text into exact timed visemes + prosodic accents + total duration.
fn compile_dialogue_timeline(text: &str, wpm: f64) -> (Vec<TimedViseme>, Vec<ProsodyAccent>, f64) {
    let rate = wpm.clamp(70.0, 260.0);
    let sec_per_word = 60.0 / rate;
    let mut visemes: Vec<TimedViseme> = Vec::new();
    let mut accents: Vec<ProsodyAccent> = Vec::new();

    // Gentle 80 ms lead-in neutral silence before first syllable
    let mut cursor = 0.08f64;
    visemes.push(TimedViseme {
        viseme: "sil",
        start_s: 0.0,
        end_s: cursor,
        strength: 0.7,
    });

    let tokens: Vec<&str> = text.split_whitespace().collect();
    for (ti, raw_tok) in tokens.iter().enumerate() {
        let trimmed = raw_tok.trim();
        if trimmed.is_empty() {
            continue;
        }
        let punct = trimmed
            .chars()
            .rev()
            .find(|c| matches!(c, '.' | '!' | '?' | ',' | ';' | ':'));
        let seq = word_to_visemes(trimmed);
        if seq.is_empty() {
            continue;
        }
        // Content words (>= 5 letters) get slightly longer duration & gentle prosodic stress nod!
        let alpha_len = trimmed.chars().filter(|c| c.is_ascii_alphabetic()).count();
        let word_dur = (sec_per_word * (0.62 + 0.095 * (alpha_len as f64).min(10.0))).clamp(0.14, 0.95);
        let sum_w: f64 = seq.iter().map(|(_, w)| *w).sum::<f64>().max(1e-6);

        let w_start = cursor;
        for (vis, w) in &seq {
            let dur = (word_dur * (*w / sum_w)).max(0.032);
            let strength = if matches!(*vis, "PP" | "ou" | "oh" | "aa" | "FF") {
                0.96
            } else {
                0.84
            };
            visemes.push(TimedViseme {
                viseme: vis,
                start_s: cursor,
                end_s: cursor + dur,
                strength,
            });
            cursor += dur;
        }
        let w_end = cursor;

        if alpha_len >= 5 || ti == 0 {
            accents.push(ProsodyAccent {
                kind: "stress_nod",
                start_s: w_start,
                end_s: (w_end + 0.08).min(w_end + 0.15),
                strength: 0.45,
            });
        }

        // Punctuation prosody: rising question brows, exclamation emphasis, and breath-intake pauses!
        match punct {
            Some('?') => {
                accents.push(ProsodyAccent {
                    kind: "question_lift",
                    start_s: (w_start - 0.12).max(0.0),
                    end_s: w_end + 0.28,
                    strength: 0.78,
                });
                let pause = 0.32;
                visemes.push(TimedViseme {
                    viseme: "sil",
                    start_s: cursor,
                    end_s: cursor + pause,
                    strength: 0.85,
                });
                accents.push(ProsodyAccent {
                    kind: "breath_pause",
                    start_s: cursor + 0.06,
                    end_s: cursor + pause,
                    strength: 0.40,
                });
                cursor += pause;
            }
            Some('!') => {
                accents.push(ProsodyAccent {
                    kind: "emphasis_burst",
                    start_s: (w_start - 0.08).max(0.0),
                    end_s: w_end + 0.24,
                    strength: 0.85,
                });
                let pause = 0.30;
                visemes.push(TimedViseme {
                    viseme: "sil",
                    start_s: cursor,
                    end_s: cursor + pause,
                    strength: 0.85,
                });
                cursor += pause;
            }
            Some('.') => {
                let pause = 0.32;
                visemes.push(TimedViseme {
                    viseme: "sil",
                    start_s: cursor,
                    end_s: cursor + pause,
                    strength: 0.85,
                });
                accents.push(ProsodyAccent {
                    kind: "breath_pause",
                    start_s: cursor + 0.05,
                    end_s: cursor + pause,
                    strength: 0.38,
                });
                cursor += pause;
            }
            Some(',' | ';' | ':') => {
                let pause = 0.16;
                visemes.push(TimedViseme {
                    viseme: "sil",
                    start_s: cursor,
                    end_s: cursor + pause,
                    strength: 0.70,
                });
                cursor += pause;
            }
            _ => {
                // Micro inter-word gap
                cursor += 0.028;
            }
        }
    }

    // Smooth 140 ms settle tail
    let end_time = (cursor + 0.14).max(0.35);
    visemes.push(TimedViseme {
        viseme: "sil",
        start_s: cursor,
        end_s: end_time,
        strength: 0.90,
    });
    (visemes, accents, end_time)
}

pub fn run_direct_dialogue(request: &Value) -> Result<Value, String> {
    let req: DialogueRequest = serde_json::from_value(request.clone())
        .map_err(|e| format!("invalid direct_dialogue request: {e}"))?;
    let trimmed = req.text.trim();
    if trimmed.is_empty() {
        return Err("direct_dialogue requires non-empty text".into());
    }
    if trimmed.len() > 2000 {
        return Err("direct_dialogue text exceeds 2000-char safety budget".into());
    }
    if !req.fps.is_finite() || req.fps < 12.0 || req.fps > 240.0 {
        return Err("fps must be finite in [12, 240]".into());
    }

    let (visemes, accents, duration_s) = compile_dialogue_timeline(trimmed, req.wpm);

    // Build synchronized facial emotion + prosody accent beats for `face_perform`
    let mut face_beats: Vec<Value> = vec![json!({
        "id": "dialogue_base_emotion",
        "start_s": 0.0,
        "end_s": duration_s,
        "emotion": req.emotion,
        "intensity": req.emotion_intensity.clamp(0.0, 1.2),
        "gaze_world_m": req.gaze_world_m,
    })];
    for (ai, acc) in accents.iter().enumerate() {
        if acc.end_s <= acc.start_s + 1e-4 {
            continue;
        }
        let overrides = match acc.kind {
            "question_lift" => json!({
                "browInnerUp": 0.62 * acc.strength,
                "browOuterUpLeft": 0.58 * acc.strength,
                "browOuterUpRight": 0.58 * acc.strength,
                "eyeWideLeft": 0.25 * acc.strength,
                "eyeWideRight": 0.25 * acc.strength,
            }),
            "emphasis_burst" => json!({
                "browOuterUpLeft": 0.45 * acc.strength,
                "browOuterUpRight": 0.45 * acc.strength,
                "eyeWideLeft": 0.36 * acc.strength,
                "eyeWideRight": 0.36 * acc.strength,
            }),
            "stress_nod" => json!({
                "browOuterUpLeft": 0.22 * acc.strength,
                "browOuterUpRight": 0.22 * acc.strength,
            }),
            "breath_pause" => json!({
                "jawOpen": 0.12 * acc.strength,
            }),
            _ => continue,
        };
        face_beats.push(json!({
            "id": format!("prosody_{}_{ai}", acc.kind),
            "start_s": round_dp(acc.start_s, 4),
            "end_s": round_dp(acc.end_s.min(duration_s), 4),
            "channel_overrides": overrides,
        }));
    }

    let viseme_json: Vec<Value> = visemes
        .iter()
        .map(|v| {
            json!({
                "viseme": v.viseme,
                "start_s": round_dp(v.start_s, 4),
                "end_s": round_dp(v.end_s, 4),
                "strength": round_dp(v.strength, 3),
            })
        })
        .collect();

    let default_rig = json!({
        "id": "dialogue_speaker_head",
        "left_eye": { "center_local_m": [-0.032, 0.04, 0.085], "radius_m": 0.012 },
        "right_eye": { "center_local_m": [0.032, 0.04, 0.085], "radius_m": 0.012 },
        "has_lids": true,
        "has_brows": true,
        "has_mouth": true,
        "has_glints": true,
    });
    let rig_val = req.rig.clone().unwrap_or(default_rig);

    let (face_res, body_res, hand_res) = if req.include_body {
        let body_req = json!({
            "op": "human_perform",
            "id": "dialogue_speaker",
            "fps": req.fps,
            "body": { "stature_m": req.stature_m, "preset": "adult_average" },
            "beats": [{
                "id": "speak_gesture",
                "kind": "gesture_explain",
                "duration_s": duration_s,
                "posture": req.posture.clone().unwrap_or_else(|| "confident".into()),
                "intensity": 0.85,
                "gaze_world_m": req.gaze_world_m,
            }],
            "coupled_face": {
                "seed": req.seed,
                "rig": rig_val,
                "beats": face_beats,
                "visemes": viseme_json,
            }
        });
        let bres = crate::human_body::run_human_perform(&body_req)?;
        let fres = bres["coupled_face"].clone();
        let hreq = json!({
            "op": "hand_perform",
            "id": "dialogue_hands",
            "duration_s": duration_s,
            "fps": req.fps,
            "beats": [{
                "id": "conversational_open",
                "pose": "open_relax",
                "start_s": 0.0,
                "end_s": duration_s,
                "side": "both",
                "intensity": 0.85,
            }]
        });
        let hres = crate::human_hands::run_hand_perform(&hreq)?;
        (fres, Some(bres), Some(hres))
    } else {
        let face_req = json!({
            "op": "face_perform",
            "duration_s": duration_s,
            "fps": req.fps,
            "seed": req.seed,
            "rig": rig_val,
            "beats": face_beats,
            "visemes": viseme_json,
        });
        (crate::face_expr::run_face_perform(&face_req)?, None, None)
    };

    let face_ok = face_res["checks"]["passed"].as_bool() == Some(true);
    let body_ok = body_res
        .as_ref()
        .is_none_or(|b| b["checks"]["passed"].as_bool() == Some(true));
    let hand_ok = hand_res
        .as_ref()
        .is_none_or(|h| h["checks"]["passed"].as_bool() == Some(true));
    let passed = face_ok && body_ok && hand_ok;

    let accents_json: Vec<Value> = accents
        .iter()
        .map(|a| {
            json!({
                "kind": a.kind,
                "start_s": round_dp(a.start_s, 4),
                "end_s": round_dp(a.end_s, 4),
                "strength": round_dp(a.strength, 3),
            })
        })
        .collect();

    let mut payload = json!({
        "schema": DIALOGUE_DIRECTOR_SCHEMA,
        "status": if passed { "ok" } else { "failed" },
        "duration_s": round_dp(duration_s, 4),
        "fps": round_dp(req.fps, 3),
        "viseme_count": viseme_json.len(),
        "prosody_accents": accents_json,
        "visemes": viseme_json,
        "checks": {
            "passed": passed,
            "face_passed": face_ok,
            "body_passed": body_res.as_ref().map(|b| b["checks"]["passed"].clone()),
            "hands_passed": hand_res.as_ref().map(|h| h["checks"]["passed"].clone()),
        },
        "face": face_res,
    });
    if let Some(b) = body_res {
        payload["body"] = b;
    }
    if let Some(h) = hand_res {
        payload["hands"] = h;
    }
    let digest = sha256_canonical(&payload);
    payload["digest"] = json!(digest);
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_dialogue_compiles_visemes_question_prosody_and_full_body_synchronously() {
        let req = json!({
            "op": "direct_dialogue",
            "text": "Welcome to BlueDraft! Can you see the eyes move?",
            "wpm": 160.0,
            "fps": 48.0,
            "emotion": "warm_smile",
            "gaze_world_m": [0.0, 1.65, 1.2],
            "include_body": true
        });
        let res = run_direct_dialogue(&req).expect("direct_dialogue must succeed");
        assert_eq!(res["status"], "ok", "checks={}", res["checks"]);
        assert_eq!(res["checks"]["passed"], true);
        assert_eq!(res["checks"]["face_passed"], true);
        assert_eq!(res["checks"]["body_passed"], true);
        assert_eq!(res["checks"]["hands_passed"], true);

        // Must detect BOTH exclamation emphasis_burst ("BlueDraft!") AND question_lift ("move?")!
        let accents = res["prosody_accents"].as_array().unwrap();
        assert!(accents.iter().any(|a| a["kind"] == "emphasis_burst"));
        assert!(accents.iter().any(|a| a["kind"] == "question_lift"));

        // Must emit real bilabial PP ("Welcome", "BlueDraft", "move"), rounded ou ("to", "you", "move"), and sibilant SS ("see")!
        let vis = res["visemes"].as_array().unwrap();
        assert!(vis.iter().any(|v| v["viseme"] == "PP"));
        assert!(vis.iter().any(|v| v["viseme"] == "ou"));
        assert!(vis.iter().any(|v| v["viseme"] == "SS"));
    }
}
