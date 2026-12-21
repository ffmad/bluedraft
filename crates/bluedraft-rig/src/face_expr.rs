//! Phase 4A Pure-Rust Live Facial Expressions, Viseme Coarticulation & Realistic Eye Mechanics
//! (`op: "face_perform"`, schema `bluedraft.face-perform.v1`).
//!
//! Clean-room anatomical & neurophysiological facial performance compiler (zero external deps
//! beyond `glam` + `serde_json`). Designed to unify cleanly with both continuous 3D/ARKit-52
//! head rigs and graphic-patch rigs (`bluedraft-engine::organic::expression`).
//!
//! Hard guarantees:
//! - Fail-closed landmark gating: absent eyes or absent mouth NEVER authorize gaze/blink/wink/speech.
//! - Exact 3D binocular vergence per eyeball + Listing's Law (zero ocular torsion) + physiological
//!   oculomotor range clamping (`yaw ±45°`, `pitch [-42°, +30°]`).
//! - Vestibulo-Ocular Reflex (VOR) counter-rotation stabilizing world gaze during head motion,
//!   plus suggested ocular-led head-follow residual when targets exceed comfortable eye range.
//! - Bahill main-sequence saccade kinematics (`duration_s = 0.021 + 0.0022 * amp_deg`) with
//!   asymmetric acceleration/deceleration and optional deterministic fixation micro-saccades.
//! - Physiologically asymmetric blink envelopes (`~65 ms` close / `~20 ms` hold / `~145 ms` open),
//!   saccade-coupled blinks on large gaze shifts (`>= 22°`), and eyelid-follows-eye-pitch coupling
//!   plus corneal specular glint occlusion tracking.
//! - Anatomically coupled FACS / ARKit 52-channel expressions (Duchenne AU6+AU12 cheek/eye coupling,
//!   mutual-exclusion clamping, region-specific 2nd-order muscle smoothing).
//! - Cohen-Massaro dominance-function speech viseme coarticulation with expressive superposition.
//! - Optional mesh deformation foldover verification via `crate::skin_fold::audit_mesh_deformation`.

use crate::crypto::sha256_canonical;
use crate::types::{align_hemisphere, quat_from_slice, round_dp, round_quat, round_vec3, vec3_from_slice};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::f64::consts::PI;

pub const FACE_PERFORM_SCHEMA: &str = "bluedraft.face-perform.v1";

/// Canonical ARKit / FACS 52 facial channels (sorted deterministically).
pub const ARKIT_52_CHANNELS: [&str; 52] = [
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
];

// Physiological human oculomotor limits (degrees)
const EYE_MAX_YAW_DEG: f64 = 45.0;
const EYE_MAX_UP_DEG: f64 = 30.0;
const EYE_MAX_DOWN_DEG: f64 = 42.0;
const EYE_COMFORT_YAW_DEG: f64 = 22.0;
const EYE_COMFORT_PITCH_DEG: f64 = 16.0;

// Shared autonomic pupil diameter & mesh scale bounds (single source of truth across face_expr + human_glb!)
pub const PUPIL_BASELINE_MM: f64 = 3.8;
pub const PUPIL_MIN_MM: f64 = 2.0;
pub const PUPIL_MAX_MM: f64 = 7.4;
pub const PUPIL_SCALE_MIN: f64 = 0.52;
pub const PUPIL_SCALE_MAX: f64 = 1.95;

// Physiological asymmetric blink timing (seconds)
const BLINK_CLOSE_S: f64 = 0.065;
const BLINK_HOLD_S: f64 = 0.020;
const BLINK_OPEN_S: f64 = 0.145;
const SACCADE_BLINK_THRESHOLD_DEG: f64 = 22.0;

#[derive(Debug, Clone, Deserialize)]
struct EyeLandmarkInput {
    /// Center of eyeball in HEAD-LOCAL coordinates (metres).
    center_local_m: [f64; 3],
    /// Eyeball radius in metres (typical human adult: ~0.012 m).
    radius_m: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct FaceRigInput {
    #[serde(default = "default_rig_id")]
    id: String,
    /// Orthonormal head-local right / up / front axes (defaults: +X, +Y, +Z).
    #[serde(default = "default_right")]
    right: [f64; 3],
    #[serde(default = "default_up")]
    up: [f64; 3],
    #[serde(default = "default_front")]
    front: [f64; 3],
    /// Left and right eye sockets in head-local metres. Must be present for gaze/blink/wink!
    #[serde(default)]
    left_eye: Option<EyeLandmarkInput>,
    #[serde(default)]
    right_eye: Option<EyeLandmarkInput>,
    #[serde(default = "default_true")]
    has_lids: bool,
    #[serde(default = "default_true")]
    has_brows: bool,
    #[serde(default = "default_true")]
    has_mouth: bool,
    #[serde(default = "default_true")]
    has_glints: bool,
    /// Key light direction in world space for corneal specular glint calculation (optional).
    #[serde(default = "default_key_light")]
    key_light_world_dir: [f64; 3],
}

fn default_rig_id() -> String {
    "face_rig".to_string()
}
fn default_right() -> [f64; 3] {
    [1.0, 0.0, 0.0]
}
fn default_up() -> [f64; 3] {
    [0.0, 1.0, 0.0]
}
fn default_front() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}
fn default_true() -> bool {
    true
}
fn default_key_light() -> [f64; 3] {
    [0.35, 0.72, 0.60]
}

#[derive(Debug, Clone, Deserialize)]
struct HeadPoseSampleInput {
    time_s: f64,
    position_m: [f64; 3],
    rotation_xyzw: [f64; 4],
}

#[derive(Debug, Clone, Deserialize)]
struct FaceBeatInput {
    #[serde(default)]
    id: Option<String>,
    start_s: f64,
    end_s: f64,
    /// High-level expressive preset: "neutral" | "joy" | "warm_smile" | "smirk" | "surprise"
    /// | "fear" | "anger" | "sadness" | "disgust" | "skeptical" | "focused" | "embarrassed"
    /// | "wink_left" | "wink_right" | "blink" | "gasp"
    #[serde(default)]
    emotion: Option<String>,
    #[serde(default = "default_one")]
    intensity: f64,
    /// Optional explicit world gaze target in metres (enables exact binocular vergence & VOR).
    #[serde(default)]
    gaze_world_m: Option<[f64; 3]>,
    /// Optional direct ARKit channel overrides merged additively (clamped `[0, 1]`).
    #[serde(default)]
    channel_overrides: BTreeMap<String, f64>,
    #[serde(default)]
    still_eyes: bool,
    #[serde(default)]
    still_mouth: bool,
    /// Disable subtle physiological bilateral asymmetry when exact symmetry is desired.
    #[serde(default)]
    symmetric: bool,
}

fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
struct VisemeCueInput {
    /// Viseme code: "sil" | "PP" | "FF" | "TH" | "DD" | "kk" | "CH" | "SS" | "nn" | "RR"
    /// | "aa" | "E" | "ih" | "oh" | "ou"
    viseme: String,
    start_s: f64,
    end_s: f64,
    #[serde(default = "default_one")]
    strength: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct EyeStyleInput {
    /// Spontaneous blinks per minute (default 17.0, 0.0 disables spontaneous blinks).
    #[serde(default = "default_blink_rate")]
    blink_rate_per_min: f64,
    /// VOR stabilization gain `[0.0, 1.0]` (default 0.98).
    #[serde(default = "default_vor_gain")]
    vor_gain: f64,
    /// Enable subtle deterministic fixation micro-saccades (default true).
    #[serde(default = "default_true")]
    micro_saccades: bool,
    /// Enable automatic saccade-triggered blinks for shifts >= 22 deg (default true).
    #[serde(default = "default_true")]
    saccade_blinks: bool,
    /// Eyelid pitch-follow coupling strength `[0.0, 1.0]` (default 0.72).
    #[serde(default = "default_lid_follow")]
    lid_pitch_follow: f64,
    /// Expressive asymmetry scale `[0.0, 0.15]` (default 0.05).
    #[serde(default = "default_asym")]
    asymmetry_scale: f64,
    /// Ambient scene illuminance in lux for autonomic pupil light reflex (default 350.0 studio lux).
    #[serde(default = "default_ambient_lux")]
    ambient_lux: f64,
}

fn default_blink_rate() -> f64 {
    17.0
}
fn default_vor_gain() -> f64 {
    0.98
}
fn default_lid_follow() -> f64 {
    0.72
}
fn default_asym() -> f64 {
    0.05
}
fn default_ambient_lux() -> f64 {
    350.0
}

impl Default for EyeStyleInput {
    fn default() -> Self {
        Self {
            blink_rate_per_min: default_blink_rate(),
            vor_gain: default_vor_gain(),
            micro_saccades: true,
            saccade_blinks: true,
            lid_pitch_follow: default_lid_follow(),
            asymmetry_scale: default_asym(),
            ambient_lux: default_ambient_lux(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct FaceMeshAuditInput {
    positions: Vec<[f64; 3]>,
    triangles: Vec<[usize; 3]>,
    /// Per-channel sparse or dense vertex deltas (`[[dx, dy, dz], ...]`) in metres.
    channel_deltas: BTreeMap<String, Vec<[f64; 3]>>,
}

#[derive(Debug, Clone, Deserialize)]
struct FacePerformRequest {
    #[allow(dead_code)]
    #[serde(default)]
    op: Option<String>,
    duration_s: f64,
    #[serde(default = "default_fps")]
    fps: f64,
    #[serde(default = "default_seed")]
    seed: u64,
    rig: FaceRigInput,
    #[serde(default)]
    head_poses: Vec<HeadPoseSampleInput>,
    #[serde(default)]
    beats: Vec<FaceBeatInput>,
    #[serde(default)]
    visemes: Vec<VisemeCueInput>,
    #[serde(default)]
    style: EyeStyleInput,
    #[serde(default)]
    mesh_audit: Option<FaceMeshAuditInput>,
}

fn default_fps() -> f64 {
    60.0
}
fn default_seed() -> u64 {
    104_729
}

#[derive(Debug, Clone, Serialize)]
pub struct EyeFrameOutput {
    pub left_rotation_xyzw: [f64; 4],
    pub right_rotation_xyzw: [f64; 4],
    pub left_yaw_deg: f64,
    pub left_pitch_deg: f64,
    pub right_yaw_deg: f64,
    pub right_pitch_deg: f64,
    pub vergence_deg: f64,
    pub focus_distance_m: f64,
    pub vor_slip_deg: f64,
    pub suggested_head_yaw_deg: f64,
    pub suggested_head_pitch_deg: f64,
    pub left_glint_visibility: f64,
    pub right_glint_visibility: f64,
    pub left_glint_dir_local: [f64; 3],
    pub right_glint_dir_local: [f64; 3],
    /// Autonomic pupil diameter in millimetres (`2.0..=7.5 mm`, light reflex + sympathetic arousal).
    pub pupil_diameter_mm: f64,
    /// Normalized pupil mesh scale relative to `3.8 mm` studio baseline (`0.52..=1.95`).
    pub pupil_scale: f64,
    /// Tear-film corneal hydration `[0.55, 1.0]` decaying gently between blinks and refreshing on blink closure.
    pub corneal_hydration: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FaceFrameOutput {
    pub time_s: f64,
    pub channels: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eyes: Option<EyeFrameOutput>,
}

// ============================================================================
// Pure Math & Neurophysiology Helpers
// ============================================================================

fn smoothstep(u: f64) -> f64 {
    let x = u.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn envelope_attack_release(t: f64, start: f64, end: f64, attack_frac: f64, release_frac: f64) -> f64 {
    if t < start || t > end || end <= start {
        return 0.0;
    }
    let dur = end - start;
    let att = (dur * attack_frac).clamp(0.04, 0.35).min(dur * 0.48);
    let rel = (dur * release_frac).clamp(0.05, 0.45).min(dur * 0.48);
    let a = smoothstep((t - start) / att);
    let r = smoothstep((end - t) / rel);
    a.min(r)
}

/// Bahill main-sequence human saccade duration in seconds: `21 ms + 2.2 ms / deg`.
pub fn bahill_saccade_duration_s(amplitude_deg: f64) -> f64 {
    let a = amplitude_deg.abs().clamp(0.0, 90.0);
    if a < 0.05 {
        return 0.0;
    }
    0.021 + 0.0022 * a
}

/// Skewed saccade progress curve in `[0, 1]` peaking velocity at ~42% of saccade duration.
fn saccade_profile(u: f64) -> f64 {
    let x = u.clamp(0.0, 1.0);
    // Asymmetric minimum-jerk / skewed ease: faster launch, gentler landing
    let y = x.powf(0.82);
    let s = y * y * y * (10.0 + y * (-15.0 + 6.0 * y));
    s.clamp(0.0, 1.0)
}

/// Physiologically asymmetric blink closure envelope in `[0, 1]` centered around peak closure `t_peak`.
/// Rapid closure (~65 ms), brief nadir hold (~20 ms), slower re-opening (~145 ms).
pub fn physiological_blink_envelope(t: f64, t_peak: f64, scale: f64) -> f64 {
    let s = scale.clamp(0.5, 2.0);
    let close_s = BLINK_CLOSE_S * s;
    let hold_s = BLINK_HOLD_S * s;
    let open_s = BLINK_OPEN_S * s;
    let t0 = t_peak - close_s;
    let t1 = t_peak;
    let t2 = t_peak + hold_s;
    let t3 = t2 + open_s;
    if t <= t0 || t >= t3 {
        0.0
    } else if t < t1 {
        let u = (t - t0) / close_s;
        // Fast accelerating snap down (levator relaxation + orbicularis burst)
        smoothstep(u.powf(0.85))
    } else if t <= t2 {
        1.0
    } else {
        let u = (t - t2) / open_s;
        // Slower, gentler levator re-elevation
        1.0 - smoothstep(u.powf(1.18))
    }
}

/// Deterministic splitmix64 PRNG for repeatable micro-saccades and spontaneous blink schedules.
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn rand_unit(seed: u64, idx: u64) -> f64 {
    let v = splitmix64(seed ^ idx.wrapping_mul(0x517C_C1B7_2722_0A95));
    ((v >> 11) as f64) / ((1u64 << 53) as f64)
}

struct HeadPoseInterp {
    times: Vec<f64>,
    positions: Vec<DVec3>,
    rotations: Vec<DQuat>,
}

impl HeadPoseInterp {
    fn from_inputs(inputs: &[HeadPoseSampleInput]) -> Result<Self, String> {
        if inputs.is_empty() {
            return Ok(Self {
                times: vec![0.0],
                positions: vec![DVec3::ZERO],
                rotations: vec![DQuat::IDENTITY],
            });
        }
        let mut sorted: Vec<(f64, DVec3, DQuat)> = Vec::with_capacity(inputs.len());
        for s in inputs {
            if !s.time_s.is_finite() {
                return Err("non-finite head pose time_s".into());
            }
            let p = vec3_from_slice(&s.position_m)?;
            let q = quat_from_slice(&s.rotation_xyzw)?;
            sorted.push((s.time_s, p, q));
        }
        sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut times = Vec::with_capacity(sorted.len());
        let mut positions = Vec::with_capacity(sorted.len());
        let mut rotations = Vec::with_capacity(sorted.len());
        let mut prev_q = sorted[0].2;
        for (t, p, q) in sorted {
            let qa = align_hemisphere(q, prev_q);
            prev_q = qa;
            times.push(t);
            positions.push(p);
            rotations.push(qa);
        }
        Ok(Self {
            times,
            positions,
            rotations,
        })
    }

    fn eval(&self, t: f64) -> (DVec3, DQuat) {
        if self.times.len() == 1 || t <= self.times[0] {
            return (self.positions[0], self.rotations[0]);
        }
        let last = self.times.len() - 1;
        if t >= self.times[last] {
            return (self.positions[last], self.rotations[last]);
        }
        for i in 0..last {
            if t >= self.times[i] && t <= self.times[i + 1] {
                let span = (self.times[i + 1] - self.times[i]).max(1e-12);
                let u = ((t - self.times[i]) / span).clamp(0.0, 1.0);
                let p = self.positions[i].lerp(self.positions[i + 1], u);
                let q = self.rotations[i].slerp(self.rotations[i + 1], u).normalize();
                return (p, q);
            }
        }
        (self.positions[last], self.rotations[last])
    }
}

struct EyeFrameBasis {
    right: DVec3,
    up: DVec3,
    front: DVec3,
}

impl EyeFrameBasis {
    fn from_rig(rig: &FaceRigInput) -> Result<Self, String> {
        let r = vec3_from_slice(&rig.right)?;
        let u = vec3_from_slice(&rig.up)?;
        let f = vec3_from_slice(&rig.front)?;
        let fnrm = f.try_normalize().ok_or("zero head front axis")?;
        let unrm = (u - fnrm * u.dot(fnrm))
            .try_normalize()
            .ok_or("head up axis collinear with front")?;
        let rnrm = unrm.cross(fnrm).try_normalize().ok_or("degenerate head basis")?;
        // Preserve right handedness while verifying declared right aligns within hemisphere
        if rnrm.dot(r) < 0.0 {
            return Err("left-handed head basis (right must satisfy up x front)".into());
        }
        Ok(Self {
            right: rnrm,
            up: unrm,
            front: fnrm,
        })
    }

    /// Convert a head-local unit direction into anatomical `(yaw_deg, pitch_deg)` relative to `front`.
    /// Positive yaw turns toward `+right`; positive pitch elevates toward `+up`.
    fn dir_to_yaw_pitch_deg(&self, dir_local: DVec3) -> (f64, f64) {
        let d = dir_local.normalize_or(self.front);
        let x = d.dot(self.right);
        let y = d.dot(self.up);
        let z = d.dot(self.front);
        let yaw = x.atan2(z).to_degrees();
        let pitch = y.clamp(-1.0, 1.0).asin().to_degrees();
        (yaw, pitch)
    }

    /// Reconstruct head-local unit gaze direction from clamped `(yaw_deg, pitch_deg)`.
    fn yaw_pitch_to_dir(&self, yaw_deg: f64, pitch_deg: f64) -> DVec3 {
        let yaw = yaw_deg.to_radians();
        let pitch = pitch_deg.to_radians();
        let cp = pitch.cos();
        (self.right * (cp * yaw.sin()) + self.up * pitch.sin() + self.front * (cp * yaw.cos()))
            .normalize()
    }

    /// Listing's Law torsion-free quaternion rotating `self.front` onto `dir_local` in head-local space.
    fn listing_quat(&self, dir_local: DVec3) -> DQuat {
        let target = dir_local.normalize_or(self.front);
        DQuat::from_rotation_arc(self.front, target).normalize()
    }
}

/// Apply FACS/ARKit emotion preset with anatomical Duchenne coupling & realistic subtle asymmetry.
fn add_emotion_preset(
    channels: &mut [f64; 52],
    emotion: &str,
    w: f64,
    asym_l: f64,
    asym_r: f64,
    has_eyes: bool,
    has_brows: bool,
    has_mouth: bool,
) -> Result<(), String> {
    if w <= 1e-6 {
        return Ok(());
    }
    let mut add = |name: &str, val: f64| {
        if let Some(idx) = channel_index(name) {
            channels[idx] += val;
        }
    };
    match emotion {
        "neutral" => {}
        "joy" | "warm_smile" => {
            if has_mouth {
                let s = if emotion == "joy" { 0.88 } else { 0.62 };
                add("mouthSmileLeft", s * w * asym_l);
                add("mouthSmileRight", s * w * asym_r);
                add("mouthDimpleLeft", 0.28 * s * w * asym_l);
                add("mouthDimpleRight", 0.28 * s * w * asym_r);
                // Duchenne AU6+AU12 cheek raise & subtle jaw parting
                add("cheekSquintLeft", 0.68 * s * w * asym_l);
                add("cheekSquintRight", 0.68 * s * w * asym_r);
                if emotion == "joy" {
                    add("jawOpen", 0.14 * w);
                    add("mouthUpperUpLeft", 0.18 * w);
                    add("mouthUpperUpRight", 0.18 * w);
                }
            }
            if has_eyes {
                add("eyeSquintLeft", 0.34 * w * asym_l);
                add("eyeSquintRight", 0.34 * w * asym_r);
            }
            if has_brows {
                add("browOuterUpLeft", 0.12 * w);
                add("browOuterUpRight", 0.12 * w);
            }
        }
        "smirk" => {
            if has_mouth {
                add("mouthSmileRight", 0.72 * w);
                add("mouthSmileLeft", 0.10 * w);
                add("mouthDimpleRight", 0.42 * w);
                add("mouthRight", 0.22 * w);
                add("mouthPressLeft", 0.18 * w);
                // Non-Duchenne: low cheekSquint distinguishes smirk from genuine joy
                add("cheekSquintRight", 0.14 * w);
            }
            if has_brows {
                add("browOuterUpRight", 0.32 * w);
                add("browDownLeft", 0.18 * w);
            }
        }
        "surprise" | "gasp" => {
            if has_brows {
                add("browInnerUp", 0.85 * w);
                add("browOuterUpLeft", 0.78 * w * asym_l);
                add("browOuterUpRight", 0.78 * w * asym_r);
            }
            if has_eyes {
                add("eyeWideLeft", 0.72 * w);
                add("eyeWideRight", 0.72 * w);
            }
            if has_mouth {
                let open = if emotion == "gasp" { 0.78 } else { 0.56 };
                add("jawOpen", open * w);
                add("mouthFunnel", 0.38 * w);
            }
        }
        "fear" => {
            if has_brows {
                add("browInnerUp", 0.90 * w);
                add("browDownLeft", 0.22 * w);
                add("browDownRight", 0.22 * w);
            }
            if has_eyes {
                add("eyeWideLeft", 0.76 * w);
                add("eyeWideRight", 0.76 * w);
            }
            if has_mouth {
                add("mouthStretchLeft", 0.62 * w);
                add("mouthStretchRight", 0.62 * w);
                add("jawOpen", 0.36 * w);
                add("mouthFrownLeft", 0.28 * w);
                add("mouthFrownRight", 0.28 * w);
            }
        }
        "anger" => {
            if has_brows {
                add("browDownLeft", 0.88 * w * asym_l);
                add("browDownRight", 0.88 * w * asym_r);
            }
            if has_eyes {
                add("eyeSquintLeft", 0.52 * w);
                add("eyeSquintRight", 0.52 * w);
            }
            if has_mouth {
                add("noseSneerLeft", 0.42 * w);
                add("noseSneerRight", 0.42 * w);
                add("mouthFrownLeft", 0.48 * w);
                add("mouthFrownRight", 0.48 * w);
                add("mouthPressLeft", 0.54 * w);
                add("mouthPressRight", 0.54 * w);
                add("jawForward", 0.24 * w);
            }
        }
        "sadness" => {
            if has_brows {
                add("browInnerUp", 0.82 * w);
                add("browDownLeft", 0.16 * w);
                add("browDownRight", 0.16 * w);
            }
            if has_mouth {
                add("mouthFrownLeft", 0.68 * w * asym_l);
                add("mouthFrownRight", 0.68 * w * asym_r);
                add("mouthShrugLower", 0.46 * w);
                add("mouthPressLeft", 0.22 * w);
                add("mouthPressRight", 0.22 * w);
            }
        }
        "disgust" => {
            if has_brows {
                add("browDownLeft", 0.56 * w);
                add("browDownRight", 0.56 * w);
            }
            if has_eyes {
                add("eyeSquintLeft", 0.48 * w);
                add("eyeSquintRight", 0.48 * w);
            }
            if has_mouth {
                add("noseSneerLeft", 0.82 * w * asym_l);
                add("noseSneerRight", 0.82 * w * asym_r);
                add("mouthUpperUpLeft", 0.62 * w);
                add("mouthUpperUpRight", 0.62 * w);
                add("mouthFrownLeft", 0.36 * w);
                add("mouthFrownRight", 0.36 * w);
            }
        }
        "skeptical" => {
            if has_brows {
                add("browOuterUpLeft", 0.76 * w);
                add("browDownRight", 0.54 * w);
            }
            if has_eyes {
                add("eyeSquintRight", 0.44 * w);
            }
            if has_mouth {
                add("mouthPressLeft", 0.34 * w);
                add("mouthPressRight", 0.34 * w);
                add("mouthLeft", 0.28 * w);
                add("mouthShrugUpper", 0.22 * w);
            }
        }
        "focused" => {
            if has_brows {
                add("browDownLeft", 0.36 * w);
                add("browDownRight", 0.36 * w);
            }
            if has_eyes {
                add("eyeSquintLeft", 0.28 * w);
                add("eyeSquintRight", 0.28 * w);
            }
            if has_mouth {
                add("mouthPressLeft", 0.22 * w);
                add("mouthPressRight", 0.22 * w);
            }
        }
        "embarrassed" => {
            if has_brows {
                add("browInnerUp", 0.48 * w);
            }
            if has_mouth {
                add("mouthSmileLeft", 0.32 * w);
                add("mouthSmileRight", 0.32 * w);
                add("mouthPressLeft", 0.44 * w);
                add("mouthPressRight", 0.44 * w);
                add("mouthRollLower", 0.26 * w);
                add("cheekSquintLeft", 0.25 * w);
                add("cheekSquintRight", 0.25 * w);
            }
        }
        "wink_left" => {
            if !has_eyes {
                return Err("absent_eye_landmarks: wink_left requires left_eye & right_eye landmarks".into());
            }
            add("eyeBlinkLeft", 1.0 * w);
            add("cheekSquintLeft", 0.48 * w);
            if has_brows {
                add("browDownLeft", 0.24 * w);
            }
            if has_mouth {
                add("mouthSmileLeft", 0.28 * w);
            }
        }
        "wink_right" => {
            if !has_eyes {
                return Err("absent_eye_landmarks: wink_right requires left_eye & right_eye landmarks".into());
            }
            add("eyeBlinkRight", 1.0 * w);
            add("cheekSquintRight", 0.48 * w);
            if has_brows {
                add("browDownRight", 0.24 * w);
            }
            if has_mouth {
                add("mouthSmileRight", 0.28 * w);
            }
        }
        "blink" => {
            if !has_eyes {
                return Err("absent_eye_landmarks: blink requires eye landmarks".into());
            }
            add("eyeBlinkLeft", 1.0 * w);
            add("eyeBlinkRight", 1.0 * w);
        }
        other => {
            return Err(format!("unsupported_face_emotion: '{other}'"));
        }
    }
    Ok(())
}

/// Canonical viseme-to-ARKit articulator targets + Cohen-Massaro dominance parameters
/// `(alpha_dominance, theta_before_rate, theta_after_rate)`.
fn viseme_targets(viseme: &str) -> Result<(&'static [(&'static str, f64)], f64, f64, f64), String> {
    match viseme {
        "sil" => Ok((&[], 0.35, 16.0, 16.0)),
        // Bilabial stop (p/b/m): tight lip seal, strong dominance so lips always close cleanly!
        "PP" => Ok((
            &[
                ("mouthClose", 0.95),
                ("mouthPressLeft", 0.65),
                ("mouthPressRight", 0.65),
                ("mouthRollLower", 0.28),
                ("mouthRollUpper", 0.22),
            ],
            1.60,
            26.0,
            24.0,
        )),
        // Labiodental (f/v): lower lip tucked under upper teeth
        "FF" => Ok((
            &[
                ("mouthRollLower", 0.68),
                ("mouthUpperUpLeft", 0.26),
                ("mouthUpperUpRight", 0.26),
                ("jawOpen", 0.10),
            ],
            1.30,
            22.0,
            20.0,
        )),
        // Dental fricative (th)
        "TH" => Ok((
            &[
                ("jawOpen", 0.18),
                ("tongueOut", 0.35),
                ("mouthStretchLeft", 0.18),
                ("mouthStretchRight", 0.18),
            ],
            1.10,
            20.0,
            18.0,
        )),
        // Alveolar stop (t/d/l)
        "DD" => Ok((
            &[
                ("jawOpen", 0.20),
                ("mouthStretchLeft", 0.20),
                ("mouthStretchRight", 0.20),
                ("mouthLowerDownLeft", 0.16),
                ("mouthLowerDownRight", 0.16),
            ],
            0.90,
            22.0,
            20.0,
        )),
        // Velar stop (k/g)
        "kk" => Ok((
            &[
                ("jawOpen", 0.26),
                ("mouthLowerDownLeft", 0.22),
                ("mouthLowerDownRight", 0.22),
            ],
            0.85,
            20.0,
            18.0,
        )),
        // Postalveolar (ch/j/sh): flared lips
        "CH" => Ok((
            &[
                ("mouthFunnel", 0.66),
                ("jawOpen", 0.16),
                ("mouthShrugUpper", 0.25),
            ],
            1.25,
            19.0,
            18.0,
        )),
        // Sibilant (s/z): narrow dental slit
        "SS" => Ok((
            &[
                ("mouthStretchLeft", 0.42),
                ("mouthStretchRight", 0.42),
                ("jawOpen", 0.08),
                ("mouthUpperUpLeft", 0.20),
                ("mouthUpperUpRight", 0.20),
                ("mouthLowerDownLeft", 0.20),
                ("mouthLowerDownRight", 0.20),
            ],
            1.20,
            22.0,
            20.0,
        )),
        // Nasal (n)
        "nn" => Ok((
            &[
                ("jawOpen", 0.14),
                ("mouthClose", 0.18),
                ("mouthStretchLeft", 0.14),
                ("mouthStretchRight", 0.14),
            ],
            0.85,
            19.0,
            18.0,
        )),
        // Approximant (r)
        "RR" => Ok((
            &[
                ("mouthFunnel", 0.46),
                ("mouthPucker", 0.28),
                ("jawOpen", 0.18),
            ],
            1.00,
            16.0,
            16.0,
        )),
        // Open vowel (aa: "father")
        "aa" => Ok((
            &[
                ("jawOpen", 0.72),
                ("mouthLowerDownLeft", 0.40),
                ("mouthLowerDownRight", 0.40),
                ("mouthUpperUpLeft", 0.18),
                ("mouthUpperUpRight", 0.18),
            ],
            1.15,
            14.0,
            13.0,
        )),
        // Mid front vowel (E: "bed")
        "E" => Ok((
            &[
                ("jawOpen", 0.44),
                ("mouthStretchLeft", 0.46),
                ("mouthStretchRight", 0.46),
                ("mouthSmileLeft", 0.20),
                ("mouthSmileRight", 0.20),
            ],
            1.05,
            15.0,
            14.0,
        )),
        // High front vowel (ih: "see")
        "ih" => Ok((
            &[
                ("jawOpen", 0.22),
                ("mouthStretchLeft", 0.56),
                ("mouthStretchRight", 0.56),
                ("mouthSmileLeft", 0.34),
                ("mouthSmileRight", 0.34),
            ],
            1.10,
            16.0,
            15.0,
        )),
        // Mid back rounded vowel (oh: "go") — long anticipation rate for realistic lip-rounding coarticulation!
        "oh" => Ok((
            &[
                ("jawOpen", 0.48),
                ("mouthFunnel", 0.74),
                ("mouthPucker", 0.32),
            ],
            1.25,
            11.0,
            12.0,
        )),
        // High back rounded vowel (ou: "soon") — strong anticipatory lip protrusion
        "ou" => Ok((
            &[
                ("jawOpen", 0.20),
                ("mouthPucker", 0.86),
                ("mouthFunnel", 0.48),
            ],
            1.35,
            10.5,
            12.0,
        )),
        other => Err(format!("unsupported_viseme: '{other}'")),
    }
}

pub fn channel_index(name: &str) -> Option<usize> {
    ARKIT_52_CHANNELS.binary_search(&name).ok()
}

/// Natural anatomical angular frequency (rad/s) for 2nd-order critically damped muscle smoothing.
fn channel_muscle_omega(idx: usize) -> f64 {
    let name = ARKIT_52_CHANNELS[idx];
    if name.starts_with("eyeBlink") || name.starts_with("eyeLook") {
        // Eyelids & oculomotor coupling are rapid; blink envelope already carries physiological timing
        48.0
    } else if name.starts_with("eyeWide") || name.starts_with("eyeSquint") {
        26.0
    } else if name == "mouthClose" || name.starts_with("mouthPress") {
        // Lip stops need crisp closure for speech plosives
        34.0
    } else if name.starts_with("jaw") || name.starts_with("cheek") {
        // Heavier mandibular & zygomatic mass
        14.0
    } else if name.starts_with("brow") {
        16.0
    } else {
        20.0
    }
}

/// Enforce anatomical mutual-exclusion and lip/jaw non-penetration invariants on a 52-channel frame.
fn enforce_anatomical_invariants(ch: &mut [f64; 52]) {
    for v in ch.iter_mut() {
        *v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    }
    let idx = |n: &str| channel_index(n).unwrap();

    // 1. eyeBlink vs eyeWide mutual exclusion (an eye cannot be both slammed shut and peeled wide!)
    for (blink_k, wide_k) in [
        ("eyeBlinkLeft", "eyeWideLeft"),
        ("eyeBlinkRight", "eyeWideRight"),
    ] {
        let bi = idx(blink_k);
        let wi = idx(wide_k);
        ch[wi] = ch[wi].min((1.0 - ch[bi]).max(0.0));
    }

    // 2. browDown vs browInnerUp/browOuterUp mutual attenuation
    let biu = idx("browInnerUp");
    for (down_k, out_k) in [
        ("browDownLeft", "browOuterUpLeft"),
        ("browDownRight", "browOuterUpRight"),
    ] {
        let di = idx(down_k);
        let oi = idx(out_k);
        let sum = ch[di] + ch[oi];
        if sum > 1.0 {
            let s = 1.0 / sum;
            ch[di] *= s;
            ch[oi] *= s;
        }
        // Allow oblique sadness/fear inner-up + moderate outer down, cap sum <= 1.25
        if ch[di] + ch[biu] > 1.25 {
            ch[di] = (1.25 - ch[biu]).max(0.0);
        }
    }

    // 3. mouthSmile vs mouthFrown mutual exclusion per side
    for (sm_k, fr_k) in [
        ("mouthSmileLeft", "mouthFrownLeft"),
        ("mouthSmileRight", "mouthFrownRight"),
    ] {
        let si = idx(sm_k);
        let fi = idx(fr_k);
        let sum = ch[si] + ch[fi];
        if sum > 1.0 {
            let s = 1.0 / sum;
            ch[si] *= s;
            ch[fi] *= s;
        }
    }

    // 4. mouthPucker vs mouthStretch conflict attenuation
    let puck = idx("mouthPucker");
    for st_k in ["mouthStretchLeft", "mouthStretchRight"] {
        let si = idx(st_k);
        let sum = ch[puck] + ch[si];
        if sum > 1.05 {
            let s = 1.05 / sum;
            ch[puck] *= s;
            ch[si] *= s;
        }
    }

    // 5. Lip-jaw penetration guard: when mouthClose (bilabial seal) is strong (> 0.6),
    //    cap jawOpen so teeth/lips never clip through a sealed bilabial plosive!
    let mc = idx("mouthClose");
    let jo = idx("jawOpen");
    if ch[mc] > 0.55 {
        let max_jaw = (1.0 - ch[mc]) * 0.45;
        ch[jo] = ch[jo].min(max_jaw);
    }

    // 6. Opposite eyeLook pairs cannot both be positive on the same eye
    for (a_k, b_k) in [
        ("eyeLookInLeft", "eyeLookOutLeft"),
        ("eyeLookInRight", "eyeLookOutRight"),
        ("eyeLookUpLeft", "eyeLookDownLeft"),
        ("eyeLookUpRight", "eyeLookDownRight"),
    ] {
        let ai = idx(a_k);
        let bi = idx(b_k);
        if ch[ai] >= ch[bi] {
            ch[ai] -= ch[bi];
            ch[bi] = 0.0;
        } else {
            ch[bi] -= ch[ai];
            ch[ai] = 0.0;
        }
    }
}

/// Primary pure-Rust entry point for `op: "face_perform"` (`bluedraft.face-perform.v1`).
pub fn run_face_perform(request: &Value) -> Result<Value, String> {
    let req: FacePerformRequest = serde_json::from_value(request.clone())
        .map_err(|e| format!("invalid face_perform request: {e}"))?;

    if !req.duration_s.is_finite() || req.duration_s <= 0.0 || req.duration_s > 600.0 {
        return Err("duration_s must be finite in (0, 600]".into());
    }
    if !req.fps.is_finite() || req.fps < 12.0 || req.fps > 240.0 {
        return Err("fps must be finite in [12, 240]".into());
    }

    let basis = EyeFrameBasis::from_rig(&req.rig)?;
    let key_light_world = vec3_from_slice(&req.rig.key_light_world_dir)?
        .try_normalize()
        .unwrap_or(DVec3::new(0.35, 0.72, 0.60).normalize());

    // Validate bilateral eyes if provided (reject single-eye half-specs or overlapping eyeballs!)
    let eye_pair = match (&req.rig.left_eye, &req.rig.right_eye) {
        (Some(le), Some(re)) => {
            let lc = vec3_from_slice(&le.center_local_m)?;
            let rc = vec3_from_slice(&re.center_local_m)?;
            if !le.radius_m.is_finite()
                || le.radius_m <= 1e-4
                || !re.radius_m.is_finite()
                || re.radius_m <= 1e-4
            {
                return Err("eye radius_m must be finite and > 0.1 mm".into());
            }
            let ipd = (rc - lc).length();
            if ipd <= le.radius_m + re.radius_m {
                return Err(format!(
                    "overlapping_eye_landmarks: interpupillary distance {ipd:.4}m <= sum of radii {:.4}m",
                    le.radius_m + re.radius_m
                ));
            }
            Some((lc, le.radius_m, rc, re.radius_m, ipd))
        }
        (None, None) => None,
        _ => {
            return Err(
                "incomplete_eye_landmarks: provide both left_eye and right_eye or omit both".into(),
            )
        }
    };
    let has_eyes = eye_pair.is_some();

    // Fail-closed capability validation across ALL beats & visemes BEFORE generating frames
    for (bi, beat) in req.beats.iter().enumerate() {
        if !beat.start_s.is_finite() || !beat.end_s.is_finite() || beat.end_s <= beat.start_s {
            return Err(format!("beat[{bi}] has invalid [start_s, end_s]"));
        }
        if !beat.intensity.is_finite() || beat.intensity < 0.0 || beat.intensity > 2.0 {
            return Err(format!("beat[{bi}] intensity must be in [0, 2]"));
        }
        if beat.gaze_world_m.is_some() && !has_eyes {
            return Err(format!(
                "absent_eye_landmarks: beat[{bi}] requests gaze_world_m but rig has no eye landmarks"
            ));
        }
        if let Some(em) = beat.emotion.as_deref() {
            if matches!(em, "wink_left" | "wink_right" | "blink") && !has_eyes {
                return Err(format!(
                    "absent_eye_landmarks: beat[{bi}] requests '{em}' without eye landmarks"
                ));
            }
            if matches!(em, "joy" | "warm_smile" | "smirk" | "gasp") && !req.rig.has_mouth {
                return Err(format!(
                    "absent_mouth_landmarks: beat[{bi}] requests '{em}' on mouthless rig"
                ));
            }
        }
        for (k, &v) in &beat.channel_overrides {
            if channel_index(k).is_none() {
                return Err(format!("unknown ARKit channel override '{k}' in beat[{bi}]"));
            }
            if !v.is_finite() {
                return Err(format!("non-finite override for '{k}' in beat[{bi}]"));
            }
            if k.starts_with("eye") && !has_eyes {
                return Err(format!(
                    "absent_eye_landmarks: beat[{bi}] overrides '{k}' without eye landmarks"
                ));
            }
            if (k.starts_with("mouth") || k.starts_with("jaw") || k == "tongueOut")
                && !req.rig.has_mouth
            {
                return Err(format!(
                    "absent_mouth_landmarks: beat[{bi}] overrides '{k}' on mouthless rig"
                ));
            }
        }
    }

    if !req.visemes.is_empty() && !req.rig.has_mouth {
        return Err("absent_mouth_landmarks: speech visemes require has_mouth = true".into());
    }
    for (vi, vc) in req.visemes.iter().enumerate() {
        if !vc.start_s.is_finite() || !vc.end_s.is_finite() || vc.end_s <= vc.start_s {
            return Err(format!("viseme[{vi}] has invalid [start_s, end_s]"));
        }
        let _ = viseme_targets(&vc.viseme)?;
    }

    let head_interp = HeadPoseInterp::from_inputs(&req.head_poses)?;
    let n_steps = (req.duration_s * req.fps).round().max(1.0) as usize;
    let dt = req.duration_s / (n_steps as f64);
    let vor_gain = req.style.vor_gain.clamp(0.0, 1.0);
    let lid_follow = req.style.lid_pitch_follow.clamp(0.0, 1.0);
    let asym_scale = req.style.asymmetry_scale.clamp(0.0, 0.15);

    // 1. Pre-plan spontaneous physiological blink schedule (deterministic from seed)
    let mut scheduled_blinks: Vec<(f64, f64)> = Vec::new(); // (t_peak_s, duration_scale)
    if has_eyes && req.rig.has_lids && req.style.blink_rate_per_min > 0.0 {
        let mean_interval = (60.0 / req.style.blink_rate_per_min).clamp(1.2, 12.0);
        let mut cursor = mean_interval * (0.45 + 0.55 * rand_unit(req.seed, 1));
        let mut b_idx = 2u64;
        while cursor < req.duration_s - 0.18 {
            // Suppress spontaneous blinks during explicit still_eyes or wink beats
            let suppressed = req.beats.iter().any(|b| {
                cursor >= b.start_s
                    && cursor <= b.end_s
                    && (b.still_eyes
                        || matches!(b.emotion.as_deref(), Some("wink_left" | "wink_right" | "blink")))
            });
            if !suppressed {
                let dur_scale = 0.88 + 0.24 * rand_unit(req.seed, b_idx + 1000);
                scheduled_blinks.push((cursor, dur_scale));
            }
            let jitter = 0.65 + 0.70 * rand_unit(req.seed, b_idx);
            cursor += mean_interval * jitter;
            b_idx += 1;
        }
    }

    // 2. Plan Bahill main-sequence saccade transitions between gaze beats + saccade-coupled blinks
    #[derive(Clone)]
    struct GazeSegment {
        t_start: f64,
        t_end: f64,
        from_world: DVec3,
        to_world: DVec3,
        is_saccade: bool,
        amp_deg: f64,
    }
    let mut gaze_beats: Vec<(f64, f64, DVec3)> = Vec::new();
    for b in &req.beats {
        if let Some(gt) = b.gaze_world_m {
            let gv = vec3_from_slice(&gt)?;
            gaze_beats.push((b.start_s, b.end_s, gv));
        }
    }
    gaze_beats.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut saccades: Vec<GazeSegment> = Vec::new();
    let default_far_world = |t: f64| -> DVec3 {
        let (hp, hq) = head_interp.eval(t);
        hp + hq * (basis.front * 4.0)
    };
    let mut prev_target = if let Some(&(gs, _, gt)) = gaze_beats.first() {
        if gs <= 1e-6 {
            gt
        } else {
            default_far_world(0.0)
        }
    } else {
        default_far_world(0.0)
    };
    let mut max_saccade_amp_deg = 0.0f64;
    for (gi, &(gs, ge, target)) in gaze_beats.iter().enumerate() {
        if gi == 0 && gs <= 1e-6 {
            prev_target = target;
            continue;
        }
        let (hp, hq) = head_interp.eval(gs);
        let d0 = (hq.conjugate() * (prev_target - hp)).normalize_or(basis.front);
        let d1 = (hq.conjugate() * (target - hp)).normalize_or(basis.front);
        let amp_deg = d0.dot(d1).clamp(-1.0, 1.0).acos().to_degrees();
        let sac_dur = bahill_saccade_duration_s(amp_deg);
        let dist_change = ((target - hp).length() - (prev_target - hp).length()).abs();
        // Pure depth vergence transition (~160 ms) when angular saccade is tiny but focal plane shifts
        let trans_dur = if sac_dur > 1e-4 {
            sac_dur
        } else if dist_change > 0.15 {
            0.160
        } else {
            0.0
        };
        if trans_dur > 1e-4 {
            max_saccade_amp_deg = max_saccade_amp_deg.max(amp_deg);
            saccades.push(GazeSegment {
                t_start: gs,
                t_end: (gs + trans_dur).min(ge),
                from_world: prev_target,
                to_world: target,
                is_saccade: true,
                amp_deg,
            });
            // Large gaze shift naturally triggers a coordinated masking blink!
            if has_eyes
                && req.rig.has_lids
                && req.style.saccade_blinks
                && amp_deg >= SACCADE_BLINK_THRESHOLD_DEG
            {
                let t_peak = gs + trans_dur * 0.52;
                let too_close = scheduled_blinks
                    .iter()
                    .any(|&(tb, _)| (tb - t_peak).abs() < 0.32);
                if !too_close {
                    scheduled_blinks.push((t_peak, 0.92));
                }
            }
        }
        prev_target = target;
    }

    // Helper: evaluate active world gaze point at time `t`
    let eval_world_gaze = |t: f64| -> (DVec3, bool) {
        // Check if inside an active Bahill saccade flight
        for seg in &saccades {
            if t >= seg.t_start && t < seg.t_end && seg.is_saccade {
                let u = (t - seg.t_start) / (seg.t_end - seg.t_start).max(1e-6);
                let s = saccade_profile(u);
                return (seg.from_world.lerp(seg.to_world, s), true);
            }
        }
        // Latest gaze beat whose start_s <= t and end_s >= t (or hold last gaze target)
        let mut active: Option<DVec3> = None;
        for &(gs, ge, target) in &gaze_beats {
            if t >= gs && t <= ge {
                active = Some(target);
            }
        }
        if let Some(gt) = active {
            return (gt, false);
        }
        (default_far_world(t), false)
    };

    // 3. Evaluate timeline frame-by-frame with 2nd-order muscle smoothing + VOR + coarticulation
    let mut frames: Vec<FaceFrameOutput> = Vec::with_capacity(n_steps + 1);
    let mut cur_ch = [0.0f64; 52];
    let mut vel_ch = [0.0f64; 52];
    let mut prev_l_q = DQuat::IDENTITY;
    let mut prev_r_q = DQuat::IDENTITY;

    // Autonomic pupil & tear-film state (Watson-Yellott light baseline + sympathetic arousal)
    let lux = req.style.ambient_lux.clamp(1.0, 100_000.0);
    let base_pupil_mm = (7.2 - 1.15 * lux.log10()).clamp(2.1, 7.2);
    let mut cur_pupil_mm = base_pupil_mm;
    let mut corneal_hydration = 1.0f64;
    let mut min_pupil_mm = f64::INFINITY;
    let mut max_pupil_mm = 0.0f64;

    // Telemetry accumulators
    let mut max_ocular_angle_deg = 0.0f64;
    let mut max_vergence_deg = 0.0f64;
    let mut max_vor_slip_deg = 0.0f64;
    let mut max_channel_vel = 0.0f64;
    let mut total_saccades = saccades.len();
    let mut lip_jaw_violations = 0usize;
    let mut exclusion_violations = 0usize;
    let mut prev_emitted_ch = [0.0f64; 52];

    for step in 0..=n_steps {
        let t = (step as f64) * dt;
        let mut target_ch = [0.0f64; 52];

        let any_still_eyes = req
            .beats
            .iter()
            .any(|b| b.still_eyes && t >= b.start_s && t <= b.end_s);
        let any_still_mouth = req
            .beats
            .iter()
            .any(|b| b.still_mouth && t >= b.start_s && t <= b.end_s);

        // 3A. Emotion beats with subtle bilateral lead & physiological asymmetry
        for (bi, beat) in req.beats.iter().enumerate() {
            if t < beat.start_s || t > beat.end_s {
                continue;
            }
            let lead_s = if beat.symmetric { 0.0 } else { 0.018 };
            let asym_sign = if (bi % 2) == 0 { 1.0 } else { -1.0 };
            let asym_l = if beat.symmetric {
                1.0
            } else {
                1.0 + asym_sign * asym_scale
            };
            let asym_r = if beat.symmetric {
                1.0
            } else {
                1.0 - asym_sign * asym_scale
            };
            let w_base = envelope_attack_release(t, beat.start_s, beat.end_s, 0.22, 0.26)
                * beat.intensity;
            let _w_lag = envelope_attack_release(
                (t - lead_s).max(beat.start_s),
                beat.start_s,
                beat.end_s,
                0.22,
                0.26,
            ) * beat.intensity;

            if let Some(em) = beat.emotion.as_deref() {
                if em == "blink" {
                    let peak = 0.5 * (beat.start_s + beat.end_s);
                    let bw = physiological_blink_envelope(t, peak, 1.0) * beat.intensity;
                    add_emotion_preset(
                        &mut target_ch,
                        em,
                        bw,
                        1.0,
                        1.0,
                        has_eyes && !any_still_eyes,
                        req.rig.has_brows,
                        req.rig.has_mouth && !any_still_mouth,
                    )?;
                } else {
                    add_emotion_preset(
                        &mut target_ch,
                        em,
                        w_base,
                        asym_l,
                        asym_r,
                        has_eyes && !any_still_eyes,
                        req.rig.has_brows,
                        req.rig.has_mouth && !any_still_mouth,
                    )?;
                }
            }
            for (k, &v) in &beat.channel_overrides {
                if let Some(ci) = channel_index(k) {
                    target_ch[ci] += v * w_base;
                }
            }
        }

        // 3B. Cohen-Massaro Dominance-Function Speech Viseme Coarticulation
        if req.rig.has_mouth && !any_still_mouth && !req.visemes.is_empty() {
            let mut num = [0.0f64; 52];
            let mut den = [0.0f64; 52];
            for vc in &req.visemes {
                let (targets, alpha, theta_b, theta_f) = viseme_targets(&vc.viseme)?;
                let tc = 0.5 * (vc.start_s + vc.end_s);
                let half = 0.5 * (vc.end_s - vc.start_s);
                // Dominance stays flat inside the core phoneme interval and decays exponentially outside!
                let dist = (t - tc).abs() - half * 0.55;
                let dom = if dist <= 0.0 {
                    alpha * vc.strength
                } else if t < tc {
                    alpha * vc.strength * (-theta_b * dist).exp()
                } else {
                    alpha * vc.strength * (-theta_f * dist).exp()
                };
                if dom < 1e-4 {
                    continue;
                }
                for &(ch_name, val) in targets {
                    if let Some(ci) = channel_index(ch_name) {
                        num[ci] += dom * val;
                        den[ci] += dom;
                    }
                }
                // `sil` contributes gentle relaxation toward neutral mouth
                if targets.is_empty() {
                    for &rk in &["jawOpen", "mouthFunnel", "mouthPucker", "mouthClose"] {
                        let ci = channel_index(rk).unwrap();
                        den[ci] += dom * 0.6;
                    }
                }
            }
            // Superpose coarticulated speech onto residual emotion without clipping
            for ci in 0..52 {
                if den[ci] > 1e-4 {
                    let speech_val = num[ci] / (den[ci] + 0.18);
                    let speech_blend = (den[ci] / (den[ci] + 0.35)).clamp(0.0, 1.0);
                    let name = ARKIT_52_CHANNELS[ci];
                    if name == "mouthSmileLeft" || name == "mouthSmileRight" {
                        // Preserve smiling character expression while speaking!
                        target_ch[ci] = target_ch[ci].max(speech_val);
                    } else {
                        target_ch[ci] = target_ch[ci] * (1.0 - 0.72 * speech_blend) + speech_val;
                    }
                }
            }
        }

        // 3C. Spontaneous & saccade-coupled physiological blinks
        let mut blink_env = 0.0f64;
        if has_eyes && req.rig.has_lids && !any_still_eyes {
            for &(t_peak, dur_scale) in &scheduled_blinks {
                blink_env = blink_env.max(physiological_blink_envelope(t, t_peak, dur_scale));
            }
        }

        // 3D. Exact 3D Binocular Eye Vergence + VOR + Micro-saccades + Lid-Follows-Pitch + Glints
        let eye_frame = if let Some((l_local, _l_r, r_local, _r_r, _ipd)) = eye_pair {
            let (head_pos, head_rot) = head_interp.eval(t);
            let head_rot_inv = head_rot.conjugate();
            let (world_gaze_raw, in_saccade) = eval_world_gaze(t);

            // Micro-saccade / physiological fixation drift (inhibited during saccades, blinks, or still_eyes!)
            let blink_inhibit = (1.0 - smoothstep((blink_env - 0.55) / 0.25)).clamp(0.0, 1.0);
            let (micro_yaw_deg, micro_pitch_deg) =
                if req.style.micro_saccades && !any_still_eyes && !in_saccade && blink_inhibit > 0.01 {
                    let slot = (t / 0.42).floor() as u64;
                    let u_slot = (t / 0.42) - (slot as f64);
                    let y0 = (rand_unit(req.seed, 5000 + slot * 2) - 0.5) * 0.75;
                    let p0 = (rand_unit(req.seed, 5001 + slot * 2) - 0.5) * 0.55;
                    let y1 = (rand_unit(req.seed, 5000 + (slot + 1) * 2) - 0.5) * 0.75;
                    let p1 = (rand_unit(req.seed, 5001 + (slot + 1) * 2) - 0.5) * 0.55;
                    let blend = smoothstep((u_slot - 0.85) / 0.15);
                    (
                        (y0 + (y1 - y0) * blend) * blink_inhibit,
                        (p0 + (p1 - p0) * blend) * blink_inhibit,
                    )
                } else {
                    (0.0, 0.0)
                };

            let l_world = head_pos + head_rot * l_local;
            let r_world = head_pos + head_rot * r_local;
            let mid_world = 0.5 * (l_world + r_world);
            let focus_dist = (world_gaze_raw - mid_world).length().max(0.05);

            // Apply VOR gain: at vor_gain=1.0, eyes track exact world target countering head rotation;
            // at vor_gain < 1.0, interpolate world target gently toward head-rest forward.
            let rest_world_pt = mid_world + head_rot * (basis.front * focus_dist);
            let eff_target = rest_world_pt.lerp(world_gaze_raw, vor_gain);

            let l_dir_raw = (head_rot_inv * (eff_target - l_world)).normalize_or(basis.front);
            let r_dir_raw = (head_rot_inv * (eff_target - r_world)).normalize_or(basis.front);

            let (ly_raw, lp_raw) = basis.dir_to_yaw_pitch_deg(l_dir_raw);
            let (ry_raw, rp_raw) = basis.dir_to_yaw_pitch_deg(r_dir_raw);

            let ly = (ly_raw + micro_yaw_deg).clamp(-EYE_MAX_YAW_DEG, EYE_MAX_YAW_DEG);
            let ry = (ry_raw + micro_yaw_deg).clamp(-EYE_MAX_YAW_DEG, EYE_MAX_YAW_DEG);
            let lp = (lp_raw + micro_pitch_deg).clamp(-EYE_MAX_DOWN_DEG, EYE_MAX_UP_DEG);
            let rp = (rp_raw + micro_pitch_deg).clamp(-EYE_MAX_DOWN_DEG, EYE_MAX_UP_DEG);

            let l_dir_clamped = basis.yaw_pitch_to_dir(ly, lp);
            let r_dir_clamped = basis.yaw_pitch_to_dir(ry, rp);

            let l_q = align_hemisphere(basis.listing_quat(l_dir_clamped), prev_l_q);
            let r_q = align_hemisphere(basis.listing_quat(r_dir_clamped), prev_r_q);
            prev_l_q = l_q;
            prev_r_q = r_q;

            // Exact vergence angle = angle between left and right visual axes (inward convergence positive)
            let vergence_deg = (ly - ry).abs();
            max_vergence_deg = max_vergence_deg.max(vergence_deg);
            max_ocular_angle_deg = max_ocular_angle_deg
                .max(ly.abs())
                .max(ry.abs())
                .max(lp.abs())
                .max(rp.abs());

            // Measure per-eye VOR stabilization error against exact world target (excluding tiny micro-saccade & range clamping)
            let ideal_l_world = (world_gaze_raw - l_world).normalize_or(head_rot * basis.front);
            let ideal_r_world = (world_gaze_raw - r_world).normalize_or(head_rot * basis.front);
            let in_range = ly_raw.abs() <= EYE_MAX_YAW_DEG - 1.0
                && ry_raw.abs() <= EYE_MAX_YAW_DEG - 1.0
                && lp_raw >= -EYE_MAX_DOWN_DEG + 1.0
                && lp_raw <= EYE_MAX_UP_DEG - 1.0
                && rp_raw >= -EYE_MAX_DOWN_DEG + 1.0
                && rp_raw <= EYE_MAX_UP_DEG - 1.0;
            let vor_slip = if in_range && !in_saccade && !any_still_eyes {
                let l_no_micro_world = head_rot
                    * basis.yaw_pitch_to_dir(
                        ly_raw.clamp(-EYE_MAX_YAW_DEG, EYE_MAX_YAW_DEG),
                        lp_raw.clamp(-EYE_MAX_DOWN_DEG, EYE_MAX_UP_DEG),
                    );
                let r_no_micro_world = head_rot
                    * basis.yaw_pitch_to_dir(
                        ry_raw.clamp(-EYE_MAX_YAW_DEG, EYE_MAX_YAW_DEG),
                        rp_raw.clamp(-EYE_MAX_DOWN_DEG, EYE_MAX_UP_DEG),
                    );
                let l_err = ideal_l_world
                    .dot(l_no_micro_world)
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees();
                let r_err = ideal_r_world
                    .dot(r_no_micro_world)
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees();
                l_err.max(r_err)
            } else {
                0.0
            };
            max_vor_slip_deg = max_vor_slip_deg.max(vor_slip);

            // Ocular-led head-follow suggestion when gaze exceeds comfortable ocular zone
            let mean_yaw = 0.5 * (ly_raw + ry_raw);
            let mean_pitch = 0.5 * (lp_raw + rp_raw);
            let sug_head_yaw = if mean_yaw.abs() > EYE_COMFORT_YAW_DEG {
                mean_yaw - mean_yaw.signum() * EYE_COMFORT_YAW_DEG
            } else {
                0.0
            };
            let sug_head_pitch = if mean_pitch.abs() > EYE_COMFORT_PITCH_DEG {
                mean_pitch - mean_pitch.signum() * EYE_COMFORT_PITCH_DEG
            } else {
                0.0
            };

            // Map binocular eye yaw/pitch into canonical ARKit eyeLook* channels
            // Note: in anatomical +X = character's right (viewer's left? Wait: +X = right_eye side):
            // Right eye looking +X (right) = Out; Left eye looking +X (right) = In!
            let left_in = (ly / EYE_MAX_YAW_DEG).clamp(0.0, 1.0);
            let left_out = (-ly / EYE_MAX_YAW_DEG).clamp(0.0, 1.0);
            let right_out = (ry / EYE_MAX_YAW_DEG).clamp(0.0, 1.0);
            let right_in = (-ry / EYE_MAX_YAW_DEG).clamp(0.0, 1.0);
            let left_up = (lp / EYE_MAX_UP_DEG).clamp(0.0, 1.0);
            let left_down = (-lp / EYE_MAX_DOWN_DEG).clamp(0.0, 1.0);
            let right_up = (rp / EYE_MAX_UP_DEG).clamp(0.0, 1.0);
            let right_down = (-rp / EYE_MAX_DOWN_DEG).clamp(0.0, 1.0);

            target_ch[channel_index("eyeLookInLeft").unwrap()] = left_in;
            target_ch[channel_index("eyeLookOutLeft").unwrap()] = left_out;
            target_ch[channel_index("eyeLookInRight").unwrap()] = right_in;
            target_ch[channel_index("eyeLookOutRight").unwrap()] = right_out;
            target_ch[channel_index("eyeLookUpLeft").unwrap()] = left_up;
            target_ch[channel_index("eyeLookDownLeft").unwrap()] = left_down;
            target_ch[channel_index("eyeLookUpRight").unwrap()] = right_up;
            target_ch[channel_index("eyeLookDownRight").unwrap()] = right_down;

            // Eyelid-follows-eye-pitch coupling: looking down lowers upper lid; looking up opens lid slightly
            if req.rig.has_lids && !any_still_eyes {
                let l_lid_down = left_down * 0.62 * lid_follow;
                let r_lid_down = right_down * 0.62 * lid_follow;
                let bli = channel_index("eyeBlinkLeft").unwrap();
                let bri = channel_index("eyeBlinkRight").unwrap();
                target_ch[bli] = target_ch[bli].max(blink_env).max(l_lid_down);
                target_ch[bri] = target_ch[bri].max(blink_env).max(r_lid_down);

                let wli = channel_index("eyeWideLeft").unwrap();
                let wri = channel_index("eyeWideRight").unwrap();
                target_ch[wli] = (target_ch[wli] + left_up * 0.35 * lid_follow).min(1.0);
                target_ch[wri] = (target_ch[wri] + right_up * 0.35 * lid_follow).min(1.0);
            }

            // Corneal specular glint direction (half-vector reflection on curved cornea in head-local space)
            let light_local = (head_rot_inv * key_light_world).normalize_or(basis.front);
            let l_glint = (l_dir_clamped + light_local).normalize_or(l_dir_clamped);
            let r_glint = (r_dir_clamped + light_local).normalize_or(r_dir_clamped);

            Some((
                l_q,
                r_q,
                ly,
                lp,
                ry,
                rp,
                vergence_deg,
                focus_dist,
                vor_slip,
                sug_head_yaw,
                sug_head_pitch,
                l_glint,
                r_glint,
            ))
        } else {
            None
        };

        enforce_anatomical_invariants(&mut target_ch);

        // 3E. Region-specific 2nd-order critically damped muscle filter (frame 0 starts exact!)
        if step == 0 {
            cur_ch = target_ch;
            vel_ch = [0.0; 52];
        } else {
            for ci in 0..52 {
                let name = ARKIT_52_CHANNELS[ci];
                // Keep exact eyeLook & physiological blink envelope snappy without smearing rapid closures
                if name.starts_with("eyeLook") || name.starts_with("eyeBlink") {
                    cur_ch[ci] = target_ch[ci];
                    vel_ch[ci] = 0.0;
                } else {
                    let w = channel_muscle_omega(ci);
                    // Critically damped exact analytical exponential integrator (unconditionally stable for any dt!)
                    let x0 = cur_ch[ci] - target_ch[ci];
                    let v0 = vel_ch[ci];
                    let e = (-w * dt).exp();
                    cur_ch[ci] = target_ch[ci] + (x0 + (v0 + w * x0) * dt) * e;
                    vel_ch[ci] = (v0 - w * (v0 + w * x0) * dt) * e;
                }
            }
        }
        enforce_anatomical_invariants(&mut cur_ch);

        // Self-audit emitted channels for anatomical invariants & velocity spikes
        if step > 0 {
            for ci in 0..52 {
                let vel = (cur_ch[ci] - prev_emitted_ch[ci]).abs() / dt;
                // Exclude rapid physiological blinks/saccade eyeLook from snap metric
                let name = ARKIT_52_CHANNELS[ci];
                if !name.starts_with("eyeBlink") && !name.starts_with("eyeLook") {
                    max_channel_vel = max_channel_vel.max(vel);
                }
            }
        }
        prev_emitted_ch = cur_ch;

        let mc_val = cur_ch[channel_index("mouthClose").unwrap()];
        let jo_val = cur_ch[channel_index("jawOpen").unwrap()];
        if mc_val > 0.70 && jo_val > 0.25 {
            lip_jaw_violations += 1;
        }
        for (a_k, b_k) in [
            ("eyeBlinkLeft", "eyeWideLeft"),
            ("eyeBlinkRight", "eyeWideRight"),
            ("mouthSmileLeft", "mouthFrownLeft"),
            ("mouthSmileRight", "mouthFrownRight"),
        ] {
            if cur_ch[channel_index(a_k).unwrap()] + cur_ch[channel_index(b_k).unwrap()] > 1.001 {
                exclusion_violations += 1;
            }
        }

        // Autonomic sympathetic pupil dilation (asymmetric 280 ms constriction / 720 ms dilation)
        // + tear-film corneal hydration reset on blink closure!
        let mut arousal_mm = 0.0f64;
        for beat in &req.beats {
            if t >= beat.start_s && t <= beat.end_s {
                let w_b = envelope_attack_release(t, beat.start_s, beat.end_s, 0.22, 0.26)
                    * beat.intensity;
                let delta = match beat.emotion.as_deref() {
                    Some("fear" | "gasp" | "surprise") => 1.35,
                    Some("joy" | "warm_smile" | "anger") => 0.75,
                    Some("focused") => 0.35,
                    Some("sadness" | "embarrassed") => 0.25,
                    _ => 0.0,
                };
                arousal_mm = arousal_mm.max(delta * w_b);
            }
        }
        let target_pupil_mm = (base_pupil_mm + arousal_mm).clamp(PUPIL_MIN_MM, PUPIL_MAX_MM);
        if step == 0 {
            cur_pupil_mm = target_pupil_mm;
        } else {
            let tau = if target_pupil_mm < cur_pupil_mm { 0.28 } else { 0.72 };
            let alpha = 1.0 - (-dt / tau).exp();
            cur_pupil_mm += (target_pupil_mm - cur_pupil_mm) * alpha;
        }
        min_pupil_mm = min_pupil_mm.min(cur_pupil_mm);
        max_pupil_mm = max_pupil_mm.max(cur_pupil_mm);
        let pupil_scale = (cur_pupil_mm / PUPIL_BASELINE_MM).clamp(PUPIL_SCALE_MIN, PUPIL_SCALE_MAX);

        let lb_cur = cur_ch[channel_index("eyeBlinkLeft").unwrap()];
        let rb_cur = cur_ch[channel_index("eyeBlinkRight").unwrap()];
        if lb_cur.max(rb_cur) >= 0.82 {
            corneal_hydration = 1.0;
        } else if step > 0 {
            corneal_hydration = (corneal_hydration - 0.045 * dt).max(0.55);
        }

        // Corneal glint occlusion follows final eyelid blink closure!
        let eyes_out = eye_frame.map(
            |(
                l_q,
                r_q,
                ly,
                lp,
                ry,
                rp,
                vergence_deg,
                focus_dist,
                vor_slip,
                sug_yaw,
                sug_pitch,
                l_glint,
                r_glint,
            )| {
                let lb = lb_cur;
                let rb = rb_cur;
                let l_vis = if req.rig.has_glints {
                    (1.0 - smoothstep((lb - 0.55) / 0.35)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let r_vis = if req.rig.has_glints {
                    (1.0 - smoothstep((rb - 0.55) / 0.35)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                EyeFrameOutput {
                    left_rotation_xyzw: round_quat(l_q, 6),
                    right_rotation_xyzw: round_quat(r_q, 6),
                    left_yaw_deg: round_dp(ly, 3),
                    left_pitch_deg: round_dp(lp, 3),
                    right_yaw_deg: round_dp(ry, 3),
                    right_pitch_deg: round_dp(rp, 3),
                    vergence_deg: round_dp(vergence_deg, 3),
                    focus_distance_m: round_dp(focus_dist, 4),
                    vor_slip_deg: round_dp(vor_slip, 4),
                    suggested_head_yaw_deg: round_dp(sug_yaw, 3),
                    suggested_head_pitch_deg: round_dp(sug_pitch, 3),
                    left_glint_visibility: round_dp(l_vis, 4),
                    right_glint_visibility: round_dp(r_vis, 4),
                    left_glint_dir_local: round_vec3(l_glint, 5),
                    right_glint_dir_local: round_vec3(r_glint, 5),
                    pupil_diameter_mm: round_dp(cur_pupil_mm, 3),
                    pupil_scale: round_dp(pupil_scale, 4),
                    corneal_hydration: round_dp(corneal_hydration, 4),
                }
            },
        );

        let mut ch_map = BTreeMap::new();
        for (ci, &name) in ARKIT_52_CHANNELS.iter().enumerate() {
            let v = round_dp(cur_ch[ci], 5);
            if v > 0.0 {
                ch_map.insert(name.to_string(), v);
            }
        }

        frames.push(FaceFrameOutput {
            time_s: round_dp(t, 5),
            channels: ch_map,
            eyes: eyes_out,
        });
    }

    // Optional Phase-0 unified facial skin-fold / eyelid-pinch audit across peak activation frames
    let mut skin_fold_passed = true;
    let mut skin_fold_max_dihedral_deg: Option<f64> = None;
    let mut skin_fold_self_contacts: usize = 0;
    if let Some(ma) = &req.mesh_audit {
        // Pick up to 6 highest-activation frames (plus midpoint) for exact BVH+Moller skin-fold check
        let mut ranked: Vec<(usize, f64)> = frames
            .iter()
            .enumerate()
            .map(|(fi, fr)| (fi, fr.channels.values().copied().sum::<f64>()))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut audit_indices: Vec<usize> = Vec::new();
        for (fi, sum_w) in ranked {
            if sum_w <= 1e-6 {
                break;
            }
            if audit_indices.iter().all(|&p| p.abs_diff(fi) >= 4) {
                audit_indices.push(fi);
            }
            if audit_indices.len() >= 6 {
                break;
            }
        }
        let mut worst_dih = 0.0f64;
        for fi in audit_indices {
            let mut posed = ma.positions.clone();
            for (ch_name, &w) in &frames[fi].channels {
                if w.abs() <= 1e-6 {
                    continue;
                }
                if let Some(deltas) = ma.channel_deltas.get(ch_name) {
                    if deltas.len() == posed.len() {
                        for (p, d) in posed.iter_mut().zip(deltas.iter()) {
                            p[0] += d[0] * w;
                            p[1] += d[1] * w;
                            p[2] += d[2] * w;
                        }
                    }
                }
            }
            let sf_req = json!({
                "op": "audit_skin_fold",
                "positions": ma.positions,
                "posed": posed,
                "triangles": ma.triangles,
            });
            let sf_res = crate::skin_fold::run_audit_skin_fold(&sf_req)?;
            if sf_res["status"].as_str() != Some("verified") {
                skin_fold_passed = false;
            }
            if let Some(dih) = sf_res["diagnostics"]["max_dihedral_delta_deg"].as_f64() {
                worst_dih = worst_dih.max(dih);
            }
            if let Some(sc) = sf_res["self_contacts"].as_u64() {
                skin_fold_self_contacts += sc as usize;
            }
        }
        skin_fold_max_dihedral_deg = Some(round_dp(worst_dih, 3));
    }

    let beat_ids: Vec<String> = req
        .beats
        .iter()
        .enumerate()
        .map(|(i, b)| b.id.clone().unwrap_or_else(|| format!("beat_{i}")))
        .collect();
    let max_recorded_saccade_deg = saccades
        .iter()
        .map(|s| s.amp_deg)
        .fold(max_saccade_amp_deg, f64::max);
    let _ = total_saccades;
    total_saccades = saccades.len();
    let blink_asymmetry_ratio = BLINK_CLOSE_S / BLINK_OPEN_S;
    let max_allowed_vor_slip = 0.25 + (1.0 - vor_gain) * EYE_MAX_YAW_DEG;
    let vor_ok = vor_gain < 0.95 || max_vor_slip_deg <= max_allowed_vor_slip;
    let passed = lip_jaw_violations == 0
        && exclusion_violations == 0
        && max_ocular_angle_deg <= EYE_MAX_YAW_DEG + 1e-3
        && vor_ok
        && blink_asymmetry_ratio < 0.65
        && skin_fold_passed;

    let payload = json!({
        "schema": FACE_PERFORM_SCHEMA,
        "status": if passed { "ok" } else { "failed" },
        "rig_id": req.rig.id,
        "beat_ids": beat_ids,
        "duration_s": round_dp(req.duration_s, 5),
        "fps": round_dp(req.fps, 3),
        "frame_count": frames.len(),
        "capabilities": {
            "has_eyes": has_eyes,
            "has_lids": req.rig.has_lids && has_eyes,
            "has_brows": req.rig.has_brows,
            "has_mouth": req.rig.has_mouth,
            "has_glints": req.rig.has_glints && has_eyes,
            "interpupillary_m": eye_pair.map(|e| round_dp(e.4, 5)),
        },
        "checks": {
            "passed": passed,
            "max_ocular_angle_deg": round_dp(max_ocular_angle_deg, 3),
            "max_vergence_deg": round_dp(max_vergence_deg, 3),
            "max_vor_slip_deg": round_dp(max_vor_slip_deg, 4),
            "blink_count": scheduled_blinks.len(),
            "saccade_count": total_saccades,
            "max_saccade_amp_deg": round_dp(max_recorded_saccade_deg, 3),
            "blink_asymmetry_ratio": round_dp(blink_asymmetry_ratio, 4),
            "lip_jaw_penetration_violations": lip_jaw_violations,
            "mutual_exclusion_violations": exclusion_violations,
            "max_muscle_velocity_per_s": round_dp(max_channel_vel, 3),
            "skin_fold_passed": skin_fold_passed,
            "skin_fold_max_dihedral_deg": skin_fold_max_dihedral_deg,
            "skin_fold_self_contacts": skin_fold_self_contacts,
            "min_pupil_mm": if min_pupil_mm.is_finite() { Some(round_dp(min_pupil_mm, 3)) } else { None },
            "max_pupil_mm": if max_pupil_mm > 0.0 { Some(round_dp(max_pupil_mm, 3)) } else { None },
        },
        "frames": frames,
    });
    let digest = sha256_canonical(&payload);
    let mut out = payload;
    out["digest"] = json!(digest);
    let _ = PI;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standard_human_rig() -> Value {
        json!({
            "id": "human_head_01",
            "left_eye": { "center_local_m": [-0.032, 0.04, 0.085], "radius_m": 0.012 },
            "right_eye": { "center_local_m": [0.032, 0.04, 0.085], "radius_m": 0.012 },
            "has_lids": true,
            "has_brows": true,
            "has_mouth": true,
            "has_glints": true
        })
    }

    #[test]
    fn binocular_vergence_vor_saccade_blink_and_lid_pitch_follow_behave_physiologically() {
        // Head rotates smoothly +20 deg yaw over 1.2 s while eyes fixate a near object at z=0.405 m (0.32m in front of eyes)
        // then saccade >= 35 deg right & down at t=1.2 s!
        let mut head_poses = Vec::new();
        for i in 0..=24 {
            let t = i as f64 * 0.1;
            let yaw = if t <= 1.2 { (20.0 * (t / 1.2)).to_radians() } else { 20.0f64.to_radians() };
            let q = DQuat::from_rotation_y(yaw);
            head_poses.push(json!({
                "time_s": t,
                "position_m": [0.0, 1.65, 0.0],
                "rotation_xyzw": [q.x, q.y, q.z, q.w],
            }));
        }

        let req = json!({
            "op": "face_perform",
            "duration_s": 2.4,
            "fps": 60.0,
            "seed": 77,
            "rig": standard_human_rig(),
            "head_poses": head_poses,
            "style": {
                "blink_rate_per_min": 0.0, // isolate saccade-triggered blink!
                "vor_gain": 1.0,
                "micro_saccades": false,
                "saccade_blinks": true,
                "lid_pitch_follow": 0.75
            },
            "beats": [
                {
                    "id": "near_fixation",
                    "start_s": 0.0,
                    "end_s": 1.2,
                    "emotion": "warm_smile",
                    "intensity": 0.9,
                    "gaze_world_m": [0.0, 1.69, 0.405]
                },
                {
                    "id": "far_down_right_saccade",
                    "start_s": 1.2,
                    "end_s": 2.4,
                    "emotion": "focused",
                    "intensity": 0.8,
                    "gaze_world_m": [0.85, 1.25, 0.65]
                }
            ]
        });

        let res = run_face_perform(&req).expect("face_perform should succeed");
        assert_eq!(res["status"], "ok", "checks={}", res["checks"]);
        assert_eq!(res["checks"]["passed"], true);

        // 1. Exact binocular near convergence at t=0: IPD=0.064m, dist=0.32m => 2*atan(0.032/0.32) = 11.42 deg!
        let f0 = &res["frames"][0];
        let verg0 = f0["eyes"]["vergence_deg"].as_f64().unwrap();
        assert!(
            (verg0 - 11.421).abs() < 0.15,
            "expected ~11.42 deg near binocular vergence, got {verg0}"
        );
        // Left eye looks inward (+yaw), right eye looks inward (-yaw)
        assert!(f0["eyes"]["left_yaw_deg"].as_f64().unwrap() > 5.0);
        assert!(f0["eyes"]["right_yaw_deg"].as_f64().unwrap() < -5.0);

        // 2. VOR stabilization during 20-deg head turn: world gaze slip must remain < 0.15 deg!
        let vor_slip = res["checks"]["max_vor_slip_deg"].as_f64().unwrap();
        assert!(vor_slip < 0.15, "VOR gaze slip too high: {vor_slip} deg");

        // 3. Large saccade at t=1.2s triggers a masking blink & Bahill main-sequence flight!
        assert!(res["checks"]["saccade_count"].as_u64().unwrap() >= 1);
        assert!(
            res["checks"]["blink_count"].as_u64().unwrap() >= 1,
            "large >=22 deg saccade must trigger coordinated blink"
        );
        assert!(res["checks"]["blink_asymmetry_ratio"].as_f64().unwrap() < 0.50);

        // 4. Eyelid-follows-pitch: looking down at t=2.0s lowers upper eyelid & hides glint during blink!
        let f_down = &res["frames"][120]; // t = 2.0s
        assert!(f_down["eyes"]["left_pitch_deg"].as_f64().unwrap() < -15.0);
        assert!(
            f_down["channels"]["eyeBlinkLeft"].as_f64().unwrap_or(0.0) > 0.15,
            "looking downward must lower upper eyelid naturally"
        );
        // Verify glint occludes during peak saccade blink around t ~ 1.25s
        let min_glint = res["frames"]
            .as_array()
            .unwrap()
            .iter()
            .map(|fr| fr["eyes"]["left_glint_visibility"].as_f64().unwrap())
            .fold(1.0f64, f64::min);
        assert!(min_glint < 0.1, "corneal glint must occlude during full blink closure (got {min_glint})");

        // 5. Duchenne smile coupling at t=0.6s: warm_smile raises cheekSquint + eyeSquint!
        let f_smile = &res["frames"][36];
        assert!(f_smile["channels"]["mouthSmileLeft"].as_f64().unwrap_or(0.0) > 0.45);
        assert!(f_smile["channels"]["cheekSquintLeft"].as_f64().unwrap_or(0.0) > 0.30);
    }

    #[test]
    fn viseme_coarticulation_superposes_with_smile_without_lip_penetration_and_absent_landmarks_fail_closed() {
        // Speech ("b-oo-m": PP -> ou -> PP) while smiling!
        let req = json!({
            "op": "face_perform",
            "duration_s": 0.9,
            "fps": 60.0,
            "rig": standard_human_rig(),
            "style": { "blink_rate_per_min": 0.0, "micro_saccades": false },
            "beats": [
                { "start_s": 0.0, "end_s": 0.9, "emotion": "warm_smile", "intensity": 0.7, "symmetric": true }
            ],
            "visemes": [
                { "viseme": "PP", "start_s": 0.10, "end_s": 0.24, "strength": 1.0 },
                { "viseme": "ou", "start_s": 0.24, "end_s": 0.58, "strength": 1.0 },
                { "viseme": "PP", "start_s": 0.58, "end_s": 0.74, "strength": 1.0 }
            ]
        });
        let res = run_face_perform(&req).expect("speech + smile must succeed");
        assert_eq!(res["checks"]["passed"], true);
        assert_eq!(res["checks"]["lip_jaw_penetration_violations"], 0);
        assert_eq!(res["checks"]["mutual_exclusion_violations"], 0);

        let frames = res["frames"].as_array().unwrap();
        // Bilabial PP at t=0.17s (frame 10) closes mouth & caps jawOpen
        let f_pp = &frames[10];
        assert!(f_pp["channels"]["mouthClose"].as_f64().unwrap_or(0.0) > 0.65);
        assert!(f_pp["channels"]["jawOpen"].as_f64().unwrap_or(0.0) < 0.20);
        // Anticipatory coarticulation: lip pucker from "ou" begins rising BEFORE t=0.24s (at frame 11, t=0.183s)
        let f_pre_ou = &frames[11];
        assert!(
            f_pre_ou["channels"]["mouthPucker"].as_f64().unwrap_or(0.0) > 0.12,
            "Cohen-Massaro anticipatory lip rounding expected before 'ou'"
        );
        // Peak "ou" at t=0.40s (frame 24) puckers strongly while preserving smiling character
        let f_ou = &frames[24];
        assert!(f_ou["channels"]["mouthPucker"].as_f64().unwrap_or(0.0) > 0.55);
        assert!(f_ou["channels"]["mouthSmileLeft"].as_f64().unwrap_or(0.0) > 0.35);

        // Fail-closed: absent eye landmarks MUST reject wink & gaze_world_m!
        let eyeless = json!({
            "op": "face_perform",
            "duration_s": 1.0,
            "rig": { "id": "faceless", "has_lids": false, "has_mouth": true },
            "beats": [{ "start_s": 0.0, "end_s": 1.0, "emotion": "wink_left" }]
        });
        assert!(
            run_face_perform(&eyeless)
                .unwrap_err()
                .contains("absent_eye_landmarks")
        );

        // Fail-closed: absent mouth MUST reject visemes!
        let mouthless = json!({
            "op": "face_perform",
            "duration_s": 1.0,
            "rig": { "id": "visor_head", "has_mouth": false },
            "visemes": [{ "viseme": "aa", "start_s": 0.1, "end_s": 0.4 }]
        });
        assert!(
            run_face_perform(&mouthless)
                .unwrap_err()
                .contains("absent_mouth_landmarks")
        );

        // Fail-closed: overlapping eyeballs MUST be rejected!
        let bad_eyes = json!({
            "op": "face_perform",
            "duration_s": 1.0,
            "rig": {
                "id": "bad_eyes",
                "left_eye": { "center_local_m": [-0.005, 0.0, 0.08], "radius_m": 0.015 },
                "right_eye": { "center_local_m": [0.005, 0.0, 0.08], "radius_m": 0.015 }
            }
        });
        assert!(
            run_face_perform(&bad_eyes)
                .unwrap_err()
                .contains("overlapping_eye_landmarks")
        );
    }

    #[test]
    fn physiological_blink_is_strictly_asymmetric_and_bahill_saccade_scales_with_amplitude() {
        let peak = 1.0;
        // At -40ms before peak (closing phase), lid is already > 25% closed; at +40ms after hold (opening), slower!
        let half_close = physiological_blink_envelope(peak - 0.0325, peak, 1.0);
        let at_peak = physiological_blink_envelope(peak, peak, 1.0);
        let after_100ms = physiological_blink_envelope(peak + 0.10, peak, 1.0);
        let before_100ms = physiological_blink_envelope(peak - 0.10, peak, 1.0);
        assert!((at_peak - 1.0).abs() < 1e-9);
        assert!(half_close > 0.35 && half_close < 0.75);
        assert_eq!(before_100ms, 0.0, "100ms before peak has not started closing (close=65ms)");
        assert!(after_100ms > 0.25, "100ms after peak is still reopening (hold=20ms + open=145ms)");

        let d10 = bahill_saccade_duration_s(10.0);
        let d40 = bahill_saccade_duration_s(40.0);
        assert!((d10 - 0.043).abs() < 1e-9);
        assert!((d40 - 0.109).abs() < 1e-9);
    }

    #[test]
    fn face_perform_catches_synthetic_eyelid_foldover_via_unified_skin_fold_gate() {
        // Simple 2-triangle eyelid patch: clean gentle lift passes; extreme foldover flips skin_fold_passed = false!
        let rest = vec![
            [0.0, 0.0, 0.0],
            [0.02, 0.0, 0.0],
            [0.01, 0.015, 0.0],
            [0.01, -0.015, 0.0],
        ];
        let tris = vec![[0, 1, 2], [0, 3, 1]];
        let clean_delta = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, -0.002, 0.002], [0.0, 0.0, 0.0]];
        let fold_delta = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, -0.029, 0.0005], [0.0, 0.0, 0.0]];

        let make_req = |delta: Vec<[f64; 3]>| {
            json!({
                "op": "face_perform",
                "duration_s": 0.4,
                "fps": 30.0,
                "rig": standard_human_rig(),
                "style": { "blink_rate_per_min": 0.0, "micro_saccades": false },
                "beats": [{ "start_s": 0.0, "end_s": 0.4, "emotion": "blink", "intensity": 1.0 }],
                "mesh_audit": {
                    "positions": rest,
                    "triangles": tris,
                    "channel_deltas": { "eyeBlinkLeft": delta }
                }
            })
        };

        let ok_res = run_face_perform(&make_req(clean_delta)).unwrap();
        assert_eq!(ok_res["checks"]["skin_fold_passed"], true);
        assert_eq!(ok_res["checks"]["passed"], true);

        let bad_res = run_face_perform(&make_req(fold_delta)).unwrap();
        assert_eq!(bad_res["checks"]["skin_fold_passed"], false);
        assert_eq!(bad_res["checks"]["passed"], false);
        assert_eq!(bad_res["status"], "failed");
    }

    #[test]
    fn autonomic_pupil_light_reflex_arousal_dilation_and_corneal_hydration_blink_reset() {
        let make = |lux: f64, emotion: &str| {
            json!({
                "op": "face_perform",
                "duration_s": 1.6,
                "fps": 30.0,
                "rig": standard_human_rig(),
                "style": { "blink_rate_per_min": 0.0, "micro_saccades": false, "ambient_lux": lux },
                "beats": [
                    { "start_s": 0.0, "end_s": 0.7, "emotion": emotion, "intensity": 1.0 },
                    { "start_s": 0.8, "end_s": 1.2, "emotion": "blink", "intensity": 1.0 }
                ]
            })
        };
        let bright = run_face_perform(&make(20_000.0, "neutral")).unwrap();
        let dim = run_face_perform(&make(10.0, "neutral")).unwrap();
        let startled = run_face_perform(&make(350.0, "fear")).unwrap();
        let calm = run_face_perform(&make(350.0, "neutral")).unwrap();

        let p_bright = bright["frames"][0]["eyes"]["pupil_diameter_mm"].as_f64().unwrap();
        let p_dim = dim["frames"][0]["eyes"]["pupil_diameter_mm"].as_f64().unwrap();
        assert!(p_bright < 2.8, "bright daylight should constrict pupil (<2.8mm), got {p_bright}");
        assert!(p_dim > 5.5, "dim light should dilate pupil (>5.5mm), got {p_dim}");

        let max_fear = startled["checks"]["max_pupil_mm"].as_f64().unwrap();
        let max_calm = calm["checks"]["max_pupil_mm"].as_f64().unwrap();
        assert!(max_fear > max_calm + 0.45, "sympathetic fear arousal must dilate pupil: fear={max_fear} vs calm={max_calm}");

        // Corneal hydration decays gently before blink (t ~ 0.7s) and resets cleanly to 1.0 at blink peak (t ~ 1.0s)!
        let hyd_pre = calm["frames"][21]["eyes"]["corneal_hydration"].as_f64().unwrap();
        let hyd_peak = calm["frames"][30]["eyes"]["corneal_hydration"].as_f64().unwrap();
        assert!(hyd_pre < 0.99, "hydration should decay slightly between blinks: {hyd_pre}");
        assert!((hyd_peak - 1.0).abs() < 1e-4, "full blink should refresh tear film to 1.0: {hyd_peak}");
    }
}
