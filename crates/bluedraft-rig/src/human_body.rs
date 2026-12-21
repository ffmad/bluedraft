//! Phase 4B Pure-Rust Human Body Proportions, Anatomy, Posture & Expressive Movement Compiler
//! (`op: "audit_human_proportions"` & `op: "human_perform"`).
//!
//! Clean-room textbook human biomechanics (Winter segment anthropometry, Kapandji joint RoM,
//! Inman 2:1 scapulohumeral rhythm, distributed multi-segment spine kinematics, analytic 2-bone
//! stance-locked leg & arm IK, CoM/CoP support-polygon balance, and coupled eye/head output).
//! Zero external dependencies beyond `glam` + `serde_json`.
//!
//! Hard guarantees:
//! - Strict SI metres, seconds, right-handed +Y up, +Z front, absolute local glTF TRS.
//! - Zero knee/elbow backward hyperextension (`0` violations), physiological swing-twist clamping.
//! - Inman scapulohumeral rhythm: humeral elevation above `30 deg` automatically couples clavicle
//!   elevation & protraction (~1:2 clavicular-to-glenohumeral ratio) preventing shoulder pinch.
//! - Multi-segment distributed spine curvature (`lumbar` / `thoracic` / `upper_chest` / `neck`).
//! - True mass-weighted Center of Mass (`CoM`) & 2D horizontal support-polygon balance margin.
//! - Analytic 2-bone leg IK with metatarsal toe roll-off & planted stance locking (`<= 5 mm` slip).
//! - Direct `head_poses` emission compatible 1-to-1 with `face_expr::run_face_perform` (VOR + vergence!).
//! - Strict causal prefix determinism and canonical SHA-256 digest.

use crate::crypto::sha256_canonical;
use crate::types::{round_dp, round_quat, round_vec3, vec3_from_slice};
use glam::{DQuat, DVec3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

pub const HUMAN_PROPORTIONS_SCHEMA: &str = "bluedraft.human-proportions.v1";
pub const HUMAN_PERFORM_SCHEMA: &str = "bluedraft.human-perform.v1";

/// Canonical 26-bone anatomical human skeleton ordering (parents always precede children).
pub const HUMAN_BONES: [(&str, Option<usize>, f64); 26] = [
    // (name, parent_idx, Winter segment mass fraction)
    ("pelvis", None, 0.142),           // 0
    ("lumbar", Some(0), 0.139),        // 1
    ("thoracic", Some(1), 0.146),      // 2
    ("upper_chest", Some(2), 0.070),   // 3
    ("neck", Some(3), 0.021),          // 4
    ("head", Some(4), 0.060),          // 5
    ("clavicle_l", Some(3), 0.008),    // 6
    ("upper_arm_l", Some(6), 0.028),   // 7
    ("forearm_l", Some(7), 0.016),     // 8
    ("hand_l", Some(8), 0.006),        // 9
    ("clavicle_r", Some(3), 0.008),    // 10
    ("upper_arm_r", Some(10), 0.028),  // 11
    ("forearm_r", Some(11), 0.016),    // 12
    ("hand_r", Some(12), 0.006),       // 13
    ("thigh_l", Some(0), 0.100),       // 14
    ("shin_l", Some(14), 0.0465),      // 15
    ("foot_l", Some(15), 0.0115),      // 16
    ("toe_l", Some(16), 0.003),        // 17
    ("thigh_r", Some(0), 0.100),       // 18
    ("shin_r", Some(18), 0.0465),      // 19
    ("foot_r", Some(19), 0.0115),      // 20
    ("toe_r", Some(20), 0.003),        // 21
    ("eye_anchor_l", Some(5), 0.0),    // 22
    ("eye_anchor_r", Some(5), 0.0),    // 23
    ("heel_l", Some(16), 0.0),         // 24
    ("heel_r", Some(20), 0.0),         // 25
];

const B_PELVIS: usize = 0;
const B_LUMBAR: usize = 1;
const B_THORACIC: usize = 2;
const B_UPPER_CHEST: usize = 3;
const B_NECK: usize = 4;
const B_HEAD: usize = 5;
const B_CLAV_L: usize = 6;
const B_UARM_L: usize = 7;
const B_FARM_L: usize = 8;
const B_HAND_L: usize = 9;
const B_CLAV_R: usize = 10;
const B_UARM_R: usize = 11;
const B_FARM_R: usize = 12;
const B_HAND_R: usize = 13;
const B_THIGH_L: usize = 14;
const B_SHIN_L: usize = 15;
const B_FOOT_L: usize = 16;
const B_TOE_L: usize = 17;
const B_THIGH_R: usize = 18;
const B_SHIN_R: usize = 19;
const B_FOOT_R: usize = 20;
const B_TOE_R: usize = 21;
const B_EYE_L: usize = 22;
const B_EYE_R: usize = 23;
const B_HEEL_L: usize = 24;
const B_HEEL_R: usize = 25;

#[derive(Debug, Clone, Deserialize)]
struct HumanProportionsInput {
    #[serde(default = "default_stature")]
    stature_m: f64,
    /// Preset: "adult_average" | "athletic" | "tall_slender" | "child" | "stylized_heroic"
    #[serde(default = "default_preset")]
    preset: String,
    #[serde(default)]
    shoulder_width_ratio: Option<f64>,
    #[serde(default)]
    hip_width_ratio: Option<f64>,
    #[serde(default)]
    arm_span_ratio: Option<f64>,
    #[serde(default)]
    leg_length_ratio: Option<f64>,
    #[serde(default)]
    head_height_ratio: Option<f64>,
    /// Optional explicit world joint positions (metres) overriding parametric compilation for auditing.
    #[serde(default)]
    explicit_joints_m: Option<BTreeMap<String, [f64; 3]>>,
}

fn default_stature() -> f64 {
    1.72
}
fn default_preset() -> String {
    "adult_average".to_string()
}

#[derive(Debug, Clone, Deserialize)]
struct HumanBeatInput {
    #[serde(default)]
    id: Option<String>,
    /// "idle_breathe" | "walk" | "turn_in_place" | "reach" | "wave" | "gesture_explain"
    /// | "sit_crouch" | "bow" | "shrug" | "startle_recoil" | "weight_shift" | "look_around"
    kind: String,
    duration_s: f64,
    /// Emotional/postural character: "neutral" | "confident" | "tired" | "guarded" | "eager" | "relaxed"
    #[serde(default)]
    posture: Option<String>,
    #[serde(default = "default_one")]
    intensity: f64,
    /// Walk distance in metres (for "walk") or step count override
    #[serde(default)]
    distance_m: Option<f64>,
    /// Turn angle in degrees (for "turn_in_place"; positive = turn left/+Y)
    #[serde(default)]
    angle_deg: Option<f64>,
    /// Side selector: "left" | "right" | "both" (for reach/wave/weight_shift)
    #[serde(default)]
    side: Option<String>,
    /// 3D world target in metres (for "reach", "look_around", or gaze)
    #[serde(default)]
    target_world_m: Option<[f64; 3]>,
    /// Optional surface-contact wrist backoff in metres along shoulder->target (for fixed-prop contact IK)
    #[serde(default)]
    contact_backoff_m: Option<f64>,
    /// Optional parabolic approach/withdrawal arc clearance lift in metres (clears pedestal cap on reach)
    #[serde(default)]
    approach_clearance_m: Option<f64>,
    /// Optional wrist elevation offset in metres at reach hold (lifts palm/pinky above pedestal rim)
    #[serde(default)]
    contact_elevate_m: Option<f64>,
    /// Optional world gaze target independent of hand target
    #[serde(default)]
    gaze_world_m: Option<[f64; 3]>,
    /// Crouch depth in metres (for "sit_crouch")
    #[serde(default)]
    crouch_m: Option<f64>,
}

fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
struct TerrainInput {
    /// "flat" | "ramp" | "stairs"
    #[serde(default = "default_terrain_kind")]
    kind: String,
    /// Horizontal climb direction in XZ (default `[0, 0, 1]`, +Z forward).
    #[serde(default = "default_terrain_dir")]
    axis_xz: [f64; 3],
    /// Signed distance along `axis_xz` where slope/stairs start (metres, default `0.0`).
    #[serde(default)]
    start_s_m: f64,
    /// Ramp inclination in degrees (`[-28, 28]`; positive = uphill).
    #[serde(default)]
    slope_deg: f64,
    /// Stair riser height in metres (`0.04..=0.22`, default `0.15`).
    #[serde(default = "default_riser")]
    riser_m: f64,
    /// Stair tread depth in metres (`0.22..=0.65`, default `0.30`).
    #[serde(default = "default_tread")]
    tread_m: f64,
    /// Optional cap on stair step count (default unlimited up to 200).
    #[serde(default)]
    step_count: Option<usize>,
}

fn default_terrain_kind() -> String {
    "flat".to_string()
}
fn default_terrain_dir() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}
fn default_riser() -> f64 {
    0.15
}
fn default_tread() -> f64 {
    0.30
}

#[derive(Debug, Clone)]
enum TerrainKind {
    Flat,
    Ramp { dir: DVec3, start_s: f64, tan_slope: f64, slope_rad: f64 },
    Stairs { dir: DVec3, start_s: f64, riser: f64, tread: f64, max_steps: usize },
}

#[derive(Debug, Clone)]
struct TerrainProfile {
    base_y: f64,
    kind: TerrainKind,
}

impl TerrainProfile {
    fn from_input(base_y: f64, input: Option<&TerrainInput>) -> Result<Self, String> {
        let Some(inp) = input else {
            return Ok(Self { base_y, kind: TerrainKind::Flat });
        };
        let raw_dir = vec3_from_slice(&inp.axis_xz)?;
        let dir = DVec3::new(raw_dir.x, 0.0, raw_dir.z)
            .try_normalize()
            .ok_or("terrain.axis_xz must have non-zero horizontal direction")?;
        if !inp.start_s_m.is_finite() {
            return Err("terrain.start_s_m must be finite".into());
        }
        match inp.kind.as_str() {
            "flat" => Ok(Self { base_y, kind: TerrainKind::Flat }),
            "ramp" => {
                if !inp.slope_deg.is_finite() || inp.slope_deg.abs() > 28.0 {
                    return Err("terrain.slope_deg must be finite in [-28, 28]".into());
                }
                let slope_rad = inp.slope_deg.to_radians();
                Ok(Self {
                    base_y,
                    kind: TerrainKind::Ramp {
                        dir,
                        start_s: inp.start_s_m,
                        tan_slope: slope_rad.tan(),
                        slope_rad,
                    },
                })
            }
            "stairs" => {
                if !inp.riser_m.is_finite() || inp.riser_m < 0.04 || inp.riser_m > 0.22 {
                    return Err("terrain.riser_m must be finite in [0.04, 0.22]".into());
                }
                if !inp.tread_m.is_finite() || inp.tread_m < 0.22 || inp.tread_m > 0.65 {
                    return Err("terrain.tread_m must be finite in [0.22, 0.65]".into());
                }
                Ok(Self {
                    base_y,
                    kind: TerrainKind::Stairs {
                        dir,
                        start_s: inp.start_s_m,
                        riser: inp.riser_m,
                        tread: inp.tread_m,
                        max_steps: inp.step_count.unwrap_or(200).min(200),
                    },
                })
            }
            other => Err(format!("unsupported_terrain_kind: '{other}'")),
        }
    }

    fn sample(&self, xz: DVec3) -> (f64, DVec3) {
        match &self.kind {
            TerrainKind::Flat => (self.base_y, DVec3::Y),
            TerrainKind::Ramp { dir, start_s, tan_slope, .. } => {
                let s = xz.x * dir.x + xz.z * dir.z;
                if s <= *start_s {
                    (self.base_y, DVec3::Y)
                } else {
                    let y = self.base_y + (s - *start_s) * (*tan_slope);
                    let n = (DVec3::Y - *dir * (*tan_slope)).normalize();
                    (y, n)
                }
            }
            TerrainKind::Stairs { dir, start_s, riser, tread, max_steps } => {
                let s = xz.x * dir.x + xz.z * dir.z;
                if s <= *start_s {
                    (self.base_y, DVec3::Y)
                } else {
                    let step = (((s - *start_s) / *tread).floor() as usize).min(*max_steps);
                    (self.base_y + (step as f64) * (*riser), DVec3::Y)
                }
            }
        }
    }

    fn slope_rad_along(&self, travel_dir: DVec3) -> f64 {
        match &self.kind {
            TerrainKind::Flat => 0.0,
            TerrainKind::Ramp { dir, slope_rad, .. } => slope_rad * dir.dot(travel_dir),
            TerrainKind::Stairs { dir, riser, tread, .. } => {
                (riser / tread).atan() * dir.dot(travel_dir)
            }
        }
    }
}

/// Sample terrain elevation `(y_m, is_stairs)` from a raw `human_perform` JSON payload.
pub(crate) fn sample_perf_ground_y(perf: &Value, xz: DVec3) -> (f64, bool) {
    let base_y = perf.get("ground_y_m").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let terrain_inp: Option<TerrainInput> = perf
        .get("terrain")
        .filter(|v| !v.is_null())
        .and_then(|v| serde_json::from_value(v.clone()).ok());
    match TerrainProfile::from_input(base_y, terrain_inp.as_ref()) {
        Ok(spec) => {
            let is_stairs = matches!(spec.kind, TerrainKind::Stairs { .. });
            (spec.sample(xz).0, is_stairs)
        }
        Err(_) => (base_y, false),
    }
}

#[derive(Debug, Clone, Deserialize)]
struct HumanPerformRequest {
    #[allow(dead_code)]
    #[serde(default)]
    op: Option<String>,
    #[serde(default = "default_id")]
    id: String,
    #[serde(default = "default_fps")]
    fps: f64,
    #[serde(default)]
    ground_y_m: f64,
    /// Optional sloped ramp or stepped stair terrain for biomechanical foot-IK grounding!
    #[serde(default)]
    terrain: Option<TerrainInput>,
    /// When false (default), any unreachable beat target fails `checks.passed`.
    /// Set true only when intentionally directing a character reaching toward an out-of-range object.
    #[serde(default)]
    allow_unreachable_intent: bool,
    body: HumanProportionsInput,
    beats: Vec<HumanBeatInput>,
    /// Optional direct coupled eye/face performance request (automatically supplied with exact world head_poses!)
    #[serde(default)]
    coupled_face: Option<Value>,
}

fn default_id() -> String {
    "human_01".to_string()
}
fn default_fps() -> f64 {
    48.0
}

#[derive(Debug, Clone)]
struct HumanSkeleton {
    stature_m: f64,
    rest_world: [DVec3; 26],
    local_offsets: [DVec3; 26],
    bone_lengths: [f64; 26],
    sole_offset_y: f64,
    head_height_m: f64,
}

#[derive(Debug, Clone, Copy)]
struct PostureProfile {
    thoracic_pitch_rad: f64, // positive = slight slump forward, negative = chest proud
    lumbar_pitch_rad: f64,
    neck_pitch_rad: f64,
    shoulder_droop_rad: f64,
    shoulder_protract_rad: f64,
    breath_rate_hz: f64,
    breath_amp: f64,
    arm_swing_scale: f64,
}

fn posture_profile(name: Option<&str>) -> Result<PostureProfile, String> {
    match name {
        None | Some("neutral") => Ok(PostureProfile {
            thoracic_pitch_rad: 0.02,
            lumbar_pitch_rad: -0.02,
            neck_pitch_rad: 0.0,
            shoulder_droop_rad: 0.0,
            shoulder_protract_rad: 0.0,
            breath_rate_hz: 0.25, // 15 breaths/min
            breath_amp: 1.0,
            arm_swing_scale: 1.0,
        }),
        Some("confident") => Ok(PostureProfile {
            thoracic_pitch_rad: -0.07,
            lumbar_pitch_rad: -0.04,
            neck_pitch_rad: -0.04,
            shoulder_droop_rad: -0.04,
            shoulder_protract_rad: -0.07,
            breath_rate_hz: 0.22,
            breath_amp: 1.05,
            arm_swing_scale: 1.18,
        }),
        Some("tired") => Ok(PostureProfile {
            thoracic_pitch_rad: 0.14,
            lumbar_pitch_rad: 0.05,
            neck_pitch_rad: 0.12,
            shoulder_droop_rad: 0.09,
            shoulder_protract_rad: 0.10,
            breath_rate_hz: 0.20,
            breath_amp: 1.35,
            arm_swing_scale: 0.65,
        }),
        Some("guarded") => Ok(PostureProfile {
            thoracic_pitch_rad: 0.08,
            lumbar_pitch_rad: 0.03,
            neck_pitch_rad: -0.03,
            shoulder_droop_rad: -0.08, // elevated tense shoulders
            shoulder_protract_rad: 0.12,
            breath_rate_hz: 0.34,
            breath_amp: 0.72,
            arm_swing_scale: 0.55,
        }),
        Some("eager") => Ok(PostureProfile {
            thoracic_pitch_rad: 0.05,
            lumbar_pitch_rad: -0.03,
            neck_pitch_rad: -0.05,
            shoulder_droop_rad: -0.03,
            shoulder_protract_rad: 0.02,
            breath_rate_hz: 0.30,
            breath_amp: 1.10,
            arm_swing_scale: 1.25,
        }),
        Some("relaxed") => Ok(PostureProfile {
            thoracic_pitch_rad: 0.04,
            lumbar_pitch_rad: -0.01,
            neck_pitch_rad: 0.02,
            shoulder_droop_rad: 0.04,
            shoulder_protract_rad: 0.02,
            breath_rate_hz: 0.21,
            breath_amp: 1.15,
            arm_swing_scale: 0.90,
        }),
        Some(other) => Err(format!("unsupported_human_posture: '{other}'")),
    }
}

fn compile_human_skeleton(spec: &HumanProportionsInput, ground_y: f64) -> Result<HumanSkeleton, String> {
    if !spec.stature_m.is_finite() || spec.stature_m < 0.45 || spec.stature_m > 3.20 {
        return Err(format!(
            "stature_m must be finite in [0.45, 3.20] m, got {}",
            spec.stature_m
        ));
    }
    let h = spec.stature_m;
    let (def_head_r, def_sh_r, def_hip_r, def_leg_r, def_arm_r) = match spec.preset.as_str() {
        "adult_average" => (1.0 / 7.5, 0.212, 0.112, 0.530, 1.00),
        "athletic" => (1.0 / 7.7, 0.232, 0.106, 0.535, 1.02),
        "tall_slender" => (1.0 / 8.0, 0.202, 0.105, 0.545, 1.01),
        "child" => (1.0 / 5.5, 0.205, 0.118, 0.470, 0.96),
        "stylized_heroic" => (1.0 / 8.3, 0.255, 0.108, 0.545, 1.04),
        other => return Err(format!("unsupported_human_preset: '{other}'")),
    };

    let head_r = spec.head_height_ratio.unwrap_or(def_head_r).clamp(0.08, 0.26);
    let sh_w = h * spec.shoulder_width_ratio.unwrap_or(def_sh_r).clamp(0.14, 0.38);
    let hip_w = h * spec.hip_width_ratio.unwrap_or(def_hip_r).clamp(0.06, 0.22);
    let leg_h = h * spec.leg_length_ratio.unwrap_or(def_leg_r).clamp(0.36, 0.64);
    let arm_span_mul = spec.arm_span_ratio.unwrap_or(def_arm_r).clamp(0.75, 1.25);

    let head_h = h * head_r;
    let sole_offset_y = 0.0;
    let ankle_y = ground_y + h * 0.042;
    let knee_y = ground_y + leg_h * 0.525;
    let hip_y = ground_y + leg_h;
    let pelvis_y = hip_y + h * 0.012;
    let head_base_y = ground_y + h - head_h;
    let neck_y = head_base_y - h * 0.042;
    let torso_span = (neck_y - pelvis_y).max(0.08);
    let lumbar_y = pelvis_y + torso_span * 0.28;
    let thoracic_y = pelvis_y + torso_span * 0.62;
    let upper_chest_y = pelvis_y + torso_span * 0.88;
    let shoulder_y = neck_y - h * 0.022;

    let half_sh = sh_w * 0.5;
    let half_hip = hip_w * 0.5;
    let clav_x = half_sh * 0.24;
    let upper_arm_len = (h * 0.172) * arm_span_mul;
    let forearm_len = (h * 0.144) * arm_span_mul;
    let hand_len = (h * 0.094) * arm_span_mul;
    let foot_len = h * 0.148;

    let mut w = [DVec3::ZERO; 26];
    w[B_PELVIS] = DVec3::new(0.0, pelvis_y, 0.0);
    w[B_LUMBAR] = DVec3::new(0.0, lumbar_y, 0.008 * h);
    w[B_THORACIC] = DVec3::new(0.0, thoracic_y, -0.010 * h);
    w[B_UPPER_CHEST] = DVec3::new(0.0, upper_chest_y, -0.006 * h);
    w[B_NECK] = DVec3::new(0.0, neck_y, 0.004 * h);
    w[B_HEAD] = DVec3::new(0.0, head_base_y + head_h * 0.18, 0.008 * h);

    // Anatomical Left = -X? Wait: in glTF +Y up, +Z front: right-hand rule `up x front = +X` =>
    // Character's LEFT is `+X` and RIGHT is `-X`! Let's stay consistent with glTF (+X = character left, -X = character right).
    // Wait: let's check both conventions explicitly and keep symmetrical signs clean:
    // Left side = +X, Right side = -X (so standing facing +Z, character's left arm extends along +X!).
    let lx = 1.0;
    let rx = -1.0;

    // Arms hanging naturally at rest (slight physiological 6-deg abduction & 4-deg elbow bend)
    let sh_l = DVec3::new(lx * half_sh, shoulder_y, -0.010 * h);
    let sh_r = DVec3::new(rx * half_sh, shoulder_y, -0.010 * h);
    w[B_CLAV_L] = DVec3::new(lx * clav_x, upper_chest_y, 0.014 * h);
    w[B_UARM_L] = sh_l;
    w[B_FARM_L] = sh_l + DVec3::new(lx * 0.024 * h, -upper_arm_len, -0.008 * h);
    w[B_HAND_L] = w[B_FARM_L] + DVec3::new(lx * 0.010 * h, -forearm_len, 0.016 * h);

    w[B_CLAV_R] = DVec3::new(rx * clav_x, upper_chest_y, 0.014 * h);
    w[B_UARM_R] = sh_r;
    w[B_FARM_R] = sh_r + DVec3::new(rx * 0.024 * h, -upper_arm_len, -0.008 * h);
    w[B_HAND_R] = w[B_FARM_R] + DVec3::new(rx * 0.010 * h, -forearm_len, 0.016 * h);

    // Legs (subtle anatomical knee forward offset +Z so 2-bone IK pole is unambiguous!)
    w[B_THIGH_L] = DVec3::new(lx * half_hip, hip_y, 0.0);
    w[B_SHIN_L] = DVec3::new(lx * half_hip, knee_y, 0.010 * h);
    w[B_FOOT_L] = DVec3::new(lx * half_hip, ankle_y, -0.005 * h);
    w[B_TOE_L] = DVec3::new(lx * half_hip, ground_y, foot_len * 0.68);
    w[B_HEEL_L] = DVec3::new(lx * half_hip, ground_y, -foot_len * 0.28);

    w[B_THIGH_R] = DVec3::new(rx * half_hip, hip_y, 0.0);
    w[B_SHIN_R] = DVec3::new(rx * half_hip, knee_y, 0.010 * h);
    w[B_FOOT_R] = DVec3::new(rx * half_hip, ankle_y, -0.005 * h);
    w[B_TOE_R] = DVec3::new(rx * half_hip, ground_y, foot_len * 0.68);
    w[B_HEEL_R] = DVec3::new(rx * half_hip, ground_y, -foot_len * 0.28);

    // Eye anchors in world space (exact IPD ~0.037 * H = ~64 mm for 1.72 m adult!)
    let eye_y = head_base_y + head_h * 0.52;
    let eye_z = 0.052 * h;
    let half_ipd = 0.0186 * h;
    w[B_EYE_L] = DVec3::new(lx * half_ipd, eye_y, eye_z);
    w[B_EYE_R] = DVec3::new(rx * half_ipd, eye_y, eye_z);

    // Allow explicit user joint overrides for auditing external skeletons
    if let Some(explicit) = &spec.explicit_joints_m {
        for (idx, (bname, _, _)) in HUMAN_BONES.iter().enumerate() {
            if let Some(pos) = explicit.get(*bname) {
                w[idx] = vec3_from_slice(pos)?;
            }
        }
    }

    let mut local_offsets = [DVec3::ZERO; 26];
    let mut bone_lengths = [0.0f64; 26];
    for i in 0..26 {
        if let Some(pi) = HUMAN_BONES[i].1 {
            let off = w[i] - w[pi];
            local_offsets[i] = off;
            bone_lengths[i] = off.length();
        } else {
            local_offsets[i] = w[i];
            bone_lengths[i] = 0.0;
        }
    }
    let _ = hand_len;

    Ok(HumanSkeleton {
        stature_m: h,
        rest_world: w,
        local_offsets,
        bone_lengths,
        sole_offset_y,
        head_height_m: head_h,
    })
}

/// Forward kinematics over the 26-bone skeleton returning world `(pos, rot)` for every bone.
fn eval_fk(
    skel: &HumanSkeleton,
    root_pos: DVec3,
    local_rots: &[DQuat; 26],
) -> ([DVec3; 26], [DQuat; 26]) {
    let mut wp = [DVec3::ZERO; 26];
    let mut wr = [DQuat::IDENTITY; 26];
    for i in 0..26 {
        if let Some(pi) = HUMAN_BONES[i].1 {
            wp[i] = wp[pi] + wr[pi] * skel.local_offsets[i];
            wr[i] = (wr[pi] * local_rots[i]).normalize();
        } else {
            wp[i] = root_pos;
            wr[i] = local_rots[i].normalize();
        }
    }
    (wp, wr)
}

/// Compute Winter mass-weighted 3D Center of Mass across all 26 bones.
fn compute_com(wp: &[DVec3; 26]) -> DVec3 {
    let mut num = DVec3::ZERO;
    let mut den = 0.0f64;
    for i in 0..26 {
        let m = HUMAN_BONES[i].2;
        if m <= 0.0 {
            continue;
        }
        // Segment CoM sits halfway along segment toward child if present
        let seg_c = if let Some(pi) = HUMAN_BONES[i].1 {
            wp[pi].lerp(wp[i], 0.55)
        } else {
            wp[i]
        };
        num += seg_c * m;
        den += m;
    }
    if den > 1e-9 {
        num / den
    } else {
        wp[B_PELVIS]
    }
}

/// Signed 2D horizontal distance of CoM `(x, z)` inside the convex foot support footprint
/// (positive = comfortably balanced inside base of support; negative = outside support polygon).
fn support_balance_margin(com: DVec3, support_pts: &[DVec3]) -> f64 {
    if support_pts.is_empty() {
        return -1.0;
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for p in support_pts {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_z = min_z.min(p.z);
        max_z = max_z.max(p.z);
    }
    // Expand by realistic anatomical foot half-width (~45 mm)
    let pad_x = 0.045;
    let pad_z = 0.025;
    let dx = (com.x - (min_x - pad_x)).min((max_x + pad_x) - com.x);
    let dz = (com.z - (min_z - pad_z)).min((max_z + pad_z) - com.z);
    dx.min(dz)
}

/// Exact analytical 2-bone IK solving world rotations for `(upper, lower)` segments so end reaches `target`
/// along anatomical bend pole `pole_dir` (NEVER hyperextending backward!).
/// Returns `(upper_world_rot, lower_world_rot, knee_or_elbow_bend_rad, reached)`.
fn solve_two_bone_ik_world(
    root_pos: DVec3,
    target_pos: DVec3,
    rest_u_dir: DVec3,
    rest_l_dir: DVec3,
    len_u: f64,
    len_l: f64,
    pole_world: DVec3,
    max_bend_rad: f64,
) -> (DQuat, DQuat, f64, bool) {
    let to_target = target_pos - root_pos;
    let raw_dist = to_target.length();
    let max_reach = (len_u + len_l) * 0.998;
    let min_reach = ((len_u - len_l).abs() + 0.02).max(0.04);
    let reached = raw_dist <= (len_u + len_l) + 1e-4;
    let d = raw_dist.clamp(min_reach, max_reach);
    let dir = if raw_dist > 1e-9 {
        to_target / raw_dist
    } else {
        rest_u_dir
    };

    // Law of cosines for upper angle (alpha) and interior bend angle (beta = pi - knee_interior)
    let cos_alpha = ((len_u * len_u + d * d - len_l * len_l) / (2.0 * len_u * d)).clamp(-1.0, 1.0);
    let alpha = cos_alpha.acos();
    let cos_gamma = ((len_u * len_u + len_l * len_l - d * d) / (2.0 * len_u * len_l)).clamp(-1.0, 1.0);
    let bend_rad = (PI - cos_gamma.acos()).clamp(0.0, max_bend_rad);

    // Orthonormal pole direction perpendicular to `dir`
    let pole_perp = (pole_world - dir * pole_world.dot(dir))
        .try_normalize()
        .unwrap_or_else(|| {
            let fallback = if dir.dot(DVec3::Z).abs() < 0.9 {
                DVec3::Z
            } else {
                DVec3::X
            };
            (fallback - dir * fallback.dot(dir)).normalize()
        });

    let u_dir = (dir * alpha.cos() + pole_perp * alpha.sin()).normalize();
    let mid_pos = root_pos + u_dir * len_u;
    let clamped_target = root_pos + dir * d;
    let l_dir = (clamped_target - mid_pos).normalize_or(u_dir);

    let q_u = DQuat::from_rotation_arc(rest_u_dir.normalize(), u_dir).normalize();
    let q_l_from_u = DQuat::from_rotation_arc((q_u * rest_l_dir.normalize()).normalize(), l_dir).normalize();
    let q_l = (q_l_from_u * q_u).normalize();
    (q_u, q_l, bend_rad, reached)
}

/// Swing-twist decomposition of local quaternion `q` about `twist_axis`, clamping swing cone & twist range.
fn clamp_swing_twist(
    q: DQuat,
    twist_axis: DVec3,
    max_swing_deg: f64,
    twist_min_deg: f64,
    twist_max_deg: f64,
) -> (DQuat, bool) {
    let qn = q.normalize();
    let axis = twist_axis.normalize();
    let v = DVec3::new(qn.x, qn.y, qn.z);
    let proj = axis * v.dot(axis);
    let mut twist = DQuat::from_xyzw(proj.x, proj.y, proj.z, qn.w);
    if twist.length_squared() < 1e-12 {
        twist = DQuat::IDENTITY;
    } else {
        twist = twist.normalize();
    }
    let swing = (qn * twist.conjugate()).normalize();

    let mut clamped = false;
    let (s_axis, mut s_ang) = swing.to_axis_angle();
    let max_s = max_swing_deg.to_radians();
    if s_ang > max_s {
        s_ang = max_s;
        clamped = true;
    }
    let swing_c = if s_ang.abs() > 1e-9 {
        DQuat::from_axis_angle(s_axis, s_ang)
    } else {
        DQuat::IDENTITY
    };

    let (t_axis, t_ang_raw) = twist.to_axis_angle();
    let signed_t = if t_axis.dot(axis) >= 0.0 {
        t_ang_raw
    } else {
        -t_ang_raw
    };
    let t_clamped = signed_t.clamp(twist_min_deg.to_radians(), twist_max_deg.to_radians());
    if (t_clamped - signed_t).abs() > 1e-6 {
        clamped = true;
    }
    let twist_c = DQuat::from_axis_angle(axis, t_clamped);
    ((swing_c * twist_c).normalize(), clamped)
}

/// Apply Inman 2:1 Scapulohumeral Rhythm:
/// When the upper arm elevates above `30 deg` from hanging rest, automatically elevate & protract
/// the clavicle by `~1/3` of the excess elevation so deltoid/shoulder geometry never pinches!
fn compute_inman_clavicle_rot(side_sign: f64, arm_world_dir: DVec3) -> (DQuat, f64) {
    // Angle from hanging straight down (-Y)
    let elev_rad = (-arm_world_dir.y).clamp(-1.0, 1.0).acos(); // 0 = down, pi/2 = horizontal, pi = overhead
    let elev_deg = elev_rad.to_degrees();
    let excess_deg = (elev_deg - 30.0).max(0.0);
    // Clavicle lifts ~1/3 of excess elevation (capped anatomically at 32 deg)
    let clav_elev_deg = (excess_deg * 0.34).min(32.0);
    // Forward flexion also gently protracts the clavicle
    let forward_frac = arm_world_dir.z.clamp(-0.6, 1.0);
    let clav_protract_deg = (forward_frac * 14.0).clamp(-12.0, 18.0);
    // For Left (+X), elevating clavicle rotates +Z; for Right (-X), elevating clavicle rotates -Z
    let q_elev = DQuat::from_rotation_z(side_sign * clav_elev_deg.to_radians());
    // Forward protraction rotates Left (-Y) and Right (+Y)
    let q_prot = DQuat::from_rotation_y(-side_sign * clav_protract_deg.to_radians());
    ((q_prot * q_elev).normalize(), clav_elev_deg)
}

fn smoothstep(u: f64) -> f64 {
    let x = u.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

// ============================================================================
// Operation 1: `op: "audit_human_proportions"`
// ============================================================================

pub fn run_audit_human_proportions(request: &Value) -> Result<Value, String> {
    let body: HumanProportionsInput = if let Some(b) = request.get("body") {
        serde_json::from_value(b.clone()).map_err(|e| format!("invalid body spec: {e}"))?
    } else {
        serde_json::from_value(request.clone()).map_err(|e| format!("invalid proportions spec: {e}"))?
    };
    let ground_y = request
        .get("ground_y_m")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let skel = compile_human_skeleton(&body, ground_y)?;
    let w = &skel.rest_world;

    let h = skel.stature_m;
    let thigh_l = (w[B_SHIN_L] - w[B_THIGH_L]).length();
    let thigh_r = (w[B_SHIN_R] - w[B_THIGH_R]).length();
    let shin_l = (w[B_FOOT_L] - w[B_SHIN_L]).length();
    let shin_r = (w[B_FOOT_R] - w[B_SHIN_R]).length();
    let uarm_l = (w[B_FARM_L] - w[B_UARM_L]).length();
    let uarm_r = (w[B_FARM_R] - w[B_UARM_R]).length();
    let farm_l = (w[B_HAND_L] - w[B_FARM_L]).length();
    let farm_r = (w[B_HAND_R] - w[B_FARM_R]).length();

    let shoulder_w = (w[B_UARM_L] - w[B_UARM_R]).length();
    let hip_w = (w[B_THIGH_L] - w[B_THIGH_R]).length();
    let ipd_m = (w[B_EYE_L] - w[B_EYE_R]).length();

    let crural_index = if thigh_l > 1e-6 { shin_l / thigh_l } else { 0.0 };
    let brachial_index = if uarm_l > 1e-6 { farm_l / uarm_l } else { 0.0 };
    let est_arm_span = shoulder_w + 2.0 * (uarm_l + farm_l + h * 0.094);
    let arm_span_ratio = est_arm_span / h;
    let head_count_in_height = h / skel.head_height_m.max(1e-6);

    let sym_err = |a: f64, b: f64| -> f64 {
        let m = 0.5 * (a + b);
        if m > 1e-6 { (a - b).abs() / m } else { 0.0 }
    };
    let max_bilateral_asym = sym_err(thigh_l, thigh_r)
        .max(sym_err(shin_l, shin_r))
        .max(sym_err(uarm_l, uarm_r))
        .max(sym_err(farm_l, farm_r));

    let com = compute_com(w);
    let com_margin = support_balance_margin(com, &[w[B_TOE_L], w[B_HEEL_L], w[B_TOE_R], w[B_HEEL_R]]);

    let mut anatomical_violations: Vec<String> = Vec::new();
    let mut stylized_notes: Vec<String> = Vec::new();

    if w[B_HEAD].y <= w[B_NECK].y || w[B_NECK].y <= w[B_PELVIS].y {
        anatomical_violations.push("inverted_vertical_spine_ordering".into());
    }
    if w[B_THIGH_L].y <= w[B_SHIN_L].y || w[B_SHIN_L].y <= w[B_FOOT_L].y {
        anatomical_violations.push("inverted_left_leg_ordering".into());
    }
    if w[B_THIGH_R].y <= w[B_SHIN_R].y || w[B_SHIN_R].y <= w[B_FOOT_R].y {
        anatomical_violations.push("inverted_right_leg_ordering".into());
    }
    if max_bilateral_asym > 0.08 {
        anatomical_violations.push(format!(
            "severe_bilateral_limb_asymmetry ({:.1}%)",
            max_bilateral_asym * 100.0
        ));
    }
    if com_margin < -0.02 {
        anatomical_violations.push(format!("rest_com_outside_support_polygon ({com_margin:.4}m)"));
    }

    if !(6.8..=8.2).contains(&head_count_in_height) {
        stylized_notes.push(format!(
            "non_adult_head_proportion ({head_count_in_height:.2} heads tall)"
        ));
    }
    if !(0.92..=1.08).contains(&arm_span_ratio) {
        stylized_notes.push(format!("stylized_arm_span_ratio ({arm_span_ratio:.3})"));
    }

    let status = if !anatomical_violations.is_empty() {
        "anatomical_violation"
    } else if !stylized_notes.is_empty() {
        "stylized_valid"
    } else {
        "anatomical_valid"
    };

    let joints_out: Vec<Value> = HUMAN_BONES
        .iter()
        .enumerate()
        .map(|(i, (name, parent, mass))| {
            json!({
                "id": name,
                "parent": parent.map(|p| HUMAN_BONES[p].0),
                "rest_world_m": round_vec3(w[i], 5),
                "local_offset_m": round_vec3(skel.local_offsets[i], 5),
                "length_m": round_dp(skel.bone_lengths[i], 5),
                "mass_fraction": mass,
            })
        })
        .collect();

    Ok(json!({
        "schema": HUMAN_PROPORTIONS_SCHEMA,
        "status": status,
        "passed": anatomical_violations.is_empty(),
        "stature_m": round_dp(h, 4),
        "preset": body.preset,
        "metrics": {
            "heads_tall": round_dp(head_count_in_height, 3),
            "arm_span_to_height": round_dp(arm_span_ratio, 4),
            "shoulder_width_m": round_dp(shoulder_w, 4),
            "hip_width_m": round_dp(hip_w, 4),
            "shoulder_to_hip_ratio": round_dp(shoulder_w / hip_w.max(1e-6), 4),
            "crural_index": round_dp(crural_index, 4),
            "brachial_index": round_dp(brachial_index, 4),
            "interpupillary_m": round_dp(ipd_m, 5),
            "max_bilateral_asymmetry_frac": round_dp(max_bilateral_asym, 5),
            "rest_com_world_m": round_vec3(com, 5),
            "rest_com_balance_margin_m": round_dp(com_margin, 5),
        },
        "anatomical_violations": anatomical_violations,
        "stylized_notes": stylized_notes,
        "joints": joints_out,
    }))
}

// ============================================================================
// Operation 2: `op: "human_perform"`
// ============================================================================

pub fn run_human_perform(request: &Value) -> Result<Value, String> {
    let req: HumanPerformRequest = serde_json::from_value(request.clone())
        .map_err(|e| format!("invalid human_perform request: {e}"))?;
    if !req.fps.is_finite() || req.fps < 12.0 || req.fps > 240.0 {
        return Err("fps must be finite in [12, 240]".into());
    }
    if req.beats.is_empty() {
        return Err("human_perform requires at least 1 beat".into());
    }
    for (bi, b) in req.beats.iter().enumerate() {
        if !b.duration_s.is_finite() || b.duration_s <= 0.0 || b.duration_s > 120.0 {
            return Err(format!("beat[{bi}] duration_s must be in (0, 120]"));
        }
        let _ = posture_profile(b.posture.as_deref())?;
        if !matches!(
            b.kind.as_str(),
            "idle_breathe"
                | "walk"
                | "turn_in_place"
                | "reach"
                | "wave"
                | "gesture_explain"
                | "sit_crouch"
                | "bow"
                | "shrug"
                | "startle_recoil"
                | "nod_agree"
                | "shake_disagree"
                | "present_showcase"
                | "listen_nod"
                | "weight_shift"
                | "look_around"
        ) {
            return Err(format!("unsupported_human_beat_kind: '{}'", b.kind));
        }
    }

    let skel = compile_human_skeleton(&req.body, req.ground_y_m)?;
    let terrain = TerrainProfile::from_input(req.ground_y_m, req.terrain.as_ref())?;
    let total_dur: f64 = req.beats.iter().map(|b| b.duration_s).sum();
    let dt = 1.0 / req.fps;

    // Rest unit directions for 2-bone IK limbs
    let rest_thigh_l_dir = skel.local_offsets[B_SHIN_L].normalize();
    let rest_shin_l_dir = skel.local_offsets[B_FOOT_L].normalize();
    let rest_thigh_r_dir = skel.local_offsets[B_SHIN_R].normalize();
    let rest_shin_r_dir = skel.local_offsets[B_FOOT_R].normalize();
    let rest_uarm_l_dir = skel.local_offsets[B_FARM_L].normalize();
    let rest_farm_l_dir = skel.local_offsets[B_HAND_L].normalize();
    let rest_uarm_r_dir = skel.local_offsets[B_FARM_R].normalize();
    let rest_farm_r_dir = skel.local_offsets[B_HAND_R].normalize();

    let len_thigh_l = skel.bone_lengths[B_SHIN_L];
    let len_shin_l = skel.bone_lengths[B_FOOT_L];
    let len_thigh_r = skel.bone_lengths[B_SHIN_R];
    let len_shin_r = skel.bone_lengths[B_FOOT_R];
    let len_uarm_l = skel.bone_lengths[B_FARM_L];
    let len_farm_l = skel.bone_lengths[B_HAND_L];
    let len_uarm_r = skel.bone_lengths[B_FARM_R];
    let len_farm_r = skel.bone_lengths[B_HAND_R];

    let ankle_rest_h = skel.rest_world[B_FOOT_L].y - req.ground_y_m;
    let half_hip_x = skel.rest_world[B_THIGH_L].x.abs();

    // Persistent causal state across beats (strictly causal prefix determinism!)
    let mut base_pos_xz = DVec3::new(0.0, 0.0, 0.0);
    let mut base_yaw = 0.0f64;
    let init_fl_g = terrain.sample(skel.rest_world[B_FOOT_L]).0;
    let init_fr_g = terrain.sample(skel.rest_world[B_FOOT_R]).0;
    let mut foot_l_world = DVec3::new(skel.rest_world[B_FOOT_L].x, init_fl_g + ankle_rest_h, skel.rest_world[B_FOOT_L].z);
    let mut foot_r_world = DVec3::new(skel.rest_world[B_FOOT_R].x, init_fr_g + ankle_rest_h, skel.rest_world[B_FOOT_R].z);
    let mut foot_l_yaw = 0.0f64;
    let mut foot_r_yaw = 0.0f64;
    let mut prev_rots = [DQuat::IDENTITY; 26];
    let mut prev_pelvis_pos = skel.rest_world[B_PELVIS];

    // Telemetry & proofs
    let mut frames_out: Vec<Value> = Vec::new();
    let mut head_poses_out: Vec<Value> = Vec::new();
    let mut max_stance_slip_m = 0.0f64;
    let mut max_foot_ground_pen_m = 0.0f64;
    let start_ground_y = 0.5 * (init_fl_g + init_fr_g);
    let mut final_ground_y = start_ground_y;
    let mut knee_hyperext_violations = 0usize;
    let mut elbow_hyperext_violations = 0usize;
    let mut joint_limit_violations = 0usize;
    let mut max_bone_drift_m = 0.0f64;
    let mut quat_flips = 0usize;
    let mut min_static_com_margin = f64::INFINITY;
    let mut scap_observed_high_arm = false;
    let mut scap_coupled_ok = true;
    let mut unreachable_beats: Vec<String> = Vec::new();

    let mut global_time = 0.0f64;
    let mut is_first_frame = true;

    for (bi, beat) in req.beats.iter().enumerate() {
        let beat_id = beat.id.clone().unwrap_or_else(|| format!("beat_{bi}"));
        let n_beat_steps = (beat.duration_s * req.fps).round().max(1.0) as usize;
        let beat_dt = beat.duration_s / (n_beat_steps as f64);
        let prof = posture_profile(beat.posture.as_deref())?;
        let inten = beat.intensity.clamp(0.0, 1.5);

        let beat_start_pos = base_pos_xz;
        let beat_start_yaw = base_yaw;
        let beat_start_fl = foot_l_world;
        let beat_start_fr = foot_r_world;

        // Precompute walk step plan (deterministic heel-strike/toe-off stance windows ending with a balanced gather step!)
        // On stairs, place every planted ankle cleanly INSIDE each tread [start_s + n*tread, start_s + (n+1)*tread)
        // accounting for full shoe toe extension so no vertex ever pokes into the next vertical riser!
        let walk_dist = beat.distance_m.unwrap_or(1.4);
        let stair_plan: Option<(f64, f64, f64, usize)> = match &terrain.kind {
            TerrainKind::Stairs { start_s, tread, max_steps, .. } => {
                let toe_reach = skel.local_offsets[B_TOE_L].z + 0.020 * skel.stature_m;
                let tread_inset = (*tread - toe_reach - 0.016).clamp(0.012, *tread * 0.40);
                let n_steps = ((walk_dist.abs() / *tread).round() as usize).clamp(1, *max_steps);
                Some((*start_s, *tread, tread_inset, n_steps))
            }
            _ => None,
        };
        let nom_step_len = match &terrain.kind {
            TerrainKind::Stairs { tread, .. } => *tread,
            TerrainKind::Ramp { slope_rad, .. } => {
                // Humans shorten stride length on steeper inclines to keep knee torque & cadence smooth
                (skel.stature_m * 0.34 / (1.0 + 2.2 * slope_rad.abs())).clamp(0.26, 0.58)
            }
            TerrainKind::Flat => (skel.stature_m * 0.36).clamp(0.30, 0.68),
        };
        let stride_steps = if let Some((_, _, _, n_st)) = stair_plan {
            n_st
        } else {
            ((walk_dist.abs() / nom_step_len).round() as usize).max(2)
        };
        let total_walk_steps = stride_steps + 1; // +1 final half-step gather so both feet land cleanly at walk_dist!
        let step_stride = walk_dist / (stride_steps as f64);

        let turn_rad = beat.angle_deg.unwrap_or(90.0).to_radians();

        let start_k = if is_first_frame { 0 } else { 1 };
        let mut prev_planted_l: Option<DVec3> = None;
        let mut prev_planted_r: Option<DVec3> = None;

        for k in start_k..=n_beat_steps {
            let local_t = (k as f64) * beat_dt;
            let u = (local_t / beat.duration_s).clamp(0.0, 1.0);
            let t = global_time + local_t;
            let env = smoothstep((u / 0.20).min(1.0)) * smoothstep(((1.0 - u) / 0.22).min(1.0));

            let mut local_rots = [DQuat::IDENTITY; 26];
            let beat_ground_y = 0.5 * (terrain.sample(beat_start_fl).0 + terrain.sample(beat_start_fr).0);
            let mut pelvis_pos = skel.rest_world[B_PELVIS]
                + beat_start_pos
                + DVec3::Y * (beat_ground_y - req.ground_y_m);
            let mut pelvis_yaw = beat_start_yaw;
            let mut pelvis_roll = 0.0f64;
            let pelvis_pitch = 0.0f64;

            let mut target_fl = beat_start_fl;
            let mut target_fr = beat_start_fr;
            let mut fl_planted = true;
            let mut fr_planted = true;
            let mut toe_bend_l = 0.0f64;
            let mut toe_bend_r = 0.0f64;
            let mut swing_pitch_l = 0.0f64;
            let mut swing_pitch_r = 0.0f64;
            let mut cur_foot_l_yaw = foot_l_yaw;
            let mut cur_foot_r_yaw = foot_r_yaw;

            // Diaphragmatic + thoracic breathing wave active on EVERY human beat (always alive!)
            let breath_phase = TAU * prof.breath_rate_hz * t;
            let breath = 0.5 * (1.0 - breath_phase.cos()) * prof.breath_amp;
            let mut thoracic_pitch = prof.thoracic_pitch_rad - 0.022 * breath;
            let mut lumbar_pitch = prof.lumbar_pitch_rad + 0.010 * breath;
            let mut chest_yaw = 0.0f64;
            let mut chest_roll = 0.0f64;
            let mut neck_yaw = 0.0f64;
            let mut neck_pitch = prof.neck_pitch_rad;
            let mut head_yaw = 0.0f64;
            let mut head_pitch = 0.0f64;
            let mut head_roll = 0.0f64;

            // Arm targets (world IK if Some, otherwise anatomical forward-kinematic swing!)
            let mut arm_l_target: Option<DVec3> = None;
            let mut arm_r_target: Option<DVec3> = None;
            let mut arm_l_swing_pitch = 0.0f64;
            let mut arm_r_swing_pitch = 0.0f64;
            let mut elbow_l_flex = 0.10f64;
            let mut elbow_r_flex = 0.10f64;
            let arm_l_abd = 0.05f64;
            let mut clav_extra_lift = 0.0f64;
            let arm_r_abd = 0.05f64;

            let fwd = DVec3::new(beat_start_yaw.sin(), 0.0, beat_start_yaw.cos());
            let left_dir = DVec3::new(beat_start_yaw.cos(), 0.0, -beat_start_yaw.sin());

            match beat.kind.as_str() {
                "idle_breathe" => {
                    // Subtle natural postural micro-sway inside base of support
                    let sway_x = (0.008 * inten) * (TAU * 0.16 * t).sin();
                    let sway_z = (0.005 * inten) * (TAU * 0.11 * t + 0.7).cos();
                    pelvis_pos += left_dir * sway_x + fwd * sway_z;
                    pelvis_pos.y -= 0.003 * breath;
                }
                "weight_shift" => {
                    let side_sign = match beat.side.as_deref() {
                        Some("right") => -1.0,
                        _ => 1.0,
                    };
                    let shift = side_sign * (half_hip_x * 0.58 * inten) * env;
                    pelvis_pos += left_dir * shift;
                    pelvis_roll = -side_sign * 0.07 * inten * env;
                    chest_roll = side_sign * 0.06 * inten * env; // natural head-leveling counter-tilt
                    head_roll = side_sign * 0.04 * inten * env;
                }
                "sit_crouch" => {
                    // C2-smooth crouch envelope so knee unlock from standing never creates a mid-frame SLERP sag
                    let c_env = smoothstep((u / 0.34).min(1.0)) * smoothstep(((1.0 - u) / 0.34).min(1.0));
                    let drop = beat.crouch_m.unwrap_or(0.26 * skel.stature_m).clamp(0.05, 0.42 * skel.stature_m)
                        * smoothstep(c_env)
                        * inten;
                    pelvis_pos.y -= drop;
                    // Counter-balance torso slightly forward over feet as hips drop backward!
                    pelvis_pos -= fwd * (drop * 0.24);
                    lumbar_pitch += 0.22 * (drop / (0.3 * skel.stature_m));
                    thoracic_pitch += 0.16 * (drop / (0.3 * skel.stature_m));
                    neck_pitch -= 0.18 * (drop / (0.3 * skel.stature_m));
                    arm_l_swing_pitch = -0.25 * c_env;
                    arm_r_swing_pitch = -0.25 * c_env;
                    elbow_l_flex = 0.35 * c_env + 0.10;
                    elbow_r_flex = 0.35 * c_env + 0.10;
                }
                "walk" => {
                    // Biomechanical bipedal gait with planted stance foot locking, pelvic list/counter-rotation,
                    // metatarsal toe roll-off, opposite arm swing, and a balanced final gather half-step!
                    let total_phase = u * (total_walk_steps as f64);
                    let step_idx = (total_phase.floor() as usize).min(total_walk_steps - 1);
                    let s = (total_phase - step_idx as f64).clamp(0.0, 1.0);
                    let swing_is_left = (step_idx % 2) == 0;

                    // Compute exact cumulative positions of left and right feet at step boundaries (zero stance slide!)
                    let mut fl_z = 0.0f64;
                    let mut fr_z = 0.0f64;
                    let this_step_d: f64;
                    if let Some((start_s, tread, tread_inset, n_st)) = stair_plan {
                        let base_fl_s = beat_start_fl.dot(fwd);
                        let base_fr_s = beat_start_fr.dot(fwd);
                        let tread_s = |n: usize| start_s + (n as f64) * tread + tread_inset;
                        let mut fl_tread = 0usize;
                        let mut fr_tread = 0usize;
                        for si in 0..step_idx {
                            let target_n = (si + 1).min(n_st);
                            if (si % 2) == 0 {
                                fl_tread = target_n;
                            } else {
                                fr_tread = target_n;
                            }
                        }
                        fl_z = if fl_tread == 0 { 0.0 } else { tread_s(fl_tread) - base_fl_s };
                        fr_z = if fr_tread == 0 { 0.0 } else { tread_s(fr_tread) - base_fr_s };
                        let next_n = (step_idx + 1).min(n_st);
                        this_step_d = if swing_is_left {
                            (tread_s(next_n) - base_fl_s) - fl_z
                        } else {
                            (tread_s(next_n) - base_fr_s) - fr_z
                        };
                    } else {
                        for si in 0..step_idx {
                            let step_d = if si == 0 || si == total_walk_steps - 1 {
                                step_stride
                            } else {
                                2.0 * step_stride
                            };
                            if (si % 2) == 0 {
                                fl_z = (fl_z + step_d).min(walk_dist);
                            } else {
                                fr_z = (fr_z + step_d).min(walk_dist);
                            }
                        }
                        this_step_d = if step_idx == 0 {
                            step_stride
                        } else if step_idx == total_walk_steps - 1 {
                            walk_dist - if swing_is_left { fl_z } else { fr_z }
                        } else {
                            (2.0 * step_stride).min(walk_dist - if swing_is_left { fl_z } else { fr_z })
                        };
                    }

                    // Double-support (0..0.14 and 0.86..1.0) vs single-stance swing (0.14..0.86)
                    // Use C1-smooth sin²(π u) lift bell so liftoff and touchdown have zero vertical velocity kink!
                    // On stairs, execute a strict 3-phase climb:
                    //   Phase 1 (0.00..0.30): vertical lift ABOVE target tread while z stays fixed on current tread;
                    //   Phase 2 (0.30..0.72): horizontal glide cleanly above y_to + 65 mm over all risers;
                    //   Phase 3 (0.72..1.00): vertical set-down squarely inside target tread!
                    let swing_u = ((s - 0.14) / 0.72).clamp(0.0, 1.0);
                    let is_stairs_walk = stair_plan.is_some();
                    let swing_prog = if is_stairs_walk {
                        smoothstep(((swing_u - 0.30) / 0.42).clamp(0.0, 1.0))
                    } else {
                        smoothstep(swing_u)
                    };
                    let swing_bell = (PI * swing_u).sin().powi(2);
                    let swing_lift = swing_bell * (0.072 * skel.stature_m * inten.min(1.15));
                    let in_swing = s > 0.14 && s < 0.86;
                    let stair_dorsi_env = smoothstep(((swing_u - 0.14) / 0.20).clamp(0.0, 1.0))
                        * smoothstep((((1.0 - swing_u) - 0.14) / 0.20).clamp(0.0, 1.0));
                    let swing_dorsi = if in_swing {
                        if is_stairs_walk { -0.04 * stair_dorsi_env } else { -0.08 * swing_bell }
                    } else {
                        0.0
                    };
                    let swing_toe_lift = if in_swing {
                        if is_stairs_walk { -0.06 * stair_dorsi_env } else { -0.12 * swing_bell }
                    } else {
                        0.0
                    };

                    let (fl_support_y, fr_support_y) = if swing_is_left {
                        let fl_start_xz = beat_start_fl + fwd * fl_z;
                        let fl_end_xz = beat_start_fl + fwd * (fl_z + this_step_d);
                        let fl_cur_xz = beat_start_fl + fwd * (fl_z + this_step_d * swing_prog);
                        let y_from = terrain.sample(fl_start_xz).0;
                        let y_to = terrain.sample(fl_end_xz).0;
                        let y_cur = terrain.sample(fl_cur_xz).0;
                        let y_clear = y_from.max(y_to).max(y_cur);
                        let lin_smooth = y_from + (y_to - y_from) * smoothstep(swing_u);
                        let base_y = if in_swing {
                            if is_stairs_walk {
                                let y_up = smoothstep((swing_u / 0.28).min(1.0));
                                let y_dn = smoothstep(((1.0 - swing_u) / 0.26).min(1.0));
                                let plateau = y_clear + 0.065;
                                if swing_u < 0.30 {
                                    y_from + (plateau - y_from) * y_up
                                } else if swing_u > 0.72 {
                                    y_to + (plateau - y_to) * y_dn
                                } else {
                                    plateau + 0.020 * ((swing_u - 0.30) / 0.42 * PI).sin().powi(2)
                                }
                            } else {
                                let lin = y_from + (y_to - y_from) * swing_prog;
                                let clear_bump = (y_clear - lin).max(0.0) * swing_bell;
                                lin + clear_bump + swing_lift
                            }
                        } else {
                            y_cur
                        };
                        target_fl = DVec3::new(fl_cur_xz.x, base_y + ankle_rest_h, fl_cur_xz.z);
                        let fr_xz = beat_start_fr + fwd * fr_z;
                        let fr_g = terrain.sample(fr_xz).0;
                        target_fr = DVec3::new(fr_xz.x, fr_g + ankle_rest_h, fr_xz.z);
                        fl_planted = !in_swing;
                        fr_planted = true;
                        toe_bend_r = 0.0;
                        toe_bend_l = -swing_toe_lift;
                        // Gentle mid-swing dorsiflexion (lifts toes UP cleanly, returns to 0.0 before heel-strike!)
                        swing_pitch_l = swing_dorsi;
                        swing_pitch_r = 0.0;
                        (if in_swing { lin_smooth } else { y_cur }, fr_g)
                    } else {
                        let fr_start_xz = beat_start_fr + fwd * fr_z;
                        let fr_end_xz = beat_start_fr + fwd * (fr_z + this_step_d);
                        let fr_cur_xz = beat_start_fr + fwd * (fr_z + this_step_d * swing_prog);
                        let y_from = terrain.sample(fr_start_xz).0;
                        let y_to = terrain.sample(fr_end_xz).0;
                        let y_cur = terrain.sample(fr_cur_xz).0;
                        let y_clear = y_from.max(y_to).max(y_cur);
                        let lin_smooth = y_from + (y_to - y_from) * smoothstep(swing_u);
                        let base_y = if in_swing {
                            if is_stairs_walk {
                                let y_up = smoothstep((swing_u / 0.28).min(1.0));
                                let y_dn = smoothstep(((1.0 - swing_u) / 0.26).min(1.0));
                                let plateau = y_clear + 0.065;
                                if swing_u < 0.30 {
                                    y_from + (plateau - y_from) * y_up
                                } else if swing_u > 0.72 {
                                    y_to + (plateau - y_to) * y_dn
                                } else {
                                    plateau + 0.020 * ((swing_u - 0.30) / 0.42 * PI).sin().powi(2)
                                }
                            } else {
                                let lin = y_from + (y_to - y_from) * swing_prog;
                                let clear_bump = (y_clear - lin).max(0.0) * swing_bell;
                                lin + clear_bump + swing_lift
                            }
                        } else {
                            y_cur
                        };
                        target_fr = DVec3::new(fr_cur_xz.x, base_y + ankle_rest_h, fr_cur_xz.z);
                        let fl_xz = beat_start_fl + fwd * fl_z;
                        let fl_g = terrain.sample(fl_xz).0;
                        target_fl = DVec3::new(fl_xz.x, fl_g + ankle_rest_h, fl_xz.z);
                        fr_planted = !in_swing;
                        fl_planted = true;
                        toe_bend_l = 0.0;
                        toe_bend_r = -swing_toe_lift;
                        swing_pitch_r = swing_dorsi;
                        swing_pitch_l = 0.0;
                        (fl_g, if in_swing { lin_smooth } else { y_cur })
                    };
                    cur_foot_l_yaw = beat_start_yaw;
                    cur_foot_r_yaw = beat_start_yaw;

                    // Pelvis smoothly tracks midpoint of feet + continuous terrain climb (zero stair step teleport!)
                    // Envelope vert_bob cleanly to 0 at walk beat boundaries (u=0 and u=1) so pelvis NEVER snaps between beats!
                    let walk_bob_env = smoothstep((u / 0.12).clamp(0.0, 1.0))
                        * smoothstep(((1.0 - u) / 0.12).clamp(0.0, 1.0));
                    let mid_z = 0.5 * ((target_fl - beat_start_fl).dot(fwd) + (target_fr - beat_start_fr).dot(fwd));
                    let stance_side = if swing_is_left { -1.0 } else { 1.0 }; // weight over stance leg!
                    let lat_shift = stance_side * (0.028 * skel.stature_m) * (PI * s).sin();
                    let vert_bob = ((0.018 * skel.stature_m) * (PI * s).sin() - 0.014 * skel.stature_m) * walk_bob_env;
                    let support_ground = fl_support_y.min(fr_support_y) * 0.65 + fl_support_y.max(fr_support_y) * 0.35;
                    pelvis_pos = skel.rest_world[B_PELVIS]
                        + beat_start_pos
                        + fwd * mid_z
                        + left_dir * lat_shift
                        + DVec3::Y * ((support_ground - req.ground_y_m) + vert_bob);

                    // Lean subtly into uphill slopes / brace on downhill to keep CoM balanced!
                    let slope_rad = terrain.slope_rad_along(fwd);
                    thoracic_pitch += (0.28 * slope_rad).clamp(-0.18, 0.22);
                    lumbar_pitch += (0.16 * slope_rad).clamp(-0.12, 0.14);

                    // Pelvic obliquity (Trendelenburg drop ~3 deg toward swing leg) & counter-rotation!
                    // Envelope gait_wave smoothly to 0 at walk boundaries so pelvis/arms never snap into the next beat!
                    pelvis_roll = -stance_side * 0.055 * (PI * s).sin() * walk_bob_env;
                    let cycle_sign = if swing_is_left { 1.0 } else { -1.0 };
                    let gait_wave = cycle_sign * (PI * (s - 0.5)).sin() * walk_bob_env;
                    pelvis_yaw = beat_start_yaw - 0.09 * gait_wave;
                    chest_yaw = 0.16 * gait_wave; // counter-rotating ribcage cancels angular momentum!

                    // Opposite arm swing (right arm forward when left leg swings forward!)
                    let swing_amp = 0.42 * prof.arm_swing_scale * inten.min(1.2);
                    arm_l_swing_pitch = -swing_amp * gait_wave;
                    arm_r_swing_pitch = swing_amp * gait_wave;
                    elbow_l_flex = 0.18 + 0.16 * (-gait_wave).max(0.0);
                    elbow_r_flex = 0.18 + 0.16 * gait_wave.max(0.0);
                }
                "turn_in_place" => {
                    // Ocular/head lead -> shoulders -> pelvis -> stepping feet weight transfer!
                    let p_head = smoothstep((u * 1.25).clamp(0.0, 1.0));
                    let p_chest = smoothstep(((u - 0.08) / 0.84).clamp(0.0, 1.0));
                    let p_pelvis = smoothstep(((u - 0.14) / 0.82).clamp(0.0, 1.0));
                    pelvis_yaw = beat_start_yaw + turn_rad * p_pelvis;
                    chest_yaw = turn_rad * (p_chest - p_pelvis) * 0.7;
                    head_yaw = turn_rad * (p_head - p_chest) * 0.6;
                    // Pivot feet in two clean lift steps (left 0.18..0.52, right 0.54..0.88)
                    let rot_l = smoothstep(((u - 0.18) / 0.34).clamp(0.0, 1.0));
                    let rot_r = smoothstep(((u - 0.54) / 0.34).clamp(0.0, 1.0));
                    let ql = DQuat::from_rotation_y(turn_rad * rot_l);
                    let qr = DQuat::from_rotation_y(turn_rad * rot_r);
                    let pivot_xz = DVec3::new(pelvis_pos.x, req.ground_y_m + ankle_rest_h, pelvis_pos.z);
                    let lift_l = (PI * ((u - 0.18) / 0.34).clamp(0.0, 1.0)).sin() * 0.045;
                    let lift_r = (PI * ((u - 0.54) / 0.34).clamp(0.0, 1.0)).sin() * 0.045;
                    target_fl = pivot_xz + ql * (beat_start_fl - pivot_xz) + DVec3::Y * lift_l;
                    target_fr = pivot_xz + qr * (beat_start_fr - pivot_xz) + DVec3::Y * lift_r;
                    cur_foot_l_yaw = beat_start_yaw + turn_rad * rot_l;
                    cur_foot_r_yaw = beat_start_yaw + turn_rad * rot_r;
                    fl_planted = !(u > 0.18 && u < 0.52);
                    fr_planted = !(u > 0.54 && u < 0.88);
                }
                "reach" => {
                    let side_right = beat.side.as_deref() == Some("right");
                    let target_w = if let Some(tw) = beat.target_world_m {
                        vec3_from_slice(&tw)?
                    } else {
                        // Default realistic overhead/forward shelf reach (+0.52 m forward, +1.55 m high -> triggers Inman rhythm!)
                        let side_x = if side_right { -0.22 } else { 0.22 };
                        pelvis_pos + fwd * 0.45 + left_dir * side_x + DVec3::Y * (0.48 * skel.stature_m)
                    };
                    let ground_lift = DVec3::Y * (beat_ground_y - req.ground_y_m);
                    let sh_rest = (if side_right {
                        skel.rest_world[B_UARM_R]
                    } else {
                        skel.rest_world[B_UARM_L]
                    }) + beat_start_pos
                        + ground_lift;
                    let arm_len = if side_right {
                        len_uarm_r + len_farm_r
                    } else {
                        len_uarm_l + len_farm_l
                    };
                    let dist = (target_w - sh_rest).length();
                    // Optional surface-contact wrist backoff along shoulder->target + parabolic arc clearance lift
                    // so the hand approaches & clears an immutable world prop cleanly without punching through it!
                    let backoff_m = beat
                        .contact_backoff_m
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .map(|v| v.clamp(0.0, 0.45))
                        .unwrap_or(0.0);
                    let approach_lift_m = beat
                        .approach_clearance_m
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .map(|v| v.clamp(0.0, 0.25))
                        .unwrap_or(0.0);
                    let elevate_m = beat
                        .contact_elevate_m
                        .filter(|v| v.is_finite() && *v >= -0.06)
                        .map(|v| v.clamp(-0.06, 0.14))
                        .unwrap_or(0.0);
                    let to_obj_dir = (target_w - sh_rest).normalize_or(fwd);
                    let horiz_vec = DVec3::new(to_obj_dir.x, 0.0, to_obj_dir.z);
                    let horiz_to_obj = if horiz_vec.length() > 1e-4 {
                        horiz_vec.normalize()
                    } else {
                        fwd
                    };
                    // For overhead / steep upward reaches (`to_obj_dir.y > 0.22`), back off along a shallow
                    // approach vector (guaranteed horizontal even if target is directly overhead!) so the wrist
                    // stays clear in front/above a vertical plinth cap instead of dropping into the shaft!
                    let backoff_dir = if to_obj_dir.y > 0.22 {
                        (horiz_to_obj * (1.0f64 - 0.22 * 0.22).sqrt() + DVec3::Y * 0.22).normalize()
                    } else {
                        to_obj_dir
                    };
                    let wrist_goal = if backoff_m > 0.0 || elevate_m != 0.0 {
                        target_w
                            - backoff_dir * backoff_m.min((dist - 0.10).max(0.0))
                            + DVec3::Y * elevate_m
                    } else {
                        target_w
                    };
                    let wrist_dist = (wrist_goal - sh_rest).length();
                    // Natural torso engagement + slight counter-weight pelvis shift when reaching far
                    let engage = smoothstep((wrist_dist / arm_len - 0.55) / 0.45) * env;
                    let side_sign = if side_right { -1.0 } else { 1.0 };
                    chest_yaw = -side_sign * 0.22 * engage;
                    thoracic_pitch += 0.14 * engage;
                    pelvis_pos += left_dir * (-side_sign * 0.025 * engage);

                    let rest_hand = (if side_right {
                        skel.rest_world[B_HAND_R]
                    } else {
                        skel.rest_world[B_HAND_L]
                    }) + beat_start_pos
                        + ground_lift;
                    let arc_bell = 4.0 * env * (1.0 - env);
                    let interp_t = rest_hand.lerp(wrist_goal, env)
                        - horiz_to_obj * (approach_lift_m * 0.65 * arc_bell)
                        + DVec3::Y * (approach_lift_m * 0.75 * arc_bell)
                        + left_dir * (side_sign * approach_lift_m * 0.35 * arc_bell);
                    if side_right {
                        arm_r_target = Some(interp_t);
                    } else {
                        arm_l_target = Some(interp_t);
                    }
                    // Natural head gaze follows the actual target object (`target_w`), not the backed-off wrist!
                    let to_t = (target_w - (skel.rest_world[B_HEAD] + beat_start_pos + ground_lift)).normalize_or(fwd);
                    let local_t = DQuat::from_rotation_y(-pelvis_yaw) * to_t;
                    head_yaw = local_t.x.atan2(local_t.z).clamp(-0.65, 0.65) * env;
                    head_pitch = (-local_t.y.clamp(-1.0, 1.0).asin()).clamp(-0.45, 0.45) * env;
                }
                "wave" => {
                    let side_left = beat.side.as_deref() == Some("left");
                    let sx = if side_left { 1.0 } else { -1.0 };
                    let arm_len = if side_left {
                        len_uarm_l + len_farm_l
                    } else {
                        len_uarm_r + len_farm_r
                    };
                    let sh_w = (if side_left {
                        skel.rest_world[B_UARM_L]
                    } else {
                        skel.rest_world[B_UARM_R]
                    }) + beat_start_pos;
                    // Comfortable anatomical overhead-shoulder wave strictly inside arm reach (~0.74 * arm_len)
                    // while elevating humerus > 60 deg so Inman scapulohumeral rhythm engages!
                    let osc = (TAU * 2.2 * local_t).sin() * (0.14 * arm_len) * env;
                    let wave_pt = sh_w
                        + left_dir * (sx * (0.34 * arm_len + osc))
                        + DVec3::Y * (0.46 * arm_len)
                        + fwd * (0.32 * arm_len);
                    let rest_hand = (if side_left {
                        skel.rest_world[B_HAND_L]
                    } else {
                        skel.rest_world[B_HAND_R]
                    }) + beat_start_pos;
                    let target_pt = rest_hand.lerp(wave_pt, env);
                    if side_left {
                        arm_l_target = Some(target_pt);
                    } else {
                        arm_r_target = Some(target_pt);
                    }
                    head_roll = -sx * 0.10 * env;
                }
                "gesture_explain" => {
                    // Expressive conversational two-hand beat with slight bilateral timing asymmetry
                    let g_l = (TAU * 0.85 * local_t).sin() * env * inten;
                    let g_r = (TAU * 0.85 * (local_t - 0.14)).sin() * env * inten;
                    let sh_l_w = skel.rest_world[B_UARM_L] + beat_start_pos;
                    let sh_r_w = skel.rest_world[B_UARM_R] + beat_start_pos;
                    let rest_hl = skel.rest_world[B_HAND_L] + beat_start_pos;
                    let rest_hr = skel.rest_world[B_HAND_R] + beat_start_pos;
                    let pt_l = sh_l_w + left_dir * (0.14 + 0.06 * g_l) - DVec3::Y * (0.26 - 0.06 * g_l) + fwd * (0.28 + 0.04 * g_l);
                    let pt_r = sh_r_w - left_dir * (0.14 + 0.06 * g_r) - DVec3::Y * (0.26 - 0.06 * g_r) + fwd * (0.28 + 0.04 * g_r);
                    arm_l_target = Some(rest_hl.lerp(pt_l, env));
                    arm_r_target = Some(rest_hr.lerp(pt_r, env));
                    head_yaw = 0.12 * (TAU * 0.45 * local_t).sin() * env;
                    head_pitch = 0.07 * (TAU * 0.90 * local_t).sin() * env;
                }
                "look_around" => {
                    let scan = (TAU * 0.65 * u).sin() * env * inten;
                    head_yaw = 0.55 * scan;
                    neck_yaw = 0.25 * scan;
                    chest_yaw = 0.12 * scan;
                }
                "bow" => {
                    // Graceful respectful forward bow with posterior pelvic counter-shift so CoM stays inside feet!
                    let b_env = smoothstep((u / 0.34).min(1.0)) * smoothstep(((1.0 - u) / 0.36).min(1.0));
                    let bow_rad = beat
                        .angle_deg
                        .unwrap_or(28.0)
                        .clamp(10.0, 42.0)
                        .to_radians()
                        * smoothstep(b_env)
                        * inten.min(1.15);
                    pelvis_pos -= fwd * (0.046 * skel.stature_m * (bow_rad / 0.50));
                    pelvis_pos.y -= 0.020 * skel.stature_m * (bow_rad / 0.50);
                    lumbar_pitch += bow_rad * 0.55;
                    thoracic_pitch += bow_rad * 0.45;
                    neck_pitch += bow_rad * 0.28;
                    head_pitch += bow_rad * 0.14;
                    // Relaxed arms hang smoothly downward with gravity while torso leans forward
                    arm_l_swing_pitch = -bow_rad * 0.62;
                    arm_r_swing_pitch = -bow_rad * 0.62;
                    elbow_l_flex = 0.12 + 0.08 * b_env;
                    elbow_r_flex = 0.12 + 0.08 * b_env;
                }
                "shrug" => {
                    // Expressive questioning shrug: bilateral clavicle elevation, open outward forearms, asymmetric head tilt
                    let sh_env = smoothstep((u / 0.26).min(1.0)) * smoothstep(((1.0 - u) / 0.32).min(1.0));
                    let s_amp = sh_env * inten.clamp(0.4, 1.2);
                    clav_extra_lift = 0.22 * s_amp;
                    thoracic_pitch += 0.05 * s_amp;
                    head_roll = 0.15 * s_amp;
                    head_yaw = 0.08 * s_amp;
                    neck_pitch += 0.04 * s_amp;
                    let ground_lift = DVec3::Y * (beat_ground_y - req.ground_y_m);
                    let sh_l_w = skel.rest_world[B_UARM_L] + beat_start_pos + ground_lift;
                    let sh_r_w = skel.rest_world[B_UARM_R] + beat_start_pos + ground_lift;
                    let rest_hl = skel.rest_world[B_HAND_L] + beat_start_pos + ground_lift;
                    let rest_hr = skel.rest_world[B_HAND_R] + beat_start_pos + ground_lift;
                    let pt_l = sh_l_w
                        + left_dir * (0.10 * skel.stature_m)
                        - DVec3::Y * (0.18 * skel.stature_m)
                        + fwd * (0.14 * skel.stature_m);
                    let pt_r = sh_r_w
                        - left_dir * (0.10 * skel.stature_m)
                        - DVec3::Y * (0.18 * skel.stature_m)
                        + fwd * (0.14 * skel.stature_m);
                    arm_l_target = Some(rest_hl.lerp(pt_l, sh_env));
                    arm_r_target = Some(rest_hr.lerp(pt_r, sh_env));
                }
                "startle_recoil" => {
                    // Rapid defensive recoil with CoM safely centered over stance feet + protective raised hands!
                    let onset = smoothstep((u / 0.16).min(1.0));
                    let recover = smoothstep(((1.0 - u) / 0.44).min(1.0));
                    let rec = onset * recover * inten.clamp(0.5, 1.15);
                    pelvis_pos -= fwd * (0.032 * skel.stature_m * rec);
                    pelvis_pos.y -= 0.034 * skel.stature_m * rec;
                    lumbar_pitch -= 0.05 * rec;
                    thoracic_pitch -= 0.12 * rec;
                    neck_pitch += 0.06 * rec;
                    head_pitch -= 0.08 * rec;
                    clav_extra_lift = 0.16 * rec;
                    let ground_lift = DVec3::Y * (beat_ground_y - req.ground_y_m);
                    let sh_l_w = skel.rest_world[B_UARM_L] + beat_start_pos + ground_lift;
                    let sh_r_w = skel.rest_world[B_UARM_R] + beat_start_pos + ground_lift;
                    let rest_hl = skel.rest_world[B_HAND_L] + beat_start_pos + ground_lift;
                    let rest_hr = skel.rest_world[B_HAND_R] + beat_start_pos + ground_lift;
                    let pt_l = sh_l_w
                        + left_dir * (0.05 * skel.stature_m)
                        - DVec3::Y * (0.06 * skel.stature_m)
                        + fwd * (0.19 * skel.stature_m);
                    let pt_r = sh_r_w
                        - left_dir * (0.05 * skel.stature_m)
                        - DVec3::Y * (0.06 * skel.stature_m)
                        + fwd * (0.19 * skel.stature_m);
                    arm_l_target = Some(rest_hl.lerp(pt_l, onset * recover));
                    arm_r_target = Some(rest_hr.lerp(pt_r, onset * recover));
                }
                "nod_agree" => {
                    // Authentic 2-cycle affirmative head nod with subtle warm chest lean & zero slip
                    let nod_env = smoothstep((u / 0.18).min(1.0)) * smoothstep(((1.0 - u) / 0.22).min(1.0));
                    let nod_wave = (TAU * 2.0 * u).sin().max(0.0) * nod_env * inten.clamp(0.4, 1.2);
                    head_pitch = 0.24 * nod_wave;
                    neck_pitch += 0.11 * nod_wave;
                    thoracic_pitch += 0.045 * nod_env * inten.clamp(0.4, 1.2);
                    pelvis_pos += fwd * (0.008 * skel.stature_m * nod_env);
                }
                "shake_disagree" => {
                    // Crisp bilateral head shake with subtle guarded right-hand dismiss wave
                    let sh_env = smoothstep((u / 0.18).min(1.0)) * smoothstep(((1.0 - u) / 0.22).min(1.0));
                    let yaw_osc = (TAU * 2.0 * u).sin() * sh_env * inten.clamp(0.4, 1.2);
                    head_yaw = 0.34 * yaw_osc;
                    neck_yaw = 0.16 * yaw_osc;
                    head_roll = -0.05 * yaw_osc;
                    thoracic_pitch -= 0.035 * sh_env;
                    let ground_lift = DVec3::Y * (beat_ground_y - req.ground_y_m);
                    let sh_r_w = skel.rest_world[B_UARM_R] + beat_start_pos + ground_lift;
                    let rest_hr = skel.rest_world[B_HAND_R] + beat_start_pos + ground_lift;
                    let hand_osc = (TAU * 1.5 * u).sin() * 0.055 * skel.stature_m;
                    let pt_r = sh_r_w
                        - left_dir * (0.04 * skel.stature_m + hand_osc)
                        - DVec3::Y * (0.14 * skel.stature_m)
                        + fwd * (0.18 * skel.stature_m);
                    arm_r_target = Some(rest_hr.lerp(pt_r, sh_env));
                }
                "present_showcase" => {
                    // Confident welcoming two-hand showcase sweep with open ribcage & attentive gaze
                    let p_env = smoothstep((u / 0.24).min(1.0)) * smoothstep(((1.0 - u) / 0.28).min(1.0));
                    let sweep = smoothstep(((u - 0.12) / 0.55).clamp(0.0, 1.0)) * p_env;
                    thoracic_pitch -= 0.045 * p_env;
                    clav_extra_lift = 0.06 * p_env;
                    head_yaw = 0.10 * (PI * u).sin() * p_env;
                    head_roll = -0.04 * p_env;
                    let ground_lift = DVec3::Y * (beat_ground_y - req.ground_y_m);
                    let sh_l_w = skel.rest_world[B_UARM_L] + beat_start_pos + ground_lift;
                    let sh_r_w = skel.rest_world[B_UARM_R] + beat_start_pos + ground_lift;
                    let rest_hl = skel.rest_world[B_HAND_L] + beat_start_pos + ground_lift;
                    let rest_hr = skel.rest_world[B_HAND_R] + beat_start_pos + ground_lift;
                    let out_x = (0.08 + 0.07 * sweep) * skel.stature_m;
                    let pt_l = sh_l_w + left_dir * out_x - DVec3::Y * (0.15 * skel.stature_m) + fwd * (0.17 * skel.stature_m);
                    let pt_r = sh_r_w - left_dir * out_x - DVec3::Y * (0.15 * skel.stature_m) + fwd * (0.17 * skel.stature_m);
                    arm_l_target = Some(rest_hl.lerp(pt_l, p_env));
                    arm_r_target = Some(rest_hr.lerp(pt_r, p_env));
                }
                "listen_nod" => {
                    // Alive active listening: gentle postural sway + subtle empathetic micro-nod near turn end!
                    let sway_x = (0.007 * inten) * (TAU * 0.18 * t).sin();
                    let sway_z = (0.004 * inten) * (TAU * 0.12 * t + 0.7).cos();
                    pelvis_pos += left_dir * sway_x + fwd * sway_z;
                    pelvis_pos.y -= 0.003 * breath;
                    let nod_u = ((u - 0.52) / 0.38).clamp(0.0, 1.0);
                    let nod_bump = (PI * nod_u).sin().powi(2) * inten.clamp(0.4, 1.0);
                    head_pitch = 0.14 * nod_bump;
                    neck_pitch += 0.06 * nod_bump;
                    head_roll = 0.05 * smoothstep((u / 0.30).min(1.0)) * smoothstep(((1.0 - u) / 0.30).min(1.0));
                }
                _ => {}
            }

            // Explicit gaze target overrides head orientation cleanly
            if let Some(gw) = beat.gaze_world_m {
                let gv = vec3_from_slice(&gw)?;
                let head_approx = pelvis_pos + DVec3::Y * (skel.rest_world[B_HEAD].y - skel.rest_world[B_PELVIS].y);
                let to_g = (gv - head_approx).normalize_or(fwd);
                let local_g = DQuat::from_rotation_y(-(pelvis_yaw + chest_yaw)) * to_g;
                let total_y = local_g.x.atan2(local_g.z).clamp(-1.05, 1.05) * env;
                let total_p = (-local_g.y.clamp(-1.0, 1.0).asin()).clamp(-0.60, 0.55) * env;
                // Distribute ~35% to neck, ~65% to head (natural cervical biomechanics)
                neck_yaw = total_y * 0.35;
                head_yaw = total_y * 0.65;
                neck_pitch = prof.neck_pitch_rad + total_p * 0.35;
                head_pitch = total_p * 0.65;
            }

            // 1. Assemble Pelvis + Distributed Multi-Segment Spine (lumbar 35%, thoracic 40%, upper_chest 25%)
            local_rots[B_PELVIS] =
                (DQuat::from_rotation_y(pelvis_yaw) * DQuat::from_rotation_x(pelvis_pitch) * DQuat::from_rotation_z(pelvis_roll))
                    .normalize();
            local_rots[B_LUMBAR] = (DQuat::from_rotation_y(chest_yaw * 0.35)
                * DQuat::from_rotation_x(lumbar_pitch)
                * DQuat::from_rotation_z(chest_roll * 0.45))
            .normalize();
            local_rots[B_THORACIC] = (DQuat::from_rotation_y(chest_yaw * 0.40)
                * DQuat::from_rotation_x(thoracic_pitch * 0.65)
                * DQuat::from_rotation_z(chest_roll * 0.35))
            .normalize();
            local_rots[B_UPPER_CHEST] = (DQuat::from_rotation_y(chest_yaw * 0.25)
                * DQuat::from_rotation_x(thoracic_pitch * 0.35)
                * DQuat::from_rotation_z(chest_roll * 0.20))
            .normalize();
            local_rots[B_NECK] =
                (DQuat::from_rotation_y(neck_yaw) * DQuat::from_rotation_x(neck_pitch)).normalize();
            local_rots[B_HEAD] = (DQuat::from_rotation_y(head_yaw)
                * DQuat::from_rotation_x(head_pitch)
                * DQuat::from_rotation_z(head_roll))
            .normalize();

            // Compute exact foot orientations aligned to heel..toe terrain chord (handles flat, ramps,
            // AND ramp-entry transitions cleanly during both stance and swing!)
            let fit_foot_to_terrain = |ankle_t: &mut DVec3,
                                       yaw: f64,
                                       planted: bool,
                                       toe_bend: f64,
                                       swing_pitch: f64|
             -> DQuat {
                let q_yaw = DQuat::from_rotation_y(yaw);
                let is_stairs = matches!(terrain.kind, TerrainKind::Stairs { .. });
                let tip_local = skel.local_offsets[B_TOE_L] + DVec3::new(0.0, 0.0, 0.020 * skel.stature_m);
                let heel_local = skel.local_offsets[B_HEEL_L];
                let terrain_pitch_and_base = |ank: DVec3| -> (f64, DQuat, f64) {
                    if is_stairs {
                        let g = terrain.sample(ank).0;
                        return (0.0, q_yaw, g + ankle_rest_h + 0.0015);
                    }
                    let heel_xz0 = ank + q_yaw * DVec3::new(0.0, 0.0, heel_local.z);
                    let toe_xz0 = ank + q_yaw * DVec3::new(0.0, 0.0, tip_local.z);
                    let y_h0 = terrain.sample(heel_xz0).0;
                    let y_t0 = terrain.sample(toe_xz0).0;
                    let span = (tip_local.z - heel_local.z).max(1e-4);
                    // Negative X rotation pitches +Z toe UP for uphill (y_t > y_h)!
                    let pitch_x = -((y_t0 - y_h0) / span).atan();
                    let q_base = (q_yaw * DQuat::from_rotation_x(pitch_x)).normalize();
                    // Re-sample at the ACTUAL rotated heel, ball, and toe-tip world XZ!
                    let h_off = q_base * heel_local;
                    let b_off = q_base * skel.local_offsets[B_TOE_L];
                    let t_off = q_base * tip_local;
                    let y_h = terrain.sample(ank + h_off).0;
                    let y_b = terrain.sample(ank + b_off).0;
                    let y_t = terrain.sample(ank + t_off).0;
                    let y_a = terrain.sample(ank).0;
                    let slope_pad = if pitch_x.abs() > 0.01 { 0.0014 } else { 0.0 };
                    let need_y = (y_h - h_off.y)
                        .max(y_b - b_off.y)
                        .max(y_t - t_off.y)
                        .max(y_a + ankle_rest_h * pitch_x.cos())
                        + slope_pad;
                    (pitch_x, q_base, need_y)
                };
                if planted {
                    let (_, base_rot, req_ankle_y) = terrain_pitch_and_base(*ankle_t);
                    ankle_t.y = ankle_t.y.max(req_ankle_y);
                    let q_roll = (base_rot * DQuat::from_rotation_x(toe_bend)).normalize();
                    if toe_bend.abs() > 1e-6 {
                        let ball_w = *ankle_t + base_rot * skel.local_offsets[B_TOE_L];
                        *ankle_t = ball_w - q_roll * skel.local_offsets[B_TOE_L];
                    }
                    q_roll
                } else {
                    let (slope_pitch, _, _) = terrain_pitch_and_base(*ankle_t);
                    let q_sw = (q_yaw * DQuat::from_rotation_x(slope_pitch + swing_pitch)).normalize();
                    if !is_stairs {
                        let pad = 0.008 * (swing_pitch.abs() / 0.08).clamp(0.0, 1.0);
                        let h_off = q_sw * heel_local;
                        let b_off = q_sw * skel.local_offsets[B_TOE_L];
                        let t_off = q_sw * tip_local;
                        let y_h = terrain.sample(*ankle_t + h_off).0;
                        let y_b = terrain.sample(*ankle_t + b_off).0;
                        let y_t = terrain.sample(*ankle_t + t_off).0;
                        ankle_t.y = ankle_t
                            .y
                            .max(y_h - h_off.y + pad)
                            .max(y_b - b_off.y + pad)
                            .max(y_t - t_off.y + pad);
                    }
                    q_sw
                }
            };
            let foot_l_des = fit_foot_to_terrain(&mut target_fl, cur_foot_l_yaw, fl_planted, toe_bend_l, swing_pitch_l);
            let foot_r_des = fit_foot_to_terrain(&mut target_fr, cur_foot_r_yaw, fr_planted, toe_bend_r, swing_pitch_r);

            // 2. First FK pass + continuous bilateral inverted-pendulum leg-reach ceiling guard
            //    (keeps BOTH legs continuously reachable with ZERO step discontinuity at liftoff/touchdown!)
            let (mut wp0, mut wr0) = eval_fk(&skel, pelvis_pos, &local_rots);
            let mut max_pelvis_y = pelvis_pos.y;
            let leg_cap_l = (len_thigh_l + len_shin_l) * 0.992;
            let leg_cap_r = (len_thigh_r + len_shin_r) * 0.992;
            {
                let d_xz = DVec3::new(wp0[B_THIGH_L].x - target_fl.x, 0.0, wp0[B_THIGH_L].z - target_fl.z).length();
                if d_xz < leg_cap_l {
                    let hip_off_y = wp0[B_THIGH_L].y - pelvis_pos.y;
                    let max_hip_y = target_fl.y + (leg_cap_l * leg_cap_l - d_xz * d_xz).sqrt();
                    max_pelvis_y = max_pelvis_y.min(max_hip_y - hip_off_y);
                }
            }
            {
                let d_xz = DVec3::new(wp0[B_THIGH_R].x - target_fr.x, 0.0, wp0[B_THIGH_R].z - target_fr.z).length();
                if d_xz < leg_cap_r {
                    let hip_off_y = wp0[B_THIGH_R].y - pelvis_pos.y;
                    let max_hip_y = target_fr.y + (leg_cap_r * leg_cap_r - d_xz * d_xz).sqrt();
                    max_pelvis_y = max_pelvis_y.min(max_hip_y - hip_off_y);
                }
            }
            if max_pelvis_y < pelvis_pos.y {
                pelvis_pos.y = max_pelvis_y;
                let fk_adj = eval_fk(&skel, pelvis_pos, &local_rots);
                wp0 = fk_adj.0;
                wr0 = fk_adj.1;
            }

            // 3. Analytic 2-Bone Leg IK (strict zero-hyperextension knees + metatarsal toe roll-off!)
            let knee_pole = (wr0[B_PELVIS] * DVec3::Z).normalize();
            let (q_tl_w, q_sl_w, knee_l_rad, _) = solve_two_bone_ik_world(
                wp0[B_THIGH_L],
                target_fl,
                rest_thigh_l_dir,
                rest_shin_l_dir,
                len_thigh_l,
                len_shin_l,
                knee_pole,
                142.0_f64.to_radians(),
            );
            let (q_tr_w, q_sr_w, knee_r_rad, _) = solve_two_bone_ik_world(
                wp0[B_THIGH_R],
                target_fr,
                rest_thigh_r_dir,
                rest_shin_r_dir,
                len_thigh_r,
                len_shin_r,
                knee_pole,
                142.0_f64.to_radians(),
            );
            if knee_l_rad < -1e-4 || knee_r_rad < -1e-4 {
                knee_hyperext_violations += 1;
            }
            local_rots[B_THIGH_L] = (wr0[B_PELVIS].conjugate() * q_tl_w).normalize();
            local_rots[B_SHIN_L] = (q_tl_w.conjugate() * q_sl_w).normalize();
            local_rots[B_THIGH_R] = (wr0[B_PELVIS].conjugate() * q_tr_w).normalize();
            local_rots[B_SHIN_R] = (q_tr_w.conjugate() * q_sr_w).normalize();

            // Counter-rotate ankle to exact `foot_l/r_des` and counter-rotate toe `-toe_bend` so forefoot stays flat on floor!
            local_rots[B_FOOT_L] = (q_sl_w.conjugate() * foot_l_des).normalize();
            local_rots[B_FOOT_R] = (q_sr_w.conjugate() * foot_r_des).normalize();
            local_rots[B_TOE_L] = DQuat::from_rotation_x(-toe_bend_l);
            local_rots[B_TOE_R] = DQuat::from_rotation_x(-toe_bend_r);

            // 4. Arms with Inman 2:1 Scapulohumeral Clavicle Coupling & Swing-Twist Physiological Limits!
            let chest_w_rot = wr0[B_UPPER_CHEST];
            let breath_clav_lift = 0.018 * breath;
            let solve_arm = |side_sign: f64,
                             clav_idx: usize,
                             uarm_idx: usize,
                             farm_idx: usize,
                             rest_u_d: DVec3,
                             rest_f_d: DVec3,
                             len_u: f64,
                             len_f: f64,
                             target_opt: Option<DVec3>,
                             swing_pitch: f64,
                             elbow_flex: f64,
                             abd: f64,
                             local_rots: &mut [DQuat; 26],
                             scap_high: &mut bool,
                             scap_ok: &mut bool,
                             unreach: &mut Vec<String>,
                             elbow_hyp: &mut usize,
                             lim_viol: &mut usize| {
                if let Some(tw) = target_opt {
                    // First estimate desired shoulder-to-target direction to apply Inman clavicle elevation BEFORE arm IK!
                    let sh_est = wp0[uarm_idx];
                    let arm_dir_est = (tw - sh_est).normalize_or(-DVec3::Y);
                    let arm_local_chest = (chest_w_rot.conjugate() * arm_dir_est).normalize_or(-DVec3::Y);
                    let (q_clav_base, clav_deg) = compute_inman_clavicle_rot(side_sign, arm_local_chest);
                    let q_clav = if clav_extra_lift > 1e-5 {
                        (q_clav_base * DQuat::from_rotation_z(side_sign * clav_extra_lift)).normalize()
                    } else {
                        q_clav_base
                    };
                    local_rots[clav_idx] = q_clav;

                    let elev_deg = (-arm_local_chest.y).clamp(-1.0, 1.0).acos().to_degrees();
                    if elev_deg > 50.0 {
                        *scap_high = true;
                        if clav_deg < 4.5 {
                            *scap_ok = false;
                        }
                    }

                    // Recompute actual lifted shoulder world position after Inman clavicle lift!
                    let clav_w_rot = (chest_w_rot * q_clav).normalize();
                    let sh_world = wp0[clav_idx] + clav_w_rot * skel.local_offsets[uarm_idx];

                    // Natural anatomical elbow pole: backward & slightly outward
                    let elbow_pole = (chest_w_rot * DVec3::new(side_sign * 0.45, -0.20, -0.85)).normalize();
                    let (q_u_w, q_f_w, bend_rad, reached) = solve_two_bone_ik_world(
                        sh_world,
                        tw,
                        rest_u_d,
                        rest_f_d,
                        len_u,
                        len_f,
                        elbow_pole,
                        145.0_f64.to_radians(),
                    );
                    if !reached && env > 0.85 && !unreach.contains(&beat_id) {
                        unreach.push(beat_id.clone());
                    }
                    if bend_rad < -1e-4 {
                        *elbow_hyp += 1;
                    }
                    let raw_u_loc = (clav_w_rot.conjugate() * q_u_w).normalize();
                    let (clamped_u, _was_c) = clamp_swing_twist(raw_u_loc, -DVec3::Y, 138.0, -90.0, 90.0);
                    local_rots[uarm_idx] = clamped_u;
                    let actual_u_w = (clav_w_rot * clamped_u).normalize();
                    local_rots[farm_idx] = (actual_u_w.conjugate() * q_f_w).normalize();
                } else {
                    // Natural hanging/swinging posture with breathing clavicular lift & posture shoulder droop
                    let q_clav = (DQuat::from_rotation_y(-side_sign * prof.shoulder_protract_rad)
                        * DQuat::from_rotation_z(side_sign * (-prof.shoulder_droop_rad + breath_clav_lift)))
                    .normalize();
                    local_rots[clav_idx] = q_clav;
                    let q_u = (DQuat::from_rotation_x(swing_pitch)
                        * DQuat::from_rotation_z(side_sign * abd))
                    .normalize();
                    let (clamped_u, was_c) = clamp_swing_twist(q_u, -DVec3::Y, 135.0, -85.0, 85.0);
                    if was_c {
                        *lim_viol += 1;
                    }
                    local_rots[uarm_idx] = clamped_u;
                    local_rots[farm_idx] = DQuat::from_rotation_x(-elbow_flex.clamp(0.0, 145.0_f64.to_radians()));
                }
            };

            solve_arm(
                1.0,
                B_CLAV_L,
                B_UARM_L,
                B_FARM_L,
                rest_uarm_l_dir,
                rest_farm_l_dir,
                len_uarm_l,
                len_farm_l,
                arm_l_target,
                arm_l_swing_pitch,
                elbow_l_flex,
                arm_l_abd,
                &mut local_rots,
                &mut scap_observed_high_arm,
                &mut scap_coupled_ok,
                &mut unreachable_beats,
                &mut elbow_hyperext_violations,
                &mut joint_limit_violations,
            );
            solve_arm(
                -1.0,
                B_CLAV_R,
                B_UARM_R,
                B_FARM_R,
                rest_uarm_r_dir,
                rest_farm_r_dir,
                len_uarm_r,
                len_farm_r,
                arm_r_target,
                arm_r_swing_pitch,
                elbow_r_flex,
                arm_r_abd,
                &mut local_rots,
                &mut scap_observed_high_arm,
                &mut scap_coupled_ok,
                &mut unreachable_beats,
                &mut elbow_hyperext_violations,
                &mut joint_limit_violations,
            );

            // 5. Align quaternion hemispheres & run final verified FK pass (plus exact glTF midpoint sole audit!)
            let prev_rots_snap = prev_rots;
            for i in 0..26 {
                let qn = local_rots[i].normalize();
                if !is_first_frame && qn.dot(prev_rots[i]) < 0.0 {
                    local_rots[i] = -qn;
                } else {
                    local_rots[i] = qn;
                }
                if !is_first_frame && local_rots[i].dot(prev_rots[i]) < 0.0 {
                    quat_flips += 1;
                }
                prev_rots[i] = local_rots[i];
            }
            let (wp, wr) = eval_fk(&skel, pelvis_pos, &local_rots);

            // Check exact sole contact points (heel, ball, toe tip) against the FULL terrain height function
            // at BOTH this keyframe AND 4× glTF SLERP substeps (ZERO min-masking of stair risers!).
            let audit_sole_frame = |f_wp: &[DVec3; 26], f_wr: &[DQuat; 26], pen_acc: &mut f64| {
                let tip_ext = DVec3::new(0.0, 0.0, 0.020 * skel.stature_m);
                for &(_foot_i, heel_i, toe_i) in &[
                    (B_FOOT_L, B_HEEL_L, B_TOE_L),
                    (B_FOOT_R, B_HEEL_R, B_TOE_R),
                ] {
                    let heel_p = f_wp[heel_i];
                    let ball_p = f_wp[toe_i];
                    let toe_tip_p = ball_p + f_wr[toe_i] * tip_ext;
                    for pt in [heel_p, ball_p, toe_tip_p] {
                        let g = terrain.sample(pt).0;
                        let pen = (g - pt.y).max(0.0);
                        *pen_acc = (*pen_acc).max(pen);
                    }
                }
            };
            audit_sole_frame(&wp, &wr, &mut max_foot_ground_pen_m);
            if !is_first_frame {
                for sub in 1..4 {
                    let alpha = (sub as f64) * 0.25;
                    let mid_pelv = prev_pelvis_pos.lerp(pelvis_pos, alpha);
                    let mut mid_rots = [DQuat::IDENTITY; 26];
                    for i in 0..26 {
                        mid_rots[i] = prev_rots_snap[i].slerp(local_rots[i], alpha).normalize();
                    }
                    let (m_wp, m_wr) = eval_fk(&skel, mid_pelv, &mid_rots);
                    audit_sole_frame(&m_wp, &m_wr, &mut max_foot_ground_pen_m);
                }
            }
            prev_pelvis_pos = pelvis_pos;

            // Verify bone lengths, planted ball/forefoot slip, and CoM balance!
            for i in 1..26 {
                if let Some(pi) = HUMAN_BONES[i].1 {
                    let cur_len = (wp[i] - wp[pi]).length();
                    max_bone_drift_m = max_bone_drift_m.max((cur_len - skel.bone_lengths[i]).abs());
                }
            }
            if fl_planted {
                if let Some(pl) = prev_planted_l {
                    let slip = DVec3::new(wp[B_FOOT_L].x - pl.x, 0.0, wp[B_FOOT_L].z - pl.z).length();
                    max_stance_slip_m = max_stance_slip_m.max(slip);
                }
                prev_planted_l = Some(wp[B_FOOT_L]);
            } else {
                prev_planted_l = None;
            }
            if fr_planted {
                if let Some(pr) = prev_planted_r {
                    let slip = DVec3::new(wp[B_FOOT_R].x - pr.x, 0.0, wp[B_FOOT_R].z - pr.z).length();
                    max_stance_slip_m = max_stance_slip_m.max(slip);
                }
                prev_planted_r = Some(wp[B_FOOT_R]);
            } else {
                prev_planted_r = None;
            }

            let com = compute_com(&wp);
            if fl_planted && fr_planted && beat.kind != "walk" {
                let m = support_balance_margin(com, &[wp[B_TOE_L], wp[B_HEEL_L], wp[B_TOE_R], wp[B_HEEL_R]]);
                min_static_com_margin = min_static_com_margin.min(m);
            }

            let rot_arr: Vec<[f64; 4]> = local_rots.iter().map(|&q| round_quat(q, 6)).collect();
            frames_out.push(json!({
                "time_s": round_dp(t, 5),
                "pelvis_translation_m": round_vec3(pelvis_pos, 5),
                "local_rotations_xyzw": rot_arr,
                "com_world_m": round_vec3(com, 5),
                "left_foot_planted": fl_planted,
                "right_foot_planted": fr_planted,
            }));
            head_poses_out.push(json!({
                "time_s": round_dp(t, 5),
                "position_m": round_vec3(wp[B_HEAD], 5),
                "rotation_xyzw": round_quat(wr[B_HEAD], 6),
            }));

            // Persist exact end-of-beat state for next causal beat
            if k == n_beat_steps {
                base_pos_xz = DVec3::new(pelvis_pos.x, 0.0, pelvis_pos.z);
                base_yaw = cur_foot_l_yaw;
                foot_l_yaw = cur_foot_l_yaw;
                foot_r_yaw = cur_foot_r_yaw;
                let end_fl_g = terrain.sample(wp[B_FOOT_L]).0;
                let end_fr_g = terrain.sample(wp[B_FOOT_R]).0;
                foot_l_world = DVec3::new(wp[B_FOOT_L].x, end_fl_g + ankle_rest_h, wp[B_FOOT_L].z);
                foot_r_world = DVec3::new(wp[B_FOOT_R].x, end_fr_g + ankle_rest_h, wp[B_FOOT_R].z);
                final_ground_y = 0.5 * (end_fl_g + end_fr_g);
            }
            is_first_frame = false;
        }
        global_time += beat.duration_s;
    }

    // Optional direct coupled eye + facial expression performance driven by the EXACT world head poses!
    let mut coupled_face_result: Option<Value> = None;
    if let Some(mut cf) = req.coupled_face.clone() {
        let eye_l_local = skel.rest_world[B_EYE_L] - skel.rest_world[B_HEAD];
        let eye_r_local = skel.rest_world[B_EYE_R] - skel.rest_world[B_HEAD];
        cf["op"] = json!("face_perform");
        cf["duration_s"] = json!(round_dp(total_dur, 5));
        cf["fps"] = json!(req.fps);
        cf["head_poses"] = json!(head_poses_out);
        if cf.get("rig").is_none() {
            cf["rig"] = json!({
                "id": format!("{}_head", req.id),
                "left_eye": { "center_local_m": round_vec3(eye_l_local, 5), "radius_m": 0.012 },
                "right_eye": { "center_local_m": round_vec3(eye_r_local, 5), "radius_m": 0.012 },
                "has_lids": true,
                "has_brows": true,
                "has_mouth": true,
                "has_glints": true,
            });
        }
        coupled_face_result = Some(crate::face_expr::run_face_perform(&cf)?);
    }

    let max_stance_slip_mm = max_stance_slip_m * 1000.0;
    let max_bone_drift_mm = max_bone_drift_m * 1000.0;
    let max_foot_ground_pen_mm = max_foot_ground_pen_m * 1000.0;
    let terrain_elevation_gain_m = final_ground_y - start_ground_y;
    let face_passed = coupled_face_result
        .as_ref()
        .is_none_or(|f| f["checks"]["passed"].as_bool() == Some(true));
    let balance_ok = !min_static_com_margin.is_finite() || min_static_com_margin >= -0.025;
    let reach_ok = req.allow_unreachable_intent || unreachable_beats.is_empty();
    let body_only_passed = knee_hyperext_violations == 0
        && elbow_hyperext_violations == 0
        && joint_limit_violations == 0
        && quat_flips == 0
        && max_stance_slip_mm <= 5.0
        && max_foot_ground_pen_mm <= 2.0
        && max_bone_drift_mm <= 0.1
        && scap_coupled_ok
        && balance_ok
        && reach_ok;
    let passed = body_only_passed && face_passed;

    let bone_names: Vec<&str> = HUMAN_BONES.iter().map(|b| b.0).collect();
    let _ = dt;
    let _ = skel.sole_offset_y;

    let mut payload = json!({
        "schema": HUMAN_PERFORM_SCHEMA,
        "status": if passed { "ok" } else { "failed" },
        "id": req.id,
        "stature_m": round_dp(skel.stature_m, 4),
        "duration_s": round_dp(total_dur, 5),
        "fps": round_dp(req.fps, 3),
        "frame_count": frames_out.len(),
        "bones": bone_names,
        "checks": {
            "passed": passed,
            "body_only_passed": body_only_passed,
            "max_stance_foot_slip_mm": round_dp(max_stance_slip_mm, 3),
            "max_foot_ground_penetration_mm": round_dp(max_foot_ground_pen_mm, 3),
            "terrain_elevation_gain_m": round_dp(terrain_elevation_gain_m, 4),
            "max_bone_length_drift_mm": round_dp(max_bone_drift_mm, 4),
            "knee_hyperextension_violations": knee_hyperext_violations,
            "elbow_hyperextension_violations": elbow_hyperext_violations,
            "joint_limit_violations": joint_limit_violations,
            "quat_flips": quat_flips,
            "scapulohumeral_tested": scap_observed_high_arm,
            "scapulohumeral_ratio_verified": scap_coupled_ok,
            "min_static_com_balance_margin_m": if min_static_com_margin.is_finite() { Some(round_dp(min_static_com_margin, 5)) } else { None },
            "unreachable_beats": unreachable_beats,
            "coupled_face_passed": coupled_face_result.as_ref().map(|f| f["checks"]["passed"].clone()),
        },
        "head_poses": head_poses_out,
        "frames": frames_out,
    });
    if let Some(cf) = coupled_face_result {
        payload["coupled_face"] = cf;
    }
    let digest = sha256_canonical(&payload);
    payload["digest"] = json!(digest);
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audit_human_proportions_validates_adult_flags_stylized_and_rejects_inverted_anatomy() {
        let adult = run_audit_human_proportions(&json!({
            "stature_m": 1.75,
            "preset": "adult_average"
        }))
        .unwrap();
        assert_eq!(adult["status"], "anatomical_valid");
        assert_eq!(adult["passed"], true);
        let ipd = adult["metrics"]["interpupillary_m"].as_f64().unwrap();
        assert!(ipd > 0.058 && ipd < 0.072, "adult IPD should be ~64mm, got {ipd}");
        assert!(adult["metrics"]["rest_com_balance_margin_m"].as_f64().unwrap() > 0.02);

        // Stylized child/heroic proportion passes anatomically while disclosing stylization
        let child = run_audit_human_proportions(&json!({
            "stature_m": 1.15,
            "preset": "child"
        }))
        .unwrap();
        assert_eq!(child["status"], "stylized_valid");
        assert_eq!(child["passed"], true);

        // Broken anatomy: knee higher than hip MUST fail with anatomical_violation!
        let bad = run_audit_human_proportions(&json!({
            "stature_m": 1.75,
            "explicit_joints_m": {
                "shin_l": [0.10, 1.30, 0.0]
            }
        }))
        .unwrap();
        assert_eq!(bad["status"], "anatomical_violation");
        assert_eq!(bad["passed"], false);
    }

    #[test]
    fn human_perform_walk_inman_overhead_reach_and_coupled_vor_face_pass_all_biomechanical_gates() {
        let req = json!({
            "op": "human_perform",
            "id": "aria_01",
            "fps": 48.0,
            "body": { "stature_m": 1.72, "preset": "athletic" },
            "beats": [
                { "id": "breathe", "kind": "idle_breathe", "duration_s": 0.6, "posture": "confident" },
                { "id": "walk_fwd", "kind": "walk", "duration_s": 1.6, "distance_m": 1.35, "posture": "confident" },
                {
                    "id": "reach_high",
                    "kind": "reach",
                    "duration_s": 1.0,
                    "side": "right",
                    "target_world_m": [-0.24, 1.76, 1.38]
                },
                { "id": "crouch", "kind": "sit_crouch", "duration_s": 0.8, "crouch_m": 0.30 }
            ],
            "coupled_face": {
                "style": { "blink_rate_per_min": 18.0, "vor_gain": 1.0, "micro_saccades": false },
                "beats": [
                    { "start_s": 0.0, "end_s": 2.2, "emotion": "focused", "gaze_world_m": [0.0, 1.65, 3.0] },
                    { "start_s": 2.2, "end_s": 4.0, "emotion": "warm_smile", "gaze_world_m": [-0.24, 1.76, 1.38] }
                ]
            }
        });

        let res = run_human_perform(&req).expect("human_perform should succeed");
        assert_eq!(res["status"], "ok", "checks={}", res["checks"]);
        assert_eq!(res["checks"]["passed"], true);
        assert_eq!(res["checks"]["knee_hyperextension_violations"], 0);
        assert_eq!(res["checks"]["elbow_hyperextension_violations"], 0);
        assert_eq!(res["checks"]["quat_flips"], 0);
        assert!(
            res["checks"]["max_stance_foot_slip_mm"].as_f64().unwrap() <= 5.0,
            "stance foot slipped: {}",
            res["checks"]["max_stance_foot_slip_mm"]
        );
        assert!(
            res["checks"]["max_bone_length_drift_mm"].as_f64().unwrap() < 0.05,
            "bone length drifted: {}",
            res["checks"]["max_bone_length_drift_mm"]
        );
        // Overhead reach MUST engage Inman 2:1 scapulohumeral clavicle elevation!
        assert_eq!(res["checks"]["scapulohumeral_tested"], true);
        assert_eq!(res["checks"]["scapulohumeral_ratio_verified"], true);
        assert!(res["checks"]["unreachable_beats"].as_array().unwrap().is_empty());
        // Coupled eye + face system MUST pass VOR + vergence cleanly driven by live world head poses!
        assert_eq!(res["checks"]["coupled_face_passed"], true);
        assert!(res["coupled_face"]["checks"]["max_vor_slip_deg"].as_f64().unwrap() < 0.25);

        // Honest unreachability disclosure: target 3 metres away MUST be flagged in unreachable_beats AND fail strict pass!
        let mut far_req = req.clone();
        far_req.as_object_mut().unwrap().remove("coupled_face");
        far_req["beats"][2]["target_world_m"] = json!([-0.24, 1.76, 4.50]);
        let far_res = run_human_perform(&far_req).unwrap();
        assert!(far_res["checks"]["unreachable_beats"].as_array().unwrap().iter().any(|v| v == "reach_high"));
        assert_eq!(far_res["checks"]["passed"], false, "strict pass must fail when an ordinary beat is unreachable");
        let mut far_intent = far_req.clone();
        far_intent["allow_unreachable_intent"] = json!(true);
        let far_intent_res = run_human_perform(&far_intent).unwrap();
        assert_eq!(far_intent_res["checks"]["passed"], true, "explicit allow_unreachable_intent should pass while disclosing unreachable_beats");

        // Causal prefix determinism: changing beat 3 (crouch) MUST leave frames 0..=(0.6+1.6)*48 bit-identical!
        let mut req2 = req.clone();
        req2["beats"][3]["crouch_m"] = json!(0.12);
        req2.as_object_mut().unwrap().remove("coupled_face");
        let mut req1_no_face = req.clone();
        req1_no_face.as_object_mut().unwrap().remove("coupled_face");
        let r1 = run_human_perform(&req1_no_face).unwrap();
        let r2 = run_human_perform(&req2).unwrap();
        let prefix_frames = ((0.6f64 + 1.6 + 1.0) * 48.0).round() as usize;
        assert_eq!(
            &r1["frames"].as_array().unwrap()[..=prefix_frames],
            &r2["frames"].as_array().unwrap()[..=prefix_frames],
            "editing beat 3 must not alter frames in beats 0..=2 (causal prefix determinism)"
        );
    }

    #[test]
    fn human_perform_adapts_cleanly_to_uphill_ramp_and_stepped_stairs_without_slip_or_penetration() {
        // 1. 12-degree uphill ramp over 1.80 m -> climbs ~0.382 m cleanly with zero slip & zero knee hyperextension!
        let ramp = run_human_perform(&json!({
            "op": "human_perform",
            "id": "ramp_climber",
            "fps": 48.0,
            "terrain": { "kind": "ramp", "slope_deg": 12.0, "start_s_m": 0.0 },
            "body": { "stature_m": 1.74, "preset": "athletic" },
            "beats": [
                { "kind": "walk", "duration_s": 2.2, "distance_m": 1.80, "posture": "confident" }
            ]
        }))
        .expect("ramp walk should succeed");
        assert_eq!(ramp["status"], "ok", "ramp checks={}", ramp["checks"]);
        let ramp_gain = ramp["checks"]["terrain_elevation_gain_m"].as_f64().unwrap();
        assert!(ramp_gain > 0.34 && ramp_gain < 0.42, "expected ~0.38m gain on 12 deg ramp, got {ramp_gain}");
        assert!(ramp["checks"]["max_stance_foot_slip_mm"].as_f64().unwrap() <= 5.0);
        assert!(ramp["checks"]["max_foot_ground_penetration_mm"].as_f64().unwrap() <= 1.0);
        assert_eq!(ramp["checks"]["knee_hyperextension_violations"], 0);

        // 2. Stepped staircase (15 cm riser, 30 cm tread over 1.50 m -> climbs 5 steps = 0.75 m cleanly!)
        let stairs = run_human_perform(&json!({
            "op": "human_perform",
            "id": "stair_climber",
            "fps": 48.0,
            "terrain": { "kind": "stairs", "riser_m": 0.15, "tread_m": 0.30, "start_s_m": 0.0 },
            "body": { "stature_m": 1.74, "preset": "adult_average" },
            "beats": [
                { "kind": "walk", "duration_s": 2.8, "distance_m": 1.50 }
            ]
        }))
        .expect("stair walk should succeed");
        assert_eq!(stairs["status"], "ok", "stairs checks={}", stairs["checks"]);
        let stair_gain = stairs["checks"]["terrain_elevation_gain_m"].as_f64().unwrap();
        assert!(stair_gain >= 0.59, "expected >= 0.60m gain on 5 stairs, got {stair_gain}");
        assert!(stairs["checks"]["max_stance_foot_slip_mm"].as_f64().unwrap() <= 5.0);
        assert!(stairs["checks"]["max_foot_ground_penetration_mm"].as_f64().unwrap() <= 1.0);
        assert!(stairs["checks"]["max_bone_length_drift_mm"].as_f64().unwrap() < 0.05);
        assert_eq!(stairs["checks"]["knee_hyperextension_violations"], 0);
    }

    #[test]
    fn human_perform_bow_beat_preserves_static_balance_and_zero_foot_slip() {
        let bow = run_human_perform(&json!({
            "op": "human_perform",
            "id": "aria_bow",
            "fps": 30.0,
            "body": { "stature_m": 1.72, "preset": "athletic" },
            "beats": [
                { "kind": "idle_breathe", "duration_s": 0.35, "posture": "confident" },
                { "kind": "bow", "duration_s": 1.8, "angle_deg": 30.0, "posture": "neutral" },
                { "kind": "idle_breathe", "duration_s": 0.45, "posture": "confident" }
            ]
        }))
        .expect("bow should succeed");
        assert_eq!(bow["status"], "ok", "bow checks={}", bow["checks"]);
        assert!(bow["checks"]["min_static_com_balance_margin_m"].as_f64().unwrap() > 0.02, "CoM must stay strictly inside feet during bow: {}", bow["checks"]);
        assert!(bow["checks"]["max_stance_foot_slip_mm"].as_f64().unwrap() <= 0.1);
        assert_eq!(bow["checks"]["knee_hyperextension_violations"], 0);
        let hps = bow["head_poses"].as_array().unwrap();
        let y0 = hps[0]["position_m"][1].as_f64().unwrap();
        let y_min = hps.iter().map(|hp| hp["position_m"][1].as_f64().unwrap()).fold(f64::INFINITY, f64::min);
        let y_end = hps.last().unwrap()["position_m"][1].as_f64().unwrap();
        assert!(y0 - y_min > 0.08, "bow must noticeably lower head height (drop={:.3}m)", y0 - y_min);
        assert!((y_end - y0).abs() < 0.02, "bow must recover smoothly to standing height");
    }

    #[test]
    fn human_perform_shrug_and_startle_recoil_preserve_balance_and_zero_slip() {
        for &(kind, dur) in &[("shrug", 1.8), ("startle_recoil", 1.6)] {
            let res = run_human_perform(&json!({
                "op": "human_perform",
                "id": format!("test_{kind}"),
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [
                    { "id": "prep", "kind": "idle_breathe", "duration_s": 0.35 },
                    { "id": "act", "kind": kind, "duration_s": dur },
                    { "id": "settle", "kind": "idle_breathe", "duration_s": 0.45 }
                ]
            }))
            .expect("acting beat must compile");
            assert_eq!(res["status"], "ok", "{kind} checks={}", res["checks"]);
            assert_eq!(res["checks"]["passed"], true);
            assert_eq!(res["checks"]["knee_hyperextension_violations"], 0);
            assert_eq!(res["checks"]["elbow_hyperextension_violations"], 0);
            assert!(res["checks"]["max_stance_foot_slip_mm"].as_f64().unwrap() <= 0.1);
            assert!(
                res["checks"]["min_static_com_balance_margin_m"].as_f64().unwrap() > 0.015,
                "{kind} CoM must stay safely inside feet: {}",
                res["checks"]
            );
        }
    }
}
