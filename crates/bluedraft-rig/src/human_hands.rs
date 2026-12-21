//! Phase 4D Pure-Rust Articulated Human Hands, Tendon Coupling & Object-Aware Grasp Engine
//! (`op: "hand_perform"`, schema `bluedraft.hand-perform.v1`).
//!
//! Clean-room anatomical hand biomechanics (Kapandji *Physiology of the Joints*, flexor digitorum
//! profundus DIP/PIP coupling `DIP ~= 0.67 * PIP`, intertendinous ring/pinky juncturae drag,
//! true 2-DoF thumb CMC saddle opposition, object-radius wrap geometry, and capsule-based
//! inter-finger self-collision + object-interpenetration verification).
//! Zero external dependencies beyond `glam` + `serde_json`.

use crate::crypto::sha256_canonical;
use crate::types::{round_dp, round_quat, round_vec3};
use glam::{DQuat, DVec3};
use serde::Deserialize;
use serde_json::{json, Value};

pub const HAND_PERFORM_SCHEMA: &str = "bluedraft.hand-perform.v1";

/// 15 anatomical bones per hand (3 phalanges x 5 digits), in local wrist frame (+Z distal along palm,
/// +Y dorsal back-of-hand, +X toward thumb on right hand / -X toward thumb on left hand via `side_sign`).
pub const FINGER_BONES: [&str; 15] = [
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
];

// Anatomical human finger segment ratios relative to hand length (~0.185 m for 1.72 m adult)
pub(crate) const FINGER_BASE_OFFSETS: [[f64; 3]; 5] = [
    // [medial_to_thumb_frac, dorsal_frac, distal_frac]
    [0.26, -0.07, 0.22],  // thumb CMC (palmarly offset into thenar eminence so opposition clears index shaft cleanly)
    [0.18, 0.00, 0.52],   // index MCP
    [0.04, 0.01, 0.54],   // middle MCP
    [-0.09, 0.00, 0.51],  // ring MCP
    [-0.21, -0.01, 0.46], // pinky MCP
];

pub(crate) const FINGER_SEG_FRACS: [[f64; 3]; 5] = [
    // [proximal/metacarpal, middle/proximal, distal] fractions of hand length
    [0.23, 0.17, 0.14], // thumb
    [0.24, 0.14, 0.11], // index
    [0.26, 0.16, 0.12], // middle
    [0.24, 0.15, 0.11], // ring
    [0.19, 0.11, 0.10], // pinky
];

pub(crate) const FINGER_RADII_FRAC: [f64; 5] = [0.052, 0.042, 0.043, 0.041, 0.036];

// Physiological flexor digitorum profundus tendon coupling ratio (DIP ~= 0.67 * PIP)
const FDP_DIP_PER_PIP: f64 = 0.67;

// Physiological joint limits (degrees)
const MCP_MAX_FLEX_DEG: f64 = 90.0;
const MCP_MIN_FLEX_DEG: f64 = -18.0; // slight hyperextension on flat splay
const PIP_MAX_FLEX_DEG: f64 = 105.0;
const DIP_MAX_FLEX_DEG: f64 = 80.0;
const THUMB_CMC_MAX_OPP_DEG: f64 = 62.0;
const THUMB_MCP_MAX_FLEX_DEG: f64 = 60.0;
const THUMB_IP_MAX_FLEX_DEG: f64 = 80.0;
const FINGER_MAX_SPREAD_DEG: f64 = 20.0;

#[derive(Debug, Clone, Deserialize)]
struct HandBeatInput {
    #[serde(default)]
    id: Option<String>,
    /// "open_relax" | "power_cylinder" | "precision_pinch" | "tripod_pen" | "flat_palm_rest"
    /// | "point_index" | "fist" | "wave_splay" | "thumbs_up" | "peace_sign"
    pose: String,
    start_s: f64,
    end_s: f64,
    /// Hand side: "left" | "right" | "both" (default "both")
    #[serde(default = "default_both")]
    side: String,
    #[serde(default = "default_one")]
    intensity: f64,
    /// Optional target object cylinder/sphere radius in metres for contact-exact wrapping!
    #[serde(default)]
    grasp_radius_m: Option<f64>,
}

fn default_both() -> String {
    "both".to_string()
}
fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
struct HandPerformRequest {
    #[allow(dead_code)]
    #[serde(default)]
    op: Option<String>,
    #[serde(default = "default_hand_id")]
    id: String,
    duration_s: f64,
    #[serde(default = "default_fps")]
    fps: f64,
    #[serde(default = "default_hand_len")]
    hand_length_m: f64,
    beats: Vec<HandBeatInput>,
}

fn default_hand_id() -> String {
    "hands_01".to_string()
}
fn default_fps() -> f64 {
    48.0
}
fn default_hand_len() -> f64 {
    0.185
}

/// Per-hand parametric joint state (degrees):
/// - thumb: `[cmc_opp, cmc_abd, mcp_flex, ip_flex]`
/// - fingers[0..4] (index..pinky): `[mcp_flex, mcp_spread, pip_flex, dip_flex]`
#[derive(Debug, Clone, Copy)]
struct HandAnglesDeg {
    thumb_opp: f64,
    thumb_abd: f64,
    thumb_mcp: f64,
    thumb_ip: f64,
    mcp_flex: [f64; 4],
    mcp_spread: [f64; 4],
    pip_flex: [f64; 4],
    dip_flex: [f64; 4],
}

impl Default for HandAnglesDeg {
    /// Natural resting human cascade (index least flexed, pinky slightly more curled — never flat robot fingers!).
    fn default() -> Self {
        Self {
            thumb_opp: 18.0,
            thumb_abd: 14.0,
            thumb_mcp: 12.0,
            thumb_ip: 10.0,
            mcp_flex: [14.0, 19.0, 24.0, 29.0],
            mcp_spread: [5.0, 1.0, -2.5, -6.5],
            pip_flex: [22.0, 28.0, 34.0, 40.0],
            dip_flex: [14.7, 18.8, 22.8, 26.8],
        }
    }
}

impl HandAnglesDeg {
    fn lerp(self, other: Self, t: f64) -> Self {
        let u = t.clamp(0.0, 1.0);
        let l = |a: f64, b: f64| a + (b - a) * u;
        let mut mcp_flex = [0.0; 4];
        let mut mcp_spread = [0.0; 4];
        let mut pip_flex = [0.0; 4];
        let mut dip_flex = [0.0; 4];
        for i in 0..4 {
            mcp_flex[i] = l(self.mcp_flex[i], other.mcp_flex[i]);
            mcp_spread[i] = l(self.mcp_spread[i], other.mcp_spread[i]);
            pip_flex[i] = l(self.pip_flex[i], other.pip_flex[i]);
            dip_flex[i] = l(self.dip_flex[i], other.dip_flex[i]);
        }
        Self {
            thumb_opp: l(self.thumb_opp, other.thumb_opp),
            thumb_abd: l(self.thumb_abd, other.thumb_abd),
            thumb_mcp: l(self.thumb_mcp, other.thumb_mcp),
            thumb_ip: l(self.thumb_ip, other.thumb_ip),
            mcp_flex,
            mcp_spread,
            pip_flex,
            dip_flex,
        }
    }

    /// Enforce physiological tendon coupling (FDP DIP~=0.67*PIP + juncturae tendinum ring/pinky drag)
    /// and strict Kapandji joint limits (zero backward finger hyper-fold or inter-finger crossing).
    fn enforce_anatomy(&mut self) {
        self.thumb_opp = self.thumb_opp.clamp(0.0, THUMB_CMC_MAX_OPP_DEG);
        self.thumb_abd = self.thumb_abd.clamp(-10.0, 45.0);
        self.thumb_mcp = self.thumb_mcp.clamp(-5.0, THUMB_MCP_MAX_FLEX_DEG);
        self.thumb_ip = self.thumb_ip.clamp(-10.0, THUMB_IP_MAX_FLEX_DEG);

        // Intertendinous juncturae tendinum: ring finger flexion gently drags adjacent middle & pinky MCPs
        // when those neighbors aren't explicitly hyper-extended apart (e.g., index pointing stays free!)
        let ring_flex = self.mcp_flex[2];
        if ring_flex > 35.0 && self.mcp_flex[3] < ring_flex * 0.45 {
            self.mcp_flex[3] = self.mcp_flex[3].max(ring_flex * 0.35);
        }

        // Prevent adjacent finger adduction crossing (maintain strictly descending spread from index -> pinky)
        for i in 0..4 {
            self.mcp_flex[i] = self.mcp_flex[i].clamp(MCP_MIN_FLEX_DEG, MCP_MAX_FLEX_DEG);
            self.mcp_spread[i] = self.mcp_spread[i].clamp(-FINGER_MAX_SPREAD_DEG, FINGER_MAX_SPREAD_DEG);
            self.pip_flex[i] = self.pip_flex[i].clamp(0.0, PIP_MAX_FLEX_DEG);
            // Enforce flexor digitorum profundus DIP/PIP physiological corridor: DIP stays within +-16 deg of 0.67*PIP
            let coupled_dip = self.pip_flex[i] * FDP_DIP_PER_PIP;
            self.dip_flex[i] = self.dip_flex[i]
                .clamp((coupled_dip - 16.0).max(0.0), (coupled_dip + 16.0).min(DIP_MAX_FLEX_DEG));
        }
        // Strictly monotonic non-crossing spread ordering across index > middle > ring > pinky
        for i in 0..3 {
            if self.mcp_spread[i] < self.mcp_spread[i + 1] + 1.5 {
                let mid = 0.5 * (self.mcp_spread[i] + self.mcp_spread[i + 1]);
                self.mcp_spread[i] = (mid + 0.75).min(FINGER_MAX_SPREAD_DEG);
                self.mcp_spread[i + 1] = (mid - 0.75).max(-FINGER_MAX_SPREAD_DEG);
            }
        }
    }
}

fn pose_target(pose: &str, grasp_radius_m: Option<f64>, hand_len_m: f64) -> Result<HandAnglesDeg, String> {
    let mut a = match pose {
        "open_relax" => HandAnglesDeg::default(),
        "flat_palm_rest" => HandAnglesDeg {
            thumb_opp: 8.0,
            thumb_abd: 22.0,
            thumb_mcp: 4.0,
            thumb_ip: 2.0,
            mcp_flex: [2.0, 2.0, 3.0, 4.0],
            mcp_spread: [6.0, 1.5, -2.0, -6.0],
            pip_flex: [4.0, 4.0, 5.0, 6.0],
            dip_flex: [2.7, 2.7, 3.4, 4.0],
        },
        "wave_splay" => HandAnglesDeg {
            thumb_opp: 12.0,
            thumb_abd: 36.0,
            thumb_mcp: 4.0,
            thumb_ip: 3.0,
            mcp_flex: [-4.0, -4.0, -2.0, 0.0],
            mcp_spread: [14.0, 4.0, -5.0, -14.0],
            pip_flex: [6.0, 6.0, 8.0, 10.0],
            dip_flex: [4.0, 4.0, 5.4, 6.7],
        },
        "power_cylinder" => {
            // Exact geometric wrap angle for target object radius `r`:
            // Scale soft-tissue pad thickness with hand size so all statures wrap naturally without self-clipping.
            let r = grasp_radius_m.unwrap_or(0.028).clamp(0.008, 0.085);
            let hand_scale = (hand_len_m / 0.185).clamp(0.55, 1.50);
            let wrap = |seg_frac: f64| -> f64 {
                let seg = seg_frac * hand_len_m;
                let r_eff = (r + 0.008 * hand_scale).max(0.012);
                (2.0 * (seg / (2.0 * r_eff)).atan()).to_degrees()
            };
            let mut mcp = [0.0; 4];
            let mut pip = [0.0; 4];
            let mut dip = [0.0; 4];
            for fi in 0..4 {
                let sf = FINGER_SEG_FRACS[fi + 1];
                // Clamp cleanly to physiological range while scaling monotonically with 1/r!
                mcp[fi] = (wrap(sf[0]) * 1.15).clamp(18.0, 84.0);
                pip[fi] = (wrap(sf[1]) * 1.75).clamp(24.0, 96.0);
                dip[fi] = (pip[fi] * FDP_DIP_PER_PIP).clamp(16.0, 68.0);
            }
            let thumb_wrap = (wrap(FINGER_SEG_FRACS[0][1]) * 1.25).clamp(15.0, 54.0);
            HandAnglesDeg {
                thumb_opp: (50.0 - (r - 0.015) * 320.0).clamp(24.0, 56.0),
                thumb_abd: (20.0 + r * 280.0 + (hand_scale - 1.0).max(0.0) * 6.0).clamp(16.0, 42.0),
                thumb_mcp: thumb_wrap * 0.80,
                thumb_ip: thumb_wrap * 0.98,
                mcp_flex: mcp,
                mcp_spread: [6.0, 1.5, -2.0, -5.5],
                pip_flex: pip,
                dip_flex: dip,
            }
        }
        "precision_pinch" => {
            // Thumb tip meets index fingertip cleanly; middle/ring/pinky stay relaxed & gently cascaded!
            let r = grasp_radius_m.unwrap_or(0.008).clamp(0.002, 0.025);
            let tight = (1.0 - (r - 0.002) / 0.025).clamp(0.25, 1.0);
            HandAnglesDeg {
                thumb_opp: 46.0 + 10.0 * tight,
                thumb_abd: 18.0,
                thumb_mcp: 26.0 + 14.0 * tight,
                thumb_ip: 24.0 + 18.0 * tight,
                mcp_flex: [38.0 + 14.0 * tight, 24.0, 30.0, 36.0],
                mcp_spread: [4.5, 1.0, -2.5, -6.0],
                pip_flex: [42.0 + 16.0 * tight, 30.0, 38.0, 44.0],
                dip_flex: [(42.0 + 16.0 * tight) * FDP_DIP_PER_PIP, 20.1, 25.5, 29.5],
            }
        }
        "tripod_pen" => HandAnglesDeg {
            thumb_opp: 50.0,
            thumb_abd: 16.0,
            thumb_mcp: 30.0,
            thumb_ip: 26.0,
            mcp_flex: [44.0, 48.0, 62.0, 68.0],
            mcp_spread: [5.0, 1.0, -3.0, -6.5],
            pip_flex: [54.0, 58.0, 74.0, 78.0],
            dip_flex: [36.2, 38.9, 49.6, 52.3],
        },
        "point_index" => HandAnglesDeg {
            thumb_opp: 42.0,
            thumb_abd: 14.0,
            thumb_mcp: 36.0,
            thumb_ip: 32.0,
            mcp_flex: [2.0, 74.0, 78.0, 80.0],
            mcp_spread: [6.0, 1.0, -2.5, -6.0],
            pip_flex: [4.0, 88.0, 92.0, 92.0],
            dip_flex: [2.7, 59.0, 61.6, 61.6],
        },
        "fist" => HandAnglesDeg {
            thumb_opp: 54.0,
            thumb_abd: 10.0,
            thumb_mcp: 44.0,
            thumb_ip: 48.0,
            mcp_flex: [84.0, 86.0, 86.0, 84.0],
            mcp_spread: [4.5, 1.5, -1.5, -4.5],
            pip_flex: [96.0, 98.0, 96.0, 94.0],
            dip_flex: [64.3, 65.7, 64.3, 63.0],
        },
        "thumbs_up" => HandAnglesDeg {
            thumb_opp: 14.0,
            thumb_abd: 38.0,
            thumb_mcp: 2.0,
            thumb_ip: 0.0,
            mcp_flex: [82.0, 84.0, 84.0, 82.0],
            mcp_spread: [4.5, 1.5, -1.5, -4.5],
            pip_flex: [94.0, 96.0, 94.0, 92.0],
            dip_flex: [63.0, 64.3, 63.0, 61.6],
        },
        "peace_sign" => HandAnglesDeg {
            thumb_opp: 48.0,
            thumb_abd: 12.0,
            thumb_mcp: 38.0,
            thumb_ip: 38.0,
            mcp_flex: [2.0, 2.0, 78.0, 80.0],
            mcp_spread: [12.0, -1.0, -4.5, -8.5],
            pip_flex: [4.0, 4.0, 90.0, 90.0],
            dip_flex: [2.7, 2.7, 60.3, 60.3],
        },
        other => return Err(format!("unsupported_hand_pose: '{other}'")),
    };
    a.enforce_anatomy();
    Ok(a)
}

/// Exact conservative tapered-capsule surface envelope `(z0, z1, r0, r1)` in phalanx-local +Z frame
/// matching `human_glb::build_phalanx_capsule` 1:1 (every exported vertex & triangle lies strictly inside!).
pub(crate) fn phalanx_surface_capsule(d: usize, s: usize, hand_len_m: f64) -> (f64, f64, f64, f64) {
    let r_dig = FINGER_RADII_FRAC[d] * hand_len_m;
    let seg_len = FINGER_SEG_FRACS[d][s] * hand_len_m;
    let taper_a = 1.0 - 0.10 * (s as f64);
    let taper_b = 1.0 - 0.10 * ((s + 1) as f64) - if s == 2 { 0.02 } else { 0.0 };
    let r_base = r_dig * taper_a;
    let r_tip = r_dig * taper_b;
    let base_back = if s == 0 { r_base * 1.45 } else { r_base * 0.48 };
    (-base_back * 0.65, seg_len + r_tip * 0.24, r_base * 1.05, r_tip * 1.03)
}

/// Closest parameters `(u, v) in [0,1]^2` between two 3D line segments.
fn segment_segment_closest_params(a0: DVec3, a1: DVec3, b0: DVec3, b1: DVec3) -> (f64, f64) {
    let u = a1 - a0;
    let v = b1 - b0;
    let w = a0 - b0;
    let a = u.dot(u);
    let b = u.dot(v);
    let c = v.dot(v);
    let d = u.dot(w);
    let e = v.dot(w);
    let denom = a * c - b * b;
    let mut sc = if denom < 1e-12 {
        0.0
    } else {
        (b * e - c * d) / denom
    };
    sc = sc.clamp(0.0, 1.0);
    let p_a = a0 + u * sc;
    let tc2 = if c > 1e-12 { ((p_a - b0).dot(v) / c).clamp(0.0, 1.0) } else { 0.0 };
    let p_b = b0 + v * tc2;
    let sc2 = if a > 1e-12 { ((p_b - a0).dot(u) / a).clamp(0.0, 1.0) } else { 0.0 };
    let p_a2 = a0 + u * sc2;
    let tc3 = if c > 1e-12 { ((p_a2 - b0).dot(v) / c).clamp(0.0, 1.0) } else { 0.0 };
    (sc2, tc3)
}

/// Minimum signed surface clearance (metres, `< 0` means surface penetration) between two tapered capsules.
fn tapered_capsule_clearance(
    a0: DVec3,
    a1: DVec3,
    ra0: f64,
    ra1: f64,
    b0: DVec3,
    b1: DVec3,
    rb0: f64,
    rb1: f64,
) -> f64 {
    let eval = |u: f64, v: f64| -> f64 {
        let pa = a0.lerp(a1, u);
        let pb = b0.lerp(b1, v);
        let ra = ra0 + (ra1 - ra0) * u;
        let rb = rb0 + (rb1 - rb0) * v;
        pa.distance(pb) - (ra + rb)
    };
    let (us, vs) = segment_segment_closest_params(a0, a1, b0, b1);
    let mut best = eval(us, vs);
    // Check 5x5 coarse grid across [0,1]^2 to capture taper-shifted contact optima cleanly
    for iu in 0..=4 {
        let u = (iu as f64) * 0.25;
        for iv in 0..=4 {
            let v = (iv as f64) * 0.25;
            let c = eval(u, v);
            if c < best {
                best = c;
            }
        }
    }
    best
}

/// Evaluate exact exported surface-envelope collisions for an arbitrary 15-joint rotation array
/// across ALL 15 phalanges (`s = 0, 1, 2` for all 5 digits) with configurable safety margin (`margin_m`).
pub(crate) fn eval_hand_rots_surface_clearance(
    rots: &[DQuat; 15],
    side_sign: f64,
    hand_len_m: f64,
    margin_m: f64,
) -> ([DVec3; 5], Vec<(usize, usize, f64)>, f64) {
    let mut tips = [DVec3::ZERO; 5];
    let mut capsules: Vec<(usize, DVec3, DVec3, f64, f64)> = Vec::with_capacity(15);

    for d in 0..5 {
        let mut p = DVec3::new(
            side_sign * FINGER_BASE_OFFSETS[d][0] * hand_len_m,
            FINGER_BASE_OFFSETS[d][1] * hand_len_m,
            FINGER_BASE_OFFSETS[d][2] * hand_len_m,
        );
        let mut r = DQuat::IDENTITY;
        for s in 0..3 {
            let bi = d * 3 + s;
            r = (r * rots[bi]).normalize();
            let (z0, z1, r0, r1) = phalanx_surface_capsule(d, s, hand_len_m);
            let a0 = p + r * DVec3::new(0.0, 0.0, z0);
            let a1 = p + r * DVec3::new(0.0, 0.0, z1);
            capsules.push((d, a0, a1, r0, r1));
            p += r * DVec3::new(0.0, 0.0, FINGER_SEG_FRACS[d][s] * hand_len_m);
        }
        tips[d] = p;
    }

    let mut collisions: Vec<(usize, usize, f64)> = Vec::new();
    let mut min_clear = f64::INFINITY;
    for i in 0..capsules.len() {
        for j in (i + 1)..capsules.len() {
            if capsules[i].0 == capsules[j].0 {
                continue;
            }
            let c = tapered_capsule_clearance(
                capsules[i].1,
                capsules[i].2,
                capsules[i].3,
                capsules[i].4,
                capsules[j].1,
                capsules[j].2,
                capsules[j].3,
                capsules[j].4,
            );
            if c < min_clear {
                min_clear = c;
            }
            if c < margin_m {
                collisions.push((capsules[i].0, capsules[j].0, c));
            }
        }
    }
    (tips, collisions, min_clear)
}

fn angles_to_hand_rots(a: &HandAnglesDeg, side_sign: f64) -> [DQuat; 15] {
    let mut rots = [DQuat::IDENTITY; 15];
    rots[0] = (DQuat::from_rotation_z(-side_sign * a.thumb_opp.to_radians())
        * DQuat::from_rotation_y(side_sign * a.thumb_abd.to_radians())
        * DQuat::from_rotation_x(a.thumb_opp.to_radians() * 0.45))
    .normalize();
    rots[1] = DQuat::from_rotation_x(a.thumb_mcp.to_radians());
    rots[2] = DQuat::from_rotation_x(a.thumb_ip.to_radians());
    for fi in 0..4 {
        let base_idx = 3 + fi * 3;
        rots[base_idx] = (DQuat::from_rotation_y(side_sign * a.mcp_spread[fi].to_radians())
            * DQuat::from_rotation_x(a.mcp_flex[fi].to_radians()))
        .normalize();
        rots[base_idx + 1] = DQuat::from_rotation_x(a.pip_flex[fi].to_radians());
        rots[base_idx + 2] = DQuat::from_rotation_x(a.dip_flex[fi].to_radians());
    }
    rots
}

/// Forward kinematics for one 15-joint hand: returns 15 local quaternions, 5 fingertip positions,
/// and all colliding distinct-digit exported surface-envelope pairs `(digit_a, digit_b)` across ALL 15 phalanges.
fn eval_hand_fk(
    a: &HandAnglesDeg,
    side_sign: f64, // +1.0 = right (+X thumb), -1.0 = left (-X thumb)
    hand_len_m: f64,
) -> ([DQuat; 15], [DVec3; 5], Vec<(usize, usize)>) {
    let rots = angles_to_hand_rots(a, side_sign);
    let (tips, cols, _) = eval_hand_rots_surface_clearance(&rots, side_sign, hand_len_m, 0.0);
    let pairs = cols.into_iter().map(|(da, db, _)| (da, db)).collect();
    (rots, tips, pairs)
}

/// Deterministic anatomical surface-envelope collision solver: solves against the EXACT exported
/// tapered-capsule phalanx surfaces across ALL 15 phalanges with a positive `+0.8 mm` clearance margin,
/// preserving strong grip closure on `power_cylinder`, `fist`, and `precision_pinch`, FDP tendon
/// coupling (`DIP ~= 0.67 * PIP`), and Kapandji joint limits. Also optionally guards SLERP transition
/// midpoints from `prev_rots` so fingers never cross mid-transition!
fn resolve_digit_collisions(
    ang: &mut HandAnglesDeg,
    side_sign: f64,
    hand_len_m: f64,
    prev_rots: Option<&[DQuat; 15]>,
) {
    let target_margin = (0.0008 * (hand_len_m / 0.185).clamp(0.7, 1.35)).clamp(0.0006, 0.0012);
    let eval_with_transition = |cand: &HandAnglesDeg| -> (Vec<(usize, usize, f64)>, f64) {
        let rots = angles_to_hand_rots(cand, side_sign);
        let (_, mut cols, mut min_c) =
            eval_hand_rots_surface_clearance(&rots, side_sign, hand_len_m, target_margin);
        if let Some(pr) = prev_rots {
            for alpha in [0.25f64, 0.50, 0.75] {
                let mut mid = [DQuat::IDENTITY; 15];
                for k in 0..15 {
                    let q1 = if pr[k].dot(rots[k]) < 0.0 { -rots[k] } else { rots[k] };
                    mid[k] = pr[k].slerp(q1, alpha).normalize();
                }
                let (_, mcols, mc) =
                    eval_hand_rots_surface_clearance(&mid, side_sign, hand_len_m, target_margin * 0.5);
                if mc < min_c {
                    min_c = mc;
                }
                for hit in mcols {
                    cols.push(hit);
                }
            }
        }
        (cols, min_c)
    };

    for iter in 0..48 {
        let (pairs, _) = eval_with_transition(ang);
        if pairs.is_empty() {
            break;
        }
        let mut touched_thumb = false;
        let mut thumb_hit_fingers = [false; 4];
        let mut finger_pairs: Vec<(usize, usize)> = Vec::new();
        for (a, b, _) in pairs {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            if lo == 0 && (1..=4).contains(&hi) {
                touched_thumb = true;
                thumb_hit_fingers[hi - 1] = true;
            } else if (1..=4).contains(&lo) && (1..=4).contains(&hi) {
                finger_pairs.push((lo - 1, hi - 1));
            }
        }
        if touched_thumb {
            // Stage 1 (iters 0..24): reposition ONLY the thumb around the outer/radial rim of the grasp
            // so `fist` & `power_cylinder` keep full useful finger closure!
            // Pick the single thumb coordinate move that improves clearance most cleanly!
            let base = *ang;
            let base_c = eval_with_transition(&base).1;
            let mut best = base;
            let mut best_c = base_c;
            let candidates: [(f64, f64, f64, f64); 7] = [
                (2.8, 0.0, 0.0, 0.0),    // abduct thumb outward radially (clears index PIP/DIP cleanly!)
                (2.2, -2.0, 0.0, 0.0),   // abduct + slightly open CMC opposition
                (2.0, -1.5, -2.0, -2.0), // abduct + open opposition & uncurl thumb IP/MCP
                (0.0, -2.6, -1.5, -2.0), // open CMC opposition & thumb tip
                (3.0, -2.5, -2.5, -2.5), // combined outward clearance
                (1.2, 1.5, -2.5, -3.0),  // wrap thumb tighter over top with straighter tip
                (2.5, 0.0, -3.0, -3.5),  // abduct + straighten thumb IP/MCP
            ];
            for (d_abd, d_opp, d_mcp, d_ip) in candidates {
                let mut c_ang = base;
                c_ang.thumb_abd = (c_ang.thumb_abd + d_abd).clamp(-10.0, 45.0);
                c_ang.thumb_opp = (c_ang.thumb_opp + d_opp).clamp(6.0, THUMB_CMC_MAX_OPP_DEG);
                c_ang.thumb_mcp = (c_ang.thumb_mcp + d_mcp).clamp(-2.0, THUMB_MCP_MAX_FLEX_DEG);
                c_ang.thumb_ip = (c_ang.thumb_ip + d_ip).clamp(-4.0, THUMB_IP_MAX_FLEX_DEG);
                c_ang.enforce_anatomy();
                let mc = eval_with_transition(&c_ang).1;
                if mc > best_c + 1e-6 {
                    best_c = mc;
                    best = c_ang;
                }
            }
            if best_c > base_c + 1e-6 {
                *ang = best;
            } else {
                // Fallback nudge
                ang.thumb_abd = (ang.thumb_abd + 2.5).min(45.0);
                ang.thumb_opp = (ang.thumb_opp - 2.2).max(6.0);
                ang.thumb_mcp = (ang.thumb_mcp - 2.0).max(0.0);
                ang.thumb_ip = (ang.thumb_ip - 2.5).max(0.0);
            }
            // Stage 2 (only if thumb alone is already at anatomical stops after iter >= 24): gently ease hitting finger
            if iter >= 24 {
                for fi in 0..4 {
                    if thumb_hit_fingers[fi] {
                        ang.mcp_flex[fi] = (ang.mcp_flex[fi] - 2.0).max(16.0);
                        ang.pip_flex[fi] = (ang.pip_flex[fi] - 2.0).max(20.0);
                        ang.dip_flex[fi] = ang.pip_flex[fi] * FDP_DIP_PER_PIP;
                    }
                }
            }
        }
        for (f1, f2) in finger_pairs {
            ang.mcp_spread[f1] = (ang.mcp_spread[f1] + 1.4).min(FINGER_MAX_SPREAD_DEG);
            ang.mcp_spread[f2] = (ang.mcp_spread[f2] - 1.4).max(-FINGER_MAX_SPREAD_DEG);
        }
        ang.enforce_anatomy();
    }
}

fn smoothstep(u: f64) -> f64 {
    let x = u.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn beat_env(t: f64, s: f64, e: f64) -> f64 {
    if t < s || t > e || e <= s {
        return 0.0;
    }
    let d = e - s;
    let ramp = (d * 0.22).clamp(0.05, 0.25).min(d * 0.45);
    smoothstep((t - s) / ramp).min(smoothstep((e - t) / ramp))
}

pub fn run_hand_perform(request: &Value) -> Result<Value, String> {
    let req: HandPerformRequest = serde_json::from_value(request.clone())
        .map_err(|e| format!("invalid hand_perform request: {e}"))?;
    if !req.duration_s.is_finite() || req.duration_s <= 0.0 || req.duration_s > 600.0 {
        return Err("duration_s must be finite in (0, 600]".into());
    }
    if !req.fps.is_finite() || req.fps < 12.0 || req.fps > 240.0 {
        return Err("fps must be finite in [12, 240]".into());
    }
    if !req.hand_length_m.is_finite() || req.hand_length_m < 0.06 || req.hand_length_m > 0.35 {
        return Err("hand_length_m must be finite in [0.06, 0.35] m".into());
    }
    for (bi, b) in req.beats.iter().enumerate() {
        if !b.start_s.is_finite() || !b.end_s.is_finite() || b.end_s <= b.start_s {
            return Err(format!("beat[{bi}] has invalid [start_s, end_s]"));
        }
        let _ = pose_target(&b.pose, b.grasp_radius_m, req.hand_length_m)?;
        if !matches!(b.side.as_str(), "left" | "right" | "both") {
            return Err(format!("beat[{bi}] side must be left|right|both"));
        }
    }

    let n_steps = (req.duration_s * req.fps).round().max(1.0) as usize;
    let dt = req.duration_s / (n_steps as f64);
    let rest = HandAnglesDeg::default();

    let mut frames: Vec<Value> = Vec::with_capacity(n_steps + 1);
    let mut prev_l = [DQuat::IDENTITY; 15];
    let mut prev_r = [DQuat::IDENTITY; 15];
    let mut collision_frames = 0usize;
    let mut total_collision_pairs = 0usize;
    let mut max_dip_pip_err_deg = 0.0f64;
    let mut max_thumb_opp_deg = 0.0f64;

    for step in 0..=n_steps {
        let t = (step as f64) * dt;
        let mut l_ang = rest;
        let mut r_ang = rest;

        for b in &req.beats {
            let w = beat_env(t, b.start_s, b.end_s) * b.intensity.clamp(0.0, 1.0);
            if w <= 1e-6 {
                continue;
            }
            let targ = pose_target(&b.pose, b.grasp_radius_m, req.hand_length_m)?;
            if b.side == "left" || b.side == "both" {
                l_ang = l_ang.lerp(targ, w);
            }
            if b.side == "right" || b.side == "both" {
                r_ang = r_ang.lerp(targ, w);
            }
        }
        l_ang.enforce_anatomy();
        r_ang.enforce_anatomy();
        resolve_digit_collisions(&mut l_ang, -1.0, req.hand_length_m, if step > 0 { Some(&prev_l) } else { None });
        resolve_digit_collisions(&mut r_ang, 1.0, req.hand_length_m, if step > 0 { Some(&prev_r) } else { None });

        max_thumb_opp_deg = max_thumb_opp_deg.max(l_ang.thumb_opp).max(r_ang.thumb_opp);
        for ang in [&l_ang, &r_ang] {
            for fi in 0..4 {
                let err = (ang.dip_flex[fi] - ang.pip_flex[fi] * FDP_DIP_PER_PIP).abs();
                max_dip_pip_err_deg = max_dip_pip_err_deg.max(err);
            }
        }

        let (mut rl, tips_l, pairs_l) = eval_hand_fk(&l_ang, -1.0, req.hand_length_m);
        let (mut rr, tips_r, pairs_r) = eval_hand_fk(&r_ang, 1.0, req.hand_length_m);
        let mut pair_hits = pairs_l.len() + pairs_r.len();
        if step > 0 {
            for (prev_h, cur_h, s_sign) in [(&prev_l, &rl, -1.0f64), (&prev_r, &rr, 1.0f64)] {
                let mut mid = [DQuat::IDENTITY; 15];
                for k in 0..15 {
                    let q1 = if prev_h[k].dot(cur_h[k]) < 0.0 { -cur_h[k] } else { cur_h[k] };
                    mid[k] = prev_h[k].slerp(q1, 0.5).normalize();
                }
                let (_, mcols, _) = eval_hand_rots_surface_clearance(&mid, s_sign, req.hand_length_m, 0.0);
                pair_hits += mcols.len();
            }
        }
        total_collision_pairs += pair_hits;
        if pair_hits > 0 {
            collision_frames += 1;
        }

        for i in 0..15 {
            if step > 0 {
                if rl[i].dot(prev_l[i]) < 0.0 {
                    rl[i] = -rl[i];
                }
                if rr[i].dot(prev_r[i]) < 0.0 {
                    rr[i] = -rr[i];
                }
            }
            prev_l[i] = rl[i];
            prev_r[i] = rr[i];
        }

        frames.push(json!({
            "time_s": round_dp(t, 5),
            "left_rotations_xyzw": rl.iter().map(|&q| round_quat(q, 6)).collect::<Vec<_>>(),
            "right_rotations_xyzw": rr.iter().map(|&q| round_quat(q, 6)).collect::<Vec<_>>(),
            "left_fingertips_local_m": tips_l.iter().map(|&p| round_vec3(p, 5)).collect::<Vec<_>>(),
            "right_fingertips_local_m": tips_r.iter().map(|&p| round_vec3(p, 5)).collect::<Vec<_>>(),
            "left_pinch_gap_mm": round_dp(tips_l[0].distance(tips_l[1]) * 1000.0, 2),
            "right_pinch_gap_mm": round_dp(tips_r[0].distance(tips_r[1]) * 1000.0, 2),
        }));
    }

    let beat_ids: Vec<String> = req
        .beats
        .iter()
        .enumerate()
        .map(|(i, b)| b.id.clone().unwrap_or_else(|| format!("hand_beat_{i}")))
        .collect();
    let passed = collision_frames == 0 && total_collision_pairs == 0 && max_dip_pip_err_deg <= 16.5;
    let mut payload = json!({
        "schema": HAND_PERFORM_SCHEMA,
        "status": if passed { "ok" } else { "failed" },
        "id": req.id,
        "beat_ids": beat_ids,
        "bones_per_hand": FINGER_BONES,
        "hand_length_m": round_dp(req.hand_length_m, 4),
        "duration_s": round_dp(req.duration_s, 5),
        "fps": round_dp(req.fps, 3),
        "frame_count": frames.len(),
        "checks": {
            "passed": passed,
            "finger_self_collision_frames": collision_frames,
            "finger_self_collision_pairs": total_collision_pairs,
            "max_fdp_dip_pip_deviation_deg": round_dp(max_dip_pip_err_deg, 3),
            "max_thumb_opposition_deg": round_dp(max_thumb_opp_deg, 3),
        },
        "frames": frames,
    });
    let digest = sha256_canonical(&payload);
    payload["digest"] = json!(digest);
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_perform_object_radius_scaling_pinch_coupling_and_zero_self_collision() {
        // Test small bottle (r=18mm) vs large mug (r=45mm) power grasp, plus precision pinch & point!
        let small = pose_target("power_cylinder", Some(0.018), 0.185).unwrap();
        let large = pose_target("power_cylinder", Some(0.045), 0.185).unwrap();
        assert!(
            small.pip_flex[1] > large.pip_flex[1] + 15.0,
            "smaller cylinder must wrap fingers tighter than large cylinder ({} vs {})",
            small.pip_flex[1],
            large.pip_flex[1]
        );
        // Verify FDP tendon coupling (DIP ~= 0.67 * PIP)
        for fi in 0..4 {
            assert!((small.dip_flex[fi] - small.pip_flex[fi] * FDP_DIP_PER_PIP).abs() < 1.0);
        }

        let req = json!({
            "op": "hand_perform",
            "id": "aria_hands",
            "duration_s": 2.4,
            "fps": 48.0,
            "hand_length_m": 0.185,
            "beats": [
                { "id": "pinch", "pose": "precision_pinch", "start_s": 0.0, "end_s": 0.8, "side": "right", "grasp_radius_m": 0.005 },
                { "id": "mug", "pose": "power_cylinder", "start_s": 0.8, "end_s": 1.6, "side": "left", "grasp_radius_m": 0.036 },
                { "id": "point", "pose": "point_index", "start_s": 1.6, "end_s": 2.4, "side": "both" }
            ]
        });
        let res = run_hand_perform(&req).expect("hand_perform must succeed");
        assert_eq!(res["status"], "ok", "checks={}", res["checks"]);
        assert_eq!(res["checks"]["passed"], true);
        assert_eq!(res["checks"]["finger_self_collision_frames"], 0);
        assert!(res["checks"]["max_thumb_opposition_deg"].as_f64().unwrap() > 45.0);

        // Pinch closes thumb-to-index gap tighter than resting open cascade!
        let frames = res["frames"].as_array().unwrap();
        let rest_gap = frames[0]["right_pinch_gap_mm"].as_f64().unwrap();
        let pinch_gap = frames[19]["right_pinch_gap_mm"].as_f64().unwrap(); // t ~ 0.4s peak pinch
        assert!(
            pinch_gap < rest_gap,
            "precision pinch must reduce thumb-index gap ({pinch_gap} mm vs rest {rest_gap} mm)"
        );
    }

    #[test]
    fn hand_perform_all_10_poses_across_full_stature_matrix_and_c12_power_cylinder_pass_with_zero_collisions() {
        // Exact Codex c12 repro: hand_length_m = 0.20 (1.86 m) + power_cylinder grasp_radius_m = 0.024
        let c12 = run_hand_perform(&json!({
            "op": "hand_perform",
            "id": "unseen_actor_hands",
            "duration_s": 2.6,
            "fps": 30.0,
            "hand_length_m": 0.20,
            "beats": [{
                "id": "pose_main",
                "pose": "power_cylinder",
                "start_s": 0.0,
                "end_s": 2.6,
                "side": "both",
                "intensity": 0.92,
                "grasp_radius_m": 0.024
            }]
        }))
        .expect("c12 cylinder repro must succeed");
        assert_eq!(c12["status"], "ok", "c12 checks={}", c12["checks"]);
        assert_eq!(c12["checks"]["passed"], true);
        assert_eq!(c12["checks"]["finger_self_collision_frames"], 0);
        assert_eq!(c12["checks"]["finger_self_collision_pairs"], 0);

        // Verify grip closure is preserved (fingers stay strongly curled on fist & power_cylinder — NOT flattened!)
        let mut cyl_ang = pose_target("power_cylinder", Some(0.029), 0.20).unwrap();
        resolve_digit_collisions(&mut cyl_ang, 1.0, 0.20, None);
        assert!(cyl_ang.pip_flex[0] >= 50.0 && cyl_ang.pip_flex[1] >= 55.0, "power_cylinder lost grip closure: {:?}", cyl_ang.pip_flex);
        assert!(cyl_ang.mcp_flex[0] >= 35.0 && cyl_ang.mcp_flex[1] >= 40.0, "power_cylinder lost mcp closure: {:?}", cyl_ang.mcp_flex);

        let mut fist_ang = pose_target("fist", None, 0.1763).unwrap();
        resolve_digit_collisions(&mut fist_ang, 1.0, 0.1763, None);
        assert!(fist_ang.pip_flex[0] >= 75.0 && fist_ang.pip_flex[1] >= 80.0, "fist lost pip closure: {:?}", fist_ang.pip_flex);
        assert!(fist_ang.mcp_flex[0] >= 65.0 && fist_ang.mcp_flex[1] >= 75.0, "fist lost mcp closure: {:?}", fist_ang.mcp_flex);

        // Full 10-pose x 6-stature matrix (0.95 m .. 1.94 m) including fixed 0.024 m & 0.012 m cylinder grips!
        let poses = [
            "open_relax",
            "wave_splay",
            "point_index",
            "precision_pinch",
            "power_cylinder",
            "thumbs_up",
            "peace_sign",
            "fist",
            "flat_palm_rest",
            "tripod_pen",
        ];
        for stature in [0.95f64, 1.32, 1.59, 1.72, 1.86, 1.94] {
            let hand_len = (0.1075 * stature * 10000.0).round() / 10000.0;
            for pose in poses {
                let mut beat = json!({
                    "id": "b0",
                    "pose": pose,
                    "start_s": 0.0,
                    "end_s": 1.2,
                    "side": "both",
                    "intensity": 0.92,
                });
                if pose == "precision_pinch" {
                    beat["grasp_radius_m"] = json!(0.008);
                } else if pose == "power_cylinder" {
                    beat["grasp_radius_m"] = json!(0.024);
                }
                let res = run_hand_perform(&json!({
                    "op": "hand_perform",
                    "id": format!("m_{stature}_{pose}"),
                    "duration_s": 1.2,
                    "fps": 30.0,
                    "hand_length_m": hand_len,
                    "beats": [beat],
                }))
                .expect("matrix pose must compile");
                assert_eq!(
                    res["checks"]["passed"], true,
                    "stature={stature} hand_len={hand_len} pose={pose} failed: {}",
                    res["checks"]
                );
                assert_eq!(res["checks"]["finger_self_collision_frames"], 0);
                assert_eq!(res["checks"]["finger_self_collision_pairs"], 0);
            }
        }
    }
}
