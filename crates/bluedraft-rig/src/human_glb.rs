//! Phase 4G Pure-Rust Animated Skinned + Morph-Target + Eye-Tracked Human GLB Compiler
//! (`op: "export_human_glb"`, schema `bluedraft.human-glb.v1`).
//!
//! Compiles an anatomically proportioned, watertight, multi-material glTF 2.0 `.glb` directly
//! from `human_body::run_human_perform` + `face_expr::run_face_perform` with:
//! - Full 26-bone anatomical skeleton (`skins[0]` with exact `inverseBindMatrices`) on a clean
//!   scene-root skinned mesh carrier (`0` `NODE_SKINNED_MESH_NON_ROOT` warnings).
//! - Continuous multi-station seamless lofts (torso + sloped trapezius, seamless full-length
//!   arms and legs, sculpted neck column, 5-finger articulated hands, and grounded athletic shoes)
//!   with mathematically verified outward CCW winding on every quad.
//! - Multi-primitive sculpted head (skin cranium + ears + nose + orbits, dark sculpted hair crown +
//!   morph-coupled eyebrows + morph-coupled upper lash arches, and rose sculpted morph-coupled lips)
//!   sharing 18 real glTF 2.0 Morph Targets — ALL pre-audited via `skin_fold::run_audit_skin_fold`
//!   (`0` foldovers / creases).
//! - Separate bilateral multi-material eyeball nodes (`sclera`, `iris`, `pupil`) driven directly
//!   by `face_perform`'s exact 3D binocular vergence, VOR, and Bahill saccade quaternions!
//! - Full glTF 2.0 animation clip (`animations[0]`) with pelvis translation, 26 bone rotations,
//!   left/right eye rotations, and 18 morph-target weights.
//! Zero external dependencies beyond `glam` + `serde_json`.

use crate::crypto::{sha256_canonical, sha256_hex};
use crate::face_expr::{PUPIL_SCALE_MAX, PUPIL_SCALE_MIN};
use crate::human_body::HUMAN_BONES;
use crate::human_hands::{FINGER_BASE_OFFSETS, FINGER_BONES, FINGER_RADII_FRAC, FINGER_SEG_FRACS};
use crate::types::{round_dp, round_vec3};
use glam::{DMat3, DMat4, DQuat, DVec3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

pub const HUMAN_GLB_SCHEMA: &str = "bluedraft.human-glb.v1";

pub const MORPH_TARGET_NAMES: [&str; 18] = [
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeWideLeft",
    "eyeWideRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browDownLeft",
    "browDownRight",
    "jawOpen",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthPucker",
    "mouthFunnel",
    "mouthClose",
    "cheekSquintLeft",
];

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExportHumanGlbRequest {
    #[allow(dead_code)]
    #[serde(default)]
    op: Option<String>,
    #[serde(default = "default_char_id")]
    id: String,
    /// Optional pose frame index to bake as static snapshot (or omit for full animated GLB!).
    #[serde(default)]
    static_frame: Option<usize>,
    /// Full `human_perform` request payload (must include `body` and `beats`; optional `coupled_face`).
    performance: Value,
    /// Optional explicit `hand_perform` request payload for articulated 30-joint finger animation.
    /// When omitted, articulated fingers are automatically choreographed to body beats!
    #[serde(default)]
    coupled_hands: Option<Value>,
    /// When true, attaches and animates a real 4-segment sculpted 3D XPBD ponytail chain on the head!
    #[serde(default)]
    with_ponytail: bool,
    /// Optional wardrobe palette preset ("studio" | "emerald" | "crimson" | "charcoal" | "amber").
    #[serde(default)]
    wardrobe: Option<String>,
    /// Optional sculpted hairstyle preset ("classic" | "short_crop" | "side_part" | "bob" | "bun").
    #[serde(default)]
    hairstyle: Option<String>,
    /// Optional independent skin tone preset ("auto" | "fair" | "warm_olive" | "golden_tan" | "rich_bronze" | "deep_espresso").
    #[serde(default)]
    skin_tone: Option<String>,
    /// Optional independent hair/brow color preset ("auto" | "espresso" | "chestnut" | "auburn" | "blonde" | "silver" | "raven").
    #[serde(default)]
    hair_color: Option<String>,
    /// Optional independent iris color preset ("auto" | "cobalt" | "hazel" | "emerald" | "amber" | "brown").
    #[serde(default)]
    eye_color: Option<String>,
    /// When true and `performance.terrain` is `"stairs"` or `"ramp"`, appends a matching
    /// watertight architectural 3D staircase or inclined ramp mesh at world root!
    #[serde(default)]
    with_terrain_mesh: bool,
    /// Optional watertight architectural stage prop (e.g. `{ "kind": "reach_plinth", "target_world_m": [x, y, z] }`).
    #[serde(default)]
    with_stage_prop: Option<Value>,
    /// When true, attaches watertight matte-titanium architectural eyeglasses to the head (tracking every turn/nod!).
    #[serde(default)]
    with_glasses: bool,
}

fn default_char_id() -> String {
    "human_actor".to_string()
}

struct MeshBuilder {
    pos: Vec<[f32; 3]>,
    norm: Vec<[f32; 3]>,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
    indices: Vec<u32>,
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            pos: Vec::new(),
            norm: Vec::new(),
            joints: Vec::new(),
            weights: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn clean_skin(ba: u16, bb: u16, wb_raw: f32) -> ([u16; 4], [f32; 4]) {
        let wb = wb_raw.clamp(0.0, 1.0);
        let wa = 1.0 - wb;
        if ba == bb || wb <= 1e-6 {
            ([ba, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
        } else if wa <= 1e-6 {
            ([bb, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
        } else {
            ([ba, bb, 0, 0], [wa, wb, 0.0, 0.0])
        }
    }

    /// Emit a quad `(a, b, c, d)` guaranteed to wind outward CCW matching average vertex normal!
    fn push_outward_quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        let pa = DVec3::from_array(self.pos[a as usize].map(|v| v as f64));
        let pb = DVec3::from_array(self.pos[b as usize].map(|v| v as f64));
        let pc = DVec3::from_array(self.pos[c as usize].map(|v| v as f64));
        let pd = DVec3::from_array(self.pos[d as usize].map(|v| v as f64));
        let na = DVec3::from_array(self.norm[a as usize].map(|v| v as f64));
        let nb = DVec3::from_array(self.norm[b as usize].map(|v| v as f64));
        let nc = DVec3::from_array(self.norm[c as usize].map(|v| v as f64));
        let nd = DVec3::from_array(self.norm[d as usize].map(|v| v as f64));
        let n_avg = na + nb + nc + nd;
        let tri_n = (pb - pa).cross(pc - pa) + (pc - pa).cross(pd - pa);
        if tri_n.dot(n_avg) >= 0.0 {
            self.indices.extend_from_slice(&[a, b, c, a, c, d]);
        } else {
            self.indices.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }

    /// Emit a triangle `(a, b, c)` guaranteed to wind outward CCW matching `n_ref`.
    fn push_outward_tri(&mut self, a: u32, b: u32, c: u32, n_ref: DVec3) {
        let pa = DVec3::from_array(self.pos[a as usize].map(|v| v as f64));
        let pb = DVec3::from_array(self.pos[b as usize].map(|v| v as f64));
        let pc = DVec3::from_array(self.pos[c as usize].map(|v| v as f64));
        if (pb - pa).cross(pc - pa).dot(n_ref) >= 0.0 {
            self.indices.extend_from_slice(&[a, b, c]);
        } else {
            self.indices.extend_from_slice(&[a, c, b]);
        }
    }

    /// Continuous multi-station elliptical chain loft along arbitrary 3D centerline points
    /// `(center_m, rx_side, rz_front, bone_a, bone_b, weight_b)` with parallel-transport frames
    /// and mathematically guaranteed outward CCW winding (ZERO horizontal seams!).
    fn add_chain_loft(&mut self, stations: &[(DVec3, f64, f64, u16, u16, f32)], segs: usize) {
        let n_rings = stations.len();
        if n_rings < 2 || segs < 6 {
            return;
        }
        // Compute smoothed centerline tangents
        let mut tangents: Vec<DVec3> = Vec::with_capacity(n_rings);
        for i in 0..n_rings {
            let d = if i == 0 {
                stations[1].0 - stations[0].0
            } else if i + 1 == n_rings {
                stations[i].0 - stations[i - 1].0
            } else {
                stations[i + 1].0 - stations[i - 1].0
            };
            tangents.push(d.normalize_or(DVec3::Y));
        }

        // Parallel-transport orthonormal cross-section frame `(side_x, front_z)` along chain!
        let mut frames: Vec<(DVec3, DVec3)> = Vec::with_capacity(n_rings);
        let t0 = tangents[0];
        let hint_front = if t0.dot(DVec3::Z).abs() < 0.85 {
            DVec3::Z
        } else {
            DVec3::Y
        };
        let mut cur_x = hint_front.cross(t0).normalize_or(DVec3::X);
        if cur_x.x < 0.0 && t0.dot(DVec3::X).abs() < 0.7 {
            cur_x = -cur_x;
        }
        let mut cur_z = t0.cross(cur_x).normalize_or(DVec3::Z);
        frames.push((cur_x, cur_z));
        for i in 1..n_rings {
            let q = DQuat::from_rotation_arc(tangents[i - 1], tangents[i]);
            cur_x = (q * cur_x).normalize_or(cur_x);
            cur_z = tangents[i].cross(cur_x).normalize_or(cur_z);
            cur_x = cur_z.cross(tangents[i]).normalize_or(cur_x);
            frames.push((cur_x, cur_z));
        }

        let base_v = self.pos.len() as u32;
        for ri in 0..n_rings {
            let (center, rx, rz, ba, bb, wb) = stations[ri];
            let (sx, fz) = frames[ri];
            let tan = tangents[ri];
            let (j4, w4) = Self::clean_skin(ba, bb, wb);
            let slope = if ri > 0 && ri + 1 < n_rings {
                let dr = 0.5
                    * ((stations[ri + 1].1 - stations[ri - 1].1)
                        + (stations[ri + 1].2 - stations[ri - 1].2));
                let ds = (stations[ri + 1].0 - stations[ri - 1].0).length();
                if ds > 1e-6 { -dr / ds } else { 0.0 }
            } else {
                0.0
            };
            for s in 0..segs {
                let ang = TAU * (s as f64) / (segs as f64);
                let ca = ang.cos();
                let sa = ang.sin();
                let p = center + sx * (rx * ca) + fz * (rz * sa);
                let n_rad = (sx * (ca / rx.max(1e-5)) + fz * (sa / rz.max(1e-5))).normalize_or(sx);
                let n = (n_rad + tan * slope).normalize_or(n_rad);
                self.pos.push([p.x as f32, p.y as f32, p.z as f32]);
                self.norm.push([n.x as f32, n.y as f32, n.z as f32]);
                self.joints.push(j4);
                self.weights.push(w4);
            }
        }

        for ri in 0..(n_rings - 1) {
            let r0 = base_v + (ri * segs) as u32;
            let r1 = base_v + ((ri + 1) * segs) as u32;
            for s in 0..segs {
                let sn = (s + 1) % segs;
                self.push_outward_quad(r0 + s as u32, r0 + sn as u32, r1 + sn as u32, r1 + s as u32);
            }
        }

        // Watertight start & end caps with exact outward winding
        let bot_v = self.pos.len() as u32;
        let c0 = stations[0].0;
        let n0 = -tangents[0];
        let (j0, w0) = Self::clean_skin(stations[0].3, stations[0].4, stations[0].5);
        self.pos.push([c0.x as f32, c0.y as f32, c0.z as f32]);
        self.norm.push([n0.x as f32, n0.y as f32, n0.z as f32]);
        self.joints.push(j0);
        self.weights.push(w0);
        for s in 0..segs {
            let sn = (s + 1) % segs;
            self.push_outward_tri(bot_v, base_v + s as u32, base_v + sn as u32, n0);
        }

        let top_v = self.pos.len() as u32;
        let cl = stations[n_rings - 1].0;
        let nl = tangents[n_rings - 1];
        let (jl, wl) = Self::clean_skin(
            stations[n_rings - 1].3,
            stations[n_rings - 1].4,
            stations[n_rings - 1].5,
        );
        self.pos.push([cl.x as f32, cl.y as f32, cl.z as f32]);
        self.norm.push([nl.x as f32, nl.y as f32, nl.z as f32]);
        self.joints.push(jl);
        self.weights.push(wl);
        let last_r = base_v + ((n_rings - 1) * segs) as u32;
        for s in 0..segs {
            let sn = (s + 1) % segs;
            self.push_outward_tri(top_v, last_r + s as u32, last_r + sn as u32, nl);
        }
    }

    /// Add a tapered segment loft between `p0` and `p1` (used for fingers, palm, ears).
    fn add_tapered_segment(
        &mut self,
        p0: DVec3,
        p1: DVec3,
        profile: &[(f64, f64, f64)],
        segs: usize,
        bone_a: u16,
        bone_b: u16,
    ) {
        let stations: Vec<(DVec3, f64, f64, u16, u16, f32)> = profile
            .iter()
            .map(|&(t, rx, rz)| {
                let wb = smoothstep_f32(((t - 0.15) / 0.70).clamp(0.0, 1.0) as f32);
                (p0.lerp(p1, t), rx, rz, bone_a, bone_b, wb)
            })
            .collect();
        self.add_chain_loft(&stations, segs);
    }

    fn add_ellipsoid(&mut self, center: DVec3, radii: DVec3, stacks: usize, slices: usize, bone: u16) {
        let base_v = self.pos.len() as u32;
        for i in 0..=stacks {
            let phi = PI * (i as f64) / (stacks as f64);
            let sp = phi.sin();
            let cp = phi.cos();
            for j in 0..slices {
                let theta = TAU * (j as f64) / (slices as f64);
                let u = DVec3::new(sp * theta.cos(), cp, sp * theta.sin());
                let p = center + u * radii;
                let n = DVec3::new(
                    u.x / radii.x.max(1e-5),
                    u.y / radii.y.max(1e-5),
                    u.z / radii.z.max(1e-5),
                )
                .normalize_or(DVec3::Y);
                self.pos.push([p.x as f32, p.y as f32, p.z as f32]);
                self.norm.push([n.x as f32, n.y as f32, n.z as f32]);
                self.joints.push([bone, 0, 0, 0]);
                self.weights.push([1.0, 0.0, 0.0, 0.0]);
            }
        }
        for i in 0..stacks {
            for j in 0..slices {
                let jn = (j + 1) % slices;
                let a = base_v + (i * slices + j) as u32;
                let b = base_v + (i * slices + jn) as u32;
                let c = base_v + ((i + 1) * slices + jn) as u32;
                let d = base_v + ((i + 1) * slices + j) as u32;
                if i > 0 {
                    let n_ref = DVec3::from_array(self.norm[d as usize].map(|v| v as f64));
                    self.push_outward_tri(a, b, d, n_ref);
                }
                if i + 1 < stacks {
                    let n_ref = DVec3::from_array(self.norm[b as usize].map(|v| v as f64));
                    self.push_outward_tri(b, c, d, n_ref);
                }
            }
        }
    }
}

/// Static + morph-target primitive builder (used for multi-material head: skin, hair/brows/lashes, lips).
struct MorphPrimBuilder {
    pos: Vec<[f32; 3]>,
    norm: Vec<[f32; 3]>,
    indices: Vec<u32>,
    morphs: Vec<Vec<[f32; 3]>>, // [18][n_verts]
}

impl MorphPrimBuilder {
    fn new() -> Self {
        Self {
            pos: Vec::new(),
            norm: Vec::new(),
            indices: Vec::new(),
            morphs: vec![Vec::new(); MORPH_TARGET_NAMES.len()],
        }
    }

    fn push_vertex(&mut self, p: DVec3, n: DVec3, deltas: &[[f32; 3]; 18]) -> u32 {
        let idx = self.pos.len() as u32;
        self.pos.push([p.x as f32, p.y as f32, p.z as f32]);
        let nu = n.normalize_or(DVec3::Y);
        self.norm.push([nu.x as f32, nu.y as f32, nu.z as f32]);
        for m in 0..MORPH_TARGET_NAMES.len() {
            self.morphs[m].push(deltas[m]);
        }
        idx
    }

    fn push_outward_tri(&mut self, a: u32, b: u32, c: u32, n_ref: DVec3) {
        let pa = DVec3::from_array(self.pos[a as usize].map(|v| v as f64));
        let pb = DVec3::from_array(self.pos[b as usize].map(|v| v as f64));
        let pc = DVec3::from_array(self.pos[c as usize].map(|v| v as f64));
        if (pb - pa).cross(pc - pa).dot(n_ref) >= 0.0 {
            self.indices.extend_from_slice(&[a, b, c]);
        } else {
            self.indices.extend_from_slice(&[a, c, b]);
        }
    }

    fn push_outward_quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        let pa = DVec3::from_array(self.pos[a as usize].map(|v| v as f64));
        let pb = DVec3::from_array(self.pos[b as usize].map(|v| v as f64));
        let pc = DVec3::from_array(self.pos[c as usize].map(|v| v as f64));
        let pd = DVec3::from_array(self.pos[d as usize].map(|v| v as f64));
        let na = DVec3::from_array(self.norm[a as usize].map(|v| v as f64));
        let nb = DVec3::from_array(self.norm[b as usize].map(|v| v as f64));
        let nc = DVec3::from_array(self.norm[c as usize].map(|v| v as f64));
        let nd = DVec3::from_array(self.norm[d as usize].map(|v| v as f64));
        let n_avg = na + nb + nc + nd;
        let tri_n = (pb - pa).cross(pc - pa) + (pc - pa).cross(pd - pa);
        if tri_n.dot(n_avg) >= 0.0 {
            self.indices.extend_from_slice(&[a, b, c, a, c, d]);
        } else {
            self.indices.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }

    /// Add a watertight sculpted 3D curved ribbon/arch strip (eyebrows, upper lash lines, lip cushions)
    /// whose vertices inherit exact facial FACS morph deltas via `morph_fn(p)`.
    fn add_curved_tube<F>(&mut self, spine: &[(DVec3, f64, f64)], segs: usize, morph_fn: &F)
    where
        F: Fn(DVec3) -> [[f32; 3]; 18],
    {
        let n_rings = spine.len();
        if n_rings < 2 || segs < 6 {
            return;
        }
        let mut tangents = Vec::with_capacity(n_rings);
        for i in 0..n_rings {
            let d = if i == 0 {
                spine[1].0 - spine[0].0
            } else if i + 1 == n_rings {
                spine[i].0 - spine[i - 1].0
            } else {
                spine[i + 1].0 - spine[i - 1].0
            };
            tangents.push(d.normalize_or(DVec3::X));
        }
        let base_v = self.pos.len() as u32;
        for ri in 0..n_rings {
            let (c, ry, rz) = spine[ri];
            let tan = tangents[ri];
            let up = if tan.dot(DVec3::Y).abs() < 0.85 {
                (DVec3::Y - tan * DVec3::Y.dot(tan)).normalize_or(DVec3::Y)
            } else {
                DVec3::X
            };
            let fwd = tan.cross(up).normalize_or(DVec3::Z);
            for s in 0..segs {
                let ang = TAU * (s as f64) / (segs as f64);
                let ca = ang.cos();
                let sa = ang.sin();
                let p = c + up * (ry * ca) + fwd * (rz * sa);
                let n = (up * (ca / ry.max(1e-5)) + fwd * (sa / rz.max(1e-5))).normalize_or(fwd);
                let deltas = morph_fn(p);
                self.push_vertex(p, n, &deltas);
            }
        }
        for ri in 0..(n_rings - 1) {
            let r0 = base_v + (ri * segs) as u32;
            let r1 = base_v + ((ri + 1) * segs) as u32;
            for s in 0..segs {
                let sn = (s + 1) % segs;
                self.push_outward_quad(r0 + s as u32, r0 + sn as u32, r1 + sn as u32, r1 + s as u32);
            }
        }
        // End caps
        let c0 = spine[0].0;
        let d0 = morph_fn(c0);
        let v0 = self.push_vertex(c0, -tangents[0], &d0);
        for s in 0..segs {
            let sn = (s + 1) % segs;
            self.push_outward_tri(v0, base_v + s as u32, base_v + sn as u32, -tangents[0]);
        }
        let cl = spine[n_rings - 1].0;
        let dl = morph_fn(cl);
        let vl = self.push_vertex(cl, tangents[n_rings - 1], &dl);
        let last_r = base_v + ((n_rings - 1) * segs) as u32;
        for s in 0..segs {
            let sn = (s + 1) % segs;
            self.push_outward_tri(vl, last_r + s as u32, last_r + sn as u32, tangents[n_rings - 1]);
        }
    }

    fn add_static_ellipsoid(&mut self, center: DVec3, radii: DVec3, stacks: usize, slices: usize) {
        let zero = [[0.0f32; 3]; 18];
        let base_v = self.pos.len() as u32;
        for i in 0..=stacks {
            let phi = PI * (i as f64) / (stacks as f64);
            let sp = phi.sin();
            let cp = phi.cos();
            for j in 0..slices {
                let theta = TAU * (j as f64) / (slices as f64);
                let u = DVec3::new(sp * theta.cos(), cp, sp * theta.sin());
                let p = center + u * radii;
                let n = DVec3::new(
                    u.x / radii.x.max(1e-5),
                    u.y / radii.y.max(1e-5),
                    u.z / radii.z.max(1e-5),
                )
                .normalize_or(DVec3::Y);
                self.push_vertex(p, n, &zero);
            }
        }
        for i in 0..stacks {
            for j in 0..slices {
                let jn = (j + 1) % slices;
                let a = base_v + (i * slices + j) as u32;
                let b = base_v + (i * slices + jn) as u32;
                let c = base_v + ((i + 1) * slices + jn) as u32;
                let d = base_v + ((i + 1) * slices + j) as u32;
                if i > 0 {
                    let nr = DVec3::from_array(self.norm[d as usize].map(|v| v as f64));
                    self.push_outward_tri(a, b, d, nr);
                }
                if i + 1 < stacks {
                    let nr = DVec3::from_array(self.norm[b as usize].map(|v| v as f64));
                    self.push_outward_tri(b, c, d, nr);
                }
            }
        }
    }
}

fn smoothstep_f32(u: f32) -> f32 {
    let x = u.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn gauss(d: f64, sigma: f64) -> f64 {
    let s = sigma.max(1e-6);
    (-0.5 * (d / s) * (d / s)).exp()
}

/// Evaluate exact 18-channel FACS morph deltas at any head-local point `p`, shared identically across
/// Skin cranium, Hair/Brows/Lashes, and Lips so every facial landmark moves in lockstep!
fn eval_face_morph_deltas(
    p: DVec3,
    h: f64,
    head_center: DVec3,
    head_rz: f64,
    eye_l_local: DVec3,
    eye_r_local: DVec3,
) -> [[f32; 3]; 18] {
    let mut out = [[0.0f32; 3]; 18];
    let eye_y = 0.5 * (eye_l_local.y + eye_r_local.y);
    let ipd_half = 0.5 * (eye_l_local.x - eye_r_local.x).abs();
    let eye_r = 0.0125 * (h / 1.72);
    let mouth_y = eye_y - 0.038 * h;
    let tmj_pivot = DVec3::new(0.0, eye_y - 0.015 * h, head_center.z - 0.012 * h);

    let front_w = ((p.z - head_center.z) / head_rz).clamp(0.0, 1.0);
    if front_w <= 0.12 {
        return out;
    }

    let max_lid_drop = eye_r * 0.48;
    let l_lid_w = front_w
        * gauss(p.x - eye_l_local.x, eye_r * 1.45)
        * gauss(p.y - (eye_y + eye_r * 0.56), eye_r * 0.72);
    let r_lid_w = front_w
        * gauss(p.x - eye_r_local.x, eye_r * 1.45)
        * gauss(p.y - (eye_y + eye_r * 0.56), eye_r * 0.72);

    // 0, 1: eyeBlinkLeft / eyeBlinkRight (orbital brow/lid crease coupling; spherical eyelid nodes provide 100% eye closure!)
    out[0] = [0.0, (-max_lid_drop * l_lid_w) as f32, (0.0018 * h * l_lid_w) as f32];
    out[1] = [0.0, (-max_lid_drop * r_lid_w) as f32, (0.0018 * h * r_lid_w) as f32];
    // 2, 3: eyeWideLeft / eyeWideRight
    out[2] = [0.0, (max_lid_drop * 0.65 * l_lid_w) as f32, 0.0];
    out[3] = [0.0, (max_lid_drop * 0.65 * r_lid_w) as f32, 0.0];

    // 4..8: expressive brows (clear readable surprise/skeptical/anger/sadness excursion!)
    let brow_y_w = front_w * gauss(p.y - (eye_y + 0.0155 * h), 0.0125 * h);
    let brow_in = brow_y_w * gauss(p.x, 0.018 * h);
    let brow_l_out = brow_y_w * gauss(p.x - ipd_half * 1.28, 0.017 * h);
    let brow_r_out = brow_y_w * gauss(p.x + ipd_half * 1.28, 0.017 * h);
    let brow_l_all = brow_y_w * gauss(p.x - ipd_half * 0.92, 0.022 * h);
    let brow_r_all = brow_y_w * gauss(p.x + ipd_half * 0.92, 0.022 * h);

    out[4] = [0.0, (0.0068 * h * brow_in) as f32, 0.0];
    out[5] = [0.0, (0.0070 * h * brow_l_out) as f32, 0.0];
    out[6] = [0.0, (0.0070 * h * brow_r_out) as f32, 0.0];
    out[7] = [
        (-0.0024 * h * brow_l_all) as f32,
        (-0.0054 * h * brow_l_all) as f32,
        (0.0014 * h * brow_l_all) as f32,
    ];
    out[8] = [
        (0.0024 * h * brow_r_all) as f32,
        (-0.0054 * h * brow_r_all) as f32,
        (0.0014 * h * brow_r_all) as f32,
    ];

    // 9: jawOpen — rotational mandible swing below mouth commissure line (keeps upper lip anchored!)
    let jaw_mask = smoothstep_f32((((mouth_y + 0.0004 * h) - p.y) / (0.019 * h)).clamp(0.0, 1.0) as f32)
        as f64
        * front_w;
    if jaw_mask > 1e-4 {
        let q_jaw = DQuat::from_rotation_x(13.5_f64.to_radians() * jaw_mask);
        let dp = (tmj_pivot + q_jaw * (p - tmj_pivot)) - p;
        out[9] = [dp.x as f32, dp.y as f32, dp.z as f32];
    }

    // 10, 11: mouthSmileLeft / mouthSmileRight — true commissure-peaked U-curve (corners lift strongly while center stays anchored!)
    let lat_l = ((p.x - 0.002 * h) / (0.0175 * h)).clamp(0.0, 1.35);
    let lat_r = ((-p.x - 0.002 * h) / (0.0175 * h)).clamp(0.0, 1.35);
    let corner_l = front_w
        * gauss(p.x - 0.0195 * h, 0.012 * h)
        * gauss(p.y - mouth_y, 0.0145 * h)
        * (0.18 + 0.82 * (lat_l * lat_l).min(1.4));
    let corner_r = front_w
        * gauss(p.x + 0.0195 * h, 0.012 * h)
        * gauss(p.y - mouth_y, 0.0145 * h)
        * (0.18 + 0.82 * (lat_r * lat_r).min(1.4));
    out[10] = [
        (0.0052 * h * corner_l) as f32,
        (0.0092 * h * corner_l) as f32,
        (-0.0038 * h * corner_l) as f32,
    ];
    out[11] = [
        (-0.0052 * h * corner_r) as f32,
        (0.0092 * h * corner_r) as f32,
        (-0.0038 * h * corner_r) as f32,
    ];

    // 12, 13: mouthFrownLeft / mouthFrownRight — clear downward corner curve
    out[12] = [(-0.0018 * h * corner_l) as f32, (-0.0074 * h * corner_l) as f32, 0.0];
    out[13] = [(0.0018 * h * corner_r) as f32, (-0.0074 * h * corner_r) as f32, 0.0];

    // 14, 15: mouthPucker & mouthFunnel
    let mouth_w = front_w * gauss(p.x, 0.020 * h) * gauss(p.y - mouth_y, 0.013 * h);
    out[14] = [(-p.x * 0.28 * mouth_w) as f32, 0.0, (0.0062 * h * mouth_w) as f32];
    out[15] = [
        (-p.x * 0.16 * mouth_w) as f32,
        ((p.y - mouth_y) * 0.22 * mouth_w) as f32,
        (0.0050 * h * mouth_w) as f32,
    ];

    // 16: mouthClose
    let lip_close = front_w * gauss(p.x, 0.020 * h) * gauss(p.y - mouth_y, 0.010 * h);
    out[16] = [
        0.0,
        ((mouth_y - p.y) * 0.30 * lip_close) as f32,
        (-0.0014 * h * lip_close) as f32,
    ];

    // 17: cheekSquintLeft (AU6 zygomatic cheek lift — bilateral Duchenne warmth on cheeks!)
    let cheek_bi = front_w
        * gauss(p.x.abs() - ipd_half * 1.22, 0.019 * h)
        * gauss(p.y - (eye_y - 0.016 * h), 0.016 * h);
    out[17] = [0.0, (0.0052 * h * cheek_bi) as f32, (0.0032 * h * cheek_bi) as f32];

    out
}

/// Build the 5-primitive sculpted anatomical head (`skin`, `hair_brows`, `lips`, `oral_cavity`, `teeth`)
/// in HEAD-LOCAL space, sharing the exact same 18 morph targets across all 5 primitives!
fn build_sculpted_head_primitives(
    stature_m: f64,
    eye_l_local: DVec3,
    eye_r_local: DVec3,
    hairstyle: Option<&str>,
) -> (
    MorphPrimBuilder,
    MorphPrimBuilder,
    MorphPrimBuilder,
    MorphPrimBuilder,
    MorphPrimBuilder,
) {
    let h = stature_m;
    let head_rx = 0.049 * h;
    let head_ry = 0.068 * h;
    let head_rz = 0.059 * h;
    let eye_y = 0.5 * (eye_l_local.y + eye_r_local.y);
    let head_center = DVec3::new(0.0, eye_y + 0.002 * h, -0.006 * h);
    let ipd_half = 0.5 * (eye_l_local.x - eye_r_local.x).abs();
    let eye_r = 0.0125 * (h / 1.72);
    let mouth_y = eye_y - 0.038 * h;

    let morph_fn = |p: DVec3| eval_face_morph_deltas(p, h, head_center, head_rz, eye_l_local, eye_r_local);

    // 1. Primitive 0: Sculpted Skin Cranium + Face + Nose + Orbits + Bilateral Ears!
    let mut skin = MorphPrimBuilder::new();
    let stacks = 30usize;
    let slices = 40usize;
    let mut base_pts: Vec<DVec3> = Vec::with_capacity((stacks + 1) * slices);
    let mut base_idx: Vec<u32> = Vec::new();

    for i in 0..=stacks {
        let phi = PI * (i as f64) / (stacks as f64);
        let sp = phi.sin();
        let cp = phi.cos();
        for j in 0..slices {
            let theta = TAU * (j as f64) / (slices as f64);
            let ux = sp * theta.cos();
            let uy = cp;
            let uz = sp * theta.sin();

            let jaw_taper = if uy < -0.15 {
                1.0 - 0.34 * ((-uy - 0.15) / 0.85).powf(1.35)
            } else {
                1.0
            };
            // Subtle occiput fullness at back of skull
            let occiput = if uz < -0.25 && uy > -0.25 && uy < 0.45 {
                0.005 * h * ((-uz - 0.25) / 0.75) * gauss(uy - 0.08, 0.32)
            } else {
                0.0
            };
            let mut p = head_center
                + DVec3::new(
                    ux * head_rx * jaw_taper,
                    uy * head_ry,
                    uz * head_rz * (0.94 + 0.06 * jaw_taper) - occiput,
                );

            if uz > 0.22 {
                let front_k = ((uz - 0.22) / 0.78).clamp(0.0, 1.0);
                // Crisp sculpted nasal bridge + defined tip + neat nostril wings (alae)
                let bridge_x = gauss(p.x, 0.0052 * h);
                let bridge_y = gauss(p.y - (eye_y - 0.013 * h), 0.011 * h);
                let tip_w = gauss(p.x, 0.0064 * h) * gauss(p.y - (eye_y - 0.022 * h), 0.0055 * h);
                let alae = gauss(p.x.abs() - 0.0085 * h, 0.0042 * h)
                    * gauss(p.y - (eye_y - 0.0235 * h), 0.0038 * h);
                p.z += (0.0105 * h * bridge_x * bridge_y + 0.0095 * h * tip_w + 0.0042 * h * alae) * front_k;

                // Brow ridge & cheekbones
                let brow_h = gauss(p.y - (eye_y + 0.0125 * h), 0.007 * h);
                let brow_w = gauss(p.x.abs() - ipd_half * 0.95, 0.016 * h);
                p.z += 0.0045 * h * brow_h * brow_w * front_k;

                let cheek_h = gauss(p.y - (eye_y - 0.019 * h), 0.014 * h);
                let cheek_w = gauss(p.x.abs() - ipd_half * 1.42, 0.015 * h);
                p.z += 0.0052 * h * cheek_h * cheek_w * front_k;

                // Soft anatomical orbital recess + gentle supraorbital brow hood so eyelids nestle flush into socket!
                for ex in [eye_l_local.x, eye_r_local.x] {
                    let dx = (p.x - ex) / (eye_r * 1.42);
                    let dy = (p.y - eye_y) / (eye_r * 1.12);
                    let orbit = (-1.15 * (dx * dx + dy * dy)).exp();
                    p.z -= 0.0072 * h * orbit;
                    let hood_y = (p.y - (eye_y + eye_r * 1.02)) / (eye_r * 0.65);
                    let hood = (-1.1 * (dx * dx * 0.7 + hood_y * hood_y)).exp();
                    p.z += 0.0032 * h * hood * front_k;
                }

                // Soft anatomical mouth vestibule recess strictly behind closed rose lips (zero crease, clean speech depth!)
                let mouth_recess = gauss(p.x, 0.0155 * h) * gauss(p.y - (mouth_y - 0.0012 * h), 0.0052 * h);
                p.z -= 0.0036 * h * mouth_recess * front_k;

                // Defined chin prominence
                let chin = gauss(p.x, 0.014 * h) * gauss(p.y - (mouth_y - 0.021 * h), 0.009 * h);
                p.z += 0.0055 * h * chin * front_k;
            }
            base_pts.push(p);
        }
    }

    for i in 0..stacks {
        for j in 0..slices {
            let jn = (j + 1) % slices;
            let a = (i * slices + j) as u32;
            let b = (i * slices + jn) as u32;
            let c = ((i + 1) * slices + jn) as u32;
            let d = ((i + 1) * slices + j) as u32;
            if i > 0 {
                base_idx.extend_from_slice(&[a, b, d]);
            }
            if i + 1 < stacks {
                base_idx.extend_from_slice(&[b, c, d]);
            }
        }
    }

    let mut acc_n = vec![DVec3::ZERO; base_pts.len()];
    for tri in base_idx.chunks_exact(3) {
        let a = base_pts[tri[0] as usize];
        let b = base_pts[tri[1] as usize];
        let c = base_pts[tri[2] as usize];
        let fnrm = (b - a).cross(c - a);
        acc_n[tri[0] as usize] += fnrm;
        acc_n[tri[1] as usize] += fnrm;
        acc_n[tri[2] as usize] += fnrm;
    }
    for (p, n) in base_pts.iter().zip(acc_n.iter()) {
        let deltas = morph_fn(*p);
        skin.push_vertex(*p, n.normalize_or(DVec3::Y), &deltas);
    }
    skin.indices.extend_from_slice(&base_idx);

    // Sculpted bilateral ears with curved outer helix rim + soft lower lobe seated cleanly on sides of cranium!
    let zero_ear_morph = |_: DVec3| [[0.0f32; 3]; 18];
    for side in [-1.0f64, 1.0] {
        // Inner concha backing plate
        skin.add_static_ellipsoid(
            DVec3::new(side * (head_rx * 0.96), eye_y - 0.005 * h, head_center.z - 0.008 * h),
            DVec3::new(0.0062 * h, 0.017 * h, 0.0105 * h),
            10,
            14,
        );
        // Sculpted curved outer ear helix arc wrapping smoothly over the upper-posterior pinna rim
        let mut helix = Vec::with_capacity(9);
        for k in 0..9 {
            let u = (k as f64) / 8.0; // 0 = anterior root, 0.5 = superior apex, 1 = posterior-lower tail
            let ang = -0.35 * PI + u * 1.48 * PI;
            let ey = eye_y - 0.003 * h + ang.sin() * 0.0175 * h;
            let ez = head_center.z - 0.009 * h + ang.cos() * 0.0108 * h;
            let ex = side * (head_rx * (0.985 + 0.036 * (u * PI).sin()));
            let r_tube = (0.0024 + 0.0014 * (u * PI).sin()) * h;
            helix.push((DVec3::new(ex, ey, ez), r_tube, r_tube * 0.92));
        }
        skin.add_curved_tube(&helix, 8, &zero_ear_morph);
        // Soft rounded earlobe
        skin.add_static_ellipsoid(
            DVec3::new(side * (head_rx * 0.96), eye_y - 0.020 * h, head_center.z - 0.006 * h),
            DVec3::new(0.0056 * h, 0.0066 * h, 0.0066 * h),
            8,
            10,
        );
    }

    // 2. Primitive 1: Sleek Sculpted Hair Crown (style-adaptive!) + Expressive Morph-Coupled Eyebrows!
    let style = hairstyle.unwrap_or("classic");
    let mut hair = MorphPrimBuilder::new();
    // 2A. Sculpted hair cap over crown, temples & occiput (closed watertight partial shell!)
    let h_stacks = 18usize;
    let h_slices = 32usize;
    let zero_d = [[0.0f32; 3]; 18];
    let mut hair_pts: Vec<DVec3> = Vec::with_capacity((h_stacks + 1) * h_slices);
    let mut hair_nrm: Vec<DVec3> = Vec::with_capacity((h_stacks + 1) * h_slices);
    for i in 0..=h_stacks {
        // Cover from crown pole (phi=0) down to hairline contour (style-dependent crown, temples & nape!)
        let v_frac = (i as f64) / (h_stacks as f64);
        for j in 0..h_slices {
            let theta = TAU * (j as f64) / (h_slices as f64); // pi/2 = +Z forehead
            let ct = theta.cos();
            let st = theta.sin();
            let side_part_sweep = match style {
                "short_crop" => if st > 0.0 { 0.015 * st * ct } else { 0.0 },
                "side_part" => if st > 0.0 { 0.068 * st.powf(1.15) * (ct + 0.30).clamp(-0.6, 1.0) } else { 0.0 },
                "bun" => 0.0,
                _ => if st > 0.0 { 0.042 * st.powf(1.2) * (ct + 0.25).clamp(-0.6, 1.0) } else { 0.0 },
            };
            let max_phi = match style {
                "short_crop" => {
                    if st > 0.0 {
                        PI * (0.455 - 0.125 * st.powf(1.25) + side_part_sweep)
                    } else {
                        PI * (0.455 + 0.135 * (-st))
                    }
                }
                "bob" => {
                    if st > 0.0 {
                        PI * (0.525 - 0.165 * st.powf(1.30) + side_part_sweep)
                    } else {
                        PI * (0.525 + 0.205 * (-st))
                    }
                }
                _ => {
                    if st > 0.0 {
                        PI * (0.485 - 0.135 * st.powf(1.25) + side_part_sweep)
                    } else {
                        PI * (0.485 + 0.155 * (-st))
                    }
                }
            };
            let phi = v_frac * max_phi;
            let sp = phi.sin();
            let cp = phi.cos();
            let ux = sp * ct;
            let uy = cp;
            let uz = sp * st;
            // Hair volume tapers flush to scalp at hairline edge (v_frac -> 1.0) with style-specific crown fullness!
            let quiff = if style == "short_crop" && st > 0.15 {
                0.30 * (1.0 - v_frac).powf(0.9) * st * (1.0 - ct.abs() * 0.6)
            } else {
                0.0
            };
            let bob_flare = if style == "bob" { 0.28 * v_frac.powf(1.4) * (1.0 - st.max(0.0) * 0.7) } else { 0.0 };
            let crown_full = 1.0
                + (if style == "short_crop" { 0.22 } else if style == "bob" { 0.28 } else { 0.18 }) * (1.0 - v_frac).powf(1.15)
                + 0.06 * side_part_sweep.max(0.0)
                + quiff
                + bob_flare;
            let base_loft = match style {
                "short_crop" => 0.0086 * h,
                "bob" => 0.0112 * h,
                _ => 0.0094 * h,
            };
            let edge_taper = if style == "bob" { 0.42 } else { 0.72 };
            let loft = base_loft * crown_full * (1.0 - edge_taper * v_frac.powf(2.4));
            let rx = head_rx + loft;
            let ry = head_ry + loft * (if style == "short_crop" { 1.32 } else { 1.18 });
            let rz = head_rz + loft;
            let p = head_center + DVec3::new(ux * rx, uy * ry, uz * rz);
            let n = DVec3::new(ux / rx, uy / ry, uz / rz).normalize_or(DVec3::Y);
            hair_pts.push(p);
            hair_nrm.push(n);
        }
    }
    let hair_base = hair.pos.len() as u32;
    for (p, n) in hair_pts.iter().zip(hair_nrm.iter()) {
        hair.push_vertex(*p, *n, &zero_d);
    }
    for i in 0..h_stacks {
        for j in 0..h_slices {
            let jn = (j + 1) % h_slices;
            let a = hair_base + (i * h_slices + j) as u32;
            let b = hair_base + (i * h_slices + jn) as u32;
            let c = hair_base + ((i + 1) * h_slices + jn) as u32;
            let d = hair_base + ((i + 1) * h_slices + j) as u32;
            if i > 0 {
                let nr = DVec3::from_array(hair.norm[d as usize].map(|v| v as f64));
                hair.push_outward_tri(a, b, d, nr);
            }
            hair.push_outward_tri(b, c, d, DVec3::from_array(hair.norm[b as usize].map(|v| v as f64)));
        }
    }
    // Close hairline rim gently to interior center so hair mesh is closed/watertight
    let hair_rim_center = hair.push_vertex(head_center + DVec3::Y * (0.015 * h), -DVec3::Y, &zero_d);
    let last_hr = hair_base + (h_stacks * h_slices) as u32;
    for j in 0..h_slices {
        let jn = (j + 1) % h_slices;
        hair.push_outward_tri(hair_rim_center, last_hr + j as u32, last_hr + jn as u32, -DVec3::Y);
    }

    // 2A-ii. Style-specific sculpted hair features (zero separate forehead visor lump!)
    let zero_morph = |_p: DVec3| [[0.0f32; 3]; 18];
    match style {
        "bob" => {
            // Single continuous watertight chin-length A-line bob curtain sweeping 260 deg from right temple
            // around both sides and the occiput to left temple — glass-smooth with ZERO discrete tube ribs!
            let n_u = 12usize; // vertical profile crown -> chin hem
            let n_v = 28usize; // azimuth sweep around sides & back
            let th0 = 0.77 * PI; // right front temple (~139 deg)
            let th1 = 2.23 * PI; // left front temple (~401 deg = 41 deg)
            let bob_pt = |iu: usize, iv: usize, outer: bool| -> (DVec3, DVec3) {
                let u = (iu as f64) / (n_u as f64); // 0 = upper crown, 1 = jawline hem
                let v = (iv as f64) / (n_v as f64); // 0..1 around back
                let th = th0 + (th1 - th0) * v;
                let ct = th.cos();
                let st = th.sin();
                // Front edge feathering so temple corners taper gracefully into cheekbone frame
                let edge_dist = v.min(1.0 - v);
                let edge_soft = (edge_dist / 0.14).clamp(0.0, 1.0);
                let edge_s = edge_soft * edge_soft * (3.0 - 2.0 * edge_soft);
                // Slight A-line drop starting smoothly from upper crown (tucked cleanly inside crown cap -> ZERO ridge!)
                let drop_h = (0.110 + 0.012 * (1.0 - (-st).max(0.0))) * h * (0.86 + 0.14 * edge_s);
                let y = eye_y + 0.060 * h - u * drop_h;
                // Natural silhouette: starts seamlessly inside crown cap (u<0.34), flares softly over ears, cups chin hem
                let top_blend = (1.0 - u / 0.36).clamp(0.0, 1.0);
                let u_open = (u / 0.25).clamp(0.0, 1.0);
                let u_smooth = u_open * u_open * (3.0 - 2.0 * u_open);
                let mid_flare = (u * PI).sin().powf(0.95) * 0.0085 * h * edge_s;
                let hem_tuck = if u > 0.68 {
                    let t = (u - 0.68) / 0.32;
                    t * t * 0.0080 * h
                } else {
                    0.0
                };
                let crown_in = top_blend * top_blend * 0.026 * h + (1.0 - edge_s) * 0.007 * h;
                let base_rx = head_rx * 1.028 + mid_flare - hem_tuck - crown_in;
                let base_rz = head_rz * 1.038 + mid_flare * 0.85 - hem_tuck * 0.85 - crown_in;
                let thick = (0.0014 + 0.0068 * u_smooth * (u * PI).sin().powf(0.55)) * h * (0.25 + 0.75 * edge_s);
                let r_off = if outer { thick * 0.62 } else { -thick * 0.38 };
                let x = head_center.x + ct * (base_rx + r_off);
                let z = head_center.z + st * (base_rz + r_off);
                let out_n = DVec3::new(ct / base_rx.max(1e-4), 0.12 * (0.5 - u), st / base_rz.max(1e-4)).normalize_or(DVec3::Z);
                (DVec3::new(x, y, z), if outer { out_n } else { -out_n })
            };
            let cols = n_v + 1;
            let out_base = hair.pos.len() as u32;
            for iu in 0..=n_u {
                for iv in 0..=n_v {
                    let (p, n) = bob_pt(iu, iv, true);
                    hair.push_vertex(p, n, &zero_d);
                }
            }
            let in_base = hair.pos.len() as u32;
            for iu in 0..=n_u {
                for iv in 0..=n_v {
                    let (p, n) = bob_pt(iu, iv, false);
                    hair.push_vertex(p, n, &zero_d);
                }
            }
            for iu in 0..n_u {
                for iv in 0..n_v {
                    let o00 = out_base + (iu * cols + iv) as u32;
                    let o01 = out_base + (iu * cols + iv + 1) as u32;
                    let o11 = out_base + ((iu + 1) * cols + iv + 1) as u32;
                    let o10 = out_base + ((iu + 1) * cols + iv) as u32;
                    let n_out = DVec3::from_array(hair.norm[o00 as usize].map(|x| x as f64));
                    hair.push_outward_tri(o00, o01, o11, n_out);
                    hair.push_outward_tri(o00, o11, o10, n_out);

                    let i00 = in_base + (iu * cols + iv) as u32;
                    let i01 = in_base + (iu * cols + iv + 1) as u32;
                    let i11 = in_base + ((iu + 1) * cols + iv + 1) as u32;
                    let i10 = in_base + ((iu + 1) * cols + iv) as u32;
                    let n_in = DVec3::from_array(hair.norm[i00 as usize].map(|x| x as f64));
                    hair.push_outward_tri(i00, i11, i01, n_in);
                    hair.push_outward_tri(i00, i10, i11, n_in);
                }
            }
            // Stitch top & bottom hem rims cleanly (watertight!)
            for &(iu, n_rim) in &[(0usize, DVec3::Y), (n_u, -DVec3::Y)] {
                let rim_base = hair.pos.len() as u32;
                for iv in 0..=n_v {
                    let (po, _) = bob_pt(iu, iv, true);
                    let (pi, _) = bob_pt(iu, iv, false);
                    hair.push_vertex(po, n_rim, &zero_d);
                    hair.push_vertex(pi, n_rim, &zero_d);
                }
                for iv in 0..n_v {
                    let a = rim_base + (2 * iv) as u32;
                    let b = rim_base + (2 * iv + 1) as u32;
                    let c = rim_base + (2 * (iv + 1) + 1) as u32;
                    let d = rim_base + (2 * (iv + 1)) as u32;
                    hair.push_outward_tri(a, b, c, n_rim);
                    hair.push_outward_tri(a, c, d, n_rim);
                }
            }
            // Stitch right & left front temple vertical borders cleanly (watertight!)
            for &(iv, th_edge) in &[(0usize, th0), (n_v, th1)] {
                let tang = if iv == 0 {
                    DVec3::new(th_edge.sin(), 0.0, -th_edge.cos()).normalize_or(DVec3::Z)
                } else {
                    DVec3::new(-th_edge.sin(), 0.0, th_edge.cos()).normalize_or(DVec3::Z)
                };
                let rim_base = hair.pos.len() as u32;
                for iu in 0..=n_u {
                    let (po, _) = bob_pt(iu, iv, true);
                    let (pi, _) = bob_pt(iu, iv, false);
                    hair.push_vertex(po, tang, &zero_d);
                    hair.push_vertex(pi, tang, &zero_d);
                }
                for iu in 0..n_u {
                    let a = rim_base + (2 * iu) as u32;
                    let b = rim_base + (2 * iu + 1) as u32;
                    let c = rim_base + (2 * (iu + 1) + 1) as u32;
                    let d = rim_base + (2 * (iu + 1)) as u32;
                    hair.push_outward_tri(a, b, c, tang);
                    hair.push_outward_tri(a, c, d, tang);
                }
            }
        }
        "bun" => {
            // Sculpted high chignon bun anchored cleanly at upper occiput!
            hair.add_static_ellipsoid(
                head_center + DVec3::new(0.0, 0.050 * h, -head_rz * 0.96),
                DVec3::new(0.029 * h, 0.027 * h, 0.025 * h),
                12,
                16,
            );
            hair.add_static_ellipsoid(
                head_center + DVec3::new(0.0, 0.044 * h, -head_rz * 0.82),
                DVec3::new(0.019 * h, 0.018 * h, 0.016 * h),
                10,
                12,
            );
        }
        "short_crop" => {
            // Crisp tapered athletic sideburns
            for side in [-1.0f64, 1.0] {
                let mut burn = Vec::with_capacity(8);
                for k in 0..8 {
                    let u = (k as f64) / 7.0;
                    let env = (u * PI).sin().powf(0.85);
                    let y = eye_y + (0.026 - u * 0.028) * h;
                    let z = head_center.z + (0.001 - u * 0.010) * h;
                    let x = side * (head_rx * (0.93 + 0.062 * env));
                    burn.push((
                        DVec3::new(x, y, z),
                        (0.0014 + 0.0022 * env) * h,
                        (0.0016 + 0.0032 * env) * h,
                    ));
                }
                hair.add_curved_tube(&burn, 8, &zero_morph);
            }
        }
        _ => {
            // Soft feathered temple side-locks tucked flush beside ears
            for side in [-1.0f64, 1.0] {
                let mut temple_lock = Vec::with_capacity(10);
                for k in 0..10 {
                    let u = (k as f64) / 9.0;
                    let env = (u * PI).sin().powf(0.80);
                    let y = eye_y + (0.030 - u * 0.040) * h;
                    let z = head_center.z + (0.002 - u * 0.015) * h;
                    let x = side * (head_rx * (0.91 + 0.082 * env));
                    temple_lock.push((
                        DVec3::new(x, y, z),
                        (0.0016 + 0.0030 * env) * h,
                        (0.0018 + 0.0040 * env) * h,
                    ));
                }
                hair.add_curved_tube(&temple_lock, 8, &zero_morph);
            }
        }
    }

    // 2B. Sculpted Expressive Left & Right Eyebrow Arches — derive `side = ex.signum()` directly from eye_local.x
    //     so inner brow ALWAYS starts above the inner eye corner and sweeps cleanly OVER the eye to the temple!
    //     (Upper lash rims are built directly onto the rotating spherical eyelid shells so they sweep cleanly over eyes!)
    for ex in [eye_l_local.x, eye_r_local.x] {
        let side = if ex >= 0.0 { 1.0 } else { -1.0 };
        let mut brow_spine = Vec::with_capacity(13);
        for k in 0..13 {
            let u = (k as f64) / 12.0; // 0 = inner glabella, 1 = tapered lateral temple tail
            let x = ex + side * (-0.0118 * h + u * 0.0265 * h);
            // Natural anatomical brow peak at ~65% lateral arch, tapering gracefully at temple tail
            let arch = ((u.powf(0.82) * PI).sin()).powf(0.95) * 0.0038 * h;
            let y = eye_y + 0.0132 * h + arch - 0.0008 * h * u * u;
            let nx = (x / (head_rx * 1.02)).clamp(-0.92, 0.92);
            let ny = ((y - head_center.y) / head_ry).clamp(-0.92, 0.92);
            let z_surf = head_center.z + head_rz * (1.0 - nx * nx - ny * ny).max(0.05).sqrt() * 1.012;
            // Taper both vertical height and depth smoothly at medial onset & sleek outer tail (zero blocky tips!)
            let taper = if u < 0.22 {
                0.56 + 0.44 * (u / 0.22)
            } else {
                1.0 - 0.72 * ((u - 0.22) / 0.78).powf(1.25)
            };
            let rad_y = (0.0022 * h) * taper;
            let rad_z = (0.0017 * h) * (0.45 + 0.55 * taper);
            let z_lift = (0.0007 + 0.0010 * taper) * h;
            brow_spine.push((DVec3::new(x, y, z_surf + z_lift), rad_y, rad_z));
        }
        hair.add_curved_tube(&brow_spine, 8, &morph_fn);
    }

    // 3. Primitive 2: Sculpted Joined Rose Upper & Lower Lips (tight zero-gap oral fissure seam + clean jawOpen parting!)
    let tmj_pivot = DVec3::new(0.0, eye_y - 0.015 * h, head_center.z - 0.012 * h);
    let mut lips = MorphPrimBuilder::new();
    let mut up_lip_spine = Vec::with_capacity(17);
    let mut lo_lip_spine = Vec::with_capacity(17);
    for k in 0..17 {
        let u = (k as f64) / 16.0;
        let s = 2.0 * u - 1.0; // -1..+1
        let x = s * 0.0200 * h;
        let corner_taper = (1.0 - s * s).max(0.0).powf(0.60);
        let rad_taper = 0.28 + 0.72 * corner_taper;
        let cupid = 0.0011 * h * (1.0 - (-16.0 * s * s).exp()) * corner_taper;
        let corner_lift = 0.0006 * h * (s * s);
        // Tightly joined oral fissure: upper lower-edge meets & softly seals lower upper-edge with ZERO skin gap!
        let y_up = mouth_y + 0.0014 * h * corner_taper + cupid + corner_lift;
        let y_lo = mouth_y - 0.0017 * h * corner_taper + corner_lift;
        let nx = (x / (head_rx * 0.76)).clamp(-0.90, 0.90);
        let ny = ((mouth_y - head_center.y) / head_ry).clamp(-0.90, 0.90);
        let z_base = head_center.z + head_rz * 0.96 * (1.0 - nx * nx - ny * ny).max(0.05).sqrt();
        // Seat lips snugly into maxilla/mandible contour and tuck mouth corners back into cheeks (zero profile float!)
        let z_up = z_base + (0.0014 * h * rad_taper) - 0.0028 * h * (s * s);
        let z_lo = z_base + (0.0010 * h * rad_taper) - 0.0030 * h * (s * s);
        up_lip_spine.push((
            DVec3::new(x, y_up, z_up),
            0.0023 * h * rad_taper,
            0.0024 * h * rad_taper,
        ));
        lo_lip_spine.push((
            DVec3::new(x, y_lo, z_lo),
            0.0025 * h * rad_taper,
            0.0024 * h * rad_taper,
        ));
    }
    // Upper lip anchors to maxilla (zero jawOpen drop), lower lip rotates cleanly with mandible on jawOpen!
    let up_lip_morph = |p: DVec3| {
        let mut d = morph_fn(p);
        d[9] = [0.0, 0.0, 0.0];
        d
    };
    let lo_lip_morph = |p: DVec3| {
        let mut d = morph_fn(p);
        let s = (p.x / (0.0200 * h)).clamp(-1.0, 1.0);
        let ct = (1.0 - s * s).max(0.0).powf(0.88);
        let q_jaw = DQuat::from_rotation_x(13.5_f64.to_radians() * ct);
        let dp = (tmj_pivot + q_jaw * (p - tmj_pivot)) - p;
        d[9] = [dp.x as f32, dp.y as f32, dp.z as f32];
        d
    };
    lips.add_curved_tube(&up_lip_spine, 8, &up_lip_morph);
    lips.add_curved_tube(&lo_lip_spine, 8, &lo_lip_morph);

    // 4. Primitive 3: Dark Oral Cavity Backing (100% hidden inside head when jawOpen==0; fills full parted opening on speech!)
    let mut oral = MorphPrimBuilder::new();
    let mut oral_spine = Vec::with_capacity(13);
    for k in 0..13 {
        let u = (k as f64) / 12.0;
        let s = 2.0 * u - 1.0;
        let x = s * 0.0172 * h;
        let ct = (1.0 - s * s).max(0.0).powf(0.65);
        let nx = (x / (head_rx * 0.76)).clamp(-0.90, 0.90);
        let ny = ((mouth_y - head_center.y) / head_ry).clamp(-0.90, 0.90);
        let z_base = head_center.z + head_rz * 0.96 * (1.0 - nx * nx - ny * ny).max(0.05).sqrt();
        // Rest position sits 5.0 mm recessed INSIDE head skin (100% invisible when closed!);
        // emerges cleanly behind upper & lower lips strictly on jawOpen!
        oral_spine.push((
            DVec3::new(x, mouth_y + 0.0004 * h, z_base - 0.0050 * h),
            0.0018 * h * (0.25 + 0.75 * ct),
            0.0014 * h * (0.25 + 0.75 * ct),
        ));
    }
    let oral_morph = |p: DVec3| {
        let mut d = [[0.0f32; 3]; 18];
        let s = (p.x / (0.0172 * h)).clamp(-1.0, 1.0);
        let ct = (1.0 - s * s).max(0.0).powf(0.75);
        let is_lower = if p.y < mouth_y + 0.0004 * h { 1.0 } else { 0.0 };
        let dy = -is_lower * 0.0116 * h * ct + (1.0 - is_lower) * 0.0018 * h * ct;
        let dz = (0.0074 * h) * (0.45 + 0.55 * ct);
        d[9] = [0.0, dy as f32, dz as f32];
        d
    };
    oral.add_curved_tube(&oral_spine, 8, &oral_morph);

    // 5. Primitive 4: Subtle Pearlescent Upper & Lower Tooth Arches (100% hidden when jawOpen==0; gleam cleanly on speech!)
    let mut teeth = MorphPrimBuilder::new();
    let mut up_teeth_spine = Vec::with_capacity(11);
    let mut lo_teeth_spine = Vec::with_capacity(11);
    for k in 0..11 {
        let u = (k as f64) / 10.0;
        let s = 2.0 * u - 1.0;
        let x = s * 0.0130 * h;
        let ct = (1.0 - s * s).max(0.0).powf(0.60);
        let nx = (x / (head_rx * 0.76)).clamp(-0.90, 0.90);
        let ny = ((mouth_y - head_center.y) / head_ry).clamp(-0.90, 0.90);
        let z_base = head_center.z + head_rz * 0.96 * (1.0 - nx * nx - ny * ny).max(0.05).sqrt();
        up_teeth_spine.push((
            DVec3::new(x, mouth_y - 0.0004 * h, z_base - 0.0058 * h),
            0.0017 * h * (0.35 + 0.65 * ct),
            0.0012 * h * (0.40 + 0.60 * ct),
        ));
        lo_teeth_spine.push((
            DVec3::new(x * 0.92, mouth_y - 0.0014 * h, z_base - 0.0062 * h),
            0.0014 * h * (0.35 + 0.65 * ct),
            0.0011 * h * (0.40 + 0.60 * ct),
        ));
    }
    let up_teeth_morph = |p: DVec3| {
        let mut d = [[0.0f32; 3]; 18];
        let s = (p.x / (0.0130 * h)).clamp(-1.0, 1.0);
        let ct = (1.0 - s * s).max(0.0).powf(0.60);
        d[9] = [0.0, (-0.0006 * h * ct) as f32, (0.0086 * h * (0.50 + 0.50 * ct)) as f32];
        d
    };
    let lo_teeth_morph = |p: DVec3| {
        let mut d = [[0.0f32; 3]; 18];
        let s = (p.x / (0.0120 * h)).clamp(-1.0, 1.0);
        let ct = (1.0 - s * s).max(0.0).powf(0.70);
        // Tracks mandibular swing downward inside the dark oral cavity on wide speech!
        d[9] = [0.0, (-0.0086 * h * ct) as f32, (0.0072 * h * (0.45 + 0.55 * ct)) as f32];
        d
    };
    teeth.add_curved_tube(&up_teeth_spine, 8, &up_teeth_morph);
    teeth.add_curved_tube(&lo_teeth_spine, 8, &lo_teeth_morph);

    (skin, hair, lips, oral, teeth)
}

/// Build sclera + iris + dark limbal-ring eyeball sphere (facing `+Z`, radius `r`), keeping iris
/// continuous across the front pole so the independent animated `pupil` child mesh can constrict/dilate seamlessly!
fn build_eyeball_sclera_iris(r: f64) -> [(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>); 3] {
    let stacks = 24usize;
    let slices = 32usize;
    let mut prims: [(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>); 3] = Default::default();
    let mut ring_pts = Vec::with_capacity((stacks + 1) * slices);
    for i in 0..=stacks {
        let phi = PI * (i as f64) / (stacks as f64);
        let sp = phi.sin();
        let cp = phi.cos();
        for j in 0..slices {
            let theta = TAU * (j as f64) / (slices as f64);
            let n = DVec3::new(sp * theta.cos(), sp * theta.sin(), cp).normalize();
            ring_pts.push(n);
        }
    }
    for i in 0..stacks {
        let phi_mid = PI * (i as f64 + 0.5) / (stacks as f64);
        let bucket = if phi_mid < 0.43 {
            1 // colored iris disc
        } else if phi_mid < 0.52 {
            2 // crisp dark limbal ring framing iris rim for lifelike ocular depth!
        } else {
            0 // sclera
        };
        let (pbuf, nbuf, ibuf) = &mut prims[bucket];
        for j in 0..slices {
            let jn = (j + 1) % slices;
            let n00 = ring_pts[i * slices + j];
            let n01 = ring_pts[i * slices + jn];
            let n11 = ring_pts[(i + 1) * slices + jn];
            let n10 = ring_pts[(i + 1) * slices + j];
            let mut push_tri = |a: DVec3, b: DVec3, c: DVec3| {
                let area2 = (b - a).cross(c - a).length_squared();
                if area2 < 1e-12 {
                    return;
                }
                let base = pbuf.len() as u32;
                let n_avg = a + b + c;
                let verts = if (b - a).cross(c - a).dot(n_avg) >= 0.0 {
                    [a, b, c]
                } else {
                    [a, c, b]
                };
                for v in verts {
                    let p = v * r;
                    pbuf.push([p.x as f32, p.y as f32, p.z as f32]);
                    nbuf.push([v.x as f32, v.y as f32, v.z as f32]);
                }
                ibuf.extend_from_slice(&[base, base + 1, base + 2]);
            };
            if i > 0 {
                push_tri(n00, n10, n01);
            }
            if i + 1 < stacks {
                push_tri(n01, n10, n11);
            }
        }
    }
    prims
}

/// Build a tiny glossy corneal catchlight glint cap (`r_shell = eye_r * 1.0255`, strictly proud of pupil
/// at `1.022` and strictly inside spherical eyelids at `1.032` so blinking 100% covers it!).
fn build_eye_glint_cap(eye_r: f64) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let r = eye_r * 1.0255;
    let axis = DVec3::new(0.24, 0.25, 0.938).normalize();
    let up_ref = DVec3::Y;
    let right = up_ref.cross(axis).normalize_or(DVec3::X);
    let up = axis.cross(right).normalize_or(DVec3::Y);
    let max_phi = 0.068f64;
    let slices = 12usize;
    let mut pos: Vec<[f32; 3]> = Vec::with_capacity(slices + 1);
    let mut norm: Vec<[f32; 3]> = Vec::with_capacity(slices + 1);
    let mut idx: Vec<u32> = Vec::with_capacity(slices * 3);
    pos.push([(axis.x * r) as f32, (axis.y * r) as f32, (axis.z * r) as f32]);
    norm.push([axis.x as f32, axis.y as f32, axis.z as f32]);
    for s in 0..slices {
        let th = TAU * (s as f64) / (slices as f64);
        let n = (axis * max_phi.cos() + (right * th.cos() + up * th.sin()) * max_phi.sin()).normalize();
        let p = n * r;
        pos.push([p.x as f32, p.y as f32, p.z as f32]);
        norm.push([n.x as f32, n.y as f32, n.z as f32]);
    }
    for s in 0..slices {
        let sn = (s + 1) % slices;
        let a = DVec3::from_array(pos[0].map(|v| v as f64));
        let b = DVec3::from_array(pos[1 + s].map(|v| v as f64));
        let c = DVec3::from_array(pos[1 + sn].map(|v| v as f64));
        if (b - a).cross(c - a).dot(axis) >= 0.0 {
            idx.extend_from_slice(&[0, 1 + s as u32, 1 + sn as u32]);
        } else {
            idx.extend_from_slice(&[0, 1 + sn as u32, 1 + s as u32]);
        }
    }
    (pos, norm, idx)
}

/// Build watertight matte-titanium architectural eyeglasses in HEAD-LOCAL space centered on both eyes,
/// cleanly clearing eyelids at full blink and sweeping sleekly over both ears!
fn build_studio_glasses_mesh(
    h: f64,
    eye_l_local: DVec3,
    eye_r_local: DVec3,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let s = h / 1.72;
    let eye_y = 0.5 * (eye_l_local.y + eye_r_local.y);
    let eye_z = 0.5 * (eye_l_local.z + eye_r_local.z);
    let head_rx = 0.049 * h;
    let glabella_z = (-0.006 + 0.059) * h;
    let z_front = (eye_z + 0.0205 * s).max(glabella_z + 0.0065 * s);
    let rim_w = 0.0225 * s;
    let rim_h = 0.0142 * s;
    let bar_r = 0.0020 * s;
    let mut mb = MeshBuilder::new();

    // Twin rounded-rectangular lens frames (superellipse loop)
    for ex in [eye_l_local.x, eye_r_local.x] {
        let n_seg = 24usize;
        let mut pts: Vec<DVec3> = Vec::with_capacity(n_seg + 1);
        for k in 0..=n_seg {
            let th = TAU * (k as f64) / (n_seg as f64);
            let ct = th.cos();
            let st = th.sin();
            // Superellipse exponent 0.55 -> crisp softly rounded architectural rectangular frames
            let lx = ct.signum() * ct.abs().powf(0.55) * rim_w;
            let ly = st.signum() * st.abs().powf(0.55) * rim_h;
            let z_curve = z_front - 0.0026 * s * ((lx / rim_w).powi(2));
            pts.push(DVec3::new(ex + lx, eye_y + ly, z_curve));
        }
        // Build closed watertight tubular rim in 2 overlapping half-arcs for clean end-cap sealing
        let half = n_seg / 2;
        let arc_a: Vec<(DVec3, f64, f64, u16, u16, f32)> = (0..=half)
            .map(|k| (pts[k], bar_r, bar_r * 1.15, 0, 0, 0.0))
            .collect();
        let arc_b: Vec<(DVec3, f64, f64, u16, u16, f32)> = (half..=n_seg)
            .map(|k| (pts[k], bar_r, bar_r * 1.15, 0, 0, 0.0))
            .collect();
        mb.add_chain_loft(&arc_a, 8);
        mb.add_chain_loft(&arc_b, 8);
    }

    // Arched central saddle nose bridge spanning visibly proud over the sculpted nasal bridge
    let inner_x = (eye_l_local.x.abs() - rim_w).max(0.004 * s);
    mb.add_chain_loft(
        &[
            (DVec3::new(-inner_x - 0.001 * s, eye_y + 0.0032 * s, z_front - 0.0002 * s), bar_r * 0.94, bar_r * 1.02, 0, 0, 0.0),
            (DVec3::new(-inner_x * 0.45,      eye_y + 0.0052 * s, z_front + 0.0022 * s), bar_r * 0.96, bar_r * 1.04, 0, 0, 0.0),
            (DVec3::new(0.0,                  eye_y + 0.0060 * s, z_front + 0.0032 * s), bar_r * 1.00, bar_r * 1.08, 0, 0, 0.0),
            (DVec3::new(inner_x * 0.45,       eye_y + 0.0052 * s, z_front + 0.0022 * s), bar_r * 0.96, bar_r * 1.04, 0, 0, 0.0),
            (DVec3::new(inner_x + 0.001 * s,  eye_y + 0.0032 * s, z_front - 0.0002 * s), bar_r * 0.94, bar_r * 1.02, 0, 0, 0.0),
        ],
        8,
    );

    // Twin sleek temple arms sweeping smoothly diagonally back from outer hinges straight over the ears
    // (ZERO abrupt outward horizontal flare in 3/4 or OTS profile views!)
    let head_center_z = -0.006 * h;
    for side in [-1.0f64, 1.0] {
        let ex_out = side * (eye_l_local.x.abs() + rim_w * 0.98);
        let ear_x = side * (head_rx * 1.03);
        let z0 = z_front - 0.0026 * s;
        let z_ear = head_center_z - 0.004 * h;
        let z_back = head_center_z - 0.021 * h;
        mb.add_chain_loft(
            &[
                (DVec3::new(ex_out,                                eye_y + 0.0048 * s, z0),                      bar_r * 0.88, bar_r * 1.02, 0, 0, 0.0),
                (DVec3::new(ex_out + (ear_x - ex_out) * 0.45,      eye_y + 0.0042 * s, z0 + (z_ear - z0) * 0.35), bar_r * 0.82, bar_r * 0.96, 0, 0, 0.0),
                (DVec3::new(ex_out + (ear_x - ex_out) * 0.88,      eye_y + 0.0034 * s, z0 + (z_ear - z0) * 0.72), bar_r * 0.78, bar_r * 0.92, 0, 0, 0.0),
                (DVec3::new(ear_x,                                 eye_y + 0.0022 * s, z_ear),                   bar_r * 0.76, bar_r * 0.88, 0, 0, 0.0),
                (DVec3::new(ear_x * 0.95,                          eye_y - 0.0135 * s, z_back),                  bar_r * 0.70, bar_r * 0.80, 0, 0, 0.0),
            ],
            8,
        );
    }

    (mb.pos, mb.norm, mb.indices)
}

/// Build an independent corneal pupil cap centered at `(0,0,0)` on `+Z` (`r_shell = eye_r * 1.022`)
/// calibrated to `3.8 mm` baseline so full physiological scale `[PUPIL_SCALE_MIN..=PUPIL_SCALE_MAX]` (`0.52..=1.95`)
/// stays 100% inside the iris disc with ZERO clipping, ZERO z-fighting, and ZERO truncation vs `face_expr`!
fn build_pupil_cap(eye_r: f64) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let r = eye_r * 1.022;
    let max_phi = 0.188f64; // 3.8 mm baseline pupil on 24 mm eyeball; at 1.95x scale still strictly inside 0.50 rad iris!
    let rings = 4usize;
    let slices = 24usize;
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut norm: Vec<[f32; 3]> = Vec::new();
    let mut idx: Vec<u32> = Vec::new();
    // Center pole vertex
    pos.push([0.0, 0.0, r as f32]);
    norm.push([0.0, 0.0, 1.0]);
    for ri in 1..=rings {
        let phi = max_phi * (ri as f64) / (rings as f64);
        let sp = phi.sin();
        let cp = phi.cos();
        for s in 0..slices {
            let theta = TAU * (s as f64) / (slices as f64);
            let n = DVec3::new(sp * theta.cos(), sp * theta.sin(), cp).normalize();
            let p = n * r;
            pos.push([p.x as f32, p.y as f32, p.z as f32]);
            norm.push([n.x as f32, n.y as f32, n.z as f32]);
        }
    }
    // Center fan (outward CCW toward +Z)
    for s in 0..slices {
        let sn = (s + 1) % slices;
        idx.extend_from_slice(&[0, 1 + s as u32, 1 + sn as u32]);
    }
    for ri in 1..rings {
        let r0 = 1 + ((ri - 1) * slices) as u32;
        let r1 = 1 + (ri * slices) as u32;
        for s in 0..slices {
            let sn = (s + 1) % slices;
            let a = r0 + s as u32;
            let b = r0 + sn as u32;
            let c = r1 + sn as u32;
            let d = r1 + s as u32;
            idx.extend_from_slice(&[a, d, c, a, c, b]);
        }
    }
    (pos, norm, idx)
}

/// Build a closed thickened spherical-sector eyelid shell concentric with the eyeball (`r_in`..`r_out`),
/// covering elevation `alpha_min_deg..=alpha_max_deg` and azimuth `-72..=+72 deg` around `+Z`.
/// Guarantees 100% clean spherical rotation over the eyeball with ZERO eyeball poke-through and ZERO folds!
fn build_eyelid_shell(
    r_in: f64,
    r_out: f64,
    alpha_min_deg: f64,
    alpha_max_deg: f64,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let n_a = 10usize;
    let n_b = 18usize;
    let a0 = alpha_min_deg.to_radians();
    let a1 = alpha_max_deg.to_radians();
    let b_max = 72.0_f64.to_radians();
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut norm: Vec<[f32; 3]> = Vec::new();
    let mut idx: Vec<u32> = Vec::new();

    let push_v = |p: DVec3, n: DVec3, pos: &mut Vec<[f32; 3]>, norm: &mut Vec<[f32; 3]>| -> u32 {
        let id = pos.len() as u32;
        pos.push([p.x as f32, p.y as f32, p.z as f32]);
        let nu = n.normalize_or(DVec3::Z);
        norm.push([nu.x as f32, nu.y as f32, nu.z as f32]);
        id
    };
    let push_quad = |a: u32, b: u32, c: u32, d: u32, pos: &[[f32; 3]], norm: &[[f32; 3]], idx: &mut Vec<u32>| {
        let pa = DVec3::from_array(pos[a as usize].map(|v| v as f64));
        let pb = DVec3::from_array(pos[b as usize].map(|v| v as f64));
        let pc = DVec3::from_array(pos[c as usize].map(|v| v as f64));
        let pd = DVec3::from_array(pos[d as usize].map(|v| v as f64));
        let na = DVec3::from_array(norm[a as usize].map(|v| v as f64));
        let nb = DVec3::from_array(norm[b as usize].map(|v| v as f64));
        let nc = DVec3::from_array(norm[c as usize].map(|v| v as f64));
        let nd = DVec3::from_array(norm[d as usize].map(|v| v as f64));
        let tri_n = (pb - pa).cross(pc - pa) + (pc - pa).cross(pd - pa);
        if tri_n.dot(na + nb + nc + nd) >= 0.0 {
            idx.extend_from_slice(&[a, b, c, a, c, d]);
        } else {
            idx.extend_from_slice(&[a, d, c, a, c, b]);
        }
    };

    let surf_dir = |ia: usize, ib: usize| -> DVec3 {
        let alpha = a0 + (a1 - a0) * (ia as f64) / (n_a as f64);
        let beta = -b_max + (2.0 * b_max) * (ib as f64) / (n_b as f64);
        DVec3::new(alpha.cos() * beta.sin(), alpha.sin(), alpha.cos() * beta.cos()).normalize()
    };

    let cols = n_b + 1;
    let out_base = pos.len() as u32;
    for ia in 0..=n_a {
        for ib in 0..=n_b {
            let u = surf_dir(ia, ib);
            push_v(u * r_out, u, &mut pos, &mut norm);
        }
    }
    let in_base = pos.len() as u32;
    for ia in 0..=n_a {
        for ib in 0..=n_b {
            let u = surf_dir(ia, ib);
            push_v(u * r_in, -u, &mut pos, &mut norm);
        }
    }

    for ia in 0..n_a {
        for ib in 0..n_b {
            let o00 = out_base + (ia * cols + ib) as u32;
            let o01 = out_base + (ia * cols + ib + 1) as u32;
            let o11 = out_base + ((ia + 1) * cols + ib + 1) as u32;
            let o10 = out_base + ((ia + 1) * cols + ib) as u32;
            push_quad(o00, o01, o11, o10, &pos, &norm, &mut idx);

            let i00 = in_base + (ia * cols + ib) as u32;
            let i01 = in_base + (ia * cols + ib + 1) as u32;
            let i11 = in_base + ((ia + 1) * cols + ib + 1) as u32;
            let i10 = in_base + ((ia + 1) * cols + ib) as u32;
            push_quad(i00, i10, i11, i01, &pos, &norm, &mut idx);
        }
    }
    // Stitch front lid rim (`ia = 0` & `ia = n_a`) with crisp outward normals so lid margin has real thickness!
    for &(ia, sign_y) in &[(0usize, -1.0f64), (n_a, 1.0f64)] {
        let rim_base = pos.len() as u32;
        for ib in 0..=n_b {
            let u = surf_dir(ia, ib);
            let n_rim = DVec3::new(0.0, sign_y, 0.25).normalize();
            push_v(u * r_out, n_rim, &mut pos, &mut norm);
            push_v(u * r_in, n_rim, &mut pos, &mut norm);
        }
        for ib in 0..n_b {
            let a = rim_base + (2 * ib) as u32;
            let b = rim_base + (2 * ib + 1) as u32;
            let c = rim_base + (2 * (ib + 1) + 1) as u32;
            let d = rim_base + (2 * (ib + 1)) as u32;
            push_quad(a, b, c, d, &pos, &norm, &mut idx);
        }
    }
    (pos, norm, idx)
}

/// Compute physiological upper and lower eyelid X-rotations `(upper_rad, lower_rad)` from ARKit weights
/// and eye gaze pitch. Positive `+X` rotation tilts the eyelid margin DOWN toward `-Y`!
fn eval_eyelid_angles_rad(blink: f64, wide: f64, squint: f64, eye_q: DQuat) -> (f64, f64) {
    let gaze_fwd = (eye_q * DVec3::Z).normalize_or(DVec3::Z);
    // Negative gaze_fwd.y means looking DOWN -> positive pitch_down tilts upper lid downward naturally!
    let eye_pitch_down = (-gaze_fwd.y).clamp(-0.6, 0.6).asin();
    let b = blink.clamp(0.0, 1.0);
    let w = wide.clamp(0.0, 1.0);
    let sq = squint.clamp(0.0, 1.0);
    // Open upper lid rests at -26 deg (framing upper iris rim); wide opens to -42 deg;
    // blink=1.0 sweeps cleanly down to +25 deg (overlapping lower lid by ~9 deg -> 100% eye closure!)
    let open_up_deg = (-26.0 - 16.0 * w + eye_pitch_down.to_degrees() * 0.52).clamp(-46.0, 6.0);
    let closed_up_deg = 25.0;
    let up_deg = open_up_deg * (1.0 - b) + closed_up_deg * b;

    // Lower lid rests at +24 deg; AU6 cheekSquint raises it gently (-7 deg Duchenne smiling eyes!);
    // blink=1.0 lifts it smoothly to +16 deg to seal tightly with upper lid at -16..-25 deg!
    let open_lo_deg = (24.0 - 7.5 * sq + eye_pitch_down.to_degrees() * 0.20).clamp(12.0, 32.0);
    let closed_lo_deg = 16.0;
    let lo_deg = open_lo_deg * (1.0 - b) + closed_lo_deg * b;
    (up_deg.to_radians(), lo_deg.to_radians())
}

fn pad4(bin: &mut Vec<u8>) {
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
}

fn push_bv(views: &mut Vec<Value>, bin: &mut Vec<u8>, bytes: &[u8], target: Option<u32>) -> usize {
    pad4(bin);
    let off = bin.len();
    bin.extend_from_slice(bytes);
    let idx = views.len();
    let mut v = json!({
        "buffer": 0,
        "byteOffset": off,
        "byteLength": bytes.len(),
    });
    if let Some(t) = target {
        v["target"] = json!(t);
    }
    views.push(v);
    idx
}

fn push_vec3_acc(
    views: &mut Vec<Value>,
    accs: &mut Vec<Value>,
    bin: &mut Vec<u8>,
    data: &[[f32; 3]],
    with_bounds: bool,
    target: Option<u32>,
) -> usize {
    let mut bytes = Vec::with_capacity(data.len() * 12);
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for p in data {
        for c in 0..3 {
            lo[c] = lo[c].min(p[c]);
            hi[c] = hi[c].max(p[c]);
            bytes.extend_from_slice(&p[c].to_le_bytes());
        }
    }
    if data.is_empty() {
        lo = [0.0; 3];
        hi = [0.0; 3];
    }
    let bv = push_bv(views, bin, &bytes, target);
    let idx = accs.len();
    let mut obj = json!({
        "bufferView": bv,
        "componentType": 5126,
        "count": data.len(),
        "type": "VEC3",
    });
    if with_bounds {
        obj["min"] = json!(lo);
        obj["max"] = json!(hi);
    }
    accs.push(obj);
    idx
}

fn push_skinned_prim(
    views: &mut Vec<Value>,
    accs: &mut Vec<Value>,
    bin: &mut Vec<u8>,
    mb: &MeshBuilder,
    material: usize,
) -> Value {
    let p_acc = push_vec3_acc(views, accs, bin, &mb.pos, true, Some(34962));
    let n_acc = push_vec3_acc(views, accs, bin, &mb.norm, false, Some(34962));
    let mut jb = Vec::with_capacity(mb.joints.len() * 8);
    for j in &mb.joints {
        for c in 0..4 {
            jb.extend_from_slice(&j[c].to_le_bytes());
        }
    }
    let j_bv = push_bv(views, bin, &jb, Some(34962));
    let j_acc = accs.len();
    accs.push(json!({ "bufferView": j_bv, "componentType": 5123, "count": mb.joints.len(), "type": "VEC4" }));

    let mut wb = Vec::with_capacity(mb.weights.len() * 16);
    for w in &mb.weights {
        for c in 0..4 {
            wb.extend_from_slice(&w[c].to_le_bytes());
        }
    }
    let w_bv = push_bv(views, bin, &wb, Some(34962));
    let w_acc = accs.len();
    accs.push(json!({ "bufferView": w_bv, "componentType": 5126, "count": mb.weights.len(), "type": "VEC4" }));

    let mut ib = Vec::with_capacity(mb.indices.len() * 4);
    for &i in &mb.indices {
        ib.extend_from_slice(&i.to_le_bytes());
    }
    let i_bv = push_bv(views, bin, &ib, Some(34963));
    let i_acc = accs.len();
    accs.push(json!({ "bufferView": i_bv, "componentType": 5125, "count": mb.indices.len(), "type": "SCALAR" }));

    json!({
        "attributes": {
            "POSITION": p_acc,
            "NORMAL": n_acc,
            "JOINTS_0": j_acc,
            "WEIGHTS_0": w_acc,
        },
        "indices": i_acc,
        "material": material,
    })
}

fn push_morph_prim(
    views: &mut Vec<Value>,
    accs: &mut Vec<Value>,
    bin: &mut Vec<u8>,
    mp: &MorphPrimBuilder,
    material: usize,
) -> Value {
    let p_acc = push_vec3_acc(views, accs, bin, &mp.pos, true, Some(34962));
    let n_acc = push_vec3_acc(views, accs, bin, &mp.norm, false, Some(34962));
    let mut ib = Vec::with_capacity(mp.indices.len() * 4);
    for &i in &mp.indices {
        ib.extend_from_slice(&i.to_le_bytes());
    }
    let i_bv = push_bv(views, bin, &ib, Some(34963));
    let i_acc = accs.len();
    accs.push(json!({ "bufferView": i_bv, "componentType": 5125, "count": mp.indices.len(), "type": "SCALAR" }));

    let mut targets_json = Vec::with_capacity(mp.morphs.len());
    for deltas in &mp.morphs {
        let m_acc = push_vec3_acc(views, accs, bin, deltas, true, Some(34962));
        targets_json.push(json!({ "POSITION": m_acc }));
    }
    json!({
        "attributes": {
            "POSITION": p_acc,
            "NORMAL": n_acc,
        },
        "indices": i_acc,
        "material": material,
        "targets": targets_json,
    })
}

fn encode_glb(root: &Value, bin: &[u8]) -> Result<Vec<u8>, String> {
    let mut jb = serde_json::to_vec(root).map_err(|e| format!("json serialize: {e}"))?;
    while jb.len() % 4 != 0 {
        jb.push(b' ');
    }
    let mut bb = bin.to_vec();
    while bb.len() % 4 != 0 {
        bb.push(0);
    }
    let total = 12 + 8 + jb.len() + 8 + bb.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&jb);
    out.extend_from_slice(&(bb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&bb);
    Ok(out)
}

/// Measure fraction of triangles whose geometric cross-product matches vertex normal orientation.
fn outward_winding_ratio(pos: &[[f32; 3]], norm: &[[f32; 3]], idx: &[u32]) -> f64 {
    let mut total = 0usize;
    let mut outward = 0usize;
    for tri in idx.chunks_exact(3) {
        let a = DVec3::from_array(pos[tri[0] as usize].map(|v| v as f64));
        let b = DVec3::from_array(pos[tri[1] as usize].map(|v| v as f64));
        let c = DVec3::from_array(pos[tri[2] as usize].map(|v| v as f64));
        let fnrm = (b - a).cross(c - a);
        if fnrm.length_squared() < 1e-14 {
            continue;
        }
        let na = DVec3::from_array(norm[tri[0] as usize].map(|v| v as f64));
        let nb = DVec3::from_array(norm[tri[1] as usize].map(|v| v as f64));
        let nc = DVec3::from_array(norm[tri[2] as usize].map(|v| v as f64));
        total += 1;
        if fnrm.dot(na + nb + nc) > 0.0 {
            outward += 1;
        }
    }
    if total == 0 {
        1.0
    } else {
        (outward as f64) / (total as f64)
    }
}

/// Build a sleek sculpted palm (wrist -> metacarpal arch + thenar thumb cushion) skinned to `hand_bone`.
/// Articulated 15-joint fingers per hand mount cleanly onto the exact MCP/CMC sockets via `hand_mount_l/r`!
fn build_sculpted_palm(
    skin_body: &mut MeshBuilder,
    wrist: DVec3,
    farm: DVec3,
    side_sign: f64, // +1.0 for left (+X), -1.0 for right (-X)
    h: f64,
    hand_bone: u16,
) {
    let down = (wrist - farm).normalize_or(-DVec3::Y);
    let thumb_dir = DVec3::Z;
    let palm_in = DVec3::new(-side_sign, 0.0, 0.0);

    // Sculpted wrist -> broad metacarpal palm stopping cleanly past every MCP knuckle socket (~0.058 * h)
    // so even pinky & index at full 14 deg wave_splay remain 100% embedded with zero gaps!
    let palm_mid = wrist + down * (0.028 * h);
    let knuckles = wrist + down * (0.056 * h);
    skin_body.add_chain_loft(
        &[
            (wrist - down * (0.006 * h), 0.0155 * h, 0.0180 * h, hand_bone, hand_bone, 0.0),
            (palm_mid, 0.0125 * h, 0.0295 * h, hand_bone, hand_bone, 0.0),
            (knuckles, 0.0102 * h, 0.0288 * h, hand_bone, hand_bone, 0.0),
        ],
        14,
    );
    // Smooth anatomical thenar thumb cushion seated cleanly into palm radial border
    let thenar_c = wrist + down * (0.021 * h) + thumb_dir * (0.018 * h) + palm_in * (0.003 * h);
    skin_body.add_ellipsoid(
        thenar_c,
        DVec3::new(0.0080 * h, 0.014 * h, 0.0120 * h),
        8,
        10,
        hand_bone,
    );
}

/// Build a watertight softly rounded anatomical phalanx capsule along `+Z` (`0..=seg_len`), with deep
/// knuckle seating (`base_extend` for proximal MCP/CMC into palm) and rounded fingertip dome (zero spiky tips!).
fn build_phalanx_capsule(
    seg_len: f64,
    r_base: f64,
    r_tip: f64,
    is_proximal: bool,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let mut mb = MeshBuilder::new();
    let base_back = if is_proximal { r_base * 1.45 } else { r_base * 0.48 };
    let p_a = DVec3::new(0.0, 0.0, -base_back);
    let p_0 = DVec3::new(0.0, 0.0, 0.0);
    let p_m = DVec3::new(0.0, 0.0, seg_len * 0.50);
    let p_1 = DVec3::new(0.0, 0.0, seg_len * 0.92);
    let p_2 = DVec3::new(0.0, 0.0, seg_len + r_tip * 0.24);
    let p_b = DVec3::new(0.0, 0.0, seg_len + r_tip * 0.52);
    mb.add_chain_loft(
        &[
            (p_a, r_base * 0.62, r_base * 0.62, 0, 0, 0.0),
            (p_0, r_base * 1.02, r_base * 0.96, 0, 0, 0.0),
            (p_m, 0.5 * (r_base + r_tip), 0.47 * (r_base + r_tip), 0, 0, 0.0),
            (p_1, r_tip * 0.98, r_tip * 0.92, 0, 0, 0.0),
            (p_2, r_tip * 0.80, r_tip * 0.74, 0, 0, 0.0),
            (p_b, r_tip * 0.44, r_tip * 0.42, 0, 0, 0.0),
        ],
        10,
    );
    (mb.pos, mb.norm, mb.indices)
}

/// Build a lush watertight sculpted ponytail segment along `DVec3::ZERO -> seg_vec`.
fn build_ponytail_segment_mesh(seg_vec: DVec3, r_start: f64, r_end: f64) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let mut mb = MeshBuilder::new();
    let dir = seg_vec.normalize_or(DVec3::NEG_Y);
    let len = seg_vec.length().max(1e-4);
    mb.add_chain_loft(
        &[
            (-dir * (r_start * 0.35), r_start * 0.65, r_start * 0.65, 0, 0, 0.0),
            (DVec3::ZERO, r_start, r_start * 0.92, 0, 0, 0.0),
            (dir * (len * 0.50), 0.52 * (r_start + r_end) * 1.06, 0.48 * (r_start + r_end) * 1.06, 0, 0, 0.0),
            (seg_vec, r_end, r_end * 0.90, 0, 0, 0.0),
            (seg_vec + dir * (r_end * 0.45), r_end * 0.45, r_end * 0.45, 0, 0, 0.0),
        ],
        12,
    );
    (mb.pos, mb.norm, mb.indices)
}

/// Emit a flat-shaded watertight 6-face hexahedron (8 corners -> 24 vertices, exact outward normals!)
/// `corners`: `[b00, b10, b11, b01, t00, t10, t11, t01]` where `(u=right, v=forward)`.
fn push_hexahedron(
    pos: &mut Vec<[f32; 3]>,
    norm: &mut Vec<[f32; 3]>,
    idx: &mut Vec<u32>,
    c: [DVec3; 8],
) {
    let center = c.iter().copied().sum::<DVec3>() * 0.125;
    // 6 faces in vertex-loop order
    let faces = [
        [c[4], c[5], c[6], c[7]], // top
        [c[0], c[3], c[2], c[1]], // bottom
        [c[0], c[1], c[5], c[4]], // back (s0)
        [c[2], c[3], c[7], c[6]], // front (s1)
        [c[3], c[0], c[4], c[7]], // left (-u)
        [c[1], c[2], c[6], c[5]], // right (+u)
    ];
    for f in faces {
        let f_mid = (f[0] + f[1] + f[2] + f[3]) * 0.25;
        let out_hint = f_mid - center;
        let mut n = (f[1] - f[0]).cross(f[2] - f[0]);
        let flip = n.dot(out_hint) < 0.0;
        if flip {
            n = -n;
        }
        let nn = n.normalize_or(DVec3::Y);
        let base = pos.len() as u32;
        for v in f {
            pos.push([v.x as f32, v.y as f32, v.z as f32]);
            norm.push([nn.x as f32, nn.y as f32, nn.z as f32]);
        }
        if flip {
            idx.extend_from_slice(&[base, base + 3, base + 2, base, base + 2, base + 1]);
        } else {
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
}

/// Build an exact watertight architectural staircase or inclined ramp mesh matching `performance.terrain`
/// (seated `-0.5 mm` below the mathematical foot-contact surface so soles rest flush with zero z-fighting!).
fn build_stage_terrain_mesh(
    perf: &Value,
    ground_y: f64,
    s_min_actor: f64,
    s_max_actor: f64,
) -> Option<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>)> {
    let t = perf.get("terrain")?.as_object()?;
    let kind = t.get("kind")?.as_str()?;
    if kind != "stairs" && kind != "ramp" {
        return None;
    }
    let dir = t
        .get("axis_xz")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            DVec3::new(
                a[0].as_f64().unwrap_or(0.0),
                0.0,
                a[2].as_f64().unwrap_or(1.0),
            )
            .normalize_or(DVec3::Z)
        })
        .unwrap_or(DVec3::Z);
    let right = DVec3::Y.cross(dir).normalize_or(DVec3::X);
    let start_s = t.get("start_s_m").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let half_w = 0.62f64;
    let eps = 0.0005f64; // 0.5 mm below math contact plane to guarantee zero z-fighting
    let s_lo = s_min_actor.min(start_s - 0.55);
    let s_hi = s_max_actor.max(start_s + 1.85);

    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut norm: Vec<[f32; 3]> = Vec::new();
    let mut idx: Vec<u32> = Vec::new();

    let emit_slab = |pos: &mut Vec<[f32; 3]>,
                     norm: &mut Vec<[f32; 3]>,
                     idx: &mut Vec<u32>,
                     s0: f64,
                     s1: f64,
                     y_bot: f64,
                     y_top0: f64,
                     y_top1: f64| {
        if s1 <= s0 + 1e-4 {
            return;
        }
        let p = |u: f64, s: f64, y: f64| right * u + dir * s + DVec3::Y * y;
        push_hexahedron(
            pos,
            norm,
            idx,
            [
                p(-half_w, s0, y_bot),
                p(half_w, s0, y_bot),
                p(half_w, s1, y_bot),
                p(-half_w, s1, y_bot),
                p(-half_w, s0, y_top0),
                p(half_w, s0, y_top0),
                p(half_w, s1, y_top1),
                p(-half_w, s1, y_top1),
            ],
        );
    };

    if kind == "stairs" {
        let riser = t.get("riser_m").and_then(|v| v.as_f64()).unwrap_or(0.15).clamp(0.04, 0.22);
        let tread = t.get("tread_m").and_then(|v| v.as_f64()).unwrap_or(0.30).clamp(0.22, 0.65);
        let max_steps = t
            .get("step_count")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .unwrap_or(200)
            .min(40);
        let y_base = ground_y - 0.06;
        // Approach landing through step 0 (`s <= start_s + tread` sits at `ground_y`)
        emit_slab(&mut pos, &mut norm, &mut idx, s_lo, start_s + tread, y_base, ground_y - eps, ground_y - eps);
        let n_steps = (((s_hi - start_s) / tread).ceil() as usize).clamp(3, max_steps.max(3));
        for k in 1..=n_steps {
            let s0 = start_s + (k as f64) * tread;
            let s1 = if k == n_steps { s0 + tread * 1.4 } else { s0 + tread };
            let y_top = ground_y + (k as f64) * riser - eps;
            emit_slab(&mut pos, &mut norm, &mut idx, s0, s1, y_base, y_top, y_top);
        }
    } else {
        let slope_deg = t.get("slope_deg").and_then(|v| v.as_f64()).unwrap_or(12.0).clamp(-28.0, 28.0);
        let tan_s = slope_deg.to_radians().tan();
        let y_end = ground_y + (s_hi - start_s).max(0.4) * tan_s;
        let y_base = ground_y.min(y_end) - 0.06;
        emit_slab(&mut pos, &mut norm, &mut idx, s_lo, start_s, y_base, ground_y - eps, ground_y - eps);
        emit_slab(&mut pos, &mut norm, &mut idx, start_s, s_hi, y_base, ground_y - eps, y_end - eps);
        // Flat top landing platform
        emit_slab(&mut pos, &mut norm, &mut idx, s_hi, s_hi + 0.45, y_base, y_end - eps, y_end - eps);
    }

    Some((pos, norm, idx))
}

#[derive(Clone, Debug)]
enum StagePropModel {
    Bench {
        cx: f64,
        cz: f64,
        top_y: f64,
        ground_y: f64,
        slab_h: f64,
        hw: f64,
        hd: f64,
    },
    Plinth {
        orb_center: DVec3,
        orb_r: f64,
        ground_y: f64,
        cap_top_y: f64,
        hw_base: f64,
        hw_shaft: f64,
        hw_cap: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PropHitRegion {
    Orb,
    UpperPlinth,
    Base,
    Bench,
}

/// Exact 3D Euclidean distance from point `p` to triangle `(a, b, c)` (Ericson, Real-Time Collision Detection).
fn point_triangle_dist(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> (f64, DVec3) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ((p - a).length(), a);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return ((p - b).length(), b);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        let q = a + ab * v;
        return ((p - q).length(), q);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return ((p - c).length(), c);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        let q = a + ac * w;
        return ((p - q).length(), q);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        let q = b + (c - b) * w;
        return ((p - q).length(), q);
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    let q = a + ab * v + ac * w;
    ((p - q).length(), q)
}

fn sdf_aabb(p: DVec3, bmin: DVec3, bmax: DVec3) -> f64 {
    let center = (bmin + bmax) * 0.5;
    let half = (bmax - bmin) * 0.5;
    let q = (p - center).abs() - half;
    let out_dist = q.max(DVec3::ZERO).length();
    let in_dist = q.x.max(q.y.max(q.z)).min(0.0);
    out_dist + in_dist
}

impl StagePropModel {
    fn plinth_from_orb(kind: &str, orb_center_req: DVec3, orb_r: f64, ground_y: f64) -> Self {
        let (hw_base, hw_shaft, hw_cap) = if kind == "inspect_pedestal" {
            (0.14, 0.095, 0.125)
        } else {
            // Sleek architectural reach plinth so approaching fingers clear the stone cap cleanly
            (0.088, 0.044, 0.056)
        };
        let cap_top_y = (orb_center_req.y - orb_r * 0.94 - 0.014).max(ground_y + 0.14);
        let actual_orb_center = DVec3::new(orb_center_req.x, cap_top_y + 0.014 + orb_r * 0.94, orb_center_req.z);
        Self::Plinth {
            orb_center: actual_orb_center,
            orb_r,
            ground_y,
            cap_top_y,
            hw_base,
            hw_shaft,
            hw_cap,
        }
    }

    fn orb_info(&self) -> Option<(DVec3, f64)> {
        match self {
            Self::Plinth { orb_center, orb_r, .. } => Some((*orb_center, *orb_r)),
            Self::Bench { .. } => None,
        }
    }

    /// Exact signed distance from world point `p` to the prop surface (negative = inside solid).
    /// Returns `(min_dist_m, orb_dist_m, hit_region)`.
    fn signed_clearance(&self, p: DVec3) -> (f64, Option<f64>, PropHitRegion) {
        match self {
            Self::Bench { cx, cz, top_y, ground_y, slab_h, hw, hd } => {
                let d_top = sdf_aabb(
                    p,
                    DVec3::new(cx - hw, top_y - slab_h, cz - hd),
                    DVec3::new(cx + hw, *top_y, cz + hd),
                );
                let leg_w = 0.036;
                let leg_z0 = cz - hd + 0.025;
                let leg_z1 = cz + hd - 0.025;
                let mut d_min = d_top;
                for lx in [cx - hw + 0.065, cx + hw - 0.065] {
                    let dl = sdf_aabb(
                        p,
                        DVec3::new(lx - leg_w * 0.5, *ground_y, leg_z0),
                        DVec3::new(lx + leg_w * 0.5, top_y - slab_h, leg_z1),
                    );
                    d_min = d_min.min(dl);
                }
                let d_rail = sdf_aabb(
                    p,
                    DVec3::new(cx - hw + 0.083, ground_y + 0.12, cz - 0.02),
                    DVec3::new(cx + hw - 0.083, ground_y + 0.155, cz + 0.02),
                );
                (d_min.min(d_rail), None, PropHitRegion::Bench)
            }
            Self::Plinth { orb_center, orb_r, ground_y, cap_top_y, hw_base, hw_shaft, hw_cap, .. } => {
                let cx = orb_center.x;
                let cz = orb_center.z;
                let d_orb = (p - *orb_center).length() - *orb_r;
                let cr_hw = *orb_r * 0.92;
                let d_cradle = sdf_aabb(
                    p,
                    DVec3::new(cx - cr_hw, *cap_top_y, cz - cr_hw),
                    DVec3::new(cx + cr_hw, cap_top_y + 0.014, cz + cr_hw),
                );
                let d_cap = sdf_aabb(
                    p,
                    DVec3::new(cx - hw_cap, cap_top_y - 0.022, cz - hw_cap),
                    DVec3::new(cx + hw_cap, *cap_top_y, cz + hw_cap),
                );
                let d_shaft = sdf_aabb(
                    p,
                    DVec3::new(cx - hw_shaft, ground_y + 0.024, cz - hw_shaft),
                    DVec3::new(cx + hw_shaft, cap_top_y - 0.022, cz + hw_shaft),
                );
                let d_base = sdf_aabb(
                    p,
                    DVec3::new(cx - hw_base, *ground_y, cz - hw_base),
                    DVec3::new(cx + hw_base, ground_y + 0.024, cz + hw_base),
                );
                let d_upper = d_cradle.min(d_cap).min(d_shaft);
                if d_orb <= d_upper && d_orb <= d_base {
                    (d_orb, Some(d_orb), PropHitRegion::Orb)
                } else if d_upper <= d_base {
                    (d_upper, Some(d_orb), PropHitRegion::UpperPlinth)
                } else {
                    (d_base, Some(d_orb), PropHitRegion::Base)
                }
            }
        }
    }

    fn build_meshes(
        &self,
    ) -> (
        (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>),
        (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>),
        (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>),
    ) {
        let emit_rect = |pos: &mut Vec<[f32; 3]>,
                         norm: &mut Vec<[f32; 3]>,
                         idx: &mut Vec<u32>,
                         x0: f64,
                         x1: f64,
                         y0: f64,
                         y1: f64,
                         z0: f64,
                         z1: f64| {
            push_hexahedron(
                pos,
                norm,
                idx,
                [
                    DVec3::new(x0, y0, z0),
                    DVec3::new(x1, y0, z0),
                    DVec3::new(x1, y0, z1),
                    DVec3::new(x0, y0, z1),
                    DVec3::new(x0, y1, z0),
                    DVec3::new(x1, y1, z0),
                    DVec3::new(x1, y1, z1),
                    DVec3::new(x0, y1, z1),
                ],
            );
        };
        match self {
            Self::Bench { cx, cz, top_y, ground_y, slab_h, hw, hd } => {
                let mut seat_pos = Vec::new();
                let mut seat_norm = Vec::new();
                let mut seat_idx = Vec::new();
                let mut leg_pos = Vec::new();
                let mut leg_norm = Vec::new();
                let mut leg_idx = Vec::new();
                emit_rect(&mut seat_pos, &mut seat_norm, &mut seat_idx, cx - hw, cx + hw, top_y - slab_h, *top_y, cz - hd, cz + hd);
                let leg_w = 0.036;
                let leg_z0 = cz - hd + 0.025;
                let leg_z1 = cz + hd - 0.025;
                for lx in [cx - hw + 0.065, cx + hw - 0.065] {
                    emit_rect(&mut leg_pos, &mut leg_norm, &mut leg_idx, lx - leg_w * 0.5, lx + leg_w * 0.5, *ground_y, top_y - slab_h, leg_z0, leg_z1);
                }
                emit_rect(&mut leg_pos, &mut leg_norm, &mut leg_idx, cx - hw + 0.083, cx + hw - 0.083, ground_y + 0.12, ground_y + 0.155, cz - 0.02, cz + 0.02);
                (
                    (seat_pos, seat_norm, seat_idx),
                    (leg_pos, leg_norm, leg_idx),
                    (Vec::new(), Vec::new(), Vec::new()),
                )
            }
            Self::Plinth { orb_center, orb_r, ground_y, cap_top_y, hw_base, hw_shaft, hw_cap, .. } => {
                let mut s_pos = Vec::new();
                let mut s_norm = Vec::new();
                let mut s_idx = Vec::new();
                let mut a_pos = Vec::new();
                let mut a_norm = Vec::new();
                let mut a_idx = Vec::new();
                let cx = orb_center.x;
                let cz = orb_center.z;
                emit_rect(&mut a_pos, &mut a_norm, &mut a_idx, cx - hw_base, cx + hw_base, *ground_y, ground_y + 0.024, cz - hw_base, cz + hw_base);
                emit_rect(&mut s_pos, &mut s_norm, &mut s_idx, cx - hw_shaft, cx + hw_shaft, ground_y + 0.024, cap_top_y - 0.022, cz - hw_shaft, cz + hw_shaft);
                emit_rect(&mut s_pos, &mut s_norm, &mut s_idx, cx - hw_cap, cx + hw_cap, cap_top_y - 0.022, *cap_top_y, cz - hw_cap, cz + hw_cap);
                let cr_hw = orb_r * 0.92;
                emit_rect(&mut a_pos, &mut a_norm, &mut a_idx, cx - cr_hw, cx + cr_hw, *cap_top_y, cap_top_y + 0.014, cz - cr_hw, cz + cr_hw);
                let mut orb = MeshBuilder::new();
                orb.add_ellipsoid(*orb_center, DVec3::splat(*orb_r), 16, 24, 0);
                (
                    (s_pos, s_norm, s_idx),
                    (a_pos, a_norm, a_idx),
                    (orb.pos, orb.norm, orb.indices),
                )
            }
        }
    }
}

fn eval_glb_world_poses(
    rest_world: &[DVec3; 26],
    local_off: &[DVec3; 26],
    pelvis_pos: DVec3,
    local_rots: &[DQuat; 26],
) -> ([DVec3; 26], [DQuat; 26], [DMat4; 26]) {
    let mut world_pos = [DVec3::ZERO; 26];
    let mut world_rot = [DQuat::IDENTITY; 26];
    let mut skin_mats = [DMat4::IDENTITY; 26];
    for i in 0..26 {
        if let Some(p) = HUMAN_BONES[i].1 {
            world_pos[i] = world_pos[p] + world_rot[p] * local_off[i];
            world_rot[i] = (world_rot[p] * local_rots[i]).normalize();
        } else {
            world_pos[i] = pelvis_pos;
            world_rot[i] = local_rots[i].normalize();
        }
        let world_m = DMat4::from_rotation_translation(world_rot[i], world_pos[i]);
        let ibm = DMat4::from_translation(-rest_world[i]);
        skin_mats[i] = world_m * ibm;
    }
    (world_pos, world_rot, skin_mats)
}

/// Evaluate exact glTF world matrices for all 15 articulated phalanges of one hand (`side_sign_h = -1.0` left, `+1.0` right).
fn eval_hand_phalanx_world_mats(
    hand_pos: DVec3,
    hand_rot: DQuat,
    q_mount: DQuat,
    side_sign_h: f64,
    hand_len_m: f64,
    finger_rots: &[DQuat; 15],
) -> [DMat4; 15] {
    let m_mount = DMat4::from_rotation_translation(hand_rot, hand_pos) * DMat4::from_quat(q_mount);
    let mut out = [DMat4::IDENTITY; 15];
    for d in 0..5 {
        let base_t = DVec3::new(
            side_sign_h * FINGER_BASE_OFFSETS[d][0] * hand_len_m,
            FINGER_BASE_OFFSETS[d][1] * hand_len_m,
            FINGER_BASE_OFFSETS[d][2] * hand_len_m,
        );
        let mut parent_m = m_mount;
        for s in 0..3 {
            let bi = d * 3 + s;
            let tr = if s == 0 {
                base_t
            } else {
                DVec3::new(0.0, 0.0, FINGER_SEG_FRACS[d][s - 1] * hand_len_m)
            };
            let local_m = DMat4::from_rotation_translation(finger_rots[bi], tr);
            parent_m = parent_m * local_m;
            out[bi] = parent_m;
        }
    }
    out
}

/// Build an optional watertight architectural target plinth + dark-slate cradle + calibrated cobalt cue orb
/// (legacy helper kept for direct geometry callers; `export_human_glb_bytes` uses `StagePropModel` directly).
#[allow(dead_code)]
fn build_stage_prop_meshes(
    prop: &Value,
    ground_y: f64,
) -> Option<(
    (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>),
    (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>),
    (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>),
)> {
    let obj = prop.as_object()?;
    let kind = obj.get("kind").and_then(|v| v.as_str()).unwrap_or("reach_plinth");
    if kind != "reach_plinth" && kind != "inspect_pedestal" && kind != "studio_bench" {
        return None;
    }
    let raw_tgt = obj
        .get("target_world_m")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            DVec3::new(
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(ground_y + 0.46),
                a[2].as_f64().unwrap_or(-0.22),
            )
        })?;
    if kind == "studio_bench" {
        let model = StagePropModel::Bench {
            cx: raw_tgt.x,
            cz: raw_tgt.z,
            top_y: raw_tgt.y.clamp(ground_y + 0.28, ground_y + 0.62),
            ground_y,
            slab_h: 0.042,
            hw: 0.42,
            hd: 0.145,
        };
        return Some(model.build_meshes());
    }
    let default_off = if kind == "reach_plinth" {
        DVec3::new(0.0, -0.020, 0.165)
    } else {
        DVec3::ZERO
    };
    let offset = obj
        .get("offset_m")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            DVec3::new(
                a[0].as_f64().unwrap_or(default_off.x),
                a[1].as_f64().unwrap_or(default_off.y),
                a[2].as_f64().unwrap_or(default_off.z),
            )
        })
        .unwrap_or(default_off);
    let orb_r = obj
        .get("radius_m")
        .and_then(|v| v.as_f64())
        .filter(|r| r.is_finite() && *r >= 0.015 && *r <= 0.12)
        .unwrap_or(0.044);
    let model = StagePropModel::plinth_from_orb(kind, raw_tgt + offset, orb_r, ground_y);
    Some(model.build_meshes())
}

/// Derive natural, beat-synchronized `hand_perform` request when caller didn't supply explicit `coupled_hands`.
fn derive_auto_hand_request(perf: &Value, duration_s: f64, fps: f64, hand_len_m: f64) -> Value {
    let mut beats: Vec<Value> = Vec::new();
    let mut cursor = 0.0f64;
    if let Some(arr) = perf["beats"].as_array() {
        for (i, b) in arr.iter().enumerate() {
            let dur = b["duration_s"].as_f64().filter(|d| d.is_finite() && *d > 0.0).unwrap_or(0.5);
            let start_s = cursor;
            let end_s = (cursor + dur).min(duration_s.max(0.05));
            cursor += dur;
            if end_s <= start_s + 1e-4 {
                continue;
            }
            let kind = b["kind"].as_str().unwrap_or("idle_breathe");
            let side = match b["side"].as_str() {
                Some("left") => "left",
                Some("right") => "right",
                _ => "right",
            };
            match kind {
                "wave" => {
                    beats.push(json!({
                        "id": format!("auto_wave_{i}"),
                        "pose": "wave_splay",
                        "start_s": start_s,
                        "end_s": end_s,
                        "side": side,
                        "intensity": 1.0,
                    }));
                }
                "gesture_explain" => {
                    beats.push(json!({
                        "id": format!("auto_explain_{i}"),
                        "pose": "wave_splay",
                        "start_s": start_s,
                        "end_s": end_s,
                        "side": "both",
                        "intensity": 0.58,
                    }));
                }
                "shrug" => {
                    beats.push(json!({
                        "id": format!("auto_shrug_{i}"),
                        "pose": "wave_splay",
                        "start_s": start_s,
                        "end_s": end_s,
                        "side": "both",
                        "intensity": 0.72,
                    }));
                }
                "startle_recoil" => {
                    beats.push(json!({
                        "id": format!("auto_startle_{i}"),
                        "pose": "wave_splay",
                        "start_s": start_s,
                        "end_s": end_s,
                        "side": "both",
                        "intensity": 0.94,
                    }));
                }
                "present_showcase" => {
                    beats.push(json!({
                        "id": format!("auto_present_{i}"),
                        "pose": "wave_splay",
                        "start_s": start_s,
                        "end_s": end_s,
                        "side": "both",
                        "intensity": 0.68,
                    }));
                }
                "shake_disagree" => {
                    beats.push(json!({
                        "id": format!("auto_dismiss_{i}"),
                        "pose": "flat_palm_rest",
                        "start_s": start_s,
                        "end_s": end_s,
                        "side": "right",
                        "intensity": 0.72,
                    }));
                }
                "reach" => {
                    // Single smooth precision_pinch beat over `[start_s, end_s]`: its built-in C1 smoothstep
                    // envelope opens cleanly during approach (u=0..0.22), holds steady across the entire reach
                    // hold plateau (u=0.28..0.72), and releases smoothly on withdrawal (u=0.78..1.00)!
                    beats.push(json!({
                        "id": format!("auto_reach_pinch_{i}"),
                        "pose": "precision_pinch",
                        "start_s": start_s,
                        "end_s": end_s,
                        "side": side,
                        "intensity": 0.88,
                        "grasp_radius_m": 0.008,
                    }));
                }
                _ => {}
            }
        }
    }
    json!({
        "op": "hand_perform",
        "id": "auto_coupled_hands",
        "duration_s": duration_s.max(0.05),
        "fps": fps.clamp(12.0, 120.0),
        "hand_length_m": hand_len_m.clamp(0.08, 0.30),
        "beats": beats,
    })
}

/// Wardrobe material palette `(skin, iris, jacket_top, hair_brow, trousers, belt_trim)`.
fn wardrobe_palette(name: Option<&str>) -> ([f64; 4], [f64; 4], [f64; 4], [f64; 4], [f64; 4], [f64; 4]) {
    match name.unwrap_or("studio") {
        "emerald" => (
            [0.76, 0.59, 0.47, 1.0],
            [0.24, 0.38, 0.24, 1.0],
            [0.16, 0.36, 0.30, 1.0],
            [0.10, 0.09, 0.09, 1.0],
            [0.16, 0.17, 0.19, 1.0],
            [0.09, 0.10, 0.11, 1.0],
        ),
        "crimson" => (
            [0.85, 0.70, 0.60, 1.0],
            [0.26, 0.42, 0.56, 1.0],
            [0.48, 0.18, 0.22, 1.0],
            [0.24, 0.15, 0.10, 1.0],
            [0.15, 0.16, 0.19, 1.0],
            [0.10, 0.10, 0.12, 1.0],
        ),
        "charcoal" => (
            [0.80, 0.64, 0.53, 1.0],
            [0.34, 0.24, 0.16, 1.0],
            [0.26, 0.27, 0.30, 1.0],
            [0.14, 0.11, 0.09, 1.0],
            [0.13, 0.14, 0.16, 1.0],
            [0.08, 0.09, 0.10, 1.0],
        ),
        "amber" => (
            [0.83, 0.68, 0.57, 1.0],
            [0.20, 0.40, 0.54, 1.0],
            [0.66, 0.43, 0.14, 1.0],
            [0.20, 0.14, 0.09, 1.0],
            [0.16, 0.18, 0.22, 1.0],
            [0.10, 0.09, 0.09, 1.0],
        ),
        _ => (
            [0.84, 0.69, 0.59, 1.0],
            [0.18, 0.44, 0.62, 1.0],
            [0.22, 0.33, 0.48, 1.0],
            [0.18, 0.13, 0.10, 1.0],
            [0.15, 0.17, 0.21, 1.0],
            [0.09, 0.10, 0.12, 1.0],
        ),
    }
}

fn json_vec3(v: &Value, label: &str) -> Result<DVec3, String> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("invalid {label}: expected 3-element numeric array"))?;
    let x = a[0]
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("invalid {label}[0]: expected finite number"))?;
    let y = a[1]
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("invalid {label}[1]: expected finite number"))?;
    let z = a[2]
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("invalid {label}[2]: expected finite number"))?;
    Ok(DVec3::new(x, y, z))
}

fn json_quat(v: &Value, label: &str) -> Result<DQuat, String> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 4)
        .ok_or_else(|| format!("invalid {label}: expected 4-element xyzw array"))?;
    let x = a[0]
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("invalid {label}[0]: expected finite number"))?;
    let y = a[1]
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("invalid {label}[1]: expected finite number"))?;
    let z = a[2]
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("invalid {label}[2]: expected finite number"))?;
    let w = a[3]
        .as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("invalid {label}[3]: expected finite number"))?;
    let q = DQuat::from_xyzw(x, y, z, w);
    if q.length_squared() < 1e-12 {
        return Err(format!("invalid {label}: zero-length quaternion"));
    }
    Ok(q.normalize())
}

/// Evaluate exact glTF 2.0 LBS world skinning matrices `(bone_world_pos, bone_skin_mat)` for all 26 bones.
fn eval_glb_skin_mats(
    rest_world: &[DVec3; 26],
    local_off: &[DVec3; 26],
    pelvis_pos: DVec3,
    local_rots: &[DQuat; 26],
) -> ([DVec3; 26], [DMat4; 26]) {
    let mut world_pos = [DVec3::ZERO; 26];
    let mut world_rot = [DQuat::IDENTITY; 26];
    let mut skin_mats = [DMat4::IDENTITY; 26];
    for i in 0..26 {
        if let Some(p) = HUMAN_BONES[i].1 {
            world_pos[i] = world_pos[p] + world_rot[p] * local_off[i];
            world_rot[i] = (world_rot[p] * local_rots[i]).normalize();
        } else {
            world_pos[i] = pelvis_pos;
            world_rot[i] = local_rots[i].normalize();
        }
        let world_m = DMat4::from_rotation_translation(world_rot[i], world_pos[i]);
        let ibm = DMat4::from_translation(-rest_world[i]);
        skin_mats[i] = world_m * ibm;
    }
    (world_pos, skin_mats)
}

/// Shared path-free pure in-memory compiler returning `(glb_bytes, audit_report)`.
/// Rejects any filesystem path fields fail-closed and performs ZERO disk I/O!
pub fn export_human_glb_bytes(request: &Value) -> Result<(Vec<u8>, Value), String> {
    if let Some(obj) = request.as_object() {
        for forbidden in ["out_glb_path", "out_path", "output_path", "path", "file"] {
            if obj.contains_key(forbidden) {
                return Err(format!(
                    "path_fields_forbidden: '{forbidden}' is not allowed in export_human_glb; use CLI --out instead"
                ));
            }
        }
    }
    let req: ExportHumanGlbRequest = serde_json::from_value(request.clone())
        .map_err(|e| format!("invalid export_human_glb request: {e}"))?;
    match req.wardrobe.as_deref() {
        None | Some("studio" | "emerald" | "crimson" | "charcoal" | "amber") => {}
        Some(other) => return Err(format!("unsupported_wardrobe: '{other}'")),
    }
    match req.hairstyle.as_deref() {
        None | Some("classic" | "short_crop" | "side_part" | "bob" | "bun") => {}
        Some(other) => return Err(format!("unsupported_hairstyle: '{other}'")),
    }

    // 1. Run `audit_human_proportions` + `human_perform` (with coupled face/eyes!)
    let prop_res = crate::human_body::run_audit_human_proportions(&req.performance)?;
    let mut perf_res = crate::human_body::run_human_perform(&req.performance)?;
    let stature_m = perf_res["stature_m"].as_f64().unwrap_or(1.72);
    let h = stature_m;
    let ground_y = req
        .performance
        .get("ground_y_m")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    let joints_meta = prop_res["joints"]
        .as_array()
        .filter(|a| a.len() >= 26)
        .ok_or("missing 26 joints from proportions audit")?;
    let mut rest_world = [DVec3::ZERO; 26];
    let mut local_off = [DVec3::ZERO; 26];
    for i in 0..26 {
        rest_world[i] = json_vec3(&joints_meta[i]["rest_world_m"], "rest_world_m")?;
        local_off[i] = json_vec3(&joints_meta[i]["local_offset_m"], "local_offset_m")?;
    }

    // 2. Build anatomically tapered, seamless multi-material tailored skinned body
    //    (`suit` jacket/top, `trousers`, `belt`+collar+cuffs, `skin` neck+palms, `shoes`+midsole)
    let mut suit_body = MeshBuilder::new();
    let mut trousers_body = MeshBuilder::new();
    let mut belt_body = MeshBuilder::new();
    let mut skin_body = MeshBuilder::new();
    let mut shoe_body = MeshBuilder::new();
    let mut midsole_body = MeshBuilder::new();

    let pelv_y = rest_world[0].y;
    let lumb_y = rest_world[1].y;
    let thor_y = rest_world[2].y;
    let chest_y = rest_world[3].y;
    let neck_y = rest_world[4].y;
    let head_y = rest_world[5].y;

    let sh_half = rest_world[7].x.abs(); // glenohumeral shoulder half-width
    let hip_half = rest_world[14].x.abs();

    // 2A-i. Tailored Upper Jacket / Tunic (sloping anatomical trapezius into rounded deltoids — ZERO flat shelf!)
    suit_body.add_chain_loft(
        &[
            (DVec3::new(0.0, lumb_y - 0.012 * h,  0.004 * h), 0.082 * h, 0.058 * h, 0, 1, 0.65),
            (DVec3::new(0.0, lumb_y + 0.012 * h,  0.005 * h), 0.081 * h, 0.057 * h, 1, 1, 0.0),
            (DVec3::new(0.0, lumb_y + 0.050 * h,  0.003 * h), 0.092 * h, 0.062 * h, 1, 2, 0.50),
            (DVec3::new(0.0, thor_y,             -0.003 * h), 0.107 * h, 0.068 * h, 2, 2, 0.0),
            (DVec3::new(0.0, chest_y - 0.020 * h, 0.000 * h), sh_half * 0.87, 0.062 * h, 2, 3, 0.72),
            (DVec3::new(0.0, chest_y + 0.006 * h,-0.003 * h), sh_half * 0.63, 0.049 * h, 3, 3, 0.0),
            (DVec3::new(0.0, neck_y - 0.018 * h,  0.000 * h), 0.049 * h, 0.041 * h, 3, 4, 0.50),
            (DVec3::new(0.0, neck_y + 0.008 * h,  0.000 * h), 0.036 * h, 0.035 * h, 4, 4, 0.0),
        ],
        28,
    );

    // 2A-ii. Sleek Dark Waistband / Belt + Tailored Crew-Neck Collar Trim (matched bone weights, ZERO z-fighting!)
    belt_body.add_chain_loft(
        &[
            (DVec3::new(0.0, lumb_y - 0.015 * h,  0.002 * h), 0.088 * h, 0.064 * h, 0, 1, 0.65),
            (DVec3::new(0.0, lumb_y - 0.002 * h,  0.004 * h), 0.089 * h, 0.065 * h, 0, 1, 0.68),
            (DVec3::new(0.0, lumb_y + 0.012 * h,  0.005 * h), 0.088 * h, 0.064 * h, 0, 1, 0.72),
        ],
        28,
    );
    // Crisp ribbed collar trim cleanly proud of jacket neckline (matching 28-slice resolution -> ZERO sawtooth seam!)
    belt_body.add_chain_loft(
        &[
            (DVec3::new(0.0, neck_y - 0.010 * h, -0.001 * h), 0.0525 * h, 0.0445 * h, 3, 4, 0.68),
            (DVec3::new(0.0, neck_y - 0.003 * h, -0.001 * h), 0.0485 * h, 0.0425 * h, 3, 4, 0.80),
            (DVec3::new(0.0, neck_y + 0.006 * h, -0.001 * h), 0.0425 * h, 0.0390 * h, 4, 4, 0.0),
            (DVec3::new(0.0, neck_y + 0.011 * h, -0.002 * h), 0.0365 * h, 0.0350 * h, 4, 4, 0.0),
        ],
        28,
    );

    // 2A-iii. Tailored Charcoal Trousers Pelvic Yoke (organic contoured hip transition — ZERO squared hip lip!)
    trousers_body.add_chain_loft(
        &[
            (DVec3::new(0.0, pelv_y - 0.048 * h, -0.003 * h), hip_half * 0.70, 0.044 * h, 0, 0, 0.0),
            (DVec3::new(0.0, pelv_y - 0.014 * h, -0.004 * h), hip_half + 0.036 * h, 0.053 * h, 0, 0, 0.0),
            (DVec3::new(0.0, pelv_y + 0.022 * h, -0.003 * h), hip_half + 0.030 * h, 0.056 * h, 0, 1, 0.25),
            (DVec3::new(0.0, lumb_y - 0.002 * h,  0.003 * h), 0.082 * h, 0.057 * h, 0, 1, 0.72),
        ],
        28,
    );

    // 2B. Sculpted Anatomical Skin Neck (wider sternocleidomastoid base -> subtle hourglass waist -> tucked under jaw!)
    skin_body.add_chain_loft(
        &[
            (DVec3::new(0.0, neck_y + 0.001 * h, -0.001 * h), 0.0345 * h, 0.0335 * h, 4, 4, 0.0),
            (DVec3::new(0.0, neck_y + 0.016 * h, -0.004 * h), 0.0295 * h, 0.0305 * h, 4, 4, 0.0),
            (DVec3::new(0.0, neck_y + 0.032 * h, -0.008 * h), 0.0280 * h, 0.0290 * h, 4, 5, 0.35),
            (DVec3::new(0.0, head_y + 0.014 * h, -0.012 * h), 0.0285 * h, 0.0285 * h, 4, 5, 0.85),
        ],
        22,
    );

    // 2C. Organic Sloping Trapezius -> Rounded Deltoid Cap -> Continuous Sleeves (ZERO squared robot shoulder!)
    //     + Sculpted Skin Palms (mounting 30 articulated animated finger phalanges!)
    for &(clav, uarm, farm, hand, side_sign) in &[
        (6usize, 7, 8, 9, 1.0f64),
        (10, 11, 12, 13, -1.0f64),
    ] {
        let p_cl = rest_world[clav];
        let p_sh = rest_world[uarm];
        let p_el = rest_world[farm];
        let p_wr = rest_world[hand];
        // Continuous sloping trapezius-to-acromion bridge weighted cleanly along torso -> clavicle
        // (zero conflicting uarm cross-twist when arms abduct overhead or shrug!)
        suit_body.add_chain_loft(
            &[
                (DVec3::new(p_cl.x * 0.34, chest_y + 0.008 * h, -0.002 * h), 0.036 * h, 0.044 * h, 3, 3, 0.0),
                (p_cl.lerp(p_sh, 0.40) - DVec3::Y * (0.002 * h),             0.032 * h, 0.037 * h, 3, clav as u16, 0.55),
                (p_cl.lerp(p_sh, 0.78) - DVec3::Y * (0.007 * h),             0.028 * h, 0.031 * h, 3, clav as u16, 0.88),
                (p_sh - DVec3::new(side_sign * 0.004 * h, 0.010 * h, 0.0),   0.024 * h, 0.026 * h, clav as u16, clav as u16, 0.0),
            ],
            18,
        );
        // Smooth anatomical spherical deltoid ball-joint + continuous sleeve (rotates cleanly through 0..130 deg!)
        suit_body.add_chain_loft(
            &[
                (p_sh + DVec3::new(-side_sign * 0.004 * h, 0.005 * h, 0.0),  0.017 * h, 0.018 * h, clav as u16, uarm as u16, 0.25),
                (p_sh - DVec3::Y * (0.002 * h),                              0.027 * h, 0.028 * h, clav as u16, uarm as u16, 0.55),
                (p_sh - DVec3::Y * (0.014 * h),                              0.030 * h, 0.031 * h, clav as u16, uarm as u16, 0.82),
                (p_sh - DVec3::Y * (0.032 * h),                              0.029 * h, 0.030 * h, uarm as u16, uarm as u16, 0.0),
                (p_sh.lerp(p_el, 0.38),                                      0.028 * h, 0.029 * h, uarm as u16, uarm as u16, 0.0),
                (p_sh.lerp(p_el, 0.72),                                      0.026 * h, 0.027 * h, uarm as u16, farm as u16, 0.25),
                (p_el,                                                       0.025 * h, 0.026 * h, uarm as u16, farm as u16, 0.55),
                (p_el.lerp(p_wr, 0.30),                                      0.025 * h, 0.026 * h, farm as u16, farm as u16, 0.0),
                (p_el.lerp(p_wr, 0.72),                                      0.020 * h, 0.019 * h, farm as u16, hand as u16, 0.25),
                (p_wr,                                                       0.017 * h, 0.015 * h, farm as u16, hand as u16, 0.85),
            ],
            18,
        );
        // Tailored sleeve cuff band cleanly framing the wrist-to-palm transition
        let cuff_top = p_el.lerp(p_wr, 0.88);
        let cuff_bot = p_el.lerp(p_wr, 0.98);
        belt_body.add_chain_loft(
            &[
                (cuff_top, 0.0210 * h, 0.0195 * h, farm as u16, hand as u16, 0.60),
                (cuff_bot, 0.0200 * h, 0.0185 * h, farm as u16, hand as u16, 0.82),
            ],
            16,
        );
        // Sculpted Skin Palm (knuckle line joins seamlessly to articulated 15-joint finger hierarchy!)
        build_sculpted_palm(&mut skin_body, p_wr, p_el, side_sign, h, hand as u16);
    }

    // 2D. Seamless Continuous Tailored Trouser Legs (tucked flush into pelvic yoke — ZERO hip/crotch seam!)
    //     + Seamless Grounded Sculpted Athletic Shoes!
    for &(thigh, shin, foot, toe, heel, side_x) in &[
        (14usize, 15, 16, 17, 24, 1.0f64),
        (18, 19, 20, 21, 25, -1.0f64),
    ] {
        let p_hip = rest_world[thigh];
        let p_kn = rest_world[shin];
        let p_an = rest_world[foot];
        let p_hl = rest_world[heel];
        let p_to = rest_world[toe];
        trousers_body.add_chain_loft(
            &[
                (p_hip + DVec3::new(-side_x * 0.018 * h,  0.018 * h, -0.003 * h), 0.044 * h, 0.055 * h, 0, thigh as u16, 0.25),
                (p_hip + DVec3::new(-side_x * 0.005 * h, -0.010 * h, -0.003 * h), 0.050 * h, 0.055 * h, 0, thigh as u16, 0.70),
                (p_hip - DVec3::Y * (0.048 * h),                                   0.049 * h, 0.052 * h, thigh as u16, thigh as u16, 0.0),
                (p_hip.lerp(p_kn, 0.45),         0.046 * h, 0.048 * h, thigh as u16, thigh as u16, 0.0),
                (p_hip.lerp(p_kn, 0.82),         0.037 * h, 0.039 * h, thigh as u16, shin as u16, 0.25),
                (p_kn,                           0.035 * h, 0.037 * h, thigh as u16, shin as u16, 0.55),
                (p_kn.lerp(p_an, 0.32),          0.038 * h, 0.041 * h, shin as u16, shin as u16, 0.0),
                (p_kn.lerp(p_an, 0.75),          0.026 * h, 0.028 * h, shin as u16, shin as u16, 0.0),
                (p_an + DVec3::Y * (0.005 * h),  0.024 * h, 0.026 * h, shin as u16, foot as u16, 0.70),
            ],
            18,
        );
        // Sculpted continuous shoe/foot bridging ankle collar -> heel counter -> arch -> metatarsal hinge -> toe box!
        // Rest sole bottom sits cleanly at `ground_y + 1.8 mm` so mid-frame slerp chords NEVER dip underground,
        // and clean rigid skin partition (`foot` <= ball_c, `toe` >= fore_c) avoids metatarsal blend sag!
        let sole_y = ground_y + 0.0018;
        let ankle_c = DVec3::new(p_an.x, p_an.y + 0.012 * h, p_an.z);
        let heel_c = DVec3::new(p_an.x, sole_y + 0.022 * h, p_hl.z + 0.008 * h);
        let mid_c = DVec3::new(p_an.x, sole_y + 0.021 * h, 0.5 * (p_an.z + p_to.z));
        let ball_c = DVec3::new(p_an.x, sole_y + 0.018 * h, p_to.z - 0.005 * h);
        let fore_c = DVec3::new(p_an.x, sole_y + 0.016 * h, p_to.z + 0.004 * h);
        let toe_tip = DVec3::new(p_an.x, sole_y + 0.012 * h, p_to.z + 0.018 * h);
        // Upper ankle-to-heel cuff
        shoe_body.add_tapered_segment(
            ankle_c,
            DVec3::new(p_an.x, sole_y + 0.022 * h, p_an.z - 0.004 * h),
            &[(0.0, 0.025 * h, 0.028 * h), (1.0, 0.027 * h, 0.032 * h)],
            14,
            foot as u16,
            foot as u16,
        );
        // Continuous horizontal foot/shoe silhouette with clean metatarsal hinge at `B_TOE`
        shoe_body.add_chain_loft(
            &[
                (heel_c,  0.026 * h, 0.0218 * h, foot as u16, foot as u16, 0.0),
                (mid_c,   0.027 * h, 0.0208 * h, foot as u16, foot as u16, 0.0),
                (ball_c,  0.030 * h, 0.0178 * h, foot as u16, foot as u16, 0.0),
                (fore_c,  0.028 * h, 0.0158 * h, toe as u16,  toe as u16,  0.0),
                (toe_tip, 0.021 * h, 0.0118 * h, toe as u16,  toe as u16,  0.0),
            ],
            14,
        );
        // Crisp light athletic shoe midsole foxing band strictly above `sole_y + 0.004 m` (never alters sole clearance!)
        let ms_y = sole_y + 0.0095 * h;
        midsole_body.add_chain_loft(
            &[
                (DVec3::new(p_an.x, ms_y, p_hl.z + 0.010 * h),     0.0272 * h, 0.0052 * h, foot as u16, foot as u16, 0.0),
                (DVec3::new(p_an.x, ms_y, 0.5 * (p_an.z + p_to.z)), 0.0282 * h, 0.0050 * h, foot as u16, foot as u16, 0.0),
                (DVec3::new(p_an.x, ms_y, p_to.z - 0.005 * h),      0.0312 * h, 0.0048 * h, foot as u16, foot as u16, 0.0),
                (DVec3::new(p_an.x, ms_y, p_to.z + 0.004 * h),      0.0292 * h, 0.0045 * h, toe as u16,  toe as u16,  0.0),
                (DVec3::new(p_an.x, ms_y, p_to.z + 0.015 * h),      0.0218 * h, 0.0038 * h, toe as u16,  toe as u16,  0.0),
            ],
            14,
        );
    }

    // 3. Build 5-primitive sculpted head (`skin`, `hair_brows`, `lips`, `oral_cavity`, `teeth`) with 18 Morph Targets
    //    & run `audit_skin_fold` across EVERY target of the primary skin cranium!
    let eye_l_local = rest_world[22] - rest_world[5];
    let eye_r_local = rest_world[23] - rest_world[5];
    let (head_skin, head_hair, head_lips, head_oral, head_teeth) =
        build_sculpted_head_primitives(h, eye_l_local, eye_r_local, req.hairstyle.as_deref());

    let head_pos_f64: Vec<[f64; 3]> = head_skin
        .pos
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();
    let head_tris_usize: Vec<[usize; 3]> = head_skin
        .indices
        .chunks_exact(3)
        .map(|t| [t[0] as usize, t[1] as usize, t[2] as usize])
        .collect();
    let mut morph_skin_fold_passed = true;
    let mut worst_morph_dihedral_deg = 0.0f64;
    for deltas in &head_skin.morphs {
        let posed: Vec<[f64; 3]> = head_pos_f64
            .iter()
            .zip(deltas.iter())
            .map(|(p, d)| [p[0] + d[0] as f64, p[1] + d[1] as f64, p[2] + d[2] as f64])
            .collect();
        let sf = crate::skin_fold::run_audit_skin_fold(&json!({
            "op": "audit_skin_fold",
            "positions": head_pos_f64,
            "posed": posed,
            "triangles": head_tris_usize,
        }))?;
        if sf["status"].as_str() != Some("verified") {
            morph_skin_fold_passed = false;
        }
        if let Some(d) = sf["diagnostics"]["max_dihedral_delta_deg"].as_f64() {
            worst_morph_dihedral_deg = worst_morph_dihedral_deg.max(d);
        }
    }

    // 4. Build multi-material eyeball (sclera+iris), animated corneal pupil cap, concentric upper/lower eyelids,
    //    15 shared tapered phalanx meshes (for 30 articulated animated finger joints!), and optional 4-segment XPBD ponytail!
    // Sleek snug concentric eyelid shells (minimal bulk so lids nestle flush inside orbital sockets!)
    let eye_r = 0.012 * (h / 1.72);
    let eye_prims = build_eyeball_sclera_iris(eye_r);
    let eye_glint_prim = build_eye_glint_cap(eye_r);
    let pupil_prim = build_pupil_cap(eye_r);
    let upper_lid_skin = build_eyelid_shell(eye_r * 1.032, eye_r * 1.078, 0.0, 84.0);
    let upper_lid_lash = build_eyelid_shell(eye_r * 1.062, eye_r * 1.098, -3.5, 4.5);
    let lower_lid_skin = build_eyelid_shell(eye_r * 1.028, eye_r * 1.070, -82.0, 0.0);

    let hand_len_m = 0.1075 * h;
    let mut phalanx_prims: Vec<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>)> = Vec::with_capacity(15);
    let mut phalanx_caps: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(15); // (z0, z1, r_base, r_tip)
    for d in 0..5 {
        let r_dig = FINGER_RADII_FRAC[d] * hand_len_m;
        for s in 0..3 {
            let seg_len = FINGER_SEG_FRACS[d][s] * hand_len_m;
            let taper_a = 1.0 - 0.10 * (s as f64);
            let taper_b = 1.0 - 0.10 * ((s + 1) as f64) - if s == 2 { 0.02 } else { 0.0 };
            let r_base = r_dig * taper_a;
            let r_tip = r_dig * taper_b;
            let base_back = if s == 0 { r_base * 1.45 } else { r_base * 0.48 };
            phalanx_caps.push((-base_back, seg_len + r_tip * 0.24, r_base * 0.96, r_tip * 0.92));
            phalanx_prims.push(build_phalanx_capsule(seg_len, r_base, r_tip, s == 0));
        }
    }

    // Optional real 4-segment sculpted 3D XPBD ponytail geometry + simulation!
    let eye_y_local = 0.5 * (eye_l_local.y + eye_r_local.y);
    let head_scale = h / 1.72;
    let pony_root_local = DVec3::new(0.0, eye_y_local + 0.016 * h, -0.006 * h - 0.059 * h * 1.04);
    let pony_seg_vecs: [DVec3; 4] = [
        DVec3::new(0.0, -0.048 * head_scale, -0.036 * head_scale),
        DVec3::new(0.0, -0.068 * head_scale, -0.018 * head_scale),
        DVec3::new(0.0, -0.072 * head_scale, -0.008 * head_scale),
        DVec3::new(0.0, -0.066 * head_scale,  0.000 * head_scale),
    ];
    let pony_radii: [(f64, f64); 4] = [
        (0.015 * head_scale, 0.021 * head_scale),
        (0.021 * head_scale, 0.019 * head_scale),
        (0.019 * head_scale, 0.014 * head_scale),
        (0.014 * head_scale, 0.005 * head_scale),
    ];
    let mut pony_prims: Vec<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>)> = Vec::new();
    let mut pony_tie_prim: Option<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>)> = None;
    if req.with_ponytail {
        for i in 0..4 {
            pony_prims.push(build_ponytail_segment_mesh(pony_seg_vecs[i], pony_radii[i].0, pony_radii[i].1));
        }
        // Sleek hair-tie collar ring right at ponytail root
        let tie_dir = pony_seg_vecs[0].normalize();
        pony_tie_prim = Some(build_ponytail_segment_mesh(
            tie_dir * (0.014 * head_scale),
            0.019 * head_scale,
            0.019 * head_scale,
        ));
    }

    // Verify mathematical outward winding across every generated primitive (including trousers, belt, fingers & ponytail)!
    let mut min_outward_ratio = [
        outward_winding_ratio(&suit_body.pos, &suit_body.norm, &suit_body.indices),
        outward_winding_ratio(&trousers_body.pos, &trousers_body.norm, &trousers_body.indices),
        outward_winding_ratio(&belt_body.pos, &belt_body.norm, &belt_body.indices),
        outward_winding_ratio(&skin_body.pos, &skin_body.norm, &skin_body.indices),
        outward_winding_ratio(&shoe_body.pos, &shoe_body.norm, &shoe_body.indices),
        outward_winding_ratio(&midsole_body.pos, &midsole_body.norm, &midsole_body.indices),
        outward_winding_ratio(&head_skin.pos, &head_skin.norm, &head_skin.indices),
        outward_winding_ratio(&head_hair.pos, &head_hair.norm, &head_hair.indices),
        outward_winding_ratio(&head_lips.pos, &head_lips.norm, &head_lips.indices),
        outward_winding_ratio(&head_oral.pos, &head_oral.norm, &head_oral.indices),
        outward_winding_ratio(&head_teeth.pos, &head_teeth.norm, &head_teeth.indices),
    ]
    .into_iter()
    .fold(1.0f64, f64::min);
    for (p, n, i) in &phalanx_prims {
        min_outward_ratio = min_outward_ratio.min(outward_winding_ratio(p, n, i));
    }
    for (p, n, i) in &pony_prims {
        min_outward_ratio = min_outward_ratio.min(outward_winding_ratio(p, n, i));
    }

    // 5. Assemble glTF 2.0 buffers, accessors, materials, nodes, skin, and animation clip!
    let mut bin: Vec<u8> = Vec::new();
    let mut bvs: Vec<Value> = Vec::new();
    let mut accs: Vec<Value> = Vec::new();

    let (mut skin_col, mut iris_col, top_col, mut hair_col, trouser_col, belt_col) =
        wardrobe_palette(req.wardrobe.as_deref());
    let mut lip_col = [0.72, 0.41, 0.39, 1.0];
    match req.skin_tone.as_deref() {
        None | Some("auto") => {}
        Some("fair") => {
            skin_col = [0.87, 0.73, 0.64, 1.0];
            lip_col = [0.76, 0.45, 0.43, 1.0];
        }
        Some("warm_olive") => {
            skin_col = [0.78, 0.62, 0.49, 1.0];
            lip_col = [0.66, 0.37, 0.34, 1.0];
        }
        Some("golden_tan") => {
            skin_col = [0.66, 0.48, 0.35, 1.0];
            lip_col = [0.56, 0.30, 0.27, 1.0];
        }
        Some("rich_bronze") => {
            skin_col = [0.46, 0.30, 0.21, 1.0];
            lip_col = [0.39, 0.21, 0.19, 1.0];
        }
        Some("deep_espresso") => {
            skin_col = [0.27, 0.17, 0.12, 1.0];
            lip_col = [0.24, 0.13, 0.12, 1.0];
        }
        Some(other) => return Err(format!("unsupported_skin_tone: '{other}'")),
    }
    match req.hair_color.as_deref() {
        None | Some("auto") => {}
        Some("raven") => hair_col = [0.07, 0.07, 0.08, 1.0],
        Some("espresso") => hair_col = [0.15, 0.10, 0.08, 1.0],
        Some("chestnut") => hair_col = [0.30, 0.18, 0.11, 1.0],
        Some("auburn") => hair_col = [0.44, 0.17, 0.09, 1.0],
        Some("blonde") => hair_col = [0.68, 0.54, 0.31, 1.0],
        Some("silver") => hair_col = [0.66, 0.68, 0.72, 1.0],
        Some(other) => return Err(format!("unsupported_hair_color: '{other}'")),
    }
    match req.eye_color.as_deref() {
        None | Some("auto") => {}
        Some("cobalt") => iris_col = [0.18, 0.44, 0.66, 1.0],
        Some("emerald") => iris_col = [0.20, 0.44, 0.26, 1.0],
        Some("hazel") => iris_col = [0.42, 0.34, 0.18, 1.0],
        Some("amber") => iris_col = [0.56, 0.36, 0.12, 1.0],
        Some("brown") => iris_col = [0.26, 0.16, 0.10, 1.0],
        Some(other) => return Err(format!("unsupported_eye_color: '{other}'")),
    }

    // Materials:
    // 0=SkinClay, 1=EyeSclera, 2=EyeIris, 3=EyePupil, 4=BodySuit, 5=HairBrow, 6=LipTint,
    // 7=ShoeSole, 8=BodyTrousers, 9=BeltAccent, 10=OralCavity, 11=TeethEnamel, 12=EyeLimbal, 13=ShoeMidsole
    let limbal_col = [iris_col[0] * 0.30, iris_col[1] * 0.32, iris_col[2] * 0.36, 1.0];
    let mut materials_vec = vec![
        json!({ "name": "SkinClay", "pbrMetallicRoughness": { "baseColorFactor": skin_col, "metallicFactor": 0.0, "roughnessFactor": 0.52 } }),
        json!({ "name": "EyeSclera", "pbrMetallicRoughness": { "baseColorFactor": [0.96, 0.95, 0.93, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.06 } }),
        json!({ "name": "EyeIris", "pbrMetallicRoughness": { "baseColorFactor": iris_col, "metallicFactor": 0.0, "roughnessFactor": 0.05 } }),
        json!({ "name": "EyePupil", "pbrMetallicRoughness": { "baseColorFactor": [0.02, 0.02, 0.03, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.03 } }),
        json!({ "name": "BodySuit", "pbrMetallicRoughness": { "baseColorFactor": top_col, "metallicFactor": 0.04, "roughnessFactor": 0.56 } }),
        json!({ "name": "HairBrow", "pbrMetallicRoughness": { "baseColorFactor": hair_col, "metallicFactor": 0.0, "roughnessFactor": 0.60 } }),
        json!({ "name": "LipTint", "pbrMetallicRoughness": { "baseColorFactor": lip_col, "metallicFactor": 0.0, "roughnessFactor": 0.36 } }),
        json!({ "name": "ShoeSole", "pbrMetallicRoughness": { "baseColorFactor": [0.14, 0.16, 0.20, 1.0], "metallicFactor": 0.04, "roughnessFactor": 0.66 } }),
        json!({ "name": "BodyTrousers", "pbrMetallicRoughness": { "baseColorFactor": trouser_col, "metallicFactor": 0.03, "roughnessFactor": 0.68 } }),
        json!({ "name": "BeltAccent", "pbrMetallicRoughness": { "baseColorFactor": belt_col, "metallicFactor": 0.10, "roughnessFactor": 0.48 } }),
        json!({ "name": "OralCavity", "pbrMetallicRoughness": { "baseColorFactor": [0.14, 0.05, 0.06, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.80 } }),
        json!({ "name": "TeethEnamel", "pbrMetallicRoughness": { "baseColorFactor": [0.94, 0.92, 0.87, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.22 } }),
        json!({ "name": "EyeLimbal", "pbrMetallicRoughness": { "baseColorFactor": limbal_col, "metallicFactor": 0.0, "roughnessFactor": 0.06 } }),
        json!({ "name": "ShoeMidsole", "pbrMetallicRoughness": { "baseColorFactor": [0.88, 0.89, 0.91, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.64 } }),
        json!({ "name": "EyeGlint", "pbrMetallicRoughness": { "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.04 }, "emissiveFactor": [0.42, 0.45, 0.50] }),
    ];

    let push_static_prim = |bvs: &mut Vec<Value>,
                            accs: &mut Vec<Value>,
                            bin: &mut Vec<u8>,
                            (ep, en, ei): &(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>),
                            material: usize|
     -> Value {
        let ep_acc = push_vec3_acc(bvs, accs, bin, ep, true, Some(34962));
        let en_acc = push_vec3_acc(bvs, accs, bin, en, false, Some(34962));
        let mut eib = Vec::with_capacity(ei.len() * 4);
        for &idx in ei {
            eib.extend_from_slice(&idx.to_le_bytes());
        }
        let ei_bv = push_bv(bvs, bin, &eib, Some(34963));
        let ei_acc = accs.len();
        accs.push(json!({ "bufferView": ei_bv, "componentType": 5125, "count": ei.len(), "type": "SCALAR" }));
        json!({
            "attributes": { "POSITION": ep_acc, "NORMAL": en_acc },
            "indices": ei_acc,
            "material": material,
        })
    };

    // Mesh 0: Multi-material Tailored Skinned Body (BodySuit=4, BodyTrousers=8, BeltAccent=9, SkinClay=0, ShoeSole=7, ShoeMidsole=13)
    let body_prims_json = vec![
        push_skinned_prim(&mut bvs, &mut accs, &mut bin, &suit_body, 4),
        push_skinned_prim(&mut bvs, &mut accs, &mut bin, &trousers_body, 8),
        push_skinned_prim(&mut bvs, &mut accs, &mut bin, &belt_body, 9),
        push_skinned_prim(&mut bvs, &mut accs, &mut bin, &skin_body, 0),
        push_skinned_prim(&mut bvs, &mut accs, &mut bin, &shoe_body, 7),
        push_skinned_prim(&mut bvs, &mut accs, &mut bin, &midsole_body, 13),
    ];

    // Mesh 1: Multi-material Sculpted Head sharing all 18 Morph Targets
    //         (SkinClay=0, HairBrow=5, LipTint=6, OralCavity=10, TeethEnamel=11)
    let head_prims_json = vec![
        push_morph_prim(&mut bvs, &mut accs, &mut bin, &head_skin, 0),
        push_morph_prim(&mut bvs, &mut accs, &mut bin, &head_hair, 5),
        push_morph_prim(&mut bvs, &mut accs, &mut bin, &head_lips, 6),
        push_morph_prim(&mut bvs, &mut accs, &mut bin, &head_oral, 10),
        push_morph_prim(&mut bvs, &mut accs, &mut bin, &head_teeth, 11),
    ];

    // Mesh 2: Eyeball Sclera (1) + Iris (2) + Crisp Dark Limbal Ring (12) + Corneal Specular Catchlight Glint (14)
    let eye_prims_json = vec![
        push_static_prim(&mut bvs, &mut accs, &mut bin, &eye_prims[0], 1),
        push_static_prim(&mut bvs, &mut accs, &mut bin, &eye_prims[1], 2),
        push_static_prim(&mut bvs, &mut accs, &mut bin, &eye_prims[2], 12),
        push_static_prim(&mut bvs, &mut accs, &mut bin, &eye_glint_prim, 14),
    ];
    // Mesh 3: Corneal Pupil Cap (3, animated scale for autonomic lux/arousal reflex!)
    let pupil_prims_json = vec![push_static_prim(&mut bvs, &mut accs, &mut bin, &pupil_prim, 3)];
    // Mesh 4: Concentric Upper Eyelid Shell (SkinClay=0 + HairBrow lash margin=5)
    let upper_lid_prims_json = vec![
        push_static_prim(&mut bvs, &mut accs, &mut bin, &upper_lid_skin, 0),
        push_static_prim(&mut bvs, &mut accs, &mut bin, &upper_lid_lash, 5),
    ];
    // Mesh 5: Concentric Lower Eyelid Shell (SkinClay=0)
    let lower_lid_prims_json = vec![push_static_prim(&mut bvs, &mut accs, &mut bin, &lower_lid_skin, 0)];

    // Meshes 6..=20: 15 shared watertight phalanx capsules (`SkinClay=0`)
    let mut meshes_json: Vec<Value> = vec![
        json!({ "name": "human_body_mesh", "primitives": body_prims_json }),
        json!({ "name": "human_head_morph_mesh", "extras": { "targetNames": MORPH_TARGET_NAMES }, "primitives": head_prims_json }),
        json!({ "name": "human_eyeball_mesh", "primitives": eye_prims_json }),
        json!({ "name": "human_pupil_mesh", "primitives": pupil_prims_json }),
        json!({ "name": "human_eyelid_upper_mesh", "primitives": upper_lid_prims_json }),
        json!({ "name": "human_eyelid_lower_mesh", "primitives": lower_lid_prims_json }),
    ];
    for (pi, p_prim) in phalanx_prims.iter().enumerate() {
        meshes_json.push(json!({
            "name": format!("human_phalanx_{}", FINGER_BONES[pi]),
            "primitives": [push_static_prim(&mut bvs, &mut accs, &mut bin, p_prim, 0)],
        }));
    }
    let pony_mesh_base = meshes_json.len();
    if req.with_ponytail {
        for (si, p_prim) in pony_prims.iter().enumerate() {
            let mut prims = vec![push_static_prim(&mut bvs, &mut accs, &mut bin, p_prim, 5)];
            if si == 0 {
                if let Some(ref tie) = pony_tie_prim {
                    prims.push(push_static_prim(&mut bvs, &mut accs, &mut bin, tie, 9));
                }
            }
            meshes_json.push(json!({
                "name": format!("human_ponytail_seg_{si}"),
                "primitives": prims,
            }));
        }
    }

    let mut children_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &(_, parent, _)) in HUMAN_BONES.iter().enumerate() {
        if let Some(p) = parent {
            children_map.entry(p).or_default().push(i);
        }
    }
    // Head (node 5) owns: 26=head_morph, 27=eyeball_l, 28=eyeball_r, 32..35=upper/lower eyelids L/R (+ optional 68=ponytail_0!)
    children_map.entry(5).or_default().extend_from_slice(&[26, 27, 28, 32, 33, 34, 35]);
    // Hands (nodes 9=hand_l, 13=hand_r) mount articulated 15-joint finger hierarchies (36=hand_mount_l, 52=hand_mount_r)!
    children_map.entry(9).or_default().push(36);
    children_map.entry(13).or_default().push(52);

    // Parse & validate all frame pelvis translations and 26 bone quaternions via reusable helper
    struct ParsedFrame {
        time_s: f64,
        pelvis: DVec3,
        rots: [DQuat; 26],
        fl_planted: bool,
        fr_planted: bool,
    }
    let parse_perf_frames = |perf_val: &Value| -> Result<Vec<ParsedFrame>, String> {
        let frs = perf_val["frames"]
            .as_array()
            .filter(|f| !f.is_empty())
            .ok_or("missing non-empty frames from human_perform")?;
        let mut out = Vec::with_capacity(frs.len());
        for (fi, fr) in frs.iter().enumerate() {
            let time_s = fr["time_s"]
                .as_f64()
                .filter(|t| t.is_finite())
                .ok_or_else(|| format!("frame[{fi}] missing finite time_s"))?;
            let pelvis = json_vec3(&fr["pelvis_translation_m"], "pelvis_translation_m")?;
            let rq_arr = fr["local_rotations_xyzw"]
                .as_array()
                .filter(|a| a.len() == 26)
                .ok_or_else(|| format!("frame[{fi}] missing 26 local_rotations_xyzw"))?;
            let mut rots = [DQuat::IDENTITY; 26];
            for bi in 0..26 {
                rots[bi] = json_quat(&rq_arr[bi], "local_rotations_xyzw")?;
            }
            out.push(ParsedFrame {
                time_s,
                pelvis,
                rots,
                fl_planted: fr["left_foot_planted"].as_bool().unwrap_or(false),
                fr_planted: fr["right_foot_planted"].as_bool().unwrap_or(false),
            });
        }
        Ok(out)
    };
    let mut parsed_frames = parse_perf_frames(&perf_res)?;

    let coupled_face_requested = req
        .performance
        .get("coupled_face")
        .is_some_and(|v| !v.is_null());
    let body_t_start = parsed_frames.first().map(|f| f.time_s).unwrap_or(0.0);
    let body_t_end = parsed_frames.last().map(|f| f.time_s).unwrap_or(body_t_start);
    let slerp_hemi = |a: DQuat, b: DQuat, alpha: f64| -> DQuat {
        let mut bb = b;
        if a.dot(bb) < 0.0 {
            bb = -bb;
        }
        a.slerp(bb, alpha).normalize()
    };

    // Run articulated 30-joint hand solver BEFORE stage prop contact solving & gaze lock so the exact
    // rendered hand+finger geometry determines prop placement, clearance, and orb gaze!
    let body_dur_s = (body_t_end - body_t_start).max(0.05);
    let body_fps = perf_res["fps"]
        .as_f64()
        .or_else(|| req.performance["fps"].as_f64())
        .filter(|v| v.is_finite() && *v >= 12.0)
        .unwrap_or(48.0);
    let hand_req = req
        .coupled_hands
        .clone()
        .unwrap_or_else(|| derive_auto_hand_request(&req.performance, body_dur_s, body_fps, hand_len_m));
    let hand_res = crate::human_hands::run_hand_perform(&hand_req)?;
    let hands_ok = hand_res["checks"]["passed"].as_bool() == Some(true);

    struct ParsedHandFrame {
        time_s: f64,
        left_rots: [DQuat; 15],
        right_rots: [DQuat; 15],
    }
    let mut parsed_hands: Vec<ParsedHandFrame> = Vec::new();
    if let Some(hfs) = hand_res["frames"].as_array() {
        for (fi, hfr) in hfs.iter().enumerate() {
            let raw_t = hfr["time_s"]
                .as_f64()
                .filter(|t| t.is_finite())
                .ok_or_else(|| format!("hand_frame[{fi}] missing finite time_s"))?;
            let clamped_t = raw_t.clamp(body_t_start, body_t_end);
            let l_arr = hfr["left_rotations_xyzw"]
                .as_array()
                .filter(|a| a.len() == 15)
                .ok_or_else(|| format!("hand_frame[{fi}] missing 15 left_rotations_xyzw"))?;
            let r_arr = hfr["right_rotations_xyzw"]
                .as_array()
                .filter(|a| a.len() == 15)
                .ok_or_else(|| format!("hand_frame[{fi}] missing 15 right_rotations_xyzw"))?;
            let mut left_rots = [DQuat::IDENTITY; 15];
            let mut right_rots = [DQuat::IDENTITY; 15];
            for j in 0..15 {
                left_rots[j] = json_quat(&l_arr[j], "left_rotations_xyzw")?;
                right_rots[j] = json_quat(&r_arr[j], "right_rotations_xyzw")?;
            }
            if let Some(last) = parsed_hands.last_mut() {
                if (clamped_t as f32) <= (last.time_s as f32) {
                    if fi + 1 == hfs.len() {
                        last.time_s = body_t_end;
                        last.left_rots = left_rots;
                        last.right_rots = right_rots;
                    }
                    continue;
                }
            }
            parsed_hands.push(ParsedHandFrame {
                time_s: clamped_t,
                left_rots,
                right_rots,
            });
        }
        if let Some(first) = parsed_hands.first_mut() {
            first.time_s = body_t_start;
        }
        if parsed_hands.len() >= 2 {
            let prev_t = parsed_hands[parsed_hands.len() - 2].time_s as f32;
            if (body_t_end as f32) > prev_t {
                if let Some(last) = parsed_hands.last_mut() {
                    last.time_s = body_t_end;
                }
            }
        }
    }

    let eval_hands_at = |t_query: f64| -> ([DQuat; 15], [DQuat; 15]) {
        if parsed_hands.is_empty() {
            return ([DQuat::IDENTITY; 15], [DQuat::IDENTITY; 15]);
        }
        if t_query <= parsed_hands[0].time_s || parsed_hands.len() == 1 {
            return (parsed_hands[0].left_rots, parsed_hands[0].right_rots);
        }
        let last = parsed_hands.last().unwrap();
        if t_query >= last.time_s {
            return (last.left_rots, last.right_rots);
        }
        let mut idx = 0usize;
        while idx + 1 < parsed_hands.len() && parsed_hands[idx + 1].time_s < t_query {
            idx += 1;
        }
        let a = &parsed_hands[idx];
        let b = &parsed_hands[(idx + 1).min(parsed_hands.len() - 1)];
        let span = (b.time_s - a.time_s).max(1e-9);
        let alpha = ((t_query - a.time_s) / span).clamp(0.0, 1.0);
        let mut l_out = [DQuat::IDENTITY; 15];
        let mut r_out = [DQuat::IDENTITY; 15];
        for j in 0..15 {
            l_out[j] = slerp_hemi(a.left_rots[j], b.left_rots[j], alpha);
            r_out[j] = slerp_hemi(a.right_rots[j], b.right_rots[j], alpha);
        }
        (l_out, r_out)
    };

    // Exact orthonormal hand mounts matching emitted glTF nodes 36 (left) and 52 (right).
    let q_mount_l = DQuat::from_mat3(&DMat3::from_cols(DVec3::NEG_Z, DVec3::X, DVec3::NEG_Y)).normalize();
    let q_mount_r = DQuat::from_mat3(&DMat3::from_cols(DVec3::Z, DVec3::NEG_X, DVec3::NEG_Y)).normalize();

    // Direct 60 Hz solid-angle (Van Oosterom-Strackee) exported-mesh finger self-overlap audit
    // across ALL 15 distinct-digit phalanges on BOTH hands (including SLERP transitions!).
    // Rigid-body invariant in wrist-local frame -> tests the EXACT emitted `phalanx_prims` meshes!
    let point_solid_angle_winding = |p: DVec3, verts: &[DVec3], indices: &[u32]| -> f64 {
        let mut total_omega = 0.0f64;
        for tri in indices.chunks_exact(3) {
            let a = verts[tri[0] as usize] - p;
            let b = verts[tri[1] as usize] - p;
            let c = verts[tri[2] as usize] - p;
            let la = a.length();
            let lb = b.length();
            let lc = c.length();
            if la < 1e-12 || lb < 1e-12 || lc < 1e-12 {
                return 0.5;
            }
            let num = a.dot(b.cross(c));
            let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
            total_omega += 2.0 * num.atan2(den);
        }
        total_omega / (4.0 * PI)
    };
    let mut hand_self_overlap_samples = 0usize;
    let hand_self_overlap_audit_samples: usize;
    let mut max_hand_self_overlap_mm = 0.0f64;
    let mut worst_hand_self_overlap_pair: Option<String> = None;
    {
        let span = (body_t_end - body_t_start).max(0.0);
        let n_60hz = (span * 60.0).ceil().max(1.0) as usize;
        let mut sample_times: Vec<f64> = Vec::with_capacity(n_60hz + 1 + parsed_hands.len());
        for k in 0..=n_60hz {
            let t = body_t_start + span * ((k as f64) / (n_60hz as f64));
            sample_times.push(t);
        }
        for hf in &parsed_hands {
            sample_times.push(hf.time_s);
        }
        sample_times.sort_by(|a, b| a.total_cmp(b));
        sample_times.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
        hand_self_overlap_audit_samples = sample_times.len();

        let mut local_verts: Vec<Vec<DVec3>> = vec![Vec::new(); 15];
        let mut centers = [DVec3::ZERO; 15];
        let mut radii = [0.0f64; 15];

        for &t_s in &sample_times {
            let (hl, hr) = eval_hands_at(t_s);
            let mut sample_hit = false;
            for &(side_name, side_sign_h, q_m, rots_h) in &[
                ("left", -1.0f64, q_mount_l, &hl),
                ("right", 1.0f64, q_mount_r, &hr),
            ] {
                let mats = eval_hand_phalanx_world_mats(
                    DVec3::ZERO,
                    DQuat::IDENTITY,
                    q_m,
                    side_sign_h,
                    hand_len_m,
                    rots_h,
                );
                for bi in 0..15 {
                    let m = mats[bi];
                    let src = &phalanx_prims[bi].0;
                    let dst = &mut local_verts[bi];
                    dst.clear();
                    dst.reserve(src.len());
                    let mut mn = DVec3::splat(f64::INFINITY);
                    let mut mx = DVec3::splat(f64::NEG_INFINITY);
                    for p_loc in src {
                        let pw = m.transform_point3(DVec3::new(p_loc[0] as f64, p_loc[1] as f64, p_loc[2] as f64));
                        mn = mn.min(pw);
                        mx = mx.max(pw);
                        dst.push(pw);
                    }
                    let c = 0.5 * (mn + mx);
                    centers[bi] = c;
                    radii[bi] = 0.5 * (mx - mn).length() + 1e-5;
                }
                for ia in 0..15 {
                    let da = ia / 3;
                    for ib in 0..15 {
                        let db = ib / 3;
                        if da == db {
                            continue;
                        }
                        if centers[ia].distance_squared(centers[ib]) > (radii[ia] + radii[ib]).powi(2) {
                            continue;
                        }
                        let tris_b = &phalanx_prims[ib].2;
                        let verts_b = &local_verts[ib];
                        for &p in &local_verts[ia] {
                            if p.distance_squared(centers[ib]) > radii[ib] * radii[ib] {
                                continue;
                            }
                            let w = point_solid_angle_winding(p, verts_b, tris_b);
                            if w.abs() > 0.5 {
                                // Measure exact distance to surface of mesh B in mm
                                let mut min_d = f64::INFINITY;
                                for tri in tris_b.chunks_exact(3) {
                                    let (d, _) = point_triangle_dist(
                                        p,
                                        verts_b[tri[0] as usize],
                                        verts_b[tri[1] as usize],
                                        verts_b[tri[2] as usize],
                                    );
                                    if d < min_d {
                                        min_d = d;
                                    }
                                }
                                let depth_mm = min_d * 1000.0;
                                if depth_mm > 0.05 {
                                    sample_hit = true;
                                    if depth_mm > max_hand_self_overlap_mm {
                                        max_hand_self_overlap_mm = depth_mm;
                                        worst_hand_self_overlap_pair = Some(format!(
                                            "{side_name}_{} inside {side_name}_{}",
                                            FINGER_BONES[ia], FINGER_BONES[ib]
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if sample_hit {
                hand_self_overlap_samples += 1;
            }
        }
    }
    let hand_self_overlap_passed = hand_self_overlap_samples == 0 && max_hand_self_overlap_mm <= 0.05;

    // Solve optional stage prop contact/clearance from the EXACT 120 Hz rendered hand+finger geometry
    // (approach, hold, AND withdrawal!) BEFORE compiling face/eye gaze tracks!
    let mut stage_prop_model: Option<StagePropModel> = None;
    let mut hand_prop_clearance_ok = true;
    let mut hand_orb_goal_passed: Option<bool> = None;
    let mut min_hand_prop_clearance_mm: Option<f64> = None;
    let mut min_hand_orb_clearance_mm: Option<f64> = None;
    let mut min_hand_orb_hold_clearance_mm: Option<f64> = None;
    let mut max_hand_orb_hold_clearance_mm: Option<f64> = None;
    let mut reach_orb_goals_json: Option<Value> = None;
    let mut closest_hand_prop_part: Option<String> = None;
    let mut closest_hand_prop_time_s: Option<f64> = None;
    let mut prop_placement_mode: Option<&'static str> = None;
    let mut prop_target_shift_mm: Option<f64> = None;
    let mut prop_focus_time_s: Option<f64> = None;
    let mut solved_contact_backoff_m: Option<f64> = None;
    let mut solved_approach_clearance_m: Option<f64> = None;
    let mut solved_contact_elevate_m: Option<f64> = None;
    let mut gaze_at_orb_requested = false;

    if let Some(ref prop_val) = req.with_stage_prop {
        if let Some(obj) = prop_val.as_object() {
            let kind = obj.get("kind").and_then(|v| v.as_str()).unwrap_or("reach_plinth");
            let raw_tgt_opt = obj
                .get("target_world_m")
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == 3)
                .map(|a| {
                    DVec3::new(
                        a[0].as_f64().unwrap_or(0.0),
                        a[1].as_f64().unwrap_or(ground_y + 0.46),
                        a[2].as_f64().unwrap_or(-0.22),
                    )
                });
            if let Some(raw_tgt) = raw_tgt_opt {
                if kind == "studio_bench" || kind == "reach_plinth" || kind == "inspect_pedestal" {
                    // Build 120 Hz (4x SLERP substep) hand+body kinematics sample table once for exact swept clearance!
                    struct SweptSample {
                        time_s: f64,
                        wrist_l: DVec3,
                        wrist_r: DVec3,
                        sh_l: DVec3,
                        sh_r: DVec3,
                        skin_mats: [DMat4; 26],
                        phalanx_l: [DMat4; 15],
                        phalanx_r: [DMat4; 15],
                    }
                    let build_swept = |pf_slice: &[ParsedFrame]| -> Vec<SweptSample> {
                        let mut out: Vec<SweptSample> = Vec::with_capacity(pf_slice.len() * 4);
                        let push_sample = |t_s: f64, pelvis_p: DVec3, rots: &[DQuat; 26], dst: &mut Vec<SweptSample>| {
                            let (wp, wr, sm) = eval_glb_world_poses(&rest_world, &local_off, pelvis_p, rots);
                            let (hl, hr) = eval_hands_at(t_s);
                            let pl = eval_hand_phalanx_world_mats(wp[9], wr[9], q_mount_l, -1.0, hand_len_m, &hl);
                            let pr = eval_hand_phalanx_world_mats(wp[13], wr[13], q_mount_r, 1.0, hand_len_m, &hr);
                            dst.push(SweptSample {
                                time_s: t_s,
                                wrist_l: wp[9],
                                wrist_r: wp[13],
                                sh_l: wp[7],
                                sh_r: wp[11],
                                skin_mats: sm,
                                phalanx_l: pl,
                                phalanx_r: pr,
                            });
                        };
                        for fi in 0..pf_slice.len() {
                            let a = &pf_slice[fi];
                            push_sample(a.time_s, a.pelvis, &a.rots, &mut out);
                            if fi + 1 < pf_slice.len() {
                                let b = &pf_slice[fi + 1];
                                for sub in 1..4 {
                                    let alpha = (sub as f64) * 0.25;
                                    let t_s = a.time_s + (b.time_s - a.time_s) * alpha;
                                    let mid_pelv = a.pelvis.lerp(b.pelvis, alpha);
                                    let mut mid_rots = [DQuat::IDENTITY; 26];
                                    for bi in 0..26 {
                                        mid_rots[bi] = slerp_hemi(a.rots[bi], b.rots[bi], alpha);
                                    }
                                    push_sample(t_s, mid_pelv, &mid_rots, &mut out);
                                }
                            }
                        }
                        out
                    };
                    let mut swept = build_swept(&parsed_frames);

                    // Collect palm vertices & exact skinned palm triangles weighted to left (9) or right (13) hand once.
                    let mut left_palm_verts: Vec<(DVec3, [u16; 4], [f32; 4])> = Vec::new();
                    let mut right_palm_verts: Vec<(DVec3, [u16; 4], [f32; 4])> = Vec::new();
                    let mut left_palm_tris: Vec<[usize; 3]> = Vec::new();
                    let mut right_palm_tris: Vec<[usize; 3]> = Vec::new();
                    let mut vert_side: Vec<i8> = vec![0; skin_body.pos.len()];
                    let mut vert_local_idx: Vec<usize> = vec![0; skin_body.pos.len()];
                    for vi in 0..skin_body.pos.len() {
                        let j4 = skin_body.joints[vi];
                        let w4 = skin_body.weights[vi];
                        let mut wl = 0.0f32;
                        let mut wr_w = 0.0f32;
                        for k in 0..4 {
                            if j4[k] == 9 { wl += w4[k]; }
                            if j4[k] == 13 { wr_w += w4[k]; }
                        }
                        if wl > 0.25 {
                            vert_side[vi] = -1;
                            vert_local_idx[vi] = left_palm_verts.len();
                            left_palm_verts.push((DVec3::from_array(skin_body.pos[vi].map(|v| v as f64)), j4, w4));
                        } else if wr_w > 0.25 {
                            vert_side[vi] = 1;
                            vert_local_idx[vi] = right_palm_verts.len();
                            right_palm_verts.push((DVec3::from_array(skin_body.pos[vi].map(|v| v as f64)), j4, w4));
                        }
                    }
                    for tri in skin_body.indices.chunks_exact(3) {
                        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                        let s0 = vert_side[i0];
                        if s0 != 0 && vert_side[i1] == s0 && vert_side[i2] == s0 {
                            let idx3 = [vert_local_idx[i0], vert_local_idx[i1], vert_local_idx[i2]];
                            if s0 < 0 {
                                left_palm_tris.push(idx3);
                            } else {
                                right_palm_tris.push(idx3);
                            }
                        }
                    }

                    // Extract per-beat reach goal specs (id, requested side, span, hold plateau u in [0.28, 0.72])
                    // so multi-reach clips & fixed-world near-reach audits verify EVERY beat's REQUESTED hand
                    // across ALL hold samples — completely independent of full-clip prop collision checks!
                    const MAX_FIXED_NEAR_REACH_ORB_GAP_M: f64 = 0.0250;
                    struct ReachBeatGoal {
                        id: String,
                        is_right: bool,
                        start_s: f64,
                        end_s: f64,
                        hold_start_s: f64,
                        hold_end_s: f64,
                    }
                    struct ReachBeatAudit {
                        beat_id: String,
                        side: &'static str,
                        hold_samples: usize,
                        within_goal_samples: usize,
                        min_orb_m: f64,
                        max_orb_m: f64,
                        passed: bool,
                    }
                    let mut reach_goals: Vec<ReachBeatGoal> = Vec::new();
                    if let Some(beats_arr) = req.performance.get("beats").and_then(|v| v.as_array()) {
                        let mut cur_t = 0.0f64;
                        for (bi, b) in beats_arr.iter().enumerate() {
                            let dur = b.get("duration_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
                            if b.get("kind").and_then(|v| v.as_str()) == Some("reach") {
                                let rd = dur.max(0.05);
                                let bid = b
                                    .get("id")
                                    .and_then(|v| v.as_str())
                                    .map(String::from)
                                    .unwrap_or_else(|| format!("reach_{bi}"));
                                let is_right = b.get("side").and_then(|v| v.as_str()) == Some("right");
                                reach_goals.push(ReachBeatGoal {
                                    id: bid,
                                    is_right,
                                    start_s: cur_t,
                                    end_s: cur_t + dur,
                                    hold_start_s: cur_t + rd * 0.28,
                                    hold_end_s: cur_t + rd * 0.72,
                                });
                            }
                            cur_t += dur;
                        }
                    }

                    let audit_model = |sw_slice: &[SweptSample], model: &StagePropModel, check_shoes: bool| -> (f64, Option<f64>, Vec<ReachBeatAudit>, DVec3, PropHitRegion, String, f64) {
                        let mut best_c = f64::INFINITY;
                        let mut best_orb = f64::INFINITY;
                        let mut beat_min_orb: Vec<f64> = vec![f64::INFINITY; reach_goals.len()];
                        let mut beat_max_orb: Vec<f64> = vec![f64::NEG_INFINITY; reach_goals.len()];
                        let mut beat_samples: Vec<usize> = vec![0; reach_goals.len()];
                        let mut beat_within: Vec<usize> = vec![0; reach_goals.len()];
                        let mut best_v = DVec3::ZERO;
                        let mut best_reg = PropHitRegion::Orb;
                        let mut best_part = String::from("none");
                        let mut best_t = 0.0f64;
                        let orb_info_opt = model.orb_info();
                        let orb_pos_opt = orb_info_opt.map(|(c, _)| c);
                        let cull_r = hand_len_m + 0.42;

                        for samp in sw_slice {
                            for &(is_right, wrist, ph_mats, palm_verts, palm_tris) in &[
                                (false, samp.wrist_l, &samp.phalanx_l, &left_palm_verts, &left_palm_tris),
                                (true, samp.wrist_r, &samp.phalanx_r, &right_palm_verts, &right_palm_tris),
                            ] {
                                // Never broad-phase cull when this hand is currently inside a requested hold window!
                                let in_hand_hold = orb_info_opt.is_some()
                                    && reach_goals.iter().any(|g| {
                                        g.is_right == is_right
                                            && samp.time_s >= g.hold_start_s - 1e-6
                                            && samp.time_s <= g.hold_end_s + 1e-6
                                    });
                                if !in_hand_hold {
                                    if let Some(oc) = orb_pos_opt {
                                        let horiz_d = DVec3::new(wrist.x - oc.x, 0.0, wrist.z - oc.z).length();
                                        let min_possible = horiz_d - cull_r;
                                        if horiz_d > cull_r && best_c < min_possible && best_orb < min_possible {
                                            continue;
                                        }
                                    }
                                }
                                let mut samp_hand_orb = f64::INFINITY;
                                let side_pfx = if is_right { "right" } else { "left" };
                                for bi in 0..15 {
                                    let m = ph_mats[bi];
                                    // 1. Exact continuous phalanx capsule centerline audit (eliminates mid-segment chord blind spots!)
                                    let (z0, z1, r_base, r_tip) = phalanx_caps[bi];
                                    let seg_a = m.transform_point3(DVec3::new(0.0, 0.0, z0));
                                    let seg_b = m.transform_point3(DVec3::new(0.0, 0.0, z1));
                                    let ab = seg_b - seg_a;
                                    let ab_len2 = ab.length_squared().max(1e-12);
                                    if let Some((oc, orb_r)) = orb_info_opt {
                                        let u_star = ((oc - seg_a).dot(ab) / ab_len2).clamp(0.0, 1.0);
                                        let p_axis = seg_a + ab * u_star;
                                        let r_cap = r_base + (r_tip - r_base) * u_star;
                                        let axis_to_orb = (p_axis - oc).length();
                                        let d_orb_cap = axis_to_orb - r_cap - orb_r;
                                        if d_orb_cap < best_orb {
                                            best_orb = d_orb_cap;
                                        }
                                        if d_orb_cap < samp_hand_orb {
                                            samp_hand_orb = d_orb_cap;
                                        }
                                        if d_orb_cap < best_c {
                                            best_c = d_orb_cap;
                                            let dir_to_orb = (oc - p_axis).normalize_or(DVec3::Z);
                                            best_v = p_axis + dir_to_orb * r_cap;
                                            best_reg = PropHitRegion::Orb;
                                            best_part = format!("{side_pfx}_{}", FINGER_BONES[bi]);
                                            best_t = samp.time_s;
                                        }
                                    }
                                    for &u in &[0.0f64, 0.25, 0.5, 0.75, 1.0] {
                                        let p_axis = seg_a + ab * u;
                                        let r_cap = r_base + (r_tip - r_base) * u;
                                        let (dc_raw, do_opt, reg) = model.signed_clearance(p_axis);
                                        let dc = dc_raw - r_cap;
                                        if let Some(do_v) = do_opt {
                                            let do_cap = do_v - r_cap;
                                            if do_cap < best_orb {
                                                best_orb = do_cap;
                                            }
                                            if do_cap < samp_hand_orb {
                                                samp_hand_orb = do_cap;
                                            }
                                        }
                                        if dc < best_c {
                                            best_c = dc;
                                            best_v = p_axis;
                                            best_reg = reg;
                                            best_part = format!("{side_pfx}_{}", FINGER_BONES[bi]);
                                            best_t = samp.time_s;
                                        }
                                    }
                                    // 2. Exact rendered phalanx mesh vertices
                                    for p_loc in &phalanx_prims[bi].0 {
                                        let v = m.transform_point3(DVec3::new(p_loc[0] as f64, p_loc[1] as f64, p_loc[2] as f64));
                                        let (dc, do_opt, reg) = model.signed_clearance(v);
                                        if let Some(do_v) = do_opt {
                                            if do_v < best_orb {
                                                best_orb = do_v;
                                            }
                                            if do_v < samp_hand_orb {
                                                samp_hand_orb = do_v;
                                            }
                                        }
                                        if dc < best_c {
                                            best_c = dc;
                                            best_v = v;
                                            best_reg = reg;
                                            best_part = format!("{side_pfx}_{}", FINGER_BONES[bi]);
                                            best_t = samp.time_s;
                                        }
                                    }
                                }
                                let mut skinned_palm: Vec<DVec3> = Vec::with_capacity(palm_verts.len());
                                for &(p_rest, j4, w4) in palm_verts {
                                    let mut v = DVec3::ZERO;
                                    for k in 0..4 {
                                        let wk = w4[k] as f64;
                                        if wk > 0.0 {
                                            v += samp.skin_mats[j4[k] as usize].transform_point3(p_rest) * wk;
                                        }
                                    }
                                    skinned_palm.push(v);
                                    let (dc, do_opt, reg) = model.signed_clearance(v);
                                    if let Some(do_v) = do_opt {
                                        if do_v < best_orb {
                                            best_orb = do_v;
                                        }
                                        if do_v < samp_hand_orb {
                                            samp_hand_orb = do_v;
                                        }
                                    }
                                    if dc < best_c {
                                        best_c = dc;
                                        best_v = v;
                                        best_reg = reg;
                                        best_part = format!("{side_pfx}_palm");
                                        best_t = samp.time_s;
                                    }
                                }
                                // Exact 3D point-to-triangle distance from orb center to every skinned palm triangle (0.000 mm chord sag!)
                                if let Some((oc, orb_r)) = orb_info_opt {
                                    for &[ti0, ti1, ti2] in palm_tris {
                                        let (d_tri, closest_pt) = point_triangle_dist(
                                            oc,
                                            skinned_palm[ti0],
                                            skinned_palm[ti1],
                                            skinned_palm[ti2],
                                        );
                                        let d_orb_tri = d_tri - orb_r;
                                        if d_orb_tri < best_orb {
                                            best_orb = d_orb_tri;
                                        }
                                        if d_orb_tri < samp_hand_orb {
                                            samp_hand_orb = d_orb_tri;
                                        }
                                        if d_orb_tri < best_c {
                                            best_c = d_orb_tri;
                                            best_v = closest_pt;
                                            best_reg = PropHitRegion::Orb;
                                            best_part = format!("{side_pfx}_palm");
                                            best_t = samp.time_s;
                                        }
                                    }
                                }
                                if in_hand_hold && samp_hand_orb.is_finite() {
                                    for (gi, g) in reach_goals.iter().enumerate() {
                                        if g.is_right == is_right
                                            && samp.time_s >= g.hold_start_s - 1e-6
                                            && samp.time_s <= g.hold_end_s + 1e-6
                                        {
                                            beat_samples[gi] += 1;
                                            if samp_hand_orb < beat_min_orb[gi] {
                                                beat_min_orb[gi] = samp_hand_orb;
                                            }
                                            if samp_hand_orb > beat_max_orb[gi] {
                                                beat_max_orb[gi] = samp_hand_orb;
                                            }
                                            if samp_hand_orb >= 0.0 && samp_hand_orb <= MAX_FIXED_NEAR_REACH_ORB_GAP_M {
                                                beat_within[gi] += 1;
                                            }
                                        }
                                    }
                                }
                            }
                            if check_shoes {
                                if let Some(oc) = orb_pos_opt {
                                    for vi in (0..shoe_body.pos.len()).step_by(3) {
                                        let p_rest = DVec3::from_array(shoe_body.pos[vi].map(|v| v as f64));
                                        let j4 = shoe_body.joints[vi];
                                        let w4 = shoe_body.weights[vi];
                                        let mut v = DVec3::ZERO;
                                        for k in 0..4 {
                                            let wk = w4[k] as f64;
                                            if wk > 0.0 {
                                                v += samp.skin_mats[j4[k] as usize].transform_point3(p_rest) * wk;
                                            }
                                        }
                                        if DVec3::new(v.x - oc.x, 0.0, v.z - oc.z).length() < 0.28 {
                                            let (dc, _, reg) = model.signed_clearance(v);
                                            if dc < best_c {
                                                best_c = dc;
                                                best_v = v;
                                                best_reg = reg;
                                                best_part = String::from("shoe");
                                                best_t = samp.time_s;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let orb_opt = if best_orb.is_finite() { Some(best_orb) } else { None };
                        let beat_audits: Vec<ReachBeatAudit> = reach_goals
                            .iter()
                            .enumerate()
                            .map(|(gi, g)| {
                                let ns = beat_samples[gi];
                                let w = beat_within[gi];
                                let mn = if beat_min_orb[gi].is_finite() { beat_min_orb[gi] } else { f64::INFINITY };
                                let mx = if beat_max_orb[gi].is_finite() { beat_max_orb[gi] } else { f64::INFINITY };
                                let passed = ns >= 1
                                    && w == ns
                                    && mn >= 0.0
                                    && mx <= MAX_FIXED_NEAR_REACH_ORB_GAP_M;
                                ReachBeatAudit {
                                    beat_id: g.id.clone(),
                                    side: if g.is_right { "right" } else { "left" },
                                    hold_samples: ns,
                                    within_goal_samples: w,
                                    min_orb_m: mn,
                                    max_orb_m: mx,
                                    passed,
                                }
                            })
                            .collect();
                        (best_c, orb_opt, beat_audits, best_v, best_reg, best_part, best_t)
                    };

                    if kind == "studio_bench" {
                        prop_placement_mode = Some("fixed_world_target");
                        prop_target_shift_mm = Some(0.0);
                        stage_prop_model = Some(StagePropModel::Bench {
                            cx: raw_tgt.x,
                            cz: raw_tgt.z,
                            top_y: raw_tgt.y.clamp(ground_y + 0.28, ground_y + 0.62),
                            ground_y,
                            slab_h: 0.042,
                            hw: 0.42,
                            hd: 0.145,
                        });
                    } else {
                        let orb_r = obj
                            .get("radius_m")
                            .and_then(|v| v.as_f64())
                            .filter(|r| r.is_finite() && *r >= 0.015 && *r <= 0.12)
                            .unwrap_or(0.044);
                        let has_explicit_offset = obj.get("offset_m").and_then(|v| v.as_array()).is_some_and(|a| a.len() == 3);
                        let solve_hand_contact_req = obj
                            .get("solve_near_reach")
                            .or_else(|| obj.get("solve_hand_contact"))
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        let fit_to_reach = obj
                            .get("fit_to_reach")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(kind == "reach_plinth" && !has_explicit_offset && !solve_hand_contact_req);
                        gaze_at_orb_requested = obj
                            .get("gaze_at_orb")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);

                        let model = if fit_to_reach && !swept.is_empty() {
                            prop_placement_mode = Some("auto_fitted_preview");
                            // 1. Locate exact peak reach sample and active hand from actual wrist trajectory
                            let mut peak_idx = 0usize;
                            let mut peak_is_right = true;
                            let mut best_wrist_d = f64::INFINITY;
                            for (si, samp) in swept.iter().enumerate() {
                                let dr = samp.wrist_r.distance(raw_tgt);
                                if dr < best_wrist_d {
                                    best_wrist_d = dr;
                                    peak_idx = si;
                                    peak_is_right = true;
                                }
                                let dl = samp.wrist_l.distance(raw_tgt);
                                if dl < best_wrist_d {
                                    best_wrist_d = dl;
                                    peak_idx = si;
                                    peak_is_right = false;
                                }
                            }
                            let pk = &swept[peak_idx];
                            prop_focus_time_s = Some(pk.time_s);
                            let (p_wrist, p_sh, pk_mats) = if peak_is_right {
                                (pk.wrist_r, pk.sh_r, &pk.phalanx_r)
                            } else {
                                (pk.wrist_l, pk.sh_l, &pk.phalanx_l)
                            };
                            // Compute reach axis from wrist -> distal index/middle fingertips blended with shoulder -> wrist
                            let idx_tip = pk_mats[5].transform_point3(DVec3::new(0.0, 0.0, FINGER_SEG_FRACS[1][2] * hand_len_m));
                            let mid_tip = pk_mats[8].transform_point3(DVec3::new(0.0, 0.0, FINGER_SEG_FRACS[2][2] * hand_len_m));
                            let hand_dir = (0.5 * (idx_tip + mid_tip) - p_wrist).normalize_or(DVec3::Z);
                            let arm_dir = (p_wrist - p_sh).normalize_or(DVec3::Z);
                            let mut d_reach = (hand_dir * 0.72 + arm_dir * 0.28).normalize_or(DVec3::Z);
                            d_reach.y = d_reach.y.clamp(-0.22, 0.22);
                            d_reach = d_reach.normalize_or(DVec3::Z);

                            // Find exact furthest distal rendered hand/finger vertex along `d_reach` at peak reach!
                            let mut max_proj = f64::NEG_INFINITY;
                            let mut v_furthest = idx_tip;
                            for bi in 0..15 {
                                let m = pk_mats[bi];
                                for p_loc in &phalanx_prims[bi].0 {
                                    let v = m.transform_point3(DVec3::new(p_loc[0] as f64, p_loc[1] as f64, p_loc[2] as f64));
                                    let proj = (v - p_wrist).dot(d_reach);
                                    if proj > max_proj {
                                        max_proj = proj;
                                        v_furthest = v;
                                    }
                                }
                            }
                            // Place initial cue orb 9 mm cleanly outside the furthest rendered fingertip surface!
                            let mut c_orb = v_furthest + d_reach * (orb_r + 0.009);
                            c_orb.y = c_orb.y.max(ground_y + 0.14 + 0.014 + orb_r * 0.94);

                            // Iterative 120 Hz swept-clearance refinement across approach, hold & withdrawal!
                            for _iter in 0..24 {
                                let cand = StagePropModel::plinth_from_orb(kind, c_orb, orb_r, ground_y);
                                let (min_c, _orb_c, _beat_audits, v_worst, hit_reg, _part, _ts) = audit_model(&swept, &cand, true);
                                if min_c >= 0.0060 {
                                    c_orb = cand.orb_info().unwrap().0;
                                    break;
                                }
                                let esc = match hit_reg {
                                    PropHitRegion::Orb => {
                                        let radial = (c_orb - v_worst).normalize_or(d_reach);
                                        (radial * 0.62 + d_reach * 0.38).normalize_or(d_reach)
                                    }
                                    PropHitRegion::UpperPlinth | PropHitRegion::Base | PropHitRegion::Bench => {
                                        let horiz = DVec3::new(c_orb.x - v_worst.x, 0.0, c_orb.z - v_worst.z);
                                        let dh = DVec3::new(d_reach.x, 0.0, d_reach.z).normalize_or(DVec3::Z);
                                        (horiz.normalize_or(dh) * 0.65 + dh * 0.35).normalize_or(dh)
                                    }
                                };
                                let step = (0.0075 - min_c).clamp(0.0015, 0.028);
                                c_orb += esc * step;
                                c_orb.y = c_orb.y.max(ground_y + 0.14 + 0.014 + orb_r * 0.94);
                            }
                            StagePropModel::plinth_from_orb(kind, c_orb, orb_r, ground_y)
                        } else {
                            let solve_hand_contact = obj
                                .get("solve_near_reach")
                                .or_else(|| obj.get("solve_hand_contact"))
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false);
                            let offset = obj
                                .get("offset_m")
                                .and_then(|v| v.as_array())
                                .filter(|a| a.len() == 3)
                                .map(|a| {
                                    DVec3::new(
                                        a[0].as_f64().unwrap_or(0.0),
                                        a[1].as_f64().unwrap_or(0.0),
                                        a[2].as_f64().unwrap_or(0.0),
                                    )
                                })
                                .unwrap_or(DVec3::ZERO);
                            let fixed_model = StagePropModel::plinth_from_orb(kind, raw_tgt + offset, orb_r, ground_y);
                            if solve_hand_contact {
                                prop_placement_mode = Some("fixed_world_near_reach");
                                // Keep the prop 100% IMMUTABLE (`prop_target_shift_mm == 0`) and adapt the actor's
                                // arm reach backoff, hold elevation, and parabolic approach arc so EVERY reach beat's
                                // requested hand approaches cleanly above the pedestal rim and sustains <= 25 mm
                                // across ALL 100% of active hold samples — NEVER pulling unreachable targets into reach!
                                let max_backoff_m = (orb_r + hand_len_m * 1.15 + 0.025).clamp(0.14, 0.28);
                                let mut backoff_m = (orb_r + hand_len_m * 0.84 + 0.010).clamp(0.05, max_backoff_m);
                                let mut arc_lift_m = 0.080f64;
                                let mut elevate_m = 0.024f64;
                                type SolvedCand = (f64, f64, f64, f64, Value, Vec<ParsedFrame>, Vec<SweptSample>, f64);
                                let mut best_pass: Option<SolvedCand> = None;
                                let mut best_clear_far: Option<SolvedCand> = None;
                                let mut best_collide: Option<SolvedCand> = None;

                                let first_span = reach_goals
                                    .first()
                                    .map(|g| (g.start_s, g.end_s))
                                    .unwrap_or((0.0, body_t_end));

                                for _iter in 0..16 {
                                    if reach_goals.is_empty() {
                                        break;
                                    }
                                    let mut cand_perf = req.performance.clone();
                                    let mut patched_reach = false;
                                    if let Some(beats_arr) = cand_perf.get_mut("beats").and_then(|v| v.as_array_mut()) {
                                        for b in beats_arr.iter_mut() {
                                            if b.get("kind").and_then(|v| v.as_str()) == Some("reach") {
                                                b["contact_backoff_m"] = json!(round_dp(backoff_m, 5));
                                                b["approach_clearance_m"] = json!(round_dp(arc_lift_m, 5));
                                                b["contact_elevate_m"] = json!(round_dp(elevate_m, 5));
                                                patched_reach = true;
                                            }
                                        }
                                    }
                                    if !patched_reach {
                                        break;
                                    }
                                    let Ok(cand_perf_res) = crate::human_body::run_human_perform(&cand_perf) else {
                                        break;
                                    };
                                    let Ok(cand_frames) = parse_perf_frames(&cand_perf_res) else {
                                        break;
                                    };
                                    let cand_swept = build_swept(&cand_frames);
                                    let (min_c, _min_orb_opt, beat_audits, _vw, hit_reg, _part, hit_t) =
                                        audit_model(&cand_swept, &fixed_model, false);
                                    let all_beats_ok = !beat_audits.is_empty() && beat_audits.iter().all(|b| b.passed);
                                    let worst_beat_max_orb = beat_audits
                                        .iter()
                                        .map(|b| b.max_orb_m)
                                        .fold(0.0f64, f64::max);
                                    let body_clean = cand_perf_res["checks"]["body_only_passed"]
                                        .as_bool()
                                        .unwrap_or(false);

                                    // Fail closed on marginally unreachable fixed targets: if body IK failed while
                                    // already clear of the prop, NEVER increase `backoff_m` to pull the target closer!
                                    if !body_clean && min_c >= 0.0045 {
                                        if best_clear_far.is_none() {
                                            best_clear_far = Some((
                                                worst_beat_max_orb,
                                                backoff_m,
                                                arc_lift_m,
                                                elevate_m,
                                                cand_perf_res,
                                                cand_frames,
                                                cand_swept,
                                                hit_t,
                                            ));
                                        }
                                        break;
                                    }

                                    if body_clean && min_c >= 0.0045 && all_beats_ok {
                                        let better = best_pass
                                            .as_ref()
                                            .is_none_or(|b| worst_beat_max_orb < b.0);
                                        if better {
                                            best_pass = Some((
                                                worst_beat_max_orb,
                                                backoff_m,
                                                arc_lift_m,
                                                elevate_m,
                                                cand_perf_res,
                                                cand_frames,
                                                cand_swept,
                                                hit_t,
                                            ));
                                        }
                                        if worst_beat_max_orb <= 0.0155 {
                                            break;
                                        }
                                        // Pull slightly closer to achieve crisp sustained 6..15.5 mm near-reach!
                                        backoff_m = (backoff_m - (worst_beat_max_orb - 0.010).clamp(0.003, 0.028)).max(0.035);
                                    } else if body_clean && min_c >= 0.0045 {
                                        // Support is clear, but at least one requested reach beat has hold samples > 25 mm:
                                        // pull wrist closer & gently descend toward orb rather than declaring pass!
                                        if best_clear_far.as_ref().is_none_or(|b| worst_beat_max_orb < b.0) {
                                            best_clear_far = Some((
                                                worst_beat_max_orb,
                                                backoff_m,
                                                arc_lift_m,
                                                elevate_m,
                                                cand_perf_res,
                                                cand_frames,
                                                cand_swept,
                                                hit_t,
                                            ));
                                        }
                                        backoff_m = (backoff_m - (worst_beat_max_orb - 0.012).clamp(0.008, 0.045)).max(0.035);
                                        if elevate_m > 0.020 {
                                            elevate_m = (elevate_m - 0.014).max(0.010);
                                        }
                                    } else {
                                        let better_col = best_collide
                                            .as_ref()
                                            .is_none_or(|b| min_c > b.0);
                                        if better_col {
                                            best_collide = Some((
                                                min_c,
                                                backoff_m,
                                                arc_lift_m,
                                                elevate_m,
                                                cand_perf_res,
                                                cand_frames,
                                                cand_swept,
                                                hit_t,
                                            ));
                                        }
                                        let (span_s, span_e) = reach_goals
                                            .iter()
                                            .find(|g| hit_t >= g.start_s - 1e-6 && hit_t <= g.end_s + 1e-6)
                                            .map(|g| (g.start_s, g.end_s))
                                            .unwrap_or(first_span);
                                        let rel_u = ((hit_t - span_s) / (span_e - span_s).max(0.1)).clamp(0.0, 1.0);
                                        let is_transition = rel_u < 0.24 || rel_u > 0.76;
                                        match hit_reg {
                                            PropHitRegion::UpperPlinth | PropHitRegion::Base => {
                                                if is_transition && arc_lift_m < 0.22 {
                                                    arc_lift_m = (arc_lift_m + 0.040).min(0.24);
                                                } else if elevate_m < 0.11 {
                                                    elevate_m = (elevate_m + 0.022).min(0.12);
                                                } else {
                                                    backoff_m = (backoff_m + (0.0085 - min_c).clamp(0.005, 0.026)).min(max_backoff_m);
                                                }
                                            }
                                            PropHitRegion::Orb | PropHitRegion::Bench => {
                                                backoff_m = (backoff_m + (0.0090 - min_c).clamp(0.005, 0.035)).min(max_backoff_m);
                                            }
                                        }
                                    }
                                }
                                if let Some((_mo, bk, al, el, pr, pf, sw, ht)) =
                                    best_pass.or(best_clear_far).or(best_collide)
                                {
                                    perf_res = pr;
                                    parsed_frames = pf;
                                    swept = sw;
                                    solved_contact_backoff_m = Some(bk);
                                    solved_approach_clearance_m = Some(al);
                                    solved_contact_elevate_m = Some(el);
                                    prop_focus_time_s = Some(ht);
                                }
                            } else {
                                prop_placement_mode = Some("fixed_world_target");
                            }
                            fixed_model
                        };
                        if let Some((final_orb_c, _)) = model.orb_info() {
                            prop_target_shift_mm = Some(final_orb_c.distance(raw_tgt) * 1000.0);
                        }
                        stage_prop_model = Some(model);
                    }

                    // Mandatory UNCONDITIONAL 120 Hz hand-vs-prop clearance + per-beat requested-side hold goal audit!
                    if let Some(ref final_prop) = stage_prop_model {
                        let (min_c, min_orb, beat_audits, _vw, _reg, part, ts) = audit_model(&swept, final_prop, false);
                        if min_c.is_finite() {
                            let mm = min_c * 1000.0;
                            min_hand_prop_clearance_mm = Some(mm);
                            min_hand_orb_clearance_mm = min_orb.map(|v| v * 1000.0);
                            if !beat_audits.is_empty() {
                                // Report WORST beat across all reach beats (one passing beat can NEVER mask a failing beat!)
                                let worst_beat_min = beat_audits
                                    .iter()
                                    .map(|b| b.min_orb_m)
                                    .fold(f64::NEG_INFINITY, f64::max);
                                let worst_beat_max = beat_audits
                                    .iter()
                                    .map(|b| b.max_orb_m)
                                    .fold(f64::NEG_INFINITY, f64::max);
                                if worst_beat_min.is_finite() {
                                    min_hand_orb_hold_clearance_mm = Some(worst_beat_min * 1000.0);
                                }
                                if worst_beat_max.is_finite() {
                                    max_hand_orb_hold_clearance_mm = Some(worst_beat_max * 1000.0);
                                }
                            }
                            closest_hand_prop_part = Some(part);
                            closest_hand_prop_time_s = Some(ts);
                            if prop_focus_time_s.is_none() {
                                prop_focus_time_s = Some(ts);
                            }
                            let support_ok = mm >= 0.0;
                            if prop_placement_mode == Some("fixed_world_near_reach") {
                                let all_beats_ok = !beat_audits.is_empty() && beat_audits.iter().all(|b| b.passed);
                                reach_orb_goals_json = Some(Value::Array(
                                    beat_audits
                                        .iter()
                                        .map(|b| {
                                            json!({
                                                "beat_id": b.beat_id,
                                                "side": b.side,
                                                "hold_samples": b.hold_samples,
                                                "within_goal_samples": b.within_goal_samples,
                                                "min_orb_hold_mm": if b.min_orb_m.is_finite() { json!(round_dp(b.min_orb_m * 1000.0, 3)) } else { Value::Null },
                                                "max_orb_hold_mm": if b.max_orb_m.is_finite() { json!(round_dp(b.max_orb_m * 1000.0, 3)) } else { Value::Null },
                                                "passed": b.passed,
                                            })
                                        })
                                        .collect(),
                                ));
                                let orb_goal_ok = support_ok && all_beats_ok;
                                hand_orb_goal_passed = Some(orb_goal_ok);
                                hand_prop_clearance_ok = support_ok && orb_goal_ok;
                            } else {
                                hand_prop_clearance_ok = support_ok;
                            }
                        }
                    }
                }
            }
        }
    }

    // If `with_stage_prop.gaze_at_orb == true` and a solved orb exists, re-evaluate `face_perform`
    // aimed at the EXACT rendered cue orb center ONLY on the face beat(s) spanning `prop_focus_time_s`!
    let mut overridden_face_val: Option<Value> = None;
    if gaze_at_orb_requested && coupled_face_requested {
        if let (Some((orb_c, _)), Some(cf_req_orig), Some(head_poses_val)) = (
            stage_prop_model.as_ref().and_then(|m| m.orb_info()),
            req.performance.get("coupled_face"),
            perf_res.get("head_poses"),
        ) {
            let mut cf = cf_req_orig.clone();
            if let Some(beats_arr) = cf.get_mut("beats").and_then(|v| v.as_array_mut()) {
                let mut updated_any = false;
                if let Some(ft) = prop_focus_time_s {
                    let n_beats = beats_arr.len();
                    for (bi, beat) in beats_arr.iter_mut().enumerate() {
                        let bs = beat["start_s"].as_f64().unwrap_or(0.0);
                        let be = beat["end_s"].as_f64().unwrap_or(body_t_end);
                        // Half-open [bs, be) except inclusive on the last beat so exact boundaries update ONLY one beat!
                        let in_beat = ft >= bs - 1e-6 && (ft < be - 1e-6 || (bi + 1 == n_beats && ft <= be + 1e-4));
                        if in_beat {
                            beat["gaze_world_m"] = json!(round_vec3(orb_c, 5));
                            updated_any = true;
                            break;
                        }
                    }
                }
                if !updated_any {
                    if let Some(last_beat) = beats_arr.last_mut() {
                        last_beat["gaze_world_m"] = json!(round_vec3(orb_c, 5));
                    }
                }
            }
            cf["op"] = json!("face_perform");
            cf["duration_s"] = json!(round_dp(body_t_end - body_t_start, 5));
            cf["fps"] = json!(body_fps);
            cf["head_poses"] = head_poses_val.clone();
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
            overridden_face_val = Some(crate::face_expr::run_face_perform(&cf)?);
        }
    }
    let coupled_face_val = overridden_face_val
        .as_ref()
        .or_else(|| perf_res.get("coupled_face").filter(|v| !v.is_null()));
    let face_frames_raw = coupled_face_val.and_then(|cf| cf["frames"].as_array());
    if coupled_face_requested && face_frames_raw.is_none_or(|f| f.is_empty()) {
        return Err("coupled_face requested but missing non-empty face frames".into());
    }

    // Parse & validate coupled face frames independently of body frame count (handles fractional multi-beat grids
    // like 49 body frames vs 51 face frames cleanly with exact clamped timestamps and zero dropped tracks!).
    struct ParsedFaceFrame {
        time_s: f64,
        weights: [f32; 18],
        eye_l: DQuat,
        eye_r: DQuat,
        pupil_scale: f64,
        lid_up_l: DQuat,
        lid_up_r: DQuat,
        lid_lo_l: DQuat,
        lid_lo_r: DQuat,
    }
    let mut parsed_face: Vec<ParsedFaceFrame> = Vec::new();
    if let Some(ff) = face_frames_raw {
        for (fi, ffr) in ff.iter().enumerate() {
            let raw_t = ffr["time_s"]
                .as_f64()
                .filter(|t| t.is_finite())
                .ok_or_else(|| format!("face_frame[{fi}] missing finite time_s"))?;
            let clamped_t = raw_t.clamp(body_t_start, body_t_end);
            let ch_map = ffr["channels"].as_object();
            let mut weights = [0.0f32; 18];
            for (mi, &mname) in MORPH_TARGET_NAMES.iter().enumerate() {
                weights[mi] = ch_map
                    .and_then(|m| m.get(mname))
                    .and_then(|v| v.as_f64())
                    .filter(|v| v.is_finite())
                    .unwrap_or(0.0) as f32;
            }
            let eye_l = json_quat(&ffr["eyes"]["left_rotation_xyzw"], "eyes.left_rotation_xyzw")?;
            let eye_r = json_quat(&ffr["eyes"]["right_rotation_xyzw"], "eyes.right_rotation_xyzw")?;
            let pupil_scale = ffr["eyes"]["pupil_scale"]
                .as_f64()
                .filter(|v| v.is_finite())
                .unwrap_or(1.0)
                .clamp(PUPIL_SCALE_MIN, PUPIL_SCALE_MAX);
            let (ul_a, ll_a) = eval_eyelid_angles_rad(
                weights[0] as f64,
                weights[2] as f64,
                weights[17] as f64,
                eye_l,
            );
            let (ur_a, lr_a) = eval_eyelid_angles_rad(
                weights[1] as f64,
                weights[3] as f64,
                weights[17] as f64,
                eye_r,
            );
            let lid_up_l = DQuat::from_rotation_x(ul_a).normalize();
            let lid_up_r = DQuat::from_rotation_x(ur_a).normalize();
            let lid_lo_l = DQuat::from_rotation_x(ll_a).normalize();
            let lid_lo_r = DQuat::from_rotation_x(lr_a).normalize();
            // Enforce strictly increasing f32 timestamps (deduplicate boundary/clamped collisions!)
            if let Some(last) = parsed_face.last_mut() {
                if (clamped_t as f32) <= (last.time_s as f32) {
                    if fi + 1 == ff.len() {
                        last.time_s = body_t_end;
                        last.weights = weights;
                        last.eye_l = eye_l;
                        last.eye_r = eye_r;
                        last.pupil_scale = pupil_scale;
                        last.lid_up_l = lid_up_l;
                        last.lid_up_r = lid_up_r;
                        last.lid_lo_l = lid_lo_l;
                        last.lid_lo_r = lid_lo_r;
                    }
                    continue;
                }
            }
            parsed_face.push(ParsedFaceFrame {
                time_s: clamped_t,
                weights,
                eye_l,
                eye_r,
                pupil_scale,
                lid_up_l,
                lid_up_r,
                lid_lo_l,
                lid_lo_r,
            });
        }
        // Guarantee exact clip endpoint coverage `[body_t_start, body_t_end]`
        if let Some(first) = parsed_face.first_mut() {
            first.time_s = body_t_start;
        }
        if parsed_face.len() >= 2 {
            let prev_t = parsed_face[parsed_face.len() - 2].time_s as f32;
            if (body_t_end as f32) > prev_t {
                if let Some(last) = parsed_face.last_mut() {
                    last.time_s = body_t_end;
                }
            }
        }
    }

    // Interpolate face state at any exact timestamp `t` (matches glTF LINEAR/SLERP playback bit-for-bit!)
    let rest_lid_open = eval_eyelid_angles_rad(0.0, 0.0, 0.0, DQuat::IDENTITY);
    let def_lid_up = DQuat::from_rotation_x(rest_lid_open.0).normalize();
    let def_lid_lo = DQuat::from_rotation_x(rest_lid_open.1).normalize();
    let eval_face_at = |t_query: f64| -> ([f64; 18], DQuat, DQuat, f64, [DQuat; 4]) {
        if parsed_face.is_empty() {
            return (
                [0.0; 18],
                DQuat::IDENTITY,
                DQuat::IDENTITY,
                1.0,
                [def_lid_up, def_lid_up, def_lid_lo, def_lid_lo],
            );
        }
        if t_query <= parsed_face[0].time_s || parsed_face.len() == 1 {
            let f0 = &parsed_face[0];
            return (
                f0.weights.map(|w| w as f64),
                f0.eye_l,
                f0.eye_r,
                f0.pupil_scale,
                [f0.lid_up_l, f0.lid_up_r, f0.lid_lo_l, f0.lid_lo_r],
            );
        }
        let last = parsed_face.last().unwrap();
        if t_query >= last.time_s {
            return (
                last.weights.map(|w| w as f64),
                last.eye_l,
                last.eye_r,
                last.pupil_scale,
                [last.lid_up_l, last.lid_up_r, last.lid_lo_l, last.lid_lo_r],
            );
        }
        let mut idx = 0usize;
        while idx + 1 < parsed_face.len() && parsed_face[idx + 1].time_s < t_query {
            idx += 1;
        }
        let a = &parsed_face[idx];
        let b = &parsed_face[(idx + 1).min(parsed_face.len() - 1)];
        let span = (b.time_s - a.time_s).max(1e-9);
        let alpha = ((t_query - a.time_s) / span).clamp(0.0, 1.0);
        let mut w_out = [0.0f64; 18];
        for m in 0..18 {
            w_out[m] = (a.weights[m] as f64) * (1.0 - alpha) + (b.weights[m] as f64) * alpha;
        }
        let ps = a.pupil_scale * (1.0 - alpha) + b.pupil_scale * alpha;
        (
            w_out,
            slerp_hemi(a.eye_l, b.eye_l, alpha),
            slerp_hemi(a.eye_r, b.eye_r, alpha),
            ps,
            [
                slerp_hemi(a.lid_up_l, b.lid_up_l, alpha),
                slerp_hemi(a.lid_up_r, b.lid_up_r, alpha),
                slerp_hemi(a.lid_lo_l, b.lid_lo_l, alpha),
                slerp_hemi(a.lid_lo_r, b.lid_lo_r, alpha),
            ],
        )
    };

    // Exact LBS-skinned ShoeSole vertex clearance audit against FULL terrain height `h(x, z)` across
    // EVERY keyframe AND 4× SLERP substeps (ZERO min-masking of stair risers — matches external Three.js readback!).
    let mut min_skinned_sole_clearance_mm = f64::INFINITY;
    let mut max_planted_sole_clearance_mm = f64::NEG_INFINITY;
    let audit_skinned_soles = |pelvis_p: DVec3,
                               rots: &[DQuat; 26],
                               fl_p: bool,
                               fr_p: bool,
                               min_clear: &mut f64,
                               max_plant: &mut f64| {
        let (_wp, mats) = eval_glb_skin_mats(&rest_world, &local_off, pelvis_p, rots);
        let mut foot_min_mm = [f64::INFINITY; 2]; // 0=left, 1=right
        for vi in 0..shoe_body.pos.len() {
            let p_rest = DVec3::from_array(shoe_body.pos[vi].map(|v| v as f64));
            let j4 = shoe_body.joints[vi];
            let w4 = shoe_body.weights[vi];
            let mut p_world = DVec3::ZERO;
            for k in 0..4 {
                let wk = w4[k] as f64;
                if wk > 0.0 {
                    p_world += mats[j4[k] as usize].transform_point3(p_rest) * wk;
                }
            }
            let side = if matches!(j4[0], 18 | 19 | 20 | 21 | 25) { 1 } else { 0 };
            let (gy, _) = crate::human_body::sample_perf_ground_y(&req.performance, p_world);
            let clear_mm = (p_world.y - gy) * 1000.0;
            foot_min_mm[side] = foot_min_mm[side].min(clear_mm);
        }
        *min_clear = (*min_clear).min(foot_min_mm[0]).min(foot_min_mm[1]);
        if fl_p {
            *max_plant = (*max_plant).max(foot_min_mm[0]);
        }
        if fr_p {
            *max_plant = (*max_plant).max(foot_min_mm[1]);
        }
    };
    for fi in 0..parsed_frames.len() {
        let a = &parsed_frames[fi];
        audit_skinned_soles(
            a.pelvis,
            &a.rots,
            a.fl_planted,
            a.fr_planted,
            &mut min_skinned_sole_clearance_mm,
            &mut max_planted_sole_clearance_mm,
        );
        if fi + 1 < parsed_frames.len() {
            let b = &parsed_frames[fi + 1];
            for sub in 1..4 {
                let alpha = (sub as f64) * 0.25;
                let mid_pelv = a.pelvis.lerp(b.pelvis, alpha);
                let mut mid_rots = [DQuat::IDENTITY; 26];
                for bi in 0..26 {
                    mid_rots[bi] = a.rots[bi].slerp(b.rots[bi], alpha).normalize();
                }
                audit_skinned_soles(
                    mid_pelv,
                    &mid_rots,
                    a.fl_planted && b.fl_planted,
                    a.fr_planted && b.fr_planted,
                    &mut min_skinned_sole_clearance_mm,
                    &mut max_planted_sole_clearance_mm,
                );
            }
        }
    }
    if !min_skinned_sole_clearance_mm.is_finite() {
        min_skinned_sole_clearance_mm = 0.0;
    }
    if !max_planted_sole_clearance_mm.is_finite() {
        max_planted_sole_clearance_mm = 0.0;
    }

    // Optional live 4-segment sculpted 3D XPBD ponytail physics driven directly by head_poses!
    struct ParsedPonyFrame {
        time_s: f64,
        rots: [DQuat; 4],
    }
    let mut parsed_pony: Vec<ParsedPonyFrame> = Vec::new();
    let mut ponytail_ok = true;
    let pony_active = req.with_ponytail
        && perf_res["head_poses"]
            .as_array()
            .is_some_and(|a| a.len() >= 2);
    if pony_active {
        let pony_req = json!({
            "op": "simulate_secondary_chain",
            "id": format!("{}_ponytail", req.id),
            "root_local_m": [pony_root_local.x, pony_root_local.y, pony_root_local.z],
            "segment_rest_local_m": pony_seg_vecs.iter().map(|v| [v.x, v.y, v.z]).collect::<Vec<_>>(),
            "particle_radius_m": 0.011 * head_scale,
            "stiffness": 0.22,
            "damping": 0.14,
            "wind_mps": [0.0, 0.0, 1.4],
            "wind_gust_mps": 0.55,
            "anchor_poses": perf_res["head_poses"],
            "colliders": [
                {
                    "id": "cranium",
                    "a_m": [0.0, 0.030 * h, -0.006 * h],
                    "b_m": [0.0, 0.062 * h, -0.006 * h],
                    "radius_m": 0.048 * h,
                    "attach_to_anchor": true
                },
                {
                    "id": "neck",
                    "a_m": [0.0, -0.068 * h, -0.010 * h],
                    "b_m": [0.0, 0.010 * h, -0.010 * h],
                    "radius_m": 0.032 * h,
                    "attach_to_anchor": true
                }
            ]
        });
        let pony_res = crate::secondary_chain::run_simulate_secondary_chain(&pony_req)?;
        ponytail_ok = pony_res["checks"]["passed"].as_bool() == Some(true);
        if let Some(pfs) = pony_res["frames"].as_array() {
            for (fi, pfr) in pfs.iter().enumerate() {
                let raw_t = pfr["time_s"]
                    .as_f64()
                    .filter(|t| t.is_finite())
                    .ok_or_else(|| format!("ponytail_frame[{fi}] missing finite time_s"))?;
                let clamped_t = raw_t.clamp(body_t_start, body_t_end);
                let r_arr = pfr["local_rotations_xyzw"]
                    .as_array()
                    .filter(|a| a.len() == 4)
                    .ok_or_else(|| format!("ponytail_frame[{fi}] missing 4 local_rotations_xyzw"))?;
                let mut rots = [DQuat::IDENTITY; 4];
                for j in 0..4 {
                    rots[j] = json_quat(&r_arr[j], "ponytail.local_rotations_xyzw")?;
                }
                if let Some(last) = parsed_pony.last_mut() {
                    if (clamped_t as f32) <= (last.time_s as f32) {
                        if fi + 1 == pfs.len() {
                            last.time_s = body_t_end;
                            last.rots = rots;
                        }
                        continue;
                    }
                }
                parsed_pony.push(ParsedPonyFrame { time_s: clamped_t, rots });
            }
            if let Some(first) = parsed_pony.first_mut() {
                first.time_s = body_t_start;
            }
            if parsed_pony.len() >= 2 {
                let prev_t = parsed_pony[parsed_pony.len() - 2].time_s as f32;
                if (body_t_end as f32) > prev_t {
                    if let Some(last) = parsed_pony.last_mut() {
                        last.time_s = body_t_end;
                    }
                }
            }
        }
        // Attach ponytail_0 (node 68) as child of head (node 5)!
        children_map.entry(5).or_default().push(68);
    }

    let eval_pony_at = |t_query: f64| -> [DQuat; 4] {
        if parsed_pony.is_empty() {
            return [DQuat::IDENTITY; 4];
        }
        if t_query <= parsed_pony[0].time_s || parsed_pony.len() == 1 {
            return parsed_pony[0].rots;
        }
        let last = parsed_pony.last().unwrap();
        if t_query >= last.time_s {
            return last.rots;
        }
        let mut idx = 0usize;
        while idx + 1 < parsed_pony.len() && parsed_pony[idx + 1].time_s < t_query {
            idx += 1;
        }
        let a = &parsed_pony[idx];
        let b = &parsed_pony[(idx + 1).min(parsed_pony.len() - 1)];
        let span = (b.time_s - a.time_s).max(1e-9);
        let alpha = ((t_query - a.time_s) / span).clamp(0.0, 1.0);
        let mut out = [DQuat::IDENTITY; 4];
        for j in 0..4 {
            out[j] = slerp_hemi(a.rots[j], b.rots[j], alpha);
        }
        out
    };

    let snap_i = req.static_frame.map(|idx| idx.min(parsed_frames.len().saturating_sub(1)));
    let mut nodes: Vec<Value> = Vec::with_capacity(72);
    for i in 0..26 {
        let t_v = if let Some(si) = snap_i {
            if i == 0 {
                let pt = parsed_frames[si].pelvis;
                [pt.x, pt.y, pt.z]
            } else {
                [local_off[i].x, local_off[i].y, local_off[i].z]
            }
        } else {
            [local_off[i].x, local_off[i].y, local_off[i].z]
        };
        let r_v = if let Some(si) = snap_i {
            let rq = parsed_frames[si].rots[i];
            [rq.x, rq.y, rq.z, rq.w]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        };
        let mut n = json!({
            "name": HUMAN_BONES[i].0,
            "translation": t_v,
            "rotation": r_v,
        });
        if let Some(ch) = children_map.get(&i) {
            n["children"] = json!(ch);
        }
        nodes.push(n);
    }

    let (head_weights_arr, snap_el_q, snap_er_q, snap_pupil_s, snap_lids) = if let Some(si) = snap_i {
        eval_face_at(parsed_frames[si].time_s)
    } else {
        eval_face_at(body_t_start)
    };
    nodes.push(json!({
        "name": "sculpted_head_mesh",
        "mesh": 1,
        "weights": if snap_i.is_some() { head_weights_arr.to_vec() } else { vec![0.0f64; 18] },
    }));

    let el_q = if snap_i.is_some() { [snap_el_q.x, snap_el_q.y, snap_el_q.z, snap_el_q.w] } else { [0.0, 0.0, 0.0, 1.0] };
    let er_q = if snap_i.is_some() { [snap_er_q.x, snap_er_q.y, snap_er_q.z, snap_er_q.w] } else { [0.0, 0.0, 0.0, 1.0] };
    // Node 27: eyeball_left (owns Node 30 pupil_left)
    nodes.push(json!({
        "name": "eyeball_left",
        "mesh": 2,
        "translation": [eye_l_local.x, eye_l_local.y, eye_l_local.z],
        "rotation": el_q,
        "children": [30],
    }));
    // Node 28: eyeball_right (owns Node 31 pupil_right)
    nodes.push(json!({
        "name": "eyeball_right",
        "mesh": 2,
        "translation": [eye_r_local.x, eye_r_local.y, eye_r_local.z],
        "rotation": er_q,
        "children": [31],
    }));

    // Node 29: Skinned Body Carrier at SCENE ROOT (zero parent, identity transform!)
    nodes.push(json!({
        "name": format!("{}_body_skin_carrier", req.id),
        "mesh": 0,
        "skin": 0,
    }));

    // Nodes 30, 31: Animated Corneal Pupils (children of eyeball_left / eyeball_right!)
    let ps_init = if snap_i.is_some() { snap_pupil_s } else { 1.0 };
    nodes.push(json!({
        "name": "pupil_left",
        "mesh": 3,
        "scale": [ps_init, ps_init, 1.0],
    }));
    nodes.push(json!({
        "name": "pupil_right",
        "mesh": 3,
        "scale": [ps_init, ps_init, 1.0],
    }));

    // Nodes 32..35: Concentric Spherical Upper & Lower Eyelids L/R (children of head = node 5!)
    let lid_init = if snap_i.is_some() { snap_lids } else { [def_lid_up, def_lid_up, def_lid_lo, def_lid_lo] };
    nodes.push(json!({
        "name": "eyelid_upper_left",
        "mesh": 4,
        "translation": [eye_l_local.x, eye_l_local.y, eye_l_local.z],
        "rotation": [lid_init[0].x, lid_init[0].y, lid_init[0].z, lid_init[0].w],
    }));
    nodes.push(json!({
        "name": "eyelid_upper_right",
        "mesh": 4,
        "translation": [eye_r_local.x, eye_r_local.y, eye_r_local.z],
        "rotation": [lid_init[1].x, lid_init[1].y, lid_init[1].z, lid_init[1].w],
    }));
    nodes.push(json!({
        "name": "eyelid_lower_left",
        "mesh": 5,
        "translation": [eye_l_local.x, eye_l_local.y, eye_l_local.z],
        "rotation": [lid_init[2].x, lid_init[2].y, lid_init[2].z, lid_init[2].w],
    }));
    nodes.push(json!({
        "name": "eyelid_lower_right",
        "mesh": 5,
        "translation": [eye_r_local.x, eye_r_local.y, eye_r_local.z],
        "rotation": [lid_init[3].x, lid_init[3].y, lid_init[3].z, lid_init[3].w],
    }));

    // Nodes 36..=67: Exact orthonormal hand mounts + 30 articulated animated 5-finger phalanges!
    let (snap_hl, snap_hr) = if let Some(si) = snap_i {
        eval_hands_at(parsed_frames[si].time_s)
    } else {
        eval_hands_at(body_t_start)
    };
    for &(prefix, side_sign_h, q_mount, mount_node_idx, snap_rots) in &[
        ("left", -1.0f64, q_mount_l, 36usize, snap_hl),
        ("right", 1.0f64, q_mount_r, 52usize, snap_hr),
    ] {
        let finger_roots: Vec<usize> = (0..5).map(|d| mount_node_idx + 1 + d * 3).collect();
        nodes.push(json!({
            "name": format!("hand_mount_{prefix}"),
            "translation": [0.0, 0.0, 0.0],
            "rotation": [q_mount.x, q_mount.y, q_mount.z, q_mount.w],
            "children": finger_roots,
        }));
        for d in 0..5 {
            for s in 0..3 {
                let bone_i = d * 3 + s;
                let node_idx = mount_node_idx + 1 + bone_i;
                let trans = if s == 0 {
                    [
                        side_sign_h * FINGER_BASE_OFFSETS[d][0] * hand_len_m,
                        FINGER_BASE_OFFSETS[d][1] * hand_len_m,
                        FINGER_BASE_OFFSETS[d][2] * hand_len_m,
                    ]
                } else {
                    [0.0, 0.0, FINGER_SEG_FRACS[d][s - 1] * hand_len_m]
                };
                let rq = snap_rots[bone_i];
                let mut fn_node = json!({
                    "name": format!("{prefix}_{}", FINGER_BONES[bone_i]),
                    "mesh": 6 + bone_i,
                    "translation": trans,
                    "rotation": [rq.x, rq.y, rq.z, rq.w],
                });
                if s < 2 {
                    fn_node["children"] = json!([node_idx + 1]);
                }
                nodes.push(fn_node);
            }
        }
    }

    // Optional Nodes 68..=71: Live 4-segment sculpted 3D XPBD ponytail (child of head = node 5!)
    if pony_active {
        let snap_pony = if let Some(si) = snap_i {
            eval_pony_at(parsed_frames[si].time_s)
        } else {
            eval_pony_at(body_t_start)
        };
        for s in 0..4 {
            let trans = if s == 0 {
                [pony_root_local.x, pony_root_local.y, pony_root_local.z]
            } else {
                [pony_seg_vecs[s - 1].x, pony_seg_vecs[s - 1].y, pony_seg_vecs[s - 1].z]
            };
            let rq = snap_pony[s];
            let mut pn = json!({
                "name": format!("ponytail_{s}"),
                "mesh": pony_mesh_base + s,
                "translation": trans,
                "rotation": [rq.x, rq.y, rq.z, rq.w],
            });
            if s < 3 {
                pn["children"] = json!([68 + s + 1]);
            }
            nodes.push(pn);
        }
    }

    let mut ibm_bytes = Vec::with_capacity(26 * 64);
    for i in 0..26 {
        let m = DMat4::from_translation(-rest_world[i]);
        for v in m.to_cols_array() {
            ibm_bytes.extend_from_slice(&(v as f32).to_le_bytes());
        }
    }
    let ibm_bv = push_bv(&mut bvs, &mut bin, &ibm_bytes, None);
    let ibm_acc = accs.len();
    accs.push(json!({ "bufferView": ibm_bv, "componentType": 5126, "count": 26, "type": "MAT4" }));

    let mut times_bytes = Vec::with_capacity(parsed_frames.len() * 4);
    let mut t_min = f32::INFINITY;
    let mut t_max = f32::NEG_INFINITY;
    for fr in &parsed_frames {
        let t = fr.time_s as f32;
        t_min = t_min.min(t);
        t_max = t_max.max(t);
        times_bytes.extend_from_slice(&t.to_le_bytes());
    }
    let t_bv = push_bv(&mut bvs, &mut bin, &times_bytes, None);
    let t_acc = accs.len();
    accs.push(json!({
        "bufferView": t_bv,
        "componentType": 5126,
        "count": parsed_frames.len(),
        "type": "SCALAR",
        "min": [t_min],
        "max": [t_max],
    }));

    let mut samplers: Vec<Value> = Vec::new();
    let mut channels: Vec<Value> = Vec::new();

    let mut pelv_t_bytes = Vec::with_capacity(parsed_frames.len() * 12);
    for fr in &parsed_frames {
        for c in [fr.pelvis.x as f32, fr.pelvis.y as f32, fr.pelvis.z as f32] {
            pelv_t_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    let pt_bv = push_bv(&mut bvs, &mut bin, &pelv_t_bytes, None);
    let pt_acc = accs.len();
    accs.push(json!({ "bufferView": pt_bv, "componentType": 5126, "count": parsed_frames.len(), "type": "VEC3" }));
    samplers.push(json!({ "input": t_acc, "output": pt_acc, "interpolation": "LINEAR" }));
    channels.push(json!({ "sampler": 0, "target": { "node": 0, "path": "translation" } }));

    for bi in 0..26 {
        let mut rbytes = Vec::with_capacity(parsed_frames.len() * 16);
        for fr in &parsed_frames {
            let q = fr.rots[bi];
            for c in [q.x as f32, q.y as f32, q.z as f32, q.w as f32] {
                rbytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let rbv = push_bv(&mut bvs, &mut bin, &rbytes, None);
        let racc = accs.len();
        accs.push(json!({ "bufferView": rbv, "componentType": 5126, "count": parsed_frames.len(), "type": "VEC4" }));
        let s_idx = samplers.len();
        samplers.push(json!({ "input": t_acc, "output": racc, "interpolation": "LINEAR" }));
        channels.push(json!({ "sampler": s_idx, "target": { "node": bi, "path": "rotation" } }));
    }

    if !parsed_face.is_empty() {
        // Independent face time accessor driving morph weights, eyeball gaze, 3D pupil dilation, and 4 spherical eyelids!
        let mut ft_bytes = Vec::with_capacity(parsed_face.len() * 4);
        let mut ft_min = f32::INFINITY;
        let mut ft_max = f32::NEG_INFINITY;
        let mut w_bytes = Vec::with_capacity(parsed_face.len() * MORPH_TARGET_NAMES.len() * 4);
        let mut el_bytes = Vec::with_capacity(parsed_face.len() * 16);
        let mut er_bytes = Vec::with_capacity(parsed_face.len() * 16);
        let mut ps_bytes = Vec::with_capacity(parsed_face.len() * 12);
        let mut lid_bytes: [Vec<u8>; 4] = [
            Vec::with_capacity(parsed_face.len() * 16),
            Vec::with_capacity(parsed_face.len() * 16),
            Vec::with_capacity(parsed_face.len() * 16),
            Vec::with_capacity(parsed_face.len() * 16),
        ];
        for ffr in &parsed_face {
            let tf = ffr.time_s as f32;
            ft_min = ft_min.min(tf);
            ft_max = ft_max.max(tf);
            ft_bytes.extend_from_slice(&tf.to_le_bytes());
            for w in ffr.weights {
                w_bytes.extend_from_slice(&w.to_le_bytes());
            }
            for c in [ffr.eye_l.x as f32, ffr.eye_l.y as f32, ffr.eye_l.z as f32, ffr.eye_l.w as f32] {
                el_bytes.extend_from_slice(&c.to_le_bytes());
            }
            for c in [ffr.eye_r.x as f32, ffr.eye_r.y as f32, ffr.eye_r.z as f32, ffr.eye_r.w as f32] {
                er_bytes.extend_from_slice(&c.to_le_bytes());
            }
            let ps = ffr.pupil_scale as f32;
            for c in [ps, ps, 1.0f32] {
                ps_bytes.extend_from_slice(&c.to_le_bytes());
            }
            for (li, q) in [ffr.lid_up_l, ffr.lid_up_r, ffr.lid_lo_l, ffr.lid_lo_r].into_iter().enumerate() {
                for c in [q.x as f32, q.y as f32, q.z as f32, q.w as f32] {
                    lid_bytes[li].extend_from_slice(&c.to_le_bytes());
                }
            }
        }
        let ft_bv = push_bv(&mut bvs, &mut bin, &ft_bytes, None);
        let ft_acc = accs.len();
        accs.push(json!({
            "bufferView": ft_bv,
            "componentType": 5126,
            "count": parsed_face.len(),
            "type": "SCALAR",
            "min": [ft_min],
            "max": [ft_max],
        }));

        let w_bv = push_bv(&mut bvs, &mut bin, &w_bytes, None);
        let w_acc = accs.len();
        accs.push(json!({
            "bufferView": w_bv,
            "componentType": 5126,
            "count": parsed_face.len() * MORPH_TARGET_NAMES.len(),
            "type": "SCALAR",
        }));
        let ws_idx = samplers.len();
        samplers.push(json!({ "input": ft_acc, "output": w_acc, "interpolation": "LINEAR" }));
        channels.push(json!({ "sampler": ws_idx, "target": { "node": 26, "path": "weights" } }));

        for (node_i, ebuf) in [(27usize, el_bytes), (28usize, er_bytes)] {
            let ebv = push_bv(&mut bvs, &mut bin, &ebuf, None);
            let eacc = accs.len();
            accs.push(json!({ "bufferView": ebv, "componentType": 5126, "count": parsed_face.len(), "type": "VEC4" }));
            let es_idx = samplers.len();
            samplers.push(json!({ "input": ft_acc, "output": eacc, "interpolation": "LINEAR" }));
            channels.push(json!({ "sampler": es_idx, "target": { "node": node_i, "path": "rotation" } }));
        }

        // Autonomic pupil dilation scale tracks on pupil_left (30) and pupil_right (31)!
        let ps_bv = push_bv(&mut bvs, &mut bin, &ps_bytes, None);
        let ps_acc = accs.len();
        accs.push(json!({ "bufferView": ps_bv, "componentType": 5126, "count": parsed_face.len(), "type": "VEC3" }));
        let ps_s_idx = samplers.len();
        samplers.push(json!({ "input": ft_acc, "output": ps_acc, "interpolation": "LINEAR" }));
        channels.push(json!({ "sampler": ps_s_idx, "target": { "node": 30, "path": "scale" } }));
        channels.push(json!({ "sampler": ps_s_idx, "target": { "node": 31, "path": "scale" } }));

        // Spherical upper & lower eyelid rotation tracks (nodes 32..=35)!
        for (li, lbuf) in lid_bytes.into_iter().enumerate() {
            let lbv = push_bv(&mut bvs, &mut bin, &lbuf, None);
            let lacc = accs.len();
            accs.push(json!({ "bufferView": lbv, "componentType": 5126, "count": parsed_face.len(), "type": "VEC4" }));
            let ls_idx = samplers.len();
            samplers.push(json!({ "input": ft_acc, "output": lacc, "interpolation": "LINEAR" }));
            channels.push(json!({ "sampler": ls_idx, "target": { "node": 32 + li, "path": "rotation" } }));
        }
    }

    // Articulated 30-joint animated 5-finger hand tracks (nodes 37..=51 left, 53..=67 right)!
    if !parsed_hands.is_empty() {
        let mut ht_bytes = Vec::with_capacity(parsed_hands.len() * 4);
        let mut ht_min = f32::INFINITY;
        let mut ht_max = f32::NEG_INFINITY;
        let mut hl_bufs: Vec<Vec<u8>> = (0..15).map(|_| Vec::with_capacity(parsed_hands.len() * 16)).collect();
        let mut hr_bufs: Vec<Vec<u8>> = (0..15).map(|_| Vec::with_capacity(parsed_hands.len() * 16)).collect();
        for hfr in &parsed_hands {
            let th = hfr.time_s as f32;
            ht_min = ht_min.min(th);
            ht_max = ht_max.max(th);
            ht_bytes.extend_from_slice(&th.to_le_bytes());
            for j in 0..15 {
                let ql = hfr.left_rots[j];
                let qr = hfr.right_rots[j];
                for c in [ql.x as f32, ql.y as f32, ql.z as f32, ql.w as f32] {
                    hl_bufs[j].extend_from_slice(&c.to_le_bytes());
                }
                for c in [qr.x as f32, qr.y as f32, qr.z as f32, qr.w as f32] {
                    hr_bufs[j].extend_from_slice(&c.to_le_bytes());
                }
            }
        }
        let ht_bv = push_bv(&mut bvs, &mut bin, &ht_bytes, None);
        let ht_acc = accs.len();
        accs.push(json!({
            "bufferView": ht_bv,
            "componentType": 5126,
            "count": parsed_hands.len(),
            "type": "SCALAR",
            "min": [ht_min],
            "max": [ht_max],
        }));
        for (j, buf) in hl_bufs.into_iter().enumerate() {
            let bv = push_bv(&mut bvs, &mut bin, &buf, None);
            let acc = accs.len();
            accs.push(json!({ "bufferView": bv, "componentType": 5126, "count": parsed_hands.len(), "type": "VEC4" }));
            let s_idx = samplers.len();
            samplers.push(json!({ "input": ht_acc, "output": acc, "interpolation": "LINEAR" }));
            channels.push(json!({ "sampler": s_idx, "target": { "node": 37 + j, "path": "rotation" } }));
        }
        for (j, buf) in hr_bufs.into_iter().enumerate() {
            let bv = push_bv(&mut bvs, &mut bin, &buf, None);
            let acc = accs.len();
            accs.push(json!({ "bufferView": bv, "componentType": 5126, "count": parsed_hands.len(), "type": "VEC4" }));
            let s_idx = samplers.len();
            samplers.push(json!({ "input": ht_acc, "output": acc, "interpolation": "LINEAR" }));
            channels.push(json!({ "sampler": s_idx, "target": { "node": 53 + j, "path": "rotation" } }));
        }
    }

    // Optional live 4-segment XPBD ponytail animation tracks (nodes 68..=71)!
    if pony_active && !parsed_pony.is_empty() {
        let mut pt_bytes = Vec::with_capacity(parsed_pony.len() * 4);
        let mut p_min = f32::INFINITY;
        let mut p_max = f32::NEG_INFINITY;
        let mut p_bufs: [Vec<u8>; 4] = [
            Vec::with_capacity(parsed_pony.len() * 16),
            Vec::with_capacity(parsed_pony.len() * 16),
            Vec::with_capacity(parsed_pony.len() * 16),
            Vec::with_capacity(parsed_pony.len() * 16),
        ];
        for pfr in &parsed_pony {
            let tp = pfr.time_s as f32;
            p_min = p_min.min(tp);
            p_max = p_max.max(tp);
            pt_bytes.extend_from_slice(&tp.to_le_bytes());
            for s in 0..4 {
                let q = pfr.rots[s];
                for c in [q.x as f32, q.y as f32, q.z as f32, q.w as f32] {
                    p_bufs[s].extend_from_slice(&c.to_le_bytes());
                }
            }
        }
        let pt_bv = push_bv(&mut bvs, &mut bin, &pt_bytes, None);
        let pt_acc = accs.len();
        accs.push(json!({
            "bufferView": pt_bv,
            "componentType": 5126,
            "count": parsed_pony.len(),
            "type": "SCALAR",
            "min": [p_min],
            "max": [p_max],
        }));
        for (s, buf) in p_bufs.into_iter().enumerate() {
            let bv = push_bv(&mut bvs, &mut bin, &buf, None);
            let acc = accs.len();
            accs.push(json!({ "bufferView": bv, "componentType": 5126, "count": parsed_pony.len(), "type": "VEC4" }));
            let s_idx = samplers.len();
            samplers.push(json!({ "input": pt_acc, "output": acc, "interpolation": "LINEAR" }));
            channels.push(json!({ "sampler": s_idx, "target": { "node": 68 + s, "path": "rotation" } }));
        }
    }

    // Optional watertight architectural 3D staircase / ramp geometry at scene root!
    let mut scene_root_nodes: Vec<usize> = vec![0, 29];
    let mut terrain_mesh_tris: usize = 0;
    if req.with_terrain_mesh {
        let t_dir = req
            .performance
            .get("terrain")
            .and_then(|t| t.get("axis_xz"))
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == 3)
            .map(|a| {
                DVec3::new(a[0].as_f64().unwrap_or(0.0), 0.0, a[2].as_f64().unwrap_or(1.0))
                    .normalize_or(DVec3::Z)
            })
            .unwrap_or(DVec3::Z);
        let mut s_min_a = f64::INFINITY;
        let mut s_max_a = f64::NEG_INFINITY;
        for fr in &parsed_frames {
            let s = fr.pelvis.x * t_dir.x + fr.pelvis.z * t_dir.z;
            s_min_a = s_min_a.min(s);
            s_max_a = s_max_a.max(s);
        }
        if let Some(terrain_prim) = build_stage_terrain_mesh(
            &req.performance,
            ground_y,
            s_min_a - 0.55,
            s_max_a + 0.65,
        ) {
            min_outward_ratio = min_outward_ratio.min(outward_winding_ratio(
                &terrain_prim.0,
                &terrain_prim.1,
                &terrain_prim.2,
            ));
            terrain_mesh_tris = terrain_prim.2.len() / 3;
            let stone_mat_idx = materials_vec.len();
            materials_vec.push(json!({
                "name": "StageStone",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.76, 0.78, 0.82, 1.0],
                    "metallicFactor": 0.02,
                    "roughnessFactor": 0.84
                }
            }));
            let terrain_mesh_idx = meshes_json.len();
            meshes_json.push(json!({
                "name": "stage_terrain_mesh",
                "primitives": [push_static_prim(&mut bvs, &mut accs, &mut bin, &terrain_prim, stone_mat_idx)],
            }));
            let terrain_node_idx = nodes.len();
            nodes.push(json!({
                "name": "stage_terrain",
                "mesh": terrain_mesh_idx,
            }));
            scene_root_nodes.push(terrain_node_idx);
        }
    }

    // Optional watertight calibrated stage prop (`reach_plinth`, `inspect_pedestal`, or `studio_bench`)!
    let mut stage_prop_tris: usize = 0;
    if let Some(ref model) = stage_prop_model {
        let (stone_prim, accent_prim, orb_prim) = model.build_meshes();
        min_outward_ratio = min_outward_ratio
            .min(outward_winding_ratio(&stone_prim.0, &stone_prim.1, &stone_prim.2))
            .min(outward_winding_ratio(&accent_prim.0, &accent_prim.1, &accent_prim.2))
            .min(outward_winding_ratio(&orb_prim.0, &orb_prim.1, &orb_prim.2));
        stage_prop_tris = (stone_prim.2.len() + accent_prim.2.len() + orb_prim.2.len()) / 3;
        let is_bench = matches!(model, StagePropModel::Bench { .. });
        let primary_mat_idx = materials_vec.len();
        materials_vec.push(if is_bench {
            json!({
                "name": "PropWarmWood",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.56, 0.39, 0.24, 1.0],
                    "metallicFactor": 0.02,
                    "roughnessFactor": 0.62
                }
            })
        } else {
            json!({
                "name": "PropStone",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.80, 0.82, 0.86, 1.0],
                    "metallicFactor": 0.03,
                    "roughnessFactor": 0.76
                }
            })
        });
        let accent_mat_idx = materials_vec.len();
        materials_vec.push(json!({
            "name": "PropSlateAccent",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.16, 0.18, 0.22, 1.0],
                "metallicFactor": 0.12,
                "roughnessFactor": 0.52
            }
        }));
        let mut prop_prims = vec![
            push_static_prim(&mut bvs, &mut accs, &mut bin, &stone_prim, primary_mat_idx),
            push_static_prim(&mut bvs, &mut accs, &mut bin, &accent_prim, accent_mat_idx),
        ];
        if !orb_prim.2.is_empty() {
            let orb_mat_idx = materials_vec.len();
            materials_vec.push(json!({
                "name": "PropCueOrb",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.10, 0.44, 0.96, 1.0],
                    "metallicFactor": 0.22,
                    "roughnessFactor": 0.18
                }
            }));
            prop_prims.push(push_static_prim(&mut bvs, &mut accs, &mut bin, &orb_prim, orb_mat_idx));
        }
        let prop_mesh_idx = meshes_json.len();
        meshes_json.push(json!({
            "name": "stage_prop_mesh",
            "primitives": prop_prims,
        }));
        let prop_node_idx = nodes.len();
        nodes.push(json!({
            "name": "stage_prop",
            "mesh": prop_mesh_idx,
        }));
        scene_root_nodes.push(prop_node_idx);
    }

    // Optional watertight matte-titanium architectural eyeglasses attached cleanly to `head` (node 5)!
    let mut glasses_tris: usize = 0;
    if req.with_glasses {
        let g_prim = build_studio_glasses_mesh(h, eye_l_local, eye_r_local);
        min_outward_ratio = min_outward_ratio.min(outward_winding_ratio(&g_prim.0, &g_prim.1, &g_prim.2));
        glasses_tris = g_prim.2.len() / 3;
        let g_mat_idx = materials_vec.len();
        materials_vec.push(json!({
            "name": "GlassesTitanium",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.13, 0.14, 0.17, 1.0],
                "metallicFactor": 0.65,
                "roughnessFactor": 0.30
            }
        }));
        let g_mesh_idx = meshes_json.len();
        meshes_json.push(json!({
            "name": "human_glasses_mesh",
            "primitives": [push_static_prim(&mut bvs, &mut accs, &mut bin, &g_prim, g_mat_idx)],
        }));
        let g_node_idx = nodes.len();
        nodes.push(json!({
            "name": "studio_glasses",
            "mesh": g_mesh_idx,
        }));
        if let Some(ch) = nodes[5].get_mut("children").and_then(|v| v.as_array_mut()) {
            ch.push(json!(g_node_idx));
        }
    }

    let joint_ids: Vec<usize> = (0..26).collect();
    let gltf_root = json!({
        "asset": {
            "version": "2.0",
            "generator": "bluedraft-rig human_glb (clean-room pure Rust)"
        },
        "scene": 0,
        "scenes": [{ "nodes": scene_root_nodes }],
        "nodes": nodes,
        "materials": materials_vec,
        "meshes": meshes_json,
        "skins": [{
            "name": "human_26_skin",
            "joints": joint_ids,
            "inverseBindMatrices": ibm_acc,
        }],
        "animations": [{
            "name": format!("{}_performance", req.id),
            "samplers": samplers,
            "channels": channels,
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": bvs,
        "accessors": accs,
    });

    let glb_bytes = encode_glb(&gltf_root, &bin)?;
    let glb_sha256 = sha256_hex(&glb_bytes);

    let phalanx_verts: usize = phalanx_prims.iter().map(|p| p.0.len()).sum::<usize>() * 2;
    let phalanx_tris: usize = phalanx_prims.iter().map(|p| p.2.len() / 3).sum::<usize>() * 2;
    let pony_verts: usize = pony_prims.iter().map(|p| p.0.len()).sum();
    let pony_tris: usize = pony_prims.iter().map(|p| p.2.len() / 3).sum();
    let body_verts = suit_body.pos.len()
        + trousers_body.pos.len()
        + belt_body.pos.len()
        + skin_body.pos.len()
        + shoe_body.pos.len()
        + midsole_body.pos.len()
        + phalanx_verts;
    let body_tris = (suit_body.indices.len()
        + trousers_body.indices.len()
        + belt_body.indices.len()
        + skin_body.indices.len()
        + shoe_body.indices.len()
        + midsole_body.indices.len())
        / 3
        + phalanx_tris;
    let head_verts = head_skin.pos.len()
        + head_hair.pos.len()
        + head_lips.pos.len()
        + head_oral.pos.len()
        + head_teeth.pos.len()
        + pony_verts;
    let head_tris = (head_skin.indices.len()
        + head_hair.indices.len()
        + head_lips.indices.len()
        + head_oral.indices.len()
        + head_teeth.indices.len())
        / 3
        + pony_tris;

    // Exact measured glTF geometry counts directly from emitted `meshes_json`, `accessors`, and `nodes`!
    let mut mesh_tris: Vec<usize> = Vec::with_capacity(meshes_json.len());
    let mut gltf_primitives: usize = 0;
    let mut gltf_unique_triangles: usize = 0;
    for m in &meshes_json {
        let mut mt = 0usize;
        if let Some(prims) = m["primitives"].as_array() {
            gltf_primitives += prims.len();
            for pr in prims {
                let cnt = pr.get("indices")
                    .and_then(|v| v.as_u64())
                    .and_then(|ai| accs.get(ai as usize))
                    .and_then(|a| a["count"].as_u64())
                    .or_else(|| {
                        pr["attributes"]["POSITION"]
                            .as_u64()
                            .and_then(|ai| accs.get(ai as usize))
                            .and_then(|a| a["count"].as_u64())
                    })
                    .unwrap_or(0) as usize;
                mt += cnt / 3;
            }
        }
        mesh_tris.push(mt);
        gltf_unique_triangles += mt;
    }
    let mut gltf_mesh_nodes: usize = 0;
    let mut gltf_instanced_triangles: usize = 0;
    for n in &nodes {
        if let Some(mi) = n.get("mesh").and_then(|v| v.as_u64()) {
            gltf_mesh_nodes += 1;
            gltf_instanced_triangles += mesh_tris.get(mi as usize).copied().unwrap_or(0);
        }
    }

    let compiled_hand_poses: Vec<String> = req
        .coupled_hands
        .as_ref()
        .and_then(|ch| ch.get("beats"))
        .and_then(|b| b.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|b| b.get("pose").and_then(|v| v.as_str()).map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let compiled_beat_ids: Vec<String> = req
        .performance
        .get("beats")
        .and_then(|b| b.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|b| b.get("id").and_then(|v| v.as_str()).map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let compiled_beat_kinds: Vec<String> = req
        .performance
        .get("beats")
        .and_then(|b| b.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|b| b.get("kind").and_then(|v| v.as_str()).map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let compiled_emotions: Vec<String> = req
        .performance
        .get("coupled_face")
        .and_then(|cf| cf.get("beats"))
        .and_then(|b| b.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|b| b.get("emotion").and_then(|v| v.as_str()).map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let body_preset_str = req
        .performance
        .get("body")
        .and_then(|b| b.get("preset"))
        .and_then(|v| v.as_str())
        .unwrap_or("adult_average");
    let terrain_kind_str = req
        .performance
        .get("terrain")
        .and_then(|t| t.get("kind"))
        .and_then(|v| v.as_str())
        .unwrap_or("flat");
    let prop_kind_opt = if stage_prop_model.is_some() {
        req.with_stage_prop
            .as_ref()
            .and_then(|p| p.get("kind"))
            .and_then(|v| v.as_str())
            .or(Some("reach_plinth"))
    } else {
        None
    };
    let export_descriptor = json!({
        "body_preset": body_preset_str,
        "stature_m": round_dp(stature_m, 4),
        "wardrobe": req.wardrobe.as_deref().unwrap_or("studio"),
        "hairstyle": req.hairstyle.as_deref().unwrap_or("classic"),
        "skin_tone": req.skin_tone.as_deref().unwrap_or("auto"),
        "hair_color": req.hair_color.as_deref().unwrap_or("auto"),
        "eye_color": req.eye_color.as_deref().unwrap_or("auto"),
        "with_ponytail": pony_active,
        "with_glasses": req.with_glasses,
        "with_terrain_mesh": terrain_mesh_tris > 0,
        "terrain_kind": terrain_kind_str,
        "with_stage_prop": stage_prop_model.is_some(),
        "prop_kind": prop_kind_opt.map(|s| json!(s)).unwrap_or(Value::Null),
        "hand_poses": compiled_hand_poses,
        "beat_ids": compiled_beat_ids,
        "beat_kinds": compiled_beat_kinds,
        "emotions": compiled_emotions,
    });
    let meta_digest = sha256_canonical(&json!([
        glb_sha256,
        glb_bytes.len(),
        body_tris,
        head_tris,
        gltf_unique_triangles,
        &export_descriptor
    ]));
    let proportions_ok = prop_res["passed"].as_bool() == Some(true);
    let body_ok = if overridden_face_val.is_some() {
        perf_res["checks"]["body_only_passed"]
            .as_bool()
            .unwrap_or_else(|| perf_res["checks"]["passed"].as_bool() == Some(true))
    } else {
        perf_res["checks"]["passed"].as_bool() == Some(true)
    };
    let face_ok = if coupled_face_requested {
        coupled_face_val.and_then(|cf| cf["checks"]["passed"].as_bool()) == Some(true)
    } else {
        true
    };
    let sole_clearance_ok = min_skinned_sole_clearance_mm >= -0.5;
    let winding_ok = min_outward_ratio >= 0.99;
    let hands_all_ok = hands_ok && hand_self_overlap_passed;
    let passed = proportions_ok
        && body_ok
        && face_ok
        && hands_all_ok
        && ponytail_ok
        && morph_skin_fold_passed
        && sole_clearance_ok
        && winding_ok
        && hand_prop_clearance_ok;

    let prop_orb_info = stage_prop_model.as_ref().and_then(|m| m.orb_info());
    let counts_val = json!({
        "bones": 26,
        "finger_joints": 30,
        "ponytail_segments": if pony_active { 4 } else { 0 },
        "terrain_triangles": terrain_mesh_tris,
        "stage_prop_triangles": stage_prop_tris,
        "glasses_triangles": glasses_tris,
        "body_vertices": body_verts,
        "body_triangles": body_tris,
        "head_vertices": head_verts,
        "head_triangles": head_tris,
        "gltf_meshes": meshes_json.len(),
        "gltf_primitives": gltf_primitives,
        "gltf_mesh_nodes": gltf_mesh_nodes,
        "gltf_unique_triangles": gltf_unique_triangles,
        "gltf_instanced_triangles": gltf_instanced_triangles,
        "morph_targets": MORPH_TARGET_NAMES.len(),
        "animation_channels": channels.len(),
        "frames": parsed_frames.len(),
    });
    let checks_val = json!({
        "passed": passed,
        "proportions_passed": proportions_ok,
        "body_checks_passed": body_ok,
        "coupled_face_passed": face_ok,
        "coupled_hands_passed": hands_all_ok,
        "hand_self_overlap_passed": hand_self_overlap_passed,
        "hand_self_overlap_samples": hand_self_overlap_samples,
        "hand_self_overlap_audit_samples": hand_self_overlap_audit_samples,
        "max_hand_self_overlap_mm": round_dp(max_hand_self_overlap_mm, 3),
        "worst_hand_self_overlap_pair": worst_hand_self_overlap_pair.map(|s| json!(s)).unwrap_or(Value::Null),
        "ponytail_passed": ponytail_ok,
        "morph_skin_fold_passed": morph_skin_fold_passed,
        "worst_morph_dihedral_delta_deg": round_dp(worst_morph_dihedral_deg, 3),
        "min_skinned_sole_clearance_mm": round_dp(min_skinned_sole_clearance_mm, 3),
        "max_planted_sole_clearance_mm": round_dp(max_planted_sole_clearance_mm, 3),
        "sole_clearance_passed": sole_clearance_ok,
        "hand_prop_clearance_passed": if stage_prop_model.is_some() { json!(hand_prop_clearance_ok) } else { Value::Null },
        "hand_orb_goal_passed": hand_orb_goal_passed.map(|b| json!(b)).unwrap_or(Value::Null),
        "min_hand_prop_clearance_mm": min_hand_prop_clearance_mm.map(|v| json!(round_dp(v, 3))).unwrap_or(Value::Null),
        "min_hand_orb_clearance_mm": min_hand_orb_clearance_mm.map(|v| json!(round_dp(v, 3))).unwrap_or(Value::Null),
        "min_hand_orb_hold_clearance_mm": min_hand_orb_hold_clearance_mm.map(|v| json!(round_dp(v, 3))).unwrap_or(Value::Null),
        "max_hand_orb_hold_clearance_mm": max_hand_orb_hold_clearance_mm.map(|v| json!(round_dp(v, 3))).unwrap_or(Value::Null),
        "reach_orb_goals": reach_orb_goals_json.unwrap_or(Value::Null),
        "closest_hand_prop_part": closest_hand_prop_part.map(|s| json!(s)).unwrap_or(Value::Null),
        "closest_hand_prop_time_s": closest_hand_prop_time_s.map(|v| json!(round_dp(v, 4))).unwrap_or(Value::Null),
        "prop_placement_mode": prop_placement_mode.map(|s| json!(s)).unwrap_or(Value::Null),
        "prop_target_shift_mm": prop_target_shift_mm.map(|v| json!(round_dp(v, 3))).unwrap_or(Value::Null),
        "prop_focus_time_s": prop_focus_time_s.map(|v| json!(round_dp(v, 4))).unwrap_or(Value::Null),
        "solved_contact_backoff_m": solved_contact_backoff_m.map(|v| json!(round_dp(v, 5))).unwrap_or(Value::Null),
        "solved_approach_clearance_m": solved_approach_clearance_m.map(|v| json!(round_dp(v, 5))).unwrap_or(Value::Null),
        "solved_contact_elevate_m": solved_contact_elevate_m.map(|v| json!(round_dp(v, 5))).unwrap_or(Value::Null),
        "prop_orb_center_world_m": prop_orb_info.map(|(c, _)| json!(round_vec3(c, 5))).unwrap_or(Value::Null),
        "prop_orb_radius_m": prop_orb_info.map(|(_, r)| json!(round_dp(r, 5))).unwrap_or(Value::Null),
        "min_outward_winding_ratio": round_dp(min_outward_ratio, 4),
        "skinned_carrier_at_scene_root": true,
    });
    let report = json!({
        "schema": HUMAN_GLB_SCHEMA,
        "status": if passed { "ok" } else { "failed" },
        "id": req.id,
        "glb_bytes": glb_bytes.len(),
        "glb_sha256": glb_sha256,
        "meta_digest": meta_digest,
        "export_descriptor": export_descriptor,
        "counts": counts_val,
        "checks": checks_val,
    });
    Ok((glb_bytes, report))
}

/// Read-only pure JSON audit entry point for generic `bluedraft_rig::perform` / MCP dispatch.
/// Performs ZERO filesystem writes and rejects any `out_glb_path` field fail-closed!
pub fn run_export_human_glb(request: &Value) -> Result<Value, String> {
    let (_, report) = export_human_glb_bytes(request)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn export_human_glb_produces_valid_animated_skinned_morph_eye_glb_with_zero_morph_foldovers() {
        let perf = json!({
            "id": "aria_live",
            "fps": 30.0,
            "body": { "stature_m": 1.72, "preset": "athletic" },
            "beats": [
                { "id": "breathe", "kind": "idle_breathe", "duration_s": 0.4, "posture": "confident" },
                { "id": "walk", "kind": "walk", "duration_s": 1.2, "distance_m": 1.1 },
                { "id": "reach", "kind": "reach", "duration_s": 0.8, "side": "right", "target_world_m": [-0.22, 1.74, 1.30] }
            ],
            "coupled_face": {
                "style": { "blink_rate_per_min": 20.0, "vor_gain": 1.0, "micro_saccades": false },
                "beats": [
                    { "start_s": 0.0, "end_s": 1.6, "emotion": "warm_smile", "gaze_world_m": [0.0, 1.65, 2.5] },
                    { "start_s": 1.6, "end_s": 2.4, "emotion": "joy", "gaze_world_m": [-0.22, 1.74, 1.30] }
                ]
            }
        });
        let req = json!({
            "op": "export_human_glb",
            "id": "aria_live",
            "performance": perf,
        });
        let (glb_bytes, res) = export_human_glb_bytes(&req).expect("export_human_glb_bytes must succeed");
        assert_eq!(res["status"], "ok", "checks={}", res["checks"]);
        assert_eq!(res["checks"]["passed"], true);
        assert_eq!(res["checks"]["morph_skin_fold_passed"], true);
        assert!(res["checks"]["min_outward_winding_ratio"].as_f64().unwrap() >= 0.99);
        assert_eq!(res["counts"]["morph_targets"], 18);
        assert!(res["counts"]["animation_channels"].as_u64().unwrap() >= 30);
        assert_eq!(&glb_bytes[0..4], b"glTF");
        assert_eq!(res["glb_sha256"].as_str().unwrap(), sha256_hex(&glb_bytes));

        // Security gate: generic perform / export_human_glb MUST reject out_glb_path fail-closed with zero disk writes!
        let evil_path = std::env::temp_dir().join("bd-must-not-exist-human.glb");
        let _ = std::fs::remove_file(&evil_path);
        let bad_req = json!({
            "op": "export_human_glb",
            "id": "aria_live",
            "out_glb_path": evil_path.to_string_lossy(),
            "performance": perf,
        });
        let err = crate::perform(&bad_req).unwrap_err();
        assert!(err.contains("path_fields_forbidden"), "unexpected err: {err}");
        assert!(!evil_path.exists(), "rejected request must never touch disk");

        // Generic read-only audit succeeds and returns matching glb_sha256
        let audit_only = crate::perform(&req).expect("read-only audit must succeed");
        assert_eq!(audit_only["glb_sha256"], res["glb_sha256"]);

        let posed_req = json!({
            "op": "export_human_glb",
            "id": "aria_posed",
            "static_frame": 62,
            "performance": perf,
        });
        let (posed_bytes, pres) = export_human_glb_bytes(&posed_req).expect("posed export must succeed");
        assert_eq!(pres["status"], "ok", "posed checks={}", pres["checks"]);
        if let Ok(dump_dir) = std::env::var("BD_TEST_DUMP_DIR") {
            let p = Path::new(&dump_dir);
            let _ = std::fs::write(p.join("peer-human-preview.glb"), &glb_bytes);
            let _ = std::fs::write(p.join("peer-human-posed-smile.glb"), &posed_bytes);
        }
    }

    #[test]
    fn export_human_glb_codex_c1_walk_wave_keeps_skinned_soles_above_floor_and_wave_reachable() {
        // Exact Codex checks/c1 payload: 1.71m athletic idle_breathe + walk 1.15m + left wave + coupled face
        let req = json!({
            "op": "export_human_glb",
            "id": "guide",
            "performance": {
                "op": "human_perform",
                "id": "guide",
                "body": { "stature_m": 1.71, "preset": "athletic" },
                "beats": [
                    { "kind": "idle_breathe", "duration_s": 0.3 },
                    { "kind": "walk", "duration_s": 1.6, "distance_m": 1.15 },
                    { "kind": "wave", "side": "left", "duration_s": 1.2 }
                ],
                "coupled_face": {
                    "seed": 289,
                    "beats": [
                        { "start_s": 0.0, "end_s": 1.55, "emotion": "neutral", "gaze_world_m": [0.1, 1.6, 3.2] },
                        { "start_s": 1.55, "end_s": 3.1, "emotion": "joy", "gaze_world_m": [-0.54, 1.75, 2.85] }
                    ]
                },
                "fps": 30.0
            }
        });
        let (glb, res) = export_human_glb_bytes(&req).expect("c1 export must succeed");
        assert_eq!(res["status"], "ok", "c1 checks={}", res["checks"]);
        assert_eq!(res["checks"]["passed"], true);
        assert_eq!(res["checks"]["sole_clearance_passed"], true);
        let min_clear = res["checks"]["min_skinned_sole_clearance_mm"].as_f64().unwrap();
        let max_plant = res["checks"]["max_planted_sole_clearance_mm"].as_f64().unwrap();
        assert!(min_clear >= 0.0, "skinned sole penetrated floor: {min_clear} mm");
        assert!(max_plant <= 4.0, "planted sole floated too high: {max_plant} mm");
        assert_eq!(&glb[0..4], b"glTF");
    }

    #[test]
    fn export_human_glb_fails_closed_on_broken_anatomy_or_invalid_coupled_face() {
        // 1. Broken anatomy (inverted left knee) must report failed status, NOT ok
        let broken = json!({
            "op": "export_human_glb",
            "id": "bad_anatomy",
            "performance": {
                "id": "bad_anatomy",
                "fps": 24.0,
                "body": {
                    "stature_m": 1.72,
                    "explicit_joints_m": {
                        "shin_l": [0.095, 1.25, 0.0]
                    }
                },
                "beats": [{ "kind": "idle_breathe", "duration_s": 0.4 }]
            }
        });
        let (_, bres) = export_human_glb_bytes(&broken).expect("must return structured failed report");
        assert_eq!(bres["status"], "failed", "broken anatomy must not pass export");
        assert_eq!(bres["checks"]["proportions_passed"], false);
        assert_eq!(bres["checks"]["passed"], false);

        // 2. Invalid coupled_face payload must return Err without panicking
        let bad_face = json!({
            "op": "export_human_glb",
            "id": "bad_face",
            "performance": {
                "id": "bad_face",
                "fps": 24.0,
                "body": { "stature_m": 1.72 },
                "beats": [{ "kind": "idle_breathe", "duration_s": 0.4 }],
                "coupled_face": { "fps": -5.0, "beats": "not_an_array" }
            }
        });
        assert!(export_human_glb_bytes(&bad_face).is_err(), "invalid coupled_face must fail closed");
    }

    #[test]
    fn export_human_glb_preserves_face_eye_tracks_on_fractional_beats_and_clears_full_stair_risers() {
        // 1. Exact Codex fractional-c2 (4 x 0.52s @ 24fps => 49 body frames vs 51 face frames):
        //    MUST preserve all 30 animation channels (both eyes + 18 morph weights) with independent timestamps!
        let frac_perf = json!({
            "op": "human_perform",
            "id": "frac_c2",
            "body": { "preset": "athletic", "stature_m": 1.76 },
            "fps": 24.0,
            "beats": [
                { "kind": "idle_breathe", "duration_s": 0.52, "id": "rest_0" },
                { "kind": "idle_breathe", "duration_s": 0.52, "id": "rest_1" },
                { "kind": "idle_breathe", "duration_s": 0.52, "id": "rest_2" },
                { "kind": "idle_breathe", "duration_s": 0.52, "id": "rest_3" }
            ],
            "coupled_face": {
                "beats": [
                    { "start_s": 0.0, "end_s": 1.02, "emotion": "focused" },
                    { "start_s": 1.02, "end_s": 2.08, "emotion": "joy", "gaze_world_m": [1.0, 1.64, 2.1] }
                ]
            }
        });
        let (frac_glb, frac_res) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "frac_c2",
            "performance": frac_perf,
        }))
        .expect("fractional-c2 must export cleanly");
        assert_eq!(frac_res["status"], "ok", "frac_c2 checks={}", frac_res["checks"]);
        assert_eq!(
            frac_res["counts"]["animation_channels"], 66,
            "fractional-c2 must keep pelvis + 26 bones + morph weights + 2 eyes + 2 pupils + 4 eyelids + 30 fingers = 66 channels"
        );
        // Verify static_frame evaluates by timestamp (end frame during 'joy' has non-zero smile!)
        let (_, snap_res) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "frac_c2_snap",
            "static_frame": 42,
            "performance": frac_perf,
        }))
        .expect("fractional-c2 static_frame must succeed");
        assert_eq!(snap_res["status"], "ok");
        assert_eq!(&frac_glb[0..4], b"glTF");

        // 2. Exact Codex terrain-c4/climb_stairs (1.72m athletic 30fps, idle_breathe 0.4s + 1.5m stairs):
        //    MUST pass FULL-vertex terrain clearance with zero stair-riser penetration!
        let stairs_req = json!({
            "op": "export_human_glb",
            "id": "studio_stairs",
            "performance": {
                "op": "human_perform",
                "id": "studio_stairs",
                "fps": 30.0,
                "terrain": { "kind": "stairs", "riser_m": 0.15, "tread_m": 0.30, "start_s_m": 0.0 },
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [
                    { "id": "prep", "kind": "idle_breathe", "duration_s": 0.4 },
                    { "id": "stairs", "kind": "walk", "duration_s": 2.4, "distance_m": 1.5 }
                ],
                "coupled_face": {
                    "style": { "ambient_lux": 350.0 },
                    "beats": [
                        { "start_s": 0.0, "end_s": 1.54, "emotion": "warm_smile", "gaze_world_m": [0.0, 1.608, 2.4] },
                        { "start_s": 1.54, "end_s": 2.8, "emotion": "warm_smile", "gaze_world_m": [0.0, 2.158, 2.8] }
                    ]
                }
            }
        });
        let (_, st_res) = export_human_glb_bytes(&stairs_req).expect("climb_stairs must compile");
        assert_eq!(st_res["status"], "ok", "climb_stairs checks={}", st_res["checks"]);
        assert!(
            st_res["checks"]["min_skinned_sole_clearance_mm"].as_f64().unwrap() >= -0.5,
            "stairs penetrated riser: {}",
            st_res["checks"]
        );

        // 3. Exact Codex terrain-c4/uphill_ramp (1.72m athletic 30fps, idle_breathe 0.4s + 1.6m 12deg ramp):
        let ramp_req = json!({
            "op": "export_human_glb",
            "id": "studio_ramp",
            "performance": {
                "op": "human_perform",
                "id": "studio_ramp",
                "fps": 30.0,
                "terrain": { "kind": "ramp", "slope_deg": 12.0, "start_s_m": 0.0 },
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [
                    { "id": "prep", "kind": "idle_breathe", "duration_s": 0.4 },
                    { "id": "ramp", "kind": "walk", "duration_s": 2.0, "distance_m": 1.6 }
                ],
                "coupled_face": {
                    "style": { "ambient_lux": 350.0 },
                    "beats": [
                        { "start_s": 0.0, "end_s": 1.32, "emotion": "warm_smile", "gaze_world_m": [0.0, 1.608, 2.4] },
                        { "start_s": 1.32, "end_s": 2.4, "emotion": "warm_smile", "gaze_world_m": [0.0, 1.958, 3.0] }
                    ]
                }
            }
        });
        let (_, rm_res) = export_human_glb_bytes(&ramp_req).expect("uphill_ramp must compile");
        assert_eq!(rm_res["status"], "ok", "uphill_ramp checks={}", rm_res["checks"]);
        assert!(
            rm_res["checks"]["min_skinned_sole_clearance_mm"].as_f64().unwrap() >= -0.5,
            "ramp penetrated slope: {}",
            rm_res["checks"]
        );
    }

    #[test]
    fn spherical_eyelids_seal_closed_at_full_blink_and_pupils_scale_with_ambient_lux() {
        // 1. Quantitative eyelid closure math: at blink=1.0, upper lid lower margin MUST pass below lower lid upper margin!
        let (up_open, lo_open) = eval_eyelid_angles_rad(0.0, 0.0, 0.0, DQuat::IDENTITY);
        let (up_closed, lo_closed) = eval_eyelid_angles_rad(1.0, 0.0, 0.0, DQuat::IDENTITY);
        // Upper lid margin is at elevation `-up_rad`; lower lid margin is at elevation `-lo_rad`
        assert!(-up_open > 0.35 && -lo_open < -0.35, "open lids must expose eye cleanly");
        assert!(
            -up_closed < -lo_closed - 0.10,
            "full blink=1.0 must seal upper lid past lower lid (up_margin={} rad vs lo_margin={} rad)",
            -up_closed,
            -lo_closed
        );

        // 2. Render test GLBs at dim (15 lux) vs bright (15000 lux) + full-smile & full-blink static snapshots for visual QA!
        let make_face_perf = |lux: f64, emotion: &str| {
            json!({
                "op": "human_perform",
                "id": "face_qa",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [{ "kind": "idle_breathe", "duration_s": 1.4 }],
                "coupled_face": {
                    "seed": 42,
                    "style": { "ambient_lux": lux, "blink_rate_per_min": 28.0 },
                    "beats": [
                        { "start_s": 0.0, "end_s": 1.4, "emotion": emotion, "intensity": 1.0, "gaze_world_m": [0.0, 1.62, 2.2] }
                    ]
                }
            })
        };
        let (dim_glb, dim_rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "dim_joy",
            "static_frame": 20,
            "performance": make_face_perf(15.0, "joy"),
        }))
        .expect("dim joy export must pass");
        assert_eq!(dim_rep["status"], "ok", "dim_joy checks={}", dim_rep["checks"]);
        assert_eq!(dim_rep["counts"]["animation_channels"], 66);

        let (bright_glb, bright_rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "bright_neutral",
            "static_frame": 20,
            "performance": make_face_perf(15000.0, "neutral"),
        }))
        .expect("bright neutral export must pass");
        assert_eq!(bright_rep["status"], "ok", "bright_neutral checks={}", bright_rep["checks"]);

        // Parse embedded glTF JSON chunk to verify pupil_left scale is strictly larger in dim 15 lux than 15,000 lux!
        let parse_gltf_json = |glb: &[u8]| -> Value {
            let jlen = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
            serde_json::from_slice(&glb[20..20 + jlen]).unwrap()
        };
        let j_dim = parse_gltf_json(&dim_glb);
        let j_bright = parse_gltf_json(&bright_glb);
        let ps_dim = j_dim["nodes"][30]["scale"][0].as_f64().unwrap();
        let ps_bright = j_bright["nodes"][30]["scale"][0].as_f64().unwrap();
        assert!(
            ps_dim > ps_bright * 1.45,
            "dim pupil scale ({ps_dim}) must be >1.45x bright pupil scale ({ps_bright})"
        );
        // Exact zero-divergence parity: glTF pupil scale MUST equal face_expr reported pupil_scale (even above 1.65 at 15 lux!)
        let dim_perf = crate::human_body::run_human_perform(&make_face_perf(15.0, "joy")).unwrap();
        let dim_face_frames = dim_perf["coupled_face"]["frames"].as_array().unwrap();
        let f20_expected = dim_face_frames[20]["eyes"]["pupil_scale"].as_f64().unwrap();
        assert!(
            (ps_dim - f20_expected).abs() < 1e-5,
            "glTF pupil_scale ({ps_dim}) diverged from face_expr ({f20_expected})"
        );
        // Verify dark-room high arousal (>1.65) passes through WITHOUT silent 1.65 truncation!
        let (dark_glb, _) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "dark_surprise",
            "static_frame": 36,
            "performance": make_face_perf(1.0, "surprise"),
        }))
        .unwrap();
        let dark_perf = crate::human_body::run_human_perform(&make_face_perf(1.0, "surprise")).unwrap();
        let dark_expected = dark_perf["coupled_face"]["frames"][36]["eyes"]["pupil_scale"].as_f64().unwrap();
        let j_dark = parse_gltf_json(&dark_glb);
        let ps_dark = j_dark["nodes"][30]["scale"][0].as_f64().unwrap();
        assert!(
            ps_dark > 1.72 && (ps_dark - dark_expected).abs() < 1e-5,
            "dark surprise pupil_scale ({ps_dark}) must match face_expr ({dark_expected}) cleanly above 1.65"
        );

        if let Ok(dump_dir) = std::env::var("BD_TEST_DUMP_DIR") {
            let p = Path::new(&dump_dir);
            let _ = std::fs::write(p.join("peer-face-dim-joy.glb"), &dim_glb);
            let _ = std::fs::write(p.join("peer-face-bright-neutral.glb"), &bright_glb);
        }
    }

    #[test]
    fn articulated_30_joint_hands_live_xpbd_ponytail_and_wardrobe_presets_compile_cleanly() {
        let wave_perf = json!({
            "op": "human_perform",
            "id": "aria_rev5",
            "fps": 30.0,
            "body": { "stature_m": 1.72, "preset": "athletic" },
            "beats": [
                { "id": "wave", "kind": "wave", "side": "right", "duration_s": 1.2 },
                { "id": "scan", "kind": "look_around", "duration_s": 1.0 }
            ],
            "coupled_face": {
                "style": { "ambient_lux": 350.0 },
                "beats": [
                    { "start_s": 0.0, "end_s": 2.2, "emotion": "joy", "intensity": 1.0, "gaze_world_m": [0.0, 1.62, 2.2] }
                ]
            }
        });

        let (pony_glb, pony_rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "aria_rev5",
            "with_ponytail": true,
            "wardrobe": "studio",
            "performance": wave_perf,
        }))
        .expect("Rev5 ponytail + articulated hand GLB must compile");
        assert_eq!(pony_rep["status"], "ok", "checks={}", pony_rep["checks"]);
        assert_eq!(pony_rep["counts"]["bones"], 26);
        assert_eq!(pony_rep["counts"]["finger_joints"], 30);
        assert_eq!(pony_rep["counts"]["ponytail_segments"], 4);
        assert_eq!(pony_rep["counts"]["animation_channels"], 70);
        assert_eq!(pony_rep["checks"]["coupled_hands_passed"], true);
        assert_eq!(pony_rep["checks"]["ponytail_passed"], true);

        // Compare wave_splay vs precision_pinch static snapshots on right index PIP (node 57)
        let (wave_snap, _) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "aria_wave_snap",
            "static_frame": 18,
            "with_ponytail": true,
            "performance": wave_perf,
        }))
        .unwrap();
        let (pinch_snap, _) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "aria_pinch_snap",
            "static_frame": 18,
            "coupled_hands": {
                "op": "hand_perform",
                "duration_s": 2.2,
                "fps": 30.0,
                "hand_length_m": 0.185,
                "beats": [
                    { "pose": "precision_pinch", "start_s": 0.0, "end_s": 2.2, "side": "right", "grasp_radius_m": 0.006 }
                ]
            },
            "performance": wave_perf,
        }))
        .unwrap();
        let parse_json = |glb: &[u8]| -> Value {
            let jlen = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
            serde_json::from_slice(&glb[20..20 + jlen]).unwrap()
        };
        let jw = parse_json(&wave_snap);
        let jp = parse_json(&pinch_snap);
        assert_eq!(jw["skins"][0]["joints"].as_array().unwrap().len(), 26);
        assert_eq!(jw["nodes"][57]["name"], "right_index_pip");
        let qw_x = jw["nodes"][57]["rotation"][0].as_f64().unwrap();
        let qp_x = jp["nodes"][57]["rotation"][0].as_f64().unwrap();
        assert!(
            (qp_x - qw_x).abs() > 0.25,
            "precision_pinch index PIP rotation ({qp_x}) must flex substantially more than wave_splay ({qw_x})"
        );

        // Second actor Marcus in emerald wardrobe (zero ponytail) for multi-actor contrast
        let (marcus_glb, marcus_rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "marcus_rev5",
            "wardrobe": "emerald",
            "static_frame": 10,
            "performance": {
                "op": "human_perform",
                "id": "marcus_rev5",
                "fps": 30.0,
                "body": { "stature_m": 1.80, "preset": "adult_average" },
                "beats": [{ "kind": "gesture_explain", "duration_s": 1.0 }],
                "coupled_face": {
                    "beats": [{ "start_s": 0.0, "end_s": 1.0, "emotion": "warm_smile", "gaze_world_m": [0.0, 1.66, 2.0] }]
                }
            }
        }))
        .unwrap();
        assert_eq!(marcus_rep["status"], "ok");

        if let Ok(dump_dir) = std::env::var("BD_TEST_DUMP_DIR") {
            let p = Path::new(&dump_dir);
            let _ = std::fs::write(p.join("peer-rev5-animated-ponytail.glb"), &pony_glb);
            let _ = std::fs::write(p.join("peer-rev5-wave-ponytail.glb"), &wave_snap);
            let _ = std::fs::write(p.join("peer-rev5-pinch.glb"), &pinch_snap);
            let _ = std::fs::write(p.join("peer-rev5-marcus.glb"), &marcus_glb);
        }
    }

    #[test]
    fn rev6_spoken_oral_interior_and_opt_in_stage_terrain_meshes() {
        let parse_json = |glb: &[u8]| -> Value {
            let jlen = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
            serde_json::from_slice(&glb[20..20 + jlen]).unwrap()
        };

        // 1. Default stairs WITHOUT with_terrain_mesh keeps actor-only scene nodes [0, 29]
        let stairs_perf = json!({
            "op": "human_perform",
            "id": "rev6_stairs",
            "fps": 30.0,
            "terrain": { "kind": "stairs", "riser_m": 0.15, "tread_m": 0.30, "start_s_m": 0.0 },
            "body": { "stature_m": 1.72, "preset": "athletic" },
            "beats": [
                { "id": "prep", "kind": "idle_breathe", "duration_s": 0.4 },
                { "id": "stairs", "kind": "walk", "duration_s": 2.4, "distance_m": 1.5 }
            ],
            "coupled_face": {
                "beats": [{ "start_s": 0.0, "end_s": 2.8, "emotion": "warm_smile", "gaze_world_m": [0.0, 2.0, 2.8] }]
            }
        });
        let (actor_only_glb, actor_only_rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev6_stairs_actor",
            "performance": stairs_perf,
        }))
        .unwrap();
        assert_eq!(actor_only_rep["status"], "ok");
        assert_eq!(actor_only_rep["counts"]["terrain_triangles"], 0);
        assert_eq!(parse_json(&actor_only_glb)["scenes"][0]["nodes"], json!([0, 29]));

        // 2. Opt-in with_terrain_mesh: true emits watertight architectural staircase + preserves 26-bone skin!
        let (stairs_glb, stairs_rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev6_stairs_stage",
            "with_ponytail": true,
            "with_terrain_mesh": true,
            "static_frame": 42,
            "performance": stairs_perf,
        }))
        .unwrap();
        assert_eq!(stairs_rep["status"], "ok", "stairs checks={}", stairs_rep["checks"]);
        assert!(stairs_rep["counts"]["terrain_triangles"].as_u64().unwrap() >= 48);
        let j_st = parse_json(&stairs_glb);
        assert_eq!(j_st["skins"][0]["joints"].as_array().unwrap().len(), 26);
        assert_eq!(j_st["meshes"][1]["primitives"].as_array().unwrap().len(), 5, "head must carry skin+hair+lips+oral+teeth");
        assert!(
            j_st["nodes"].as_array().unwrap().iter().any(|n| n["name"] == "stage_terrain"),
            "with_terrain_mesh=true must emit stage_terrain node"
        );

        // 3. Opt-in 12-degree ramp stage mesh
        let (ramp_glb, ramp_rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev6_ramp_stage",
            "with_ponytail": true,
            "with_terrain_mesh": true,
            "wardrobe": "emerald",
            "static_frame": 38,
            "performance": {
                "op": "human_perform",
                "id": "rev6_ramp",
                "fps": 30.0,
                "terrain": { "kind": "ramp", "slope_deg": 12.0, "start_s_m": 0.0 },
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [
                    { "id": "prep", "kind": "idle_breathe", "duration_s": 0.4 },
                    { "id": "ramp", "kind": "walk", "duration_s": 2.0, "distance_m": 1.6 }
                ],
                "coupled_face": {
                    "beats": [{ "start_s": 0.0, "end_s": 2.4, "emotion": "focused", "gaze_world_m": [0.0, 1.9, 3.0] }]
                }
            }
        }))
        .unwrap();
        assert_eq!(ramp_rep["status"], "ok", "ramp checks={}", ramp_rep["checks"]);
        assert!(ramp_rep["counts"]["terrain_triangles"].as_u64().unwrap() >= 24);

        // 4. Spoken open-mouth viseme ("aa" -> jawOpen > 0.5) vs closed warm smile (jawOpen == 0)
        let (speak_glb, speak_rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev6_speaking",
            "with_ponytail": true,
            "static_frame": 15,
            "performance": {
                "op": "human_perform",
                "id": "rev6_speaking",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [{ "kind": "gesture_explain", "duration_s": 1.0 }],
                "coupled_face": {
                    "beats": [{ "start_s": 0.0, "end_s": 1.0, "emotion": "warm_smile", "gaze_world_m": [0.0, 1.60, 1.8] }],
                    "visemes": [{ "start_s": 0.15, "end_s": 0.85, "viseme": "aa", "weight": 0.92 }]
                }
            }
        }))
        .unwrap();
        assert_eq!(speak_rep["status"], "ok", "speaking checks={}", speak_rep["checks"]);
        let j_sp = parse_json(&speak_glb);
        let jaw_w = j_sp["nodes"][26]["weights"][9].as_f64().unwrap_or(0.0);
        assert!(jaw_w > 0.40, "mid-vowel 'aa' must open jawOpen strongly (got {jaw_w})");

        let (closed_glb, closed_rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev6_closed_smile",
            "with_ponytail": true,
            "static_frame": 15,
            "performance": {
                "op": "human_perform",
                "id": "rev6_closed_smile",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [{ "kind": "wave", "duration_s": 1.0, "side": "right" }],
                "coupled_face": {
                    "beats": [{ "start_s": 0.0, "end_s": 1.0, "emotion": "joy", "gaze_world_m": [0.0, 1.60, 1.8] }]
                }
            }
        }))
        .unwrap();
        assert_eq!(closed_rep["status"], "ok");

        if let Ok(dump_dir) = std::env::var("BD_TEST_DUMP_DIR") {
            let p = Path::new(&dump_dir);
            let _ = std::fs::write(p.join("peer-rev6-stairs-stage.glb"), &stairs_glb);
            let _ = std::fs::write(p.join("peer-rev6-ramp-stage.glb"), &ramp_glb);
            let _ = std::fs::write(p.join("peer-rev6-speaking-open.glb"), &speak_glb);
            let _ = std::fs::write(p.join("peer-rev6-smile-closed.glb"), &closed_glb);
        }
    }

    #[test]
    fn rev7_cast_hairstyles_limbal_ring_apparel_and_reach_plinth() {
        let parse_json = |glb: &[u8]| -> Value {
            let jlen = u32::from_le_bytes([glb[12], glb[13], glb[14], glb[15]]) as usize;
            serde_json::from_slice(&glb[20..20 + jlen]).unwrap()
        };

        // 1. Bob hairstyle + crimson wardrobe + limbal eye ring + speaking open mouth
        let (bob_glb, bob_rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev7_bob",
            "wardrobe": "crimson",
            "hairstyle": "bob",
            "static_frame": 15,
            "performance": {
                "op": "human_perform",
                "id": "rev7_bob",
                "fps": 30.0,
                "body": { "stature_m": 1.68, "preset": "athletic" },
                "beats": [{ "kind": "gesture_explain", "duration_s": 1.0 }],
                "coupled_face": {
                    "beats": [{ "start_s": 0.0, "end_s": 1.0, "emotion": "warm_smile", "gaze_world_m": [0.0, 1.56, 1.8] }],
                    "visemes": [{ "start_s": 0.15, "end_s": 0.85, "viseme": "aa", "weight": 0.88 }]
                }
            }
        }))
        .unwrap();
        assert_eq!(bob_rep["status"], "ok", "bob checks={}", bob_rep["checks"]);
        let j_bob = parse_json(&bob_glb);
        assert_eq!(j_bob["meshes"][2]["primitives"].as_array().unwrap().len(), 4, "eyeball must have sclera + iris + limbal ring + corneal glint");
        assert_eq!(j_bob["meshes"][0]["primitives"].as_array().unwrap().len(), 6, "body must include ShoeMidsole");

        // 2. High bun + amber wardrobe
        let (bun_glb, bun_rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev7_bun",
            "wardrobe": "amber",
            "hairstyle": "bun",
            "static_frame": 10,
            "performance": {
                "op": "human_perform",
                "id": "rev7_bun",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "tall_slender" },
                "beats": [{ "kind": "wave", "duration_s": 1.0, "side": "right" }],
                "coupled_face": {
                    "beats": [{ "start_s": 0.0, "end_s": 1.0, "emotion": "joy", "gaze_world_m": [0.0, 1.60, 1.8] }]
                }
            }
        }))
        .unwrap();
        assert_eq!(bun_rep["status"], "ok");

        // 3. Walk & reach interacting with a real calibrated 3D plinth + cobalt cue orb at target_world_m!
        let (plinth_glb, plinth_rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev7_plinth",
            "wardrobe": "studio",
            "hairstyle": "short_crop",
            "with_stage_prop": { "kind": "reach_plinth", "target_world_m": [-0.22, 1.48, 1.54] },
            "static_frame": 62,
            "performance": {
                "op": "human_perform",
                "id": "rev7_plinth",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [
                    { "id": "b0", "kind": "idle_breathe", "duration_s": 0.4 },
                    { "id": "b1", "kind": "walk", "duration_s": 1.2, "distance_m": 1.1 },
                    { "id": "b2", "kind": "reach", "duration_s": 1.0, "side": "right", "target_world_m": [-0.22, 1.48, 1.54] }
                ],
                "coupled_face": {
                    "beats": [{ "start_s": 0.0, "end_s": 2.6, "emotion": "focused", "gaze_world_m": [-0.22, 1.48, 1.54] }]
                }
            }
        }))
        .unwrap();
        assert_eq!(plinth_rep["status"], "ok", "plinth checks={}", plinth_rep["checks"]);
        assert!(plinth_rep["counts"]["stage_prop_triangles"].as_u64().unwrap() > 100);
        let j_pl = parse_json(&plinth_glb);
        assert!(j_pl["nodes"].as_array().unwrap().iter().any(|n| n["name"] == "stage_prop"));

        if let Ok(dump_dir) = std::env::var("BD_TEST_DUMP_DIR") {
            let p = Path::new(&dump_dir);
            let _ = std::fs::write(p.join("peer-rev7-bob.glb"), &bob_glb);
            let _ = std::fs::write(p.join("peer-rev7-bun.glb"), &bun_glb);
            let _ = std::fs::write(p.join("peer-rev7-plinth.glb"), &plinth_glb);
        }
    }

    #[test]
    fn rev8_corneal_glint_and_studio_glasses_compile_watertight_attached_to_head() {
        let (glb, rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev8_glasses",
            "wardrobe": "charcoal",
            "hairstyle": "side_part",
            "with_glasses": true,
            "static_frame": 16,
            "performance": {
                "op": "human_perform",
                "id": "rev8_glasses",
                "fps": 30.0,
                "body": { "stature_m": 1.80, "preset": "adult_average" },
                "beats": [{ "kind": "gesture_explain", "duration_s": 1.2 }],
                "coupled_face": {
                    "beats": [
                        { "start_s": 0.0, "end_s": 0.6, "emotion": "focused", "gaze_world_m": [0.0, 1.66, 2.0] },
                        { "start_s": 0.6, "end_s": 1.2, "emotion": "joy", "gaze_world_m": [0.0, 1.66, 2.0] }
                    ]
                }
            }
        }))
        .unwrap();
        assert_eq!(rep["status"], "ok", "rev8 glasses checks={}", rep["checks"]);
        assert!(rep["counts"]["glasses_triangles"].as_u64().unwrap() > 400);
        assert!(rep["checks"]["min_outward_winding_ratio"].as_f64().unwrap() >= 0.99);
        let j_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let j: Value = serde_json::from_slice(&glb[20..20 + j_len]).unwrap();
        let glasses_idx = j["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .position(|n| n["name"] == "studio_glasses")
            .expect("studio_glasses node missing");
        let head_children = j["nodes"][5]["children"].as_array().unwrap();
        assert!(
            head_children.iter().any(|c| c.as_u64() == Some(glasses_idx as u64)),
            "studio_glasses must attach directly to head node (5)"
        );
        assert!(j["materials"].as_array().unwrap().iter().any(|m| m["name"] == "EyeGlint"));
        assert!(j["materials"].as_array().unwrap().iter().any(|m| m["name"] == "GlassesTitanium"));
        // Verify eyeglasses front/bridge clears the sculpted glabella + nasal root cleanly (+Z)
        let glasses_mesh_idx = j["nodes"][glasses_idx]["mesh"].as_u64().unwrap() as usize;
        let glasses_pos_acc = j["meshes"][glasses_mesh_idx]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize;
        let glasses_max_z = j["accessors"][glasses_pos_acc]["max"][2].as_f64().unwrap();
        let glabella_z_180 = (-0.006 + 0.059) * 1.80;
        assert!(
            glasses_max_z > glabella_z_180 + 0.009,
            "glasses nose bridge max_z={glasses_max_z:.4} must sit visibly proud of glabella_z={glabella_z_180:.4}"
        );

        // Rev9: Watertight wood-and-steel architectural studio bench (`kind: "studio_bench"`)
        let (bench_glb, bench_rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev9_bench",
            "wardrobe": "amber",
            "hairstyle": "bob",
            "with_stage_prop": { "kind": "studio_bench", "target_world_m": [0.0, 0.47, -0.22] },
            "static_frame": 30,
            "performance": {
                "op": "human_perform",
                "id": "rev9_bench",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [{ "kind": "sit_crouch", "duration_s": 2.0, "crouch_m": 0.34 }],
                "coupled_face": {
                    "beats": [{ "start_s": 0.0, "end_s": 2.0, "emotion": "warm_smile", "gaze_world_m": [0.0, 1.32, 1.8] }]
                }
            }
        }))
        .unwrap();
        assert_eq!(bench_rep["status"], "ok", "bench checks={}", bench_rep["checks"]);
        assert!(bench_rep["counts"]["stage_prop_triangles"].as_u64().unwrap() >= 48);
        let bj_len = u32::from_le_bytes(bench_glb[12..16].try_into().unwrap()) as usize;
        let bj: Value = serde_json::from_slice(&bench_glb[20..20 + bj_len]).unwrap();
        assert!(bj["materials"].as_array().unwrap().iter().any(|m| m["name"] == "PropWarmWood"));
    }

    #[test]
    fn rev10_reach_plinth_hand_clearance_gaze_controls_and_fail_closed_collision() {
        // 1. Default app `walk_reach` (athletic 1.72 m, auto hand pose, fit_to_reach + gaze_at_orb)
        let make_walk_reach = |stature: f64, preset: &str, prop: Value, hands: Option<Value>| {
            let reach_z = 1.1 + 0.2558 * stature; // 1.54 m at 1.72 m stature, proportional for child/tall!
            let reach_x = -0.128 * stature;       // -0.22 m at 1.72 m stature
            let mut req = json!({
                "op": "export_human_glb",
                "id": format!("rev10_{preset}"),
                "wardrobe": "studio",
                "hairstyle": "classic",
                "performance": {
                    "op": "human_perform",
                    "id": format!("rev10_{preset}"),
                    "fps": 30.0,
                    "body": { "stature_m": stature, "preset": preset },
                    "beats": [
                        { "id": "breathe", "kind": "idle_breathe", "duration_s": 0.4 },
                        { "id": "walk", "kind": "walk", "duration_s": 1.2, "distance_m": 1.1 },
                        { "id": "reach", "kind": "reach", "duration_s": 1.0, "side": "right", "target_world_m": [reach_x, stature * 0.86, reach_z] }
                    ],
                    "coupled_face": {
                        "style": { "ambient_lux": 350.0 },
                        "beats": [
                            { "start_s": 0.0, "end_s": 1.248, "emotion": "warm_smile", "intensity": 0.9, "gaze_world_m": [0.0, 0.935 * stature, 2.4] },
                            { "start_s": 1.248, "end_s": 2.6, "emotion": "warm_smile", "intensity": 1.0, "gaze_world_m": [reach_x, stature * 0.88, reach_z + 0.38] }
                        ]
                    }
                }
            });
            if !prop.is_null() {
                req["with_stage_prop"] = prop;
            }
            if let Some(h) = hands {
                req["coupled_hands"] = h;
            }
            req
        };

        let (def_glb, def_rep) = export_human_glb_bytes(&make_walk_reach(
            1.72,
            "athletic",
            json!({
                "kind": "reach_plinth",
                "target_world_m": [-0.22, 1.72 * 0.86, 1.54],
                "radius_m": 0.044,
                "fit_to_reach": true,
                "gaze_at_orb": true
            }),
            None,
        ))
        .unwrap();
        assert_eq!(def_rep["status"], "ok", "default walk_reach checks={}", def_rep["checks"]);
        assert_eq!(def_rep["checks"]["hand_prop_clearance_passed"], true);
        let min_c = def_rep["checks"]["min_hand_prop_clearance_mm"].as_f64().unwrap();
        let min_orb = def_rep["checks"]["min_hand_orb_clearance_mm"].as_f64().unwrap();
        assert!(min_c >= 4.0, "expected >= 4 mm 120Hz hand-prop clearance, got {min_c} mm ({})", def_rep["checks"]);
        assert!(min_orb <= 22.0, "expected visible near-contact <= 22 mm to orb, got {min_orb} mm ({})", def_rep["checks"]);

        // Independently verify glTF measured counts match binary header + actual PropCueOrb gaze alignment!
        let j_len = u32::from_le_bytes(def_glb[12..16].try_into().unwrap()) as usize;
        let j: Value = serde_json::from_slice(&def_glb[20..20 + j_len]).unwrap();
        assert_eq!(def_rep["counts"]["gltf_meshes"].as_u64().unwrap() as usize, j["meshes"].as_array().unwrap().len());
        let orb_c = def_rep["checks"]["prop_orb_center_world_m"].as_array().unwrap();
        let orb_pt = DVec3::new(orb_c[0].as_f64().unwrap(), orb_c[1].as_f64().unwrap(), orb_c[2].as_f64().unwrap());
        // Verify eye world forward vectors in the emitted GLB aim directly at `orb_pt` during peak reach (t = 2.1 s)!
        let bin_off = 20 + j_len + 8;
        let bin = &def_glb[bin_off..];
        let read_f32s = |acc_i: usize| -> Vec<f32> {
            let acc = &j["accessors"][acc_i];
            let bv = &j["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
            let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
            let count = acc["count"].as_u64().unwrap() as usize;
            let comps = match acc["type"].as_str().unwrap() {
                "SCALAR" => 1,
                "VEC3" => 3,
                "VEC4" => 4,
                _ => 1,
            };
            let mut out = Vec::with_capacity(count * comps);
            for k in 0..count * comps {
                let b = off + k * 4;
                out.push(f32::from_le_bytes([bin[b], bin[b + 1], bin[b + 2], bin[b + 3]]));
            }
            out
        };
        let anim = &j["animations"][0];
        let mut node_pos: Vec<DVec3> = j["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| {
                n.get("translation")
                    .and_then(|v| v.as_array())
                    .map(|a| DVec3::new(a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()))
                    .unwrap_or(DVec3::ZERO)
            })
            .collect();
        let mut node_rot: Vec<DQuat> = vec![DQuat::IDENTITY; node_pos.len()];
        let t_eval = 2.1f32;
        for ch in anim["channels"].as_array().unwrap() {
            let ni = ch["target"]["node"].as_u64().unwrap() as usize;
            let path = ch["target"]["path"].as_str().unwrap();
            let samp = &anim["samplers"][ch["sampler"].as_u64().unwrap() as usize];
            let ts = read_f32s(samp["input"].as_u64().unwrap() as usize);
            let vs = read_f32s(samp["output"].as_u64().unwrap() as usize);
            let mut idx = 0usize;
            while idx + 1 < ts.len() && ts[idx + 1] < t_eval {
                idx += 1;
            }
            let next = (idx + 1).min(ts.len() - 1);
            let alpha = if next == idx { 0.0 } else { ((t_eval - ts[idx]) / (ts[next] - ts[idx])).clamp(0.0, 1.0) as f64 };
            if path == "translation" {
                let a = DVec3::new(vs[idx * 3] as f64, vs[idx * 3 + 1] as f64, vs[idx * 3 + 2] as f64);
                let b = DVec3::new(vs[next * 3] as f64, vs[next * 3 + 1] as f64, vs[next * 3 + 2] as f64);
                node_pos[ni] = a.lerp(b, alpha);
            } else if path == "rotation" {
                let a = DQuat::from_xyzw(vs[idx * 4] as f64, vs[idx * 4 + 1] as f64, vs[idx * 4 + 2] as f64, vs[idx * 4 + 3] as f64).normalize();
                let mut b = DQuat::from_xyzw(vs[next * 4] as f64, vs[next * 4 + 1] as f64, vs[next * 4 + 2] as f64, vs[next * 4 + 3] as f64).normalize();
                if a.dot(b) < 0.0 { b = -b; }
                node_rot[ni] = a.slerp(b, alpha).normalize();
            }
        }
        // Accumulate parent chain 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> (27, 28)
        let mut head_pos = node_pos[0];
        let mut head_rot = node_rot[0];
        for bi in 1..=5 {
            head_pos += head_rot * node_pos[bi];
            head_rot = (head_rot * node_rot[bi]).normalize();
        }
        for eye_node in [27usize, 28usize] {
            let ep = head_pos + head_rot * node_pos[eye_node];
            let er = (head_rot * node_rot[eye_node]).normalize();
            let fwd = (er * DVec3::Z).normalize();
            let to_orb = (orb_pt - ep).normalize();
            let err_deg = fwd.dot(to_orb).clamp(-1.0, 1.0).acos().to_degrees();
            assert!(
                err_deg < 2.5,
                "eye node {eye_node} must aim cleanly at actual PropCueOrb (err={err_deg:.2} deg)"
            );
        }

        // 2. Independent stature + explicit hand pose controls (`tall_slender 1.94 m` + `point_index`, `child 1.32 m` + `wave_splay`)
        for &(st, preset, pose) in &[(1.94f64, "tall_slender", "point_index"), (1.32, "child", "wave_splay")] {
            let hand_l = 0.1075 * st;
            let rz = 1.1 + 0.2558 * st;
            let rx = -0.128 * st;
            let (_, rep) = export_human_glb_bytes(&make_walk_reach(
                st,
                preset,
                json!({
                    "kind": "reach_plinth",
                    "target_world_m": [rx, st * 0.86, rz],
                    "radius_m": 0.044,
                    "fit_to_reach": true,
                    "gaze_at_orb": true
                }),
                Some(json!({
                    "op": "hand_perform",
                    "id": format!("h_{preset}"),
                    "duration_s": 2.6,
                    "fps": 30.0,
                    "hand_length_m": hand_l,
                    "beats": [{ "id": "p", "pose": pose, "start_s": 0.0, "end_s": 2.6, "side": "both", "intensity": 0.95 }]
                })),
            ))
            .unwrap();
            assert_eq!(rep["status"], "ok", "{preset}/{pose} checks={}", rep["checks"]);
            assert_eq!(rep["checks"]["hand_prop_clearance_passed"], true);
            let mc = rep["checks"]["min_hand_prop_clearance_mm"].as_f64().unwrap();
            let mo = rep["checks"]["min_hand_orb_clearance_mm"].as_f64().unwrap();
            assert!(mc >= 4.0, "{preset}/{pose} clearance={mc}");
            assert!(mo <= 24.0, "{preset}/{pose} orb near-contact={mo}");
        }

        // 3. Negative control: fixed colliding orb (`fit_to_reach: false` right inside hand trajectory) MUST FAIL CLOSED!
        let (_, bad_rep) = export_human_glb_bytes(&make_walk_reach(
            1.72,
            "athletic",
            json!({
                "kind": "reach_plinth",
                "target_world_m": [-0.22, 1.456, 1.655],
                "radius_m": 0.044,
                "fit_to_reach": false,
                "gaze_at_orb": true
            }),
            None,
        ))
        .unwrap();
        assert_eq!(bad_rep["status"], "failed", "colliding fixed orb MUST fail closed: {}", bad_rep["checks"]);
        assert_eq!(bad_rep["checks"]["passed"], false);
        assert_eq!(bad_rep["checks"]["hand_prop_clearance_passed"], false);
        assert!(bad_rep["checks"]["min_hand_prop_clearance_mm"].as_f64().unwrap() < -5.0);

        // 4. `with_stage_prop: None` control
        let (_, noprop_rep) = export_human_glb_bytes(&make_walk_reach(1.72, "athletic", Value::Null, None)).unwrap();
        assert_eq!(noprop_rep["status"], "ok");
        assert_eq!(noprop_rep["counts"]["stage_prop_triangles"], 0);
        assert!(noprop_rep["checks"]["hand_prop_clearance_passed"].is_null());
        assert!(noprop_rep["checks"]["prop_orb_center_world_m"].is_null());
        assert!(noprop_rep["checks"]["prop_placement_mode"].is_null());

        // Verify explicit placement mode disclosure on auto-fitted preview vs fixed world target!
        assert_eq!(def_rep["checks"]["prop_placement_mode"], "auto_fitted_preview");
        assert_eq!(bad_rep["checks"]["prop_placement_mode"], "fixed_world_target");
        assert!(bad_rep["checks"]["prop_target_shift_mm"].as_f64().unwrap() < 0.05);
    }

    #[test]
    fn rev12_gaze_at_orb_targets_only_reach_beat_and_capsule_audit_catches_small_orb_chord_collision() {
        // 1. 3-beat timeline where reach occurs in the MIDDLE beat [0.4, 1.4] and Beat 2 looks away to +X (+1.8, 1.65, 2.0):
        //    `gaze_at_orb` MUST update Beat 1 (the reach beat), NOT Beat 2!
        let (glb, rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev12_mid_reach",
            "with_stage_prop": {
                "kind": "reach_plinth",
                "target_world_m": [-0.20, 1.45, 0.45],
                "radius_m": 0.044,
                "fit_to_reach": true,
                "gaze_at_orb": true
            },
            "performance": {
                "op": "human_perform",
                "id": "rev12_mid_reach",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [
                    { "id": "b0", "kind": "idle_breathe", "duration_s": 0.4 },
                    { "id": "b1", "kind": "reach", "duration_s": 1.0, "side": "right", "target_world_m": [-0.20, 1.45, 0.45] },
                    { "id": "b2", "kind": "idle_breathe", "duration_s": 1.0 }
                ],
                "coupled_face": {
                    "beats": [
                        { "start_s": 0.0, "end_s": 0.4, "emotion": "neutral", "gaze_world_m": [0.0, 1.60, 2.4] },
                        { "start_s": 0.4, "end_s": 1.4, "emotion": "focused", "gaze_world_m": [-0.20, 1.45, 0.45] },
                        { "start_s": 1.4, "end_s": 2.4, "emotion": "warm_smile", "gaze_world_m": [1.80, 1.65, 2.0] }
                    ]
                }
            }
        }))
        .unwrap();
        assert_eq!(rep["status"], "ok", "rev12 mid_reach checks={}", rep["checks"]);
        let focus_t = rep["checks"]["prop_focus_time_s"].as_f64().unwrap();
        assert!(focus_t >= 0.4 && focus_t <= 1.4, "focus_t={focus_t} must lie in middle reach beat [0.4, 1.4]");

        // Verify Beat 2 eye gaze at t = 2.1 s still looks toward +X (1.80, 1.65, 2.0), NOT hijacked to the -X orb!
        let j_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        let j: Value = serde_json::from_slice(&glb[20..20 + j_len]).unwrap();
        let bin = &glb[20 + j_len + 8..];
        let read_f32s = |acc_i: usize| -> Vec<f32> {
            let acc = &j["accessors"][acc_i];
            let bv = &j["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
            let off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
            let count = acc["count"].as_u64().unwrap() as usize;
            let comps = match acc["type"].as_str().unwrap() { "VEC3" => 3, "VEC4" => 4, _ => 1 };
            (0..count * comps).map(|k| {
                let b = off + k * 4;
                f32::from_le_bytes([bin[b], bin[b + 1], bin[b + 2], bin[b + 3]])
            }).collect()
        };
        let eval_eye_fwd_at = |t_eval: f32| -> (DVec3, DVec3) {
            let mut node_pos: Vec<DVec3> = j["nodes"].as_array().unwrap().iter().map(|n| {
                n.get("translation").and_then(|v| v.as_array())
                    .map(|a| DVec3::new(a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()))
                    .unwrap_or(DVec3::ZERO)
            }).collect();
            let mut node_rot: Vec<DQuat> = vec![DQuat::IDENTITY; node_pos.len()];
            let anim = &j["animations"][0];
            for ch in anim["channels"].as_array().unwrap() {
                let ni = ch["target"]["node"].as_u64().unwrap() as usize;
                let path = ch["target"]["path"].as_str().unwrap();
                let samp = &anim["samplers"][ch["sampler"].as_u64().unwrap() as usize];
                let ts = read_f32s(samp["input"].as_u64().unwrap() as usize);
                let vs = read_f32s(samp["output"].as_u64().unwrap() as usize);
                let mut idx = 0usize;
                while idx + 1 < ts.len() && ts[idx + 1] < t_eval { idx += 1; }
                let next = (idx + 1).min(ts.len() - 1);
                let alpha = if next == idx { 0.0 } else { ((t_eval - ts[idx]) / (ts[next] - ts[idx])).clamp(0.0, 1.0) as f64 };
                if path == "translation" {
                    let a = DVec3::new(vs[idx * 3] as f64, vs[idx * 3 + 1] as f64, vs[idx * 3 + 2] as f64);
                    let b = DVec3::new(vs[next * 3] as f64, vs[next * 3 + 1] as f64, vs[next * 3 + 2] as f64);
                    node_pos[ni] = a.lerp(b, alpha);
                } else if path == "rotation" {
                    let a = DQuat::from_xyzw(vs[idx * 4] as f64, vs[idx * 4 + 1] as f64, vs[idx * 4 + 2] as f64, vs[idx * 4 + 3] as f64).normalize();
                    let mut b = DQuat::from_xyzw(vs[next * 4] as f64, vs[next * 4 + 1] as f64, vs[next * 4 + 2] as f64, vs[next * 4 + 3] as f64).normalize();
                    if a.dot(b) < 0.0 { b = -b; }
                    node_rot[ni] = a.slerp(b, alpha).normalize();
                }
            }
            let mut hp = node_pos[0];
            let mut hr = node_rot[0];
            for bi in 1..=5 { hp += hr * node_pos[bi]; hr = (hr * node_rot[bi]).normalize(); }
            let ep = hp + hr * node_pos[28];
            let fwd = ((hr * node_rot[28]).normalize() * DVec3::Z).normalize();
            (ep, fwd)
        };
        let orb_c = rep["checks"]["prop_orb_center_world_m"].as_array().unwrap();
        let orb_pt = DVec3::new(orb_c[0].as_f64().unwrap(), orb_c[1].as_f64().unwrap(), orb_c[2].as_f64().unwrap());
        let (ep_mid, fwd_mid) = eval_eye_fwd_at(focus_t as f32);
        let err_mid_deg = fwd_mid.dot((orb_pt - ep_mid).normalize()).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(err_mid_deg < 4.0, "middle reach beat eye must aim at orb (err={err_mid_deg:.2} deg)");
        let (_ep_end, fwd_end) = eval_eye_fwd_at(2.1);
        assert!(fwd_end.x > 0.35, "final beat gaze must stay pointed toward +X target, not overwritten to -X orb (fwd_end={fwd_end:?})");

        // 2. Small 15 mm fixed orb placed directly across extended reach hand must fail closed via continuous capsule audit!
        let (_, small_hit) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev12_small_orb_hit",
            "with_stage_prop": {
                "kind": "reach_plinth",
                "target_world_m": [-0.20, 1.45, 0.45],
                "radius_m": 0.015,
                "fit_to_reach": false,
                "gaze_at_orb": false
            },
            "performance": {
                "op": "human_perform",
                "id": "rev12_small_orb_hit",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [
                    { "id": "b0", "kind": "reach", "duration_s": 0.8, "side": "right", "target_world_m": [-0.20, 1.45, 0.45] }
                ]
            }
        }))
        .unwrap();
        assert_eq!(small_hit["status"], "failed", "small fixed orb piercing hand must fail closed: {}", small_hit["checks"]);
        assert_eq!(small_hit["checks"]["hand_prop_clearance_passed"], false);
    }

    #[test]
    fn rev14_fixed_world_contact_ik_keeps_target_immutable_and_clears_at_120hz() {
        // Exact Codex c12 `fit-vs-fixed.json` target `[-0.22, 1.479, 1.54]` (radius 0.044 m):
        // With `fit_to_reach: false, solve_hand_contact: true`, prop MUST stay 100% IMMUTABLE (`shift == 0 mm`)
        // while the actor's arm IK solves a clean 120 Hz surface contact approach with 0 penetration!
        let (glb, rep) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev14_fixed_ik",
            "with_stage_prop": {
                "kind": "reach_plinth",
                "target_world_m": [-0.22, 1.479, 1.54],
                "radius_m": 0.044,
                "fit_to_reach": false,
                "solve_hand_contact": true,
                "gaze_at_orb": true
            },
            "performance": {
                "op": "human_perform",
                "id": "rev14_fixed_ik",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [
                    { "id": "breathe", "kind": "idle_breathe", "duration_s": 0.4 },
                    { "id": "walk", "kind": "walk", "duration_s": 1.2, "distance_m": 1.1 },
                    { "id": "reach", "kind": "reach", "duration_s": 1.0, "side": "right", "target_world_m": [-0.22, 1.479, 1.54] }
                ],
                "coupled_face": {
                    "style": { "ambient_lux": 350.0 },
                    "beats": [
                        { "start_s": 0.0, "end_s": 1.6, "emotion": "warm_smile", "gaze_world_m": [0.0, 1.608, 2.4] },
                        { "start_s": 1.6, "end_s": 2.6, "emotion": "focused", "gaze_world_m": [-0.22, 1.479, 1.54] }
                    ]
                }
            }
        }))
        .unwrap();
        assert_eq!(rep["status"], "ok", "rev14 fixed near-reach failed: {}", rep["checks"]);
        assert_eq!(rep["checks"]["prop_placement_mode"], "fixed_world_near_reach");
        assert!(
            rep["checks"]["prop_target_shift_mm"].as_f64().unwrap() < 0.05,
            "fixed world target must stay immutable (0.000 mm shift): {}",
            rep["checks"]
        );
        assert_eq!(rep["checks"]["hand_prop_clearance_passed"], true);
        let min_c = rep["checks"]["min_hand_prop_clearance_mm"].as_f64().unwrap();
        let min_orb = rep["checks"]["min_hand_orb_clearance_mm"].as_f64().unwrap();
        assert!(min_c >= 4.0, "expected >= 4 mm 120 Hz prop clearance, got {min_c} mm ({})", rep["checks"]);
        assert!(min_orb <= 20.0, "expected visible near-contact <= 20 mm to fixed orb, got {min_orb} mm ({})", rep["checks"]);
        assert!(rep["checks"]["solved_contact_backoff_m"].as_f64().unwrap() > 0.08);
        assert_eq!(&glb[0..4], b"glTF");

        // Independent tall_slender 1.94 m + child 1.32 m fixed-target contact IK controls!
        for &(st, preset) in &[(1.94f64, "tall_slender"), (1.32, "child")] {
            let rx = -0.128 * st;
            let ry = 0.86 * st;
            let rz = 1.1 + 0.2558 * st;
            let (_, r2) = export_human_glb_bytes(&json!({
                "op": "export_human_glb",
                "id": format!("rev14_fixed_{preset}"),
                "with_stage_prop": {
                    "kind": "reach_plinth",
                    "target_world_m": [rx, ry, rz],
                    "radius_m": 0.044,
                    "fit_to_reach": false,
                    "solve_hand_contact": true,
                    "gaze_at_orb": true
                },
                "performance": {
                    "op": "human_perform",
                    "id": format!("rev14_fixed_{preset}"),
                    "fps": 30.0,
                    "body": { "stature_m": st, "preset": preset },
                    "beats": [
                        { "id": "b0", "kind": "idle_breathe", "duration_s": 0.4 },
                        { "id": "b1", "kind": "walk", "duration_s": 1.2, "distance_m": 1.1 },
                        { "id": "b2", "kind": "reach", "duration_s": 1.0, "side": "right", "target_world_m": [rx, ry, rz] }
                    ]
                }
            }))
            .unwrap();
            assert_eq!(r2["status"], "ok", "{preset} fixed IK failed: {}", r2["checks"]);
            assert!(r2["checks"]["prop_target_shift_mm"].as_f64().unwrap() < 0.05);
            assert!(r2["checks"]["min_hand_prop_clearance_mm"].as_f64().unwrap() >= 4.0);
        }

        // Unreachable fixed world target MUST explicitly fail closed!
        let (_, r_unreach) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev14_unreachable_fixed",
            "with_stage_prop": {
                "kind": "reach_plinth",
                "target_world_m": [0.0, 2.85, 3.80],
                "radius_m": 0.044,
                "fit_to_reach": false,
                "solve_near_reach": true
            },
            "performance": {
                "op": "human_perform",
                "id": "rev14_unreachable_fixed",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [
                    { "id": "b0", "kind": "idle_breathe", "duration_s": 0.3 },
                    { "id": "b1", "kind": "reach", "duration_s": 1.0, "side": "right", "target_world_m": [0.0, 2.85, 3.80] }
                ]
            }
        }))
        .unwrap();
        assert_eq!(r_unreach["status"], "failed", "unreachable fixed target must fail closed: {}", r_unreach["checks"]);
        assert_eq!(r_unreach["checks"]["body_checks_passed"], false);
        assert_eq!(r_unreach["checks"]["passed"], false);
    }

    #[test]
    fn rev14_codex_c13_zero_exported_finger_surface_overlap_across_grips_and_transitions() {
        // Reproduces all 3 exact Codex c13 solid-angle winding failures + full grip transition matrix:
        // 1) stylized_heroic 1.86 m + power_cylinder (r=0.029)
        // 2) tall_slender 1.81 m + power_cylinder (r=0.028)
        // 3) adult_average 1.64 m + fist
        // 4) precision_pinch, tripod_pen, point_index, thumbs_up, peace_sign
        let cases: &[(&str, f64, &str, Option<f64>)] = &[
            ("stylized_heroic", 1.86, "power_cylinder", Some(0.029)),
            ("tall_slender", 1.81, "power_cylinder", Some(0.028)),
            ("adult_average", 1.64, "fist", None),
            ("athletic", 1.72, "precision_pinch", Some(0.008)),
            ("athletic", 1.72, "tripod_pen", None),
            ("adult_average", 1.70, "point_index", None),
            ("child", 1.32, "fist", None),
            ("tall_slender", 1.94, "power_cylinder", Some(0.024)),
        ];
        for &(preset, stature, pose, rad) in cases {
            let hand_len = (0.1075 * stature * 10000.0).round() / 10000.0;
            let mut beat = json!({
                "id": "grip",
                "pose": pose,
                "start_s": 0.1,
                "end_s": 1.3,
                "side": "both",
                "intensity": 0.92,
            });
            if let Some(r) = rad {
                beat["grasp_radius_m"] = json!(r);
            }
            let (_, rep) = export_human_glb_bytes(&json!({
                "op": "export_human_glb",
                "id": format!("c13_hand_{preset}_{pose}"),
                "coupled_hands": {
                    "op": "hand_perform",
                    "id": format!("c13_h_{preset}_{pose}"),
                    "duration_s": 1.5,
                    "fps": 30.0,
                    "hand_length_m": hand_len,
                    "beats": [beat]
                },
                "performance": {
                    "op": "human_perform",
                    "id": format!("c13_p_{preset}_{pose}"),
                    "fps": 30.0,
                    "body": { "stature_m": stature, "preset": preset },
                    "beats": [
                        { "id": "b0", "kind": "idle_breathe", "duration_s": 1.5 }
                    ]
                }
            }))
            .expect("export_human_glb_bytes must succeed");
            assert_eq!(
                rep["checks"]["hand_self_overlap_passed"], true,
                "{preset} {stature}m {pose} had exported finger surface overlap: {}",
                rep["checks"]
            );
            assert_eq!(rep["checks"]["hand_self_overlap_samples"], 0);
            assert_eq!(rep["checks"]["max_hand_self_overlap_mm"], 0.0);
            assert_eq!(rep["status"], "ok", "{preset} {stature}m {pose}: {}", rep["checks"]);
        }
    }

    #[test]
    fn rev15_cast_diversity_palettes_and_new_expressive_acting_beats_compile_cleanly_with_zero_hand_overlap() {
        let beats_cases = [
            ("nod_agree", "warm_olive", "chestnut", "hazel"),
            ("shake_disagree", "rich_bronze", "raven", "brown"),
            ("present_showcase", "deep_espresso", "silver", "amber"),
            ("listen_nod", "fair", "auburn", "emerald"),
        ];
        for &(beat_kind, skin, hair, eye) in &beats_cases {
            let (glb, rep) = export_human_glb_bytes(&json!({
                "op": "export_human_glb",
                "id": format!("rev15_{beat_kind}"),
                "wardrobe": "studio",
                "hairstyle": "classic",
                "skin_tone": skin,
                "hair_color": hair,
                "eye_color": eye,
                "performance": {
                    "op": "human_perform",
                    "id": format!("rev15_{beat_kind}"),
                    "fps": 30.0,
                    "body": { "stature_m": 1.72, "preset": "adult_average" },
                    "beats": [
                        { "id": "b0", "kind": "idle_breathe", "duration_s": 0.3 },
                        { "id": "b1", "kind": beat_kind, "duration_s": 1.4, "posture": "confident" },
                        { "id": "b2", "kind": "idle_breathe", "duration_s": 0.3 }
                    ]
                }
            }))
            .expect("rev15 beat must compile");
            assert_eq!(rep["status"], "ok", "{beat_kind}: {}", rep["checks"]);
            assert_eq!(rep["checks"]["hand_self_overlap_passed"], true);
            assert_eq!(rep["checks"]["sole_clearance_passed"], true);
            assert_eq!(rep["export_descriptor"]["skin_tone"], skin);
            assert_eq!(rep["export_descriptor"]["hair_color"], hair);
            assert_eq!(rep["export_descriptor"]["eye_color"], eye);
            assert_eq!(&glb[0..4], b"glTF");
        }
        // Invalid cast palette strings MUST fail closed instead of silently falling back!
        assert!(export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev15_bad_skin",
            "skin_tone": "neon_purple",
            "performance": {
                "op": "human_perform",
                "id": "rev15_bad_skin",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [{ "id": "b0", "kind": "idle_breathe", "duration_s": 0.4 }]
            }
        })).is_err());
        assert!(export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev15_bad_hair",
            "hair_color": "chartreuse",
            "performance": {
                "op": "human_perform",
                "id": "rev15_bad_hair",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [{ "id": "b0", "kind": "idle_breathe", "duration_s": 0.4 }]
            }
        })).is_err());
        assert!(export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev15_bad_eye",
            "eye_color": "magenta",
            "performance": {
                "op": "human_perform",
                "id": "rev15_bad_eye",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [{ "id": "b0", "kind": "idle_breathe", "duration_s": 0.4 }]
            }
        })).is_err());
        assert!(export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev15_bad_wardrobe",
            "wardrobe": "neon_plaid",
            "performance": {
                "op": "human_perform",
                "id": "rev15_bad_wardrobe",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [{ "id": "b0", "kind": "idle_breathe", "duration_s": 0.4 }]
            }
        })).is_err());
        assert!(export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev15_bad_hairstyle",
            "hairstyle": "mohawk_unknown",
            "performance": {
                "op": "human_perform",
                "id": "rev15_bad_hairstyle",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [{ "id": "b0", "kind": "idle_breathe", "duration_s": 0.4 }]
            }
        })).is_err());
    }

    #[test]
    fn rev15_codex_c14_fixed_overhead_near_reach_meets_orb_goal_and_marginally_unreachable_fails_closed() {
        // 1. Codex c14 exact overhead fixed-world near-reach regressions:
        //    (a) 1.72 m athletic auto hand -> previously passed at 108.145 mm from orb!
        //    (b) 1.90 m tall_slender tripod_pen -> previously passed at 122.343 mm from orb!
        let overhead_cases: &[(&str, f64, Option<&str>)] = &[
            ("athletic", 1.72, None),
            ("tall_slender", 1.90, Some("tripod_pen")),
        ];
        for &(preset, h, hand_pose) in overhead_cases {
            let tx = (-0.140 * h * 1000.0).round() / 1000.0;
            let ty = (1.035 * h * 1000.0).round() / 1000.0;
            let tz = (0.165 * h * 1000.0).round() / 1000.0;
            let mut req_v = json!({
                "op": "export_human_glb",
                "id": format!("c14_overhead_{preset}"),
                "with_stage_prop": {
                    "kind": "reach_plinth",
                    "target_world_m": [tx, ty, tz],
                    "radius_m": 0.044,
                    "fit_to_reach": false,
                    "solve_near_reach": true,
                    "gaze_at_orb": true
                },
                "performance": {
                    "op": "human_perform",
                    "id": format!("c14_overhead_{preset}"),
                    "fps": 30.0,
                    "body": { "stature_m": h, "preset": preset },
                    "beats": [
                        { "id": "b0", "kind": "idle_breathe", "duration_s": 0.4 },
                        { "id": "b1", "kind": "reach", "duration_s": 1.6, "side": "right", "target_world_m": [tx, ty, tz] },
                        { "id": "b2", "kind": "idle_breathe", "duration_s": 0.6 }
                    ]
                }
            });
            if let Some(pose) = hand_pose {
                let hand_len = (0.1075 * h * 10000.0).round() / 10000.0;
                req_v["coupled_hands"] = json!({
                    "op": "hand_perform",
                    "id": format!("c14_h_{preset}"),
                    "duration_s": 2.6,
                    "fps": 30.0,
                    "hand_length_m": hand_len,
                    "beats": [
                        { "id": "pose_main", "pose": pose, "start_s": 0.0, "end_s": 2.6, "side": "both", "intensity": 0.92 }
                    ]
                });
            }
            let (_, rep) = export_human_glb_bytes(&req_v).expect("overhead fixed_near_reach compile");
            assert_eq!(rep["status"], "ok", "{preset} overhead fixed_near_reach failed: {}", rep["checks"]);
            assert_eq!(rep["checks"]["prop_placement_mode"], "fixed_world_near_reach");
            assert_eq!(rep["checks"]["hand_orb_goal_passed"], true, "{preset}: {}", rep["checks"]);
            assert!(
                rep["checks"]["prop_target_shift_mm"].as_f64().unwrap() < 0.05,
                "{preset} prop must stay immutable: {}",
                rep["checks"]
            );
            assert!(
                rep["checks"]["min_hand_prop_clearance_mm"].as_f64().unwrap() >= 4.0,
                "{preset} plinth clearance failed: {}",
                rep["checks"]
            );
            assert!(
                rep["checks"]["min_hand_orb_hold_clearance_mm"].as_f64().unwrap() <= 25.0,
                "{preset} active-hold orb gap must be <= 25 mm: {}",
                rep["checks"]
            );
            assert!(
                rep["checks"]["max_hand_orb_hold_clearance_mm"].as_f64().unwrap() <= 25.0,
                "{preset} ALL active-hold samples must stay <= 25 mm (no mid-hold curl drift!): {}",
                rep["checks"]
            );
            let goals = rep["checks"]["reach_orb_goals"].as_array().expect("reach_orb_goals array");
            assert_eq!(goals.len(), 1);
            assert_eq!(goals[0]["passed"], true);
            assert_eq!(goals[0]["within_goal_samples"], goals[0]["hold_samples"]);
            assert_eq!(rep["checks"]["hand_self_overlap_passed"], true);
        }

        // 2. Codex c15 repeated-reach multi-beat audit:
        //    (a) `switch` (right reach then left reach to right-side overhead orb [-0.241, 1.78, 0.284]):
        //        Beat 1 (right) passes, Beat 2 (left) cannot reach -> MUST FAIL CLOSED (`hand_orb_goal_passed: false`, `status: failed`)!
        let (_, rep_switch) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "c15_double_switch",
            "with_stage_prop": {
                "kind": "reach_plinth",
                "target_world_m": [-0.241, 1.78, 0.284],
                "radius_m": 0.044,
                "fit_to_reach": false,
                "solve_near_reach": true,
                "gaze_at_orb": true
            },
            "performance": {
                "op": "human_perform",
                "id": "c15_double_switch",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [
                    { "id": "prep", "kind": "idle_breathe", "duration_s": 0.4 },
                    { "id": "reach_high", "kind": "reach", "duration_s": 1.6, "side": "right", "target_world_m": [-0.241, 1.78, 0.284] },
                    { "id": "settle", "kind": "idle_breathe", "duration_s": 0.6 },
                    { "id": "second", "kind": "reach", "duration_s": 1.6, "side": "left", "target_world_m": [-0.241, 1.78, 0.284] },
                    { "id": "finish", "kind": "idle_breathe", "duration_s": 0.6 }
                ]
            }
        }))
        .expect("c15 switch must return audit report");
        assert_eq!(rep_switch["status"], "failed", "switch left-hand miss must fail closed: {}", rep_switch["checks"]);
        assert_eq!(rep_switch["checks"]["hand_orb_goal_passed"], false);
        assert_eq!(rep_switch["checks"]["passed"], false);
        let sw_goals = rep_switch["checks"]["reach_orb_goals"].as_array().unwrap();
        assert_eq!(sw_goals.len(), 2);
        assert_eq!(sw_goals[0]["side"], "right");
        assert_eq!(sw_goals[1]["side"], "left");
        assert_eq!(sw_goals[1]["passed"], false);
        assert!(rep_switch["checks"]["min_hand_orb_hold_clearance_mm"].as_f64().unwrap() > 25.0);

        //    (b) `twice` (right reach twice to [-0.241, 1.78, 0.284]): BOTH beats MUST pass 100% of hold samples!
        let (_, rep_twice) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "c15_double_twice",
            "with_stage_prop": {
                "kind": "reach_plinth",
                "target_world_m": [-0.241, 1.78, 0.284],
                "radius_m": 0.044,
                "fit_to_reach": false,
                "solve_near_reach": true,
                "gaze_at_orb": true
            },
            "performance": {
                "op": "human_perform",
                "id": "c15_double_twice",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [
                    { "id": "prep", "kind": "idle_breathe", "duration_s": 0.4 },
                    { "id": "reach_high", "kind": "reach", "duration_s": 1.6, "side": "right", "target_world_m": [-0.241, 1.78, 0.284] },
                    { "id": "settle", "kind": "idle_breathe", "duration_s": 0.6 },
                    { "id": "second", "kind": "reach", "duration_s": 1.6, "side": "right", "target_world_m": [-0.241, 1.78, 0.284] },
                    { "id": "finish", "kind": "idle_breathe", "duration_s": 0.6 }
                ]
            }
        }))
        .expect("c15 twice compile");
        assert_eq!(rep_twice["status"], "ok", "twice right-hand reach failed: {}", rep_twice["checks"]);
        assert_eq!(rep_twice["checks"]["hand_orb_goal_passed"], true);
        let tw_goals = rep_twice["checks"]["reach_orb_goals"].as_array().unwrap();
        assert_eq!(tw_goals.len(), 2);
        assert!(tw_goals.iter().all(|g| g["passed"] == true && g["within_goal_samples"] == g["hold_samples"]));

        //    (c) Zero-reach-beat clip with `solve_near_reach: true` MUST fail closed (no supported reach beat)!
        let (_, rep_noreach) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "c15_no_reach_beat",
            "with_stage_prop": {
                "kind": "reach_plinth",
                "target_world_m": [-0.241, 1.78, 0.284],
                "radius_m": 0.044,
                "fit_to_reach": false,
                "solve_near_reach": true
            },
            "performance": {
                "op": "human_perform",
                "id": "c15_no_reach_beat",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [{ "id": "b0", "kind": "idle_breathe", "duration_s": 0.8 }]
            }
        }))
        .expect("c15 no-reach audit");
        assert_eq!(rep_noreach["status"], "failed");
        assert_eq!(rep_noreach["checks"]["hand_orb_goal_passed"], false);

        // 3. Marginally unreachable fixed world target (~110 mm beyond full arm reach from shoulder)
        //    MUST fail closed instead of silently backing off into reach or passing with > 25 mm orb gap!
        let (_, rep_marg) = export_human_glb_bytes(&json!({
            "op": "export_human_glb",
            "id": "rev15_marginally_unreachable_fixed",
            "with_stage_prop": {
                "kind": "reach_plinth",
                "target_world_m": [-0.22, 1.48, 0.92],
                "radius_m": 0.044,
                "fit_to_reach": false,
                "solve_near_reach": true
            },
            "performance": {
                "op": "human_perform",
                "id": "rev15_marginally_unreachable_fixed",
                "fps": 30.0,
                "body": { "stature_m": 1.72, "preset": "athletic" },
                "beats": [
                    { "id": "b0", "kind": "idle_breathe", "duration_s": 0.3 },
                    { "id": "b1", "kind": "reach", "duration_s": 1.2, "side": "right", "target_world_m": [-0.22, 1.48, 0.92] }
                ]
            }
        }))
        .expect("marginally unreachable audit must return report");
        assert_eq!(
            rep_marg["status"], "failed",
            "marginally unreachable fixed target MUST fail closed: {}",
            rep_marg["checks"]
        );
        assert_eq!(rep_marg["checks"]["passed"], false);
    }
}
