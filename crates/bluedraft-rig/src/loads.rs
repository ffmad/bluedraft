//! Phase 6.1 Authored Pre-Cut Rigid Link Loads, Latches & Breakable Bond Failure (`op: "evaluate_loads"`).
//!
//! Strictly separates:
//! - `anchors` (fixed supports/mounts)
//! - `articulations` (slides/hinges/latches with stops & detents)
//! - `breakable_bonds` (tension/shear/torque yield thresholds on already-separate rigid pieces)
//!
//! Runs deterministic dual-step (`240 Hz` and `480 Hz`) integration + claim-specific negative controls
//! (`support_removed`, `zero_gravity`, `latch_removed`), keeps `intact_held` / `driven` / `passive_released` /
//! `overload_failed` / `deliberately_broken` states distinct, records explicit `unknowns`, and emits
//! full solver checkpoints (`solver_state`, `rng_state`, `active_bonds`, `contact_state`, `rig_digest`).

use crate::crypto::{sha256_canonical, DetRng};
use crate::types::{round_dp, round_vec3, LOAD_EVAL_SCHEMA};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Deserialize)]
struct BodySpec {
    id: String,
    kind: String, // "anchor" | "dynamic"
    #[serde(default)]
    mass_kg: Option<f64>,
    #[serde(default)]
    com_m: Option<[f64; 3]>,
    #[serde(default)]
    bounds_min: Option<[f64; 3]>,
    #[serde(default)]
    bounds_max: Option<[f64; 3]>,
    #[serde(default)]
    inertia_diag_kgm2: Option<[f64; 3]>,
    #[serde(default)]
    support_footprint_min: Option<[f64; 3]>,
    #[serde(default)]
    support_footprint_max: Option<[f64; 3]>,
    #[serde(default)]
    mass_provenance: Option<String>, // "authored" | "computed_density" | "fallback"
}

#[derive(Debug, Clone, Deserialize)]
struct ArticulationSpec {
    id: String,
    kind: String, // "slide" | "hinge"
    body: String,
    parent: String,
    axis: [f64; 3],
    #[serde(default)]
    stroke_m: Option<f64>,
    #[serde(default)]
    detent_n: Option<f64>,
    #[serde(default)]
    detent_m: Option<f64>,
    #[serde(default)]
    damping_ns_m: Option<f64>,
    #[serde(default)]
    driven_effort_n: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct BreakableBondSpec {
    id: String,
    a: String,
    b: String,
    anchor_m: [f64; 3],
    #[serde(default)]
    normal: Option<[f64; 3]>,
    #[serde(default)]
    max_tension_n: Option<f64>,
    #[serde(default)]
    max_compression_n: Option<f64>,
    #[serde(default)]
    max_shear_n: Option<f64>,
    #[serde(default)]
    max_torque_nm: Option<f64>,
    #[serde(default)]
    strength_provenance: Option<String>, // "authored" | "measured" | "fallback"
    #[serde(default)]
    deliberately_broken_at_s: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct LoadSpec {
    #[allow(dead_code)]
    id: String,
    body: String,
    at_m: [f64; 3],
    force_n: [f64; 3],
    #[serde(default)]
    torque_nm: Option<[f64; 3]>,
    #[serde(default)]
    start_s: f64,
    #[serde(default = "default_end_s")]
    end_s: f64,
    #[serde(default)]
    provenance: Option<String>,
}
fn default_end_s() -> f64 {
    100.0
}

fn default_rot_xyzw() -> [f64; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BodyState {
    pos_m: [f64; 3],
    vel_mps: [f64; 3],
    #[serde(default = "default_rot_xyzw")]
    rot_xyzw: [f64; 4],
    #[serde(default)]
    ang_vel_radps: [f64; 3],
    disp_m: f64,
    #[serde(default)]
    max_tilt_deg: f64,
    #[serde(default)]
    tip_margin_m: Option<f64>,
    #[serde(default)]
    tipped: bool,
    grounded: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SolverCheckpoint {
    step: usize,
    time_s: f64,
    dt_s: f64,
    rng_state: u64,
    rig_digest: String,
    #[serde(default)]
    bond_digest: String,
    active_bonds: Vec<String>,
    body_states: BTreeMap<String, BodyState>,
    contact_state: BTreeMap<String, bool>,
    #[serde(default)]
    bond_states: BTreeMap<String, String>,
    #[serde(default)]
    bond_release_t: BTreeMap<String, Option<f64>>,
    #[serde(default)]
    bond_peak_tens: BTreeMap<String, f64>,
    #[serde(default)]
    bond_peak_comp: BTreeMap<String, f64>,
    #[serde(default)]
    bond_peak_shear: BTreeMap<String, f64>,
    #[serde(default)]
    bond_peak_torque: BTreeMap<String, f64>,
    #[serde(default)]
    bond_peak_util: BTreeMap<String, f64>,
    #[serde(default)]
    bond_unmeasured_comp: BTreeMap<String, bool>,
    #[serde(default)]
    latch_released: BTreeMap<String, bool>,
    #[serde(default)]
    latch_release_t: BTreeMap<String, Option<f64>>,
    #[serde(default)]
    latch_max_stroke: BTreeMap<String, f64>,
    #[serde(default)]
    first_failed_bond: Option<String>,
    #[serde(default)]
    first_release_time_s: Option<f64>,
    #[serde(default)]
    max_disp_m: f64,
    #[serde(default)]
    prev_energy_j: f64,
    #[serde(default)]
    max_energy_residual_j: f64,
}

#[derive(Debug, Clone)]
struct SimRun {
    max_disp_m: f64,
    max_tilt_deg: f64,
    final_disp_by_body: BTreeMap<String, f64>,
    body_reports: Vec<Value>,
    bond_reports: Vec<Value>,
    latch_reports: Vec<Value>,
    first_failed_bond: Option<String>,
    first_release_time_s: Option<f64>,
    overall_state: String,
    max_energy_residual_j: f64,
    unmeasured_compression_bonds: Vec<String>,
    unmeasured_shear_bonds: Vec<String>,
    unmeasured_torque_bonds: Vec<String>,
    checkpoint: SolverCheckpoint,
}

#[allow(clippy::too_many_arguments)]
fn simulate_loads(
    bodies: &[BodySpec],
    artics: &[ArticulationSpec],
    bonds: &[BreakableBondSpec],
    bond_normals: &[DVec3],
    loads: &[LoadSpec],
    gravity: DVec3,
    support_plane_y_m: f64,
    allow_freestanding_tip: bool,
    duration_s: f64,
    dt_s: f64,
    rig_digest: &str,
    bond_digest: &str,
    seed: u64,
    support_removed: bool,
    latch_removed: bool,
    bond_strength_scale: f64,
    resume: Option<&SolverCheckpoint>,
) -> SimRun {
    let mut rng = DetRng::new(resume.map_or(seed, |c| c.rng_state));

    let mut pos: BTreeMap<String, DVec3> = BTreeMap::new();
    let mut rest_pos: BTreeMap<String, DVec3> = BTreeMap::new();
    let mut vel: BTreeMap<String, DVec3> = BTreeMap::new();
    let mut rot: BTreeMap<String, DQuat> = BTreeMap::new();
    let mut ang_vel: BTreeMap<String, DVec3> = BTreeMap::new();
    let mut inertia_diag: BTreeMap<String, DVec3> = BTreeMap::new();
    let mut max_tilt_by_body: BTreeMap<String, f64> = BTreeMap::new();
    let mut min_tip_margin_by_body: BTreeMap<String, Option<f64>> = BTreeMap::new();
    let mut tipped_by_body: BTreeMap<String, bool> = BTreeMap::new();
    let mut mass_by_id: BTreeMap<String, f64> = BTreeMap::new();
    let mut is_anchor: BTreeMap<String, bool> = BTreeMap::new();

    for b in bodies {
        let p0 = b.com_m.map(DVec3::from_array).unwrap_or_else(|| {
            if let (Some(lo), Some(hi)) = (b.bounds_min, b.bounds_max) {
                0.5 * (DVec3::from_array(lo) + DVec3::from_array(hi))
            } else {
                DVec3::ZERO
            }
        });
        let m = b.mass_kg.unwrap_or(1.0).max(1e-4);
        let idia = b.inertia_diag_kgm2.map(DVec3::from_array).unwrap_or_else(|| {
            if let (Some(lo), Some(hi)) = (b.bounds_min, b.bounds_max) {
                let s = (DVec3::from_array(hi) - DVec3::from_array(lo)).abs();
                DVec3::new(
                    (m / 12.0) * (s.y * s.y + s.z * s.z),
                    (m / 12.0) * (s.x * s.x + s.z * s.z),
                    (m / 12.0) * (s.x * s.x + s.y * s.y),
                )
            } else {
                DVec3::splat(0.02 * m)
            }
        });
        let idia = DVec3::new(
            idia.x.max(1e-4 * m),
            idia.y.max(1e-4 * m),
            idia.z.max(1e-4 * m),
        );
        rest_pos.insert(b.id.clone(), p0);
        let st = resume.and_then(|c| c.body_states.get(&b.id));
        pos.insert(b.id.clone(), st.map_or(p0, |s| DVec3::from_array(s.pos_m)));
        vel.insert(b.id.clone(), st.map_or(DVec3::ZERO, |s| DVec3::from_array(s.vel_mps)));
        rot.insert(
            b.id.clone(),
            st.map_or(DQuat::IDENTITY, |s| DQuat::from_array(s.rot_xyzw).normalize()),
        );
        ang_vel.insert(b.id.clone(), st.map_or(DVec3::ZERO, |s| DVec3::from_array(s.ang_vel_radps)));
        inertia_diag.insert(b.id.clone(), idia);
        max_tilt_by_body.insert(b.id.clone(), st.map_or(0.0, |s| s.max_tilt_deg));
        min_tip_margin_by_body.insert(b.id.clone(), st.and_then(|s| s.tip_margin_m));
        tipped_by_body.insert(b.id.clone(), st.is_some_and(|s| s.tipped));
        mass_by_id.insert(b.id.clone(), m);
        is_anchor.insert(b.id.clone(), b.kind == "anchor" && !support_removed);
    }

    let mut bond_intact: Vec<bool> = bonds
        .iter()
        .map(|bd| resume.map_or(true, |c| c.active_bonds.contains(&bd.id)))
        .collect();
    let mut bond_state: Vec<String> = bonds
        .iter()
        .map(|bd| {
            resume
                .and_then(|c| c.bond_states.get(&bd.id).cloned())
                .unwrap_or_else(|| "intact_held".to_string())
        })
        .collect();
    let mut bond_peak_tens: Vec<f64> = bonds
        .iter()
        .map(|bd| resume.and_then(|c| c.bond_peak_tens.get(&bd.id).copied()).unwrap_or(0.0))
        .collect();
    let mut bond_peak_comp: Vec<f64> = bonds
        .iter()
        .map(|bd| resume.and_then(|c| c.bond_peak_comp.get(&bd.id).copied()).unwrap_or(0.0))
        .collect();
    let mut bond_peak_shear: Vec<f64> = bonds
        .iter()
        .map(|bd| resume.and_then(|c| c.bond_peak_shear.get(&bd.id).copied()).unwrap_or(0.0))
        .collect();
    let mut bond_peak_torque: Vec<f64> = bonds
        .iter()
        .map(|bd| resume.and_then(|c| c.bond_peak_torque.get(&bd.id).copied()).unwrap_or(0.0))
        .collect();
    let mut bond_peak_bending: Vec<f64> = vec![0.0; bonds.len()];
    let mut bond_peak_torsion: Vec<f64> = vec![0.0; bonds.len()];
    let mut bond_peak_ecc: Vec<f64> = vec![0.0; bonds.len()];
    let mut bond_dom_mode: Vec<String> = vec!["none".to_string(); bonds.len()];
    let mut bond_peak_util: Vec<f64> = bonds
        .iter()
        .map(|bd| resume.and_then(|c| c.bond_peak_util.get(&bd.id).copied()).unwrap_or(0.0))
        .collect();
    let mut bond_unmeasured_comp: Vec<bool> = bonds
        .iter()
        .map(|bd| resume.and_then(|c| c.bond_unmeasured_comp.get(&bd.id).copied()).unwrap_or(false))
        .collect();
    let mut bond_unmeasured_shear: Vec<bool> = vec![false; bonds.len()];
    let mut bond_unmeasured_torque: Vec<bool> = vec![false; bonds.len()];
    let mut bond_release_t: Vec<Option<f64>> = bonds
        .iter()
        .map(|bd| resume.and_then(|c| c.bond_release_t.get(&bd.id).copied()).unwrap_or(None))
        .collect();

    let mut latch_released: Vec<bool> = artics
        .iter()
        .map(|a| {
            if latch_removed {
                true
            } else {
                resume.and_then(|c| c.latch_released.get(&a.id).copied()).unwrap_or(false)
            }
        })
        .collect();
    let mut latch_release_t: Vec<Option<f64>> = artics
        .iter()
        .map(|a| resume.and_then(|c| c.latch_release_t.get(&a.id).copied()).unwrap_or(None))
        .collect();
    let mut latch_max_stroke: Vec<f64> = artics
        .iter()
        .map(|a| resume.and_then(|c| c.latch_max_stroke.get(&a.id).copied()).unwrap_or(0.0))
        .collect();

    let start_step = resume.map_or(0, |c| c.step);
    let total_steps = ((duration_s / dt_s).round() as usize).max(1);
    let mut first_failed_bond: Option<String> = resume.and_then(|c| c.first_failed_bond.clone());
    let mut first_release_time_s: Option<f64> = resume.and_then(|c| c.first_release_time_s);
    let mut max_disp_m = resume.map_or(0.0f64, |c| c.max_disp_m);
    let mut max_energy_res = resume.map_or(0.0f64, |c| c.max_energy_residual_j);
    let mut prev_energy = resume.map_or(0.0f64, |c| c.prev_energy_j);

    for step in start_step..total_steps {
        let _ = rng.next_u64();
        let t = (step as f64) * dt_s;

        // 1. Compute external force & torque on each dynamic body at time t
        let mut ext_force: BTreeMap<String, DVec3> = BTreeMap::new();
        let mut ext_torque: BTreeMap<String, DVec3> = BTreeMap::new();
        for b in bodies {
            let m = mass_by_id[&b.id];
            let f_grav = if is_anchor[&b.id] { DVec3::ZERO } else { gravity * m };
            ext_force.insert(b.id.clone(), f_grav);
            ext_torque.insert(b.id.clone(), DVec3::ZERO);
        }
        for ld in loads {
            if t >= ld.start_s && t <= ld.end_s {
                if let Some(f_acc) = ext_force.get_mut(&ld.body) {
                    let f = DVec3::from_array(ld.force_n);
                    *f_acc += f;
                    if let Some(&com) = pos.get(&ld.body) {
                        let r = DVec3::from_array(ld.at_m) - com;
                        *ext_torque.get_mut(&ld.body).unwrap() += r.cross(f);
                    }
                    if let Some(tq) = ld.torque_nm {
                        *ext_torque.get_mut(&ld.body).unwrap() += DVec3::from_array(tq);
                    }
                }
            }
        }

        // 2. Evaluate breakable bonds (internal force + lever-arm moment equilibrium on intact clusters!)
        let mut held_by_bond: BTreeSet<String> = BTreeSet::new();
        for (bi, bd) in bonds.iter().enumerate() {
            if !bond_intact[bi] {
                continue;
            }
            // Deliberately broken cinematic release is tracked SEPARATELY from overload failure!
            if let Some(bt) = bd.deliberately_broken_at_s {
                if t >= bt {
                    bond_intact[bi] = false;
                    bond_state[bi] = "deliberately_broken".to_string();
                    bond_release_t[bi] = Some(t);
                    if first_failed_bond.is_none() {
                        first_failed_bond = Some(bd.id.clone());
                        first_release_time_s = Some(t);
                    }
                    continue;
                }
            }

            let a_anc = is_anchor.get(&bd.a).copied().unwrap_or(false);
            let b_anc = is_anchor.get(&bd.b).copied().unwrap_or(false);
            let (dyn_id, anchor_exists) = if a_anc && !b_anc {
                (&bd.b, true)
            } else if b_anc && !a_anc {
                (&bd.a, true)
            } else {
                (&bd.b, false)
            };

            let f_dyn = ext_force.get(dyn_id).copied().unwrap_or(DVec3::ZERO);
            let tq_dyn = ext_torque.get(dyn_id).copied().unwrap_or(DVec3::ZERO);
            let com_dyn = pos.get(dyn_id).copied().unwrap_or(DVec3::ZERO);
            let anchor_p = DVec3::from_array(bd.anchor_m);
            let r_lever = com_dyn - anchor_p;
            let total_moment = tq_dyn + r_lever.cross(f_dyn);

            // Explicit anchor -> free normal orientation!
            // Positive normal component pulls free body away from anchor (TENSION).
            // Negative normal component pushes free body into anchor (COMPRESSION — excluded from max_tension_n!).
            let n_dir = bond_normals[bi];
            let f_normal = f_dyn.dot(n_dir);
            let tension = f_normal.max(0.0);
            let compression = (-f_normal).max(0.0);
            let shear = (f_dyn - n_dir * f_normal).length();
            let torque_mag = total_moment.length();
            let torsion = total_moment.dot(n_dir).abs();
            let bending = (total_moment - n_dir * total_moment.dot(n_dir)).length();

            // Measure true coordinate-free moment lever arm (eccentricity = |r x F| / |F|) about bond anchor!
            let f_dyn_mag = f_dyn.length();
            let mut max_ecc = if f_dyn_mag > 1e-9 {
                total_moment.length() / f_dyn_mag
            } else {
                0.0
            };
            for ld in loads {
                if ld.body == *dyn_id && t >= ld.start_s && t <= ld.end_s {
                    let rl = DVec3::from_array(ld.at_m) - anchor_p;
                    let lf = DVec3::from_array(ld.force_n);
                    let lfm = lf.length();
                    if lfm > 1e-9 {
                        let ecc = rl.cross(lf).length() / lfm;
                        max_ecc = max_ecc.max(ecc);
                    }
                }
            }

            bond_peak_tens[bi] = bond_peak_tens[bi].max(tension);
            bond_peak_comp[bi] = bond_peak_comp[bi].max(compression);
            bond_peak_shear[bi] = bond_peak_shear[bi].max(shear);
            bond_peak_torque[bi] = bond_peak_torque[bi].max(torque_mag);
            bond_peak_bending[bi] = bond_peak_bending[bi].max(bending);
            bond_peak_torsion[bi] = bond_peak_torsion[bi].max(torsion);
            bond_peak_ecc[bi] = bond_peak_ecc[bi].max(max_ecc);

            if compression > 1e-6 && bd.max_compression_n.is_none() {
                bond_unmeasured_comp[bi] = true;
            }
            if shear > 1e-3 && bd.max_shear_n.is_none() {
                bond_unmeasured_shear[bi] = true;
            }
            if torque_mag > 1e-3 && bd.max_torque_nm.is_none() {
                bond_unmeasured_torque[bi] = true;
            }

            let scale = bond_strength_scale.max(1e-6);
            let u_t = bd.max_tension_n.filter(|&v| v > 0.0).map_or(0.0, |v| tension / (v * scale));
            let u_c = bd.max_compression_n.filter(|&v| v > 0.0).map_or(0.0, |v| compression / (v * scale));
            let u_s = bd.max_shear_n.filter(|&v| v > 0.0).map_or(0.0, |v| shear / (v * scale));
            let u_m = bd.max_torque_nm.filter(|&v| v > 0.0).map_or(0.0, |v| torque_mag / (v * scale));
            let util = (u_t * u_t + u_c * u_c + u_s * u_s + u_m * u_m)
                .sqrt()
                .max(u_t.max(u_c).max(u_s).max(u_m));
            bond_peak_util[bi] = bond_peak_util[bi].max(util);

            if util > 1.0 {
                bond_intact[bi] = false;
                bond_state[bi] = "overload_failed".to_string();
                bond_release_t[bi] = Some(t);
                let max_single = u_t.max(u_c).max(u_s).max(u_m);
                let dom = if max_single <= 1.0 {
                    "combined"
                } else if u_m >= u_t && u_m >= u_c && u_m >= u_s {
                    "torque"
                } else if u_s >= u_t && u_s >= u_c {
                    "shear"
                } else if u_c >= u_t {
                    "compression"
                } else {
                    "tension"
                };
                bond_dom_mode[bi] = dom.to_string();
                if first_failed_bond.is_none() {
                    first_failed_bond = Some(bd.id.clone());
                    first_release_time_s = Some(t);
                }
            } else if anchor_exists {
                // Intact rigid cluster: zero sag before yield (Physika equilibrium rule!)
                held_by_bond.insert(dyn_id.clone());
            }
        }

        // 3. Evaluate articulations (slides / latches / detents)
        let mut constrained_by_artic: BTreeSet<String> = BTreeSet::new();
        for (ai, art) in artics.iter().enumerate() {
            if is_anchor.get(&art.body).copied().unwrap_or(false) {
                continue;
            }
            if held_by_bond.contains(&art.body) {
                continue;
            }
            let parent_fixed = is_anchor.get(&art.parent).copied().unwrap_or(false);
            if !parent_fixed {
                continue;
            }
            constrained_by_artic.insert(art.body.clone());
            let ax = DVec3::from_array(art.axis).normalize_or_zero();
            let f_ext = ext_force.get(&art.body).copied().unwrap_or(DVec3::ZERO);
            let f_along = f_ext.dot(ax) + art.driven_effort_n.unwrap_or(0.0);
            let detent = if latch_removed { 0.0 } else { art.detent_n.unwrap_or(0.0) };
            let damp = art.damping_ns_m.unwrap_or(12.0);
            let stroke_max = art.stroke_m.unwrap_or(0.2).max(1e-4);

            let p_cur = pos[&art.body];
            let p_0 = rest_pos[&art.body];
            let mut s = (p_cur - p_0).dot(ax);
            let mut v_s = vel[&art.body].dot(ax);

            if !latch_released[ai] && s < art.detent_m.unwrap_or(0.004) {
                if f_along.abs() > detent {
                    latch_released[ai] = true;
                    latch_release_t[ai] = Some(t);
                } else {
                    v_s = 0.0;
                    vel.insert(art.body.clone(), DVec3::ZERO);
                    continue;
                }
            }
            let m = mass_by_id[&art.body];
            let f_net = f_along - damp * v_s;
            v_s += (f_net / m) * dt_s;
            s += v_s * dt_s;
            if s < 0.0 {
                s = 0.0;
                if v_s < 0.0 { v_s = 0.0; }
            } else if s > stroke_max {
                s = stroke_max;
                if v_s > 0.0 { v_s = 0.0; }
            }
            latch_max_stroke[ai] = latch_max_stroke[ai].max(s);
            pos.insert(art.body.clone(), p_0 + ax * s);
            vel.insert(art.body.clone(), ax * v_s);
        }

        // 4. Advance unconstrained dynamic bodies (free fall / eccentric release / freestanding tip-over!)
        let mut total_energy = 0.0f64;
        for b in bodies {
            if is_anchor[&b.id] {
                continue;
            }
            let m = mass_by_id[&b.id];
            let idia = inertia_diag[&b.id];
            if held_by_bond.contains(&b.id) {
                vel.insert(b.id.clone(), DVec3::ZERO);
                ang_vel.insert(b.id.clone(), DVec3::ZERO);
                continue;
            }
            if !constrained_by_artic.contains(&b.id) {
                let f = ext_force[&b.id];
                let tau = ext_torque[&b.id];
                let half_ext = b
                    .bounds_min
                    .zip(b.bounds_max)
                    .map(|(lo, hi)| 0.5 * (DVec3::from_array(hi) - DVec3::from_array(lo)).abs())
                    .unwrap_or(DVec3::splat(0.05));
                let has_footprint = b.support_footprint_min.is_some() && b.support_footprint_max.is_some();
                let fp_pair = if let (Some(fmin), Some(fmax)) = (b.support_footprint_min, b.support_footprint_max) {
                    Some((DVec3::from_array(fmin), DVec3::from_array(fmax)))
                } else if allow_freestanding_tip {
                    b.bounds_min
                        .zip(b.bounds_max)
                        .map(|(lo, hi)| (DVec3::from_array(lo), DVec3::from_array(hi)))
                } else {
                    None
                };

                let p_cur = pos[&b.id];
                let q_cur = rot[&b.id];
                let on_support_plane = !support_removed
                    && (p_cur.y - half_ext.y) <= support_plane_y_m + 0.05
                    && (has_footprint || allow_freestanding_tip);

                if on_support_plane && fp_pair.is_some() {
                    let (fp_min, fp_max) = fp_pair.unwrap();
                    let c_fp = DVec3::new(
                        0.5 * (fp_min.x + fp_max.x),
                        support_plane_y_m,
                        0.5 * (fp_min.z + fp_max.z),
                    );
                    let f_down = (-f.y).max(0.0);
                    let m_fp = tau + (p_cur - c_fp).cross(f);
                    let tip_margin = if f_down > 1e-5 {
                        // Right-hand rule: M_x = +dz * f_down, M_z = -dx * f_down
                        let cop_x = c_fp.x - m_fp.z / f_down;
                        let cop_z = c_fp.z + m_fp.x / f_down;
                        let mx = (cop_x - fp_min.x).min(fp_max.x - cop_x);
                        let mz = (cop_z - fp_min.z).min(fp_max.z - cop_z);
                        mx.min(mz)
                    } else {
                        -1.0
                    };
                    let prev_m = min_tip_margin_by_body[&b.id];
                    min_tip_margin_by_body.insert(
                        b.id.clone(),
                        Some(prev_m.map_or(tip_margin, |cur| cur.min(tip_margin))),
                    );

                    let f_horiz = DVec3::new(f.x, 0.0, f.z);
                    if !tipped_by_body[&b.id]
                        && tip_margin >= 0.0
                        && f_down > 1e-5
                        && f_horiz.length() <= 0.65 * f_down
                    {
                        // Supported stably inside footprint polygon: zero sag/drift!
                        vel.insert(b.id.clone(), DVec3::ZERO);
                        ang_vel.insert(b.id.clone(), DVec3::ZERO);
                    } else if f_down <= 1e-5 {
                        // Lift-off (e.g. zero_gravity with upward/lateral load)!
                        let mut v = vel[&b.id] + (f / m) * dt_s;
                        let mut p = p_cur + v * dt_s;
                        let mut w = ang_vel[&b.id]
                            + DVec3::new(tau.x / idia.x, tau.y / idia.y, tau.z / idia.z) * dt_s;
                        w *= (-0.4 * dt_s).exp();
                        let q_next = (DQuat::from_scaled_axis(w * dt_s) * q_cur).normalize();
                        if p.y - half_ext.y < support_plane_y_m {
                            p.y = support_plane_y_m + half_ext.y;
                            if v.y < 0.0 {
                                v.y = 0.0;
                            }
                        }
                        pos.insert(b.id.clone(), p);
                        vel.insert(b.id.clone(), v);
                        rot.insert(b.id.clone(), q_next);
                        ang_vel.insert(b.id.clone(), w);
                    } else {
                        // Smooth ODE tip-over about nearest support footprint edge!
                        let cop_x = c_fp.x - m_fp.z / f_down;
                        let cop_z = c_fp.z + m_fp.x / f_down;
                        let pivot_x = cop_x.clamp(fp_min.x, fp_max.x);
                        let pivot_z = cop_z.clamp(fp_min.z, fp_max.z);
                        let pivot = DVec3::new(pivot_x, support_plane_y_m, pivot_z);
                        let r_p = p_cur - pivot;
                        let m_edge = tau + r_p.cross(f);
                        let r2 = r_p.length_squared();
                        let i_edge = DVec3::new(idia.x + m * r2, idia.y + m * r2, idia.z + m * r2);
                        let mut w = ang_vel[&b.id]
                            + DVec3::new(m_edge.x / i_edge.x, 0.0, m_edge.z / i_edge.z) * dt_s;
                        w *= (-0.25 * dt_s).exp();
                        let dq = DQuat::from_scaled_axis(w * dt_s);
                        let q_next = (dq * q_cur).normalize();
                        let mut p_next = pivot + dq * r_p;
                        let min_side_h = half_ext.x.min(half_ext.z).max(0.02);
                        if p_next.y < support_plane_y_m + min_side_h {
                            p_next.y = support_plane_y_m + min_side_h;
                            w *= (-12.0 * dt_s).exp();
                        }
                        let v_next = w.cross(p_next - pivot);
                        pos.insert(b.id.clone(), p_next);
                        vel.insert(b.id.clone(), v_next);
                        rot.insert(b.id.clone(), q_next);
                        ang_vel.insert(b.id.clone(), w);
                    }
                } else {
                    // Free 6-DoF rigid fall / post-bond-release tumble (2nd-order Velocity-Verlet + dt-invariant damping!)
                    let lin_acc = f / m;
                    let v_prev = vel[&b.id];
                    let mut p = p_cur + v_prev * dt_s + 0.5 * lin_acc * dt_s * dt_s;
                    let mut v = v_prev + lin_acc * dt_s;
                    let ang_acc = DVec3::new(tau.x / idia.x, tau.y / idia.y, tau.z / idia.z);
                    let w_prev = ang_vel[&b.id];
                    let dtheta = (w_prev * dt_s + 0.5 * ang_acc * dt_s * dt_s).clamp_length_max(40.0 * dt_s);
                    let mut w = (w_prev + ang_acc * dt_s).clamp_length_max(40.0) * (-0.20 * dt_s).exp();
                    let mut q_next = (DQuat::from_scaled_axis(dtheta) * q_cur).normalize();
                    if !support_removed {
                        let eff_half_of = |q: DQuat| -> f64 {
                            let ax_x = q * DVec3::X;
                            let ax_y = q * DVec3::Y;
                            let ax_z = q * DVec3::Z;
                            half_ext.x * ax_x.y.abs()
                                + half_ext.y * ax_y.y.abs()
                                + half_ext.z * ax_z.y.abs()
                        };
                        let h_prev = eff_half_of(q_cur);
                        let h_next = eff_half_of(q_next);
                        let gap_prev = (p_cur.y - h_prev) - support_plane_y_m;
                        let gap_next = (p.y - h_next) - support_plane_y_m;
                        if gap_next < 0.0 {
                            if gap_prev <= 1e-6 {
                                // Already resting inelastically on the floor: hold orientation and arrest vertical fall
                                q_next = q_cur;
                                p.y = support_plane_y_m + h_prev;
                            } else {
                                // Exact sub-step impact interpolation so 240 Hz and 480 Hz arrest at the same impact pose!
                                let frac = (gap_prev / (gap_prev - gap_next).max(1e-12)).clamp(0.0, 1.0);
                                q_next = q_cur.slerp(q_next, frac).normalize();
                                let h_hit = eff_half_of(q_next);
                                p.x = p_cur.x + (p.x - p_cur.x) * frac;
                                p.z = p_cur.z + (p.z - p_cur.z) * frac;
                                p.y = support_plane_y_m + h_hit;
                            }
                            if v.y < 0.0 {
                                v.y = 0.0;
                            }
                            let damp_lin = (-12.0 * dt_s).exp();
                            v.x *= damp_lin;
                            v.z *= damp_lin;
                            w = DVec3::ZERO;
                        }
                    }
                    pos.insert(b.id.clone(), p);
                    vel.insert(b.id.clone(), v);
                    rot.insert(b.id.clone(), q_next);
                    ang_vel.insert(b.id.clone(), w);
                }

                let up_cur = rot[&b.id] * DVec3::Y;
                let tilt_deg = up_cur.y.clamp(-1.0, 1.0).acos().to_degrees();
                let prev_tilt = max_tilt_by_body[&b.id];
                let new_tilt = prev_tilt.max(tilt_deg);
                max_tilt_by_body.insert(b.id.clone(), new_tilt);
                if new_tilt >= 5.0 && !support_removed {
                    tipped_by_body.insert(b.id.clone(), true);
                }
            }
            let d = (pos[&b.id] - rest_pos[&b.id]).length();
            max_disp_m = max_disp_m.max(d);
            let ke_lin = 0.5 * m * vel[&b.id].length_squared();
            let w_b = ang_vel[&b.id];
            let ke_rot = 0.5 * (idia.x * w_b.x * w_b.x + idia.y * w_b.y * w_b.y + idia.z * w_b.z * w_b.z);
            let pe = -m * gravity.dot(pos[&b.id] - rest_pos[&b.id]);
            total_energy += ke_lin + ke_rot + pe;
        }
        if step > 0 {
            let de = (total_energy - prev_energy).abs();
            // Bound drift measurement for non-driven passive steps
            if de.is_finite() {
                max_energy_res = max_energy_res.max(de * dt_s);
            }
        }
        prev_energy = total_energy;
    }

    let mut final_disp = BTreeMap::new();
    let mut body_states = BTreeMap::new();
    let mut contact_state = BTreeMap::new();
    let mut body_reports = Vec::with_capacity(bodies.len());
    let mut max_tilt_deg = 0.0f64;
    for b in bodies {
        let p = pos[&b.id];
        let q = rot[&b.id].normalize();
        let d = (p - rest_pos[&b.id]).length();
        let mt = max_tilt_by_body[&b.id];
        let tm = min_tip_margin_by_body[&b.id];
        let tipped = tipped_by_body[&b.id];
        max_tilt_deg = max_tilt_deg.max(mt);
        final_disp.insert(b.id.clone(), round_dp(d, 6));
        let grounded = is_anchor[&b.id] || (!support_removed && p.y <= support_plane_y_m + 0.12);
        contact_state.insert(b.id.clone(), grounded);
        let q_arr = [
            round_dp(q.x, 6),
            round_dp(q.y, 6),
            round_dp(q.z, 6),
            round_dp(q.w, 6),
        ];
        body_states.insert(
            b.id.clone(),
            BodyState {
                pos_m: p.to_array(),
                vel_mps: vel[&b.id].to_array(),
                rot_xyzw: q_arr,
                ang_vel_radps: ang_vel[&b.id].to_array(),
                disp_m: round_dp(d, 6),
                max_tilt_deg: round_dp(mt, 4),
                tip_margin_m: tm.map(|x| round_dp(x, 6)),
                tipped,
                grounded,
            },
        );
        body_reports.push(json!({
            "id": b.id,
            "final_disp_m": round_dp(d, 6),
            "max_tilt_deg": round_dp(mt, 4),
            "tip_margin_m": tm.map(|x| round_dp(x, 6)),
            "tipped": tipped,
            "rot_xyzw": q_arr,
        }));
    }

    let bond_reports: Vec<Value> = bonds
        .iter()
        .enumerate()
        .map(|(i, bd)| {
            json!({
                "id": bd.id,
                "a": bd.a,
                "b": bd.b,
                "state": bond_state[i],
                "failed": !bond_intact[i],
                "normal_anchor_to_free": round_vec3(bond_normals[i], 6),
                "release_time_s": bond_release_t[i].map(|t| round_dp(t, 5)),
                "peak_tension_n": round_dp(bond_peak_tens[i], 3),
                "peak_compression_n": round_dp(bond_peak_comp[i], 3),
                "peak_shear_n": round_dp(bond_peak_shear[i], 3),
                "peak_torque_nm": round_dp(bond_peak_torque[i], 3),
                "peak_bending_nm": round_dp(bond_peak_bending[i], 3),
                "peak_torsion_nm": round_dp(bond_peak_torsion[i], 3),
                "peak_eccentricity_m": round_dp(bond_peak_ecc[i], 5),
                "dominant_failure_mode": bond_dom_mode[i],
                "peak_utilization": round_dp(bond_peak_util[i], 4),
            })
        })
        .collect();

    let latch_reports: Vec<Value> = artics
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let state = if a.driven_effort_n.unwrap_or(0.0).abs() > 1e-6 && latch_released[i] {
                "driven"
            } else if latch_released[i] {
                "passive_released"
            } else {
                "intact_held"
            };
            json!({
                "id": a.id,
                "kind": a.kind,
                "body": a.body,
                "state": state,
                "released": latch_released[i],
                "release_time_s": latch_release_t[i].map(|t| round_dp(t, 5)),
                "max_stroke_m": round_dp(latch_max_stroke[i], 5),
            })
        })
        .collect();

    let overall_state = if bond_state.iter().any(|s| s == "deliberately_broken") {
        "deliberately_broken"
    } else if bond_state.iter().any(|s| s == "overload_failed") {
        "overload_failed"
    } else if tipped_by_body.values().any(|&tp| tp) {
        "tipped_over"
    } else if latch_released.iter().any(|&r| r) {
        if artics.iter().any(|a| a.driven_effort_n.unwrap_or(0.0).abs() > 1e-6) {
            "driven"
        } else {
            "passive_released"
        }
    } else {
        "intact_held"
    }
    .to_string();

    let active_bonds: Vec<String> = bonds
        .iter()
        .enumerate()
        .filter(|&(i, _)| bond_intact[i])
        .map(|(_, bd)| bd.id.clone())
        .collect();
    let bond_states_map: BTreeMap<String, String> = bonds
        .iter()
        .enumerate()
        .map(|(i, bd)| (bd.id.clone(), bond_state[i].clone()))
        .collect();
    let bond_release_t_map: BTreeMap<String, Option<f64>> = bonds
        .iter()
        .enumerate()
        .map(|(i, bd)| (bd.id.clone(), bond_release_t[i]))
        .collect();
    let bond_peak_tens_map: BTreeMap<String, f64> = bonds
        .iter()
        .enumerate()
        .map(|(i, bd)| (bd.id.clone(), bond_peak_tens[i]))
        .collect();
    let bond_peak_comp_map: BTreeMap<String, f64> = bonds
        .iter()
        .enumerate()
        .map(|(i, bd)| (bd.id.clone(), bond_peak_comp[i]))
        .collect();
    let bond_peak_shear_map: BTreeMap<String, f64> = bonds
        .iter()
        .enumerate()
        .map(|(i, bd)| (bd.id.clone(), bond_peak_shear[i]))
        .collect();
    let bond_peak_torque_map: BTreeMap<String, f64> = bonds
        .iter()
        .enumerate()
        .map(|(i, bd)| (bd.id.clone(), bond_peak_torque[i]))
        .collect();
    let bond_peak_util_map: BTreeMap<String, f64> = bonds
        .iter()
        .enumerate()
        .map(|(i, bd)| (bd.id.clone(), bond_peak_util[i]))
        .collect();
    let bond_unmeasured_comp_map: BTreeMap<String, bool> = bonds
        .iter()
        .enumerate()
        .map(|(i, bd)| (bd.id.clone(), bond_unmeasured_comp[i]))
        .collect();
    let unmeasured_compression_bonds: Vec<String> = bonds
        .iter()
        .enumerate()
        .filter(|&(i, _)| bond_unmeasured_comp[i])
        .map(|(_, bd)| bd.id.clone())
        .collect();
    let unmeasured_shear_bonds: Vec<String> = bonds
        .iter()
        .enumerate()
        .filter(|&(i, _)| bond_unmeasured_shear[i])
        .map(|(_, bd)| bd.id.clone())
        .collect();
    let unmeasured_torque_bonds: Vec<String> = bonds
        .iter()
        .enumerate()
        .filter(|&(i, _)| bond_unmeasured_torque[i])
        .map(|(_, bd)| bd.id.clone())
        .collect();
    let latch_released_map: BTreeMap<String, bool> = artics
        .iter()
        .enumerate()
        .map(|(i, a)| (a.id.clone(), latch_released[i]))
        .collect();
    let latch_release_t_map: BTreeMap<String, Option<f64>> = artics
        .iter()
        .enumerate()
        .map(|(i, a)| (a.id.clone(), latch_release_t[i]))
        .collect();
    let latch_max_stroke_map: BTreeMap<String, f64> = artics
        .iter()
        .enumerate()
        .map(|(i, a)| (a.id.clone(), latch_max_stroke[i]))
        .collect();

    let checkpoint = SolverCheckpoint {
        step: total_steps,
        time_s: round_dp((total_steps as f64) * dt_s, 6),
        dt_s,
        rng_state: rng.0,
        rig_digest: rig_digest.to_string(),
        bond_digest: bond_digest.to_string(),
        active_bonds,
        body_states,
        contact_state,
        bond_states: bond_states_map,
        bond_release_t: bond_release_t_map,
        bond_peak_tens: bond_peak_tens_map,
        bond_peak_comp: bond_peak_comp_map,
        bond_peak_shear: bond_peak_shear_map,
        bond_peak_torque: bond_peak_torque_map,
        bond_peak_util: bond_peak_util_map,
        bond_unmeasured_comp: bond_unmeasured_comp_map,
        latch_released: latch_released_map,
        latch_release_t: latch_release_t_map,
        latch_max_stroke: latch_max_stroke_map,
        first_failed_bond: first_failed_bond.clone(),
        first_release_time_s,
        max_disp_m,
        prev_energy_j: prev_energy,
        max_energy_residual_j: max_energy_res,
    };

    SimRun {
        max_disp_m,
        max_tilt_deg,
        final_disp_by_body: final_disp,
        body_reports,
        bond_reports,
        latch_reports,
        first_failed_bond,
        first_release_time_s,
        overall_state,
        max_energy_residual_j: max_energy_res,
        unmeasured_compression_bonds,
        unmeasured_shear_bonds,
        unmeasured_torque_bonds,
        checkpoint,
    }
}

pub fn run_evaluate_loads(request: &Value) -> Result<Value, String> {
    let bodies: Vec<BodySpec> = serde_json::from_value(
        request
            .get("bodies")
            .cloned()
            .ok_or_else(|| "evaluate_loads missing 'bodies'".to_string())?,
    )
    .map_err(|e| format!("invalid bodies: {e}"))?;
    let artics: Vec<ArticulationSpec> = request
        .get("articulations")
        .map(|v| serde_json::from_value(v.clone()).map_err(|e| format!("invalid articulations: {e}")))
        .transpose()?
        .unwrap_or_default();
    let bonds: Vec<BreakableBondSpec> = request
        .get("breakable_bonds")
        .map(|v| serde_json::from_value(v.clone()).map_err(|e| format!("invalid breakable_bonds: {e}")))
        .transpose()?
        .unwrap_or_default();
    let loads: Vec<LoadSpec> = request
        .get("loads")
        .map(|v| serde_json::from_value(v.clone()).map_err(|e| format!("invalid loads: {e}")))
        .transpose()?
        .unwrap_or_default();

    let gravity = request
        .get("gravity_mps2")
        .and_then(|v| serde_json::from_value::<[f64; 3]>(v.clone()).ok())
        .map(DVec3::from_array)
        .unwrap_or(DVec3::new(0.0, -9.81, 0.0));
    if !gravity.is_finite() {
        return Err("gravity_mps2 must be finite".into());
    }
    let duration_s = request
        .get("duration_s")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 30.0)
        .ok_or_else(|| "duration_s must be finite in (0, 30]".to_string())?;
    let dt_240 = request
        .get("dt_s")
        .map(|v| {
            v.as_f64()
                .filter(|x| x.is_finite() && *x >= 1e-4 && *x <= 0.02)
                .ok_or_else(|| "dt_s must be finite in [1e-4, 0.02]".to_string())
        })
        .transpose()?
        .unwrap_or(1.0 / 240.0);
    let dt_480 = dt_240 * 0.5;
    let support_plane_y_m = request
        .get("support_plane_y_m")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    if !support_plane_y_m.is_finite() {
        return Err("support_plane_y_m must be finite".into());
    }
    let allow_freestanding_tip = request
        .get("allow_freestanding_tip")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let seed = request.get("seed").and_then(|v| v.as_u64()).unwrap_or(7);

    // --- Strict fail-closed validation of subjects, strengths, load paths & direct-bond topology ---
    if bodies.is_empty() {
        return Err("evaluate_loads requires at least one body".into());
    }
    let mut body_by_id: BTreeMap<&str, &BodySpec> = BTreeMap::new();
    let mut body_rest_com: BTreeMap<&str, DVec3> = BTreeMap::new();
    for b in &bodies {
        if b.id.trim().is_empty() {
            return Err("body id must be non-empty".into());
        }
        if body_by_id.insert(b.id.as_str(), b).is_some() {
            return Err(format!("duplicate body id '{}'", b.id));
        }
        if b.kind != "anchor" && b.kind != "dynamic" {
            return Err(format!("invalid body kind '{}' on '{}'; expected 'anchor' or 'dynamic'", b.kind, b.id));
        }
        if let Some(m) = b.mass_kg {
            if !m.is_finite() || m <= 0.0 {
                return Err(format!("invalid nonpositive mass_kg on body '{}'", b.id));
            }
        }
        if let Some(c) = b.com_m {
            if !DVec3::from_array(c).is_finite() {
                return Err(format!("non-finite com_m on body '{}'", b.id));
            }
        }
        if let Some(id_arr) = b.inertia_diag_kgm2 {
            let iv = DVec3::from_array(id_arr);
            if !iv.is_finite() || iv.x <= 0.0 || iv.y <= 0.0 || iv.z <= 0.0 {
                return Err(format!("invalid nonpositive inertia_diag_kgm2 on body '{}'", b.id));
            }
        }
        if let (Some(fmin), Some(fmax)) = (b.support_footprint_min, b.support_footprint_max) {
            let lo = DVec3::from_array(fmin);
            let hi = DVec3::from_array(fmax);
            if !lo.is_finite() || !hi.is_finite() || hi.x < lo.x || hi.z < lo.z {
                return Err(format!("invalid support_footprint on body '{}'", b.id));
            }
        }
        if let (Some(lo), Some(hi)) = (b.bounds_min, b.bounds_max) {
            if !DVec3::from_array(lo).is_finite() || !DVec3::from_array(hi).is_finite() {
                return Err(format!("non-finite bounds on body '{}'", b.id));
            }
        }
        let p0 = b.com_m.map(DVec3::from_array).unwrap_or_else(|| {
            if let (Some(lo), Some(hi)) = (b.bounds_min, b.bounds_max) {
                0.5 * (DVec3::from_array(lo) + DVec3::from_array(hi))
            } else {
                DVec3::ZERO
            }
        });
        body_rest_com.insert(b.id.as_str(), p0);
    }

    let mut bond_ids = BTreeSet::new();
    let mut bonded_dynamic_bodies = BTreeSet::new();
    let mut bond_normals: Vec<DVec3> = Vec::with_capacity(bonds.len());
    for bd in &bonds {
        if bd.id.trim().is_empty() || !bond_ids.insert(bd.id.as_str()) {
            return Err(format!("invalid or duplicate bond id '{}'", bd.id));
        }
        if bd.a == bd.b {
            return Err(format!("bond '{}' cannot connect body '{}' to itself", bd.id, bd.a));
        }
        let ba = body_by_id
            .get(bd.a.as_str())
            .ok_or_else(|| format!("bond '{}' references unknown body '{}'", bd.id, bd.a))?;
        let bb = body_by_id
            .get(bd.b.as_str())
            .ok_or_else(|| format!("bond '{}' references unknown body '{}'", bd.id, bd.b))?;
        if !DVec3::from_array(bd.anchor_m).is_finite() {
            return Err(format!("bond '{}' has non-finite anchor_m", bd.id));
        }
        for (name, opt_val) in [
            ("max_tension_n", bd.max_tension_n),
            ("max_compression_n", bd.max_compression_n),
            ("max_shear_n", bd.max_shear_n),
            ("max_torque_nm", bd.max_torque_nm),
        ] {
            if let Some(v) = opt_val {
                if !v.is_finite() || v <= 0.0 {
                    return Err(format!("bond '{}' has invalid nonpositive {name}", bd.id));
                }
            }
        }
        if let Some(bt) = bd.deliberately_broken_at_s {
            if !bt.is_finite() || bt < 0.0 {
                return Err(format!("bond '{}' has invalid deliberately_broken_at_s", bd.id));
            }
        }

        let a_anc = ba.kind == "anchor";
        let b_anc = bb.kind == "anchor";
        if a_anc && b_anc {
            return Err(format!("ambiguous_topology: bond '{}' connects two anchors", bd.id));
        }
        if !a_anc && !b_anc {
            return Err(format!(
                "unsupported_topology: bond '{}' connects two dynamic bodies ('{}', '{}'); 6.1 solver requires direct anchor->dynamic bonds",
                bd.id, bd.a, bd.b
            ));
        }
        let (anc_id, dyn_id) = if a_anc { (bd.a.as_str(), bd.b.as_str()) } else { (bd.b.as_str(), bd.a.as_str()) };
        if !bonded_dynamic_bodies.insert(dyn_id) {
            return Err(format!(
                "unsupported_topology: dynamic body '{}' has multiple breakable bonds (statically indeterminate)",
                dyn_id
            ));
        }

        // Explicitly orient normal anchor -> free!
        let anchor_p = DVec3::from_array(bd.anchor_m);
        let com_dyn = body_rest_com[dyn_id];
        let com_anc = body_rest_com[anc_id];
        let geom_a2f = if (com_dyn - anchor_p).length_squared() > 1e-8 {
            com_dyn - anchor_p
        } else {
            com_dyn - com_anc
        };
        let n_out = if let Some(n_raw_arr) = bd.normal {
            let n_raw = DVec3::from_array(n_raw_arr);
            if !n_raw.is_finite() || n_raw.length_squared() <= 1e-12 {
                return Err(format!("bond '{}' has zero or non-finite normal", bd.id));
            }
            let n_unit = n_raw.normalize();
            if geom_a2f.length_squared() > 1e-8 && n_unit.dot(geom_a2f) < -1e-6 {
                return Err(format!(
                    "invalid_bond_normal: bond '{}' normal points from free toward anchor instead of anchor->free",
                    bd.id
                ));
            }
            n_unit
        } else {
            if geom_a2f.length_squared() <= 1e-8 {
                return Err(format!(
                    "ambiguous_bond_normal: bond '{}' anchor coincides with dynamic body CoM; supply explicit anchor->free normal",
                    bd.id
                ));
            }
            geom_a2f.normalize()
        };
        bond_normals.push(n_out);
    }

    let mut artic_dynamic_bodies = BTreeSet::new();
    for art in &artics {
        if art.id.trim().is_empty() {
            return Err("articulation id must be non-empty".into());
        }
        if art.body == art.parent {
            return Err(format!("articulation '{}' cannot connect body to itself", art.id));
        }
        let bb = body_by_id
            .get(art.body.as_str())
            .ok_or_else(|| format!("articulation '{}' references unknown body '{}'", art.id, art.body))?;
        let bp = body_by_id
            .get(art.parent.as_str())
            .ok_or_else(|| format!("articulation '{}' references unknown parent '{}'", art.id, art.parent))?;
        if bp.kind != "anchor" || bb.kind != "dynamic" {
            return Err(format!(
                "unsupported_topology: articulation '{}' must connect anchor parent to dynamic body",
                art.id
            ));
        }
        if bonded_dynamic_bodies.contains(art.body.as_str()) || !artic_dynamic_bodies.insert(art.body.as_str()) {
            return Err(format!(
                "ambiguous_topology: dynamic body '{}' has overlapping bond/articulation constraints",
                art.body
            ));
        }
        let ax = DVec3::from_array(art.axis);
        if !ax.is_finite() || ax.length_squared() <= 1e-12 {
            return Err(format!("articulation '{}' has zero or non-finite axis", art.id));
        }
        if let Some(s) = art.stroke_m {
            if !s.is_finite() || s <= 0.0 {
                return Err(format!("articulation '{}' has invalid nonpositive stroke_m", art.id));
            }
        }
        if let Some(d) = art.detent_n {
            if !d.is_finite() || d < 0.0 {
                return Err(format!("articulation '{}' has invalid detent_n", art.id));
            }
        }
    }

    for ld in &loads {
        let lb = body_by_id
            .get(ld.body.as_str())
            .ok_or_else(|| format!("load references unknown body '{}'", ld.body))?;
        if lb.kind == "anchor" {
            return Err(format!("invalid_load_target: load applied directly to fixed anchor '{}'", ld.body));
        }
        if !DVec3::from_array(ld.at_m).is_finite() || !DVec3::from_array(ld.force_n).is_finite() {
            return Err(format!("load on '{}' has non-finite at_m or force_n", ld.body));
        }
        if !ld.start_s.is_finite() || !ld.end_s.is_finite() || ld.end_s < ld.start_s {
            return Err(format!("load on '{}' has invalid time window", ld.body));
        }
        if !bonded_dynamic_bodies.contains(ld.body.as_str())
            && !artic_dynamic_bodies.contains(ld.body.as_str())
            && !(allow_freestanding_tip
                || (lb.support_footprint_min.is_some() && lb.support_footprint_max.is_some()))
        {
            return Err(format!(
                "missing_load_path: loaded dynamic body '{}' has no direct breakable_bond, articulation, or support_footprint",
                ld.body
            ));
        }
    }

    let has_freestanding_support = allow_freestanding_tip
        || bodies
            .iter()
            .any(|b| b.kind == "dynamic" && b.support_footprint_min.is_some() && b.support_footprint_max.is_some());
    if bonds.is_empty() && artics.is_empty() && !has_freestanding_support {
        return Err("missing_load_path: evaluate_loads requires at least one breakable_bond, articulation, or support_footprint".into());
    }

    let rig_digest = request
        .get("rig_digest")
        .and_then(|v| v.as_str())
        .map(String::from)
        .unwrap_or_else(|| sha256_canonical(&json!({ "bodies": request["bodies"], "breakable_bonds": request["breakable_bonds"] })));
    let bond_digest = sha256_canonical(&json!({
        "breakable_bonds": request.get("breakable_bonds").cloned().unwrap_or(json!([])),
        "articulations": request.get("articulations").cloned().unwrap_or(json!([])),
    }));
    let source_digest = request
        .get("source_digest")
        .and_then(|v| v.as_str())
        .map(String::from);

    let total_steps_240 = ((duration_s / dt_240).round() as usize).max(1);
    // Optional checkpoint resume with strict stale-rig_digest, bond_digest, dt, body-set, and step guards!
    let resume_cp: Option<SolverCheckpoint> = match request.get("checkpoint") {
        Some(v) if !v.is_null() => {
            let cp: SolverCheckpoint =
                serde_json::from_value(v.clone()).map_err(|e| format!("invalid checkpoint: {e}"))?;
            if cp.rig_digest != rig_digest {
                return Err("stale checkpoint: rig_digest mismatch".into());
            }
            if !cp.bond_digest.is_empty() && cp.bond_digest != bond_digest {
                return Err("stale checkpoint: bond_digest mismatch".into());
            }
            if (cp.dt_s - dt_240).abs() > 1e-9 {
                return Err("stale checkpoint: dt_s mismatch".into());
            }
            if cp.step > total_steps_240 {
                return Err("stale checkpoint: step exceeds target duration".into());
            }
            let expected_ids: BTreeSet<&str> = body_by_id.keys().copied().collect();
            let cp_ids: BTreeSet<&str> = cp.body_states.keys().map(|s| s.as_str()).collect();
            if expected_ids != cp_ids {
                return Err("stale checkpoint: body set mismatch".into());
            }
            Some(cp)
        }
        _ => None,
    };

    // Collect explicit unknowns (missing/fallback mass, anchor geometry, or strength!)
    let mut unknowns = Vec::new();
    for b in &bodies {
        if b.mass_kg.is_none() || b.mass_provenance.as_deref() == Some("fallback") {
            unknowns.push(json!({
                "kind": "unmeasured_mass",
                "target": b.id,
                "reason": "Mass is missing or fallback; cannot certify physical load limit."
            }));
        }
        if b.com_m.is_none() && (b.bounds_min.is_none() || b.bounds_max.is_none()) {
            unknowns.push(json!({
                "kind": "missing_geometry",
                "target": b.id,
                "reason": "Missing CoM and bounds geometry."
            }));
        }
    }
    for bd in &bonds {
        if (bd.max_tension_n.is_none()
            && bd.max_compression_n.is_none()
            && bd.max_shear_n.is_none()
            && bd.max_torque_nm.is_none())
            || bd.strength_provenance.as_deref() == Some("fallback")
        {
            unknowns.push(json!({
                "kind": "unmeasured_bond_strength",
                "target": bd.id,
                "reason": "Bond strength is missing or fallback; failure verdict is uncertified."
            }));
        }
        if bd.deliberately_broken_at_s.is_some() {
            unknowns.push(json!({
                "kind": "scripted_release_not_strength_proof",
                "target": bd.id,
                "reason": "A deliberately broken release carries no evidence of physical failure strength."
            }));
        }
    }
    for ld in &loads {
        if ld.provenance.as_deref() == Some("fallback") {
            unknowns.push(json!({
                "kind": "fallback_load",
                "target": ld.body,
                "reason": "Applied load uses fallback estimate."
            }));
        }
    }

    // Run 240 Hz and 480 Hz dual-step comparison
    let run_240 = simulate_loads(
        &bodies,
        &artics,
        &bonds,
        &bond_normals,
        &loads,
        gravity,
        support_plane_y_m,
        allow_freestanding_tip,
        duration_s,
        dt_240,
        &rig_digest,
        &bond_digest,
        seed,
        false,
        false,
        1.0,
        resume_cp.as_ref(),
    );
    let run_480 = simulate_loads(
        &bodies,
        &artics,
        &bonds,
        &bond_normals,
        &loads,
        gravity,
        support_plane_y_m,
        allow_freestanding_tip,
        duration_s,
        dt_480,
        &rig_digest,
        &bond_digest,
        seed,
        false,
        false,
        1.0,
        None,
    );

    // Record explicit unknowns for unmeasured compression, shear, or bending/torque loads!
    for bid in &run_240.unmeasured_compression_bonds {
        unknowns.push(json!({
            "kind": "unmeasured_compression_capacity",
            "target": bid,
            "reason": "Bond experiences compressive normal load without declared max_compression_n; max_tension_n excludes compression."
        }));
    }
    for bid in &run_240.unmeasured_shear_bonds {
        unknowns.push(json!({
            "kind": "unmeasured_shear_capacity",
            "target": bid,
            "reason": "Bond experiences off-axis shear load without declared max_shear_n."
        }));
    }
    for bid in &run_240.unmeasured_torque_bonds {
        unknowns.push(json!({
            "kind": "unmeasured_torque_capacity",
            "target": bid,
            "reason": "Bond experiences eccentric bending/torsion torque without declared max_torque_nm."
        }));
    }

    let disp_diff_m = (run_240.max_disp_m - run_480.max_disp_m).abs();
    let tilt_diff_deg = (run_240.max_tilt_deg - run_480.max_tilt_deg).abs();
    let release_diff_s = match (run_240.first_release_time_s, run_480.first_release_time_s) {
        (Some(a), Some(b)) => Some((a - b).abs()),
        (None, None) => Some(0.0),
        _ => None,
    };
    let tilt_tol_deg = if run_240.overall_state == "overload_failed" || run_240.overall_state == "deliberately_broken" {
        15.0
    } else {
        2.5
    };
    let verdict_stable = run_240.overall_state == run_480.overall_state
        && run_240.first_failed_bond == run_480.first_failed_bond
        && disp_diff_m <= 0.005
        && tilt_diff_deg <= tilt_tol_deg
        && release_diff_s.is_some_and(|d| d <= 0.02);

    // Run claim-specific negative controls (strictly validate requested controls; empty controls blocks certification!)
    let requested_controls: Vec<String> = match request.get("controls") {
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| format!("invalid controls: {e}"))?,
        None => vec!["support_removed".into(), "zero_gravity".into()],
    };
    if requested_controls.is_empty() {
        unknowns.push(json!({
            "kind": "missing_negative_controls",
            "target": "controls",
            "reason": "No claim-specific negative controls were run; cannot certify."
        }));
    }
    let mut neg_controls = serde_json::Map::new();
    let mut any_control_changed = false;
    for ctrl in &requested_controls {
        match ctrl.as_str() {
            "support_removed" => {
                let c = simulate_loads(
                    &bodies, &artics, &bonds, &bond_normals, &loads, gravity,
                    support_plane_y_m, allow_freestanding_tip, duration_s, dt_240,
                    &rig_digest, &bond_digest, seed, true, false, 1.0, None,
                );
                let delta = (c.max_disp_m - run_240.max_disp_m).abs();
                let tilt_delta = (c.max_tilt_deg - run_240.max_tilt_deg).abs();
                let changed = delta > 0.02 || tilt_delta > 3.0 || c.overall_state != run_240.overall_state;
                if changed {
                    any_control_changed = true;
                }
                neg_controls.insert(
                    "support_removed".into(),
                    json!({
                        "changed_outcome": changed,
                        "control_max_disp_m": round_dp(c.max_disp_m, 5),
                        "delta_disp_m": round_dp(delta, 5),
                        "delta_tilt_deg": round_dp(tilt_delta, 4),
                    }),
                );
            }
            "zero_gravity" => {
                let c = simulate_loads(
                    &bodies, &artics, &bonds, &bond_normals, &loads, DVec3::ZERO,
                    support_plane_y_m, allow_freestanding_tip, duration_s, dt_240,
                    &rig_digest, &bond_digest, seed, false, false, 1.0, None,
                );
                let delta = (c.max_disp_m - run_240.max_disp_m).abs();
                let tilt_delta = (c.max_tilt_deg - run_240.max_tilt_deg).abs();
                let bond_changed = c.first_failed_bond != run_240.first_failed_bond
                    || c.overall_state != run_240.overall_state;
                let changed = delta > 0.005 || tilt_delta > 2.0 || bond_changed;
                if changed {
                    any_control_changed = true;
                }
                neg_controls.insert(
                    "zero_gravity".into(),
                    json!({
                        "changed_outcome": changed,
                        "control_state": c.overall_state,
                        "delta_disp_m": round_dp(delta, 5),
                        "delta_tilt_deg": round_dp(tilt_delta, 4),
                    }),
                );
            }
            "latch_removed" => {
                let c = simulate_loads(
                    &bodies, &artics, &bonds, &bond_normals, &loads, gravity,
                    support_plane_y_m, allow_freestanding_tip, duration_s, dt_240,
                    &rig_digest, &bond_digest, seed, false, true, 1.0, None,
                );
                let delta = (c.max_disp_m - run_240.max_disp_m).abs();
                let changed = delta > 0.002 || c.overall_state != run_240.overall_state;
                if changed {
                    any_control_changed = true;
                }
                neg_controls.insert(
                    "latch_removed".into(),
                    json!({
                        "changed_outcome": changed,
                        "control_state": c.overall_state,
                        "delta_disp_m": round_dp(delta, 5),
                    }),
                );
            }
            "bond_weakened" => {
                let c = simulate_loads(
                    &bodies, &artics, &bonds, &bond_normals, &loads, gravity,
                    support_plane_y_m, allow_freestanding_tip, duration_s, dt_240,
                    &rig_digest, &bond_digest, seed, false, false, 0.25, None,
                );
                let delta = (c.max_disp_m - run_240.max_disp_m).abs();
                let tilt_delta = (c.max_tilt_deg - run_240.max_tilt_deg).abs();
                let changed = delta > 0.005 || tilt_delta > 2.0 || c.overall_state != run_240.overall_state;
                if changed {
                    any_control_changed = true;
                }
                neg_controls.insert(
                    "bond_weakened".into(),
                    json!({
                        "changed_outcome": changed,
                        "control_state": c.overall_state,
                        "delta_disp_m": round_dp(delta, 5),
                        "delta_tilt_deg": round_dp(tilt_delta, 4),
                    }),
                );
            }
            other => {
                return Err(format!("unsupported negative control '{other}'"));
            }
        }
    }

    let certified_eligible = unknowns.is_empty() && verdict_stable && any_control_changed;

    Ok(json!({
        "schema": LOAD_EVAL_SCHEMA,
        "status": "ok",
        "source_digest": source_digest,
        "rig_digest": rig_digest,
        "bond_digest": bond_digest,
        "units": { "length": "m", "mass": "kg", "force": "N", "torque": "Nm", "time": "s" },
        "overall_state": run_240.overall_state,
        "first_failed_bond": run_240.first_failed_bond,
        "first_release_time_s": run_240.first_release_time_s.map(|t| round_dp(t, 5)),
        "max_disp_m": round_dp(run_240.max_disp_m, 6),
        "max_tilt_deg": round_dp(run_240.max_tilt_deg, 4),
        "final_disp_by_body": run_240.final_disp_by_body,
        "body_reports": run_240.body_reports,
        "bond_reports": run_240.bond_reports,
        "latch_reports": run_240.latch_reports,
        "convergence": {
            "dt_base_s": dt_240,
            "dt_fine_s": dt_480,
            "displacement_diff_m": round_dp(disp_diff_m, 6),
            "tilt_diff_deg": round_dp(tilt_diff_deg, 4),
            "release_time_diff_s": release_diff_s.map(|d| round_dp(d, 5)),
            "verdict_stable": verdict_stable,
            "energy_residual_j": round_dp(run_240.max_energy_residual_j, 6),
        },
        "negative_controls": neg_controls,
        "unknowns": unknowns,
        "certified_eligible": certified_eligible,
        "checkpoint": run_240.checkpoint,
    }))
}
