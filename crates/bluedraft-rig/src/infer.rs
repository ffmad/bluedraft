//! Phase 5.2 Tentative Rig Inference (`op: "infer_rig"`).
//! Preserves declared joints verbatim, proposes tentative pivots/chains/skin bindings only where
//! part topology and geometry support them, and abstains cleanly on featureless single blobs.

use crate::crypto::sha256_canonical;
use crate::types::{round_dp, round_vec3, RIG_INFER_SCHEMA};
use glam::DVec3;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Deserialize)]
struct PartInput {
    id: String,
    #[serde(default)]
    parent: Option<String>,
    bounds_min: [f64; 3],
    bounds_max: [f64; 3],
    #[serde(default)]
    centroid: Option<[f64; 3]>,
    #[serde(default)]
    mass_kg: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
struct MeshInput {
    vertices: Vec<[f64; 3]>,
    #[serde(default)]
    #[allow(dead_code)]
    triangles: Vec<[usize; 3]>,
}

fn part_centroid(p: &PartInput) -> DVec3 {
    if let Some(c) = p.centroid {
        DVec3::from_array(c)
    } else {
        0.5 * (DVec3::from_array(p.bounds_min) + DVec3::from_array(p.bounds_max))
    }
}

fn aabb_gap(a_min: DVec3, a_max: DVec3, b_min: DVec3, b_max: DVec3) -> f64 {
    let dx = (a_min.x - b_max.x).max(b_min.x - a_max.x).max(0.0);
    let dy = (a_min.y - b_max.y).max(b_min.y - a_max.y).max(0.0);
    let dz = (a_min.z - b_max.z).max(b_min.z - a_max.z).max(0.0);
    DVec3::new(dx, dy, dz).length()
}

pub fn run_infer_rig(request: &Value) -> Result<Value, String> {
    let declared_joints: Vec<Value> = request
        .get("declared_joints")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let parts_raw = request
        .get("parts")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "infer_rig requires 'parts' array".to_string())?;
    let parts: Vec<PartInput> = parts_raw
        .iter()
        .map(|p| serde_json::from_value(p.clone()).map_err(|e| format!("invalid part: {e}")))
        .collect::<Result<Vec<_>, _>>()?;

    let source_digest = request
        .get("source_digest")
        .and_then(|v| v.as_str())
        .map(String::from);

    if parts.is_empty() {
        return Ok(json!({
            "schema": RIG_INFER_SCHEMA,
            "status": "abstained",
            "source_digest": source_digest,
            "preserved_declared_joints": declared_joints,
            "inferred_nodes": [],
            "uncertainty": [{ "kind": "empty_geometry", "reason": "No parts supplied for rig inference." }],
            "alternatives": [],
        }));
    }

    // Single featureless part with zero declared joints -> abstain honestly instead of fabricating pivots!
    if parts.len() == 1 && declared_joints.is_empty() {
        let p = &parts[0];
        let ext = DVec3::from_array(p.bounds_max) - DVec3::from_array(p.bounds_min);
        let max_dim = ext.x.max(ext.y).max(ext.z).max(1e-6);
        let min_dim = ext.x.min(ext.y).min(ext.z).max(1e-6);
        let aspect = max_dim / min_dim;
        if aspect < 2.2 {
            return Ok(json!({
                "schema": RIG_INFER_SCHEMA,
                "status": "abstained",
                "source_digest": source_digest,
                "preserved_declared_joints": [],
                "inferred_nodes": [{
                    "id": p.id,
                    "parent": null,
                    "translation": round_vec3(part_centroid(p), 6),
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "scale": [1.0, 1.0, 1.0],
                    "joint": { "kind": "fixed" },
                    "confidence": 1.0,
                    "evidence_basis": "single_rigid_solid_no_articulation_evidence"
                }],
                "uncertainty": [{
                    "kind": "no_articulation_evidence",
                    "part_id": p.id,
                    "reason": "Single compact solid provides no evidence for internal joints; kept rigid."
                }],
                "alternatives": ["keep_rigid", "author_explicit_joint"],
            }));
        }
    }

    // Index declared joint owners so we NEVER overwrite declared joints
    let mut declared_by_part: BTreeMap<String, Value> = BTreeMap::new();
    for dj in &declared_joints {
        if let Some(pid) = dj.get("node").or_else(|| dj.get("part_id")).and_then(|v| v.as_str()) {
            declared_by_part.insert(pid.to_string(), dj.clone());
        }
        if let Some(arr) = dj.get("part_ids").and_then(|v| v.as_array()) {
            for x in arr {
                if let Some(pid) = x.as_str() {
                    declared_by_part.insert(pid.to_string(), dj.clone());
                }
            }
        }
    }

    // Choose central root: highest mass or largest volume near global XZ center
    let mut g_min = DVec3::splat(f64::INFINITY);
    let mut g_max = DVec3::splat(f64::NEG_INFINITY);
    for p in &parts {
        g_min = g_min.min(DVec3::from_array(p.bounds_min));
        g_max = g_max.max(DVec3::from_array(p.bounds_max));
    }
    let ground_y = g_min.y;
    let rig_height = (g_max.y - ground_y).max(0.05);
    let global_center = 0.5 * (g_min + g_max);

    let root_idx = parts
        .iter()
        .enumerate()
        .filter(|(_, p)| p.parent.is_none())
        .max_by(|(_, a), (_, b)| {
            let va = {
                let e = DVec3::from_array(a.bounds_max) - DVec3::from_array(a.bounds_min);
                a.mass_kg.unwrap_or(e.x.abs() * e.y.abs() * e.z.abs())
                    / (1.0 + (part_centroid(a) - global_center).length())
            };
            let vb = {
                let e = DVec3::from_array(b.bounds_max) - DVec3::from_array(b.bounds_min);
                b.mass_kg.unwrap_or(e.x.abs() * e.y.abs() * e.z.abs())
                    / (1.0 + (part_centroid(b) - global_center).length())
            };
            va.total_cmp(&vb)
        })
        .map(|(i, _)| i)
        .unwrap_or(0);

    let mut parent_of: Vec<Option<usize>> = vec![None; parts.len()];
    let mut id_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    for (i, p) in parts.iter().enumerate() {
        id_to_idx.insert(p.id.clone(), i);
    }
    // Respect declared parent hierarchy first; attach remaining parts to nearest touching neighbor closer to root
    for (i, p) in parts.iter().enumerate() {
        if let Some(pid) = p.parent.as_deref() {
            if let Some(&pi) = id_to_idx.get(pid) {
                if pi != i {
                    parent_of[i] = Some(pi);
                }
            }
        }
    }
    let root_c = part_centroid(&parts[root_idx]);
    let mut order: Vec<usize> = (0..parts.len()).collect();
    order.sort_by(|&a, &b| {
        (part_centroid(&parts[a]) - root_c)
            .length()
            .total_cmp(&(part_centroid(&parts[b]) - root_c).length())
    });
    let mut attached: BTreeSet<usize> = BTreeSet::new();
    attached.insert(root_idx);
    for &i in &order {
        if i == root_idx {
            continue;
        }
        if parent_of[i].is_some() {
            attached.insert(i);
            continue;
        }
        let a_min = DVec3::from_array(parts[i].bounds_min);
        let a_max = DVec3::from_array(parts[i].bounds_max);
        let ci = part_centroid(&parts[i]);
        let best = attached
            .iter()
            .copied()
            .min_by(|&u, &v| {
                let gu = aabb_gap(
                    a_min,
                    a_max,
                    DVec3::from_array(parts[u].bounds_min),
                    DVec3::from_array(parts[u].bounds_max),
                ) + 0.1 * (ci - part_centroid(&parts[u])).length();
                let gv = aabb_gap(
                    a_min,
                    a_max,
                    DVec3::from_array(parts[v].bounds_min),
                    DVec3::from_array(parts[v].bounds_max),
                ) + 0.1 * (ci - part_centroid(&parts[v])).length();
                gu.total_cmp(&gv)
            })
            .unwrap_or(root_idx);
        parent_of[i] = Some(best);
        attached.insert(i);
    }

    let mut inferred_nodes = Vec::with_capacity(parts.len());
    let mut uncertainty = Vec::new();
    let mut bone_positions = Vec::with_capacity(parts.len());

    for (i, p) in parts.iter().enumerate() {
        let p_min = DVec3::from_array(p.bounds_min);
        let p_max = DVec3::from_array(p.bounds_max);
        let ext = (p_max - p_min).abs();
        let c = part_centroid(p);

        // Compute contact pivot between child and parent AABBs
        let pivot_w = if let Some(pi) = parent_of[i] {
            let par_min = DVec3::from_array(parts[pi].bounds_min);
            let par_max = DVec3::from_array(parts[pi].bounds_max);
            let clamped_on_parent = c.clamp(par_min, par_max);
            let clamped_on_child = clamped_on_parent.clamp(p_min, p_max);
            0.5 * (clamped_on_parent + clamped_on_child)
        } else {
            c
        };
        bone_positions.push(pivot_w);

        let local_t = if let Some(pi) = parent_of[i] {
            let par_pivot = if pi < bone_positions.len() {
                bone_positions[pi]
            } else {
                part_centroid(&parts[pi])
            };
            pivot_w - par_pivot
        } else {
            pivot_w
        };

        let (joint_json, conf, basis) = if let Some(dj) = declared_by_part.get(&p.id) {
            let mut preserved = dj.clone();
            if let Some(obj) = preserved.as_object_mut() {
                obj.insert("declared".to_string(), json!(true));
            }
            (preserved, 1.0, "declared_joint_preserved")
        } else if i == root_idx {
            (json!({ "kind": "free6dof" }), 0.95, "central_root_mass")
        } else {
            // Classify wheel (cylindrical disc touching ground) vs hinged appendage vs fixed
            let near_ground = (p_min.y - ground_y).abs() <= 0.15 * rig_height;
            let thin_x = ext.x < 0.65 * ext.y && (ext.y - ext.z).abs() < 0.2 * ext.y.max(ext.z);
            let thin_z = ext.z < 0.65 * ext.y && (ext.y - ext.x).abs() < 0.2 * ext.y.max(ext.x);
            if near_ground && (thin_x || thin_z) {
                let axis = if thin_x { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
                let rad = 0.5 * ext.y;
                (
                    json!({ "kind": "spin", "axis": axis, "radius_m": round_dp(rad, 4) }),
                    0.82,
                    "ground_disc_wheel_heuristic",
                )
            } else if ext.max_element() > 1.3 * ext.min_element() {
                // Elongated appendage: propose tentative hinge perpendicular to principal elongation & contact normal
                let dir = (c - pivot_w).normalize_or_zero();
                let mut axis = dir.cross(DVec3::Y);
                if axis.length_squared() < 0.05 {
                    axis = dir.cross(DVec3::X);
                }
                let ax = axis.normalize_or_zero();
                uncertainty.push(json!({
                    "kind": "tentative_inferred_axis",
                    "part_id": p.id,
                    "proposed_axis": round_vec3(ax, 4),
                    "reason": "Hinge axis inferred from contact geometry; confirm axis and limits before locking."
                }));
                (
                    json!({ "kind": "hinge", "axis": round_vec3(ax, 4), "range_deg": [-60.0, 60.0] }),
                    0.62,
                    "contact_pivot_elongation_tentative",
                )
            } else {
                (json!({ "kind": "fixed" }), 0.75, "compact_attached_part")
            }
        };

        let tail_local = if i != root_idx {
            let far = DVec3::new(
                if (p_min.x - pivot_w.x).abs() > (p_max.x - pivot_w.x).abs() { p_min.x } else { p_max.x },
                if (p_min.y - pivot_w.y).abs() > (p_max.y - pivot_w.y).abs() { p_min.y } else { p_max.y },
                if (p_min.z - pivot_w.z).abs() > (p_max.z - pivot_w.z).abs() { p_min.z } else { p_max.z },
            );
            Some(round_vec3(far - pivot_w, 6))
        } else {
            None
        };

        inferred_nodes.push(json!({
            "id": p.id,
            "parent": parent_of[i].map(|pi| parts[pi].id.clone()),
            "translation": round_vec3(local_t, 6),
            "rotation": [0.0, 0.0, 0.0, 1.0],
            "scale": [1.0, 1.0, 1.0],
            "tail_local": tail_local,
            "bounds_min": round_vec3(p_min - pivot_w, 6),
            "bounds_max": round_vec3(p_max - pivot_w, 6),
            "joint": joint_json,
            "confidence": round_dp(conf, 3),
            "evidence_basis": basis,
        }));
    }

    // Optional smooth 4-bone normalized skin binding when raw mesh vertices are provided
    let skin_binding = if let Some(mesh_val) = request.get("mesh") {
        let mesh: MeshInput =
            serde_json::from_value(mesh_val.clone()).map_err(|e| format!("invalid mesh: {e}"))?;
        let mut joints_out: Vec<[u16; 4]> = Vec::with_capacity(mesh.vertices.len());
        let mut weights_out: Vec<[f32; 4]> = Vec::with_capacity(mesh.vertices.len());
        let stiffness = request
            .get("stiffness")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.55)
            .clamp(0.05, 1.0);
        let sigma = (0.18 * rig_height * (1.2 - stiffness)).max(0.015);

        for v in &mesh.vertices {
            let vp = DVec3::from_array(*v);
            let mut scored: Vec<(usize, f64)> = bone_positions
                .iter()
                .enumerate()
                .map(|(bi, &bp)| {
                    let d = (vp - bp).length();
                    let w = (-(d * d) / (2.0 * sigma * sigma)).exp() + 1e-6 / (d * d + 1e-4);
                    (bi, w)
                })
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            scored.truncate(4);
            let mut j4 = [0u16; 4];
            let mut w4 = [0.0f32; 4];
            let sum: f64 = scored.iter().map(|s| s.1).sum::<f64>().max(1e-12);
            for (k, &(bi, w)) in scored.iter().enumerate() {
                j4[k] = bi as u16;
                w4[k] = (w / sum) as f32;
            }
            joints_out.push(j4);
            weights_out.push(w4);
        }
        Some(json!({
            "joints": joints_out,
            "weights": weights_out,
            "bone_count": bone_positions.len(),
            "mode": "smooth_inverse_distance_v1",
        }))
    } else {
        None
    };

    let out = json!({
        "schema": RIG_INFER_SCHEMA,
        "status": "ok",
        "source_digest": source_digest,
        "inferred_rig_digest": sha256_canonical(&json!(inferred_nodes)),
        "preserved_declared_joints": declared_joints,
        "inferred_nodes": inferred_nodes,
        "skin_binding": skin_binding,
        "uncertainty": uncertainty,
        "alternatives": if uncertainty.is_empty() { json!([]) } else { json!(["confirm_inferred_axes", "lock_as_rigid"]) },
    });
    Ok(out)
}
