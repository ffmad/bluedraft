use crate::mesh::{
    coplanar_zfight_area, glob_matches, load_glb_meshes, meshes_collide, meshes_min_distance, Aabb,
    TriMesh, UnionFind,
};
use crate::schema::PartRole;
use crate::solve::SolvedBlueprint;
use anyhow::Result;
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeoDefect {
    pub severity: String, // "P0" | "P1"
    pub category: String,
    pub part: String,
    pub message: String,
    pub value: Option<f64>,
    pub location: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerConnectivity {
    pub layer: String,
    pub mesh_count: usize,
    pub components: usize,
    pub passed: bool,
    pub detached_groups: Vec<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepMeshCheck {
    pub joint_id: String,
    pub steps: usize,
    pub moving_meshes: usize,
    pub obstacle_meshes: usize,
    pub passed: bool,
    pub first_collision_state: Option<f64>,
    pub first_collision_pair: Option<String>,
    pub first_collision_point: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeoVerifyReport {
    pub glb_path: String,
    pub blueprint_name: String,
    pub units: String,
    pub mesh_count: usize,
    pub total_tris: usize,
    pub watertight_meshes: usize,
    pub non_watertight_meshes: Vec<String>,
    pub layer_connectivity: Vec<LayerConnectivity>,
    pub zfight_total_area: f64,
    pub sweep_checks: Vec<SweepMeshCheck>,
    pub parting_gap_measured: Option<f64>,
    pub exterior_sharp_edge_ratio: f64,
    pub blueprint_drift_max: f64,
    pub p0_count: usize,
    pub p1_count: usize,
    pub passed: bool,
    pub defects: Vec<GeoDefect>,
}

/// Run strict geometry, connectivity, Z-fighting, swept-kinematics, craftsmanship, and blueprint-drift
/// verification on a compiled `.glb` against a `SolvedBlueprint`.
pub fn verify_geometry(
    glb_path: &Path,
    solved: &SolvedBlueprint,
    partner_glbs: &[&Path],
    touch_tol: Option<f64>,
    sweep_steps: usize,
) -> Result<GeoVerifyReport> {
    let scale_from_m = 1.0 / solved.units.to_meters();
    let meshes = load_glb_meshes(glb_path, scale_from_m)?;
    let total_tris: usize = meshes.iter().map(|m| m.tris.len()).sum();

    let mut defects = Vec::new();
    let mut watertight_meshes = 0usize;
    let mut non_watertight_meshes = Vec::new();
    let mut ext_sharp_sum = 0.0;
    let mut ext_sharp_n = 0usize;

    // Map each mesh to its deepest matching SolvedPart (prefer non-Expanded leaf parts over Expanded containers!)
    // Also populate `part_to_meshes` for ALL matching parts (so both Expanded parent joints AND child leaf joints find their meshes!).
    let mut mesh_to_part: Vec<Option<usize>> = vec![None; meshes.len()];
    let mut part_to_meshes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (mi, m) in meshes.iter().enumerate() {
        let mut matched_leaf: Option<usize> = None;
        let mut matched_any: Option<usize> = None;
        for (pi, part) in solved.parts.iter().enumerate() {
            if part
                .mesh_patterns
                .iter()
                .any(|pat| glob_matches(pat, &m.node_name) || glob_matches(pat, &m.name))
            {
                part_to_meshes.entry(part.id.clone()).or_default().push(mi);
                if matched_any.is_none() {
                    matched_any = Some(pi);
                }
                if part.detail_level != crate::schema::DetailLevel::Expanded
                    && matched_leaf.is_none()
                {
                    matched_leaf = Some(pi);
                }
            }
        }
        mesh_to_part[mi] = matched_leaf.or(matched_any);
    }

    // Group multi-primitive glTF meshes by `node_name` so closed multi-material solids
    // (such as routed FR-4 boards split into top/bottom/edge copper primitives) are verified
    // as a unified solid when individual material primitives are open face subsets.
    let mut node_prim_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (mi, m) in meshes.iter().enumerate() {
        node_prim_groups
            .entry(m.node_name.clone())
            .or_default()
            .push(mi);
    }
    let mut node_group_watertight: BTreeMap<String, bool> = BTreeMap::new();
    for (nname, idxs) in &node_prim_groups {
        if idxs.len() > 1 {
            let mut merged_verts = Vec::new();
            let mut merged_tris = Vec::new();
            for &idx in idxs {
                let off = merged_verts.len();
                merged_verts.extend_from_slice(&meshes[idx].verts);
                for t in &meshes[idx].tris {
                    merged_tris.push([t[0] + off, t[1] + off, t[2] + off]);
                }
            }
            let tmp = crate::mesh::TriMesh::new(
                nname.clone(),
                nname.clone(),
                "merged".to_string(),
                None,
                merged_verts,
                Vec::new(),
                Vec::new(),
                merged_tris,
            );
            let mst = tmp.topology_stats();
            // Combined multi-material solid is watertight if it has 0 open boundary edges and 0 NaNs
            node_group_watertight.insert(
                nname.clone(),
                mst.boundary_edges == 0 && mst.nan_verts == 0 && !tmp.tris.is_empty(),
            );
        }
    }

    // 1. Watertightness & Manifold & Craftsmanship Sharp-Edge Ratio
    for (mi, m) in meshes.iter().enumerate() {
        let st = m.topology_stats();
        let group_ok = node_group_watertight
            .get(&m.node_name)
            .copied()
            .unwrap_or(false);
        if st.watertight || group_ok {
            watertight_meshes += 1;
        } else {
            non_watertight_meshes.push(m.name.clone());
            defects.push(GeoDefect {
                severity: "P0".to_string(),
                category: "watertight".to_string(),
                part: m.name.clone(),
                message: format!(
                    "mesh not watertight (boundary_edges={}, non_manifold={}, nan_verts={})",
                    st.boundary_edges, st.non_manifold_edges, st.nan_verts
                ),
                value: Some((st.boundary_edges + st.non_manifold_edges) as f64),
                location: None,
            });
        }
        if let Some(pi) = mesh_to_part[mi] {
            let role = solved.parts[pi].role;
            if matches!(role, PartRole::ShellOuter | PartRole::ShellLid) {
                ext_sharp_sum += st.sharp_edge_ratio;
                ext_sharp_n += 1;
                if solved.parts[pi].min_bevel.unwrap_or(0.0) > 0.0 && st.sharp_edge_ratio > 0.65 {
                    defects.push(GeoDefect {
                        severity: "P1".to_string(),
                        category: "craftsmanship_bevel".to_string(),
                        part: m.name.clone(),
                        message: format!(
                            "exterior shell has {:.0}% razor-sharp >84deg edges; add micro-bevels/chamfers for realistic specular catchlights",
                            st.sharp_edge_ratio * 100.0
                        ),
                        value: Some(round3(st.sharp_edge_ratio)),
                        location: None,
                    });
                }
            }
        }
    }
    let exterior_sharp_edge_ratio = if ext_sharp_n > 0 {
        round3(ext_sharp_sum / ext_sharp_n as f64)
    } else {
        0.0
    };

    // 2. Per-Layer Connected Components (CC = 1)
    let default_tol = match solved.units {
        crate::schema::Units::Mm => 0.15,
        crate::schema::Units::Cm => 0.015,
        crate::schema::Units::M => 0.002,
    };
    let tol = touch_tol.unwrap_or(default_tol);

    let mut layer_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (mi, _) in meshes.iter().enumerate() {
        let layer = match mesh_to_part[mi] {
            Some(pi) => solved.parts[pi].layer.clone(),
            None => "unassigned".to_string(),
        };
        layer_groups.entry(layer).or_default().push(mi);
    }

    let mut layer_connectivity = Vec::new();
    for (layer, idxs) in &layer_groups {
        if idxs.len() <= 1 {
            layer_connectivity.push(LayerConnectivity {
                layer: layer.clone(),
                mesh_count: idxs.len(),
                components: idxs.len().min(1),
                passed: true,
                detached_groups: Vec::new(),
            });
            continue;
        }
        let mut uf = UnionFind::new(idxs.len());
        for a in 0..idxs.len() {
            for b in (a + 1)..idxs.len() {
                let ma = &meshes[idxs[a]];
                let mb = &meshes[idxs[b]];
                if !ma.aabb.expanded_by(tol).overlaps(&mb.aabb) {
                    continue;
                }
                let d = meshes_min_distance(ma, mb, tol + 1e-3);
                if d <= tol {
                    uf.union(a, b);
                }
            }
        }
        let mut comps: BTreeMap<usize, Vec<String>> = BTreeMap::new();
        for (i, &mi) in idxs.iter().enumerate() {
            comps
                .entry(uf.find(i))
                .or_default()
                .push(meshes[mi].name.clone());
        }
        let n_comp = comps.len();
        let passed = n_comp <= 1;
        let groups: Vec<Vec<String>> = comps.into_values().collect();
        if !passed {
            defects.push(GeoDefect {
                severity: "P0".to_string(),
                category: "floating_parts".to_string(),
                part: layer.clone(),
                message: format!(
                    "layer {layer:?} has CC={n_comp} detached component groups (touch_tol={tol:.3}): {:?}",
                    groups
                ),
                value: Some(n_comp as f64),
                location: None,
            });
        }
        layer_connectivity.push(LayerConnectivity {
            layer: layer.clone(),
            mesh_count: idxs.len(),
            components: n_comp,
            passed,
            detached_groups: if passed { Vec::new() } else { groups },
        });
    }

    // 3. Coplanar Multi-Material Z-Fighting Detector
    let plane_tol = match solved.units {
        crate::schema::Units::Mm => 0.02,
        crate::schema::Units::Cm => 0.002,
        crate::schema::Units::M => 0.0005,
    };
    let area_fail_tol = match solved.units {
        crate::schema::Units::Mm => 0.5, // 0.5 mm^2
        crate::schema::Units::Cm => 0.005,
        crate::schema::Units::M => 0.0001, // 1 cm^2
    };
    let mut zfight_total_area = 0.0;
    for a in 0..meshes.len() {
        for b in (a + 1)..meshes.len() {
            if meshes[a].material_name == meshes[b].material_name
                && meshes[a].node_name == meshes[b].node_name
            {
                continue;
            }
            let area = coplanar_zfight_area(&meshes[a], &meshes[b], plane_tol);
            if area > area_fail_tol {
                zfight_total_area += area;
                defects.push(GeoDefect {
                    severity: "P0".to_string(),
                    category: "z_fighting".to_string(),
                    part: format!("{} vs {}", meshes[a].name, meshes[b].name),
                    message: format!(
                        "same-facing coplanar overlap of {:.3} {}^2 between {} and {}",
                        area,
                        solved.units.label(),
                        meshes[a].name,
                        meshes[b].name
                    ),
                    value: Some(round3(area)),
                    location: None,
                });
            }
        }
    }

    // 4. Internal Part Containment inside Envelope (ensures no battery/PCB pokes outside exterior shell!)
    let env_pad = match solved.units {
        crate::schema::Units::Mm => 0.15,
        crate::schema::Units::Cm => 0.015,
        crate::schema::Units::M => 0.002,
    };
    for (mi, m) in meshes.iter().enumerate() {
        if let Some(pi) = mesh_to_part[mi] {
            let p = &solved.parts[pi];
            if p.role == PartRole::Internal {
                let mut worst_out = 0.0_f64;
                let mut worst_v = DVec3::ZERO;
                for &v in &m.verts {
                    let sd = solved.envelope.sdf(v);
                    if sd > worst_out {
                        worst_out = sd;
                        worst_v = v;
                    }
                }
                if worst_out > env_pad {
                    defects.push(GeoDefect {
                        severity: "P0".to_string(),
                        category: "internal_poke_through".to_string(),
                        part: m.name.clone(),
                        message: format!(
                            "internal part {} protrudes {:.3} {} outside outer envelope at ({:.2}, {:.2}, {:.2})",
                            m.name,
                            worst_out,
                            solved.units.label(),
                            worst_v.x,
                            worst_v.y,
                            worst_v.z
                        ),
                        value: Some(round3(worst_out)),
                        location: Some([round3(worst_v.x), round3(worst_v.y), round3(worst_v.z)]),
                    });
                }
            }
        }
    }

    // 5. Continuous Swept-Motion Real-Mesh Collision Check
    let mut sweep_checks = Vec::new();
    let collide_eps = match solved.units {
        crate::schema::Units::Mm => 0.06,
        crate::schema::Units::Cm => 0.006,
        crate::schema::Units::M => 0.0015,
    };
    let steps = sweep_steps.max(12);
    for j in &solved.joints {
        let mut moving_idxs = Vec::new();
        for pid in &j.part_ids {
            if let Some(list) = part_to_meshes.get(pid) {
                moving_idxs.extend(list.iter().copied());
            }
        }
        moving_idxs.sort_unstable();
        moving_idxs.dedup();

        let mut obs_idxs = Vec::new();
        if !j.obstacles.is_empty() {
            for oid in &j.obstacles {
                if let Some(list) = part_to_meshes.get(oid) {
                    obs_idxs.extend(list.iter().copied());
                }
            }
        } else {
            for mi in 0..meshes.len() {
                if !moving_idxs.contains(&mi) {
                    obs_idxs.push(mi);
                }
            }
        }
        obs_idxs.sort_unstable();
        obs_idxs.dedup();

        let mut first_state = None;
        let mut first_pair = None;
        let mut first_pt = None;

        'sweep: for s in 0..=steps {
            let val = j.range[0] + (j.range[1] - j.range[0]) * (s as f64 / steps as f64);
            // Compose ancestor `parent_joint` transforms cleanly (evaluate gated parent at gate_min/open when gated, else rest)
            let mut xf = j.transform_at(val);
            let mut cur_parent = j.parent_joint.as_deref();
            let mut guard = 0usize;
            while let Some(pid_j) = cur_parent {
                guard += 1;
                if guard > 8 {
                    break;
                }
                if let Some(pj) = solved.joints.iter().find(|x| x.id == pid_j) {
                    let p_val = if j.driven_by.as_ref().and_then(|d| d.gate_joint.as_deref())
                        == Some(pid_j)
                    {
                        j.driven_by
                            .as_ref()
                            .and_then(|d| d.gate_min)
                            .unwrap_or(pj.range[1])
                    } else {
                        pj.range[0]
                    };
                    xf = pj.transform_at(p_val) * xf;
                    cur_parent = pj.parent_joint.as_deref();
                } else {
                    break;
                }
            }
            for &mi in &moving_idxs {
                let moved = meshes[mi].transformed(xf);
                for &oi in &obs_idxs {
                    if let Some(hit) = meshes_collide(&moved, &meshes[oi], collide_eps) {
                        first_state = Some(round3(val));
                        first_pair = Some(format!("{} vs {}", meshes[mi].name, meshes[oi].name));
                        first_pt = Some([round3(hit.x), round3(hit.y), round3(hit.z)]);
                        break 'sweep;
                    }
                }
            }
        }

        let passed = first_state.is_none();
        if !passed {
            defects.push(GeoDefect {
                severity: "P0".to_string(),
                category: "swept_collision".to_string(),
                part: j.id.clone(),
                message: format!(
                    "joint {:?} real-mesh swept collision at state {:?} ({:?})",
                    j.id, first_state, first_pair
                ),
                value: first_state,
                location: first_pt,
            });
        }
        sweep_checks.push(SweepMeshCheck {
            joint_id: j.id.clone(),
            steps,
            moving_meshes: moving_idxs.len(),
            obstacle_meshes: obs_idxs.len(),
            passed,
            first_collision_state: first_state,
            first_collision_pair: first_pair,
            first_collision_point: first_pt,
        });
    }

    // 6. Craftsmanship: Parting-line gap check between ShellOuter and ShellLid
    let outer_meshes: Vec<&TriMesh> = meshes
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            mesh_to_part[*i]
                .map(|pi| solved.parts[pi].role == PartRole::ShellOuter)
                .unwrap_or(false)
        })
        .map(|(_, m)| m)
        .collect();
    let lid_meshes: Vec<&TriMesh> = meshes
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            mesh_to_part[*i]
                .map(|pi| solved.parts[pi].role == PartRole::ShellLid)
                .unwrap_or(false)
        })
        .map(|(_, m)| m)
        .collect();
    let parting_gap_measured = if !outer_meshes.is_empty() && !lid_meshes.is_empty() {
        let mut min_d = f64::INFINITY;
        for om in &outer_meshes {
            for lm in &lid_meshes {
                min_d = min_d.min(meshes_min_distance(om, lm, 5.0));
            }
        }
        let max_reasonable = match solved.units {
            crate::schema::Units::Mm => 2.0,
            crate::schema::Units::Cm => 0.2,
            crate::schema::Units::M => 0.04,
        };
        if min_d <= 0.0 {
            defects.push(GeoDefect {
                severity: "P0".to_string(),
                category: "parting_gap".to_string(),
                part: "shell_lid_seam".to_string(),
                message: "lid and lower shell meshes intersect at rest (0 mm parting clearance)"
                    .to_string(),
                value: Some(0.0),
                location: None,
            });
        } else if min_d > max_reasonable {
            defects.push(GeoDefect {
                severity: "P1".to_string(),
                category: "parting_gap".to_string(),
                part: "shell_lid_seam".to_string(),
                message: format!(
                    "parting gap {:.3} {} looks excessively wide (>{:.2})",
                    min_d,
                    solved.units.label(),
                    max_reasonable
                ),
                value: Some(round3(min_d)),
                location: None,
            });
        }
        Some(round3(min_d))
    } else {
        None
    };

    // 7. Blueprint-vs-GLB Drift Check (catches hand edits in .sculta drifting away from solved_params)
    let mut blueprint_drift_max = 0.0_f64;
    let drift_warn = match solved.units {
        crate::schema::Units::Mm => 1.5,
        crate::schema::Units::Cm => 0.15,
        crate::schema::Units::M => 0.04,
    };
    for part in &solved.parts {
        // Skip Expanded container slots when their child leaf parts have been rolled up
        if part.detail_level == crate::schema::DetailLevel::Expanded
            && solved
                .parts
                .iter()
                .any(|cp| cp.parent.as_deref() == Some(part.id.as_str()))
        {
            continue;
        }
        if let Some(m_idxs) = part_to_meshes.get(&part.id) {
            let mut actual = Aabb::empty();
            for &mi in m_idxs {
                actual.expand_aabb(&meshes[mi].aabb);
            }
            if actual.is_valid() {
                let d_sz = (actual.size() - part.aabb.size()).abs();
                let max_d = d_sz.x.max(d_sz.y).max(d_sz.z);
                blueprint_drift_max = blueprint_drift_max.max(max_d);
                if max_d > drift_warn {
                    defects.push(GeoDefect {
                        severity: "P1".to_string(),
                        category: "blueprint_drift".to_string(),
                        part: part.id.clone(),
                        message: format!(
                            "compiled GLB size [{:.2},{:.2},{:.2}] drifts {:.2} {} from blueprint [{:.2},{:.2},{:.2}]",
                            actual.size().x,
                            actual.size().y,
                            actual.size().z,
                            max_d,
                            solved.units.label(),
                            part.aabb.size().x,
                            part.aabb.size().y,
                            part.aabb.size().z
                        ),
                        value: Some(round3(max_d)),
                        location: None,
                    });
                }
            }
        }
    }

    // 7b. Metric Fastener Shank Fidelity Check (catches flat coin/pancake screw heads lacking real shanks)
    let min_screw_len = match solved.units {
        crate::schema::Units::Mm => 4.5,
        crate::schema::Units::Cm => 0.45,
        crate::schema::Units::M => 0.0045,
    };
    for part in &solved.parts {
        if part.role != PartRole::Fastener {
            continue;
        }
        let is_metric_screw = part
            .standard
            .as_deref()
            .map(|s| s.starts_with("screw_m"))
            .unwrap_or(false);
        if !is_metric_screw {
            continue;
        }
        if let Some(m_idxs) = part_to_meshes.get(&part.id) {
            for &mi in m_idxs {
                let m = &meshes[mi];
                // Weld vertices by quantized 3D position so sharp UV/normal splits stay one fastener component
                let mut pos_map: std::collections::HashMap<(i64, i64, i64), usize> =
                    std::collections::HashMap::new();
                let mut v_to_w: Vec<usize> = Vec::with_capacity(m.verts.len());
                let mut w_verts: Vec<DVec3> = Vec::new();
                for v in &m.verts {
                    let key = (
                        (v.x * 2000.0).round() as i64,
                        (v.y * 2000.0).round() as i64,
                        (v.z * 2000.0).round() as i64,
                    );
                    let id = *pos_map.entry(key).or_insert_with(|| {
                        let nid = w_verts.len();
                        w_verts.push(*v);
                        nid
                    });
                    v_to_w.push(id);
                }
                let mut parent_v: Vec<usize> = (0..w_verts.len()).collect();
                fn find_v(p: &mut [usize], mut x: usize) -> usize {
                    while p[x] != x {
                        p[x] = p[p[x]];
                        x = p[x];
                    }
                    x
                }
                for tri in &m.tris {
                    let a = find_v(&mut parent_v, v_to_w[tri[0]]);
                    let b = find_v(&mut parent_v, v_to_w[tri[1]]);
                    let c = find_v(&mut parent_v, v_to_w[tri[2]]);
                    parent_v[b] = a;
                    parent_v[c] = a;
                }
                let mut comp_aabbs: std::collections::HashMap<usize, Aabb> =
                    std::collections::HashMap::new();
                for (wi, v) in w_verts.iter().enumerate() {
                    let r = find_v(&mut parent_v, wi);
                    let bb = comp_aabbs.entry(r).or_insert_with(Aabb::empty);
                    bb.min[0] = bb.min[0].min(v.x);
                    bb.min[1] = bb.min[1].min(v.y);
                    bb.min[2] = bb.min[2].min(v.z);
                    bb.max[0] = bb.max[0].max(v.x);
                    bb.max[1] = bb.max[1].max(v.y);
                    bb.max[2] = bb.max[2].max(v.z);
                }
                let shallow_count = comp_aabbs
                    .values()
                    .filter(|bb| {
                        let sz = bb.size();
                        sz.x.max(sz.y).max(sz.z) < min_screw_len
                    })
                    .count();
                if shallow_count > 0 {
                    let min_max_ext = comp_aabbs
                        .values()
                        .map(|bb| {
                            let sz = bb.size();
                            sz.x.max(sz.y).max(sz.z)
                        })
                        .fold(f64::INFINITY, f64::min);
                    defects.push(GeoDefect {
                        severity: "P1".to_string(),
                        category: "fastener_shank_too_shallow".to_string(),
                        part: part.id.clone(),
                        message: format!(
                            "metric fastener {:?} ({} shallow component(s), min length {:.2} {} < {:.2} {}) looks like a flat head disc without a threaded shank",
                            part.id,
                            shallow_count,
                            min_max_ext,
                            solved.units.label(),
                            min_screw_len,
                            solved.units.label()
                        ),
                        value: Some(round3(min_max_ext)),
                        location: None,
                    });
                }
            }
        }
    }

    // 8. Optional Cross-Asset Partner GLB Collision Check
    for partner in partner_glbs {
        let p_meshes = load_glb_meshes(partner, scale_from_m)?;
        for pm in &p_meshes {
            for m in &meshes {
                if let Some(hit) = meshes_collide(m, pm, collide_eps) {
                    defects.push(GeoDefect {
                        severity: "P0".to_string(),
                        category: "partner_collision".to_string(),
                        part: format!("{} vs partner:{}", m.name, pm.name),
                        message: format!(
                            "cross-asset collision with {:?} at ({:.2}, {:.2}, {:.2})",
                            partner.file_name().unwrap_or_default(),
                            hit.x,
                            hit.y,
                            hit.z
                        ),
                        value: None,
                        location: Some([round3(hit.x), round3(hit.y), round3(hit.z)]),
                    });
                }
            }
        }
    }

    // 8b. Exploded-View Separation & Shell-Collision Audit (100% explode)
    let max_explode_mag = solved
        .parts
        .iter()
        .map(|p| DVec3::from_array(p.explode_vec).length())
        .fold(0.0_f64, f64::max);
    if max_explode_mag > 5.0 {
        let mut exp_meshes: Vec<(usize, Option<usize>, TriMesh, DVec3)> =
            Vec::with_capacity(meshes.len());
        for (mi, m) in meshes.iter().enumerate() {
            let pi = mesh_to_part[mi];
            let ev = pi
                .map(|idx| DVec3::from_array(solved.parts[idx].explode_vec))
                .unwrap_or(DVec3::ZERO);
            let xf = glam::DMat4::from_translation(ev);
            exp_meshes.push((mi, pi, m.transformed(xf), ev));
        }

        // Check A: Shells / hardware passing through each other at 100% explode
        for a in 0..exp_meshes.len() {
            let (mi_a, pi_a, ref em_a, ev_a) = exp_meshes[a];
            let Some(pa_idx) = pi_a else { continue };
            let pa = &solved.parts[pa_idx];
            if !matches!(
                pa.role,
                PartRole::ShellOuter | PartRole::ShellLid | PartRole::PortHardware
            ) {
                continue;
            }
            for &(mi_b, pi_b, ref em_b, ev_b) in &exp_meshes[a + 1..] {
                let Some(pb_idx) = pi_b else { continue };
                if pa_idx == pb_idx {
                    continue;
                }
                let pb = &solved.parts[pb_idx];
                if !matches!(
                    pb.role,
                    PartRole::ShellOuter | PartRole::ShellLid | PartRole::PortHardware
                ) {
                    continue;
                }
                if (ev_a - ev_b).length() < 2.0 {
                    continue;
                }
                if let Some(hit) = meshes_collide(em_a, em_b, collide_eps * 4.0) {
                    if meshes_collide(&meshes[mi_a], &meshes[mi_b], collide_eps * 2.0).is_none() {
                        defects.push(GeoDefect {
                            severity: "P1".to_string(),
                            category: "explode_shell_collision".to_string(),
                            part: format!("{} vs {}", pa.id, pb.id),
                            message: format!(
                                "at 100% explode, '{}' (vec={:?}) collides with '{}' (vec={:?}) — adjust explode_vec ordering so shells separate cleanly",
                                pa.id, pa.explode_vec, pb.id, pb.explode_vec
                            ),
                            value: None,
                            location: Some([round3(hit.x), round3(hit.y), round3(hit.z)]),
                        });
                    }
                }
            }
        }
    }

    let p0_count = defects.iter().filter(|d| d.severity == "P0").count();
    let p1_count = defects.iter().filter(|d| d.severity == "P1").count();

    Ok(GeoVerifyReport {
        glb_path: glb_path.display().to_string(),
        blueprint_name: solved.name.clone(),
        units: solved.units.label().to_string(),
        mesh_count: meshes.len(),
        total_tris,
        watertight_meshes,
        non_watertight_meshes,
        layer_connectivity,
        zfight_total_area: round3(zfight_total_area),
        sweep_checks,
        parting_gap_measured,
        exterior_sharp_edge_ratio,
        blueprint_drift_max: round3(blueprint_drift_max),
        p0_count,
        p1_count,
        passed: p0_count == 0,
        defects,
    })
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
