use crate::mesh::{
    coplanar_zfight_area, glob_matches, load_glb_meshes, meshes_collide, meshes_min_distance,
    meshes_penetration, Aabb, LoadedGlbScene, TriMesh, UnionFind,
};
use crate::schema::PartRole;
use crate::solve::SolvedBlueprint;
use crate::verify_cache::{CachedMeshGeo, CachedSweepHit, VerifyMeshCache};
use anyhow::Result;
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearanceWitness {
    pub pair: String,
    pub required: f64,
    pub state: Option<f64>,
    pub measured_gap: Option<f64>,
    pub coverage: String,
}

// All parents and descendants of this individual joint retain their sampled
// initial settings. At most one joint moves. The distance from its pivot
// bounds point speed even for full turns and off-centre child components.
// smoothstep slope <= 1.5. Bayonet's shortest rotation ramp spans 70%.
// This bounds a single joint, not simultaneous driven sequences.
fn check_rotation(
    moving: &TriMesh,
    obstacle: &TriMesh,
    j: &crate::solve::SolvedJoint,
    parent: glam::DMat4,
    first: glam::DMat4,
    limit: f64,
    tol: f64,
) -> Result<(), (f64, Option<f64>)> {
    let [lo, hi] = j.range;
    let local = (parent * j.transform_at(lo)).inverse() * first;
    let pivot = DVec3::from_array(j.pivot);
    let radius = moving
        .verts
        .iter()
        .map(|v| (local.transform_point3(*v) - pivot).length())
        .fold(0.0f64, f64::max);
    let angular = match j.kind {
        crate::schema::JointKind::Bayonet | crate::schema::JointKind::PopPivot => 2.2,
        _ => 1.,
    };
    let mut stack = vec![(lo, hi)];
    let mut budget = 1024;
    while let Some((l, r)) = stack.pop() {
        let mid = (l + r) * 0.5;
        if budget == 0 {
            return Err((mid, None));
        }
        budget -= 1;
        let xf = parent * j.transform_at(mid) * local;
        let d = j.delta_at(mid).0;
        let translation = (j.delta_at(l).0 - d)
            .length()
            .max((j.delta_at(r).0 - d).length());
        let travel = translation + radius * ((r - l).abs().to_radians() * angular * 0.5).min(2.);
        let needed = limit + travel;
        if transformed_aabb(&moving.aabb, xf).signed_distance(&obstacle.aabb) >= needed - tol {
            continue;
        }
        let gap = meshes_min_distance(&moving.transformed(xf), obstacle, needed + tol);
        if !gap.is_finite() {
            return Err((mid, None));
        }
        if gap < limit - tol {
            return Err((mid, Some(gap)));
        }
        if gap >= needed - tol {
            continue;
        }
        stack.push((mid, r));
        stack.push((l, mid));
    }
    Ok(())
}

// A mesh collision test alone cannot establish the positive margin required by
// sweep_clear. For pure translation the union of endpoint bounds encloses the
// interval and distance can change by at most the magnitude of displacement.
// Bound the work for unresolved grazing pairs. Lack of proof is never a pass.
fn check_translation(
    moving: &TriMesh,
    obstacle: &TriMesh,
    start: glam::DMat4,
    end: glam::DMat4,
    range: [f64; 2],
    limit: f64,
    tol: f64,
) -> Result<(), (f64, Option<f64>)> {
    let translation = end.w_axis.truncate() - start.w_axis.truncate();
    let pose = |u: f64| glam::DMat4::from_translation(translation * u) * start;
    let mut pending = vec![(0., 1.)];
    let mut budget = 512;
    while let Some((left, right)) = pending.pop() {
        let mut bounds = transformed_aabb(&moving.aabb, pose(left));
        bounds.expand_aabb(&transformed_aabb(&moving.aabb, pose(right)));
        if bounds.signed_distance(&obstacle.aabb) >= limit - tol {
            continue;
        }
        let mid = (left + right) * 0.5;
        let travel = translation.length() * (right - left) * 0.5;
        let state = range[0] + mid * (range[1] - range[0]);
        if budget == 0 {
            return Err((state, None));
        }
        budget -= 1;
        let m = moving.transformed(pose(mid));
        let d = meshes_min_distance(&m, obstacle, limit + travel + tol);
        if !d.is_finite() {
            return Err((state, None));
        }
        if d < limit - tol {
            return Err((state, Some(d)));
        }
        if d - travel >= limit - tol {
            continue;
        }
        pending.push((mid, right));
        pending.push((left, mid));
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeoDefect {
    pub severity: String, // "P0" | "P1"
    pub category: String,
    pub part: String,
    pub message: String,
    pub value: Option<f64>,
    pub location: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clearance_coverage: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clearance_failure: Option<ClearanceWitness>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeoVerifyReport {
    pub glb_path: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub glb_sha256: String,
    pub blueprint_name: String,
    pub units: String,
    pub mesh_count: usize,
    pub total_tris: usize,
    pub watertight_meshes: usize,
    #[serde(default)]
    pub thin_organic_meshes: usize,
    pub non_watertight_meshes: Vec<String>,
    pub layer_connectivity: Vec<LayerConnectivity>,
    pub zfight_total_area: f64,
    pub sweep_checks: Vec<SweepMeshCheck>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mate_checks: Vec<crate::mates::MateMeshCheck>,
    pub parting_gap_measured: Option<f64>,
    pub exterior_sharp_edge_ratio: f64,
    pub blueprint_drift_max: f64,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub rig_joints: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub morph_target_count: usize,
    pub p0_count: usize,
    pub p1_count: usize,
    pub passed: bool,
    pub defects: Vec<GeoDefect>,
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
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
    let scene = LoadedGlbScene::load(glb_path, scale_from_m)?;
    verify_geometry_scene(&scene, solved, partner_glbs, touch_tol, sweep_steps, None)
}

/// Conservative world AABB enclosing all 8 corners of `b` transformed by `xf`.
#[inline]
fn transformed_aabb(b: &Aabb, xf: glam::DMat4) -> Aabb {
    if !b.is_valid() {
        return Aabb::empty();
    }
    let mut out = Aabb::empty();
    for ix in [b.min[0], b.max[0]] {
        for iy in [b.min[1], b.max[1]] {
            for iz in [b.min[2], b.max[2]] {
                out.expand_point(xf.transform_point3(DVec3::new(ix, iy, iz)));
            }
        }
    }
    out
}

/// In-memory entrypoint sharing an already-parsed `LoadedGlbScene` (+ BVHs) and an optional
/// content-addressed per-mesh verification cache.
pub fn verify_geometry_scene(
    scene: &LoadedGlbScene,
    solved: &SolvedBlueprint,
    partner_glbs: &[&Path],
    touch_tol: Option<f64>,
    sweep_steps: usize,
    mut cache: Option<&mut VerifyMeshCache>,
) -> Result<GeoVerifyReport> {
    let scale_from_m = 1.0 / solved.units.to_meters();
    let owned_meshes = scene.meshes_at_scale(scale_from_m);
    let meshes: &[TriMesh] = owned_meshes.as_ref();
    let doc = &scene.doc;
    let buffers = &scene.buffers;
    let glb_sha256 = scene.glb_sha256.clone();
    let total_tris: usize = meshes.iter().map(|m| m.tris.len()).sum();
    let mesh_hashes: Vec<String> = if cache.is_some() {
        meshes.iter().map(TriMesh::content_sha256).collect()
    } else {
        Vec::new()
    };

    let mut defects = Vec::new();
    let mut watertight_meshes = 0usize;
    let mut thin_organic_meshes = 0usize;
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
            let tmp = crate::mesh::TriMesh::without_bvh(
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

    let is_organic_cat = matches!(
        solved.category.to_ascii_lowercase().as_str(),
        "creature" | "character" | "living" | "botanical"
    );
    let is_organic_thin_layer = |m: &crate::mesh::TriMesh| -> bool {
        let nl = m.name.to_ascii_lowercase();
        let ml = m.material_name.to_ascii_lowercase();
        const KEYS: &[&str] = &[
            "fur_shell",
            "furshell",
            "hair_card",
            "hair_shell",
            "feather",
            "plumage",
            "wing_card",
            "tail_card",
            "fin",
            "crest",
            "eyelid",
            "whisker",
            "leaf",
            "leaves",
            "frond",
            "petal",
            "foliage",
        ];
        KEYS.iter().any(|k| nl.contains(k) || ml.contains(k))
    };

    // 1. Watertightness & Manifold & Reversed-Winding & Craftsmanship Sharp-Edge Ratio
    for (mi, m) in meshes.iter().enumerate() {
        let cached_geo = if let Some(c) = cache.as_deref_mut() {
            let key = &mesh_hashes[mi];
            if let Some(hit) = c.mesh_geo.get(key) {
                c.hits += 1;
                hit.clone()
            } else {
                c.misses += 1;
                let computed = compute_mesh_geo_receipt(m);
                c.mesh_geo.insert(key.clone(), computed.clone());
                computed
            }
        } else {
            compute_mesh_geo_receipt(m)
        };
        let st = &cached_geo.topo;
        let group_ok = node_group_watertight
            .get(&m.node_name)
            .copied()
            .unwrap_or(false);
        let thin_organic_ok = is_organic_cat
            && is_organic_thin_layer(m)
            && st.non_manifold_edges == 0
            && st.nan_verts == 0;
        if st.watertight || group_ok {
            watertight_meshes += 1;
        } else if thin_organic_ok {
            thin_organic_meshes += 1;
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
                suggestion: Some(format!(
                    "Inspect boolean seam or oversized bevel on '{}' (run `sculta eval --strict`); prefer watertight kit helpers (`bd_rbox`, `bd_shell_box`) and ensure cutter extends >= 0.5 {} past wall faces.",
                    m.name,
                    solved.units.label()
                )),
            });
        }
        if cached_geo.valid_tris > 0
            && (cached_geo.reversed_tris as f64 / cached_geo.valid_tris as f64) > 0.05
        {
            defects.push(GeoDefect {
                severity: "P0".to_string(),
                category: "reversed_winding".to_string(),
                part: m.name.clone(),
                message: format!(
                    "{}/{} triangles ({:.1}%) have geometric winding opposite to vertex normals",
                    cached_geo.reversed_tris,
                    cached_geo.valid_tris,
                    (cached_geo.reversed_tris as f64 / cached_geo.valid_tris as f64) * 100.0
                ),
                value: Some(cached_geo.reversed_tris as f64),
                location: None,
                suggestion: Some(format!(
                    "Fix negative-scale mirror or inverted loft ring order on '{}' in Sculta and apply `| smooth(36)`.",
                    m.name
                )),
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
                        suggestion: Some(format!(
                            "Add `| bevel(all, {:.2}, segs=2)` (or use `bd_rbox`/`bd_shell_box`) on '{}'.",
                            solved.parts[pi].min_bevel.unwrap_or(0.3).max(0.25),
                            m.name
                        )),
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

    let joint_part_ids: std::collections::HashSet<&str> = solved
        .joints
        .iter()
        .flat_map(|j| j.part_ids.iter().map(|s| s.as_str()))
        .collect();

    // Precompute transitive static support paths to grounded/internal anchors ONCE across all meshes
    // so stationary support is validated independently of within-layer connectivity (catching both
    // floating singletons and internally-connected airborne pairs).
    let support_tol = (1.0e-3_f64 / solved.units.to_meters()).max(tol);
    let mut supported = vec![false; meshes.len()];
    let mut support_queue = std::collections::VecDeque::new();
    for (mi, ma) in meshes.iter().enumerate() {
        let is_internal = mesh_to_part[mi]
            .map(|pi| solved.parts[pi].role == PartRole::Internal)
            .unwrap_or(false);
        let is_grounded = ma.aabb.min[1].abs() <= support_tol;
        if is_internal || is_grounded {
            supported[mi] = true;
            support_queue.push_back(mi);
        }
    }
    let has_support_anchor = !support_queue.is_empty();
    while let Some(cur) = support_queue.pop_front() {
        let ma = &meshes[cur];
        for (mj, mb) in meshes.iter().enumerate() {
            if supported[mj] {
                continue;
            }
            if !ma.aabb.expanded_by(support_tol).overlaps(&mb.aabb) {
                continue;
            }
            if meshes_min_distance(ma, mb, support_tol + 1e-3) <= support_tol {
                supported[mj] = true;
                support_queue.push_back(mj);
            }
        }
    }

    let mut layer_connectivity = Vec::new();
    for (layer, idxs) in &layer_groups {
        let is_moving_layer = idxs.iter().any(|&mi| {
            mesh_to_part[mi]
                .map(|pi| joint_part_ids.contains(solved.parts[pi].id.as_str()))
                .unwrap_or(false)
        });
        let comp_indices: Vec<Vec<usize>> = if idxs.len() <= 1 {
            if idxs.is_empty() { Vec::new() } else { vec![idxs.clone()] }
        } else {
            let mut uf = UnionFind::new(idxs.len());
            let tol_bits = tol.to_bits();
            for a in 0..idxs.len() {
                for b in (a + 1)..idxs.len() {
                    let ma = &meshes[idxs[a]];
                    let mb = &meshes[idxs[b]];
                    if !ma.aabb.expanded_by(tol).overlaps(&mb.aabb) {
                        continue;
                    }
                    let touches = if let Some(c) = cache.as_deref_mut() {
                        let key = VerifyMeshCache::canonical_pair_key(
                            &mesh_hashes[idxs[a]],
                            &mesh_hashes[idxs[b]],
                            tol_bits,
                        );
                        if let Some(&hit) = c.cc_touch.get(&key) {
                            c.hits += 1;
                            hit
                        } else {
                            c.misses += 1;
                            let val = meshes_min_distance(ma, mb, tol + 1e-3) <= tol;
                            c.cc_touch.insert(key, val);
                            val
                        }
                    } else {
                        meshes_min_distance(ma, mb, tol + 1e-3) <= tol
                    };
                    if touches {
                        uf.union(a, b);
                    }
                }
            }
            let mut comps: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for (i, &mi) in idxs.iter().enumerate() {
                comps.entry(uf.find(i)).or_default().push(mi);
            }
            comps.into_values().collect()
        };
        let n_comp = comp_indices.len();
        let requires_grounding = solved
            .constraints
            .iter()
            .any(|c| c.kind.eq_ignore_ascii_case("grounded"));
        // Moving kinematic layers must stay strictly self-connected (CC = 1 within the layer).
        // Stationary layers are validated by static support reachability back to a grounded or
        // internal anchor whenever any anchor exists OR the blueprint is in grounded mode
        // (so seated multi-port groups pass while airborne singletons, pairs, and anchorless
        // floating grounded scenes all fail cleanly).
        let passed = if is_moving_layer {
            n_comp <= 1
        } else if has_support_anchor || requires_grounding {
            comp_indices.iter().all(|grp| grp.iter().any(|&mi| supported[mi]))
        } else {
            n_comp <= 1
        };
        let groups: Vec<Vec<String>> = comp_indices
            .iter()
            .map(|g| g.iter().map(|&mi| meshes[mi].name.clone()).collect())
            .collect();
        if !passed {
            // Compute exact closest pair and gap between disconnected groups so the fix is 1-shot.
            let mut best_gap = f64::INFINITY;
            let mut best_pair: Option<(String, String)> = None;
            for gi in 0..comp_indices.len() {
                for gj in (gi + 1)..comp_indices.len() {
                    for &mi in &comp_indices[gi] {
                        for &mj in &comp_indices[gj] {
                            let d = meshes_min_distance(&meshes[mi], &meshes[mj], 50.0);
                            if d < best_gap {
                                best_gap = d;
                                best_pair = Some((meshes[mi].name.clone(), meshes[mj].name.clone()));
                            }
                        }
                    }
                }
            }
            let defect_msg = if n_comp == 1 && !is_moving_layer {
                format!(
                    "stationary layer {layer:?} (CC=1) lacks a static support path to a grounded or internal anchor (support_tol={support_tol:.3}): {:?}",
                    groups
                )
            } else {
                format!(
                    "layer {layer:?} has CC={n_comp} detached component groups (touch_tol={tol:.3}): {:?}",
                    groups
                )
            };
            let fix_hint = if n_comp == 1 && !is_moving_layer {
                format!(
                    "Seat or bridge stationary layer {layer:?} to a grounded (y=0) or internal support within {support_tol:.3} {}.",
                    solved.units.label()
                )
            } else if let Some((a, b)) = best_pair {
                if best_gap.is_finite() {
                    format!(
                        "Either seat/bridge '{a}' and '{b}' within {tol:.2} {u} (closest gap is {best_gap:.2} {u}), OR assign independent sub-assemblies to distinct `layer` names in .bp.toml (e.g. `layer = \"{layer}_left\"`, `layer = \"{layer}_right\"`).",
                        u = solved.units.label()
                    )
                } else {
                    format!(
                        "Groups {:?} are >50 {} apart — move intentionally separate sub-assemblies to distinct `layer` names in .bp.toml.",
                        groups,
                        solved.units.label()
                    )
                }
            } else {
                format!("Seat/bridge detached parts in layer {layer:?} within {tol:.2} {} or split into distinct `layer` values.", solved.units.label())
            };
            defects.push(GeoDefect {
                severity: "P0".to_string(),
                category: "floating_parts".to_string(),
                part: layer.clone(),
                message: defect_msg,
                value: Some(n_comp as f64),
                location: None,
                suggestion: Some(fix_hint),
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
    let plane_tol: f64 = match solved.units {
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
    let plane_tol_bits = plane_tol.to_bits();
    for a in 0..meshes.len() {
        for b in (a + 1)..meshes.len() {
            if meshes[a].material_name == meshes[b].material_name
                && meshes[a].node_name == meshes[b].node_name
            {
                continue;
            }
            if is_organic_cat
                && (is_organic_thin_layer(&meshes[a]) || is_organic_thin_layer(&meshes[b]))
            {
                continue;
            }
            if !meshes[a].aabb.expanded_by(plane_tol).overlaps(&meshes[b].aabb) {
                continue;
            }
            let area = if let Some(c) = cache.as_deref_mut() {
                let key = VerifyMeshCache::canonical_pair_key(
                    &mesh_hashes[a],
                    &mesh_hashes[b],
                    plane_tol_bits,
                );
                if let Some(&hit) = c.zfight_area.get(&key) {
                    c.hits += 1;
                    hit
                } else {
                    c.misses += 1;
                    let val = coplanar_zfight_area(&meshes[a], &meshes[b], plane_tol);
                    c.zfight_area.insert(key, val);
                    val
                }
            } else {
                coplanar_zfight_area(&meshes[a], &meshes[b], plane_tol)
            };
            if area > area_fail_tol {
                zfight_total_area += area;
                // Identify the thinnest overlap axis of the two AABBs to suggest exact normal offset direction.
                let ov_min = DVec3::from_array(meshes[a].aabb.min)
                    .max(DVec3::from_array(meshes[b].aabb.min));
                let ov_max = DVec3::from_array(meshes[a].aabb.max)
                    .min(DVec3::from_array(meshes[b].aabb.max));
                let ov_sz = (ov_max - ov_min).max(DVec3::ZERO);
                let ov_mid = (ov_min + ov_max) * 0.5;
                let (axis, coord) = if ov_sz.x <= ov_sz.y && ov_sz.x <= ov_sz.z {
                    ("X", ov_mid.x)
                } else if ov_sz.y <= ov_sz.z {
                    ("Y", ov_mid.y)
                } else {
                    ("Z", ov_mid.z)
                };
                let rec_offset = match solved.units {
                    crate::schema::Units::Mm => 0.12,
                    crate::schema::Units::Cm => 0.012,
                    crate::schema::Units::M => 0.001,
                };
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
                    location: Some([round3(ov_mid.x), round3(ov_mid.y), round3(ov_mid.z)]),
                    suggestion: Some(format!(
                        "Inset or offset '{}' or '{}' by >= {:.2} {} along {} (coplanar faces meet near {}={:.2} {}), or boolean-subtract one from the other.",
                        meshes[a].name,
                        meshes[b].name,
                        rec_offset,
                        solved.units.label(),
                        axis,
                        axis,
                        coord,
                        solved.units.label()
                    )),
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
                        suggestion: Some(format!(
                            "Shrink or shift internal mesh '{}' inward by >= {:.2} {} away from ({:.2}, {:.2}, {:.2}) so it stays inside the outer shell.",
                            m.name,
                            worst_out + env_pad,
                            solved.units.label(),
                            worst_v.x,
                            worst_v.y,
                            worst_v.z
                        )),
                    });
                }
            }
        }
    }

    // 5. Continuous Swept-Motion Real-Mesh Collision Check
    // Validate acyclic joint hierarchy cleanly (fail loudly on cycles or missing parent joints; no silent depth cap).
    let mut joint_depth: Vec<usize> = vec![0; solved.joints.len()];
    for (ji, j) in solved.joints.iter().enumerate() {
        let mut d = 0usize;
        let mut cur_p = j.parent_joint.as_deref();
        let mut seen: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        seen.insert(j.id.as_str());
        while let Some(pid_j) = cur_p {
            if !seen.insert(pid_j) {
                anyhow::bail!(
                    "kinematic cycle detected in [[joints]] hierarchy involving {:?} -> {:?}",
                    j.id,
                    pid_j
                );
            }
            d += 1;
            let parent = solved.joints.iter().find(|x| x.id == pid_j).ok_or_else(|| {
                anyhow::anyhow!(
                    "joint {:?} references unknown parent_joint {:?}",
                    j.id,
                    pid_j
                )
            })?;
            cur_p = parent.parent_joint.as_deref();
        }
        joint_depth[ji] = d;
    }
    let descendant_joint_indices = |root_ji: usize| -> Vec<usize> {
        let mut out = vec![root_ji];
        let mut frontier = vec![solved.joints[root_ji].id.as_str()];
        while let Some(pid) = frontier.pop() {
            for (ci, cj) in solved.joints.iter().enumerate() {
                if cj.parent_joint.as_deref() == Some(pid) && !out.contains(&ci) {
                    out.push(ci);
                    frontier.push(cj.id.as_str());
                }
            }
        }
        out
    };

    // Unified ownership, rest joint values, and composed transforms shared across §5 and §5b so
    // nonzero initial poses (`initial != 0`) and descendant rest offsets use one coordinate frame.
    let mut mesh_owner_joint: Vec<Option<usize>> = vec![None; meshes.len()];
    let mut joint_order: Vec<usize> = (0..solved.joints.len()).collect();
    joint_order.sort_by_key(|&ji| joint_depth[ji]);
    for ji in joint_order {
        for pid in &solved.joints[ji].part_ids {
            if let Some(list) = part_to_meshes.get(pid) {
                for &mi in list {
                    mesh_owner_joint[mi] = Some(ji);
                }
            }
        }
    }
    let mut joint_mesh_map: Vec<Vec<usize>> = vec![Vec::new(); solved.joints.len()];
    for (mi, owner) in mesh_owner_joint.iter().enumerate() {
        if let Some(ji) = *owner {
            joint_mesh_map[ji].push(mi);
        }
    }

    let j_rest: Vec<f64> = solved
        .joints
        .iter()
        .map(crate::animate::joint_rest_value)
        .collect();

    let compose_joint_xfs = |vals: &[f64]| -> Result<Vec<glam::DMat4>> {
        let mut out = Vec::with_capacity(solved.joints.len());
        for (ji, j) in solved.joints.iter().enumerate() {
            let mut xf = j.transform_at(vals[ji]);
            let mut cur_parent = j.parent_joint.as_deref();
            let mut seen: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
            seen.insert(j.id.as_str());
            while let Some(pid_j) = cur_parent {
                if !seen.insert(pid_j) {
                    anyhow::bail!(
                        "kinematic cycle while composing joint {:?} -> {:?}",
                        j.id,
                        pid_j
                    );
                }
                let pidx = solved
                    .joints
                    .iter()
                    .position(|x| x.id == pid_j)
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "joint {:?} references unknown parent_joint {:?}",
                            j.id,
                            pid_j
                        )
                    })?;
                xf = solved.joints[pidx].transform_at(vals[pidx]) * xf;
                cur_parent = solved.joints[pidx].parent_joint.as_deref();
            }
            out.push(xf);
        }
        Ok(out)
    };
    let mat_diff = |a: glam::DMat4, b: glam::DMat4| -> f64 {
        a.to_cols_array()
            .iter()
            .zip(b.to_cols_array().iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max)
    };
    let j_rest_xfs = compose_joint_xfs(&j_rest)?;
    let rest_meshes: Vec<crate::mesh::TriMesh> = meshes
        .iter()
        .enumerate()
        .map(|(mi, m)| match mesh_owner_joint[mi] {
            Some(ji) if mat_diff(j_rest_xfs[ji], glam::DMat4::IDENTITY) > 1e-7 => {
                m.transformed(j_rest_xfs[ji])
            }
            _ => m.clone(),
        })
        .collect();
    let rest_mesh_hashes: Vec<String> = rest_meshes.iter().map(|m| m.content_sha256()).collect();

    // Precompute per-joint explicitly restricted obstacle sets (when `obstacles = [...]` is set).
    let mut joint_allowed_obs: Vec<Option<std::collections::BTreeSet<usize>>> =
        vec![None; solved.joints.len()];
    for (ji, j) in solved.joints.iter().enumerate() {
        if !j.obstacles.is_empty() {
            let mut set = std::collections::BTreeSet::new();
            for oid in &j.obstacles {
                if let Some(list) = part_to_meshes.get(oid) {
                    set.extend(list.iter().copied());
                }
            }
            joint_allowed_obs[ji] = Some(set);
        }
    }

    let mut sweep_checks = Vec::new();
    // Exact physical tolerances (`0.06 mm` collision epsilon, `0.20 mm` rest-contact deepening)
    // expressed consistently in blueprint units across `mm`, `cm`, and `m`.
    let to_mm = solved.units.to_mm();
    let collide_eps: f64 = 0.06 / to_mm;
    let deepen_tol: f64 = 0.20 / to_mm;
    let steps = sweep_steps.max(12);
    for (ji, j) in solved.joints.iter().enumerate() {
        // Carry both direct `j.part_ids` AND all transitive child-joint `part_ids`.
        let carried_joints = descendant_joint_indices(ji);
        let mut moving_idxs = Vec::new();
        for cji in &carried_joints {
            for pid in &solved.joints[*cji].part_ids {
                if let Some(list) = part_to_meshes.get(pid) {
                    moving_idxs.extend(list.iter().copied());
                }
            }
        }
        moving_idxs.sort_unstable();
        moving_idxs.dedup();

        let mut obs_idxs = Vec::new();
        if let Some(ref allowed) = joint_allowed_obs[ji] {
            for &mi in allowed {
                if !moving_idxs.contains(&mi) {
                    obs_idxs.push(mi);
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

        // Precompute full composed joint transforms at every step so descendant child meshes
        // keep their rest pose (`j_rest[cji]`) AND parent gate overrides in one unified frame.
        let mut step_vals_and_xfs: Vec<(f64, Vec<glam::DMat4>)> = Vec::with_capacity(steps + 1);
        for s in 0..=steps {
            let val = j.range[0] + (j.range[1] - j.range[0]) * (s as f64 / steps as f64);
            let mut vals = j_rest.clone();
            vals[ji] = val;
            if let Some(ref gate_id) = j.driven_by.as_ref().and_then(|d| d.gate_joint.clone()) {
                if let Some(pidx) = solved.joints.iter().position(|x| x.id == *gate_id) {
                    vals[pidx] = j
                        .driven_by
                        .as_ref()
                        .and_then(|d| d.gate_min)
                        .unwrap_or(solved.joints[pidx].range[1]);
                }
            }
            let xfs = compose_joint_xfs(&vals)?;
            step_vals_and_xfs.push((val, xfs));
        }

        let owner_for_moving = |mi: usize| -> usize {
            mesh_owner_joint[mi]
                .filter(|owner| carried_joints.contains(owner))
                .unwrap_or(ji)
        };

        if let Some(c) = cache.as_deref_mut() {
            let mut best: Option<(usize, usize, usize, f64, [f64; 3])> = None;
            let mut dirty_pairs_by_moving: Vec<(usize, usize, usize, Vec<(usize, usize, String)>)> =
                Vec::new();

            for (mi_pos, &mi) in moving_idxs.iter().enumerate() {
                let owner_ji = owner_for_moving(mi);
                let mut kh = crate::digest::Sha256::new();
                kh.update(b"sweep-kin-v4:");
                kh.update(&(steps as u64).to_le_bytes());
                kh.update(&collide_eps.to_bits().to_le_bytes());
                for (val, xfs) in &step_vals_and_xfs {
                    kh.update(&val.to_bits().to_le_bytes());
                    for f in xfs[owner_ji].to_cols_array() {
                        kh.update(&f.to_bits().to_le_bytes());
                    }
                }
                let kin_hash = kh.finish_hex();

                let mut uncached_obs = Vec::new();
                for (oi_pos, &oi) in obs_idxs.iter().enumerate() {
                    let pkey = VerifyMeshCache::ordered_pair_key(
                        &mesh_hashes[mi],
                        &rest_mesh_hashes[oi],
                        &kin_hash,
                    );
                    if let Some(cached_hit) = c.sweep_pair.get(&pkey) {
                        c.hits += 1;
                        if let Some(h) = cached_hit {
                            let cand = (h.step_idx, mi_pos, oi_pos, h.state, h.point);
                            if best.map(|b| (cand.0, cand.1, cand.2) < (b.0, b.1, b.2)).unwrap_or(true) {
                                best = Some(cand);
                            }
                        }
                    } else {
                        c.misses += 1;
                        uncached_obs.push((oi_pos, oi, pkey));
                    }
                }
                if !uncached_obs.is_empty() {
                    dirty_pairs_by_moving.push((mi_pos, mi, owner_ji, uncached_obs));
                }
            }

            for (mi_pos, mi, owner_ji, uncached_obs) in dirty_pairs_by_moving {
                let mut pair_hits: Vec<Option<CachedSweepHit>> = vec![None; uncached_obs.len()];
                let mut remaining = uncached_obs.len();
                for (s, (val, xfs)) in step_vals_and_xfs.iter().enumerate() {
                    if remaining == 0 {
                        break;
                    }
                    let moved_aabb = transformed_aabb(&meshes[mi].aabb, xfs[owner_ji]).expanded_by(collide_eps);
                    let any_overlap = uncached_obs.iter().enumerate().any(|(slot, &(_, oi, _))| {
                        pair_hits[slot].is_none() && moved_aabb.overlaps(&rest_meshes[oi].aabb)
                    });
                    if !any_overlap {
                        continue;
                    }
                    let moved = meshes[mi].transformed(xfs[owner_ji]);
                    for (slot, &(oi_pos, oi, _)) in uncached_obs.iter().enumerate() {
                        if pair_hits[slot].is_some() || !moved_aabb.overlaps(&rest_meshes[oi].aabb) {
                            continue;
                        }
                        if let Some(pen) = meshes_penetration(&moved, &rest_meshes[oi], collide_eps) {
                            let pt = [round3(pen.point.x), round3(pen.point.y), round3(pen.point.z)];
                            let st = round3(*val);
                            pair_hits[slot] = Some(CachedSweepHit {
                                step_idx: s,
                                state: st,
                                point: pt,
                            });
                            remaining -= 1;
                            let cand = (s, mi_pos, oi_pos, st, pt);
                            if best.map(|b| (cand.0, cand.1, cand.2) < (b.0, b.1, b.2)).unwrap_or(true) {
                                best = Some(cand);
                            }
                        }
                    }
                }
                for ((_, _, pkey), hit) in uncached_obs.into_iter().zip(pair_hits) {
                    c.sweep_pair.insert(pkey, hit);
                }
            }

            if let Some((_, mi_pos, oi_pos, st, pt)) = best {
                first_state = Some(st);
                first_pair = Some(format!(
                    "{} vs {}",
                    meshes[moving_idxs[mi_pos]].name, meshes[obs_idxs[oi_pos]].name
                ));
                first_pt = Some(pt);
            }
        } else {
            'sweep: for (val, xfs) in &step_vals_and_xfs {
                for &mi in &moving_idxs {
                    let owner_ji = owner_for_moving(mi);
                    let moved_aabb = transformed_aabb(&meshes[mi].aabb, xfs[owner_ji]).expanded_by(collide_eps);
                    if !obs_idxs.iter().any(|&oi| moved_aabb.overlaps(&rest_meshes[oi].aabb)) {
                        continue;
                    }
                    let moved = meshes[mi].transformed(xfs[owner_ji]);
                    for &oi in &obs_idxs {
                        if !moved_aabb.overlaps(&rest_meshes[oi].aabb) {
                            continue;
                        }
                        if let Some(pen) = meshes_penetration(&moved, &rest_meshes[oi], collide_eps) {
                            first_state = Some(round3(*val));
                            first_pair = Some(format!("{} vs {}", meshes[mi].name, meshes[oi].name));
                            first_pt = Some([round3(pen.point.x), round3(pen.point.y), round3(pen.point.z)]);
                            break 'sweep;
                        }
                    }
                }
            }
        }

        let passed = first_state.is_none();
        if !passed {
            let pt_str = first_pt
                .map(|p| format!("({:.2}, {:.2}, {:.2}) {}", p[0], p[1], p[2], solved.units.label()))
                .unwrap_or_else(|| "contact point".to_string());
            let pair_str = first_pair.as_deref().unwrap_or("moving vs obstacle");
            let state_str = first_state
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "?".to_string());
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
                suggestion: Some(format!(
                    "At {}={state_str}, {pair_str} collides near {pt_str}. Preserve the requested travel and attachment of {:?}. Adjust the interfering surface or pivot and check again.",
                    j.id, j.id
                )),
            });
        }
        // Restrict each explicit margin to its declared pairs. A joint's
        // implicit default clearance must not turn intended mates into errors.
        let mut gap_failure = None;
        let mut gap_coverage = None;
        let tol = 1e-5 / to_mm;
        'rules: for rule in solved
            .sweep_requirements
            .iter()
            .filter(|r| r.joint == j.id && r.min_gap > 0.)
        {
            let axial = j.kind == crate::schema::JointKind::Slide;
            let coverage = if axial {
                "bounded_translation"
            } else {
                "bounded_rotation"
            };
            gap_coverage = Some(coverage.to_owned());
            if moving_idxs.is_empty() {
                gap_failure = Some(ClearanceWitness {
                    pair: j.id.clone(),
                    required: rule.min_gap,
                    state: None,
                    measured_gap: None,
                    coverage: "missing_moving_geometry".into(),
                });
                break;
            }
            for id in &rule.obstacles {
                if j.part_ids.contains(id) {
                    continue;
                }
                let Some(obs) = part_to_meshes.get(id) else {
                    gap_failure = Some(ClearanceWitness {
                        pair: format!("{} vs {id}", j.id),
                        required: rule.min_gap,
                        state: None,
                        measured_gap: None,
                        coverage: "missing_obstacle".into(),
                    });
                    break 'rules;
                };
                for &mi in &moving_idxs {
                    let owner = owner_for_moving(mi);
                    for &oi in obs {
                        if moving_idxs.contains(&oi) {
                            continue;
                        }
                        let target = &rest_meshes[oi];
                        let problem = if axial {
                            check_translation(
                                &meshes[mi],
                                target,
                                step_vals_and_xfs[0].1[owner],
                                step_vals_and_xfs[steps].1[owner],
                                j.range,
                                rule.min_gap,
                                tol,
                            )
                            .err()
                        } else {
                            let parent = j
                                .parent_joint
                                .as_deref()
                                .and_then(|id| {
                                    solved.joints.iter().position(|joint| joint.id == id)
                                })
                                .map(|idx| step_vals_and_xfs[0].1[idx])
                                .unwrap_or(glam::DMat4::IDENTITY);
                            check_rotation(
                                &meshes[mi],
                                target,
                                j,
                                parent,
                                step_vals_and_xfs[0].1[owner],
                                rule.min_gap,
                                tol,
                            )
                            .err()
                        };
                        if let Some((state, measured_gap)) = problem {
                            gap_failure = Some(ClearanceWitness {
                                pair: format!("{} vs {}", meshes[mi].node_name, target.node_name),
                                required: rule.min_gap,
                                state: Some(state),
                                measured_gap,
                                coverage: coverage.into(),
                            });
                            break 'rules;
                        }
                    }
                }
            }
        }
        if let Some(failure) = gap_failure.as_ref().filter(|_| first_state.is_none()) {
            let desc = match failure.measured_gap {
                Some(d) => format!("gap {d:.6}"),
                None => "clearance unverified".to_string(),
            };
            defects.push(GeoDefect {
                severity:"P0".into(),category:"swept_clearance".into(),part:j.id.clone(),
                message:format!("{} at {:?} for {} requires at least {:.6} {}",desc,failure.state,failure.pair,failure.required,solved.units.label()),
                value:failure.measured_gap,location:None,
                suggestion:Some("Preserve the joint range and fix the limiting geometry, then recheck the full stroke.".into())
            });
        }
        sweep_checks.push(SweepMeshCheck {
            clearance_coverage: gap_coverage,
            passed: passed && gap_failure.is_none(),
            clearance_failure: gap_failure,
            joint_id: j.id.clone(),
            steps,
            moving_meshes: moving_idxs.len(),
            obstacle_meshes: obs_idxs.len(),
            first_collision_state: first_state,
            first_collision_pair: first_pair,
            first_collision_point: first_pt,
        });
    }

    // 5b. Composed Sequence Pose Collision Audit (single-joint, multi-joint & hierarchical)
    // Evaluates full composed joint poses against unified `rest_meshes` (including root-vs-static
    // new contacts, parent-carried children, rapid pulses, and deepening rest contacts).
    if !solved.sequences.is_empty() && !solved.joints.is_empty() {
        // Measure rest-pose penetration depth in unified `rest_meshes` coordinates (`Some((sep_lb, surf_lb))`
        // only when strictly watertight closed, unambiguous, and conservatively bounded).
        let mut rest_pen_depth: BTreeMap<(usize, usize), (f64, Option<f64>)> = BTreeMap::new();
        for i in 0..rest_meshes.len() {
            for k in (i + 1)..rest_meshes.len() {
                if mesh_owner_joint[i] == mesh_owner_joint[k] {
                    continue;
                }
                if !rest_meshes[i].aabb.overlaps(&rest_meshes[k].aabb) {
                    continue;
                }
                if let Some(pen) = meshes_penetration(&rest_meshes[i], &rest_meshes[k], collide_eps) {
                    if let (Some(d), Some(_), true, false, false) = (
                        pen.measured_depth,
                        pen.depth_upper_bound,
                        pen.both_closed,
                        pen.depth_ambiguous,
                        pen.truncated,
                    ) {
                        rest_pen_depth.insert((i, k), (d, pen.surface_depth_lb));
                    }
                }
            }
        }

        for seq in &solved.sequences {
            let distinct_joints: std::collections::BTreeSet<&str> =
                seq.steps.iter().map(|s| s.joint.as_str()).collect();
            if distinct_joints.is_empty() {
                continue;
            }
            // Audit BOTH:
            // 1. Exact emitted glTF animation timestamps (`animate::sequence_emitted_times`),
            //    preserving exact `driven_by` gear/step/gate behavior on exported keyframes.
            // 2. Dense transition & short-pulse timestamps evaluated with the EXACT SAME
            //    `animate::evaluate_sequence_samples` curve & driven_by evaluator.
            let dur = seq.duration_s.max(0.05);
            let emitted_ts: Vec<f64> = crate::animate::sequence_emitted_times(seq)
                .into_iter()
                .map(|t| t as f64)
                .collect();
            let mut dense_ts = emitted_ts.clone();
            for st in &seq.steps {
                let s_dur = st.duration_s.max(0.005);
                for frac in [0.0, 0.25, 0.5, 0.75, 1.0] {
                    let ts = (st.start_s + s_dur * frac).clamp(0.0, dur);
                    dense_ts.push(ts);
                }
            }
            dense_ts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            dense_ts.dedup_by(|a, b| (*a - *b).abs() < 0.002);

            let emitted_series =
                crate::animate::evaluate_sequence_samples(seq, &solved.joints, &emitted_ts);
            let dense_series =
                crate::animate::evaluate_sequence_samples(seq, &solved.joints, &dense_ts);

            let mut timelines: Vec<(&[f64], &BTreeMap<String, Vec<f64>>)> = Vec::with_capacity(2);
            timelines.push((&emitted_ts, &emitted_series));
            timelines.push((&dense_ts, &dense_series));

            let mut seq_hit: Option<(f64, String, [f64; 3], Option<(f64, f64)>)> = None;
            'seq_loop: for (ts_list, series) in timelines {
                for (fi, &t) in ts_list.iter().enumerate() {
                    if t <= 1e-6 {
                        continue;
                    }
                    let j_vals: Vec<f64> = solved
                        .joints
                        .iter()
                        .enumerate()
                        .map(|(ji, j)| {
                            series
                                .get(&j.id)
                                .and_then(|v| v.get(fi))
                                .copied()
                                .unwrap_or(j_rest[ji])
                        })
                        .collect();

                    // Compose per-joint hierarchical world transforms (includes parent-carried children!)
                    let j_xfs = compose_joint_xfs(&j_vals)?;

                    // Precompute which joint slots moved relative to rest and which (slot_a, slot_b)
                    // pairs changed their relative transform (slot `n_joints` = stationary/unowned).
                    let n_joints = solved.joints.len();
                    let n_slots = n_joints + 1;
                    let mut slot_cur = Vec::with_capacity(n_slots);
                    let mut slot_cur_inv = Vec::with_capacity(n_slots);
                    let mut slot_rest = Vec::with_capacity(n_slots);
                    let mut slot_rest_inv = Vec::with_capacity(n_slots);
                    let mut joint_world_moved = vec![false; n_joints];
                    for ji in 0..n_joints {
                        slot_cur.push(j_xfs[ji]);
                        slot_cur_inv.push(j_xfs[ji].inverse());
                        slot_rest.push(j_rest_xfs[ji]);
                        slot_rest_inv.push(j_rest_xfs[ji].inverse());
                        joint_world_moved[ji] = mat_diff(j_xfs[ji], j_rest_xfs[ji]) > 1e-5;
                    }
                    slot_cur.push(glam::DMat4::IDENTITY);
                    slot_cur_inv.push(glam::DMat4::IDENTITY);
                    slot_rest.push(glam::DMat4::IDENTITY);
                    slot_rest_inv.push(glam::DMat4::IDENTITY);
                    let mut slot_rel_changed = vec![false; n_slots * n_slots];
                    for sa in 0..n_joints {
                        if !joint_world_moved[sa] {
                            continue;
                        }
                        for sb in 0..n_slots {
                            if sa == sb {
                                continue;
                            }
                            let rel_cur = slot_cur_inv[sa] * slot_cur[sb];
                            let rel_rest = slot_rest_inv[sa] * slot_rest[sb];
                            if mat_diff(rel_cur, rel_rest) > 1e-4 {
                                slot_rel_changed[sa * n_slots + sb] = true;
                            }
                        }
                    }

                    // Compute conservative transformed AABBs first and build full posed TriMeshes
                    // lazily only when two meshes' AABBs actually overlap within `collide_eps`.
                    let mut posed: Vec<Option<_>> = vec![None; meshes.len()];
                    let mut active_moved: Vec<bool> = vec![false; meshes.len()];
                    let mut cur_aabbs: Vec<Aabb> = rest_meshes.iter().map(|m| m.aabb).collect();
                    let mut moved_indices: Vec<usize> = Vec::new();
                    for (ji, mlist) in joint_mesh_map.iter().enumerate() {
                        if joint_world_moved[ji] {
                            for &mi in mlist {
                                active_moved[mi] = true;
                                cur_aabbs[mi] = transformed_aabb(&meshes[mi].aabb, j_xfs[ji]);
                                moved_indices.push(mi);
                            }
                        }
                    }

                    // Check collisions between meshes whose relative transform changed (catching
                    // multi-joint, single-joint, root-vs-static, parent-carried, and deepening contacts).
                    for &i in &moved_indices {
                        let slot_i = mesh_owner_joint[i].unwrap_or(n_joints);
                        let aabb_i = cur_aabbs[i].expanded_by(collide_eps);
                        for k in 0..meshes.len() {
                            if k == i {
                                continue;
                            }
                            if active_moved[k] && k < i {
                                continue;
                            }
                            let slot_k = mesh_owner_joint[k].unwrap_or(n_joints);
                            if slot_i == slot_k || !slot_rel_changed[slot_i * n_slots + slot_k] {
                                continue;
                            }
                            if !aabb_i.overlaps(&cur_aabbs[k]) {
                                continue;
                            }
                            // Honor explicit `obstacles = [...]` restriction on stationary obstacle checks.
                            if !active_moved[k] {
                                if let Some(ji) = mesh_owner_joint[i] {
                                    if let Some(ref allowed) = joint_allowed_obs[ji] {
                                        if !allowed.contains(&k) {
                                            continue;
                                        }
                                    }
                                }
                            }
                            let pair_key = if i < k { (i, k) } else { (k, i) };
                            let r_depth = rest_pen_depth.get(&pair_key).copied();

                            if posed[i].is_none() {
                                posed[i] = Some(meshes[i].transformed(slot_cur[slot_i]));
                            }
                            if active_moved[k] && posed[k].is_none() {
                                posed[k] = Some(meshes[k].transformed(slot_cur[slot_k]));
                            }
                            let ma = posed[i].as_ref().unwrap();
                            let mb = if active_moved[k] {
                                posed[k].as_ref().unwrap()
                            } else {
                                &rest_meshes[k]
                            };
                            if let Some(pen) = meshes_penetration(ma, mb, collide_eps) {
                                let deepened = match (
                                    r_depth,
                                    pen.measured_depth,
                                    pen.depth_upper_bound,
                                    pen.both_closed,
                                    pen.depth_ambiguous,
                                    pen.truncated,
                                ) {
                                    (Some((rd, rsurf)), Some(pd), Some(ub), true, false, false) => {
                                        let sep_ok = ub <= rd + deepen_tol;
                                        let surf_ok = match (pen.surface_depth_ub, rsurf) {
                                            (Some(sub), Some(rs)) => sub <= rs + deepen_tol,
                                            _ => false,
                                        };
                                        if sep_ok && surf_ok {
                                            continue;
                                        }
                                        Some((round3(rd), round3(pd)))
                                    }
                                    (Some((rd, _)), Some(pd), _, _, _, _) => Some((round3(rd), round3(pd))),
                                    _ => None,
                                };
                                seq_hit = Some((
                                    round3(t),
                                    format!("{} vs {}", meshes[i].name, meshes[k].name),
                                    [round3(pen.point.x), round3(pen.point.y), round3(pen.point.z)],
                                    deepened,
                                ));
                                break 'seq_loop;
                            }
                        }
                    }
                }
            }

            if let Some((t_hit, pair, pt, deepened)) = seq_hit {
                let deepen_note = deepened
                    .map(|(r, p)| {
                        format!(
                            " (deepening rest contact from {r:.2} to {p:.2} {})",
                            solved.units.label()
                        )
                    })
                    .unwrap_or_default();
                defects.push(GeoDefect {
                    severity: "P0".to_string(),
                    category: "sequence_collision".to_string(),
                    part: seq.id.clone(),
                    message: format!(
                        "sequence {:?} multi-joint collision at t={t_hit:.2}s ({pair}){deepen_note}",
                        seq.id
                    ),
                    value: Some(t_hit),
                    location: Some(pt),
                    suggestion: Some(format!(
                        "At t={t_hit:.2}s in [[sequences]] id={:?}, {pair} collide near ({:.2}, {:.2}, {:.2}) {}{deepen_note}. Redirect the secondary joint's `axis` (e.g. pull forward/outward instead of into the raised shroud/lid), increase primary clearance travel, or stagger step timings.",
                        seq.id, pt[0], pt[1], pt[2], solved.units.label()
                    )),
                });
            }
        }
    }

    // 6. Craftsmanship: Parting-line gap check between ShellOuter and ShellLid
    let outer_indices: Vec<usize> = meshes
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            mesh_to_part[*i]
                .map(|pi| solved.parts[pi].role == PartRole::ShellOuter)
                .unwrap_or(false)
        })
        .map(|(i, _)| i)
        .collect();
    let lid_indices: Vec<usize> = meshes
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            mesh_to_part[*i]
                .map(|pi| solved.parts[pi].role == PartRole::ShellLid)
                .unwrap_or(false)
        })
        .map(|(i, _)| i)
        .collect();
    let parting_gap_measured = if !outer_indices.is_empty() && !lid_indices.is_empty() {
        let mut min_d = f64::INFINITY;
        let max_q_bits = 5.0_f64.to_bits();
        for &oi in &outer_indices {
            for &li in &lid_indices {
                let d = if let Some(c) = cache.as_deref_mut() {
                    let key = VerifyMeshCache::canonical_pair_key(
                        &mesh_hashes[oi],
                        &mesh_hashes[li],
                        max_q_bits,
                    );
                    if let Some(&hit) = c.parting_dist.get(&key) {
                        c.hits += 1;
                        hit
                    } else {
                        c.misses += 1;
                        let val = meshes_min_distance(&meshes[oi], &meshes[li], 5.0);
                        c.parting_dist.insert(key, val);
                        val
                    }
                } else {
                    meshes_min_distance(&meshes[oi], &meshes[li], 5.0)
                };
                min_d = min_d.min(d);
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
                suggestion: Some(format!(
                    "Separate `shell_lid` and `shell_outer` along the parting plane by 0.15..0.30 {} (e.g. `seam_gap = 0.20`).",
                    solved.units.label()
                )),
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
                suggestion: Some(format!(
                    "Bring `shell_lid` closer to `shell_outer` so resting parting gap is 0.15..0.40 {} (currently {:.3} {}).",
                    solved.units.label(),
                    min_d,
                    solved.units.label()
                )),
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
                    let bp_max = part.aabb.size().x.max(part.aabb.size().y).max(part.aabb.size().z);
                    let act_max = actual.size().x.max(actual.size().y).max(actual.size().z);
                    let ratio = if bp_max > 1e-6 { act_max / bp_max } else { 1.0 };
                    let fix_msg = if (900.0..=1100.0).contains(&ratio) {
                        format!(
                            "Scale is ~1000x too large on {:?} — add `units(\"{}\")` at line 1 of your .sculta file.",
                            part.id,
                            solved.units.label()
                        )
                    } else {
                        format!(
                            "Sync [[parts]] id={:?} `size = [{:.2}, {:.2}, {:.2}]` in .bp.toml, or adjust .sculta dimensions to match blueprint [{:.2}, {:.2}, {:.2}].",
                            part.id,
                            actual.size().x,
                            actual.size().y,
                            actual.size().z,
                            part.aabb.size().x,
                            part.aabb.size().y,
                            part.aabb.size().z
                        )
                    };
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
                        suggestion: Some(fix_msg),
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
                        suggestion: Some(format!(
                            "Add a >= {:.1} {} cylindrical shank to fastener {:?} in .sculta.",
                            min_screw_len,
                            solved.units.label(),
                            part.id
                        )),
                    });
                }
            }
        }
    }

    // 8. Optional Cross-Asset Partner GLB Collision Check
    for partner in partner_glbs {
        let p_meshes = load_glb_meshes(partner, scale_from_m)?;
        for pm in &p_meshes {
            for m in meshes {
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
                        suggestion: Some(format!(
                            "Clear interference between '{}' and partner '{}' near ({:.2}, {:.2}, {:.2}).",
                            m.name, pm.name, hit.x, hit.y, hit.z
                        )),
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
                            suggestion: Some(format!(
                                "Increase separation between `explode_vec` on '{}' and '{}' along the explosion axis.",
                                pa.id, pb.id
                            )),
                        });
                    }
                }
            }
        }
    }

    // 9. Native Gate C: Rig Skin-Weight Normalization, Morph-Target Sanity & Looping-Clip Closure Audit
    let rig_joints: usize = doc.skins().map(|s| s.joints().len()).sum();
    let mut morph_target_count: usize = 0;
    for gmesh in doc.meshes() {
        let mname = gmesh.name().unwrap_or("mesh").to_string();
        for prim in gmesh.primitives() {
            let reader = prim.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));
            if let Some(weights_iter) = reader.read_weights(0) {
                let mut bad_rows = 0usize;
                let mut worst_sum_err = 0.0_f64;
                for w in weights_iter.into_f32() {
                    let vals = [w[0] as f64, w[1] as f64, w[2] as f64, w[3] as f64];
                    if vals.iter().any(|x| !x.is_finite() || *x < -1e-4) {
                        bad_rows += 1;
                        worst_sum_err = 999.0;
                    } else {
                        let s: f64 = vals.iter().sum();
                        let err = (s - 1.0).abs();
                        if err > 0.03 {
                            bad_rows += 1;
                            worst_sum_err = worst_sum_err.max(err);
                        }
                    }
                }
                if bad_rows > 0 {
                    defects.push(GeoDefect {
                        severity: "P0".to_string(),
                        category: "skin_weights_invalid".to_string(),
                        part: mname.clone(),
                        message: format!(
                            "{bad_rows} vertex skin-weight row(s) are non-finite, negative, or unnormalized (max |sum-1|={worst_sum_err:.3})"
                        ),
                        value: Some(round3(worst_sum_err)),
                        location: None,
                        suggestion: Some(format!("Renormalize skin weights on '{mname}' so every vertex weight row sums to 1.0.")),
                    });
                }
            }

            let mut prim_aabb_span = 0.0_f64;
            if let Some(pos_iter) = reader.read_positions() {
                let mut bb = Aabb::empty();
                for p in pos_iter {
                    bb.expand_point(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64));
                }
                let sz = bb.size();
                prim_aabb_span = sz.x.max(sz.y).max(sz.z);
            }

            for (ti, (disp_opt, _, _)) in reader.read_morph_targets().enumerate() {
                morph_target_count += 1;
                if let Some(disp_iter) = disp_opt {
                    let mut nan_count = 0usize;
                    let mut max_delta = 0.0_f64;
                    for d in disp_iter {
                        let v = DVec3::new(d[0] as f64, d[1] as f64, d[2] as f64);
                        if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
                            nan_count += 1;
                        } else {
                            max_delta = max_delta.max(v.length());
                        }
                    }
                    if nan_count > 0 {
                        defects.push(GeoDefect {
                            severity: "P0".to_string(),
                            category: "morph_target_nan".to_string(),
                            part: format!("{mname}:target_{ti}"),
                            message: format!("morph target {ti} has {nan_count} non-finite position deltas"),
                            value: Some(nan_count as f64),
                            location: None,
                            suggestion: Some(format!("Sanitize non-finite deltas in morph target {ti} on '{mname}'.")),
                        });
                    } else if prim_aabb_span > 1e-6 && max_delta > prim_aabb_span * 0.45 {
                        defects.push(GeoDefect {
                            severity: "P1".to_string(),
                            category: "morph_target_extreme".to_string(),
                            part: format!("{mname}:target_{ti}"),
                            message: format!(
                                "morph target {ti} max displacement ({:.2} mm) exceeds 45% of mesh span ({:.2} mm)",
                                max_delta * 1000.0,
                                prim_aabb_span * 1000.0
                            ),
                            value: Some(round3(max_delta * 1000.0)),
                            location: None,
                            suggestion: Some(format!("Clamp morph target {ti} displacement on '{mname}' below 45% of mesh span.")),
                        });
                    }
                }
            }
        }
    }

    if is_organic_cat {
        for anim in doc.animations() {
            let aname = anim.name().unwrap_or("clip").to_string();
            for ch in anim.channels() {
                let reader = ch.reader(|b| buffers.get(b.index()).map(|d| d.0.as_slice()));
                let times: Vec<f32> = match reader.read_inputs() {
                    Some(it) => it.collect(),
                    None => continue,
                };
                if times.len() < 3 || (*times.last().unwrap() - times[0]) < 0.8 {
                    continue;
                }
                if let Some(outputs) = reader.read_outputs() {
                    let open_err = match outputs {
                        gltf::animation::util::ReadOutputs::Rotations(rot) => {
                            let qs: Vec<[f32; 4]> = rot.into_f32().collect();
                            if qs.len() >= 2 {
                                let a = qs[0];
                                let b = qs[qs.len() - 1];
                                let dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]).abs().clamp(0.0, 1.0);
                                let ang = 2.0 * (dot as f64).acos();
                                if ang > 0.05 { Some(("rotation_rad", ang)) } else { None }
                            } else {
                                None
                            }
                        }
                        gltf::animation::util::ReadOutputs::Translations(tr) => {
                            let vs: Vec<[f32; 3]> = tr.collect();
                            if vs.len() >= 2 {
                                let a = DVec3::new(vs[0][0] as f64, vs[0][1] as f64, vs[0][2] as f64);
                                let b = DVec3::new(vs[vs.len() - 1][0] as f64, vs[vs.len() - 1][1] as f64, vs[vs.len() - 1][2] as f64);
                                let d_mm = (b - a).length() * 1000.0;
                                if d_mm > 0.5 { Some(("translation_mm", d_mm)) } else { None }
                            } else {
                                None
                            }
                        }
                        gltf::animation::util::ReadOutputs::MorphTargetWeights(mw) => {
                            let vals: Vec<f32> = mw.into_f32().collect();
                            let stride = vals.len() / times.len();
                            if stride > 0 && times.len() >= 2 {
                                let mut max_d = 0.0_f64;
                                for k in 0..stride {
                                    let a = vals[k] as f64;
                                    let b = vals[(times.len() - 1) * stride + k] as f64;
                                    max_d = max_d.max((b - a).abs());
                                }
                                if max_d > 0.03 { Some(("morph_weight", max_d)) } else { None }
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some((kind, err)) = open_err {
                        defects.push(GeoDefect {
                            severity: "P1".to_string(),
                            category: "animation_loop_open".to_string(),
                            part: format!("{aname}:node_{}", ch.target().node().index()),
                            message: format!(
                                "looping organic clip {:?} has non-matching start/end {} ({:.4})",
                                aname, kind, err
                            ),
                            value: Some(round3(err)),
                            location: None,
                            suggestion: Some(format!("Ensure last keyframe of clip {:?} matches keyframe 0 cleanly for seamless looping.", aname)),
                        });
                        break;
                    }
                }
            }
        }
    }

    let mate_checks = crate::mates::verify_mates_on_meshes(
        meshes,
        &part_to_meshes,
        solved,
        &glb_sha256,
        &mut defects,
    );

    let p0_count = defects.iter().filter(|d| d.severity == "P0").count();
    let p1_count = defects.iter().filter(|d| d.severity == "P1").count();

    Ok(GeoVerifyReport {
        glb_path: scene.glb_path.clone(),
        glb_sha256,
        blueprint_name: solved.name.clone(),
        units: solved.units.label().to_string(),
        mesh_count: meshes.len(),
        total_tris,
        watertight_meshes,
        thin_organic_meshes,
        non_watertight_meshes,
        layer_connectivity,
        zfight_total_area: round3(zfight_total_area),
        sweep_checks,
        mate_checks,
        parting_gap_measured,
        exterior_sharp_edge_ratio,
        blueprint_drift_max: round3(blueprint_drift_max),
        rig_joints,
        morph_target_count,
        p0_count,
        p1_count,
        passed: p0_count == 0,
        defects,
    })
}

fn compute_mesh_geo_receipt(m: &TriMesh) -> CachedMeshGeo {
    let topo = m.topology_stats();
    let mut valid_tris = 0usize;
    let mut reversed_tris = 0usize;
    if !m.normals.is_empty() && m.normals.len() == m.verts.len() && !m.tris.is_empty() {
        for t in &m.tris {
            let v0 = m.verts[t[0]];
            let v1 = m.verts[t[1]];
            let v2 = m.verts[t[2]];
            let fnrm = (v1 - v0).cross(v2 - v0);
            if fnrm.length_squared() < 1e-18 {
                continue;
            }
            let avg_n = m.normals[t[0]] + m.normals[t[1]] + m.normals[t[2]];
            if avg_n.length_squared() < 1e-12 {
                continue;
            }
            valid_tris += 1;
            if fnrm.dot(avg_n) < 0.0 {
                reversed_tris += 1;
            }
        }
    }
    CachedMeshGeo {
        topo,
        valid_tris,
        reversed_tris,
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::parse_blueprint_toml;
    use crate::solve::solve_blueprint;

    fn pack_boxes_glb(boxes: &[(&str, [f32; 3], [f32; 3])]) -> Vec<u8> {
        // Boxes in mm -> convert to glTF meters (/ 1000.0)
        let mut bin = Vec::new();
        let mut bvs = Vec::new();
        let mut accs = Vec::new();
        let mut meshes = Vec::new();
        let mut nodes = Vec::new();
        for (idx, &(name, mn_mm, mx_mm)) in boxes.iter().enumerate() {
            let [x0, y0, z0] = [mn_mm[0] / 1000.0, mn_mm[1] / 1000.0, mn_mm[2] / 1000.0];
            let [x1, y1, z1] = [mx_mm[0] / 1000.0, mx_mm[1] / 1000.0, mx_mm[2] / 1000.0];
            let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
                ([0.0, 0.0, 1.0], [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]),
                ([0.0, 0.0, -1.0], [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]]),
                ([1.0, 0.0, 0.0], [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]]),
                ([-1.0, 0.0, 0.0], [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]]),
                ([0.0, 1.0, 0.0], [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]]),
                ([0.0, -1.0, 0.0], [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]),
            ];
            let mut pos = Vec::new();
            let mut nrm = Vec::new();
            let mut inds: Vec<u16> = Vec::new();
            for (n, vs) in faces {
                let base = (pos.len() / 3) as u16;
                for v in vs {
                    pos.extend_from_slice(&v);
                    nrm.extend_from_slice(&n);
                }
                inds.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
            let p_off = bin.len();
            for f in &pos {
                bin.extend_from_slice(&f.to_le_bytes());
            }
            let p_len = bin.len() - p_off;
            let n_off = bin.len();
            for f in &nrm {
                bin.extend_from_slice(&f.to_le_bytes());
            }
            let n_len = bin.len() - n_off;
            let i_off = bin.len();
            for i in &inds {
                bin.extend_from_slice(&i.to_le_bytes());
            }
            let i_len = bin.len() - i_off;
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let pbv = bvs.len();
            bvs.push(serde_json::json!({"buffer": 0, "byteOffset": p_off, "byteLength": p_len}));
            let nbv = bvs.len();
            bvs.push(serde_json::json!({"buffer": 0, "byteOffset": n_off, "byteLength": n_len}));
            let ibv = bvs.len();
            bvs.push(serde_json::json!({"buffer": 0, "byteOffset": i_off, "byteLength": i_len}));

            let pacc = accs.len();
            accs.push(serde_json::json!({
                "bufferView": pbv, "componentType": 5126, "count": 24, "type": "VEC3",
                "min": [x0, y0, z0], "max": [x1, y1, z1]
            }));
            let nacc = accs.len();
            accs.push(serde_json::json!({
                "bufferView": nbv, "componentType": 5126, "count": 24, "type": "VEC3"
            }));
            let iacc = accs.len();
            accs.push(serde_json::json!({
                "bufferView": ibv, "componentType": 5123, "count": 36, "type": "SCALAR"
            }));
            meshes.push(serde_json::json!({
                "name": name,
                "primitives": [{"attributes": {"POSITION": pacc, "NORMAL": nacc}, "indices": iacc}]
            }));
            nodes.push(serde_json::json!({"name": name, "mesh": idx}));
        }
        let scene_nodes: Vec<usize> = (0..nodes.len()).collect();
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": scene_nodes}],
            "nodes": nodes,
            "meshes": meshes,
            "buffers": [{"byteLength": bin.len()}],
            "bufferViews": bvs,
            "accessors": accs
        });
        let mut jb = serde_json::to_vec(&json).unwrap();
        while jb.len() % 4 != 0 {
            jb.push(b' ');
        }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        out.extend_from_slice(&jb);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
        out.extend_from_slice(&bin);
        out
    }

    #[test]
    fn parent_joint_sweep_and_sequence_carry_child_meshes_into_obstacle() {
        let toml = r#"
[meta]
name = "parent_carried_child_test"
units = "mm"

[envelope]
kind = "box"
w = 100
h = 100
d = 100

[[parts]]
id = "arm"
layer = "arm"
role = "shell_outer"
pos = [5, 20, 5]
size = [10, 40, 10]
mesh_patterns = ["arm"]

[[parts]]
id = "tip"
layer = "tip"
role = "shell_lid"
pos = [5, 50, 5]
size = [10, 20, 10]
mesh_patterns = ["tip"]

[[parts]]
id = "wall"
layer = "wall"
role = "shell_outer"
pos = [26, 50, 5]
size = [12, 16, 10]
mesh_patterns = ["wall"]

[[joints]]
id = "j_parent"
kind = "slide"
part_ids = ["arm"]
pivot = [0, 0, 0]
axis = [1, 0, 0]
range = [0, 30]

[[joints]]
id = "j_child"
kind = "slide"
parent_joint = "j_parent"
part_ids = ["tip"]
pivot = [0, 40, 0]
axis = [0, 1, 0]
range = [0, 5]

[[sequences]]
id = "slide_parent_only"
duration_s = 1.0
steps = [
  { joint = "j_parent", start_s = 0.0, duration_s = 1.0, from = 0, to = 30 }
]
"#;
        let spec = parse_blueprint_toml(toml).unwrap();
        let solved = solve_blueprint(&spec).unwrap();
        // arm is y=[0..40] (clears wall y=[42..58]!), ONLY child `tip` (y=[40..60]) hits `wall`!
        let glb = pack_boxes_glb(&[
            ("arm", [0.0, 0.0, 0.0], [10.0, 40.0, 10.0]),
            ("tip", [0.0, 40.0, 0.0], [10.0, 60.0, 10.0]),
            ("wall", [20.0, 42.0, 0.0], [32.0, 58.0, 10.0]),
        ]);
        let dir = std::env::temp_dir().join(format!("bd_vgeo_parent_child_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("test.glb");
        std::fs::write(&p, &glb).unwrap();
        let rep = verify_geometry(&p, &solved, &[], None, 16).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        let parent_sweep = rep
            .sweep_checks
            .iter()
            .find(|s| s.joint_id == "j_parent")
            .unwrap();
        assert!(
            !parent_sweep.passed,
            "parent sweep must detect carried child 'tip' colliding with 'wall'"
        );
        assert!(
            parent_sweep
                .first_collision_pair
                .as_deref()
                .unwrap_or("")
                .contains("tip"),
            "expected 'tip' in collision pair, got {:?}",
            parent_sweep.first_collision_pair
        );
        assert!(
            rep.defects.iter().any(|d| d.category == "sequence_collision" && d.message.contains("tip")),
            "sequence audit must catch parent-carried child 'tip' hitting 'wall'; defects={:?}",
            rep.defects
        );
    }

    #[test]
    fn sequence_catches_deepening_rest_contact_while_allowing_steady_mate() {
        let make_toml = |axis: &str, range_end: f64| {
            format!(
                r#"
[meta]
name = "deepening_rest_test"
units = "mm"

[envelope]
kind = "box"
w = 100
h = 100
d = 100

[[parts]]
id = "block_a"
layer = "a"
role = "shell_outer"
pos = [10, 10, 10]
size = [20, 20, 20]
mesh_patterns = ["block_a"]

[[parts]]
id = "block_b"
layer = "b"
role = "shell_outer"
pos = [30, 10, 10]
size = [20, 20, 20]
mesh_patterns = ["block_b"]

[[joints]]
id = "j_a"
kind = "slide"
part_ids = ["block_a"]
pivot = [0, 0, 0]
axis = {axis}
range = [0, {range_end}]

[[joints]]
id = "j_b"
kind = "slide"
part_ids = ["block_b"]
pivot = [20, 0, 0]
axis = [0, 0, 1]
range = [0, 2]

[[sequences]]
id = "motion"
duration_s = 1.0
steps = [
  {{ joint = "j_a", start_s = 0.0, duration_s = 1.0, from = 0, to = {range_end} }},
  {{ joint = "j_b", start_s = 0.0, duration_s = 1.0, from = 0, to = 1 }}
]
"#
            )
        };
        // Shallow 0.25mm rest contact on X=[19.75..20.0]
        let glb = pack_boxes_glb(&[
            ("block_a", [0.0, 0.0, 0.0], [20.0, 20.0, 20.0]),
            ("block_b", [19.75, 0.0, 0.0], [40.0, 20.0, 20.0]),
        ]);
        let dir = std::env::temp_dir().join(format!("bd_vgeo_deepen_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("mate.glb");
        std::fs::write(&p, &glb).unwrap();

        // 1. Sliding along +Y preserves exact 0.25mm contact depth -> NO sequence_collision!
        let steady_spec = parse_blueprint_toml(&make_toml("[0, 1, 0]", 5.0)).unwrap();
        let steady_solved = solve_blueprint(&steady_spec).unwrap();
        let rep_steady = verify_geometry(&p, &steady_solved, &[], None, 12).unwrap();
        assert!(
            !rep_steady.defects.iter().any(|d| d.category == "sequence_collision"),
            "steady rest-depth slide should not trigger sequence_collision, got {:?}",
            rep_steady.defects
        );

        // 2. Plunging +5mm along +X deepens overlap from 0.25mm to 5.25mm -> MUST trigger sequence_collision!
        let deep_spec = parse_blueprint_toml(&make_toml("[1, 0, 0]", 5.0)).unwrap();
        let deep_solved = solve_blueprint(&deep_spec).unwrap();
        let rep_deep = verify_geometry(&p, &deep_solved, &[], None, 12).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            rep_deep.defects.iter().any(|d| d.category == "sequence_collision" && d.message.contains("deepening rest contact")),
            "deepening rest contact must trigger sequence_collision, got {:?}",
            rep_deep.defects
        );
    }

    #[test]
    fn verify_geo_covers_nonzero_initial_child_meter_units_rapid_pulse_obstacles_and_cycles() {
        let dir = std::env::temp_dir().join(format!("bd_vgeo_strict_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        // 1. Meter units (`units = "m"`) must use exact 0.06 mm tolerance, catching a 0.5 mm (0.0005 m) overlap!
        let glb_m = pack_boxes_glb(&[
            ("mover", [0.0, 0.0, 0.0], [100.0, 100.0, 100.0]), // 0.100m cube (pack_boxes_glb writes mm -> meters!)
            ("wall", [105.0, 0.0, 0.0], [205.0, 100.0, 100.0]),
        ]);
        let pm = dir.join("meter.glb");
        std::fs::write(&pm, &glb_m).unwrap();
        // Slide +5.5mm (+0.0055m) into wall at 105mm -> exact 0.5mm overlap (previously missed by 1.5mm meter eps!)
        let toml_m = r#"
[meta]
name = "meter_test"
units = "m"

[envelope]
kind = "box"
w = 0.5
h = 0.5
d = 0.5

[[parts]]
id = "mover"
layer = "a"
role = "shell_outer"
pos = [0.05, 0.05, 0.05]
size = [0.1, 0.1, 0.1]
mesh_patterns = ["mover"]

[[parts]]
id = "wall"
layer = "b"
role = "shell_outer"
pos = [0.155, 0.05, 0.05]
size = [0.1, 0.1, 0.1]
mesh_patterns = ["wall"]

[[joints]]
id = "j_slide"
kind = "slide"
part_ids = ["mover"]
pivot = [0, 0, 0]
axis = [1, 0, 0]
range = [0, 0.0055]

[[sequences]]
id = "rapid_pulse"
duration_s = 1.0
steps = [
  { joint = "j_slide", start_s = 0.20, duration_s = 0.03, from = 0.0, to = 0.0055, easing = "pulse" }
]
"#;
        let solved_m = solve_blueprint(&parse_blueprint_toml(toml_m).unwrap()).unwrap();
        let rep_m = verify_geometry(&pm, &solved_m, &[], None, 12).unwrap();
        assert!(
            rep_m.defects.iter().any(|d| d.category == "swept_collision"),
            "0.5mm overlap in meter units must trigger swept_collision: {:?}",
            rep_m.defects
        );
        assert!(
            rep_m.defects.iter().any(|d| d.category == "sequence_collision"),
            "rapid 0.03s single-joint pulse into static obstacle must trigger sequence_collision: {:?}",
            rep_m.defects
        );

        // 2. Explicitly restricted obstacles (`obstacles = ["other"]` excluding `"wall"`) must honor exclusion in both §5 & §5b!
        let toml_obs = format!(
            "{}\nobstacles = [\"other\"]\n",
            toml_m.replace("range = [0, 0.0055]", "range = [0, 0.0055]\nobstacles = [\"other\"]")
        );
        let toml_obs_clean = toml_m.replace(
            "range = [0, 0.0055]",
            "range = [0, 0.0055]\nobstacles = [\"nonexistent\"]",
        );
        let _ = toml_obs;
        let solved_obs = solve_blueprint(&parse_blueprint_toml(&toml_obs_clean).unwrap()).unwrap();
        let rep_obs = verify_geometry(&pm, &solved_obs, &[], None, 12).unwrap();
        assert!(
            !rep_obs.defects.iter().any(|d| d.category == "swept_collision" || d.category == "sequence_collision"),
            "explicitly restricted obstacles excluding wall must not fail on wall: {:?}",
            rep_obs.defects
        );

        // 3. Nonzero initial child offset (`initial = 15.0` slide along +Y) carried by parent slide along +X into obstacle at Y=[20..30]
        let glb_init = pack_boxes_glb(&[
            ("parent_arm", [0.0, 0.0, 0.0], [10.0, 10.0, 10.0]),
            ("child_tip", [10.0, 0.0, 0.0], [20.0, 10.0, 10.0]),
            ("upper_post", [25.0, 18.0, 0.0], [35.0, 28.0, 10.0]),
        ]);
        let pinit = dir.join("init_child.glb");
        std::fs::write(&pinit, &glb_init).unwrap();
        let toml_init = r#"
[meta]
name = "nonzero_init_child"
units = "mm"

[envelope]
kind = "box"
w = 60
h = 60
d = 60

[[parts]]
id = "parent_arm"
layer = "p"
role = "shell_outer"
pos = [5, 5, 5]
size = [10, 10, 10]
mesh_patterns = ["parent_arm"]

[[parts]]
id = "child_tip"
layer = "c"
role = "shell_outer"
pos = [15, 5, 5]
size = [10, 10, 10]
mesh_patterns = ["child_tip"]

[[parts]]
id = "upper_post"
layer = "o"
role = "shell_outer"
pos = [30, 23, 5]
size = [10, 10, 10]
mesh_patterns = ["upper_post"]

[[joints]]
id = "j_parent"
kind = "slide"
part_ids = ["parent_arm"]
pivot = [0, 0, 0]
axis = [1, 0, 0]
range = [0, 12]

[[joints]]
id = "j_child"
kind = "slide"
parent_joint = "j_parent"
part_ids = ["child_tip"]
pivot = [10, 0, 0]
axis = [0, 1, 0]
range = [0, 20]
initial = 15
"#;
        let solved_init = solve_blueprint(&parse_blueprint_toml(toml_init).unwrap()).unwrap();
        let rep_init = verify_geometry(&pinit, &solved_init, &[], None, 12).unwrap();
        assert!(
            rep_init.defects.iter().any(|d| d.category == "swept_collision" && d.part == "j_parent"),
            "parent sweep must preserve child nonzero initial offset (+15mm Y) and hit upper_post: {:?}",
            rep_init.defects
        );

        // 4. Kinematic cycle in joints must fail loudly instead of silently breaking at depth 8!
        let toml_cycle = r#"
[meta]
name = "cycle_test"
units = "mm"

[envelope]
kind = "box"
w = 50
h = 50
d = 50

[[parts]]
id = "parent_arm"
layer = "p"
role = "shell_outer"
pos = [5, 5, 5]
size = [10, 10, 10]
mesh_patterns = ["parent_arm"]

[[joints]]
id = "ja"
kind = "slide"
parent_joint = "jb"
part_ids = ["parent_arm"]
pivot = [0, 0, 0]
axis = [1, 0, 0]
range = [0, 5]

[[joints]]
id = "jb"
kind = "slide"
parent_joint = "ja"
part_ids = ["parent_arm"]
pivot = [0, 0, 0]
axis = [0, 1, 0]
range = [0, 5]
"#;
        let solved_cycle = solve_blueprint(&parse_blueprint_toml(toml_cycle).unwrap()).unwrap();
        let cycle_res = verify_geometry(&pinit, &solved_cycle, &[], None, 12);
        assert!(cycle_res.is_err(), "kinematic cycle must return an explicit error");

        // 5. Shared animate.rs evaluator parity: 1s sequence with two 0.8mm cubes sliding 0..10mm.
        //    Cube A starts at (-8.75, 0, 0) sliding +X with `snap` (`1 - (1-t)^3` => 0.875 at t=0.5 => x=0).
        //    Cube B starts at (0, -5, 0) sliding +Y with `linear` (=> 0.5 at t=0.5 => y=0).
        //    They collide head-on at t=0.5s! Plus a `driven_by` follower hitting a static block.
        let psnap = dir.join("snap_linear.glb");
        std::fs::write(
            &psnap,
            pack_boxes_glb(&[
                ("cube_a", [-9.15, -0.4, -0.4], [-8.35, 0.4, 0.4]),
                ("cube_b", [-0.4, -5.4, -0.4], [0.4, -4.6, 0.4]),
                ("follower", [-0.4, 9.6, -0.4], [0.4, 10.4, 0.4]),
                ("wall_hi", [4.6, 9.6, -0.4], [5.4, 10.4, 0.4]),
            ]),
        )
        .unwrap();
        let toml_snap = r#"
[meta]
name = "snap_linear_repro"
units = "mm"

[envelope]
kind = "box"
w = 40
h = 40
d = 20

[[parts]]
id = "cube_a"
layer = "a"
role = "internal"
pos = [-8.75, 0, 0]
size = [0.8, 0.8, 0.8]
mesh_patterns = ["cube_a"]

[[parts]]
id = "cube_b"
layer = "b"
role = "internal"
pos = [0, -5, 0]
size = [0.8, 0.8, 0.8]
mesh_patterns = ["cube_b"]

[[parts]]
id = "follower"
layer = "f"
role = "internal"
pos = [0, 10, 0]
size = [0.8, 0.8, 0.8]
mesh_patterns = ["follower"]

[[parts]]
id = "wall_hi"
layer = "w"
role = "shell_outer"
pos = [5, 10, 0]
size = [0.8, 0.8, 0.8]
mesh_patterns = ["wall_hi"]

[[joints]]
id = "slide_a"
kind = "slide"
part_ids = ["cube_a"]
pivot = [-8.75, 0, 0]
axis = [1, 0, 0]
range = [0, 10]
obstacles = []

[[joints]]
id = "slide_b"
kind = "slide"
part_ids = ["cube_b"]
pivot = [0, -5, 0]
axis = [0, 1, 0]
range = [0, 10]
obstacles = []

[[joints]]
id = "slide_f"
kind = "slide"
part_ids = ["follower"]
pivot = [0, 10, 0]
axis = [1, 0, 0]
range = [0, 10]
obstacles = ["wall_hi"]
driven_by = { driver = "slide_b", ratio = 1.0, mode = "gear" }

[[sequences]]
id = "snap_meet"
duration_s = 1.0
steps = [
  { joint = "slide_a", start_s = 0.0, duration_s = 1.0, from = 0.0, to = 10.0, easing = "snap" },
  { joint = "slide_b", start_s = 0.0, duration_s = 1.0, from = 0.0, to = 10.0, easing = "linear" },
]
"#;
        let solved_snap = solve_blueprint(&parse_blueprint_toml(toml_snap).unwrap()).unwrap();
        let rep_snap = verify_geometry(&psnap, &solved_snap, &[], None, 12).unwrap();
        assert!(
            rep_snap.defects.iter().any(|d| d.category == "sequence_collision" && d.message.contains("cube_a") && d.message.contains("cube_b")),
            "shared animate.rs snap curve must catch exact t=0.5s collision between cube_a and cube_b: {:?}",
            rep_snap.defects
        );

        // Now offset cube_a out of cube_b's path so ONLY `driven_by` follower vs wall_hi collides!
        let toml_driven = toml_snap.replace("pos = [-8.75, 0, 0]", "pos = [-8.75, 0, 5]");
        let pdriven = dir.join("driven_repro.glb");
        std::fs::write(
            &pdriven,
            pack_boxes_glb(&[
                ("cube_a", [-9.15, -0.4, 4.6], [-8.35, 0.4, 5.4]),
                ("cube_b", [-0.4, -5.4, -0.4], [0.4, -4.6, 0.4]),
                ("follower", [-0.4, 9.6, -0.4], [0.4, 10.4, 0.4]),
                ("wall_hi", [4.6, 9.6, -0.4], [5.4, 10.4, 0.4]),
            ]),
        )
        .unwrap();
        let solved_driven = solve_blueprint(&parse_blueprint_toml(&toml_driven).unwrap()).unwrap();
        let rep_driven = verify_geometry(&pdriven, &solved_driven, &[], None, 12).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            rep_driven.defects.iter().any(|d| d.category == "sequence_collision" && d.message.contains("follower") && d.message.contains("wall_hi")),
            "driven_by follower gear chain must collide with wall_hi during sequence: {:?}",
            rep_driven.defects
        );
    }

    #[test]
    fn jordan_brouwer_fast_exit_distinguishes_disjoint_vs_contained_nonconvex_and_floating_stationary() {
        let dir = std::env::temp_dir().join(format!("bd_vgeo_jb_support_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        // 1. Floating stationary layer (CC=1, gap 10mm > 2mm support_tol above grounded moving rotor)
        //    MUST still fail `floating_parts` (no threshold relaxation!).
        let glb_float = pack_boxes_glb(&[
            ("rotor0", [0.0, 0.0, 0.0], [20.0, 20.0, 20.0]),
            ("fixed_body", [0.0, 30.0, 0.0], [20.0, 50.0, 20.0]),
        ]);
        let p_float = dir.join("float.glb");
        std::fs::write(&p_float, &glb_float).unwrap();
        let toml_float = r#"
[meta]
name = "float_stationary_neg"
units = "mm"
[envelope]
kind = "box"
w = 60
h = 60
d = 60
[[parts]]
id = "rotor0"
layer = "rotor0"
role = "structure"
pos = [10, 10, 10]
size = [20, 20, 20]
mesh_patterns = ["rotor0"]
[[parts]]
id = "fixed_body"
layer = "fixed"
role = "structure"
pos = [10, 40, 10]
size = [20, 20, 20]
mesh_patterns = ["fixed_body"]
[[joints]]
id = "spin0"
kind = "spin"
part_ids = ["rotor0"]
pivot = [10, 10, 10]
axis = [0, 0, 1]
range = [0, 360]
"#;
        let solved_float = solve_blueprint(&parse_blueprint_toml(toml_float).unwrap()).unwrap();
        let rep_float = verify_geometry(&p_float, &solved_float, &[], None, 8).unwrap();
        assert!(
            rep_float.defects.iter().any(|d| d.category == "floating_parts" && d.part == "fixed"),
            "floating stationary layer above grounded rotor must still fail floating_parts: {:?}",
            rep_float.defects
        );

        // 2. Non-convex containment negative control (`crossing_tris == 0`, wholly contained box inside
        //    hollow-AABB non-convex pair): `meshes_penetration` MUST still detect full containment!
        let glb_nested = pack_boxes_glb(&[
            ("outer", [0.0, 0.0, 0.0], [40.0, 40.0, 40.0]),
            ("inner", [15.0, 15.0, 15.0], [25.0, 25.0, 25.0]),
        ]);
        let p_nested = dir.join("nested.glb");
        std::fs::write(&p_nested, &glb_nested).unwrap();
        let scene_nested = LoadedGlbScene::load(&p_nested, 1000.0).unwrap();
        let m_nested = scene_nested.meshes_at_scale(1000.0);
        let pen = meshes_penetration(&m_nested[0], &m_nested[1], 0.06);
        assert!(
            pen.is_some() && pen.unwrap().measured_depth.unwrap_or(0.0) > 5.0,
            "wholly contained solid with crossing_tris=0 must still report deep penetration: {:?}",
            pen
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
