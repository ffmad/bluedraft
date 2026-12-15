//! Articulated Mass, Center-of-Mass (CoM), and Tip-Over Stability Verifier (`bluedraft verify-mech`).
//!
//! Computes exact signed tetrahedral volume and 3D CoM per compiled GLB mesh weighted by
//! physical material density (`g/cm³`) and fill factor, constructs the 2D grounded support
//! polygon (XZ convex hull of static vertices resting on `y_min`), sweeps every `[[joints]]`
//! pose (individual + simultaneous open poses), and reports exact signed tip-over margin in mm
//! plus per-part BOM mass breakdown.

use crate::mesh::{glob_matches, TriMesh};
use crate::schema::MaterialClass;
use crate::solve::SolvedBlueprint;
use crate::standards::default_density;
use anyhow::{ensure, Result};
use glam::{DMat4, DVec2, DVec3, DVec4};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MechPartMass {
    pub part_id: String,
    pub mesh_name: String,
    pub material_class: String,
    pub density_g_cm3: f64,
    pub fill_factor: f64,
    pub volume_cm3: f64,
    pub mass_g: f64,
    pub mass_pct: f64,
    pub com_m: [f64; 3],
    pub articulated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MechPoseCheck {
    pub pose_id: String,
    pub joint_states: BTreeMap<String, f64>,
    pub com_m: [f64; 3],
    pub tip_margin_mm: f64,
    pub stable: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MechVerifyReport {
    pub glb_path: String,
    pub blueprint_name: String,
    pub units: String,
    pub mesh_count: usize,
    pub total_volume_cm3: f64,
    pub total_mass_g: f64,
    pub rest_com_m: [f64; 3],
    pub ground_y_m: f64,
    pub support_polygon_xz_m: Vec<[f64; 2]>,
    pub support_area_cm2: f64,
    pub poses: Vec<MechPoseCheck>,
    pub worst_pose: String,
    pub min_tip_margin_mm: f64,
    pub min_required_margin_mm: f64,
    pub bom: Vec<MechPartMass>,
    pub passed: bool,
}

#[inline]
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[inline]
fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

/// Exact signed tetrahedral volume (m³) and 3D centroid (m) of a closed `TriMesh`
/// whose coordinates are expressed in `mesh_to_m` meters per unit (`1.0` for meters, `0.001` for mm).
/// Falls back to AABB volume * 0.5 + AABB center only for degenerate open/planar meshes.
fn mesh_volume_and_centroid_m(mesh: &TriMesh, mesh_to_m: f64) -> (f64, DVec3) {
    let mut signed_vol6 = 0.0f64;
    let mut com_weighted = DVec3::ZERO;
    for &[i0, i1, i2] in &mesh.tris {
        let p0 = mesh.verts[i0] * mesh_to_m;
        let p1 = mesh.verts[i1] * mesh_to_m;
        let p2 = mesh.verts[i2] * mesh_to_m;
        let v6 = p0.dot(p1.cross(p2));
        if v6.is_finite() {
            signed_vol6 += v6;
            com_weighted += (p0 + p1 + p2) * (v6 * 0.25);
        }
    }
    let vol = signed_vol6 / 6.0;
    if vol.abs() > 1e-12 && com_weighted.is_finite() {
        (vol.abs(), com_weighted / signed_vol6)
    } else {
        let size = mesh.aabb.size() * mesh_to_m;
        let approx_v = (size[0] * size[1] * size[2]).abs().max(1e-9) * 0.5;
        let c = mesh.aabb.center() * mesh_to_m;
        (approx_v, DVec3::new(c[0], c[1], c[2]))
    }
}

/// Andrew's monotone-chain 2D convex hull in CCW order for XZ ground-contact points.
fn convex_hull_2d(mut pts: Vec<DVec2>) -> Vec<DVec2> {
    pts.retain(|p| p.is_finite());
    if pts.len() < 3 {
        return pts;
    }
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    pts.dedup_by(|a, b| a.distance_squared(*b) < 1e-12);
    if pts.len() < 3 {
        return pts;
    }
    let cross = |o: DVec2, a: DVec2, b: DVec2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    let mut lower: Vec<DVec2> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<DVec2> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn polygon_area_m2(hull: &[DVec2]) -> f64 {
    if hull.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum.abs()
}

fn point_to_segment_dist(p: DVec2, a: DVec2, b: DVec2) -> f64 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 < 1e-18 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Exact signed distance (meters) from 2D point `p` to a CCW convex polygon:
/// positive strictly inside, zero on boundary, negative outside (Euclidean distance to nearest edge).
fn signed_margin_to_hull_m(p: DVec2, hull: &[DVec2]) -> f64 {
    if hull.is_empty() {
        return 0.0;
    }
    if hull.len() == 1 {
        return -p.distance(hull[0]);
    }
    if hull.len() == 2 {
        return -point_to_segment_dist(p, hull[0], hull[1]);
    }
    let mut inside = true;
    let mut min_inward = f64::INFINITY;
    let mut min_out_dist = f64::INFINITY;
    for i in 0..hull.len() {
        let a = hull[i];
        let b = hull[(i + 1) % hull.len()];
        let e = b - a;
        let len = e.length();
        if len < 1e-12 {
            continue;
        }
        // CCW inward normal: (-e.y, e.x) / |e|
        let inward = DVec2::new(-e.y / len, e.x / len);
        let sd = (p - a).dot(inward);
        if sd < 0.0 {
            inside = false;
        }
        if sd < min_inward {
            min_inward = sd;
        }
        let d = point_to_segment_dist(p, a, b);
        if d < min_out_dist {
            min_out_dist = d;
        }
    }
    if inside {
        min_inward
    } else {
        -min_out_dist
    }
}

/// Scale a blueprint-unit rigid transform matrix (rotation + translation) into meters.
fn joint_transform_meters(xf_bp: DMat4, to_m: f64) -> DMat4 {
    let mut cols = xf_bp.to_cols_array_2d();
    cols[3][0] *= to_m;
    cols[3][1] *= to_m;
    cols[3][2] *= to_m;
    DMat4::from_cols_array_2d(&cols)
}

/// Compose the world transform (in meters) for a joint given an active map of joint states.
fn composed_joint_xf_m(
    joint_id: &str,
    solved: &SolvedBlueprint,
    states: &BTreeMap<String, f64>,
    to_m: f64,
) -> DMat4 {
    let mut chain = Vec::new();
    let mut cur = Some(joint_id);
    let mut guard = 0usize;
    while let Some(jid) = cur {
        guard += 1;
        if guard > 10 {
            break;
        }
        let Some(j) = solved.joints.iter().find(|x| x.id == jid) else {
            break;
        };
        chain.push(j);
        cur = j.parent_joint.as_deref();
    }
    let mut xf = DMat4::IDENTITY;
    for j in chain.into_iter().rev() {
        let val = states.get(&j.id).copied().unwrap_or(0.0);
        if val.abs() > 1e-9 {
            xf *= joint_transform_meters(j.transform_at(val), to_m);
        }
    }
    xf
}

/// Verify physical mass distribution, center-of-mass, and articulated tip-over stability
/// on a compiled `.glb` against a `SolvedBlueprint`.
pub fn verify_mechanics(
    glb_path: &Path,
    solved: &SolvedBlueprint,
    min_required_margin_mm: f64,
) -> Result<MechVerifyReport> {
    let (doc, buffers, _) = crate::gltf_input::verified_input(glb_path)?;
    // Load GLB meshes directly in SI meters (scale = 1.0) without building unused BVHs.
    let meshes = crate::mesh::meshes_from_scene_without_bvh(&doc, &buffers, 1.0);
    verify_mechanics_meshes(
        &glb_path.display().to_string(),
        &meshes,
        1.0,
        solved,
        min_required_margin_mm,
    )
}

/// In-memory entrypoint sharing already-parsed `TriMesh`es (in `1.0 / mesh_to_m` units)
/// without re-reading the GLB or rebuilding BVHs.
pub fn verify_mechanics_meshes(
    glb_label: &str,
    meshes: &[TriMesh],
    mesh_to_m: f64,
    solved: &SolvedBlueprint,
    min_required_margin_mm: f64,
) -> Result<MechVerifyReport> {
    ensure!(!meshes.is_empty(), "GLB contains no meshes for mechanical verification");

    let to_m = solved.units.to_meters();

    // Map each mesh to its matching SolvedPart + track which joint(s) drive each mesh.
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

    // Map each mesh to the deepest joint that drives it (so nested child joints compose cleanly).
    let mut mesh_joint: Vec<Option<String>> = vec![None; meshes.len()];
    let mut articulated_set = BTreeSet::<usize>::new();
    for j in &solved.joints {
        for pid in &j.part_ids {
            if let Some(list) = part_to_meshes.get(pid) {
                for &mi in list {
                    mesh_joint[mi] = Some(j.id.clone());
                    articulated_set.insert(mi);
                }
            }
        }
    }

    // Compute exact tetrahedral volume, centroid, and mass per mesh.
    struct MeshMass {
        vol_cm3: f64,
        mass_g: f64,
        com_m: DVec3,
        part_id: String,
        mesh_name: String,
        material_class: String,
        density_g_cm3: f64,
        fill_factor: f64,
        articulated: bool,
    }

    let mut mesh_masses = Vec::with_capacity(meshes.len());
    let mut total_vol_cm3 = 0.0f64;
    let mut total_mass_g = 0.0f64;
    for (mi, m) in meshes.iter().enumerate() {
        let (vol_m3, com_m) = mesh_volume_and_centroid_m(m, mesh_to_m);
        let vol_cm3 = vol_m3 * 1_000_000.0;
        let (part_id, mat_label, density, fill) = if let Some(pi) = mesh_to_part[mi] {
            let p = &solved.parts[pi];
            (
                p.id.clone(),
                format!("{:?}", p.material_class),
                p.density_g_cm3.max(0.05),
                p.fill_factor.clamp(0.05, 1.0),
            )
        } else {
            (
                m.node_name.clone(),
                format!("{:?}", MaterialClass::MattePolymer),
                default_density(MaterialClass::MattePolymer),
                1.0,
            )
        };
        let mass_g = vol_cm3 * density * fill;
        total_vol_cm3 += vol_cm3;
        total_mass_g += mass_g;
        mesh_masses.push(MeshMass {
            vol_cm3,
            mass_g,
            com_m,
            part_id,
            mesh_name: m.node_name.clone(),
            material_class: mat_label,
            density_g_cm3: density,
            fill_factor: fill,
            articulated: articulated_set.contains(&mi),
        });
    }
    ensure!(total_mass_g > 0.0, "total assembly mass must be positive");

    // Build grounded support polygon from static (base) meshes resting on y_min.
    // Falls back to all meshes only if every single mesh in the assembly is articulated.
    let use_static_only = articulated_set.len() < meshes.len();
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    for (mi, m) in meshes.iter().enumerate() {
        if use_static_only && articulated_set.contains(&mi) {
            continue;
        }
        y_min = y_min.min(m.aabb.min[1] * mesh_to_m);
        y_max = y_max.max(m.aabb.max[1] * mesh_to_m);
    }
    let height_m = (y_max - y_min).max(0.01);
    let ground_tol = (height_m * 0.006).clamp(0.001, 0.004);
    let mut ground_pts = Vec::new();
    for (mi, m) in meshes.iter().enumerate() {
        if use_static_only && articulated_set.contains(&mi) {
            continue;
        }
        if m.aabb.min[1] * mesh_to_m > y_min + ground_tol {
            continue;
        }
        for &v in &m.verts {
            let vm = v * mesh_to_m;
            if vm.y <= y_min + ground_tol {
                ground_pts.push(DVec2::new(vm.x, vm.z));
            }
        }
    }
    if ground_pts.len() < 3 {
        // Fallback to AABB base corners of lowest static meshes
        for (mi, m) in meshes.iter().enumerate() {
            if use_static_only && articulated_set.contains(&mi) {
                continue;
            }
            if m.aabb.min[1] * mesh_to_m <= y_min + ground_tol * 4.0 {
                let x0 = m.aabb.min[0] * mesh_to_m;
                let x1 = m.aabb.max[0] * mesh_to_m;
                let z0 = m.aabb.min[2] * mesh_to_m;
                let z1 = m.aabb.max[2] * mesh_to_m;
                ground_pts.push(DVec2::new(x0, z0));
                ground_pts.push(DVec2::new(x1, z0));
                ground_pts.push(DVec2::new(x1, z1));
                ground_pts.push(DVec2::new(x0, z1));
            }
        }
    }
    let hull = convex_hull_2d(ground_pts);
    let support_area_cm2 = polygon_area_m2(&hull) * 10_000.0;

    // Evaluate rest pose + articulated poses across every joint (t in {0.25, 0.5, 0.75, 1.0})
    // plus simultaneous full-extension pose when multiple joints exist.
    let eval_pose = |pose_id: String, states: BTreeMap<String, f64>| -> MechPoseCheck {
        let mut com_sum = DVec3::ZERO;
        for (mi, mm) in mesh_masses.iter().enumerate() {
            let c = if let Some(jid) = &mesh_joint[mi] {
                let xf = composed_joint_xf_m(jid, solved, &states, to_m);
                let v = xf * DVec4::new(mm.com_m.x, mm.com_m.y, mm.com_m.z, 1.0);
                DVec3::new(v.x, v.y, v.z)
            } else {
                mm.com_m
            };
            com_sum += c * mm.mass_g;
        }
        let com = com_sum / total_mass_g;
        let margin_mm = signed_margin_to_hull_m(DVec2::new(com.x, com.z), &hull) * 1000.0;
        MechPoseCheck {
            pose_id,
            joint_states: states,
            com_m: [round4(com.x), round4(com.y), round4(com.z)],
            tip_margin_mm: round3(margin_mm),
            stable: margin_mm >= min_required_margin_mm,
        }
    };

    let mut poses = Vec::new();
    let rest_pose = eval_pose("rest".to_string(), BTreeMap::new());
    let rest_com_m = rest_pose.com_m;
    poses.push(rest_pose);

    for j in &solved.joints {
        let span = j.range[1] - j.range[0];
        if span.abs() < 1e-6 {
            continue;
        }
        // Sweep from 0 (rest) toward both ends of j.range cleanly
        let sample_vals = if j.range[0] <= 0.0 && j.range[1] >= 0.0 {
            let mut vals = Vec::new();
            for frac in [0.25, 0.5, 0.75, 1.0] {
                if j.range[1] > 1e-6 {
                    vals.push((format!("{}_+{:.0}pct", j.id, frac * 100.0), j.range[1] * frac));
                }
                if j.range[0] < -1e-6 {
                    vals.push((format!("{}_{:.0}pct", j.id, -frac * 100.0), j.range[0] * frac));
                }
            }
            vals
        } else {
            [0.0, 0.25, 0.5, 0.75, 1.0]
                .into_iter()
                .map(|f| {
                    let v = j.range[0] + span * f;
                    (format!("{}_{:.0}pct", j.id, f * 100.0), v)
                })
                .collect()
        };
        for (label, val) in sample_vals {
            let mut st = BTreeMap::new();
            st.insert(j.id.clone(), round3(val));
            poses.push(eval_pose(label, st));
        }
    }

    if solved.joints.len() >= 2 {
        let mut all_max = BTreeMap::new();
        for j in &solved.joints {
            let extreme = if j.range[1].abs() >= j.range[0].abs() {
                j.range[1]
            } else {
                j.range[0]
            };
            all_max.insert(j.id.clone(), round3(extreme));
        }
        poses.push(eval_pose("all_joints_max".to_string(), all_max));
    }

    let worst = poses
        .iter()
        .min_by(|a, b| a.tip_margin_mm.total_cmp(&b.tip_margin_mm))
        .unwrap();
    let worst_pose = worst.pose_id.clone();
    let min_tip_margin_mm = worst.tip_margin_mm;
    let passed = min_tip_margin_mm >= min_required_margin_mm;

    let mut bom: Vec<MechPartMass> = mesh_masses
        .into_iter()
        .map(|mm| MechPartMass {
            part_id: mm.part_id,
            mesh_name: mm.mesh_name,
            material_class: mm.material_class,
            density_g_cm3: round3(mm.density_g_cm3),
            fill_factor: round3(mm.fill_factor),
            volume_cm3: round3(mm.vol_cm3),
            mass_g: round3(mm.mass_g),
            mass_pct: round3((mm.mass_g / total_mass_g) * 100.0),
            com_m: [round4(mm.com_m.x), round4(mm.com_m.y), round4(mm.com_m.z)],
            articulated: mm.articulated,
        })
        .collect();
    bom.sort_by(|a, b| b.mass_g.total_cmp(&a.mass_g));

    Ok(MechVerifyReport {
        glb_path: glb_label.to_string(),
        blueprint_name: solved.name.clone(),
        units: solved.units.label().to_string(),
        mesh_count: meshes.len(),
        total_volume_cm3: round3(total_vol_cm3),
        total_mass_g: round3(total_mass_g),
        rest_com_m,
        ground_y_m: round4(y_min),
        support_polygon_xz_m: hull.into_iter().map(|p| [round4(p.x), round4(p.y)]).collect(),
        support_area_cm2: round3(support_area_cm2),
        poses,
        worst_pose,
        min_tip_margin_mm,
        min_required_margin_mm,
        bom,
        passed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_hull_margin_and_tetrahedral_cube_volume_are_exact() {
        let hull = convex_hull_2d(vec![
            DVec2::new(-0.05, -0.05),
            DVec2::new(0.05, -0.05),
            DVec2::new(0.05, 0.05),
            DVec2::new(-0.05, 0.05),
            DVec2::new(0.0, 0.0),
        ]);
        assert_eq!(hull.len(), 4);
        assert!((polygon_area_m2(&hull) - 0.01).abs() < 1e-9);
        assert!((signed_margin_to_hull_m(DVec2::new(0.0, 0.0), &hull) - 0.05).abs() < 1e-9);
        assert!((signed_margin_to_hull_m(DVec2::new(0.06, 0.0), &hull) + 0.01).abs() < 1e-9);
        assert!(
            (signed_margin_to_hull_m(DVec2::new(0.08, 0.09), &hull) + 0.05).abs() < 1e-9
        );

        // Unit 10cm cube (0.1m^3 = 0.001 m^3 = 1000 cm^3) centered at (0.05, 0.05, 0.05)
        let verts = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.1, 0.0, 0.0),
            DVec3::new(0.1, 0.1, 0.0),
            DVec3::new(0.0, 0.1, 0.0),
            DVec3::new(0.0, 0.0, 0.1),
            DVec3::new(0.1, 0.0, 0.1),
            DVec3::new(0.1, 0.1, 0.1),
            DVec3::new(0.0, 0.1, 0.1),
        ];
        let tris = vec![
            [0, 2, 1], [0, 3, 2], // -z
            [4, 5, 6], [4, 6, 7], // +z
            [0, 1, 5], [0, 5, 4], // -y
            [2, 3, 7], [2, 7, 6], // +y
            [0, 4, 7], [0, 7, 3], // -x
            [1, 2, 6], [1, 6, 5], // +x
        ];
        let mesh = TriMesh::new("cube".into(), "cube".into(), "m".into(), None, verts, vec![], vec![], tris);
        let (vol, com) = mesh_volume_and_centroid_m(&mesh, 1.0);
        assert!((vol - 0.001).abs() < 1e-9, "vol={vol}");
        assert!(com.distance(DVec3::splat(0.05)) < 1e-9, "com={com:?}");
    }
}
