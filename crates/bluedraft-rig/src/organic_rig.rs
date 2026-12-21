//! Geometry-only pure-Rust organic skeleton extraction and topology-aware smooth skin weighting
//! (`op: "organic_rig"`, schema `bluedraft.organic-rig.v1`).
//!
//! Designed strictly from world SI vertices and triangles — zero authored pivots, zero labels/IDs,
//! zero assumed anatomical +Z facing, zero external dependencies beyond `glam` + `serde_json`.
//!
//! Pipeline:
//! 1. Fail-closed mesh validation + 27-cell spatial vertex welding (guarantees 0.0 seam weight diff).
//! 2. Connected-component geometry analysis separating structural body parts from detached surface
//!    ornaments/inlays (eyeballs, pupils, smile inlays, buttons) via host-surface protrusion + flatness.
//! 3. Attachment-interface MST bridging for segmented multi-part characters (preferring larger hosts
//!    so adjacent ears/limbs never short-circuit across free space).
//! 4. Edge-grown topological proxy clustering (for dense meshes) + inward-normal thickness (SDF) +
//!    landmark geodesic centrality to locate the true topological torso core (even on big-headed mascots).
//! 5. Iterative multi-source geodesic farthest-point extremity discovery + connected iso-ring medial
//!    centering producing a true 3D medial tree inside the volume.
//! 6. Orientation-invariant hub simplification, monolithic/cylinder fail-closed abstention, anatomical
//!    role classification (`root`, `spine`, `neck`, `head`, `ear_*`, `forelimb_*`, `hindlimb_*`,
//!    `tail_*`), and compact ~10–26 bone resampling with real bone lengths and active leaf tips.
//! 7. Screened harmonic mesh-graph Laplacian skin diffusion with kinematic branch-family bitmask
//!    (eliminates Euclidean cross-limb leaks while maintaining smooth joint falloffs), coherent rigid
//!    host-binding for detached ornaments, top-4 glTF normalization, and seam-exact scatter.

use crate::organic_anatomy::{
    analyze_host_facial_ornaments, classify_appendages, classify_head_child,
    detect_localized_face_cue, estimate_bilateral_frame, is_flush_surface_shell,
    is_volumetric_limb_segment, AppendageCandidate, AppendageContext, HeadChildDisposition,
    HostFacialEvidence, HostOrnamentSummary, SymmetryFrame,
};
use crate::types::{round_dp, round_vec3, ORGANIC_RIG_SCHEMA};
use glam::{DQuat, DVec3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};

const MAX_PROXY_NODES: usize = 3500;
const MAX_RAW_BRANCHES: usize = 12;
const MAX_FINAL_JOINTS: usize = 38;

#[derive(Debug, Clone, Deserialize)]
struct OrganicMeshInput {
    id: String,
    vertices: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    #[serde(default)]
    colors: Option<Vec<[f64; 3]>>,
    #[serde(default)]
    material_id: Option<u32>,
    #[serde(default)]
    base_color: Option<[f64; 3]>,
    #[serde(default)]
    roughness: Option<f64>,
}

fn is_valid_override_role(r: &str) -> bool {
    matches!(
        r,
        "head"
            | "head_tip"
            | "tail"
            | "tail_base"
            | "tail_mid"
            | "tail_tip"
            | "ear"
            | "ear_base"
            | "ear_mid"
            | "ear_tip"
            | "wing"
            | "wing_base"
            | "wing_mid"
            | "wing_tip"
            | "fin"
            | "fin_base"
            | "fin_mid"
            | "fin_tip"
            | "forelimb"
            | "forelimb_upper"
            | "forelimb_lower"
            | "forelimb_tip"
            | "hindlimb"
            | "hindlimb_upper"
            | "hindlimb_lower"
            | "hindlimb_tip"
            | "limb"
            | "limb_upper"
            | "limb_lower"
            | "limb_tip"
            | "branch"
            | "branch_base"
            | "branch_mid"
            | "branch_tip"
            | "attachment"
            | "attachment_base"
            | "attachment_mid"
            | "attachment_tip"
            | "spine"
            | "neck"
            | "root"
    )
}

fn parse_role_overrides(request: &Value) -> Result<HashMap<String, String>, Value> {
    let mut out = HashMap::new();
    let Some(raw) = request.get("role_overrides") else {
        return Ok(out);
    };
    if raw.is_null() {
        return Ok(out);
    }
    let Some(map) = raw.as_object() else {
        return Err(json!({ "error": "role_overrides_must_be_object" }));
    };
    for (k, v) in map {
        let jid = k.trim();
        if jid.is_empty() {
            return Err(json!({ "error": "empty_joint_id_in_role_overrides" }));
        }
        let Some(rs) = v.as_str() else {
            return Err(json!({ "error": "role_override_value_must_be_string", "joint_id": jid }));
        };
        let norm = rs.trim().to_ascii_lowercase();
        if !is_valid_override_role(&norm) {
            return Err(json!({ "error": "unsupported_role_override", "joint_id": jid, "role": rs }));
        }
        out.insert(jid.to_string(), norm);
    }
    Ok(out)
}

fn role_family(role: &str) -> &str {
    if role == "head" || role == "head_tip" {
        "head"
    } else if role.starts_with("tail") {
        "tail"
    } else if role.starts_with("ear") {
        "ear"
    } else if role.starts_with("wing") {
        "wing"
    } else if role.starts_with("fin") {
        "fin"
    } else if role.starts_with("forelimb") {
        "forelimb"
    } else if role.starts_with("hindlimb") {
        "hindlimb"
    } else if role.starts_with("limb") {
        "limb"
    } else if role.starts_with("branch") {
        "branch"
    } else if role.starts_with("attachment") {
        "attachment"
    } else if role == "spine" {
        "spine"
    } else if role == "neck" {
        "neck"
    } else if role == "root" {
        "root"
    } else {
        "branch"
    }
}

fn default_topology_role(role: &str) -> &'static str {
    match role_family(role) {
        "root" => "root",
        "spine" | "neck" => "spine",
        "head" => "head_core",
        "ear" => "bilateral_ear",
        "wing" | "fin" => "bilateral_wing_fin",
        "forelimb" | "hindlimb" | "limb" => "bilateral_limb",
        "tail" => "midline_axis",
        _ => "secondary_leaf",
    }
}

fn remap_role_for_family(orig_role: &str, family: &str, is_tip: bool, branch_len: usize) -> String {
    match family {
        "root" => "root".into(),
        "spine" => "spine".into(),
        "neck" => "neck".into(),
        "head" => {
            if is_tip && branch_len >= 2 {
                "head_tip".into()
            } else {
                "head".into()
            }
        }
        "forelimb" | "hindlimb" | "limb" => {
            if is_tip || orig_role.ends_with("_tip") {
                format!("{family}_tip")
            } else if orig_role.ends_with("_lower") || orig_role.ends_with("_mid") {
                format!("{family}_lower")
            } else {
                format!("{family}_upper")
            }
        }
        "tail" | "ear" | "wing" | "fin" | "branch" | "attachment" => {
            if is_tip || orig_role.ends_with("_tip") {
                format!("{family}_tip")
            } else if orig_role.ends_with("_mid") || orig_role.ends_with("_lower") {
                format!("{family}_mid")
            } else {
                format!("{family}_base")
            }
        }
        _ => orig_role.to_string(),
    }
}

fn apply_role_overrides(
    final_joints: &mut [FinalJoint],
    branch_role_group: &mut [String],
    overrides: &HashMap<String, String>,
) -> (Vec<Value>, Vec<String>) {
    if overrides.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut keys: Vec<&String> = overrides.keys().collect();
    keys.sort();
    let mut applied = Vec::new();
    let mut ignored = Vec::new();
    for k in keys {
        let target_role = &overrides[k];
        let Some(j_idx) = final_joints.iter().position(|fj| fj.id == *k) else {
            ignored.push(k.clone());
            continue;
        };
        applied.push(json!({ "joint_id": k, "role": target_role }));
        let br = final_joints[j_idx].branch_id;
        let is_explicit_subrole = target_role.contains('_');
        if is_explicit_subrole || br == 0 {
            final_joints[j_idx].role = target_role.clone();
            final_joints[j_idx].role_confidence = 1.0;
            final_joints[j_idx].topology_role = default_topology_role(target_role).into();
            final_joints[j_idx].overridden = true;
            final_joints[j_idx].uncertainty_reason = None;
            final_joints[j_idx].candidate_roles.clear();
        } else {
            let br_len = final_joints.iter().filter(|fj| fj.branch_id == br).count();
            let topo = default_topology_role(target_role);
            for fj in final_joints.iter_mut() {
                if fj.branch_id == br {
                    fj.role = remap_role_for_family(&fj.role, target_role, fj.is_tip, br_len);
                    fj.role_confidence = 1.0;
                    fj.topology_role = topo.into();
                    fj.overridden = true;
                    fj.uncertainty_reason = None;
                    fj.candidate_roles.clear();
                }
            }
            if br < branch_role_group.len() {
                branch_role_group[br] = target_role.clone();
            }
        }
    }
    (applied, ignored)
}

/// Deterministic 35-degree in-memory LBS probe measuring worst-case single-branch triangle edge
/// stretch across the whole skin and across core/head triangles (`branch 0` / `head` / `spine`).
/// Probing each non-root/non-spine branch individually avoids artificial 70-degree counter-shear
/// between adjacent sockets while faithfully detecting seam cracks, leaks, and face/core distortion.
fn compute_skin_stretch_diagnostics(
    meshes: &[OrganicMeshInput],
    weld_of: &[Vec<usize>],
    weld_pos: &[DVec3],
    weld_j4: &[[u16; 4]],
    weld_w4: &[[f64; 4]],
    branch_of_weld: &[usize],
    branch_role_group: &[String],
    final_joints: &[FinalJoint],
    up: DVec3,
    char_diag: f64,
) -> Value {
    let probe_deg = 35.0f64;
    let probe_rad = probe_deg.to_radians();
    let nj = final_joints.len();
    if nj == 0 || weld_pos.is_empty() {
        return json!({
            "probe_angle_deg": probe_deg,
            "stretched_area_fraction": 0.0,
            "max_edge_stretch_ratio": 1.0,
            "face_core_max_stretch_ratio": 1.0,
        });
    }

    // Collect every non-root/non-spine branch entry joint and its perpendicular bend axis
    let mut probes: Vec<(usize, DVec3)> = Vec::new();
    for j in 1..nj {
        let Some(p) = final_joints[j].parent_idx else {
            continue;
        };
        let br_j = final_joints[j].branch_id;
        let br_p = final_joints[p].branch_id;
        if br_j != br_p && br_j < branch_role_group.len() && branch_role_group[br_j] != "spine" {
            let mut dir = final_joints[j].position - final_joints[p].position;
            if let Some(ch) = final_joints
                .iter()
                .find(|fj| fj.parent_idx == Some(j) && fj.branch_id == br_j)
            {
                let d2 = ch.position - final_joints[j].position;
                if d2.length_squared() > 1e-8 {
                    dir = d2;
                }
            }
            let dir_n = dir.normalize_or_zero();
            let mut axis = dir_n.cross(up);
            if axis.length_squared() < 1e-6 {
                axis = dir_n.cross(DVec3::X);
            }
            let axis = axis.normalize_or(DVec3::X);
            probes.push((j, axis));
        }
    }
    if probes.is_empty() {
        return json!({
            "probe_angle_deg": probe_deg,
            "stretched_area_fraction": 0.0,
            "max_edge_stretch_ratio": 1.0,
            "face_core_max_stretch_ratio": 1.0,
        });
    }

    let min_edge = (1e-4 * char_diag).max(1e-7);
    let mut worst_frac = 0.0f64;
    let mut worst_max_ratio = 1.0f64;
    let mut worst_face_core_ratio = 1.0f64;
    let mut posed = vec![DVec3::ZERO; weld_pos.len()];
    let mut world_pos = vec![DVec3::ZERO; nj];
    let mut world_rot = vec![DQuat::IDENTITY; nj];

    for &(j_probe, axis) in &probes {
        let probe_q = DQuat::from_axis_angle(axis, probe_rad);
        for j in 0..nj {
            let local_q = if j == j_probe { probe_q } else { DQuat::IDENTITY };
            if let Some(p) = final_joints[j].parent_idx {
                world_pos[j] = world_pos[p] + world_rot[p] * (final_joints[j].position - final_joints[p].position);
                world_rot[j] = (world_rot[p] * local_q).normalize();
            } else {
                world_pos[j] = final_joints[j].position;
                world_rot[j] = local_q;
            }
        }

        for wv in 0..weld_pos.len() {
            let p = weld_pos[wv];
            let j4 = weld_j4[wv];
            let w4 = weld_w4[wv];
            let mut acc = DVec3::ZERO;
            for k in 0..4 {
                let w = w4[k];
                if w > 0.0 {
                    let ji = (j4[k] as usize).min(nj - 1);
                    acc += (world_pos[ji] + world_rot[ji] * (p - final_joints[ji].position)) * w;
                }
            }
            posed[wv] = acc;
        }

        let mut total_tri_area = 0.0f64;
        let mut stretched_area = 0.0f64;
        let mut max_ratio = 1.0f64;
        let mut face_core_max_ratio = 1.0f64;

        for (mi, m) in meshes.iter().enumerate() {
            let wmap = &weld_of[mi];
            for tri in &m.triangles {
                let a = wmap[tri[0] as usize];
                let b = wmap[tri[1] as usize];
                let c = wmap[tri[2] as usize];
                if a == b || b == c || c == a {
                    continue;
                }
                let ra = weld_pos[a];
                let rb = weld_pos[b];
                let rc = weld_pos[c];
                let area = 0.5 * (rb - ra).cross(rc - ra).length();
                if area < 1e-12 {
                    continue;
                }
                let e0 = (rb - ra).length();
                let e1 = (rc - rb).length();
                let e2 = (ra - rc).length();
                if e0 < min_edge || e1 < min_edge || e2 < min_edge {
                    continue;
                }
                total_tri_area += area;
                let p0 = (posed[b] - posed[a]).length() / e0;
                let p1 = (posed[c] - posed[b]).length() / e1;
                let p2 = (posed[a] - posed[c]).length() / e2;
                let is_core = [a, b, c].iter().all(|&v| {
                    let br = branch_of_weld.get(v).copied().unwrap_or(0);
                    br == 0
                        || branch_role_group
                            .get(br)
                            .is_some_and(|g| matches!(g.as_str(), "head" | "spine"))
                });
                let mut bad = false;
                for r in [p0, p1, p2] {
                    if !(0.5..=2.0).contains(&r) {
                        bad = true;
                    }
                    let sym = r.max(1.0 / r.max(1e-6));
                    if sym > max_ratio {
                        max_ratio = sym;
                    }
                    if is_core && sym > face_core_max_ratio {
                        face_core_max_ratio = sym;
                    }
                }
                if bad {
                    stretched_area += area;
                }
            }
        }

        let frac = if total_tri_area > 1e-12 {
            stretched_area / total_tri_area
        } else {
            0.0
        };
        worst_frac = worst_frac.max(frac);
        worst_max_ratio = worst_max_ratio.max(max_ratio);
        worst_face_core_ratio = worst_face_core_ratio.max(face_core_max_ratio);
    }

    json!({
        "probe_angle_deg": probe_deg,
        "stretched_area_fraction": round_dp(worst_frac, 6),
        "max_edge_stretch_ratio": round_dp(worst_max_ratio, 4),
        "face_core_max_stretch_ratio": round_dp(worst_face_core_ratio, 4),
    })
}

#[derive(Copy, Clone, Debug)]
struct HeapItem {
    dist: f64,
    node: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.node == other.node
    }
}

impl Eq for HeapItem {}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Exact 3x3 symmetric Jacobi eigensolver returning eigenvalues sorted descending and unit eigenvectors.
fn symmetric_eigen_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [DVec3; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..16 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        for &(i, j) in &[(0, 2), (1, 2)] {
            if a[i][j].abs() > max_off {
                max_off = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if max_off < 1e-13 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }

    let mut pairs = [
        (a[0][0], DVec3::new(v[0][0], v[1][0], v[2][0]).normalize_or_zero()),
        (a[1][1], DVec3::new(v[0][1], v[1][1], v[2][1]).normalize_or_zero()),
        (a[2][2], DVec3::new(v[0][2], v[1][2], v[2][2]).normalize_or_zero()),
    ];
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    (
        [pairs[0].0.max(0.0), pairs[1].0.max(0.0), pairs[2].0.max(0.0)],
        [pairs[0].1, pairs[1].1, pairs[2].1],
    )
}

fn pca_points(pts: &[DVec3]) -> (DVec3, [f64; 3], [DVec3; 3]) {
    if pts.is_empty() {
        return (DVec3::ZERO, [0.0; 3], [DVec3::X, DVec3::Y, DVec3::Z]);
    }
    let inv_n = 1.0 / (pts.len() as f64);
    let mut mean = DVec3::ZERO;
    for &p in pts {
        mean += p;
    }
    mean *= inv_n;

    let mut cov = [[0.0f64; 3]; 3];
    for &p in pts {
        let d = p - mean;
        cov[0][0] += d.x * d.x;
        cov[0][1] += d.x * d.y;
        cov[0][2] += d.x * d.z;
        cov[1][1] += d.y * d.y;
        cov[1][2] += d.y * d.z;
        cov[2][2] += d.z * d.z;
    }
    for row in &mut cov {
        for cell in row {
            *cell *= inv_n;
        }
    }
    cov[1][0] = cov[0][1];
    cov[2][0] = cov[0][2];
    cov[2][1] = cov[1][2];
    let (evals, evecs) = symmetric_eigen_3x3(cov);
    (mean, evals, evecs)
}

fn abstained(
    source_digest: Option<&str>,
    reason: &str,
    diagnostics: Value,
) -> Value {
    json!({
        "schema": ORGANIC_RIG_SCHEMA,
        "status": "abstained",
        "reason": reason,
        "source_digest": source_digest,
        "joints": [],
        "uncertain_roles": [],
        "meshes": [],
        "diagnostics": diagnostics,
    })
}

fn stratified_indices(len: usize, max_count: usize) -> Vec<usize> {
    if len <= max_count {
        return (0..len).collect();
    }
    let mut out = Vec::with_capacity(max_count);
    for k in 0..max_count {
        out.push((k * len) / max_count);
    }
    out
}

/// Multi-source Dijkstra over an adjacency list `(neighbor, edge_len)`.
/// Returns `(dist, prev, source_node)`.
fn multi_source_dijkstra(
    adj: &[Vec<(usize, f64)>],
    sources: &[usize],
    max_dist: f64,
) -> (Vec<f64>, Vec<Option<usize>>, Vec<Option<usize>>) {
    let n = adj.len();
    let mut dist = vec![f64::INFINITY; n];
    let mut prev = vec![None; n];
    let mut src = vec![None; n];
    let mut heap = BinaryHeap::new();
    for &s in sources {
        if s < n && dist[s] > 0.0 {
            dist[s] = 0.0;
            src[s] = Some(s);
            heap.push(HeapItem { dist: 0.0, node: s });
        }
    }
    while let Some(HeapItem { dist: d, node: u }) = heap.pop() {
        if d > dist[u] + 1e-12 || d > max_dist {
            continue;
        }
        let s_u = src[u];
        for &(v, w) in &adj[u] {
            let nd = d + w;
            if nd < dist[v] - 1e-12 && nd <= max_dist {
                dist[v] = nd;
                prev[v] = Some(u);
                src[v] = s_u;
                heap.push(HeapItem { dist: nd, node: v });
            }
        }
    }
    (dist, prev, src)
}

#[derive(Copy, Clone, Debug)]
struct TriBox {
    a: DVec3,
    b: DVec3,
    c: DVec3,
    ia: usize,
    ib: usize,
    ic: usize,
    bmin: DVec3,
    bmax: DVec3,
}

fn closest_point_and_bary_on_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> (DVec3, f64, f64, f64, f64) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 1.0, 0.0, 0.0, ap.length_squared());
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 0.0, 1.0, 0.0, bp.length_squared());
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = a + ab * v;
        return (q, 1.0 - v, v, 0.0, (p - q).length_squared());
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 0.0, 0.0, 1.0, cp.length_squared());
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = a + ac * w;
        return (q, 1.0 - w, 0.0, w, (p - q).length_squared());
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let q = b + (c - b) * w;
        return (q, 0.0, 1.0 - w, w, (p - q).length_squared());
    }
    let denom = 1.0 / (va + vb + vc).max(1e-18);
    let v = vb * denom;
    let w = vc * denom;
    let u = (1.0 - v - w).max(0.0);
    let q = a + ab * v + ac * w;
    (q, u, v, w, (p - q).length_squared())
}

fn point_to_triangle_dist_sq(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> f64 {
    closest_point_and_bary_on_triangle(p, a, b, c).4
}

/// Compute exact `(unsigned_dist, signed_outward_dist)` from world point `p` to component `comp`,
/// using angle/area-weighted outward vertex pseudonormals so points buried inside a closed host
/// return `signed_outward_dist <= 0.0` (0.0 exterior protrusion!).
fn surface_probe_to_comp(
    p: DVec3,
    comp: &ComponentStats,
    weld_pos: &[DVec3],
    comp_weld_norm: &[DVec3],
) -> (f64, f64) {
    let mut best2 = f64::INFINITY;
    let mut best_q = comp.centroid;
    let mut best_n = DVec3::Y;
    for &v in &comp.sample_verts {
        let q = weld_pos[v];
        let d2 = (p - q).length_squared();
        if d2 < best2 {
            best2 = d2;
            best_q = q;
            best_n = comp_weld_norm[v];
        }
    }
    for tb in &comp.tris {
        if aabb_dist_sq(p, tb.bmin, tb.bmax) >= best2 {
            continue;
        }
        let (q, u, v, w, d2) = closest_point_and_bary_on_triangle(p, tb.a, tb.b, tb.c);
        if d2 < best2 {
            best2 = d2;
            best_q = q;
            let pn = (comp_weld_norm[tb.ia] * u
                + comp_weld_norm[tb.ib] * v
                + comp_weld_norm[tb.ic] * w)
                .normalize_or_zero();
            if pn.length_squared() > 0.25 {
                best_n = pn;
            }
        }
    }
    let u_dist = best2.sqrt();
    let sd = (p - best_q).dot(best_n);
    (u_dist, sd)
}

fn aabb_dist_sq(p: DVec3, bmin: DVec3, bmax: DVec3) -> f64 {
    let dx = (bmin.x - p.x).max(p.x - bmax.x).max(0.0);
    let dy = (bmin.y - p.y).max(p.y - bmax.y).max(0.0);
    let dz = (bmin.z - p.z).max(p.z - bmax.z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

fn aabb_pair_dist(a_min: DVec3, a_max: DVec3, b_min: DVec3, b_max: DVec3) -> f64 {
    let dx = (a_min.x - b_max.x).max(b_min.x - a_max.x).max(0.0);
    let dy = (a_min.y - b_max.y).max(b_min.y - a_max.y).max(0.0);
    let dz = (a_min.z - b_max.z).max(b_min.z - a_max.z).max(0.0);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn min_dist_to_comp_surface(p: DVec3, comp: &ComponentStats, weld_pos: &[DVec3]) -> f64 {
    let mut best2 = f64::INFINITY;
    for &v in &comp.sample_verts {
        let d2 = (p - weld_pos[v]).length_squared();
        if d2 < best2 {
            best2 = d2;
        }
    }
    for tb in &comp.tris {
        if aabb_dist_sq(p, tb.bmin, tb.bmax) >= best2 {
            continue;
        }
        let d2 = point_to_triangle_dist_sq(p, tb.a, tb.b, tb.c);
        if d2 < best2 {
            best2 = d2;
        }
    }
    best2.sqrt()
}

#[derive(Debug, Clone)]
struct ComponentStats {
    verts: Vec<usize>,
    sample_verts: Vec<usize>,
    probe_verts: Vec<usize>,
    tris: Vec<TriBox>,
    area: f64,
    centroid: DVec3,
    bmin: DVec3,
    bmax: DVec3,
    extent: f64,
    flatness: f64,
    elongation: f64,
    major_axis: DVec3,
    protrusion_m: f64,
    is_ornament: bool,
    host_comp: Option<usize>,
}

/// Extract the 3D medial centerline and per-vertex geodesic distance strictly within one structural component
/// starting from its attachment boundary `attach_verts` against its parent component.
fn extract_component_centerline(
    comp: &ComponentStats,
    attach_verts: &[usize],
    parent_ctr: DVec3,
    p_socket: DVec3,
    weld_pos: &[DVec3],
    weld_area: &[f64],
    weld_adj: &[Vec<(usize, f64)>],
    char_diag: f64,
) -> (Vec<DVec3>, HashMap<usize, f64>, f64) {
    let nv = comp.verts.len();
    let mut local_idx: HashMap<usize, usize> = HashMap::with_capacity(nv);
    for (li, &wv) in comp.verts.iter().enumerate() {
        local_idx.insert(wv, li);
    }
    let mut local_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nv];
    for (li, &wv) in comp.verts.iter().enumerate() {
        for &(nb, d) in &weld_adj[wv] {
            if let Some(&nli) = local_idx.get(&nb) {
                local_adj[li].push((nli, d));
            }
        }
    }
    let mut srcs: Vec<usize> = attach_verts
        .iter()
        .filter_map(|wv| local_idx.get(wv).copied())
        .collect();
    if srcs.is_empty() && nv > 0 {
        let best_li = (0..nv)
            .min_by(|&a, &b| {
                (weld_pos[comp.verts[a]] - p_socket)
                    .length_squared()
                    .total_cmp(&(weld_pos[comp.verts[b]] - p_socket).length_squared())
            })
            .unwrap_or(0);
        srcs.push(best_li);
    }

    let (d_att, _, _) = multi_source_dijkstra(&local_adj, &srcs, f64::INFINITY);
    let socket_dist_parent = (p_socket - parent_ctr).length();
    let mut tip_li = 0usize;
    let mut best_out_d = -1.0f64;
    let mut fallback_li = 0usize;
    let mut fallback_d = -1.0f64;
    for li in 0..nv {
        let d = d_att[li];
        if !d.is_finite() {
            continue;
        }
        if d > fallback_d {
            fallback_d = d;
            fallback_li = li;
        }
        let dist_p = (weld_pos[comp.verts[li]] - parent_ctr).length();
        if dist_p >= socket_dist_parent - 0.02 * char_diag && d > best_out_d {
            best_out_d = d;
            tip_li = li;
        }
    }
    if best_out_d <= 1e-6 {
        tip_li = fallback_li;
        best_out_d = fallback_d.max(1e-6);
    }
    let l_geo = best_out_d.max(1e-6);

    let k_slices = ((l_geo / (0.032 * char_diag)).round() as usize).clamp(5, 14);
    let slice_step = l_geo / (k_slices as f64);
    let half_band = slice_step * 0.68;

    let mut pts = Vec::with_capacity(k_slices + 2);
    pts.push(p_socket);
    for si in 0..k_slices {
        let g_target = ((si as f64) + 0.5) * slice_step;
        let mut c = DVec3::ZERO;
        let mut a_sum = 0.0f64;
        for li in 0..nv {
            if d_att[li].is_finite() && (d_att[li] - g_target).abs() <= half_band {
                let wv = comp.verts[li];
                let aw = weld_area[wv].max(1e-9);
                c += weld_pos[wv] * aw;
                a_sum += aw;
            }
        }
        if a_sum > 1e-12 {
            let center = c / a_sum;
            if (center - *pts.last().unwrap()).length() >= 0.004 * char_diag {
                pts.push(center);
            }
        }
    }
    let tip_v_pos = weld_pos[comp.verts[tip_li]];
    let tip_pos = if pts.len() >= 2 {
        pts.last().unwrap().lerp(tip_v_pos, 0.55)
    } else {
        tip_v_pos
    };
    if (tip_pos - *pts.last().unwrap()).length() >= 0.003 * char_diag || pts.len() < 2 {
        pts.push(tip_pos);
    } else if let Some(last) = pts.last_mut() {
        *last = tip_pos;
    }

    let mut d_map = HashMap::with_capacity(nv);
    for li in 0..nv {
        let d = if d_att[li].is_finite() { d_att[li] } else { 0.0 };
        d_map.insert(comp.verts[li], d);
    }
    (pts, d_map, l_geo)
}

/// Screened harmonic diffusion restricted strictly to a single component's welded vertices & edges
/// and iterating only set bits of `mask` for fast O(|V_comp| * deg * |mask|) execution.
#[allow(clippy::too_many_arguments)]
fn diffuse_component_weights(
    comp_verts: &[usize],
    comp_id: usize,
    comp_of: &[usize],
    weld_adj: &[Vec<(usize, f64)>],
    w_seed: &[f64],
    alpha: &[f64],
    mask: u64,
    n_joints: usize,
    min_edge_w: f64,
    passes: usize,
    w_cur: &mut [f64],
) {
    let mut active_joints = Vec::new();
    let mut m = mask;
    while m != 0 {
        let j = m.trailing_zeros() as usize;
        m &= m - 1;
        if j < n_joints {
            active_joints.push(j);
        }
    }
    if active_joints.is_empty() {
        return;
    }
    for &u in comp_verts {
        let off = u * n_joints;
        for &j in &active_joints {
            w_cur[off + j] = w_seed[off + j];
        }
    }
    let mut acc = vec![0.0f64; active_joints.len()];
    for _ in 0..passes {
        for &u in comp_verts {
            let a_u = alpha[u];
            let off = u * n_joints;
            for (k, &j) in active_joints.iter().enumerate() {
                acc[k] = a_u * w_seed[off + j];
            }
            let mut w_sum = a_u;
            for &(nb, d_edge) in &weld_adj[u] {
                if comp_of[nb] != comp_id {
                    continue;
                }
                let ew = 1.0 / d_edge.max(min_edge_w);
                w_sum += ew;
                let nb_off = nb * n_joints;
                for (k, &j) in active_joints.iter().enumerate() {
                    acc[k] += ew * w_cur[nb_off + j];
                }
            }
            let mut row_tot = 0.0f64;
            for (k, &j) in active_joints.iter().enumerate() {
                let val = (acc[k] / w_sum).max(0.0);
                w_cur[off + j] = val;
                row_tot += val;
            }
            if row_tot > 1e-12 {
                let inv_t = 1.0 / row_tot;
                for &j in &active_joints {
                    w_cur[off + j] *= inv_t;
                }
            }
        }
    }
}

/// Bind all detached ornaments & linings strictly against their resolved `structural_host` component!
/// Compact ornaments (eyeballs, pupils, smile, wink, buttons, nubs) or ornaments on rigid hosts bind
/// rigidly and uniformly; elongated curved linings on multi-bone appendages (e.g., inner-ear lining)
/// copy smooth weights strictly from their host component's vertices!
#[allow(clippy::too_many_arguments)]
fn bind_ornaments_to_hosts(
    comps: &[ComponentStats],
    comp_of: &[usize],
    weld_pos: &[DVec3],
    weld_adj: &[Vec<(usize, f64)>],
    struct_verts: &[usize],
    n_joints: usize,
    char_diag: f64,
    rigid_host_comps: &[bool],
    w_cur: &mut [f64],
) -> usize {
    let w_struct_snap = w_cur.to_vec();
    let min_edge_w = (1e-4 * char_diag).max(1e-6);

    // Helper: sample k nearest vertices strictly from `host_verts` (falls back to `struct_verts` if empty)
    let sample_from_verts = |query_p: DVec3, host_verts: &[usize], k_near: usize| -> Vec<f64> {
        let pool = if host_verts.is_empty() {
            struct_verts
        } else {
            host_verts
        };
        let mut cands: Vec<(f64, usize)> = Vec::with_capacity(pool.len());
        for &sv in pool {
            cands.push(((weld_pos[sv] - query_p).length_squared(), sv));
        }
        let k = k_near.max(1).min(cands.len());
        if k == 0 {
            let mut out = vec![0.0f64; n_joints];
            out[0] = 1.0;
            return out;
        }
        cands.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        cands.truncate(k);
        let mut out = vec![0.0f64; n_joints];
        let mut w_tot = 0.0f64;
        let eps_d = (0.0025 * char_diag).powi(2);
        for &(d2, sv) in &cands {
            let wt = 1.0 / (d2 + eps_d);
            w_tot += wt;
            let off = sv * n_joints;
            for j in 0..n_joints {
                out[j] += wt * w_struct_snap[off + j];
            }
        }
        if w_tot > 1e-12 {
            for v in &mut out {
                *v /= w_tot;
            }
        } else {
            out[0] = 1.0;
        }
        out
    };

    let mut ornament_bound_rigidly_count = 0usize;
    let mut acc = vec![0.0f64; n_joints];
    for (ci, c) in comps.iter().enumerate() {
        if !c.is_ornament {
            continue;
        }
        let host_id = c.host_comp.filter(|&h| h < comps.len() && !comps[h].is_ornament);
        let host_verts: &[usize] = match host_id {
            Some(h) => &comps[h].verts,
            None => struct_verts,
        };
        let host_is_rigid = host_id.is_some_and(|h| rigid_host_comps.get(h).copied().unwrap_or(false));
        let is_compact_ornament = c.extent < 0.14 * char_diag
            || (c.extent < 0.17 * char_diag && c.elongation < 1.50 && c.flatness > 0.25);

        if host_is_rigid || is_compact_ornament {
            // Rigid coherent binding strictly from `host_verts`:
            let mut avg_w = vec![0.0f64; n_joints];
            let probes = stratified_indices(c.verts.len(), 16);
            for &pi in &probes {
                let sw = sample_from_verts(weld_pos[c.verts[pi]], host_verts, 8);
                for j in 0..n_joints {
                    avg_w[j] += sw[j];
                }
            }
            let sum: f64 = avg_w.iter().sum();
            if sum > 1e-12 {
                for v in &mut avg_w {
                    *v /= sum;
                }
            } else {
                avg_w[0] = 1.0;
            }
            if let Some((dom_j, &dom_w)) = avg_w
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
            {
                if dom_w >= 0.50 {
                    for v in &mut avg_w {
                        *v = 0.0;
                    }
                    avg_w[dom_j] = 1.0;
                }
            }
            for &wv in &c.verts {
                let off = wv * n_joints;
                w_cur[off..(off + n_joints)].copy_from_slice(&avg_w);
            }
            ornament_bound_rigidly_count += 1;
        } else {
            // Elongated curved lining spanning a multi-bone appendage (e.g., inner-ear lining):
            // sample strictly from `host_verts` per vertex + smooth strictly within this lining!
            for &wv in &c.verts {
                let sw = sample_from_verts(weld_pos[wv], host_verts, 6);
                let off = wv * n_joints;
                w_cur[off..(off + n_joints)].copy_from_slice(&sw);
            }
            for _ in 0..10 {
                let snap = w_cur.to_vec();
                for &u in &c.verts {
                    let off = u * n_joints;
                    for j in 0..n_joints {
                        acc[j] = 0.45 * snap[off + j];
                    }
                    let mut wt = 0.45;
                    for &(nb, d) in &weld_adj[u] {
                        if comp_of[nb] != ci {
                            continue;
                        }
                        let ew = 1.0 / d.max(min_edge_w);
                        wt += ew;
                        let noff = nb * n_joints;
                        for j in 0..n_joints {
                            acc[j] += ew * snap[noff + j];
                        }
                    }
                    for j in 0..n_joints {
                        w_cur[off + j] = acc[j] / wt;
                    }
                }
            }
        }
    }
    ornament_bound_rigidly_count
}

#[derive(Debug, Clone)]
struct MedialNode {
    pos: DVec3,
    radius: f64,
    parent: Option<usize>,
    children: Vec<usize>,
    owned_proxies: Vec<usize>,
}

#[derive(Debug, Clone)]
struct ChainSegment {
    /// Medial node indices running parent_hub -> ... -> end_node (inclusive of both ends).
    mnodes: Vec<usize>,
    parent_hub: usize,
    end_node: usize,
    is_leaf: bool,
    polyline_len: f64,
    max_radius: f64,
    median_radius: f64,
    role_group: String, // "spine" | "head" | "ear" | "wing" | "fin" | "forelimb" | "hindlimb" | "limb" | "tail" | "branch" | "attachment"
    role_confidence: f64,
    topology_role: String,
    uncertainty_reason: Option<String>,
    candidate_roles: Vec<String>,
    order_key: f64,
}

#[derive(Debug, Clone)]
struct FinalJoint {
    id: String,
    parent_idx: Option<usize>,
    position: DVec3,
    role: String,
    role_confidence: f64,
    topology_role: String,
    overridden: bool,
    uncertainty_reason: Option<String>,
    candidate_roles: Vec<String>,
    branch_id: usize,
    is_tip: bool,
    rest_front: Option<DVec3>,
}

#[derive(Debug, Clone)]
struct BoneSegment {
    /// Joint index that owns deformation along `a -> b`.
    deform_joint: usize,
    /// Child joint index at `b` (for blending near `t -> 1`).
    child_joint: usize,
    a: DVec3,
    b: DVec3,
    branch_id: usize,
    is_terminal_segment: bool,
    is_collar_segment: bool,
}

#[allow(clippy::too_many_arguments)]
fn push_organic_joint(
    final_joints: &mut Vec<FinalJoint>,
    id: String,
    p_idx: usize,
    pos: DVec3,
    role: &str,
    br_id: usize,
    is_tip: bool,
    min_bone_len: f64,
    up: DVec3,
) -> usize {
    let p_pos = final_joints[p_idx].position;
    let adj_pos = if (pos - p_pos).length() < min_bone_len {
        let dir = (pos - p_pos).normalize_or_zero();
        let d = if dir.length_squared() > 0.5 { dir } else { up };
        p_pos + d * min_bone_len
    } else {
        pos
    };
    let j = final_joints.len();
    final_joints.push(FinalJoint {
        id,
        parent_idx: Some(p_idx),
        position: adj_pos,
        role: role.into(),
        role_confidence: if role.starts_with("branch") { 0.42 } else { 0.88 },
        topology_role: default_topology_role(role).into(),
        overridden: false,
        uncertainty_reason: None,
        candidate_roles: Vec::new(),
        branch_id: br_id,
        is_tip,
        rest_front: None,
    });
    j
}

/// C^1 rounded-linear ramp in `[0, 1]` with bounded peak derivative `1 / 0.88 ~= 1.136`
/// (33% lower peak LBS triangle compression than cubic smoothstep's `1.5` peak slope).
fn soft_linear(u: f64) -> f64 {
    let x = u.clamp(0.0, 1.0);
    if x < 0.12 {
        x * x / (2.0 * 0.12 * 0.88)
    } else if x > 0.88 {
        let r = 1.0 - x;
        1.0 - r * r / (2.0 * 0.12 * 0.88)
    } else {
        (x - 0.06) / 0.88
    }
}

fn closest_point_on_segment(p: DVec3, a: DVec3, b: DVec3) -> (f64, f64) {
    let ab = b - a;
    let l2 = ab.length_squared();
    if l2 < 1e-12 {
        return (0.0, (p - a).length());
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    let proj = a + ab * t;
    (t, (p - proj).length())
}

fn sample_polyline_at_frac(pts: &[DVec3], frac: f64) -> DVec3 {
    if pts.is_empty() {
        return DVec3::ZERO;
    }
    if pts.len() == 1 {
        return pts[0];
    }
    let mut cum = vec![0.0f64; pts.len()];
    for i in 1..pts.len() {
        cum[i] = cum[i - 1] + (pts[i] - pts[i - 1]).length();
    }
    let total = *cum.last().unwrap();
    if total < 1e-9 {
        return *pts.last().unwrap();
    }
    let target = frac.clamp(0.0, 1.0) * total;
    for i in 1..pts.len() {
        if cum[i] >= target {
            let span = (cum[i] - cum[i - 1]).max(1e-12);
            let u = ((target - cum[i - 1]) / span).clamp(0.0, 1.0);
            return pts[i - 1].lerp(pts[i], u);
        }
    }
    *pts.last().unwrap()
}

/// Find the bend point (highest local angle change in `[0.35, 0.68]` of arc length, else `0.52`).
fn sample_polyline_knee_or_mid(pts: &[DVec3]) -> DVec3 {
    if pts.len() <= 2 {
        return sample_polyline_at_frac(pts, 0.52);
    }
    let mut cum = vec![0.0f64; pts.len()];
    for i in 1..pts.len() {
        cum[i] = cum[i - 1] + (pts[i] - pts[i - 1]).length();
    }
    let total = *cum.last().unwrap();
    if total < 1e-9 {
        return sample_polyline_at_frac(pts, 0.52);
    }
    let mut best_idx = None;
    let mut best_bend = 0.20f64; // require noticeable bend (> ~11 deg) to prefer over exact midpoint
    for i in 1..(pts.len() - 1) {
        let f = cum[i] / total;
        if !(0.34..=0.68).contains(&f) {
            continue;
        }
        let d0 = (pts[i] - pts[i - 1]).normalize_or_zero();
        let d1 = (pts[i + 1] - pts[i]).normalize_or_zero();
        if d0.length_squared() > 0.5 && d1.length_squared() > 0.5 {
            let bend = 1.0 - d0.dot(d1).clamp(-1.0, 1.0);
            if bend > best_bend {
                best_bend = bend;
                best_idx = Some(i);
            }
        }
    }
    if let Some(bi) = best_idx {
        pts[bi]
    } else {
        sample_polyline_at_frac(pts, 0.52)
    }
}

/// Fair the weights of a single continuous skin at a scale independent of tessellation.
/// The nearest-segment seeds can jump inside one triangle, even in dense meshes.
/// Restrict each compact support to the surface reachable inside its ball, so
/// close but disjoint sheets (e.g. two legs) cannot smooth into one another.
#[allow(clippy::too_many_arguments)]
fn fair_skin(
    verts: &[usize],
    pos: &[DVec3],
    area: &[f64],
    adj: &[Vec<(usize, f64)>],
    masks: &[u64],
    parents: &[usize],
    radius: f64,
    weights: &mut [f64],
) {
    if radius <= 0.0 || parents.is_empty() {
        return;
    }
    let n = parents.len();
    let mut sum = vec![0.; weights.len()];
    let mut seen = vec![usize::MAX; pos.len()];
    let mut covered = vec![false; pos.len()];
    let mut support = Vec::new();
    let mut mean = vec![0.; n];
    let mut work = 0usize;

    // An area-weighted partition of unity on overlapping surface patches.
    // Use a sparse set of centres rather than a quadratic all-vertex filter.
    let r2 = radius * radius;
    let work_limit = 85_000_000usize.max(verts.len().saturating_mul(6000));
    for &c in verts {
        if covered[c] {
            continue;
        }
        support.clear();
        support.push((c, 1.0f64));
        seen[c] = c;
        mean.fill(0.);
        let mut i = 0;
        let mut mass = 0.;
        while i < support.len() {
            let (u, w) = support[i];
            let m = area[u] * w;
            mass += m;
            for j in 0..n {
                mean[j] += m * weights[u * n + j];
            }
            i += 1;
            work += adj[u].len();
            // Keep the unfiltered fields intact on pathological folded meshes.
            if work > work_limit {
                return;
            }
            for &(v, _) in &adj[u] {
                if seen[v] == c {
                    continue;
                }
                seen[v] = c;
                let d2 = pos[v].distance_squared(pos[c]) / r2;
                if d2 < 1. {
                    covered[v] |= d2 < 0.045;
                    support.push((v, (1. - d2).powi(3)));
                }
            }
        }
        if mass <= 0. {
            continue;
        }
        for &(u, w) in &support {
            for j in 0..n {
                sum[u * n + j] += w * mean[j] / mass;
            }
        }
    }

    // Enforce branch exclusions continuously. Return weight to the parent as
    // the forbidden seam approaches, then do the same for its own parent.
    for j in (1..n).rev() {
        let bit = 1u64 << j;
        let seeds: Vec<_> = verts
            .iter()
            .copied()
            .filter(|&u| masks[u] & bit == 0 && adj[u].iter().any(|&(v, _)| masks[v] & bit != 0))
            .collect();
        let taper = radius * 0.86;
        let (dist, _, _) = multi_source_dijkstra(adj, &seeds, taper);
        for &u in verts {
            let t = if masks[u] & bit == 0 {
                0.
            } else {
                (dist[u] / taper).min(1.)
            };
            let transfer = sum[u * n + j] * (1. - t * t * (3. - 2. * t));
            sum[u * n + j] -= transfer;
            sum[u * n + parents[j]] += transfer;
        }
    }

    for &u in verts {
        let row = &mut sum[u * n..(u + 1) * n];
        // Soft threshold at the fifth influence to avoid a hard swap when
        // two candidates for the final glTF weight cross on the skin.
        let mut best = [0.0; 5];
        for &x in row.iter() {
            let mut x = x;
            for b in &mut best {
                if x > *b {
                    std::mem::swap(&mut x, b);
                }
            }
        }
        let floor = best[4];
        let total: f64 = row.iter().map(|w| (w - floor).max(0.)).sum();
        if total > 1e-12 {
            for j in 0..n {
                weights[u * n + j] = (row[j] - floor).max(0.) / total;
            }
        }
    }
}

#[test]
fn fairing_tapers_at_seams_and_keeps_close_disjoint_limbs_separate() {
    let mut pos = Vec::new();
    let mut adj = vec![vec![]; 102];
    let mut weights = Vec::new();
    let mut mask = Vec::new();
    for i in 0..102 {
        let x = i % 51;
        pos.push(DVec3::new(x as f64, if i >= 51 { 0.001 } else { 0. }, 0.));
        if x > 0 {
            adj[i].push((i - 1, 1.));
            adj[i - 1].push((i, 1.));
        }
        let a = if i < 51 && x >= 20 { 1. } else { 0. };
        weights.extend([1. - a, a]);
        mask.push(if x < 20 { 1 } else { 3 });
    }
    fair_skin(
        &(0..102).collect::<Vec<_>>(),
        &pos,
        &[1.; 102],
        &adj,
        &mask,
        &[0, 0],
        10.,
        &mut weights,
    );
    for i in 0..102 {
        let w = weights[2 * i + 1];
        assert!((1. - w - weights[2 * i]).abs() < 1e-12);
        if !(20..51).contains(&i) {
            assert_eq!(w, 0.);
        }
        if i % 51 > 0 {
            assert!((w - weights[2 * i - 1]).abs() < 0.22);
        }
    }
    assert!(weights[2 * 35 + 1] > 0.99);
}

fn normalize_top4(weights_slice: &[f64], fallback_joint: usize) -> ([u16; 4], [f64; 4]) {
    let mut pairs: Vec<(usize, f64)> = weights_slice
        .iter()
        .enumerate()
        .filter_map(|(j, &w)| {
            if w.is_finite() && w > 1e-6 {
                Some((j, w))
            } else {
                None
            }
        })
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.truncate(4);
    // Drop negligible micro-weights < 1e-4 unless it would empty the list
    if pairs.len() > 1 {
        pairs.retain(|&(_, w)| w >= 1e-4);
    }
    let sum: f64 = pairs.iter().map(|&(_, w)| w).sum();
    if pairs.is_empty() || sum <= 1e-12 {
        return ([fallback_joint as u16, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    let mut j_out = [0u16; 4];
    let mut w_out = [0.0f64; 4];
    let mut acc = 0.0f64;
    for (slot, &(j, w)) in pairs.iter().enumerate() {
        j_out[slot] = j as u16;
        if slot > 0 {
            let rw = round_dp(w / sum, 6).clamp(0.0, 1.0);
            w_out[slot] = rw;
            acc += rw;
        }
    }
    w_out[0] = round_dp((1.0 - acc).clamp(0.0, 1.0), 6);
    // Final exact renormalization in case rounding left residual > 1e-7
    let tot = w_out[0] + w_out[1] + w_out[2] + w_out[3];
    if (tot - 1.0).abs() > 1e-7 && tot > 1e-12 {
        w_out[0] = (w_out[0] + (1.0 - tot)).clamp(0.0, 1.0);
    }
    (j_out, w_out)
}

/// Independent weight & seam integrity verification helper (also callable in tests on corrupted weights).
pub fn audit_skin_weights(
    mesh_vertices: &[Vec<[f64; 3]>],
    mesh_joints: &[Vec<[u16; 4]>],
    mesh_weights: &[Vec<[f64; 4]>],
    joint_count: usize,
    weld_eps: f64,
) -> (f64, f64, usize) {
    let mut max_sum_err = 0.0f64;
    let mut out_of_range = 0usize;
    let mut cell_map: HashMap<(i64, i64, i64), Vec<(DVec3, [u16; 4], [f64; 4])>> = HashMap::new();
    let inv_eps = 1.0 / weld_eps.max(1e-6);
    let mut max_seam_diff = 0.0f64;

    for m in 0..mesh_vertices.len() {
        let verts = &mesh_vertices[m];
        let jts = &mesh_joints[m];
        let wts = &mesh_weights[m];
        for v in 0..verts.len() {
            let p = DVec3::from_array(verts[v]);
            let j4 = jts[v];
            let w4 = wts[v];
            let mut sum = 0.0f64;
            for k in 0..4 {
                if (j4[k] as usize) >= joint_count {
                    out_of_range += 1;
                }
                if !w4[k].is_finite() || w4[k] < -1e-9 || w4[k] > 1.0 + 1e-9 {
                    out_of_range += 1;
                }
                sum += w4[k];
            }
            max_sum_err = max_sum_err.max((sum - 1.0).abs());

            let gx = (p.x * inv_eps).round() as i64;
            let gy = (p.y * inv_eps).round() as i64;
            let gz = (p.z * inv_eps).round() as i64;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = cell_map.get(&(gx + dx, gy + dy, gz + dz)) {
                            for &(bp, bj, bw) in bucket {
                                if (bp - p).length_squared() <= weld_eps * weld_eps {
                                    // Compare L1 weight distribution across joint indices
                                    let mut map_a: HashMap<u16, f64> = HashMap::new();
                                    for k in 0..4 {
                                        if w4[k] > 0.0 {
                                            *map_a.entry(j4[k]).or_insert(0.0) += w4[k];
                                        }
                                        if bw[k] > 0.0 {
                                            *map_a.entry(bj[k]).or_insert(0.0) -= bw[k];
                                        }
                                    }
                                    let l1: f64 = map_a.values().map(|x| x.abs()).sum();
                                    max_seam_diff = max_seam_diff.max(l1);
                                }
                            }
                        }
                    }
                }
            }
            cell_map.entry((gx, gy, gz)).or_default().push((p, j4, w4));
        }
    }
    (max_seam_diff, max_sum_err, out_of_range)
}

// Eight geodesic landmarks leave room for four feet and four other
// extremities. Only expand this budget and average both torso flanks
// if an additional support is visible. On a compact body, a global
// centre can absorb the head and move the joints that drive capture.
// Count separate surface components at ankle height. Ignore small
// disconnected details and never cross a virtual bridge.
fn count_contact_patches(
    proxy_pos: &[DVec3],
    proxy_area: &[f64],
    proxy_adj: &[Vec<(usize, f64)>],
    p_is_bridge: &HashMap<(usize, usize), bool>,
    up: DVec3,
    char_diag: f64,
) -> usize {
    let floor = proxy_pos
        .iter()
        .map(|v| v.dot(up))
        .fold(f64::INFINITY, f64::min);
    let ceiling = proxy_pos
        .iter()
        .map(|v| v.dot(up))
        .fold(f64::NEG_INFINITY, f64::max);
    let h = ceiling - floor;
    let mut visited = vec![false; proxy_pos.len()];
    let mut contacts = Vec::<DVec3>::new();
    for i in 0..proxy_pos.len() {
        if visited[i] || proxy_pos[i].dot(up) > floor + 0.07 * h {
            continue;
        }
        let mut stack = vec![i];
        visited[i] = true;
        let mut area = 0.0;
        let mut center = DVec3::ZERO;
        let mut bottom = ceiling;
        while let Some(u) = stack.pop() {
            bottom = bottom.min(proxy_pos[u].dot(up));
            area += proxy_area[u];
            center += proxy_pos[u] * proxy_area[u];
            for &(v, _) in &proxy_adj[u] {
                if !visited[v]
                    && proxy_pos[v].dot(up) <= floor + 0.10 * h
                    && !p_is_bridge.contains_key(&(u.min(v), u.max(v)))
                {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        if bottom > floor + 0.045 * h || area < 0.00012 * char_diag.powi(2) {
            continue;
        }
        let center = center / area;
        if contacts
            .iter()
            .all(|v| v.distance(center) > 0.06 * char_diag)
        {
            contacts.push(center);
        }
    }
    contacts.len()
}

#[cfg(test)]
fn many_contact_patches(
    proxy_pos: &[DVec3],
    proxy_area: &[f64],
    proxy_adj: &[Vec<(usize, f64)>],
    p_is_bridge: &HashMap<(usize, usize), bool>,
    up: DVec3,
    char_diag: f64,
) -> bool {
    count_contact_patches(proxy_pos, proxy_area, proxy_adj, p_is_bridge, up, char_diag) > 4
}

#[test]
fn stance_budget_preserves_compact_and_merges_connected_contacts() {
    let mut p = (0..6)
        .map(|i| DVec3::new(0.3 * (i % 3) as f64, 0.0, (i / 3) as f64))
        .collect::<Vec<_>>();
    p.push(DVec3::Y);
    let mut edges = vec![vec![]; 7];
    let mut area = [0.025; 7];
    let test = |edges: &[Vec<(usize, f64)>], weights: &[f64], virtual_link: bool| {
        let bridges = if virtual_link {
            HashMap::from([((0, 1), true)])
        } else {
            HashMap::new()
        };
        many_contact_patches(&p, weights, edges, &bridges, DVec3::Y, 2.0)
    };
    assert!(test(&edges, &area, false));
    area[5] = 1e-7;
    edges[0].push((1, 0.3));
    edges[1].push((0, 0.3));
    assert!(!test(&edges, &area, false));
    assert!(test(&edges, &area, true));
    area[4] = 1e-7;
    assert!(!test(&edges, &area, true));
}

/// Primary entry point for `op: "organic_rig"`.
pub fn run_organic_rig(request: &Value) -> Result<Value, String> {
    let source_digest = request
        .get("source_digest")
        .and_then(|v| v.as_str())
        .map(String::from);

    let up_raw = request
        .get("up")
        .and_then(|v| serde_json::from_value::<[f64; 3]>(v.clone()).ok())
        .unwrap_or([0.0, 1.0, 0.0]);
    let up_v = DVec3::from_array(up_raw);
    let up = if up_v.is_finite() && up_v.length_squared() > 1e-8 {
        up_v.normalize()
    } else {
        DVec3::Y
    };

    let view_raw = request
        .get("view_axis")
        .and_then(|v| serde_json::from_value::<[f64; 3]>(v.clone()).ok())
        .unwrap_or([0.0, 0.0, 1.0]);
    let view_v = DVec3::from_array(view_raw);
    let _view_axis = if view_v.is_finite() && view_v.length_squared() > 1e-8 {
        view_v.normalize()
    } else {
        DVec3::Z
    };

    // Parse & validate optional `role_overrides` fail-closed before touching geometry
    let role_overrides = match parse_role_overrides(request) {
        Ok(m) => m,
        Err(diag) => {
            return Ok(abstained(
                source_digest.as_deref(),
                "invalid_role_override",
                diag,
            ));
        }
    };

    // --- Stage 0: Strict Fail-Closed Mesh Validation ---
    let meshes_val = match request.get("meshes") {
        Some(v) => v,
        None => {
            return Ok(abstained(
                source_digest.as_deref(),
                "invalid_mesh_input",
                json!({ "error": "missing_meshes_array" }),
            ));
        }
    };
    let meshes: Vec<OrganicMeshInput> = match serde_json::from_value(meshes_val.clone()) {
        Ok(m) => m,
        Err(e) => {
            return Ok(abstained(
                source_digest.as_deref(),
                "invalid_mesh_input",
                json!({ "error": format!("malformed_meshes: {e}") }),
            ));
        }
    };
    if meshes.is_empty() {
        return Ok(abstained(
            source_digest.as_deref(),
            "invalid_mesh_input",
            json!({ "error": "empty_meshes" }),
        ));
    }

    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    let mut g_min = DVec3::splat(f64::INFINITY);
    let mut g_max = DVec3::splat(f64::NEG_INFINITY);

    for (mi, m) in meshes.iter().enumerate() {
        let nv = m.vertices.len();
        total_verts += nv;
        total_tris += m.triangles.len();
        for (vi, v) in m.vertices.iter().enumerate() {
            if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
                return Ok(abstained(
                    source_digest.as_deref(),
                    "invalid_mesh_input",
                    json!({ "error": "non_finite_vertex", "mesh_index": mi, "vertex_index": vi }),
                ));
            }
            let p = DVec3::from_array(*v);
            g_min = g_min.min(p);
            g_max = g_max.max(p);
        }
        for (ti, tri) in m.triangles.iter().enumerate() {
            if (tri[0] as usize) >= nv || (tri[1] as usize) >= nv || (tri[2] as usize) >= nv {
                return Ok(abstained(
                    source_digest.as_deref(),
                    "invalid_mesh_input",
                    json!({ "error": "triangle_index_out_of_bounds", "mesh_index": mi, "triangle_index": ti }),
                ));
            }
        }
        if let Some(cols) = &m.colors {
            if cols.len() != nv {
                return Ok(abstained(
                    source_digest.as_deref(),
                    "invalid_mesh_input",
                    json!({
                        "error": "colors_length_mismatch",
                        "mesh_index": mi,
                        "vertex_count": nv,
                        "color_count": cols.len(),
                    }),
                ));
            }
            for (vi, c) in cols.iter().enumerate() {
                if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
                    return Ok(abstained(
                        source_digest.as_deref(),
                        "invalid_mesh_input",
                        json!({ "error": "non_finite_color", "mesh_index": mi, "vertex_index": vi }),
                    ));
                }
            }
        }
        if let Some(bc) = m.base_color {
            if !bc[0].is_finite() || !bc[1].is_finite() || !bc[2].is_finite() {
                return Ok(abstained(
                    source_digest.as_deref(),
                    "invalid_mesh_input",
                    json!({ "error": "non_finite_base_color", "mesh_index": mi }),
                ));
            }
        }
        if let Some(rough) = m.roughness {
            if !rough.is_finite() {
                return Ok(abstained(
                    source_digest.as_deref(),
                    "invalid_mesh_input",
                    json!({ "error": "non_finite_roughness", "mesh_index": mi }),
                ));
            }
        }
    }

    if total_verts < 8 || total_tris < 4 || !g_min.is_finite() || !g_max.is_finite() {
        return Ok(abstained(
            source_digest.as_deref(),
            "degenerate_geometry",
            json!({ "total_vertex_count": total_verts, "total_triangle_count": total_tris }),
        ));
    }

    let span = g_max - g_min;
    let char_diag = span.length();
    if !char_diag.is_finite() || char_diag < 1e-4 || char_diag > 1e4 {
        return Ok(abstained(
            source_digest.as_deref(),
            "degenerate_geometry",
            json!({ "char_diag_m": char_diag }),
        ));
    }

    // --- Stage 0b: Exact Single-Linkage Union-Find Spatial Vertex Welding ---
    // Scale-relative UV-seam tolerance (`1e-5 * char_diag`): unions EVERY pair of vertices within
    // `weld_eps` into one equivalence class so transitive chains on dense meshes can NEVER split
    // across adjacent welded IDs. Guarantees `max_seam_weight_diff == 0.0` by construction!
    let weld_eps = (char_diag * 1e-5).clamp(1e-6, 1e-4);
    let inv_eps = 1.0 / weld_eps;
    let weld_eps_sq = weld_eps * weld_eps;

    let mut all_raw_pos: Vec<DVec3> = Vec::with_capacity(total_verts);
    let mut mesh_offsets: Vec<usize> = Vec::with_capacity(meshes.len());
    for m in &meshes {
        mesh_offsets.push(all_raw_pos.len());
        for v in &m.vertices {
            all_raw_pos.push(DVec3::from_array(*v));
        }
    }
    let mut uf_parent: Vec<usize> = (0..total_verts).collect();
    let uf_find = |mut x: usize, parent: &mut [usize]| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    let mut raw_grid: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::with_capacity(total_verts);
    for idx in 0..total_verts {
        let p = all_raw_pos[idx];
        let gx = (p.x * inv_eps).round() as i64;
        let gy = (p.y * inv_eps).round() as i64;
        let gz = (p.z * inv_eps).round() as i64;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = raw_grid.get(&(gx + dx, gy + dy, gz + dz)) {
                        for &other in bucket {
                            if (all_raw_pos[other] - p).length_squared() <= weld_eps_sq {
                                let ra = uf_find(idx, &mut uf_parent);
                                let rb = uf_find(other, &mut uf_parent);
                                if ra != rb {
                                    let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                                    uf_parent[hi] = lo;
                                }
                            }
                        }
                    }
                }
            }
        }
        raw_grid.entry((gx, gy, gz)).or_default().push(idx);
    }

    let mut root_to_wid: HashMap<usize, usize> = HashMap::new();
    let mut weld_pos_sum: Vec<DVec3> = Vec::new();
    let mut weld_pos_cnt: Vec<usize> = Vec::new();
    let mut weld_of: Vec<Vec<usize>> = Vec::with_capacity(meshes.len());
    for (mi, m) in meshes.iter().enumerate() {
        let base = mesh_offsets[mi];
        let mut map_m = Vec::with_capacity(m.vertices.len());
        for vi in 0..m.vertices.len() {
            let r = uf_find(base + vi, &mut uf_parent);
            let wid = match root_to_wid.get(&r) {
                Some(&w) => w,
                None => {
                    let w = weld_pos_sum.len();
                    root_to_wid.insert(r, w);
                    weld_pos_sum.push(DVec3::ZERO);
                    weld_pos_cnt.push(0);
                    w
                }
            };
            weld_pos_sum[wid] += all_raw_pos[base + vi];
            weld_pos_cnt[wid] += 1;
            map_m.push(wid);
        }
        weld_of.push(map_m);
    }
    let weld_pos: Vec<DVec3> = weld_pos_sum
        .into_iter()
        .zip(weld_pos_cnt)
        .map(|(s, c)| s / (c.max(1) as f64))
        .collect();

    let n_weld = weld_pos.len();
    if n_weld < 20 {
        return Ok(abstained(
            source_digest.as_deref(),
            "monolithic_no_articulated_extremities",
            json!({
                "total_vertex_count": total_verts,
                "total_triangle_count": total_tris,
                "welded_vertex_count": n_weld,
                "reason_detail": "too_few_welded_vertices_for_articulated_organic_form",
            }),
        ));
    }
    let mut weld_norm_acc = vec![DVec3::ZERO; n_weld];
    let mut weld_area = vec![0.0f64; n_weld];
    let mut edge_map: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n_weld];
    let mut total_area = 0.0f64;

    // Optional per-vertex RGB colors or additive material base_color / roughness / material_id cues
    // averaged cleanly onto welded vertices.
    let used_vertex_colors = meshes
        .iter()
        .any(|m| m.colors.is_some() || m.base_color.is_some());
    let used_material_cues = meshes
        .iter()
        .any(|m| m.roughness.is_some() || m.material_id.is_some());
    let mut weld_color_sum = vec![DVec3::ZERO; n_weld];
    let mut weld_color_cnt = vec![0u32; n_weld];
    let mut weld_rough_sum = vec![0.0f64; n_weld];
    let mut weld_rough_cnt = vec![0u32; n_weld];
    let mut weld_mat_id: Vec<Option<u32>> = vec![None; n_weld];
    if used_vertex_colors || used_material_cues {
        for (mi, m) in meshes.iter().enumerate() {
            let wmap = &weld_of[mi];
            if let Some(cols) = &m.colors {
                for (vi, c) in cols.iter().enumerate() {
                    let wid = wmap[vi];
                    weld_color_sum[wid] += DVec3::new(
                        c[0].clamp(0.0, 1.0),
                        c[1].clamp(0.0, 1.0),
                        c[2].clamp(0.0, 1.0),
                    );
                    weld_color_cnt[wid] += 1;
                }
            } else if let Some(bc) = m.base_color {
                let c = DVec3::new(
                    bc[0].clamp(0.0, 1.0),
                    bc[1].clamp(0.0, 1.0),
                    bc[2].clamp(0.0, 1.0),
                );
                for &wid in wmap {
                    weld_color_sum[wid] += c;
                    weld_color_cnt[wid] += 1;
                }
            }
            if let Some(r) = m.roughness {
                let rc = r.clamp(0.0, 1.0);
                for &wid in wmap {
                    weld_rough_sum[wid] += rc;
                    weld_rough_cnt[wid] += 1;
                }
            }
            if let Some(mid) = m.material_id {
                for &wid in wmap {
                    if weld_mat_id[wid].is_none() {
                        weld_mat_id[wid] = Some(mid);
                    }
                }
            }
        }
    }
    let weld_color: Vec<DVec3> = (0..n_weld)
        .map(|i| {
            if weld_color_cnt[i] > 0 {
                weld_color_sum[i] / (weld_color_cnt[i] as f64)
            } else {
                DVec3::splat(0.5)
            }
        })
        .collect();
    let weld_rough: Vec<f64> = (0..n_weld)
        .map(|i| {
            if weld_rough_cnt[i] > 0 {
                weld_rough_sum[i] / (weld_rough_cnt[i] as f64)
            } else {
                0.5
            }
        })
        .collect();

    for (mi, m) in meshes.iter().enumerate() {
        let wmap = &weld_of[mi];
        for tri in &m.triangles {
            let a = wmap[tri[0] as usize];
            let b = wmap[tri[1] as usize];
            let c = wmap[tri[2] as usize];
            if a == b || b == c || c == a {
                continue;
            }
            let pa = weld_pos[a];
            let pb = weld_pos[b];
            let pc = weld_pos[c];
            let cross = (pb - pa).cross(pc - pa);
            let area = 0.5 * cross.length();
            if area < 1e-12 {
                continue;
            }
            total_area += area;
            let third = area / 3.0;
            weld_area[a] += third;
            weld_area[b] += third;
            weld_area[c] += third;
            weld_norm_acc[a] += cross;
            weld_norm_acc[b] += cross;
            weld_norm_acc[c] += cross;

            for &(u, v) in &[(a, b), (b, c), (c, a)] {
                let d = (weld_pos[u] - weld_pos[v]).length().max(1e-6);
                edge_map[u].entry(v).or_insert(d);
                edge_map[v].entry(u).or_insert(d);
            }
        }
    }

    if total_area < 1e-8 {
        return Ok(abstained(
            source_digest.as_deref(),
            "degenerate_geometry",
            json!({ "total_area_m2": total_area }),
        ));
    }

    let mut weld_adj: Vec<Vec<(usize, f64)>> = edge_map
        .into_iter()
        .map(|hm| {
            let mut v: Vec<(usize, f64)> = hm.into_iter().collect();
            v.sort_by_key(|&(nb, _)| nb);
            v
        })
        .collect();

    // Normalize vertex normals and auto-correct globally inverted winding
    let g_center = 0.5 * (g_min + g_max);
    let mut weld_norm = vec![DVec3::Y; n_weld];
    let mut outward_vote = 0.0f64;
    for i in 0..n_weld {
        let n_u = weld_norm_acc[i].normalize_or_zero();
        if n_u.length_squared() > 0.5 {
            weld_norm[i] = n_u;
            outward_vote += (weld_pos[i] - g_center).dot(n_u) * weld_area[i];
        }
    }
    if outward_vote < 0.0 {
        for n_u in &mut weld_norm {
            *n_u = -*n_u;
        }
    }

    // Optional color & material-contrast saliency (pure Rust, zero ML): highlights painted eyes/mouth/markings!
    let mut weld_color_sal = vec![0.0f64; n_weld];
    let mut color_sal_thresh = f64::INFINITY;
    let mut color_sal_centroid: Option<DVec3> = None;
    if (used_vertex_colors || used_material_cues) && n_weld > 0 {
        let mut rs: Vec<f64> = weld_color.iter().map(|c| c.x).collect();
        let mut gs: Vec<f64> = weld_color.iter().map(|c| c.y).collect();
        let mut bs: Vec<f64> = weld_color.iter().map(|c| c.z).collect();
        let mut roughs: Vec<f64> = weld_rough.clone();
        rs.sort_by(f64::total_cmp);
        gs.sort_by(f64::total_cmp);
        bs.sort_by(f64::total_cmp);
        roughs.sort_by(f64::total_cmp);
        let med_rgb = DVec3::new(rs[rs.len() / 2], gs[gs.len() / 2], bs[bs.len() / 2]);
        let med_rough = roughs[roughs.len() / 2];
        for u in 0..n_weld {
            let cu = weld_color[u];
            let d_global = (cu - med_rgb).length();
            let mut nb_mean = DVec3::ZERO;
            let mut nb_cnt = 0usize;
            let mut mat_edge = 0.0f64;
            for &(nb, _) in &weld_adj[u] {
                nb_mean += weld_color[nb];
                nb_cnt += 1;
                if weld_mat_id[u].is_some()
                    && weld_mat_id[nb].is_some()
                    && weld_mat_id[u] != weld_mat_id[nb]
                {
                    mat_edge = 0.08;
                }
            }
            let d_local = if nb_cnt > 0 {
                (cu - nb_mean / (nb_cnt as f64)).length()
            } else {
                0.0
            };
            let d_rough = if used_material_cues {
                (weld_rough[u] - med_rough).abs()
            } else {
                0.0
            };
            weld_color_sal[u] = 0.60 * d_local + 0.40 * d_global + 0.20 * d_rough + mat_edge;
        }
        let mut sal_sorted = weld_color_sal.clone();
        sal_sorted.sort_by(f64::total_cmp);
        let last_s = sal_sorted.len() - 1;
        let p92 = sal_sorted[(last_s * 92) / 100];
        let p97 = sal_sorted[(last_s * 97) / 100];
        let p99 = sal_sorted[(last_s * 99) / 100];
        let adaptive_thresh = if p92 > 0.08 {
            Some(p92.max(0.10))
        } else if p97 > 0.12 {
            Some(p97.max(0.12))
        } else if p99 > 0.16 {
            Some(p99.max(0.16))
        } else {
            None
        };
        if let Some(thresh) = adaptive_thresh {
            color_sal_thresh = thresh;
            let mut acc_p = DVec3::ZERO;
            let mut acc_w = 0.0f64;
            let mut sal_cnt = 0usize;
            for u in 0..n_weld {
                if weld_color_sal[u] >= color_sal_thresh {
                    let w = weld_area[u].max(1e-9) * weld_color_sal[u];
                    acc_p += weld_pos[u] * w;
                    acc_w += w;
                    sal_cnt += 1;
                }
            }
            if sal_cnt >= 4 && acc_w > 1e-12 {
                color_sal_centroid = Some(acc_p / acc_w);
            }
        }
    }

    // --- Stage 1: Connected Components & Detached Surface Ornament Classification ---
    let mut comp_of = vec![usize::MAX; n_weld];
    let mut comp_verts_list: Vec<Vec<usize>> = Vec::new();
    let mut q = VecDeque::new();
    for start in 0..n_weld {
        if comp_of[start] != usize::MAX {
            continue;
        }
        let cid = comp_verts_list.len();
        let mut cverts = Vec::new();
        comp_of[start] = cid;
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            cverts.push(u);
            for &(nb, _) in &weld_adj[u] {
                if comp_of[nb] == usize::MAX {
                    comp_of[nb] = cid;
                    q.push_back(nb);
                }
            }
        }
        comp_verts_list.push(cverts);
    }

    let mut comps: Vec<ComponentStats> = Vec::with_capacity(comp_verts_list.len());
    for cverts in comp_verts_list {
        let mut area = 0.0f64;
        let mut c_acc = DVec3::ZERO;
        let mut bmin = DVec3::splat(f64::INFINITY);
        let mut bmax = DVec3::splat(f64::NEG_INFINITY);
        let mut pts = Vec::with_capacity(cverts.len());
        for &v in &cverts {
            let aw = weld_area[v].max(1e-12);
            area += weld_area[v];
            c_acc += weld_pos[v] * aw;
            bmin = bmin.min(weld_pos[v]);
            bmax = bmax.max(weld_pos[v]);
            pts.push(weld_pos[v]);
        }
        let centroid = if area > 1e-12 {
            c_acc / area
        } else {
            0.5 * (bmin + bmax)
        };
        let (_, evals, evecs) = pca_points(&pts);
        let extent = (bmax - bmin).length();
        let flatness = (evals[2] / (evals[0] + 1e-12)).sqrt();
        let elongation = (evals[0] / (evals[1] + 1e-12)).sqrt();
        let major_axis = evecs[0].normalize_or_zero();
        let sample_idxs = stratified_indices(cverts.len(), 260);
        let sample_verts: Vec<usize> = sample_idxs.into_iter().map(|i| cverts[i]).collect();
        let probe_idxs = stratified_indices(cverts.len(), 48);
        let probe_verts: Vec<usize> = probe_idxs.into_iter().map(|i| cverts[i]).collect();
        comps.push(ComponentStats {
            verts: cverts,
            sample_verts,
            probe_verts,
            tris: Vec::new(),
            area,
            centroid,
            bmin,
            bmax,
            extent,
            flatness,
            elongation,
            major_axis,
            protrusion_m: extent,
            is_ornament: false,
            host_comp: None,
        });
    }

    // Populate per-component triangle boxes for exact point-to-surface proximity
    for (mi, m) in meshes.iter().enumerate() {
        let wmap = &weld_of[mi];
        for tri in &m.triangles {
            let a = wmap[tri[0] as usize];
            let b = wmap[tri[1] as usize];
            let c = wmap[tri[2] as usize];
            if a == b || b == c || c == a {
                continue;
            }
            let cid = comp_of[a];
            if cid < comps.len() {
                let pa = weld_pos[a];
                let pb = weld_pos[b];
                let pc = weld_pos[c];
                comps[cid].tris.push(TriBox {
                    a: pa,
                    b: pb,
                    c: pc,
                    ia: a,
                    ib: b,
                    ic: c,
                    bmin: pa.min(pb).min(pc),
                    bmax: pa.max(pb).max(pc),
                });
            }
        }
    }

    // Orient vertex normals outward per connected component so signed exterior protrusion
    // works reliably even if an individual mesh primitive has inverted winding!
    let mut comp_weld_norm = weld_norm.clone();
    for comp in &comps {
        let mut vote = 0.0f64;
        for &v in &comp.verts {
            vote += (weld_pos[v] - comp.centroid).dot(comp_weld_norm[v]) * weld_area[v];
        }
        if vote < 0.0 {
            for &v in &comp.verts {
                comp_weld_norm[v] = -comp_weld_norm[v];
            }
        }
    }

    // Identify primary largest-area component (used only as fallback when needed)
    let c_main = (0..comps.len())
        .max_by(|&a, &b| comps[a].area.total_cmp(&comps[b].area))
        .unwrap_or(0);

    // Exact signed exterior-protrusion ornament & embedded-cap detection!
    // Measures true exterior protrusion outside each candidate larger host (ignoring vertices buried
    // inside closed hosts like embedded belly ellipsoids or facial eye-discs!) while strictly
    // protecting volumetric tubular limb segments (such as relaxed arms resting alongside torso/thighs).
    for ci in 0..comps.len() {
        if comps[ci].verts.len() < 4 || comps[ci].area < 1e-9 {
            comps[ci].is_ornament = true;
            comps[ci].protrusion_m = 0.0;
            continue;
        }
        // (hj, min_u, p90_u, ff_u, p90_ext, max_ext, ff_ext, in_frac)
        let mut best_host: Option<(usize, f64, f64, f64, f64, f64, f64, f64)> = None;
        for hj in 0..comps.len() {
            if hj == ci || comps[hj].area <= comps[ci].area * 1.15 {
                continue;
            }
            if aabb_pair_dist(comps[ci].bmin, comps[ci].bmax, comps[hj].bmin, comps[hj].bmax)
                > 0.14 * char_diag
            {
                continue;
            }
            let n_p = comps[ci].probe_verts.len();
            if n_p == 0 {
                continue;
            }
            let mut ds_u: Vec<f64> = Vec::with_capacity(n_p);
            let mut ds_ext: Vec<f64> = Vec::with_capacity(n_p);
            let mut inside_cnt = 0usize;
            for &sv in &comps[ci].probe_verts {
                let (ud, sd) = surface_probe_to_comp(weld_pos[sv], &comps[hj], &weld_pos, &comp_weld_norm);
                if sd <= 0.0 {
                    inside_cnt += 1;
                }
                ds_u.push(ud);
                ds_ext.push(sd.max(0.0));
            }
            ds_u.sort_by(f64::total_cmp);
            ds_ext.sort_by(f64::total_cmp);
            let min_u = ds_u[0];
            let p90_u = ds_u[((n_p - 1) * 9) / 10];
            let ff_u = (ds_u.iter().filter(|&&d| d <= 0.045 * char_diag).count() as f64) / (n_p as f64);
            let p90_ext = ds_ext[((n_p - 1) * 9) / 10];
            let max_ext = *ds_ext.last().unwrap();
            let ff_ext =
                (ds_ext.iter().filter(|&&d| d <= 0.045 * char_diag).count() as f64) / (n_p as f64);
            let in_frac = (inside_cnt as f64) / (n_p as f64);
            let is_better = match best_host {
                None => true,
                Some((_, _, b_p90u, _, b_p90e, b_maxe, _, _)) => {
                    p90_ext < b_p90e - 1e-6
                        || ((p90_ext - b_p90e).abs() <= 1e-6 && max_ext < b_maxe - 1e-6)
                        || ((p90_ext - b_p90e).abs() <= 1e-6
                            && (max_ext - b_maxe).abs() <= 1e-6
                            && p90_u < b_p90u)
                }
            };
            if is_better {
                best_host = Some((hj, min_u, p90_u, ff_u, p90_ext, max_ext, ff_ext, in_frac));
            }
        }
        if let Some((hj, min_u, p90_u, ff_u, p90_ext, max_ext, ff_ext, in_frac)) = best_host {
            comps[ci].protrusion_m = max_ext;
            let rel_area = comps[ci].area / total_area;
            let rel_ext = comps[ci].extent / char_diag;
            let is_vol_limb = is_volumetric_limb_segment(
                rel_area,
                rel_ext,
                comps[ci].flatness,
                comps[ci].elongation,
                in_frac,
            );
            let flush_inlay_or_lining = !is_vol_limb
                && min_u <= 0.065 * char_diag
                && rel_area < 0.055
                && rel_ext < 0.28
                && (max_ext < 0.048 * char_diag
                    || (p90_ext < 0.036 * char_diag && ff_ext >= 0.78)
                    || (comps[ci].flatness < 0.22 && p90_u < 0.052 * char_diag && ff_u >= 0.70));
            let compact_flush_knob = !is_vol_limb
                && min_u <= 0.065 * char_diag
                && rel_area < 0.032
                && rel_ext < 0.17
                && comps[ci].elongation < 1.56
                && max_ext < 0.065 * char_diag
                && ff_ext >= 0.65;
            let flush_surface_shell = !is_vol_limb
                && is_flush_surface_shell(
                    rel_area,
                    rel_ext,
                    min_u,
                    p90_ext,
                    max_ext,
                    ff_ext,
                    comps[ci].extent,
                    comps[ci].flatness,
                    char_diag,
                );
            if flush_inlay_or_lining || compact_flush_knob || flush_surface_shell {
                comps[ci].is_ornament = true;
                comps[ci].host_comp = Some(hj);
            }
        }
    }

    // Transitively resolve every ornament's host up to a non-ornament structural component
    // (e.g. pupil -> eyeball -> head)
    for ci in 0..comps.len() {
        if !comps[ci].is_ornament {
            continue;
        }
        let mut cur = comps[ci].host_comp;
        let mut hops = 0usize;
        while let Some(h) = cur {
            if !comps[h].is_ornament {
                break;
            }
            cur = comps[h].host_comp;
            hops += 1;
            if hops > comps.len() {
                cur = None;
                break;
            }
        }
        if cur.is_none() {
            // Fallback to closest structural component
            let mut best_s = None;
            let mut best_d = f64::INFINITY;
            for sj in 0..comps.len() {
                if !comps[sj].is_ornament {
                    let d = (comps[ci].centroid - comps[sj].centroid).length();
                    if d < best_d {
                        best_d = d;
                        best_s = Some(sj);
                    }
                }
            }
            cur = best_s;
        }
        comps[ci].host_comp = cur;
    }

    // --- Stage 1b: Global Kruskal MST Over Structural Components (Exact Surface Gaps!) ---
    let mut struct_comp_ids: Vec<usize> = (0..comps.len())
        .filter(|&c| !comps[c].is_ornament)
        .collect();
    if struct_comp_ids.is_empty() {
        comps[c_main].is_ornament = false;
        struct_comp_ids.push(c_main);
    }

    // Compute exact pairwise surface gaps & 3D signed socket-interlock scores for nearby structural pairs
    let mut cand_edges: Vec<(f64, f64, usize, usize)> = Vec::new(); // (score, eff_gap, u, v)
    for i in 0..struct_comp_ids.len() {
        for j in (i + 1)..struct_comp_ids.len() {
            let cu = struct_comp_ids[i];
            let cv = struct_comp_ids[j];
            let box_d = aabb_pair_dist(comps[cu].bmin, comps[cu].bmax, comps[cv].bmin, comps[cv].bmax);
            if box_d > 0.25 * char_diag {
                continue;
            }
            let mut min_u = f64::INFINITY;
            let mut min_sd = f64::INFINITY;
            let mut in_u_cnt = 0usize;
            for &sv in &comps[cu].probe_verts {
                let (ud, sd) = surface_probe_to_comp(weld_pos[sv], &comps[cv], &weld_pos, &comp_weld_norm);
                if ud < min_u {
                    min_u = ud;
                }
                if sd < min_sd {
                    min_sd = sd;
                }
                if sd <= 0.0 {
                    in_u_cnt += 1;
                }
            }
            let mut in_v_cnt = 0usize;
            for &sv in &comps[cv].probe_verts {
                let (ud, sd) = surface_probe_to_comp(weld_pos[sv], &comps[cu], &weld_pos, &comp_weld_norm);
                if ud < min_u {
                    min_u = ud;
                }
                if sd < min_sd {
                    min_sd = sd;
                }
                if sd <= 0.0 {
                    in_v_cnt += 1;
                }
            }
            let eff_gap = if min_sd <= 0.0 { 0.0 } else { min_u };
            if eff_gap <= 0.25 * char_diag {
                // True 3D socket interlock (elbows, knees, ankles, hips, shoulders) beats incidental
                // grazing contacts (relaxed hand resting near thigh or shoulder grazing chin)!
                let in_u = (in_u_cnt as f64) / (comps[cu].probe_verts.len().max(1) as f64);
                let in_v = (in_v_cnt as f64) / (comps[cv].probe_verts.len().max(1) as f64);
                let sum_in = in_u + in_v;
                let mutual_in = in_u.min(in_v);
                let pen_depth = ((-min_sd).max(0.0) / char_diag).min(0.15);
                // End-to-end axial alignment distinguishes genuine serial limb joints (elbow, knee,
                // ankle) from parallel side-by-side rest contacts (relaxed forearm grazing thigh)!
                let c_dir = (comps[cv].centroid - comps[cu].centroid).normalize_or_zero();
                let both_elongated = comps[cu].elongation >= 1.48 && comps[cv].elongation >= 1.48;
                let end_to_end = if both_elongated && c_dir.length_squared() > 0.25 {
                    (comps[cu].major_axis.dot(c_dir).abs() * comps[cv].major_axis.dot(c_dir).abs())
                        .clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let interlock_bonus = if eff_gap <= 0.030 * char_diag {
                    0.020 * char_diag * sum_in
                        + 0.015 * char_diag * mutual_in
                        + 0.012 * char_diag * pen_depth
                        + if mutual_in >= 0.06 {
                            0.016 * char_diag * end_to_end
                        } else {
                            0.0
                        }
                } else {
                    0.0
                };
                let parallel_graze_pen = if eff_gap <= 0.030 * char_diag
                    && both_elongated
                    && end_to_end < 0.25
                    && mutual_in < 0.14
                    && comps[cu].area.max(comps[cv].area) / total_area < 0.12
                {
                    0.012 * char_diag
                } else {
                    0.0
                };
                let sum_a = (comps[cu].area + comps[cv].area) / total_area;
                let max_a = comps[cu].area.max(comps[cv].area) / total_area;
                let host_bonus = 0.006 * char_diag * sum_a.min(0.85)
                    + if eff_gap <= 0.025 * char_diag {
                        0.006 * char_diag * max_a.min(0.65)
                    } else {
                        0.0
                    };
                cand_edges.push((
                    eff_gap - interlock_bonus - host_bonus + parallel_graze_pen,
                    eff_gap,
                    cu,
                    cv,
                ));
            }
        }
    }
    cand_edges.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    // Kruskal union-find over structural components
    let mut uf_parent: Vec<usize> = (0..comps.len()).collect();
    let find_root = |mut x: usize, p: &mut [usize]| -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    };
    let mut mst_edges: Vec<(usize, usize, f64)> = Vec::new();
    let mut mst_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); comps.len()];
    for &(_, gap, cu, cv) in &cand_edges {
        let ru = find_root(cu, &mut uf_parent);
        let rv = find_root(cv, &mut uf_parent);
        if ru != rv {
            uf_parent[ru] = rv;
            mst_edges.push((cu, cv, gap));
            mst_adj[cu].push((cv, gap));
            mst_adj[cv].push((cu, gap));
        }
    }

    // Keep the largest connected structural cluster (by total area); demote distant floating pieces to ornaments
    let mut cluster_areas: HashMap<usize, f64> = HashMap::new();
    for &c in &struct_comp_ids {
        let r = find_root(c, &mut uf_parent);
        *cluster_areas.entry(r).or_insert(0.0) += comps[c].area;
    }
    let main_cluster_root = cluster_areas
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(r, _)| r)
        .unwrap_or_else(|| find_root(c_main, &mut uf_parent));

    let mut connected_comps: Vec<usize> = Vec::new();
    let mut demoted_comps: Vec<usize> = Vec::new();
    for &c in &struct_comp_ids {
        if find_root(c, &mut uf_parent) == main_cluster_root {
            connected_comps.push(c);
        } else {
            demoted_comps.push(c);
        }
    }
    for dc in demoted_comps {
        comps[dc].is_ornament = true;
        // Attach demoted distant accessory to closest connected structural component
        let best_h = connected_comps
            .iter()
            .copied()
            .min_by(|&a, &b| {
                (comps[dc].centroid - comps[a].centroid)
                    .length_squared()
                    .total_cmp(&(comps[dc].centroid - comps[b].centroid).length_squared())
            });
        comps[dc].host_comp = best_h;
    }
    // Re-verify transitive hosts in case any ornament pointed to a demoted component
    for ci in 0..comps.len() {
        if comps[ci].is_ornament {
            if let Some(h) = comps[ci].host_comp {
                if comps[h].is_ornament {
                    comps[ci].host_comp = connected_comps
                        .iter()
                        .copied()
                        .min_by(|&a, &b| {
                            (comps[ci].centroid - comps[a].centroid)
                                .length_squared()
                                .total_cmp(&(comps[ci].centroid - comps[b].centroid).length_squared())
                        });
                }
            }
        }
    }

    let structural_component_count = connected_comps.len();
    let ornament_component_count = comps.iter().filter(|c| c.is_ornament).count();

    // Collect structural welded vertices
    let mut is_struct_vert = vec![false; n_weld];
    let mut struct_verts: Vec<usize> = Vec::new();
    let mut total_struct_area = 0.0f64;
    for &ci in &connected_comps {
        total_struct_area += comps[ci].area;
        for &v in &comps[ci].verts {
            is_struct_vert[v] = true;
            struct_verts.push(v);
        }
    }
    struct_verts.sort();
    if struct_verts.len() < 8 {
        return Ok(abstained(
            source_digest.as_deref(),
            "degenerate_geometry",
            json!({ "structural_vertex_count": struct_verts.len() }),
        ));
    }

    // Estimate orientation-invariant 3D bilateral symmetry plane once for both Regime A and Regime B.
    let mut sym_frame = estimate_bilateral_frame(
        &struct_verts,
        &weld_pos,
        &weld_area,
        up,
        char_diag,
        g_center,
    );

    // --- Regime A Check: True Multi-Part Segmented Character -> Component-Graph Structural Rigging! ---
    // When body parts are distinct connected components touching at anatomical joints (`>= 5` parts,
    // no single fused mass > 55% of structural surface area, central torso hub has >= 3 structural attachments),
    // rig directly from the exact component attachment graph so solid faces never shear/fold, limbs
    // pivot cleanly at sockets with zero detachment, and facial ornaments/linings bind strictly to their host!
    let mut compact_orn_count = vec![0usize; comps.len()];
    let mut orn_summaries_pre: Vec<HostOrnamentSummary> = Vec::new();
    for c in &comps {
        if c.is_ornament {
            if let Some(h) = c.host_comp {
                if h < comps.len() {
                    if c.extent < 0.14 * char_diag {
                        compact_orn_count[h] += 1;
                    }
                    let mean_color = if used_vertex_colors && !c.verts.is_empty() {
                        let mut cs = DVec3::ZERO;
                        let mut aw = 0.0;
                        for &v in &c.verts {
                            let w = weld_area[v].max(1e-9);
                            cs += weld_color[v] * w;
                            aw += w;
                        }
                        if aw > 1e-12 { Some(cs / aw) } else { None }
                    } else {
                        None
                    };
                    orn_summaries_pre.push(HostOrnamentSummary {
                        host_comp: h,
                        centroid: c.centroid,
                        area: c.area,
                        extent: c.extent,
                        mean_color,
                    });
                }
            }
        }
    }
    let max_struct_area = connected_comps
        .iter()
        .map(|&c| comps[c].area)
        .fold(1e-9f64, f64::max);
    let up_min = g_min.dot(up);
    let up_span = (g_max.dot(up) - up_min).max(1e-6);

    let mut c_torso_cand = connected_comps[0];
    let mut best_torso_score = -1e9f64;
    for &c in &connected_comps {
        let deg = mst_adj[c].len();
        let mass_n = comps[c].area / max_struct_area;
        let up_n = ((comps[c].centroid.dot(up) - up_min) / up_span).clamp(0.0, 1.0);
        let down_nb = mst_adj[c]
            .iter()
            .filter(|&&(nb, _)| (comps[nb].centroid - comps[c].centroid).dot(up) < 0.02 * char_diag)
            .count();
        let face_ev = analyze_host_facial_ornaments(
            c,
            comps[c].centroid,
            comps[c].extent,
            &orn_summaries_pre,
            &sym_frame,
            up,
            char_diag,
        );
        // Penalize facial ornament hosts (bilateral eye pair or upper low-degree head) as torso,
        // without falsely penalizing a central high-degree spotted torso/belly!
        let orn_pen = if face_ev.has_eye_pair || (up_n > 0.50 && deg <= 3) {
            (face_ev.compact_count.min(4)) as f64
        } else {
            0.0
        };
        let score = 2.0 * (deg as f64) + 1.5 * mass_n + 0.6 * (down_nb as f64)
            - 0.85 * orn_pen
            - 0.5 * up_n;
        if score > best_torso_score {
            best_torso_score = score;
            c_torso_cand = c;
        }
    }
    let torso_area_frac = comps[c_torso_cand].area / total_struct_area.max(1e-9);
    if connected_comps.len() >= 5 && torso_area_frac < 0.55 && mst_adj[c_torso_cand].len() >= 3 {
        return run_segmented_component_rig(
            source_digest.as_deref(),
            up,
            char_diag,
            weld_eps,
            g_min,
            g_max,
            total_verts,
            total_tris,
            &meshes,
            &weld_of,
            &weld_pos,
            &weld_area,
            &weld_adj,
            &weld_color,
            &comp_of,
            &mut comps,
            &mut connected_comps,
            &mst_adj,
            &compact_orn_count,
            c_torso_cand,
            &mut is_struct_vert,
            &mut struct_verts,
            sym_frame,
            &role_overrides,
            used_vertex_colors,
        );
    }

    // --- Regime B: Fused Single-Surface / Low-Component Mesh ---
    // Add virtual bridge edges for any remaining multi-part structural pieces (e.g. fused body + separate ears)
    let mut is_virtual_bridge: HashMap<(usize, usize), bool> = HashMap::new();
    for &(cu, cv, min_d) in &mst_edges {
        if !connected_comps.contains(&cu) || !connected_comps.contains(&cv) {
            continue;
        }
        let pair_tol = min_d + 0.025 * char_diag;
        let pair_tol2 = pair_tol * pair_tol;
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for &u in &comps[cu].sample_verts {
            let pu = weld_pos[u];
            let mut best_v = None;
            let mut best_d2 = pair_tol2;
            for &v in &comps[cv].sample_verts {
                let d2 = (pu - weld_pos[v]).length_squared();
                if d2 <= best_d2 {
                    best_d2 = d2;
                    best_v = Some(v);
                }
            }
            if let Some(v) = best_v {
                pairs.push((best_d2.sqrt(), u, v));
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        if pairs.is_empty() {
            let mut best_pair = (f64::INFINITY, comps[cu].sample_verts[0], comps[cv].sample_verts[0]);
            for &u in &comps[cu].sample_verts {
                for &v in &comps[cv].sample_verts {
                    let d = (weld_pos[u] - weld_pos[v]).length();
                    if d < best_pair.0 {
                        best_pair = (d, u, v);
                    }
                }
            }
            pairs.push(best_pair);
        }
        for &(d, u, v) in pairs.iter().take(8) {
            let w_edge = d.max(0.004 * char_diag);
            weld_adj[u].push((v, w_edge));
            weld_adj[v].push((u, w_edge));
            is_virtual_bridge.insert((u.min(v), u.max(v)), true);
        }
    }

    // --- Stage 2: Edge-Grown Proxy Super-Node Graph (1:1 for <= 3500 verts, topological BFS cluster above) ---
    let mut proxy_of_weld = vec![usize::MAX; n_weld];
    let mut proxy_pos: Vec<DVec3> = Vec::new();
    let mut proxy_norm: Vec<DVec3> = Vec::new();
    let mut proxy_area: Vec<f64> = Vec::new();
    let mut proxy_comp: Vec<usize> = Vec::new();

    if struct_verts.len() <= MAX_PROXY_NODES {
        for (pi, &wv) in struct_verts.iter().enumerate() {
            proxy_of_weld[wv] = pi;
            proxy_pos.push(weld_pos[wv]);
            proxy_norm.push(weld_norm[wv]);
            proxy_area.push(weld_area[wv].max(1e-9));
            proxy_comp.push(comp_of[wv]);
        }
    } else {
        let r_cluster = (char_diag / 52.0).max(1e-4);
        let r_cluster_sq = r_cluster * r_cluster;
        let mut bfs = VecDeque::new();
        for &seed in &struct_verts {
            if proxy_of_weld[seed] != usize::MAX {
                continue;
            }
            let pid = proxy_pos.len();
            let seed_pos = weld_pos[seed];
            let seed_comp = comp_of[seed];
            proxy_of_weld[seed] = pid;
            bfs.push_back(seed);
            let mut a_sum = 0.0;
            let mut p_sum = DVec3::ZERO;
            let mut n_sum = DVec3::ZERO;
            while let Some(u) = bfs.pop_front() {
                let aw = weld_area[u].max(1e-9);
                a_sum += aw;
                p_sum += weld_pos[u] * aw;
                n_sum += weld_norm[u] * aw;
                for &(nb, _) in &weld_adj[u] {
                    if is_struct_vert[nb]
                        && proxy_of_weld[nb] == usize::MAX
                        && comp_of[nb] == seed_comp
                        && (weld_pos[nb] - seed_pos).length_squared() <= r_cluster_sq
                    {
                        proxy_of_weld[nb] = pid;
                        bfs.push_back(nb);
                    }
                }
            }
            proxy_pos.push(p_sum / a_sum.max(1e-12));
            proxy_norm.push(n_sum.normalize_or_zero());
            proxy_area.push(a_sum);
            proxy_comp.push(seed_comp);
        }
    }

    let n_proxy = proxy_pos.len();
    // Exact per-proxy min/max mesh elevation and area-weighted RGB color for ground-contact & color cues.
    let mut proxy_lowest_up = vec![f64::INFINITY; n_proxy];
    let mut proxy_highest_up = vec![f64::NEG_INFINITY; n_proxy];
    let mut proxy_color_sum = vec![DVec3::ZERO; n_proxy];
    let mut proxy_color_area = vec![0.0f64; n_proxy];
    for &wv in &struct_verts {
        let pu = proxy_of_weld[wv];
        let u_val = weld_pos[wv].dot(up);
        if u_val < proxy_lowest_up[pu] {
            proxy_lowest_up[pu] = u_val;
        }
        if u_val > proxy_highest_up[pu] {
            proxy_highest_up[pu] = u_val;
        }
        if used_vertex_colors {
            let aw = weld_area[wv].max(1e-9);
            proxy_color_sum[pu] += weld_color[wv] * aw;
            proxy_color_area[pu] += aw;
        }
    }
    let proxy_color: Vec<DVec3> = (0..n_proxy)
        .map(|pu| {
            if proxy_color_area[pu] > 1e-12 {
                proxy_color_sum[pu] / proxy_color_area[pu]
            } else {
                DVec3::splat(0.5)
            }
        })
        .collect();

    // Localized, normal-coherent facial feature cue (rejects ground-band paws and 360-deg wrapped horns!)
    let face_cue = if used_vertex_colors || used_material_cues {
        detect_localized_face_cue(
            &struct_verts,
            &is_struct_vert,
            &weld_pos,
            &weld_norm,
            &weld_area,
            &weld_adj,
            &weld_color,
            &weld_color_sal,
            color_sal_thresh,
            up,
            g_min,
            g_max,
            char_diag,
            total_area,
            &sym_frame,
        )
    } else {
        None
    };
    let effective_face_centroid = face_cue.as_ref().map(|fc| fc.centroid).or(color_sal_centroid);

    let mut p_edge_map: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n_proxy];
    let mut p_is_bridge: HashMap<(usize, usize), bool> = HashMap::new();
    for &wv in &struct_verts {
        let pu = proxy_of_weld[wv];
        for &(nb, _) in &weld_adj[wv] {
            if !is_struct_vert[nb] {
                continue;
            }
            let pv = proxy_of_weld[nb];
            if pu == pv {
                continue;
            }
            let d = (proxy_pos[pu] - proxy_pos[pv]).length().max(1e-5);
            let entry = p_edge_map[pu].entry(pv).or_insert(d);
            if d < *entry {
                *entry = d;
            }
            if is_virtual_bridge.contains_key(&(wv.min(nb), wv.max(nb))) {
                p_is_bridge.insert((pu.min(pv), pu.max(pv)), true);
            }
        }
    }
    let proxy_adj: Vec<Vec<(usize, f64)>> = p_edge_map
        .into_iter()
        .map(|hm| {
            let mut v: Vec<(usize, f64)> = hm.into_iter().collect();
            v.sort_by_key(|&(nb, _)| nb);
            v
        })
        .collect();

    // --- Stage 2b: Inward-Normal Thickness (SDF) & Geodesic Landmark Centrality ---
    let sdf_targets = stratified_indices(n_proxy, 512);
    let mut thick = vec![0.0f64; n_proxy];
    for u in 0..n_proxy {
        let pu = proxy_pos[u];
        let nu = proxy_norm[u];
        let d_in = -nu;
        let mut best_proj = f64::INFINITY;
        if nu.length_squared() > 0.5 {
            for &v in &sdf_targets {
                if v == u {
                    continue;
                }
                let delta = proxy_pos[v] - pu;
                let proj = delta.dot(d_in);
                if proj > 0.005 * char_diag && proj < best_proj {
                    let len = delta.length();
                    if len > 1e-6
                        && (proj / len) >= 0.85
                        && proxy_norm[v].dot(nu) <= -0.20
                    {
                        best_proj = proj;
                    }
                }
            }
        }
        thick[u] = if best_proj.is_finite() {
            best_proj
        } else {
            0.12 * char_diag
        };
    }
    // Smooth thickness 3 passes on proxy graph to damp isolated normal noise
    for _ in 0..3 {
        let prev_t = thick.clone();
        for u in 0..n_proxy {
            let mut acc = prev_t[u] * 2.0;
            let mut wsum = 2.0;
            for &(nb, _) in &proxy_adj[u] {
                acc += prev_t[nb];
                wsum += 1.0;
            }
            thick[u] = acc / wsum;
        }
    }
    let max_thick = thick.iter().copied().fold(1e-6f64, f64::max);

    // Fail-closed convex/thick monolith gate for single-surface meshes:
    // Any convex solid (sphere, subdivided cube, box, cylinder, ellipsoid) has ~0 concave valleys
    // and/or uniformly thick cross-section (`p25_thick > 0.34 * char_diag`) with no slender limbs!
    if structural_component_count == 1 {
        let mut thick_sorted = thick.clone();
        thick_sorted.sort_by(f64::total_cmp);
        let p25_thick = thick_sorted[thick_sorted.len() / 4];
        let mut total_dir_edges = 0usize;
        let mut concave_dir_edges = 0usize;
        for u in 0..n_proxy {
            let pu = proxy_pos[u];
            let nu = proxy_norm[u];
            if nu.length_squared() < 0.5 {
                continue;
            }
            for &(v, d_uv) in &proxy_adj[u] {
                if d_uv < 1e-6 {
                    continue;
                }
                total_dir_edges += 1;
                if (proxy_pos[v] - pu).dot(nu) > 0.025 * d_uv {
                    concave_dir_edges += 1;
                }
            }
        }
        let concave_frac = if total_dir_edges > 0 {
            (concave_dir_edges as f64) / (total_dir_edges as f64)
        } else {
            0.0
        };
        if p25_thick > 0.34 * char_diag || concave_frac < 0.004 {
            return Ok(abstained(
                source_digest.as_deref(),
                "monolithic_no_articulated_extremities",
                json!({
                    "total_vertex_count": total_verts,
                    "total_triangle_count": total_tris,
                    "welded_vertex_count": n_weld,
                    "p25_thickness_ratio": round_dp(p25_thick / char_diag, 4),
                    "concave_edge_fraction": round_dp(concave_frac, 4),
                }),
            ));
        }
    }


    let contact_patch_count = count_contact_patches(&proxy_pos, &proxy_area, &proxy_adj, &p_is_bridge, up, char_diag);
    let wide_stance = contact_patch_count > 4;
    let sample_count = if wide_stance { 12 } else { 8 };
    let (d0, _, _) = multi_source_dijkstra(&proxy_adj, &[0], f64::INFINITY);
    let lm0 = (0..n_proxy)
        .filter(|&i| d0[i].is_finite())
        .max_by(|&a, &b| d0[a].total_cmp(&d0[b]))
        .unwrap_or(0);
    let mut landmarks = vec![lm0];
    let mut sum_lm_dist = vec![0.0f64; n_proxy];
    let mut min_lm_dist = vec![f64::INFINITY; n_proxy];
    for _ in 0..sample_count {
        let last = *landmarks.last().unwrap();
        let (dl, _, _) = multi_source_dijkstra(&proxy_adj, &[last], f64::INFINITY);
        let mut far_u = last;
        let mut far_d = -1.0f64;
        for u in 0..n_proxy {
            if dl[u].is_finite() {
                sum_lm_dist[u] += dl[u];
                min_lm_dist[u] = min_lm_dist[u].min(dl[u]);
                if min_lm_dist[u] > far_d {
                    far_d = min_lm_dist[u];
                    far_u = u;
                }
            }
        }
        if landmarks.len() < sample_count && far_u != last {
            landmarks.push(far_u);
        }
    }
    let min_sum_d = sum_lm_dist
        .iter()
        .copied()
        .filter(|v| *v > 0.0 && v.is_finite())
        .fold(f64::INFINITY, f64::min);
    let max_sum_d = sum_lm_dist
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(1e-6f64, f64::max);
    let span_sum_d = (max_sum_d - min_sum_d).max(1e-6);

    // Core torso score: high geodesic centrality^2 * thickness (always selects true torso hub, never head/limbs!)
    let mut core_scores = vec![0.0f64; n_proxy];
    let mut u_core = 0usize;
    let mut best_core_score = -1.0f64;
    for u in 0..n_proxy {
        let cent = (1.0 - (sum_lm_dist[u] - min_sum_d) / span_sum_d).clamp(0.0, 1.0);
        let t_norm = (thick[u] / max_thick).clamp(0.0, 1.0);
        let main_mult = if proxy_comp[u] == c_main { 1.15 } else { 0.85 };
        let score = cent * cent * (0.35 + 0.65 * t_norm) * main_mult;
        core_scores[u] = score;
        if score > best_core_score {
            best_core_score = score;
            u_core = u;
        }
    }

    let thick_core = thick[u_core].clamp(0.08 * char_diag, 0.90 * char_diag);
    // Symmetric volumetric medial center: average inward medial projections
    // `p_in(u) = proxy_pos[u] - 0.5 * thick[u] * proxy_norm[u]` over peak torso proxies
    // (>= 82% of peak core score). Because opposing flanks (`+X` and `-X`, dorsal and ventral)
    // both project onto the true interior medial axis, this centers cleanly on bilateral midlines
    // instead of drifting toward one flank surface wall!
    let medial_point = |u: usize| -> DVec3 {
        if proxy_norm[u].length_squared() > 0.5 {
            let t_u = thick[u].clamp(0.08 * char_diag, 0.90 * char_diag);
            proxy_pos[u] - proxy_norm[u] * (0.50 * t_u)
        } else {
            proxy_pos[u]
        }
    };
    let mut inward_acc = DVec3::ZERO;
    let mut inward_w = 0.0f64;
    for u in 0..n_proxy {
        if proxy_comp[u] == c_main && core_scores[u] >= 0.82 * best_core_score {
            let rel = (core_scores[u] / best_core_score.max(1e-12)).powi(3);
            let w = proxy_area[u] * rel;
            inward_acc += medial_point(u) * w;
            inward_w += w;
        }
    }
    let volumetric_torso =
        wide_stance || (contact_patch_count >= 4 && thick_core <= 0.44 * char_diag);
    let center_guess = if !volumetric_torso {
        if proxy_norm[u_core].length_squared() > 0.5 {
            proxy_pos[u_core] - proxy_norm[u_core] * (0.48 * thick_core)
        } else { proxy_pos[u_core] }
    } else if inward_w > 1e-12 {
        inward_acc / inward_w
    } else {
        medial_point(u_core)
    };

    let r_torso_ball = if thick_core > 0.44 * char_diag {
        (0.58 * thick_core).clamp(0.09 * char_diag, 0.42 * char_diag)
    } else {
        (0.58 * thick_core).clamp(0.085 * char_diag, 0.21 * char_diag)
    };
    // Ensure the torso flood reaches opposing walls (`>= 0.78 * thick_core`) so symmetric torsos
    // enclose both flanks simultaneously instead of capturing only one side wall!
    let r_flood = if volumetric_torso {
        (r_torso_ball * 1.24).max(0.78 * thick_core)
    } else {
        r_torso_ball * 1.20
    };
    let r_flood_sq = r_flood * r_flood;

    let mut seed_u = u_core;
    let mut best_d2 = f64::INFINITY;
    for u in 0..n_proxy {
        if !volumetric_torso { break; }
        if proxy_comp[u] != c_main {
            continue;
        }
        let d2 = (proxy_pos[u] - center_guess).length_squared();
        if d2 < best_d2 {
            best_d2 = d2;
            seed_u = u;
        }
    }
    let mut core_set = vec![false; n_proxy];
    let mut core_nodes = Vec::new();
    let mut fq = VecDeque::new();
    core_set[seed_u] = true;
    fq.push_back(seed_u);
    while let Some(u) = fq.pop_front() {
        core_nodes.push(u);
        for &(nb, _) in &proxy_adj[u] {
            if core_set[nb] {
                continue;
            }
            if p_is_bridge.contains_key(&(u.min(nb), u.max(nb))) {
                continue;
            }
            if (proxy_pos[nb] - center_guess).length_squared() <= r_flood_sq {
                core_set[nb] = true;
                fq.push_back(nb);
            }
        }
    }
    let mut root_area = 0.0f64;
    let mut acc_surf = DVec3::ZERO;
    let mut acc_med = DVec3::ZERO;
    for &u in &core_nodes {
        acc_surf += proxy_pos[u] * proxy_area[u];
        acc_med += medial_point(u) * proxy_area[u];
        root_area += proxy_area[u];
    }
    let root_pos_raw = if root_area > 1e-12 {
        // Heavily weight inward medial projection centroid over enclosed torso shell so bilateral
        // torsos stay centered on their volumetric midline rather than drifting to one flank wall.
        if volumetric_torso {
            0.20 * (acc_surf / root_area) + 0.80 * (acc_med / root_area)
        } else {
            acc_surf / root_area
        }
    } else {
        center_guess
    };
    let root_pos = if volumetric_torso && sym_frame.has_confident_plane && sym_frame.symmetry_score >= 0.60 {
        sym_frame.center_near_midline(root_pos_raw, 0.14 * char_diag, 0.92)
    } else {
        root_pos_raw
    };
    let r_core_sq = r_torso_ball * r_torso_ball;
    let r_keep_sq = r_core_sq * if volumetric_torso { 1.18 } else { 1.15 };
    core_nodes.retain(|&u| (!volumetric_torso && u == u_core) || (proxy_pos[u] - root_pos).length_squared() <= r_keep_sq);
    if core_nodes.is_empty() {
        core_nodes.push(u_core);
    }

    // --- Stage 3: Iterative Multi-Source Geodesic Extremity Discovery & Iso-Ring Medial Tree ---
    let mut mnodes: Vec<MedialNode> = vec![MedialNode {
        pos: root_pos,
        radius: 0.5 * thick_core,
        parent: None,
        children: Vec::new(),
        owned_proxies: core_nodes.clone(),
    }];
    let mut owner_mnode: Vec<Option<usize>> = vec![None; n_proxy];
    for &u in &core_nodes {
        owner_mnode[u] = Some(0);
    }

    let min_geo_branch = 0.075 * char_diag;
    let mut absorbed_bumps = vec![false; n_proxy];

    for _iter in 0..MAX_RAW_BRANCHES {
        let skel_sources: Vec<usize> = (0..n_proxy)
            .filter(|&u| owner_mnode[u].is_some() || absorbed_bumps[u])
            .collect();
        if skel_sources.is_empty() {
            break;
        }
        let (d_skel, prev_skel, src_skel) =
            multi_source_dijkstra(&proxy_adj, &skel_sources, f64::INFINITY);

        let mut v_tip = None;
        let mut best_d = min_geo_branch;
        for u in 0..n_proxy {
            if owner_mnode[u].is_none() && !absorbed_bumps[u] && d_skel[u].is_finite() && d_skel[u] > best_d {
                best_d = d_skel[u];
                v_tip = Some(u);
            }
        }
        let Some(tip_u) = v_tip else {
            break;
        };
        let l_geo = d_skel[tip_u];
        let Some(v_attach) = src_skel[tip_u] else {
            break;
        };
        let attach_mnode = owner_mnode[v_attach].unwrap_or(0);

        // Reconstruct geodesic path from tip_u -> v_attach
        let mut path = Vec::new();
        let mut cur = Some(tip_u);
        while let Some(u) = cur {
            path.push(u);
            if u == v_attach {
                break;
            }
            cur = prev_skel[u];
            if path.len() > n_proxy + 2 {
                break;
            }
        }
        if path.len() < 2 {
            absorbed_bumps[tip_u] = true;
            continue;
        }

        // Local Dijkstra from tip_u to extract connected geodesic iso-rings (exact 3D medial centerline!)
        let (d_tip, _, _) = multi_source_dijkstra(&proxy_adj, &[tip_u], l_geo * 1.20);
        let k_slices = ((l_geo / (0.032 * char_diag)).round() as usize).clamp(4, 18);
        let slice_step = l_geo / (k_slices as f64);
        let half_band = slice_step * 0.70;

        let mut ring_centers: Vec<DVec3> = Vec::with_capacity(k_slices);
        let mut ring_radii: Vec<f64> = Vec::with_capacity(k_slices);
        let mut ring_verts_all: Vec<Vec<usize>> = Vec::with_capacity(k_slices);

        for si in 0..k_slices {
            let g_target = ((si as f64) + 0.5) * slice_step;
            // Find path vertex closest to g_target in d_tip
            let p_seed = *path
                .iter()
                .min_by(|&&a, &&b| {
                    (d_tip[a] - g_target)
                        .abs()
                        .total_cmp(&(d_tip[b] - g_target).abs())
                })
                .unwrap_or(&tip_u);
            let prev_r_lim = if si > 0 {
                (ring_radii[si - 1] * 2.8).max(0.14 * char_diag)
            } else {
                0.22 * char_diag
            };
            let prev_r_lim2 = prev_r_lim * prev_r_lim;
            let p_seed_pos = proxy_pos[p_seed];
            let mut ring_v = Vec::new();
            let mut visited = HashMap::new();
            let mut rq = VecDeque::new();
            visited.insert(p_seed, true);
            rq.push_back(p_seed);
            while let Some(u) = rq.pop_front() {
                ring_v.push(u);
                for &(nb, _) in &proxy_adj[u] {
                    if visited.contains_key(&nb) {
                        continue;
                    }
                    if d_tip[nb].is_finite()
                        && (d_tip[nb] - g_target).abs() <= half_band
                        && (proxy_pos[nb] - p_seed_pos).length_squared() <= prev_r_lim2
                        && (owner_mnode[nb].is_none() || si + 1 == k_slices)
                    {
                        visited.insert(nb, true);
                        rq.push_back(nb);
                    }
                }
            }
            if ring_v.is_empty() {
                ring_v.push(p_seed);
            }
            let mut a_sum = 0.0;
            let mut c = DVec3::ZERO;
            for &u in &ring_v {
                c += proxy_pos[u] * proxy_area[u];
                a_sum += proxy_area[u];
            }
            c /= a_sum.max(1e-12);
            let mut r2_sum = 0.0;
            for &u in &ring_v {
                r2_sum += (proxy_pos[u] - c).length_squared() * proxy_area[u];
            }
            let r = (r2_sum / a_sum.max(1e-12)).sqrt().max(0.005 * char_diag);
            ring_centers.push(c);
            ring_radii.push(r);
            ring_verts_all.push(ring_v);
        }

        // Compute true 3D medial protrusion & slenderness (rejects flat bumps / cube corners!)
        let mut medial_len = 0.0f64;
        for w in ring_centers.windows(2) {
            medial_len += (w[1] - w[0]).length();
        }
        let tip_center = ring_centers[0].lerp(proxy_pos[tip_u], 0.50);
        let euclid_protrusion = (tip_center - mnodes[attach_mnode].pos).length();
        let outer_count = ((k_slices * 3) / 5).max(1);
        let mut outer_r: Vec<f64> = ring_radii[..outer_count].to_vec();
        outer_r.sort_by(f64::total_cmp);
        let median_r = outer_r[outer_r.len() / 2];

        let is_fake_bump = euclid_protrusion < 0.062 * char_diag
            || l_geo < 0.080 * char_diag
            || (medial_len < 1.15 * median_r && l_geo < 0.24 * char_diag);

        if is_fake_bump {
            // Absorb this minor surface bump into its attachment node so iteration moves on cleanly
            for u in 0..n_proxy {
                if owner_mnode[u].is_none() && d_tip[u].is_finite() && d_tip[u] <= l_geo * 0.75 {
                    absorbed_bumps[u] = true;
                }
            }
            absorbed_bumps[tip_u] = true;
            continue;
        }

        // Append branch nodes parent-to-tip (`attach_mnode -> slice[k-1] -> ... -> slice[0] -> tip_center`)
        let mut parent_id = attach_mnode;
        let mut new_ids: Vec<usize> = Vec::with_capacity(k_slices);
        for si in (0..k_slices).rev() {
            let pos = if si == 0 { tip_center } else { ring_centers[si] };
            let r = ring_radii[si];
            // Skip duplicate coincident ring very close to parent
            if (pos - mnodes[parent_id].pos).length() < 0.008 * char_diag && si > 0 {
                for &u in &ring_verts_all[si] {
                    if owner_mnode[u].is_none() {
                        owner_mnode[u] = Some(parent_id);
                        mnodes[parent_id].owned_proxies.push(u);
                    }
                }
                continue;
            }
            let mid = mnodes.len();
            mnodes.push(MedialNode {
                pos,
                radius: r,
                parent: Some(parent_id),
                children: Vec::new(),
                owned_proxies: Vec::new(),
            });
            mnodes[parent_id].children.push(mid);
            for &u in &ring_verts_all[si] {
                if owner_mnode[u].is_none() {
                    owner_mnode[u] = Some(mid);
                    mnodes[mid].owned_proxies.push(u);
                }
            }
            new_ids.push(mid);
            parent_id = mid;
        }

        // Claim any unowned vertices lying strictly on this branch's surface tube using the geodesic
        // corridor identity `d_tip[u] + d_skel[u] <= l_geo + 2*r` and restricting to components visited
        // by `path` so tube capture NEVER bleeds into a sibling ear or adjacent limb!
        let mut path_comps: HashMap<usize, bool> = HashMap::new();
        for &pu in &path {
            path_comps.insert(proxy_comp[pu], true);
        }
        if !new_ids.is_empty() {
            let mut tq = VecDeque::new();
            for &mid in &new_ids {
                for &u in &mnodes[mid].owned_proxies {
                    tq.push_back((u, mid));
                }
            }
            while let Some((u, cur_mid)) = tq.pop_front() {
                for &(nb, _) in &proxy_adj[u] {
                    if owner_mnode[nb].is_some() {
                        continue;
                    }
                    if !path_comps.contains_key(&proxy_comp[nb]) {
                        continue;
                    }
                    if !d_tip[nb].is_finite() || !d_skel[nb].is_finite() || d_tip[nb] > l_geo * 1.05 {
                        continue;
                    }
                    let mut best_m = cur_mid;
                    let mut best_d = (proxy_pos[nb] - mnodes[cur_mid].pos).length();
                    for &cand in &new_ids {
                        let d = (proxy_pos[nb] - mnodes[cand].pos).length();
                        if d < best_d {
                            best_d = d;
                            best_m = cand;
                        }
                    }
                    let rad_lim = (mnodes[best_m].radius * 1.65).max(0.035 * char_diag);
                    let corridor_slack = (2.0 * mnodes[best_m].radius).min(0.16 * char_diag).max(0.04 * char_diag);
                    if best_d <= rad_lim && (d_tip[nb] + d_skel[nb]) <= l_geo + corridor_slack {
                        owner_mnode[nb] = Some(best_m);
                        mnodes[best_m].owned_proxies.push(nb);
                        tq.push_back((nb, best_m));
                    }
                }
            }
        }
    }

    // Assign any leftover unowned/absorbed proxy nodes to nearest owned proxy node via geodesic flood!
    {
        let owned_srcs: Vec<usize> = (0..n_proxy).filter(|&u| owner_mnode[u].is_some()).collect();
        let (_, _, src_map) = multi_source_dijkstra(&proxy_adj, &owned_srcs, f64::INFINITY);
        for u in 0..n_proxy {
            if owner_mnode[u].is_none() {
                let m_id = src_map[u].and_then(|s| owner_mnode[s]).unwrap_or(0);
                owner_mnode[u] = Some(m_id);
                mnodes[m_id].owned_proxies.push(u);
            }
        }
    }

    // --- Stage 4: Simplify Medial Tree into Clean Hub-and-Chain Topology & Fail-Closed Monolith Gate ---
    let mut alive = vec![true; mnodes.len()];

    // Helper: prune tiny noisy leaf twigs (< 0.055 * char_diag) and collapse hubs closer than 0.052 * char_diag
    let min_twig_len = 0.055 * char_diag;
    let hub_merge_dist = 0.052 * char_diag;

    let reassign_mnode = |old_m: usize, new_m: usize, mnodes: &mut [MedialNode], owner: &mut [Option<usize>]| {
        let moved: Vec<usize> = std::mem::take(&mut mnodes[old_m].owned_proxies);
        for u in moved {
            owner[u] = Some(new_m);
            mnodes[new_m].owned_proxies.push(u);
        }
    };

    for _clean_pass in 0..4 {
        // 1. Prune short leaf chains
        let leaf_ids: Vec<usize> = (1..mnodes.len())
            .filter(|&i| alive[i] && mnodes[i].children.iter().all(|&c| !alive[c]))
            .collect();
        for leaf in leaf_ids {
            if !alive[leaf] {
                continue;
            }
            // Walk up to nearest hub (or root)
            let mut chain = vec![leaf];
            let mut cur = mnodes[leaf].parent;
            let mut len = 0.0;
            while let Some(p) = cur {
                len += (mnodes[*chain.last().unwrap()].pos - mnodes[p].pos).length();
                let active_ch = mnodes[p].children.iter().filter(|&&c| alive[c]).count();
                if p == 0 || active_ch >= 2 {
                    break;
                }
                chain.push(p);
                cur = mnodes[p].parent;
            }
            let Some(hub) = cur else { continue };
            let chain_verts: usize = chain.iter().map(|&m| mnodes[m].owned_proxies.len()).sum();
            if len < min_twig_len || chain_verts < 4 {
                for &m in &chain {
                    alive[m] = false;
                    reassign_mnode(m, hub, &mut mnodes, &mut owner_mnode);
                }
            }
        }

        // 2. Collapse close adjacent hubs (`hub_b` very close to parent `hub_a`)
        for h in 1..mnodes.len() {
            if !alive[h] {
                continue;
            }
            let active_ch = mnodes[h].children.iter().filter(|&&c| alive[c]).count();
            if active_ch < 2 {
                continue;
            }
            // Walk up to parent hub
            let mut path_up = vec![h];
            let mut cur = mnodes[h].parent;
            let mut dist_up = 0.0;
            while let Some(p) = cur {
                dist_up += (mnodes[*path_up.last().unwrap()].pos - mnodes[p].pos).length();
                let p_ch = mnodes[p].children.iter().filter(|&&c| alive[c]).count();
                if p == 0 || p_ch >= 2 {
                    break;
                }
                path_up.push(p);
                cur = mnodes[p].parent;
            }
            if let Some(p_hub) = cur {
                if dist_up < hub_merge_dist {
                    let h_children: Vec<usize> = mnodes[h]
                        .children
                        .iter()
                        .copied()
                        .filter(|&c| alive[c])
                        .collect();
                    for &ch in &h_children {
                        mnodes[ch].parent = Some(p_hub);
                        mnodes[p_hub].children.push(ch);
                    }
                    mnodes[h].children.clear();
                    for &m in &path_up {
                        alive[m] = false;
                        reassign_mnode(m, p_hub, &mut mnodes, &mut owner_mnode);
                    }
                }
            }
        }
    }

    // Simultaneous multi-source geodesic Voronoi re-partition across ALL surviving medial nodes!
    // Each eligible medial node selects its 3 globally closest surface proxies that lie strictly
    // inside its local cross-section AND are strictly closer to it (or its own branch) than to any
    // other branch's medial node — mathematically preventing a stale Stage-3 proxy from planting a
    // seed across an inter-limb gap onto a close opposite leg!
    {
        let mut is_hub_pre = vec![false; mnodes.len()];
        is_hub_pre[0] = true;
        for i in 1..mnodes.len() {
            if alive[i] && mnodes[i].children.iter().filter(|&&c| alive[c]).count() >= 2 {
                is_hub_pre[i] = true;
            }
        }
        // Assign each alive medial node a branch tag (root=0, hubs=their own id, chains=first node after hub)
        let mut branch_tag = vec![0usize; mnodes.len()];
        for i in 1..mnodes.len() {
            if !alive[i] {
                continue;
            }
            if is_hub_pre[i] {
                branch_tag[i] = i;
            } else {
                let mut cur = i;
                while let Some(p) = mnodes[cur].parent {
                    if is_hub_pre[p] {
                        break;
                    }
                    cur = p;
                }
                branch_tag[i] = cur;
            }
        }
        let mut seeder_nodes: Vec<usize> = vec![0];
        for m in 1..mnodes.len() {
            if !alive[m] {
                continue;
            }
            // Skip immediate junction ring directly attached to a hub when this branch continues further out
            let parent_is_hub = mnodes[m].parent.is_some_and(|p| is_hub_pre[p]);
            let has_alive_child = mnodes[m].children.iter().any(|&c| alive[c]);
            if parent_is_hub && !is_hub_pre[m] && has_alive_child {
                continue;
            }
            seeder_nodes.push(m);
        }
        // For every proxy `u`, find its globally closest surviving seeder medial node!
        let mut closest_seeder = vec![0usize; n_proxy];
        let mut closest_seeder_d2 = vec![f64::INFINITY; n_proxy];
        for u in 0..n_proxy {
            let pu = proxy_pos[u];
            let mut best_m = 0usize;
            let mut best_d2 = f64::INFINITY;
            for &m in &seeder_nodes {
                let d2 = (pu - mnodes[m].pos).length_squared();
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_m = m;
                }
            }
            closest_seeder[u] = best_m;
            closest_seeder_d2[u] = best_d2;
        }

        let mut seed_proxies: Vec<usize> = Vec::new();
        let mut seed_owner: HashMap<usize, usize> = HashMap::new();
        for &m in &seeder_nodes {
            if m == 0 {
                continue;
            }
            let mp = mnodes[m].pos;
            let rad_lim2 = ((mnodes[m].radius * 1.40).max(0.032 * char_diag)).powi(2);
            let m_tag = branch_tag[m];
            let mut scored: Vec<(f64, usize)> = Vec::new();
            for u in 0..n_proxy {
                if branch_tag[closest_seeder[u]] != m_tag {
                    continue;
                }
                let d2 = (proxy_pos[u] - mp).length_squared();
                if d2 <= rad_lim2 {
                    scored.push((d2, u));
                }
            }
            if scored.is_empty() {
                // Fallback: closest proxies whose closest seeder shares `m_tag`
                for u in 0..n_proxy {
                    if branch_tag[closest_seeder[u]] == m_tag {
                        scored.push(((proxy_pos[u] - mp).length_squared(), u));
                    }
                }
            }
            scored.sort_by(|a, b| a.0.total_cmp(&b.0));
            for &(_, u) in scored.iter().take(3) {
                if !seed_owner.contains_key(&u) {
                    seed_owner.insert(u, m);
                    seed_proxies.push(u);
                }
            }
        }
        let mut root_scored: Vec<(f64, usize)> = (0..n_proxy)
            .filter(|&u| closest_seeder[u] == 0)
            .map(|u| (closest_seeder_d2[u], u))
            .collect();
        root_scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, u) in root_scored.iter().take(10) {
            if !seed_owner.contains_key(&u) {
                seed_owner.insert(u, 0);
                seed_proxies.push(u);
            }
        }
        if !seed_proxies.is_empty() {
            let (_, _, src_map) = multi_source_dijkstra(&proxy_adj, &seed_proxies, f64::INFINITY);
            for m in 0..mnodes.len() {
                mnodes[m].owned_proxies.clear();
            }
            for u in 0..n_proxy {
                let new_m = src_map[u]
                    .and_then(|s| seed_owner.get(&s).copied())
                    .unwrap_or(0);
                owner_mnode[u] = Some(new_m);
                mnodes[new_m].owned_proxies.push(u);
            }
        }
    }

    // Extract clean hub-to-hub and hub-to-leaf chains
    let mut is_hub = vec![false; mnodes.len()];
    is_hub[0] = true;
    for i in 1..mnodes.len() {
        if alive[i] && mnodes[i].children.iter().filter(|&&c| alive[c]).count() >= 2 {
            is_hub[i] = true;
        }
    }

    let mut chains: Vec<ChainSegment> = Vec::new();
    for h in 0..mnodes.len() {
        if !alive[h] || !is_hub[h] {
            continue;
        }
        let active_kids: Vec<usize> = mnodes[h].children.iter().copied().filter(|&c| alive[c]).collect();
        for start_c in active_kids {
            let mut seq = vec![h, start_c];
            let mut cur = start_c;
            loop {
                let kids: Vec<usize> = mnodes[cur].children.iter().copied().filter(|&c| alive[c]).collect();
                if kids.len() != 1 || is_hub[cur] {
                    break;
                }
                cur = kids[0];
                seq.push(cur);
            }
            let is_leaf = mnodes[cur].children.iter().all(|&c| !alive[c]);
            let mut plen = 0.0;
            for w in seq.windows(2) {
                plen += (mnodes[w[1]].pos - mnodes[w[0]].pos).length();
            }
            let mut rs: Vec<f64> = seq[1..].iter().map(|&m| mnodes[m].radius).collect();
            let max_r = rs.iter().copied().fold(0.0f64, f64::max);
            rs.sort_by(f64::total_cmp);
            let med_r = if rs.is_empty() { 0.0 } else { rs[rs.len() / 2] };
            chains.push(ChainSegment {
                mnodes: seq,
                parent_hub: h,
                end_node: cur,
                is_leaf,
                polyline_len: plen,
                max_radius: max_r,
                median_radius: med_r,
                role_group: "limb".into(),
                role_confidence: 0.78,
                topology_role: "bilateral_limb".into(),
                uncertainty_reason: None,
                candidate_roles: Vec::new(),
                order_key: 0.0,
            });
        }
    }

    let leaf_chains: Vec<usize> = (0..chains.len()).filter(|&i| chains[i].is_leaf).collect();

    // Fail-closed monolithic / cylinder gate!
    if leaf_chains.len() < 2 {
        return Ok(abstained(
            source_digest.as_deref(),
            "monolithic_no_articulated_extremities",
            json!({
                "total_vertex_count": total_verts,
                "total_triangle_count": total_tris,
                "welded_vertex_count": n_weld,
                "leaf_branch_count": leaf_chains.len(),
            }),
        ));
    }
    if leaf_chains.len() == 2 {
        let c0 = &chains[leaf_chains[0]];
        let c1 = &chains[leaf_chains[1]];
        let d0 = (mnodes[c0.end_node].pos - root_pos).normalize_or_zero();
        let d1 = (mnodes[c1.end_node].pos - root_pos).normalize_or_zero();
        let r_ratio = c0.median_radius.min(c1.median_radius)
            / c0.max_radius.max(c1.max_radius).max(0.5 * thick_core).max(1e-6);
        // Pure opposite-pole cylinder / capsule / elongated box has 2 collinear poles & uniform thickness!
        if d0.dot(d1) < -0.80 && r_ratio > 0.55 {
            return Ok(abstained(
                source_digest.as_deref(),
                "insufficient_limb_topology",
                json!({
                    "total_vertex_count": total_verts,
                    "total_triangle_count": total_tris,
                    "leaf_branch_count": 2,
                    "axis_opposition_dot": round_dp(d0.dot(d1), 4),
                    "thickness_uniformity": round_dp(r_ratio, 4),
                }),
            ));
        }
    }

    // --- Stage 4b: Orientation-Invariant Anatomical Role Classification ---
    // 1. Identify HEAD:
    //    Case A: A non-root hub `h` whose children are ALL slender leaf branches (e.g., head with 2 long ears!)
    //    Case B: Thickest/highest unpaired leaf chain attached to root or spine!
    let mut head_hub_mnode: Option<usize> = None;
    let mut head_chain_idx: Option<usize> = None;

    let non_root_hubs: Vec<usize> = (1..mnodes.len()).filter(|&i| alive[i] && is_hub[i]).collect();
    let mut best_hub_score = -1e9f64;
    for &h in &non_root_hubs {
        let child_chains: Vec<usize> = (0..chains.len())
            .filter(|&ci| chains[ci].parent_hub == h)
            .collect();
        if child_chains.len() < 2 {
            continue;
        }
        let all_leaves = child_chains.iter().all(|&ci| chains[ci].is_leaf);
        // Detect bilateral mirror-symmetric upward pairs mounted on hub `h` (ears, antennae, horns,
        // bulbous eyestalks) so bulbous tips don't falsely trip `has_thick_higher_child`!
        let is_bilateral_upward_pair = |ci: usize| -> bool {
            let tip_a = mnodes[chains[ci].end_node].pos;
            let da = tip_a - mnodes[h].pos;
            if da.dot(up) <= 0.04 * char_diag {
                return false;
            }
            let da_h = da - up * da.dot(up);
            if da_h.length() < 0.02 * char_diag {
                return false;
            }
            child_chains.iter().any(|&oj| {
                if oj == ci {
                    return false;
                }
                let tip_b = mnodes[chains[oj].end_node].pos;
                let db = tip_b - mnodes[h].pos;
                let db_h = db - up * db.dot(up);
                let h_diff = ((tip_a - tip_b).dot(up)).abs() / char_diag;
                let len_ratio = chains[ci].polyline_len.min(chains[oj].polyline_len)
                    / chains[ci].polyline_len.max(chains[oj].polyline_len).max(1e-6);
                db.dot(up) > 0.04 * char_diag
                    && db_h.length() >= 0.02 * char_diag
                    && da_h.normalize().dot(db_h.normalize()) < 0.35
                    && h_diff < 0.14
                    && len_ratio > 0.62
            })
        };
        let upward_slender_count = child_chains
            .iter()
            .filter(|&&ci| {
                let tip = mnodes[chains[ci].end_node].pos;
                let rising = (tip - mnodes[h].pos).dot(up) > 0.04 * char_diag;
                rising
                    && (chains[ci].median_radius < mnodes[h].radius * 0.92
                        || is_bilateral_upward_pair(ci))
            })
            .count();
        // Only an UNPAIRED thick upward branch (e.g. thick central head rising above a biped chest)
        // disqualifies `h` as a head+ears/antennae hub!
        let has_thick_higher_child = child_chains.iter().any(|&ci| {
            let tip = mnodes[chains[ci].end_node].pos;
            !is_bilateral_upward_pair(ci)
                && chains[ci].median_radius >= mnodes[h].radius * 0.65
                && chains[ci].max_radius >= mnodes[h].radius * 0.72
                && (tip - mnodes[h].pos).dot(up) > 0.08 * char_diag
        });
        let h_up = (mnodes[h].pos - root_pos).dot(up) / char_diag;
        let mean_child_tip_up = child_chains
            .iter()
            .map(|&ci| (mnodes[chains[ci].end_node].pos - root_pos).dot(up) / char_diag)
            .sum::<f64>()
            / (child_chains.len() as f64);
        let r_score = mnodes[h].radius / (0.5 * thick_core).max(1e-6);
        let color_bonus = effective_face_centroid
            .map(|cc| {
                let h_dir = (mnodes[h].pos - root_pos).normalize_or_zero();
                let c_dir = (cc - root_pos).normalize_or_zero();
                if h_dir.dot(c_dir) > 0.30 { 0.25 } else { 0.0 }
            })
            .unwrap_or(0.0);
        // Also recognize a thick skull hub bearing 1 single upward crown horn/crest plus 1 short
        // non-grounded facial snout bulge (so a single-horned head is never demoted to `spine`!).
        let single_horn_plus_snout = child_chains.len() == 2
            && upward_slender_count == 1
            && r_score >= 0.42
            && (color_bonus > 0.0 || h_up >= 0.08)
            && child_chains.iter().all(|&ci| {
                let tip = mnodes[chains[ci].end_node].pos;
                let rising = (tip - mnodes[h].pos).dot(up) > 0.04 * char_diag;
                rising
                    || (chains[ci].polyline_len < 0.24 * char_diag
                        && (tip.dot(up) - g_min.dot(up)) / (g_max.dot(up) - g_min.dot(up)).max(1e-6)
                            > 0.25)
            });
        if all_leaves
            && (upward_slender_count >= 2 || single_horn_plus_snout)
            && !has_thick_higher_child
            && h_up >= 0.02
            && mean_child_tip_up > 0.08
        {
            let score = 0.55 * h_up + 0.35 * mean_child_tip_up + 0.10 * r_score + color_bonus;
            if score > best_hub_score {
                best_hub_score = score;
                head_hub_mnode = Some(h);
            }
        }
    }

    if let Some(hh) = head_hub_mnode {
        // Mark the chain leading INTO `hh` as `"head"`.
        // Bilateral upward crown leaves are `"ear"`, a lone unpaired crown horn/crest is `"attachment"`,
        // and short thick facial bulges are absorbed cleanly into `"head"`!
        let hh_r = mnodes[hh].radius;
        let upward_crown_total = chains
            .iter()
            .filter(|c| {
                c.parent_hub == hh
                    && c.is_leaf
                    && ((mnodes[c.end_node].pos - mnodes[hh].pos).dot(up) > 0.05 * char_diag
                        && c.polyline_len >= 0.09 * char_diag)
            })
            .count();
        let mut head_chain_ref = None;
        for (ci, c) in chains.iter_mut().enumerate() {
            if c.end_node == hh {
                c.role_group = "head".into();
                c.role_confidence = 0.90;
                c.topology_role = "head_core".into();
                head_chain_ref = Some(ci);
            }
        }
        let mut absorbed_head_chains: Vec<usize> = Vec::new();
        for (ci, c) in chains.iter_mut().enumerate() {
            if c.parent_hub == hh && c.is_leaf {
                let tip_rise = (mnodes[c.end_node].pos - mnodes[hh].pos).dot(up);
                let is_tall_upward_crown = tip_rise > 0.05 * char_diag && c.polyline_len >= 0.09 * char_diag;
                if is_tall_upward_crown || (c.median_radius < hh_r * 0.72 && c.polyline_len >= 0.10 * char_diag) {
                    if upward_crown_total == 1 && is_tall_upward_crown {
                        c.role_group = "attachment".into();
                        c.role_confidence = 0.78;
                        c.topology_role = "secondary_leaf".into();
                    } else {
                        c.role_group = "ear".into();
                        c.role_confidence = 0.88;
                        c.topology_role = "bilateral_ear".into();
                    }
                    // Trim any proximal thick skull/cheek rings that the first-discovered ear/antenna
                    // passed through before exiting the crown of the head into its slender stalk,
                    // returning those skull vertices cleanly to `head` (`hh`)!
                    while c.mnodes.len() > 2 {
                        let m1 = c.mnodes[1];
                        let m1_r = mnodes[m1].radius;
                        let m1_rise = (mnodes[m1].pos - mnodes[hh].pos).dot(up);
                        let m1_dist = (mnodes[m1].pos - mnodes[hh].pos).length();
                        let still_inside_skull = (m1_r >= hh_r * 0.68 && m1_rise < 0.08 * char_diag)
                            || (m1_rise < 0.0 && m1_dist < hh_r * 1.15);
                        if still_inside_skull {
                            alive[m1] = false;
                            reassign_mnode(m1, hh, &mut mnodes, &mut owner_mnode);
                            c.mnodes.remove(1);
                        } else {
                            break;
                        }
                    }
                    // Recompute polyline_len after skull-ring trim
                    let mut new_len = 0.0f64;
                    for w in c.mnodes.windows(2) {
                        new_len += (mnodes[w[1]].pos - mnodes[w[0]].pos).length();
                    }
                    c.polyline_len = new_len;
                } else if c.median_radius >= hh_r * 0.58 || c.polyline_len < 0.14 * char_diag {
                    // Absorb facial bulge / snout back into head hub `hh`!
                    for &m in &c.mnodes[1..] {
                        alive[m] = false;
                        reassign_mnode(m, hh, &mut mnodes, &mut owner_mnode);
                    }
                    absorbed_head_chains.push(ci);
                } else {
                    c.role_group = "ear".into();
                    c.role_confidence = 0.85;
                    c.topology_role = "bilateral_ear".into();
                }
            }
        }
        if !absorbed_head_chains.is_empty() {
            absorbed_head_chains.sort_unstable();
            for &ci in absorbed_head_chains.iter().rev() {
                chains.remove(ci);
            }
            let _ = head_chain_ref;
        }
    } else {
        // No eared head hub -> evaluate unpaired leaf chains for a genuinely thick/elevated or
        // color-corroborated `"head"`. Never force a slender horizontal tail into `"head"`!
        let max_leaf_r = leaf_chains
            .iter()
            .map(|&ci| chains[ci].max_radius)
            .fold(1e-6f64, f64::max);
        let core_r = (0.5 * thick_core).max(1e-6);
        let core_color_dir = effective_face_centroid.and_then(|cc| {
            let d = cc - root_pos;
            let dh = d - up * d.dot(up);
            if d.length() < 0.68 * char_diag && dh.length() > 0.025 * char_diag {
                Some(dh.normalize())
            } else {
                None
            }
        });
        let mut best_h_score = -1e9f64;
        let mut best_h_conf = 0.0f64;
        for &ci in &leaf_chains {
            let tip = mnodes[chains[ci].end_node].pos;
            let h_up = (tip - root_pos).dot(up) / char_diag;
            let r_norm = chains[ci].max_radius / max_leaf_r;
            let tip_dir_h = ((tip - root_pos) - up * (tip - root_pos).dot(up)).normalize_or_zero();
            // Check whether this chain has a genuine bilateral mirror twin of similar length, height,
            // AND thickness (limbs/wings/swept crests do; a bulky midline head vs a slender opposite-end
            // midline tail does NOT!).
            let tip_lat_sym = (tip - sym_frame.plane_origin).dot(sym_frame.side_axis);
            let has_similar_twin = leaf_chains.iter().any(|&oj| {
                if oj == ci {
                    return false;
                }
                let tip_o = mnodes[chains[oj].end_node].pos;
                let h_diff = ((tip - tip_o).dot(up)).abs() / char_diag;
                let len_ratio = chains[ci].polyline_len.min(chains[oj].polyline_len)
                    / chains[ci].polyline_len.max(chains[oj].polyline_len).max(1e-6);
                let r_ratio = chains[ci].max_radius.min(chains[oj].max_radius)
                    / chains[ci].max_radius.max(chains[oj].max_radius).max(1e-6);
                // On a uniquely bilateral body, a head and tail both lie near the sagittal midline
                // (`|lat| < 0.08 * diag`) rather than on opposite sides of the symmetry plane!
                if sym_frame.has_confident_plane && sym_frame.is_uniquely_bilateral {
                    let tip_o_lat = (tip_o - sym_frame.plane_origin).dot(sym_frame.side_axis);
                    let both_midline = tip_lat_sym.abs() < 0.085 * char_diag
                        && tip_o_lat.abs() < 0.14 * char_diag;
                    if both_midline {
                        return false;
                    }
                    if tip_lat_sym * tip_o_lat >= 0.0 && tip_lat_sym.abs() > 0.04 * char_diag {
                        return false;
                    }
                }
                if r_ratio < 0.52 && chains[ci].max_radius > chains[oj].max_radius {
                    return false;
                }
                // A branch can traverse a different hub on the far side of a
                // curved torso. Compare both tips before treating either as
                // the head. Geodesic length alone misses those pairs.
                (h_diff < 0.12 && len_ratio > 0.72)
                    || opposed_high_tips(tip, tip_o, g_center, up, char_diag)
            });
            if has_similar_twin {
                continue;
            }
            // Check optional painted color corroboration / contradiction on this branch
            let color_dot = core_color_dir.map(|cd| tip_dir_h.dot(cd)).unwrap_or(0.0);
            let color_opposes = core_color_dir.is_some() && color_dot < -0.25;
            // Projection discards elevation. A low pendant tip can line up
            // perfectly with facial paint in the horizontal plane and point
            // the opposite way in 3D. Hue alone cannot justify that label.
            let full_direction = (tip - root_pos).normalize_or_zero();
            let agreement = effective_face_centroid
                .map(|cc| (cc - root_pos).normalize_or_zero().dot(full_direction))
                .unwrap_or(0.0);
            let color_supports = core_color_dir.is_some()
                && color_dot > 0.35
                && agreement > 0.35
                && h_up >= -0.08
                // Interior branches folded back into the torso can point
                // toward a painted patch while moving away from it. Require
                // independent evidence of a terminal protrusion.
                && outside_attachment(root_pos, mnodes[chains[ci].parent_hub].pos, tip);

            // Reject slender horizontal midline branches (tails!) so they never get mislabeled as `head`!
            let is_slender = chains[ci].median_radius < 0.38 * core_r && chains[ci].max_radius < 0.56 * core_r;
            let is_low_horizontal = h_up < 0.13 && !color_supports;
            let is_slender_non_elevated = is_slender && h_up < 0.22;
            if color_opposes || is_low_horizontal || is_slender_non_elevated {
                continue;
            }
            let conf = (0.52
                + 0.25 * (h_up / 0.35).clamp(0.0, 1.0)
                + 0.18 * r_norm.clamp(0.0, 1.0)
                + if color_supports { 0.12 } else { 0.0 })
            .clamp(0.0, 0.96);
            let score = 0.45 * r_norm + 0.40 * h_up + 0.35 + if color_supports { 0.25 } else { 0.0 };
            if score > best_h_score {
                best_h_score = score;
                best_h_conf = conf;
                head_chain_idx = Some(ci);
            }
        }
        if let Some(hci) = head_chain_idx {
            chains[hci].role_group = "head".into();
            chains[hci].role_confidence = best_h_conf;
            chains[hci].topology_role = "head_core".into();
        }
    }

    // Recompute leaf_chains after any absorbed face-dome removals
    let leaf_chains: Vec<usize> = (0..chains.len()).filter(|&i| chains[i].is_leaf).collect();

    // Mark any internal hub-to-hub chains (other than head) as `"spine"`
    for c in &mut chains {
        if !c.is_leaf && c.role_group != "head" {
            c.role_group = "spine".into();
            c.role_confidence = 0.88;
            c.topology_role = "spine".into();
        }
    }

    // Refine head hub position toward volumetric skull interior centroid BEFORE computing torso anterior axis!
    if let Some(hh) = head_hub_mnode {
        let mut h_surf_acc = DVec3::ZERO;
        let mut h_med_acc = DVec3::ZERO;
        let mut h_area_acc = 0.0;
        let mut accum_proxy = |pu: usize| {
            let aw = proxy_area[pu];
            h_surf_acc += proxy_pos[pu] * aw;
            h_med_acc += medial_point(pu) * aw;
            h_area_acc += aw;
        };
        for &pu in &mnodes[hh].owned_proxies {
            accum_proxy(pu);
        }
        for c in &chains {
            if c.role_group == "head" {
                for &m in &c.mnodes[1..] {
                    for &pu in &mnodes[m].owned_proxies {
                        accum_proxy(pu);
                    }
                }
            }
        }
        if h_area_acc > 1e-12 {
            let h_surf = h_surf_acc / h_area_acc;
            let h_med = h_med_acc / h_area_acc;
            let mut h_centroid = 0.45 * h_surf + 0.55 * h_med;
            // Align elevation gently toward a verified anterior painted face on this skull so a
            // high antenna/ear fork does not pull the head pivot above the eyes.
            if let Some(fc) = face_cue.as_ref() {
                if fc.confidence >= 0.70 && (fc.centroid - h_centroid).length() < 0.38 * char_diag {
                    let dy = (fc.centroid - h_centroid).dot(up);
                    h_centroid += up * (dy * 0.45).clamp(-0.08 * char_diag, 0.08 * char_diag);
                }
            }
            let refined = mnodes[hh].pos.lerp(h_centroid, 0.78);
            if (refined - root_pos).length() >= 0.04 * char_diag {
                mnodes[hh].pos = refined;
            }
        }
    }

    // Compute orientation-invariant anatomical body frame (`fwd_anat`, `side_axis`) and anterior confidence!
    let has_head_branch = head_hub_mnode.is_some() || chains.iter().any(|c| c.role_group == "head");
    let head_pos = if let Some(hh) = head_hub_mnode {
        mnodes[hh].pos
    } else if let Some(hci) = chains.iter().position(|c| c.role_group == "head") {
        mnodes[chains[hci].end_node].pos
    } else if let Some(cc) = effective_face_centroid {
        cc
    } else {
        root_pos + up * (0.25 * char_diag)
    };
    let mut torso_anchor = root_pos;
    let mut max_anchor_dist = (head_pos - root_pos).length();
    for c in &chains {
        if c.role_group == "spine" {
            let p = mnodes[c.end_node].pos;
            let d = (head_pos - p).length();
            if d > max_anchor_dist {
                max_anchor_dist = d;
                torso_anchor = p;
            }
        }
    }
    let body_mid = 0.5 * (torso_anchor + head_pos);
    let body_vec = head_pos - torso_anchor;
    let body_horiz = body_vec - up * body_vec.dot(up);
    let is_horizontal_body = has_head_branch && body_horiz.length() >= 0.12 * char_diag;

    // Orient global 3D bilateral symmetry plane with the strongest anterior evidence (head, coherent face cue, or color centroid)
    let anterior_hint: Option<DVec3> = if has_head_branch && body_horiz.length() >= 0.05 * char_diag {
        let bh = body_horiz.normalize();
        if let Some(fc) = face_cue.as_ref() {
            if fc.outward_dir.dot(bh) > 0.25 {
                Some((bh + fc.outward_dir * if fc.has_eye_pair { 0.85 } else { 0.45 }).normalize())
            } else {
                Some(bh)
            }
        } else {
            Some(bh)
        }
    } else if let Some(fc) = face_cue.as_ref() {
        let ch = (fc.centroid - root_pos) - up * (fc.centroid - root_pos).dot(up);
        if ch.length() > 0.03 * char_diag && ch.normalize().dot(fc.outward_dir) > 0.15 {
            Some((ch.normalize() + fc.outward_dir).normalize())
        } else {
            Some(fc.outward_dir)
        }
    } else if has_head_branch && body_horiz.length() > 0.02 * char_diag {
        Some(body_horiz.normalize())
    } else {
        effective_face_centroid.and_then(|cc| {
            let ch = (cc - root_pos) - up * (cc - root_pos).dot(up);
            if ch.length() > 0.02 * char_diag {
                Some(ch.normalize())
            } else {
                None
            }
        })
    };
    sym_frame.orient_with_hint(up, anterior_hint);

    let anterior_axis_confidence: f64;
    let (fwd_anat, side_axis) = if is_horizontal_body {
        let bh_norm = body_horiz.normalize();
        if sym_frame.has_confident_plane && sym_frame.fwd_axis.dot(bh_norm) > 0.55 {
            // Snap to the exact 3D bilateral plane (immune to one off-center spine medial node!)
            anterior_axis_confidence = if face_cue.as_ref().is_some_and(|fc| fc.has_eye_pair) {
                0.94
            } else {
                0.91
            };
            (sym_frame.fwd_axis, sym_frame.side_axis)
        } else {
            let sa = up.cross(bh_norm).normalize();
            anterior_axis_confidence = 0.90;
            (bh_norm, sa)
        }
    } else if sym_frame.has_confident_plane {
        let fh = sym_frame.fwd_axis;
        let sa = sym_frame.side_axis;
        if has_head_branch {
            let head_h = (head_pos - root_pos) - up * (head_pos - root_pos).dot(up);
            anterior_axis_confidence = if let Some(fc) = face_cue.as_ref() {
                fc.confidence.max(if head_h.length() > 0.02 * char_diag { 0.84 } else { 0.76 })
            } else if head_h.length() > 0.02 * char_diag {
                0.84
            } else {
                0.72
            };
        } else if let Some(fc) = face_cue.as_ref() {
            anterior_axis_confidence = fc.confidence;
        } else if let Some(cc) = effective_face_centroid {
            let ch = (cc - root_pos) - up * (cc - root_pos).dot(up);
            anterior_axis_confidence = if ch.length() > 0.03 * char_diag { 0.74 } else { 0.42 };
        } else {
            anterior_axis_confidence = 0.35;
        }
        (fh, sa)
    } else {
        // Fallback when mesh has low global reflection symmetry: derive side axis from limb spread PCA
        let limb_tips: Vec<DVec3> = leaf_chains
            .iter()
            .filter(|&&ci| !matches!(chains[ci].role_group.as_str(), "head" | "ear"))
            .map(|&ci| {
                let p = mnodes[chains[ci].end_node].pos - root_pos;
                p - up * p.dot(up)
            })
            .collect();
        let (_, _, evecs) = pca_points(&limb_tips);
        let sa = (evecs[0] - up * evecs[0].dot(up)).normalize_or_zero();
        let sa = if sa.length_squared() > 0.25 { sa } else { DVec3::X };
        let mut fh = sa.cross(up).normalize();
        if has_head_branch {
            let head_h = (head_pos - root_pos) - up * (head_pos - root_pos).dot(up);
            if head_h.dot(fh) < -0.01 * char_diag {
                fh = -fh;
            }
            anterior_axis_confidence = if head_h.length() > 0.02 * char_diag { 0.84 } else { 0.72 };
        } else if let Some(cc) = effective_face_centroid {
            let ch = (cc - root_pos) - up * (cc - root_pos).dot(up);
            if ch.dot(fh) < -0.01 * char_diag {
                fh = -fh;
            }
            anterior_axis_confidence = if ch.length() > 0.03 * char_diag { 0.74 } else { 0.42 };
        } else {
            anterior_axis_confidence = 0.35;
        }
        (fh, sa)
    };

    // 2. Classify non-head leaf branches using true mesh-vertex ground contact, optimal minimum-cost
    //    bilateral mirror pairing, and localized honest uncertainty (never nuking confident grounded
    //    bilateral limb pairs because of one unrelated unpaired tail or crown horn!).
    let limb_candidates: Vec<usize> = leaf_chains
        .iter()
        .copied()
        .filter(|&ci| !matches!(chains[ci].role_group.as_str(), "head" | "ear"))
        .collect();

    if !limb_candidates.is_empty() {
        let up_min_g = g_min.dot(up);
        let up_span_g = (g_max.dot(up) - up_min_g).max(1e-6);
        let mut app_cands: Vec<AppendageCandidate> = Vec::with_capacity(limb_candidates.len());
        for &ci in &limb_candidates {
            let c = &chains[ci];
            let attach_pos = mnodes[c.mnodes[1.min(c.mnodes.len() - 1)]].pos;
            let tip_pos = mnodes[c.end_node].pos;
            let mut lowest_up = tip_pos.dot(up).min(attach_pos.dot(up));
            let mut highest_up = tip_pos.dot(up).max(attach_pos.dot(up));
            let mut area_sum = 0.0f64;
            let mut pos_sum = DVec3::ZERO;
            let mut col_sum = DVec3::ZERO;
            for &m in &c.mnodes[1..] {
                for &pu in &mnodes[m].owned_proxies {
                    let aw = proxy_area[pu].max(1e-9);
                    area_sum += aw;
                    pos_sum += proxy_pos[pu] * aw;
                    if used_vertex_colors {
                        col_sum += proxy_color[pu] * aw;
                    }
                    if proxy_lowest_up[pu] < lowest_up {
                        lowest_up = proxy_lowest_up[pu];
                    }
                    if proxy_highest_up[pu] > highest_up {
                        highest_up = proxy_highest_up[pu];
                    }
                }
            }
            let centroid = if area_sum > 1e-12 {
                pos_sum / area_sum
            } else {
                0.5 * (attach_pos + tip_pos)
            };
            let mean_color = if used_vertex_colors && area_sum > 1e-12 {
                Some(col_sum / area_sum)
            } else {
                None
            };
            app_cands.push(AppendageCandidate {
                id: ci,
                attach_pos,
                centroid,
                tip_pos,
                lowest_up,
                highest_up,
                length: c.polyline_len,
                median_radius: c.median_radius,
                area: area_sum,
                mean_color,
            });
        }
        let app_ctx = AppendageContext {
            up,
            fwd_axis: fwd_anat,
            side_axis,
            body_mid,
            root_pos,
            head_pos,
            has_head_branch,
            is_horizontal_body,
            floor_up: up_min_g,
            char_height: up_span_g,
            char_diag,
            thick_core,
            anterior_axis_confidence,
            has_color_face_cue: effective_face_centroid.is_some(),
            sym_frame,
        };
        let assignments = classify_appendages(&app_cands, &app_ctx);
        for a in assignments {
            chains[a.id].role_group = a.role_group;
            chains[a.id].role_confidence = a.role_confidence;
            chains[a.id].topology_role = a.topology_role;
            chains[a.id].uncertainty_reason = a.uncertainty_reason;
            chains[a.id].candidate_roles = a.candidate_roles;
        }
    }

    // Absorb stubby torso-width rounded rear rump caps that Stage 3 discovered behind the
    // hindlimb hub on tailless quadrupeds: genuine tails are either slender relative to the
    // torso core (`median_radius < 0.45 * core_r`) or protrude well past a hemisphere!
    {
        let core_r = (0.5 * thick_core).max(1e-6);
        let mut absorbed_rump_caps: Vec<usize> = Vec::new();
        for (ci, c) in chains.iter().enumerate() {
            if !c.is_leaf || !matches!(c.role_group.as_str(), "tail" | "attachment") {
                continue;
            }
            let tip_fwd = (mnodes[c.end_node].pos - root_pos).dot(fwd_anat);
            if tip_fwd >= -0.05 * char_diag {
                continue;
            }
            let euclid_len = (mnodes[c.end_node].pos - mnodes[c.parent_hub].pos).length();
            let is_stubby_rump_cap = c.median_radius >= 0.45 * core_r
                && euclid_len <= 2.35 * c.median_radius
                && c.polyline_len <= 0.34 * char_diag;
            if is_stubby_rump_cap {
                for &m in &c.mnodes[1..] {
                    alive[m] = false;
                    reassign_mnode(m, c.parent_hub, &mut mnodes, &mut owner_mnode);
                }
                absorbed_rump_caps.push(ci);
            }
        }
        if !absorbed_rump_caps.is_empty() {
            absorbed_rump_caps.sort_unstable();
            for &ci in absorbed_rump_caps.iter().rev() {
                chains.remove(ci);
            }
        }
    }

    // Assign deterministic spatial sort key within each role_group (by side_axis, then anterior)
    for c in &mut chains {
        let tip = mnodes[c.end_node].pos - body_mid;
        c.order_key = tip.dot(side_axis) * 10.0 + tip.dot(fwd_anat);
    }

    // --- Stage 4c: Build Compact ~10–26 Bone Parent-First Final Skeleton ---
    // If all chains attach directly to root (0) with both anterior (head/forelimbs) AND posterior
    // (hindlimbs/tail) groups separated along `fwd_anat`, synthesize an anatomical `spine` hub
    // inside the upper/anterior torso so the torso bends naturally!
    let has_explicit_spine = chains.iter().any(|c| c.role_group == "spine");
    let ant_root_chains: Vec<usize> = (0..chains.len())
        .filter(|&ci| {
            chains[ci].parent_hub == 0
                && matches!(chains[ci].role_group.as_str(), "head" | "forelimb")
        })
        .collect();
    let post_root_chains: Vec<usize> = (0..chains.len())
        .filter(|&ci| {
            chains[ci].parent_hub == 0
                && matches!(chains[ci].role_group.as_str(), "hindlimb" | "tail")
        })
        .collect();

    let mut synth_spine_pos: Option<DVec3> = None;
    if !has_explicit_spine && !ant_root_chains.is_empty() && !post_root_chains.is_empty() {
        let mut ant_acc = DVec3::ZERO;
        for &ci in &ant_root_chains {
            let m_attach = chains[ci].mnodes[1.min(chains[ci].mnodes.len() - 1)];
            ant_acc += mnodes[m_attach].pos;
        }
        let ant_mean = ant_acc / (ant_root_chains.len() as f64);
        let cand_spine_raw = root_pos.lerp(ant_mean, 0.55);
        let cand_spine = if sym_frame.has_confident_plane && sym_frame.symmetry_score >= 0.60 {
            sym_frame.center_near_midline(cand_spine_raw, 0.14 * char_diag, 0.92)
        } else {
            cand_spine_raw
        };
        if (cand_spine - root_pos).length() >= 0.045 * char_diag {
            synth_spine_pos = Some(cand_spine);
        }
    }

    // Track mnode -> final branch_id and build final joints in strict parent-first topological order
    let mut final_joints: Vec<FinalJoint> = Vec::new();
    let mut mnode_to_branch: Vec<usize> = vec![0; mnodes.len()];
    let mut branch_parent_branch: Vec<Option<usize>> = vec![None]; // branch 0 = root torso
    let mut branch_role_group: Vec<String> = vec!["root".into()];
    let mut branch_tip_pos: Vec<DVec3> = vec![root_pos];
    let mut branch_geo_len: Vec<f64> = vec![0.0];

    // Joint 0: root
    final_joints.push(FinalJoint {
        id: "root".into(),
        parent_idx: None,
        position: root_pos,
        role: "root".into(),
        role_confidence: 0.95,
        topology_role: "root".into(),
        overridden: false,
        uncertainty_reason: None,
        candidate_roles: Vec::new(),
        branch_id: 0,
        is_tip: false,
        rest_front: None,
    });

    let mut hub_to_joint: HashMap<usize, usize> = HashMap::new();
    hub_to_joint.insert(0, 0);

    let synth_spine_joint = if let Some(sp_pos) = synth_spine_pos {
        let jid = final_joints.len();
        final_joints.push(FinalJoint {
            id: "spine".into(),
            parent_idx: Some(0),
            position: sp_pos,
            role: "spine".into(),
            role_confidence: 0.88,
            topology_role: "spine".into(),
            overridden: false,
            uncertainty_reason: None,
            candidate_roles: Vec::new(),
            branch_id: 0,
            is_tip: false,
            rest_front: None,
        });
        Some(jid)
    } else {
        None
    };

    let min_bone_len = (0.018 * char_diag).max(1e-4);
    let floor_up_stage4c = g_min.dot(up);
    let char_height_stage4c = (g_max.dot(up) - floor_up_stage4c).max(1e-6);

    // Count planned bones first to decide whether to include optional mid-joints (staying <= 26!)
    let mut chain_order: Vec<usize> = (0..chains.len()).collect();
    // Order: spine -> head -> forelimb -> hindlimb -> wing/fin -> limb -> ear -> tail -> branch/attachment
    let group_rank = |g: &str| -> usize {
        match g {
            "spine" => 0,
            "head" => 1,
            "forelimb" => 2,
            "hindlimb" => 3,
            "wing" => 4,
            "fin" => 5,
            "limb" => 6,
            "ear" => 7,
            "tail" => 8,
            "branch" => 9,
            _ => 10,
        }
    };
    chain_order.sort_by(|&a, &b| {
        // Ensure parent hubs come first (internal chains before leaf chains, then group rank, then spatial order_key)
        chains[a]
            .is_leaf
            .cmp(&chains[b].is_leaf)
            .then_with(|| group_rank(&chains[a].role_group).cmp(&group_rank(&chains[b].role_group)))
            .then_with(|| chains[a].order_key.total_cmp(&chains[b].order_key))
    });

    // Pre-estimate bone budget so every extremity gets its active tip while staying <= MAX_FINAL_JOINTS (26)!
    let mut emitted_chain = vec![false; chains.len()];
    let mut role_counters: HashMap<String, usize> = HashMap::new();
    let long_ears_mid = chains.len() <= 8;
    let long_tail_mid = chains.len() <= 8;

    for _pass in 0..=chains.len() {
        let mut progressed = false;
        for &ci in &chain_order {
            if emitted_chain[ci] {
                continue;
            }
            let c = &chains[ci];
            let Some(&base_parent_j) = hub_to_joint.get(&c.parent_hub) else {
                continue;
            };
            // Reserve exact minimum joint budget for unemitted chains (3 per ground limb so knees are NEVER stripped!)
            let reserve_for_remaining: usize = chains
                .iter()
                .enumerate()
                .filter(|&(oi, _)| oi != ci && !emitted_chain[oi])
                .map(|(_, oc)| {
                    if !oc.is_leaf && oc.role_group == "spine" {
                        1
                    } else if matches!(oc.role_group.as_str(), "forelimb" | "hindlimb" | "limb") {
                        3
                    } else {
                        2
                    }
                })
                .sum();
            if final_joints.len() >= MAX_FINAL_JOINTS {
                emitted_chain[ci] = true;
                continue;
            }
            emitted_chain[ci] = true;
            progressed = true;

            // Route anterior root chains through synthesized spine if present
            let parent_j = if c.parent_hub == 0
                && matches!(c.role_group.as_str(), "head" | "forelimb")
            {
                synth_spine_joint.unwrap_or(base_parent_j)
            } else {
                base_parent_j
            };
            let parent_branch = final_joints[parent_j].branch_id;
            let parent_pos = final_joints[parent_j].position;

            let br_id = branch_role_group.len();
            branch_parent_branch.push(Some(parent_branch));
            branch_role_group.push(c.role_group.clone());
            branch_tip_pos.push(mnodes[c.end_node].pos);
            branch_geo_len.push(c.polyline_len);
            for &m in &c.mnodes[1..] {
                mnode_to_branch[m] = br_id;
            }

            let pts: Vec<DVec3> = std::iter::once(parent_pos)
                .chain(c.mnodes[1..].iter().map(|&m| mnodes[m].pos))
                .collect();
            let total_len: f64 = pts.windows(2).map(|w| (w[1] - w[0]).length()).sum();
            let count_idx = *role_counters.entry(c.role_group.clone()).or_insert(0);
            *role_counters.get_mut(&c.role_group).unwrap() += 1;

            let start_j_len = final_joints.len();
            let end_j = match c.role_group.as_str() {
                "spine" => {
                    let id = if count_idx == 0 {
                        "spine".into()
                    } else {
                        format!("spine_{count_idx}")
                    };
                    let sp_pos = if sym_frame.has_confident_plane && sym_frame.symmetry_score >= 0.60 {
                        sym_frame.center_near_midline(mnodes[c.end_node].pos, 0.18 * char_diag, 0.92)
                    } else {
                        mnodes[c.end_node].pos
                    };
                    push_organic_joint(
                        &mut final_joints,
                        id,
                        parent_j,
                        sp_pos,
                        "spine",
                        br_id,
                        false,
                        min_bone_len,
                        up,
                    )
                }
                "head" => {
                    let is_thick_leaf_head = c.is_leaf && c.median_radius >= 0.34 * thick_core;
                    let center_mid = |p: DVec3| -> DVec3 {
                        if sym_frame.has_confident_plane && sym_frame.symmetry_score >= 0.60 {
                            sym_frame.center_near_midline(p, 0.14 * char_diag, 0.90)
                        } else {
                            p
                        }
                    };
                    let mut head_center_raw = if c.is_leaf {
                        let head_frac = if is_thick_leaf_head { 0.64 } else { 0.66 };
                        sample_polyline_at_frac(&pts, head_frac)
                    } else {
                        mnodes[c.end_node].pos
                    };
                    // On a thick leaf head with a verified painted anterior face (e.g. face + crest/snout),
                    // seat the head pivot gently toward the face elevation so a dorsal crest cannot pull
                    // the skull pivot above the face.
                    if c.is_leaf {
                        if let Some(fc) = face_cue.as_ref() {
                            if fc.confidence >= 0.70
                                && (fc.centroid - head_center_raw).length() < 0.38 * char_diag
                            {
                                let dy = (fc.centroid - head_center_raw).dot(up);
                                head_center_raw +=
                                    up * (dy * 0.35).clamp(-0.06 * char_diag, 0.06 * char_diag);
                            }
                        }
                    }
                    let head_center = center_mid(head_center_raw);
                    let need_head_joints = if c.is_leaf { 3 } else { 2 };
                    let mut cur_p = parent_j;
                    if (total_len >= 0.14 * char_diag
                        || (head_center - parent_pos).length() >= 2.2 * min_bone_len)
                        && final_joints.len() + need_head_joints + reserve_for_remaining <= MAX_FINAL_JOINTS
                    {
                        let neck_frac = if is_thick_leaf_head { 0.34 } else { 0.40 };
                        let mut neck_p = center_mid(sample_polyline_at_frac(&pts, neck_frac));
                        if (neck_p - parent_pos).length() < min_bone_len
                            || (head_center - neck_p).length() < min_bone_len
                        {
                            neck_p = center_mid(parent_pos.lerp(head_center, 0.48));
                        }
                        if (neck_p - parent_pos).length() >= min_bone_len
                            && (head_center - neck_p).length() >= min_bone_len
                        {
                            cur_p = push_organic_joint(
                                &mut final_joints,
                                "neck".into(),
                                cur_p,
                                neck_p,
                                "neck",
                                br_id,
                                false,
                                min_bone_len,
                                up,
                            );
                        }
                    }
                    let hj = push_organic_joint(
                        &mut final_joints,
                        "head".into(),
                        cur_p,
                        head_center,
                        "head",
                        br_id,
                        false,
                        min_bone_len,
                        up,
                    );
                    if anterior_axis_confidence >= 0.72 {
                        let rf = face_cue
                            .as_ref()
                            .filter(|fc| {
                                fc.confidence >= 0.72
                                    && (fc.centroid - final_joints[hj].position).length() < 0.45 * char_diag
                                    && fc.outward_dir.dot(fwd_anat) > 0.50
                            })
                            .map(|fc| fc.outward_dir)
                            .unwrap_or(fwd_anat);
                        let rf_h = (rf - up * rf.dot(up)).normalize_or(fwd_anat);
                        final_joints[hj].rest_front = Some(rf_h);
                    }
                    if c.is_leaf && final_joints.len() + 1 <= MAX_FINAL_JOINTS {
                        let tip_p = *pts.last().unwrap();
                        if (tip_p - final_joints[hj].position).length() >= min_bone_len {
                            push_organic_joint(
                                &mut final_joints,
                                "head_tip".into(),
                                hj,
                                tip_p,
                                "head_tip",
                                br_id,
                                true,
                                min_bone_len,
                                up,
                            );
                        }
                    }
                    hj
                }
                "ear" => {
                    let base_p = sample_polyline_at_frac(&pts, 0.24);
                    let tip_p = *pts.last().unwrap();
                    let bj = push_organic_joint(
                        &mut final_joints,
                        format!("ear_{count_idx}_base"),
                        parent_j,
                        base_p,
                        "ear_base",
                        br_id,
                        false,
                        min_bone_len,
                        up,
                    );
                    let mut cur_p = bj;
                    if long_ears_mid
                        && total_len >= 0.19 * char_diag
                        && final_joints.len() + 2 + reserve_for_remaining <= MAX_FINAL_JOINTS
                    {
                        let mid_p = sample_polyline_knee_or_mid(&pts);
                        if (mid_p - final_joints[cur_p].position).length() >= min_bone_len
                            && (tip_p - mid_p).length() >= min_bone_len
                        {
                            cur_p = push_organic_joint(
                                &mut final_joints,
                                format!("ear_{count_idx}_mid"),
                                cur_p,
                                mid_p,
                                "ear_mid",
                                br_id,
                                false,
                                min_bone_len,
                                up,
                            );
                        }
                    }
                    if final_joints.len() < MAX_FINAL_JOINTS {
                        push_organic_joint(
                            &mut final_joints,
                            format!("ear_{count_idx}_tip"),
                            cur_p,
                            tip_p,
                            "ear_tip",
                            br_id,
                            true,
                            min_bone_len,
                            up,
                        )
                    } else {
                        cur_p
                    }
                }
                "tail" => {
                    let base_p = sample_polyline_at_frac(&pts, 0.22);
                    let tip_p = *pts.last().unwrap();
                    let bj = push_organic_joint(
                        &mut final_joints,
                        "tail_base".into(),
                        parent_j,
                        base_p,
                        "tail_base",
                        br_id,
                        false,
                        min_bone_len,
                        up,
                    );
                    let mut cur_p = bj;
                    if long_tail_mid
                        && total_len >= 0.16 * char_diag
                        && final_joints.len() + 2 + reserve_for_remaining <= MAX_FINAL_JOINTS
                    {
                        let mid_p = sample_polyline_knee_or_mid(&pts);
                        if (mid_p - final_joints[cur_p].position).length() >= min_bone_len
                            && (tip_p - mid_p).length() >= min_bone_len
                        {
                            cur_p = push_organic_joint(
                                &mut final_joints,
                                "tail_mid".into(),
                                cur_p,
                                mid_p,
                                "tail_mid",
                                br_id,
                                false,
                                min_bone_len,
                                up,
                            );
                        }
                    }
                    if final_joints.len() < MAX_FINAL_JOINTS {
                        push_organic_joint(
                            &mut final_joints,
                            "tail_tip".into(),
                            cur_p,
                            tip_p,
                            "tail_tip",
                            br_id,
                            true,
                            min_bone_len,
                            up,
                        )
                    } else {
                        cur_p
                    }
                }
                "forelimb" | "hindlimb" | "limb" => {
                    let prefix = &c.role_group;
                    // On grounded limbs, center the ankle/foot tip squarely over the lowest contact sole pad
                    // so 2-bone IK holds a flat foot without toe-tip lever offset!
                    let raw_tip_p = *pts.last().unwrap();
                    let mut limb_min_up = f64::INFINITY;
                    for &m in &c.mnodes[1..] {
                        for &pu in &mnodes[m].owned_proxies {
                            limb_min_up = limb_min_up.min(proxy_lowest_up[pu]);
                        }
                    }
                    let mut tip_p = raw_tip_p;
                    if limb_min_up.is_finite()
                        && (limb_min_up - floor_up_stage4c) <= 0.065 * char_height_stage4c
                    {
                        let mut pad_pos = DVec3::ZERO;
                        let mut pad_area = 0.0f64;
                        for &m in &c.mnodes[1..] {
                            for &pu in &mnodes[m].owned_proxies {
                                if proxy_lowest_up[pu] <= limb_min_up + 0.045 * char_height_stage4c {
                                    let aw = proxy_area[pu].max(1e-9);
                                    pad_pos += proxy_pos[pu] * aw;
                                    pad_area += aw;
                                }
                            }
                        }
                        if pad_area > 1e-12 {
                            let pad_c = pad_pos / pad_area;
                            let target_up =
                                limb_min_up + (0.018 * char_height_stage4c).min(0.032 * char_diag);
                            let cand_tip = pad_c + up * (target_up - pad_c.dot(up));
                            if (cand_tip - raw_tip_p).length() <= 0.14 * char_diag {
                                tip_p = cand_tip;
                            } else {
                                tip_p = raw_tip_p.lerp(cand_tip, 0.50);
                            }
                        }
                    }
                    branch_tip_pos[br_id] = tip_p;

                    // Seat the hip/shoulder joint where the limb actually emerges from the parent torso core
                    // so horizontal torso-to-hip chords are never mistaken for the knee bend!
                    let hub_r = mnodes[c.parent_hub].radius.max(0.06 * char_diag);
                    let mut exit_idx: Option<usize> = None;
                    let mut cum_from_parent = 0.0f64;
                    for k in 1..c.mnodes.len().saturating_sub(1) {
                        let m = c.mnodes[k];
                        let prev_p = if k == 1 { parent_pos } else { mnodes[c.mnodes[k - 1]].pos };
                        let p_k = mnodes[m].pos;
                        cum_from_parent += (p_k - prev_p).length();
                        let d_from_parent = (p_k - parent_pos).length();
                        let d_to_tip = (tip_p - p_k).length();
                        let rem_poly = (total_len - cum_from_parent).max(0.0);
                        let emerged = (d_from_parent >= 0.65 * hub_r
                            && mnodes[m].radius <= 0.78 * hub_r)
                            || d_from_parent >= 0.95 * hub_r;
                        if emerged
                            && d_from_parent >= min_bone_len
                            && rem_poly >= 0.48 * total_len
                            && d_to_tip >= 2.2 * min_bone_len
                        {
                            exit_idx = Some(k);
                            break;
                        }
                    }
                    let (upper_p, limb_pts): (DVec3, Vec<DVec3>) = if let Some(k_exit) = exit_idx {
                        // Return proximal inside-torso medial rings before the limb-exit socket
                        // back to `parent_branch` so legs never claim torso/cheek surface vertices!
                        for &m in &c.mnodes[1..k_exit] {
                            mnode_to_branch[m] = parent_branch;
                        }
                        let u_p = mnodes[c.mnodes[k_exit]].pos;
                        let mut lp = Vec::with_capacity(c.mnodes.len() - k_exit + 1);
                        lp.push(u_p);
                        for &m in &c.mnodes[(k_exit + 1)..c.mnodes.len().saturating_sub(1)] {
                            lp.push(mnodes[m].pos);
                        }
                        lp.push(tip_p);
                        (u_p, lp)
                    } else {
                        let exit_frac = if total_len > 1e-6 {
                            (0.75 * hub_r / total_len).clamp(0.18, 0.36)
                        } else {
                            0.22
                        };
                        let u_p = sample_polyline_at_frac(&pts, exit_frac);
                        let mut lp = vec![u_p];
                        let d_cut = (u_p - parent_pos).length();
                        for &p_i in &pts[1..pts.len().saturating_sub(1)] {
                            if (p_i - parent_pos).length() > d_cut {
                                lp.push(p_i);
                            }
                        }
                        lp.push(tip_p);
                        (u_p, lp)
                    };
                    let limb_len: f64 = limb_pts.windows(2).map(|w| (w[1] - w[0]).length()).sum();

                    let uj = push_organic_joint(
                        &mut final_joints,
                        format!("{prefix}_{count_idx}_upper"),
                        parent_j,
                        upper_p,
                        &format!("{prefix}_upper"),
                        br_id,
                        false,
                        min_bone_len,
                        up,
                    );
                    let uj_pos = final_joints[uj].position;
                    let mut cur_p = uj;
                    if total_len >= 0.11 * char_diag
                        && final_joints.len() + 2 + reserve_for_remaining <= MAX_FINAL_JOINTS
                    {
                        let mut knee_p = sample_polyline_knee_or_mid(&limb_pts);
                        let min_seg = (0.28 * limb_len).max(min_bone_len);
                        if (knee_p - uj_pos).length() < min_seg || (tip_p - knee_p).length() < min_seg {
                            let mid_cand = sample_polyline_at_frac(&limb_pts, 0.50);
                            if (mid_cand - uj_pos).length() >= min_bone_len
                                && (tip_p - mid_cand).length() >= min_bone_len
                            {
                                knee_p = mid_cand;
                            } else if (tip_p - uj_pos).length() >= 2.02 * min_bone_len {
                                knee_p = uj_pos.lerp(tip_p, 0.50);
                            }
                        }
                        if (knee_p - uj_pos).length() >= min_bone_len
                            && (tip_p - knee_p).length() >= min_bone_len
                        {
                            cur_p = push_organic_joint(
                                &mut final_joints,
                                format!("{prefix}_{count_idx}_lower"),
                                cur_p,
                                knee_p,
                                &format!("{prefix}_lower"),
                                br_id,
                                false,
                                min_bone_len,
                                up,
                            );
                        }
                    }
                    if final_joints.len() < MAX_FINAL_JOINTS {
                        push_organic_joint(
                            &mut final_joints,
                            format!("{prefix}_{count_idx}_tip"),
                            cur_p,
                            tip_p,
                            &format!("{prefix}_tip"),
                            br_id,
                            true,
                            min_bone_len,
                            up,
                        )
                    } else {
                        cur_p
                    }
                }
                "wing" | "fin" | "branch" => {
                    let prefix = &c.role_group;
                    let base_p = sample_polyline_at_frac(&pts, 0.20);
                    let tip_p = *pts.last().unwrap();
                    let bj = push_organic_joint(
                        &mut final_joints,
                        format!("{prefix}_{count_idx}_base"),
                        parent_j,
                        base_p,
                        &format!("{prefix}_base"),
                        br_id,
                        false,
                        min_bone_len,
                        up,
                    );
                    let mut cur_p = bj;
                    if total_len >= 0.14 * char_diag
                        && final_joints.len() + 2 + reserve_for_remaining <= MAX_FINAL_JOINTS
                    {
                        let mid_p = sample_polyline_knee_or_mid(&pts);
                        if (mid_p - final_joints[cur_p].position).length() >= min_bone_len
                            && (tip_p - mid_p).length() >= min_bone_len
                        {
                            cur_p = push_organic_joint(
                                &mut final_joints,
                                format!("{prefix}_{count_idx}_mid"),
                                cur_p,
                                mid_p,
                                &format!("{prefix}_mid"),
                                br_id,
                                false,
                                min_bone_len,
                                up,
                            );
                        }
                    }
                    if final_joints.len() < MAX_FINAL_JOINTS {
                        push_organic_joint(
                            &mut final_joints,
                            format!("{prefix}_{count_idx}_tip"),
                            cur_p,
                            tip_p,
                            &format!("{prefix}_tip"),
                            br_id,
                            true,
                            min_bone_len,
                            up,
                        )
                    } else {
                        cur_p
                    }
                }
                _ => {
                    let base_p = sample_polyline_at_frac(&pts, 0.25);
                    let tip_p = *pts.last().unwrap();
                    let bj = push_organic_joint(
                        &mut final_joints,
                        format!("attachment_{count_idx}_base"),
                        parent_j,
                        base_p,
                        "attachment_base",
                        br_id,
                        false,
                        min_bone_len,
                        up,
                    );
                    if final_joints.len() < MAX_FINAL_JOINTS {
                        push_organic_joint(
                            &mut final_joints,
                            format!("attachment_{count_idx}_tip"),
                            bj,
                            tip_p,
                            "attachment_tip",
                            br_id,
                            true,
                            min_bone_len,
                            up,
                        )
                    } else {
                        bj
                    }
                }
            };

            // Stamp branch-level role confidence, topology role & uncertainty metadata on emitted joints
            for fj in &mut final_joints[start_j_len..] {
                fj.role_confidence = c.role_confidence;
                fj.topology_role = c.topology_role.clone();
                fj.uncertainty_reason = c.uncertainty_reason.clone();
                fj.candidate_roles = c.candidate_roles.clone();
            }

            if !c.is_leaf {
                hub_to_joint.insert(c.end_node, end_j);
            }
        }
        if !progressed {
            break;
        }
    }

    let n_joints = final_joints.len();
    if n_joints < 4 {
        return Ok(abstained(
            source_digest.as_deref(),
            "insufficient_limb_topology",
            json!({ "joint_count": n_joints }),
        ));
    }

    // Apply validated user `role_overrides` BEFORE Stage 5 skinning so overriding a branch to `head`
    // also activates face/core stiffness preservation while keeping joint IDs 100% deterministic!
    let (applied_role_overrides, ignored_role_overrides) =
        apply_role_overrides(&mut final_joints, &mut branch_role_group, &role_overrides);
    let has_head_branch_final = branch_role_group.iter().any(|g| g == "head");

    // --- Stage 5: Topology-Aware Smooth Geodesic Skin Weights (Zero Cross-Limb Leak!) ---
    let n_branches = branch_role_group.len();
    let mut joint_children: Vec<Vec<usize>> = vec![Vec::new(); n_joints];
    for j in 1..n_joints {
        if let Some(p) = final_joints[j].parent_idx {
            joint_children[p].push(j);
        }
    }

    // Build deformation bone segments (`deform_joint` = parent along shaft, blending into `child_joint` near joint!)
    let mut segments: Vec<BoneSegment> = Vec::with_capacity(n_joints);
    for j in 1..n_joints {
        let p = final_joints[j].parent_idx.unwrap();
        let a = final_joints[p].position;
        let b = final_joints[j].position;
        let br_p = final_joints[p].branch_id;
        let br_j = final_joints[j].branch_id;
        let is_collar = br_p != br_j;
        let is_term = joint_children[j].is_empty();
        segments.push(BoneSegment {
            deform_joint: p,
            child_joint: j,
            a,
            b,
            branch_id: br_j,
            is_terminal_segment: is_term,
            is_collar_segment: is_collar,
        });
    }

    // Identify ALL axial core + head branches (`root`, every `spine*`, and `head_br`) so the
    // harmonic cervical transition flows seamlessly across multi-hub torsos (`root <-> spine <-> spine_1`)
    // without creating a hard cliff at a sibling `spine_1` seam, while strictly forbidding limb leaks!
    let head_joint_opt: Option<usize> = if has_head_branch_final {
        final_joints.iter().position(|fj| fj.role == "head")
    } else {
        None
    };
    let head_br_opt: Option<usize> = head_joint_opt.map(|hj| final_joints[hj].branch_id);
    let neck_joint_opt: Option<usize> = head_br_opt.and_then(|hbr| {
        final_joints
            .iter()
            .position(|fj| fj.branch_id == hbr && fj.role == "neck")
    });
    let mut is_axial_chain_branch = vec![false; n_branches];
    if let Some(hbr) = head_br_opt {
        for br in 0..n_branches {
            if br == 0 || br == hbr || branch_role_group[br] == "spine" {
                is_axial_chain_branch[br] = true;
            }
        }
        let mut cur_b = Some(hbr);
        while let Some(ab) = cur_b {
            is_axial_chain_branch[ab] = true;
            cur_b = branch_parent_branch[ab];
        }
    }
    let mut axial_cerv_mask = 0u64;
    for (j, fj) in final_joints.iter().enumerate() {
        if is_axial_chain_branch[fj.branch_id]
            && matches!(fj.role.as_str(), "root" | "spine" | "neck" | "head")
        {
            axial_cerv_mask |= 1u64 << j;
        }
    }

    // Precompute kinematic family bitmask per branch (`u64` supports up to 64 joints; we have <= 26!)
    // Allows: all bones in `br` + all ancestor bones of `br` + proximal entry bone of direct child branches,
    // plus axial cervical bones (`spine`/`neck`/`head`) on axial-core ancestors of `head_br`!
    // STRICTLY FORBIDS sibling limb/ear leakage (mathematically 0.0000 cross-limb leak!).
    let mut allowed_mask: Vec<u64> = vec![0u64; n_branches];
    for br in 0..n_branches {
        let mut mask = 0u64;
        // Self + ancestors
        let mut cur_b = Some(br);
        while let Some(ab) = cur_b {
            for (j, fj) in final_joints.iter().enumerate() {
                if fj.branch_id == ab {
                    mask |= 1u64 << j;
                }
            }
            cur_b = branch_parent_branch[ab];
        }
        // Proximal entry joint of direct child branches (allows smooth shoulder/hip/ear-base collar on torso/head!)
        // On axial core branches (`root` / `spine*` / lower `head_br` chest), also allow proximal entry joints
        // of torso-mounted limbs so armpit/groin/chest collars feather 360 deg without hitting an internal
        // `root <-> spine <-> head_br` Voronoi wall (strictly NEVER permitted on any limb branch -> 0.0 leak!
        // And Stage 5a-2 fades lower-limb weights cleanly to 0 before reaching the neck/skull/face!).
        let br_is_axial_hub = br == 0 || branch_role_group[br] == "spine" || head_br_opt == Some(br);
        for (j, fj) in final_joints.iter().enumerate() {
            let p_br = branch_parent_branch[fj.branch_id];
            let is_direct_entry = fj
                .parent_idx
                .is_some_and(|p| Some(final_joints[p].branch_id) == p_br);
            if !is_direct_entry {
                continue;
            }
            let p_is_torso_core = p_br.is_some_and(|pb| pb == 0 || branch_role_group[pb] == "spine");
            let child_is_torso_limb = matches!(
                branch_role_group[fj.branch_id].as_str(),
                "forelimb" | "hindlimb" | "limb" | "wing" | "fin" | "tail"
            );
            if p_br == Some(br) || (br_is_axial_hub && p_is_torso_core && child_is_torso_limb) {
                mask |= 1u64 << j;
            }
        }
        if is_axial_chain_branch[br] {
            mask |= axial_cerv_mask;
        }
        allowed_mask[br] = mask;
    }

    // Order-independent intrinsic geodesic Voronoi refinement between non-core appendage branches!
    // Eliminates greedy Stage 3 branch-discovery-order theft across narrow crotches or tightly
    // spaced multi-leg flanks while strictly respecting surface components (bridge-free edges).
    let mut proxy_branch = vec![0usize; n_proxy];
    for u in 0..n_proxy {
        let m_id = owner_mnode[u].unwrap_or(0);
        proxy_branch[u] = mnode_to_branch[m_id];
    }
    // Return any torso/skull-side proxies that sit strictly behind/off an appendage's exit socket (`entry_p`)
    // back to their parent torso/head branch so limbs never steal cheek/chest skin and crown ears/antennae
    // never steal temple/forehead skin!
    for br in 1..n_branches {
        if !matches!(
            branch_role_group[br].as_str(),
            "forelimb" | "hindlimb" | "limb" | "ear" | "attachment"
        ) {
            continue;
        }
        let Some(pbr) = branch_parent_branch[br] else {
            continue;
        };
        let Some(upper_j) = final_joints
            .iter()
            .position(|fj| fj.branch_id == br && fj.parent_idx.is_some_and(|p| final_joints[p].branch_id == pbr))
        else {
            continue;
        };
        let upper_p = final_joints[upper_j].position;
        let child_p = joint_children[upper_j]
            .first()
            .map(|&cj| final_joints[cj].position)
            .unwrap_or(branch_tip_pos[br]);
        let limb_out = (child_p - upper_p).normalize_or_zero();
        if limb_out.length_squared() < 0.25 {
            continue;
        }
        // Estimate typical appendage cross-section radius from proxies close to the distal shaft
        let mut limb_r_samples: Vec<f64> = Vec::new();
        for u in 0..n_proxy {
            if proxy_branch[u] == br {
                let (_, d_lo) = closest_point_on_segment(proxy_pos[u], child_p, branch_tip_pos[br]);
                if d_lo <= 0.14 * char_diag {
                    limb_r_samples.push(d_lo);
                }
            }
        }
        limb_r_samples.sort_by(f64::total_cmp);
        let limb_r = if limb_r_samples.is_empty() {
            0.045 * char_diag
        } else {
            limb_r_samples[limb_r_samples.len() / 2].clamp(0.025 * char_diag, 0.10 * char_diag)
        };
        let off_shaft_lim = (2.15 * limb_r).max(0.075 * char_diag);
        let is_head_crown_child = head_br_opt == Some(pbr);
        for u in 0..n_proxy {
            if proxy_branch[u] != br {
                continue;
            }
            let dp = proxy_pos[u] - upper_p;
            let proj_out = dp.dot(limb_out);
            let (_, d_upper_seg) = closest_point_on_segment(proxy_pos[u], upper_p, child_p);
            let (_, d_lower_seg) = closest_point_on_segment(proxy_pos[u], child_p, branch_tip_pos[br]);
            let d_shaft = d_upper_seg.min(d_lower_seg);
            let d_upper = dp.length();
            let above_downward_socket =
                !is_head_crown_child && limb_out.dot(up) < -0.15 && dp.dot(up) > 0.015 * char_diag;
            let below_upward_crown =
                is_head_crown_child && limb_out.dot(up) > 0.25 && dp.dot(up) < -0.02 * char_diag;
            // Any proxy strictly on the proximal (torso/skull) side of the exit plane at `upper_p`,
            // or sitting far off the actual appendage shaft on the torso/skull wall, belongs to the
            // parent branch (which still blends smoothly into `upper_j` via `child_collar_segs`)!
            if (proj_out < -0.012 * char_diag && d_upper < d_lower_seg)
                || (above_downward_socket && d_upper < d_lower_seg)
                || (below_upward_crown && d_upper < d_lower_seg)
                || (d_shaft > off_shaft_lim && d_upper <= d_lower_seg)
            {
                proxy_branch[u] = pbr;
            }
        }
    }
    // Never allow a limb or ear/antenna branch to claim a verified anterior painted face proxy on a headed mesh
    if let (Some(hj), Some(hbr)) = (head_joint_opt, head_br_opt) {
        let hj_pos = final_joints[hj].position;
        let hj_fwd = final_joints[hj].rest_front.unwrap_or(fwd_anat);
        if let Some(fc) = face_cue.as_ref().filter(|fc| {
            fc.confidence >= 0.60
                && (fc.centroid - hj_pos).length() <= 0.44 * char_diag
                && fc.outward_dir.dot(hj_fwd) >= 0.42
        }) {
            let fc_r_max = (fc.radius * 1.40).min(0.26 * char_diag);
            for &wv in &fc.face_verts {
                if wv < n_weld
                    && is_struct_vert[wv]
                    && (weld_pos[wv] - fc.centroid).length() <= fc_r_max
                    && (weld_pos[wv] - hj_pos).length() <= 0.36 * char_diag
                {
                    let pu = proxy_of_weld[wv];
                    if !is_axial_chain_branch[proxy_branch[pu]] {
                        proxy_branch[pu] = hbr;
                    }
                }
            }
        }
    }
    {
        let is_core_b = |b: usize| -> bool {
            b == 0 || matches!(branch_role_group[b].as_str(), "spine" | "head" | "neck")
        };
        let limb_branches: Vec<usize> = (0..n_branches).filter(|&b| !is_core_b(b)).collect();
        if limb_branches.len() >= 2 {
            let mut branch_shaft_segs: Vec<Vec<(DVec3, DVec3)>> = vec![Vec::new(); n_branches];
            for seg in &segments {
                if !seg.is_collar_segment {
                    branch_shaft_segs[seg.branch_id].push((seg.a, seg.b));
                }
            }
            for &b in &limb_branches {
                if branch_shaft_segs[b].is_empty() {
                    for seg in &segments {
                        if seg.branch_id == b {
                            branch_shaft_segs[b].push((seg.a, seg.b));
                        }
                    }
                }
            }
            let dist_to_branch = |p: DVec3, b: usize| -> f64 {
                let mut bd = f64::INFINITY;
                for &(a, bb) in &branch_shaft_segs[b] {
                    let (_, d) = closest_point_on_segment(p, a, bb);
                    if d < bd {
                        bd = d;
                    }
                }
                bd
            };
            let mut voronoi_seeds: Vec<usize> = Vec::new();
            let mut seed_branch: HashMap<usize, usize> = HashMap::new();
            let mut branch_has_seed = vec![false; n_branches];
            for u in 0..n_proxy {
                let cb = proxy_branch[u];
                if is_core_b(cb) {
                    continue;
                }
                let d_own = dist_to_branch(proxy_pos[u], cb);
                if !d_own.is_finite() {
                    continue;
                }
                let mut d_other = f64::INFINITY;
                for &ob in &limb_branches {
                    if ob != cb {
                        d_other = d_other.min(dist_to_branch(proxy_pos[u], ob));
                    }
                }
                if d_own <= 0.78 * d_other {
                    voronoi_seeds.push(u);
                    seed_branch.insert(u, cb);
                    branch_has_seed[cb] = true;
                }
            }
            // Guarantee every appendage branch has at least its tip-closest owned proxy as a seed
            for &b in &limb_branches {
                if !branch_has_seed[b] {
                    let tip_p = branch_tip_pos[b];
                    if let Some(best_u) = (0..n_proxy)
                        .filter(|&u| proxy_branch[u] == b)
                        .min_by(|&a, &c| {
                            (proxy_pos[a] - tip_p)
                                .length_squared()
                                .total_cmp(&(proxy_pos[c] - tip_p).length_squared())
                        })
                    {
                        voronoi_seeds.push(best_u);
                        seed_branch.insert(best_u, b);
                    }
                }
            }
            if !voronoi_seeds.is_empty() {
                // Build bridge-free adjacency strictly inside non-core appendage proxies so geodesic
                // Voronoi partitions adjacent limbs along the real surface crease without crossing
                // torso hubs or inter-component bridges!
                let mut limb_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_proxy];
                for u in 0..n_proxy {
                    if is_core_b(proxy_branch[u]) {
                        continue;
                    }
                    for &(nb, w) in &proxy_adj[u] {
                        if is_core_b(proxy_branch[nb]) {
                            continue;
                        }
                        if p_is_bridge.contains_key(&(u.min(nb), u.max(nb))) {
                            continue;
                        }
                        limb_adj[u].push((nb, w));
                    }
                }
                let (_, _, v_src) = multi_source_dijkstra(&limb_adj, &voronoi_seeds, f64::INFINITY);
                for u in 0..n_proxy {
                    if is_core_b(proxy_branch[u]) {
                        continue;
                    }
                    if let Some(su) = v_src[u] {
                        if let Some(&nb) = seed_branch.get(&su) {
                            if !is_core_b(nb) {
                                proxy_branch[u] = nb;
                            }
                        }
                    }
                }
            }
        }
    }

    // Map every structural welded vertex to its branch_id, then refine appendage socket boundaries
    // directly at vertex resolution (eliminating coarse proxy-cluster left/right jitter around shoulders & ears!)
    let mut branch_of_weld = vec![0usize; n_weld];
    for &wv in &struct_verts {
        let pu = proxy_of_weld[wv];
        branch_of_weld[wv] = proxy_branch[pu];
    }
    for br in 1..n_branches {
        if !matches!(
            branch_role_group[br].as_str(),
            "forelimb" | "hindlimb" | "limb" | "ear" | "attachment"
        ) {
            continue;
        }
        let Some(pbr) = branch_parent_branch[br] else {
            continue;
        };
        let Some(upper_j) = final_joints
            .iter()
            .position(|fj| fj.branch_id == br && fj.parent_idx.is_some_and(|p| final_joints[p].branch_id == pbr))
        else {
            continue;
        };
        let upper_p = final_joints[upper_j].position;
        let child_p = joint_children[upper_j]
            .first()
            .map(|&cj| final_joints[cj].position)
            .unwrap_or(branch_tip_pos[br]);
        let limb_out = (child_p - upper_p).normalize_or_zero();
        if limb_out.length_squared() < 0.25 {
            continue;
        }
        let is_head_crown_child = head_br_opt == Some(pbr);
        for &wv in &struct_verts {
            if branch_of_weld[wv] != br {
                continue;
            }
            let dp = weld_pos[wv] - upper_p;
            let proj_out = dp.dot(limb_out);
            let (_, d_lower_seg) = closest_point_on_segment(weld_pos[wv], child_p, branch_tip_pos[br]);
            let d_upper = dp.length();
            let above_downward_socket =
                !is_head_crown_child && limb_out.dot(up) < -0.15 && dp.dot(up) > 0.015 * char_diag;
            let below_upward_crown =
                is_head_crown_child && limb_out.dot(up) > 0.25 && dp.dot(up) < -0.015 * char_diag;
            if (proj_out < -0.010 * char_diag && d_upper < d_lower_seg)
                || (above_downward_socket && d_upper < d_lower_seg)
                || (below_upward_crown && d_upper < d_lower_seg)
            {
                branch_of_weld[wv] = pbr;
            }
        }
    }

    // Seed smooth initial weights W0[wv][j] strictly respecting branch topology!
    // Also build per-vertex `vert_allowed_mask[wv]` so hub vertices (torso/spine/head) allow ONLY
    // their own hub ancestors PLUS their single closest child socket (never leaking left-leg weight
    // across the groin onto the right inner thigh!).
    let mut w_seed = vec![0.0f64; n_weld * n_joints];
    let mut alpha = vec![0.25f64; n_weld];
    let mut vert_allowed_mask = vec![0u64; n_weld];

    // Precompute ancestor-only mask per branch (excludes child sockets)
    let mut ancestor_only_mask = vec![0u64; n_branches];
    for br in 0..n_branches {
        let mut mask = 0u64;
        let mut cur_b = Some(br);
        while let Some(ab) = cur_b {
            for (j, fj) in final_joints.iter().enumerate() {
                if fj.branch_id == ab {
                    mask |= 1u64 << j;
                }
            }
            cur_b = branch_parent_branch[ab];
        }
        ancestor_only_mask[br] = mask;
    }

    // Scale fairing radius gently with torso thickness (`0.36 * thick_core`, capped at `0.105 * diag`)
    // so thick quadruped shoulders/hips feather smoothly across armpits & groins without folding
    // during 50-deg limb taps or washing down into knees, while Stage 5a-2 (Harmonic Cervical Potential)
    // and Stage 5a-3 (Grounded Foot-Sole Anchoring) run AFTER `fair_skin` to keep painted faces and soles rigid!
    let fair_r = if has_head_branch_final {
        (0.068 * char_diag)
            .max(0.36 * thick_core)
            .min(0.105 * char_diag)
    } else {
        (0.074 * char_diag)
            .max(0.48 * thick_core)
            .min(0.115 * char_diag)
    };

    // Pre-mark verified painted anterior face vertices on headed continuous meshes so `fair_skin`
    // smoothly tapers adjacent ear/antenna/shoulder collar weights to 0 BEFORE reaching the face!
    let mut face_guard = vec![false; n_weld];
    if let Some(hj) = head_joint_opt {
        let hj_pos = final_joints[hj].position;
        let hj_fwd = final_joints[hj].rest_front.unwrap_or(fwd_anat);
        if let Some(fc) = face_cue.as_ref().filter(|fc| {
            fc.confidence >= 0.60
                && (fc.centroid - hj_pos).length() <= 0.44 * char_diag
                && fc.outward_dir.dot(hj_fwd) >= 0.42
        }) {
            let fc_r_max = (fc.radius * 1.40).min(0.26 * char_diag);
            for &wv in &fc.face_verts {
                if wv < n_weld
                    && is_struct_vert[wv]
                    && is_axial_chain_branch[branch_of_weld[wv]]
                    && (weld_pos[wv] - fc.centroid).length() <= fc_r_max
                    && (weld_pos[wv] - hj_pos).length() <= 0.36 * char_diag
                {
                    face_guard[wv] = true;
                }
            }
        }
    }

    let floor_up_s5 = g_min.dot(up);
    let char_height_s5 = (g_max.dot(up) - floor_up_s5).max(1e-6);
    let mut branch_min_up = vec![f64::INFINITY; n_branches];
    for &wv in &struct_verts {
        let br = branch_of_weld[wv];
        let u_val = weld_pos[wv].dot(up);
        if u_val < branch_min_up[br] {
            branch_min_up[br] = u_val;
        }
    }
    let branch_is_grounded: Vec<bool> = (0..n_branches)
        .map(|br| {
            br > 0
                && matches!(branch_role_group[br].as_str(), "forelimb" | "hindlimb" | "limb")
                && branch_min_up[br].is_finite()
                && (branch_min_up[br] - floor_up_s5) <= 0.065 * char_height_s5
        })
        .collect();

    // Non-axial child collar segments per hub branch (limbs, ears, tails, wings, fins).
    // Axial core branches (`root`, `spine*`, lower `head_br` chest) share torso-mounted limb collars
    // so front-shoulder armpit/chest blends never hit an internal `spine <-> head_br` branch cutoff!
    let mut child_collar_segs: Vec<Vec<usize>> = vec![Vec::new(); n_branches];
    for (si, seg) in segments.iter().enumerate() {
        if seg.is_collar_segment && !is_axial_chain_branch[seg.branch_id] {
            if let Some(pbr) = branch_parent_branch[seg.branch_id] {
                let p_is_torso_core = pbr == 0 || branch_role_group[pbr] == "spine";
                let child_is_torso_limb = matches!(
                    branch_role_group[seg.branch_id].as_str(),
                    "forelimb" | "hindlimb" | "limb" | "wing" | "fin" | "tail"
                );
                if p_is_torso_core && child_is_torso_limb {
                    for tbr in 0..n_branches {
                        if tbr == 0 || branch_role_group[tbr] == "spine" || head_br_opt == Some(tbr) {
                            child_collar_segs[tbr].push(si);
                        }
                    }
                } else {
                    child_collar_segs[pbr].push(si);
                }
            }
        }
    }

    for &wv in &struct_verts {
        let p = weld_pos[wv];
        let br = branch_of_weld[wv];
        let mut v_mask = ancestor_only_mask[br];
        if is_axial_chain_branch[br] {
            v_mask |= axial_cerv_mask;
        }

        // Core / Face Preservation on headless continuous skins (e.g. painted anterior face on central mantle
        // core when head is integrated into the torso, preventing wing/fin strokes from distorting facial features):
        let pu = proxy_of_weld[wv];
        let is_core_branch = br == 0 || branch_role_group[br] == "spine";
        let is_painted_face_core = is_core_branch
            && !has_head_branch_final
            && used_vertex_colors
            && weld_color_sal[wv] >= color_sal_thresh
            && effective_face_centroid.is_some_and(|cc| (p - cc).length() <= 0.24 * char_diag);
        let is_integrated_thick_midline = is_core_branch
            && !has_head_branch_final
            && thick[pu] >= 0.72 * max_thick
            && ((p - root_pos).dot(side_axis)).abs() <= 0.36 * (0.5 * thick_core);
        let protect_core_face = is_painted_face_core || is_integrated_thick_midline;

        // Allow only the single closest non-axial child appendage collar joint on hub surfaces
        // (smooth shoulder/hip/ear sockets with zero sibling-limb bleed across groins or flanks!)
        if !protect_core_face && !face_guard[wv] && !child_collar_segs[br].is_empty() {
            let mut d1 = f64::INFINITY;
            let mut d2 = f64::INFINITY;
            let mut si1 = None;
            for &csi in &child_collar_segs[br] {
                let seg = &segments[csi];
                let (_, d) = closest_point_on_segment(p, seg.a, seg.b);
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                    si1 = Some(csi);
                } else if d < d2 {
                    d2 = d;
                }
            }
            if let Some(csi) = si1 {
                if d1 <= 0.85 * d2 && d1 <= (0.16 * char_diag).max(1.55 * fair_r) {
                    v_mask |= 1u64 << segments[csi].child_joint;
                }
            }
        }

        let mut best_seg: Option<(usize, f64, f64)> = None; // (seg_idx, t, dist)
        for (si, seg) in segments.iter().enumerate() {
            let allow_child_collar = (!protect_core_face && !face_guard[wv])
                || matches!(branch_role_group[seg.branch_id].as_str(), "head" | "spine");
            let p_is_torso_core = branch_parent_branch[seg.branch_id]
                .is_some_and(|pb| pb == 0 || branch_role_group[pb] == "spine");
            let seg_ok = seg.branch_id == br
                || (allow_child_collar
                    && is_core_branch
                    && seg.is_collar_segment
                    && p_is_torso_core)
                || (allow_child_collar
                    && branch_role_group[br] == "head"
                    && seg.is_collar_segment
                    && branch_parent_branch[seg.branch_id] == Some(br));
            if !seg_ok {
                continue;
            }
            let (t, d) = closest_point_on_segment(p, seg.a, seg.b);
            if best_seg.is_none_or(|(_, _, bd)| d < bd) {
                best_seg = Some((si, t, d));
            }
        }

        let row = &mut w_seed[(wv * n_joints)..((wv + 1) * n_joints)];
        if protect_core_face {
            let mut best_j = 0usize;
            let mut best_d = f64::INFINITY;
            for (j, fj) in final_joints.iter().enumerate() {
                if (v_mask & (1u64 << j)) != 0 {
                    let d = (p - fj.position).length();
                    if d < best_d {
                        best_d = d;
                        best_j = j;
                    }
                }
            }
            row[best_j] = 1.0;
            alpha[wv] = 0.65;
            vert_allowed_mask[wv] = v_mask & allowed_mask[br];
            continue;
        }
        if let Some((si, t, _)) = best_seg {
            let seg = &segments[si];
            v_mask |= (1u64 << seg.deform_joint) | (1u64 << seg.child_joint);
            let child_role = final_joints[seg.child_joint].role.as_str();
            let same_branch_parent = final_joints[seg.deform_joint]
                .parent_idx
                .filter(|&pj| final_joints[pj].branch_id == br);
            if child_role == "head" {
                let s = soft_linear(t / 0.56);
                row[seg.deform_joint] += 1.0 - s;
                row[seg.child_joint] += s;
                alpha[wv] = if t < 0.50 { 0.06 } else { 0.36 };
            } else if child_role == "neck" {
                let s = soft_linear((t - 0.12) / 0.76);
                row[seg.deform_joint] += 1.0 - s;
                row[seg.child_joint] += s;
                alpha[wv] = 0.06;
            } else if child_role == "spine" {
                let s = soft_linear((t - 0.20) / 0.60);
                row[seg.deform_joint] += 1.0 - s;
                row[seg.child_joint] += s;
                alpha[wv] = if (0.15..=0.85).contains(&t) { 0.06 } else { 0.24 };
            } else if seg.is_collar_segment {
                let s = soft_linear((t - 0.38) / 0.52);
                row[seg.deform_joint] += 1.0 - s;
                row[seg.child_joint] += s;
                alpha[wv] = if (0.25..=0.92).contains(&t) { 0.10 } else { 0.24 };
            } else if seg.is_terminal_segment {
                if final_joints[seg.deform_joint].role == "head" {
                    row[seg.deform_joint] += 1.0;
                    alpha[wv] = 0.35;
                } else if branch_is_grounded[br] {
                    // Grounded limb lower/foot segment: solid `w[tip] = 1.0` across the entire
                    // heel-to-toe sole pad, smooth ankle bend above the sole (`t in [0.42, 0.70]`),
                    // and symmetric 50/50 knee blend matching the upper thigh segment!
                    let foot_elev = (p.dot(up) - branch_min_up[br]) / char_height_s5;
                    let w_tip = if foot_elev <= 0.048 {
                        1.0
                    } else {
                        soft_linear((t - 0.42) / 0.28)
                    };
                    let rem = (1.0 - w_tip).max(0.0);
                    if let Some(pj) = same_branch_parent {
                        let w_upper = rem * 0.50 * (1.0 - soft_linear(t / 0.26));
                        let w_lower = (rem - w_upper).max(0.0);
                        row[pj] += w_upper;
                        row[seg.deform_joint] += w_lower;
                        row[seg.child_joint] += w_tip;
                    } else {
                        row[seg.deform_joint] += rem;
                        row[seg.child_joint] += w_tip;
                    }
                    alpha[wv] = if w_tip >= 0.99 {
                        0.72
                    } else if t < 0.26 || t > 0.38 {
                        0.06
                    } else {
                        0.24
                    };
                } else {
                    let s = soft_linear((t - 0.68) / 0.32);
                    let rem = (1.0 - s).max(0.0);
                    if let Some(pj) = same_branch_parent {
                        let w_upper = rem * 0.50 * (1.0 - soft_linear(t / 0.24));
                        let w_lower = (rem - w_upper).max(0.0);
                        row[pj] += w_upper;
                        row[seg.deform_joint] += w_lower;
                        row[seg.child_joint] += s;
                    } else {
                        row[seg.deform_joint] += rem;
                        row[seg.child_joint] += s;
                    }
                    alpha[wv] = if t < 0.24 || t > 0.64 { 0.08 } else { 0.32 };
                }
            } else {
                // Interior shaft (`upper -> lower`): symmetric 50/50 knee blend over distal 36% of shaft
                let s = 0.50 * soft_linear((t - 0.64) / 0.36);
                row[seg.deform_joint] += 1.0 - s;
                row[seg.child_joint] += s;
                alpha[wv] = if t < 0.24 || t > 0.60 { 0.06 } else { 0.28 };
            }
        } else {
            let mut best_j = 0usize;
            let mut best_d = f64::INFINITY;
            for (j, fj) in final_joints.iter().enumerate() {
                if (v_mask & (1u64 << j)) != 0 {
                    let d = (p - fj.position).length();
                    if d < best_d {
                        best_d = d;
                        best_j = j;
                    }
                }
            }
            row[best_j] = 1.0;
            alpha[wv] = 0.25;
        }
        vert_allowed_mask[wv] = v_mask & allowed_mask[br];
    }

    // Screened harmonic Laplacian diffusion on welded structural mesh graph (28 Gauss-Seidel passes!)
    let mut w_cur = w_seed.clone();
    let mut acc = vec![0.0f64; n_joints];
    let min_edge_w = (1e-4 * char_diag).max(1e-6);
    for _pass in 0..28 {
        for &u in &struct_verts {
            let mask = vert_allowed_mask[u];
            let a_u = alpha[u];
            let seed_off = u * n_joints;
            for j in 0..n_joints {
                acc[j] = a_u * w_seed[seed_off + j];
            }
            let mut w_sum = a_u;
            for &(nb, d_edge) in &weld_adj[u] {
                if !is_struct_vert[nb] {
                    continue;
                }
                let ew = 1.0 / d_edge.max(min_edge_w);
                w_sum += ew;
                let nb_off = nb * n_joints;
                for j in 0..n_joints {
                    acc[j] += ew * w_cur[nb_off + j];
                }
            }
            let mut row_tot = 0.0f64;
            for j in 0..n_joints {
                if (mask & (1u64 << j)) != 0 {
                    let val = (acc[j] / w_sum).max(0.0);
                    w_cur[seed_off + j] = val;
                    row_tot += val;
                } else {
                    w_cur[seed_off + j] = 0.0;
                }
            }
            if row_tot > 1e-12 {
                let inv_t = 1.0 / row_tot;
                for j in 0..n_joints {
                    w_cur[seed_off + j] *= inv_t;
                }
            }
        }
    }

    let parents: Vec<_> = final_joints.iter().map(|j| j.parent_idx.unwrap_or(0)).collect();
    fair_skin(
        &struct_verts, &weld_pos, &weld_area, &weld_adj,
        &vert_allowed_mask, &parents, fair_r, &mut w_cur,
    );

    // --- Stage 5a-2: Harmonic Cervical Potential (Rigid Painted Front + Smooth Neck-to-Chest Grade) ---
    // Solves discrete Laplace's equation `Delta phi = 0` on the axial torso/neck/head surface between
    // the rigid skull/painted-face boundary (`phi = 1.0`) and the limb-socket / torso boundary (`phi = 0.0`),
    // then couples `(trunk, neck, head)` via the C^infty quadratic Bernstein basis `((1-phi)^2, 2*phi*(1-phi), phi^2)`
    // orthogonally to pre-faired limb/ear collar weights. Guarantees 100% rigid painted faces, zero Voronoi
    // face seams, minimum Dirichlet strain on thick necks/domes, and strictly 0.0 cross-limb leak!
    let mut head_face_info: Option<Value> = None;
    if let (Some(head_j), Some(head_br)) = (head_joint_opt, head_br_opt) {
        let head_j_pos = final_joints[head_j].position;
        let head_fwd = final_joints[head_j].rest_front.unwrap_or(fwd_anat);
        let neck_parent_j = neck_joint_opt
            .and_then(|nj| final_joints[nj].parent_idx)
            .or(final_joints[head_j].parent_idx)
            .unwrap_or(0);
        let neck_parent_pos = final_joints[neck_parent_j].position;
        let cerv_axis = (head_j_pos - neck_parent_pos).normalize_or(head_fwd);

        let mut is_axial_v = vec![false; n_weld];
        let mut is_head_child_v = vec![false; n_weld];
        let mut is_limb_v = vec![false; n_weld];
        for &wv in &struct_verts {
            let br = branch_of_weld[wv];
            if is_axial_chain_branch[br] {
                is_axial_v[wv] = true;
            } else if branch_parent_branch[br] == Some(head_br) {
                is_head_child_v[wv] = true;
            } else {
                is_limb_v[wv] = true;
            }
        }

        // Surface adjacency excluding ear/antenna child branches so cervical geodesics stay on head+torso
        let mut cerv_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_weld];
        let mut limb_seeds: Vec<usize> = Vec::new();
        for &u in &struct_verts {
            if is_head_child_v[u] {
                continue;
            }
            let mut touches_axial = false;
            for &(nb, d) in &weld_adj[u] {
                if !is_struct_vert[nb] || is_head_child_v[nb] {
                    continue;
                }
                cerv_adj[u].push((nb, d));
                if is_axial_v[nb] {
                    touches_axial = true;
                }
            }
            if is_limb_v[u] && touches_axial {
                limb_seeds.push(u);
            }
        }
        let d_limb = if limb_seeds.is_empty() {
            vec![f64::INFINITY; n_weld]
        } else {
            multi_source_dijkstra(&cerv_adj, &limb_seeds, 0.32 * char_diag).0
        };

        let head_face_cue = face_cue.as_ref().filter(|fc| {
            fc.confidence >= 0.60
                && (fc.centroid - head_j_pos).length() <= 0.44 * char_diag
                && fc.outward_dir.dot(head_fwd) >= 0.42
        });

        let mut is_head_rigid = vec![false; n_weld];
        let mut in_painted_face = vec![false; n_weld];
        let mut painted_face_verts: Vec<usize> = Vec::new();
        if let Some(fc) = head_face_cue {
            let fc_r_max = (fc.radius * 1.40).min(0.26 * char_diag);
            // Only fill a tight anterior nose-bridge between small disjoint eye patches; do NOT
            // wrap a giant full-radius 3D sphere back across the lateral cheeks/jaw!
            let fc_bridge_r = (fc.radius * 0.58).clamp(0.035 * char_diag, 0.11 * char_diag);
            for &wv in &fc.face_verts {
                if wv < n_weld
                    && is_axial_v[wv]
                    && (weld_pos[wv] - fc.centroid).length() <= fc_r_max
                    && (weld_pos[wv] - head_j_pos).length() <= 0.36 * char_diag
                    && d_limb[wv] >= 0.020 * char_diag
                {
                    is_head_rigid[wv] = true;
                    in_painted_face[wv] = true;
                    painted_face_verts.push(wv);
                }
            }
            // Keep the anterior nose/brow bridge strictly between eye patches rigid,
            // without dilating outward past the painted face border so cheek/neck flex span stays maximal!
            for &wv in &struct_verts {
                if is_axial_v[wv]
                    && !is_head_rigid[wv]
                    && d_limb[wv] >= 0.030 * char_diag
                    && (weld_pos[wv] - fc.centroid).length() <= fc_bridge_r
                    && (weld_pos[wv] - fc.centroid).dot(head_fwd) >= -0.025 * char_diag
                {
                    is_head_rigid[wv] = true;
                    in_painted_face[wv] = true;
                }
            }
        }

        // Distal skull dome / snout / crown & ear-antenna sockets in `head_br`:
        // When a painted face cue already defines the rigid front, keep the sides/back of broad domes
        // free for smooth harmonic flex instead of freezing the entire lateral skull close to front legs!
        let mut ear_socket_ring: Vec<usize> = Vec::new();
        let has_painted_front = !painted_face_verts.is_empty();
        for &wv in &struct_verts {
            if !is_axial_v[wv] {
                continue;
            }
            if branch_of_weld[wv] == head_br && d_limb[wv] >= 0.055 * char_diag {
                let dp = weld_pos[wv] - head_j_pos;
                let proj_cerv = dp.dot(cerv_axis);
                let proj_fwd = dp.dot(head_fwd);
                if has_painted_front {
                    if proj_cerv >= 0.09 * char_diag && proj_fwd >= 0.02 * char_diag {
                        is_head_rigid[wv] = true;
                    }
                } else if proj_cerv >= 0.055 * char_diag
                    || (proj_fwd >= 0.055 * char_diag && proj_cerv >= -0.02 * char_diag)
                {
                    is_head_rigid[wv] = true;
                }
            }
            if d_limb[wv] >= 0.055 * char_diag
                && weld_adj[wv].iter().any(|&(nb, _)| is_head_child_v[nb])
            {
                is_head_rigid[wv] = true;
                ear_socket_ring.push(wv);
            }
        }
        for &u in &ear_socket_ring {
            for &(nb, _) in &cerv_adj[u] {
                if is_axial_v[nb] && d_limb[nb] >= 0.045 * char_diag {
                    is_head_rigid[nb] = true;
                }
            }
        }

        let mut rigid_seeds: Vec<usize> = struct_verts
            .iter()
            .copied()
            .filter(|&u| is_head_rigid[u])
            .collect();
        if rigid_seeds.is_empty() {
            let target = head_j_pos + head_fwd * (0.04 * char_diag);
            let mut axial_by_d: Vec<(f64, usize)> = struct_verts
                .iter()
                .copied()
                .filter(|&u| is_axial_v[u])
                .map(|u| ((weld_pos[u] - target).length_squared(), u))
                .collect();
            axial_by_d.sort_by(|a, b| a.0.total_cmp(&b.0));
            for &(_, u) in axial_by_d.iter().take(8) {
                is_head_rigid[u] = true;
                rigid_seeds.push(u);
            }
        }

        if !rigid_seeds.is_empty() {
            let (d_one, _, _) = multi_source_dijkstra(&cerv_adj, &rigid_seeds, f64::INFINITY);

            // Measure actual transverse radius of the neck/dome collar surrounding the rigid head
            let mut r_samples: Vec<f64> = Vec::new();
            for &u in &struct_verts {
                if is_axial_v[u]
                    && !is_head_rigid[u]
                    && d_one[u] >= 0.025 * char_diag
                    && d_one[u] <= 0.20 * char_diag
                {
                    let dp = weld_pos[u] - neck_parent_pos;
                    let r_perp = (dp - cerv_axis * dp.dot(cerv_axis)).length();
                    if r_perp.is_finite() {
                        r_samples.push(r_perp);
                    }
                }
            }
            r_samples.sort_by(f64::total_cmp);
            let neck_r = if r_samples.is_empty() {
                (0.5 * thick_core).clamp(0.06 * char_diag, 0.20 * char_diag)
            } else {
                r_samples[(r_samples.len() * 3) / 4].clamp(0.055 * char_diag, 0.22 * char_diag)
            };
            let cerv_span = (3.25 * neck_r).clamp(0.22 * char_diag, 0.50 * char_diag);

            let mut is_cerv_zero = vec![false; n_weld];
            let mut axial_zero_cnt = 0usize;
            for &u in &struct_verts {
                if is_limb_v[u] {
                    is_cerv_zero[u] = true;
                } else if is_axial_v[u] && !is_head_rigid[u] {
                    // Never let cervical weight leak behind the pelvis/root onto the rear rump where
                    // a huge reverse lever arm from `neck` causes rear-back shearing during yaw turns!
                    let behind_root = (weld_pos[u] - root_pos).dot(cerv_axis) < -0.03 * char_diag;
                    if !d_one[u].is_finite()
                        || d_one[u] >= cerv_span
                        || (behind_root && d_one[u] >= 0.14 * char_diag)
                    {
                        is_cerv_zero[u] = true;
                        axial_zero_cnt += 1;
                    }
                }
            }
            if axial_zero_cnt == 0 {
                let mut far_axial: Vec<(f64, usize)> = struct_verts
                    .iter()
                    .copied()
                    .filter(|&u| is_axial_v[u] && !is_head_rigid[u] && d_one[u].is_finite())
                    .map(|u| (d_one[u], u))
                    .collect();
                far_axial.sort_by(|a, b| b.0.total_cmp(&a.0));
                let take_n = (far_axial.len() / 6).max(1);
                for &(_, u) in far_axial.iter().take(take_n) {
                    is_cerv_zero[u] = true;
                }
            }

            let zero_seeds: Vec<usize> = struct_verts
                .iter()
                .copied()
                .filter(|&u| {
                    is_cerv_zero[u]
                        && cerv_adj[u]
                            .iter()
                            .any(|&(nb, _)| is_axial_v[nb] && !is_cerv_zero[nb])
                })
                .collect();
            let d_zero = if zero_seeds.is_empty() {
                vec![f64::INFINITY; n_weld]
            } else {
                multi_source_dijkstra(&cerv_adj, &zero_seeds, f64::INFINITY).0
            };

            let mut phi = vec![0.0f64; n_weld];
            let mut free_cerv: Vec<usize> = Vec::new();
            for &u in &struct_verts {
                if is_head_rigid[u] {
                    phi[u] = 1.0;
                } else if is_axial_v[u] && !is_cerv_zero[u] {
                    let d1 = d_one[u];
                    let d0 = d_zero[u];
                    phi[u] = if d0.is_finite() && d1.is_finite() && (d0 + d1) > 1e-12 {
                        (d0 / (d0 + d1)).clamp(0.0, 1.0)
                    } else if d1.is_finite() && d1 < cerv_span {
                        (1.0 - d1 / cerv_span).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    free_cerv.push(u);
                }
            }

            // Global discrete harmonic solve (`Delta phi = 0`): 56 SOR passes + 8 pure Gauss-Seidel passes
            for pass in 0..64 {
                let omega = if pass < 56 { 1.60 } else { 1.0 };
                for &u in &free_cerv {
                    let mut p_acc = 0.0f64;
                    let mut w_sum = 0.0f64;
                    for &(nb, d_edge) in &cerv_adj[u] {
                        let ew = 1.0 / d_edge.max(min_edge_w);
                        p_acc += ew * phi[nb];
                        w_sum += ew;
                    }
                    if w_sum > 1e-12 {
                        let target_phi = p_acc / w_sum;
                        phi[u] = (phi[u] + omega * (target_phi - phi[u])).clamp(0.0, 1.0);
                    }
                }
            }

            // Apply orthogonal quadratic Bernstein cervical coupling onto axial vertices with `phi > 0`
            let mut is_cerv_trunk_j = vec![false; n_joints];
            let mut is_cerv_head_j = vec![false; n_joints];
            for j in 0..n_joints {
                if j == head_j || Some(j) == neck_joint_opt || final_joints[j].role == "head_tip" {
                    is_cerv_head_j[j] = true;
                } else if (axial_cerv_mask & (1u64 << j)) != 0 {
                    is_cerv_trunk_j[j] = true;
                }
            }

            for &u in &struct_verts {
                if !is_axial_v[u] {
                    continue;
                }
                // Cushion just the outer 6% at both Dirichlet boundaries (`phi -> 0` limb sockets &
                // `phi -> 1` face corners) so corner gradients soften without steepening the mid-neck slope!
                let x = phi[u].clamp(0.0, 1.0);
                let p_u = if x < 0.06 {
                    x * x / (2.0 * 0.06 * 0.94)
                } else if x > 0.94 {
                    let r = 1.0 - x;
                    1.0 - r * r / (2.0 * 0.06 * 0.94)
                } else {
                    (x - 0.03) / 0.94
                };
                let off = u * n_joints;
                let br = branch_of_weld[u];
                let br_mask = allowed_mask[br];

                // On verified painted face vertices, strip any incidental non-axial appendage bleed;
                // along the lower neck (`p_u in [0.05, 0.28]`), smoothly taper any stray lower-limb
                // collar weight to 0 well before reaching the upper neck/skull boundary (never touching
                // ear collars mounted on `head_br`) so limb collars never step-cliff at the `spine/head` seam!
                let limb_keep = if in_painted_face[u] {
                    0.0
                } else {
                    1.0 - soft_linear((p_u - 0.05) / 0.23)
                };
                if limb_keep < 1.0 {
                    for j in 0..n_joints {
                        if !is_cerv_head_j[j] && !is_cerv_trunk_j[j] {
                            let is_head_ear =
                                branch_parent_branch[final_joints[j].branch_id] == Some(head_br);
                            if in_painted_face[u] || !is_head_ear {
                                w_cur[off + j] *= limb_keep;
                            }
                        }
                    }
                }

                let mut w_non_axial = 0.0f64;
                let mut w_trunk_pre = 0.0f64;
                for j in 0..n_joints {
                    if is_cerv_trunk_j[j] {
                        w_trunk_pre += w_cur[off + j];
                    } else if !is_cerv_head_j[j] {
                        w_non_axial += w_cur[off + j];
                    }
                }
                let w_axial = (1.0 - w_non_axial).clamp(0.0, 1.0);
                // 2-band piecewise-linear cervical basis split at `0.48` (matching ~46% neck / 54% head):
                // keeps `b_head == 0` in the lower chest/shoulder zone and `b_trunk == 0` in the upper
                // neck/skull zone so neck-shoulder overlaps NEVER exceed glTF's 4-joint limit while
                // preserving smooth `root <-> spine` trunk transitions and uniform 1.0x angular strain!
                let (b_trunk, b_neck, b_head) = if neck_joint_opt.is_some() {
                    const SPLIT: f64 = 0.48;
                    if p_u <= SPLIT {
                        let s = p_u / SPLIT;
                        (1.0 - s, s, 0.0)
                    } else {
                        let s = (p_u - SPLIT) / (1.0 - SPLIT);
                        (0.0, 1.0 - s, s)
                    }
                } else {
                    (1.0 - p_u, 0.0, p_u)
                };

                for j in 0..n_joints {
                    if is_cerv_head_j[j] {
                        w_cur[off + j] = 0.0;
                    } else if is_cerv_trunk_j[j] {
                        if w_trunk_pre > 1e-12 {
                            w_cur[off + j] *= (w_axial * b_trunk) / w_trunk_pre;
                        } else {
                            w_cur[off + j] = 0.0;
                        }
                    }
                }
                if w_trunk_pre <= 1e-12 && b_trunk > 1e-12 {
                    w_cur[off + neck_parent_j] += w_axial * b_trunk;
                }
                if let Some(nj) = neck_joint_opt {
                    w_cur[off + nj] += w_axial * b_neck;
                }
                w_cur[off + head_j] += w_axial * b_head;

                let mut tot = 0.0f64;
                for j in 0..n_joints {
                    if (br_mask & (1u64 << j)) != 0 {
                        w_cur[off + j] = w_cur[off + j].max(0.0);
                        tot += w_cur[off + j];
                    } else {
                        w_cur[off + j] = 0.0;
                    }
                }
                if tot > 1e-12 {
                    let inv = 1.0 / tot;
                    for j in 0..n_joints {
                        w_cur[off + j] *= inv;
                    }
                }
            }

            // On head-mounted child appendages (ears / antennae / crown horns), fold any residual
            // neck/spine/root weights diffused by `fair_skin` cleanly into `head_j` so ear sockets
            // match the rigid `phi = 1.0` skull crown seamlessly with zero socket cliff!
            for &u in &struct_verts {
                if !is_head_child_v[u] {
                    continue;
                }
                let off = u * n_joints;
                let mut folded = 0.0f64;
                for j in 0..n_joints {
                    if is_cerv_trunk_j[j] || Some(j) == neck_joint_opt {
                        folded += w_cur[off + j];
                        w_cur[off + j] = 0.0;
                    }
                }
                if folded > 0.0 {
                    w_cur[off + head_j] += folded;
                }
            }
        }

        // Build optional additive `diagnostics.head_face` sample payload when a verified painted face exists
        if let Some(fc) = head_face_cue {
            if !painted_face_verts.is_empty() {
                let mut min_hw = 1.0f64;
                let mut sum_hw = 0.0f64;
                for &wv in &painted_face_verts {
                    let hw = w_cur[wv * n_joints + head_j];
                    if hw < min_hw {
                        min_hw = hw;
                    }
                    sum_hw += hw;
                }
                let mean_hw = sum_hw / (painted_face_verts.len() as f64);

                let mut is_pf_sample = vec![false; n_weld];
                for &wv in &painted_face_verts {
                    is_pf_sample[wv] = true;
                }
                let mut raw_face_pts: Vec<(usize, usize, DVec3)> = Vec::new();
                let mut seen_w = vec![false; n_weld];
                for (mi, wmap) in weld_of.iter().enumerate() {
                    for (vi, &wv) in wmap.iter().enumerate() {
                        if is_pf_sample[wv] && !seen_w[wv] {
                            seen_w[wv] = true;
                            raw_face_pts.push((mi, vi, weld_pos[wv]));
                        }
                    }
                }
                let sample_idxs = stratified_indices(raw_face_pts.len(), 24);
                let samples_json: Vec<Value> = sample_idxs
                    .into_iter()
                    .map(|idx| {
                        let (mi, vi, pos) = raw_face_pts[idx];
                        json!({
                            "mesh_index": mi,
                            "vertex_index": vi,
                            "position": round_vec3(pos, 6),
                        })
                    })
                    .collect();
                head_face_info = Some(json!({
                    "head_joint": final_joints[head_j].id,
                    "neck_joint": neck_joint_opt.map(|nj| final_joints[nj].id.clone()),
                    "rest_front": round_vec3(head_fwd, 6),
                    "centroid": round_vec3(fc.centroid, 6),
                    "radius_m": round_dp(fc.radius, 5),
                    "confidence": round_dp(fc.confidence, 4),
                    "has_eye_pair": fc.has_eye_pair,
                    "vertex_count": painted_face_verts.len(),
                    "min_head_weight": round_dp(min_hw, 6),
                    "mean_head_weight": round_dp(mean_hw, 6),
                    "samples": samples_json,
                }));
            }
        }
    }

    // --- Stage 5a-3: Grounded Foot-Sole Anchoring with Smooth Geodesic Ankle Roll-Off ---
    // Keeps every grounded foot sole rigidly locked to its world-level ankle/tip joint (`w[tip] = 1.0`,
    // eliminating `fair_skin` shin-weight bleed that tilts planted soles during gait) while grading
    // smoothly up the lower shin (`soft_linear`) with zero ankle pinch!
    for br in 1..n_branches {
        if !branch_is_grounded[br] {
            continue;
        }
        let Some(tip_j) = final_joints
            .iter()
            .position(|fj| fj.branch_id == br && fj.is_tip)
        else {
            continue;
        };
        let Some(lower_j) = final_joints[tip_j]
            .parent_idx
            .filter(|&pj| final_joints[pj].branch_id == br)
        else {
            continue;
        };
        let shin_len = (final_joints[lower_j].position - final_joints[tip_j].position).length();
        let ankle_span = (0.58 * shin_len).clamp(0.035 * char_diag, 0.14 * char_diag);
        let sole_cut_up = branch_min_up[br] + (0.036 * char_height_s5).min(0.35 * shin_len);

        let mut br_verts: Vec<usize> = Vec::new();
        let mut sole_seeds: Vec<usize> = Vec::new();
        let mut is_sole = vec![false; n_weld];
        for &wv in &struct_verts {
            if branch_of_weld[wv] == br {
                br_verts.push(wv);
                if weld_pos[wv].dot(up) <= sole_cut_up {
                    is_sole[wv] = true;
                    sole_seeds.push(wv);
                }
            }
        }
        if sole_seeds.is_empty() {
            continue;
        }
        // Compact branch-local adjacency (`O(|br_verts|)`) so ankle geodesics stay fast on 60k+ meshes
        let nv_br = br_verts.len();
        let mut local_idx: HashMap<usize, usize> = HashMap::with_capacity(nv_br);
        for (li, &wv) in br_verts.iter().enumerate() {
            local_idx.insert(wv, li);
        }
        let local_seeds: Vec<usize> = sole_seeds
            .iter()
            .filter_map(|wv| local_idx.get(wv).copied())
            .collect();
        let mut br_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nv_br];
        for (li, &u) in br_verts.iter().enumerate() {
            for &(nb, d) in &weld_adj[u] {
                if let Some(&nli) = local_idx.get(&nb) {
                    br_adj[li].push((nli, d));
                }
            }
        }
        let (d_sole, _, _) = multi_source_dijkstra(&br_adj, &local_seeds, ankle_span * 1.05);
        for (li, &u) in br_verts.iter().enumerate() {
            let off = u * n_joints;
            if is_sole[u] {
                for j in 0..n_joints {
                    w_cur[off + j] = 0.0;
                }
                w_cur[off + tip_j] = 1.0;
                continue;
            }
            let d = d_sole[li];
            let t_tip = if d.is_finite() && d < ankle_span {
                soft_linear(1.0 - d / ankle_span)
            } else {
                0.0
            };
            let mut w_other = 0.0f64;
            for j in 0..n_joints {
                if j != tip_j && j != lower_j {
                    w_other += w_cur[off + j];
                }
            }
            let w_pool = (1.0 - w_other).clamp(0.0, 1.0);
            w_cur[off + tip_j] = w_pool * t_tip;
            w_cur[off + lower_j] = w_pool * (1.0 - t_tip);
        }
    }

    // --- Stage 5b: Host-Restricted Coherent Binding of Detached Ornaments & Linings ---
    let rigid_host_comps = vec![false; comps.len()];
    let ornament_bound_rigidly_count = bind_ornaments_to_hosts(
        &comps,
        &comp_of,
        &weld_pos,
        &weld_adj,
        &struct_verts,
        n_joints,
        char_diag,
        &rigid_host_comps,
        &mut w_cur,
    );

    finalize_organic_rig(
        source_digest.as_deref(),
        &meshes,
        &weld_of,
        &weld_pos,
        up,
        char_diag,
        n_weld,
        total_verts,
        total_tris,
        weld_eps,
        g_min,
        g_max,
        structural_component_count,
        ornament_component_count,
        ornament_bound_rigidly_count,
        &is_struct_vert,
        &struct_verts,
        &branch_of_weld,
        &allowed_mask,
        &branch_role_group,
        &branch_tip_pos,
        &branch_geo_len,
        &final_joints,
        &w_cur,
        used_vertex_colors,
        anterior_axis_confidence,
        applied_role_overrides,
        ignored_role_overrides,
        head_face_info,
    )
}

/// Shared Stage 5c finalization: top-4 compression, exact sum-to-1.0, seam-exact scatter,
/// independent self-audit (`audit_skin_weights`), 35-deg stretch probe, and strict `bluedraft.organic-rig.v1` JSON.
#[allow(clippy::too_many_arguments)]
fn finalize_organic_rig(
    source_digest: Option<&str>,
    meshes: &[OrganicMeshInput],
    weld_of: &[Vec<usize>],
    weld_pos: &[DVec3],
    up: DVec3,
    char_diag: f64,
    n_weld: usize,
    total_verts: usize,
    total_tris: usize,
    weld_eps: f64,
    g_min: DVec3,
    g_max: DVec3,
    structural_component_count: usize,
    ornament_component_count: usize,
    ornament_bound_rigidly_count: usize,
    is_struct_vert: &[bool],
    struct_verts: &[usize],
    branch_of_weld: &[usize],
    allowed_mask: &[u64],
    branch_role_group: &[String],
    branch_tip_pos: &[DVec3],
    branch_geo_len: &[f64],
    final_joints: &[FinalJoint],
    w_cur: &[f64],
    used_vertex_colors: bool,
    anterior_axis_confidence: f64,
    applied_role_overrides: Vec<Value>,
    ignored_role_overrides: Vec<String>,
    head_face_info: Option<Value>,
) -> Result<Value, String> {
    let n_joints = final_joints.len();
    let n_branches = branch_role_group.len();
    if n_joints < 4 {
        return Ok(abstained(
            source_digest,
            "insufficient_limb_topology",
            json!({ "joint_count": n_joints }),
        ));
    }

    let mut weld_j4: Vec<[u16; 4]> = Vec::with_capacity(n_weld);
    let mut weld_w4: Vec<[f64; 4]> = Vec::with_capacity(n_weld);
    let mut cross_limb_leak_max = 0.0f64;

    for wv in 0..n_weld {
        let off = wv * n_joints;
        let (j4, w4) = normalize_top4(&w_cur[off..(off + n_joints)], 0);
        if is_struct_vert[wv] {
            let br = branch_of_weld[wv];
            let mask = allowed_mask.get(br).copied().unwrap_or(u64::MAX);
            for k in 0..4 {
                if w4[k] > 0.0 && (mask & (1u64 << (j4[k] as usize))) == 0 {
                    cross_limb_leak_max = cross_limb_leak_max.max(w4[k]);
                }
            }
        }
        weld_j4.push(j4);
        weld_w4.push(w4);
    }

    let mut out_mesh_verts_raw: Vec<Vec<[f64; 3]>> = Vec::with_capacity(meshes.len());
    let mut out_mesh_joints: Vec<Vec<[u16; 4]>> = Vec::with_capacity(meshes.len());
    let mut out_mesh_weights: Vec<Vec<[f64; 4]>> = Vec::with_capacity(meshes.len());
    let mut meshes_json = Vec::with_capacity(meshes.len());

    for (mi, m) in meshes.iter().enumerate() {
        let wmap = &weld_of[mi];
        let mut mj = Vec::with_capacity(m.vertices.len());
        let mut mw = Vec::with_capacity(m.vertices.len());
        for &wv in wmap {
            mj.push(weld_j4[wv]);
            mw.push(weld_w4[wv]);
        }
        meshes_json.push(json!({
            "id": m.id,
            "joints": mj,
            "weights": mw,
        }));
        out_mesh_verts_raw.push(m.vertices.clone());
        out_mesh_joints.push(mj);
        out_mesh_weights.push(mw);
    }

    let (max_seam_weight_diff, max_weight_sum_err, out_of_range) = audit_skin_weights(
        &out_mesh_verts_raw,
        &out_mesh_joints,
        &out_mesh_weights,
        n_joints,
        weld_eps,
    );
    if out_of_range > 0 {
        return Ok(abstained(
            source_digest,
            "internal_weight_validation_failed",
            json!({ "out_of_range_count": out_of_range }),
        ));
    }

    let mut min_bone_length_m = f64::INFINITY;
    let mut active_tip_count = 0usize;
    let mut joints_json = Vec::with_capacity(n_joints);
    for fj in final_joints {
        if fj.is_tip {
            active_tip_count += 1;
        }
        let parent_id = fj.parent_idx.map(|p| {
            let bl = (fj.position - final_joints[p].position).length();
            min_bone_length_m = min_bone_length_m.min(bl);
            final_joints[p].id.clone()
        });
        let mut j_obj = json!({
            "id": fj.id,
            "parent": parent_id,
            "position": round_vec3(fj.position, 6),
            "role": fj.role,
            "role_confidence": round_dp(fj.role_confidence.clamp(0.0, 1.0), 4),
            "topology_role": fj.topology_role,
        });
        if let Some(rf) = fj.rest_front {
            j_obj["rest_front"] = json!(round_vec3(rf, 6));
        }
        joints_json.push(j_obj);
    }

    let mut branch_vert_counts = vec![0usize; n_branches];
    for &wv in struct_verts {
        if branch_of_weld[wv] < n_branches {
            branch_vert_counts[branch_of_weld[wv]] += 1;
        }
    }
    let mut branches_json = Vec::new();
    let mut uncertain_roles_json = Vec::new();
    for br in 1..n_branches {
        let br_joints: Vec<&FinalJoint> = final_joints
            .iter()
            .filter(|fj| fj.branch_id == br)
            .collect();
        if br_joints.is_empty() {
            continue;
        }
        let jids: Vec<String> = br_joints.iter().map(|fj| fj.id.clone()).collect();
        let rep = br_joints[0];
        if !rep.overridden && rep.role_confidence < 0.65 {
            let cands = if rep.candidate_roles.is_empty() {
                vec!["tail".into(), "head".into(), "wing".into(), "fin".into(), "branch".into()]
            } else {
                rep.candidate_roles.clone()
            };
            let reason = rep
                .uncertainty_reason
                .clone()
                .unwrap_or_else(|| "low_confidence_anatomical_role".into());
            uncertain_roles_json.push(json!({
                "joint_id": rep.id,
                "branch_joint_ids": jids,
                "assigned_role": rep.role,
                "role_confidence": round_dp(rep.role_confidence.clamp(0.0, 1.0), 4),
                "topology_role": rep.topology_role,
                "candidate_roles": cands,
                "reason": reason,
            }));
        }
        branches_json.push(json!({
            "role_group": branch_role_group[br],
            "role_confidence": round_dp(rep.role_confidence.clamp(0.0, 1.0), 4),
            "topology_role": rep.topology_role,
            "joint_ids": jids,
            "tip_position": round_vec3(branch_tip_pos[br], 6),
            "geodesic_length_m": round_dp(branch_geo_len[br], 4),
            "vertex_count": branch_vert_counts[br],
        }));
    }

    let skin_stretch = compute_skin_stretch_diagnostics(
        meshes,
        weld_of,
        weld_pos,
        &weld_j4,
        &weld_w4,
        branch_of_weld,
        branch_role_group,
        final_joints,
        up,
        char_diag,
    );

    let mut warnings: Vec<String> = Vec::new();
    for ign in &ignored_role_overrides {
        warnings.push(format!("ignored_unknown_role_override:{ign}"));
    }

    let mut diag_obj = json!({
        "joint_count": n_joints,
        "active_tip_count": active_tip_count,
        "root_joint": final_joints[0].id,
        "mesh_count": meshes.len(),
        "total_vertex_count": total_verts,
        "total_triangle_count": total_tris,
        "welded_vertex_count": n_weld,
        "structural_component_count": structural_component_count,
        "ornament_component_count": ornament_component_count,
        "ornament_bound_rigidly_count": ornament_bound_rigidly_count,
        "branch_count": branches_json.len(),
        "min_bone_length_m": round_dp(if min_bone_length_m.is_finite() { min_bone_length_m } else { 0.0 }, 5),
        "max_seam_weight_diff": round_dp(max_seam_weight_diff, 8),
        "max_weight_sum_err": round_dp(max_weight_sum_err, 8),
        "cross_limb_leak_max": round_dp(cross_limb_leak_max, 8),
        "used_vertex_colors": used_vertex_colors,
        "anterior_axis_confidence": round_dp(anterior_axis_confidence.clamp(0.0, 1.0), 4),
        "applied_role_overrides": applied_role_overrides,
        "ignored_role_overrides": ignored_role_overrides,
        "skin_stretch": skin_stretch,
        "bounds_min": round_vec3(g_min, 5),
        "bounds_max": round_vec3(g_max, 5),
        "branches": branches_json,
        "warnings": warnings,
    });
    if let Some(hf) = head_face_info {
        diag_obj["head_face"] = hf;
    }

    Ok(json!({
        "schema": ORGANIC_RIG_SCHEMA,
        "status": "ok",
        "source_digest": source_digest,
        "joints": joints_json,
        "uncertain_roles": uncertain_roles_json,
        "meshes": meshes_json,
        "diagnostics": diag_obj,
    }))
}

/// Regime A: Component-Graph Structural Organic Rigging for Multi-Part Segmented Characters.
///
/// Uses the exact structural component attachment MST (zero hardcoded names/axes):
/// - Identifies the true central torso hub (`c_torso`) and central head mass (`c_head`) from
///   graph connectivity, surface mass, elevation, upward ear attachments, and compact facial ornaments.
/// - Treats `c_head` as a single solid mass (zero spurious face-corner branches or facial shearing!).
/// - Assigns every whole structural appendage component (ears, forelimbs, hindlimbs, tail, multi-part
///   limb segments) to its own dedicated kinematic chain pivoting right at its exact attachment socket!
/// - Binds every detached facial ornament rigidly to `c_head` and every elongated curved lining (e.g.,
///   inner-ear lining) deformably strictly to its exact structural host component!
#[allow(clippy::too_many_arguments)]
fn run_segmented_component_rig(
    source_digest: Option<&str>,
    up: DVec3,
    char_diag: f64,
    weld_eps: f64,
    g_min: DVec3,
    g_max: DVec3,
    total_verts: usize,
    total_tris: usize,
    meshes: &[OrganicMeshInput],
    weld_of: &[Vec<usize>],
    weld_pos: &[DVec3],
    weld_area: &[f64],
    weld_adj: &[Vec<(usize, f64)>],
    weld_color: &[DVec3],
    comp_of: &[usize],
    comps: &mut [ComponentStats],
    connected_comps: &mut Vec<usize>,
    mst_adj: &[Vec<(usize, f64)>],
    compact_orn_count: &[usize],
    c_torso: usize,
    is_struct_vert: &mut [bool],
    struct_verts: &mut Vec<usize>,
    mut sym_frame: SymmetryFrame,
    role_overrides: &HashMap<String, String>,
    used_vertex_colors: bool,
) -> Result<Value, String> {
    let n_comps = comps.len();
    let n_weld = weld_pos.len();
    let min_bone_len = (0.018 * char_diag).max(1e-4);
    let min_edge_w = (1e-4 * char_diag).max(1e-6);

    // 1. Root the structural MST at `c_torso`
    let mut comp_parent: Vec<Option<usize>> = vec![None; n_comps];
    let mut comp_parent_gap: Vec<f64> = vec![0.0; n_comps];
    let mut comp_children: Vec<Vec<usize>> = vec![Vec::new(); n_comps];
    let mut comp_depth: Vec<usize> = vec![usize::MAX; n_comps];
    let mut bfs_order: Vec<usize> = Vec::with_capacity(connected_comps.len());
    let mut q = VecDeque::new();
    comp_depth[c_torso] = 0;
    q.push_back(c_torso);
    while let Some(u) = q.pop_front() {
        bfs_order.push(u);
        for &(nb, gap) in &mst_adj[u] {
            if comp_depth[nb] == usize::MAX {
                comp_depth[nb] = comp_depth[u] + 1;
                comp_parent[nb] = Some(u);
                comp_parent_gap[nb] = gap;
                comp_children[u].push(nb);
                q.push_back(nb);
            }
        }
    }

    // 2. Compute exact contact socket & attachment boundary vertices for every non-torso component
    let compute_socket_against = |c: usize, p: usize, gap: f64, comps_ref: &[ComponentStats]| -> (DVec3, Vec<usize>) {
        let tol = gap + 0.022 * char_diag;
        let mut ring: Vec<usize> = Vec::new();
        let mut all_scored: Vec<(f64, usize)> = Vec::with_capacity(comps_ref[c].verts.len());
        let p_min_pad = comps_ref[p].bmin - DVec3::splat(tol + 0.015 * char_diag);
        let p_max_pad = comps_ref[p].bmax + DVec3::splat(tol + 0.015 * char_diag);
        for &wv in &comps_ref[c].verts {
            let vp = weld_pos[wv];
            let near_box = vp.x >= p_min_pad.x
                && vp.x <= p_max_pad.x
                && vp.y >= p_min_pad.y
                && vp.y <= p_max_pad.y
                && vp.z >= p_min_pad.z
                && vp.z <= p_max_pad.z;
            if near_box {
                let d = min_dist_to_comp_surface(vp, &comps_ref[p], weld_pos);
                all_scored.push((d, wv));
                if d <= tol {
                    ring.push(wv);
                }
            }
        }
        if ring.is_empty() {
            if all_scored.is_empty() {
                for &wv in &comps_ref[c].sample_verts {
                    let d = min_dist_to_comp_surface(weld_pos[wv], &comps_ref[p], weld_pos);
                    all_scored.push((d, wv));
                }
            }
            all_scored.sort_by(|a, b| a.0.total_cmp(&b.0));
            for &(_, wv) in all_scored.iter().take(12) {
                ring.push(wv);
            }
        }
        let mut c_sum = DVec3::ZERO;
        let mut a_sum = 0.0f64;
        for &wv in &ring {
            let aw = weld_area[wv].max(1e-9);
            c_sum += weld_pos[wv] * aw;
            a_sum += aw;
        }
        let p_attach_c = if a_sum > 1e-12 {
            c_sum / a_sum
        } else {
            comps_ref[c].centroid
        };
        let p_attach_p = comps_ref[p]
            .sample_verts
            .iter()
            .copied()
            .min_by(|&a, &b| {
                (weld_pos[a] - p_attach_c)
                    .length_squared()
                    .total_cmp(&(weld_pos[b] - p_attach_c).length_squared())
            })
            .map(|v| weld_pos[v])
            .unwrap_or(comps_ref[p].centroid);
        (p_attach_c.lerp(p_attach_p, 0.25), ring)
    };

    let mut comp_attach_verts: Vec<Vec<usize>> = vec![Vec::new(); n_comps];
    let mut comp_socket_pos: Vec<DVec3> = vec![DVec3::ZERO; n_comps];
    for &c in &bfs_order {
        let Some(p) = comp_parent[c] else {
            comp_socket_pos[c] = comps[c].centroid;
            continue;
        };
        let (sock, ring) = compute_socket_against(c, p, comp_parent_gap[c], &*comps);
        comp_socket_pos[c] = sock;
        comp_attach_verts[c] = ring;
    }

    // 3. Identify `c_head` via bilateral facial ornament pairs (distinguishing real faces from
    //    spotted belly patches!), volumetric mass, midline centering, upward ear children, and
    //    excluding thin shells, grounded feet, and paired bilateral limb subtrees!
    let mut orn_summaries: Vec<HostOrnamentSummary> = Vec::new();
    for c in comps.iter() {
        if c.is_ornament {
            if let Some(h) = c.host_comp {
                if h < n_comps {
                    let mean_color = if used_vertex_colors && !c.verts.is_empty() {
                        let mut cs = DVec3::ZERO;
                        let mut aw = 0.0;
                        for &v in &c.verts {
                            let w = weld_area[v].max(1e-9);
                            cs += weld_color[v] * w;
                            aw += w;
                        }
                        if aw > 1e-12 { Some(cs / aw) } else { None }
                    } else {
                        None
                    };
                    orn_summaries.push(HostOrnamentSummary {
                        host_comp: h,
                        centroid: c.centroid,
                        area: c.area,
                        extent: c.extent,
                        mean_color,
                    });
                }
            }
        }
    }
    let mut host_facial: Vec<HostFacialEvidence> = vec![HostFacialEvidence::default(); n_comps];
    for &c in &bfs_order {
        host_facial[c] = analyze_host_facial_ornaments(
            c,
            comps[c].centroid,
            comps[c].extent,
            &orn_summaries,
            &sym_frame,
            up,
            char_diag,
        );
    }

    // Subtree surface area & minimum elevation (handles multi-segment limbs like leg + boot!)
    let mut subtree_area: Vec<f64> = comps.iter().map(|c| c.area).collect();
    let mut subtree_lowest_up: Vec<f64> = comps.iter().map(|c| c.bmin.dot(up)).collect();
    for &c in bfs_order.iter().rev() {
        for &ch in &comp_children[c] {
            subtree_area[c] += subtree_area[ch];
            if subtree_lowest_up[ch] < subtree_lowest_up[c] {
                subtree_lowest_up[c] = subtree_lowest_up[ch];
            }
        }
    }

    let max_struct_area = connected_comps
        .iter()
        .map(|&c| comps[c].area)
        .fold(1e-9f64, f64::max);
    let total_struct_area: f64 = connected_comps
        .iter()
        .map(|&c| comps[c].area)
        .sum::<f64>()
        .max(1e-9);
    let up_min = g_min.dot(up);
    let up_span = (g_max.dot(up) - up_min).max(1e-6);

    let mut c_head = None;
    let mut best_head_score = -1e9f64;
    for &c in &bfs_order {
        if c == c_torso {
            continue;
        }
        let Some(p) = comp_parent[c] else { continue };
        let mass_n = comps[c].area / max_struct_area;
        let up_n = ((comps[c].centroid.dot(up) - up_min) / up_span).clamp(0.0, 1.0);
        let ev = host_facial[c];
        let orn_c = compact_orn_count[c];
        let protrusion_ratio = comps[c].protrusion_m / comps[c].extent.max(1e-6);
        let is_thin_shell = comps[c].flatness < 0.25 && protrusion_ratio < 0.32;
        let is_grounded_low = ((subtree_lowest_up[c] - up_min) / up_span) < 0.075 && up_n < 0.38;
        let has_upward_children = !is_thin_shell
            && !is_grounded_low
            && !comp_children[c].is_empty()
            && comp_children[c].iter().any(|&ch| {
                (comps[ch].centroid - comps[c].centroid).dot(up) > 0.02 * char_diag
                    || (comps[ch].bmax.dot(up) - comps[c].centroid.dot(up)) > 0.08 * char_diag
            });
        // Check whether this subtree has a bilateral mirror twin sibling (limbs/wings/feet do; head doesn't!)
        let is_paired_subtree = !ev.has_eye_pair
            && comp_children[p].iter().any(|&sib| {
                if sib == c || host_facial[sib].has_eye_pair {
                    return false;
                }
                let a_ratio = subtree_area[c].min(subtree_area[sib])
                    / subtree_area[c].max(subtree_area[sib]).max(1e-9);
                let e_ratio = comps[c].extent.min(comps[sib].extent)
                    / comps[c].extent.max(comps[sib].extent).max(1e-9);
                let h_diff = ((comps[c].centroid - comps[sib].centroid).dot(up)).abs() / char_diag;
                let opp_ok = if sym_frame.has_confident_plane {
                    let lc = (comps[c].centroid - sym_frame.plane_origin).dot(sym_frame.side_axis);
                    let ls =
                        (comps[sib].centroid - sym_frame.plane_origin).dot(sym_frame.side_axis);
                    lc * ls < 0.0 && lc.abs() > 0.04 * char_diag
                } else {
                    true
                };
                opp_ok && a_ratio > 0.50 && e_ratio > 0.58 && h_diff < 0.15
            });
        let midline_bonus = if sym_frame.has_confident_plane {
            let lat = (comps[c].centroid - sym_frame.plane_origin)
                .dot(sym_frame.side_axis)
                .abs();
            if lat < 0.085 * char_diag {
                1.15
            } else if lat > 0.18 * char_diag {
                -1.35
            } else {
                0.0
            }
        } else {
            0.0
        };
        let facial_score = if ev.has_eye_pair {
            5.5 + if ev.has_midline_feature { 1.5 } else { 0.0 }
        } else if !is_thin_shell && !is_grounded_low {
            1.1 * (orn_c.min(3) as f64)
        } else {
            0.0
        };
        let depth_pen = (comp_depth[c].saturating_sub(1)) as f64;
        let score = facial_score
            + 2.2 * if has_upward_children { 1.0 } else { 0.0 }
            + 1.8 * mass_n
            + 1.2 * up_n
            + 0.6 / comps[c].elongation.max(1.0)
            + midline_bonus
            - if is_paired_subtree { 3.8 } else { 0.0 }
            - if is_thin_shell { 4.2 } else { 0.0 }
            - if is_grounded_low { 4.0 } else { 0.0 }
            - 0.6 * depth_pen;
        if score > best_head_score {
            best_head_score = score;
            c_head = Some(c);
        }
    }

    // 4. Mark spine path `c_torso -> ... -> c_head`, guard head children against neck collars /
    //    anterior midline beaks / torso-touching wings, and compute oriented body frame!
    let mut comp_role_group: Vec<String> = vec!["limb".into(); n_comps];
    comp_role_group[c_torso] = "root".into();
    let mut demoted_any = false;
    // A nested face plate may win the head vote because the eyes sit on
    // that plate. Rotating it inside the cranium then hides the eyes.
    // Use the enclosing shell's neck socket, retaining the face evidence.
    if let Some(panel) = c_head {
        if let (Some(host), Some(front)) = (comp_parent[panel], host_facial[panel].face_forward) {
            let side = up.cross(front).normalize_or_zero();
            let forward = side.cross(up);
            let project = |p: DVec3| {
                let d = p - comps[host].centroid;
                DVec3::new(d.dot(side), d.dot(up), d.dot(forward))
            };
            let radii = |id: usize| {
                let center = project(comps[id].centroid);
                comps[id].verts.iter().fold(DVec3::ZERO, |extent, &v| {
                    extent.max((project(weld_pos[v]) - center).abs())
                })
            };
            if host != c_torso
                && host_facial[panel].has_eye_pair
                && !host_facial[host].has_eye_pair
                && comp_children[panel].is_empty()
                && nested_face_plate(
                    radii(host), radii(panel), project(comps[panel].centroid),
                    comps[panel].protrusion_m,
                )
            {
                comp_parent[panel] = None;
                comp_children[host].retain(|&c| c != panel);
                comp_depth[panel] = usize::MAX;
                comps[panel].is_ornament = true;
                comps[panel].host_comp = Some(host);
                for &wv in &comps[panel].verts {
                    is_struct_vert[wv] = false;
                }
                connected_comps.retain(|&c| c != panel);
                bfs_order.retain(|&c| c != panel);
                host_facial[host] = host_facial[panel];
                c_head = Some(host);
                demoted_any = true;
            }
        }
    }
    if let Some(ch) = c_head {
        comp_role_group[ch] = "head".into();
        let mut cur = comp_parent[ch];
        while let Some(p) = cur {
            if p == c_torso {
                break;
            }
            comp_role_group[p] = "spine".into();
            cur = comp_parent[p];
        }

        let head_kids = comp_children[ch].clone();
        let head_ctr = comps[ch].centroid;
        let head_sock = comp_socket_pos[ch];
        let torso_ctr_ref = comps[c_torso].centroid;
        let head_face_fwd = host_facial[ch].face_forward;

        let mut kept_ears: Vec<usize> = Vec::new();
        for &kid in &head_kids {
            let kid_has_twin = head_kids.iter().any(|&sib| {
                if sib == kid {
                    return false;
                }
                let a_ratio = comps[kid].area.min(comps[sib].area)
                    / comps[kid].area.max(comps[sib].area).max(1e-9);
                let h_diff =
                    ((comps[kid].centroid - comps[sib].centroid).dot(up)).abs() / char_diag;
                let opp = if sym_frame.has_confident_plane {
                    let lk = (comps[kid].centroid - sym_frame.plane_origin).dot(sym_frame.side_axis);
                    let ls = (comps[sib].centroid - sym_frame.plane_origin).dot(sym_frame.side_axis);
                    lk * ls < 0.0
                } else {
                    (comps[kid].centroid - head_ctr)
                        .dot(comps[sib].centroid - head_ctr)
                        < 0.35 * (comps[kid].centroid - head_ctr).length()
                            * (comps[sib].centroid - head_ctr).length()
                };
                opp && a_ratio >= 0.38 && h_diff < 0.14
            });

            // Compute exact surface gap from `kid` to `c_torso` to catch wings/arms mis-attached to head
            let mut gap_to_torso = f64::INFINITY;
            if aabb_pair_dist(
                comps[kid].bmin,
                comps[kid].bmax,
                comps[c_torso].bmin,
                comps[c_torso].bmax,
            ) <= 0.08 * char_diag
            {
                for &sv in &comps[kid].probe_verts {
                    let d = min_dist_to_comp_surface(weld_pos[sv], &comps[c_torso], weld_pos);
                    if d < gap_to_torso {
                        gap_to_torso = d;
                    }
                }
            }

            let disp = classify_head_child(
                comps[kid].centroid,
                comps[kid].bmax,
                comps[kid].area,
                comps[kid].extent,
                comps[kid].flatness,
                comps[kid].protrusion_m,
                !comp_children[kid].is_empty(),
                kid_has_twin,
                gap_to_torso,
                head_ctr,
                head_sock,
                torso_ctr_ref,
                total_struct_area,
                head_face_fwd,
                &sym_frame,
                up,
                char_diag,
            );
            match disp {
                HeadChildDisposition::DemoteToOrnament { bind_to_torso } => {
                    let target_host = if bind_to_torso { c_torso } else { ch };
                    let mut dq = VecDeque::new();
                    dq.push_back(kid);
                    while let Some(dc) = dq.pop_front() {
                        for &sub in &comp_children[dc] {
                            dq.push_back(sub);
                        }
                        comp_children[dc].clear();
                        comp_parent[dc] = None;
                        comp_depth[dc] = usize::MAX;
                        comps[dc].is_ornament = true;
                        comps[dc].host_comp = Some(target_host);
                        for &wv in &comps[dc].verts {
                            is_struct_vert[wv] = false;
                        }
                        connected_comps.retain(|&x| x != dc);
                        bfs_order.retain(|&x| x != dc);
                    }
                    demoted_any = true;
                }
                HeadChildDisposition::ReparentToTorso => {
                    comp_parent[kid] = Some(c_torso);
                    comp_parent_gap[kid] = gap_to_torso;
                    comp_children[c_torso].push(kid);
                    // Update subtree depth under `c_torso`
                    let mut rq = VecDeque::new();
                    comp_depth[kid] = 1;
                    rq.push_back(kid);
                    while let Some(rc) = rq.pop_front() {
                        for &sub in &comp_children[rc] {
                            comp_depth[sub] = comp_depth[rc] + 1;
                            rq.push_back(sub);
                        }
                    }
                    let (sock, ring) = compute_socket_against(kid, c_torso, gap_to_torso, &*comps);
                    comp_socket_pos[kid] = sock;
                    comp_attach_verts[kid] = ring;
                }
                HeadChildDisposition::Ear => {
                    kept_ears.push(kid);
                    let mut eq = VecDeque::new();
                    eq.push_back(kid);
                    while let Some(ec) = eq.pop_front() {
                        comp_role_group[ec] = "ear".into();
                        for &sub in &comp_children[ec] {
                            eq.push_back(sub);
                        }
                    }
                }
            }
        }
        comp_children[ch] = kept_ears;

        // Also catch unpaired neck collars / rings / scarves attached directly to `c_torso`
        // right at the `torso <-> head` neck junction so they bind cleanly instead of becoming limbs!
        let torso_kids = comp_children[c_torso].clone();
        let mut covers = Vec::new();
        if let Some(face) = head_face_fwd {
            let side = up.cross(face).normalize_or_zero();
            let forward = side.cross(up);
            let project = |p: DVec3| {
                let v = p - comps[c_torso].centroid;
                DVec3::new(v.dot(side), v.dot(up), v.dot(forward))
            };
            let ext = comps[c_torso]
                .verts
                .iter()
                .fold(DVec3::ZERO, |v, &i| v.max(project(weld_pos[i]).abs()));
            if ext.min_element() > 1e-9 {
                let mut candidates = Vec::new();
                for &id in &torso_kids {
                    if id == ch || comp_role_group[id] != "limb" {
                        continue;
                    }
                    let c = &comps[id];
                    let center = project(c.centroid) / ext;
                    let (mut min, mut max) = (center, center);
                    for &i in &c.verts {
                        let v = project(weld_pos[i]) / ext;
                        min = min.min(v);
                        max = max.max(v);
                    }
                    candidates.push(BackCandidate {
                        id,
                        center,
                        min,
                        max,
                        area: c.area,
                        leaf: comp_children[id].is_empty(),
                    });
                }
                for c in &candidates {
                    if c.has_arm_and_twin(&candidates) {
                        covers.push(c.id);
                    }
                }
            }
        }
        let mut kept_torso_kids: Vec<usize> = Vec::with_capacity(torso_kids.len());
        for &tk in &torso_kids {
            if tk == ch || comp_role_group[tk] != "limb" || !comp_children[tk].is_empty() {
                kept_torso_kids.push(tk);
                continue;
            }
            let tk_rel_area = comps[tk].area / total_struct_area.max(1e-9);
            let tk_has_twin = torso_kids.iter().any(|&sib| {
                if sib == tk || sib == ch || comp_role_group[sib] != "limb" {
                    return false;
                }
                let a_r = comps[tk].area.min(comps[sib].area)
                    / comps[tk].area.max(comps[sib].area).max(1e-9);
                let h_d = ((comps[tk].centroid - comps[sib].centroid).dot(up)).abs() / char_diag;
                let opp = if sym_frame.has_confident_plane {
                    let la = (comps[tk].centroid - sym_frame.plane_origin).dot(sym_frame.side_axis);
                    let lb = (comps[sib].centroid - sym_frame.plane_origin).dot(sym_frame.side_axis);
                    la * lb < 0.0 && la.abs() > 0.04 * char_diag
                } else {
                    false
                };
                opp && a_r >= 0.45 && h_d < 0.14
            });
            let near_neck = (comps[tk].centroid - head_sock).length() <= 0.14 * char_diag;
            let tk_y = comps[tk].centroid.dot(up);
            let between_th = head_ctr.dot(up) > torso_ctr_ref.dot(up) + 0.05 * char_diag
                && tk_y >= torso_ctr_ref.dot(up) + 0.02 * char_diag
                && tk_y <= head_ctr.dot(up) - 0.01 * char_diag;
            let on_midline = !sym_frame.has_confident_plane
                || (comps[tk].centroid - sym_frame.plane_origin)
                    .dot(sym_frame.side_axis)
                    .abs()
                    <= 0.08 * char_diag;
            let collar_like = !tk_has_twin
                && near_neck
                && between_th
                && on_midline
                && tk_rel_area < 0.12
                && (comps[tk].flatness < 0.42 || comps[tk].extent < 0.24 * char_diag);
            if collar_like || covers.contains(&tk) {
                comp_parent[tk] = None;
                comp_depth[tk] = usize::MAX;
                comps[tk].is_ornament = true;
                comps[tk].host_comp = Some(c_torso);
                for &wv in &comps[tk].verts {
                    is_struct_vert[wv] = false;
                }
                connected_comps.retain(|&x| x != tk);
                bfs_order.retain(|&x| x != tk);
                demoted_any = true;
            } else {
                kept_torso_kids.push(tk);
            }
        }
        comp_children[c_torso] = kept_torso_kids;

        if demoted_any {
            struct_verts.clear();
            for v in 0..n_weld {
                if is_struct_vert[v] {
                    struct_verts.push(v);
                }
            }
            // Transitively re-verify any ornament whose previous host was demoted
            for ci in 0..n_comps {
                if comps[ci].is_ornament {
                    let mut cur = comps[ci].host_comp;
                    let mut hops = 0usize;
                    while let Some(h) = cur {
                        if !comps[h].is_ornament {
                            break;
                        }
                        cur = comps[h].host_comp;
                        hops += 1;
                        if hops > n_comps {
                            cur = Some(c_torso);
                            break;
                        }
                    }
                    comps[ci].host_comp = cur.or(Some(c_torso));
                }
            }
        }
    }

    let structural_component_count = connected_comps.len();
    let ornament_component_count = comps.iter().filter(|c| c.is_ornament).count();

    let torso_ctr = comps[c_torso].centroid;
    let head_ctr = c_head
        .map(|h| comps[h].centroid)
        .unwrap_or(torso_ctr + up * (0.25 * char_diag));
    let body_vec = head_ctr - torso_ctr;
    let body_horiz = body_vec - up * body_vec.dot(up);
    let is_horizontal_body = body_horiz.length() >= 0.10 * char_diag;

    // Determine anterior hint from verified facial ornaments on `c_head` or horizontal body axis
    let seg_face_hint: Option<DVec3> = if is_horizontal_body {
        Some(body_horiz.normalize())
    } else if let Some(ch) = c_head {
        if let Some(ff) = host_facial[ch].face_forward {
            Some(ff)
        } else {
            let mut orn_c = DVec3::ZERO;
            let mut orn_n = 0usize;
            for oc in comps.iter() {
                if oc.is_ornament && oc.host_comp == Some(ch) && oc.extent < 0.16 * char_diag {
                    orn_c += oc.centroid;
                    orn_n += 1;
                }
            }
            if orn_n > 0 {
                let fd = (orn_c / (orn_n as f64)) - comps[ch].centroid;
                let fdh = fd - up * fd.dot(up);
                if fdh.length() > 1e-4 {
                    Some(fdh.normalize())
                } else {
                    None
                }
            } else {
                None
            }
        }
    } else {
        None
    };
    sym_frame.orient_with_hint(up, seg_face_hint);

    let (fwd_anat, side_axis) = if is_horizontal_body {
        let fh = body_horiz.normalize();
        if sym_frame.has_confident_plane && sym_frame.fwd_axis.dot(fh) > 0.55 {
            (sym_frame.fwd_axis, sym_frame.side_axis)
        } else {
            let sa = up.cross(fh).normalize();
            (fh, sa)
        }
    } else if sym_frame.has_confident_plane {
        (sym_frame.fwd_axis, sym_frame.side_axis)
    } else {
        let limb_pts: Vec<DVec3> = bfs_order
            .iter()
            .copied()
            .filter(|&c| c != c_torso && comp_role_group[c] == "limb")
            .map(|c| {
                let p = comps[c].centroid - torso_ctr;
                p - up * p.dot(up)
            })
            .collect();
        let (_, _, evecs) = pca_points(&limb_pts);
        let sa = (evecs[0] - up * evecs[0].dot(up)).normalize_or_zero();
        let sa = if sa.length_squared() > 0.25 { sa } else { DVec3::X };
        let mut fh = sa.cross(up).normalize();
        if let Some(hint) = seg_face_hint {
            if hint.dot(fh) < 0.0 {
                fh = -fh;
            }
        }
        (fh, sa)
    };

    // 5. Classify torso/spine limb subtrees (including multi-segment limbs like leg+boot and
    //    multi-segment tails like tail_base+tail_tip!) using unified `classify_appendages`!
    let top_limb_roots: Vec<usize> = bfs_order
        .iter()
        .copied()
        .filter(|&c| {
            comp_role_group[c] == "limb"
                && comp_parent[c]
                    .is_some_and(|p| matches!(comp_role_group[p].as_str(), "root" | "spine"))
        })
        .collect();

    let mut comp_assign_meta: Vec<Option<(f64, String, Option<String>, Vec<String>)>> =
        vec![None; n_comps];

    if !top_limb_roots.is_empty() {
        let mut app_cands: Vec<AppendageCandidate> = Vec::with_capacity(top_limb_roots.len());
        for &root_c in &top_limb_roots {
            // Walk entire subtree rooted at `root_c` so multi-segment legs/tails are scored as whole appendages!
            let mut sub_nodes = Vec::new();
            let mut sq = VecDeque::new();
            sq.push_back(root_c);
            while let Some(sc) = sq.pop_front() {
                sub_nodes.push(sc);
                for &kid in &comp_children[sc] {
                    sq.push_back(kid);
                }
            }
            let attach_pos = comp_socket_pos[root_c];
            let mut sub_area = 0.0f64;
            let mut sub_pos_sum = DVec3::ZERO;
            let mut sub_col_sum = DVec3::ZERO;
            let mut sub_low_up = f64::INFINITY;
            let mut sub_high_up = f64::NEG_INFINITY;
            let mut tip_pos = comps[root_c].centroid;
            let mut best_tip_d2 = -1.0f64;
            let max_sub_depth = sub_nodes
                .iter()
                .map(|&sc| comp_depth[sc])
                .max()
                .unwrap_or(comp_depth[root_c]);
            for &sc in &sub_nodes {
                let a = comps[sc].area.max(1e-9);
                sub_area += a;
                sub_pos_sum += comps[sc].centroid * a;
                sub_low_up = sub_low_up.min(comps[sc].bmin.dot(up));
                sub_high_up = sub_high_up.max(comps[sc].bmax.dot(up));
                if used_vertex_colors {
                    for &wv in &comps[sc].verts {
                        sub_col_sum += weld_color[wv] * weld_area[wv].max(1e-9);
                    }
                }
                if comp_depth[sc] == max_sub_depth {
                    for &wv in &comps[sc].sample_verts {
                        let d2 = (weld_pos[wv] - attach_pos).length_squared();
                        if d2 > best_tip_d2 {
                            best_tip_d2 = d2;
                            tip_pos = weld_pos[wv];
                        }
                    }
                }
            }
            let sub_centroid = if sub_area > 1e-12 {
                sub_pos_sum / sub_area
            } else {
                comps[root_c].centroid
            };
            let sub_color = if used_vertex_colors && sub_area > 1e-12 {
                Some(sub_col_sum / sub_area)
            } else {
                None
            };
            let sub_len = (tip_pos - attach_pos)
                .length()
                .max(comps[root_c].extent * 0.75);
            let approx_rad = (sub_area / (4.0 * std::f64::consts::PI)).sqrt();
            app_cands.push(AppendageCandidate {
                id: root_c,
                attach_pos,
                centroid: sub_centroid,
                tip_pos,
                lowest_up: sub_low_up,
                highest_up: sub_high_up,
                length: sub_len,
                median_radius: approx_rad,
                area: sub_area,
                mean_color: sub_color,
            });
        }

        let app_ctx = AppendageContext {
            up,
            fwd_axis: fwd_anat,
            side_axis,
            body_mid: 0.5 * (torso_ctr + head_ctr),
            root_pos: torso_ctr,
            head_pos: head_ctr,
            has_head_branch: c_head.is_some(),
            is_horizontal_body,
            floor_up: up_min,
            char_height: up_span,
            char_diag,
            thick_core: (comps[c_torso].extent * 0.55).max(0.15 * char_diag),
            anterior_axis_confidence: if c_head.is_some() { 0.94 } else { 0.50 },
            has_color_face_cue: seg_face_hint.is_some(),
            sym_frame,
        };
        let assignments = classify_appendages(&app_cands, &app_ctx);
        for a in assignments {
            comp_role_group[a.id] = a.role_group;
            comp_assign_meta[a.id] = Some((
                a.role_confidence,
                a.topology_role,
                a.uncertainty_reason,
                a.candidate_roles,
            ));
        }
    }

    // Propagate limb role_group & confidence down any multi-segment limb subtrees (e.g. leg -> boot, tail_0 -> tail_1)
    for &c in &bfs_order {
        if comp_role_group[c] == "limb" {
            if let Some(p) = comp_parent[c] {
                if matches!(
                    comp_role_group[p].as_str(),
                    "forelimb" | "hindlimb" | "wing" | "fin" | "tail" | "ear" | "branch" | "attachment"
                ) {
                    comp_role_group[c] = comp_role_group[p].clone();
                    if comp_assign_meta[c].is_none() {
                        comp_assign_meta[c] = comp_assign_meta[p].clone();
                    }
                }
            }
        }
    }

    // 6. Emit compact parent-first skeleton (`<= 26` joints) directly from component attachment graph
    let has_explicit_spine = bfs_order.iter().any(|&c| comp_role_group[c] == "spine");
    let ant_contacts: Vec<DVec3> = comp_children[c_torso]
        .iter()
        .copied()
        .filter(|&c| matches!(comp_role_group[c].as_str(), "head" | "forelimb"))
        .map(|c| comp_socket_pos[c])
        .collect();
    let post_contacts: Vec<DVec3> = comp_children[c_torso]
        .iter()
        .copied()
        .filter(|&c| matches!(comp_role_group[c].as_str(), "hindlimb" | "tail"))
        .map(|c| comp_socket_pos[c])
        .collect();

    let root_pos = if !post_contacts.is_empty() {
        let post_mean = post_contacts.iter().copied().sum::<DVec3>() / (post_contacts.len() as f64);
        torso_ctr.lerp(post_mean, 0.22)
    } else {
        torso_ctr
    };

    let mut final_joints: Vec<FinalJoint> = Vec::new();
    let mut branch_parent_branch: Vec<Option<usize>> = vec![None];
    let mut branch_role_group: Vec<String> = vec!["root".into()];
    let mut branch_tip_pos: Vec<DVec3> = vec![root_pos];
    let mut branch_geo_len: Vec<f64> = vec![0.0];

    final_joints.push(FinalJoint {
        id: "root".into(),
        parent_idx: None,
        position: root_pos,
        role: "root".into(),
        role_confidence: 0.96,
        topology_role: "root".into(),
        overridden: false,
        uncertainty_reason: None,
        candidate_roles: Vec::new(),
        branch_id: 0,
        is_tip: false,
        rest_front: None,
    });

    let synth_spine_joint = if !has_explicit_spine && !ant_contacts.is_empty() && !post_contacts.is_empty() {
        let ant_mean = ant_contacts.iter().copied().sum::<DVec3>() / (ant_contacts.len() as f64);
        let cand_spine = torso_ctr.lerp(ant_mean, 0.58);
        if (cand_spine - root_pos).length() >= min_bone_len {
            let jid = final_joints.len();
            final_joints.push(FinalJoint {
                id: "spine".into(),
                parent_idx: Some(0),
                position: cand_spine,
                role: "spine".into(),
                role_confidence: 0.94,
                topology_role: "spine".into(),
                overridden: false,
                uncertainty_reason: None,
                candidate_roles: Vec::new(),
                branch_id: 0,
                is_tip: false,
                rest_front: None,
            });
            Some(jid)
        } else {
            None
        }
    } else {
        None
    };

    let mut comp_end_joint: Vec<Option<usize>> = vec![None; n_comps];
    comp_end_joint[c_torso] = Some(0);
    let mut comp_branch_id: Vec<usize> = vec![0; n_comps];

    // Order non-torso components parent-first, then group rank, then deterministic spatial order
    let group_rank = |g: &str| -> usize {
        match g {
            "spine" => 0,
            "head" => 1,
            "forelimb" => 2,
            "hindlimb" => 3,
            "wing" => 4,
            "fin" => 5,
            "limb" => 6,
            "ear" => 7,
            "tail" => 8,
            "branch" => 9,
            _ => 10,
        }
    };
    let mut emit_order: Vec<usize> = bfs_order.iter().copied().filter(|&c| c != c_torso).collect();
    emit_order.sort_by(|&a, &b| {
        comp_depth[a]
            .cmp(&comp_depth[b])
            .then_with(|| group_rank(&comp_role_group[a]).cmp(&group_rank(&comp_role_group[b])))
            .then_with(|| {
                let ka = (comps[a].centroid - torso_ctr).dot(side_axis) * 10.0
                    + (comps[a].centroid - torso_ctr).dot(fwd_anat);
                let kb = (comps[b].centroid - torso_ctr).dot(side_axis) * 10.0
                    + (comps[b].centroid - torso_ctr).dot(fwd_anat);
                ka.total_cmp(&kb)
            })
    });

    // Store per-component chain skinning descriptors so Stage 5 weights every component cleanly!
    struct CompChainSkin {
        comp_id: usize,
        parent_j: usize,
        base_j: usize,
        mid_j: Option<usize>,
        tip_j: usize,
        s_mid: f64,
        d_map: HashMap<usize, f64>,
        l_geo: f64,
        is_solid_rigid: bool,
    }
    let mut comp_skins: Vec<CompChainSkin> = Vec::new();
    let mut branch_assign_meta: Vec<Option<(f64, String, Option<String>, Vec<String>)>> =
        vec![None]; // index 0 = root
    let mut role_counters: HashMap<String, usize> = HashMap::new();
    let mut emitted = vec![false; n_comps];
    emitted[c_torso] = true;

    for (idx_in_order, &c) in emit_order.iter().enumerate() {
        if emitted[c] {
            continue;
        }
        let Some(p_comp) = comp_parent[c] else {
            continue;
        };
        let Some(base_parent_j) = comp_end_joint[p_comp] else {
            continue;
        };
        let rem_after = emit_order[(idx_in_order + 1)..]
            .iter()
            .filter(|&&oc| !emitted[oc] && comp_parent[oc].is_none_or(|op| comp_role_group[op] != comp_role_group[oc]))
            .count();
        let reserve_for_remaining = rem_after * 2;
        if final_joints.len() >= MAX_FINAL_JOINTS {
            continue;
        }
        emitted[c] = true;

        let role_g = comp_role_group[c].clone();
        let parent_j = if p_comp == c_torso && matches!(role_g.as_str(), "head" | "forelimb") {
            synth_spine_joint.unwrap_or(base_parent_j)
        } else {
            base_parent_j
        };
        let parent_branch = final_joints[parent_j].branch_id;
        let br_id = branch_role_group.len();
        branch_parent_branch.push(Some(parent_branch));
        branch_role_group.push(role_g.clone());
        branch_assign_meta.push(comp_assign_meta[c].clone());
        comp_branch_id[c] = br_id;

        let count_idx = *role_counters.entry(role_g.clone()).or_insert(0);
        *role_counters.get_mut(&role_g).unwrap() += 1;

        match role_g.as_str() {
            "spine" => {
                let sp_id = if count_idx == 0 && synth_spine_joint.is_none() {
                    "spine".into()
                } else {
                    format!("spine_{}", count_idx + usize::from(synth_spine_joint.is_some()))
                };
                let sj = push_organic_joint(
                    &mut final_joints,
                    sp_id,
                    parent_j,
                    comps[c].centroid,
                    "spine",
                    br_id,
                    false,
                    min_bone_len,
                    up,
                );
                branch_tip_pos.push(final_joints[sj].position);
                branch_geo_len.push((final_joints[sj].position - final_joints[parent_j].position).length());
                comp_end_joint[c] = Some(sj);
                comp_skins.push(CompChainSkin {
                    comp_id: c,
                    parent_j,
                    base_j: sj,
                    mid_j: None,
                    tip_j: sj,
                    s_mid: 0.5,
                    d_map: HashMap::new(),
                    l_geo: 1.0,
                    is_solid_rigid: true,
                });
            }
            "head" => {
                // Solid head mass: pivot cleanly at neck-head junction (35% toward head centroid),
                // ZERO sub-branch splits across face corners!
                let neck_pos = comp_socket_pos[c];
                let head_pivot = neck_pos.lerp(comps[c].centroid, 0.35);
                let hj = push_organic_joint(
                    &mut final_joints,
                    "head".into(),
                    parent_j,
                    head_pivot,
                    "head",
                    br_id,
                    false,
                    min_bone_len,
                    up,
                );
                let mut tip_p = comps[c].centroid;
                if comp_children[c].is_empty() && final_joints.len() < MAX_FINAL_JOINTS {
                    // No ear children -> emit active `head_tip` at crown of head
                    let crown = comps[c]
                        .verts
                        .iter()
                        .copied()
                        .max_by(|&a, &b| weld_pos[a].dot(up).total_cmp(&weld_pos[b].dot(up)))
                        .map(|v| weld_pos[v])
                        .unwrap_or(comps[c].centroid + up * (0.4 * comps[c].extent));
                    let crown_tip = comps[c].centroid.lerp(crown, 0.85);
                    if (crown_tip - final_joints[hj].position).length() >= min_bone_len {
                        let tj = push_organic_joint(
                            &mut final_joints,
                            "head_tip".into(),
                            hj,
                            crown_tip,
                            "head_tip",
                            br_id,
                            true,
                            min_bone_len,
                            up,
                        );
                        tip_p = final_joints[tj].position;
                    }
                }
                branch_tip_pos.push(tip_p);
                branch_geo_len.push((tip_p - final_joints[parent_j].position).length());
                comp_end_joint[c] = Some(hj);
                comp_skins.push(CompChainSkin {
                    comp_id: c,
                    parent_j,
                    base_j: hj,
                    mid_j: None,
                    tip_j: hj,
                    s_mid: 0.5,
                    d_map: HashMap::new(),
                    l_geo: 1.0,
                    is_solid_rigid: true,
                });
            }
            _ => {
                // Collect maximal serial unbranched component chain (e.g. leg -> boot, tail_0 -> tail_1,
                // upper_arm -> forearm -> hand) into ONE unified anatomical branch & joint chain!
                let mut chain_comps = vec![c];
                let mut cur_seg = c;
                while comp_children[cur_seg].len() == 1 {
                    let nxt = comp_children[cur_seg][0];
                    if emitted[nxt] || comp_role_group[nxt] != role_g {
                        break;
                    }
                    emitted[nxt] = true;
                    comp_branch_id[nxt] = br_id;
                    chain_comps.push(nxt);
                    cur_seg = nxt;
                }

                let (base_id, base_role, mid_id, mid_role, tip_id, tip_role) = match role_g.as_str() {
                    "ear" => (
                        format!("ear_{count_idx}_base"),
                        "ear_base".to_string(),
                        format!("ear_{count_idx}_mid"),
                        "ear_mid".to_string(),
                        format!("ear_{count_idx}_tip"),
                        "ear_tip".to_string(),
                    ),
                    "tail" => (
                        if count_idx == 0 { "tail_base".into() } else { format!("tail_{count_idx}_base") },
                        "tail_base".to_string(),
                        if count_idx == 0 { "tail_mid".into() } else { format!("tail_{count_idx}_mid") },
                        "tail_mid".to_string(),
                        if count_idx == 0 { "tail_tip".into() } else { format!("tail_{count_idx}_tip") },
                        "tail_tip".to_string(),
                    ),
                    "forelimb" | "hindlimb" | "limb" => (
                        format!("{role_g}_{count_idx}_upper"),
                        format!("{role_g}_upper"),
                        format!("{role_g}_{count_idx}_lower"),
                        format!("{role_g}_lower"),
                        format!("{role_g}_{count_idx}_tip"),
                        format!("{role_g}_tip"),
                    ),
                    "wing" | "fin" | "branch" => (
                        format!("{role_g}_{count_idx}_base"),
                        format!("{role_g}_base"),
                        format!("{role_g}_{count_idx}_mid"),
                        format!("{role_g}_mid"),
                        format!("{role_g}_{count_idx}_tip"),
                        format!("{role_g}_tip"),
                    ),
                    _ => (
                        format!("attachment_{count_idx}_base"),
                        "attachment_base".to_string(),
                        format!("attachment_{count_idx}_mid"),
                        "attachment_mid".to_string(),
                        format!("attachment_{count_idx}_tip"),
                        "attachment_tip".to_string(),
                    ),
                };

                if chain_comps.len() == 1 {
                    let p_socket = comp_socket_pos[c];
                    let (pts, d_map, l_geo) = extract_component_centerline(
                        &comps[c],
                        &comp_attach_verts[c],
                        comps[p_comp].centroid,
                        p_socket,
                        weld_pos,
                        weld_area,
                        weld_adj,
                        char_diag,
                    );
                    let total_len: f64 = pts.windows(2).map(|w| (w[1] - w[0]).length()).sum();
                    let is_leaf = comp_children[c].is_empty();
                    let tip_p = if is_leaf {
                        *pts.last().unwrap_or(&comps[c].centroid)
                    } else {
                        comp_socket_pos[comp_children[c][0]]
                    };
                    let base_p = sample_polyline_at_frac(&pts, 0.06);

                    let bj = push_organic_joint(
                        &mut final_joints,
                        base_id,
                        parent_j,
                        base_p,
                        &base_role,
                        br_id,
                        false,
                        min_bone_len,
                        up,
                    );
                    let mut cur_p = bj;
                    let mut mid_j_opt = None;
                    let mut s_mid = 0.50f64;

                    if is_leaf
                        && total_len >= 0.13 * char_diag
                        && final_joints.len() + 2 + reserve_for_remaining <= MAX_FINAL_JOINTS
                    {
                        let knee_p = sample_polyline_knee_or_mid(&pts);
                        if (knee_p - final_joints[cur_p].position).length() >= min_bone_len
                            && (tip_p - knee_p).length() >= min_bone_len
                        {
                            let mj = push_organic_joint(
                                &mut final_joints,
                                mid_id,
                                cur_p,
                                knee_p,
                                &mid_role,
                                br_id,
                                false,
                                min_bone_len,
                                up,
                            );
                            let d_to_mid = (final_joints[mj].position - final_joints[bj].position).length();
                            let d_mid_tip = (tip_p - final_joints[mj].position).length();
                            s_mid = (d_to_mid / (d_to_mid + d_mid_tip).max(1e-6)).clamp(0.32, 0.68);
                            mid_j_opt = Some(mj);
                            cur_p = mj;
                        }
                    }

                    let tip_j = if is_leaf && final_joints.len() < MAX_FINAL_JOINTS {
                        push_organic_joint(
                            &mut final_joints,
                            tip_id,
                            cur_p,
                            tip_p,
                            &tip_role,
                            br_id,
                            true,
                            min_bone_len,
                            up,
                        )
                    } else {
                        cur_p
                    };

                    branch_tip_pos.push(final_joints[tip_j].position);
                    branch_geo_len.push(l_geo);
                    comp_end_joint[c] = Some(if is_leaf { tip_j } else { bj });
                    comp_skins.push(CompChainSkin {
                        comp_id: c,
                        parent_j,
                        base_j: bj,
                        mid_j: mid_j_opt,
                        tip_j,
                        s_mid,
                        d_map,
                        l_geo,
                        is_solid_rigid: false,
                    });
                } else {
                    // Multi-segment serial chain (`chain_comps.len() >= 2`): emit ONE unified branch!
                    let mut seg_pts: Vec<Vec<DVec3>> = Vec::with_capacity(chain_comps.len());
                    let mut seg_dmaps: Vec<HashMap<usize, f64>> = Vec::with_capacity(chain_comps.len());
                    let mut seg_lgeo: Vec<f64> = Vec::with_capacity(chain_comps.len());
                    let mut seg_lens: Vec<f64> = Vec::with_capacity(chain_comps.len());
                    for (k, &sc) in chain_comps.iter().enumerate() {
                        let seg_parent = if k == 0 { p_comp } else { chain_comps[k - 1] };
                        let (pts_k, dmap_k, lgeo_k) = extract_component_centerline(
                            &comps[sc],
                            &comp_attach_verts[sc],
                            comps[seg_parent].centroid,
                            comp_socket_pos[sc],
                            weld_pos,
                            weld_area,
                            weld_adj,
                            char_diag,
                        );
                        let plen: f64 = pts_k.windows(2).map(|w| (w[1] - w[0]).length()).sum();
                        seg_lens.push(plen.max(lgeo_k).max(1e-5));
                        seg_pts.push(pts_k);
                        seg_dmaps.push(dmap_k);
                        seg_lgeo.push(lgeo_k);
                    }
                    let total_chain_len: f64 = seg_lens.iter().sum::<f64>().max(1e-5);
                    let last_c = *chain_comps.last().unwrap();
                    let last_is_leaf = comp_children[last_c].is_empty();
                    let base_p = sample_polyline_at_frac(&seg_pts[0], 0.06);
                    let tip_p = if last_is_leaf {
                        *seg_pts.last().unwrap().last().unwrap_or(&comps[last_c].centroid)
                    } else {
                        comp_socket_pos[comp_children[last_c][0]]
                    };

                    // Pick the intermediate component socket closest to mid-chain if it sits in [0.26, 0.76]
                    // (e.g. 2-segment tail or thigh+shin); otherwise place the knee inside the main shaft `c0`
                    // (e.g. long leg + compact distal boot!)
                    let mut cum = 0.0f64;
                    let mut best_socket_split: Option<(usize, f64)> = None;
                    for k in 1..chain_comps.len() {
                        cum += seg_lens[k - 1];
                        let frac = cum / total_chain_len;
                        if (0.26..=0.76).contains(&frac) {
                            let err = (frac - 0.50).abs();
                            if best_socket_split.is_none_or(|(_, be)| err < be) {
                                best_socket_split = Some((k, err));
                            }
                        }
                    }
                    let mut mid_at_socket = best_socket_split.map(|(k, _)| k);
                    let mut mid_p = if let Some(sk) = mid_at_socket {
                        comp_socket_pos[chain_comps[sk]]
                    } else {
                        sample_polyline_knee_or_mid(&seg_pts[0])
                    };

                    let bj = push_organic_joint(
                        &mut final_joints,
                        base_id,
                        parent_j,
                        base_p,
                        &base_role,
                        br_id,
                        false,
                        min_bone_len,
                        up,
                    );
                    if (mid_p - final_joints[bj].position).length() < min_bone_len
                        || (tip_p - mid_p).length() < min_bone_len
                    {
                        let fallback_mid = final_joints[bj].position.lerp(tip_p, 0.48);
                        if (fallback_mid - final_joints[bj].position).length() >= min_bone_len
                            && (tip_p - fallback_mid).length() >= min_bone_len
                        {
                            mid_p = fallback_mid;
                            mid_at_socket = None;
                        }
                    }
                    let mut cur_p = bj;
                    let mut mid_j_opt = None;
                    let mut s_mid_c0 = 0.50f64;
                    if final_joints.len() + 2 + reserve_for_remaining <= MAX_FINAL_JOINTS
                        && (mid_p - final_joints[cur_p].position).length() >= min_bone_len
                        && (tip_p - mid_p).length() >= min_bone_len
                    {
                        let mj = push_organic_joint(
                            &mut final_joints,
                            mid_id,
                            cur_p,
                            mid_p,
                            &mid_role,
                            br_id,
                            false,
                            min_bone_len,
                            up,
                        );
                        if mid_at_socket.is_none() {
                            let c0_end = comp_socket_pos[chain_comps[1]];
                            let d1 = (final_joints[mj].position - final_joints[bj].position).length();
                            let d2 = (c0_end - final_joints[mj].position).length();
                            s_mid_c0 = (d1 / (d1 + d2).max(1e-6)).clamp(0.32, 0.72);
                        }
                        mid_j_opt = Some(mj);
                        cur_p = mj;
                    }
                    let tip_j = if final_joints.len() < MAX_FINAL_JOINTS {
                        push_organic_joint(
                            &mut final_joints,
                            tip_id,
                            cur_p,
                            tip_p,
                            &tip_role,
                            br_id,
                            last_is_leaf,
                            min_bone_len,
                            up,
                        )
                    } else {
                        cur_p
                    };

                    let total_lgeo: f64 = seg_lgeo.iter().sum();
                    branch_tip_pos.push(final_joints[tip_j].position);
                    branch_geo_len.push(total_lgeo);
                    for &sc in &chain_comps {
                        comp_end_joint[sc] = Some(tip_j);
                    }

                    let n_segs = chain_comps.len();
                    for (k, ((&sc, d_map), l_geo)) in chain_comps
                        .iter()
                        .zip(seg_dmaps.into_iter())
                        .zip(seg_lgeo.into_iter())
                        .enumerate()
                    {
                        let is_last = k + 1 == n_segs;
                        if let Some(split_k) = mid_at_socket {
                            let mid_or_base = mid_j_opt.unwrap_or(bj);
                            if k < split_k {
                                let p_j = if k == 0 { parent_j } else { bj };
                                let t_j = if k + 1 == split_k { mid_or_base } else { bj };
                                comp_skins.push(CompChainSkin {
                                    comp_id: sc,
                                    parent_j: p_j,
                                    base_j: bj,
                                    mid_j: None,
                                    tip_j: t_j,
                                    s_mid: 0.5,
                                    d_map,
                                    l_geo,
                                    is_solid_rigid: false,
                                });
                            } else {
                                let p_j = if k == split_k { bj } else { mid_or_base };
                                let t_j = if is_last { tip_j } else { mid_or_base };
                                comp_skins.push(CompChainSkin {
                                    comp_id: sc,
                                    parent_j: p_j,
                                    base_j: mid_or_base,
                                    mid_j: None,
                                    tip_j: t_j,
                                    s_mid: 0.5,
                                    d_map,
                                    l_geo,
                                    is_solid_rigid: false,
                                });
                            }
                        } else if k == 0 {
                            let mid_or_base = mid_j_opt.unwrap_or(bj);
                            comp_skins.push(CompChainSkin {
                                comp_id: sc,
                                parent_j,
                                base_j: bj,
                                mid_j: mid_j_opt,
                                tip_j: mid_or_base,
                                s_mid: s_mid_c0,
                                d_map,
                                l_geo,
                                is_solid_rigid: false,
                            });
                        } else {
                            let mid_or_base = mid_j_opt.unwrap_or(bj);
                            let t_j = if is_last { tip_j } else { mid_or_base };
                            comp_skins.push(CompChainSkin {
                                comp_id: sc,
                                parent_j: mid_or_base,
                                base_j: mid_or_base,
                                mid_j: None,
                                tip_j: t_j,
                                s_mid: 0.5,
                                d_map,
                                l_geo,
                                is_solid_rigid: false,
                            });
                        }
                    }
                }
            }
        }
    }

    let n_joints = final_joints.len();
    let n_branches = branch_role_group.len();
    if n_joints < 4 {
        return Ok(abstained(
            source_digest,
            "insufficient_limb_topology",
            json!({ "joint_count": n_joints }),
        ));
    }

    // Stamp segmented confidence scores using exact per-branch `classify_appendages` metadata
    // (preserving high confidence on clear multi-part rigs AND honest uncertainty on ambiguous branches!)
    for fj in &mut final_joints {
        if fj.branch_id == 0 {
            continue;
        }
        if let Some((conf, ref topo, ref uncert, ref cands)) = branch_assign_meta[fj.branch_id] {
            fj.role_confidence = conf;
            fj.topology_role = topo.clone();
            fj.uncertainty_reason = uncert.clone();
            fj.candidate_roles = cands.clone();
            continue;
        }
        let fam = role_family(&fj.role);
        fj.topology_role = default_topology_role(&fj.role).into();
        fj.role_confidence = match fam {
            "head" => 0.95,
            "ear" => 0.92,
            "forelimb" | "hindlimb" => 0.90,
            "tail" => 0.88,
            "spine" => 0.92,
            "attachment" => 0.78,
            "limb" => 0.56,
            _ => 0.50,
        };
        if fj.role_confidence < 0.65 {
            fj.uncertainty_reason = Some("segmented_appendage_role_ambiguous".into());
            fj.candidate_roles = vec![
                "forelimb".into(),
                "hindlimb".into(),
                "wing".into(),
                "fin".into(),
                "tail".into(),
                "branch".into(),
            ];
        }
    }
    let (applied_role_overrides, ignored_role_overrides) =
        apply_role_overrides(&mut final_joints, &mut branch_role_group, role_overrides);
    let seg_anterior_conf = if let Some(ch) = c_head {
        if host_facial[ch].has_eye_pair { 0.96 } else { 0.92 }
    } else {
        0.50
    };

    // Build branch allowed masks (self + ancestors; mathematically 0.0000 cross-limb leak!)
    let mut allowed_mask: Vec<u64> = vec![0u64; n_branches];
    for br in 0..n_branches {
        let mut mask = 0u64;
        let mut cur_b = Some(br);
        while let Some(ab) = cur_b {
            for (j, fj) in final_joints.iter().enumerate() {
                if fj.branch_id == ab {
                    mask |= 1u64 << j;
                }
            }
            cur_b = branch_parent_branch[ab];
        }
        allowed_mask[br] = mask;
    }

    let mut branch_of_weld = vec![0usize; n_weld];
    for &c in connected_comps.iter() {
        let br = comp_branch_id[c];
        for &wv in &comps[c].verts {
            branch_of_weld[wv] = br;
        }
    }

    // 7. Smooth per-component skin weighting (ZERO cross-component bleed!)
    let mut w_seed = vec![0.0f64; n_weld * n_joints];
    let mut alpha = vec![0.25f64; n_weld];
    let mut w_cur = vec![0.0f64; n_weld * n_joints];
    let mut rigid_host_comps = vec![false; n_comps];

    // 7a. Torso component (`c_torso`): smooth blend strictly along `root -> spine` (or 100% `root`)
    if let Some(sp_j) = synth_spine_joint {
        let r_pos = final_joints[0].position;
        let s_pos = final_joints[sp_j].position;
        for &wv in &comps[c_torso].verts {
            let (t, _) = closest_point_on_segment(weld_pos[wv], r_pos, s_pos);
            let u = ((t - 0.15) / 0.70).clamp(0.0, 1.0);
            let s = u * u * (3.0 - 2.0 * u);
            let off = wv * n_joints;
            w_seed[off] = 1.0 - s;
            w_seed[off + sp_j] = s;
            alpha[wv] = if (0.12..=0.88).contains(&t) { 0.08 } else { 0.35 };
        }
        let torso_mask = (1u64 << 0) | (1u64 << sp_j);
        diffuse_component_weights(
            &comps[c_torso].verts,
            c_torso,
            comp_of,
            weld_adj,
            &w_seed,
            &alpha,
            torso_mask,
            n_joints,
            min_edge_w,
            18,
            &mut w_cur,
        );
    } else {
        rigid_host_comps[c_torso] = true;
        for &wv in &comps[c_torso].verts {
            w_cur[wv * n_joints] = 1.0;
        }
    }

    // 7b. Head, internal spine, and every appendage component!
    for cs in &comp_skins {
        let c = cs.comp_id;
        if cs.is_solid_rigid {
            // Solid head (or internal spine block): 100% rigid on its own bone -> ZERO facial shearing!
            rigid_host_comps[c] = true;
            for &wv in &comps[c].verts {
                w_cur[wv * n_joints + cs.base_j] = 1.0;
            }
            continue;
        }
        // Appendage component: smooth geodesic arc-length skinning strictly inside `comp`!
        let mut comp_mask = (1u64 << cs.parent_j) | (1u64 << cs.base_j) | (1u64 << cs.tip_j);
        if let Some(mj) = cs.mid_j {
            comp_mask |= 1u64 << mj;
        }
        let inv_l = 1.0 / cs.l_geo.max(1e-6);
        for &wv in &comps[c].verts {
            let s = (cs.d_map.get(&wv).copied().unwrap_or(0.0) * inv_l).clamp(0.0, 1.0);
            let off = wv * n_joints;
            if let Some(mj) = cs.mid_j {
                if s < 0.14 {
                    // Soft socket anchor into parent so limb never detaches or pinches
                    let u = (s / 0.14).clamp(0.0, 1.0);
                    let sm = u * u * (3.0 - 2.0 * u);
                    let p_w = 0.18 * (1.0 - sm);
                    w_seed[off + cs.parent_j] = p_w;
                    w_seed[off + cs.base_j] = 1.0 - p_w;
                    alpha[wv] = 0.16;
                } else {
                    // Smooth bend across `s_mid` window `[s_mid - 0.16, s_mid + 0.16]`
                    let w_lo = (cs.s_mid - 0.16).max(0.14);
                    let w_hi = (cs.s_mid + 0.16).min(0.84);
                    let u_m = ((s - w_lo) / (w_hi - w_lo).max(0.05)).clamp(0.0, 1.0);
                    let sm_m = u_m * u_m * (3.0 - 2.0 * u_m);
                    // Gentle distal tip blend over `[0.82, 1.0]`
                    let u_t = ((s - 0.82) / 0.18).clamp(0.0, 1.0);
                    let tip_w = if cs.tip_j != mj {
                        0.40 * (u_t * u_t * (3.0 - 2.0 * u_t))
                    } else {
                        0.0
                    };
                    w_seed[off + cs.base_j] = (1.0 - sm_m) * (1.0 - tip_w);
                    w_seed[off + mj] = sm_m * (1.0 - tip_w);
                    if cs.tip_j != mj {
                        w_seed[off + cs.tip_j] = tip_w;
                    }
                    alpha[wv] = if (w_lo..=w_hi).contains(&s) || s > 0.80 {
                        0.08
                    } else {
                        0.32
                    };
                }
            } else if s < 0.14 {
                if cs.parent_j != cs.base_j {
                    let u = (s / 0.14).clamp(0.0, 1.0);
                    let sm = u * u * (3.0 - 2.0 * u);
                    let p_w = 0.18 * (1.0 - sm);
                    w_seed[off + cs.parent_j] = p_w;
                    w_seed[off + cs.base_j] = 1.0 - p_w;
                    alpha[wv] = 0.16;
                } else {
                    w_seed[off + cs.base_j] = 1.0;
                    alpha[wv] = 0.34;
                }
            } else {
                let u_t = ((s - 0.80) / 0.20).clamp(0.0, 1.0);
                let tip_w = if cs.tip_j != cs.base_j {
                    0.40 * (u_t * u_t * (3.0 - 2.0 * u_t))
                } else {
                    0.0
                };
                w_seed[off + cs.base_j] = 1.0 - tip_w;
                if cs.tip_j != cs.base_j {
                    w_seed[off + cs.tip_j] = tip_w;
                }
                alpha[wv] = if s > 0.78 { 0.10 } else { 0.34 };
            }
        }
        diffuse_component_weights(
            &comps[c].verts,
            c,
            comp_of,
            weld_adj,
            &w_seed,
            &alpha,
            comp_mask,
            n_joints,
            min_edge_w,
            18,
            &mut w_cur,
        );
    }

    // 8. Bind ALL detached ornaments (eyeballs, pupils, wink, smile, pom-pom) & curved linings (ear lining)
    // strictly against their verified structural host component!
    let ornament_bound_rigidly_count = bind_ornaments_to_hosts(
        &*comps,
        comp_of,
        weld_pos,
        weld_adj,
        &*struct_verts,
        n_joints,
        char_diag,
        &rigid_host_comps,
        &mut w_cur,
    );

    finalize_organic_rig(
        source_digest,
        meshes,
        weld_of,
        weld_pos,
        up,
        char_diag,
        n_weld,
        total_verts,
        total_tris,
        weld_eps,
        g_min,
        g_max,
        structural_component_count,
        ornament_component_count,
        ornament_bound_rigidly_count,
        &*is_struct_vert,
        &*struct_verts,
        &branch_of_weld,
        &allowed_mask,
        &branch_role_group,
        &branch_tip_pos,
        &branch_geo_len,
        &final_joints,
        &w_cur,
        used_vertex_colors,
        seg_anterior_conf,
        applied_role_overrides,
        ignored_role_overrides,
        None,
    )
}


fn outside_attachment(root:DVec3, attachment:DVec3, tip:DVec3)->bool {
    let delta=tip-attachment;
    let outward=attachment-root;
    delta.dot(outward) >= 0.0 && delta.length_squared()>1e-16
}

#[cfg(test)]
#[test]
fn torso_return_cannot_confirm_a_face_by_colour(){
    let origin=DVec3::ZERO;
    let shoulder=DVec3::new(0.12,0.24,0.0);
    assert!(!outside_attachment(origin,shoulder,shoulder*0.25));
    assert!(outside_attachment(origin,shoulder,shoulder*1.9));
}

fn opposed_high_tips(a: DVec3, b: DVec3, center: DVec3, up: DVec3, span: f64) -> bool {
    let h = (a - center).dot(up);
    let k = (b - center).dot(up);
    if h.min(k) <= 0.0 || (h - k).abs() > 0.125 * span {
        return false;
    }
    let left = a - center - up * h;
    let right = b - center - up * k;
    let shorter = left.length().min(right.length());
    shorter >= 0.12 * span
        && shorter >= 0.58 * left.length().max(right.length())
        && left.dot(right) < -0.72 * left.length() * right.length()
}

#[test]
fn swept_crest_pair_is_not_an_isolated_head() {
    for angle in [0.0, 1.7, -2.4] {
        let turn = glam::DQuat::from_rotation_y(angle);
        let crest = turn * DVec3::new(0.36, 0.52, 0.10);
        let other = turn * DVec3::new(-0.41, 0.46, -0.04);
        assert!(opposed_high_tips(crest, other, DVec3::ZERO, DVec3::Y, 2.0));
        assert!(!opposed_high_tips(crest, -crest, DVec3::ZERO, DVec3::Y, 2.0));
        assert!(!opposed_high_tips(crest, 0.9 * crest, DVec3::ZERO, DVec3::Y, 2.0));
    }
}

// Work in the face-aligned frame, normalized by the torso half extents.
// Only treat a paired back covering as decoration when two independent
// reaching branches are still present. A single tail or extended wing
// is insufficient evidence. Never demote an articulated chain.
struct BackCandidate {
    id: usize,
    center: DVec3,
    min: DVec3,
    max: DVec3,
    area: f64,
    leaf: bool,
}

impl BackCandidate {
    fn is_cover(&self) -> bool {
        self.leaf
            && (0.16..=1.02).contains(&self.center.x.abs())
            && self.center.y.abs() < 0.60
            && self.center.z < -0.42
            && self.center.z > -1.46
            && self.min.z > -2.05
            && self.max.z <= 0.15
            && self.max.z >= -1.04
            && self.max.y - self.min.y >= 0.60
            && self.max.x - self.min.x >= 0.44
            && self.min.x.abs().max(self.max.x.abs()) < 1.48
            && self.min.y > -1.03
            && self.max.y < 1.20
    }

    fn has_arm_and_twin(&self, candidates: &[Self]) -> bool {
        let reach = |side: f64| {
            candidates.iter().any(|c| {
                c.center.x * side > 0.98
                    && c.center.z > -0.30
                    && c.center.y.abs() < 0.70
                    && c.max.x.abs().max(c.min.x.abs()) > 1.30
            })
        };
        self.is_cover()
            && reach(1.0)
            && reach(-1.0)
            && candidates.iter().any(|other| {
                other.id != self.id
                    && other.is_cover()
                    && other.center.x * self.center.x < 0.0
                    && (other.center.x + self.center.x).abs() < 0.24
                    && (other.center.y - self.center.y).abs() < 0.18
                    && (other.center.z - self.center.z).abs() < 0.22
                    && other.area.min(self.area) > 0.60 * other.area.max(self.area)
            })
    }
}

#[cfg(test)]
#[test]
fn paired_cover_requires_competing_limbs_and_bounded_extent() {
    let branch = |id, x, y, z| {
        let center = DVec3::new(x, y, z);
        let half = DVec3::new(0.43, 0.55, 0.32);
        BackCandidate {
            id,
            center,
            min: center - half,
            max: center + half,
            area: 1.0,
            leaf: true,
        }
    };
    let mut c = [
        branch(0, 0.65, 0.01, -0.75),
        branch(1, -0.65, 0.02, -0.75),
        branch(2, 1.2, 0.1, 0.05),
        branch(3, -1.2, 0.1, 0.05),
    ];
    assert!(c[0].has_arm_and_twin(&c) && c[1].has_arm_and_twin(&c));
    assert!(!c[2].has_arm_and_twin(&c));
    assert!(!c[0].has_arm_and_twin(&c[..3]));
    assert!(!c[0].has_arm_and_twin(&c[2..]));
    c[1].min.x = -1.7;
    assert!(!c[0].has_arm_and_twin(&c));
    c[1] = branch(1, -0.65, 0.02, -0.75);
    c[1].leaf = false;
    assert!(!c[0].has_arm_and_twin(&c));
    assert!(!branch(4, 0.0, 0.0, -1.0).is_cover());
    assert!(!branch(5, 0.7, -0.7, -0.6).is_cover());
}

fn nested_face_plate(shell: DVec3, panel: DVec3, offset: DVec3, protrusion: f64) -> bool {
    if shell.min_element() <= 1e-9 {
        return false;
    }
    let size = panel / shell;
    let delta = offset / shell;
    size.x >= 0.52
        && size.y >= 0.45
        && (size + delta.abs()).x <= 1.12
        && (size + delta.abs()).y <= 1.12
        && delta.x.abs() < 0.18
        && delta.y.abs() < 0.35
        && (0.0..0.75).contains(&delta.z)
        && (0.85..=1.40).contains(&(size.z + delta.z))
        && size.z - delta.z < 0.95
        && protrusion < 0.45 * shell.z
}

#[cfg(test)]
#[test]
fn face_plate_is_nested_and_anterior_not_a_separate_skull() {
    let shell = DVec3::new(0.27, 0.19, 0.21);
    let plate = shell * DVec3::new(0.8, 0.7, 0.83);
    let front = DVec3::Z * 0.064;
    assert!(nested_face_plate(shell, plate, front, 0.03));
    assert!(!nested_face_plate(shell, plate, -front, 0.03));
    assert!(!nested_face_plate(shell, plate, front + DVec3::Y * 0.17, 0.03));
    assert!(!nested_face_plate(shell, plate, front * 3.0, 0.20));
    assert!(!nested_face_plate(shell, plate * 0.20, front, 0.03));
    assert!(!nested_face_plate(DVec3::ZERO, plate, front, 0.03));
}

