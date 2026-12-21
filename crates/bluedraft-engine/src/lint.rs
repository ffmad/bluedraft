//! Multi-frame animated regression linter (`bluedraft lint`).
//!
//! Combines exact 3D triangle-crossing + oriented-face containment penetration depth (`mm`),
//! static BVH reuse across frames, loop-order-invariant UV quality checks, topology- and
//! camera-bound baseline regression diffing, highlighted Jolteon defect crops, and
//! non-blocking `--fail-on` exit control.

use crate::digest::{sha256_hex, Sha256};
use crate::mesh::{glob_matches, meshes_penetration, TriMesh};
use crate::sample::{AnimatedGlb, EvaluatedNodeMesh, EvaluatedPrimitiveUv, Sampler};
use crate::scene_sample::yup_point_to_zup;
use anyhow::{bail, ensure, Context, Result};
use glam::{DVec2, DVec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

pub const LINT_REPORT_SCHEMA: &str = "bluedraft.lint_report.v1";
pub const LINT_BASELINE_SCHEMA: &str = "bluedraft.lint_baseline.v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LintSeverity {
    Error,
    Warning,
    Advisory,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FailOnMode {
    Never,
    Error,
    Warning,
}

impl FailOnMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "never" | "none" | "off" => Ok(Self::Never),
            "error" | "errors" => Ok(Self::Error),
            "warning" | "warnings" | "warn" | "any" => Ok(Self::Warning),
            other => bail!("unsupported --fail-on mode {other:?} (expected never|error|warning)"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FindingStatus {
    New,
    Worse,
    Existing,
}

fn default_approved_max_mm() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApprovedContact {
    pub pair_a: String,
    pub pair_b: String,
    /// Hard upper bound on approved penetration depth in millimeters.
    #[serde(default = "default_approved_max_mm")]
    pub max_depth_mm: f64,
    /// Optional cap on deepening relative to the first sampled frame (mm).
    /// Absent initial contact on frame 0 is treated as `0.0 mm`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_deepening_mm: Option<f64>,
    /// Whether this rule is allowed to approve a contact that did NOT exist on the first frame.
    /// Defaults to `false` so separated pairs that later collide are never silently approved.
    #[serde(default)]
    pub allow_new_contact: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl ApprovedContact {
    pub fn matches_pair(&self, a: &EvaluatedNodeMesh, b: &EvaluatedNodeMesh) -> bool {
        let m = |pat: &str, n: &EvaluatedNodeMesh| {
            glob_matches(pat, &n.stable_node_id) || glob_matches(pat, &n.node_name)
        };
        (m(&self.pair_a, a) && m(&self.pair_b, b)) || (m(&self.pair_a, b) && m(&self.pair_b, a))
    }
}

/// Camera pose in canonical glTF `+Y` world coordinates used for camera-bound baselines and crops.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LintCamera {
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub fov_deg: f64,
}

impl LintCamera {
    pub fn parse_csv(spec: &str) -> Result<Self> {
        let vals: Vec<f64> = spec
            .split(',')
            .map(|s| s.trim().parse::<f64>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .with_context(|| format!("invalid --camera {spec:?}; expected ex,ey,ez,tx,ty,tz,fov"))?;
        ensure!(
            vals.len() == 7 && vals.iter().all(|v| v.is_finite()),
            "--camera must have 7 finite numbers: ex,ey,ez,tx,ty,tz,fov"
        );
        ensure!(
            vals[6] > 1.0 && vals[6] < 179.0,
            "--camera fov must be in (1, 179) degrees"
        );
        Ok(Self {
            eye: [vals[0], vals[1], vals[2]],
            target: [vals[3], vals[4], vals[5]],
            fov_deg: vals[6],
        })
    }

    pub fn digest(&self) -> String {
        let mut h = Sha256::new();
        h.update(b"lint-cam-v1:");
        for v in self
            .eye
            .iter()
            .chain(self.target.iter())
            .chain(std::iter::once(&self.fov_deg))
        {
            let q = quantize_coord(*v);
            h.update(&q.to_le_bytes());
        }
        h.finish_hex()[..16].to_string()
    }
}

#[derive(Debug, Clone)]
pub struct LintOptions {
    pub clip: Option<String>,
    pub frames: Vec<i64>,
    pub fps_num: u32,
    pub fps_den: u32,
    /// Minimum penetration depth in millimeters before flagging a collision/containment.
    pub contact_tol_mm: f64,
    /// Tolerance in millimeters for rest-contact deepening when `approved_contacts` specifies none.
    pub deepen_tol_mm: f64,
    /// Area-weighted P95 anisotropic UV stretch threshold (warning).
    pub uv_stretch_p95_warn: f64,
    /// Peak anisotropic UV stretch threshold (warning).
    pub uv_stretch_max_warn: f64,
    /// Area-weighted P95 / P5 texel density ratio threshold (warning).
    pub uv_density_ratio_warn: f64,
    pub approved_contacts: Vec<ApprovedContact>,
    pub camera: Option<LintCamera>,
    pub baseline: Option<LintBaseline>,
    pub crops_dir: Option<PathBuf>,
    pub max_crops: usize,
    pub fail_on: FailOnMode,
    pub check_uvs: bool,
}

impl Default for LintOptions {
    fn default() -> Self {
        Self {
            clip: None,
            frames: vec![0],
            fps_num: 30,
            fps_den: 1,
            contact_tol_mm: 0.20,
            deepen_tol_mm: 0.25,
            uv_stretch_p95_warn: 4.0,
            uv_stretch_max_warn: 8.0,
            uv_density_ratio_warn: 4.0,
            approved_contacts: Vec::new(),
            camera: None,
            baseline: None,
            crops_dir: None,
            max_crops: 8,
            fail_on: FailOnMode::Never,
            check_uvs: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LintFinding {
    pub fingerprint: String,
    pub severity: LintSeverity,
    pub status: FindingStatus,
    pub category: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    pub target_a: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_b: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depth_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_lb_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_ub_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds_inconclusive: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metric_value: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metric_unit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location_m: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aabb_min_m: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aabb_max_m: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crossing_tris: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contained_verts: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub affected_tris: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crop_path: Option<String>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineEntry {
    pub fingerprint: String,
    pub severity: LintSeverity,
    pub category: String,
    pub target_a: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_b: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_value: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LintBaseline {
    pub schema: String,
    pub topology_digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_name: Option<String>,
    pub fps_num: u32,
    pub fps_den: u32,
    pub frames: Vec<i64>,
    #[serde(default)]
    pub policy_digest: String,
    pub entries: Vec<BaselineEntry>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LintStats {
    pub frames_evaluated: usize,
    pub mesh_nodes: usize,
    pub static_nodes: usize,
    pub dynamic_nodes: usize,
    pub static_bvh_reuses: usize,
    pub pair_checks: usize,
    pub approved_contacts_matched: usize,
    pub uv_primitives_checked: usize,
    pub crops_rendered: usize,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LintReport {
    pub schema: String,
    pub glb_path: String,
    pub glb_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_name: Option<String>,
    pub fps_num: u32,
    pub fps_den: u32,
    pub frames: Vec<i64>,
    pub topology_digest: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_digest: Option<String>,
    pub policy_digest: String,
    pub baseline_used: bool,
    pub baseline_topology_changed: bool,
    pub baseline_camera_changed: bool,
    pub baseline_incompatible: bool,
    pub baseline_suppression_disabled: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub baseline_mismatch_reasons: Vec<String>,
    pub fail_on: FailOnMode,
    pub should_fail: bool,
    pub total_findings: usize,
    pub new_findings: usize,
    pub worse_findings: usize,
    pub existing_findings: usize,
    pub new_or_worse_errors: usize,
    pub new_or_worse_warnings: usize,
    pub advisory_findings: usize,
    pub stats: LintStats,
    pub findings: Vec<LintFinding>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crops_manifest: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub crop_warnings: Vec<String>,
}

impl LintReport {
    /// Build a topology-, camera-, timeline-, and policy-bound baseline snapshot from this lint run.
    pub fn to_baseline(&self) -> LintBaseline {
        let entries = self
            .findings
            .iter()
            .filter(|f| f.category != "baseline_mismatch")
            .map(|f| BaselineEntry {
                fingerprint: f.fingerprint.clone(),
                severity: f.severity,
                category: f.category.clone(),
                target_a: f.target_a.clone(),
                target_b: f.target_b.clone(),
                frame: f.frame,
                depth_mm: f.depth_mm,
                metric_value: f.metric_value,
            })
            .collect();
        LintBaseline {
            schema: LINT_BASELINE_SCHEMA.to_string(),
            topology_digest: self.topology_digest.clone(),
            camera_digest: self.camera_digest.clone(),
            clip_name: self.clip_name.clone(),
            fps_num: self.fps_num,
            fps_den: self.fps_den,
            frames: self.frames.clone(),
            policy_digest: self.policy_digest.clone(),
            entries,
        }
    }
}

fn compute_policy_digest(opts: &LintOptions) -> String {
    let mut h = Sha256::new();
    h.update(b"lint-policy-v1:");
    for v in [
        opts.contact_tol_mm,
        opts.deepen_tol_mm,
        opts.uv_stretch_p95_warn,
        opts.uv_stretch_max_warn,
        opts.uv_density_ratio_warn,
    ] {
        h.update(&quantize_coord(v).to_le_bytes());
    }
    h.update(&[u8::from(opts.check_uvs)]);
    let mut rules: Vec<(String, String, i64, Option<i64>, bool)> = opts
        .approved_contacts
        .iter()
        .map(|r| {
            let (a, b) = if r.pair_a <= r.pair_b {
                (r.pair_a.clone(), r.pair_b.clone())
            } else {
                (r.pair_b.clone(), r.pair_a.clone())
            };
            (
                a,
                b,
                quantize_coord(r.max_depth_mm),
                r.max_deepening_mm.map(quantize_coord),
                r.allow_new_contact,
            )
        })
        .collect();
    rules.sort();
    h.update(&(rules.len() as u64).to_le_bytes());
    for (a, b, md, dp, allow_new) in rules {
        h.update(a.as_bytes());
        h.update(b"|");
        h.update(b.as_bytes());
        h.update(&md.to_le_bytes());
        match dp {
            Some(v) => {
                h.update(&[1]);
                h.update(&v.to_le_bytes());
            }
            None => h.update(&[0]),
        }
        h.update(&[u8::from(allow_new)]);
    }
    h.finish_hex()[..16].to_string()
}

/// Parse `--frames` specifications: `"0:60"`, `"0:60:5"`, `"0,15,30,60"`, or `"12"`.
pub fn parse_frame_spec(spec: &str, default_step: i64) -> Result<Vec<i64>> {
    ensure!(default_step >= 1, "--step must be >= 1");
    let s = spec.trim();
    ensure!(!s.is_empty(), "--frames cannot be empty");
    let mut set = BTreeSet::new();
    for part in s.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            continue;
        }
        if tok.contains(':') {
            let pieces: Vec<&str> = tok.split(':').collect();
            ensure!(
                pieces.len() == 2 || pieces.len() == 3,
                "invalid frame range {tok:?}; expected start:end or start:end:step"
            );
            let start: i64 = pieces[0]
                .trim()
                .parse()
                .with_context(|| format!("invalid range start in {tok:?}"))?;
            let end: i64 = pieces[1]
                .trim()
                .parse()
                .with_context(|| format!("invalid range end in {tok:?}"))?;
            let step: i64 = if pieces.len() == 3 {
                pieces[2]
                    .trim()
                    .parse()
                    .with_context(|| format!("invalid range step in {tok:?}"))?
            } else {
                default_step
            };
            ensure!(start >= 0 && end >= start, "invalid frame range {tok:?} (require 0 <= start <= end)");
            ensure!(step >= 1, "frame range step must be >= 1 in {tok:?}");
            let mut f = start;
            while f <= end {
                set.insert(f);
                match f.checked_add(step) {
                    Some(next) => f = next,
                    None => break,
                }
            }
        } else {
            let f: i64 = tok
                .parse()
                .with_context(|| format!("invalid frame index {tok:?}"))?;
            ensure!(f >= 0, "frame index {f} must be >= 0");
            set.insert(f);
        }
    }
    ensure!(!set.is_empty(), "--frames parsed to zero frames");
    Ok(set.into_iter().collect())
}

fn quantize_coord(v: f64) -> i64 {
    let q = (v * 10_000.0).round() as i64;
    if q == 0 {
        0
    } else {
        q
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

fn canonical_fingerprint(
    category: &str,
    target_a: &str,
    target_b: Option<&str>,
    frame: Option<i64>,
) -> String {
    let mut h = Sha256::new();
    h.update(b"lint-fp-v1:");
    h.update(category.as_bytes());
    h.update(b"|");
    h.update(target_a.as_bytes());
    h.update(b"|");
    if let Some(tb) = target_b {
        h.update(tb.as_bytes());
    }
    h.update(b"|");
    if let Some(f) = frame {
        h.update(&f.to_le_bytes());
    }
    h.finish_hex()[..16].to_string()
}

/// Compute a loop-order- and quad-diagonal-invariant topology digest across the evaluated
/// rest-frame meshes.
///
/// Rotating a triangle's vertex loop `[v0, v1, v2] -> [v1, v2, v0]`, re-indexing vertices,
/// or rotating a quad's loop order (even flipping its coplanar internal triangulation diagonal)
/// produces the **exact same** digest because we hash:
/// - Sorted `stable_node_id`s
/// - Deduplicated sorted quantized 3D vertex positions (`0.1 mm` grid)
/// - Deduplicated sorted undirected **feature/boundary edges** (boundary edges, non-manifold edges,
///   and edges whose adjacent triangles have dihedral angle `> ~1.1°`, automatically ignoring
///   coplanar interior quad diagonals)
/// - Quantized total surface area and triangle count.
pub fn compute_topology_digest(meshes: &[EvaluatedNodeMesh]) -> String {
    let mut sorted: Vec<&EvaluatedNodeMesh> = meshes.iter().collect();
    sorted.sort_by(|a, b| a.stable_node_id.cmp(&b.stable_node_id));

    let mut h = Sha256::new();
    h.update(b"lint-topo-v1:");
    h.update(&(sorted.len() as u64).to_le_bytes());

    for nm in sorted {
        h.update(nm.stable_node_id.as_bytes());
        h.update(b"\0");
        let m = &nm.mesh;

        let mut unique_pts: BTreeSet<[i64; 3]> = BTreeSet::new();
        let mut edge_normals: BTreeMap<([i64; 3], [i64; 3]), Vec<DVec3>> = BTreeMap::new();
        let mut area_sum = 0.0f64;

        for tri in &m.tris {
            let a = m.verts[tri[0]];
            let b = m.verts[tri[1]];
            let c = m.verts[tri[2]];
            let cross = (b - a).cross(c - a);
            let len = cross.length();
            if len < 1e-12 {
                continue;
            }
            area_sum += 0.5 * len;
            let n = cross / len;
            let qa = [quantize_coord(a.x), quantize_coord(a.y), quantize_coord(a.z)];
            let qb = [quantize_coord(b.x), quantize_coord(b.y), quantize_coord(b.z)];
            let qc = [quantize_coord(c.x), quantize_coord(c.y), quantize_coord(c.z)];
            unique_pts.insert(qa);
            unique_pts.insert(qb);
            unique_pts.insert(qc);

            for (u, v) in [(qa, qb), (qb, qc), (qc, qa)] {
                if u == v {
                    continue;
                }
                let e = if u < v { (u, v) } else { (v, u) };
                edge_normals.entry(e).or_default().push(n);
            }
        }

        h.update(&(unique_pts.len() as u64).to_le_bytes());
        for pt in &unique_pts {
            for coord in pt {
                h.update(&coord.to_le_bytes());
            }
        }

        let mut feature_edges = 0u64;
        for (edge, ns) in &edge_normals {
            let is_coplanar_internal = ns.len() == 2 && ns[0].dot(ns[1]) > 0.9998;
            if !is_coplanar_internal {
                feature_edges += 1;
                for coord in edge.0.iter().chain(edge.1.iter()) {
                    h.update(&coord.to_le_bytes());
                }
            }
        }
        h.update(&feature_edges.to_le_bytes());
        h.update(&quantize_coord(area_sum).to_le_bytes());
    }

    h.finish_hex()[..32].to_string()
}

/// Exact 3D->2D triangle Jacobian singular-value ratio (`sigma_max / sigma_min`).
/// Invariant under 3D plane rotations, UV rotations, and any permutation of `(p0, p1, p2)`.
fn triangle_uv_anisotropy(
    p0: DVec3,
    p1: DVec3,
    p2: DVec3,
    u0: DVec2,
    u1: DVec2,
    u2: DVec2,
) -> Option<f64> {
    let d1 = p1 - p0;
    let d2 = p2 - p0;
    let x1 = d1.length();
    if x1 < 1e-12 {
        return None;
    }
    let cross = d1.cross(d2);
    let area2 = cross.length();
    if area2 < 1e-12 {
        return None;
    }
    let ex = d1 / x1;
    let n = cross / area2;
    let ey = n.cross(ex);
    let x2 = d2.dot(ex);
    let y2 = d2.dot(ey);
    if y2.abs() < 1e-12 {
        return None;
    }

    let du1 = u1 - u0;
    let du2 = u2 - u0;
    let c0 = du1 / x1;
    let c1 = (du2 - c0 * x2) / y2;

    // Symmetric metric tensor M = J^T J
    let a = c0.dot(c0);
    let b = c0.dot(c1);
    let d = c1.dot(c1);
    let trace = a + d;
    let disc = ((a - d) * (a - d) + 4.0 * b * b).sqrt();
    let lam_max = 0.5 * (trace + disc);
    let lam_min = (0.5 * (trace - disc)).max(0.0);
    if lam_max <= 1e-18 {
        return None;
    }
    if lam_min <= 1e-18 {
        return Some(1e6);
    }
    Some((lam_max / lam_min).sqrt())
}

fn weighted_percentile(samples: &mut [(f64, f64)], pct: f64) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let total_w: f64 = samples.iter().map(|(_, w)| *w).sum();
    if total_w <= 0.0 {
        return None;
    }
    let target = (total_w * pct.clamp(0.0, 1.0)).max(0.0);
    let mut acc = 0.0;
    for &(val, w) in samples.iter() {
        acc += w;
        if acc >= target {
            return Some(val);
        }
    }
    samples.last().map(|(v, _)| *v)
}

fn inspect_primitive_uvs(
    node: &EvaluatedNodeMesh,
    prim: &EvaluatedPrimitiveUv,
    opts: &LintOptions,
    frame_opt: Option<(i64, f64)>,
    eval_frame: (i64, f64),
    out: &mut Vec<LintFinding>,
) {
    // Include stable primitive index + texture-coord set so repeated material names never collide.
    let target = format!(
        "{}::prim:{}::uv{}::{}",
        node.stable_node_id, prim.primitive_index, prim.tex_coord_set, prim.material_name
    );
    let f_idx = frame_opt.map(|(f, _)| f);
    let f_sec = frame_opt.map(|(_, s)| round3(s));
    let bmin = [
        node.mesh.aabb.min[0],
        node.mesh.aabb.min[1],
        node.mesh.aabb.min[2],
    ];
    let bmax = [
        node.mesh.aabb.max[0],
        node.mesh.aabb.max[1],
        node.mesh.aabb.max[2],
    ];
    let center = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];

    if !prim.has_uvs || prim.uvs.len() < prim.verts.len() {
        if frame_opt.is_none() && prim.material_has_texture {
            out.push(LintFinding {
                fingerprint: canonical_fingerprint("missing_uv", &target, None, None),
                severity: LintSeverity::Error,
                status: FindingStatus::New,
                category: "missing_uv".to_string(),
                frame: None,
                seconds: None,
                target_a: target.clone(),
                target_b: None,
                depth_mm: None,
                depth_lb_mm: None,
                depth_ub_mm: None,
                bounds_inconclusive: None,
                metric_value: Some(1.0),
                metric_unit: Some("flag".to_string()),
                location_m: Some(center),
                aabb_min_m: Some(bmin),
                aabb_max_m: Some(bmax),
                crossing_tris: None,
                contained_verts: None,
                affected_tris: Some(prim.tris.len()),
                truncated: None,
                crop_path: None,
                message: format!(
                    "{target}: textured material '{}' missing TEXCOORD_{} ({} tris)",
                    prim.material_name,
                    prim.tex_coord_set,
                    prim.tris.len()
                ),
            });
        }
        return;
    }

    let mut total_3d_area = 0.0f64;
    let mut collapsed_area = 0.0f64;
    let mut collapsed_tris = 0usize;
    let mut collapsed_sum = DVec3::ZERO;
    let mut collapsed_bmin = DVec3::splat(f64::INFINITY);
    let mut collapsed_bmax = DVec3::splat(f64::NEG_INFINITY);

    let mut deformed_degenerate_tris = 0usize;
    let mut deformed_deg_sum = DVec3::ZERO;
    let mut deformed_deg_bmin = DVec3::splat(f64::INFINITY);
    let mut deformed_deg_bmax = DVec3::splat(f64::NEG_INFINITY);

    let mut flipped_area = 0.0f64;
    let mut flipped_tris = 0usize;
    let mut valid_uv_tris = 0usize;
    let mut flipped_sum = DVec3::ZERO;
    let mut flipped_bmin = DVec3::splat(f64::INFINITY);
    let mut flipped_bmax = DVec3::splat(f64::NEG_INFINITY);

    let mut stretch_samples: Vec<(f64, f64)> = Vec::new();
    let mut max_stretch = 1.0f64;
    let mut worst_stretch_pt = DVec3::from_array(center);
    let mut stretch_tris_over = 0usize;

    let mut density_samples: Vec<(f64, f64)> = Vec::new();

    for &[i0, i1, i2] in &prim.tris {
        if i0 >= prim.verts.len() || i1 >= prim.verts.len() || i2 >= prim.verts.len() {
            continue;
        }
        let p0 = prim.verts[i0];
        let p1 = prim.verts[i1];
        let p2 = prim.verts[i2];
        let area_3d = 0.5 * (p1 - p0).cross(p2 - p0).length();
        let tri_c = (p0 + p1 + p2) / 3.0;

        let u0 = prim.uvs[i0];
        let u1 = prim.uvs[i1];
        let u2 = prim.uvs[i2];
        let du1 = u1 - u0;
        let du2 = u2 - u0;
        let signed_uv_cross = du1.x * du2.y - du1.y * du2.x;
        let area_uv = 0.5 * signed_uv_cross.abs();

        // Catch 3D triangle collapse on textured/UV-mapped triangles on EVERY evaluated pose
        // (including the first evaluated frame so `--frames 30` matches `--frames 0,30`!).
        if area_3d < 1e-10 {
            if area_uv > 1e-10 {
                deformed_degenerate_tris += 1;
                deformed_deg_sum += tri_c;
                deformed_deg_bmin = deformed_deg_bmin.min(p0).min(p1).min(p2);
                deformed_deg_bmax = deformed_deg_bmax.max(p0).max(p1).max(p2);
            }
            continue;
        }
        total_3d_area += area_3d;

        if area_uv < 1e-10 {
            collapsed_tris += 1;
            collapsed_area += area_3d;
            collapsed_sum += tri_c * area_3d;
            collapsed_bmin = collapsed_bmin.min(p0).min(p1).min(p2);
            collapsed_bmax = collapsed_bmax.max(p0).max(p1).max(p2);
            continue;
        }
        valid_uv_tris += 1;

        // `prim.tris` already has world-CCW winding (flipped in `sample.rs` when `node.is_mirrored`),
        // so `signed_uv_cross > 1e-10` directly detects world-space mirrored/flipped glTF (V-down) UVs.
        if signed_uv_cross > 1e-10 {
            flipped_tris += 1;
            flipped_area += area_3d;
            flipped_sum += tri_c * area_3d;
            flipped_bmin = flipped_bmin.min(p0).min(p1).min(p2);
            flipped_bmax = flipped_bmax.max(p0).max(p1).max(p2);
        }

        if let Some(aniso) = triangle_uv_anisotropy(p0, p1, p2, u0, u1, u2) {
            stretch_samples.push((aniso, area_3d));
            if aniso > opts.uv_stretch_p95_warn {
                stretch_tris_over += 1;
            }
            if aniso > max_stretch {
                max_stretch = aniso;
                worst_stretch_pt = tri_c;
            }
        }

        let td = (area_uv / area_3d).sqrt();
        if td.is_finite() && td > 1e-9 {
            density_samples.push((td, area_3d));
        }
    }

    if deformed_degenerate_tris > 0 {
        let loc = (deformed_deg_sum / (deformed_degenerate_tris as f64)).to_array();
        let deg_frame = f_idx.unwrap_or(eval_frame.0);
        let deg_sec = f_sec.unwrap_or_else(|| round3(eval_frame.1));
        out.push(LintFinding {
            fingerprint: canonical_fingerprint("deformed_uv_collapse", &target, None, Some(deg_frame)),
            severity: LintSeverity::Warning,
            status: FindingStatus::New,
            category: "deformed_uv_collapse".to_string(),
            frame: Some(deg_frame),
            seconds: Some(deg_sec),
            target_a: target.clone(),
            target_b: None,
            depth_mm: None,
            depth_lb_mm: None,
            depth_ub_mm: None,
            bounds_inconclusive: None,
            metric_value: Some(deformed_degenerate_tris as f64),
            metric_unit: Some("tris".to_string()),
            location_m: Some(loc),
            aabb_min_m: Some(deformed_deg_bmin.to_array()),
            aabb_max_m: Some(deformed_deg_bmax.to_array()),
            crossing_tris: None,
            contained_verts: None,
            affected_tris: Some(deformed_degenerate_tris),
            truncated: None,
            crop_path: None,
            message: format!(
                "{target} frame {deg_frame}: {deformed_degenerate_tris} textured triangle(s) collapsed to zero 3D area"
            ),
        });
    }

    if total_3d_area <= 1e-10 {
        return;
    }

    if frame_opt.is_none() && collapsed_tris > 0 {
        let pct = 100.0 * collapsed_area / total_3d_area;
        let loc = (collapsed_sum / collapsed_area.max(1e-12)).to_array();
        out.push(LintFinding {
            fingerprint: canonical_fingerprint("uv_collapsed", &target, None, None),
            severity: LintSeverity::Warning,
            status: FindingStatus::New,
            category: "uv_collapsed".to_string(),
            frame: None,
            seconds: None,
            target_a: target.clone(),
            target_b: None,
            depth_mm: None,
            depth_lb_mm: None,
            depth_ub_mm: None,
            bounds_inconclusive: None,
            metric_value: Some(round3(pct)),
            metric_unit: Some("pct_area".to_string()),
            location_m: Some(loc),
            aabb_min_m: Some(collapsed_bmin.to_array()),
            aabb_max_m: Some(collapsed_bmax.to_array()),
            crossing_tris: None,
            contained_verts: None,
            affected_tris: Some(collapsed_tris),
            truncated: None,
            crop_path: None,
            message: format!(
                "{target}: {collapsed_tris} collapsed/zero-area UV triangle(s) ({pct:.2}% surface area)"
            ),
        });
    }

    if frame_opt.is_none() && flipped_tris > 0 {
        let pct = 100.0 * flipped_area / total_3d_area;
        let loc = (flipped_sum / flipped_area.max(1e-12)).to_array();
        // Intentionally mirrored node instances (negative-determinant transform with uniformly mirrored UVs)
        // are reported as `Advisory` rather than blocking `--fail-on warning`.
        let uniform_mirrored_instance = node.is_mirrored && flipped_tris == valid_uv_tris;
        let (severity, category, desc) = if uniform_mirrored_instance {
            (
                LintSeverity::Advisory,
                "uv_mirrored_instance",
                "intentionally mirrored node instance UVs",
            )
        } else {
            (LintSeverity::Warning, "uv_flipped", "flipped/mirrored UV triangle(s)")
        };
        out.push(LintFinding {
            fingerprint: canonical_fingerprint(category, &target, None, None),
            severity,
            status: FindingStatus::New,
            category: category.to_string(),
            frame: None,
            seconds: None,
            target_a: target.clone(),
            target_b: None,
            depth_mm: None,
            depth_lb_mm: None,
            depth_ub_mm: None,
            bounds_inconclusive: None,
            metric_value: Some(round3(pct)),
            metric_unit: Some("pct_area".to_string()),
            location_m: Some(loc),
            aabb_min_m: Some(flipped_bmin.to_array()),
            aabb_max_m: Some(flipped_bmax.to_array()),
            crossing_tris: None,
            contained_verts: None,
            affected_tris: Some(flipped_tris),
            truncated: None,
            crop_path: None,
            message: format!("{target}: {flipped_tris} {desc} ({pct:.2}% surface area)"),
        });
    }

    if let Some(p95_stretch) = weighted_percentile(&mut stretch_samples, 0.95) {
        if p95_stretch > opts.uv_stretch_p95_warn || max_stretch > opts.uv_stretch_max_warn {
            let metric = p95_stretch.max(max_stretch);
            let cat = if frame_opt.is_some() {
                "deformed_uv_stretch"
            } else {
                "uv_stretch"
            };
            out.push(LintFinding {
                fingerprint: canonical_fingerprint(cat, &target, None, f_idx),
                severity: LintSeverity::Warning,
                status: FindingStatus::New,
                category: cat.to_string(),
                frame: f_idx,
                seconds: f_sec,
                target_a: target.clone(),
                target_b: None,
                depth_mm: None,
                depth_lb_mm: None,
                depth_ub_mm: None,
                bounds_inconclusive: None,
                metric_value: Some(round3(metric)),
                metric_unit: Some("ratio".to_string()),
                location_m: Some(worst_stretch_pt.to_array()),
                aabb_min_m: Some(bmin),
                aabb_max_m: Some(bmax),
                crossing_tris: None,
                contained_verts: None,
                affected_tris: Some(stretch_tris_over.max(1)),
                truncated: None,
                crop_path: None,
                message: format!(
                    "{target}{}: anisotropic UV stretch P95={p95_stretch:.2}x max={max_stretch:.2}x (warn P95>{:.1}x or max>{:.1}x)",
                    f_idx.map(|f| format!(" frame {f}")).unwrap_or_default(),
                    opts.uv_stretch_p95_warn,
                    opts.uv_stretch_max_warn
                ),
            });
        }
    }

    if density_samples.len() >= 2 {
        let p05 = weighted_percentile(&mut density_samples, 0.05).unwrap_or(0.0);
        let p95 = weighted_percentile(&mut density_samples, 0.95).unwrap_or(0.0);
        if p05 > 1e-9 && (p95 / p05) > opts.uv_density_ratio_warn {
            let ratio = p95 / p05;
            out.push(LintFinding {
                fingerprint: canonical_fingerprint("uv_density_skew", &target, None, f_idx),
                severity: LintSeverity::Warning,
                status: FindingStatus::New,
                category: "uv_density_skew".to_string(),
                frame: f_idx,
                seconds: f_sec,
                target_a: target.clone(),
                target_b: None,
                depth_mm: None,
                depth_lb_mm: None,
                depth_ub_mm: None,
                bounds_inconclusive: None,
                metric_value: Some(round3(ratio)),
                metric_unit: Some("ratio".to_string()),
                location_m: Some(center),
                aabb_min_m: Some(bmin),
                aabb_max_m: Some(bmax),
                crossing_tris: None,
                contained_verts: None,
                affected_tris: Some(prim.tris.len()),
                truncated: None,
                crop_path: None,
                message: format!(
                    "{target}{}: uneven texel density P95/P5={ratio:.2}x (warn >{:.1}x)",
                    f_idx.map(|f| format!(" frame {f}")).unwrap_or_default(),
                    opts.uv_density_ratio_warn
                ),
            });
        }
    }
}

fn overlap_aabb(a: &TriMesh, b: &TriMesh, fallback_pt: DVec3) -> ([f64; 3], [f64; 3]) {
    let min = [
        a.aabb.min[0].max(b.aabb.min[0]),
        a.aabb.min[1].max(b.aabb.min[1]),
        a.aabb.min[2].max(b.aabb.min[2]),
    ];
    let max = [
        a.aabb.max[0].min(b.aabb.max[0]),
        a.aabb.max[1].min(b.aabb.max[1]),
        a.aabb.max[2].min(b.aabb.max[2]),
    ];
    if min[0] <= max[0] && min[1] <= max[1] && min[2] <= max[2] {
        (min, max)
    } else {
        let p = fallback_pt.to_array();
        (
            [p[0] - 0.05, p[1] - 0.05, p[2] - 0.05],
            [p[0] + 0.05, p[1] + 0.05, p[2] + 0.05],
        )
    }
}

fn select_sampler<'a>(glb: AnimatedGlb<'a>, clip: Option<&str>) -> Result<Sampler<'a>> {
    let clips = glb.clips();
    if clips.is_empty() {
        ensure!(
            clip.is_none(),
            "requested clip {:?}, but GLB contains no animations",
            clip
        );
        return glb.into_rest_sampler();
    }
    if let Some(c) = clip {
        if let Ok(idx) = c.parse::<usize>() {
            if idx < clips.len() {
                return glb.into_sampler(idx);
            }
        }
        let mut matches = clips.iter().filter(|ci| ci.name.as_deref() == Some(c));
        let found = matches
            .next()
            .with_context(|| format!("unknown clip {c:?}"))?;
        ensure!(matches.next().is_none(), "duplicate clip name {c:?}");
        return glb.into_sampler(found.index);
    }
    glb.into_sampler(0)
}

/// Run the full multi-frame animated regression lint over an uncompressed self-contained GLB.
pub fn run_glb_lint(glb_path: &Path, bytes: &[u8], opts: &LintOptions) -> Result<LintReport> {
    let t_start = Instant::now();
    ensure!(opts.fps_num > 0 && opts.fps_den > 0, "fps_num and fps_den must be > 0");
    ensure!(!opts.frames.is_empty(), "at least one frame must be specified");
    ensure!(
        opts.contact_tol_mm >= 0.0 && opts.contact_tol_mm.is_finite(),
        "contact_tol_mm must be finite and >= 0"
    );

    if let Some(ref base) = opts.baseline {
        ensure!(
            base.schema == LINT_BASELINE_SCHEMA,
            "unsupported baseline schema {:?} (expected {:?})",
            base.schema,
            LINT_BASELINE_SCHEMA
        );
    }

    let glb_sha256 = sha256_hex(bytes);
    let animated = AnimatedGlb::parse(bytes)
        .with_context(|| format!("parsing GLB {}", glb_path.display()))?;
    let mut sampler = select_sampler(animated, opts.clip.as_deref())?;
    let clip_name = sampler.clip_name().map(str::to_owned);
    let policy_digest = compute_policy_digest(opts);

    let dyn_flags = sampler.node_dynamic_flags();
    let skip_static: Vec<bool> = dyn_flags.iter().map(|&d| !d).collect();

    // Respect stricter-than-global approved-contact caps before early-out!
    let mut min_cap_mm = opts.contact_tol_mm;
    for r in &opts.approved_contacts {
        ensure!(
            r.max_depth_mm >= 0.0 && r.max_depth_mm.is_finite(),
            "approved_contacts rule ({:?}, {:?}) max_depth_mm must be finite and >= 0",
            r.pair_a,
            r.pair_b
        );
        if r.max_depth_mm < min_cap_mm {
            min_cap_mm = r.max_depth_mm;
        }
        if let Some(dt) = r.max_deepening_mm {
            ensure!(dt >= 0.0 && dt.is_finite(), "max_deepening_mm must be finite and >= 0");
            if dt < min_cap_mm {
                min_cap_mm = dt;
            }
        }
    }
    let query_eps_m = (min_cap_mm / 1000.0).max(1e-6);
    let first_frame = opts.frames[0];
    let first_sec = (first_frame as f64) * (opts.fps_den as f64) / (opts.fps_num as f64);

    // Frame 0 (first sampled frame): build all mesh BVHs once, cache static nodes, run UV pass,
    // compute loop-order-invariant topology digest, and evaluate all pairs.
    let first_meshes = sampler.sample_world_meshes(first_sec, None)?;
    let topology_digest = compute_topology_digest(&first_meshes);
    let camera_digest = opts.camera.as_ref().map(|c| c.digest());

    let mut static_cache: Vec<EvaluatedNodeMesh> = Vec::new();
    let mut first_dynamic: Vec<EvaluatedNodeMesh> = Vec::new();
    for nm in first_meshes {
        let is_dyn = dyn_flags.get(nm.node_index).copied().unwrap_or(false);
        if is_dyn {
            first_dynamic.push(nm);
        } else {
            static_cache.push(nm);
        }
    }

    let mut stats = LintStats {
        frames_evaluated: opts.frames.len(),
        mesh_nodes: static_cache.len() + first_dynamic.len(),
        static_nodes: static_cache.len(),
        dynamic_nodes: first_dynamic.len(),
        ..LintStats::default()
    };

    let mut findings: Vec<LintFinding> = Vec::new();

    // Flag unsupported/empty primitives loudly instead of silently skipping them.
    for nm in static_cache.iter().chain(first_dynamic.iter()) {
        for msg in &nm.unsupported_primitives {
            let target = format!("{}::{msg}", nm.stable_node_id);
            findings.push(LintFinding {
                fingerprint: canonical_fingerprint("unsupported_geometry", &target, None, None),
                severity: LintSeverity::Warning,
                status: FindingStatus::New,
                category: "unsupported_geometry".to_string(),
                frame: None,
                seconds: None,
                target_a: nm.stable_node_id.clone(),
                target_b: None,
                depth_mm: None,
                depth_lb_mm: None,
                depth_ub_mm: None,
                bounds_inconclusive: None,
                metric_value: Some(1.0),
                metric_unit: Some("flag".to_string()),
                location_m: None,
                aabb_min_m: None,
                aabb_max_m: None,
                crossing_tris: None,
                contained_verts: None,
                affected_tris: None,
                truncated: None,
                crop_path: None,
                message: format!("{}: {msg}", nm.stable_node_id),
            });
        }
    }

    // 1. Loop-order-invariant UV quality pass on rest/first frame (all primitives).
    // Record per-node metric tensor `M^T M`, world transform, and world AABB on the first evaluated
    // frame so subsequent frames catch animated scale/shear AND prove common rigid motion strictly
    // in world space (100% invariant to node local-scale / asset units like `scale=[128,128,128]`).
    let mut first_metrics: BTreeMap<usize, [f64; 9]> = BTreeMap::new();
    let mut first_worlds: BTreeMap<usize, glam::DMat4> = BTreeMap::new();
    let mut first_aabbs: BTreeMap<usize, crate::mesh::Aabb> = BTreeMap::new();
    for nm in static_cache.iter().chain(first_dynamic.iter()) {
        first_metrics.insert(nm.node_index, nm.world_metric);
        first_worlds.insert(
            nm.node_index,
            glam::DMat4::from_cols_array(&nm.world_matrix_f64),
        );
        first_aabbs.insert(nm.node_index, nm.mesh.aabb);
    }
    let is_rel_rigid_isometry = |a: &EvaluatedNodeMesh, b: &EvaluatedNodeMesh, allow_m: f64| -> bool {
        if a.is_deformed || b.is_deformed {
            return false;
        }
        let (Some(&wa0), Some(&wb0), Some(&aabb_a0), Some(&aabb_b0)) = (
            first_worlds.get(&a.node_index),
            first_worlds.get(&b.node_index),
            first_aabbs.get(&a.node_index),
            first_aabbs.get(&b.node_index),
        ) else {
            return false;
        };
        let wa1 = glam::DMat4::from_cols_array(&a.world_matrix_f64);
        let wb1 = glam::DMat4::from_cols_array(&b.world_matrix_f64);
        if wa0.determinant().abs() <= 1e-18 || wb0.determinant().abs() <= 1e-18 {
            return false;
        }
        // Pure world-to-world displacement matrices: `M_a = W_a1 * W_a0^{-1}`, `M_b = W_b1 * W_b0^{-1}`.
        // Local vertex scale (e.g. `128` vs `1/128`) cancels out identically!
        let ma = wa1 * wa0.inverse();
        let mb = wb1 * wb0.inverse();
        if !ma.is_finite() || !mb.is_finite() {
            return false;
        }
        // 1. Prove `M_a` is a world-space Euclidean rigid isometry (`R_a^T R_a = I` within world displacement tol).
        let c0 = ma.x_axis.truncate();
        let c1 = ma.y_axis.truncate();
        let c2 = ma.z_axis.truncate();
        let cols = [c0, c1, c2];
        let mut ortho_err_sq = 0.0_f64;
        for r in 0..3 {
            for c in 0..3 {
                let target = if r == c { 1.0 } else { 0.0 };
                let e = cols[r].dot(cols[c]) - target;
                ortho_err_sq += e * e;
            }
        }
        let ortho_err = ortho_err_sq.sqrt();
        let extent_a = (DVec3::from_array(aabb_a0.max) - DVec3::from_array(aabb_a0.min)).length();
        let extent_b = (DVec3::from_array(aabb_b0.max) - DVec3::from_array(aabb_b0.min)).length();
        let max_ext = extent_a.max(extent_b).max(1e-3);
        let disp_tol = (1e-6_f64).min((allow_m * 0.01).max(1e-9));
        if ortho_err > 1e-6 || ortho_err * max_ext > disp_tol {
            return false;
        }
        // 2. Bound exact world-space residual displacement `||M_b * p - M_a * p||` across ALL 8
        //    corners of BOTH objects' world AABBs (by convexity, bounds every vertex of A and B!).
        for aabb in [aabb_a0, aabb_b0] {
            for &x in &[aabb.min[0], aabb.max[0]] {
                for &y in &[aabb.min[1], aabb.max[1]] {
                    for &z in &[aabb.min[2], aabb.max[2]] {
                        let p = DVec3::new(x, y, z);
                        let resid = (mb.transform_point3(p) - ma.transform_point3(p)).length();
                        if !resid.is_finite() || resid > disp_tol {
                            return false;
                        }
                    }
                }
            }
        }
        true
    };
    if opts.check_uvs {
        for nm in static_cache.iter().chain(first_dynamic.iter()) {
            for prim in &nm.uv_primitives {
                stats.uv_primitives_checked += 1;
                inspect_primitive_uvs(nm, prim, opts, None, (first_frame, first_sec), &mut findings);
            }
        }
    }

    // Track rest/first-frame measured penetration depths `(sep_lb_mm, surf_lb_mm)` per canonical pair.
    // Absent initial contact is explicitly treated as `0.0 mm` (never silently approving new mid-clip contacts!).
    let mut rest_depth_mm: BTreeMap<(String, String), (f64, Option<f64>)> = BTreeMap::new();
    // Cache rigid local-frame `TriMesh` + BVH per node across all pairs and frames so common-frame
    // comparisons never rebuild `a`'s (or same-world `b`'s) BVH repeatedly.
    let local_mesh_cache: std::cell::RefCell<BTreeMap<usize, crate::mesh::TriMesh>> =
        std::cell::RefCell::new(BTreeMap::new());
    // Compute combined first-frame scene AABB center so diagnostic closeup crops stand OUTSIDE
    // the scene hull looking inward instead of inside an enclosing vehicle canopy or room shell.
    let scene_center_yup = {
        let mut smin = DVec3::splat(f64::INFINITY);
        let mut smax = DVec3::splat(f64::NEG_INFINITY);
        for nm in static_cache.iter().chain(first_dynamic.iter()) {
            smin = smin.min(DVec3::from_array(nm.mesh.aabb.min));
            smax = smax.max(DVec3::from_array(nm.mesh.aabb.max));
        }
        if smin.is_finite() && smax.is_finite() {
            Some((smin + smax) * 0.5)
        } else {
            None
        }
    };

    // Helper closure to evaluate a pair of meshes at `(frame, seconds, is_first_frame)`.
    let check_pair = |a: &EvaluatedNodeMesh,
                      b: &EvaluatedNodeMesh,
                      frame: i64,
                      seconds: f64,
                      is_first: bool,
                      rest_map: &mut BTreeMap<(String, String), (f64, Option<f64>)>,
                      stats: &mut LintStats,
                      findings: &mut Vec<LintFinding>| -> Result<()> {
        if a.mesh.tris.is_empty() || b.mesh.tris.is_empty() {
            return Ok(());
        }
        stats.pair_checks += 1;

        let matching_rules: Vec<&ApprovedContact> = opts
            .approved_contacts
            .iter()
            .filter(|rule| rule.matches_pair(a, b))
            .collect();
        ensure!(
            matching_rules.len() <= 1,
            "ambiguous overlapping approved_contacts rules ({}) matched pair {} <-> {}",
            matching_rules.len(),
            a.stable_node_id,
            b.stable_node_id
        );
        let approved = matching_rules.first().copied();

        if !a.mesh.aabb.overlaps(&b.mesh.aabb) {
            return Ok(());
        }
        let pair_tol_mm = approved
            .map(|r| opts.contact_tol_mm.min(r.max_depth_mm))
            .unwrap_or(opts.contact_tol_mm);
        let pair_eps_m = (pair_tol_mm / 1000.0).min(query_eps_m);

        // When both nodes are rigid (`!is_deformed`), non-mirrored, and `W_a` is a non-identity
        // proper Euclidean rigid isometry (`R_a^T R_a = I, det = +1`), evaluate in `a`'s exact
        // local rigid frame via `M_rel = W_a^{-1} * W_b` in `f64` (caching local BVHs per node so
        // static/shared-parent checks never rebuild BVHs repeatedly), then map `pen.point` back.
        let pen_opt = (|| -> Option<crate::mesh::MeshPenetration> {
            if !a.is_deformed && !b.is_deformed && !a.is_mirrored && !b.is_mirrored {
                if let (Some(va), Some(vb)) = (&a.local_verts, &b.local_verts) {
                    let id_arr = glam::DMat4::IDENTITY.to_cols_array();
                    let wa_is_identity = a
                        .world_matrix_f64
                        .iter()
                        .zip(id_arr.iter())
                        .all(|(x, y)| (x - y).abs() <= 1e-14);
                    if wa_is_identity {
                        return meshes_penetration(&a.mesh, &b.mesh, pair_eps_m);
                    }
                    let wa = glam::DMat4::from_cols_array(&a.world_matrix_f64);
                    let wb = glam::DMat4::from_cols_array(&b.world_matrix_f64);
                    let ra = glam::DMat3::from_mat4(wa);
                    let det = ra.determinant();
                    if det.is_finite() && (det - 1.0).abs() <= 1e-9 {
                        let cols = [ra.x_axis, ra.y_axis, ra.z_axis];
                        let mut err_sq = 0.0_f64;
                        for r in 0..3 {
                            for c in 0..3 {
                                let tgt = if r == c { 1.0 } else { 0.0 };
                                let e = cols[r].dot(cols[c]) - tgt;
                                err_sq += e * e;
                            }
                        }
                        if err_sq.sqrt() <= 1e-9 {
                            let same_world = a
                                .world_matrix_f64
                                .iter()
                                .zip(b.world_matrix_f64.iter())
                                .all(|(x, y)| (x - y).abs() <= 1e-14);
                            let m_rel = if same_world {
                                glam::DMat4::IDENTITY
                            } else {
                                wa.inverse() * wb
                            };
                            if m_rel.is_finite() {
                                {
                                    let mut cache = local_mesh_cache.borrow_mut();
                                    cache.entry(a.node_index).or_insert_with(|| {
                                        crate::mesh::TriMesh::new(
                                            a.mesh.name.clone(),
                                            a.mesh.node_name.clone(),
                                            a.mesh.material_name.clone(),
                                            a.mesh.material_index,
                                            va.clone(),
                                            Vec::new(),
                                            Vec::new(),
                                            a.mesh.tris.clone(),
                                        )
                                    });
                                    if same_world {
                                        cache.entry(b.node_index).or_insert_with(|| {
                                            crate::mesh::TriMesh::new(
                                                b.mesh.name.clone(),
                                                b.mesh.node_name.clone(),
                                                b.mesh.material_name.clone(),
                                                b.mesh.material_index,
                                                vb.clone(),
                                                Vec::new(),
                                                Vec::new(),
                                                b.mesh.tris.clone(),
                                            )
                                        });
                                    }
                                }
                                let cache = local_mesh_cache.borrow();
                                let ma_local = cache.get(&a.node_index).unwrap();
                                if same_world {
                                    let mb_local = cache.get(&b.node_index).unwrap();
                                    return meshes_penetration(ma_local, mb_local, pair_eps_m)
                                        .map(|mut p| {
                                            p.point = wa.transform_point3(p.point);
                                            p
                                        });
                                } else {
                                    let vb_rel: Vec<DVec3> =
                                        vb.iter().map(|&p| m_rel.transform_point3(p)).collect();
                                    let mb_local = crate::mesh::TriMesh::new(
                                        b.mesh.name.clone(),
                                        b.mesh.node_name.clone(),
                                        b.mesh.material_name.clone(),
                                        b.mesh.material_index,
                                        vb_rel,
                                        Vec::new(),
                                        Vec::new(),
                                        b.mesh.tris.clone(),
                                    );
                                    return meshes_penetration(ma_local, &mb_local, pair_eps_m)
                                        .map(|mut p| {
                                            p.point = wa.transform_point3(p.point);
                                            p
                                        });
                                }
                            }
                        }
                    }
                }
            }
            meshes_penetration(&a.mesh, &b.mesh, pair_eps_m)
        })();
        let Some(pen) = pen_opt else {
            return Ok(());
        };
        let depth_mm_opt = pen.measured_depth.map(|d| d * 1000.0);
        let depth_ub_mm_opt = pen.depth_upper_bound.map(|d| d * 1000.0);
        // For strictly closed watertight solids, a formally certified separation upper bound
        // `ub_mm <= pair_tol_mm` proves `true_MTD <= pair_tol_mm` regardless of grazing boundary
        // crossing hits; open sheets (`!pen.both_closed`) and unknown bounds remain fail-closed!
        if pen.both_closed {
            if let Some(ub_mm) = depth_ub_mm_opt {
                if ub_mm <= pair_tol_mm + 1e-6 {
                    return Ok(());
                }
            }
        }

        let (ta, tb) = if a.stable_node_id <= b.stable_node_id {
            (a.stable_node_id.clone(), b.stable_node_id.clone())
        } else {
            (b.stable_node_id.clone(), a.stable_node_id.clone())
        };
        let pair_key = (ta.clone(), tb.clone());
        if is_first {
            // Record conservative lower bounds `(sep_lb_mm, surf_lb_mm)` only when upper bound is known
            // (so subsequent `ub > rest_lb + dtol` is conservative in both directions).
            if let (Some(d_mm), Some(_)) = (depth_mm_opt, depth_ub_mm_opt) {
                let surf_lb_mm = pen.surface_depth_lb.map(|s| s * 1000.0);
                rest_map.insert(pair_key.clone(), (d_mm, surf_lb_mm));
            }
        }
        let had_rest_contact = rest_map.contains_key(&pair_key);
        let (rest_d, rest_surf_d) = rest_map.get(&pair_key).copied().unwrap_or((0.0, None));

        let aabb_contains = |outer: &crate::mesh::Aabb, inner: &crate::mesh::Aabb| {
            let tol = 1e-5;
            inner.min[0] >= outer.min[0] - tol
                && inner.min[1] >= outer.min[1] - tol
                && inner.min[2] >= outer.min[2] - tol
                && inner.max[0] <= outer.max[0] + tol
                && inner.max[1] <= outer.max[1] + tol
                && inner.max[2] <= outer.max[2] + tol
        };
        let is_nested = aabb_contains(&a.mesh.aabb, &b.mesh.aabb)
            || aabb_contains(&b.mesh.aabb, &a.mesh.aabb);
        let mut category = if depth_mm_opt.is_none() {
            "sheet_crossing".to_string()
        } else if pen.crossing_tris == 0 && pen.contained_verts > 0 && is_nested {
            "mesh_containment".to_string()
        } else {
            "mesh_clipping".to_string()
        };

        // Require BOTH solids strictly oriented 2-manifold watertight (`pen.both_closed`) and a
        // formally certified separation upper bound `depth_ub_mm` (`true_MTD <= depth_ub_mm`) before
        // granting any depth-cap waiver!
        // For `max_deepening_mm = Some(dtol)`:
        // - If the pair moved by an exact rigid Euclidean isometry relative to frame 0 (`rel_rigid`),
        //   true MTD delta is mathematically 0.000 mm (absolute cap still enforced!).
        // - Otherwise require BOTH `depth_ub_mm <= rest_certified_lb + dtol` (proving true_MTD(t) -
        //   true_MTD(0) <= dtol!) AND local `surf_ub_mm <= rest_surf_lb + dtol` (when unambiguous),
        //   automatically withholding approval whenever bounds are inconclusive.
        let dtol_allow_m = approved
            .and_then(|r| r.max_deepening_mm)
            .unwrap_or(opts.deepen_tol_mm)
            / 1000.0;
        let rel_rigid = !is_first && had_rest_contact && is_rel_rigid_isometry(a, b, dtol_allow_m);
        let surf_ub_mm = pen.surface_depth_ub.map(|s| s * 1000.0);
        if let (Some(rule), Some(_depth_mm), Some(depth_ub_mm), true) = (
            approved,
            depth_mm_opt,
            depth_ub_mm_opt,
            pen.both_closed,
        ) {
            let new_contact_blocked = !is_first && !had_rest_contact && !rule.allow_new_contact;
            let over_cap = depth_ub_mm > rule.max_depth_mm + 1e-6;
            let deepened = if rel_rigid {
                false
            } else {
                match rule.max_deepening_mm {
                    Some(dtol) if !is_first => {
                        let sep_deepened = depth_ub_mm > rest_d + dtol + 1e-6;
                        let surf_deepened = match (surf_ub_mm, rest_surf_d, pen.depth_ambiguous) {
                            (Some(sub), Some(rs), false) => sub > rs + dtol + 1e-6,
                            // If certified translation-space separation converged tightly (`depth_ub_mm - depth_mm <= dtol`),
                            // `sep_deepened` already certifies exact MTD delta even past the surface medial axis;
                            // otherwise treat missing/ambiguous surface bound conservatively as deepened.
                            _ => pen.depth_ambiguous && (depth_ub_mm - _depth_mm > dtol),
                        };
                        sep_deepened || surf_deepened
                    }
                    _ => false,
                }
            };
            if !new_contact_blocked && !over_cap && !deepened {
                stats.approved_contacts_matched += 1;
                return Ok(());
            }
            if !is_first && !rel_rigid && deepened {
                category = "deepening_contact".to_string();
            }
        } else if !rel_rigid {
            if let Some(depth_mm) = depth_mm_opt {
                let check_d = depth_ub_mm_opt.unwrap_or(depth_mm);
                let sep_deep = check_d > rest_d + opts.deepen_tol_mm + 1e-6;
                let surf_deep = match (surf_ub_mm, rest_surf_d) {
                    (Some(sub), Some(rs)) => sub > rs + opts.deepen_tol_mm + 1e-6,
                    _ => false,
                };
                if had_rest_contact && !is_first && (sep_deep || surf_deep) {
                    category = "deepening_contact".to_string();
                }
            }
        }

        let (omin, omax) = overlap_aabb(&a.mesh, &b.mesh, pen.point);
        let fp = canonical_fingerprint(&category, &ta, Some(&tb), Some(frame));
        let bounds_inconc = pen.truncated
            || depth_ub_mm_opt.is_none()
            || match (depth_mm_opt, depth_ub_mm_opt) {
                (Some(lb), Some(ub)) => (ub - lb) > 0.01 || (lb <= pair_tol_mm + 1e-6 && ub > pair_tol_mm),
                _ => false,
            };
        let trunc_tag = match (pen.truncated, bounds_inconc, depth_mm_opt, depth_ub_mm_opt) {
            (true, _, Some(lb), Some(ub)) => format!(" [truncated; bounds {lb:.6}..{ub:.6} mm]"),
            (true, _, _, _) => " [truncated]".to_string(),
            (false, true, Some(lb), Some(ub)) => format!(" [inconclusive; bounds {lb:.6}..{ub:.6} mm]"),
            _ => String::new(),
        };
        let msg = match (category.as_str(), depth_mm_opt) {
            ("sheet_crossing", _) => format!(
                "frame {frame} ({seconds:.3}s): {ta} <-> {tb} confirmed open-sheet/surface crossing (depth unknown; {} crossing tris){trunc_tag}",
                pen.crossing_tris
            ),
            ("mesh_containment", Some(depth_mm)) => format!(
                "frame {frame} ({seconds:.3}s): {ta} <-> {tb} oriented containment depth {:.3} mm ({} contained verts){trunc_tag}",
                depth_mm, pen.contained_verts
            ),
            ("deepening_contact", Some(depth_mm)) => format!(
                "frame {frame} ({seconds:.3}s): {ta} <-> {tb} deepening contact {:.3} mm (rest {:.3} mm; {} crossing tris, {} contained verts){trunc_tag}",
                depth_mm, rest_d, pen.crossing_tris, pen.contained_verts
            ),
            (_, Some(depth_mm)) => format!(
                "frame {frame} ({seconds:.3}s): {ta} <-> {tb} 3D clipping depth {:.3} mm ({} crossing tris, {} contained verts){trunc_tag}",
                depth_mm, pen.crossing_tris, pen.contained_verts
            ),
            (_, None) => format!(
                "frame {frame} ({seconds:.3}s): {ta} <-> {tb} confirmed triangle crossing (depth unknown; {} crossing tris){trunc_tag}",
                pen.crossing_tris
            ),
        };
        findings.push(LintFinding {
            fingerprint: fp,
            severity: LintSeverity::Error,
            status: FindingStatus::New,
            category,
            frame: Some(frame),
            seconds: Some(round3(seconds)),
            target_a: ta,
            target_b: Some(tb),
            depth_mm: depth_mm_opt.map(round3),
            depth_lb_mm: depth_mm_opt.map(round6),
            depth_ub_mm: depth_ub_mm_opt.map(round6),
            bounds_inconclusive: if bounds_inconc { Some(true) } else { None },
            metric_value: depth_mm_opt.map(round3),
            metric_unit: depth_mm_opt.map(|_| "mm".to_string()),
            location_m: Some(pen.point.to_array()),
            aabb_min_m: Some(omin),
            aabb_max_m: Some(omax),
            crossing_tris: Some(pen.crossing_tris),
            contained_verts: Some(pen.contained_verts),
            affected_tris: None,
            truncated: if pen.truncated { Some(true) } else { None },
            crop_path: None,
            message: msg,
        });
        Ok(())
    };

    // 2. Frame 0: check static-vs-static ONCE, plus static-vs-dynamic and dynamic-vs-dynamic.
    for i in 0..static_cache.len() {
        for j in (i + 1)..static_cache.len() {
            check_pair(
                &static_cache[i],
                &static_cache[j],
                first_frame,
                first_sec,
                true,
                &mut rest_depth_mm,
                &mut stats,
                &mut findings,
            )?;
        }
    }
    for s in &static_cache {
        for d in &first_dynamic {
            check_pair(
                s,
                d,
                first_frame,
                first_sec,
                true,
                &mut rest_depth_mm,
                &mut stats,
                &mut findings,
            )?;
        }
    }
    for i in 0..first_dynamic.len() {
        for j in (i + 1)..first_dynamic.len() {
            check_pair(
                &first_dynamic[i],
                &first_dynamic[j],
                first_frame,
                first_sec,
                true,
                &mut rest_depth_mm,
                &mut stats,
                &mut findings,
            )?;
        }
    }

    // 3. Subsequent frames: REUSE cached static BVHs (skip rebuilding static nodes completely!)
    //    AND re-check UV collapse / stretch on deformed (skinned/morphed) meshes at every frame!
    for &frame in opts.frames.iter().skip(1) {
        let sec = (frame as f64) * (opts.fps_den as f64) / (opts.fps_num as f64);
        stats.static_bvh_reuses += static_cache.len();
        if stats.dynamic_nodes == 0 {
            continue;
        }
        let dyn_meshes = sampler.sample_world_meshes(sec, Some(&skip_static))?;
        if opts.check_uvs {
            for d in &dyn_meshes {
                // Scale-invariant relative Frobenius norm on M^T M PLUS explicit scale-animation flag
                // so small-scale nodes (e.g. 0.001 -> 0.00001) and parent-scale+rotation shear are ALWAYS rechecked!
                let metric_changed = first_metrics
                    .get(&d.node_index)
                    .map(|m0| {
                        let norm0 = m0.iter().map(|x| x * x).sum::<f64>().sqrt();
                        let norm1 = d.world_metric.iter().map(|x| x * x).sum::<f64>().sqrt();
                        let diff = (0..9)
                            .map(|k| (m0[k] - d.world_metric[k]).powi(2))
                            .sum::<f64>()
                            .sqrt();
                        let denom = norm0.max(norm1).max(1e-30);
                        diff / denom > 1e-4
                    })
                    .unwrap_or(true);
                if d.is_deformed || d.has_scale_animation || metric_changed {
                    for prim in &d.uv_primitives {
                        stats.uv_primitives_checked += 1;
                        inspect_primitive_uvs(d, prim, opts, Some((frame, sec)), (frame, sec), &mut findings);
                    }
                }
            }
        }
        for s in &static_cache {
            for d in &dyn_meshes {
                check_pair(
                    s,
                    d,
                    frame,
                    sec,
                    false,
                    &mut rest_depth_mm,
                    &mut stats,
                    &mut findings,
                )?;
            }
        }
        for i in 0..dyn_meshes.len() {
            for j in (i + 1)..dyn_meshes.len() {
                check_pair(
                    &dyn_meshes[i],
                    &dyn_meshes[j],
                    frame,
                    sec,
                    false,
                    &mut rest_depth_mm,
                    &mut stats,
                    &mut findings,
                )?;
            }
        }
    }

    // 4. Strict topology-, camera-, timeline-, and policy-bound baseline regression diff.
    //    Any incompatibility DISABLES suppression so stale baselines can never mask errors!
    let mut baseline_used = false;
    let mut baseline_topology_changed = false;
    let mut baseline_camera_changed = false;
    let mut baseline_incompatible = false;
    let mut baseline_suppression_disabled = false;
    let mut baseline_mismatch_reasons: Vec<String> = Vec::new();

    if let Some(ref base) = opts.baseline {
        baseline_used = true;
        if base.schema != LINT_BASELINE_SCHEMA {
            baseline_mismatch_reasons.push(format!(
                "schema changed (baseline {:?} vs current {:?})",
                base.schema, LINT_BASELINE_SCHEMA
            ));
        }
        baseline_topology_changed = base.topology_digest != topology_digest;
        baseline_camera_changed = base.camera_digest != camera_digest;
        if baseline_topology_changed {
            baseline_mismatch_reasons.push(format!(
                "topology_digest changed (baseline {} vs current {})",
                base.topology_digest, topology_digest
            ));
        }
        if baseline_camera_changed {
            baseline_mismatch_reasons.push(format!(
                "camera_digest changed (baseline {:?} vs current {:?})",
                base.camera_digest, camera_digest
            ));
        }
        if base.clip_name != clip_name {
            baseline_mismatch_reasons.push(format!(
                "clip_name changed (baseline {:?} vs current {:?})",
                base.clip_name, clip_name
            ));
        }
        if base.fps_num != opts.fps_num || base.fps_den != opts.fps_den {
            baseline_mismatch_reasons.push(format!(
                "timebase changed (baseline {}/{} vs current {}/{})",
                base.fps_num, base.fps_den, opts.fps_num, opts.fps_den
            ));
        }
        if base.frames != opts.frames {
            baseline_mismatch_reasons.push(format!(
                "frame schedule changed (baseline {:?} vs current {:?})",
                base.frames, opts.frames
            ));
        }
        if base.policy_digest.is_empty() || base.policy_digest != policy_digest {
            baseline_mismatch_reasons.push(format!(
                "policy_digest missing or changed (baseline {:?} vs current {})",
                base.policy_digest, policy_digest
            ));
        }

        if !baseline_mismatch_reasons.is_empty() {
            baseline_incompatible = true;
            baseline_suppression_disabled = true;
            // Leave all findings as `New` (suppression disabled!) and emit explicit mismatch warnings.
            for reason in &baseline_mismatch_reasons {
                let axis = reason.split_whitespace().next().unwrap_or("baseline");
                let target = match axis {
                    "topology_digest" => "topology",
                    "camera_digest" => "camera",
                    "clip_name" => "clip",
                    "timebase" => "timebase",
                    "frame" => "frames",
                    "policy_digest" => "policy",
                    other => other,
                };
                findings.push(LintFinding {
                    fingerprint: canonical_fingerprint("baseline_mismatch", target, None, None),
                    severity: LintSeverity::Warning,
                    status: FindingStatus::New,
                    category: "baseline_mismatch".to_string(),
                    frame: None,
                    seconds: None,
                    target_a: target.to_string(),
                    target_b: None,
                    depth_mm: None,
                    depth_lb_mm: None,
                    depth_ub_mm: None,
                    bounds_inconclusive: None,
                    metric_value: None,
                    metric_unit: None,
                    location_m: None,
                    aabb_min_m: None,
                    aabb_max_m: None,
                    crossing_tris: None,
                    contained_verts: None,
                    affected_tris: None,
                    truncated: None,
                    crop_path: None,
                    message: format!("baseline mismatch ({reason}); baseline suppression disabled"),
                });
            }
        } else {
            let base_map: BTreeMap<&str, &BaselineEntry> = base
                .entries
                .iter()
                .map(|e| (e.fingerprint.as_str(), e))
                .collect();

            for f in &mut findings {
                if let Some(prev) = base_map.get(f.fingerprint.as_str()) {
                    let sev_rank = |s: LintSeverity| match s {
                        LintSeverity::Advisory => 0u8,
                        LintSeverity::Warning => 1u8,
                        LintSeverity::Error => 2u8,
                    };
                    let sev_worsened = sev_rank(f.severity) > sev_rank(prev.severity);
                    let depth_worsened = match (f.depth_mm, prev.depth_mm) {
                        (Some(cur), Some(old)) => cur > old + 0.05,
                        (Some(_), None) => true,
                        _ => false,
                    };
                    let metric_worsened = match (f.metric_value, prev.metric_value) {
                        (Some(cur), Some(old)) => cur > old * 1.05 + 0.02,
                        (Some(_), None) => true,
                        _ => false,
                    };
                    if sev_worsened || depth_worsened || metric_worsened || f.truncated == Some(true) {
                        f.status = FindingStatus::Worse;
                    } else {
                        f.status = FindingStatus::Existing;
                    }
                } else {
                    f.status = FindingStatus::New;
                }
            }
        }
    }

    // Deterministic ordering: errors -> warnings -> advisories, then new/worse before existing, then deepest/largest first.
    findings.sort_by(|a, b| {
        let sev_ord = |s: LintSeverity| match s {
            LintSeverity::Error => 0u8,
            LintSeverity::Warning => 1u8,
            LintSeverity::Advisory => 2u8,
        };
        let st_ord = |s: FindingStatus| match s {
            FindingStatus::New => 0u8,
            FindingStatus::Worse => 1u8,
            FindingStatus::Existing => 2u8,
        };
        sev_ord(a.severity)
            .cmp(&sev_ord(b.severity))
            .then_with(|| st_ord(a.status).cmp(&st_ord(b.status)))
            .then_with(|| {
                b.metric_value
                    .unwrap_or(0.0)
                    .partial_cmp(&a.metric_value.unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.fingerprint.cmp(&b.fingerprint))
    });

    // 5. Optional highlighted defect crops via Jolteon.
    let mut crops_manifest = None;
    let mut crop_warnings = Vec::new();
    if let Some(ref crops_dir) = opts.crops_dir {
        let (rendered, manifest_path, warnings) =
            render_defect_crops(&mut sampler, &mut findings, crops_dir, opts, scene_center_yup)?;
        stats.crops_rendered = rendered;
        crops_manifest = manifest_path;
        crop_warnings = warnings;
    }

    let total_findings = findings.len();
    let new_findings = findings
        .iter()
        .filter(|f| f.status == FindingStatus::New)
        .count();
    let worse_findings = findings
        .iter()
        .filter(|f| f.status == FindingStatus::Worse)
        .count();
    let existing_findings = findings
        .iter()
        .filter(|f| f.status == FindingStatus::Existing)
        .count();
    let new_or_worse_errors = findings
        .iter()
        .filter(|f| {
            f.severity == LintSeverity::Error
                && matches!(f.status, FindingStatus::New | FindingStatus::Worse)
        })
        .count();
    let new_or_worse_warnings = findings
        .iter()
        .filter(|f| {
            f.severity == LintSeverity::Warning
                && matches!(f.status, FindingStatus::New | FindingStatus::Worse)
        })
        .count();
    let advisory_findings = findings
        .iter()
        .filter(|f| f.severity == LintSeverity::Advisory)
        .count();

    let should_fail = match opts.fail_on {
        FailOnMode::Never => false,
        FailOnMode::Error => new_or_worse_errors > 0,
        FailOnMode::Warning => new_or_worse_errors > 0 || new_or_worse_warnings > 0,
    };

    stats.elapsed_ms = t_start.elapsed().as_millis() as u64;

    Ok(LintReport {
        schema: LINT_REPORT_SCHEMA.to_string(),
        glb_path: glb_path.display().to_string(),
        glb_sha256,
        clip_name,
        fps_num: opts.fps_num,
        fps_den: opts.fps_den,
        frames: opts.frames.clone(),
        topology_digest,
        camera_digest,
        policy_digest,
        baseline_used,
        baseline_topology_changed,
        baseline_camera_changed,
        baseline_incompatible,
        baseline_suppression_disabled,
        baseline_mismatch_reasons,
        fail_on: opts.fail_on,
        should_fail,
        total_findings,
        new_findings,
        worse_findings,
        existing_findings,
        new_or_worse_errors,
        new_or_worse_warnings,
        advisory_findings,
        stats,
        findings,
        crops_manifest,
        crop_warnings,
    })
}

fn find_jolteon_binary() -> Option<PathBuf> {
    if let Ok(path_env) = std::env::var("JOLTEON_BIN") {
        let p = PathBuf::from(path_env);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let local = PathBuf::from(home).join(".local/bin/jolteon");
        if local.is_file() {
            return Some(local);
        }
    }
    if let Ok(status) = Command::new("jolteon").arg("--help").output() {
        if status.status.success() {
            return Some(PathBuf::from("jolteon"));
        }
    }
    None
}

fn escape_jolt_str(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn project_zup_pinhole(
    p: DVec3,
    eye: DVec3,
    target: DVec3,
    fov_y_deg: f64,
    w: u32,
    h: u32,
) -> Option<(f64, f64)> {
    let fwd = (target - eye).normalize_or_zero();
    if fwd.length_squared() < 0.5 {
        return None;
    }
    let world_up = if fwd.z.abs() > 0.98 { DVec3::Y } else { DVec3::Z };
    let right = fwd.cross(world_up).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();
    let rel = p - eye;
    let z = rel.dot(fwd);
    if z <= 1e-4 {
        return None;
    }
    let tan_half_y = (fov_y_deg.to_radians() * 0.5).tan();
    let aspect = (w as f64) / (h as f64).max(1.0);
    let ndc_x = rel.dot(right) / (z * tan_half_y * aspect);
    let ndc_y = rel.dot(up) / (z * tan_half_y);
    let sx = (ndc_x * 0.5 + 0.5) * (w as f64);
    let sy = (0.5 - ndc_y * 0.5) * (h as f64);
    Some((sx, sy))
}

fn draw_highlight_overlay(
    img_path: &Path,
    eye_z: DVec3,
    cam_target_z: DVec3,
    defect_pt_z: DVec3,
    aabb_min_yup: Option<[f64; 3]>,
    aabb_max_yup: Option<[f64; 3]>,
    fov_y_deg: f64,
    is_error: bool,
) -> Result<()> {
    let mut rgba = image::open(img_path)
        .with_context(|| format!("opening crop image {}", img_path.display()))?
        .to_rgba8();
    let (w, h) = rgba.dimensions();
    let color = if is_error {
        image::Rgba([255, 48, 48, 255])
    } else {
        image::Rgba([255, 196, 24, 255])
    };
    let dark = image::Rgba([16, 16, 16, 220]);

    let (cx_f, cy_f) = project_zup_pinhole(defect_pt_z, eye_z, cam_target_z, fov_y_deg, w, h)
        .unwrap_or(((w as f64) * 0.5, (h as f64) * 0.5));
    let mut min_x = cx_f - 28.0;
    let mut max_x = cx_f + 28.0;
    let mut min_y = cy_f - 28.0;
    let mut max_y = cy_f + 28.0;

    if let (Some(bmin), Some(bmax)) = (aabb_min_yup, aabb_max_yup) {
        let mut proj_min_x = f64::INFINITY;
        let mut proj_max_x = f64::NEG_INFINITY;
        let mut proj_min_y = f64::INFINITY;
        let mut proj_max_y = f64::NEG_INFINITY;
        let mut hits = 0usize;
        for sx in [bmin[0], bmax[0]] {
            for sy in [bmin[1], bmax[1]] {
                for sz in [bmin[2], bmax[2]] {
                    let pz = DVec3::from_array(yup_point_to_zup([sx, sy, sz]));
                    if let Some((px, py)) =
                        project_zup_pinhole(pz, eye_z, cam_target_z, fov_y_deg, w, h)
                    {
                        proj_min_x = proj_min_x.min(px);
                        proj_max_x = proj_max_x.max(px);
                        proj_min_y = proj_min_y.min(py);
                        proj_max_y = proj_max_y.max(py);
                        hits += 1;
                    }
                }
            }
        }
        if hits >= 2 {
            min_x = proj_min_x.min(min_x) - 10.0;
            max_x = proj_max_x.max(max_x) + 10.0;
            min_y = proj_min_y.min(min_y) - 10.0;
            max_y = proj_max_y.max(max_y) + 10.0;
        }
    }

    let x0 = (min_x.round() as i32).clamp(8, (w as i32) - 16);
    let x1 = (max_x.round() as i32).clamp(x0 + 8, (w as i32) - 8);
    let y0 = (min_y.round() as i32).clamp(8, (h as i32) - 16);
    let y1 = (max_y.round() as i32).clamp(y0 + 8, (h as i32) - 8);

    let mut set_px = |x: i32, y: i32, c: image::Rgba<u8>| {
        if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
            rgba.put_pixel(x as u32, y as u32, c);
        }
    };

    // High-contrast 3px outer dark + 2px bright bounding box around projected defect AABB.
    for t in -1..=2 {
        let c = if t == 0 || t == 1 { color } else { dark };
        for x in (x0 - 1)..=(x1 + 1) {
            set_px(x, y0 + t, c);
            set_px(x, y1 - t, c);
        }
        for y in (y0 - 1)..=(y1 + 1) {
            set_px(x0 + t, y, c);
            set_px(x1 - t, y, c);
        }
    }

    // Center crosshair at exact projected defect hit point.
    let (cx, cy) = (cx_f.round() as i32, cy_f.round() as i32);
    for d in -14i32..=14i32 {
        if d.abs() >= 4 {
            set_px(cx + d, cy - 1, dark);
            set_px(cx + d, cy, color);
            set_px(cx + d, cy + 1, dark);
            set_px(cx - 1, cy + d, dark);
            set_px(cx, cy + d, color);
            set_px(cx + 1, cy + d, dark);
        }
    }

    rgba.save(img_path)
        .with_context(|| format!("saving highlighted crop {}", img_path.display()))
}

fn render_defect_crops(
    sampler: &mut Sampler<'_>,
    findings: &mut [LintFinding],
    crops_dir: &Path,
    opts: &LintOptions,
    scene_center_yup: Option<DVec3>,
) -> Result<(usize, Option<String>, Vec<String>)> {
    if opts.max_crops == 0 {
        return Ok((0, None, Vec::new()));
    }
    std::fs::create_dir_all(crops_dir)
        .with_context(|| format!("creating crops dir {}", crops_dir.display()))?;

    let mut warnings = Vec::new();
    let Some(jolteon_bin) = find_jolteon_binary() else {
        warnings.push("jolteon binary not found (set JOLTEON_BIN or install ~/.local/bin/jolteon); skipped defect crops".to_string());
        return Ok((0, None, warnings));
    };

    // Pick peak (deepest/largest) new-or-worse finding per unique `(category, target_a, target_b)`.
    let mut selected_indices: Vec<usize> = Vec::new();
    let mut seen_groups: BTreeSet<(String, String, Option<String>)> = BTreeSet::new();
    for (idx, f) in findings.iter().enumerate() {
        if selected_indices.len() >= opts.max_crops {
            break;
        }
        if f.location_m.is_none() || f.status == FindingStatus::Existing {
            continue;
        }
        let key = (f.category.clone(), f.target_a.clone(), f.target_b.clone());
        if seen_groups.insert(key) {
            selected_indices.push(idx);
        }
    }

    let mut posed_cache: BTreeMap<i64, PathBuf> = BTreeMap::new();
    let mut temp_files: Vec<PathBuf> = Vec::new();
    let mut manifest_items = Vec::new();
    let mut rendered = 0usize;

    for (slot, fi) in selected_indices.into_iter().enumerate() {
        let loc_yup = findings[fi].location_m.unwrap();
        let defect_pt_z = DVec3::from_array(yup_point_to_zup(loc_yup));
        let frame = findings[fi].frame.unwrap_or(opts.frames[0]);
        let sec = (frame as f64) * (opts.fps_den as f64) / (opts.fps_num as f64);

        let pose_path = if let Some(existing) = posed_cache.get(&frame) {
            existing.clone()
        } else {
            let p = crops_dir.join(format!("_tmp_pose_f{frame:06}.glb"));
            let file = std::fs::File::create(&p)
                .with_context(|| format!("creating temp pose GLB {}", p.display()))?;
            sampler.write_pose(sec, file)?;
            posed_cache.insert(frame, p.clone());
            temp_files.push(p.clone());
            p
        };

        let span = match (findings[fi].aabb_min_m, findings[fi].aabb_max_m) {
            (Some(mn), Some(mx)) => (DVec3::from_array(mx) - DVec3::from_array(mn)).length(),
            _ => 0.25,
        };
        let diag_dist = (span * 2.2).clamp(0.24, 6.0);

        // Distinguish true shot-camera framing (when `--camera` is supplied and defect is in frustum)
        // from diagnostic 32-deg close-up framing explicitly in `lint_crops.json`.
        let (eye_z, cam_target_z, fov_y_deg, crop_mode, in_shot_frustum) =
            if let Some(ref cam) = opts.camera {
                let shot_eye_z = DVec3::from_array(yup_point_to_zup(cam.eye));
                let shot_tgt_z = DVec3::from_array(yup_point_to_zup(cam.target));
                let in_frustum = project_zup_pinhole(
                    defect_pt_z,
                    shot_eye_z,
                    shot_tgt_z,
                    cam.fov_deg,
                    640,
                    480,
                )
                .map(|(px, py)| (0.0..=640.0).contains(&px) && (0.0..=480.0).contains(&py))
                .unwrap_or(false);
                if in_frustum {
                    (shot_eye_z, shot_tgt_z, cam.fov_deg, "shot_camera", Some(true))
                } else {
                    let d = (shot_eye_z - defect_pt_z).normalize_or_zero();
                    let dir = if d.length_squared() > 0.5 {
                        d
                    } else {
                        DVec3::new(0.65, -0.78, 0.48).normalize()
                    };
                    (
                        defect_pt_z + dir * diag_dist,
                        defect_pt_z,
                        32.0,
                        "diagnostic_closeup_out_of_frustum",
                        Some(false),
                    )
                }
            } else {
                // Aim the diagnostic close-up from the exterior of the scene hull looking inward
                // (with a slight 25-deg azimuth offset + elevation) so crops don't spawn inside an
                // enclosing cab/canopy/room when `--camera` is omitted.
                let default_dir = DVec3::new(0.65, -0.78, 0.48).normalize();
                let dir = if let Some(sc_yup) = scene_center_yup {
                    let sc_z = DVec3::from_array(yup_point_to_zup(sc_yup.to_array()));
                    let out_xy = DVec3::new(defect_pt_z.x - sc_z.x, defect_pt_z.y - sc_z.y, 0.0);
                    if out_xy.length() > 0.05 {
                        let u = out_xy.normalize();
                        let (sa, ca) = (25.0_f64.to_radians()).sin_cos();
                        let rot_u = DVec3::new(u.x * ca - u.y * sa, u.x * sa + u.y * ca, 0.0);
                        (rot_u * 0.86 + DVec3::new(0.0, 0.0, 0.50)).normalize()
                    } else {
                        default_dir
                    }
                } else {
                    default_dir
                };
                (
                    defect_pt_z + dir * diag_dist,
                    defect_pt_z,
                    32.0,
                    "diagnostic_closeup",
                    None,
                )
            };

        let crop_name = format!(
            "crop_{:02}_{}_f{:06}.png",
            slot + 1,
            findings[fi].category,
            frame
        );
        let crop_path = crops_dir.join(&crop_name);
        let jolt_path = crops_dir.join(format!("_tmp_crop_{slot:02}.jolt"));
        temp_files.push(jolt_path.clone());

        let jolt_src = format!(
            "import(\"{}\", as=\"hero\")\n\
             env(\"studio_soft\", ev=0.25)\n\
             camera(fov={:.2}, pos=({:.5}, {:.5}, {:.5}), target=({:.5}, {:.5}, {:.5}))\n\
             render(engine=\"fast\", res=(640, 480), tone=\"pbr_neutral\", strict=false)\n",
            escape_jolt_str(&pose_path.display().to_string()),
            fov_y_deg,
            eye_z.x,
            eye_z.y,
            eye_z.z,
            cam_target_z.x,
            cam_target_z.y,
            cam_target_z.z
        );
        std::fs::write(&jolt_path, jolt_src)?;

        let out = Command::new(&jolteon_bin)
            .arg("eval")
            .arg(&jolt_path)
            .arg("--backend")
            .arg("auto")
            .arg("--no-strict")
            .arg("--out")
            .arg(&crop_path)
            .output();

        match out {
            Ok(res) if res.status.success() && crop_path.is_file() => {
                if let Err(err) = draw_highlight_overlay(
                    &crop_path,
                    eye_z,
                    cam_target_z,
                    defect_pt_z,
                    findings[fi].aabb_min_m,
                    findings[fi].aabb_max_m,
                    fov_y_deg,
                    findings[fi].severity == LintSeverity::Error,
                ) {
                    warnings.push(format!("highlight overlay failed for {crop_name}: {err}"));
                }
                let cp_str = crop_path.display().to_string();
                findings[fi].crop_path = Some(cp_str.clone());
                manifest_items.push(serde_json::json!({
                    "fingerprint": findings[fi].fingerprint,
                    "severity": findings[fi].severity,
                    "status": findings[fi].status,
                    "category": findings[fi].category,
                    "frame": findings[fi].frame,
                    "target_a": findings[fi].target_a,
                    "target_b": findings[fi].target_b,
                    "depth_mm": findings[fi].depth_mm,
                    "metric_value": findings[fi].metric_value,
                    "location_m": findings[fi].location_m,
                    "crop_mode": crop_mode,
                    "in_shot_frustum": in_shot_frustum,
                    "crop_path": cp_str,
                    "message": findings[fi].message,
                }));
                rendered += 1;
            }
            Ok(res) => {
                let stderr = String::from_utf8_lossy(&res.stderr);
                let first_line = stderr.lines().next().unwrap_or("unknown jolteon error");
                warnings.push(format!(
                    "jolteon crop render failed for {crop_name} (status {:?}): {first_line}",
                    res.status.code()
                ));
            }
            Err(err) => {
                warnings.push(format!("failed to invoke jolteon for {crop_name}: {err}"));
            }
        }
    }

    for tmp in temp_files {
        let _ = std::fs::remove_file(tmp);
    }

    let manifest_path = crops_dir.join("lint_crops.json");
    let manifest_json = serde_json::json!({
        "schema": "bluedraft.lint_crops.v1",
        "crops_rendered": rendered,
        "warnings": warnings,
        "crops": manifest_items,
    });
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&manifest_json)?)?;
    Ok((rendered, Some(manifest_path.display().to_string()), warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gltf::binary::Glb;
    use serde_json::json;
    use std::borrow::Cow;

    fn pad4(buf: &mut Vec<u8>) {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    }

    fn push_f32_slice(buf: &mut Vec<u8>, vals: &[f32]) -> (usize, usize) {
        pad4(buf);
        let off = buf.len();
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        (off, buf.len() - off)
    }

    fn push_u16_slice(buf: &mut Vec<u8>, vals: &[u16]) -> (usize, usize) {
        pad4(buf);
        let off = buf.len();
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        (off, buf.len() - off)
    }

    /// Build a closed box mesh (12 tris, outward CCW normals) centered at origin with half-extents `(hx, hy, hz)`.
    fn box_geometry(
        hx: f32,
        hy: f32,
        hz: f32,
        rotate_quad_loops: bool,
        uv_scale_x: f32,
        uv_scale_y: f32,
        flip_uv_winding: bool,
    ) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u16>) {
        let faces: [([f32; 3], [f32; 3], [f32; 3], [f32; 3]); 6] = [
            // +Z
            ([-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]),
            // -Z
            ([hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]),
            // +X
            ([hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]),
            // -X
            ([-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]),
            // +Y
            ([-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]),
            // -Y
            ([-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]),
        ];
        // Upright glTF 2.0 UVs (V-down: top-left (0,0), bottom-right (sx,sy)) give negative cross_2d.
        let base_uvs = if flip_uv_winding {
            // Mirrored/flipped UVs (positive cross_2d)
            [[0.0, 0.0], [uv_scale_x, 0.0], [uv_scale_x, uv_scale_y], [0.0, uv_scale_y]]
        } else {
            [[0.0, uv_scale_y], [uv_scale_x, uv_scale_y], [uv_scale_x, 0.0], [0.0, 0.0]]
        };

        let mut pos = Vec::with_capacity(24);
        let mut uvs = Vec::with_capacity(24);
        let mut idx = Vec::with_capacity(36);
        for (p0, p1, p2, p3) in faces {
            let pts = [p0, p1, p2, p3];
            let base = pos.len() as u16;
            if rotate_quad_loops {
                // Rotate quad loop order (1, 2, 3, 0) AND flip internal diagonal!
                for k in 0..4 {
                    let j = (k + 1) % 4;
                    pos.push(pts[j]);
                    uvs.push(base_uvs[j]);
                }
            } else {
                for k in 0..4 {
                    pos.push(pts[k]);
                    uvs.push(base_uvs[k]);
                }
            }
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        (pos, uvs, idx)
    }

    struct BoxSpec<'a> {
        name: &'a str,
        half: [f32; 3],
        pos_t0: [f32; 3],
        pos_t1: Option<[f32; 3]>,
        rotate_quad_loops: bool,
        uv_scale: [f32; 2],
        flip_uv: bool,
        include_uv: bool,
        textured_mat: bool,
        collapse_first_tri_uv: bool,
    }

    fn build_animated_boxes_glb(boxes: &[BoxSpec<'_>]) -> Vec<u8> {
        let mut bin = Vec::new();
        let mut buffer_views = Vec::new();
        let mut accessors = Vec::new();
        let mut meshes = Vec::new();
        let mut nodes = Vec::new();
        let mut materials = Vec::new();
        let mut textures = Vec::new();
        let mut images = Vec::new();
        let mut anim_samplers = Vec::new();
        let mut anim_channels = Vec::new();

        // Optional 1x1 PNG dummy texture if any material is textured.
        let mut png_bytes = Vec::new();
        if boxes.iter().any(|b| b.textured_mat) {
            let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([180, 180, 180, 255]));
            let mut cur = std::io::Cursor::new(&mut png_bytes);
            img.write_to(&mut cur, image::ImageFormat::Png).unwrap();
            pad4(&mut bin);
            let img_off = bin.len();
            bin.extend_from_slice(&png_bytes);
            let img_bv = buffer_views.len();
            buffer_views.push(json!({ "buffer": 0, "byteOffset": img_off, "byteLength": png_bytes.len() }));
            images.push(json!({ "bufferView": img_bv, "mimeType": "image/png" }));
            textures.push(json!({ "source": 0 }));
        }

        for (bi, spec) in boxes.iter().enumerate() {
            let (pos, mut uvs, idx) = box_geometry(
                spec.half[0],
                spec.half[1],
                spec.half[2],
                spec.rotate_quad_loops,
                spec.uv_scale[0],
                spec.uv_scale[1],
                spec.flip_uv,
            );
            if spec.collapse_first_tri_uv && uvs.len() >= 3 {
                uvs[1] = uvs[0];
                uvs[2] = uvs[0];
            }

            let flat_pos: Vec<f32> = pos.iter().flat_map(|p| *p).collect();
            let (p_off, p_len) = push_f32_slice(&mut bin, &flat_pos);
            let p_bv = buffer_views.len();
            buffer_views.push(json!({ "buffer": 0, "byteOffset": p_off, "byteLength": p_len, "target": 34962 }));
            let mut mn = [f32::INFINITY; 3];
            let mut mx = [f32::NEG_INFINITY; 3];
            for p in &pos {
                for k in 0..3 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
            let p_acc = accessors.len();
            accessors.push(json!({
                "bufferView": p_bv, "componentType": 5126, "count": pos.len(), "type": "VEC3",
                "min": mn, "max": mx
            }));

            let mut attrs = serde_json::Map::new();
            attrs.insert("POSITION".to_string(), json!(p_acc));

            if spec.include_uv {
                let flat_uv: Vec<f32> = uvs.iter().flat_map(|u| *u).collect();
                let (u_off, u_len) = push_f32_slice(&mut bin, &flat_uv);
                let u_bv = buffer_views.len();
                buffer_views.push(json!({ "buffer": 0, "byteOffset": u_off, "byteLength": u_len, "target": 34962 }));
                let u_acc = accessors.len();
                accessors.push(json!({
                    "bufferView": u_bv, "componentType": 5126, "count": uvs.len(), "type": "VEC2"
                }));
                attrs.insert("TEXCOORD_0".to_string(), json!(u_acc));
            }

            let (i_off, i_len) = push_u16_slice(&mut bin, &idx);
            let i_bv = buffer_views.len();
            buffer_views.push(json!({ "buffer": 0, "byteOffset": i_off, "byteLength": i_len, "target": 34963 }));
            let i_acc = accessors.len();
            accessors.push(json!({
                "bufferView": i_bv, "componentType": 5123, "count": idx.len(), "type": "SCALAR"
            }));

            let mat_idx = materials.len();
            if spec.textured_mat {
                materials.push(json!({
                    "name": format!("mat_{}", spec.name),
                    "pbrMetallicRoughness": {
                        "baseColorTexture": { "index": 0 },
                        "roughnessFactor": 0.6,
                        "metallicFactor": 0.1
                    }
                }));
            } else {
                materials.push(json!({
                    "name": format!("mat_{}", spec.name),
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.7, 0.7, 0.7, 1.0],
                        "roughnessFactor": 0.6,
                        "metallicFactor": 0.1
                    }
                }));
            }

            meshes.push(json!({
                "name": spec.name,
                "primitives": [{
                    "attributes": attrs,
                    "indices": i_acc,
                    "material": mat_idx,
                    "mode": 4
                }]
            }));

            nodes.push(json!({
                "name": spec.name,
                "mesh": bi,
                "translation": spec.pos_t0,
                "extras": { "bluedraft_node_id": spec.name }
            }));

            if let Some(p1) = spec.pos_t1 {
                let (t_off, t_len) = push_f32_slice(&mut bin, &[0.0f32, 1.0f32]);
                let t_bv = buffer_views.len();
                buffer_views.push(json!({ "buffer": 0, "byteOffset": t_off, "byteLength": t_len }));
                let t_acc = accessors.len();
                accessors.push(json!({
                    "bufferView": t_bv, "componentType": 5126, "count": 2, "type": "SCALAR",
                    "min": [0.0], "max": [1.0]
                }));

                let vals = [spec.pos_t0[0], spec.pos_t0[1], spec.pos_t0[2], p1[0], p1[1], p1[2]];
                let (v_off, v_len) = push_f32_slice(&mut bin, &vals);
                let v_bv = buffer_views.len();
                buffer_views.push(json!({ "buffer": 0, "byteOffset": v_off, "byteLength": v_len }));
                let v_acc = accessors.len();
                accessors.push(json!({
                    "bufferView": v_bv, "componentType": 5126, "count": 2, "type": "VEC3"
                }));

                let s_idx = anim_samplers.len();
                anim_samplers.push(json!({ "input": t_acc, "output": v_acc, "interpolation": "LINEAR" }));
                anim_channels.push(json!({
                    "sampler": s_idx,
                    "target": { "node": bi, "path": "translation" }
                }));
            }
        }

        pad4(&mut bin);
        let node_indices: Vec<usize> = (0..nodes.len()).collect();
        let mut root = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": node_indices }],
            "nodes": nodes,
            "meshes": meshes,
            "materials": materials,
            "accessors": accessors,
            "bufferViews": buffer_views,
            "buffers": [{ "byteLength": bin.len() }]
        });
        if !images.is_empty() {
            root["images"] = json!(images);
            root["textures"] = json!(textures);
        }
        if !anim_channels.is_empty() {
            root["animations"] = json!([{
                "name": "sweep",
                "samplers": anim_samplers,
                "channels": anim_channels
            }]);
        }

        let json_bytes = serde_json::to_vec(&root).unwrap();
        let glb = Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: Cow::Owned(json_bytes),
            bin: Some(Cow::Owned(bin)),
        };
        glb.to_vec().unwrap()
    }

    #[test]
    fn parse_frame_spec_handles_ranges_steps_and_lists() {
        assert_eq!(parse_frame_spec("0:10", 5).unwrap(), vec![0, 5, 10]);
        assert_eq!(parse_frame_spec("0:6:2", 1).unwrap(), vec![0, 2, 4, 6]);
        assert_eq!(parse_frame_spec("30,0,15,15", 1).unwrap(), vec![0, 15, 30]);
        assert_eq!(parse_frame_spec("7", 1).unwrap(), vec![7]);
        assert!(parse_frame_spec("10:5", 1).is_err());
        assert!(parse_frame_spec("-1", 1).is_err());
    }

    #[test]
    fn multi_frame_sweep_reuses_static_bvh_and_respects_approved_vs_deepening_contacts() {
        // Static post at x=0 (half-width 0.1m), static wall at x=1.0m,
        // moving arm starting in 2mm rest contact with post (x=0.198m -> overlaps by 2mm)
        // and sliding deeper into post (x=0.15m -> overlaps by 50mm) at t=1.0s!
        let glb = build_animated_boxes_glb(&[
            BoxSpec {
                name: "static_post",
                half: [0.10, 0.10, 0.10],
                pos_t0: [0.0, 0.0, 0.0],
                pos_t1: None,
                rotate_quad_loops: false,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: true,
                textured_mat: false,
                collapse_first_tri_uv: false,
            },
            BoxSpec {
                name: "static_wall",
                half: [0.10, 0.10, 0.10],
                pos_t0: [1.0, 0.0, 0.0],
                pos_t1: None,
                rotate_quad_loops: false,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: true,
                textured_mat: false,
                collapse_first_tri_uv: false,
            },
            BoxSpec {
                name: "moving_arm",
                half: [0.10, 0.10, 0.10],
                pos_t0: [0.198, 0.0, 0.0],
                pos_t1: Some([0.150, 0.0, 0.0]),
                rotate_quad_loops: false,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: true,
                textured_mat: false,
                collapse_first_tri_uv: false,
            },
        ]);

        let opts = LintOptions {
            clip: Some("sweep".to_string()),
            frames: parse_frame_spec("0:30", 15).unwrap(), // 0, 15, 30 (t = 0.0, 0.5, 1.0)
            fps_num: 30,
            fps_den: 1,
            contact_tol_mm: 0.20,
            approved_contacts: vec![ApprovedContact {
                pair_a: "moving_arm".to_string(),
                pair_b: "static_post".to_string(),
                max_depth_mm: 5.0,
                max_deepening_mm: Some(0.5),
                allow_new_contact: false,
                reason: Some("seated bumper mate".to_string()),
            }],
            fail_on: FailOnMode::Error,
            ..LintOptions::default()
        };

        let report = run_glb_lint(Path::new("test.glb"), &glb, &opts).unwrap();
        assert_eq!(report.stats.static_nodes, 2);
        assert_eq!(report.stats.dynamic_nodes, 1);
        // 2 static nodes reused across 2 subsequent frames (f15 and f30) => 4 BVH reuses!
        assert_eq!(report.stats.static_bvh_reuses, 4);
        // Frame 0 (2mm) was approved within 5mm cap.
        assert_eq!(report.stats.approved_contacts_matched, 1);
        assert!(
            report.findings.iter().all(|f| f.frame != Some(0)),
            "frame 0 approved contact should be suppressed, got {:?}",
            report.findings
        );
        // Frames 15 & 30 deepen far beyond rest + 0.5mm and cap 5mm -> flagged as deepening_contact!
        let deep: Vec<&LintFinding> = report
            .findings
            .iter()
            .filter(|f| f.category == "deepening_contact")
            .collect();
        assert_eq!(deep.len(), 2, "expected deepening findings on f15 & f30: {:?}", report.findings);
        assert!(deep.iter().any(|f| f.frame == Some(30) && f.depth_mm.unwrap_or(0.0) > 40.0));
        assert!(report.should_fail);

        // Non-blocking mode (`FailOnMode::Never`) reports findings without failing exit status.
        let mut non_blocking = opts.clone();
        non_blocking.fail_on = FailOnMode::Never;
        let nb_rep = run_glb_lint(Path::new("test.glb"), &glb, &non_blocking).unwrap();
        assert!(!nb_rep.should_fail);
        assert_eq!(nb_rep.new_or_worse_errors, 2);
    }

    #[test]
    fn loop_order_rotated_quads_produce_identical_topology_digest_and_zero_baseline_regressions() {
        // Scene with an existing UV stretch warning + flipped UV warning + small clip.
        let glb_v1 = build_animated_boxes_glb(&[
            BoxSpec {
                name: "part_a",
                half: [0.10, 0.10, 0.10],
                pos_t0: [0.0, 0.0, 0.0],
                pos_t1: None,
                rotate_quad_loops: false,
                uv_scale: [6.0, 0.5], // 12x anisotropic stretch!
                flip_uv: true,
                include_uv: true,
                textured_mat: true,
                collapse_first_tri_uv: true,
            },
            BoxSpec {
                name: "part_b",
                half: [0.04, 0.04, 0.04],
                pos_t0: [0.0, 0.0, 0.0], // fully contained inside part_a!
                pos_t1: None,
                rotate_quad_loops: false,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: false,
                textured_mat: true, // missing UV on textured material!
                collapse_first_tri_uv: false,
            },
        ]);

        let base_opts = LintOptions {
            frames: vec![0],
            camera: Some(LintCamera {
                eye: [1.0, 0.5, 1.0],
                target: [0.0, 0.0, 0.0],
                fov_deg: 35.0,
            }),
            ..LintOptions::default()
        };
        let rep1 = run_glb_lint(Path::new("v1.glb"), &glb_v1, &base_opts).unwrap();
        assert!(rep1.findings.iter().any(|f| f.category == "mesh_containment"));
        assert!(rep1.findings.iter().any(|f| f.category == "missing_uv"));
        assert!(rep1.findings.iter().any(|f| f.category == "uv_collapsed"));
        assert!(rep1.findings.iter().any(|f| f.category == "uv_flipped"));
        assert!(rep1.findings.iter().any(|f| f.category == "uv_stretch"));

        let baseline = rep1.to_baseline();

        // Rebuild identical geometry with ROTATED QUAD LOOP ORDER (and flipped internal quad diagonals)!
        let glb_v2 = build_animated_boxes_glb(&[
            BoxSpec {
                name: "part_a",
                half: [0.10, 0.10, 0.10],
                pos_t0: [0.0, 0.0, 0.0],
                pos_t1: None,
                rotate_quad_loops: true, // <-- rotated quad vertex loop + flipped diagonal!
                uv_scale: [6.0, 0.5],
                flip_uv: true,
                include_uv: true,
                textured_mat: true,
                collapse_first_tri_uv: true,
            },
            BoxSpec {
                name: "part_b",
                half: [0.04, 0.04, 0.04],
                pos_t0: [0.0, 0.0, 0.0],
                pos_t1: None,
                rotate_quad_loops: true,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: false,
                textured_mat: true,
                collapse_first_tri_uv: false,
            },
        ]);

        let mut opts_v2 = base_opts.clone();
        opts_v2.baseline = Some(baseline.clone());
        opts_v2.fail_on = FailOnMode::Warning;
        let rep2 = run_glb_lint(Path::new("v2.glb"), &glb_v2, &opts_v2).unwrap();

        assert_eq!(
            rep1.topology_digest, rep2.topology_digest,
            "rotating quad loop order must preserve topology_digest"
        );
        assert!(!rep2.baseline_topology_changed);
        assert!(!rep2.baseline_camera_changed);
        assert_eq!(
            rep2.new_findings, 0,
            "rotated quad loops must not create false new findings: {:?}",
            rep2.findings
        );
        assert_eq!(
            rep2.worse_findings, 0,
            "rotated quad loops must not look worse: {:?}",
            rep2.findings
        );
        assert!(!rep2.should_fail);

        // Now worsen UV stretch (12x -> 24x) and verify baseline catches it as `worse`!
        let glb_v3 = build_animated_boxes_glb(&[
            BoxSpec {
                name: "part_a",
                half: [0.10, 0.10, 0.10],
                pos_t0: [0.0, 0.0, 0.0],
                pos_t1: None,
                rotate_quad_loops: true,
                uv_scale: [12.0, 0.5], // 24x stretch (worse!)
                flip_uv: true,
                include_uv: true,
                textured_mat: true,
                collapse_first_tri_uv: true,
            },
            BoxSpec {
                name: "part_b",
                half: [0.04, 0.04, 0.04],
                pos_t0: [0.0, 0.0, 0.0],
                pos_t1: None,
                rotate_quad_loops: true,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: false,
                textured_mat: true,
                collapse_first_tri_uv: false,
            },
        ]);
        let rep3 = run_glb_lint(Path::new("v3.glb"), &glb_v3, &opts_v2).unwrap();
        assert!(
            rep3.findings
                .iter()
                .any(|f| f.category == "uv_stretch" && f.status == FindingStatus::Worse),
            "worsened UV stretch must be flagged as worse: {:?}",
            rep3.findings
        );
        assert!(rep3.should_fail);
    }

    #[test]
    fn baseline_flags_camera_and_topology_changes_and_uv_density_skew() {
        // Build a single mesh with two faces whose UV scale differs 10x -> uneven texel density!
        let mut bin = Vec::new();
        let pos: Vec<[f32; 3]> = vec![
            // Face 0 (1x1m square at z=0) -> tiny UV (0.05 x 0.05)
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            // Face 1 (1x1m square at z=0.5) -> huge UV (1.0 x 1.0) => 20x texel density skew!
            [0.0, 0.0, 0.5],
            [1.0, 0.0, 0.5],
            [1.0, 1.0, 0.5],
            [0.0, 1.0, 0.5],
        ];
        let uvs: Vec<[f32; 2]> = vec![
            [0.0, 0.05],
            [0.05, 0.05],
            [0.05, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
        ];
        let idx: Vec<u16> = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];

        let flat_pos: Vec<f32> = pos.iter().flat_map(|p| *p).collect();
        let (p_off, p_len) = push_f32_slice(&mut bin, &flat_pos);
        let flat_uv: Vec<f32> = uvs.iter().flat_map(|u| *u).collect();
        let (u_off, u_len) = push_f32_slice(&mut bin, &flat_uv);
        let (i_off, i_len) = push_u16_slice(&mut bin, &idx);
        pad4(&mut bin);

        let root = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": "panel", "mesh": 0, "extras": { "bluedraft_node_id": "panel" } }],
            "meshes": [{
                "name": "panel",
                "primitives": [{
                    "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
                    "indices": 2,
                    "material": 0,
                    "mode": 4
                }]
            }],
            "materials": [{ "name": "mat_panel", "pbrMetallicRoughness": { "baseColorFactor": [0.7, 0.7, 0.7, 1.0] } }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": pos.len(), "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.5] },
                { "bufferView": 1, "componentType": 5126, "count": uvs.len(), "type": "VEC2" },
                { "bufferView": 2, "componentType": 5123, "count": idx.len(), "type": "SCALAR" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": p_off, "byteLength": p_len, "target": 34962 },
                { "buffer": 0, "byteOffset": u_off, "byteLength": u_len, "target": 34962 },
                { "buffer": 0, "byteOffset": i_off, "byteLength": i_len, "target": 34963 }
            ],
            "buffers": [{ "byteLength": bin.len() }]
        });
        let glb = Glb {
            header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
            json: Cow::Owned(serde_json::to_vec(&root).unwrap()),
            bin: Some(Cow::Owned(bin)),
        }
        .to_vec()
        .unwrap();

        let opts1 = LintOptions {
            frames: vec![0],
            camera: Some(LintCamera::parse_csv("0,0,3,0,0,0,35").unwrap()),
            ..LintOptions::default()
        };
        let rep1 = run_glb_lint(Path::new("skew.glb"), &glb, &opts1).unwrap();
        assert!(
            rep1.findings
                .iter()
                .any(|f| f.category == "uv_density_skew" && f.metric_value.unwrap_or(0.0) > 15.0),
            "expected ~20x uv_density_skew, got {:?}",
            rep1.findings
        );

        let base = rep1.to_baseline();
        // Change camera -> baseline_camera_changed must trigger warning!
        let mut opts_cam = opts1.clone();
        opts_cam.baseline = Some(base.clone());
        opts_cam.camera = Some(LintCamera::parse_csv("2,1,3,0,0,0,40").unwrap());
        opts_cam.fail_on = FailOnMode::Warning;
        let rep_cam = run_glb_lint(Path::new("skew.glb"), &glb, &opts_cam).unwrap();
        assert!(rep_cam.baseline_camera_changed);
        assert!(!rep_cam.baseline_topology_changed);
        assert!(rep_cam.findings.iter().any(|f| f.category == "baseline_mismatch" && f.target_a == "camera"));
        assert!(rep_cam.should_fail);

        // Change actual mesh geometry -> baseline_topology_changed must trigger warning!
        let glb_moved = build_animated_boxes_glb(&[BoxSpec {
            name: "panel",
            half: [0.2, 0.2, 0.2],
            pos_t0: [0.0, 0.0, 0.0],
            pos_t1: None,
            rotate_quad_loops: false,
            uv_scale: [1.0, 1.0],
            flip_uv: false,
            include_uv: true,
            textured_mat: false,
            collapse_first_tri_uv: false,
        }]);
        let mut opts_topo = opts1.clone();
        opts_topo.baseline = Some(base);
        let rep_topo = run_glb_lint(Path::new("moved.glb"), &glb_moved, &opts_topo).unwrap();
        assert!(rep_topo.baseline_topology_changed);
        assert!(!rep_topo.baseline_camera_changed);
        assert!(rep_topo.findings.iter().any(|f| f.category == "baseline_mismatch" && f.target_a == "topology"));
    }

    #[test]
    fn morph_deformer_collision_caught_across_frames_with_static_bvh_reuse() {
        // Static box at x=0.35 (half=0.10 -> [0.25, 0.45]).
        // Morphed box at x=0.0 (half=0.10 -> [-0.10, 0.10]) with a morph target that expands
        // all vertices by +0.20 in +X at t=1.0s -> [0.10, 0.30], colliding with static box by 50mm!
        let (pos_a, uvs_a, idx_a) = box_geometry(0.10, 0.10, 0.10, false, 1.0, 1.0, false);
        let (pos_b, uvs_b, idx_b) = box_geometry(0.10, 0.10, 0.10, false, 1.0, 1.0, false);
        let morph_deltas: Vec<[f32; 3]> = vec![[0.20, 0.0, 0.0]; pos_a.len()];

        let mut bin = Vec::new();
        let (pa_off, pa_len) = push_f32_slice(&mut bin, &pos_a.iter().flat_map(|p| *p).collect::<Vec<_>>());
        let (ua_off, ua_len) = push_f32_slice(&mut bin, &uvs_a.iter().flat_map(|u| *u).collect::<Vec<_>>());
        let (ia_off, ia_len) = push_u16_slice(&mut bin, &idx_a);
        let (ma_off, ma_len) = push_f32_slice(&mut bin, &morph_deltas.iter().flat_map(|p| *p).collect::<Vec<_>>());
        let (pb_off, pb_len) = push_f32_slice(&mut bin, &pos_b.iter().flat_map(|p| *p).collect::<Vec<_>>());
        let (ub_off, ub_len) = push_f32_slice(&mut bin, &uvs_b.iter().flat_map(|u| *u).collect::<Vec<_>>());
        let (ib_off, ib_len) = push_u16_slice(&mut bin, &idx_b);
        let (t_off, t_len) = push_f32_slice(&mut bin, &[0.0f32, 1.0f32]);
        let (w_off, w_len) = push_f32_slice(&mut bin, &[0.0f32, 1.0f32]);
        pad4(&mut bin);

        let root = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [
                { "name": "morph_part", "mesh": 0, "extras": { "bluedraft_node_id": "morph_part" } },
                { "name": "static_blocker", "mesh": 1, "translation": [0.35, 0.0, 0.0], "extras": { "bluedraft_node_id": "static_blocker" } }
            ],
            "meshes": [
                {
                    "name": "morph_part",
                    "weights": [0.0],
                    "primitives": [{
                        "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
                        "indices": 2,
                        "targets": [{ "POSITION": 3 }],
                        "mode": 4
                    }]
                },
                {
                    "name": "static_blocker",
                    "primitives": [{
                        "attributes": { "POSITION": 4, "TEXCOORD_0": 5 },
                        "indices": 6,
                        "mode": 4
                    }]
                }
            ],
            "animations": [{
                "name": "morph_push",
                "samplers": [{ "input": 7, "output": 8, "interpolation": "LINEAR" }],
                "channels": [{ "sampler": 0, "target": { "node": 0, "path": "weights" } }]
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": pos_a.len(), "type": "VEC3", "min": [-0.1, -0.1, -0.1], "max": [0.1, 0.1, 0.1] },
                { "bufferView": 1, "componentType": 5126, "count": uvs_a.len(), "type": "VEC2" },
                { "bufferView": 2, "componentType": 5123, "count": idx_a.len(), "type": "SCALAR" },
                { "bufferView": 3, "componentType": 5126, "count": morph_deltas.len(), "type": "VEC3", "min": [0.2, 0.0, 0.0], "max": [0.2, 0.0, 0.0] },
                { "bufferView": 4, "componentType": 5126, "count": pos_b.len(), "type": "VEC3", "min": [-0.1, -0.1, -0.1], "max": [0.1, 0.1, 0.1] },
                { "bufferView": 5, "componentType": 5126, "count": uvs_b.len(), "type": "VEC2" },
                { "bufferView": 6, "componentType": 5123, "count": idx_b.len(), "type": "SCALAR" },
                { "bufferView": 7, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0] },
                { "bufferView": 8, "componentType": 5126, "count": 2, "type": "SCALAR" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pa_off, "byteLength": pa_len, "target": 34962 },
                { "buffer": 0, "byteOffset": ua_off, "byteLength": ua_len, "target": 34962 },
                { "buffer": 0, "byteOffset": ia_off, "byteLength": ia_len, "target": 34963 },
                { "buffer": 0, "byteOffset": ma_off, "byteLength": ma_len, "target": 34962 },
                { "buffer": 0, "byteOffset": pb_off, "byteLength": pb_len, "target": 34962 },
                { "buffer": 0, "byteOffset": ub_off, "byteLength": ub_len, "target": 34962 },
                { "buffer": 0, "byteOffset": ib_off, "byteLength": ib_len, "target": 34963 },
                { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
                { "buffer": 0, "byteOffset": w_off, "byteLength": w_len }
            ],
            "buffers": [{ "byteLength": bin.len() }]
        });
        let glb = Glb {
            header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
            json: Cow::Owned(serde_json::to_vec(&root).unwrap()),
            bin: Some(Cow::Owned(bin)),
        }
        .to_vec()
        .unwrap();

        let opts = LintOptions {
            clip: Some("morph_push".to_string()),
            frames: vec![0, 15, 30], // t = 0.0 (clear), 0.5 (clear: x in [0.0, 0.2]), 1.0 (clips by 50mm!)
            fps_num: 30,
            fps_den: 1,
            fail_on: FailOnMode::Error,
            ..LintOptions::default()
        };
        let rep = run_glb_lint(Path::new("morph.glb"), &glb, &opts).unwrap();
        assert_eq!(rep.stats.static_nodes, 1);
        assert_eq!(rep.stats.dynamic_nodes, 1);
        assert_eq!(rep.stats.static_bvh_reuses, 2);
        assert_eq!(rep.findings.len(), 1, "expected only frame 30 collision: {:?}", rep.findings);
        assert_eq!(rep.findings[0].frame, Some(30));
        assert_eq!(rep.findings[0].category, "mesh_clipping");
        assert!(
            rep.findings[0].depth_mm.unwrap_or(0.0) > 40.0,
            "expected ~50mm penetration, got {:?}",
            rep.findings[0].depth_mm
        );
        assert!(rep.should_fail);
    }

    #[test]
    fn separated_at_f0_then_clipping_is_never_silently_approved_and_ambiguous_rules_fail() {
        // Separated at f0 (x=0.210 -> 10mm gap), then overlaps by 0.8mm at f30 (x=0.1992)!
        let glb = build_animated_boxes_glb(&[
            BoxSpec {
                name: "post",
                half: [0.10, 0.10, 0.10],
                pos_t0: [0.0, 0.0, 0.0],
                pos_t1: None,
                rotate_quad_loops: false,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: true,
                textured_mat: false,
                collapse_first_tri_uv: false,
            },
            BoxSpec {
                name: "arm",
                half: [0.10, 0.10, 0.10],
                pos_t0: [0.210, 0.0, 0.0],
                pos_t1: Some([0.1992, 0.0, 0.0]),
                rotate_quad_loops: false,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: true,
                textured_mat: false,
                collapse_first_tri_uv: false,
            },
        ]);
        // max_depth_mm = 1.0, max_deepening_mm = 0.1, allow_new_contact = false (default):
        // 0.8mm overlap at f30 MUST NOT be silently approved!
        let opts = LintOptions {
            clip: Some("sweep".to_string()),
            frames: vec![0, 30],
            fps_num: 30,
            fps_den: 1,
            contact_tol_mm: 0.20,
            approved_contacts: vec![ApprovedContact {
                pair_a: "arm".to_string(),
                pair_b: "post".to_string(),
                max_depth_mm: 1.0,
                max_deepening_mm: Some(0.1),
                allow_new_contact: false,
                reason: None,
            }],
            fail_on: FailOnMode::Error,
            ..LintOptions::default()
        };
        let rep = run_glb_lint(Path::new("sep.glb"), &glb, &opts).unwrap();
        assert!(
            rep.should_fail && rep.new_or_worse_errors == 1,
            "separated-at-f0 0.8mm contact must not be silently approved: {:?}",
            rep.findings
        );

        // Even with allow_new_contact = true, max_deepening_mm = 0.1 treats absent f0 as 0.0mm -> 0.8 > 0.1 STILL FAILS!
        let mut opts_allow_new = opts.clone();
        opts_allow_new.approved_contacts[0].allow_new_contact = true;
        let rep_deep = run_glb_lint(Path::new("sep.glb"), &glb, &opts_allow_new).unwrap();
        assert!(
            rep_deep.should_fail && rep_deep.findings.iter().any(|f| f.category == "deepening_contact"),
            "0.8mm new contact must violate max_deepening_mm=0.1 relative to 0.0mm rest: {:?}",
            rep_deep.findings
        );

        // Overlapping ambiguous approved_contacts rules MUST fail with an explicit error!
        let mut opts_amb = opts.clone();
        opts_amb.approved_contacts.push(ApprovedContact {
            pair_a: "*".to_string(),
            pair_b: "post".to_string(),
            max_depth_mm: 2.0,
            max_deepening_mm: None,
            allow_new_contact: true,
            reason: None,
        });
        assert!(
            run_glb_lint(Path::new("sep.glb"), &glb, &opts_amb).is_err(),
            "ambiguous overlapping approved_contacts rules must return an error"
        );
    }

    #[test]
    fn baseline_mismatch_disables_suppression_and_rejects_bad_schema() {
        let glb = build_animated_boxes_glb(&[
            BoxSpec {
                name: "a",
                half: [0.10, 0.10, 0.10],
                pos_t0: [0.0, 0.0, 0.0],
                pos_t1: None,
                rotate_quad_loops: false,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: true,
                textured_mat: false,
                collapse_first_tri_uv: false,
            },
            BoxSpec {
                name: "b",
                half: [0.10, 0.10, 0.10],
                pos_t0: [0.15, 0.0, 0.0], // 50mm overlap
                pos_t1: None,
                rotate_quad_loops: false,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: true,
                textured_mat: false,
                collapse_first_tri_uv: false,
            },
        ]);
        let opts_base = LintOptions {
            frames: vec![0],
            fps_num: 30,
            fps_den: 1,
            camera: Some(LintCamera::parse_csv("0,0,2,0,0,0,35").unwrap()),
            fail_on: FailOnMode::Error,
            ..LintOptions::default()
        };
        let rep0 = run_glb_lint(Path::new("base.glb"), &glb, &opts_base).unwrap();
        let baseline = rep0.to_baseline();

        // Changing camera MUST disable baseline suppression so the 50mm error stays `New` and fails `--fail-on error`!
        let mut opts_cam_chg = opts_base.clone();
        opts_cam_chg.camera = Some(LintCamera::parse_csv("2,1,2,0,0,0,40").unwrap());
        opts_cam_chg.baseline = Some(baseline.clone());
        let rep_cam = run_glb_lint(Path::new("base.glb"), &glb, &opts_cam_chg).unwrap();
        assert!(rep_cam.baseline_incompatible);
        assert!(rep_cam.baseline_suppression_disabled);
        assert_eq!(rep_cam.existing_findings, 0, "mismatched baseline must NOT suppress errors as Existing");
        assert!(rep_cam.should_fail, "unsuppressed error must fail --fail-on error");

        // Changing FPS MUST also disable baseline suppression!
        let mut opts_fps = opts_base.clone();
        opts_fps.fps_num = 24;
        opts_fps.baseline = Some(baseline.clone());
        let rep_fps = run_glb_lint(Path::new("base.glb"), &glb, &opts_fps).unwrap();
        assert!(rep_fps.baseline_incompatible);
        assert_eq!(rep_fps.existing_findings, 0);
        assert!(rep_fps.should_fail);

        // Wrong baseline schema MUST fail loudly with Err!
        let mut bad_base = baseline;
        bad_base.schema = "wrong.schema.v0".to_string();
        let mut opts_bad = opts_base;
        opts_bad.baseline = Some(bad_base);
        assert!(run_glb_lint(Path::new("base.glb"), &glb, &opts_bad).is_err());
    }

    #[test]
    fn sample_and_lint_cover_mirrored_instance_advisory_repeated_materials_u16_uvs_strips_orphans_and_deformed_collapse() {
        // Construct a single GLB testing:
        // - Active scene node 0: multi-primitive mesh with TWO primitives sharing the EXACT same material name ("shared_mat"):
        //     prim 0: TriangleStrip using normalized U16 TEXCOORD_1 (upright, clean!)
        //     prim 1: Triangles using shared_mat with NO UVs (missing_uv on prim:1, distinct fingerprint!)
        // - Active scene node 1: mirrored instance (`scale = [-1, 1, 1]`) with clean upright local UVs -> Advisory `uv_mirrored_instance`!
        // - Active scene node 2: morphed triangle whose morph target collapses v1 & v2 onto v0 at t=1.0 -> `deformed_uv_collapse` at frame 30!
        // - Orphan node 3 (NOT in scenes[0].nodes) overlapping node 0 -> MUST BE IGNORED because it is outside active scene!
        let mut bin = Vec::new();
        let png_img = image::RgbaImage::from_pixel(2, 2, image::Rgba([200, 200, 200, 255]));
        let mut png_bytes = Vec::new();
        png_img.write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png).unwrap();
        pad4(&mut bin);
        let img_off = bin.len();
        bin.extend_from_slice(&png_bytes);

        // Prim 0: 4-vert TriangleStrip quad in XY plane at z=0
        let strip_pos: Vec<f32> = vec![
            0.0, 0.0, 0.0,
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            1.0, 1.0, 0.0,
        ];
        let (sp_off, sp_len) = push_f32_slice(&mut bin, &strip_pos);
        // Normalized U16 UVs for upright glTF V-down strip: (0,1), (1,1), (0,0), (1,0)
        let strip_uv_u16: Vec<u16> = vec![0, 65535, 65535, 65535, 0, 0, 65535, 0];
        let (su_off, su_len) = push_u16_slice(&mut bin, &strip_uv_u16);

        // Prim 1: separate triangle with same textured material `shared_mat` but NO TEXCOORD_1!
        let p1_pos: Vec<f32> = vec![2.0, 0.0, 0.0, 2.5, 0.0, 0.0, 2.0, 0.5, 0.0];
        let (p1_off, p1_len) = push_f32_slice(&mut bin, &p1_pos);

        // Node 1 (mirrored scale [-1, 1, 1]): single CCW triangle with upright local glTF UVs
        let m_pos: Vec<f32> = vec![5.0, 0.0, 0.0, 6.0, 0.0, 0.0, 5.0, 1.0, 0.0];
        let (mp_off, mp_len) = push_f32_slice(&mut bin, &m_pos);
        let m_uv: Vec<f32> = vec![0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        let (mu_off, mu_len) = push_f32_slice(&mut bin, &m_uv);

        // Node 2 (morphed triangle collapsing to a single point at t=1.0s)
        let d_pos: Vec<f32> = vec![0.0, 5.0, 0.0, 1.0, 5.0, 0.0, 0.0, 6.0, 0.0];
        let (dp_off, dp_len) = push_f32_slice(&mut bin, &d_pos);
        let d_uv: Vec<f32> = vec![0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        let (du_off, du_len) = push_f32_slice(&mut bin, &d_uv);
        let d_morph: Vec<f32> = vec![0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0];
        let (dm_off, dm_len) = push_f32_slice(&mut bin, &d_morph);
        let (t_off, t_len) = push_f32_slice(&mut bin, &[0.0f32, 1.0f32]);
        let (w_off, w_len) = push_f32_slice(&mut bin, &[0.0f32, 1.0f32]);
        pad4(&mut bin);

        let root = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0, 1, 2] }],
            "nodes": [
                { "name": "multi_prim", "mesh": 0, "extras": { "bluedraft_node_id": "multi_prim" } },
                { "name": "mirrored_panel", "mesh": 1, "scale": [-1.0, 1.0, 1.0], "extras": { "bluedraft_node_id": "mirrored_panel" } },
                { "name": "morph_collapse", "mesh": 2, "extras": { "bluedraft_node_id": "morph_collapse" } },
                { "name": "orphan_unused", "mesh": 0, "extras": { "bluedraft_node_id": "orphan_unused" } }
            ],
            "meshes": [
                {
                    "name": "multi_prim",
                    "primitives": [
                        { "attributes": { "POSITION": 0, "TEXCOORD_1": 1 }, "material": 0, "mode": 5 },
                        { "attributes": { "POSITION": 2 }, "material": 0, "mode": 4 }
                    ]
                },
                {
                    "name": "mirrored_panel",
                    "primitives": [
                        { "attributes": { "POSITION": 3, "TEXCOORD_0": 4 }, "material": 1, "mode": 4 }
                    ]
                },
                {
                    "name": "morph_collapse",
                    "weights": [0.0],
                    "primitives": [
                        { "attributes": { "POSITION": 5, "TEXCOORD_0": 6 }, "targets": [{ "POSITION": 7 }], "material": 1, "mode": 4 }
                    ]
                }
            ],
            "materials": [
                {
                    "name": "shared_mat",
                    "pbrMetallicRoughness": {
                        "baseColorTexture": { "index": 0, "texCoord": 1 }
                    }
                },
                {
                    "name": "plain_mat",
                    "pbrMetallicRoughness": { "baseColorFactor": [0.7, 0.7, 0.7, 1.0] }
                }
            ],
            "textures": [{ "source": 0 }],
            "images": [{ "bufferView": 0, "mimeType": "image/png" }],
            "animations": [{
                "name": "collapse",
                "samplers": [{ "input": 8, "output": 9, "interpolation": "LINEAR" }],
                "channels": [{ "sampler": 0, "target": { "node": 2, "path": "weights" } }]
            }],
            "accessors": [
                { "bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 2, "componentType": 5123, "normalized": true, "count": 4, "type": "VEC2" },
                { "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3", "min": [2.0, 0.0, 0.0], "max": [2.5, 0.5, 0.0] },
                { "bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC3", "min": [5.0, 0.0, 0.0], "max": [6.0, 1.0, 0.0] },
                { "bufferView": 5, "componentType": 5126, "count": 3, "type": "VEC2" },
                { "bufferView": 6, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 5.0, 0.0], "max": [1.0, 6.0, 0.0] },
                { "bufferView": 7, "componentType": 5126, "count": 3, "type": "VEC2" },
                { "bufferView": 8, "componentType": 5126, "count": 3, "type": "VEC3", "min": [-1.0, -1.0, 0.0], "max": [0.0, 0.0, 0.0] },
                { "bufferView": 9, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0] },
                { "bufferView": 10, "componentType": 5126, "count": 2, "type": "SCALAR" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": img_off, "byteLength": png_bytes.len() },
                { "buffer": 0, "byteOffset": sp_off, "byteLength": sp_len, "target": 34962 },
                { "buffer": 0, "byteOffset": su_off, "byteLength": su_len, "target": 34962 },
                { "buffer": 0, "byteOffset": p1_off, "byteLength": p1_len, "target": 34962 },
                { "buffer": 0, "byteOffset": mp_off, "byteLength": mp_len, "target": 34962 },
                { "buffer": 0, "byteOffset": mu_off, "byteLength": mu_len, "target": 34962 },
                { "buffer": 0, "byteOffset": dp_off, "byteLength": dp_len, "target": 34962 },
                { "buffer": 0, "byteOffset": du_off, "byteLength": du_len, "target": 34962 },
                { "buffer": 0, "byteOffset": dm_off, "byteLength": dm_len, "target": 34962 },
                { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
                { "buffer": 0, "byteOffset": w_off, "byteLength": w_len }
            ],
            "buffers": [{ "byteLength": bin.len() }]
        });
        let glb = Glb {
            header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
            json: Cow::Owned(serde_json::to_vec(&root).unwrap()),
            bin: Some(Cow::Owned(bin)),
        }
        .to_vec()
        .unwrap();

        let opts = LintOptions {
            clip: Some("collapse".to_string()),
            frames: vec![0, 30],
            fps_num: 30,
            fps_den: 1,
            ..LintOptions::default()
        };
        let rep = run_glb_lint(Path::new("coverage.glb"), &glb, &opts).unwrap();
        // Active scene has 3 nodes, orphan node 3 must NOT appear!
        assert_eq!(rep.stats.mesh_nodes, 3, "orphan node outside active scene must be excluded");
        assert!(rep.findings.iter().all(|f| !f.target_a.contains("orphan_unused")));
        // Prim 0 (TriangleStrip + normalized U16 TEXCOORD_1) must have ZERO UV defects!
        assert!(
            rep.findings.iter().all(|f| !f.target_a.contains("multi_prim::prim:0")),
            "prim:0 normalized U16 TEXCOORD_1 strip should be clean: {:?}",
            rep.findings
        );
        // Prim 1 (same material name `shared_mat`, missing TEXCOORD_1) must be caught cleanly with `prim:1` identity!
        assert!(
            rep.findings.iter().any(|f| f.category == "missing_uv" && f.target_a.contains("prim:1::uv1::shared_mat")),
            "prim:1 missing TEXCOORD_1 must be caught separately from prim:0: {:?}",
            rep.findings
        );
        // Mirrored negative-scale instance must be reported as Advisory (not Warning!)
        assert!(
            rep.findings.iter().any(|f| f.category == "uv_mirrored_instance" && f.severity == LintSeverity::Advisory),
            "mirrored instance UVs should be Advisory: {:?}",
            rep.findings
        );
        // Later-frame morph collapse at frame 30 must be caught on BOTH `--frames 0,30` AND `--frames 30`!
        assert!(
            rep.findings.iter().any(|f| f.category == "deformed_uv_collapse" && f.frame == Some(30)),
            "later-frame deformed UV collapse must be caught at frame 30: {:?}",
            rep.findings
        );
        let opts_f30_only = LintOptions {
            clip: Some("collapse".to_string()),
            frames: vec![30],
            fps_num: 30,
            fps_den: 1,
            ..LintOptions::default()
        };
        let rep_f30 = run_glb_lint(Path::new("coverage.glb"), &glb, &opts_f30_only).unwrap();
        assert!(
            rep_f30.findings.iter().any(|f| f.category == "deformed_uv_collapse" && f.frame == Some(30)),
            "first-pose morph collapse on --frames 30 must be caught identically to --frames 0,30: {:?}",
            rep_f30.findings
        );
    }

    #[test]
    fn lint_catches_coplanar_10mm_cubes_missing_policy_digest_animated_scale_and_khr_texture_transform() {
        use gltf::binary::Glb;
        use std::borrow::Cow;

        // 1. Coplanar 10 mm cubes, centers 6 mm apart on X (true depth 4.0 mm):
        //    2-triangle faces MUST fail a 3.5 mm approved cap (never 3.333 mm!) and pass 4.1 mm cap.
        let cubes_glb = build_animated_boxes_glb(&[
            BoxSpec {
                name: "box_a",
                half: [0.005, 0.005, 0.005],
                pos_t0: [0.0, 0.0, 0.0],
                pos_t1: None,
                rotate_quad_loops: false,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: true,
                textured_mat: false,
                collapse_first_tri_uv: false,
            },
            BoxSpec {
                name: "box_b",
                half: [0.005, 0.005, 0.005],
                pos_t0: [0.006, 0.0, 0.0],
                pos_t1: None,
                rotate_quad_loops: false,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: true,
                textured_mat: false,
                collapse_first_tri_uv: false,
            },
        ]);
        let opts_cap35 = LintOptions {
            frames: vec![0],
            check_uvs: false,
            fail_on: FailOnMode::Error,
            approved_contacts: vec![ApprovedContact {
                pair_a: "*box_a*".into(),
                pair_b: "*box_b*".into(),
                max_depth_mm: 3.5,
                max_deepening_mm: None,
                allow_new_contact: false,
                reason: Some("tight cap".into()),
            }],
            ..LintOptions::default()
        };
        let r35 = run_glb_lint(Path::new("cubes.glb"), &cubes_glb, &opts_cap35).unwrap();
        assert!(r35.should_fail, "4.0mm coplanar cubes must FAIL 3.5mm cap: {:?}", r35.findings);
        assert!(
            r35.findings.iter().any(|f| f.depth_mm.map(|d| (d - 4.0).abs() < 0.05).unwrap_or(false)),
            "2-tri coplanar cubes must measure 4.0 mm, got: {:?}",
            r35.findings
        );
        let opts_cap41 = LintOptions {
            approved_contacts: vec![ApprovedContact {
                pair_a: "*box_a*".into(),
                pair_b: "*box_b*".into(),
                max_depth_mm: 4.1,
                max_deepening_mm: None,
                allow_new_contact: false,
                reason: Some("4.1mm cap".into()),
            }],
            ..opts_cap35.clone()
        };
        let r41 = run_glb_lint(Path::new("cubes.glb"), &cubes_glb, &opts_cap41).unwrap();
        assert!(!r41.should_fail, "4.0mm coplanar cubes must PASS 4.1mm cap: {:?}", r41.findings);

        // 2. Legacy baseline missing `policy_digest` MUST disable suppression!
        let r_raw = run_glb_lint(Path::new("cubes.glb"), &cubes_glb, &LintOptions {
            frames: vec![0],
            check_uvs: false,
            ..LintOptions::default()
        }).unwrap();
        let mut legacy_base = r_raw.to_baseline();
        legacy_base.policy_digest.clear();
        let r_legacy = run_glb_lint(Path::new("cubes.glb"), &cubes_glb, &LintOptions {
            frames: vec![0],
            check_uvs: false,
            contact_tol_mm: 0.1,
            fail_on: FailOnMode::Warning,
            baseline: Some(legacy_base),
            ..LintOptions::default()
        }).unwrap();
        assert!(r_legacy.baseline_suppression_disabled, "missing policy_digest must disable suppression");
        assert!(r_legacy.should_fail, "legacy baseline without policy_digest must NOT suppress findings");
        assert_eq!(r_legacy.existing_findings, 0);

        // 3. Animated X scale 1 -> 100 (fails BOTH `--frames 0,30` AND `--frames 30`)
        //    AND KHR_texture_transform.texCoord=1 with collapsed UV1 & valid UV0 (fails identically to direct UV1!).
        let mut bin = Vec::new();
        let push_f32 = |buf: &mut Vec<u8>, vals: &[f32]| -> (usize, usize) {
            while buf.len() % 4 != 0 { buf.push(0); }
            let off = buf.len();
            for &v in vals { buf.extend_from_slice(&v.to_le_bytes()); }
            (off, buf.len() - off)
        };
        let png_bytes: &[u8] = &[
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
            0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08, 0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00,
            0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E,
            0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        let img_off = bin.len();
        bin.extend_from_slice(png_bytes);

        let (p_off, p_len) = push_f32(&mut bin, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let (uv0_off, uv0_len) = push_f32(&mut bin, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        let (uv1_bad_off, uv1_bad_len) = push_f32(&mut bin, &[0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
        let (t_off, t_len) = push_f32(&mut bin, &[0.0, 1.0]);
        let (s_off, s_len) = push_f32(&mut bin, &[1.0, 1.0, 1.0, 100.0, 1.0, 1.0]);

        let root = serde_json::json!({
            "asset": { "version": "2.0" },
            "extensionsUsed": ["KHR_texture_transform"],
            "scene": 0,
            "scenes": [{ "nodes": [0, 1] }],
            "images": [{ "bufferView": 0, "mimeType": "image/png" }],
            "textures": [{ "source": 0 }],
            "materials": [
                { "name": "scale_mat", "pbrMetallicRoughness": { "baseColorTexture": { "index": 0, "texCoord": 0 } } },
                {
                    "name": "khr_uv1_mat",
                    "pbrMetallicRoughness": {
                        "baseColorTexture": {
                            "index": 0,
                            "extensions": { "KHR_texture_transform": { "texCoord": 1 } }
                        }
                    }
                }
            ],
            "meshes": [
                { "primitives": [{ "attributes": { "POSITION": 0, "TEXCOORD_0": 1 }, "material": 0 }] },
                { "primitives": [{ "attributes": { "POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 2 }, "material": 1 }] }
            ],
            "nodes": [
                { "name": "anim_scale", "mesh": 0, "translation": [0.0, 0.0, 0.0] },
                { "name": "khr_quad", "mesh": 1, "translation": [0.0, 5.0, 0.0] }
            ],
            "animations": [{
                "name": "stretch_x",
                "samplers": [{ "input": 3, "output": 4, "interpolation": "LINEAR" }],
                "channels": [{ "sampler": 0, "target": { "node": 0, "path": "scale" } }]
            }],
            "accessors": [
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 0.0] },
                { "bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2" },
                { "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2" },
                { "bufferView": 4, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0] },
                { "bufferView": 5, "componentType": 5126, "count": 2, "type": "VEC3" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": img_off, "byteLength": png_bytes.len() },
                { "buffer": 0, "byteOffset": p_off, "byteLength": p_len, "target": 34962 },
                { "buffer": 0, "byteOffset": uv0_off, "byteLength": uv0_len, "target": 34962 },
                { "buffer": 0, "byteOffset": uv1_bad_off, "byteLength": uv1_bad_len, "target": 34962 },
                { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
                { "buffer": 0, "byteOffset": s_off, "byteLength": s_len }
            ],
            "buffers": [{ "byteLength": bin.len() }]
        });
        let glb = Glb {
            header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
            json: Cow::Owned(serde_json::to_vec(&root).unwrap()),
            bin: Some(Cow::Owned(bin)),
        }
        .to_vec()
        .unwrap();

        let rep_0_30 = run_glb_lint(Path::new("scale_khr.glb"), &glb, &LintOptions {
            clip: Some("stretch_x".into()),
            frames: vec![0, 30],
            fps_num: 30,
            fps_den: 1,
            fail_on: FailOnMode::Warning,
            ..LintOptions::default()
        }).unwrap();
        assert!(
            rep_0_30.findings.iter().any(|f| f.target_a.contains("anim_scale") && f.category == "deformed_uv_stretch" && f.frame == Some(30)),
            "animated X scale 1->100 must be caught on --frames 0,30: {:?}",
            rep_0_30.findings
        );
        assert!(
            rep_0_30.findings.iter().any(|f| f.target_a.contains("khr_quad::prim:0::uv1::khr_uv1_mat") && f.category == "uv_collapsed"),
            "KHR_texture_transform.texCoord=1 collapsed UV1 must be caught: {:?}",
            rep_0_30.findings
        );

        let rep_30 = run_glb_lint(Path::new("scale_khr.glb"), &glb, &LintOptions {
            clip: Some("stretch_x".into()),
            frames: vec![30],
            fps_num: 30,
            fps_den: 1,
            fail_on: FailOnMode::Warning,
            ..LintOptions::default()
        }).unwrap();
        assert!(
            rep_30.findings.iter().any(|f| f.target_a.contains("anim_scale") && f.category == "uv_stretch"),
            "animated X scale 1->100 must also be caught on --frames 30: {:?}",
            rep_30.findings
        );

        // 4. Open 14mm XY quad crossing centered 10mm cube MUST NOT be waived by a 5.1mm cap!
        let mut qbin = Vec::new();
        let push_q = |buf: &mut Vec<u8>, vals: &[f32]| -> (usize, usize) {
            while buf.len() % 4 != 0 { buf.push(0); }
            let off = buf.len();
            for &v in vals { buf.extend_from_slice(&v.to_le_bytes()); }
            (off, buf.len() - off)
        };
        let push_u16 = |buf: &mut Vec<u8>, vals: &[u16]| -> (usize, usize) {
            while buf.len() % 4 != 0 { buf.push(0); }
            let off = buf.len();
            for &v in vals { buf.extend_from_slice(&v.to_le_bytes()); }
            (off, buf.len() - off)
        };
        let h = 0.005f32;
        let cube_pos: Vec<f32> = vec![
            -h,-h, h,  h,-h, h,  h, h, h, -h, h, h,
             h,-h,-h, -h,-h,-h, -h, h,-h,  h, h,-h,
             h,-h, h,  h,-h,-h,  h, h,-h,  h, h, h,
            -h,-h,-h, -h,-h, h, -h, h, h, -h, h,-h,
            -h, h, h,  h, h, h,  h, h,-h, -h, h,-h,
            -h,-h,-h,  h,-h,-h,  h,-h, h, -h,-h, h,
        ];
        let mut cube_idx = Vec::new();
        for f in 0..6u16 {
            let b = f * 4;
            cube_idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        }
        let (cp_off, cp_len) = push_q(&mut qbin, &cube_pos);
        let (ci_off, ci_len) = push_u16(&mut qbin, &cube_idx);
        let (qp_off, qp_len) = push_q(&mut qbin, &[
            -0.007, -0.007, 0.0,  0.007, -0.007, 0.0,  0.007, 0.007, 0.0,
            -0.007, -0.007, 0.0,  0.007,  0.007, 0.0, -0.007, 0.007, 0.0,
        ]);
        let open_cube_root = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0, 1] }],
            "meshes": [
                { "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] },
                { "primitives": [{ "attributes": { "POSITION": 2 } }] }
            ],
            "nodes": [
                { "name": "solid_cube", "mesh": 0 },
                { "name": "open_quad", "mesh": 1 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 24, "type": "VEC3", "min": [-h,-h,-h], "max": [h,h,h] },
                { "bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR" },
                { "bufferView": 2, "componentType": 5126, "count": 6, "type": "VEC3", "min": [-0.007,-0.007,0.0], "max": [0.007,0.007,0.0] }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": cp_off, "byteLength": cp_len, "target": 34962 },
                { "buffer": 0, "byteOffset": ci_off, "byteLength": ci_len, "target": 34963 },
                { "buffer": 0, "byteOffset": qp_off, "byteLength": qp_len, "target": 34962 }
            ],
            "buffers": [{ "byteLength": qbin.len() }]
        });
        let open_cube_glb = Glb {
            header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
            json: Cow::Owned(serde_json::to_vec(&open_cube_root).unwrap()),
            bin: Some(Cow::Owned(qbin)),
        }.to_vec().unwrap();
        let rep_open = run_glb_lint(Path::new("open_cube.glb"), &open_cube_glb, &LintOptions {
            frames: vec![0],
            check_uvs: false,
            fail_on: FailOnMode::Error,
            approved_contacts: vec![ApprovedContact {
                pair_a: "*solid_cube*".into(),
                pair_b: "*open_quad*".into(),
                max_depth_mm: 5.1,
                max_deepening_mm: None,
                allow_new_contact: false,
                reason: Some("should NOT waive open sheet".into()),
            }],
            ..LintOptions::default()
        }).unwrap();
        assert!(rep_open.should_fail, "open quad crossing closed cube must NEVER be waived by a 5.1mm cap: {:?}", rep_open.findings);
        assert!(rep_open.findings.iter().any(|f| f.category == "sheet_crossing"));

        // 5. Deepening 10mm cube X=5 -> 3mm (overlap grows 5mm -> 7mm) MUST fail 5.1mm cap + 0.25mm deepening!
        let deep_cubes = build_animated_boxes_glb(&[
            BoxSpec {
                name: "cube_static",
                half: [0.005, 0.005, 0.005],
                pos_t0: [0.0, 0.0, 0.0],
                pos_t1: None,
                rotate_quad_loops: false,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: false,
                textured_mat: false,
                collapse_first_tri_uv: false,
            },
            BoxSpec {
                name: "cube_slide",
                half: [0.005, 0.005, 0.005],
                pos_t0: [0.005, 0.0, 0.0],
                pos_t1: Some([0.003, 0.0, 0.0]),
                rotate_quad_loops: false,
                uv_scale: [1.0, 1.0],
                flip_uv: false,
                include_uv: false,
                textured_mat: false,
                collapse_first_tri_uv: false,
            },
        ]);
        let rep_deep = run_glb_lint(Path::new("deep_cubes.glb"), &deep_cubes, &LintOptions {
            frames: vec![0, 30],
            fps_num: 30,
            fps_den: 1,
            check_uvs: false,
            fail_on: FailOnMode::Warning,
            approved_contacts: vec![ApprovedContact {
                pair_a: "*cube_static*".into(),
                pair_b: "*cube_slide*".into(),
                max_depth_mm: 5.1,
                max_deepening_mm: Some(0.25),
                allow_new_contact: false,
                reason: Some("5mm rest contact".into()),
            }],
            ..LintOptions::default()
        }).unwrap();
        assert!(rep_deep.should_fail, "overlap growing 5->7mm MUST fail 5.1mm cap and 0.25mm deepening: {:?}", rep_deep.findings);
        assert!(
            rep_deep.findings.iter().any(|f| f.frame == Some(30) && f.depth_mm.map(|d| (d - 7.0).abs() < 0.05).unwrap_or(false)),
            "f30 must report 7.0 mm monotonic separation depth: {:?}",
            rep_deep.findings
        );

        // 6. Small-scale UV right triangle (legs 100, scale (0.001,0.001,0.001) -> (0.00001,0.001,0.001))
        //    MUST fail BOTH `--frames 0,30` AND `--frames 30` with 100x stretch!
        let mut sbin = Vec::new();
        let push_s = |buf: &mut Vec<u8>, vals: &[f32]| -> (usize, usize) {
            while buf.len() % 4 != 0 { buf.push(0); }
            let off = buf.len();
            for &v in vals { buf.extend_from_slice(&v.to_le_bytes()); }
            (off, buf.len() - off)
        };
        let (sp_off, sp_len) = push_s(&mut sbin, &[0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0, 0.0]);
        let (su_off, su_len) = push_s(&mut sbin, &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        let (st_off, st_len) = push_s(&mut sbin, &[0.0, 1.0]);
        let (ss_off, ss_len) = push_s(&mut sbin, &[0.001, 0.001, 0.001, 0.00001, 0.001, 0.001]);
        let small_root = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0, "TEXCOORD_0": 1 } }] }],
            "nodes": [{ "name": "small_scale_tri", "mesh": 0, "scale": [0.001, 0.001, 0.001] }],
            "animations": [{
                "name": "shrink_x",
                "samplers": [{ "input": 2, "output": 3, "interpolation": "LINEAR" }],
                "channels": [{ "sampler": 0, "target": { "node": 0, "path": "scale" } }]
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [100.0, 100.0, 0.0] },
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2" },
                { "bufferView": 2, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0] },
                { "bufferView": 3, "componentType": 5126, "count": 2, "type": "VEC3" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": sp_off, "byteLength": sp_len, "target": 34962 },
                { "buffer": 0, "byteOffset": su_off, "byteLength": su_len, "target": 34962 },
                { "buffer": 0, "byteOffset": st_off, "byteLength": st_len },
                { "buffer": 0, "byteOffset": ss_off, "byteLength": ss_len }
            ],
            "buffers": [{ "byteLength": sbin.len() }]
        });
        let small_glb = Glb {
            header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
            json: Cow::Owned(serde_json::to_vec(&small_root).unwrap()),
            bin: Some(Cow::Owned(sbin)),
        }.to_vec().unwrap();
        let rep_small_0_30 = run_glb_lint(Path::new("small_scale.glb"), &small_glb, &LintOptions {
            clip: Some("shrink_x".into()),
            frames: vec![0, 30],
            fps_num: 30,
            fps_den: 1,
            fail_on: FailOnMode::Warning,
            ..LintOptions::default()
        }).unwrap();
        assert!(
            rep_small_0_30.should_fail && rep_small_0_30.findings.iter().any(|f| f.category == "deformed_uv_stretch" && f.frame == Some(30)),
            "0.001 -> 0.00001 animated scale must fail --frames 0,30 with 100x stretch: {:?}",
            rep_small_0_30.findings
        );

        // 7. Codex M2A-1 end-to-end lint repros:
        //    (a) Subdivided 324-tri convex cubes X=5 -> 4 mm must fail 5.1mm cap + 0.25mm deepening!
        //    (b) Recessed -X face non-convex cube X=5 -> 4 mm must fail 5.1mm cap + 0.25mm deepening!
        //    (c) Doubled open 5-face shell vs closed cube at (5,1,1) mm must fail 5.1mm cap as sheet_crossing!
        let build_two_mesh_anim_glb = |name_a: &str,
                                       verts_a: &[[f32; 3]],
                                       idx_a: &[u16],
                                       name_b: &str,
                                       verts_b: &[[f32; 3]],
                                       idx_b: &[u16],
                                       b_t0: [f32; 3],
                                       b_t1: [f32; 3]| -> Vec<u8> {
            let mut bin = Vec::new();
            let push_v3 = |buf: &mut Vec<u8>, pts: &[[f32; 3]]| -> (usize, usize, [f32; 3], [f32; 3]) {
                while buf.len() % 4 != 0 { buf.push(0); }
                let off = buf.len();
                let mut mn = [f32::INFINITY; 3];
                let mut mx = [f32::NEG_INFINITY; 3];
                for p in pts {
                    for k in 0..3 {
                        mn[k] = mn[k].min(p[k]);
                        mx[k] = mx[k].max(p[k]);
                        buf.extend_from_slice(&p[k].to_le_bytes());
                    }
                }
                (off, buf.len() - off, mn, mx)
            };
            let push_u16 = |buf: &mut Vec<u8>, idx: &[u16]| -> (usize, usize) {
                while buf.len() % 4 != 0 { buf.push(0); }
                let off = buf.len();
                for &i in idx { buf.extend_from_slice(&i.to_le_bytes()); }
                (off, buf.len() - off)
            };
            let push_f32 = |buf: &mut Vec<u8>, vals: &[f32]| -> (usize, usize) {
                while buf.len() % 4 != 0 { buf.push(0); }
                let off = buf.len();
                for &v in vals { buf.extend_from_slice(&v.to_le_bytes()); }
                (off, buf.len() - off)
            };
            let (pa_off, pa_len, pa_min, pa_max) = push_v3(&mut bin, verts_a);
            let (ia_off, ia_len) = push_u16(&mut bin, idx_a);
            let (pb_off, pb_len, pb_min, pb_max) = push_v3(&mut bin, verts_b);
            let (ib_off, ib_len) = push_u16(&mut bin, idx_b);
            let (t_off, t_len) = push_f32(&mut bin, &[0.0, 1.0]);
            let (tr_off, tr_len) = push_f32(&mut bin, &[b_t0[0], b_t0[1], b_t0[2], b_t1[0], b_t1[1], b_t1[2]]);
            let root = serde_json::json!({
                "asset": { "version": "2.0" },
                "scene": 0,
                "scenes": [{ "nodes": [0, 1] }],
                "meshes": [
                    { "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] },
                    { "primitives": [{ "attributes": { "POSITION": 2 }, "indices": 3 }] }
                ],
                "nodes": [
                    { "name": name_a, "mesh": 0 },
                    { "name": name_b, "mesh": 1, "translation": b_t0 }
                ],
                "animations": [{
                    "name": "slide",
                    "samplers": [{ "input": 4, "output": 5, "interpolation": "LINEAR" }],
                    "channels": [{ "sampler": 0, "target": { "node": 1, "path": "translation" } }]
                }],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": verts_a.len(), "type": "VEC3", "min": pa_min, "max": pa_max },
                    { "bufferView": 1, "componentType": 5123, "count": idx_a.len(), "type": "SCALAR" },
                    { "bufferView": 2, "componentType": 5126, "count": verts_b.len(), "type": "VEC3", "min": pb_min, "max": pb_max },
                    { "bufferView": 3, "componentType": 5123, "count": idx_b.len(), "type": "SCALAR" },
                    { "bufferView": 4, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0] },
                    { "bufferView": 5, "componentType": 5126, "count": 2, "type": "VEC3" }
                ],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": pa_off, "byteLength": pa_len, "target": 34962 },
                    { "buffer": 0, "byteOffset": ia_off, "byteLength": ia_len, "target": 34963 },
                    { "buffer": 0, "byteOffset": pb_off, "byteLength": pb_len, "target": 34962 },
                    { "buffer": 0, "byteOffset": ib_off, "byteLength": ib_len, "target": 34963 },
                    { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
                    { "buffer": 0, "byteOffset": tr_off, "byteLength": tr_len }
                ],
                "buffers": [{ "byteLength": bin.len() }]
            });
            Glb {
                header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
                json: Cow::Owned(serde_json::to_vec(&root).unwrap()),
                bin: Some(Cow::Owned(bin)),
            }.to_vec().unwrap()
        };

        let make_subdiv_cube = |n: usize, recess_neg_x: bool| -> (Vec<[f32; 3]>, Vec<u16>) {
            let mut verts = Vec::new();
            let mut idx = Vec::new();
            let s = 0.010f32;
            let h = 0.005f32;
            let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
                ([-h, -h,  h], [ s, 0.0, 0.0], [0.0,  s, 0.0]), // +Z
                ([ h, -h, -h], [-s, 0.0, 0.0], [0.0,  s, 0.0]), // -Z
                ([ h, -h,  h], [0.0, 0.0, -s], [0.0,  s, 0.0]), // +X
                ([-h, -h, -h], [0.0, 0.0,  s], [0.0,  s, 0.0]), // -X
                ([-h,  h,  h], [ s, 0.0, 0.0], [0.0, 0.0, -s]), // +Y
                ([-h, -h, -h], [ s, 0.0, 0.0], [0.0, 0.0,  s]), // -Y
            ];
            for (fi, (o, du, dv)) in faces.iter().enumerate() {
                let base = verts.len() as u16;
                for iy in 0..=n {
                    for ix in 0..=n {
                        let u = ix as f32 / n as f32;
                        let v = iy as f32 / n as f32;
                        let mut p = [
                            o[0] + du[0] * u + dv[0] * v,
                            o[1] + du[1] * u + dv[1] * v,
                            o[2] + du[2] * u + dv[2] * v,
                        ];
                        if recess_neg_x && fi == 3 && ix > 0 && ix < n && iy > 0 && iy < n {
                            p[0] += 0.0005; // 0.5mm recess on remote -X face
                        }
                        verts.push(p);
                    }
                }
                let stride = (n + 1) as u16;
                for iy in 0..(n as u16) {
                    for ix in 0..(n as u16) {
                        let i00 = base + iy * stride + ix;
                        let i10 = i00 + 1;
                        let i01 = i00 + stride;
                        let i11 = i01 + 1;
                        idx.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
                    }
                }
            }
            (verts, idx)
        };

        // 7a. Subdivided 432-tri (6x6x2x6) convex cubes X=5 -> 4 mm
        let (sv, si) = make_subdiv_cube(6, false);
        let subdiv_glb = build_two_mesh_anim_glb(
            "sub_a", &sv, &si, "sub_b", &sv, &si, [0.005, 0.0, 0.0], [0.004, 0.0, 0.0],
        );
        let rep_sub = run_glb_lint(Path::new("subdiv_cubes.glb"), &subdiv_glb, &LintOptions {
            clip: Some("slide".into()),
            frames: vec![0, 30],
            fps_num: 30,
            fps_den: 1,
            check_uvs: false,
            fail_on: FailOnMode::Warning,
            approved_contacts: vec![ApprovedContact {
                pair_a: "*sub_a*".into(),
                pair_b: "*sub_b*".into(),
                max_depth_mm: 5.1,
                max_deepening_mm: Some(0.25),
                allow_new_contact: false,
                reason: Some("5mm rest contact".into()),
            }],
            ..LintOptions::default()
        }).unwrap();
        assert!(rep_sub.should_fail, "subdivided 432-tri cubes X=5->4mm MUST fail 5.1mm cap: {:?}", rep_sub.findings);
        assert!(
            rep_sub.findings.iter().any(|f| f.frame == Some(30) && f.depth_mm.map(|d| (d - 6.0).abs() < 0.05).unwrap_or(false)),
            "f30 subdiv cube must report 6.0 mm depth: {:?}",
            rep_sub.findings
        );

        // 7b. Slightly non-convex cube A (0.5mm recess on remote -X face) X=5 -> 4 mm
        let (rv, ri) = make_subdiv_cube(2, true);
        let (bv, bi) = make_subdiv_cube(1, false);
        let rec_glb = build_two_mesh_anim_glb(
            "rec_a", &rv, &ri, "cube_b", &bv, &bi, [0.005, 0.0, 0.0], [0.004, 0.0, 0.0],
        );
        let rep_rec = run_glb_lint(Path::new("recessed_cube.glb"), &rec_glb, &LintOptions {
            clip: Some("slide".into()),
            frames: vec![0, 30],
            fps_num: 30,
            fps_den: 1,
            check_uvs: false,
            fail_on: FailOnMode::Warning,
            approved_contacts: vec![ApprovedContact {
                pair_a: "*rec_a*".into(),
                pair_b: "*cube_b*".into(),
                max_depth_mm: 5.1,
                max_deepening_mm: Some(0.25),
                allow_new_contact: false,
                reason: Some("5mm rest contact".into()),
            }],
            ..LintOptions::default()
        }).unwrap();
        assert!(rep_rec.should_fail, "recessed -X face cube X=5->4mm MUST fail 5.1mm cap + 0.25mm deepening: {:?}", rep_rec.findings);
        assert!(
            rep_rec.findings.iter().any(|f| f.frame == Some(30) && f.depth_mm.map(|d| (d - 6.0).abs() < 0.05).unwrap_or(false)),
            "f30 recessed cube must report 6.0 mm conservative separation depth: {:?}",
            rep_rec.findings
        );

        // 7c. Doubled open 5-face shell (missing +Z face, remaining 10 tris duplicated in reverse)
        let mut d_idx: Vec<u16> = bi[6..].to_vec(); // skip first face (+Z = 2 tris = 6 indices)
        let rev_d: Vec<u16> = d_idx.chunks_exact(3).flat_map(|c| [c[0], c[2], c[1]]).collect();
        d_idx.extend(rev_d);
        let dbl_glb = build_two_mesh_anim_glb(
            "doubled_shell", &bv, &d_idx, "solid_b", &bv, &bi, [0.005, 0.001, 0.001], [0.005, 0.001, 0.001],
        );
        let rep_dbl = run_glb_lint(Path::new("doubled_shell.glb"), &dbl_glb, &LintOptions {
            clip: Some("slide".into()),
            frames: vec![0],
            fps_num: 30,
            fps_den: 1,
            check_uvs: false,
            fail_on: FailOnMode::Warning,
            approved_contacts: vec![ApprovedContact {
                pair_a: "*doubled_shell*".into(),
                pair_b: "*solid_b*".into(),
                max_depth_mm: 5.1,
                max_deepening_mm: None,
                allow_new_contact: false,
                reason: Some("must NOT waive doubled open shell".into()),
            }],
            ..LintOptions::default()
        }).unwrap();
        assert!(rep_dbl.should_fail, "doubled open 5-face shell MUST NOT be waived by 5.1mm cap: {:?}", rep_dbl.findings);
        assert!(rep_dbl.findings.iter().any(|f| f.category == "sheet_crossing"));

        // 8. Codex Re-Audit #4 P0 repro: watertight extruded U-channel (back wall X=[-5,5], Y=[-20,20],
        //    arms X=[5,25] at Y=[-20,-10] and [10,20], Z=[-6,6]) vs 10mm cube B under cap=11.2mm,
        //    max_deepening_mm=0.25, allow_new_contact=false:
        //    - (5,0,0)->(4,0,0): actual separation grows 5->6 mm while hull stays 11mm -> MUST FAIL!
        //    - (5,0,0)->(5,0,0): stationary control -> MUST PASS!
        //    - (14,0,0)->(12,0,0): cavity control -> MUST PASS!
        //    - (9,0,0)->(7,0,0): 1->3 mm deepening -> MUST FAIL!
        let make_u_channel = || -> (Vec<[f32; 3]>, Vec<u16>) {
            let poly: [(f32, f32); 8] = [
                (-0.005, -0.020), ( 0.025, -0.020), ( 0.025, -0.010), ( 0.005, -0.010),
                ( 0.005,  0.010), ( 0.025,  0.010), ( 0.025,  0.020), (-0.005,  0.020),
            ];
            let z0 = -0.006f32;
            let z1 = 0.006f32;
            let mut verts: Vec<[f32; 3]> = Vec::with_capacity(16);
            for &(x, y) in &poly { verts.push([x, y, z1]); }
            for &(x, y) in &poly { verts.push([x, y, z0]); }
            let cap_tris: [(u16, u16, u16); 6] = [
                (0, 1, 2), (0, 2, 3),
                (0, 3, 4), (0, 4, 7),
                (4, 5, 6), (4, 6, 7),
            ];
            let mut idx: Vec<u16> = Vec::new();
            for &(a, b, c) in &cap_tris { idx.extend_from_slice(&[a, b, c]); }
            for &(a, b, c) in &cap_tris { idx.extend_from_slice(&[8 + a, 8 + c, 8 + b]); }
            for i in 0..8u16 {
                let j = (i + 1) % 8;
                idx.extend_from_slice(&[i, 8 + i, 8 + j, i, 8 + j, j]);
            }
            (verts, idx)
        };
        let (uv, ui) = make_u_channel();
        let u_rule = vec![ApprovedContact {
            pair_a: "*u_channel*".into(),
            pair_b: "*cube_b*".into(),
            max_depth_mm: 11.2,
            max_deepening_mm: Some(0.25),
            allow_new_contact: false,
            reason: Some("U-channel back wall contact".into()),
        }];
        let u_5_to_4 = build_two_mesh_anim_glb("u_channel", &uv, &ui, "cube_b", &bv, &bi, [0.005, 0.0, 0.0], [0.004, 0.0, 0.0]);
        let rep_u_deep = run_glb_lint(Path::new("u_5_to_4.glb"), &u_5_to_4, &LintOptions {
            clip: Some("slide".into()), frames: vec![0, 30], fps_num: 30, fps_den: 1,
            check_uvs: false, fail_on: FailOnMode::Warning, approved_contacts: u_rule.clone(), ..LintOptions::default()
        }).unwrap();
        assert!(rep_u_deep.should_fail, "U-channel 5->4mm (true separation 5->6mm) MUST FAIL 0.25mm deepening: {:?}", rep_u_deep.findings);
        assert!(
            rep_u_deep.findings.iter().any(|f| f.frame == Some(30) && f.category == "deepening_contact" && f.depth_mm.map(|d| (d - 6.0).abs() < 0.1).unwrap_or(false)),
            "U-channel f30 must report ~6.0mm deepening_contact: {:?}", rep_u_deep.findings
        );

        let u_5_to_5 = build_two_mesh_anim_glb("u_channel", &uv, &ui, "cube_b", &bv, &bi, [0.005, 0.0, 0.0], [0.005, 0.0, 0.0]);
        let rep_u_stat = run_glb_lint(Path::new("u_5_to_5.glb"), &u_5_to_5, &LintOptions {
            clip: Some("slide".into()), frames: vec![0, 30], fps_num: 30, fps_den: 1,
            check_uvs: false, fail_on: FailOnMode::Warning, approved_contacts: u_rule.clone(), ..LintOptions::default()
        }).unwrap();
        assert!(!rep_u_stat.should_fail, "U-channel stationary 5->5mm control MUST PASS: {:?}", rep_u_stat.findings);

        let u_14_to_12 = build_two_mesh_anim_glb("u_channel", &uv, &ui, "cube_b", &bv, &bi, [0.014, 0.0, 0.0], [0.012, 0.0, 0.0]);
        let rep_u_cav = run_glb_lint(Path::new("u_14_to_12.glb"), &u_14_to_12, &LintOptions {
            clip: Some("slide".into()), frames: vec![0, 30], fps_num: 30, fps_den: 1,
            check_uvs: false, fail_on: FailOnMode::Warning, approved_contacts: u_rule.clone(), ..LintOptions::default()
        }).unwrap();
        assert!(!rep_u_cav.should_fail, "U-channel cavity 14->12mm control MUST PASS: {:?}", rep_u_cav.findings);

        let u_9_to_7 = build_two_mesh_anim_glb("u_channel", &uv, &ui, "cube_b", &bv, &bi, [0.009, 0.0, 0.0], [0.007, 0.0, 0.0]);
        let rep_u_97 = run_glb_lint(Path::new("u_9_to_7.glb"), &u_9_to_7, &LintOptions {
            clip: Some("slide".into()), frames: vec![0, 30], fps_num: 30, fps_den: 1,
            check_uvs: false, fail_on: FailOnMode::Warning, approved_contacts: u_rule.clone(), ..LintOptions::default()
        }).unwrap();
        assert!(rep_u_97.should_fail, "U-channel 9->7mm (1->3mm deepening) MUST FAIL: {:?}", rep_u_97.findings);

        // 9. Codex Re-Audit #5 P0 repro #1: Coplanar U-vs-U overlap with NO waiver (`(+5,0,0) -> (+4,0,0)`
        //    AND coincident `(0,0,0)`) MUST NEVER silently pass!
        let u_vs_u = build_two_mesh_anim_glb("u_a", &uv, &ui, "u_b", &uv, &ui, [0.005, 0.0, 0.0], [0.004, 0.0, 0.0]);
        let rep_uu = run_glb_lint(Path::new("u_vs_u.glb"), &u_vs_u, &LintOptions {
            clip: Some("slide".into()), frames: vec![0, 30], fps_num: 30, fps_den: 1,
            check_uvs: false, fail_on: FailOnMode::Warning, ..LintOptions::default()
        }).unwrap();
        assert!(
            rep_uu.should_fail && rep_uu.findings.len() == 2 && rep_uu.findings.iter().all(|f| f.depth_mm.unwrap_or(0.0) >= 10.0),
            "coplanar U-vs-U without waiver MUST fail on both f0 and f30 with >=10mm separation: {:?}",
            rep_uu.findings
        );
        let u_coinc = build_two_mesh_anim_glb("u_a", &uv, &ui, "u_b", &uv, &ui, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let rep_u_coinc = run_glb_lint(Path::new("u_coinc.glb"), &u_coinc, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            check_uvs: false, fail_on: FailOnMode::Warning, ..LintOptions::default()
        }).unwrap();
        assert!(
            rep_u_coinc.should_fail && rep_u_coinc.findings.iter().any(|f| f.depth_mm.unwrap_or(0.0) >= 10.0),
            "coincident U-vs-U at (0,0,0) MUST fail with >=10mm separation: {:?}",
            rep_u_coinc.findings
        );

        // 10. Codex Re-Audit #5 P0 repro #2: Dividing U vertices by 128 and setting glTF node scale=[128,128,128]
        //     must produce IDENTICAL rejection as unscaled U vs cube 5->4mm (world-space rigid check)!
        let uv_128: Vec<[f32; 3]> = uv.iter().map(|p| [p[0] / 128.0, p[1] / 128.0, p[2] / 128.0]).collect();
        let mut sbin128 = Vec::new();
        let push_v3_s = |buf: &mut Vec<u8>, pts: &[[f32; 3]]| -> (usize, usize, [f32; 3], [f32; 3]) {
            while buf.len() % 4 != 0 { buf.push(0); }
            let off = buf.len();
            let mut mn = [f32::INFINITY; 3];
            let mut mx = [f32::NEG_INFINITY; 3];
            for p in pts {
                for k in 0..3 { mn[k] = mn[k].min(p[k]); mx[k] = mx[k].max(p[k]); buf.extend_from_slice(&p[k].to_le_bytes()); }
            }
            (off, buf.len() - off, mn, mx)
        };
        let push_u16_s = |buf: &mut Vec<u8>, idx: &[u16]| -> (usize, usize) {
            while buf.len() % 4 != 0 { buf.push(0); }
            let off = buf.len();
            for &i in idx { buf.extend_from_slice(&i.to_le_bytes()); }
            (off, buf.len() - off)
        };
        let push_f32_s = |buf: &mut Vec<u8>, vals: &[f32]| -> (usize, usize) {
            while buf.len() % 4 != 0 { buf.push(0); }
            let off = buf.len();
            for &v in vals { buf.extend_from_slice(&v.to_le_bytes()); }
            (off, buf.len() - off)
        };
        let (pa_o, pa_l, pa_mn, pa_mx) = push_v3_s(&mut sbin128, &uv_128);
        let (ia_o, ia_l) = push_u16_s(&mut sbin128, &ui);
        let (pb_o, pb_l, pb_mn, pb_mx) = push_v3_s(&mut sbin128, &bv);
        let (ib_o, ib_l) = push_u16_s(&mut sbin128, &bi);
        let (t_o, t_l) = push_f32_s(&mut sbin128, &[0.0, 1.0]);
        let (tr_o, tr_l) = push_f32_s(&mut sbin128, &[0.005, 0.0, 0.0, 0.004, 0.0, 0.0]);
        let root_128 = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0, "scenes": [{ "nodes": [0, 1] }],
            "meshes": [
                { "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] },
                { "primitives": [{ "attributes": { "POSITION": 2 }, "indices": 3 }] }
            ],
            "nodes": [
                { "name": "u_channel", "mesh": 0, "scale": [128.0, 128.0, 128.0] },
                { "name": "cube_b", "mesh": 1, "translation": [0.005, 0.0, 0.0] }
            ],
            "animations": [{
                "name": "slide",
                "samplers": [{ "input": 4, "output": 5, "interpolation": "LINEAR" }],
                "channels": [{ "sampler": 0, "target": { "node": 1, "path": "translation" } }]
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": uv_128.len(), "type": "VEC3", "min": pa_mn, "max": pa_mx },
                { "bufferView": 1, "componentType": 5123, "count": ui.len(), "type": "SCALAR" },
                { "bufferView": 2, "componentType": 5126, "count": bv.len(), "type": "VEC3", "min": pb_mn, "max": pb_mx },
                { "bufferView": 3, "componentType": 5123, "count": bi.len(), "type": "SCALAR" },
                { "bufferView": 4, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0] },
                { "bufferView": 5, "componentType": 5126, "count": 2, "type": "VEC3" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pa_o, "byteLength": pa_l, "target": 34962 },
                { "buffer": 0, "byteOffset": ia_o, "byteLength": ia_l, "target": 34963 },
                { "buffer": 0, "byteOffset": pb_o, "byteLength": pb_l, "target": 34962 },
                { "buffer": 0, "byteOffset": ib_o, "byteLength": ib_l, "target": 34963 },
                { "buffer": 0, "byteOffset": t_o, "byteLength": t_l },
                { "buffer": 0, "byteOffset": tr_o, "byteLength": tr_l }
            ],
            "buffers": [{ "byteLength": sbin128.len() }]
        });
        let u_128_glb = Glb {
            header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
            json: Cow::Owned(serde_json::to_vec(&root_128).unwrap()),
            bin: Some(Cow::Owned(sbin128)),
        }.to_vec().unwrap();
        let rep_u128 = run_glb_lint(Path::new("u_scale128.glb"), &u_128_glb, &LintOptions {
            clip: Some("slide".into()), frames: vec![0, 30], fps_num: 30, fps_den: 1,
            check_uvs: false, fail_on: FailOnMode::Warning, approved_contacts: u_rule, ..LintOptions::default()
        }).unwrap();
        assert!(
            rep_u128.should_fail && rep_u128.findings.iter().any(|f| f.frame == Some(30) && f.category == "deepening_contact"),
            "scale=[128,128,128] U-channel 5->4mm MUST fail identically to unscaled: {:?}",
            rep_u128.findings
        );

        // 11. Codex Re-Audit #6 P0 repro: Thin 2mm-wall U-channel (Z = +-3mm), two identical coincident
        //     closed nodes with default 0.20 mm contact tolerance -> MUST fail with ~6.000 mm, while
        //     6 mm Z-offset (touch-only) MUST pass cleanly!
        let make_thin_u = || -> (Vec<[f32; 3]>, Vec<u16>) {
            let poly: [(f32, f32); 8] = [
                (-0.005, -0.020), ( 0.025, -0.020), ( 0.025, -0.018), (-0.003, -0.018),
                (-0.003,  0.018), ( 0.025,  0.018), ( 0.025,  0.020), (-0.005,  0.020),
            ];
            let z0 = -0.003f32;
            let z1 = 0.003f32;
            let mut verts: Vec<[f32; 3]> = Vec::with_capacity(16);
            for &(x, y) in &poly { verts.push([x, y, z1]); }
            for &(x, y) in &poly { verts.push([x, y, z0]); }
            let cap_tris: [(u16, u16, u16); 6] = [
                (0, 1, 2), (0, 2, 3),
                (0, 3, 4), (0, 4, 7),
                (4, 5, 6), (4, 6, 7),
            ];
            let mut idx: Vec<u16> = Vec::new();
            for &(a, b, c) in &cap_tris { idx.extend_from_slice(&[a, b, c]); }
            for &(a, b, c) in &cap_tris { idx.extend_from_slice(&[8 + a, 8 + c, 8 + b]); }
            for i in 0..8u16 {
                let j = (i + 1) % 8;
                idx.extend_from_slice(&[i, 8 + i, 8 + j, i, 8 + j, j]);
            }
            (verts, idx)
        };
        let (tuv, tui) = make_thin_u();
        let thin_coinc = build_two_mesh_anim_glb("thin_a", &tuv, &tui, "thin_b", &tuv, &tui, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let rep_thin_coinc = run_glb_lint(Path::new("thin_coinc.glb"), &thin_coinc, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Warning, ..LintOptions::default()
        }).unwrap();
        assert!(
            rep_thin_coinc.should_fail
                && rep_thin_coinc.findings.iter().any(|f| f.category == "mesh_containment" && f.depth_mm.map(|d| (d - 6.0).abs() < 0.05).unwrap_or(false)),
            "thin coincident U-channel at default 0.20mm tol MUST fail with ~6.000mm mesh_containment: {:?}",
            rep_thin_coinc.findings
        );
        let thin_touch = build_two_mesh_anim_glb("thin_a", &tuv, &tui, "thin_b", &tuv, &tui, [0.0, 0.0, 0.006], [0.0, 0.0, 0.006]);
        let rep_thin_touch = run_glb_lint(Path::new("thin_touch.glb"), &thin_touch, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Warning, ..LintOptions::default()
        }).unwrap();
        assert!(
            !rep_thin_touch.should_fail && rep_thin_touch.findings.is_empty(),
            "thin U-channel 6mm Z touch-only control MUST pass with 0 findings: {:?}",
            rep_thin_touch.findings
        );

        // 12. Codex Re-Audit #7 repro: offset grazing touch `[0.001, 0.001, 0.006]` and sub-tol
        //     `[0.001, 0.001, 0.00595]` (both aligned AND jointly rotated 37 deg about X) must clear
        //     cleanly at default 0.20 mm tol, while `[0.001, 0.001, 0.00570]` (0.30 mm) fails!
        let thin_off_touch = build_two_mesh_anim_glb("thin_a", &tuv, &tui, "thin_b", &tuv, &tui, [0.001, 0.001, 0.006], [0.001, 0.001, 0.006]);
        let rep_off_touch = run_glb_lint(Path::new("thin_off_touch.glb"), &thin_off_touch, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        assert!(!rep_off_touch.should_fail && rep_off_touch.findings.is_empty(), "offset grazing touch must pass: {:?}", rep_off_touch.findings);

        let thin_off_005 = build_two_mesh_anim_glb("thin_a", &tuv, &tui, "thin_b", &tuv, &tui, [0.001, 0.001, 0.00595], [0.001, 0.001, 0.00595]);
        let rep_off_005 = run_glb_lint(Path::new("thin_off_005.glb"), &thin_off_005, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        assert!(!rep_off_005.should_fail && rep_off_005.findings.is_empty(), "0.05mm offset overlap must pass default 0.20mm tol: {:?}", rep_off_005.findings);

        let thin_off_030 = build_two_mesh_anim_glb("thin_a", &tuv, &tui, "thin_b", &tuv, &tui, [0.001, 0.001, 0.00570], [0.001, 0.001, 0.00570]);
        let rep_off_030 = run_glb_lint(Path::new("thin_off_030.glb"), &thin_off_030, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        assert!(
            rep_off_030.should_fail && rep_off_030.findings.iter().any(|f| f.depth_mm.map(|d| (d - 0.3).abs() < 0.05).unwrap_or(false)),
            "0.30mm offset overlap must fail at ~0.300mm: {:?}",
            rep_off_030.findings
        );

        let ang_x = 37.0_f32.to_radians();
        let (cx, sx) = (ang_x.cos(), ang_x.sin());
        let rot_x = |p: [f32; 3]| -> [f32; 3] { [p[0], cx * p[1] - sx * p[2], sx * p[1] + cx * p[2]] };
        let tuv_rx: Vec<[f32; 3]> = tuv.iter().copied().map(rot_x).collect();
        let t_rx_touch = rot_x([0.001, 0.001, 0.006]);
        let thin_rx_touch = build_two_mesh_anim_glb("thin_a", &tuv_rx, &tui, "thin_b", &tuv_rx, &tui, t_rx_touch, t_rx_touch);
        let rep_rx_touch = run_glb_lint(Path::new("thin_rx_touch.glb"), &thin_rx_touch, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        assert!(!rep_rx_touch.should_fail && rep_rx_touch.findings.is_empty(), "37-deg X-rotated grazing touch must pass: {:?}", rep_rx_touch.findings);

        let t_rx_005 = rot_x([0.001, 0.001, 0.00595]);
        let thin_rx_005 = build_two_mesh_anim_glb("thin_a", &tuv_rx, &tui, "thin_b", &tuv_rx, &tui, t_rx_005, t_rx_005);
        let rep_rx_005 = run_glb_lint(Path::new("thin_rx_005.glb"), &thin_rx_005, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        assert!(!rep_rx_005.should_fail && rep_rx_005.findings.is_empty(), "37-deg X-rotated 0.05mm overlap must pass default 0.20mm tol: {:?}", rep_rx_005.findings);

        // 13. Concave cavity tight-slot touch / sub-tol / over-tol (where convex hulls deeply overlap!):
        //     Plug of height 35.5 mm inside U-channel inner slot y in [-18mm, +18mm] (only 0.5 mm gap
        //     to opposite cheek while hull_ub = ~10 mm!): flush touch on bottom cheek and 0.05 mm overlap
        //     must pass at 0.20 mm tol (aligned & 37-deg rotated), while 0.30 mm overlap must fail at ~0.30 mm!
        let make_box_mesh = |mn: [f32; 3], mx: [f32; 3]| -> (Vec<[f32; 3]>, Vec<u16>) {
            let v = vec![
                [mn[0], mn[1], mn[2]], [mx[0], mn[1], mn[2]], [mx[0], mx[1], mn[2]], [mn[0], mx[1], mn[2]],
                [mn[0], mn[1], mx[2]], [mx[0], mn[1], mx[2]], [mx[0], mx[1], mx[2]], [mn[0], mx[1], mx[2]],
            ];
            let i: Vec<u16> = vec![
                0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7,
                0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6,
                0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
            ];
            (v, i)
        };
        let (plug_v, plug_i) = make_box_mesh([0.002, -0.018, -0.002], [0.020, 0.0175, 0.002]);
        let plug_rx: Vec<[f32; 3]> = plug_v.iter().copied().map(rot_x).collect();
        // Flush touch on inner bottom wall y = -0.018 (0.5 mm clearance to top inner wall y = +0.018):
        let cav_touch = build_two_mesh_anim_glb("u_slot", &tuv_rx, &tui, "plug", &plug_rx, &plug_i, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let rep_cav_touch = run_glb_lint(Path::new("cav_touch_rx.glb"), &cav_touch, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        assert!(!rep_cav_touch.should_fail && rep_cav_touch.findings.is_empty(), "37-deg rotated tight-slot concave flush touch must pass: {:?}", rep_cav_touch.findings);
        // 0.05 mm overlap into bottom inner wall:
        let t_cav_005 = rot_x([0.0, -0.00005, 0.0]);
        let cav_005 = build_two_mesh_anim_glb("u_slot", &tuv_rx, &tui, "plug", &plug_rx, &plug_i, t_cav_005, t_cav_005);
        let rep_cav_005 = run_glb_lint(Path::new("cav_005_rx.glb"), &cav_005, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        assert!(!rep_cav_005.should_fail && rep_cav_005.findings.is_empty(), "37-deg rotated tight-slot 0.05mm overlap must pass 0.20mm tol: {:?}", rep_cav_005.findings);
        // 0.30 mm overlap into bottom inner wall:
        let t_cav_030 = rot_x([0.0, -0.00030, 0.0]);
        let cav_030 = build_two_mesh_anim_glb("u_slot", &tuv_rx, &tui, "plug", &plug_rx, &plug_i, t_cav_030, t_cav_030);
        let rep_cav_030 = run_glb_lint(Path::new("cav_030_rx.glb"), &cav_030, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        assert!(
            rep_cav_030.should_fail && rep_cav_030.findings.iter().any(|f| f.depth_mm.map(|d| (d - 0.3).abs() < 0.06).unwrap_or(false)),
            "37-deg rotated tight-slot 0.30mm overlap must fail at ~0.30mm (not far-wall hull depth): {:?}",
            rep_cav_030.findings
        );

        // 14. Codex Re-Audit #8 Finding 1: Opposed flush contacts (plug Y in [-18, +18] mm inside
        //     U-channel slot Y in [-18, +18] mm, both walls exactly flush) under a common parent
        //     quaternion `[0.095845752520224, 0, 0, 0.995396198367179]` MUST pass cleanly, while
        //     coincident thin-wall U-channels under the same parent quaternion still FAIL!
        let build_parent_rot_glb = |va: &[[f32; 3]], ia: &[u16], vb: &[[f32; 3]], ib: &[u16], q: [f64; 4]| -> Vec<u8> {
            let mut bin: Vec<u8> = Vec::new();
            let push_f32s = |bin: &mut Vec<u8>, pts: &[[f32; 3]]| -> (usize, usize, [f32; 3], [f32; 3]) {
                while bin.len() % 4 != 0 { bin.push(0); }
                let off = bin.len();
                let mut mn = [f32::INFINITY; 3];
                let mut mx = [f32::NEG_INFINITY; 3];
                for p in pts {
                    for k in 0..3 {
                        mn[k] = mn[k].min(p[k]);
                        mx[k] = mx[k].max(p[k]);
                        bin.extend_from_slice(&p[k].to_le_bytes());
                    }
                }
                (off, bin.len() - off, mn, mx)
            };
            let push_u16s = |bin: &mut Vec<u8>, idx: &[u16]| -> (usize, usize) {
                while bin.len() % 4 != 0 { bin.push(0); }
                let off = bin.len();
                for &k in idx { bin.extend_from_slice(&k.to_le_bytes()); }
                (off, bin.len() - off)
            };
            let (po_a, pl_a, mn_a, mx_a) = push_f32s(&mut bin, va);
            let (io_a, il_a) = push_u16s(&mut bin, ia);
            let (po_b, pl_b, mn_b, mx_b) = push_f32s(&mut bin, vb);
            let (io_b, il_b) = push_u16s(&mut bin, ib);
            while bin.len() % 4 != 0 { bin.push(0); }
            let root = serde_json::json!({
                "asset": { "version": "2.0" },
                "scene": 0,
                "scenes": [{ "nodes": [0] }],
                "nodes": [
                    { "name": "parent", "rotation": q, "children": [1, 2] },
                    { "name": "part_a", "mesh": 0 },
                    { "name": "part_b", "mesh": 1 }
                ],
                "meshes": [
                    { "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] },
                    { "primitives": [{ "attributes": { "POSITION": 2 }, "indices": 3 }] }
                ],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": po_a, "byteLength": pl_a },
                    { "buffer": 0, "byteOffset": io_a, "byteLength": il_a },
                    { "buffer": 0, "byteOffset": po_b, "byteLength": pl_b },
                    { "buffer": 0, "byteOffset": io_b, "byteLength": il_b }
                ],
                "accessors": [
                    { "bufferView": 0, "componentType": 5126, "count": va.len(), "type": "VEC3", "min": mn_a, "max": mx_a },
                    { "bufferView": 1, "componentType": 5123, "count": ia.len(), "type": "SCALAR" },
                    { "bufferView": 2, "componentType": 5126, "count": vb.len(), "type": "VEC3", "min": mn_b, "max": mx_b },
                    { "bufferView": 3, "componentType": 5123, "count": ib.len(), "type": "SCALAR" }
                ],
                "buffers": [{ "byteLength": bin.len() }]
            });
            Glb {
                header: gltf::binary::Header { magic: *b"glTF", version: 2, length: 0 },
                json: Cow::Owned(serde_json::to_vec(&root).unwrap()),
                bin: Some(Cow::Owned(bin)),
            }.to_vec().unwrap()
        };
        let (flush_plug_v, flush_plug_i) = make_box_mesh([0.002, -0.018, -0.002], [0.020, 0.018, 0.002]);
        let q_parent = [0.095845752520224, 0.0, 0.0, 0.995396198367179];
        let opposed_rot_glb = build_parent_rot_glb(&tuv, &tui, &flush_plug_v, &flush_plug_i, q_parent);
        let rep_opp_rot = run_glb_lint(Path::new("opposed_flush_parent_rot.glb"), &opposed_rot_glb, &LintOptions {
            frames: vec![0], contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        assert!(!rep_opp_rot.should_fail && rep_opp_rot.findings.is_empty(), "opposed flush contacts under parent quaternion must pass: {:?}", rep_opp_rot.findings);

        let coinc_rot_glb = build_parent_rot_glb(&tuv, &tui, &tuv, &tui, q_parent);
        let rep_coinc_rot = run_glb_lint(Path::new("coinc_parent_rot.glb"), &coinc_rot_glb, &LintOptions {
            frames: vec![0], contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        assert!(
            rep_coinc_rot.should_fail && rep_coinc_rot.findings.iter().any(|f| f.category == "mesh_containment" && f.depth_mm.map(|d| (d - 6.0).abs() < 0.05).unwrap_or(false)),
            "coincident U-channels under parent quaternion must still fail with ~6.000mm: {:?}",
            rep_coinc_rot.findings
        );

        // 15. Codex Re-Audit #8 Finding 2: Multi-axis rotated corner contact (0.11 mm in local X
        //     and 0.11 mm in local Y, norm 0.1556 mm < 0.20 mm), asymmetric corner (0.15 mm x 0.05 mm,
        //     norm 0.1581 mm < 0.20 mm), and over-tol corner (0.15 mm x 0.15 mm, norm 0.2121 mm > 0.20 mm).
        let t_corner_11 = [-0.00511_f32, -0.000087849906_f32, -0.00006619965_f32];
        let cav_corner_11 = build_two_mesh_anim_glb("u_slot", &tuv_rx, &tui, "plug", &plug_rx, &plug_i, t_corner_11, t_corner_11);
        let rep_corner_11 = run_glb_lint(Path::new("cav_corner_11_rx.glb"), &cav_corner_11, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        assert!(!rep_corner_11.should_fail && rep_corner_11.findings.is_empty(), "0.11x0.11mm rotated corner (norm 0.156mm < 0.20mm) must pass: {:?}", rep_corner_11.findings);

        let t_corner_asym = rot_x([-0.00515, -0.00005, 0.0]);
        let cav_corner_asym = build_two_mesh_anim_glb("u_slot", &tuv_rx, &tui, "plug", &plug_rx, &plug_i, t_corner_asym, t_corner_asym);
        let rep_corner_asym = run_glb_lint(Path::new("cav_corner_asym_rx.glb"), &cav_corner_asym, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        assert!(!rep_corner_asym.should_fail && rep_corner_asym.findings.is_empty(), "0.15x0.05mm asymmetric rotated corner (norm 0.158mm < 0.20mm) must pass: {:?}", rep_corner_asym.findings);

        let t_corner_15 = rot_x([-0.00515, -0.00015, 0.0]);
        let cav_corner_15 = build_two_mesh_anim_glb("u_slot", &tuv_rx, &tui, "plug", &plug_rx, &plug_i, t_corner_15, t_corner_15);
        let rep_corner_15 = run_glb_lint(Path::new("cav_corner_15_rx.glb"), &cav_corner_15, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        assert!(
            rep_corner_15.should_fail
                && rep_corner_15.findings.iter().any(|f| {
                    f.depth_mm.map(|d| d >= 0.19 && d <= 0.23).unwrap_or(false)
                        && f.depth_lb_mm.is_some()
                        && f.depth_ub_mm.is_some()
                }),
            "0.15x0.15mm rotated corner (norm 0.212mm > 0.20mm) must fail at ~0.212mm with lb/ub bounds: {:?}",
            rep_corner_15.findings
        );

        // 16. Codex Re-Audit #9 follow-up + Part B Orbital S01 fix:
        //     (a) Near 0.1999 mm policy border, unrounded `depth_lb_mm`/`depth_ub_mm` + `bounds_inconclusive`
        //         are reported explicitly when conservative 0.0001 mm guard triggers fail-closed.
        let t_border_1999 = [0.0_f32, -0.00015964724_f32, -0.00012030282_f32];
        let cav_border = build_two_mesh_anim_glb("u_slot", &tuv_rx, &tui, "plug", &plug_rx, &plug_i, t_border_1999, t_border_1999);
        let rep_border = run_glb_lint(Path::new("cav_border_1999.glb"), &cav_border, &LintOptions {
            clip: Some("slide".into()), frames: vec![0], fps_num: 30, fps_den: 1,
            contact_tol_mm: 0.20, check_uvs: false, fail_on: FailOnMode::Error, ..LintOptions::default()
        }).unwrap();
        if rep_border.should_fail {
            let f = &rep_border.findings[0];
            assert!(
                f.depth_lb_mm.is_some() && f.depth_ub_mm.is_some() && f.bounds_inconclusive == Some(true),
                "near-border fail-closed finding must expose unrounded lb/ub and bounds_inconclusive=true: {:?}",
                f
            );
        }
        let rep_small_30 = run_glb_lint(Path::new("small_scale.glb"), &small_glb, &LintOptions {
            clip: Some("shrink_x".into()),
            frames: vec![30],
            fps_num: 30,
            fps_den: 1,
            fail_on: FailOnMode::Warning,
            ..LintOptions::default()
        }).unwrap();
        assert!(
            rep_small_30.should_fail && rep_small_30.findings.iter().any(|f| f.category == "uv_stretch"),
            "0.001 -> 0.00001 animated scale must also fail --frames 30: {:?}",
            rep_small_30.findings
        );
    }
}
