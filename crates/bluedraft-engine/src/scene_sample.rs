//! Shared versioned evaluated scene contract (`bluedraft.scene_sample.v1`).
//!
//! Compiles blueprints, animated glTF 2.0 assets (rigid, skinned, and morphed), and
//! external camera/lighting/timeline plans into one canonical frame-by-frame contract
//! shared across Companion WebGPU preview, Jolteon Metal 3, QA, and export.
use crate::digest::Sha256;
use crate::sample::AnimatedGlb;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const SCENE_SAMPLE_SCHEMA: &str = "bluedraft.scene_sample.v1";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RationalTime {
    pub frame: i64,
    pub fps_num: u32,
    pub fps_den: u32,
    pub seconds: f64,
    #[serde(default)]
    pub cut_boundary: bool,
}

impl RationalTime {
    pub fn new(frame: i64, fps_num: u32, fps_den: u32, cut_boundary: bool) -> Result<Self> {
        ensure!(fps_num > 0 && fps_den > 0, "fps_num and fps_den must be > 0");
        let seconds = (frame as f64) * (fps_den as f64) / (fps_num as f64);
        Ok(Self {
            frame,
            fps_num,
            fps_den,
            seconds,
            cut_boundary,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrsPose {
    pub translation: [f64; 3],
    pub rotation: [f64; 4],
    pub scale: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraSample {
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub up: [f64; 3],
    pub fov_y_deg: f64,
    pub near: f64,
    pub far: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lens_mm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f_stop: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub focus_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aspect: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightSample {
    pub id: String,
    pub kind: String,
    pub color: [f32; 3],
    pub intensity: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pos: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dir: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inner_cone: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outer_cone: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub radius: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<[f32; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvironmentSample {
    pub spec: String,
    pub rotation_deg: f32,
    pub exposure_ev: f32,
    pub fog_density: f32,
    pub fog_color: [f32; 3],
    pub fog_aniso: f32,
    pub fog_height: f32,
    pub fog_base: f32,
    pub fog_dist: f32,
}

impl Default for EnvironmentSample {
    fn default() -> Self {
        Self {
            spec: "studio_soft".to_string(),
            rotation_deg: 0.0,
            exposure_ev: 0.0,
            fog_density: 0.0,
            fog_color: [0.85, 0.88, 0.92],
            fog_aniso: 0.65,
            fog_height: 0.0,
            fog_base: 0.0,
            fog_dist: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeformationSample {
    pub has_skin: bool,
    pub has_morphs: bool,
    #[serde(default)]
    pub morph_weights: Vec<f32>,
    pub joint_count: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vertex_remap_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldAabb {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LandmarkPoint {
    pub id: String,
    pub pos: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipCursor {
    pub name: String,
    pub time_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActorSample {
    pub id: String,
    pub stable_node_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    pub world_trs: TrsPose,
    pub world_matrix: [f32; 16],
    #[serde(default)]
    pub joints: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip: Option<ClipCursor>,
    pub deformation: DeformationSample,
    #[serde(default)]
    pub materials: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub sim_vars: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aabb_world: Option<WorldAabb>,
    #[serde(default)]
    pub landmarks_world: Vec<LandmarkPoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimEventSample {
    pub id: String,
    pub kind: String,
    pub target: String,
    pub value: f64,
}

fn default_parity_mode() -> String {
    "geometry".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParityTolerances {
    pub landmark_mm: f64,
    pub silhouette_iou_min: f64,
    pub depth_rel_max: f64,
    pub require_id_match: bool,
    /// `"geometry"` (default, allows camera-less asset checks) or `"film"` (requires camera + actors per frame).
    #[serde(default = "default_parity_mode")]
    pub parity_mode: String,
}

impl Default for ParityTolerances {
    fn default() -> Self {
        Self {
            landmark_mm: 0.5,
            silhouette_iou_min: 0.96,
            depth_rel_max: 0.02,
            require_id_match: true,
            parity_mode: default_parity_mode(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluatedFrame {
    pub time: RationalTime,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera: Option<CameraSample>,
    pub environment: EnvironmentSample,
    #[serde(default)]
    pub lights: Vec<LightSample>,
    pub actors: Vec<ActorSample>,
    #[serde(default)]
    pub sim_events: Vec<SimEventSample>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneSampleContract {
    pub schema: String,
    pub revision: String,
    pub source: String,
    pub units: String,
    pub up_axis: String,
    pub tolerances: ParityTolerances,
    pub frames: Vec<EvaluatedFrame>,
}

#[derive(Debug, Clone)]
pub struct GlbSampleRequest {
    pub clip: Option<String>,
    pub frames: Vec<i64>,
    pub cut_frames: Vec<i64>,
    pub fps_num: u32,
    pub fps_den: u32,
    pub up_axis: String,
}

/// Convert canonical glTF Y-up `(x, y, z)` to Jolteon Z-up `(x, -z, y)`.
pub fn yup_point_to_zup(p: [f64; 3]) -> [f64; 3] {
    [p[0], -p[2], p[1]]
}

/// Convert Jolteon Z-up `(x, y, z)` to canonical glTF Y-up `(x, z, -y)`.
pub fn zup_point_to_yup(p: [f64; 3]) -> [f64; 3] {
    [p[0], p[2], -p[1]]
}

/// Premultiply a column-major 4x4 matrix by `R_x(+90°)` (glTF Y-up -> Jolteon Z-up).
pub fn yup_matrix_to_zup(m: [f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        let b = col * 4;
        out[b] = m[b];
        out[b + 1] = -m[b + 2];
        out[b + 2] = m[b + 1];
        out[b + 3] = m[b + 3];
    }
    out
}

/// Premultiply a column-major 4x4 matrix by `R_x(-90°)` (Jolteon Z-up -> glTF Y-up).
pub fn zup_matrix_to_yup(m: [f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        let b = col * 4;
        out[b] = m[b];
        out[b + 1] = m[b + 2];
        out[b + 2] = -m[b + 1];
        out[b + 3] = m[b + 3];
    }
    out
}

/// Premultiply a unit quaternion `[x, y, z, w]` by `R_x(-90°)` (`[-sqrt(0.5), 0, 0, sqrt(0.5)]`).
pub fn zup_quat_to_yup(q: [f64; 4]) -> [f64; 4] {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let (ax, ay, az, aw) = (-s, 0.0, 0.0, s);
    let (bx, by, bz, bw) = (q[0], q[1], q[2], q[3]);
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

fn quat_angle_deg(a: [f64; 4], b: [f64; 4]) -> f64 {
    let norm = |q: [f64; 4]| {
        let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if l > 1e-12 {
            [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        }
    };
    let qa = norm(a);
    let qb = norm(b);
    let dot = (qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3])
        .abs()
        .clamp(0.0, 1.0);
    2.0 * dot.acos().to_degrees()
}

/// Premultiply a unit quaternion `[x, y, z, w]` by `R_x(+90°)` (`[sqrt(0.5), 0, 0, sqrt(0.5)]`).
pub fn yup_quat_to_zup(q: [f64; 4]) -> [f64; 4] {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let (ax, ay, az, aw) = (s, 0.0, 0.0, s);
    let (bx, by, bz, bw) = (q[0], q[1], q[2], q[3]);
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

/// Evaluate a GLB (rigid, skinned, or morphed) across rational frame indices into a
/// versioned `bluedraft.scene_sample.v1` contract.
pub fn sample_glb_contract(
    glb_path: &Path,
    bytes: &[u8],
    req: &GlbSampleRequest,
) -> Result<SceneSampleContract> {
    ensure!(
        req.up_axis == "+Y" || req.up_axis == "+Z",
        "up_axis must be '+Y' or '+Z'"
    );
    let mut h = Sha256::new();
    h.update(b"bluedraft.scene_sample.v1:");
    h.update(bytes);
    let revision = h.finish_hex();

    let parsed = AnimatedGlb::parse(bytes)?;
    let clips = parsed.clips();
    let clip_idx = if let Some(ref wanted) = req.clip {
        let found = clips
            .iter()
            .find(|c| c.name.as_deref() == Some(wanted.as_str()))
            .or_else(|| {
                wanted
                    .parse::<usize>()
                    .ok()
                    .and_then(|i| clips.get(i))
            });
        match found {
            Some(c) => Some(c.index),
            None => bail!("unknown animation clip '{wanted}'"),
        }
    } else if !clips.is_empty() {
        Some(0)
    } else {
        None
    };

    let sampler = match clip_idx {
        Some(idx) => parsed.into_sampler(idx)?,
        None => parsed.into_rest_sampler()?,
    };
    let active_clip_name = sampler.clip_name().map(str::to_owned);
    let to_zup = req.up_axis == "+Z";

    let mut frames = Vec::with_capacity(req.frames.len());
    for &f in &req.frames {
        let rt = RationalTime::new(f, req.fps_num, req.fps_den, req.cut_frames.contains(&f))?;
        let tel = sampler
            .sample_world_telemetry(rt.seconds)
            .with_context(|| format!("evaluating frame {f} ({:.4}s)", rt.seconds))?;

        let mut actors = Vec::with_capacity(tel.nodes.len());
        for n in tel.nodes {
            let mut landmarks = Vec::new();
            let origin = if to_zup {
                yup_point_to_zup(n.world_translation)
            } else {
                n.world_translation
            };
            landmarks.push(LandmarkPoint {
                id: "origin".to_string(),
                pos: origin,
            });
            if let Some(c) = n.centroid_world {
                landmarks.push(LandmarkPoint {
                    id: "centroid".to_string(),
                    pos: if to_zup { yup_point_to_zup(c) } else { c },
                });
            }
            for (lid, pos) in n.extreme_landmarks_world {
                landmarks.push(LandmarkPoint {
                    id: lid,
                    pos: if to_zup { yup_point_to_zup(pos) } else { pos },
                });
            }
            let aabb_world = match (n.aabb_world_min, n.aabb_world_max) {
                (Some(mn), Some(mx)) => {
                    if to_zup {
                        let a = yup_point_to_zup(mn);
                        let b = yup_point_to_zup(mx);
                        Some(WorldAabb {
                            min: [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])],
                            max: [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])],
                        })
                    } else {
                        Some(WorldAabb { min: mn, max: mx })
                    }
                }
                _ => None,
            };

            actors.push(ActorSample {
                id: n.name,
                stable_node_id: n.stable_node_id,
                parent_id: n.parent_id,
                world_trs: TrsPose {
                    translation: origin,
                    rotation: if to_zup {
                        yup_quat_to_zup(n.world_rotation)
                    } else {
                        n.world_rotation
                    },
                    scale: n.world_scale,
                },
                world_matrix: if to_zup {
                    yup_matrix_to_zup(n.world_matrix)
                } else {
                    n.world_matrix
                },
                joints: BTreeMap::new(),
                clip: active_clip_name.as_ref().map(|cname| ClipCursor {
                    name: cname.clone(),
                    time_s: rt.seconds,
                }),
                deformation: DeformationSample {
                    has_skin: n.has_skin,
                    has_morphs: n.has_morphs,
                    morph_weights: n.morph_weights,
                    joint_count: n.joint_count,
                    vertex_remap_id: n.vertex_remap_id,
                },
                materials: n.materials,
                sim_vars: BTreeMap::new(),
                aabb_world,
                landmarks_world: landmarks,
            });
        }

        frames.push(EvaluatedFrame {
            time: rt,
            camera: None,
            environment: EnvironmentSample::default(),
            lights: Vec::new(),
            actors,
            sim_events: Vec::new(),
        });
    }

    Ok(SceneSampleContract {
        schema: SCENE_SAMPLE_SCHEMA.to_string(),
        revision,
        source: glb_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("scene.glb")
            .to_string(),
        units: "m".to_string(),
        up_axis: req.up_axis.clone(),
        tolerances: ParityTolerances::default(),
        frames,
    })
}

/// Compare two `SceneSampleContract` evaluations (e.g. WebGPU vs Metal 3 or Rust vs JS)
/// and report max landmark drift in mm + any missing/mismatched stable actor IDs.
#[derive(Debug, Clone, Serialize)]
pub struct ParityCheckResult {
    pub passed: bool,
    pub frames_checked: usize,
    pub max_landmark_drift_mm: f64,
    pub missing_ids: Vec<String>,
    pub blockers: Vec<String>,
}

fn json_values_approx_eq(a: &serde_json::Value, b: &serde_json::Value, eps: f64) -> bool {
    use serde_json::Value;
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => match (x.as_f64(), y.as_f64()) {
            (Some(fx), Some(fy)) => (fx - fy).abs() <= eps,
            _ => x == y,
        },
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len()
                && xs
                    .iter()
                    .zip(ys.iter())
                    .all(|(x, y)| json_values_approx_eq(x, y, eps))
        }
        (Value::Object(xm), Value::Object(ym)) => {
            xm.len() == ym.len()
                && xm
                    .iter()
                    .all(|(k, xv)| ym.get(k).is_some_and(|yv| json_values_approx_eq(xv, yv, eps)))
        }
        _ => false,
    }
}

pub fn compare_scene_samples(
    reference: &SceneSampleContract,
    candidate: &SceneSampleContract,
) -> ParityCheckResult {
    let mut blockers = Vec::new();
    let mut missing_ids = Vec::new();
    let mut max_drift_mm = 0.0f64;

    if reference.schema != SCENE_SAMPLE_SCHEMA {
        blockers.push(format!(
            "unsupported reference schema {:?} (expected {:?})",
            reference.schema, SCENE_SAMPLE_SCHEMA
        ));
    }
    if candidate.schema != SCENE_SAMPLE_SCHEMA {
        blockers.push(format!(
            "unsupported candidate schema {:?} (expected {:?})",
            candidate.schema, SCENE_SAMPLE_SCHEMA
        ));
    }
    for (side, u) in [("reference", &reference.units), ("candidate", &candidate.units)] {
        if u != "m" && u != "mm" {
            blockers.push(format!("invalid {side} units {u:?} (expected \"m\" or \"mm\")"));
        }
    }
    for (side, up) in [("reference", &reference.up_axis), ("candidate", &candidate.up_axis)] {
        if up != "+Y" && up != "+Z" {
            blockers.push(format!("invalid {side} up_axis {up:?} (expected \"+Y\" or \"+Z\")"));
        }
    }
    let film_mode = match reference.tolerances.parity_mode.as_str() {
        "geometry" => false,
        "film" => true,
        other => {
            blockers.push(format!("invalid parity_mode {other:?} (expected \"geometry\" or \"film\")"));
            false
        }
    };
    if reference.frames.is_empty() || candidate.frames.is_empty() {
        blockers.push(format!(
            "empty timeline: ref={} frame(s), cand={} frame(s) (at least 1 required)",
            reference.frames.len(),
            candidate.frames.len()
        ));
    }
    if reference.frames.len() != candidate.frames.len() {
        blockers.push(format!(
            "frame count mismatch: ref={} vs cand={}",
            reference.frames.len(),
            candidate.frames.len()
        ));
    }
    let scale_ref = if reference.units == "mm" { 1.0 } else { 1000.0 };
    let scale_cand = if candidate.units == "mm" { 1.0 } else { 1000.0 };
    let tol_mm = reference.tolerances.landmark_mm;
    let to_yup_pt = |p: [f64; 3], up: &str| {
        if up == "+Z" {
            zup_point_to_yup(p)
        } else {
            p
        }
    };
    let pt_dist_mm = |rp_raw: [f64; 3], cp_raw: [f64; 3]| -> f64 {
        let rp = to_yup_pt(rp_raw, &reference.up_axis);
        let cp = to_yup_pt(cp_raw, &candidate.up_axis);
        let dx = rp[0] * scale_ref - cp[0] * scale_cand;
        let dy = rp[1] * scale_ref - cp[1] * scale_cand;
        let dz = rp[2] * scale_ref - cp[2] * scale_cand;
        (dx * dx + dy * dy + dz * dz).sqrt()
    };
    let cmp_opt_f64 = |blockers: &mut Vec<String>,
                       ctx: &str,
                       name: &str,
                       ra: Option<f64>,
                       ca: Option<f64>,
                       tol: f64| {
        match (ra, ca) {
            (Some(rv), Some(cv)) => {
                if (rv - cv).abs() > tol {
                    blockers.push(format!("{ctx} {name} mismatch: ref={rv:.4} vs cand={cv:.4}"));
                }
            }
            (Some(_), None) => blockers.push(format!("{ctx} candidate missing {name}")),
            (None, Some(_)) => blockers.push(format!("{ctx} candidate has unexpected {name}")),
            (None, None) => {}
        }
    };

    let n = reference.frames.len().min(candidate.frames.len());
    for fi in 0..n {
        let rf = &reference.frames[fi];
        let cf = &candidate.frames[fi];
        if rf.time.frame != cf.time.frame {
            blockers.push(format!(
                "frame index {fi} number mismatch: ref={} vs cand={}",
                rf.time.frame, cf.time.frame
            ));
        }
        if rf.time.fps_num != cf.time.fps_num || rf.time.fps_den != cf.time.fps_den {
            blockers.push(format!(
                "frame {} timebase mismatch: ref={}/{} vs cand={}/{}",
                rf.time.frame, rf.time.fps_num, rf.time.fps_den, cf.time.fps_num, cf.time.fps_den
            ));
        }
        if (rf.time.seconds - cf.time.seconds).abs() > 1e-5 {
            blockers.push(format!(
                "frame {} time mismatch: ref={:.6}s vs cand={:.6}s",
                rf.time.frame, rf.time.seconds, cf.time.seconds
            ));
        }
        if rf.time.cut_boundary != cf.time.cut_boundary {
            blockers.push(format!(
                "frame {} cut_boundary mismatch: ref={} vs cand={}",
                rf.time.frame, rf.time.cut_boundary, cf.time.cut_boundary
            ));
        }

        // Camera parity (two-way presence + optical/pose bounds)
        match (&rf.camera, &cf.camera) {
            (Some(rc), Some(cc)) => {
                for (lbl, rp, cp) in [
                    ("eye", rc.eye, cc.eye),
                    ("target", rc.target, cc.target),
                ] {
                    let d_mm = pt_dist_mm(rp, cp);
                    if d_mm > max_drift_mm {
                        max_drift_mm = d_mm;
                    }
                    if d_mm > tol_mm {
                        blockers.push(format!(
                            "frame {} camera.{lbl} drift {:.3} mm > {:.3} mm",
                            rf.time.frame, d_mm, tol_mm
                        ));
                    }
                }
                let ru = to_yup_pt(rc.up, &reference.up_axis);
                let cu = to_yup_pt(cc.up, &candidate.up_axis);
                let up_diff = ((ru[0] - cu[0]).powi(2) + (ru[1] - cu[1]).powi(2) + (ru[2] - cu[2]).powi(2)).sqrt();
                if up_diff > 1e-3 {
                    blockers.push(format!(
                        "frame {} camera.up mismatch ({up_diff:.4})",
                        rf.time.frame
                    ));
                }
                if (rc.fov_y_deg - cc.fov_y_deg).abs() > 0.05 {
                    blockers.push(format!(
                        "frame {} camera.fov_y_deg mismatch: ref={:.3} vs cand={:.3}",
                        rf.time.frame, rc.fov_y_deg, cc.fov_y_deg
                    ));
                }
                let fctx = format!("frame {}", rf.time.frame);
                cmp_opt_f64(&mut blockers, &fctx, "camera.aspect", rc.aspect, cc.aspect, 1e-3);
                cmp_opt_f64(&mut blockers, &fctx, "camera.lens_mm", rc.lens_mm, cc.lens_mm, 0.05);
                cmp_opt_f64(&mut blockers, &fctx, "camera.f_stop", rc.f_stop, cc.f_stop, 0.05);
                cmp_opt_f64(&mut blockers, &fctx, "camera.focus_m", rc.focus_m, cc.focus_m, 1e-3);
                let near_ref_mm = rc.near * scale_ref;
                let near_cand_mm = cc.near * scale_cand;
                if (near_ref_mm - near_cand_mm).abs() > (0.01 * near_ref_mm.abs()).max(0.5) {
                    blockers.push(format!(
                        "frame {} camera.near mismatch: ref={near_ref_mm:.3}mm vs cand={near_cand_mm:.3}mm",
                        rf.time.frame
                    ));
                }
                let far_ref_mm = rc.far * scale_ref;
                let far_cand_mm = cc.far * scale_cand;
                if (far_ref_mm - far_cand_mm).abs() > (0.01 * far_ref_mm.abs()).max(1.0) {
                    blockers.push(format!(
                        "frame {} camera.far mismatch: ref={far_ref_mm:.3}mm vs cand={far_cand_mm:.3}mm",
                        rf.time.frame
                    ));
                }
            }
            (Some(_), None) => blockers.push(format!("frame {} candidate missing camera", rf.time.frame)),
            (None, Some(_)) => blockers.push(format!("frame {} candidate has unexpected camera", rf.time.frame)),
            (None, None) => {
                if film_mode {
                    blockers.push(format!("frame {} missing required camera in film parity mode", rf.time.frame));
                }
            }
        }

        // Environment parity (all optical & volumetric parameters)
        let re = &rf.environment;
        let ce = &cf.environment;
        if re.spec != ce.spec {
            blockers.push(format!(
                "frame {} environment.spec mismatch: ref={:?} vs cand={:?}",
                rf.time.frame, re.spec, ce.spec
            ));
        }
        if (re.rotation_deg - ce.rotation_deg).abs() > 0.1 {
            blockers.push(format!(
                "frame {} environment.rotation_deg mismatch: ref={} vs cand={}",
                rf.time.frame, re.rotation_deg, ce.rotation_deg
            ));
        }
        if (re.exposure_ev - ce.exposure_ev).abs() > 0.02 {
            blockers.push(format!(
                "frame {} environment.exposure_ev mismatch: ref={} vs cand={}",
                rf.time.frame, re.exposure_ev, ce.exposure_ev
            ));
        }
        if (re.fog_density - ce.fog_density).abs() > 1e-4
            || (re.fog_aniso - ce.fog_aniso).abs() > 1e-3
            || (re.fog_height - ce.fog_height).abs() > 1e-4
            || (re.fog_base - ce.fog_base).abs() > 1e-3
            || (re.fog_dist - ce.fog_dist).abs() > 1e-2
            || (0..3).any(|k| (re.fog_color[k] - ce.fog_color[k]).abs() > 1e-2)
        {
            blockers.push(format!("frame {} environment fog parameters mismatch", rf.time.frame));
        }

        // Two-way lights parity
        let mut ref_lights: BTreeMap<&str, &LightSample> = BTreeMap::new();
        for rl in &rf.lights {
            if rl.id.is_empty() {
                blockers.push(format!("frame {} reference light has empty id", rf.time.frame));
            } else if ref_lights.insert(rl.id.as_str(), rl).is_some() {
                blockers.push(format!("frame {} duplicate reference light '{}'", rf.time.frame, rl.id));
            }
        }
        let mut cand_lights: BTreeMap<&str, &LightSample> = BTreeMap::new();
        for cl in &cf.lights {
            if cl.id.is_empty() {
                blockers.push(format!("frame {} candidate light has empty id", rf.time.frame));
            } else if cand_lights.insert(cl.id.as_str(), cl).is_some() {
                blockers.push(format!("frame {} duplicate candidate light '{}'", rf.time.frame, cl.id));
            }
        }
        for (lid, rl) in &ref_lights {
            let Some(cl) = cand_lights.get(lid) else {
                blockers.push(format!("frame {} missing candidate light '{lid}'", rf.time.frame));
                continue;
            };
            if rl.kind != cl.kind {
                blockers.push(format!(
                    "frame {} light '{lid}' kind mismatch: ref={:?} vs cand={:?}",
                    rf.time.frame, rl.kind, cl.kind
                ));
            }
            if (0..3).any(|k| (rl.color[k] - cl.color[k]).abs() > 1e-2) {
                blockers.push(format!("frame {} light '{lid}' color mismatch", rf.time.frame));
            }
            let int_tol = (rl.intensity.abs() * 0.01).max(1e-3);
            if (rl.intensity - cl.intensity).abs() > int_tol {
                blockers.push(format!(
                    "frame {} light '{lid}' intensity mismatch: ref={} vs cand={}",
                    rf.time.frame, rl.intensity, cl.intensity
                ));
            }
            match (rl.pos, cl.pos) {
                (Some(rp), Some(cp)) => {
                    let d_mm = pt_dist_mm(rp, cp);
                    if d_mm > tol_mm {
                        blockers.push(format!(
                            "frame {} light '{lid}' pos drift {:.3} mm > {:.3} mm",
                            rf.time.frame, d_mm, tol_mm
                        ));
                    }
                }
                (Some(_), None) => blockers.push(format!("frame {} light '{lid}' candidate missing pos", rf.time.frame)),
                (None, Some(_)) => blockers.push(format!("frame {} light '{lid}' candidate unexpected pos", rf.time.frame)),
                (None, None) => {}
            }
            match (rl.dir, cl.dir) {
                (Some(rd), Some(cd)) => {
                    let ru = to_yup_pt(rd, &reference.up_axis);
                    let cu = to_yup_pt(cd, &candidate.up_axis);
                    let diff = ((ru[0] - cu[0]).powi(2) + (ru[1] - cu[1]).powi(2) + (ru[2] - cu[2]).powi(2)).sqrt();
                    if diff > 1e-3 {
                        blockers.push(format!("frame {} light '{lid}' dir mismatch ({diff:.4})", rf.time.frame));
                    }
                }
                (Some(_), None) => blockers.push(format!("frame {} light '{lid}' candidate missing dir", rf.time.frame)),
                (None, Some(_)) => blockers.push(format!("frame {} light '{lid}' candidate unexpected dir", rf.time.frame)),
                (None, None) => {}
            }
            let lctx = format!("frame {} light '{lid}'", rf.time.frame);
            cmp_opt_f64(&mut blockers, &lctx, "inner_cone", rl.inner_cone.map(f64::from), cl.inner_cone.map(f64::from), 0.1);
            cmp_opt_f64(&mut blockers, &lctx, "outer_cone", rl.outer_cone.map(f64::from), cl.outer_cone.map(f64::from), 0.1);
            cmp_opt_f64(&mut blockers, &lctx, "radius", rl.radius.map(f64::from), cl.radius.map(f64::from), 1e-3);
            cmp_opt_f64(&mut blockers, &lctx, "weight", rl.weight.map(f64::from), cl.weight.map(f64::from), 1e-3);
            match (rl.size, cl.size) {
                (Some(rs), Some(cs)) => {
                    if (rs[0] - cs[0]).abs() > 1e-3 || (rs[1] - cs[1]).abs() > 1e-3 {
                        blockers.push(format!("{lctx} size mismatch"));
                    }
                }
                (Some(_), None) => blockers.push(format!("{lctx} candidate missing size")),
                (None, Some(_)) => blockers.push(format!("{lctx} candidate unexpected size")),
                (None, None) => {}
            }
        }
        for lid in cand_lights.keys() {
            if !ref_lights.contains_key(lid) {
                blockers.push(format!("frame {} unexpected extra candidate light '{lid}'", rf.time.frame));
            }
        }

        // Two-way sim_events parity
        if rf.sim_events.len() != cf.sim_events.len() {
            blockers.push(format!(
                "frame {} sim_events count mismatch: ref={} vs cand={}",
                rf.time.frame,
                rf.sim_events.len(),
                cf.sim_events.len()
            ));
        } else {
            for (ei, (re_ev, ce_ev)) in rf.sim_events.iter().zip(cf.sim_events.iter()).enumerate() {
                if re_ev.id != ce_ev.id
                    || re_ev.kind != ce_ev.kind
                    || re_ev.target != ce_ev.target
                    || (re_ev.value - ce_ev.value).abs() > 1e-4
                {
                    blockers.push(format!(
                        "frame {} sim_event[{ei}] mismatch: ref=({},{},{},{}) vs cand=({},{},{},{})",
                        rf.time.frame,
                        re_ev.id, re_ev.kind, re_ev.target, re_ev.value,
                        ce_ev.id, ce_ev.kind, ce_ev.target, ce_ev.value
                    ));
                }
            }
        }

        if film_mode && (rf.actors.is_empty() || cf.actors.is_empty()) {
            blockers.push(format!(
                "frame {} missing required actors in film parity mode (ref={} cand={})",
                rf.time.frame,
                rf.actors.len(),
                cf.actors.len()
            ));
        }

        // Enforce unique non-empty stable_node_ids on both sides + two-way actor set equality
        let mut ref_by_id: BTreeMap<&str, &ActorSample> = BTreeMap::new();
        for ra in &rf.actors {
            if ra.stable_node_id.is_empty() {
                blockers.push(format!("frame {} reference actor has empty stable_node_id", rf.time.frame));
                continue;
            }
            if ref_by_id.insert(ra.stable_node_id.as_str(), ra).is_some() {
                blockers.push(format!(
                    "frame {} duplicate reference stable_node_id '{}'",
                    rf.time.frame, ra.stable_node_id
                ));
            }
        }
        let mut cand_by_id: BTreeMap<&str, &ActorSample> = BTreeMap::new();
        for ca in &cf.actors {
            if ca.stable_node_id.is_empty() {
                blockers.push(format!("frame {} candidate actor has empty stable_node_id", rf.time.frame));
                continue;
            }
            if cand_by_id.insert(ca.stable_node_id.as_str(), ca).is_some() {
                blockers.push(format!(
                    "frame {} duplicate candidate stable_node_id '{}'",
                    rf.time.frame, ca.stable_node_id
                ));
            }
        }
        if reference.tolerances.require_id_match {
            for cid in cand_by_id.keys() {
                if !ref_by_id.contains_key(cid) {
                    blockers.push(format!(
                        "frame {} unexpected extra candidate actor '{cid}'",
                        rf.time.frame
                    ));
                }
            }
        }

        for ra in &rf.actors {
            let Some(ca) = cand_by_id.get(ra.stable_node_id.as_str()) else {
                if reference.tolerances.require_id_match {
                    missing_ids.push(format!("f{}:{}", rf.time.frame, ra.stable_node_id));
                }
                continue;
            };

            if ra.parent_id != ca.parent_id {
                blockers.push(format!(
                    "frame {} actor '{}' parent_id mismatch: ref={:?} vs cand={:?}",
                    rf.time.frame, ra.stable_node_id, ra.parent_id, ca.parent_id
                ));
            }

            // World TRS translation, rotation, scale & unit-normalized matrix parity
            let tr_mm = pt_dist_mm(ra.world_trs.translation, ca.world_trs.translation);
            if tr_mm > max_drift_mm {
                max_drift_mm = tr_mm;
            }
            if tr_mm > tol_mm {
                blockers.push(format!(
                    "frame {} actor '{}' translation drift {:.3} mm > {:.3} mm",
                    rf.time.frame, ra.stable_node_id, tr_mm, tol_mm
                ));
            }
            let rq = if reference.up_axis == "+Z" {
                zup_quat_to_yup(ra.world_trs.rotation)
            } else {
                ra.world_trs.rotation
            };
            let cq = if candidate.up_axis == "+Z" {
                zup_quat_to_yup(ca.world_trs.rotation)
            } else {
                ca.world_trs.rotation
            };
            let ang_deg = quat_angle_deg(rq, cq);
            if ang_deg > 0.1 {
                blockers.push(format!(
                    "frame {} actor '{}' rotation mismatch {:.3} deg > 0.100 deg",
                    rf.time.frame, ra.stable_node_id, ang_deg
                ));
            }
            let max_s_diff = (0..3)
                .map(|k| (ra.world_trs.scale[k] - ca.world_trs.scale[k]).abs())
                .fold(0.0f64, f64::max);
            if max_s_diff > 1e-3 {
                blockers.push(format!(
                    "frame {} actor '{}' scale mismatch {:.4}",
                    rf.time.frame, ra.stable_node_id, max_s_diff
                ));
            }
            let rm = if reference.up_axis == "+Z" {
                zup_matrix_to_yup(ra.world_matrix)
            } else {
                ra.world_matrix
            };
            let cm = if candidate.up_axis == "+Z" {
                zup_matrix_to_yup(ca.world_matrix)
            } else {
                ca.world_matrix
            };
            // Compare 3x3 linear part & projective row directly; compare translation column [12..15] in normalized mm!
            let max_lin_diff = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15]
                .into_iter()
                .map(|k| ((rm[k] as f64) - (cm[k] as f64)).abs())
                .fold(0.0f64, f64::max);
            if max_lin_diff > 2e-3 {
                blockers.push(format!(
                    "frame {} actor '{}' world_matrix linear part mismatch {:.4}",
                    rf.time.frame, ra.stable_node_id, max_lin_diff
                ));
            }
            let mtx_tr_mm = ((rm[12] as f64 * scale_ref - cm[12] as f64 * scale_cand).powi(2)
                + (rm[13] as f64 * scale_ref - cm[13] as f64 * scale_cand).powi(2)
                + (rm[14] as f64 * scale_ref - cm[14] as f64 * scale_cand).powi(2))
            .sqrt();
            if mtx_tr_mm > max_drift_mm {
                max_drift_mm = mtx_tr_mm;
            }
            if mtx_tr_mm > tol_mm {
                blockers.push(format!(
                    "frame {} actor '{}' world_matrix translation drift {:.3} mm > {:.3} mm",
                    rf.time.frame, ra.stable_node_id, mtx_tr_mm, tol_mm
                ));
            }

            // Joints (two-way)
            for (jk, rv) in &ra.joints {
                match ca.joints.get(jk) {
                    Some(cv) if (rv - cv).abs() <= 1e-4 => {}
                    Some(cv) => blockers.push(format!(
                        "frame {} actor '{}' joint '{jk}' mismatch: ref={rv:.5} vs cand={cv:.5}",
                        rf.time.frame, ra.stable_node_id
                    )),
                    None => blockers.push(format!(
                        "frame {} actor '{}' missing joint '{jk}'",
                        rf.time.frame, ra.stable_node_id
                    )),
                }
            }
            for jk in ca.joints.keys() {
                if !ra.joints.contains_key(jk) {
                    blockers.push(format!(
                        "frame {} actor '{}' unexpected extra joint '{jk}'",
                        rf.time.frame, ra.stable_node_id
                    ));
                }
            }

            // Clip cursor (two-way)
            match (&ra.clip, &ca.clip) {
                (Some(rc), Some(cc)) => {
                    if rc.name != cc.name || (rc.time_s - cc.time_s).abs() > 1e-4 {
                        blockers.push(format!(
                            "frame {} actor '{}' clip mismatch: ref='{}'@{:.5}s vs cand='{}'@{:.5}s",
                            rf.time.frame, ra.stable_node_id, rc.name, rc.time_s, cc.name, cc.time_s
                        ));
                    }
                }
                (Some(_), None) => blockers.push(format!(
                    "frame {} actor '{}' candidate missing clip cursor",
                    rf.time.frame, ra.stable_node_id
                )),
                (None, Some(_)) => blockers.push(format!(
                    "frame {} actor '{}' candidate has unexpected clip cursor",
                    rf.time.frame, ra.stable_node_id
                )),
                (None, None) => {}
            }

            // Deformation channels (skin/morphs/weights/remap ID)
            if ra.deformation.has_skin != ca.deformation.has_skin
                || ra.deformation.has_morphs != ca.deformation.has_morphs
                || ra.deformation.joint_count != ca.deformation.joint_count
                || ra.deformation.vertex_remap_id != ca.deformation.vertex_remap_id
            {
                blockers.push(format!(
                    "frame {} actor '{}' deformation metadata/remap mismatch",
                    rf.time.frame, ra.stable_node_id
                ));
            }
            if ra.deformation.morph_weights.len() != ca.deformation.morph_weights.len() {
                blockers.push(format!(
                    "frame {} actor '{}' morph_weights length mismatch: ref={} vs cand={}",
                    rf.time.frame,
                    ra.stable_node_id,
                    ra.deformation.morph_weights.len(),
                    ca.deformation.morph_weights.len()
                ));
            } else {
                for (wi, (rw, cw)) in ra
                    .deformation
                    .morph_weights
                    .iter()
                    .zip(ca.deformation.morph_weights.iter())
                    .enumerate()
                {
                    if (rw - cw).abs() > 1e-4 {
                        blockers.push(format!(
                            "frame {} actor '{}' morph_weight[{wi}] mismatch: ref={rw:.5} vs cand={cw:.5}",
                            rf.time.frame, ra.stable_node_id
                        ));
                    }
                }
            }

            // Two-way actor materials (JSON numeric tol 1e-4, exact keys/strings/arrays)
            for (mk, rv) in &ra.materials {
                match ca.materials.get(mk) {
                    Some(cv) if json_values_approx_eq(rv, cv, 1e-4) => {}
                    Some(_) => blockers.push(format!(
                        "frame {} actor '{}' material '{}' mismatch",
                        rf.time.frame, ra.stable_node_id, mk
                    )),
                    None => blockers.push(format!(
                        "frame {} actor '{}' missing material '{}'",
                        rf.time.frame, ra.stable_node_id, mk
                    )),
                }
            }
            for mk in ca.materials.keys() {
                if !ra.materials.contains_key(mk) {
                    blockers.push(format!(
                        "frame {} actor '{}' unexpected extra material '{}'",
                        rf.time.frame, ra.stable_node_id, mk
                    ));
                }
            }

            // Two-way actor sim_vars (numeric tol 1e-4)
            for (sk, rv) in &ra.sim_vars {
                match ca.sim_vars.get(sk) {
                    Some(cv) if (rv - cv).abs() <= 1e-4 => {}
                    Some(cv) => blockers.push(format!(
                        "frame {} actor '{}' sim_var '{}' mismatch: ref={rv:.5} vs cand={cv:.5}",
                        rf.time.frame, ra.stable_node_id, sk
                    )),
                    None => blockers.push(format!(
                        "frame {} actor '{}' missing sim_var '{}'",
                        rf.time.frame, ra.stable_node_id, sk
                    )),
                }
            }
            for sk in ca.sim_vars.keys() {
                if !ra.sim_vars.contains_key(sk) {
                    blockers.push(format!(
                        "frame {} actor '{}' unexpected extra sim_var '{}'",
                        rf.time.frame, ra.stable_node_id, sk
                    ));
                }
            }

            // Two-way unique landmarks
            let mut clm: BTreeMap<&str, [f64; 3]> = BTreeMap::new();
            for l in &ca.landmarks_world {
                if clm.insert(l.id.as_str(), l.pos).is_some() {
                    blockers.push(format!(
                        "frame {} actor '{}' duplicate candidate landmark '{}'",
                        rf.time.frame, ra.stable_node_id, l.id
                    ));
                }
            }
            let mut rlm_ids: BTreeMap<&str, ()> = BTreeMap::new();
            for rl in &ra.landmarks_world {
                if rl.id.is_empty() {
                    blockers.push(format!(
                        "frame {} actor '{}' empty reference landmark id",
                        rf.time.frame, ra.stable_node_id
                    ));
                    continue;
                }
                if rlm_ids.insert(rl.id.as_str(), ()).is_some() {
                    blockers.push(format!(
                        "frame {} actor '{}' duplicate reference landmark '{}'",
                        rf.time.frame, ra.stable_node_id, rl.id
                    ));
                }
                let Some(&cp_raw) = clm.get(rl.id.as_str()) else {
                    if reference.tolerances.require_id_match {
                        missing_ids.push(format!(
                            "f{}:{}:{}",
                            rf.time.frame, ra.stable_node_id, rl.id
                        ));
                    }
                    continue;
                };
                let d_mm = pt_dist_mm(rl.pos, cp_raw);
                if d_mm > max_drift_mm {
                    max_drift_mm = d_mm;
                }
                if d_mm > tol_mm {
                    blockers.push(format!(
                        "frame {} actor '{}' landmark '{}' drift {:.3} mm > {:.3} mm",
                        rf.time.frame, ra.stable_node_id, rl.id, d_mm, tol_mm
                    ));
                }
            }
            if reference.tolerances.require_id_match {
                for cl_id in clm.keys() {
                    if !rlm_ids.contains_key(cl_id) {
                        blockers.push(format!(
                            "frame {} actor '{}' unexpected extra candidate landmark '{cl_id}'",
                            rf.time.frame, ra.stable_node_id
                        ));
                    }
                }
            }

            // World AABB parity (two-way presence + corner bounds)
            match (&ra.aabb_world, &ca.aabb_world) {
                (Some(raabb), Some(caabb)) => {
                    let norm_aabb = |ab: &WorldAabb, up: &str| -> ([f64; 3], [f64; 3]) {
                        if up == "+Z" {
                            let a = zup_point_to_yup(ab.min);
                            let b = zup_point_to_yup(ab.max);
                            (
                                [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])],
                                [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])],
                            )
                        } else {
                            (ab.min, ab.max)
                        }
                    };
                    let (rmin, rmax) = norm_aabb(raabb, &reference.up_axis);
                    let (cmin, cmax) = norm_aabb(caabb, &candidate.up_axis);
                    for (tag, rp, cp) in [("aabb_min", rmin, cmin), ("aabb_max", rmax, cmax)] {
                        let dx = rp[0] * scale_ref - cp[0] * scale_cand;
                        let dy = rp[1] * scale_ref - cp[1] * scale_cand;
                        let dz = rp[2] * scale_ref - cp[2] * scale_cand;
                        let d_mm = (dx * dx + dy * dy + dz * dz).sqrt();
                        if d_mm > max_drift_mm {
                            max_drift_mm = d_mm;
                        }
                        if d_mm > tol_mm {
                            blockers.push(format!(
                                "frame {} actor '{}' {tag} drift {:.3} mm > {:.3} mm",
                                rf.time.frame, ra.stable_node_id, d_mm, tol_mm
                            ));
                        }
                    }
                }
                (Some(_), None) => blockers.push(format!(
                    "frame {} actor '{}' candidate missing aabb_world",
                    rf.time.frame, ra.stable_node_id
                )),
                (None, Some(_)) => blockers.push(format!(
                    "frame {} actor '{}' candidate has unexpected aabb_world",
                    rf.time.frame, ra.stable_node_id
                )),
                (None, None) => {}
            }
        }
    }
    if !missing_ids.is_empty() {
        blockers.push(format!("{} missing stable actor/landmark ID(s)", missing_ids.len()));
    }
    ParityCheckResult {
        passed: blockers.is_empty(),
        frames_checked: n,
        max_landmark_drift_mm: max_drift_mm,
        missing_ids,
        blockers,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_test_glb(json: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
        let mut jb = serde_json::to_vec(json).unwrap();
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
        out
    }

    fn build_rigid_parent_child_glb() -> Vec<u8> {
        let mut bin = Vec::new();
        let push_f32 = |buf: &mut Vec<u8>, vals: &[f32]| -> (usize, usize) {
            let off = buf.len();
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            (off, buf.len() - off)
        };
        let (pos_off, pos_len) = push_f32(
            &mut bin,
            &[0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.4, 0.0],
        );
        let (t_off, t_len) = push_f32(&mut bin, &[0.0, 1.0]);
        let (rot_off, rot_len) = push_f32(
            &mut bin,
            &[
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                std::f32::consts::FRAC_1_SQRT_2,
                0.0,
                std::f32::consts::FRAC_1_SQRT_2,
            ],
        );
        let json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [
                { "name": "parent_arm", "children": [1] },
                { "name": "child_tip", "mesh": 0, "translation": [1.0, 0.0, 0.0] }
            ],
            "meshes": [{
                "name": "tip_mesh",
                "primitives": [{ "attributes": { "POSITION": 0 } }]
            }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
                { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
                { "buffer": 0, "byteOffset": rot_off, "byteLength": rot_len }
            ],
            "accessors": [
                {
                    "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                    "min": [0.0, 0.0, 0.0], "max": [0.2, 0.4, 0.0]
                },
                {
                    "bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR",
                    "min": [0.0], "max": [1.0]
                },
                {
                    "bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC4"
                }
            ],
            "animations": [{
                "name": "swing",
                "samplers": [{ "input": 1, "output": 2, "interpolation": "LINEAR" }],
                "channels": [{ "sampler": 0, "target": { "node": 0, "path": "rotation" } }]
            }]
        });
        pack_test_glb(&json, &bin)
    }

    #[test]
    fn yup_and_zup_contracts_achieve_zero_mm_parity_and_flag_cuts_and_drift() {
        let glb = build_rigid_parent_child_glb();
        let req_y = GlbSampleRequest {
            clip: Some("swing".to_string()),
            frames: vec![0, 15, 29, 30],
            cut_frames: vec![30],
            fps_num: 30,
            fps_den: 1,
            up_axis: "+Y".to_string(),
        };
        let req_z = GlbSampleRequest {
            up_axis: "+Z".to_string(),
            ..req_y.clone()
        };
        let cy = sample_glb_contract(Path::new("arm.glb"), &glb, &req_y).unwrap();
        let cz = sample_glb_contract(Path::new("arm.glb"), &glb, &req_z).unwrap();
        assert_eq!(cy.schema, SCENE_SAMPLE_SCHEMA);
        assert_eq!(cy.frames.len(), 4);
        assert!(!cy.frames[2].time.cut_boundary);
        assert!(cy.frames[3].time.cut_boundary);

        let cmp = compare_scene_samples(&cy, &cz);
        assert!(cmp.passed, "expected parity pass, got {:?}", cmp.blockers);
        assert!(cmp.max_landmark_drift_mm < 1e-4);

        // Inject a 2mm drift and missing landmark; parity comparator MUST fail.
        let mut drifted = cz.clone();
        drifted.frames[1].actors[1].landmarks_world[0].pos[0] += 0.002;
        drifted.frames[2].actors[1].landmarks_world.pop();
        let bad = compare_scene_samples(&cy, &drifted);
        assert!(!bad.passed);
        assert!(bad.max_landmark_drift_mm > 1.9);
        assert!(!bad.missing_ids.is_empty());

        // Removing f30 cut_boundary MUST fail.
        let mut no_cut = cz.clone();
        no_cut.frames[3].time.cut_boundary = false;
        assert!(!compare_scene_samples(&cy, &no_cut).passed);

        // Changing rotation without moving origin MUST fail.
        let mut rot_chg = cz.clone();
        rot_chg.frames[0].actors[0].world_trs.rotation = [0.0, 0.3826834, 0.0, 0.9238795];
        assert!(!compare_scene_samples(&cy, &rot_chg).passed);

        // Inserting an unexpected extra actor MUST fail.
        let mut extra_actor = cz.clone();
        let mut ghost = extra_actor.frames[0].actors[0].clone();
        ghost.stable_node_id = "node:99/ghost".to_string();
        extra_actor.frames[0].actors.push(ghost);
        assert!(!compare_scene_samples(&cy, &extra_actor).passed);

        // Dropping aabb_world from candidate MUST fail.
        let mut no_aabb = cz.clone();
        no_aabb.frames[0].actors[1].aabb_world = None;
        assert!(!compare_scene_samples(&cy, &no_aabb).passed);

        // Changing clip cursor time MUST fail.
        let mut bad_clip = cz.clone();
        bad_clip.frames[1].actors[0].clip.as_mut().unwrap().time_s += 0.05;
        assert!(!compare_scene_samples(&cy, &bad_clip).passed);

        // Two empty timelines MUST fail!
        let mut empty_a = cy.clone();
        empty_a.frames.clear();
        let empty_b = empty_a.clone();
        assert!(!compare_scene_samples(&empty_a, &empty_b).passed);

        // Duplicate reference landmark ID MUST fail!
        let mut dup_ref = cy.clone();
        let dup_lm = dup_ref.frames[0].actors[1].landmarks_world[0].clone();
        dup_ref.frames[0].actors[1].landmarks_world.push(dup_lm);
        assert!(!compare_scene_samples(&dup_ref, &cz).passed);

        // 1 m vs 1000 mm normalized units MUST pass including world_matrix translation!
        let mut cy_mm = cy.clone();
        cy_mm.units = "mm".to_string();
        for f in &mut cy_mm.frames {
            for a in &mut f.actors {
                for k in 0..3 {
                    a.world_trs.translation[k] *= 1000.0;
                }
                a.world_matrix[12] *= 1000.0;
                a.world_matrix[13] *= 1000.0;
                a.world_matrix[14] *= 1000.0;
                if let Some(ref mut ab) = a.aabb_world {
                    for k in 0..3 {
                        ab.min[k] *= 1000.0;
                        ab.max[k] *= 1000.0;
                    }
                }
                for lm in &mut a.landmarks_world {
                    for k in 0..3 {
                        lm.pos[k] *= 1000.0;
                    }
                }
            }
        }
        let mm_cmp = compare_scene_samples(&cy, &cy_mm);
        assert!(mm_cmp.passed, "1m vs 1000mm parity should pass: {:?}", mm_cmp.blockers);

        // Film parity mode requires camera; one-sided aspect, parent_id, lights, environment, sim_events MUST fail.
        let mut film_ref = cy.clone();
        film_ref.tolerances.parity_mode = "film".to_string();
        assert!(!compare_scene_samples(&film_ref, &cz).passed, "film mode must require camera");

        let mut env_chg = cz.clone();
        env_chg.frames[0].environment.exposure_ev += 0.5;
        assert!(!compare_scene_samples(&cy, &env_chg).passed);

        let mut parent_chg = cz.clone();
        parent_chg.frames[0].actors[1].parent_id = None;
        assert!(!compare_scene_samples(&cy, &parent_chg).passed);

        let mut ev_chg = cz.clone();
        ev_chg.frames[0].sim_events.push(SimEventSample {
            id: "e1".to_string(),
            kind: "trigger".to_string(),
            target: "door".to_string(),
            value: 1.0,
        });
        assert!(!compare_scene_samples(&cy, &ev_chg).passed);

        // Material-only change and sim_vars-only change MUST fail film-mode parity!
        let mut film_a = cy.clone();
        film_a.tolerances.parity_mode = "film".to_string();
        for f in &mut film_a.frames {
            f.camera = Some(CameraSample {
                eye: [2.0, 1.5, 2.5],
                target: [0.0, 0.5, 0.0],
                up: [0.0, 1.0, 0.0],
                fov_y_deg: 40.0,
                near: 0.01,
                far: 100.0,
                lens_mm: None,
                f_stop: None,
                focus_m: None,
                aspect: Some(640.0 / 480.0),
            });
            f.actors[0].sim_vars.insert("temperature_c".to_string(), 22.5);
        }
        let mut film_mat_chg = film_a.clone();
        film_mat_chg.frames[0].actors[0].materials.insert(
            "prim:0".to_string(),
            serde_json::json!({ "base_color": [0.9, 0.1, 0.1, 1.0], "metallic": 0.9, "roughness": 0.2, "emissive": [0.0, 0.0, 0.0] }),
        );
        let mat_res = compare_scene_samples(&film_a, &film_mat_chg);
        assert!(!mat_res.passed && mat_res.blockers.iter().any(|b| b.contains("material")), "material-only change must fail film parity: {:?}", mat_res.blockers);

        let mut film_sim_chg = film_a.clone();
        film_sim_chg.frames[0].actors[0].sim_vars.insert("temperature_c".to_string(), 25.0);
        let sim_res = compare_scene_samples(&film_a, &film_sim_chg);
        assert!(!sim_res.passed && sim_res.blockers.iter().any(|b| b.contains("sim_var")), "sim_vars-only change must fail film parity: {:?}", sim_res.blockers);
    }
}
