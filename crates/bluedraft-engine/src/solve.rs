use crate::expr::{eval_expr, extract_deps};
use crate::mesh::Aabb;
use crate::schema::{
    BlueprintSpec, CoatSpec, ConstraintSpec, ExprOrNum, JointDrivenLink, JointKind, LightingSpec,
    MaterialClass, MotionProfile, PartRole, Provenance, SequenceSpec, ShapeKind, SimSpec, Units,
    VarInput,
};
use crate::standards::{default_density, lookup_standard};
use anyhow::{anyhow, bail, Context, Result};
use glam::{DMat4, DQuat, DVec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedEnvelope {
    pub shape: String,
    pub width: f64,
    pub height: f64,
    pub depth: f64,
    pub corner_radius: f64,
    pub wall_thickness: f64,
    pub parting_y: Option<f64>,
    pub origin: [f64; 3],
    pub aabb: Aabb,
    pub loft_stations: Vec<[f64; 4]>,
}

impl SolvedEnvelope {
    /// Exact signed distance to the outer envelope (negative inside, positive outside).
    /// Supports `rounded_box` (exact 3D rounded box SDF in XY with rounded X/Z perimeter),
    /// `cylinder`, `loft` (interpolated Z cross-sections), and `box`.
    pub fn sdf(&self, p: DVec3) -> f64 {
        let c = DVec3::new(
            self.origin[0],
            self.origin[1] + self.height * 0.5,
            self.origin[2],
        );
        let q = p - c;
        match self.shape.as_str() {
            "rounded_box" => {
                // Rounded-rectangle silhouette in XY (corner_radius) + subtle front/back fillet
                let r_xy = self
                    .corner_radius
                    .min(self.width * 0.45)
                    .min(self.height * 0.45)
                    .max(0.0);
                let r_z = (self.depth * 0.16).min(r_xy).max(0.0);
                let hx = self.width * 0.5 - r_xy;
                let hy = self.height * 0.5 - r_xy;
                let dx = q.x.abs() - hx;
                let dy = q.y.abs() - hy;
                let d_xy =
                    DVec3::new(dx.max(0.0), dy.max(0.0), 0.0).length() + dx.max(dy).min(0.0) - r_xy;
                let dz = q.z.abs() - (self.depth * 0.5 - r_z);
                if d_xy > -r_z && dz > 0.0 {
                    let ox = (d_xy + r_z).max(0.0);
                    let oz = dz.max(0.0);
                    (ox * ox + oz * oz).sqrt() - r_z
                } else {
                    d_xy.max(q.z.abs() - self.depth * 0.5)
                }
            }
            "cylinder" => {
                let r = 0.5 * self.width.min(self.depth);
                let d_rad = (q.x * q.x + q.z * q.z).sqrt() - r;
                let d_y = q.y.abs() - self.height * 0.5;
                let ox = d_rad.max(0.0);
                let oy = d_y.max(0.0);
                (ox * ox + oy * oy).sqrt() + d_rad.max(d_y).min(0.0)
            }
            "loft" if self.loft_stations.len() >= 2 => {
                let z0 = self.loft_stations.first().unwrap()[0];
                let z1 = self.loft_stations.last().unwrap()[0];
                if p.z < z0 || p.z > z1 {
                    let dz = (z0 - p.z).max(p.z - z1);
                    return dz;
                }
                let mut hw = self.width * 0.5;
                let mut ymin = self.origin[1];
                let mut ymax = self.origin[1] + self.height;
                for w in self.loft_stations.windows(2) {
                    if p.z >= w[0][0] && p.z <= w[1][0] {
                        let t = ((p.z - w[0][0]) / (w[1][0] - w[0][0]).max(1e-9)).clamp(0.0, 1.0);
                        hw = w[0][1] + (w[1][1] - w[0][1]) * t;
                        ymin = w[0][2] + (w[1][2] - w[0][2]) * t;
                        ymax = w[0][3] + (w[1][3] - w[0][3]) * t;
                        break;
                    }
                }
                let dx = p.x.abs() - hw;
                let dy = (ymin - p.y).max(p.y - ymax);
                let dz = (z0 - p.z).max(p.z - z1);
                dx.max(dy).max(dz)
            }
            _ => {
                let d = q.abs() - DVec3::new(self.width, self.height, self.depth) * 0.5;
                let o = d.max(DVec3::ZERO);
                o.length() + d.x.max(d.y).max(d.z).min(0.0)
            }
        }
    }

    /// Approximate outward unit normal on the envelope via central differences.
    pub fn normal_at(&self, p: DVec3) -> DVec3 {
        let eps = (self.width * 1e-4).max(1e-4);
        let nx = self.sdf(p + DVec3::X * eps) - self.sdf(p - DVec3::X * eps);
        let ny = self.sdf(p + DVec3::Y * eps) - self.sdf(p - DVec3::Y * eps);
        let nz = self.sdf(p + DVec3::Z * eps) - self.sdf(p - DVec3::Z * eps);
        DVec3::new(nx, ny, nz).normalize_or_zero()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedPart {
    #[serde(default)]
    pub instance_path: String,
    pub id: String,
    pub label: String,
    pub role: PartRole,
    pub layer: String,
    /// Russian-doll nesting depth (`0` = root shell/module, `1` = direct child sub-assembly, `2+` = deep nested component).
    #[serde(default)]
    pub depth: u32,
    pub detail_level: crate::schema::DetailLevel,
    pub sub_blueprint: Option<String>,
    pub sub_glb: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ecad_source: Option<String>,
    pub mount_port: Option<String>,
    pub mirror_axis: Option<String>,
    pub standard: Option<String>,
    pub shape: ShapeKind,
    pub pos: [f64; 3],
    pub size: [f64; 3],
    pub corner_radius: f64,
    pub rot_deg: [f64; 3],
    pub material_class: MaterialClass,
    pub color: Option<String>,
    pub density_g_cm3: f64,
    pub fill_factor: f64,
    pub mass_g: f64,
    pub aabb: Aabb,
    pub explode_vec: [f64; 3],
    pub parent: Option<String>,
    pub mesh_patterns: Vec<String>,
    pub provenance: Provenance,
    pub min_bevel: Option<f64>,
}

impl SolvedPart {
    pub fn sample_corners(&self) -> Vec<DVec3> {
        let c = DVec3::from_array(self.pos);
        let h = DVec3::from_array(self.size) * 0.5;
        let rot = DQuat::from_euler(
            glam::EulerRot::XYZ,
            self.rot_deg[0].to_radians(),
            self.rot_deg[1].to_radians(),
            self.rot_deg[2].to_radians(),
        );
        let mut pts = Vec::with_capacity(27);
        for &sx in &[-1.0, 0.0, 1.0] {
            for &sy in &[-1.0, 0.0, 1.0] {
                for &sz in &[-1.0, 0.0, 1.0] {
                    // For rounded/cylindrical shapes, clip extreme corner diagonals slightly so SDF tests reflect real geometry
                    let mut local = DVec3::new(sx * h.x, sy * h.y, sz * h.z);
                    if matches!(self.shape, ShapeKind::Cylinder | ShapeKind::Capsule)
                        && sx != 0.0
                        && sz != 0.0
                    {
                        local.x *= std::f64::consts::FRAC_1_SQRT_2;
                        local.z *= std::f64::consts::FRAC_1_SQRT_2;
                    } else if self.shape == ShapeKind::Sphere
                        && (sx != 0.0 || sy != 0.0 || sz != 0.0)
                    {
                        let d = DVec3::new(sx, sy, sz).normalize();
                        local = DVec3::new(d.x * h.x, d.y * h.y, d.z * h.z);
                    }
                    pts.push(c + rot * local);
                }
            }
        }
        pts
    }

    pub fn transformed_aabb(&self, xf: DMat4) -> Aabb {
        let mut b = Aabb::empty();
        for p in self.sample_corners() {
            b.expand_point(xf.transform_point3(p));
        }
        b
    }

    /// Distance from point `p` to this part's local oriented shape (negative inside).
    pub fn sdf(&self, p: DVec3) -> f64 {
        let c = DVec3::from_array(self.pos);
        let rot = DQuat::from_euler(
            glam::EulerRot::XYZ,
            self.rot_deg[0].to_radians(),
            self.rot_deg[1].to_radians(),
            self.rot_deg[2].to_radians(),
        );
        let q = rot.inverse() * (p - c);
        let h = DVec3::from_array(self.size) * 0.5;
        match self.shape {
            ShapeKind::Sphere => {
                let r = h.x.min(h.y).min(h.z);
                q.length() - r
            }
            ShapeKind::Cylinder => {
                let r = h.x.min(h.z);
                let dr = (q.x * q.x + q.z * q.z).sqrt() - r;
                let dy = q.y.abs() - h.y;
                DVec3::new(dr.max(0.0), dy.max(0.0), 0.0).length() + dr.max(dy).min(0.0)
            }
            ShapeKind::Capsule => {
                let r = h.x.min(h.z);
                let half_seg = (h.y - r).max(0.0);
                let py = q.y.clamp(-half_seg, half_seg);
                (q - DVec3::new(0.0, py, 0.0)).length() - r
            }
            ShapeKind::RoundedBox => {
                let r = self.corner_radius.min(h.x).min(h.y).min(h.z).max(0.0);
                let d = q.abs() - (h - DVec3::splat(r));
                d.max(DVec3::ZERO).length() + d.x.max(d.y).max(d.z).min(0.0) - r
            }
            ShapeKind::Box => {
                let d = q.abs() - h;
                d.max(DVec3::ZERO).length() + d.x.max(d.y).max(d.z).min(0.0)
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedPort {
    pub id: String,
    pub kind: String,
    pub pos: [f64; 3],
    pub normal: [f64; 3],
    pub size: [f64; 3],
    pub part_id: Option<String>,
    pub partner_port: Option<String>,
    pub tolerance: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedJoint {
    pub id: String,
    pub kind: JointKind,
    pub part_ids: Vec<String>,
    pub pivot: [f64; 3],
    pub axis: [f64; 3],
    pub range: [f64; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial: Option<f64>,
    pub lift: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch_per_rev: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freq_hz: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_deg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion_profile: Option<MotionProfile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_joint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driven_by: Option<JointDrivenLink>,
    pub obstacles: Vec<String>,
    pub min_clearance: f64,
    pub animation_clip: Option<String>,
    pub duration_s: f64,
    /// Russian-doll nesting depth where this joint is authored (`0` = root, `1` = direct child, `2+` = nested).
    #[serde(default)]
    pub depth: u32,
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-9)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl SolvedJoint {
    /// Compute local joint `(translation_delta_bp, rotation_quat)` at explicit joint value `val`
    /// matching Companion's `Stage3D.vue` kinematics contract exactly.
    pub fn delta_at(&self, val: f64) -> (DVec3, DQuat) {
        let axis = DVec3::from_array(self.axis).normalize_or_zero();
        let axis = if axis.length_squared() < 0.5 {
            DVec3::X
        } else {
            axis
        };
        let lo = self.range[0];
        let hi = self.range[1];
        let span = if (hi - lo).abs() > 1e-9 { hi - lo } else { 1.0 };
        let u = ((val - lo) / span).clamp(0.0, 1.0);

        match self.kind {
            JointKind::Hinge | JointKind::Spin | JointKind::Oscillate => {
                (DVec3::ZERO, DQuat::from_axis_angle(axis, val.to_radians()))
            }
            JointKind::Slide => (axis * val, DQuat::IDENTITY),
            JointKind::PopPivot => {
                // First 25% lifts vertically along +Y by `self.lift`, remaining 80% rotates around pivot
                let lift_amt = self.lift * smoothstep(0.0, 0.25, u);
                let rot_u = if self.lift.abs() > 1e-9 {
                    smoothstep(0.20, 1.0, u)
                } else {
                    u
                };
                let angle_deg = lo + (hi - lo) * rot_u;
                (
                    DVec3::new(0.0, lift_amt, 0.0),
                    DQuat::from_axis_angle(axis, angle_deg.to_radians()),
                )
            }
            JointKind::Screw => {
                // Coupled helical rotation + axial pitch travel along `axis`
                let travel = if let Some(pitch) = self.pitch_per_rev {
                    ((val - lo) / 360.0) * pitch
                } else if self.lift.abs() > 1e-9 {
                    u * self.lift
                } else {
                    0.0
                };
                (
                    axis * travel,
                    DQuat::from_axis_angle(axis, val.to_radians()),
                )
            }
            JointKind::Bayonet => {
                // Axial insert along `axis` (0..30%), then twist-lock rotation (30..100%)
                let insert_amt = self.lift * smoothstep(0.0, 0.30, u);
                let twist_deg = lo + (hi - lo) * smoothstep(0.30, 1.0, u);
                (
                    axis * insert_amt,
                    DQuat::from_axis_angle(axis, twist_deg.to_radians()),
                )
            }
        }
    }

    /// Compute world transform matrix at explicit joint value `val`.
    pub fn transform_at(&self, val: f64) -> DMat4 {
        let pivot = DVec3::from_array(self.pivot);
        let (delta, q) = self.delta_at(val);
        DMat4::from_translation(pivot + delta)
            * DMat4::from_quat(q)
            * DMat4::from_translation(-pivot)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstraintResult {
    pub index: usize,
    pub kind: String,
    pub summary: String,
    pub passed: bool,
    /// Signed margin in blueprint units (`>= 0` means PASS, `< 0` means violation depth).
    pub margin: f64,
    pub detail: String,
    pub suggestion: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MassBalanceReport {
    pub total_mass_g: f64,
    pub com_closed: [f64; 3],
    pub support_xz_bounds: [f64; 4], // [x_min, x_max, z_min, z_max]
    pub closed_margin: f64,
    pub worst_joint_state: Option<String>,
    pub worst_open_com: Option<[f64; 3]>,
    pub worst_open_margin: f64,
    pub stable: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedLandmark {
    pub id: String,
    pub kind: String,
    pub pos: [f64; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirrored_from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedZone {
    pub id: String,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub landmarks: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pos: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coat_mask: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lift_mm: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedBlueprint {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mechanics: Option<serde_json::Value>,
    pub spec_hash: String,
    pub name: String,
    pub category: String,
    pub units: Units,
    pub description: String,
    pub vars: BTreeMap<String, f64>,
    pub var_provenance: BTreeMap<String, Provenance>,
    pub envelope: SolvedEnvelope,
    pub ports: Vec<SolvedPort>,
    pub parts: Vec<SolvedPart>,
    pub joints: Vec<SolvedJoint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sequences: Vec<SequenceSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sweep_requirements: Vec<SweepRequirement>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mates: Vec<crate::mates::SolvedMate>,
    pub constraints: Vec<ConstraintResult>,
    pub mass_balance: MassBalanceReport,
    pub passed: bool,
    pub fail_count: usize,
    pub solver_iterations: usize,
    #[serde(default)]
    pub contours: BTreeMap<String, Vec<[f64; 2]>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sketches: Vec<crate::sketch::SolvedSketch>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sim: Option<SimSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lighting: Option<LightingSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub landmarks: Vec<SolvedLandmark>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zones: Vec<SolvedZone>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coat: Option<CoatSpec>,
    /// Deepest Russian-doll level actively expanded in this solved tree (`0` = exterior only, `1` = L1 modules, `2+` = deep teardown).
    #[serde(default)]
    pub active_max_depth: u32,
    /// Optional `--max-depth` ceiling applied when solving this tree (`None` = honor each part's own `detail_level`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth_applied: Option<u32>,
    /// Per-solid declared `MaterialClass` preserved when `[layout] merge_layers = true`
    /// collapses multi-material layout solids into one layer `PartSpec`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub mesh_material_classes: BTreeMap<String, MaterialClass>,
}

/// Solve a `BlueprintSpec` deterministically:
/// 1. Resolves dependency DAG of `[vars]`
/// 2. If any bounded free variables (`min`/`max`) exist and constraints violate, runs bounded
///    coordinate-pattern optimization to maximize minimum constraint margin.
/// 3. Evaluates all parts, ports, joints, swept kinematics, and physical Center of Mass balance.
pub fn solve_blueprint(spec: &BlueprintSpec) -> Result<SolvedBlueprint> {
    let mut free_vars: Vec<(String, f64, f64, f64)> = Vec::new();
    let mut provenance: BTreeMap<String, Provenance> = BTreeMap::new();

    for (k, v) in &spec.vars {
        match v {
            VarInput::Number(_) | VarInput::Expr(_) => {
                provenance.insert(k.clone(), Provenance::Inferred);
            }
            VarInput::Detailed(d) => {
                provenance.insert(k.clone(), d.provenance);
                if d.expr.is_none() {
                    let lo = d.min.unwrap_or(-1e4);
                    let hi = d.max.unwrap_or(1e4);
                    if !lo.is_finite() || !hi.is_finite() || lo > hi {
                        bail!("variable {k} requires finite bounds with min <= max");
                    }
                    let init = d.initial.unwrap_or(0.5 * (lo + hi)).clamp(lo, hi);
                    free_vars.push((k.clone(), init, lo, hi));
                }
            }
        }
    }

    let mut current_free: BTreeMap<String, f64> = free_vars
        .iter()
        .map(|(k, init, _, _)| (k.clone(), *init))
        .collect();

    let mut best = evaluate_once(spec, &current_free, &provenance, 0)?;
    let mut iters = 1usize;

    // If free variables exist and any constraint failed (or tight margin), run deterministic pattern search
    if !free_vars.is_empty() && !best.passed {
        let mut best_loss = constraint_loss(&best.constraints);
        let mut step_frac = 0.20_f64;

        for round in 0..40 {
            let mut improved = false;
            for (name, _, lo, hi) in &free_vars {
                let span = (hi - lo).abs();
                if span < 1e-9 {
                    continue;
                }
                let step = span * step_frac;
                let cur = current_free[name];
                for cand in [(cur + step).min(*hi), (cur - step).max(*lo)] {
                    if (cand - cur).abs() < 1e-9 {
                        continue;
                    }
                    let mut trial_free = current_free.clone();
                    trial_free.insert(name.clone(), cand);
                    iters += 1;
                    if let Ok(trial) = evaluate_once(spec, &trial_free, &provenance, iters) {
                        let loss = constraint_loss(&trial.constraints);
                        if loss + 1e-9 < best_loss {
                            best_loss = loss;
                            current_free = trial_free;
                            best = trial;
                            improved = true;
                            break;
                        }
                    }
                }
            }
            if best.passed && best_loss <= 0.0 {
                break;
            }
            if !improved {
                step_frac *= 0.5;
                if step_frac < 1e-4 || round > 30 {
                    break;
                }
            }
        }
        best.solver_iterations = iters;
    }

    Ok(best)
}

fn constraint_loss(results: &[ConstraintResult]) -> f64 {
    results
        .iter()
        .map(|c| {
            if c.margin < 0.0 {
                c.margin * c.margin + c.margin.abs() * 10.0
            } else {
                0.0
            }
        })
        .sum()
}

fn evaluate_once(
    spec: &BlueprintSpec,
    free_values: &BTreeMap<String, f64>,
    provenance: &BTreeMap<String, Provenance>,
    solver_iterations: usize,
) -> Result<SolvedBlueprint> {
    let mut vars = eval_var_dag(spec, free_values)?;
    let hash = compute_spec_hash(spec);
    // Re-evaluate placements for every candidate, including --try and bounded search.
    // Keep the original spec untouched so edited projects remain parametric.
    let expanded = spec
        .layout
        .as_ref()
        .map(|layout| layout.expand(spec, &mut vars))
        .transpose()?;
    let (spec, mesh_material_classes) = match expanded.as_ref() {
        Some((exp_spec, classes)) => (exp_spec, classes.clone()),
        None => (spec, BTreeMap::new()),
    };

    // Solve declarative 2D sketches upstream BEFORE parts/mates so solved geometric
    // dimensions (e.g. tangent-solved bore diameter `sketch_<sk>_<circle>_d`) can
    // causally drive parts and typed static mates!
    let mut solved_contours = spec.contours.clone();
    let mut solved_sketches = Vec::with_capacity(spec.sketches.len());
    let mut sketch_var_keys: BTreeSet<String> = BTreeSet::new();
    let mut var_provenance = provenance.clone();
    for sk in &spec.sketches {
        let s = crate::sketch::solve_sketch(sk, &vars)?;
        if s.status == "over_constrained" || s.status == "invalid_geometry" {
            let details: Vec<String> = s
                .offending_constraints
                .iter()
                .take(4)
                .map(|o| format!("{} (res={:.3e})", o.label, o.residual))
                .collect();
            bail!(
                "Sketch '{}' failed ({}, max_residual={:.3e}): {}",
                s.id,
                s.status,
                s.max_residual,
                details.join(", ")
            );
        }
        if !s.contour.is_empty() {
            solved_contours.insert(s.id.clone(), s.contour.clone());
        }
        let sk_id = sanitize_sketch_ident(&s.id);
        let mut inject = |k: String, v: f64| {
            if v.is_finite() && !spec.vars.contains_key(&k) {
                vars.insert(k.clone(), v);
                var_provenance.insert(k.clone(), Provenance::Solved);
                sketch_var_keys.insert(k);
            }
        };
        inject(format!("sketch_{sk_id}_outer_area"), s.outer_area);
        inject(format!("sketch_{sk_id}_net_area"), s.net_area);
        for c in &s.circles {
            let cid = sanitize_sketch_ident(&c.id);
            inject(format!("sketch_{sk_id}_{cid}_r"), c.radius);
            inject(format!("sketch_{sk_id}_{cid}_d"), c.radius * 2.0);
            inject(format!("sketch_{sk_id}_{cid}_cx"), c.cx);
            inject(format!("sketch_{sk_id}_{cid}_cy"), c.cy);
        }
        for pt in &s.points {
            let pid = sanitize_sketch_ident(&pt.id);
            inject(format!("sketch_{sk_id}_{pid}_x"), pt.x);
            inject(format!("sketch_{sk_id}_{pid}_y"), pt.y);
        }
        for l in &s.lines {
            let lid = sanitize_sketch_ident(&l.id);
            inject(format!("sketch_{sk_id}_{lid}_len"), l.length);
        }
        solved_sketches.push(s);
    }

    let eval_e = |e: &ExprOrNum, ctx_label: &str| -> Result<f64> {
        match e {
            ExprOrNum::Num(n) => Ok(*n),
            ExprOrNum::Expr(s) => {
                eval_expr(s, &vars).with_context(|| format!("evaluating {ctx_label} ({s:?})"))
            }
        }
    };

    let env_w = eval_e(&spec.envelope.width, "envelope.width")?;
    let env_h = eval_e(&spec.envelope.height, "envelope.height")?;
    let env_d = eval_e(&spec.envelope.depth, "envelope.depth")?;
    let env_r = eval_e(&spec.envelope.corner_radius, "envelope.corner_radius")?;
    let env_wt = eval_e(&spec.envelope.wall_thickness, "envelope.wall_thickness")?;
    let env_py = match &spec.envelope.parting_y {
        Some(e) => Some(eval_e(e, "envelope.parting_y")?),
        None => None,
    };
    let env_orig = [
        eval_e(&spec.envelope.origin[0], "envelope.origin[0]")?,
        eval_e(&spec.envelope.origin[1], "envelope.origin[1]")?,
        eval_e(&spec.envelope.origin[2], "envelope.origin[2]")?,
    ];

    let env_aabb = Aabb {
        min: [
            env_orig[0] - env_w * 0.5,
            env_orig[1],
            env_orig[2] - env_d * 0.5,
        ],
        max: [
            env_orig[0] + env_w * 0.5,
            env_orig[1] + env_h,
            env_orig[2] + env_d * 0.5,
        ],
    };

    let envelope = SolvedEnvelope {
        shape: spec.envelope.shape.clone(),
        width: env_w,
        height: env_h,
        depth: env_d,
        corner_radius: env_r,
        wall_thickness: env_wt,
        parting_y: env_py,
        origin: env_orig,
        aabb: env_aabb,
        loft_stations: spec.envelope.loft_stations.clone(),
    };

    let mut parts = Vec::with_capacity(spec.parts.len());
    let mut part_idx_by_id: BTreeMap<String, usize> = BTreeMap::new();

    for p in &spec.parts {
        let std_ref = p.standard.as_deref().and_then(lookup_standard);
        if let Some(std_name) = &p.standard {
            if std_ref.is_none() {
                bail!(
                    "unknown standard part {:?} referenced by part {:?}",
                    std_name,
                    p.id
                );
            }
        }

        let pos = [
            eval_e(&p.pos[0], &format!("part.{}.pos[0]", p.id))?,
            eval_e(&p.pos[1], &format!("part.{}.pos[1]", p.id))?,
            eval_e(&p.pos[2], &format!("part.{}.pos[2]", p.id))?,
        ];

        let size = match &p.size {
            Some(sz) => [
                eval_e(&sz[0], &format!("part.{}.size[0]", p.id))?,
                eval_e(&sz[1], &format!("part.{}.size[1]", p.id))?,
                eval_e(&sz[2], &format!("part.{}.size[2]", p.id))?,
            ],
            None => match std_ref {
                Some(s) => s.size_in_units(spec.meta.units),
                None => bail!("part {:?} must specify either `size` or `standard`", p.id),
            },
        };

        let shape = if p.size.is_none() {
            std_ref.map(|s| s.shape).unwrap_or(p.shape)
        } else {
            p.shape
        };

        let material_class = p
            .material_class
            .or_else(|| std_ref.map(|s| s.material_class))
            .unwrap_or(MaterialClass::MattePolymer);

        let density = p
            .density_g_cm3
            .or_else(|| std_ref.map(|s| s.density_g_cm3))
            .unwrap_or_else(|| default_density(material_class));

        let fill_factor = p.fill_factor.unwrap_or(match p.role {
            PartRole::ShellOuter | PartRole::ShellLid => 0.25,
            _ => 0.90,
        });

        let corner_radius = match &p.corner_radius {
            Some(cr) => eval_e(cr, &format!("part.{}.corner_radius", p.id))?,
            None => 0.0,
        };

        // Compute volume in cm^3 and mass in grams
        let mm_scale = spec.meta.units.to_mm();
        let vol_mm3 = match shape {
            ShapeKind::Cylinder => {
                let r = 0.5 * size[0].min(size[2]) * mm_scale;
                std::f64::consts::PI * r * r * (size[1] * mm_scale)
            }
            ShapeKind::Sphere => {
                let r = 0.5 * size[0].min(size[1]).min(size[2]) * mm_scale;
                (4.0 / 3.0) * std::f64::consts::PI * r * r * r
            }
            ShapeKind::Capsule => {
                let r = 0.5 * size[0].min(size[2]) * mm_scale;
                let h_cyl = (size[1] * mm_scale - 2.0 * r).max(0.0);
                std::f64::consts::PI * r * r * h_cyl
                    + (4.0 / 3.0) * std::f64::consts::PI * r * r * r
            }
            ShapeKind::Box | ShapeKind::RoundedBox => {
                (size[0] * mm_scale) * (size[1] * mm_scale) * (size[2] * mm_scale)
            }
        };
        let mass_g = (vol_mm3 * 1e-3) * fill_factor * density;

        let mesh_patterns = if p.mesh_patterns.is_empty() {
            vec![format!("*{}*", p.id)]
        } else {
            p.mesh_patterns.clone()
        };

        let mut solved_part = SolvedPart {
            instance_path: p.id.clone(),
            id: p.id.clone(),
            label: if p.label.is_empty() {
                std_ref
                    .map(|s| s.label.to_string())
                    .unwrap_or_else(|| p.id.clone())
            } else {
                p.label.clone()
            },
            role: p.role,
            layer: p.layer.clone(),
            depth: 0,
            detail_level: p.detail_level,
            sub_blueprint: p.sub_blueprint.clone(),
            sub_glb: p.sub_glb.clone(),
            ecad_source: p.ecad_source.clone(),
            mount_port: p.mount_port.clone(),
            mirror_axis: p.mirror_axis.clone(),
            standard: p.standard.clone(),
            shape,
            pos,
            size,
            corner_radius,
            rot_deg: p.rot_deg,
            material_class,
            color: p.color.clone(),
            density_g_cm3: density,
            fill_factor,
            mass_g: round3(mass_g),
            aabb: Aabb::empty(),
            explode_vec: p.explode_vec,
            parent: p.parent.clone(),
            mesh_patterns,
            provenance: if std_ref.is_some() {
                Provenance::Standard
            } else {
                p.provenance
            },
            min_bevel: p.min_bevel,
        };
        solved_part.aabb = solved_part.transformed_aabb(DMat4::IDENTITY);
        part_idx_by_id.insert(p.id.clone(), parts.len());
        parts.push(solved_part);
    }

    let mut ports = Vec::with_capacity(spec.ports.len());
    let mut port_by_id: BTreeMap<String, usize> = BTreeMap::new();
    for pt in &spec.ports {
        let sp = SolvedPort {
            id: pt.id.clone(),
            kind: pt.kind.clone(),
            pos: [
                eval_e(&pt.pos[0], &format!("port.{}.pos[0]", pt.id))?,
                eval_e(&pt.pos[1], &format!("port.{}.pos[1]", pt.id))?,
                eval_e(&pt.pos[2], &format!("port.{}.pos[2]", pt.id))?,
            ],
            normal: pt.normal,
            size: [
                eval_e(&pt.size[0], &format!("port.{}.size[0]", pt.id))?,
                eval_e(&pt.size[1], &format!("port.{}.size[1]", pt.id))?,
                eval_e(&pt.size[2], &format!("port.{}.size[2]", pt.id))?,
            ],
            part_id: pt.part_id.clone(),
            partner_port: pt.partner_port.clone(),
            tolerance: pt.tolerance,
        };
        port_by_id.insert(pt.id.clone(), ports.len());
        ports.push(sp);
    }

    let mut joints = Vec::with_capacity(spec.joints.len());
    let mut joint_by_id: BTreeMap<String, usize> = BTreeMap::new();
    for j in &spec.joints {
        let lift = match &j.lift {
            Some(l) => eval_e(l, &format!("joint.{}.lift", j.id))?,
            None => 0.0,
        };
        let sj = SolvedJoint {
            id: j.id.clone(),
            kind: j.kind,
            part_ids: j.part_ids.clone(),
            pivot: [
                eval_e(&j.pivot[0], &format!("joint.{}.pivot[0]", j.id))?,
                eval_e(&j.pivot[1], &format!("joint.{}.pivot[1]", j.id))?,
                eval_e(&j.pivot[2], &format!("joint.{}.pivot[2]", j.id))?,
            ],
            axis: j.axis,
            range: [
                eval_e(&j.range[0], &format!("joint.{}.range[0]", j.id))?,
                eval_e(&j.range[1], &format!("joint.{}.range[1]", j.id))?,
            ],
            initial: j.initial,
            lift,
            pitch_per_rev: j.pitch_per_rev,
            freq_hz: j.freq_hz,
            step_deg: j.step_deg,
            motion_profile: j.motion_profile,
            parent_joint: j.parent_joint.clone(),
            driven_by: j.driven_by.clone(),
            obstacles: j.obstacles.clone(),
            min_clearance: j.min_clearance,
            animation_clip: j.animation_clip.clone(),
            duration_s: j.duration_s,
            depth: 0,
        };
        joint_by_id.insert(j.id.clone(), joints.len());
        joints.push(sj);
    }

    // Compute physical mass & Center of Mass stability across closed & open joint states
    let mass_balance = compute_mass_balance(&parts, &joints, &envelope);

    // Evaluate all declared constraints
    let mut sweep_requirements = Vec::new();
    let mut mates = Vec::new();
    let mut seen_mate_ids = BTreeSet::new();
    let mut constraints = Vec::with_capacity(spec.constraints.len());
    for (idx, c) in spec.constraints.iter().enumerate() {
        let res = eval_constraint(
            idx,
            c,
            spec.meta.units,
            &vars,
            &envelope,
            &parts,
            &part_idx_by_id,
            &ports,
            &port_by_id,
            &joints,
            &joint_by_id,
            &mut sweep_requirements,
            &mut mates,
            &mut seen_mate_ids,
        )?;
        constraints.push(res);
    }

    // Evaluate declarative landmarks (expanding `mirror = "x"|"y"|"z"` into symmetric pairs!) and surface zones
    let mut landmarks = Vec::with_capacity(spec.landmarks.len() * 2);
    for lm in &spec.landmarks {
        let lpos = [
            round3(eval_e(&lm.pos[0], &format!("landmark.{}.pos[0]", lm.id))?),
            round3(eval_e(&lm.pos[1], &format!("landmark.{}.pos[1]", lm.id))?),
            round3(eval_e(&lm.pos[2], &format!("landmark.{}.pos[2]", lm.id))?),
        ];
        let lrad = match &lm.radius {
            Some(r) => Some(round3(eval_e(r, &format!("landmark.{}.radius", lm.id))?)),
            None => None,
        };
        let lnrm = lm.normal.map(|n| {
            let v = DVec3::from_array(n).normalize_or_zero();
            [round3(v.x), round3(v.y), round3(v.z)]
        });
        landmarks.push(SolvedLandmark {
            id: lm.id.clone(),
            kind: lm.kind.clone(),
            pos: lpos,
            normal: lnrm,
            radius: lrad,
            mirrored_from: None,
            note: lm.note.clone(),
        });
        if let Some(axis) = lm.mirror.as_deref() {
            let ax = axis.trim().to_ascii_lowercase();
            let axis_i = match ax.as_str() {
                "x" => Some(0),
                "y" => Some(1),
                "z" => Some(2),
                _ => None,
            };
            if let Some(ai) = axis_i {
                let mut mpos = lpos;
                mpos[ai] = round3(-mpos[ai]);
                let mnrm = lnrm.map(|mut n| {
                    n[ai] = round3(-n[ai]);
                    n
                });
                let mid = if let Some(stem) = lm.id.strip_suffix("_L") {
                    format!("{stem}_R")
                } else if let Some(stem) = lm.id.strip_suffix("_R") {
                    format!("{stem}_L")
                } else if let Some(stem) = lm.id.strip_suffix("_l") {
                    format!("{stem}_r")
                } else if let Some(stem) = lm.id.strip_suffix("_r") {
                    format!("{stem}_l")
                } else {
                    format!("{}_mirror", lm.id)
                };
                landmarks.push(SolvedLandmark {
                    id: mid,
                    kind: lm.kind.clone(),
                    pos: mpos,
                    normal: mnrm,
                    radius: lrad,
                    mirrored_from: Some(lm.id.clone()),
                    note: lm.note.clone(),
                });
            }
        }
    }

    let mut zones = Vec::with_capacity(spec.zones.len());
    for z in &spec.zones {
        let zpos = match &z.pos {
            Some(p) => Some([
                round3(eval_e(&p[0], &format!("zone.{}.pos[0]", z.id))?),
                round3(eval_e(&p[1], &format!("zone.{}.pos[1]", z.id))?),
                round3(eval_e(&p[2], &format!("zone.{}.pos[2]", z.id))?),
            ]),
            None => None,
        };
        let zsize = match &z.size {
            Some(s) => Some([
                round3(eval_e(&s[0], &format!("zone.{}.size[0]", z.id))?),
                round3(eval_e(&s[1], &format!("zone.{}.size[1]", z.id))?),
                round3(eval_e(&s[2], &format!("zone.{}.size[2]", z.id))?),
            ]),
            None => None,
        };
        let zrad = match &z.radius {
            Some(r) => Some(round3(eval_e(r, &format!("zone.{}.radius", z.id))?)),
            None => None,
        };
        zones.push(SolvedZone {
            id: z.id.clone(),
            kind: z.kind.clone(),
            landmarks: z.landmarks.clone(),
            pos: zpos,
            size: zsize,
            radius: zrad,
            coat_mask: z.coat_mask,
            length_mm: z.length_mm,
            lift_mm: z.lift_mm,
        });
    }

    let mut resolved_sequences = Vec::with_capacity(spec.sequences.len());
    for seq in &spec.sequences {
        let mut s = seq.clone();
        for (si, st) in s.steps.iter_mut().enumerate() {
            if let Some(end_s) = st.end_s {
                st.duration_s = (end_s - st.start_s).max(0.01);
            }
            if let Some(ref f) = st.from {
                st.from = Some(ExprOrNum::Num(eval_e(
                    f,
                    &format!("sequence.{}.steps[{si}].from", seq.id),
                )?));
            }
            if let Some(ref t) = st.to {
                st.to = Some(ExprOrNum::Num(eval_e(
                    t,
                    &format!("sequence.{}.steps[{si}].to", seq.id),
                )?));
            }
        }
        resolved_sequences.push(s);
    }

    let fail_count = constraints.iter().filter(|c| !c.passed).count();
    // Dotted layout anchors are available during evaluation, but must not
    // appear as editable variables or invalid Sculta assignment targets.
    if expanded.is_some() {
        vars.retain(|key, _| spec.vars.contains_key(key) || sketch_var_keys.contains(key));
    }

    let solved = SolvedBlueprint {
        mechanics: spec.mechanics.clone(),
        spec_hash: hash,
        name: spec.meta.name.clone(),
        category: spec.meta.category.clone(),
        units: spec.meta.units,
        description: spec.meta.description.clone(),
        vars,
        var_provenance,
        envelope,
        ports,
        parts,
        joints,
        sequences: resolved_sequences,
        constraints,
        sweep_requirements,
        mates,
        mass_balance,
        passed: fail_count == 0,
        fail_count,
        solver_iterations,
        contours: solved_contours,
        sketches: solved_sketches,
        sim: spec.sim.clone().filter(|s| !s.is_empty()),
        lighting: spec.lighting.clone().filter(|l| !l.is_empty()),
        landmarks,
        zones,
        coat: spec.coat.clone(),
        active_max_depth: 0,
        max_depth_applied: None,
        mesh_material_classes,
    };
    if solved.mechanics.is_some() {
        // Validate against the evaluated part ids, including layout-generated parts.
        bluedraft_mechanics::infer(&serde_json::to_vec(&solved)?)
            .map_err(|e| anyhow!("Invalid mechanics: {e}"))?;
    }
    Ok(solved)
}

fn sanitize_sketch_ident(raw: &str) -> String {
    raw.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn eval_var_dag(
    spec: &BlueprintSpec,
    free_values: &BTreeMap<String, f64>,
) -> Result<BTreeMap<String, f64>> {
    let mut exprs: BTreeMap<String, String> = BTreeMap::new();
    let mut resolved: BTreeMap<String, f64> = BTreeMap::new();

    for (k, v) in &spec.vars {
        match v {
            VarInput::Number(n) => {
                resolved.insert(k.clone(), *n);
            }
            VarInput::Expr(s) => {
                exprs.insert(k.clone(), s.clone());
            }
            VarInput::Detailed(d) => {
                if let Some(e) = &d.expr {
                    exprs.insert(k.clone(), e.clone());
                } else if let Some(&fv) = free_values.get(k) {
                    resolved.insert(k.clone(), fv);
                } else {
                    resolved.insert(k.clone(), d.initial.unwrap_or(0.0));
                }
            }
        }
    }

    // Dependency topological passes
    let mut pending: BTreeMap<String, (String, BTreeSet<String>)> = BTreeMap::new();
    for (k, e) in exprs {
        let deps = extract_deps(&e)?;
        pending.insert(k, (e, deps));
    }

    while !pending.is_empty() {
        let mut progressed = false;
        let keys: Vec<String> = pending.keys().cloned().collect();
        for k in keys {
            let ready = pending[&k].1.iter().all(|d| resolved.contains_key(d));
            if ready {
                let (expr_str, _) = pending.remove(&k).unwrap();
                let val = eval_expr(&expr_str, &resolved)
                    .with_context(|| format!("evaluating variable {k} = {expr_str:?}"))?;
                resolved.insert(k, val);
                progressed = true;
            }
        }
        if !progressed {
            let stuck: Vec<String> = pending
                .iter()
                .map(|(k, (_, deps))| {
                    let missing: Vec<&String> =
                        deps.iter().filter(|d| !resolved.contains_key(*d)).collect();
                    format!("{k} (needs {:?})", missing)
                })
                .collect();
            bail!(
                "cyclic or undefined variable dependencies: {}",
                stuck.join(", ")
            );
        }
    }

    Ok(resolved)
}

#[allow(clippy::too_many_arguments)]
fn eval_constraint(
    idx: usize,
    c: &ConstraintSpec,
    bp_units: Units,
    vars: &BTreeMap<String, f64>,
    envelope: &SolvedEnvelope,
    parts: &[SolvedPart],
    part_map: &BTreeMap<String, usize>,
    ports: &[SolvedPort],
    port_map: &BTreeMap<String, usize>,
    joints: &[SolvedJoint],
    joint_map: &BTreeMap<String, usize>,
    sweeps: &mut Vec<SweepRequirement>,
    mates: &mut Vec<crate::mates::SolvedMate>,
    seen_mate_ids: &mut BTreeSet<String>,
) -> Result<ConstraintResult> {
    let eval_opt = |e: &Option<ExprOrNum>, default: f64| -> Result<f64> {
        match e {
            Some(ExprOrNum::Num(n)) => Ok(*n),
            Some(ExprOrNum::Expr(s)) => eval_expr(s, vars),
            None => Ok(default),
        }
    };
    let eval_req = |e: &ExprOrNum| -> Result<f64> {
        match e {
            ExprOrNum::Num(n) => Ok(*n),
            ExprOrNum::Expr(s) => eval_expr(s, vars),
        }
    };

    match c {
        ConstraintSpec::Inside {
            part,
            container,
            margin,
        } => {
            let p = parts
                .get(
                    *part_map
                        .get(part)
                        .ok_or_else(|| anyhow!("unknown part {part:?}"))?,
                )
                .unwrap();
            let req_margin = eval_opt(margin, envelope.wall_thickness)?;
            let mut worst_sdf = f64::NEG_INFINITY;
            let mut worst_pt = DVec3::ZERO;

            if let Some(cont_id) = container {
                let cont = parts
                    .get(
                        *part_map
                            .get(cont_id)
                            .ok_or_else(|| anyhow!("unknown container {cont_id:?}"))?,
                    )
                    .unwrap();
                for pt in p.sample_corners() {
                    let sd = cont.sdf(pt);
                    if sd > worst_sdf {
                        worst_sdf = sd;
                        worst_pt = pt;
                    }
                }
            } else {
                for pt in p.sample_corners() {
                    let sd = envelope.sdf(pt);
                    if sd > worst_sdf {
                        worst_sdf = sd;
                        worst_pt = pt;
                    }
                }
            }
            // Inside means worst_sdf <= -req_margin => margin_val = -req_margin - worst_sdf
            let signed_margin = -req_margin - worst_sdf;
            let passed = signed_margin >= -1e-6;
            let target = container.as_deref().unwrap_or("envelope");
            Ok(ConstraintResult {
                index: idx,
                kind: "inside".to_string(),
                summary: format!("{part} inside {target} (wall >= {req_margin:.2})"),
                passed,
                margin: round3(signed_margin),
                detail: format!(
                    "worst corner ({:.2}, {:.2}, {:.2}) has wall clearance {:.2} vs required {:.2}",
                    worst_pt.x, worst_pt.y, worst_pt.z, -worst_sdf, req_margin
                ),
                suggestion: if passed {
                    None
                } else {
                    Some(format!(
                        "shrink or shift {part} inward by {:.2} away from ({:.2}, {:.2}, {:.2})",
                        -signed_margin + 0.1,
                        worst_pt.x,
                        worst_pt.y,
                        worst_pt.z
                    ))
                },
            })
        }
        ConstraintSpec::Clear { a, b, min_gap } => {
            let pa = parts
                .get(
                    *part_map
                        .get(a)
                        .ok_or_else(|| anyhow!("unknown part {a:?}"))?,
                )
                .unwrap();
            let pb = parts
                .get(
                    *part_map
                        .get(b)
                        .ok_or_else(|| anyhow!("unknown part {b:?}"))?,
                )
                .unwrap();
            let req = eval_req(min_gap)?;
            let dist = part_signed_distance(pa, pb);
            let signed_margin = dist - req;
            let passed = signed_margin >= -1e-6;
            Ok(ConstraintResult {
                index: idx,
                kind: "clear".to_string(),
                summary: format!("clear({a}, {b}) >= {req:.2}"),
                passed,
                margin: round3(signed_margin),
                detail: format!("actual separation {dist:.2} vs min_gap {req:.2}"),
                suggestion: if passed {
                    None
                } else {
                    Some(format!(
                        "increase spacing between {a} and {b} by at least {:.2}",
                        -signed_margin
                    ))
                },
            })
        }
        ConstraintSpec::Embed {
            a,
            b,
            min_embed,
            max_embed,
        } => {
            let pa = parts
                .get(
                    *part_map
                        .get(a)
                        .ok_or_else(|| anyhow!("unknown part {a:?}"))?,
                )
                .unwrap();
            let pb = parts
                .get(
                    *part_map
                        .get(b)
                        .ok_or_else(|| anyhow!("unknown part {b:?}"))?,
                )
                .unwrap();
            let min_e = eval_req(min_embed)?;
            let max_e = eval_opt(max_embed, f64::INFINITY)?;
            let dist = pa.aabb.signed_distance(&pb.aabb);
            let overlap = -dist; // positive when overlapping
            let margin_lo = overlap - min_e;
            let margin_hi = if max_e.is_finite() {
                max_e - overlap
            } else {
                f64::INFINITY
            };
            let signed_margin = margin_lo.min(margin_hi);
            let passed = signed_margin >= -1e-6;
            Ok(ConstraintResult {
                index: idx,
                kind: "embed".to_string(),
                summary: format!("embed({a} into {b}) >= {min_e:.2}"),
                passed,
                margin: round3(signed_margin),
                detail: format!("measured embed depth {overlap:.2} (required >= {min_e:.2})"),
                suggestion: if passed {
                    None
                } else if overlap < min_e {
                    Some(format!(
                        "{a} is floating or flush ({overlap:.2}); push into {b} by {:.2}",
                        min_e - overlap
                    ))
                } else {
                    Some(format!(
                        "{a} embeds too deeply ({overlap:.2} > {max_e:.2}); back off by {:.2}",
                        overlap - max_e
                    ))
                },
            })
        }
        ConstraintSpec::SweepClear {
            joint,
            obstacles,
            min_gap,
            steps,
        } => {
            let j = joints
                .get(
                    *joint_map
                        .get(joint)
                        .ok_or_else(|| anyhow!("unknown joint {joint:?}"))?,
                )
                .unwrap();
            let req = eval_opt(min_gap, j.min_clearance)?;
            let n_steps = steps.unwrap_or(36).max(6);
            let obs_ids: Vec<String> = if !obstacles.is_empty() {
                obstacles.clone()
            } else if !j.obstacles.is_empty() {
                j.obstacles.clone()
            } else {
                parts
                    .iter()
                    .filter(|p| !j.part_ids.contains(&p.id))
                    .map(|p| p.id.clone())
                    .collect()
            };
            for id in &obs_ids {
                if !part_map.contains_key(id) {
                    bail!("unknown sweep obstacle {id:?}");
                }
            }
            let sweep = analyze_sweep(j, &obs_ids, parts, part_map, n_steps, req);
            let coverage = if sweep.sampled {
                "sampled"
            } else {
                "continuous boxes"
            };
            let (worst_dist, worst_val, worst_pair) = (sweep.gap, sweep.state, sweep.pair);
            sweeps.push(SweepRequirement {
                joint: joint.clone(),
                obstacles: obs_ids,
                min_gap: req,
            });
            let signed_margin = worst_dist - req;
            let passed = signed_margin >= -1e-6;
            Ok(ConstraintResult {
                index: idx,
                kind: "sweep_clear".to_string(),
                summary: format!(
                    "sweep_clear({joint}, {:.0}..{:.0}) >= {req:.2}",
                    j.range[0], j.range[1]
                ),
                passed,
                margin: round3(signed_margin),
                detail: format!(
                    "min swept clearance {worst_dist:.2} at state {worst_val:.1} ({worst_pair}, {coverage})"
                ),
                suggestion: if passed {
                    None
                } else {
                    Some(format!(
                        "adjust joint {joint} pivot or add chamfer/clearance of {:.2} for {worst_pair} at state {worst_val:.1}",
                        -signed_margin + 0.1
                    ))
                },
            })
        }
        ConstraintSpec::Grounded { part, tolerance } => {
            let p = parts
                .get(
                    *part_map
                        .get(part)
                        .ok_or_else(|| anyhow!("unknown part {part:?}"))?,
                )
                .unwrap();
            let err = p.aabb.min[1].abs();
            let signed_margin = tolerance - err;
            let passed = signed_margin >= -1e-6;
            Ok(ConstraintResult {
                index: idx,
                kind: "grounded".to_string(),
                summary: format!("grounded({part}, y=0 ± {tolerance:.2})"),
                passed,
                margin: round3(signed_margin),
                detail: format!("{part} bottom y = {:.3}", p.aabb.min[1]),
                suggestion: if passed {
                    None
                } else {
                    Some(format!("shift {part}.pos[1] by {:+.3}", -p.aabb.min[1]))
                },
            })
        }
        ConstraintSpec::StableCom {
            base_part,
            joint,
            min_margin,
        } => {
            let base = parts
                .get(
                    *part_map
                        .get(base_part)
                        .ok_or_else(|| anyhow!("unknown base_part {base_part:?}"))?,
                )
                .unwrap();
            let support = [
                base.aabb.min[0],
                base.aabb.max[0],
                base.aabb.min[2],
                base.aabb.max[2],
            ];
            let mut worst_m = f64::INFINITY;
            let mut worst_state = "closed".to_string();
            let check_com = |com: DVec3| -> f64 {
                (com.x - support[0])
                    .min(support[1] - com.x)
                    .min(com.z - support[2])
                    .min(support[3] - com.z)
            };
            let com0 = assembly_com(parts, None, 0.0);
            worst_m = worst_m.min(check_com(com0));

            if let Some(jid) = joint {
                let j = joints
                    .get(
                        *joint_map
                            .get(jid)
                            .ok_or_else(|| anyhow!("unknown joint {jid:?}"))?,
                    )
                    .unwrap();
                for s in 0..=12 {
                    let val = j.range[0] + (j.range[1] - j.range[0]) * (s as f64 / 12.0);
                    let m = check_com(assembly_com(parts, Some(j), val));
                    if m < worst_m {
                        worst_m = m;
                        worst_state = format!("{jid}={val:.1}");
                    }
                }
            }
            let signed_margin = worst_m - min_margin;
            let passed = signed_margin >= -1e-6;
            Ok(ConstraintResult {
                index: idx,
                kind: "stable_com".to_string(),
                summary: format!("stable_com(base={base_part}) >= {min_margin:.2}"),
                passed,
                margin: round3(signed_margin),
                detail: format!(
                    "CoM support margin {worst_m:.2} at state {worst_state} (closed CoM=({:.2},{:.2},{:.2}))",
                    com0.x, com0.y, com0.z
                ),
                suggestion: if passed {
                    None
                } else {
                    Some("shift heavy internal mass (battery/ballast) toward base center or reduce lid mass".to_string())
                },
            })
        }
        ConstraintSpec::PortAlign { a, b, max_offset } => {
            let pa = ports
                .get(
                    *port_map
                        .get(a)
                        .ok_or_else(|| anyhow!("unknown port {a:?}"))?,
                )
                .unwrap();
            let pb = ports
                .get(
                    *port_map
                        .get(b)
                        .ok_or_else(|| anyhow!("unknown port {b:?}"))?,
                )
                .unwrap();
            let dist = DVec3::from_array(pa.pos).distance(DVec3::from_array(pb.pos));
            let signed_margin = max_offset - dist;
            let passed = signed_margin >= -1e-6;
            Ok(ConstraintResult {
                index: idx,
                kind: "port_align".to_string(),
                summary: format!("port_align({a}, {b}) <= {max_offset:.2}"),
                passed,
                margin: round3(signed_margin),
                detail: format!("port center offset {dist:.3} vs max {max_offset:.3}"),
                suggestion: if passed {
                    None
                } else {
                    Some(format!("align port {a} center to {:?}", pb.pos))
                },
            })
        }
        ConstraintSpec::PegSocket(mate_spec) => {
            let (cr, sm) = crate::mates::eval_peg_socket(
                idx,
                mate_spec,
                bp_units,
                vars,
                parts,
                part_map,
                ports,
                port_map,
                seen_mate_ids,
            )?;
            mates.push(sm);
            Ok(cr)
        }
        ConstraintSpec::SeatFace(mate_spec) => {
            let (cr, sm) = crate::mates::eval_seat_face(
                idx,
                mate_spec,
                bp_units,
                vars,
                parts,
                part_map,
                ports,
                port_map,
                seen_mate_ids,
            )?;
            mates.push(sm);
            Ok(cr)
        }
    }
}

fn part_signed_distance(a: &SolvedPart, b: &SolvedPart) -> f64 {
    // Combine AABB distance with sampled-corner SDF check for accurate curved/rotated shapes
    let mut best = a.aabb.signed_distance(&b.aabb);
    if best < 1.0 {
        let mut min_pt_sdf = f64::INFINITY;
        for pt in a.sample_corners() {
            min_pt_sdf = min_pt_sdf.min(b.sdf(pt));
        }
        for pt in b.sample_corners() {
            min_pt_sdf = min_pt_sdf.min(a.sdf(pt));
        }
        // Only relax when shapes are curved (sphere/cylinder/capsule/rounded_box) and corners clear
        if min_pt_sdf > best {
            best = best.max(min_pt_sdf * 0.9);
        }
    }
    best
}

/// A requested margin survives compilation independently of the sampled motion report.
/// Obstacles are the resolved part IDs, including any explicit per-constraint overrides.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepRequirement {
    pub joint: String,
    pub obstacles: Vec<String>,
    pub min_gap: f64,
}

struct SweepAnalysis {
    gap: f64,
    state: f64,
    pair: String,
    safe_until: Option<f64>,
    first_limit: Option<String>,
    sampled: bool,
}

// For a straight axial slide only one of the three box separations changes.
// The Euclidean gap (and the signed overlap) is monotone in that separation.
// Check the raw axis, as e.g. normalize([0, 0, 49]) can be one ULP short of one.
fn axial_pair(
    j: &SolvedJoint,
    a: &SolvedPart,
    b: &SolvedPart,
    req: f64,
) -> Option<(f64, f64, Option<f64>)> {
    let eligible =
        |p: &SolvedPart| p.shape == ShapeKind::Box && p.rot_deg == [0.; 3] && p.corner_radius == 0.;
    if j.kind != JointKind::Slide
        || !eligible(a)
        || !eligible(b)
        || j.axis.iter().filter(|&&v| v != 0.).count() != 1
        || !DVec3::from_array(j.axis).length_squared().is_normal()
    {
        return None;
    }
    let velocity = j.delta_at(1.).0;
    let center = DVec3::from_array(a.pos);
    let [start, end] = j.range;
    let closest = ((DVec3::from_array(b.pos) - center).dot(velocity) / velocity.length_squared())
        .clamp(start.min(end), start.max(end));
    let gap = |s: f64| {
        Aabb::from_center_size(center + velocity * s, DVec3::from_array(a.size))
            .signed_distance(&b.aabb)
    };
    let worst = gap(closest);
    // Keep the safe side of the boundary even for reverse travel and corner approach.
    let safe = if worst >= req {
        Some(end)
    } else if gap(start) < req {
        None
    } else {
        let (mut lo, mut hi) = (start, closest);
        for _ in 0..52 {
            let mid = (lo + hi) * 0.5;
            if gap(mid) >= req {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(lo)
    };
    Some((worst, closest, safe))
}

fn analyze_sweep(
    j: &SolvedJoint,
    obstacles: &[String],
    parts: &[SolvedPart],
    ids: &BTreeMap<String, usize>,
    steps: usize,
    req: f64,
) -> SweepAnalysis {
    let [start, end] = j.range;
    let mut r = SweepAnalysis {
        gap: f64::INFINITY,
        state: start,
        pair: "none".into(),
        safe_until: Some(end),
        first_limit: None,
        sampled: false,
    };
    for mid in &j.part_ids {
        let Some(&mi) = ids.get(mid) else { continue };
        let a = &parts[mi];
        let mut fallback = Vec::new();
        for oid in obstacles {
            if j.part_ids.contains(oid) {
                continue;
            }
            let Some(&oi) = ids.get(oid) else { continue };
            let b = &parts[oi];
            if let Some((gap, state, safe)) = axial_pair(j, a, b, req) {
                if gap < r.gap {
                    r.gap = gap;
                    r.state = state;
                    r.pair = format!("{mid} vs {oid}");
                }
                if r.safe_until.is_some()
                    && safe
                        .is_none_or(|v| (v - start).abs() < (r.safe_until.unwrap() - start).abs())
                {
                    r.safe_until = safe;
                    r.first_limit = Some(format!("{mid} vs {oid}"));
                }
            } else {
                fallback.push(b);
            }
        }
        if fallback.is_empty() {
            continue;
        }
        r.sampled = true;
        let points = a.sample_corners();
        let mut prior = None;
        for s in 0..=steps.max(1) {
            let state = start + (end - start) * (s as f64 / steps.max(1) as f64);
            let xf = j.transform_at(state);
            let bounds = a.transformed_aabb(xf);
            for b in &fallback {
                let lower = bounds.signed_distance(&b.aabb);
                let gap = if lower < 0.5 {
                    lower.max(
                        points
                            .iter()
                            .map(|p| b.sdf(xf.transform_point3(*p)))
                            .fold(f64::INFINITY, f64::min),
                    )
                } else {
                    lower
                };
                if gap < r.gap {
                    r.gap = gap;
                    r.state = state;
                    r.pair = format!("{mid} vs {}", b.id);
                }
                if gap < req
                    && r.safe_until.is_some_and(|last| {
                        prior.is_none_or(|p: f64| (p - start).abs() < (last - start).abs())
                    })
                {
                    r.safe_until = prior;
                    r.first_limit = Some(format!("{mid} vs {}", b.id));
                }
            }
            prior = Some(state);
        }
    }
    r
}

pub fn evaluate_joint_sweep(
    joint: &SolvedJoint,
    obs_ids: &[String],
    parts: &[SolvedPart],
    part_map: &BTreeMap<String, usize>,
    steps: usize,
) -> (f64, f64, String) {
    let r = analyze_sweep(joint, obs_ids, parts, part_map, steps, joint.min_clearance);
    (r.gap, r.state, r.pair)
}

fn assembly_com(parts: &[SolvedPart], joint: Option<&SolvedJoint>, val: f64) -> DVec3 {
    let mut total_m = 0.0;
    let mut weighted = DVec3::ZERO;
    let xf = joint.map(|j| j.transform_at(val));
    for p in parts {
        let mut c = DVec3::from_array(p.pos);
        if let (Some(j), Some(m)) = (joint, xf) {
            if j.part_ids.contains(&p.id) {
                c = m.transform_point3(c);
            }
        }
        total_m += p.mass_g;
        weighted += c * p.mass_g;
    }
    if total_m > 1e-9 {
        weighted / total_m
    } else {
        DVec3::ZERO
    }
}

pub(crate) fn compute_mass_balance(
    parts: &[SolvedPart],
    joints: &[SolvedJoint],
    envelope: &SolvedEnvelope,
) -> MassBalanceReport {
    let total_mass_g: f64 = parts.iter().map(|p| p.mass_g).sum();
    let com0 = assembly_com(parts, None, 0.0);
    // Support footprint = bottom-most shell or envelope base inset by corner radius * 0.45
    let base_inset_x = (envelope.corner_radius * 0.45).min(envelope.width * 0.2);
    let base_inset_z = (envelope.depth * 0.12).min(envelope.depth * 0.25);
    let support = [
        envelope.aabb.min[0] + base_inset_x,
        envelope.aabb.max[0] - base_inset_x,
        envelope.aabb.min[2] + base_inset_z,
        envelope.aabb.max[2] - base_inset_z,
    ];
    let margin_of = |c: DVec3| {
        (c.x - support[0])
            .min(support[1] - c.x)
            .min(c.z - support[2])
            .min(support[3] - c.z)
    };
    let closed_margin = margin_of(com0);
    let mut worst_open_margin = closed_margin;
    let mut worst_state: Option<String> = None;
    let mut worst_com: Option<[f64; 3]> = None;

    for j in joints {
        for &val in &[j.range[0], 0.5 * (j.range[0] + j.range[1]), j.range[1]] {
            let c = assembly_com(parts, Some(j), val);
            let m = margin_of(c);
            if m < worst_open_margin {
                worst_open_margin = m;
                worst_state = Some(format!("{}={:.1}", j.id, val));
                worst_com = Some([round3(c.x), round3(c.y), round3(c.z)]);
            }
        }
    }

    MassBalanceReport {
        total_mass_g: round3(total_mass_g),
        com_closed: [round3(com0.x), round3(com0.y), round3(com0.z)],
        support_xz_bounds: [
            round3(support[0]),
            round3(support[1]),
            round3(support[2]),
            round3(support[3]),
        ],
        closed_margin: round3(closed_margin),
        worst_joint_state: worst_state,
        worst_open_com: worst_com,
        worst_open_margin: round3(worst_open_margin),
        stable: worst_open_margin > 0.0,
    }
}

/// Interactive AI spatial queries against a solved blueprint.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "query", rename_all = "snake_case")]
pub enum QueryRequest {
    /// Inspect clear internal Y span inside the curved envelope at `(x, z)`.
    CavityAt {
        x: f64,
        z: f64,
        #[serde(default)]
        wall_margin: Option<f64>,
    },
    /// Find the largest free axis-aligned box inside the curved envelope avoiding existing parts.
    MaxBox {
        #[serde(default)]
        avoid: Vec<String>,
        #[serde(default)]
        y_min: Option<f64>,
        #[serde(default)]
        y_max: Option<f64>,
        #[serde(default)]
        margin: Option<f64>,
    },
    /// Project a point onto the outer envelope surface along a direction and return exact outward normal + recessed mount point.
    SurfaceMount {
        point: [f64; 3],
        dir: [f64; 3],
        #[serde(default)]
        recess_depth: f64,
    },
    /// Interrogate a joint sweep at arbitrary pivot/range without mutating the blueprint.
    JointSweep {
        joint_id: String,
        #[serde(default)]
        pivot_override: Option<[f64; 3]>,
        #[serde(default)]
        range_override: Option<[f64; 2]>,
        #[serde(default)]
        steps: Option<usize>,
    },
    /// Return compact assembly summary (dimensions, free mass/balance, failing constraints).
    Summary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResponse {
    pub ok: bool,
    pub query: String,
    pub data: serde_json::Value,
}

pub fn run_query(solved: &SolvedBlueprint, req: &QueryRequest) -> QueryResponse {
    match req {
        QueryRequest::CavityAt { x, z, wall_margin } => {
            let wall = wall_margin.unwrap_or(solved.envelope.wall_thickness);
            let y0 = solved.envelope.aabb.min[1];
            let y1 = solved.envelope.aabb.max[1];
            let steps = 400;
            let mut inside_min = f64::INFINITY;
            let mut inside_max = f64::NEG_INFINITY;
            for i in 0..=steps {
                let y = y0 + (y1 - y0) * (i as f64 / steps as f64);
                let sd = solved.envelope.sdf(DVec3::new(*x, y, *z));
                if sd <= -wall {
                    inside_min = inside_min.min(y);
                    inside_max = inside_max.max(y);
                }
            }
            let clear_h = if inside_max > inside_min {
                inside_max - inside_min
            } else {
                0.0
            };
            // Also list parts occupying this `(x, z)` column
            let occupants: Vec<serde_json::Value> = solved
                .parts
                .iter()
                .filter(|p| {
                    p.role != PartRole::ShellOuter
                        && p.role != PartRole::ShellLid
                        && *x >= p.aabb.min[0]
                        && *x <= p.aabb.max[0]
                        && *z >= p.aabb.min[2]
                        && *z <= p.aabb.max[2]
                })
                .map(|p| {
                    serde_json::json!({
                        "id": p.id,
                        "y_min": round3(p.aabb.min[1]),
                        "y_max": round3(p.aabb.max[1]),
                    })
                })
                .collect();
            QueryResponse {
                ok: clear_h > 0.0,
                query: "cavity_at".to_string(),
                data: serde_json::json!({
                    "x": x,
                    "z": z,
                    "wall_margin": wall,
                    "y_min": if clear_h > 0.0 { Some(round3(inside_min)) } else { None },
                    "y_max": if clear_h > 0.0 { Some(round3(inside_max)) } else { None },
                    "clear_height": round3(clear_h),
                    "occupants": occupants,
                }),
            }
        }
        QueryRequest::MaxBox {
            avoid,
            y_min,
            y_max,
            margin,
        } => {
            let wall = margin.unwrap_or(solved.envelope.wall_thickness);
            let avoid_parts: Vec<&SolvedPart> = solved
                .parts
                .iter()
                .filter(|p| {
                    if avoid.is_empty() {
                        p.role != PartRole::ShellOuter && p.role != PartRole::ShellLid
                    } else {
                        avoid.contains(&p.id)
                    }
                })
                .collect();

            let lo_y = y_min.unwrap_or(solved.envelope.aabb.min[1] + wall);
            let hi_y = y_max.unwrap_or(solved.envelope.aabb.max[1] - wall);
            let env = &solved.envelope;

            // Grid search candidate box centers & grow greedily inside SDF + outside avoid_parts
            let mut best_vol = 0.0_f64;
            let mut best_box: Option<Aabb> = None;

            let nx = 9;
            let ny = 9;
            let nz = 7;
            for ix in 1..nx {
                let cx = env.aabb.min[0] + env.width * (ix as f64 / nx as f64);
                for iy in 1..ny {
                    let cy = lo_y + (hi_y - lo_y) * (iy as f64 / ny as f64);
                    for iz in 1..nz {
                        let cz = env.aabb.min[2] + env.depth * (iz as f64 / nz as f64);
                        let seed = DVec3::new(cx, cy, cz);
                        if !point_free(seed, env, wall, &avoid_parts, 0.3, lo_y, hi_y) {
                            continue;
                        }
                        let mut b = Aabb {
                            min: seed.to_array(),
                            max: seed.to_array(),
                        };
                        let step = env.width.min(env.height).min(env.depth) / 48.0;
                        for _ in 0..48 {
                            let mut grew = false;
                            for axis in 0..3 {
                                for dir in [-1.0, 1.0] {
                                    let mut cand = b;
                                    if dir < 0.0 {
                                        cand.min[axis] -= step;
                                    } else {
                                        cand.max[axis] += step;
                                    }
                                    if box_free(&cand, env, wall, &avoid_parts, 0.3, lo_y, hi_y) {
                                        b = cand;
                                        grew = true;
                                    }
                                }
                            }
                            if !grew {
                                break;
                            }
                        }
                        let sz = b.size();
                        let vol = sz.x * sz.y * sz.z;
                        if vol > best_vol {
                            best_vol = vol;
                            best_box = Some(b);
                        }
                    }
                }
            }

            if let Some(b) = best_box {
                let c = b.center();
                let s = b.size();
                QueryResponse {
                    ok: true,
                    query: "max_box".to_string(),
                    data: serde_json::json!({
                        "center": [round3(c.x), round3(c.y), round3(c.z)],
                        "size": [round3(s.x), round3(s.y), round3(s.z)],
                        "min": [round3(b.min[0]), round3(b.min[1]), round3(b.min[2])],
                        "max": [round3(b.max[0]), round3(b.max[1]), round3(b.max[2])],
                        "volume": round3(best_vol),
                    }),
                }
            } else {
                QueryResponse {
                    ok: false,
                    query: "max_box".to_string(),
                    data: serde_json::json!({ "error": "no free cavity found in requested band" }),
                }
            }
        }
        QueryRequest::SurfaceMount {
            point,
            dir,
            recess_depth,
        } => {
            // Sphere-trace from outside along -dir or from point along +dir to hit envelope surface (sdf == 0)
            let p0 = DVec3::from_array(*point);
            let d = DVec3::from_array(*dir).normalize_or_zero();
            let lo = -solved.envelope.width.max(solved.envelope.height) * 2.0;
            let hi = solved.envelope.width.max(solved.envelope.height) * 2.0;
            // March from p0 along +d until outside (sdf > 0), then bisect
            let mut t_in = 0.0;
            let mut t_out = 0.0;
            let mut found = false;
            for i in 0..200 {
                let t = lo + (hi - lo) * (i as f64 / 200.0);
                let sd = solved.envelope.sdf(p0 + d * t);
                if sd <= 0.0 {
                    t_in = t;
                } else if t > t_in {
                    t_out = t;
                    found = true;
                    break;
                }
            }
            let _ = (lo, hi);
            if !found {
                t_out = hi;
            }
            for _ in 0..40 {
                let mid = 0.5 * (t_in + t_out);
                if solved.envelope.sdf(p0 + d * mid) <= 0.0 {
                    t_in = mid;
                } else {
                    t_out = mid;
                }
            }
            let surf = p0 + d * (0.5 * (t_in + t_out));
            let n = solved.envelope.normal_at(surf);
            let mount = surf - n * (*recess_depth);
            QueryResponse {
                ok: true,
                query: "surface_mount".to_string(),
                data: serde_json::json!({
                    "surface_point": [round3(surf.x), round3(surf.y), round3(surf.z)],
                    "outward_normal": [round3(n.x), round3(n.y), round3(n.z)],
                    "recessed_mount_point": [round3(mount.x), round3(mount.y), round3(mount.z)],
                    "recess_depth": recess_depth,
                }),
            }
        }
        QueryRequest::JointSweep {
            joint_id,
            pivot_override,
            range_override,
            steps,
        } => {
            let Some(orig_j) = solved.joints.iter().find(|j| j.id == *joint_id) else {
                return QueryResponse {
                    ok: false,
                    query: "joint_sweep".to_string(),
                    data: serde_json::json!({ "error": format!("unknown joint {joint_id}") }),
                };
            };
            let mut j = orig_j.clone();
            if let Some(p) = pivot_override {
                j.pivot = *p;
            }
            if let Some(r) = range_override {
                j.range = *r;
            }
            let part_map: BTreeMap<String, usize> = solved
                .parts
                .iter()
                .enumerate()
                .map(|(i, p)| (p.id.clone(), i))
                .collect();
            let obs_ids: Vec<String> = if !j.obstacles.is_empty() {
                j.obstacles.clone()
            } else {
                solved
                    .parts
                    .iter()
                    .filter(|p| !j.part_ids.contains(&p.id))
                    .map(|p| p.id.clone())
                    .collect()
            };
            let n_steps = steps.unwrap_or(90).max(10);
            let mut analysis = analyze_sweep(
                &j,
                &obs_ids,
                &solved.parts,
                &part_map,
                n_steps,
                j.min_clearance,
            );
            let mut required = j.min_clearance;
            // Independent margins can apply to different obstacle sets. Rank
            // by signed margin and retain the earliest failure across all sets.
            for rule in solved.sweep_requirements.iter().filter(|r| r.joint == j.id) {
                if rule.min_gap == j.min_clearance && rule.obstacles == obs_ids {
                    continue;
                }
                let other = analyze_sweep(
                    &j,
                    &rule.obstacles,
                    &solved.parts,
                    &part_map,
                    n_steps,
                    rule.min_gap,
                );
                if other.gap - rule.min_gap < analysis.gap - required {
                    required = rule.min_gap;
                    analysis.gap = other.gap;
                    analysis.pair = other.pair;
                    analysis.state = other.state;
                }
                analysis.sampled |= other.sampled;
                if analysis.safe_until.is_some_and(|old| {
                    other
                        .safe_until
                        .is_none_or(|v| (v - j.range[0]).abs() < (old - j.range[0]).abs())
                }) {
                    analysis.safe_until = other.safe_until;
                    analysis.first_limit = other.first_limit;
                }
            }
            let (worst_dist, worst_val, worst_pair) = (analysis.gap, analysis.state, analysis.pair);
            let complete = !analysis.sampled
                && j.parent_joint.is_none()
                && j.driven_by.is_none()
                && !solved
                    .joints
                    .iter()
                    .any(|child| child.parent_joint.as_ref() == Some(&j.id));
            QueryResponse {
                ok: worst_dist >= required - 1e-6,
                query: "joint_sweep".to_string(),
                data: serde_json::json!({
                    "joint_id": j.id,
                    "pivot": j.pivot,
                    "range": j.range,
                    "min_clearance_required": required,
                    "margin": worst_dist-required,
                    "min_clearance_actual": round3(worst_dist),
                    "worst_state": round3(worst_val),
                    "worst_pair": worst_pair,
                    "max_safe_state": analysis.safe_until,
                    "first_limiting_pair": analysis.first_limit,
                    "coverage": if complete { "continuous_axis_boxes" } else { "sampled_or_coupled" },
                    "continuous": complete,
                }),
            }
        }
        QueryRequest::Summary => QueryResponse {
            ok: solved.passed,
            query: "summary".to_string(),
            data: serde_json::json!({
                "name": solved.name,
                "units": solved.units.label(),
                "envelope": {
                    "width": solved.envelope.width,
                    "height": solved.envelope.height,
                    "depth": solved.envelope.depth,
                    "wall_thickness": solved.envelope.wall_thickness,
                    "parting_y": solved.envelope.parting_y,
                },
                "part_count": solved.parts.len(),
                "joint_count": solved.joints.len(),
                "port_count": solved.ports.len(),
                "passed": solved.passed,
                "fail_count": solved.fail_count,
                "mass_balance": solved.mass_balance,
                "failing_constraints": solved.constraints.iter().filter(|c| !c.passed).collect::<Vec<_>>(),
            }),
        },
    }
}

fn point_free(
    p: DVec3,
    env: &SolvedEnvelope,
    wall: f64,
    avoid: &[&SolvedPart],
    pad: f64,
    lo_y: f64,
    hi_y: f64,
) -> bool {
    if p.y < lo_y || p.y > hi_y {
        return false;
    }
    if env.sdf(p) > -wall {
        return false;
    }
    for part in avoid {
        if part.sdf(p) < pad {
            return false;
        }
    }
    true
}

fn box_free(
    b: &Aabb,
    env: &SolvedEnvelope,
    wall: f64,
    avoid: &[&SolvedPart],
    pad: f64,
    lo_y: f64,
    hi_y: f64,
) -> bool {
    if b.min[1] < lo_y || b.max[1] > hi_y {
        return false;
    }
    // Check 8 corners + 6 face centers + center
    let c = b.center();
    let xs = [b.min[0], c.x, b.max[0]];
    let ys = [b.min[1], c.y, b.max[1]];
    let zs = [b.min[2], c.z, b.max[2]];
    for &x in &xs {
        for &y in &ys {
            for &z in &zs {
                if env.sdf(DVec3::new(x, y, z)) > -wall {
                    return false;
                }
            }
        }
    }
    let expanded = b.expanded_by(pad);
    for part in avoid {
        if expanded.overlaps(&part.aabb) {
            return false;
        }
    }
    true
}

/// Interactive "what-if" patch: temporarily overrides variables, re-solves, and reports exact constraint deltas.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TryPatchReport {
    pub overrides: BTreeMap<String, f64>,
    pub before_passed: bool,
    pub after_passed: bool,
    pub before_fail_count: usize,
    pub after_fail_count: usize,
    pub mass_margin_delta: f64,
    pub constraint_deltas: Vec<ConstraintDelta>,
    pub after_summary: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstraintDelta {
    pub summary: String,
    pub before_margin: f64,
    pub after_margin: f64,
    pub delta: f64,
    pub after_passed: bool,
}

pub fn try_var_overrides(
    spec: &BlueprintSpec,
    overrides: &BTreeMap<String, f64>,
) -> Result<(TryPatchReport, BlueprintSpec)> {
    let before = solve_blueprint(spec)?;
    let mut patched = spec.clone();
    for (k, &v) in overrides {
        patched.vars.insert(k.clone(), VarInput::Number(v));
    }
    let after = solve_blueprint(&patched)?;
    let mut deltas = Vec::new();
    for (bc, ac) in before.constraints.iter().zip(after.constraints.iter()) {
        if (ac.margin - bc.margin).abs() > 1e-4 || bc.passed != ac.passed {
            deltas.push(ConstraintDelta {
                summary: ac.summary.clone(),
                before_margin: bc.margin,
                after_margin: ac.margin,
                delta: round3(ac.margin - bc.margin),
                after_passed: ac.passed,
            });
        }
    }
    let report = TryPatchReport {
        overrides: overrides.clone(),
        before_passed: before.passed,
        after_passed: after.passed,
        before_fail_count: before.fail_count,
        after_fail_count: after.fail_count,
        mass_margin_delta: round3(
            after.mass_balance.worst_open_margin - before.mass_balance.worst_open_margin,
        ),
        constraint_deltas: deltas,
        after_summary: run_query(&after, &QueryRequest::Summary).data,
    };
    Ok((report, patched))
}

fn compute_spec_hash(spec: &BlueprintSpec) -> String {
    // Deterministic 64-bit FNV-1a hash over canonical JSON of spec
    let s = serde_json::to_string(spec).unwrap_or_default();
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
