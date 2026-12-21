//! Canonical Y-up, SI-metres Structural-Kinematic Rig IR (`bluedraft.rig.v1`) and forward kinematics.

use glam::{DMat4, DQuat, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub const RIG_PERFORM_SCHEMA: &str = "bluedraft.rig-perform.v1";
pub const AUTO_RIG_SCHEMA: &str = "bluedraft.auto-rig.v1";
pub const ORGANIC_RIG_SCHEMA: &str = "bluedraft.organic-rig.v1";
pub const ORGANIC_PERFORM_SCHEMA: &str = "bluedraft.organic-perform.v1";
pub const RIG_INFER_SCHEMA: &str = "bluedraft.rig-infer.v1";
pub const SURFACE_PINS_SCHEMA: &str = "bluedraft.surface-pins.v1";
pub const SURFACE_PINS_EVAL_SCHEMA: &str = "bluedraft.surface-pins-eval.v1";
pub const VIDEO_OBSERVE_SCHEMA: &str = "bluedraft.video-observe.v1";
pub const LOAD_EVAL_SCHEMA: &str = "bluedraft.load-eval.v1";

#[derive(Debug, Clone, Copy)]
pub struct LocalTrs {
    pub t: DVec3,
    pub r: DQuat,
    pub s: DVec3,
}

impl Default for LocalTrs {
    fn default() -> Self {
        Self {
            t: DVec3::ZERO,
            r: DQuat::IDENTITY,
            s: DVec3::ONE,
        }
    }
}

impl LocalTrs {
    pub fn to_mat4(self) -> DMat4 {
        DMat4::from_scale_rotation_translation(self.s, self.r.normalize(), self.t)
    }

    pub fn compose(self, child: Self) -> Self {
        let r = (self.r * child.r).normalize();
        let t = self.t + self.r * (self.s * child.t);
        let s = self.s * child.s;
        Self { t, r, s }
    }

    pub fn inverse_rigid(self) -> Self {
        let r_inv = self.r.conjugate().normalize();
        let s_inv = DVec3::new(
            if self.s.x.abs() > 1e-12 { 1.0 / self.s.x } else { 1.0 },
            if self.s.y.abs() > 1e-12 { 1.0 / self.s.y } else { 1.0 },
            if self.s.z.abs() > 1e-12 { 1.0 / self.s.z } else { 1.0 },
        );
        let t_inv = -(r_inv * self.t) * s_inv;
        Self {
            t: t_inv,
            r: r_inv,
            s: s_inv,
        }
    }

    pub fn transform_point(self, p: DVec3) -> DVec3 {
        self.t + self.r * (self.s * p)
    }

    pub fn inverse_transform_point(self, world_p: DVec3) -> DVec3 {
        let s_inv = DVec3::new(
            if self.s.x.abs() > 1e-12 { 1.0 / self.s.x } else { 1.0 },
            if self.s.y.abs() > 1e-12 { 1.0 / self.s.y } else { 1.0 },
            if self.s.z.abs() > 1e-12 { 1.0 / self.s.z } else { 1.0 },
        );
        (self.r.conjugate() * (world_p - self.t)) * s_inv
    }

    pub fn transform_dir(self, d: DVec3) -> DVec3 {
        self.r * d
    }
}

pub fn round_dp(v: f64, dp: i32) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let scale = 10f64.powi(dp);
    let r = (v * scale).round() / scale;
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

pub fn round_vec3(v: DVec3, dp: i32) -> [f64; 3] {
    [round_dp(v.x, dp), round_dp(v.y, dp), round_dp(v.z, dp)]
}

pub fn round_quat(q: DQuat, dp: i32) -> [f64; 4] {
    let qn = q.normalize();
    [
        round_dp(qn.x, dp),
        round_dp(qn.y, dp),
        round_dp(qn.z, dp),
        round_dp(qn.w, dp),
    ]
}

pub fn align_hemisphere(q: DQuat, prev: DQuat) -> DQuat {
    let qn = q.normalize();
    if qn.dot(prev) < 0.0 {
        -qn
    } else {
        qn
    }
}

pub fn quat_angle_deg(a: DQuat, b: DQuat) -> f64 {
    let d = a.normalize().dot(b.normalize()).abs().clamp(0.0, 1.0);
    2.0 * d.acos().to_degrees()
}

pub fn vec3_from_slice(a: &[f64; 3]) -> Result<DVec3, String> {
    if !a.iter().all(|v| v.is_finite()) {
        return Err("non-finite vec3 component".into());
    }
    Ok(DVec3::new(a[0], a[1], a[2]))
}

pub fn quat_from_slice(a: &[f64; 4]) -> Result<DQuat, String> {
    if !a.iter().all(|v| v.is_finite()) {
        return Err("non-finite quaternion component".into());
    }
    let q = DQuat::from_xyzw(a[0], a[1], a[2], a[3]);
    if q.length_squared() < 1e-12 {
        return Err("zero-length quaternion".into());
    }
    Ok(q.normalize())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JointKind {
    Fixed,
    Hinge,
    Slide,
    PopPivot,
    Spin,
    Screw,
    Oscillate,
    Bayonet,
    Ball,
    Free6dof,
}

impl Default for JointKind {
    fn default() -> Self {
        Self::Fixed
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeJointSpec {
    #[serde(default)]
    pub kind: JointKind,
    #[serde(default)]
    pub axis: Option<[f64; 3]>,
    #[serde(default)]
    pub range_deg: Option<[f64; 2]>,
    #[serde(default)]
    pub range_m: Option<[f64; 2]>,
    #[serde(default)]
    pub range: Option<[f64; 2]>,
    #[serde(default)]
    pub rest: Option<f64>,
    #[serde(default)]
    pub radius_m: Option<f64>,
    #[serde(default)]
    pub pitch_m_per_rev: Option<f64>,
    #[serde(default)]
    pub bayonet_slide_m: Option<f64>,
    #[serde(default)]
    pub swing_limit_deg: Option<f64>,
    #[serde(default)]
    pub twist_limit_deg: Option<[f64; 2]>,
    #[serde(default)]
    pub driver: Option<String>,
    #[serde(default)]
    pub ratio: Option<f64>,
    #[serde(default)]
    pub gate_node: Option<String>,
    #[serde(default)]
    pub gate_joint: Option<String>,
    #[serde(default)]
    pub gate_min: Option<f64>,
}

impl NodeJointSpec {
    pub fn axis_unit(&self) -> Option<DVec3> {
        let a = self.axis?;
        let v = DVec3::new(a[0], a[1], a[2]);
        if !v.is_finite() || v.length_squared() < 1e-12 {
            None
        } else {
            Some(v.normalize())
        }
    }

    pub fn angular_limits_rad(&self) -> Option<(f64, f64)> {
        let pair = self.range_deg.or_else(|| match self.kind {
            JointKind::Hinge
            | JointKind::PopPivot
            | JointKind::Spin
            | JointKind::Screw
            | JointKind::Oscillate
            | JointKind::Bayonet => self.range,
            _ => None,
        })?;
        if !pair[0].is_finite() || !pair[1].is_finite() {
            return None;
        }
        let lo = pair[0].min(pair[1]).to_radians();
        let hi = pair[0].max(pair[1]).to_radians();
        Some((lo, hi))
    }

    pub fn linear_limits_m(&self) -> Option<(f64, f64)> {
        let pair = self.range_m.or_else(|| match self.kind {
            JointKind::Slide => self.range,
            _ => None,
        })?;
        if !pair[0].is_finite() || !pair[1].is_finite() {
            return None;
        }
        Some((pair[0].min(pair[1]), pair[0].max(pair[1])))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MeshGeometryInput {
    #[serde(default)]
    pub vertices: Vec<[f64; 3]>,
    #[serde(default)]
    pub sample_points: Vec<[f64; 3]>,
    #[serde(default)]
    pub triangles: Vec<[usize; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigNodeInput {
    pub id: String,
    #[serde(default)]
    pub parent: Option<String>,
    #[serde(default = "default_zero3")]
    pub translation: [f64; 3],
    #[serde(default = "default_quat")]
    pub rotation: [f64; 4],
    #[serde(default = "default_one3")]
    pub scale: [f64; 3],
    #[serde(default)]
    pub mesh: Option<usize>,
    #[serde(default)]
    pub skin: Option<usize>,
    #[serde(default)]
    pub tail_local: Option<[f64; 3]>,
    #[serde(default)]
    pub bounds_min: Option<[f64; 3]>,
    #[serde(default)]
    pub bounds_max: Option<[f64; 3]>,
    #[serde(default)]
    pub vertices: Vec<[f64; 3]>,
    #[serde(default)]
    pub sample_points: Vec<[f64; 3]>,
    #[serde(default)]
    pub triangles: Vec<[usize; 3]>,
    #[serde(default)]
    pub mass_kg: Option<f64>,
    #[serde(default)]
    pub joint: Option<NodeJointSpec>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

fn default_zero3() -> [f64; 3] {
    [0.0, 0.0, 0.0]
}
fn default_quat() -> [f64; 4] {
    [0.0, 0.0, 0.0, 1.0]
}
fn default_one3() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstraintEdge {
    pub kind: String, // "gear" | "interlock" | "contact" | "anchor" | "breakable_bond" | "connect" | "weld"
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub driver: Option<String>,
    #[serde(default)]
    pub driven: Option<String>,
    #[serde(default)]
    pub ratio: Option<f64>,
    #[serde(default)]
    pub gate_node: Option<String>,
    #[serde(default)]
    pub gate_min: Option<f64>,
    #[serde(default)]
    pub dependent_node: Option<String>,
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default)]
    pub surface_y: Option<f64>,
    #[serde(default)]
    pub intended_contact: Option<bool>,
    #[serde(default)]
    pub a: Option<String>,
    #[serde(default)]
    pub b: Option<String>,
    #[serde(default)]
    pub strength_n: Option<f64>,
    #[serde(default)]
    pub torque_nm: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RigInput {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub facing: Option<[f64; 3]>,
    #[serde(default)]
    pub ground_y: Option<f64>,
    pub nodes: Vec<RigNodeInput>,
    #[serde(default)]
    pub meshes: Vec<MeshGeometryInput>,
    #[serde(default)]
    pub constraints: Vec<ConstraintEdge>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeatInput {
    #[serde(default)]
    pub id: Option<String>,
    pub kind: String,
    pub start_s: f64,
    pub end_s: f64,
    #[serde(default)]
    pub target: Option<[f64; 3]>,
    #[serde(default)]
    pub distance_m: Option<f64>,
    #[serde(default)]
    pub heading_deg: Option<f64>,
    #[serde(default)]
    pub joint_targets: BTreeMap<String, f64>,
    #[serde(default)]
    pub intensity: Option<f64>,
    #[serde(default)]
    pub ease: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LockInput {
    pub kind: String, // "local_pose" | "world_contact" | "time_interval"
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default)]
    pub nodes: Vec<String>,
    #[serde(default)]
    pub start_s: Option<f64>,
    #[serde(default)]
    pub end_s: Option<f64>,
    #[serde(default)]
    pub target_world: Option<[f64; 3]>,
    #[serde(default)]
    pub tolerance_m: Option<f64>,
    #[serde(default)]
    pub tolerance_deg: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearancePairInput {
    pub a: String,
    pub b: String,
    #[serde(default = "default_clearance")]
    pub min_gap_m: f64,
    #[serde(default)]
    pub intended_contact: bool,
}

fn default_clearance() -> f64 {
    0.002
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParentKeyInput {
    pub time_s: f64,
    #[serde(default = "default_zero3")]
    pub translation: [f64; 3],
    #[serde(default = "default_quat")]
    pub rotation: [f64; 4],
    #[serde(default = "default_one3")]
    pub scale: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackOutput {
    pub node: String,
    pub path: String, // "translation" | "rotation" | "scale"
    pub times: Vec<f64>,
    pub values: Vec<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviousTakeInput {
    #[serde(default)]
    pub tracks: Vec<TrackOutput>,
}

/// Validated, topologically sorted internal rig representation.
#[derive(Debug, Clone)]
pub struct CompiledRig {
    pub id: String,
    pub facing: DVec3,
    pub right: DVec3,
    pub ground_y: f64,
    pub rig_height: f64,
    pub nodes: Vec<RigNodeInput>,
    pub meshes: Vec<MeshGeometryInput>,
    pub index_by_id: HashMap<String, usize>,
    pub parent_idx: Vec<Option<usize>>,
    pub children: Vec<Vec<usize>>,
    pub topo_order: Vec<usize>,
    pub rest_local: Vec<LocalTrs>,
    pub rest_world: Vec<LocalTrs>,
    pub constraints: Vec<ConstraintEdge>,
}

impl CompiledRig {
    pub fn compile(input: &RigInput) -> Result<Self, String> {
        if input.nodes.is_empty() || input.nodes.len() > 2048 {
            return Err("rig.nodes must contain between 1 and 2048 nodes".into());
        }
        let mut index_by_id = HashMap::with_capacity(input.nodes.len());
        for (i, n) in input.nodes.iter().enumerate() {
            if n.id.trim().is_empty() || n.id.len() > 128 {
                return Err(format!("invalid node id at index {i}"));
            }
            if index_by_id.insert(n.id.clone(), i).is_some() {
                return Err(format!("duplicate node id '{}'", n.id));
            }
        }
        let n = input.nodes.len();
        let mut parent_idx = vec![None; n];
        let mut children = vec![Vec::new(); n];
        for (i, node) in input.nodes.iter().enumerate() {
            if let Some(pid) = node.parent.as_deref() {
                if !pid.is_empty() {
                    let &pi = index_by_id
                        .get(pid)
                        .ok_or_else(|| format!("node '{}' references unknown parent '{}'", node.id, pid))?;
                    if pi == i {
                        return Err(format!("node '{}' cannot be its own parent", node.id));
                    }
                    parent_idx[i] = Some(pi);
                    children[pi].push(i);
                }
            }
        }

        // Topological sort + strict cycle detection
        let mut state = vec![0u8; n]; // 0=unvisited, 1=visiting, 2=done
        let mut topo_order = Vec::with_capacity(n);
        fn dfs(
            u: usize,
            parent_idx: &[Option<usize>],
            state: &mut [u8],
            topo: &mut Vec<usize>,
        ) -> Result<(), String> {
            match state[u] {
                2 => return Ok(()),
                1 => return Err("rig hierarchy contains a parent cycle".into()),
                _ => {}
            }
            state[u] = 1;
            if let Some(p) = parent_idx[u] {
                dfs(p, parent_idx, state, topo)?;
            }
            state[u] = 2;
            topo.push(u);
            Ok(())
        }
        for i in 0..n {
            dfs(i, &parent_idx, &mut state, &mut topo_order)?;
        }

        let mut rest_local = Vec::with_capacity(n);
        for node in &input.nodes {
            let t = vec3_from_slice(&node.translation)?;
            let r = quat_from_slice(&node.rotation)?;
            let s = vec3_from_slice(&node.scale)?;
            if s.x.abs() < 1e-9 || s.y.abs() < 1e-9 || s.z.abs() < 1e-9 {
                return Err(format!("node '{}' has degenerate zero scale", node.id));
            }
            rest_local.push(LocalTrs { t, r, s });
        }

        let mut rest_world = vec![LocalTrs::default(); n];
        for &i in &topo_order {
            rest_world[i] = match parent_idx[i] {
                Some(p) => rest_world[p].compose(rest_local[i]),
                None => rest_local[i],
            };
        }

        // Facing vector (horizontalized in XZ plane, default glTF +Z)
        let facing_raw = match input.facing {
            Some(f) => {
                let v = vec3_from_slice(&f)?;
                let h = DVec3::new(v.x, 0.0, v.z);
                if h.length_squared() < 1e-9 {
                    return Err("rig.facing must have a non-zero horizontal XZ projection".into());
                }
                h.normalize()
            }
            None => DVec3::Z,
        };
        // Right-handed +Y up: right = up x facing? Wait: in glTF (+X right, +Y up, +Z forward):
        // facing = +Z, up = +Y -> facing x up = +Z x +Y = -X; up x facing = +Y x +Z = +X!
        // Let's verify: cross(Y, Z) = (1, 0, 0) = +X (character's left in glTF, viewer's right).
        // Consistent orthogonal horizontal basis: side = Y.cross(facing) (+X when facing=+Z).
        let right = DVec3::Y.cross(facing_raw).normalize();

        // Compute world Y span & ground_y
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..n {
            let p = rest_world[i].t;
            min_y = min_y.min(p.y);
            max_y = max_y.max(p.y);
            if let Some(tl) = input.nodes[i].tail_local {
                if let Ok(tv) = vec3_from_slice(&tl) {
                    let tip = rest_world[i].transform_point(tv);
                    min_y = min_y.min(tip.y);
                    max_y = max_y.max(tip.y);
                }
            }
            if let (Some(bmin), Some(bmax)) = (input.nodes[i].bounds_min, input.nodes[i].bounds_max) {
                if let (Ok(lo), Ok(hi)) = (vec3_from_slice(&bmin), vec3_from_slice(&bmax)) {
                    for &cx in &[lo.x, hi.x] {
                        for &cy in &[lo.y, hi.y] {
                            for &cz in &[lo.z, hi.z] {
                                let wy = rest_world[i].transform_point(DVec3::new(cx, cy, cz)).y;
                                min_y = min_y.min(wy);
                                max_y = max_y.max(wy);
                            }
                        }
                    }
                }
            } else {
                let pts = if !input.nodes[i].vertices.is_empty() {
                    &input.nodes[i].vertices[..]
                } else if !input.nodes[i].sample_points.is_empty() {
                    &input.nodes[i].sample_points[..]
                } else if let Some(mi) = input.nodes[i].mesh {
                    if mi < input.meshes.len() {
                        if !input.meshes[mi].vertices.is_empty() {
                            &input.meshes[mi].vertices[..]
                        } else {
                            &input.meshes[mi].sample_points[..]
                        }
                    } else {
                        &[]
                    }
                } else {
                    &[]
                };
                for pt in pts {
                    if let Ok(pv) = vec3_from_slice(pt) {
                        let wy = rest_world[i].transform_point(pv).y;
                        min_y = min_y.min(wy);
                        max_y = max_y.max(wy);
                    }
                }
            }
            if let Some(rad) = input.nodes[i].joint.as_ref().and_then(|j| j.radius_m) {
                if rad.is_finite() && rad > 0.0 {
                    let s_max = rest_world[i].s.abs().max_element().max(1e-4);
                    min_y = min_y.min(p.y - rad * s_max);
                }
            }
        }
        let ground_y = input
            .ground_y
            .filter(|v| v.is_finite())
            .unwrap_or_else(|| if min_y.is_finite() { min_y } else { 0.0 });
        let rig_height = (max_y - ground_y).max(0.1);

        // Validate constraint references cleanly
        let mut ids_set = BTreeSet::new();
        for n_in in &input.nodes {
            ids_set.insert(n_in.id.as_str());
        }
        for c in &input.constraints {
            for opt in [&c.driver, &c.driven, &c.gate_node, &c.dependent_node, &c.node, &c.a, &c.b] {
                if let Some(id) = opt.as_deref() {
                    if !ids_set.contains(id) {
                        return Err(format!("constraint '{}' references unknown node '{id}'", c.kind));
                    }
                }
            }
        }

        Ok(Self {
            id: input.id.clone().unwrap_or_else(|| "rig".to_string()),
            facing: facing_raw,
            right,
            ground_y,
            rig_height,
            nodes: input.nodes.clone(),
            meshes: input.meshes.clone(),
            index_by_id,
            parent_idx,
            children,
            topo_order,
            rest_local,
            rest_world,
            constraints: input.constraints.clone(),
        })
    }

    /// Forward kinematics from local transforms + optional world parent transform.
    pub fn fk_world(&self, locals: &[LocalTrs], parent_world: LocalTrs) -> Vec<LocalTrs> {
        let mut world = vec![LocalTrs::default(); self.nodes.len()];
        for &i in &self.topo_order {
            world[i] = match self.parent_idx[i] {
                Some(p) => world[p].compose(locals[i]),
                None => parent_world.compose(locals[i]),
            };
        }
        world
    }

    pub fn node_tip_world(&self, i: usize, world: &[LocalTrs]) -> DVec3 {
        if let Some(tl) = self.nodes[i].tail_local {
            if let Ok(tv) = vec3_from_slice(&tl) {
                return world[i].transform_point(tv);
            }
        }
        world[i].t
    }

    /// Mesh-local representative surface points / vertices for node `i` (node-inline or shared `rig.meshes[mesh]`).
    pub fn node_local_points(&self, i: usize) -> &[[f64; 3]] {
        if !self.nodes[i].vertices.is_empty() {
            return &self.nodes[i].vertices;
        }
        if !self.nodes[i].sample_points.is_empty() {
            return &self.nodes[i].sample_points;
        }
        if let Some(mi) = self.nodes[i].mesh {
            if mi < self.meshes.len() {
                if !self.meshes[mi].vertices.is_empty() {
                    return &self.meshes[mi].vertices;
                }
                if !self.meshes[mi].sample_points.is_empty() {
                    return &self.meshes[mi].sample_points;
                }
            }
        }
        &[]
    }

    /// Exact local AABB `(min, max)` derived from declared `bounds_min`/`bounds_max` or local points.
    pub fn node_local_bounds(&self, i: usize) -> Option<(DVec3, DVec3)> {
        if let (Some(bmin), Some(bmax)) = (self.nodes[i].bounds_min, self.nodes[i].bounds_max) {
            if let (Ok(lo), Ok(hi)) = (vec3_from_slice(&bmin), vec3_from_slice(&bmax)) {
                return Some((lo.min(hi), lo.max(hi)));
            }
        }
        let pts = self.node_local_points(i);
        if pts.is_empty() {
            return None;
        }
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for p in pts {
            if let Ok(v) = vec3_from_slice(p) {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        if lo.is_finite() && hi.is_finite() {
            Some((lo, hi))
        } else {
            None
        }
    }

    /// Exact world-space AABB `(min, max)` transformed across all 8 local AABB corners (handles arbitrary rotation & scale).
    pub fn node_world_aabb(&self, i: usize) -> Option<(DVec3, DVec3)> {
        let (lo, hi) = self.node_local_bounds(i)?;
        let mut w_min = DVec3::splat(f64::INFINITY);
        let mut w_max = DVec3::splat(f64::NEG_INFINITY);
        for &cx in &[lo.x, hi.x] {
            for &cy in &[lo.y, hi.y] {
                for &cz in &[lo.z, hi.z] {
                    let wp = self.rest_world[i].transform_point(DVec3::new(cx, cy, cz));
                    w_min = w_min.min(wp);
                    w_max = w_max.max(wp);
                }
            }
        }
        Some((w_min, w_max))
    }

    pub fn node_bounds_radius_m(&self, i: usize) -> f64 {
        if let Some(r) = self.nodes[i].joint.as_ref().and_then(|j| j.radius_m) {
            if r.is_finite() && r > 0.0 {
                return r;
            }
        }
        if let (Some(bmin), Some(bmax)) = (self.nodes[i].bounds_min, self.nodes[i].bounds_max) {
            let ext = DVec3::new(
                (bmax[0] - bmin[0]).abs(),
                (bmax[1] - bmin[1]).abs(),
                (bmax[2] - bmin[2]).abs(),
            );
            return 0.5 * ext.length().max(0.01);
        }
        if let Some(tl) = self.nodes[i].tail_local {
            let l = DVec3::new(tl[0], tl[1], tl[2]).length();
            if l > 1e-4 {
                return 0.25 * l;
            }
        }
        0.04
    }
}

pub fn sample_parent_motion(keys: &[ParentKeyInput], t: f64) -> LocalTrs {
    if keys.is_empty() {
        return LocalTrs::default();
    }
    if keys.len() == 1 || t <= keys[0].time_s {
        return LocalTrs {
            t: DVec3::from_array(keys[0].translation),
            r: DQuat::from_xyzw(
                keys[0].rotation[0],
                keys[0].rotation[1],
                keys[0].rotation[2],
                keys[0].rotation[3],
            )
            .normalize(),
            s: DVec3::from_array(keys[0].scale),
        };
    }
    let last = keys.last().unwrap();
    if t >= last.time_s {
        return LocalTrs {
            t: DVec3::from_array(last.translation),
            r: DQuat::from_xyzw(
                last.rotation[0],
                last.rotation[1],
                last.rotation[2],
                last.rotation[3],
            )
            .normalize(),
            s: DVec3::from_array(last.scale),
        };
    }
    for w in keys.windows(2) {
        if t >= w[0].time_s && t <= w[1].time_s {
            let dt = (w[1].time_s - w[0].time_s).max(1e-9);
            let u = ((t - w[0].time_s) / dt).clamp(0.0, 1.0);
            let t0 = DVec3::from_array(w[0].translation);
            let t1 = DVec3::from_array(w[1].translation);
            let r0 = DQuat::from_xyzw(
                w[0].rotation[0],
                w[0].rotation[1],
                w[0].rotation[2],
                w[0].rotation[3],
            )
            .normalize();
            let mut r1 = DQuat::from_xyzw(
                w[1].rotation[0],
                w[1].rotation[1],
                w[1].rotation[2],
                w[1].rotation[3],
            )
            .normalize();
            if r0.dot(r1) < 0.0 {
                r1 = -r1;
            }
            let s0 = DVec3::from_array(w[0].scale);
            let s1 = DVec3::from_array(w[1].scale);
            return LocalTrs {
                t: t0.lerp(t1, u),
                r: r0.slerp(r1, u).normalize(),
                s: s0.lerp(s1, u),
            };
        }
    }
    LocalTrs::default()
}

pub fn json_opt_str(v: &Value, key: &str) -> Option<String> {
    v.get(key)
        .and_then(|x| x.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}
