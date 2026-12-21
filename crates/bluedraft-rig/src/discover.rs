//! Topology- and geometry-driven capability discovery for `bluedraft-rig`.
//! Zero asset-specific logic and zero English bone-name regexes: discovers wheels,
//! arbitrary N-leg support chains (including asymmetric & oblique-axis rigs), gaze chains,
//! passive secondary chains, and mechanical joints/interlocks directly from the rig graph.

use crate::types::{CompiledRig, JointKind};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WheelCap {
    pub node: String,
    pub node_idx: usize,
    pub axis_local: [f64; 3],
    pub radius_m: f64,
    pub lateral_offset_m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupportChainCap {
    pub id: String,
    pub nodes: Vec<String>,
    pub node_indices: Vec<usize>,
    pub tip_node: String,
    pub tip_idx: usize,
    pub rest_foot_local_to_root: [f64; 3],
    pub reach_m: f64,
    pub lateral_offset_m: f64,
    pub longitudinal_offset_m: f64,
    pub phase_offset: f64,
    pub duty_factor: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GazeChainCap {
    pub id: String,
    pub nodes: Vec<String>,
    pub node_indices: Vec<usize>,
    pub forward_local: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecondaryChainCap {
    pub id: String,
    pub nodes: Vec<String>,
    pub node_indices: Vec<usize>,
    pub stiffness: f64,
    pub damping_ratio: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MechanismCap {
    pub node: String,
    pub node_idx: usize,
    pub kind: JointKind,
    pub axis_local: [f64; 3],
    pub range: [f64; 2],
    pub rest: f64,
    pub driver: Option<String>,
    pub ratio: f64,
    pub gate_node: Option<String>,
    pub gate_min: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ControllableBinding {
    pub node: String,
    pub control_kind: String,
    pub paths: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub axis_local: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limits: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub radius_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chain_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DiscoveredCapabilities {
    pub root_idx: usize,
    pub root_node: String,
    pub locomotion_mode: String, // "legged" | "wheeled" | "hybrid" | "mechanism_only" | "stationary"
    pub support_chains: Vec<SupportChainCap>,
    pub wheels: Vec<WheelCap>,
    pub gaze_chains: Vec<GazeChainCap>,
    pub secondary_chains: Vec<SecondaryChainCap>,
    pub mechanisms: Vec<MechanismCap>,
    pub controllable_bindings: Vec<ControllableBinding>,
}

impl DiscoveredCapabilities {
    pub fn to_json(&self) -> Value {
        json!({
            "root_node": self.root_node,
            "locomotion_mode": self.locomotion_mode,
            "support_chains": self.support_chains.iter().map(|c| json!({
                "id": c.id,
                "nodes": c.nodes,
                "tip_node": c.tip_node,
                "reach_m": (c.reach_m * 10000.0).round() / 10000.0,
                "phase_offset": (c.phase_offset * 1000.0).round() / 1000.0,
                "duty_factor": (c.duty_factor * 1000.0).round() / 1000.0,
            })).collect::<Vec<_>>(),
            "wheels": self.wheels.iter().map(|w| json!({
                "node": w.node,
                "axis": w.axis_local,
                "radius_m": (w.radius_m * 10000.0).round() / 10000.0,
            })).collect::<Vec<_>>(),
            "gaze_chains": self.gaze_chains.iter().map(|g| json!({
                "id": g.id,
                "nodes": g.nodes,
                "forward_local": g.forward_local,
            })).collect::<Vec<_>>(),
            "secondary_chains": self.secondary_chains.iter().map(|s| json!({
                "id": s.id,
                "nodes": s.nodes,
            })).collect::<Vec<_>>(),
            "mechanisms": self.mechanisms.iter().map(|m| json!({
                "node": m.node,
                "kind": m.kind,
                "axis": m.axis_local,
                "range": m.range,
                "rest": m.rest,
                "driver": m.driver,
                "ratio": m.ratio,
                "gate_node": m.gate_node,
                "gate_min": m.gate_min,
            })).collect::<Vec<_>>(),
            "controllable_bindings": self.controllable_bindings,
        })
    }
}

fn subtree_size(u: usize, children: &[Vec<usize>]) -> usize {
    1 + children[u].iter().map(|&c| subtree_size(c, children)).sum::<usize>()
}

fn chain_reach(rig: &CompiledRig, indices: &[usize]) -> f64 {
    if indices.is_empty() {
        return 0.0;
    }
    let mut total = 0.0;
    for w in indices.windows(2) {
        total += (rig.rest_world[w[1]].t - rig.rest_world[w[0]].t).length();
    }
    let last = *indices.last().unwrap();
    let tip = rig.node_tip_world(last, &rig.rest_world);
    total += (tip - rig.rest_world[last].t).length();
    total.max((tip - rig.rest_world[indices[0]].t).length())
}

/// Discover capabilities purely from topology, rest poses, joint declarations, and optional caller overrides.
pub fn discover_capabilities(
    rig: &CompiledRig,
    cap_override: Option<&Value>,
    targeted_joints: &BTreeSet<String>,
) -> DiscoveredCapabilities {
    let n = rig.nodes.len();
    // 1. Primary root node (largest non-skin subtree among parentless nodes)
    let roots: Vec<usize> = (0..n).filter(|&i| rig.parent_idx[i].is_none()).collect();
    let root_idx = roots
        .iter()
        .copied()
        .max_by_key(|&r| {
            let non_skin_bonus = if rig.nodes[r].skin.is_none() { 10_000 } else { 0 };
            non_skin_bonus + subtree_size(r, &rig.children)
        })
        .unwrap_or(0);
    let root_pos = rig.rest_world[root_idx].t;

    let mut claimed: BTreeSet<usize> = BTreeSet::new();
    let mut wheels = Vec::new();
    let mut support_chains = Vec::new();
    let mut gaze_chains = Vec::new();
    let mut secondary_chains = Vec::new();
    let mut mechanisms = Vec::new();

    // Index constraint edges targeting specific nodes
    let mut gear_by_driven: BTreeMap<usize, (String, f64)> = BTreeMap::new();
    let mut gate_by_dep: BTreeMap<usize, (String, f64)> = BTreeMap::new();
    let mut contact_nodes: BTreeSet<usize> = BTreeSet::new();
    for c in &rig.constraints {
        match c.kind.as_str() {
            "gear" => {
                if let (Some(drv), Some(drvn)) = (c.driver.as_deref(), c.driven.as_deref()) {
                    if let Some(&di) = rig.index_by_id.get(drvn) {
                        gear_by_driven.insert(di, (drv.to_string(), c.ratio.unwrap_or(1.0)));
                    }
                }
            }
            "interlock" => {
                if let (Some(gate), Some(dep)) = (c.gate_node.as_deref(), c.dependent_node.as_deref()) {
                    if let Some(&di) = rig.index_by_id.get(dep) {
                        gate_by_dep.insert(di, (gate.to_string(), c.gate_min.unwrap_or(0.0)));
                    }
                }
            }
            "contact" => {
                if let Some(nid) = c.node.as_deref() {
                    if let Some(&ni) = rig.index_by_id.get(nid) {
                        contact_nodes.insert(ni);
                    }
                }
            }
            _ => {}
        }
    }

    // 2. Caller-declared wheel overrides first, then automatic horizontal-spin ground wheels
    if let Some(arr) = cap_override.and_then(|v| v.get("wheels")).and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(nid) = item.get("node").and_then(|v| v.as_str()) {
                if let Some(&idx) = rig.index_by_id.get(nid) {
                    let axis = item
                        .get("axis")
                        .and_then(|v| serde_json::from_value::<[f64; 3]>(v.clone()).ok())
                        .or_else(|| rig.nodes[idx].joint.as_ref().and_then(|j| j.axis))
                        .unwrap_or([1.0, 0.0, 0.0]);
                    let a = DVec3::from_array(axis).normalize_or_zero();
                    let axis_u = if a.length_squared() > 0.5 { a.to_array() } else { [1.0, 0.0, 0.0] };
                    let radius = item
                        .get("radius_m")
                        .and_then(|v| v.as_f64())
                        .or_else(|| rig.nodes[idx].joint.as_ref().and_then(|j| j.radius_m))
                        .unwrap_or_else(|| (rig.rest_world[idx].t.y - rig.ground_y).max(0.05));
                    let lat = (rig.rest_world[idx].t - root_pos).dot(rig.right);
                    wheels.push(WheelCap {
                        node: nid.to_string(),
                        node_idx: idx,
                        axis_local: axis_u,
                        radius_m: radius.max(0.01),
                        lateral_offset_m: lat,
                    });
                    claimed.insert(idx);
                }
            }
        }
    }
    if wheels.is_empty() {
        for i in 0..n {
            if i == root_idx || claimed.contains(&i) || rig.nodes[i].skin.is_some() {
                continue;
            }
            let Some(ref j) = rig.nodes[i].joint else { continue };
            if j.kind != JointKind::Spin {
                continue;
            }
            let axis_l = j.axis_unit().unwrap_or(DVec3::X);
            let parent_q = rig.parent_idx[i].map(|p| rig.rest_world[p].r).unwrap_or(glam::DQuat::IDENTITY);
            let axis_w = (parent_q * axis_l).normalize_or_zero();
            let rad = j
                .radius_m
                .filter(|r| r.is_finite() && *r > 0.005)
                .unwrap_or_else(|| rig.node_bounds_radius_m(i));
            let bottom_y = rig.rest_world[i].t.y - rad;
            let is_horizontal_axle = axis_w.y.abs() < 0.45 && axis_w.dot(rig.facing).abs() < 0.7;
            let near_ground = (bottom_y - rig.ground_y).abs() <= (0.12_f64).max(0.18 * rig.rig_height);
            if is_horizontal_axle && (near_ground || j.radius_m.is_some()) {
                let lat = (rig.rest_world[i].t - root_pos).dot(rig.right);
                wheels.push(WheelCap {
                    node: rig.nodes[i].id.clone(),
                    node_idx: i,
                    axis_local: axis_l.to_array(),
                    radius_m: rad.max(0.01),
                    lateral_offset_m: lat,
                });
                claimed.insert(i);
            }
        }
    }

    // 3. Explicit caller-declared gaze chains
    if let Some(arr) = cap_override.and_then(|v| v.get("gaze_chains")).and_then(|v| v.as_array()) {
        for (gi, item) in arr.iter().enumerate() {
            let nodes: Vec<String> = item
                .get("nodes")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                .unwrap_or_default();
            let indices: Vec<usize> = nodes
                .iter()
                .filter_map(|nid| rig.index_by_id.get(nid).copied())
                .collect();
            if indices.is_empty() {
                continue;
            }
            let fwd = item
                .get("forward_local")
                .and_then(|v| serde_json::from_value::<[f64; 3]>(v.clone()).ok())
                .unwrap_or([0.0, 0.0, 1.0]);
            for &idx in &indices {
                claimed.insert(idx);
            }
            gaze_chains.push(GazeChainCap {
                id: item
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| format!("gaze_{gi}")),
                nodes,
                node_indices: indices,
                forward_local: fwd,
            });
        }
    }
    // Also admit nodes explicitly tagged role == "gaze"
    if gaze_chains.is_empty() {
        for i in 0..n {
            if claimed.contains(&i) {
                continue;
            }
            let is_gaze = rig.nodes[i].role.as_deref() == Some("gaze")
                || rig.nodes[i].tags.iter().any(|t| t == "gaze");
            if is_gaze {
                claimed.insert(i);
                gaze_chains.push(GazeChainCap {
                    id: format!("gaze_{}", rig.nodes[i].id),
                    nodes: vec![rig.nodes[i].id.clone()],
                    node_indices: vec![i],
                    forward_local: rig.facing.to_array(),
                });
            }
        }
    }

    // 4. Caller-declared support chains first
    if let Some(arr) = cap_override
        .and_then(|v| v.get("support_chains"))
        .and_then(|v| v.as_array())
    {
        for (ci, item) in arr.iter().enumerate() {
            let nodes: Vec<String> = item
                .get("nodes")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                .unwrap_or_default();
            let indices: Vec<usize> = nodes
                .iter()
                .filter_map(|nid| rig.index_by_id.get(nid).copied())
                .collect();
            if indices.is_empty() {
                continue;
            }
            let tip_idx = *indices.last().unwrap();
            let tip_w = rig.node_tip_world(tip_idx, &rig.rest_world);
            let foot_local = rig.rest_world[root_idx].inverse_transform_point(tip_w);
            let off = tip_w - root_pos;
            for &idx in &indices {
                claimed.insert(idx);
            }
            support_chains.push(SupportChainCap {
                id: item
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| format!("support_{ci}")),
                nodes,
                node_indices: indices.clone(),
                tip_node: rig.nodes[tip_idx].id.clone(),
                tip_idx,
                rest_foot_local_to_root: foot_local.to_array(),
                reach_m: chain_reach(rig, &indices),
                lateral_offset_m: off.dot(rig.right),
                longitudinal_offset_m: off.dot(rig.facing),
                phase_offset: item.get("phase_offset").and_then(|v| v.as_f64()).unwrap_or(0.0),
                duty_factor: item.get("duty_factor").and_then(|v| v.as_f64()).unwrap_or(0.58),
            });
        }
    }

    // 5. Identify trunk/hub nodes purely from graph branching so legs/limbs cleanly terminate below hubs.
    let mut is_hub = vec![false; n];
    is_hub[root_idx] = true;
    for i in 0..n {
        if rig.children[i].len() >= 2 {
            // Mark branch hub and its ancestors up to root as trunk/hub
            let mut cur = Some(i);
            while let Some(u) = cur {
                is_hub[u] = true;
                cur = rig.parent_idx[u];
            }
        }
    }

    // 6. Automatic topology-based support-chain discovery (if no caller override and not wheeled-only)
    if support_chains.is_empty() && wheels.is_empty() {
        let ground_tol = (0.09_f64).max(0.20 * rig.rig_height);
        let mut leaves: Vec<usize> = (0..n)
            .filter(|&i| {
                i != root_idx
                    && rig.children[i].is_empty()
                    && !claimed.contains(&i)
                    && rig.nodes[i].skin.is_none()
            })
            .collect();
        leaves.sort();
        for leaf in leaves {
            // Skip explicit mechanisms targeted by beat joint_targets or slides/screws/bayonets
            if targeted_joints.contains(&rig.nodes[leaf].id) {
                continue;
            }
            let tip_w = rig.node_tip_world(leaf, &rig.rest_world);
            let near_ground = (tip_w.y - rig.ground_y).abs() <= ground_tol || contact_nodes.contains(&leaf);
            if !near_ground {
                continue;
            }
            // Walk upward until a hub node is reached
            let mut rev_chain = Vec::new();
            let mut cur = Some(leaf);
            while let Some(u) = cur {
                if is_hub[u] || claimed.contains(&u) {
                    break;
                }
                // Stop if a node is explicitly fixed or a pure slide mechanism
                if let Some(ref j) = rig.nodes[u].joint {
                    if matches!(j.kind, JointKind::Fixed | JointKind::Screw | JointKind::Bayonet) {
                        break;
                    }
                }
                rev_chain.push(u);
                cur = rig.parent_idx[u];
            }
            rev_chain.reverse();
            // A real articulated support chain needs >= 2 links OR 1 link with tail_local & revolute/ball DOF
            let has_articulation = rev_chain.len() >= 2
                || (rev_chain.len() == 1
                    && rig.nodes[rev_chain[0]].tail_local.is_some()
                    && rig.nodes[rev_chain[0]]
                        .joint
                        .as_ref()
                        .map(|j| matches!(j.kind, JointKind::Hinge | JointKind::Ball))
                        .unwrap_or(true));
            if !has_articulation {
                continue;
            }
            let reach = chain_reach(rig, &rev_chain);
            if reach < 0.04 {
                continue;
            }
            let foot_local = rig.rest_world[root_idx].inverse_transform_point(tip_w);
            let off = tip_w - root_pos;
            for &idx in &rev_chain {
                claimed.insert(idx);
            }
            let nodes: Vec<String> = rev_chain.iter().map(|&idx| rig.nodes[idx].id.clone()).collect();
            support_chains.push(SupportChainCap {
                id: format!("support_{}", support_chains.len()),
                nodes,
                node_indices: rev_chain,
                tip_node: rig.nodes[leaf].id.clone(),
                tip_idx: leaf,
                rest_foot_local_to_root: foot_local.to_array(),
                reach_m: reach,
                lateral_offset_m: off.dot(rig.right),
                longitudinal_offset_m: off.dot(rig.facing),
                phase_offset: 0.0,
                duty_factor: 0.58,
            });
        }
    }

    // Assign morphology-agnostic gait phases purely from geometric side (left/right) & longitudinal rank!
    if !support_chains.is_empty()
        && cap_override
            .and_then(|v| v.get("support_chains"))
            .is_none()
    {
        assign_geometric_gait_phases(&mut support_chains);
    }

    // 7. Mechanisms (any articulated joint node not claimed by wheels or support chains)
    for i in 0..n {
        if claimed.contains(&i) {
            continue;
        }
        let Some(ref j) = rig.nodes[i].joint else { continue };
        if j.kind == JointKind::Fixed {
            continue;
        }
        let has_explicit_spec = j.range_deg.is_some()
            || j.range_m.is_some()
            || j.range.is_some()
            || j.driver.is_some()
            || j.gate_node.is_some()
            || j.gate_joint.is_some()
            || gear_by_driven.contains_key(&i)
            || gate_by_dep.contains_key(&i)
            || targeted_joints.contains(&rig.nodes[i].id)
            || matches!(
                j.kind,
                JointKind::Slide | JointKind::Screw | JointKind::Bayonet | JointKind::PopPivot
            );
        if !has_explicit_spec {
            continue;
        }
        let axis_l = j.axis_unit().unwrap_or(DVec3::X);
        let range = match j.kind {
            JointKind::Slide => {
                let (lo, hi) = j.linear_limits_m().unwrap_or((0.0, 0.1));
                [lo, hi]
            }
            _ => {
                let (lo, hi) = j
                    .angular_limits_rad()
                    .map(|(a, b)| (a.to_degrees(), b.to_degrees()))
                    .unwrap_or((0.0, 90.0));
                [lo, hi]
            }
        };
        let (driver, ratio) = gear_by_driven
            .get(&i)
            .cloned()
            .or_else(|| j.driver.clone().map(|d| (d, j.ratio.unwrap_or(1.0))))
            .map(|(d, r)| (Some(d), r))
            .unwrap_or((None, 1.0));
        let (gate_node, gate_min) = gate_by_dep
            .get(&i)
            .cloned()
            .or_else(|| {
                j.gate_node
                    .clone()
                    .or_else(|| j.gate_joint.clone())
                    .map(|g| (g, j.gate_min.unwrap_or(0.0)))
            })
            .map(|(g, m)| (Some(g), Some(m)))
            .unwrap_or((None, None));
        claimed.insert(i);
        mechanisms.push(MechanismCap {
            node: rig.nodes[i].id.clone(),
            node_idx: i,
            kind: j.kind,
            axis_local: axis_l.to_array(),
            range,
            rest: j.rest.unwrap_or(0.0),
            driver,
            ratio,
            gate_node,
            gate_min,
        });
    }

    // 8. Caller-declared secondary chains + automatic un-grounded elevated leaf chains
    if let Some(arr) = cap_override
        .and_then(|v| v.get("secondary_chains"))
        .and_then(|v| v.as_array())
    {
        for (si, item) in arr.iter().enumerate() {
            let nodes: Vec<String> = item
                .get("nodes")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                .unwrap_or_default();
            let indices: Vec<usize> = nodes
                .iter()
                .filter_map(|nid| rig.index_by_id.get(nid).copied())
                .collect();
            if indices.is_empty() {
                continue;
            }
            for &idx in &indices {
                claimed.insert(idx);
            }
            secondary_chains.push(SecondaryChainCap {
                id: item
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(String::from)
                    .unwrap_or_else(|| format!("secondary_{si}")),
                nodes,
                node_indices: indices,
                stiffness: item.get("stiffness").and_then(|v| v.as_f64()).unwrap_or(36.0),
                damping_ratio: item.get("damping_ratio").and_then(|v| v.as_f64()).unwrap_or(0.55),
            });
        }
    }

    // Automatic un-grounded leaf chains (gaze if elevated forward near midline, else secondary spring chain)
    let elevated_tol = rig.ground_y + (0.12_f64).max(0.22 * rig.rig_height);
    let mut rem_leaves: Vec<usize> = (0..n)
        .filter(|&i| {
            i != root_idx
                && rig.children[i].is_empty()
                && !claimed.contains(&i)
                && rig.nodes[i].skin.is_none()
        })
        .collect();
    rem_leaves.sort();
    for leaf in rem_leaves {
        let tip_w = rig.node_tip_world(leaf, &rig.rest_world);
        if tip_w.y < elevated_tol {
            continue;
        }
        let mut rev_chain = Vec::new();
        let mut cur = Some(leaf);
        while let Some(u) = cur {
            if is_hub[u] || claimed.contains(&u) {
                break;
            }
            if matches!(rig.nodes[u].joint.as_ref().map(|j| j.kind), Some(JointKind::Fixed)) {
                break;
            }
            rev_chain.push(u);
            cur = rig.parent_idx[u];
        }
        rev_chain.reverse();
        if rev_chain.is_empty() {
            continue;
        }
        let off = tip_w - root_pos;
        let is_forward_midline = gaze_chains.is_empty()
            && off.dot(rig.facing) > 0.05
            && off.dot(rig.right).abs() < 0.25 * rig.rig_height
            && tip_w.y > root_pos.y + 0.1 * rig.rig_height;
        for &idx in &rev_chain {
            claimed.insert(idx);
        }
        let nodes: Vec<String> = rev_chain.iter().map(|&idx| rig.nodes[idx].id.clone()).collect();
        if is_forward_midline {
            gaze_chains.push(GazeChainCap {
                id: format!("gaze_{}", gaze_chains.len()),
                nodes,
                node_indices: rev_chain,
                forward_local: rig.facing.to_array(),
            });
        } else {
            secondary_chains.push(SecondaryChainCap {
                id: format!("secondary_{}", secondary_chains.len()),
                nodes,
                node_indices: rev_chain,
                stiffness: 42.0,
                damping_ratio: 0.48,
            });
        }
    }

    let locomotion_mode = match (!support_chains.is_empty(), !wheels.is_empty(), !mechanisms.is_empty()) {
        (true, true, _) => "hybrid",
        (true, false, _) => "legged",
        (false, true, _) => "wheeled",
        (false, false, true) => "mechanism_only",
        (false, false, false) => "stationary",
    }
    .to_string();

    // Build explicit controllable_bindings for real GLB nodes
    let mut bindings = Vec::new();
    if matches!(locomotion_mode.as_str(), "legged" | "wheeled" | "hybrid") {
        bindings.push(ControllableBinding {
            node: rig.nodes[root_idx].id.clone(),
            control_kind: "root_motion".into(),
            paths: vec!["translation".into(), "rotation".into()],
            axis_local: None,
            limits: None,
            radius_m: None,
            chain_id: None,
        });
    }
    for w in &wheels {
        bindings.push(ControllableBinding {
            node: w.node.clone(),
            control_kind: "wheel_spin".into(),
            paths: vec!["rotation".into()],
            axis_local: Some(w.axis_local),
            limits: None,
            radius_m: Some(w.radius_m),
            chain_id: None,
        });
    }
    for sc in &support_chains {
        for &idx in &sc.node_indices {
            let j = rig.nodes[idx].joint.as_ref();
            bindings.push(ControllableBinding {
                node: rig.nodes[idx].id.clone(),
                control_kind: "support_ik_joint".into(),
                paths: match j.map(|x| x.kind) {
                    Some(JointKind::Slide) => vec!["translation".into()],
                    _ => vec!["rotation".into()],
                },
                axis_local: j.and_then(|x| x.axis),
                limits: j.and_then(|x| x.range_deg.or(x.range_m).or(x.range)),
                radius_m: None,
                chain_id: Some(sc.id.clone()),
            });
        }
    }
    for gc in &gaze_chains {
        for &idx in &gc.node_indices {
            let j = rig.nodes[idx].joint.as_ref();
            bindings.push(ControllableBinding {
                node: rig.nodes[idx].id.clone(),
                control_kind: "gaze_joint".into(),
                paths: vec!["rotation".into()],
                axis_local: j.and_then(|x| x.axis),
                limits: j.and_then(|x| x.range_deg.or(x.range)),
                radius_m: None,
                chain_id: Some(gc.id.clone()),
            });
        }
    }
    for m in &mechanisms {
        bindings.push(ControllableBinding {
            node: m.node.clone(),
            control_kind: format!("mechanism_{:?}", m.kind).to_ascii_lowercase(),
            paths: match m.kind {
                JointKind::Slide => vec!["translation".into()],
                JointKind::Screw | JointKind::Bayonet => vec!["translation".into(), "rotation".into()],
                _ => vec!["rotation".into()],
            },
            axis_local: Some(m.axis_local),
            limits: Some(m.range),
            radius_m: None,
            chain_id: None,
        });
    }
    for sec in &secondary_chains {
        for &idx in &sec.node_indices {
            bindings.push(ControllableBinding {
                node: rig.nodes[idx].id.clone(),
                control_kind: "secondary_spring".into(),
                paths: vec!["rotation".into()],
                axis_local: rig.nodes[idx].joint.as_ref().and_then(|x| x.axis),
                limits: rig.nodes[idx].joint.as_ref().and_then(|x| x.range_deg.or(x.range)),
                radius_m: None,
                chain_id: Some(sec.id.clone()),
            });
        }
    }

    DiscoveredCapabilities {
        root_idx,
        root_node: rig.nodes[root_idx].id.clone(),
        locomotion_mode,
        support_chains,
        wheels,
        gaze_chains,
        secondary_chains,
        mechanisms,
        controllable_bindings: bindings,
    }
}

/// Assign alternating geometric gait phases for any N >= 1 support chains (biped, quadruped,
/// hexapod, asymmetric multi-leg) using strictly lateral side and front-to-back order.
pub(crate) fn assign_geometric_gait_phases(chains: &mut [SupportChainCap]) {
    let n = chains.len();
    if n == 1 {
        chains[0].phase_offset = 0.0;
        chains[0].duty_factor = 0.65;
        return;
    }
    // Split into left (lateral >= mean_lat) and right (lateral < mean_lat) around foot centroid
    // so gait grouping is invariant to where the rig root sits (pelvis, chest, origin, etc.).
    let mean_lat = chains.iter().map(|c| c.lateral_offset_m).sum::<f64>() / (n as f64);
    let mut left_idx: Vec<usize> = (0..n)
        .filter(|&i| chains[i].lateral_offset_m >= mean_lat - 1e-9)
        .collect();
    let mut right_idx: Vec<usize> = (0..n)
        .filter(|&i| chains[i].lateral_offset_m < mean_lat - 1e-9)
        .collect();
    if left_idx.is_empty() || right_idx.is_empty() {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| chains[b].longitudinal_offset_m.total_cmp(&chains[a].longitudinal_offset_m));
        left_idx = order.iter().copied().step_by(2).collect();
        right_idx = order.iter().copied().skip(1).step_by(2).collect();
    } else {
        left_idx.sort_by(|&a, &b| chains[b].longitudinal_offset_m.total_cmp(&chains[a].longitudinal_offset_m));
        right_idx.sort_by(|&a, &b| chains[b].longitudinal_offset_m.total_cmp(&chains[a].longitudinal_offset_m));
    }

    if n == 2 {
        chains[0].phase_offset = 0.0;
        chains[1].phase_offset = 0.5;
        chains[0].duty_factor = 0.55;
        chains[1].duty_factor = 0.55;
        return;
    }
    let duty = if n >= 6 { 0.55 } else { 0.56 };
    // Pure alternating tripod / diagonal checker pattern across (side, longitudinal_rank)
    // so the complementary support group always forms a balanced polygon enclosing the CoM.
    for (rank, &ci) in left_idx.iter().enumerate() {
        chains[ci].phase_offset = if rank % 2 == 0 { 0.0 } else { 0.5 };
        chains[ci].duty_factor = duty;
    }
    for (rank, &ci) in right_idx.iter().enumerate() {
        chains[ci].phase_offset = if rank % 2 == 0 { 0.5 } else { 0.0 };
        chains[ci].duty_factor = duty;
    }
}

pub fn local_delta_axis_angle(rest_r: glam::DQuat, cur_r: glam::DQuat, axis_local: DVec3) -> f64 {
    let dq = (rest_r.conjugate() * cur_r).normalize();
    let (ax, ang) = dq.to_axis_angle();
    let sign = if ax.dot(axis_local) < 0.0 { -1.0 } else { 1.0 };
    let mut a = sign * ang;
    while a > std::f64::consts::PI {
        a -= 2.0 * std::f64::consts::PI;
    }
    while a < -std::f64::consts::PI {
        a += 2.0 * std::f64::consts::PI;
    }
    a
}
