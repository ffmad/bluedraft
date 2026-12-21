use crate::mesh::glob_matches;
use crate::schema::{DetailLevel, JointKind, MotionProfile, PartRole, SequenceSpec};
use crate::solve::{SolvedBlueprint, SolvedJoint, SolvedPart};
use anyhow::{anyhow, bail, Context, Result};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnimateReport {
    pub input_glb: String,
    pub output_glb: String,
    pub clips_injected: Vec<String>,
    pub joint_pivots_created: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreviewSheetReport {
    pub sheet_png: String,
    pub closed_glb: String,
    pub open_glb: String,
    pub cutaway_glb: String,
    pub exploded_glb: String,
    pub jolteon_used: bool,
}

/// Read raw GLB into `(json_root, bin_chunk)`.
fn read_glb_raw(path: &Path) -> Result<(Value, Vec<u8>)> {
    let data = std::fs::read(path).with_context(|| format!("reading GLB {:?}", path))?;
    if data.len() < 20 || &data[0..4] != b"glTF" {
        bail!("invalid GLB header in {:?}", path);
    }
    let json_len = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    if &data[16..20] != b"JSON" || 20 + json_len > data.len() {
        bail!("invalid GLB JSON chunk in {:?}", path);
    }
    let json_val: Value = serde_json::from_slice(&data[20..20 + json_len])
        .with_context(|| "parsing GLB JSON chunk")?;

    let bin_off = 20 + json_len;
    let bin = if bin_off + 8 <= data.len() && &data[bin_off + 4..bin_off + 8] == b"BIN\0" {
        let bin_len = u32::from_le_bytes(data[bin_off..bin_off + 4].try_into().unwrap()) as usize;
        let end = (bin_off + 8 + bin_len).min(data.len());
        data[bin_off + 8..end].to_vec()
    } else {
        Vec::new()
    };
    Ok((json_val, bin))
}

/// Write `(json_root, bin_chunk)` back to a valid 4-byte-aligned glTF 2.0 `.glb`.
fn write_glb_raw(path: &Path, json_root: &mut Value, bin: &mut Vec<u8>) -> Result<()> {
    // Pad BIN to 4-byte boundary
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    if let Some(buffers) = json_root.get_mut("buffers").and_then(|v| v.as_array_mut()) {
        if let Some(b0) = buffers.first_mut().and_then(|v| v.as_object_mut()) {
            b0.insert("byteLength".to_string(), json!(bin.len()));
        }
    }
    let mut json_bytes = serde_json::to_vec(json_root)?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(bin);

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, out).with_context(|| format!("writing GLB {:?}", path))?;
    Ok(())
}

/// Topological sort of joints so every `parent_joint` appears strictly before its children.
fn topo_sort_joints(joints: &[SolvedJoint]) -> Vec<SolvedJoint> {
    let mut ordered = Vec::with_capacity(joints.len());
    let mut visited = BTreeSet::new();
    fn visit(
        j: &SolvedJoint,
        all: &[SolvedJoint],
        visited: &mut BTreeSet<String>,
        ordered: &mut Vec<SolvedJoint>,
    ) {
        if !visited.insert(j.id.clone()) {
            return;
        }
        if let Some(pid) = &j.parent_joint {
            if let Some(p) = all.iter().find(|x| x.id == *pid) {
                visit(p, all, visited, ordered);
            }
        }
        ordered.push(j.clone());
    }
    for j in joints {
        visit(j, joints, &mut visited, &mut ordered);
    }
    ordered
}

fn is_ancestor_joint(joints: &[SolvedJoint], candidate_ancestor: &str, child_id: &str) -> bool {
    let mut cur = joints
        .iter()
        .find(|j| j.id == child_id)
        .and_then(|j| j.parent_joint.as_deref());
    let mut guard = 0usize;
    while let Some(pid) = cur {
        guard += 1;
        if guard > 12 {
            break;
        }
        if pid == candidate_ancestor {
            return true;
        }
        cur = joints
            .iter()
            .find(|j| j.id == pid)
            .and_then(|j| j.parent_joint.as_deref());
    }
    false
}

fn find_part_for_node<'a>(solved: &'a SolvedBlueprint, node_name: &str) -> Option<&'a SolvedPart> {
    solved
        .parts
        .iter()
        .find(|p| {
            p.detail_level != DetailLevel::Expanded
                && p.mesh_patterns
                    .iter()
                    .any(|pat| glob_matches(pat, node_name))
        })
        .or_else(|| {
            solved.parts.iter().find(|p| {
                p.mesh_patterns
                    .iter()
                    .any(|pat| glob_matches(pat, node_name))
            })
        })
}

/// Inject real glTF 2.0 pivot nodes + keyframe animations from `SolvedBlueprint` joints & `[[sequences]]` directly into a `.glb`.
pub fn inject_glb_animations(
    input_glb: &Path,
    solved: &SolvedBlueprint,
    output_glb: &Path,
) -> Result<AnimateReport> {
    inject_glb_with_ink(input_glb, solved, output_glb, &[])
}

pub fn inject_glb_with_ink(
    input_glb: &Path,
    solved: &SolvedBlueprint,
    output_glb: &Path,
    ink: &[crate::ink::Ink],
) -> Result<AnimateReport> {
    let (mut root, mut bin) = read_glb_raw(input_glb)?;
    let scale_to_m = solved.units.to_meters();

    let scene_idx = root.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

    let node_count_orig = root
        .get("nodes")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    let node_names: Vec<String> = (0..node_count_orig)
        .map(|i| {
            root["nodes"][i]
                .get("name")
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .to_string()
        })
        .collect();

    let ordered_joints = topo_sort_joints(&solved.joints);

    // Track created pivot indices, world pivot positions (m), local base translations (m), and node ownership
    struct PivotInfo {
        joint: SolvedJoint,
        piv_idx: usize,
        local_base_m: DVec3,
    }
    let mut joint_pivots: Vec<PivotInfo> = Vec::new();
    let mut piv_idx_by_joint: BTreeMap<String, usize> = BTreeMap::new();
    let mut piv_world_by_joint: BTreeMap<String, DVec3> = BTreeMap::new();
    let mut node_owner_joint: BTreeMap<usize, String> = BTreeMap::new();

    for j in &ordered_joints {
        let mut matched_nodes = Vec::new();
        for pid in &j.part_ids {
            if let Some(part) = solved.parts.iter().find(|pp| pp.id == *pid) {
                for (ni, nname) in node_names.iter().enumerate() {
                    if part
                        .mesh_patterns
                        .iter()
                        .any(|pat| glob_matches(pat, nname))
                    {
                        let eligible = match node_owner_joint.get(&ni) {
                            None => true,
                            Some(owner) => is_ancestor_joint(&ordered_joints, owner, &j.id),
                        };
                        if eligible && !matched_nodes.contains(&ni) {
                            matched_nodes.push(ni);
                        }
                    }
                }
            }
        }
        matched_nodes = filter_top_most_nodes(&root, &matched_nodes);
        if matched_nodes.is_empty() {
            continue;
        }
        let piv_world_m = DVec3::from_array(j.pivot) * scale_to_m;
        let parent_piv_idx = j
            .parent_joint
            .as_ref()
            .and_then(|pid| piv_idx_by_joint.get(pid).copied());
        let parent_world_m = j
            .parent_joint
            .as_ref()
            .and_then(|pid| piv_world_by_joint.get(pid).copied())
            .unwrap_or(DVec3::ZERO);
        let local_base_m = piv_world_m - parent_world_m;

        let pivot_children = rebase_for_pivot(&mut root, &matched_nodes, piv_world_m)?;
        for &ni in &matched_nodes {
            node_owner_joint.insert(ni, j.id.clone());
        }

        // Append pivot node
        let piv_idx = root["nodes"].as_array().unwrap().len();
        root["nodes"].as_array_mut().unwrap().push(json!({
            "name": format!("pivot_{}", j.id),
            "translation": [local_base_m.x, local_base_m.y, local_base_m.z],
            "rotation": [0.0, 0.0, 0.0, 1.0],
            "children": pivot_children
        }));

        if let Some(nodes_arr) = root["nodes"].as_array_mut() {
            // Attach nested child pivot under its parent pivot if parent_joint exists
            if let Some(pp_idx) = parent_piv_idx {
                if let Some(p_obj) = nodes_arr[pp_idx].as_object_mut() {
                    let entry = p_obj
                        .entry("children".to_string())
                        .or_insert_with(|| json!([]));
                    if let Some(ch) = entry.as_array_mut() {
                        ch.push(json!(piv_idx));
                    }
                }
            }
        }
        if let Some(s_nodes) = root["scenes"][scene_idx]["nodes"].as_array_mut() {
            s_nodes.retain(|v| {
                v.as_u64()
                    .map(|id| !matched_nodes.contains(&(id as usize)))
                    .unwrap_or(true)
            });
            if parent_piv_idx.is_none() {
                s_nodes.push(json!(piv_idx));
            }
        }

        piv_idx_by_joint.insert(j.id.clone(), piv_idx);
        piv_world_by_joint.insert(j.id.clone(), piv_world_m);
        joint_pivots.push(PivotInfo {
            joint: j.clone(),
            piv_idx,
            local_base_m,
        });
    }

    // Build glTF animations:
    // 1. Named choreographed `[[sequences]]` clips (`seq_<id>`)
    // 2. Per-joint standalone clips (`joint_<id>`)
    // 3. Combined legacy `"open_sequence"` clip (when no explicit sequences exist)
    let mut clips_injected = Vec::new();
    if root.get("animations").is_none() {
        root["animations"] = json!([]);
    }

    let piv_lookup: BTreeMap<String, (usize, DVec3, SolvedJoint)> = joint_pivots
        .iter()
        .map(|p| {
            (
                p.joint.id.clone(),
                (p.piv_idx, p.local_base_m, p.joint.clone()),
            )
        })
        .collect();

    for seq in &solved.sequences {
        let (channels, samplers) = build_sequence_clip(
            &mut root,
            &mut bin,
            seq,
            &ordered_joints,
            &piv_lookup,
            scale_to_m,
        )?;
        if !channels.is_empty() {
            let clip_name = format!("seq_{}", seq.id);
            root["animations"].as_array_mut().unwrap().push(json!({
                "name": clip_name,
                "channels": channels,
                "samplers": samplers
            }));
            clips_injected.push(clip_name);
        }
    }

    for p in &joint_pivots {
        let clip_name = p
            .joint
            .animation_clip
            .clone()
            .unwrap_or_else(|| format!("joint_{}", p.joint.id));
        let tracks = build_joint_tracks(
            &mut root,
            &mut bin,
            &p.joint,
            p.piv_idx,
            p.local_base_m,
            scale_to_m,
            0.0,
        )?;
        let mut channels = Vec::new();
        let mut samplers = Vec::new();
        for (mut chan, samp) in tracks {
            chan["sampler"] = json!(samplers.len());
            channels.push(chan);
            samplers.push(samp);
        }
        root["animations"].as_array_mut().unwrap().push(json!({
            "name": clip_name,
            "channels": channels,
            "samplers": samplers
        }));
        clips_injected.push(clip_name);
    }

    if solved.sequences.is_empty() && joint_pivots.len() >= 2 {
        let mut channels = Vec::new();
        let mut samplers = Vec::new();
        for (idx, p) in joint_pivots.iter().enumerate() {
            let delay = (idx as f64) * 1.1;
            let tracks = build_joint_tracks(
                &mut root,
                &mut bin,
                &p.joint,
                p.piv_idx,
                p.local_base_m,
                scale_to_m,
                delay,
            )?;
            for (mut chan, samp) in tracks {
                chan["sampler"] = json!(samplers.len());
                channels.push(chan);
                samplers.push(samp);
            }
        }
        root["animations"].as_array_mut().unwrap().push(json!({
            "name": "open_sequence",
            "channels": channels,
            "samplers": samplers
        }));
        clips_injected.push("open_sequence".to_string());
    }

    if root
        .get("animations")
        .and_then(|v| v.as_array())
        .map(|a| a.is_empty())
        .unwrap_or(false)
    {
        if let Some(obj) = root.as_object_mut() {
            obj.remove("animations");
        }
    }

    crate::ink::apply(&mut root, solved, ink)?;
    write_glb_raw(output_glb, &mut root, &mut bin)?;

    Ok(AnimateReport {
        input_glb: input_glb.display().to_string(),
        output_glb: output_glb.display().to_string(),
        clips_injected,
        joint_pivots_created: joint_pivots.len(),
    })
}

fn eval_joint_standalone_value(j: &SolvedJoint, u: f64, dur: f64) -> f64 {
    let lo = j.range[0];
    let hi = j.range[1];
    if j.kind == JointKind::Oscillate {
        let mid = 0.5 * (lo + hi);
        let amp = 0.5 * (hi - lo);
        let freq = j.freq_hz.unwrap_or(4.0);
        return mid + amp * (2.0 * std::f64::consts::PI * freq * (u * dur)).sin();
    }
    match j.motion_profile {
        Some(MotionProfile::Continuous) => lo + (hi - lo) * u,
        Some(MotionProfile::Flyback) => {
            if u < 0.88 {
                lo + (hi - lo) * (u / 0.88)
            } else {
                let b = ((u - 0.88) / 0.12).clamp(0.0, 1.0);
                hi + (lo - hi) * (b * b * (3.0 - 2.0 * b))
            }
        }
        Some(MotionProfile::Momentary) => {
            let s = if u < 0.5 {
                let t = u / 0.5;
                t * t * (3.0 - 2.0 * t)
            } else {
                let t = (u - 0.5) / 0.5;
                1.0 - t * t * (3.0 - 2.0 * t)
            };
            lo + (hi - lo) * s
        }
        Some(MotionProfile::RatchetStep) => {
            let step = j.step_deg.unwrap_or(hi - lo);
            let s = (u / 0.4).clamp(0.0, 1.0);
            lo + step * (s * s * (3.0 - 2.0 * s))
        }
        _ => lo + (hi - lo) * smooth_cycle(u),
    }
}

fn emit_tracks_from_samples(
    root: &mut Value,
    bin: &mut Vec<u8>,
    j: &SolvedJoint,
    piv_idx: usize,
    local_base_m: DVec3,
    scale_to_m: f64,
    times: &[f32],
    values: &[f64],
) -> Vec<(Value, Value)> {
    let time_acc = append_accessor(root, bin, times, 1, "SCALAR", true);
    let mut tracks = Vec::new();
    let needs_t = matches!(
        j.kind,
        JointKind::Slide | JointKind::Screw | JointKind::PopPivot | JointKind::Bayonet
    );
    let needs_r = matches!(
        j.kind,
        JointKind::Hinge
            | JointKind::Spin
            | JointKind::Oscillate
            | JointKind::Screw
            | JointKind::PopPivot
            | JointKind::Bayonet
    );

    if needs_t {
        let mut t_vals: Vec<f32> = Vec::with_capacity(values.len() * 3);
        for &val in values {
            let (delta_bp, _) = j.delta_at(val);
            let p = local_base_m + delta_bp * scale_to_m;
            t_vals.push(p.x as f32);
            t_vals.push(p.y as f32);
            t_vals.push(p.z as f32);
        }
        let out_acc = append_accessor(root, bin, &t_vals, 3, "VEC3", false);
        tracks.push((
            json!({ "sampler": 0, "target": { "node": piv_idx, "path": "translation" } }),
            json!({ "input": time_acc, "interpolation": "LINEAR", "output": out_acc }),
        ));
    }
    if needs_r {
        let mut r_vals: Vec<f32> = Vec::with_capacity(values.len() * 4);
        let mut prev_q: Option<DQuat> = None;
        for &val in values {
            let (_, mut q) = j.delta_at(val);
            // Enforce quaternion hemisphere continuity for clean SLERP across >180° turns!
            if let Some(pq) = prev_q {
                if pq.dot(q) < 0.0 {
                    q = -q;
                }
            }
            prev_q = Some(q);
            r_vals.push(q.x as f32);
            r_vals.push(q.y as f32);
            r_vals.push(q.z as f32);
            r_vals.push(q.w as f32);
        }
        let out_acc = append_accessor(root, bin, &r_vals, 4, "VEC4", false);
        tracks.push((
            json!({ "sampler": 0, "target": { "node": piv_idx, "path": "rotation" } }),
            json!({ "input": time_acc, "interpolation": "LINEAR", "output": out_acc }),
        ));
    }
    tracks
}

fn build_joint_tracks(
    root: &mut Value,
    bin: &mut Vec<u8>,
    j: &SolvedJoint,
    piv_idx: usize,
    local_base_m: DVec3,
    scale_to_m: f64,
    delay_s: f64,
) -> Result<Vec<(Value, Value)>> {
    let steps = if j.kind == JointKind::Oscillate || j.kind == JointKind::Screw {
        49usize
    } else {
        25usize
    };
    let dur = j.duration_s.max(0.25);
    let mut times: Vec<f32> = Vec::with_capacity(steps);
    let mut vals: Vec<f64> = Vec::with_capacity(steps);
    for i in 0..steps {
        let u = i as f64 / (steps - 1) as f64;
        times.push((delay_s + u * dur) as f32);
        vals.push(eval_joint_standalone_value(j, u, dur));
    }
    Ok(emit_tracks_from_samples(
        root,
        bin,
        j,
        piv_idx,
        local_base_m,
        scale_to_m,
        &times,
        &vals,
    ))
}

/// Canonical rest value for a solved joint (shared by glTF clip export & `verify_geo`).
pub fn joint_rest_value(j: &SolvedJoint) -> f64 {
    j.initial.unwrap_or_else(|| {
        if j.kind == JointKind::Oscillate {
            0.5 * (j.range[0] + j.range[1])
        } else if j.range[0] < 0.0 && j.range[1] > 0.0 {
            0.0
        } else {
            j.range[0]
        }
    })
}

/// Exact easing curve used by sequence clip baking & geometric collision verification.
pub fn ease_value(easing: Option<&str>, u: f64) -> f64 {
    let t = u.clamp(0.0, 1.0);
    match easing.unwrap_or("smooth") {
        "linear" => t,
        "snap" => {
            let inv = 1.0 - t;
            1.0 - inv * inv * inv
        }
        "spring" => {
            if t >= 1.0 {
                1.0
            } else {
                1.0 - (-6.0 * t).exp() * (t * 14.0).cos()
            }
        }
        "pulse" => {
            if t < 0.5 {
                let s = t * 2.0;
                s * s * (3.0 - 2.0 * s)
            } else {
                let s = (t - 0.5) * 2.0;
                1.0 - s * s * (3.0 - 2.0 * s)
            }
        }
        _ => t * t * (3.0 - 2.0 * t),
    }
}

/// Exact emitted keyframe timestamps (`f32`) for a sequence clip in glTF export.
pub fn sequence_emitted_times(seq: &SequenceSpec) -> Vec<f32> {
    let dur = seq.duration_s.max(0.5);
    let frames = ((dur * 24.0).ceil() as usize).clamp(25, 193);
    let mut times: Vec<f32> = Vec::with_capacity(frames);
    for f in 0..frames {
        times.push((dur * (f as f64 / (frames - 1) as f64)) as f32);
    }
    times
}

/// Shared canonical sequence evaluator used by BOTH `animate.rs` (glTF export) and
/// `verify_geo.rs` (§5b composed sequence collision audit). Evaluates all step easings
/// (`linear`, `smooth`, `snap`, `spring`, `pulse`), `JointKind::Oscillate`, and
/// multi-pass `driven_by` chains (`gear` + `gate_joint`, `step`) identically.
pub fn evaluate_sequence_samples(
    seq: &SequenceSpec,
    ordered_joints: &[SolvedJoint],
    times: &[f64],
) -> BTreeMap<String, Vec<f64>> {
    let frames = times.len();
    let mut series: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut explicit_joints: BTreeSet<String> = BTreeSet::new();
    for st in &seq.steps {
        explicit_joints.insert(st.joint.clone());
    }

    for j in ordered_joints {
        let rest = joint_rest_value(j);
        let mut vals = vec![rest; frames];
        let mut steps_for_j: Vec<_> = seq.steps.iter().filter(|s| s.joint == j.id).collect();
        steps_for_j.sort_by(|a, b| {
            a.start_s
                .partial_cmp(&b.start_s)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        for (fi, &t) in times.iter().enumerate() {
            let mut cur = rest;
            for st in &steps_for_j {
                let s_dur = st.duration_s.max(0.01);
                let from_v = st.from.as_ref().and_then(|e| e.as_num()).unwrap_or(cur);
                let to_v = st.to.as_ref().and_then(|e| e.as_num()).unwrap_or(j.range[1]);
                if t < st.start_s {
                    continue;
                }
                let u = ((t - st.start_s) / s_dur).clamp(0.0, 1.0);
                if j.kind == JointKind::Oscillate {
                    if t <= st.start_s + s_dur {
                        let mid = 0.5 * (j.range[0] + j.range[1]);
                        let amp = 0.5 * (j.range[1] - j.range[0]);
                        let freq = j.freq_hz.unwrap_or(4.0);
                        cur = mid
                            + amp * (2.0 * std::f64::consts::PI * freq * (t - st.start_s)).sin();
                    } else {
                        cur = rest;
                    }
                } else if st.easing.as_deref() == Some("pulse") {
                    if t <= st.start_s + s_dur {
                        cur = from_v + (to_v - from_v) * ease_value(Some("pulse"), u);
                    } else {
                        cur = from_v;
                    }
                } else {
                    let e = ease_value(st.easing.as_deref(), u);
                    cur = from_v + (to_v - from_v) * e;
                }
            }
            vals[fi] = cur;
        }
        series.insert(j.id.clone(), vals);
    }

    // Propagate `driven_by` chains (gear + step) for joints not explicitly scripted at every frame
    for _pass in 0..3 {
        for j in ordered_joints {
            if explicit_joints.contains(&j.id) {
                continue;
            }
            let Some(link) = &j.driven_by else { continue };
            let Some(driver_vals) = series.get(&link.driver).cloned() else {
                continue;
            };
            let driver_j = ordered_joints.iter().find(|x| x.id == link.driver);
            let d_lo = driver_j.map(|x| x.range[0]).unwrap_or(0.0);
            let mode = link.mode.as_deref().unwrap_or("gear");
            let gate_vals = link
                .gate_joint
                .as_ref()
                .and_then(|g| series.get(g).cloned());
            let gate_min = link.gate_min.unwrap_or(0.5);

            let mut out_vals = vec![j.range[0]; frames];
            if mode == "gear" {
                let mut acc = j.range[0];
                for fi in 0..frames {
                    let gate_open = gate_vals
                        .as_ref()
                        .map(|gv| gv[fi] >= gate_min)
                        .unwrap_or(true);
                    if fi > 0 && gate_open {
                        let dd = driver_vals[fi] - driver_vals[fi - 1];
                        acc += dd * link.ratio;
                    } else if gate_vals.is_none() {
                        acc = j.range[0] + (driver_vals[fi] - d_lo) * link.ratio;
                    }
                    out_vals[fi] = acc;
                }
                series.insert(j.id.clone(), out_vals);
            } else if mode == "step" {
                let step_sz = j.step_deg.unwrap_or(link.ratio);
                let d_hi = driver_j.map(|x| x.range[1]).unwrap_or(1.0);
                let thresh = d_lo + 0.5 * (d_hi - d_lo);
                let mut clicks = 0.0_f64;
                let mut was_hi = false;
                for fi in 0..frames {
                    let is_hi = driver_vals[fi] >= thresh;
                    if is_hi && !was_hi {
                        clicks += 1.0;
                    }
                    was_hi = is_hi;
                    out_vals[fi] = j.range[0] + clicks * step_sz;
                }
                series.insert(j.id.clone(), out_vals);
            }
        }
    }

    series
}

fn build_sequence_clip(
    root: &mut Value,
    bin: &mut Vec<u8>,
    seq: &SequenceSpec,
    ordered_joints: &[SolvedJoint],
    piv_lookup: &BTreeMap<String, (usize, DVec3, SolvedJoint)>,
    scale_to_m: f64,
) -> Result<(Vec<Value>, Vec<Value>)> {
    let times = sequence_emitted_times(seq);
    let times_f64: Vec<f64> = times.iter().map(|&t| t as f64).collect();
    let series = evaluate_sequence_samples(seq, ordered_joints, &times_f64);

    let mut channels = Vec::new();
    let mut samplers = Vec::new();
    for j in ordered_joints {
        let Some((piv_idx, local_base_m, _)) = piv_lookup.get(&j.id) else {
            continue;
        };
        let Some(vals) = series.get(&j.id) else {
            continue;
        };
        let v0 = vals[0];
        let moved = vals.iter().any(|&v| (v - v0).abs() > 1e-4);
        if !moved {
            continue;
        }
        let tracks = emit_tracks_from_samples(
            root,
            bin,
            j,
            *piv_idx,
            *local_base_m,
            scale_to_m,
            &times,
            vals,
        );
        for (mut chan, samp) in tracks {
            chan["sampler"] = json!(samplers.len());
            channels.push(chan);
            samplers.push(samp);
        }
    }
    Ok((channels, samplers))
}

fn smooth_cycle(u: f64) -> f64 {
    let ease = |t: f64| {
        let t = t.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    if u < 0.40 {
        ease(u / 0.40)
    } else if u < 0.65 {
        1.0
    } else {
        1.0 - ease((u - 0.65) / 0.35)
    }
}

fn append_accessor(
    root: &mut Value,
    bin: &mut Vec<u8>,
    data: &[f32],
    stride_elems: usize,
    acc_type: &str,
    include_minmax: bool,
) -> usize {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let byte_offset = bin.len();
    for &f in data {
        bin.extend_from_slice(&f.to_le_bytes());
    }
    let byte_length = bin.len() - byte_offset;

    let bv_idx = root["bufferViews"].as_array().unwrap().len();
    root["bufferViews"].as_array_mut().unwrap().push(json!({
        "buffer": 0,
        "byteOffset": byte_offset,
        "byteLength": byte_length
    }));

    let count = data.len() / stride_elems;
    let mut acc = json!({
        "bufferView": bv_idx,
        "componentType": 5126, // FLOAT
        "count": count,
        "type": acc_type
    });
    if include_minmax && stride_elems == 1 && !data.is_empty() {
        let mn = data.iter().copied().fold(f32::INFINITY, f32::min);
        let mx = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        acc["min"] = json!([mn]);
        acc["max"] = json!([mx]);
    }
    let acc_idx = root["accessors"].as_array().unwrap().len();
    root["accessors"].as_array_mut().unwrap().push(acc);
    acc_idx
}

/// Export static posed snapshots of a `.glb`:
/// - `mode = "open"`: applies all joints at full open range (`range[1]`)
/// - `mode = "cutaway"`: opens first joint halfway & hides/ghosts exterior shell parts
/// - `mode = "exploded"`: translates every matched part along its blueprint `explode_vec`
pub fn export_posed_glb(
    input_glb: &Path,
    solved: &SolvedBlueprint,
    mode: &str,
    output_glb: &Path,
) -> Result<()> {
    let (mut root, mut bin) = read_glb_raw(input_glb)?;
    let scale_to_m = solved.units.to_meters();
    let scene_idx = root.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

    let node_count = root["nodes"].as_array().map(|a| a.len()).unwrap_or(0);
    let node_names: Vec<String> = (0..node_count)
        .map(|i| {
            root["nodes"][i]
                .get("name")
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .to_string()
        })
        .collect();

    match mode {
        "open" => {
            let ordered = topo_sort_joints(&solved.joints);
            let mut reparented = Vec::new();
            for j in &ordered {
                // Skip momentary pushers, oscillatory balance wheels, and continuous/child-spin joints in static "open" snapshot
                if j.kind == JointKind::Oscillate
                    || j.motion_profile == Some(MotionProfile::Momentary)
                    || j.parent_joint.is_some()
                {
                    continue;
                }
                let mut matched = Vec::new();
                for pid in &j.part_ids {
                    if let Some(part) = solved.parts.iter().find(|pp| pp.id == *pid) {
                        for (ni, nn) in node_names.iter().enumerate() {
                            if part.mesh_patterns.iter().any(|p| glob_matches(p, nn))
                                && !reparented.contains(&ni)
                            {
                                matched.push(ni);
                            }
                        }
                    }
                }
                matched = filter_top_most_nodes(&root, &matched);
                if matched.is_empty() {
                    continue;
                }
                let piv_m = DVec3::from_array(j.pivot) * scale_to_m;
                let pivot_children = rebase_for_pivot(&mut root, &matched, piv_m)?;
                reparented.extend_from_slice(&matched);
                let (delta_bp, q) = j.delta_at(j.range[1]);
                let p = piv_m + delta_bp * scale_to_m;
                let t_final = [p.x, p.y, p.z];
                let q_final = [q.x, q.y, q.z, q.w];
                let piv_idx = root["nodes"].as_array().unwrap().len();
                root["nodes"].as_array_mut().unwrap().push(json!({
                    "name": format!("posed_pivot_{}", j.id),
                    "translation": t_final,
                    "rotation": q_final,
                    "children": pivot_children
                }));
                if let Some(s_nodes) = root["scenes"][scene_idx]["nodes"].as_array_mut() {
                    s_nodes.retain(|v| {
                        v.as_u64()
                            .map(|id| !matched.contains(&(id as usize)))
                            .unwrap_or(true)
                    });
                    s_nodes.push(json!(piv_idx));
                }
            }
        }
        "cutaway" => {
            // Strip exterior ShellOuter / ShellLid meshes AND any parts parented to them from scene roots,
            // parent children, and node mesh refs so every glTF reader renders an unobstructed internal view.
            let hidden_part_ids: Vec<String> = solved
                .parts
                .iter()
                .filter(|p| matches!(p.role, PartRole::ShellOuter | PartRole::ShellLid))
                .map(|p| p.id.clone())
                .collect();
            let mut hide_nodes = Vec::new();
            for (ni, nn) in node_names.iter().enumerate() {
                if let Some(part) = find_part_for_node(solved, nn) {
                    let is_shell = matches!(part.role, PartRole::ShellOuter | PartRole::ShellLid);
                    let parent_hidden = part
                        .parent
                        .as_ref()
                        .map(|pid| hidden_part_ids.contains(pid))
                        .unwrap_or(false);
                    if is_shell || parent_hidden {
                        hide_nodes.push(ni);
                    }
                }
            }
            if let Some(s_nodes) = root["scenes"][scene_idx]["nodes"].as_array_mut() {
                s_nodes.retain(|v| {
                    v.as_u64()
                        .map(|id| !hide_nodes.contains(&(id as usize)))
                        .unwrap_or(true)
                });
            }
            if let Some(nodes_arr) = root["nodes"].as_array_mut() {
                for (ni, node) in nodes_arr.iter_mut().enumerate() {
                    if hide_nodes.contains(&ni) {
                        if let Some(obj) = node.as_object_mut() {
                            obj.remove("mesh");
                        }
                    }
                    if let Some(ch) = node.get_mut("children").and_then(|v| v.as_array_mut()) {
                        ch.retain(|v| {
                            v.as_u64()
                                .map(|id| !hide_nodes.contains(&(id as usize)))
                                .unwrap_or(true)
                        });
                    }
                }
            }
        }
        "section" => {
            // True engineering half-section cutaway:
            // - For deep bodies (D > 0.85*W, e.g. appliances, vehicles, buildings): sagittal plane X <= 0.0
            //   (slices away the right +X half of outer shells so a 3/4 front-right camera sees the full
            //   front-to-back internal architecture cleanly!).
            // - For wide/slim enclosures (D <= 0.85*W, e.g. handheld cases): frontal plane Z <= 0.0.
            let env_w = solved.envelope.width;
            let env_d = solved.envelope.depth;
            let clip_axis: usize = if env_d > env_w * 0.85 { 0 } else { 2 };
            let shell_ids: Vec<String> = solved
                .parts
                .iter()
                .filter(|p| matches!(p.role, PartRole::ShellOuter | PartRole::ShellLid))
                .map(|p| p.id.clone())
                .collect();

            let mut clip_mesh_indices = Vec::new();
            let mut hide_nodes = Vec::new();
            for (ni, nn) in node_names.iter().enumerate() {
                let Some(part) = find_part_for_node(solved, nn) else {
                    continue;
                };
                let is_shell = matches!(part.role, PartRole::ShellOuter | PartRole::ShellLid);
                let is_wrapping_liner = part.role == PartRole::Internal
                    && part.size[0] >= env_w * 0.70
                    && part.size[2] >= env_d * 0.70;
                let parent_is_shell = part
                    .parent
                    .as_ref()
                    .map(|pid| shell_ids.contains(pid))
                    .unwrap_or(false);
                if parent_is_shell && part.pos[clip_axis] > 0.0 {
                    hide_nodes.push(ni);
                } else if is_shell
                    || is_wrapping_liner
                    || parent_is_shell
                    || (clip_axis == 0
                        && part.size[0] >= env_w * 0.80
                        && part.role != PartRole::Internal
                        && part.role != PartRole::Removable)
                {
                    if let Some(mi) = root["nodes"][ni].get("mesh").and_then(|v| v.as_u64()) {
                        clip_mesh_indices.push((ni, mi as usize));
                    }
                }
            }

            // Clip each wrapping shell/liner mesh cleanly along `clip_axis <= 0.0002`
            for (ni, mi) in clip_mesh_indices {
                let node_t = read_node_t(&root["nodes"][ni]);
                let local_cut = -node_t[clip_axis] + 0.0002;
                let kept_any =
                    clip_gltf_mesh_axis_le(&mut root, &mut bin, mi, clip_axis, local_cut)?;
                if !kept_any {
                    hide_nodes.push(ni);
                }
            }

            if !hide_nodes.is_empty() {
                if let Some(s_nodes) = root["scenes"][scene_idx]["nodes"].as_array_mut() {
                    s_nodes.retain(|v| {
                        v.as_u64()
                            .map(|id| !hide_nodes.contains(&(id as usize)))
                            .unwrap_or(true)
                    });
                }
                if let Some(nodes_arr) = root["nodes"].as_array_mut() {
                    for (ni, node) in nodes_arr.iter_mut().enumerate() {
                        if hide_nodes.contains(&ni) {
                            if let Some(obj) = node.as_object_mut() {
                                obj.remove("mesh");
                            }
                        }
                    }
                }
            }
        }
        "exploded" => {
            let mut explode_targets: Vec<(usize, DVec3)> = Vec::new();
            for (ni, nn) in node_names.iter().enumerate() {
                if let Some(part) = find_part_for_node(solved, nn) {
                    explode_targets.push((ni, DVec3::from_array(part.explode_vec) * scale_to_m));
                }
            }
            let matched_ids: Vec<usize> = explode_targets.iter().map(|(ni, _)| *ni).collect();
            let top_ids = filter_top_most_nodes(&root, &matched_ids);
            for (ni, ex) in explode_targets {
                if !top_ids.contains(&ni) {
                    continue;
                }
                let cur_t = read_node_t(&root["nodes"][ni]);
                root["nodes"][ni].as_object_mut().unwrap().insert(
                    "translation".to_string(),
                    json!([cur_t[0] + ex.x, cur_t[1] + ex.y, cur_t[2] + ex.z]),
                );
            }
        }
        _ => {}
    }

    write_glb_raw(output_glb, &mut root, &mut bin)
}

fn node_parents(nodes: &[Value]) -> Vec<Option<usize>> {
    let mut parent_of = vec![None; nodes.len()];
    for (pi, nd) in nodes.iter().enumerate() {
        if let Some(ch) = nd.get("children").and_then(|v| v.as_array()) {
            for c in ch {
                if let Some(ci) = c.as_u64() {
                    if (ci as usize) < parent_of.len() {
                        parent_of[ci as usize] = Some(pi);
                    }
                }
            }
        }
    }
    parent_of
}

fn filter_top_most_nodes(root: &Value, matched: &[usize]) -> Vec<usize> {
    let Some(nodes) = root["nodes"].as_array() else {
        return vec![];
    };
    let parents = node_parents(nodes);
    let ids: BTreeSet<_> = matched.iter().copied().collect();
    let mut seen = BTreeSet::new();
    matched
        .iter()
        .copied()
        .filter(|&ni| {
            if !seen.insert(ni) {
                return false;
            }
            let mut cur = parents[ni];
            for _ in 0..parents.len() {
                let Some(p) = cur else {
                    return true;
                };
                if ids.contains(&p) {
                    return false;
                }
                cur = parents[p];
            }
            false
        })
        .collect()
}

/// The solved pivot is in world space, while a GLB child is in *parent* space.
/// At rest we need T(-pivot) × old_world. Fold translation-only assemblies
/// directly into the local offset. Keep general affine chains intact instead
/// of decomposing shear or emitting a node with both matrix and TRS.
fn rebase_for_pivot(root: &mut Value, matched: &[usize], pivot: DVec3) -> Result<Vec<usize>> {
    let tracked: BTreeSet<_> = root["animations"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|a| a["channels"].as_array().into_iter().flatten())
        .filter_map(|c| c["target"]["node"].as_u64().map(|n| n as usize))
        .collect();
    let nodes = root["nodes"]
        .as_array_mut()
        .context("Expected glTF nodes")?;
    let parents = node_parents(nodes);
    let moving: BTreeSet<_> = matched.iter().copied().collect();
    for n in nodes.iter_mut() {
        if let Some(children) = n.get_mut("children").and_then(Value::as_array_mut) {
            children.retain(|c| !c.as_u64().is_some_and(|id| moving.contains(&(id as usize))));
            if children.is_empty() {
                n.as_object_mut().unwrap().remove("children");
            }
        }
    }
    let mut out = Vec::with_capacity(matched.len());
    for &id in matched {
        let mut chain = Vec::new();
        let mut cur = parents[id];
        while let Some(i) = cur {
            if chain.len() >= parents.len() {
                bail!("Cyclic glTF hierarchy at node {id}");
            }
            chain.push(i);
            cur = parents[i];
        }
        if nodes[id].get("matrix").is_none()
            && !tracked.contains(&id)
            && chain.iter().all(|&i| {
                ["matrix", "scale", "rotation"]
                    .iter()
                    .all(|k| nodes[i].get(*k).is_none())
            })
        {
            let t = chain
                .iter()
                .fold(DVec3::from_array(read_node_t(&nodes[id])), |sum, &i| {
                    sum + DVec3::from_array(read_node_t(&nodes[i]))
                });
            nodes[id]["translation"] = json!((t - pivot).to_array());
            out.push(id);
        } else {
            let mut child = id;
            for i in chain {
                let mut frame = json!({"children":[child]});
                for key in ["matrix", "translation", "rotation", "scale"] {
                    if let Some(value) = nodes[i].get(key) {
                        frame[key] = value.clone();
                    }
                }
                child = nodes.len();
                nodes.push(frame);
            }
            out.push(nodes.len());
            nodes.push(json!({"translation": (-pivot).to_array(), "children":[child]}));
        }
    }
    Ok(out)
}

fn read_node_t(node: &Value) -> [f64; 3] {
    node.get("translation")
        .and_then(|v| v.as_array())
        .map(|a| {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
            ]
        })
        .unwrap_or([0.0, 0.0, 0.0])
}

/// Sutherland-Hodgman plane clip of a glTF mesh's primitives against `p[axis_idx] <= cut_max`.
/// Cleanly splits triangles crossing the section plane, preserving interpolated normals and UVs.
/// Returns `Ok(true)` if at least one triangle survived clipping, or `Ok(false)` if fully clipped away.
fn clip_gltf_mesh_axis_le(
    root: &mut Value,
    bin: &mut Vec<u8>,
    mesh_idx: usize,
    axis_idx: usize,
    cut_max: f64,
) -> Result<bool> {
    let prim_count = root["meshes"][mesh_idx]["primitives"]
        .as_array()
        .map(|a| a.len())
        .unwrap_or(0);
    let mut kept_any = false;

    for pi in 0..prim_count {
        let pos_acc = match root["meshes"][mesh_idx]["primitives"][pi]["attributes"]
            .get("POSITION")
            .and_then(|v| v.as_u64())
        {
            Some(i) => i as usize,
            None => continue,
        };
        let norm_acc = root["meshes"][mesh_idx]["primitives"][pi]["attributes"]
            .get("NORMAL")
            .and_then(|v| v.as_u64())
            .map(|i| i as usize);
        let uv_acc = root["meshes"][mesh_idx]["primitives"][pi]["attributes"]
            .get("TEXCOORD_0")
            .and_then(|v| v.as_u64())
            .map(|i| i as usize);
        let idx_acc = root["meshes"][mesh_idx]["primitives"][pi]
            .get("indices")
            .and_then(|v| v.as_u64())
            .map(|i| i as usize);

        let positions = read_acc_f32_vec3(root, bin, pos_acc)?;
        let normals = match norm_acc {
            Some(na) => read_acc_f32_vec3(root, bin, na)?,
            None => vec![[0.0, 1.0, 0.0]; positions.len()],
        };
        let uvs = match uv_acc {
            Some(ua) => read_acc_f32_vec2(root, bin, ua)?,
            None => vec![[0.0, 0.0]; positions.len()],
        };
        let indices: Vec<u32> = match idx_acc {
            Some(ia) => read_acc_indices(root, bin, ia)?,
            None => (0..positions.len() as u32).collect(),
        };

        let mut out_pos: Vec<f32> = Vec::new();
        let mut out_norm: Vec<f32> = Vec::new();
        let mut out_uv: Vec<f32> = Vec::new();
        let mut out_idx: Vec<u32> = Vec::new();

        #[derive(Clone, Copy)]
        struct ClipVert {
            p: [f32; 3],
            n: [f32; 3],
            uv: [f32; 2],
        }
        let lerp_v = |a: ClipVert, b: ClipVert, t: f32| -> ClipVert {
            let nx = a.n[0] + (b.n[0] - a.n[0]) * t;
            let ny = a.n[1] + (b.n[1] - a.n[1]) * t;
            let nz = a.n[2] + (b.n[2] - a.n[2]) * t;
            let nl = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
            ClipVert {
                p: [
                    a.p[0] + (b.p[0] - a.p[0]) * t,
                    a.p[1] + (b.p[1] - a.p[1]) * t,
                    a.p[2] + (b.p[2] - a.p[2]) * t,
                ],
                n: [nx / nl, ny / nl, nz / nl],
                uv: [
                    a.uv[0] + (b.uv[0] - a.uv[0]) * t,
                    a.uv[1] + (b.uv[1] - a.uv[1]) * t,
                ],
            }
        };

        let cut_f = cut_max as f32;
        for tri in indices.as_chunks::<3>().0 {
            let tri_v = [
                ClipVert {
                    p: positions[tri[0] as usize],
                    n: normals[tri[0] as usize],
                    uv: uvs[tri[0] as usize],
                },
                ClipVert {
                    p: positions[tri[1] as usize],
                    n: normals[tri[1] as usize],
                    uv: uvs[tri[1] as usize],
                },
                ClipVert {
                    p: positions[tri[2] as usize],
                    n: normals[tri[2] as usize],
                    uv: uvs[tri[2] as usize],
                },
            ];
            let mut poly = Vec::with_capacity(4);
            for i in 0..3 {
                let curr = tri_v[i];
                let prev = tri_v[(i + 2) % 3];
                let curr_in = curr.p[axis_idx] <= cut_f;
                let prev_in = prev.p[axis_idx] <= cut_f;
                if curr_in {
                    if !prev_in {
                        let denom = (curr.p[axis_idx] - prev.p[axis_idx]).abs().max(1e-8);
                        let t = ((cut_f - prev.p[axis_idx]).abs() / denom).clamp(0.0, 1.0);
                        poly.push(lerp_v(prev, curr, t));
                    }
                    poly.push(curr);
                } else if prev_in {
                    let denom = (curr.p[axis_idx] - prev.p[axis_idx]).abs().max(1e-8);
                    let t = ((cut_f - prev.p[axis_idx]).abs() / denom).clamp(0.0, 1.0);
                    poly.push(lerp_v(prev, curr, t));
                }
            }
            if poly.len() >= 3 {
                let base = (out_pos.len() / 3) as u32;
                for v in &poly {
                    out_pos.extend_from_slice(&v.p);
                    out_norm.extend_from_slice(&v.n);
                    out_uv.extend_from_slice(&v.uv);
                }
                for k in 1..(poly.len() - 1) {
                    out_idx.push(base);
                    out_idx.push(base + k as u32);
                    out_idx.push(base + k as u32 + 1);
                }
            }
        }

        if out_idx.is_empty() {
            continue;
        }
        kept_any = true;

        let new_pos_acc = append_vec3_accessor_minmax(root, bin, &out_pos);
        let new_norm_acc = append_accessor(root, bin, &out_norm, 3, "VEC3", false);
        let new_uv_acc = append_accessor(root, bin, &out_uv, 2, "VEC2", false);
        let new_idx_acc = append_u32_index_accessor(root, bin, &out_idx);

        let prim = &mut root["meshes"][mesh_idx]["primitives"][pi];
        if let Some(attrs) = prim.get_mut("attributes").and_then(|v| v.as_object_mut()) {
            attrs.insert("POSITION".to_string(), json!(new_pos_acc));
            if norm_acc.is_some() {
                attrs.insert("NORMAL".to_string(), json!(new_norm_acc));
            }
            if uv_acc.is_some() {
                attrs.insert("TEXCOORD_0".to_string(), json!(new_uv_acc));
            }
            attrs.remove("TANGENT");
        }
        prim["indices"] = json!(new_idx_acc);
        // Make sliced shell material doubleSided so inner cut walls read solidly from every angle!
        if let Some(mat_i) = prim.get("material").and_then(|v| v.as_u64()) {
            if let Some(mobj) = root["materials"][mat_i as usize].as_object_mut() {
                mobj.insert("doubleSided".to_string(), json!(true));
            }
        }
    }
    Ok(kept_any)
}

fn read_acc_slice<'a>(
    root: &Value,
    bin: &'a [u8],
    acc_idx: usize,
) -> Result<(&'a [u8], usize, usize, u64)> {
    let acc = &root["accessors"][acc_idx];
    let bv_idx = acc["bufferView"]
        .as_u64()
        .ok_or_else(|| anyhow!("accessor {acc_idx} missing bufferView"))? as usize;
    let bv = &root["bufferViews"][bv_idx];
    let bv_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let count = acc["count"].as_u64().unwrap_or(0) as usize;
    let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let comp = acc["componentType"].as_u64().unwrap_or(5126);
    Ok((&bin[bv_off + acc_off..], count, stride, comp))
}

fn read_acc_f32_vec3(root: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<[f32; 3]>> {
    let (sl, count, stride, _) = read_acc_slice(root, bin, acc_idx)?;
    let step = if stride > 0 { stride } else { 12 };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        out.push([
            f32::from_le_bytes(sl[o..o + 4].try_into().unwrap()),
            f32::from_le_bytes(sl[o + 4..o + 8].try_into().unwrap()),
            f32::from_le_bytes(sl[o + 8..o + 12].try_into().unwrap()),
        ]);
    }
    Ok(out)
}

fn read_acc_f32_vec2(root: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<[f32; 2]>> {
    let (sl, count, stride, _) = read_acc_slice(root, bin, acc_idx)?;
    let step = if stride > 0 { stride } else { 8 };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        out.push([
            f32::from_le_bytes(sl[o..o + 4].try_into().unwrap()),
            f32::from_le_bytes(sl[o + 4..o + 8].try_into().unwrap()),
        ]);
    }
    Ok(out)
}

fn read_acc_indices(root: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<u32>> {
    let (sl, count, stride, comp) = read_acc_slice(root, bin, acc_idx)?;
    let mut out = Vec::with_capacity(count);
    match comp {
        5123 => {
            let step = if stride > 0 { stride } else { 2 };
            for i in 0..count {
                let o = i * step;
                out.push(u16::from_le_bytes(sl[o..o + 2].try_into().unwrap()) as u32);
            }
        }
        5125 => {
            let step = if stride > 0 { stride } else { 4 };
            for i in 0..count {
                let o = i * step;
                out.push(u32::from_le_bytes(sl[o..o + 4].try_into().unwrap()));
            }
        }
        5121 => {
            let step = if stride > 0 { stride } else { 1 };
            for i in 0..count {
                out.push(sl[i * step] as u32);
            }
        }
        other => bail!("unsupported index componentType {other}"),
    }
    Ok(out)
}

fn append_vec3_accessor_minmax(root: &mut Value, bin: &mut Vec<u8>, data: &[f32]) -> usize {
    let idx = append_accessor(root, bin, data, 3, "VEC3", false);
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for c in data.as_chunks::<3>().0 {
        for k in 0..3 {
            mn[k] = mn[k].min(c[k]);
            mx[k] = mx[k].max(c[k]);
        }
    }
    root["accessors"][idx]["min"] = json!(mn);
    root["accessors"][idx]["max"] = json!(mx);
    idx
}

fn append_u32_index_accessor(root: &mut Value, bin: &mut Vec<u8>, data: &[u32]) -> usize {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let byte_offset = bin.len();
    for &u in data {
        bin.extend_from_slice(&u.to_le_bytes());
    }
    let byte_length = bin.len() - byte_offset;
    let bv_idx = root["bufferViews"].as_array().unwrap().len();
    root["bufferViews"].as_array_mut().unwrap().push(json!({
        "buffer": 0,
        "byteOffset": byte_offset,
        "byteLength": byte_length
    }));
    let acc_idx = root["accessors"].as_array().unwrap().len();
    root["accessors"].as_array_mut().unwrap().push(json!({
        "bufferView": bv_idx,
        "componentType": 5125, // UNSIGNED_INT
        "count": data.len(),
        "type": "SCALAR"
    }));
    acc_idx
}

/// Generate 4 posed GLBs (`closed`, `open`, `cutaway`, `exploded`) and render a 2x2 studio sheet
/// via `jolteon` (Apple Metal 3) if installed.
pub fn render_4state_preview_sheet(
    input_glb: &Path,
    solved: &SolvedBlueprint,
    out_dir: &Path,
    tile_res: u32,
) -> Result<PreviewSheetReport> {
    std::fs::create_dir_all(out_dir)?;
    let closed_glb = out_dir.join("state_closed.glb");
    let open_glb = out_dir.join("state_open.glb");
    let cutaway_glb = out_dir.join("state_cutaway.glb");
    let exploded_glb = out_dir.join("state_exploded.glb");

    std::fs::copy(input_glb, &closed_glb)?;
    export_posed_glb(input_glb, solved, "open", &open_glb)?;
    export_posed_glb(input_glb, solved, "section", &cutaway_glb)?;
    export_posed_glb(input_glb, solved, "exploded", &exploded_glb)?;

    let sheet_png = out_dir.join("preview_4state_sheet.png");
    let has_jolteon = Command::new("jolteon").arg("--version").output().is_ok();
    if !has_jolteon {
        return Ok(PreviewSheetReport {
            sheet_png: String::new(),
            closed_glb: closed_glb.display().to_string(),
            open_glb: open_glb.display().to_string(),
            cutaway_glb: cutaway_glb.display().to_string(),
            exploded_glb: exploded_glb.display().to_string(),
            jolteon_used: false,
        });
    }

    let states = [
        ("closed", &closed_glb),
        ("open", &open_glb),
        ("cutaway", &cutaway_glb),
        ("exploded", &exploded_glb),
    ];
    let mut tile_imgs = Vec::new();
    let res_arg = format!("{tile_res}x{tile_res}");

    for (label, glb) in &states {
        let png = out_dir.join(format!("tile_{label}.png"));
        let status = Command::new("jolteon")
            .args([
                "render",
                &glb.display().to_string(),
                "--backend",
                "gpu",
                "--mode",
                "fast",
                "--no-strict",
                "--res",
                &res_arg,
                "--out",
                &png.display().to_string(),
            ])
            .status()
            .with_context(|| format!("running jolteon on {:?}", glb))?;
        if !status.success() {
            return Err(anyhow!("jolteon render failed on {:?}", glb));
        }
        let im = image::open(&png)?.to_rgb8();
        tile_imgs.push(im);
    }

    let mut sheet = image::RgbImage::new(tile_res * 2, tile_res * 2);
    let offsets = [(0, 0), (tile_res, 0), (0, tile_res), (tile_res, tile_res)];
    for (im, (ox, oy)) in tile_imgs.iter().zip(offsets.iter()) {
        for y in 0..tile_res.min(im.height()) {
            for x in 0..tile_res.min(im.width()) {
                sheet.put_pixel(ox + x, oy + y, *im.get_pixel(x, y));
            }
        }
    }
    sheet.save(&sheet_png)?;

    Ok(PreviewSheetReport {
        sheet_png: sheet_png.display().to_string(),
        closed_glb: closed_glb.display().to_string(),
        open_glb: open_glb.display().to_string(),
        cutaway_glb: cutaway_glb.display().to_string(),
        exploded_glb: exploded_glb.display().to_string(),
        jolteon_used: true,
    })
}
