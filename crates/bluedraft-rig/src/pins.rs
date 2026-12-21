//! Phase 5.2 Deforming Triangle Surface Pins (`bind_surface_pins` / `eval_surface_pins`).
//! Ported and generalized from Companion's `webbing.ts`: binds rigid hardware/badges to a
//! deforming mesh triangle with a singularity-free barycentric tangent frame (surviving vertical
//! normals), optional independent 2nd-order damped hanging swing, and explicit remesh invalidation.

use crate::crypto::sha256_canonical;
use crate::types::{
    align_hemisphere, round_dp, round_quat, round_vec3, LocalTrs, SURFACE_PINS_EVAL_SCHEMA,
    SURFACE_PINS_SCHEMA,
};
use glam::{DMat3, DQuat, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Deserialize)]
struct PinBindRequest {
    id: String,
    world_pos: [f64; 3],
    #[serde(default = "default_quat")]
    world_rot: [f64; 4],
    #[serde(default)]
    swing_length_m: Option<f64>,
    #[serde(default)]
    swing_damping: Option<f64>,
    #[serde(default)]
    swing_axis_local: Option<[f64; 3]>,
}

fn default_quat() -> [f64; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SwingParams {
    length_m: f64,
    damping: f64,
    axis_local: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BoundPin {
    id: String,
    triangle: usize,
    bary: [f64; 3],
    local_offset_pos: [f64; 3],
    local_offset_rot: [f64; 4],
    bind_distance_m: f64,
    #[serde(default)]
    swing: Option<SwingParams>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SurfacePinsBinding {
    schema: String,
    mesh_revision: String,
    topology_digest: String,
    vertex_count: usize,
    triangle_count: usize,
    pins: Vec<BoundPin>,
}

#[derive(Debug, Clone, Deserialize)]
struct DeformedFrame {
    time_s: f64,
    vertices: Vec<[f64; 3]>,
    #[serde(default)]
    triangles: Option<Vec<[usize; 3]>>,
}

fn closest_point_on_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> (DVec3, [f64; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3).max(1e-12);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6).max(1e-12);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-12);
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc).max(1e-12);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (a * u + b * v + c * w, [u, v, w])
}

/// Singularity-free orthonormal basis built purely from triangle edge (a->b) and face normal.
/// Works seamlessly even when the normal passes directly through vertical +/-Y!
fn triangle_surface_frame(a: DVec3, b: DVec3, c: DVec3, bary: [f64; 3]) -> Option<LocalTrs> {
    let edge = b - a;
    let normal_raw = edge.cross(c - a);
    if edge.length_squared() < 1e-12 || normal_raw.length_squared() < 1e-14 {
        return None;
    }
    let tangent = edge.normalize();
    let normal = normal_raw.normalize();
    let bitangent = normal.cross(tangent).normalize();
    let rot_mat = DMat3::from_cols(tangent, bitangent, normal);
    let q = DQuat::from_mat3(&rot_mat).normalize();
    let pos = a * bary[0] + b * bary[1] + c * bary[2];
    Some(LocalTrs {
        t: pos,
        r: q,
        s: DVec3::ONE,
    })
}

fn topology_digest(vertex_count: usize, triangles: &[[usize; 3]]) -> String {
    sha256_canonical(&json!({
        "vertex_count": vertex_count,
        "triangles": triangles,
    }))
}

pub fn run_bind_surface_pins(request: &Value) -> Result<Value, String> {
    let mesh_revision = request
        .get("mesh_revision")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "bind_surface_pins requires non-empty 'mesh_revision'".to_string())?
        .to_string();
    let verts: Vec<[f64; 3]> = serde_json::from_value(
        request
            .get("vertices")
            .cloned()
            .ok_or_else(|| "bind_surface_pins missing 'vertices'".to_string())?,
    )
    .map_err(|e| format!("invalid vertices: {e}"))?;
    let tris: Vec<[usize; 3]> = serde_json::from_value(
        request
            .get("triangles")
            .cloned()
            .ok_or_else(|| "bind_surface_pins missing 'triangles'".to_string())?,
    )
    .map_err(|e| format!("invalid triangles: {e}"))?;
    let pins_req: Vec<PinBindRequest> = serde_json::from_value(
        request
            .get("pins")
            .cloned()
            .ok_or_else(|| "bind_surface_pins missing 'pins'".to_string())?,
    )
    .map_err(|e| format!("invalid pins: {e}"))?;

    if verts.is_empty() || tris.is_empty() {
        return Err("mesh must contain non-empty vertices and triangles".into());
    }
    for &[i0, i1, i2] in &tris {
        if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
            return Err("triangle index out of vertex range".into());
        }
    }

    let mut bound = Vec::with_capacity(pins_req.len());
    for pr in pins_req {
        let p = DVec3::from_array(pr.world_pos);
        let q = DQuat::from_xyzw(pr.world_rot[0], pr.world_rot[1], pr.world_rot[2], pr.world_rot[3]).normalize();
        let mut best_dist2 = f64::INFINITY;
        let mut best_tri = 0usize;
        let mut best_bary = [1.0, 0.0, 0.0];
        let mut best_frame = None;

        for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
            let a = DVec3::from_array(verts[i0]);
            let b = DVec3::from_array(verts[i1]);
            let c = DVec3::from_array(verts[i2]);
            let (cp, bary) = closest_point_on_triangle(p, a, b, c);
            let d2 = (p - cp).length_squared();
            if d2 < best_dist2 {
                if let Some(frame) = triangle_surface_frame(a, b, c, bary) {
                    best_dist2 = d2;
                    best_tri = ti;
                    best_bary = bary;
                    best_frame = Some(frame);
                }
            }
        }
        let frame = best_frame.ok_or_else(|| format!("no non-degenerate triangle for pin '{}'", pr.id))?;
        let world_pin = LocalTrs {
            t: p,
            r: q,
            s: DVec3::ONE,
        };
        let rel = frame.inverse_rigid().compose(world_pin);
        let swing = pr.swing_length_m.filter(|&l| l.is_finite() && l > 1e-3).map(|l| {
            let ax = pr
                .swing_axis_local
                .map(DVec3::from_array)
                .unwrap_or(DVec3::X)
                .normalize_or_zero();
            SwingParams {
                length_m: l,
                damping: pr.swing_damping.unwrap_or(0.22).clamp(0.02, 5.0),
                axis_local: if ax.length_squared() > 0.5 { ax.to_array() } else { [1.0, 0.0, 0.0] },
            }
        });

        bound.push(BoundPin {
            id: pr.id,
            triangle: best_tri,
            bary: [
                round_dp(best_bary[0], 6),
                round_dp(best_bary[1], 6),
                round_dp(best_bary[2], 6),
            ],
            local_offset_pos: round_vec3(rel.t, 6),
            local_offset_rot: round_quat(rel.r, 6),
            bind_distance_m: round_dp(best_dist2.sqrt(), 6),
            swing,
        });
    }

    let binding = SurfacePinsBinding {
        schema: SURFACE_PINS_SCHEMA.to_string(),
        mesh_revision,
        topology_digest: topology_digest(verts.len(), &tris),
        vertex_count: verts.len(),
        triangle_count: tris.len(),
        pins: bound,
    };
    serde_json::to_value(&binding).map_err(|e| e.to_string())
}

pub fn run_eval_surface_pins(request: &Value) -> Result<Value, String> {
    let mesh_revision = request
        .get("mesh_revision")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "eval_surface_pins requires 'mesh_revision'".to_string())?;
    let binding: SurfacePinsBinding = serde_json::from_value(
        request
            .get("binding")
            .cloned()
            .ok_or_else(|| "eval_surface_pins missing 'binding'".to_string())?,
    )
    .map_err(|e| format!("invalid binding: {e}"))?;
    let tris: Vec<[usize; 3]> = serde_json::from_value(
        request
            .get("triangles")
            .cloned()
            .ok_or_else(|| "eval_surface_pins missing 'triangles'".to_string())?,
    )
    .map_err(|e| format!("invalid triangles: {e}"))?;
    let frames: Vec<DeformedFrame> = serde_json::from_value(
        request
            .get("frames")
            .cloned()
            .ok_or_else(|| "eval_surface_pins missing 'frames'".to_string())?,
    )
    .map_err(|e| format!("invalid frames: {e}"))?;

    // Strict remesh / revision invalidation gate (PLAN.md 5.2: remesh invalidates obsolete pin explicitly!)
    if mesh_revision != binding.mesh_revision {
        return Ok(json!({
            "schema": SURFACE_PINS_EVAL_SCHEMA,
            "status": "invalidated",
            "invalidation_reason": "mesh_revision_mismatch",
            "expected_mesh_revision": binding.mesh_revision,
            "actual_mesh_revision": mesh_revision,
            "tracks": [],
        }));
    }
    if frames.is_empty() {
        return Ok(json!({
            "schema": SURFACE_PINS_EVAL_SCHEMA,
            "status": "ok",
            "invalidation_reason": null,
            "tracks": [],
        }));
    }
    let actual_vcount = frames[0].vertices.len();
    let actual_topo = topology_digest(actual_vcount, &tris);
    if actual_vcount != binding.vertex_count
        || tris.len() != binding.triangle_count
        || actual_topo != binding.topology_digest
    {
        return Ok(json!({
            "schema": SURFACE_PINS_EVAL_SCHEMA,
            "status": "invalidated",
            "invalidation_reason": "topology_mismatch",
            "expected_topology_digest": binding.topology_digest,
            "actual_topology_digest": actual_topo,
            "tracks": [],
        }));
    }

    let gravity = request
        .get("gravity")
        .and_then(|v| serde_json::from_value::<[f64; 3]>(v.clone()).ok())
        .map(DVec3::from_array)
        .unwrap_or(DVec3::new(0.0, -9.81, 0.0));

    let nf = frames.len();
    let times: Vec<f64> = frames.iter().map(|f| round_dp(f.time_s, 6)).collect();
    let mut tracks = Vec::new();

    for pin in &binding.pins {
        if pin.triangle >= tris.len() {
            return Ok(json!({
                "schema": SURFACE_PINS_EVAL_SCHEMA,
                "status": "invalidated",
                "invalidation_reason": "triangle_out_of_range",
                "tracks": [],
            }));
        }
        let [i0, i1, i2] = tris[pin.triangle];
        let rel = LocalTrs {
            t: DVec3::from_array(pin.local_offset_pos),
            r: DQuat::from_xyzw(
                pin.local_offset_rot[0],
                pin.local_offset_rot[1],
                pin.local_offset_rot[2],
                pin.local_offset_rot[3],
            )
            .normalize(),
            s: DVec3::ONE,
        };

        let mut pos_vals = Vec::with_capacity(nf);
        let mut rot_vals = Vec::with_capacity(nf);
        let mut prev_pos: Option<DVec3> = None;
        let mut prev_vel = DVec3::ZERO;
        let mut prev_q: Option<DQuat> = None;
        let mut swing_theta = 0.0f64;
        let mut swing_omega = 0.0f64;

        for fi in 0..nf {
            if let Some(ref f_tris) = frames[fi].triangles {
                if topology_digest(frames[fi].vertices.len(), f_tris) != binding.topology_digest {
                    return Ok(json!({
                        "schema": SURFACE_PINS_EVAL_SCHEMA,
                        "status": "invalidated",
                        "invalidation_reason": "mid_sequence_topology_mismatch",
                        "tracks": [],
                    }));
                }
            }
            if frames[fi].vertices.len() != binding.vertex_count {
                return Ok(json!({
                    "schema": SURFACE_PINS_EVAL_SCHEMA,
                    "status": "invalidated",
                    "invalidation_reason": "vertex_count_mismatch",
                    "tracks": [],
                }));
            }
            let a = DVec3::from_array(frames[fi].vertices[i0]);
            let b = DVec3::from_array(frames[fi].vertices[i1]);
            let c = DVec3::from_array(frames[fi].vertices[i2]);
            let Some(frame) = triangle_surface_frame(a, b, c, pin.bary) else {
                return Ok(json!({
                    "schema": SURFACE_PINS_EVAL_SCHEMA,
                    "status": "invalidated",
                    "invalidation_reason": "degenerate_triangle",
                    "tracks": [],
                }));
            };
            let mut world_tf = frame.compose(rel);

            // Optional independent damped pendulum swing for hanging hardware (badge/clip/charm)
            if let Some(ref sw) = pin.swing {
                let dt = if fi > 0 {
                    (frames[fi].time_s - frames[fi - 1].time_s).max(1e-4)
                } else {
                    1.0 / 30.0
                };
                let vel = prev_pos.map_or(DVec3::ZERO, |p0| (world_tf.t - p0) / dt);
                let accel = (vel - prev_vel) / dt;
                prev_vel = vel;
                let g_mag = gravity.length().max(0.1);
                let omega0_sq = g_mag / sw.length_m.max(0.01);
                let ax_l = DVec3::from_array(sw.axis_local).normalize_or_zero();
                let ax_w = (world_tf.r * ax_l).normalize_or_zero();
                // Tangential inertial forcing perpendicular to gravity and swing axis
                let swing_dir = ax_w.cross(gravity.normalize_or_zero()).normalize_or_zero();
                let a_drive = -accel.dot(swing_dir) / sw.length_m.max(0.01);
                let sub_dt = dt / 6.0;
                for _ in 0..6 {
                    let alpha = -omega0_sq * swing_theta.sin() - sw.damping * swing_omega + a_drive;
                    swing_omega += alpha * sub_dt;
                    swing_theta = (swing_theta + swing_omega * sub_dt).clamp(-1.35, 1.35);
                }
                world_tf.r = (world_tf.r * DQuat::from_axis_angle(ax_l, swing_theta)).normalize();
            }
            prev_pos = Some(world_tf.t);
            let q = match prev_q {
                Some(pq) => align_hemisphere(world_tf.r, pq),
                None => world_tf.r.normalize(),
            };
            prev_q = Some(q);
            pos_vals.push(round_vec3(world_tf.t, 6).to_vec());
            rot_vals.push(round_quat(q, 6).to_vec());
        }

        tracks.push(json!({
            "node": pin.id,
            "path": "translation",
            "times": times,
            "values": pos_vals,
        }));
        tracks.push(json!({
            "node": pin.id,
            "path": "rotation",
            "times": times,
            "values": rot_vals,
        }));
    }

    Ok(json!({
        "schema": SURFACE_PINS_EVAL_SCHEMA,
        "status": "ok",
        "invalidation_reason": null,
        "mesh_revision": binding.mesh_revision,
        "topology_digest": binding.topology_digest,
        "tracks": tracks,
    }))
}
