//! Append-only glTF performances. The source BIN, including UVs, skins and
//! images, remains an exact prefix. Animation targets resolve by node index,
//! never by partial name or by order in a model-supplied list.
use crate::sample::AnimatedGlb;
use anyhow::{bail, ensure, Context, Result};
use gltf::binary::Glb;
use serde_json::{json, Value};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

/// Extract a stable binding table for this revision of the embedded asset.
pub fn inventory(bytes: &[u8]) -> Result<Value> {
    let parsed = AnimatedGlb::parse(bytes)?;
    let g = Glb::from_slice(bytes)?;
    let doc: Value = serde_json::from_slice(&g.json)?;
    let nodes = doc["nodes"].as_array().context("missing nodes")?;
    ensure!(nodes.len() <= 65535, "too many nodes");
    let mut parent = vec![None; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        if let Some(children) = n["children"].as_array() {
            for c in children {
                let slot = parent
                    .get_mut(c.as_u64().context("invalid child")? as usize)
                    .context("unknown child")?;
                ensure!(slot.replace(i).is_none(), "multiple parents");
            }
        }
    }
    let mut rows = Vec::new();
    for (i, n) in nodes.iter().enumerate() {
        let mut r = json!({"id":format!("n{i}"),"parent":parent[i].map(|p|format!("n{p}")),
                 "translation":[0,0,0],"rotation":[0,0,0,1],"scale":[1,1,1]});
        for key in [
            "translation",
            "rotation",
            "scale",
            "name",
            "matrix",
            "mesh",
            "skin",
        ] {
            if let Some(v) = n.get(key) {
                r[key] = v.clone()
            }
        }
        rows.push(r)
    }
    Ok(json!({"nodes":rows,"clips":parsed.clips()}))
}

/// Geometry for local rig inference. Mesh bounds are calculated from positions,
/// never from user-authored bounding boxes or object names. Keep the sample
/// bounded even if the same primitive occurs in many instances.
pub fn geometry_inventory(bytes: &[u8], mut inv: Value) -> Result<Value> {
    let rows = inv["nodes"].as_array_mut().context("missing rig")?;
    ensure!(rows.len() <= 128, "choose an actor of up to 128 nodes");
    let g = Glb::from_slice(bytes)?;
    let doc = crate::gltf_input::resolve_sources(serde_json::from_slice(&g.json)?)?;
    let bin = g.bin.as_deref().context("expected embedded geometry")?;
    let mut total = 0usize;
    for n in doc.nodes() {
        let row = &mut rows[n.index()];
        row.as_object_mut().unwrap().remove("name");
        ensure!(
            row["matrix"].is_null(),
            "convert matrix nodes to TRS before directing"
        );
        let Some(mesh) = n.mesh() else { continue };
        let mut points = Vec::with_capacity(4096);
        let mut lo = glam::Vec3::splat(f32::INFINITY);
        let mut hi = -lo;
        let mut seen = 0usize;
        let mut rng = 0x456d_f134_u32;
        for prim in mesh.primitives() {
            let positions = prim
                .reader(|b| (b.index() == 0).then_some(bin))
                .read_positions()
                .context("mesh needs positions")?;
            ensure!(
                positions.len() <= 3_000_000 - total,
                "rig inspection vertex budget exceeded"
            );
            total += positions.len();
            for xyz in positions {
                let p = glam::Vec3::from_array(xyz);
                ensure!(p.is_finite(), "non-finite position");
                lo = lo.min(p);
                hi = hi.max(p);
                seen += 1;
                if seen <= 4096 {
                    points.push(xyz);
                } else {
                    rng ^= rng << 13;
                    rng ^= rng >> 17;
                    rng ^= rng << 5;
                    let k = rng as usize % seen;
                    if k < points.len() {
                        points[k] = xyz;
                    }
                }
            }
        }
        ensure!(!points.is_empty(), "empty geometry");
        row["bounds_min"] = json!(lo.to_array());
        row["bounds_max"] = json!(hi.to_array());
        row["vertices"] = json!(points);
    }
    Ok(inv)
}

/// A pinned model is one actor. Add a neutral transform only when the default
/// scene has several roots. Existing indices, node TRS, clips and the BIN survive.
pub fn stage_actor(bytes: &[u8]) -> Result<Option<Vec<u8>>> {
    let mut g = Glb::from_slice(bytes)?;
    let mut doc: Value = serde_json::from_slice(&g.json)?;
    let scenes = doc["scenes"].as_array().context("a scene is required")?;
    ensure!(
        scenes.len() == 1,
        "select one scene before binding a performance"
    );
    let roots = scenes[0]["nodes"]
        .as_array()
        .context("scene roots required")?
        .clone();
    let nodes = doc["nodes"].as_array_mut().context("missing nodes")?;
    ensure!(!roots.is_empty() && nodes.len() <= 65535, "invalid actor");
    let mut seen = HashSet::new();
    let mut todo = roots.clone();
    while let Some(r) = todo.pop() {
        let idx = r.as_u64().context("invalid node index")? as usize;
        let n = nodes.get(idx).context("missing scene node")?;
        ensure!(seen.insert(idx), "ambiguous node ownership");
        if let Some(c) = n["children"].as_array() {
            todo.extend_from_slice(c)
        }
    }
    ensure!(
        seen.len() == nodes.len(),
        "unused nodes make the rig ambiguous"
    );
    if roots.len() == 1 {
        return Ok(None);
    }
    let idx = nodes.len();
    nodes.push(json!({"children":roots}));
    doc["scenes"][0]["nodes"] = json!([idx]);
    g.json = Cow::Owned(serde_json::to_vec(&doc)?);
    Ok(Some(g.to_vec()?))
}

struct Writer {
    doc: Value,
    bin: Vec<u8>,
}
impl Writer {
    fn add(&mut self, key: &str, v: Value) -> Result<usize> {
        let list = self
            .doc
            .as_object_mut()
            .context("missing gltf")?
            .entry(key)
            .or_insert_with(|| json!([]))
            .as_array_mut()
            .context("bad table")?;
        list.push(v);
        Ok(list.len() - 1)
    }
    fn accessor(&mut self, values: &[f32], kind: &str, width: usize, times: bool) -> Result<usize> {
        ensure!(
            !values.is_empty() && values.len() % width == 0 && values.iter().all(|x| x.is_finite()),
            "invalid track data"
        );
        ensure!(
            self.bin.len() + values.len() * 4 <= 256 * 1024 * 1024,
            "performance buffer limit"
        );
        while self.bin.len() % 4 != 0 {
            self.bin.push(0)
        }
        let offset = self.bin.len();
        self.bin.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        let view = self.add(
            "bufferViews",
            json!({"buffer":0,"byteOffset":offset,"byteLength":values.len()*4}),
        )?;
        let mut a =
            json!({"bufferView":view,"componentType":5126,"type":kind,"count":values.len()/width});
        if times {
            ensure!(
                values[0] >= 0. && values.windows(2).all(|w| w[1] > w[0]),
                "clock collapses at glTF precision"
            );
            a["min"] = json!([values[0]]);
            a["max"] = json!([values.last().unwrap()]);
        }
        self.add("accessors", a)
    }
    fn append(&mut self, clip: Value) -> Result<()> {
        let name = clip["name"].as_str().context("unnamed clip")?;
        ensure!(
            !name.trim().is_empty()
                && name.trim() == name
                && name.len() <= 160
                && !name.chars().any(char::is_control),
            "invalid clip name"
        );
        ensure!(
            !self.doc["animations"]
                .as_array()
                .is_some_and(|aa| aa.iter().any(|a| a["name"] == name)),
            "duplicate clip {name}"
        );
        self.add("animations", clip)?;
        Ok(())
    }
    fn tracks(
        &mut self,
        take: &Value,
        ids: &HashMap<String, usize>,
        clock: &[[f64; 2]],
    ) -> Result<()> {
        let mut channels = vec![];
        let mut samplers = vec![];
        let mut seen = HashSet::new();
        for row in take["tracks"].as_array().context("missing tracks")? {
            let id = row["node"].as_str().context("missing target")?;
            let node = *ids.get(id).context("unbound target")?;
            ensure!(
                self.doc["nodes"][node].get("matrix").is_none(),
                "matrix target {id} requires TRS conversion"
            );
            let path = row["path"].as_str().context("missing path")?;
            let (kind, width) = match path {
                "translation" | "scale" => ("VEC3", 3),
                "rotation" => ("VEC4", 4),
                _ => bail!("unknown track {path}"),
            };
            ensure!(seen.insert((node, path)), "duplicate target {id}/{path}");
            let mut times: Vec<f32> = serde_json::from_value(row["times"].clone())?;
            if !clock.is_empty() {
                // Each knot must already have a pose. Thus changing pace cannot
                // replace a corner by an interpolated chord across that corner.
                for &[source, _] in clock {
                    ensure!(
                        times.iter().any(|t| (*t as f64 - source).abs() < 1e-5),
                        "timing knot missing from solved pose stream"
                    );
                }
                for t in &mut times {
                    let x = *t as f64;
                    let k = clock
                        .partition_point(|p| p[0] < x)
                        .clamp(1, clock.len() - 1);
                    let [a, u] = clock[k - 1];
                    let [b, v] = clock[k];
                    if a != u || b != v {
                        *t = (if (x - b).abs() < 1e-6 {
                            v
                        } else if (x - a).abs() < 1e-6 {
                            u
                        } else {
                            u + (x - a) * (v - u) / (b - a)
                        }) as f32;
                    }
                }
                ensure!(
                    times.windows(2).all(|w| w[0] < w[1]),
                    "retimed keys collide"
                );
            }
            let values: Vec<Vec<f32>> = serde_json::from_value(row["values"].clone())?;
            ensure!(
                times.len() == values.len() && values.iter().all(|v| v.len() == width),
                "mismatched tracks"
            );
            if width == 4 {
                ensure!(
                    values
                        .iter()
                        .all(|q| (q.iter().map(|x| x * x).sum::<f32>() - 1.).abs() < 0.0001),
                    "invalid quaternion"
                )
            }
            let input = self.accessor(&times, "SCALAR", 1, true)?;
            let output = self.accessor(&values.concat(), kind, width, false)?;
            channels.push(json!({"sampler":samplers.len(),"target":{"node":node,"path":path}}));
            samplers.push(json!({"input":input,"output":output,"interpolation":"LINEAR"}));
        }
        ensure!(!channels.is_empty(), "empty take");
        self.append(json!({"name":take["id"],"samplers":samplers,"channels":channels}))
    }
    // An affine change of clock keeps STEP boundaries and the exact shape
    // of cubic segments. glTF stores tangents as derivatives per second.
    fn retime(&mut self, bytes: &[u8], request: &Value) -> Result<()> {
        let name = request["clip"].as_str().context("name a clip")?;
        let num = |k: &str, default: f64| -> Result<f64> {
            match request.get(k) {
                Some(x) => x.as_f64().context("bad clock"),
                None => Ok(default),
            }
        };
        let (speed, start) = (num("speed", 1.)?, num("start_s", 0.)?);
        ensure!(
            (0.01..=100.).contains(&speed) && (0.0..=3600.).contains(&start),
            "invalid clip clock"
        );
        let mut ids = self.doc["animations"]
            .as_array()
            .context("no clips")?
            .iter()
            .enumerate()
            .filter(|(_, a)| a["name"] == name);
        let (index, anim) = ids.next().context("unknown clip")?;
        ensure!(ids.next().is_none(), "ambiguous clip");
        let mut anim = anim.clone();
        anim["name"] = request["id"].clone();
        let g = gltf::Gltf::from_slice_without_validation(bytes)?;
        let data = g.blob.as_deref().context("no buffer")?;
        let mut read_inputs = HashMap::new();
        for ch in g
            .document
            .animations()
            .nth(index)
            .context("invalid clip")?
            .channels()
        {
            let s = ch.sampler();
            let reader = ch.reader(|b| (b.index() == 0).then_some(data));
            if !read_inputs.contains_key(&s.input().index()) {
                let times: Vec<_> = reader
                    .read_inputs()
                    .context("invalid key times")?
                    .map(|t| (start + t as f64 / speed) as f32)
                    .collect();
                let input = self.accessor(&times, "SCALAR", 1, true)?;
                read_inputs.insert(s.input().index(), input);
            }
            let sampler = &mut anim["samplers"][s.index()];
            sampler["input"] = json!(read_inputs[&s.input().index()]);
            if s.interpolation() != gltf::animation::Interpolation::CubicSpline || speed == 1. {
                continue;
            }
            use gltf::animation::util::ReadOutputs::*;
            let (mut values, kind, width): (Vec<f32>, _, _) =
                match reader.read_outputs().context("invalid cubic keys")? {
                    Translations(it) | Scales(it) => (it.flatten().collect(), "VEC3", 3),
                    Rotations(it) => (it.into_f32().flatten().collect(), "VEC4", 4),
                    MorphTargetWeights(it) => (it.into_f32().collect(), "SCALAR", 1),
                };
            let n = s.input().count() * 3;
            ensure!(
                n > 0 && !values.is_empty() && values.len() % n == 0,
                "bad cubic stride"
            );
            let stride = values.len() / n;
            for (i, x) in values.iter_mut().enumerate() {
                if i / stride % 3 != 1 {
                    *x *= speed as f32
                }
            }
            sampler["output"] = json!(self.accessor(&values, kind, width, false)?);
        }
        self.append(anim)
    }
}

/// Bind generated takes only to the caller's exact, checked rest frames.
pub fn compose(bytes: &[u8], request: &Value, takes: Option<&[Value]>) -> Result<Vec<u8>> {
    let inventory = inventory(bytes)?;
    let mut g = Glb::from_slice(bytes)?;
    let mut w = Writer {
        doc: serde_json::from_slice(&g.json)?,
        bin: g.bin.take().context("no BIN")?.into_owned(),
    };
    if let Some(takes) = takes {
        let actual = inventory["nodes"].as_array().unwrap();
        let declared = request["rig"]["nodes"].as_array().context("no nodes")?;
        ensure!(
            actual.len() == declared.len() && !takes.is_empty(),
            "mismatched rig or empty performance"
        );
        let mut ids = HashMap::new();
        for (i, (a, d)) in actual.iter().zip(declared).enumerate() {
            for k in ["id", "parent", "translation", "rotation", "scale", "matrix"] {
                ensure!(a[k] == d[k], "stale rig binding on node {i}, {k}")
            }
            ensure!(
                a.get("matrix").is_none(),
                "matrix rig requires TRS conversion"
            );
            ids.insert(a["id"].as_str().unwrap().to_owned(), i);
        }
        let mut clock = Vec::new();
        if let Some(profile) = request.get("timing_anchors") {
            clock = serde_json::from_value::<Vec<[f64; 2]>>(profile.clone())?;
            let end = request["duration_s"]
                .as_f64()
                .context("duration required")?;
            ensure!(
                (2..=65).contains(&clock.len())
                    && clock[0] == [0.0; 2]
                    && clock.last() == Some(&[end; 2])
                    && clock.windows(2).all(|w| {
                        let a = w[1][0] - w[0][0];
                        let b = w[1][1] - w[0][1];
                        a >= 0.08 && b >= 0.08 && (0.25..=4.).contains(&(b / a))
                    }),
                "invalid performance timing"
            );
            // Retiming an independent actor only. A moving frame, a timed
            // contact or a swept clearance needs a fresh world solve.
            ensure!(
                ["locks", "clearance_pairs"]
                    .iter()
                    .all(|k| request[*k].as_array().is_none_or(Vec::is_empty))
                    && request["parent_motion"]
                        .as_array()
                        .is_none_or(|keys| keys.windows(2).all(|w| [
                            "translation",
                            "rotation",
                            "scale"
                        ]
                        .iter()
                        .all(|k| w[0][k] == w[1][k]))),
                "retiming requires a stationary frame without external locks"
            );
        }
        for take in takes {
            w.tracks(take, &ids, &clock)?
        }
    } else {
        w.retime(bytes, request)?
    }
    w.doc["buffers"][0]["byteLength"] = json!(w.bin.len());
    g.json = Cow::Owned(serde_json::to_vec(&w.doc)?);
    g.bin = Some(Cow::Owned(w.bin));
    let out = g.to_vec()?;
    AnimatedGlb::parse(&out)?;
    Ok(out)
}

/// Sample the picked original triangle from the real, deformed GLB. Transport
/// only three corners per frame to the pin kernel instead of a whole mesh.
pub fn surface_track(
    bytes: &[u8],
    req: &Value,
    run: impl Fn(&Value) -> Result<Value, String>,
) -> Result<Value> {
    use glam::{DMat3, DQuat, DVec3};
    let source = crate::digest::sha256_hex(bytes);
    ensure!(
        req["revision"] == source,
        "surface revision changed; select the attachment again"
    );
    let clip = req["clip"].as_str().context("name a clip")?;
    let node = req["node"]
        .as_str()
        .and_then(|s| s.strip_prefix('n'))
        .and_then(|x| x.parse::<usize>().ok())
        .context("node id required")?;
    ensure!(req["node"] == format!("n{node}"), "invalid node id");
    let triangle = req["triangle"].as_u64().context("triangle required")? as usize;
    let bary: [f64; 3] = serde_json::from_value(req["bary"].clone())?;
    ensure!(
        bary.iter().all(|x| *x >= 0.) && (bary.iter().sum::<f64>() - 1.).abs() < 1e-8,
        "invalid anchor"
    );
    let seconds = req["duration_s"].as_f64().context("duration required")?;
    ensure!((0.1..=15.).contains(&seconds), "invalid duration");
    let steps = (seconds * 48.).round() as usize;
    ensure!(
        (steps as f64 / 48. - seconds).abs() < 1e-7,
        "use the Film clock"
    );
    let parsed = AnimatedGlb::parse(bytes)?;
    let choices = parsed
        .clips()
        .into_iter()
        .filter(|c| c.name.as_deref() == Some(clip))
        .collect::<Vec<_>>();
    ensure!(choices.len() == 1, "ambiguous or missing clip");
    let sampler = parsed.into_sampler(choices[0].index)?;
    let mut skip = sampler.active_scene_node_flags();
    ensure!(skip.get(node) == Some(&true), "inactive node");
    skip.fill(true);
    skip[node] = false;
    let mut frames = Vec::with_capacity(steps + 1);
    let mut centres = Vec::with_capacity(steps + 1);
    let mut facing = DVec3::Z;
    let mut pin = None;
    let mut indices = None;
    for i in 0..=steps {
        let t = i as f64 / 48.;
        let mut ms =
            sampler.sample_world_meshes(t.min(choices[0].duration_s as f64), Some(&skip))?;
        let m = ms.pop().context("missing triangle mesh")?;
        ensure!(
            m.node_index == node && ms.is_empty() && m.unsupported_primitives.is_empty(),
            "unsupported attachment surface"
        );
        ensure!(
            m.mesh.verts.len() <= 100_000,
            "attachment surface too large"
        );
        let id = *m.mesh.tris.get(triangle).context("unknown triangle")?;
        ensure!(
            id == *indices.get_or_insert(id),
            "triangle winding or topology changed"
        );
        let [a, b, c] = id.map(|v| m.mesh.verts[v]);
        let normal = (b - a)
            .cross(c - a)
            .try_normalize()
            .context("collapsed surface")?;
        let points = [a, b, c].map(|x| x.to_array());
        centres.push(a * bary[0] + b * bary[1] + c * bary[2]);
        if i == 0 {
            facing = normal;
            let x = DVec3::Y
                .cross(normal)
                .try_normalize()
                .unwrap_or_else(|| (b - a).normalize());
            let q = DQuat::from_mat3(&DMat3::from_cols(x, normal.cross(x), normal));
            let p = a * bary[0] + b * bary[1] + c * bary[2];
            let descr =
                json!({"id":"attachment","world_pos":p.to_array(),"world_rot":q.to_array()});
            pin=Some(run(&json!({"op":"bind_surface_pins","mesh_revision":source,"triangles":[[0,1,2]],"vertices":points,"pins":[descr]})).map_err(anyhow::Error::msg)?);
        }
        frames.push(json!({"time_s":t,"vertices":points}));
    }
    let mut output = run(
        &json!({"op":"eval_surface_pins","mesh_revision":source,"binding":pin,"triangles":[[0,1,2]],"frames":frames}),
    )
    .map_err(anyhow::Error::msg)?;
    ensure!(output["status"] == "ok", "attachment became invalid");
    if let Some(value) = req.get("swing_length_m") {
        let len = value.as_f64().context("invalid length")?;
        ensure!((0.01..=2.).contains(&len), "invalid pendulum length");
        let rot = output["tracks"]
            .as_array_mut()
            .context("missing attachment channels")?
            .iter_mut()
            .find(|x| x["path"] == "rotation")
            .context("missing attachment rotation")?;
        rot["values"] = json!(free_pendulum(&centres, facing, len)?);
    }
    Ok(
        json!({"revision":source,"node":req["node"],"triangle":triangle,"indices":indices,"bary":bary,"tracks":output["tracks"]}),
    )
}

// A freely suspended prop has a fixed anchor but a separate rotation.
// Local -Y aims at its centre of mass. Transport its heading without adding
// torsion from the triangle. Integrate angular momentum in the pivot frame.
fn free_pendulum(pos: &[glam::DVec3], normal: glam::DVec3, length: f64) -> Result<Vec<[f64; 4]>> {
    use glam::{DMat3, DQuat, DVec3};
    let y = DVec3::Y;
    let x = y.cross(normal).try_normalize().unwrap_or(DVec3::X);
    let mut q = DQuat::from_mat3(&DMat3::from_cols(x, y, x.cross(y))).normalize();
    let mut out = vec![q.to_array()];
    let mut omega = DVec3::ZERO;
    let accel = |i: usize| {
        if i == 0 || i + 1 >= pos.len() {
            DVec3::ZERO
        } else {
            (pos[i - 1] + pos[i + 1] - 2. * pos[i]) * (48. * 48.)
        }
    };
    let steps = 12;
    let dt = 1. / (48. * steps as f64);
    for i in 1..pos.len() {
        let before = q;
        for j in 0..steps {
            let a = accel(i - 1).lerp(accel(i), (j as f64 + 0.5) / steps as f64);
            let n = q * (-y);
            omega += n.cross(-y * 9.81 - a) * (dt / length);
            omega -= n * omega.dot(n);
            omega *= (-1.4 * dt).exp();
            ensure!(
                omega.length() < 115.,
                "swing too fast to sample; slow the source clip"
            );
            q = (DQuat::from_scaled_axis(omega * dt) * q).normalize();
        }
        if q.dot(before) < 0. {
            q = -q;
        }
        out.push(q.to_array());
    }
    Ok(out)
}

#[cfg(test)]
mod test_hanging {
    use super::*;
    use glam::{DQuat, DVec3};
    #[test]
    fn free_suspension_starts_down_and_responds_to_lateral_impulse() {
        let pos = vec![DVec3::ZERO; 241];
        let tilt = DVec3::new(0.2, 0.9, 0.3).normalize();
        let down = |v: &[f64; 4]| (DQuat::from_array(*v) * DVec3::NEG_Y).distance(DVec3::NEG_Y);
        assert!(free_pendulum(&pos, tilt, 0.1)
            .unwrap()
            .iter()
            .all(|v| down(v) < 1e-8));
        let pos: Vec<_> = (0..241)
            .map(|i| {
                DVec3::X * 0.008 * (1. - (std::f64::consts::PI * (i as f64 / 12.).min(1.)).cos())
            })
            .collect();
        let q = free_pendulum(&pos, tilt, 0.1).unwrap();
        assert!(q[0..50].iter().any(|v| down(v) > 0.06));
        assert!(q[216..].iter().all(|v| down(v) < 0.012));
    }
}
