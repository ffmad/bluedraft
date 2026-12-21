//! Bind the neutral scene once, using geometry only. We bake instance transforms
//! into the new skin's rest positions. The source BIN (including art) stays intact.
use crate::digest::sha256_hex;
use anyhow::{ensure, Context, Result};
use glam::{DMat4, DQuat, DVec3};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};
mod conditioning;
mod expression;
mod paint;
mod plant;
mod score;
pub mod stage;
mod tracking;

#[derive(Deserialize)]
struct Bone {
    id: String,
    parent: Option<String>,
    position: [f64; 3],
}
#[derive(Deserialize)]
struct Binding {
    id: String,
    joints: Vec<[u16; 4]>,
    weights: Vec<[f64; 4]>,
}
#[derive(Clone, Copy)]
struct Point {
    p: DVec3,
    j: [u16; 4],
    w: [f64; 4],
}
struct Rig {
    p: Vec<DVec3>,
    parent: Vec<usize>,
    points: Vec<Point>,
    faces: Vec<[usize; 3]>,
    lo: DVec3,
    hi: DVec3,
}
struct Part {
    colors: Option<Vec<[f32; 3]>>,
    id: String,
    verts: Vec<DVec3>,
    faces: Vec<[usize; 3]>,
    mesh: usize,
    prim: usize,
}
struct Pack {
    d: Value,
    b: Vec<u8>,
}
impl Pack {
    fn push(&mut self, key: &str, x: Value) -> Result<usize> {
        if self.d.get(key).is_none() {
            self.d[key] = json!([])
        }
        let list = self.d[key].as_array_mut().context("invalid array")?;
        list.push(x);
        Ok(list.len() - 1)
    }
    fn bytes(
        &mut self,
        bytes: Vec<u8>,
        kind: &str,
        count: usize,
        component: u32,
        vertex: bool,
    ) -> Result<usize> {
        ensure!(
            count > 0 && self.b.len() + bytes.len() < 256 << 20,
            "invalid GLB allocation"
        );
        while self.b.len() % 4 != 0 {
            self.b.push(0)
        }
        let mut v = json!({"buffer":0,"byteOffset":self.b.len(),"byteLength":bytes.len()});
        if vertex {
            v["target"] = json!(34962)
        }
        self.b.extend(bytes);
        let i = self.push("bufferViews", v)?;
        self.push(
            "accessors",
            json!({"bufferView":i,"type":kind,"componentType":component,"count":count}),
        )
    }
    fn floats<const N: usize>(
        &mut self,
        values: impl Iterator<Item = [f64; N]>,
        kind: &str,
        vertex: bool,
    ) -> Result<usize> {
        let mut b = Vec::new();
        for x in values.flatten() {
            ensure!((x as f32).is_finite(), "numeric overflow");
            b.extend((x as f32).to_le_bytes())
        }
        let n = b.len() / (4 * N);
        self.bytes(b, kind, n, 5126, vertex)
    }
    fn finish(mut self) -> Result<Vec<u8>> {
        self.d["buffers"][0]["byteLength"] = json!(self.b.len());
        let mut g = gltf::binary::Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: Cow::Owned(serde_json::to_vec(&self.d)?),
            bin: Some(Cow::Owned(self.b)),
        };
        g.header.length = g.json.len() as u32;
        let result = g.to_vec()?;
        crate::gltf_input::resolve_sources(serde_json::from_value(self.d)?)?;
        Ok(result)
    }
}
fn extent(points: impl Iterator<Item = DVec3>) -> (DVec3, DVec3) {
    points.fold(
        (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
        |(lo, hi), p| (lo.min(p), hi.max(p)),
    )
}

// Some models carry a real, deliberately articulated node tree but no skin.
// Preserve its pivots before flattening. The declared bone for a surface is
// the nearest tagged ancestor. Never infer these bindings from node names.
#[derive(Default)]
struct PivotTree {
    joints: Vec<Value>,
    owners: Vec<usize>,
}
impl PivotTree {
    fn enter(&mut self, tag: &Value, point: DVec3, parent: Option<usize>) -> Result<Option<usize>> {
        if tag.is_null() {
            return Ok(parent);
        }
        let i = self.joints.len();
        let id = tag["id"].as_str().context("missing pivot ID")?;
        let role = tag["role"].as_str().context("missing pivot role")?;
        ensure!(
            i < 80
                && (1..=64).contains(&id.len())
                && id.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'),
            "invalid pivot ID"
        );
        ensure!(
            matches!(
                role,
                "root"
                    | "spine"
                    | "head"
                    | "neck"
                    | "tail"
                    | "ear"
                    | "forelimb"
                    | "hindlimb"
                    | "wing"
                    | "fin"
                    | "branch"
            ),
            "unknown pivot role"
        );
        ensure!(
            (i == 0) == parent.is_none() && (i == 0) == (role == "root"),
            "expected one root pivot"
        );
        let parent = parent.map(|p| self.joints[p]["id"].clone());
        self.joints.push(json!({"id":id,"parent":parent,"position":point.to_array(),"role":role,"role_confidence":1.0}));
        Ok(Some(i))
    }
    fn binding(mut self, parts: &[Part], req: &Value, sha: &str) -> Result<Value> {
        ensure!(self.owners.len() == parts.len(), "missing surface pivot");
        if let Some(edits) = req.get("role_overrides") {
            for (id, value) in edits.as_object().context("invalid pivot changes")? {
                let j = self
                    .joints
                    .iter_mut()
                    .find(|j| j["id"] == *id)
                    .context("unknown pivot")?;
                ensure!(
                    j["role"] != "root"
                        && matches!(
                            value.as_str(),
                            Some(
                                "spine"
                                    | "head"
                                    | "tail"
                                    | "ear"
                                    | "forelimb"
                                    | "hindlimb"
                                    | "wing"
                                    | "fin"
                                    | "branch"
                            )
                        ),
                    "invalid role"
                );
                j["role"] = value.clone()
            }
        }
        let meshes:Vec<_>=parts.iter().zip(&self.owners).map(|(part,&k)|json!({
       "id":part.id,"joints":vec![[k,0,0,0];part.verts.len()],"weights":vec![[1.,0.,0.,0.];part.verts.len()]
    })).collect();
        Ok(
            json!({"status":"ok","schema":"bluedraft.organic-rig.v1","source_digest":sha,"joints":self.joints,"meshes":meshes,"rigid_owners":self.owners,"uncertain_roles":[],
              "diagnostics":{"binding_method":"authored_pivots","ignored_role_overrides":[]}}),
        )
    }
}

fn read_rest(bytes: &[u8]) -> Result<(Pack, Vec<Part>, Option<PivotTree>)> {
    let g = gltf::binary::Glb::from_slice(bytes)?;
    let mut d: Value = serde_json::from_slice(&g.json)?;
    let b = g.bin.context("select a self-contained GLB")?;
    ensure!(
        !d["extensionsUsed"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|v| matches!(
                v.as_str(),
                Some(
                    "KHR_draco_mesh_compression"
                        | "EXT_meshopt_compression"
                        | "KHR_meshopt_compression"
                        | "EXT_mesh_gpu_instancing"
                )
            )),
        "unpack compressed or instanced geometry before rigging"
    );
    ensure!(
        d["images"]
            .as_array()
            .into_iter()
            .flatten()
            .all(|v| v["uri"].is_null()
                || v["uri"]
                    .as_str()
                    .is_some_and(|url| url.starts_with("data:"))),
        "embed all textures before rigging"
    );
    let doc = crate::gltf_input::resolve_sources(serde_json::from_value(d.clone())?)?;
    ensure!(
        doc.scenes().len() == 1
            && doc.skins().len() == 0
            && doc.buffers().len() == 1
            && d["buffers"][0]["uri"].is_null(),
        "choose one unskinned GLB scene"
    );
    ensure!(
        doc.nodes().len() <= 1024 && doc.meshes().len() <= 256,
        "too many objects for character fitting"
    );
    let mut stack: Vec<_> = doc
        .scenes()
        .next()
        .context("scene")?
        .nodes()
        .map(|n| (n, DMat4::IDENTITY, None))
        .collect();
    stack.reverse();
    let mut authored = (d["extras"]["bluedraftRig"] == "rigid-pivots.v1").then(PivotTree::default);
    if authored.is_some() {
        d["extras"].as_object_mut().unwrap().remove("bluedraftRig");
    }
    let old = d["nodes"].take();
    let meshes = d["meshes"].take();
    let mut seen = HashSet::new();
    let mut parts = vec![];
    let mut palette = paint::Palette::default();
    let (mut nv, mut nf) = (0, 0);
    d["nodes"] = json!([]);
    d["meshes"] = json!([]);
    d["scenes"][0]["nodes"] = json!([]);
    // Rebinding is an explicit rest-pose operation. Source clip node indices
    // belong to the original hierarchy and must never drive our new joints.
    d.as_object_mut().unwrap().remove("animations");
    let mut pack = Pack { d, b: b.to_vec() };
    while let Some((n, t, mut owner)) = stack.pop() {
        ensure!(seen.insert(n.index()), "cyclic or shared node");
        let m = t * glam::Mat4::from_cols_array_2d(&n.transform().matrix()).as_dmat4();
        ensure!(
            m.is_finite() && m.determinant() > 1e-16,
            "flatten mirrored or singular transforms first"
        );
        if let Some(ref mut tree) = authored {
            owner = tree.enter(
                &old[n.index()]["extras"]["bluedraftPivot"],
                m.transform_point3(DVec3::ZERO),
                owner,
            )?;
            if !old[n.index()]["extras"]["bluedraftPivot"]["role"].is_null() {
                if let Some(k) = owner {
                    tree.joints[k]["rest_front"] =
                        json!(m.transform_vector3(DVec3::Z).normalize().to_array());
                }
            }
        }
        stack.extend(n.children().map(|c| (c, m, owner)));
        let Some(mesh) = n.mesh() else { continue };
        let mi = pack.push("meshes", meshes[mesh.index()].clone())?;
        let mut node = json!({"mesh":mi,"skin":0,"name":format!("Surface_{mi}")});
        if let Some(extra) = old[n.index()].get("extras") {
            node["extras"] = extra.clone()
        }
        let index = pack.push("nodes", node)?;
        pack.d["scenes"][0]["nodes"]
            .as_array_mut()
            .unwrap()
            .push(json!(index));
        for (pi, prim) in mesh.primitives().enumerate() {
            ensure!(
                parts.len() < 512
                    && prim.mode() == gltf::mesh::Mode::Triangles
                    && prim.morph_targets().next().is_none(),
                "use triangle surfaces in the neutral pose, without shape keys"
            );
            let r = prim.reader(|buffer| (buffer.index() == 0).then_some(b.as_ref()));
            let src = r.read_positions().context("missing position data")?;
            nv += src.len();
            ensure!(nv <= 240000, "character exceeds 240,000 vertices");
            let verts: Vec<DVec3> = src
                .map(|p| m.transform_point3(glam::Vec3::from_array(p).as_dvec3()))
                .collect();
            ensure!(
                !verts.is_empty() && verts.iter().all(|p| p.is_finite()),
                "bad vertex"
            );
            let ix: Vec<usize> = if let Some(indices) = r.read_indices() {
                ensure!(prim.indices().unwrap().count() <= 1_200_000, "index budget");
                indices.into_u32().map(|i| i as usize).collect()
            } else {
                (0..verts.len()).collect()
            };
            nf += ix.len() / 3;
            ensure!(
                nf <= 400000 && ix.len() % 3 == 0 && ix.iter().all(|&i| i < verts.len()),
                "invalid or excessive triangle data"
            );
            let faces = ix.chunks_exact(3).map(|f| [f[0], f[1], f[2]]).collect();
            let at = pack.floats(verts.iter().map(|v| v.to_array()), "VEC3", true)?;
            let (lo, hi) = extent(verts.iter().copied());
            pack.d["accessors"][at]["min"] = json!(lo.as_vec3().to_array());
            pack.d["accessors"][at]["max"] = json!(hi.as_vec3().to_array());
            let mut attrs = pack.d["meshes"][mi]["primitives"][pi]["attributes"].take();
            ensure!(
                attrs.get("JOINTS_0").is_none() && attrs.get("WEIGHTS_0").is_none(),
                "strip previous skin attributes before auto-rigging"
            );
            attrs["POSITION"] = json!(at);
            if let Some(normals) = r.read_normals() {
                let normal = m.inverse().transpose();
                attrs["NORMAL"] = json!(pack.floats(
                    normals.map(|v| normal
                        .transform_vector3(glam::Vec3::from_array(v).as_dvec3())
                        .normalize()
                        .to_array()),
                    "VEC3",
                    true
                )?)
            }
            if let Some(tangents) = r.read_tangents() {
                attrs["TANGENT"] = json!(pack.floats(
                    tangents.map(|v| {
                        let p = m
                            .transform_vector3(DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64))
                            .normalize();
                        [p.x, p.y, p.z, v[3] as f64]
                    }),
                    "VEC4",
                    true
                )?)
            }
            pack.d["meshes"][mi]["primitives"][pi]["attributes"] = attrs;
            // Match the linear base colour actually rendered. A segmented
            // face can be painted entirely with glTF material factors.
            let material = prim.material();
            let pbr = material.pbr_metallic_roughness();
            let factor = pbr.base_color_factor();
            let rgb = [factor[0], factor[1], factor[2]];
            let has_texture = pbr.base_color_texture().is_some();
            let mut colors = if has_texture {
                palette.sample(&prim, b.as_ref(), &pack.d)
            } else if let Some(paint) = r.read_colors(0) {
                Some(
                    paint
                        .into_rgb_f32()
                        .map(|v| std::array::from_fn(|i| v[i] * rgb[i]))
                        .collect(),
                )
            } else {
                None
            };
            if has_texture {
                if let (Some(cols), Some(paint)) = (&mut colors, r.read_colors(0)) {
                    for (c, v) in cols.iter_mut().zip(paint.into_rgb_f32()) {
                        for i in 0..3 {
                            c[i] *= v[i]
                        }
                    }
                }
            }
            if let Some(c) = &colors {
                ensure!(
                    c.len() == verts.len() && c.iter().flatten().all(|x| (0.0..=1.0).contains(x)),
                    "invalid colors"
                )
            }
            if let Some(ref mut tree) = authored {
                tree.owners.push(owner.context("unowned rigid part")?)
            }
            parts.push(Part {
                colors,
                id: format!("n{}p{pi}", n.index()),
                verts,
                faces,
                mesh: mi,
                prim: pi,
            });
        }
    }
    ensure!(nv >= 16 && nf > 0, "no character surfaces");
    Ok((pack, parts, authored))
}

// One joint table and one inverse matrix per bone. Per-primitive rows are
// matched explicitly to input identities, even if the solver changes their order.
fn bind(pack: &mut Pack, parts: Vec<Part>, info: &mut Value) -> Result<(Rig, usize)> {
    ensure!(
        info["status"] == "ok",
        "Could not infer a skeleton: {}",
        info["reason"]
    );
    let bones: Vec<Bone> = serde_json::from_value(info["joints"].clone())?;
    ensure!(
        (3..=80).contains(&bones.len()),
        "ambiguous or excessive joint tree"
    );
    let mut ids = HashMap::new();
    let mut p: Vec<DVec3> = vec![];
    let mut parent = vec![];
    let base = pack.d["nodes"].as_array().unwrap().len();
    for (i, bone) in bones.iter().enumerate() {
        let point = DVec3::from_array(bone.position);
        let par = match &bone.parent {
            None => {
                ensure!(i == 0, "multiple skeleton roots");
                0
            }
            Some(id) => *ids.get(id).context("missing parent joint")?,
        };
        ensure!(
            point.is_finite() && !bone.id.is_empty() && ids.insert(bone.id.clone(), i).is_none(),
            "bad skeleton"
        );
        let offset = if i == 0 { point } else { point - p[par] };
        pack.push("nodes",json!({"name":format!("BD_Joint_{i:03}"),"translation":offset.to_array(),"extras":{"bluedraftJoint":bone.id,"role":info["joints"][i]["role"]}}))?;
        if i != 0 {
            let m = &mut pack.d["nodes"][base + par];
            if m["children"].is_null() {
                m["children"] = json!([])
            }
            m["children"].as_array_mut().unwrap().push(json!(base + i));
        }
        p.push(point);
        parent.push(par);
    }
    pack.d["scenes"][0]["nodes"]
        .as_array_mut()
        .unwrap()
        .push(json!(base));
    let ib = pack.floats(
        p.iter()
            .map(|&v| DMat4::from_translation(-v).to_cols_array()),
        "MAT4",
        false,
    )?;
    pack.d["skins"] = json!([{"name":"Bluedraft","joints":(base..base+p.len()).collect::<Vec<_>>(),"skeleton":base,"inverseBindMatrices":ib}]);
    let rows: Vec<Binding> = serde_json::from_value(info["meshes"].take())?;
    ensure!(rows.len() == parts.len(), "incorrect binding count");
    let mut by_id = rows
        .into_iter()
        .map(|b| (b.id.clone(), b))
        .collect::<HashMap<_, _>>();
    ensure!(by_id.len() == parts.len(), "incomplete binding");
    let mut points = vec![];
    let mut faces: Vec<[usize; 3]> = vec![];
    let mut blended = 0;
    // A rigid part can touch another pivot but all vertices within the
    // part, including UV splits, must agree on the owner it was authored on.
    let owners = info.as_object_mut().unwrap().remove("rigid_owners");
    let (mut sum_err, mut leak, mut seam) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut witnessed = 0;
    for (slot, part) in parts.into_iter().enumerate() {
        let owner = if let Some(a) = &owners {
            Some(a[slot].as_u64().context("missing authored pivot")? as u16)
        } else {
            None
        };
        let mut first = None;
        let mut row = by_id.remove(&part.id).context("missing mesh binding")?;
        let n = part.verts.len();
        ensure!(
            row.weights.len() == n && row.joints.len() == n,
            "binding length"
        );
        let offset = points.len();
        faces.extend(part.faces.into_iter().map(|f| f.map(|i| i + offset)));
        for (v, &pos) in part.verts.iter().enumerate() {
            let sum: f64 = row.weights[v].iter().sum();
            ensure!((sum - 1.).abs() < 0.001, "unnormalized binding");
            let mut a: Vec<(u16, f64)> = vec![];
            for k in 0..4 {
                let j = row.joints[v][k];
                let w = row.weights[v][k] / sum;
                ensure!(
                    w >= 0. && w.is_finite() && (j as usize) < p.len(),
                    "invalid influence"
                );
                if w > 1e-7 {
                    if let Some(slot) = a.iter_mut().find(|x| x.0 == j) {
                        slot.1 += w
                    } else {
                        a.push((j, w))
                    }
                }
            }
            a.sort_by(|x, y| y.1.total_cmp(&x.1));
            blended += usize::from(a.len() > 1 && a[1].1 > 0.01);
            let s: f64 = a.iter().map(|v| v.1).sum();
            let mut j = [0; 4];
            let mut w = [0.; 4];
            for (k, (id, weight)) in a.into_iter().enumerate() {
                j[k] = id;
                w[k] = weight / s
            }
            if let Some(k) = owner {
                let mut share = 0.;
                let mut total = 0.;
                for (&id, &weight) in j.iter().zip(&w) {
                    let actual = (weight as f32) as f64;
                    total += actual;
                    if id == k {
                        share += actual
                    } else {
                        leak = leak.max(actual)
                    }
                }
                sum_err = sum_err.max((total - 1.).abs());
                seam = seam.max((share - *first.get_or_insert(share)).abs());
                ensure!(share >= 1. - 1e-6, "authored surface lost its pivot");
                witnessed += 1;
            }
            row.weights[v] = w;
            row.joints[v] = j;
            points.push(Point { p: pos, j, w });
        }
        let js = pack.bytes(
            row.joints
                .into_iter()
                .flatten()
                .flat_map(u16::to_le_bytes)
                .collect(),
            "VEC4",
            n,
            5123,
            true,
        )?;
        let ws = pack.floats(row.weights.into_iter(), "VEC4", true)?;
        let attrs = &mut pack.d["meshes"][part.mesh]["primitives"][part.prim]["attributes"];
        attrs["JOINTS_0"] = json!(js);
        attrs["WEIGHTS_0"] = json!(ws);
    }
    let (lo, hi) = extent(points.iter().map(|x| x.p));
    ensure!((hi - lo).length() > 1e-6, "degenerate body");
    if owners.is_some() {
        ensure!(
            witnessed > 0 && witnessed == points.len(),
            "missing rigid weights"
        );
        let diag = &mut info["diagnostics"];
        diag["max_seam_weight_diff"] = json!(seam);
        diag["max_weight_sum_err"] = json!(sum_err);
        diag["cross_limb_leak_max"] = json!(leak);
        diag["audited_rigid_vertices"] = json!(witnessed);
    }
    info["blend_vertices"] = json!(blended);
    info["vertex_count"] = json!(points.len());
    info.as_object_mut().unwrap().remove("meshes");
    Ok((
        Rig {
            p,
            parent,
            points,
            faces,
            lo,
            hi,
        },
        base,
    ))
}
#[derive(Clone)]
struct Pose {
    root: DVec3,
    local: Vec<DQuat>,
}
impl Pose {
    fn rest(r: &Rig) -> Self {
        Self {
            root: r.p[0],
            local: vec![DQuat::IDENTITY; r.p.len()],
        }
    }
    fn world(&self, r: &Rig) -> World {
        let mut rot = self.local.clone();
        let mut p = r.p.clone();
        p[0] = self.root;
        for i in 1..p.len() {
            let j = r.parent[i];
            rot[i] = rot[j] * rot[i];
            p[i] = p[j] + rot[j] * (r.p[i] - r.p[j]);
        }
        World { rot, p }
    }
}
struct World {
    rot: Vec<DQuat>,
    p: Vec<DVec3>,
}
impl World {
    fn influence(&self, r: &Rig, i: usize, v: DVec3) -> DVec3 {
        self.p[i] + self.rot[i] * (v - r.p[i])
    }
    fn skin(&self, r: &Rig, v: &Point) -> DVec3 {
        let mut s = DVec3::ZERO;
        for k in 0..4 {
            if v.w[k] <= 0. {
                break;
            }
            s += self.influence(r, v.j[k] as usize, v.p) * v.w[k]
        }
        s
    }
}

fn clip(pack: &mut Pack, base: usize, poses: &[Pose], times: &[f64]) -> Result<()> {
    ensure!(
        times.len() == poses.len()
            && times.len() > 1
            && times.windows(2).all(|p| (p[1] as f32) > (p[0] as f32)),
        "invalid movie clock"
    );
    let at = pack.floats(times.iter().map(|&v| [v]), "SCALAR", false)?;
    pack.d["accessors"][at]["min"] = json!([0.0]);
    pack.d["accessors"][at]["max"] = json!([*times.last().unwrap() as f32]);
    let mut anim = json!({"name":"Performance","samplers":[],"channels":[],"extras":{"bluedraft":{"source":"organic"}}});
    let mut push = |o: usize, id: usize, path: &str| {
        let samplers = anim["samplers"].as_array_mut().unwrap();
        let i = samplers.len();
        samplers.push(json!({"input":at,"output":o,"interpolation":"LINEAR"}));
        anim["channels"]
            .as_array_mut()
            .unwrap()
            .push(json!({"sampler":i,"target":{"node":id+base,"path":path}}));
    };
    push(
        pack.floats(
            poses.iter().map(|frame| frame.root.to_array()),
            "VEC3",
            false,
        )?,
        0,
        "translation",
    );
    for j in 0..poses[0].local.len() {
        let mut last = DQuat::IDENTITY;
        let quats = poses.iter().map(|p| {
            let q = p.local[j].normalize();
            last = if q.dot(last) < 0. { -q } else { q };
            last.to_array()
        });
        push(pack.floats(quats, "VEC4", false)?, j, "rotation");
    }
    pack.d["animations"] = json!([anim]);
    Ok(())
}

/// Capture consumes image data only. Source clips, names and authored motion
/// hints never enter the skeleton inference or the performance fit.
pub fn organic(
    bytes: &[u8],
    req: &Value,
    engine: impl Fn(&Value) -> std::result::Result<Value, String>,
) -> Result<(Vec<u8>, Value)> {
    let sha = sha256_hex(bytes);
    ensure!(
        req["source_digest"].is_null() || req["source_digest"] == sha,
        "input changed"
    );
    let (mut pack, parts, authored) = read_rest(bytes)?;
    let mut info = if let Some(tree) = authored {
        tree.binding(&parts, req, &sha)?
    } else {
        let mut input = json!({"op":"organic_rig","source_digest":sha,"up":[0,1,0],"view_axis":[0,0,1],
 "meshes":parts.iter().map(|p|json!({"id":p.id,"vertices":p.verts.iter().map(|v|v.to_array()).collect::<Vec<_>>(),"triangles":p.faces})).collect::<Vec<_>>()});
        for (i, part) in parts.iter().enumerate() {
            let evidence = &mut input["meshes"][i];
            if let Some(colors) = &part.colors {
                evidence["colors"] = json!(colors)
            }
            let prim = &pack.d["meshes"][part.mesh]["primitives"][part.prim];
            if let Some(id) = prim["material"].as_u64() {
                let material = &pack.d["materials"][id as usize];
                let pbr = &material["pbrMetallicRoughness"];
                evidence["material_id"] = json!(id);
                if pbr["metallicRoughnessTexture"].is_null() {
                    evidence["roughness"] = pbr["roughnessFactor"].clone();
                }
                if part.colors.is_none()
                    && pbr["baseColorTexture"].is_null()
                    && material["alphaMode"].as_str().unwrap_or("OPAQUE") == "OPAQUE"
                {
                    if let Some(rgba) = pbr["baseColorFactor"].as_array().filter(|c| c.len() == 4) {
                        evidence["base_color"] = json!(&rgba[..3]);
                    }
                }
            }
        }
        if let Some(overrides) = req.get("role_overrides") {
            input["role_overrides"] = overrides.clone()
        }
        engine(&input).map_err(anyhow::Error::msg)?
    };
    ensure!(info["source_digest"] == sha, "rig source mismatch");
    // Earlier saved takes have an immutable skin without face controls.
    let mut face = if req["face_controls"] == false {
        None
    } else {
        expression::Face::detect(&parts, &pack.d, &info)
    };
    let mut vertex = 0;
    let slots: Vec<_> = parts
        .iter()
        .map(|p| {
            let range = (p.mesh, p.prim, vertex);
            vertex += p.verts.len();
            range
        })
        .collect();
    // Resolve paint witnesses before consuming the per-primitive vertex lists.
    // A correct head transform alone cannot prove that its eyes follow it.
    if let Some(samples) = info
        .pointer_mut("/diagnostics/head_face/samples")
        .and_then(Value::as_array_mut)
    {
        for sample in samples {
            let mesh = sample["mesh_index"].as_u64().context("face sample mesh")? as usize;
            let local = sample["vertex_index"]
                .as_u64()
                .context("face sample vertex")? as usize;
            ensure!(
                parts.get(mesh).is_some_and(|p| local < p.verts.len()),
                "invalid painted face sample"
            );
            sample["vertex"] = json!(slots[mesh].2 + local);
        }
    }
    let (rig, base) = bind(&mut pack, parts, &mut info)?;
    if let Some(f) = &mut face {
        f.bind(&mut pack, &rig, base, &slots, &mut info)?;
    } else {
        info["face"] =
            json!({"schema":"bluedraft.expression.v1","source":"unresolved","controls":[]});
    }
    info["skin_joint_base"] = json!(base);
    info["bounds"] = json!([rig.lo.to_array(), rig.hi.to_array()]);
    if req["op"] == "direct_character" {
        info["direction"] =
            score::direct(&mut pack, &rig, base, req, &info, face.as_ref(), &engine)?;
    } else if req["op"] == "recover_motion" {
        let (poses, times, report) = tracking::solve(&rig, req)?;
        clip(&mut pack, base, &poses, &times)?;
        info["capture"] = report;
    } else {
        ensure!(req["op"] == "organic_rig", "unknown character operation")
    }
    let b = pack.finish()?;
    info["model_digest"] = json!(sha256_hex(&b));
    Ok((b, info))
}

/// The four edit regions have fixed sample boundaries. Recompute every key
/// from its original sample number, so multiple edits cannot accumulate drift.
pub fn retime_capture(bytes: &[u8], req: &Value) -> Result<(Vec<u8>, Value)> {
    ensure!(req["source_digest"] == sha256_hex(bytes), "take changed");
    let g = gltf::binary::Glb::from_slice(bytes)?;
    let mut pack = Pack {
        d: serde_json::from_slice(&g.json)?,
        b: g.bin.context("missing animation buffer")?.into_owned(),
    };
    let a = &pack.d["animations"][0];
    ensure!(
        a["extras"]["bluedraft"]["source"] == "organic"
            && pack.d["animations"]
                .as_array()
                .is_some_and(|a| a.len() == 1),
        "not a captured take"
    );
    let input = a["samplers"][0]["input"].as_u64().context("clock")? as usize;
    ensure!(
        a["samplers"]
            .as_array()
            .context("samplers")?
            .iter()
            .all(|s| s["input"] == input && s["interpolation"] == "LINEAR"),
        "inconsistent clock"
    );
    let old = &pack.d["accessors"][input];
    let n = old["count"].as_u64().context("sample count")? as usize;
    let beats: [u32; 4] = serde_json::from_value(req["frames"].clone())?;
    ensure!(
        (13..=145).contains(&n)
            && (n - 1) % 4 == 0
            && beats.iter().all(|&x| (4..=384).contains(&x)),
        "invalid beat boundaries"
    );
    let total = beats.iter().sum::<u32>();
    ensure!(
        (old["max"][0].as_f64().context("duration")? * 48. - total as f64).abs() < 0.001,
        "keep the total duration"
    );
    let slots = (n - 1) / 4;
    let clock = (0..n).map(|i| {
        let b = (i / slots).min(3);
        [(beats[..b].iter().sum::<u32>() as f64
            + (i - b * slots) as f64 * beats[b] as f64 / slots as f64)
            / 48.]
    });
    let at = pack.floats(clock, "SCALAR", false)?;
    pack.d["accessors"][at]["min"] = json!([0]);
    pack.d["accessors"][at]["max"] = json!([total as f32 / 48.]);
    for s in pack.d["animations"][0]["samplers"]
        .as_array_mut()
        .context("missing clock")?
    {
        s["input"] = json!(at)
    }
    let out = pack.finish()?;
    let hash = sha256_hex(&out);
    Ok((
        out,
        json!({"status":"ok","model_digest":hash,"frames":beats}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instances_keep_their_own_bind_space_and_retiming_preserves_pose_bytes() -> Result<()> {
        // Two transformed instances of one primitive, with the solver sending
        // its rows back in reverse order. The neutral mesh has no skeleton.
        let mut model = Pack {
            d: json!({"asset":{"version":"2.0"},"buffers":[{}],"scene":0,
             "scenes":[{"nodes":[0,1]}],"nodes":[{"mesh":0,"translation":[2,0,0]},
               {"mesh":0,"translation":[0,3,0],"extras":{"tag":"guard"}}],
             "materials":[{"name":"shell"}],
             "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}]}),
            b: vec![],
        };
        let tri = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        model.floats(tri.into_iter().cycle().take(9), "VEC3", true)?;
        model.d["accessors"][0]["min"] = json!([0, 0, 0]);
        model.d["accessors"][0]["max"] = json!([1, 1, 0]);
        let bytes = model.finish()?;
        let (mut pack, parts, _) = read_rest(&bytes)?;
        let row = |id: &str, i: u16| json!({"id":id,"joints":vec![[i,0,0,0];9],"weights":vec![[0.8,0.2,0.,0.];9]});
        let mut info = json!({"status":"ok","joints":[
           {"id":"root","position":[0,0,0]},
           {"id":"a","parent":"root","position":[2,0,0]},
           {"id":"b","parent":"root","position":[0,3,0]}],
           "meshes":[row("n1p0",2),row("n0p0",1)]});
        let (rig, base) = bind(&mut pack, parts, &mut info)?;
        assert_eq!(rig.points[0].j[0], 1);
        assert_eq!(rig.points[9].j[0], 2);
        assert_eq!(rig.points[0].p, DVec3::X * 2.);
        assert_eq!(rig.points[9].p, DVec3::Y * 3.);
        assert_eq!(pack.d["nodes"][1]["extras"]["tag"], "guard");
        assert_eq!(pack.d["meshes"][1]["primitives"][0]["material"], 0);
        let mut poses = vec![Pose::rest(&rig); 13];
        let times: Vec<_> = (0..13).map(|k| k as f64 / 24.).collect();
        for (pose, &t) in poses.iter_mut().zip(&times) {
            pose.local[1] = DQuat::from_rotation_z(t);
        }
        clip(&mut pack, base, &poses, &times)?;
        let movie = pack.finish()?;
        let mut req = json!({"source_digest":"other","frames":[6,7,5,6]});
        assert!(retime_capture(&movie, &req).is_err());
        req["source_digest"] = json!(sha256_hex(&movie));
        let (edited, _) = retime_capture(&movie, &req)?;
        let before = gltf::binary::Glb::from_slice(&movie)?;
        let after = gltf::binary::Glb::from_slice(&edited)?;
        assert!(after.bin.unwrap().starts_with(&before.bin.unwrap()));
        let a: Value = serde_json::from_slice(&before.json)?;
        let b: Value = serde_json::from_slice(&after.json)?;
        for key in ["nodes", "skins", "meshes", "materials"] {
            assert_eq!(a[key], b[key]);
        }
        let slots = |x: &Value| {
            x["animations"][0]["samplers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| s["output"].clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(slots(&a), slots(&b));
        assert_ne!(
            a["animations"][0]["samplers"][0]["input"],
            b["animations"][0]["samplers"][0]["input"]
        );
        req["frames"] = json!([6, 7, 5, 5]);
        assert!(retime_capture(&movie, &req).is_err());
        Ok(())
    }
}
