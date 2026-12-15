//! Rewrite only dedicated static geometry views. Fail closed on shared or
//! compressed streams. Keep textures, extras, materials and nodes intact.
use super::{Form, Surface};
use anyhow::{bail, ensure, Context, Result};
use glam::{DVec2, DVec3 as V};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub(super) fn blank(forms: &[Form]) -> Value {
    let mut doc = json!({"asset":{"version":"2.0","generator":"BlueDraft forms"},"scenes":[{"nodes":[]}],"scene":0,
        "nodes":[],"meshes":[],
        "materials":[{"name":"Form clay","pbrMetallicRoughness":{
            "baseColorFactor":[0.58,0.56,0.54,1.0],"metallicFactor":0.0,"roughnessFactor":0.82}}],
        "buffers":[{"byteLength":0}],"accessors":[],"bufferViews":[]});
    for (i, form) in forms.iter().enumerate() {
        doc["nodes"]
            .as_array_mut()
            .unwrap()
            .push(json!({"mesh":i,"name":form.target}));
        doc["scenes"][0]["nodes"]
            .as_array_mut()
            .unwrap()
            .push(json!(i));
        let a = i * 5;
        for j in a..a + 5 {
            doc["accessors"]
                .as_array_mut()
                .unwrap()
                .push(json!({"bufferView":j}));
            doc["bufferViews"]
                .as_array_mut()
                .unwrap()
                .push(json!({"buffer":0, "target":if j==a+4 {34963} else {34962}}));
        }
        doc["meshes"].as_array_mut().unwrap().push(
            json!({"name":form.target,"primitives":[{"material":0,"attributes":{
            "POSITION":a,"NORMAL":a+1,"TEXCOORD_0":a+2,"TANGENT":a+3},"indices":a+4}]}),
        );
    }
    doc
}

fn idx(x: &Value) -> Result<usize> {
    Ok(x.as_u64().context("invalid glTF index")?.try_into()?)
}

pub(super) fn locate(doc: &Value, target: &str) -> Result<usize> {
    ensure!(
        doc["buffers"]
            .as_array()
            .is_some_and(|b| b.len() == 1 && b[0].get("uri").is_none()),
        "forms require embedded GLB data"
    );
    ensure!(
        ["animations", "skins"]
            .iter()
            .all(|k| doc[*k].as_array().is_none_or(Vec::is_empty)),
        "apply forms to a rigid source before animation"
    );
    let meshes = doc["meshes"].as_array().context("no meshes")?;
    let mut found = meshes
        .iter()
        .enumerate()
        .filter(|(_, m)| m["name"] == target);
    let (id, m) = found
        .next()
        .with_context(|| format!("no mesh named {target:?}"))?;
    ensure!(found.next().is_none(), "ambiguous mesh {target:?}");
    let p = &m["primitives"][0];
    ensure!(
        m["primitives"].as_array().is_some_and(|a| a.len() == 1)
            && p.get("targets").is_none()
            && p.get("extensions").is_none()
            && p["mode"].as_u64().unwrap_or(4) == 4,
        "{target}: expected one uncompressed rigid triangle primitive"
    );
    let attrs = p["attributes"].as_object().context("no attributes")?;
    ensure!(
        attrs.contains_key("POSITION")
            && attrs.contains_key("NORMAL")
            && attrs.keys().all(|k| matches!(
                k.as_str(),
                "POSITION" | "NORMAL" | "TEXCOORD_0" | "TANGENT" | "COLOR_0"
            )),
        "{target}: unsupported vertex layout"
    );
    for value in attrs.values().chain([&p["indices"]]) {
        let a = idx(value)?;
        let view = dedicated(doc, a)?;
        let mut uses = 0;
        for other in meshes
            .iter()
            .filter_map(|m| m["primitives"].as_array())
            .flatten()
        {
            if other["indices"] == *value {
                uses += 1;
            }
            for block in std::iter::once(&other["attributes"])
                .chain(other["targets"].as_array().into_iter().flatten())
            {
                if let Some(map) = block.as_object() {
                    uses += map.values().filter(|x| *x == value).count();
                }
            }
        }
        ensure!(
            uses == 1
                && doc["images"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .all(|i| i["bufferView"] != view),
            "shared vertex data for {target:?}"
        );
    }
    Ok(id)
}

fn dedicated(doc: &Value, a: usize) -> Result<usize> {
    let acc = doc["accessors"].as_array().context("no accessors")?;
    let attr = acc.get(a).context("invalid accessor")?;
    let v = idx(&attr["bufferView"])?;
    let view = &doc["bufferViews"][v];
    ensure!(
        view["buffer"] == 0
            && view.get("byteStride").is_none()
            && view.get("extensions").is_none()
            && attr["byteOffset"].as_u64().unwrap_or(0) == 0
            && acc.iter().all(|x| x.get("sparse").is_none())
            && acc.iter().filter(|x| x["bufferView"] == v).count() == 1,
        "need dedicated non-interleaved vertex data"
    );
    Ok(v)
}

fn floats(xs: impl IntoIterator<Item = f64>) -> Vec<u8> {
    xs.into_iter()
        .flat_map(|v| (v as f32).to_le_bytes())
        .collect()
}

fn frames(s: &Surface) -> Result<(Vec<u8>, Vec<u8>)> {
    let n = s.positions.len();
    let weld = s.weld();
    let mut normals = vec![V::ZERO; n];
    let mut du = vec![V::ZERO; n];
    let mut dv = vec![V::ZERO; n];
    for tri in &s.triangles {
        let ids = tri.map(|i| i as usize);
        let [a, b, c] = ids.map(|j| V::from(s.positions[j]));
        let [p, q, r] = ids.map(|j| DVec2::from(s.uv[j]));
        let (ab, ac) = (b - a, c - a);
        let (x, y) = (q - p, r - p);
        let d = x.perp_dot(y);
        let normal = ab.cross(ac).normalize();
        // Corner-angle weighting removes diagonal bias on long thin quads.
        for i in 0..3 {
            let k = ids[i];
            let v = V::from(s.positions[k]);
            let e = V::from(s.positions[ids[(i + 1) % 3]]) - v;
            let f = V::from(s.positions[ids[(i + 2) % 3]]) - v;
            let angle = e.cross(f).length().atan2(e.dot(f));
            normals[weld[k]] += normal * angle;
            if d.abs() > 1e-16 {
                du[k] += (ab * y.y - ac * x.y).normalize_or_zero() * d.signum() * angle;
                dv[k] += (ac * x.x - ab * y.x).normalize_or_zero() * d.signum() * angle;
            }
        }
    }
    let mut ns = Vec::with_capacity(n * 12);
    let mut ts = Vec::with_capacity(n * 16);
    for (i, &at) in weld.iter().enumerate() {
        let normal = normals[at]
            .try_normalize()
            .context("singular surface normal")?;
        let tangent = (du[i] - normal * du[i].dot(normal))
            .try_normalize()
            .unwrap_or_else(|| normal.any_orthonormal_vector());
        let sign = if normal.cross(tangent).dot(dv[i]) < 0. {
            -1.
        } else {
            1.
        };
        ns.extend(
            normal
                .as_vec3()
                .to_array()
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
        ts.extend(
            tangent
                .extend(sign)
                .as_vec4()
                .to_array()
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
    }
    Ok((ns, ts))
}
pub(super) fn replace(
    doc: &mut Value,
    target: &str,
    s: &Surface,
    pending: &mut BTreeMap<usize, Vec<u8>>,
) -> Result<()> {
    let mesh = locate(doc, target)?;
    // A replacement is no longer the Sculta primitive whose bounds, face
    // count and connectivity were written into the template.
    if let Some(nodes) = doc["nodes"].as_array_mut() {
        for node in nodes.iter_mut().filter(|n| n["mesh"] == mesh) {
            if let Some(extras) = node.get_mut("extras").and_then(Value::as_object_mut) {
                extras.remove("sculta");
                if extras.is_empty() {
                    node.as_object_mut().unwrap().remove("extras");
                }
            }
        }
    }
    let p = &doc["meshes"][mesh]["primitives"][0];
    let mut attributes = p["attributes"].as_object().unwrap().clone();
    attributes.insert("indices".into(), p["indices"].clone());
    let (mut normals, mut tangents) = frames(s)?;
    for (key, value) in attributes {
        let a = idx(&value)?;
        let v = dedicated(doc, a)?;
        let mut count = s.positions.len();
        let (kind, component, data) = match key.as_str() {
            "POSITION" => ("VEC3", 5126, floats(s.positions.iter().flatten().copied())),
            "NORMAL" => ("VEC3", 5126, std::mem::take(&mut normals)),
            "TANGENT" => ("VEC4", 5126, std::mem::take(&mut tangents)),
            "TEXCOORD_0" => ("VEC2", 5126, floats(s.uv.iter().flatten().copied())),
            "COLOR_0" => {
                ensure!(
                    doc["accessors"][a]["type"] == "VEC3",
                    "cannot replace a vertex opacity channel"
                );
                // Old baked vertex shading belongs to different geometry.
                ("VEC3", 5126, floats(std::iter::repeat_n(1., 3 * count)))
            }
            "indices" => {
                count = s.triangles.len() * 3;
                if s.positions.len() <= 65535 {
                    (
                        "SCALAR",
                        5123,
                        s.triangles
                            .iter()
                            .flatten()
                            .flat_map(|&i| (i as u16).to_le_bytes())
                            .collect(),
                    )
                } else {
                    (
                        "SCALAR",
                        5125,
                        s.triangles
                            .iter()
                            .flatten()
                            .flat_map(|i| i.to_le_bytes())
                            .collect(),
                    )
                }
            }
            _ => bail!("unexpected vertex attribute"),
        };
        let mut acc = json!({"bufferView":v,"type":kind,"count":count,"componentType":component});
        if key == "POSITION" {
            let (lo, hi) = s.positions.iter().map(|p| V::from(*p)).fold(
                (V::splat(f64::INFINITY), V::splat(f64::NEG_INFINITY)),
                |(l, h), p| (l.min(p), h.max(p)),
            );
            acc["min"] = json!(lo.to_array());
            acc["max"] = json!(hi.to_array());
        }
        doc["accessors"][a] = acc;
        ensure!(
            pending.insert(v, data).is_none(),
            "overlapping form outputs"
        );
    }
    Ok(())
}
pub(super) fn repack(
    doc: &mut Value,
    bin: &mut Vec<u8>,
    mut pending: BTreeMap<usize, Vec<u8>>,
) -> Result<()> {
    let mut result = Vec::new();
    for (index, view) in doc["bufferViews"]
        .as_array_mut()
        .context("GLB has no buffer views")?
        .iter_mut()
        .enumerate()
    {
        ensure!(
            view["buffer"] == 0 && view.get("extensions").is_none(),
            "only uncompressed embedded views are supported"
        );
        while !result.len().is_multiple_of(4) {
            result.push(0);
        }
        let offset = result.len();
        if let Some(data) = pending.remove(&index) {
            result.extend(data);
        } else {
            let start = view["byteOffset"].as_u64().unwrap_or(0) as usize;
            let end = start
                .checked_add(idx(&view["byteLength"])?)
                .context("byte range overflow")?;
            result.extend_from_slice(bin.get(start..end).context("invalid GLB view")?);
        }
        view["byteOffset"] = json!(offset);
        view["byteLength"] = json!(result.len() - offset);
    }
    ensure!(pending.is_empty(), "incomplete replacement");
    doc["buffers"][0]["byteLength"] = json!(result.len());
    *bin = result;
    Ok(())
}
