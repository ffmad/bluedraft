//! Optional camera-specific paper finish for ordinary glTF renderers.
//! The live project keeps its bind-space rules. A sampled frame instead
//! gets standard base-colour textures on the marked rigid primitives.
use super::*;
use glam::DVec2;
use image::{codecs::png::PngEncoder, ImageEncoder, RgbaImage};
use serde::Deserialize;

#[derive(Deserialize)]
struct Rule {
    version: u32,
    axis: [f64; 3],
    fade: [f64; 2],
    rib: Option<[f64; 3]>,
    lines: Vec<f64>,
    driver: Option<Driver>,
}
#[derive(Deserialize)]
struct Driver {
    node: String,
    axis: [f64; 3],
    radians: [f64; 2],
    travel: f64,
}

fn axis(a: [f64; 3]) -> Result<DVec3> {
    DVec3::from(a).try_normalize().context("invalid ink axis")
}

fn ramp([a, b]: [f64; 2], x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn append(root: &mut Value, key: &str, item: Value) -> Result<usize> {
    let rows = root[key]
        .as_array_mut()
        .with_context(|| format!("missing glTF {key}"))?;
    rows.push(item);
    Ok(rows.len() - 1)
}

fn atlas(root: &Value, bin: &[u8], mat: &Value) -> Result<(RgbaImage, Value)> {
    let pbr = &mat["pbrMetallicRoughness"];
    let slot = &pbr["baseColorTexture"];
    ensure!(
        mat["alphaMode"].as_str().unwrap_or("OPAQUE") == "OPAQUE"
            && mat.get("extensions").is_none()
            && mat.get("emissiveTexture").is_none()
            && mat
                .get("emissiveFactor")
                .is_none_or(|v| v == &json!([0., 0., 0.]))
            && pbr
                .get("baseColorFactor")
                .is_none_or(|v| v == &json!([1., 1., 1., 1.]))
            && slot.get("extensions").is_none()
            && slot["texCoord"].as_u64().unwrap_or(0) == 0,
        "ink export requires opaque, untinted Baker UV0 materials"
    );
    let tex = slot["index"]
        .as_u64()
        .context("missing Baker base-color map")? as usize;
    let texture = &root["textures"][tex];
    let src = texture["source"].as_u64().context("missing image")? as usize;
    let view = root["images"][src]["bufferView"]
        .as_u64()
        .context("missing embedded atlas")? as usize;
    let desc = &root["bufferViews"][view];
    let start = desc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let len = desc["byteLength"]
        .as_u64()
        .context("missing image length")? as usize;
    let bytes = bin
        .get(start..start.saturating_add(len))
        .context("atlas exceeds buffer")?;
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_height = Some(4096);
    limits.max_image_width = Some(4096);
    reader.limits(limits);
    Ok((reader.decode()?.into_rgba8(), texture.clone()))
}

fn paint(
    img: &mut RgbaImage,
    p: &PrimitiveRest,
    rule: &Rule,
    offset: f64,
    normal: DMat3,
    view: DVec3,
    budget: &mut usize,
) -> Result<()> {
    let direction = axis(rule.axis)?;
    let rib = rule.rib.map(axis).transpose()?;
    let uv = p.uv_sets.get(&0).context("missing UV0 for ink")?;
    let normals = p.normals.as_ref().context("missing normals for ink")?;
    let dim = DVec2::new(img.width() as f64, img.height() as f64);
    ensure!(
        uv.len() == p.positions.len()
            && normals.len() == uv.len()
            && !p.tris.is_empty()
            && uv
                .iter()
                .flatten()
                .all(|t| (-0.00001..=1.00001).contains(t)),
        "ink requires non-repeating UV0 triangles"
    );
    for &indices in &p.tris {
        ensure!(
            indices.iter().all(|i| *i < uv.len()),
            "invalid triangle indices"
        );
        let [a, b, c] = indices.map(|i| DVec2::from(uv[i].map(f64::from)) * dim);
        let det = (b - a).perp_dot(c - a);
        if det.abs() < 1e-12 {
            continue;
        }
        let lo = (a.min(b).min(c) - DVec2::ONE).max(DVec2::ZERO).as_uvec2();
        let hi = (a.max(b).max(c) + DVec2::ONE).ceil().min(dim).as_uvec2();
        *budget = budget
            .checked_sub(((hi.x - lo.x) * (hi.y - lo.y)) as usize)
            .context("ink sampling budget exceeded")?;
        let pos = indices.map(|i| p.positions[i].as_dvec3().dot(direction) - offset);
        let [na, nb, nc] = indices.map(|i| normals[i].as_dvec3());
        for y in lo.y..hi.y {
            for x in lo.x..hi.x {
                let pt = DVec2::new(x as f64 + 0.5, y as f64 + 0.5) - a;
                let v = pt.perp_dot(c - a) / det;
                let w = (b - a).perp_dot(pt) / det;
                let u = 1. - v - w;
                if u.min(v).min(w) < 0. {
                    continue;
                }
                let paper = 1. - ramp(rule.fade, pos[0] * u + pos[1] * v + pos[2] * w);
                if paper == 0. {
                    continue;
                }
                let n = (na * u + nb * v + nc * w).normalize_or_zero();
                let mut stroke = 1.
                    - ramp(
                        [0.40, 0.57],
                        (normal * n).normalize_or_zero().dot(view).abs(),
                    );
                if let Some(r) = rib {
                    for l in &rule.lines {
                        stroke = stroke.max(1. - ramp([0.018, 0.055], (n.dot(r) - *l).abs()));
                    }
                }
                let pixel = img.get_pixel_mut(x, y);
                for (k, blue) in [9., 53., 255.].into_iter().enumerate() {
                    let draft = 255. + (blue - 255.) * stroke;
                    pixel[k] = ((pixel[k] as f64) * (1. - paper) + draft * paper).round() as u8;
                }
            }
        }
    }
    Ok(())
}

impl Sampler<'_> {
    /// Bake a rigid frame for the supplied world direction from object to camera.
    /// A cloned atlas per affected primitive keeps shared surfaces untouched.
    pub fn write_ink_pose(
        &self,
        seconds: f64,
        towards_camera: [f64; 3],
        output: impl Write,
    ) -> Result<()> {
        ensure!(
            !self.has_deformers,
            "camera-baked ink supports rigid clips only"
        );
        let view = axis(towards_camera)?;
        let (t, r, s, _) = self.eval_node_state(seconds)?;
        let worlds = self.scene_state.evaluate_worlds(&t, &r, &s);
        let mut root = self.root.clone();
        for track in &self.tracks {
            root["nodes"][track.node][track.path] = track.at(seconds as f32)?;
        }
        let original = self.glb.bin.as_deref().context("missing binary buffer")?;
        let mut bin = original.to_vec();
        let mut budget = 128_000_000;
        let mut count = 0;
        let nodes = &self.scene_state.nodes;
        for (ni, n) in nodes.iter().enumerate() {
            let Some(rule) = root["nodes"][ni]["extras"].get("bluedraftInk") else {
                continue;
            };
            let rule: Rule = serde_json::from_value(rule.clone())?;
            ensure!(
                rule.version == 1
                    && rule.fade[1] > rule.fade[0]
                    && rule.lines.len() <= 4
                    && rule.lines.iter().all(|v| v.abs() <= 1.),
                "invalid ink settings"
            );
            let mi = n.mesh.context("ink requires a mesh")?;
            ensure!(
                nodes.iter().filter(|n| n.mesh == Some(mi)).count() == 1,
                "ink export requires unique mesh instances"
            );
            let offset = if let Some(driver) = &rule.driver {
                let mut matches = nodes
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n.name == driver.node);
                let (idx, _) = matches.next().context("unknown ink driver")?;
                ensure!(
                    matches.next().is_none() && driver.radians[1] > driver.radians[0],
                    "invalid ink driver"
                );
                let q = r[idx];
                let angle = 2. * q.xyz().dot(axis(driver.axis)?).atan2(q.w);
                driver.travel * ramp(driver.radians, angle.sin().atan2(angle.cos()))
            } else {
                0.
            };
            let normal = DMat3::from_mat4(worlds[ni]).inverse().transpose();
            ensure!(normal.is_finite(), "singular ink transform");
            for p in &self.scene_state.meshes[mi].primitives {
                count += 1;
                ensure!(count <= 64, "too many ink primitives for a single frame");
                let pi = p.primitive_index;
                let prim = &root["meshes"][mi]["primitives"][pi];
                ensure!(
                    prim["attributes"].get("COLOR_0").is_none(),
                    "ink cannot replace authored vertex colors"
                );
                let mut material = root["materials"]
                    [prim["material"].as_u64().context("no ink material")? as usize]
                    .clone();
                let dir = axis(rule.axis)?;
                if p.positions
                    .iter()
                    .all(|v| v.as_dvec3().dot(dir) - offset >= rule.fade[1])
                {
                    continue;
                }
                let (mut img, mut tex) = atlas(&root, original, &material)?;
                paint(&mut img, p, &rule, offset, normal, view, &mut budget)?;
                while bin.len() % 4 != 0 {
                    bin.push(0)
                }
                let start = bin.len();
                PngEncoder::new(&mut bin).write_image(
                    img.as_raw(),
                    img.width(),
                    img.height(),
                    image::ExtendedColorType::Rgba8,
                )?;
                ensure!(
                    bin.len() - original.len() <= 128 * 1024 * 1024,
                    "ink output exceeds 128 MB of added textures"
                );
                let bv = append(
                    &mut root,
                    "bufferViews",
                    json!({"buffer":0,"byteOffset":start,"byteLength":bin.len()-start}),
                )?;
                tex["source"] = json!(append(
                    &mut root,
                    "images",
                    json!({"mimeType":"image/png","bufferView":bv})
                )?);
                let idx = append(&mut root, "textures", tex)?;
                material["pbrMetallicRoughness"]["baseColorTexture"]["index"] = json!(idx);
                let mat = append(&mut root, "materials", material)?;
                root["meshes"][mi]["primitives"][pi]["material"] = json!(mat);
            }
            if let Some(extras) = root["nodes"][ni]["extras"].as_object_mut() {
                extras.remove("bluedraftInk");
            }
        }
        ensure!(count > 0, "no BlueDraft ink rules found");
        root["buffers"][0]["byteLength"] = json!(bin.len());
        Glb {
            header: self.glb.header,
            json: Cow::Owned(serde_json::to_vec(&root)?),
            bin: Some(Cow::Owned(bin)),
        }
        .to_writer(output)?;
        Ok(())
    }
}
