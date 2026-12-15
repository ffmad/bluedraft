//! Estimate sensitivity to changes in the normal field from intrinsic
//! material properties. No light source, viewing direction or screen area.
use super::{data, index, Adapter, Geometry, Prepared};
use anyhow::{ensure, Result};
use image::RgbImage;
use std::collections::BTreeMap;

fn weights(g: &Geometry, rough: f64, metal: f64, map: Option<&RgbImage>) -> Vec<f64> {
    g.faces
        .iter()
        .map(|t| {
            let (mut r, mut m) = (rough, metal);
            if let Some(img) = map.filter(|_| !g.uv.is_empty()) {
                let [a, b, c] = t.map(|k| g.uv[k]);
                let uv = (a + b + c) / 3.;
                if uv.min_element() >= 0. && uv.max_element() <= 1. {
                    let pix = img[(
                        ((uv.x * img.width() as f64) as u32).min(img.width() - 1),
                        ((uv.y * img.height() as f64) as u32).min(img.height() - 1),
                    )];
                    r *= pix[1] as f64 / 255.;
                    m *= pix[2] as f64 / 255.;
                }
            }
            (1. - r.clamp(0., 1.)) * (0.5 + 0.5 * m.clamp(0., 1.))
        })
        .collect()
}

pub(super) fn signals(ctx: &Adapter<'_>, parts: &[Prepared<'_>]) -> Result<Vec<Vec<f64>>> {
    let mut cache = BTreeMap::new();
    let root = &ctx.root;
    parts
        .iter()
        .map(|p| {
            let prim = &root["meshes"][p.m]["primitives"][p.p];
            let Some(id) = prim.get("material") else {
                return Ok(vec![0.; p.g.faces.len()]);
            };
            let spec = &root["materials"][index(id)?]["pbrMetallicRoughness"];
            let tex = &spec["metallicRoughnessTexture"];
            let mut map = None;
            if let Some(t) = tex.get("index").filter(|_| {
                tex["texCoord"].as_u64().unwrap_or(0) == 0 && tex.get("extensions").is_none()
            }) {
                let img = &root["images"][index(&root["textures"][index(t)?]["source"])?];
                if let Some(view) = img.get("bufferView") {
                    let id = index(view)?;
                    if let std::collections::btree_map::Entry::Vacant(slot) = cache.entry(id) {
                        let bytes = data(&root["bufferViews"][id], ctx.bin)?;
                        let (w, h) = image::ImageReader::new(std::io::Cursor::new(bytes))
                            .with_guessed_format()?
                            .into_dimensions()?;
                        ensure!(
                            w > 0 && h > 0 && w as u64 * h as u64 <= 4096 * 4096,
                            "material atlas exceeds 16 megapixels"
                        );
                        slot.insert(image::load_from_memory(bytes)?.into_rgb8());
                    }
                    map = cache.get(&id);
                }
            }
            Ok(weights(
                &p.g,
                spec["roughnessFactor"].as_f64().unwrap_or(1.),
                spec["metallicFactor"].as_f64().unwrap_or(1.),
                map,
            ))
        })
        .collect()
}
