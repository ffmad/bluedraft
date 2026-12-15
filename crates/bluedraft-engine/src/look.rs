//! Portable presentation settings and an opt-in Jolteon preview approximation.
//! Only PBR factors change. The engineering GLB, buffers and maps stay intact.
use crate::sample::AnimatedGlb;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{borrow::Cow, collections::BTreeMap};

// Same IDs, defaults and single-token cues as Design Brain's shaders.mjs.
// The last two columns approximate the low-frequency albedo and roughness
// response at full gain. Metal broadens the lobe to approximate brush variance.
#[rustfmt::skip]
const SURFACES: &[(&str, f64, &str, f64, f64)] = &[
    ("glaze", 0.76, "ceramic porcelain stoneware glaze glazed enamel pottery", 0.10, -0.046),
    ("foam", 0.65, "microfoam froth crema latte cappuccino matcha", 0.0, 0.045),
    ("nap", 0.80, "velvet velour suede fabric plush fleece upholstery wool fur", 0.15, 0.0),
    ("metal", 0.48, "brass bronze aluminium aluminum copper steel titanium brushed", 0.0, 0.025),
    ("timber", 0.67, "wood timber oak walnut maple teak birch mahogany", -0.10, -0.18),
    ("stone", 0.55, "marble breccia granite travertine terrazzo limestone", 0.0, -0.037),
];
const UNSUPPORTED: &[&str] = &["response", "daylight", "vapor", "mist", "flakes", "scatter"];
pub const APPROXIMATION: &str = "Static glTF base color and roughness factors only. No procedural grain, grazing sheen, chart masking, lighting, weather or motion.";

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Look {
    version: u32,
    enabled: bool,
    gains: BTreeMap<String, f64>,
}

impl Look {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() <= 16_384, "look file exceeds 16384 bytes");
        let mut doc: Value = serde_json::from_slice(bytes).context("invalid look JSON")?;
        ensure!(doc.is_object(), "expected a look object");
        // Like JSON.parse, treat 1, 1.0 and 1e0 as the same version.
        ensure!(
            doc["version"].as_f64() == Some(1.0),
            "missing or unsupported look version"
        );
        doc["version"] = json!(1);
        let look: Self = serde_json::from_value(doc).context("invalid look settings")?;
        for (id, gain) in &look.gains {
            ensure!(
                SURFACES.iter().any(|s| s.0 == id) || UNSUPPORTED.contains(&id.as_str()),
                "unknown look effect {id:?}"
            );
            ensure!(
                (0.0..=1.0).contains(gain),
                "look gain {id} must be in [0, 1]"
            );
        }
        Ok(look)
    }

    /// Return the original bytes on a disabled or ineffective look.
    pub fn apply<'a>(&self, bytes: &'a [u8]) -> Result<(Cow<'a, [u8]>, LookReport)> {
        let mut glb = AnimatedGlb::parse(bytes)
            .context("use a self-contained uncompressed GLB with embedded PNG/JPEG maps")?
            .into_glb();
        ensure!(
            glb.json.len() + glb.bin.as_deref().unwrap_or_default().len() + 28 == bytes.len(),
            "unexpected additional GLB chunks"
        );
        let mut report = LookReport {
            enabled: self.enabled,
            approximation: APPROXIMATION,
            unsupported: UNSUPPORTED,
            applied: Vec::new(),
            skipped: Vec::new(),
        };
        if !self.enabled {
            return Ok((Cow::Borrowed(bytes), report));
        }
        let mut root: Value = serde_json::from_slice(&glb.json)?;
        for ext in root["extensionsUsed"].as_array().into_iter().flatten() {
            if matches!(
                ext.as_str(),
                Some(
                    "EXT_meshopt_compression"
                        | "KHR_draco_mesh_compression"
                        | "EXT_texture_webp"
                        | "KHR_texture_basisu"
                )
            ) {
                anyhow::bail!("use the uncompressed PNG/JPEG source for Jolteon ({ext})");
            }
        }
        let hints = material_hints(&root);
        for (i, hint) in hints.into_iter().enumerate() {
            let material = &mut root["materials"][i];
            let name = material["name"].as_str().unwrap_or_default().to_owned();
            let id = match hint {
                Ok(id) => id,
                Err(reason) => {
                    report
                        .skipped
                        .push(json!({"material":i,"name":name,"reason":reason}));
                    continue;
                }
            };
            let Some(&(_, default, _, tint, polish)) = SURFACES.iter().find(|s| s.0 == id) else {
                report.skipped.push(json!({"material":i,"name":name,"effect":id,"reason":"requires UV chart masking"}));
                continue;
            };
            let gain = self.gains.get(id).copied().unwrap_or(default);
            if gain == 0.0 {
                report
                    .skipped
                    .push(json!({"material":i,"name":name,"effect":id,"reason":"zero gain"}));
                continue;
            }
            let pbr = &mut material["pbrMetallicRoughness"];
            let r = pbr
                .get("roughnessFactor")
                .and_then(Value::as_f64)
                .unwrap_or(1.0);
            let roughness = if polish == 0.0 {
                r
            } else {
                r + gain * ((r + polish).clamp(0.065, 1.0) - r)
            };
            let mut color: [f64; 4] = match pbr.get("baseColorFactor") {
                Some(value) => serde_json::from_value(value.clone())?,
                None => [1.0; 4],
            };
            let before = color;
            for c in &mut color[..3] {
                *c = (*c * (1.0 + tint * gain)).clamp(0.0, 1.0);
            }
            if roughness == r && color == before {
                report.skipped.push(json!({"material":i,"name":name,"effect":id,"reason":"unchanged at factor limits"}));
                continue;
            }
            if roughness != r {
                pbr["roughnessFactor"] = json!(roughness);
            }
            if color != before {
                pbr["baseColorFactor"] = json!(color);
            }
            report
                .applied
                .push(json!({"material":i,"name":name,"effect":id,"gain":gain,
                "roughness":[r,roughness],"baseColor":[before,color]}));
        }
        if report.applied.is_empty() {
            return Ok((Cow::Borrowed(bytes), report));
        }
        glb.json = Cow::Owned(serde_json::to_vec(&root)?);
        Ok((Cow::Owned(glb.to_vec()?), report))
    }
}

#[derive(Debug, Serialize)]
pub struct LookReport {
    pub enabled: bool,
    pub approximation: &'static str,
    pub unsupported: &'static [&'static str],
    pub applied: Vec<Value>,
    pub skipped: Vec<Value>,
}

type Hint = std::result::Result<&'static str, &'static str>;

fn tags(name: &str) -> Result<Option<&'static str>, &'static str> {
    // Split lowerCamelCase and punctuation, never substrings (e.g. "hotplate").
    let mut words = String::new();
    let mut lower = false;
    for c in name.chars() {
        if lower && c.is_ascii_uppercase() {
            words.push(' ');
        }
        words.push(if c.is_ascii_alphabetic() {
            c.to_ascii_lowercase()
        } else {
            ' '
        });
        lower = c.is_ascii_lowercase();
    }
    let mut hits = SURFACES.iter().filter(|s| {
        s.2.split_whitespace()
            .any(|tag| words.split_whitespace().any(|word| tag == word))
    });
    let first = hits.next().map(|s| s.0);
    if hits.next().is_some() {
        Err("ambiguous finish")
    } else {
        Ok(first)
    }
}

fn surface(material: &Value, mesh: &Value, node: &Value) -> Hint {
    if material["extensions"].get("KHR_materials_unlit").is_some()
        || material["extensions"]
            .get("KHR_materials_pbrSpecularGlossiness")
            .is_some()
    {
        return Err("material does not use metallic-roughness shading");
    }
    for item in [material, node, mesh] {
        let effect = &item["extras"]["bluedraftShader"];
        if !effect.is_null() {
            if effect == "response" {
                return Ok("response");
            }
            return SURFACES
                .iter()
                .find(|s| effect == s.0)
                .map(|s| s.0)
                .ok_or("explicit opt-out or unknown surface shader");
        }
    }
    // Match the viewer's optical guard after explicit tags. Emissive
    // textures are protected even if the current emission factor is black.
    let extensions = &material["extensions"];
    let emissive = extensions["KHR_materials_emissive_strength"]["emissiveStrength"]
        .as_f64()
        .unwrap_or(1.0)
        > 0.0
        && material["emissiveFactor"].as_array().is_some_and(|rgb| {
            rgb.iter()
                .any(|channel| channel.as_f64().is_some_and(|v| v > 0.0))
        });
    if matches!(material["alphaMode"].as_str(), Some("MASK" | "BLEND"))
        || material["alphaTest"].as_f64().is_some_and(|v| v > 0.0)
        || extensions["KHR_materials_transmission"]["transmissionFactor"]
            .as_f64()
            .is_some_and(|v| v > 0.0)
        || material.get("emissiveTexture").is_some()
        || emissive
    {
        return Err("optical material requires an explicit finish");
    }
    for item in [material, node, mesh] {
        if let Some(id) = tags(item["name"].as_str().unwrap_or_default())? {
            return Ok(id);
        }
    }
    let pbr = &material["pbrMetallicRoughness"];
    let extras = &material["extras"];
    if pbr.get("metallicRoughnessTexture").is_some() {
        if pbr.get("baseColorTexture").is_some()
            && extras["roughness"] == "inferred"
            && extras["frontEnd"].is_number()
            && extras["sideStart"].is_number()
        {
            return Ok("response");
        }
    } else if pbr["metallicFactor"]
        .as_f64()
        .is_some_and(|v| (0.85..=1.0).contains(&v))
    {
        return Ok("metal");
    }
    Err("no supported finish cue")
}

// One factor affects every primitive and every instance using the material.
// A disagreement (including an opt-out) must not spill onto unrelated parts.
fn material_hints(root: &Value) -> Vec<Hint> {
    let mut hints = vec![None; root["materials"].as_array().map_or(0, Vec::len)];
    for node in root["nodes"].as_array().into_iter().flatten() {
        let Some(mesh) = node["mesh"]
            .as_u64()
            .and_then(|i| root["meshes"].get(i as usize))
        else {
            continue;
        };
        for primitive in mesh["primitives"].as_array().into_iter().flatten() {
            let Some(index) = primitive["material"].as_u64().map(|i| i as usize) else {
                continue;
            };
            let hint = surface(&root["materials"][index], mesh, node);
            hints[index] = Some(match hints[index] {
                Some(prev) if prev != hint => Err("conflicting uses of shared material"),
                _ => hint,
            });
        }
    }
    hints
        .into_iter()
        .map(|h| h.unwrap_or(Err("unused material")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_accepts_only_catalog_gains() {
        let schema: Value =
            serde_json::from_str(include_str!("../../../schemas/bdlook-v1.schema.json")).unwrap();
        let ids = schema["properties"]["gains"]["propertyNames"]["enum"]
            .as_array()
            .unwrap();
        let mut look = json!({"version":1, "enabled":true, "gains":{}});
        for id in ids {
            look["gains"][id.as_str().unwrap()] = json!(0.17);
        }
        let parsed = Look::parse(&serde_json::to_vec(&look).unwrap()).unwrap();
        assert_eq!(parsed.gains.len(), 12);
        assert_eq!(parsed.gains.len(), SURFACES.len() + UNSUPPORTED.len());
        for bad in [
            json!({"version":1,"enabled":true,"gains":{"future":0.2}}),
            json!({"version":1,"enabled":false,"gains":{"foam":-0.001}}),
            json!({"version":1,"enabled":false,"gains":{"foam":1.001}}),
            json!({"version":1,"enabled":true,"gains":{"nap":"0.5"}}),
            json!({"version":1,"enabled":true,"gains":{"nap":null}}),
            json!({"version":1,"enabled":true,"gains":{},"path":"../x"}),
            json!({"version":1,"enabled":true}),
            json!({"version":1,"enabled":1,"gains":{}}),
            json!({"version":2,"enabled":true,"gains":{}}),
            json!([1, true, {}]),
        ] {
            assert!(
                Look::parse(&serde_json::to_vec(&bad).unwrap()).is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn names_and_overrides_follow_material_then_part_priority() {
        let node = json!({"name":"blueVelvet"});
        let mesh = json!({"name":"oak"});
        let none = Value::Null;
        assert_eq!(
            surface(&json!({"name":"whitePorcelain"}), &mesh, &node),
            Ok("glaze")
        );
        assert_eq!(surface(&none, &mesh, &node), Ok("nap"));
        assert_eq!(surface(&none, &mesh, &none), Ok("timber"));
        assert_eq!(
            surface(
                &json!({"name":"latte"}),
                &mesh,
                &json!({"extras":{"bluedraftShader":"stone"}})
            ),
            Ok("stone")
        );
        assert_eq!(
            surface(
                &json!({"extras":{"bluedraftShader":"foam"}}),
                &mesh,
                &json!({"extras":{"bluedraftShader":"stone"}})
            ),
            Ok("foam")
        );
        assert!(surface(&json!({"name":"velvet maple"}), &mesh, &node).is_err());
        assert!(surface(
            &json!({"name":"ceramic","extras":{"bluedraftShader":false}}),
            &mesh,
            &node
        )
        .is_err());
        assert!(surface(
            &json!({"name":"porcelain","extras":{"bluedraftShader":"off"}}),
            &mesh,
            &node
        )
        .is_err());
        assert!(surface(&json!({"name":"matchbox rosewood"}), &none, &none).is_err());
        let mut metal = json!({"pbrMetallicRoughness":{"metallicFactor":0.85}});
        assert_eq!(surface(&metal, &none, &none), Ok("metal"));
        metal["pbrMetallicRoughness"]["metallicRoughnessTexture"] = json!({"index":0});
        assert!(surface(&metal, &none, &none).is_err());
        metal["pbrMetallicRoughness"]["baseColorTexture"] = json!({"index":1});
        metal["extras"] = json!({"roughness":"inferred","frontEnd":0.37,"sideStart":0.65});
        assert_eq!(surface(&metal, &none, &none), Ok("response"));
    }

    #[test]
    fn optical_materials_need_an_explicit_finish() {
        let mesh = json!({"name":"ceramic"});
        let node = Value::Null;
        for mut material in [
            json!({"alphaMode":"MASK"}),
            json!({"alphaMode":"BLEND"}),
            json!({"alphaTest":0.01}),
            json!({"extensions":{"KHR_materials_transmission":{"transmissionFactor":0.4}}}),
            json!({"emissiveTexture":{"index":0}}),
            json!({"emissiveFactor":[0.0,0.0,0.01]}),
        ] {
            assert!(surface(&material, &mesh, &node).is_err(), "{material}");
            material["extras"] = json!({"bluedraftShader":"foam"});
            assert_eq!(surface(&material, &mesh, &node), Ok("foam"));
        }
        let dark = json!({"emissiveFactor":[1,1,1],
            "extensions":{"KHR_materials_emissive_strength":{"emissiveStrength":0}}});
        assert_eq!(surface(&dark, &mesh, &node), Ok("glaze"));
    }

    #[test]
    fn look_size_is_bounded_in_bytes() {
        let mut source = br#"{"version":1.0,"enabled":true,"gains":{"glaze":1,"foam":0}}"#.to_vec();
        source.resize(16_384, b' ');
        assert!(Look::parse(&source).is_ok());
        source.push(b' ');
        assert!(Look::parse(&source).is_err());
    }

    #[test]
    fn shared_material_must_have_consistent_usage() {
        let mut root = json!({"materials":[{}],"meshes":[{"primitives":[{"material":0}]}],
            "nodes":[{"mesh":0,"name":"walnut"},{"mesh":0,"name":"velvet"}]});
        assert!(material_hints(&root)[0].is_err());
        root["nodes"][1]["name"] = json!("wood");
        assert_eq!(material_hints(&root), vec![Ok("timber")]);
        root["nodes"][1]["extras"] = json!({"bluedraftShader":false});
        assert!(material_hints(&root)[0].is_err());
    }
}
