//! Baker can embed WebP without a PNG fallback. gltf-rs 1.4 knows only
//! core image sources, so resolve EXT_texture_webp before validating the
//! document, then decode the original bytes with the engine's image crate.
use anyhow::{ensure, Context, Result};
use gltf::{buffer, image as gltf_image, Document, Gltf};
use std::{fs::File, io::BufReader, path::Path};

const WEBP: &str = "EXT_texture_webp";

fn resolve_sources(mut root: gltf::json::Root) -> Result<Document> {
    let mut has_webp = false;
    for texture in &mut root.textures {
        let Some(extension) = texture
            .extensions
            .as_mut()
            .and_then(|ext| ext.others.remove(WEBP))
        else {
            continue;
        };
        let id = extension["source"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .context("Invalid EXT_texture_webp source")?;
        let image = root
            .images
            .get(id as usize)
            .context("Missing EXT_texture_webp image")?;
        ensure!(
            image.buffer_view.is_some()
                && image
                    .mime_type
                    .as_ref()
                    .is_some_and(|m| m.0 == "image/webp"),
            "Expected an embedded image/webp buffer view"
        );
        texture.source = gltf::json::Index::new(id);
        has_webp = true;
    }
    if has_webp {
        root.extensions_required.retain(|s| s != WEBP);
        root.extensions_used.retain(|s| s != WEBP);
    }
    // Keep full validation for the resolved references and other extensions.
    Ok(Document::from_json(root)?)
}

pub(crate) fn open(path: &Path) -> Result<(Document, Vec<buffer::Data>)> {
    let reader = BufReader::new(File::open(path)?);
    let file = Gltf::from_reader_without_validation(reader)?;
    let doc = resolve_sources(file.document.into_json())?;
    let buffers = gltf::import_buffers(&doc, path.parent(), file.blob)?;
    Ok((doc, buffers))
}

pub(crate) fn images(
    doc: &Document,
    buffers: &[buffer::Data],
    path: &Path,
) -> Result<Vec<gltf_image::Data>> {
    doc.images()
        .map(|item| {
            if let gltf_image::Source::View { view, mime_type } = item.source() {
                let bytes = buffers
                    .get(view.buffer().index())
                    .and_then(|buf| buf.0.get(view.offset()..))
                    .and_then(|tail| tail.get(..view.length()))
                    .context("Image view exceeds its buffer")?;
                if mime_type == "image/webp" {
                    let rgba =
                        image::load_from_memory_with_format(bytes, image::ImageFormat::WebP)?
                            .into_rgba8();
                    return Ok(gltf_image::Data {
                        width: rgba.width(),
                        height: rgba.height(),
                        format: gltf_image::Format::R8G8B8A8,
                        pixels: rgba.into_raw(),
                    });
                }
            }
            Ok(gltf_image::Data::from_source(
                item.source(),
                path.parent(),
                buffers,
            )?)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageEncoder;
    use serde_json::json;

    fn reference(len: usize) -> serde_json::Value {
        json!({
            "asset":{"version":"2.0"}, "extensionsUsed":[WEBP],"extensionsRequired":[WEBP],
            "buffers":[{"byteLength":len}],"bufferViews":[{"buffer":0,"byteLength":len}],
            "images":[{"bufferView":0,"mimeType":"image/webp"}],
            "textures":[{"extensions":{"EXT_texture_webp":{"source":0}}}]
        })
    }

    #[test]
    fn resolves_and_decodes_embedded_webp_without_fallback() {
        let mut bytes = vec![];
        let rgba = [12, 36, 68, 250, 210, 180, 120, 255];
        image::codecs::webp::WebPEncoder::new_lossless(&mut bytes)
            .write_image(&rgba, 2, 1, image::ExtendedColorType::Rgba8)
            .unwrap();
        let doc = resolve_sources(serde_json::from_value(reference(bytes.len())).unwrap()).unwrap();
        assert_eq!(doc.textures().next().unwrap().source().index(), 0);
        let maps = images(&doc, &[buffer::Data(bytes)], Path::new("bake.glb")).unwrap();
        assert_eq!(maps[0].pixels, rgba);
        assert!(images(&doc, &[buffer::Data(vec![0; 4])], Path::new("bake.glb")).is_err());
    }

    #[test]
    fn retains_validation_for_invalid_webp_and_unhandled_required_extensions() {
        let mut invalid = reference(16);
        invalid["textures"][0]["extensions"][WEBP]["source"] = json!(7);
        assert!(resolve_sources(serde_json::from_value(invalid).unwrap()).is_err());
        let mut other = reference(16);
        other["extensionsRequired"] = json!([WEBP, "EXAMPLE_unsupported"]);
        assert!(resolve_sources(serde_json::from_value(other).unwrap()).is_err());
    }
}
