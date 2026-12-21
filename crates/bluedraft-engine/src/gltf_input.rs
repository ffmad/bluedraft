//! Baker can embed WebP without a PNG fallback. gltf-rs 1.4 knows only
//! core image sources, so resolve EXT_texture_webp before validating the
//! document, then decode the original bytes with the engine's image crate.
use anyhow::{ensure, Context, Result};
use gltf::{buffer, image as gltf_image, Document, Gltf};
use std::{fs::File, io::BufReader, path::Path};

const WEBP: &str = "EXT_texture_webp";

pub(crate) fn resolve_sources(mut root: gltf::json::Root) -> Result<Document> {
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
    decode(path, file)
}

// Capture the identity of exactly the GLB we validate, even when a live builder
// replaces the path while a check is running. External .gltf has no single blob.
pub(crate) fn verified_input(path: &Path) -> Result<(Document, Vec<buffer::Data>, String)> {
    let bytes = std::fs::read(path)?;
    let hash = if bytes.starts_with(b"glTF") {
        crate::digest::sha256_hex(&bytes)
    } else {
        String::new()
    };
    let file = Gltf::from_slice_without_validation(&bytes)?;
    drop(bytes);
    let (doc, buffers) = decode(path, file)?;
    Ok((doc, buffers, hash))
}

pub(crate) fn verified_meshes(
    path: &Path,
    scale: f64,
) -> Result<(Vec<crate::mesh::TriMesh>, String)> {
    let (doc, buffers, hash) = verified_input(path)?;
    Ok((crate::mesh::meshes_from_scene(&doc, &buffers, scale), hash))
}

fn decode(path: &Path, file: Gltf) -> Result<(Document, Vec<buffer::Data>)> {
    let doc = resolve_sources(file.document.into_json())?;
    let buffers = gltf::import_buffers(&doc, path.parent(), file.blob)?;
    Ok((doc, buffers))
}

fn view_bytes<'a>(view: &buffer::View<'_>, buffers: &'a [buffer::Data]) -> Result<&'a [u8]> {
    buffers
        .get(view.buffer().index())
        .and_then(|buf| buf.0.get(view.offset()..))
        .and_then(|tail| tail.get(..view.length()))
        .context("Image view exceeds its buffer")
}

fn decode_map(
    item: &gltf_image::Image<'_>,
    buffers: &[buffer::Data],
    path: &Path,
) -> Result<gltf_image::Data> {
    if let gltf_image::Source::View { view, mime_type } = item.source() {
        let bytes = view_bytes(&view, buffers)?;
        if mime_type == "image/webp" {
            let rgba =
                image::load_from_memory_with_format(bytes, image::ImageFormat::WebP)?.into_rgba8();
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
}

// Only parallelize embedded sources with known bounds. Small, external,
// oversized or malformed sources use the original serial decoder.
fn batch_bytes(item: &gltf_image::Image<'_>, buffers: &[buffer::Data]) -> Option<u64> {
    use image::{ImageDecoder, ImageFormat, ImageReader};
    let gltf_image::Source::View { view, mime_type } = item.source() else {
        return None;
    };
    if view.length() < 64 * 1024 {
        return None;
    }
    let format = match mime_type {
        "image/png" => ImageFormat::Png,
        "image/jpeg" => ImageFormat::Jpeg,
        "image/webp" => ImageFormat::WebP,
        _ => return None,
    };
    let bytes = view_bytes(&view, buffers).ok()?;
    let decoder = ImageReader::with_format(std::io::Cursor::new(bytes), format)
        .into_decoder()
        .ok()?;
    let (w, h) = decoder.dimensions();
    let rgba = (w as u64 * h as u64).checked_mul(4)?;
    Some(decoder.total_bytes().max(rgba))
}

pub(crate) fn images(
    doc: &Document,
    buffers: &[buffer::Data],
    path: &Path,
) -> Result<Vec<gltf_image::Data>> {
    let lanes = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(6);
    decode_images(doc, buffers, path, lanes)
}

fn decode_images(
    doc: &Document,
    buffers: &[buffer::Data],
    path: &Path,
    lanes: usize,
) -> Result<Vec<gltf_image::Data>> {
    let items: Vec<_> = doc.images().collect();
    let mut output = Vec::with_capacity(items.len());
    let decode = |item: &gltf_image::Image<'_>| decode_map(item, buffers, path);
    while output.len() < items.len() {
        let remaining = &items[output.len()..];
        let mut count = 0;
        if lanes > 1 && remaining.len() > 1 {
            // Limit decoded payload in flight, independent of compressed size.
            let mut budget = 128u64 * 1024 * 1024;
            for item in remaining.iter().take(lanes) {
                let Some(left) = batch_bytes(item, buffers).and_then(|n| budget.checked_sub(n))
                else {
                    break;
                };
                budget = left;
                count += 1;
            }
        }
        if count < 2 {
            output.push(decode(&remaining[0])?);
            continue;
        }
        // Verify and append in glTF index order, including the first error.
        std::thread::scope(|scope| -> Result<()> {
            let workers: Vec<_> = remaining[1..count]
                .iter()
                .map(|item| scope.spawn(move || decode(item)))
                .collect();
            output.push(decode(&remaining[0])?);
            for task in workers {
                output.push(task.join().expect("image decoder panicked")?);
            }
            Ok(())
        })?;
    }
    Ok(output)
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
    fn embedded_batches_match_serial_pixels_formats_and_first_failure() {
        let mut fixture = json!({
            "asset":{"version":"2.0"}, "buffers":[], "bufferViews":[], "images":[]
        });
        let mut buffers = Vec::new();
        let mut state = 7u32;
        for i in 0..4 {
            let side = if i == 3 { 8 } else { 192 };
            let pixels: Vec<u8> = (0..side * side * 3)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    state as u8
                })
                .collect();
            let mut bytes = Vec::new();
            let mime = if i == 2 {
                image::codecs::webp::WebPEncoder::new_lossless(&mut bytes)
                    .write_image(&pixels, side, side, image::ExtendedColorType::Rgb8)
                    .unwrap();
                "image/webp"
            } else {
                image::codecs::png::PngEncoder::new(&mut bytes)
                    .write_image(&pixels, side, side, image::ExtendedColorType::Rgb8)
                    .unwrap();
                "image/png"
            };
            fixture["buffers"]
                .as_array_mut()
                .unwrap()
                .push(json!({"byteLength":bytes.len()}));
            fixture["bufferViews"]
                .as_array_mut()
                .unwrap()
                .push(json!({"buffer":i,"byteLength":bytes.len()}));
            fixture["images"]
                .as_array_mut()
                .unwrap()
                .push(json!({"bufferView":i,"mimeType":mime}));
            buffers.push(buffer::Data(bytes));
        }
        let doc = resolve_sources(serde_json::from_value(fixture).unwrap()).unwrap();
        let path = Path::new("mixed.glb");
        for (i, item) in doc.images().enumerate() {
            assert_eq!(batch_bytes(&item, &buffers).is_some(), i < 3);
        }
        let serial = decode_images(&doc, &buffers, path, 1).unwrap();
        let parallel = decode_images(&doc, &buffers, path, 3).unwrap();
        assert_eq!(serial.len(), parallel.len());
        for (a, b) in serial.iter().zip(parallel) {
            assert_eq!((a.width, a.height, a.format), (b.width, b.height, b.format));
            assert_eq!(a.pixels, b.pixels);
        }
        buffers[1].0[100] ^= 1;
        buffers[2].0.clear();
        let first = decode_images(&doc, &buffers, path, 1).unwrap_err();
        let second = decode_images(&doc, &buffers, path, 3).unwrap_err();
        assert_eq!(format!("{first:#}"), format!("{second:#}"));
        assert!(!first.to_string().contains("exceeds its buffer"));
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
