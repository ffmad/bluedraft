//! Project source pixels onto the detected plate's local UVs. No OCR,
//! replacement text or hidden media access. Only explicitly opted-in plates
//! produce textures in an exported package.
use super::{Interpretation, MarkKind};
use crate::schema::BlueprintSpec;
use anyhow::{ensure, Context, Result};
use glam::DVec2 as P;
use image::RgbImage;
use std::{
    io::Write,
    path::{Path, PathBuf},
};

pub(super) fn material(
    r: &Interpretation,
    spec: &BlueprintSpec,
    input: &Path,
) -> Result<Vec<(PathBuf, Vec<u8>)>> {
    let auto = r
        .automatic
        .as_ref()
        .context("sampling needs a proposed RGB capture")?;
    let im = bluedraft_spatial::intake::working_image(input)?.into_rgb8();
    ensure!(
        Some([im.width(), im.height()]) == r.image_size
            && crate::digest::sha256_hex(im.as_raw()) == auto.image_digest,
        "source image changed"
    );
    let mut files = vec![];
    let mut decals = vec![];
    for (i, m) in r
        .marks
        .iter()
        .filter(|m| m.kind == MarkKind::Plate)
        .enumerate()
    {
        let pts = m.points();
        let u = pts[1] - pts[0];
        let normal = u.normalize().perp();
        let v = normal * normal.dot(pts[2] - pts[0]);
        let w = (u.length() * 4.).ceil().clamp(16., 1024.) as u32;
        let h = (v.length() * 4.).ceil().clamp(16., 1024.) as u32;
        let art = RgbImage::from_fn(w, h, |x, y| {
            let uv = pts[0] + u * ((x as f64 + 0.5) / w as f64) + v * ((y as f64 + 0.5) / h as f64);
            sample(&im, uv)
        });
        let mut buffer = std::io::Cursor::new(Vec::new());
        art.write_to(&mut buffer, image::ImageFormat::Png)?;
        let name = format!("capture{i}");
        let path = format!("decals/{name}.png");
        decals.push(serde_json::json!({"name":name,"map":path,"preset":"silkscreen","scuff":0.0,"metallic":0.03,"roughness":0.44}));
        files.push((PathBuf::from(path), buffer.into_inner()));
    }
    if !files.is_empty() {
        let mut bake = crate::layout::resolved(spec)?.bake;
        bake["decals"] = serde_json::json!(decals);
        files.push(("bake_config.json".into(), serde_json::to_vec_pretty(&bake)?));
    }
    Ok(files)
}

fn sample(im: &RgbImage, p: P) -> image::Rgb<u8> {
    let uv = p.clamp(
        P::ZERO,
        P::new((im.width() - 1) as f64, (im.height() - 1) as f64),
    );
    let [x, y] = uv.floor().as_uvec2().to_array();
    let [a, b] = uv.fract().to_array();
    let get = |i: u32, j: u32, k: usize| {
        im.get_pixel(i.min(im.width() - 1), j.min(im.height() - 1))
            .0[k] as f64
    };
    image::Rgb(std::array::from_fn(|k| {
        let row = |j| get(x, j, k) * (1. - a) + get(x + 1, j, k) * a;
        (row(y) * (1. - b) + row(y + 1) * b).round() as u8
    }))
}

// Never replace a user file, including a custom baker recipe. Roll back
// only files created here if any write in the export fails.
pub(super) fn save(root: &Path, entries: Vec<(PathBuf, Vec<u8>)>) -> Result<()> {
    use std::fs;
    let mut created = vec![];
    let write = || -> Result<()> {
        for (key, data) in entries {
            let path = root.join(key);
            let parent = path.parent().context("missing export directory")?;
            if parent != root {
                if !parent.try_exists()? {
                    fs::create_dir(parent)?;
                }
                ensure!(
                    parent.symlink_metadata()?.is_dir(),
                    "expected local decals folder"
                );
            }
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .context("write a new blueprint, existing files are preserved")?;
            created.push(path);
            file.write_all(&data)?;
        }
        Ok(())
    };
    let result = write();
    if result.is_err() {
        for file in created {
            let _ = fs::remove_file(file);
        }
    }
    result
}
