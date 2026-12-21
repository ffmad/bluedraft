//! Photo reconstruction with explicit separation of measured spans, visible
//! projections and estimated thickness. No remote providers or shared state.
mod appearance;
mod calibration;
#[cfg(target_arch = "wasm32")]
pub mod draft;
mod export;
pub mod fusion;
mod mask;
mod opening;
mod prior;
mod register;
mod room;
mod shape;
mod shape_field;
pub use shape_field::shape_input;
mod side_fit;
mod volume;
use anyhow::{ensure, Context, Result};
use export::Mesh;
use glam::Vec3;
use image::{GrayImage, ImageDecoder, RgbImage};
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};
pub struct Options {
    pub image: Option<PathBuf>,
    pub out: PathBuf,
    pub room: Option<PathBuf>,
    pub side: Option<PathBuf>,
    pub room_depth: Option<PathBuf>,
    pub sparse_depth: Option<PathBuf>,
    pub object_depth: Option<PathBuf>,
    pub width_mm: Option<f32>,
    pub focus: Option<[f32; 2]>,
    pub place: Option<[f32; 2]>,
    pub thickness: f32,
    pub fov: f32,
}
pub fn coord(v: Option<String>) -> Result<Option<[f32; 2]>> {
    v.map(|s| {
        let (a, b) = s.split_once(',').context("Expected normalized x,y")?;
        let pair = [a.trim().parse::<f32>()?, b.trim().parse::<f32>()?];
        ensure!(
            pair.iter().all(|v| (0.0..=1.0).contains(v)),
            "Coordinates must lie inside the photo"
        );
        Ok(pair)
    })
    .transpose()
}
fn write_new(p: &Path, data: &[u8]) -> Result<()> {
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(p)
        .with_context(|| {
            format!(
                "Cannot create {}. Choose a fresh output directory.",
                p.display()
            )
        })?;
    f.write_all(data)?;
    Ok(())
}
fn read_img(path: &Path) -> Result<RgbImage> {
    Ok(decode(path)?.into_rgb8())
}
fn decode(path: &Path) -> Result<image::DynamicImage> {
    let mut decode = image::ImageReader::open(path)?
        .with_guessed_format()?
        .into_decoder()?;
    let (w, h) = decode.dimensions();
    ensure!(
        w.min(h) >= 48 && w.max(h) <= 16384 && w as u64 * h as u64 <= 48_000_000,
        "Use a photo between 48 px and 48 megapixels"
    );
    let orientation = decode.orientation()?;
    let mut rgb = image::DynamicImage::from_decoder(decode)?;
    rgb.apply_orientation(orientation);
    if w.max(h) > 1280 {
        rgb = rgb.resize(1280, 1280, image::imageops::FilterType::Triangle)
    }
    Ok(rgb)
}

struct Subject {
    image: RgbImage,
    mask: GrayImage,
    alpha: bool,
}
fn isolate(raw: image::DynamicImage, focus: Option<[f32; 2]>) -> Result<Subject> {
    // A nontrivial matte is stronger evidence than background contrast.
    // RGB under transparent pixels can be entirely unrelated to the subject.
    let alpha = raw
        .color()
        .has_alpha()
        .then(|| raw.to_rgba8())
        .and_then(|rgba| {
            let count = rgba.pixels().filter(|p| p.0[3] < 128).count();
            (count > rgba.as_raw().len() / 4000).then(|| {
                GrayImage::from_fn(rgba.width(), rgba.height(), |x, y| {
                    image::Luma([if rgba[(x, y)][3] >= 128 { 255 } else { 0 }])
                })
            })
        });
    let image = raw.into_rgb8();
    let explicit = alpha.is_some();
    let mask = if let Some(mut m) = alpha {
        mask::select_alpha(&image, &mut m, focus)?;
        m
    } else {
        mask::segment(&image, focus)?
    };
    volume::bounds(&mask)?;
    Ok(Subject {
        image,
        mask,
        alpha: explicit,
    })
}
struct Field {
    w: usize,
    h: usize,
    data: Vec<f32>,
    low: f32,
    high: f32,
}
impl Field {
    fn read(path: &Path, img: &RgbImage) -> Result<Self> {
        let len = fs::metadata(path)?.len();
        ensure!((24..=32_000_008).contains(&len), "Invalid depth size");
        let b = fs::read(path)?;
        let w = u32::from_le_bytes(b[0..4].try_into()?) as usize;
        let h = u32::from_le_bytes(b[4..8].try_into()?) as usize;
        ensure!(
            w.min(h) >= 2 && w.max(h) <= 8192 && w * h * 4 + 8 == b.len(),
            "Invalid depth shape"
        );
        let ratio = w as f32 * img.height() as f32 / (h as f32 * img.width() as f32);
        ensure!(
            (0.90..1.10).contains(&ratio),
            "Depth aspect ratio disagrees with photo"
        );
        let data: Vec<f32> = b[8..]
            .chunks_exact(4)
            .map(|a| f32::from_le_bytes(a.try_into().unwrap()))
            .collect();
        ensure!(
            data.iter().all(|x| x.is_finite() && x.abs() <= 1e6),
            "Invalid depth"
        );
        let mut q: Vec<f32> = data.iter().step_by(7).copied().collect();
        q.sort_by(f32::total_cmp);
        let low = q[q.len() / 100];
        let high = q[q.len() * 99 / 100];
        ensure!(high - low > 1e-4, "Insufficient variation in depth map");
        Ok(Self {
            w,
            h,
            data,
            low,
            high,
        })
    }
    fn at(&self, u: f32, v: f32) -> f32 {
        let x = (u * (self.w as f32 - 1.)).clamp(0., self.w as f32 - 1.);
        let y = (v * (self.h as f32 - 1.)).clamp(0., self.h as f32 - 1.);
        let i = x.floor() as usize;
        let j = y.floor() as usize;
        let line = |k: usize| {
            self.data[k * self.w + i] * (1. - x.fract())
                + self.data[k * self.w + (i + 1).min(self.w - 1)] * x.fract()
        };
        line(j) * (1. - y.fract()) + line((j + 1).min(self.h - 1)) * y.fract()
    }
}
// A coincident front crop is not a second baseline. Compare foreground
// appearance before registering masks. Even highly incompatible objects can
// produce perfect vertical overlap once normalized by height.
fn incompatible_view(rgb: &RgbImage, mask: &GrayImage, other: &Subject) -> Option<&'static str> {
    if rgb == &other.image && mask == &other.mask {
        return Some("duplicate");
    }
    fn signature(img: &RgbImage, m: &GrayImage) -> ([f32; 3], f32) {
        let mut chroma = Vec::new();
        let mut n = 0;
        let mut mean = [0.; 3];
        for (p, a) in img.pixels().zip(m.pixels()) {
            if a[0] < 128 {
                continue;
            }
            let v = p.0.map(|q| q as f32);
            let denom = (v[0] + v[1] + v[2] + 24.) / 3.;
            for k in 0..3 {
                mean[k] += (v[k] + 8.) / denom;
            }
            chroma.push((denom - 8.) / 255.);
            n += 1;
        }
        chroma.sort_unstable_by(f32::total_cmp);
        (
            mean.map(|q| q / n.max(1) as f32),
            chroma.get(n / 2).copied().unwrap_or(0.),
        )
    }
    let (lhs, light) = signature(rgb, mask);
    let (rhs, light_b) = signature(&other.image, &other.mask);
    let dist = lhs
        .iter()
        .zip(rhs)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f32>()
        .sqrt();
    if dist > 0.98 || (dist > 0.47 && (light - light_b).abs() > 0.42) {
        Some("appearance_conflict")
    } else {
        None
    }
}

pub fn reconstruct(op: Options) -> Result<Value> {
    reconstruct_paired(op, None)
}

/// An optional second inverse-depth estimate belongs to the profile image.
/// Keep the public single-image and silhouette-only entry points unchanged.
pub fn reconstruct_paired(op: Options, profile_depth: Option<&Path>) -> Result<Value> {
    reconstruct_with_shape(op, profile_depth, None)
}

pub type ShapeSource<'a> = (&'a Path, fn(&[u8]) -> String);

pub fn reconstruct_with_shape(op: Options, profile_depth: Option<&Path>, prior: Option<ShapeSource<'_>>) -> Result<Value> {
    ensure!(prior.is_none() || (op.side.is_none() && op.image.is_some()),
        "Use the real side view instead of an inferred shape field");
    ensure!(
        profile_depth.is_none() || op.side.is_some(),
        "Profile depth requires a second photograph"
    );
    let t = std::time::Instant::now();
    ensure!(
        op.image.is_some() || op.room.is_some(),
        "Provide a detail or room photo"
    );
    ensure!(
        op.image.is_some()
            || (op.width_mm.is_none()
                && op.side.is_none()
                && op.object_depth.is_none()
                && op.focus.is_none()
                && op.place.is_none()),
        "Object options require a detail photo"
    );
    ensure!(
        op.room.is_some() || (op.place.is_none() && op.room_depth.is_none()),
        "Placement requires a room photo"
    );
    ensure!(
        op.sparse_depth.is_none() || op.room_depth.is_some(),
        "Sparse calibration requires a room depth field"
    );
    ensure!(
        (0.20..=3.).contains(&op.thickness) && (25.0..=125.).contains(&op.fov),
        "Invalid thickness or lens angle"
    );
    ensure!(
        op.focus
            .iter()
            .chain(op.place.iter())
            .flatten()
            .all(|a| (0.0..=1.0).contains(a)),
        "Invalid image coordinates"
    );
    if let Some(mm) = op.width_mm {
        ensure!(
            (1.0..=100000.).contains(&mm),
            "Width must be in millimetres"
        )
    }
    let out = &op.out;
    fs::create_dir_all(out)?;
    ensure!(
        ["photo.json", "object.glb", "scene.glb", "room.glb"]
            .iter()
            .all(|f| !out.join(f).exists()),
        "Choose a new output directory"
    );
    let obj = op
        .image
        .as_deref()
        .map(|p| isolate(decode(p)?, op.focus))
        .transpose()?;
    let context = op.room.as_deref().map(read_img).transpose()?;
    let mut report = json!({"schema":1,"scope":"local","scale":"relative","units":"relative",
        "width_mm":op.width_mm,"thickness":op.thickness,"focus":op.focus,
        "notes":[]});
    let mut object = None;
    let mut hit = None;
    let mut source_mask = None;
    if let Some(Subject {
        image: a,
        mask: m,
        alpha,
    }) = obj.as_ref()
    {
        let od = op
            .object_depth
            .as_deref()
            .map(|p| Field::read(p, a))
            .transpose()?;
        // Never reinterpret supplied transparency or a user-traced cutout.
        let corrected = od
            .as_ref()
            .filter(|_| !*alpha)
            .and_then(|f| opening::recover(a, m, f, op.focus));
        let m = corrected.as_ref().map_or(m, |(mask, _)| mask);
        let bounds = volume::bounds(m)?;
        let side = op
            .side
            .as_deref()
            .map(|p| isolate(decode(p)?, None))
            .transpose();
        let bad_side = side.is_err();
        let side = side.unwrap_or_default();
        let mismatch = side.as_ref().and_then(|s| incompatible_view(a, m, s));
        let mut side = side.filter(|_| mismatch.is_none());
        let sd = match (&side, profile_depth) {
            (Some(s), Some(path)) => Some(Field::read(path, &s.image)?),
            _ => None,
        };
        let mut side_open = 0;
        if let (Some(s), Some(d)) = (&mut side, &sd) {
            if !s.alpha {
                if let Some((corrected, count)) = opening::recover(&s.image, &s.mask, d, None) {
                    s.mask = corrected;
                    side_open = count;
                }
            }
        }
        let field = prior.map(|src| shape_field::Field3::read(src, a, m, op.image.as_deref())).transpose()?;
        let (mesh, mut evidence) = volume::fit_guided(
            a,
            m,
            od.as_ref(),
            side.as_ref(),
            sd.as_ref(),
            op.thickness,
            235,
            field.as_ref(),
        )?;
        if let Some(status) = evidence["shape_field"]["status"].as_str() {
            let note = if status == "applied" {
                "An optional model estimated hidden shape. Check against another photograph."
            } else {
                "Kept the local profile after checking the optional shape estimate."
            };
            report["notes"].as_array_mut().unwrap().push(json!(note));
        }
        if evidence["profile"] == "registered" && side_open > 0 {
            evidence["profile_openings"] = json!({"count":side_open,"provenance":"inferred","support":"backdrop_and_relative_depth"});
        }
        if let Some(reason) = mismatch {
            evidence["profile"] = json!("rejected");
            evidence["registration"] = json!(reason);
        }
        if bad_side {
            evidence["profile"] = json!("unusable");
        }
        evidence["segmentation"] = json!(if *alpha { "alpha" } else { "contrast" });
        if let Some((_, count)) = &corrected {
            evidence["openings"] = json!({"count":count,"provenance":"inferred","support":"backdrop_and_relative_depth"});
            report["notes"].as_array_mut().unwrap().push(json!(
                "Possible openings match the surrounding background in colour and estimated depth. Check holes before using the mesh."
            ));
        }
        if op.side.is_some() && evidence["profile"] != "registered" {
            report["notes"].as_array_mut().unwrap().push(json!(
                "The second view did not provide a consistent profile. Retained the single-view reconstruction."
            ));
        }
        if let Some(s) = context.as_ref() {
            hit = register::locate(s, a, m);
        }
        let width = op.width_mm.map_or(1., |v| v * 0.001);
        if op.width_mm.is_some() {
            report["scale"] = json!("user_width");
            report["units"] = json!("m");
        }
        export::save(&out.join("object.glb"), &[(&mesh, Vec3::ZERO, width)])?;
        report["object"] = json!({"file":"object.glb","width":width,"triangles":mesh.idx.len()/3,"bounds_px":bounds,
            "size":a.dimensions(),"depth":if od.is_some(){"estimated"}else{"silhouette"},"side_profile":evidence["profile"]=="registered","fit":evidence,
            "rear":"inferred","front":"photo_projected"});
        report["notes"]
            .as_array_mut()
            .unwrap()
            .push(json!("Rear surfaces and hidden details are inferred."));
        source_mask = Some(m.clone());
        object = Some(mesh);
    }
    if let Some(ctx) = context.as_ref() {
        let rd = op
            .room_depth
            .as_deref()
            .map(|p| Field::read(p, ctx))
            .transpose()?;
        let state = room::assemble(
            ctx,
            rd.as_ref(),
            object.as_ref(),
            source_mask.as_ref(),
            hit,
            &op,
            &mut report,
        )?;
        export::save(&out.join("room.glb"), &[(&state.room, Vec3::ZERO, 1.)])?;
        let mut nodes = vec![(&state.room, Vec3::ZERO, 1.)];
        if let (Some(m), Some((p, w))) = (&object, state.placement) {
            nodes.push((m, p, w))
        }
        export::save(&out.join("scene.glb"), &nodes)?;
    }
    report["elapsed_ms"] = json!(t.elapsed().as_millis() as u64);
    write_new(
        &out.join("photo.json"),
        &serde_json::to_vec_pretty(&report)?,
    )?;
    Ok(report)
}
#[cfg(test)]
mod tests;

/// Export per-corner charts with smooth geometric normals at UV seams.
/// No material identification or scale is implied by a video colour sample.
pub(crate) fn save_observed_mesh(
    path: &Path,
    xyz: &[[f32; 3]],
    tri: &[[u32; 3]],
    coords: &[[[f32; 2]; 3]],
    atlas: &RgbImage,
) -> Result<()> {
    ensure!(coords.len() == tri.len(), "mismatched triangle charts");
    let mut uv = vec![[0.; 2]; xyz.len()];
    let mut assigned = vec![false; xyz.len()];
    let mut split = vec![];
    for (face, (&t, c)) in tri.iter().zip(coords).enumerate() {
        for (corner, (&i, &q)) in t.iter().zip(c).enumerate() {
            let v = i as usize;
            ensure!(
                v < xyz.len() && q.iter().all(|x| x.is_finite()),
                "invalid observed surface chart"
            );
            if !assigned[v] {
                uv[v] = q;
                assigned[v] = true;
            } else if uv[v] != q {
                split.push((3 * face + corner, q));
            }
        }
    }
    let mesh = Mesh {
        xyz: xyz.iter().copied().map(Vec3::from_array).collect(),
        uv,
        idx: tri.iter().flatten().copied().collect(),
        profile: Some((1., split)),
        fabric: atlas.clone(),
        name: "Object capture",
        ..Default::default()
    };
    export::save_tagged(
        path,
        &[(&mesh, Vec3::ZERO, 1.)],
        Some(&[json!({
            "scale":"relative","texture":"observed_projected","unseen":"neutral","roughness":"unmeasured",
        })]),
    )
}
