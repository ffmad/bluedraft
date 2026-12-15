//! Reduced-resolution browser path. Reuse the native segmentation and shape
//! fitter. The host supplies oriented RGBA8, no decoding or file I/O here.
use super::*;

pub const MIN_DIM: u32 = 24;
pub const MAX_DIM: u32 = 448;
pub const MASK_DIM: usize = 96;
pub const MASK_BYTES: usize = MASK_DIM * MASK_DIM / 8;
const MAX_MESH_BYTES: usize = 32 * 1024 * 1024;
const MAX_REPORT_BYTES: usize = 16 * 1024;

pub struct DraftOutput {
    pub mesh: Vec<u8>,
    pub report: Vec<u8>,
    pub front_matte: Vec<u8>,
    pub front_mask: [u8; MASK_BYTES],
    pub side_mask: Option<[u8; MASK_BYTES]>,
}

pub fn valid_dim(width: u32, height: u32) -> bool {
    width.min(height) >= MIN_DIM && width.max(height) <= MAX_DIM
}

pub fn checked_rgba_bytes(width: u32, height: u32) -> Option<usize> {
    if !valid_dim(width, height) {
        return None;
    }
    (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)
}

pub fn checked_pair_bytes(w: u32, h: u32, sw: u32, sh: u32) -> Option<(usize, usize)> {
    let front = checked_rgba_bytes(w, h)?;
    if sw == 0 && sh == 0 {
        return Some((front, 0));
    }
    let side = checked_rgba_bytes(sw, sh)?;
    front.checked_add(side)?;
    Some((front, side))
}

fn pack_mask_96(mask: &GrayImage) -> [u8; MASK_BYTES] {
    let mut out = [0u8; MASK_BYTES];
    let src_w = mask.width() as usize;
    let src_h = mask.height() as usize;
    if src_w == 0 || src_h == 0 {
        return out;
    }
    let raw = mask.as_raw();
    for y in 0..MASK_DIM {
        let y0 = (y * src_h) / MASK_DIM;
        let y1 = (((y + 1) * src_h) / MASK_DIM).max(y0 + 1).min(src_h);
        for x in 0..MASK_DIM {
            let x0 = (x * src_w) / MASK_DIM;
            let x1 = (((x + 1) * src_w) / MASK_DIM).max(x0 + 1).min(src_w);
            let mut fg = 0usize;
            let total = (x1 - x0) * (y1 - y0);
            for sy in y0..y1 {
                let row = sy * src_w;
                for sx in x0..x1 {
                    if raw[row + sx] >= 128 {
                        fg += 1;
                    }
                }
            }
            if fg * 2 >= total {
                let i = y * MASK_DIM + x;
                out[i >> 3] |= 1u8 << (7 - (i & 7));
            }
        }
    }
    out
}

fn encode_mesh(mesh: Mesh) -> Result<(Vec<u8>, u32, u32, [u32; 2])> {
    let (xyz, normals, uv, idx) = mesh.gltf_vertices();
    let v_count = u32::try_from(xyz.len()).context("Mesh vertex count overflow")?;
    let i_count = u32::try_from(idx.len()).context("Mesh index count overflow")?;
    let tex_w = mesh.fabric.width();
    let tex_h = mesh.fabric.height();
    let total_bytes = 16usize
        .checked_add(xyz.len().checked_mul(32).context("Mesh size overflow")?)
        .and_then(|n| n.checked_add(idx.len().checked_mul(4)?))
        .and_then(|n| n.checked_add(mesh.fabric.len()))
        .context("Mesh size overflow")?;
    ensure!(total_bytes <= MAX_MESH_BYTES, "Mesh output exceeds bound");
    // 4 u32 counts | positions f32x3 | normals f32x3 | UV f32x2 | indices u32 | RGB8
    let mut out = Vec::with_capacity(total_bytes);
    for v in [v_count, i_count, tex_w, tex_h] {
        out.extend(v.to_le_bytes());
    }
    for p in xyz.into_iter().chain(normals) {
        for v in p.to_array() {
            out.extend(v.to_le_bytes());
        }
    }
    for v in uv.into_iter().flatten() {
        out.extend(v.to_le_bytes());
    }
    for v in idx {
        out.extend(v.to_le_bytes());
    }
    out.extend_from_slice(mesh.fabric.as_raw());
    Ok((out, v_count, i_count / 3, [tex_w, tex_h]))
}

pub fn solve(pixels: &[u8], width: u32, height: u32, tap: Option<[f32; 2]>) -> Result<Vec<u8>> {
    Ok(solve_single(pixels, width, height, tap)?.mesh)
}

pub fn solve_single(
    pixels: &[u8],
    width: u32,
    height: u32,
    tap: Option<[f32; 2]>,
) -> Result<DraftOutput> {
    let expected = checked_rgba_bytes(width, height).context("Invalid draft dimensions")?;
    ensure!(pixels.len() == expected, "Invalid draft dimensions");
    let img = image::RgbaImage::from_raw(width, height, pixels.to_vec()).context("Bad input")?;
    let subject = isolate(image::DynamicImage::ImageRgba8(img), tap)?;
    fit(subject, None, None)
}

fn fit(
    subject: Subject,
    side_subj: Option<Subject>,
    side_size: Option<[u32; 2]>,
) -> Result<DraftOutput> {
    let bad_side = side_size.is_some() && side_subj.is_none();
    let front_size = [subject.image.width(), subject.image.height()];
    let front_bounds = volume::bounds(&subject.mask)?;
    let front_mask = pack_mask_96(&subject.mask);
    let side_bounds = side_subj
        .as_ref()
        .and_then(|s| volume::bounds(&s.mask).ok());
    let side_mask = side_subj.as_ref().map(|s| pack_mask_96(&s.mask));

    let mismatch = side_subj
        .as_ref()
        .and_then(|s| incompatible_view(&subject.image, &subject.mask, s));
    let fit_side = side_subj.as_ref().filter(|_| mismatch.is_none());

    let (mesh, mut evidence) = volume::fit(&subject.image, &subject.mask, None, fit_side, 1., 112)?;
    if let Some(reason) = mismatch {
        evidence["profile"] = json!("rejected");
        evidence["registration"] = json!(reason);
    } else if bad_side {
        evidence["profile"] = json!("unusable");
        evidence["registration"] = json!("unusable");
    } else if evidence["profile"] == "rejected" && evidence["registration"].is_null() {
        evidence["registration"] = json!("profile_rejected");
    }

    let (mesh_bytes, vertices, triangles, texture_size) = encode_mesh(mesh)?;
    let side_profile = evidence.get("profile").and_then(Value::as_str) == Some("registered");
    let obj = evidence
        .as_object_mut()
        .context("Expected object evidence from volume::fit")?;
    obj.insert("schema".into(), json!(1));
    obj.insert("side_profile".into(), json!(side_profile));
    obj.insert(
        "segmentation".into(),
        json!(if subject.alpha { "alpha" } else { "contrast" }),
    );
    obj.insert(
        "side_segmentation".into(),
        json!(side_subj
            .as_ref()
            .map(|s| if s.alpha { "alpha" } else { "contrast" })),
    );
    obj.insert("front_size".into(), json!(front_size));
    obj.insert("front_bounds_px".into(), json!(front_bounds));
    obj.insert("side_size".into(), json!(side_size));
    obj.insert("side_bounds_px".into(), json!(side_bounds));
    obj.insert("mask_size".into(), json!(MASK_DIM));
    obj.insert("mask_bytes".into(), json!(MASK_BYTES));
    obj.insert("mask_order".into(), json!("row_major_msb"));
    obj.insert("has_front_mask".into(), json!(true));
    obj.insert("has_side_mask".into(), json!(side_mask.is_some()));
    obj.insert("vertices".into(), json!(vertices));
    obj.insert("triangles".into(), json!(triangles));
    obj.insert("texture_size".into(), json!(texture_size));
    let bytes = serde_json::to_vec(&evidence)?;
    ensure!(bytes.len() <= MAX_REPORT_BYTES, "Report exceeds bound");
    Ok(DraftOutput {
        mesh: mesh_bytes,
        report: bytes,
        front_matte: subject.mask.into_raw(),
        front_mask,
        side_mask,
    })
}

pub fn solve_pair(
    pixels: &[u8],
    width: u32,
    height: u32,
    side_width: u32,
    side_height: u32,
) -> Result<DraftOutput> {
    let (front_len, side_len) = checked_pair_bytes(width, height, side_width, side_height)
        .context("Invalid draft pair dimensions")?;
    ensure!(
        pixels.len() == front_len + side_len,
        "Invalid draft pair buffer length"
    );
    if side_len == 0 {
        return solve_single(&pixels[..front_len], width, height, None);
    }

    let front_img = image::RgbaImage::from_raw(width, height, pixels[..front_len].to_vec())
        .context("Bad front input")?;
    let subject = isolate(image::DynamicImage::ImageRgba8(front_img), None)?;

    let side_raw =
        image::RgbaImage::from_raw(side_width, side_height, pixels[front_len..].to_vec())
            .context("Bad side input")?;
    let isolated_side = isolate(image::DynamicImage::ImageRgba8(side_raw), None);
    fit(subject, isolated_side.ok(), Some([side_width, side_height]))
}
