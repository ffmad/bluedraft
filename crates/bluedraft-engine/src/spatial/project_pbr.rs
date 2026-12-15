//! Pure-Rust orthographic photo-projection texturing (`bluedraft spatial project-pbr`).
//!
//! Projects calibrated front / side / top / back orthographic reference photographs onto
//! a compiled glTF 2.0 `.glb` UV0 atlas using per-view orthographic Z-buffers (for exact
//! self-occlusion handling), foreground-mask clamping (zero studio background halos),
//! sharp normal-weighted blending, UV gutter dilation, and linear-luminance PBR clamping.
//! Runs 100% offline in pure Rust with zero LLM/network dependencies.

use crate::lookdev::{delight_photo_rgb, CameraResponse, DelightOptions, DelightStats};
use anyhow::{bail, ensure, Context, Result};
use bluedraft_spatial::propose::shape::SideFacing;
use glam::{DMat4, DVec2, DVec3, DVec4};
use image::{ImageBuffer, ImageFormat, RgbImage, Rgba, RgbaImage};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::io::Cursor;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct ProjectPbrOptions {
    pub front: Option<PathBuf>,
    pub back: Option<PathBuf>,
    pub right: Option<PathBuf>,
    pub left: Option<PathBuf>,
    pub top: Option<PathBuf>,
    /// Convenience alias for `--side` paired with `side_facing`:
    /// `Left` (front faces left) maps to `right` (+X view), `Right` maps to `left` (-X view).
    pub side: Option<PathBuf>,
    pub side_facing: SideFacing,
    /// Output atlas resolution (square, default 1024).
    pub size: u32,
    /// Mirror a single supplied side photo onto the opposite flank when only one side photo is provided.
    pub mirror_single_side: bool,
    /// Optional PNG dump of the projected primary albedo atlas for inspection.
    pub out_albedo_png: Option<PathBuf>,
    /// Apply pure-Rust edge-preserving intrinsic delighting (auto-WB + directional shading
    /// flattening + specular glare attenuation) before projecting onto UV0.
    pub delight: bool,
    /// Delighting shading-flattening strength (`0.0..=1.0`; `<= 0.0` uses default `0.65`).
    pub delight_strength: f64,
    /// Optional `camera_response.json` fitted via `bluedraft calibrate-camera`; inverted
    /// prior to UV0 projection (automatically enables delighting when provided).
    pub camera_response: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProjectPbrReport {
    pub input_glb: String,
    pub output_glb: String,
    pub atlas_size: u32,
    pub views_used: Vec<String>,
    pub materials_projected: usize,
    pub triangles_rasterized: usize,
    pub texels_covered: usize,
    pub texels_projected: usize,
    pub coverage_frac: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delight_stats: Option<Vec<DelightStats>>,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViewAxis {
    Front,
    Back,
    Right,
    Left,
    Top,
}

impl ViewAxis {
    fn label(self) -> &'static str {
        match self {
            ViewAxis::Front => "front",
            ViewAxis::Back => "back",
            ViewAxis::Right => "right",
            ViewAxis::Left => "left",
            ViewAxis::Top => "top",
        }
    }

    fn dir(self) -> DVec3 {
        match self {
            ViewAxis::Front => DVec3::Z,
            ViewAxis::Back => -DVec3::Z,
            ViewAxis::Right => DVec3::X,
            ViewAxis::Left => -DVec3::X,
            ViewAxis::Top => DVec3::Y,
        }
    }

    /// Map a 3D world point inside `[aabb_min, aabb_max]` to normalized photo coords `(u, v) ∈ [0,1]^2`
    /// and camera-facing depth `z_cam` (larger = closer to camera).
    fn project(self, p: DVec3, lo: DVec3, hi: DVec3) -> (f64, f64, f64, f64) {
        let dx = (hi.x - lo.x).max(1e-6);
        let dy = (hi.y - lo.y).max(1e-6);
        let dz = (hi.z - lo.z).max(1e-6);
        match self {
            ViewAxis::Front => ((p.x - lo.x) / dx, (hi.y - p.y) / dy, p.z, dz),
            ViewAxis::Back => ((hi.x - p.x) / dx, (hi.y - p.y) / dy, -p.z, dz),
            ViewAxis::Right => ((hi.z - p.z) / dz, (hi.y - p.y) / dy, p.x, dx),
            ViewAxis::Left => ((p.z - lo.z) / dz, (hi.y - p.y) / dy, -p.x, dx),
            ViewAxis::Top => ((p.x - lo.x) / dx, (p.z - lo.z) / dz, p.y, dy),
        }
    }
}

struct PreparedView {
    axis: ViewAxis,
    mirrored: bool,
    rgb: RgbImage,
    fg_mask: Vec<bool>,
    bbox: [usize; 4], // [x0, y0, x1, y1]
    zbuf: Vec<f32>,
    zbuf_size: usize,
    weight_scale: f64,
}

impl PreparedView {
    fn from_path(
        axis: ViewAxis,
        path: &Path,
        mirrored: bool,
        weight_scale: f64,
        zbuf_size: usize,
        delight: Option<&DelightOptions>,
    ) -> Result<(Self, Option<DelightStats>)> {
        let dyn_img = image::open(path)
            .with_context(|| format!("opening {} photo {}", axis.label(), path.display()))?;
        let raw_rgb = dyn_img.into_rgb8();
        let (fg_mask, bbox) = extract_photo_foreground(&raw_rgb);
        let (rgb, stats) = if let Some(dopts) = delight {
            let (dl, st) = delight_photo_rgb(&raw_rgb, &fg_mask, bbox, dopts);
            (dl, Some(st))
        } else {
            (raw_rgb, None)
        };
        Ok((
            Self {
                axis,
                mirrored,
                rgb,
                fg_mask,
                bbox,
                zbuf: vec![f32::NEG_INFINITY; zbuf_size * zbuf_size],
                zbuf_size,
                weight_scale,
            },
            stats,
        ))
    }

    fn rasterize_zbuf(&mut self, tris: &[WorldTri], lo: DVec3, hi: DVec3) {
        let n = self.zbuf_size;
        let nf = (n - 1) as f64;
        for tri in tris {
            let mut pts = [(0.0f64, 0.0f64, 0.0f64); 3];
            for k in 0..3 {
                let (u, v, z, _) = self.axis.project(tri.pos[k], lo, hi);
                pts[k] = (u * nf, v * nf, z);
            }
            let min_x = pts[0].0.min(pts[1].0).min(pts[2].0).floor().max(0.0) as usize;
            let max_x = pts[0].0.max(pts[1].0).max(pts[2].0).ceil().min(nf) as usize;
            let min_y = pts[0].1.min(pts[1].1).min(pts[2].1).floor().max(0.0) as usize;
            let max_y = pts[0].1.max(pts[1].1).max(pts[2].1).ceil().min(nf) as usize;
            if min_x > max_x || min_y > max_y {
                continue;
            }
            let (x0, y0, z0) = pts[0];
            let (x1, y1, z1) = pts[1];
            let (x2, y2, z2) = pts[2];
            let area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
            if area.abs() < 1e-8 {
                continue;
            }
            let inv_area = 1.0 / area;
            for py in min_y..=max_y {
                let fy = py as f64 + 0.5;
                for px in min_x..=max_x {
                    let fx = px as f64 + 0.5;
                    let w0 = ((x1 - fx) * (y2 - fy) - (x2 - fx) * (y1 - fy)) * inv_area;
                    let w1 = ((x2 - fx) * (y0 - fy) - (x0 - fx) * (y2 - fy)) * inv_area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                        let z = (w0 * z0 + w1 * z1 + w2 * z2) as f32;
                        let idx = py * n + px;
                        if z > self.zbuf[idx] {
                            self.zbuf[idx] = z;
                        }
                    }
                }
            }
        }
    }

    /// Sample photo sRGB at normalized `(u, v) ∈ [0,1]^2` inside the extracted foreground bbox.
    /// When `check_zbuf` is true, returns `None` if occluded in the view's orthographic Z-buffer.
    fn sample(&self, p: DVec3, lo: DVec3, hi: DVec3, check_zbuf: bool) -> Option<[f64; 3]> {
        let (u_raw, v_raw, z_cam, z_span) = self.axis.project(p, lo, hi);
        if !(-0.02..=1.02).contains(&u_raw) || !(-0.02..=1.02).contains(&v_raw) {
            return None;
        }
        let u_clamped = u_raw.clamp(0.0, 1.0);
        let v_clamped = v_raw.clamp(0.0, 1.0);

        if check_zbuf {
            let n = self.zbuf_size;
            let zx = ((u_clamped * (n - 1) as f64).round() as usize).min(n - 1);
            let zy = ((v_clamped * (n - 1) as f64).round() as usize).min(n - 1);
            let z_front = self.zbuf[zy * n + zx] as f64;
            if z_front.is_finite() && z_cam < z_front - (z_span * 0.022).max(1e-4) {
                return None;
            }
        }

        // Map to pixel inside foreground bbox (mirroring U when projecting an opposite mirrored flank).
        let u_img = if self.mirrored {
            1.0 - u_clamped
        } else {
            u_clamped
        };
        let [bx0, by0, bx1, by1] = self.bbox;
        let bw = (bx1.saturating_sub(bx0)).max(1) as f64;
        let bh = (by1.saturating_sub(by0)).max(1) as f64;
        let fx = bx0 as f64 + u_img * (bw - 1.0);
        let fy = by0 as f64 + v_clamped * (bh - 1.0);
        let w = self.rgb.width() as usize;
        let h = self.rgb.height() as usize;
        let ix = (fx.round() as isize).clamp(0, (w - 1) as isize) as usize;
        let iy = (fy.round() as isize).clamp(0, (h - 1) as isize) as usize;

        if self.fg_mask[iy * w + ix] {
            return Some(bilinear_fg(&self.rgb, &self.fg_mask, fx, fy));
        }

        // Near-silhouette foreground clamp: search expanding rings up to 10px so slight
        // silhouette discrepancies never bleed studio white background onto the mesh edge.
        let mut best: Option<(i32, usize, usize)> = None;
        let max_rad = ((bw.min(bh) * 0.025).ceil() as isize).clamp(3, 12);
        for rad in 1..=max_rad {
            for dy in -rad..=rad {
                for dx in -rad..=rad {
                    if dx.abs() != rad && dy.abs() != rad {
                        continue;
                    }
                    let nx = ix as isize + dx;
                    let ny = iy as isize + dy;
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        continue;
                    }
                    let ux = nx as usize;
                    let uy = ny as usize;
                    if self.fg_mask[uy * w + ux] {
                        let d2 = (dx * dx + dy * dy) as i32;
                        if best.is_none_or(|b| d2 < b.0) {
                            best = Some((d2, ux, uy));
                        }
                    }
                }
            }
            if let Some((_, ux, uy)) = best {
                let p = self.rgb.get_pixel(ux as u32, uy as u32).0;
                return Some([p[0] as f64, p[1] as f64, p[2] as f64]);
            }
        }
        None
    }
}

fn bilinear_fg(rgb: &RgbImage, fg: &[bool], fx: f64, fy: f64) -> [f64; 3] {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let x0 = (fx.floor() as isize).clamp(0, (w - 1) as isize) as usize;
    let y0 = (fy.floor() as isize).clamp(0, (h - 1) as isize) as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = (fx - x0 as f64).clamp(0.0, 1.0);
    let ty = (fy - y0 as f64).clamp(0.0, 1.0);
    let coords = [
        (x0, y0, (1.0 - tx) * (1.0 - ty)),
        (x1, y0, tx * (1.0 - ty)),
        (x0, y1, (1.0 - tx) * ty),
        (x1, y1, tx * ty),
    ];
    let mut acc = [0.0f64; 3];
    let mut wsum = 0.0f64;
    for (x, y, wt) in coords {
        if fg[y * w + x] {
            let p = rgb.get_pixel(x as u32, y as u32).0;
            acc[0] += p[0] as f64 * wt;
            acc[1] += p[1] as f64 * wt;
            acc[2] += p[2] as f64 * wt;
            wsum += wt;
        }
    }
    if wsum > 1e-6 {
        [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum]
    } else {
        let p = rgb.get_pixel(x0 as u32, y0 as u32).0;
        [p[0] as f64, p[1] as f64, p[2] as f64]
    }
}

/// Extract clean foreground mask and tight `[x0, y0, x1, y1]` bounding box via border-seeded
/// color flood-fill (matching `bluedraft-spatial`'s silhouette convention).
fn extract_photo_foreground(rgb: &RgbImage) -> (Vec<bool>, [usize; 4]) {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    if w < 4 || h < 4 {
        return (vec![true; w * h], [0, 0, w, h]);
    }
    // Sample 2px border ring to estimate studio backdrop color.
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    for x in 0..w {
        for &y in &[0usize, 1, h - 2, h - 1] {
            let p = rgb.get_pixel(x as u32, y as u32).0;
            rs.push(p[0]);
            gs.push(p[1]);
            bs.push(p[2]);
        }
    }
    for y in 0..h {
        for &x in &[0usize, 1, w - 2, w - 1] {
            let p = rgb.get_pixel(x as u32, y as u32).0;
            rs.push(p[0]);
            gs.push(p[1]);
            bs.push(p[2]);
        }
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let bg = [rs[rs.len() / 2], gs[gs.len() / 2], bs[bs.len() / 2]];

    let dist = |p: [u8; 3]| -> f64 {
        let dr = p[0] as f64 - bg[0] as f64;
        let dg = p[1] as f64 - bg[1] as f64;
        let db = p[2] as f64 - bg[2] as f64;
        (dr * dr + dg * dg + db * db).sqrt()
    };
    let mut border_dists: Vec<f64> = Vec::new();
    for x in 0..w {
        border_dists.push(dist(rgb.get_pixel(x as u32, 0).0));
        border_dists.push(dist(rgb.get_pixel(x as u32, (h - 1) as u32).0));
    }
    border_dists.sort_by(f64::total_cmp);
    let p90 = border_dists[(border_dists.len() * 9) / 10];
    let thresh = (p90 * 1.45 + 14.0).clamp(18.0, 54.0);

    let mut is_bg = vec![false; w * h];
    let mut q = VecDeque::new();
    let try_push = |x: usize, y: usize, is_bg: &mut [bool], q: &mut VecDeque<usize>| {
        let i = y * w + x;
        if !is_bg[i] && dist(rgb.get_pixel(x as u32, y as u32).0) <= thresh {
            is_bg[i] = true;
            q.push_back(i);
        }
    };
    for x in 0..w {
        try_push(x, 0, &mut is_bg, &mut q);
        try_push(x, h - 1, &mut is_bg, &mut q);
    }
    for y in 0..h {
        try_push(0, y, &mut is_bg, &mut q);
        try_push(w - 1, y, &mut is_bg, &mut q);
    }
    while let Some(i) = q.pop_front() {
        let x = i % w;
        let y = i / w;
        if x > 0 {
            try_push(x - 1, y, &mut is_bg, &mut q);
        }
        if x + 1 < w {
            try_push(x + 1, y, &mut is_bg, &mut q);
        }
        if y > 0 {
            try_push(x, y - 1, &mut is_bg, &mut q);
        }
        if y + 1 < h {
            try_push(x, y + 1, &mut is_bg, &mut q);
        }
    }

    let raw_fg: Vec<bool> = is_bg.into_iter().map(|b| !b).collect();
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            if raw_fg[y * w + x] {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x0 >= x1 || y0 >= y1 {
        return (vec![true; w * h], [0, 0, w, h]);
    }
    // Erode sampling mask inward by 1-2px so anti-aliased studio white border pixels
    // never bleed bright halos onto dark hardware bevels, while keeping bbox exact.
    let erode = if (x1 - x0).min(y1 - y0) >= 240 { 2usize } else { 1 };
    let mut fg_mask = vec![false; w * h];
    let mut kept = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let mut ok = true;
            'check: for dy in -(erode as isize)..=(erode as isize) {
                for dx in -(erode as isize)..=(erode as isize) {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                        ok = false;
                        break 'check;
                    }
                    if !raw_fg[ny as usize * w + nx as usize] {
                        ok = false;
                        break 'check;
                    }
                }
            }
            if ok {
                fg_mask[y * w + x] = true;
                kept += 1;
            }
        }
    }
    if kept < 16 {
        (raw_fg, [x0, y0, x1, y1])
    } else {
        (fg_mask, [x0, y0, x1, y1])
    }
}

#[derive(Clone)]
struct WorldTri {
    pos: [DVec3; 3],
    norm: [DVec3; 3],
    uv: [DVec2; 3],
    mesh_idx: usize,
    prim_idx: usize,
    material_idx: Option<usize>,
}

fn srgb_to_linear(c: f64) -> f64 {
    let v = (c / 255.0).clamp(0.0, 1.0);
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f64) -> u8 {
    let clamped = v.clamp(0.0, 1.0);
    let s = if clamped <= 0.0031308 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn pbr_clamp_srgb(rgb: [f64; 3]) -> [u8; 3] {
    let mut lin = [
        srgb_to_linear(rgb[0]),
        srgb_to_linear(rgb[1]),
        srgb_to_linear(rgb[2]),
    ];
    let luma = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
    if luma < 0.032 {
        if luma > 1e-6 {
            let s = 0.032 / luma;
            for c in &mut lin {
                *c = (*c * s).min(0.88);
            }
        } else {
            lin = [0.032, 0.032, 0.032];
        }
    } else if luma > 0.88 {
        let s = 0.88 / luma;
        for c in &mut lin {
            *c *= s;
        }
    }
    [
        linear_to_srgb(lin[0]),
        linear_to_srgb(lin[1]),
        linear_to_srgb(lin[2]),
    ]
}

fn read_glb_raw(path: &Path) -> Result<(Value, Vec<u8>)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        bytes.len() >= 20 && &bytes[0..4] == b"glTF",
        "expected binary .glb input"
    );
    let json_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    ensure!(&bytes[16..20] == b"JSON" && 20 + json_len <= bytes.len(), "corrupt GLB JSON chunk");
    let root: Value = serde_json::from_slice(&bytes[20..20 + json_len])?;
    let bin_start = 20 + json_len;
    let bin = if bin_start + 8 <= bytes.len() && &bytes[bin_start + 4..bin_start + 8] == b"BIN\0" {
        let bin_len = u32::from_le_bytes(bytes[bin_start..bin_start + 4].try_into().unwrap()) as usize;
        let end = (bin_start + 8 + bin_len).min(bytes.len());
        bytes[bin_start + 8..end].to_vec()
    } else {
        Vec::new()
    };
    Ok((root, bin))
}

fn write_glb_raw(path: &Path, root: &mut Value, bin: &mut Vec<u8>) -> Result<()> {
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    if let Some(bufs) = root.get_mut("buffers").and_then(Value::as_array_mut) {
        if let Some(b0) = bufs.first_mut() {
            b0["byteLength"] = json!(bin.len());
        }
    } else {
        root["buffers"] = json!([{ "byteLength": bin.len() }]);
    }

    let mut json_bytes = serde_json::to_vec(root)?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(bin);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

fn append_png_buffer_view(root: &mut Value, bin: &mut Vec<u8>, png_bytes: &[u8]) -> usize {
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let offset = bin.len();
    bin.extend_from_slice(png_bytes);
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let bvs = root
        .as_object_mut()
        .unwrap()
        .entry("bufferViews")
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .unwrap();
    let idx = bvs.len();
    bvs.push(json!({
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": png_bytes.len()
    }));
    idx
}

fn ensure_default_sampler(root: &mut Value) -> usize {
    let samplers = root
        .as_object_mut()
        .unwrap()
        .entry("samplers")
        .or_insert_with(|| json!([]))
        .as_array_mut()
        .unwrap();
    if samplers.is_empty() {
        samplers.push(json!({
            "magFilter": 9729,
            "minFilter": 9987,
            "wrapS": 33071,
            "wrapT": 33071
        }));
    }
    0
}

/// Convert any embedded `image/webp` images to core `image/png` so the projected GLB validates
/// with 0 extensions and renders natively in Three.js, Companion, and Jolteon Metal 3.
fn normalize_webp_images_to_png(root: &mut Value, bin: &mut Vec<u8>) -> Result<()> {
    let mut conversions: Vec<(usize, Vec<u8>)> = Vec::new();
    if let Some(images) = root.get("images").and_then(Value::as_array) {
        let bvs = root.get("bufferViews").and_then(Value::as_array);
        for (i, img) in images.iter().enumerate() {
            if img.get("mimeType").and_then(Value::as_str) == Some("image/webp") {
                if let Some(bv_idx) = img.get("bufferView").and_then(Value::as_u64) {
                    if let Some(bv) = bvs.and_then(|arr| arr.get(bv_idx as usize)) {
                        let off = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let len = bv.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
                        if off + len <= bin.len() {
                            let rgba = image::load_from_memory_with_format(
                                &bin[off..off + len],
                                ImageFormat::WebP,
                            )?
                            .into_rgba8();
                            let mut png = Vec::new();
                            rgba.write_to(&mut Cursor::new(&mut png), ImageFormat::Png)?;
                            conversions.push((i, png));
                        }
                    }
                }
            }
        }
    }
    for (img_idx, png) in conversions {
        let new_bv = append_png_buffer_view(root, bin, &png);
        if let Some(img) = root
            .get_mut("images")
            .and_then(Value::as_array_mut)
            .and_then(|arr| arr.get_mut(img_idx))
        {
            img["bufferView"] = json!(new_bv);
            img["mimeType"] = json!("image/png");
        }
    }
    if let Some(texs) = root.get_mut("textures").and_then(Value::as_array_mut) {
        for tex in texs {
            if let Some(src) = tex
                .get("extensions")
                .and_then(|e| e.get("EXT_texture_webp"))
                .and_then(|w| w.get("source"))
                .and_then(Value::as_u64)
            {
                tex["source"] = json!(src);
            }
            if let Some(ext) = tex.get_mut("extensions").and_then(Value::as_object_mut) {
                ext.remove("EXT_texture_webp");
                if ext.is_empty() {
                    tex.as_object_mut().unwrap().remove("extensions");
                }
            }
        }
    }
    for key in ["extensionsUsed", "extensionsRequired"] {
        if let Some(arr) = root.get_mut(key).and_then(Value::as_array_mut) {
            arr.retain(|v| v.as_str() != Some("EXT_texture_webp"));
            if arr.is_empty() {
                root.as_object_mut().unwrap().remove(key);
            }
        }
    }
    Ok(())
}

fn collect_world_tris(glb_path: &Path) -> Result<(Vec<WorldTri>, DVec3, DVec3)> {
    let (doc, buffers) = crate::gltf_input::open(glb_path)?;
    let mut tris = Vec::new();

    fn walk(
        node: gltf::Node,
        parent_xf: DMat4,
        buffers: &[gltf::buffer::Data],
        tris: &mut Vec<WorldTri>,
    ) {
        let m = node.transform().matrix();
        let local = DMat4::from_cols_array_2d(&[
            [m[0][0] as f64, m[0][1] as f64, m[0][2] as f64, m[0][3] as f64],
            [m[1][0] as f64, m[1][1] as f64, m[1][2] as f64, m[1][3] as f64],
            [m[2][0] as f64, m[2][1] as f64, m[2][2] as f64, m[2][3] as f64],
            [m[3][0] as f64, m[3][1] as f64, m[3][2] as f64, m[3][3] as f64],
        ]);
        let world = parent_xf * local;
        let normal_mat = world.inverse().transpose();

        if let Some(mesh) = node.mesh() {
            let mesh_idx = mesh.index();
            for (prim_idx, prim) in mesh.primitives().enumerate() {
                let reader = prim.reader(|b| Some(&buffers[b.index()]));
                let Some(positions) = reader.read_positions() else {
                    continue;
                };
                let pos_vec: Vec<DVec3> = positions
                    .map(|p| {
                        let v = world * DVec4::new(p[0] as f64, p[1] as f64, p[2] as f64, 1.0);
                        DVec3::new(v.x, v.y, v.z)
                    })
                    .collect();
                let norm_vec: Vec<DVec3> = reader
                    .read_normals()
                    .map(|iter| {
                        iter.map(|n| {
                            let v = normal_mat
                                * DVec4::new(n[0] as f64, n[1] as f64, n[2] as f64, 0.0);
                            DVec3::new(v.x, v.y, v.z).normalize_or_zero()
                        })
                        .collect()
                    })
                    .unwrap_or_default();
                let uv_vec: Vec<DVec2> = reader
                    .read_tex_coords(0)
                    .map(|tc| {
                        tc.into_f32()
                            .map(|uv| DVec2::new(uv[0] as f64, uv[1] as f64))
                            .collect()
                    })
                    .unwrap_or_default();
                if uv_vec.len() != pos_vec.len() {
                    continue;
                }
                let indices: Vec<usize> = match reader.read_indices() {
                    Some(idx) => idx.into_u32().map(|i| i as usize).collect(),
                    None => (0..pos_vec.len()).collect(),
                };
                let mat_idx = prim.material().index();
                for chunk in indices.chunks_exact(3) {
                    let (i0, i1, i2) = (chunk[0], chunk[1], chunk[2]);
                    if i0 >= pos_vec.len() || i1 >= pos_vec.len() || i2 >= pos_vec.len() {
                        continue;
                    }
                    let p0 = pos_vec[i0];
                    let p1 = pos_vec[i1];
                    let p2 = pos_vec[i2];
                    let face_n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                    let n0 = norm_vec
                        .get(i0)
                        .copied()
                        .filter(|n| n.length_squared() > 0.1)
                        .unwrap_or(face_n);
                    let n1 = norm_vec
                        .get(i1)
                        .copied()
                        .filter(|n| n.length_squared() > 0.1)
                        .unwrap_or(face_n);
                    let n2 = norm_vec
                        .get(i2)
                        .copied()
                        .filter(|n| n.length_squared() > 0.1)
                        .unwrap_or(face_n);
                    tris.push(WorldTri {
                        pos: [p0, p1, p2],
                        norm: [n0, n1, n2],
                        uv: [uv_vec[i0], uv_vec[i1], uv_vec[i2]],
                        mesh_idx,
                        prim_idx,
                        material_idx: mat_idx,
                    });
                }
            }
        }
        for child in node.children() {
            walk(child, world, buffers, tris);
        }
    }

    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        for node in scene.nodes() {
            walk(node, DMat4::IDENTITY, &buffers, &mut tris);
        }
    }
    ensure!(
        !tris.is_empty(),
        "input GLB has no UV-mapped triangles to project onto"
    );
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for t in &tris {
        for &p in &t.pos {
            lo = lo.min(p);
            hi = hi.max(p);
        }
    }
    Ok((tris, lo, hi))
}

fn dilate_gutter(canvas: &mut RgbaImage, covered: &[bool], passes: usize) {
    let w = canvas.width() as usize;
    let h = canvas.height() as usize;
    let mut mask = covered.to_vec();
    for _ in 0..passes {
        let prev_mask = mask.clone();
        let prev_img = canvas.clone();
        let mut changed = false;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if prev_mask[i] {
                    continue;
                }
                let mut sum = [0u32; 3];
                let mut cnt = 0u32;
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                        let ni = ny as usize * w + nx as usize;
                        if prev_mask[ni] {
                            let p = prev_img.get_pixel(nx as u32, ny as u32).0;
                            sum[0] += p[0] as u32;
                            sum[1] += p[1] as u32;
                            sum[2] += p[2] as u32;
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    canvas.put_pixel(
                        x as u32,
                        y as u32,
                        Rgba([(sum[0] / cnt) as u8, (sum[1] / cnt) as u8, (sum[2] / cnt) as u8, 255]),
                    );
                    mask[i] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

fn rasterize_group_into_canvas(
    tris: &[&WorldTri],
    views: &[PreparedView],
    lo: DVec3,
    hi: DVec3,
    canvas: &mut RgbaImage,
) -> (usize, usize) {
    let size = canvas.width() as usize;
    let sf = (size - 1) as f64;
    let mut covered = vec![false; size * size];
    let mut projected_mask = vec![false; size * size];

    let has_top_view = views.iter().any(|v| v.axis == ViewAxis::Top);
    for tri in tris {
        let uvs = [
            DVec2::new(tri.uv[0].x.clamp(0.0, 1.0) * sf, tri.uv[0].y.clamp(0.0, 1.0) * sf),
            DVec2::new(tri.uv[1].x.clamp(0.0, 1.0) * sf, tri.uv[1].y.clamp(0.0, 1.0) * sf),
            DVec2::new(tri.uv[2].x.clamp(0.0, 1.0) * sf, tri.uv[2].y.clamp(0.0, 1.0) * sf),
        ];
        let min_x = uvs[0].x.min(uvs[1].x).min(uvs[2].x).floor().max(0.0) as usize;
        let max_x = uvs[0].x.max(uvs[1].x).max(uvs[2].x).ceil().min(sf) as usize;
        let min_y = uvs[0].y.min(uvs[1].y).min(uvs[2].y).floor().max(0.0) as usize;
        let max_y = uvs[0].y.max(uvs[1].y).max(uvs[2].y).ceil().min(sf) as usize;
        if min_x > max_x || min_y > max_y {
            continue;
        }
        let area = (uvs[1].x - uvs[0].x) * (uvs[2].y - uvs[0].y)
            - (uvs[2].x - uvs[0].x) * (uvs[1].y - uvs[0].y);
        if area.abs() < 1e-8 {
            continue;
        }
        let inv_area = 1.0 / area;

        for py in min_y..=max_y {
            let fy = py as f64 + 0.5;
            for px in min_x..=max_x {
                let fx = px as f64 + 0.5;
                let w0 = ((uvs[1].x - fx) * (uvs[2].y - fy) - (uvs[2].x - fx) * (uvs[1].y - fy))
                    * inv_area;
                let w1 = ((uvs[2].x - fx) * (uvs[0].y - fy) - (uvs[0].x - fx) * (uvs[2].y - fy))
                    * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-3 || w1 < -1e-3 || w2 < -1e-3 {
                    continue;
                }
                let p = tri.pos[0] * w0 + tri.pos[1] * w1 + tri.pos[2] * w2;
                let n = (tri.norm[0] * w0 + tri.norm[1] * w1 + tri.norm[2] * w2).normalize_or_zero();
                let idx = py * size + px;
                covered[idx] = true;

                let mut rgb_acc = [0.0f64; 3];
                let mut w_acc = 0.0f64;
                for v in views {
                    let dot = n.dot(v.axis.dir());
                    if dot <= 0.18 {
                        continue;
                    }
                    if let Some(sample) = v.sample(p, lo, hi, true) {
                        let wt = dot.powi(4) * v.weight_scale;
                        rgb_acc[0] += sample[0] * wt;
                        rgb_acc[1] += sample[1] * wt;
                        rgb_acc[2] += sample[2] * wt;
                        w_acc += wt;
                    }
                }
                // When no `--top` photo is supplied, wrap upward-facing curved barrels/bezels
                // located below the top silhouette crest seamlessly from supplied side profiles,
                // while leaving unphotographed flat upper roofs (even below small top tabs/pins)
                // in their clean calibrated base material color.
                let v_from_top = (hi.y - p.y) / (hi.y - lo.y).max(1e-6);
                let allow_wrap = (n.y < 0.96 && v_from_top >= 0.05) || v_from_top >= 0.14;
                if w_acc <= 1e-6
                    && !has_top_view
                    && n.y > 0.35
                    && n.z.abs() < 0.65
                    && allow_wrap
                {
                    for v in views {
                        if matches!(v.axis, ViewAxis::Right | ViewAxis::Left) && !v.mirrored {
                            if let Some(sample) = v.sample(p, lo, hi, false) {
                                rgb_acc[0] += sample[0];
                                rgb_acc[1] += sample[1];
                                rgb_acc[2] += sample[2];
                                w_acc += 1.0;
                                break;
                            }
                        }
                    }
                }
                if w_acc > 1e-6 {
                    let c = pbr_clamp_srgb([
                        rgb_acc[0] / w_acc,
                        rgb_acc[1] / w_acc,
                        rgb_acc[2] / w_acc,
                    ]);
                    canvas.put_pixel(px as u32, py as u32, Rgba([c[0], c[1], c[2], 255]));
                    projected_mask[idx] = true;
                }
            }
        }
    }

    dilate_gutter(canvas, &covered, 8);
    let cov_cnt = covered.iter().filter(|&&b| b).count();
    let proj_cnt = projected_mask.iter().filter(|&&b| b).count();
    (cov_cnt, proj_cnt)
}

fn decode_existing_base_color(
    root: &Value,
    bin: &[u8],
    mat_idx: usize,
    target_size: u32,
) -> RgbaImage {
    let fallback_rgba = root
        .get("materials")
        .and_then(Value::as_array)
        .and_then(|arr| arr.get(mat_idx))
        .and_then(|m| m.get("pbrMetallicRoughness"))
        .and_then(|p| p.get("baseColorFactor"))
        .and_then(Value::as_array)
        .filter(|a| a.len() >= 3)
        .map(|a| {
            [
                linear_to_srgb(a[0].as_f64().unwrap_or(0.5)),
                linear_to_srgb(a[1].as_f64().unwrap_or(0.5)),
                linear_to_srgb(a[2].as_f64().unwrap_or(0.5)),
                255,
            ]
        })
        .unwrap_or([140, 140, 144, 255]);

    let existing_tex_idx = root
        .get("materials")
        .and_then(Value::as_array)
        .and_then(|arr| arr.get(mat_idx))
        .and_then(|m| m.get("pbrMetallicRoughness"))
        .and_then(|p| p.get("baseColorTexture"))
        .and_then(|t| t.get("index"))
        .and_then(Value::as_u64);

    if let Some(tidx) = existing_tex_idx {
        if let Some(img_idx) = root
            .get("textures")
            .and_then(Value::as_array)
            .and_then(|arr| arr.get(tidx as usize))
            .and_then(|t| {
                t.get("source").and_then(Value::as_u64).or_else(|| {
                    t.get("extensions")
                        .and_then(|e| e.get("EXT_texture_webp"))
                        .and_then(|w| w.get("source"))
                        .and_then(Value::as_u64)
                })
            })
        {
            if let Some(img) = root
                .get("images")
                .and_then(Value::as_array)
                .and_then(|arr| arr.get(img_idx as usize))
            {
                if let Some(bv_idx) = img.get("bufferView").and_then(Value::as_u64) {
                    if let Some(bv) = root
                        .get("bufferViews")
                        .and_then(Value::as_array)
                        .and_then(|arr| arr.get(bv_idx as usize))
                    {
                        let off = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let len = bv.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
                        if off + len <= bin.len() {
                            if let Ok(decoded) = image::load_from_memory(&bin[off..off + len]) {
                                let rgba = if decoded.width() == target_size
                                    && decoded.height() == target_size
                                {
                                    decoded.into_rgba8()
                                } else {
                                    decoded
                                        .resize_exact(
                                            target_size,
                                            target_size,
                                            image::imageops::FilterType::Triangle,
                                        )
                                        .into_rgba8()
                                };
                                return rgba;
                            }
                        }
                    }
                }
            }
        }
    }

    ImageBuffer::from_pixel(target_size, target_size, Rgba(fallback_rgba))
}

/// Project one or more orthographic reference photos onto a compiled `.glb` model in pure Rust.
pub fn project_pbr(
    input_glb: &Path,
    output_glb: &Path,
    opts: &ProjectPbrOptions,
) -> Result<ProjectPbrReport> {
    let t0 = std::time::Instant::now();
    let size = if opts.size == 0 { 1024 } else { opts.size.clamp(128, 2048) };
    let zbuf_size = (size as usize / 2).clamp(256, 512);

    // Resolve optional `--side` + `side_facing` alias into concrete Right (+X) or Left (-X) view.
    let mut right_path = opts.right.clone();
    let mut left_path = opts.left.clone();
    if let Some(sp) = &opts.side {
        match opts.side_facing {
            SideFacing::Left => {
                if right_path.is_none() {
                    right_path = Some(sp.clone());
                }
            }
            SideFacing::Right => {
                if left_path.is_none() {
                    left_path = Some(sp.clone());
                }
            }
        }
    }

    let loaded_response = match &opts.camera_response {
        Some(p) => Some(CameraResponse::load_json(p)?),
        None => None,
    };
    let delight_opts = if opts.delight || loaded_response.is_some() {
        let strength = if opts.delight_strength > 0.0 {
            opts.delight_strength.clamp(0.0, 1.0)
        } else {
            0.65
        };
        Some(DelightOptions {
            camera_response: loaded_response,
            auto_white_balance: opts.camera_response.is_none(),
            shading_strength: strength,
            suppress_specular: true,
        })
    } else {
        None
    };

    let mut views: Vec<PreparedView> = Vec::new();
    let mut delight_stats_all: Vec<DelightStats> = Vec::new();
    let mut push_view = |axis: ViewAxis, path: &Path, mirrored: bool, weight: f64| -> Result<()> {
        let (v, st) = PreparedView::from_path(
            axis,
            path,
            mirrored,
            weight,
            zbuf_size,
            delight_opts.as_ref(),
        )?;
        views.push(v);
        if let Some(s) = st {
            if !mirrored {
                delight_stats_all.push(s);
            }
        }
        Ok(())
    };
    if let Some(p) = &opts.front {
        push_view(ViewAxis::Front, p, false, 1.0)?;
    }
    if let Some(p) = &opts.back {
        push_view(ViewAxis::Back, p, false, 1.0)?;
    }
    if let Some(p) = &right_path {
        push_view(ViewAxis::Right, p, false, 1.0)?;
    }
    if let Some(p) = &left_path {
        push_view(ViewAxis::Left, p, false, 1.0)?;
    }
    if let Some(p) = &opts.top {
        push_view(ViewAxis::Top, p, false, 1.0)?;
    }

    // If only one side photo was supplied and mirroring is enabled, also mirror it onto the
    // opposite flank so both sides of symmetric hardware receive clean photo detail.
    if opts.mirror_single_side {
        match (&right_path, &left_path) {
            (Some(rp), None) => {
                push_view(ViewAxis::Left, rp, true, 0.85)?;
            }
            (None, Some(lp)) => {
                push_view(ViewAxis::Right, lp, true, 0.85)?;
            }
            _ => {}
        }
    }
    drop(push_view);
    ensure!(
        !views.is_empty(),
        "provide at least one orthographic photo (--front, --side, --right, --left, --top, or --back)"
    );

    let (tris, lo, hi) = collect_world_tris(input_glb)?;
    for v in &mut views {
        v.rasterize_zbuf(&tris, lo, hi);
    }

    let (mut root, mut bin) = read_glb_raw(input_glb)?;
    normalize_webp_images_to_png(&mut root, &mut bin)?;

    let mat_count = root
        .get("materials")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0);
    let is_unified_baked = mat_count == 1
        && root["materials"][0]
            .get("pbrMetallicRoughness")
            .and_then(|p| p.get("baseColorTexture"))
            .is_some();

    let mut total_covered = 0usize;
    let mut total_projected = 0usize;
    let mut materials_projected = 0usize;
    let mut primary_albedo: Option<RgbaImage> = None;

    if is_unified_baked {
        // Unified non-overlapping UV0 atlas (BlueDraft Baker output): project every triangle directly
        // into the single shared atlas while preserving baked normal + ORM maps untouched.
        let mut canvas = decode_existing_base_color(&root, &bin, 0, size);
        let all_refs: Vec<&WorldTri> = tris.iter().collect();
        let (cov, proj) = rasterize_group_into_canvas(&all_refs, &views, lo, hi, &mut canvas);
        total_covered += cov;
        total_projected += proj;
        materials_projected = 1;

        let mut png_bytes = Vec::new();
        canvas.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)?;
        let new_bv = append_png_buffer_view(&mut root, &mut bin, &png_bytes);
        let tex_idx = root["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            .as_u64()
            .unwrap_or(0) as usize;
        let img_idx = root["textures"][tex_idx]["source"].as_u64().unwrap_or(0) as usize;
        root["images"][img_idx]["bufferView"] = json!(new_bv);
        root["images"][img_idx]["mimeType"] = json!("image/png");
        root["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] = json!([1.0, 1.0, 1.0, 1.0]);
        primary_albedo = Some(canvas);
    } else {
        // Unbaked or multi-material GLB: project per (mesh_idx, prim_idx) so overlapping [0,1]^2
        // UVs across independent meshes never overwrite each other.
        let mut groups: HashMap<(usize, usize), Vec<&WorldTri>> = HashMap::new();
        for t in &tris {
            groups.entry((t.mesh_idx, t.prim_idx)).or_default().push(t);
        }
        let mut keys: Vec<(usize, usize)> = groups.keys().copied().collect();
        keys.sort_unstable();

        let sub_size = if keys.len() <= 2 {
            size
        } else {
            (size / 2).clamp(256, 512)
        };
        let sampler_idx = ensure_default_sampler(&mut root);
        let orig_mats = root
            .get("materials")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        for (mesh_idx, prim_idx) in keys {
            let gtris = &groups[&(mesh_idx, prim_idx)];
            let orig_mat_idx = gtris[0].material_idx.unwrap_or(0);
            let mut canvas = decode_existing_base_color(&root, &bin, orig_mat_idx, sub_size);
            let (cov, proj) = rasterize_group_into_canvas(gtris, &views, lo, hi, &mut canvas);
            total_covered += cov;
            total_projected += proj;
            materials_projected += 1;

            let mut png_bytes = Vec::new();
            canvas.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)?;
            if primary_albedo.is_none() {
                primary_albedo = Some(canvas);
            }
            let bv_idx = append_png_buffer_view(&mut root, &mut bin, &png_bytes);
            let img_idx = {
                let imgs = root
                    .as_object_mut()
                    .unwrap()
                    .entry("images")
                    .or_insert_with(|| json!([]))
                    .as_array_mut()
                    .unwrap();
                let i = imgs.len();
                imgs.push(json!({ "bufferView": bv_idx, "mimeType": "image/png" }));
                i
            };
            let tex_idx = {
                let texs = root
                    .as_object_mut()
                    .unwrap()
                    .entry("textures")
                    .or_insert_with(|| json!([]))
                    .as_array_mut()
                    .unwrap();
                let i = texs.len();
                texs.push(json!({ "sampler": sampler_idx, "source": img_idx }));
                i
            };
            let mut new_mat = orig_mats.get(orig_mat_idx).cloned().unwrap_or_else(|| {
                json!({
                    "name": format!("projected_{mesh_idx}_{prim_idx}"),
                    "pbrMetallicRoughness": {
                        "metallicFactor": 0.05,
                        "roughnessFactor": 0.55
                    }
                })
            });
            new_mat["name"] = json!(format!("projected_{mesh_idx}_{prim_idx}"));
            let pbr = new_mat
                .as_object_mut()
                .unwrap()
                .entry("pbrMetallicRoughness")
                .or_insert_with(|| json!({}));
            pbr["baseColorFactor"] = json!([1.0, 1.0, 1.0, 1.0]);
            pbr["baseColorTexture"] = json!({ "index": tex_idx });
            let new_mat_idx = {
                let mats = root
                    .as_object_mut()
                    .unwrap()
                    .entry("materials")
                    .or_insert_with(|| json!([]))
                    .as_array_mut()
                    .unwrap();
                let i = mats.len();
                mats.push(new_mat);
                i
            };
            if let Some(prim) = root
                .get_mut("meshes")
                .and_then(Value::as_array_mut)
                .and_then(|m| m.get_mut(mesh_idx))
                .and_then(|m| m.get_mut("primitives"))
                .and_then(Value::as_array_mut)
                .and_then(|p| p.get_mut(prim_idx))
            {
                prim["material"] = json!(new_mat_idx);
            }
        }
    }

    if let (Some(out_png), Some(img)) = (&opts.out_albedo_png, &primary_albedo) {
        if let Some(p) = out_png.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(p)?;
        }
        img.save(out_png)?;
    }

    write_glb_raw(output_glb, &mut root, &mut bin)?;

    // Self-check that the written GLB parses cleanly with `gltf` validator rules.
    if let Err(e) = crate::gltf_input::open(output_glb) {
        bail!("projected GLB failed glTF structural load check: {e:#}");
    }

    let views_used: Vec<String> = views
        .iter()
        .map(|v| {
            if v.mirrored {
                format!("{}(mirrored)", v.axis.label())
            } else {
                v.axis.label().to_string()
            }
        })
        .collect();
    let coverage_frac = if total_covered > 0 {
        (total_projected as f64 / total_covered as f64 * 1000.0).round() / 1000.0
    } else {
        0.0
    };

    Ok(ProjectPbrReport {
        input_glb: input_glb.display().to_string(),
        output_glb: output_glb.display().to_string(),
        atlas_size: size,
        views_used,
        materials_projected,
        triangles_rasterized: tris.len(),
        texels_covered: total_covered,
        texels_projected: total_projected,
        coverage_frac,
        delight_stats: if delight_stats_all.is_empty() {
            None
        } else {
            Some(delight_stats_all)
        },
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn extracts_foreground_and_clamps_pbr_luma() {
        let img = RgbImage::from_fn(80, 60, |x, y| {
            if (20..60).contains(&x) && (10..50).contains(&y) {
                Rgb([45, 90, 160])
            } else {
                Rgb([248, 248, 248])
            }
        });
        let (mask, bbox) = extract_photo_foreground(&img);
        assert_eq!(bbox, [20, 10, 60, 50]);
        assert!(mask[30 * 80 + 40]);
        assert!(!mask[5 * 80 + 5]);

        let bright = pbr_clamp_srgb([255.0, 255.0, 255.0]);
        assert!(bright[0] <= 244 && bright[0] >= 236);
        let dark = pbr_clamp_srgb([0.0, 0.0, 0.0]);
        assert!(dark[0] >= 46 && dark[0] <= 56);
    }
}
