//! Pure-Rust unposed 3D scan ingestion (`.ply`, `.obj`, `.glb`) for BlueDraft Spatial.
//!
//! Parses ASCII & binary little-endian `.ply` point clouds/meshes, `.obj` meshes, and
//! glTF 2.0 `.glb` scans into deterministic Y-down metric surface samples `(point_m, rgb)`
//! ready for 64-plane RANSAC wall/floor extraction and residual `ObjectProxy` clustering.
//! Epistemic rule: mesh/point-cloud scans have no camera ray traversal history, so they
//! never fabricate `openings` or `toward_camera` bias.

use anyhow::{bail, ensure, Context, Result};
use glam::{DMat4, DQuat, DVec3 as V, DVec4};
use serde_json::Value;
use std::fs;
use std::path::Path;

const MAX_SCAN_SAMPLES: usize = 120_000;

/// Load surface points `(x, y, z)` in Survey Y-down meters with optional sRGB vertex/material color.
pub(crate) fn load_scan_points(path: &Path) -> Result<(Vec<(V, Option<[u8; 3]>)>, Vec<u8>)> {
    let raw = fs::read(path).with_context(|| format!("reading scan {}", path.display()))?;
    ensure!(
        !raw.is_empty() && raw.len() <= 256 * 1024 * 1024,
        "scan file empty or exceeds 256 MiB"
    );
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let pts = match ext.as_str() {
        "ply" => parse_ply(&raw)?,
        "obj" => parse_obj(&raw)?,
        "glb" => parse_glb(&raw)?,
        other => bail!("unsupported 3D scan extension .{other}"),
    };
    ensure!(
        pts.len() >= 32,
        "scan contains fewer than 32 valid 3D surface points"
    );
    Ok((pts, raw))
}

#[inline]
fn yup_to_survey(p: V) -> V {
    // Convert standard glTF / RoomPlan / Polycam Y-up `(x, y, z)` to Survey Y-down `(x, -y, -z)`.
    // `draft.rs` maps Survey `(x, y, z)` back via `(x, -y, -z)`, recovering exact original coords.
    V::new(p.x, -p.y, -p.z)
}

fn push_triangle_samples(
    p0: V,
    p1: V,
    p2: V,
    c0: Option<[u8; 3]>,
    c1: Option<[u8; 3]>,
    c2: Option<[u8; 3]>,
    target_density: f64,
    out: &mut Vec<(V, Option<[u8; 3]>)>,
) {
    let area = 0.5 * (p1 - p0).cross(p2 - p0).length();
    if !area.is_finite() || area < 1e-8 {
        return;
    }
    let avg_c = match (c0, c1, c2) {
        (Some(a), Some(b), Some(c)) => Some([
            ((a[0] as u16 + b[0] as u16 + c[0] as u16) / 3) as u8,
            ((a[1] as u16 + b[1] as u16 + c[1] as u16) / 3) as u8,
            ((a[2] as u16 + b[2] as u16 + c[2] as u16) / 3) as u8,
        ]),
        (Some(a), _, _) => Some(a),
        (_, Some(b), _) => Some(b),
        (_, _, Some(c)) => Some(c),
        _ => None,
    };
    let n = ((area * target_density).ceil() as usize).clamp(1, 2048);
    // Low-discrepancy R2 quasi-random sequence seeded by cumulative sample index gives
    // deterministic, isotropic, area-uniform coverage on skinny tall cylinder/arch facets
    // without grid-aligned horizontal ring aliasing.
    const A1: f64 = 0.7548776662466927;
    const A2: f64 = 0.5698402909980532;
    let base = (out.len() as u64).wrapping_add(1);
    for k in 0..n {
        let idx = (base + k as u64) as f64;
        let mut u = (0.5 + idx * A1).fract();
        let mut v = (0.5 + idx * A2).fract();
        if u + v > 1.0 {
            u = 1.0 - u;
            v = 1.0 - v;
        }
        let w = (1.0 - u - v).max(0.0);
        let p = p0 * w + p1 * u + p2 * v;
        if p.is_finite() {
            out.push((yup_to_survey(p), avg_c));
        }
    }
}

fn downsample_deterministic(mut pts: Vec<(V, Option<[u8; 3]>)>) -> Vec<(V, Option<[u8; 3]>)> {
    if pts.len() <= MAX_SCAN_SAMPLES {
        return pts;
    }
    let step = pts.len() as f64 / MAX_SCAN_SAMPLES as f64;
    let mut out = Vec::with_capacity(MAX_SCAN_SAMPLES);
    for k in 0..MAX_SCAN_SAMPLES {
        let idx = ((k as f64 * step).floor() as usize).min(pts.len() - 1);
        out.push(pts[idx]);
    }
    pts.clear();
    out
}

#[derive(Clone, Copy)]
enum PlyType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PlyType {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            other => bail!("unsupported PLY scalar type {other}"),
        })
    }

    fn read_le(self, bytes: &[u8], off: &mut usize) -> Result<f64> {
        let take = |n: usize, off: &mut usize| -> Result<&[u8]> {
            ensure!(*off + n <= bytes.len(), "unexpected EOF in binary PLY");
            let s = &bytes[*off..*off + n];
            *off += n;
            Ok(s)
        };
        Ok(match self {
            Self::I8 => i8::from_le_bytes(take(1, off)?.try_into().unwrap()) as f64,
            Self::U8 => take(1, off)?[0] as f64,
            Self::I16 => i16::from_le_bytes(take(2, off)?.try_into().unwrap()) as f64,
            Self::U16 => u16::from_le_bytes(take(2, off)?.try_into().unwrap()) as f64,
            Self::I32 => i32::from_le_bytes(take(4, off)?.try_into().unwrap()) as f64,
            Self::U32 => u32::from_le_bytes(take(4, off)?.try_into().unwrap()) as f64,
            Self::F32 => f32::from_le_bytes(take(4, off)?.try_into().unwrap()) as f64,
            Self::F64 => f64::from_le_bytes(take(8, off)?.try_into().unwrap()),
        })
    }
}

fn parse_ply(raw: &[u8]) -> Result<Vec<(V, Option<[u8; 3]>)>> {
    // Locate `end_header\n` (or `\r\n`)
    let marker = b"end_header";
    let hdr_pos = raw
        .windows(marker.len())
        .position(|w| w == marker)
        .context("missing PLY end_header")?;
    let mut body_start = hdr_pos + marker.len();
    if raw.get(body_start) == Some(&b'\r') {
        body_start += 1;
    }
    if raw.get(body_start) == Some(&b'\n') {
        body_start += 1;
    }
    let header_str = std::str::from_utf8(&raw[..hdr_pos]).context("invalid UTF-8 PLY header")?;

    let mut is_binary_le = false;
    let mut is_ascii = false;
    let mut cur_elem = String::new();
    let mut vert_count = 0usize;
    let mut face_count = 0usize;
    let mut vert_props: Vec<(String, PlyType)> = Vec::new();
    let mut face_list_types: Option<(PlyType, PlyType)> = None;

    for line in header_str.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "format" if parts.len() >= 2 => match parts[1] {
                "ascii" => is_ascii = true,
                "binary_little_endian" => is_binary_le = true,
                other => bail!("unsupported PLY format {other}"),
            },
            "element" if parts.len() >= 3 => {
                cur_elem = parts[1].to_string();
                let cnt: usize = parts[2].parse().context("invalid PLY element count")?;
                if cur_elem == "vertex" {
                    vert_count = cnt;
                } else if cur_elem == "face" {
                    face_count = cnt;
                }
            }
            "property" if cur_elem == "vertex" && parts.len() >= 3 && parts[1] != "list" => {
                vert_props.push((parts[2].to_string(), PlyType::parse(parts[1])?));
            }
            "property" if cur_elem == "face" && parts.len() >= 5 && parts[1] == "list" => {
                face_list_types = Some((PlyType::parse(parts[2])?, PlyType::parse(parts[3])?));
            }
            _ => {}
        }
    }
    ensure!(is_ascii || is_binary_le, "missing PLY format declaration");
    ensure!(vert_count >= 3, "PLY has fewer than 3 vertices");

    let xi = vert_props
        .iter()
        .position(|(n, _)| n == "x")
        .context("PLY missing vertex x")?;
    let yi = vert_props
        .iter()
        .position(|(n, _)| n == "y")
        .context("PLY missing vertex y")?;
    let zi = vert_props
        .iter()
        .position(|(n, _)| n == "z")
        .context("PLY missing vertex z")?;
    let ri = vert_props.iter().position(|(n, _)| n == "red" || n == "r");
    let gi = vert_props.iter().position(|(n, _)| n == "green" || n == "g");
    let bi = vert_props.iter().position(|(n, _)| n == "blue" || n == "b");
    let color_is_float = ri.is_some_and(|i| matches!(vert_props[i].1, PlyType::F32 | PlyType::F64));

    let mut verts: Vec<(V, Option<[u8; 3]>)> = Vec::with_capacity(vert_count.min(200_000));
    let mut faces: Vec<[usize; 3]> = Vec::new();

    if is_ascii {
        let body = std::str::from_utf8(&raw[body_start..]).context("invalid ASCII PLY body")?;
        let mut lines = body.lines().filter(|l| !l.trim().is_empty());
        for _ in 0..vert_count {
            let line = lines.next().context("truncated ASCII PLY vertices")?;
            let toks: Vec<&str> = line.split_whitespace().collect();
            ensure!(toks.len() >= vert_props.len(), "short ASCII PLY vertex row");
            let x: f64 = toks[xi].parse()?;
            let y: f64 = toks[yi].parse()?;
            let z: f64 = toks[zi].parse()?;
            let rgb = match (ri, gi, bi) {
                (Some(r), Some(g), Some(b)) => {
                    let rv: f64 = toks[r].parse()?;
                    let gv: f64 = toks[g].parse()?;
                    let bv: f64 = toks[b].parse()?;
                    let s = if color_is_float && rv <= 1.0 && gv <= 1.0 && bv <= 1.0 {
                        255.0
                    } else {
                        1.0
                    };
                    Some([
                        (rv * s).round().clamp(0.0, 255.0) as u8,
                        (gv * s).round().clamp(0.0, 255.0) as u8,
                        (bv * s).round().clamp(0.0, 255.0) as u8,
                    ])
                }
                _ => None,
            };
            verts.push((V::new(x, y, z), rgb));
        }
        for _ in 0..face_count {
            let Some(line) = lines.next() else {
                break;
            };
            let toks: Vec<&str> = line.split_whitespace().collect();
            if toks.len() >= 4 {
                let n: usize = toks[0].parse().unwrap_or(0);
                if n >= 3 && toks.len() > n {
                    let i0: usize = toks[1].parse()?;
                    for k in 1..(n - 1) {
                        let i1: usize = toks[1 + k].parse()?;
                        let i2: usize = toks[2 + k].parse()?;
                        faces.push([i0, i1, i2]);
                    }
                }
            }
        }
    } else {
        let mut off = body_start;
        let mut vals = vec![0.0f64; vert_props.len()];
        for _ in 0..vert_count {
            for (k, &(_, ty)) in vert_props.iter().enumerate() {
                vals[k] = ty.read_le(raw, &mut off)?;
            }
            let rgb = match (ri, gi, bi) {
                (Some(r), Some(g), Some(b)) => {
                    let s = if color_is_float && vals[r] <= 1.0 && vals[g] <= 1.0 && vals[b] <= 1.0
                    {
                        255.0
                    } else {
                        1.0
                    };
                    Some([
                        (vals[r] * s).round().clamp(0.0, 255.0) as u8,
                        (vals[g] * s).round().clamp(0.0, 255.0) as u8,
                        (vals[b] * s).round().clamp(0.0, 255.0) as u8,
                    ])
                }
                _ => None,
            };
            verts.push((V::new(vals[xi], vals[yi], vals[zi]), rgb));
        }
        if face_count > 0 {
            if let Some((cnt_ty, idx_ty)) = face_list_types {
                for _ in 0..face_count {
                    let n = cnt_ty.read_le(raw, &mut off)?.round().max(0.0) as usize;
                    let mut idxs = Vec::with_capacity(n);
                    for _ in 0..n {
                        idxs.push(idx_ty.read_le(raw, &mut off)?.round().max(0.0) as usize);
                    }
                    for k in 1..n.saturating_sub(1) {
                        faces.push([idxs[0], idxs[k], idxs[k + 1]]);
                    }
                }
            }
        }
    }

    if !faces.is_empty() {
        let total_area: f64 = faces
            .iter()
            .filter_map(|&[a, b, c]| {
                let (p0, p1, p2) = (verts.get(a)?.0, verts.get(b)?.0, verts.get(c)?.0);
                Some(0.5 * (p1 - p0).cross(p2 - p0).length())
            })
            .filter(|a| a.is_finite())
            .sum();
        let density = (60_000.0 / total_area.max(0.1)).clamp(80.0, 4000.0);
        let mut sampled = Vec::with_capacity(64_000);
        for &[a, b, c] in &faces {
            if let (Some(&(p0, c0)), Some(&(p1, c1)), Some(&(p2, c2))) =
                (verts.get(a), verts.get(b), verts.get(c))
            {
                push_triangle_samples(p0, p1, p2, c0, c1, c2, density, &mut sampled);
            }
        }
        return Ok(downsample_deterministic(sampled));
    }

    let pts = verts
        .into_iter()
        .filter(|(p, _)| p.is_finite())
        .map(|(p, c)| (yup_to_survey(p), c))
        .collect();
    Ok(downsample_deterministic(pts))
}

fn parse_obj(raw: &[u8]) -> Result<Vec<(V, Option<[u8; 3]>)>> {
    let txt = std::str::from_utf8(raw).context("invalid UTF-8 OBJ")?;
    let mut verts: Vec<(V, Option<[u8; 3]>)> = Vec::new();
    let mut faces: Vec<[usize; 3]> = Vec::new();
    for line in txt.lines() {
        let l = line.trim();
        if l.starts_with("v ") {
            let toks: Vec<&str> = l.split_whitespace().collect();
            if toks.len() >= 4 {
                let x: f64 = toks[1].parse()?;
                let y: f64 = toks[2].parse()?;
                let z: f64 = toks[3].parse()?;
                let rgb = if toks.len() >= 7 {
                    let r: f64 = toks[4].parse().unwrap_or(0.5);
                    let g: f64 = toks[5].parse().unwrap_or(0.5);
                    let b: f64 = toks[6].parse().unwrap_or(0.5);
                    let s = if r <= 1.0 && g <= 1.0 && b <= 1.0 {
                        255.0
                    } else {
                        1.0
                    };
                    Some([
                        (r * s).round().clamp(0.0, 255.0) as u8,
                        (g * s).round().clamp(0.0, 255.0) as u8,
                        (b * s).round().clamp(0.0, 255.0) as u8,
                    ])
                } else {
                    None
                };
                verts.push((V::new(x, y, z), rgb));
            }
        } else if l.starts_with("f ") {
            let toks: Vec<&str> = l.split_whitespace().skip(1).collect();
            let mut idxs = Vec::with_capacity(toks.len());
            for tok in toks {
                let head = tok.split('/').next().unwrap_or("");
                if let Ok(raw_i) = head.parse::<isize>() {
                    let idx = if raw_i > 0 {
                        (raw_i - 1) as usize
                    } else {
                        (verts.len() as isize + raw_i).max(0) as usize
                    };
                    idxs.push(idx);
                }
            }
            for k in 1..idxs.len().saturating_sub(1) {
                faces.push([idxs[0], idxs[k], idxs[k + 1]]);
            }
        }
    }
    if !faces.is_empty() {
        let total_area: f64 = faces
            .iter()
            .filter_map(|&[a, b, c]| {
                let (p0, p1, p2) = (verts.get(a)?.0, verts.get(b)?.0, verts.get(c)?.0);
                Some(0.5 * (p1 - p0).cross(p2 - p0).length())
            })
            .filter(|a| a.is_finite())
            .sum();
        let density = (60_000.0 / total_area.max(0.1)).clamp(80.0, 4000.0);
        let mut sampled = Vec::with_capacity(64_000);
        for &[a, b, c] in &faces {
            if let (Some(&(p0, c0)), Some(&(p1, c1)), Some(&(p2, c2))) =
                (verts.get(a), verts.get(b), verts.get(c))
            {
                push_triangle_samples(p0, p1, p2, c0, c1, c2, density, &mut sampled);
            }
        }
        return Ok(downsample_deterministic(sampled));
    }
    Ok(downsample_deterministic(
        verts
            .into_iter()
            .filter(|(p, _)| p.is_finite())
            .map(|(p, c)| (yup_to_survey(p), c))
            .collect(),
    ))
}

fn glb_accessor_slice<'a>(
    root: &Value,
    bin: &'a [u8],
    acc_idx: usize,
) -> Result<(&'a [u8], usize, usize, u64)> {
    let acc = root["accessors"]
        .get(acc_idx)
        .context("missing glTF accessor")?;
    let bv_idx = acc["bufferView"].as_u64().context("accessor missing bufferView")? as usize;
    let bv = root["bufferViews"]
        .get(bv_idx)
        .context("missing glTF bufferView")?;
    let bv_off = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let bv_len = bv.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
    let acc_off = acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let count = acc["count"].as_u64().context("accessor missing count")? as usize;
    let comp = acc["componentType"].as_u64().context("accessor missing componentType")?;
    let stride = bv.get("byteStride").and_then(Value::as_u64).unwrap_or(0) as usize;
    let start = bv_off + acc_off;
    let end = (bv_off + bv_len).min(bin.len());
    ensure!(start <= end, "glTF accessor out of BIN bounds");
    Ok((&bin[start..end], count, stride, comp))
}

fn parse_glb(raw: &[u8]) -> Result<Vec<(V, Option<[u8; 3]>)>> {
    ensure!(
        raw.len() >= 20 && &raw[0..4] == b"glTF",
        "invalid binary GLB header"
    );
    let json_len = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
    ensure!(&raw[16..20] == b"JSON" && 20 + json_len <= raw.len(), "corrupt GLB JSON chunk");
    let root: Value = serde_json::from_slice(&raw[20..20 + json_len])?;
    let bin_start = 20 + json_len;
    let bin = if bin_start + 8 <= raw.len() && &raw[bin_start + 4..bin_start + 8] == b"BIN\0" {
        let bin_len = u32::from_le_bytes(raw[bin_start..bin_start + 4].try_into().unwrap()) as usize;
        &raw[bin_start + 8..(bin_start + 8 + bin_len).min(raw.len())]
    } else {
        &[][..]
    };

    let nodes = root.get("nodes").and_then(Value::as_array);
    let meshes = root.get("meshes").and_then(Value::as_array);
    let mats = root.get("materials").and_then(Value::as_array);
    let mut tris: Vec<(V, V, V, Option<[u8; 3]>)> = Vec::new();

    fn node_matrix(n: &Value) -> DMat4 {
        if let Some(m) = n.get("matrix").and_then(Value::as_array).filter(|a| a.len() == 16) {
            let mut cols = [0.0f64; 16];
            for (i, v) in m.iter().enumerate() {
                cols[i] = v.as_f64().unwrap_or(0.0);
            }
            return DMat4::from_cols_array(&cols);
        }
        let t = n
            .get("translation")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 3)
            .map(|a| {
                V::new(
                    a[0].as_f64().unwrap_or(0.0),
                    a[1].as_f64().unwrap_or(0.0),
                    a[2].as_f64().unwrap_or(0.0),
                )
            })
            .unwrap_or(V::ZERO);
        let r = n
            .get("rotation")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 4)
            .map(|a| {
                DQuat::from_xyzw(
                    a[0].as_f64().unwrap_or(0.0),
                    a[1].as_f64().unwrap_or(0.0),
                    a[2].as_f64().unwrap_or(0.0),
                    a[3].as_f64().unwrap_or(1.0),
                )
                .normalize()
            })
            .unwrap_or(DQuat::IDENTITY);
        let s = n
            .get("scale")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 3)
            .map(|a| {
                V::new(
                    a[0].as_f64().unwrap_or(1.0),
                    a[1].as_f64().unwrap_or(1.0),
                    a[2].as_f64().unwrap_or(1.0),
                )
            })
            .unwrap_or(V::ONE);
        DMat4::from_scale_rotation_translation(s, r, t)
    }

    fn lin_to_srgb(v: f64) -> u8 {
        let c = v.clamp(0.0, 1.0);
        let s = if c <= 0.0031308 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0).round().clamp(0.0, 255.0) as u8
    }

    fn walk(
        idx: usize,
        parent: DMat4,
        root: &Value,
        bin: &[u8],
        nodes: &[Value],
        meshes: &[Value],
        mats: Option<&Vec<Value>>,
        tris: &mut Vec<(V, V, V, Option<[u8; 3]>)>,
    ) -> Result<()> {
        let Some(node) = nodes.get(idx) else {
            return Ok(());
        };
        let world = parent * node_matrix(node);
        if let Some(mi) = node.get("mesh").and_then(Value::as_u64) {
            if let Some(mesh) = meshes.get(mi as usize) {
                if let Some(prims) = mesh.get("primitives").and_then(Value::as_array) {
                    for prim in prims {
                        let Some(pos_idx) = prim
                            .get("attributes")
                            .and_then(|a| a.get("POSITION"))
                            .and_then(Value::as_u64)
                        else {
                            continue;
                        };
                        let (pbytes, pcnt, pstride, pcomp) =
                            glb_accessor_slice(root, bin, pos_idx as usize)?;
                        if pcomp != 5126 {
                            continue;
                        }
                        let step = if pstride == 0 { 12 } else { pstride };
                        let mut positions = Vec::with_capacity(pcnt);
                        for i in 0..pcnt {
                            let o = i * step;
                            if o + 12 > pbytes.len() {
                                break;
                            }
                            let x = f32::from_le_bytes(pbytes[o..o + 4].try_into().unwrap()) as f64;
                            let y =
                                f32::from_le_bytes(pbytes[o + 4..o + 8].try_into().unwrap()) as f64;
                            let z = f32::from_le_bytes(pbytes[o + 8..o + 12].try_into().unwrap())
                                as f64;
                            let wv = world * DVec4::new(x, y, z, 1.0);
                            positions.push(V::new(wv.x, wv.y, wv.z));
                        }
                        let mat_rgb = prim
                            .get("material")
                            .and_then(Value::as_u64)
                            .and_then(|m_i| mats.and_then(|arr| arr.get(m_i as usize)))
                            .and_then(|m| m.get("pbrMetallicRoughness"))
                            .and_then(|p| p.get("baseColorFactor"))
                            .and_then(Value::as_array)
                            .filter(|a| a.len() >= 3)
                            .map(|a| {
                                [
                                    lin_to_srgb(a[0].as_f64().unwrap_or(0.5)),
                                    lin_to_srgb(a[1].as_f64().unwrap_or(0.5)),
                                    lin_to_srgb(a[2].as_f64().unwrap_or(0.5)),
                                ]
                            });
                        let indices: Vec<usize> =
                            if let Some(ii) = prim.get("indices").and_then(Value::as_u64) {
                                let (ibytes, icnt, _, icomp) =
                                    glb_accessor_slice(root, bin, ii as usize)?;
                                let mut out = Vec::with_capacity(icnt);
                                for i in 0..icnt {
                                    let val = match icomp {
                                        5121 if i < ibytes.len() => ibytes[i] as usize,
                                        5123 if i * 2 + 2 <= ibytes.len() => u16::from_le_bytes(
                                            ibytes[i * 2..i * 2 + 2].try_into().unwrap(),
                                        )
                                            as usize,
                                        5125 if i * 4 + 4 <= ibytes.len() => u32::from_le_bytes(
                                            ibytes[i * 4..i * 4 + 4].try_into().unwrap(),
                                        )
                                            as usize,
                                        _ => break,
                                    };
                                    out.push(val);
                                }
                                out
                            } else {
                                (0..positions.len()).collect()
                            };
                        for ch in indices.chunks_exact(3) {
                            if let (Some(&p0), Some(&p1), Some(&p2)) = (
                                positions.get(ch[0]),
                                positions.get(ch[1]),
                                positions.get(ch[2]),
                            ) {
                                tris.push((p0, p1, p2, mat_rgb));
                            }
                        }
                    }
                }
            }
        }
        if let Some(children) = node.get("children").and_then(Value::as_array) {
            for ch in children {
                if let Some(ci) = ch.as_u64() {
                    walk(ci as usize, world, root, bin, nodes, meshes, mats, tris)?;
                }
            }
        }
        Ok(())
    }

    if let (Some(nodes), Some(meshes)) = (nodes, meshes) {
        let scene_idx = root.get("scene").and_then(Value::as_u64).unwrap_or(0) as usize;
        if let Some(roots) = root
            .get("scenes")
            .and_then(Value::as_array)
            .and_then(|s| s.get(scene_idx))
            .and_then(|s| s.get("nodes"))
            .and_then(Value::as_array)
        {
            for rn in roots {
                if let Some(ni) = rn.as_u64() {
                    walk(ni as usize, DMat4::IDENTITY, &root, bin, nodes, meshes, mats, &mut tris)?;
                }
            }
        } else {
            for ni in 0..nodes.len() {
                walk(ni, DMat4::IDENTITY, &root, bin, nodes, meshes, mats, &mut tris)?;
            }
        }
    }

    let total_area: f64 = tris
        .iter()
        .map(|&(p0, p1, p2, _)| 0.5 * (p1 - p0).cross(p2 - p0).length())
        .filter(|a| a.is_finite())
        .sum();
    let density = (60_000.0 / total_area.max(0.1)).clamp(80.0, 4000.0);
    let mut sampled = Vec::with_capacity(64_000);
    for &(p0, p1, p2, rgb) in &tris {
        push_triangle_samples(p0, p1, p2, rgb, rgb, rgb, density, &mut sampled);
    }
    Ok(downsample_deterministic(sampled))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn parses_ascii_ply_and_obj_room_surfaces() {
        let dir = std::env::temp_dir().join(format!(
            "bd-scan-unit-{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();

        // 1. ASCII PLY quad mesh (two triangles forming a 2m x 2m floor at y = 0)
        let ply = "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n-1 0 -1 190 170 140\n1 0 -1 190 170 140\n1 0 1 190 170 140\n-1 0 1 190 170 140\n4 0 1 2 3\n";
        let ply_path = dir.join("floor.ply");
        fs::write(&ply_path, ply).unwrap();
        let (pts, _) = load_scan_points(&ply_path).unwrap();
        assert!(pts.len() >= 100, "expected dense triangle samples from ASCII PLY, got {}", pts.len());
        assert_eq!(pts[0].1, Some([190, 170, 140]));

        // 2. OBJ quad wall with vertex colors
        let obj = "v -1 0 -2 0.8 0.5 0.4\nv 1 0 -2 0.8 0.5 0.4\nv 1 2 -2 0.8 0.5 0.4\nv -1 2 -2 0.8 0.5 0.4\nf 1 2 3 4\n";
        let obj_path = dir.join("wall.obj");
        fs::write(&obj_path, obj).unwrap();
        let (opts, _) = load_scan_points(&obj_path).unwrap();
        assert!(opts.len() >= 100, "expected dense triangle samples from OBJ, got {}", opts.len());
        assert_eq!(opts[0].1, Some([204, 128, 102]));

        // 3. Minimal valid binary GLB (2 triangles forming a 2m x 2m wall with baseColorFactor)
        let mut bin = Vec::<u8>::new();
        for &[x, y, z] in &[
            [-1.0f32, 0.0, -2.0],
            [1.0, 0.0, -2.0],
            [1.0, 2.0, -2.0],
            [-1.0, 2.0, -2.0],
        ] {
            bin.extend_from_slice(&x.to_le_bytes());
            bin.extend_from_slice(&y.to_le_bytes());
            bin.extend_from_slice(&z.to_le_bytes());
        }
        let idx_off = bin.len();
        for &i in &[0u16, 1, 2, 0, 2, 3] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let gltf_json = format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":48}},{{"buffer":0,"byteOffset":{},"byteLength":12}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3"}},{{"bufferView":1,"componentType":5123,"count":6,"type":"SCALAR"}}],"materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[0.5,0.6,0.7,1.0]}}}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"material":0}}]}}],"nodes":[{{"mesh":0}}],"scenes":[{{"nodes":[0]}}],"scene":0}}"#,
            bin.len(),
            idx_off
        );
        let mut jb = gltf_json.into_bytes();
        while jb.len() % 4 != 0 {
            jb.push(b' ');
        }
        let total_len = 12 + 8 + jb.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&jb);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin);
        let glb_path = dir.join("wall.glb");
        fs::write(&glb_path, &glb).unwrap();
        let (gpts, _) = load_scan_points(&glb_path).unwrap();
        assert!(gpts.len() >= 100, "expected dense triangle samples from GLB, got {}", gpts.len());
        assert_eq!(gpts[0].1, Some([188, 203, 218]));

        let _ = fs::remove_dir_all(&dir);
    }
}
