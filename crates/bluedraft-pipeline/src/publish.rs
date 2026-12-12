//! `publish`: One-command verified Game Engine & 3D-Print/CAD export pipeline (`bluedraft publish`).
//!
//! Chains mandatory pre-publish quality gates (`solve`, `verify-geo`, `verify-tex`, `gltf_validator`)
//! with deterministic target packaging:
//! - Real-time Game targets (`game`, `threejs`, `godot`, `unreal`):
//!   Validated LOD0 + UV/animation-preserving QEM LOD1/LOD2 + optional `EXT_meshopt_compression`
//!   + optional GPU-compressed Basis UASTC `KTX2` (`KHR_texture_basisu`) + post-export `gltf_validator`.
//! - 3D-Print / CAD manufacturing target (`print`):
//!   Watertightness enforcement + pure-Rust Z-up millimeter Binary `.stl` + pure-Rust multi-part
//!   colored `.3mf` Open Packaging archive + optional `.step` via `sculta`.
//! - Combined `all` target emits both `game/` and `print/` packages under one manifest.

use anyhow::{bail, Context, Result};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use bluedraft_engine::hierarchy::solve_blueprint_tree;
use bluedraft_engine::mesh::{load_glb_meshes, TriMesh};
use bluedraft_engine::schema::BlueprintSpec;
use bluedraft_engine::solve::SolvedBlueprint;
use bluedraft_engine::verify_geo::verify_geometry;
use bluedraft_engine::verify_tex::verify_textures;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PublishTarget {
    Game,
    Threejs,
    Godot,
    Unreal,
    Print,
    All,
}

impl PublishTarget {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "game" => Ok(Self::Game),
            "threejs" | "three" | "web" => Ok(Self::Threejs),
            "godot" | "godot4" => Ok(Self::Godot),
            "unreal" | "ue5" => Ok(Self::Unreal),
            "print" | "3dprint" | "cad" | "stl" | "3mf" => Ok(Self::Print),
            "all" => Ok(Self::All),
            other => bail!(
                "unsupported publish target {other:?} (use game|threejs|godot|unreal|print|all)"
            ),
        }
    }

    pub fn includes_game(self) -> bool {
        !matches!(self, Self::Print)
    }

    pub fn includes_print(self) -> bool {
        matches!(self, Self::Print | Self::All)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Game => "game",
            Self::Threejs => "threejs",
            Self::Godot => "godot",
            Self::Unreal => "unreal",
            Self::Print => "print",
            Self::All => "all",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PublishOptions {
    pub target: PublishTarget,
    pub out_dir: PathBuf,
    pub sculta_source: Option<PathBuf>,
    pub lod_ratios: Vec<f64>,
    pub meshopt: bool,
    pub ktx2: bool,
    pub skip_gates: bool,
    pub strict: bool,
}

impl Default for PublishOptions {
    fn default() -> Self {
        Self {
            target: PublishTarget::Game,
            out_dir: PathBuf::from("dist_publish"),
            sculta_source: None,
            lod_ratios: vec![1.0, 0.5, 0.22],
            meshopt: true,
            ktx2: false,
            skip_gates: false,
            strict: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateSummary {
    pub constraints_passed: bool,
    pub geo_passed: bool,
    pub geo_p0: usize,
    pub geo_p1: usize,
    pub watertight_all: bool,
    pub tex_passed: Option<bool>,
    pub tex_p0: Option<usize>,
    pub tex_p1: Option<usize>,
    pub input_gltf_validator_errors: Option<usize>,
    pub skipped: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishedArtifact {
    pub role: String,
    pub format: String,
    pub path: String,
    pub bytes: u64,
    pub savings_vs_input_pct: Option<f64>,
    pub triangles: Option<usize>,
    pub meshes: Option<usize>,
    pub validator_errors: Option<usize>,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishReport {
    pub bluedraft_version: String,
    pub blueprint_name: String,
    pub spec_hash: String,
    pub target: PublishTarget,
    pub input_glb: String,
    pub input_bytes: u64,
    pub out_dir: String,
    pub passed: bool,
    pub gates: GateSummary,
    pub tools_used: BTreeMap<String, String>,
    pub artifacts: Vec<PublishedArtifact>,
    pub notes: Vec<String>,
    pub integration_snippet: Option<String>,
}

// ---------------------------------------------------------------------------
pub use bluedraft_project::sha256_hex;

fn sha256_file(path: &Path) -> Result<(u64, String)> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {:?}", path))?;
    Ok((bytes.len() as u64, sha256_hex(&bytes)))
}

// ---------------------------------------------------------------------------
// Pure-Rust IEEE CRC32 + Uncompressed ZIP Archive Writer (for .3mf OPC)
// ---------------------------------------------------------------------------

pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

pub fn build_zip_store(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();

    for &(name, data) in entries {
        let name_bytes = name.as_bytes();
        let crc = crc32_ieee(data);
        let size = data.len() as u32;
        let local_offset = out.len() as u32;

        // Local file header (30 bytes + name)
        out.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // method: STORE
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        // Central directory header (46 bytes + name)
        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0u16.to_le_bytes()); // flags
        central.extend_from_slice(&0u16.to_le_bytes()); // method: STORE
        central.extend_from_slice(&0u16.to_le_bytes()); // mod time
        central.extend_from_slice(&0u16.to_le_bytes()); // mod date
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central.extend_from_slice(&0u16.to_le_bytes()); // disk start
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&local_offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);

    // End of central directory record (22 bytes)
    let count = entries.len() as u16;
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // disk number
    out.extend_from_slice(&0u16.to_le_bytes()); // cd start disk
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust Watertight Binary STL & Multi-Part Colored 3MF Exporters (mm, Z-up)
// ---------------------------------------------------------------------------

/// Convert glTF Y-up `(x, y, z)` in mm to Z-up CAD/Slicer coordinates `(x, -z, y - min_y)` grounded at `Z = 0`.
#[inline]
fn yup_to_zup_mm(p: DVec3, min_y: f64) -> [f32; 3] {
    [p.x as f32, (-p.z) as f32, (p.y - min_y) as f32]
}

fn scene_min_y(meshes: &[TriMesh]) -> f64 {
    let mut min_y = f64::INFINITY;
    for m in meshes {
        if m.aabb.is_valid() {
            min_y = min_y.min(m.aabb.min[1]);
        }
    }
    if min_y.is_finite() {
        min_y
    } else {
        0.0
    }
}

/// Export all meshes as a single grounded Z-up millimeter IEEE-754 Binary `.stl`.
pub fn export_binary_stl_mm(
    meshes: &[TriMesh],
    model_name: &str,
    out_path: &Path,
) -> Result<usize> {
    let min_y = scene_min_y(meshes);
    let total_tris: usize = meshes.iter().map(|m| m.tris.len()).sum();

    let mut buf = Vec::with_capacity(84 + total_tris * 50);
    let mut header = [0u8; 80];
    let tag = format!(
        "BlueDraft v{} mm Z-up | {}",
        env!("CARGO_PKG_VERSION"),
        model_name
    );
    let tag_bytes = tag.as_bytes();
    let copy_len = tag_bytes.len().min(80);
    header[..copy_len].copy_from_slice(&tag_bytes[..copy_len]);
    buf.extend_from_slice(&header);
    buf.extend_from_slice(&(total_tris as u32).to_le_bytes());

    for m in meshes {
        for &[i0, i1, i2] in &m.tris {
            let v0 = yup_to_zup_mm(m.verts[i0], min_y);
            let v1 = yup_to_zup_mm(m.verts[i1], min_y);
            let v2 = yup_to_zup_mm(m.verts[i2], min_y);
            let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
            let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
            let nx = e1[1] * e2[2] - e1[2] * e2[1];
            let ny = e1[2] * e2[0] - e1[0] * e2[2];
            let nz = e1[0] * e2[1] - e1[1] * e2[0];
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            let n = if len > 1e-12 {
                [nx / len, ny / len, nz / len]
            } else {
                [0.0, 0.0, 1.0]
            };
            for c in n {
                buf.extend_from_slice(&c.to_le_bytes());
            }
            for v in [v0, v1, v2] {
                for c in v {
                    buf.extend_from_slice(&c.to_le_bytes());
                }
            }
            buf.extend_from_slice(&0u16.to_le_bytes());
        }
    }

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_path, &buf).with_context(|| format!("writing STL {:?}", out_path))?;
    Ok(total_tris)
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn normalize_hex_3mf(color: Option<&str>) -> String {
    let raw = color.unwrap_or("#B8BDC4").trim();
    let hex = raw.trim_start_matches('#');
    if hex.len() == 6 && hex.chars().all(|c| c.is_ascii_hexdigit()) {
        format!("#{}FF", hex.to_ascii_uppercase())
    } else if hex.len() == 8 && hex.chars().all(|c| c.is_ascii_hexdigit()) {
        format!("#{}", hex.to_ascii_uppercase())
    } else {
        "#B8BDC4FF".to_string()
    }
}

/// Export all meshes as a multi-part, millimeter, Z-up, base-colored `.3mf` package
/// compatible with PrusaSlicer, Bambu Studio, OrcaSlicer, and Cura.
pub fn export_3mf_mm(
    meshes: &[TriMesh],
    solved: &SolvedBlueprint,
    out_path: &Path,
) -> Result<usize> {
    let min_y = scene_min_y(meshes);

    // Map mesh names -> blueprint part display colors when available
    let mut palette: Vec<(String, String)> = Vec::new();
    let mut color_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut mesh_mat_idx: Vec<usize> = Vec::with_capacity(meshes.len());

    for m in meshes {
        let mut matched_color: Option<&str> = None;
        for p in &solved.parts {
            let pat_match = p.mesh_patterns.iter().any(|pat| {
                bluedraft_engine::mesh::glob_matches(pat, &m.name)
                    || bluedraft_engine::mesh::glob_matches(pat, &m.node_name)
            });
            if pat_match
                || m.name.eq_ignore_ascii_case(&p.id)
                || m.node_name.eq_ignore_ascii_case(&p.id)
            {
                matched_color = p.color.as_deref();
                break;
            }
        }
        let hex = normalize_hex_3mf(matched_color);
        let idx = if let Some(&i) = color_to_idx.get(&hex) {
            i
        } else {
            let i = palette.len();
            let label = if !m.material_name.is_empty() {
                m.material_name.clone()
            } else {
                format!("Mat_{i}")
            };
            palette.push((label, hex.clone()));
            color_to_idx.insert(hex, i);
            i
        };
        mesh_mat_idx.push(idx);
    }

    let mut xml = String::with_capacity(4096 + meshes.len() * 1024);
    xml.push_str(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <metadata name="Application">BlueDraft v"#,
    );
    xml.push_str(env!("CARGO_PKG_VERSION"));
    xml.push_str("</metadata>\n  <metadata name=\"Title\">");
    xml.push_str(&xml_escape(&solved.name));
    xml.push_str("</metadata>\n  <resources>\n    <basematerials id=\"1\">\n");
    for (name, hex) in &palette {
        xml.push_str(&format!(
            "      <base name=\"{}\" displaycolor=\"{}\"/>\n",
            xml_escape(name),
            hex
        ));
    }
    xml.push_str("    </basematerials>\n");

    let mut total_tris = 0usize;
    let mut build_ids = Vec::with_capacity(meshes.len());
    for (mi, m) in meshes.iter().enumerate() {
        if m.tris.is_empty() {
            continue;
        }
        let obj_id = mi + 2;
        let pindex = mesh_mat_idx[mi];
        let obj_name = if !m.node_name.is_empty() {
            &m.node_name
        } else {
            &m.name
        };
        xml.push_str(&format!(
            "    <object id=\"{obj_id}\" name=\"{}\" type=\"model\" pid=\"1\" pindex=\"{pindex}\">\n      <mesh>\n        <vertices>\n",
            xml_escape(obj_name)
        ));
        for &v in &m.verts {
            let p = yup_to_zup_mm(v, min_y);
            xml.push_str(&format!(
                "          <vertex x=\"{:.4}\" y=\"{:.4}\" z=\"{:.4}\"/>\n",
                p[0], p[1], p[2]
            ));
        }
        xml.push_str("        </vertices>\n        <triangles>\n");
        for &[i0, i1, i2] in &m.tris {
            xml.push_str(&format!(
                "          <triangle v1=\"{i0}\" v2=\"{i1}\" v3=\"{i2}\"/>\n"
            ));
            total_tris += 1;
        }
        xml.push_str("        </triangles>\n      </mesh>\n    </object>\n");
        build_ids.push(obj_id);
    }

    xml.push_str("  </resources>\n  <build>\n");
    for oid in build_ids {
        xml.push_str(&format!("    <item objectid=\"{oid}\"/>\n"));
    }
    xml.push_str("  </build>\n</model>\n");

    let content_types = r#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"#;
    let rels = r#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"#;

    let archive = build_zip_store(&[
        ("[Content_Types].xml", content_types.as_bytes()),
        ("_rels/.rels", rels.as_bytes()),
        ("3D/3dmodel.model", xml.as_bytes()),
    ]);
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_path, &archive).with_context(|| format!("writing 3MF {:?}", out_path))?;
    Ok(total_tris)
}

// ---------------------------------------------------------------------------
// Tool Discovery & External Tool Wrappers (gltf_validator, ktx, optimize_glb, sculta)
// ---------------------------------------------------------------------------

use bluedraft_toolchain::{find_in_path, find_ktx_binary, find_optimizer_script};

fn run_gltf_validator(glb_path: &Path) -> Result<Option<usize>> {
    let Some(bin) = find_in_path("gltf_validator") else {
        return Ok(None);
    };
    let out = Command::new(bin)
        .args(["-o", "-m"])
        .arg(glb_path)
        .output()
        .with_context(|| format!("running gltf_validator on {:?}", glb_path))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    // gltf_validator prints a JSON object after header lines when `-o` is used
    if let Some(idx) = stdout.find('{') {
        if let Ok(val) = serde_json::from_str::<Value>(&stdout[idx..]) {
            if let Some(n) = val.pointer("/issues/numErrors").and_then(|v| v.as_u64()) {
                return Ok(Some(n as usize));
            }
        }
    }
    // Fallback: parse "Errors: N"
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("Errors:") {
            if let Some(tok) = rest.split(',').next() {
                if let Ok(n) = tok.trim().parse::<usize>() {
                    return Ok(Some(n));
                }
            }
        }
    }
    Ok(Some(if out.status.success() { 0 } else { 1 }))
}

fn run_optimize_glb(
    script: &Path,
    input: &Path,
    output: &Path,
    simplify_ratio: Option<f64>,
    meshopt: bool,
) -> Result<(usize, usize)> {
    let mut cmd = Command::new("node");
    cmd.arg(script)
        .arg("--in")
        .arg(input)
        .arg("--out")
        .arg(output);
    if let Some(r) = simplify_ratio {
        cmd.arg("--simplify").arg(format!("{r:.4}"));
        cmd.arg("--error").arg("0.008");
    }
    if meshopt {
        cmd.arg("--meshopt");
    }
    let out = cmd
        .output()
        .with_context(|| format!("running optimize_glb.mjs on {:?}", input))?;
    if !out.status.success() {
        bail!(
            "optimize_glb.mjs failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    for line in stdout.lines().rev() {
        if line.trim_start().starts_with('{') {
            if let Ok(v) = serde_json::from_str::<Value>(line) {
                let before = v.get("tris_before").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                let after = v.get("tris_after").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                return Ok((before, after));
            }
        }
    }
    Ok((0, 0))
}

// ---------------------------------------------------------------------------
// Native GLB -> Basis UASTC KTX2 Transcoder (using `ktx create`)
// ---------------------------------------------------------------------------

fn read_glb_chunks(path: &Path) -> Result<(Value, Vec<u8>)> {
    let data = std::fs::read(path).with_context(|| format!("reading GLB {:?}", path))?;
    if data.len() < 20 || &data[0..4] != b"glTF" {
        bail!("{:?} is not a binary glTF (.glb)", path);
    }
    let json_len = u32::from_le_bytes(data[12..16].try_into()?) as usize;
    let doc: Value = serde_json::from_slice(&data[20..20 + json_len])?;
    let bin_off = 20 + json_len;
    let bin = if bin_off + 8 <= data.len() {
        let bin_len = u32::from_le_bytes(data[bin_off..bin_off + 4].try_into()?) as usize;
        data[bin_off + 8..(bin_off + 8 + bin_len).min(data.len())].to_vec()
    } else {
        Vec::new()
    };
    Ok((doc, bin))
}

fn write_glb_chunks(path: &Path, doc: &Value, bin: &[u8]) -> Result<()> {
    let mut json_bytes = serde_json::to_vec(doc)?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let mut bin_padded = bin.to_vec();
    while !bin_padded.len().is_multiple_of(4) {
        bin_padded.push(0);
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin_padded.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // glTF
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // JSON
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // BIN
    out.extend_from_slice(&bin_padded);
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(path, &out)?;
    Ok(())
}

fn collect_srgb_image_indices(doc: &Value) -> BTreeSet<usize> {
    let mut srgb = BTreeSet::new();
    let textures = doc.get("textures").and_then(|v| v.as_array());
    let tex_img = |ti: usize| -> Option<usize> {
        let t = textures?.get(ti)?;
        t.pointer("/extensions/KHR_texture_basisu/source")
            .or_else(|| t.pointer("/extensions/EXT_texture_webp/source"))
            .or_else(|| t.get("source"))
            .and_then(|v| v.as_u64())
            .map(|u| u as usize)
    };
    if let Some(mats) = doc.get("materials").and_then(|v| v.as_array()) {
        for m in mats {
            for ptr in [
                "/pbrMetallicRoughness/baseColorTexture/index",
                "/emissiveTexture/index",
            ] {
                if let Some(ti) = m.pointer(ptr).and_then(|v| v.as_u64()) {
                    if let Some(img) = tex_img(ti as usize) {
                        srgb.insert(img);
                    }
                }
            }
        }
    }
    srgb
}

fn transcode_glb_to_ktx2(ktx_bin: &Path, input: &Path, output: &Path) -> Result<usize> {
    let (mut doc, bin) = read_glb_chunks(input)?;
    let srgb_imgs = collect_srgb_image_indices(&doc);

    let img_count = doc
        .get("images")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    if img_count == 0 {
        std::fs::copy(input, output)?;
        return Ok(0);
    }

    let tmp_dir = std::env::temp_dir().join(format!(
        "bd_ktx2_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&tmp_dir)?;

    // Track which bufferViews were consumed by images so we can rebuild a clean compact BIN chunk
    let mut img_bv_to_img: BTreeMap<usize, usize> = BTreeMap::new();
    let mut encoded_ktx2: BTreeMap<usize, Vec<u8>> = BTreeMap::new();

    if let Some(images) = doc.get("images").and_then(|v| v.as_array()) {
        let bvs = doc.get("bufferViews").and_then(|v| v.as_array());
        for (idx, img) in images.iter().enumerate() {
            let mime = img.get("mimeType").and_then(|v| v.as_str()).unwrap_or("");
            if mime == "image/ktx2" {
                continue;
            }
            let Some(bv_idx) = img
                .get("bufferView")
                .and_then(|v| v.as_u64())
                .map(|u| u as usize)
            else {
                continue;
            };
            let Some(bv) = bvs.and_then(|a| a.get(bv_idx)) else {
                continue;
            };
            let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let len = bv.get("byteLength").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            if off + len > bin.len() || len == 0 {
                continue;
            }
            let raw_bytes = &bin[off..off + len];
            let decoded = image::load_from_memory(raw_bytes)
                .with_context(|| format!("decoding image[{idx}] ({mime})"))?
                .to_rgba8();
            let png_path = tmp_dir.join(format!("img_{idx}.png"));
            let ktx_path = tmp_dir.join(format!("img_{idx}.ktx2"));
            decoded.save(&png_path)?;

            let format = if srgb_imgs.contains(&idx) {
                "R8G8B8A8_SRGB"
            } else {
                "R8G8B8A8_UNORM"
            };
            let status = Command::new(ktx_bin)
                .args([
                    "create",
                    "--format",
                    format,
                    "--encode",
                    "uastc",
                    "--uastc-quality",
                    "2",
                    "--uastc-rdo",
                    "--uastc-rdo-l",
                    "1",
                    "--zstd",
                    "18",
                    "--generate-mipmap",
                ])
                .arg(&png_path)
                .arg(&ktx_path)
                .output()
                .with_context(|| format!("running ktx create on image[{idx}]"))?;
            if !status.status.success() {
                let _ = std::fs::remove_dir_all(&tmp_dir);
                bail!(
                    "ktx create failed for image[{idx}]: {}",
                    String::from_utf8_lossy(&status.stderr)
                );
            }
            encoded_ktx2.insert(idx, std::fs::read(&ktx_path)?);
            img_bv_to_img.insert(bv_idx, idx);
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);

    if encoded_ktx2.is_empty() {
        std::fs::copy(input, output)?;
        return Ok(0);
    }

    // Rebuild a compact BIN buffer replacing only image bufferViews (preserving all mesh/anim/meshopt offsets!)
    let mut new_bin = Vec::new();
    if let Some(bvs) = doc.get_mut("bufferViews").and_then(|v| v.as_array_mut()) {
        for (bv_idx, bv) in bvs.iter_mut().enumerate() {
            while new_bin.len() % 4 != 0 {
                new_bin.push(0);
            }
            let new_off = new_bin.len();
            if let Some(&img_idx) = img_bv_to_img.get(&bv_idx) {
                let bytes = &encoded_ktx2[&img_idx];
                new_bin.extend_from_slice(bytes);
                bv["byteOffset"] = json!(new_off);
                bv["byteLength"] = json!(bytes.len());
            } else {
                let old_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let old_len = bv.get("byteLength").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                if old_off + old_len <= bin.len() {
                    new_bin.extend_from_slice(&bin[old_off..old_off + old_len]);
                    bv["byteOffset"] = json!(new_off);
                }
            }
        }
    }
    while new_bin.len() % 4 != 0 {
        new_bin.push(0);
    }
    if let Some(bufs) = doc.get_mut("buffers").and_then(|v| v.as_array_mut()) {
        if let Some(b0) = bufs.first_mut() {
            b0["byteLength"] = json!(new_bin.len());
        }
    }
    if let Some(images) = doc.get_mut("images").and_then(|v| v.as_array_mut()) {
        for &idx in encoded_ktx2.keys() {
            if let Some(im) = images.get_mut(idx) {
                im["mimeType"] = json!("image/ktx2");
            }
        }
    }
    if let Some(textures) = doc.get_mut("textures").and_then(|v| v.as_array_mut()) {
        for tex in textures.iter_mut() {
            let src = tex
                .pointer("/extensions/EXT_texture_webp/source")
                .or_else(|| tex.get("source"))
                .and_then(|v| v.as_u64())
                .map(|u| u as usize);
            if let Some(img_idx) = src {
                if encoded_ktx2.contains_key(&img_idx) {
                    if let Some(obj) = tex.as_object_mut() {
                        obj.remove("source");
                        let ext = obj.entry("extensions").or_insert_with(|| json!({}));
                        if let Some(ext_obj) = ext.as_object_mut() {
                            ext_obj.remove("EXT_texture_webp");
                            ext_obj.insert(
                                "KHR_texture_basisu".to_string(),
                                json!({ "source": img_idx }),
                            );
                        }
                    }
                }
            }
        }
    }

    for arr_key in ["extensionsUsed", "extensionsRequired"] {
        let arr = doc
            .as_object_mut()
            .unwrap()
            .entry(arr_key)
            .or_insert_with(|| json!([]));
        if let Some(list) = arr.as_array_mut() {
            list.retain(|v| v.as_str() != Some("EXT_texture_webp"));
            if !list
                .iter()
                .any(|v| v.as_str() == Some("KHR_texture_basisu"))
            {
                list.push(json!("KHR_texture_basisu"));
            }
        }
    }

    write_glb_chunks(output, &doc, &new_bin)?;
    Ok(encoded_ktx2.len())
}

// ---------------------------------------------------------------------------
// Top-Level `publish_asset` Orchestrator
// ---------------------------------------------------------------------------

fn count_glb_tris_meshes(path: &Path) -> (Option<usize>, Option<usize>) {
    match load_glb_meshes(path, 1000.0) {
        Ok(ms) => {
            let tris = ms.iter().map(|m| m.tris.len()).sum();
            (Some(tris), Some(ms.len()))
        }
        Err(_) => (None, None),
    }
}

fn integration_snippet(
    target: PublishTarget,
    stem: &str,
    used_meshopt: bool,
    used_ktx2: bool,
) -> Option<String> {
    match target {
        PublishTarget::Threejs | PublishTarget::Game | PublishTarget::All => {
            let mut s = String::from(
                "import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';\n",
            );
            if used_meshopt {
                s.push_str("import { MeshoptDecoder } from 'meshoptimizer';\n");
            }
            if used_ktx2 {
                s.push_str("import { KTX2Loader } from 'three/examples/jsm/loaders/KTX2Loader.js';\n");
            }
            s.push_str("const loader = new GLTFLoader();\n");
            if used_meshopt {
                s.push_str("loader.setMeshoptDecoder(MeshoptDecoder);\n");
            }
            if used_ktx2 {
                s.push_str("loader.setKTX2Loader(new KTX2Loader().setTranscoderPath('/basis/').detectSupport(renderer));\n");
            }
            let runtime = if used_ktx2 {
                format!("{stem}_ktx2.glb")
            } else if used_meshopt {
                format!("{stem}_runtime.glb")
            } else {
                format!("{stem}_lod0.glb")
            };
            s.push_str(&format!("const gltf = await loader.loadAsync('./{runtime}');\n"));
            Some(s)
        }
        PublishTarget::Godot => Some(format!(
            "Drop `{stem}_lod0.glb` (+ `_lod1.glb` / `_lod2.glb`) into `res://assets/{stem}/` — Godot 4 auto-imports glTF 2.0 PBR materials, animations, and pivots."
        )),
        PublishTarget::Unreal => Some(format!(
            "Import `{stem}_lod0.glb` via Unreal 5 glTF Importer (Interchange); assign `{stem}_lod1.glb` and `{stem}_lod2.glb` as LOD1/LOD2 or enable Nanite for static shells."
        )),
        PublishTarget::Print => Some(format!(
            "Open `{stem}.3mf` in PrusaSlicer / Bambu Studio / OrcaSlicer for multi-part colored millimeter printing (Z-up, grounded at Z=0), or `{stem}.stl` for single-body slicing."
        )),
    }
}

pub fn publish_asset(
    spec_path: &Path,
    spec: &BlueprintSpec,
    glb_path: &Path,
    opts: &PublishOptions,
) -> Result<PublishReport> {
    let solved = solve_blueprint_tree(spec_path)?;
    let (input_bytes, _) = sha256_file(glb_path)?;
    let mut notes = Vec::new();
    let mut tools_used = BTreeMap::new();
    let mut artifacts = Vec::new();

    // --- Stage 1: Mandatory Quality Gates ---
    let geo = verify_geometry(glb_path, &solved, &[], None, 36)?;
    let tex = if opts.target.includes_game() {
        Some(verify_textures(
            glb_path,
            &solved,
            &spec.meta.budget,
            &spec.material_rules,
        )?)
    } else {
        None
    };
    let in_val_err = run_gltf_validator(glb_path)?;
    if in_val_err.is_some() {
        tools_used.insert("gltf_validator".to_string(), "installed".to_string());
    }

    let watertight_all = geo.non_watertight_meshes.is_empty();
    let gates = GateSummary {
        constraints_passed: solved.passed,
        geo_passed: geo.passed,
        geo_p0: geo.p0_count,
        geo_p1: geo.p1_count,
        watertight_all,
        tex_passed: tex.as_ref().map(|t| t.passed),
        tex_p0: tex.as_ref().map(|t| t.p0_count),
        tex_p1: tex.as_ref().map(|t| t.p1_count),
        input_gltf_validator_errors: in_val_err,
        skipped: opts.skip_gates,
    };

    if !opts.skip_gates {
        if !gates.constraints_passed {
            bail!("publish blocked: blueprint constraints failed (use --skip-gates to bypass)");
        }
        if !gates.geo_passed || (opts.strict && gates.geo_p1 > 0) {
            bail!(
                "publish blocked: verify-geo failed (P0={}, P1={})",
                gates.geo_p0,
                gates.geo_p1
            );
        }
        if opts.target.includes_print() && !watertight_all {
            bail!(
                "publish blocked for print target: {} non-watertight mesh(es): {:?}",
                geo.non_watertight_meshes.len(),
                geo.non_watertight_meshes
            );
        }
        if let Some(t) = &tex {
            if !t.passed || (opts.strict && t.p1_count > 0) {
                bail!(
                    "publish blocked: verify-tex failed (P0={}, P1={})",
                    t.p0_count,
                    t.p1_count
                );
            }
        }
        if let Some(errs) = in_val_err {
            if errs > 0 {
                bail!("publish blocked: input GLB has {errs} gltf_validator error(s)");
            }
        }
    }

    std::fs::create_dir_all(&opts.out_dir)
        .with_context(|| format!("creating publish output dir {:?}", opts.out_dir))?;

    let stem = solved
        .name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect::<String>()
        .to_ascii_lowercase();

    let mut used_meshopt = false;
    let mut used_ktx2 = false;
    let mut all_valid = true;

    let savings_pct = |bytes: u64| -> Option<f64> {
        if input_bytes == 0 {
            None
        } else {
            Some(((1.0 - (bytes as f64 / input_bytes as f64)) * 1000.0).round() / 10.0)
        }
    };

    // --- Stage 2A: Real-Time Game Packaging ---
    if opts.target.includes_game() {
        let game_dir = if opts.target == PublishTarget::All {
            opts.out_dir.join("game")
        } else {
            opts.out_dir.clone()
        };
        std::fs::create_dir_all(&game_dir)?;

        // 1. Validated Master LOD0 (uncompressed source preserved verbatim)
        let lod0_path = game_dir.join(format!("{stem}_lod0.glb"));
        std::fs::copy(glb_path, &lod0_path)?;
        let (b0, h0) = sha256_file(&lod0_path)?;
        let (t0, m0) = count_glb_tris_meshes(&lod0_path);
        let v0 = run_gltf_validator(&lod0_path)?;
        if v0.unwrap_or(0) > 0 {
            all_valid = false;
        }
        artifacts.push(PublishedArtifact {
            role: "lod0_master".to_string(),
            format: "glb".to_string(),
            path: lod0_path.display().to_string(),
            bytes: b0,
            savings_vs_input_pct: Some(0.0),
            triangles: t0,
            meshes: m0,
            validator_errors: v0,
            sha256: h0,
        });

        // 2. Runtime Meshopt + LOD1/LOD2 via bundled gltf-transform/meshoptimizer
        let opt_script = find_optimizer_script();
        let has_node = find_in_path("node").is_some();
        if let (Some(script), true) = (&opt_script, has_node) {
            tools_used.insert("gltf_transform".to_string(), script.display().to_string());

            // Runtime LOD0 with Meshopt quantization/compression
            if opts.meshopt {
                let runtime_path = game_dir.join(format!("{stem}_runtime.glb"));
                let (_, tris_after) =
                    run_optimize_glb(script, glb_path, &runtime_path, None, true)?;
                let (br, hr) = sha256_file(&runtime_path)?;
                let vr = run_gltf_validator(&runtime_path)?;
                if vr.unwrap_or(0) > 0 {
                    all_valid = false;
                }
                used_meshopt = true;
                artifacts.push(PublishedArtifact {
                    role: "lod0_meshopt".to_string(),
                    format: "glb".to_string(),
                    path: runtime_path.display().to_string(),
                    bytes: br,
                    savings_vs_input_pct: savings_pct(br),
                    triangles: Some(tris_after),
                    meshes: m0,
                    validator_errors: vr,
                    sha256: hr,
                });
            }

            // Generate decimated LOD1 / LOD2 chain
            for (idx, &ratio) in opts.lod_ratios.iter().enumerate() {
                if ratio >= 0.99 || ratio <= 0.02 {
                    continue;
                }
                let lod_num = if idx == 0 { 1 } else { idx };
                let lod_path = game_dir.join(format!("{stem}_lod{lod_num}.glb"));
                let (_, tris_after) =
                    run_optimize_glb(script, glb_path, &lod_path, Some(ratio), opts.meshopt)?;
                let (bl, hl) = sha256_file(&lod_path)?;
                let vl = run_gltf_validator(&lod_path)?;
                if vl.unwrap_or(0) > 0 {
                    all_valid = false;
                }
                artifacts.push(PublishedArtifact {
                    role: format!("lod{lod_num}"),
                    format: "glb".to_string(),
                    path: lod_path.display().to_string(),
                    bytes: bl,
                    savings_vs_input_pct: savings_pct(bl),
                    triangles: Some(tris_after),
                    meshes: m0,
                    validator_errors: vl,
                    sha256: hl,
                });
            }
        } else {
            notes.push(
                "gltf-transform optimizer unavailable; emitted validated LOD0 GLB only".to_string(),
            );
        }

        // 3. Optional GPU-compressed Basis UASTC KTX2 pass
        if opts.ktx2 {
            if let Some(ktx_bin) = find_ktx_binary() {
                tools_used.insert("ktx".to_string(), ktx_bin.display().to_string());
                let ktx_tmp = game_dir.join(format!("{stem}_ktx2_raw.glb"));
                let ktx_out = game_dir.join(format!("{stem}_ktx2.glb"));
                let encoded = transcode_glb_to_ktx2(&ktx_bin, glb_path, &ktx_tmp)?;
                if encoded > 0 {
                    // Apply Meshopt on top of KTX2 if requested & optimizer available
                    if opts.meshopt {
                        if let (Some(script), true) = (&opt_script, has_node) {
                            run_optimize_glb(script, &ktx_tmp, &ktx_out, None, true)?;
                            let _ = std::fs::remove_file(&ktx_tmp);
                        } else {
                            std::fs::rename(&ktx_tmp, &ktx_out)?;
                        }
                    } else {
                        std::fs::rename(&ktx_tmp, &ktx_out)?;
                    }
                    let (bk, hk) = sha256_file(&ktx_out)?;
                    let vk = run_gltf_validator(&ktx_out)?;
                    if vk.unwrap_or(0) > 0 {
                        all_valid = false;
                    }
                    used_ktx2 = true;
                    artifacts.push(PublishedArtifact {
                        role: "lod0_ktx2".to_string(),
                        format: "glb".to_string(),
                        path: ktx_out.display().to_string(),
                        bytes: bk,
                        savings_vs_input_pct: savings_pct(bk),
                        triangles: t0,
                        meshes: m0,
                        validator_errors: vk,
                        sha256: hk,
                    });
                    notes.push(format!(
                        "Transcoded {encoded} texture(s) to Basis UASTC KTX2 (Zstd-18 + mipmaps)"
                    ));
                } else {
                    let _ = std::fs::remove_file(&ktx_tmp);
                    notes.push("No raster textures found to transcode to KTX2".to_string());
                }
            } else {
                notes.push(
                    "--ktx2 requested but `ktx` CLI not found on PATH / $KTX / .cache/ktx/bin/ktx"
                        .to_string(),
                );
            }
        }
    }

    // --- Stage 2B: Watertight 3D-Print / CAD Manufacturing Package ---
    if opts.target.includes_print() {
        let print_dir = if opts.target == PublishTarget::All {
            opts.out_dir.join("print")
        } else {
            opts.out_dir.clone()
        };
        std::fs::create_dir_all(&print_dir)?;

        let meshes_mm = load_glb_meshes(glb_path, 1000.0)?;
        let stl_path = print_dir.join(format!("{stem}.stl"));
        let stl_tris = export_binary_stl_mm(&meshes_mm, &solved.name, &stl_path)?;
        let (bs, hs) = sha256_file(&stl_path)?;
        artifacts.push(PublishedArtifact {
            role: "print_stl".to_string(),
            format: "stl".to_string(),
            path: stl_path.display().to_string(),
            bytes: bs,
            savings_vs_input_pct: None,
            triangles: Some(stl_tris),
            meshes: Some(meshes_mm.len()),
            validator_errors: None,
            sha256: hs,
        });

        let threemf_path = print_dir.join(format!("{stem}.3mf"));
        let mf_tris = export_3mf_mm(&meshes_mm, &solved, &threemf_path)?;
        let (bm, hm) = sha256_file(&threemf_path)?;
        artifacts.push(PublishedArtifact {
            role: "print_3mf".to_string(),
            format: "3mf".to_string(),
            path: threemf_path.display().to_string(),
            bytes: bm,
            savings_vs_input_pct: None,
            triangles: Some(mf_tris),
            meshes: Some(meshes_mm.len()),
            validator_errors: None,
            sha256: hm,
        });

        // Optional faceted CAD .step via `sculta` if a source `.sculta` exists
        let sculta_src = opts.sculta_source.clone().or_else(|| {
            let dir = spec_path.parent()?;
            let entries = std::fs::read_dir(dir).ok()?;
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("sculta") {
                    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if !name.contains("solved_params") {
                        return Some(p);
                    }
                }
            }
            None
        });
        if let (Some(src), Some(sculta_bin)) = (sculta_src, find_in_path("sculta")) {
            let step_path = print_dir.join(format!("{stem}.step"));
            let out = Command::new(&sculta_bin)
                .args(["eval", "--scene", "--unit", "mm", "--out"])
                .arg(&step_path)
                .arg(&src)
                .output();
            match out {
                Ok(res) if res.status.success() && step_path.is_file() => {
                    tools_used.insert("sculta".to_string(), sculta_bin.display().to_string());
                    let (bp, hp) = sha256_file(&step_path)?;
                    artifacts.push(PublishedArtifact {
                        role: "cad_step".to_string(),
                        format: "step".to_string(),
                        path: step_path.display().to_string(),
                        bytes: bp,
                        savings_vs_input_pct: None,
                        triangles: None,
                        meshes: None,
                        validator_errors: None,
                        sha256: hp,
                    });
                }
                _ => {
                    notes.push(format!("Skipped optional .step export from {:?}", src));
                }
            }
        }
    }

    let report = PublishReport {
        bluedraft_version: env!("CARGO_PKG_VERSION").to_string(),
        blueprint_name: solved.name.clone(),
        spec_hash: solved.spec_hash.clone(),
        target: opts.target,
        input_glb: glb_path.display().to_string(),
        input_bytes,
        out_dir: opts.out_dir.display().to_string(),
        passed: all_valid,
        gates,
        tools_used,
        artifacts,
        notes,
        integration_snippet: integration_snippet(opts.target, &stem, used_meshopt, used_ktx2),
    };

    let manifest_path = opts.out_dir.join("publish_manifest.json");
    std::fs::write(&manifest_path, serde_json::to_string_pretty(&report)?)?;

    Ok(report)
}
