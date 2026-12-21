//! Single-call verification loop (`bluedraft check` / `bluedraft check-all`).
//! Runs native build, aggregates verify-geo / DFM / verify-mech / verify-tex defects with
//! patch-ready suggestions, auto-discovers ortho references in `refs/` to run parallel
//! silhouette diffs, and optionally stitches one composite diagnostic sheet (Jolteon 4-view
//! + all Red/Blue silhouette overlays) in a single turn.

use anyhow::{Context, Result};
use bluedraft_core::build::{BuildOptions, BuildReport, StageResult};
use bluedraft_core::dfm::DfmReport;
use bluedraft_core::diff::{diff_against_prepared, prepare_reference};
use bluedraft_core::mesh::OrthoView;
use bluedraft_core::schema::parse_blueprint_toml;
use bluedraft_core::solve::SolvedBlueprint;
use bluedraft_core::verify_geo::GeoVerifyReport;
use bluedraft_core::verify_mech::MechVerifyReport;
use bluedraft_core::verify_tex::TexVerifyReport;
use image::{imageops, Rgb, RgbImage};
use serde::Serialize;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

pub struct CheckOptions {
    pub skip_bake: bool,
    pub skip_dfm: bool,
    pub force: bool,
    pub strict: bool,
    pub strict_dfm: bool,
    pub sweep_steps: usize,
    pub iou_min: f64,
    pub sheet: Option<PathBuf>,
    pub no_diffs: bool,
    pub no_render: bool,
    pub no_stage: bool,
    pub sync_proxies: bool,
    pub produce: bool,
    pub plan: Option<PathBuf>,
    pub diff_size: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProduceSummary {
    pub passed: bool,
    pub elapsed_ms: u64,
    pub blockers: Vec<String>,
    pub warnings: Vec<String>,
    pub captures: Vec<String>,
    pub clips: usize,
    pub validation_errors: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mounted_backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mounted_meshes: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DefectItem {
    pub severity: String,
    pub gate: String,
    pub category: String,
    pub target: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GeoSummary {
    pub passed: bool,
    pub p0: usize,
    pub p1: usize,
    pub watertight: String,
    pub total_tris: usize,
    pub zfight_area: f64,
    pub defects: Vec<DefectItem>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DfmSummary {
    pub passed: bool,
    pub p0: usize,
    pub p1: usize,
    pub process: String,
    pub defects: Vec<DefectItem>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MechSummary {
    pub passed: bool,
    pub total_mass_g: f64,
    pub worst_margin_mm: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct TexSummary {
    pub passed: bool,
    pub p0: usize,
    pub p1: usize,
    pub vram_mb: f64,
    pub td_ratio: Option<f64>,
    pub defects: Vec<DefectItem>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DiffSummary {
    pub view: String,
    pub reference: String,
    pub iou: f64,
    pub edge_f1_4px: f64,
    pub chamfer_px: f64,
    pub chamfer_units: Option<f64>,
    pub passed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub topology_unmatched_gaps: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlay: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub worst_cluster: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CheckReport {
    pub schema: String,
    pub spec: String,
    pub passed: bool,
    pub elapsed_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub build_error: Option<String>,
    pub stages: Vec<StageResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub geo: Option<GeoSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dfm: Option<DfmSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mech: Option<MechSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tex: Option<TexSummary>,
    pub diffs: Vec<DiffSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheet: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub synced_proxies: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub produce: Option<ProduceSummary>,
    pub next_fixes: Vec<String>,
}

fn rel_display(base: &Path, target: &Path) -> String {
    target
        .strip_prefix(base)
        .unwrap_or(target)
        .to_string_lossy()
        .into_owned()
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn read_json_if_fresh<T: serde::de::DeserializeOwned>(
    path: &Path,
    allow_cached: bool,
    since: std::time::SystemTime,
) -> Option<T> {
    if !allow_cached {
        let mtime = fs::metadata(path).ok()?.modified().ok()?;
        let floor = since.checked_sub(std::time::Duration::from_secs(1)).unwrap_or(since);
        if mtime < floor {
            return None;
        }
    }
    read_json(path)
}

pub(crate) fn should_emit_live_stage_dir(work_dir: &Path, disabled: bool) -> bool {
    if disabled || std::env::var("BLUEDRAFT_NO_STAGE").is_ok() {
        return false;
    }
    if work_dir.join("live_stage.json").is_file() {
        return true;
    }
    let s = work_dir.to_string_lossy();
    let is_temp = s.starts_with("/tmp/")
        || s.starts_with("/private/tmp/")
        || s.starts_with("/var/folders/")
        || s.starts_with("/private/var/folders/");
    !is_temp
}

fn should_emit_live_stage(work_dir: &Path, opts: &CheckOptions) -> bool {
    should_emit_live_stage_dir(work_dir, opts.no_stage)
}

pub(crate) fn existing_run_id(work_dir: &Path) -> Option<String> {
    let raw = fs::read_to_string(work_dir.join("live_stage.json")).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    val.get("runId")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .filter(|s| !s.is_empty())
}

pub(crate) fn emit_live_stage(
    work_dir: &Path,
    stage: u8,
    phase: &str,
    status: &str,
    message: &str,
    run_id: Option<&str>,
    project_name: Option<&str>,
    checkpoint: Option<&Path>,
    role: Option<&str>,
) {
    emit_live_stage_with_error(
        work_dir,
        stage,
        phase,
        status,
        message,
        run_id,
        project_name,
        checkpoint,
        role,
        None,
        None,
    );
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_live_stage_with_error(
    work_dir: &Path,
    stage: u8,
    phase: &str,
    status: &str,
    message: &str,
    run_id: Option<&str>,
    project_name: Option<&str>,
    checkpoint: Option<&Path>,
    role: Option<&str>,
    error_part: Option<&str>,
    suggestion: Option<&str>,
) {
    let bin = std::env::var("BLUEDRAFT_COMPANION_BIN")
        .unwrap_or_else(|_| "bluedraft-companion".into());
    let mut cmd = Command::new(bin);
    cmd.args([
        "stage",
        &work_dir.to_string_lossy(),
        "--stage",
        &stage.to_string(),
        "--phase",
        phase,
        "--status",
        status,
        "--message",
        message,
    ]);
    if let Some(r) = run_id {
        cmd.args(["--run", r, "--if-current"]);
    }
    if let Some(n) = project_name {
        cmd.args(["--name", n]);
    }
    if let Some(cp) = checkpoint.filter(|p| p.is_file()) {
        cmd.args(["--checkpoint", &cp.to_string_lossy()]);
        if let Some(rl) = role {
            cmd.args(["--role", rl]);
        }
    }
    if let Some(ep) = error_part.filter(|s| !s.trim().is_empty()) {
        cmd.args(["--error-part", ep.trim()]);
    }
    if let Some(sg) = suggestion.filter(|s| !s.trim().is_empty()) {
        let short_sg: String = sg.trim().chars().take(240).collect();
        cmd.args(["--suggestion", &short_sg]);
    }
    let _ = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// Auto-discover canonical orthographic reference images in `<dir>/refs/`.
/// Matches `ref_front.*`, `ref_back.*`, `ref_side.*` / `ref_right.*`, `ref_left.*`, `ref_top.*`.
pub fn discover_ortho_refs(dir: &Path) -> Vec<(String, OrthoView, PathBuf)> {
    let refs_dir = dir.join("refs");
    let Ok(entries) = fs::read_dir(&refs_dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg" | "webp"))
                    .unwrap_or(false)
        })
        .collect();
    files.sort();

    let candidates: &[(&str, OrthoView, &[&str])] = &[
        ("front", OrthoView::Front, &["ref_front", "front"]),
        ("back", OrthoView::Back, &["ref_back", "back"]),
        ("side", OrthoView::Right, &["ref_side", "ref_right", "side", "right"]),
        ("left", OrthoView::Left, &["ref_left", "left"]),
        ("top", OrthoView::Top, &["ref_top", "top", "plan"]),
    ];

    let mut found = Vec::new();
    for &(label, view, prefixes) in candidates {
        let hit = files.iter().find(|p| {
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            prefixes.iter().any(|pref| {
                stem == *pref
                    || stem == format!("{pref}_ortho")
                    || stem.starts_with(&format!("{pref}_"))
            }) && !stem.contains("concept")
                && !stem.contains("hero")
                && !stem.contains("open")
                && !stem.contains("detail")
        });
        if let Some(path) = hit {
            found.push((label.to_string(), view, path.clone()));
        }
    }
    found
}

fn stitch_check_sheet(
    out_path: &Path,
    four_view_png: Option<&Path>,
    diff_pngs: &[(String, PathBuf)],
) -> Result<bool> {
    let mut panels: Vec<RgbImage> = Vec::new();
    if let Some(p) = four_view_png {
        if let Ok(im) = image::open(p) {
            panels.push(im.to_rgb8());
        }
    }
    let mut diff_imgs: Vec<RgbImage> = Vec::new();
    for (_, p) in diff_pngs {
        if let Ok(im) = image::open(p) {
            diff_imgs.push(im.to_rgb8());
        }
    }
    if panels.is_empty() && diff_imgs.is_empty() {
        return Ok(false);
    }

    let bg = Rgb([26u8, 28u8, 32u8]);
    let pad: u32 = 16;

    // Layout:
    // - If we have both a 4-view render (1024x1024) and diff panels:
    //   Left column: 1024x1024 4-view render
    //   Right grid: 512x512 tiles (2x2 for up to 4 diffs, or 1x2 for 1..2 diffs)
    // - If only diffs (no jolteon): 512x512 horizontal/2-row grid.
    // - If only 4-view render (no diffs): copy/save 1024x1024 directly.
    let canvas = if let Some(main_im) = panels.first() {
        let main_sz: u32 = 1024;
        let main_r = if main_im.width() == main_sz && main_im.height() == main_sz {
            main_im.clone()
        } else {
            imageops::resize(main_im, main_sz, main_sz, imageops::FilterType::Lanczos3)
        };
        if diff_imgs.is_empty() {
            main_r
        } else {
            let tile: u32 = 504;
            let cols: u32 = if diff_imgs.len() <= 2 { 1 } else { 2 };
            let rows: u32 = (diff_imgs.len() as u32).div_ceil(cols).max(2);
            let right_w = cols * tile + (cols + 1) * pad;
            let total_w = main_sz + pad + right_w;
            let total_h = (rows * tile + (rows + 1) * pad).max(main_sz + 2 * pad);
            let mut out = RgbImage::from_pixel(total_w, total_h, bg);
            imageops::overlay(&mut out, &main_r, pad as i64, ((total_h - main_sz) / 2) as i64);
            for (idx, d) in diff_imgs.iter().enumerate() {
                let c = (idx as u32) % cols;
                let r = (idx as u32) / cols;
                let resized = imageops::resize(d, tile, tile, imageops::FilterType::Lanczos3);
                let x = main_sz + pad + pad + c * (tile + pad);
                let y = pad + r * (tile + pad);
                imageops::overlay(&mut out, &resized, x as i64, y as i64);
            }
            out
        }
    } else {
        let tile: u32 = 512;
        let cols = (diff_imgs.len() as u32).min(2).max(1);
        let rows = (diff_imgs.len() as u32).div_ceil(cols);
        let total_w = cols * tile + (cols + 1) * pad;
        let total_h = rows * tile + (rows + 1) * pad;
        let mut out = RgbImage::from_pixel(total_w, total_h, bg);
        for (idx, d) in diff_imgs.iter().enumerate() {
            let c = (idx as u32) % cols;
            let r = (idx as u32) / cols;
            let resized = imageops::resize(d, tile, tile, imageops::FilterType::Lanczos3);
            let x = pad + c * (tile + pad);
            let y = pad + r * (tile + pad);
            imageops::overlay(&mut out, &resized, x as i64, y as i64);
        }
        out
    };

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    canvas
        .save(out_path)
        .with_context(|| format!("writing check sheet {:?}", out_path))?;
    Ok(true)
}

fn parse_drift_size(msg: &str) -> Option<[f64; 3]> {
    let tag = "compiled GLB size [";
    let start = msg.find(tag)? + tag.len();
    let end = msg[start..].find(']')? + start;
    let nums: Vec<f64> = msg[start..end]
        .split(',')
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .collect();
    if nums.len() == 3 && nums.iter().all(|v| v.is_finite() && *v > 0.0) {
        Some([nums[0], nums[1], nums[2]])
    } else {
        None
    }
}

/// Safely update literal numeric `size = [x, y, z]` fields in `.bp.toml` for parts that
/// reported `blueprint_drift` P1 defects. Never overwrites parametric expression strings
/// (e.g. `["W", "H", "D"]`) and skips extreme (>10x) scale-unit mismatches.
fn sync_literal_proxy_sizes(spec_path: &Path, geo: &GeoVerifyReport) -> Result<Vec<String>> {
    let mut updates: std::collections::BTreeMap<String, [f64; 3]> = std::collections::BTreeMap::new();
    for d in &geo.defects {
        if d.category != "blueprint_drift" {
            continue;
        }
        // Skip ~1000x unit mismatch defects
        if d.suggestion
            .as_deref()
            .is_some_and(|s| s.contains("1000x"))
        {
            continue;
        }
        if let Some(sz) = parse_drift_size(&d.message) {
            updates.insert(d.part.clone(), sz);
        }
    }
    if updates.is_empty() {
        return Ok(Vec::new());
    }
    let raw = fs::read_to_string(spec_path)?;
    let mut out_lines: Vec<String> = Vec::new();
    let mut in_parts = false;
    let mut cur_id: Option<String> = None;
    let mut synced: Vec<String> = Vec::new();

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("[[") || (trimmed.starts_with('[') && !trimmed.starts_with("[[")) {
            in_parts = trimmed == "[[parts]]";
            cur_id = None;
            out_lines.push(line.to_string());
            continue;
        }
        if in_parts {
            if let Some(rest) = trimmed.strip_prefix("id") {
                if let Some(rhs) = rest.trim_start().strip_prefix('=') {
                    let id_str = rhs.trim().trim_matches('"').trim_matches('\'').to_string();
                    cur_id = Some(id_str);
                }
            } else if let Some(ref pid) = cur_id {
                if let Some(new_sz) = updates.get(pid) {
                    if let Some(rest) = trimmed.strip_prefix("size") {
                        if let Some(rhs) = rest.trim_start().strip_prefix('=') {
                            let rhs_t = rhs.trim();
                            // Only overwrite pure numeric literal arrays (no quotes / expressions)
                            if rhs_t.starts_with('[')
                                && rhs_t.ends_with(']')
                                && !rhs_t.contains('"')
                                && !rhs_t.contains('\'')
                            {
                                let old_nums: Vec<f64> = rhs_t[1..rhs_t.len() - 1]
                                    .split(',')
                                    .filter_map(|s| s.trim().parse::<f64>().ok())
                                    .collect();
                                let ratio_ok = old_nums.len() == 3
                                    && old_nums.iter().zip(new_sz.iter()).all(|(o, n)| {
                                        *o > 1e-6 && (*n / *o) >= 0.1 && (*n / *o) <= 10.0
                                    });
                                if ratio_ok {
                                    let indent_len = line.len() - line.trim_start().len();
                                    let indent = &line[..indent_len];
                                    out_lines.push(format!(
                                        "{indent}size = [{:.2}, {:.2}, {:.2}]",
                                        new_sz[0], new_sz[1], new_sz[2]
                                    ));
                                    synced.push(format!(
                                        "{pid} -> [{:.2}, {:.2}, {:.2}]",
                                        new_sz[0], new_sz[1], new_sz[2]
                                    ));
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }
        out_lines.push(line.to_string());
    }

    if !synced.is_empty() {
        let mut content = out_lines.join("\n");
        if raw.ends_with('\n') {
            content.push('\n');
        }
        fs::write(spec_path, content)?;
    }
    Ok(synced)
}

fn run_companion_produce(
    work_dir: &Path,
    spec_abs: &Path,
    plan: Option<&Path>,
) -> ProduceSummary {
    let bin = std::env::var("BLUEDRAFT_COMPANION_BIN")
        .unwrap_or_else(|_| "bluedraft-companion".into());
    let mut cmd = Command::new(&bin);
    cmd.args([
        "produce",
        &spec_abs.to_string_lossy(),
        "--incremental",
        "--json",
    ])
    .current_dir(work_dir);
    let resolved_plan = plan
        .map(PathBuf::from)
        .or_else(|| {
            let def = work_dir.join("production.json");
            def.is_file().then_some(def)
        });
    if let Some(p) = resolved_plan {
        cmd.args(["--plan", &p.to_string_lossy()]);
    }
    let out = match cmd.output() {
        Ok(o) => o,
        Err(e) => {
            return ProduceSummary {
                passed: false,
                elapsed_ms: 0,
                blockers: vec![format!("Failed to execute {bin} produce: {e}")],
                warnings: Vec::new(),
                captures: Vec::new(),
                clips: 0,
                validation_errors: 0,
                mounted_backend: None,
                mounted_meshes: None,
            };
        }
    };
    let stdout = String::from_utf8_lossy(&out.stdout);
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&stdout) {
        let passed = v.get("passed").and_then(|x| x.as_bool()).unwrap_or(false)
            && out.status.success();
        let elapsed_ms = v.get("elapsedMs").and_then(|x| x.as_u64()).unwrap_or(0);
        let blockers = v
            .get("blockers")
            .and_then(|x| x.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|i| i.as_str().map(str::to_owned).or_else(|| Some(i.to_string())))
                    .collect()
            })
            .unwrap_or_default();
        let warnings = v
            .get("warnings")
            .and_then(|x| x.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|i| i.as_str().map(str::to_owned).or_else(|| Some(i.to_string())))
                    .collect()
            })
            .unwrap_or_default();
        let captures = v
            .get("captures")
            .and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|i| i.as_str().map(str::to_owned)).collect())
            .unwrap_or_default();
        let clips = v
            .get("clips")
            .and_then(|x| x.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        let validation_errors = v
            .get("validation")
            .and_then(|x| x.get("errors"))
            .and_then(|x| x.as_u64())
            .unwrap_or(0) as usize;
        let mounted_backend = v
            .get("mounted")
            .and_then(|x| x.get("backend"))
            .and_then(|x| x.as_str())
            .map(str::to_owned);
        let mounted_meshes = v
            .get("mounted")
            .and_then(|x| x.get("meshes"))
            .and_then(|x| x.as_u64())
            .map(|n| n as usize);
        ProduceSummary {
            passed,
            elapsed_ms,
            blockers,
            warnings,
            captures,
            clips,
            validation_errors,
            mounted_backend,
            mounted_meshes,
        }
    } else {
        let err_tail = String::from_utf8_lossy(&out.stderr);
        ProduceSummary {
            passed: false,
            elapsed_ms: 0,
            blockers: vec![format!(
                "bluedraft-companion produce failed (exit {:?}): {}",
                out.status.code(),
                err_tail.lines().next().unwrap_or(stdout.trim())
            )],
            warnings: Vec::new(),
            captures: Vec::new(),
            clips: 0,
            validation_errors: 0,
            mounted_backend: None,
            mounted_meshes: None,
        }
    }
}

pub fn run_check(spec_path: &Path, opts: &CheckOptions) -> Result<CheckReport> {
    let t_start = Instant::now();
    let spec_abs = fs::canonicalize(spec_path).unwrap_or_else(|_| spec_path.to_path_buf());
    let work_dir = spec_abs
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    // Pre-parse blueprint TOML with actionable schema hints so syntax mistakes fail fast & clearly.
    let raw_toml = fs::read_to_string(&spec_abs)
        .with_context(|| format!("reading blueprint {:?}", spec_abs))?;
    let spec = match parse_blueprint_toml(&raw_toml) {
        Ok(s) => s,
        Err(err) => {
            if should_emit_live_stage(&work_dir, opts) && work_dir.join("live_stage.json").is_file() {
                let run_ref = existing_run_id(&work_dir);
                let first: String = format!("{err:#}")
                    .lines()
                    .next()
                    .unwrap_or("Blueprint TOML parse failed")
                    .chars()
                    .take(220)
                    .collect();
                emit_live_stage_with_error(
                    &work_dir,
                    2,
                    "blueprint",
                    "error",
                    &first,
                    run_ref.as_deref(),
                    None,
                    None,
                    None,
                    Some("blueprint"),
                    None,
                );
            }
            let pre = bluedraft_core::build::preflight(&spec_abs, &BuildOptions::default());
            let mut details = Vec::new();
            for iss in pre.diagnostics.iter().filter(|i| i.severity == "error") {
                let loc = iss.line.map(|l| format!(":{l}")).unwrap_or_default();
                details.push(format!("  [{}] {}{} — {}", iss.code, iss.path.display(), loc, iss.message));
            }
            if details.len() > 1 {
                anyhow::bail!(
                    "parsing blueprint {:?} ({} preflight schema error(s) found in one pass):\n{}",
                    spec_abs,
                    details.len(),
                    details.join("\n")
                );
            }
            return Err(err).with_context(|| format!("parsing blueprint {:?}", spec_abs));
        }
    };
    let out_stem = spec
        .build
        .as_ref()
        .and_then(|b| b.output_stem.clone())
        .unwrap_or_else(|| {
            spec_abs
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("asset")
                .trim_end_matches(".bp")
                .to_string()
        });

    let build_opts = BuildOptions {
        force: opts.force,
        dry_run: false,
        strict: opts.strict,
        strict_dfm: opts.strict_dfm,
        sweep_steps: opts.sweep_steps,
        skip_bake: opts.skip_bake,
        skip_dfm: opts.skip_dfm,
        native_only: true,
        dfm_process: None,
        dfm_heatmap: false,
        max_depth: None,
        emit_proxies: true,
        sync_bounds: opts.sync_proxies,
        ..BuildOptions::default()
    };

    let live_stage = should_emit_live_stage(&work_dir, opts);
    let run_id = if live_stage { existing_run_id(&work_dir) } else { None };
    let project_name = (!spec.meta.name.is_empty()).then_some(spec.meta.name.as_str());
    if live_stage {
        emit_live_stage(
            &work_dir, 2, "blueprint", "running", "Solving assembly constraints",
            run_id.as_deref(), project_name, None, None,
        );
    }

    let run_id = run_id.or_else(|| live_stage.then(|| existing_run_id(&work_dir)).flatten());
    let mut run_started_sys = std::time::SystemTime::now();
    let (mut build_report, mut build_error): (Option<BuildReport>, Option<String>) =
        match crate::creation::build(&spec_abs, &build_opts, &work_dir, run_id.as_deref()) {
            Ok(rep) => (Some(rep), None),
            Err(err) => (None, Some(format!("{err:#}"))),
        };

    // Optional --sync-proxies: capture any bounds synced directly during the build pass,
    // and fall back to post-verify_geo sync if any drift remained.
    let mut synced_proxies: Vec<String> = build_report
        .as_ref()
        .map(|r| r.synced_bounds.clone())
        .unwrap_or_default();
    if opts.sync_proxies && synced_proxies.is_empty() {
        if let Some(geo_check) = read_json_if_fresh::<GeoVerifyReport>(
            &work_dir.join("verify_geo.json"),
            build_error.is_none(),
            run_started_sys,
        ) {
            if let Ok(synced) = sync_literal_proxy_sizes(&spec_abs, &geo_check) {
                if !synced.is_empty() {
                    synced_proxies = synced;
                    run_started_sys = std::time::SystemTime::now();
                    match crate::creation::build(&spec_abs, &build_opts, &work_dir, run_id.as_deref()) {
                        Ok(rep) => {
                            build_report = Some(rep);
                            build_error = None;
                        }
                        Err(err) => {
                            build_report = None;
                            build_error = Some(format!("{err:#}"));
                        }
                    }
                }
            }
        }
    }

    // Determine best GLB for diffs and rendering even if verify-geo / verify-tex failed.
    let model_path: Option<PathBuf> = build_report
        .as_ref()
        .and_then(|r| r.final_glb.as_ref())
        .map(|rel| work_dir.join(rel))
        .filter(|p| p.exists())
        .or_else(|| {
            let order = if opts.skip_bake {
                [
                    format!("{out_stem}_raw.glb"),
                    format!("{out_stem}.glb"),
                    format!("{out_stem}_animated.glb"),
                ]
            } else {
                [
                    format!("{out_stem}_animated.glb"),
                    format!("{out_stem}_baked.glb"),
                    format!("{out_stem}_raw.glb"),
                ]
            };
            order.into_iter().map(|f| work_dir.join(f)).find(|p| p.exists())
        });

    let err_lower = build_error.as_deref().unwrap_or("").to_ascii_lowercase();
    let failed_in_tex_or_bake = err_lower.contains("verify-tex")
        || err_lower.contains("verify_tex")
        || err_lower.contains("pbr baker")
        || err_lower.contains("stage 'bake'")
        || err_lower.contains("stage 'animate'")
        || err_lower.contains("bake_config");
    let allow_cached_geo = build_error.is_none() || failed_in_tex_or_bake;
    let allow_cached = build_error.is_none();
    let solved: Option<SolvedBlueprint> = read_json(&work_dir.join("blueprint.json"));
    let geo_rep: Option<GeoVerifyReport> =
        read_json_if_fresh(&work_dir.join("verify_geo.json"), allow_cached_geo, run_started_sys);
    let dfm_rep: Option<DfmReport> = if opts.skip_dfm {
        None
    } else {
        read_json_if_fresh(&work_dir.join("dfm_report.json"), allow_cached_geo, run_started_sys)
    };
    let mech_rep: Option<MechVerifyReport> =
        read_json_if_fresh(&work_dir.join("verify_mech.json"), allow_cached_geo, run_started_sys);
    let tex_rep: Option<TexVerifyReport> = if opts.skip_bake {
        None
    } else {
        read_json_if_fresh(
            &work_dir.join("verify_tex.json"),
            allow_cached || failed_in_tex_or_bake,
            run_started_sys,
        )
    };

    // Run auto-discovered ortho silhouette diffs AND optional Jolteon 4-view render in parallel.
    let ortho_refs = if opts.no_diffs {
        Vec::new()
    } else {
        discover_ortho_refs(&work_dir)
    };
    let scale_from_m = solved
        .as_ref()
        .map(|s| 1.0 / s.units.to_meters())
        .unwrap_or(1000.0);
    let env_w = solved.as_ref().map(|s| s.envelope.width);
    let env_d = solved.as_ref().map(|s| s.envelope.depth);

    let checks_dir = work_dir.join("checks");
    let want_sheet = opts.sheet.is_some();
    let tmp_four = checks_dir.join(".check_4view.png");

    let mut diff_summaries: Vec<DiffSummary> = Vec::new();
    let mut diff_overlays: Vec<(String, PathBuf)> = Vec::new();
    let mut four_ok = false;

    if let Some(ref glb) = model_path {
        let (diffs_res, render_res) = std::thread::scope(|scope| {
            // Spawn optional Jolteon 4-view render in parallel with Rust silhouette diffs
            let render_handle = if want_sheet && !opts.no_render {
                let glb_p = glb.clone();
                let out_p = tmp_four.clone();
                let checks_p = checks_dir.clone();
                Some(scope.spawn(move || -> bool {
                    let _ = fs::create_dir_all(&checks_p);
                    let jolteon = std::env::var("JOLTEON_BIN").unwrap_or_else(|_| "jolteon".into());
                    let _ = Command::new(jolteon)
                        .args([
                            "render",
                            &glb_p.to_string_lossy(),
                            "--backend",
                            "gpu",
                            "--mode",
                            "fast",
                            "--sheet",
                            "4view",
                            "--res",
                            "1024x1024",
                            "--out",
                            &out_p.to_string_lossy(),
                        ])
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status();
                    fs::metadata(&out_p).map(|m| m.len() > 0).unwrap_or(false)
                }))
            } else {
                None
            };

            // Run every discovered ortho diff concurrently
            let diff_handles: Vec<_> = ortho_refs
                .iter()
                .map(|(label, view, ref_path)| {
                    let label = label.clone();
                    let view = *view;
                    let ref_path = ref_path.clone();
                    let glb_p = glb.clone();
                    let wd = work_dir.clone();
                    let iou_min = opts.iou_min;
                    let diff_size = opts.diff_size;
                    let ref_width = match view {
                        OrthoView::Right | OrthoView::Left => env_d,
                        _ => env_w,
                    };
                    scope.spawn(move || -> Option<(DiffSummary, PathBuf)> {
                        let overlay_path = wd.join(format!("diff_{label}.png"));
                        let json_path = wd.join(format!("diff_{label}.json"));
                        let prepared =
                            prepare_reference(&ref_path, view, diff_size, ref_width, scale_from_m)
                                .ok()?;
                        let rep = diff_against_prepared(
                            &prepared,
                            &glb_p,
                            iou_min,
                            None,
                            Some(&overlay_path),
                        )
                        .ok()?;
                        let _ = fs::write(
                            &json_path,
                            serde_json::to_string_pretty(&rep).unwrap_or_default(),
                        );
                        let worst_cluster = rep.worst_drift_clusters.first().map(|c| {
                            format!(
                                "{} (ref_unmatched={}px, cand_unmatched={}px)",
                                c.quadrant, c.unmatched_ref_edge_px, c.unmatched_cand_edge_px
                            )
                        });
                        let iou_ok = rep.silhouette_iou >= iou_min;
                        let unmatched = rep
                            .topology
                            .as_ref()
                            .filter(|t| !t.passed)
                            .map(|t| t.unmatched_gaps.len())
                            .filter(|&n| n > 0);
                        Some((
                            DiffSummary {
                                view: label,
                                reference: rel_display(&wd, &ref_path),
                                iou: rep.silhouette_iou,
                                edge_f1_4px: rep.edge_f1_4px,
                                chamfer_px: rep.chamfer_px,
                                chamfer_units: rep.chamfer_units,
                                passed: iou_ok,
                                topology_unmatched_gaps: unmatched,
                                overlay: Some(rel_display(&wd, &overlay_path)),
                                worst_cluster,
                            },
                            overlay_path,
                        ))
                    })
                })
                .collect();

            let mut collected = Vec::new();
            for h in diff_handles {
                if let Ok(Some(item)) = h.join() {
                    collected.push(item);
                }
            }
            let r_ok = render_handle
                .and_then(|h| h.join().ok())
                .unwrap_or(false);
            (collected, r_ok)
        });

        four_ok = render_res;
        for (summary, ov_path) in diffs_res {
            diff_overlays.push((summary.view.clone(), ov_path));
            diff_summaries.push(summary);
        }
    }

    let sheet_rel = if let Some(ref sheet_arg) = opts.sheet {
        let dest = if sheet_arg.is_absolute() {
            sheet_arg.clone()
        } else {
            work_dir.join(sheet_arg)
        };
        let wrote = stitch_check_sheet(
            &dest,
            four_ok.then_some(tmp_four.as_path()),
            &diff_overlays,
        )
        .unwrap_or(false);
        let _ = fs::remove_file(&tmp_four);
        wrote.then(|| rel_display(&work_dir, &dest))
    } else {
        None
    };

    // Build compact gate summaries + deduplicated next_fixes
    let mut fix_set: BTreeSet<String> = BTreeSet::new();
    let mut next_fixes: Vec<String> = Vec::new();
    let mut push_fix = |s: String| {
        if fix_set.insert(s.clone()) {
            next_fixes.push(s);
        }
    };

    let geo_summary = geo_rep.map(|g| {
        let defects: Vec<DefectItem> = g
            .defects
            .into_iter()
            .map(|d| {
                if let Some(ref s) = d.suggestion {
                    push_fix(format!("[geo:{}] {}", d.part, s));
                }
                DefectItem {
                    severity: d.severity,
                    gate: "verify_geo".to_string(),
                    category: d.category,
                    target: d.part,
                    message: d.message,
                    suggestion: d.suggestion,
                }
            })
            .collect();
        GeoSummary {
            passed: g.passed && (!opts.strict || g.p1_count == 0),
            p0: g.p0_count,
            p1: g.p1_count,
            watertight: format!("{}/{}", g.watertight_meshes, g.mesh_count),
            total_tris: g.total_tris,
            zfight_area: g.zfight_total_area,
            defects,
        }
    });

    let dfm_summary = dfm_rep.map(|d| {
        let defects: Vec<DefectItem> = d
            .defects
            .into_iter()
            .map(|x| {
                if x.severity == "P0" || opts.strict_dfm {
                    push_fix(format!("[dfm:{}] {}", x.part, x.message));
                }
                DefectItem {
                    severity: x.severity,
                    gate: "dfm".to_string(),
                    category: x.category,
                    target: x.part,
                    message: x.message,
                    suggestion: None,
                }
            })
            .collect();
        DfmSummary {
            passed: d.passed && (!opts.strict_dfm || d.p1_count == 0),
            p0: d.p0_count,
            p1: d.p1_count,
            process: d.process,
            defects,
        }
    });

    let mech_summary = mech_rep.map(|m| MechSummary {
        passed: m.passed,
        total_mass_g: m.total_mass_g,
        worst_margin_mm: m.min_tip_margin_mm,
    });

    let tex_summary = tex_rep.map(|t| {
        let defects: Vec<DefectItem> = t
            .defects
            .into_iter()
            .map(|d| {
                if let Some(ref s) = d.suggestion {
                    push_fix(format!("[tex:{}] {}", d.target, s));
                }
                DefectItem {
                    severity: d.severity,
                    gate: "verify_tex".to_string(),
                    category: d.category,
                    target: d.target,
                    message: d.message,
                    suggestion: d.suggestion,
                }
            })
            .collect();
        TexSummary {
            passed: t.passed && (!opts.strict || t.p1_count == 0),
            p0: t.p0_count,
            p1: t.p1_count,
            vram_mb: t.estimated_vram_mb,
            td_ratio: t.texel_density_ratio,
            defects,
        }
    });

    for ds in &diff_summaries {
        if !ds.passed {
            let extra = ds
                .worst_cluster
                .as_deref()
                .map(|c| format!("; worst drift: {c}"))
                .unwrap_or_default();
            push_fix(format!(
                "[diff:{}] silhouette IoU {:.4} < {:.2} (chamfer {:.2}px{}). Adjust .sculta profile or vars to match {}.",
                ds.view, ds.iou, opts.iou_min, ds.chamfer_px, extra, ds.reference
            ));
        }
    }

    drop(push_fix);
    let build_ok = build_error.is_none();
    if let Some(ref berr) = build_error {
        if next_fixes.is_empty() {
            let summary: String = berr
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .take(3)
                .collect::<Vec<_>>()
                .join(" — ");
            let fallback = if summary.is_empty() { berr.trim().to_string() } else { summary };
            next_fixes.push(format!("[build] {fallback}"));
        }
    }
    let geo_ok = geo_summary.as_ref().map(|g| g.passed).unwrap_or(build_ok);
    let dfm_ok = dfm_summary.as_ref().map(|d| d.passed).unwrap_or(true);
    let tex_ok = tex_summary.as_ref().map(|t| t.passed).unwrap_or(opts.skip_bake || build_ok);
    let diffs_ok = diff_summaries.iter().all(|d| d.passed);
    let mut passed = build_ok && geo_ok && dfm_ok && tex_ok && diffs_ok;

    let produce_summary = if opts.produce && passed {
        let ps = run_companion_produce(&work_dir, &spec_abs, opts.plan.as_deref());
        if !ps.passed {
            passed = false;
            for b in &ps.blockers {
                next_fixes.push(format!("[produce] {b}"));
            }
        }
        Some(ps)
    } else {
        None
    };

    let report = CheckReport {
        schema: "bluedraft.check.v1".to_string(),
        spec: rel_display(&work_dir, &spec_abs),
        passed,
        elapsed_ms: t_start.elapsed().as_millis() as u64,
        model: model_path.as_ref().map(|p| rel_display(&work_dir, p)),
        build_error,
        stages: build_report.map(|r| r.stages).unwrap_or_default(),
        geo: geo_summary,
        dfm: dfm_summary,
        mech: mech_summary,
        tex: tex_summary,
        diffs: diff_summaries,
        sheet: sheet_rel,
        synced_proxies,
        produce: produce_summary,
        next_fixes,
    };

    let _ = fs::create_dir_all(&checks_dir);
    let _ = fs::write(
        checks_dir.join("check.json"),
        serde_json::to_string_pretty(&report)?,
    );

    if live_stage {
        let run_ref = run_id;
        if report.passed {
            if opts.skip_bake {
                let msg = format!(
                    "Geometry check PASS ({} ms, {} diffs)",
                    report.elapsed_ms,
                    report.diffs.len()
                );
                emit_live_stage(
                    &work_dir,
                    3,
                    "geometry",
                    "done",
                    &msg,
                    run_ref.as_deref(),
                    project_name,
                    model_path.as_deref(),
                    Some("geometry"),
                );
            } else {
                let msg = format!(
                    "Full check PASS ({} ms, {} diffs, 0 P0/P1)",
                    report.elapsed_ms,
                    report.diffs.len()
                );
                emit_live_stage(
                    &work_dir,
                    5,
                    "verify",
                    "done",
                    &msg,
                    run_ref.as_deref(),
                    project_name,
                    model_path.as_deref(),
                    Some("verify"),
                );
            }
        } else {
            let (err_stage, err_phase) = if opts.skip_bake {
                (3, "geometry")
            } else if !tex_ok || failed_in_tex_or_bake {
                (4, "look_motion")
            } else if !geo_ok {
                (3, "geometry")
            } else {
                (5, "verify")
            };
            let first_defect = if err_stage == 4 {
                report
                    .tex
                    .as_ref()
                    .and_then(|t| t.defects.first())
            } else if err_stage == 3 {
                report
                    .geo
                    .as_ref()
                    .and_then(|g| g.defects.first())
                    .or_else(|| report.dfm.as_ref().and_then(|d| d.defects.first()))
            } else {
                None
            };
            let error_part = first_defect
                .map(|d| d.target.as_str())
                .filter(|t| !t.is_empty() && *t != "scene");
            let suggestion = first_defect.and_then(|d| d.suggestion.as_deref());
            let msg = first_defect
                .map(|d| format!("[{}:{}] {}", d.category, d.target, d.message))
                .or_else(|| report.next_fixes.first().cloned())
                .unwrap_or_else(|| "bluedraft check failed".to_string());
            let short_msg: String = msg.chars().take(220).collect();
            emit_live_stage_with_error(
                &work_dir,
                err_stage,
                err_phase,
                "error",
                &short_msg,
                run_ref.as_deref(),
                project_name,
                model_path.as_deref(),
                Some(err_phase),
                error_part,
                suggestion,
            );
        }
    }

    Ok(report)
}
