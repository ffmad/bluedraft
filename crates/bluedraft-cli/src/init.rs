//! One-call project workspace bootstrap (`bluedraft init`).
//! Creates standard directories, writes `kit.sculta` and `bluedraft.meta.json`,
//! emits Companion Stage 1 (`concept`, `running`) telemetry, and optionally traces
//! discovered `refs/` images to scaffold starter `.bp.toml`, `bake_config.json`,
//! `review.json`, and `production.json` files.

use anyhow::{Context, Result};
use bluedraft_core::schema::Units;
use bluedraft_core::trace::{trace_image, ReferenceProfile};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};

use crate::{check, kit, refs};

pub struct InitOptions {
    pub dir: PathBuf,
    pub name: Option<String>,
    pub category: String,
    pub taxonomy: Option<String>,
    pub workspace: Option<String>,
    pub units: Units,
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub spec_name: String,
    pub from_refs: bool,
    pub from_sheet: Option<PathBuf>,
    pub grid: String,
    pub views: Option<String>,
    pub extract_elements: Option<String>,
    pub auto_order: bool,
    pub force: bool,
    pub no_stage: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct TracedMetrics {
    pub width: f64,
    pub height: f64,
    pub depth: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corner_radius: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parting_seam_y: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upper_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lower_hex: Option<String>,
    pub refs_found: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InitReport {
    pub schema: String,
    pub dir: String,
    pub name: String,
    pub run_id: String,
    pub taxonomy: Vec<String>,
    pub created: Vec<String>,
    pub skipped: Vec<String>,
    pub live_stage_emitted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sheet: Option<refs::SplitSheetReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub traced: Option<TracedMetrics>,
}

fn title_from_dir(dir: &Path) -> String {
    let raw = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("BlueDraft Project");
    raw.split(['-', '_'])
        .filter(|s| !s.is_empty())
        .map(|part| {
            let mut ch = part.chars();
            match ch.next() {
                None => String::new(),
                Some(first) => first.to_uppercase().collect::<String>() + ch.as_str(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn slug_from_dir(dir: &Path) -> String {
    let raw = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("project");
    let slug: String = raw
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    slug.trim_matches('-').to_string()
}

fn parse_taxonomy(opt: Option<&str>, category: &str) -> Vec<String> {
    if let Some(raw) = opt {
        let parts: Vec<String> = raw
            .split(['/', ','])
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if !parts.is_empty() {
            return parts;
        }
    }
    let plural = match category {
        "product" => "products",
        "vehicle" => "vehicles",
        "building" => "buildings",
        "prop" => "props",
        "plant" => "plants",
        other => other,
    };
    vec![plural.to_string()]
}

fn infer_workspace(dir: &Path, explicit: Option<&str>) -> String {
    if let Some(w) = explicit {
        return w.to_string();
    }
    dir.parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .filter(|s| matches!(*s, "live" | "samples" | "staging" | "work"))
        .unwrap_or("live")
        .to_string()
}

fn write_if_needed(
    path: &Path,
    content: &str,
    force: bool,
    rel: &str,
    created: &mut Vec<String>,
    skipped: &mut Vec<String>,
) -> Result<()> {
    if path.exists() && !force {
        skipped.push(rel.to_string());
        return Ok(());
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, content).with_context(|| format!("writing {}", path.display()))?;
    created.push(rel.to_string());
    Ok(())
}

fn discover_all_refs(refs_dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(refs_dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| {
                        matches!(
                            ext.to_ascii_lowercase().as_str(),
                            "png" | "jpg" | "jpeg" | "webp"
                        )
                    })
        })
        .collect();
    files.sort();
    files
}

fn find_ref_by_stem(files: &[PathBuf], stems: &[&str]) -> Option<PathBuf> {
    files.iter().find(|p| {
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        stems
            .iter()
            .any(|s| stem == *s || stem.starts_with(&format!("{s}_")))
    }).cloned()
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn trace_refs_parallel(
    dir: &Path,
    files: &[PathBuf],
    units: Units,
    width_hint: Option<f64>,
) -> Option<TracedMetrics> {
    if files.is_empty() {
        return None;
    }
    let front = find_ref_by_stem(files, &["ref_front", "front"])
        .or_else(|| find_ref_by_stem(files, &["concept_hero", "hero"]))
        .or_else(|| files.first().cloned());
    let side = find_ref_by_stem(files, &["ref_side", "ref_right", "side", "right"]);

    let (front_prof, side_prof): (Option<ReferenceProfile>, Option<ReferenceProfile>) =
        std::thread::scope(|s| {
            let fh = front.as_ref().map(|p| {
                let p = p.clone();
                s.spawn(move || trace_image(&p, units, "front", width_hint, None, None, false, None).ok())
            });
            let sh = side.as_ref().map(|p| {
                let p = p.clone();
                s.spawn(move || trace_image(&p, units, "side", None, None, None, false, None).ok())
            });
            (
                fh.and_then(|h| h.join().ok()).flatten(),
                sh.and_then(|h| h.join().ok()).flatten(),
            )
        });

    let fp = front_prof?;
    let w = round1(width_hint.unwrap_or(fp.width).max(1.0));
    let aspect_wh = if fp.aspect_w_over_h > 0.05 {
        fp.aspect_w_over_h
    } else if fp.height > 0.05 {
        fp.width / fp.height
    } else {
        1.25
    };
    let h = round1((w / aspect_wh).max(1.0));
    let d = if let Some(ref sp) = side_prof {
        let aspect_dh = if sp.aspect_w_over_h > 0.05 {
            sp.aspect_w_over_h
        } else {
            0.45
        };
        round1((h * aspect_dh).clamp(w * 0.15, w * 2.0))
    } else {
        round1((w * 0.42).max(1.0))
    };

    let scale_factor = if fp.width > 1e-3 { w / fp.width } else { 1.0 };
    let corner_radius = (fp.estimated_corner_radius > 0.1)
        .then(|| round1((fp.estimated_corner_radius * scale_factor).clamp(0.5, w.min(h) * 0.35)));
    let parting_seam_y = fp
        .parting_seam_y
        .map(|sy| round1((sy * scale_factor).clamp(h * 0.15, h * 0.85)));

    let refs_found = files
        .iter()
        .map(|p| {
            p.strip_prefix(dir)
                .unwrap_or(p)
                .to_string_lossy()
                .into_owned()
        })
        .collect();

    Some(TracedMetrics {
        width: w,
        height: h,
        depth: d,
        corner_radius,
        parting_seam_y,
        upper_hex: fp.upper_zone_hex,
        lower_hex: fp.lower_zone_hex,
        refs_found,
    })
}

pub fn run_init(opts: &InitOptions) -> Result<InitReport> {
    fs::create_dir_all(&opts.dir)
        .with_context(|| format!("creating project dir {}", opts.dir.display()))?;
    let dir = fs::canonicalize(&opts.dir).unwrap_or_else(|_| opts.dir.clone());
    for sub in ["refs", "checks", "decals"] {
        fs::create_dir_all(dir.join(sub))?;
    }

    let name = opts
        .name
        .clone()
        .unwrap_or_else(|| title_from_dir(&dir));
    let taxonomy = parse_taxonomy(opts.taxonomy.as_deref(), &opts.category);
    let workspace = infer_workspace(&dir, opts.workspace.as_deref());
    let slug = slug_from_dir(&dir);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let run_id = check::existing_run_id(&dir).unwrap_or_else(|| format!("{slug}-{ts}"));

    let mut created = Vec::new();
    let mut skipped = Vec::new();

    // 1. bluedraft.meta.json
    let meta_json = serde_json::to_string_pretty(&serde_json::json!({
        "workspace": workspace,
        "taxonomy": taxonomy,
        "tags": [opts.category],
    }))?;
    write_if_needed(
        &dir.join("bluedraft.meta.json"),
        &(meta_json + "\n"),
        opts.force,
        "bluedraft.meta.json",
        &mut created,
        &mut skipped,
    )?;

    // 2. kit.sculta
    let kit_path = dir.join("kit.sculta");
    if kit_path.exists() && !opts.force {
        skipped.push("kit.sculta".to_string());
    } else {
        if kit_path.exists() {
            let _ = fs::remove_file(&kit_path);
        }
        kit::write_silent(&kit_path, 6)?;
        created.push("kit.sculta".to_string());
    }

    // 3. Emit Stage 1 (concept, running) immediately so Companion shows the active build
    let live_stage_emitted = check::should_emit_live_stage_dir(&dir, opts.no_stage);
    if live_stage_emitted {
        check::emit_live_stage(
            &dir,
            1,
            "concept",
            "running",
            "Initialized project workspace; gathering references & measurements",
            Some(&run_id),
            Some(&name),
            None,
            None,
        );
    }

    // 3b. Optional single-sheet concept ingestion (`--from-sheet <sheet.jpg>`):
    // copies the sheet into `refs/concept_sheet.<ext>`, splits all panels, extracts kit elements,
    // detects mirror pairs, and writes `refs/sheet_manifest.json` in one step.
    let mut sheet_report: Option<refs::SplitSheetReport> = None;
    if let Some(ref src_sheet) = opts.from_sheet {
        let ext = src_sheet
            .extension()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("jpg");
        let dest_sheet = dir.join("refs").join(format!("concept_sheet.{ext}"));
        let src_canon = fs::canonicalize(src_sheet).unwrap_or_else(|_| src_sheet.clone());
        let dest_canon = fs::canonicalize(&dest_sheet).unwrap_or_else(|_| dest_sheet.clone());
        if src_canon != dest_canon {
            fs::copy(src_sheet, &dest_sheet).with_context(|| {
                format!(
                    "copying concept sheet {} -> {}",
                    src_sheet.display(),
                    dest_sheet.display()
                )
            })?;
            created.push(format!("refs/concept_sheet.{ext}"));
        }
        let auto_extract = opts.extract_elements.clone().or_else(|| {
            opts.views.as_deref().and_then(|v| {
                let low = v.to_ascii_lowercase();
                let hits: Vec<&str> = ["kit", "open", "parts", "elements"]
                    .into_iter()
                    .filter(|k| low.split(',').any(|p| p.trim() == *k))
                    .collect();
                (!hits.is_empty()).then(|| hits.join(","))
            })
        });
        let rep = refs::split_turnaround_sheet_with_options(&refs::SplitOptions {
            sheet: dest_sheet,
            out_dir: dir.join("refs"),
            views: opts.views.clone(),
            grid: opts.grid.clone(),
            bg_tol: 18.0,
            pad: 0.10,
            strip_captions: true,
            extract_elements: auto_extract,
            width_anchor: opts.width,
            height_anchor: opts.height,
            auto_order: opts.auto_order,
            write_manifest: true,
        })?;
        for v in &rep.views {
            created.push(format!("refs/{}", v.file));
        }
        created.push("refs/sheet_manifest.json".to_string());
        if live_stage_emitted {
            let dims_note = rep
                .ortho_metrics
                .estimated_dims
                .as_ref()
                .map(|d| format!(" · {:.1}×{:.1}×{:.1} mm", d.width, d.height, d.depth))
                .unwrap_or_default();
            let pairs_note = if rep.mirror_pairs.is_empty() {
                String::new()
            } else {
                format!(" · {} mirror pair(s)", rep.mirror_pairs.len())
            };
            let msg = format!(
                "Split {}×{} concept sheet ({} views){}{}",
                rep.grid[0],
                rep.grid[1],
                rep.views.len(),
                dims_note,
                pairs_note
            );
            check::emit_live_stage(
                &dir,
                1,
                "concept",
                "running",
                &msg,
                Some(&run_id),
                Some(&name),
                None,
                None,
            );
        }
        sheet_report = Some(rep);
    }

    // 4. Optional auto-trace scaffold when refs exist, --from-refs, or --from-sheet is set
    let ref_files = discover_all_refs(&dir.join("refs"));
    let traced = if opts.from_refs || opts.from_sheet.is_some() || !ref_files.is_empty() {
        let mut t = trace_refs_parallel(&dir, &ref_files, opts.units, opts.width);
        // Refine W/H/D from sheet_manifest.json ortho metrics when available (higher cross-view precision)
        if let (Some(ref mut tm), Some(ref sr)) = (&mut t, &sheet_report) {
            if let Some(ref est) = sr.ortho_metrics.estimated_dims {
                tm.width = est.width;
                tm.height = est.height;
                tm.depth = est.depth;
            } else if let Some(h_anc) = opts.height {
                if let Some(wh) = sr.ortho_metrics.front_w_over_h {
                    tm.height = round1(h_anc);
                    tm.width = round1(h_anc * wh);
                    if let Some(dh) = sr.ortho_metrics.side_d_over_h {
                        tm.depth = round1(h_anc * dh);
                    }
                }
            }
        }
        t
    } else {
        None
    };

    if opts.from_refs || opts.from_sheet.is_some() || traced.is_some() {
        let w = traced.as_ref().map(|t| t.width).unwrap_or(64.0);
        let h = traced.as_ref().map(|t| t.height).unwrap_or(50.0);
        let d = traced.as_ref().map(|t| t.depth).unwrap_or(26.0);
        let cr = traced
            .as_ref()
            .and_then(|t| t.corner_radius)
            .unwrap_or_else(|| round1((w.min(h) * 0.12).max(2.0)));
        let lower_hex = traced
            .as_ref()
            .and_then(|t| t.lower_hex.clone())
            .unwrap_or_else(|| "#a4a095".to_string());
        let unit_label = opts.units.label();
        let spec_stem = opts
            .spec_name
            .trim_end_matches(".bp.toml")
            .trim_end_matches(".toml");

        let mut child_stubs = String::new();
        if let Some(ref sr) = sheet_report {
            if !sr.mirror_pairs.is_empty() {
                child_stubs.push_str("\n# Auto-detected mirrored sub-element pair(s) from concept sheet:\n");
                for (idx, mp) in sr.mirror_pairs.iter().enumerate() {
                    let ew = mp.est_width.unwrap_or_else(|| round1(w * 0.30));
                    let eh = mp.est_height.unwrap_or_else(|| round1(h * 0.45));
                    let ed = round1(ew.min(eh) * 0.85);
                    let n = idx + 1;
                    child_stubs.push_str(&format!(
                        "# Pair {n} (panel '{}', elem {} <-> elem {}, mirror_iou={:.2}):\n\
# [[parts]]\n\
# id = \"sub_pair_{n}_left\"\n\
# role = \"removable\"\n\
# layer = \"sub_{n}_l\"\n\
# shape = \"rounded_box\"\n\
# pos = [{:.1}, {:.1}, 0.0]\n\
# size = [{ew}, {eh}, {ed}]\n\
# mirror_axis = \"{}\"\n",
                        mp.panel,
                        mp.elem_a,
                        mp.elem_b,
                        mp.mirror_iou,
                        round1(-w * 0.25),
                        round1(eh * 0.5),
                        mp.mirror_axis,
                    ));
                }
            }
        }

        let bp_toml = format!(
            r#"[meta]
name = "{name}"
category = "{cat}"
units = "{unit_label}"

[envelope]
width = "W"
height = "H"
depth = "D"

[vars]
W = {w}
H = {h}
D = {d}
wall = 2.0
corner_r = {cr}

[build]
root_sculta = "root.sculta"
geometry_libraries = ["kit.sculta"]
bake_config = "bake_config.json"
dfm_process = "cnc"
emit_ecad = false

[[parts]]
id = "main_body"
label = "Main Housing"
role = "shell_outer"
layer = "chassis"
shape = "rounded_box"
pos = [0.0, "H * 0.5", 0.0]
size = ["W", "H", "D"]
material_class = "anodized_metal"
mesh_patterns = ["main_body"]

[[constraints]]
kind = "grounded"
part = "main_body"
{child_stubs}"#,
            cat = opts.category
        );
        write_if_needed(
            &dir.join(&opts.spec_name),
            &bp_toml,
            opts.force,
            &opts.spec_name,
            &mut created,
            &mut skipped,
        )?;

        let bake_json = serde_json::to_string_pretty(&serde_json::json!({
            "preset": "industrial_clean",
            "resolution": 2048,
            "group_mode": "layers",
            "split_patterns": ["*"],
            "ao_scope": "smart_layers",
            "env_calibration": 1.0,
            "part_styles": {
                "main_body": {
                    "color": lower_hex,
                    "metallic": 0.72,
                    "roughness": 0.38
                }
            }
        }))?;
        write_if_needed(
            &dir.join("bake_config.json"),
            &(bake_json + "\n"),
            opts.force,
            "bake_config.json",
            &mut created,
            &mut skipped,
        )?;

        let primary_ref = traced
            .as_ref()
            .and_then(|t| {
                t.refs_found
                    .iter()
                    .find(|r| r.contains("concept_hero") || r.contains("hero"))
                    .or_else(|| t.refs_found.first())
                    .cloned()
            })
            .unwrap_or_else(|| "refs/concept_hero.jpg".to_string());
        let review_json = serde_json::to_string_pretty(&serde_json::json!({
            "clay": {
                "model": format!("{spec_stem}_raw.glb"),
                "reference": primary_ref,
                "question": "Does the 3D silhouette, chamfer profile, and proportion match the reference?",
                "az": 24,
                "el": 16,
                "fov": 36
            }
        }))?;
        write_if_needed(
            &dir.join("review.json"),
            &(review_json + "\n"),
            opts.force,
            "review.json",
            &mut created,
            &mut skipped,
        )?;

        let includes: Vec<String> = traced
            .as_ref()
            .map(|t| t.refs_found.clone())
            .unwrap_or_default();
        let prod_json = serde_json::to_string_pretty(&serde_json::json!({
            "include": includes,
            "edit": {
                "W": round1(w + 2.0)
            }
        }))?;
        write_if_needed(
            &dir.join("production.json"),
            &(prod_json + "\n"),
            opts.force,
            "production.json",
            &mut created,
            &mut skipped,
        )?;

        if live_stage_emitted && created.iter().any(|c| c == &opts.spec_name) {
            check::emit_live_stage(
                &dir,
                2,
                "blueprint",
                "running",
                &format!("Scaffolded {} ({w}x{h}x{d} {unit_label}) from references", opts.spec_name),
                Some(&run_id),
                Some(&name),
                None,
                None,
            );
        }
    }

    Ok(InitReport {
        schema: "bluedraft.init.v1".to_string(),
        dir: dir.to_string_lossy().into_owned(),
        name,
        run_id,
        taxonomy,
        created,
        skipped,
        live_stage_emitted,
        sheet: sheet_report,
        traced,
    })
}
