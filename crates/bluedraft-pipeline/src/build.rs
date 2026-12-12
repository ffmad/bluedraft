//! Pure-Rust Content-Hashed Incremental Build DAG Runner (`bluedraft build`).
//!
//! Replaces 8–10 manually chained CLI steps with one fast, deterministic, content-hashed command:
//!   1. `solve` (+ `--recursive` if children exist) -> `blueprint.json`, `blueprint_2d.svg`, `solved_params.sculta`
//!   2. `sculta_compile` -> compiles root + all child `sub/*.sculta` in parallel (skipping cached unchanged files)
//!   3. `assemble` -> composes child GLBs into `<stem>_raw.glb`
//!   4. `emit_ecad` -> emits `pcb_constraints.json` if any `pcb_fr4` board exists
//!   5. `verify_geo` -> strict geometry, connectivity, Z-fighting & swept-kinematics verification
//!   6. `dfm` -> pure-Rust wall thickness, overhang orientation & bore clearance audit (`dfm_report.json`)
//!   7. `decals` -> optional decal generator script (`make_*_decals.py`)
//!   8. `bake` (+ optional post-bake optics script) -> `<stem>_baked.glb`
//!   9. `animate` -> injects glTF 2.0 joint clips into `<stem>_animated.glb`
//!  10. `verify_tex` + `gltf_validator` -> macro texel density, PBR calibration & Khronos 0-error check
//!
//! Uses an embedded zero-dependency pure-Rust SHA-256 hasher persisted in `.bluedraft_cache.json`.

use anyhow::{anyhow, bail, Context, Result};
use bluedraft_engine::animate::inject_glb_animations;
use bluedraft_engine::dfm::{run_dfm_check, DfmOptions, DfmProcess};
use bluedraft_engine::ecad::emit_ecad_constraints;
use bluedraft_engine::emit::{emit_blueprint_svg, emit_sculta_params};
use bluedraft_engine::hierarchy::{
    assemble_glbs_at_depth, load_spec_file, merge_world_glb_into_file,
    solve_blueprint_tree_at_depth, solve_recursive_at_depth,
};
use bluedraft_engine::schema::{BuildPipelineSpec, DetailLevel};
use bluedraft_engine::solve::solve_blueprint;
use bluedraft_engine::verify_geo::verify_geometry;
use bluedraft_engine::verify_tex::verify_textures;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct BuildOptions {
    pub force: bool,
    pub dry_run: bool,
    pub skip_bake: bool,
    pub skip_dfm: bool,
    pub strict: bool,
    pub strict_dfm: bool,
    pub sweep_steps: usize,
    pub dfm_process: Option<DfmProcess>,
    pub dfm_heatmap: bool,
    /// Optional Russian-doll recursion depth cap (`Some(0)` = exterior + proxies only, `Some(1)` = L1 modules).
    pub max_depth: Option<u32>,
    /// Auto-synthesize watertight translucent proxy meshes for `DetailLevel::Proxy` / depth-capped slots (default: true).
    pub emit_proxies: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            force: false,
            dry_run: false,
            skip_bake: false,
            skip_dfm: false,
            strict: false,
            strict_dfm: false,
            sweep_steps: 36,
            dfm_process: None,
            dfm_heatmap: false,
            max_depth: None,
            emit_proxies: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageResult {
    pub stage: String,
    pub status: String, // "rebuilt" | "cached" | "skipped" | "would_rebuild" | "failed"
    pub duration_ms: u64,
    pub hash: String,
    pub output: Option<String>,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildReport {
    pub schema_version: String,
    pub spec_path: String,
    pub blueprint_name: String,
    pub dry_run: bool,
    pub passed: bool,
    pub total_duration_ms: u64,
    pub rebuilt_stages: usize,
    pub cached_stages: usize,
    pub skipped_stages: usize,
    pub stages: Vec<StageResult>,
    pub final_glb: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct BuildCacheFile {
    version: u32,
    stages: BTreeMap<String, String>,
}

fn collect_expanded(
    path: &Path,
    prefix: &str,
    depth: u32,
    limit: Option<u32>,
    active: &mut Vec<PathBuf>,
    jobs: &mut Vec<(String, PathBuf)>,
) -> Result<()> {
    if limit.is_some_and(|n| depth >= n) {
        return Ok(());
    }
    let abs = fs::canonicalize(path)?;
    if active.contains(&abs) || depth > 64 {
        bail!("recursive assembly at {:?}", path)
    }
    active.push(abs);
    let spec = load_spec_file(path)?;
    for p in &spec.parts {
        if p.detail_level != DetailLevel::Expanded {
            continue;
        }
        if let Some(rel) = &p.sub_blueprint {
            let child = path.parent().unwrap().join(rel).canonicalize()?;
            if active.contains(&child) {
                bail!("cyclic blueprint at {:?}", child)
            }
            let id = format!("{prefix}{}", p.id);
            // One compilation per file even when several instances mount it.
            if !jobs.iter().any(|(_, v)| *v == child) {
                jobs.push((id.clone(), child.clone()));
            }
            collect_expanded(&child, &format!("{id}/"), depth + 1, limit, active, jobs)?;
        }
    }
    active.pop();
    Ok(())
}

use bluedraft_project::digest::Sha256;
pub use bluedraft_project::{bind_sculta, sha256_hex};
use bluedraft_toolchain::{baker_command, baker_inputs, resolve_baker, resolve_ecad_runner};

/// Run the full incremental content-hashed BlueDraft build DAG on `spec_path`.
pub fn run_build_pipeline(spec_path: &Path, opts: &BuildOptions) -> Result<BuildReport> {
    let t_total = Instant::now();
    let spec_abs = fs::canonicalize(spec_path).unwrap_or_else(|_| spec_path.to_path_buf());
    let work_dir = spec_abs
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let spec = load_spec_file(&spec_abs)?;
    let cfg: BuildPipelineSpec = spec.build.clone().unwrap_or_default();

    let stem = cfg.output_stem.clone().unwrap_or_else(|| {
        let s = spec_abs
            .file_stem()
            .and_then(|x| x.to_str())
            .unwrap_or("asset");
        s.strip_suffix(".bp").unwrap_or(s).to_string()
    });

    let depth_tag = opts.max_depth.map(|d| format!("_L{d}")).unwrap_or_default();
    let out_stem = format!("{stem}{depth_tag}");

    let cache_path = work_dir.join(format!(".bluedraft_cache{depth_tag}.json"));
    let mut cache = if opts.force {
        BuildCacheFile {
            version: 1,
            stages: BTreeMap::new(),
        }
    } else {
        load_cache(&cache_path)
    };

    let mut stages: Vec<StageResult> = Vec::new();

    // Collect ONLY actively-expanded child blueprint paths within `max_depth`
    let mut child_specs = Vec::new();
    collect_expanded(
        &spec_abs,
        "",
        0,
        opts.max_depth,
        &mut vec![],
        &mut child_specs,
    )?;
    let policy = format!(
        "assembly-mass-v2:{}:{:?}:{}:{}:{}:{}:{}:{:?}:{}",
        env!("CARGO_PKG_VERSION"),
        opts.max_depth,
        opts.emit_proxies,
        opts.strict,
        opts.strict_dfm,
        opts.sweep_steps,
        opts.skip_bake,
        opts.dfm_process,
        opts.skip_dfm
    );
    if cache.stages.get("policy") != Some(&policy) {
        cache.stages.clear();
        cache.stages.insert("policy".into(), policy.clone());
    }
    // --- STAGE 1: SOLVE (+ RECURSIVE) ---
    let mut solve_hasher = Sha256::new();
    solve_hasher.update(policy.as_bytes());
    solve_hasher
        .update(format!("depth={:?}:proxies={}:", opts.max_depth, opts.emit_proxies).as_bytes());
    hash_file_into(&mut solve_hasher, &spec_abs)?;
    for (_, cp) in &child_specs {
        if cp.exists() {
            hash_file_into(&mut solve_hasher, cp)?;
        }
    }
    let solve_hash = solve_hasher.finish_hex();
    let bp_json_path = work_dir.join(format!("blueprint{depth_tag}.json"));
    let bp_svg_path = work_dir.join(format!("blueprint_2d{depth_tag}.svg"));
    let solved_sculta_path = work_dir.join("solved_params.sculta");
    let rec_report_path = work_dir.join(format!("recursive_report{depth_tag}.json"));

    let solve_outputs_ok = bp_json_path.exists()
        && bp_svg_path.exists()
        && solved_sculta_path.exists()
        && (child_specs.is_empty() || rec_report_path.exists());

    let t0 = Instant::now();
    // Always solve in-memory (takes ~1–3 ms) so downstream stages have `solved_tree`
    let solved_root = solve_blueprint(&spec)?;
    let solved_tree = solve_blueprint_tree_at_depth(&spec_abs, opts.max_depth)?;
    if !solved_root.passed && opts.strict {
        bail!(
            "solve stage failed strict constraint checks for {}",
            spec.meta.name
        );
    }

    if !opts.force
        && cache.stages.get("solve").map(String::as_str) == Some(&solve_hash)
        && solve_outputs_ok
    {
        stages.push(StageResult {
            stage: "solve".to_string(),
            status: "cached".to_string(),
            duration_ms: t0.elapsed().as_millis() as u64,
            hash: short_hash(&solve_hash),
            output: rel_str(&work_dir, &bp_json_path),
            detail: format!(
                "L{} ({} parts, {} joints, cached)",
                solved_tree.active_max_depth,
                solved_tree.parts.len(),
                solved_tree.joints.len()
            ),
        });
    } else if opts.dry_run {
        stages.push(StageResult {
            stage: "solve".to_string(),
            status: "would_rebuild".to_string(),
            duration_ms: t0.elapsed().as_millis() as u64,
            hash: short_hash(&solve_hash),
            output: rel_str(&work_dir, &bp_json_path),
            detail: format!(
                "L{} ({} parts, {} children)",
                solved_tree.active_max_depth,
                solved_tree.parts.len(),
                child_specs.len()
            ),
        });
    } else {
        fs::write(&bp_json_path, serde_json::to_string_pretty(&solved_tree)?)?;
        fs::write(&bp_svg_path, emit_blueprint_svg(&solved_tree))?;
        fs::write(&solved_sculta_path, emit_sculta_params(&solved_root))?;
        if !child_specs.is_empty() {
            let rec = solve_recursive_at_depth(&spec_abs, opts.max_depth)?;
            if !rec.all_passed && opts.strict {
                bail!(
                    "recursive solve failed contract checks: {:?}",
                    rec.contract_errors
                );
            }
            fs::write(&rec_report_path, serde_json::to_string_pretty(&rec)?)?;
        }
        cache.stages.insert("solve".to_string(), solve_hash.clone());
        stages.push(StageResult {
            stage: "solve".to_string(),
            status: "rebuilt".to_string(),
            duration_ms: t0.elapsed().as_millis() as u64,
            hash: short_hash(&solve_hash),
            output: rel_str(&work_dir, &bp_json_path),
            detail: format!(
                "L{}: {} parts, {} joints, {} child blueprints",
                solved_tree.active_max_depth,
                solved_tree.parts.len(),
                solved_tree.joints.len(),
                child_specs.len()
            ),
        });
    }

    // --- STAGE 2: PARALLEL SCULTA COMPILE (ROOT + CHILDREN) ---
    let root_sculta = resolve_root_sculta(&work_dir, &stem, &cfg);
    let root_glb_path = root_sculta
        .as_ref()
        .map(|p| p.with_extension("glb"))
        .unwrap_or_else(|| work_dir.join(format!("{stem}_root.glb")));

    let mut recipe_specs = BTreeMap::new();
    let mut sculta_jobs: Vec<(String, PathBuf, PathBuf)> = Vec::new();
    if let Some(ref rs) = root_sculta {
        recipe_specs.insert(rs.clone(), spec_abs.clone());
        sculta_jobs.push(("sculta:root".to_string(), rs.clone(), root_glb_path.clone()));
    }
    for (pid, cbp) in &child_specs {
        let csc = cbp.with_extension("").with_extension("sculta");
        // Handle `foo.bp.toml` -> `foo.sculta`
        let csc = if csc.exists() {
            csc
        } else {
            let s = cbp
                .file_name()
                .and_then(|x| x.to_str())
                .unwrap_or("")
                .trim_end_matches(".toml")
                .trim_end_matches(".bp");
            cbp.parent()
                .unwrap_or(&work_dir)
                .join(format!("{s}.sculta"))
        };
        if csc.exists() {
            let cgl = csc.with_extension("glb");
            recipe_specs.insert(csc.clone(), cbp.clone());
            sculta_jobs.push((format!("sculta:{pid}"), csc, cgl));
        }
    }

    struct TempRecipes(Vec<PathBuf>);
    impl Drop for TempRecipes {
        fn drop(&mut self) {
            for path in &self.0 {
                let _ = fs::remove_file(path);
            }
        }
    }
    let mut temp_recipes = TempRecipes(Vec::new());
    let mut dirty_sculta: Vec<(String, PathBuf, PathBuf, String)> = Vec::new();
    for (stage_key, sc_path, out_glb) in &sculta_jobs {
        let mut h = Sha256::new();
        hash_file_into(&mut h, sc_path)?;
        h.update(solve_hash.as_bytes());
        if solved_sculta_path.exists() {
            hash_file_into(&mut h, &solved_sculta_path)?;
        }
        let hhex = h.finish_hex();
        if !opts.force
            && cache.stages.get(stage_key).map(String::as_str) == Some(&hhex)
            && out_glb.exists()
        {
            stages.push(StageResult {
                stage: stage_key.clone(),
                status: "cached".to_string(),
                duration_ms: 0,
                hash: short_hash(&hhex),
                output: rel_str(&work_dir, out_glb),
                detail: "unchanged .sculta".to_string(),
            });
        } else if opts.dry_run {
            stages.push(StageResult {
                stage: stage_key.clone(),
                status: "would_rebuild".to_string(),
                duration_ms: 0,
                hash: short_hash(&hhex),
                output: rel_str(&work_dir, out_glb),
                detail: "modified .sculta".to_string(),
            });
        } else {
            let authored = fs::read_to_string(sc_path)?;
            let input = if authored.contains("# @bluedraft ") {
                let params = solve_blueprint(&load_spec_file(&recipe_specs[sc_path])?)?;
                let generated = sc_path.with_extension(format!(
                    "{}.{}.bound.sculta",
                    std::process::id(),
                    temp_recipes.0.len()
                ));
                let mut file = fs::File::create_new(&generated)?;
                temp_recipes.0.push(generated.clone());
                std::io::Write::write_all(&mut file, bind_sculta(&authored, &params)?.as_bytes())?;
                generated
            } else {
                sc_path.clone()
            };
            dirty_sculta.push((stage_key.clone(), input, out_glb.clone(), hhex));
        }
    }

    if !dirty_sculta.is_empty() {
        let results: Vec<Result<(String, String, StageResult)>> = std::thread::scope(|s| {
            let handles: Vec<_> = dirty_sculta
                .iter()
                .map(|(key, sc_path, out_glb, hhex)| {
                    let wd = work_dir.clone();
                    s.spawn(move || {
                        let ts = Instant::now();
                        let out = Command::new("sculta")
                            .arg("eval")
                            .arg(sc_path)
                            .arg("--strict")
                            .arg("--scene")
                            .arg("--out")
                            .arg(out_glb)
                            .output()
                            .with_context(|| format!("invoking `sculta eval` on {:?}", sc_path))?;
                        if !out.status.success() {
                            let stderr = String::from_utf8_lossy(&out.stderr);
                            bail!("sculta eval failed on {:?}: {}", sc_path, stderr.trim());
                        }
                        Ok((
                            key.clone(),
                            hhex.clone(),
                            StageResult {
                                stage: key.clone(),
                                status: "rebuilt".to_string(),
                                duration_ms: ts.elapsed().as_millis() as u64,
                                hash: short_hash(hhex),
                                output: rel_str(&wd, out_glb),
                                detail: "compiled watertight GLB".to_string(),
                            },
                        ))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("sculta worker panicked"))
                .collect()
        });
        for res in results {
            let (key, hhex, st) = res?;
            cache.stages.insert(key, hhex);
            stages.push(st);
        }
    }

    // --- STAGE 3: MCAD -> ECAD CONTRACT (`pcb_constraints.json`) ---
    let want_ecad = cfg.emit_ecad.unwrap_or(true);
    let ecad_out_path = work_dir.join(format!("pcb_constraints{depth_tag}.json"));
    let has_pcb = solved_tree.parts.iter().any(|p| {
        p.material_class == bluedraft_engine::schema::MaterialClass::PcbFr4
            || p.ecad_source.is_some()
    });
    let mut ecad_contract_hash = String::new();
    if want_ecad && has_pcb {
        let mut eh = Sha256::new();
        eh.update(b"ecad_v1:");
        eh.update(solve_hash.as_bytes());
        if root_glb_path.exists() {
            hash_file_into(&mut eh, &root_glb_path)?;
        }
        ecad_contract_hash = eh.finish_hex();
        let t0 = Instant::now();
        if !opts.force
            && cache.stages.get("emit_ecad").map(String::as_str) == Some(&ecad_contract_hash)
            && ecad_out_path.exists()
        {
            stages.push(StageResult {
                stage: "emit_ecad".to_string(),
                status: "cached".to_string(),
                duration_ms: 0,
                hash: short_hash(&ecad_contract_hash),
                output: rel_str(&work_dir, &ecad_out_path),
                detail: "unchanged board contract".to_string(),
            });
        } else if opts.dry_run {
            stages.push(StageResult {
                stage: "emit_ecad".to_string(),
                status: "would_rebuild".to_string(),
                duration_ms: 0,
                hash: short_hash(&ecad_contract_hash),
                output: rel_str(&work_dir, &ecad_out_path),
                detail: "would emit pcb_constraints.json".to_string(),
            });
        } else {
            let glb_opt = root_glb_path.exists().then_some(root_glb_path.as_path());
            let rep = emit_ecad_constraints(&solved_tree, glb_opt)?;
            fs::write(&ecad_out_path, serde_json::to_string_pretty(&rep)?)?;
            cache
                .stages
                .insert("emit_ecad".to_string(), ecad_contract_hash.clone());
            stages.push(StageResult {
                stage: "emit_ecad".to_string(),
                status: "rebuilt".to_string(),
                duration_ms: t0.elapsed().as_millis() as u64,
                hash: short_hash(&ecad_contract_hash),
                output: rel_str(&work_dir, &ecad_out_path),
                detail: format!("{} PCB board contract(s) emitted", rep.boards.len()),
            });
        }
    } else {
        stages.push(StageResult {
            stage: "emit_ecad".to_string(),
            status: "skipped".to_string(),
            duration_ms: 0,
            hash: "-".to_string(),
            output: None,
            detail: "no pcb_fr4 boards in blueprint".to_string(),
        });
    }

    // --- STAGE 4: OPTIONAL HEADLESS CODE-FIRST ECAD + AUTOROUTING (`bluedraft-ecad`) ---
    let mut active_ecad_glbs: Vec<(String, PathBuf)> = Vec::new();
    let ecad_parts: Vec<(String, PathBuf)> = if opts.max_depth != Some(0) {
        spec.parts
            .iter()
            .filter(|p| p.detail_level != DetailLevel::Proxy)
            .filter_map(|p| {
                p.ecad_source
                    .as_ref()
                    .map(|src| (p.id.clone(), work_dir.join(src)))
            })
            .collect()
    } else {
        Vec::new()
    };

    if !ecad_parts.is_empty() {
        let runner = resolve_ecad_runner(&work_dir, cfg.ecad_runner.as_deref());
        let ecad_report_path = work_dir.join("ecad_report.json");
        let ecad_strict = cfg.ecad_strict.unwrap_or(opts.strict);
        for (board_id, src_path) in &ecad_parts {
            if !src_path.exists() {
                bail!(
                    "ecad_source {:?} for board {:?} not found",
                    src_path,
                    board_id
                );
            }
            let board_out_dir = work_dir.join("ecad").join(board_id);
            let board_glb_path = board_out_dir.join("routed_board.glb");
            let stage_key = format!("ecad:{board_id}");

            let mut eh = Sha256::new();
            eh.update(b"ecad_build_v1:");
            eh.update(ecad_contract_hash.as_bytes());
            hash_file_into(&mut eh, src_path)?;
            if ecad_out_path.exists() {
                hash_file_into(&mut eh, &ecad_out_path)?;
            }
            if let Some(ref rpath) = runner {
                if rpath.is_file() {
                    let _ = hash_file_into(&mut eh, rpath);
                }
            }
            let ehash = eh.finish_hex();
            let t0 = Instant::now();

            if !opts.force
                && cache.stages.get(&stage_key).map(String::as_str) == Some(&ehash)
                && board_glb_path.exists()
                && ecad_report_path.exists()
            {
                stages.push(StageResult {
                    stage: stage_key,
                    status: "cached".to_string(),
                    duration_ms: 0,
                    hash: short_hash(&ehash),
                    output: rel_str(&work_dir, &board_glb_path),
                    detail: "unchanged ECAD circuit & constraints".to_string(),
                });
                active_ecad_glbs.push((board_id.clone(), board_glb_path));
            } else if opts.dry_run {
                stages.push(StageResult {
                    stage: stage_key,
                    status: "would_rebuild".to_string(),
                    duration_ms: 0,
                    hash: short_hash(&ehash),
                    output: rel_str(&work_dir, &board_glb_path),
                    detail: format!(
                        "would autoroute & DRC {:?}",
                        src_path.file_name().unwrap_or_default()
                    ),
                });
            } else {
                let Some(ref rpath) = runner else {
                    bail!(
                        "part {:?} declares ecad_source {:?}, but no ECAD runner found (install `bluedraft-ecad` or set [build].ecad_runner)",
                        board_id,
                        src_path
                    );
                };
                let mut cmd = if rpath.extension().and_then(|e| e.to_str()) == Some("mjs")
                    || rpath.extension().and_then(|e| e.to_str()) == Some("js")
                {
                    let mut c = Command::new("node");
                    c.arg(rpath);
                    c
                } else {
                    Command::new(rpath)
                };
                cmd.arg("--constraints")
                    .arg(&ecad_out_path)
                    .arg("--board")
                    .arg(board_id)
                    .arg("--source")
                    .arg(src_path)
                    .arg("--out-dir")
                    .arg(&board_out_dir)
                    .arg("--report")
                    .arg(&ecad_report_path)
                    .current_dir(&work_dir);
                if ecad_strict {
                    cmd.arg("--strict");
                }
                let out = cmd.output().with_context(|| {
                    format!("running ECAD runner {:?} for board {:?}", rpath, board_id)
                })?;
                if !out.status.success() {
                    bail!(
                        "ECAD build failed for {:?}:\n{}\n{}",
                        board_id,
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                }
                let mut detail = "routed PCB + DRC + Gerbers".to_string();
                if let Ok(raw_rep) = fs::read_to_string(&ecad_report_path) {
                    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw_rep) {
                        if let Some(b) =
                            v.get("boards").and_then(|x| x.as_array()).and_then(|arr| {
                                arr.iter().find(|item| {
                                    item.get("board_id").and_then(|s| s.as_str())
                                        == Some(board_id.as_str())
                                })
                            })
                        {
                            let oracle = b.get("oracle").and_then(|x| x.as_str()).unwrap_or("ecad");
                            let drc_e = b.get("drc_errors").and_then(|x| x.as_u64()).unwrap_or(0);
                            let unconn = b
                                .get("unconnected_items")
                                .and_then(|x| x.as_u64())
                                .unwrap_or(0);
                            let tracks = b.get("track_count").and_then(|x| x.as_u64()).unwrap_or(0);
                            let vias = b.get("via_count").and_then(|x| x.as_u64()).unwrap_or(0);
                            let comps = b
                                .get("component_count")
                                .and_then(|x| x.as_u64())
                                .unwrap_or(0);
                            detail = format!(
                                "{oracle}: {comps} parts, {tracks} tracks, {vias} vias, DRC={drc_e} err, unconn={unconn}"
                            );
                        }
                    }
                }
                cache.stages.insert(stage_key.clone(), ehash.clone());
                stages.push(StageResult {
                    stage: stage_key,
                    status: "rebuilt".to_string(),
                    duration_ms: t0.elapsed().as_millis() as u64,
                    hash: short_hash(&ehash),
                    output: rel_str(&work_dir, &board_glb_path),
                    detail,
                });
                active_ecad_glbs.push((board_id.clone(), board_glb_path));
            }
        }
    }

    // --- STAGE 5: ASSEMBLE ---
    let raw_glb_path = work_dir.join(format!("{out_stem}_raw.glb"));
    let mut asm_h = Sha256::new();
    asm_h.update(solve_hash.as_bytes());
    if root_glb_path.exists() {
        hash_file_into(&mut asm_h, &root_glb_path)?;
    }
    for (_, _, cgl) in sculta_jobs
        .iter()
        .skip(if root_sculta.is_some() { 1 } else { 0 })
    {
        if cgl.exists() {
            hash_file_into(&mut asm_h, cgl)?;
        }
    }
    for (_, egl) in &active_ecad_glbs {
        if egl.exists() {
            hash_file_into(&mut asm_h, egl)?;
        }
    }
    let asm_hash = asm_h.finish_hex();

    if !root_glb_path.exists() && !raw_glb_path.exists() {
        bail!(
            "root GLB {:?} not found (no .sculta compiled and no prebuilt *_raw.glb)",
            root_glb_path
        );
    }

    let t0 = Instant::now();
    if !opts.force
        && cache.stages.get("assemble").map(String::as_str) == Some(&asm_hash)
        && raw_glb_path.exists()
    {
        stages.push(StageResult {
            stage: "assemble".to_string(),
            status: "cached".to_string(),
            duration_ms: 0,
            hash: short_hash(&asm_hash),
            output: rel_str(&work_dir, &raw_glb_path),
            detail: "unchanged assembly inputs".to_string(),
        });
    } else if opts.dry_run {
        stages.push(StageResult {
            stage: "assemble".to_string(),
            status: "would_rebuild".to_string(),
            duration_ms: 0,
            hash: short_hash(&asm_hash),
            output: rel_str(&work_dir, &raw_glb_path),
            detail: "would assemble child & ECAD GLBs into raw GLB".to_string(),
        });
    } else if root_glb_path.exists() {
        let overrides = BTreeMap::new();
        let rep = assemble_glbs_at_depth(
            &spec_abs,
            &root_glb_path,
            &overrides,
            &raw_glb_path,
            opts.max_depth,
            opts.emit_proxies,
        )?;
        cache
            .stages
            .insert("assemble".to_string(), asm_hash.clone());
        stages.push(StageResult {
            stage: "assemble".to_string(),
            status: "rebuilt".to_string(),
            duration_ms: t0.elapsed().as_millis() as u64,
            hash: short_hash(&asm_hash),
            output: rel_str(&work_dir, &raw_glb_path),
            detail: format!(
                "{} child(ren) mounted, {} proxy(s) synthesized, {} meshes",
                rep.children_mounted.len(),
                rep.proxies_synthesized.len(),
                rep.total_meshes
            ),
        });
    }

    // --- STAGE 5: VERIFY-GEO ---
    let vgeo_path = work_dir.join(format!("verify_geo{depth_tag}.json"));
    let mut gh = Sha256::new();
    gh.update(format!("vgeo:steps={}:", opts.sweep_steps).as_bytes());
    gh.update(solve_hash.as_bytes());
    if raw_glb_path.exists() {
        hash_file_into(&mut gh, &raw_glb_path)?;
    }
    let geo_hash = gh.finish_hex();
    let t0 = Instant::now();
    if !opts.force
        && cache.stages.get("verify_geo").map(String::as_str) == Some(&geo_hash)
        && vgeo_path.exists()
    {
        stages.push(StageResult {
            stage: "verify_geo".to_string(),
            status: "cached".to_string(),
            duration_ms: 0,
            hash: short_hash(&geo_hash),
            output: Some("verify_geo.json".to_string()),
            detail: "cached PASS".to_string(),
        });
    } else if opts.dry_run {
        stages.push(StageResult {
            stage: "verify_geo".to_string(),
            status: "would_rebuild".to_string(),
            duration_ms: 0,
            hash: short_hash(&geo_hash),
            output: Some("verify_geo.json".to_string()),
            detail: format!("would verify geometry (sweep_steps={})", opts.sweep_steps),
        });
    } else {
        let rep = verify_geometry(&raw_glb_path, &solved_tree, &[], None, opts.sweep_steps)?;
        fs::write(&vgeo_path, serde_json::to_string_pretty(&rep)?)?;
        if !rep.passed || (opts.strict && rep.p1_count > 0) {
            bail!(
                "verify-geo failed (P0={}, P1={}); see {:?}",
                rep.p0_count,
                rep.p1_count,
                vgeo_path
            );
        }
        cache
            .stages
            .insert("verify_geo".to_string(), geo_hash.clone());
        stages.push(StageResult {
            stage: "verify_geo".to_string(),
            status: "rebuilt".to_string(),
            duration_ms: t0.elapsed().as_millis() as u64,
            hash: short_hash(&geo_hash),
            output: Some("verify_geo.json".to_string()),
            detail: format!(
                "{}/{} watertight, {} tris, P0={} P1={}",
                rep.watertight_meshes, rep.mesh_count, rep.total_tris, rep.p0_count, rep.p1_count
            ),
        });
    }

    // --- STAGE 6: PURE-RUST DFM ---
    let dfm_path = work_dir.join(format!("dfm_report{depth_tag}.json"));
    if opts.skip_dfm {
        stages.push(StageResult {
            stage: "dfm".to_string(),
            status: "skipped".to_string(),
            duration_ms: 0,
            hash: "-".to_string(),
            output: None,
            detail: "skipped via --skip-dfm".to_string(),
        });
    } else {
        let proc = match opts.dfm_process {
            Some(p) => p,
            None => cfg
                .dfm_process
                .as_deref()
                .map(DfmProcess::parse)
                .transpose()?
                .unwrap_or(DfmProcess::Mold),
        };
        let mut dh = Sha256::new();
        dh.update(format!("dfm_v1:{}:{}:", proc.label(), opts.dfm_heatmap).as_bytes());
        dh.update(geo_hash.as_bytes());
        let dfm_hash = dh.finish_hex();
        let t0 = Instant::now();
        if !opts.force
            && cache.stages.get("dfm").map(String::as_str) == Some(&dfm_hash)
            && dfm_path.exists()
        {
            stages.push(StageResult {
                stage: "dfm".to_string(),
                status: "cached".to_string(),
                duration_ms: 0,
                hash: short_hash(&dfm_hash),
                output: Some("dfm_report.json".to_string()),
                detail: format!("cached ({})", proc.label()),
            });
        } else if opts.dry_run {
            stages.push(StageResult {
                stage: "dfm".to_string(),
                status: "would_rebuild".to_string(),
                duration_ms: 0,
                hash: short_hash(&dfm_hash),
                output: Some("dfm_report.json".to_string()),
                detail: format!("would run {} DFM audit", proc.label()),
            });
        } else {
            let dfm_opts = DfmOptions {
                process: proc,
                include_heatmap: opts.dfm_heatmap,
                ..DfmOptions::default()
            };
            let rep = run_dfm_check(&raw_glb_path, &solved_tree, &dfm_opts)?;
            fs::write(&dfm_path, serde_json::to_string_pretty(&rep)?)?;
            if !rep.passed || (opts.strict_dfm && rep.p1_count > 0) {
                bail!(
                    "dfm failed ({}, P0={}, P1={}); see {:?}",
                    proc.label(),
                    rep.p0_count,
                    rep.p1_count,
                    dfm_path
                );
            }
            cache.stages.insert("dfm".to_string(), dfm_hash.clone());
            stages.push(StageResult {
                stage: "dfm".to_string(),
                status: "rebuilt".to_string(),
                duration_ms: t0.elapsed().as_millis() as u64,
                hash: short_hash(&dfm_hash),
                output: Some("dfm_report.json".to_string()),
                detail: format!(
                    "{}: {} parts, {} bores, P0={} P1={}",
                    proc.label(),
                    rep.parts_analyzed,
                    rep.bore_clearances.len(),
                    rep.p0_count,
                    rep.p1_count
                ),
            });
        }
    }

    // --- STAGE 7: OPTIONAL DECAL GENERATOR ---
    let decal_script = resolve_script(
        &work_dir,
        cfg.decal_script.as_deref(),
        &["make_*_decals.py", "make_decals.py"],
    );
    if let Some(ref ds) = decal_script {
        let mut h = Sha256::new();
        hash_file_into(&mut h, ds)?;
        let dhash = h.finish_hex();
        let t0 = Instant::now();
        if !opts.force && cache.stages.get("decals").map(String::as_str) == Some(&dhash) {
            stages.push(StageResult {
                stage: "decals".to_string(),
                status: "cached".to_string(),
                duration_ms: 0,
                hash: short_hash(&dhash),
                output: Some("decals/".to_string()),
                detail: "unchanged decal script".to_string(),
            });
        } else if opts.dry_run {
            stages.push(StageResult {
                stage: "decals".to_string(),
                status: "would_rebuild".to_string(),
                duration_ms: 0,
                hash: short_hash(&dhash),
                output: Some("decals/".to_string()),
                detail: format!("would run {:?}", ds.file_name().unwrap_or_default()),
            });
        } else {
            let out = Command::new("python3")
                .arg(ds)
                .current_dir(&work_dir)
                .output()
                .with_context(|| format!("running decal script {:?}", ds))?;
            if !out.status.success() {
                bail!(
                    "decal script failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                );
            }
            cache.stages.insert("decals".to_string(), dhash.clone());
            stages.push(StageResult {
                stage: "decals".to_string(),
                status: "rebuilt".to_string(),
                duration_ms: t0.elapsed().as_millis() as u64,
                hash: short_hash(&dhash),
                output: Some("decals/".to_string()),
                detail: "regenerated vector decals".to_string(),
            });
        }
    }

    // --- STAGE 8: OPTIONAL PBR BAKE + POST-BAKE OPTICS ---
    let bake_cfg_path = cfg
        .bake_config
        .as_deref()
        .map(|s| work_dir.join(s))
        .unwrap_or_else(|| work_dir.join("bake_config.json"));
    let baker_script = resolve_baker(&work_dir, cfg.baker_script.as_deref());
    let post_bake = resolve_script(
        &work_dir,
        cfg.post_bake_script.as_deref(),
        &["apply_*_optics.py", "post_bake.py"],
    );
    let baked_glb_path = work_dir.join(format!("{out_stem}_baked.glb"));

    let mut animate_src_glb = raw_glb_path.clone();
    if !opts.skip_bake && bake_cfg_path.exists() {
        let Some(ref bscript) = baker_script else {
            bail!(
                "Bake config at {:?} requires bluedraft-baker. Set BLUEDRAFT_BAKER or put the executable on PATH.",
                bake_cfg_path
            );
        };
        let mut bh = Sha256::new();
        let png = cfg.bake_no_webp.unwrap_or(true);
        bh.update(b"bake_v3:");
        bh.update(&[u8::from(png)]);
        if raw_glb_path.exists() {
            hash_file_into(&mut bh, &raw_glb_path)?;
        }
        hash_file_into(&mut bh, &bake_cfg_path)?;
        for file in baker_inputs(bscript) {
            hash_file_into(&mut bh, &file)?;
        }
        if let Some(ref pb) = post_bake {
            hash_file_into(&mut bh, pb)?;
        }
        // Hash all decal PNGs inside `decals/` if present
        let decals_dir = work_dir.join("decals");
        if decals_dir.is_dir() {
            let mut dfiles: Vec<PathBuf> = fs::read_dir(&decals_dir)?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.is_file())
                .collect();
            dfiles.sort();
            for df in dfiles {
                hash_file_into(&mut bh, &df)?;
            }
        }
        let bake_hash = bh.finish_hex();
        let t0 = Instant::now();
        if !opts.force
            && cache.stages.get("bake").map(String::as_str) == Some(&bake_hash)
            && baked_glb_path.exists()
        {
            stages.push(StageResult {
                stage: "bake".to_string(),
                status: "cached".to_string(),
                duration_ms: 0,
                hash: short_hash(&bake_hash),
                output: rel_str(&work_dir, &baked_glb_path),
                detail: "unchanged raw GLB, bake_config & decals".to_string(),
            });
        } else if opts.dry_run {
            stages.push(StageResult {
                stage: "bake".to_string(),
                status: "would_rebuild".to_string(),
                duration_ms: 0,
                hash: short_hash(&bake_hash),
                output: rel_str(&work_dir, &baked_glb_path),
                detail: "would bake PBR atlas + post-bake optics".to_string(),
            });
        } else {
            let mut cmd = baker_command(bscript);
            cmd.arg("--in")
                .arg(&raw_glb_path)
                .arg("--config")
                .arg(&bake_cfg_path)
                .arg("--out")
                .arg(&baked_glb_path)
                .current_dir(&work_dir);
            if png {
                cmd.arg("--no-webp");
            }
            let out = cmd
                .output()
                .with_context(|| format!("running PBR baker {:?}", bscript))?;
            if !out.status.success() {
                bail!(
                    "PBR baker failed:\n{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            if let Some(ref pb) = post_bake {
                let po = Command::new("python3")
                    .arg(pb)
                    .arg(&baked_glb_path)
                    .current_dir(&work_dir)
                    .output()
                    .with_context(|| format!("running post-bake script {:?}", pb))?;
                if !po.status.success() {
                    bail!(
                        "post-bake script failed: {}",
                        String::from_utf8_lossy(&po.stderr).trim()
                    );
                }
            }
            // Re-attach pre-textured routed ECAD boards straight into baked GLB so copper traces & silkscreen survive untouched!
            for (board_id, eglb) in &active_ecad_glbs {
                if eglb.exists() {
                    merge_world_glb_into_file(&baked_glb_path, eglb, board_id, &baked_glb_path)?;
                }
            }
            cache.stages.insert("bake".to_string(), bake_hash.clone());
            stages.push(StageResult {
                stage: "bake".to_string(),
                status: "rebuilt".to_string(),
                duration_ms: t0.elapsed().as_millis() as u64,
                hash: short_hash(&bake_hash),
                output: rel_str(&work_dir, &baked_glb_path),
                detail: if !active_ecad_glbs.is_empty() {
                    format!(
                        "baked PBR atlas + {} routed ECAD board(s) preserved",
                        active_ecad_glbs.len()
                    )
                } else if post_bake.is_some() {
                    "baked PBR atlas + optical materials".to_string()
                } else {
                    "baked PBR atlas".to_string()
                },
            });
        }
        animate_src_glb = baked_glb_path.clone();
    } else {
        stages.push(StageResult {
            stage: "bake".to_string(),
            status: "skipped".to_string(),
            duration_ms: 0,
            hash: "-".to_string(),
            output: None,
            detail: if opts.skip_bake {
                "skipped via --skip-bake"
            } else {
                "no bake_config.json"
            }
            .to_string(),
        });
    }

    // --- STAGE 9: ANIMATE ---
    let anim_glb_path = work_dir.join(format!("{out_stem}_animated.glb"));
    let mut ah = Sha256::new();
    ah.update(solve_hash.as_bytes());
    if animate_src_glb.exists() {
        hash_file_into(&mut ah, &animate_src_glb)?;
    }
    let anim_hash = ah.finish_hex();
    let t0 = Instant::now();
    if !opts.force
        && cache.stages.get("animate").map(String::as_str) == Some(&anim_hash)
        && anim_glb_path.exists()
    {
        stages.push(StageResult {
            stage: "animate".to_string(),
            status: "cached".to_string(),
            duration_ms: 0,
            hash: short_hash(&anim_hash),
            output: rel_str(&work_dir, &anim_glb_path),
            detail: "unchanged joints & source GLB".to_string(),
        });
    } else if opts.dry_run {
        stages.push(StageResult {
            stage: "animate".to_string(),
            status: "would_rebuild".to_string(),
            duration_ms: 0,
            hash: short_hash(&anim_hash),
            output: rel_str(&work_dir, &anim_glb_path),
            detail: format!("would inject {} joint clips", solved_tree.joints.len()),
        });
    } else {
        let rep = inject_glb_animations(&animate_src_glb, &solved_tree, &anim_glb_path)?;
        cache
            .stages
            .insert("animate".to_string(), anim_hash.clone());
        stages.push(StageResult {
            stage: "animate".to_string(),
            status: "rebuilt".to_string(),
            duration_ms: t0.elapsed().as_millis() as u64,
            hash: short_hash(&anim_hash),
            output: rel_str(&work_dir, &anim_glb_path),
            detail: format!("{} clip(s) injected", rep.clips_injected.len()),
        });
    }

    // --- STAGE 10: VERIFY-TEX + GLTF_VALIDATOR ---
    let vtex_path = work_dir.join(format!("verify_tex{depth_tag}.json"));
    let mut th = Sha256::new();
    th.update(b"vtex_v2:");
    th.update(solve_hash.as_bytes());
    if anim_glb_path.exists() {
        hash_file_into(&mut th, &anim_glb_path)?;
    }
    let tex_hash = th.finish_hex();
    let t0 = Instant::now();
    if !opts.force
        && cache.stages.get("verify_tex").map(String::as_str) == Some(&tex_hash)
        && vtex_path.exists()
    {
        stages.push(StageResult {
            stage: "verify_tex".to_string(),
            status: "cached".to_string(),
            duration_ms: 0,
            hash: short_hash(&tex_hash),
            output: Some("verify_tex.json".to_string()),
            detail: "cached PASS".to_string(),
        });
    } else if opts.dry_run {
        stages.push(StageResult {
            stage: "verify_tex".to_string(),
            status: "would_rebuild".to_string(),
            duration_ms: 0,
            hash: short_hash(&tex_hash),
            output: Some("verify_tex.json".to_string()),
            detail: "would verify textures, macro legibility & gltf_validator".to_string(),
        });
    } else {
        let rep = verify_textures(
            &anim_glb_path,
            &solved_tree,
            &spec.meta.budget,
            &spec.material_rules,
        )?;
        fs::write(&vtex_path, serde_json::to_string_pretty(&rep)?)?;
        if !rep.passed || (opts.strict && rep.p1_count > 0) {
            bail!(
                "verify-tex failed (P0={}, P1={}); see {:?}",
                rep.p0_count,
                rep.p1_count,
                vtex_path
            );
        }
        // Optional Khronos gltf_validator check if available on PATH
        let mut val_note = String::new();
        if let Ok(vo) = Command::new("gltf_validator")
            .arg("-o")
            .arg("-m")
            .arg(&anim_glb_path)
            .output()
        {
            if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&vo.stdout) {
                let errs = val
                    .pointer("/issues/numErrors")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                if errs > 0 {
                    bail!(
                        "gltf_validator reported {errs} error(s) on {:?}",
                        anim_glb_path
                    );
                }
                val_note = ", gltf_validator=0 err".to_string();
            }
        }
        cache
            .stages
            .insert("verify_tex".to_string(), tex_hash.clone());
        stages.push(StageResult {
            stage: "verify_tex".to_string(),
            status: "rebuilt".to_string(),
            duration_ms: t0.elapsed().as_millis() as u64,
            hash: short_hash(&tex_hash),
            output: Some("verify_tex.json".to_string()),
            detail: format!(
                "VRAM={:.1}MB, ratio={:.2}x, P0={} P1={}{}",
                rep.estimated_vram_mb,
                rep.texel_density_ratio.unwrap_or(1.0),
                rep.p0_count,
                rep.p1_count,
                val_note
            ),
        });
    }

    if !opts.dry_run {
        save_cache(&cache_path, &cache)?;
    }

    let rebuilt_stages = stages.iter().filter(|s| s.status == "rebuilt").count();
    let cached_stages = stages.iter().filter(|s| s.status == "cached").count();
    let skipped_stages = stages.iter().filter(|s| s.status == "skipped").count();

    Ok(BuildReport {
        schema_version: "bluedraft.build.v1".to_string(),
        spec_path: spec_path.display().to_string(),
        blueprint_name: solved_tree.name.clone(),
        dry_run: opts.dry_run,
        passed: true,
        total_duration_ms: t_total.elapsed().as_millis() as u64,
        rebuilt_stages,
        cached_stages,
        skipped_stages,
        stages,
        final_glb: rel_str(&work_dir, &anim_glb_path),
    })
}

fn resolve_root_sculta(dir: &Path, stem: &str, cfg: &BuildPipelineSpec) -> Option<PathBuf> {
    if let Some(ref p) = cfg.root_sculta {
        let cand = dir.join(p);
        if cand.exists() {
            return Some(cand);
        }
    }
    for name in [
        format!("{stem}_root.sculta"),
        format!("{stem}_chassis.sculta"),
        format!("{stem}.sculta"),
        "root.sculta".to_string(),
    ] {
        let cand = dir.join(name);
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

fn resolve_script(dir: &Path, explicit: Option<&str>, patterns: &[&str]) -> Option<PathBuf> {
    if let Some(p) = explicit {
        let cand = dir.join(p);
        if cand.exists() {
            return Some(cand);
        }
    }
    let entries = fs::read_dir(dir).ok()?;
    let mut names: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.is_file())
        .collect();
    names.sort();
    for pat in patterns {
        for p in &names {
            if let Some(fnm) = p.file_name().and_then(|s| s.to_str()) {
                if bluedraft_engine::mesh::glob_matches(pat, fnm) {
                    return Some(p.clone());
                }
            }
        }
    }
    None
}

fn rel_str(base: &Path, p: &Path) -> Option<String> {
    Some(p.strip_prefix(base).unwrap_or(p).display().to_string())
}

fn load_cache(path: &Path) -> BuildCacheFile {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<BuildCacheFile>(&s).ok())
        .unwrap_or(BuildCacheFile {
            version: 1,
            stages: BTreeMap::new(),
        })
}

fn save_cache(path: &Path, cache: &BuildCacheFile) -> Result<()> {
    let body = serde_json::to_string_pretty(cache)?;
    fs::write(path, body).map_err(|e| anyhow!("writing build cache {:?}: {e}", path))
}

fn hash_file_into(h: &mut Sha256, path: &Path) -> Result<()> {
    let bytes = fs::read(path).with_context(|| format!("hashing {:?}", path))?;
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(&bytes);
    Ok(())
}

fn short_hash(hex: &str) -> String {
    hex.chars().take(12).collect()
}
