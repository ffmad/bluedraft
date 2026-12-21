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
//!  10. `verify_geo_final` when animation or baking changes the GLB bytes
//!  11. `verify_tex` + `gltf_validator` -> macro texel density, PBR calibration & Khronos 0-error check
//!
//! Uses an embedded zero-dependency pure-Rust SHA-256 hasher persisted in `.bluedraft_cache.json`.

use anyhow::{anyhow, bail, Context, Result};
use bluedraft_engine::animate::inject_glb_with_ink;
use bluedraft_engine::dfm::{run_dfm_check_meshes, DfmOptions, DfmProcess};
use bluedraft_engine::ecad::emit_ecad_constraints;
use bluedraft_engine::emit::{emit_blueprint_svg, emit_blueprint_svg_with_mass, emit_sculta_params};
use bluedraft_engine::hierarchy::{
    assemble_glbs_at_depth, merge_world_glb_into_file, solve_blueprint_tree_at_depth,
    solve_recursive_at_depth,
};
use bluedraft_engine::mesh::{glob_matches, LoadedGlbScene};
use bluedraft_engine::schema::BuildPipelineSpec;
use bluedraft_engine::solve::{solve_blueprint, SolvedBlueprint};
use bluedraft_engine::verify_cache::VerifyMeshCache;
use bluedraft_engine::verify_geo::{verify_geometry_scene, GeoDefect, GeoVerifyReport};
use bluedraft_engine::verify_mech::{verify_mechanics_meshes, MechVerifyReport};
use bluedraft_engine::verify_tex::verify_textures_with_options;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct BuildOptions {
    pub interpretation: Option<PathBuf>,
    /// Optional explicit `bluedraft.evidence.v1` ledger override (auto-loads root `[meta].evidence` when omitted).
    pub evidence: Option<PathBuf>,
    pub force: bool,
    pub dry_run: bool,
    /// Reject external project hooks and unsupported operations before writing any outputs.
    pub native_only: bool,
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
    /// Automatically sync literal numeric `size = [x, y, z]` fields in `.bp.toml` when compiled sub-parts drift > 0.6 units.
    pub sync_bounds: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            interpretation: None,
            evidence: None,
            force: false,
            dry_run: false,
            native_only: false,
            skip_bake: false,
            skip_dfm: false,
            strict: false,
            strict_dfm: false,
            sweep_steps: 36,
            dfm_process: None,
            dfm_heatmap: false,
            max_depth: None,
            emit_proxies: true,
            sync_bounds: false,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub synced_bounds: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct BuildCacheFile {
    version: u32,
    stages: BTreeMap<String, String>,
}

mod atlas_store;
mod bake_cache;
mod geometry_cache;
mod preflight;
pub use preflight::{preflight, Diagnostic, GeometryInput, PreflightReport};

use bluedraft_project::digest::Sha256;
pub use bluedraft_project::{bind_sculta, sha256_hex};
use bluedraft_toolchain::{baker_command, baker_inputs};

/// Run the full incremental content-hashed BlueDraft build DAG on `spec_path`.
pub fn run_build_pipeline(spec_path: &Path, opts: &BuildOptions) -> Result<BuildReport> {
    run_build_observed(spec_path, opts, |_, _, _| {})
}

/// Publish completed root artifacts at their commit points. The observer must
/// snapshot bytes before returning. Later steps can legitimately rewrite bounds.
/// This does not change cache decisions or expose partial child coordinate spaces.
pub fn run_build_observed(
    spec_path: &Path,
    opts: &BuildOptions,
    mut observe: impl FnMut(&str, &Path, &str),
) -> Result<BuildReport> {
    let t_total = Instant::now();
    let spec_abs = fs::canonicalize(spec_path).unwrap_or_else(|_| spec_path.to_path_buf());
    let work_dir = spec_abs
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let (inputs, spec) = preflight::Inputs::checked(&spec_abs, opts)?;
    let cfg = spec.build.clone().unwrap_or_default();
    let depth_tag = inputs.depth_tag;
    let out_stem = inputs.out_stem;
    let child_specs = inputs.child_specs;
    let root_glb_path = inputs.root_glb;
    let bound_evidence_sha = inputs.evidence.as_ref().map(|e| e.sha256.clone());
    let reference_intent_sha = inputs.reference_intent.as_ref().map(|r| r.sha256.clone());

    // Preflight stays read-only. Once a build starts, never expose a report
    // from a previous model for a stage this build did not reach.
    let mut reports = PendingReports::new(&work_dir, &depth_tag, opts.dry_run);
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

    let mut policy = format!(
        "assembly-mass-v3-sweep-v4:{}:{:?}:{}:{}:{}:{}:{}:{:?}:{}",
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
    if spec.layout.is_some() {
        policy.push_str(":layout-v3");
    }
    if cache.stages.get("policy") != Some(&policy) {
        // The recipe hash contains the bound dimensions, sources, destination
        // and imports. Changing verification settings does not change the mesh.
        cache.stages.retain(|k, _| k.starts_with("sculta:"));
        cache.stages.insert("policy".into(), policy.clone());
    }
    // --- STAGE 1: SOLVE (+ RECURSIVE) ---
    let mut solve_hasher = Sha256::new();
    solve_hasher.update(policy.as_bytes());
    solve_hasher
        .update(format!("depth={:?}:proxies={}:", opts.max_depth, opts.emit_proxies).as_bytes());
    hash_file_into(&mut solve_hasher, &spec_abs)?;
    if let Some(ev_sha) = &bound_evidence_sha {
        solve_hasher.update(b"evidence:");
        solve_hasher.update(ev_sha.as_bytes());
    }
    if let Some(ri_sha) = &reference_intent_sha {
        solve_hasher.update(b"reference_intent:");
        solve_hasher.update(ri_sha.as_bytes());
    }
    for cp in &child_specs {
        if cp.exists() {
            hash_file_into(&mut solve_hasher, cp)?;
        }
    }
    let mut solve_hash = solve_hasher.finish_hex();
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
    let mut solved_tree = solve_blueprint_tree_at_depth(&spec_abs, opts.max_depth)?;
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
            let rec = match inputs.contracts {
                Some(rec) => rec,
                None => solve_recursive_at_depth(&spec_abs, opts.max_depth)?,
            };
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

    if let Some(s) = stages.last().filter(|_| !opts.dry_run) {
        observe("solve", &bp_json_path, &s.status);
    }

    // --- STAGE 2: PARALLEL SCULTA COMPILE (ROOT + CHILDREN) ---
    struct TempRecipes(Vec<PathBuf>);
    impl Drop for TempRecipes {
        fn drop(&mut self) {
            for path in &self.0 {
                let _ = fs::remove_file(path);
            }
        }
    }
    let mut temp_recipes = TempRecipes(Vec::new());
    let mut dirty_sculta = Vec::new();
    let cache_root = std::env::var_os("BLUEDRAFT_GEOMETRY_CACHE")
        .map(PathBuf::from)
        .filter(|dir| opts.native_only && dir.is_absolute());
    // A Studio session may require fresh assembly and verification on every
    // turn while retaining only trusted, self-contained Sculta outputs.
    let session_geometry = cache_root.as_ref().is_some_and(|dir| {
        dir == &work_dir.join(".studio-geometry")
            && std::env::var_os("BLUEDRAFT_REUSE_SESSION_GEOMETRY").as_deref()
                == Some(std::ffi::OsStr::new("1"))
    });
    let compiler = (!inputs.recipes.is_empty())
        .then(geometry_cache::compiler_id)
        .flatten();
    for job in &inputs.recipes {
        let (stage_key, sc_path, out_glb) = (&job.key, &job.path, &job.output);
        let mut h = Sha256::new();
        // Dimensions are part of the bound text. Unrelated blueprint edits
        // should not trigger a fresh compile of every geometry source.
        h.update(b"bound-recipe-v2:");
        if let Some(id) = &compiler {
            h.update(id.as_bytes());
        }
        h.update(job.output.as_os_str().as_encoded_bytes());
        h.update(&(job.source.len() as u64).to_le_bytes());
        h.update(job.source.as_bytes());
        for path in &job.imports {
            hash_file_into(&mut h, path)?;
        }
        let hhex = h.finish_hex();
        let entry = cache_root
            .as_deref()
            .zip(compiler.as_deref())
            .filter(|_| job.imports.is_empty())
            .map(|(root, id)| geometry_cache::entry(root, id, &job.source));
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
            if (!opts.force || session_geometry)
                && entry
                    .as_ref()
                    .is_some_and(|p| geometry_cache::restore(p, out_glb))
            {
                stages.push(StageResult {
                    stage: stage_key.clone(),
                    status: "cached".to_owned(),
                    duration_ms: 0,
                    hash: short_hash(&hhex),
                    output: rel_str(&work_dir, out_glb),
                    detail: "restored compiled native geometry".to_owned(),
                });
                cache.stages.insert(stage_key.clone(), hhex);
                continue;
            }
            let input = if job.generated {
                let generated = sc_path.with_extension(format!(
                    "{}.{}.bound.sculta",
                    std::process::id(),
                    temp_recipes.0.len()
                ));
                let mut file = fs::File::create_new(&generated)?;
                temp_recipes.0.push(generated.clone());
                std::io::Write::write_all(&mut file, job.source.as_bytes())?;
                generated
            } else {
                sc_path.clone()
            };
            dirty_sculta.push((job, input, hhex, entry));
        }
    }

    if !dirty_sculta.is_empty() {
        let results: Vec<Result<(String, String, StageResult)>> = std::thread::scope(|s| {
            let handles: Vec<_> = dirty_sculta
                .iter()
                .map(|(job, sc_path, hhex, entry)| {
                    let (key, out_glb) = (&job.key, &job.output);
                    let wd = work_dir.clone();
                    s.spawn(move || {
                        let ts = Instant::now();
                        let out = Command::new("sculta")
                            .current_dir(&job.base)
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
                        if let Some(path) = entry {
                            // A read-only or full cache never blocks production.
                            let _ = geometry_cache::store(path, out_glb);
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

    checkpoint(&cache_path, &cache, &stages, opts.dry_run, "sculta:")?;
    if let Some(s) = stages.iter().find(|s| s.stage == "sculta:root") {
        if !opts.dry_run && s.status != "skipped" && root_glb_path.is_file() {
            observe("shell", &root_glb_path, &s.status);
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
    let ecad_parts = inputs.ecad_parts;
    if !ecad_parts.is_empty() {
        let runner = inputs.runner;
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
    // Include supplied child GLBs as well as freshly compiled outputs.
    for cgl in &inputs.child_glbs {
        if cgl.is_file() {
            hash_file_into(&mut asm_h, cgl)?;
        }
    }
    for (_, egl) in &active_ecad_glbs {
        if egl.exists() {
            hash_file_into(&mut asm_h, egl)?;
        }
    }
    let asm_hash = asm_h.finish_hex();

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
    } else {
        bail!("Missing assembly input {:?}", root_glb_path);
    }

    checkpoint(&cache_path, &cache, &stages, opts.dry_run, "assemble")?;
    if let Some(s) = stages.last() {
        if !opts.dry_run && s.status != "skipped" && raw_glb_path.is_file() {
            observe("assembly", &raw_glb_path, &s.status);
        }
    }

    let mut shared_scene: Option<LoadedGlbScene> = None;
    let mut synced_bounds: Vec<String> = Vec::new();
    let bp_scale_from_m = 1.0 / solved_tree.units.to_meters();
    if opts.sync_bounds && !opts.dry_run && raw_glb_path.exists() {
        shared_scene = Some(LoadedGlbScene::load(&raw_glb_path, bp_scale_from_m)?);
        let synced = sync_blueprint_literal_bounds(
            &spec_abs,
            shared_scene.as_ref().unwrap(),
            &solved_tree,
        )?;
        if !synced.is_empty() {
            let count = synced.len();
            synced_bounds = synced;
            let reloaded_spec = bluedraft_engine::schema::parse_blueprint_toml(&fs::read_to_string(&spec_abs)?)?;
            let reloaded_root = solve_blueprint(&reloaded_spec)?;
            solved_tree = solve_blueprint_tree_at_depth(&spec_abs, opts.max_depth)?;
            // Recompute solve_hash against the rewritten blueprint(s) so downstream stages
            // never reuse the pre-sync hash.
            let mut sh2 = Sha256::new();
            sh2.update(format!("solve_v3:depth={:?}:", opts.max_depth).as_bytes());
            hash_file_into(&mut sh2, &spec_abs)?;
            for cp in &child_specs {
                if cp.exists() {
                    hash_file_into(&mut sh2, cp)?;
                }
            }
            solve_hash = sh2.finish_hex();
            fs::write(&bp_json_path, serde_json::to_string_pretty(&solved_tree)?)?;
            fs::write(&bp_svg_path, emit_blueprint_svg(&solved_tree))?;
            fs::write(&solved_sculta_path, emit_sculta_params(&reloaded_root))?;
            if !child_specs.is_empty() {
                let rec = solve_recursive_at_depth(&spec_abs, opts.max_depth)?;
                fs::write(&rec_report_path, serde_json::to_string_pretty(&rec)?)?;
            }
            cache.stages.insert("solve".to_string(), solve_hash.clone());
            stages.push(StageResult {
                stage: "sync_bounds".to_string(),
                status: "rebuilt".to_string(),
                duration_ms: 0,
                hash: short_hash(&solve_hash),
                output: rel_str(&work_dir, &spec_abs),
                detail: format!("synced {count} compiled part bound(s) into .bp.toml (re-solved & re-hashed)"),
            });
        }
    }

    // --- STAGE 5: VERIFY-GEO ---
    let vgeo_path = work_dir.join(format!("verify_geo{depth_tag}.json"));
    let mut gh = Sha256::new();
    gh.update(format!("vgeo_v5:steps={}:strict={}:", opts.sweep_steps, opts.strict).as_bytes());
    gh.update(solve_hash.as_bytes());
    let raw_sha = model_digest(&raw_glb_path, opts.dry_run)?;
    gh.update(raw_sha.as_bytes());
    let geo_hash = gh.finish_hex();
    // Parse raw_glb_path ONCE and share TriMeshes (+ BVHs) across verify_geo, dfm, and verify_mech.
    // Reuse content-addressed per-mesh & pairwise verification receipts across incremental edits.
    let verify_cache_path = work_dir.join(".bluedraft_verify_cache.json");
    let mut verify_cache = if opts.force {
        VerifyMeshCache::default()
    } else {
        VerifyMeshCache::load(&verify_cache_path)
    };
    let mut verify_cache_dirty = false;
    let t0 = Instant::now();
    if !opts.force
        && cache.stages.get("verify_geo").map(String::as_str) == Some(&geo_hash)
        && reports.cached(&cache, "verify_geo", &vgeo_path, &raw_sha, &solved_tree.spec_hash).is_some()
    {
        stages.push(StageResult {
            stage: "verify_geo".to_string(),
            status: "cached".to_string(),
            duration_ms: 0,
            hash: short_hash(&geo_hash),
            output: rel_str(&work_dir, &vgeo_path),
            detail: "cached PASS".to_string(),
        });
    } else if opts.dry_run {
        stages.push(StageResult {
            stage: "verify_geo".to_string(),
            status: "would_rebuild".to_string(),
            duration_ms: 0,
            hash: short_hash(&geo_hash),
            output: rel_str(&work_dir, &vgeo_path),
            detail: format!("would verify geometry (sweep_steps={})", opts.sweep_steps),
        });
    } else {
        if shared_scene.is_none() {
            shared_scene = Some(LoadedGlbScene::load(&raw_glb_path, bp_scale_from_m)?);
        }
        let scene_ref = shared_scene.as_ref().unwrap();
        let mut rep = verify_geometry_scene(
            scene_ref,
            &solved_tree,
            &[],
            None,
            opts.sweep_steps,
            Some(&mut verify_cache),
        )?;
        verify_cache_dirty = true;
        require_geometry_coverage(
            &mut rep, &solved_tree, BTreeSet::new(), covered_parts(&solved_tree, scene_ref),
        );
        reports.write(&mut cache, "verify_geo", &vgeo_path, &rep, &raw_sha, &solved_tree.spec_hash)?;
        if !rep.passed || (opts.strict && rep.p1_count > 0) {
            let summary = format_geo_defects(&rep);
            // 1-pass diagnostic batching: also audit raw material/PBR calibration before bailing so
            // callers see both verify-geo and verify-tex defects in a single build turn.
            let mut extra_tex = String::new();
            if let Ok(tex_rep) = verify_textures_with_options(
                &raw_glb_path,
                &solved_tree,
                &spec.meta.budget,
                &spec.material_rules,
                true,
            ) {
                let vtex_path = work_dir.join(format!("verify_tex{depth_tag}.json"));
                reports.write(&mut cache, "verify_tex", &vtex_path, &tex_rep, &raw_sha, &solved_tree.spec_hash)?;
                if !tex_rep.passed || (opts.strict && tex_rep.p1_count > 0) {
                    extra_tex = format!(
                        "\nAlso detected verify-tex defects on raw GLB (P0={}, P1={}); see {:?}\n{}",
                        tex_rep.p0_count,
                        tex_rep.p1_count,
                        vtex_path,
                        format_tex_defects(&tex_rep)
                    );
                }
            }
            bail!(
                "verify-geo failed (P0={}, P1={}); see {:?}\n{}{}",
                rep.p0_count,
                rep.p1_count,
                vgeo_path,
                summary,
                extra_tex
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
            output: rel_str(&work_dir, &vgeo_path),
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
        dh.update(format!("dfm_v2:{}:{}:", proc.label(), opts.dfm_heatmap).as_bytes());
        dh.update(geo_hash.as_bytes());
        let dfm_hash = dh.finish_hex();
        let t0 = Instant::now();
        if !opts.force
            && cache.stages.get("dfm").map(String::as_str) == Some(&dfm_hash)
            && reports.cached(&cache, "dfm", &dfm_path, &raw_sha, &solved_tree.spec_hash).is_some()
        {
            stages.push(StageResult {
                stage: "dfm".to_string(),
                status: "cached".to_string(),
                duration_ms: 0,
                hash: short_hash(&dfm_hash),
                output: rel_str(&work_dir, &dfm_path),
                detail: format!("cached ({})", proc.label()),
            });
        } else if opts.dry_run {
            stages.push(StageResult {
                stage: "dfm".to_string(),
                status: "would_rebuild".to_string(),
                duration_ms: 0,
                hash: short_hash(&dfm_hash),
                output: rel_str(&work_dir, &dfm_path),
                detail: format!("would run {} DFM audit", proc.label()),
            });
        } else {
            let dfm_opts = DfmOptions {
                process: proc,
                include_heatmap: opts.dfm_heatmap,
                ..DfmOptions::default()
            };
            if shared_scene.is_none() {
                shared_scene = Some(LoadedGlbScene::load(&raw_glb_path, bp_scale_from_m)?);
            }
            let scene_ref = shared_scene.as_ref().unwrap();
            let meshes_mm = scene_ref.meshes_at_scale(1000.0);
            let rep = run_dfm_check_meshes(
                &scene_ref.glb_path,
                &scene_ref.glb_sha256,
                meshes_mm.as_ref(),
                &solved_tree,
                &dfm_opts,
                Some(&mut verify_cache),
            )?;
            verify_cache_dirty = true;
            reports.write(&mut cache, "dfm", &dfm_path, &rep, &raw_sha, &solved_tree.spec_hash)?;
            if !rep.passed || (opts.strict_dfm && rep.p1_count > 0) {
                let summary = format_dfm_defects(&rep);
                bail!(
                    "dfm failed ({}, P0={}, P1={}); see {:?}\n{}",
                    proc.label(),
                    rep.p0_count,
                    rep.p1_count,
                    dfm_path,
                    summary
                );
            }
            cache.stages.insert("dfm".to_string(), dfm_hash.clone());
            stages.push(StageResult {
                stage: "dfm".to_string(),
                status: "rebuilt".to_string(),
                duration_ms: t0.elapsed().as_millis() as u64,
                hash: short_hash(&dfm_hash),
                output: rel_str(&work_dir, &dfm_path),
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

    // Lightweight mechanical mass / CoM / articulated tip-over audit (`verify_mech.json`)
    {
        let mech_path = work_dir.join(format!("verify_mech{depth_tag}.json"));
        let mech_hash = sha256_hex(format!("verify_mech_v2:{geo_hash}").as_bytes());
        let t0 = Instant::now();
        let cached = if !opts.force && cache.stages.get("verify_mech") == Some(&mech_hash) {
            reports.cached(&cache, "verify_mech", &mech_path, &raw_sha, &solved_tree.spec_hash)
                .and_then(|value| serde_json::from_value::<MechVerifyReport>(value).ok())
        } else {
            None
        };
        let (status, detail) = if opts.dry_run && cached.is_none() {
            ("would_rebuild", "would compute CoM, mass BOM & articulated tip-over margin".to_string())
        } else {
            let (status, mrep) = if let Some(report) = cached {
                ("cached", report)
            } else {
                if shared_scene.is_none() {
                    shared_scene = Some(LoadedGlbScene::load(&raw_glb_path, bp_scale_from_m)?);
                }
                let scene = shared_scene.as_ref().unwrap();
                if raw_sha.is_empty() || scene.glb_sha256 != raw_sha {
                    bail!("Raw GLB changed during mechanical verification");
                }
                let report = verify_mechanics_meshes(
                    &scene.glb_path,
                    &scene.meshes,
                    solved_tree.units.to_meters(),
                    &solved_tree,
                    2.0,
                ).context("Mechanical verification failed")?;
                reports.write(&mut cache, "verify_mech", &mech_path, &report, &raw_sha, &solved_tree.spec_hash)?;
                cache.stages.insert("verify_mech".into(), mech_hash.clone());
                ("rebuilt", report)
            };
            if !opts.dry_run {
                apply_mechanical_report(&mut solved_tree, &mrep);
                fs::write(&bp_json_path, serde_json::to_string_pretty(&solved_tree)?)?;
                fs::write(
                    &bp_svg_path,
                    emit_blueprint_svg_with_mass(&solved_tree, Some(mrep.total_mass_g)),
                )?;
            }
            (status, format!(
                "mass={:.1}g, min_tip_margin={:.1}mm ({})",
                mrep.total_mass_g, mrep.min_tip_margin_mm,
                if mrep.passed { "stable" } else { "tip-risk" }
            ))
        };
        stages.push(StageResult {
            stage: "verify_mech".into(),
            status: status.into(),
            duration_ms: t0.elapsed().as_millis() as u64,
            hash: short_hash(&mech_hash),
            output: rel_str(&work_dir, &mech_path),
            detail,
        });
    }
    if verify_cache_dirty && !opts.dry_run {
        let _ = verify_cache.save(&verify_cache_path);
    }

    checkpoint(&cache_path, &cache, &stages, opts.dry_run, "verify_geo")?;

    // --- STAGE 7: OPTIONAL DECAL GENERATOR ---
    let decal_script = inputs.decals;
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
    // The in-memory layout recipe owns the bake when no project config is
    // supplied. The native baker expects a path. Avoid writing on preflight,
    // leaking generated config into archives or overwriting any authored file.
    let layout_config = inputs
        .layout_bake
        .as_ref()
        .map(serde_json::to_vec)
        .transpose()?;
    let bake_cfg_path = inputs.bake_config;
    let effective_bake_config: Option<Vec<u8>> = if let Some(ref raw) = layout_config {
        Some(enrich_bake_config_bytes(raw, &solved_tree).unwrap_or_else(|| raw.clone()))
    } else if bake_cfg_path.exists()
        && bake_cfg_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        fs::read(&bake_cfg_path)
            .ok()
            .and_then(|raw| enrich_bake_config_bytes(&raw, &solved_tree))
    } else {
        None
    };
    let baker_script = inputs.baker;
    let post_bake = inputs.post_bake;
    let baked_glb_path = work_dir.join(format!("{out_stem}_baked.glb"));

    let mut animate_src_glb = raw_glb_path.clone();
    if !opts.skip_bake && (effective_bake_config.is_some() || bake_cfg_path.exists()) {
        let Some(ref bscript) = baker_script else {
            bail!(
                "Bake config at {:?} requires bluedraft-baker. Set BLUEDRAFT_BAKER or put the executable on PATH.",
                bake_cfg_path
            );
        };
        let mut bh = Sha256::new();
        let png = cfg.bake_no_webp.unwrap_or(true);
        bh.update(b"bake_v5:");
        bh.update(&[u8::from(png)]);
        if raw_glb_path.exists() {
            hash_file_into(&mut bh, &raw_glb_path)?;
        }
        let cacheable_recipe = bake_cache::hash_recipe(
            &mut bh,
            &work_dir,
            &bake_cfg_path,
            effective_bake_config.as_deref(),
        )?;
        // Includes the resolved executable bytes (also part of each Baker atlas key).
        for file in baker_inputs(bscript) {
            hash_file_into(&mut bh, &file)?;
        }
        if let Some(ref pb) = post_bake {
            hash_file_into(&mut bh, pb)?;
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
                detail: "unchanged raw GLB, material inputs & baker".to_string(),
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
            let bake_cfg_path = if let Some(data) = &effective_bake_config {
                let path = work_dir.join(format!(".layout.{}.bake.json", std::process::id()));
                let mut file = fs::File::create_new(&path)?;
                temp_recipes.0.push(path.clone());
                std::io::Write::write_all(&mut file, data)?;
                path
            } else {
                bake_cfg_path
            };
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
            let store =
                if png && preflight::native_baker(&work_dir, bscript, cfg.baker_script.is_some()) {
                    bake_cache::configure(&mut cmd, &spec_abs, opts.force, cacheable_recipe)
                } else {
                    None
                };
            let out = cmd
                .output()
                .with_context(|| format!("running PBR baker {:?}", bscript))?;
            // Account for any completed atlas writes, even on a later Baker error.
            let pruning = store.map(atlas_store::Store::finish).transpose();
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
            let mut detail = "baked PBR atlas".to_owned();
            if !active_ecad_glbs.is_empty() {
                detail.push_str(&format!(
                    " + {} routed ECAD board(s) preserved",
                    active_ecad_glbs.len()
                ));
            } else if post_bake.is_some() {
                detail.push_str(" + optical materials");
            }
            bake_cache::report(&mut detail, &out.stdout);
            match pruning {
                Ok(Some(1)) => detail.push_str(" (evicted 1 automatic atlas record)"),
                Ok(Some(n)) if n > 1 => {
                    detail.push_str(&format!(" (evicted {n} automatic atlas records)"))
                }
                Err(_) => detail.push_str(" (automatic cache cleanup skipped)"),
                _ => {}
            }
            stages.push(StageResult {
                stage: "bake".to_string(),
                status: "rebuilt".to_string(),
                duration_ms: t0.elapsed().as_millis() as u64,
                hash: short_hash(&bake_hash),
                output: rel_str(&work_dir, &baked_glb_path),
                detail,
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

    checkpoint(&cache_path, &cache, &stages, opts.dry_run, "bake")?;
    if let Some(s) = stages.last() {
        if !opts.dry_run && s.status != "skipped" && s.stage == "bake" && baked_glb_path.is_file() {
            observe("materials", &baked_glb_path, &s.status);
        }
    }

    // --- STAGE 9: ANIMATE ---
    let anim_glb_path = work_dir.join(format!("{out_stem}_animated.glb"));
    let mut ah = Sha256::new();
    ah.update(b"animate_v2:");
    if !cfg.ink.is_empty() {
        ah.update(b"ink_v1:");
        ah.update(&serde_json::to_vec(&cfg.ink)?);
    }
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
        let rep = inject_glb_with_ink(&animate_src_glb, &solved_tree, &anim_glb_path, &cfg.ink)?;
        if !solved_tree.joints.is_empty() && rep.clips_injected.is_empty() {
            let declared: Vec<String> = solved_tree
                .joints
                .iter()
                .map(|j| format!("{} -> {:?}", j.id, j.part_ids))
                .collect();
            bail!(
                "Stage 'animate' injected 0 clips despite {} declared joint(s) ({}). Ensure `bake_config.json` includes `\"split_patterns\": [\"*\"]` when using `\"group_mode\": \"layers\"` so moving part nodes are not collapsed into merged layer blobs.",
                solved_tree.joints.len(),
                declared.join("; ")
            );
        }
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

    checkpoint(&cache_path, &cache, &stages, opts.dry_run, "animate")?;
    if !opts.dry_run && !opts.skip_bake {
        observe("lighting", &animate_src_glb, "preview");
    }

    let final_sha = model_digest(&anim_glb_path, opts.dry_run)?;
    // Check actual triangles on every bound export, including cached builds.
    if !opts.dry_run
        && spec
            .layout
            .as_ref()
            .is_some_and(|l| l.spatial_revision.is_some())
    {
        let start = Instant::now();
        let review = opts
            .interpretation
            .clone()
            .unwrap_or_else(|| work_dir.join("spatial/interpretation.json"));
        let audit = bluedraft_engine::spatial::audit(&review, &spec, &anim_glb_path)?;
        let result = work_dir.join(format!("verify_spatial{depth_tag}.json"));
        reports.write(
            &mut cache, "verify_spatial", &result, &audit, &final_sha, &solved_tree.spec_hash,
        )?;
        if !audit.passed {
            bail!("spatial verification failed: {} missing supports, {} covered openings, {} filled unknowns. See {}",audit.missing_samples,audit.blocked,audit.filled_unknown,result.display());
        }
        stages.push(StageResult {
            stage: "verify_spatial".into(),
            status: "rebuilt".into(),
            duration_ms: start.elapsed().as_millis() as u64,
            hash: short_hash(&audit.revision),
            output: rel_str(&work_dir, &result),
            detail: format!(
                "{} supports, {} open, {} unknown",
                audit.expected_samples, audit.open_checks, audit.unknown_checks
            ),
        });
    }
    // --- STAGE 10: VERIFY-GEO-FINAL ---
    // The raw report can describe the deliverable only for byte-identical files.
    // Run the native verifier on the animated export itself. Atlas merging can
    // erase part identities, making native drift and sweep loops vacuously pass.
    if final_sha != raw_sha {
        let path = work_dir.join(format!("verify_geo_final{depth_tag}.json"));
        let key = sha256_hex(format!("vgeo_final_v1:{geo_hash}:{final_sha}").as_bytes());
        let start = Instant::now();
        let cached = !opts.force
            && cache.stages.get("verify_geo_final") == Some(&key)
            && reports.cached(
                &cache, "verify_geo_final", &path, &final_sha, &solved_tree.spec_hash,
            ).is_some_and(|value| value["passed"] == true);
        let (status, detail) = if cached {
            ("cached", "cached PASS on exact final bytes".to_string())
        } else if opts.dry_run {
            ("would_rebuild", "would verify exported geometry and part coverage".to_string())
        } else {
            if shared_scene.is_none() {
                shared_scene = Some(LoadedGlbScene::load(&raw_glb_path, bp_scale_from_m)?);
            }
            let source = shared_scene.as_ref().unwrap();
            let export = LoadedGlbScene::load(&anim_glb_path, bp_scale_from_m)
                .context("Cannot load final GLB for geometry verification")?;
            if source.glb_sha256 != raw_sha || export.glb_sha256 != final_sha {
                bail!("Model changed before final geometry verification");
            }
            let mut report = verify_geometry_scene(
                &export, &solved_tree, &[], None, opts.sweep_steps, None,
            ).context("Cannot verify final GLB geometry")?;
            require_geometry_coverage(
                &mut report,
                &solved_tree,
                covered_parts(&solved_tree, source),
                covered_parts(&solved_tree, &export),
            );
            if model_digest(&anim_glb_path, false)? != final_sha {
                bail!("Final GLB changed during geometry verification");
            }
            reports.write(
                &mut cache, "verify_geo_final", &path, &report, &final_sha, &solved_tree.spec_hash,
            )?;
            if !report.passed || (opts.strict && report.p1_count > 0) {
                bail!(
                    "verify-geo-final failed (P0={}, P1={}); see {:?}\n{}",
                    report.p0_count, report.p1_count, path, format_geo_defects(&report)
                );
            }
            cache.stages.insert("verify_geo_final".into(), key.clone());
            ("rebuilt", format!(
                "{}/{} watertight, {} tris, P0={} P1={}",
                report.watertight_meshes, report.mesh_count, report.total_tris,
                report.p0_count, report.p1_count
            ))
        };
        stages.push(StageResult {
            stage: "verify_geo_final".into(),
            status: status.into(),
            duration_ms: start.elapsed().as_millis() as u64,
            hash: short_hash(&key),
            output: rel_str(&work_dir, &path),
            detail,
        });
    }
    // --- STAGE 11: VERIFY-TEX + GLTF_VALIDATOR ---
    let vtex_path = work_dir.join(format!("verify_tex{depth_tag}.json"));
    let mut th = Sha256::new();
    th.update(format!("vtex_v6:skip_bake={}:strict={}:", opts.skip_bake, opts.strict).as_bytes());
    th.update(solve_hash.as_bytes());
    th.update(final_sha.as_bytes());
    let tex_hash = th.finish_hex();
    let t0 = Instant::now();
    if !opts.force
        && cache.stages.get("verify_tex").map(String::as_str) == Some(&tex_hash)
        && reports.cached(&cache, "verify_tex", &vtex_path, &final_sha, &solved_tree.spec_hash).is_some()
    {
        stages.push(StageResult {
            stage: "verify_tex".to_string(),
            status: "cached".to_string(),
            duration_ms: 0,
            hash: short_hash(&tex_hash),
            output: rel_str(&work_dir, &vtex_path),
            detail: "cached PASS".to_string(),
        });
    } else if opts.dry_run {
        stages.push(StageResult {
            stage: "verify_tex".to_string(),
            status: "would_rebuild".to_string(),
            duration_ms: 0,
            hash: short_hash(&tex_hash),
            output: rel_str(&work_dir, &vtex_path),
            detail: "would verify textures, macro legibility & gltf_validator".to_string(),
        });
    } else {
        // Both checks read the same finalized GLB. Reap the optional validator
        // even if texture verification fails, before propagating either result.
        let validator = Command::new("gltf_validator")
            .args(["-o", "-m"])
            .arg(&anim_glb_path)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn();
        let textures = verify_textures_with_options(
            &anim_glb_path,
            &solved_tree,
            &spec.meta.budget,
            &spec.material_rules,
            opts.skip_bake,
        );
        let validation = validator.and_then(|child| child.wait_with_output());
        let rep = textures?;
        reports.write(&mut cache, "verify_tex", &vtex_path, &rep, &final_sha, &solved_tree.spec_hash)?;
        if !rep.passed || (opts.strict && rep.p1_count > 0) {
            let summary = format_tex_defects(&rep);
            bail!(
                "verify-tex failed (P0={}, P1={}); see {:?}\n{}",
                rep.p0_count,
                rep.p1_count,
                vtex_path,
                summary
            );
        }
        let val_note = match validation {
            Ok(vo) => validator_result(&vo.stdout, vo.status.success(), &anim_glb_path)?,
            Err(_) => ", gltf_validator unavailable",
        };
        cache
            .stages
            .insert("verify_tex".to_string(), tex_hash.clone());
        stages.push(StageResult {
            stage: "verify_tex".to_string(),
            status: "rebuilt".to_string(),
            duration_ms: t0.elapsed().as_millis() as u64,
            hash: short_hash(&tex_hash),
            output: rel_str(&work_dir, &vtex_path),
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
        synced_bounds,
    })
}

fn covered_parts<'a>(solved: &'a SolvedBlueprint, scene: &LoadedGlbScene) -> BTreeSet<&'a str> {
    solved.parts.iter().filter(|part| {
        scene.meshes.iter().any(|mesh| {
            !mesh.tris.is_empty() && part.mesh_patterns.iter().any(|pattern| {
                glob_matches(pattern, &mesh.node_name) || glob_matches(pattern, &mesh.name)
            })
        })
    }).map(|part| part.id.as_str()).collect()
}

fn require_geometry_coverage<'a>(
    report: &mut GeoVerifyReport,
    solved: &'a SolvedBlueprint,
    mut required: BTreeSet<&'a str>,
    mapped: BTreeSet<&'a str>,
) {
    let mut missing = Vec::new();
    if report.mesh_count == 0 || report.total_tris == 0 {
        missing.push((solved.name.clone(), "No triangle geometry to verify"));
    }
    for joint in &solved.joints {
        required.extend(joint.part_ids.iter().chain(&joint.obstacles).map(String::as_str));
        if !report.sweep_checks.iter().any(|s| {
            s.joint_id == joint.id && s.moving_meshes > 0
                && (joint.obstacles.is_empty() || s.obstacle_meshes > 0)
        }) {
            missing.push((joint.id.clone(), "Cannot verify the declared joint sweep"));
        }
    }
    for id in required.difference(&mapped) {
        missing.push(((*id).to_owned(), "No matching triangles for the required part"));
    }
    for (part, reason) in missing {
        report.passed = false;
        report.p0_count += 1;
        report.defects.push(GeoDefect {
            severity: "P0".into(),
            category: "geometry_coverage".into(),
            part,
            message: reason.into(),
            value: None,
            location: None,
            suggestion: Some(
                "Keep part node names and moving groups separate through the bake and animation stages.".into(),
            ),
        });
    }
}

fn apply_mechanical_report(solved: &mut SolvedBlueprint, report: &MechVerifyReport) {
    let mut masses = BTreeMap::<&str, f64>::new();
    for item in &report.bom {
        *masses.entry(&item.part_id).or_default() += item.mass_g;
    }
    for part in &mut solved.parts {
        if let Some(mass) = masses.get(part.id.as_str()) {
            part.mass_g = (mass * 1000.0).round() / 1000.0;
        }
    }
    // The verifier already rounded millimetres. Keep that precision even for
    // metre blueprints. The remaining blueprint margins use native units.
    let balance = &mut solved.mass_balance;
    balance.total_mass_g = report.total_mass_g;
    balance.worst_open_margin = report.min_tip_margin_mm / solved.units.to_mm();
    balance.stable = report.passed;
}

fn model_digest(path: &Path, dry_run: bool) -> Result<String> {
    if dry_run && !path.exists() {
        return Ok(String::new());
    }
    Ok(sha256_hex(&fs::read(path).with_context(|| format!("reading {:?}", path))?))
}

struct PendingReports {
    pending: BTreeMap<PathBuf, (u64, std::time::SystemTime)>,
}

impl PendingReports {
    fn new(dir: &Path, depth: &str, dry_run: bool) -> Self {
        let pending = ["verify_geo", "verify_geo_final", "verify_mech", "dfm_report", "verify_tex", "verify_spatial"]
            .iter()
            .map(|name| dir.join(format!("{name}{depth}.json")))
            .filter(|path| !dry_run && path.is_file())
            .filter_map(|path| {
                let metadata = fs::metadata(&path).ok()?;
                let version = (metadata.len(), metadata.modified().ok()?);
                Some((path, version))
            })
            .collect();
        Self { pending }
    }

    fn cached(
        &mut self,
        cache: &BuildCacheFile,
        stage: &str,
        path: &Path,
        glb: &str,
        spec: &str,
    ) -> Option<serde_json::Value> {
        let data = fs::read(path).ok()?;
        if glb.is_empty() || cache.stages.get(&format!("report:{stage}"))? != &sha256_hex(&data) {
            return None;
        }
        let value: serde_json::Value = serde_json::from_slice(&data).ok()?;
        if value["glb_sha256"] != glb || value["spec_hash"] != spec {
            return None;
        }
        self.pending.remove(path);
        Some(value)
    }

    fn write(
        &mut self,
        cache: &mut BuildCacheFile,
        stage: &str,
        path: &Path,
        report: &impl Serialize,
        glb: &str,
        spec: &str,
    ) -> Result<()> {
        let mut value = serde_json::to_value(report)?;
        if glb.is_empty() || (value.get("glb_sha256").is_some() && value["glb_sha256"] != glb) {
            bail!("Model changed during {stage}");
        }
        value["glb_sha256"] = glb.into();
        value["spec_hash"] = spec.into();
        let data = serde_json::to_vec_pretty(&value)?;
        fs::write(path, &data)?;
        cache.stages.insert(format!("report:{stage}"), sha256_hex(&data));
        self.pending.remove(path);
        Ok(())
    }
}

impl Drop for PendingReports {
    fn drop(&mut self) {
        for (path, prior) in &self.pending {
            // A concurrent build may have published a newer result.
            let Ok(current) = fs::metadata(path) else { continue };
            if current.len() != prior.0 || current.modified().ok() != Some(prior.1) {
                continue;
            }
            if let Err(error) = fs::remove_file(path) {
                if error.kind() != std::io::ErrorKind::NotFound {
                    eprintln!("Cannot remove outdated verification {}: {error}", path.display());
                }
            }
        }
    }
}

fn format_geo_defects(rep: &bluedraft_engine::verify_geo::GeoVerifyReport) -> String {
    let mut out = String::new();
    for d in rep.defects.iter().take(12) {
        out.push_str(&format!("  [{}] {} ({}): {}\n", d.severity, d.category, d.part, d.message));
        if let Some(ref s) = d.suggestion {
            out.push_str(&format!("       fix: {s}\n"));
        }
    }
    if rep.defects.len() > 12 {
        out.push_str(&format!("  ... (+{} more defects in geometry report)\n", rep.defects.len() - 12));
    }
    out
}

fn format_tex_defects(rep: &bluedraft_engine::verify_tex::TexVerifyReport) -> String {
    let mut out = String::new();
    for d in rep.defects.iter().take(12) {
        out.push_str(&format!("  [{}] {} ({}): {}\n", d.severity, d.category, d.target, d.message));
        if let Some(ref s) = d.suggestion {
            out.push_str(&format!("       fix: {s}\n"));
        }
    }
    if rep.defects.len() > 12 {
        out.push_str(&format!("  ... (+{} more defects in verify_tex.json)\n", rep.defects.len() - 12));
    }
    out
}

fn format_dfm_defects(rep: &bluedraft_engine::dfm::DfmReport) -> String {
    let mut out = String::new();
    for d in rep.defects.iter().take(12) {
        out.push_str(&format!("  [{}] {} ({}): {}\n", d.severity, d.category, d.part, d.message));
    }
    if rep.defects.len() > 12 {
        out.push_str(&format!("  ... (+{} more defects in dfm_report.json)\n", rep.defects.len() - 12));
    }
    out
}

fn resolve_root_sculta(dir: &Path, stem: &str, cfg: &BuildPipelineSpec) -> Option<PathBuf> {
    if let Some(ref p) = cfg.root_sculta {
        return Some(dir.join(p));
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
        return Some(dir.join(p));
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

fn validator_result(stdout: &[u8], success: bool, model: &Path) -> Result<&'static str> {
    let report = serde_json::from_slice::<serde_json::Value>(stdout).ok();
    let errors = report
        .as_ref()
        .and_then(|r| r.pointer("/issues/numErrors"))
        .and_then(|n| n.as_u64());
    match errors {
        Some(0) if success => Ok(", gltf_validator=0 err"),
        Some(n) if n > 0 => bail!("gltf_validator reported {n} error(s) on {:?}", model),
        _ => Ok(", gltf_validator inconclusive"),
    }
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

// Only already completed stages are reusable after an interrupted build.
// Never turn a failed verification or a planned dry run into a cached pass.
fn checkpoint(
    path: &Path,
    cache: &BuildCacheFile,
    stages: &[StageResult],
    dry_run: bool,
    prefix: &str,
) -> Result<()> {
    if dry_run
        || !stages
            .iter()
            .any(|s| s.stage.starts_with(prefix) && s.status == "rebuilt")
    {
        return Ok(());
    }
    let mut partial = cache.clone();
    partial.stages.retain(|key, _| {
        key == "policy"
            || stages
                .iter()
                .any(|s| s.stage == key.strip_prefix("report:").unwrap_or(key) && matches!(s.status.as_str(), "rebuilt" | "cached"))
    });
    save_cache(path, &partial)
}

fn save_cache(path: &Path, cache: &BuildCacheFile) -> Result<()> {
    let body = serde_json::to_string_pretty(cache)?;
    fs::write(path, body).map_err(|e| anyhow!("writing build cache {:?}: {e}", path))
}

fn hex_to_srgb_array(hex: &str) -> Option<serde_json::Value> {
    let h = hex.trim().strip_prefix('#').unwrap_or(hex.trim());
    if h.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&h[0..2], 16).ok()? as f64 / 255.0;
    let g = u8::from_str_radix(&h[2..4], 16).ok()? as f64 / 255.0;
    let b = u8::from_str_radix(&h[4..6], 16).ok()? as f64 / 255.0;
    Some(serde_json::json!([r, g, b]))
}

/// Auto-enrich a JSON bake config with safe blueprint-derived defaults when omitted:
/// - `resolution` / `atlas_groups[].resolution` mapped into `atlas_groups[].size` so the Rust baker honors explicit atlas sizes
/// - `group_mode: "layers"` whenever the blueprint declares joints or parts (preserves part node names through bake for final geometry verification)
/// - `isolated_ao_layers` from `[[joints]]` moving parts (prevents closed lids/cradles from baking dark shadow ghosts)
/// - `env_calibration: 1.0` when neither `preset` nor `env_calibration` is set (preserves explicit metallic factors)
/// - `exclude_from_atlas` unions manual entries with automatic `emissive_led` / `glass_optic` parts
/// - `material_rules` / `materials` alias normalized into `part_styles` when `part_styles` is absent
fn enrich_bake_config_bytes(
    raw: &[u8],
    solved: &bluedraft_engine::solve::SolvedBlueprint,
) -> Option<Vec<u8>> {
    let mut val: serde_json::Value = serde_json::from_slice(raw).ok()?;
    let obj = val.as_object_mut()?;
    let mut changed = false;

    let top_res = obj
        .get("resolution")
        .or_else(|| obj.get("atlas_size"))
        .and_then(|v| v.as_u64())
        .filter(|&n| n >= 64);
    if let Some(groups) = obj.get_mut("atlas_groups").and_then(|v| v.as_array_mut()) {
        for g in groups.iter_mut() {
            if let Some(gobj) = g.as_object_mut() {
                if !gobj.contains_key("size") && !gobj.contains_key("res") {
                    if let Some(res) = gobj
                        .get("resolution")
                        .and_then(|v| v.as_u64())
                        .filter(|&n| n >= 64)
                        .or(top_res)
                    {
                        gobj.insert("size".to_string(), serde_json::json!(res));
                        changed = true;
                    }
                }
            }
        }
    } else if let Some(res) = top_res {
        obj.insert(
            "atlas_groups".to_string(),
            serde_json::json!([{ "name": "main", "size": res }]),
        );
        changed = true;
    }

    if !obj.contains_key("preset")
        && !obj.contains_key("wear")
        && !obj.contains_key("grime")
        && !obj.contains_key("dust")
        && matches!(
            solved.category.to_ascii_lowercase().as_str(),
            "product" | "electronics" | "audio" | "furniture" | "prop" | "appliance" | "instrument" | "wearable"
        )
    {
        obj.insert("preset".to_string(), serde_json::json!("industrial_clean"));
        changed = true;
    }

    if !obj.contains_key("group_mode") && (!solved.joints.is_empty() || !solved.parts.is_empty()) {
        obj.insert("group_mode".to_string(), serde_json::json!("layers"));
        changed = true;
    }

    if obj.get("group_mode").and_then(|v| v.as_str()) == Some("layers")
        && !obj.contains_key("split_patterns")
        && (!solved.joints.is_empty() || !solved.parts.is_empty())
    {
        obj.insert("split_patterns".to_string(), serde_json::json!(["*"]));
        changed = true;
    }

    if !obj.contains_key("interior_layers") {
        let mut interior: Vec<String> = Vec::new();
        for part in &solved.parts {
            if matches!(
                part.role,
                bluedraft_engine::schema::PartRole::Internal
            ) {
                if part.mesh_patterns.is_empty() {
                    if !interior.contains(&part.id) {
                        interior.push(part.id.clone());
                    }
                } else {
                    for pat in &part.mesh_patterns {
                        if !interior.contains(pat) {
                            interior.push(pat.clone());
                        }
                    }
                }
            }
        }
        if !interior.is_empty() {
            obj.insert("interior_layers".to_string(), serde_json::json!(interior));
            changed = true;
        }
    }

    if !obj.contains_key("isolated_ao_layers") && !solved.joints.is_empty() {
        let mut iso: Vec<String> = Vec::new();
        for joint in &solved.joints {
            for pid in &joint.part_ids {
                if let Some(part) = solved.parts.iter().find(|p| p.id == *pid) {
                    if part.mesh_patterns.is_empty() {
                        if !iso.contains(&part.id) {
                            iso.push(part.id.clone());
                        }
                    } else {
                        for pat in &part.mesh_patterns {
                            if !iso.contains(pat) {
                                iso.push(pat.clone());
                            }
                        }
                    }
                } else if !iso.contains(pid) {
                    iso.push(pid.clone());
                }
            }
        }
        if !iso.is_empty() {
            obj.insert("isolated_ao_layers".to_string(), serde_json::json!(iso));
            changed = true;
        }
    }

    if !obj.contains_key("preset") && !obj.contains_key("env_calibration") {
        obj.insert("env_calibration".to_string(), serde_json::json!(1.0));
        changed = true;
    }

    let mut auto_excl: Vec<String> = Vec::new();
    for part in &solved.parts {
        if matches!(
            part.material_class,
            bluedraft_engine::schema::MaterialClass::EmissiveLed
                | bluedraft_engine::schema::MaterialClass::GlassOptic
        ) {
            if part.mesh_patterns.is_empty() {
                if !auto_excl.contains(&part.id) {
                    auto_excl.push(part.id.clone());
                }
            } else {
                for pat in &part.mesh_patterns {
                    if !auto_excl.contains(pat) {
                        auto_excl.push(pat.clone());
                    }
                }
            }
        }
    }
    if !auto_excl.is_empty() {
        match obj.get("exclude_from_atlas") {
            None => {
                obj.insert("exclude_from_atlas".to_string(), serde_json::json!(auto_excl));
                changed = true;
            }
            Some(serde_json::Value::Array(existing_arr)) => {
                let mut merged: Vec<serde_json::Value> = existing_arr.clone();
                let existing_strs: Vec<String> = existing_arr
                    .iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect();
                let mut added = false;
                for pat in auto_excl {
                    let already_covered = existing_strs.iter().any(|ex| {
                        if ex.eq_ignore_ascii_case(&pat) || ex == "*" {
                            return true;
                        }
                        if !pat.contains('*') && !pat.contains('?') {
                            return bluedraft_engine::mesh::glob_matches(ex, &pat);
                        }
                        if ex.starts_with('*') && ex.ends_with('*') && pat.starts_with('*') && pat.ends_with('*') {
                            let core = pat.trim_matches('*');
                            return !core.contains('*')
                                && !core.contains('?')
                                && bluedraft_engine::mesh::glob_matches(ex, core);
                        }
                        false
                    }) || merged
                        .iter()
                        .any(|v| v.as_str().is_some_and(|s| s.eq_ignore_ascii_case(&pat)));
                    if !already_covered {
                        merged.push(serde_json::Value::String(pat));
                        added = true;
                    }
                }
                if added {
                    obj.insert(
                        "exclude_from_atlas".to_string(),
                        serde_json::Value::Array(merged),
                    );
                    changed = true;
                }
            }
            Some(_) => {
                // Leave malformed non-array `exclude_from_atlas` intact so preflight/baker reports it.
            }
        }
    }

    // Auto-route live [[sim.displays]] target_part backing plates into their own lightweight 1024px
    // dedicated "display" atlas group so optical_or_display_in_atlas never fires AND offline static
    // dial decals remain crisp while Exploded View keeps cover glass 100% transparent.
    if let Some(sim) = &solved.sim {
        let excl_list: Vec<String> = obj
            .get("exclude_from_atlas")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let mut display_targets: Vec<String> = Vec::new();
        for disp in &sim.displays {
            let tp = disp.target_part.trim();
            if tp.is_empty() || excl_list.iter().any(|e| e == tp) {
                continue;
            }
            let is_direct = obj
                .get("part_styles")
                .and_then(|v| v.get(tp))
                .and_then(|v| v.get("direct_material"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if is_direct {
                continue;
            }
            let is_optical = solved
                .parts
                .iter()
                .find(|p| p.id == tp)
                .map(|p| {
                    matches!(
                        p.material_class,
                        bluedraft_engine::schema::MaterialClass::GlassOptic
                            | bluedraft_engine::schema::MaterialClass::EmissiveLed
                    )
                })
                .unwrap_or(false);
            if is_optical {
                continue;
            }
            let already_grouped = obj
                .get("atlas_groups")
                .and_then(|v| v.as_array())
                .map(|groups| {
                    groups.iter().any(|g| {
                        g.get("patterns")
                            .and_then(|p| p.as_array())
                            .map(|pats| pats.iter().any(|s| s.as_str() == Some(tp)))
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(false);
            if !already_grouped && !display_targets.iter().any(|d| d == tp) {
                display_targets.push(tp.to_string());
            }
        }
        if !display_targets.is_empty() {
            let mut groups = obj
                .get("atlas_groups")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_else(|| {
                    vec![serde_json::json!({
                        "name": "main",
                        "patterns": ["*"],
                        "size": top_res.unwrap_or(2048)
                    })]
                });
            groups.insert(
                0,
                serde_json::json!({
                    "name": "display",
                    "patterns": display_targets,
                    "res": 1024
                }),
            );
            obj.insert("atlas_groups".to_string(), serde_json::Value::Array(groups));
            changed = true;
        }
    }

    if !obj.contains_key("part_styles") {
        let alias = obj
            .get("material_rules")
            .or_else(|| obj.get("materials"))
            .and_then(|v| v.as_object())
            .cloned();
        if let Some(map) = alias {
            let mut styles = serde_json::Map::new();
            for (k, v) in map {
                if let Some(mut entry) = v.as_object().cloned() {
                    if !entry.contains_key("base_srgb") {
                        if let Some(hex) = entry.get("color").and_then(|c| c.as_str()) {
                            if let Some(rgb) = hex_to_srgb_array(hex) {
                                entry.insert("base_srgb".to_string(), rgb);
                            }
                        }
                    }
                    styles.insert(k, serde_json::Value::Object(entry));
                }
            }
            if !styles.is_empty() {
                obj.insert("part_styles".to_string(), serde_json::Value::Object(styles));
                changed = true;
            }
        }
    }

    if changed {
        serde_json::to_vec_pretty(&val).ok()
    } else {
        None
    }
}

/// Simple exact/wildcard glob match (`*` matches any sequence) without loose substring matching.
fn exact_or_glob_match(pattern: &str, text: &str) -> bool {
    if !pattern.contains('*') {
        return pattern == text;
    }
    let parts: Vec<&str> = pattern.split('*').collect();
    let mut rest = text;
    if let Some(first) = parts.first() {
        if !first.is_empty() {
            let Some(after) = rest.strip_prefix(first) else {
                return false;
            };
            rest = after;
        }
    }
    if let Some(last) = parts.last() {
        if !last.is_empty() {
            let Some(before) = rest.strip_suffix(last) else {
                return false;
            };
            rest = before;
        }
    }
    for mid in parts.iter().skip(1).take(parts.len().saturating_sub(2)) {
        if mid.is_empty() {
            continue;
        }
        let Some(pos) = rest.find(mid) else {
            return false;
        };
        rest = &rest[pos + mid.len()..];
    }
    true
}

/// Format a compiled AABB dimension with unit-appropriate precision so meter-scale specs
/// never lose millimeter accuracy (`1.234 m` stays `1.2340`, never `1.23`).
fn format_bound_for_units(val: f64, units: bluedraft_engine::schema::Units) -> String {
    let decimals = match units {
        bluedraft_engine::schema::Units::Mm => 2,
        bluedraft_engine::schema::Units::Cm => 3,
        bluedraft_engine::schema::Units::M => 5,
    };
    format!("{val:.decimals$}")
}

/// Sync compiled GLB mesh AABB dimensions back into literal 3-number `size = [x, y, z]` fields
/// of `.bp.toml` whenever a part drifts > 0.6 mm (scaled to blueprint units). Preserves
/// parametric expression sizes intact, matches exact part IDs / explicit globs only, and
/// validates the rewritten spec in memory before replacing the file on disk.
fn sync_blueprint_literal_bounds(
    spec_path: &Path,
    scene: &LoadedGlbScene,
    solved: &bluedraft_engine::solve::SolvedBlueprint,
) -> Result<Vec<String>> {
    let raw = fs::read_to_string(spec_path)?;
    // Unit-scaled 0.6 mm tolerance (0.0006 m / units.to_meters()).
    let drift_tol = 0.6e-3_f64 / solved.units.to_meters();
    let mut updates: BTreeMap<String, [f64; 3]> = BTreeMap::new();
    for part in &solved.parts {
        // Only sync leaf parts directly owned by this root blueprint (never shrink parent container
        // slots that wrap a child sub_blueprint envelope, nor child-prefixed descendants).
        if part.instance_path.contains('/') || part.sub_blueprint.is_some() {
            continue;
        }
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        let mut hits = 0usize;
        for m in &scene.meshes {
            let matched = if part.mesh_patterns.is_empty() {
                m.name == part.id || m.node_name == part.id
            } else {
                part.mesh_patterns.iter().any(|pat| {
                    exact_or_glob_match(pat, &m.name) || exact_or_glob_match(pat, &m.node_name)
                })
            };
            if matched {
                hits += 1;
                for i in 0..3 {
                    min[i] = min[i].min(m.aabb.min[i]);
                    max[i] = max[i].max(m.aabb.max[i]);
                }
            }
        }
        if hits == 0 {
            continue;
        }
        let compiled = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        let expected = part.size;
        let max_drift = (0..3)
            .map(|i| (compiled[i] - expected[i]).abs())
            .fold(0.0_f64, f64::max);
        if max_drift > drift_tol {
            updates.insert(part.id.clone(), compiled);
        }
    }
    if updates.is_empty() {
        return Ok(Vec::new());
    }

    let mut out_lines: Vec<String> = Vec::new();
    let mut in_parts = false;
    let mut cur_id: Option<String> = None;
    let mut synced: Vec<String> = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_parts = trimmed == "[[parts]]";
            cur_id = None;
            out_lines.push(line.to_string());
            continue;
        }
        if in_parts {
            if let Some(rest) = trimmed.strip_prefix("id") {
                if let Some(eq) = rest.trim_start().strip_prefix('=') {
                    let val = eq.trim().trim_matches('"').trim_matches('\'');
                    cur_id = Some(val.to_string());
                }
            } else if let Some(ref pid) = cur_id {
                if let Some(comp) = updates.get(pid) {
                    if let Some(rest) = trimmed.strip_prefix("size") {
                        if let Some(eq) = rest.trim_start().strip_prefix('=') {
                            let rhs = eq.split('#').next().unwrap_or("").trim();
                            // Only overwrite literal numeric [a, b, c] arrays — never touch parametric expressions!
                            if rhs.starts_with('[')
                                && rhs.ends_with(']')
                                && !rhs.contains('"')
                                && !rhs.contains('\'')
                            {
                                let indent = &line[..line.len() - line.trim_start().len()];
                                let formatted = format!(
                                    "[{}, {}, {}]",
                                    format_bound_for_units(comp[0], solved.units),
                                    format_bound_for_units(comp[1], solved.units),
                                    format_bound_for_units(comp[2], solved.units),
                                );
                                out_lines.push(format!("{indent}size = {formatted}"));
                                synced.push(format!("{pid}: size = {formatted}"));
                                continue;
                            }
                        }
                    }
                }
            }
        }
        out_lines.push(line.to_string());
    }
    if !synced.is_empty() {
        let mut joined = out_lines.join("\n");
        if raw.ends_with('\n') {
            joined.push('\n');
        }
        // Staged round-trip + recursive tree validation before atomically replacing on disk.
        let orig_hash = {
            let mut h = Sha256::new();
            h.update(raw.as_bytes());
            h.finish_hex()
        };
        let staged_spec = bluedraft_engine::schema::parse_blueprint_toml(&joined)
            .context("sync_bounds staged TOML parse failed; keeping original blueprint")?;
        let staged_solved = solve_blueprint(&staged_spec)
            .context("sync_bounds staged solve failed; keeping original blueprint")?;
        if !staged_solved.passed {
            // Never overwrite the authored blueprint if syncing literal sizes breaks a constraint.
            return Ok(Vec::new());
        }
        let staged_path = spec_path.with_file_name(format!(
            ".{}.{}.staged.bp.toml",
            spec_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("spec"),
            std::process::id()
        ));
        fs::write(&staged_path, &joined)?;
        let rec_ok = solve_recursive_at_depth(&staged_path, None)
            .map(|r| r.all_passed)
            .unwrap_or(false);
        if !rec_ok {
            let _ = fs::remove_file(&staged_path);
            return Ok(Vec::new());
        }
        // Verify source did not change concurrently before atomic rename.
        let current_hash = {
            let cur = fs::read(spec_path)?;
            let mut h = Sha256::new();
            h.update(&cur);
            h.finish_hex()
        };
        if current_hash != orig_hash {
            let _ = fs::remove_file(&staged_path);
            return Ok(Vec::new());
        }
        fs::rename(&staged_path, spec_path)?;
    }
    Ok(synced)
}

fn hash_file_into(h: &mut Sha256, path: &Path) -> Result<()> {
    let bytes = fs::read(path).with_context(|| format!("hashing {:?}", path))?;
    if bytes.len() < 4 * HASH_LEAF {
        h.update(&(bytes.len() as u64).to_le_bytes());
        h.update(&bytes);
    } else {
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(16);
        hash_large_file(h, &bytes, workers);
    }
    Ok(())
}

// Internal build keys only. The public SHA-256 and file checksums stay intact.
// Keep leaf boundaries and byte order constant across different CPU counts.
const HASH_LEAF: usize = 512 * 1024;

fn hash_large_file(h: &mut Sha256, bytes: &[u8], workers: usize) {
    let mut leaves = vec![String::new(); bytes.len().div_ceil(HASH_LEAF)];
    let per_worker = leaves.len().div_ceil(workers);
    std::thread::scope(|scope| {
        for (output, input) in leaves
            .chunks_mut(per_worker)
            .zip(bytes.chunks(per_worker * HASH_LEAF))
        {
            scope.spawn(move || {
                for (digest, leaf) in output.iter_mut().zip(input.chunks(HASH_LEAF)) {
                    *digest = sha256_hex(leaf);
                }
            });
        }
    });
    // Impossible ordinary file length separates these entries from legacy keys.
    h.update(&u64::MAX.to_le_bytes());
    h.update(b"sha256-leaves-v1:");
    h.update(&(bytes.len() as u64).to_le_bytes());
    for digest in leaves {
        h.update(digest.as_bytes());
    }
}

fn short_hash(hex: &str) -> String {
    hex.chars().take(12).collect()
}

#[test]
fn large_input_keys_preserve_order_and_tail_on_any_core_count() {
    let digest = |bytes: &[u8], workers| {
        let mut h = Sha256::new();
        hash_large_file(&mut h, bytes, workers);
        h.finish_hex()
    };
    let mut data = vec![0u8; HASH_LEAF * 2 + 1];
    data[0] = 1;
    let original = digest(&data, 1);
    assert_eq!(original, digest(&data, 2));
    assert_eq!(original, digest(&data, 16));
    data.swap(0, HASH_LEAF);
    let swapped = digest(&data, 2);
    assert_ne!(original, swapped);
    data[HASH_LEAF * 2] = 1;
    assert_ne!(swapped, digest(&data, 2));
}

#[test]
fn only_a_completed_validator_report_can_claim_zero_errors() {
    let ok = br#"{"issues":{"numErrors":0}}"#;
    let bad = br#"{"issues":{"numErrors":2}}"#;
    let model = Path::new("test.glb");
    assert!(validator_result(ok, true, model).unwrap().contains("0 err"));
    assert!(validator_result(bad, false, model).is_err());
    for (data, status) in [
        (&ok[..], false),
        (&b"{}"[..], true),
        (&b"aborted"[..], false),
    ] {
        assert!(validator_result(data, status, model)
            .unwrap()
            .contains("inconclusive"));
    }
}

#[test]
fn enrich_bake_config_maps_resolution_to_atlas_group_size() {
    let bp = bluedraft_engine::schema::parse_blueprint_toml(
        r#"
[meta]
name = "Test"
[[parts]]
id = "body"
label = "Body"
role = "shell_outer"
layer = "chassis"
shape = "box"
pos = [0, 5, 0]
size = [10, 10, 10]
"#,
    )
    .unwrap();
    let solved = bluedraft_engine::solve::solve_blueprint(&bp).unwrap();

    let raw_top = br#"{"resolution": 4096}"#;
    let out_top = enrich_bake_config_bytes(raw_top, &solved).expect("enriched");
    let v_top: serde_json::Value = serde_json::from_slice(&out_top).unwrap();
    assert_eq!(v_top["atlas_groups"][0]["size"], 4096);

    let raw_group = br#"{"atlas_groups": [{"name": "hero", "resolution": 4096}]}"#;
    let out_group = enrich_bake_config_bytes(raw_group, &solved).expect("enriched");
    let v_group: serde_json::Value = serde_json::from_slice(&out_group).unwrap();
    assert_eq!(v_group["atlas_groups"][0]["size"], 4096);

    let raw_explicit = br#"{"resolution": 4096, "atlas_groups": [{"name": "main", "size": 1024}]}"#;
    let out_explicit = enrich_bake_config_bytes(raw_explicit, &solved).expect("enriched");
    let v_explicit: serde_json::Value = serde_json::from_slice(&out_explicit).unwrap();
    assert_eq!(v_explicit["atlas_groups"][0]["size"], 1024);
}

#[test]
fn enrich_bake_config_unions_manual_and_auto_glass_emissive_exclusions() {
    let bp = bluedraft_engine::schema::parse_blueprint_toml(
        r#"
[meta]
name = "CafeUnionExcl"
units = "mm"
[envelope]
shape = "box"
width = 4000.0
height = 2800.0
depth = 4000.0
[[parts]]
id = "counter_body"
role = "structure"
shape = "box"
pos = [0.0, 450.0, 0.0]
size = [2000.0, 900.0, 600.0]
material_class = "matte_polymer"
[[parts]]
id = "exit_sign"
role = "structure"
shape = "box"
pos = [0.0, 2300.0, 0.0]
size = [220.0, 110.0, 60.0]
material_class = "emissive_led"
mesh_patterns = ["exit_sign"]
[[parts]]
id = "door_glass"
role = "structure"
shape = "box"
pos = [1000.0, 1000.0, 0.0]
size = [800.0, 1950.0, 8.0]
material_class = "glass_optic"
[[parts]]
id = "window_glass"
role = "structure"
shape = "box"
pos = [-1000.0, 1400.0, 0.0]
size = [840.0, 1060.0, 6.0]
material_class = "glass_optic"
mesh_patterns = ["window_pane_*"]
"#,
    )
    .unwrap();
    let solved = bluedraft_engine::solve::solve_blueprint(&bp).unwrap();

    // 1. Real café regression: manual ["exit_sign"] MUST union with auto glass_optic parts without duplicating exit_sign
    let raw_partial = br#"{"exclude_from_atlas": ["exit_sign"], "resolution": 2048}"#;
    let out_partial = enrich_bake_config_bytes(raw_partial, &solved).expect("enriched");
    let v_partial: serde_json::Value = serde_json::from_slice(&out_partial).unwrap();
    let arr: Vec<&str> = v_partial["exclude_from_atlas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap())
        .collect();
    assert_eq!(arr, vec!["exit_sign", "*door_glass*", "window_pane_*"]);

    // 2. Manual menu exclusion MUST preserve manual entry AND still auto-exclude emissive + glass
    let raw_menu = br#"{"exclude_from_atlas": ["menu_screen_1"], "resolution": 2048}"#;
    let out_menu = enrich_bake_config_bytes(raw_menu, &solved).expect("enriched");
    let v_menu: serde_json::Value = serde_json::from_slice(&out_menu).unwrap();
    let arr_menu: Vec<&str> = v_menu["exclude_from_atlas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap())
        .collect();
    assert_eq!(
        arr_menu,
        vec!["menu_screen_1", "exit_sign", "*door_glass*", "window_pane_*"]
    );

    // 3. Manual glob covering *door_glass* avoids redundant duplicate while still adding uncovered auto entries
    let raw_glob = br#"{"exclude_from_atlas": ["*_glass*"], "resolution": 2048}"#;
    let out_glob = enrich_bake_config_bytes(raw_glob, &solved).expect("enriched");
    let v_glob: serde_json::Value = serde_json::from_slice(&out_glob).unwrap();
    let arr_glob: Vec<&str> = v_glob["exclude_from_atlas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap())
        .collect();
    assert_eq!(arr_glob, vec!["*_glass*", "exit_sign", "window_pane_*"]);

    // 4. Omitted exclude_from_atlas continues to auto-exclude all emissive + glass parts
    let raw_omitted = br#"{"resolution": 2048}"#;
    let out_omitted = enrich_bake_config_bytes(raw_omitted, &solved).expect("enriched");
    let v_omitted: serde_json::Value = serde_json::from_slice(&out_omitted).unwrap();
    let arr_omitted: Vec<&str> = v_omitted["exclude_from_atlas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap())
        .collect();
    assert_eq!(arr_omitted, vec!["exit_sign", "*door_glass*", "window_pane_*"]);
}

#[test]
fn measured_tip_margins_round_trip_with_bom_in_native_units() {
    use bluedraft_engine::schema::Units;
    let spec = bluedraft_engine::schema::parse_blueprint_toml(r#"
[meta]
name = "Measured"
[[parts]]
id = "base"
label = "Base"
role = "structure"
layer = "chassis"
shape = "box"
pos = [0, 5, 0]
size = [10, 10, 10]
"#).unwrap();
    let mut solved = solve_blueprint(&spec).unwrap();
    let item = serde_json::json!({
        "part_id":"base","mesh_name":"foot","material_class":"steel",
        "density_g_cm3":7.8,"fill_factor":1.0,"volume_cm3":1.0,"mass_g":7.8,
        "mass_pct":50.0,"com_m":[0,0,0],"articulated":false
    });
    let report: MechVerifyReport = serde_json::from_value(serde_json::json!({
        "glb_path":"raw.glb","blueprint_name":"Measured","units":"mm","mesh_count":2,
        "total_volume_cm3":2,"total_mass_g":15.6,"rest_com_m":[0,0,0],"ground_y_m":0,
        "support_polygon_xz_m":[],"support_area_cm2":1,"poses":[],"worst_pose":"open",
        "min_tip_margin_mm":-1.275,"min_required_margin_mm":2,"bom":[item,item],"passed":false
    })).unwrap();
    for units in [Units::Mm, Units::Cm, Units::M] {
        solved.units = units;
        let closed = solved.mass_balance.closed_margin;
        for _ in 0..2 {
            apply_mechanical_report(&mut solved, &report);
            assert_eq!(solved.parts[0].mass_g, 15.6);
            assert_eq!(solved.mass_balance.closed_margin, closed);
            assert!((solved.mass_balance.worst_open_margin * units.to_mm() + 1.275).abs() < 1e-10);
            assert!(!solved.mass_balance.stable);
        }
    }
}

#[test]
fn verification_receipts_must_match_artifact_spec_and_exact_report_bytes() {
    let dir = std::env::temp_dir().join(format!("bd-pipeline-receipts-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("verify_mech_L3.json");
    let report = serde_json::json!({"passed":true});
    let mut cache = BuildCacheFile::default();
    let mut reports = PendingReports::new(&dir, "_L3", false);
    reports.write(&mut cache, "verify_mech", &path, &report, "model-a", "spec-a").unwrap();
    assert!(reports.cached(&cache, "verify_mech", &path, "model-a", "spec-a").is_some());
    assert!(reports.cached(&cache, "verify_mech", &path, "model-b", "spec-a").is_none());
    assert!(reports.cached(&cache, "verify_mech", &path, "model-a", "spec-b").is_none());
    let export = dir.join("verify_geo_final_L3.json");
    let raw = serde_json::json!({"passed":true, "glb_sha256":"raw"});
    assert!(reports.write(&mut cache, "verify_geo_final", &export, &raw, "final", "spec-a").is_err());
    assert!(!export.exists());
    let finalized = serde_json::json!({"passed":true, "glb_sha256":"final"});
    reports.write(&mut cache, "verify_geo_final", &export, &finalized, "final", "spec-a").unwrap();
    assert!(reports.cached(&cache, "verify_geo_final", &export, "final", "spec-a").is_some());
    assert!(reports.cached(&cache, "verify_geo_final", &export, "raw", "spec-a").is_none());
    fs::write(&path, b"{}").unwrap();
    assert!(reports.cached(&cache, "verify_mech", &path, "model-a", "spec-a").is_none());
    drop(PendingReports::new(&dir, "_L3", true));
    assert!(path.exists());
    assert!(export.exists());
    drop(PendingReports::new(&dir, "_L3", false));
    assert!(!path.exists());
    assert!(!export.exists());
    fs::remove_dir(&dir).unwrap();
}

#[test]
fn exported_geometry_requires_mapped_parts_and_nonempty_motion() {
    let spec = bluedraft_engine::schema::parse_blueprint_toml(r#"
[meta]
name = "Platform"
[[parts]]
id = "platform"
pos = [0, 5, 0]
size = [10, 10, 10]
[[joints]]
id = "travel"
kind = "slide"
part_ids = ["platform"]
pivot = [0, 0, 0]
axis = [1, 0, 0]
range = [0, 20]
"#).unwrap();
    let solved = solve_blueprint(&spec).unwrap();
    let good: GeoVerifyReport = serde_json::from_value(serde_json::json!({
        "glb_path":"animated.glb","blueprint_name":"Platform","units":"mm",
        "mesh_count":2,"total_tris":24,"watertight_meshes":2,"non_watertight_meshes":[],
        "layer_connectivity":[],"zfight_total_area":0,
        "sweep_checks":[{"joint_id":"travel","steps":36,"moving_meshes":1,
            "obstacle_meshes":1,"passed":true}],"parting_gap_measured":null,
        "exterior_sharp_edge_ratio":0,"blueprint_drift_max":0,
        "p0_count":0,"p1_count":0,"defects":[],"passed":true
    })).unwrap();
    let source = BTreeSet::from(["platform", "base"]);
    let mut report = good.clone();
    require_geometry_coverage(&mut report, &solved, source.clone(), source.clone());
    assert!(report.passed);
    require_geometry_coverage(&mut report, &solved, source.clone(), BTreeSet::from(["platform"]));
    assert!(!report.passed);
    assert_eq!(report.defects[0].part, "base");
    let mut report = good;
    report.sweep_checks[0].moving_meshes = 0;
    require_geometry_coverage(&mut report, &solved, source.clone(), source);
    assert!(!report.passed);
    assert_eq!(report.defects[0].part, "travel");
}
