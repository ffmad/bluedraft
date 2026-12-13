use anyhow::{Context, Result};
use bluedraft_core::animate::{
    export_posed_glb, inject_glb_animations, render_4state_preview_sheet,
};
use bluedraft_core::build::{run_build_pipeline, BuildOptions};
use bluedraft_core::dfm::{run_dfm_check, DfmOptions, DfmProcess};
use bluedraft_core::diff::run_edge_diff;
use bluedraft_core::ecad::emit_ecad_constraints;
use bluedraft_core::emit::{emit_blueprint_svg, emit_interactive_html, emit_sculta_params};
use bluedraft_core::hierarchy::{
    assemble_glbs_at_depth, emit_child_sculpt_brief, set_part_detail_level, solve_blueprint_tree,
    solve_blueprint_tree_at_depth, solve_recursive_at_depth, spawn_child_blueprint,
};
use bluedraft_core::mesh::OrthoView;
use bluedraft_core::plan::{analyze_missing_pieces, build_scope_tree, format_scope_tree_text};
use bluedraft_core::publish::{publish_asset, PublishOptions, PublishTarget};
use bluedraft_core::schema::{
    schema_reference_json, schema_reference_text, BlueprintSpec, DetailLevel, Units,
};
use bluedraft_core::solve::{run_query, solve_blueprint, try_var_overrides, QueryRequest};
use bluedraft_core::standards::all_standards;
use bluedraft_core::trace::{
    starter_blueprint_from_profile, trace_image, trace_mesh, ReferenceProfile,
};
use bluedraft_core::verify_geo::verify_geometry;
use bluedraft_core::verify_tex::verify_textures;
use clap::{Parser, Subcommand};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

mod sample;

#[derive(Parser)]
#[command(
    name = "bluedraft",
    version,
    about = "Pure-Rust blueprint constraint solver, visual edge diff, and multi-stage CAD/texture verifier"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum ProjectCommand {
    /// Package nested specs and declared sources. Include extra project-relative files explicitly.
    Pack {
        spec: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        include: Vec<String>,
        /// Earliest compatible stable solver, e.g. 0.10.1. Omit for legacy v1 readers.
        #[arg(long)]
        min_engine: Option<String>,
    },
    /// Verify every digest and the complete blueprint dependency graph.
    Inspect { project: PathBuf },
    /// Extract into a new directory without running any project code.
    Unpack {
        project: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Evaluate a portable project into a new preview directory without running scripts.
    Preview {
        project: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Compile trusted Sculta recipes and check geometry. Use isolation for untrusted inputs.
        #[arg(long)]
        detail: bool,
    },
    /// Replace one blueprint inside a portable project, writing a new revision.
    Edit {
        project: PathBuf,
        #[arg(long)]
        file: String,
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(Subcommand)]
enum Commands {
    /// Portable .bdproject sources, checksums and declarative preview.
    Project {
        #[command(subcommand)]
        action: ProjectCommand,
    },
    /// Print canonical TOML schema enums, constraint/material-rule fields, and CLI quick-reference (zero-retry cheat sheet)
    Schema {
        #[arg(long)]
        json: bool,
    },
    /// List built-in real-world standard parts & scale anchors (USB-C, LiPo, fasteners, ergonomics, game hardware)
    Standards {
        #[arg(long)]
        category: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Trace a 2D concept/ortho image or 3D reference mesh (.glb/.obj/.pie) into measured blueprint dimensions + smooth 2D silhouette contour
    Trace {
        input: PathBuf,
        #[arg(long, default_value = "mm")]
        units: String,
        #[arg(long, default_value = "front")]
        view: String,
        #[arg(long)]
        width: Option<f64>,
        #[arg(long)]
        height: Option<f64>,
        #[arg(long)]
        depth: Option<f64>,
        #[arg(long, default_value_t = 9)]
        slices: usize,
        #[arg(long, default_value_t = true)]
        contour: bool,
        #[arg(long)]
        name: Option<String>,
        #[arg(long, alias = "out-json", alias = "out")]
        out_profile: Option<PathBuf>,
        #[arg(long)]
        out_blueprint: Option<PathBuf>,
        #[arg(long, alias = "overlay")]
        out_overlay: Option<PathBuf>,
    },
    /// Domain-agnostic analysis of missing visual views & under-constrained design directions (zero hardcoded questions)
    Plan {
        #[arg(long = "profile", alias = "profiles")]
        profiles: Vec<PathBuf>,
        #[arg(long)]
        spec: Option<PathBuf>,
    },
    /// Inspect the complete recursive Russian-doll scope tree (`L0 -> L1 -> L2`) with active/collapsed branch status
    Tree {
        spec: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Surgically toggle a part's Russian-doll `detail_level` (`proxy | shell | expanded`) in `.bp.toml` preserving comments
    SetDepth {
        spec: PathBuf,
        #[arg(long)]
        part: String,
        /// Target level: proxy | shell | expanded
        #[arg(long)]
        level: String,
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },
    /// Solve a *.bp.toml blueprint (or full Russian-doll tree with --recursive), check constraints & emit Sculta/JSON/SVG/ECAD
    Solve {
        spec: PathBuf,
        #[arg(long)]
        out_sculta: Option<PathBuf>,
        #[arg(long)]
        out_json: Option<PathBuf>,
        /// Optional pure recursive contract summary report (`recursive_solve_report.json`)
        #[arg(long, alias = "report")]
        out_report: Option<PathBuf>,
        #[arg(long)]
        out_svg: Option<PathBuf>,
        /// Optional MCAD->ECAD mechanical contract output (`pcb_constraints.json`)
        #[arg(long)]
        out_ecad: Option<PathBuf>,
        /// Optional Russian-doll recursion depth ceiling (`0` = root exterior only, `1` = L1 modules)
        #[arg(long)]
        max_depth: Option<u32>,
        #[arg(long)]
        recursive: bool,
        #[arg(long)]
        strict: bool,
    },
    /// Emit MCAD->ECAD mechanical constraints (`pcb_constraints.json`) for all `pcb_fr4` boards (outline, mounting holes, ports, actuator pads, keepouts)
    EmitEcad {
        spec: PathBuf,
        /// Optional compiled/assembled `.glb` to refine board bounds & detect drilled mesh holes
        #[arg(long)]
        glb: Option<PathBuf>,
        #[arg(long, alias = "out-json")]
        out: Option<PathBuf>,
    },
    /// Spawn a Russian-doll child blueprint from a parent's part slot (inherits exact cavity envelope & mating ports)
    SpawnChild {
        parent_spec: PathBuf,
        #[arg(long)]
        part: String,
        #[arg(long)]
        out: PathBuf,
        /// Also update parent spec part to `detail_level = "expanded"` pointing at the child blueprint
        #[arg(long)]
        link_parent: bool,
        /// Also write a self-contained `<stem>.brief.md` prompt file for parallel subagent sculpting
        #[arg(long)]
        emit_brief: bool,
    },
    /// Compose independently sculpted child GLBs into a parent GLB at exact solved Russian-doll mount coordinates (synthesizing watertight proxy solids for `proxy` / depth-capped slots)
    Assemble {
        spec: PathBuf,
        #[arg(long, alias = "root")]
        root_glb: PathBuf,
        /// Optional explicit child overrides as `part_id=path/to/child.glb` (repeatable)
        #[arg(long = "child")]
        children: Vec<String>,
        /// Optional Russian-doll depth ceiling (`0` = root + proxy blocks, `1` = L1 children)
        #[arg(long)]
        max_depth: Option<u32>,
        /// Disable auto-synthesized translucent proxy meshes for `proxy` / depth-capped slots
        #[arg(long, default_value_t = false)]
        no_proxies: bool,
        #[arg(long)]
        out: PathBuf,
    },
    /// Interactively interrogate a blueprint (cavity_at, max_box, surface_mount, joint_sweep, summary)
    Query {
        spec: PathBuf,
        /// Query JSON payload, e.g. '{"query":"cavity_at","x":0,"z":0}' or shorthand: summary | max_box | cavity:x,z
        query: String,
    },
    /// What-if variable override test ("try hinge_z=11.5 wall_t=1.8") returning exact constraint margin deltas
    Try {
        spec: PathBuf,
        /// Key=value overrides (e.g. hinge_z=-11.2)
        #[arg(required = true)]
        overrides: Vec<String>,
        #[arg(long)]
        commit: bool,
    },
    /// WrongNebula-style Red/Blue/Black visual edge-alignment diff (2D image or 3D mesh vs 2D render or 3D mesh, with optional --part filter)
    Diff {
        reference: PathBuf,
        candidate: PathBuf,
        #[arg(long, default_value = "front")]
        view: String,
        #[arg(long, default_value_t = 768)]
        size: u32,
        #[arg(long)]
        ref_width: Option<f64>,
        #[arg(long, default_value = "mm")]
        units: String,
        #[arg(long, default_value_t = 0.85)]
        iou_min: f64,
        #[arg(long)]
        part: Option<String>,
        #[arg(long, alias = "out-overlay")]
        out: Option<PathBuf>,
        #[arg(long, alias = "report")]
        out_json: Option<PathBuf>,
        #[arg(long)]
        strict: bool,
    },
    /// Strict geometry, CC=1 connectivity, Z-fighting, swept-kinematics, craftsmanship, and drift verification on .glb
    VerifyGeo {
        spec: PathBuf,
        glb: PathBuf,
        #[arg(long = "partner")]
        partners: Vec<PathBuf>,
        #[arg(long)]
        touch_tol: Option<f64>,
        #[arg(long, default_value_t = 36)]
        sweep_steps: usize,
        #[arg(long)]
        strict: bool,
    },
    /// Pure-Rust Design-for-Manufacturability (DFM), wall-thickness, >45deg overhang orientation & bore-clearance audit
    Dfm {
        spec: PathBuf,
        glb: PathBuf,
        /// Target manufacturing process: fdm | sla | mold | cnc
        #[arg(long, default_value = "fdm")]
        process: String,
        #[arg(long)]
        min_wall: Option<f64>,
        #[arg(long)]
        max_overhang_deg: Option<f64>,
        #[arg(long)]
        min_gap: Option<f64>,
        #[arg(long)]
        max_bore_gap: Option<f64>,
        /// Include sampled 3D per-part scalar heatmap points (`pos_mm`, `wall_mm`, `overhang_deg`) for Stage3D overlay
        #[arg(long, default_value_t = false)]
        heatmap: bool,
        #[arg(long, alias = "out-json")]
        out: Option<PathBuf>,
        /// Treat P1 DFM advisories as blocking failures (exit code 3)
        #[arg(long, default_value_t = false)]
        strict: bool,
    },
    /// Multi-stage UV, texel-density, decal macro-sharpness, optical atlas waste, PBR material-zone & budget verification on .glb
    VerifyTex {
        spec: PathBuf,
        glb: PathBuf,
        #[arg(long)]
        strict: bool,
    },
    /// Content-hashed incremental build DAG runner (solve -> parallel sculta -> assemble -> emit-ecad -> verify-geo -> dfm -> decals -> bake -> animate -> verify-tex)
    Build {
        spec: PathBuf,
        /// Inspect active sources, bindings, operations and hooks without running tools or writing files
        #[arg(long, conflicts_with_all = ["force", "dry_run"])]
        preflight: bool,
        /// Reject external scripts and unrecognized operations before any build stages
        #[arg(long)]
        native_only: bool,
        /// Force rebuild of every stage ignoring `.bluedraft_cache.json`
        #[arg(long, default_value_t = false)]
        force: bool,
        /// Compute hashes and report which stages are cached vs would rebuild without modifying files
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Skip PBR atlas baking stage (useful for fast geometry-only iterations)
        #[arg(long, default_value_t = false)]
        skip_bake: bool,
        /// Skip DFM stage
        #[arg(long, default_value_t = false)]
        skip_dfm: bool,
        /// Manufacturing process for the DFM stage: fdm | sla | mold | cnc
        #[arg(long)]
        dfm_process: Option<String>,
        /// Optional Russian-doll depth ceiling (`0` = surface + proxies, `1` = L1 modules; writes separate `_L<N>` artifacts)
        #[arg(long)]
        max_depth: Option<u32>,
        /// Disable auto-synthesized translucent proxy meshes for `proxy` / depth-capped slots
        #[arg(long, default_value_t = false)]
        no_proxies: bool,
        /// Include 3D heatmap samples in `dfm_report.json`
        #[arg(long, default_value_t = false)]
        dfm_heatmap: bool,
        #[arg(long, default_value_t = 36)]
        sweep_steps: usize,
        /// Enforce strict P0+P1 gates on solve, verify-geo and verify-tex
        #[arg(long, default_value_t = false)]
        strict: bool,
        /// Also treat P1 DFM advisories as build-failing
        #[arg(long, default_value_t = false)]
        strict_dfm: bool,
        /// Emit machine-readable JSON build report to stdout
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Inject real glTF 2.0 joint keyframe animations into a compiled .glb from blueprint joints
    Animate {
        spec: PathBuf,
        glb: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Sample a rigid animation clip as static GLB frames for Jolteon or another renderer.
    Sample(sample::Args),
    /// Generate posed GLBs (closed/open/cutaway/exploded), Jolteon 4-state sheet, and interactive HTML viewer
    Preview {
        spec: PathBuf,
        glb: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        #[arg(long, default_value_t = 768)]
        tile_res: u32,
        #[arg(long, alias = "html")]
        out_html: Option<PathBuf>,
    },
    /// Export a single static posed GLB snapshot (open | cutaway | exploded)
    Pose {
        spec: PathBuf,
        glb: PathBuf,
        #[arg(long, alias = "pose")]
        mode: String,
        #[arg(long)]
        out: PathBuf,
    },
    /// One-command verified Game Engine (LODs + Meshopt + KTX2) & 3D-Print/CAD (.stl + .3mf + .step) export pipeline
    Publish {
        spec: PathBuf,
        glb: PathBuf,
        /// Export target: game | threejs | godot | unreal | print | all
        #[arg(long, default_value = "game")]
        target: String,
        #[arg(long)]
        out_dir: PathBuf,
        /// Optional .sculta source for CAD .step export on print/all targets
        #[arg(long)]
        sculta: Option<PathBuf>,
        /// Comma-separated LOD ratios (e.g. "1.0,0.5,0.22")
        #[arg(long, default_value = "1.0,0.5,0.22")]
        lods: String,
        /// Enable lossless quantization + EXT_meshopt_compression (default true; pass --no-meshopt to disable)
        #[arg(long, default_value_t = false)]
        no_meshopt: bool,
        /// Transcode raster textures into GPU-compressed Basis UASTC KTX2 (KHR_texture_basisu)
        #[arg(long, default_value_t = false)]
        ktx2: bool,
        /// Skip pre-publish verify-geo / verify-tex / gltf_validator gates
        #[arg(long, default_value_t = false)]
        skip_gates: bool,
        /// Treat P1 advisories as blocking errors
        #[arg(long, default_value_t = false)]
        strict: bool,
    },
}

fn parse_units(s: &str) -> Result<Units> {
    match s.to_ascii_lowercase().as_str() {
        "mm" => Ok(Units::Mm),
        "cm" => Ok(Units::Cm),
        "m" => Ok(Units::M),
        _ => anyhow::bail!("unsupported unit {s:?} (use mm|cm|m)"),
    }
}

fn load_spec(path: &Path) -> Result<BlueprintSpec> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading blueprint spec {:?}", path))?;
    if path.extension().and_then(|s| s.to_str()) == Some("json") {
        Ok(serde_json::from_str(&raw)?)
    } else {
        Ok(toml::from_str(&raw)?)
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Project { action } => {
            use bluedraft_core::project::Project;
            let result = match action {
                ProjectCommand::Pack {
                    spec,
                    out,
                    include,
                    min_engine,
                } => {
                    let p = Project::pack(&spec, &include)?.with_min_engine(min_engine)?;
                    p.save(&out)?;
                    p.inspect()
                }
                ProjectCommand::Inspect { project } => Project::read(&project)?.inspect(),
                ProjectCommand::Unpack { project, out } => {
                    let p = Project::read(&project)?;
                    p.unpack(&out)?;
                    p.inspect()
                }
                ProjectCommand::Preview {
                    project,
                    out,
                    detail,
                } => Project::read(&project)?.render(&out, detail)?,
                ProjectCommand::Edit {
                    project,
                    file,
                    source,
                    out,
                } => {
                    let p =
                        Project::read(&project)?.edit(&file, &std::fs::read_to_string(source)?)?;
                    p.save(&out)?;
                    p.inspect()
                }
            };
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
        Commands::Schema { json } => {
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&schema_reference_json())?
                );
            } else {
                print!("{}", schema_reference_text());
            }
        }
        Commands::Standards { category, json } => {
            let items: Vec<_> = all_standards()
                .iter()
                .filter(|s| category.as_deref().map(|c| s.category == c).unwrap_or(true))
                .collect();
            if json {
                println!("{}", serde_json::to_string_pretty(&items)?);
            } else {
                for s in items {
                    println!(
                        "{:<22} [{:<13}] {:>6.2}x{:>6.2}x{:>6.2} mm  | {}",
                        s.id, s.category, s.size_mm[0], s.size_mm[1], s.size_mm[2], s.label
                    );
                }
            }
        }
        Commands::Trace {
            input,
            units,
            view,
            width,
            height,
            depth,
            slices,
            contour,
            name,
            out_profile,
            out_blueprint,
            out_overlay,
        } => {
            let u = parse_units(&units)?;
            let ext = input
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let profile = if matches!(ext.as_str(), "glb" | "gltf" | "obj" | "pie") {
                trace_mesh(&input, u, slices)?
            } else {
                trace_image(
                    &input,
                    u,
                    &view,
                    width,
                    height,
                    depth,
                    contour,
                    out_overlay.as_deref(),
                )?
            };
            if let Some(op) = out_profile {
                if let Some(p) = op.parent() {
                    std::fs::create_dir_all(p)?;
                }
                std::fs::write(&op, serde_json::to_string_pretty(&profile)?)?;
            }
            if let Some(ob) = out_blueprint {
                let bp_name = name.unwrap_or_else(|| {
                    input
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("blueprint")
                        .to_string()
                });
                let starter = starter_blueprint_from_profile(&bp_name, &profile);
                if let Some(p) = ob.parent() {
                    std::fs::create_dir_all(p)?;
                }
                std::fs::write(&ob, toml::to_string_pretty(&starter)?)?;
            }
            println!("{}", serde_json::to_string_pretty(&profile)?);
        }
        Commands::Plan { profiles, spec } => {
            let mut loaded_profiles: Vec<ReferenceProfile> = Vec::new();
            for pp in &profiles {
                let raw = std::fs::read_to_string(pp)
                    .with_context(|| format!("reading profile {:?}", pp))?;
                loaded_profiles.push(serde_json::from_str(&raw)?);
            }
            let loaded_spec = match &spec {
                Some(sp) => Some(load_spec(sp)?),
                None => None,
            };
            let plan = analyze_missing_pieces(&loaded_profiles, loaded_spec.as_ref());
            println!("{}", serde_json::to_string_pretty(&plan)?);
        }
        Commands::Tree { spec, json } => {
            let rep = build_scope_tree(&spec)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                print!("{}", format_scope_tree_text(&rep));
            }
        }
        Commands::SetDepth {
            spec,
            part,
            level,
            dry_run,
        } => {
            let dl = match level.to_ascii_lowercase().as_str() {
                "proxy" => DetailLevel::Proxy,
                "shell" => DetailLevel::Shell,
                "expanded" => DetailLevel::Expanded,
                _ => anyhow::bail!("unsupported detail_level {level:?} (use proxy|shell|expanded)"),
            };
            let (prev, next) = set_part_detail_level(&spec, &part, dl, dry_run)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "spec": spec.display().to_string(),
                    "part": part,
                    "previous_level": prev,
                    "new_level": next,
                    "dry_run": dry_run
                }))?
            );
        }
        Commands::Solve {
            spec,
            out_sculta,
            out_json,
            out_report,
            out_svg,
            out_ecad,
            max_depth,
            recursive,
            strict,
        } => {
            if recursive {
                let rec = solve_recursive_at_depth(&spec, max_depth)?;
                let mut tree = solve_blueprint_tree_at_depth(&spec, max_depth)?;
                tree.passed &= rec.all_passed;
                if let Some(os) = out_sculta {
                    let root_solved = solve_blueprint(&load_spec(&spec)?)?;
                    if let Some(p) = os.parent() {
                        if !p.as_os_str().is_empty() {
                            std::fs::create_dir_all(p)?;
                        }
                    }
                    std::fs::write(&os, emit_sculta_params(&root_solved))?;
                }
                if let Some(ov) = out_svg {
                    if let Some(p) = ov.parent() {
                        if !p.as_os_str().is_empty() {
                            std::fs::create_dir_all(p)?;
                        }
                    }
                    std::fs::write(&ov, emit_blueprint_svg(&tree))?;
                }
                if let Some(oe) = out_ecad {
                    let ecad = emit_ecad_constraints(&tree, None)?;
                    if let Some(p) = oe.parent() {
                        if !p.as_os_str().is_empty() {
                            std::fs::create_dir_all(p)?;
                        }
                    }
                    std::fs::write(&oe, serde_json::to_string_pretty(&ecad)?)?;
                }
                if let Some(oj) = out_json {
                    // Always emit the full merged SolvedBlueprint (parts, joints, sim, lighting) so
                    // Companion Explode/Parts never break, attaching recursive_summary alongside it!
                    let mut val = serde_json::to_value(&tree)?;
                    if let Some(obj) = val.as_object_mut() {
                        obj.insert("recursive_summary".to_string(), serde_json::to_value(&rec)?);
                    }
                    if let Some(p) = oj.parent() {
                        if !p.as_os_str().is_empty() {
                            std::fs::create_dir_all(p)?;
                        }
                    }
                    std::fs::write(&oj, serde_json::to_string_pretty(&val)?)?;
                }
                if let Some(or) = out_report {
                    if let Some(p) = or.parent() {
                        if !p.as_os_str().is_empty() {
                            std::fs::create_dir_all(p)?;
                        }
                    }
                    std::fs::write(&or, serde_json::to_string_pretty(&rec)?)?;
                }
                println!("{}", serde_json::to_string_pretty(&rec)?);
                if strict && !rec.all_passed {
                    std::process::exit(3);
                }
            } else {
                let solved = solve_blueprint_tree_at_depth(&spec, max_depth)?;
                if let Some(os) = out_sculta {
                    if let Some(p) = os.parent() {
                        std::fs::create_dir_all(p)?;
                    }
                    std::fs::write(&os, emit_sculta_params(&solved))?;
                }
                if let Some(oj) = out_json {
                    if let Some(p) = oj.parent() {
                        std::fs::create_dir_all(p)?;
                    }
                    std::fs::write(&oj, serde_json::to_string_pretty(&solved)?)?;
                }
                if let Some(ov) = out_svg {
                    if let Some(p) = ov.parent() {
                        std::fs::create_dir_all(p)?;
                    }
                    std::fs::write(&ov, emit_blueprint_svg(&solved))?;
                }
                if let Some(oe) = out_ecad {
                    let ecad = emit_ecad_constraints(&solved, None)?;
                    if let Some(p) = oe.parent() {
                        std::fs::create_dir_all(p)?;
                    }
                    std::fs::write(&oe, serde_json::to_string_pretty(&ecad)?)?;
                }
                println!("{}", serde_json::to_string_pretty(&solved)?);
                if strict && !solved.passed {
                    std::process::exit(3);
                }
            }
        }
        Commands::EmitEcad { spec, glb, out } => {
            let solved = solve_blueprint_tree(&spec)?;
            let report = emit_ecad_constraints(&solved, glb.as_deref())?;
            let json_str = serde_json::to_string_pretty(&report)?;
            if let Some(op) = out {
                if let Some(p) = op.parent() {
                    if !p.as_os_str().is_empty() {
                        std::fs::create_dir_all(p)?;
                    }
                }
                std::fs::write(&op, &json_str)?;
            }
            println!("{json_str}");
        }
        Commands::SpawnChild {
            parent_spec,
            part,
            out,
            link_parent,
            emit_brief,
        } => {
            let parent = load_spec(&parent_spec)?;
            let (child, updated_parent) =
                spawn_child_blueprint(&parent, &parent_spec, &part, &out)?;
            if let Some(p) = out.parent() {
                std::fs::create_dir_all(p)?;
            }
            std::fs::write(&out, toml::to_string_pretty(&child)?)?;
            if link_parent {
                std::fs::write(&parent_spec, toml::to_string_pretty(&updated_parent)?)?;
            }
            let brief_path = if emit_brief {
                let stem = out.file_stem().and_then(|s| s.to_str()).unwrap_or("child");
                let clean = stem.strip_suffix(".bp").unwrap_or(stem);
                let bp_file = out
                    .parent()
                    .unwrap_or(Path::new("."))
                    .join(format!("{clean}.brief.md"));
                let md = emit_child_sculpt_brief(&child, &out)?;
                std::fs::write(&bp_file, md)?;
                Some(bp_file.display().to_string())
            } else {
                None
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "ok": true,
                    "parent": parent_spec.display().to_string(),
                    "part_id": part,
                    "child_blueprint": out.display().to_string(),
                    "linked_parent": link_parent,
                    "inherited_ports": child.ports.len(),
                    "brief_path": brief_path
                }))?
            );
        }
        Commands::Assemble {
            spec,
            root_glb,
            children,
            max_depth,
            no_proxies,
            out,
        } => {
            let mut overrides = BTreeMap::new();
            for item in children {
                let (k, v) = item
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("--child {item:?} must be part_id=path.glb"))?;
                overrides.insert(k.trim().to_string(), PathBuf::from(v.trim()));
            }
            let report =
                assemble_glbs_at_depth(&spec, &root_glb, &overrides, &out, max_depth, !no_proxies)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Query { spec, query } => {
            let bp = load_spec(&spec)?;
            let solved = solve_blueprint(&bp)?;
            let req: QueryRequest = if query.trim().starts_with('{') {
                serde_json::from_str(&query)?
            } else if query == "summary" {
                QueryRequest::Summary
            } else if query == "max_box" {
                QueryRequest::MaxBox {
                    avoid: Vec::new(),
                    y_min: None,
                    y_max: None,
                    margin: None,
                }
            } else if let Some(rest) = query.strip_prefix("cavity:") {
                let coords: Vec<f64> = rest
                    .split(',')
                    .filter_map(|s| s.trim().parse::<f64>().ok())
                    .collect();
                if coords.len() < 2 {
                    anyhow::bail!("cavity shorthand expects cavity:x,z");
                }
                QueryRequest::CavityAt {
                    x: coords[0],
                    z: coords[1],
                    wall_margin: None,
                }
            } else {
                anyhow::bail!(
                    "unrecognized query {query:?}; pass JSON or summary|max_box|cavity:x,z"
                );
            };
            let resp = run_query(&solved, &req);
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }
        Commands::Try {
            spec,
            overrides,
            commit,
        } => {
            let bp = load_spec(&spec)?;
            let mut map = BTreeMap::new();
            for kv in overrides {
                let (k, v) = kv
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("override {kv:?} must be key=value"))?;
                map.insert(k.trim().to_string(), v.trim().parse::<f64>()?);
            }
            let (report, patched) = try_var_overrides(&bp, &map)?;
            if commit {
                std::fs::write(&spec, toml::to_string_pretty(&patched)?)?;
            }
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Diff {
            reference,
            candidate,
            view,
            size,
            ref_width,
            units,
            iou_min,
            part,
            out,
            out_json,
            strict,
        } => {
            let v = OrthoView::parse(&view)?;
            let u = parse_units(&units)?;
            let report = run_edge_diff(
                &reference,
                &candidate,
                v,
                size,
                ref_width,
                1.0 / u.to_meters(),
                iou_min,
                part.as_deref(),
                out.as_deref(),
            )?;
            let json_str = serde_json::to_string_pretty(&report)?;
            if let Some(oj) = out_json {
                if let Some(p) = oj.parent() {
                    if !p.as_os_str().is_empty() {
                        std::fs::create_dir_all(p)?;
                    }
                }
                std::fs::write(&oj, &json_str)?;
            }
            println!("{json_str}");
            if strict && !report.passed {
                std::process::exit(3);
            }
        }
        Commands::VerifyGeo {
            spec,
            glb,
            partners,
            touch_tol,
            sweep_steps,
            strict,
        } => {
            let solved = solve_blueprint_tree(&spec)?;
            let p_refs: Vec<&Path> = partners.iter().map(|p| p.as_path()).collect();
            let report = verify_geometry(&glb, &solved, &p_refs, touch_tol, sweep_steps)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if strict && !report.passed {
                std::process::exit(3);
            }
        }
        Commands::Dfm {
            spec,
            glb,
            process,
            min_wall,
            max_overhang_deg,
            min_gap,
            max_bore_gap,
            heatmap,
            out,
            strict,
        } => {
            let solved = solve_blueprint_tree(&spec)?;
            let proc = DfmProcess::parse(&process)?;
            let opts = DfmOptions {
                process: proc,
                min_wall_mm: min_wall,
                max_overhang_deg,
                min_gap_mm: min_gap,
                max_bore_gap_mm: max_bore_gap,
                include_heatmap: heatmap,
                ..DfmOptions::default()
            };
            let report = run_dfm_check(&glb, &solved, &opts)?;
            let json_str = serde_json::to_string_pretty(&report)?;
            if let Some(op) = out {
                if let Some(p) = op.parent() {
                    if !p.as_os_str().is_empty() {
                        std::fs::create_dir_all(p)?;
                    }
                }
                std::fs::write(&op, &json_str)?;
            }
            println!("{json_str}");
            if !report.passed || (strict && report.p1_count > 0) {
                std::process::exit(3);
            }
        }
        Commands::VerifyTex { spec, glb, strict } => {
            let bp = load_spec(&spec)?;
            let solved = solve_blueprint_tree(&spec)?;
            let report = verify_textures(&glb, &solved, &bp.meta.budget, &bp.material_rules)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if strict && (!report.passed || report.p1_count > 0) {
                std::process::exit(3);
            }
        }
        Commands::Build {
            spec,
            preflight,
            native_only,
            force,
            dry_run,
            skip_bake,
            skip_dfm,
            dfm_process,
            max_depth,
            no_proxies,
            dfm_heatmap,
            sweep_steps,
            strict,
            strict_dfm,
            json,
        } => {
            let parsed_proc = dfm_process.as_deref().map(DfmProcess::parse).transpose()?;
            let opts = BuildOptions {
                native_only,
                force,
                dry_run,
                skip_bake,
                skip_dfm,
                strict,
                strict_dfm,
                sweep_steps,
                dfm_process: parsed_proc,
                dfm_heatmap,
                max_depth,
                emit_proxies: !no_proxies,
            };
            if preflight {
                let report = bluedraft_core::build::preflight(&spec, &opts);
                if json {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                } else {
                    println!("{}", report.summary());
                    for g in &report.geometry {
                        println!(
                            "  [{}] {} -> {}",
                            g.kind,
                            g.blueprint.display(),
                            g.source.display()
                        );
                    }
                }
                if !report.passed {
                    std::process::exit(3);
                }
                return Ok(());
            }
            let report = run_build_pipeline(&spec, &opts)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "BlueDraft Build {} ({}) — {}ms | rebuilt={} cached={} skipped={}",
                    if report.dry_run { "[DRY RUN]" } else { "PASS" },
                    report.blueprint_name,
                    report.total_duration_ms,
                    report.rebuilt_stages,
                    report.cached_stages,
                    report.skipped_stages
                );
                for st in &report.stages {
                    println!(
                        "  [{:<13}] {:<24} {:>5}ms  {}  {}",
                        st.status.to_ascii_uppercase(),
                        st.stage,
                        st.duration_ms,
                        st.hash,
                        st.detail
                    );
                }
            }
        }
        Commands::Animate { spec, glb, out } => {
            let solved = solve_blueprint_tree(&spec)?;
            let report = inject_glb_animations(&glb, &solved, &out)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Sample(args) => args.run()?,
        Commands::Preview {
            spec,
            glb,
            out_dir,
            tile_res,
            out_html,
        } => {
            let solved = solve_blueprint_tree(&spec)?;
            let sheet = render_4state_preview_sheet(&glb, &solved, &out_dir, tile_res)?;
            let svg = emit_blueprint_svg(&solved);
            let html_path = out_html.unwrap_or_else(|| out_dir.join("interactive_viewer.html"));
            let html = emit_interactive_html(&solved, &glb, &svg)?;
            std::fs::write(&html_path, html)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "preview": sheet,
                    "interactive_html": html_path.display().to_string()
                }))?
            );
        }
        Commands::Pose {
            spec,
            glb,
            mode,
            out,
        } => {
            let solved = solve_blueprint_tree(&spec)?;
            export_posed_glb(&glb, &solved, &mode, &out)?;
            println!(
                "{}",
                serde_json::json!({ "ok": true, "mode": mode, "out": out.display().to_string() })
            );
        }
        Commands::Publish {
            spec,
            glb,
            target,
            out_dir,
            sculta,
            lods,
            no_meshopt,
            ktx2,
            skip_gates,
            strict,
        } => {
            let bp = load_spec(&spec)?;
            let parsed_target = PublishTarget::parse(&target)?;
            let lod_ratios: Vec<f64> = lods
                .split(',')
                .filter_map(|s| s.trim().parse::<f64>().ok())
                .collect();
            let opts = PublishOptions {
                target: parsed_target,
                out_dir,
                sculta_source: sculta,
                lod_ratios: if lod_ratios.is_empty() {
                    vec![1.0, 0.5, 0.22]
                } else {
                    lod_ratios
                },
                meshopt: !no_meshopt,
                ktx2,
                skip_gates,
                strict,
            };
            let report = publish_asset(&spec, &bp, &glb, &opts)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.passed {
                std::process::exit(3);
            }
        }
    }
    Ok(())
}
