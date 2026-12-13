//! `bluedraft-mcp`: Stateful interactive stdio JSON-RPC 2.0 MCP server for AI agents.
//!
//! Discover the active tools and their argument schemas through `tools/list`.

use base64::Engine;
use bluedraft_core::build::{run_build_pipeline, BuildOptions};
use bluedraft_core::dfm::{run_dfm_check, DfmOptions, DfmProcess};
use bluedraft_core::diff::run_edge_diff;
use bluedraft_core::ecad::emit_ecad_constraints;
use bluedraft_core::emit::{emit_blueprint_svg, emit_sculta_params};
use bluedraft_core::hierarchy::{
    assemble_glbs_at_depth, emit_child_sculpt_brief, set_part_detail_level, solve_blueprint_tree,
    solve_recursive, spawn_child_blueprint,
};
use bluedraft_core::mesh::OrthoView;
use bluedraft_core::plan::{analyze_missing_pieces, build_scope_tree};
use bluedraft_core::publish::{publish_asset, PublishOptions, PublishTarget};
use bluedraft_core::schema::{
    schema_reference_json, schema_reference_text, BlueprintSpec, DetailLevel, Units,
};
use bluedraft_core::solve::{
    run_query, solve_blueprint, try_var_overrides, QueryRequest, SolvedBlueprint,
};
use bluedraft_core::standards::all_standards;
use bluedraft_core::trace::{
    starter_blueprint_from_profile, trace_image, trace_mesh, ReferenceProfile,
};
use bluedraft_core::verify_geo::verify_geometry;
use bluedraft_core::verify_tex::verify_textures;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

struct Session {
    spec_path: Option<PathBuf>,
    spec: Option<BlueprintSpec>,
    solved: Option<SolvedBlueprint>,
    profiles: Vec<ReferenceProfile>,
}

impl Session {
    fn new() -> Self {
        Self {
            spec_path: None,
            spec: None,
            solved: None,
            profiles: Vec::new(),
        }
    }

    fn ensure_loaded(&mut self, path_arg: Option<&str>) -> Result<(), String> {
        if let Some(p) = path_arg {
            let pb = PathBuf::from(p);
            let raw = std::fs::read_to_string(&pb).map_err(|e| format!("read {p}: {e}"))?;
            let bp: BlueprintSpec = if pb.extension().and_then(|s| s.to_str()) == Some("json") {
                serde_json::from_str(&raw).map_err(|e| format!("parse json: {e}"))?
            } else {
                toml::from_str(&raw).map_err(|e| format!("parse toml: {e}"))?
            };
            let solved = solve_blueprint_tree(&pb).map_err(|e| format!("solve: {e}"))?;
            self.spec_path = Some(pb);
            self.spec = Some(bp);
            self.solved = Some(solved);
        }
        if self.solved.is_none() {
            return Err(
                "no active blueprint loaded; call `load_solve` or pass `spec` path".to_string(),
            );
        }
        Ok(())
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name":"project",
            "description":"Read, pack, unpack, edit a blueprint, or preview a portable .bdproject. The input is a root spec for pack and an archive for all other actions. Output must be new. Preview never runs project code.",
            "inputSchema":{
              "type":"object","required":["action","input"],
              "properties":{
                "action":{"type":"string","enum":["pack","inspect","unpack","edit","preview"]},
                "input":{"type":"string"},"out":{"type":"string"},
                "include":{"type":"array","items":{"type":"string"}},
                "min_engine":{"type":"string","description":"Optional minimum stable solver version for pack"},
                "file":{"type":"string","description":"Project-relative blueprint to edit"},
                "source":{"type":"string","description":"Replacement TOML text"}
              }
            }
        },
        {
            "name": "schema",
            "description": "Return the exact canonical BlueDraft TOML schema enums, constraint/material-rule fields, coordinate conventions, and CLI quick-reference for zero-retry blueprint authoring.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "format": { "type": "string", "enum": ["text", "json"], "default": "text" }
                }
            }
        },
        {
            "name": "standards",
            "description": "List real-world standard components & scale anchors (USB-C, LiPo, PCB, pogo pins, fasteners, ergonomics, game hardware).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "category": { "type": "string", "description": "Optional filter: electronics | fasteners | ergonomics | game_hardware" }
                }
            }
        },
        {
            "name": "trace",
            "description": "Trace a 2D concept/orthographic image or 3D reference mesh (.glb/.obj/.pie) into measured dimensions, smooth 2D silhouette contour, detected features, and optional starter *.bp.toml.",
            "inputSchema": {
                "type": "object",
                "required": ["input"],
                "properties": {
                    "input": { "type": "string" },
                    "units": { "type": "string", "default": "mm" },
                    "view": { "type": "string", "default": "front", "description": "front | side | back | bottom | top | open | subpart_<name>_front" },
                    "width": { "type": "number" },
                    "height": { "type": "number" },
                    "depth": { "type": "number" },
                    "contour": { "type": "boolean", "default": true },
                    "out_blueprint": { "type": "string" },
                    "out_overlay": { "type": "string" }
                }
            }
        },
        {
            "name": "plan_missing",
            "description": "Domain-agnostic analysis of traced views and/or active blueprint: reports missing orthographic/articulated/sub-part views and under-constrained decision directions for the AI to ask the user (zero hardcoded domain questions).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec": { "type": "string", "description": "Optional *.bp.toml spec path" },
                    "profile_paths": { "type": "array", "items": { "type": "string" }, "description": "Optional traced profile JSON files (otherwise uses profiles traced in this session)" }
                }
            }
        },
        {
            "name": "load_solve",
            "description": "Load and solve a *.bp.toml blueprint (optionally recursive across all Russian-doll sub_blueprints), evaluate all constraints & CoM stability, and optionally emit solved_params.sculta, blueprint.json, and blueprint_2d.svg.",
            "inputSchema": {
                "type": "object",
                "required": ["spec"],
                "properties": {
                    "spec": { "type": "string" },
                    "recursive": { "type": "boolean", "default": false },
                    "out_sculta": { "type": "string" },
                    "out_json": { "type": "string" },
                    "out_svg": { "type": "string" }
                }
            }
        },
        {
            "name": "query",
            "description": "Interactively interrogate the active blueprint: cavity_at, max_box, surface_mount, joint_sweep, or summary.",
            "inputSchema": {
                "type": "object",
                "required": ["request"],
                "properties": {
                    "spec": { "type": "string", "description": "Optional spec path if not already loaded" },
                    "request": { "type": "object", "description": "QueryRequest JSON e.g. {\"query\":\"max_box\"}" }
                }
            }
        },
        {
            "name": "try_patch",
            "description": "Test what-if variable overrides on the active blueprint and get exact millimeter constraint & CoM deltas before committing.",
            "inputSchema": {
                "type": "object",
                "required": ["overrides"],
                "properties": {
                    "spec": { "type": "string" },
                    "overrides": { "type": "object", "additionalProperties": { "type": "number" } },
                    "commit": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "diff",
            "description": "WrongNebula-style Red/Blue/Black edge-alignment diff between reference (image/3D) and candidate (render/3D), with optional part_filter glob for isolated sub-parts. Returns IoU, Edge F1, Chamfer, drift clusters, and inline overlay PNG.",
            "inputSchema": {
                "type": "object",
                "required": ["reference", "candidate"],
                "properties": {
                    "reference": { "type": "string" },
                    "candidate": { "type": "string" },
                    "view": { "type": "string", "default": "front" },
                    "size": { "type": "integer", "default": 768 },
                    "ref_width": { "type": "number" },
                    "part_filter": { "type": "string", "description": "Optional glob pattern to diff a single hero sub-part e.g. 'earbud_left*'" },
                    "out_overlay": { "type": "string" }
                }
            }
        },
        {
            "name": "spawn_child",
            "description": "Spawn a Russian-doll child blueprint from a parent's part slot, automatically inheriting the slot's cavity envelope and mating ports, and optionally emitting a self-contained `<stem>.brief.md` for parallel subagent sculpting.",
            "inputSchema": {
                "type": "object",
                "required": ["parent_spec", "part", "out"],
                "properties": {
                    "parent_spec": { "type": "string" },
                    "part": { "type": "string" },
                    "out": { "type": "string" },
                    "link_parent": { "type": "boolean", "default": true },
                    "emit_brief": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "assemble",
            "description": "Recursively solve contract checks and compose independently sculpted child GLBs into a parent GLB at exact mount coordinates.",
            "inputSchema": {
                "type": "object",
                "required": ["spec", "root_glb", "out"],
                "properties": {
                    "spec": { "type": "string" },
                    "root_glb": { "type": "string" },
                    "children": { "type": "object", "additionalProperties": { "type": "string" } },
                    "out": { "type": "string" }
                }
            }
        },
        {
            "name": "verify",
            "description": "Run strict geometry (CC=1, Z-fighting, swept kinematics, drift, bevels) and/or texture/UV/PBR calibration verification on a compiled .glb.",
            "inputSchema": {
                "type": "object",
                "required": ["glb"],
                "properties": {
                    "spec": { "type": "string" },
                    "glb": { "type": "string" },
                    "mode": { "type": "string", "enum": ["geo", "tex", "both"], "default": "both" },
                    "sweep_steps": { "type": "integer", "default": 36 }
                }
            }
        },
        {
            "name": "scope_tree",
            "description": "Inspect the full recursive Russian-doll depth tree (`L0 -> L1 -> L2`) including active/collapsed branches, ECAD-ready boards, and expandable/collapsible sub-assemblies.",
            "inputSchema": {
                "type": "object",
                "required": ["spec"],
                "properties": {
                    "spec": { "type": "string" }
                }
            }
        },
        {
            "name": "set_depth",
            "description": "Surgically switch any part's Russian-doll `detail_level` (`proxy` | `shell` | `expanded`) inside `.bp.toml` while preserving comments and formatting.",
            "inputSchema": {
                "type": "object",
                "required": ["spec", "part", "level"],
                "properties": {
                    "spec": { "type": "string" },
                    "part": { "type": "string" },
                    "level": { "type": "string", "enum": ["proxy", "shell", "expanded"] },
                    "dry_run": { "type": "boolean", "default": false }
                }
            }
        },
        {
            "name": "emit_ecad",
            "description": "Emit pure-Rust MCAD->ECAD mechanical contract (`pcb_constraints.json`) for all `pcb_fr4` boards in the blueprint tree (board outline, mounting holes, mated ports, actuator pads, mounted components, and enclosure keepouts).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec": { "type": "string" },
                    "glb": { "type": "string", "description": "Optional compiled/assembled .glb to refine outline bounds and extract drilled mesh bores" },
                    "out": { "type": "string", "description": "Optional output path for pcb_constraints.json" }
                }
            }
        },
        {
            "name": "dfm",
            "description": "Run pure-Rust Design-for-Manufacturability audit on a compiled .glb (ray-cast wall thickness, >45deg overhang & optimal print orientation, mated bore/sliding clearance, and optional 3D heatmap samples).",
            "inputSchema": {
                "type": "object",
                "required": ["glb"],
                "properties": {
                    "spec": { "type": "string" },
                    "glb": { "type": "string" },
                    "process": { "type": "string", "enum": ["fdm", "sla", "mold", "cnc"], "default": "fdm" },
                    "min_wall": { "type": "number" },
                    "max_overhang_deg": { "type": "number" },
                    "heatmap": { "type": "boolean", "default": false },
                    "out": { "type": "string" }
                }
            }
        },
        {
            "name": "preflight",
            "description": "Read-only static build inspection. Returns passed, selected geometry sources, bindings and diagnostics with paths and lines. No tools or scripts are run. Use native_only=true before build.",
            "annotations": {"readOnlyHint": true},
            "inputSchema": {
                "type": "object",
                "required": ["spec"],
                "properties": {
                    "spec": { "type": "string" },
                    "native_only": { "type": "boolean", "default": false },
                    "skip_bake": { "type": "boolean", "default": false },
                    "skip_dfm": { "type": "boolean", "default": false },
                    "dfm_process": { "type": "string", "enum": ["fdm", "sla", "mold", "cnc"] },
                    "max_depth": { "type": "integer", "minimum": 0 },
                    "strict": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "build",
            "description": "Run the content-hashed incremental BlueDraft build DAG (solve -> parallel sculta -> assemble -> emit-ecad -> verify-geo -> dfm -> decals -> bake -> animate -> verify-tex) skipping unchanged stages.",
            "inputSchema": {
                "type": "object",
                "required": ["spec"],
                "properties": {
                    "spec": { "type": "string" },
                    "native_only": { "type": "boolean", "default": false, "description":"Block project script hooks and unknown operations before building." },
                    "force": { "type": "boolean", "default": false },
                    "dry_run": { "type": "boolean", "default": false },
                    "skip_bake": { "type": "boolean", "default": false },
                    "skip_dfm": { "type": "boolean", "default": false },
                    "dfm_process": { "type": "string", "enum": ["fdm", "sla", "mold", "cnc"] },
                    "max_depth": { "type": "integer", "description": "Optional recursion depth cap (0=exterior+proxies, 1=L1 modules)" },
                    "emit_proxies": { "type": "boolean", "default": true },
                    "strict": { "type": "boolean", "default": true }
                }
            }
        },
        {
            "name": "publish",
            "description": "One-command verified export pipeline: gates (solve + verify-geo + verify-tex + gltf_validator) followed by Game Engine packaging (LOD0/LOD1/LOD2 + Meshopt + optional Basis UASTC KTX2) and/or watertight 3D-Print/CAD packaging (.stl + multi-part .3mf + optional .step) with publish_manifest.json.",
            "inputSchema": {
                "type": "object",
                "required": ["glb", "out_dir"],
                "properties": {
                    "spec": { "type": "string" },
                    "glb": { "type": "string" },
                    "target": { "type": "string", "enum": ["game", "threejs", "godot", "unreal", "print", "all"], "default": "game" },
                    "out_dir": { "type": "string" },
                    "sculta": { "type": "string" },
                    "meshopt": { "type": "boolean", "default": true },
                    "ktx2": { "type": "boolean", "default": false },
                    "skip_gates": { "type": "boolean", "default": false },
                    "strict": { "type": "boolean", "default": false }
                }
            }
        }
    ])
}

fn handle_tool_call(session: &mut Session, name: &str, args: &Value) -> Value {
    match name {
        "project" => {
            use bluedraft_core::project::Project;
            let run = || -> anyhow::Result<Value> {
                let arg = |name: &str| {
                    args[name]
                        .as_str()
                        .ok_or_else(|| anyhow::anyhow!("missing {name}"))
                };
                let action = arg("action")?;
                let input = Path::new(arg("input")?);
                let p = if action == "pack" {
                    let files: Vec<String> = match args.get("include") {
                        Some(x) => serde_json::from_value(x.clone())?,
                        None => vec![],
                    };
                    let minimum = args
                        .get("min_engine")
                        .map(|_| arg("min_engine").map(str::to_owned))
                        .transpose()?;
                    Project::pack(input, &files)?.with_min_engine(minimum)?
                } else {
                    Project::read(input)?
                };
                if action == "inspect" {
                    return Ok(p.inspect());
                }
                let out = Path::new(arg("out")?);
                match action {
                    "pack" => p.save(out)?,
                    "unpack" => {
                        p.unpack(out)?;
                    }
                    "preview" => return p.preview(out),
                    "edit" => {
                        let edited = p.edit(arg("file")?, arg("source")?)?;
                        edited.save(out)?;
                        return Ok(edited.inspect());
                    }
                    _ => anyhow::bail!("unknown project action"),
                }
                Ok(p.inspect())
            };
            match run() {
                Ok(value) => ok_text(value.to_string()),
                Err(error) => err_text(format!("{error:#}")),
            }
        }
        "schema" => {
            let fmt = args
                .get("format")
                .and_then(|v| v.as_str())
                .unwrap_or("text");
            if fmt == "json" {
                ok_text(serde_json::to_string_pretty(&schema_reference_json()).unwrap_or_default())
            } else {
                ok_text(schema_reference_text())
            }
        }
        "standards" => {
            let cat = args.get("category").and_then(|v| v.as_str());
            let items: Vec<_> = all_standards()
                .iter()
                .filter(|s| cat.map(|c| s.category == c).unwrap_or(true))
                .collect();
            ok_text(serde_json::to_string_pretty(&items).unwrap_or_default())
        }
        "trace" => {
            let Some(inp) = args.get("input").and_then(|v| v.as_str()) else {
                return err_text("missing `input`");
            };
            let u = match args.get("units").and_then(|v| v.as_str()).unwrap_or("mm") {
                "m" => Units::M,
                "cm" => Units::Cm,
                _ => Units::Mm,
            };
            let path = Path::new(inp);
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let view = args.get("view").and_then(|v| v.as_str()).unwrap_or("front");
            let contour = args
                .get("contour")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let out_ov = args
                .get("out_overlay")
                .and_then(|v| v.as_str())
                .map(Path::new);
            let res = if matches!(ext.as_str(), "glb" | "gltf" | "obj" | "pie") {
                trace_mesh(path, u, 9)
            } else {
                trace_image(
                    path,
                    u,
                    view,
                    args.get("width").and_then(|v| v.as_f64()),
                    args.get("height").and_then(|v| v.as_f64()),
                    args.get("depth").and_then(|v| v.as_f64()),
                    contour,
                    out_ov,
                )
            };
            match res {
                Ok(prof) => {
                    session.profiles.push(prof.clone());
                    if let Some(ob) = args.get("out_blueprint").and_then(|v| v.as_str()) {
                        let nm = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
                        let bp = starter_blueprint_from_profile(nm, &prof);
                        if let Ok(t) = toml::to_string_pretty(&bp) {
                            let _ = std::fs::write(ob, t);
                        }
                    }
                    ok_text(serde_json::to_string_pretty(&prof).unwrap_or_default())
                }
                Err(e) => err_text(format!("{e}")),
            }
        }
        "plan_missing" => {
            if let Some(sp) = args.get("spec").and_then(|v| v.as_str()) {
                if let Err(e) = session.ensure_loaded(Some(sp)) {
                    return err_text(e);
                }
            }
            let mut profs = session.profiles.clone();
            if let Some(arr) = args.get("profile_paths").and_then(|v| v.as_array()) {
                profs.clear();
                for p in arr {
                    if let Some(ps) = p.as_str() {
                        match std::fs::read_to_string(ps).and_then(|s| {
                            serde_json::from_str::<ReferenceProfile>(&s)
                                .map_err(std::io::Error::other)
                        }) {
                            Ok(pr) => profs.push(pr),
                            Err(e) => return err_text(format!("profile {ps}: {e}")),
                        }
                    }
                }
            }
            let plan = analyze_missing_pieces(&profs, session.spec.as_ref());
            ok_text(serde_json::to_string_pretty(&plan).unwrap_or_default())
        }
        "load_solve" => {
            let spec_str = args.get("spec").and_then(|v| v.as_str());
            if let Err(e) = session.ensure_loaded(spec_str) {
                return err_text(e);
            }
            let solved = session.solved.as_ref().unwrap();
            if let Some(os) = args.get("out_sculta").and_then(|v| v.as_str()) {
                let _ = std::fs::write(os, emit_sculta_params(solved));
            }
            if let Some(oj) = args.get("out_json").and_then(|v| v.as_str()) {
                if let Ok(j) = serde_json::to_string_pretty(solved) {
                    let _ = std::fs::write(oj, j);
                }
            }
            if let Some(ov) = args.get("out_svg").and_then(|v| v.as_str()) {
                let _ = std::fs::write(ov, emit_blueprint_svg(solved));
            }
            if args
                .get("recursive")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                if let Some(sp) = &session.spec_path {
                    match solve_recursive(sp) {
                        Ok(rec) => {
                            return ok_text(serde_json::to_string_pretty(&rec).unwrap_or_default())
                        }
                        Err(e) => return err_text(format!("solve_recursive: {e}")),
                    }
                }
            }
            ok_text(serde_json::to_string_pretty(solved).unwrap_or_default())
        }
        "query" => {
            if let Err(e) = session.ensure_loaded(args.get("spec").and_then(|v| v.as_str())) {
                return err_text(e);
            }
            let Some(req_val) = args.get("request") else {
                return err_text("missing `request`");
            };
            match serde_json::from_value::<QueryRequest>(req_val.clone()) {
                Ok(req) => {
                    let resp = run_query(session.solved.as_ref().unwrap(), &req);
                    ok_text(serde_json::to_string_pretty(&resp).unwrap_or_default())
                }
                Err(e) => err_text(format!("invalid query request: {e}")),
            }
        }
        "try_patch" => {
            if let Err(e) = session.ensure_loaded(args.get("spec").and_then(|v| v.as_str())) {
                return err_text(e);
            }
            let mut overrides = BTreeMap::new();
            if let Some(obj) = args.get("overrides").and_then(|v| v.as_object()) {
                for (k, v) in obj {
                    if let Some(n) = v.as_f64() {
                        overrides.insert(k.clone(), n);
                    }
                }
            }
            let commit = args
                .get("commit")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            match try_var_overrides(session.spec.as_ref().unwrap(), &overrides) {
                Ok((rep, patched)) => {
                    if commit {
                        if let Ok(solved) = solve_blueprint(&patched) {
                            if let Some(p) = &session.spec_path {
                                if let Ok(s) = toml::to_string_pretty(&patched) {
                                    let _ = std::fs::write(p, s);
                                }
                            }
                            session.spec = Some(patched);
                            session.solved = Some(solved);
                        }
                    }
                    ok_text(serde_json::to_string_pretty(&rep).unwrap_or_default())
                }
                Err(e) => err_text(format!("{e}")),
            }
        }
        "diff" => {
            let Some(r) = args.get("reference").and_then(|v| v.as_str()) else {
                return err_text("missing `reference`");
            };
            let Some(c) = args.get("candidate").and_then(|v| v.as_str()) else {
                return err_text("missing `candidate`");
            };
            let view_s = args.get("view").and_then(|v| v.as_str()).unwrap_or("front");
            let view = match OrthoView::parse(view_s) {
                Ok(v) => v,
                Err(e) => return err_text(format!("{e}")),
            };
            let size = args.get("size").and_then(|v| v.as_u64()).unwrap_or(768) as u32;
            let ref_w = args.get("ref_width").and_then(|v| v.as_f64());
            let tmp_ov = args
                .get("out_overlay")
                .and_then(|v| v.as_str())
                .map(PathBuf::from)
                .unwrap_or_else(|| std::env::temp_dir().join("bluedraft_mcp_diff.png"));
            let part_filter = args.get("part_filter").and_then(|v| v.as_str());
            match run_edge_diff(
                Path::new(r),
                Path::new(c),
                view,
                size,
                ref_w,
                1000.0,
                0.85,
                part_filter,
                Some(&tmp_ov),
            ) {
                Ok(rep) => {
                    let mut content = vec![json!({
                        "type": "text",
                        "text": serde_json::to_string_pretty(&rep).unwrap_or_default()
                    })];
                    if let Ok(bytes) = std::fs::read(&tmp_ov) {
                        content.push(json!({
                            "type": "image",
                            "data": base64::engine::general_purpose::STANDARD.encode(bytes),
                            "mimeType": "image/png"
                        }));
                    }
                    json!({ "content": content, "isError": false })
                }
                Err(e) => err_text(format!("{e}")),
            }
        }
        "spawn_child" => {
            let Some(parent_spec_s) = args.get("parent_spec").and_then(|v| v.as_str()) else {
                return err_text("missing `parent_spec`");
            };
            let Some(part_id) = args.get("part").and_then(|v| v.as_str()) else {
                return err_text("missing `part`");
            };
            let Some(out_s) = args.get("out").and_then(|v| v.as_str()) else {
                return err_text("missing `out`");
            };
            let link_parent = args
                .get("link_parent")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let emit_brief = args
                .get("emit_brief")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            if let Err(e) = session.ensure_loaded(Some(parent_spec_s)) {
                return err_text(e);
            }
            let parent_path = Path::new(parent_spec_s);
            let out_path = Path::new(out_s);
            match spawn_child_blueprint(
                session.spec.as_ref().unwrap(),
                parent_path,
                part_id,
                out_path,
            ) {
                Ok((child_spec, updated_parent)) => {
                    if let Some(p) = out_path.parent() {
                        let _ = std::fs::create_dir_all(p);
                    }
                    if let Err(e) = toml::to_string_pretty(&child_spec)
                        .map_err(|e| format!("{e}"))
                        .and_then(|s| std::fs::write(out_path, s).map_err(|e| format!("{e}")))
                    {
                        return err_text(format!("write child blueprint: {e}"));
                    }
                    if link_parent {
                        if let Ok(s) = toml::to_string_pretty(&updated_parent) {
                            let _ = std::fs::write(parent_path, s);
                        }
                        if let Ok(solved) = solve_blueprint(&updated_parent) {
                            session.spec = Some(updated_parent);
                            session.solved = Some(solved);
                        }
                    }
                    let brief_path = if emit_brief {
                        let stem = out_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("child");
                        let clean = stem.strip_suffix(".bp").unwrap_or(stem);
                        let bp_file = out_path
                            .parent()
                            .unwrap_or(Path::new("."))
                            .join(format!("{clean}.brief.md"));
                        if let Ok(md) = emit_child_sculpt_brief(&child_spec, out_path) {
                            let _ = std::fs::write(&bp_file, md);
                            Some(bp_file.display().to_string())
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    ok_text(
                        serde_json::to_string_pretty(&json!({
                            "child_path": out_s,
                            "part": part_id,
                            "linked_parent": link_parent,
                            "brief_path": brief_path,
                            "child_envelope": child_spec.envelope
                        }))
                        .unwrap_or_default(),
                    )
                }
                Err(e) => err_text(format!("spawn_child: {e}")),
            }
        }
        "assemble" => {
            let Some(spec_s) = args.get("spec").and_then(|v| v.as_str()) else {
                return err_text("missing `spec`");
            };
            let Some(root_glb_s) = args.get("root_glb").and_then(|v| v.as_str()) else {
                return err_text("missing `root_glb`");
            };
            let Some(out_s) = args.get("out").and_then(|v| v.as_str()) else {
                return err_text("missing `out`");
            };
            let mut overrides = BTreeMap::new();
            if let Some(obj) = args.get("children").and_then(|v| v.as_object()) {
                for (k, v) in obj {
                    if let Some(p) = v.as_str() {
                        overrides.insert(k.clone(), PathBuf::from(p));
                    }
                }
            }
            let max_depth = args
                .get("max_depth")
                .and_then(|v| v.as_u64())
                .map(|n| n as u32);
            let emit_proxies = args
                .get("emit_proxies")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            match assemble_glbs_at_depth(
                Path::new(spec_s),
                Path::new(root_glb_s),
                &overrides,
                Path::new(out_s),
                max_depth,
                emit_proxies,
            ) {
                Ok(rep) => ok_text(serde_json::to_string_pretty(&rep).unwrap_or_default()),
                Err(e) => err_text(format!("assemble: {e}")),
            }
        }
        "scope_tree" => {
            let Some(sp) = args.get("spec").and_then(|v| v.as_str()) else {
                return err_text("missing `spec`");
            };
            match build_scope_tree(Path::new(sp)) {
                Ok(rep) => ok_text(serde_json::to_string_pretty(&rep).unwrap_or_default()),
                Err(e) => err_text(format!("scope_tree: {e}")),
            }
        }
        "set_depth" => {
            let Some(sp) = args.get("spec").and_then(|v| v.as_str()) else {
                return err_text("missing `spec`");
            };
            let Some(part) = args.get("part").and_then(|v| v.as_str()) else {
                return err_text("missing `part`");
            };
            let Some(lvl) = args.get("level").and_then(|v| v.as_str()) else {
                return err_text("missing `level`");
            };
            let dl = match lvl.to_ascii_lowercase().as_str() {
                "proxy" => DetailLevel::Proxy,
                "shell" => DetailLevel::Shell,
                "expanded" => DetailLevel::Expanded,
                _ => return err_text(format!("invalid level {lvl:?}")),
            };
            let dry = args
                .get("dry_run")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            match set_part_detail_level(Path::new(sp), part, dl, dry) {
                Ok((prev, next)) => ok_text(
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "part": part,
                        "previous_level": prev,
                        "new_level": next,
                        "dry_run": dry
                    }))
                    .unwrap_or_default(),
                ),
                Err(e) => err_text(format!("set_depth: {e}")),
            }
        }
        "verify" => {
            if let Err(e) = session.ensure_loaded(args.get("spec").and_then(|v| v.as_str())) {
                return err_text(e);
            }
            let Some(glb) = args.get("glb").and_then(|v| v.as_str()) else {
                return err_text("missing `glb`");
            };
            let mode = args.get("mode").and_then(|v| v.as_str()).unwrap_or("both");
            let steps = args
                .get("sweep_steps")
                .and_then(|v| v.as_u64())
                .unwrap_or(36) as usize;
            let spec = session.spec.as_ref().unwrap();
            let solved = session.solved.as_ref().unwrap();
            let mut out = serde_json::Map::new();
            if mode == "geo" || mode == "both" {
                match verify_geometry(Path::new(glb), solved, &[], None, steps) {
                    Ok(g) => {
                        out.insert("geo".to_string(), serde_json::to_value(g).unwrap());
                    }
                    Err(e) => return err_text(format!("verify_geo: {e}")),
                }
            }
            if mode == "tex" || mode == "both" {
                match verify_textures(
                    Path::new(glb),
                    solved,
                    &spec.meta.budget,
                    &spec.material_rules,
                ) {
                    Ok(t) => {
                        out.insert("tex".to_string(), serde_json::to_value(t).unwrap());
                    }
                    Err(e) => return err_text(format!("verify_tex: {e}")),
                }
            }
            ok_text(serde_json::to_string_pretty(&Value::Object(out)).unwrap_or_default())
        }
        "emit_ecad" => {
            if let Err(e) = session.ensure_loaded(args.get("spec").and_then(|v| v.as_str())) {
                return err_text(e);
            }
            let solved = session.solved.as_ref().unwrap();
            let glb = args.get("glb").and_then(|v| v.as_str()).map(Path::new);
            match emit_ecad_constraints(solved, glb) {
                Ok(rep) => {
                    let s = serde_json::to_string_pretty(&rep).unwrap_or_default();
                    if let Some(op) = args.get("out").and_then(|v| v.as_str()) {
                        let _ = std::fs::write(op, &s);
                    }
                    ok_text(s)
                }
                Err(e) => err_text(format!("emit_ecad: {e}")),
            }
        }
        "dfm" => {
            if let Err(e) = session.ensure_loaded(args.get("spec").and_then(|v| v.as_str())) {
                return err_text(e);
            }
            let Some(glb) = args.get("glb").and_then(|v| v.as_str()) else {
                return err_text("missing `glb`");
            };
            let proc_s = args
                .get("process")
                .and_then(|v| v.as_str())
                .unwrap_or("fdm");
            let proc = match DfmProcess::parse(proc_s) {
                Ok(p) => p,
                Err(e) => return err_text(format!("{e}")),
            };
            let opts = DfmOptions {
                process: proc,
                min_wall_mm: args.get("min_wall").and_then(|v| v.as_f64()),
                max_overhang_deg: args.get("max_overhang_deg").and_then(|v| v.as_f64()),
                include_heatmap: args
                    .get("heatmap")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                ..DfmOptions::default()
            };
            let solved = session.solved.as_ref().unwrap();
            match run_dfm_check(Path::new(glb), solved, &opts) {
                Ok(rep) => {
                    let s = serde_json::to_string_pretty(&rep).unwrap_or_default();
                    if let Some(op) = args.get("out").and_then(|v| v.as_str()) {
                        let _ = std::fs::write(op, &s);
                    }
                    ok_text(s)
                }
                Err(e) => err_text(format!("dfm: {e}")),
            }
        }
        "preflight" | "build" => {
            let Some(sp) = args.get("spec").and_then(|v| v.as_str()) else {
                return err_text("missing `spec`");
            };
            let dfm_proc = match args.get("dfm_process").and_then(|v| v.as_str()) {
                Some(s) => match DfmProcess::parse(s) {
                    Ok(p) => Some(p),
                    Err(e) => return err_text(format!("{e}")),
                },
                None => None,
            };
            let opts = BuildOptions {
                native_only: args
                    .get("native_only")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                force: args.get("force").and_then(|v| v.as_bool()).unwrap_or(false),
                dry_run: args
                    .get("dry_run")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                skip_bake: args
                    .get("skip_bake")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                skip_dfm: args
                    .get("skip_dfm")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                strict: args.get("strict").and_then(|v| v.as_bool()).unwrap_or(true),
                dfm_process: dfm_proc,
                max_depth: args
                    .get("max_depth")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as u32),
                emit_proxies: args
                    .get("emit_proxies")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                ..BuildOptions::default()
            };
            if name == "preflight" {
                let report = bluedraft_core::build::preflight(Path::new(sp), &opts);
                return ok_text(serde_json::to_string_pretty(&report).unwrap_or_default());
            }
            match run_build_pipeline(Path::new(sp), &opts) {
                Ok(rep) => ok_text(serde_json::to_string_pretty(&rep).unwrap_or_default()),
                Err(e) => err_text(format!("build: {e}")),
            }
        }
        "publish" => {
            if let Err(e) = session.ensure_loaded(args.get("spec").and_then(|v| v.as_str())) {
                return err_text(e);
            }
            let Some(glb) = args.get("glb").and_then(|v| v.as_str()) else {
                return err_text("missing `glb`");
            };
            let Some(out_dir) = args.get("out_dir").and_then(|v| v.as_str()) else {
                return err_text("missing `out_dir`");
            };
            let target_s = args
                .get("target")
                .and_then(|v| v.as_str())
                .unwrap_or("game");
            let target = match PublishTarget::parse(target_s) {
                Ok(t) => t,
                Err(e) => return err_text(format!("{e}")),
            };
            let opts = PublishOptions {
                target,
                out_dir: PathBuf::from(out_dir),
                sculta_source: args
                    .get("sculta")
                    .and_then(|v| v.as_str())
                    .map(PathBuf::from),
                lod_ratios: vec![1.0, 0.5, 0.22],
                meshopt: args
                    .get("meshopt")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                ktx2: args.get("ktx2").and_then(|v| v.as_bool()).unwrap_or(false),
                skip_gates: args
                    .get("skip_gates")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                strict: args
                    .get("strict")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            };
            let spec_path = session.spec_path.as_ref().unwrap();
            let spec = session.spec.as_ref().unwrap();
            match publish_asset(spec_path, spec, Path::new(glb), &opts) {
                Ok(rep) => ok_text(serde_json::to_string_pretty(&rep).unwrap_or_default()),
                Err(e) => err_text(format!("publish: {e}")),
            }
        }
        other => err_text(format!("unknown tool {other:?}")),
    }
}

fn ok_text(s: String) -> Value {
    json!({
        "content": [{ "type": "text", "text": s }],
        "isError": false
    })
}

fn err_text(s: impl Into<String>) -> Value {
    json!({
        "content": [{ "type": "text", "text": s.into() }],
        "isError": true
    })
}

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut session = Session::new();

    for line in stdin.lock().lines() {
        let Ok(line) = line else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
        let resp = match method {
            "initialize" => Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "bluedraft-mcp", "version": env!("CARGO_PKG_VERSION") },
                    "instructions": concat!(
                        "Reuse the current BlueDraft project and supplied geometry. ",
                        "Keep dimensions, placements, joints and constraints in the blueprint. ",
                        "Bind editable Sculta geometry to blueprint parameters. ",
                        "Use preflight with native_only=true. Resolve errors before calling build with the same options. ",
                        "Use shared Sculta def functions in [build].geometry_libraries for reusable geometry. ",
                        "Use the native build and verification tools in trusted workspaces. ",
                        "Do not write custom scripts to generate geometry, assemble meshes or replace build steps. ",
                        "Report any unsupported operation. When using Companion, verify the model opens ",
                        "in the same project and return its local link."
                    )
                }
            })),
            "notifications/initialized" => None,
            "tools/list" => Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tool_definitions() }
            })),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(json!({}));
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or(json!({}));
                let result = handle_tool_call(&mut session, name, &args);
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": result
                }))
            }
            _ => id.map(|req_id| {
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": { "code": -32601, "message": format!("method not found: {method}") }
                })
            }),
        };
        if let Some(r) = resp {
            let _ = writeln!(out, "{}", r);
            let _ = out.flush();
        }
    }
}
