#![recursion_limit = "256"]
//! `bluedraft-mcp`: Stateful interactive stdio JSON-RPC 2.0 MCP server for AI agents.
//!
//! Discover the active tools and their argument schemas through `tools/list`.

use base64::Engine;
use bluedraft_core::build::{preflight, run_build_pipeline, BuildOptions};
use bluedraft_core::dfm::{run_dfm_check, DfmOptions, DfmProcess};
use bluedraft_core::diff::{run_edge_diff_with_options, EdgeDiffOptions};
use bluedraft_core::lookdev::{
    fit_camera_response, load_prior_weights_json, solve_lighting_multiview_with_locks,
    LightingViewInput, RegistrationMode, SolveLightingOptions, TieGroupSpec,
    DEFAULT_MIN_SUPPORT_PX, DEFAULT_SUPPORT_THRESHOLD,
};
use bluedraft_core::ecad::emit_ecad_constraints;
use bluedraft_core::emit::{emit_blueprint_svg, emit_sculta_params};
use bluedraft_core::fit_vars::{run_fit_vars, FitRef, FitVarsOptions};
use bluedraft_core::hierarchy::{
    assemble_glbs_at_depth, emit_child_sculpt_brief, set_part_detail_level, solve_blueprint_tree,
    solve_recursive, spawn_child_blueprint,
};
use bluedraft_core::mesh::OrthoView;
use bluedraft_core::plan::{analyze_missing_pieces, build_scope_tree};
use bluedraft_core::publish::{publish_asset, PublishOptions, PublishTarget};
use bluedraft_core::schema::{
    blueprint_template, list_blueprint_templates, parse_blueprint_toml, schema_reference_compact,
    schema_reference_filtered, schema_reference_json, schema_reference_text, BlueprintSpec,
    DetailLevel, Units,
};
use bluedraft_core::solve::{
    run_query, solve_blueprint, try_var_overrides, QueryRequest, SolvedBlueprint,
};
use bluedraft_core::standards::all_standards;
use bluedraft_core::trace::{
    starter_blueprint_from_profile, trace_image, trace_mesh, ReferenceProfile,
};
use bluedraft_core::verify_geo::verify_geometry;
use bluedraft_core::verify_mech::verify_mechanics;
use bluedraft_core::verify_tex::verify_textures;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

#[path = "../../bluedraft-cli/src/mate_report.rs"]
mod mate_report;
#[path = "../../bluedraft-cli/src/probe_io.rs"]
mod probe_io;
#[path = "../../bluedraft-cli/src/character_motion.rs"]
mod character_motion;

fn motion_ops() -> Vec<&'static str> {
    let mut ops = vec!["capabilities","perform","infer_rig","auto_rig","organic_rig","organic_perform","bind_surface_pins","eval_surface_pins","observe_video_motion","observe_frames","evaluate_loads","precut","precut_chain","axial_release","support_release","audit_skin_fold","breakable_prop"];
    ops.extend(character_motion::OPS.iter().map(|&(op, _)| op));
    ops
}

struct Session {
    loaded_digest: Option<String>,
    spec_path: Option<PathBuf>,
    spec: Option<BlueprintSpec>,
    solved: Option<SolvedBlueprint>,
    profiles: Vec<ReferenceProfile>,
}

impl Session {
    fn new() -> Self {
        Self {
            loaded_digest: None,
            spec_path: None,
            spec: None,
            solved: None,
            profiles: Vec::new(),
        }
    }

    // Re-read the full tree for every verification. Even a byte-identical
    // root may now reference an edited mate in a child blueprint.
    fn refresh(&mut self, args: &Value) -> Result<(), String> {
        let path = match args.get("spec") {
            Some(Value::String(s)) => Some(s.clone()),
            None => self.spec_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            _ => {
                self.clear_blueprint();
                return Err("spec must be a blueprint path".into());
            }
        };
        self.ensure_loaded(path.as_deref())
    }

    fn clear_blueprint(&mut self) {
        self.loaded_digest = None;
        self.spec_path = None;
        self.spec = None;
        self.solved = None;
    }

    fn ensure_loaded(&mut self, path_arg: Option<&str>) -> Result<(), String> {
        if let Some(p) = path_arg {
            // A failed switch must not leave the previous assembly active.
            self.clear_blueprint();
            let pb = PathBuf::from(p);
            let raw = std::fs::read_to_string(&pb).map_err(|e| format!("read {p}: {e}"))?;
            let bp: BlueprintSpec = if pb.extension().and_then(|s| s.to_str()) == Some("json") {
                serde_json::from_str(&raw).map_err(|e| format!("parse json: {e}"))?
            } else {
                parse_blueprint_toml(&raw).map_err(|e| format!("parse toml: {e}"))?
            };
            let solved = solve_blueprint_tree(&pb).map_err(|e| format!("solve: {e}"))?;
            self.loaded_digest = Some(bluedraft_core::digest::sha256_hex(raw.as_bytes()));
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
    let mark_tool = json!({
        "name":"spatial_mark",
        "description":"Save reviewed still-image strokes against an exact local image and revision. Coordinates are in image_size pixels. No automatic claims about material condition or motion.",
        "inputSchema":{"type":"object","required":["interpretation","image","revision","marks"],"properties":{
            "interpretation":{"type":"string"},"image":{"type":"string"},"revision":{"type":"string"},
            "marks":{"type":"array","maxItems":64,"items":{"type":"object","required":["kind","points_px"],"properties":{
                "kind":{"enum":["edge","lattice","plate","keep_open","unknown"]},"radius_px":{"type":"number"},"pitch_px":{"type":"number"},
                "points_px":{"type":"array","maxItems":32,"items":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"number"}}}
            }}}
        }}
    });
    let triage_tool = json!({
        "name":"spatial_triage",
        "description":"Composite 1-call spatial intake: runs offline interpret + automatic spatial_propose (repeated lattice, general shape with optional side_image visual hull, tracked motion, or rolling assembly) + plan_missing and returns compact blocking claims, bounded proposal questions, and next_action in a single turn.",
        "inputSchema":{"type":"object","required":["input","out"],"properties":{
            "input":{"type":"string","description":"Path to local image, clip, or depth/RGB bundle JSON"},
            "side_image":{"type":"string","description":"Optional side ortho image for dual-view visual-hull depth carving on still captures"},
            "side_facing":{"type":"string","enum":["left","right"],"default":"left","description":"Direction subject front faces in side_image (left = OrthoView::Right, right = OrthoView::Left)"},
            "top_image":{"type":"string","description":"Optional top ortho plan image for 3-view visual-hull plan extrusion"},
            "out":{"type":"string","description":"Output spatial/ directory path"},
            "subject":{"type":"string"},
            "width_mm":{"type":"number","exclusiveMinimum":0},
            "propose":{"type":"boolean","default":true,"description":"Automatically run spatial_propose when applicable"}
        }}
    });
    let commit_tool = json!({
        "name":"spatial_commit",
        "description":"Composite 1-call spatial resolution: atomically applies a batch of claim decisions and/or bounded proposal answers, optionally emits the native [layout] blueprint, and optionally runs native-only preflight in a single turn.",
        "inputSchema":{"type":"object","required":["interpretation"],"properties":{
            "interpretation":{"type":"string"},
            "decisions":{"type":"object","description":"Map of claim_id -> {choice, width_mm?}","additionalProperties":{"type":"object","required":["choice"],"properties":{"choice":{"type":"string","enum":["set_width","relative_only","preserve_damage","intentional","as_seen","proxy"]},"width_mm":{"type":"number","exclusiveMinimum":0}}}},
            "proposal":{"type":"object","required":["image","proposal_id","answers"],"properties":{"image":{"type":"string"},"side_image":{"type":"string"},"side_facing":{"type":"string","enum":["left","right"]},"top_image":{"type":"string"},"proposal_id":{"type":"string"},"answers":{"type":"object","maxProperties":5,"additionalProperties":{"enum":["yes","no","unknown"]}}}},
            "emit_layout_out":{"type":"string","description":"Optional .bp.toml path in the parent of spatial/"},
            "surface_source":{"type":"string","description":"Optional original RGB still for decal sampling"},
            "preflight":{"type":"boolean","default":false,"description":"Run native-only strict preflight on emit_layout_out"}
        }}
    });
    let fit_tool = json!({
        "name":"fit_vars",
        "description":"Zero-LLM closed-loop parametric variable auto-fitter: optimizes editable scalar [vars] inside a .bp.toml against 1+ reference views (front/side/top/back/left/right) and/or physical articulated tip-over stability (balance=true) via parallel constraint-aware coordinate search + Nelder-Mead simplex.",
        "inputSchema":{"type":"object","required":["spec"],"properties":{
            "spec":{"type":"string","description":"Path to *.bp.toml blueprint"},
            "refs":{"type":"object","description":"Optional map of view name (front|side|right|left|back|top|bottom) -> reference image or .glb path","additionalProperties":{"type":"string"}},
            "vars":{"type":"array","items":{"type":"string"},"description":"Optional explicit subset of [vars] keys to tune (omit to auto-discover editable non-MEASURED scalars)"},
            "budget_secs":{"type":"number","default":15.0},
            "max_evals":{"type":"integer","default":96},
            "expected_source":{"type":"string"},
            "max_delta_frac":{"type":"number","default":0.45},
            "size":{"type":"integer","default":384},
            "out_dir":{"type":"string","description":"Optional directory for before/after Red/Blue edge-diff overlays and fit_report.json"},
            "commit":{"type":"boolean","default":false},
            "balance":{"type":"boolean","default":false,"description":"Couple articulated CoM and grounded tip-over stability (verify_mech) into the optimization objective"},
            "min_margin_mm":{"type":"number","default":4.0,"description":"Target minimum tip-over margin in mm when balance=true"},
            "dfm_process":{"type":"string","enum":["fdm","sla","mold","cnc"],"description":"Optional manufacturing DFM penalty"}
        }}
    });
    let mech_tool = json!({
        "name":"verify_mech",
        "description":"Compute exact signed tetrahedral mass BOM, 3D CoM, grounded XZ support polygon, and articulated tip-over stability margin across every [[joints]] pose on a compiled .glb.",
        "inputSchema":{"type":"object","required":["spec","glb"],"properties":{
            "spec":{"type":"string"},
            "glb":{"type":"string"},
            "min_margin_mm":{"type":"number","default":2.0},
            "out":{"type":"string","description":"Optional path to write verify_mech.json"}
        }}
    });
    let iterate_tool = json!({
        "name":"design_iterate",
        "description":"Atomic 1-turn CAD iteration super-tool: optionally patches [vars], optionally runs fit_vars (silhouette + physical balance), executes content-hashed incremental build, runs verify_mech, and optionally renders a 4-view Metal sheet via jolteon — returning one compact delta report.",
        "inputSchema":{"type":"object","required":["spec"],"properties":{
            "spec":{"type":"string","description":"Path to *.bp.toml blueprint"},
            "patch_vars":{"type":"object","additionalProperties":{"type":"number"},"description":"Optional [vars] key -> numeric value overrides committed before build"},
            "fit":{"type":"object","description":"Optional fit_vars sub-pass (always commits improvements)","properties":{
                "refs":{"type":"object","additionalProperties":{"type":"string"}},
                "vars":{"type":"array","items":{"type":"string"}},
                "balance":{"type":"boolean","default":false},
                "min_margin_mm":{"type":"number","default":4.0},
                "dfm_process":{"type":"string","enum":["fdm","sla","mold","cnc"]},
                "budget_secs":{"type":"number","default":12.0},
                "max_evals":{"type":"integer","default":72}
            }},
            "build":{"type":"boolean","default":true},
            "skip_bake":{"type":"boolean","default":false},
            "skip_dfm":{"type":"boolean","default":true},
            "strict":{"type":"boolean","default":true},
            "verify_mech":{"type":"boolean","default":true},
            "min_margin_mm":{"type":"number","default":2.0},
            "render_out":{"type":"string","description":"Optional output PNG path for a Metal 4-view preview via jolteon"}
        }}
    });
    json!([
        {
            "name":"project",
            "description":"Read, pack, unpack, edit a blueprint or look, or preview a portable .bdproject. The input is a root spec for pack and an archive for all other actions. Output must be new. Preview never runs project code.",
            "inputSchema":{
              "type":"object","required":["action","input"],
              "properties":{
                "action":{"type":"string","enum":["pack","inspect","unpack","edit","preview"]},
                "input":{"type":"string"},"out":{"type":"string"},
                "include":{"type":"array","items":{"type":"string"}},
                "min_engine":{"type":"string","description":"Optional minimum stable solver version for pack"},
                "file":{"type":"string","description":"Existing project-relative blueprint or root look.bdlook.json"},
                "source":{"type":"string","description":"Blueprint TOML or look JSON text"}
              }
            }
        },
        {
            "name": "schema",
            "description": "Return BlueDraft TOML schema enums, constraint fields (including peg_socket and seat_face), material rules and CLI quick-reference. Use list=true, fields=['enums.joint_kind'], or search='hinge' for progressive minimal-token discovery, or format='compact' for the 1-page cheat sheet.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "format": { "type": "string", "enum": ["text", "compact", "json"], "default": "text" },
                    "list": { "type": "boolean", "default": false, "description": "Return only top-level section names and template IDs." },
                    "fields": { "type": "array", "items": { "type": "string" }, "description": "Dot-paths to project, e.g. ['enums.joint_kind', 'constraint_fields.grounded']." },
                    "search": { "type": "string", "description": "Case-insensitive substring search across all schema sections and templates." }
                }
            }
        },
        {
            "name": "template",
            "description": "List or emit solver-verified starter .bp.toml blueprint templates (enclosure, hinged_case, instrument, furniture, architecture) with optional minimal=true to strip comments.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "archetype": { "type": "string", "description": "Template archetype ID (omit or set list=true to list all)." },
                    "list": { "type": "boolean", "default": false },
                    "minimal": { "type": "boolean", "default": true }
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
            "name":"reference_links",
            "description":"Check geometric overlap for 2–4 local stills. Keep identity and shared art direction separate.",
            "annotations":{"readOnlyHint":true},
            "inputSchema":{"type":"object","required":["views"],"properties":{"views":{"type":"array","minItems":2,"maxItems":4,
              "items":{"type":"object","required":["ref_id","image_path"],"properties":{"ref_id":{"type":"string"},"image_path":{"type":"string"}}}}}}
        },
        {
            "name":"reference_controls",
            "description":"Inspect editable variables and source_sha256. Pass expected_source and values in authored units for a read-only source proposal.",
            "annotations":{"readOnlyHint":true},
            "inputSchema":{"type":"object","additionalProperties":false,"required":["spec"],"properties":{
                "spec":{"type":"string"},"expected_source":{"type":"string"},"values":{"type":"object","additionalProperties":{"type":"number"}}
            }}
        },
        {
            "name":"fbx_intake",
            "description":"Inspect a local binary FBX and report conversion losses and source and GLB hashes. Does not write files. Convert via bluedraft import-fbx --out in the local app.",
            "inputSchema":{"type":"object","required":["path"],"additionalProperties":false,"properties":{"path":{"type":"string"}}}
        },
        {
            "name":"sketch_report",
            "description":"Solve bounded 2D sketches in blueprint TOML. Returns remaining freedoms and solved mates. No changes to the loaded project.",
            "inputSchema":{"type":"object","required":["blueprint"],"additionalProperties":false,"properties":{"blueprint":{"type":"string"}}}
        },
        {
            "name":"motion",
            "description":"Infer rig bindings from a node hierarchy and mesh-local vertices with auto_rig, infer an organic skeleton and skin weights from world-space triangle meshes with organic_rig, direct a character with organic_perform using joints, bounds, variant, fps and beats of kind and frames, rehearse a score, recover motion from tracks or inspect bond loads. For tap, reach and jumps use target_world and support_height_m in metres, support_velocity_mps for moving decks. Use breakable_prop for 3 to 8 rigid box assemblies with authored bond ratings in SI units, or audit_skin_fold with corresponding rest and posed triangle vertices. Use support_release to compare declared eccentric rated and overload forces on a cut solid. For human_perform send body (stature_m and preset), fps and beats (kind and duration_s), optionally coupled_face. For export_human_glb wrap that object in performance for a read-only GLB audit and SHA-256. Use face_perform for gaze and expression, hand_perform for gestures, direct_dialogue for text cues, social_scene for actor turns, frame_character_shot for framing, simulate_secondary_chain for motion following an anchor, or audit_human_proportions to check the rest pose. Use capabilities for response schemas. No file writes.",
            "annotations":{"readOnlyHint":true},
            "inputSchema":{"type":"object","required":["op"],"properties":{"op":{"type":"string","enum":motion_ops()}}}
        },
        {
            "name":"source_probe",
            "description":"Read-only signed sections and visible residuals for two registered, static GLBs or triangulated OBJs. A single view cannot identify depth translation.",
            "annotations":{"readOnlyHint":true},
            "inputSchema":{"type":"object","additionalProperties":false,"required":["reference","candidate","options"],"properties":{
                "reference":{"type":"string"},"candidate":{"type":"string"},
                "options":{"type":"object","additionalProperties":false,"required":["views","scale_mode"],"properties":{
                    "views":{"type":"array","minItems":1,"maxItems":6,"uniqueItems":true,"items":{"enum":["front","back","left","right","top","bottom"]}},
                    "scale_mode":{"enum":["metric","relative"]},"input_units":{"enum":["mm","cm","m"]},
                    "slices":{"type":"array","maxItems":256,"items":{"type":"object","required":["axis","at","scan_axis","scan_at"]}},
                    "resolution":{"type":"integer","minimum":16,"maximum":512},
                    "max_peaks":{"type":"integer","minimum":1,"maximum":32}
                }}
            }}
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
            "name":"interpret",
            "description":"Offline capture triage. Store observations and decisions locally in a new directory. No upload.",
            "inputSchema":{"type":"object","required":["input","out"],"properties":{
                "input":{"type":"string"},"out":{"type":"string"},"width_mm":{"type":"number","exclusiveMinimum":0},"subject":{"type":"string"}
            }}
        },
        {
            "name":"spatial_decide",
            "description":"Resolve one claim at the current revision using an explicit local decision.",
            "inputSchema":{"type":"object","required":["interpretation","revision","claim","choice"],"properties":{
                "interpretation":{"type":"string"},"revision":{"type":"string"},"claim":{"type":"string"},
                "choice":{"type":"string","enum":["set_width","relative_only","preserve_damage","intentional","as_seen","proxy"]},
                "width_mm":{"type":"number","exclusiveMinimum":0}
            }}
        },
        {
            "name":"spatial_propose",
            "description":"Compare supported structures on an unmarked still (optionally paired with side_image and top_image for 2/3-view visual-hull carving), or paired movement in a fixed-camera clip or timed RGB bundle. Use image for the local capture path. Returns evidence and bounded questions. Never supply coordinates.",
            "inputSchema":{"type":"object","required":["interpretation","image"],"additionalProperties":false,"properties":{
                "interpretation":{"type":"string"},"image":{"type":"string"},"side_image":{"type":"string"},"side_facing":{"type":"string","enum":["left","right"]},"top_image":{"type":"string"}
            }}
        },
        {
            "name":"spatial_choose",
            "description":"Select a capture-bound geometry hypothesis. Use image (and optional side_image/side_facing/top_image) for the same local capture path(s). Only answer the offered IDs with yes, no or unknown. An uncertain structural choice leaves the review unchanged.",
            "inputSchema":{"type":"object","required":["interpretation","image","proposal","answers"],"additionalProperties":false,"properties":{
                "interpretation":{"type":"string"},"image":{"type":"string"},"side_image":{"type":"string"},"side_facing":{"type":"string","enum":["left","right"]},"top_image":{"type":"string"},"proposal":{"type":"string"},
                "answers":{"type":"object","maxProperties":5,"additionalProperties":{"enum":["yes","no","unknown"]}}
            }}
        },
        mark_tool,
        {
            "name":"spatial_verify",
            "description":"Check the actual GLB triangles against the bound review. Use held_out with a disjoint time-stamped RGB bundle to verify the exported motion.",
            "inputSchema":{"type":"object","required":["interpretation","spec","glb"],"additionalProperties":false,"properties":{
                "interpretation":{"type":"string"},"spec":{"type":"string"},"glb":{"type":"string"},"held_out":{"type":"string"}
            }}
        },
        {
            "name":"spatial_emit_layout",
            "description":"Emit an editable native .bp.toml from confirmed strokes, moving surfaces or bounded sensor patches alongside spatial/. This never overwrites a blueprint.",
            "inputSchema":{"type":"object","required":["interpretation","out"],"properties":{"interpretation":{"type":"string"},"out":{"type":"string"},"surface_source":{"type":"string","description":"Optional original RGB still. Samples visible inserts into the local decal atlas."},"openable_doors":{"type":"boolean","default":false,"description":"Emit opt-in parametric hinged doors on verified floor-resting room openings (rest pose open so KeepOpen checks stay clear)."}}}
        },
        {
            "name":"spatial_match_proxies",
            "description":"Match scanned ObjectProxy volumes in a spatial depth/scan interpretation against local blueprint catalog directories by physical dimensions and form factor.",
            "inputSchema":{"type":"object","required":["interpretation","catalog"],"properties":{"interpretation":{"type":"string"},"catalog":{"type":"array","items":{"type":"string"}},"top_k":{"type":"integer","default":3}}}
        },
        {
            "name":"spatial_project_pbr",
            "description":"Pure-Rust orthographic photo-projection texturing onto a compiled .glb UV0 atlas (zero LLM, Z-buffer occlusion-aware, optional edge-preserving delighting & camera response inversion, PBR luminance-clamped, core PNG output).",
            "inputSchema":{"type":"object","required":["glb","out"],"properties":{
                "glb":{"type":"string"},"out":{"type":"string"},
                "front":{"type":"string"},"side":{"type":"string"},"side_facing":{"type":"string","enum":["left","right"]},
                "right":{"type":"string"},"left":{"type":"string"},"top":{"type":"string"},"back":{"type":"string"},
                "size":{"type":"integer","default":1024},"mirror_single_side":{"type":"boolean","default":true},
                "out_albedo":{"type":"string"},
                "delight":{"type":"boolean","default":false,"description":"Enable edge-preserving intrinsic delighting (auto-WB + directional shading removal + specular glare suppression)."},
                "delight_strength":{"type":"number","default":0.65,"description":"Directional shading flattening strength (0.0..=1.0)."},
                "camera_response":{"type":"string","description":"Optional path to camera_response.json from calibrate_camera to invert before UV0 projection."}
            }}
        },
        {
            "name":"calibrate_camera",
            "description":"Fit an analytically invertible camera response / exposure / white-balance / tone-curve model between a real reference photo and a candidate render, separating camera tone from PBR albedo.",
            "inputSchema":{"type":"object","required":["reference","candidate"],"properties":{
                "reference":{"type":"string"},"candidate":{"type":"string"},
                "size":{"type":"integer","default":512},
                "out_json":{"type":"string","description":"Optional path to write camera_response.json"},
                "out_sheet":{"type":"string","description":"Optional path to write 4-panel visual calibration sheet PNG (480px/tile)"}
            }}
        },
        {
            "name":"solve_lighting",
            "description":"Solve support-aware linear lighting weights over isolated unit-light basis passes (jolteon.light_basis.v1) across 1+ camera views keyed by stable pass ID, preserving authored priors for unobserved lights, supporting tied lamp groups, and validating held-out views.",
            "inputSchema":{"type":"object","properties":{
                "reference":{"type":"string","description":"Single-view reference photo path (optional if `views` is provided)"},
                "basis_manifest":{"type":"string","description":"Single-view light_basis.json path (optional if `views` is provided)"},
                "views":{"type":"array","description":"Multi-view training cameras: [{name, reference, basis_manifest, camera_response?}]","items":{"type":"object","required":["reference","basis_manifest"],"properties":{
                    "name":{"type":"string"},"reference":{"type":"string"},"basis_manifest":{"type":"string"},"camera_response":{"type":"string"}
                }}},
                "holdout_views":{"type":"array","description":"Excluded/held-out validation cameras scored before promoting the fit","items":{"type":"object","required":["reference","basis_manifest"],"properties":{
                    "name":{"type":"string"},"reference":{"type":"string"},"basis_manifest":{"type":"string"},"camera_response":{"type":"string"}
                }}},
                "camera_response":{"type":"string","description":"Optional default camera_response.json path to invert before linear solve"},
                "prior_strength":{"type":"number","default":0.0,"description":"Authored prior regularization strength (>= 0)"},
                "prior_weights":{"type":"string","description":"Optional JSON file path with authored prior weights"},
                "tie_groups":{"type":"array","description":"Optional paired lamp groups [{name, members:[id1,id2], strength?}]","items":{"type":"object","required":["name","members"],"properties":{
                    "name":{"type":"string"},"members":{"type":"array","items":{"type":"string"}},"strength":{"type":"number"}
                }}},
                "lock_passes":{"type":"object","additionalProperties":{"type":"number","minimum":0,"maximum":20},"description":"Map stable pass IDs to exact gains during fitting, e.g. {\"env\":1,\"emissive\":1}. Hard ties share the lock. Unknown IDs and conflicting locks fail."},
                "min_support_px":{"type":"integer","default":32,"description":"Minimum valid foreground pixels above support_threshold to mark a pass observed"},
                "support_threshold":{"type":"number","default":0.01,"description":"Linear radiance threshold for per-pixel support counting"},
                "registration":{"type":"string","enum":["auto","exact","bbox"],"default":"auto"},
                "max_holdout_regression":{"type":"number","description":"Optional promotion gate: fail if worst held-out CIE76 regression exceeds this value"},
                "out_json":{"type":"string","description":"Optional path to write lighting.json"},
                "out_sheet":{"type":"string","description":"Optional path to write lighting fit comparison sheet PNG"}
            }}
        },
        triage_tool,
        commit_tool,
        fit_tool,
        mech_tool,
        iterate_tool,
        {
            "name": "plan_missing",
            "description": "Domain-agnostic analysis of traced views and/or active blueprint: reports missing orthographic/articulated/sub-part views, machine-checked evidence ledger status, and under-constrained decision directions for the AI to ask the user (zero hardcoded domain questions).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec": { "type": "string", "description": "Optional *.bp.toml spec path" },
                    "interpretation":{"type":"string"},
                    "evidence": { "type": "string", "description": "Optional bluedraft.evidence.v1 ledger path (auto-loads root [meta].evidence when omitted)" },
                    "profile_paths": { "type": "array", "items": { "type": "string" }, "description": "Optional traced profile JSON files (otherwise uses profiles traced in this session)" }
                }
            }
        },
        {
            "name": "load_solve",
            "description": "Load and solve a *.bp.toml blueprint (optionally recursive across all Russian-doll sub_blueprints), predict static mates, evaluate constraints and CoM stability, and optionally emit solved_params.sculta, blueprint.json, and blueprint_2d.svg.",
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
                    "out_overlay": { "type": "string" },
                    "top_k": { "type": "integer", "default": 4, "description": "Number of non-overlapping worst residual crops to rank and classify (0 disables)" },
                    "out_worst_crops": { "type": "string", "description": "Optional path to write zoomed 480px/tile Worst-K residual contact sheet PNG" }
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
            "description": "Run strict geometry (CC=1, Z-fighting, swept kinematics, drift, bevels, measured mate_checks) and/or texture verification on a GLB. Press fits report dimensional interference only.",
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
                    "interpretation":{"type":"string"},
                    "evidence": { "type": "string", "description": "Optional bluedraft.evidence.v1 ledger path (auto-loads root [meta].evidence when omitted)" },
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
                    "interpretation":{"type":"string"},
                    "evidence": { "type": "string", "description": "Optional bluedraft.evidence.v1 ledger path (auto-loads root [meta].evidence when omitted)" },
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
            let list = args.get("list").and_then(|v| v.as_bool()).unwrap_or(false);
            let search = args.get("search").and_then(|v| v.as_str());
            let fields: Vec<String> = args
                .get("fields")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            if list || !fields.is_empty() || search.is_some() {
                let filtered = schema_reference_filtered(&fields, search, list);
                ok_text(serde_json::to_string_pretty(&filtered).unwrap_or_default())
            } else {
                let fmt = args
                    .get("format")
                    .and_then(|v| v.as_str())
                    .unwrap_or("text");
                if fmt == "json" {
                    ok_text(serde_json::to_string_pretty(&schema_reference_json()).unwrap_or_default())
                } else if fmt == "compact" {
                    ok_text(schema_reference_compact())
                } else {
                    ok_text(schema_reference_text())
                }
            }
        }
        "template" => {
            let list = args.get("list").and_then(|v| v.as_bool()).unwrap_or(false);
            let archetype = args.get("archetype").and_then(|v| v.as_str());
            let minimal = args.get("minimal").and_then(|v| v.as_bool()).unwrap_or(true);
            if list || archetype.is_none() {
                ok_text(
                    serde_json::to_string_pretty(&list_blueprint_templates()).unwrap_or_default(),
                )
            } else {
                match blueprint_template(archetype.unwrap_or(""), minimal) {
                    Ok(toml_str) => ok_text(toml_str),
                    Err(e) => err_text(e.to_string()),
                }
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
        "reference_links" => match bluedraft_core::reference_controls::links(&args){
            Ok(v)=>ok_text(v.to_string()),Err(e)=>err_text(format!("reference_links: {e:#}"))
        },
        "reference_controls" => {
            let run=||->anyhow::Result<Value>{
                let path=Path::new(args["spec"].as_str().ok_or_else(||anyhow::anyhow!("missing spec"))?);
                let vals=serde_json::from_value(args.get("values").cloned().unwrap_or_else(||json!({})))?;
                bluedraft_core::reference_controls::plan(path,args["expected_source"].as_str(),&vals)
            };
            match run(){Ok(v)=>ok_text(v.to_string()),Err(e)=>err_text(format!("reference_controls: {e:#}"))}
        }
        "fbx_intake" => {
            let run = || -> anyhow::Result<String> {
                use std::io::Read;
                let path=Path::new(args["path"].as_str().ok_or_else(||anyhow::anyhow!("missing path"))?);
                anyhow::ensure!(path.is_file()&&path.extension().and_then(|s|s.to_str()).is_some_and(|s|s.eq_ignore_ascii_case("fbx")), "expected a local .fbx file");
                let mut bytes=Vec::new();
                std::fs::File::open(path)?.take(20*1024*1024+1).read_to_end(&mut bytes)?;
                anyhow::ensure!(bytes.len()<=20*1024*1024, "intake exceeds 20 MiB");
                let (_,report)=bluedraft_core::fbx_intake::import_fbx_bytes(&bytes)?;
                Ok(serde_json::to_string(&report)?)
            };
            match run(){Ok(v)=>ok_text(v),Err(e)=>err_text(format!("fbx_intake: {e:#}"))}
        }
        "sketch_report" => {
            let run=||->anyhow::Result<Value>{
                let text=args["blueprint"].as_str().ok_or_else(||anyhow::anyhow!("missing blueprint"))?;
                anyhow::ensure!(text.len()<=1024*1024,"blueprint exceeds 1 MiB");
                let spec=bluedraft_core::schema::parse_blueprint_toml(text)?;
                anyhow::ensure!((1..=16).contains(&spec.sketches.len())&&spec.sketches.iter().all(|s|
                  s.points.len()<=96&&s.constraints.len()<=256&&s.lines.len()+s.arcs.len()+s.circles.len()<=256),
                  "check sketch counts and solve limits");
                let solved=bluedraft_core::solve::solve_blueprint(&spec)?;
                Ok(json!({"schema":"bluedraft.sketch-report.v1","units":solved.units,
                  "source_sha256":bluedraft_core::digest::sha256_hex(text.as_bytes()),
                  "sketches":solved.sketches,"mates":solved.mates}))
            };
            match run(){Ok(v)=>ok_text(v.to_string()),Err(e)=>err_text(format!("sketch_report: {e:#}"))}
        }
        "motion" => {
            let limit = if args["op"] == "audit_skin_fold" || args["op"] == "precut_chain" { 16 } else { 2 };
            if args.to_string().len() > limit*1024*1024 {return err_text("motion request too large");}
            let Some(op) = args["op"].as_str() else {
                return err_text("motion requires a string op");
            };
            if op == "capabilities" {
                return ok_text(character_motion::capabilities().to_string());
            }
            if character_motion::supports(op) {
                return match character_motion::run(&args) {
                    Ok((report, _)) => ok_text(report),
                    Err(error) => err_text(format!("motion: {error:#}")),
                };
            }
            if args["op"]=="observe_frames" {
                return match bluedraft_core::observe_frames::observe(&args) {
                    Ok(v)=>ok_text(v.to_string()),
                    Err(e)=>err_text(format!("observe_frames: {e}")),
                }
            }
            if args["op"]=="axial_release" || args["op"]=="support_release" {
                if args["op"]=="support_release"&&!args["experiment"]["load_offset_m"].is_array(){return err_text("missing load offset");}
                return match bluedraft_core::release::axial(&args, bluedraft_rig::perform){
                    Ok(v)=>ok_text(v.to_string()),
                    Err(e)=>err_text(format!("axial_release: {e}")),
                }
            }
            if args["op"]=="precut_chain" {
                if args.to_string().len() > 16*1024*1024 {return err_text("cut request exceeds 16 MiB");}
                return match bluedraft_core::precut::precut_chain(&args) {
                    Ok(v) => {
                        let out = v.to_string();
                        if out.len() > 16*1024*1024 {err_text("cut report exceeds 16 MiB")} else {ok_text(out)}
                    }
                    Err(e) => err_text(format!("precut_chain: {e}")),
                }
            }
            if args["op"]=="precut" {
                return match bluedraft_core::precut::precut(&args){
                    Ok(v)=>ok_text(v.to_string()),
                    Err(e)=>err_text(format!("precut: {e}")),
                }
            }
            match bluedraft_rig::perform(&args) {
                Ok(v) => ok_text(v.to_string()),
                Err(e) => err_text(format!("motion: {e}")),
            }
        }
        "source_probe" => {
            let (Some(reference), Some(candidate), Some(options)) =
                (args["reference"].as_str(), args["candidate"].as_str(), args.get("options"))
            else { return err_text("reference, candidate and options required"); };
            if args.as_object().is_none_or(|a| a.len()!=3) || options.to_string().len()>128*1024 {
                return err_text("invalid source_probe arguments");
            }
            match probe_io::run(Path::new(reference), Path::new(candidate), options.clone()) {
                Ok(report) => ok_text(report.to_string()),
                Err(e) => err_text(format!("source_probe: {e:#}"))
            }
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
        "interpret"
        | "spatial_decide"
        | "spatial_mark"
        | "spatial_propose"
        | "spatial_choose"
        | "spatial_verify"
        | "spatial_emit_layout"
        | "spatial_project_pbr"
        | "spatial_match_proxies" => {
            use bluedraft_core::spatial::{capture, update, Decision};
            let run = || -> anyhow::Result<String> {
                let arg = |k: &str| {
                    args[k]
                        .as_str()
                        .ok_or_else(|| anyhow::anyhow!("missing {k}"))
                };
                let width_mm = serde_json::from_value(args["width_mm"].clone())?;
                if name == "spatial_propose" {
                    let facing = match args["side_facing"].as_str().unwrap_or("left") {
                        "right" => bluedraft_core::spatial::SideFacing::Right,
                        _ => bluedraft_core::spatial::SideFacing::Left,
                    };
                    let p = bluedraft_core::spatial::propose_with_views(
                        Path::new(arg("interpretation")?),
                        Path::new(arg("image")?),
                        args["side_image"].as_str().map(Path::new),
                        facing,
                        args["top_image"].as_str().map(Path::new),
                    )?;
                    return Ok(serde_json::to_string(&p)?);
                }
                if name == "spatial_choose" {
                    let facing = match args["side_facing"].as_str().unwrap_or("left") {
                        "right" => bluedraft_core::spatial::SideFacing::Right,
                        _ => bluedraft_core::spatial::SideFacing::Left,
                    };
                    let report = bluedraft_core::spatial::choose_with_views(
                        Path::new(arg("interpretation")?),
                        Path::new(arg("image")?),
                        args["side_image"].as_str().map(Path::new),
                        facing,
                        args["top_image"].as_str().map(Path::new),
                        arg("proposal")?,
                        serde_json::from_value(args["answers"].clone())?,
                    )?;
                    return Ok(serde_json::to_string(
                        &json!({"ready":report.ready,"revision":report.revision,"automatic":report.automatic}),
                    )?);
                }
                if name == "spatial_verify" {
                    let report = Path::new(arg("interpretation")?);
                    let spec = parse_blueprint_toml(&std::fs::read_to_string(arg("spec")?)?)?;
                    let model = Path::new(arg("glb")?);
                    let mut result = bluedraft_core::spatial::audit(report, &spec, model)?;
                    if let Some(bundle) = args["held_out"].as_str() {
                        let extra = bluedraft_core::spatial::verify_extra(
                            report,
                            &spec,
                            model,
                            Path::new(bundle),
                        )?;
                        result.passed &= extra["passed"].as_bool().unwrap_or(true);
                        result.held_out = Some(extra);
                    }
                    return Ok(serde_json::to_string(&result)?);
                }
                if name == "spatial_project_pbr" {
                    let facing = match args["side_facing"].as_str().unwrap_or("left") {
                        "right" => bluedraft_core::spatial::SideFacing::Right,
                        _ => bluedraft_core::spatial::SideFacing::Left,
                    };
                    let rep = bluedraft_core::spatial::project_pbr(
                        Path::new(arg("glb")?),
                        Path::new(arg("out")?),
                        &bluedraft_core::spatial::ProjectPbrOptions {
                            front: args["front"].as_str().map(PathBuf::from),
                            back: args["back"].as_str().map(PathBuf::from),
                            right: args["right"].as_str().map(PathBuf::from),
                            left: args["left"].as_str().map(PathBuf::from),
                            top: args["top"].as_str().map(PathBuf::from),
                            side: args["side"].as_str().map(PathBuf::from),
                            side_facing: facing,
                            size: args["size"].as_u64().unwrap_or(1024) as u32,
                            mirror_single_side: args["mirror_single_side"].as_bool().unwrap_or(true),
                            out_albedo_png: args["out_albedo"].as_str().map(PathBuf::from),
                            delight: args["delight"].as_bool().unwrap_or(false),
                            delight_strength: args["delight_strength"].as_f64().unwrap_or(0.65),
                            camera_response: args["camera_response"].as_str().map(PathBuf::from),
                        },
                    )?;
                    return Ok(serde_json::to_string_pretty(&rep)?);
                }
                if name == "spatial_match_proxies" {
                    let catalog: Vec<PathBuf> = args
                        .get("catalog")
                        .and_then(Value::as_array)
                        .ok_or_else(|| anyhow::anyhow!("missing catalog array"))?
                        .iter()
                        .filter_map(|v| v.as_str().map(PathBuf::from))
                        .collect();
                    let top_k = args["top_k"].as_u64().unwrap_or(3) as usize;
                    let rep = bluedraft_core::spatial::match_proxies(
                        Path::new(arg("interpretation")?),
                        &catalog,
                        top_k,
                    )?;
                    return Ok(serde_json::to_string_pretty(&rep)?);
                }
                if name == "spatial_emit_layout" {
                    let openable = args["openable_doors"].as_bool().unwrap_or(false);
                    let mut emitted = bluedraft_core::spatial::emit_with_options(
                        Path::new(arg("interpretation")?),
                        Path::new(arg("out")?),
                        args["surface_source"].as_str().map(Path::new),
                        openable,
                    )?;
                    emitted.as_object_mut().unwrap().remove("supports");
                    return Ok(serde_json::to_string(&emitted)?);
                }
                let result = if name == "spatial_mark" {
                    bluedraft_core::spatial::mark(
                        Path::new(arg("interpretation")?),
                        arg("revision")?,
                        Path::new(arg("image")?),
                        serde_json::from_value(args["marks"].clone())?,
                    )?
                } else if name == "interpret" {
                    capture(
                        Path::new(arg("input")?),
                        Path::new(arg("out")?),
                        args["subject"].as_str().unwrap_or("subject"),
                        width_mm,
                    )?
                } else {
                    let choice = serde_json::from_value(args["choice"].clone())?;
                    update(
                        Path::new(arg("interpretation")?),
                        Some((
                            arg("revision")?,
                            arg("claim")?,
                            Decision { choice, width_mm },
                        )),
                    )?
                };
                Ok(serde_json::to_string(&result)?)
            };
            match run() {
                Ok(s) => ok_text(s),
                Err(e) => err_text(format!("{e:#}")),
            }
        }
        "spatial_triage" => {
            let run = || -> anyhow::Result<Value> {
                let arg = |k: &str| {
                    args[k]
                        .as_str()
                        .ok_or_else(|| anyhow::anyhow!("missing {k}"))
                };
                let input = Path::new(arg("input")?);
                let out_dir = Path::new(arg("out")?);
                let subject = args["subject"].as_str().unwrap_or("subject");
                let width_mm: Option<f64> = serde_json::from_value(args["width_mm"].clone())?;
                let do_propose = args
                    .get("propose")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);

                let interp = bluedraft_core::spatial::capture(input, out_dir, subject, width_mm)?;
                let report_path = out_dir.join("interpretation.json");

                let side_image = args.get("side_image").and_then(Value::as_str).map(Path::new);
                let top_image = args.get("top_image").and_then(Value::as_str).map(Path::new);
                let side_facing = match args.get("side_facing").and_then(Value::as_str).unwrap_or("left") {
                    "right" => bluedraft_core::spatial::SideFacing::Right,
                    _ => bluedraft_core::spatial::SideFacing::Left,
                };
                let mut proposal_summary: Option<Value> = None;
                let mut proposal_note: Option<String> = None;
                if do_propose && interp.survey.is_none() {
                    match bluedraft_core::spatial::propose_with_views(
                        &report_path,
                        input,
                        side_image,
                        side_facing,
                        top_image,
                    ) {
                        Ok(p) => {
                            let val = serde_json::to_value(&p)?;
                            let method = val
                                .get("method")
                                .and_then(Value::as_str)
                                .map(str::to_owned)
                                .or_else(|| {
                                    if val.get("assembly").is_some() {
                                        Some("rolling_assembly_v1".into())
                                    } else if val.get("projection").is_some() {
                                        Some("tracked_surfaces_v1".into())
                                    } else {
                                        Some("repeated_surface_v1".into())
                                    }
                                });
                            proposal_summary = Some(json!({
                                "proposal_id": p.proposal_id,
                                "method": method,
                                "questions": val.get("questions").cloned().unwrap_or(json!({})),
                                "hypotheses": val.get("hypotheses").cloned().unwrap_or(json!([])),
                                "shape": val.get("shape").cloned()
                            }));
                        }
                        Err(e) => {
                            proposal_note = Some(format!("{e:#}"));
                        }
                    }
                }

                let mut plan = analyze_missing_pieces(&[], None);
                bluedraft_core::spatial::apply_to_plan(&mut plan, &interp, true);

                let blocking_claims: Vec<Value> = interp
                    .claims
                    .iter()
                    .filter(|c| c.blocking)
                    .map(|c| {
                        json!({
                            "id": c.id,
                            "action": c.action,
                            "choices": c.choices,
                            "message": c.message
                        })
                    })
                    .collect();

                let next_action = if interp.ready {
                    "call spatial_commit with emit_layout_out (and preflight=true) to generate and check the native blueprint"
                } else if proposal_summary.is_some() {
                    "answer proposal.questions via spatial_commit (with proposal + emit_layout_out + preflight=true)"
                } else {
                    "resolve blocking_claims via spatial_commit with decisions"
                };

                Ok(json!({
                    "interpretation_path": report_path,
                    "revision": interp.revision,
                    "ready": interp.ready,
                    "scale": interp.scale,
                    "source": interp.source,
                    "frames": interp.frames,
                    "survey": interp.survey,
                    "blocking_claims": blocking_claims,
                    "proposal": proposal_summary,
                    "proposal_note": proposal_note,
                    "decision_directions": plan.decision_directions,
                    "next_action": next_action
                }))
            };
            match run() {
                Ok(v) => ok_text(serde_json::to_string_pretty(&v).unwrap_or_default()),
                Err(e) => err_text(format!("spatial_triage: {e:#}")),
            }
        }
        "spatial_commit" => {
            use bluedraft_core::spatial::{
                choose_with_views, emit_with_surface, load, update, Answer, Choice, Decision,
                SideFacing,
            };
            let run = || -> anyhow::Result<Value> {
                let interp_str = args["interpretation"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("missing interpretation"))?;
                let interp_path = Path::new(interp_str);
                let mut current = load(interp_path)?;
                let mut applied: Vec<String> = Vec::new();

                if let Some(dec_map) = args.get("decisions").and_then(Value::as_object) {
                    for (claim_id, entry) in dec_map {
                        let choice: Choice = serde_json::from_value(
                            entry
                                .get("choice")
                                .cloned()
                                .ok_or_else(|| anyhow::anyhow!("missing choice for {claim_id}"))?,
                        )?;
                        let width_mm: Option<f64> = match entry.get("width_mm") {
                            Some(v) if !v.is_null() => Some(serde_json::from_value(v.clone())?),
                            _ => None,
                        };
                        current = update(
                            interp_path,
                            Some((
                                &current.revision,
                                claim_id.as_str(),
                                Decision { choice, width_mm },
                            )),
                        )?;
                        applied.push(claim_id.clone());
                    }
                }

                if let Some(prop) = args.get("proposal").and_then(Value::as_object) {
                    let img = prop
                        .get("image")
                        .and_then(Value::as_str)
                        .ok_or_else(|| anyhow::anyhow!("proposal.image required"))?;
                    let pid = prop
                        .get("proposal_id")
                        .and_then(Value::as_str)
                        .ok_or_else(|| anyhow::anyhow!("proposal.proposal_id required"))?;
                    let answers: BTreeMap<String, Answer> = serde_json::from_value(
                        prop.get("answers")
                            .cloned()
                            .ok_or_else(|| anyhow::anyhow!("proposal.answers required"))?,
                    )?;
                    let side_img = prop
                        .get("side_image")
                        .and_then(Value::as_str)
                        .map(Path::new);
                    let top_img = prop
                        .get("top_image")
                        .and_then(Value::as_str)
                        .map(Path::new);
                    let side_facing = match prop.get("side_facing").and_then(Value::as_str).unwrap_or("left") {
                        "right" => SideFacing::Right,
                        _ => SideFacing::Left,
                    };
                    current = choose_with_views(
                        interp_path,
                        Path::new(img),
                        side_img,
                        side_facing,
                        top_img,
                        pid,
                        answers,
                    )?;
                }

                let mut emitted: Option<Value> = None;
                let mut preflight_rep: Option<Value> = None;
                if let Some(out_bp) = args.get("emit_layout_out").and_then(Value::as_str) {
                    let out_path = Path::new(out_bp);
                    let src = args.get("surface_source").and_then(Value::as_str).map(Path::new);
                    let mut em = emit_with_surface(interp_path, out_path, src)?;
                    if let Some(obj) = em.as_object_mut() {
                        obj.remove("supports");
                    }
                    emitted = Some(em);

                    if args
                        .get("preflight")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                    {
                        let opts = BuildOptions {
                            interpretation: Some(interp_path.to_path_buf()),
                            native_only: true,
                            strict: true,
                            skip_dfm: true,
                            ..BuildOptions::default()
                        };
                        let pf = preflight(out_path, &opts);
                        preflight_rep = Some(json!({
                            "passed": pf.passed,
                            "native_only": pf.native_only,
                            "diagnostics": pf.diagnostics
                        }));
                    }
                }

                Ok(json!({
                    "revision": current.revision,
                    "ready": current.ready,
                    "scale": current.scale,
                    "decisions_applied": applied,
                    "automatic_method": current.automatic.as_ref().map(|a| &a.method),
                    "emitted": emitted,
                    "preflight": preflight_rep
                }))
            };
            match run() {
                Ok(v) => ok_text(serde_json::to_string_pretty(&v).unwrap_or_default()),
                Err(e) => err_text(format!("spatial_commit: {e:#}")),
            }
        }
        "fit_vars" => {
            let run = || -> anyhow::Result<Value> {
                let spec_str = args["spec"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("missing spec"))?;
                let mut refs = Vec::new();
                if let Some(refs_obj) = args.get("refs").and_then(Value::as_object) {
                    for (view_str, path_val) in refs_obj {
                        let p = path_val
                            .as_str()
                            .ok_or_else(|| anyhow::anyhow!("refs.{view_str} must be a path string"))?;
                        refs.push(FitRef {
                            view: OrthoView::parse(view_str)?,
                            path: PathBuf::from(p),
                        });
                    }
                }
                let vars: Vec<String> = args
                    .get("vars")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(String::from))
                            .collect()
                    })
                    .unwrap_or_default();
                let search_size = args.get("size").and_then(Value::as_u64).unwrap_or(384) as u32;
                let dfm_process = args
                    .get("dfm_process")
                    .and_then(Value::as_str)
                    .map(DfmProcess::parse)
                    .transpose()?;
                let opts = FitVarsOptions {
                    expected_source: args.get("expected_source").map(|v|serde_json::from_value(v.clone())).transpose()?,
                    refs,
                    vars,
                    budget_secs: args
                        .get("budget_secs")
                        .and_then(Value::as_f64)
                        .unwrap_or(15.0),
                    max_evals: args
                        .get("max_evals")
                        .and_then(Value::as_u64)
                        .unwrap_or(96) as usize,
                    max_delta_frac: args
                        .get("max_delta_frac")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.45),
                    search_size,
                    verify_size: search_size.max(512),
                    out_dir: args
                        .get("out_dir")
                        .and_then(Value::as_str)
                        .map(PathBuf::from),
                    commit: args.get("commit").and_then(Value::as_bool).unwrap_or(false),
                    balance: args.get("balance").and_then(Value::as_bool).unwrap_or(false),
                    min_margin_mm: args
                        .get("min_margin_mm")
                        .and_then(Value::as_f64)
                        .unwrap_or(4.0),
                    dfm_process,
                    ..FitVarsOptions::default()
                };
                let report = run_fit_vars(Path::new(spec_str), &opts)?;
                Ok(serde_json::to_value(report)?)
            };
            match run() {
                Ok(v) => ok_text(serde_json::to_string_pretty(&v).unwrap_or_default()),
                Err(e) => err_text(format!("fit_vars: {e:#}")),
            }
        }
        "verify_mech" => {
            let run = || -> anyhow::Result<Value> {
                let spec_str = args["spec"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("missing spec"))?;
                let glb_str = args["glb"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("missing glb"))?;
                let min_margin = args
                    .get("min_margin_mm")
                    .and_then(Value::as_f64)
                    .unwrap_or(2.0);
                let solved = solve_blueprint_tree(Path::new(spec_str))?;
                let report = verify_mechanics(Path::new(glb_str), &solved, min_margin)?;
                if let Some(out_p) = args.get("out").and_then(Value::as_str) {
                    std::fs::write(out_p, serde_json::to_string_pretty(&report)?)?;
                }
                Ok(serde_json::to_value(report)?)
            };
            match run() {
                Ok(v) => ok_text(serde_json::to_string_pretty(&v).unwrap_or_default()),
                Err(e) => err_text(format!("verify_mech: {e:#}")),
            }
        }
        "design_iterate" => {
            let run = || -> anyhow::Result<Value> {
                let t0 = std::time::Instant::now();
                let spec_str = args["spec"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("missing spec"))?;
                let spec_path = PathBuf::from(spec_str);
                let mut patch_summary: Option<Value> = None;
                if let Some(fit)=args.get("fit"){
                    let raw=std::fs::read_to_string(&spec_path)?;
                    let bp=parse_blueprint_toml(&raw)?;
                    let targets:Vec<String>=serde_json::from_value(fit.get("vars").cloned().unwrap_or_else(||json!([])))?;
                    bluedraft_core::reference_controls::validate_targets(&bp,&targets)?;
                    if let Some(hash)=fit.get("expected_source"){
                        anyhow::ensure!(hash.as_str()==Some(bluedraft_core::digest::sha256_hex(raw.as_bytes()).as_str()),"stale source digest");
                    }
                }

                if let Some(pobj) = args.get("patch_vars").and_then(Value::as_object) {
                    if !pobj.is_empty() {
                        let raw = std::fs::read_to_string(&spec_path)?;
                        let bp: BlueprintSpec = parse_blueprint_toml(&raw)?;
                        let mut ov = BTreeMap::new();
                        for (k, v) in pobj {
                            let val = v.as_f64().ok_or_else(|| {
                                anyhow::anyhow!("patch_vars.{k} must be numeric")
                            })?;
                            ov.insert(k.clone(), val);
                        }
                        let (rep, _) = try_var_overrides(&bp, &ov)?;
                        anyhow::ensure!(
                            rep.after_passed,
                            "patch_vars failed blueprint constraints (after_fail_count={})",
                            rep.after_fail_count
                        );
                        bluedraft_core::reference_controls::commit(&spec_path,&raw,&ov)?;
                        patch_summary = Some(serde_json::to_value(&rep)?);
                    }
                }

                let mut fit_summary: Option<Value> = None;
                if let Some(fobj) = args.get("fit").and_then(Value::as_object) {
                    let mut refs = Vec::new();
                    if let Some(robj) = fobj.get("refs").and_then(Value::as_object) {
                        for (vs, pv) in robj {
                            if let Some(ps) = pv.as_str() {
                                refs.push(FitRef {
                                    view: OrthoView::parse(vs)?,
                                    path: PathBuf::from(ps),
                                });
                            }
                        }
                    }
                    let vars: Vec<String> = fobj
                        .get("vars")
                        .and_then(Value::as_array)
                        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                        .unwrap_or_default();
                    let dfm_process = fobj
                        .get("dfm_process")
                        .and_then(Value::as_str)
                        .map(DfmProcess::parse)
                        .transpose()?;
                    let fopts = FitVarsOptions {
                        refs,
                        vars,
                        budget_secs: fobj.get("budget_secs").and_then(Value::as_f64).unwrap_or(12.0),
                        max_evals: fobj.get("max_evals").and_then(Value::as_u64).unwrap_or(72) as usize,
                        balance: fobj.get("balance").and_then(Value::as_bool).unwrap_or(false),
                        min_margin_mm: fobj.get("min_margin_mm").and_then(Value::as_f64).unwrap_or(4.0),
                        dfm_process,
                        commit: true,
                        ..FitVarsOptions::default()
                    };
                    let frep = run_fit_vars(&spec_path, &fopts)?;
                    fit_summary = Some(json!({
                        "improved": frep.improved,
                        "committed": frep.committed,
                        "before_mean_iou": frep.before_mean_iou,
                        "after_mean_iou": frep.after_mean_iou,
                        "before_min_tip_margin_mm": frep.before_min_tip_margin_mm,
                        "after_min_tip_margin_mm": frep.after_min_tip_margin_mm,
                        "changed_vars": frep.changed_vars,
                        "evaluations": frep.evaluations,
                        "elapsed_ms": frep.elapsed_ms
                    }));
                }

                let do_build = args.get("build").and_then(Value::as_bool).unwrap_or(true);
                let mut build_summary: Option<Value> = None;
                let mut final_glb: Option<PathBuf> = None;
                if do_build {
                    let bopts = BuildOptions {
                        native_only: true,
                        strict: args.get("strict").and_then(Value::as_bool).unwrap_or(true),
                        skip_bake: args.get("skip_bake").and_then(Value::as_bool).unwrap_or(false),
                        skip_dfm: args.get("skip_dfm").and_then(Value::as_bool).unwrap_or(true),
                        ..BuildOptions::default()
                    };
                    let brep = run_build_pipeline(&spec_path, &bopts)?;
                    let base = spec_path.parent().unwrap_or(Path::new("."));
                    if let Some(fg) = &brep.final_glb {
                        let p = PathBuf::from(fg);
                        final_glb = Some(if p.is_absolute() { p } else { base.join(p) });
                    }
                    let rebuilt: Vec<String> = brep
                        .stages
                        .iter()
                        .filter(|s| s.status == "rebuilt")
                        .map(|s| s.stage.clone())
                        .collect();
                    let cached: Vec<String> = brep
                        .stages
                        .iter()
                        .filter(|s| s.status == "cached")
                        .map(|s| s.stage.clone())
                        .collect();
                    build_summary = Some(json!({
                        "passed": brep.passed,
                        "final_glb": final_glb.as_ref().map(|p| p.display().to_string()),
                        "rebuilt_stages": rebuilt,
                        "cached_stages": cached,
                        "total_ms": brep.total_duration_ms
                    }));
                }

                let mut mech_summary: Option<Value> = None;
                if args.get("verify_mech").and_then(Value::as_bool).unwrap_or(true) {
                    if let Some(ref glb) = final_glb {
                        if glb.exists() {
                            let solved = solve_blueprint_tree(&spec_path)?;
                            let min_m = args
                                .get("min_margin_mm")
                                .and_then(Value::as_f64)
                                .unwrap_or(2.0);
                            let mrep = verify_mechanics(glb, &solved, min_m)?;
                            mech_summary = Some(json!({
                                "passed": mrep.passed,
                                "total_mass_g": mrep.total_mass_g,
                                "min_tip_margin_mm": mrep.min_tip_margin_mm,
                                "worst_pose": mrep.worst_pose,
                                "rest_com_m": mrep.rest_com_m,
                                "poses_checked": mrep.poses.len()
                            }));
                        }
                    }
                }

                let mut render_summary: Option<Value> = None;
                if let (Some(out_png), Some(ref glb)) = (
                    args.get("render_out").and_then(Value::as_str),
                    final_glb,
                ) {
                    let rt0 = std::time::Instant::now();
                    let out_res = std::process::Command::new("jolteon")
                        .args([
                            "render",
                            &glb.display().to_string(),
                            "--backend",
                            "gpu",
                            "--mode",
                            "fast",
                            "--sheet",
                            "4view",
                            "--res",
                            "1024x1024",
                            "--out",
                            out_png,
                        ])
                        .output();
                    match out_res {
                        Ok(o) if o.status.success() => {
                            render_summary = Some(json!({
                                "ok": true,
                                "path": out_png,
                                "elapsed_ms": rt0.elapsed().as_millis() as u64
                            }));
                        }
                        Ok(o) => {
                            render_summary = Some(json!({
                                "ok": false,
                                "exit_code": o.status.code(),
                                "stderr": String::from_utf8_lossy(&o.stderr).trim().to_string(),
                                "path": out_png
                            }));
                        }
                        Err(e) => {
                            render_summary = Some(json!({
                                "ok": false,
                                "error": format!("{e}")
                            }));
                        }
                    }
                }

                Ok(json!({
                    "spec": spec_path.display().to_string(),
                    "patch": patch_summary,
                    "fit": fit_summary,
                    "build": build_summary,
                    "mech": mech_summary,
                    "render": render_summary,
                    "elapsed_ms": t0.elapsed().as_millis() as u64
                }))
            };
            match run() {
                Ok(v) => ok_text(serde_json::to_string_pretty(&v).unwrap_or_default()),
                Err(e) => err_text(format!("design_iterate: {e:#}")),
            }
        }
        "plan_missing" => {
            if let Some(sp) = args.get("spec").and_then(|v| v.as_str()) {
                if let Err(e) = session.ensure_loaded(Some(sp)) {
                    return err_text(e);
                }
            }
            let adjacent = args["spec"]
                .as_str()
                .and_then(|p| bluedraft_core::spatial::project_report(Path::new(p)));
            let capture = args
                .get("interpretation")
                .and_then(Value::as_str)
                .map(Path::new)
                .or(adjacent.as_deref());
            let mut profs = if capture.is_some() {
                vec![]
            } else {
                session.profiles.clone()
            };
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
            let mut plan = analyze_missing_pieces(
                &profs,
                if capture.is_some() && args.get("spec").is_none() {
                    None
                } else {
                    session.spec.as_ref()
                },
            );
            let mut loaded_spatial: Option<bluedraft_core::spatial::Interpretation> = None;
            if let Some(path) = capture {
                match bluedraft_core::spatial::load(path) {
                    Ok(review) => {
                        bluedraft_core::spatial::apply_to_plan(
                            &mut plan,
                            &review,
                            profs.is_empty() && args["spec"].as_str().is_none(),
                        );
                        loaded_spatial = Some(review);
                    }
                    Err(error) => return err_text(format!("{error:#}")),
                }
            }
            let effective_spec = args
                .get("spec")
                .and_then(Value::as_str)
                .map(Path::new)
                .or_else(|| {
                    if capture.is_some() {
                        None
                    } else {
                        session.spec_path.as_deref()
                    }
                });
            let explicit_evidence = args.get("evidence").and_then(Value::as_str).map(Path::new);
            bluedraft_core::evidence::apply_spec_evidence_to_plan(
                &mut plan,
                effective_spec,
                explicit_evidence,
                loaded_spatial.as_ref(),
            );
            ok_text(serde_json::to_string_pretty(&plan).unwrap_or_default())
        }
        "load_solve" => {
            if let Err(e) = session.refresh(args) {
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
                        Ok(rec) => return match mate_report::recursive(&rec, solved) {
                            Ok((summary, _)) => ok_text(summary),
                            Err(e) => err_text(format!("solve_recursive: {e}")),
                        },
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
                Ok((rep, _)) => {
                    if commit {
                        let save=||->anyhow::Result<()> {
                            let path=session.spec_path.as_deref().ok_or_else(||anyhow::anyhow!("no source"))?;
                            let raw=std::fs::read_to_string(path)?;
                            anyhow::ensure!(session.loaded_digest.as_deref()==Some(bluedraft_core::digest::sha256_hex(raw.as_bytes()).as_str()),"stale blueprint");
                            bluedraft_core::reference_controls::commit(path,&raw,&overrides)
                        };
                        if let Err(e)=save(){return err_text(format!("try_patch: {e:#}"))}
                        if let Err(e)=session.refresh(&json!({})){return err_text(e)}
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
            let top_k = args.get("top_k").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
            let worst_crops_path = args
                .get("out_worst_crops")
                .and_then(|v| v.as_str())
                .map(PathBuf::from);
            match run_edge_diff_with_options(
                Path::new(r),
                Path::new(c),
                view,
                size,
                ref_w,
                1000.0,
                0.85,
                &EdgeDiffOptions {
                    part_filter,
                    overlay_out: Some(&tmp_ov),
                    top_k,
                    worst_crops_out: worst_crops_path.as_deref(),
                },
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
                    if let Some(wcp) = &worst_crops_path {
                        if let Ok(bytes) = std::fs::read(wcp) {
                            content.push(json!({
                                "type": "image",
                                "data": base64::engine::general_purpose::STANDARD.encode(bytes),
                                "mimeType": "image/png"
                            }));
                        }
                    }
                    json!({ "content": content, "isError": false })
                }
                Err(e) => err_text(format!("{e}")),
            }
        }
        "calibrate_camera" => {
            let Some(r) = args.get("reference").and_then(|v| v.as_str()) else {
                return err_text("missing `reference`");
            };
            let Some(c) = args.get("candidate").and_then(|v| v.as_str()) else {
                return err_text("missing `candidate`");
            };
            let size = args.get("size").and_then(|v| v.as_u64()).unwrap_or(512) as u32;
            let out_json = args.get("out_json").and_then(|v| v.as_str()).map(PathBuf::from);
            let out_sheet = args.get("out_sheet").and_then(|v| v.as_str()).map(PathBuf::from);
            match fit_camera_response(
                Path::new(r),
                Path::new(c),
                size,
                out_json.as_deref(),
                out_sheet.as_deref(),
            ) {
                Ok(rep) => {
                    let mut content = vec![json!({
                        "type": "text",
                        "text": serde_json::to_string_pretty(&rep).unwrap_or_default()
                    })];
                    if let Some(sp) = &out_sheet {
                        if let Ok(bytes) = std::fs::read(sp) {
                            content.push(json!({
                                "type": "image",
                                "data": base64::engine::general_purpose::STANDARD.encode(bytes),
                                "mimeType": "image/png"
                            }));
                        }
                    }
                    json!({ "content": content, "isError": false })
                }
                Err(e) => err_text(format!("{e}")),
            }
        }
        "solve_lighting" => {
            let parse_view_arr = |key: &str| -> Result<Vec<LightingViewInput>, String> {
                let mut out = Vec::new();
                if let Some(arr) = args.get(key).and_then(|v| v.as_array()) {
                    for (idx, item) in arr.iter().enumerate() {
                        let Some(r) = item.get("reference").and_then(|v| v.as_str()) else {
                            return Err(format!("{key}[{idx}]: missing `reference`"));
                        };
                        let Some(bm) = item.get("basis_manifest").and_then(|v| v.as_str()) else {
                            return Err(format!("{key}[{idx}]: missing `basis_manifest`"));
                        };
                        let name = item
                            .get("name")
                            .and_then(|v| v.as_str())
                            .map(String::from)
                            .unwrap_or_else(|| format!("{key}_{idx}"));
                        let cam = item
                            .get("camera_response")
                            .and_then(|v| v.as_str())
                            .map(PathBuf::from);
                        out.push(LightingViewInput {
                            name,
                            reference_path: PathBuf::from(r),
                            basis_manifest_path: PathBuf::from(bm),
                            camera_response_path: cam,
                        });
                    }
                }
                Ok(out)
            };
            let mut train_views = match parse_view_arr("views") {
                Ok(v) => v,
                Err(e) => return err_text(e),
            };
            if let (Some(r), Some(bm)) = (
                args.get("reference").and_then(|v| v.as_str()),
                args.get("basis_manifest").and_then(|v| v.as_str()),
            ) {
                train_views.insert(
                    0,
                    LightingViewInput {
                        name: "view_0".to_string(),
                        reference_path: PathBuf::from(r),
                        basis_manifest_path: PathBuf::from(bm),
                        camera_response_path: None,
                    },
                );
            }
            if train_views.is_empty() {
                return err_text("solve_lighting requires `reference` + `basis_manifest` or `views`");
            }
            let holdout_views = match parse_view_arr("holdout_views") {
                Ok(v) => v,
                Err(e) => return err_text(e),
            };
            let prior_weights = match args.get("prior_weights").and_then(|v| v.as_str()) {
                Some(p) => match load_prior_weights_json(Path::new(p)) {
                    Ok(m) => m,
                    Err(e) => return err_text(format!("{e}")),
                },
                None => Default::default(),
            };
            let locks = match args.get("lock_passes") {
                Some(value) => match serde_json::from_value(value.clone()) {
                    Ok(m) => m,
                    Err(e) => return err_text(format!("invalid lock_passes: {e}")),
                },
                None => Default::default(),
            };
            let mut tie_groups = Vec::new();
            if let Some(arr) = args.get("tie_groups").and_then(|v| v.as_array()) {
                for item in arr {
                    match serde_json::from_value::<TieGroupSpec>(item.clone()) {
                        Ok(g) => tie_groups.push(g),
                        Err(e) => return err_text(format!("invalid tie_group: {e}")),
                    }
                }
            }
            let registration = match args
                .get("registration")
                .and_then(|v| v.as_str())
                .unwrap_or("auto")
            {
                "exact" => RegistrationMode::Exact,
                "bbox" => RegistrationMode::Bbox,
                _ => RegistrationMode::Auto,
            };
            let out_json = args.get("out_json").and_then(|v| v.as_str()).map(PathBuf::from);
            let out_sheet = args.get("out_sheet").and_then(|v| v.as_str()).map(PathBuf::from);
            let opts = SolveLightingOptions {
                train_views,
                holdout_views,
                camera_response_path: args
                    .get("camera_response")
                    .and_then(|v| v.as_str())
                    .map(PathBuf::from),
                prior_weights,
                prior_strength: args
                    .get("prior_strength")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
                tie_groups,
                min_support_px: args
                    .get("min_support_px")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(DEFAULT_MIN_SUPPORT_PX),
                support_threshold: args
                    .get("support_threshold")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(DEFAULT_SUPPORT_THRESHOLD),
                weight_bounds: (0.0, 20.0),
                registration,
                max_holdout_regression: args
                    .get("max_holdout_regression")
                    .and_then(|v| v.as_f64()),
                out_json: out_json.clone(),
                out_sheet: out_sheet.clone(),
            };
            match solve_lighting_multiview_with_locks(&opts, &locks) {
                Ok(sol) => {
                    let mut content = vec![json!({
                        "type": "text",
                        "text": serde_json::to_string_pretty(&sol).unwrap_or_default()
                    })];
                    if let Some(sp) = &out_sheet {
                        if let Ok(bytes) = std::fs::read(sp) {
                            content.push(json!({
                                "type": "image",
                                "data": base64::engine::general_purpose::STANDARD.encode(bytes),
                                "mimeType": "image/png"
                            }));
                        }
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
            if let Err(e) = session.refresh(args) {
                return err_text(e);
            }
            let Some(glb) = args.get("glb").and_then(|v| v.as_str()) else {
                return err_text("missing `glb`");
            };
            let mode = match args.get("mode") {
                None => "both",
                Some(Value::String(s)) if matches!(s.as_str(), "geo" | "tex" | "both") => s.as_str(),
                _ => return err_text("verify mode must be geo, tex or both"),
            };
            let steps = args
                .get("sweep_steps")
                .and_then(|v| v.as_u64())
                .unwrap_or(36) as usize;
            let spec = session.spec.as_ref().unwrap();
            let solved = session.solved.as_ref().unwrap();
            let mut out = serde_json::Map::new();
            if mode == "geo" || mode == "both" {
                match verify_geometry(Path::new(glb), solved, &[], None, steps) {
                    Ok(g) => match mate_report::geometry(solved, &g) {
                        Ok(report) => { out.insert("geo".to_string(), report); }
                        Err(e) => return err_text(format!("verify_geo: {e}")),
                    },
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
                interpretation: args
                    .get("interpretation")
                    .and_then(Value::as_str)
                    .map(std::path::PathBuf::from),
                evidence: args
                    .get("evidence")
                    .and_then(Value::as_str)
                    .map(std::path::PathBuf::from),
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
                        "For capture-based reconstruction, prefer spatial_triage (1-call interpret + propose + plan_missing) into the root blueprint's spatial directory, then resolve confirmed choices and emit [layout] in 1 call via spatial_commit. ",
                        "Use fit_vars to auto-tune scalar [vars] against reference views in Rust with zero LLM trial turns. ",
                        "Preserve condition, leave unseen regions unknown and label unverified dimensions and motion as inferred. ",
                        "For an unmarked still or fixed-camera sequence try spatial_propose first. Use spatial_choose to answer only the offered questions. Reserve spatial_mark for explicit manual corrections. Use spatial_emit_layout for selected tracks, marked stills and posed depth before authoring new solids. Validate exported triangles with build and use spatial_verify with independent frames to check projected motion. ",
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn temp_dir(tag: &str) -> PathBuf {
        static N: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!(
            "bd-mcp-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn parse_ok(resp: Value) -> Value {
        assert_eq!(resp["isError"], false, "MCP tool returned error: {resp}");
        let txt = resp["content"][0]["text"].as_str().unwrap();
        serde_json::from_str(txt).unwrap()
    }

    #[test]
    fn composite_spatial_triage_and_commit_run_in_two_calls() {
        let dir = temp_dir("spatial");
        let img_path = dir.join("device.png");
        let rgb = image::RgbImage::from_fn(200, 150, |x, y| {
            if (36..164).contains(&x) && (26..124).contains(&y) {
                if (64..108).contains(&x) && (42..76).contains(&y) {
                    image::Rgb([48, 132, 188])
                } else {
                    image::Rgb([184, 188, 194])
                }
            } else {
                image::Rgb([238, 239, 242])
            }
        });
        rgb.save(&img_path).unwrap();

        let mut sess = Session::new();
        // Turn 1: spatial_triage (interpret + general_shape_v1 propose + plan_missing)
        let triage = parse_ok(handle_tool_call(
            &mut sess,
            "spatial_triage",
            &json!({
                "input": img_path.to_string_lossy(),
                "out": dir.join("spatial").to_string_lossy(),
                "subject": "device"
            }),
        ));
        assert_eq!(triage["ready"], false, "{triage}");
        assert_eq!(triage["proposal"]["method"], "general_shape_v1", "{triage}");
        let pid = triage["proposal"]["proposal_id"].as_str().unwrap();
        let mut answers = serde_json::Map::new();
        for k in triage["proposal"]["questions"].as_object().unwrap().keys() {
            answers.insert(k.clone(), json!("yes"));
        }

        // Turn 2: spatial_commit (choose + emit_layout + native preflight in ONE call!)
        let bp_out = dir.join("device.bp.toml");
        let commit = parse_ok(handle_tool_call(
            &mut sess,
            "spatial_commit",
            &json!({
                "interpretation": triage["interpretation_path"],
                "proposal": {
                    "image": img_path.to_string_lossy(),
                    "proposal_id": pid,
                    "answers": Value::Object(answers)
                },
                "emit_layout_out": bp_out.to_string_lossy(),
                "preflight": true
            }),
        ));
        assert_eq!(commit["ready"], true, "{commit}");
        assert_eq!(commit["automatic_method"], "general_shape_v1");
        assert_eq!(commit["preflight"]["passed"], true, "{commit}");
        assert!(bp_out.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tools_list_exposes_spatial_triage_commit_and_fit_vars() {
        let defs = tool_definitions();
        let names: Vec<&str> = defs
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        for required in ["spatial_triage", "spatial_commit", "fit_vars"] {
            assert!(names.contains(&required), "missing MCP tool {required}");
        }
    }

    #[test]
    fn dual_view_spatial_triage_and_commit_carves_c_hull_in_two_calls() {
        let dir = temp_dir("spatial_dual");
        let front_path = dir.join("front.png");
        let side_path = dir.join("side.png");
        let front = image::RgbImage::from_fn(200, 200, |x, y| {
            if (40..160).contains(&x) && (20..180).contains(&y) {
                image::Rgb([184, 180, 172])
            } else {
                image::Rgb([248, 248, 248])
            }
        });
        let side = image::RgbImage::from_fn(200, 200, |x, y| {
            let in_top = (20..65).contains(&y) && (40..160).contains(&x);
            let in_mid = (65..135).contains(&y) && (100..160).contains(&x);
            let in_bot = (135..180).contains(&y) && (30..160).contains(&x);
            if in_top || in_mid || in_bot {
                image::Rgb([184, 180, 172])
            } else {
                image::Rgb([248, 248, 248])
            }
        });
        front.save(&front_path).unwrap();
        side.save(&side_path).unwrap();

        let mut sess = Session::new();
        let triage = parse_ok(handle_tool_call(
            &mut sess,
            "spatial_triage",
            &json!({
                "input": front_path.to_string_lossy(),
                "side_image": side_path.to_string_lossy(),
                "out": dir.join("spatial").to_string_lossy(),
                "subject": "chull",
                "width_mm": 220.0
            }),
        ));
        assert_eq!(triage["proposal"]["method"], "general_shape_v1", "{triage}");
        assert_eq!(triage["proposal"]["shape"]["side_depth_measured"], true, "{triage}");
        assert_eq!(
            triage["proposal"]["shape"]["tiers"].as_array().unwrap().len(),
            3,
            "{triage}"
        );

        let bp_out = dir.join("chull.bp.toml");
        let commit = parse_ok(handle_tool_call(
            &mut sess,
            "spatial_commit",
            &json!({
                "interpretation": triage["interpretation_path"],
                "proposal": {
                    "image": front_path.to_string_lossy(),
                    "side_image": side_path.to_string_lossy(),
                    "proposal_id": triage["proposal"]["proposal_id"],
                    "answers": {}
                },
                "emit_layout_out": bp_out.to_string_lossy(),
                "preflight": true
            }),
        ));
        assert_eq!(commit["ready"], true, "{commit}");
        assert_eq!(commit["preflight"]["passed"], true, "{commit}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mcp_plan_missing_and_preflight_enforce_evidence_and_reference_intent() {
        let dir = temp_dir("evidence");
        let spec_path = dir.join("root.bp.toml");
        std::fs::write(
            dir.join("reference-intent.json"),
            r#"{"schema":"bluedraft.brief.v1","objective":"exact_replica"}"#,
        )
        .unwrap();
        std::fs::write(
            &spec_path,
            r#"[meta]
name = "MCP Evidence"
units = "mm"

[envelope]
width = "W"
height = 20.0
depth = 100.0

[layout]
palette = { body = "polymer:3a3d42" }
solids = """
:board
board_geo body box W,20,100
"""

[vars]
W = { expr = "380", provenance = "MEASURED" }

[[parts]]
id = "board"
label = "Board"
role = "structure"
layer = "board"
detail_level = "shell"
shape = "box"
pos = [0.0, 10.0, 0.0]
size = ["W", 20.0, 100.0]
provenance = "INFERRED"
"#,
        )
        .unwrap();

        let mut sess = Session::new();
        let plan_missing = parse_ok(handle_tool_call(
            &mut sess,
            "plan_missing",
            &json!({ "spec": spec_path.to_string_lossy() }),
        ));
        assert_eq!(plan_missing["ready_to_sculpt"], false);
        assert_eq!(
            plan_missing["measured_summary"]["evidence"]["blocking"][0]["code"],
            "missing_evidence_binding"
        );

        let pf_fail = parse_ok(handle_tool_call(
            &mut sess,
            "preflight",
            &json!({ "spec": spec_path.to_string_lossy(), "native_only": true, "strict": true }),
        ));
        assert_eq!(pf_fail["passed"], false);

        // Bind valid evidence
        std::fs::write(
            &spec_path,
            r#"[meta]
name = "MCP Evidence"
units = "mm"
evidence = "evidence.json"

[envelope]
width = "W"
height = 20.0
depth = 100.0

[layout]
palette = { body = "polymer:3a3d42" }
solids = """
:board
board_geo body box W,20,100
"""

[vars]
W = { expr = "380", provenance = "MEASURED" }

[[parts]]
id = "board"
label = "Board"
role = "structure"
layer = "board"
detail_level = "shell"
shape = "box"
pos = [0.0, 10.0, 0.0]
size = ["W", 20.0, 100.0]
provenance = "INFERRED"
"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("evidence.json"),
            r#"{
              "schema": "bluedraft.evidence.v1",
              "objective": "exact_replica",
              "sources": [{ "id": "spec", "kind": "exact_specimen", "locator": "bench", "revision": "s1" }],
              "claims": [{
                "target": "var:W",
                "property": "value",
                "value": 380,
                "units": "mm",
                "status": "measured",
                "source_ids": ["spec"],
                "revisions": { "spec": "s1" }
              }]
            }"#,
        )
        .unwrap();
        let pf_ok = parse_ok(handle_tool_call(
            &mut sess,
            "preflight",
            &json!({ "spec": spec_path.to_string_lossy(), "native_only": true, "strict": true }),
        ));
        assert_eq!(pf_ok["passed"], true, "{pf_ok}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
