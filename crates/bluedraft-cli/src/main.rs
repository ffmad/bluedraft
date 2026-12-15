use anyhow::{Context, Result};
use bluedraft_core::animate::{
    export_posed_glb, inject_glb_animations, render_4state_preview_sheet,
};
use bluedraft_core::build::{run_build_pipeline, BuildOptions};
use bluedraft_core::dfm::{run_dfm_check, DfmOptions, DfmProcess};
use bluedraft_core::diff::{run_edge_diff_with_options, EdgeDiffOptions};
use bluedraft_core::fit_vars::{run_fit_vars, FitRef, FitVarsOptions};
use bluedraft_core::lookdev::{
    fit_camera_response, load_prior_weights_json, solve_lighting_multiview_with_locks,
    LightingViewInput, RegistrationMode, SolveLightingOptions, TieGroupSpec,
    DEFAULT_MIN_SUPPORT_PX, DEFAULT_SUPPORT_THRESHOLD,
};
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
use bluedraft_core::verify_mech::verify_mechanics;
use bluedraft_core::verify_tex::verify_textures;
use clap::{Parser, Subcommand};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

mod apply_look;
mod environment;
mod kit;
mod optimize;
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
enum SpatialCommand {
    /// Cross-check aligned relative depth across tracked frames of a local video.
    FuseDepth {
        /// video.json produced by reconstruct-video
        video: PathBuf,
        /// Folder with inverse-depth kf_XXXX.dpt files
        #[arg(long)]
        fields: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Optional partial, relative-scale GLB. Check surface.status for abstentions.
        #[arg(long)]
        surface: Option<PathBuf>,
    },
    /// Prepare one masked RGB input for a local shape estimator. No network calls.
    ShapeInput {
        image: PathBuf,
        /// Skip inference for well-supported rounded or planar profiles.
        #[arg(long)]
        if_uncertain: bool,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        focus: Option<String>,
        #[arg(long)]
        object_depth: Option<PathBuf>,
    },
    /// Build an isolated object, or register it into a room photo with relative depth.
    Photo {
        /// Object photo. Omit for a room without an inserted object.
        image: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        room: Option<PathBuf>,
        #[arg(long)]
        side: Option<PathBuf>,
        /// Optional relative inverse depth fields from the offline adapter.
        #[arg(long)]
        room_depth: Option<PathBuf>,
        /// Sparse camera-z PNG from the matching reconstruct-video frame.
        #[arg(long)]
        sparse_depth: Option<PathBuf>,
        #[arg(long)]
        object_depth: Option<PathBuf>,
        /// Optional inverse depth of the +X view, in its own image coordinates.
        #[arg(long, requires = "side")]
        side_depth: Option<PathBuf>,
        /// Optional BDV1 shape hypothesis. Never used with a real side view.
        #[arg(long, requires = "image", conflicts_with = "side")]
        shape_prior: Option<PathBuf>,
        #[arg(long)]
        width_mm: Option<f32>,
        /// Normalized x,y in the object photo.
        #[arg(long)]
        focus: Option<String>,
        /// Normalized x,y in the wider room. Leave unset for automatic registration.
        #[arg(long)]
        place: Option<String>,
        #[arg(long, default_value_t=1.0)]
        thickness: f32,
        /// Camera field of view along the longer image dimension.
        #[arg(long, default_value_t=68.0)]
        fov: f32,
    },
    /// Compare surface and motion hypotheses for an unmarked still, clip or time-stamped RGB bundle
    Propose {
        report: PathBuf,
        #[arg(long, visible_alias = "capture")]
        image: PathBuf,
        /// Optional side orthographic still for dual-view visual-hull depth carving (`front ∩ side`)
        #[arg(long)]
        side: Option<PathBuf>,
        /// Which direction the subject front faces in `--side`: `left` (default, OrthoView::Right) or `right` (OrthoView::Left)
        #[arg(long, default_value = "left")]
        side_facing: String,
        /// Optional top orthographic plan still for 3-view visual-hull plan extrusion (`front ∩ side ∩ top`)
        #[arg(long)]
        top: Option<PathBuf>,
    },
    /// Accept the offered choices with a bounded JSON map of yes, no or unknown answers
    Choose {
        report: PathBuf,
        #[arg(long, visible_alias = "capture")]
        image: PathBuf,
        /// Optional side orthographic still matching the proposal
        #[arg(long)]
        side: Option<PathBuf>,
        /// Subject front facing in `--side` (`left` or `right`), matching the proposal
        #[arg(long, default_value = "left")]
        side_facing: String,
        /// Optional top orthographic plan still matching the proposal
        #[arg(long)]
        top: Option<PathBuf>,
        #[arg(long)]
        proposal: String,
        #[arg(long)]
        answers: String,
    },
    /// Create a new editable, review-bound native blueprint alongside spatial/
    EmitLayout {
        report: PathBuf,
        /// Project RGB from the original still onto accepted inserts in decals/
        #[arg(long)]
        surface_source: Option<PathBuf>,
        /// Emit opt-in parametric hinged doors (`[[joints]] kind="hinge"`) on verified floor-resting openings
        #[arg(long, default_value_t = false)]
        openable_doors: bool,
        #[arg(long)]
        out: PathBuf,
    },
    /// Match scanned `ObjectProxy` bounding volumes against local blueprint catalog directories
    MatchProxies {
        report: PathBuf,
        /// One or more catalog directories (or .bp.toml paths) to match against
        #[arg(long = "catalog", required = true)]
        catalog: Vec<PathBuf>,
        #[arg(long, default_value_t = 3)]
        top_k: usize,
    },
    /// Independently check an export against the bound structural observations
    Verify {
        report: PathBuf,
        #[arg(long)]
        spec: PathBuf,
        #[arg(long)]
        glb: PathBuf,
        /// Additional registered views, kept separate from inference
        #[arg(long)]
        held_out: Option<PathBuf>,
    },
    /// Record a single local decision against a specific review revision
    Decide {
        report: PathBuf,
        #[arg(long)]
        revision: String,
        #[arg(long)]
        claim: String,
        #[arg(long)]
        choice: String,
        #[arg(long)]
        width_mm: Option<f64>,
    },
    /// Regenerate a report after editing its decisions file
    Replay { report: PathBuf },
    /// Verify evidence, decisions and report without writing
    Inspect {
        report: PathBuf,
        #[arg(long, visible_alias = "capture")]
        image: Option<PathBuf>,
    },
    /// Pure-Rust orthographic photo-projection texturing onto a compiled .glb (zero LLM, <500ms)
    ProjectPbr {
        glb: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        front: Option<PathBuf>,
        #[arg(long)]
        side: Option<PathBuf>,
        /// Subject front facing in `--side`: `left` (default) or `right`
        #[arg(long, default_value = "left")]
        side_facing: String,
        #[arg(long)]
        right: Option<PathBuf>,
        #[arg(long)]
        left: Option<PathBuf>,
        #[arg(long)]
        top: Option<PathBuf>,
        #[arg(long)]
        back: Option<PathBuf>,
        /// Output UV0 atlas size (square, default 1024)
        #[arg(long, default_value_t = 1024)]
        size: u32,
        /// Disable mirroring a single side photo onto the opposite flank
        #[arg(long, default_value_t = false)]
        no_mirror_side: bool,
        /// Optional PNG dump of the primary projected albedo atlas
        #[arg(long)]
        out_albedo: Option<PathBuf>,
        /// Apply pure-Rust edge-preserving delighting (auto-WB + directional shading removal + glare suppression)
        #[arg(long, default_value_t = false)]
        delight: bool,
        /// Delighting directional-shading flattening strength (0.0..=1.0, default 0.65)
        #[arg(long, default_value_t = 0.65)]
        delight_strength: f64,
        /// Optional `camera_response.json` fitted via `bluedraft calibrate-camera` (inverts camera response before projection)
        #[arg(long)]
        camera_response: Option<PathBuf>,
    },
    /// Replace a still's local evidence strokes after checking its digest
    Mark {
        report: PathBuf,
        #[arg(long)]
        revision: String,
        #[arg(long)]
        image: PathBuf,
        #[arg(
            long,
            conflicts_with = "marks_file",
            required_unless_present = "marks_file"
        )]
        marks_json: Option<String>,
        #[arg(long)]
        marks_file: Option<PathBuf>,
    },
    /// Offline native-Rust video SfM: recover 3D camera poses, sparse+semi-dense points, surfaces and video.json
    ReconstructVideo {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Isolate one rigid object and reconstruct it from a camera orbit or turntable.
        #[arg(long)]
        object: bool,
        /// Optional first-frame subject point as normalized x,y, e.g. 0.4,0.55.
        #[arg(long, requires = "object", value_name = "X,Y")]
        object_seed: Option<String>,
        /// Presentation-time frame sampling rate in Hz (default 12.0)
        #[arg(long, default_value_t = 12.0)]
        fps: f64,
        /// Maximum working frame dimension in pixels (default 480)
        #[arg(long, default_value_t = 480)]
        max_dim: u32,
        /// Lock longest-axis camera FOV in degrees. Object orbits can refine the 64° default.
        #[arg(long)]
        fov_deg: Option<f64>,
        /// Skip writing per-keyframe 16-bit depth PNGs
        #[arg(long, default_value_t = false)]
        no_depth: bool,
        /// Skip writing keyframe RGB reference PNGs
        #[arg(long, default_value_t = false)]
        no_keyframe_rgb: bool,
        /// Skip writing editable starter scene.bp.toml
        #[arg(long, default_value_t = false)]
        no_blueprint: bool,
    },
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
    /// Replace a blueprint, bound evidence file, or root look.bdlook.json, writing a new revision.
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
    /// Build, inspect or export a procedural outdoor scene from an environment recipe.
    Environment(environment::Options),
    /// Inspect placements and automatic corrections in a blueprint [layout].
    Layout {
        spec: PathBuf,
        /// Print the resolved, editable Sculta text instead of the placement report.
        #[arg(long, conflicts_with = "bake")]
        sculta: bool,
        /// Print the default Rust baker configuration.
        #[arg(long)]
        bake: bool,
    },
    /// Write reusable solid, frame, pattern and surface functions as editable Sculta.
    Kit {
        #[arg(long)]
        out: PathBuf,
        /// Quarter-circle subdivisions in the rounded tube profile.
        #[arg(long, default_value_t = 6)]
        segments: u32,
    },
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
    /// Analyze a still, video or JSON capture bundle locally
    Interpret {
        input: PathBuf,
        #[arg(long, default_value = "spatial")]
        out: PathBuf,
        #[arg(long, default_value = "subject")]
        subject: String,
        #[arg(long)]
        width_mm: Option<f64>,
    },
    /// Inspect and resolve a saved spatial review offline
    Spatial {
        #[command(subcommand)]
        action: SpatialCommand,
    },
    /// Domain-agnostic analysis of missing visual views & under-constrained design directions (zero hardcoded questions)
    Plan {
        #[arg(long)]
        interpretation: Option<PathBuf>,
        /// Optional bluedraft.evidence.v1 ledger path (auto-loads root [meta].evidence when omitted)
        #[arg(long)]
        evidence: Option<PathBuf>,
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
    /// Generate parametric surfaces or renew named meshes on an existing rigid GLB.
    Forms {
        spec: PathBuf,
        /// Material and assembly template. Omit for a standalone unpainted study.
        #[arg(long)]
        source: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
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
        /// Maximum number of non-overlapping worst residual crops to extract (default 4, 0 disables)
        #[arg(long, default_value_t = 4)]
        top_k: usize,
        /// Optional zoomed Worst-K residual contact sheet PNG (`>= 480 px` per crop tile)
        #[arg(long, alias = "out-worst-crops")]
        worst_crops: Option<PathBuf>,
        #[arg(long, alias = "report")]
        out_json: Option<PathBuf>,
        #[arg(long)]
        strict: bool,
    },
    /// Fit an invertible camera response / exposure / white-balance model separating camera tone from PBR albedo
    CalibrateCamera {
        reference: PathBuf,
        candidate: PathBuf,
        #[arg(long, default_value_t = 512)]
        size: u32,
        /// Output `camera_response.json` (directly consumable by `spatial project-pbr --camera-response`)
        #[arg(long, alias = "out-json")]
        out: Option<PathBuf>,
        /// Optional 4-panel visual calibration sheet PNG (`480 px`/tile)
        #[arg(long)]
        sheet: Option<PathBuf>,
    },
    /// Solve support-aware linear lighting weights over isolated unit-light basis passes (`jolteon.light_basis.v1`), across 1+ camera views with optional authored priors, tied lamp groups, and held-out view validation
    SolveLighting {
        /// Optional single-view reference photo (or use repeatable `--view [name=]ref.png:light_basis.json`)
        reference: Option<PathBuf>,
        /// Optional single-view `light_basis.json` emitted by `jolteon --render-basis`
        basis_manifest: Option<PathBuf>,
        /// Repeatable training view `[name=]reference.png:light_basis.json[:camera_response.json]`
        #[arg(long = "view", value_name = "[NAME=]REF:MANIFEST[:CAM]")]
        views: Vec<String>,
        /// Repeatable excluded/held-out validation view `[name=]reference.png:light_basis.json[:camera_response.json]`
        #[arg(long = "holdout", value_name = "[NAME=]REF:MANIFEST[:CAM]")]
        holdouts: Vec<String>,
        /// Optional default `camera_response.json` to invert before solving linear light weights
        #[arg(long)]
        camera_response: Option<PathBuf>,
        /// Authored prior regularization strength (`lambda >= 0`, shrinks weak/collinear lights toward prior weight `1.0`)
        #[arg(long, default_value_t = 0.0)]
        prior: f64,
        /// Optional JSON file (`{id: weight}` or prior `lighting.json`) overriding authored prior weights (default `1.0`)
        #[arg(long)]
        prior_weights: Option<PathBuf>,
        /// Fix a pass at an exact gain (default 1.0) within bounds. Repeatable. Hard ties share the lock.
        #[arg(long = "lock-pass", value_name = "ID[=GAIN]")]
        lock_passes: Vec<String>,
        /// Repeatable paired/tied lamp group `group_name=id1,id2[,...]` sharing a constrained gain
        #[arg(long = "tie-group", value_name = "GROUP=ID1,ID2,...")]
        tie_groups: Vec<String>,
        /// Optional soft tie coupling strength (`None` = hard shared gain variable across grouped lamps)
        #[arg(long)]
        tie_strength: Option<f64>,
        /// Minimum valid foreground pixels above `--support-threshold` across training views to treat a light as observed
        #[arg(long, default_value_t = DEFAULT_MIN_SUPPORT_PX)]
        min_support_px: usize,
        /// Linear radiance threshold defining meaningful per-pixel pass support
        #[arg(long, default_value_t = DEFAULT_SUPPORT_THRESHOLD)]
        support_threshold: f64,
        /// Allowed weight bounds `min,max` (e.g. `0.0,20.0` or `0.2,4.0`)
        #[arg(long, default_value = "0.0,20.0")]
        bounds: String,
        /// Reference-to-basis registration policy (`auto`, `exact` area-resampled full frame, or `bbox` isolated product)
        #[arg(long, default_value = "auto")]
        registration: String,
        /// Optional promotion gate: fail if any held-out view regresses over unit weights by more than this CIE76 ΔE
        #[arg(long)]
        max_holdout_regression: Option<f64>,
        /// Output `lighting.json` with solved per-light weights, support states, and per-view/holdout scores
        #[arg(long, alias = "out-json")]
        out: Option<PathBuf>,
        /// Optional lighting fit comparison sheet PNG (`480 px`/tile, 1 row per view)
        #[arg(long)]
        sheet: Option<PathBuf>,
    },
    /// Zero-LLM closed-loop parametric variable auto-fitter against 1+ reference views (`--ref front=ref.png`) and/or physical tip-over balance (`--balance`)
    FitVars {
        spec: PathBuf,
        /// Repeatable view=path references (e.g. `--ref front=front.png --ref side=side.png`; optional when `--balance` is enabled)
        #[arg(long = "ref")]
        refs: Vec<String>,
        /// Optional comma-separated subset of `[vars]` keys to tune (omit to auto-discover editable scalar vars)
        #[arg(long)]
        vars: Option<String>,
        /// Wall-clock optimization budget in seconds
        #[arg(long, default_value_t = 15.0)]
        budget: f64,
        /// Hard upper bound on candidate geometry evaluations
        #[arg(long, default_value_t = 96)]
        max_evals: usize,
        /// Maximum relative excursion from each initial variable value (0.45 = ±45%)
        #[arg(long, default_value_t = 0.45)]
        max_delta: f64,
        /// Raster resolution during search (verification runs at max(size, 512))
        #[arg(long, default_value_t = 384)]
        size: u32,
        /// Optional directory to emit before/after Red/Blue edge-diff overlays and fit_report.json
        #[arg(long)]
        out: Option<PathBuf>,
        /// Surgically write improved `[vars]` values back to `<spec>` when loss strictly decreases
        #[arg(long, default_value_t = false)]
        commit: bool,
        /// Couple physical CoM & articulated tip-over stability (`verify-mech`) into the objective
        #[arg(long, default_value_t = false)]
        balance: bool,
        /// Target minimum tip-over margin in mm when `--balance` is set
        #[arg(long, default_value_t = 4.0)]
        min_margin_mm: f64,
        /// Optional manufacturing DFM penalty (`fdm | sla | mold | cnc`)
        #[arg(long)]
        dfm: Option<String>,
    },
    /// Exact articulated physical mass, 3D CoM, BOM, and grounded tip-over stability verifier across all `[[joints]]` poses
    VerifyMech {
        spec: PathBuf,
        glb: PathBuf,
        /// Required minimum signed tip-over margin in mm (default 2.0 mm)
        #[arg(long, default_value_t = 2.0)]
        min_margin_mm: f64,
        /// Optional JSON report output path (e.g. verify_mech.json)
        #[arg(long, alias = "out-json")]
        out: Option<PathBuf>,
        /// Exit code 3 if any articulated pose tips below `--min-margin-mm`
        #[arg(long, default_value_t = false)]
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
        /// Bind reconstruction claims to observations and recorded choices
        #[arg(long)]
        interpretation: Option<PathBuf>,
        /// Optional bluedraft.evidence.v1 ledger path (auto-loads root [meta].evidence when omitted)
        #[arg(long)]
        evidence: Option<PathBuf>,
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
    /// Select an exterior LOD using adaptive tessellation, detail baking and visual comparison.
    Optimize(optimize::Args),
    /// Approximate surface finishes for Jolteon on a new GLB, preserving the source.
    ApplyLook(apply_look::Args),
    /// Reduce a rigid GLB copy, preserving the node hierarchy and animations.
    Reduce {
        glb: PathBuf,
        /// New file. The source and any existing output are protected.
        #[arg(long)]
        out: PathBuf,
        /// Remove triangles entirely inside another opaque solid in the same primitive. Exterior views only.
        #[arg(long)]
        cull_buried: bool,
        /// Approximate edge-collapse tolerance in local mesh units. Zero disables edge collapse.
        #[arg(long, default_value_t = 0.)]
        tolerance: f64,
        /// Retriangulate across UV splits to a view-independent scene draw budget.
        #[arg(long)]
        triangles: Option<usize>,
        /// Transfer normals between tangent frames on a packed UV0 atlas.
        #[arg(long)]
        bake: bool,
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
        Commands::Environment(o) => environment::run(o)?,
        Commands::Kit { out, segments } => kit::write(&out, segments)?,
        Commands::Layout { spec, sculta, bake } => {
            let assembly = bluedraft_core::layout::resolved(&load_spec(&spec)?)?;
            if sculta {
                print!("{}", assembly.sculta);
            } else if bake {
                println!("{}", serde_json::to_string_pretty(&assembly.bake)?);
            } else {
                println!("{}", serde_json::to_string_pretty(&assembly)?);
            }
        }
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
        Commands::Interpret {
            input,
            out,
            subject,
            width_mm,
        } => {
            let report = bluedraft_core::spatial::capture(&input, &out, &subject, width_mm)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Spatial { action } => {
            use bluedraft_core::spatial::{load, update, Decision};
            let result = match action {
                SpatialCommand::FuseDepth {
                    video,
                    fields,
                    out,
                    surface,
                } => {
                    let summary = bluedraft_core::spatial::photo::fusion::fuse_with_surface(
                        &video,
                        &fields,
                        &out,
                        surface.as_deref(),
                    )?;
                    println!("{}", serde_json::to_string_pretty(&summary)?);
                    return Ok(());
                }
                SpatialCommand::ShapeInput { image, out, focus, object_depth, if_uncertain } => {
                    use bluedraft_core::spatial::photo::{coord, shape_input};
                    let prepared = shape_input(&image, coord(focus)?, object_depth.as_deref(), &out, if_uncertain)?;
                    println!("{}", serde_json::json!({"prepared":prepared}));
                    return Ok(());
                }
                SpatialCommand::Photo {
                    image, out, room, side, room_depth, sparse_depth, object_depth, side_depth, shape_prior, width_mm,
                    focus, place, thickness, fov,
                } => {
                    use bluedraft_core::spatial::photo::{coord, reconstruct_with_shape, Options};
                    let result = reconstruct_with_shape(Options {
                        image, out, room, side, room_depth, sparse_depth, object_depth, width_mm,
                        focus: coord(focus)?, place: coord(place)?, thickness, fov,
                    }, side_depth.as_deref(), shape_prior.as_deref().map(|p|
                        (p, bluedraft_core::project::sha256_hex as fn(&[u8]) -> String)))?;
                    println!("{}", serde_json::to_string_pretty(&result)?);
                    return Ok(());
                }
                SpatialCommand::Choose {
                    report,
                    image,
                    side,
                    side_facing,
                    top,
                    proposal,
                    answers,
                } => {
                    let facing = match side_facing.to_ascii_lowercase().as_str() {
                        "left" => bluedraft_core::spatial::SideFacing::Left,
                        "right" => bluedraft_core::spatial::SideFacing::Right,
                        other => anyhow::bail!("invalid --side-facing {other:?}; expected left or right"),
                    };
                    bluedraft_core::spatial::choose_with_views(
                        &report,
                        &image,
                        side.as_deref(),
                        facing,
                        top.as_deref(),
                        &proposal,
                        serde_json::from_str(&answers)?,
                    )?
                }
                SpatialCommand::Propose {
                    report,
                    image,
                    side,
                    side_facing,
                    top,
                } => {
                    let facing = match side_facing.to_ascii_lowercase().as_str() {
                        "left" => bluedraft_core::spatial::SideFacing::Left,
                        "right" => bluedraft_core::spatial::SideFacing::Right,
                        other => anyhow::bail!("invalid --side-facing {other:?}; expected left or right"),
                    };
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&bluedraft_core::spatial::propose_with_views(
                            &report,
                            &image,
                            side.as_deref(),
                            facing,
                            top.as_deref(),
                        )?)?
                    );
                    return Ok(());
                }
                SpatialCommand::ProjectPbr {
                    glb,
                    out,
                    front,
                    side,
                    side_facing,
                    right,
                    left,
                    top,
                    back,
                    size,
                    no_mirror_side,
                    out_albedo,
                    delight,
                    delight_strength,
                    camera_response,
                } => {
                    let facing = match side_facing.to_ascii_lowercase().as_str() {
                        "left" => bluedraft_core::spatial::SideFacing::Left,
                        "right" => bluedraft_core::spatial::SideFacing::Right,
                        other => anyhow::bail!("invalid --side-facing {other:?}; expected left or right"),
                    };
                    let rep = bluedraft_core::spatial::project_pbr(
                        &glb,
                        &out,
                        &bluedraft_core::spatial::ProjectPbrOptions {
                            front,
                            back,
                            right,
                            left,
                            top,
                            side,
                            side_facing: facing,
                            size,
                            mirror_single_side: !no_mirror_side,
                            out_albedo_png: out_albedo,
                            delight,
                            delight_strength,
                            camera_response,
                        },
                    )?;
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                    return Ok(());
                }
                SpatialCommand::EmitLayout {
                    report,
                    out,
                    surface_source,
                    openable_doors,
                } => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&bluedraft_core::spatial::emit_with_options(
                            &report,
                            &out,
                            surface_source.as_deref(),
                            openable_doors,
                        )?)?
                    );
                    return Ok(());
                }
                SpatialCommand::ReconstructVideo {
                    object,
                    object_seed,
                    input,
                    out,
                    fps,
                    max_dim,
                    fov_deg,
                    no_depth,
                    no_keyframe_rgb,
                    no_blueprint,
                } => {
                    let opts = bluedraft_core::spatial::video::ReconstructVideoOptions {
                        sample_fps: fps,
                        max_dim,
                        max_dim_fov_deg: fov_deg.unwrap_or(64.0),
                        emit_depth: !no_depth,
                        emit_keyframe_rgb: !no_keyframe_rgb,
                        emit_blueprint: !no_blueprint,
                        ..Default::default()
                    };
                    if object {
                        let seed = object_seed
                            .map(|s| -> anyhow::Result<[f32; 2]> {
                                let (x, y) = s.split_once(',').ok_or_else(|| {
                                    anyhow::anyhow!("expected normalized x,y for --object-seed")
                                })?;
                                Ok([x.trim().parse()?, y.trim().parse()?])
                            })
                            .transpose()?;
                        let report = bluedraft_core::spatial::video::reconstruct_object_video(
                            &input,
                            &out,
                            &opts,
                            seed,
                            fov_deg.is_none(),
                            bluedraft_core::project::sha256_hex,
                        )?;
                        println!("{}", serde_json::to_string_pretty(&report)?);
                        return Ok(());
                    }
                    let rec =
                        bluedraft_core::spatial::video::reconstruct_video(&input, &out, &opts)?;
                    let summary = bluedraft_core::spatial::video::ReconstructVideoCliOutput {
                        video_json: out.join("video.json"),
                        scale: rec.scale,
                        frames: rec.frames.len(),
                        points: rec.points.len(),
                        surfaces: rec.surfaces.len(),
                        median_reproj_err_px: rec.metrics.median_reproj_err_px,
                        anchor_parallax_deg: rec.metrics.anchor_parallax_deg,
                        trajectory_length: rec.metrics.trajectory_length,
                        blueprint_file: rec.blueprint_file.map(|p| out.join(p)),
                        warnings: rec.warnings,
                    };
                    println!("{}", serde_json::to_string_pretty(&summary)?);
                    return Ok(());
                }
                SpatialCommand::MatchProxies {
                    report,
                    catalog,
                    top_k,
                } => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&bluedraft_core::spatial::match_proxies(
                            &report,
                            &catalog,
                            top_k,
                        )?)?
                    );
                    return Ok(());
                }
                SpatialCommand::Verify {
                    report,
                    spec,
                    glb,
                    held_out,
                } => {
                    let spec = toml::from_str(&std::fs::read_to_string(&spec)?)?;
                    let mut audit = bluedraft_core::spatial::audit(&report, &spec, &glb)?;
                    if let Some(view) = held_out {
                        let extra =
                            bluedraft_core::spatial::verify_extra(&report, &spec, &glb, &view)?;
                        audit.passed &= extra["passed"].as_bool().unwrap_or(true);
                        audit.held_out = Some(extra);
                    }
                    println!("{}", serde_json::to_string_pretty(&audit)?);
                    anyhow::ensure!(audit.passed, "spatial verification failed");
                    return Ok(());
                }
                SpatialCommand::Inspect { report, image } => match image {
                    None => load(&report)?,
                    Some(image) => bluedraft_core::spatial::inspect_image(&report, &image)?,
                },
                SpatialCommand::Mark {
                    report,
                    revision,
                    image,
                    marks_json,
                    marks_file,
                } => {
                    let json = match marks_file {
                        Some(f) => {
                            anyhow::ensure!(
                                f.metadata()?.is_file() && f.metadata()?.len() <= 256 * 1024,
                                "expected mark file under 256 KiB"
                            );
                            std::fs::read_to_string(f)?
                        }
                        None => marks_json.context("pass --marks-file or --marks-json")?,
                    };
                    bluedraft_core::spatial::mark(
                        &report,
                        &revision,
                        &image,
                        serde_json::from_str(&json)?,
                    )?
                }
                SpatialCommand::Replay { report } => update(&report, None)?,
                SpatialCommand::Decide {
                    report,
                    revision,
                    claim,
                    choice,
                    width_mm,
                } => {
                    let choice = serde_json::from_value(serde_json::Value::String(choice))?;
                    update(
                        &report,
                        Some((&revision, &claim, Decision { choice, width_mm })),
                    )?
                }
            };
            println!("{}", serde_json::to_string_pretty(&result)?);
        }
        Commands::Plan {
            profiles,
            spec,
            interpretation,
            evidence,
        } => {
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
            let mut plan = analyze_missing_pieces(&loaded_profiles, loaded_spec.as_ref());
            let mut spatial_report: Option<bluedraft_core::spatial::Interpretation> = None;
            if let Some(path) = interpretation.or_else(|| {
                spec.as_deref()
                    .and_then(bluedraft_core::spatial::project_report)
            }) {
                let report = bluedraft_core::spatial::load(&path)?;
                bluedraft_core::spatial::apply_to_plan(
                    &mut plan,
                    &report,
                    profiles.is_empty() && spec.is_none(),
                );
                spatial_report = Some(report);
            }
            bluedraft_core::evidence::apply_spec_evidence_to_plan(
                &mut plan,
                spec.as_deref(),
                evidence.as_deref(),
                spatial_report.as_ref(),
            );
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
        Commands::Forms { spec, source, out } => {
            let report = bluedraft_core::forms::export(&spec, source.as_deref(), &out)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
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
            top_k,
            worst_crops,
            out_json,
            strict,
        } => {
            let v = OrthoView::parse(&view)?;
            let u = parse_units(&units)?;
            let report = run_edge_diff_with_options(
                &reference,
                &candidate,
                v,
                size,
                ref_width,
                1.0 / u.to_meters(),
                iou_min,
                &EdgeDiffOptions {
                    part_filter: part.as_deref(),
                    overlay_out: out.as_deref(),
                    top_k,
                    worst_crops_out: worst_crops.as_deref(),
                },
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
        Commands::CalibrateCamera {
            reference,
            candidate,
            size,
            out,
            sheet,
        } => {
            let report = fit_camera_response(
                &reference,
                &candidate,
                size,
                out.as_deref(),
                sheet.as_deref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::SolveLighting {
            reference,
            basis_manifest,
            views,
            holdouts,
            camera_response,
            prior,
            prior_weights,
            lock_passes,
            tie_groups,
            tie_strength,
            min_support_px,
            support_threshold,
            bounds,
            registration,
            max_holdout_regression,
            out,
            sheet,
        } => {
            let parse_view_spec = |raw: &str, idx: usize, kind: &str| -> Result<LightingViewInput> {
                let (explicit_name, rest) = match raw.split_once('=') {
                    Some((n, r)) if !n.contains('/') && !n.contains(':') => (Some(n.trim().to_string()), r),
                    _ => (None, raw),
                };
                let parts: Vec<&str> = rest.split(':').collect();
                if parts.len() < 2 || parts.len() > 3 {
                    anyhow::bail!(
                        "invalid --{kind} {raw:?}; expected [name=]reference.png:light_basis.json[:camera_response.json]"
                    );
                }
                let ref_p = PathBuf::from(parts[0]);
                let man_p = PathBuf::from(parts[1]);
                let cam_p = parts.get(2).filter(|s| !s.is_empty()).map(PathBuf::from);
                let name = explicit_name.unwrap_or_else(|| {
                    ref_p
                        .parent()
                        .and_then(|p| p.file_name())
                        .and_then(|s| s.to_str())
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                        .unwrap_or_else(|| format!("{kind}_{idx}"))
                });
                Ok(LightingViewInput {
                    name,
                    reference_path: ref_p,
                    basis_manifest_path: man_p,
                    camera_response_path: cam_p,
                })
            };

            let mut train_views = Vec::new();
            match (reference, basis_manifest) {
                (Some(r), Some(m)) => {
                    let name = r
                        .parent()
                        .and_then(|p| p.file_name())
                        .and_then(|s| s.to_str())
                        .unwrap_or("view_0")
                        .to_string();
                    train_views.push(LightingViewInput {
                        name,
                        reference_path: r,
                        basis_manifest_path: m,
                        camera_response_path: None,
                    });
                }
                (None, None) => {}
                _ => anyhow::bail!(
                    "solve-lighting requires both <reference> and <basis_manifest>, or repeatable --view flags"
                ),
            }
            for (idx, raw) in views.iter().enumerate() {
                train_views.push(parse_view_spec(raw, idx, "view")?);
            }
            if train_views.is_empty() {
                anyhow::bail!(
                    "solve-lighting requires either `<reference> <basis_manifest>` or at least one `--view [name=]ref:manifest`"
                );
            }
            let mut holdout_views = Vec::with_capacity(holdouts.len());
            for (idx, raw) in holdouts.iter().enumerate() {
                holdout_views.push(parse_view_spec(raw, idx, "holdout")?);
            }

            let prior_map = match prior_weights.as_deref() {
                Some(p) => load_prior_weights_json(p)?,
                None => Default::default(),
            };
            let mut locks = std::collections::BTreeMap::new();
            for raw in &lock_passes {
                let (id, value) = raw.split_once('=').unwrap_or((raw, "1"));
                let id = id.trim();
                let gain = value.trim().parse::<f64>().with_context(|| {
                    format!("invalid --lock-pass {raw:?}, expected ID[=GAIN]")
                })?;
                if id.is_empty() || locks.insert(id.to_string(), gain).is_some() {
                    anyhow::bail!("empty or duplicate --lock-pass ID {id:?}");
                }
            }
            let mut parsed_ties = Vec::with_capacity(tie_groups.len());
            for raw in &tie_groups {
                let Some((gname, mem_str)) = raw.split_once('=') else {
                    anyhow::bail!(
                        "invalid --tie-group {raw:?}; expected group_name=pass_id1,pass_id2[,...]"
                    );
                };
                let members: Vec<String> = mem_str
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                parsed_ties.push(TieGroupSpec {
                    name: gname.trim().to_string(),
                    members,
                    strength: tie_strength,
                });
            }
            let (min_w, max_w) = {
                let Some((a, b)) = bounds.split_once(',') else {
                    anyhow::bail!("invalid --bounds {bounds:?}; expected min,max (e.g. 0.0,20.0)");
                };
                (
                    a.trim().parse::<f64>().context("parsing min bound")?,
                    b.trim().parse::<f64>().context("parsing max bound")?,
                )
            };
            let reg_mode = match registration.to_ascii_lowercase().as_str() {
                "auto" => RegistrationMode::Auto,
                "exact" => RegistrationMode::Exact,
                "bbox" => RegistrationMode::Bbox,
                other => anyhow::bail!(
                    "invalid --registration {other:?}; expected auto, exact, or bbox"
                ),
            };
            let opts = SolveLightingOptions {
                train_views,
                holdout_views,
                camera_response_path: camera_response,
                prior_weights: prior_map,
                prior_strength: prior,
                tie_groups: parsed_ties,
                min_support_px,
                support_threshold,
                weight_bounds: (min_w, max_w),
                registration: reg_mode,
                max_holdout_regression,
                out_json: out,
                out_sheet: sheet,
            };
            let solution = solve_lighting_multiview_with_locks(&opts, &locks)?;
            println!("{}", serde_json::to_string_pretty(&solution)?);
        }
        Commands::FitVars {
            spec,
            refs,
            vars,
            budget,
            max_evals,
            max_delta,
            size,
            out,
            commit,
            balance,
            min_margin_mm,
            dfm,
        } => {
            let mut parsed_refs = Vec::with_capacity(refs.len());
            for item in refs {
                let (v_str, p_str) = item
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("--ref {item:?} must be <view>=<path>"))?;
                parsed_refs.push(FitRef {
                    view: OrthoView::parse(v_str.trim())?,
                    path: PathBuf::from(p_str.trim()),
                });
            }
            let var_list: Vec<String> = vars
                .map(|s| {
                    s.split(',')
                        .map(str::trim)
                        .filter(|v| !v.is_empty())
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default();
            let dfm_process = dfm.as_deref().map(DfmProcess::parse).transpose()?;
            let opts = FitVarsOptions {
                refs: parsed_refs,
                vars: var_list,
                budget_secs: budget,
                max_evals,
                max_delta_frac: max_delta,
                search_size: size,
                verify_size: size.max(512),
                out_dir: out,
                commit,
                balance,
                min_margin_mm,
                dfm_process,
                ..FitVarsOptions::default()
            };
            let report = run_fit_vars(&spec, &opts)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::VerifyMech {
            spec,
            glb,
            min_margin_mm,
            out,
            strict,
        } => {
            let solved = solve_blueprint_tree(&spec)?;
            let report = verify_mechanics(&glb, &solved, min_margin_mm)?;
            let json_str = serde_json::to_string_pretty(&report)?;
            if let Some(op) = out {
                if let Some(p) = op.parent().filter(|p| !p.as_os_str().is_empty()) {
                    std::fs::create_dir_all(p)?;
                }
                std::fs::write(&op, &json_str)?;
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
            interpretation,
            evidence,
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
                interpretation,
                evidence,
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
        Commands::ApplyLook(args) => args.run()?,
        Commands::Optimize(args) => args.run()?,
        Commands::Reduce {
            glb,
            out,
            cull_buried,
            tolerance,
            triangles,
            bake,
        } => {
            use bluedraft_core::reduce::{adaptive, Adaptive, Retopology, Options};
            use std::io::Write;
            let src = std::fs::read(&glb).with_context(|| format!("reading {}", glb.display()))?;
            let profile = Adaptive {
                tolerance,
                retopology: triangles.map(Retopology::new),
                bake,
                ..Adaptive::default()
            };
            let (bytes, stats) = adaptive(
                &src,
                Options { cull_buried, tolerance },
                &profile,
            )?;
            if let Some(goal) = triangles {
                anyhow::ensure!(
                    stats.drawn_triangles <= goal,
                    "could only reach {} drawn triangles for a budget of {goal}. No output written",
                    stats.drawn_triangles
                );
            }
            let mut f = std::fs::File::create_new(&out)
                .with_context(|| format!("creating {}", out.display()))?;
            f.write_all(&bytes)?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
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
