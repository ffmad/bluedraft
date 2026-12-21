use anyhow::{Context, Result};
use bluedraft_core::animate::{
    export_posed_glb, inject_glb_animations, render_4state_preview_sheet,
};
use bluedraft_core::build::BuildOptions;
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
    blueprint_template, list_blueprint_templates, parse_blueprint_toml, schema_reference_compact,
    schema_reference_filtered, schema_reference_json, schema_reference_text, BlueprintSpec,
    DetailLevel, Units,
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
mod check;
mod creation;
mod environment;
mod init;
mod kit;
mod lint;
mod mate_report;
mod optimize;
mod probe_io;
mod character_motion;
mod motion;
mod studio_io;
mod refs;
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
        /// Optional BDV1 field or BDP1 section hypothesis. Never used with a real side view.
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
        /// Optional Brain pre-geometry Component-Relationship Plan JSON (verified against spatial/observations.json digest)
        #[arg(long)]
        brain_plan: Option<PathBuf>,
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
    /// Record one or more local decisions atomically against a specific review revision
    Decide {
        report: PathBuf,
        #[arg(long)]
        revision: String,
        #[arg(long)]
        claim: Option<String>,
        #[arg(long)]
        choice: Option<String>,
        /// Repeatable or comma-separated batch claims (`--set scale=relative_only --set condition=as_seen`)
        #[arg(long = "set", value_delimiter = ',')]
        sets: Vec<String>,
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
    /// Decode frame 0 (+ optional seed outline & checkpoint views) for Brain-First video perception
    VideoFirstFrame {
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Optional first-frame subject point as normalized x,y
        #[arg(long, value_name = "X,Y")]
        object_seed: Option<String>,
        /// Optional output path for the binary seed outline PNG
        #[arg(long)]
        outline: Option<PathBuf>,
        /// Emit up to 3 evenly spaced checkpoint PNGs beside --out
        #[arg(long, default_value_t = false)]
        checkpoints: bool,
        #[arg(long, default_value_t = 12.0)]
        fps: f64,
        #[arg(long, default_value_t = 480)]
        max_dim: u32,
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
        /// Optional Brain-refined frame-0 binary foreground mask PNG (`0`/`255`).
        #[arg(long, requires = "object")]
        object_mask: Option<PathBuf>,
        /// Compute and emit `object.subject_check` physical rigidity/parallax diagnostics.
        #[arg(long, requires = "object", default_value_t = false)]
        check_subject: bool,
        /// Run interactive `BDVIEW1` binary outline refinement pipe on later views.
        #[arg(long, requires = "object", default_value_t = false)]
        check_outlines: bool,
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
enum RefsCommand {
    /// Split a multi-view concept/turnaround sheet (2x2 quad, 1x3 ortho strip, or RxC grid) into tight padded square crops with cross-view ratio & multi-element analysis.
    Split {
        /// Input multi-panel concept/turnaround image (.png/.jpg/.webp)
        sheet: PathBuf,
        /// Output directory (e.g. refs/)
        #[arg(long)]
        out: PathBuf,
        /// Comma-separated view names in row-major order (default: auto -> 'hero,front,side,back' on near-square 2x2 sheets or 'front,side,back' on wide strips)
        #[arg(long)]
        views: Option<String>,
        /// Panel grid layout: auto | 2x2 | 1x3 | 2x3 | <R>x<C>
        #[arg(long, default_value = "auto")]
        grid: String,
        /// Foreground-vs-background RGB channel distance threshold
        #[arg(long, default_value_t = 18.0)]
        bg_tol: f32,
        /// Margin fraction on each side of the square output canvas (0.0..0.45)
        #[arg(long, default_value_t = 0.10)]
        pad: f32,
        /// Keep edge caption/label text bands instead of stripping outer-margin text
        #[arg(long, default_value_t = false)]
        no_strip_captions: bool,
        /// Comma-separated panel names (or '*') from which to crop disconnected sub-elements into <out>/elements/<panel>_elem<N>.jpg
        #[arg(long)]
        extract_elements: Option<String>,
        /// Optional real-world width anchor (blueprint units, e.g. mm) for estimating sub-element & W/H/D dimensions
        #[arg(long)]
        width: Option<f64>,
        /// Optional real-world height anchor (blueprint units, e.g. mm)
        #[arg(long)]
        height: Option<f64>,
        /// Auto-swap likely-swapped hero <-> front quadrants based on silhouette symmetry/axis-alignment
        #[arg(long, default_value_t = false)]
        auto_order: bool,
        /// Print structured JSON report to stdout
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum Commands {
    /// Split and prepare orthographic reference sheets for trace and silhouette diff.
    Refs {
        #[command(subcommand)]
        action: RefsCommand,
    },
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
        /// Emit the ultra-dense 1-page authoring cheat sheet (TOML + [build] + bake_config + review/production + kit + check).
        #[arg(long)]
        compact: bool,
        /// List available top-level schema sections & template IDs (minimal token index).
        #[arg(long)]
        list: bool,
        /// Comma-separated dot-paths to project (e.g. `enums.joint_kind,constraint_fields.grounded`).
        #[arg(long, value_delimiter = ',')]
        fields: Vec<String>,
        /// Case-insensitive substring search across schema fields, enums, flags, and templates.
        #[arg(long)]
        search: Option<String>,
    },
    /// Emit a solver-verified starter `.bp.toml` blueprint template (`enclosure`, `hinged_case`, `instrument`, `furniture`, `architecture`).
    Template {
        /// Template archetype ID (omit or pass `--list` to list all archetypes).
        archetype: Option<String>,
        /// List available template archetypes and their included features.
        #[arg(long)]
        list: bool,
        /// Strip explanatory comments for ultra-compact token-minimal starter TOML.
        #[arg(long)]
        minimal: bool,
        /// Emit JSON output (useful with `--list` or agent wrappers).
        #[arg(long)]
        json: bool,
        /// Optional path to write the starter `.bp.toml` file directly.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Bootstrap a new BlueDraft project workspace (dirs, bluedraft.meta.json, kit.sculta, Stage 1 live telemetry, and optional auto-traced starter files from refs/).
    Init {
        dir: PathBuf,
        /// Project display title (defaults to folder name).
        #[arg(long)]
        name: Option<String>,
        /// Asset category (product | vehicle | building | prop | furniture | plant).
        #[arg(long, default_value = "product")]
        category: String,
        /// Companion taxonomy path (e.g. products/audio or vehicles/chassis).
        #[arg(long)]
        taxonomy: Option<String>,
        /// Companion workspace folder (defaults to parent folder name or "live").
        #[arg(long)]
        workspace: Option<String>,
        /// Units (mm | cm | m).
        #[arg(long, default_value = "mm")]
        units: String,
        /// Known outer width anchor for auto-tracing refs/ or --from-sheet.
        #[arg(long)]
        width: Option<f64>,
        /// Known outer height anchor for --from-sheet.
        #[arg(long)]
        height: Option<f64>,
        /// Starter blueprint filename.
        #[arg(long, default_value = "root.bp.toml")]
        spec: String,
        /// Scaffold starter .bp.toml, bake_config.json, review.json & production.json (also auto-enabled when refs/ has images).
        #[arg(long)]
        from_refs: bool,
        /// Ingest a single multi-panel concept sheet (2x2 quad or 2x3/1x3 turnaround): splits into refs/, writes sheet_manifest.json, detects mirror pairs, and scaffolds starter blueprint.
        #[arg(long)]
        from_sheet: Option<PathBuf>,
        /// Panel grid layout for --from-sheet (auto | 2x2 | 1x3 | 2x3 | RxC).
        #[arg(long, default_value = "auto")]
        grid: String,
        /// Comma-separated view names for --from-sheet (default: auto).
        #[arg(long)]
        views: Option<String>,
        /// Panel name(s) or '*' to extract sub-elements from when using --from-sheet.
        #[arg(long)]
        extract_elements: Option<String>,
        /// Auto-swap likely-swapped hero <-> front panels when using --from-sheet.
        #[arg(long, default_value_t = false)]
        auto_order: bool,
        /// Overwrite existing files.
        #[arg(long)]
        force: bool,
        /// Skip Stage 1 Companion live_stage.json heartbeat.
        #[arg(long)]
        no_stage: bool,
        /// Output JSON summary.
        #[arg(long)]
        json: bool,
    },
    /// Single-call build + verify-geo/dfm/mech/tex + parallel auto-discovered ortho diffs + optional composite contact sheet.
    #[command(visible_alias = "check-all")]
    Check {
        spec: PathBuf,
        /// Skip PBR baking (fast raw-geometry + silhouette-diff + clay 4-view loop).
        #[arg(long)]
        skip_bake: bool,
        /// Skip DFM check.
        #[arg(long)]
        skip_dfm: bool,
        /// Force rebuild of all stages ignoring cache.
        #[arg(long)]
        force: bool,
        /// Fail with non-zero exit if any P0, P1, or silhouette diff fails.
        #[arg(long)]
        strict: bool,
        /// Also fail on DFM P1 warnings.
        #[arg(long)]
        strict_dfm: bool,
        /// Number of swept kinematic steps per joint for verify-geo.
        #[arg(long, default_value_t = 36)]
        sweep_steps: usize,
        /// Minimum silhouette IoU for auto-discovered ortho diffs.
        #[arg(long, default_value_t = 0.85)]
        iou_min: f64,
        /// Optional path for one composite diagnostic PNG (Jolteon 4-view + all Red/Blue silhouette diffs).
        #[arg(long)]
        sheet: Option<PathBuf>,
        /// Skip auto-discovered refs/ ortho silhouette diffs.
        #[arg(long)]
        no_diffs: bool,
        /// Skip Jolteon 4-view render panel in --sheet.
        #[arg(long)]
        no_render: bool,
        /// Skip automatic Companion live_stage.json heartbeats/checkpoints.
        #[arg(long)]
        no_stage: bool,
        /// Auto-sync literal numeric proxy `size = [x, y, z]` fields in .bp.toml on blueprint_drift P1s and re-verify in the same call.
        #[arg(long)]
        sync_proxies: bool,
        /// Chain `bluedraft-companion produce --incremental` automatically after a green check.
        #[arg(long)]
        produce: bool,
        /// Optional production.json plan path when `--produce` is set (auto-detects production.json if present).
        #[arg(long)]
        plan: Option<PathBuf>,
        /// Raster resolution for ortho silhouette diffs.
        #[arg(long, default_value_t = 512)]
        diff_size: u32,
        /// Print full JSON report to stdout.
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
    /// Inspect a binary FBX or convert to a new GLB. Prints a JSON loss report.
    /// Omit the input path to read raw bytes on stdin.
    ImportFbx {
        input: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Solve the sketches in one blueprint. Use --out for an audited STEP file.
    Sketch {
        input: Option<PathBuf>,
        #[arg(long)]
        id: Option<String>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        with_step: bool,
    },
    /// Read one motion JSON request on stdin. Use {"op":"capabilities"} to list operations.
    /// Use export_human_glb with a performance containing body and beats to create a new rigged actor.
    /// With no --out it only checks the result and reports the GLB digest.
    Motion {
        #[arg(long)]
        model: Option<PathBuf>,
        /// Write the checked model or character to a new file. Existing files are preserved.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Compare two registered static GLBs or triangulated OBJs. Output JSON to stdout.
    SourceProbe {
        reference: PathBuf,
        candidate: PathBuf,
        /// JSON with explicit views and scale_mode. Metric OBJ also needs input_units.
        #[arg(long)]
        options: PathBuf,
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
    /// Solve a *.bp.toml blueprint (or full Russian-doll tree with --recursive), check constraints and predict static mates. Use verify-geo for measured fit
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
    /// Geometric overlap candidates, JSON views from stdin. Does not infer identity.
    ReferenceLinks,
    /// Inspect scalar locks or preview exact source changes, without writing files
    ReferenceControls {
        spec: PathBuf,
        #[arg(long)] expected_source: Option<String>,
        /// JSON object of scalar replacements in authored units
        #[arg(long)] values: Option<String>,
    },
    /// Zero-LLM closed-loop parametric variable auto-fitter against 1+ reference views (`--ref front=ref.png`) and/or physical tip-over balance (`--balance`)
    FitVars {
        spec: PathBuf,
        #[arg(long)] expected_source: Option<String>,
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
    /// Strict geometry, connectivity, Z-fighting, motion, craftsmanship, drift and typed mate checks on a GLB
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
        /// Auto-sync literal numeric sub-part size=[x,y,z] bounds in .bp.toml from compiled geometry before verify-geo
        #[arg(long, default_value_t = false)]
        sync_bounds: bool,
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
    /// Sample a rigid, skinned, or morph-target animation clip as static GLB frames.
    Sample(sample::Args),
    /// Emit a versioned `bluedraft.scene_sample.v1` evaluated scene contract across rational frames.
    SceneSample(sample::SceneSampleArgs),
    /// Compare two `bluedraft.scene_sample.v1` contracts (cross-host WebGPU vs Metal 3 / Rust parity).
    SceneCompare(sample::SceneCompareArgs),
    /// Multi-frame 3D clipping, oriented containment, UV quality, and topology-bound baseline regression lint.
    Lint(lint::Args),
    /// Derive editable movement groups and support relationships from a solved blueprint.
    Mechanics {
        /// Path to blueprint.json. The project itself is never modified.
        blueprint: PathBuf,
    },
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
        parse_blueprint_toml(&raw).with_context(|| format!("parsing blueprint spec {:?}", path))
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Refs { action } => match action {
            RefsCommand::Split {
                sheet,
                out,
                views,
                grid,
                bg_tol,
                pad,
                no_strip_captions,
                extract_elements,
                width,
                height,
                auto_order,
                json,
            } => {
                let rep = refs::split_turnaround_sheet_with_options(&refs::SplitOptions {
                    sheet,
                    out_dir: out,
                    views,
                    grid,
                    bg_tol,
                    pad,
                    strip_captions: !no_strip_captions,
                    extract_elements,
                    width_anchor: width,
                    height_anchor: height,
                    auto_order,
                    write_manifest: true,
                })?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                } else {
                    println!(
                        "Split {} ({}x{}, grid={}x{}, mode={}) into {} view(s):",
                        rep.sheet.display(),
                        rep.source_size[0],
                        rep.source_size[1],
                        rep.grid[0],
                        rep.grid[1],
                        rep.split_mode,
                        rep.views.len()
                    );
                    for v in &rep.views {
                        println!(
                            "  - {} [r{},c{}] -> {} ({}x{}, bbox={:?}, elements={})",
                            v.name,
                            v.row,
                            v.col,
                            v.path.display(),
                            v.out_size[0],
                            v.out_size[1],
                            v.fg_bbox,
                            v.element_count
                        );
                    }
                    if let Some(dw) = rep.ortho_metrics.inferred_d_over_w {
                        println!(
                            "  Ortho ratios: W/H={:?}, D/H={:?}, D/W={:.3}, height_drift_side={:?}%",
                            rep.ortho_metrics.front_w_over_h,
                            rep.ortho_metrics.side_d_over_h,
                            dw,
                            rep.ortho_metrics.front_side_height_drift_pct
                        );
                    }
                    for w in &rep.warnings {
                        println!("  [warn] {w}");
                    }
                }
            }
        },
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
        Commands::Schema {
            json,
            compact,
            list,
            fields,
            search,
        } => {
            if list || !fields.is_empty() || search.is_some() {
                let filtered = schema_reference_filtered(&fields, search.as_deref(), list);
                println!("{}", serde_json::to_string_pretty(&filtered)?);
            } else if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&schema_reference_json())?
                );
            } else if compact {
                print!("{}", schema_reference_compact());
            } else {
                print!("{}", schema_reference_text());
            }
        }
        Commands::Template {
            archetype,
            list,
            minimal,
            json,
            out,
        } => {
            if list || archetype.is_none() {
                let templates = list_blueprint_templates();
                if json {
                    println!("{}", serde_json::to_string_pretty(&templates)?);
                } else {
                    for t in templates {
                        println!(
                            "{:<14} ({}, {}) — {} [{}]",
                            t.id,
                            t.category,
                            t.units,
                            t.description,
                            t.features.join(", ")
                        );
                    }
                }
            } else {
                let id = archetype.as_deref().unwrap_or("");
                let content = blueprint_template(id, minimal)?;
                if let Some(ref p) = out {
                    if let Some(parent) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                        std::fs::create_dir_all(parent)?;
                    }
                    std::fs::write(p, &content)?;
                }
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "archetype": id,
                            "minimal": minimal,
                            "out": out.as_ref().map(|p| p.display().to_string()),
                            "toml": content,
                        }))?
                    );
                } else {
                    print!("{content}");
                }
            }
        }
        Commands::Init {
            dir,
            name,
            category,
            taxonomy,
            workspace,
            units,
            width,
            height,
            spec,
            from_refs,
            from_sheet,
            grid,
            views,
            extract_elements,
            auto_order,
            force,
            no_stage,
            json,
        } => {
            let u = parse_units(&units)?;
            let report = init::run_init(&init::InitOptions {
                dir,
                name,
                category,
                taxonomy,
                workspace,
                units: u,
                width,
                height,
                spec_name: spec,
                from_refs,
                from_sheet,
                grid,
                views,
                extract_elements,
                auto_order,
                force,
                no_stage,
            })?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "BlueDraft Init PASS ({}) -> {} | created={} skipped={} stage={}",
                    report.name,
                    report.dir,
                    report.created.len(),
                    report.skipped.len(),
                    report.live_stage_emitted
                );
                if let Some(ref tr) = report.traced {
                    println!(
                        "  Traced: {:.1}x{:.1}x{:.1} ({} refs)",
                        tr.width,
                        tr.height,
                        tr.depth,
                        tr.refs_found.len()
                    );
                }
            }
        }
        Commands::Check {
            spec,
            skip_bake,
            skip_dfm,
            force,
            strict,
            strict_dfm,
            sweep_steps,
            iou_min,
            sheet,
            no_diffs,
            no_render,
            no_stage,
            sync_proxies,
            produce,
            plan,
            diff_size,
            json,
        } => {
            let report = check::run_check(
                &spec,
                &check::CheckOptions {
                    skip_bake,
                    skip_dfm,
                    force,
                    strict,
                    strict_dfm,
                    sweep_steps,
                    iou_min,
                    sheet,
                    no_diffs,
                    no_render,
                    no_stage,
                    sync_proxies,
                    produce,
                    plan,
                    diff_size,
                },
            )?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "BlueDraft Check [{}] — {} ({} ms)",
                    report.spec,
                    if report.passed { "PASS" } else { "FAIL" },
                    report.elapsed_ms
                );
                if let Some(ref m) = report.model {
                    println!("  model : {m}");
                }
                if let Some(ref g) = report.geo {
                    println!(
                        "  geo   : {} (watertight {}, {} tris, zfight={:.3}, P0={}, P1={})",
                        if g.passed { "PASS" } else { "FAIL" },
                        g.watertight,
                        g.total_tris,
                        g.zfight_area,
                        g.p0,
                        g.p1
                    );
                }
                if let Some(ref t) = report.tex {
                    println!(
                        "  tex   : {} (VRAM={:.1}MB, ratio={:.2}x, P0={}, P1={})",
                        if t.passed { "PASS" } else { "FAIL" },
                        t.vram_mb,
                        t.td_ratio.unwrap_or(1.0),
                        t.p0,
                        t.p1
                    );
                }
                for d in &report.diffs {
                    println!(
                        "  diff  : {:<5} {} IoU={:.4} F1={:.3} chamfer={:.2}px",
                        d.view,
                        if d.passed { "PASS" } else { "FAIL" },
                        d.iou,
                        d.edge_f1_4px,
                        d.chamfer_px
                    );
                }
                if let Some(ref s) = report.sheet {
                    println!("  sheet : {s}");
                }
                if !report.next_fixes.is_empty() {
                    println!("  next_fixes:");
                    for f in &report.next_fixes {
                        println!("    - {f}");
                    }
                }
            }
            if strict && !report.passed {
                std::process::exit(3);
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
        Commands::ImportFbx { input, out } => studio_io::intake(input, out)?,
        Commands::Sketch { input, id, out, with_step } => studio_io::sketch(input,id,out,with_step)?,
        Commands::Motion { model, out } => motion::run(model, out)?,
        Commands::SourceProbe {reference, candidate, options} => {
            let options = serde_json::from_slice(&probe_io::read_file(&options, 128 * 1024)?)?;
            let result = probe_io::run(&reference, &candidate, options)?;
            println!("{}", serde_json::to_string(&result)?);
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
                    brain_plan,
                } => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&bluedraft_core::spatial::emit_with_brain_plan(
                            &report,
                            &out,
                            surface_source.as_deref(),
                            openable_doors,
                            brain_plan.as_deref(),
                        )?)?
                    );
                    return Ok(());
                }
                SpatialCommand::VideoFirstFrame {
                    input,
                    out,
                    object_seed,
                    outline,
                    checkpoints,
                    fps,
                    max_dim,
                } => {
                    let seed = object_seed
                        .map(|s| -> anyhow::Result<[f32; 2]> {
                            let (x, y) = s.split_once(',').ok_or_else(|| {
                                anyhow::anyhow!("expected normalized x,y for --object-seed")
                            })?;
                            Ok([x.trim().parse()?, y.trim().parse()?])
                        })
                        .transpose()?;
                    let rep = bluedraft_core::spatial::video::video_first_frame(
                        &input,
                        &out,
                        seed,
                        outline.as_deref(),
                        checkpoints,
                        fps,
                        max_dim,
                        bluedraft_core::project::sha256_hex,
                    )?;
                    println!("{}", serde_json::to_string_pretty(&rep)?);
                    return Ok(());
                }
                SpatialCommand::ReconstructVideo {
                    object,
                    object_seed,
                    object_mask,
                    check_subject,
                    check_outlines,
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
                        let initial_mask = object_mask
                            .as_ref()
                            .map(|p| -> anyhow::Result<image::GrayImage> {
                                Ok(image::open(p)
                                    .with_context(|| format!("opening --object-mask {}", p.display()))?
                                    .into_luma8())
                            })
                            .transpose()?;
                        let report = bluedraft_core::spatial::video::reconstruct_object_video_with_options(
                            &input,
                            &out,
                            &opts,
                            bluedraft_core::spatial::video::ObjectVideoOptions {
                                seed,
                                initial_mask,
                                estimate_focal: fov_deg.is_none(),
                                check_subject,
                                check_outlines,
                            },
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
                    let spec = parse_blueprint_toml(&std::fs::read_to_string(&spec)?)?;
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
                    sets,
                    width_mm,
                } => {
                    let mut pairs: Vec<(String, Decision)> = Vec::new();
                    if let (Some(cl), Some(ch)) = (claim, choice) {
                        let parsed = serde_json::from_value(serde_json::Value::String(ch))?;
                        pairs.push((cl, Decision { choice: parsed, width_mm }));
                    }
                    for entry in sets {
                        let (cl, ch) = entry
                            .split_once('=')
                            .with_context(|| format!("expected --set CLAIM=CHOICE, got {entry:?}"))?;
                        let cl = cl.trim();
                        let ch = ch.trim();
                        let parsed = serde_json::from_value(serde_json::Value::String(ch.to_string()))?;
                        let w = if cl == "scale" { width_mm } else { None };
                        pairs.push((cl.to_string(), Decision { choice: parsed, width_mm: w }));
                    }
                    anyhow::ensure!(
                        !pairs.is_empty(),
                        "pass either --claim <CLAIM> --choice <CHOICE> or one/more --set CLAIM=CHOICE"
                    );
                    let refs: Vec<(&str, Decision)> = pairs
                        .iter()
                        .map(|(k, v)| (k.as_str(), v.clone()))
                        .collect();
                    bluedraft_core::spatial::update_batch(&report, &revision, &refs)?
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
                let (summary, passed) = mate_report::recursive(&rec, &tree)?;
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
                        let mut nested = serde_json::to_value(&rec)?;
                        if !tree.mates.is_empty() {
                            nested["all_passed"] = serde_json::Value::Bool(passed);
                        }
                        obj.insert("recursive_summary".to_string(), nested);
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
                    std::fs::write(&or, &summary)?;
                }
                println!("{summary}");
                if strict && !passed {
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
            let source = std::fs::read_to_string(&spec)?;
            let bp = load_spec(&spec)?;
            let mut map = BTreeMap::new();
            for kv in overrides {
                let (k, v) = kv
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("override {kv:?} must be key=value"))?;
                map.insert(k.trim().to_string(), v.trim().parse::<f64>()?);
            }
            let (report, _) = try_var_overrides(&bp, &map)?;
            if commit {
                bluedraft_core::reference_controls::commit(&spec,&source,&map)?;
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
        Commands::ReferenceLinks => {
            use std::io::Read;
            let input:serde_json::Value=serde_json::from_reader(std::io::stdin().lock().take(262144))?;
            println!("{}",bluedraft_core::reference_controls::links(&input)?);
        }
        Commands::ReferenceControls {spec,expected_source,values}=>{
            let values=serde_json::from_str(values.as_deref().unwrap_or("{}"))?;
            println!("{}",bluedraft_core::reference_controls::plan(&spec,expected_source.as_deref(),&values)?);
        }
        Commands::FitVars {
            spec,expected_source,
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
                expected_source,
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
            let passed = if solved.mates.is_empty() {
                println!("{}", serde_json::to_string_pretty(&report)?);
                report.passed
            } else {
                let out = mate_report::geometry(&solved, &report)?;
                println!("{}", serde_json::to_string_pretty(&out)?);
                out["passed"] == true
            };
            if strict && !passed {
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
            sync_bounds,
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
                sync_bounds,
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
            let work_dir = std::fs::canonicalize(&spec)
                .unwrap_or_else(|_| spec.clone())
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            let live_stage = !dry_run && check::should_emit_live_stage_dir(&work_dir, false);
            let run_id = if live_stage {
                check::existing_run_id(&work_dir)
            } else {
                None
            };
            if live_stage {
                let (st, ph, msg) = (2, "blueprint", "Solving assembly constraints");
                check::emit_live_stage(&work_dir, st, ph, "running", msg, run_id.as_deref(), None, None, None);
            }
            let run_id = run_id.or_else(|| live_stage.then(|| check::existing_run_id(&work_dir)).flatten());
            let report = match creation::build(&spec, &opts, &work_dir, run_id.as_deref()) {
                Ok(rep) => {
                    if live_stage {
                        let cp = rep.final_glb.as_ref().map(|rel| work_dir.join(rel));
                        let (st, ph, role, msg) = if skip_bake {
                            (
                                3,
                                "geometry",
                                "geometry",
                                format!("bluedraft build PASS ({} ms)", rep.total_duration_ms),
                            )
                        } else {
                            (
                                5,
                                "verify",
                                "verify",
                                format!("bluedraft build PASS ({} ms)", rep.total_duration_ms),
                            )
                        };
                        check::emit_live_stage(
                            &work_dir,
                            st,
                            ph,
                            "done",
                            &msg,
                            run_id.as_deref(),
                            Some(rep.blueprint_name.as_str()),
                            cp.as_deref(),
                            Some(role),
                        );
                    }
                    rep
                }
                Err(err) => {
                    if live_stage {
                        let first: String = format!("{err:#}")
                            .lines()
                            .next()
                            .unwrap_or("bluedraft build failed")
                            .chars()
                            .take(220)
                            .collect();
                        let (st, ph) = if skip_bake {
                            (3, "geometry")
                        } else {
                            (4, "look_motion")
                        };
                        check::emit_live_stage(
                            &work_dir,
                            st,
                            ph,
                            "error",
                            &first,
                            run_id.as_deref(),
                            None,
                            None,
                            None,
                        );
                    }
                    return Err(err);
                }
            };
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
        Commands::SceneSample(args) => args.run()?,
        Commands::SceneCompare(args) => args.run()?,
        Commands::Lint(args) => args.run()?,
        Commands::Mechanics { blueprint } => {
            let input = std::fs::read(blueprint)?;
            let graph = bluedraft_mechanics::infer(&input).map_err(anyhow::Error::msg)?;
            println!("{}", serde_json::to_string_pretty(&graph)?);
        }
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
