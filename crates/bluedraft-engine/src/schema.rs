use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Coordinate convention:
/// Blueprint coordinates are right-handed Y-up (`X = right`, `Y = up`, `Z = front(+)/back(-)`),
/// matching glTF 2.0 and Three.js.
/// When emitting Sculta-Pipe scripts (which are Z-up), `bluedraft` converts automatically:
///   `sculta_x = bp_x`, `sculta_y = -bp_z`, `sculta_z = bp_y`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlueprintSpec {
    pub meta: MetaSpec,
    /// Optional native solid layout. Resolved again on every parameter trial.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<crate::layout::LayoutSpec>,
    #[serde(
        default = "EnvelopeSpec::omitted",
        skip_serializing_if = "EnvelopeSpec::is_omitted"
    )]
    pub envelope: EnvelopeSpec,
    #[serde(default)]
    pub vars: BTreeMap<String, VarInput>,
    #[serde(default)]
    pub ports: Vec<PortSpec>,
    #[serde(default)]
    pub parts: Vec<PartSpec>,
    #[serde(default)]
    pub joints: Vec<JointSpec>,
    /// Named choreographed mechanical sequences (`[[sequences]]`), exported into `blueprint.json`
    /// and baked as named glTF 2.0 animation clips (`seq_<id>`) by `bluedraft animate`.
    #[serde(default)]
    pub sequences: Vec<SequenceSpec>,
    #[serde(default)]
    pub constraints: Vec<ConstraintSpec>,
    #[serde(default)]
    pub material_rules: Vec<MaterialRuleOverride>,
    /// Named 2D silhouette contour curves (CCW `[x, y]` in blueprint units) traced from orthographic views.
    /// Automatically emitted into `solved_params.sculta` for organic `extrude2d` / `loft` sculpting.
    #[serde(default)]
    pub contours: BTreeMap<String, Vec<[f64; 2]>>,
    /// Declarative mechatronics simulation layer (`[sim]`): state variables, joint/tick rules,
    /// live dynamic displays (`CanvasTexture`), reactive LED indicators, and continuous audio cues.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sim: Option<SimSpec>,
    /// Optional declarative incremental build pipeline configuration (`[build]`) for `bluedraft build`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build: Option<BuildPipelineSpec>,
    /// Optional declarative look-dev & lighting configuration (`[lighting]`), passed verbatim into
    /// `blueprint.json` so Companion, Studio, and offline HTML viewers render identically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lighting: Option<LightingSpec>,
    /// Optional domain-agnostic 3D reference landmarks (`[[landmarks]]`) with optional symmetry mirroring (`mirror = "x"`).
    /// Used by living creatures, ergonomic grips, optics, and biomorphic assemblies so downstream sculptors,
    /// groomers, riggers, and multi-view cameras read solved coordinates from `blueprint.json` with zero hardcoding.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub landmarks: Vec<LandmarkSpec>,
    /// Optional domain-agnostic surface regions (`[[zones]]`) for coat/bare-skin exclusion, keratin, mucosa, or contour fringe rules.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub zones: Vec<ZoneSpec>,
    /// Optional declarative organic surface coat / plumage / scale / skin specification (`[coat]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coat: Option<CoatSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaSpec {
    pub name: String,
    #[serde(default = "default_category")]
    pub category: String,
    #[serde(default)]
    pub units: Units,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub budget: BudgetSpec,
    /// Optional project-relative path to a root `bluedraft.evidence.v1` ledger (e.g. `"evidence.json"`).
    /// Root blueprint only; missing or invalid bound evidence fails strict preflight/build.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

fn default_category() -> String {
    "product".to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Units {
    #[default]
    Mm,
    Cm,
    M,
}

impl Units {
    /// Multiply a value in blueprint units by this factor to get meters (glTF units).
    pub fn to_meters(self) -> f64 {
        match self {
            Units::Mm => 0.001,
            Units::Cm => 0.01,
            Units::M => 1.0,
        }
    }

    /// Multiply a value in blueprint units by this factor to get millimeters.
    pub fn to_mm(self) -> f64 {
        match self {
            Units::Mm => 1.0,
            Units::Cm => 10.0,
            Units::M => 1000.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Units::Mm => "mm",
            Units::Cm => "cm",
            Units::M => "m",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetSpec {
    #[serde(default = "default_max_tris")]
    pub max_tris: usize,
    #[serde(default = "default_max_draw_calls")]
    pub max_draw_calls: usize,
    #[serde(default = "default_max_materials")]
    pub max_materials: usize,
    #[serde(default = "default_max_vram_mb")]
    pub max_vram_mb: f64,
    #[serde(default = "default_max_td_ratio")]
    pub max_texel_density_ratio: f64,
    #[serde(default)]
    pub min_texel_density_px_per_unit: Option<f64>,
    /// Minimum physical texel density (px/mm) required on exterior decal-bearing hero faces (default: 7.0 large / 12.0 small controls; set 0.0 to disable).
    #[serde(default)]
    pub min_decal_px_per_mm: Option<f64>,
    /// Flag optical glass, emissive LEDs, or live `[[sim.displays]]` meshes mapped onto a shared textured atlas (default: true).
    #[serde(default)]
    pub check_optical_atlas_waste: Option<bool>,
}

fn default_max_tris() -> usize {
    120_000
}
fn default_max_draw_calls() -> usize {
    32
}
fn default_max_materials() -> usize {
    16
}
fn default_max_vram_mb() -> f64 {
    64.0
}
fn default_max_td_ratio() -> f64 {
    2.5
}

impl Default for BudgetSpec {
    fn default() -> Self {
        Self {
            max_tris: default_max_tris(),
            max_draw_calls: default_max_draw_calls(),
            max_materials: default_max_materials(),
            max_vram_mb: default_max_vram_mb(),
            max_texel_density_ratio: default_max_td_ratio(),
            min_texel_density_px_per_unit: None,
            min_decal_px_per_mm: None,
            check_optical_atlas_waste: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnvelopeSpec {
    /// Distinguish omitted dimensions from an explicit legacy-sized envelope.
    #[serde(skip)]
    pub implicit: bool,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default = "default_env_shape")]
    pub shape: String,
    #[serde(default = "default_zero_expr")]
    pub width: ExprOrNum,
    #[serde(default = "default_zero_expr")]
    pub height: ExprOrNum,
    #[serde(default = "default_zero_expr")]
    pub depth: ExprOrNum,
    #[serde(default = "default_zero_expr")]
    pub corner_radius: ExprOrNum,
    #[serde(default = "default_zero_expr")]
    pub wall_thickness: ExprOrNum,
    #[serde(default)]
    pub parting_y: Option<ExprOrNum>,
    #[serde(default = "default_origin")]
    pub origin: [ExprOrNum; 3],
    /// Optional loft cross-sections along Z: `[z, half_width, y_min, y_max]`.
    #[serde(default)]
    pub loft_stations: Vec<[f64; 4]>,
    /// Optional parent blueprint path when this blueprint was spawned as a Russian-doll child.
    #[serde(default)]
    pub parent_blueprint: Option<String>,
    /// Optional parent part ID whose allocated volume defines this child's outer envelope contract.
    #[serde(default)]
    pub parent_part_id: Option<String>,
}

fn default_env_shape() -> String {
    "rounded_box".to_string()
}
fn default_zero_expr() -> ExprOrNum {
    ExprOrNum::Num(0.0)
}
fn default_origin() -> [ExprOrNum; 3] {
    [
        ExprOrNum::Num(0.0),
        ExprOrNum::Num(0.0),
        ExprOrNum::Num(0.0),
    ]
}

impl EnvelopeSpec {
    fn omitted() -> Self {
        Self {
            implicit: true,
            ..Self::default()
        }
    }

    pub(crate) fn is_omitted(&self) -> bool {
        self.implicit && self == &Self::omitted()
    }
}

impl Default for EnvelopeSpec {
    fn default() -> Self {
        Self {
            implicit: false,
            source: None,
            shape: default_env_shape(),
            width: ExprOrNum::Num(64.0),
            height: ExprOrNum::Num(48.0),
            depth: ExprOrNum::Num(26.0),
            corner_radius: ExprOrNum::Num(8.0),
            wall_thickness: ExprOrNum::Num(1.6),
            parting_y: None,
            origin: default_origin(),
            loft_stations: Vec::new(),
            parent_blueprint: None,
            parent_part_id: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ExprOrNum {
    Num(f64),
    Expr(String),
}

impl ExprOrNum {
    pub fn as_expr_string(&self) -> String {
        match self {
            ExprOrNum::Num(v) => format!("{v}"),
            ExprOrNum::Expr(s) => s.clone(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Provenance {
    #[serde(alias = "measured", alias = "Measured")]
    Measured,
    #[default]
    #[serde(alias = "inferred", alias = "Inferred")]
    Inferred,
    #[serde(alias = "solved", alias = "Solved")]
    Solved,
    #[serde(alias = "standard", alias = "Standard")]
    Standard,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum VarInput {
    Number(f64),
    Expr(String),
    Detailed(VarDetail),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VarDetail {
    #[serde(default)]
    pub expr: Option<String>,
    #[serde(default)]
    pub initial: Option<f64>,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
    #[serde(default)]
    pub provenance: Provenance,
    #[serde(default)]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortSpec {
    pub id: String,
    #[serde(default = "default_port_kind")]
    pub kind: String,
    pub pos: [ExprOrNum; 3],
    #[serde(default = "default_normal")]
    pub normal: [f64; 3],
    #[serde(default = "default_port_size")]
    pub size: [ExprOrNum; 3],
    #[serde(default)]
    pub part_id: Option<String>,
    #[serde(default)]
    pub partner_port: Option<String>,
    #[serde(default = "default_port_tol")]
    pub tolerance: f64,
}

fn default_port_kind() -> String {
    "generic".to_string()
}
fn default_normal() -> [f64; 3] {
    [0.0, 0.0, 1.0]
}
fn default_port_size() -> [ExprOrNum; 3] {
    [
        ExprOrNum::Num(4.0),
        ExprOrNum::Num(4.0),
        ExprOrNum::Num(2.0),
    ]
}
fn default_port_tol() -> f64 {
    0.25
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PartRole {
    #[serde(alias = "shell", alias = "outer_shell")]
    ShellOuter,
    #[serde(alias = "lid")]
    ShellLid,
    #[default]
    Internal,
    Removable,
    /// Rendered contents, still included in geometry, mass and motion checks.
    NonManufactured,
    Fastener,
    #[serde(
        alias = "hardware",
        alias = "port",
        alias = "control",
        alias = "actuator",
        alias = "mechanism"
    )]
    PortHardware,
    #[serde(alias = "display", alias = "screen")]
    Optics,
    #[serde(alias = "frame", alias = "structural")]
    Structure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ShapeKind {
    #[default]
    Box,
    RoundedBox,
    Cylinder,
    Capsule,
    Sphere,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MaterialClass {
    #[default]
    #[serde(
        alias = "matte_plastic",
        alias = "plastic",
        alias = "wood",
        alias = "enamel"
    )]
    MattePolymer,
    #[serde(alias = "glossy_plastic")]
    GlossyPolymer,
    #[serde(alias = "anodized_aluminum", alias = "aluminum")]
    AnodizedMetal,
    #[serde(
        alias = "brushed_metal",
        alias = "stainless",
        alias = "steel",
        alias = "chrome"
    )]
    BrushedSteel,
    #[serde(alias = "rubber", alias = "silicone")]
    DarkRubber,
    #[serde(alias = "pcb", alias = "fr4")]
    PcbFr4,
    #[serde(alias = "battery")]
    BatteryCell,
    #[serde(alias = "brass", alias = "copper", alias = "gold")]
    CopperGold,
    #[serde(alias = "glass", alias = "clear_plastic")]
    GlassOptic,
    #[serde(alias = "emissive", alias = "led")]
    EmissiveLed,
    TeamPaint,
    #[serde(alias = "concrete", alias = "stone")]
    ConcreteStone,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DetailLevel {
    /// Reserved bounding/contour volume only (expandable on user request into a child blueprint).
    Proxy,
    /// Sculpted single-level solid/hollow geometry directly inside this blueprint.
    #[default]
    Shell,
    /// Delegated recursively to a child blueprint (`sub_blueprint`) with inherited envelope & ports.
    Expanded,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartSpec {
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub role: PartRole,
    #[serde(default = "default_layer")]
    pub layer: String,
    #[serde(default)]
    pub detail_level: DetailLevel,
    /// Relative path to child `*.bp.toml` when `detail_level = "expanded"`.
    #[serde(default)]
    pub sub_blueprint: Option<String>,
    /// Optional path to compiled child `.glb` for `bluedraft assemble`.
    #[serde(default)]
    pub sub_glb: Option<String>,
    /// Optional code-first ECAD board source (e.g. `"ecad/main_pcb.tsx"`) built via `bluedraft-ecad` and mounted into `assemble`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ecad_source: Option<String>,
    /// Optional parent port ID to mate child origin/port against.
    #[serde(default)]
    pub mount_port: Option<String>,
    /// Optional mirror axis (`"x"`, `"y"`, or `"z"`) when instancing a symmetric child blueprint.
    #[serde(default)]
    pub mirror_axis: Option<String>,
    #[serde(default)]
    pub standard: Option<String>,
    #[serde(default)]
    pub shape: ShapeKind,
    /// Center position of the part in blueprint units `[x, y, z]`.
    pub pos: [ExprOrNum; 3],
    /// Dimensions `[sx, sy, sz]` (optional if `standard` is set).
    #[serde(default)]
    pub size: Option<[ExprOrNum; 3]>,
    #[serde(default)]
    pub corner_radius: Option<ExprOrNum>,
    #[serde(default)]
    pub rot_deg: [f64; 3],
    #[serde(default)]
    pub material_class: Option<MaterialClass>,
    /// Optional hex color hint for preview / SVG (e.g. `"#b8b3a8"`).
    #[serde(default)]
    pub color: Option<String>,
    /// Material density in g/cm^3 (used for Center of Mass stability calculations).
    #[serde(default)]
    pub density_g_cm3: Option<f64>,
    /// Fill ratio (0..1) for hollow shells so CoM mass estimates stay physically realistic.
    #[serde(default)]
    pub fill_factor: Option<f64>,
    #[serde(default)]
    pub explode_vec: [f64; 3],
    #[serde(default)]
    pub parent: Option<String>,
    /// Glob patterns matching compiled `.glb` node/mesh names (defaults to `[id]`).
    #[serde(default)]
    pub mesh_patterns: Vec<String>,
    #[serde(default)]
    pub provenance: Provenance,
    /// Whether this part must be strictly inside the envelope cavity (default auto by role).
    #[serde(default)]
    pub inside_envelope: Option<bool>,
    /// Expected exterior minimum bevel radius (for craftsmanship audit).
    #[serde(default)]
    pub min_bevel: Option<f64>,
}

fn default_layer() -> String {
    "main".to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum JointKind {
    #[default]
    Hinge,
    Slide,
    PopPivot,
    Spin,
    Screw,
    Oscillate,
    Bayonet,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionProfile {
    PingPong,
    Momentary,
    Continuous,
    RatchetStep,
    Flyback,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JointDrivenLink {
    pub driver: String,
    #[serde(default = "default_one")]
    pub ratio: f64,
    /// `"gear"` | `"trigger_start"` | `"trigger_reset"` | `"step"`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_joint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate_min: Option<f64>,
}

fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceStepSpec {
    pub joint: String,
    #[serde(default)]
    pub start_s: f64,
    #[serde(default = "default_step_duration")]
    pub duration_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<f64>,
    /// `"smooth"` | `"linear"` | `"snap"` | `"spring"` | `"pulse"`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub easing: Option<String>,
}

fn default_step_duration() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceSpec {
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default = "default_seq_duration")]
    pub duration_s: f64,
    #[serde(default, rename = "loop", skip_serializing_if = "Option::is_none")]
    pub loop_play: Option<bool>,
    #[serde(default)]
    pub steps: Vec<SequenceStepSpec>,
}

fn default_seq_duration() -> f64 {
    4.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JointSpec {
    pub id: String,
    #[serde(default)]
    pub kind: JointKind,
    pub part_ids: Vec<String>,
    pub pivot: [ExprOrNum; 3],
    #[serde(default = "default_hinge_axis")]
    pub axis: [f64; 3],
    /// Range `[min, max]` in degrees (hinge/spin/pop_pivot/screw/oscillate/bayonet) or blueprint units (slide).
    pub range: [f64; 2],
    /// Optional default/resting value inside `range` (e.g. balanced dial setting `120.0` deg = `1/250s`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial: Option<f64>,
    /// Optional initial vertical/axial lift (for `pop_pivot` or `bayonet`).
    #[serde(default)]
    pub lift: Option<ExprOrNum>,
    /// Blueprint units of axial travel per 360° revolution (for `screw`, e.g. `5.5` mm/rev).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pitch_per_rev: Option<f64>,
    /// Harmonic oscillation frequency in Hz (for `oscillate`, e.g. `4.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freq_hz: Option<f64>,
    /// Angular increment per click/step in degrees (for `motion_profile = "ratchet_step"`, e.g. `36.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_deg: Option<f64>,
    /// Motion behavior profile (`ping_pong`, `momentary`, `continuous`, `ratchet_step`, `flyback`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motion_profile: Option<MotionProfile>,
    /// Optional parent joint ID for stacked multi-DOF assemblies (e.g. `wind_crown` inside `pull_crown_set`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_joint: Option<String>,
    /// Optional kinematic gear/step/trigger coupling from another joint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driven_by: Option<JointDrivenLink>,
    /// Optional list of part IDs checked for swept collision (defaults to all non-moving parts).
    #[serde(default)]
    pub obstacles: Vec<String>,
    #[serde(default = "default_joint_clearance")]
    pub min_clearance: f64,
    #[serde(default)]
    pub animation_clip: Option<String>,
    /// Animation duration in seconds.
    #[serde(default = "default_anim_duration")]
    pub duration_s: f64,
}

fn default_hinge_axis() -> [f64; 3] {
    [1.0, 0.0, 0.0]
}
fn default_joint_clearance() -> f64 {
    0.15
}
fn default_anim_duration() -> f64 {
    1.8
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ConstraintSpec {
    /// Part must remain inside the envelope (or optional `container` part) with `margin`.
    Inside {
        part: String,
        #[serde(default)]
        container: Option<String>,
        #[serde(default)]
        margin: Option<ExprOrNum>,
    },
    /// Minimum air gap between part `a` and part `b`.
    #[serde(alias = "no_overlap")]
    Clear {
        a: String,
        b: String,
        min_gap: ExprOrNum,
    },
    /// Part `a` must overlap / embed into `b` by `min_embed..=max_embed` (prevents floating & Z-fighting).
    Embed {
        a: String,
        b: String,
        min_embed: ExprOrNum,
        #[serde(default)]
        max_embed: Option<ExprOrNum>,
    },
    /// Swept kinematic check for a declared joint across its full range.
    SweepClear {
        joint: String,
        #[serde(default)]
        obstacles: Vec<String>,
        #[serde(default)]
        min_gap: Option<ExprOrNum>,
        /// Optional step count (default 36).
        #[serde(default)]
        steps: Option<usize>,
    },
    /// Part's lowest Y coordinate must sit on ground (`y = 0`) within tolerance.
    Grounded {
        part: String,
        #[serde(default = "default_ground_tol")]
        tolerance: f64,
    },
    /// Center of mass of the assembly must stay inside the footprint of `base_part`
    /// even when `joint` is moved across its full range.
    StableCom {
        base_part: String,
        #[serde(default)]
        joint: Option<String>,
        #[serde(default = "default_com_margin", alias = "inset_margin")]
        min_margin: f64,
    },
    /// Internal port `a` aligns with shell port `b` within tolerance.
    PortAlign {
        a: String,
        b: String,
        #[serde(default = "default_port_tol")]
        max_offset: f64,
    },
}

fn default_ground_tol() -> f64 {
    0.05
}
fn default_com_margin() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialRuleOverride {
    #[serde(alias = "name_glob", alias = "mesh_glob")]
    pub part_or_material: String,
    #[serde(default)]
    pub albedo_luma_min: Option<f64>,
    #[serde(default)]
    pub albedo_luma_max: Option<f64>,
    #[serde(default)]
    pub roughness_min: Option<f64>,
    #[serde(default)]
    pub roughness_max: Option<f64>,
    #[serde(default)]
    pub metallic_min: Option<f64>,
    #[serde(default)]
    pub metallic_max: Option<f64>,
    #[serde(default)]
    pub require_emissive: Option<bool>,
    #[serde(default)]
    pub team_paint_allowed: Option<bool>,
    /// Optional per-part/material minimum texel density in blueprint px/unit (enforced by `verify-tex`).
    #[serde(default)]
    pub min_texel_density: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SimValue {
    Bool(bool),
    Num(f64),
    Str(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SimVarKind {
    #[default]
    Number,
    Enum,
    Bool,
    Timer,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimVarSpec {
    pub id: String,
    #[serde(default)]
    pub kind: SimVarKind,
    pub initial: SimValue,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default)]
    pub wrap: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub values: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SimTrigger {
    #[default]
    JointPress,
    JointRelease,
    JointHold,
    JointValue,
    JointDelta,
    StateChange,
    Tick,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SimOp {
    #[default]
    Set,
    Add,
    Toggle,
    Cycle,
    MapTable,
    MapLinear,
    Integrate,
    Approach,
    Countdown,
    EvalExpr,
    DriveJoint,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimRuleSpec {
    pub trigger: SimTrigger,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_var: Option<String>,
    #[serde(default)]
    pub op: SimOp,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<SimValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expr: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_up: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_down: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub table: Vec<SimValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive_joint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimTouchAction {
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<SimValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimWidgetSpec {
    pub kind: String,
    pub rect: [f64; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bg_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub align: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visible_if: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blink_if: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_if: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_tap: Option<SimTouchAction>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, SimValue>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimDisplaySpec {
    pub id: String,
    pub target_part: String,
    pub size_mm: [f64; 2],
    #[serde(default = "default_display_res")]
    pub resolution: [u32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pos: Option<[f64; 3]>,
    #[serde(default = "default_normal")]
    pub normal: [f64; 3],
    #[serde(default = "default_up_vec")]
    pub up: [f64; 3],
    #[serde(default = "default_display_offset")]
    pub offset_mm: f64,
    #[serde(default = "default_corner_px")]
    pub corner_radius_px: f64,
    #[serde(default = "default_display_theme")]
    pub theme: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_var: Option<String>,
    #[serde(default = "default_emissive_intensity")]
    pub emissive_intensity: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bg_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fg_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accent_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixelated: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glass_finish: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub touch_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boot_logo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_var: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pages: Vec<String>,
    /// Optional project-relative ES module path (`firmware/*.mjs`) hosting custom interactive display firmware.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub firmware: Option<String>,
    /// Optional `[sim.vars]` scalar (0..1) scaling the firmware host's master audio output volume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_gain_var: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub widgets: Vec<SimWidgetSpec>,
}

fn default_display_res() -> [u32; 2] {
    [256, 128]
}
fn default_up_vec() -> [f64; 3] {
    [0.0, 1.0, 0.0]
}
fn default_display_offset() -> f64 {
    0.05
}
fn default_corner_px() -> f64 {
    6.0
}
fn default_display_theme() -> String {
    "oled_mono".to_string()
}
fn default_emissive_intensity() -> f64 {
    1.25
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimIndicatorSpec {
    pub id: String,
    pub target_part: String,
    pub color: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_expr: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub off_color: Option<String>,
    #[serde(default = "default_indicator_intensity")]
    pub intensity: f64,
    #[serde(default = "default_indicator_behavior")]
    pub behavior: String,
    #[serde(default = "default_indicator_hz")]
    pub hz: f64,
    pub active_if: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_var: Option<String>,
}

fn default_indicator_intensity() -> f64 {
    2.4
}
fn default_indicator_behavior() -> String {
    "solid".to_string()
}
fn default_indicator_hz() -> f64 {
    1.5
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimAudioSpec {
    pub trigger: SimTrigger,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    pub kind: String,
    #[serde(default = "default_audio_gain")]
    pub gain: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level_expr: Option<String>,
}

fn default_audio_gain() -> f64 {
    0.7
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimInputSpec {
    pub id: String,
    pub joint: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keys: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rest_value: Option<f64>,
    /// `"hold"` (default — depress/tilt while held, spring back on release), `"toggle"`, or `"step"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamepad_button: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gamepad_axis: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis_dir: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimVariantSpec {
    pub id: String,
    pub target_part: String,
    pub when: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissive: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissive_intensity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SimSpec {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vars: Vec<SimVarSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rules: Vec<SimRuleSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub displays: Vec<SimDisplaySpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub indicators: Vec<SimIndicatorSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audio: Vec<SimAudioSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<SimInputSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variants: Vec<SimVariantSpec>,
}

impl SimSpec {
    pub fn is_empty(&self) -> bool {
        self.vars.is_empty()
            && self.rules.is_empty()
            && self.displays.is_empty()
            && self.indicators.is_empty()
            && self.audio.is_empty()
            && self.inputs.is_empty()
            && self.variants.is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BuildPipelineSpec {
    /// Editable local geometry evaluated before mounting a part or applying motion.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub forms: Vec<crate::forms::Form>,
    /// Root `.sculta` source file relative to the `.bp.toml` directory (auto-discovered if omitted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_sculta: Option<String>,
    /// Ordered, blueprint-relative Sculta files containing reusable def expressions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub geometry_libraries: Vec<String>,
    /// Optional PBR baker config JSON or TOML (default: auto-discover `bake_config.json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bake_config: Option<String>,
    /// Optional baker executable or legacy .py override. Defaults to the native bluedraft-baker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baker_script: Option<String>,
    /// Optional decal generator Python script (default: auto-discover `make_*_decals.py`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decal_script: Option<String>,
    /// Optional post-bake optical material Python script (default: auto-discover `apply_*_optics.py`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_bake_script: Option<String>,
    /// Output prefix for `<stem>_raw.glb`, `<stem>_baked.glb`, `<stem>_animated.glb` (defaults to spec file stem).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_stem: Option<String>,
    /// Pass `--no-webp` to the baker (default: true, keeping PNG masters for Jolteon/KTX2/Companion).
    #[serde(default)]
    pub bake_no_webp: Option<bool>,
    /// Default DFM manufacturing process: `"fdm"` | `"sla"` | `"mold"` | `"cnc"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dfm_process: Option<String>,
    /// Emit `pcb_constraints.json` automatically when PCB parts exist (default: true).
    #[serde(default)]
    pub emit_ecad: Option<bool>,
    /// Optional headless ECAD runner executable or Node script (defaults to bluedraft-ecad on PATH).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ecad_runner: Option<String>,
    /// Fail build if ECAD DRC errors, unrouted nets, or shorts > 0 (default: true when `--strict` is set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ecad_strict: Option<bool>,
    /// Keep unknown build directives visible to preflight instead of silently dropping them.
    #[serde(flatten, default, skip_serializing_if = "BTreeMap::is_empty")]
    pub unsupported: BTreeMap<String, serde_json::Value>,
}

/// Declarative, domain-agnostic scene lighting & look-dev specification (`[lighting]`).
/// Any blueprint (architectural interior, furniture, vehicle, consumer product) can opt into
/// sunlit editorial lighting, procedural sun gobos, FrontSide daylight portals, warm bounce GI,
/// contact occlusion, subtle HDR bloom, and AgX/ACES/Neutral tone mapping.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LightingSpec {
    /// Named lighting preset: `"studio"` | `"editorial_sunlit"` | `"overcast_daylight"` | `"gallery_dramatic"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    /// Tone mapping operator: `"agx"` | `"aces"` | `"neutral"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tone_mapping: Option<String>,
    /// Renderer exposure multiplier (e.g. `1.06`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure: Option<f64>,
    /// Primary directional / gobo-projected sun key light (`[lighting.sun]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sun: Option<LightingSunSpec>,
    /// Sun-aligned procedural PMREM environment and indirect bounce fill (`[lighting.environment]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment: Option<LightingEnvironmentSpec>,
    /// Optional desktop post-processing (`[lighting.post]`): transparent-safe contact AO & high-threshold bloom.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post: Option<LightingPostSpec>,
    /// Optional FrontSide-only daylight opening portals (`[[lighting.portals]]`) in blueprint units.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub portals: Vec<LightingPortalSpec>,
    /// Optional 3D architectural blueprint drafting lines (`[lighting.drafting_lines]`) for cutaway scenes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafting_lines: Option<LightingDraftingSpec>,
}

impl LightingSpec {
    pub fn is_empty(&self) -> bool {
        self.preset.is_none()
            && self.tone_mapping.is_none()
            && self.exposure.is_none()
            && self.sun.is_none()
            && self.environment.is_none()
            && self.post.is_none()
            && self.portals.is_empty()
            && self.drafting_lines.is_none()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LightingDraftingSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f64>,
    /// Optional architectural door swing `[hinge_x, hinge_z, radius]` in blueprint units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub door_swing: Option<[f64; 3]>,
    /// Optional front-right floorplan chamfer `[dx, dz]` in blueprint units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chamfer_corner: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_extensions: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LightingSunSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Direction vector pointing FROM scene center TOWARD the sun (Y-up).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dir: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity: Option<f64>,
    /// Procedural sun gobo cookie: `"none"` | `"foliage_dapple"` | `"venetian_blinds"` | `"window_grid"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gobo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gobo_scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gobo_contrast: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gobo_softness: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow_bias: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow_normal_bias: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shadow_radius: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LightingEnvironmentSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub horizon_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub floor_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hemi_intensity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounce_intensity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rim_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rim_intensity: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LightingPostSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contact_ao: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ao_radius: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ao_intensity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bloom: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bloom_threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bloom_strength: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bloom_radius: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightingPortalSpec {
    pub id: String,
    /// Center position `[x, y, z]` in blueprint units.
    pub pos: [f64; 3],
    /// `[width, height]` in blueprint units.
    pub size: [f64; 2],
    /// Inward-facing normal vector (FrontSide rendered inward; invisible from behind).
    #[serde(default = "default_portal_normal")]
    pub normal: [f64; 3],
    /// Visual style: `"daylight_sky"` | `"warm_courtyard"` | `"softbox"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub horizon_color: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foliage_tint: Option<String>,
    /// Optional URL/path to a high-res backdrop image (WebP/PNG/JPG) rendered inside the opening.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub map: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity: Option<f64>,
}

fn default_portal_normal() -> [f64; 3] {
    [1.0, 0.0, 0.0]
}

/// Machine- and human-readable canonical schema cheat sheet for zero-retry blueprint authoring.
pub fn schema_reference_json() -> serde_json::Value {
    serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "layout": {
            "source": "[layout] palette, solids, optional resolution (256..4096)",
            "grammar": ":layer or name finish primitive dimensions [key=value ...]",
            "palette": "[polymer|rubber|metal|steel|brass|gloss:]RRGGBB",
            "primitives": ["box|plate|panel w,h,d","cx|cy|cz radius,length","rx|ry|rz outer,bore,length"],
            "options": ["r", "ref", "on", "x", "y", "z", "gap", "seat", "fit", "row", "pitch", "inset", "avoid"],
            "inspect": "bluedraft layout root.bp.toml [--sculta | --bake]"
        },
        "coordinates": {
            "bluedraft_and_gltf": "Right-handed Y-up (X=right, Y=up grounded 0..H, Z=front(+)/back(-))",
            "sculta_z_up": "sculta_x = bp_x, sculta_y = -bp_z, sculta_z = bp_y"
        },
        "enums": {
            "units": ["mm", "cm", "m"],
            "provenance": ["MEASURED", "INFERRED", "SOLVED", "STANDARD"],
            "detail_level": ["proxy", "shell", "expanded"],
            "part_role": ["shell_outer", "shell_lid", "internal", "removable", "non_manufactured", "fastener", "port_hardware", "optics", "structure"],
            "shape": ["box", "rounded_box", "cylinder", "capsule", "sphere"],
            "material_class": ["matte_polymer", "glossy_polymer", "anodized_metal", "brushed_steel", "dark_rubber", "pcb_fr4", "battery_cell", "copper_gold", "glass_optic", "emissive_led", "team_paint", "concrete_stone"],
            "joint_kind": ["hinge", "slide", "pop_pivot", "spin", "screw", "oscillate", "bayonet"],
            "motion_profile": ["ping_pong", "momentary", "continuous", "ratchet_step", "flyback"],
            "driven_mode": ["gear", "trigger_start", "trigger_reset", "step"],
            "sequence_easing": ["smooth", "linear", "snap", "spring", "pulse"],
            "constraint_kind": ["inside", "clear", "embed", "sweep_clear", "grounded", "stable_com", "port_align"],
            "lighting_preset": ["studio", "editorial_sunlit", "overcast_daylight", "gallery_dramatic"],
            "lighting_tone_mapping": ["agx", "aces", "neutral"],
            "lighting_gobo": ["none", "foliage_dapple", "venetian_blinds", "window_grid"],
            "lighting_portal_style": ["daylight_sky", "warm_courtyard", "softbox"],
            "coat_profile": ["short_fur", "long_fur", "feathers", "scales", "skin_pores"],
            "coat_card_style": ["fur_tuft", "feather_barb", "scale_edge"]
        },
        "constraint_fields": {
            "inside": ["part", "container?", "margin?"],
            "clear": ["a", "b", "min_gap"],
            "embed": ["a", "b", "min_embed", "max_embed?"],
            "sweep_clear": ["joint", "obstacles?", "min_gap?", "steps?"],
            "grounded": ["part", "tolerance?"],
            "stable_com": ["base_part", "joint?", "min_margin?"],
            "port_align": ["a", "b", "max_offset?"]
        },
        "material_rule_fields": [
            "part_or_material (glob matching part.id, mesh.name, or material.name)",
            "albedo_luma_min?", "albedo_luma_max?",
            "roughness_min?", "roughness_max?",
            "metallic_min?", "metallic_max?",
            "require_emissive?", "team_paint_allowed?", "min_texel_density?"
        ],
        "cli_quick_flags": {
            "trace": "bluedraft trace <img> --view front|side|back --units mm --width 240 --contour --out-profile trace.json --out-overlay ov.png",
            "plan": "bluedraft plan --profile trace_front.json [--profile ...] [--spec root.bp.toml] [--evidence evidence.json]",
            "evidence_binding": "[meta] evidence = 'evidence.json' (bluedraft.evidence.v1 on root blueprint)",
            "spawn_child": "bluedraft spawn-child root.bp.toml --part <id> --out sub/<id>.bp.toml --link-parent --emit-brief",
            "solve": "bluedraft solve root.bp.toml --recursive --strict [--out-sculta s.sculta --out-svg s.svg --out-ecad pcb_constraints.json]",
            "emit_ecad": "bluedraft emit-ecad root.bp.toml [--glb raw.glb] --out pcb_constraints.json",
            "assemble": "bluedraft assemble root.bp.toml --root-glb root.glb --out assembled.glb",
            "diff": "bluedraft diff <ref> <cand.glb> --view front|right|back [--part '*glob*'] --out diff.png",
            "verify_geo": "bluedraft verify-geo root.bp.toml assembled.glb --sweep-steps 36 --strict",
            "dfm": "bluedraft dfm root.bp.toml assembled.glb --process fdm|sla|mold|cnc [--heatmap] [--out dfm_report.json] [--strict]",
            "verify_tex": "bluedraft verify-tex root.bp.toml animated.glb --strict",
            "forms": "bluedraft forms part.bp.toml [--source original.glb] --out candidate.glb. [[build.forms]] target, kind (panel, sweep, hollow), params, rotation_deg?, translation?. Numeric strings reference solved vars.",
            "geometry": { "source": "[build].root_sculta", "libraries": "[build].geometry_libraries = ['shapes.sculta'] (one def per line)", "binding": "_width = 1 # @bluedraft W" },
            "preflight": "bluedraft build root.bp.toml --preflight --native-only --json",
            "build": "bluedraft build root.bp.toml [--native-only] [--force] [--skip-bake] [--dfm-process fdm|sla|mold|cnc] [--strict]",
            "animate": "bluedraft animate root.bp.toml baked.glb --out animated.glb",
            "sample": "bluedraft sample animated.glb --clip seq_open --frame 12 --fps 24 --out pose.glb",
            "preview": "bluedraft preview root.bp.toml baked.glb --out-dir preview --out-html viewer.html",
            "publish": "bluedraft publish root.bp.toml animated.glb --target game|threejs|godot|unreal|print|all --out-dir dist [--ktx2] [--meshopt]"
        }
    })
}

/// Domain-agnostic 3D anatomical / ergonomic reference landmark (`[[landmarks]]`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LandmarkSpec {
    pub id: String,
    #[serde(default = "default_landmark_kind")]
    pub kind: String,
    pub pos: [ExprOrNum; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<ExprOrNum>,
    /// Optional symmetry axis (`"x"`, `"y"`, `"z"`): solver automatically generates the mirrored partner landmark.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirror: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

fn default_landmark_kind() -> String {
    "anchor".to_string()
}

/// Domain-agnostic surface zone (`[[zones]]`) controlling coat density, exclusion, or surface material behavior.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZoneSpec {
    pub id: String,
    #[serde(default = "default_zone_kind")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub landmarks: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pos: Option<[ExprOrNum; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<[ExprOrNum; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<ExprOrNum>,
    /// Coat coverage multiplier (`0.0` = bare tissue/keratin, `1.0` = full fur/feathers/scales).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coat_mask: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub length_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lift_mm: Option<f64>,
}

fn default_zone_kind() -> String {
    "coat".to_string()
}

/// Declarative bio-surface coat configuration (`[coat]`): fur, feathers, scales, or micro-pore skin.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CoatSpec {
    /// Bio-surface profile: `"short_fur"` | `"long_fur"` | `"feathers"` | `"scales"` | `"skin_pores"`.
    #[serde(default = "default_coat_profile")]
    pub profile: String,
    /// Physical micro-tile repeat span in millimeters (default 16 mm -> 32 px/mm on a 512px tile).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_mm: Option<f64>,
    /// Tangent flow generator mode: `"skeleton_downstream"` | `"radial_crown"` | `"custom"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_strength: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_strength: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness_strength: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_primary: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_secondary: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iridescence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rim_backlight: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_count: Option<usize>,
    /// Card cell template: `"fur_tuft"` | `"feather_barb"` | `"scale_edge"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_style: Option<String>,
    /// Automatic K-means color swatch rows extracted from projected albedo (default 4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_palette_rows: Option<usize>,
}

fn default_coat_profile() -> String {
    "short_fur".to_string()
}

/// Concise TOML-first cheat sheet + minimal starter blueprint template.
pub fn schema_reference_text() -> String {
    format!(
        r#"# BlueDraft v{} — Canonical TOML Schema & CLI Quick-Reference

## Coordinate Convention
- BlueDraft / glTF / Three.js (Y-up): X=right, Y=up (grounded 0..H), Z=front(+)/back(-)
- Sculta (Z-up): sculta_x = bp_x, sculta_y = -bp_z, sculta_z = bp_y

## Exact Canonical Enums (aliases also accepted on parse)
- units          : mm | cm | m
- provenance     : MEASURED | INFERRED | SOLVED | STANDARD
- detail_level   : proxy | shell | expanded
- role           : shell_outer | shell_lid | internal | removable | non_manufactured | fastener | port_hardware | optics | structure
- shape          : box | rounded_box | cylinder | capsule | sphere
- material_class : matte_polymer | glossy_polymer | anodized_metal | brushed_steel | dark_rubber | pcb_fr4 | battery_cell | copper_gold | glass_optic | emissive_led | team_paint | concrete_stone
- joint.kind     : hinge | slide | pop_pivot | spin | screw | oscillate | bayonet
- motion_profile : ping_pong | momentary | continuous | ratchet_step | flyback
- driven_by.mode : gear | trigger_start | trigger_reset | step
- sequence.easing: smooth | linear | snap | spring | pulse
- constraint.kind: inside | clear | embed | sweep_clear | grounded | stable_com | port_align

## Canonical Part, Joint & Sequence Skeleton
[[parts]]
id = "body"
label = "Main Enclosure"
role = "shell_outer"
layer = "chassis"
shape = "rounded_box"
pos = [0.0, 20.0, 0.0]
size = [60.0, 40.0, 30.0]
material_class = "brushed_steel"
mesh_patterns = ["*body*"]

[[joints]]
id = "unscrew_cap"
kind = "screw"                  # optional: pitch_per_rev, freq_hz, step_deg, motion_profile, parent_joint, driven_by
part_ids = ["cap"]
pivot = [0.0, 20.0, -15.0]
axis = [0.0, 0.0, -1.0]
range = [0.0, 720.0]
pitch_per_rev = 5.5

[[sequences]]
id = "inspect_inside"
label = "Inspect Interior"
camera = "back"
duration_s = 4.0
loop = true
[[sequences.steps]]
joint = "unscrew_cap"
start_s = 0.2
duration_s = 1.4
easing = "smooth"

## Canonical Constraints & Material Rules
[[constraints]]
kind = "grounded"        # fields: part, tolerance?
part = "base_shell"

[[constraints]]
kind = "inside"          # fields: part, container?, margin?
part = "core_module"
margin = 3.0

[[constraints]]
kind = "clear"           # fields: a, b, min_gap
a = "module_a"
b = "module_b"
min_gap = 2.0

[[constraints]]
kind = "stable_com"      # fields: base_part, joint?, min_margin?
base_part = "base_shell"
min_margin = 5.0

[[material_rules]]
part_or_material = "*mesh_or_part_glob*"  # matches part.id, baked mesh.name, or material.name
roughness_min = 0.20
roughness_max = 0.60
metallic_min = 0.0
metallic_max = 0.10
albedo_luma_min = 0.05
albedo_luma_max = 0.90
require_emissive = false

## Native geometry in the blueprint
  [layout]
  palette = {{ shell="526778", trim="steel:b1bdcd" }}
  solids = '''
  :fixed
  base shell plate 100,16,50 on=ground r=5
  pins trim cy 3,4 on=base.top fit=x,4,6
  '''
  Use :layer and one id finish primitive dimensions [key=value ...] per line.
  box/plate/panel w,h,d or cx/cy/cz radius,length or rx/ry/rz outer,bore,length.
  on=id.face with gap or seat, ref=id, x/y/z offsets, r, row=axis,count,span, pitch=axis,count,step,
  fit=axis,count,margin, inset=margin, avoid=axis,gap,other[,other...].
  Use id.x/y/z and id.w/h/d as anchors, @layer in joint part_ids.
  bluedraft layout root.bp.toml [--sculta | --bake]

## CLI Quick Commands
  bluedraft trace front.jpg --view front --units mm --width 240 --contour --out-profile trace_front.json
  bluedraft plan --profile trace_front.json --spec root.bp.toml
  bluedraft spawn-child root.bp.toml --part <id> --out sub/<id>.bp.toml --link-parent --emit-brief
  bluedraft solve root.bp.toml --recursive --strict --out-sculta solved.sculta --out-svg blueprint.svg --out-ecad pcb_constraints.json
  bluedraft emit-ecad root.bp.toml --glb assembled.glb --out pcb_constraints.json
  bluedraft assemble root.bp.toml --root-glb root.glb --out assembled.glb
  bluedraft diff ref.jpg assembled.glb --view front --ref-width 240 --out diff_front.png
  bluedraft verify-geo root.bp.toml assembled.glb --sweep-steps 36 --strict
  bluedraft dfm root.bp.toml assembled.glb --process fdm|sla|mold|cnc --out dfm_report.json --strict
  bluedraft verify-tex root.bp.toml animated.glb --strict
  [[build.forms]] targets a local rigid mesh with the same name as its part id.
  kind = "panel", "sweep" or "hollow". Numeric params accept variable expressions.
  bluedraft forms part.bp.toml [--source original.glb] --out candidate.glb
  [build].geometry_libraries = ["shapes.sculta"] loads reusable Sculta def expressions.
  Bind a scalar in the main recipe with: _width = 1 # @bluedraft W
  bluedraft build root.bp.toml --preflight --native-only --json
  bluedraft build root.bp.toml --native-only --strict
  bluedraft animate root.bp.toml baked.glb --out animated.glb
  bluedraft sample animated.glb --list
  bluedraft sample animated.glb --clip seq_open --frame 12 --fps 24 --out pose.glb
  bluedraft preview root.bp.toml baked.glb --out-dir preview --out-html viewer.html
  bluedraft publish root.bp.toml animated.glb --target game|threejs|godot|unreal|print|all --out-dir dist [--ktx2] [--meshopt]
"#,
        env!("CARGO_PKG_VERSION")
    )
}
