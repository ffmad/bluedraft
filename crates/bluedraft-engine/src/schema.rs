use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Coordinate convention:
/// Blueprint coordinates are right-handed Y-up (`X = right`, `Y = up`, `Z = front(+)/back(-)`),
/// matching glTF 2.0 and Three.js.
/// When emitting Sculta-Pipe scripts (which are Z-up), `bluedraft` converts automatically:
///   `sculta_x = bp_x`, `sculta_y = -bp_z`, `sculta_z = bp_y`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlueprintSpec {
    /// Independent objects, contacts and attachment rules for interactive placement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mechanics: Option<serde_json::Value>,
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
    /// Optional declarative 2D parametric constraint sketches (`[[sketches]]`) solved by
    /// Levenberg-Marquardt nonlinear least squares, feeding `contours`, `plan_missing` DoF diagnostics,
    /// and upstream analytic STEP B-Rep export.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sketches: Vec<crate::sketch::SketchSpec>,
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

    pub fn as_num(&self) -> Option<f64> {
        match self {
            ExprOrNum::Num(v) => Some(*v),
            ExprOrNum::Expr(s) => s.trim().parse::<f64>().ok(),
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
    #[serde(default, alias = "t_start")]
    pub start_s: f64,
    #[serde(default = "default_step_duration")]
    pub duration_s: f64,
    #[serde(default, alias = "t_end", skip_serializing_if = "Option::is_none")]
    pub end_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<ExprOrNum>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<ExprOrNum>,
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
    /// Range `[min, max]` in degrees (hinge/spin/pop_pivot/screw/oscillate/bayonet) or blueprint units (slide). Accepts numbers or `[vars]` expressions.
    pub range: [ExprOrNum; 2],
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClearanceBasis {
    Radial,
    Diametral,
}

impl ClearanceBasis {
    pub fn label(self) -> &'static str {
        match self {
            ClearanceBasis::Radial => "radial",
            ClearanceBasis::Diametral => "diametral",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitClass {
    Clearance,
    Location,
    Press,
}

impl FitClass {
    pub fn label(self) -> &'static str {
        match self {
            FitClass::Clearance => "clearance",
            FitClass::Location => "location",
            FitClass::Press => "press",
        }
    }
}

fn default_zero_tol_pair() -> [ExprOrNum; 2] {
    [ExprOrNum::Num(0.0), ExprOrNum::Num(0.0)]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PegSocketMateSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub peg: String,
    pub socket: String,
    pub nominal: ExprOrNum,
    pub clearance_basis: ClearanceBasis,
    pub fit_class: FitClass,
    pub min_clearance: ExprOrNum,
    pub max_clearance: ExprOrNum,
    pub peg_diameter: ExprOrNum,
    pub socket_diameter: ExprOrNum,
    #[serde(default = "default_zero_tol_pair")]
    pub peg_tolerance: [ExprOrNum; 2],
    #[serde(default = "default_zero_tol_pair")]
    pub socket_tolerance: [ExprOrNum; 2],
    pub insertion_axis: [f64; 3],
    pub insertion_depth: ExprOrNum,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approach_distance: Option<ExprOrNum>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_axis_offset: Option<ExprOrNum>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_angle_deg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peg_port: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub socket_port: Option<String>,
    #[serde(default)]
    pub obstacles: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub units: Option<Units>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeatFaceMateSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub part: String,
    pub support: String,
    pub normal: [f64; 3],
    #[serde(default = "default_zero_expr")]
    pub nominal_gap: ExprOrNum,
    pub min_gap: ExprOrNum,
    pub max_gap: ExprOrNum,
    #[serde(default = "default_zero_tol_pair")]
    pub part_tolerance: [ExprOrNum; 2],
    #[serde(default = "default_zero_tol_pair")]
    pub support_tolerance: [ExprOrNum; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_contact_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approach_distance: Option<ExprOrNum>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tilt_deg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part_port: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub support_port: Option<String>,
    #[serde(default)]
    pub obstacles: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub units: Option<Units>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<usize>,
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
    /// Typed static peg-in-socket mate driven by a single nominal diameter, explicit
    /// radial/diametral clearance basis, signed manufacturing tolerances, and insertion sweep.
    PegSocket(PegSocketMateSpec),
    /// Typed static face-seating mate verifying signed gap extrema, projected contact area
    /// (with holes), face alignment, and unobstructed linear seating approach.
    SeatFace(SeatFaceMateSpec),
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
    #[serde(alias = "float", alias = "int")]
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
    /// Portable bind-space blueprint-to-material transitions on named parts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ink: Vec<crate::ink::Ink>,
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
            "constraint_kind": ["inside", "clear", "embed", "sweep_clear", "grounded", "stable_com", "port_align", "peg_socket", "seat_face"],
            "clearance_basis": ["radial", "diametral"],
            "fit_class": ["clearance", "location", "press"],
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
            "port_align": ["a", "b", "max_offset?"],
            "peg_socket": ["id?", "peg", "socket", "nominal", "clearance_basis (radial|diametral)", "fit_class (clearance|location|press)", "min_clearance", "max_clearance", "peg_diameter", "socket_diameter", "peg_tolerance? ([lo,hi])", "socket_tolerance? ([lo,hi])", "insertion_axis ([x,y,z])", "insertion_depth", "approach_distance?", "max_axis_offset?", "max_angle_deg?", "peg_port?", "socket_port?", "obstacles?", "units?", "steps? (8..=256)"],
            "seat_face": ["id?", "part", "support", "normal ([x,y,z])", "nominal_gap?", "min_gap", "max_gap", "part_tolerance? ([lo,hi])", "support_tolerance? ([lo,hi])", "min_contact_ratio?", "approach_distance?", "max_tilt_deg?", "part_port?", "support_port?", "obstacles?", "units?", "steps? (8..=256)"]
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
            "geometry": { "source": "[build].root_sculta", "libraries": "[build].geometry_libraries = ['kit.sculta'] (one def per line)", "binding": "_width = 1 # @bluedraft W" },
            "kit": "bluedraft kit --out kit.sculta (generates 137 universal watertight CAD, organic, nature & living-creature helpers across 10 families: solids/shells/capsules, living anatomy [humans/animals/birds/fish], nature/botany/geology, soft goods/vessels, structural/architecture/furniture, cutouts/seals, turned/vehicles/robotics hardware, vents/grilles/fins, tubes/handles/links, patterns & PBR finishes)",
            "preflight": "bluedraft build root.bp.toml --preflight --native-only --json",
            "build": "bluedraft build root.bp.toml [--native-only] [--force] [--skip-bake] [--dfm-process fdm|sla|mold|cnc] [--strict] [--json]",
            "check": "bluedraft check root.bp.toml [--skip-bake] [--strict] [--sheet checks/check_sheet.png] [--json] (single-call build + auto-discovered refs/ diffs + gltf_validator + composite sheet + actionable defect hints)",
            "animate": "bluedraft animate root.bp.toml baked.glb --out animated.glb",
            "sample": "bluedraft sample animated.glb --clip seq_open --frame 12 --fps 24 --out pose.glb",
            "preview": "bluedraft preview root.bp.toml baked.glb --out-dir preview --out-html viewer.html",
            "publish": "bluedraft publish root.bp.toml animated.glb --target game|threejs|godot|unreal|print|all --out-dir dist [--ktx2] [--meshopt]"
        },
        "companion_configs": {
            "bake_config.json": {
                "resolution": 2048,
                "exclude_from_atlas": ["status_led", "lens_glass"],
                "materials": { "mesh_or_part": { "color": "#a4a095", "metallic": 0.78, "roughness": 0.34, "grain": "bead|brushed|spun|cast", "grain_amp": 0.08 } },
                "decals": [{ "mesh": "lower_shell", "file": "decals/logo.png", "face": "+z|-z|+x|-x|+y|-y", "center": [0.0, 12.0, 13.0], "size": [14.0, 4.0], "rotation_deg": 0.0 }]
            },
            "review.json": {
                "clay": { "model": "root_raw.glb", "reference": "refs/concept_hero.jpg", "question": "Does the silhouette match?", "az": 25, "el": 18, "fov": 38 }
            },
            "production.json": {
                "poses": [{ "name": "open", "clip": "seq_open", "time": 1.5, "expectChange": true }],
                "views": [],
                "include": ["refs/concept_hero.jpg"],
                "edit": { "var_name": 12.0 }
            }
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
- constraint.kind: inside | clear | embed | sweep_clear | grounded | stable_com | port_align | peg_socket | seat_face
- clearance_basis: radial | diametral
- fit_class      : clearance | location | press (snap deferred)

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

[[constraints]]
kind = "peg_socket"      # single-nominal mate: peg, socket, nominal, clearance_basis (radial|diametral), fit_class (clearance|location|press), min_clearance, max_clearance, peg_diameter, socket_diameter, peg_tolerance?, socket_tolerance?, insertion_axis, insertion_depth, approach_distance?, max_axis_offset?, max_angle_deg?, peg_port?, socket_port?, obstacles?, units?, steps?
id = "dowel_fit"
peg = "dowel_pin"
socket = "housing_block"
nominal = "d_nom"
clearance_basis = "radial"
fit_class = "clearance"
min_clearance = 0.04
max_clearance = 0.18
peg_diameter = "d_nom - 0.16"
socket_diameter = "d_nom + 0.04"
insertion_axis = [0.0, -1.0, 0.0]
insertion_depth = 10.0

[[constraints]]
kind = "seat_face"       # seated-face mate: part, support, normal, nominal_gap?, min_gap, max_gap, part_tolerance?, support_tolerance?, min_contact_ratio?, approach_distance?, max_tilt_deg?, part_port?, support_port?, obstacles?, units?, steps?
id = "flange_seat"
part = "top_flange"
support = "housing_block"
normal = [0.0, 1.0, 0.0]
nominal_gap = 0.0
min_gap = -0.02
max_gap = 0.08
min_contact_ratio = 0.5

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
  bluedraft build root.bp.toml --native-only --strict --json
  bluedraft check root.bp.toml [--skip-bake] [--strict] [--sheet checks/check_sheet.png] [--json]
  bluedraft kit --out kit.sculta
  bluedraft animate root.bp.toml baked.glb --out animated.glb
  bluedraft sample animated.glb --list
  bluedraft sample animated.glb --clip seq_open --frame 12 --fps 24 --out pose.glb
  bluedraft preview root.bp.toml baked.glb --out-dir preview --out-html viewer.html
  bluedraft publish root.bp.toml animated.glb --target game|threejs|godot|unreal|print|all --out-dir dist [--ktx2] [--meshopt]
"#,
        env!("CARGO_PKG_VERSION")
    )
}

/// Ultra-dense 1-page authoring cheat sheet covering TOML, [build], bake_config.json,
/// review.json, production.json, kit.sculta primitives, and single-call `bluedraft check`.
pub fn schema_reference_compact() -> String {
    format!(
        r##"# BlueDraft v{} — 1-Page Authoring Cheat Sheet (`bluedraft schema --compact`)

## Coordinates
- Blueprint/glTF (Y-up): X=right, Y=up (0..H grounded), Z=front(+)/back(-)
- Sculta (Z-up): sculta_x = bp_x, sculta_y = -bp_z, sculta_z = bp_y

## Exact Enums (copy verbatim — common traps: use `pos` not `position`, `duration_s` not `end_s`, `kind` required on constraints)
- units          : mm | cm | m
- role           : shell_outer | shell_lid | internal | removable | non_manufactured | fastener | port_hardware | optics | structure
- shape          : box | rounded_box | cylinder | capsule | sphere
- material_class : matte_polymer | glossy_polymer | anodized_metal | brushed_steel | dark_rubber | pcb_fr4 | battery_cell | copper_gold | glass_optic | emissive_led | team_paint | concrete_stone
- joint.kind     : hinge | slide | pop_pivot | spin | screw | oscillate | bayonet
- motion_profile : ping_pong | momentary | continuous | ratchet_step | flyback
- sequence.easing: smooth | linear | snap | spring | pulse
- constraint.kind: grounded(part) | inside(part,container) | clear(a,b,min_gap) | embed(a,b,min_embed) | sweep_clear(joint,obstacles,min_gap) | stable_com(base_part) | port_align(a,b) | peg_socket(peg,socket,nominal,clearance_basis,fit_class,...) | seat_face(part,support,normal,min_gap,max_gap,...)
- mate enums     : clearance_basis = radial | diametral; fit_class = clearance | location | press (snap deferred)
- dfm_process    : fdm | sla | mold | cnc

## Minimal Valid Blueprint Skeleton (root.bp.toml)
```toml
[meta]
name = "My Assembly"
category = "product"
units = "mm"

[envelope]
width = "W"
height = "H"
depth = "D"

[vars]
W = 64.0
H = 50.0
D = 26.0
wall = 1.8

[build]
root_sculta = "root.sculta"
geometry_libraries = ["kit.sculta"]
bake_config = "bake_config.json"
dfm_process = "cnc"
emit_ecad = false

[[parts]]
id = "lower_shell"
label = "Lower Shell"
role = "shell_outer"
layer = "chassis"
shape = "rounded_box"
pos = [0.0, "H * 0.35", 0.0]
size = ["W", "H * 0.7", "D"]
material_class = "anodized_metal"
mesh_patterns = ["lower_shell"]

[[joints]]
id = "open_lid"
kind = "hinge"
part_ids = ["upper_lid"]
pivot = [0.0, "H * 0.7", "-D * 0.5"]
axis = [-1.0, 0.0, 0.0]
range = [0.0, 100.0]
motion_profile = "ping_pong"
obstacles = ["lower_shell"]

[[sequences]]
id = "reveal"
label = "Open Assembly"
camera = "hero"
duration_s = 3.2
loop = true
[[sequences.steps]]
joint = "open_lid"
start_s = 0.2
duration_s = 1.2
from = 0.0
to = 100.0
easing = "smooth"

[[constraints]]
kind = "grounded"
part = "lower_shell"
```

## Companion / Baker Configs
- `bluedraft.meta.json`: `{{"workspace":"live","taxonomy":["products","<category>"],"tags":["..."]}}` (required so Companion files the project under the right taxonomy folder)
- `bake_config.json`: `{{"preset":"industrial_clean","resolution":2048,"group_mode":"layers","split_patterns":["*"],"ao_scope":"smart_layers","env_calibration":1.0,"part_styles":{{"lower_shell":{{"color":"#a4a095","metallic":0.78,"roughness":0.34,"finish":"bead_blasted"}},"upper_cap":{{"color":"#9b958c","metallic":0.88,"roughness":0.28,"finish":"brushed_horizontal"}}}},"decals":[{{"name":"logo","map":"decals/logo.png","target_part":"lower_shell","at":[0.0,0.012,0.013],"normal":[0,0,1],"up":[0,1,0],"size":[0.015,0.004,0.004],"preset":"laser_etch"}}]}}` (`finish`: `brushed_horizontal` | `brushed_vertical` | `brushed_radial` | `bead_blasted` | `soft_touch` | `machined_clean`; `bluedraft build` auto-maps `"resolution"` → `atlas_groups[].size`, and auto-fills `preset:"industrial_clean"` for clean products, `group_mode:"layers"`, `split_patterns:["*"]`, `isolated_ao_layers` from `[[joints]]`, `interior_layers` from `role="internal"`, `env_calibration:1.0`, and emissive/optic exclusions when omitted; decal coords/sizes are in glTF meters)
- `review.json`:      `{{"clay":{{"model":"root_raw.glb","reference":"refs/concept_hero.jpg","question":"Does form match?","az":25,"el":18,"fov":38}}}}`
- `production.json`:  `{{"poses":[{{"name":"open","clip":"seq_reveal","time":1.5,"expectChange":true}}],"include":["refs/concept_hero.jpg"],"edit":{{"W":66.0}}}}`

## Sculta Kit (`bluedraft kit --out kit.sculta`, register in `[build].geometry_libraries`)
All 137 helpers are unit-agnostic, centered at origin (+Y forward, +Z up), and CI-verified watertight (`WT=ok NM=0`):
- Solids, Shells & Capsules (15): `bd_edge(w,d,h,r,n)`, `bd_rbox(w,d,h,r,ch,n)`, `bd_shell_box(w,d,h,wall,r,ch)`, `bd_shell_lower/upper(w,d,h,wall,r,ch,lip)`, `bd_pill(len,rad,h)`, `bd_pill_shell(len,rad,h,wall)`, `bd_oval(rx,ry,h)`, `bd_dome(r,h)`, `bd_capsule(r,h)`, `bd_ovoid(rx,ry,rz,taper)`, `bd_teardrop(r,h)`, `bd_lens(r,t)`
- Living Anatomy — Humans & Animals (22): `bd_cranium(w,d,h,jaw_w,jaw_d)`, `bd_hair_cap(w,d,h,t)`, `bd_nose_bridge(w,d,h)`, `bd_brow_lip(w,d,h,curve)`, `bd_eye_globe(r,cornea)`, `bd_ear_cup(w,h,t,cup)`, `bd_hair_lock(w,t,len,wave,curl)`, `bd_neck(r_base,r_top,h,lean)`, `bd_torso(cw,cd,ww,wd,hw,hd,h)`, `bd_limb_seg(r_top,r_mid,r_bot,h,bulge_y)`, `bd_hand_palm(w,len,t)`, `bd_digit(r_base,r_tip,len,curl)`, `bd_paw_foot(w,len,h,arch)`, `bd_body_quad(chest_r,belly_r,rump_r,len,arch)`, `bd_snout(wb,hb,wt,ht,len)`, `bd_beak(w,h,len,hook)`, `bd_tail(rb,rt,len,lift,wave)`, `bd_horn(rb,rt,len,curve,twist)`, `bd_wing_blade(span,chord,t,sweep,camber)`, `bd_fish_tail(len,h,t)`, `bd_ball_joint(r,neck_r,neck_h)`, `bd_skirt_pleat(r_top,r_bot,h,folds,amp,t)`
- Nature, Botany & Geology (12): `bd_blade(len,w,t,camber,droop)`, `bd_branch(rb,rt,len,bend,lean)`, `bd_branch_fork(rb,rt,len,spread)`, `bd_braid_trunk(r_strand,spread,h,turns)`, `bd_leaf_fan(len,w,t,count,spread,droop)`, `bd_flower_bloom(r,h,petals,cup,t)`, `bd_canopy_tuft(rx,ry,rz,lvl)`, `bd_mushroom(cap_r,cap_h,stem_r,stem_h)`, `bd_shell_spiral(r,h,turns)`, `bd_rock(w,d,h,skew)`, `bd_pebble(w,d,h,skew)`, `bd_crystal(r,h,tip_h,sides)`
- Soft Goods, Textiles & Vessels (14): `bd_cushion(w,d,h,r,lvl)`, `bd_bolster(r,len)`, `bd_drape(w,h,t,folds,amp)`, `bd_seat_shell(w,d,h,t,lip)`, `bd_collar_cuff(r_out,r_in,h,flare)`, `bd_taper_cyl(r0,r1,h)`, `bd_taper_box(w0,d0,w1,d1,h)`, `bd_wedge(w,d,h)`, `bd_vessel(rb,rt,h,wall,floor_t)`, `bd_vessel_curved(rb,rm,rt,h,wall)`, `bd_bowl(r_top,h,wall,foot_r)`, `bd_bottle(rb,rn,hb,hn,wall)`, `bd_saucer(rb,rt,h,wall)`, `bd_bevel_panel(w,d,h,border,recess,ch)`
- Structural, Architecture & Furniture (19): `bd_board_slab(w,d,t,r)`, `bd_channel_u/l/t/i(w,d,h,t)`, `bd_gusset(len,h,t)`, `bd_bracket_l(w,d,h,t)`, `bd_mount_tab(w,d,h,hole_r)`, `bd_rect_frame(w,d,h,band,ch)`, `bd_frame(x0,z0,x1,z1,cr,r)`, `bd_molding(len,d,h)`, `bd_stair_run(w,run,rise,n)`, `bd_spiral_stair(r_in,r_out,h,steps,turns)`, `bd_gable_roof(w,d,h)`, `bd_hip_roof(w,d,h,ridge)`, `bd_barrel_vault(w,d,h,t)`, `bd_column_turned(rb,rs,rc,h)`, `bd_splay_leg(rt,rb,h,lx,ly)`, `bd_mullion_frame(w,d,h,fw,nx,ny)`
- Cutouts & Seals (9): `bd_recess_slot(len,rad,depth)`, `bd_arch_cut(w,h,d)`, `bd_gasket_rim(w,d,h,band,r)`, `bd_o_ring(maj_r,tube_r)`, `bd_counterbore(rt,rh,ht,hh)`, `bd_countersink(rt,r_top,ht,hc)`, `bd_keyhole_slot(rb,rs,span,h)`, `bd_dovetail_slot(wb,wt,d,h)`, `bd_port_housing(w,h,d,wall,r)`
- Turned, Vehicles & Mechanical (19): `bd_boss(r,h,fillet)`, `bd_bush(r,bore,h,fillet)`, `bd_bevel_cyl(r,h,ch)`, `bd_collar(ro,ri,h,ch)`, `bd_flange_ring(rf,rh,rb,hf,ht)`, `bd_stepped_shaft(r0,h0,r1,h1)`, `bd_d_shaft(r,h,flat)`, `bd_knurl_ring(r,bore,h,teeth,depth)`, `bd_dial(r,h,teeth,depth,ch)`, `bd_hinge_knuckle(w,r,pin_r)`, `bd_clevis(w,d,h,gap,pin_r)`, `bd_hex_nut(flats,h,bore)`, `bd_hex_bolt(flats,hh,sr,sh)`, `bd_socket_bolt(hr,hh,sr,sh)`, `bd_wheel_tire(ro,rr,w)`, `bd_pulley(ro,rg,rb,w)`, `bd_spring_coil(cr,wr,h,turns)`, `bd_piston_strut(rc,rr,hc,hr)`, `bd_star_prism(ro,ri,h,pts)`
- Vents, Grilles & Fins (7): `bd_fin_array(w,d,h,base_h,n,fin_t)`, `bd_louver_panel(w,d,h,fw,n,angle)`, `bd_slot_grille(len,rad,depth,n,pitch)`, `bd_dot_grille(rad,depth,nx,ny,px,py)`, `bd_hex_grille(r_cell,depth,nx,ny,pitch)`, `bd_rib_strip(w,d,h,base_t,n,rib_w)`, `bd_wire_run(w,h,pitch,gauge,angle,length)`
- Tubes, Handles & Links (8): `bd_span(x0,z0,x1,z1,r)`, `bd_elbow_90(bend_r,tube_r)`, `bd_arch_tube(span,rise,tube_r)`, `bd_u_handle(span,reach,tube_r)`, `bd_s_pipe(dx,dz,tube_r)`, `bd_ergo_grip(rx,ry,len,curve)`, `bd_chain_link(len,w,wire_r)`, `bd_ring_row(x0,z0,x1,z1,n,r,gauge)`
- Patterns & PBR Finishes (12): `bd_bolt_circle(r,h,pitch,n,z)`, `bd_radial_array(s,r,n,z)`, `bd_grid_xy(s,nx,ny,px,py)`, `bd_stack(s,x,y,z,n,dz)`, `bd_pair(s,x0,x1,y,z)`, `bd_finish(s,g,id,(r,g,b),m,rough)`, `bd_spun(s,g,id,(r,g,b),m,rough)`, `bd_lit(s,g,id,(r,g,b),m,rough,(er,eg,eb))`, `bd_glass(s,g,id,(r,g,b),rough,trans,ior)`, `bd_organic(s,g,id,(r,g,b),rough,ao)`, `bd_translucent(s,g,id,(r,g,b),alpha,rough)`, `bd_faceted(s,g,id,(r,g,b),m,rough)` (colors are 0..1 RGB tuples)
- Sculta syntax & binding: put `units("mm")` at line 1; bind scalars via `_W = 64.0 # @bluedraft W`; use `intersect(b)` (not `inter`), `def f(x) = expr` (single-line); prefix local helpers with `_tmp` — every non-`_` top-level binding exports automatically in `--scene` (no `scene(...)` call)

## Mandatory Live Creation & Fast Loop Commands
1. Bootstrap in 1 call BEFORE ref gen or authoring: `bluedraft init <dir> --name "<title>" --taxonomy products/<cat> --json` (creates dirs, `bluedraft.meta.json`, `kit.sculta`, emits Companion Stage 1 `concept` `running`)
2. 1-call Stage 1 concept sheet: generate ONE 2x2 quad sheet (`Hero 3/4 | Front` top, `Right Side | Back` bottom on flat studio backdrop) and run `bluedraft refs split sheet.jpg --out refs --json` (auto-detects `2x2` or `1x3`, keeps multi-element panels grouped, emits `refs/{{hero,front,side,back}}.jpg` + cross-view `W/H/D` ratios; pass `--extract-elements <panel>` to isolate kit sub-parts)
3. `bluedraft check root.bp.toml --skip-bake --strict --sync-proxies --sheet checks/clay_sheet.png --json`  (auto-syncs literal sub-part proxies, updates Companion Stage 3 geometry + diffs + composite sheet)
4. `bluedraft check root.bp.toml --strict --sync-proxies --produce --sheet checks/check_sheet.png --json`  (full bake + verify-geo/tex + diffs + sheet + auto-chains `bluedraft-companion produce` archive, variant edit, Metal renders & Chrome WebGPU check)
"##,
        env!("CARGO_PKG_VERSION")
    )
}

/// Metadata summary for a starter blueprint archetype template.
#[derive(Debug, Clone, Serialize)]
pub struct BlueprintTemplateInfo {
    pub id: &'static str,
    pub category: &'static str,
    pub units: &'static str,
    pub description: &'static str,
    pub features: &'static [&'static str],
}

/// List all built-in blueprint archetype templates for progressive AI discovery.
pub fn list_blueprint_templates() -> Vec<BlueprintTemplateInfo> {
    vec![
        BlueprintTemplateInfo {
            id: "enclosure",
            category: "product",
            units: "mm",
            description: "Grounded CNC/molded electronics enclosure with interior PCB, USB-C port, and layout block.",
            features: &["envelope", "vars", "ports", "layout", "constraints.grounded", "constraints.inside"],
        },
        BlueprintTemplateInfo {
            id: "hinged_case",
            category: "product",
            units: "mm",
            description: "Clamshell charging/storage case with hinged lid, interior bay item, sweep_clear, and reveal sequence.",
            features: &["joints.hinge", "sequences", "constraints.sweep_clear", "constraints.grounded"],
        },
        BlueprintTemplateInfo {
            id: "instrument",
            category: "product",
            units: "mm",
            description: "Precision desk instrument with rotary dial, press button, optic lens, and [sim] reactive state.",
            features: &["joints.spin", "joints.slide", "optics", "sim", "sequences"],
        },
        BlueprintTemplateInfo {
            id: "furniture",
            category: "furniture",
            units: "cm",
            description: "Grounded furniture assembly in cm units with tabletop, support legs, and stable_com check.",
            features: &["units.cm", "constraints.grounded", "constraints.stable_com"],
        },
        BlueprintTemplateInfo {
            id: "architecture",
            category: "building",
            units: "m",
            description: "Multi-meter architectural room/courtyard shell with sunlit lighting preset and hinged doorway.",
            features: &["units.m", "lighting", "joints.hinge", "constraints.grounded"],
        },
    ]
}

fn strip_template_comments(src: &str) -> String {
    let mut out = String::new();
    let mut prev_blank = false;
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            continue;
        }
        if trimmed.is_empty() {
            if !prev_blank && !out.is_empty() {
                out.push('\n');
                prev_blank = true;
            }
            continue;
        }
        out.push_str(line);
        out.push('\n');
        prev_blank = false;
    }
    out
}

/// Emit a strictly valid, solver-verified starter `.bp.toml` template for `archetype`.
/// When `minimal` is true, strips explanatory comments for ultra-compact AI token efficiency.
pub fn blueprint_template(archetype: &str, minimal: bool) -> anyhow::Result<String> {
    let raw = match archetype.to_ascii_lowercase().as_str() {
        "enclosure" | "box" | "device" => r##"# BlueDraft Template: Electronics Enclosure (mm)
[meta]
name = "Enclosure Assembly"
category = "product"
units = "mm"

[envelope]
width = "W"
height = "H"
depth = "D"

[vars]
W = 80.0
H = 28.0
D = 52.0
wall = 2.0

[build]
root_sculta = "root.sculta"
geometry_libraries = ["kit.sculta"]
bake_config = "bake_config.json"
dfm_process = "cnc"
emit_ecad = false

[[ports]]
id = "usbc"
standard = "usb_c"
face = "back"
pos = [0.0, "H * 0.45", "-D * 0.5"]

[[parts]]
id = "lower_shell"
label = "Main Enclosure"
role = "shell_outer"
layer = "chassis"
shape = "rounded_box"
pos = [0.0, "H * 0.5", 0.0]
size = ["W", "H", "D"]
material_class = "anodized_metal"
mesh_patterns = ["lower_shell"]

[[parts]]
id = "main_pcb"
label = "Main PCB"
role = "internal"
layer = "electronics"
shape = "box"
pos = [0.0, "H * 0.45", 0.0]
size = ["W - wall * 4.0", 2.0, "D - wall * 4.0"]
material_class = "pcb_fr4"
mesh_patterns = ["main_pcb"]

[[constraints]]
kind = "grounded"
part = "lower_shell"

[[constraints]]
kind = "inside"
part = "main_pcb"
container = "lower_shell"
margin = 1.5
"##,
        "hinged_case" | "clamshell" | "case" => r##"# BlueDraft Template: Hinged Clamshell Case (mm)
[meta]
name = "Hinged Case"
category = "product"
units = "mm"

[envelope]
width = "W"
height = "H"
depth = "D"

[vars]
W = 64.0
H = 48.0
D = 26.0
split_y = 32.0

[build]
root_sculta = "root.sculta"
geometry_libraries = ["kit.sculta"]
bake_config = "bake_config.json"
dfm_process = "mold"
emit_ecad = false

[[parts]]
id = "lower_shell"
label = "Lower Base"
role = "shell_outer"
layer = "chassis"
shape = "rounded_box"
pos = [0.0, "split_y * 0.5", 0.0]
size = ["W", "split_y", "D"]
material_class = "matte_polymer"
mesh_patterns = ["lower_shell"]

[[parts]]
id = "upper_lid"
label = "Hinged Lid"
role = "shell_lid"
layer = "lid"
shape = "rounded_box"
pos = [0.0, "split_y + (H - split_y) * 0.5", 0.0]
size = ["W", "H - split_y", "D"]
material_class = "matte_polymer"
mesh_patterns = ["upper_lid"]

[[parts]]
id = "insert_unit"
label = "Removable Unit"
role = "removable"
layer = "interior"
shape = "capsule"
pos = [0.0, "split_y * 0.55", 0.0]
size = [16.0, 22.0, 14.0]
material_class = "glossy_polymer"
mesh_patterns = ["insert_unit"]

[[joints]]
id = "lid_open"
kind = "hinge"
part_ids = ["upper_lid"]
pivot = [0.0, "split_y", "-D * 0.5"]
axis = [-1.0, 0.0, 0.0]
range = [0.0, 100.0]
motion_profile = "ping_pong"
obstacles = ["lower_shell"]

[[joints]]
id = "unit_lift"
kind = "slide"
part_ids = ["insert_unit"]
pivot = [0.0, "split_y * 0.55", 0.0]
axis = [0.0, 1.0, 0.0]
range = [0.0, 24.0]
motion_profile = "ping_pong"

[[sequences]]
id = "open_reveal"
label = "Open & Reveal"
camera = "hero"
duration_s = 3.2
loop = true

[[sequences.steps]]
joint = "lid_open"
start_s = 0.2
duration_s = 1.0
from = 0.0
to = 100.0
easing = "smooth"

[[sequences.steps]]
joint = "unit_lift"
start_s = 1.1
duration_s = 0.9
from = 0.0
to = 24.0
easing = "smooth"

[[constraints]]
kind = "grounded"
part = "lower_shell"

[[constraints]]
kind = "inside"
part = "insert_unit"
container = "lower_shell"
margin = 1.0
"##,
        "instrument" | "clock" | "dac" | "meter" => r##"# BlueDraft Template: Precision Desk Instrument (mm)
[meta]
name = "Desk Instrument"
category = "product"
units = "mm"

[envelope]
width = "W"
height = "H"
depth = "D"

[vars]
W = 92.0
H = 74.0
D = 32.0

[build]
root_sculta = "root.sculta"
geometry_libraries = ["kit.sculta"]
bake_config = "bake_config.json"
dfm_process = "cnc"
emit_ecad = false

[[parts]]
id = "chassis"
label = "Machined Chassis"
role = "shell_outer"
layer = "chassis"
shape = "rounded_box"
pos = [0.0, "H * 0.5", 0.0]
size = ["W", "H", "D"]
material_class = "anodized_metal"
mesh_patterns = ["chassis"]

[[parts]]
id = "front_lens"
label = "Display Glass"
role = "optics"
layer = "front"
shape = "box"
pos = [0.0, "H * 0.58", "D * 0.5 + 0.6"]
size = ["W * 0.72", "H * 0.52", 1.2]
material_class = "glass_optic"
mesh_patterns = ["front_lens"]

[[parts]]
id = "rotary_dial"
label = "Rotary Control Dial"
role = "shell_outer"
layer = "controls"
shape = "cylinder"
pos = ["W * 0.5 + 4.0", "H * 0.5", 0.0]
size = [8.0, 18.0, 18.0]
material_class = "brushed_steel"
mesh_patterns = ["rotary_dial"]

[[parts]]
id = "top_button"
label = "Top Action Button"
role = "shell_outer"
layer = "controls"
shape = "rounded_box"
pos = [0.0, "H + 2.5", 0.0]
size = [26.0, 5.0, 12.0]
material_class = "matte_polymer"
mesh_patterns = ["top_button"]

[[joints]]
id = "dial_spin"
kind = "spin"
part_ids = ["rotary_dial"]
pivot = ["W * 0.5 + 4.0", "H * 0.5", 0.0]
axis = [1.0, 0.0, 0.0]
range = [0.0, 360.0]
motion_profile = "continuous"

[[joints]]
id = "button_press"
kind = "slide"
part_ids = ["top_button"]
pivot = [0.0, "H + 2.5", 0.0]
axis = [0.0, -1.0, 0.0]
range = [0.0, 2.2]
motion_profile = "momentary"

[[sequences]]
id = "operate"
label = "Operate Controls"
camera = "hero"
duration_s = 3.0
loop = true

[[sequences.steps]]
joint = "dial_spin"
start_s = 0.2
duration_s = 1.4
from = 0.0
to = 180.0
easing = "smooth"

[[sequences.steps]]
joint = "button_press"
start_s = 1.7
duration_s = 0.4
from = 0.0
to = 2.2
easing = "snap"

[sim]
[[sim.vars]]
id = "level"
kind = "number"
initial = 0.5

[[constraints]]
kind = "grounded"
part = "chassis"
"##,
        "furniture" | "table" | "chair" => r##"# BlueDraft Template: Grounded Furniture Assembly (cm)
[meta]
name = "Studio Table"
category = "furniture"
units = "cm"

[envelope]
width = "W"
height = "H"
depth = "D"

[vars]
W = 120.0
H = 74.0
D = 68.0
top_t = 3.6
leg_w = 5.0

[build]
root_sculta = "root.sculta"
geometry_libraries = ["kit.sculta"]
bake_config = "bake_config.json"
emit_ecad = false

[[parts]]
id = "tabletop"
label = "Timber Top"
role = "structure"
layer = "top"
shape = "rounded_box"
pos = [0.0, "H - top_t * 0.5", 0.0]
size = ["W", "top_t", "D"]
material_class = "matte_polymer"
mesh_patterns = ["tabletop"]

[[parts]]
id = "leg_fl"
label = "Front-Left Leg"
role = "structure"
layer = "legs"
shape = "box"
pos = ["-W * 0.42", "(H - top_t) * 0.5", "D * 0.40"]
size = ["leg_w", "H - top_t", "leg_w"]
material_class = "brushed_steel"
mesh_patterns = ["leg_fl"]

[[parts]]
id = "leg_fr"
label = "Front-Right Leg"
role = "structure"
layer = "legs"
shape = "box"
pos = ["W * 0.42", "(H - top_t) * 0.5", "D * 0.40"]
size = ["leg_w", "H - top_t", "leg_w"]
material_class = "brushed_steel"
mesh_patterns = ["leg_fr"]

[[parts]]
id = "leg_bl"
label = "Back-Left Leg"
role = "structure"
layer = "legs"
shape = "box"
pos = ["-W * 0.42", "(H - top_t) * 0.5", "-D * 0.40"]
size = ["leg_w", "H - top_t", "leg_w"]
material_class = "brushed_steel"
mesh_patterns = ["leg_bl"]

[[parts]]
id = "leg_br"
label = "Back-Right Leg"
role = "structure"
layer = "legs"
shape = "box"
pos = ["W * 0.42", "(H - top_t) * 0.5", "-D * 0.40"]
size = ["leg_w", "H - top_t", "leg_w"]
material_class = "brushed_steel"
mesh_patterns = ["leg_br"]

[[constraints]]
kind = "grounded"
part = "leg_fl"

[[constraints]]
kind = "grounded"
part = "leg_fr"

[[constraints]]
kind = "grounded"
part = "leg_bl"

[[constraints]]
kind = "grounded"
part = "leg_br"
"##,
        "architecture" | "room" | "courtyard" | "building" => r##"# BlueDraft Template: Architectural Room / Courtyard Shell (m)
[meta]
name = "Courtyard Pavilion"
category = "building"
units = "m"

[envelope]
width = "W"
height = "H"
depth = "D"

[vars]
W = 6.0
H = 3.2
D = 5.0
wall_t = 0.24

[lighting]
preset = "editorial_sunlit"
tone_mapping = "agx"

[build]
root_sculta = "root.sculta"
geometry_libraries = ["kit.sculta"]
bake_config = "bake_config.json"
emit_ecad = false

[[parts]]
id = "floor_slab"
label = "Stone Floor Slab"
role = "structure"
layer = "shell"
shape = "box"
pos = [0.0, 0.1, 0.0]
size = ["W", 0.2, "D"]
material_class = "concrete_stone"
mesh_patterns = ["floor_slab"]

[[parts]]
id = "back_wall"
label = "Back Plaster Wall"
role = "structure"
layer = "shell"
shape = "box"
pos = [0.0, "H * 0.5 + 0.1", "-D * 0.5 + wall_t * 0.5"]
size = ["W", "H - 0.2", "wall_t"]
material_class = "concrete_stone"
mesh_patterns = ["back_wall"]

[[parts]]
id = "entry_door"
label = "Hinged Timber Door"
role = "shell_lid"
layer = "door"
shape = "box"
pos = [0.0, 1.25, "D * 0.5 - 0.1"]
size = [1.0, 2.1, 0.06]
material_class = "matte_polymer"
mesh_patterns = ["entry_door"]

[[joints]]
id = "door_swing"
kind = "hinge"
part_ids = ["entry_door"]
pivot = [-0.5, 1.25, "D * 0.5 - 0.1"]
axis = [0.0, 1.0, 0.0]
range = [0.0, 95.0]
motion_profile = "ping_pong"

[[sequences]]
id = "enter"
label = "Open Doorway"
camera = "hero"
duration_s = 3.0
loop = true

[[sequences.steps]]
joint = "door_swing"
start_s = 0.3
duration_s = 1.4
from = 0.0
to = 95.0
easing = "smooth"

[[constraints]]
kind = "grounded"
part = "floor_slab"
"##,
        other => {
            let names: Vec<&str> = list_blueprint_templates().iter().map(|t| t.id).collect();
            anyhow::bail!(
                "unknown blueprint template '{other}' (available: {})",
                names.join(", ")
            );
        }
    };
    Ok(if minimal {
        strip_template_comments(raw)
    } else {
        raw.to_string()
    })
}

fn lookup_dot_path<'a>(root: &'a serde_json::Value, path: &str) -> Option<&'a serde_json::Value> {
    let mut cur = root;
    for seg in path.split('.').filter(|s| !s.is_empty()) {
        cur = cur.get(seg)?;
    }
    Some(cur)
}

fn search_json_recursive(
    val: &serde_json::Value,
    prefix: &str,
    needle: &str,
    out: &mut Vec<serde_json::Value>,
) {
    match val {
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                let p = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                if k.to_ascii_lowercase().contains(needle) {
                    out.push(serde_json::json!({ "path": p, "value": v }));
                } else {
                    search_json_recursive(v, &p, needle, out);
                }
            }
        }
        serde_json::Value::Array(arr) => {
            let mut matched = false;
            for item in arr {
                if let Some(s) = item.as_str() {
                    if s.to_ascii_lowercase().contains(needle) {
                        matched = true;
                        break;
                    }
                }
            }
            if matched {
                out.push(serde_json::json!({ "path": prefix, "value": val }));
            } else {
                for (i, item) in arr.iter().enumerate() {
                    if item.is_object() || item.is_array() {
                        search_json_recursive(item, &format!("{prefix}[{i}]"), needle, out);
                    }
                }
            }
        }
        serde_json::Value::String(s) => {
            if s.to_ascii_lowercase().contains(needle) {
                out.push(serde_json::json!({ "path": prefix, "value": val }));
            }
        }
        _ => {}
    }
}

/// Progressive token-efficient schema discovery:
/// - `list_sections`: returns only top-level section names and template IDs
/// - `fields`: dot-path projections (e.g. `["enums.joint_kind", "constraint_fields.grounded"]`)
/// - `search`: case-insensitive substring search across all schema entries and templates
pub fn schema_reference_filtered(
    fields: &[String],
    search: Option<&str>,
    list_sections: bool,
) -> serde_json::Value {
    let mut full = schema_reference_json();
    if let Some(obj) = full.as_object_mut() {
        obj.insert(
            "templates".to_string(),
            serde_json::to_value(list_blueprint_templates()).unwrap_or(serde_json::Value::Null),
        );
    }
    if list_sections {
        let sections: Vec<String> = full
            .as_object()
            .map(|m| m.keys().filter(|k| k.as_str() != "version").cloned().collect())
            .unwrap_or_default();
        let template_ids: Vec<&str> = list_blueprint_templates().iter().map(|t| t.id).collect();
        return serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "sections": sections,
            "templates": template_ids,
            "hint": "Use `--fields enums.joint_kind,constraint_fields` or `--search hinge`, or `bluedraft template <id> --minimal`."
        });
    }
    if let Some(q) = search.map(str::trim).filter(|s| !s.is_empty()) {
        let needle = q.to_ascii_lowercase();
        let mut matches = Vec::new();
        search_json_recursive(&full, "", &needle, &mut matches);
        return serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "query": q,
            "match_count": matches.len(),
            "matches": matches,
        });
    }
    if !fields.is_empty() {
        let mut picked = serde_json::Map::new();
        let mut missing = Vec::new();
        for f in fields {
            let trimmed = f.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(v) = lookup_dot_path(&full, trimmed) {
                picked.insert(trimmed.to_string(), v.clone());
            } else {
                missing.push(trimmed.to_string());
            }
        }
        let mut res = serde_json::Map::new();
        res.insert("version".into(), serde_json::json!(env!("CARGO_PKG_VERSION")));
        res.insert("fields".into(), serde_json::Value::Object(picked));
        if !missing.is_empty() {
            res.insert("unknown_fields".into(), serde_json::json!(missing));
        }
        return serde_json::Value::Object(res);
    }
    full
}

/// Parse a BlueDraft `.bp.toml` string and append actionable schema hints on error
/// so authoring mistakes resolve in 1 turn without grepping source files.
pub fn parse_blueprint_toml(raw: &str) -> anyhow::Result<BlueprintSpec> {
    match toml::from_str::<BlueprintSpec>(raw) {
        Ok(spec) => Ok(spec),
        Err(err) => {
            let msg = err.to_string();
            let mut hints: Vec<&'static str> = Vec::new();
            if msg.contains("unknown field `position`") || msg.contains("missing field `pos`") {
                hints.push("Use `pos = [x, y, z]` on every `[[parts]]` entry (not `position`).");
            }
            if msg.contains("unknown field `end_s`") || msg.contains("missing field `duration_s`") {
                hints.push("Use `start_s` and `duration_s` inside `[[sequences.steps]]` (not `end_s`).");
            }
            if msg.contains("missing field `kind`") {
                hints.push("`[[constraints]]` requires `kind = \"grounded\" | \"inside\" | \"clear\" | \"embed\" | \"sweep_clear\" | \"stable_com\" | \"port_align\" | \"peg_socket\" | \"seat_face\"`, and `[[joints]]` requires `kind = \"hinge\" | \"slide\" | \"pop_pivot\" | \"spin\" | \"screw\" | \"oscillate\" | \"bayonet\"`.");
            }
            if msg.contains("clearance_basis") || msg.contains("ClearanceBasis") {
                hints.push("`peg_socket` requires explicit `clearance_basis = \"radial\" | \"diametral\"` (never silently inferred).");
            }
            if msg.contains("fit_class") || msg.contains("FitClass") || msg.contains("snap") {
                hints.push("Valid `fit_class` values: clearance | location | press (elastic snap-tab certification is deferred).");
            }
            if msg.contains("unknown field") && (msg.contains("peg_socket") || msg.contains("seat_face") || msg.contains("PegSocket") || msg.contains("SeatFace")) {
                hints.push("Check `peg_socket` / `seat_face` field names via `bluedraft schema --fields constraint_fields.peg_socket,constraint_fields.seat_face`.");
            }
            if msg.contains("PartRole") || msg.contains("role") {
                hints.push("Valid `role` values: shell_outer | shell_lid | internal | removable | non_manufactured | fastener | port_hardware | optics | structure.");
            }
            if msg.contains("MotionProfile") || msg.contains("motion_profile") {
                hints.push("Valid `motion_profile` values: ping_pong | momentary | continuous | ratchet_step | flyback.");
            }
            if msg.contains("MaterialClass") || msg.contains("material_class") {
                hints.push("Valid `material_class` values: matte_polymer | glossy_polymer | anodized_metal | brushed_steel | dark_rubber | pcb_fr4 | battery_cell | copper_gold | glass_optic | emissive_led | team_paint | concrete_stone.");
            }
            if msg.contains("JointKind") {
                hints.push("Valid `[[joints]]` `kind` values: hinge | slide | pop_pivot | spin | screw | oscillate | bayonet.");
            }
            if msg.contains("PartShape") {
                hints.push("Valid `shape` values: box | rounded_box | cylinder | capsule | sphere.");
            }
            if msg.contains("SequenceEasing") || msg.contains("easing") {
                hints.push("Valid `easing` values: smooth | linear | snap | spring | pulse.");
            }
            if msg.contains("Units") {
                hints.push("Valid `units` values: mm | cm | m.");
            }
            let hint_block = if hints.is_empty() {
                "\nHint: run `bluedraft schema --compact` for the 1-page canonical TOML cheat sheet."
                    .to_string()
            } else {
                format!(
                    "\nActionable fix hints:\n  - {}\n  - Run `bluedraft schema --compact` for the full 1-page cheat sheet.",
                    hints.join("\n  - ")
                )
            };
            Err(anyhow::anyhow!("{msg}{hint_block}"))
        }
    }
}

#[cfg(test)]
mod schema_compact_tests {
    use super::*;

    #[test]
    fn compact_schema_skeleton_parses_cleanly() {
        let text = schema_reference_compact();
        let start = text.find("```toml\n").expect("toml fence") + "```toml\n".len();
        let end = text[start..].find("\n```").expect("closing fence") + start;
        let toml_snippet = &text[start..end];
        let spec = parse_blueprint_toml(toml_snippet).expect("compact skeleton must parse");
        assert_eq!(spec.meta.name, "My Assembly");
        assert_eq!(spec.parts.len(), 1);
        assert_eq!(spec.joints.len(), 1);
        assert_eq!(spec.sequences.len(), 1);
        assert_eq!(spec.constraints.len(), 1);
    }

    #[test]
    fn parse_blueprint_toml_emits_actionable_hints() {
        let bad_motion = r#"
[meta]
name = "Bad"
[[joints]]
id = "j1"
kind = "hinge"
part_ids = ["a"]
pivot = [0, 0, 0]
axis = [1, 0, 0]
range = [0, 90]
motion_profile = "ease_in_out"
"#;
        let err = parse_blueprint_toml(bad_motion).unwrap_err().to_string();
        assert!(err.contains("ping_pong | momentary"), "got: {err}");

        let bad_constraint = r#"
[meta]
name = "Bad"
[[constraints]]
part = "lower_shell"
"#;
        let err = parse_blueprint_toml(bad_constraint).unwrap_err().to_string();
        assert!(err.contains("kind = \"grounded\""), "got: {err}");
    }

    #[test]
    fn sequence_t_start_t_end_aliases_and_sim_float_alias_solve() {
        let toml = r#"
[meta]
name = "Articulated Test"
units = "mm"
[vars]
tilt_lo = -14.0
tilt_hi = 18.0
[[parts]]
id = "base"
shape = "cylinder"
pos = [0, 5, 0]
size = [60, 10, 60]
[[parts]]
id = "arm"
shape = "box"
pos = [0, 35, 0]
size = [10, 50, 10]
[[joints]]
id = "arm_tilt"
kind = "hinge"
part_ids = ["arm"]
pivot = [0, 10, 0]
axis = [0, 0, 1]
range = ["tilt_lo", "tilt_hi"]
[[sequences]]
id = "demo"
label = "Demo"
duration_s = 3.0
[[sequences.steps]]
joint = "arm_tilt"
t_start = 0.5
t_end = 1.75
from = 0.0
to = "tilt_hi"
[sim]
[[sim.vars]]
id = "countdown_s"
kind = "float"
initial = 60.0
"#;
        let spec = parse_blueprint_toml(toml).expect("parse aliases");
        assert_eq!(spec.sim.as_ref().unwrap().vars[0].kind, SimVarKind::Number);
        let solved = crate::solve::solve_blueprint(&spec).expect("solve");
        let step = &solved.sequences[0].steps[0];
        assert!((step.start_s - 0.5).abs() < 1e-6);
        assert!((step.duration_s - 1.25).abs() < 1e-6);
        assert!((solved.joints[0].range[0] - (-14.0)).abs() < 1e-6);
        assert!((solved.joints[0].range[1] - 18.0).abs() < 1e-6);
    }

    #[test]
    fn all_builtin_blueprint_templates_parse_and_solve_cleanly() {
        let list = list_blueprint_templates();
        assert!(list.len() >= 5);
        for info in &list {
            for minimal in [false, true] {
                let raw = blueprint_template(info.id, minimal).expect("template exists");
                if minimal {
                    assert!(
                        !raw.lines().any(|l| l.trim_start().starts_with('#')),
                        "minimal template {} should strip comments",
                        info.id
                    );
                }
                let spec = parse_blueprint_toml(&raw)
                    .unwrap_or_else(|e| panic!("template {} (minimal={minimal}) failed parse: {e}", info.id));
                let solved = crate::solve::solve_blueprint(&spec)
                    .unwrap_or_else(|e| panic!("template {} (minimal={minimal}) failed solve: {e}", info.id));
                assert!(
                    !solved.parts.is_empty(),
                    "template {} should contain solved parts",
                    info.id
                );
            }
        }
    }

    #[test]
    fn filtered_schema_supports_list_fields_and_search() {
        let listed = schema_reference_filtered(&[], None, true);
        let secs = listed["sections"].as_array().expect("sections array");
        assert!(secs.iter().any(|v| v == "enums"));
        assert!(secs.iter().any(|v| v == "templates"));

        let scoped = schema_reference_filtered(&["enums.joint_kind".into(), "constraint_fields.grounded".into()], None, false);
        assert!(scoped["fields"]["enums.joint_kind"].is_array());
        assert!(scoped["fields"]["constraint_fields.grounded"].is_array());

        let found = schema_reference_filtered(&[], Some("hinge"), false);
        assert!(found["match_count"].as_u64().unwrap_or(0) >= 1);
    }
}
