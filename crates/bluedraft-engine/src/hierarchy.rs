use crate::schema::{
    BlueprintSpec, ConstraintSpec, DetailLevel, EnvelopeSpec, ExprOrNum, MetaSpec, PartRole,
    PartSpec, PortSpec, Provenance, VarDetail, VarInput,
};
use crate::solve::{solve_blueprint, SolvedBlueprint};
use anyhow::{anyhow, bail, Context, Result};
use glam::{DMat3, DQuat, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChildContractCheck {
    pub part_id: String,
    pub child_path: String,
    pub child_passed: bool,
    pub fits_parent_envelope: bool,
    pub envelope_slack: [f64; 3], // [dx, dy, dz] >= 0 means fits!
    pub parent_mass_est_g: f64,
    pub child_actual_mass_g: f64,
    pub port_mismatches: Vec<String>,
    pub nested_children: Vec<ChildContractCheck>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecursiveSolveReport {
    pub root_name: String,
    pub root_path: String,
    pub units: String,
    pub root_passed: bool,
    pub all_passed: bool,
    pub total_blueprints_solved: usize,
    pub rolled_up_mass_g: f64,
    pub root_fail_count: usize,
    pub children: Vec<ChildContractCheck>,
    pub contract_errors: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssembleReport {
    pub root_spec: String,
    pub root_glb: String,
    pub output_glb: String,
    pub children_mounted: Vec<MountedChild>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub proxies_synthesized: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_depth_applied: Option<u32>,
    pub total_nodes: usize,
    pub total_meshes: usize,
    pub total_materials: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MountedChild {
    pub part_id: String,
    pub glb_path: String,
    pub mount_translation_m: [f64; 3],
    pub mirrored: Option<String>,
    pub nodes_added: usize,
}

pub fn load_spec_file(path: &Path) -> Result<BlueprintSpec> {
    let raw =
        std::fs::read_to_string(path).with_context(|| format!("reading blueprint {:?}", path))?;
    if path.extension().and_then(|s| s.to_str()) == Some("json") {
        Ok(serde_json::from_str(&raw)?)
    } else {
        crate::schema::parse_blueprint_toml(&raw)
            .with_context(|| format!("parsing blueprint {:?}", path))
    }
}

// A signed orthogonal frame. Keep reflections in the matrix across
// generations. A componentwise product loses them across rotated frames.
fn basis(part: &crate::solve::SolvedPart) -> DMat3 {
    let [a, b, c] = part.rot_deg.map(f64::to_radians);
    let mut rot = DMat3::from_quat(DQuat::from_euler(glam::EulerRot::XYZ, a, b, c));
    match part.mirror_axis.as_deref() {
        Some("x") => rot.x_axis *= -1.,
        Some("y") => rot.y_axis *= -1.,
        Some("z") => rot.z_axis *= -1.,
        _ => {}
    }
    rot
}

fn instance_id(used: &mut BTreeSet<String>, path: &str, id: &str) -> String {
    if used.insert(id.into()) {
        return id.into();
    }
    let mut name = format!("{path}/{id}");
    while !used.insert(name.clone()) {
        name.insert(0, '/');
    }
    name
}

/// Stamp out a Russian-doll child blueprint from a parent's part slot (`part_id`).
/// Locks the child's outer `envelope` to the parent's exact solved slot dimensions,
/// inherits any parent `ports` attached to `part_id` (shifted into child-local bottom-centered coords),
/// and optionally marks the parent part as `detail_level = "expanded"` with `sub_blueprint`.
pub fn spawn_child_blueprint(
    parent_spec: &BlueprintSpec,
    parent_path: &Path,
    part_id: &str,
    child_out_path: &Path,
) -> Result<(BlueprintSpec, BlueprintSpec)> {
    let solved = solve_blueprint(parent_spec)?;
    let part = solved
        .parts
        .iter()
        .find(|p| p.id == part_id)
        .ok_or_else(|| anyhow!("part {part_id:?} not found in {:?}", parent_path))?;

    let w = round3(part.size[0]);
    let h = round3(part.size[1]);
    let d = round3(part.size[2]);
    let wall = match solved.units {
        crate::schema::Units::Mm => (w.min(h).min(d) * 0.06).clamp(1.2, 3.0),
        crate::schema::Units::Cm => (w.min(h).min(d) * 0.06).clamp(0.12, 0.30),
        crate::schema::Units::M => (w.min(h).min(d) * 0.05).clamp(0.02, 0.20),
    };
    let wall = round3(wall);

    // Child local frame: centered X=0, Z=0, grounded Y=0..h
    let child_origin_in_parent =
        DVec3::new(part.pos[0], part.pos[1] - part.size[1] * 0.5, part.pos[2]);

    let mut inherited_ports = Vec::new();
    for pt in &solved.ports {
        if pt.part_id.as_deref() == Some(part_id) {
            let rel =
                basis(part).transpose() * (DVec3::from_array(pt.pos) - child_origin_in_parent);
            inherited_ports.push(PortSpec {
                id: pt.id.clone(),
                kind: pt.kind.clone(),
                pos: [
                    ExprOrNum::Num(round3(rel.x)),
                    ExprOrNum::Num(round3(rel.y)),
                    ExprOrNum::Num(round3(rel.z)),
                ],
                normal: (basis(part).transpose() * DVec3::from_array(pt.normal)).to_array(),
                size: [
                    ExprOrNum::Num(round3(pt.size[0])),
                    ExprOrNum::Num(round3(pt.size[1])),
                    ExprOrNum::Num(round3(pt.size[2])),
                ],
                part_id: Some(format!("{part_id}_shell")),
                partner_port: pt.partner_port.clone(),
                tolerance: pt.tolerance,
            });
        }
    }

    let mut vars = BTreeMap::new();
    vars.insert(
        "W".to_string(),
        VarInput::Detailed(VarDetail {
            expr: Some(format!("{w}")),
            initial: None,
            min: None,
            max: None,
            provenance: Provenance::Measured,
            note: Some(format!("Inherited from parent {}.{}", solved.name, part_id)),
        }),
    );
    vars.insert(
        "H".to_string(),
        VarInput::Detailed(VarDetail {
            expr: Some(format!("{h}")),
            initial: None,
            min: None,
            max: None,
            provenance: Provenance::Measured,
            note: Some(format!("Inherited from parent {}.{}", solved.name, part_id)),
        }),
    );
    vars.insert(
        "D".to_string(),
        VarInput::Detailed(VarDetail {
            expr: Some(format!("{d}")),
            initial: None,
            min: None,
            max: None,
            provenance: Provenance::Measured,
            note: Some(format!("Inherited from parent {}.{}", solved.name, part_id)),
        }),
    );
    vars.insert(
        "wall_t".to_string(),
        VarInput::Detailed(VarDetail {
            expr: Some(format!("{wall}")),
            initial: None,
            min: None,
            max: None,
            provenance: Provenance::Inferred,
            note: Some("Child structural wall thickness".to_string()),
        }),
    );

    let parent_rel = parent_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("parent.bp.toml")
        .to_string();

    let child_spec = BlueprintSpec {
        meta: MetaSpec {
            name: format!("{}_{}", solved.name, part_id),
            category: solved.category.clone(),
            units: solved.units,
            description: format!(
                "Russian-doll child blueprint for '{}' inside '{}' (max envelope {}x{}x{} {})",
                part.label,
                solved.name,
                w,
                h,
                d,
                solved.units.label()
            ),
            budget: parent_spec.meta.budget.clone(),
            evidence: None,
        },
        envelope: EnvelopeSpec {
            implicit: false,
            source: None,
            shape: "box".to_string(),
            width: ExprOrNum::Expr("W".to_string()),
            height: ExprOrNum::Expr("H".to_string()),
            depth: ExprOrNum::Expr("D".to_string()),
            corner_radius: ExprOrNum::Num(round3(part.corner_radius)),
            wall_thickness: ExprOrNum::Expr("wall_t".to_string()),
            parting_y: None,
            origin: [
                ExprOrNum::Num(0.0),
                ExprOrNum::Num(0.0),
                ExprOrNum::Num(0.0),
            ],
            loft_stations: Vec::new(),
            parent_blueprint: Some(parent_rel),
            parent_part_id: Some(part_id.to_string()),
        },
        vars,
        ports: inherited_ports,
        parts: vec![PartSpec {
            id: format!("{part_id}_body"),
            label: part.label.clone(),
            role: PartRole::ShellOuter,
            layer: part.layer.clone(),
            detail_level: DetailLevel::Shell,
            sub_blueprint: None,
            sub_glb: None,
            ecad_source: None,
            mount_port: None,
            mirror_axis: None,
            standard: part.standard.clone(),
            shape: part.shape,
            pos: [
                ExprOrNum::Num(0.0),
                ExprOrNum::Expr("H * 0.5".to_string()),
                ExprOrNum::Num(0.0),
            ],
            size: Some([
                ExprOrNum::Expr("W".to_string()),
                ExprOrNum::Expr("H".to_string()),
                ExprOrNum::Expr("D".to_string()),
            ]),
            corner_radius: Some(ExprOrNum::Num(round3(part.corner_radius))),
            rot_deg: [0.0; 3],
            material_class: Some(part.material_class),
            color: part.color.clone(),
            density_g_cm3: Some(part.density_g_cm3),
            fill_factor: Some(part.fill_factor),
            explode_vec: [0.0, 0.0, 0.0],
            parent: None,
            mesh_patterns: vec![format!("*{part_id}*")],
            provenance: Provenance::Measured,
            inside_envelope: Some(false),
            min_bevel: part.min_bevel,
        }],
        joints: Vec::new(),
        sequences: Vec::new(),
        constraints: vec![ConstraintSpec::Grounded {
            part: format!("{part_id}_body"),
            tolerance: 0.05,
        }],
        material_rules: Vec::new(),
        contours: BTreeMap::new(),
        sketches: Vec::new(),
        sim: None,
        build: None,
        lighting: None,
        landmarks: Vec::new(),
        zones: Vec::new(),
        coat: None,
        layout: None,
        mechanics: None,
    };

    // Prepare updated parent spec pointing at child
    let mut updated_parent = parent_spec.clone();
    let rel_child = path_relative_to(
        parent_path.parent().unwrap_or(Path::new(".")),
        child_out_path,
    );
    if let Some(p_entry) = updated_parent.parts.iter_mut().find(|p| p.id == part_id) {
        p_entry.detail_level = DetailLevel::Expanded;
        p_entry.sub_blueprint = Some(rel_child);
    }

    Ok((child_spec, updated_parent))
}

/// Emit a self-contained Markdown sculpting brief (`<child>.brief.md`) designed to hand directly
/// to a parallel subagent (`invoke_subagent`) so each Russian-doll child blueprint can be sculpted
/// and compiled into a watertight `.glb` concurrently without reading parent code.
pub fn emit_child_sculpt_brief(child: &BlueprintSpec, child_path: &Path) -> Result<String> {
    let solved = solve_blueprint(child)?;
    let u = solved.units.label();
    let w = solved.envelope.width;
    let h = solved.envelope.height;
    let d = solved.envelope.depth;
    let stem = child_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("child");
    let clean_stem = stem.strip_suffix(".bp").unwrap_or(stem);
    let dir = child_path
        .parent()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| ".".to_string());
    let sculta_path = format!("{dir}/{clean_stem}.sculta");
    let glb_path = format!("{dir}/{clean_stem}.glb");

    let mut md = String::new();
    md.push_str(&format!(
        "# Parallel Subagent Sculpt Brief — `{}`\n\n",
        child.meta.name
    ));
    md.push_str(&format!(
        "- **Child Blueprint:** `{}`\n",
        child_path.display()
    ));
    if let (Some(pb), Some(pid)) = (
        &child.envelope.parent_blueprint,
        &child.envelope.parent_part_id,
    ) {
        md.push_str(&format!("- **Parent Contract:** `{pb}` → slot `{pid}`\n"));
    }
    md.push_str(&format!("- **Target Sculta Script:** `{sculta_path}`\n"));
    md.push_str(&format!("- **Target Watertight GLB:** `{glb_path}`\n\n"));

    md.push_str("## 1. Locked Envelope Contract (DO NOT OVERFLOW)\n");
    md.push_str(&format!(
        "- **Size (`W × H × D`):** `{w:.2} × {h:.2} × {d:.2} {u}`\n"
    ));
    md.push_str(&format!(
        "- **BlueDraft / glTF Y-up Bounds:** `X = [{:.2}, {:.2}]`, `Y = [0.00, {:.2}]`, `Z = [{:.2}, {:.2}]`\n",
        -w * 0.5, w * 0.5, h, -d * 0.5, d * 0.5
    ));
    md.push_str(&format!(
        "- **Sculta Z-up Bounds (`sx=bp_x, sy=-bp_z, sz=bp_y`):** `sx = [{:.2}, {:.2}]`, `sy = [{:.2}, {:.2}]`, `sz = [0.00, {:.2}]`\n",
        -w * 0.5, w * 0.5, -d * 0.5, d * 0.5, h
    ));
    md.push_str("- Ground lowest geometry at `sz = 0.0` (mounted automatically by `bluedraft assemble` at parent slot bottom-center).\n\n");

    md.push_str("## 2. Inherited Mating Ports (Exact Coords)\n");
    if solved.ports.is_empty() {
        md.push_str("- None declared.\n\n");
    } else {
        md.push_str(
            "| Port ID | Kind | BlueDraft Y-up `[x, y, z]` | Sculta Z-up `(sx, sy, sz)` | Size |\n",
        );
        md.push_str("| --- | --- | --- | --- | --- |\n");
        for pt in &solved.ports {
            md.push_str(&format!(
                "| `{}` | `{}` | `[{:.2}, {:.2}, {:.2}]` | `({:.2}, {:.2}, {:.2})` | `[{:.1}, {:.1}, {:.1}]` |\n",
                pt.id,
                pt.kind,
                pt.pos[0], pt.pos[1], pt.pos[2],
                pt.pos[0], -pt.pos[2], pt.pos[1],
                pt.size[0], pt.size[1], pt.size[2]
            ));
        }
        md.push('\n');
    }

    md.push_str("## 3. Sculta 0.4.6 Exact Syntax Card (ZERO-RETRY GUARDRAILS)\n");
    md.push_str(&format!("- Start file with `units(\"{u}\")`.\n"));
    md.push_str("- Comments use `#` ONLY (NEVER `//`, and keep comments pure ASCII).\n");
    md.push_str("- NO `let` keyword (`W = 64.0`); single-expression `def f(x) = ...` only.\n");
    md.push_str("- Booleans use pipelines ONLY: `a | add(b) | cut(c)` (NEVER `a + b` or `a - b` on solids!).\n");
    md.push_str("- Transforms use `| rot(rx, ry, rz)`, `| move(x, y, z)`, `| mirror(\"x\")` (NEVER `rot_x`/`rot_y`/`mirror_x`!).\n");
    md.push_str(
        "- Loops use `[expr for i in range(N)]` or `| radial(N, axis=\"x\")` (NEVER `0..N`!).\n",
    );
    md.push_str("- Export is AUTOMATIC: every top-level solid NOT starting with `_` is exported (NEVER write `export([...])`! Prefix intermediate helpers with `_`).\n");
    md.push_str("- Polyline sweeps use `tube([(x,y,z), ...], r=..., segs=16)` (NOT `pipe()`, which is a hollow cylinder `pipe(ro, ri, h)`).\n");
    md.push_str("- Pipe every exported solid through `| smooth(36) | unwrap(angle=45, margin=0.01) | mat(\"name\", color=(r,g,b), metallic=..., roughness=...)` (add `| tangents(\"radial\")` on turned cylinders).\n");
    md.push_str("- Ensure all static parts inside this child touch solidly (`CC = 1`, `>= 0.15 mm` overlap/seat where joined) with zero same-facing coplanar overlap (`0 mm²` Z-fighting).\n\n");

    md.push_str("## 4. Acceptance Gate (Run ONLY These Two Commands Before Replying)\n```bash\n");
    md.push_str(&format!(
        "sculta eval \"{sculta_path}\" --strict --scene --out \"{glb_path}\"\n"
    ));
    md.push_str(&format!(
        "bluedraft solve \"{}\" --strict\n```\n",
        child_path.display()
    ));

    Ok(md)
}

/// Recursively solve a blueprint tree, verifying Parent <-> Child envelope containment & port
/// contracts, and rolling up actual child masses to the root assembly.
/// Strictly honors each part's `detail_level == Expanded` (skipping `proxy` or `shell` branches).
pub fn solve_recursive(root_path: &Path) -> Result<RecursiveSolveReport> {
    solve_recursive_at_depth(root_path, None)
}

/// Same as `solve_recursive`, optionally capped to `max_depth` (`Some(0)` = root only, `Some(1)` = root + L1 children).
pub fn solve_recursive_at_depth(
    root_path: &Path,
    max_depth: Option<u32>,
) -> Result<RecursiveSolveReport> {
    let mut visited = BTreeSet::new();
    let mut total_solved = 0usize;
    let mut contract_errors = Vec::new();

    let (root_solved, children, rolled_mass) = solve_node_rec(
        root_path,
        0,
        max_depth,
        &mut visited,
        &mut total_solved,
        &mut contract_errors,
    )?;

    let all_children_ok = children.iter().all(check_tree_ok);
    let all_passed = root_solved.passed && all_children_ok && contract_errors.is_empty();

    Ok(RecursiveSolveReport {
        root_name: root_solved.name,
        root_path: root_path.display().to_string(),
        units: root_solved.units.label().to_string(),
        root_passed: root_solved.passed,
        all_passed,
        total_blueprints_solved: total_solved,
        rolled_up_mass_g: round3(rolled_mass),
        root_fail_count: root_solved.fail_count,
        children,
        contract_errors,
    })
}

fn check_tree_ok(c: &ChildContractCheck) -> bool {
    c.child_passed
        && c.fits_parent_envelope
        && c.port_mismatches.is_empty()
        && c.nested_children.iter().all(check_tree_ok)
}

fn solve_node_rec(
    spec_path: &Path,
    current_depth: u32,
    max_depth: Option<u32>,
    visited: &mut BTreeSet<PathBuf>,
    total_solved: &mut usize,
    contract_errors: &mut Vec<String>,
) -> Result<(SolvedBlueprint, Vec<ChildContractCheck>, f64)> {
    let canon = std::fs::canonicalize(spec_path).unwrap_or_else(|_| spec_path.to_path_buf());
    if !visited.insert(canon.clone()) {
        bail!("cyclic sub_blueprint reference detected at {:?}", spec_path);
    }

    let spec = load_spec_file(spec_path)?;
    let solved = solve_blueprint(&spec)?;
    *total_solved += 1;

    let base_dir = spec_path.parent().unwrap_or(Path::new("."));
    let mut child_checks = Vec::new();
    let mut rolled_mass = solved.mass_balance.total_mass_g;

    let allow_recurse = max_depth.map(|md| current_depth < md).unwrap_or(true);
    for part in &solved.parts {
        if !allow_recurse || part.detail_level != DetailLevel::Expanded {
            continue;
        }
        let Some(sub_rel) = &part.sub_blueprint else {
            continue;
        };
        let child_path = base_dir.join(sub_rel);
        let mut child_vis = visited.clone();
        let (child_solved, nested, child_mass) = solve_node_rec(
            &child_path,
            current_depth + 1,
            max_depth,
            &mut child_vis,
            total_solved,
            contract_errors,
        )?;

        // Convert child envelope dimensions into parent units if units differ
        let unit_scale = child_solved.units.to_meters() / solved.units.to_meters();
        let cw = child_solved.envelope.width * unit_scale;
        let ch = child_solved.envelope.height * unit_scale;
        let cd = child_solved.envelope.depth * unit_scale;

        let tol = match solved.units {
            crate::schema::Units::Mm => 0.15,
            crate::schema::Units::Cm => 0.015,
            crate::schema::Units::M => 0.002,
        };
        let slack = [
            round3(part.size[0] - cw),
            round3(part.size[1] - ch),
            round3(part.size[2] - cd),
        ];
        let fits = slack[0] >= -tol && slack[1] >= -tol && slack[2] >= -tol;
        if !fits {
            contract_errors.push(format!(
                "child '{}' ({:.2}x{:.2}x{:.2}) overflows parent slot '{}' ({:.2}x{:.2}x{:.2}) slack={:?}",
                child_solved.name, cw, ch, cd, part.id, part.size[0], part.size[1], part.size[2], slack
            ));
        }

        // Verify inherited port contracts in parent coordinates
        let mut port_mismatches = Vec::new();
        let child_origin = DVec3::new(part.pos[0], part.pos[1] - part.size[1] * 0.5, part.pos[2]);
        let declared_child = load_spec_file(&child_path)?
            .envelope
            .parent_part_id
            .is_some();
        for p_port in solved
            .ports
            .iter()
            .filter(|pt| pt.part_id.as_deref() == Some(part.id.as_str()))
        {
            if let Some(c_port) = child_solved.ports.iter().find(|cp| cp.id == p_port.id) {
                let c_world =
                    child_origin + basis(part) * DVec3::from_array(c_port.pos) * unit_scale;
                let dist = c_world.distance(DVec3::from_array(p_port.pos));
                let aligned = (basis(part) * DVec3::from_array(c_port.normal))
                    .normalize_or_zero()
                    .dot(DVec3::from_array(p_port.normal).normalize_or_zero())
                    > 0.999;
                if c_port
                    .size
                    .iter()
                    .zip(p_port.size.iter())
                    .any(|(c, p)| (c * unit_scale - p).abs() > p_port.tolerance + 1e-4)
                {
                    let reason = format!("port {} on {} changed size", p_port.id, part.id);
                    contract_errors.push(reason.clone());
                    port_mismatches.push(reason);
                }
                if !aligned || c_port.kind != p_port.kind {
                    let reason = format!(
                        "port {} on {} changed direction or kind",
                        p_port.id, part.id
                    );
                    contract_errors.push(reason.clone());
                    port_mismatches.push(reason);
                }
                if dist > p_port.tolerance + 1e-4 {
                    let msg = format!(
                        "port '{}' mismatch on child '{}': offset {:.3} > tol {:.3}",
                        p_port.id, part.id, dist, p_port.tolerance
                    );
                    contract_errors.push(msg.clone());
                    port_mismatches.push(msg);
                }
            } else if part.mount_port.as_ref() == Some(&p_port.id) || declared_child {
                let reason = format!("missing inherited port {} on {}", p_port.id, part.id);
                contract_errors.push(reason.clone());
                port_mismatches.push(reason);
            }
        }

        // Replace proxy mass estimate with rolled-up actual child mass
        rolled_mass = rolled_mass - part.mass_g + child_mass;

        child_checks.push(ChildContractCheck {
            part_id: part.id.clone(),
            child_path: child_path.display().to_string(),
            child_passed: child_solved.passed,
            fits_parent_envelope: fits,
            envelope_slack: slack,
            parent_mass_est_g: part.mass_g,
            child_actual_mass_g: round3(child_mass),
            port_mismatches,
            nested_children: nested,
        });
    }

    visited.remove(&canon);
    Ok((solved, child_checks, rolled_mass))
}

/// Solve a root blueprint AND recursively roll up all actively-expanded L1/L2 `sub_blueprint`
/// leaf parts and joints into the root `SolvedBlueprint` (transforming child local coordinates,
/// pivots & axes into root world space and tagging each part/joint with its Russian-doll `depth`).
pub fn solve_blueprint_tree(root_path: &Path) -> Result<SolvedBlueprint> {
    solve_blueprint_tree_at_depth(root_path, None)
}

/// Depth-bounded Russian-doll tree solver:
/// - Strictly honors `part.detail_level == DetailLevel::Expanded` (parts set to `proxy` or `shell` stay collapsed even if `sub_blueprint` is configured).
/// - When `max_depth` is `Some(d)`, stops expanding at depth `d` and marks capped `Expanded` parent slots as effective `DetailLevel::Proxy` so `assemble` can synthesize clean stand-in geometry.
pub fn solve_blueprint_tree_at_depth(
    root_path: &Path,
    max_depth: Option<u32>,
) -> Result<SolvedBlueprint> {
    let root_spec = load_spec_file(root_path)?;
    let mut root_solved = solve_blueprint(&root_spec)?;
    let root_units = root_solved.units;

    let mut visited = BTreeSet::new();
    let canon = std::fs::canonicalize(root_path).unwrap_or_else(|_| root_path.to_path_buf());
    visited.insert(canon);

    let mut rolled_parts = Vec::new();
    let mut expanded_slots = BTreeMap::new();
    let mut rolled_joints = Vec::new();
    let mut rolled_mates = Vec::new();
    let mut rolled_mate_constraints = Vec::new();
    let mut child_spec_hashes: Vec<(String, String, bool)> = Vec::new();
    let mut rolled_sim = root_solved.sim.clone().unwrap_or_default();
    let mut existing_part_ids: BTreeSet<String> =
        root_solved.parts.iter().map(|p| p.id.clone()).collect();
    let mut existing_joint_ids: BTreeSet<String> =
        root_solved.joints.iter().map(|j| j.id.clone()).collect();
    let mut existing_mate_ids: BTreeSet<String> =
        root_solved.mates.iter().map(|m| m.id.clone()).collect();

    let base_dir = root_path.parent().unwrap_or(Path::new("."));
    let allow_depth_1 = max_depth.map(|md| 0 < md).unwrap_or(true);
    let mut active_max_depth = 0u32;

    for idx in 0..root_solved.parts.len() {
        let part_snapshot = root_solved.parts[idx].clone();
        if part_snapshot.detail_level != DetailLevel::Expanded {
            continue;
        }
        let Some(sub_rel) = &part_snapshot.sub_blueprint else {
            continue;
        };
        if !allow_depth_1 {
            // Depth-capped: turn this expanded slot into a clean Proxy stand-in for L0 builds!
            root_solved.parts[idx].detail_level = DetailLevel::Proxy;
            root_solved.parts[idx].mesh_patterns = vec![part_snapshot.id.clone()];
            child_spec_hashes.push((
                part_snapshot.instance_path.clone(),
                format!("depth_limited:{sub_rel}"),
                true,
            ));
            // Fail closed if the capped expanded child declares typed mates or is unavailable!
            let child_path = base_dir.join(sub_rel);
            let child_has_mates = if child_path.is_file() {
                load_spec_file(&child_path)
                    .map(|cs| {
                        cs.constraints.iter().any(|c| {
                            matches!(
                                c,
                                ConstraintSpec::PegSocket(_) | ConstraintSpec::SeatFace(_)
                            )
                        })
                    })
                    .unwrap_or(true)
            } else {
                true
            };
            let root_mate_touches_slot = root_solved
                .mates
                .iter()
                .any(|m| m.receiver_ids.iter().any(|r| r == &part_snapshot.id));
            if child_has_mates || root_mate_touches_slot {
                let cidx = root_solved.constraints.len() + rolled_mate_constraints.len();
                let (cr, pm) = crate::mates::make_depth_limited_proxy_mate(
                    &part_snapshot.id,
                    sub_rel,
                    root_units,
                    cidx,
                );
                rolled_mate_constraints.push(cr);
                rolled_mates.push(pm);
            }
            continue;
        }
        let child_path = base_dir.join(sub_rel);
        if !child_path.is_file() {
            bail!("missing expanded blueprint {:?}", child_path);
        }
        rollup_child_node(
            &child_path,
            &part_snapshot,
            1,
            max_depth,
            &mut active_max_depth,
            DVec3::ZERO,
            DMat3::IDENTITY,
            1.0,
            DVec3::ZERO,
            root_units,
            &mut visited,
            &mut existing_part_ids,
            &mut existing_joint_ids,
            &mut existing_mate_ids,
            &mut rolled_parts,
            &mut rolled_joints,
            &mut root_solved.sweep_requirements,
            &mut rolled_mates,
            &mut rolled_mate_constraints,
            root_solved.constraints.len(),
            &mut child_spec_hashes,
            &mut rolled_sim,
            &mut expanded_slots,
            &mut root_solved.mesh_material_classes,
        )?;
        // Retain the slot as an addressable envelope, without counting both
        // the proxy estimate and the parts that have replaced it.
        root_solved.parts[idx].mass_g = 0.0;
    }

    let root_count = root_solved.parts.len();
    root_solved.parts.extend(rolled_parts);
    root_solved.joints.extend(rolled_joints);
    if !rolled_mates.is_empty() {
        root_solved.mates.extend(rolled_mates);
    }
    if !rolled_mate_constraints.is_empty() {
        root_solved.constraints.extend(rolled_mate_constraints);
        root_solved.fail_count = root_solved.constraints.iter().filter(|c| !c.passed).count();
        root_solved.passed = root_solved.fail_count == 0;
    }
    // Bind root `spec_hash` to the full ordered child spec tree whenever typed mates are
    // present (including root-only mates with expanded obstacle children), while keeping
    // mate-free legacy hierarchies byte-identical.
    if !root_solved.mates.is_empty() && !child_spec_hashes.is_empty() {
        child_spec_hashes.sort();
        root_solved.spec_hash =
            combine_hierarchy_spec_hash(&root_solved.spec_hash, &child_spec_hashes);
    }
    if !expanded_slots.is_empty() {
        // Motion of a slot carries every leaf in that instance. Resolve the
        // IDs only for the mass calculation, preserving authored joint links.
        let mut mass_joints = root_solved.joints.clone();
        let leaves = &root_solved.parts[root_count..];
        for joint in &mut mass_joints {
            for id in std::mem::take(&mut joint.part_ids) {
                if let Some(range) = expanded_slots.get(&id) {
                    joint
                        .part_ids
                        .extend(leaves[range.clone()].iter().map(|part| part.id.clone()));
                } else {
                    joint.part_ids.push(id);
                }
            }
        }
        root_solved.mass_balance = crate::solve::compute_mass_balance(
            &root_solved.parts,
            &mass_joints,
            &root_solved.envelope,
        );
    }
    root_solved.active_max_depth = active_max_depth;
    root_solved.max_depth_applied = max_depth;
    root_solved.sim = if rolled_sim.is_empty() {
        None
    } else {
        Some(rolled_sim)
    };
    Ok(root_solved)
}

#[allow(clippy::too_many_arguments)]
fn rollup_child_node(
    child_path: &Path,
    parent_part: &crate::solve::SolvedPart,
    current_depth: u32,
    max_depth: Option<u32>,
    active_max_depth: &mut u32,
    parent_world_t: DVec3,
    parent_world_q: DMat3,
    parent_world_s: f64,
    parent_explode_acc: DVec3,
    root_units: crate::schema::Units,
    visited: &mut BTreeSet<PathBuf>,
    existing_part_ids: &mut BTreeSet<String>,
    existing_joint_ids: &mut BTreeSet<String>,
    existing_mate_ids: &mut BTreeSet<String>,
    out_parts: &mut Vec<crate::solve::SolvedPart>,
    out_joints: &mut Vec<crate::solve::SolvedJoint>,
    out_sweeps: &mut Vec<crate::solve::SweepRequirement>,
    out_mates: &mut Vec<crate::mates::SolvedMate>,
    out_mate_constraints: &mut Vec<crate::solve::ConstraintResult>,
    root_constraint_base: usize,
    out_child_spec_hashes: &mut Vec<(String, String, bool)>,
    out_sim: &mut crate::schema::SimSpec,
    expanded_slots: &mut BTreeMap<String, std::ops::Range<usize>>,
    out_mesh_classes: &mut BTreeMap<String, crate::schema::MaterialClass>,
) -> Result<()> {
    let first_leaf = out_parts.len();
    let canon = std::fs::canonicalize(child_path).unwrap_or_else(|_| child_path.to_path_buf());
    if !visited.insert(canon.clone()) {
        bail!("cyclic blueprint at {:?}", child_path);
    }

    *active_max_depth = (*active_max_depth).max(current_depth);
    let child_spec = load_spec_file(child_path)?;
    let child_solved = solve_blueprint(&child_spec)?;
    out_child_spec_hashes.push((
        parent_part.instance_path.clone(),
        child_solved.spec_hash.clone(),
        false,
    ));
    let unit_scale = child_solved.units.to_meters() / root_units.to_meters();

    let slot_origin_local = DVec3::new(
        parent_part.pos[0],
        parent_part.pos[1] - parent_part.size[1] * 0.5,
        parent_part.pos[2],
    );
    let child_world_t = parent_world_t + parent_world_q * (slot_origin_local * parent_world_s);
    let child_world_q = parent_world_q * basis(parent_part);
    // This ratio is already relative to the root, never accumulate it.
    let child_world_s = unit_scale;
    let child_explode_base = parent_explode_acc
        + parent_world_q * (DVec3::from_array(parent_part.explode_vec) * parent_world_s);
    let scope = &parent_part.instance_path;
    let part_ids: BTreeMap<_, _> = child_solved
        .parts
        .iter()
        .map(|p| (p.id.clone(), instance_id(existing_part_ids, scope, &p.id)))
        .collect();
    let joint_ids: BTreeMap<_, _> = child_solved
        .joints
        .iter()
        .map(|j| (j.id.clone(), instance_id(existing_joint_ids, scope, &j.id)))
        .collect();
    let map_part = |s: &String| part_ids.get(s).unwrap_or(s).clone();
    let map_joint = |s: &String| joint_ids.get(s).unwrap_or(s).clone();

    // 1. Roll up child leaf parts (world-transformed) & recurse into actively-expanded L2+ children
    let child_dir = child_path.parent().unwrap_or(Path::new("."));
    let allow_deeper = max_depth.map(|md| current_depth < md).unwrap_or(true);
    let scope_prefix = scope.replace('/', "__");
    for (mesh_id, mc) in &child_solved.mesh_material_classes {
        out_mesh_classes.insert(format!("{scope_prefix}__{mesh_id}"), *mc);
    }
    for cp in &child_solved.parts {
        let mut wp = cp.clone();
        wp.instance_path = format!("{scope}/{}", cp.id);
        wp.id = map_part(&cp.id);
        // Match the exact assembly namespace used by merge_child_glb_into_root.
        // Otherwise e.g. *stem* joins every repeated fixture into a single box.
        let prefix = scope.replace('/', "__");
        wp.mesh_patterns = cp
            .mesh_patterns
            .iter()
            .map(|pat| format!("{prefix}__{pat}"))
            .collect();
        if cp.detail_level == DetailLevel::Expanded {
            if let Some(nested_rel) = &cp.sub_blueprint {
                if allow_deeper {
                    let nested_path = child_dir.join(nested_rel);
                    if nested_path.exists() {
                        rollup_child_node(
                            &nested_path,
                            &wp,
                            current_depth + 1,
                            max_depth,
                            active_max_depth,
                            child_world_t,
                            child_world_q,
                            child_world_s,
                            child_explode_base,
                            root_units,
                            visited,
                            existing_part_ids,
                            existing_joint_ids,
                            existing_mate_ids,
                            out_parts,
                            out_joints,
                            out_sweeps,
                            out_mates,
                            out_mate_constraints,
                            root_constraint_base,
                            out_child_spec_hashes,
                            out_sim,
                            expanded_slots,
                            out_mesh_classes,
                        )?;
                        continue;
                    }
                } else {
                    // Nested child depth-capped: record in spec-tree hash and fail closed if it contains typed mates
                    out_child_spec_hashes.push((
                        wp.instance_path.clone(),
                        format!("depth_limited:{nested_rel}"),
                        true,
                    ));
                    let nested_path = child_dir.join(nested_rel);
                    let nested_has_mates = if nested_path.is_file() {
                        load_spec_file(&nested_path)
                            .map(|cs| {
                                cs.constraints.iter().any(|c| {
                                    matches!(
                                        c,
                                        ConstraintSpec::PegSocket(_) | ConstraintSpec::SeatFace(_)
                                    )
                                })
                            })
                            .unwrap_or(true)
                    } else {
                        true
                    };
                    if nested_has_mates {
                        let cidx = root_constraint_base + out_mate_constraints.len();
                        let (cr, pm) = crate::mates::make_depth_limited_proxy_mate(
                            &wp.id,
                            nested_rel,
                            root_units,
                            cidx,
                        );
                        out_mate_constraints.push(cr);
                        out_mates.push(pm);
                    }
                }
            }
        }

        wp.depth = current_depth;
        if cp.detail_level == DetailLevel::Expanded && !allow_deeper {
            wp.detail_level = DetailLevel::Proxy;
        }
        let lp = DVec3::from_array(cp.pos);
        let wp_pos = child_world_t + child_world_q * (lp * child_world_s);
        let ws = DVec3::from_array(cp.size) * child_world_s.abs();
        wp.pos = wp_pos.to_array();
        wp.size = ws.to_array();
        wp.corner_radius *= unit_scale;
        wp.min_bevel = wp.min_bevel.map(|x| x * unit_scale);
        let mut axes = child_world_q * basis(cp);
        wp.mirror_axis = None;
        if axes.determinant() < 0. {
            axes.x_axis *= -1.;
            wp.mirror_axis = Some("x".into());
        }
        let (a, b, c) = DQuat::from_mat3(&axes).to_euler(glam::EulerRot::XYZ);
        wp.rot_deg = [a, b, c].map(f64::to_degrees);
        wp.explode_vec = (child_explode_base
            + child_world_q * (DVec3::from_array(cp.explode_vec) * unit_scale))
            .to_array();
        wp.parent = Some(
            cp.parent
                .as_ref()
                .map(map_part)
                .unwrap_or_else(|| parent_part.id.clone()),
        );
        wp.aabb = wp.transformed_aabb(glam::DMat4::IDENTITY);
        out_parts.push(wp);
    }

    // 2. Roll up child joints & typed mates (transform pivot/axis/datum/units ONCE into root world!)
    for cm in &child_solved.mates {
        let cidx = root_constraint_base + out_mate_constraints.len();
        let wm = crate::mates::transform_mate_for_hierarchy(
            cm,
            scope,
            child_world_t,
            child_world_q,
            child_world_s,
            root_units,
            cidx,
            &map_part,
            existing_mate_ids,
        );
        let child_cr = child_solved
            .constraints
            .get(cm.constraint_index)
            .cloned()
            .unwrap_or_else(|| crate::solve::ConstraintResult {
                index: cidx,
                kind: wm.kind.clone(),
                summary: format!("{}({})", wm.kind, wm.id),
                passed: wm.passed,
                margin: (wm.signed_margin_bp * 1000.0).round() / 1000.0,
                detail: if wm.passed {
                    "ok".to_string()
                } else {
                    format!("failed [{}]", wm.failure_codes.join(", "))
                },
                suggestion: None,
            });
        out_mate_constraints.push(crate::solve::ConstraintResult {
            index: cidx,
            kind: child_cr.kind,
            summary: format!("{} ({})", child_cr.summary, wm.id),
            passed: wm.passed,
            margin: (wm.signed_margin_bp * 1000.0).round() / 1000.0,
            detail: child_cr.detail,
            suggestion: child_cr.suggestion,
        });
        out_mates.push(wm);
    }
    for rule in &child_solved.sweep_requirements {
        out_sweeps.push(crate::solve::SweepRequirement {
            joint: map_joint(&rule.joint),
            obstacles: rule.obstacles.iter().map(map_part).collect(),
            min_gap: rule.min_gap * unit_scale,
        });
    }
    for cj in &child_solved.joints {
        let mut wj = cj.clone();
        wj.id = map_joint(&cj.id);
        wj.part_ids = cj.part_ids.iter().map(map_part).collect();
        wj.obstacles = cj.obstacles.iter().map(map_part).collect();
        wj.parent_joint = cj.parent_joint.as_ref().map(map_joint);
        if let Some(d) = wj.driven_by.as_mut() {
            d.driver = map_joint(&d.driver);
            d.gate_joint = d.gate_joint.as_ref().map(map_joint);
        }
        wj.min_clearance *= unit_scale;
        wj.depth = current_depth;
        let lpiv = DVec3::from_array(cj.pivot);
        let wpiv = child_world_t + child_world_q * (lpiv * child_world_s);
        let laxis = DVec3::from_array(cj.axis);
        let mut waxis = (child_world_q * laxis).normalize_or_zero();
        if waxis.length_squared() < 0.5 {
            waxis = DVec3::X;
        }
        if cj.kind != crate::schema::JointKind::Slide && child_world_q.determinant() < 0. {
            waxis = -waxis;
        }
        wj.pivot = wpiv.to_array();
        wj.axis = [round5(waxis.x), round5(waxis.y), round5(waxis.z)];
        wj.lift = cj.lift * unit_scale;
        wj.min_clearance = cj.min_clearance * unit_scale;
        if let Some(ppr) = cj.pitch_per_rev {
            wj.pitch_per_rev = Some(ppr * unit_scale);
        }
        if cj.kind == crate::schema::JointKind::Slide {
            wj.range = cj.range.map(|v| v * unit_scale);
            wj.initial = cj.initial.map(|v| v * unit_scale);
        }
        out_joints.push(wj);
    }

    // 3. Roll up child declarative `[sim]` specs (transform display pos/normal/up into root world space)
    if let Some(csim) = &child_solved.sim {
        for v in &csim.vars {
            if !out_sim.vars.iter().any(|ev| ev.id == v.id) {
                out_sim.vars.push(v.clone());
            }
        }
        out_sim.rules.extend(csim.rules.iter().cloned());
        for d in &csim.displays {
            if out_sim.displays.iter().any(|ed| ed.id == d.id) {
                continue;
            }
            let mut wd = d.clone();
            wd.target_part = map_part(&d.target_part);
            if let Some(lp) = d.pos {
                let wp = child_world_t + child_world_q * (DVec3::from_array(lp) * child_world_s);
                wd.pos = Some(wp.to_array());
            }
            let wn = (child_world_q * (DVec3::from_array(d.normal))).normalize_or_zero();
            if wn.length_squared() > 0.5 {
                wd.normal = [round5(wn.x), round5(wn.y), round5(wn.z)];
            }
            let wu = (child_world_q * (DVec3::from_array(d.up))).normalize_or_zero();
            if wu.length_squared() > 0.5 {
                wd.up = [round5(wu.x), round5(wu.y), round5(wu.z)];
            }
            wd.size_mm = d.size_mm;
            out_sim.displays.push(wd);
        }
        for ind in &csim.indicators {
            if !out_sim.indicators.iter().any(|ei| ei.id == ind.id) {
                out_sim.indicators.push(ind.clone());
            }
        }
        out_sim.audio.extend(csim.audio.iter().cloned());
        for inp in &csim.inputs {
            if !out_sim.inputs.iter().any(|ei| ei.id == inp.id) {
                out_sim.inputs.push(inp.clone());
            }
        }
        for var in &csim.variants {
            if !out_sim.variants.iter().any(|ev| ev.id == var.id) {
                out_sim.variants.push(var.clone());
            }
        }
    }

    expanded_slots.insert(parent_part.id.clone(), first_leaf..out_parts.len());
    visited.remove(&canon);
    Ok(())
}

fn combine_hierarchy_spec_hash(
    root_spec_hash: &str,
    child_spec_hashes: &[(String, String, bool)],
) -> String {
    // Deterministic 64-bit FNV-1a combining root spec_hash with the full sorted child spec tree.
    let mut h: u64 = 0xcbf29ce484222325;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    feed(b"bd_hierarchy_spec_tree_v1\0");
    feed(root_spec_hash.as_bytes());
    for (scope, chash, depth_limited) in child_spec_hashes {
        feed(b"\0");
        feed(scope.as_bytes());
        feed(b"=");
        feed(chash.as_bytes());
        feed(if *depth_limited { b":dl" } else { b":ex" });
    }
    format!("{h:016x}")
}

/// Pure-Rust binary glTF 2.0 Russian-doll scene assembler:
/// Merges the root `.glb` with independently sculpted child `.glb`s (strictly honoring each part's
/// `detail_level == Expanded`), optionally capping recursion at `max_depth`, and auto-synthesizing
/// watertight translucent engineering proxy meshes for `DetailLevel::Proxy` (or depth-capped) slots.
pub fn assemble_glbs(
    root_spec_path: &Path,
    root_glb_path: &Path,
    child_overrides: &BTreeMap<String, PathBuf>,
    output_glb: &Path,
) -> Result<AssembleReport> {
    assemble_glbs_at_depth(
        root_spec_path,
        root_glb_path,
        child_overrides,
        output_glb,
        None,
        true,
    )
}

pub fn assemble_glbs_at_depth(
    root_spec_path: &Path,
    root_glb_path: &Path,
    child_overrides: &BTreeMap<String, PathBuf>,
    output_glb: &Path,
    max_depth: Option<u32>,
    emit_proxies: bool,
) -> Result<AssembleReport> {
    solve_blueprint_tree_at_depth(root_spec_path, max_depth)?;
    let spec = load_spec_file(root_spec_path)?;
    let solved = solve_blueprint(&spec)?;
    let base_dir = root_spec_path.parent().unwrap_or(Path::new("."));
    let scale_to_m = solved.units.to_meters();

    let (mut root_json, mut root_bin) = if root_glb_path == root_spec_path {
        crate::forms::empty_source(&spec)?
    } else {
        read_glb_raw(root_glb_path)?
    };
    crate::forms::apply(&spec, &mut root_json, &mut root_bin)?;
    ensure_glb_arrays(&mut root_json);

    let existing_node_names: Vec<String> = root_json["nodes"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|n| {
                    n.get("name")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string())
                })
                .collect()
        })
        .unwrap_or_default();

    let mut mounted = Vec::new();
    let mut proxies_synthesized = Vec::new();
    let allow_children = max_depth.map(|md| 0 < md).unwrap_or(true);
    let next_max_depth = max_depth.map(|md| md.saturating_sub(1));

    for part in &solved.parts {
        let should_mount_child = (part.detail_level == DetailLevel::Expanded
            || (part.detail_level != DetailLevel::Proxy && part.ecad_source.is_some()))
            && allow_children;
        let is_effective_proxy = part.detail_level == DetailLevel::Proxy
            || (part.detail_level == DetailLevel::Expanded && !allow_children);

        if should_mount_child {
            // Determine if this part has a child GLB to mount (prefer routed ECAD GLB when `ecad_source` is declared!)
            let ecad_glb_cand = part.ecad_source.as_ref().and_then(|_| {
                let p1 = base_dir
                    .join("ecad")
                    .join(&part.id)
                    .join("routed_board.glb");
                if p1.exists() {
                    Some(p1)
                } else {
                    None
                }
            });
            let child_glb_opt: Option<PathBuf> = child_overrides
                .get(&part.id)
                .cloned()
                .or(ecad_glb_cand)
                .or_else(|| part.sub_glb.as_ref().map(|s| base_dir.join(s)))
                .or_else(|| {
                    part.sub_blueprint.as_ref().and_then(|sb| {
                        let bp_p = base_dir.join(sb);
                        let stem = bp_p.file_stem()?.to_str()?;
                        let clean_stem = stem.strip_suffix(".bp").unwrap_or(stem);
                        let cand1 = bp_p.parent()?.join(format!("{clean_stem}.glb"));
                        if cand1.exists() {
                            return Some(cand1);
                        }
                        let cand2 = bp_p.parent()?.join(format!("{stem}.glb"));
                        if cand2.exists() {
                            Some(cand2)
                        } else if load_spec_file(&bp_p).is_ok_and(|s| crate::forms::standalone(&s))
                        {
                            Some(bp_p)
                        } else {
                            None
                        }
                    })
                });

            if let Some(child_glb) = child_glb_opt {
                if !child_glb.exists() {
                    bail!(
                        "child GLB {:?} for part {:?} does not exist",
                        child_glb,
                        part.id
                    );
                }

                let (mut child_json, mut child_bin) = if part.sub_glb.is_none()
                    && part
                        .sub_blueprint
                        .as_ref()
                        .is_some_and(|f| base_dir.join(f) == child_glb)
                {
                    crate::forms::empty_source(&load_spec_file(&child_glb)?)?
                } else {
                    read_glb_raw(&child_glb)?
                };

                // If this child blueprint itself has expanded grandchildren with GLBs (and depth allows), compose them recursively first!
                if let Some(sb) = &part.sub_blueprint {
                    let child_spec_path = base_dir.join(sb);
                    if child_spec_path.exists() {
                        if let Ok(child_spec) = load_spec_file(&child_spec_path) {
                            let has_nested = child_spec.parts.iter().any(|gp| {
                                gp.detail_level == DetailLevel::Proxy
                                    || (gp.detail_level == DetailLevel::Expanded
                                        && (gp.sub_glb.is_some() || gp.sub_blueprint.is_some()))
                            });
                            if has_nested {
                                let scratch = std::env::temp_dir().join(format!(
                                    "bd-nested-{}-{}",
                                    std::process::id(),
                                    std::time::SystemTime::now()
                                        .duration_since(std::time::UNIX_EPOCH)?
                                        .as_nanos()
                                ));
                                std::fs::create_dir(&scratch)?;
                                let tmp = scratch.join("assembled.glb");
                                let result = assemble_glbs_at_depth(
                                    &child_spec_path,
                                    &child_glb,
                                    child_overrides,
                                    &tmp,
                                    next_max_depth,
                                    emit_proxies,
                                )
                                .and_then(|_| read_glb_raw(&tmp));
                                let _ = std::fs::remove_file(tmp);
                                let _ = std::fs::remove_dir(scratch);
                                (child_json, child_bin) = result?;
                            } else {
                                // Nested assembly already applied its own forms at the root.
                                crate::forms::apply(&child_spec, &mut child_json, &mut child_bin)?;
                            }
                        }
                    }
                }

                // If child GLB is already normalized into exact BlueDraft world meters (e.g. `bluedraft-ecad`),
                // mount at identity; otherwise mount child bottom-center (0, 0, 0) at parent slot bottom-center.
                let is_world_frame = child_json
                    .pointer("/asset/extras/bluedraft_ecad_world_frame")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let (mount_t, q, mirror_s) = if is_world_frame {
                    (DVec3::ZERO, DQuat::IDENTITY, [1.0_f64, 1.0, 1.0])
                } else {
                    let mt = DVec3::new(part.pos[0], part.pos[1] - part.size[1] * 0.5, part.pos[2])
                        * scale_to_m;
                    let mq = DQuat::from_euler(
                        glam::EulerRot::XYZ,
                        part.rot_deg[0].to_radians(),
                        part.rot_deg[1].to_radians(),
                        part.rot_deg[2].to_radians(),
                    );
                    let ms = match part.mirror_axis.as_deref() {
                        Some("x") | Some("X") => [-1.0_f64, 1.0, 1.0],
                        Some("y") | Some("Y") => [1.0, -1.0, 1.0],
                        Some("z") | Some("Z") => [1.0, 1.0, -1.0],
                        _ => [1.0, 1.0, 1.0],
                    };
                    (mt, mq, ms)
                };

                let nodes_added = merge_child_glb_into_root(
                    &mut root_json,
                    &mut root_bin,
                    &child_json,
                    &child_bin,
                    &part.id,
                    mount_t,
                    q,
                    mirror_s,
                )?;

                mounted.push(MountedChild {
                    part_id: part.id.clone(),
                    glb_path: child_glb.display().to_string(),
                    mount_translation_m: [round5(mount_t.x), round5(mount_t.y), round5(mount_t.z)],
                    mirrored: part.mirror_axis.clone(),
                    nodes_added,
                });
                continue;
            }
        }

        // Synthesize a clean watertight translucent engineering proxy mesh for Proxy (or depth-capped) parts
        // whenever no sculpted mesh matching this part already exists in `root_glb`!
        if emit_proxies && is_effective_proxy {
            let already_present = existing_node_names.iter().any(|nn| {
                nn == &part.id
                    || part
                        .mesh_patterns
                        .iter()
                        .any(|pat| crate::mesh::glob_matches(pat, nn))
            });
            if !already_present {
                inject_proxy_mesh_into_glb(&mut root_json, &mut root_bin, part, scale_to_m);
                proxies_synthesized.push(part.id.clone());
            }
        }
    }

    write_glb_raw(output_glb, &mut root_json, &mut root_bin)?;

    Ok(AssembleReport {
        root_spec: root_spec_path.display().to_string(),
        root_glb: root_glb_path.display().to_string(),
        output_glb: output_glb.display().to_string(),
        children_mounted: mounted,
        proxies_synthesized,
        max_depth_applied: max_depth,
        total_nodes: root_json["nodes"].as_array().map(|a| a.len()).unwrap_or(0),
        total_meshes: root_json["meshes"].as_array().map(|a| a.len()).unwrap_or(0),
        total_materials: root_json["materials"]
            .as_array()
            .map(|a| a.len())
            .unwrap_or(0),
    })
}

fn ensure_glb_arrays(root: &mut Value) {
    for key in [
        "buffers",
        "bufferViews",
        "accessors",
        "materials",
        "meshes",
        "nodes",
        "scenes",
    ] {
        if root.get(key).is_none() {
            root[key] = json!([]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn merge_child_glb_into_root(
    root: &mut Value,
    root_bin: &mut Vec<u8>,
    child: &Value,
    child_bin: &[u8],
    part_id: &str,
    mount_t: DVec3,
    mount_q: DQuat,
    mount_s: [f64; 3],
) -> Result<usize> {
    while !root_bin.len().is_multiple_of(4) {
        root_bin.push(0);
    }
    let bin_off = root_bin.len();
    root_bin.extend_from_slice(child_bin);
    while !root_bin.len().is_multiple_of(4) {
        root_bin.push(0);
    }

    let bv_off = root["bufferViews"].as_array().map(|a| a.len()).unwrap_or(0);
    let acc_off = root["accessors"].as_array().map(|a| a.len()).unwrap_or(0);
    let img_off = root
        .get("images")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    let samp_off = root
        .get("samplers")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    let tex_off = root
        .get("textures")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    let mat_off = root["materials"].as_array().map(|a| a.len()).unwrap_or(0);
    let mesh_off = root["meshes"].as_array().map(|a| a.len()).unwrap_or(0);
    let node_off = root["nodes"].as_array().map(|a| a.len()).unwrap_or(0);

    // 0. Merge extensionsUsed / extensionsRequired if present on child
    for ext_key in ["extensionsUsed", "extensionsRequired"] {
        if let Some(c_arr) = child.get(ext_key).and_then(|v| v.as_array()) {
            if !c_arr.is_empty() {
                if root.get(ext_key).is_none() {
                    root[ext_key] = json!([]);
                }
                let r_arr = root[ext_key].as_array_mut().unwrap();
                for ext in c_arr {
                    if !r_arr.contains(ext) {
                        r_arr.push(ext.clone());
                    }
                }
            }
        }
    }

    // 1. bufferViews
    if let Some(arr) = child.get("bufferViews").and_then(|v| v.as_array()) {
        for bv in arr {
            let mut b = bv.clone();
            if let Some(obj) = b.as_object_mut() {
                obj.insert("buffer".to_string(), json!(0));
                let cur_o = obj.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                obj.insert("byteOffset".to_string(), json!(cur_o + bin_off));
            }
            root["bufferViews"].as_array_mut().unwrap().push(b);
        }
    }

    // 2. accessors
    if let Some(arr) = child.get("accessors").and_then(|v| v.as_array()) {
        for acc in arr {
            let mut a = acc.clone();
            if let Some(obj) = a.as_object_mut() {
                if let Some(bvi) = obj.get("bufferView").and_then(|v| v.as_u64()) {
                    obj.insert("bufferView".to_string(), json!(bvi as usize + bv_off));
                }
                if let Some(sp) = obj.get_mut("sparse").and_then(|v| v.as_object_mut()) {
                    for sub in ["indices", "values"] {
                        if let Some(so) = sp.get_mut(sub).and_then(|v| v.as_object_mut()) {
                            if let Some(bvi) = so.get("bufferView").and_then(|v| v.as_u64()) {
                                so.insert("bufferView".to_string(), json!(bvi as usize + bv_off));
                            }
                        }
                    }
                }
            }
            root["accessors"].as_array_mut().unwrap().push(a);
        }
    }

    // 3. images / samplers / textures
    if let Some(arr) = child.get("images").and_then(|v| v.as_array()) {
        if !arr.is_empty() && root.get("images").is_none() {
            root["images"] = json!([]);
        }
        for im in arr {
            let mut i = im.clone();
            if let Some(bvi) = i.get("bufferView").and_then(|v| v.as_u64()) {
                i["bufferView"] = json!(bvi as usize + bv_off);
            }
            root["images"].as_array_mut().unwrap().push(i);
        }
    }
    if let Some(arr) = child.get("samplers").and_then(|v| v.as_array()) {
        if !arr.is_empty() && root.get("samplers").is_none() {
            root["samplers"] = json!([]);
        }
        for s in arr {
            root["samplers"].as_array_mut().unwrap().push(s.clone());
        }
    }
    if let Some(arr) = child.get("textures").and_then(|v| v.as_array()) {
        if !arr.is_empty() && root.get("textures").is_none() {
            root["textures"] = json!([]);
        }
        for t in arr {
            let mut tx = t.clone();
            if let Some(si) = tx.get("source").and_then(|v| v.as_u64()) {
                tx["source"] = json!(si as usize + img_off);
            }
            if let Some(sm) = tx.get("sampler").and_then(|v| v.as_u64()) {
                tx["sampler"] = json!(sm as usize + samp_off);
            }
            root["textures"].as_array_mut().unwrap().push(tx);
        }
    }

    // 4. materials
    if let Some(arr) = child.get("materials").and_then(|v| v.as_array()) {
        for m in arr {
            let mut mm = m.clone();
            remap_material_textures(&mut mm, tex_off);
            root["materials"].as_array_mut().unwrap().push(mm);
        }
    }

    // 5. meshes
    if let Some(arr) = child.get("meshes").and_then(|v| v.as_array()) {
        for mesh in arr {
            let mut me = mesh.clone();
            if let Some(prims) = me.get_mut("primitives").and_then(|v| v.as_array_mut()) {
                for p in prims {
                    if let Some(attrs) = p.get_mut("attributes").and_then(|v| v.as_object_mut()) {
                        for (_, v) in attrs.iter_mut() {
                            if let Some(ai) = v.as_u64() {
                                *v = json!(ai as usize + acc_off);
                            }
                        }
                    }
                    if let Some(ii) = p.get("indices").and_then(|v| v.as_u64()) {
                        p["indices"] = json!(ii as usize + acc_off);
                    }
                    if let Some(mi) = p.get("material").and_then(|v| v.as_u64()) {
                        p["material"] = json!(mi as usize + mat_off);
                    }
                }
            }
            root["meshes"].as_array_mut().unwrap().push(me);
        }
    }

/// Qualify a child mesh/node or decal owner name with `{part_id}__` unless it already carries
/// that exact `{part_id}__` prefix (case-insensitive). Uses the identical rule for both nodes
/// and decal anchors so names containing `part_id` as a substring (e.g. `coffee` + `coffee_cup`)
/// never leave decal anchors unqualified against `coffee__coffee_cup`.
fn qualify_child_instance_name(part_id: &str, orig_name: &str) -> String {
    let prefix = format!("{part_id}__");
    if orig_name
        .to_ascii_lowercase()
        .starts_with(&prefix.to_ascii_lowercase())
    {
        orig_name.to_string()
    } else {
        format!("{prefix}{orig_name}")
    }
}

    // 6. nodes (prefix node names with `part_id__` unless already carrying that exact prefix)
    let mut nodes_added = 0usize;
    if let Some(arr) = child.get("nodes").and_then(|v| v.as_array()) {
        for nd in arr {
            let mut n = nd.clone();
            if let Some(obj) = n.as_object_mut() {
                let orig_name = obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("node")
                    .to_string();
                let new_name = qualify_child_instance_name(part_id, &orig_name);
                obj.insert("name".to_string(), json!(new_name));
                if let Some(mi) = obj.get("mesh").and_then(|v| v.as_u64()) {
                    obj.insert("mesh".to_string(), json!(mi as usize + mesh_off));
                }
                if let Some(ch) = obj.get_mut("children").and_then(|v| v.as_array_mut()) {
                    for c in ch.iter_mut() {
                        if let Some(ci) = c.as_u64() {
                            *c = json!(ci as usize + node_off);
                        }
                    }
                }
            }
            root["nodes"].as_array_mut().unwrap().push(n);
            nodes_added += 1;
        }
    }

    // 7. Wrap child's scene root nodes under a clean mount node at `mount_t`
    let child_scene_idx = child.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let child_roots: Vec<usize> = child
        .get("scenes")
        .and_then(|v| v.as_array())
        .and_then(|a| a.get(child_scene_idx))
        .and_then(|s| s.get("nodes"))
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64().map(|i| i as usize + node_off))
                .collect()
        })
        .unwrap_or_default();

    let mut mount_node = json!({
        "name": format!("sub_{part_id}"),
        "translation": [mount_t.x, mount_t.y, mount_t.z],
        "children": child_roots
    });
    if (mount_q.w - 1.0).abs() > 1e-6
        || mount_q.x.abs() > 1e-6
        || mount_q.y.abs() > 1e-6
        || mount_q.z.abs() > 1e-6
    {
        mount_node["rotation"] = json!([mount_q.x, mount_q.y, mount_q.z, mount_q.w]);
    }
    if (mount_s[0] - 1.0).abs() > 1e-6
        || (mount_s[1] - 1.0).abs() > 1e-6
        || (mount_s[2] - 1.0).abs() > 1e-6
    {
        mount_node["scale"] = json!(mount_s);
    }

    let mount_idx = root["nodes"].as_array().unwrap().len();
    root["nodes"].as_array_mut().unwrap().push(mount_node);

    let root_scene_idx = root.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    if let Some(s_nodes) = root["scenes"][root_scene_idx]["nodes"].as_array_mut() {
        s_nodes.push(json!(mount_idx));
    }

    // 8. Merge any embedded `asset.extras.sculta_decals` transformed by the mount frame!
    if let Some(c_decals) = child
        .get("asset")
        .and_then(|a| a.get("extras"))
        .and_then(|e| e.get("sculta_decals"))
        .and_then(|d| d.as_array())
    {
        if !c_decals.is_empty() {
            if root["asset"].get("extras").is_none() {
                root["asset"]["extras"] = json!({});
            }
            if root["asset"]["extras"].get("sculta_decals").is_none() {
                root["asset"]["extras"]["sculta_decals"] = json!([]);
            }
            let r_arr = root["asset"]["extras"]["sculta_decals"]
                .as_array_mut()
                .unwrap();
            for dec in c_decals {
                let mut d = dec.clone();
                if let Some(orig) = d.get("origin").and_then(|v| v.as_array()) {
                    let o = DVec3::new(
                        orig[0].as_f64().unwrap_or(0.0) * mount_s[0],
                        orig[1].as_f64().unwrap_or(0.0) * mount_s[1],
                        orig[2].as_f64().unwrap_or(0.0) * mount_s[2],
                    );
                    let w = mount_t + mount_q * o;
                    d["origin"] = json!([w.x, w.y, w.z]);
                }
                for vec_k in ["right", "up", "normal"] {
                    if let Some(va) = d.get(vec_k).and_then(|v| v.as_array()) {
                        let v3 = DVec3::new(
                            va[0].as_f64().unwrap_or(0.0) * mount_s[0],
                            va[1].as_f64().unwrap_or(0.0) * mount_s[1],
                            va[2].as_f64().unwrap_or(0.0) * mount_s[2],
                        );
                        let wv = (mount_q * v3).normalize_or_zero();
                        d[vec_k] = json!([wv.x, wv.y, wv.z]);
                    }
                }
                // Auto-prefix child decal target `part` using the exact same instance remap as nodes!
                if let Some(orig_part) = d
                    .get("part")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
                {
                    let prefixed = qualify_child_instance_name(part_id, &orig_part);
                    d["part"] = json!(prefixed);
                }
                r_arr.push(d);
            }
        }
    }

    Ok(nodes_added + 1)
}

/// Merge an already-world-framed external GLB (such as a routed ECAD PCB) directly into `base_glb`,
/// preserving all embedded textures and materials untouched, and write to `out_glb`.
pub fn merge_world_glb_into_file(
    base_glb: &Path,
    child_glb: &Path,
    part_id: &str,
    out_glb: &Path,
) -> Result<usize> {
    let (mut root_json, mut root_bin) = read_glb_raw(base_glb)?;
    ensure_glb_arrays(&mut root_json);
    let (child_json, child_bin) = read_glb_raw(child_glb)?;
    let added = merge_child_glb_into_root(
        &mut root_json,
        &mut root_bin,
        &child_json,
        &child_bin,
        part_id,
        DVec3::ZERO,
        DQuat::IDENTITY,
        [1.0, 1.0, 1.0],
    )?;
    write_glb_raw(out_glb, &mut root_json, &mut root_bin)?;
    Ok(added)
}

fn remap_material_textures(mat: &mut Value, tex_off: usize) {
    if tex_off == 0 {
        return;
    }
    let bump_tex = |obj: &mut serde_json::Map<String, Value>, key: &str| {
        if let Some(t) = obj.get_mut(key).and_then(|v| v.as_object_mut()) {
            if let Some(idx) = t.get("index").and_then(|v| v.as_u64()) {
                t.insert("index".to_string(), json!(idx as usize + tex_off));
            }
        }
    };
    if let Some(m) = mat.as_object_mut() {
        bump_tex(m, "normalTexture");
        bump_tex(m, "occlusionTexture");
        bump_tex(m, "emissiveTexture");
        if let Some(pbr) = m
            .get_mut("pbrMetallicRoughness")
            .and_then(|v| v.as_object_mut())
        {
            bump_tex(pbr, "baseColorTexture");
            bump_tex(pbr, "metallicRoughnessTexture");
        }
    }
}

pub(crate) fn read_glb_raw(path: &Path) -> Result<(Value, Vec<u8>)> {
    let data = std::fs::read(path).with_context(|| format!("reading GLB {:?}", path))?;
    if data.len() < 20 || &data[0..4] != b"glTF" {
        bail!("invalid GLB header in {:?}", path);
    }
    let json_len = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    let json_val: Value = serde_json::from_slice(
        data.get(20..20 + json_len).context("truncated GLB JSON")?,
    )?;
    let bin_off = 20 + json_len;
    let bin = if bin_off + 8 <= data.len() && &data[bin_off + 4..bin_off + 8] == b"BIN\0" {
        let bin_len = u32::from_le_bytes(data[bin_off..bin_off + 4].try_into().unwrap()) as usize;
        let end = (bin_off + 8 + bin_len).min(data.len());
        data[bin_off + 8..end].to_vec()
    } else {
        Vec::new()
    };
    Ok((json_val, bin))
}

pub(crate) fn write_glb_raw(path: &Path, json_root: &mut Value, bin: &mut Vec<u8>) -> Result<()> {
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    if let Some(buffers) = json_root.get_mut("buffers").and_then(|v| v.as_array_mut()) {
        if let Some(b0) = buffers.first_mut().and_then(|v| v.as_object_mut()) {
            b0.insert("byteLength".to_string(), json!(bin.len()));
        } else {
            buffers.push(json!({ "byteLength": bin.len() }));
        }
    }
    let mut json_bytes = serde_json::to_vec(json_root)?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(bin);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, out)?;
    Ok(())
}

fn path_relative_to(base: &Path, target: &Path) -> String {
    if let Ok(rel) = target.strip_prefix(base) {
        rel.display().to_string()
    } else {
        target.display().to_string()
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round5(v: f64) -> f64 {
    (v * 100000.0).round() / 100000.0
}

/// Surgically update a part's `detail_level` inside a `.bp.toml` file (preserving all comments
/// and formatting) so users/agents can switch any Russian-doll branch between `proxy`, `shell`,
/// and `expanded` without rewriting the blueprint.
pub fn set_part_detail_level(
    spec_path: &Path,
    part_id: &str,
    new_level: DetailLevel,
    dry_run: bool,
) -> Result<(String, String)> {
    let raw =
        std::fs::read_to_string(spec_path).with_context(|| format!("reading {:?}", spec_path))?;
    let level_str = match new_level {
        DetailLevel::Proxy => "proxy",
        DetailLevel::Shell => "shell",
        DetailLevel::Expanded => "expanded",
    };

    let lines: Vec<&str> = raw.lines().collect();
    let mut out_lines: Vec<String> = Vec::with_capacity(lines.len() + 1);
    let mut i = 0usize;
    let mut found = false;
    let mut prev_level = "shell".to_string();

    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed == "[[parts]]" {
            let block_start = i;
            let mut block_end = i + 1;
            while block_end < lines.len() {
                let bt = lines[block_end].trim();
                if bt.starts_with('[') && !bt.starts_with("[[parts.") {
                    break;
                }
                block_end += 1;
            }
            let block = &lines[block_start..block_end];
            let id_line_idx = block.iter().position(|l| {
                let t = l.trim();
                t.starts_with("id")
                    && t.contains('=')
                    && t.split_once('=')
                        .map(|(k, v)| k.trim() == "id" && v.trim().trim_matches('"') == part_id)
                        .unwrap_or(false)
            });

            if let Some(id_rel) = id_line_idx {
                found = true;
                let dl_rel = block.iter().position(|l| {
                    let t = l.trim();
                    t.starts_with("detail_level")
                        && t.split_once('=')
                            .map(|(k, _)| k.trim() == "detail_level")
                            .unwrap_or(false)
                });
                for (bi, line) in block.iter().enumerate() {
                    if Some(bi) == dl_rel {
                        if let Some((_, val)) = line.split_once('=') {
                            prev_level = val.trim().trim_matches('"').to_string();
                        }
                        out_lines.push(format!("detail_level = \"{level_str}\""));
                    } else {
                        out_lines.push((*line).to_string());
                        if dl_rel.is_none() && bi == id_rel {
                            out_lines.push(format!("detail_level = \"{level_str}\""));
                        }
                    }
                }
                i = block_end;
                continue;
            }
        }
        out_lines.push(lines[i].to_string());
        i += 1;
    }

    if !found {
        bail!("part {:?} not found in {:?}", part_id, spec_path);
    }

    let mut updated = out_lines.join("\n");
    if raw.ends_with('\n') {
        updated.push('\n');
    }
    // Validate resulting TOML parses cleanly before committing to disk
    let _: BlueprintSpec = toml::from_str(&updated).with_context(|| {
        format!("validating updated TOML after setting {part_id}.detail_level={level_str}")
    })?;
    if !dry_run {
        std::fs::write(spec_path, updated)?;
    }
    Ok((prev_level, level_str.to_string()))
}

fn parse_hex_color_linear(hex: Option<&str>, mc: crate::schema::MaterialClass) -> [f64; 3] {
    if let Some(h) = hex {
        let s = h.trim().trim_start_matches('#');
        if s.len() == 6 {
            if let (Ok(r), Ok(g), Ok(b)) = (
                u8::from_str_radix(&s[0..2], 16),
                u8::from_str_radix(&s[2..4], 16),
                u8::from_str_radix(&s[4..6], 16),
            ) {
                let lin = |c: u8| ((c as f64) / 255.0).powf(2.2);
                return [lin(r), lin(g), lin(b)];
            }
        }
    }
    match mc {
        crate::schema::MaterialClass::PcbFr4 => [0.06, 0.24, 0.14],
        crate::schema::MaterialClass::BatteryCell => [0.10, 0.26, 0.52],
        crate::schema::MaterialClass::CopperGold => [0.65, 0.45, 0.14],
        crate::schema::MaterialClass::GlassOptic => [0.65, 0.80, 0.95],
        _ => [0.18, 0.38, 0.62],
    }
}

/// Synthesize a watertight, outward-wound, UV-mapped glTF 2.0 proxy solid (Box / Cylinder / Sphere)
/// directly into `root` at `part`'s exact world-space position, rotation & size so `detail_level = "proxy"`
/// (or `--max-depth`-capped) Russian-doll slots render cleanly in exploded & cutaway views.
fn inject_proxy_mesh_into_glb(
    root: &mut Value,
    root_bin: &mut Vec<u8>,
    part: &crate::solve::SolvedPart,
    scale_to_m: f64,
) {
    let c = DVec3::from_array(part.pos) * scale_to_m;
    let s = DVec3::from_array(part.size) * scale_to_m;
    let q = DQuat::from_euler(
        glam::EulerRot::XYZ,
        part.rot_deg[0].to_radians(),
        part.rot_deg[1].to_radians(),
        part.rot_deg[2].to_radians(),
    );

    let (local_pos, local_nrm, local_uv, indices) = match part.shape {
        crate::schema::ShapeKind::Cylinder | crate::schema::ShapeKind::Capsule => {
            build_proxy_cylinder(s.x * 0.5, s.y, s.z * 0.5, 24)
        }
        crate::schema::ShapeKind::Sphere => {
            build_proxy_sphere(s.x * 0.5, s.y * 0.5, s.z * 0.5, 16, 10)
        }
        crate::schema::ShapeKind::Box | crate::schema::ShapeKind::RoundedBox => {
            build_proxy_box(s.x * 0.5, s.y * 0.5, s.z * 0.5)
        }
    };

    let mut pos_bytes = Vec::with_capacity(local_pos.len() * 12);
    let mut nrm_bytes = Vec::with_capacity(local_nrm.len() * 12);
    let mut uv_bytes = Vec::with_capacity(local_uv.len() * 8);
    let mut idx_bytes = Vec::with_capacity(indices.len() * 2);

    let mut pmin = [f32::INFINITY; 3];
    let mut pmax = [f32::NEG_INFINITY; 3];
    for (p, n) in local_pos.iter().zip(local_nrm.iter()) {
        let wp = c + q * (*p);
        let wn = (q * (*n)).normalize_or_zero();
        let pf = [wp.x as f32, wp.y as f32, wp.z as f32];
        let nf = [wn.x as f32, wn.y as f32, wn.z as f32];
        for k in 0..3 {
            pmin[k] = pmin[k].min(pf[k]);
            pmax[k] = pmax[k].max(pf[k]);
            pos_bytes.extend_from_slice(&pf[k].to_le_bytes());
            nrm_bytes.extend_from_slice(&nf[k].to_le_bytes());
        }
    }
    for uv in &local_uv {
        uv_bytes.extend_from_slice(&(uv[0] as f32).to_le_bytes());
        uv_bytes.extend_from_slice(&(uv[1] as f32).to_le_bytes());
    }
    for &i in &indices {
        idx_bytes.extend_from_slice(&i.to_le_bytes());
    }

    let push_bv = |root: &mut Value, bin: &mut Vec<u8>, bytes: &[u8], target: u32| -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(bytes);
        let arr = root["bufferViews"].as_array_mut().unwrap();
        let idx = arr.len();
        arr.push(json!({
            "buffer": 0,
            "byteOffset": off,
            "byteLength": bytes.len(),
            "target": target
        }));
        idx
    };

    let bv_p = push_bv(root, root_bin, &pos_bytes, 34962);
    let bv_n = push_bv(root, root_bin, &nrm_bytes, 34962);
    let bv_u = push_bv(root, root_bin, &uv_bytes, 34962);
    let bv_i = push_bv(root, root_bin, &idx_bytes, 34963);

    let accs = root["accessors"].as_array_mut().unwrap();
    let a_p = accs.len();
    accs.push(json!({
        "bufferView": bv_p,
        "componentType": 5126,
        "count": local_pos.len(),
        "type": "VEC3",
        "min": pmin,
        "max": pmax
    }));
    let a_n = accs.len();
    accs.push(json!({
        "bufferView": bv_n,
        "componentType": 5126,
        "count": local_nrm.len(),
        "type": "VEC3"
    }));
    let a_u = accs.len();
    accs.push(json!({
        "bufferView": bv_u,
        "componentType": 5126,
        "count": local_uv.len(),
        "type": "VEC2"
    }));
    let a_i = accs.len();
    accs.push(json!({
        "bufferView": bv_i,
        "componentType": 5123,
        "count": indices.len(),
        "type": "SCALAR"
    }));

    let rgb = parse_hex_color_linear(part.color.as_deref(), part.material_class);
    let mats = root["materials"].as_array_mut().unwrap();
    let mat_idx = mats.len();
    mats.push(json!({
        "name": format!("ProxyMat_{}", part.id),
        "alphaMode": "BLEND",
        "doubleSided": false,
        "pbrMetallicRoughness": {
            "baseColorFactor": [rgb[0], rgb[1], rgb[2], 0.52],
            "metallicFactor": 0.08,
            "roughnessFactor": 0.42
        },
        "extras": {
            "bluedraft_proxy": true,
            "part_id": part.id
        }
    }));

    let meshes = root["meshes"].as_array_mut().unwrap();
    let mesh_idx = meshes.len();
    meshes.push(json!({
        "name": part.id,
        "primitives": [{
            "attributes": {
                "POSITION": a_p,
                "NORMAL": a_n,
                "TEXCOORD_0": a_u
            },
            "indices": a_i,
            "material": mat_idx
        }]
    }));

    let nodes = root["nodes"].as_array_mut().unwrap();
    let node_idx = nodes.len();
    nodes.push(json!({
        "name": part.id,
        "mesh": mesh_idx,
        "extras": {
            "bluedraft_proxy": true,
            "part_id": part.id,
            "depth": part.depth,
            "sub_blueprint": part.sub_blueprint
        }
    }));

    if let Some(scenes) = root["scenes"].as_array_mut() {
        if let Some(s0) = scenes.first_mut().and_then(|v| v.as_object_mut()) {
            let entry = s0.entry("nodes").or_insert_with(|| json!([]));
            if let Some(arr) = entry.as_array_mut() {
                arr.push(json!(node_idx));
            }
        }
    }
}

fn build_proxy_box(hx: f64, hy: f64, hz: f64) -> (Vec<DVec3>, Vec<DVec3>, Vec<[f64; 2]>, Vec<u16>) {
    let faces: [(DVec3, [DVec3; 4]); 6] = [
        (
            DVec3::Z,
            [
                DVec3::new(-hx, -hy, hz),
                DVec3::new(hx, -hy, hz),
                DVec3::new(hx, hy, hz),
                DVec3::new(-hx, hy, hz),
            ],
        ),
        (
            DVec3::NEG_Z,
            [
                DVec3::new(hx, -hy, -hz),
                DVec3::new(-hx, -hy, -hz),
                DVec3::new(-hx, hy, -hz),
                DVec3::new(hx, hy, -hz),
            ],
        ),
        (
            DVec3::X,
            [
                DVec3::new(hx, -hy, hz),
                DVec3::new(hx, -hy, -hz),
                DVec3::new(hx, hy, -hz),
                DVec3::new(hx, hy, hz),
            ],
        ),
        (
            DVec3::NEG_X,
            [
                DVec3::new(-hx, -hy, -hz),
                DVec3::new(-hx, -hy, hz),
                DVec3::new(-hx, hy, hz),
                DVec3::new(-hx, hy, -hz),
            ],
        ),
        (
            DVec3::Y,
            [
                DVec3::new(-hx, hy, hz),
                DVec3::new(hx, hy, hz),
                DVec3::new(hx, hy, -hz),
                DVec3::new(-hx, hy, -hz),
            ],
        ),
        (
            DVec3::NEG_Y,
            [
                DVec3::new(-hx, -hy, -hz),
                DVec3::new(hx, -hy, -hz),
                DVec3::new(hx, -hy, hz),
                DVec3::new(-hx, -hy, hz),
            ],
        ),
    ];
    let mut pos = Vec::with_capacity(24);
    let mut nrm = Vec::with_capacity(24);
    let mut uvs = Vec::with_capacity(24);
    let mut idx = Vec::with_capacity(36);
    let q_uv = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for (fi, (n, quad)) in faces.iter().enumerate() {
        let base = (fi * 4) as u16;
        for vi in 0..4 {
            pos.push(quad[vi]);
            nrm.push(*n);
            uvs.push(q_uv[vi]);
        }
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (pos, nrm, uvs, idx)
}

fn build_proxy_cylinder(
    rx: f64,
    height: f64,
    rz: f64,
    segs: usize,
) -> (Vec<DVec3>, Vec<DVec3>, Vec<[f64; 2]>, Vec<u16>) {
    let hy = height * 0.5;
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut uvs = Vec::new();
    let mut idx = Vec::new();

    // Side ring vertices
    for i in 0..=segs {
        let u = i as f64 / segs as f64;
        let a = u * std::f64::consts::TAU;
        let (ca, sa) = (a.cos(), a.sin());
        let n = DVec3::new(ca / rx.max(1e-6), 0.0, sa / rz.max(1e-6)).normalize();
        pos.push(DVec3::new(rx * ca, -hy, rz * sa));
        nrm.push(n);
        uvs.push([u, 0.0]);
        pos.push(DVec3::new(rx * ca, hy, rz * sa));
        nrm.push(n);
        uvs.push([u, 1.0]);
    }
    for i in 0..segs {
        let b = (i * 2) as u16;
        idx.extend_from_slice(&[b, b + 1, b + 3, b, b + 3, b + 2]);
    }

    // Top cap (+Y)
    let tc = pos.len() as u16;
    pos.push(DVec3::new(0.0, hy, 0.0));
    nrm.push(DVec3::Y);
    uvs.push([0.5, 0.5]);
    let tr = pos.len() as u16;
    for i in 0..segs {
        let a = (i as f64 / segs as f64) * std::f64::consts::TAU;
        pos.push(DVec3::new(rx * a.cos(), hy, rz * a.sin()));
        nrm.push(DVec3::Y);
        uvs.push([0.5 + 0.5 * a.cos(), 0.5 + 0.5 * a.sin()]);
    }
    for i in 0..segs {
        let i0 = tr + i as u16;
        let i1 = tr + ((i + 1) % segs) as u16;
        idx.extend_from_slice(&[tc, i1, i0]);
    }

    // Bottom cap (-Y)
    let bc = pos.len() as u16;
    pos.push(DVec3::new(0.0, -hy, 0.0));
    nrm.push(DVec3::NEG_Y);
    uvs.push([0.5, 0.5]);
    let br = pos.len() as u16;
    for i in 0..segs {
        let a = (i as f64 / segs as f64) * std::f64::consts::TAU;
        pos.push(DVec3::new(rx * a.cos(), -hy, rz * a.sin()));
        nrm.push(DVec3::NEG_Y);
        uvs.push([0.5 + 0.5 * a.cos(), 0.5 + 0.5 * a.sin()]);
    }
    for i in 0..segs {
        let i0 = br + i as u16;
        let i1 = br + ((i + 1) % segs) as u16;
        idx.extend_from_slice(&[bc, i0, i1]);
    }
    (pos, nrm, uvs, idx)
}

fn build_proxy_sphere(
    rx: f64,
    ry: f64,
    rz: f64,
    lon_segs: usize,
    lat_segs: usize,
) -> (Vec<DVec3>, Vec<DVec3>, Vec<[f64; 2]>, Vec<u16>) {
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut uvs = Vec::new();
    let mut idx = Vec::new();
    for j in 0..=lat_segs {
        let v = j as f64 / lat_segs as f64;
        let phi = v * std::f64::consts::PI;
        let (sp, cp) = (phi.sin(), phi.cos());
        for i in 0..=lon_segs {
            let u = i as f64 / lon_segs as f64;
            let th = u * std::f64::consts::TAU;
            let (st, ct) = (th.sin(), th.cos());
            let dir = DVec3::new(sp * ct, cp, sp * st);
            pos.push(DVec3::new(rx * dir.x, ry * dir.y, rz * dir.z));
            nrm.push(dir.normalize());
            uvs.push([u, v]);
        }
    }
    let stride = (lon_segs + 1) as u16;
    for j in 0..lat_segs {
        for i in 0..lon_segs {
            let a = (j as u16) * stride + i as u16;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            if j > 0 {
                idx.extend_from_slice(&[a, c, b]);
            }
            if j + 1 < lat_segs {
                idx.extend_from_slice(&[b, c, d]);
            }
        }
    }
    (pos, nrm, uvs, idx)
}

/// Build a view-only layout from the evaluated leaves, without reading any
/// supplied geometry. Never promote this result to a manufacturing mesh.
pub fn write_project_preview(bp: &SolvedBlueprint, output: &Path) -> Result<()> {
    let mut root = json!({"asset":{"version":"2.0","generator":"BlueDraft layout"},"scene":0,"scenes":[{"nodes":[]}]});
    ensure_glb_arrays(&mut root);
    let mut buf = Vec::new();
    for p in &bp.parts {
        if p.detail_level == DetailLevel::Expanded && p.sub_blueprint.is_some() {
            continue;
        }
        inject_proxy_mesh_into_glb(&mut root, &mut buf, p, bp.units.to_meters());
        let name = p.instance_path.replace('/', "__");
        if !name.is_empty() {
            for array in ["nodes", "meshes"] {
                root[array].as_array_mut().unwrap().last_mut().unwrap()["name"] = json!(name);
            }
        }
        if p.detail_level != DetailLevel::Proxy {
            let material = root["materials"]
                .as_array_mut()
                .unwrap()
                .last_mut()
                .unwrap();
            material["alphaMode"] = json!("OPAQUE");
            material["pbrMetallicRoughness"]["baseColorFactor"][3] = json!(1.0);
        }
    }
    if buf.is_empty() {
        bail!("no visible leaves")
    }
    write_glb_raw(output, &mut root, &mut buf)
}

#[cfg(test)]
mod decal_remap_tests {
    use super::*;

    fn minimal_child_with_decal(node_name: &str, decal_name: &str) -> (serde_json::Value, Vec<u8>) {
        let child = json!({
            "asset": {
                "version": "2.0",
                "extras": {
                    "sculta_decals": [{
                        "name": decal_name,
                        "part": node_name,
                        "origin": [0.0, 0.02, -0.03],
                        "normal": [0.0, 0.0, -1.0],
                        "right": [1.0, 0.0, 0.0],
                        "up": [0.0, 1.0, 0.0],
                        "size": [0.06, 0.03, 0.02]
                    }]
                }
            },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": node_name }],
            "meshes": [],
            "materials": [],
            "accessors": [],
            "bufferViews": [],
            "buffers": []
        });
        (child, Vec::new())
    }

    #[test]
    fn child_decal_prefix_matches_node_prefix_even_when_mesh_name_contains_part_id() {
        let mut root = json!({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[]}]});
        ensure_glb_arrays(&mut root);
        let mut root_bin = Vec::new();
        let (child, child_bin) = minimal_child_with_decal("coffee_cup", "cup_brand_strip");

        merge_child_glb_into_root(
            &mut root,
            &mut root_bin,
            &child,
            &child_bin,
            "coffee",
            DVec3::ZERO,
            DQuat::IDENTITY,
            [1.0, 1.0, 1.0],
        )
        .unwrap();

        let node_names: Vec<&str> = root["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|n| n["name"].as_str())
            .collect();
        assert!(
            node_names.contains(&"coffee__coffee_cup"),
            "expected coffee__coffee_cup node, got {node_names:?}"
        );
        let decals = root["asset"]["extras"]["sculta_decals"].as_array().unwrap();
        assert_eq!(decals.len(), 1);
        assert_eq!(
            decals[0]["part"].as_str(),
            Some("coffee__coffee_cup"),
            "decal target must match node prefix even when mesh name contains part_id"
        );
    }

    #[test]
    fn two_sibling_cups_receive_distinct_qualified_node_and_decal_targets() {
        let mut root = json!({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[]}]});
        ensure_glb_arrays(&mut root);
        let mut root_bin = Vec::new();
        let (child, child_bin) = minimal_child_with_decal("coffee_cup", "cup_brand_strip");

        for (part_id, x) in [("coffee_left", -0.1), ("coffee_right", 0.1)] {
            merge_child_glb_into_root(
                &mut root,
                &mut root_bin,
                &child,
                &child_bin,
                part_id,
                DVec3::new(x, 0.0, 0.0),
                DQuat::IDENTITY,
                [1.0, 1.0, 1.0],
            )
            .unwrap();
        }

        let decals = root["asset"]["extras"]["sculta_decals"].as_array().unwrap();
        let parts: Vec<&str> = decals
            .iter()
            .filter_map(|d| d["part"].as_str())
            .collect();
        assert_eq!(parts, vec!["coffee_left__coffee_cup", "coffee_right__coffee_cup"]);
    }
}
