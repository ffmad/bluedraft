use crate::schema::{BlueprintSpec, DetailLevel, PartRole, Provenance};
use crate::trace::ReferenceProfile;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// An expandable Russian-doll scope node (a proxy slot, cavity, or sub-assembly that the user
/// can choose to keep simple OR open and expand into a dedicated child blueprint).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpandableScope {
    pub scope_id: String,
    pub current_level: String, // "unmodeled_cavity" | "proxy" | "shell" | "expanded"
    pub can_expand_into: Vec<String>,
    pub reason: String,
    pub spawn_hint: Option<String>,
}

/// A visually unobserved view or sub-assembly needed to avoid guessing 3D geometry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissingView {
    pub view_id: String,
    pub projection: String, // "orthographic_side" | "orthographic_back" | "orthographic_bottom" | "orthographic_top" | "articulated_open" | "subpart_ortho"
    pub priority: String,   // "high" | "medium" | "low"
    pub reason: String,
    pub known_anchors: Vec<String>,
    pub target_part: Option<String>,
}

/// A 100% domain-agnostic engineering ambiguity axis derived strictly from observed geometry,
/// topology, and schema completeness (zero hardcoded product/game questions).
/// The calling AI translates these directions into natural, object-specific questions for the user.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionDirection {
    pub axis: String,
    pub priority: String, // "high" | "medium"
    pub trigger_evidence: String,
    pub direction_for_ai: String,
    pub impact_on_blueprint: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissingPiecesPlan {
    pub observed_views: Vec<String>,
    pub measured_summary: serde_json::Value,
    pub expandable_scopes: Vec<ExpandableScope>,
    pub missing_views: Vec<MissingView>,
    pub decision_directions: Vec<DecisionDirection>,
    pub ready_to_sculpt: bool,
    pub readiness_notes: Vec<String>,
}

/// Analyze one or more traced `ReferenceProfile`s and/or a partial `BlueprintSpec` to report:
/// 1. Every unobserved orthographic/articulated/sub-part visual view (`missing_views`)
/// 2. Every under-constrained geometric, mechanical, or visual-finish ambiguity (`decision_directions`)
///
/// Strictly domain-agnostic: never assumes or hardcodes any specific product or game category.
pub fn analyze_missing_pieces(
    profiles: &[ReferenceProfile],
    spec: Option<&BlueprintSpec>,
) -> MissingPiecesPlan {
    let mut observed: BTreeSet<String> = BTreeSet::new();
    let mut has_parting_seam = false;
    let mut parting_y_val: Option<f64> = None;
    let mut parting_ratio_val: Option<f64> = None;
    let mut measured_w: Option<f64> = None;
    let mut measured_h: Option<f64> = None;
    let mut measured_d: Option<f64> = None;
    let mut depth_is_measured = false;
    let mut has_contour = false;
    let mut units_label = "mm".to_string();

    if let Some(first) = profiles.first() {
        units_label = first.units.label().to_owned();
    }
    for p in profiles {
        let v = p.view.to_ascii_lowercase();
        observed.insert(v.clone());
        let factor = p.units.to_mm() / profiles[0].units.to_mm();
        if p.source_kind == "mesh_3d" {
            observed.extend(["front", "side", "back", "top"].map(str::to_owned));
            measured_w = Some(p.width * factor);
            measured_h = Some(p.height * factor);
            if let Some(depth) = p.depth {
                measured_d = Some(depth * factor);
                depth_is_measured = true;
            }
        } else {
            if p.width_anchored {
                match v.as_str() {
                    "front" | "back" | "top" | "bottom" => measured_w = Some(p.width * factor),
                    "side" | "left" | "right" => {
                        measured_d = Some(p.width * factor);
                        depth_is_measured = true;
                    }
                    _ => {}
                }
            }
            if p.height_anchored {
                match v.as_str() {
                    "front" | "back" | "side" | "left" | "right" => {
                        measured_h = Some(p.height * factor)
                    }
                    "top" | "bottom" => {
                        measured_d = Some(p.height * factor);
                        depth_is_measured = true;
                    }
                    _ => {}
                }
            }
        }
        if p.parting_seam_y.is_some() {
            has_parting_seam = true;
            if p.height_anchored {
                parting_y_val = p.parting_seam_y.map(|v| v * factor);
            }
            parting_ratio_val = p.parting_seam_ratio;
        }
        if !p.contour_pts.is_empty() {
            has_contour = true;
        }
    }

    let mut anchors = Vec::new();
    if let Some(w) = measured_w {
        anchors.push(format!("width={w:.2}{units_label}"));
    }
    if let Some(h) = measured_h {
        anchors.push(format!("height={h:.2}{units_label}"));
    }
    if let Some(d) = measured_d {
        anchors.push(format!(
            "depth={d:.2}{units_label} ({})",
            if depth_is_measured {
                "measured"
            } else {
                "unverified_estimate"
            }
        ));
    }
    if let Some(py) = parting_y_val {
        anchors.push(format!("parting_seam_y={py:.2}{units_label}"));
    }

    let mut missing_views = Vec::new();
    let mut directions = Vec::new();
    let mut expandable_scopes = Vec::new();

    // 0. Domain-agnostic Russian-Doll Scope Discovery (always let the user choose depth before over-building!)
    if let Some(bp) = spec {
        for p in &bp.parts {
            match p.detail_level {
                DetailLevel::Proxy => {
                    expandable_scopes.push(ExpandableScope {
                        scope_id: p.id.clone(),
                        current_level: "proxy".to_string(),
                        can_expand_into: vec![
                            "keep_as_proxy".to_string(),
                            "sculpt_shell".to_string(),
                            "spawn_child_blueprint".to_string(),
                        ],
                        reason: format!(
                            "Part '{}' ({:?}) is currently a space-reservation proxy; user can keep it simple or expand it into an independent child blueprint.",
                            p.id, p.role
                        ),
                        spawn_hint: Some(format!(
                            "bluedraft spawn-child <parent.bp.toml> --part {} --out sub/{}.bp.toml",
                            p.id, p.id
                        )),
                    });
                }
                DetailLevel::Shell
                    if matches!(
                        p.role,
                        PartRole::Removable | PartRole::Internal | PartRole::Structure
                    ) =>
                {
                    expandable_scopes.push(ExpandableScope {
                        scope_id: p.id.clone(),
                        current_level: "shell".to_string(),
                        can_expand_into: vec![
                            "keep_as_shell".to_string(),
                            "spawn_child_blueprint".to_string(),
                        ],
                        reason: format!(
                            "Sub-assembly '{}' ({:?}) can optionally expand one level deeper into its own child blueprint with internal sub-components.",
                            p.id, p.role
                        ),
                        spawn_hint: Some(format!(
                            "bluedraft spawn-child <parent.bp.toml> --part {} --out sub/{}.bp.toml",
                            p.id, p.id
                        )),
                    });
                }
                DetailLevel::Expanded => {
                    expandable_scopes.push(ExpandableScope {
                        scope_id: p.id.clone(),
                        current_level: "expanded".to_string(),
                        can_expand_into: vec!["inspect_child_blueprint".to_string()],
                        reason: format!(
                            "Delegated to child blueprint {:?}.",
                            p.sub_blueprint.as_deref().unwrap_or("<unset>")
                        ),
                        spawn_hint: None,
                    });
                }
                _ => {}
            }
        }
    } else {
        expandable_scopes.push(ExpandableScope {
            scope_id: "outer_envelope".to_string(),
            current_level: "unmodeled_cavity".to_string(),
            can_expand_into: vec![
                "exterior_shell_only".to_string(),
                "exterior_plus_removable_subassemblies".to_string(),
                "full_recursive_teardown".to_string(),
            ],
            reason: "Only an initial reference trace exists; depth of decomposition (exterior only vs. child sub-assemblies/rooms vs. deep internal core) has not been chosen yet.".to_string(),
            spawn_hint: None,
        });
    }

    if expandable_scopes
        .iter()
        .any(|s| s.current_level == "proxy" || s.current_level == "unmodeled_cavity")
    {
        let names: Vec<String> = expandable_scopes
            .iter()
            .filter(|s| s.current_level != "expanded")
            .map(|s| format!("{} ({})", s.scope_id, s.current_level))
            .collect();
        directions.push(DecisionDirection {
            axis: "recursive_scope_depth".to_string(),
            priority: "high".to_string(),
            trigger_evidence: format!("Expandable Russian-doll scopes detected: [{}].", names.join(", ")),
            direction_for_ai: "Ask the user FIRST which depth level they want before designing interiors or sub-assemblies: stay at sealed exterior shell only, expand specific removable/room/zone sub-assemblies into child blueprints, or go all the way to a full multi-level internal teardown.".to_string(),
            impact_on_blueprint: vec!["parts.detail_level".to_string(), "parts.sub_blueprint".to_string(), "spawn_child".to_string()],
        });
    }

    // 1. Check orthogonal coverage (Front / Side / Back / Bottom-or-Top)
    if !observed.contains("front") {
        missing_views.push(MissingView {
            view_id: "front_ortho".to_string(),
            projection: "orthographic_front".to_string(),
            priority: "high".to_string(),
            reason: "No dead-on orthographic front elevation traced; perspective hero shots distort outer proportions and feature coordinates.".to_string(),
            known_anchors: anchors.clone(),
            target_part: None,
        });
    }

    let has_side =
        observed.contains("side") || observed.contains("right") || observed.contains("left");
    if !has_side {
        missing_views.push(MissingView {
            view_id: "side_ortho".to_string(),
            projection: "orthographic_side".to_string(),
            priority: "high".to_string(),
            reason: "Depth (D), side bevel/chamfer profile, and front-to-back taper are unmeasured without a side orthographic view.".to_string(),
            known_anchors: anchors.clone(),
            target_part: None,
        });
        directions.push(DecisionDirection {
            axis: "depth_and_side_profile".to_string(),
            priority: "high".to_string(),
            trigger_evidence: format!(
                "Side view unobserved; depth is currently {}.",
                if depth_is_measured { "measured" } else { "inferred/estimated" }
            ),
            direction_for_ai: "Ask the user about desired thickness/depth proportion and side silhouette character (slim vs chunky, flat vs tapered, crisp chamfer vs soft pebble curvature) if not fixed by a reference.".to_string(),
            impact_on_blueprint: vec!["envelope.depth".to_string(), "side_loft_profile".to_string(), "internal_cavity_depth".to_string()],
        });
    }

    if !observed.contains("back") {
        missing_views.push(MissingView {
            view_id: "back_ortho".to_string(),
            projection: "orthographic_back".to_string(),
            priority: "high".to_string(),
            reason: "Rear face is occluded; structural hardware (hinges, fasteners, controls, rear ports, vents, or attachment mounts) is undefined.".to_string(),
            known_anchors: anchors.clone(),
            target_part: None,
        });
    }

    if !observed.contains("bottom") && !observed.contains("top") {
        missing_views.push(MissingView {
            view_id: "bottom_or_top_ortho".to_string(),
            projection: "orthographic_bottom".to_string(),
            priority: "medium".to_string(),
            reason: "Neither underside nor top plan is traced; mounting feet, underside ports, docking sockets, or roof fittings are visually ungrounded.".to_string(),
            known_anchors: anchors.clone(),
            target_part: None,
        });
    }

    // 2. Check occluded interfaces & ports
    let port_count = spec.map(|s| s.ports.len()).unwrap_or(0);
    if port_count == 0 || !observed.contains("back") {
        directions.push(DecisionDirection {
            axis: "occluded_interfaces_and_hardware".to_string(),
            priority: "high".to_string(),
            trigger_evidence: format!(
                "Occluded faces exist (back_observed={}, bottom_observed={}) and declared ports={port_count}.",
                observed.contains("back"),
                observed.contains("bottom")
            ),
            direction_for_ai: "Ask the user which functional interfaces belong on the unseen faces (rear/bottom/sides): e.g. power/data connectors, hinges, buttons/controls, mounting points, lanyard/attachment loops, vents, or seamless clean surfaces.".to_string(),
            impact_on_blueprint: vec!["ports".to_string(), "shell_cutouts".to_string(), "rear_hardware".to_string()],
        });
    }

    // 3. Articulation / Opening seam / Enclosed interior contents
    let has_joints = spec.map(|s| !s.joints.is_empty()).unwrap_or(false);
    let has_open_view = observed
        .iter()
        .any(|v| v.contains("open") || v.contains("interior"));
    let spec_has_parting = spec
        .map(|s| s.envelope.parting_y.is_some())
        .unwrap_or(false);

    if (has_parting_seam || spec_has_parting || has_joints) && !has_open_view {
        let seam_desc = match (parting_y_val, parting_ratio_val) {
            (Some(y), Some(r)) => format!(
                "parting seam detected at Y={y:.2}{units_label} ({:.1}% height)",
                r * 100.0
            ),
            _ => "articulated joint or shell split declared".to_string(),
        };
        missing_views.push(MissingView {
            view_id: "articulated_open".to_string(),
            projection: "articulated_open".to_string(),
            priority: "high".to_string(),
            reason: format!(
                "{seam_desc}, but no visual reference exists for the opened/articulated state, internal cavity architecture, or enclosed contents."
            ),
            known_anchors: anchors.clone(),
            target_part: None,
        });
        directions.push(DecisionDirection {
            axis: "articulation_and_enclosed_contents".to_string(),
            priority: "high".to_string(),
            trigger_evidence: format!("{seam_desc} with no open-state visual reference."),
            direction_for_ai: "Ask the user how this split opens (hinge arc, sliding rail, lift-off cap, latch style), what functional contents or removable items live inside the cavity, and what visual style/ergonomic form those enclosed items should have.".to_string(),
            impact_on_blueprint: vec!["joints".to_string(), "parts(removable)".to_string(), "internal_cradle_cavity".to_string()],
        });
    }

    // 4. Internal engineering depth (teardown vs shell+visible interior)
    let internal_count = spec
        .map(|s| {
            s.parts
                .iter()
                .filter(|p| p.role == PartRole::Internal)
                .count()
        })
        .unwrap_or(0);
    if internal_count == 0 {
        directions.push(DecisionDirection {
            axis: "internal_engineering_depth".to_string(),
            priority: "medium".to_string(),
            trigger_evidence: "No internal structural/functional core components declared yet.".to_string(),
            direction_for_ai: "Ask the user how deep the internal engineering should go: full functional teardown (structural mounts, core electronics/mechanicals, half-section cutaway) vs. exterior + visible articulated interior only.".to_string(),
            impact_on_blueprint: vec!["parts(internal)".to_string(), "mass_balance".to_string(), "section_cutaway".to_string()],
        });
    }

    // 5. Removable or hero sub-parts lacking traced orthographic contours
    if let Some(bp) = spec {
        let mut checked_subparts = BTreeSet::new();
        for p in &bp.parts {
            if p.role == PartRole::Removable {
                // Group symmetric left/right pairs under one visual design brief if desired
                let base_key =
                    p.id.trim_end_matches("_left")
                        .trim_end_matches("_right")
                        .trim_end_matches("_l")
                        .trim_end_matches("_r")
                        .to_string();
                let view_key_f = format!("subpart_{base_key}_front");
                let view_key_s = format!("subpart_{base_key}_side");
                if checked_subparts.insert(base_key.clone()) {
                    if !observed.contains(&view_key_f) {
                        missing_views.push(MissingView {
                            view_id: view_key_f,
                            projection: "subpart_ortho_front".to_string(),
                            priority: "high".to_string(),
                            reason: format!(
                                "Removable hero sub-part group '{base_key}' has no traced front orthographic silhouette; sculpting from primitive dimensions alone risks toy-like geometry."
                            ),
                            known_anchors: anchors.clone(),
                            target_part: Some(p.id.clone()),
                        });
                    }
                    if !observed.contains(&view_key_s) {
                        missing_views.push(MissingView {
                            view_id: view_key_s,
                            projection: "subpart_ortho_side".to_string(),
                            priority: "high".to_string(),
                            reason: format!(
                                "Removable hero sub-part group '{base_key}' has no traced side orthographic profile for 3D loft/contour reconstruction."
                            ),
                            known_anchors: anchors.clone(),
                            target_part: Some(p.id.clone()),
                        });
                    }
                }
            }
        }

        // Check inferred/unverified variables
        let inferred_vars: Vec<String> = bp
            .vars
            .iter()
            .filter_map(|(k, v)| match v {
                crate::schema::VarInput::Detailed(d) if d.provenance == Provenance::Inferred => {
                    Some(k.clone())
                }
                _ => None,
            })
            .collect();
        if inferred_vars.len() >= 3 && !has_side {
            directions.push(DecisionDirection {
                axis: "surface_finish_and_markings".to_string(),
                priority: "medium".to_string(),
                trigger_evidence: format!(
                    "{} inferred structural variables and unobserved interior/rear finish.",
                    inferred_vars.len()
                ),
                direction_for_ai: "Ask the user for desired surface finish character (clean studio industrial vs. weathered/battle-worn), interior material contrast/accents, and any surface graphics/decals (logos, L/R or technical markings) to render as sharp decals rather than blocky 3D text.".to_string(),
                impact_on_blueprint: vec!["material_class".to_string(), "decal_anchors".to_string(), "bake_preset".to_string()],
            });
        }
    } else {
        directions.push(DecisionDirection {
            axis: "surface_finish_and_markings".to_string(),
            priority: "medium".to_string(),
            trigger_evidence: "Initial reference trace only; interior finishes, accent colors, and decal markings are not yet specified.".to_string(),
            direction_for_ai: "Ask the user about interior color/material contrast, surface wear character (clean industrial vs. weathered), and crisp markings/decals to include.".to_string(),
            impact_on_blueprint: vec!["material_class".to_string(), "decal_anchors".to_string(), "bake_preset".to_string()],
        });
    }

    if let Some(s) = spec {
        if !s.sketches.is_empty() {
            let mut numeric_vars = std::collections::BTreeMap::new();
            for (k, v) in &s.vars {
                match v {
                    crate::schema::VarInput::Number(val) => {
                        numeric_vars.insert(k.clone(), *val);
                    }
                    crate::schema::VarInput::Detailed(r) => {
                        if let Some(val) = r.initial {
                            numeric_vars.insert(k.clone(), val);
                        }
                    }
                    crate::schema::VarInput::Expr(_) => {}
                }
            }
            for sk in &s.sketches {
                if let Ok(solved_sk) = crate::sketch::solve_sketch(sk, &numeric_vars) {
                    if !solved_sk.contour.is_empty() {
                        has_contour = true;
                    }
                    if solved_sk.status == "under_constrained" && solved_sk.dof > 0 {
                        directions.push(DecisionDirection {
                            axis: "sketch_underconstrained".to_string(),
                            priority: "high".to_string(),
                            trigger_evidence: format!(
                                "Sketch '{}' has {} remaining degree(s) of freedom (free_vars={}, rank={}).",
                                solved_sk.id, solved_sk.dof, solved_sk.free_variables, solved_sk.jacobian_rank
                            ),
                            direction_for_ai: format!(
                                "Ask the user or confirm blueprint dimensions to lock the remaining {} DoF on 2D sketch '{}' before committing extrusion/STEP export.",
                                solved_sk.dof, solved_sk.id
                            ),
                            impact_on_blueprint: vec![format!("sketches.{}.constraints", solved_sk.id)],
                        });
                    } else if solved_sk.status == "over_constrained" {
                        directions.push(DecisionDirection {
                            axis: "sketch_overconstrained".to_string(),
                            priority: "high".to_string(),
                            trigger_evidence: format!(
                                "Sketch '{}' has conflicting constraints (max_residual={:.3e}).",
                                solved_sk.id, solved_sk.max_residual
                            ),
                            direction_for_ai: format!(
                                "Resolve conflicting constraints on 2D sketch '{}' before building geometry.",
                                solved_sk.id
                            ),
                            impact_on_blueprint: vec![format!("sketches.{}.constraints", solved_sk.id)],
                        });
                    } else if solved_sk.status == "invalid_geometry" {
                        let first = solved_sk
                            .offending_constraints
                            .first()
                            .map(|o| o.label.as_str())
                            .unwrap_or("invalid_hole_or_profile");
                        directions.push(DecisionDirection {
                            axis: "sketch_invalid_geometry".to_string(),
                            priority: "high".to_string(),
                            trigger_evidence: format!(
                                "Sketch '{}' has invalid 2D profile/hole geometry ({first}).",
                                solved_sk.id
                            ),
                            direction_for_ai: format!(
                                "Fix overlapping, outside, or boundary-crossing holes/edges on 2D sketch '{}' before extruding or exporting STEP.",
                                solved_sk.id
                            ),
                            impact_on_blueprint: vec![format!("sketches.{}", solved_sk.id)],
                        });
                    }
                }
            }
        }
    }

    let high_missing = missing_views
        .iter()
        .filter(|m| m.priority == "high")
        .count();
    let ready_to_sculpt = high_missing == 0;
    let mut readiness_notes = Vec::new();
    if ready_to_sculpt {
        readiness_notes.push(
            "All high-priority orthogonal, articulated, and hero sub-part references are observed."
                .to_string(),
        );
    } else {
        readiness_notes.push(format!(
            "{high_missing} high-priority visual reference view(s) missing; resolve user decision directions first, then generate missing views and trace them before sculpting."
        ));
    }
    if !has_contour {
        readiness_notes.push("Tip: run `bluedraft trace --contour` on orthographic views to extract smooth 2D silhouette curves directly into `solved_params.sculta`.".to_string());
    }

    MissingPiecesPlan {
        observed_views: observed.into_iter().collect(),
        measured_summary: serde_json::json!({
            "units": units_label,
            "width": measured_w,
            "height": measured_h,
            "depth": measured_d,
            "depth_measured": depth_is_measured,
            "parting_seam_y": parting_y_val,
            "has_contour_curves": has_contour,
        }),
        expandable_scopes,
        missing_views,
        decision_directions: directions,
        ready_to_sculpt,
        readiness_notes,
    }
}

/// One node in the recursive Russian-doll scope tree (`L0 -> L1 -> L2 -> L3`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScopeTreeNode {
    pub id: String,
    pub label: String,
    pub depth: u32,
    pub role: String,
    pub material_class: String,
    pub detail_level: String, // "proxy" | "shell" | "expanded"
    pub active: bool,         // false when inside a collapsed parent branch
    pub has_sub_blueprint: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sub_blueprint: Option<String>,
    pub ecad_ready: bool,
    pub mass_g: f64,
    pub size: [f64; 3],
    pub child_part_count: usize,
    pub child_joint_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub children: Vec<ScopeTreeNode>,
}

/// Complete recursive Russian-doll depth report for a blueprint tree.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScopeTreeReport {
    pub blueprint_name: String,
    pub root_path: String,
    pub units: String,
    pub active_max_depth: u32,
    pub max_depth_available: u32,
    pub active_leaf_parts: usize,
    pub total_possible_leaf_parts: usize,
    pub active_joints: usize,
    pub ecad_boards: Vec<String>,
    pub expandable_branches: Vec<String>,
    pub collapsible_branches: Vec<String>,
    pub nodes: Vec<ScopeTreeNode>,
}

/// Recursively inspect a blueprint tree (including collapsed `sub_blueprint` branches!) so users
/// and AI agents can see the full `L0 -> L1 -> L2` Russian-doll depth structure and toggle any branch.
pub fn build_scope_tree(root_path: &std::path::Path) -> anyhow::Result<ScopeTreeReport> {
    use crate::hierarchy::load_spec_file;
    use crate::schema::MaterialClass;
    use crate::solve::solve_blueprint;

    let root_spec = load_spec_file(root_path)?;
    let root_solved = solve_blueprint(&root_spec)?;
    let mut visited = BTreeSet::new();
    let canon = std::fs::canonicalize(root_path).unwrap_or_else(|_| root_path.to_path_buf());
    visited.insert(canon);

    let mut active_max_depth = 0u32;
    let mut max_depth_available = 0u32;
    let mut active_leaf_parts = 0usize;
    let mut total_possible_leaf_parts = 0usize;
    let mut active_joints = root_solved.joints.len();
    let mut ecad_boards = Vec::new();
    let mut expandable_branches = Vec::new();
    let mut collapsible_branches = Vec::new();

    fn walk_parts(
        solved: &crate::solve::SolvedBlueprint,
        dir: &std::path::Path,
        depth: u32,
        branch_active: bool,
        visited: &mut BTreeSet<std::path::PathBuf>,
        active_max_depth: &mut u32,
        max_depth_available: &mut u32,
        active_leaf_parts: &mut usize,
        total_possible_leaf_parts: &mut usize,
        active_joints: &mut usize,
        ecad_boards: &mut Vec<String>,
        expandable_branches: &mut Vec<String>,
        collapsible_branches: &mut Vec<String>,
    ) -> Vec<ScopeTreeNode> {
        let mut out = Vec::new();
        for p in &solved.parts {
            let dl_str = match p.detail_level {
                DetailLevel::Proxy => "proxy",
                DetailLevel::Shell => "shell",
                DetailLevel::Expanded => "expanded",
            };
            let is_ecad = p.material_class == MaterialClass::PcbFr4;
            if is_ecad {
                ecad_boards.push(p.id.clone());
            }

            let mut children = Vec::new();
            let mut child_part_count = 0usize;
            let mut child_joint_count = 0usize;
            let has_sub = p.sub_blueprint.is_some();

            if let Some(ref sb) = p.sub_blueprint {
                let child_path = dir.join(sb);
                if child_path.exists() {
                    let c_canon =
                        std::fs::canonicalize(&child_path).unwrap_or_else(|_| child_path.clone());
                    if visited.insert(c_canon.clone()) {
                        if let Ok(cspec) = load_spec_file(&child_path) {
                            if let Ok(csolved) = solve_blueprint(&cspec) {
                                let child_active =
                                    branch_active && p.detail_level == DetailLevel::Expanded;
                                *max_depth_available = (*max_depth_available).max(depth + 1);
                                if child_active {
                                    *active_max_depth = (*active_max_depth).max(depth + 1);
                                    *active_joints += csolved.joints.len();
                                }
                                child_part_count = csolved.parts.len();
                                child_joint_count = csolved.joints.len();
                                let cdir = child_path.parent().unwrap_or(dir);
                                children = walk_parts(
                                    &csolved,
                                    cdir,
                                    depth + 1,
                                    child_active,
                                    visited,
                                    active_max_depth,
                                    max_depth_available,
                                    active_leaf_parts,
                                    total_possible_leaf_parts,
                                    active_joints,
                                    ecad_boards,
                                    expandable_branches,
                                    collapsible_branches,
                                );
                            }
                        }
                        visited.remove(&c_canon);
                    }
                }
            }

            if children.is_empty() {
                *total_possible_leaf_parts += 1;
                if branch_active {
                    *active_leaf_parts += 1;
                }
            } else if branch_active && p.detail_level != DetailLevel::Expanded {
                // Collapsed branch counts as 1 proxy/shell part when active
                *active_leaf_parts += 1;
            }

            if branch_active {
                if p.detail_level == DetailLevel::Expanded && has_sub {
                    collapsible_branches.push(p.id.clone());
                } else if p.detail_level == DetailLevel::Proxy
                    || (p.detail_level == DetailLevel::Shell
                        && (has_sub
                            || matches!(
                                p.role,
                                PartRole::Removable | PartRole::Internal | PartRole::Structure
                            )))
                {
                    expandable_branches.push(p.id.clone());
                }
            }

            out.push(ScopeTreeNode {
                id: p.id.clone(),
                label: p.label.clone(),
                depth,
                role: format!("{:?}", p.role).to_ascii_lowercase(),
                material_class: format!("{:?}", p.material_class).to_ascii_lowercase(),
                detail_level: dl_str.to_string(),
                active: branch_active,
                has_sub_blueprint: has_sub,
                sub_blueprint: p.sub_blueprint.clone(),
                ecad_ready: is_ecad,
                mass_g: p.mass_g,
                size: p.size,
                child_part_count,
                child_joint_count,
                children,
            });
        }
        out
    }

    let base_dir = root_path.parent().unwrap_or(std::path::Path::new("."));
    let nodes = walk_parts(
        &root_solved,
        base_dir,
        0,
        true,
        &mut visited,
        &mut active_max_depth,
        &mut max_depth_available,
        &mut active_leaf_parts,
        &mut total_possible_leaf_parts,
        &mut active_joints,
        &mut ecad_boards,
        &mut expandable_branches,
        &mut collapsible_branches,
    );

    Ok(ScopeTreeReport {
        blueprint_name: root_solved.name,
        root_path: root_path.display().to_string(),
        units: root_solved.units.label().to_string(),
        active_max_depth,
        max_depth_available,
        active_leaf_parts,
        total_possible_leaf_parts,
        active_joints,
        ecad_boards,
        expandable_branches,
        collapsible_branches,
        nodes,
    })
}

/// Format a `ScopeTreeReport` into a crisp human-readable ASCII Russian-doll hierarchy tree.
pub fn format_scope_tree_text(rep: &ScopeTreeReport) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(
        s,
        "BlueDraft Russian-Doll Tree — {} (active depth L{} / max available L{} | {} active parts / {} full | {} joints)",
        rep.blueprint_name,
        rep.active_max_depth,
        rep.max_depth_available,
        rep.active_leaf_parts,
        rep.total_possible_leaf_parts,
        rep.active_joints
    );

    fn render_nodes(s: &mut String, nodes: &[ScopeTreeNode], prefix: &str) {
        for (i, n) in nodes.iter().enumerate() {
            let is_last = i + 1 == nodes.len();
            let branch = if is_last { "└── " } else { "├── " };
            let badge = match (n.detail_level.as_str(), n.active) {
                (_, false) => "[INACTIVE]",
                ("expanded", true) => "[EXPANDED]",
                ("proxy", true) => "[PROXY]   ",
                _ => "[SHELL]   ",
            };
            let mut extra = String::new();
            if n.ecad_ready {
                extra.push_str(" [ECAD-READY]");
            }
            if let Some(ref sb) = n.sub_blueprint {
                if n.detail_level == "expanded" {
                    let _ = write!(
                        extra,
                        " -> {} ({} parts, {} joints)",
                        sb, n.child_part_count, n.child_joint_count
                    );
                } else {
                    let _ = write!(
                        extra,
                        " (collapsed — {} parts available in {})",
                        n.child_part_count, sb
                    );
                }
            }
            let _ = writeln!(
                s,
                "{prefix}{branch}[L{}] {:<22} {badge} ({}, {:.1}x{:.1}x{:.1}){extra}",
                n.depth, n.id, n.role, n.size[0], n.size[1], n.size[2]
            );
            if !n.children.is_empty() {
                let next_prefix = format!("{prefix}{}", if is_last { "    " } else { "│   " });
                render_nodes(s, &n.children, &next_prefix);
            }
        }
    }

    render_nodes(&mut s, &rep.nodes, "");
    let _ = writeln!(
        s,
        "\nDepth controls:\n  • Build surface/proxy only : bluedraft build {} --max-depth 0 --skip-bake\n  • Toggle any single branch : bluedraft set-depth {} --part <id> --level proxy|shell|expanded",
        rep.root_path, rep.root_path
    );
    s
}
