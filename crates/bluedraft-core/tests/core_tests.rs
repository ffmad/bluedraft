use bluedraft_core::hierarchy::{
    assemble_glbs, emit_child_sculpt_brief, solve_recursive, spawn_child_blueprint,
};
use bluedraft_core::mesh::{coplanar_zfight_area, TriMesh};
use bluedraft_core::plan::analyze_missing_pieces;
use bluedraft_core::schema::*;
use bluedraft_core::solve::{run_query, solve_blueprint, try_var_overrides, QueryRequest};
use bluedraft_core::standards::lookup_standard;
use bluedraft_core::trace::ReferenceProfile;
use glam::{DVec2, DVec3};
use std::collections::BTreeMap;

fn make_box_spec() -> BlueprintSpec {
    let mut vars = BTreeMap::new();
    vars.insert("W".to_string(), VarInput::Number(64.0));
    vars.insert("H".to_string(), VarInput::Number(48.0));
    vars.insert("D".to_string(), VarInput::Number(26.0));
    vars.insert("wall_t".to_string(), VarInput::Number(1.6));
    vars.insert(
        "bat_y".to_string(),
        VarInput::Detailed(VarDetail {
            expr: None,
            initial: Some(1.0), // Intentionally too low so solver must optimize it inside shell!
            min: Some(1.0),
            max: Some(12.0),
            provenance: Provenance::Solved,
            note: None,
        }),
    );

    BlueprintSpec {
        meta: MetaSpec {
            name: "test_enclosure".to_string(),
            category: "product".to_string(),
            units: Units::Mm,
            description: "Unit test enclosure".to_string(),
            budget: Default::default(),
            evidence: None,
        },
        envelope: EnvelopeSpec {
            implicit: false,
            source: None,
            shape: "rounded_box".to_string(),
            width: ExprOrNum::Expr("W".to_string()),
            height: ExprOrNum::Expr("H".to_string()),
            depth: ExprOrNum::Expr("D".to_string()),
            corner_radius: ExprOrNum::Num(6.0),
            wall_thickness: ExprOrNum::Expr("wall_t".to_string()),
            parting_y: Some(ExprOrNum::Num(31.0)),
            origin: [
                ExprOrNum::Num(0.0),
                ExprOrNum::Num(0.0),
                ExprOrNum::Num(0.0),
            ],
            loft_stations: Vec::new(),
            parent_blueprint: None,
            parent_part_id: None,
        },
        vars,
        ports: Vec::new(),
        parts: vec![
            PartSpec {
                id: "lower_shell".to_string(),
                label: "Lower Shell".to_string(),
                role: PartRole::ShellOuter,
                layer: "base".to_string(),
                standard: None,
                shape: ShapeKind::RoundedBox,
                pos: [
                    ExprOrNum::Num(0.0),
                    ExprOrNum::Num(15.5),
                    ExprOrNum::Num(0.0),
                ],
                size: Some([
                    ExprOrNum::Expr("W".to_string()),
                    ExprOrNum::Num(31.0),
                    ExprOrNum::Expr("D".to_string()),
                ]),
                corner_radius: Some(ExprOrNum::Num(6.0)),
                rot_deg: [0.0; 3],
                material_class: Some(MaterialClass::AnodizedMetal),
                color: None,
                density_g_cm3: Some(1.5),
                fill_factor: Some(0.25),
                explode_vec: [0.0, -10.0, 0.0],
                parent: None,
                mesh_patterns: vec!["lower_shell*".to_string()],
                provenance: Provenance::Measured,
                inside_envelope: Some(false),
                min_bevel: Some(0.5),
                detail_level: DetailLevel::Shell,
                sub_blueprint: None,
                sub_glb: None,
                ecad_source: None,
                mount_port: None,
                mirror_axis: None,
            },
            PartSpec {
                id: "battery".to_string(),
                label: "Battery".to_string(),
                role: PartRole::Internal,
                layer: "base".to_string(),
                standard: Some("lipo_502035".to_string()),
                shape: ShapeKind::Box,
                pos: [
                    ExprOrNum::Num(0.0),
                    ExprOrNum::Expr("bat_y".to_string()),
                    ExprOrNum::Num(0.0),
                ],
                size: None,
                corner_radius: None,
                rot_deg: [0.0; 3],
                material_class: None,
                color: None,
                density_g_cm3: None,
                fill_factor: None,
                explode_vec: [0.0, 0.0, 0.0],
                parent: None,
                mesh_patterns: vec!["battery*".to_string()],
                provenance: Provenance::Standard,
                inside_envelope: Some(true),
                min_bevel: None,
                detail_level: DetailLevel::Proxy,
                sub_blueprint: None,
                sub_glb: None,
                ecad_source: None,
                mount_port: None,
                mirror_axis: None,
            },
        ],
        joints: Vec::new(),
        sequences: Vec::new(),
        constraints: vec![
            ConstraintSpec::Grounded {
                part: "lower_shell".to_string(),
                tolerance: 0.05,
            },
            ConstraintSpec::Inside {
                part: "battery".to_string(),
                container: None,
                margin: Some(ExprOrNum::Expr("wall_t".to_string())),
            },
        ],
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
    }
}

#[test]
fn test_plan_missing_is_domain_agnostic_and_detects_gaps() {
    let front_only = ReferenceProfile {
        width_anchored: true,
        height_anchored: false,
        source_path: "concept.png".into(),
        source_kind: "image_2d".into(),
        view: "front".into(),
        units: Units::Mm,
        width: 64.0,
        height: 51.2,
        depth: None,
        aspect_w_over_h: 1.25,
        estimated_corner_radius: 12.0,
        estimated_top_corner_radius: 12.0,
        estimated_bottom_corner_radius: 12.0,
        parting_seam_y: Some(34.0),
        parting_seam_ratio: Some(0.66),
        upper_zone_hex: Some("#555555".into()),
        lower_zone_hex: Some("#aaaaaa".into()),
        features: Vec::new(),
        loft_stations: Vec::new(),
        contour_pts: vec![[-32.0, 0.0], [32.0, 0.0], [32.0, 51.2], [-32.0, 51.2]],
        image_bbox_px: None,
    };
    let plan = analyze_missing_pieces(&[front_only], None);
    assert!(!plan.ready_to_sculpt);
    let ids: Vec<&str> = plan
        .missing_views
        .iter()
        .map(|v| v.view_id.as_str())
        .collect();
    assert!(ids.contains(&"side_ortho"));
    assert!(ids.contains(&"back_ortho"));
    assert!(ids.contains(&"articulated_open"));
    let serialized = serde_json::to_string(&plan).unwrap().to_lowercase();
    assert!(
        !serialized.contains("earbud"),
        "plan.rs must never hardcode domain terms"
    );
    assert!(
        !serialized.contains("warzone"),
        "plan.rs must never hardcode domain terms"
    );
}

#[test]
fn test_standards_catalog_lookup() {
    let usbc = lookup_standard("usb_c_receptacle").unwrap();
    assert!((usbc.size_mm[0] - 8.94).abs() < 1e-6);
    assert!(lookup_standard("earbud_in_ear").is_some());
    assert!(lookup_standard("human_seated_cockpit").is_some());
}

#[test]
fn test_bounded_free_var_solver_and_queries() {
    let spec = make_box_spec();
    let solved = solve_blueprint(&spec).unwrap();
    assert!(
        solved.passed,
        "solver should lift bat_y inside envelope: {:?}",
        solved.constraints
    );
    assert!(solved.vars["bat_y"] > 4.0);

    let cav = run_query(
        &solved,
        &QueryRequest::CavityAt {
            x: 0.0,
            z: 0.0,
            wall_margin: None,
        },
    );
    assert!(cav.ok);
    assert!(cav.data["clear_height"].as_f64().unwrap() > 40.0);

    let mb = run_query(
        &solved,
        &QueryRequest::MaxBox {
            avoid: vec!["battery".to_string()],
            y_min: Some(12.0),
            y_max: Some(30.0),
            margin: None,
        },
    );
    assert!(mb.ok);
    assert!(mb.data["volume"].as_f64().unwrap() > 5000.0);

    let mut ov = BTreeMap::new();
    ov.insert("bat_y".to_string(), 0.5);
    let (try_rep, _) = try_var_overrides(&spec, &ov).unwrap();
    assert!(!try_rep.after_passed);
}

#[test]
fn test_coplanar_zfight_same_vs_opposite_normal() {
    let quad_a = TriMesh::new(
        "a".into(),
        "a".into(),
        "mat_a".into(),
        Some(0),
        vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(10.0, 0.0, 0.0),
            DVec3::new(10.0, 10.0, 0.0),
            DVec3::new(0.0, 10.0, 0.0),
        ],
        vec![DVec3::Z; 4],
        vec![DVec2::ZERO; 4],
        vec![[0, 1, 2], [0, 2, 3]],
    );
    // Same-facing overlapping quad -> Z-fighting!
    let quad_same = TriMesh::new(
        "b".into(),
        "b".into(),
        "mat_b".into(),
        Some(1),
        vec![
            DVec3::new(5.0, 0.0, 0.0),
            DVec3::new(15.0, 0.0, 0.0),
            DVec3::new(15.0, 10.0, 0.0),
            DVec3::new(5.0, 10.0, 0.0),
        ],
        vec![DVec3::Z; 4],
        vec![DVec2::ZERO; 4],
        vec![[0, 1, 2], [0, 2, 3]],
    );
    // Opposite-facing mated quad -> NOT Z-fighting!
    let quad_opp = TriMesh::new(
        "c".into(),
        "c".into(),
        "mat_c".into(),
        Some(2),
        vec![
            DVec3::new(5.0, 0.0, 0.0),
            DVec3::new(15.0, 10.0, 0.0),
            DVec3::new(15.0, 0.0, 0.0),
            DVec3::new(5.0, 10.0, 0.0),
        ],
        vec![-DVec3::Z; 4],
        vec![DVec2::ZERO; 4],
        vec![[0, 1, 2], [0, 3, 1]],
    );

    let area_same = coplanar_zfight_area(&quad_a, &quad_same, 0.02);
    let area_opp = coplanar_zfight_area(&quad_a, &quad_opp, 0.02);
    assert!(
        (area_same - 50.0).abs() < 0.5,
        "expected 50.0, got {area_same}"
    );
    assert!(
        area_opp < 1e-6,
        "opposite-facing mated planes should be 0, got {area_opp}"
    );
}

#[test]
fn test_v03_russian_doll_spawn_solve_recursive_and_scope_plan() {
    let tmp = std::env::temp_dir().join("bluedraft_v03_rec_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("sub")).unwrap();

    let mut parent = make_box_spec();
    // Add an attached mating port on the battery slot to test port inheritance
    parent.ports.push(PortSpec {
        id: "bat_connector".to_string(),
        kind: "electrical".to_string(),
        pos: [
            ExprOrNum::Num(0.0),
            ExprOrNum::Expr("bat_y".to_string()),
            ExprOrNum::Num(10.0),
        ],
        normal: [0.0, 0.0, 1.0],
        size: [
            ExprOrNum::Num(4.0),
            ExprOrNum::Num(2.0),
            ExprOrNum::Num(2.0),
        ],
        part_id: Some("battery".to_string()),
        partner_port: None,
        tolerance: 0.25,
    });

    // 1. Scope-gated plan reports expandable_scopes & recursive_scope_depth with zero hardcoded domain words
    let plan = analyze_missing_pieces(&[], Some(&parent));
    assert!(
        plan.expandable_scopes
            .iter()
            .any(|s| s.scope_id == "battery" && s.current_level == "proxy"),
        "expected battery slot in expandable_scopes: {:?}",
        plan.expandable_scopes
    );
    assert!(
        plan.decision_directions
            .iter()
            .any(|d| d.axis == "recursive_scope_depth"),
        "expected recursive_scope_depth decision direction"
    );
    let plan_json = serde_json::to_string(&plan).unwrap().to_lowercase();
    assert!(!plan_json.contains("espresso"));
    assert!(!plan_json.contains("earbud"));

    // 2. Spawn child blueprint from parent's battery slot
    let parent_path = tmp.join("parent.bp.toml");
    let child_path = tmp.join("sub/battery.bp.toml");
    let (mut child_spec, updated_parent) =
        spawn_child_blueprint(&parent, &parent_path, "battery", &child_path).unwrap();
    assert_eq!(
        child_spec.envelope.parent_part_id.as_deref(),
        Some("battery")
    );
    assert_eq!(child_spec.ports.len(), 1, "expected inherited port");

    std::fs::write(
        &parent_path,
        toml::to_string_pretty(&updated_parent).unwrap(),
    )
    .unwrap();
    std::fs::write(&child_path, toml::to_string_pretty(&child_spec).unwrap()).unwrap();

    // 3. Recursive solve passes and rolls up actual child mass
    let rec_ok = solve_recursive(&parent_path).unwrap();
    assert!(
        rec_ok.all_passed,
        "recursive solve failed: {:?}",
        rec_ok.contract_errors
    );
    assert_eq!(rec_ok.total_blueprints_solved, 2);
    assert_eq!(rec_ok.children.len(), 1);
    assert!(rec_ok.children[0].fits_parent_envelope);
    assert!(rec_ok.children[0].port_mismatches.is_empty());

    // 4. Overflow child width beyond parent slot -> contract failure caught!
    child_spec
        .vars
        .insert("W".to_string(), VarInput::Number(50.0));
    std::fs::write(&child_path, toml::to_string_pretty(&child_spec).unwrap()).unwrap();
    let rec_fail = solve_recursive(&parent_path).unwrap();
    assert!(
        !rec_fail.all_passed,
        "overflowing child should fail recursive contract check"
    );
    assert!(!rec_fail.contract_errors.is_empty());

    // 5. Pure-Rust GLB assembly merges minimal parent + child GLBs cleanly
    let make_min_glb = |path: &std::path::Path, node_name: &str| {
        let mut bin = Vec::new();
        // 3 vertices (pos) + 3 indices (u16)
        let verts: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]];
        for v in verts {
            for c in v {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let idxs: [u16; 3] = [0, 1, 2];
        for i in idxs {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let j = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "name": node_name, "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1, "material": 0 }] }],
            "materials": [{ "name": format!("{node_name}_mat"), "pbrMetallicRoughness": { "baseColorFactor": [0.5, 0.5, 0.5, 1.0] } }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 6, "target": 34963 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0,0.0,0.0], "max": [0.01,0.01,0.0] },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ]
        });
        let mut jb = serde_json::to_vec(&j).unwrap();
        while !jb.len().is_multiple_of(4) {
            jb.push(b' ');
        }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&jb);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(b"BIN\0");
        out.extend_from_slice(&bin);
        std::fs::write(path, out).unwrap();
    };
    let root_glb = tmp.join("root.glb");
    let child_glb = tmp.join("sub/battery.glb");
    let out_glb = tmp.join("assembled.glb");
    make_min_glb(&root_glb, "lower_shell");
    make_min_glb(&child_glb, "cell_core");

    let rep = assemble_glbs(&parent_path, &root_glb, &BTreeMap::new(), &out_glb).unwrap();
    assert_eq!(rep.children_mounted.len(), 1);
    assert_eq!(rep.children_mounted[0].part_id, "battery");
    assert_eq!(rep.total_meshes, 2);
    assert!(out_glb.exists());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v031_schema_aliases_and_child_sculpt_brief() {
    // 1. Forgiving aliases eliminate TOML parse retries while serializing canonically
    let aliased_toml = r#"
[meta]
name = "alias_test"
units = "mm"

[envelope]
width = 100.0
height = 80.0
depth = 60.0

[[parts]]
id = "shell"
role = "hardware"
material_class = "brushed_metal"
provenance = "measured"
pos = [0.0, 40.0, 0.0]
size = [100.0, 80.0, 60.0]

[[parts]]
id = "knob"
role = "shell"
material_class = "matte_plastic"
provenance = "inferred"
pos = [0.0, 20.0, 35.0]
size = [10.0, 10.0, 6.0]

[[constraints]]
kind = "no_overlap"
a = "shell"
b = "knob"
min_gap = 1.0

[[constraints]]
kind = "stable_com"
base_part = "shell"
inset_margin = 5.0

[[material_rules]]
name_glob = "*knob*"
roughness_min = 0.3
roughness_max = 0.7
"#;
    let bp: BlueprintSpec = toml::from_str(aliased_toml).expect("aliases should parse cleanly");
    assert_eq!(bp.parts[0].role, PartRole::PortHardware);
    assert_eq!(
        bp.parts[0].material_class,
        Some(MaterialClass::BrushedSteel)
    );
    assert_eq!(bp.parts[0].provenance, Provenance::Measured);
    assert_eq!(
        bp.parts[1].material_class,
        Some(MaterialClass::MattePolymer)
    );
    assert_eq!(bp.material_rules[0].part_or_material, "*knob*");

    // 2. Schema reference covers canonical enums & CLI commands
    let s_txt = schema_reference_text();
    assert!(s_txt.contains("brushed_steel"));
    assert!(s_txt.contains("--emit-brief"));
    let s_json = schema_reference_json();
    assert!(s_json["enums"]["constraint_kind"].as_array().unwrap().len() >= 7);

    // 3. Parallel child sculpting brief emits exact pre-converted Sculta Z-up coords
    let tmp = std::env::temp_dir().join("bluedraft_v031_brief_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("sub")).unwrap();
    let mut parent = make_box_spec();
    parent.ports.push(PortSpec {
        id: "bat_plug".to_string(),
        kind: "electrical".to_string(),
        pos: [
            ExprOrNum::Num(4.0),
            ExprOrNum::Expr("bat_y".to_string()),
            ExprOrNum::Num(10.0),
        ],
        normal: [0.0, 0.0, 1.0],
        size: [
            ExprOrNum::Num(4.0),
            ExprOrNum::Num(2.0),
            ExprOrNum::Num(2.0),
        ],
        part_id: Some("battery".to_string()),
        partner_port: None,
        tolerance: 0.25,
    });
    let parent_path = tmp.join("root.bp.toml");
    let child_path = tmp.join("sub/battery.bp.toml");
    let (child, _) = spawn_child_blueprint(&parent, &parent_path, "battery", &child_path).unwrap();
    let brief = emit_child_sculpt_brief(&child, &child_path).unwrap();
    assert!(brief.contains("Parallel Subagent Sculpt Brief"));
    assert!(brief.contains("bat_plug"));
    assert!(brief.contains("sculta eval"));
    assert!(brief.contains("tube("));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v04_kinematics_sequences_and_recursive_joint_rollup() {
    use bluedraft_core::hierarchy::solve_blueprint_tree;
    use bluedraft_core::schema::{JointKind, MotionProfile};

    let tmp = std::env::temp_dir().join("bluedraft_v04_kinematics_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("sub")).unwrap();

    let child_toml = r#"
[meta]
name = "child_caliber"
units = "mm"

[envelope]
shape = "box"
width = 30.0
height = 30.0
depth = 6.0

[[parts]]
id = "balance_wheel"
role = "internal"
shape = "cylinder"
pos = [-5.0, 20.0, 0.0]
size = [8.0, 8.0, 1.5]
material_class = "copper_gold"
mesh_patterns = ["*balance_wheel*"]

[[joints]]
id = "oscillate_balance"
kind = "oscillate"
part_ids = ["balance_wheel"]
pivot = [-5.0, 20.0, 0.0]
axis = [0.0, 0.0, -1.0]
range = [-270.0, 270.0]
freq_hz = 4.0
"#;
    std::fs::write(tmp.join("sub/caliber.bp.toml"), child_toml).unwrap();

    let root_toml = r#"
[meta]
name = "root_watch"
units = "mm"

[envelope]
shape = "box"
width = 42.0
height = 48.0
depth = 14.0

[[parts]]
id = "caseback"
role = "shell_lid"
shape = "cylinder"
pos = [0.0, 24.0, -5.0]
size = [38.0, 38.0, 3.0]
material_class = "brushed_steel"
mesh_patterns = ["*caseback*"]

[[parts]]
id = "crown"
role = "port_hardware"
shape = "cylinder"
pos = [22.0, 24.0, 0.0]
size = [4.0, 7.0, 6.0]
material_class = "brushed_steel"
mesh_patterns = ["*crown*"]

[[parts]]
id = "caliber_bay"
role = "internal"
detail_level = "expanded"
sub_blueprint = "sub/caliber.bp.toml"
shape = "cylinder"
pos = [0.0, 24.0, -1.0]
size = [30.0, 30.0, 6.0]
material_class = "brushed_steel"

[[joints]]
id = "unscrew_back"
kind = "screw"
part_ids = ["caseback"]
pivot = [0.0, 24.0, -5.0]
axis = [0.0, 0.0, -1.0]
range = [0.0, 720.0]
pitch_per_rev = 5.5

[[joints]]
id = "pull_crown"
kind = "slide"
part_ids = ["crown"]
pivot = [22.0, 24.0, 0.0]
axis = [1.0, 0.0, 0.0]
range = [0.0, 1.5]

[[joints]]
id = "wind_crown"
kind = "spin"
part_ids = ["crown"]
parent_joint = "pull_crown"
pivot = [22.0, 24.0, 0.0]
axis = [1.0, 0.0, 0.0]
range = [0.0, 360.0]
motion_profile = "continuous"

[[sequences]]
id = "inspect_caliber"
label = "Inspect Caliber"
camera = "back"
duration_s = 5.0
loop = true

[[sequences.steps]]
joint = "unscrew_back"
start_s = 0.0
duration_s = 1.5
easing = "smooth"

[[sequences.steps]]
joint = "oscillate_balance"
start_s = 1.5
duration_s = 2.0
easing = "linear"
"#;
    let root_path = tmp.join("root.bp.toml");
    std::fs::write(&root_path, root_toml).unwrap();

    let solved = solve_blueprint_tree(&root_path).expect("v0.4 tree solve should succeed");
    assert_eq!(solved.sequences.len(), 1);
    assert_eq!(solved.sequences[0].id, "inspect_caliber");
    assert_eq!(solved.sequences[0].loop_play, Some(true));

    // Check helical screw math: 720 deg @ 5.5 mm/rev along (0,0,-1) => delta = (0, 0, -11.0)
    let j_screw = solved
        .joints
        .iter()
        .find(|j| j.id == "unscrew_back")
        .unwrap();
    assert_eq!(j_screw.kind, JointKind::Screw);
    let (delta, _) = j_screw.delta_at(720.0);
    assert!(
        (delta.z - (-11.0)).abs() < 1e-6,
        "expected -11.0mm travel, got {}",
        delta.z
    );

    // Check child joint rolled up into root world space:
    // caliber_bay slot bottom-center = (0, 24 - 15, -1) = (0, 9, -1)
    // child pivot = (-5, 20, 0) => world pivot = (-5, 29, -1)
    let j_bal = solved
        .joints
        .iter()
        .find(|j| j.id == "oscillate_balance")
        .expect("child joint must roll up");
    assert_eq!(j_bal.kind, JointKind::Oscillate);
    assert_eq!(j_bal.freq_hz, Some(4.0));
    assert!((j_bal.pivot[0] - (-5.0)).abs() < 1e-3);
    assert!((j_bal.pivot[1] - 29.0).abs() < 1e-3);
    assert!((j_bal.pivot[2] - (-1.0)).abs() < 1e-3);

    // Check child leaf part rolled up with its exact material_class (CopperGold)
    let p_bal = solved
        .parts
        .iter()
        .find(|p| p.id == "balance_wheel")
        .expect("child part must roll up");
    assert_eq!(p_bal.material_class, MaterialClass::CopperGold);

    // Check parent_joint & motion_profile preserved
    let j_wind = solved.joints.iter().find(|j| j.id == "wind_crown").unwrap();
    assert_eq!(j_wind.parent_joint.as_deref(), Some("pull_crown"));
    assert_eq!(j_wind.motion_profile, Some(MotionProfile::Continuous));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v05_sim_declarative_displays_and_rollup() {
    use bluedraft_core::hierarchy::solve_blueprint_tree;

    let tmp = std::env::temp_dir().join("bluedraft_v05_sim_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("sub")).unwrap();

    let child_toml = r#"
[meta]
name = "tilting_screen_unit"
units = "mm"

[envelope]
shape = "box"
width = 60.0
height = 40.0
depth = 4.0

[[parts]]
id = "rear_lcd_panel"
role = "optics"
shape = "box"
pos = [0.0, 20.0, -1.5]
size = [54.0, 36.0, 1.0]
material_class = "glossy_polymer"
mesh_patterns = ["*rear_lcd_panel*"]

[[sim.displays]]
id = "rear_lcd"
target_part = "rear_lcd_panel"
size_mm = [52.0, 34.0]
resolution = [320, 220]
pos = [0.0, 20.0, -2.0]
normal = [0.0, 0.0, -1.0]
up = [0.0, 1.0, 0.0]
offset_mm = 0.05
theme = "lcd_color"
power_var = "power_on"

[[sim.displays.widgets]]
kind = "text"
rect = [0.05, 0.05, 0.9, 0.2]
bind = "mode"
"#;
    let child_path = tmp.join("sub/lcd.bp.toml");
    std::fs::write(&child_path, child_toml).unwrap();

    let root_toml = r##"
[meta]
name = "mechatronic_device"
units = "mm"

[envelope]
shape = "box"
width = 100.0
height = 60.0
depth = 20.0

[[parts]]
id = "body"
role = "shell_outer"
shape = "box"
pos = [0.0, 30.0, 0.0]
size = [100.0, 60.0, 20.0]
material_class = "anodized_metal"
mesh_patterns = ["*body*"]

[[parts]]
id = "lcd_slot"
role = "optics"
detail_level = "expanded"
sub_blueprint = "sub/lcd.bp.toml"
shape = "box"
pos = [0.0, 30.0, -10.0]
size = [60.0, 40.0, 4.0]
material_class = "glossy_polymer"
mesh_patterns = ["*lcd*"]

[[sim.vars]]
id = "power_on"
kind = "bool"
initial = true

[[sim.vars]]
id = "mode"
kind = "enum"
initial = "STOP"
values = ["STOP", "PLAY", "REC"]

[[sim.indicators]]
id = "rec_tally"
target_part = "body"
color = "#FF3B30"
behavior = "pulse"
active_if = "power_on && mode == 'REC'"
"##;
    let root_path = tmp.join("root.bp.toml");
    std::fs::write(&root_path, root_toml).unwrap();

    let solved = solve_blueprint_tree(&root_path).expect("v0.5 sim tree solve should succeed");
    let sim = solved.sim.expect("rolled-up sim spec should be present");
    assert_eq!(sim.vars.len(), 2);
    assert_eq!(sim.indicators.len(), 1);
    assert_eq!(sim.displays.len(), 1, "child display must roll up to root");
    let disp = &sim.displays[0];
    assert_eq!(disp.id, "rear_lcd");
    // lcd_slot bottom-center = (0, 30 - 20, -10) = (0, 10, -10); child pos = (0, 20, -2) => (0, 30, -12)
    let pos = disp.pos.unwrap();
    assert!((pos[1] - 30.0).abs() < 1e-3, "got y={}", pos[1]);
    assert!((pos[2] - (-12.0)).abs() < 1e-3, "got z={}", pos[2]);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v06_publish_stl_3mf_sha256_and_crc32() {
    use bluedraft_core::mesh::TriMesh;
    use bluedraft_core::publish::{crc32_ieee, export_3mf_mm, export_binary_stl_mm, sha256_hex};
    use glam::DVec3;

    // Standard FIPS 180-4 & IEEE 802.3 test vectors
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

    // Build a simple watertight unit cube in mm (Y=10..20 so grounding shifts min Z to 0)
    let verts = vec![
        DVec3::new(0.0, 10.0, 0.0),
        DVec3::new(10.0, 10.0, 0.0),
        DVec3::new(10.0, 20.0, 0.0),
        DVec3::new(0.0, 20.0, 0.0),
        DVec3::new(0.0, 10.0, 10.0),
        DVec3::new(10.0, 10.0, 10.0),
        DVec3::new(10.0, 20.0, 10.0),
        DVec3::new(0.0, 20.0, 10.0),
    ];
    let tris = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    let mesh = TriMesh::new(
        "cube_body".to_string(),
        "cube_body".to_string(),
        "anodized".to_string(),
        Some(0),
        verts,
        vec![],
        vec![],
        tris,
    );

    let bp_toml = r##"
[meta]
name = "publish_cube"
units = "mm"

[envelope]
shape = "box"
width = 10.0
height = 10.0
depth = 10.0

[[parts]]
id = "cube_body"
shape = "box"
pos = [5.0, 15.0, 5.0]
size = [10.0, 10.0, 10.0]
color = "#D98236"
mesh_patterns = ["cube_body"]
"##;
    let spec: BlueprintSpec = toml::from_str(bp_toml).unwrap();
    let solved = solve_blueprint(&spec).unwrap();

    let tmp = std::env::temp_dir().join("bluedraft_v06_publish_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let stl_path = tmp.join("cube.stl");
    let stl_tris =
        export_binary_stl_mm(std::slice::from_ref(&mesh), "publish_cube", &stl_path).unwrap();
    assert_eq!(stl_tris, 12);
    let stl_bytes = std::fs::read(&stl_path).unwrap();
    assert_eq!(stl_bytes.len(), 84 + 12 * 50);
    assert_eq!(
        u32::from_le_bytes(stl_bytes[80..84].try_into().unwrap()),
        12
    );

    let mf_path = tmp.join("cube.3mf");
    let mf_tris = export_3mf_mm(&[mesh], &solved, &mf_path).unwrap();
    assert_eq!(mf_tris, 12);
    let mf_bytes = std::fs::read(&mf_path).unwrap();
    // Valid ZIP header magic PK\x03\x04 and contains 3D/3dmodel.model + #D98236FF color
    assert_eq!(&mf_bytes[0..4], b"PK\x03\x04");
    let mf_text = String::from_utf8_lossy(&mf_bytes);
    assert!(mf_text.contains("3D/3dmodel.model"));
    assert!(mf_text.contains("#D98236FF"));
    assert!(mf_text.contains("z=\"0.0000\""));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v08_sha256_fips_vectors() {
    use bluedraft_core::build::sha256_hex;
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn test_v08_emit_ecad_contract() {
    use bluedraft_core::ecad::emit_ecad_constraints;

    let bp_toml = r##"
[meta]
name = "ecad_demo"
units = "mm"

[envelope]
shape = "rounded_box"
width = 70.0
height = 100.0
depth = 20.0
corner_radius = 4.0

[[ports]]
id = "usb_c_bottom"
kind = "usb_c"
pos = [0.0, 2.0, 2.0]
normal = [0.0, -1.0, 0.0]
size = [9.0, 2.0, 3.4]
part_id = "main_pcb"
tolerance = 0.3

[[parts]]
id = "front_shell"
role = "shell_outer"
shape = "rounded_box"
pos = [0.0, 50.0, 5.0]
size = [70.0, 100.0, 10.0]
material_class = "anodized_metal"

[[parts]]
id = "main_pcb"
label = "Main Logic PCB"
role = "internal"
shape = "rounded_box"
pos = [0.0, 50.0, 2.0]
size = [62.0, 92.0, 1.6]
corner_radius = 2.5
material_class = "pcb_fr4"

[[parts]]
id = "screw_tl"
role = "fastener"
standard = "screw_m2"
shape = "cylinder"
pos = [-26.0, 90.0, 0.0]
size = [2.0, 2.0, 12.0]
material_class = "brushed_steel"

[[parts]]
id = "btn_fire"
label = "Action Button"
role = "port_hardware"
shape = "cylinder"
pos = [16.0, 35.0, 8.0]
size = [8.0, 8.0, 3.0]
material_class = "glossy_polymer"

[[parts]]
id = "lipo_pack"
role = "internal"
shape = "box"
pos = [0.0, 30.0, -5.0]
size = [40.0, 50.0, 6.0]
material_class = "battery_cell"

[[joints]]
id = "press_fire"
kind = "slide"
part_ids = ["btn_fire"]
pivot = [16.0, 35.0, 8.0]
axis = [0.0, 0.0, -1.0]
range = [0.0, 0.8]
"##;

    let spec: BlueprintSpec = toml::from_str(bp_toml).unwrap();
    let solved = solve_blueprint(&spec).unwrap();
    let rep = emit_ecad_constraints(&solved, None).unwrap();

    assert_eq!(rep.schema_version, "bluedraft.ecad.v1");
    assert_eq!(rep.boards.len(), 1);
    let b = &rep.boards[0];
    assert_eq!(b.board_id, "main_pcb");
    assert!((b.outline.width_mm - 62.0).abs() < 0.01);
    assert!((b.outline.height_mm - 92.0).abs() < 0.01);
    assert!((b.outline.thickness_mm - 1.6).abs() < 0.01);
    assert!(!b.outline.outline_xy_mm.is_empty());

    // Coaxial fastener hole mapped to board-local (-26, +40)
    assert_eq!(b.mounting_holes.len(), 1);
    assert!((b.mounting_holes[0].xy_mm[0] - (-26.0)).abs() < 0.05);
    assert!((b.mounting_holes[0].xy_mm[1] - 40.0).abs() < 0.05);

    // USB-C port at bottom edge (0, -48)
    assert_eq!(b.ports.len(), 1);
    assert_eq!(b.ports[0].kind, "usb_c");
    assert_eq!(b.ports[0].face, "edge");
    assert!((b.ports[0].xy_mm[1] - (-48.0)).abs() < 0.05);

    // Action button actuator pad at (+16, -15) on front face
    assert!(b
        .actuator_pads
        .iter()
        .any(|p| p.id == "btn_fire" && p.face == "front" && (p.xy_mm[0] - 16.0).abs() < 0.05));

    // Rear battery keepout zone on back face
    assert!(b
        .keepouts
        .iter()
        .any(|k| k.id == "lipo_pack" && k.face == "back"));
}

/// Write a tiny valid single- or multi-box GLB (in meters) with optional texture & embedded sculta_decals.
fn write_test_glb(
    path: &std::path::Path,
    boxes: &[(&str, [f32; 3], [f32; 3], usize)],
    textured_mat: bool,
    decal_part: Option<&str>,
) {
    let mut bin = Vec::<u8>::new();
    let mut buffer_views = Vec::<serde_json::Value>::new();
    let mut accessors = Vec::<serde_json::Value>::new();
    let mut meshes = Vec::<serde_json::Value>::new();
    let mut nodes = Vec::<serde_json::Value>::new();

    let push_bv = |bin: &mut Vec<u8>,
                   bvs: &mut Vec<serde_json::Value>,
                   bytes: &[u8],
                   target: Option<u32>|
     -> usize {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let off = bin.len();
        bin.extend_from_slice(bytes);
        let mut v =
            serde_json::json!({ "buffer": 0, "byteOffset": off, "byteLength": bytes.len() });
        if let Some(t) = target {
            v["target"] = serde_json::json!(t);
        }
        bvs.push(v);
        bvs.len() - 1
    };

    for (bi, (name, c, sz, mat_idx)) in boxes.iter().enumerate() {
        let hx = sz[0] * 0.5;
        let hy = sz[1] * 0.5;
        let hz = sz[2] * 0.5;
        // 24 split-normal vertices (6 faces × 4 verts) with unit [0..1] UVs
        let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
            (
                [0.0, 0.0, 1.0],
                [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
            ),
            (
                [0.0, 0.0, -1.0],
                [
                    [hx, -hy, -hz],
                    [-hx, -hy, -hz],
                    [-hx, hy, -hz],
                    [hx, hy, -hz],
                ],
            ),
            (
                [1.0, 0.0, 0.0],
                [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
            ),
            (
                [-1.0, 0.0, 0.0],
                [
                    [-hx, -hy, -hz],
                    [-hx, -hy, hz],
                    [-hx, hy, hz],
                    [-hx, hy, -hz],
                ],
            ),
            (
                [0.0, 1.0, 0.0],
                [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
            ),
            (
                [0.0, -1.0, 0.0],
                [
                    [-hx, -hy, -hz],
                    [hx, -hy, -hz],
                    [hx, -hy, hz],
                    [-hx, -hy, hz],
                ],
            ),
        ];
        let mut pos_b = Vec::new();
        let mut nrm_b = Vec::new();
        let mut uv_b = Vec::new();
        let mut idx_b = Vec::new();
        let mut pmin = [f32::INFINITY; 3];
        let mut pmax = [f32::NEG_INFINITY; 3];
        for (fi, (n, quad)) in faces.iter().enumerate() {
            let base = (fi * 4) as u16;
            let q_uv = [[0.0f32, 0.0], [0.25, 0.0], [0.25, 0.25], [0.0, 0.25]];
            for vi in 0..4 {
                let p = [c[0] + quad[vi][0], c[1] + quad[vi][1], c[2] + quad[vi][2]];
                for k in 0..3 {
                    pmin[k] = pmin[k].min(p[k]);
                    pmax[k] = pmax[k].max(p[k]);
                    pos_b.extend_from_slice(&p[k].to_le_bytes());
                    nrm_b.extend_from_slice(&n[k].to_le_bytes());
                }
                uv_b.extend_from_slice(&q_uv[vi][0].to_le_bytes());
                uv_b.extend_from_slice(&q_uv[vi][1].to_le_bytes());
            }
            for &i in &[base, base + 1, base + 2, base, base + 2, base + 3] {
                idx_b.extend_from_slice(&i.to_le_bytes());
            }
        }
        let bv_p = push_bv(&mut bin, &mut buffer_views, &pos_b, Some(34962));
        let bv_n = push_bv(&mut bin, &mut buffer_views, &nrm_b, Some(34962));
        let bv_u = push_bv(&mut bin, &mut buffer_views, &uv_b, Some(34962));
        let bv_i = push_bv(&mut bin, &mut buffer_views, &idx_b, Some(34963));
        let a_p = accessors.len();
        accessors.push(serde_json::json!({"bufferView": bv_p, "componentType": 5126, "count": 24, "type": "VEC3", "min": pmin, "max": pmax}));
        let a_n = accessors.len();
        accessors.push(serde_json::json!({"bufferView": bv_n, "componentType": 5126, "count": 24, "type": "VEC3"}));
        let a_u = accessors.len();
        accessors.push(serde_json::json!({"bufferView": bv_u, "componentType": 5126, "count": 24, "type": "VEC2"}));
        let a_i = accessors.len();
        accessors.push(serde_json::json!({"bufferView": bv_i, "componentType": 5123, "count": 36, "type": "SCALAR"}));
        meshes.push(serde_json::json!({
            "name": name,
            "primitives": [{ "attributes": { "POSITION": a_p, "NORMAL": a_n, "TEXCOORD_0": a_u }, "indices": a_i, "material": mat_idx }]
        }));
        nodes.push(serde_json::json!({ "name": name, "mesh": bi }));
    }

    let mut gltf = serde_json::json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": (0..nodes.len()).collect::<Vec<_>>() }],
        "nodes": nodes,
        "meshes": meshes,
        "materials": [{
            "name": "mat_shared",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.2, 0.3, 0.5, 1.0],
                "metallicFactor": 0.5,
                "roughnessFactor": 0.4
            }
        }],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": 0 }]
    });

    if textured_mat {
        // Embed a tiny 64x64 solid PNG texture
        let img = image::RgbImage::from_pixel(64, 64, image::Rgb([70, 100, 150]));
        let mut png_bytes = Vec::new();
        img.write_to(
            &mut std::io::Cursor::new(&mut png_bytes),
            image::ImageFormat::Png,
        )
        .unwrap();
        let bv_img = push_bv(
            &mut bin,
            gltf["bufferViews"].as_array_mut().unwrap(),
            &png_bytes,
            None,
        );
        gltf["images"] = serde_json::json!([{ "bufferView": bv_img, "mimeType": "image/png" }]);
        gltf["textures"] = serde_json::json!([{ "source": 0 }]);
        gltf["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"] =
            serde_json::json!({ "index": 0 });
    }

    if let Some(dp) = decal_part {
        gltf["asset"]["extras"] = serde_json::json!({
            "sculta_decals": [{ "name": "test_stencil", "part": dp }]
        });
    }

    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    gltf["buffers"][0]["byteLength"] = serde_json::json!(bin.len());
    let mut jb = serde_json::to_vec(&gltf).unwrap();
    while !jb.len().is_multiple_of(4) {
        jb.push(b' ');
    }
    let total = 12 + 8 + jb.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x46546C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&jb);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    std::fs::write(path, out).unwrap();
}

#[test]
fn test_v08_dfm_wall_thickness_and_overhang() {
    use bluedraft_core::dfm::{run_dfm_check, DfmOptions, DfmProcess};

    let tmp = std::env::temp_dir().join("bluedraft_v08_dfm_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let glb_path = tmp.join("thin_wall.glb");

    // 40mm x 40mm x 0.6mm thin shell wall (in meters)
    write_test_glb(
        &glb_path,
        &[("thin_shell", [0.0, 0.02, 0.0], [0.04, 0.04, 0.0006], 0)],
        false,
        None,
    );

    let bp_toml = r##"
[meta]
name = "dfm_plate"
units = "mm"

[envelope]
shape = "box"
width = 40.0
height = 40.0
depth = 4.0

[[parts]]
id = "thin_shell"
role = "shell_outer"
shape = "box"
pos = [0.0, 20.0, 0.0]
size = [40.0, 40.0, 0.6]
material_class = "matte_polymer"
mesh_patterns = ["thin_shell"]
"##;
    let spec: BlueprintSpec = toml::from_str(bp_toml).unwrap();
    let solved = solve_blueprint(&spec).unwrap();

    // Under FDM (min_wall = 1.2mm), 0.6mm wall must trigger dfm_thin_wall
    let fdm_rep = run_dfm_check(
        &glb_path,
        &solved,
        &DfmOptions {
            process: DfmProcess::Fdm,
            include_heatmap: true,
            ..DfmOptions::default()
        },
    )
    .unwrap();
    assert_eq!(fdm_rep.parts_analyzed, 1);
    assert_eq!(fdm_rep.glb_sha256.len(), 64);
    let contents: BlueprintSpec =
        toml::from_str(&bp_toml.replace("shell_outer", "non_manufactured")).unwrap();
    let excluded = run_dfm_check(
        &glb_path,
        &solve_blueprint(&contents).unwrap(),
        &DfmOptions::default(),
    )
    .unwrap();
    assert_eq!(excluded.parts_analyzed, 0);
    assert_eq!(excluded.excluded_parts, ["thin_shell"]);
    assert!(excluded.defects.is_empty() && excluded.bore_clearances.is_empty());
    assert_eq!(excluded.glb_sha256, fdm_rep.glb_sha256);
    let wall = fdm_rep.parts[0].p05_wall_mm.unwrap();
    assert!(
        (wall - 0.6).abs() < 0.05,
        "expected ~0.6mm measured wall, got {wall}"
    );
    assert!(fdm_rep
        .defects
        .iter()
        .any(|d| d.category == "dfm_thin_wall"));
    assert!(!fdm_rep.parts[0].heatmap_samples.is_empty());

    // Under CNC with min_wall = 0.5mm, 0.6mm wall passes cleanly!
    let cnc_rep = run_dfm_check(
        &glb_path,
        &solved,
        &DfmOptions {
            process: DfmProcess::Cnc,
            min_wall_mm: Some(0.5),
            ..DfmOptions::default()
        },
    )
    .unwrap();
    assert_eq!(cnc_rep.p0_count, 0);
    assert_eq!(cnc_rep.p1_count, 0);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v08_verify_tex_decal_sharpness_and_optical_atlas_waste() {
    let tmp = std::env::temp_dir().join("bluedraft_v08_vtex_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let glb_path = tmp.join("decal_and_glass.glb");

    // 40x40mm shell + 20x20mm glass sharing ONE 64x64 texture (~0.4 px/mm on UV [0..0.25]!)
    write_test_glb(
        &glb_path,
        &[
            ("hero_shell", [0.0, 0.02, 0.0], [0.04, 0.04, 0.004], 0),
            ("front_glass", [0.0, 0.02, 0.005], [0.02, 0.02, 0.001], 0),
        ],
        true,
        Some("hero_shell"),
    );

    let bp_toml = r##"
[meta]
name = "vtex_macro_test"
units = "mm"

[envelope]
shape = "box"
width = 40.0
height = 40.0
depth = 10.0

[[parts]]
id = "hero_shell"
role = "shell_outer"
shape = "box"
pos = [0.0, 20.0, 0.0]
size = [40.0, 40.0, 4.0]
material_class = "anodized_metal"
mesh_patterns = ["hero_shell"]

[[parts]]
id = "front_glass"
role = "optics"
shape = "box"
pos = [0.0, 20.0, 5.0]
size = [20.0, 20.0, 1.0]
material_class = "glass_optic"
mesh_patterns = ["front_glass"]
"##;
    let spec: BlueprintSpec = toml::from_str(bp_toml).unwrap();
    let solved = solve_blueprint(&spec).unwrap();
    let rep = bluedraft_core::verify_tex::verify_textures(
        &glb_path,
        &solved,
        &spec.meta.budget,
        &spec.material_rules,
    )
    .unwrap();

    assert!(rep
        .mesh_metrics
        .iter()
        .any(|m| m.mesh_name == "hero_shell" && m.has_decal));
    assert!(
        rep.defects
            .iter()
            .any(|d| d.category == "decal_low_texel_density"),
        "expected decal_low_texel_density defect, got {:?}",
        rep.defects
    );
    assert!(
        rep.defects
            .iter()
            .any(|d| d.category == "optical_or_display_in_atlas"),
        "expected optical_or_display_in_atlas defect, got {:?}",
        rep.defects
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v08_incremental_build_dag_cache() {
    use bluedraft_core::build::{run_build_pipeline, BuildOptions};

    let tmp = std::env::temp_dir().join("bluedraft_v08_build_dag");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let spec_path = tmp.join("demo.bp.toml");
    let root_glb = tmp.join("demo_root.glb");
    write_test_glb(
        &root_glb,
        &[("body", [0.0, 0.01, 0.0], [0.02, 0.02, 0.01], 0)],
        false,
        None,
    );

    let bp_toml = r##"
[meta]
name = "dag_demo"
units = "mm"

[envelope]
shape = "box"
width = 20.0
height = 20.0
depth = 10.0

[[parts]]
id = "body"
role = "shell_outer"
shape = "box"
pos = [0.0, 10.0, 0.0]
size = [20.0, 20.0, 10.0]
material_class = "anodized_metal"
mesh_patterns = ["body"]
"##;
    std::fs::write(&spec_path, bp_toml).unwrap();

    // Run 1: cold build
    let r1 = run_build_pipeline(
        &spec_path,
        &BuildOptions {
            skip_bake: true,
            ..BuildOptions::default()
        },
    )
    .unwrap();
    assert!(r1.passed);
    assert!(
        r1.rebuilt_stages >= 4,
        "cold build should rebuild stages: {:?}",
        r1.stages
    );
    assert!(tmp.join("blueprint.json").exists());
    assert!(tmp.join("dfm_report.json").exists());
    assert!(tmp.join("demo_animated.glb").exists());

    // Run 2: warm incremental build (zero changes -> 0 rebuilt!)
    let r2 = run_build_pipeline(
        &spec_path,
        &BuildOptions {
            skip_bake: true,
            ..BuildOptions::default()
        },
    )
    .unwrap();
    assert!(r2.passed);
    assert_eq!(
        r2.rebuilt_stages, 0,
        "warm build should hit cache: {:?}",
        r2.stages
    );
    assert!(r2.cached_stages >= 4);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v08_russian_doll_depth_proxy_and_set_depth() {
    use bluedraft_core::hierarchy::{
        assemble_glbs_at_depth, set_part_detail_level, solve_blueprint_tree,
        solve_blueprint_tree_at_depth,
    };
    use bluedraft_core::plan::build_scope_tree;
    use bluedraft_core::schema::DetailLevel;
    use bluedraft_core::verify_geo::verify_geometry;

    let tmp = std::env::temp_dir().join("bluedraft_v08_depth_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("sub")).unwrap();

    // Child 1: Cartridge (expanded)
    let cart_bp = r##"
[meta]
name = "cart_sub"
units = "mm"
[envelope]
shape = "box"
width = 30.0
height = 40.0
depth = 8.0
[[parts]]
id = "cart_body"
role = "removable"
shape = "box"
pos = [0.0, 20.0, 0.0]
size = [30.0, 40.0, 8.0]
material_class = "glossy_polymer"
mesh_patterns = ["*cart_body*"]
"##;
    std::fs::write(tmp.join("sub/cart.bp.toml"), cart_bp).unwrap();
    write_test_glb(
        &tmp.join("sub/cart.glb"),
        &[("cart_body", [0.0, 0.02, 0.0], [0.03, 0.04, 0.008], 0)],
        false,
        None,
    );

    // Child 2: Mainboard PCB (authored as sub_blueprint, initially collapsed as detail_level = "proxy"!)
    let pcb_bp = r##"
[meta]
name = "pcb_sub"
units = "mm"
[envelope]
shape = "box"
width = 40.0
height = 60.0
depth = 2.0
[[parts]]
id = "pcb_board"
role = "internal"
shape = "box"
pos = [0.0, 30.0, 0.0]
size = [40.0, 60.0, 2.0]
material_class = "pcb_fr4"
mesh_patterns = ["*pcb_board*"]
"##;
    std::fs::write(tmp.join("sub/pcb.bp.toml"), pcb_bp).unwrap();
    write_test_glb(
        &tmp.join("sub/pcb.glb"),
        &[("pcb_board", [0.0, 0.03, 0.0], [0.04, 0.06, 0.002], 0)],
        false,
        None,
    );

    // Root blueprint with a comment we must preserve
    let root_bp = r##"# Important comment preserved by set-depth
[meta]
name = "depth_handheld"
units = "mm"

[envelope]
shape = "box"
width = 60.0
height = 100.0
depth = 20.0

[[parts]]
id = "outer_shell"
role = "shell_outer"
shape = "box"
pos = [0.0, 50.0, 0.0]
size = [60.0, 100.0, 20.0]
material_class = "anodized_metal"
mesh_patterns = ["outer_shell"]

[[parts]]
id = "cartridge"
role = "removable"
detail_level = "expanded"
sub_blueprint = "sub/cart.bp.toml"
shape = "box"
pos = [0.0, 75.0, -4.0]
size = [30.0, 40.0, 8.0]
color = "#2b58a6"
mesh_patterns = ["*cart*"]

[[parts]]
id = "mainboard"
role = "internal"
detail_level = "proxy"
sub_blueprint = "sub/pcb.bp.toml"
shape = "box"
pos = [0.0, 45.0, 3.0]
size = [40.0, 60.0, 2.0]
color = "#1b4d3e"
mesh_patterns = ["*mainboard*", "*pcb*"]
"##;
    let spec_path = tmp.join("root.bp.toml");
    std::fs::write(&spec_path, root_bp).unwrap();
    let root_glb = tmp.join("root.glb");
    write_test_glb(
        &root_glb,
        &[("outer_shell", [0.0, 0.05, 0.0], [0.06, 0.10, 0.02], 0)],
        false,
        None,
    );

    // 1. Mixed depth: cartridge=expanded (depth 1), mainboard=proxy (stays depth 0, NOT expanded!)
    let mixed = solve_blueprint_tree(&spec_path).unwrap();
    assert_eq!(mixed.active_max_depth, 1);
    assert!(mixed
        .parts
        .iter()
        .any(|p| p.id == "cart_body" && p.depth == 1));
    assert!(
        !mixed.parts.iter().any(|p| p.id == "pcb_board"),
        "collapsed proxy child must NOT be rolled up!"
    );

    // 2. Scope tree STILL sees both active AND collapsed sub-branches!
    let tree = build_scope_tree(&spec_path).unwrap();
    assert_eq!(tree.active_max_depth, 1);
    assert_eq!(tree.max_depth_available, 1);
    assert!(tree.collapsible_branches.contains(&"cartridge".to_string()));
    assert!(tree.expandable_branches.contains(&"mainboard".to_string()));
    assert!(tree.ecad_boards.contains(&"pcb_board".to_string()));

    // 3. Mixed assemble mounts cart.glb AND auto-synthesizes watertight proxy mesh for mainboard!
    let out_mixed = tmp.join("mixed.glb");
    let arep = assemble_glbs_at_depth(
        &spec_path,
        &root_glb,
        &BTreeMap::new(),
        &out_mixed,
        None,
        true,
    )
    .unwrap();
    assert_eq!(arep.children_mounted.len(), 1);
    assert_eq!(arep.children_mounted[0].part_id, "cartridge");
    assert_eq!(arep.proxies_synthesized, vec!["mainboard".to_string()]);
    let vgeo = verify_geometry(&out_mixed, &mixed, &[], None, 12).unwrap();
    assert_eq!(
        vgeo.watertight_meshes, vgeo.mesh_count,
        "synthesized proxy must be 100% watertight!"
    );

    // 4. L0 depth cap (`max_depth = Some(0)`) synthesizes proxies for BOTH cartridge & mainboard!
    let l0 = solve_blueprint_tree_at_depth(&spec_path, Some(0)).unwrap();
    assert_eq!(l0.active_max_depth, 0);
    assert!(!l0.parts.iter().any(|p| p.id == "cart_body"));
    let out_l0 = tmp.join("l0.glb");
    let arep0 = assemble_glbs_at_depth(
        &spec_path,
        &root_glb,
        &BTreeMap::new(),
        &out_l0,
        Some(0),
        true,
    )
    .unwrap();
    assert_eq!(arep0.children_mounted.len(), 0);
    assert_eq!(arep0.proxies_synthesized.len(), 2);

    // 5. set_part_detail_level expands mainboard -> preserves comment & rolls up pcb_board!
    let (prev, next) =
        set_part_detail_level(&spec_path, "mainboard", DetailLevel::Expanded, false).unwrap();
    assert_eq!(prev, "proxy");
    assert_eq!(next, "expanded");
    let raw_after = std::fs::read_to_string(&spec_path).unwrap();
    assert!(raw_after.contains("# Important comment preserved by set-depth"));
    let full = solve_blueprint_tree(&spec_path).unwrap();
    assert!(full
        .parts
        .iter()
        .any(|p| p.id == "pcb_board" && p.depth == 1));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_declarative_lighting_roundtrip_and_backward_compat() {
    let toml_with_lighting = r##"
[meta]
name = "sunlit_room"
category = "architecture"
units = "mm"

[envelope]
width = 4000
height = 2400
depth = 3200

[[parts]]
id = "floor"
pos = [0, 16, 0]
size = [4000, 32, 3200]
role = "structure"

[lighting]
preset = "editorial_sunlit"
tone_mapping = "agx"
exposure = 1.08

[lighting.sun]
dir = [-0.88, 0.48, -0.14]
color = "#ffd08a"
intensity = 3.8
gobo = "foliage_dapple"
gobo_scale = 1.1

[lighting.environment]
sky_color = "#dceeff"
horizon_color = "#fff1d8"
floor_color = "#b87a42"
intensity = 0.62
bounce_intensity = 0.48

[lighting.post]
contact_ao = true
bloom = true
bloom_threshold = 1.05

[[lighting.portals]]
id = "west_window"
pos = [-1980, 1200, 0]
size = [2000, 1600]
normal = [1, 0, 0]
style = "warm_courtyard"
intensity = 1.85
"##;

    let spec: BlueprintSpec = toml::from_str(toml_with_lighting).unwrap();
    let solved = solve_blueprint(&spec).unwrap();
    let json = serde_json::to_value(&solved).unwrap();
    assert_eq!(json["lighting"]["preset"], "editorial_sunlit");
    assert_eq!(json["lighting"]["tone_mapping"], "agx");
    assert_eq!(json["lighting"]["sun"]["gobo"], "foliage_dapple");
    assert_eq!(json["lighting"]["portals"][0]["id"], "west_window");
    assert_eq!(json["lighting"]["portals"][0]["style"], "warm_courtyard");

    // Backward-compatibility: blueprint without [lighting] omits field cleanly
    let plain = make_box_spec();
    let solved_plain = solve_blueprint(&plain).unwrap();
    let plain_json = serde_json::to_value(&solved_plain).unwrap();
    assert!(plain_json.get("lighting").is_none());
    assert!(plain_json.get("landmarks").is_none());
    assert!(plain_json.get("zones").is_none());
    assert!(plain_json.get("coat").is_none());
}

#[test]
fn test_living_landmarks_zones_and_coat_solving() {
    let toml_living = r#"
[meta]
name = "test_songbird"
category = "creature"
units = "mm"

[envelope]
shape = "box"
width = "W"
height = "H"
depth = "D"

[vars]
W = 54.0
H = 115.0
D = 128.0
eye_x = 8.4

[[parts]]
id = "body"
role = "shell_outer"
shape = "capsule"
pos = [0, 62, 0]
size = [46, 90, 88]

[coat]
profile = "feathers"
tile_mm = 12.0
flow = "skeleton_downstream"
iridescence = 0.28
card_count = 640
card_style = "feather_barb"
auto_palette_rows = 4

[[landmarks]]
id = "eye_L"
kind = "optic_socket"
pos = ["eye_x", 92.0, 26.5]
normal = [0.85, 0.08, 0.52]
radius = 3.2
mirror = "x"

[[landmarks]]
id = "beak_tip"
kind = "beak"
pos = [0.0, 89.5, 42.0]
normal = [0.0, -0.05, 1.0]

[[zones]]
id = "beak_keratin"
kind = "keratin"
landmarks = ["beak_tip"]
radius = 8.5
coat_mask = 0.0
"#;
    let spec: BlueprintSpec = toml::from_str(toml_living).unwrap();
    let solved = solve_blueprint(&spec).unwrap();
    assert_eq!(solved.landmarks.len(), 3);
    assert_eq!(solved.landmarks[0].id, "eye_L");
    assert_eq!(solved.landmarks[1].id, "eye_R");
    assert_eq!(solved.landmarks[1].mirrored_from.as_deref(), Some("eye_L"));
    assert!((solved.landmarks[1].pos[0] + 8.4).abs() < 1e-6);
    assert_eq!(solved.zones.len(), 1);
    assert_eq!(solved.zones[0].coat_mask, Some(0.0));
    let coat = solved.coat.as_ref().unwrap();
    assert_eq!(coat.profile, "feathers");
    assert_eq!(coat.card_style.as_deref(), Some("feather_barb"));
    assert_eq!(coat.auto_palette_rows, Some(4));
}
