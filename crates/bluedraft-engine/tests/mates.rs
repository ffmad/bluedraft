use bluedraft_engine::hierarchy::solve_blueprint_tree_at_depth;
use bluedraft_engine::schema::{
    parse_blueprint_toml, schema_reference_compact, schema_reference_filtered,
    schema_reference_json, schema_reference_text,
};
use bluedraft_engine::solve::solve_blueprint;
use bluedraft_engine::verify_geo::verify_geometry;
use glam::DVec3;
use std::fs;
use std::path::{Path, PathBuf};

/// Minimal self-contained GLB 2.0 writer for deterministic synthetic mesh tests (meters, Y-up).
struct MeshSpec {
    node_name: String,
    primitives: Vec<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>)>,
}

fn push_box_prims(
    cx: f64,
    cy: f64,
    cz: f64,
    sx: f64,
    sy: f64,
    sz: f64,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let hx = sx * 0.5;
    let hy = sy * 0.5;
    let hz = sz * 0.5;
    let faces: [([f64; 3], [[f64; 3]; 4]); 6] = [
        ([1.0, 0.0, 0.0], [[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]]),
        ([-1.0, 0.0, 0.0], [[-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz], [-hx, -hy, -hz]]),
        ([0.0, 1.0, 0.0], [[-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz]]),
        ([0.0, -1.0, 0.0], [[-hx, -hy, hz], [-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz]]),
        ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
        ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
    ];
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut idx = Vec::new();
    for (n, quad) in faces {
        let base = pos.len() as u32;
        for q in quad {
            pos.push([(cx + q[0]) as f32, (cy + q[1]) as f32, (cz + q[2]) as f32]);
            nrm.push([n[0] as f32, n[1] as f32, n[2] as f32]);
        }
        // CCW outward winding
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (pos, nrm, idx)
}

fn push_cyl_y_prims(
    cx: f64,
    y0: f64,
    y1: f64,
    cz: f64,
    radius: f64,
    segs: usize,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut idx = Vec::new();
    let ring = |k: usize| {
        let th = (k % segs) as f64 * std::f64::consts::TAU / segs as f64;
        (th.cos(), th.sin())
    };
    // Side walls (outward normals)
    for k in 0..segs {
        let (c0, s0) = ring(k);
        let (c1, s1) = ring(k + 1);
        let base = pos.len() as u32;
        let pts = [
            (cx + radius * c0, y0, cz + radius * s0, c0, 0.0, s0),
            (cx + radius * c1, y0, cz + radius * s1, c1, 0.0, s1),
            (cx + radius * c1, y1, cz + radius * s1, c1, 0.0, s1),
            (cx + radius * c0, y1, cz + radius * s0, c0, 0.0, s0),
        ];
        for (x, y, z, nx, ny, nz) in pts {
            pos.push([x as f32, y as f32, z as f32]);
            nrm.push([nx as f32, ny as f32, nz as f32]);
        }
        idx.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
    }
    // Top cap (+Y) and bottom cap (-Y)
    let top_c = pos.len() as u32;
    pos.push([cx as f32, y1 as f32, cz as f32]);
    nrm.push([0.0, 1.0, 0.0]);
    for k in 0..segs {
        let (c0, s0) = ring(k);
        let (c1, s1) = ring(k + 1);
        let b = pos.len() as u32;
        pos.push([(cx + radius * c0) as f32, y1 as f32, (cz + radius * s0) as f32]);
        nrm.push([0.0, 1.0, 0.0]);
        pos.push([(cx + radius * c1) as f32, y1 as f32, (cz + radius * s1) as f32]);
        nrm.push([0.0, 1.0, 0.0]);
        idx.extend_from_slice(&[top_c, b + 1, b]);
    }
    let bot_c = pos.len() as u32;
    pos.push([cx as f32, y0 as f32, cz as f32]);
    nrm.push([0.0, -1.0, 0.0]);
    for k in 0..segs {
        let (c0, s0) = ring(k);
        let (c1, s1) = ring(k + 1);
        let b = pos.len() as u32;
        pos.push([(cx + radius * c0) as f32, y0 as f32, (cz + radius * s0) as f32]);
        nrm.push([0.0, -1.0, 0.0]);
        pos.push([(cx + radius * c1) as f32, y0 as f32, (cz + radius * s1) as f32]);
        nrm.push([0.0, -1.0, 0.0]);
        idx.extend_from_slice(&[bot_c, b, b + 1]);
    }
    (pos, nrm, idx)
}

/// Watertight hollow cylinder along Y (outer radius `r_out`, inner circular bore radius `r_in`).
fn push_hollow_cyl_y_prims(
    cx: f64,
    y0: f64,
    y1: f64,
    cz: f64,
    r_out: f64,
    r_in: f64,
    segs: usize,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut idx = Vec::new();
    let ring = |k: usize| {
        let th = (k % segs) as f64 * std::f64::consts::TAU / segs as f64;
        (th.cos(), th.sin())
    };
    let push_quad = |pos: &mut Vec<[f32; 3]>,
                     nrm: &mut Vec<[f32; 3]>,
                     idx: &mut Vec<u32>,
                     q: [DVec3; 4],
                     want_n: DVec3| {
        let base = pos.len() as u32;
        let g = (q[1] - q[0]).cross(q[2] - q[0]);
        let flip = g.dot(want_n) < 0.0;
        let wn = want_n.normalize();
        for p in q {
            pos.push([p.x as f32, p.y as f32, p.z as f32]);
            nrm.push([wn.x as f32, wn.y as f32, wn.z as f32]);
        }
        if flip {
            idx.extend_from_slice(&[base, base + 2, base + 1, base, base + 3, base + 2]);
        } else {
            idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    };
    for k in 0..segs {
        let (c0, s0) = ring(k);
        let (c1, s1) = ring(k + 1);
        let mid_n = DVec3::new(c0 + c1, 0.0, s0 + s1).normalize();
        let o00 = DVec3::new(cx + r_out * c0, y0, cz + r_out * s0);
        let o10 = DVec3::new(cx + r_out * c1, y0, cz + r_out * s1);
        let o11 = DVec3::new(cx + r_out * c1, y1, cz + r_out * s1);
        let o01 = DVec3::new(cx + r_out * c0, y1, cz + r_out * s0);
        let i00 = DVec3::new(cx + r_in * c0, y0, cz + r_in * s0);
        let i10 = DVec3::new(cx + r_in * c1, y0, cz + r_in * s1);
        let i11 = DVec3::new(cx + r_in * c1, y1, cz + r_in * s1);
        let i01 = DVec3::new(cx + r_in * c0, y1, cz + r_in * s0);
        // Outer wall (+radial)
        push_quad(&mut pos, &mut nrm, &mut idx, [o00, o10, o11, o01], mid_n);
        // Inner bore wall (-radial, pointing inward toward centerline!)
        push_quad(&mut pos, &mut nrm, &mut idx, [i00, i01, i11, i10], -mid_n);
        // Top annulus (+Y)
        push_quad(&mut pos, &mut nrm, &mut idx, [o01, o11, i11, i01], DVec3::Y);
        // Bottom annulus (-Y)
        push_quad(&mut pos, &mut nrm, &mut idx, [o00, i00, i10, o10], DVec3::NEG_Y);
    }
    (pos, nrm, idx)
}

/// Watertight rectangular frame along Y with outer `[w, d]` and centered rectangular cutout `[hw, hd]`.
fn push_holed_plate_y(
    cx: f64,
    y0: f64,
    y1: f64,
    cz: f64,
    outer: f64,
    hole: f64,
) -> Vec<(Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>)> {
    let rim = (outer - hole) * 0.5;
    let h = y1 - y0;
    let cy = 0.5 * (y0 + y1);
    let offset = (hole + rim) * 0.5;
    vec![
        push_box_prims(cx, cy, cz + offset, outer, h, rim),
        push_box_prims(cx, cy, cz - offset, outer, h, rim),
        push_box_prims(cx + offset, cy, cz, rim, h, hole),
        push_box_prims(cx - offset, cy, cz, rim, h, hole),
    ]
}

fn write_glb(path: &Path, meshes: &[MeshSpec]) {
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut gltf_meshes = Vec::new();
    let mut nodes = Vec::new();

    for (mi, ms) in meshes.iter().enumerate() {
        let mut prims_json = Vec::new();
        for (positions, normals, indices) in &ms.primitives {
            // Positions
            let p_off = bin.len();
            let mut pmin = [f32::INFINITY; 3];
            let mut pmax = [f32::NEG_INFINITY; 3];
            for p in positions {
                for k in 0..3 {
                    pmin[k] = pmin[k].min(p[k]);
                    pmax[k] = pmax[k].max(p[k]);
                    bin.extend_from_slice(&p[k].to_le_bytes());
                }
            }
            let p_len = bin.len() - p_off;
            let p_bv = buffer_views.len();
            buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": p_off, "byteLength": p_len, "target": 34962 }));
            let p_acc = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": p_bv, "componentType": 5126, "count": positions.len(), "type": "VEC3",
                "min": pmin, "max": pmax
            }));

            // Normals
            let n_off = bin.len();
            for n in normals {
                for k in 0..3 {
                    bin.extend_from_slice(&n[k].to_le_bytes());
                }
            }
            let n_len = bin.len() - n_off;
            let n_bv = buffer_views.len();
            buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": n_off, "byteLength": n_len, "target": 34962 }));
            let n_acc = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": n_bv, "componentType": 5126, "count": normals.len(), "type": "VEC3"
            }));

            // Indices
            let i_off = bin.len();
            for &ix in indices {
                bin.extend_from_slice(&ix.to_le_bytes());
            }
            let i_len = bin.len() - i_off;
            let i_bv = buffer_views.len();
            buffer_views.push(serde_json::json!({ "buffer": 0, "byteOffset": i_off, "byteLength": i_len, "target": 34963 }));
            let i_acc = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": i_bv, "componentType": 5125, "count": indices.len(), "type": "SCALAR"
            }));

            prims_json.push(serde_json::json!({
                "attributes": { "POSITION": p_acc, "NORMAL": n_acc },
                "indices": i_acc
            }));
        }
        gltf_meshes.push(serde_json::json!({ "name": ms.node_name, "primitives": prims_json }));
        nodes.push(serde_json::json!({ "name": ms.node_name, "mesh": mi }));
    }

    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let doc = serde_json::json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": (0..nodes.len()).collect::<Vec<_>>() }],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": buffer_views,
        "accessors": accessors
    });
    let mut json_bytes = serde_json::to_vec(&doc).unwrap();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x46546C67u32.to_le_bytes()); // "glTF"
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes()); // "JSON"
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E4942u32.to_le_bytes()); // "BIN\0"
    glb.extend_from_slice(&bin);
    fs::write(path, glb).unwrap();
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bd-w3-mates-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn typed_mates_schema_guidance_and_parse_hints() {
    let j = schema_reference_json();
    let kinds = j["enums"]["constraint_kind"].as_array().unwrap();
    assert!(kinds.iter().any(|v| v == "peg_socket"));
    assert!(kinds.iter().any(|v| v == "seat_face"));
    assert!(j["constraint_fields"]["peg_socket"].is_array());
    assert!(j["constraint_fields"]["seat_face"].is_array());
    assert!(schema_reference_text().contains("peg_socket"));
    assert!(schema_reference_text().contains("seat_face"));
    assert!(schema_reference_compact().contains("peg_socket"));
    assert!(schema_reference_compact().contains("clearance_basis"));

    let filtered = schema_reference_filtered(
        &["constraint_fields.peg_socket".to_string()],
        None,
        false,
    );
    assert!(filtered["fields"]["constraint_fields.peg_socket"].is_array());

    // Missing clearance_basis, typoed field, and deferred snap fit_class must all fail parse with hints
    let missing_basis = r#"
[meta]
name = "MissingBasis"
[[constraints]]
kind = "peg_socket"
peg = "a"
socket = "b"
nominal = 10.0
fit_class = "clearance"
min_clearance = 0.05
max_clearance = 0.2
peg_diameter = 9.8
socket_diameter = 10.0
insertion_axis = [0, -1, 0]
insertion_depth = 8.0
"#;
    let err = parse_blueprint_toml(missing_basis).unwrap_err().to_string();
    assert!(err.contains("clearance_basis"), "got: {err}");

    let typo = r#"
[meta]
name = "Typo"
[[constraints]]
kind = "peg_socket"
peg = "a"
socket = "b"
nominal = 10.0
clearance_basis = "radial"
fit_class = "clearance"
min_clearance = 0.05
max_clearance = 0.2
peg_diameter = 9.8
socket_diameter = 10.0
insertion_axis = [0, -1, 0]
insertion_depth = 8.0
bad_typo_key = 123
"#;
    assert!(parse_blueprint_toml(typo).is_err());

    let deferred_snap = r#"
[meta]
name = "Snap"
[[constraints]]
kind = "peg_socket"
peg = "a"
socket = "b"
nominal = 10.0
clearance_basis = "radial"
fit_class = "snap"
min_clearance = 0.05
max_clearance = 0.2
peg_diameter = 9.8
socket_diameter = 10.0
insertion_axis = [0, -1, 0]
insertion_depth = 8.0
"#;
    let err_snap = parse_blueprint_toml(deferred_snap).unwrap_err().to_string();
    assert!(err_snap.contains("clearance | location | press"), "got: {err_snap}");
}

#[test]
fn typed_mates_glb_bore_sealed_oversized_thin_blocker_holed_seat_and_two_lands() {
    let dir = temp_dir("glb");

    // Clean bored socket (Ø10.04mm = 0.01004m) + peg (Ø9.84mm = 0.00984m) + seated flange
    let bp_clean = parse_blueprint_toml(
        r#"
[meta]
name = "Bored Housing"
units = "mm"

[vars]
d_nom = 10.0

[[parts]]
id = "socket_body"
label = "Socket Body"
role = "structure"
layer = "housing"
shape = "box"
pos = [0.0, 10.0, 0.0]
size = [36.0, 20.0, 36.0]
mesh_patterns = ["socket_body"]

[[parts]]
id = "dowel_peg"
label = "Dowel Peg"
role = "internal"
layer = "pin"
shape = "cylinder"
pos = [0.0, 14.0, 0.0]
size = ["d_nom - 0.16", 12.0, "d_nom - 0.16"]
mesh_patterns = ["dowel_peg"]

[[constraints]]
kind = "peg_socket"
id = "dowel_mate"
peg = "dowel_peg"
socket = "socket_body"
nominal = "d_nom"
clearance_basis = "radial"
fit_class = "clearance"
min_clearance = 0.04
max_clearance = 0.18
peg_diameter = "d_nom - 0.16"
socket_diameter = "d_nom + 0.04"
peg_tolerance = [-0.02, 0.02]
socket_tolerance = [-0.02, 0.02]
insertion_axis = [0.0, -1.0, 0.0]
insertion_depth = 10.0
approach_distance = 24.0
steps = 8
"#,
    )
    .unwrap();
    let solved_clean = solve_blueprint(&bp_clean).unwrap();
    assert!(solved_clean.passed, "{:?}", solved_clean.mates);
    assert_eq!(solved_clean.mates.len(), 1);

    // 1. Clean bored GLB passes verify_geometry!
    let glb_ok = dir.join("clean.glb");
    write_glb(
        &glb_ok,
        &[
            MeshSpec {
                node_name: "socket_body".into(),
                primitives: vec![push_hollow_cyl_y_prims(0.0, 0.0, 0.020, 0.0, 0.018, 0.00502, 48)],
            },
            MeshSpec {
                node_name: "dowel_peg".into(),
                primitives: vec![push_cyl_y_prims(0.0, 0.008, 0.020, 0.0, 0.00492, 48)],
            },
        ],
    );
    let rep_ok = verify_geometry(&glb_ok, &solved_clean, &[], None, 16).unwrap();
    assert_eq!(rep_ok.mate_checks.len(), 1);
    assert!(rep_ok.mate_checks[0].passed, "{:?}", rep_ok.mate_checks[0]);
    assert_eq!(rep_ok.mate_checks[0].authority, "verified_mesh");
    assert_eq!(rep_ok.mate_checks[0].spec_hash, solved_clean.spec_hash);
    assert!(!rep_ok.mate_checks[0].glb_sha256.is_empty());

    // 2. Sealed solid socket GLB fails with mate_bore_missing_or_sealed despite passing blueprint!
    let glb_sealed = dir.join("sealed.glb");
    write_glb(
        &glb_sealed,
        &[
            MeshSpec {
                node_name: "socket_body".into(),
                primitives: vec![push_box_prims(0.0, 0.010, 0.0, 0.036, 0.020, 0.036)],
            },
            MeshSpec {
                node_name: "dowel_peg".into(),
                primitives: vec![push_cyl_y_prims(0.0, 0.008, 0.020, 0.0, 0.00492, 48)],
            },
        ],
    );
    let rep_sealed = verify_geometry(&glb_sealed, &solved_clean, &[], None, 16).unwrap();
    assert!(!rep_sealed.passed);
    assert!(!rep_sealed.mate_checks[0].passed);
    assert!(
        rep_sealed.mate_checks[0]
            .failure_codes
            .contains(&"mate_bore_missing_or_sealed".to_string()),
        "{:?}",
        rep_sealed.mate_checks[0]
    );

    // 3. Oversized GLB bore (Ø10.60mm) fails with mate_mesh_loose_fit!
    let glb_loose = dir.join("oversized.glb");
    write_glb(
        &glb_loose,
        &[
            MeshSpec {
                node_name: "socket_body".into(),
                primitives: vec![push_hollow_cyl_y_prims(0.0, 0.0, 0.020, 0.0, 0.018, 0.00530, 48)],
            },
            MeshSpec {
                node_name: "dowel_peg".into(),
                primitives: vec![push_cyl_y_prims(0.0, 0.008, 0.020, 0.0, 0.00492, 48)],
            },
        ],
    );
    let rep_loose = verify_geometry(&glb_loose, &solved_clean, &[], None, 16).unwrap();
    assert!(!rep_loose.passed);
    assert!(
        rep_loose.mate_checks[0]
            .failure_codes
            .contains(&"mate_mesh_loose_fit".to_string()),
        "{:?}",
        rep_loose.mate_checks[0]
    );

    // 4a. Mid-bore enlarged cavity (Ø14.0mm central section between Ø10.04mm ends) MUST FAIL mate_mesh_loose_fit!
    let glb_mid_enlarged = dir.join("mid_enlarged.glb");
    write_glb(
        &glb_mid_enlarged,
        &[
            MeshSpec {
                node_name: "socket_body".into(),
                primitives: vec![
                    push_hollow_cyl_y_prims(0.0, 0.0, 0.012, 0.0, 0.018, 0.00502, 48),
                    push_hollow_cyl_y_prims(0.0, 0.012, 0.016, 0.0, 0.018, 0.00700, 48),
                    push_hollow_cyl_y_prims(0.0, 0.016, 0.020, 0.0, 0.018, 0.00502, 48),
                ],
            },
            MeshSpec {
                node_name: "dowel_peg".into(),
                primitives: vec![push_cyl_y_prims(0.0, 0.008, 0.020, 0.0, 0.00492, 48)],
            },
        ],
    );
    let rep_mid_enl = verify_geometry(&glb_mid_enlarged, &solved_clean, &[], None, 16).unwrap();
    assert!(!rep_mid_enl.passed);
    assert!(
        rep_mid_enl.mate_checks[0]
            .failure_codes
            .contains(&"mate_mesh_loose_fit".to_string()),
        "{:?}",
        rep_mid_enl.mate_checks[0]
    );

    // 4b. Shallow mid-bore enlargement (radial clearance 0.23mm > 0.18mm limit) MUST FAIL mate_mesh_loose_fit!
    let glb_mid_shallow = dir.join("mid_shallow.glb");
    write_glb(
        &glb_mid_shallow,
        &[
            MeshSpec {
                node_name: "socket_body".into(),
                primitives: vec![
                    push_hollow_cyl_y_prims(0.0, 0.0, 0.012, 0.0, 0.018, 0.00502, 48),
                    push_hollow_cyl_y_prims(0.0, 0.012, 0.016, 0.0, 0.018, 0.00515, 48),
                    push_hollow_cyl_y_prims(0.0, 0.016, 0.020, 0.0, 0.018, 0.00502, 48),
                ],
            },
            MeshSpec {
                node_name: "dowel_peg".into(),
                primitives: vec![push_cyl_y_prims(0.0, 0.008, 0.020, 0.0, 0.00492, 48)],
            },
        ],
    );
    let rep_mid_shallow = verify_geometry(&glb_mid_shallow, &solved_clean, &[], None, 16).unwrap();
    assert!(!rep_mid_shallow.passed);
    assert!(
        rep_mid_shallow.mate_checks[0]
            .failure_codes
            .contains(&"mate_mesh_loose_fit".to_string()),
        "{:?}",
        rep_mid_shallow.mate_checks[0]
    );

    // 4c. Mid-bore missing wall (open air gap between lower/upper rings -> <75% coverage at middle depth)
    // MUST FAIL mate_bore_missing_or_sealed!
    let glb_mid_missing = dir.join("mid_missing_wall.glb");
    write_glb(
        &glb_mid_missing,
        &[
            MeshSpec {
                node_name: "socket_body".into(),
                primitives: vec![
                    push_hollow_cyl_y_prims(0.0, 0.0, 0.012, 0.0, 0.018, 0.00502, 48),
                    push_hollow_cyl_y_prims(0.0, 0.016, 0.020, 0.0, 0.018, 0.00502, 48),
                ],
            },
            MeshSpec {
                node_name: "dowel_peg".into(),
                primitives: vec![push_cyl_y_prims(0.0, 0.008, 0.020, 0.0, 0.00492, 48)],
            },
        ],
    );
    let rep_mid_miss = verify_geometry(&glb_mid_missing, &solved_clean, &[], None, 16).unwrap();
    assert!(!rep_mid_miss.passed);
    assert!(
        rep_mid_miss.mate_checks[0]
            .failure_codes
            .contains(&"mate_bore_missing_or_sealed".to_string()),
        "{:?}",
        rep_mid_miss.mate_checks[0]
    );

    // 5. Partial holed seat with misleading 100% AABB fails mate_insufficient_contact_area!
    let bp_seat = parse_blueprint_toml(
        r#"
[meta]
name = "Holed Seat"
units = "mm"

[[parts]]
id = "base_frame"
label = "Base Frame"
role = "structure"
layer = "base"
shape = "box"
pos = [0.0, 10.0, 0.0]
size = [36.0, 20.0, 36.0]
mesh_patterns = ["base_frame"]

[[parts]]
id = "top_plate"
label = "Top Plate"
role = "removable"
layer = "cap"
shape = "box"
pos = [0.0, 22.0, 0.0]
size = [36.0, 4.0, 36.0]
mesh_patterns = ["top_plate"]

[[constraints]]
kind = "seat_face"
id = "plate_seat"
part = "top_plate"
support = "base_frame"
normal = [0.0, 1.0, 0.0]
nominal_gap = 0.0
min_gap = -0.02
max_gap = 0.08
min_contact_ratio = 0.5
approach_distance = 12.0
steps = 8
"#,
    )
    .unwrap();
    let solved_seat = solve_blueprint(&bp_seat).unwrap();
    assert!(solved_seat.passed); // AABB looks 100% seated
    let glb_holed = dir.join("holed_seat.glb");
    write_glb(
        &glb_holed,
        &[
            MeshSpec {
                node_name: "base_frame".into(),
                primitives: push_holed_plate_y(0.0, 0.0, 0.020, 0.0, 0.036, 0.030),
            },
            MeshSpec {
                node_name: "top_plate".into(),
                primitives: vec![push_box_prims(0.0, 0.022, 0.0, 0.036, 0.004, 0.036)],
            },
        ],
    );
    let rep_holed = verify_geometry(&glb_holed, &solved_seat, &[], None, 16).unwrap();
    assert!(!rep_holed.passed);
    assert!(
        rep_holed.mate_checks[0]
            .failure_codes
            .contains(&"mate_insufficient_contact_area".to_string()),
        "{:?}",
        rep_holed.mate_checks[0]
    );
    let ratio = rep_holed.mate_checks[0].measurements["contact_ratio"]
        .as_f64()
        .unwrap();
    assert!(ratio > 0.27 && ratio < 0.34, "expected ~0.3056, got {ratio}");

    // 6. Zero-gap thin blocker (0.25mm) skipped by steps=8 MUST be caught!
    let bp_thin = parse_blueprint_toml(
        r#"
[meta]
name = "Thin Blocker"
units = "mm"
[vars]
d_nom = 10.0

[[parts]]
id = "socket_body"
label = "Socket"
role = "structure"
layer = "base"
shape = "box"
pos = [0.0, 10.0, 0.0]
size = [36.0, 20.0, 36.0]
mesh_patterns = ["socket_body"]

[[parts]]
id = "short_peg"
label = "Short Peg"
role = "internal"
layer = "pin"
shape = "cylinder"
pos = [0.0, 19.0, 0.0]
size = ["d_nom - 0.16", 2.0, "d_nom - 0.16"]
mesh_patterns = ["short_peg"]

[[parts]]
id = "thin_blade"
label = "Thin Blade"
role = "structure"
layer = "blocker"
shape = "box"
pos = [0.0, 26.5, 0.0]
size = [30.0, 0.25, 30.0]
mesh_patterns = ["thin_blade"]

[[constraints]]
kind = "peg_socket"
id = "thin_check"
peg = "short_peg"
socket = "socket_body"
nominal = "d_nom"
clearance_basis = "radial"
fit_class = "clearance"
min_clearance = 0.04
max_clearance = 0.18
peg_diameter = "d_nom - 0.16"
socket_diameter = "d_nom + 0.04"
insertion_axis = [0.0, -1.0, 0.0]
insertion_depth = 2.0
approach_distance = 24.0
steps = 8
"#,
    )
    .unwrap();
    let solved_thin = solve_blueprint(&bp_thin).unwrap();
    assert!(!solved_thin.passed);
    assert!(solved_thin.mates[0]
        .failure_codes
        .contains(&"mate_insertion_blocked".to_string()));

    let glb_thin = dir.join("thin.glb");
    write_glb(
        &glb_thin,
        &[
            MeshSpec {
                node_name: "socket_body".into(),
                primitives: vec![push_hollow_cyl_y_prims(0.0, 0.0, 0.020, 0.0, 0.018, 0.00502, 48)],
            },
            MeshSpec {
                node_name: "short_peg".into(),
                primitives: vec![push_cyl_y_prims(0.0, 0.018, 0.020, 0.0, 0.00492, 48)],
            },
            MeshSpec {
                node_name: "thin_blade".into(),
                primitives: vec![push_box_prims(0.0, 0.0265, 0.0, 0.030, 0.00025, 0.030)],
            },
        ],
    );
    let rep_thin = verify_geometry(&glb_thin, &solved_thin, &[], None, 8).unwrap();
    assert!(!rep_thin.passed);
    assert!(rep_thin.mate_checks[0]
        .failure_codes
        .contains(&"mate_insertion_blocked".to_string()));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn typed_mates_open_library_fixtures_portable() {
    // Portable lookup: explicit env override (`BLUEDRAFT_BRAIN_FIXTURES_DIR`) -> sibling checkout via
    // `CARGO_MANIFEST_DIR` -> embedded portable fallback for standalone checkouts without `bluedraft-brain`.
    let external_dir: Option<std::path::PathBuf> = match std::env::var_os("BLUEDRAFT_BRAIN_FIXTURES_DIR") {
        Some(v) if !v.is_empty() => {
            let p = std::path::PathBuf::from(v);
            assert!(
                p.is_dir(),
                "BLUEDRAFT_BRAIN_FIXTURES_DIR points to missing directory: {:?}",
                p
            );
            Some(p)
        }
        Some(_) => None, // explicit empty override forces embedded fallback path for standalone testing
        None => {
            let sibling = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../../bluedraft-brain/library/fixtures");
            sibling.is_dir().then_some(sibling)
        }
    };

    const EMBED_PEG_PASS: &str = r#"
[meta]
name = "Peg Socket Single Nominal Pass Probe"
category = "prop"
units = "mm"
[vars]
d_nom = 10.0
housing_w = 36.0
housing_h = 20.0
peg_len = 12.0
[[parts]]
id = "socket_housing"
label = "Socket Housing"
role = "structure"
layer = "base"
shape = "box"
pos = [0.0, "housing_h / 2.0", 0.0]
size = ["housing_w", "housing_h", "housing_w"]
[[parts]]
id = "dowel_peg"
label = "Dowel Peg"
role = "internal"
layer = "insert"
shape = "cylinder"
pos = [0.0, "housing_h - peg_len / 2.0", 0.0]
size = ["d_nom - 0.16", "peg_len", "d_nom - 0.16"]
[[constraints]]
kind = "grounded"
part = "socket_housing"
[[constraints]]
kind = "peg_socket"
id = "dowel_fit"
peg = "dowel_peg"
socket = "socket_housing"
nominal = "d_nom"
clearance_basis = "radial"
fit_class = "clearance"
min_clearance = 0.04
max_clearance = 0.18
peg_diameter = "d_nom - 0.16"
socket_diameter = "d_nom + 0.04"
peg_tolerance = [-0.03, 0.02]
socket_tolerance = [-0.02, 0.03]
insertion_axis = [0.0, -1.0, 0.0]
insertion_depth = 10.0
approach_distance = 24.0
steps = 16
"#;
    const EMBED_PEG_FAIL: &str = r#"
[meta]
name = "Peg Socket Single Nominal Fail Probe"
category = "prop"
units = "mm"
[vars]
d_nom = 10.0
housing_w = 36.0
housing_h = 20.0
peg_len = 12.0
[[parts]]
id = "socket_housing"
label = "Socket Housing"
role = "structure"
layer = "base"
shape = "box"
pos = [0.0, "housing_h / 2.0", 0.0]
size = ["housing_w", "housing_h", "housing_w"]
[[parts]]
id = "dowel_peg"
label = "Dowel Peg"
role = "internal"
layer = "insert"
shape = "cylinder"
pos = [0.0, "housing_h - peg_len / 2.0", 0.0]
size = ["d_nom - 0.16", "peg_len", "d_nom - 0.16"]
[[constraints]]
kind = "grounded"
part = "socket_housing"
[[constraints]]
kind = "peg_socket"
id = "dowel_fit"
peg = "dowel_peg"
socket = "socket_housing"
nominal = "d_nom"
clearance_basis = "radial"
fit_class = "clearance"
min_clearance = 0.04
max_clearance = 0.18
peg_diameter = "d_nom - 0.16"
socket_diameter = "d_nom + 0.04"
peg_tolerance = [-0.02, 0.09]
socket_tolerance = [-0.08, 0.02]
insertion_axis = [0.0, -1.0, 0.0]
insertion_depth = 10.0
approach_distance = 24.0
steps = 16
"#;
    const EMBED_SEAT_PASS: &str = r#"
[meta]
name = "Seat Face Contact Pass Probe"
category = "prop"
units = "mm"
[vars]
base_w = 40.0
base_h = 16.0
cap_w = 32.0
cap_h = 6.0
[[parts]]
id = "support_base"
label = "Support Base"
role = "structure"
layer = "base"
shape = "box"
pos = [0.0, "base_h / 2.0", 0.0]
size = ["base_w", "base_h", "base_w"]
[[parts]]
id = "seated_cap"
label = "Seated Cap"
role = "removable"
layer = "cap"
shape = "box"
pos = [0.0, "base_h + cap_h / 2.0", 0.0]
size = ["cap_w", "cap_h", "cap_w"]
[[constraints]]
kind = "grounded"
part = "support_base"
[[constraints]]
kind = "seat_face"
id = "cap_seat"
part = "seated_cap"
support = "support_base"
normal = [0.0, 1.0, 0.0]
nominal_gap = 0.0
min_gap = -0.02
max_gap = 0.08
part_tolerance = [-0.01, 0.01]
support_tolerance = [-0.01, 0.01]
min_contact_ratio = 0.6
approach_distance = 14.0
steps = 16
"#;
    const EMBED_SEAT_FAIL: &str = r#"
[meta]
name = "Seat Face Contact Fail Probe"
category = "prop"
units = "mm"
[vars]
base_w = 40.0
base_h = 16.0
cap_w = 32.0
cap_h = 6.0
overhang_x = 28.0
[[parts]]
id = "support_base"
label = "Support Base"
role = "structure"
layer = "base"
shape = "box"
pos = [0.0, "base_h / 2.0", 0.0]
size = ["base_w", "base_h", "base_w"]
[[parts]]
id = "seated_cap"
label = "Seated Cap"
role = "removable"
layer = "cap"
shape = "box"
pos = ["overhang_x", "base_h + cap_h / 2.0", 0.0]
size = ["cap_w", "cap_h", "cap_w"]
[[constraints]]
kind = "grounded"
part = "support_base"
[[constraints]]
kind = "seat_face"
id = "cap_seat"
part = "seated_cap"
support = "support_base"
normal = [0.0, 1.0, 0.0]
nominal_gap = 0.0
min_gap = -0.02
max_gap = 0.08
part_tolerance = [-0.01, 0.01]
support_tolerance = [-0.01, 0.01]
min_contact_ratio = 0.6
approach_distance = 14.0
steps = 16
"#;

    for (base, expected_kind, expected_code, fb_pass, fb_fail) in [
        (
            "peg-socket-single-nominal-fit",
            "peg_socket",
            "mate_jam_mmc",
            EMBED_PEG_PASS,
            EMBED_PEG_FAIL,
        ),
        (
            "seat-face-contact-and-approach",
            "seat_face",
            "mate_insufficient_contact_area",
            EMBED_SEAT_PASS,
            EMBED_SEAT_FAIL,
        ),
    ] {
        let (pass_raw, fail_raw) = if let Some(ref lib_dir) = external_dir {
            (
                fs::read_to_string(lib_dir.join(format!("{base}-pass.bp.toml"))).unwrap(),
                fs::read_to_string(lib_dir.join(format!("{base}-fail.bp.toml"))).unwrap(),
            )
        } else {
            (fb_pass.to_string(), fb_fail.to_string())
        };

        let pass_solved = solve_blueprint(&parse_blueprint_toml(&pass_raw).unwrap()).unwrap();
        assert!(pass_solved.passed, "{base}-pass failed: {:?}", pass_solved.constraints);
        assert_eq!(pass_solved.mates.len(), 1);
        assert_eq!(pass_solved.mates[0].kind, expected_kind);

        let fail_solved = solve_blueprint(&parse_blueprint_toml(&fail_raw).unwrap()).unwrap();
        assert!(!fail_solved.passed, "{base}-fail unexpectedly passed");
        assert_eq!(
            fail_solved.fail_count, 1,
            "expected ONLY the named mate to fail: {:?}",
            fail_solved.constraints
        );
        assert_eq!(fail_solved.mates.len(), 1);
        assert!(!fail_solved.mates[0].passed);
        assert!(
            fail_solved.mates[0]
                .failure_codes
                .contains(&expected_code.to_string()),
            "{base}-fail codes: {:?}",
            fail_solved.mates[0].failure_codes
        );
    }
}

#[test]
fn typed_mates_hierarchy_rollup() {
    // Hierarchy roll-up: cm child inside mm root, failed child mate propagates, depth-limited proxy fails closed!
    let dir = temp_dir("hier");
    let sub_dir = dir.join("sub");
    fs::create_dir_all(&sub_dir).unwrap();

    let child_ok = r#"
[meta]
name = "Child Cartridge"
units = "cm"
[vars]
d_nom = 1.0
[[parts]]
id = "c_sock"
label = "Child Socket"
role = "structure"
layer = "sub"
shape = "box"
pos = [0.0, 1.0, 0.0]
size = [3.0, 2.0, 3.0]
[[parts]]
id = "c_peg"
label = "Child Peg"
role = "internal"
layer = "sub"
shape = "cylinder"
pos = [0.0, 1.4, 0.0]
size = ["d_nom - 0.016", 1.2, "d_nom - 0.016"]
[[constraints]]
kind = "peg_socket"
id = "child_pin"
peg = "c_peg"
socket = "c_sock"
nominal = "d_nom"
clearance_basis = "radial"
fit_class = "clearance"
min_clearance = 0.004
max_clearance = 0.018
peg_diameter = "d_nom - 0.016"
socket_diameter = "d_nom + 0.004"
insertion_axis = [0.0, -1.0, 0.0]
insertion_depth = 1.0
approach_distance = 2.4
"#;
    fs::write(sub_dir.join("child.bp.toml"), child_ok).unwrap();

    let root = r#"
[meta]
name = "Root Assembly"
units = "mm"
[[parts]]
id = "frame"
label = "Frame"
role = "structure"
layer = "main"
shape = "box"
pos = [0.0, 10.0, 0.0]
size = [80.0, 20.0, 80.0]
[[parts]]
id = "sub_slot"
label = "Sub Slot"
role = "internal"
layer = "sub"
detail_level = "expanded"
sub_blueprint = "sub/child.bp.toml"
pos = [10.0, 30.0, 0.0]
size = [30.0, 20.0, 30.0]
[[constraints]]
kind = "grounded"
part = "frame"
"#;
    let root_path = dir.join("root.bp.toml");
    fs::write(&root_path, root).unwrap();

    let tree_ok = solve_blueprint_tree_at_depth(&root_path, None).unwrap();
    assert!(tree_ok.passed, "{:?}", tree_ok.mates);
    assert_eq!(tree_ok.mates.len(), 1);
    assert_eq!(tree_ok.mates[0].units, "mm");
    assert!((tree_ok.mates[0].measurements["nominal_mm"].as_f64().unwrap() - 10.0).abs() < 1e-9);

    // Depth-capped at 0 -> child downgraded to Proxy -> MUST fail closed with mate_depth_limited_proxy_unverified!
    let tree_proxy = solve_blueprint_tree_at_depth(&root_path, Some(0)).unwrap();
    assert!(!tree_proxy.passed);
    assert!(tree_proxy.mates[0]
        .failure_codes
        .contains(&"mate_depth_limited_proxy_unverified".to_string()));

    // 6. Recursive spec_hash binding: child tolerance edit invalidates root spec_hash,
    // root-only mate with edited expanded obstacle child invalidates root spec_hash,
    // while mate-free hierarchy keeps exact root-only spec_hash!
    let child_ok_alt = child_ok.replace("min_clearance = 0.004", "min_clearance = 0.005");
    fs::write(sub_dir.join("child.bp.toml"), &child_ok_alt).unwrap();
    let tree_ok_alt = solve_blueprint_tree_at_depth(&root_path, None).unwrap();
    assert!(tree_ok_alt.passed);
    assert_ne!(
        tree_ok.spec_hash, tree_ok_alt.spec_hash,
        "editing a child mate limit must invalidate root spec_hash"
    );
    assert_ne!(
        tree_ok.spec_hash, tree_proxy.spec_hash,
        "depth-limited solve must not share spec_hash with expanded solve"
    );

    // Mate-free hierarchy keeps byte-identical root spec_hash!
    let child_no_mate = r#"
[meta]
name = "No Mate Child"
units = "cm"
[[parts]]
id = "block"
label = "Block"
role = "structure"
layer = "main"
shape = "box"
pos = [0.0, 1.0, 0.0]
size = [2.0, 2.0, 2.0]
"#;
    fs::write(sub_dir.join("child.bp.toml"), child_no_mate).unwrap();
    let root_only_solved = solve_blueprint(&parse_blueprint_toml(root).unwrap()).unwrap();
    let tree_no_mate = solve_blueprint_tree_at_depth(&root_path, None).unwrap();
    assert!(tree_no_mate.mates.is_empty());
    assert_eq!(tree_no_mate.spec_hash, root_only_solved.spec_hash);

    // Root-only mate with edited expanded obstacle child invalidates root spec_hash!
    let root_with_mate = r#"
[meta]
name = "Root Mate + Expanded Obstacle"
units = "mm"
[vars]
gap_nom = 0.0
[[parts]]
id = "base"
label = "Base"
role = "structure"
layer = "main"
shape = "box"
pos = [0.0, 5.0, 0.0]
size = [40.0, 10.0, 40.0]
[[parts]]
id = "plate"
label = "Plate"
role = "removable"
layer = "main"
shape = "box"
pos = [0.0, 13.0, 0.0]
size = [20.0, 6.0, 20.0]
[[parts]]
id = "obs_slot"
label = "Obstacle Slot"
role = "internal"
layer = "sub"
detail_level = "expanded"
sub_blueprint = "sub/child.bp.toml"
pos = [60.0, 10.0, 0.0]
size = [20.0, 20.0, 20.0]
[[constraints]]
kind = "seat_face"
id = "root_seat"
part = "plate"
support = "base"
normal = [0.0, 1.0, 0.0]
nominal_gap = "gap_nom"
min_gap = 0.0
max_gap = 0.1
min_contact_ratio = 0.8
approach_distance = 10.0
"#;
    let root_mate_path = dir.join("root_mate.bp.toml");
    fs::write(&root_mate_path, root_with_mate).unwrap();
    let t_obs_1 = solve_blueprint_tree_at_depth(&root_mate_path, None).unwrap();
    assert!(t_obs_1.passed);
    fs::write(
        sub_dir.join("child.bp.toml"),
        child_no_mate.replace("size = [2.0, 2.0, 2.0]", "size = [2.2, 2.0, 2.0]"),
    )
    .unwrap();
    let t_obs_2 = solve_blueprint_tree_at_depth(&root_mate_path, None).unwrap();
    assert!(t_obs_2.passed);
    assert_ne!(
        t_obs_1.spec_hash, t_obs_2.spec_hash,
        "editing an expanded obstacle child under a mate-bearing root must invalidate spec_hash"
    );

    // Restore child_ok and test failing child mate propagation
    fs::write(sub_dir.join("child.bp.toml"), child_ok).unwrap();
    // Failing child mate propagates to root fail_count and passed=false
    let child_jam = child_ok.replace("min_clearance = 0.004", "min_clearance = 0.050");
    fs::write(sub_dir.join("child.bp.toml"), child_jam).unwrap();
    let tree_fail = solve_blueprint_tree_at_depth(&root_path, None).unwrap();
    assert!(!tree_fail.passed);
    assert!(tree_fail.fail_count >= 1);
    assert!(tree_fail.mates[0]
        .failure_codes
        .contains(&"mate_jam_mmc".to_string()));

    // Mate-free legacy roundtrip omits `mates` completely in serialized JSON!
    let legacy = solve_blueprint(
        &parse_blueprint_toml(
            r#"
[meta]
name = "Legacy"
units = "mm"
[[parts]]
id = "a"
label = "A"
role = "structure"
layer = "main"
shape = "box"
pos = [0, 5, 0]
size = [10, 10, 10]
[[constraints]]
kind = "grounded"
part = "a"
"#,
        )
        .unwrap(),
    )
    .unwrap();
    let legacy_json = serde_json::to_value(&legacy).unwrap();
    assert!(legacy_json.get("mates").is_none());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn typed_mates_section4_hardening_negatives() {
    let dir = std::env::temp_dir().join(format!(
        "bd_wave3_sec4_neg_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();

    // 1. Explicit obstacles list CANNOT skip another non-moving part-owned mesh in the path!
    let bp_hidden_obs = parse_blueprint_toml(
        r#"
[meta]
name = "Explicit Obstacles Must Check All Non-Moving Meshes"
units = "mm"
[vars]
d_nom = 10.0
[[parts]]
id = "socket_body"
label = "Socket"
role = "structure"
layer = "base"
shape = "box"
pos = [0.0, 10.0, 0.0]
size = [36.0, 20.0, 36.0]
mesh_patterns = ["socket_body"]
[[parts]]
id = "dowel_peg"
label = "Peg"
role = "removable"
layer = "insert"
shape = "cylinder"
pos = [0.0, 14.0, 0.0]
size = ["d_nom - 0.16", 12.0, "d_nom - 0.16"]
mesh_patterns = ["dowel_peg"]
[[parts]]
id = "far_baffle"
label = "Far Baffle"
role = "structure"
layer = "base"
shape = "box"
pos = [80.0, 25.0, 0.0]
size = [10.0, 4.0, 10.0]
mesh_patterns = ["far_baffle"]
[[parts]]
id = "omitted_blocker"
label = "Omitted Blocker"
role = "structure"
layer = "base"
shape = "box"
pos = [0.0, 25.0, 0.0]
size = [20.0, 2.0, 20.0]
mesh_patterns = ["omitted_blocker"]
[[constraints]]
kind = "peg_socket"
id = "dowel_mate"
peg = "dowel_peg"
socket = "socket_body"
nominal = "d_nom"
peg_diameter = "d_nom - 0.16"
socket_diameter = "d_nom + 0.04"
clearance_basis = "radial"
fit_class = "clearance"
min_clearance = 0.04
max_clearance = 0.18
insertion_axis = [0.0, -1.0, 0.0]
insertion_depth = 10.0
approach_distance = 18.0
obstacles = ["far_baffle"]
"#,
    )
    .unwrap();
    let solved_hidden = solve_blueprint(&bp_hidden_obs).unwrap();
    let glb_hidden = dir.join("hidden_obs.glb");
    write_glb(
        &glb_hidden,
        &[
            MeshSpec {
                node_name: "socket_body".into(),
                primitives: vec![push_hollow_cyl_y_prims(0.0, 0.0, 0.020, 0.0, 0.018, 0.00502, 48)],
            },
            MeshSpec {
                node_name: "dowel_peg".into(),
                primitives: vec![push_cyl_y_prims(0.0, 0.008, 0.020, 0.0, 0.00492, 48)],
            },
            MeshSpec {
                node_name: "far_baffle".into(),
                primitives: vec![push_box_prims(0.080, 0.025, 0.0, 0.010, 0.004, 0.010)],
            },
            MeshSpec {
                node_name: "omitted_blocker".into(),
                primitives: vec![push_box_prims(0.0, 0.025, 0.0, 0.020, 0.002, 0.020)],
            },
        ],
    );
    let rep_hidden = verify_geometry(&glb_hidden, &solved_hidden, &[], None, 16).unwrap();
    assert!(!rep_hidden.passed);
    assert!(
        rep_hidden.mate_checks[0]
            .failure_codes
            .contains(&"mate_insertion_blocked".to_string()),
        "{:?}",
        rep_hidden.mate_checks[0]
    );
    assert_eq!(
        rep_hidden.mate_checks[0].worst_obstacle.as_deref(),
        Some("omitted_blocker")
    );

    // 2. Ambiguous moving mesh ownership by a THIRD non-proxy part fails closed!
    let bp_third_owner = parse_blueprint_toml(
        r#"
[meta]
name = "Third Part Ambiguous Ownership"
units = "mm"
[vars]
d_nom = 10.0
[[parts]]
id = "socket_body"
label = "Socket"
role = "structure"
layer = "base"
shape = "box"
pos = [0.0, 10.0, 0.0]
size = [36.0, 20.0, 36.0]
mesh_patterns = ["socket_body"]
[[parts]]
id = "dowel_peg"
label = "Peg"
role = "removable"
layer = "insert"
shape = "cylinder"
pos = [0.0, 14.0, 0.0]
size = ["d_nom - 0.16", 12.0, "d_nom - 0.16"]
mesh_patterns = ["dowel_peg"]
[[parts]]
id = "third_clamp"
label = "Third Clamp"
role = "structure"
layer = "base"
shape = "box"
pos = [60.0, 10.0, 0.0]
size = [10.0, 10.0, 10.0]
mesh_patterns = ["*peg*"]
[[constraints]]
kind = "peg_socket"
id = "dowel_mate"
peg = "dowel_peg"
socket = "socket_body"
nominal = "d_nom"
peg_diameter = "d_nom - 0.16"
socket_diameter = "d_nom + 0.04"
clearance_basis = "radial"
fit_class = "clearance"
min_clearance = 0.04
max_clearance = 0.18
insertion_axis = [0.0, -1.0, 0.0]
insertion_depth = 10.0
approach_distance = 18.0
"#,
    )
    .unwrap();
    let solved_third = solve_blueprint(&bp_third_owner).unwrap();
    let glb_third = dir.join("third_owner.glb");
    write_glb(
        &glb_third,
        &[
            MeshSpec {
                node_name: "socket_body".into(),
                primitives: vec![push_hollow_cyl_y_prims(0.0, 0.0, 0.020, 0.0, 0.018, 0.00502, 48)],
            },
            MeshSpec {
                node_name: "dowel_peg".into(),
                primitives: vec![push_cyl_y_prims(0.0, 0.008, 0.020, 0.0, 0.00492, 48)],
            },
        ],
    );
    let rep_third = verify_geometry(&glb_third, &solved_third, &[], None, 16).unwrap();
    assert!(!rep_third.passed);
    assert!(
        rep_third.mate_checks[0]
            .failure_codes
            .contains(&"mate_ambiguous_mesh_binding".to_string()),
        "{:?}",
        rep_third.mate_checks[0]
    );

    // 3. Multi-component obstacle containing a tiny detached solid fully enclosed inside the moving part is caught!
    let bp_enclosed = parse_blueprint_toml(
        r#"
[meta]
name = "Tiny Detached Enclosed Component"
units = "mm"
[[parts]]
id = "base_frame"
label = "Base"
role = "structure"
layer = "base"
shape = "box"
pos = [0.0, 5.0, 0.0]
size = [40.0, 10.0, 40.0]
mesh_patterns = ["base_frame"]
[[parts]]
id = "top_plate"
label = "Plate"
role = "removable"
layer = "top"
shape = "box"
pos = [0.0, 15.0, 0.0]
size = [20.0, 10.0, 20.0]
mesh_patterns = ["top_plate"]
[[parts]]
id = "multi_obs"
label = "Multi Obstacle"
role = "structure"
layer = "base"
shape = "box"
pos = [80.0, 15.0, 0.0]
size = [10.0, 10.0, 10.0]
mesh_patterns = ["multi_obs"]
[[constraints]]
kind = "seat_face"
id = "seat_enc"
part = "top_plate"
support = "base_frame"
normal = [0.0, 1.0, 0.0]
nominal_gap = 0.0
min_gap = 0.0
max_gap = 0.1
min_contact_ratio = 0.8
approach_distance = 12.0
"#,
    )
    .unwrap();
    let solved_enc = solve_blueprint(&bp_enclosed).unwrap();
    let glb_enc = dir.join("enclosed_comp.glb");
    write_glb(
        &glb_enc,
        &[
            MeshSpec {
                node_name: "base_frame".into(),
                primitives: vec![push_box_prims(0.0, 0.005, 0.0, 0.040, 0.010, 0.040)],
            },
            MeshSpec {
                node_name: "top_plate".into(),
                primitives: vec![push_box_prims(0.0, 0.015, 0.0, 0.020, 0.010, 0.020)],
            },
            MeshSpec {
                node_name: "multi_obs".into(),
                primitives: vec![
                    // High-poly distant cylinder + tiny detached 1mm cube completely inside top_plate!
                    push_cyl_y_prims(0.080, 0.010, 0.020, 0.0, 0.005, 64),
                    push_box_prims(0.0, 0.015, 0.0, 0.001, 0.001, 0.001),
                ],
            },
        ],
    );
    let rep_enc = verify_geometry(&glb_enc, &solved_enc, &[], None, 16).unwrap();
    assert!(!rep_enc.passed);
    assert!(
        rep_enc.mate_checks[0]
            .failure_codes
            .contains(&"mate_insertion_blocked".to_string()),
        "{:?}",
        rep_enc.mate_checks[0]
    );

    // 4. Strict contact_ratio floor (0.799 < 0.80 MUST fail — zero 0.002 slack!)
    // AND thin 0.015mm lip on support inside the former 0.05mm dead band MUST fail!
    let bp_seat_strict = parse_blueprint_toml(
        r#"
[meta]
name = "Strict Seat Contact & Thin Lip"
units = "mm"
[[parts]]
id = "base_frame"
label = "Base"
role = "structure"
layer = "base"
shape = "box"
pos = [0.0, 5.0, 0.0]
size = [20.0, 10.0, 20.0]
mesh_patterns = ["base_frame"]
[[parts]]
id = "top_plate"
label = "Plate"
role = "removable"
layer = "top"
shape = "box"
pos = [0.0, 13.0, 0.0]
size = [20.0, 6.0, 20.0]
mesh_patterns = ["top_plate"]
[[constraints]]
kind = "seat_face"
id = "seat_strict"
part = "top_plate"
support = "base_frame"
normal = [0.0, 1.0, 0.0]
nominal_gap = 0.0
min_gap = 0.0
max_gap = 0.05
min_contact_ratio = 0.80
approach_distance = 10.0
"#,
    )
    .unwrap();
    let solved_seat_strict = solve_blueprint(&bp_seat_strict).unwrap();

    // 4a: Contact overlap 15.98 / 20.0 = 0.799 < 0.80 -> MUST fail mate_insufficient_contact_area!
    let glb_ratio_799 = dir.join("ratio_799.glb");
    write_glb(
        &glb_ratio_799,
        &[
            MeshSpec {
                node_name: "base_frame".into(),
                primitives: vec![push_box_prims(-0.00201, 0.005, 0.0, 0.01598, 0.010, 0.020)],
            },
            MeshSpec {
                node_name: "top_plate".into(),
                primitives: vec![push_box_prims(0.0, 0.013, 0.0, 0.020, 0.006, 0.020)],
            },
        ],
    );
    let rep_799 = verify_geometry(&glb_ratio_799, &solved_seat_strict, &[], None, 16).unwrap();
    assert!(!rep_799.passed);
    assert!(
        rep_799.mate_checks[0]
            .failure_codes
            .contains(&"mate_insufficient_contact_area".to_string()),
        "{:?}",
        rep_799.mate_checks[0]
    );

    // 4b: Thin 0.015mm lip on support sitting 0.015mm above the seat (y in [0.010015, 0.010030])
    // inside the former 0.05mm dead band -> MUST be caught as mate_insertion_blocked!
    let glb_thin_lip = dir.join("thin_lip.glb");
    write_glb(
        &glb_thin_lip,
        &[
            MeshSpec {
                node_name: "base_frame".into(),
                primitives: vec![
                    push_box_prims(0.0, 0.005, 0.0, 0.020, 0.010, 0.020),
                    // 0.015mm tall bump sitting 0.015mm above seat at y=[0.010015, 0.010030]
                    push_box_prims(0.0, 0.0100225, 0.0, 0.004, 0.000015, 0.004),
                ],
            },
            MeshSpec {
                node_name: "top_plate".into(),
                primitives: vec![push_box_prims(0.0, 0.013, 0.0, 0.020, 0.006, 0.020)],
            },
        ],
    );
    let rep_lip = verify_geometry(&glb_thin_lip, &solved_seat_strict, &[], None, 16).unwrap();
    assert!(!rep_lip.passed);
    assert!(
        rep_lip.mate_checks[0]
            .failure_codes
            .contains(&"mate_insertion_blocked".to_string()),
        "{:?}",
        rep_lip.mate_checks[0]
    );

    let _ = fs::remove_dir_all(&dir);
}
