use serde_json::{json, Value};
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn project_and_stateful_query_use_the_same_assembly() {
    let mut server = Command::new(env!("CARGO_BIN_EXE_bluedraft-mcp"))
        .current_dir(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../examples/portable-room"
        ))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = server.stdin.take().unwrap();
    for (id, (method, params)) in [
        ("initialize", json!({"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1"}})),
        ("notifications/initialized", json!({})),
        ("tools/list", json!({})),
        ("tools/call", json!({"name":"project","arguments":{"action":"inspect","input":"loft.bdproject"}})),
        ("tools/call", json!({"name":"load_solve","arguments":{"spec":"loft.bp.toml","recursive":true}})),
        ("tools/call", json!({"name":"query","arguments":{"request":{"query":"summary"}}})),
        ("tools/call", json!({"name":"preflight","arguments":{"spec":"loft.bp.toml","strict":true}})),
        ("tools/call", json!({"name":"preflight","arguments":{"spec":"missing.bp.toml","native_only":true}})),
    ].into_iter().enumerate() {
        let mut request = json!({"jsonrpc":"2.0","method":method,"params":params});
        if !method.starts_with("notifications/") {
            request["id"] = json!(id);
        }
        writeln!(input, "{request}").unwrap();
    }
    drop(input);
    let output = server.wait_with_output().unwrap();
    assert!(output.status.success());
    let replies: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(replies.len(), 7);
    assert_eq!(
        replies[0]["result"]["serverInfo"]["version"],
        env!("CARGO_PKG_VERSION")
    );
    let guidance = replies[0]["result"]["instructions"].as_str().unwrap();
    for rule in [
        "supplied geometry",
        "native build",
        "preflight",
        "native_only=true",
        "Do not write custom scripts",
        "Companion",
    ] {
        assert!(guidance.contains(rule), "missing agent guidance: {rule}");
    }
    let tools = replies[1]["result"]["tools"].as_array().unwrap();
    for name in ["project", "load_solve", "query", "preflight"] {
        assert!(tools.iter().any(|tool| tool["name"] == name));
    }
    let result = |i: usize| -> Value {
        let response = &replies[i]["result"];
        assert_ne!(response["isError"], true, "{response}");
        serde_json::from_str(response["content"][0]["text"].as_str().unwrap()).unwrap()
    };
    assert_eq!(result(2)["root"], "loft.bp.toml");
    let report = result(3);
    assert_eq!(report["all_passed"], true);
    let report_inputs = result(5);
    assert_eq!(report_inputs["passed"], true);
    assert_eq!(report_inputs["geometry"].as_array().unwrap().len(), 4);
    assert_eq!(report_inputs["geometry"][3]["bindings"][0], "W");
    assert_eq!(result(6)["passed"], false);
    let state = result(4);
    assert_eq!(state["data"]["name"], "loft");
    assert_eq!(
        state["data"]["mass_balance"]["total_mass_g"],
        report["rolled_up_mass_g"]
    );
}

#[test]
fn track1_to_4_super_tools_over_stdio() {
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static N: AtomicUsize = AtomicUsize::new(0);
    let root = std::env::temp_dir().join(format!(
        "bd-mcp-t14-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(root.join("catalog")).unwrap();

    // 1. Write unstable folding stand blueprint (base_d=44mm tips over when lid opens)
    fs::write(
        root.join("stand.bp.toml"),
        r#"[meta]
name = "mcp_stand"
category = "product"
units = "mm"

[vars]
base_w = { expr = "120.0", provenance = "MEASURED" }
base_d = { initial = 44.0, min = 36.0, max = 140.0, provenance = "INFERRED" }
base_h = { initial = 10.0, min = 6.0, max = 38.0, provenance = "INFERRED" }
lid_h = { expr = "130.0", provenance = "MEASURED" }
lid_t = { expr = "12.0", provenance = "MEASURED" }
hinge_z = "-base_d*0.5"
hinge_y = "base_h+1.5"

[layout]
merge_layers = true
palette = { body = "steel:8b95a5", screen = "steel:3a6ea5" }
solids = """
:base
foot body box base_w,base_h,base_d x=0 y=base_h*0.5 z=0 r=1.5
:lid
panel screen box base_w,lid_h,lid_t x=0 y=hinge_y+lid_h*0.5 z=hinge_z+lid_t*0.5 r=1.5
"""

[[joints]]
id = "lid_hinge"
kind = "hinge"
part_ids = ["lid"]
pivot = [0.0, "hinge_y", "hinge_z"]
axis = [1.0, 0.0, 0.0]
range = [-115.0, 0.0]
duration_s = 1.5
"#,
    )
    .unwrap();

    // 2. Write synthetic colored front & side photo PNGs for spatial_project_pbr
    let front_img = image::RgbImage::from_fn(128, 128, |x, y| {
        if (20..108).contains(&x) && (14..114).contains(&y) {
            if y < 70 {
                image::Rgb([56, 112, 178])
            } else {
                image::Rgb([155, 162, 172])
            }
        } else {
            image::Rgb([245, 245, 245])
        }
    });
    front_img.save(root.join("front.png")).unwrap();
    front_img.save(root.join("side.png")).unwrap();
    // Write a warmer/dimmer photo with a localized shadow patch to exercise calibrate_camera & worst_crops.
    let ref_warm = image::RgbImage::from_fn(128, 128, |x, y| {
        if (20..108).contains(&x) && (14..114).contains(&y) {
            if (66..102).contains(&x) && (22..60).contains(&y) {
                image::Rgb([165, 108, 62])
            } else if y < 70 {
                image::Rgb([68, 104, 146])
            } else {
                image::Rgb([168, 154, 140])
            }
        } else {
            image::Rgb([245, 245, 245])
        }
    });
    ref_warm.save(root.join("front_warm.png")).unwrap();

    // 3. Write a simple architectural .obj room + catalog table for spatial_match_proxies
    let mut obj = String::new();
    let mut v_idx = 1usize;
    let mut push_quad = |p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]| {
        for p in [p0, p1, p2, p3] {
            obj.push_str(&format!("v {:.4} {:.4} {:.4}\n", p[0], p[1], p[2]));
        }
        obj.push_str(&format!(
            "f {} {} {}\nf {} {} {}\n",
            v_idx,
            v_idx + 1,
            v_idx + 2,
            v_idx,
            v_idx + 2,
            v_idx + 3
        ));
        v_idx += 4;
    };
    // Room floor + 4 enclosing walls (4m x 2.6m x 3m)
    push_quad([-2.0, 0.0, -1.5], [2.0, 0.0, -1.5], [2.0, 0.0, 1.5], [-2.0, 0.0, 1.5]);
    push_quad([-2.0, 0.0, -1.5], [2.0, 0.0, -1.5], [2.0, 2.6, -1.5], [-2.0, 2.6, -1.5]);
    push_quad([2.0, 0.0, 1.5], [-2.0, 0.0, 1.5], [-2.0, 2.6, 1.5], [2.0, 2.6, 1.5]);
    push_quad([-2.0, 0.0, 1.5], [-2.0, 0.0, -1.5], [-2.0, 2.6, -1.5], [-2.0, 2.6, 1.5]);
    push_quad([2.0, 0.0, -1.5], [2.0, 0.0, 1.5], [2.0, 2.6, 1.5], [2.0, 2.6, -1.5]);
    // Interior curved elliptical coffee table (1.20m x 0.45m x 0.70m) so RANSAC keeps it as an ObjectProxy
    let segs = 24usize;
    let (rx, rz, y_lo, y_hi) = (0.60_f64, 0.35_f64, 0.05_f64, 0.45_f64);
    for i in 0..segs {
        let a0 = (i as f64) * std::f64::consts::TAU / (segs as f64);
        let a1 = ((i + 1) as f64) * std::f64::consts::TAU / (segs as f64);
        push_quad(
            [rx * a0.cos(), y_lo, rz * a0.sin()],
            [rx * a1.cos(), y_lo, rz * a1.sin()],
            [rx * a1.cos(), y_hi, rz * a1.sin()],
            [rx * a0.cos(), y_hi, rz * a0.sin()],
        );
    }
    fs::write(root.join("room.obj"), obj).unwrap();

    fs::write(
        root.join("catalog/coffee_table.bp.toml"),
        r#"[meta]
name = "coffee_table"
category = "prop"
units = "m"
[layout]
palette = { wood = "96704e" }
solids = """
:body
top wood box 1.20,0.45,0.70 x=0 y=0.225 z=0 r=0
"""
"#,
    )
    .unwrap();

    let mut server = Command::new(env!("CARGO_BIN_EXE_bluedraft-mcp"))
        .current_dir(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = server.stdin.take().unwrap();
    let requests = [
        ("initialize", json!({"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1"}})),
        ("notifications/initialized", json!({})),
        ("tools/list", json!({})),
        ("tools/call", json!({
            "name": "design_iterate",
            "arguments": {
                "spec": "stand.bp.toml",
                "patch_vars": { "base_h": 11.0 },
                "fit": {
                    "balance": true,
                    "min_margin_mm": 5.0,
                    "vars": ["base_d", "base_h"],
                    "max_evals": 48,
                    "budget_secs": 10.0
                },
                "build": true,
                "skip_bake": false,
                "skip_dfm": true,
                "strict": true,
                "verify_mech": true,
                "min_margin_mm": 4.5
            }
        })),
        ("tools/call", json!({
            "name": "verify_mech",
            "arguments": {
                "spec": "stand.bp.toml",
                "glb": "stand_baked.glb",
                "min_margin_mm": 4.5
            }
        })),
        ("tools/call", json!({
            "name": "calibrate_camera",
            "arguments": {
                "reference": "front_warm.png",
                "candidate": "front.png",
                "size": 192,
                "out_json": "camera_response.json",
                "out_sheet": "camera_calib.png"
            }
        })),
        ("tools/call", json!({
            "name": "diff",
            "arguments": {
                "reference": "front_warm.png",
                "candidate": "front.png",
                "size": 192,
                "top_k": 3,
                "out_worst_crops": "worst_crops.png"
            }
        })),
        ("tools/call", json!({
            "name": "spatial_project_pbr",
            "arguments": {
                "glb": "stand_baked.glb",
                "out": "stand_projected.glb",
                "front": "front.png",
                "side": "side.png",
                "size": 256,
                "delight": true,
                "camera_response": "camera_response.json"
            }
        })),
        ("tools/call", json!({
            "name": "interpret",
            "arguments": {
                "input": "room.obj",
                "out": "spatial_room",
                "subject": "room"
            }
        })),
        ("tools/call", json!({
            "name": "spatial_match_proxies",
            "arguments": {
                "interpretation": "spatial_room/interpretation.json",
                "catalog": ["catalog"],
                "top_k": 2
            }
        })),
    ];
    for (id, (method, params)) in requests.into_iter().enumerate() {
        let mut req = json!({"jsonrpc":"2.0","method":method,"params":params});
        if !method.starts_with("notifications/") {
            req["id"] = json!(id);
        }
        writeln!(input, "{req}").unwrap();
    }
    drop(input);

    let output = server.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "bluedraft-mcp failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let replies: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(replies.len(), 9, "{replies:?}");

    let tools = replies[1]["result"]["tools"].as_array().unwrap();
    for expected in [
        "design_iterate",
        "verify_mech",
        "spatial_project_pbr",
        "spatial_match_proxies",
        "fit_vars",
        "calibrate_camera",
        "solve_lighting",
    ] {
        assert!(
            tools.iter().any(|t| t["name"] == expected),
            "missing tool {expected} in tools/list"
        );
    }

    let parse = |i: usize| -> Value {
        let resp = &replies[i]["result"];
        assert_ne!(resp["isError"], true, "call {i} errored: {resp}");
        serde_json::from_str(resp["content"][0]["text"].as_str().unwrap()).unwrap()
    };

    // design_iterate: patch + balance heal + native build + verify_mech in 1 turn
    let iter_rep = parse(2);
    assert_eq!(iter_rep["fit"]["improved"], true, "{iter_rep}");
    assert_eq!(iter_rep["fit"]["committed"], true, "{iter_rep}");
    assert_eq!(iter_rep["build"]["passed"], true, "{iter_rep}");
    assert_eq!(iter_rep["mech"]["passed"], true, "{iter_rep}");
    assert!(
        iter_rep["mech"]["min_tip_margin_mm"].as_f64().unwrap() >= 4.5,
        "{iter_rep}"
    );

    // verify_mech standalone
    let mech_rep = parse(3);
    assert_eq!(mech_rep["passed"], true, "{mech_rep}");
    assert_eq!(mech_rep["bom"].as_array().unwrap().len(), 2, "{mech_rep}");
    assert!(mech_rep["total_mass_g"].as_f64().unwrap() > 1500.0, "{mech_rep}");

    // calibrate_camera
    let calib_rep = parse(4);
    assert_eq!(calib_rep["schema_version"], "bluedraft.camera_response.v1", "{calib_rep}");
    assert!(
        calib_rep["mean_lab_delta_e_after"].as_f64().unwrap()
            < calib_rep["mean_lab_delta_e_before"].as_f64().unwrap(),
        "expected camera calibration to reduce foreground Lab dE: {calib_rep}"
    );
    assert!(root.join("camera_response.json").exists());
    assert!(root.join("camera_calib.png").exists());

    // diff with residual-ranked worst_crops + contact sheet
    let diff_rep = parse(5);
    assert!(diff_rep["mean_lab_delta_e"].as_f64().unwrap() > 4.0, "{diff_rep}");
    assert!(!diff_rep["worst_crops"].as_array().unwrap().is_empty(), "{diff_rep}");
    assert_eq!(
        diff_rep["worst_crops"][0]["kind"],
        "albedo_or_shadow_mismatch",
        "{diff_rep}"
    );
    assert!(root.join("worst_crops.png").exists());
    // MCP diff should return text + overlay PNG + worst-crops PNG (3 content blocks)
    assert_eq!(replies[5]["result"]["content"].as_array().unwrap().len(), 3);

    // spatial_project_pbr with delight + camera_response
    let pbr_rep = parse(6);
    assert!(pbr_rep["texels_projected"].as_u64().unwrap() > 1000, "{pbr_rep}");
    assert!(pbr_rep["coverage_frac"].as_f64().unwrap() > 0.20, "{pbr_rep}");
    assert_eq!(
        pbr_rep["delight_stats"][0]["camera_response_inverted"],
        true,
        "{pbr_rep}"
    );
    assert!(root.join("stand_projected.glb").exists());

    // interpret .obj + spatial_match_proxies
    let interp_rep = parse(7);
    assert_eq!(interp_rep["ready"], true, "{interp_rep}");
    let match_rep = parse(8);
    assert_eq!(match_rep["catalog_blueprints_indexed"], 1, "{match_rep}");
    let results = match_rep["results"].as_array().unwrap();
    assert!(!results.is_empty(), "{match_rep}");
    assert_eq!(results[0]["matches"][0]["name"], "coffee_table", "{match_rep}");
    assert!(
        results[0]["matches"][0]["score"].as_f64().unwrap() >= 0.80,
        "{match_rep}"
    );

    let _ = fs::remove_dir_all(&root);
}
