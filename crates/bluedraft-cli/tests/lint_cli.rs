use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "bluedraft_lint_cli_{name}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn pad4(buf: &mut Vec<u8>) {
    while buf.len() % 4 != 0 {
        buf.push(0);
    }
}

fn push_f32(buf: &mut Vec<u8>, vals: &[f32]) -> (usize, usize) {
    pad4(buf);
    let off = buf.len();
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    (off, buf.len() - off)
}

fn push_u16(buf: &mut Vec<u8>, vals: &[u16]) -> (usize, usize) {
    pad4(buf);
    let off = buf.len();
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    (off, buf.len() - off)
}

fn box_mesh(hx: f32, hy: f32, hz: f32) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u16>) {
    let faces = [
        ([-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]),
        ([hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]),
        ([hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]),
        ([-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]),
        ([-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]),
        ([-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]),
    ];
    let uvs_face = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let mut pos = Vec::new();
    let mut uvs = Vec::new();
    let mut idx = Vec::new();
    for (p0, p1, p2, p3) in faces {
        let b = pos.len() as u16;
        pos.extend_from_slice(&[p0, p1, p2, p3]);
        uvs.extend_from_slice(&uvs_face);
        idx.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    (pos, uvs, idx)
}

fn write_colliding_anim_glb(path: &PathBuf, end_x: f32) {
    let (pa, ua, ia) = box_mesh(0.10, 0.10, 0.10);
    let (pb, ub, ib) = box_mesh(0.10, 0.06, 0.06);
    let mut bin = Vec::new();
    let (pa_o, pa_l) = push_f32(&mut bin, &pa.iter().flat_map(|p| *p).collect::<Vec<_>>());
    let (ua_o, ua_l) = push_f32(&mut bin, &ua.iter().flat_map(|u| *u).collect::<Vec<_>>());
    let (ia_o, ia_l) = push_u16(&mut bin, &ia);
    let (pb_o, pb_l) = push_f32(&mut bin, &pb.iter().flat_map(|p| *p).collect::<Vec<_>>());
    let (ub_o, ub_l) = push_f32(&mut bin, &ub.iter().flat_map(|u| *u).collect::<Vec<_>>());
    let (ib_o, ib_l) = push_u16(&mut bin, &ib);
    let (t_o, t_l) = push_f32(&mut bin, &[0.0f32, 1.0f32]);
    // At t=0: x=0.198 -> overlaps static post [-0.10, 0.10] by 2mm.
    // At t=1: x=end_x (e.g. 0.14 -> overlaps by 60mm!).
    let (v_o, v_l) = push_f32(&mut bin, &[0.198, 0.0, 0.0, end_x, 0.0, 0.0]);
    pad4(&mut bin);

    let root = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0, 1] }],
        "nodes": [
            { "name": "anchor_post", "mesh": 0, "extras": { "bluedraft_node_id": "anchor_post" } },
            { "name": "ram_bar", "mesh": 1, "translation": [0.198, 0.0, 0.0], "extras": { "bluedraft_node_id": "ram_bar" } }
        ],
        "meshes": [
            { "name": "anchor_post", "primitives": [{ "attributes": { "POSITION": 0, "TEXCOORD_0": 1 }, "indices": 2, "material": 0, "mode": 4 }] },
            { "name": "ram_bar", "primitives": [{ "attributes": { "POSITION": 3, "TEXCOORD_0": 4 }, "indices": 5, "material": 1, "mode": 4 }] }
        ],
        "materials": [
            { "name": "mat_post", "pbrMetallicRoughness": { "baseColorFactor": [0.25, 0.45, 0.72, 1.0], "roughnessFactor": 0.45, "metallicFactor": 0.2 } },
            { "name": "mat_ram", "pbrMetallicRoughness": { "baseColorFactor": [0.85, 0.42, 0.15, 1.0], "roughnessFactor": 0.35, "metallicFactor": 0.6 } }
        ],
        "animations": [{
            "name": "slide",
            "samplers": [{ "input": 6, "output": 7, "interpolation": "LINEAR" }],
            "channels": [{ "sampler": 0, "target": { "node": 1, "path": "translation" } }]
        }],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": pa.len(), "type": "VEC3", "min": [-0.1, -0.1, -0.1], "max": [0.1, 0.1, 0.1] },
            { "bufferView": 1, "componentType": 5126, "count": ua.len(), "type": "VEC2" },
            { "bufferView": 2, "componentType": 5123, "count": ia.len(), "type": "SCALAR" },
            { "bufferView": 3, "componentType": 5126, "count": pb.len(), "type": "VEC3", "min": [-0.1, -0.06, -0.06], "max": [0.1, 0.06, 0.06] },
            { "bufferView": 4, "componentType": 5126, "count": ub.len(), "type": "VEC2" },
            { "bufferView": 5, "componentType": 5123, "count": ib.len(), "type": "SCALAR" },
            { "bufferView": 6, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0] },
            { "bufferView": 7, "componentType": 5126, "count": 2, "type": "VEC3" }
        ],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pa_o, "byteLength": pa_l, "target": 34962 },
            { "buffer": 0, "byteOffset": ua_o, "byteLength": ua_l, "target": 34962 },
            { "buffer": 0, "byteOffset": ia_o, "byteLength": ia_l, "target": 34963 },
            { "buffer": 0, "byteOffset": pb_o, "byteLength": pb_l, "target": 34962 },
            { "buffer": 0, "byteOffset": ub_o, "byteLength": ub_l, "target": 34962 },
            { "buffer": 0, "byteOffset": ib_o, "byteLength": ib_l, "target": 34963 },
            { "buffer": 0, "byteOffset": t_o, "byteLength": t_l },
            { "buffer": 0, "byteOffset": v_o, "byteLength": v_l }
        ],
        "buffers": [{ "byteLength": bin.len() }]
    });

    let mut json_bytes = serde_json::to_vec(&root).unwrap();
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
    out.extend_from_slice(&bin);
    fs::write(path, out).unwrap();
}

#[test]
fn cli_lint_exit_codes_baselines_approved_contacts_and_crops() {
    let dir = temp_dir("end_to_end");
    let glb = dir.join("scene.glb");
    let baseline = dir.join("baseline.json");
    let contacts = dir.join("contacts.json");
    let crops_dir = dir.join("crops");
    write_colliding_anim_glb(&glb, 0.14);

    let bin = env!("CARGO_BIN_EXE_bluedraft");

    // 1. Default `--fail-on never` exits 0 even with collisions and saves baseline!
    let out1 = Command::new(bin)
        .args([
            "lint",
            glb.to_str().unwrap(),
            "--frames",
            "0:30",
            "--step",
            "15",
            "--fps",
            "30",
            "--save-baseline",
            baseline.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out1.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out1.stderr));
    let rep1: Value = serde_json::from_slice(&out1.stdout).unwrap();
    assert_eq!(rep1["should_fail"], false);
    assert!(rep1["new_or_worse_errors"].as_u64().unwrap() >= 2);
    assert!(baseline.is_file());

    // 2. `--fail-on error` exits with code 6 and refuses to overwrite `--save-baseline`!
    let protected_baseline = dir.join("protected_baseline.json");
    fs::write(&protected_baseline, "SENTINEL_UNTOUCHED").unwrap();
    let out2 = Command::new(bin)
        .args([
            "lint",
            glb.to_str().unwrap(),
            "--frames",
            "0:30",
            "--step",
            "15",
            "--fps",
            "30",
            "--save-baseline",
            protected_baseline.to_str().unwrap(),
            "--fail-on",
            "error",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out2.status.code(), Some(6), "expected exit code 6, stderr: {}", String::from_utf8_lossy(&out2.stderr));
    let rep2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert_eq!(rep2["should_fail"], true);
    assert_eq!(
        fs::read_to_string(&protected_baseline).unwrap(),
        "SENTINEL_UNTOUCHED",
        "--save-baseline must not overwrite baseline on a failing run"
    );

    // 3. Re-running against saved baseline exits 0 even with `--fail-on warning`!
    let out3 = Command::new(bin)
        .args([
            "lint",
            glb.to_str().unwrap(),
            "--frames",
            "0:30",
            "--step",
            "15",
            "--fps",
            "30",
            "--baseline",
            baseline.to_str().unwrap(),
            "--fail-on",
            "warning",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out3.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out3.stderr));
    let rep3: Value = serde_json::from_slice(&out3.stdout).unwrap();
    assert_eq!(rep3["new_findings"], 0);
    assert_eq!(rep3["worse_findings"], 0);
    assert!(rep3["existing_findings"].as_u64().unwrap() >= 2);

    // 4. Approved contacts + crops: approves f0 (2mm <= 5mm) while still flagging deepening f15/f30 (exit 6)!
    fs::write(
        &contacts,
        r#"[{"pair_a":"anchor_post","pair_b":"ram_bar","max_depth_mm":5.0,"max_deepening_mm":0.5}]"#,
    )
    .unwrap();
    let out4 = Command::new(bin)
        .args([
            "lint",
            glb.to_str().unwrap(),
            "--frames",
            "0:30",
            "--step",
            "15",
            "--fps",
            "30",
            "--approved-contacts",
            contacts.to_str().unwrap(),
            "--crops",
            crops_dir.to_str().unwrap(),
            "--fail-on",
            "error",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out4.status.code(), Some(6));
    let rep4: Value = serde_json::from_slice(&out4.stdout).unwrap();
    assert_eq!(rep4["stats"]["approved_contacts_matched"], 1);
    assert!(crops_dir.join("lint_crops.json").is_file());
    if rep4["stats"]["crops_rendered"].as_u64().unwrap_or(0) > 0 {
        let crop_path = rep4["findings"][0]["crop_path"].as_str().unwrap();
        let img = image::open(crop_path).unwrap().to_rgba8();
        assert_eq!(img.dimensions(), (640, 480));
        // Confirm red highlight pixels were drawn onto the crop!
        let red_px = img
            .pixels()
            .filter(|p| p[0] == 255 && p[1] == 48 && p[2] == 48)
            .count();
        assert!(red_px > 200, "expected red highlight reticle/box pixels, got {red_px}");
    }

    let _ = fs::remove_dir_all(&dir);
}
