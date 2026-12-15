//! CLI regression for the path from a BlueDraft sequence to a static GLB.
use serde_json::{json, Value};
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn run(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_bluedraft"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}

fn success(dir: &Path, args: &[&str]) -> Vec<u8> {
    let result = run(dir, args);
    assert!(
        result.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    result.stdout
}

fn unpack(data: &[u8]) -> (Value, &[u8]) {
    assert_eq!(&data[..4], b"glTF");
    assert_eq!(
        u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize,
        data.len()
    );
    let n = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    (
        serde_json::from_slice(&data[20..20 + n]).unwrap(),
        &data[28 + n..],
    )
}

fn triangle() -> Vec<u8> {
    let doc = json!({
        "asset":{"version":"2.0"}, "scenes":[{"nodes":[0]}], "scene":0,
        "nodes":[{"mesh":0,"name":"panel","extras":{"label":"A"}}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
        "materials":[{"name":"copper"}],
        "buffers":[{"byteLength":36}],
        "bufferViews":[{"buffer":0,"byteLength":36,"target":34962}],
        "accessors":[{"bufferView":0,"componentType":5126,"type":"VEC3","count":3,
                       "min":[0,0,0],"max":[1,1,0]}]
    });
    pack(
        &doc,
        &[0.0f32, 0., 0., 1., 0., 0., 0., 1., 0.]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
}

fn pack(root: &Value, bin: &[u8]) -> Vec<u8> {
    let mut doc = serde_json::to_vec(root).unwrap();
    while !doc.len().is_multiple_of(4) {
        doc.push(b' ');
    }
    let mut data = b"glTF".to_vec();
    for v in [2, (doc.len() + bin.len() + 28) as u32, doc.len() as u32] {
        data.extend_from_slice(&v.to_le_bytes());
    }
    data.extend_from_slice(b"JSON");
    data.extend(doc);
    data.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    data.extend_from_slice(b"BIN\0");
    data.extend_from_slice(bin);
    data
}

#[test]
fn animate_then_seek_by_name_index_or_frame() {
    let dir = std::env::temp_dir().join(format!("bluedraft-sample-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("in.glb"), triangle()).unwrap();
    fs::write(
        dir.join("test.bp.toml"),
        r#"
[meta]
name = "test"
units = "m"
[envelope]
shape = "box"
width = 6.0
height = 4.0
depth = 4.0
[[parts]]
id = "panel"
role = "shell_lid"
shape = "box"
pos = [0.0,1.0,0.0]
size = [1.0,1.0,0.1]
material_class = "copper_gold"
mesh_patterns = ["panel"]
[[joints]]
id = "move"
kind = "slide"
part_ids = ["panel"]
pivot = [0.25,0.0,0.0]
axis = [1.0,0.0,0.0]
range = [0.0,2.0]
[[sequences]]
id = "open"
duration_s = 1.0
[[sequences.steps]]
joint = "move"
start_s = 0.0
duration_s = 1.0
easing = "linear"
"#,
    )
    .unwrap();
    success(
        &dir,
        &["animate", "test.bp.toml", "in.glb", "--out", "anim.glb"],
    );
    let original = fs::read(dir.join("anim.glb")).unwrap();
    let (rest, bin) = unpack(&original);
    let call = |args: &[&str]| success(&dir, &[&["sample", "anim.glb"][..], args].concat());
    let list: Value = serde_json::from_slice(&call(&["--list"])).unwrap();
    assert_eq!(list[0]["name"], "seq_open");
    assert_eq!(list[0]["duration_s"], 1.);
    assert_eq!(list[1]["name"], "joint_move");

    call(&[
        "--clip",
        "seq_open",
        "--frame",
        "11",
        "--fps",
        "24",
        "--count",
        "3",
        "--out",
        "batch/{frame}.glb",
    ]);
    let middle = call(&["--index", "0", "--time", "0.5", "--out", "-"]);
    assert_eq!(middle, fs::read(dir.join("batch/000012.glb")).unwrap());
    let (pose, pose_bin) = unpack(&middle);
    let unanimated = triangle();
    let (geometry, mesh_bin) = unpack(&unanimated);
    assert!(pose_bin.len() < bin.len());
    assert_eq!(pose_bin, mesh_bin);
    assert_eq!(pose["accessors"], geometry["accessors"]);
    assert_eq!(pose["bufferViews"], geometry["bufferViews"]);
    assert!(pose.get("animations").is_none());
    assert_eq!(pose["materials"], rest["materials"]);
    assert_eq!(pose["nodes"][0], rest["nodes"][0]);
    assert_eq!(pose["nodes"][1]["children"], json!([0]));
    assert!((pose["nodes"][1]["translation"][0].as_f64().unwrap() - 1.25).abs() < 1e-5);
    for f in [11, 13] {
        let path = dir.join(format!("batch/{f:06}.glb"));
        assert_ne!(middle, fs::read(path).unwrap());
    }
    for args in [
        &["--time", "0", "--out", "-"][..], // ambiguous
        &["--clip", "missing", "--time", "0", "--out", "-"],
        &["--index", "0", "--frame", "0", "--fps", "0", "--out", "-"],
        &["--index", "0", "--frame", "0", "--count", "2", "--out", "-"],
        &["--index", "0", "--time", "0", "--out", "anim.glb"],
    ] {
        let result = run(&dir, &[&["sample", "anim.glb"][..], args].concat());
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
    }
    assert_eq!(original, fs::read(dir.join("anim.glb")).unwrap());

    // Never guess about extension-owned references into the buffer.
    let mut edited = rest.clone();
    edited["extensionsUsed"] = json!(["TEST_custom_layout"]);
    edited["extensions"] = json!({"TEST_custom_layout":{"accessor":2}});
    fs::write(dir.join("anim.glb"), pack(&edited, bin)).unwrap();
    let result = call(&["--index", "0", "--frame", "0", "--out", "-"]);
    let (static_doc, static_bin) = unpack(&result);
    assert_eq!(static_bin, bin);
    assert_eq!(static_doc["extensions"], edited["extensions"]);
    assert!(static_doc.get("animations").is_none());

    // A malformed target should give a diagnostic instead of a frozen pose.
    edited["animations"][0]["channels"][0]["target"]["node"] = json!(999);
    fs::write(dir.join("anim.glb"), pack(&edited, bin)).unwrap();
    let result = run(
        &dir,
        &[
            "sample", "anim.glb", "--index", "0", "--time", "0", "--out", "-",
        ],
    );
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    // The joint selects a leaf inside a translated child instance. Preserve its
    // world origin in both exports, with and without a static sibling.
    for sibling in [false, true] {
        let mut nested = geometry.clone();
        nested["nodes"][0]["translation"] = json!([0.125, 0.0, 0.0]);
        nested["nodes"].as_array_mut().unwrap().push(json!({
            "name":"sub_chair", "translation":[0.5, 0.25, -0.75], "children":[0]
        }));
        nested["scenes"][0]["nodes"] = json!([1]);
        if sibling {
            nested["nodes"][1]["children"] = json!([0, 2]);
            nested["nodes"]
                .as_array_mut()
                .unwrap()
                .push(json!({"name":"fixed","mesh":0}));
        }
        fs::write(dir.join("sub.glb"), pack(&nested, mesh_bin)).unwrap();
        for mode in ["animate", "pose"] {
            let mut args = vec![mode, "test.bp.toml", "sub.glb", "--out", "nested.glb"];
            if mode == "pose" {
                args.extend(["--mode", "open"]);
            }
            success(&dir, &args);
            let (d, _) = unpack(&fs::read(dir.join("nested.glb")).unwrap());
            let pi = if sibling { 3 } else { 2 };
            assert_eq!(d["nodes"][pi]["children"], json!([0]));
            assert_eq!(d["nodes"][0]["translation"], json!([0.375, 0.25, -0.75]));
            assert_eq!(
                d["nodes"][pi]["translation"][0],
                if mode == "pose" { 2.25 } else { 0.25 }
            );
            if sibling {
                assert_eq!(d["nodes"][1]["children"], json!([2]));
            } else {
                assert!(d["nodes"][1].get("children").is_none());
            }
        }
    }
    let mut affine = geometry.clone();
    affine["nodes"].as_array_mut().unwrap().push(json!({
        "children":[0],"scale":[2.0,1.0,1.0],"rotation":[0.0,0.0,1.0,0.0]
    }));
    affine["scenes"][0]["nodes"] = json!([1]);
    affine["nodes"][0]["matrix"] = json!([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 2, 3, 1]);
    fs::write(dir.join("sub.glb"), pack(&affine, mesh_bin)).unwrap();
    success(
        &dir,
        &["animate", "test.bp.toml", "sub.glb", "--out", "nested.glb"],
    );
    let (d, _) = unpack(&fs::read(dir.join("nested.glb")).unwrap());
    assert_eq!(d["nodes"][0], affine["nodes"][0]);
    assert_eq!(d["nodes"][2], affine["nodes"][1]);
    assert_eq!(d["nodes"][3]["translation"][0], -0.25);
    assert_eq!(d["nodes"][4]["children"], json!([3]));
    fs::remove_dir_all(dir).unwrap();
}
