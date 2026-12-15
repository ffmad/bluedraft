//! Public CLI boundary on a tiny animated assembly with a buried face.
use serde_json::{json, Value};
use std::{fs, process::Command};

fn asset(split: bool, alpha: &str) -> Vec<u8> {
    let pos = [
        0., 0., 0., 4., 0., 0., 0., 4., 0., 0., 0., 4., 0.5, 0.5, 0.5, 0.6, 0.5, 0.5, 0.5, 0.6, 0.5,
    ];
    let mut bin: Vec<u8> = pos.into_iter().flat_map(f32::to_le_bytes).collect();
    bin.extend([0u8, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3, 4, 5, 6, 0]);
    bin.extend(
        [0., 1., 0., 0., 0., 0., 1., 0.]
            .into_iter()
            .flat_map(f32::to_le_bytes),
    );
    let mut root = json!({
       "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
       "nodes":[{"name":"pivot","children":[1],"extras":{"source":"author"}},{"mesh":0}],
       "materials":[{"name":"finish","alphaMode":alpha}],
       "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],
       "buffers":[{"byteLength":132}],
       "bufferViews":[
          {"buffer":0,"byteLength":84},{"buffer":0,"byteOffset":84,"byteLength":15},
          {"buffer":0,"byteOffset":100,"byteLength":8},{"buffer":0,"byteOffset":108,"byteLength":24}],
       "accessors":[
          {"bufferView":0,"componentType":5126,"type":"VEC3","count":7,"min":[0,0,0],"max":[4,4,4]},
          {"bufferView":1,"componentType":5121,"type":"SCALAR","count":15,"min":[0],"max":[6]},
          {"bufferView":2,"componentType":5126,"type":"SCALAR","count":2,"min":[0],"max":[1]},
          {"bufferView":3,"componentType":5126,"type":"VEC3","count":2}],
       "animations":[{"name":"lift","channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}],"samplers":[{"input":2,"output":3}]}]
    });
    if split {
        // The inner triangle can move independently. It must survive.
        root["nodes"][0]["children"] = json!([1, 2]);
        root["nodes"]
            .as_array_mut()
            .unwrap()
            .push(json!({"mesh":1}));
        root["meshes"]
            .as_array_mut()
            .unwrap()
            .push(json!({"primitives":[{"attributes":{"POSITION":4},"indices":5,"material":0}]}));
        root["bufferViews"][0]["byteLength"] = json!(48);
        root["bufferViews"][1]["byteLength"] = json!(12);
        root["bufferViews"]
            .as_array_mut()
            .unwrap()
            .push(json!({"buffer":0,"byteOffset":48,"byteLength":36}));
        root["bufferViews"]
            .as_array_mut()
            .unwrap()
            .push(json!({"buffer":0,"byteOffset":96,"byteLength":3}));
        root["accessors"][0]["count"] = json!(4);
        root["accessors"][1]["count"] = json!(12);
        root["accessors"][1]["max"] = json!([3]);
        root["accessors"].as_array_mut().unwrap().push(json!({"bufferView":4,"componentType":5126,"type":"VEC3","count":3,"min":[0.5,0.5,0.5],"max":[0.6,0.6,0.5]}));
        root["accessors"]
            .as_array_mut()
            .unwrap()
            .push(json!({"bufferView":5,"componentType":5121,"type":"SCALAR","count":3}));
        bin[96..99].copy_from_slice(&[0, 1, 2]);
    }
    let mut doc = serde_json::to_vec(&root).unwrap();
    while !doc.len().is_multiple_of(4) {
        doc.push(b' ')
    }
    let mut bytes = b"glTF".to_vec();
    for n in [2, (doc.len() + 28 + bin.len()) as u32, doc.len() as u32] {
        bytes.extend(n.to_le_bytes());
    }
    bytes.extend(b"JSON");
    bytes.extend(doc);
    bytes.extend((bin.len() as u32).to_le_bytes());
    bytes.extend(b"BIN\0");
    bytes.extend(bin);
    bytes
}

fn unpack(data: &[u8]) -> (Value, &[u8]) {
    let n = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    (
        serde_json::from_slice(&data[20..20 + n]).unwrap(),
        &data[28 + n..],
    )
}

#[test]
fn no_cross_node_culling_or_transparency() {
    use bluedraft_core::reduce::{reduce, Options};
    let opts = Options {
        cull_buried: true,
        tolerance: 0.,
    };
    let (out, r) = reduce(&asset(true, "OPAQUE"), opts).unwrap();
    assert_eq!(r.triangles_after, 5);
    assert_eq!(unpack(&out).0["meshes"].as_array().unwrap().len(), 2);
    assert!(reduce(&asset(false, "BLEND"), opts).is_err());
    assert!(reduce(&asset(false, "OPAQUE"), Options::default()).is_err());
}

#[test]
fn repacks_animation_bytes_and_protects_source_and_existing_outputs() {
    let dst = std::env::temp_dir().join(format!("bd-reduction-{}", std::process::id()));
    fs::create_dir(&dst).unwrap();
    let input = asset(false, "OPAQUE");
    fs::write(dst.join("in.glb"), &input).unwrap();
    let run = |out: &str| {
        Command::new(env!("CARGO_BIN_EXE_bluedraft"))
            .current_dir(&dst)
            .args(["reduce", "in.glb", "--cull-buried", "--out", out])
            .output()
            .unwrap()
    };
    let res = run("out.glb");
    assert!(
        res.status.success(),
        "{}",
        String::from_utf8_lossy(&res.stderr)
    );
    let report: Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(report["clips"], 1);
    assert_eq!(report["triangles_after"], 4);
    assert_eq!(report["vertices_after"], 4);
    let output = fs::read(dst.join("out.glb")).unwrap();
    let (before, a) = unpack(&input);
    let (after, b) = unpack(&output);
    for k in ["meshes", "materials", "nodes", "animations"] {
        assert_eq!(before[k], after[k]);
    }
    assert_eq!(after["accessors"][1]["max"], json!([3]));
    assert_eq!(after["bufferViews"][2]["byteOffset"], 60);
    assert_eq!(&a[100..], &b[60..]);
    assert!(!run("in.glb").status.success());
    assert!(!run("out.glb").status.success());
    assert!(run("again.glb").status.success());
    assert_eq!(fs::read(dst.join("in.glb")).unwrap(), input);
    assert_eq!(fs::read(dst.join("again.glb")).unwrap(), output);
    assert_eq!(fs::read(dst.join("out.glb")).unwrap(), output);
    fs::remove_dir_all(dst).unwrap();
}

#[test]
fn camera_sampling_keeps_the_clip_and_refuses_unsupported_poses() {
    use bluedraft_core::{
        reduce::{camera_lod, shot_lod, Probe},
        sample::AnimatedGlb,
    };
    let bytes = asset(false, "OPAQUE");
    let eye = [9., 8., 10.];
    let a = Probe {
        eye,
        radius: 0.01,
        pose: Some(("lift".into(), 0.2)),
    };
    let b = Probe {
        eye: [-10., -9., -11.],
        radius: 0.01,
        pose: Some(("lift".into(), 0.8)),
    };
    let (out, r) = shot_lod(&bytes, &[a.clone(), b], 1).unwrap();
    assert_eq!(r.clips, 1);
    assert_eq!(
        r.drawn_triangles, 4,
        "required geometry can exceed the target"
    );
    assert_eq!(unpack(&out).0["animations"], unpack(&bytes).0["animations"]);
    assert!(shot_lod(&bytes, &[], 3).is_err());
    assert!(shot_lod(
        &bytes,
        &[Probe {
            pose: Some(("lift".into(), 2.)),
            ..a
        }],
        3
    )
    .is_err());
    assert!(camera_lod(&bytes, eye, 0., 3).is_err());
    let frozen = AnimatedGlb::parse(&bytes).unwrap().rest_pose().unwrap();
    let (static_out, r) = camera_lod(&frozen, eye, 0., 2).unwrap();
    assert_eq!(r.drawn_triangles, 2);
    assert_eq!(r.clips, 0);
    assert!(unpack(&static_out).0.get("animations").is_none());
    assert!(camera_lod(&frozen, eye, -1., 2).is_err());
    assert!(camera_lod(&frozen, eye, 0., 0).is_err());
}

#[test]
fn visibility_counts_each_draw_of_a_shared_mesh() {
    use bluedraft_core::{reduce::camera_lod, sample::AnimatedGlb};
    let input = asset(false, "OPAQUE");
    let (mut root, bin) = unpack(&input);
    root["nodes"][0]["children"] = json!([1, 2]);
    root["nodes"]
        .as_array_mut()
        .unwrap()
        .push(json!({"mesh":0,"translation":[8,0,0]}));
    let mut doc = serde_json::to_vec(&root).unwrap();
    while !doc.len().is_multiple_of(4) {
        doc.push(b' ')
    }
    let mut bytes = input[..20].to_vec();
    bytes[8..12].copy_from_slice(&((doc.len() + 28 + bin.len()) as u32).to_le_bytes());
    bytes[12..16].copy_from_slice(&(doc.len() as u32).to_le_bytes());
    bytes.extend(doc);
    bytes.extend_from_slice(&input[input.len() - bin.len() - 8..]);
    let frozen = AnimatedGlb::parse(&bytes).unwrap().rest_pose().unwrap();
    let (_, r) = camera_lod(&frozen, [15., 15., 20.], 0., 5).unwrap();
    assert_eq!(r.drawn_triangles, 2 * r.triangles_after);
    assert_eq!(r.drawn_triangles, 4);
}

#[test]
fn view_independent_budget_refuses_masks_and_impossible_outputs() {
    use bluedraft_core::reduce::{adaptive, Adaptive, Options, Retopology};
    let bytes = asset(false, "OPAQUE");
    let p = Adaptive {
        retopology: Some(Retopology::new(4)),
        samples: 16,
        resolution: 128,
        ..Default::default()
    };
    assert!(adaptive(&bytes, Options::default(), &p).is_err());
    let dir = std::env::temp_dir().join(format!("bd-topology-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("in.glb"), &bytes).unwrap();
    let run = |n: &str| {
        Command::new(env!("CARGO_BIN_EXE_bluedraft"))
            .current_dir(&dir)
            .args([
                "reduce",
                "in.glb",
                "--triangles",
                n,
                "--cull-buried",
                "--out",
                "out.glb",
            ])
            .output()
            .unwrap()
    };
    let failed = run("3");
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("could only reach 4"));
    assert!(!dir.join("out.glb").exists());
    let result = run("4");
    assert!(result.status.success());
    let stats: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(stats["drawn_triangles"], 4);
    assert_eq!(stats["clips"], 1);
    assert_eq!(fs::read(dir.join("in.glb")).unwrap(), bytes);
    fs::remove_dir_all(dir).unwrap();
}
