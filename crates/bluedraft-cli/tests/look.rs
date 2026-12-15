//! Portable source revision → real animated assembly → Jolteon preview copy.
use bluedraft_core::project::{sha256_hex, Project, LOOK_FILE};
use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};

const SPEC: &str = r#"[meta]
name = "Bowl"
units = "m"
[envelope]
width = 1
height = 1
depth = 1
[[parts]]
id = "porcelain"
pos = [0,0.5,0]
size = [1,1,1]
mesh_patterns = ["porcelain"]
[[joints]]
id = "lift"
kind = "slide"
part_ids = ["porcelain"]
pivot = [0,0,0]
axis = [0,1,0]
range = [0,1]
"#;
const LOOK: &str = r#"{"version":1,"enabled":true,"gains":{"glaze":0.17,"vapor":1}}"#;
const OFF: &str = r#"{"version":1,"enabled":false,"gains":{}}"#;

#[test]
fn look_is_optional_validated_portable_and_revisioned() {
    let dir = std::env::temp_dir().join(format!("bd-look-project-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let spec = dir.join("bowl.bp.toml");
    fs::write(&spec, SPEC).unwrap();
    let legacy = Project::pack(&spec, &[]).unwrap();
    assert!(legacy.inspect().get("look").is_none());
    let added = legacy.edit(LOOK_FILE, LOOK).unwrap();
    fs::write(dir.join(LOOK_FILE), LOOK).unwrap();
    let packed = Project::pack(&spec, &[])
        .unwrap()
        .with_min_engine(Some("0.10.1".into()))
        .unwrap();
    assert_eq!(packed.revision, added.revision);
    assert_ne!(packed.revision, legacy.revision);
    assert_eq!(packed.files.len(), 2);
    assert_eq!(
        packed.edit(LOOK_FILE, LOOK).unwrap().revision,
        packed.revision
    );
    let package = dir.join("source.bdproject");
    packed.save(&package).unwrap();
    let reopened = Project::read(&package).unwrap();
    assert_eq!(
        reopened.inspect()["look"],
        json!({"version":1,"enabled":true,"gains":{"glaze":0.17,"vapor":1.0}})
    );
    let original = reopened.unpack(&dir.join("original")).unwrap();
    assert_eq!(
        fs::read_to_string(original.with_file_name(LOOK_FILE)).unwrap(),
        LOOK
    );
    let edited = reopened.edit(LOOK_FILE, OFF).unwrap();
    assert_eq!(edited.min_engine, packed.min_engine);
    assert_ne!(edited.revision, packed.revision);
    let changed = edited
        .edit("bowl.bp.toml", &SPEC.replace("Bowl", "Cup"))
        .unwrap();
    assert_eq!(changed.inspect()["look"]["enabled"], false);
    let root = changed.unpack(&dir.join("extracted")).unwrap();
    assert_eq!(
        fs::read_to_string(root.with_file_name(LOOK_FILE)).unwrap(),
        OFF
    );
    assert_eq!(Project::read(&package).unwrap().revision, packed.revision);
    assert!(edited.edit("nested/look.bdlook.json", LOOK).is_err());
    assert!(edited.edit(LOOK_FILE, "{}").is_err());
    fs::write(dir.join(LOOK_FILE), "{}").unwrap();
    assert!(Project::pack(&spec, &[]).is_err());

    // A different author can sign malformed settings with valid checksums.
    let mut invalid = reopened;
    let entry = invalid
        .files
        .iter_mut()
        .find(|f| f.path == LOOK_FILE)
        .unwrap();
    entry.data = "e30=".into(); // {}
    entry.sha256 = sha256_hex(b"{}");
    let mut index = format!("bluedraft.project/1\n{}\n", invalid.root);
    for entry in &invalid.files {
        index.push_str(&format!("{}\t{}\n", entry.path, entry.sha256));
    }
    invalid.revision = sha256_hex(index.as_bytes());
    let bad = dir.join("bad.bdproject");
    fs::write(&bad, serde_json::to_vec(&invalid).unwrap()).unwrap();
    assert!(Project::read(&bad)
        .unwrap_err()
        .to_string()
        .contains(LOOK_FILE));
    #[cfg(unix)]
    {
        fs::remove_file(dir.join(LOOK_FILE)).unwrap();
        std::os::unix::fs::symlink(&spec, dir.join(LOOK_FILE)).unwrap();
        assert!(Project::pack(&spec, &[])
            .unwrap_err()
            .to_string()
            .contains("symlink"));
    }
    fs::remove_dir_all(dir).unwrap();
}

fn unpack(data: &[u8]) -> (Value, &[u8]) {
    let n = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
    (
        serde_json::from_slice(&data[20..20 + n]).unwrap(),
        &data[20 + n..],
    )
}

fn cli(dir: &Path, args: &[&str], ok: bool) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_bluedraft"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(
        out.status.success(),
        ok,
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    if ok {
        serde_json::from_slice(&out.stdout).unwrap()
    } else {
        Value::Null
    }
}

#[test]
fn apply_look_changes_only_selected_factors_on_a_fresh_copy() {
    let dir = std::env::temp_dir().join(format!("bd-look-cli-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("bowl.bp.toml"), SPEC).unwrap();
    fs::write(dir.join(LOOK_FILE), LOOK).unwrap();
    cli(
        &dir,
        &[
            "project",
            "pack",
            "bowl.bp.toml",
            "--out",
            "model.bdproject",
        ],
        true,
    );
    cli(
        &dir,
        &["project", "preview", "model.bdproject", "--out", "preview"],
        true,
    );
    cli(
        &dir,
        &[
            "animate",
            "bowl.bp.toml",
            "preview/model.glb",
            "--out",
            "input.glb",
        ],
        true,
    );
    let input = fs::read(dir.join("input.glb")).unwrap();
    let apply = |out: &str, ok| {
        cli(
            &dir,
            &[
                "apply-look",
                "input.glb",
                "--look",
                LOOK_FILE,
                "--out",
                out,
                "--json",
            ],
            ok,
        )
    };
    let report = apply("preview.glb", true);
    assert_eq!(report["applied"][0]["gain"], 0.17);
    assert_eq!(report["applied"][0]["effect"], "glaze");
    assert!(report["unsupported"]
        .as_array()
        .unwrap()
        .contains(&json!("vapor")));
    let derivative = fs::read(dir.join("preview.glb")).unwrap();
    let (mut expected, original_bin) = unpack(&input);
    let (actual, derivative_bin) = unpack(&derivative);
    assert_eq!(original_bin, derivative_bin);
    assert_eq!(expected["animations"][0]["name"], "joint_lift");
    for field in ["baseColorFactor", "roughnessFactor"] {
        let updated = &actual["materials"][0]["pbrMetallicRoughness"][field];
        let original = &mut expected["materials"][0]["pbrMetallicRoughness"][field];
        assert_ne!(original, updated);
        *original = updated.clone();
    }
    assert_eq!(expected, actual);
    apply("input.glb", false);
    apply("preview.glb", false);
    fs::write(dir.join(LOOK_FILE), OFF).unwrap();
    assert_eq!(apply("off.glb", true)["enabled"], false);
    fs::write(dir.join(LOOK_FILE), LOOK.replace("0.17", "0")).unwrap();
    assert_eq!(apply("zero.glb", true)["applied"], json!([]));
    for file in ["input.glb", "off.glb", "zero.glb"] {
        assert_eq!(input, fs::read(dir.join(file)).unwrap());
    }
    fs::write(dir.join(LOOK_FILE), LOOK.replace("0.17", "1.17")).unwrap();
    apply("bad.glb", false);
    assert!(!dir.join("bad.glb").exists());
    fs::remove_dir_all(dir).unwrap();
}
