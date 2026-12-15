use serde_json::Value;
use std::{fs, process::Command};

#[test]
fn native_shape_builds_from_blueprint_only_and_reopens_after_edit() {
    let dir = std::env::temp_dir().join(format!(
        "bd-form-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_bluedraft"))
            .current_dir(&dir)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{args:?} {out:?}");
        out.stdout
    };
    let spec = include_str!("../../../examples/forms/section.bp.toml");
    let input = dir.join("section.bp.toml");
    fs::write(&input, spec).unwrap();
    let pre: Value = serde_json::from_slice(&run(&[
        "build",
        "section.bp.toml",
        "--native-only",
        "--preflight",
        "--json",
    ]))
    .unwrap();
    assert_eq!(pre["geometry"][0]["kind"], "forms");
    assert!(pre["geometry"][0]["bindings"]
        .as_array()
        .unwrap()
        .contains(&Value::from("loft")));
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    let build = || {
        run(&[
            "build",
            "section.bp.toml",
            "--native-only",
            "--strict",
            "--json",
        ]);
        fs::read(dir.join("section_raw.glb")).unwrap()
    };
    let first = build();
    fs::write(&input, spec.replace("loft = 2", "loft = 4")).unwrap();
    let second = build();
    assert!(first != second);
    run(&[
        "project",
        "pack",
        "section.bp.toml",
        "--out",
        "section.bdproject",
    ]);
    run(&[
        "project",
        "preview",
        "section.bdproject",
        "--detail",
        "--out",
        "preview",
    ]);
    assert!(fs::read(dir.join("preview/model.glb")).unwrap() == second);
    fs::remove_dir_all(dir).unwrap();
}
