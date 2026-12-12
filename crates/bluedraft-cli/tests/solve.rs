use std::fs;
use std::path::Path;
use std::process::Command;

#[test]
fn recursive_svg_reports_the_same_mass_as_the_contract() {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/portable-room/loft.bp.toml");
    let dir = std::env::temp_dir().join(format!("bluedraft-recursive-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for depth in ["0", "1", "3"] {
        let svg = dir.join(format!("loft-{depth}.svg"));
        let output = Command::new(env!("CARGO_BIN_EXE_bluedraft"))
            .arg("solve")
            .arg(&root)
            .args(["--strict", "--recursive", "--max-depth", depth, "--out-svg"])
            .arg(&svg)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let mass = report["rolled_up_mass_g"].as_f64().unwrap();
        assert!(fs::read_to_string(svg)
            .unwrap()
            .contains(&format!("MASS: {mass:.1} g")));
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn recursive_out_json_preserves_merged_parts_and_out_report_writes_summary() {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/portable-room/loft.bp.toml");
    let dir = std::env::temp_dir().join(format!("bluedraft-rec-json-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let bp_json = dir.join("blueprint.json");
    let rec_json = dir.join("recursive_report.json");
    let output = Command::new(env!("CARGO_BIN_EXE_bluedraft"))
        .arg("solve")
        .arg(&root)
        .args(["--strict", "--recursive", "--out-json"])
        .arg(&bp_json)
        .arg("--out-report")
        .arg(&rec_json)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let bp: serde_json::Value = serde_json::from_str(&fs::read_to_string(&bp_json).unwrap()).unwrap();
    let parts = bp["parts"].as_array().expect("blueprint.json must retain full merged parts array");
    assert!(!parts.is_empty(), "recursive --out-json must not overwrite parts with empty summary");
    assert_eq!(bp["recursive_summary"]["all_passed"], serde_json::json!(true));
    let rec: serde_json::Value = serde_json::from_str(&fs::read_to_string(&rec_json).unwrap()).unwrap();
    assert_eq!(rec["all_passed"], serde_json::json!(true));
    fs::remove_dir_all(dir).unwrap();
}
