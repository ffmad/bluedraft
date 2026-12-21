use serde_json::Value;
use std::{fs, process::Command};
const PLATES: &str = r#"[meta]
name = "Two plates"
category = "prop"
units = "mm"
[[parts]]
id="base"
label="Base"
role="structure"
layer="frame"
pos=[0,3,0]
size=[30,6,24]
[[parts]]
id="cover"
label="Cover"
role="structure"
layer="frame"
pos=[0,8,0]
size=[20,4,12]
[[constraints]]
kind="grounded"
part="base"
[[constraints]]
kind="seat_face"
part="cover"
support="base"
normal=[0,1,0]
nominal_gap=0
min_gap=0
max_gap=0.1
min_contact_ratio=0.8
steps=8
"#;

#[test]
fn static_fit_predictions_are_visible_even_on_strict_failure() {
    let bin = env!("CARGO_BIN_EXE_bluedraft");
    for args in [
        vec!["schema", "--compact"],
        vec![
            "schema",
            "--fields",
            "constraint_fields.peg_socket,constraint_fields.seat_face",
        ],
    ] {
        let out = Command::new(bin).args(args).output().unwrap();
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(
            out.status.success() && text.contains("seat_face") && text.contains("peg_socket"),
            "{text}"
        );
    }
    let dir = std::env::temp_dir().join(format!("mate-cli-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    for invalid in [false, true] {
        let spec = if invalid {
            PLATES.replace("min_gap=0", "min_gap=0.02")
        } else {
            PLATES.to_owned()
        };
        fs::write(dir.join("plates.bp.toml"), spec).unwrap();
        let out = Command::new(bin)
            .current_dir(&dir)
            .args([
                "solve",
                "plates.bp.toml",
                "--recursive",
                "--strict",
                "--out-json",
                "bp.json",
                "--out-report",
                "report.json",
            ])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(if invalid { 3 } else { 0 }),
            "{out:?}"
        );
        let summary: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(
            fs::read_to_string(dir.join("report.json")).unwrap(),
            String::from_utf8(out.stdout).unwrap().trim_end()
        );
        let tree: Value = serde_json::from_slice(&fs::read(dir.join("bp.json")).unwrap()).unwrap();
        assert_eq!(summary["mates"], tree["mates"]);
        assert_eq!(summary["spec_hash"], tree["spec_hash"]);
        assert_eq!(tree["mates"][0]["id"], "seat_face:1");
        assert_eq!(tree["mates"][0]["authority"], "solver_prediction");
        assert_eq!(summary["all_passed"], !invalid);
        assert_eq!(tree["passed"], !invalid);
        if invalid {
            assert!(tree["mates"][0]["failure_codes"]
                .as_array()
                .unwrap()
                .contains(&Value::from("mate_gap_interpenetration")));
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn recursive_fit_identity_binds_child_limits_and_rejects_proxy_certification() {
    let dir = std::env::temp_dir().join(format!("mate-tree-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(
        dir.join("root.bp.toml"),
        r#"[meta]
name="Holder"
units="cm"
[[parts]]
id="box"
pos=[0,2.4,0]
size=[6.4,4.8,2.6]
detail_level="expanded"
sub_blueprint="plate.bp.toml"
"#,
    )
    .unwrap();
    let solve = |extra: &[&str], pass: bool| {
        let out = Command::new(env!("CARGO_BIN_EXE_bluedraft"))
            .current_dir(&dir)
            .args([
                "solve",
                "root.bp.toml",
                "--recursive",
                "--strict",
                "--out-json",
                "tree.json",
            ])
            .args(extra)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(if pass { 0 } else { 3 }), "{out:?}");
        let summary: Value = serde_json::from_slice(&out.stdout).unwrap();
        let tree: Value =
            serde_json::from_slice(&fs::read(dir.join("tree.json")).unwrap()).unwrap();
        assert_eq!(summary["all_passed"], pass);
        assert_eq!(tree["recursive_summary"]["all_passed"], pass);
        assert_eq!(summary["mates"], tree["mates"]);
        assert_eq!(summary["spec_hash"], tree["spec_hash"]);
        summary
    };
    let child = dir.join("plate.bp.toml");
    fs::write(&child, PLATES).unwrap();
    let a = solve(&[], true);
    assert_eq!(a["mates"][0]["id"], "box/seat_face:1");
    assert_eq!(a["mates"][0]["mate_units"], "mm");
    assert_eq!(a["mates"][0]["units"], "cm");
    assert_eq!(a["spec_hash"], solve(&[], true)["spec_hash"]);
    fs::write(&child, PLATES.replace("ratio=0.8", "ratio=0.81")).unwrap();
    let b = solve(&[], true);
    assert_ne!(a["spec_hash"], b["spec_hash"]);
    assert_eq!(b["mates"][0]["limits"]["min_contact_ratio"], 0.81);
    let proxy = solve(&["--max-depth", "0"], false);
    assert_eq!(proxy["mates"][0]["authority"], "unsupported_unknown");
    assert_eq!(
        proxy["mates"][0]["failure_codes"][0],
        "mate_depth_limited_proxy_unverified"
    );
    fs::remove_dir_all(dir).unwrap();
}
