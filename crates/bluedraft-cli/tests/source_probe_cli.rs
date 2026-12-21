use serde_json::{json, Value};
use std::{fs, process::Command};

#[test]
fn static_registered_pair_requires_known_units_and_reports_only_visible_displacement() {
    let dir = std::env::temp_dir().join(format!("probe-cli-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let mesh = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n";
    fs::write(dir.join("a.obj"), mesh).unwrap();
    let run = |opts: Value| {
        fs::write(dir.join("params.json"), opts.to_string()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_bluedraft"))
            .current_dir(&dir)
            .args(["source-probe", "a.obj", "a.obj", "--options", "params.json"])
            .output()
            .unwrap()
    };
    let mut opts = json!({"views":["front"],"scale_mode":"metric","resolution":32});
    assert!(!run(opts.clone()).status.success());
    opts["input_units"] = json!("cm");
    let out = run(opts.clone());
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let r: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(r["schema"], "bluedraft.source-probe.v1");
    assert!(r["translation"][2].is_null() && r["thickness_delta"][2].is_null());
    assert_eq!(r["units"], "mm");
    assert_eq!(
        r["source_binding"]["reference_sha256"],
        bluedraft_core::digest::sha256_hex(mesh.as_bytes())
    );
    opts["views"] = json!(["top", "top"]);
    assert!(!run(opts).status.success());
    fs::write(dir.join("a.obj"), mesh.replace("f 1 3 2", "f 1 3 2 # 9000")).unwrap();
    assert!(!run(json!({"views":["front"],"scale_mode":"relative"}))
        .status
        .success());
    fs::remove_dir_all(dir).unwrap();
}
