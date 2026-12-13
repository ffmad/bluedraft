use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

const SPEC: &str = r#"[meta]
name="sample"
[envelope]
width=20
height=20
depth=10
[vars]
W=20
[[parts]]
id="body"
pos=[0,10,0]
size=["W",20,10]
material_class="anodized_metal"
"#;
const LIB: &str = "def panel(w,d,h) = (box(w,d,h) | bevel(vertical,1,segs=3))";
const RECIPE: &str = r#"units("mm")
_width = 1 # @bluedraft W
body = panel(_width,10,20) | move(0,0,10) | mat("metal",roughness=0.4,metallic=0.8)
"#;

struct Case(PathBuf);
impl Case {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bd-inputs-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let d = Self(dir);
        d.write("sample.bp.toml", SPEC);
        d
    }
    fn write(&self, name: &str, text: &str) {
        fs::write(self.0.join(name), text).unwrap();
    }
    fn run(&self, flags: &[&str]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_bluedraft"));
        cmd.current_dir(&self.0)
            .args(["build", "sample.bp.toml", "--json"])
            .args(flags);
        if self.0.join("sculta").exists() {
            cmd.env("PATH", &self.0);
        }
        cmd.output().unwrap()
    }
    fn report(&self, flags: &[&str], exit: i32) -> Value {
        let out = self.run(flags);
        assert_eq!(out.status.code(), Some(exit), "{out:?}");
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn library(&self) {
        self.write(
            "sample.bp.toml",
            &format!("{SPEC}\n[build]\ngeometry_libraries=['common.sculta']\n"),
        );
        self.write("common.sculta", LIB);
        self.write("sample.sculta", RECIPE);
    }
}
impl Drop for Case {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn reports_multiple_issues_without_tools_or_build_outputs() {
    let d = Case::new();
    d.write(
        "sample.bp.toml",
        &format!("{SPEC}\n[build]\ngeometry_script='local.rs'\n"),
    );
    d.write(
        "sample.sculta",
        r#"units("mm")
_w=1 # @bluedraft Missing
body=unknownShape(_w) | bevel(vertical,1)
other=load("lost.glb")
# ignore fake() and quoted labels
_label="quoted() # @bluedraft nope"
"#,
    );
    d.write("make_custom_decals.py", "");
    d.write("sculta", "");
    let before = fs::read_dir(&d.0).unwrap().count();
    let report = d.report(&["--preflight", "--native-only"], 3);
    assert_eq!(report["passed"], false);
    let issues = report["diagnostics"].as_array().unwrap();
    for (code, line) in [
        ("unbound_parameter", 2),
        ("unsupported_operation", 3),
        ("missing_geometry", 4),
    ] {
        assert!(
            issues
                .iter()
                .any(|v| v["code"] == code && v["line"] == line),
            "{issues:?}"
        );
    }
    assert_eq!(
        issues
            .iter()
            .filter(|v| v["code"] == "unsupported_operation")
            .count(),
        2
    );
    assert!(issues
        .iter()
        .any(|v| v["code"] == "external_script" && v["severity"] == "error"));
    assert!(issues
        .iter()
        .any(|v| v["code"] == "no_direct_binding" && v["severity"] == "warning"));
    assert_eq!(before, fs::read_dir(&d.0).unwrap().count());
}

#[test]
fn native_policy_blocks_hooks_before_writes_and_respects_skip_bake() {
    let d = Case::new();
    d.library();
    d.write("sculta", "");
    d.write("bake_config.json", "{}");
    d.write(
        "sample.bp.toml",
        &format!(
            "{SPEC}\n[build]\ngeometry_libraries=['common.sculta']\nbaker_script='custom.py'\n"
        ),
    );
    d.write("custom.py", "");
    d.write("post_bake.py", "");
    let hooks = d.report(&["--preflight"], 0);
    assert_eq!(
        hooks["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v["code"] == "external_script")
            .count(),
        2
    );
    d.report(&["--native-only", "--preflight"], 3);
    d.report(&["--native-only", "--preflight", "--skip-bake"], 0);
    d.write("make_decals.py", "");
    let out = d.run(&["--native-only", "--skip-bake"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("external_script"));
    assert!(!d.0.join("blueprint.json").exists());
    assert!(!d.0.join(".bluedraft_cache.json").exists());
}

#[test]
fn active_branches_only_and_no_fallback_for_missing_explicit_inputs() {
    let d = Case::new();
    d.write("sculta", "");
    d.write("sample.sculta", "body=box(20,10,20)");
    d.write("sample.bp.toml",&format!("{SPEC}\n[[parts]]\nid='sub'\npos=[0,0,0]\nsize=[1,1,1]\ndetail_level='expanded'\nsub_blueprint='missing.bp.toml'\n"));
    let bad = d.report(&["--preflight"], 3);
    assert!(bad.to_string().contains("missing_blueprint"));
    d.report(&["--preflight", "--max-depth", "0", "--native-only"], 0);
    d.write(
        "sample.bp.toml",
        &format!("{SPEC}\n[build]\nroot_sculta='missing.sculta'\n"),
    );
    assert!(d
        .report(&["--preflight"], 3)
        .to_string()
        .contains("missing_geometry"));
    d.write("sample.bp.toml",&format!("{SPEC}\n[[parts]]\nid='part'\npos=[0,0,0]\nsize=[1,1,1]\ndetail_level='expanded'\nsub_glb='bad.glb'\n"));
    d.write("bad.glb", "glTF");
    assert!(d
        .report(&["--preflight"], 3)
        .to_string()
        .contains("invalid_geometry"));
    d.write("sample.bp.toml", "[meta\n");
    assert!(d
        .report(&["--preflight"], 3)
        .to_string()
        .contains("invalid_blueprint"));
}

#[test]
fn libraries_and_cold_dry_run_are_read_only() {
    let d = Case::new();
    d.library();
    d.write("sculta", "");
    let report = d.report(&["--native-only", "--preflight"], 0);
    assert_eq!(report["geometry"][0]["bindings"][0], "W");
    assert_eq!(report["geometry"][0]["libraries"][0], "common.sculta");
    assert_eq!(report["diagnostics"], serde_json::json!([]));
    assert_eq!(
        d.report(&["--native-only", "--dry-run"], 0)["rebuilt_stages"],
        0
    );
    assert_eq!(fs::read_dir(&d.0).unwrap().count(), 4);
    for invalid in [
        format!("{LIB}\n{LIB}"),
        "body=box(1,1,1)".into(),
        format!("{LIB}; other=box(1,1,1)"),
    ] {
        d.write("common.sculta", &invalid);
        assert!(d
            .report(&["--preflight"], 3)
            .to_string()
            .contains("invalid_recipe"));
    }
}

#[test]
#[ignore = "requires sculta on PATH"]
fn native_shared_function_round_trips_and_invalidates_cache() {
    use bluedraft_core::{mesh::load_glb_meshes, project::Project};
    let d = Case::new();
    d.library();
    let args = ["--native-only", "--strict"];
    d.report(&args, 0);
    let root = d.0.join("sample.bp.toml");
    let model = d.0.join("sample_raw.glb");
    let original = fs::read(&model).unwrap();
    assert_eq!(d.report(&args, 0)["rebuilt_stages"], 0);
    let project = Project::pack(&root, &[]).unwrap();
    let out = d.0.join("detail");
    assert_eq!(project.render(&out, true).unwrap()["geometry"], "passed");
    assert_eq!(fs::read(out.join("model.glb")).unwrap(), original);
    d.write("common.sculta", &LIB.replace("vertical,1", "vertical,2"));
    let changed = d.report(&args, 0);
    assert_eq!(changed["stages"][0]["status"], "cached");
    assert_eq!(changed["stages"][1]["status"], "rebuilt");
    assert_ne!(fs::read(&model).unwrap(), original);
    let spec = fs::read_to_string(&root).unwrap();
    d.write("sample.bp.toml", &spec.replace("W=20", "W=18"));
    d.report(&args, 0);
    let mesh = load_glb_meshes(&model, 1000.).unwrap();
    assert!((mesh[0].aabb.size().x - 18.).abs() < 0.001);
}

#[test]
#[ignore = "requires sculta on PATH"]
fn repeated_child_changes_both_instances_and_keeps_parent_cached() {
    use bluedraft_core::{mesh::load_glb_meshes, project::Project};
    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/shared-geometry/sample.bp.toml");
    let d = Case::new();
    let root = Project::pack(&src, &[])
        .unwrap()
        .unpack(&d.0.join("working"))
        .unwrap();
    let example = Case(root.parent().unwrap().to_owned());
    let args = ["--native-only", "--strict"];
    example.report(&args, 0);
    let child = fs::read_to_string(example.0.join("part.bp.toml")).unwrap();
    example.write("part.bp.toml", &child.replace("D = 8", "D = 6"));
    let r = example.report(&args, 0);
    assert_eq!(r["stages"][1]["stage"], "sculta:root");
    assert_eq!(r["stages"][1]["status"], "cached");
    let builds = r["stages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["stage"].as_str().unwrap().starts_with("sculta:") && s["status"] == "rebuilt")
        .count();
    assert_eq!(builds, 1);
    let meshes = load_glb_meshes(&example.0.join("sample_raw.glb"), 1000.).unwrap();
    assert_eq!(meshes.len(), 3);
    assert_eq!(
        meshes
            .iter()
            .filter(|m| (m.aabb.size().z - 6.).abs() < 0.001)
            .count(),
        2
    );
}

#[test]
#[ignore = "requires sculta on PATH"]
fn changes_to_imported_geometry_invalidate_the_recipe() {
    let d = Case::new();
    d.library();
    let args = ["--native-only", "--strict"];
    d.report(&args, 0);
    let first = fs::read(d.0.join("sample.glb")).unwrap();
    d.write("common.sculta", &LIB.replace("vertical,1", "vertical,2"));
    d.report(&args, 0);
    let second = fs::read(d.0.join("sample.glb")).unwrap();
    let input = d.0.join("supplied.glb");
    fs::write(&input, first).unwrap();
    d.write(
        "sample.sculta",
        r#"units("mm")
body = load("supplied.glb") | mat("metal",color=(0.21,0.22,0.26),roughness=0.4,metallic=0.8)"#,
    );
    d.report(&args, 0);
    assert_eq!(d.report(&args, 0)["rebuilt_stages"], 0);
    fs::write(input, second).unwrap();
    assert_eq!(d.report(&args, 0)["stages"][1]["status"], "rebuilt");
}

#[test]
fn invalid_dimensions_return_diagnostics_instead_of_panics() {
    let d = Case::new();
    d.write("sample.sculta", "body=box(1,1,1)");
    for invalid in ["W={min=12,max=5}", r#"W="clamp(1,2,0)""#] {
        d.write("sample.bp.toml", &SPEC.replace("W=20", invalid));
        assert!(d
            .report(&["--preflight"], 3)
            .to_string()
            .contains("solve_failed"));
    }
}
