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

#[test]
#[ignore = "requires sculta on PATH"]
fn failed_verification_preserves_compilation_but_never_certifies_the_failure() {
    let d = Case::new();
    d.library();
    let args = ["--native-only", "--strict", "--skip-dfm"];
    let path = d.0.join("sample.bp.toml");
    let good = fs::read_to_string(&path).unwrap();
    d.write(
        "sample.bp.toml",
        &format!("{good}\n[meta.budget]\nmax_tris=1\n"),
    );
    let failed = d.run(&args);
    assert!(!failed.status.success(), "{failed:?}");
    let cache: Value =
        serde_json::from_slice(&fs::read(d.0.join(".bluedraft_cache.json")).unwrap()).unwrap();
    assert!(cache["stages"]["sculta:root"].is_string());
    assert!(cache["stages"]["verify_geo"].is_string());
    assert!(cache["stages"]["verify_tex"].is_null());
    assert!(!d.run(&args).status.success());
    d.write("sample.bp.toml", &good);
    let fixed = d.report(&args, 0);
    assert_eq!(fixed["stages"][1]["status"], "cached");
    assert_eq!(
        d.report(&["--strict", "--native-only"], 0)["stages"][1]["status"],
        "cached"
    );
}

#[test]
fn pack_includes_selected_plate_channels_without_the_surrounding_folder() {
    use bluedraft_core::project::Project;
    let d = Case::new();
    d.library();
    fs::create_dir(d.0.join("plate")).unwrap();
    d.write("plate/albedo.webp", "surface");
    d.write("plate/private.txt", "excluded");
    d.write(
        "bake_config.json",
        r#"{"styles":{"paint":{"plate":{"dir":"plate"}}}}"#,
    );
    let package = Project::pack(&d.0.join("sample.bp.toml"), &[]).unwrap();
    assert!(package.files.iter().any(|f| f.path == "plate/albedo.webp"));
    assert!(!package.files.iter().any(|f| f.path == "plate/private.txt"));
}

#[test]
fn kit_refuses_replacement_and_excessive_tessellation() {
    let d = Case::new();
    let kit = d.0.join("kit.sculta");
    let run = |segments: &str| {
        Command::new(env!("CARGO_BIN_EXE_bluedraft"))
            .args(["kit", "--segments", segments, "--out"])
            .arg(&kit)
            .output()
            .unwrap()
            .status
            .success()
    };
    assert!(!run("33"));
    assert!(!kit.exists());
    assert!(run("6"));
    let source = fs::read(&kit).unwrap();
    assert!(!run("4"));
    assert_eq!(fs::read(&kit).unwrap(), source);
}

#[test]
#[ignore = "requires sculta on PATH"]
fn kit_round_trips_as_native_editable_geometry() {
    let d = Case::new();
    d.library();
    let kit = d.0.join("kit.sculta");
    assert!(Command::new(env!("CARGO_BIN_EXE_bluedraft"))
        .args(["kit", "--out"])
        .arg(&kit)
        .status()
        .unwrap()
        .success());
    d.write(
        "sample.bp.toml",
        &format!("{SPEC}\n[build]\ngeometry_libraries=['kit.sculta']\n"),
    );
    d.write(
        "sample.sculta",
        r#"units("mm")
_w = 1 # @bluedraft W
def metal(s) = bd_finish(s,"body","metal",(0.6,0.6,0.6),0.8,0.4)
body = metal(bd_frame(-_w/2+1,1,_w/2-1,19,3,1))
"#,
    );
    d.report(&["--preflight", "--native-only"], 0);
    let bp = d.0.join("sample.bp.toml");
    let p = bluedraft_core::project::Project::pack(&bp, &[]).unwrap();
    assert!(p.files.iter().any(|f| f.path == "kit.sculta"));
    let out = d.0.join("preview");
    let preview = p.render(&out, true).unwrap();
    assert!(out.join("model.glb").exists(), "{preview}");
}

#[test]
#[ignore = "requires sculta on PATH"]
fn native_geometry_cache_reuses_only_matching_intact_recipes() {
    let owner = Case::new();
    let shared = owner.0.join("meshes");
    let build = |d: &Case, force: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_bluedraft"));
        cmd.current_dir(&d.0)
            .env("BLUEDRAFT_GEOMETRY_CACHE", &shared)
            .args([
                "build",
                "sample.bp.toml",
                "--native-only",
                "--strict",
                "--json",
            ]);
        if force {
            cmd.arg("--force");
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        serde_json::from_slice::<Value>(&out.stdout).unwrap()["stages"][1].clone()
    };
    owner.library();
    assert_eq!(build(&owner, false)["status"], "rebuilt");
    let copy = Case::new();
    copy.library();
    assert_eq!(
        build(&copy, false)["detail"],
        "restored compiled native geometry"
    );
    assert_eq!(
        fs::read(owner.0.join("sample.glb")).unwrap(),
        fs::read(copy.0.join("sample.glb")).unwrap()
    );
    let entry = fs::read_dir(&shared)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    fs::write(entry, "damaged").unwrap();
    let fresh = Case::new();
    fresh.library();
    assert_eq!(build(&fresh, false)["status"], "rebuilt");
    assert_eq!(build(&fresh, true)["status"], "rebuilt");
    fresh.write("common.sculta", &LIB.replace("vertical,1", "vertical,2"));
    assert_eq!(build(&fresh, false)["status"], "rebuilt");
}

const LAYOUT: &str = r#"[meta]
name="Native layout"
[vars]
span=120
[layout]
resolution=512
palette={p="557394",k="rubber:393a3e"}
solids='''
pad p plate span,10,40 on=ground
rests k cy 5,3 on=pad.top fit=x,3,10
tab p box 10,6,8 on=pad.top avoid=x,2,rests
'''
"#;

#[test]
fn layout_preflight_is_read_only_and_explains_impossible_fit() {
    let d = Case::new();
    d.write("sample.bp.toml", LAYOUT);
    d.write("sculta", "");
    let p = d.report(
        &["--skip-bake", "--preflight", "--native-only", "--strict"],
        0,
    );
    assert_eq!(p["geometry"][0]["kind"], "layout");
    assert_eq!(p["geometry"][0]["bindings"], serde_json::json!(["span"]));
    assert_eq!(fs::read_dir(&d.0).unwrap().count(), 2);
    d.write(
        "sample.bp.toml",
        &LAYOUT.replace("avoid=x,2", "avoid=x,100"),
    );
    let r = d.report(
        &["--skip-bake", "--preflight", "--native-only", "--strict"],
        3,
    );
    assert!(r.to_string().contains("no feasible clearance"), "{r}");
    assert!(!d.0.join("sample.glb").exists());
}

#[test]
#[ignore = "requires sculta and bluedraft-baker on PATH"]
fn layout_pack_detail_and_incremental_bake_follow_the_blueprint() {
    let d = Case::new();
    d.write("sample.bp.toml", LAYOUT);
    d.write(
        "sample.sculta",
        "unused recipe should not enter the archive",
    );
    let flags = ["--native-only", "--strict", "--skip-dfm"];
    d.report(&flags, 0);
    assert!(!d.0.join("bake_config.json").exists());
    let model = d.0.join("sample_baked.glb");
    let first = fs::read(&model).unwrap();
    let warm = d.report(&flags, 0);
    assert!(warm["stages"]
        .as_array()
        .unwrap()
        .iter()
        .any(|s| s["stage"] == "bake" && s["status"] == "cached"));
    d.write(
        "sample.bp.toml",
        &LAYOUT.replace("resolution=512", "resolution=768"),
    );
    let rebuilt = d.report(&flags, 0);
    assert_ne!(first, fs::read(&model).unwrap());
    assert_eq!(rebuilt["stages"][1]["status"], "cached");
    let p = bluedraft_core::project::Project::pack(&d.0.join("sample.bp.toml"), &[]).unwrap();
    assert_eq!(p.files.len(), 1);
    let preview = d.0.join("detail");
    p.render(&preview, true).unwrap();
    assert!(preview.join("model.glb").exists());
}
