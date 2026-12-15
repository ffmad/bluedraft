use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

struct FitCase(PathBuf);
impl FitCase {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "bd-fitvars-test-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }
    fn run_json(&self, args: &[&str]) -> Value {
        let out = Command::new(env!("CARGO_BIN_EXE_bluedraft"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{args:?} failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
}
impl Drop for FitCase {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn camera_blueprint(h: f64, d: f64, lens_r: f64, prism_h: f64) -> String {
    format!(
        r#"[meta]
name = "fit_probe"
category = "product"
units = "mm"

[vars]
W = {{ expr = "120.0", provenance = "MEASURED" }}
H = {h:.4}
D = {d:.4}
lens_r = {lens_r:.4}
prism_h = {prism_h:.4}

[layout]
merge_layers = true
palette = {{ body = "metal:8d96a0", lens = "polymer:464e5a", prism = "metal:aeb6bf" }}
solids = """
:body
chassis body panel W,H,D x=0 y=H*0.5 z=0 r=6
prism_cap prism panel W*0.44,prism_h,D*0.72 x=-W*0.08 y=H+prism_h*0.5-1.5 z=0 r=3
:lens_barrel
barrel lens cz lens_r,D*0.55 x=W*0.14 y=H*0.48 z=D*0.5+D*0.22 segs=28 r=0
"""
"#
    )
}

#[test]
fn fit_vars_recovers_perturbed_multi_view_proportions_without_llm() {
    let c = FitCase::new();
    // 1. Build ground-truth target GLB
    fs::write(c.0.join("truth.bp.toml"), camera_blueprint(72.0, 34.0, 22.0, 18.0)).unwrap();
    c.run_json(&[
        "build",
        "truth.bp.toml",
        "--native-only",
        "--strict",
        "--skip-bake",
        "--skip-dfm",
        "--json",
    ]);
    assert!(c.0.join("truth_raw.glb").exists());

    // 2. Write a perturbed blueprint (~25% off on H, D, lens_r, prism_h)
    fs::write(
        c.0.join("perturbed.bp.toml"),
        camera_blueprint(54.0, 24.0, 16.0, 12.5),
    )
    .unwrap();

    // 3. Auto-fit without explicit --vars (must preserve MEASURED W=120 and tune H, D, lens_r, prism_h)
    let report = c.run_json(&[
        "fit-vars",
        "perturbed.bp.toml",
        "--ref",
        "front=truth_raw.glb",
        "--ref",
        "side=truth_raw.glb",
        "--budget",
        "12",
        "--max-delta",
        "0.50",
        "--out",
        "fit_out",
        "--commit",
    ]);

    let before_iou = report["before_mean_iou"].as_f64().unwrap();
    let after_iou = report["after_mean_iou"].as_f64().unwrap();
    let before_loss = report["before_loss"].as_f64().unwrap();
    let after_loss = report["after_loss"].as_f64().unwrap();
    let elapsed_ms = report["elapsed_ms"].as_u64().unwrap();

    eprintln!(
        "fit-vars: before_iou={before_iou:.4} -> after_iou={after_iou:.4}, loss {before_loss:.4} -> {after_loss:.4} in {elapsed_ms}ms ({} evals)",
        report["evaluations"]
    );

    assert_eq!(report["improved"], true, "{report}");
    assert_eq!(report["committed"], true, "{report}");
    assert!(
        !report["optimized_vars"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "W"),
        "MEASURED W must not be modified: {report}"
    );
    assert!(before_iou < 0.85, "expected perturbed baseline IoU < 0.85, got {before_iou}");
    assert!(
        after_iou >= 0.94,
        "expected fitted IoU >= 0.94, got {after_iou} ({report})"
    );
    assert!(
        after_loss < before_loss * 0.30,
        "expected >= 70% loss reduction: {before_loss} -> {after_loss}"
    );
    assert!(c.0.join("fit_out/before_front.png").exists());
    assert!(c.0.join("fit_out/after_front.png").exists());
    assert!(c.0.join("fit_out/before_right.png").exists());
    assert!(c.0.join("fit_out/after_right.png").exists());

    // 4. Verify the surgically committed spec still builds cleanly under strict rules
    c.run_json(&[
        "build",
        "perturbed.bp.toml",
        "--native-only",
        "--strict",
        "--skip-bake",
        "--skip-dfm",
        "--json",
    ]);
}

#[test]
fn verify_mech_and_fit_vars_balance_heal_tipping_hinged_stand() {
    let c = FitCase::new();
    let spec_txt = r#"[meta]
name = "folding_stand"
category = "product"
units = "mm"

[vars]
base_w = 120.0
base_d = { initial = 44.0, min = 36.0, max = 140.0, provenance = "INFERRED" }
base_h = { initial = 10.0, min = 6.0, max = 38.0, provenance = "INFERRED" }
lid_h = 135.0
lid_t = 12.0
hinge_z = "-base_d*0.5"
hinge_y = "base_h+1.5"

[layout]
merge_layers = true
palette = { body = "steel:8b95a5", screen = "steel:6b7688" }
solids = """
:base
foot body box base_w,base_h,base_d x=0 y=base_h*0.5 z=0 r=1.5
:lid
panel screen box base_w,lid_h,lid_t x=0 y=hinge_y+lid_h*0.5 z=hinge_z+lid_t*0.5 r=1.5
"""

[[joints]]
id = "lid_hinge"
kind = "hinge"
part_ids = ["lid"]
pivot = [0.0, "hinge_y", "hinge_z"]
axis = [1.0, 0.0, 0.0]
range = [-115.0, 0.0]
duration_s = 1.5
"#;
    fs::write(c.0.join("stand.bp.toml"), spec_txt).unwrap();
    let b0 = c.run_json(&[
        "build",
        "stand.bp.toml",
        "--native-only",
        "--strict",
        "--skip-bake",
        "--skip-dfm",
        "--json",
    ]);
    assert!(c.0.join("verify_mech.json").exists());
    let glb0 = b0["final_glb"].as_str().unwrap();
    let m0 = c.run_json(&[
        "verify-mech",
        "stand.bp.toml",
        glb0,
        "--min-margin-mm",
        "6.0",
    ]);
    assert_eq!(m0["passed"], false, "expected initial stand to tip over when opened: {m0}");
    assert!(
        m0["min_tip_margin_mm"].as_f64().unwrap() < -20.0,
        "expected strong negative tip margin at open pose: {m0}"
    );

    // Run zero-LLM physics self-healing via `fit-vars --balance --commit`
    let fit = c.run_json(&[
        "fit-vars",
        "stand.bp.toml",
        "--balance",
        "--min-margin-mm",
        "6.0",
        "--vars",
        "base_d,base_h",
        "--max-evals",
        "48",
        "--budget",
        "10",
        "--commit",
    ]);
    assert_eq!(fit["improved"], true, "{fit}");
    assert_eq!(fit["committed"], true, "{fit}");
    assert!(
        fit["after_min_tip_margin_mm"].as_f64().unwrap() >= 5.5,
        "expected healed tip margin >= 5.5mm: {fit}"
    );

    // Rebuild healed blueprint & verify-mech --strict passes!
    let b1 = c.run_json(&[
        "build",
        "stand.bp.toml",
        "--native-only",
        "--strict",
        "--skip-bake",
        "--skip-dfm",
        "--json",
    ]);
    let glb1 = b1["final_glb"].as_str().unwrap();
    let m1 = c.run_json(&[
        "verify-mech",
        "stand.bp.toml",
        glb1,
        "--min-margin-mm",
        "5.5",
        "--strict",
    ]);
    assert_eq!(m1["passed"], true, "{m1}");
}

#[test]
fn fit_vars_combined_silhouette_and_balance_co_optimization() {
    let c = FitCase::new();
    let dock_bp = |base_d: f64, base_h: f64, lid_h: f64| {
        format!(
            r#"[meta]
name = "folding_dock"
category = "product"
units = "mm"

[vars]
base_w = {{ expr = "100.0", provenance = "MEASURED" }}
base_d = {{ initial = {base_d:.2}, min = 36.0, max = 140.0, provenance = "INFERRED" }}
base_h = {{ initial = {base_h:.2}, min = 8.0, max = 42.0, provenance = "INFERRED" }}
lid_h = {{ initial = {lid_h:.2}, min = 60.0, max = 140.0, provenance = "INFERRED" }}
lid_t = {{ expr = "10.0", provenance = "MEASURED" }}
hinge_z = "-base_d*0.5"
hinge_y = "base_h+1.5"

[layout]
merge_layers = true
palette = {{ body = "steel:96a0ae", screen = "steel:3a6ea5" }}
solids = """
:base
foot body box base_w,base_h,base_d x=0 y=base_h*0.5 z=0 r=1.5
:lid
panel screen box base_w,lid_h,lid_t x=0 y=hinge_y+lid_h*0.5 z=hinge_z+lid_t*0.5 r=1.5
"""

[[joints]]
id = "lid_hinge"
kind = "hinge"
part_ids = ["lid"]
pivot = [0.0, "hinge_y", "hinge_z"]
axis = [1.0, 0.0, 0.0]
range = [-105.0, 0.0]
duration_s = 1.4
"#
        )
    };

    // 1. Build stable target dock reference GLB
    fs::write(c.0.join("target.bp.toml"), dock_bp(104.0, 26.0, 96.0)).unwrap();
    c.run_json(&[
        "build",
        "target.bp.toml",
        "--native-only",
        "--strict",
        "--skip-bake",
        "--skip-dfm",
        "--json",
    ]);
    assert!(c.0.join("target_raw.glb").exists());

    // 2. Write perturbed + unstable dock (narrow/thin base + oversized lid -> low IoU AND tips over)
    fs::write(c.0.join("perturbed.bp.toml"), dock_bp(46.0, 12.0, 124.0)).unwrap();

    // 3. Co-optimize multi-view silhouette + articulated tip-over balance simultaneously
    let fit = c.run_json(&[
        "fit-vars",
        "perturbed.bp.toml",
        "--ref",
        "front=target_raw.glb",
        "--ref",
        "side=target_raw.glb",
        "--balance",
        "--min-margin-mm",
        "4.0",
        "--max-evals",
        "90",
        "--budget",
        "14",
        "--commit",
    ]);

    assert_eq!(fit["improved"], true, "{fit}");
    assert_eq!(fit["committed"], true, "{fit}");
    let opt = fit["optimized_vars"].as_array().unwrap();
    assert!(!opt.iter().any(|v| v == "base_w" || v == "lid_t"), "MEASURED vars mutated: {fit}");
    let before_iou = fit["before_mean_iou"].as_f64().unwrap();
    let after_iou = fit["after_mean_iou"].as_f64().unwrap();
    let before_margin = fit["before_min_tip_margin_mm"].as_f64().unwrap();
    let after_margin = fit["after_min_tip_margin_mm"].as_f64().unwrap();
    assert!(before_iou < 0.70, "expected poor baseline IoU: {before_iou}");
    assert!(after_iou >= 0.92, "expected co-opt IoU >= 0.92, got {after_iou} ({fit})");
    assert!(before_margin < -15.0, "expected tipping baseline margin < -15mm, got {before_margin}");
    assert!(after_margin >= 4.0, "expected co-opt margin >= 4.0mm, got {after_margin} ({fit})");

    // 4. Rebuild committed blueprint strictly & verify mechanics pass
    let b1 = c.run_json(&[
        "build",
        "perturbed.bp.toml",
        "--native-only",
        "--strict",
        "--skip-bake",
        "--skip-dfm",
        "--json",
    ]);
    let glb1 = b1["final_glb"].as_str().unwrap();
    let m1 = c.run_json(&[
        "verify-mech",
        "perturbed.bp.toml",
        glb1,
        "--min-margin-mm",
        "4.0",
        "--strict",
    ]);
    assert_eq!(m1["passed"], true, "{m1}");
}
