use image::{GrayImage, ImageBuffer, Luma};
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const FILE: &str = "spatial/interpretation.json";
struct Case(PathBuf);
impl Case {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "bd-spatial-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let c = Self(root);
        c.silhouette(false);
        c
    }
    fn silhouette(&self, asymmetric: bool) {
        let image = GrayImage::from_fn(120, 96, |x, y| {
            let inside = (20..100).contains(&x)
                && (12..84).contains(&y)
                && (!asymmetric || x < 43 || y >= 62);
            Luma([if inside { 40 } else { 226 }])
        });
        image.save(self.0.join("input.png")).unwrap();
    }
    fn exec(&self, args: &[&str], ok: bool) -> String {
        let out = Command::new(env!("CARGO_BIN_EXE_bluedraft"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap();
        assert_eq!(out.status.success(), ok, "{args:?} {out:?}");
        String::from_utf8(if ok || !out.stdout.is_empty() {
            out.stdout
        } else {
            out.stderr
        })
        .unwrap()
    }
    fn run(&self, args: &[&str]) -> Value {
        serde_json::from_str(&self.exec(args, true)).unwrap()
    }
    fn saved(&self, file: &str) -> Value {
        serde_json::from_slice(&fs::read(self.0.join(file)).unwrap()).unwrap()
    }
    fn decide(&self, r: &Value, id: &str, choice: &str) -> Value {
        self.run(&[
            "spatial",
            "decide",
            FILE,
            "--revision",
            r["revision"].as_str().unwrap(),
            "--claim",
            id,
            "--choice",
            choice,
        ])
    }
    fn spec(&self, w: &str) {
        let bp = format!(
            r#"[meta]
name="probe"
[vars.W]
expr="{w}"
provenance="MEASURED"
[layout]
palette={{body="metal:abcdef"}}
solids="""
:frame
plate body box W,8,5 on=ground
"""
"#
        );
        fs::write(self.0.join("sample.bp.toml"), bp).unwrap();
    }
}
impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn calibrated_symmetric_and_changed_input() {
    let c = Case::new();
    let r = c.run(&["interpret", "input.png", "--width-mm", "20"]);
    assert_eq!(r["ready"], true);
    assert_eq!(r["claims"], json!([]));
    assert_eq!(r, c.run(&["interpret", "input.png", "--width-mm", "20"]));
    assert_eq!(r, c.run(&["spatial", "inspect", FILE]));
    c.silhouette(true);
    assert!(c
        .exec(&["interpret", "input.png", "--width-mm", "20"], false)
        .contains("capture changed"));
    assert_eq!(c.saved(FILE), r);
}

#[test]
fn ambiguity_survives_until_a_valid_local_decision() {
    let c = Case::new();
    c.silhouette(true);
    let a = c.run(&["interpret", "input.png"]);
    assert_eq!(a["scale"], "uncalibrated");
    assert_eq!(a["claims"][1]["id"], "condition");
    assert_eq!(a["claims"][1]["action"], "ask");
    assert_eq!(a["observed_joints"], json!([]));
    let old = a["revision"].as_str().unwrap();
    assert!(c
        .exec(
            &[
                "spatial",
                "decide",
                FILE,
                "--revision",
                old,
                "--claim",
                "condition",
                "--choice",
                "relative_only"
            ],
            false
        )
        .contains("invalid choice"));
    let b = c.decide(&a, "condition", "intentional");
    assert_eq!(b["ready"], false);
    assert!(c
        .exec(
            &[
                "spatial",
                "decide",
                FILE,
                "--revision",
                old,
                "--claim",
                "scale",
                "--choice",
                "relative_only"
            ],
            false
        )
        .contains("review changed"));
    let d = c.decide(&b, "scale", "relative_only");
    assert_eq!(d["ready"], true);
    assert_eq!(d, c.run(&["spatial", "replay", FILE]));
    let e = c.decide(&d, "condition", "preserve_damage");
    assert_eq!(d["evidence_id"], e["evidence_id"]);
    assert_ne!(d["revision"], e["revision"]);
    let p = c.run(&["plan", "--interpretation", FILE]);
    assert_eq!(p["ready_to_sculpt"], true);
    assert!(p["decision_directions"]
        .to_string()
        .contains("Retain the observed damage"));
    c.spec("20");
    let p = c.run(&["plan", "--spec", "sample.bp.toml"]);
    assert_eq!(p["ready_to_sculpt"], false);
    assert!(!p["missing_views"].as_array().unwrap().is_empty());
    assert_eq!(p["measured_summary"]["spatial"]["revision"], e["revision"]);
}

#[test]
fn ungrounded_trace_and_assumed_depth_are_not_measurements() {
    let c = Case::new();
    c.exec(
        &[
            "trace",
            "input.png",
            "--view",
            "side",
            "--depth",
            "42",
            "--out-profile",
            "view.json",
            "--out-blueprint",
            "starter.bp.toml",
        ],
        true,
    );
    let text = fs::read_to_string(c.0.join("starter.bp.toml")).unwrap();
    assert!(!text.contains("MEASURED"), "{text}");
    let p = c.run(&["plan", "--profile", "view.json"]);
    assert_eq!(p["measured_summary"]["depth_measured"], false);
    assert!(p["measured_summary"]["depth"].is_null());
    assert!(!p.to_string().contains("64.00mm"));
    c.exec(
        &[
            "trace",
            "input.png",
            "--width",
            "64",
            "--out-profile",
            "scaled.json",
        ],
        true,
    );
    let p = c.run(&["plan", "--profile", "scaled.json"]);
    assert_eq!(p["measured_summary"]["width"], 64.0);
    assert!(p["measured_summary"]["height"].is_null());
}

#[test]
fn preflight_and_real_build_share_evidence_checks() {
    let c = Case::new();
    c.spec("20");
    let a = c.run(&["interpret", "input.png"]);
    let before = c.exec(&["build", "sample.bp.toml", "--preflight", "--json"], false);
    assert!(before.contains("spatial_unresolved"));
    assert!(c
        .exec(&["build", "sample.bp.toml", "--dry-run"], false)
        .contains("spatial_unresolved"));
    assert!(!c.0.join("blueprint.json").exists());
    let b = c.decide(&a, "scale", "relative_only");
    let flags = [
        "build",
        "sample.bp.toml",
        "--preflight",
        "--json",
        "--skip-bake",
        "--skip-dfm",
    ];
    assert!(c.exec(&flags, false).contains("spatial_measurement"));
    let d = c.run(&[
        "spatial",
        "decide",
        FILE,
        "--revision",
        b["revision"].as_str().unwrap(),
        "--claim",
        "scale",
        "--choice",
        "set_width",
        "--width-mm",
        "20",
    ]);
    assert_eq!(c.run(&flags)["passed"], true);
    c.spec("21");
    assert!(c.exec(&flags, false).contains("spatial_measurement"));
    fs::remove_file(c.0.join(FILE)).unwrap();
    assert!(c.exec(&flags, false).contains("invalid_interpretation"));
    assert_eq!(c.run(&["spatial", "replay", FILE]), d);
    fs::write(c.0.join(FILE), "{}").unwrap();
    assert!(c.exec(&flags, false).contains("invalid_interpretation"));
    assert_eq!(c.run(&["spatial", "replay", FILE]), d);
    let mut data = c.saved("spatial/observations.json");
    data["width_mm"] = json!(21);
    fs::write(c.0.join("spatial/observations.json"), data.to_string()).unwrap();
    assert!(c
        .exec(&["spatial", "replay", FILE], false)
        .contains("mismatch"));
}

#[test]
fn posed_depth_distinguishes_free_space_unseen_regions_and_conflicts() {
    let c = Case::new();
    let frames:Vec<_>=(0..40).map(|i|{
        // Two opposing views. Walls at z=3 and z=-3. A slanted plane
        // (ajar panel), a foreground block and one inconsistent return.
        let z:ImageBuffer<Luma<u16>,Vec<u16>>=ImageBuffer::from_fn(80,60,|x,y|{
            let depth=if (10..27).contains(&x)&&y>10 {160000/(100-x)}
                else if (54..70).contains(&x)&&y>44 {1400}
                else if (32..51).contains(&x)&&y<20&&i%2==1 {5500}
                else {3000};
            Luma([depth as u16])
        });
        let filename=format!("frame{i}.png");
        z.save(c.0.join(&filename)).unwrap();
        let s=if i<20{1}else{-1};
        json!({"rgb":if (10..16).contains(&i){"blur.png"}else{"input.png"},"depth":filename,"time_ms":i*500,
            "intrinsics":[50,50,40,30],"camera_to_world":[[s,0,0,0],[0,1,0,0],[0,0,s,0],[0,0,0,1]]})
    }).collect();
    GrayImage::from_pixel(120, 96, Luma([120]))
        .save(c.0.join("blur.png"))
        .unwrap();
    let bundle = json!({"frames":frames,"regions":[
        {"id":"closet","min_m":[8,0,2],"max_m":[9,1,3]},
        {"id":"empty","min_m":[-0.3,-0.3,0.3],"max_m":[0.3,0.3,0.8]},
        {"id":"back","min_m":[-0.2,-0.2,2.9],"max_m":[0.2,0.2,3.1]}
    ]});
    fs::write(c.0.join("bundle.json"), bundle.to_string()).unwrap();
    let r = c.run(&["interpret", "bundle.json"]);
    let data = c.saved("spatial/observations.json");
    let d = &data["depth"];
    assert_eq!(d["regions"][0]["rays"], 0);
    assert_eq!(d["regions"][1]["hits"], 0);
    assert!(d["regions"][1]["rays"].as_u64().unwrap() > 10);
    assert!(d["regions"][2]["hits"].as_u64().unwrap() > 10);
    let planes = d["planes"].as_array().unwrap();
    for sign in [-1., 1.] {
        assert!(planes
            .iter()
            .any(|p| p["normal"][2].as_f64().unwrap() * sign > 0.99
                && (p["offset_m"].as_f64().unwrap() - 3.).abs() < 0.02));
    }
    assert!(planes
        .iter()
        .any(|p| p["normal"][0].as_f64().unwrap().abs() > 0.4));
    assert!(planes
        .iter()
        .any(|p| (p["offset_m"].as_f64().unwrap() - 1.4).abs() < 0.02));
    assert_eq!(r["low_detail"], 6);
    assert!(r["review_ranges"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["reason"] == "low_detail" && r["start_ms"] == 5000 && r["end_ms"] == 7500));
    assert_eq!(r["scale"], "metric_depth");
    assert!(r["claims"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["id"] == "depth_conflict"));
    assert!(r["claims"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["id"] == "unobserved.closet"));
    assert_eq!(r, c.run(&["spatial", "inspect", FILE]));
}

#[test]
fn invalid_pose_and_bundle_path_escape_are_rejected() {
    let c = Case::new();
    for sample in [
        json!({"rgb":"../unknown.png"}),
        json!({"rgb":"input.png","depth":"input.png","intrinsics":[0,0,0,0]}),
    ] {
        fs::write(c.0.join("bad.json"), json!({"frames":[sample]}).to_string()).unwrap();
        c.exec(&["interpret", "bad.json"], false);
    }
    assert!(!c.0.join("spatial").exists());
}

#[test]
fn unknown_region_cannot_become_a_solid_even_after_review() {
    let c = Case::new();
    c.spec("20");
    let bundle = json!({
        "frames":[{"rgb":"input.png"}],
        "regions":[{"id":"plate","min_m":[1,1,1],"max_m":[2,2,2]}]
    });
    fs::write(c.0.join("bundle.json"), bundle.to_string()).unwrap();
    let a = c.run(&["interpret", "bundle.json", "--width-mm", "20"]);
    let b = c.decide(&a, "coverage", "as_seen");
    assert_eq!(b["ready"], true);
    let opts = [
        "build",
        "sample.bp.toml",
        "--preflight",
        "--json",
        "--skip-bake",
        "--skip-dfm",
    ];
    let failure = c.exec(&opts, false);
    assert!(failure.contains("spatial_unobserved"), "{failure}");
    assert!(failure.contains("plate"));
}

#[test]
fn proxy_decision_does_not_approve_detailed_layout() {
    let c = Case::new();
    c.spec("20");
    c.silhouette(true);
    let a = c.run(&["interpret", "input.png", "--width-mm", "20"]);
    let b = c.decide(&a, "condition", "proxy");
    assert_eq!(b["ready"], true);
    let opts = [
        "build",
        "sample.bp.toml",
        "--preflight",
        "--json",
        "--skip-bake",
        "--skip-dfm",
    ];
    assert!(c.exec(&opts, false).contains("spatial_unobserved"));
    c.decide(&b, "condition", "preserve_damage");
    let result = c.run(&opts);
    assert!(result["diagnostics"]
        .to_string()
        .contains("spatial_preserve_damage"));
}

#[test]
fn fractional_width_is_stable_on_replay() {
    let c = Case::new();
    let a = c.run(&["interpret", "input.png", "--width-mm", "195.33333333333334"]);
    assert_eq!(a, c.run(&["spatial", "inspect", FILE]));
}

const STROKES: &str = r#"[{"kind":"edge","points_px":[[20,48],[100,48]],"radius_px":2},{"kind":"keep_open","points_px":[[60,18],[60,74]],"radius_px":3}]"#;

fn draw(c: &Case, revision: &str, strokes: &str, ok: bool) -> String {
    c.exec(
        &[
            "spatial",
            "mark",
            FILE,
            "--image",
            "input.png",
            "--revision",
            revision,
            "--marks-json",
            strokes,
        ],
        ok,
    )
}

fn split_layout(c: &Case) -> Value {
    let v = c.run(&["interpret", "input.png", "--width-mm", "1000"]);
    let initial = v["revision"].as_str().unwrap();
    let marked: Value = serde_json::from_str(&draw(c, initial, STROKES, true)).unwrap();
    assert!(draw(c, initial, "[]", false).contains("review changed"));
    let emit = ["spatial", "emit-layout", FILE, "--out", "test.bp.toml"];
    let summary = c.run(&emit);
    assert_eq!(summary["solids"], 2);
    assert_eq!(summary["revision"], marked["revision"]);
    assert!(c
        .exec(&emit, false)
        .contains("existing files are preserved"));
    marked
}

#[test]
fn reviewed_draft_survives_transfer_and_refuses_stale_evidence() {
    let c = Case::new();
    let marked = split_layout(&c);
    c.exec(
        &[
            "project",
            "pack",
            "test.bp.toml",
            "--out",
            "portable.bdproject",
        ],
        true,
    );
    c.exec(
        &[
            "project",
            "unpack",
            "portable.bdproject",
            "--out",
            "restored",
        ],
        true,
    );
    assert!(!c.0.join("restored/input.png").exists());
    assert_eq!(
        c.run(&["spatial", "inspect", "restored/spatial/interpretation.json"]),
        marked
    );
    c.silhouette(true);
    assert!(c
        .exec(&["spatial", "inspect", FILE, "--image", "input.png"], false)
        .contains("does not match"));
    c.silhouette(false);
    draw(&c, marked["revision"].as_str().unwrap(), "[]", true);
    assert!(c
        .exec(
            &[
                "project",
                "pack",
                "test.bp.toml",
                "--out",
                "stale.bdproject"
            ],
            false
        )
        .contains("invalid spatial review"));
    assert!(!c.0.join("stale.bdproject").exists());
    assert!(c
        .exec(
            &[
                "build",
                "test.bp.toml",
                "--preflight",
                "--native-only",
                "--strict",
                "--skip-dfm",
                "--json"
            ],
            false
        )
        .contains("spatial_binding"));
}

#[test]
#[ignore = "requires Sculta and BlueDraft Baker"]
fn actual_mesh_cannot_bridge_a_reviewed_gap() {
    let c = Case::new();
    split_layout(&c);
    let build = [
        "build",
        "test.bp.toml",
        "--native-only",
        "--strict",
        "--skip-dfm",
        "--json",
    ];
    c.exec(&build, true);
    let first = c.saved("verify_spatial.json");
    assert_eq!(first["passed"], true);
    assert_eq!(first["open_checks"], 1);
    let file = c.0.join("test.bp.toml");
    // Change only the native layout. The added solid is independent of all the
    // marked strokes and should be caught by projecting the exported triangles.
    let spec = fs::read_to_string(&file).unwrap();
    let (body, tail) = spec.rsplit_once("\"\"\"").unwrap();
    fs::write(
        file,
        format!("{body}:bridge\npatch edge bar pixel*1.5,pixel*(-4.5),0,pixel*4.5,0\n\"\"\"{tail}"),
    )
    .unwrap();
    let err = c.exec(&build, false);
    assert!(err.contains("spatial verification failed"), "{err}");
    let failed = c.saved("verify_spatial.json");
    assert_eq!(failed["passed"], false);
    assert_eq!(failed["blocked"], 1);
    assert_eq!(failed["missing_samples"], 0);
}

// An intact, rectangular repeated field. No capture, paths or marks from
// development assets are used. Vary polarity and orientation independently.
fn intact(c: &Case, turned: bool, inverse: bool, fill: bool) {
    let (w, h) = if turned { (120, 184) } else { (184, 120) };
    let im = GrayImage::from_fn(w, h, |x, y| {
        let (x, y) = if turned { (y, x) } else { (x, y) };
        let mut p = 32;
        if (26..=154).contains(&x) && (23..=91).contains(&y) {
            if fill && ((x + y) % 7 == 0 || (x + 140 - y) % 7 == 0) {
                p = 132;
            }
            if !(28..=152).contains(&x) || !(25..=89).contains(&y) {
                p = 238;
            }
        }
        Luma([if inverse { 255 - p } else { p }])
    });
    im.save(c.0.join("input.png")).unwrap();
}
#[test]
fn repeated_surface_is_not_automatically_damaged() {
    for (t, i) in [(false, false), (true, false), (false, true), (true, true)] {
        let c = Case::new();
        intact(&c, t, i, true);
        c.run(&["interpret", "input.png"]);
        let initial = c.saved(FILE);
        let args = ["spatial", "propose", FILE, "--image", "input.png"];
        let p = c.run(&args);
        assert_eq!(p, c.run(&args));
        assert_eq!(initial, c.saved(FILE));
        assert!(p["inferred_cut"].as_array().unwrap().is_empty(), "{p}");
        assert!(p["questions"].get("split").is_none(), "{p}");
        assert!(p["supported"]
            .as_array()
            .unwrap()
            .iter()
            .any(|m| m["kind"] == "lattice"));
        let proposal = p["proposal_id"].as_str().unwrap();
        let choose = |id: &str, response: &str, ok| {
            c.exec(
                &[
                    "spatial",
                    "choose",
                    FILE,
                    "--image",
                    "input.png",
                    "--proposal",
                    id,
                    "--answers",
                    response,
                ],
                ok,
            )
        };
        let mut reply = serde_json::Map::new();
        for k in p["questions"].as_object().unwrap().keys() {
            reply.insert(k.clone(), json!(if k == "relative" { "yes" } else { "no" }));
        }
        let answers = Value::Object(reply).to_string();
        assert!(choose("stale", &answers, false).contains("proposal changed"));
        choose(proposal, r#"{"relative":"unknown"}"#, false);
        choose(proposal, r#"{"relative":"yes","points_px":[[0,1]]}"#, false);
        assert_eq!(initial, c.saved(FILE));
        choose(proposal, &answers, true);
        let after = c.saved(FILE);
        assert_eq!(after["ready"], true);
        assert_eq!(after["automatic"]["proposal_id"], proposal);
        assert_eq!(after["observed_joints"], json!([]));
        assert_eq!(c.run(&["spatial", "replay", FILE]), after);
        c.run(&["spatial", "emit-layout", FILE, "--out", "grid.bp.toml"]);
        let key = "spatial/decisions.json";
        let mut modified = c.saved(key);
        modified["marks"][0]["radius_px"] = json!(2.3);
        fs::write(c.0.join(key), modified.to_string()).unwrap();
        assert!(c
            .exec(&["spatial", "replay", FILE], false)
            .contains("automatic review changed"));
    }
}

#[test]
fn plain_surface_does_not_receive_invented_pattern() {
    let c = Case::new();
    intact(&c, false, false, false);
    let before = c.run(&["interpret", "input.png"]);
    c.exec(&["spatial", "propose", FILE, "--image", "input.png"], false);
    assert_eq!(c.saved(FILE), before);
    assert!(!c.0.join("grid.bp.toml").exists());
}

// A synthetic projector with a fixed bezel. Edges separate along either axis.
// No production inputs, dimensions or training fixtures.
fn panels(c: &Case, turned: bool, inverted: bool, speed_left: usize, still: bool) {
    let mut fit = vec![];
    let mut check = vec![];
    for i in 0usize..=10 {
        let j = if still { 0 } else { i };
        let (w, h) = if turned { (156, 204) } else { (204, 156) };
        let f = GrayImage::from_fn(w, h, |x, y| {
            let (x, y) = if turned {
                (y as usize, x as usize)
            } else {
                (x as usize, y as usize)
            };
            let mut v = 110;
            if (18..186).contains(&x) && (11..142).contains(&y) {
                v = 38;
            }
            if (50..154).contains(&x) && (33..142).contains(&y) {
                v = 70;
                let left = 101 - j * speed_left;
                if (left..103 + j * 3).contains(&x) {
                    v = 225;
                }
            }
            Luma([if inverted { 255 - v } else { v }])
        });
        let rgb = format!("v{i}.png");
        f.save(c.0.join(&rgb)).unwrap();
        let sample = json!({"rgb":rgb,"time_ms":i*100});
        if i % 2 == 0 {
            fit.push(sample)
        } else {
            check.push(sample)
        }
    }
    for (file, frames) in [("fit.json", fit), ("check.json", check)] {
        fs::write(c.0.join(file), json!({"frames":frames}).to_string()).unwrap()
    }
    c.run(&["interpret", "fit.json"]);
}
fn motion_draft(c: &Case, animate: bool) {
    let args = ["spatial", "propose", FILE, "--capture", "fit.json"];
    let p = c.run(&args);
    assert_eq!(p, c.run(&args));
    assert_eq!(p["hypotheses"][0]["kind"], "opposed_translation");
    assert_eq!(p["projection"]["perspective"], 0.);
    assert!(p["questions"].as_object().unwrap().len() <= 5);
    let id = p["proposal_id"].as_str().unwrap();
    let mut answers = json!({"surround":"yes","motion":"unknown","opening":"yes","relative":"yes"});
    let choose = |answers: &Value, ok| {
        c.exec(
            &[
                "spatial",
                "choose",
                FILE,
                "--capture",
                "fit.json",
                "--proposal",
                id,
                "--answers",
                &answers.to_string(),
            ],
            ok,
        )
    };
    let initial = c.saved(FILE);
    assert!(choose(&answers, false).contains("unresolved motion"));
    answers["motion"] = json!(if animate { "yes" } else { "no" });
    let mut bad = answers.clone();
    bad["x"] = json!(27);
    choose(&bad, false);
    assert_eq!(initial, c.saved(FILE));
    choose(&answers, true);
    let reviewed = c.saved(FILE);
    assert_eq!(reviewed["ready"], true);
    assert_eq!(reviewed["observed_joints"], json!([]));
    assert!(c
        .saved("spatial/decisions.json")
        .get("marks")
        .is_none_or(|v| v == &json!([])));
    assert_eq!(
        reviewed,
        c.run(&["spatial", "inspect", FILE, "--capture", "fit.json"])
    );
    c.run(&["spatial", "emit-layout", FILE, "--out", "test.bp.toml"]);
    let spec = fs::read_to_string(c.0.join("test.bp.toml")).unwrap();
    assert_eq!(spec.contains("[[joints]]"), animate);
    assert_eq!(spec.contains("[[sequences.steps]]"), animate);
}
#[test]
fn tracked_projection_roundtrips_both_axes_and_polarities() {
    for (turned, inverted) in [(false, false), (false, true), (true, false), (true, true)] {
        let c = Case::new();
        panels(&c, turned, inverted, 3, false);
        motion_draft(&c, !inverted);
        let record = c.saved(FILE);
        assert_eq!(record["automatic"]["projection"]["transpose"], turned);
        let mut bundle = c.saved("fit.json");
        bundle["frames"][1]["time_ms"] = json!(230);
        fs::write(c.0.join("fit.json"), bundle.to_string()).unwrap();
        assert!(c
            .exec(
                &["spatial", "inspect", FILE, "--capture", "fit.json"],
                false
            )
            .contains("timestamps changed"));
        let mut edited = c.saved("spatial/decisions.json");
        edited["automatic"]["projection"]["travel"] = json!(22.0);
        fs::write(c.0.join("spatial/decisions.json"), edited.to_string()).unwrap();
        assert!(c
            .exec(&["spatial", "replay", FILE], false)
            .contains("automatic review changed"));
    }
}
#[test]
fn distinct_displacements_retain_the_observed_initial_center() {
    let c = Case::new();
    panels(&c, false, false, 2, false);
    let p = c.run(&["spatial", "propose", FILE, "--capture", "fit.json"]);
    let m = &p["projection"];
    assert_eq!(m["profile"][0][1], 102.);
    assert!(m["samples"][5]["drift"].as_f64().unwrap() >= 3.);
}
#[test]
fn stationary_or_unilateral_change_cannot_author_two_leaves() {
    for one in [false, true] {
        let c = Case::new();
        panels(&c, false, false, if one { 0 } else { 3 }, !one);
        let before = c.saved(FILE);
        c.exec(
            &["spatial", "propose", FILE, "--capture", "fit.json"],
            false,
        );
        assert_eq!(before, c.saved(FILE));
    }
}
#[test]
#[ignore = "requires Sculta and BlueDraft Baker"]
fn projected_export_requires_independent_and_correctly_timed_images() {
    for turned in [false, true] {
        let c = Case::new();
        panels(&c, turned, turned, 3, false);
        motion_draft(&c, true);
        c.exec(
            &[
                "build",
                "test.bp.toml",
                "--native-only",
                "--strict",
                "--skip-dfm",
                "--json",
            ],
            true,
        );
        let verify = |name: &str, ok| {
            c.exec(
                &[
                    "spatial",
                    "verify",
                    FILE,
                    "--spec",
                    "test.bp.toml",
                    "--glb",
                    "test_animated.glb",
                    "--held-out",
                    name,
                ],
                ok,
            )
        };
        let v: Value = serde_json::from_str(&verify("check.json", true)).unwrap();
        assert!(v["held_out"]["pooled_opening_iou"].as_f64().unwrap() > 0.92);
        assert!(verify("fit.json", false).contains("overlaps"));
        let mut bundle = c.saved("check.json");
        for i in 0..5 {
            bundle["frames"][i]["rgb"] = json!(format!("v{}.png", 9 - 2 * i));
        }
        fs::write(c.0.join("wrong.json"), bundle.to_string()).unwrap();
        let v: Value = serde_json::from_str(&verify("wrong.json", false)).unwrap();
        assert_eq!(v["passed"], false);
    }
}

// A synthetic conveyor profile with an isolated disc, a repeated row, two
// surface colors, and a displaced reflection of an opposite-side contact.
// Only images and times cross the CLI boundary.
fn moving_strip(c: &Case, count: i32, flip: bool, stationary: bool) {
    let mut fit = vec![];
    let mut check = vec![];
    for k in 0..=10 {
        let shift = if stationary { 0 } else { k * 4 };
        let end = 119 + 16 * (count - 2);
        let im = image::RgbImage::from_fn(232, 96, |col, row| {
            let x = if flip { 231 - col } else { col } as i32 - shift;
            let y = row as i32;
            let disc = |cx: i32| (x - cx).pow(2) + (y - 73).pow(2) <= 49;
            let px = if (75..100).contains(&x) && (44..53).contains(&y) {
                [126, 180, 79]
            } else if (end - 4..end + 4).contains(&x) && (62..68).contains(&y) {
                [211, 98, 114]
            } else if ((42..46).contains(&x) || (56..60).contains(&x)) && (54..58).contains(&y) {
                [238; 3]
            } else if (39..end + 5).contains(&x) && (40..65).contains(&y)
                || disc(47)
                || disc(75)
                || (0..count - 1).any(|i| disc(107 + 16 * i))
            {
                [41; 3]
            } else {
                [138, 140, 177]
            };
            image::Rgb(px)
        });
        let rgb = format!("strip{k}.png");
        im.save(c.0.join(&rgb)).unwrap();
        let frame = json!({"rgb":rgb,"time_ms":k*50});
        if k % 2 == 0 {
            fit.push(frame)
        } else {
            check.push(frame)
        }
    }
    for (filename, frames) in [("fit.json", fit), ("test.json", check)] {
        fs::write(c.0.join(filename), json!({"frames":frames}).to_string()).unwrap();
    }
    c.run(&["interpret", "fit.json"]);
}

#[test]
fn rolling_infers_count_and_direction_and_keeps_motion_optional() {
    for (count, flip) in [(3, false), (4, true)] {
        let c = Case::new();
        moving_strip(&c, count, flip, false);
        let p = c.run(&["spatial", "propose", FILE, "--capture", "fit.json"]);
        assert_eq!(p["hypotheses"][0]["kind"], "rolling_assembly");
        assert_eq!(
            p["assembly"]["stations"].as_array().unwrap().len(),
            count as usize
        );
        assert_eq!(p["assembly"]["orientation"], if flip { -1 } else { 1 });
        let choose = |a: &Value, ok| {
            c.exec(
                &[
                    "spatial",
                    "choose",
                    FILE,
                    "--capture",
                    "fit.json",
                    "--proposal",
                    p["proposal_id"].as_str().unwrap(),
                    "--answers",
                    &a.to_string(),
                ],
                ok,
            )
        };
        let mut decisions = json!({"supports":"yes","rotation":"unknown","volumes":"yes","mirror":"yes","relative":"yes"});
        let original = c.saved(FILE);
        assert!(choose(&decisions, false).contains("unresolved"));
        assert_eq!(original, c.saved(FILE));
        decisions["rotation"] = json!(if flip { "no" } else { "yes" });
        choose(&decisions, true);
        let r = c.run(&["spatial", "inspect", FILE, "--capture", "fit.json"]);
        assert!(r.get("marks").is_none_or(|m| m == &json!([])));
        assert_eq!(r["observed_joints"], json!([]));
        assert_eq!(r["scale"], "relative");
        c.run(&["spatial", "emit-layout", FILE, "--out", "draft.bp.toml"]);
        let text = fs::read_to_string(c.0.join("draft.bp.toml")).unwrap();
        assert_eq!(text.matches(":rotor").count(), count as usize);
        assert_eq!(
            text.matches("[[joints]]").count(),
            if flip { 0 } else { count as usize }
        );
        if !flip {
            c.exec(
                &[
                    "build",
                    "draft.bp.toml",
                    "--native-only",
                    "--strict",
                    "--skip-dfm",
                    "--json",
                ],
                true,
            );
            let verify = |file: &str, expected| {
                c.exec(
                    &[
                        "spatial",
                        "verify",
                        FILE,
                        "--spec",
                        "draft.bp.toml",
                        "--glb",
                        "draft_animated.glb",
                        "--held-out",
                        file,
                    ],
                    expected,
                )
            };
            let result: Value = serde_json::from_str(&verify("test.json", true)).unwrap();
            assert_eq!(result["held_out"]["arc_views"], 5);
            assert_eq!(result["held_out"]["passing_views"], 5);
            assert!(verify("fit.json", false).contains("overlaps"));
            let mut reversed = c.saved("test.json");
            for i in 0..5 {
                reversed["frames"][i]["rgb"] = json!(format!("strip{}.png", 9 - 2 * i));
            }
            fs::write(c.0.join("reversed.json"), reversed.to_string()).unwrap();
            let result: Value = serde_json::from_str(&verify("reversed.json", false)).unwrap();
            assert_eq!(result["passed"], false);
        }
        let mut img = image::open(c.0.join("strip2.png")).unwrap().to_rgb8();
        // Change color at constant luminance. Luma-only replay would miss this.
        let px = img.get_pixel_mut(if flip { 161 } else { 70 }, 60);
        *px = image::Rgb([41, 42, 32]);
        img.save(c.0.join("strip2.png")).unwrap();
        assert!(c
            .exec(
                &["spatial", "inspect", FILE, "--capture", "fit.json"],
                false,
            )
            .contains("colors changed"));
    }
}
#[test]
fn rolling_refuses_a_frozen_capture() {
    let c = Case::new();
    moving_strip(&c, 4, false, true);
    c.exec(
        &["spatial", "propose", FILE, "--capture", "fit.json"],
        false,
    );
}

#[test]
fn depth_survey_preserves_opening_samples_rgb_and_emits_object_proxies() {
    let c = Case::new();
    // Synthetic multi-view posed RGB-D scene (Y-down camera coordinates):
    // - Back wall at z = 4.2m (warm terracotta [186, 102, 74])
    // - Partition wall at z = 2.4m (sage [116, 146, 118]) with a central doorway x in [-0.45, 0.45], y in [-0.35, 1.0]
    // - Floor at y = 1.0m (oak [196, 174, 138])
    // - Free-standing cylindrical column at (x = 1.25, z = 1.75), radius = 0.24m, y in [-0.4, 0.98] (slate blue [76, 104, 152])
    let w = 120u32;
    let h = 90u32;
    let fx = 85.0f64;
    let fy = 85.0f64;
    let cx = 60.0f64;
    let cy = 45.0f64;

    let mut frames = Vec::new();
    let viewpoints: &[(f64, f64, f64, f64)] = &[
        // Views observing back wall, partition doorway, floor, and front of column
        (-0.8, 0.0, -0.3, 0.12),
        (0.0, 0.0, -0.3, 0.0),
        (0.8, 0.0, -0.2, -0.14),
        (0.4, 0.0, 0.4, 0.08),
        // Views walking around the cylindrical column at (1.25, 1.75) to observe all sides
        (2.35, 0.0, 1.15, -0.95),
        (2.35, 0.0, 2.05, -1.85),
        (1.25, 0.0, 2.28, std::f64::consts::PI),
        (0.25, 0.0, 1.75, 1.57),
    ];

    for (idx, &(ox, oy, oz, yaw)) in viewpoints.iter().enumerate() {
        let cyaw = yaw.cos();
        let syaw = yaw.sin();
        let mut depth_img = ImageBuffer::<Luma<u16>, Vec<u16>>::new(w, h);
        let mut rgb_img = image::RgbImage::new(w, h);
        for v in 0..h {
            for u in 0..w {
                let rx = (u as f64 - cx) / fx;
                let ry = (v as f64 - cy) / fy;
                let rz = 1.0;
                // Camera-to-world rotation around Y
                let dx = cyaw * rx + syaw * rz;
                let dy = ry;
                let dz = -syaw * rx + cyaw * rz;

                let mut best_t = f64::INFINITY;
                let mut best_rgb = [200u8, 200, 200];

                // Back wall z = 4.2
                if dz > 1e-4 {
                    let t = (4.2 - oz) / dz;
                    if t > 0.2 && t < best_t {
                        let hx = ox + dx * t;
                        let hy = oy + dy * t;
                        if hx.abs() <= 3.0 && (-1.4..=1.05).contains(&hy) {
                            best_t = t;
                            best_rgb = [186, 102, 74];
                        }
                    }
                }
                // Partition wall z = 2.4 with doorway opening x in [-0.45, 0.45], y in [-0.35, 1.0]
                if dz > 1e-4 {
                    let t = (2.4 - oz) / dz;
                    if t > 0.2 && t < best_t {
                        let hx = ox + dx * t;
                        let hy = oy + dy * t;
                        let in_door = (-0.45..=0.45).contains(&hx) && (-0.35..=1.0).contains(&hy);
                        if !in_door && hx.abs() <= 3.0 && (-1.4..=1.05).contains(&hy) {
                            best_t = t;
                            best_rgb = [116, 146, 118];
                        }
                    }
                }
                // Floor y = 1.0
                if dy > 1e-4 {
                    let t = (1.0 - oy) / dy;
                    if t > 0.2 && t < best_t {
                        let hx = ox + dx * t;
                        let hz = oz + dz * t;
                        if hx.abs() <= 3.0 && (0.2..=4.3).contains(&hz) {
                            best_t = t;
                            best_rgb = [196, 174, 138];
                        }
                    }
                }
                // Non-planar cylindrical column at (1.25, y in [-0.4, 0.98], 1.75), r = 0.24
                let a = dx * dx + dz * dz;
                if a > 1e-6 {
                    let bx = ox - 1.25;
                    let bz = oz - 1.75;
                    let b = 2.0 * (bx * dx + bz * dz);
                    let cc = bx * bx + bz * bz - 0.24 * 0.24;
                    let disc = b * b - 4.0 * a * cc;
                    if disc >= 0.0 {
                        let t = (-b - disc.sqrt()) / (2.0 * a);
                        if t > 0.2 && t < best_t {
                            let hy = oy + dy * t;
                            if (-0.4..=0.98).contains(&hy) {
                                best_t = t;
                                best_rgb = [76, 104, 152];
                            }
                        }
                    }
                }

                // Depth image encodes z in camera frame (millimetres)
                let z_mm = if best_t.is_finite() {
                    (best_t * 1000.0).round().clamp(1.0, 60000.0) as u16
                } else {
                    0
                };
                depth_img.put_pixel(u, v, Luma([z_mm]));
                // Add subtle deterministic high-frequency texture so frames aren't flagged low_detail
                let jitter = ((u * 7 + v * 13) % 9) as i16 - 4;
                let textured = best_rgb.map(|ch| (ch as i16 + jitter).clamp(0, 255) as u8);
                rgb_img.put_pixel(u, v, image::Rgb(textured));
            }
        }
        let dname = format!("depth_{idx}.png");
        let rname = format!("rgb_{idx}.png");
        depth_img.save(c.0.join(&dname)).unwrap();
        rgb_img.save(c.0.join(&rname)).unwrap();
        frames.push(json!({
            "rgb": rname,
            "depth": dname,
            "time_ms": idx * 250,
            "intrinsics": [fx, fy, cx, cy],
            "camera_to_world": [
                [cyaw, 0.0, syaw, ox],
                [0.0, 1.0, 0.0, oy],
                [-syaw, 0.0, cyaw, oz],
                [0.0, 0.0, 0.0, 1.0]
            ]
        }));
    }
    fs::write(c.0.join("room.json"), json!({"frames": frames}).to_string()).unwrap();

    let interp = c.run(&["interpret", "room.json"]);
    assert_eq!(interp["scale"], "metric_depth");
    assert_eq!(interp["ready"], true, "{interp}");
    assert!(interp["survey"]["patches"].as_u64().unwrap() >= 3, "{interp}");
    assert!(interp["survey"]["openings"].as_u64().unwrap() >= 1, "{interp}");
    assert!(interp["survey"]["objects"].as_u64().unwrap() >= 1, "{interp}");

    let obs = c.saved("spatial/observations.json");
    let patches = obs["depth"]["patches"].as_array().unwrap();
    assert!(patches.iter().all(|p| p["color_rgb"].is_array()), "patches missing RGB: {patches:?}");
    let objects = obs["depth"]["objects"].as_array().unwrap();
    assert!(!objects.is_empty(), "expected non-planar column proxy");
    assert!(
        objects.iter().any(|o| o["cylindrical_score"].as_f64().unwrap_or(0.0) >= 0.70),
        "expected cylindrical score >= 0.70 on column: {objects:?}"
    );

    let emit = c.run(&["spatial", "emit-layout", FILE, "--out", "room.bp.toml"]);
    let spec = fs::read_to_string(c.0.join("room.bp.toml")).unwrap();
    assert!(spec.contains("c0=\""), "expected captured RGB palette entries in spec:\n{spec}");
    assert!(spec.contains(":proxy_obj0"), "expected L1 object proxy layer in spec:\n{spec}");
    assert!(
        emit["supports"].as_array().unwrap().iter().any(|s| s["proxy"] == true),
        "expected proxy metadata link in emit output: {emit}"
    );

    c.exec(
        &[
            "build",
            "room.bp.toml",
            "--native-only",
            "--strict",
            "--skip-dfm",
            "--json",
        ],
        true,
    );
    let verify = c.saved("verify_spatial.json");
    assert_eq!(verify["passed"], true, "{verify}");
    assert!(verify["open_checks"].as_u64().unwrap() > 0, "{verify}");
    assert_eq!(verify["blocked"], 0, "{verify}");
    assert_eq!(verify["missing_samples"], 0, "{verify}");
}

#[test]
fn general_shape_fits_unmarked_enclosure_and_revolved_profile_and_builds_cleanly() {
    // Case A: Rounded enclosure with rectangular screen + circular lens
    {
        let c = Case::new();
        let img = image::RgbImage::from_fn(240, 180, |x, y| {
            let bg = image::Rgb([236, 237, 240]);
            if !(36..204).contains(&x) || !(30..150).contains(&y) {
                return bg;
            }
            let r = 14.0f64;
            let cx = if x < 50 { 50.0 } else if x >= 190 { 189.0 } else { x as f64 };
            let cy = if y < 44 { 44.0 } else if y >= 136 { 135.0 } else { y as f64 };
            if (x as f64 - cx).hypot(y as f64 - cy) > r {
                return bg;
            }
            if (x as f64 - 148.0).hypot(y as f64 - 92.0) <= 24.0 {
                return image::Rgb([30, 36, 48]);
            }
            if (54..98).contains(&x) && (48..78).contains(&y) {
                return image::Rgb([48, 128, 186]);
            }
            image::Rgb([184, 188, 194])
        });
        img.save(c.0.join("device.png")).unwrap();
        c.run(&["interpret", "device.png"]);
        let p = c.run(&["spatial", "propose", FILE, "--image", "device.png"]);
        assert_eq!(p["method"], "general_shape_v1", "{p}");
        assert_eq!(p["shape"]["kind"], "rounded_enclosure", "{p}");
        assert!(p["shape"]["features"].as_array().unwrap().len() >= 2, "{p}");
        let id = p["proposal_id"].as_str().unwrap();
        let mut reply = serde_json::Map::new();
        for k in p["questions"].as_object().unwrap().keys() {
            reply.insert(k.clone(), json!("yes"));
        }
        c.exec(
            &[
                "spatial",
                "choose",
                FILE,
                "--image",
                "device.png",
                "--proposal",
                id,
                "--answers",
                &Value::Object(reply).to_string(),
            ],
            true,
        );
        let reviewed = c.saved(FILE);
        assert_eq!(reviewed["ready"], true, "{reviewed}");
        assert_eq!(reviewed["automatic"]["method"], "general_shape_v1");
        assert_eq!(c.run(&["spatial", "replay", FILE]), reviewed);

        let emit = c.run(&["spatial", "emit-layout", FILE, "--out", "device.bp.toml"]);
        assert!(emit["solids"].as_u64().unwrap() >= 3, "{emit}");
        c.exec(
            &[
                "build",
                "device.bp.toml",
                "--native-only",
                "--strict",
                "--skip-dfm",
                "--json",
            ],
            true,
        );
        let verify = c.saved("verify_spatial.json");
        assert_eq!(verify["passed"], true, "{verify}");
        assert_eq!(verify["missing_samples"], 0, "{verify}");
    }

    // Case B: Symmetric two-tier revolved silhouette with metric width anchor
    {
        let c = Case::new();
        let img = image::RgbImage::from_fn(180, 240, |x, y| {
            let dx = (x as i32 - 90).abs();
            if (26..72).contains(&y) && dx <= 15 {
                image::Rgb([68, 74, 84])
            } else if (72..214).contains(&y) && dx <= 44 {
                image::Rgb([54, 122, 94])
            } else {
                image::Rgb([240, 240, 240])
            }
        });
        img.save(c.0.join("vessel.png")).unwrap();
        c.run(&["interpret", "vessel.png", "--width-mm", "88"]);
        let p = c.run(&["spatial", "propose", FILE, "--image", "vessel.png"]);
        assert_eq!(p["method"], "general_shape_v1", "{p}");
        assert_eq!(p["shape"]["kind"], "revolved_profile", "{p}");
        assert_eq!(p["shape"]["tiers"].as_array().unwrap().len(), 2, "{p}");
        let id = p["proposal_id"].as_str().unwrap();
        let mut reply = serde_json::Map::new();
        for k in p["questions"].as_object().unwrap().keys() {
            reply.insert(k.clone(), json!("yes"));
        }
        c.exec(
            &[
                "spatial",
                "choose",
                FILE,
                "--image",
                "vessel.png",
                "--proposal",
                id,
                "--answers",
                &Value::Object(reply).to_string(),
            ],
            true,
        );
        c.run(&["spatial", "emit-layout", FILE, "--out", "vessel.bp.toml"]);
        let spec = fs::read_to_string(c.0.join("vessel.bp.toml")).unwrap();
        assert!(spec.contains(" cy "), "expected revolved cy primitives:\n{spec}");
        c.exec(
            &[
                "build",
                "vessel.bp.toml",
                "--native-only",
                "--strict",
                "--skip-dfm",
                "--json",
            ],
            true,
        );
        let verify = c.saved("verify_spatial.json");
        assert_eq!(verify["passed"], true, "{verify}");
    }
}

#[test]
fn general_shape_two_tone_split_and_dual_view_visual_hull_build_and_verify() {
    // Case A: Two-tone rounded enclosure builds cleanly as `:body` + `:upper_cap` profiles
    {
        let c = Case::new();
        let img = image::RgbImage::from_fn(240, 180, |x, y| {
            let bg = image::Rgb([248, 248, 248]);
            if !(40..200).contains(&x) || !(30..150).contains(&y) {
                return bg;
            }
            let r = 20.0f64;
            let cx = if x < 60 { 60.0 } else if x >= 180 { 179.0 } else { x as f64 };
            let cy = if y < 50 { 50.0 } else if y >= 130 { 129.0 } else { y as f64 };
            if (x as f64 - cx).hypot(y as f64 - cy) > r {
                return bg;
            }
            if y < 68 {
                image::Rgb([62, 66, 70])
            } else {
                image::Rgb([172, 168, 156])
            }
        });
        img.save(c.0.join("case_front.png")).unwrap();
        c.run(&["interpret", "case_front.png", "--width-mm", "66"]);
        let p = c.run(&["spatial", "propose", FILE, "--image", "case_front.png"]);
        assert_eq!(p["method"], "general_shape_v1", "{p}");
        assert!(p["shape"]["color_split"].is_object(), "{p}");
        let id = p["proposal_id"].as_str().unwrap();
        c.exec(
            &[
                "spatial",
                "choose",
                FILE,
                "--image",
                "case_front.png",
                "--proposal",
                id,
                "--answers",
                "{}",
            ],
            true,
        );
        c.run(&["spatial", "emit-layout", FILE, "--out", "case.bp.toml"]);
        let spec = fs::read_to_string(c.0.join("case.bp.toml")).unwrap();
        assert!(spec.contains(":upper_cap"), "expected :upper_cap layer:\n{spec}");
        assert!(spec.contains(" profile "), "expected profile extrusion:\n{spec}");
        c.exec(
            &[
                "build",
                "case.bp.toml",
                "--native-only",
                "--strict",
                "--skip-dfm",
                "--json",
            ],
            true,
        );
        let verify = c.saved("verify_spatial.json");
        assert_eq!(verify["passed"], true, "{verify}");
        assert_eq!(verify["expected_samples"], 2, "{verify}");
    }

    // Case B: Dual-view front + side C-shaped visual hull builds and achieves high side IoU
    {
        let c = Case::new();
        let front = image::RgbImage::from_fn(200, 200, |x, y| {
            if (40..160).contains(&x) && (20..180).contains(&y) {
                image::Rgb([184, 180, 172])
            } else {
                image::Rgb([248, 248, 248])
            }
        });
        let side = image::RgbImage::from_fn(200, 200, |x, y| {
            let in_top = (20..65).contains(&y) && (40..160).contains(&x);
            let in_mid = (65..135).contains(&y) && (100..160).contains(&x);
            let in_bot = (135..180).contains(&y) && (30..160).contains(&x);
            if in_top || in_mid || in_bot {
                image::Rgb([184, 180, 172])
            } else {
                image::Rgb([248, 248, 248])
            }
        });
        front.save(c.0.join("front.png")).unwrap();
        side.save(c.0.join("side.png")).unwrap();
        c.run(&["interpret", "front.png", "--width-mm", "220"]);
        let p = c.run(&[
            "spatial",
            "propose",
            FILE,
            "--image",
            "front.png",
            "--side",
            "side.png",
        ]);
        assert_eq!(p["method"], "general_shape_v1", "{p}");
        assert_eq!(p["shape"]["side_depth_measured"], true, "{p}");
        assert_eq!(p["shape"]["tiers"].as_array().unwrap().len(), 3, "{p}");
        let id = p["proposal_id"].as_str().unwrap();
        c.exec(
            &[
                "spatial",
                "choose",
                FILE,
                "--image",
                "front.png",
                "--side",
                "side.png",
                "--proposal",
                id,
                "--answers",
                "{}",
            ],
            true,
        );
        // Front-only inspect_image must remain valid even when side view was used for proposal
        c.run(&["spatial", "inspect", FILE, "--image", "front.png"]);
        c.run(&["spatial", "emit-layout", FILE, "--out", "hull.bp.toml"]);
        c.exec(
            &[
                "build",
                "hull.bp.toml",
                "--native-only",
                "--strict",
                "--skip-dfm",
                "--json",
            ],
            true,
        );
        let verify = c.saved("verify_spatial.json");
        assert_eq!(verify["passed"], true, "{verify}");
        let diff = c.run(&[
            "diff",
            "side.png",
            "hull_baked.glb",
            "--view",
            "side",
            "--size",
            "256",
        ]);
        let side_iou = diff["silhouette_iou"].as_f64().unwrap();
        assert!(
            side_iou >= 0.90,
            "expected dual-view C-hull side IoU >= 0.90, got {side_iou} ({diff})"
        );
    }
}

#[test]
fn spatial_3_0_protrusion_circular_lugs_top_plan_and_project_pbr() {
    // 1. Top-view elliptical plan extrusion + pure-Rust project-pbr end-to-end
    {
        let c = Case::new();
        let (w, h) = (200u32, 200u32);
        let front = image::RgbImage::from_fn(w, h, |x, y| {
            if (40..160).contains(&x) && (50..150).contains(&y) {
                if (60..140).contains(&x) && (70..120).contains(&y) {
                    image::Rgb([24, 96, 180])
                } else {
                    image::Rgb([180, 184, 190])
                }
            } else {
                image::Rgb([248, 248, 248])
            }
        });
        let top = image::RgbImage::from_fn(w, h, |x, y| {
            let dx = (x as f64 - 100.0) / 60.0;
            let dy = (y as f64 - 100.0) / 36.0;
            if dx * dx + dy * dy <= 1.0 {
                image::Rgb([180, 184, 190])
            } else {
                image::Rgb([248, 248, 248])
            }
        });
        front.save(c.0.join("front.png")).unwrap();
        top.save(c.0.join("top.png")).unwrap();
        c.run(&[
            "interpret",
            "front.png",
            "--out",
            "spatial",
            "--subject",
            "pill",
            "--width-mm",
            "120",
        ]);
        let prop = c.run(&[
            "spatial",
            "propose",
            FILE,
            "--image",
            "front.png",
            "--top",
            "top.png",
        ]);
        assert_eq!(prop["shape"]["top_measured"], json!(true));
        let pid = prop["proposal_id"].as_str().unwrap().to_string();
        let mut ans_map = serde_json::Map::new();
        if let Some(qs) = prop["questions"].as_object() {
            for k in qs.keys() {
                ans_map.insert(k.clone(), json!("yes"));
            }
        }
        let ans_str = Value::Object(ans_map).to_string();
        c.exec(
            &[
                "spatial",
                "choose",
                FILE,
                "--image",
                "front.png",
                "--top",
                "top.png",
                "--proposal",
                &pid,
                "--answers",
                &ans_str,
            ],
            true,
        );
        c.run(&["spatial", "emit-layout", FILE, "--out", "pill.bp.toml"]);
        let bp_txt = fs::read_to_string(c.0.join("pill.bp.toml")).unwrap();
        assert!(
            bp_txt.contains(" plan "),
            "expected native [layout] `plan` extrusion in blueprint:\n{bp_txt}"
        );
        c.exec(
            &[
                "build",
                "pill.bp.toml",
                "--native-only",
                "--strict",
                "--skip-dfm",
                "--json",
            ],
            true,
        );
        let proj = c.run(&[
            "spatial",
            "project-pbr",
            "pill_baked.glb",
            "--out",
            "pill_projected.glb",
            "--front",
            "front.png",
            "--top",
            "top.png",
            "--size",
            "256",
        ]);
        assert!(proj["texels_projected"].as_u64().unwrap() > 100);
        assert!(c.0.join("pill_projected.glb").exists());
    }

    // 2. Circular core + twin split-run lugs builds watertight CC=1 & passes strict spatial audit
    {
        let c = Case::new();
        let (w, h) = (220u32, 260u32);
        let front = image::RgbImage::from_fn(w, h, |x, y| {
            let dx = x as f64 - 110.0;
            let dy = y as f64 - 130.0;
            let in_circle = dx * dx + dy * dy <= 62.0 * 62.0;
            let in_top_lugs =
                (34..78).contains(&y) && ((64..82).contains(&x) || (138..156).contains(&x));
            let in_bot_lugs =
                (182..226).contains(&y) && ((64..82).contains(&x) || (138..156).contains(&x));
            if in_circle || in_top_lugs || in_bot_lugs {
                image::Rgb([178, 182, 188])
            } else {
                image::Rgb([248, 248, 248])
            }
        });
        front.save(c.0.join("front.png")).unwrap();
        c.run(&[
            "interpret",
            "front.png",
            "--out",
            "spatial",
            "--subject",
            "dial",
            "--width-mm",
            "44",
        ]);
        let prop = c.run(&["spatial", "propose", FILE, "--image", "front.png"]);
        let pid = prop["proposal_id"].as_str().unwrap().to_string();
        let mut ans_map = serde_json::Map::new();
        if let Some(qs) = prop["questions"].as_object() {
            for k in qs.keys() {
                ans_map.insert(k.clone(), json!(if k == "revolved" { "no" } else { "yes" }));
            }
        }
        let ans_str = Value::Object(ans_map).to_string();
        c.exec(
            &[
                "spatial",
                "choose",
                FILE,
                "--image",
                "front.png",
                "--proposal",
                &pid,
                "--answers",
                &ans_str,
            ],
            true,
        );
        c.run(&["spatial", "emit-layout", FILE, "--out", "dial.bp.toml"]);
        let bp_txt = fs::read_to_string(c.0.join("dial.bp.toml")).unwrap();
        assert!(bp_txt.contains(" cz "), "expected circular core cz:\n{bp_txt}");
        assert!(bp_txt.contains("_r1 "), "expected split-run lugs:\n{bp_txt}");
        c.exec(
            &[
                "build",
                "dial.bp.toml",
                "--native-only",
                "--strict",
                "--skip-dfm",
                "--json",
            ],
            true,
        );
        let verify = c.saved("verify_spatial.json");
        assert_eq!(verify["passed"], true, "{verify}");
    }
}

#[test]
fn track2_ply_scan_mitered_corners_match_proxies_and_openable_doors() {
    // 1. Binary little-endian .ply room scan: 4 walls with 7cm scan gaps at corners + floor +
    //    cylindrical column (r=0.25m, h=1.5m) + rectangular low table (1.2x0.45x0.7m).
    {
        let c = Case::new();
        let mut pts: Vec<([f32; 3], [u8; 3])> = Vec::new();
        // Floor y = 0.0, x in [-2.0..2.0], z in [-2.0..2.0] (oak)
        for ix in 0..=40 {
            for iz in 0..=40 {
                let x = -2.0 + ix as f32 * 0.1;
                let z = -2.0 + iz as f32 * 0.1;
                pts.push(([x, 0.0, z], [192, 168, 132]));
            }
        }
        // 4 walls with intentional 7cm corner scan gap (walls stop at ±1.93m instead of ±2.00m!)
        for iu in 0..=38 {
            let u = -1.93 + (iu as f32 / 38.0) * 3.86;
            for iy in 0..=24 {
                let y = iy as f32 * 0.1;
                pts.push(([u, y, -2.0], [210, 204, 194])); // back wall
                pts.push(([u, y, 2.0], [210, 204, 194])); // front wall
                pts.push(([-2.0, y, u], [186, 128, 102])); // left terracotta wall
                pts.push(([2.0, y, u], [122, 150, 126])); // right sage wall
            }
        }
        // Free-standing cylindrical column at (x = 1.0, z = -0.8), r = 0.25, y in [0.08..1.58]
        for ia in 0..64 {
            let th = ia as f32 * std::f32::consts::TAU / 64.0;
            for iy in 0..=20 {
                let y = 0.08 + iy as f32 * 0.075;
                pts.push(([1.0 + 0.25 * th.cos(), y, -0.8 + 0.25 * th.sin()], [82, 104, 146]));
            }
        }
        // Free-standing low curved elliptical ottoman at (-0.7, z=0.55), rx=0.55, rz=0.35, h=0.45
        for ia in 0..32 {
            let th = ia as f32 * std::f32::consts::TAU / 32.0;
            for iy in 0..=8 {
                let y = 0.05 + iy as f32 * 0.05;
                pts.push((
                    [-0.7 + 0.55 * th.cos(), y, 0.55 + 0.35 * th.sin()],
                    [150, 112, 78],
                ));
            }
        }

        let header = format!(
            "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
            pts.len()
        );
        let mut ply = header.into_bytes();
        for (p, rgb) in &pts {
            for v in p {
                ply.extend_from_slice(&v.to_le_bytes());
            }
            ply.extend_from_slice(rgb);
        }
        fs::write(c.0.join("room.ply"), ply).unwrap();

        let interp = c.run(&["interpret", "room.ply", "--out", "spatial", "--subject", "loft"]);
        assert_eq!(interp["ready"], json!(true), "{interp}");
        assert_eq!(interp["scale"], json!("metric_depth"));
        assert_eq!(
            interp["survey"]["openings"],
            json!(0),
            "unposed scan must never fabricate openings: {interp}"
        );
        assert!(interp["survey"]["patches"].as_u64().unwrap() >= 5, "{interp}");
        assert!(interp["survey"]["objects"].as_u64().unwrap() >= 2, "{interp}");

        c.run(&["spatial", "emit-layout", FILE, "--out", "loft.bp.toml"]);
        c.exec(
            &[
                "build",
                "loft.bp.toml",
                "--native-only",
                "--strict",
                "--skip-dfm",
                "--json",
            ],
            true,
        );
        let verify = c.saved("verify_spatial.json");
        assert_eq!(verify["passed"], true, "{verify}");

        // Build mini catalog with a cylindrical pillar & a low coffee table and match proxies!
        let cat_dir = c.0.join("catalog");
        fs::create_dir_all(&cat_dir).unwrap();
        fs::write(
            cat_dir.join("pillar.bp.toml"),
            r#"[meta]
name = "pillar"
category = "prop"
units = "m"
[layout]
palette = { stone = "8899aa" }
solids = """
:body
col stone cy 0.25,1.50 x=0 y=0.75 z=0 segs=24 r=0
"""
"#,
        )
        .unwrap();
        fs::write(
            cat_dir.join("coffee_table.bp.toml"),
            r#"[meta]
name = "coffee_table"
category = "prop"
units = "m"
[layout]
palette = { wood = "96704e" }
solids = """
:body
top wood box 1.20,0.45,0.70 x=0 y=0.225 z=0 r=0
"""
"#,
        )
        .unwrap();
        let matched = c.run(&[
            "spatial",
            "match-proxies",
            FILE,
            "--catalog",
            "catalog",
            "--top-k",
            "2",
        ]);
        assert_eq!(matched["catalog_blueprints_indexed"], json!(2));
        let rows = matched["results"].as_array().unwrap();
        assert!(rows.len() >= 2, "{matched}");
        let mut saw_pillar = false;
        let mut saw_table = false;
        for row in rows {
            let top = &row["matches"][0];
            if top["name"] == "pillar" && top["score"].as_f64().unwrap() >= 0.85 {
                saw_pillar = true;
            }
            if top["name"] == "coffee_table" && top["score"].as_f64().unwrap() >= 0.85 {
                saw_table = true;
            }
        }
        assert!(saw_pillar && saw_table, "expected pillar & coffee_table top matches: {matched}");
    }

    // 2. Opt-in `--openable-doors` on posed RGB-D room with verified floor-resting doorway:
    //    emits parametric hinge joint + open rest leaf so spatial verify KeepOpen stays 0 blocked.
    {
        let c = Case::new();
        let (w, h) = (120u32, 90u32);
        let (fx, fy, cx, cy) = (85.0f64, 85.0f64, 60.0f64, 45.0f64);
        let mut frames = Vec::new();
        for (idx, &(ox, oy, oz, yaw)) in [
            (-0.6, 0.0, -0.3, 0.10f64),
            (0.0, 0.0, -0.3, 0.0),
            (0.6, 0.0, -0.3, -0.10),
        ]
        .iter()
        .enumerate()
        {
            let (cyaw, syaw) = (yaw.cos(), yaw.sin());
            let mut depth_img = ImageBuffer::<Luma<u16>, Vec<u16>>::new(w, h);
            let mut rgb_img = image::RgbImage::new(w, h);
            for v in 0..h {
                for u in 0..w {
                    let rx = (u as f64 - cx) / fx;
                    let ry = (v as f64 - cy) / fy;
                    let dx = cyaw * rx + syaw;
                    let dy = ry;
                    let dz = -syaw * rx + cyaw;
                    let mut best_t = f64::INFINITY;
                    let mut rgb = [200u8, 200, 200];
                    if dz > 1e-4 {
                        let t = (4.0 - oz) / dz;
                        if t > 0.2 && t < best_t {
                            let hx = ox + dx * t;
                            let hy = oy + dy * t;
                            if hx.abs() <= 2.5 && (-1.2..=1.0).contains(&hy) {
                                best_t = t;
                                rgb = [180, 120, 96];
                            }
                        }
                        let t2 = (2.2 - oz) / dz;
                        if t2 > 0.2 && t2 < best_t {
                            let hx = ox + dx * t2;
                            let hy = oy + dy * t2;
                            let in_door = (-0.42..=0.42).contains(&hx) && (-0.65..=1.0).contains(&hy);
                            if !in_door && hx.abs() <= 2.5 && (-1.2..=1.0).contains(&hy) {
                                best_t = t2;
                                rgb = [130, 152, 134];
                            }
                        }
                    }
                    if dy > 1e-4 {
                        let tf = (1.0 - oy) / dy;
                        if tf > 0.2 && tf < best_t {
                            let hx = ox + dx * tf;
                            let hz = oz + dz * tf;
                            if hx.abs() <= 2.5 && (0.2..=4.1).contains(&hz) {
                                best_t = tf;
                                rgb = [194, 174, 140];
                            }
                        }
                    }
                    if best_t.is_finite() {
                        depth_img.put_pixel(u, v, Luma([(best_t * 1000.0).round() as u16]));
                        rgb_img.put_pixel(u, v, image::Rgb(rgb));
                    }
                }
            }
            let dname = format!("d{idx}.png");
            let rname = format!("r{idx}.png");
            depth_img.save(c.0.join(&dname)).unwrap();
            rgb_img.save(c.0.join(&rname)).unwrap();
            frames.push(json!({
                "rgb": rname,
                "depth": dname,
                "intrinsics": [fx, fy, cx, cy],
                "camera_to_world": [
                    [cyaw, 0.0, syaw, ox],
                    [0.0, 1.0, 0.0, oy],
                    [-syaw, 0.0, cyaw, oz],
                    [0.0, 0.0, 0.0, 1.0]
                ]
            }));
        }
        fs::write(c.0.join("bundle.json"), json!({ "frames": frames }).to_string()).unwrap();
        c.run(&["interpret", "bundle.json", "--out", "spatial", "--subject", "hallway"]);
        c.run(&[
            "spatial",
            "emit-layout",
            FILE,
            "--openable-doors",
            "--out",
            "hallway.bp.toml",
        ]);
        let bp_txt = fs::read_to_string(c.0.join("hallway.bp.toml")).unwrap();
        assert!(bp_txt.contains("door0_hinge"), "expected hinged door joint:\n{bp_txt}");
        c.exec(
            &[
                "build",
                "hallway.bp.toml",
                "--native-only",
                "--strict",
                "--skip-dfm",
                "--json",
            ],
            true,
        );
        let verify = c.saved("verify_spatial.json");
        assert_eq!(verify["passed"], true, "{verify}");
        assert_eq!(verify["blocked"], json!(0), "open door leaf must not block doorway: {verify}");

        // Verify the closed door pose (-90° around +Y at hinge pivot) seals symmetrically
        // across both left and right doorway jambs with no offset-pivot slit, and swept
        // joint clearance passes across [-90°, 0°].
        let bp = c.saved("blueprint.json");
        assert_eq!(bp["passed"], true, "blueprint constraints/sweeps must pass: {bp}");
        let obs: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(c.0.join("spatial/observations.json")).unwrap(),
        )
        .unwrap();
        let op = &obs["depth"]["openings"][0];
        let oc_x = op["center_m"][0].as_f64().unwrap();
        let ow = op["size_m"][0].as_f64().unwrap();
        let jamb_left = oc_x - ow * 0.5;
        let jamb_right = oc_x + ow * 0.5;
        let door = bp["parts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == "door0")
            .expect("door0 part in blueprint.json");
        let joint = bp["joints"]
            .as_array()
            .unwrap()
            .iter()
            .find(|j| j["id"] == "door0_hinge")
            .expect("door0_hinge joint in blueprint.json");
        let piv = [
            joint["pivot"][0].as_f64().unwrap(),
            joint["pivot"][2].as_f64().unwrap(),
        ];
        let dmin = [
            door["aabb"]["min"][0].as_f64().unwrap(),
            door["aabb"]["min"][2].as_f64().unwrap(),
        ];
        let dmax = [
            door["aabb"]["max"][0].as_f64().unwrap(),
            door["aabb"]["max"][2].as_f64().unwrap(),
        ];
        let theta = joint["range"][0].as_f64().unwrap().to_radians(); // -90 deg
        let (ct, st) = (theta.cos(), theta.sin());
        let mut closed_min_x = f64::INFINITY;
        let mut closed_max_x = f64::NEG_INFINITY;
        for &x in &[dmin[0], dmax[0]] {
            for &z in &[dmin[1], dmax[1]] {
                let dx = x - piv[0];
                let dz = z - piv[1];
                // Right-handed Y-axis rotation: x' = dx*cos(t) + dz*sin(t)
                let rx = piv[0] + dx * ct + dz * st;
                closed_min_x = closed_min_x.min(rx);
                closed_max_x = closed_max_x.max(rx);
            }
        }
        let left_gap = closed_min_x - jamb_left;
        let right_gap = jamb_right - closed_max_x;
        assert!(
            (0.001..=0.005).contains(&left_gap)
                && (0.001..=0.005).contains(&right_gap)
                && (left_gap - right_gap).abs() <= 0.002,
            "closed door must fit symmetrically flush at both jambs: left_gap={left_gap:.4}m right_gap={right_gap:.4}m (closed=[{closed_min_x:.4},{closed_max_x:.4}] jambs=[{jamb_left:.4},{jamb_right:.4}])"
        );
    }
}

#[test]
fn track2_glb_and_obj_mesh_scans_build_strict_without_z_fighting() {
    // 1. Real binary .glb architectural room with 4 walls, floor & cylindrical pillar:
    //    guards Pass 2 R2 quasi-random triangle sampling, curved-cylinder rejection,
    //    and overlapping orthogonal corner miter trim against Z-fighting regressions.
    {
        let c = Case::new();
        fs::write(
            c.0.join("src_room.bp.toml"),
            r#"[meta]
name = "scan_src"
category = "architecture"
units = "m"

[layout]
merge_layers = false
palette = { wall = "d4cec4", floor = "b49872", pillar = "808a96" }
solids = """
:floor
slab floor box 4.2,0.12,3.4 x=0 y=-0.06 z=0 r=0
:wall_n
wn wall box 4.2,2.6,0.12 x=0 y=1.3 z=-1.76 r=0
:wall_s
ws wall box 4.2,2.6,0.12 x=0 y=1.3 z=1.76 r=0
:wall_w
ww wall box 0.12,2.6,3.4 x=-2.16 y=1.3 z=0 r=0
:wall_e
we wall box 0.12,2.6,3.4 x=2.16 y=1.3 z=0 r=0
:pillar
col pillar cy 0.28,1.60 x=0.95 y=0.80 z=-0.45 segs=24 r=0
"""
"#,
        )
        .unwrap();
        let built = c.run(&[
            "build",
            "src_room.bp.toml",
            "--native-only",
            "--strict",
            "--skip-bake",
            "--skip-dfm",
            "--json",
        ]);
        let src_glb = built["final_glb"].as_str().unwrap();
        assert!(c.0.join(src_glb).exists(), "missing {src_glb}");

        let interp = c.run(&[
            "interpret",
            src_glb,
            "--out",
            "spatial",
            "--subject",
            "glb_room",
        ]);
        assert_eq!(interp["ready"], json!(true), "{interp}");
        assert_eq!(interp["scale"], json!("metric_depth"));
        assert_eq!(interp["survey"]["openings"], json!(0), "{interp}");
        assert!(interp["survey"]["patches"].as_u64().unwrap() >= 5, "{interp}");
        assert!(interp["survey"]["objects"].as_u64().unwrap() >= 1, "{interp}");

        c.run(&["spatial", "emit-layout", FILE, "--out", "glb_room.bp.toml"]);
        c.exec(
            &[
                "build",
                "glb_room.bp.toml",
                "--native-only",
                "--strict",
                "--skip-bake",
                "--skip-dfm",
                "--json",
            ],
            true,
        );
        let geo = c.saved("verify_geo.json");
        assert_eq!(geo["p0_count"], json!(0), "GLB room must have 0 P0 geo defects: {geo}");
        let sp = c.saved("verify_spatial.json");
        assert_eq!(sp["passed"], json!(true), "{sp}");
    }

    // 2. Wavefront .obj room scan (4 walls + floor + rectangular table)
    {
        let c = Case::new();
        let mut obj = String::new();
        let mut vi = 1usize;
        let mut quad = |p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]| {
            for p in [p0, p1, p2, p3] {
                obj.push_str(&format!("v {:.4} {:.4} {:.4}\n", p[0], p[1], p[2]));
            }
            obj.push_str(&format!(
                "f {} {} {}\nf {} {} {}\n",
                vi,
                vi + 1,
                vi + 2,
                vi,
                vi + 2,
                vi + 3
            ));
            vi += 4;
        };
        quad([-2.0, 0.0, -1.6], [2.0, 0.0, -1.6], [2.0, 0.0, 1.6], [-2.0, 0.0, 1.6]);
        quad([-2.0, 0.0, -1.6], [2.0, 0.0, -1.6], [2.0, 2.5, -1.6], [-2.0, 2.5, -1.6]);
        quad([2.0, 0.0, 1.6], [-2.0, 0.0, 1.6], [-2.0, 2.5, 1.6], [2.0, 2.5, 1.6]);
        quad([-2.0, 0.0, 1.6], [-2.0, 0.0, -1.6], [-2.0, 2.5, -1.6], [-2.0, 2.5, 1.6]);
        quad([2.0, 0.0, -1.6], [2.0, 0.0, 1.6], [2.0, 2.5, 1.6], [2.0, 2.5, -1.6]);
        // Curved elliptical coffee table (1.20m x 0.45m x 0.70m) -> ObjectProxy
        let segs = 24usize;
        let (rx, rz, y_lo, y_hi) = (0.60_f64, 0.35_f64, 0.05_f64, 0.45_f64);
        for i in 0..segs {
            let a0 = (i as f64) * std::f64::consts::TAU / (segs as f64);
            let a1 = ((i + 1) as f64) * std::f64::consts::TAU / (segs as f64);
            quad(
                [rx * a0.cos(), y_lo, rz * a0.sin()],
                [rx * a1.cos(), y_lo, rz * a1.sin()],
                [rx * a1.cos(), y_hi, rz * a1.sin()],
                [rx * a0.cos(), y_hi, rz * a0.sin()],
            );
        }
        fs::write(c.0.join("room.obj"), obj).unwrap();

        let interp = c.run(&["interpret", "room.obj", "--out", "spatial", "--subject", "obj_room"]);
        assert_eq!(interp["ready"], json!(true), "{interp}");
        assert_eq!(interp["survey"]["openings"], json!(0), "{interp}");
        assert!(interp["survey"]["objects"].as_u64().unwrap() >= 1, "{interp}");
        c.run(&["spatial", "emit-layout", FILE, "--out", "obj_room.bp.toml"]);
        c.exec(
            &[
                "build",
                "obj_room.bp.toml",
                "--native-only",
                "--strict",
                "--skip-bake",
                "--skip-dfm",
                "--json",
            ],
            true,
        );
        let geo = c.saved("verify_geo.json");
        assert_eq!(geo["p0_count"], json!(0), "OBJ room must have 0 P0 geo defects: {geo}");
        let sp = c.saved("verify_spatial.json");
        assert_eq!(sp["passed"], json!(true), "{sp}");
    }
}
