use anyhow::{ensure, Context, Result};
use bluedraft_core::{digest::sha256_hex, performance};
use serde_json::{json, Value};
use std::{
    io::{Read, Write},
    path::PathBuf,
};

fn character_failure(checks: &Value) -> String {
    if checks["sole_clearance_passed"] == false {
        if let Some(gap) = checks["min_skinned_sole_clearance_mm"].as_f64().filter(|x| *x < 0.0) {
            return format!("A shoe crosses the ground by {:.1} mm. Check the stride and terrain before exporting.", -gap);
        }
        return "A planted shoe loses ground contact. Check the stride and terrain.".into();
    }
    for (key, reason) in [
        ("body_checks_passed", "The pose failed a body or contact check. Review the reach, stride and ground contacts."),
        ("coupled_face_passed", "The facial motion failed its checks. Review gaze and expression timing."),
        ("morph_skin_fold_passed", "A facial expression folds the skin. Reduce its intensity."),
        ("proportions_passed", "The body proportions fall outside the supported range."),
    ] {
        if checks[key] == false {
            return reason.into();
        }
    }
    "Character checks failed. Inspect the report without --out for details.".into()
}

pub fn run(model: Option<PathBuf>, out: Option<PathBuf>) -> Result<()> {
    let mut data = vec![];
    std::io::stdin()
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut data)?;
    ensure!(
        data.len() <= 16 * 1024 * 1024,
        "Motion request is too large"
    );
    let mut req: Value = serde_json::from_slice(&data)?;
    ensure!(req.is_object(), "Expected one motion request");
    let op = req["op"].as_str().unwrap_or("perform").to_owned();
    if crate::character_motion::supports(&op) {
        ensure!(model.is_none(), "character operations accept JSON only, without --model");
        ensure!(out.is_none() || op == "export_human_glb", "only export_human_glb accepts --out for generated characters");
        let (text, bytes) = crate::character_motion::run(&req)?;
        if let Some(path) = out {
            let report: Value = serde_json::from_str(&text)?;
            ensure!(
                report["status"] == "ok" && report["checks"]["passed"] == true,
                "{}", character_failure(&report["checks"])
            );
            let bytes = bytes.context("character export returned no GLB")?;
            let mut file = std::fs::OpenOptions::new().create_new(true).write(true)
                .open(&path).with_context(|| format!("cannot create new GLB {}", path.display()))?;
            if let Err(error) = file.write_all(&bytes).and_then(|_| file.flush()) {
                drop(file);
                let _ = std::fs::remove_file(&path);
                return Err(error.into());
            }
        }
        println!("{text}");
        return Ok(());
    }
    if matches!(op.as_str(), "breakable_prop" | "audit_skin_fold" | "capabilities") {
        ensure!(model.is_none() && out.is_none(), "pass geometry on stdin, no model or output path");
        if op == "capabilities" {
            println!("{}", crate::character_motion::capabilities());
        } else {
            let report = bluedraft_rig::perform(&req).map_err(anyhow::Error::msg)?;
            println!("{report}");
        }
        return Ok(());
    }
    if op=="stage" {
        ensure!(model.is_none(),"stage expects scene data on stdin");
        let (bytes,report)=bluedraft_core::organic::stage::compile(&req)?;
        if let Some(path)=out { std::fs::OpenOptions::new().create_new(true).write(true).open(path)?.write_all(&bytes)?; }
        println!("{report}");
        return Ok(());
    }
    if op == "observe_frames" {
        ensure!(model.is_none() && out.is_none(), "supply only observations");
        println!("{}", bluedraft_core::observe_frames::observe(&req)?);
        return Ok(());
    }
    let original = model
        .map(|p| crate::probe_io::read_file(&p, 128 * 1024 * 1024))
        .transpose()?;
    if let Some(model) = original.as_deref().filter(|_| {
        matches!(
            op.as_str(),
            "organic_rig" | "direct_character" | "recover_motion" | "retime_capture"
        )
    }) {
        let (bytes, report) = if op == "retime_capture" {
            bluedraft_core::organic::retime_capture(model, &req)?
        } else {
            bluedraft_core::organic::organic(model, &req, bluedraft_rig::perform)?
        };
        if let Some(path) = out {
            std::fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(path)?
                .write_all(&bytes)?;
        }
        println!("{report}");
        return Ok(());
    }
    let staged = if matches!(op.as_str(), "perform" | "auto_rig") {
        original
            .as_deref()
            .map(performance::stage_actor)
            .transpose()?
            .flatten()
    } else {
        None
    };
    let src = staged.as_deref().or(original.as_deref());
    if let Some(bytes) = src {
        let hash = sha256_hex(original.as_ref().unwrap());
        let mut inv = performance::inventory(bytes)?;
        if op == "inventory" {
            ensure!(out.is_none(), "inventory writes JSON only");
            inv["source_digest"] = json!(hash);
            println!("{inv}");
            return Ok(());
        }
        ensure!(
            req["authority"]["source_digest"].is_null()
                || req["authority"]["source_digest"] == hash,
            "stale source digest"
        );
        ensure!(
            req["authority"].is_null() || req["authority"].is_object(),
            "invalid authority"
        );
        req["authority"]["source_digest"] = json!(hash);
        if op == "auto_rig" {
            ensure!(out.is_none(), "auto_rig returns JSON");
            ensure!(req["rig"]["nodes"].is_null(), "the GLB supplies the rig");
            let mut geometry = performance::geometry_inventory(bytes, inv)?;
            let input = json!({"op":"auto_rig","source_digest":hash,"strict_circle_verification":true,"rig":{
                "nodes":geometry["nodes"].take(),
                "ground_y":req["rig"]["ground_y"].as_f64().unwrap_or(0.0),
                "facing":req["rig"].get("facing").cloned().unwrap_or_else(||json!([0,0,1]))
            }});
            let result = bluedraft_rig::perform(&input).map_err(anyhow::Error::msg)?;
            println!("{result}");
            return Ok(());
        }
        if op == "surface_track" {
            ensure!(out.is_none(), "surface_track returns JSON");
            let result = performance::surface_track(bytes, &req, bluedraft_rig::perform)?;
            println!("{result}");
            return Ok(());
        }
        if op == "perform" {
            ensure!(
                req["rig"]["nodes"].is_null(),
                "use bindings to annotate the selected model"
            );
            ensure!(
                req["rig"].is_null() || req["rig"].is_object(),
                "missing rig"
            );
            let mut hints = req
                .get("bindings")
                .map(|v| v.as_object().cloned().context("invalid bindings"))
                .transpose()?
                .unwrap_or_default();
            if req["fit_support"] == true {
                // Forward actual local surface samples to the leg solver. Never
                // interpret a skin carrier's rest vertices as a rigid foot.
                let mut geometry = performance::geometry_inventory(bytes, inv.clone())?;
                let mut contacts = std::collections::HashSet::new();
                for (group, key) in [("support_chains", "tip_node"), ("wheels", "node")] {
                    if let Some(rows) = req["capabilities"][group].as_array() {
                        for row in rows {
                            contacts.insert(
                                row[key].as_str().context("missing support ID")?.to_owned(),
                            );
                        }
                    }
                }
                for (i, node) in inv["nodes"].as_array_mut().unwrap().iter_mut().enumerate() {
                    if contacts.remove(node["id"].as_str().context("missing ID")?)
                        && !node["mesh"].is_null()
                        && node["skin"].is_null()
                    {
                        node["vertices"] = geometry["nodes"][i]["vertices"].take();
                    }
                }
                ensure!(contacts.is_empty(), "unknown support binding");
            }
            // A geometry leaf under a declared moving joint is a rigid
            // payload. A mesh-origin transform is not an implicit foot.
            let parents: std::collections::HashSet<_> = inv["nodes"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|n| n["parent"].as_str().map(str::to_owned))
                .collect();
            let pivots: std::collections::HashSet<_> = hints
                .iter()
                .filter(|(_, h)| h["joint"].is_object())
                .map(|(id, _)| id.clone())
                .collect();
            for n in inv["nodes"].as_array_mut().unwrap() {
                if n.get("mesh").is_some()
                    && n["skin"].is_null()
                    && !parents.contains(n["id"].as_str().unwrap())
                    && n["parent"].as_str().is_some_and(|p| pivots.contains(p))
                    && !hints.contains_key(n["id"].as_str().unwrap())
                {
                    n["joint"] = json!({"kind":"fixed"});
                }
                if let Some(hint) = hints.remove(n["id"].as_str().unwrap()) {
                    for (k, v) in hint.as_object().context("invalid joint")? {
                        ensure!(
                            matches!(
                                k.as_str(),
                                "role" | "joint" | "collider" | "mass_kg" | "tail_local"
                            ),
                            "rest frame override"
                        );
                        n[k] = v.clone()
                    }
                }
                for k in ["name", "mesh", "skin"] {
                    n.as_object_mut().unwrap().remove(k);
                }
            }
            ensure!(hints.is_empty(), "unknown node binding");
            req.as_object_mut().unwrap().remove("bindings");
            req["rig"]["nodes"] = inv["nodes"].take();
        }
    }
    let mut report = if op == "axial_release" || op == "support_release" {
        ensure!(op!="support_release" || req["experiment"]["load_offset_m"].is_array(),"support_release requires a load offset");
        ensure!(
            src.is_none(),
            "supply the closed triangle surface in the request"
        );
        bluedraft_core::release::axial(&req, bluedraft_rig::perform)?
    } else if op == "precut_chain" {
        ensure!(src.is_none() && out.is_none(), "supply only the source and cuts on stdin");
        let split = bluedraft_core::precut::precut_chain(&req)?;
        ensure!(serde_json::to_vec(&split)?.len() <= 16 * 1024 * 1024, "cut report exceeds 16 MiB");
        split
    } else if op == "precut" {
        ensure!(
            src.is_none(),
            "supply the closed triangle surface in the request"
        );
        bluedraft_core::precut::precut(&req)?
    } else if op == "retime" {
        ensure!(out.is_some(), "retime requires --model and --out");
        json!({"clip":req["id"],"authority":req["authority"]})
    } else {
        bluedraft_rig::perform(&req).map_err(anyhow::Error::msg)?
    };
    if op == "perform" && req["summary_only"] == true {
        ensure!(out.is_none(), "summary only is a dry run");
        if let Some(takes) = report["takes"].as_array_mut() {
            for take in takes {
                if let Some(fields) = take.as_object_mut() {
                    fields.remove("tracks");
                }
            }
        }
    }
    if let Some(path) = out {
        let bytes = src.context("--out requires --model")?;
        let takes = match op.as_str() {
            "retime" => None,
            "perform" => {
                ensure!(
                    report["status"] == "ok",
                    "unresolved performance: {}",
                    report["declined_reasons"]
                );
                Some(
                    report["takes"]
                        .as_array()
                        .context("no accepted takes")?
                        .as_slice(),
                )
            }
            _ => anyhow::bail!("this operation reports JSON only"),
        };
        if let Some(items) = takes {
            ensure!(
                items
                    .iter()
                    .all(|t| t["checks"]["passed"] == true && t["lock_report"]["passed"] == true),
                "performance or lock check failed; inspect the JSON report without --out"
            );
        }
        let result = performance::compose(bytes, &req, takes)?;
        if let Some(map) = req.get("timing_anchors") {
            report["playback_clock"] = map.clone();
            report["check_scope"] = json!("before_retiming");
        }
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(path)?;
        file.write_all(&result)?;
        report["model_digest"] = json!(sha256_hex(&result));
        // The GLB is the lossless playback path. Avoid duplicating large streams over pipes.
        if let Some(takes) = report["takes"].as_array_mut() {
            for take in takes {
                take.as_object_mut().unwrap().retain(|k, _| {
                    matches!(
                        k.as_str(),
                        "id" | "label"
                            | "style"
                            | "take_digest"
                            | "duration_s"
                            | "verification"
                            | "checks"
                            | "lock_report"
                            | "status"
                    )
                });
            }
        }
    }
    println!("{report}");
    Ok(())
}
