//! Ordered progress sink. One reader hashes and publishes immutable snapshots
//! while the build continues. Never wait on a viewer, a clock or a network.
use anyhow::Result;
use bluedraft_core::build::{run_build_observed, run_build_pipeline, BuildOptions, BuildReport};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

/// Keep the full construction, expressions, limits and constraint targets.
/// Raw numeric variables are observed separately in the solved checkpoint.
/// External child definitions are not covered by this root fingerprint.
fn template_hash(bp: &bluedraft_core::schema::BlueprintSpec) -> Option<String> {
    if bp
        .parts
        .iter()
        .any(|p| p.sub_blueprint.is_some() || p.sub_glb.is_some())
    {
        return None;
    }
    let mut template = serde_json::to_value(bp).ok()?;
    for value in template.get_mut("vars")?.as_object_mut()?.values_mut() {
        if value.is_number() {
            *value = serde_json::Value::Null;
        }
    }
    Some(bluedraft_core::build::sha256_hex(
        &serde_json::to_vec(&template).ok()?,
    ))
}

pub fn build(
    spec: &Path,
    opts: &BuildOptions,
    dir: &Path,
    run: Option<&str>,
) -> Result<BuildReport> {
    if opts.dry_run {
        return run_build_pipeline(spec, opts);
    }
    let Some(run) = run else {
        return run_build_pipeline(spec, opts);
    };
    let now = || {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
    };
    let scratch = std::env::temp_dir().join(format!(
        "bd-steps-{}-{}",
        std::process::id(),
        now().as_nanos()
    ));
    let mut mkdir = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        mkdir.mode(0o700);
    }
    if mkdir.create(&scratch).is_err() {
        return run_build_pipeline(spec, opts);
    }
    let bin =
        std::env::var("BLUEDRAFT_COMPANION_BIN").unwrap_or_else(|_| "bluedraft-companion".into());
    let Ok(mut worker) = Command::new(bin)
        .arg("stage-stream")
        .arg(dir)
        .arg(run)
        .arg(&scratch)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
    else {
        let _ = fs::remove_dir(&scratch);
        return run_build_pipeline(spec, opts);
    };
    let mut pipe = worker.stdin.take().unwrap();
    // Preflight can reject a constraint before the normal solve checkpoint.
    // Never attribute a previous build's blueprint.json to that failure.
    let input = fs::read(spec).ok();
    let parsed = bluedraft_core::hierarchy::load_spec_file(spec).ok();
    let template = parsed.as_ref().and_then(template_hash);
    let checks = parsed.as_ref().map(|bp| {
        bp.constraints
            .iter()
            .map(|c| {
                serde_json::to_vec(c)
                    .ok()
                    .map(|bytes| bluedraft_core::build::sha256_hex(&bytes))
            })
            .collect::<Vec<_>>()
    });
    let mut observed_solve = false;
    let mut emit = |phase: &str, source: &Path, state: &str| {
        observed_solve |= phase == "solve";
        let Some(name) = source.file_name() else {
            return;
        };
        let at = now().as_millis() as u64;
        if phase != "lighting" && fs::copy(source, scratch.join(name)).is_err() {
            eprintln!("Could not snapshot {phase}");
            return;
        }
        let line = serde_json::json!({"phase":phase,"source":name.to_string_lossy(),"at":at,"state":state,
            "engine":env!("CARGO_PKG_VERSION"),
            "templateHash": if phase=="solve" { template.as_ref() } else { None },
            "checks": if phase == "solve" { checks.as_ref() } else { None }});
        if writeln!(pipe, "{line}").is_err() {
            eprintln!("Creation history unavailable for {phase}");
        }
    };
    let result = run_build_observed(spec, opts, &mut emit);
    if result.is_err() && !observed_solve && input.is_some() && fs::read(spec).ok() == input {
        if let Ok(solved) =
            bluedraft_core::hierarchy::solve_blueprint_tree_at_depth(spec, opts.max_depth)
        {
            if !solved.passed && fs::read(spec).ok() == input {
                let file = scratch.join("rejected-solve.json");
                if serde_json::to_vec(&solved).is_ok_and(|bytes| fs::write(&file, bytes).is_ok()) {
                    let line = serde_json::json!({"phase":"solve","source":"rejected-solve.json",
                        "at":now().as_millis() as u64, "state":"rejected", "engine":env!("CARGO_PKG_VERSION"), "checks": checks, "templateHash": template});
                    let _ = writeln!(pipe, "{line}");
                }
            }
        }
    }
    drop(pipe);
    if !worker.wait().is_ok_and(|status| status.success()) {
        eprintln!("Companion could not record all build steps");
    }
    let _ = fs::remove_dir_all(&scratch);
    result
}
