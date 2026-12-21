//! Persistence and CLI/MCP policy shared with Companion. Rendering and network
//! services are deliberately absent from both capture and replay.
mod audit;
mod contacts;
mod draft;
mod film;
pub use bluedraft_spatial::{photo, reference};
pub mod match_proxies;
pub mod project_pbr;
mod rolling;
mod surface;
mod tracked;
use crate::digest::sha256_hex;
use crate::plan::{DecisionDirection, MissingPiecesPlan};
use anyhow::{ensure, Context, Result};
pub use audit::{audit, audit_held_out, verify_extra, Audit};
pub use bluedraft_spatial::{interpret::*, video, Observations, Source, VERSION};
pub use draft::{emit_layout, emit_with_brain_plan, emit_with_options, emit_with_surface};
pub use match_proxies::{match_proxies, MatchProxiesReport};
pub use project_pbr::{project_pbr, ProjectPbrOptions, ProjectPbrReport};
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::Path,
};

/// Opt into capture-bound review by placing the report in the project’s
/// spatial/ directory. Explicit locations are also accepted for diagnostics.
pub fn project_report(spec: &Path) -> Option<std::path::PathBuf> {
    let dir = spec.parent()?.join("spatial");
    // An interrupted write must not silently opt the project out of review.
    ["observations.json", "decisions.json", "interpretation.json"]
        .iter()
        .any(|name| dir.join(name).symlink_metadata().is_ok())
        .then(|| dir.join("interpretation.json"))
}

fn read(path: &Path) -> Result<Vec<u8>> {
    let md = path
        .symlink_metadata()
        .with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        md.is_file() && md.len() < 16 * 1024 * 1024,
        "expected a regular spatial report under 16 MiB"
    );
    Ok(fs::read(path)?)
}

fn write(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let result = (|| {
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    Ok(result?)
}

fn lock(dir: &Path) -> Result<File> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(".spatial.lock"))?;
    file.try_lock().context("spatial review in progress")?;
    Ok(file)
}

fn generate(obs: &Observations, decisions: &Decisions) -> Result<Interpretation> {
    if let Some(origin) = &decisions.automatic {
        if let Some(m) = &origin.assembly {
            m.validate()?;
            ensure!(
                origin.projection.is_none()
                    && origin.method == "rolling_assembly_v1"
                    && obs.source == Source::Bundle
                    && obs.depth.is_none()
                    && decisions.marks.is_empty()
                    && origin.answers.len() <= 5
                    && m.tracks.len() == obs.frames.len()
                    && m.tracks
                        .iter()
                        .zip(&obs.frames)
                        .all(|(t, f)| f.time_ms == Some(t.time_ms) && m.size == f.size)
                    && origin.shape_digest
                        == sha256_hex(&serde_json::to_vec(&(
                            m,
                            &decisions.answers,
                            &origin.answers,
                            &origin.image_digest
                        ))?),
                "automatic review changed. Refit the original RGB views"
            );
        } else if let Some(m) = &origin.projection {
            m.validate()?;
            ensure!(
                origin.method == "tracked_surfaces_v1"
                    && obs.source != Source::Image
                    && obs.depth.is_none()
                    && decisions.marks.is_empty()
                    && origin.answers.len() <= 5
                    && origin.shape_digest
                        == sha256_hex(&serde_json::to_vec(&(
                            m,
                            &decisions.answers,
                            &origin.answers
                        ))?),
                "automatic review changed. Refit the capture"
            );
        } else if let Some(s) = &origin.shape {
            s.validate()?;
            let expected_digest = if let Some(td) = &origin.top_digest {
                sha256_hex(&serde_json::to_vec(&(
                    s,
                    &decisions.answers,
                    &origin.answers,
                    &origin.image_digest,
                    &origin.side_digest,
                    td,
                ))?)
            } else if let Some(sd) = &origin.side_digest {
                sha256_hex(&serde_json::to_vec(&(
                    s,
                    &decisions.answers,
                    &origin.answers,
                    &origin.image_digest,
                    sd,
                ))?)
            } else {
                sha256_hex(&serde_json::to_vec(&(
                    s,
                    &decisions.answers,
                    &origin.answers,
                    &origin.image_digest,
                ))?)
            };
            ensure!(
                origin.assembly.is_none()
                    && origin.projection.is_none()
                    && origin.method == "general_shape_v1"
                    && obs.source == Source::Image
                    && decisions.marks.is_empty()
                    && origin.answers.len() <= 5
                    && s.size == obs.frames[0].size
                    && origin.shape_digest == expected_digest,
                "automatic review changed. Recompute the shape proposal"
            );
        } else {
            ensure!(
            origin.method == "repeated_surface_v1"
                && origin.answers.len() <= 5
                && origin.shape_digest
                    == sha256_hex(&serde_json::to_vec(&(
                        &decisions.marks,
                        &decisions.answers,
                        &origin.answers
                    ))?),
            "automatic review changed. Recompute the proposal or use spatial mark for manual edits"
        );
        }
    }
    let revision = sha256_hex(&serde_json::to_vec(decisions)?);
    interpret(obs, decisions, revision)
}

pub fn capture(
    input: &Path,
    dir: &Path,
    subject: &str,
    width_mm: Option<f64>,
) -> Result<Interpretation> {
    let obs = bluedraft_spatial::intake::capture(input, subject, width_mm, sha256_hex)?;
    let raw = serde_json::to_vec_pretty(&obs)?;
    let id = sha256_hex(&raw);
    fs::create_dir_all(dir)?;
    let _lock = lock(dir)?;
    let evidence = dir.join("observations.json");
    let record = dir.join("decisions.json");
    let report = dir.join("interpretation.json");
    if evidence.try_exists()? {
        ensure!(
            read(&evidence)? == raw,
            "capture changed. Use a new output directory to preserve earlier decisions"
        );
        return load(&report);
    }
    ensure!(
        !record.try_exists()? && !report.try_exists()?,
        "spatial directory already contains review files"
    );
    let decisions = Decisions {
        schema: VERSION,
        evidence_id: id,
        answers: Default::default(),
        marks: vec![],
        automatic: None,
    };
    let result = generate(&obs, &decisions)?;
    write(&evidence, &raw)?;
    write(&record, &serde_json::to_vec_pretty(&decisions)?)?;
    write(&report, &serde_json::to_vec_pretty(&result)?)?;
    Ok(result)
}

fn replay(path: &Path) -> Result<(Observations, Decisions, Interpretation)> {
    ensure!(
        path.file_name().is_some_and(|s| s == "interpretation.json"),
        "expected interpretation.json"
    );
    replay_bytes(
        &read(&path.with_file_name("observations.json"))?,
        &read(&path.with_file_name("decisions.json"))?,
    )
}

fn replay_bytes(raw: &[u8], choices: &[u8]) -> Result<(Observations, Decisions, Interpretation)> {
    let obs = serde_json::from_slice(raw)?;
    let answers: Decisions = serde_json::from_slice(choices)?;
    ensure!(
        sha256_hex(raw) == answers.evidence_id,
        "capture mismatch. Decisions belong to other observations"
    );
    let report = generate(&obs, &answers)?;
    Ok((obs, answers, report))
}

fn check_derived(bytes: &[u8], report: &Interpretation) -> Result<()> {
    ensure!(
        bytes == serde_json::to_vec_pretty(report)?,
        "stale interpretation. Check decisions, then run bluedraft spatial replay"
    );
    Ok(())
}

/// Validate a bound archive without extracting it, executing geometry or
/// requiring the private source media. Use the same replay rules as preflight.
pub fn validate_binding(raw: &[u8], choices: &[u8], derived: &[u8], revision: &str) -> Result<()> {
    ensure!(
        [raw, choices, derived]
            .iter()
            .all(|b| b.len() < 16 * 1024 * 1024),
        "oversized spatial report"
    );
    let (_, _, report) = replay_bytes(raw, choices)?;
    check_derived(derived, &report)?;
    ensure!(
        report.ready && revision == report.revision,
        "spatial review changed. Re-emit the layout before packing"
    );
    Ok(())
}

fn load_evidence(path: &Path) -> Result<(Observations, Interpretation)> {
    let (obs, _, report) = replay(path)?;
    check_derived(&read(path)?, &report)?;
    Ok((obs, report))
}

/// Preflight never trusts a hand-edited ready flag or stale decisions.
pub fn load(path: &Path) -> Result<Interpretation> {
    Ok(load_evidence(path)?.1)
}

pub fn update(path: &Path, change: Option<(&str, &str, Decision)>) -> Result<Interpretation> {
    match change {
        Some((revision, claim, decision)) => update_batch(path, revision, &[(claim, decision)]),
        None => update_replay_only(path),
    }
}

fn update_replay_only(path: &Path) -> Result<Interpretation> {
    let _lock = lock(path.parent().context("missing report directory")?)?;
    let (obs, decisions, prior) = replay(path)?;
    let report = generate(&obs, &decisions)?;
    if report.revision != prior.revision {
        write(
            &path.with_file_name("decisions.json"),
            &serde_json::to_vec_pretty(&decisions)?,
        )?;
    }
    write(path, &serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

/// Atomically apply one or more claim decisions against a single review revision.
pub fn update_batch(
    path: &Path,
    revision: &str,
    changes: &[(&str, Decision)],
) -> Result<Interpretation> {
    let _lock = lock(path.parent().context("missing report directory")?)?;
    let (obs, mut decisions, prior) = replay(path)?;
    ensure!(
        prior.revision == revision,
        "review changed. Reload the current revision before deciding"
    );
    for (claim, decision) in changes {
        if decisions.answers.get(*claim) != Some(decision) {
            ensure!(
                decisions
                    .automatic
                    .as_ref()
                    .is_none_or(|a| a.assembly.is_none() && a.projection.is_none()),
                "start a fresh sequence review before changing its structural decisions"
            );
            decisions.automatic = None;
        }
        decisions.answers.insert((*claim).into(), decision.clone());
    }
    let report = generate(&obs, &decisions)?;
    if report.revision != prior.revision {
        write(
            &path.with_file_name("decisions.json"),
            &serde_json::to_vec_pretty(&decisions)?,
        )?;
    }
    write(path, &serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

/// Source identity is measured on the same working raster as the review.
fn matches_still(obs: &Observations, image: &Path) -> Result<()> {
    ensure!(obs.source == Source::Image, "marks require a still image");
    let actual = bluedraft_spatial::intake::still_signature(image, sha256_hex)?;
    ensure!(
        obs.frames[0].size == actual.0 && obs.frames[0].digest == actual.1,
        "image does not match this capture"
    );
    Ok(())
}
pub use bluedraft_spatial::propose::shape::SideFacing;
pub use bluedraft_spatial::propose::Answer;
use bluedraft_spatial::propose::{OptionSet, Receipt};
use std::collections::BTreeMap;

#[derive(serde::Serialize)]
pub struct Proposal {
    pub revision: String,
    pub proposal_id: String,
    pub image_digest: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_digest: Option<String>,
    #[serde(flatten)]
    pub options: Alternatives,
}
#[derive(serde::Serialize)]
#[serde(untagged)]
pub enum Alternatives {
    Still(OptionSet),
    Shape(bluedraft_spatial::propose::shape::Offer),
    Tracked(bluedraft_spatial::series::Offer),
    Rolling(bluedraft_spatial::rolling::Offer),
}
fn sequence(obs: &Observations, image: &Path) -> Result<Vec<image::GrayImage>> {
    let (check, frames) = bluedraft_spatial::intake::rasters(image, sha256_hex)?;
    ensure!(
        obs.depth.is_none()
            && obs.source == check.source
            && obs.frames.len() == check.frames.len()
            && obs
                .frames
                .iter()
                .zip(&check.frames)
                .all(|(a, b)| a.size == b.size && a.time_ms == b.time_ms && a.digest == b.digest),
        "capture frames or timestamps changed"
    );
    Ok(frames)
}
/// Recompute on the same RGB working image. The caller cannot inject
/// tool paths, marks, measurements or choices absent from this offer.
fn offer(
    obs: &Observations,
    r: &Interpretation,
    image: &Path,
    side: Option<&Path>,
    side_facing: SideFacing,
    top: Option<&Path>,
) -> Result<Proposal> {
    if obs.source != Source::Image {
        ensure!(
            side.is_none() && top.is_none(),
            "--side and --top are only supported for still-image captures"
        );
        ensure!(
            r.automatic.is_none()
                && r.claims
                    .iter()
                    .all(|c| !c.blocking || matches!(c.id.as_str(), "coverage" | "scale"))
                && r.claims.iter().all(|c| c
                    .decision
                    .as_ref()
                    .is_none_or(|d| d.choice != Choice::Proxy)),
            "use an unresolved RGB sequence without prior proxy choices"
        );
        let frames = sequence(obs, image)?;
        let relative = r.scale == Scale::Uncalibrated;
        let (options, image_digest) =
            match bluedraft_spatial::series::detect(obs, &frames, relative) {
                Ok(o) => (Alternatives::Tracked(o), r.evidence_id.clone()),
                Err(first)
                    if obs.source == Source::Bundle
                        && frames.len() >= 5
                        && frames[0].width().max(frames[0].height()) <= 512 =>
                {
                    let (rgb, id) =
                        bluedraft_spatial::intake::color_bundle(image, obs, sha256_hex)?;
                    let views = rgb
                        .iter()
                        .zip(&obs.frames)
                        .map(|(f, t)| bluedraft_spatial::rolling::View::new(f, t.time_ms.unwrap()))
                        .collect::<Vec<_>>();
                    let o = bluedraft_spatial::rolling::analyze(&views, relative)
                        .map_err(|e| anyhow::anyhow!("{first}. Rigid pass unresolved ({e})"))?;
                    (Alternatives::Rolling(o), id)
                }
                Err(e) => return Err(e),
            };
        let proposal_id = if matches!(&options, Alternatives::Rolling(_)) {
            sha256_hex(&serde_json::to_vec(&(
                &r.revision,
                &options,
                &image_digest,
            ))?)
        } else {
            sha256_hex(&serde_json::to_vec(&(&r.revision, &options))?)
        };
        return Ok(Proposal {
            revision: r.revision.clone(),
            proposal_id,
            image_digest,
            side_digest: None,
            top_digest: None,
            options,
        });
    }
    ensure!(
        r.marks.is_empty(),
        "use a fresh review to preserve existing marks"
    );
    let im = bluedraft_spatial::intake::working_image(image)?;
    let gray = im.to_luma8();
    ensure!(
        obs.frames[0].size == [gray.width(), gray.height()]
            && obs.frames[0].digest == sha256_hex(gray.as_raw()),
        "image does not match this capture"
    );
    let rgb = im.into_rgb8();
    let image_digest = sha256_hex(rgb.as_raw());
    let (side_rgb, side_digest) = if let Some(sp) = side {
        let s_rgb = bluedraft_spatial::intake::working_image(sp)?.into_rgb8();
        let raw_sd = sha256_hex(s_rgb.as_raw());
        let sd = match side_facing {
            SideFacing::Left => raw_sd,
            SideFacing::Right => format!("{raw_sd}:right"),
        };
        (Some(s_rgb), Some(sd))
    } else {
        (None, None)
    };
    let (top_rgb, top_digest) = if let Some(tp) = top {
        let t_rgb = bluedraft_spatial::intake::working_image(tp)?.into_rgb8();
        let td = sha256_hex(t_rgb.as_raw());
        (Some(t_rgb), Some(td))
    } else {
        (None, None)
    };
    let options = if side_rgb.is_some() || top_rgb.is_some() {
        Alternatives::Shape(bluedraft_spatial::propose::shape::detect_with_views(
            &gray,
            &rgb,
            side_rgb.as_ref(),
            side_facing,
            top_rgb.as_ref(),
            r,
        )?)
    } else {
        match bluedraft_spatial::propose::detect(&gray, &rgb, r) {
            Ok(o) => Alternatives::Still(o),
            Err(first) => match bluedraft_spatial::propose::shape::detect(&gray, &rgb, r) {
                Ok(s) => Alternatives::Shape(s),
                Err(second) => {
                    anyhow::bail!("{first}. General shape pass unresolved ({second})");
                }
            },
        }
    };
    let proposal_id = if let Some(ref td) = top_digest {
        sha256_hex(&serde_json::to_vec(&(
            &r.revision,
            &image_digest,
            &side_digest,
            td,
            &options,
        ))?)
    } else if let Some(ref sd) = side_digest {
        sha256_hex(&serde_json::to_vec(&(
            &r.revision,
            &image_digest,
            sd,
            &options,
        ))?)
    } else {
        sha256_hex(&serde_json::to_vec(&(
            &r.revision,
            &image_digest,
            &options,
        ))?)
    };
    Ok(Proposal {
        revision: r.revision.clone(),
        proposal_id,
        image_digest,
        side_digest,
        top_digest,
        options,
    })
}
pub fn propose(report: &Path, image: &Path) -> Result<Proposal> {
    propose_with_views(report, image, None, SideFacing::Left, None)
}
pub fn propose_with_side(report: &Path, image: &Path, side: Option<&Path>) -> Result<Proposal> {
    propose_with_views(report, image, side, SideFacing::Left, None)
}
pub fn propose_with_side_facing(
    report: &Path,
    image: &Path,
    side: Option<&Path>,
    side_facing: SideFacing,
) -> Result<Proposal> {
    propose_with_views(report, image, side, side_facing, None)
}
pub fn propose_with_views(
    report: &Path,
    image: &Path,
    side: Option<&Path>,
    side_facing: SideFacing,
    top: Option<&Path>,
) -> Result<Proposal> {
    let (obs, r) = load_evidence(report)?;
    offer(&obs, &r, image, side, side_facing, top)
}

pub fn choose(
    path: &Path,
    image: &Path,
    proposal_id: &str,
    answers: BTreeMap<String, Answer>,
) -> Result<Interpretation> {
    choose_with_views(path, image, None, SideFacing::Left, None, proposal_id, answers)
}

pub fn choose_with_side(
    path: &Path,
    image: &Path,
    side: Option<&Path>,
    proposal_id: &str,
    answers: BTreeMap<String, Answer>,
) -> Result<Interpretation> {
    choose_with_views(path, image, side, SideFacing::Left, None, proposal_id, answers)
}

pub fn choose_with_side_facing(
    path: &Path,
    image: &Path,
    side: Option<&Path>,
    side_facing: SideFacing,
    proposal_id: &str,
    answers: BTreeMap<String, Answer>,
) -> Result<Interpretation> {
    choose_with_views(path, image, side, side_facing, None, proposal_id, answers)
}

pub fn choose_with_views(
    path: &Path,
    image: &Path,
    side: Option<&Path>,
    side_facing: SideFacing,
    top: Option<&Path>,
    proposal_id: &str,
    answers: BTreeMap<String, Answer>,
) -> Result<Interpretation> {
    let _lock = lock(path.parent().context("missing report directory")?)?;
    let (obs, mut decisions, prior) = replay(path)?;
    check_derived(&read(path)?, &prior)?;
    let offer = offer(&obs, &prior, image, side, side_facing, top)?;
    ensure!(
        offer.proposal_id == proposal_id,
        "proposal changed. Inspect the current options"
    );
    let mut assembly = None;
    let mut shape = None;
    let projection = match &offer.options {
        Alternatives::Rolling(o) => {
            assembly = Some(o.resolve(&answers)?);
            decisions.answers.insert(
                "coverage".into(),
                Decision {
                    choice: Choice::AsSeen,
                    width_mm: None,
                },
            );
            None
        }
        Alternatives::Still(o) => {
            decisions.marks = o.resolve(&answers)?;
            None
        }
        Alternatives::Shape(o) => {
            shape = Some(o.resolve(&answers)?);
            None
        }
        Alternatives::Tracked(o) => {
            let fit = o.resolve(&answers)?;
            decisions.answers.insert(
                "coverage".into(),
                Decision {
                    choice: Choice::AsSeen,
                    width_mm: None,
                },
            );
            Some(fit)
        }
    };
    if answers.contains_key("relative") {
        decisions.answers.insert(
            "scale".into(),
            Decision {
                choice: Choice::RelativeOnly,
                width_mm: None,
            },
        );
    }
    if let Some(a) = answers.get("damage") {
        let choice = if *a == Answer::Yes {
            Choice::PreserveDamage
        } else {
            Choice::Intentional
        };
        decisions.answers.insert(
            "condition".into(),
            Decision {
                choice,
                width_mm: None,
            },
        );
    }
    decisions.automatic = Some(Receipt {
        method: if assembly.is_some() {
            "rolling_assembly_v1"
        } else if projection.is_some() {
            "tracked_surfaces_v1"
        } else if shape.is_some() {
            "general_shape_v1"
        } else {
            "repeated_surface_v1"
        }
        .into(),
        shape_digest: if let Some(m) = &assembly {
            sha256_hex(&serde_json::to_vec(&(
                m,
                &decisions.answers,
                &answers,
                &offer.image_digest,
            ))?)
        } else if let Some(m) = &projection {
            sha256_hex(&serde_json::to_vec(&(m, &decisions.answers, &answers))?)
        } else if let Some(s) = &shape {
            if let Some(ref td) = offer.top_digest {
                sha256_hex(&serde_json::to_vec(&(
                    s,
                    &decisions.answers,
                    &answers,
                    &offer.image_digest,
                    &offer.side_digest,
                    td,
                ))?)
            } else if let Some(ref sd) = offer.side_digest {
                sha256_hex(&serde_json::to_vec(&(
                    s,
                    &decisions.answers,
                    &answers,
                    &offer.image_digest,
                    sd,
                ))?)
            } else {
                sha256_hex(&serde_json::to_vec(&(
                    s,
                    &decisions.answers,
                    &answers,
                    &offer.image_digest,
                ))?)
            }
        } else {
            sha256_hex(&serde_json::to_vec(&(
                &decisions.marks,
                &decisions.answers,
                &answers,
            ))?)
        },
        assembly,
        projection,
        shape,
        proposal_id: offer.proposal_id,
        image_digest: offer.image_digest,
        side_digest: offer.side_digest,
        top_digest: offer.top_digest,
        answers,
    });
    let report = generate(&obs, &decisions)?;
    ensure!(report.ready, "prior review is unresolved");
    if let Some(size) = report.image_size {
        if report
            .automatic
            .as_ref()
            .is_none_or(|a| a.shape.is_none())
        {
            bluedraft_spatial::marks::fit(&report.marks, size)?;
        }
    }
    write(
        &path.with_file_name("decisions.json"),
        &serde_json::to_vec_pretty(&decisions)?,
    )?;
    write(path, &serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}
pub fn inspect_image(report: &Path, image: &Path) -> Result<Interpretation> {
    let (obs, result) = load_evidence(report)?;
    if obs.source != Source::Image {
        sequence(&obs, image)?;
        if let Some(origin) = result.automatic.as_ref().filter(|a| a.assembly.is_some()) {
            ensure!(
                bluedraft_spatial::intake::color_bundle(image, &obs, sha256_hex)?.1
                    == origin.image_digest,
                "source colors changed"
            );
        }
        return Ok(result);
    }
    matches_still(&obs, image)?;
    if let Some(origin) = &result.automatic {
        let rgb = bluedraft_spatial::intake::working_image(image)?.into_rgb8();
        ensure!(
            sha256_hex(rgb.as_raw()) == origin.image_digest,
            "source colors changed"
        );
    }
    Ok(result)
}
pub fn mark(path: &Path, revision: &str, image: &Path, marks: Vec<Mark>) -> Result<Interpretation> {
    let _lock = lock(path.parent().context("missing report directory")?)?;
    let (obs, mut decisions, prior) = replay(path)?;
    ensure!(
        prior.revision == revision,
        "review changed. Reload the current revision before marking"
    );
    matches_still(&obs, image)?;
    decisions.automatic = None;
    decisions.marks = marks;
    let result = generate(&obs, &decisions)?;
    if result.revision != prior.revision {
        write(
            &path.with_file_name("decisions.json"),
            &serde_json::to_vec_pretty(&decisions)?,
        )?;
    }
    write(path, &serde_json::to_vec_pretty(&result)?)?;
    Ok(result)
}

/// A capture-only plan answers whether an as-seen draft can start.
/// Explicit orthographic inputs still require the existing CAD checks.
pub fn apply_to_plan(plan: &mut MissingPiecesPlan, report: &Interpretation, capture_only: bool) {
    if capture_only {
        plan.missing_views.clear();
        plan.decision_directions
            .retain(|d| d.axis == "recursive_scope_depth");
        plan.readiness_notes.clear();
        plan.ready_to_sculpt = true;
    }
    plan.ready_to_sculpt &= report.ready;
    if capture_only {
        plan.measured_summary["units"] = serde_json::json!("mm");
        plan.measured_summary["width"] = serde_json::json!(report.width_mm);
    }
    plan.measured_summary["spatial"] = serde_json::json!({
        "revision":report.revision,"scale":report.scale,"width_mm":report.width_mm,
        "subject":report.subject,"claims":report.claims,"review_ranges":report.review_ranges,
        "keyframe_ms":report.keyframe_ms,"observed_joints":report.observed_joints,
    });
    for c in &report.claims {
        let intent = match c.decision.as_ref().map(|d| d.choice) {
            Some(Choice::PreserveDamage) => Some("Retain the observed damage. Compare the damaged outline and breaks with the capture before accepting the shape."),
            Some(Choice::Intentional) => Some("Keep the intentional asymmetry. Do not regularize the outline."),
            Some(Choice::RelativeOnly) => Some("Use relative proportions. All physical dimensions remain uncalibrated."),
            Some(Choice::AsSeen) => Some("Preserve the visible shape. Unseen details and mechanisms remain unverified."),
            Some(Choice::Proxy) => Some("Reserve this region as a proxy. Leave its details unknown."),
            _ => None,
        };
        if c.blocking || c.action == Action::PreserveUnknown || intent.is_some() {
            plan.decision_directions.push(DecisionDirection {
                axis: format!("spatial.{}", c.id),
                priority: if c.blocking { "high" } else { "advisory" }.into(),
                trigger_evidence: c.evidence.clone(),
                direction_for_ai: intent.unwrap_or(&c.message).to_owned(),
                impact_on_blueprint: vec![c.target.clone()],
            });
        }
    }
    plan.readiness_notes.push(
        if report.ready {
            "Spatial decisions resolved for this draft. Unobserved regions remain unknown."
        } else {
            "Resolve blocking spatial claims before making a detailed reconstruction."
        }
        .into(),
    );
}
