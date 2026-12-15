//! Zero-LLM Closed-Loop Parametric Auto-Fitter (`bluedraft fit-vars`).
//!
//! Optimizes declared scalar `[vars]` in a BlueDraft `.bp.toml` against one or
//! more reference images or 3D meshes (`front`, `side`, `top`, `back`, `left`,
//! `right`) directly in Rust:
//!   `patch vars -> solve_blueprint (reject infeasible in <1ms) -> compile Sculta
//!    -> pure-Rust ortho silhouette/edge/Chamfer diff (pre-cached references)`.
//!
//! Uses parallel multi-core coordinate pattern search + Hooke-Jeeves combined
//! extrapolation steps so 3–8 parameters converge in ~1–5 seconds with zero
//! LLM turns.
use anyhow::{bail, ensure, Context, Result};
use bluedraft_engine::dfm::{run_dfm_check, DfmOptions, DfmProcess};
use bluedraft_engine::diff::{diff_against_prepared, prepare_reference, EdgeDiffReport, PreparedReference};
use bluedraft_engine::mesh::OrthoView;
use bluedraft_engine::schema::{BlueprintSpec, Provenance, VarInput};
use bluedraft_engine::solve::{solve_blueprint, try_var_overrides, SolvedBlueprint};
use bluedraft_engine::verify_mech::verify_mechanics;
use bluedraft_project::bind_sculta;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct FitRef {
    pub view: OrthoView,
    pub path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct FitVarsOptions {
    pub refs: Vec<FitRef>,
    /// Optional explicit subset of variable names to optimize. Empty = auto-select
    /// all editable non-MEASURED numeric scalars in `[vars]`.
    pub vars: Vec<String>,
    /// Wall-clock search budget in seconds (default 15.0).
    pub budget_secs: f64,
    /// Hard upper bound on candidate geometry evaluations (default 96).
    pub max_evals: usize,
    /// Maximum relative excursion from initial value (default 0.45 => ±45%).
    pub max_delta_frac: f64,
    /// Raster resolution used during iterative search (default 384).
    pub search_size: u32,
    /// Raster resolution used for before/after verification & overlays (default 512).
    pub verify_size: u32,
    /// Early-stop threshold when mean silhouette IoU reaches this value and chamfer <= 1.2px.
    pub target_iou: f64,
    /// Optional directory for `before_<view>.png`, `after_<view>.png`, and `fit_report.json`.
    pub out_dir: Option<PathBuf>,
    /// When true and loss strictly improves, surgically write updated `[vars]` back to `<spec>`.
    pub commit: bool,
    /// Couple articulated CoM & tip-over stability (`verify_mech`) into the objective.
    pub balance: bool,
    /// Target minimum signed tip-over margin in mm when `balance == true` (default 4.0 mm).
    pub min_margin_mm: f64,
    /// Optional manufacturing DFM process penalty (`fdm | sla | mold | cnc`).
    pub dfm_process: Option<DfmProcess>,
}

impl Default for FitVarsOptions {
    fn default() -> Self {
        Self {
            refs: Vec::new(),
            vars: Vec::new(),
            budget_secs: 15.0,
            max_evals: 96,
            max_delta_frac: 0.45,
            search_size: 384,
            verify_size: 512,
            target_iou: 0.985,
            out_dir: None,
            commit: false,
            balance: false,
            min_margin_mm: 4.0,
            dfm_process: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewSummary {
    pub view: String,
    pub reference_path: String,
    pub silhouette_iou: f64,
    pub edge_f1_2px: f64,
    pub edge_f1_4px: f64,
    pub chamfer_px: f64,
    pub overlay_path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VarChange {
    pub before: f64,
    pub after: f64,
    pub delta: f64,
    pub pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitVarsReport {
    pub spec_path: String,
    pub blueprint_name: String,
    pub optimized_vars: Vec<String>,
    pub before_loss: f64,
    pub after_loss: f64,
    pub before_mean_iou: f64,
    pub after_mean_iou: f64,
    pub before_mean_edge_f1_4px: f64,
    pub after_mean_edge_f1_4px: f64,
    pub before_mean_chamfer_px: f64,
    pub after_mean_chamfer_px: f64,
    pub before_views: Vec<ViewSummary>,
    pub after_views: Vec<ViewSummary>,
    pub initial_vars: BTreeMap<String, f64>,
    pub best_vars: BTreeMap<String, f64>,
    pub changed_vars: BTreeMap<String, VarChange>,
    pub evaluations: usize,
    pub infeasible_rejected: usize,
    pub elapsed_ms: u64,
    pub committed: bool,
    pub improved: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_min_tip_margin_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_min_tip_margin_mm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before_total_mass_g: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after_total_mass_g: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance_target_margin_mm: Option<f64>,
}

#[derive(Debug, Clone)]
struct ParamMeta {
    name: String,
    initial: f64,
    lo: f64,
    hi: f64,
}

struct ScratchDir(PathBuf);
impl ScratchDir {
    fn new() -> Result<Self> {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bd-fitvars-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}
impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone)]
enum GeometrySource {
    Layout,
    ExplicitSculta {
        base_dir: PathBuf,
        root_source: String,
        preamble: String,
    },
}

fn prepare_geometry_source(spec: &BlueprintSpec, spec_dir: &Path) -> Result<GeometrySource> {
    if spec.layout.is_some() {
        return Ok(GeometrySource::Layout);
    }
    let build = spec
        .build
        .as_ref()
        .context("fit-vars requires either [layout] or [build].root_sculta")?;
    let root_rel = build
        .root_sculta
        .as_ref()
        .context("fit-vars requires [layout] or [build].root_sculta")?;
    let root_path = spec_dir.join(root_rel);
    let root_source = fs::read_to_string(&root_path)
        .with_context(|| format!("reading root sculta {}", root_path.display()))?;
    let mut preamble = String::new();
    for lib in &build.geometry_libraries {
        let lp = spec_dir.join(lib);
        let content = fs::read_to_string(&lp)
            .with_context(|| format!("reading geometry library {}", lp.display()))?;
        preamble.push_str(&content);
        preamble.push('\n');
    }
    Ok(GeometrySource::ExplicitSculta {
        base_dir: spec_dir.to_path_buf(),
        root_source,
        preamble,
    })
}

fn discover_params(
    spec: &BlueprintSpec,
    requested: &[String],
    max_delta_frac: f64,
) -> Result<Vec<ParamMeta>> {
    let solved = solve_blueprint(spec)?;
    let spatial_bound = spec
        .layout
        .as_ref()
        .and_then(|l| l.spatial_revision.as_ref())
        .is_some();

    let extract_scalar = |name: &str, input: &VarInput, explicit: bool| -> Option<(f64, Option<f64>, Option<f64>)> {
        match input {
            VarInput::Number(v) => Some((*v, None, None)),
            VarInput::Detailed(d) => {
                if !explicit && d.provenance == Provenance::Measured {
                    return None;
                }
                if let Some(init) = d.initial {
                    Some((init, d.min, d.max))
                } else if let Some(expr) = &d.expr {
                    let trimmed = expr.trim();
                    trimmed.parse::<f64>().ok().map(|v| (v, d.min, d.max))
                } else {
                    None
                }
            }
            VarInput::Expr(expr) => {
                // Only treat as editable scalar if it is a pure numeric literal or explicitly requested
                let trimmed = expr.trim();
                if let Ok(v) = trimmed.parse::<f64>() {
                    Some((v, None, None))
                } else if explicit {
                    solved.vars.get(name).copied().map(|v| (v, None, None))
                } else {
                    None
                }
            }
        }
    };

    let mut params = Vec::new();
    let names: Vec<String> = if requested.is_empty() {
        spec.vars.keys().cloned().collect()
    } else {
        requested.to_vec()
    };
    let explicit = !requested.is_empty();

    for name in names {
        let input = spec
            .vars
            .get(&name)
            .with_context(|| format!("variable {name:?} not found in [vars]"))?;
        if !explicit && spatial_bound && name == "span" {
            // Preserve spatial review span anchor unless explicitly requested.
            continue;
        }
        let Some((val, d_min, d_max)) = extract_scalar(&name, input, explicit) else {
            if explicit {
                bail!("variable {name:?} is not a numeric scalar in [vars]");
            }
            continue;
        };
        if !val.is_finite() {
            continue;
        }
        let mag = val.abs().max(1e-3);
        let default_lo = if val > 0.0 {
            (val * (1.0 - max_delta_frac)).max(1e-5)
        } else {
            val - mag * max_delta_frac
        };
        let default_hi = if val > 0.0 {
            val * (1.0 + max_delta_frac)
        } else {
            val + mag * max_delta_frac
        };
        // When a VarDetail explicitly declares `min` / `max`, honor those legal
        // physical bounds directly instead of crushing them to `±max_delta_frac`
        // (e.g. an inferred `depth_ratio = { initial=0.45, min=0.08, max=2.4 }`).
        let lo = d_min.unwrap_or(default_lo);
        let hi = d_max.unwrap_or(default_hi);
        if hi <= lo + 1e-9 {
            continue;
        }
        params.push(ParamMeta {
            name,
            initial: val.clamp(lo, hi),
            lo,
            hi,
        });
    }
    ensure!(
        !params.is_empty(),
        "no editable scalar variables found in [vars] for fit-vars"
    );
    Ok(params)
}

fn patch_spec_vars(base: &BlueprintSpec, values: &BTreeMap<String, f64>) -> Result<BlueprintSpec> {
    let mut spec = base.clone();
    for (k, &v) in values {
        if let Some(slot) = spec.vars.get_mut(k) {
            match slot {
                VarInput::Number(n) => *n = v,
                VarInput::Expr(s) => *s = format!("{v:.8}"),
                VarInput::Detailed(d) => {
                    if d.initial.is_some() {
                        d.initial = Some(v);
                    } else {
                        d.expr = Some(format!("{v:.8}"));
                    }
                }
            }
        }
    }
    Ok(spec)
}

fn compile_candidate_glb(
    spec: &BlueprintSpec,
    geom: &GeometrySource,
    scratch: &Path,
    tag: usize,
) -> Result<Option<(PathBuf, SolvedBlueprint)>> {
    let solved = match solve_blueprint(spec) {
        Ok(s) if s.passed => s,
        _ => return Ok(None),
    };
    let sculta_src = match geom {
        GeometrySource::Layout => {
            let layout = spec.layout.as_ref().context("missing [layout]")?;
            let Ok(asm) = layout.compile(spec, &solved.vars) else {
                return Ok(None);
            };
            asm.sculta
        }
        GeometrySource::ExplicitSculta {
            root_source,
            preamble,
            ..
        } => {
            let bound = match bind_sculta(root_source, &solved) {
                Ok(b) => b,
                Err(_) => return Ok(None),
            };
            if preamble.is_empty() {
                bound
            } else {
                format!("{preamble}\n{bound}")
            }
        }
    };

    let sc_path = scratch.join(format!("cand_{tag}.sculta"));
    let glb_path = scratch.join(format!("cand_{tag}.glb"));
    fs::write(&sc_path, &sculta_src)?;
    let mut cmd = Command::new("sculta");
    if let GeometrySource::ExplicitSculta { base_dir, .. } = geom {
        cmd.current_dir(base_dir);
    }
    let out = cmd
        .arg("eval")
        .arg("--strict")
        .arg("--scene")
        .arg("--out")
        .arg(&glb_path)
        .arg(&sc_path)
        .output()
        .context("failed to invoke sculta")?;
    let _ = fs::remove_file(&sc_path);
    if !out.status.success() || !glb_path.exists() {
        let _ = fs::remove_file(&glb_path);
        return Ok(None);
    }
    Ok(Some((glb_path, solved)))
}

#[derive(Clone)]
struct EvalOutcome {
    loss: f64,
    mean_iou: f64,
    mean_chamfer: f64,
    reports: Vec<EdgeDiffReport>,
    min_tip_margin_mm: Option<f64>,
    total_mass_g: Option<f64>,
}

#[derive(Clone, Copy)]
struct PhysicsObjective {
    balance: bool,
    min_margin_mm: f64,
    dfm_process: Option<DfmProcess>,
}

fn compute_loss(reports: &[EdgeDiffReport]) -> (f64, f64, f64) {
    if reports.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let n = reports.len() as f64;
    let mut loss_sum = 0.0;
    let mut iou_sum = 0.0;
    let mut chamfer_sum = 0.0;
    for r in reports {
        let res = r.resolution.max(1) as f64;
        let view_loss = 3.6 * (1.0 - r.silhouette_iou)
            + 0.75 * (1.0 - r.edge_f1_4px)
            + 0.35 * (1.0 - r.edge_f1_2px)
            + 2.0 * (r.chamfer_px / res).min(1.0);
        loss_sum += view_loss;
        iou_sum += r.silhouette_iou;
        chamfer_sum += r.chamfer_px;
    }
    (loss_sum / n, iou_sum / n, chamfer_sum / n)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_candidate(
    base_spec: &BlueprintSpec,
    geom: &GeometrySource,
    prepared_refs: &[PreparedReference],
    spatial_report: Option<&Path>,
    physics: PhysicsObjective,
    initial_vars: &BTreeMap<String, f64>,
    values: &BTreeMap<String, f64>,
    scratch: &Path,
    tag: usize,
    overlays: Option<(&Path, &str)>,
) -> Result<Option<EvalOutcome>> {
    let spec = patch_spec_vars(base_spec, values)?;
    let Some((glb_path, solved)) = compile_candidate_glb(&spec, geom, scratch, tag)? else {
        return Ok(None);
    };
    if let Some(rep_path) = spatial_report {
        let audit_ok = bluedraft_engine::spatial::audit(rep_path, &spec, &glb_path)
            .map(|a| a.passed)
            .unwrap_or(false);
        if !audit_ok {
            let _ = fs::remove_file(&glb_path);
            return Ok(None);
        }
    }
    let mut reports = Vec::with_capacity(prepared_refs.len());
    for pref in prepared_refs {
        let overlay_path = overlays.map(|(dir, prefix)| {
            dir.join(format!(
                "{prefix}_{:?}.png",
                pref.view
            )
            .to_lowercase())
        });
        let rep = diff_against_prepared(
            pref,
            &glb_path,
            0.85,
            None,
            overlay_path.as_deref(),
        )?;
        reports.push(rep);
    }

    let mut min_tip_margin_mm = None;
    let mut total_mass_g = None;
    let mut extra_penalty = 0.0;
    if physics.balance {
        match verify_mechanics(&glb_path, &solved, physics.min_margin_mm) {
            Ok(mech) => {
                min_tip_margin_mm = Some(mech.min_tip_margin_mm);
                total_mass_g = Some(mech.total_mass_g);
                let shortfall = (physics.min_margin_mm - mech.min_tip_margin_mm).max(0.0);
                if shortfall > 0.0 {
                    extra_penalty += shortfall * 0.45
                        + if mech.min_tip_margin_mm < 0.0 { 2.5 } else { 0.0 };
                }
            }
            Err(_) => {
                let _ = fs::remove_file(&glb_path);
                return Ok(None);
            }
        }
    }
    if let Some(proc) = physics.dfm_process {
        let dfm_opts = DfmOptions {
            process: proc,
            ..DfmOptions::default()
        };
        if let Ok(dfm) = run_dfm_check(&glb_path, &solved, &dfm_opts) {
            extra_penalty += dfm.p0_count as f64 * 0.60 + dfm.p1_count as f64 * 0.10;
        }
    }
    let _ = fs::remove_file(&glb_path);

    let (view_loss, mean_iou, mean_chamfer) = compute_loss(&reports);
    // In pure physics-healing mode (no image refs), add a gentle L2 regularizer so the solver
    // prefers the smallest geometric modification that achieves the target stability margin.
    let drift_reg = if prepared_refs.is_empty() && !values.is_empty() {
        let mut s = 0.0;
        for (k, &v) in values {
            if let Some(&v0) = initial_vars.get(k) {
                let rel = (v - v0) / v0.abs().max(1e-3);
                s += rel * rel;
            }
        }
        0.04 * (s / values.len() as f64).sqrt()
    } else {
        0.0
    };
    Ok(Some(EvalOutcome {
        loss: view_loss + extra_penalty + drift_reg,
        mean_iou,
        mean_chamfer,
        reports,
        min_tip_margin_mm,
        total_mass_g,
    }))
}

/// Surgically update numeric literals inside `[vars]` while preserving user
/// comments and formatting. Falls back to canonical TOML serialization only if
/// a variable cannot be patched in place.
fn commit_vars_to_spec(spec_path: &Path, base_spec: &BlueprintSpec, best: &BTreeMap<String, f64>) -> Result<()> {
    let raw = fs::read_to_string(spec_path)?;
    let mut lines: Vec<String> = raw.lines().map(String::from).collect();
    let mut in_vars = false;
    let mut patched_keys = BTreeMap::<String, bool>::new();
    for k in best.keys() {
        patched_keys.insert(k.clone(), false);
    }

    for line in &mut lines {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_vars = trimmed == "[vars]";
            continue;
        }
        if !in_vars || trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((lhs, rhs)) = line.split_once('=') else {
            continue;
        };
        let key = lhs.trim();
        if let Some(&val) = best.get(key) {
            let comment = rhs
                .find('#')
                .map(|i| format!(" {}", rhs[i..].trim()))
                .unwrap_or_default();
            let rhs_val = rhs.split('#').next().unwrap_or("").trim();
            // Surgically replace scalar numbers, numeric strings, OR `initial=...` inside inline tables.
            let key_owned = key.to_string();
            if rhs_val.starts_with('{') {
                if let Some(pos) = rhs_val.find("initial") {
                    let after = &rhs_val[pos + "initial".len()..];
                    if let Some(eq) = after.find('=') {
                        let val_start = pos + "initial".len() + eq + 1;
                        let tail = &rhs_val[val_start..];
                        let val_end = tail
                            .find([',', '}'])
                            .map(|i| val_start + i)
                            .unwrap_or(rhs_val.len());
                        let mut updated = String::new();
                        updated.push_str(&rhs_val[..val_start]);
                        updated.push_str(&format!("{val:.6}"));
                        updated.push_str(&rhs_val[val_end..]);
                        *line = format!("{lhs}= {updated}{comment}");
                        patched_keys.insert(key_owned, true);
                    }
                }
            } else {
                let formatted = if rhs_val.starts_with('"') {
                    format!("\"{val:.6}\"")
                } else {
                    format!("{val:.6}")
                };
                let new_line = format!("{lhs}= {formatted}{comment}");
                *line = new_line;
                patched_keys.insert(key_owned, true);
            }
        }
    }

    let all_surgical = patched_keys.values().all(|&ok| ok);
    let final_text = if all_surgical {
        let mut s = lines.join("\n");
        if raw.ends_with('\n') {
            s.push('\n');
        }
        // Validate surgical edit parses and passes solve_blueprint before touching disk.
        let check_spec: BlueprintSpec = toml::from_str(&s)?;
        let solved = solve_blueprint(&check_spec)?;
        ensure!(solved.passed, "surgically patched spec failed constraints");
        s
    } else {
        let (_, patched_spec) = try_var_overrides(base_spec, best)?;
        let solved = solve_blueprint(&patched_spec)?;
        ensure!(solved.passed, "patched spec failed constraints");
        toml::to_string_pretty(&patched_spec)?
    };
    fs::write(spec_path, final_text)?;
    Ok(())
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn summarize_views(reports: &[EdgeDiffReport]) -> Vec<ViewSummary> {
    reports
        .iter()
        .map(|r| ViewSummary {
            view: r.view.clone(),
            reference_path: r.reference_path.clone(),
            silhouette_iou: r.silhouette_iou,
            edge_f1_2px: r.edge_f1_2px,
            edge_f1_4px: r.edge_f1_4px,
            chamfer_px: r.chamfer_px,
            overlay_path: r.overlay_path.clone(),
        })
        .collect()
}

pub fn run_fit_vars(spec_path: &Path, opts: &FitVarsOptions) -> Result<FitVarsReport> {
    let t0 = Instant::now();
    ensure!(
        !opts.refs.is_empty() || opts.balance || opts.dfm_process.is_some(),
        "supply at least one reference view (--ref <view>=<path>), --balance, or --dfm"
    );
    let physics = PhysicsObjective {
        balance: opts.balance,
        min_margin_mm: opts.min_margin_mm,
        dfm_process: opts.dfm_process,
    };
    let spec_abs = fs::canonicalize(spec_path).unwrap_or_else(|_| spec_path.to_path_buf());
    let spec_dir = spec_abs
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let raw_spec = fs::read_to_string(&spec_abs)
        .with_context(|| format!("reading blueprint {}", spec_abs.display()))?;
    let base_spec: BlueprintSpec =
        toml::from_str(&raw_spec).with_context(|| format!("parsing {}", spec_abs.display()))?;

    let geom = prepare_geometry_source(&base_spec, &spec_dir)?;
    let spatial_report = base_spec
        .layout
        .as_ref()
        .and_then(|l| l.spatial_revision.as_ref())
        .and_then(|_| bluedraft_engine::spatial::project_report(&spec_abs));
    let params = discover_params(&base_spec, &opts.vars, opts.max_delta_frac)?;
    let scale_from_meters = 1.0 / base_spec.meta.units.to_meters();

    let search_refs: Vec<PreparedReference> = opts
        .refs
        .iter()
        .map(|r| prepare_reference(&r.path, r.view, opts.search_size, None, scale_from_meters))
        .collect::<Result<_>>()?;
    let verify_refs: Vec<PreparedReference> = if opts.verify_size == opts.search_size {
        Vec::new()
    } else {
        opts.refs
            .iter()
            .map(|r| prepare_reference(&r.path, r.view, opts.verify_size, None, scale_from_meters))
            .collect::<Result<_>>()?
    };

    if let Some(dir) = &opts.out_dir {
        fs::create_dir_all(dir)?;
    }
    let scratch = ScratchDir::new()?;
    let eval_seq = AtomicUsize::new(1);

    let mut initial_vars = BTreeMap::new();
    for p in &params {
        initial_vars.insert(p.name.clone(), p.initial);
    }

    // Baseline verification (and optional before overlays).
    let active_verify_refs = if verify_refs.is_empty() {
        &search_refs[..]
    } else {
        &verify_refs[..]
    };
    let before_verify = evaluate_candidate(
        &base_spec,
        &geom,
        active_verify_refs,
        spatial_report.as_deref(),
        physics,
        &initial_vars,
        &initial_vars,
        &scratch.0,
        0,
        opts.out_dir.as_deref().map(|d| (d, "before")),
    )?
    .context("baseline blueprint failed to solve or compile")?;

    let mut best_vars = initial_vars.clone();
    let mut best_eval = if verify_refs.is_empty() {
        before_verify.clone()
    } else {
        evaluate_candidate(
            &base_spec,
            &geom,
            &search_refs,
            spatial_report.as_deref(),
            physics,
            &initial_vars,
            &initial_vars,
            &scratch.0,
            eval_seq.fetch_add(1, Ordering::Relaxed),
            None,
        )?
        .context("baseline search evaluation failed")?
    };

    let converged = |ev: &EvalOutcome| -> bool {
        let balance_ok = !physics.balance
            || ev.min_tip_margin_mm.is_some_and(|m| m >= physics.min_margin_mm);
        if search_refs.is_empty() {
            false
        } else {
            balance_ok && ev.mean_iou >= opts.target_iou && ev.mean_chamfer <= 1.2
        }
    };

    let mut evaluations = 1usize;
    let mut infeasible_rejected = 0usize;
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8);

    // Phase 1: Coarse-to-fine parallel coordinate + uniform-scale pattern search.
    // Uniform-scale moves break diagonal coupling valleys across multi-view projections
    // (e.g., scaling H, D, and feature sizes together while a measured W stays fixed).
    let step_schedule = [0.24_f64, 0.12, 0.06, 0.03];
    'outer: for &raw_frac in &step_schedule {
        let frac = raw_frac.min(opts.max_delta_frac);
        for _round in 0..3 {
            if t0.elapsed().as_secs_f64() >= opts.budget_secs * 0.55
                || evaluations >= opts.max_evals / 2
                || converged(&best_eval)
            {
                break 'outer;
            }

            // Build all ±frac coordinate probes PLUS ±frac uniform-scale probes across all active vars.
            let mut probes: Vec<(Option<usize>, f64, BTreeMap<String, f64>)> = Vec::new();
            for (pi, p) in params.iter().enumerate() {
                let cur = best_vars[&p.name];
                let range_step = (p.hi - p.lo) * frac * 0.45;
                let step = (cur.abs().max(p.initial.abs()).max(1e-3) * frac).max(range_step);
                for dir in [1.0_f64, -1.0_f64] {
                    let cand = (cur + dir * step).clamp(p.lo, p.hi);
                    if (cand - cur).abs() < 1e-9 {
                        continue;
                    }
                    let mut map = best_vars.clone();
                    map.insert(p.name.clone(), cand);
                    probes.push((Some(pi), cand, map));
                }
            }
            if params.len() >= 2 {
                for dir in [1.0_f64, -1.0_f64] {
                    let mut map = best_vars.clone();
                    let mut moved = false;
                    for p in &params {
                        let cur = best_vars[&p.name];
                        let step = cur.abs().max(p.initial.abs()).max(1e-3) * frac;
                        let cand = (cur + dir * step).clamp(p.lo, p.hi);
                        if (cand - cur).abs() > 1e-9 {
                            moved = true;
                        }
                        map.insert(p.name.clone(), cand);
                    }
                    if moved {
                        probes.push((None, dir, map));
                    }
                }
            }
            if probes.is_empty() {
                break;
            }
            let remaining = opts.max_evals.saturating_sub(evaluations);
            probes.truncate(remaining);

            // Evaluate probes in parallel chunks capped at `max_threads`.
            let mut results: Vec<(Option<usize>, f64, BTreeMap<String, f64>, Option<EvalOutcome>)> =
                Vec::with_capacity(probes.len());
            for chunk in probes.chunks(max_threads) {
                if t0.elapsed().as_secs_f64() >= opts.budget_secs {
                    break;
                }
                let batch_out: Vec<_> = std::thread::scope(|s| {
                    let handles: Vec<_> = chunk
                        .iter()
                        .map(|(pi, val, map)| {
                            let tag = eval_seq.fetch_add(1, Ordering::Relaxed);
                            let base_ref = &base_spec;
                            let geom_ref = &geom;
                            let refs_ref = &search_refs;
                            let sp_ref = spatial_report.as_deref();
                            let init_ref = &initial_vars;
                            let scratch_ref = &scratch.0;
                            let pi = *pi;
                            let val = *val;
                            s.spawn(move || {
                                let res = evaluate_candidate(
                                    base_ref,
                                    geom_ref,
                                    refs_ref,
                                    sp_ref,
                                    physics,
                                    init_ref,
                                    map,
                                    scratch_ref,
                                    tag,
                                    None,
                                )
                                .ok()
                                .flatten();
                                (pi, val, map.clone(), res)
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                results.extend(batch_out);
            }

            evaluations += results.len();
            let mut per_param_best: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
            let mut best_single: Option<(BTreeMap<String, f64>, EvalOutcome)> = None;

            for (pi_opt, val, map, out_opt) in results {
                let Some(out) = out_opt else {
                    infeasible_rejected += 1;
                    continue;
                };
                if out.loss + 1e-5 < best_eval.loss {
                    if let Some(pi) = pi_opt {
                        let entry = per_param_best.entry(pi).or_insert((val, out.loss));
                        if out.loss < entry.1 {
                            *entry = (val, out.loss);
                        }
                    }
                    if best_single
                        .as_ref()
                        .is_none_or(|(_, cur)| out.loss < cur.loss)
                    {
                        best_single = Some((map, out));
                    }
                }
            }

            // If >= 2 variables individually improved, try Hooke-Jeeves joint pattern moves (1.0x and 1.5x).
            let mut best_move = best_single;
            if per_param_best.len() >= 2
                && evaluations < opts.max_evals
                && t0.elapsed().as_secs_f64() < opts.budget_secs
            {
                let mut joint_probes = Vec::new();
                for mult in [1.0_f64, 1.5_f64] {
                    let mut map = best_vars.clone();
                    for (&pi, &(val, _)) in &per_param_best {
                        let p = &params[pi];
                        let cur = best_vars[&p.name];
                        let target = (cur + (val - cur) * mult).clamp(p.lo, p.hi);
                        map.insert(p.name.clone(), target);
                    }
                    joint_probes.push(map);
                }
                let joint_res: Vec<_> = std::thread::scope(|s| {
                    let handles: Vec<_> = joint_probes
                        .into_iter()
                        .map(|map| {
                            let tag = eval_seq.fetch_add(1, Ordering::Relaxed);
                            let base_ref = &base_spec;
                            let geom_ref = &geom;
                            let refs_ref = &search_refs;
                            let sp_ref = spatial_report.as_deref();
                            let init_ref = &initial_vars;
                            let scratch_ref = &scratch.0;
                            s.spawn(move || {
                                let res = evaluate_candidate(
                                    base_ref,
                                    geom_ref,
                                    refs_ref,
                                    sp_ref,
                                    physics,
                                    init_ref,
                                    &map,
                                    scratch_ref,
                                    tag,
                                    None,
                                )
                                .ok()
                                .flatten();
                                (map, res)
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                evaluations += joint_res.len();
                for (map, out_opt) in joint_res {
                    let Some(out) = out_opt else {
                        infeasible_rejected += 1;
                        continue;
                    };
                    if best_move
                        .as_ref()
                        .is_none_or(|(_, cur)| out.loss < cur.loss)
                    {
                        best_move = Some((map, out));
                    }
                }
            }

            if let Some((next_vars, next_eval)) = best_move {
                if next_eval.loss + 1e-4 < best_eval.loss {
                    best_vars = next_vars;
                    best_eval = next_eval;
                    continue;
                }
            }
            break;
        }
    }

    // Phase 2: Bounded Nelder-Mead Simplex refinement to glide along coupled
    // multi-view ridges and polish sub-millimetre proportions.
    let dim = params.len();
    if dim >= 2
        && evaluations + dim + 2 <= opts.max_evals
        && t0.elapsed().as_secs_f64() < opts.budget_secs
        && !converged(&best_eval)
    {
        let vec_to_map = |v: &[f64]| -> BTreeMap<String, f64> {
            params
                .iter()
                .enumerate()
                .map(|(i, p)| (p.name.clone(), v[i].clamp(p.lo, p.hi)))
                .collect()
        };
        let clamp_vec = |v: &mut [f64]| {
            for (i, p) in params.iter().enumerate() {
                v[i] = v[i].clamp(p.lo, p.hi);
            }
        };
        let x0: Vec<f64> = params.iter().map(|p| best_vars[&p.name]).collect();
        let mut init_verts: Vec<Vec<f64>> = Vec::with_capacity(dim);
        for (i, p) in params.iter().enumerate() {
            let mut v = x0.clone();
            let step = (p.hi - p.lo) * 0.08;
            let cand = if v[i] + step <= p.hi {
                v[i] + step
            } else {
                (v[i] - step).max(p.lo)
            };
            v[i] = cand;
            init_verts.push(v);
        }
        // Build initial simplex vertices in parallel.
        let init_evals: Vec<(Vec<f64>, Option<EvalOutcome>)> = std::thread::scope(|s| {
            let handles: Vec<_> = init_verts
                .into_iter()
                .map(|v| {
                    let map = vec_to_map(&v);
                    let tag = eval_seq.fetch_add(1, Ordering::Relaxed);
                    let base_ref = &base_spec;
                    let geom_ref = &geom;
                    let refs_ref = &search_refs;
                    let sp_ref = spatial_report.as_deref();
                    let init_ref = &initial_vars;
                    let scratch_ref = &scratch.0;
                    s.spawn(move || {
                        let res = evaluate_candidate(
                            base_ref,
                            geom_ref,
                            refs_ref,
                            sp_ref,
                            physics,
                            init_ref,
                            &map,
                            scratch_ref,
                            tag,
                            None,
                        )
                        .ok()
                        .flatten();
                        (v, res)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        evaluations += init_evals.len();
        let mut simplex: Vec<(Vec<f64>, f64)> = vec![(x0, best_eval.loss)];
        for (v, out_opt) in init_evals {
            if let Some(out) = out_opt {
                if out.loss < best_eval.loss {
                    best_vars = vec_to_map(&v);
                    best_eval = out.clone();
                }
                simplex.push((v, out.loss));
            } else {
                infeasible_rejected += 1;
            }
        }

        let eval_one = |v: &[f64],
                            evals: &mut usize,
                            infeas: &mut usize,
                            b_vars: &mut BTreeMap<String, f64>,
                            b_eval: &mut EvalOutcome|
         -> f64 {
            let map = vec_to_map(v);
            let tag = eval_seq.fetch_add(1, Ordering::Relaxed);
            *evals += 1;
            match evaluate_candidate(
                &base_spec,
                &geom,
                &search_refs,
                spatial_report.as_deref(),
                physics,
                &initial_vars,
                &map,
                &scratch.0,
                tag,
                None,
            )
            .ok()
            .flatten()
            {
                Some(out) => {
                    let l = out.loss;
                    if l < b_eval.loss {
                        *b_vars = map;
                        *b_eval = out;
                    }
                    l
                }
                None => {
                    *infeas += 1;
                    1e9
                }
            }
        };

        while simplex.len() == dim + 1
            && evaluations < opts.max_evals
            && t0.elapsed().as_secs_f64() < opts.budget_secs
            && !converged(&best_eval)
        {
            simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
            let spread = simplex[dim].1 - simplex[0].1;
            if spread < 1e-4 {
                break;
            }
            let mut centroid = vec![0.0; dim];
            for (v, _) in &simplex[..dim] {
                for j in 0..dim {
                    centroid[j] += v[j];
                }
            }
            for c in &mut centroid {
                *c /= dim as f64;
            }
            let worst = simplex[dim].0.clone();
            let worst_f = simplex[dim].1;
            let second_worst_f = simplex[dim - 1].1;
            let best_f = simplex[0].1;

            // Reflection
            let mut xr: Vec<f64> = (0..dim).map(|j| centroid[j] + (centroid[j] - worst[j])).collect();
            clamp_vec(&mut xr);
            let fr = eval_one(
                &xr,
                &mut evaluations,
                &mut infeasible_rejected,
                &mut best_vars,
                &mut best_eval,
            );
            if fr < best_f && evaluations < opts.max_evals {
                // Expansion
                let mut xe: Vec<f64> = (0..dim)
                    .map(|j| centroid[j] + 2.0 * (xr[j] - centroid[j]))
                    .collect();
                clamp_vec(&mut xe);
                let fe = eval_one(
                    &xe,
                    &mut evaluations,
                    &mut infeasible_rejected,
                    &mut best_vars,
                    &mut best_eval,
                );
                if fe < fr {
                    simplex[dim] = (xe, fe);
                } else {
                    simplex[dim] = (xr, fr);
                }
            } else if fr < second_worst_f {
                simplex[dim] = (xr, fr);
            } else if evaluations < opts.max_evals {
                // Contraction (outside if fr < worst_f, else inside)
                let mut xc: Vec<f64> = if fr < worst_f {
                    (0..dim)
                        .map(|j| centroid[j] + 0.5 * (xr[j] - centroid[j]))
                        .collect()
                } else {
                    (0..dim)
                        .map(|j| centroid[j] + 0.5 * (worst[j] - centroid[j]))
                        .collect()
                };
                clamp_vec(&mut xc);
                let fc = eval_one(
                    &xc,
                    &mut evaluations,
                    &mut infeasible_rejected,
                    &mut best_vars,
                    &mut best_eval,
                );
                if fc < fr.min(worst_f) {
                    simplex[dim] = (xc, fc);
                } else {
                    // Shrink simplex toward best vertex
                    let x_best = simplex[0].0.clone();
                    for k in 1..=dim {
                        if evaluations >= opts.max_evals
                            || t0.elapsed().as_secs_f64() >= opts.budget_secs
                        {
                            break;
                        }
                        for j in 0..dim {
                            simplex[k].0[j] = x_best[j] + 0.5 * (simplex[k].0[j] - x_best[j]);
                        }
                        clamp_vec(&mut simplex[k].0);
                        let v_copy = simplex[k].0.clone();
                        simplex[k].1 = eval_one(
                            &v_copy,
                            &mut evaluations,
                            &mut infeasible_rejected,
                            &mut best_vars,
                            &mut best_eval,
                        );
                    }
                }
            }
        }
    }

    // Final high-res verification & optional after overlays.
    let after_verify = evaluate_candidate(
        &base_spec,
        &geom,
        active_verify_refs,
        spatial_report.as_deref(),
        physics,
        &initial_vars,
        &best_vars,
        &scratch.0,
        eval_seq.fetch_add(1, Ordering::Relaxed),
        opts.out_dir.as_deref().map(|d| (d, "after")),
    )?
    .unwrap_or_else(|| before_verify.clone());

    let healed_balance = physics.balance
        && before_verify
            .min_tip_margin_mm
            .is_some_and(|m| m < physics.min_margin_mm)
        && after_verify
            .min_tip_margin_mm
            .is_some_and(|m| m > before_verify.min_tip_margin_mm.unwrap_or(f64::NEG_INFINITY) + 0.1);
    let iou_ok = active_verify_refs.is_empty()
        || after_verify.mean_iou + if healed_balance { 0.08 } else { 0.005 }
            >= before_verify.mean_iou;
    let improved = (after_verify.loss + 1e-5 < before_verify.loss && iou_ok) || healed_balance;
    let final_vars = if improved {
        best_vars
    } else {
        initial_vars.clone()
    };
    let final_verify = if improved {
        after_verify
    } else {
        before_verify.clone()
    };

    let mut changed_vars = BTreeMap::new();
    for (k, &v0) in &initial_vars {
        let v1 = final_vars[k];
        if (v1 - v0).abs() > 1e-7 {
            let pct = if v0.abs() > 1e-9 {
                (v1 - v0) / v0 * 100.0
            } else {
                0.0
            };
            changed_vars.insert(
                k.clone(),
                VarChange {
                    before: round4(v0),
                    after: round4(v1),
                    delta: round4(v1 - v0),
                    pct: (pct * 100.0).round() / 100.0,
                },
            );
        }
    }

    let mut committed = false;
    if opts.commit && improved && !changed_vars.is_empty() {
        commit_vars_to_spec(&spec_abs, &base_spec, &final_vars)?;
        committed = true;
    }

    let mean_f1 = |reps: &[EdgeDiffReport]| -> f64 {
        if reps.is_empty() {
            0.0
        } else {
            round4(reps.iter().map(|r| r.edge_f1_4px).sum::<f64>() / reps.len() as f64)
        }
    };

    let report = FitVarsReport {
        spec_path: spec_abs.display().to_string(),
        blueprint_name: base_spec.meta.name.clone(),
        optimized_vars: params.iter().map(|p| p.name.clone()).collect(),
        before_loss: round4(before_verify.loss),
        after_loss: round4(final_verify.loss),
        before_mean_iou: round4(before_verify.mean_iou),
        after_mean_iou: round4(final_verify.mean_iou),
        before_mean_edge_f1_4px: mean_f1(&before_verify.reports),
        after_mean_edge_f1_4px: mean_f1(&final_verify.reports),
        before_mean_chamfer_px: round4(before_verify.mean_chamfer),
        after_mean_chamfer_px: round4(final_verify.mean_chamfer),
        before_views: summarize_views(&before_verify.reports),
        after_views: summarize_views(&final_verify.reports),
        initial_vars: initial_vars
            .into_iter()
            .map(|(k, v)| (k, round4(v)))
            .collect(),
        best_vars: final_vars
            .into_iter()
            .map(|(k, v)| (k, round4(v)))
            .collect(),
        changed_vars,
        evaluations,
        infeasible_rejected,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        committed,
        improved,
        before_min_tip_margin_mm: before_verify.min_tip_margin_mm,
        after_min_tip_margin_mm: final_verify.min_tip_margin_mm,
        before_total_mass_g: before_verify.total_mass_g,
        after_total_mass_g: final_verify.total_mass_g,
        balance_target_margin_mm: opts.balance.then_some(opts.min_margin_mm),
    };

    if let Some(dir) = &opts.out_dir {
        fs::write(
            dir.join("fit_report.json"),
            serde_json::to_string_pretty(&report)?,
        )?;
    }

    Ok(report)
}
