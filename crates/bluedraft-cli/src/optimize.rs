//! Deadline-aware, offline visual optimization over uncompressed rigid animated GLBs.
//! Uses a persistent Jolteon GPU worker (in-memory poses, resident BLAS/textures),
//! shared preprocessing, content-addressed per-view reference caching, progressive
//! scout rejection, worst-view-first + strided orbit checks, finalist-only foreground-masked
//! path tracing, and post-selection held-out view evaluation. Never promotes a failed or
//! unmeasured trial, and never labels a fallback as a target pass.
mod score;
mod studio;
mod worker;

use anyhow::{ensure, Context, Result};
use bluedraft_core::{
    digest::sha256_hex,
    reduce::{adaptive, Adaptive, Options, Preprocessed, Retopology},
    sample::AnimatedGlb,
};
use score::Score;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
use worker::JolteonWorker;

#[derive(clap::Args)]
pub struct Args {
    /// Uncompressed, animated or static, opaque GLB.
    glb: PathBuf,
    /// JSON specifying trials or bounded search, required quality, cameras and optional held-outs.
    #[arg(long)]
    plan: PathBuf,
    /// Fresh directory for reference, trials, report and the passing selection.
    #[arg(long)]
    out: PathBuf,
    /// Optional content-addressed reference render cache directory.
    #[arg(long)]
    cache: Option<PathBuf>,
    /// Disable reference render cache (forces full cold reference rendering).
    #[arg(long)]
    no_cache: bool,
    /// Optional wall-clock deadline override in seconds for deadline-aware search plans.
    #[arg(long)]
    deadline: Option<f64>,
    /// Jolteon backend preference (gpu or cpu).
    #[arg(long, default_value = "gpu")]
    backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct View {
    pub(super) id: String,
    pub(super) eye: [f64; 3],
    pub(super) target: [f64; 3],
    pub(super) fov: f64,
    pub(super) size: [u32; 2],
    pub(super) ev: f64,
    #[serde(default)]
    pub(super) crop: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) studio: Option<studio::Studio>,
    #[serde(default)]
    pub(super) pose: Option<(String, f64)>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Limits {
    min_triangles: usize,
    max_triangles: usize,
    min_iou: f64,
    min_ssim: f64,
    max_over10_pct: f64,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            min_triangles: 1,
            max_triangles: usize::MAX,
            min_iou: 0.9999,
            min_ssim: 0.999,
            max_over10_pct: 0.05,
        }
    }
}
impl Limits {
    fn passed(&self, s: &Score) -> bool {
        s.iou >= self.min_iou && s.ssim >= self.min_ssim && s.over10_pct <= self.max_over10_pct
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct SearchPreset {
    name: String,
    tolerance: f64,
    bake: bool,
    shading: f64,
    boundary: f64,
    max_plane_error: Option<f64>,
    refit: f64,
    crease: f64,
    finish: f64,
    projection: f64,
    relax: f64,
    optimal_placement: bool,
}
impl Default for SearchPreset {
    fn default() -> Self {
        Self {
            name: "balanced".into(),
            tolerance: 0.000072,
            bake: true,
            shading: 18.0,
            boundary: 1.0,
            max_plane_error: Some(0.004),
            refit: 0.55,
            crease: 0.24,
            finish: 6.0,
            projection: 0.4,
            relax: 1.0,
            optimal_placement: true,
        }
    }
}
impl SearchPreset {
    fn to_retopology(&self, triangles: usize) -> Retopology {
        Retopology {
            triangles,
            shading: self.shading,
            boundary: self.boundary,
            max_plane_error: self.max_plane_error,
            refit: self.refit,
            crease: self.crease,
            finish: self.finish,
            projection: self.projection,
            relax: self.relax,
            optimal_placement: self.optimal_placement,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct SearchConfig {
    /// Total wall-clock budget in seconds (including reference creation on cold runs).
    budget_seconds: f64,
    /// Target triangle range `[target_min, target_max]`.
    target_min_triangles: usize,
    target_max_triangles: usize,
    /// If true and target range fails honestly, bisect `(target_max, post_cull]` within remaining
    /// budget to report a quality-preserving fallback separately (never called a target pass).
    allow_fallback: bool,
    /// Maximum fallback probes during bounded bisection.
    max_fallback_probes: usize,
    /// Optional explicit scout view IDs (auto-selected if empty).
    scout_views: Vec<String>,
    /// Limited orthogonal presets (default: balanced, silhouette, shading).
    presets: Vec<SearchPreset>,
    /// Relative improvement below which target tuning stops early when still far from passing.
    min_relative_gain: f64,
}
impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            budget_seconds: 38.0,
            target_min_triangles: 15000,
            target_max_triangles: 20000,
            allow_fallback: true,
            max_fallback_probes: 8,
            scout_views: Vec::new(),
            presets: vec![
                SearchPreset::default(),
                SearchPreset {
                    name: "silhouette".into(),
                    boundary: 4.0,
                    shading: 10.0,
                    finish: 3.0,
                    max_plane_error: Some(0.0025),
                    ..SearchPreset::default()
                },
                SearchPreset {
                    name: "shading".into(),
                    boundary: 1.5,
                    shading: 36.0,
                    finish: 9.0,
                    crease: 0.45,
                    projection: 0.7,
                    ..SearchPreset::default()
                },
            ],
            min_relative_gain: 0.10,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    #[serde(default)]
    probes: Vec<bluedraft_core::reduce::Probe>,
    #[serde(default)]
    camera_radius: Option<f64>,
    #[serde(default)]
    variants: Vec<Adaptive>,
    views: Vec<View>,
    #[serde(default)]
    held_out_views: Vec<View>,
    #[serde(default)]
    limits: Limits,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    search: Option<SearchConfig>,
}

impl Plan {
    fn validate(&self) -> Result<()> {
        let has_search = self.search.is_some();
        ensure!(
            has_search || (1..=128).contains(&self.variants.len()),
            "supply 1..128 trials or a search configuration"
        );
        ensure!(
            (1..=128).contains(&self.views.len()) && self.held_out_views.len() <= 64,
            "supply 1..128 cameras and <= 64 held-out views"
        );
        ensure!(
            self.camera_radius.is_none() || self.probes.is_empty(),
            "choose probes or camera_radius"
        );
        ensure!(
            self.camera_radius.is_none() || self.held_out_views.is_empty(),
            "held_out_views are not supported with static camera_radius mode"
        );
        ensure!(
            self.camera_radius.is_none_or(|r| r.is_finite() && r >= 0.)
                && self.probes.len() <= 512
                && self
                    .probes
                    .iter()
                    .all(|p| p.radius >= 0. && p.radius.is_finite()),
            "invalid probe configuration"
        );
        let uses_cameras = self.camera_radius.is_some() || !self.probes.is_empty();
        if let Some(s) = &self.search {
            ensure!(!uses_cameras, "deadline search requires view-independent mode");
            ensure!(
                s.budget_seconds.is_finite()
                    && s.budget_seconds >= 5.0
                    && s.target_min_triangles > 0
                    && s.target_min_triangles <= s.target_max_triangles
                    && !s.presets.is_empty()
                    && s.presets.len() <= 6,
                "invalid search configuration"
            );
            for p in &s.presets {
                p.to_retopology(s.target_max_triangles).validate()?;
            }
        }
        for v in &self.variants {
            if let Some(r) = v.retopology {
                r.validate()?;
            }
            ensure!(
                v.retopology.is_none_or(|r| !uses_cameras
                    && v.samples == 0
                    && v.budget.is_none()
                    && r.triangles > 0),
                "retopology requires its own triangle target and cannot use visibility masks"
            );
            ensure!(
                v.budget.is_none_or(|b| uses_cameras && b > 0),
                "a variant budget requires camera_radius or probes and must be positive"
            );
            ensure!(
                !uses_cameras || v.budget.is_some() || self.limits.max_triangles < usize::MAX,
                "specify budget or max_triangles when pruning by camera"
            );
            ensure!(
                v.tolerance.is_finite() && v.tolerance >= 0.,
                "invalid edge tolerance"
            );
        }
        let l = &self.limits;
        ensure!(
            l.min_triangles > 0
                && l.min_triangles <= l.max_triangles
                && (0.0..=1.).contains(&l.min_iou)
                && (0.0..=1.).contains(&l.min_ssim)
                && (0.0..=100.).contains(&l.max_over10_pct),
            "invalid limits"
        );
        let mut ids = BTreeSet::new();
        for v in self.views.iter().chain(&self.held_out_views) {
            if let Some(studio) = &v.studio {
                studio.validate()?;
            }
            ensure!(
                !v.id.is_empty()
                    && v.id.len() <= 64
                    && v.id
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                    && ids.insert(v.id.to_ascii_lowercase()),
                "invalid or duplicate camera name"
            );
            ensure!(
                v.eye != v.target
                    && v.fov > 0.
                    && v.fov < 179.
                    && v.size.iter().all(|s| (32..=4096).contains(s)),
                "invalid camera"
            );
        }
        ensure!(
            self.views.iter().any(|v| !v.crop && v.studio.is_none()),
            "at least one complete fast framing is required for foreground checks"
        );
        Ok(())
    }
}

#[derive(Default, Serialize)]
struct StageTimings {
    preprocess_ms: f64,
    reference_render_ms: f64,
    reference_cache_hits: usize,
    reference_cache_misses: usize,
    retopology_and_bake_ms: f64,
    scout_render_ms: f64,
    orbit_render_ms: f64,
    pt_render_ms: f64,
    held_out_render_ms: f64,
    scoring_ms: f64,
    total_ms: f64,
}

/// Manages lazy, per-view content-addressed reference rendering and caching.
struct ReferenceStore {
    ref_dir: PathBuf,
    ref_model: PathBuf,
    cache_dir: Option<PathBuf>,
    src_hash: String,
    renderer_stamp: String,
    rendered: BTreeSet<String>,
    model_loaded: bool,
}

impl ReferenceStore {
    fn new(
        ref_dir: PathBuf,
        src_bytes: &[u8],
        cache_root: Option<PathBuf>,
        renderer_stamp: String,
    ) -> Result<Self> {
        fs::create_dir_all(&ref_dir)?;
        let ref_model = ref_dir.join("model.glb");
        fs::write(&ref_model, src_bytes)?;
        let src_hash = sha256_hex(src_bytes);
        let cache_dir = cache_root.map(|root| {
            let bucket = format!(
                "{}_{}",
                &src_hash[..16],
                &sha256_hex(renderer_stamp.as_bytes())[..12]
            );
            root.join(bucket)
        });
        if let Some(cd) = &cache_dir {
            fs::create_dir_all(cd)?;
        }
        Ok(Self {
            ref_dir,
            ref_model,
            cache_dir,
            src_hash,
            renderer_stamp,
            rendered: BTreeSet::new(),
            model_loaded: false,
        })
    }

    fn view_key(&self, view: &View) -> Result<String> {
        let mut raw = serde_json::to_vec(view)?;
        raw.extend_from_slice(self.src_hash.as_bytes());
        raw.extend_from_slice(self.renderer_stamp.as_bytes());
        Ok(sha256_hex(&raw))
    }

    fn paths(&self, view: &View) -> (PathBuf, Option<PathBuf>) {
        let png = self.ref_dir.join(format!("{}.png", view.id));
        let mask = view
            .studio
            .as_ref()
            .map(|_| self.ref_dir.join(format!("{}.mask.png", view.id)));
        (png, mask)
    }

    fn ensure_views(
        &mut self,
        views: &[&View],
        worker: &mut JolteonWorker,
        timings: &mut StageTimings,
    ) -> Result<()> {
        let mut missing: Vec<&View> = Vec::new();
        for &v in views {
            if self.rendered.contains(&v.id) {
                continue;
            }
            let (out_png, out_mask) = self.paths(v);
            let mut hit = false;
            if let Some(cd) = &self.cache_dir {
                let key = self.view_key(v)?;
                let c_png = cd.join(format!("{key}.png"));
                let c_mask = cd.join(format!("{key}.mask.png"));
                let mask_ok = out_mask.is_none() || c_mask.is_file();
                if c_png.is_file() && mask_ok {
                    fs::copy(&c_png, &out_png)?;
                    if let Some(ref mp) = out_mask {
                        fs::copy(&c_mask, mp)?;
                    }
                    self.rendered.insert(v.id.clone());
                    timings.reference_cache_hits += 1;
                    hit = true;
                }
            }
            if !hit {
                missing.push(v);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let t0 = Instant::now();
        worker.load_model(&self.ref_model)?;
        self.model_loaded = true;
        for v in missing {
            let (out_png, out_mask) = self.paths(v);
            worker.render_view(v, &out_png, out_mask.as_deref())?;
            if let Some(cd) = &self.cache_dir {
                let key = self.view_key(v)?;
                let _ = fs::copy(&out_png, cd.join(format!("{key}.png")));
                if let Some(ref mp) = out_mask {
                    let _ = fs::copy(mp, cd.join(format!("{key}.mask.png")));
                }
            }
            self.rendered.insert(v.id.clone());
            timings.reference_cache_misses += 1;
        }
        timings.reference_render_ms += t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
}

/// Strided bit-reversal-like permutation so opposite/orthogonal orbit angles are checked first.
fn strided_order(n: usize) -> Vec<usize> {
    if n <= 1 {
        return (0..n).collect();
    }
    let mut out = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut step = n.next_power_of_two() / 2;
    if !seen[0] {
        seen[0] = true;
        out.push(0);
    }
    while step >= 1 {
        let mut i = step;
        while i < n {
            if !seen[i] {
                seen[i] = true;
                out.push(i);
            }
            i += step;
        }
        step /= 2;
    }
    for (i, s) in seen.iter().enumerate() {
        if !*s {
            out.push(i);
        }
    }
    out
}

/// Automatically select a compact, diverse fast scout set (`<= 6` views) covering cropped macro
/// details and distinct viewing octants.
fn select_scout_ids(views: &[View], explicit: &[String]) -> Vec<String> {
    if !explicit.is_empty() {
        return explicit.to_vec();
    }
    let fast: Vec<&View> = views.iter().filter(|v| v.studio.is_none()).collect();
    if fast.len() <= 6 {
        return fast.iter().map(|v| v.id.clone()).collect();
    }
    let mut chosen: Vec<String> = Vec::new();
    // 1. Prioritize high-exposure cropped detail views (most sensitive to shading/bevel loss).
    for v in &fast {
        if v.crop && v.ev >= 1.0 && chosen.len() < 2 {
            chosen.push(v.id.clone());
        }
    }
    // 2. Add maximally separated uncropped high-exposure views by direction vector.
    let unit_dir = |v: &View| -> [f64; 3] {
        let d = [
            v.eye[0] - v.target[0],
            v.eye[1] - v.target[1],
            v.eye[2] - v.target[2],
        ];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-9);
        [d[0] / l, d[1] / l, d[2] / l]
    };
    let mut chosen_dirs: Vec<[f64; 3]> = Vec::new();
    let bright: Vec<&View> = fast
        .iter()
        .copied()
        .filter(|v| !v.crop && !chosen.contains(&v.id))
        .collect();
    if let Some(first) = bright.iter().max_by(|a, b| a.ev.total_cmp(&b.ev)) {
        chosen.push(first.id.clone());
        chosen_dirs.push(unit_dir(first));
    }
    while chosen.len() < 6 {
        let best = bright
            .iter()
            .filter(|v| !chosen.contains(&v.id))
            .max_by(|a, b| {
                let da = unit_dir(a);
                let db = unit_dir(b);
                let min_sep = |d: [f64; 3]| {
                    chosen_dirs
                        .iter()
                        .map(|c| 1.0 - (d[0] * c[0] + d[1] * c[1] + d[2] * c[2]))
                        .fold(f64::INFINITY, f64::min)
                };
                // Prefer high-exposure views with largest angular separation.
                let sa = min_sep(da) + if a.ev >= 1.0 { 0.25 } else { 0.0 };
                let sb = min_sep(db) + if b.ev >= 1.0 { 0.25 } else { 0.0 };
                sa.total_cmp(&sb)
            });
        let Some(pick) = best else { break };
        chosen.push(pick.id.clone());
        chosen_dirs.push(unit_dir(pick));
    }
    chosen
}

struct EvalSummary {
    passed_all: bool,
    stage_reached: &'static str,
    views_evaluated: usize,
    views_total: usize,
    worst: Score,
    worst_view: String,
    worst_ratio: f64,
    failure_cause: &'static str,
    per: BTreeMap<String, Value>,
    first_failing_view: Option<String>,
}

fn worst_init() -> Score {
    Score {
        iou: 1.0,
        ssim: 1.0,
        over10_pct: 0.0,
        mae: 0.0,
        peak: 0,
        delta_e_mean: 0.0,
        delta_e_p95: 0.0,
        delta_e_over3_pct: 0.0,
        fg_pct: 100.0,
    }
}

fn update_worst(w: &mut Score, s: &Score) {
    w.iou = w.iou.min(s.iou);
    w.ssim = w.ssim.min(s.ssim);
    w.over10_pct = w.over10_pct.max(s.over10_pct);
    w.mae = w.mae.max(s.mae);
    w.peak = w.peak.max(s.peak);
    w.delta_e_mean = w.delta_e_mean.max(s.delta_e_mean);
    w.delta_e_p95 = w.delta_e_p95.max(s.delta_e_p95);
    w.delta_e_over3_pct = w.delta_e_over3_pct.max(s.delta_e_over3_pct);
    w.fg_pct = w.fg_pct.min(s.fg_pct);
}

fn score_limit_ratio(s: &Score, limits: &Limits) -> f64 {
    (s.over10_pct / limits.max_over10_pct.max(1e-9))
        .max((1.0 - s.iou) / (1.0 - limits.min_iou).max(1e-9))
        .max((1.0 - s.ssim) / (1.0 - limits.min_ssim).max(1e-9))
}

fn record_view_worst(
    worst: &mut Score,
    worst_view: &mut String,
    worst_ratio: &mut f64,
    limits: &Limits,
    view_id: &str,
    s: &Score,
) {
    update_worst(worst, s);
    let ratio = score_limit_ratio(s, limits);
    if ratio > *worst_ratio || worst_view.is_empty() {
        *worst_ratio = ratio;
        *worst_view = view_id.to_string();
    }
}

fn held_out_passed(report: Option<&Value>) -> bool {
    match report {
        None => true,
        Some(v) => v["passed"].as_bool() == Some(true),
    }
}

/// Final acceptance gate for explicit `variants` mode.
/// Held-out views never feed back into selection, but when requested they are a required
/// condition for promotion (`selected.glb` and exit 0).
fn resolve_explicit_acceptance(
    planned_best: Option<(usize, usize)>,
    held_out_report: Option<&Value>,
) -> (Option<(usize, usize)>, Option<(usize, usize)>, bool) {
    let ho_ok = held_out_passed(held_out_report);
    match planned_best {
        Some(cand) if ho_ok => (Some(cand), None, true),
        Some(cand) => (None, Some(cand), false),
        None => (None, None, ho_ok),
    }
}

/// Final acceptance gate for deadline-aware search mode.
/// Held-out views never feed back into search or retries, but when requested they are a
/// required condition for target promotion (`selected.glb`, `target_passed=true`, exit 0)
/// AND for labeling a fallback as quality-preserving (`fallback.glb`).
struct DeadlineAcceptance {
    promoted_target: Option<(usize, usize)>,
    rejected_target_held_out: Option<(usize, usize)>,
    promoted_fallback: Option<(usize, usize)>,
    rejected_fallback_held_out: Option<(usize, usize)>,
}

fn resolve_deadline_acceptance(
    planned_target: Option<(usize, usize)>,
    held_out_selected: Option<&Value>,
    planned_fallback: Option<(usize, usize)>,
    held_out_fallback: Option<&Value>,
) -> DeadlineAcceptance {
    let (promoted_target, rejected_target_held_out) = match planned_target {
        Some(cand) if held_out_passed(held_out_selected) => (Some(cand), None),
        Some(cand) => (None, Some(cand)),
        None => (None, None),
    };
    let (promoted_fallback, rejected_fallback_held_out) = if planned_target.is_none() {
        match planned_fallback {
            Some(cand) if held_out_passed(held_out_fallback) => (Some(cand), None),
            Some(cand) => (None, Some(cand)),
            None => (None, None),
        }
    } else {
        (None, None)
    };
    DeadlineAcceptance {
        promoted_target,
        rejected_target_held_out,
        promoted_fallback,
        rejected_fallback_held_out,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_view_list(
    views: &[&View],
    cand_dir: &Path,
    cand_model: &Path,
    refs: &mut ReferenceStore,
    worker: &mut JolteonWorker,
    limits: &Limits,
    early_abort: bool,
    stage_timer: &mut f64,
    timings: &mut StageTimings,
    per: &mut BTreeMap<String, Value>,
    worst: &mut Score,
    worst_view: &mut String,
    worst_ratio: &mut f64,
) -> Result<(bool, Option<String>)> {
    if views.is_empty() {
        return Ok((true, None));
    }
    // Ensure reference renders for this batch exist before loading candidate model once!
    refs.ensure_views(views, worker, timings)?;
    worker.load_model(cand_model)?;

    let mut all_ok = true;
    let mut first_fail = None;

    for &v in views {
        let out_png = cand_dir.join(format!("{}.png", v.id));
        let out_mask = v
            .studio
            .as_ref()
            .map(|_| cand_dir.join(format!("{}.mask.png", v.id)));
        let t_r = Instant::now();
        worker.render_view(v, &out_png, out_mask.as_deref())?;
        *stage_timer += t_r.elapsed().as_secs_f64() * 1000.0;

        let t_s = Instant::now();
        let (ref_png, ref_mask) = refs.paths(v);
        let s = score::compare_masked(&ref_png, &out_png, ref_mask.as_deref(), out_mask.as_deref())?;
        timings.scoring_ms += t_s.elapsed().as_secs_f64() * 1000.0;

        let pass = limits.passed(&s);
        let cause = s.failure_cause(limits.min_iou, limits.min_ssim, limits.max_over10_pct);
        record_view_worst(worst, worst_view, worst_ratio, limits, &v.id, &s);

        let mut data = serde_json::to_value(&s)?;
        data["pass"] = json!(pass);
        data["cause"] = json!(cause);
        data["scope"] = json!(if v.studio.is_some() {
            "foreground_masked_pt"
        } else {
            "foreground_fast"
        });
        per.insert(v.id.clone(), data);

        if !pass {
            all_ok = false;
            if first_fail.is_none() {
                first_fail = Some(v.id.clone());
            }
            if early_abort {
                break;
            }
        }
    }
    Ok((all_ok, first_fail))
}

fn evaluate_candidate_progressive(
    cand_dir: &Path,
    cand_bytes: &[u8],
    plan: &Plan,
    scout_ids: &[String],
    promoted_ids: &[String],
    refs: &mut ReferenceStore,
    worker: &mut JolteonWorker,
    timings: &mut StageTimings,
    complete_scout_on_fail: bool,
    full_fast_on_fail: bool,
    run_pt: bool,
) -> Result<EvalSummary> {
    fs::create_dir_all(cand_dir)?;
    let cand_model = cand_dir.join("model.glb");
    fs::write(&cand_model, cand_bytes)?;

    let view_by_id: BTreeMap<&str, &View> = plan.views.iter().map(|v| (v.id.as_str(), v)).collect();

    // Stage 1: Promoted failing views first, then scout views!
    let mut scout_list: Vec<&View> = Vec::new();
    let mut in_scout: BTreeSet<&str> = BTreeSet::new();
    for id in promoted_ids.iter().chain(scout_ids.iter()) {
        if let Some(&v) = view_by_id.get(id.as_str()) {
            if v.studio.is_none() && in_scout.insert(v.id.as_str()) {
                scout_list.push(v);
            }
        }
    }

    // Stage 2: Remaining fast views in strided order (hits opposite/orthogonal orbit angles early!).
    let rem_fast_raw: Vec<&View> = plan
        .views
        .iter()
        .filter(|v| v.studio.is_none() && !in_scout.contains(v.id.as_str()))
        .collect();
    let rem_fast: Vec<&View> = strided_order(rem_fast_raw.len())
        .into_iter()
        .map(|i| rem_fast_raw[i])
        .collect();

    // Stage 3: Finalist-only PT studio views.
    let pt_views: Vec<&View> = plan.views.iter().filter(|v| v.studio.is_some()).collect();

    let mut per = BTreeMap::new();
    let mut worst = worst_init();
    let mut worst_view = String::new();
    let mut worst_ratio = -1.0f64;
    let mut scout_ms = 0.0;
    let mut orbit_ms = 0.0;
    let mut pt_ms = 0.0;

    let (scout_ok, scout_fail) = eval_view_list(
        &scout_list,
        cand_dir,
        &cand_model,
        refs,
        worker,
        &plan.limits,
        !complete_scout_on_fail && !full_fast_on_fail,
        &mut scout_ms,
        timings,
        &mut per,
        &mut worst,
        &mut worst_view,
        &mut worst_ratio,
    )?;
    timings.scout_render_ms += scout_ms;

    if !scout_ok && !full_fast_on_fail {
        let cause = worst.failure_cause(
            plan.limits.min_iou,
            plan.limits.min_ssim,
            plan.limits.max_over10_pct,
        );
        return Ok(EvalSummary {
            passed_all: false,
            stage_reached: "scout",
            views_evaluated: per.len(),
            views_total: plan.views.len(),
            worst,
            worst_view,
            worst_ratio,
            failure_cause: cause,
            per,
            first_failing_view: scout_fail,
        });
    }

    let (orbit_ok, orbit_fail) = eval_view_list(
        &rem_fast,
        cand_dir,
        &cand_model,
        refs,
        worker,
        &plan.limits,
        !full_fast_on_fail,
        &mut orbit_ms,
        timings,
        &mut per,
        &mut worst,
        &mut worst_view,
        &mut worst_ratio,
    )?;
    timings.orbit_render_ms += orbit_ms;

    if !scout_ok || !orbit_ok {
        let cause = worst.failure_cause(
            plan.limits.min_iou,
            plan.limits.min_ssim,
            plan.limits.max_over10_pct,
        );
        return Ok(EvalSummary {
            passed_all: false,
            stage_reached: "fast_orbit",
            views_evaluated: per.len(),
            views_total: plan.views.len(),
            worst,
            worst_view,
            worst_ratio,
            failure_cause: cause,
            per,
            first_failing_view: scout_fail.or(orbit_fail),
        });
    }

    if !run_pt || pt_views.is_empty() {
        let cause = worst.failure_cause(
            plan.limits.min_iou,
            plan.limits.min_ssim,
            plan.limits.max_over10_pct,
        );
        return Ok(EvalSummary {
            passed_all: scout_ok && orbit_ok,
            stage_reached: if pt_views.is_empty() {
                "fast_all"
            } else {
                "fast_orbit_pass_pt_deferred"
            },
            views_evaluated: per.len(),
            views_total: plan.views.len(),
            worst,
            worst_view,
            worst_ratio,
            failure_cause: cause,
            per,
            first_failing_view: None,
        });
    }

    // Finalist-only PT studio check (foreground-masked!).
    let (pt_ok, pt_fail) = eval_view_list(
        &pt_views,
        cand_dir,
        &cand_model,
        refs,
        worker,
        &plan.limits,
        false,
        &mut pt_ms,
        timings,
        &mut per,
        &mut worst,
        &mut worst_view,
        &mut worst_ratio,
    )?;
    timings.pt_render_ms += pt_ms;

    let cause = worst.failure_cause(
        plan.limits.min_iou,
        plan.limits.min_ssim,
        plan.limits.max_over10_pct,
    );
    Ok(EvalSummary {
        passed_all: scout_ok && orbit_ok && pt_ok,
        stage_reached: "pt_finalist",
        views_evaluated: per.len(),
        views_total: plan.views.len(),
        worst,
        worst_view,
        worst_ratio,
        failure_cause: cause,
        per,
        first_failing_view: pt_fail,
    })
}

/// Run deferred foreground-masked PT studio verification on a single finalist candidate,
/// merging the PT scores directly into its existing `EvalSummary` and `result.json` row.
fn finalize_pt_on_candidate(
    cand_dir: &Path,
    plan: &Plan,
    eval: &mut EvalSummary,
    row: &mut Value,
    refs: &mut ReferenceStore,
    worker: &mut JolteonWorker,
    timings: &mut StageTimings,
) -> Result<bool> {
    let pt_views: Vec<&View> = plan.views.iter().filter(|v| v.studio.is_some()).collect();
    if pt_views.is_empty() || eval.stage_reached == "pt_finalist" {
        return Ok(eval.passed_all);
    }
    let cand_model = cand_dir.join("model.glb");
    let t0 = Instant::now();
    let mut pt_ms = 0.0;
    let (pt_ok, pt_fail) = eval_view_list(
        &pt_views,
        cand_dir,
        &cand_model,
        refs,
        worker,
        &plan.limits,
        false,
        &mut pt_ms,
        timings,
        &mut eval.per,
        &mut eval.worst,
        &mut eval.worst_view,
        &mut eval.worst_ratio,
    )?;
    timings.pt_render_ms += pt_ms;
    eval.passed_all = eval.passed_all && pt_ok;
    eval.stage_reached = "pt_finalist";
    eval.views_evaluated = eval.per.len();
    eval.failure_cause = eval.worst.failure_cause(
        plan.limits.min_iou,
        plan.limits.min_ssim,
        plan.limits.max_over10_pct,
    );
    if !pt_ok {
        eval.first_failing_view = pt_fail;
    }
    let prev_elapsed = row["elapsed_ms"].as_f64().unwrap_or(0.0);
    row["visual"] = json!(eval.passed_all);
    row["stage_reached"] = json!(eval.stage_reached);
    row["views_evaluated"] = json!(eval.views_evaluated);
    row["failure_cause"] = json!(eval.failure_cause);
    row["worst_view"] = json!(eval.worst_view);
    row["metrics"] = json!({ "worst": eval.worst, "per": eval.per });
    row["elapsed_ms"] = json!(prev_elapsed + t0.elapsed().as_secs_f64() * 1000.0);
    fs::write(cand_dir.join("result.json"), serde_json::to_vec_pretty(row)?)?;
    Ok(eval.passed_all)
}

fn evaluate_held_outs(
    cand_dir: &Path,
    plan: &Plan,
    refs: &mut ReferenceStore,
    worker: &mut JolteonWorker,
    timings: &mut StageTimings,
) -> Result<Option<Value>> {
    if plan.held_out_views.is_empty() {
        return Ok(None);
    }
    let cand_model = cand_dir.join("model.glb");
    let views: Vec<&View> = plan.held_out_views.iter().collect();
    let mut per = BTreeMap::new();
    let mut worst = worst_init();
    let mut worst_view = String::new();
    let mut worst_ratio = -1.0f64;
    let mut held_ms = 0.0;
    let (ok, first_fail) = eval_view_list(
        &views,
        cand_dir,
        &cand_model,
        refs,
        worker,
        &plan.limits,
        false,
        &mut held_ms,
        timings,
        &mut per,
        &mut worst,
        &mut worst_view,
        &mut worst_ratio,
    )?;
    timings.held_out_render_ms += held_ms;
    let cause = worst.failure_cause(
        plan.limits.min_iou,
        plan.limits.min_ssim,
        plan.limits.max_over10_pct,
    );
    Ok(Some(json!({
        "passed": ok,
        "views": per.len(),
        "failure_cause": cause,
        "worst_view": worst_view,
        "first_failing_view": first_fail,
        "worst": worst,
        "per": per,
    })))
}

fn default_cache_dir() -> Option<PathBuf> {
    if let Ok(env) = std::env::var("BLUEDRAFT_OPTIMIZE_CACHE") {
        if !env.trim().is_empty() {
            return Some(PathBuf::from(env));
        }
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/bluedraft/optimize-ref"))
}

impl Args {
    pub fn run(self) -> Result<()> {
        let begin = Instant::now();
        let mut plan: Plan = serde_json::from_slice(&fs::read(&self.plan)?)?;
        if let (Some(dl), Some(s)) = (self.deadline, plan.search.as_mut()) {
            s.budget_seconds = dl;
        }
        plan.validate()?;
        let src = fs::read(&self.glb)?;
        let out = self.out.clone();
        fs::create_dir_all(&out)?;
        fs::write(out.join("plan.json"), serde_json::to_vec_pretty(&plan)?)?;

        let cache_root = if self.no_cache {
            None
        } else {
            self.cache.clone().or_else(default_cache_dir)
        };

        let mut worker = JolteonWorker::spawn(&self.backend)?;
        let renderer_stamp = format!("{}|{}|{}", worker.version, worker.backend, worker.fingerprint);
        let mut refs = ReferenceStore::new(out.join("reference"), &src, cache_root, renderer_stamp)?;
        let mut timings = StageTimings::default();

        if let Some(search) = plan.search.clone() {
            return self.run_deadline_search(
                &src,
                &plan,
                &search,
                &out,
                &mut refs,
                &mut worker,
                &mut timings,
                begin,
            );
        }

        // Legacy / explicit variants plan using shared preprocessing + persistent worker + progressive rejection!
        let uses_cameras = plan.camera_radius.is_some() || !plan.probes.is_empty();
        let scout_ids = select_scout_ids(&plan.views, &[]);
        let mut promoted: Vec<String> = Vec::new();
        let mut pre_cache: Option<(u64, bool, Preprocessed<'_>)> = None;

        let mut best = None::<(usize, usize)>;
        let mut trials = Vec::new();

        for (i, profile) in plan.variants.iter().enumerate() {
            let t = Instant::now();
            let (bytes, stats, shot) = if !uses_cameras && profile.retopology.is_some() {
                let tol_bits = profile.tolerance.to_bits();
                let need_bake = profile.bake;
                let rebuild_pre = pre_cache
                    .as_ref()
                    .is_none_or(|(tb, bk, _)| *tb != tol_bits || (*bk == false && need_bake));
                if rebuild_pre {
                    let pre = Preprocessed::prepare(
                        &src,
                        Options {
                            cull_buried: true,
                            tolerance: profile.tolerance,
                        },
                        need_bake || plan.variants.iter().any(|v| v.bake),
                    )?;
                    timings.preprocess_ms += pre.preprocess_ms;
                    pre_cache = Some((tol_bits, need_bake || plan.variants.iter().any(|v| v.bake), pre));
                }
                let (_, _, pre) = pre_cache.as_ref().unwrap();
                let (b, st) = pre.retopologize(profile.retopology.unwrap(), profile.bake)?;
                timings.retopology_and_bake_ms += st.elapsed_ms;
                (b, st, None)
            } else {
                let (bytes, stats) = adaptive(
                    &src,
                    Options {
                        cull_buried: true,
                        tolerance: profile.tolerance,
                    },
                    profile,
                )?;
                timings.retopology_and_bake_ms += stats.elapsed_ms;
                let target = profile.budget.unwrap_or(plan.limits.max_triangles);
                let (bytes, shot) = if !plan.probes.is_empty() {
                    let mut probes = plan.probes.clone();
                    for p in &mut probes {
                        let [x, y, z] = p.eye;
                        p.eye = [x, z, -y];
                    }
                    let (bytes, stats) = bluedraft_core::reduce::shot_lod(&bytes, &probes, target)?;
                    (bytes, Some(stats))
                } else {
                    (bytes, None)
                };
                (bytes, stats, shot)
            };

            let n = shot.as_ref().unwrap_or(&stats).drawn_triangles;
            let dir = out.join(format!("v{i}"));
            let mut view_triangles = Vec::new();
            let eval = if let Some(radius) = plan.camera_radius {
                let target = profile.budget.unwrap_or(plan.limits.max_triangles);
                evaluate_camera_lod_variant(
                    &dir,
                    &bytes,
                    &plan,
                    radius,
                    target,
                    &mut refs,
                    &mut worker,
                    &mut timings,
                    &mut view_triangles,
                )?
            } else {
                evaluate_candidate_progressive(
                    &dir,
                    &bytes,
                    &plan,
                    &scout_ids,
                    &promoted,
                    &mut refs,
                    &mut worker,
                    &mut timings,
                    true,
                    false,
                    true,
                )?
            };

            if let Some(ref fv) = eval.first_failing_view {
                if !promoted.contains(fv) {
                    promoted.insert(0, fv.clone());
                }
            }

            let range = plan.limits.min_triangles..=plan.limits.max_triangles;
            let budget = if view_triangles.is_empty() {
                range.contains(&n) && profile.retopology.is_none_or(|r| n <= r.triangles)
            } else {
                view_triangles.iter().all(|c| range.contains(c))
            };
            let cost = view_triangles.iter().copied().max().unwrap_or(n);
            let row = json!({
                "index": i,
                "drawn_triangles": cost,
                "shot": shot,
                "view_triangles": view_triangles,
                "visual": eval.passed_all,
                "budget": budget,
                "stage_reached": eval.stage_reached,
                "views_evaluated": eval.views_evaluated,
                "views_total": eval.views_total,
                "failure_cause": eval.failure_cause,
                "worst_view": eval.worst_view,
                "metrics": { "worst": eval.worst, "per": eval.per },
                "reduction": stats,
                "elapsed_ms": t.elapsed().as_secs_f64() * 1000.0,
            });
            println!(
                "{i}: {cost} tris ({}/{} views, stage={}), {:.0}ms, visual={} budget={} cause={} worst={} over10={:.4}% iou={:.6} ssim={:.6}",
                eval.views_evaluated,
                eval.views_total,
                eval.stage_reached,
                t.elapsed().as_secs_f64() * 1000.0,
                eval.passed_all,
                budget,
                eval.failure_cause,
                eval.worst_view,
                eval.worst.over10_pct,
                eval.worst.iou,
                eval.worst.ssim
            );
            fs::write(dir.join("result.json"), serde_json::to_vec_pretty(&row)?)?;
            if budget && eval.passed_all && best.is_none_or(|(_, limit)| cost < limit) {
                best = Some((i, cost));
            }
            trials.push(row);
        }

        let mut held_out_report = None;
        if let Some((i, _)) = best {
            if plan.camera_radius.is_none() {
                let dir = out.join(format!("v{i}"));
                held_out_report =
                    evaluate_held_outs(&dir, &plan, &mut refs, &mut worker, &mut timings)?;
            }
        }
        let (promoted_best, rejected_held_out, held_out_ok) =
            resolve_explicit_acceptance(best, held_out_report.as_ref());
        if let Some((i, _)) = promoted_best {
            let dir = out.join(format!("v{i}"));
            if plan.camera_radius.is_some() {
                let dest = out.join("selected");
                fs::create_dir(&dest)?;
                fs::copy(dir.join("files.json"), dest.join("files.json"))?;
                for n in 0..trials[i]["view_triangles"].as_array().unwrap().len() {
                    let file = format!("view-{n}.glb");
                    fs::copy(dir.join(&file), dest.join(file))?;
                }
            } else {
                fs::copy(dir.join("model.glb"), out.join("selected.glb"))?;
            }
        } else if let Some((i, _)) = rejected_held_out {
            // Preserve the unapproved candidate for inspection without promoting `selected.glb`.
            let dir = out.join(format!("v{i}"));
            fs::copy(dir.join("model.glb"), out.join("unapproved_candidate.glb"))?;
        }

        timings.total_ms = begin.elapsed().as_secs_f64() * 1000.0;
        let scope = if plan.camera_radius.is_some() {
            "static_per_camera"
        } else if plan.variants.iter().all(|v| v.retopology.is_some()) {
            "view_independent"
        } else if plan.probes.is_empty() {
            "exterior"
        } else {
            "animated_path"
        };
        let unapproved_json = rejected_held_out.map(|(i, cost)| {
            json!({
                "trial": i,
                "drawn_triangles": cost,
                "artifact": "unapproved_candidate.glb",
                "source_model": format!("v{i}/model.glb"),
                "reason": "passed planned views but failed required held_out_views",
            })
        });
        let report = json!({
            "scope": scope,
            "renderer": format!("{} ({})", worker.version, worker.backend),
            "renderer_fingerprint": worker.fingerprint,
            "selected": promoted_best.map(|(i, _)| i),
            "held_out_passed": held_out_report.as_ref().map(|_| held_out_ok),
            "unapproved_candidate": unapproved_json,
            "held_out": held_out_report,
            "reference_ms": timings.reference_render_ms,
            "timings_ms": timings,
            "elapsed_ms": timings.total_ms,
            "trials": trials,
        });
        fs::write(out.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
        if let Some((i, cost)) = rejected_held_out {
            anyhow::bail!(
                "candidate v{i} ({cost} tris) passed planned views but failed required held_out_views (unapproved candidate preserved at {}, report: {})",
                out.join("unapproved_candidate.glb").display(),
                out.join("report.json").display()
            );
        }
        ensure!(
            promoted_best.is_some(),
            "no candidate passed the visual and triangle limits together"
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_deadline_search(
        &self,
        src: &[u8],
        plan: &Plan,
        search: &SearchConfig,
        out: &Path,
        refs: &mut ReferenceStore,
        worker: &mut JolteonWorker,
        timings: &mut StageTimings,
        begin: Instant,
    ) -> Result<()> {
        let budget_s = search.budget_seconds;
        let rem_s = || budget_s - begin.elapsed().as_secs_f64();

        // Shared preprocessing ONCE across the entire search!
        let default_tol = search.presets[0].tolerance;
        let need_bake = search.presets.iter().any(|p| p.bake);
        let pre = Preprocessed::prepare(
            src,
            Options {
                cull_buried: true,
                tolerance: default_tol,
            },
            need_bake,
        )?;
        timings.preprocess_ms = pre.preprocess_ms;
        let post_cull = pre.post_cull_triangles;

        let scout_ids = select_scout_ids(&plan.views, &search.scout_views);
        let mut promoted: Vec<String> = Vec::new();
        let mut trials: Vec<Value> = Vec::new();
        let mut evals: Vec<EvalSummary> = Vec::new();
        let mut next_idx = 0usize;

        let mut run_probe = |tris: usize,
                             preset: &SearchPreset,
                             role: &str,
                             complete_scout: bool,
                             refs: &mut ReferenceStore,
                             worker: &mut JolteonWorker,
                             timings: &mut StageTimings,
                             promoted: &mut Vec<String>|
         -> Result<(usize, usize, EvalSummary, Value)> {
            let idx = next_idx;
            next_idx += 1;
            let t0 = Instant::now();
            let (bytes, stats) = pre.retopologize(preset.to_retopology(tris), preset.bake)?;
            timings.retopology_and_bake_ms += stats.elapsed_ms;
            let dir = out.join(format!("v{idx}"));
            // Defer expensive 128-spp PT studio renders strictly to finalist selection!
            let eval = evaluate_candidate_progressive(
                &dir,
                &bytes,
                plan,
                &scout_ids,
                promoted,
                refs,
                worker,
                timings,
                complete_scout,
                false,
                false,
            )?;
            if let Some(ref fv) = eval.first_failing_view {
                if !promoted.contains(fv) {
                    promoted.insert(0, fv.clone());
                }
            }
            let drawn = stats.drawn_triangles;
            let in_target = (search.target_min_triangles..=search.target_max_triangles).contains(&drawn);
            let row = json!({
                "index": idx,
                "role": role,
                "preset": preset.name,
                "requested_triangles": tris,
                "drawn_triangles": drawn,
                "in_target_range": in_target,
                "visual": eval.passed_all && !plan.views.iter().any(|v| v.studio.is_some()),
                "fast_visual": eval.passed_all,
                "stage_reached": eval.stage_reached,
                "views_evaluated": eval.views_evaluated,
                "views_total": eval.views_total,
                "failure_cause": eval.failure_cause,
                "worst_view": eval.worst_view,
                "metrics": { "worst": eval.worst, "per": eval.per },
                "reduction": stats,
                "elapsed_ms": t0.elapsed().as_secs_f64() * 1000.0,
            });
            println!(
                "v{idx} [{role}/{}]: req={tris} drawn={drawn} ({}/{} views, stage={}) {:.0}ms fast_pass={} cause={} worst={} over10={:.4}% iou={:.6} ssim={:.6}",
                preset.name,
                eval.views_evaluated,
                eval.views_total,
                eval.stage_reached,
                t0.elapsed().as_secs_f64() * 1000.0,
                eval.passed_all,
                eval.failure_cause,
                eval.worst_view,
                eval.worst.over10_pct,
                eval.worst.iou,
                eval.worst.ssim
            );
            fs::write(dir.join("result.json"), serde_json::to_vec_pretty(&row)?)?;
            Ok((idx, drawn, eval, row))
        };

        let gap_score = |e: &EvalSummary| -> f64 {
            (e.worst.over10_pct / plan.limits.max_over10_pct.max(1e-9))
                .max((1.0 - e.worst.iou) / (1.0 - plan.limits.min_iou).max(1e-9))
                .max((1.0 - e.worst.ssim) / (1.0 - plan.limits.min_ssim).max(1e-9))
        };

        // Reserve enough deadline tail for finalist-only PT (cold ref PT + finalist PT) + held-outs.
        let has_pt = plan.views.iter().any(|v| v.studio.is_some());
        let pt_reserve_s = if has_pt { 12.5 } else { 3.0 };

        // Phase 1: Target Range Probe `[target_min_triangles, target_max_triangles]`
        let mut target_fast_passers: Vec<(usize, usize)> = Vec::new();
        let mut best_target_fail: Option<(usize, usize, f64)> = None;

        let (i0, d0, e0, r0) = run_probe(
            search.target_max_triangles,
            &search.presets[0],
            "target",
            true,
            refs,
            worker,
            timings,
            &mut promoted,
        )?;
        let g0 = gap_score(&e0);
        let e0_pass = e0.passed_all;
        evals.push(e0);
        trials.push(r0);

        if e0_pass && (search.target_min_triangles..=search.target_max_triangles).contains(&d0) {
            target_fast_passers.push((i0, d0));
            let mut hi = d0;
            let mut lo = search.target_min_triangles;
            while hi > lo + 500 && rem_s() > pt_reserve_s + 2.5 {
                let mid = (lo + hi) / 2;
                let (im, dm, em, rm) = run_probe(
                    mid,
                    &search.presets[0],
                    "target_refine",
                    false,
                    refs,
                    worker,
                    timings,
                    &mut promoted,
                )?;
                let ok = em.passed_all;
                evals.push(em);
                trials.push(rm);
                if ok && (search.target_min_triangles..=search.target_max_triangles).contains(&dm) {
                    target_fast_passers.push((im, dm));
                    hi = dm;
                } else {
                    lo = mid;
                }
            }
        } else {
            best_target_fail = Some((i0, d0, g0));
            // Order remaining orthogonal presets so the one matching the observed failure cause
            // (silhouette vs shading) is probed first, stopping early if relative gain is tiny.
            let mut alt_indices: Vec<usize> = (1..search.presets.len()).collect();
            if evals[i0].failure_cause != "silhouette" && alt_indices.len() >= 2 {
                alt_indices.reverse();
            }
            let mut prev_gap = g0;
            for pi in alt_indices {
                let preset = &search.presets[pi];
                if rem_s() < pt_reserve_s + 3.5 {
                    break;
                }
                let (ip, dp, ep, rp) = run_probe(
                    search.target_max_triangles,
                    preset,
                    "target_alt",
                    true,
                    refs,
                    worker,
                    timings,
                    &mut promoted,
                )?;
                let gp = gap_score(&ep);
                let ok = ep.passed_all;
                evals.push(ep);
                trials.push(rp);
                if ok && (search.target_min_triangles..=search.target_max_triangles).contains(&dp) {
                    target_fast_passers.push((ip, dp));
                    break;
                }
                if best_target_fail.is_none_or(|(_, _, bg)| gp < bg) {
                    best_target_fail = Some((ip, dp, gp));
                }
                let rel_gain = if prev_gap > 1e-9 {
                    (prev_gap - gp) / prev_gap
                } else {
                    0.0
                };
                prev_gap = prev_gap.min(gp);
                if gp > 2.5 && rel_gain < search.min_relative_gain {
                    break;
                }
            }
        }

        // Verify finalist-only PT on any target-range fast passers (lightest first!).
        target_fast_passers.sort_by_key(|&(_, d)| d);
        let mut best_target_pass: Option<(usize, usize)> = None;
        for (idx, drawn) in target_fast_passers {
            let dir = out.join(format!("v{idx}"));
            let ok = finalize_pt_on_candidate(
                &dir,
                plan,
                &mut evals[idx],
                &mut trials[idx],
                refs,
                worker,
                timings,
            )?;
            println!(
                "v{idx} [finalist_pt]: drawn={drawn} visual={ok} worst={} over10={:.4}% iou={:.6} ssim={:.6}",
                evals[idx].worst_view,
                evals[idx].worst.over10_pct,
                evals[idx].worst.iou,
                evals[idx].worst.ssim
            );
            if ok {
                best_target_pass = Some((idx, drawn));
                break;
            }
            let gp = gap_score(&evals[idx]);
            if best_target_fail.is_none_or(|(_, _, bg)| gp < bg) {
                best_target_fail = Some((idx, drawn, gp));
            }
        }

        // Phase 2: Optional quality-preserving fallback search (STRICTLY labeled fallback, never target pass!)
        let mut fallback_fast_passers: Vec<(usize, usize)> = Vec::new();
        let mut best_fallback: Option<(usize, usize)> = None;
        let mut early_stop_reason: Option<String> = None;
        if best_target_pass.is_none() {
            early_stop_reason = Some(format!(
                "target range {}..={} failed visual gates (best gap {:.2}x threshold)",
                search.target_min_triangles,
                search.target_max_triangles,
                best_target_fail.map(|(_, _, g)| g).unwrap_or(0.0)
            ));
            if search.allow_fallback
                && post_cull > search.target_max_triangles
                && rem_s() > pt_reserve_s + 2.0
            {
                let mut lo_fail = search.target_max_triangles;
                let mut hi_pass: Option<(usize, usize)> = None;
                let mut probes_left = search.max_fallback_probes;

                // Start by probing post-cull upper floor (fast views only) to establish a known passing anchor.
                let upper_t = post_cull;
                if probes_left > 0 && rem_s() > pt_reserve_s + 1.5 {
                    probes_left -= 1;
                    let (iu, du, eu, ru) = run_probe(
                        upper_t,
                        &search.presets[0],
                        "fallback_anchor",
                        false,
                        refs,
                        worker,
                        timings,
                        &mut promoted,
                    )?;
                    let ok = eu.passed_all;
                    evals.push(eu);
                    trials.push(ru);
                    if ok {
                        hi_pass = Some((iu, du));
                        fallback_fast_passers.push((iu, du));
                    }
                }

                // Bisect `[lo_fail, hi_pass]` on fast views, reserving time for finalist-only PT & held-outs!
                while let Some((_, hi_tris)) = hi_pass {
                    if probes_left == 0 || hi_tris <= lo_fail + 500 || rem_s() < pt_reserve_s + 2.0 {
                        break;
                    }
                    probes_left -= 1;
                    let mid = ((lo_fail + hi_tris) / 2 / 250) * 250;
                    if mid <= lo_fail || mid >= hi_tris {
                        break;
                    }
                    let (im, dm, em, rm) = run_probe(
                        mid,
                        &search.presets[0],
                        "fallback_search",
                        false,
                        refs,
                        worker,
                        timings,
                        &mut promoted,
                    )?;
                    let ok = em.passed_all;
                    let gm = gap_score(&em);
                    let cause = em.failure_cause;
                    evals.push(em);
                    trials.push(rm);
                    if ok {
                        fallback_fast_passers.push((im, dm));
                        hi_pass = Some((im, dm));
                    } else {
                        let mut rescued = false;
                        if gm < 1.35
                            && search.presets.len() > 1
                            && probes_left > 0
                            && rem_s() > pt_reserve_s + 3.0
                        {
                            probes_left -= 1;
                            let alt_idx = if cause == "silhouette" {
                                1
                            } else {
                                (search.presets.len() - 1).min(2)
                            };
                            let (ia, da, ea, ra) = run_probe(
                                mid,
                                &search.presets[alt_idx],
                                "fallback_alt",
                                false,
                                refs,
                                worker,
                                timings,
                                &mut promoted,
                            )?;
                            let a_ok = ea.passed_all;
                            evals.push(ea);
                            trials.push(ra);
                            if a_ok {
                                fallback_fast_passers.push((ia, da));
                                hi_pass = Some((ia, da));
                                rescued = true;
                            }
                        }
                        if !rescued {
                            lo_fail = mid;
                        }
                    }
                }

                // Run finalist-only foreground-masked PT on the lightest fast-passing fallback candidate!
                fallback_fast_passers.sort_by_key(|&(_, d)| d);
                for (idx, drawn) in fallback_fast_passers {
                    let dir = out.join(format!("v{idx}"));
                    let ok = finalize_pt_on_candidate(
                        &dir,
                        plan,
                        &mut evals[idx],
                        &mut trials[idx],
                        refs,
                        worker,
                        timings,
                    )?;
                    println!(
                        "v{idx} [fallback_finalist_pt]: drawn={drawn} visual={ok} worst={} over10={:.4}% iou={:.6} ssim={:.6}",
                        evals[idx].worst_view,
                        evals[idx].worst.over10_pct,
                        evals[idx].worst.iou,
                        evals[idx].worst.ssim
                    );
                    if ok {
                        best_fallback = Some((idx, drawn));
                        break;
                    }
                }
            }
        }

        // Evaluate requested held-outs ONCE post-search (never feeding held-out results back into
        // search, presets, or retries), and require held-out success before promoting `selected.glb`
        // or labeling a fallback as quality-preserving (`fallback.glb`).
        let mut held_out_selected = None;
        let mut held_out_fallback = None;
        let mut held_out_failed_target = None;

        if let Some((i, _)) = best_target_pass {
            let dir = out.join(format!("v{i}"));
            held_out_selected = evaluate_held_outs(&dir, plan, refs, worker, timings)?;
        } else {
            if let Some((i, _, _)) = best_target_fail {
                let dir = out.join(format!("v{i}"));
                fs::copy(dir.join("model.glb"), out.join("failed_target.glb"))?;
                held_out_failed_target = evaluate_held_outs(&dir, plan, refs, worker, timings)?;
            }
            if let Some((i, _)) = best_fallback {
                let dir = out.join(format!("v{i}"));
                held_out_fallback = evaluate_held_outs(&dir, plan, refs, worker, timings)?;
            }
        }

        let acc = resolve_deadline_acceptance(
            best_target_pass,
            held_out_selected.as_ref(),
            best_fallback,
            held_out_fallback.as_ref(),
        );

        let mut failed_target_json = best_target_fail.map(|(i, t, g)| {
            json!({
                "trial": i,
                "drawn_triangles": t,
                "gap_ratio": g,
                "artifact": "failed_target.glb",
                "reason": "failed_planned_views",
            })
        });
        if let Some((i, _)) = acc.promoted_target {
            let dir = out.join(format!("v{i}"));
            fs::copy(dir.join("model.glb"), out.join("selected.glb"))?;
        } else if let Some((i, t)) = acc.rejected_target_held_out {
            // Candidate passed planned views but failed required held-outs: preserve without promoting!
            let dir = out.join(format!("v{i}"));
            fs::copy(dir.join("model.glb"), out.join("failed_target.glb"))?;
            early_stop_reason = Some(format!(
                "target candidate v{i} ({t} tris) passed planned views but failed required held_out_views"
            ));
            failed_target_json = Some(json!({
                "trial": i,
                "drawn_triangles": t,
                "artifact": "failed_target.glb",
                "source_model": format!("v{i}/model.glb"),
                "planned_views_passed": true,
                "held_out_passed": false,
                "reason": "failed_held_out_views",
            }));
        }

        let mut fallback_json = None;
        let mut failed_fallback_json = None;
        if let Some((i, t)) = acc.promoted_fallback {
            let dir = out.join(format!("v{i}"));
            fs::copy(dir.join("model.glb"), out.join("fallback.glb"))?;
            fallback_json = Some(json!({
                "trial": i,
                "drawn_triangles": t,
                "artifact": "fallback.glb",
                "held_out_passed": held_out_fallback.as_ref().map(|_| true),
                "quality_passed": true,
                "note": "Quality-preserving fallback; NOT a target-range pass",
            }));
        } else if let Some((i, t)) = acc.rejected_fallback_held_out {
            let dir = out.join(format!("v{i}"));
            fs::copy(dir.join("model.glb"), out.join("unapproved_fallback.glb"))?;
            failed_fallback_json = Some(json!({
                "trial": i,
                "drawn_triangles": t,
                "artifact": "unapproved_fallback.glb",
                "source_model": format!("v{i}/model.glb"),
                "planned_views_passed": true,
                "held_out_passed": false,
                "quality_passed": false,
                "note": "Failed required held_out_views; NOT a quality-preserving fallback",
            }));
        }

        timings.total_ms = begin.elapsed().as_secs_f64() * 1000.0;
        let report = json!({
            "scope": "view_independent_deadline_search",
            "renderer": format!("{} ({})", worker.version, worker.backend),
            "renderer_fingerprint": worker.fingerprint,
            "source_triangles": pre.source_triangles,
            "post_cull_triangles": post_cull,
            "target_range": [search.target_min_triangles, search.target_max_triangles],
            "target_passed": acc.promoted_target.is_some(),
            "selected": acc.promoted_target.map(|(i, _)| i),
            "selected_triangles": acc.promoted_target.map(|(_, t)| t),
            "failed_target": failed_target_json,
            "fallback": fallback_json,
            "failed_fallback": failed_fallback_json,
            "early_stop_reason": early_stop_reason,
            "scout_views": scout_ids,
            "promoted_views": promoted,
            "held_out": {
                "selected": held_out_selected,
                "fallback": held_out_fallback,
                "failed_target": held_out_failed_target,
            },
            "reference_ms": timings.reference_render_ms,
            "timings_ms": timings,
            "elapsed_ms": timings.total_ms,
            "trials": trials,
        });
        fs::write(out.join("report.json"), serde_json::to_vec_pretty(&report)?)?;

        if let Some((i, t)) = acc.rejected_target_held_out {
            anyhow::bail!(
                "target candidate v{i} ({t} tris) passed planned views but failed required held_out_views (preserved at {}, report: {})",
                out.join("failed_target.glb").display(),
                out.join("report.json").display()
            );
        }
        ensure!(
            acc.promoted_target.is_some(),
            "target range {}..={} did not pass visual gates (fallback: {:?}, report: {})",
            search.target_min_triangles,
            search.target_max_triangles,
            acc.promoted_fallback.map(|(_, t)| t),
            out.join("report.json").display()
        );
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_camera_lod_variant(
    dir: &Path,
    bytes: &[u8],
    plan: &Plan,
    radius: f64,
    budget: usize,
    refs: &mut ReferenceStore,
    worker: &mut JolteonWorker,
    timings: &mut StageTimings,
    counts: &mut Vec<usize>,
) -> Result<EvalSummary> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join("model.glb"), bytes)?;
    let mut cached = Vec::new();
    let mut sampled = Vec::new();
    let mut files = BTreeMap::new();
    let mut per = BTreeMap::new();
    let mut worst = worst_init();
    let mut worst_view = String::new();
    let mut worst_ratio = -1.0f64;
    let mut all_ok = true;
    let mut first_fail = None;

    let all_views: Vec<&View> = plan.views.iter().collect();
    refs.ensure_views(&all_views, worker, timings)?;

    for view in &plan.views {
        let model = if let Some((clip, seconds)) = &view.pose {
            let pos = sampled
                .iter()
                .position(|q| q == &(clip, *seconds))
                .unwrap_or(sampled.len());
            let file = format!("clip-{pos}.glb");
            if pos == sampled.len() {
                let doc = AnimatedGlb::parse(bytes)?;
                let ix = doc
                    .clips()
                    .into_iter()
                    .find(|v| v.name.as_ref() == Some(clip))
                    .context("unknown clip")?;
                doc.into_sampler(ix.index)?
                    .write_pose(*seconds, fs::File::create(dir.join(&file))?)?;
                sampled.push((clip, *seconds));
            }
            file
        } else {
            "model.glb".to_owned()
        };
        let [x, y, z] = view.eye;
        let key = (model.clone(), view.eye);
        let k = cached
            .iter()
            .position(|v| v == &key)
            .unwrap_or(cached.len());
        let file = format!("view-{k}.glb");
        if k == cached.len() {
            let pose = if view.pose.is_none() {
                AnimatedGlb::parse(bytes)?.rest_pose()?
            } else {
                fs::read(dir.join(&model))?
            };
            let (glb, report) =
                bluedraft_core::reduce::camera_lod(&pose, [x, z, -y], radius, budget)?;
            fs::write(dir.join(&file), glb)?;
            fs::write(
                dir.join(format!("view-{k}.json")),
                serde_json::to_vec_pretty(&report)?,
            )?;
            counts.push(report.drawn_triangles);
            cached.push(key);
        }
        files.insert(&view.id, file.clone());

        let mut static_view = view.clone();
        static_view.pose = None;
        worker.load_model(&dir.join(&file))?;
        let out_png = dir.join(format!("{}.png", view.id));
        let out_mask = view
            .studio
            .as_ref()
            .map(|_| dir.join(format!("{}.mask.png", view.id)));
        let t_r = Instant::now();
        worker.render_view(&static_view, &out_png, out_mask.as_deref())?;
        timings.scout_render_ms += t_r.elapsed().as_secs_f64() * 1000.0;

        let t_s = Instant::now();
        let (ref_png, ref_mask) = refs.paths(view);
        let s = score::compare_masked(&ref_png, &out_png, ref_mask.as_deref(), out_mask.as_deref())?;
        timings.scoring_ms += t_s.elapsed().as_secs_f64() * 1000.0;
        let pass = plan.limits.passed(&s);
        record_view_worst(
            &mut worst,
            &mut worst_view,
            &mut worst_ratio,
            &plan.limits,
            &view.id,
            &s,
        );
        if !pass && first_fail.is_none() {
            first_fail = Some(view.id.clone());
        }
        all_ok &= pass;
        let mut data = serde_json::to_value(&s)?;
        data["pass"] = json!(pass);
        per.insert(view.id.clone(), data);
    }
    fs::write(dir.join("files.json"), serde_json::to_vec_pretty(&files)?)?;
    let cause = worst.failure_cause(
        plan.limits.min_iou,
        plan.limits.min_ssim,
        plan.limits.max_over10_pct,
    );
    Ok(EvalSummary {
        passed_all: all_ok,
        stage_reached: "camera_lod",
        views_evaluated: per.len(),
        views_total: plan.views.len(),
        worst,
        worst_view,
        worst_ratio,
        failure_cause: cause,
        per,
        first_failing_view: first_fail,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_camera_ids_limits_and_modes_before_rendering() {
        let plan = json!({"views":[{"id":"front","eye":[1,2,3],"target":[0,0,0],"ev":0,"size":[100,100],"fov":45}],"variants":[{}]});
        let mut p: Plan = serde_json::from_value(plan).unwrap();
        assert!(p.validate().is_ok());
        let mut v = p.views[0].clone();
        v.id = "FRONT".into();
        p.views.push(v);
        assert!(p.validate().is_err());
        p.views.pop();
        p.variants[0].budget = Some(15000);
        assert!(p.validate().is_err());
        p.camera_radius = Some(0.);
        assert!(p.validate().is_ok());
        p.variants[0] = serde_json::from_value(json!({"retopology":{"triangles":1000}})).unwrap();
        assert!(p.validate().is_err());
        p.camera_radius = None;
        assert!(p.validate().is_ok());
        p.variants[0].samples = 8;
        assert!(p.validate().is_err());
        p.variants[0].samples = 0;
        p.variants[0].retopology.as_mut().unwrap().refit = 1.1;
        assert!(p.validate().is_err());
        p.variants[0].retopology = None;
        p.views[0].id = "../test".into();
        assert!(p.validate().is_err());
    }

    #[test]
    fn strided_order_covers_all_indices_starting_with_extremes() {
        let ord = strided_order(48);
        assert_eq!(ord.len(), 48);
        assert_eq!(ord[0], 0);
        assert_eq!(ord[1], 32);
        let uniq: BTreeSet<_> = ord.iter().copied().collect();
        assert_eq!(uniq.len(), 48);
    }

    #[test]
    fn validates_deadline_search_and_held_out_disjoint_ids() {
        let plan = json!({
            "views":[{"id":"hero","eye":[1,2,3],"target":[0,0,0],"ev":2.8,"size":[100,100],"fov":45}],
            "held_out_views":[{"id":"unseen_a","eye":[-1,2,3],"target":[0,0,0],"ev":2.8,"size":[100,100],"fov":45}],
            "search":{"budget_seconds":38.0,"target_min_triangles":15000,"target_max_triangles":20000}
        });
        let mut p: Plan = serde_json::from_value(plan).unwrap();
        assert!(p.validate().is_ok());
        p.held_out_views[0].id = "HERO".into();
        assert!(p.validate().is_err());
    }

    #[test]
    fn cross_stage_worst_view_keeps_earlier_higher_ratio_view() {
        let limits = Limits::default();
        let mut worst = worst_init();
        let mut worst_view = String::new();
        let mut worst_ratio = -1.0f64;

        let fast_detail = Score {
            iou: 0.999998,
            ssim: 0.9992,
            over10_pct: 0.0274,
            mae: 0.03,
            peak: 60,
            delta_e_mean: 0.02,
            delta_e_p95: 0.0,
            delta_e_over3_pct: 0.01,
            fg_pct: 70.0,
        };
        let pt_studio = Score {
            iou: 1.0,
            ssim: 0.9996,
            over10_pct: 0.0221,
            mae: 0.02,
            peak: 50,
            delta_e_mean: 0.01,
            delta_e_p95: 0.0,
            delta_e_over3_pct: 0.01,
            fg_pct: 39.2,
        };
        record_view_worst(
            &mut worst,
            &mut worst_view,
            &mut worst_ratio,
            &limits,
            "bright_detail",
            &fast_detail,
        );
        record_view_worst(
            &mut worst,
            &mut worst_view,
            &mut worst_ratio,
            &limits,
            "studioFront",
            &pt_studio,
        );
        assert_eq!(worst_view, "bright_detail");
        assert!((worst.over10_pct - 0.0274).abs() < 1e-9);
    }

    #[test]
    fn held_out_failure_blocks_explicit_variant_promotion() {
        let fail_ho = json!({ "passed": false, "worst_view": "bright_front" });
        let (promoted, rejected, ok) = resolve_explicit_acceptance(Some((0, 38500)), Some(&fail_ho));
        assert_eq!(promoted, None);
        assert_eq!(rejected, Some((0, 38500)));
        assert!(!ok);

        let pass_ho = json!({ "passed": true, "worst_view": "bright_front" });
        let (promoted, rejected, ok) = resolve_explicit_acceptance(Some((0, 38500)), Some(&pass_ho));
        assert_eq!(promoted, Some((0, 38500)));
        assert_eq!(rejected, None);
        assert!(ok);

        let (promoted, rejected, ok) = resolve_explicit_acceptance(Some((0, 38500)), None);
        assert_eq!(promoted, Some((0, 38500)));
        assert_eq!(rejected, None);
        assert!(ok);
    }

    #[test]
    fn held_out_failure_blocks_deadline_target_and_fallback_promotion() {
        let fail_ho = json!({ "passed": false });
        let pass_ho = json!({ "passed": true });

        // Target passes planned views but fails held-out -> never promoted!
        let a = resolve_deadline_acceptance(Some((0, 38500)), Some(&fail_ho), None, None);
        assert_eq!(a.promoted_target, None);
        assert_eq!(a.rejected_target_held_out, Some((0, 38500)));
        assert_eq!(a.promoted_fallback, None);

        // Target passes both planned and held-out -> promoted!
        let b = resolve_deadline_acceptance(Some((0, 38500)), Some(&pass_ho), None, None);
        assert_eq!(b.promoted_target, Some((0, 38500)));
        assert_eq!(b.rejected_target_held_out, None);

        // Target fails planned, fallback passes planned but fails held-out -> fallback NOT approved!
        let c = resolve_deadline_acceptance(None, None, Some((8, 38500)), Some(&fail_ho));
        assert_eq!(c.promoted_target, None);
        assert_eq!(c.promoted_fallback, None);
        assert_eq!(c.rejected_fallback_held_out, Some((8, 38500)));

        // Target fails planned, fallback passes both planned and held-out -> fallback approved!
        let d = resolve_deadline_acceptance(None, None, Some((8, 38500)), Some(&pass_ho));
        assert_eq!(d.promoted_target, None);
        assert_eq!(d.promoted_fallback, Some((8, 38500)));
        assert_eq!(d.rejected_fallback_held_out, None);
    }
}
