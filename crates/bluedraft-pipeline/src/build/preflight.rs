//! Resolve the same inputs for the read-only check and the real build.
//! No tool execution, generated files or cache lookups here.
use super::{resolve_root_sculta, resolve_script, BuildOptions};
use anyhow::{bail, Context, Result};
use bluedraft_engine::{
    dfm::DfmProcess,
    hierarchy::{load_spec_file, solve_recursive_at_depth, RecursiveSolveReport},
    schema::{BlueprintSpec, DetailLevel, MaterialClass},
    solve::solve_blueprint,
};
use bluedraft_project::recipe;
use bluedraft_toolchain::{find_in_path, resolve_baker, resolve_ecad_runner};
use serde::Serialize;
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Serialize)]
pub struct Diagnostic {
    pub severity: &'static str,
    pub code: &'static str,
    pub path: PathBuf,
    pub line: Option<usize>,
    pub message: String,
}

#[derive(Debug, Serialize)]
pub struct GeometryInput {
    pub blueprint: PathBuf,
    pub kind: &'static str,
    pub source: PathBuf,
    pub libraries: Vec<String>,
    pub bindings: BTreeSet<String>,
    pub imports: BTreeSet<PathBuf>,
}

#[derive(Debug, Serialize)]
pub struct PreflightReport {
    pub passed: bool,
    pub native_only: bool,
    pub geometry: Vec<GeometryInput>,
    pub diagnostics: Vec<Diagnostic>,
}

impl PreflightReport {
    fn new(native_only: bool) -> Self {
        Self {
            passed: true,
            native_only,
            geometry: vec![],
            diagnostics: vec![],
        }
    }

    fn issue(
        &mut self,
        error: bool,
        code: &'static str,
        path: &Path,
        line: Option<usize>,
        message: impl Into<String>,
    ) {
        self.passed &= !error;
        self.diagnostics.push(Diagnostic {
            severity: if error { "error" } else { "warning" },
            code,
            path: path.into(),
            line,
            message: message.into(),
        });
    }

    fn error(&mut self, code: &'static str, path: &Path, message: impl Into<String>) {
        self.issue(true, code, path, None, message);
    }

    fn hook(&mut self, path: &Path, stage: &str) {
        if !path.is_file() {
            self.error("missing_hook", path, format!("Missing {stage} dependency"));
        } else {
            self.issue(
                self.native_only,
                "external_script",
                path,
                None,
                format!("{stage} uses an external hook. Review it before running a trusted build."),
            );
        }
    }

    pub fn summary(&self) -> String {
        let mut lines = vec![format!(
            "BlueDraft preflight {} ({} geometry inputs)",
            if self.passed { "PASS" } else { "BLOCKED" },
            self.geometry.len()
        )];
        for d in &self.diagnostics {
            let suffix = d.line.map(|n| format!(":{n}")).unwrap_or_default();
            lines.push(format!(
                "  [{}] {} {}{}  {}",
                d.severity,
                d.code,
                d.path.display(),
                suffix,
                d.message
            ));
        }
        lines.join("\n")
    }
}

/// A measured dimension must be traceable to this capture. A width anchor
/// only supports the root width and only when the solved value agrees.
/// Raw depth returns do not prove a named part or a joint was measured.
/// When a root `bluedraft.evidence.v1` ledger is also bound, vars/parts certified
/// by authoritative non-capture evidence are accepted without relaxing unobserved,
/// proxy, or damage-preservation gates.
fn check_spatial(
    review: &bluedraft_engine::spatial::Interpretation,
    spec: &BlueprintSpec,
    path: &Path,
    prefix: &str,
    certified_vars: Option<&BTreeSet<String>>,
    certified_parts: Option<&BTreeSet<String>>,
    report: &mut PreflightReport,
) {
    use bluedraft_engine::{
        evidence::{canonical_part_target, canonical_var_target},
        schema::{Provenance, VarInput},
        spatial::Action,
    };
    let root = prefix.is_empty();
    let width = if root && review.width_mm.is_some() {
        solve_blueprint(spec)
            .ok()
            .and_then(|s| s.vars.get("W").copied())
            .map(|v| v * spec.meta.units.to_mm())
    } else {
        None
    };
    for (key, var) in &spec.vars {
        let ev_certified = certified_vars
            .is_some_and(|set| set.contains(&canonical_var_target(prefix, key)));
        if matches!(var,VarInput::Detailed(d) if d.provenance==Provenance::Measured)
            && !ev_certified
            && !(key == "W"
                && width
                    .zip(review.width_mm)
                    .is_some_and(|(a, b)| (a - b).abs() <= 0.001))
        {
            report.error(
                "spatial_measurement",
                path,
                format!("{key} is labelled MEASURED without matching evidence. Use INFERRED or provide the measured width."),
            );
        }
    }
    for part in &spec.parts {
        let ev_certified = certified_parts
            .is_some_and(|set| set.contains(&canonical_part_target(prefix, &part.id)));
        if part.provenance == Provenance::Measured && !ev_certified {
            report.error(
                "spatial_measurement",
                path,
                format!("{} has no whole-part measurement in the capture", part.id),
            );
        }
        if review.claims.iter().any(|c| {
            c.action == Action::PreserveUnknown
                && (c.target == part.id || c.target == review.subject)
        }) && part.detail_level != DetailLevel::Proxy
        {
            report.error(
                "spatial_unobserved",
                path,
                format!(
                    "{} overlaps an unresolved region. Keep it as a proxy.",
                    part.id
                ),
            );
        }
    }
    if spec.layout.is_some()
        && review
            .claims
            .iter()
            .any(|c| c.action == Action::PreserveUnknown && c.target == review.subject)
    {
        report.error(
            "spatial_unobserved",
            path,
            "The subject is a proxy. Detailed layout geometry is unsupported.",
        );
    }
    if !spec.joints.is_empty() && review.observed_joints.is_empty() {
        report.issue(
            false,
            "spatial_motion_inferred",
            path,
            None,
            "No joint motion was verified. Any authored animation remains hypothetical.",
        );
    }
}

/// A read-only static check. Diagnostics are returned even when the root cannot parse.
pub fn preflight(spec_path: &Path, opts: &BuildOptions) -> PreflightReport {
    let mut report = PreflightReport::new(opts.native_only);
    if let Err(e) = Inputs::resolve(spec_path, opts, &mut report) {
        let multi = diagnose_raw_toml_schema(spec_path, &mut report);
        if multi == 0 {
            report.error("invalid_blueprint", spec_path, format!("{e:#}"));
        } else {
            report.issue(
                false,
                "invalid_blueprint_summary",
                spec_path,
                None,
                format!("Fix the {multi} schema error(s) above in one pass (original parse stop: {e:#})."),
            );
        }
        if let Some(dir) = spec_path.parent() {
            validate_bake_config_preflight(&dir.join("bake_config.json"), None, &mut report);
            validate_production_plan_preflight(&dir.join("production.json"), None, &mut report);
        }
    } else if report.passed && !opts.strict {
        // The strict path already verified the complete solve and its contracts.
        if let Err(e) = solve_recursive_at_depth(spec_path, opts.max_depth) {
            report.error("solve_failed", spec_path, format!("{e:#}"));
        }
    }
    report
}

pub(super) struct Recipe {
    pub key: String,
    pub path: PathBuf,
    pub output: PathBuf,
    pub source: String,
    pub generated: bool,
    pub base: PathBuf,
    pub imports: BTreeSet<PathBuf>,
}

#[derive(Default)]
pub(super) struct Inputs {
    interpretation: Option<bluedraft_engine::spatial::Interpretation>,
    pub evidence: Option<bluedraft_engine::evidence::LoadedEvidence>,
    pub reference_intent: Option<bluedraft_engine::evidence::LoadedReferenceIntent>,
    scopes: Vec<bluedraft_engine::evidence::OwnedSpecScope>,
    pub layout_bake: Option<serde_json::Value>,
    pub contracts: Option<RecursiveSolveReport>,
    pub root_glb: PathBuf,
    pub child_specs: BTreeSet<PathBuf>,
    pub child_glbs: BTreeSet<PathBuf>,
    pub recipes: Vec<Recipe>,
    pub decals: Option<PathBuf>,
    pub bake_config: PathBuf,
    pub baker: Option<PathBuf>,
    pub post_bake: Option<PathBuf>,
    pub ecad_parts: Vec<(String, PathBuf)>,
    pub runner: Option<PathBuf>,
    pub depth_tag: String,
    pub out_stem: String,
    visits: usize,
}

fn stem(path: &Path) -> &str {
    let s = path.file_stem().and_then(|s| s.to_str()).unwrap_or("asset");
    s.strip_suffix(".bp").unwrap_or(s)
}

impl Inputs {
    pub fn checked(path: &Path, opts: &BuildOptions) -> Result<(Self, BlueprintSpec)> {
        let mut report = PreflightReport::new(opts.native_only);
        let resolved = Self::resolve(path, opts, &mut report)?;
        if !report.passed {
            bail!("{}", report.summary());
        }
        Ok(resolved)
    }

    fn resolve(
        path: &Path,
        opts: &BuildOptions,
        report: &mut PreflightReport,
    ) -> Result<(Self, BlueprintSpec)> {
        let path = path.canonicalize()?;
        let dir = path.parent().context("expected a blueprint file")?;
        let spec = load_spec_file(&path)?;
        let cfg = spec.build.clone().unwrap_or_default();
        let name = cfg.output_stem.as_deref().unwrap_or_else(|| stem(&path));
        let depth_tag = opts.max_depth.map(|v| format!("_L{v}")).unwrap_or_default();
        let out_stem = format!("{name}{depth_tag}");
        let root = if spec.layout.is_some() {
            Some(path.clone())
        } else {
            resolve_root_sculta(dir, name, &cfg)
        };
        let root_glb = if spec.layout.is_some() {
            dir.join(format!("{name}.glb"))
        } else {
            root.as_ref()
                .map(|p| p.with_extension("glb"))
                .unwrap_or_else(|| dir.join(format!("{name}_root.glb")))
        };
        // A complete form set is its own source. A declared recipe or an
        // existing rigid template takes precedence over blank materials.
        let from_forms =
            root.is_none() && !root_glb.exists() && bluedraft_engine::forms::standalone(&spec);
        let root = if from_forms { Some(path.clone()) } else { root };
        let root_glb = if from_forms { path.clone() } else { root_glb };
        let raw = dir.join(format!("{out_stem}_raw.glb"));
        let assembled = root.is_none() && !root_glb.is_file() && raw.is_file();
        let mut plan = Self {
            root_glb,
            depth_tag,
            out_stem,
            ..Default::default()
        };
        let adjacent = bluedraft_engine::spatial::project_report(&path);
        if let Some(file) = opts.interpretation.as_ref().or(adjacent.as_ref()) {
            match bluedraft_engine::spatial::load(file) {
                Ok(review) => {
                    for claim in &review.claims {
                        if claim.blocking {
                            report.error(
                                "spatial_unresolved",
                                file,
                                format!("{} — {}", claim.id, claim.message),
                            );
                        }
                        if claim.decision.as_ref().is_some_and(|d| {
                            d.choice == bluedraft_engine::spatial::Choice::PreserveDamage
                        }) {
                            report.issue(
                                false,
                                "spatial_preserve_damage",
                                file,
                                None,
                                format!("{} must retain damage. Compare the geometry against the source before sign-off.", claim.target),
                            );
                        }
                    }
                    plan.interpretation = Some(review);
                }
                Err(e) => report.error("invalid_interpretation", file, format!("{e:#}")),
            }
        }
        if let Some(revision) = spec
            .layout
            .as_ref()
            .and_then(|l| l.spatial_revision.as_deref())
        {
            if plan.interpretation.as_ref().map(|i| i.revision.as_str()) != Some(revision) {
                report.error("spatial_binding",&path,"Missing or changed spatial evidence. Re-emit the layout against the current review.".to_string());
            }
        } else if plan.interpretation.as_ref().is_some_and(|i| {
            !i.marks.is_empty()
                || i.automatic
                    .as_ref()
                    .is_some_and(|o| o.assembly.is_some() || o.projection.is_some())
        }) {
            report.error(
                "spatial_binding",
                &path,
                "A marked capture requires a bound layout. Run bluedraft spatial emit-layout."
                    .to_string(),
            );
        }
        match bluedraft_engine::evidence::load_adjacent_reference_intent(&path) {
            Ok(opt) => plan.reference_intent = opt,
            Err(e) => report.error(e.intent_code(), e.path(), e.message()),
        }
        match bluedraft_engine::evidence::load_bound_evidence(
            &path,
            &spec,
            opts.evidence.as_deref(),
        ) {
            Ok(Some(ev)) => plan.evidence = Some(ev),
            Ok(None) => {
                if let Some(ri) = &plan.reference_intent {
                    if ri.intent.objective.requires_evidence_binding() {
                        report.error(
                            "missing_evidence_binding",
                            &path,
                            format!(
                                "Adjacent {} (objective: {:?}) requires root [meta].evidence binding (e.g. evidence = \"evidence.json\").",
                                bluedraft_engine::evidence::REFERENCE_INTENT_FILE,
                                ri.intent.objective.as_str()
                            ),
                        );
                    }
                }
            }
            Err(e) => report.error(e.code(), e.path(), e.message()),
        }
        let source = root.unwrap_or_else(|| {
            if assembled {
                raw
            } else {
                plan.root_glb.clone()
            }
        });
        if assembled {
            report.issue(
                false,
                "preassembled",
                &source,
                None,
                "Using supplied raw assembly. Child meshes will not be rebuilt.",
            );
        }
        plan.visit(
            &path,
            &spec,
            "root",
            Some(source),
            opts.max_depth,
            &mut Vec::new(),
            assembled,
            report,
        );
        let mut certified_vars: Option<BTreeSet<String>> = None;
        let mut certified_parts: Option<BTreeSet<String>> = None;
        if let Some(ev) = &plan.evidence {
            let eval = bluedraft_engine::evidence::evaluate_evidence_with_intent(
                ev,
                &plan.scopes,
                plan.interpretation.as_ref(),
                plan.reference_intent.as_ref(),
            );
            for issue in &eval.blocking {
                report.error(issue.code, &issue.path, issue.message.clone());
            }
            for warn in &eval.warnings {
                report.issue(false, warn.code, &warn.path, None, warn.message.clone());
            }
            certified_vars = Some(eval.certified_vars);
            certified_parts = Some(eval.certified_parts);
        }
        if let Some(review) = &plan.interpretation {
            for scope in &plan.scopes {
                check_spatial(
                    review,
                    &scope.spec,
                    &scope.path,
                    &scope.prefix,
                    certified_vars.as_ref(),
                    certified_parts.as_ref(),
                    report,
                );
            }
        }
        if plan.evidence.is_none()
            && plan.interpretation.is_none()
            && plan
                .reference_intent
                .as_ref()
                .is_none_or(|ri| !ri.intent.objective.requires_evidence_binding())
            && spec.meta.evidence.is_none()
            && opts.evidence.is_none()
        {
            for scope in &plan.scopes {
                let (m_vars, m_parts) =
                    bluedraft_engine::evidence::count_measured_items(&scope.spec);
                if m_vars + m_parts > 0 {
                    report.issue(
                        false,
                        "unbound_measured",
                        &scope.path,
                        None,
                        format!(
                            "Blueprint declares {} MEASURED variable(s) and {} MEASURED part(s) without a bound [meta].evidence file. Bind evidence = \"evidence.json\" to enforce machine-checked provenance.",
                            m_vars, m_parts
                        ),
                    );
                }
            }
        }
        if !plan.recipes.is_empty() && find_in_path("sculta").is_none() {
            report.issue(
                opts.native_only,
                "missing_tool",
                &path,
                None,
                "Install sculta on PATH for a fresh geometry build.",
            );
        }

        if !opts.skip_dfm && opts.dfm_process.is_none() {
            if let Some(proc) = &cfg.dfm_process {
                if let Err(e) = DfmProcess::parse(proc) {
                    report.error("unsupported_operation", &path, e.to_string());
                }
            }
        }
        plan.ecad_parts = spec
            .parts
            .iter()
            .filter(|p| opts.max_depth != Some(0) && p.detail_level != DetailLevel::Proxy)
            .filter_map(|p| {
                p.ecad_source
                    .as_ref()
                    .map(|src| (p.id.clone(), dir.join(src)))
            })
            .collect();
        if !plan.ecad_parts.is_empty() {
            for (_, src) in &plan.ecad_parts {
                if !src.is_file() {
                    report.error("missing_ecad", src, "Missing circuit source");
                }
            }
            plan.runner = resolve_ecad_runner(dir, cfg.ecad_runner.as_deref());
            if let Some(r) = &plan.runner {
                report.hook(r, "ECAD source processing");
            } else {
                report.error("missing_tool", &path, "ECAD sources require bluedraft-ecad");
            }
        }
        // The decal stage runs independently, including with --skip-bake.
        plan.decals = resolve_script(
            dir,
            cfg.decal_script.as_deref(),
            &["make_*_decals.py", "make_decals.py"],
        );
        if let Some(ds) = &plan.decals {
            report.hook(ds, "Decals");
        }
        plan.bake_config = dir.join(cfg.bake_config.as_deref().unwrap_or("bake_config.json"));
        if !opts.skip_bake
            && (plan.layout_bake.is_some()
                || cfg.bake_config.is_some()
                || plan.bake_config.exists())
        {
            if plan.layout_bake.is_none() && !plan.bake_config.is_file() {
                report.error(
                    "missing_config",
                    &plan.bake_config,
                    "Missing bake configuration",
                );
            } else if plan.bake_config.is_file() {
                validate_bake_config_preflight(&plan.bake_config, Some(&spec), report);
            }
            plan.baker = resolve_baker(dir, cfg.baker_script.as_deref());
            match &plan.baker {
                None => report.error(
                    "missing_tool",
                    &plan.bake_config,
                    "Set BLUEDRAFT_BAKER or install bluedraft-baker on PATH.",
                ),
                Some(p) if !native_baker(dir, p, cfg.baker_script.is_some()) => {
                    report.hook(p, "Baker override")
                }
                _ => {}
            }
            plan.post_bake = resolve_script(
                dir,
                cfg.post_bake_script.as_deref(),
                &["apply_*_optics.py", "post_bake.py"],
            );
            if let Some(pb) = &plan.post_bake {
                report.hook(pb, "Post-bake");
            }
        }
        validate_sim_displays_preflight(&path, &spec, report);
        validate_production_plan_preflight(&dir.join("production.json"), Some(&spec), report);
        for job in &plan.recipes {
            if job.imports.contains(&job.output)
                || job
                    .imports
                    .contains(&dir.join(format!("{}_raw.glb", plan.out_stem)))
            {
                report.error(
                    "output_collision",
                    &job.path,
                    "A supplied mesh would be overwritten. Give the source mesh its own filename.",
                );
            }
            validate_sculta_common_pitfalls(&job.path, &job.source, report);
        }
        if report.passed && opts.strict {
            match solve_recursive_at_depth(&path, opts.max_depth) {
                Err(e) => report.error("solve_failed", &path, format!("{e:#}")),
                Ok(rec) if !rec.all_passed => report.error(
                    "constraint_failed",
                    &path,
                    format!("Strict solve failed ({} root constraint failures). Check bluedraft solve --recursive. {:?}",rec.root_fail_count,rec.contract_errors),
                ),
                Ok(rec) => plan.contracts=Some(rec),
            }
        }
        Ok((plan, spec))
    }

    // A repeated instance may have a different sub_glb or remaining depth.
    // Walk every active slot, but compile each unique output only once.
    #[allow(clippy::too_many_arguments)]
    fn visit(
        &mut self,
        path: &Path,
        spec: &BlueprintSpec,
        id: &str,
        source: Option<PathBuf>,
        depth: Option<u32>,
        stack: &mut Vec<PathBuf>,
        assembled: bool,
        report: &mut PreflightReport,
    ) {
        if assembled && bluedraft_engine::forms::enabled(spec) {
            report.error("preassembled_forms",path,"Supply local geometry for editable forms. A flattened assembly cannot regenerate individual forms.");
        }
        if !stack.is_empty() && spec.meta.evidence.is_some() {
            report.error(
                "child_evidence_unsupported",
                path,
                "Only the root blueprint may bind [meta].evidence; record nested targets (e.g. 'child/part:id') in the root evidence file.",
            );
        }
        let scope_prefix = if stack.is_empty() {
            String::new()
        } else {
            id.to_owned()
        };
        if !self.scopes.iter().any(|s| s.prefix == scope_prefix) {
            let solved_vars = solve_blueprint(spec).map(|s| s.vars).unwrap_or_default();
            self.scopes.push(bluedraft_engine::evidence::OwnedSpecScope {
                prefix: scope_prefix,
                path: path.to_path_buf(),
                spec: spec.clone(),
                solved_vars,
            });
        }
        self.visits += 1;
        if self.visits > 4096 || stack.len() > 64 || stack.iter().any(|p| p == path) {
            report.error(
                "recursive_assembly",
                path,
                "Cycle or expansion limit reached",
            );
            return;
        }
        let dir = path.parent().unwrap();
        if let Some(cfg) = &spec.build {
            for key in cfg.unsupported.keys() {
                report.issue(
                    report.native_only,
                    "unsupported_operation",
                    path,
                    None,
                    format!("Unknown [build].{key}. Check bluedraft schema."),
                );
            }
        }
        if let Some(source) = source {
            if !report
                .geometry
                .iter()
                .any(|g| g.blueprint == path && g.source == source)
            {
                let layout = source == path && spec.layout.is_some();
                let forms_only =
                    source == path && !layout && bluedraft_engine::forms::standalone(spec);
                let recipe = layout || source.extension().is_some_and(|x| x == "sculta");
                let mut input = GeometryInput {
                    blueprint: path.into(),
                    kind: if forms_only {
                        "forms"
                    } else if layout {
                        "layout"
                    } else if recipe {
                        "sculta"
                    } else {
                        "glb"
                    },
                    source: source.clone(),
                    libraries: vec![],
                    bindings: BTreeSet::new(),
                    imports: BTreeSet::new(),
                };
                if !source.is_file() {
                    let hint = if stack.is_empty() {
                        format!(
                            "Supply a root Sculta recipe, a root GLB or {}_raw.glb.",
                            self.out_stem
                        )
                    } else {
                        format!(
                            "Supply the expanded geometry for {id}, or mark the part as a proxy."
                        )
                    };
                    report.error("missing_geometry", &source, hint);
                } else if recipe {
                    let out = if stack.is_empty() {
                        self.root_glb.clone()
                    } else {
                        dir.join(format!("{}.glb", stem(path)))
                    };
                    if !stack.is_empty() {
                        self.child_glbs.insert(out.clone());
                    }
                    if self.recipes.iter().any(|r| r.output == out) {
                        report.error(
                            "output_collision",
                            &out,
                            "Two recipes target the same output.",
                        );
                    } else {
                        let inspected = if layout {
                            bluedraft_engine::layout::resolved(spec).map(|compiled| {
                                if let Some(review) = &self.interpretation {
                                    use bluedraft_engine::spatial::Action;
                                    for claim in &review.claims {
                                        let target = &claim.target;
                                        if claim.action == Action::PreserveUnknown
                                            && compiled.solids.iter().any(|solid| &solid.id == target || &solid.layer == target)
                                        {
                                            report.error(
                                                "spatial_unobserved",
                                                path,
                                                format!("Layout solid or layer {target} has no observed surface."),
                                            );
                                        }
                                    }
                                }
                                input.bindings = compiled.bindings;
                                if stack.is_empty()
                                    && spec
                                        .build
                                        .as_ref()
                                        .and_then(|c| c.bake_config.as_ref())
                                        .is_none()
                                    && !dir.join("bake_config.json").exists()
                                {
                                    self.layout_bake = Some(compiled.bake);
                                }
                                (compiled.sculta, true)
                            })
                        } else {
                            inspect_recipe(&mut input, spec, report)
                        };
                        match inspected {
                            Ok((text, generated)) => self.recipes.push(Recipe {
                                key: format!("sculta:{id}"),
                                path: source.clone(),
                                output: out,
                                source: text,
                                generated,
                                base: dir.to_owned(),
                                imports: input.imports.clone(),
                            }),
                            Err(e) => report.error("invalid_recipe", &source, format!("{e:#}")),
                        }
                    }
                } else if forms_only {
                    // Validated below without opening the blueprint as a GLB.
                } else if source.extension().is_none_or(|x| x != "glb") {
                    report.error(
                        "unsupported_operation",
                        &source,
                        "Use a .sculta recipe or supplied .glb geometry.",
                    );
                } else {
                    check_glb(&source, report);
                    if !stack.is_empty() {
                        self.child_glbs.insert(source.clone());
                    }
                }
                if bluedraft_engine::forms::enabled(spec) {
                    let template =
                        (!recipe && !forms_only && source.is_file()).then_some(source.as_path());
                    match bluedraft_engine::forms::preflight(spec, template) {
                        Ok(bindings) => input.bindings.extend(bindings),
                        Err(err) => report.error("invalid_form", path, format!("{err:#}")),
                    }
                }
                report.geometry.push(input);
            }
        }
        if depth == Some(0) {
            return;
        }
        stack.push(path.to_owned());
        for part in spec
            .parts
            .iter()
            .filter(|p| p.detail_level == DetailLevel::Expanded)
        {
            if self.visits > 4096 {
                break;
            }
            let child_id = if stack.len() == 1 {
                part.id.clone()
            } else {
                format!("{id}/{}", part.id)
            };
            let supplied = part.sub_glb.as_ref().map(|s| dir.join(s));
            let Some(rel) = &part.sub_blueprint else {
                if assembled || part.ecad_source.is_some() {
                    continue;
                }
                if let Some(glb) = supplied {
                    check_glb(&glb, report);
                    self.child_glbs.insert(glb.clone());
                    report.geometry.push(GeometryInput {
                        blueprint: path.into(),
                        source: glb,
                        kind: "glb",
                        libraries: vec![],
                        bindings: BTreeSet::new(),
                        imports: BTreeSet::new(),
                    });
                } else {
                    report.error(
                        "missing_geometry",
                        path,
                        format!("Expanded part {child_id} needs sub_blueprint or sub_glb."),
                    );
                }
                continue;
            };
            let child = dir.join(rel);
            let Ok(child) = child.canonicalize() else {
                report.error(
                    "missing_blueprint",
                    &child,
                    format!("Missing child blueprint for {child_id}"),
                );
                continue;
            };
            let sub = match load_spec_file(&child) {
                Ok(s) => s,
                Err(e) => {
                    report.error("invalid_blueprint", &child, format!("{e:#}"));
                    continue;
                }
            };
            self.child_specs.insert(child.clone());
            let base = child.parent().unwrap();
            let shape = base.join(format!("{}.glb", stem(&child)));
            let recipe = base.join(format!("{}.sculta", stem(&child)));
            let custom = sub
                .build
                .as_ref()
                .and_then(|b| b.root_sculta.as_ref())
                .map(|name| base.join(name));
            let geometry = if assembled {
                None
            } else if supplied.as_ref().is_some_and(|s| *s != shape) {
                supplied
            } else if sub.layout.is_some() {
                Some(child.clone())
            } else if custom.is_some() {
                custom
            } else if recipe.is_file() {
                Some(recipe)
            } else if !shape.is_file() && child.with_extension("glb").is_file() {
                Some(child.with_extension("glb"))
            } else if !shape.exists()
                && supplied.is_none()
                && bluedraft_engine::forms::standalone(&sub)
            {
                Some(child.clone())
            } else {
                Some(shape)
            };
            self.visit(
                &child,
                &sub,
                &child_id,
                geometry,
                depth.map(|n| n - 1),
                stack,
                assembled,
                report,
            );
        }
        stack.pop();
    }
}

// Static operation vocabulary for Sculta Pipe 0.4.6. This deliberately does
// not run the mesh evaluator. Only literal import paths are inspected.
const OPERATIONS: &str =
    "box cyl cylinder prism cone frustum sphere torus revolve arc_tube tube extrude2d pipe
    hollow_cyl loft sheet thread helix sweep text3d text gear load import load_scene
    load_solid bezier nurbs bspline clearance section features facts checkpoint rollback undo
    units unit del remove group inst instance between tangents decal_anchor anchor sqrt sin
    cos tan asin acos atan atan2 abs deg rad floor ceil round min max clamp pow rand range
    add union cut sub diff intersect bevel shell extrude inset subsurf subdiv move translate
    rot rotate scale align_z0 align on place_on mat material color mirror pattern_linear
    array pattern_radial radial decimate lod smooth flat solidify deform unwrap uv vcolor
    bake_color remesh bisect pivot";

fn inspect_recipe(
    input: &mut GeometryInput,
    spec: &BlueprintSpec,
    report: &mut PreflightReport,
) -> Result<(String, bool)> {
    let dir = input.blueprint.parent().unwrap();
    if let Some(cfg) = &spec.build {
        input.libraries = cfg.geometry_libraries.clone();
    }
    let mut text = recipe::library_source(dir, spec.build.as_ref())?;
    let source = fs::read_to_string(&input.source)?;
    if !source.lines().any(|l| !recipe::code(l).trim().is_empty()) {
        report.error("missing_geometry", &input.source, "The recipe is empty.");
    }
    let mut known: BTreeSet<String> = OPERATIONS.split_whitespace().map(str::to_string).collect();
    for line in text.lines().chain(source.lines()) {
        if let Some(name) = recipe::definition(&recipe::code(line)) {
            if !known.insert(name.to_string()) {
                report.issue(
                    report.native_only,
                    "duplicate_function",
                    &input.source,
                    None,
                    format!("Function {name} shadows another definition."),
                );
            }
        }
    }
    // Report the original library/location, rather than synthetic merged line numbers.
    for library in &input.libraries {
        let path = dir.join(library);
        check_operations(
            &path,
            &fs::read_to_string(&path)?,
            &known,
            report,
            dir,
            &mut input.imports,
        );
    }
    check_operations(
        &input.source,
        &source,
        &known,
        report,
        dir,
        &mut input.imports,
    );
    // Read the declared variables first so that a typo in another binding
    // does not hide the remaining diagnostics.

    let mut valid = true;
    for (i, line) in source.lines().enumerate() {
        let error = match recipe::binding(line) {
            Err(e) => e.to_string(),
            Ok(Some((_, name))) if !spec.vars.contains_key(name) => format!(
                "Unknown # @bluedraft variable {name}. Declare it in [vars] or fix the binding."
            ),
            Ok(Some((_, name))) => {
                input.bindings.insert(name.into());
                continue;
            }
            Ok(None) => continue,
        };
        valid = false;
        report.issue(true, "unbound_parameter", &input.source, Some(i + 1), error);
    }
    let unused: Vec<_> = spec
        .vars
        .keys()
        .filter(|k| !input.bindings.contains(*k))
        .cloned()
        .collect();
    if !unused.is_empty() {
        report.issue(
            false, "no_direct_binding", &input.source, None,
            format!("No direct geometry binding for {}. Layout-only and derived inputs can be intentional.",unused.join(", ")),
        );
    }
    let generated = !text.is_empty() || !input.bindings.is_empty();
    if valid && !input.bindings.is_empty() {
        let params = solve_blueprint(spec)?;
        text.push_str(&recipe::bind_sculta(&source, &params)?);
    } else {
        text.push_str(&source);
    }
    Ok((text, generated))
}

fn check_operations(
    path: &Path,
    source: &str,
    known: &BTreeSet<String>,
    report: &mut PreflightReport,
    dir: &Path,
    imports: &mut BTreeSet<PathBuf>,
) {
    for (i, line) in source.lines().enumerate() {
        let clean = recipe::code(line);
        for (offset, _) in clean.match_indices('(') {
            let prefix = clean[..offset].trim_end();
            let name = prefix
                .rsplit(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .next()
                .unwrap_or_default();
            if matches!(name, "load" | "import" | "load_scene" | "load_solid") {
                let arg = line[offset + 1..].trim_start();
                let arg = arg
                    .split_once('=')
                    .filter(|(k, _)| matches!(k.trim(), "path" | "file"))
                    .map_or(arg, |(_, v)| v.trim_start());
                if let Some(file) = quoted_path(arg) {
                    let file = dir.join(file);
                    if !file.is_file() {
                        report.issue(
                            true,
                            "missing_geometry",
                            path,
                            Some(i + 1),
                            format!("Cannot load {}", file.display()),
                        );
                    }
                    if file.is_file() && file.extension().is_some_and(|e| e == "glb") {
                        check_glb(&file, report);
                    }
                    imports.insert(file);
                } else {
                    report.issue(
                        report.native_only, "unresolved_import",path,Some(i+1),
                        "Use a literal path relative to the blueprint for a reproducible mesh import.",
                    );
                }
            }
            if name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                && !known.contains(name)
            {
                report.issue(
                    report.native_only,"unsupported_operation",path,Some(i+1),
                    format!("Unknown Sculta operation {name}(). Check sculta spec or define a reusable def function."),
                );
            }
        }
    }
}

fn quoted_path(arg: &str) -> Option<&str> {
    let quote = arg.chars().next().filter(|c| matches!(c, '"' | '\''))?;
    let (path, rest) = arg[1..].split_once(quote)?;
    rest.trim_start().starts_with([',', ')']).then_some(path)
}

pub(super) fn native_baker(dir: &Path, program: &Path, project_override: bool) -> bool {
    use std::io::Read;
    // Trust the user's configured toolchain, never a look-alike in the project.
    let expected = format!("bluedraft-baker{}", std::env::consts::EXE_SUFFIX);
    if program.file_name().is_none_or(|s| s != expected.as_str())
        || (project_override && resolve_baker(dir, None).as_deref() != Some(program))
        || std::env::var_os("BLUEDRAFT_BAKER_SCRIPT").is_some_and(|s| !s.is_empty())
    {
        return false;
    }
    let mut magic = [0u8; 2];
    fs::File::open(program)
        .and_then(|mut f| f.read_exact(&mut magic))
        .is_ok()
        && &magic != b"#!"
}

fn check_glb(path: &Path, report: &mut PreflightReport) {
    use std::io::Read;
    if !path.is_file() {
        report.error("missing_geometry", path, "Supply the referenced GLB.");
        return;
    }
    let valid = (|| -> std::io::Result<bool> {
        let mut f = fs::File::open(path)?;
        let mut header = [0u8; 12];
        f.read_exact(&mut header)?;
        let size = u32::from_le_bytes(header[8..].try_into().unwrap()) as u64;
        Ok(&header[..8] == b"glTF\x02\0\0\0" && size >= 20 && size == f.metadata()?.len())
    })();
    if !matches!(valid, Ok(true)) {
        report.error(
            "invalid_geometry",
            path,
            "Missing or invalid glTF 2.0 binary header or file length.",
        );
    }
}

fn diagnose_raw_toml_schema(path: &Path, report: &mut PreflightReport) -> usize {
    let Ok(raw) = fs::read_to_string(path) else {
        return 0;
    };
    let Ok(val) = toml::from_str::<toml::Value>(&raw) else {
        return 0;
    };
    let Some(root) = val.as_table() else {
        return 0;
    };
    let mut found = 0usize;

    const VALID_UNITS: &[&str] = &["mm", "cm", "m"];
    const VALID_ROLES: &[&str] = &[
        "shell_outer",
        "shell",
        "outer_shell",
        "shell_lid",
        "lid",
        "internal",
        "removable",
        "non_manufactured",
        "fastener",
        "port_hardware",
        "hardware",
        "port",
        "control",
        "actuator",
        "mechanism",
        "optics",
        "display",
        "screen",
        "structure",
        "frame",
        "structural",
    ];
    const VALID_SHAPES: &[&str] = &["box", "rounded_box", "cylinder", "capsule", "sphere"];
    const VALID_MATERIALS: &[&str] = &[
        "matte_polymer",
        "matte_plastic",
        "plastic",
        "wood",
        "enamel",
        "glossy_polymer",
        "glossy_plastic",
        "anodized_metal",
        "anodized_aluminum",
        "aluminum",
        "brushed_steel",
        "brushed_metal",
        "stainless",
        "steel",
        "chrome",
        "dark_rubber",
        "rubber",
        "silicone",
        "pcb_fr4",
        "pcb",
        "fr4",
        "battery_cell",
        "battery",
        "copper_gold",
        "brass",
        "copper",
        "gold",
        "glass_optic",
        "glass",
        "clear_plastic",
        "emissive_led",
        "emissive",
        "led",
        "team_paint",
        "concrete_stone",
        "concrete",
        "stone",
    ];
    const VALID_DETAIL_LEVELS: &[&str] = &["proxy", "shell", "expanded"];
    const VALID_PROVENANCE: &[&str] = &["measured", "inferred", "solved", "standard"];
    const VALID_JOINT_KINDS: &[&str] = &[
        "hinge",
        "slide",
        "pop_pivot",
        "spin",
        "screw",
        "oscillate",
        "bayonet",
    ];
    const VALID_MOTION_PROFILES: &[&str] = &[
        "ping_pong",
        "momentary",
        "continuous",
        "ratchet_step",
        "flyback",
    ];
    const VALID_BUILD_KEYS: &[&str] = &[
        "forms",
        "root_sculta",
        "geometry_libraries",
        "bake_config",
        "baker_script",
        "decal_script",
        "post_bake_script",
        "output_stem",
        "bake_no_webp",
        "dfm_process",
        "emit_ecad",
        "ecad_runner",
        "ecad_strict",
    ];

    if let Some(meta) = root.get("meta").and_then(|v| v.as_table()) {
        if let Some(units) = meta.get("units").and_then(|v| v.as_str()) {
            if !VALID_UNITS.contains(&units) {
                found += 1;
                report.error(
                    "invalid_schema",
                    path,
                    format!("[meta].units = '{units}' is invalid. Valid values: mm, cm, m."),
                );
            }
        }
    }

    if let Some(parts) = root.get("parts").and_then(|v| v.as_array()) {
        for (i, part) in parts.iter().enumerate() {
            let Some(tbl) = part.as_table() else {
                continue;
            };
            let id = tbl
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| format!("part '{s}'"))
                .unwrap_or_else(|| format!("parts[{i}]"));
            if let Some(mc) = tbl.get("material_class").and_then(|v| v.as_str()) {
                if !VALID_MATERIALS.contains(&mc) {
                    found += 1;
                    report.error(
                        "invalid_schema",
                        path,
                        format!(
                            "{id}: unknown material_class '{mc}'. Canonical values: matte_polymer, glossy_polymer, anodized_metal, brushed_steel, dark_rubber, pcb_fr4, battery_cell, copper_gold, glass_optic, emissive_led, team_paint, concrete_stone."
                        ),
                    );
                }
            }
            if let Some(role) = tbl.get("role").and_then(|v| v.as_str()) {
                if !VALID_ROLES.contains(&role) {
                    found += 1;
                    report.error(
                        "invalid_schema",
                        path,
                        format!(
                            "{id}: unknown role '{role}'. Canonical values: shell_outer, shell_lid, internal, removable, non_manufactured, fastener, port_hardware, optics, structure."
                        ),
                    );
                }
            }
            if let Some(shape) = tbl.get("shape").and_then(|v| v.as_str()) {
                if !VALID_SHAPES.contains(&shape) {
                    found += 1;
                    report.error(
                        "invalid_schema",
                        path,
                        format!(
                            "{id}: unknown shape '{shape}'. Valid values: box, rounded_box, cylinder, capsule, sphere."
                        ),
                    );
                }
            }
            if let Some(dl) = tbl.get("detail_level").and_then(|v| v.as_str()) {
                if !VALID_DETAIL_LEVELS.contains(&dl) {
                    found += 1;
                    report.error(
                        "invalid_schema",
                        path,
                        format!("{id}: unknown detail_level '{dl}'. Valid values: proxy, shell, expanded."),
                    );
                }
            }
            if let Some(prov) = tbl.get("provenance").and_then(|v| v.as_str()) {
                if !VALID_PROVENANCE.contains(&prov.to_ascii_lowercase().as_str()) {
                    found += 1;
                    report.error(
                        "invalid_schema",
                        path,
                        format!("{id}: unknown provenance '{prov}'. Valid values: MEASURED, INFERRED, SOLVED, STANDARD."),
                    );
                }
            }
        }
    }

    if let Some(joints) = root.get("joints").and_then(|v| v.as_array()) {
        for (i, joint) in joints.iter().enumerate() {
            let Some(tbl) = joint.as_table() else {
                continue;
            };
            let id = tbl
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| format!("joint '{s}'"))
                .unwrap_or_else(|| format!("joints[{i}]"));
            if let Some(kind) = tbl.get("kind").and_then(|v| v.as_str()) {
                if !VALID_JOINT_KINDS.contains(&kind) {
                    found += 1;
                    report.error(
                        "invalid_schema",
                        path,
                        format!(
                            "{id}: unknown joint kind '{kind}'. Valid values: hinge, slide, pop_pivot, spin, screw, oscillate, bayonet."
                        ),
                    );
                }
            }
            if let Some(mp) = tbl.get("motion_profile").and_then(|v| v.as_str()) {
                if !VALID_MOTION_PROFILES.contains(&mp) {
                    found += 1;
                    report.error(
                        "invalid_schema",
                        path,
                        format!(
                            "{id}: unknown motion_profile '{mp}'. Valid values: ping_pong, momentary, continuous, ratchet_step, flyback."
                        ),
                    );
                }
            }
        }
    }

    if let Some(build) = root.get("build").and_then(|v| v.as_table()) {
        for k in build.keys() {
            if !VALID_BUILD_KEYS.contains(&k.as_str()) {
                found += 1;
                report.error(
                    "invalid_schema",
                    path,
                    format!(
                        "[build]: unknown key '{k}'. Valid keys: root_sculta, geometry_libraries, bake_config, output_stem, dfm_process, bake_no_webp, emit_ecad, ecad_strict."
                    ),
                );
            }
        }
    }

    if let Some(sim) = root.get("sim").and_then(|v| v.as_table()) {
        const VALID_TRIGGERS: &[&str] = &[
            "joint_press",
            "joint_release",
            "joint_hold",
            "joint_value",
            "joint_delta",
            "state_change",
            "tick",
        ];
        if let Some(vars) = sim.get("vars").and_then(|v| v.as_array()) {
            for (i, v) in vars.iter().enumerate() {
                if let Some(tbl) = v.as_table() {
                    if tbl.get("id").is_none() && tbl.get("name").is_some() {
                        found += 1;
                        report.error(
                            "invalid_schema",
                            path,
                            format!("sim.vars[{i}]: uses 'name' instead of 'id' — rename 'name' to 'id'."),
                        );
                    }
                }
            }
        }
        for section in ["rules", "audio"] {
            if let Some(items) = sim.get(section).and_then(|v| v.as_array()) {
                for (i, item) in items.iter().enumerate() {
                    if let Some(trig) = item.as_table().and_then(|t| t.get("trigger")).and_then(|v| v.as_str()) {
                        if !VALID_TRIGGERS.contains(&trig) {
                            found += 1;
                            report.error(
                                "invalid_schema",
                                path,
                                format!("sim.{section}[{i}]: unknown trigger '{trig}'. Valid triggers: {}.", VALID_TRIGGERS.join(", ")),
                            );
                        }
                    }
                }
            }
        }
        if let Some(displays) = sim.get("displays").and_then(|v| v.as_array()) {
            for (di, d) in displays.iter().enumerate() {
                if let Some(widgets) = d.as_table().and_then(|t| t.get("widgets")).and_then(|v| v.as_array()) {
                    for (wi, w) in widgets.iter().enumerate() {
                        if let Some(kind) = w.as_table().and_then(|t| t.get("kind")).and_then(|v| v.as_str()) {
                            if !VALID_SIM_WIDGET_KINDS.contains(&kind) {
                                found += 1;
                                let extra = if kind == "value" || kind == "label" {
                                    " — use kind = \"text\" with bind = \"<var_id>\""
                                } else {
                                    ""
                                };
                                report.error(
                                    "invalid_schema",
                                    path,
                                    format!("sim.displays[{di}].widgets[{wi}]: unknown widget kind '{kind}'{extra}."),
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    found
}

const VALID_SIM_WIDGET_KINDS: &[&str] = &[
    "viewfinder_sim",
    "photo_gallery",
    "histogram",
    "meter_scale",
    "waveform",
    "vu_meter",
    "spectrum_fft",
    "oscilloscope",
    "dial_gauge",
    "analog_gauge",
    "radar",
    "horizon",
    "seven_seg",
    "bar",
    "badge",
    "timecode",
    "text",
    "icon_toggle",
    "divider",
    "rect",
    "flash_overlay",
];

fn validate_sim_displays_preflight(path: &Path, spec: &BlueprintSpec, report: &mut PreflightReport) {
    let Some(sim) = spec.sim.as_ref() else {
        return;
    };
    for d in &sim.displays {
        for (wi, w) in d.widgets.iter().enumerate() {
            if !VALID_SIM_WIDGET_KINDS.contains(&w.kind.as_str()) {
                let extra = if w.kind == "value" || w.kind == "label" {
                    " — use kind = \"text\" with bind = \"<var_id>\""
                } else {
                    ""
                };
                report.error(
                    "invalid_sim_widget",
                    path,
                    format!(
                        "display '{}' widgets[{wi}]: unsupported kind '{}'{} (valid: text, bar, badge, seven_seg, dial_gauge, analog_gauge, meter_scale, waveform, vu_meter, spectrum_fft, oscilloscope, histogram, viewfinder_sim, photo_gallery, radar, horizon, timecode, icon_toggle, divider, rect, flash_overlay).",
                        d.id, w.kind, extra
                    ),
                );
            }
        }
    }
}

fn validate_sculta_common_pitfalls(path: &Path, source: &str, report: &mut PreflightReport) {
    for (idx, raw_line) in source.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() || line.starts_with("def ") {
            continue;
        }
        let lineno = idx + 1;
        for macro_name in ["bd_finish(", "bd_lit(", "bd_glass(", "bd_spun(", "bd_organic(", "bd_translucent(", "bd_faceted("] {
            if line.contains(&format!("| {macro_name}")) || line.contains(&format!("|{macro_name}")) {
                report.issue(
                    true,
                    "invalid_sculta_pipe",
                    path,
                    Some(lineno),
                    format!(
                        "'{macro_name}...)' is a prefix helper function, not a pipe operator — call {macro_name}solid, ...) instead of `| {macro_name}...)`."
                    ),
                );
            }
        }
        let uses_color_fn = ["bd_finish(", "bd_lit(", "bd_glass(", "bd_spun(", "bd_organic(", "mat("]
            .iter()
            .any(|f| line.contains(f));
        if uses_color_fn {
            if let Some(pos) = line.find("\"#") {
                let tail = &line[pos + 2..];
                let hex_len = tail.bytes().take_while(|b| b.is_ascii_hexdigit()).count();
                if (hex_len == 6 || hex_len == 8) && tail.as_bytes().get(hex_len) == Some(&b'"') {
                    report.issue(
                        true,
                        "invalid_sculta_color",
                        path,
                        Some(lineno),
                        "Sculta mat()/bd_finish() expects normalized RGB float tuples `(r, g, b)` in 0.0..1.0, not a `#hex` string.",
                    );
                }
            }
        }
    }
}

fn srgb_hex_to_linear_luma(hex: &str) -> Option<f64> {
    let h = hex.trim().trim_start_matches('#');
    if h.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&h[0..2], 16).ok()? as f64 / 255.0;
    let g = u8::from_str_radix(&h[2..4], 16).ok()? as f64 / 255.0;
    let b = u8::from_str_radix(&h[4..6], 16).ok()? as f64 / 255.0;
    let to_lin = |c: f64| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    Some(0.2126 * to_lin(r) + 0.7152 * to_lin(g) + 0.0722 * to_lin(b))
}

fn preflight_pbr_bounds(mc: &MaterialClass) -> (f64, f64, f64, f64, f64, f64) {
    // (luma_min, luma_max, rough_min, rough_max, metal_min, metal_max) — synced with verify_tex.rs
    match mc {
        MaterialClass::MattePolymer => (0.03, 0.92, 0.30, 0.95, 0.0, 0.15),
        MaterialClass::GlossyPolymer => (0.03, 0.96, 0.04, 0.42, 0.0, 0.20),
        MaterialClass::AnodizedMetal => (0.04, 0.92, 0.16, 0.65, 0.45, 1.0),
        MaterialClass::BrushedSteel => (0.12, 0.96, 0.08, 0.55, 0.65, 1.0),
        MaterialClass::DarkRubber => (0.01, 0.30, 0.48, 0.98, 0.0, 0.10),
        MaterialClass::PcbFr4 => (0.02, 0.55, 0.25, 0.85, 0.0, 0.45),
        MaterialClass::BatteryCell => (0.10, 0.92, 0.18, 0.72, 0.20, 1.0),
        MaterialClass::CopperGold => (0.20, 0.98, 0.05, 0.48, 0.75, 1.0),
        MaterialClass::GlassOptic => (0.02, 1.0, 0.0, 0.28, 0.0, 0.25),
        MaterialClass::EmissiveLed => (0.10, 1.0, 0.0, 0.80, 0.0, 0.30),
        MaterialClass::TeamPaint => (0.15, 0.85, 0.25, 0.85, 0.0, 0.45),
        MaterialClass::ConcreteStone => (0.06, 0.80, 0.65, 1.0, 0.0, 0.08),
    }
}

fn validate_bake_config_preflight(
    path: &Path,
    spec: Option<&BlueprintSpec>,
    report: &mut PreflightReport,
) {
    if !path.is_file() {
        return;
    }
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            report.error("invalid_bake_config", path, format!("Cannot read bake config: {e}"));
            return;
        }
    };
    let val: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            report.error("invalid_bake_config", path, format!("Invalid JSON in bake config: {e}"));
            return;
        }
    };
    let Some(root) = val.as_object() else {
        report.error("invalid_bake_config", path, "bake_config.json root must be a JSON object.");
        return;
    };
    const ALLOWED_BAKE_TOP: &[&str] = &[
        "preset",
        "resolution",
        "size",
        "res",
        "group_mode",
        "split_patterns",
        "atlas_groups",
        "layers",
        "ao_scope",
        "ao_dirs",
        "ao_samples",
        "ao_sm_res",
        "ao_strength",
        "ao_bias",
        "ao_distance",
        "env_calibration",
        "macro_mottle",
        "dust",
        "wear",
        "grime",
        "interior_layers",
        "isolated_ao_layers",
        "exclude_from_atlas",
        "part_styles",
        "styles",
        "decals",
        "max_density_ratio",
        "auto_balance_texels",
        "decal_uv_boost",
        "uv_margin",
        "padding",
        "webp",
        "no_webp",
        "threads",
        "seed",
        "emissive_boost",
        "cache",
        "note",
        "comment",
    ];
    for k in root.keys() {
        let hint = match k.as_str() {
            "materials" | "material_styles" | "parts" => {
                Some("use \"part_styles\" (object keyed by part/mesh name, e.g. {\"upper_chassis\": {\"finish\": \"bead_blasted\", \"color\": \"#383d46\"}})")
            }
            "decal" => Some("use \"decals\" (array of decal objects)"),
            "atlases" | "groups" => Some("use \"atlas_groups\""),
            "exclude" | "excluded" => Some("use \"exclude_from_atlas\""),
            _ => None,
        };
        if let Some(h) = hint {
            report.error(
                "invalid_bake_config",
                path,
                format!("Top-level key '{k}' in bake_config.json is ignored by bluedraft-baker — {h}."),
            );
        } else if !ALLOWED_BAKE_TOP.contains(&k.as_str()) {
            report.issue(
                false,
                "unknown_bake_config_key",
                path,
                None,
                format!("Unrecognized top-level key '{k}' in bake_config.json (check spelling; valid keys include preset, resolution, atlas_groups, part_styles, exclude_from_atlas, decals)."),
            );
        }
    }
    if let (Some(sp), Some(styles)) = (spec, root.get("part_styles").and_then(|v| v.as_object())) {
        // The native builder automatically excludes GlassOptic parts, even
        // when a manual list exists. Check its shape, not redundant membership.
        if let Some(value) = root.get("exclude_from_atlas") {
            if !value.as_array().is_some_and(|a| a.iter().all(|v| v.is_string())) {
                report.error("invalid_bake_config", path, "exclude_from_atlas must be an array of names or patterns.");
            }
        }
        for (style_key, style_val) in styles {
            let Some(so) = style_val.as_object() else { continue };
            let matched_part = sp.parts.iter().find(|p| {
                p.id == *style_key || p.mesh_patterns.iter().any(|m| m == style_key)
            });
            let Some(part) = matched_part else { continue };
            let Some(ref mc) = part.material_class else { continue };
            // Respect explicit [[material_rules]] overrides in the blueprint
            let has_override = sp.material_rules.iter().any(|r| {
                r.part_or_material == part.id || r.part_or_material == *style_key
            });
            if has_override {
                continue;
            }
            let (lmin, lmax, rmin, rmax, mmin, mmax) = preflight_pbr_bounds(mc);
            if let Some(hex) = so.get("color").and_then(|v| v.as_str()) {
                if let Some(luma) = srgb_hex_to_linear_luma(hex) {
                    if luma < lmin || luma > lmax {
                        report.error(
                            "pbr_preflight_albedo",
                            path,
                            format!(
                                "part_styles.{style_key} color '{hex}' (linear luma {luma:.3}) is outside [{lmin:.2}..{lmax:.2}] for {mc:?} — adjust hex brightness before baking."
                            ),
                        );
                    }
                }
            }
            if let Some(rough) = so.get("roughness").and_then(|v| v.as_f64()) {
                if rough < rmin || rough > rmax {
                    report.error(
                        "pbr_preflight_roughness",
                        path,
                        format!(
                            "part_styles.{style_key} roughness {rough:.2} is outside [{rmin:.2}..{rmax:.2}] for {mc:?}."
                        ),
                    );
                }
            }
            if let Some(metal) = so.get("metallic").and_then(|v| v.as_f64()) {
                // Account for 8-bit ORM quantization (-0.004) at the exact lower bound
                let quant_m = ((metal * 255.0).round() / 255.0).clamp(0.0, 1.0);
                if quant_m < mmin - 1e-4 || quant_m > mmax + 1e-4 {
                    report.error(
                        "pbr_preflight_metallic",
                        path,
                        format!(
                            "part_styles.{style_key} metallic {metal:.2} (8-bit {quant_m:.3}) is outside [{mmin:.2}..{mmax:.2}] for {mc:?}."
                        ),
                    );
                }
            }
            if matches!(mc, MaterialClass::GlassOptic) {
                let alpha = so.get("alpha").and_then(|v| v.as_f64()).unwrap_or(1.0);
                let trans = so.get("transmission").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let is_direct = so.get("direct_material").and_then(|v| v.as_bool()).unwrap_or(false);
                if !is_direct && alpha >= 0.95 && trans < 0.05 {
                    report.error(
                        "pbr_preflight_glass",
                        path,
                        format!(
                            "GlassOptic part '{style_key}' needs an optical style such as `direct_material: true, alpha_mode: \"BLEND\", alpha: 0.12, transmission: 1.0` in bake_config.json."
                        ),
                    );
                }
            }
        }
    }
    let Some(decals_val) = root.get("decals") else {
        return;
    };
    let Some(decals) = decals_val.as_array() else {
        report.error("invalid_bake_config", path, "'decals' in bake_config.json must be a JSON array.");
        return;
    };

    const ALLOWED_DECAL_KEYS: &[&str] = &[
        "name",
        "map",
        "target_part",
        "target_layer",
        "target_material",
        "at",
        "normal",
        "up",
        "right",
        "origin",
        "size",
        "preset",
        "kind",
        "opacity",
        "roughness",
        "metallic",
        "rotation",
        "flip_u",
        "flip_v",
        "emissive",
        "emissive_boost",
        "anchor",
        "part",
        "blend",
        "margin",
        "min_ndot",
        "scuff",
    ];
    let base_dir = path.parent().unwrap_or(Path::new("."));

    for (idx, d) in decals.iter().enumerate() {
        let Some(obj) = d.as_object() else {
            report.error("invalid_bake_config", path, format!("decals[{idx}] must be a JSON object."));
            continue;
        };
        let label = obj
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| format!("decal '{s}'"))
            .unwrap_or_else(|| format!("decals[{idx}]"));

        for k in obj.keys() {
            let hint = match k.as_str() {
                "image" | "path" | "file" | "texture" | "src" => {
                    Some("use \"map\": \"decals/file.png\"")
                }
                "center" | "pos" | "position" => {
                    Some("use \"at\": [x, y, z] (meters, Y-up)")
                }
                "width" | "height" | "depth" => {
                    Some("use \"size\": [width_m, height_m, depth_m]")
                }
                "layer" => Some("use \"target_layer\""),
                "material" => Some("use \"target_material\""),
                _ => None,
            };
            if let Some(h) = hint {
                report.error(
                    "invalid_bake_config",
                    path,
                    format!("{label}: unknown key '{k}' — {h}."),
                );
            } else if !ALLOWED_DECAL_KEYS.contains(&k.as_str()) {
                report.error(
                    "invalid_bake_config",
                    path,
                    format!(
                        "{label}: unknown key '{k}'. Valid keys: name, map, target_part, at, normal, up, size, preset."
                    ),
                );
            }
        }
        if obj.get("part").is_some()
            && obj.get("target_part").is_none()
            && obj.get("at").is_some()
        {
            report.error(
                "invalid_bake_config",
                path,
                format!(
                    "{label}: uses 'part' with explicit 'at' — rename 'part' to 'target_part' so the baker binds it to that mesh."
                ),
            );
        }
        match obj.get("map").and_then(|v| v.as_str()) {
            None | Some("") => {
                report.error(
                    "invalid_bake_config",
                    path,
                    format!("{label}: missing required 'map' texture path."),
                );
            }
            Some(rel) => {
                let map_path = base_dir.join(rel);
                if !map_path.is_file() {
                    report.error(
                        "missing_decal_map",
                        &map_path,
                        format!("{label}: decal map '{rel}' does not exist."),
                    );
                }
            }
        }
    }
}

fn validate_production_plan_preflight(
    path: &Path,
    spec: Option<&BlueprintSpec>,
    report: &mut PreflightReport,
) {
    if !path.is_file() {
        return;
    }
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            report.error("invalid_production_plan", path, format!("Cannot read production plan: {e}"));
            return;
        }
    };
    let val: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            report.error("invalid_production_plan", path, format!("Invalid JSON in production.json: {e}"));
            return;
        }
    };
    let Some(obj) = val.as_object() else {
        report.error("invalid_production_plan", path, "production.json root must be a JSON object.");
        return;
    };
    let valid_clips: BTreeSet<String> = spec
        .map(|s| {
            s.sequences
                .iter()
                .map(|sq| format!("seq_{}", sq.id))
                .chain(s.joints.iter().map(|j| format!("joint_{}", j.id)))
                .collect()
        })
        .unwrap_or_default();
    const ALLOWED_TOP: &[&str] = &["poses", "views", "include", "edit", "reel"];
    let root_bindings: Option<Vec<String>> = report
        .geometry
        .first()
        .filter(|g| g.kind == "sculta")
        .map(|g| g.bindings.iter().cloned().collect());
    for (k, v) in obj {
        if !ALLOWED_TOP.contains(&k.as_str()) {
            report.error(
                "invalid_production_plan",
                path,
                format!(
                    "Unknown top-level key '{k}' in production.json. Allowed keys: poses, views, include, edit, reel."
                ),
            );
            continue;
        }
        if k == "reel" {
            if !v.is_boolean() && !v.is_object() {
                report.error(
                    "invalid_production_plan",
                    path,
                    "'reel' in production.json must be a boolean or an options object.",
                );
            }
            continue;
        }
        if k == "edit" {
            if v.as_str() == Some("auto") {
                continue;
            }
            let Some(eo) = v.as_object() else {
                report.error(
                    "invalid_production_plan",
                    path,
                    "'edit' in production.json must be \"auto\" or an object mapping variable names to numbers (e.g. {\"W\": 80.0}).",
                );
                continue;
            };
            if eo.is_empty() {
                report.error(
                    "invalid_production_plan",
                    path,
                    "'edit' in production.json must specify at least one numeric blueprint variable.",
                );
            }
            for (ek, ev) in eo {
                if !ev.as_f64().is_some_and(|n| n.is_finite()) {
                    report.error(
                        "invalid_production_plan",
                        path,
                        format!("edit.{ek} must be a finite number (use {{\"W\": 80.0}}, not {{\"var\":\"W\",\"value\":80.0}})."),
                    );
                } else if let Some(sp) = spec {
                    if !sp.vars.contains_key(ek) {
                        report.error(
                            "invalid_production_plan",
                            path,
                            format!("edit.{ek} is not declared under [vars] in the blueprint."),
                        );
                    } else if let Some(ref bindings) = root_bindings {
                        if !bindings.iter().any(|b| b == ek) {
                            report.error(
                                "invalid_production_plan",
                                path,
                                format!(
                                    "edit.{ek} is declared in [vars] but not directly bound in root .sculta (`# @bluedraft {ek}`). Directly bound variables: [{}].",
                                    bindings.join(", ")
                                ),
                            );
                        }
                    }
                }
            }
            continue;
        }
        let Some(arr) = v.as_array() else {
            report.error(
                "invalid_production_plan",
                path,
                format!("'{k}' in production.json must be an array (up to 32 items)."),
            );
            continue;
        };
        if arr.len() > 32 {
            report.error(
                "invalid_production_plan",
                path,
                format!("'{k}' in production.json has {} items (maximum 32).", arr.len()),
            );
        }
        if k == "views" {
            for (i, item) in arr.iter().enumerate() {
                if !item.as_str().is_some_and(|s| s.ends_with(".jolt")) {
                    report.error(
                        "invalid_production_plan",
                        path,
                        format!("views[{i}] in production.json must be a local .jolt filename string (omit 'views' to use default hero/rear/four renders)."),
                    );
                }
            }
        }
        if k == "poses" {
            for (i, p) in arr.iter().enumerate() {
                let Some(po) = p.as_object() else {
                    report.error("invalid_production_plan", path, format!("poses[{i}] must be an object."));
                    continue;
                };
                if po.get("name").and_then(|x| x.as_str()).is_none_or(|s| s.is_empty()) {
                    report.error("invalid_production_plan", path, format!("poses[{i}] requires non-empty string 'name'."));
                }
                match po.get("clip").and_then(|x| x.as_str()) {
                    None | Some("") => {
                        report.error("invalid_production_plan", path, format!("poses[{i}] requires non-empty string 'clip'."));
                    }
                    Some(clip) if !valid_clips.is_empty() && !valid_clips.contains(clip) => {
                        let suggestion = if valid_clips.contains(&format!("seq_{clip}")) {
                            format!(" (did you mean \"seq_{clip}\"? )")
                        } else if valid_clips.contains(&format!("joint_{clip}")) {
                            format!(" (did you mean \"joint_{clip}\"? )")
                        } else {
                            String::new()
                        };
                        report.error(
                            "invalid_production_plan",
                            path,
                            format!(
                                "poses[{i}].clip '{clip}' does not match any animated GLB clip{suggestion}. Valid clips: {}.",
                                valid_clips.iter().cloned().collect::<Vec<_>>().join(", ")
                            ),
                        );
                    }
                    _ => {}
                }
                if po.get("time").and_then(|x| x.as_f64()).is_none_or(|t| !t.is_finite() || t < 0.0) {
                    report.error("invalid_production_plan", path, format!("poses[{i}] requires nonnegative numeric 'time'."));
                }
            }
        }
    }
}
