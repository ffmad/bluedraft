//! Resolve the same inputs for the read-only check and the real build.
//! No tool execution, generated files or cache lookups here.
use super::{resolve_root_sculta, resolve_script, BuildOptions};
use anyhow::{bail, Context, Result};
use bluedraft_engine::{
    dfm::DfmProcess,
    hierarchy::{load_spec_file, solve_recursive_at_depth, RecursiveSolveReport},
    schema::{BlueprintSpec, DetailLevel},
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
        report.error("invalid_blueprint", spec_path, format!("{e:#}"));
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
