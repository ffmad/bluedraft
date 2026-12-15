//! Machine-checkable provenance and evidence ledger (`bluedraft.evidence.v1`).
//!
//! Strictly domain-agnostic: tracks claims against blueprint targets (`var:<k>`,
//! `part:<id>`, `sub_a/part:<id>`, `join:<id>`, etc.), validates source authority,
//! enforces pinned source revisions (reopening stale claims on revision drift),
//! rejects unsupported sibling/generated sources for certifying statuses, and
//! ensures `Provenance::Measured` blueprint vars/parts have valid evidence.

use crate::digest::sha256_hex;
use crate::hierarchy::load_spec_file;
use crate::plan::{DecisionDirection, MissingPiecesPlan};
use crate::schema::{BlueprintSpec, DetailLevel, Provenance, Units, VarInput};
use crate::solve::solve_blueprint;
use crate::spatial::Interpretation;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const EVIDENCE_SCHEMA_V1: &str = "bluedraft.evidence.v1";
pub const BRIEF_SCHEMA_V1: &str = "bluedraft.brief.v1";
pub const REFERENCE_INTENT_FILE: &str = "reference-intent.json";
const MAX_EVIDENCE_BYTES: usize = 4 * 1024 * 1024;
const NUMERIC_TOLERANCE_MM: f64 = 0.01;

/// Companion opt-in marker written next to root `.bp.toml` (`reference-intent.json`).
/// Extra fields written by Companion are preserved/ignored so Companion can evolve
/// metadata freely while Rust enforces schema, root `[meta].evidence` binding, and objective parity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReferenceIntent {
    pub schema: String,
    pub objective: Objective,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

#[derive(Debug, Clone)]
pub struct LoadedReferenceIntent {
    pub path: PathBuf,
    pub sha256: String,
    pub intent: ReferenceIntent,
}

/// Parse `reference-intent.json` (`bluedraft.brief.v1`) bytes.
pub fn parse_reference_intent_bytes(bytes: &[u8]) -> Result<ReferenceIntent> {
    ensure!(
        bytes.len() <= MAX_EVIDENCE_BYTES,
        "reference-intent.json exceeds {MAX_EVIDENCE_BYTES} bytes"
    );
    let intent: ReferenceIntent =
        serde_json::from_slice(bytes).context("invalid bluedraft.brief.v1 JSON")?;
    ensure!(
        intent.schema == BRIEF_SCHEMA_V1,
        "unsupported reference-intent schema {:?} (expected {:?})",
        intent.schema,
        BRIEF_SCHEMA_V1
    );
    Ok(intent)
}

/// Check for an adjacent `reference-intent.json` opt-in marker next to `spec_path`.
/// Returns `Ok(None)` when absent (preserving unrelated legacy projects).
pub fn load_adjacent_reference_intent(
    spec_path: &Path,
) -> std::result::Result<Option<LoadedReferenceIntent>, EvidenceLoadError> {
    let dir = spec_path.parent().unwrap_or(Path::new("."));
    let path = dir.join(REFERENCE_INTENT_FILE);
    let meta = match fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(EvidenceLoadError::Invalid {
                path,
                message: format!("Failed to stat {REFERENCE_INTENT_FILE}: {e}"),
            });
        }
    };
    if meta.is_symlink() {
        return Err(EvidenceLoadError::Invalid {
            path,
            message: format!("{REFERENCE_INTENT_FILE} must not be a symlink"),
        });
    }
    if !meta.is_file() {
        return Err(EvidenceLoadError::Invalid {
            path,
            message: format!("{REFERENCE_INTENT_FILE} is not a regular file"),
        });
    }
    let bytes = fs::read(&path).map_err(|e| EvidenceLoadError::Invalid {
        path: path.clone(),
        message: format!("Failed to read {REFERENCE_INTENT_FILE}: {e}"),
    })?;
    let intent = parse_reference_intent_bytes(&bytes).map_err(|e| EvidenceLoadError::Invalid {
        path: path.clone(),
        message: format!("{e:#}"),
    })?;
    Ok(Some(LoadedReferenceIntent {
        path,
        sha256: sha256_hex(&bytes),
        intent,
    }))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Objective {
    ExactReplica,
    FamilyRelative,
    OriginalDesign,
}

impl Objective {
    pub fn as_str(self) -> &'static str {
        match self {
            Objective::ExactReplica => "exact_replica",
            Objective::FamilyRelative => "family_relative",
            Objective::OriginalDesign => "original_design",
        }
    }

    /// Only `exact_replica` mandates root `[meta].evidence` when absent.
    /// `original_design` and `family_relative` allow omitting an evidence binding,
    /// while still validating evidence and objective parity whenever one is bound.
    pub fn requires_evidence_binding(self) -> bool {
        matches!(self, Objective::ExactReplica)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    ExactSpecimen,
    ServiceManual,
    Capture,
    SiblingReference,
    GeneratedConcept,
}

impl SourceKind {
    pub fn is_authoritative(self) -> bool {
        matches!(
            self,
            SourceKind::ExactSpecimen | SourceKind::ServiceManual | SourceKind::Capture
        )
    }

    pub fn as_str(self) -> &'static str {
        match self {
            SourceKind::ExactSpecimen => "exact_specimen",
            SourceKind::ServiceManual => "service_manual",
            SourceKind::Capture => "capture",
            SourceKind::SiblingReference => "sibling_reference",
            SourceKind::GeneratedConcept => "generated_concept",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PageRef {
    Text(String),
    Number(u64),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceSource {
    pub id: String,
    pub kind: SourceKind,
    pub locator: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub authority: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<PageRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl EvidenceSource {
    pub fn effective_revision(&self) -> Option<&str> {
        self.revision
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| self.sha256.as_deref().filter(|s| !s.trim().is_empty()))
    }

    pub fn allows_property(&self, property: &str) -> bool {
        if self.authority.is_empty() {
            return true;
        }
        let prop = property.trim().to_ascii_lowercase();
        self.authority.iter().any(|entry| {
            let e = entry.trim().to_ascii_lowercase();
            e == "*" || e == "all" || e == prop
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimStatus {
    Measured,
    Observed,
    Documented,
    Inferred,
    Disputed,
    Rejected,
}

impl ClaimStatus {
    pub fn is_certifying(self) -> bool {
        matches!(
            self,
            ClaimStatus::Measured | ClaimStatus::Observed | ClaimStatus::Documented
        )
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ClaimStatus::Measured => "measured",
            ClaimStatus::Observed => "observed",
            ClaimStatus::Documented => "documented",
            ClaimStatus::Inferred => "inferred",
            ClaimStatus::Disputed => "disputed",
            ClaimStatus::Rejected => "rejected",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceClaim {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub target: String,
    pub property: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub units: Option<String>,
    pub status: ClaimStatus,
    #[serde(default)]
    pub source_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub revisions: BTreeMap<String, String>,
    #[serde(
        default,
        alias = "contradicts",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub conflicts_with: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceDocument {
    pub schema: String,
    pub objective: Objective,
    pub sources: Vec<EvidenceSource>,
    pub claims: Vec<EvidenceClaim>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetKind {
    Var,
    Part,
    Join,
    Port,
    Envelope,
    Assembly,
}

impl TargetKind {
    pub fn as_str(self) -> &'static str {
        match self {
            TargetKind::Var => "var",
            TargetKind::Part => "part",
            TargetKind::Join => "join",
            TargetKind::Port => "port",
            TargetKind::Envelope => "envelope",
            TargetKind::Assembly => "assembly",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct TargetRef {
    pub scope: String,
    pub kind: TargetKind,
    pub name: String,
}

impl TargetRef {
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        ensure!(!trimmed.is_empty(), "empty evidence target");
        let (lhs, name) = trimmed
            .split_once(':')
            .with_context(|| format!("invalid target {raw:?}: expected '[scope/]kind:name'"))?;
        ensure!(
            !name.contains(':') && valid_ident(name),
            "invalid target identifier {name:?} in {raw:?}"
        );
        let (scope, kind_s) = match lhs.rsplit_once('/') {
            Some((s, k)) => (s, k),
            None => ("", lhs),
        };
        if !scope.is_empty() {
            for seg in scope.split('/') {
                ensure!(
                    valid_ident(seg),
                    "invalid nested target scope segment {seg:?} in {raw:?}"
                );
            }
        }
        let kind = match kind_s {
            "var" => TargetKind::Var,
            "part" => TargetKind::Part,
            "join" => TargetKind::Join,
            "port" => TargetKind::Port,
            "envelope" => TargetKind::Envelope,
            "assembly" => TargetKind::Assembly,
            other => bail!(
                "unknown target kind {other:?} in {raw:?} (expected var|part|join|port|envelope|assembly)"
            ),
        };
        Ok(Self {
            scope: scope.to_owned(),
            kind,
            name: name.to_owned(),
        })
    }

    pub fn canonical(&self) -> String {
        if self.scope.is_empty() {
            format!("{}:{}", self.kind.as_str(), self.name)
        } else {
            format!("{}/{}:{}", self.scope, self.kind.as_str(), self.name)
        }
    }
}

fn valid_ident(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        && !s.starts_with('.')
        && !s.ends_with('.')
}

pub fn safe_relative_path(path: &str) -> Result<()> {
    ensure!(
        !path.is_empty()
            && path.len() <= 240
            && !path.starts_with('/')
            && !path.contains('\\')
            && path.split('/').all(|s| !s.is_empty()
                && !s.starts_with('.')
                && !s.ends_with([' ', '.'])
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b" -_.".contains(&b))),
        "invalid project-relative evidence path {path:?}"
    );
    Ok(())
}

pub fn is_var_value_property(prop: &str) -> bool {
    prop.trim().eq_ignore_ascii_case("value")
}

/// Whole-part geometric measurement properties. Identity/metadata properties such as
/// `part_id`, `model`, `finish`, or `rear_join` NEVER certify `part.provenance = "MEASURED"`.
pub fn is_whole_part_measurement_property(prop: &str) -> bool {
    matches!(
        prop.trim().to_ascii_lowercase().as_str(),
        "dimensions" | "whole_part" | "size" | "envelope" | "geometry" | "measured_dimensions"
    )
}

fn is_valid_dimensional_value(val: &Value) -> bool {
    match val {
        Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
        Value::Array(arr) => {
            !arr.is_empty() && arr.iter().all(|v| v.as_f64().is_some_and(f64::is_finite))
        }
        Value::Object(map) => {
            !map.is_empty()
                && map
                    .values()
                    .any(|v| v.as_f64().is_some_and(f64::is_finite))
                && map
                    .values()
                    .all(|v| v.as_f64().is_some_and(f64::is_finite) || v.is_string())
        }
        _ => false,
    }
}

fn is_present_non_empty_value(val: &Value) -> bool {
    match val {
        Value::Null => false,
        Value::String(s) => !s.trim().is_empty(),
        Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Bool(_) => true,
    }
}

fn unit_to_mm(unit: &str) -> Option<f64> {
    match unit.trim().to_ascii_lowercase().as_str() {
        "mm" => Some(1.0),
        "cm" => Some(10.0),
        "m" => Some(1000.0),
        _ => None,
    }
}

pub fn canonical_var_target(scope: &str, key: &str) -> String {
    if scope.is_empty() {
        format!("var:{key}")
    } else {
        format!("{scope}/var:{key}")
    }
}

pub fn canonical_part_target(scope: &str, part_id: &str) -> String {
    if scope.is_empty() {
        format!("part:{part_id}")
    } else {
        format!("{scope}/part:{part_id}")
    }
}

#[derive(Debug)]
pub enum EvidenceLoadError {
    Missing { path: PathBuf, message: String },
    Invalid { path: PathBuf, message: String },
}

impl EvidenceLoadError {
    pub fn code(&self) -> &'static str {
        match self {
            EvidenceLoadError::Missing { .. } => "missing_evidence",
            EvidenceLoadError::Invalid { .. } => "invalid_evidence",
        }
    }

    pub fn intent_code(&self) -> &'static str {
        "invalid_reference_intent"
    }

    pub fn path(&self) -> &Path {
        match self {
            EvidenceLoadError::Missing { path, .. } | EvidenceLoadError::Invalid { path, .. } => {
                path
            }
        }
    }

    pub fn message(&self) -> &str {
        match self {
            EvidenceLoadError::Missing { message, .. }
            | EvidenceLoadError::Invalid { message, .. } => message,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoadedEvidence {
    pub path: PathBuf,
    pub display_path: String,
    pub sha256: String,
    pub document: EvidenceDocument,
}

/// Parse and validate `bluedraft.evidence.v1` JSON bytes.
pub fn parse_evidence_bytes(bytes: &[u8]) -> Result<EvidenceDocument> {
    ensure!(
        bytes.len() <= MAX_EVIDENCE_BYTES,
        "evidence file exceeds {MAX_EVIDENCE_BYTES} bytes"
    );
    let doc: EvidenceDocument =
        serde_json::from_slice(bytes).context("invalid bluedraft.evidence.v1 JSON")?;
    ensure!(
        doc.schema == EVIDENCE_SCHEMA_V1,
        "unsupported evidence schema {:?} (expected {:?})",
        doc.schema,
        EVIDENCE_SCHEMA_V1
    );
    Ok(doc)
}

/// Load a standalone evidence file from an explicit path (CLI/MCP `--evidence`).
pub fn load_evidence_path(path: &Path) -> std::result::Result<LoadedEvidence, EvidenceLoadError> {
    let meta = fs::symlink_metadata(path).map_err(|_| EvidenceLoadError::Missing {
        path: path.to_path_buf(),
        message: format!("Missing evidence file {}", path.display()),
    })?;
    if meta.is_symlink() {
        return Err(EvidenceLoadError::Missing {
            path: path.to_path_buf(),
            message: format!("Evidence path {} must not be a symlink", path.display()),
        });
    }
    if !meta.is_file() {
        return Err(EvidenceLoadError::Missing {
            path: path.to_path_buf(),
            message: format!("Evidence path {} is not a regular file", path.display()),
        });
    }
    let bytes = fs::read(path).map_err(|e| EvidenceLoadError::Missing {
        path: path.to_path_buf(),
        message: format!("Failed to read evidence file {}: {e}", path.display()),
    })?;
    let document = parse_evidence_bytes(&bytes).map_err(|e| EvidenceLoadError::Invalid {
        path: path.to_path_buf(),
        message: format!("{e:#}"),
    })?;
    Ok(LoadedEvidence {
        path: path.to_path_buf(),
        display_path: path.display().to_string(),
        sha256: sha256_hex(&bytes),
        document,
    })
}

/// Resolve and load bound evidence from either an explicit `--evidence` override or
/// root `[meta].evidence`. Returns `Ok(None)` only when neither is configured.
pub fn load_bound_evidence(
    spec_path: &Path,
    spec: &BlueprintSpec,
    explicit_override: Option<&Path>,
) -> std::result::Result<Option<LoadedEvidence>, EvidenceLoadError> {
    if let Some(override_path) = explicit_override {
        return load_evidence_path(override_path).map(Some);
    }
    let Some(rel) = spec.meta.evidence.as_deref() else {
        return Ok(None);
    };
    if let Err(e) = safe_relative_path(rel) {
        return Err(EvidenceLoadError::Invalid {
            path: spec_path.to_path_buf(),
            message: format!("[meta].evidence: {e:#}"),
        });
    }
    let dir = spec_path.parent().unwrap_or(Path::new("."));
    let mut cur = dir.to_path_buf();
    for seg in rel.split('/') {
        cur.push(seg);
        let meta = fs::symlink_metadata(&cur).map_err(|_| EvidenceLoadError::Missing {
            path: cur.clone(),
            message: format!(
                "Missing bound evidence file {rel:?} declared by [meta].evidence"
            ),
        })?;
        if meta.is_symlink() {
            return Err(EvidenceLoadError::Missing {
                path: cur.clone(),
                message: format!("Bound evidence path {rel:?} contains a symlink"),
            });
        }
    }
    if !cur.is_file() {
        return Err(EvidenceLoadError::Missing {
            path: cur.clone(),
            message: format!("Bound evidence path {rel:?} is not a regular file"),
        });
    }
    let bytes = fs::read(&cur).map_err(|e| EvidenceLoadError::Missing {
        path: cur.clone(),
        message: format!("Failed to read bound evidence {rel:?}: {e}"),
    })?;
    let document = parse_evidence_bytes(&bytes).map_err(|e| EvidenceLoadError::Invalid {
        path: cur.clone(),
        message: format!("{e:#}"),
    })?;
    Ok(Some(LoadedEvidence {
        path: cur,
        display_path: rel.to_owned(),
        sha256: sha256_hex(&bytes),
        document,
    }))
}

#[derive(Debug, Clone)]
pub struct OwnedSpecScope {
    pub prefix: String,
    pub path: PathBuf,
    pub spec: BlueprintSpec,
    pub solved_vars: BTreeMap<String, f64>,
}

/// Walk root + expanded child blueprints up to `max_depth` and collect solved scopes
/// for cross-checking nested evidence targets (`var:W`, `sub_a/part:board`, etc.).
pub fn collect_spec_scopes(spec_path: &Path, max_depth: Option<u32>) -> Result<Vec<OwnedSpecScope>> {
    let root_abs = fs::canonicalize(spec_path).unwrap_or_else(|_| spec_path.to_path_buf());
    let mut out = Vec::new();
    let mut stack = Vec::new();
    fn walk(
        path: &Path,
        prefix: &str,
        remaining_depth: Option<u32>,
        stack: &mut Vec<PathBuf>,
        out: &mut Vec<OwnedSpecScope>,
    ) -> Result<()> {
        if stack.len() > 32 || stack.iter().any(|p| p == path) {
            return Ok(());
        }
        let spec = load_spec_file(path)?;
        let solved_vars = solve_blueprint(&spec)
            .map(|s| s.vars)
            .unwrap_or_default();
        let expanded_children: Vec<(String, PathBuf)> = if remaining_depth != Some(0) {
            let dir = path.parent().unwrap_or(Path::new("."));
            spec.parts
                .iter()
                .filter(|p| p.detail_level == DetailLevel::Expanded)
                .filter_map(|p| {
                    let sub = p.sub_blueprint.as_deref()?;
                    let child_prefix = if prefix.is_empty() {
                        p.id.clone()
                    } else {
                        format!("{prefix}/{}", p.id)
                    };
                    let child_path = dir.join(sub);
                    let child_abs = fs::canonicalize(&child_path).unwrap_or(child_path);
                    Some((child_prefix, child_abs))
                })
                .collect()
        } else {
            Vec::new()
        };
        out.push(OwnedSpecScope {
            prefix: prefix.to_owned(),
            path: path.to_path_buf(),
            spec,
            solved_vars,
        });
        stack.push(path.to_path_buf());
        for (child_prefix, child_path) in expanded_children {
            if child_path.is_file() {
                walk(
                    &child_path,
                    &child_prefix,
                    remaining_depth.map(|d| d.saturating_sub(1)),
                    stack,
                    out,
                )?;
            }
        }
        stack.pop();
        Ok(())
    }
    walk(&root_abs, "", max_depth, &mut stack, &mut out)?;
    Ok(out)
}

#[derive(Debug, Clone, Serialize)]
pub struct EvidenceIssue {
    pub severity: String, // "error" | "warning"
    pub code: &'static str,
    pub target: String,
    pub property: String,
    pub path: PathBuf,
    pub message: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvidenceCounts {
    pub sources: usize,
    pub claims: usize,
    pub certified: usize,
    pub inferred: usize,
    pub disputed: usize,
    pub stale: usize,
    pub rejected: usize,
    pub blocking: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferredClaimNote {
    pub target: String,
    pub property: String,
    pub value: Option<Value>,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EvidenceEvaluation {
    pub schema: String,
    pub objective: Objective,
    pub path: String,
    pub sha256: String,
    pub passed: bool,
    pub counts: EvidenceCounts,
    pub blocking: Vec<EvidenceIssue>,
    pub warnings: Vec<EvidenceIssue>,
    pub reopened_targets: Vec<String>,
    pub certified_vars: BTreeSet<String>,
    pub certified_parts: BTreeSet<String>,
    pub inferred_notes: Vec<InferredClaimNote>,
}

impl EvidenceEvaluation {
    pub fn summary_json(&self) -> Value {
        json!({
            "schema": self.schema,
            "objective": self.objective.as_str(),
            "path": self.path,
            "sha256": self.sha256,
            "passed": self.passed,
            "counts": self.counts,
            "blocking": self.blocking.iter().map(|i| json!({
                "code": i.code,
                "target": i.target,
                "property": i.property,
                "message": i.message,
            })).collect::<Vec<_>>(),
            "warnings": self.warnings.iter().map(|i| json!({
                "code": i.code,
                "target": i.target,
                "property": i.property,
                "message": i.message,
            })).collect::<Vec<_>>(),
            "reopened_targets": self.reopened_targets,
            "certified_vars": self.certified_vars,
            "certified_parts": self.certified_parts,
        })
    }
}

fn spatial_certifies_root_width(spatial: Option<&Interpretation>, scope: &OwnedSpecScope) -> bool {
    let Some(review) = spatial else {
        return false;
    };
    let Some(expected_mm) = review.width_mm else {
        return false;
    };
    scope
        .solved_vars
        .get("W")
        .copied()
        .map(|v| v * scope.spec.meta.units.to_mm())
        .is_some_and(|actual_mm| (actual_mm - expected_mm).abs() <= 0.001)
}

fn values_conflict(
    a_val: &Value,
    a_units: Option<&str>,
    b_val: &Value,
    b_units: Option<&str>,
    default_units: Option<Units>,
) -> bool {
    if let (Some(an), Some(bn)) = (a_val.as_f64(), b_val.as_f64()) {
        let au = a_units.and_then(unit_to_mm);
        let bu = b_units.and_then(unit_to_mm);
        match (au, bu) {
            (Some(fa), Some(fb)) => return (an * fa - bn * fb).abs() > NUMERIC_TOLERANCE_MM,
            (None, None) => {
                if a_units == b_units {
                    let scale = default_units.map(Units::to_mm).unwrap_or(1.0);
                    return ((an - bn) * scale).abs() > NUMERIC_TOLERANCE_MM;
                }
                return true;
            }
            _ => return true,
        }
    }
    a_val != b_val || a_units != b_units
}

/// Evaluate a loaded `bluedraft.evidence.v1` document against zero or more blueprint
/// scopes (root + expanded children), optional `spatial/interpretation.json`, and
/// optional adjacent `reference-intent.json` (`bluedraft.brief.v1`).
pub fn evaluate_evidence(
    loaded: &LoadedEvidence,
    scopes: &[OwnedSpecScope],
    spatial: Option<&Interpretation>,
) -> EvidenceEvaluation {
    evaluate_evidence_with_intent(loaded, scopes, spatial, None)
}

/// Evaluate a loaded `bluedraft.evidence.v1` document with optional `reference-intent.json`
/// parity enforcement (requiring root `[meta].evidence` binding and matching `objective`).
pub fn evaluate_evidence_with_intent(
    loaded: &LoadedEvidence,
    scopes: &[OwnedSpecScope],
    spatial: Option<&Interpretation>,
    reference_intent: Option<&LoadedReferenceIntent>,
) -> EvidenceEvaluation {
    let doc = &loaded.document;
    let ev_path = loaded.path.clone();

    let mut blocking: Vec<EvidenceIssue> = Vec::new();
    let mut warnings: Vec<EvidenceIssue> = Vec::new();
    let mut reopened: BTreeSet<String> = BTreeSet::new();
    let mut certified_vars: BTreeSet<String> = BTreeSet::new();
    let mut certified_parts: BTreeSet<String> = BTreeSet::new();
    let mut inferred_notes: Vec<InferredClaimNote> = Vec::new();
    let mut part_non_dimensional_props: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut blocked_var_value_targets: BTreeSet<String> = BTreeSet::new();
    let mut blocked_part_dim_targets: BTreeSet<String> = BTreeSet::new();

    let mut counts = EvidenceCounts {
        sources: doc.sources.len(),
        claims: doc.claims.len(),
        ..Default::default()
    };

    let push_err = |blocking: &mut Vec<EvidenceIssue>,
                    code: &'static str,
                    target: &str,
                    property: &str,
                    path: &Path,
                    message: String| {
        blocking.push(EvidenceIssue {
            severity: "error".to_owned(),
            code,
            target: target.to_owned(),
            property: property.to_owned(),
            path: path.to_path_buf(),
            message,
        });
    };

    // 0. Enforce reference-intent.json parity when present
    if let Some(ri) = reference_intent {
        if ri.intent.objective.requires_evidence_binding() {
            if let Some(root_scope) = scopes.iter().find(|s| s.prefix.is_empty()) {
                if root_scope.spec.meta.evidence.is_none() {
                    push_err(
                        &mut blocking,
                        "missing_evidence_binding",
                        "assembly:root",
                        "evidence",
                        &root_scope.path,
                        format!(
                            "Adjacent {} (objective: {:?}) requires root [meta].evidence binding (e.g. evidence = \"evidence.json\").",
                            REFERENCE_INTENT_FILE,
                            ri.intent.objective.as_str()
                        ),
                    );
                }
            }
        }
        if doc.objective != ri.intent.objective {
            push_err(
                &mut blocking,
                "evidence_objective_mismatch",
                "assembly:root",
                "objective",
                &ev_path,
                format!(
                    "Evidence objective {:?} disagrees with {} objective {:?}.",
                    doc.objective.as_str(),
                    REFERENCE_INTENT_FILE,
                    ri.intent.objective.as_str()
                ),
            );
        }
    }

    // 1. Validate sources
    let mut source_map: BTreeMap<&str, &EvidenceSource> = BTreeMap::new();
    for src in &doc.sources {
        let sid = src.id.trim();
        if sid.is_empty() {
            push_err(
                &mut blocking,
                "evidence_invalid_source",
                "source:<empty>",
                "id",
                &ev_path,
                "Evidence source has an empty `id`.".to_owned(),
            );
            continue;
        }
        if source_map.insert(sid, src).is_some() {
            push_err(
                &mut blocking,
                "evidence_invalid_source",
                &format!("source:{sid}"),
                "id",
                &ev_path,
                format!("Duplicate evidence source id {sid:?}."),
            );
        }
        if src.locator.trim().is_empty() {
            push_err(
                &mut blocking,
                "evidence_invalid_source",
                &format!("source:{sid}"),
                "locator",
                &ev_path,
                format!("Evidence source {sid:?} has an empty `locator`."),
            );
        }
    }

    let scope_map: BTreeMap<&str, &OwnedSpecScope> = scopes
        .iter()
        .map(|s| (s.prefix.as_str(), s))
        .collect();

    // Track certifying claims by (canonical_target, property_lower) to detect conflicts.
    struct ActiveCertifying<'a> {
        target_ref: TargetRef,
        canonical: String,
        property: &'a str,
        value: Option<&'a Value>,
        units: Option<&'a str>,
        claim_ok: bool,
    }
    let mut active_certifying: Vec<ActiveCertifying<'_>> = Vec::new();

    // 2. Validate claims
    for (idx, claim) in doc.claims.iter().enumerate() {
        let prop = claim.property.trim();
        let parsed_target = TargetRef::parse(&claim.target);
        let canonical = match &parsed_target {
            Ok(tr) => tr.canonical(),
            Err(e) => {
                push_err(
                    &mut blocking,
                    "evidence_invalid_target",
                    &claim.target,
                    prop,
                    &ev_path,
                    format!("Claim #{idx}: {e:#}"),
                );
                claim.target.clone()
            }
        };
        let mut claim_ok = parsed_target.is_ok();
        if prop.is_empty() {
            push_err(
                &mut blocking,
                "evidence_invalid_target",
                &canonical,
                "<empty>",
                &ev_path,
                format!("Claim #{idx} on {canonical:?} has an empty `property`."),
            );
            claim_ok = false;
        }

        if claim.status == ClaimStatus::Rejected {
            counts.rejected += 1;
            continue;
        }

        if claim.status == ClaimStatus::Disputed {
            counts.disputed += 1;
            claim_ok = false;
            push_err(
                &mut blocking,
                "evidence_disputed",
                &canonical,
                prop,
                &ev_path,
                format!(
                    "Claim on {canonical}.{prop} is marked `disputed` and must be resolved before build."
                ),
            );
        }

        if !claim.conflicts_with.is_empty() {
            if claim.status != ClaimStatus::Disputed {
                counts.disputed += 1;
            }
            claim_ok = false;
            push_err(
                &mut blocking,
                "evidence_disputed",
                &canonical,
                prop,
                &ev_path,
                format!(
                    "Claim on {canonical}.{prop} has unresolved conflicts_with {:?}.",
                    claim.conflicts_with
                ),
            );
        }

        if claim.status.is_certifying() && claim.source_ids.is_empty() {
            claim_ok = false;
            push_err(
                &mut blocking,
                "evidence_missing_source",
                &canonical,
                prop,
                &ev_path,
                format!(
                    "Certifying claim ({}) on {canonical}.{prop} must cite at least one authoritative source.",
                    claim.status.as_str()
                ),
            );
        }

        let mut claim_stale = false;
        for sid in &claim.source_ids {
            let Some(src) = source_map.get(sid.as_str()) else {
                claim_ok = false;
                push_err(
                    &mut blocking,
                    "evidence_missing_source",
                    &canonical,
                    prop,
                    &ev_path,
                    format!("Claim on {canonical}.{prop} cites unknown source {sid:?}."),
                );
                continue;
            };
            if let Some(cur_rev) = src.effective_revision() {
                match claim.revisions.get(sid) {
                    None => {
                        claim_stale = true;
                        claim_ok = false;
                        push_err(
                            &mut blocking,
                            "evidence_stale",
                            &canonical,
                            prop,
                            &ev_path,
                            format!(
                                "Claim on {canonical}.{prop} cites versioned source {sid:?} (revision {cur_rev:?}) without pinning it in `revisions`; reopen and pin the current revision."
                            ),
                        );
                    }
                    Some(pinned) if pinned != cur_rev => {
                        claim_stale = true;
                        claim_ok = false;
                        push_err(
                            &mut blocking,
                            "evidence_stale",
                            &canonical,
                            prop,
                            &ev_path,
                            format!(
                                "Source {sid:?} changed from pinned revision {pinned:?} to {cur_rev:?}; reopen and re-verify {canonical}.{prop}."
                            ),
                        );
                    }
                    Some(_) => {}
                }
            }
            if claim.status.is_certifying() {
                if !src.kind.is_authoritative() {
                    claim_ok = false;
                    push_err(
                        &mut blocking,
                        "evidence_unsupported_source",
                        &canonical,
                        prop,
                        &ev_path,
                        format!(
                            "Claim on {canonical}.{prop} has status {:?} backed by non-authoritative source {sid:?} ({}). Sibling references and generated concepts cannot certify measured/observed/documented facts; downgrade to \"inferred\" or cite an exact_specimen, service_manual, or capture source.",
                            claim.status.as_str(),
                            src.kind.as_str()
                        ),
                    );
                } else if !src.allows_property(prop) {
                    claim_ok = false;
                    push_err(
                        &mut blocking,
                        "evidence_unsupported_source",
                        &canonical,
                        prop,
                        &ev_path,
                        format!(
                            "Source {sid:?} authority {:?} does not cover property {prop:?} on {canonical}.",
                            src.authority
                        ),
                    );
                }
            }
        }

        // Check any pinned revision keys referencing unknown or drifted sources even if omitted from source_ids
        for (sid, pinned) in &claim.revisions {
            if claim.source_ids.iter().any(|s| s == sid) {
                continue;
            }
            match source_map.get(sid.as_str()) {
                None => {
                    claim_ok = false;
                    push_err(
                        &mut blocking,
                        "evidence_missing_source",
                        &canonical,
                        prop,
                        &ev_path,
                        format!("Claim on {canonical}.{prop} pins revision for unknown source {sid:?}."),
                    );
                }
                Some(src) => {
                    if let Some(cur_rev) = src.effective_revision() {
                        if pinned != cur_rev {
                            claim_stale = true;
                            claim_ok = false;
                            push_err(
                                &mut blocking,
                                "evidence_stale",
                                &canonical,
                                prop,
                                &ev_path,
                                format!(
                                    "Pinned revision for source {sid:?} on {canonical}.{prop} drifted from {pinned:?} to {cur_rev:?}; reopen and re-verify."
                                ),
                            );
                        }
                    }
                }
            }
        }

        if claim_stale {
            counts.stale += 1;
            reopened.insert(canonical.clone());
        }

        // Enforce non-omitted values on certifying claims (especially numeric var/dimensional claims)
        if claim.status.is_certifying() {
            if let Ok(tr) = &parsed_target {
                if tr.kind == TargetKind::Var && is_var_value_property(prop) {
                    let numeric_ok = claim
                        .value
                        .as_ref()
                        .and_then(Value::as_f64)
                        .is_some_and(f64::is_finite);
                    if !numeric_ok {
                        claim_ok = false;
                        push_err(
                            &mut blocking,
                            "evidence_missing_value",
                            &canonical,
                            prop,
                            &ev_path,
                            format!(
                                "Certifying claim ({}) on {canonical}.{prop} must supply a finite numeric `value`.",
                                claim.status.as_str()
                            ),
                        );
                    }
                } else if tr.kind == TargetKind::Part && is_whole_part_measurement_property(prop) {
                    let dim_ok = claim
                        .value
                        .as_ref()
                        .is_some_and(is_valid_dimensional_value);
                    if !dim_ok {
                        claim_ok = false;
                        push_err(
                            &mut blocking,
                            "evidence_missing_value",
                            &canonical,
                            prop,
                            &ev_path,
                            format!(
                                "Certifying whole-part dimensional claim ({}) on {canonical}.{prop} must supply a finite numeric `value` (number, numeric array, or dimension map).",
                                claim.status.as_str()
                            ),
                        );
                    }
                } else if !claim.value.as_ref().is_some_and(is_present_non_empty_value) {
                    claim_ok = false;
                    push_err(
                        &mut blocking,
                        "evidence_missing_value",
                        &canonical,
                        prop,
                        &ev_path,
                        format!(
                            "Certifying claim ({}) on {canonical}.{prop} must not omit `value`.",
                            claim.status.as_str()
                        ),
                    );
                }
            }
        }

        // Cross-check against loaded blueprint scope (if any)
        if let Ok(tr) = &parsed_target {
            if let Some(scope) = scope_map.get(tr.scope.as_str()) {
                match tr.kind {
                    TargetKind::Var => {
                        if !scope.spec.vars.contains_key(&tr.name) {
                            if claim.status.is_certifying() {
                                warnings.push(EvidenceIssue {
                                    severity: "warning".to_owned(),
                                    code: "evidence_unmatched_target",
                                    target: canonical.clone(),
                                    property: prop.to_owned(),
                                    path: scope.path.clone(),
                                    message: format!(
                                        "Certifying claim references variable {canonical} which is not declared in {}.",
                                        scope.path.display()
                                    ),
                                });
                            }
                        } else if claim.status.is_certifying() && is_var_value_property(prop) {
                            if let Some(val) = claim.value.as_ref().and_then(Value::as_f64) {
                                let factor = match claim.units.as_deref() {
                                    Some(u) => match unit_to_mm(u) {
                                        Some(f) => Some(f),
                                        None => {
                                            claim_ok = false;
                                            push_err(
                                                &mut blocking,
                                                "evidence_value_mismatch",
                                                &canonical,
                                                prop,
                                                &scope.path,
                                                format!(
                                                    "Unsupported length unit {u:?} on numeric variable claim {canonical}. Use mm, cm, or m."
                                                ),
                                            );
                                            None
                                        }
                                    },
                                    None => Some(scope.spec.meta.units.to_mm()),
                                };
                                if let (Some(factor), Some(&solved_val)) =
                                    (factor, scope.solved_vars.get(&tr.name))
                                {
                                    let claim_mm = val * factor;
                                    let solved_mm = solved_val * scope.spec.meta.units.to_mm();
                                    if (claim_mm - solved_mm).abs() > NUMERIC_TOLERANCE_MM {
                                        claim_ok = false;
                                        push_err(
                                            &mut blocking,
                                            "evidence_value_mismatch",
                                            &canonical,
                                            prop,
                                            &scope.path,
                                            format!(
                                                "Solved {canonical} = {solved_mm:.3} mm disagrees with evidence claim {claim_mm:.3} mm (tolerance {NUMERIC_TOLERANCE_MM} mm)."
                                            ),
                                        );
                                    }
                                }
                            }
                        }
                    }
                    TargetKind::Part => {
                        if !scope.spec.parts.iter().any(|p| p.id == tr.name)
                            && claim.status.is_certifying()
                        {
                            warnings.push(EvidenceIssue {
                                severity: "warning".to_owned(),
                                code: "evidence_unmatched_target",
                                target: canonical.clone(),
                                property: prop.to_owned(),
                                path: scope.path.clone(),
                                message: format!(
                                    "Certifying claim references part {canonical} which is not declared in {}.",
                                    scope.path.display()
                                ),
                            });
                        }
                    }
                    TargetKind::Join => {
                        if !scope.spec.joints.iter().any(|j| j.id == tr.name)
                            && claim.status.is_certifying()
                        {
                            warnings.push(EvidenceIssue {
                                severity: "warning".to_owned(),
                                code: "evidence_unmatched_target",
                                target: canonical.clone(),
                                property: prop.to_owned(),
                                path: scope.path.clone(),
                                message: format!(
                                    "Certifying claim references joint {canonical} which is not declared in {}.",
                                    scope.path.display()
                                ),
                            });
                        }
                    }
                    TargetKind::Port => {
                        if !scope.spec.ports.iter().any(|p| p.id == tr.name)
                            && claim.status.is_certifying()
                        {
                            warnings.push(EvidenceIssue {
                                severity: "warning".to_owned(),
                                code: "evidence_unmatched_target",
                                target: canonical.clone(),
                                property: prop.to_owned(),
                                path: scope.path.clone(),
                                message: format!(
                                    "Certifying claim references port {canonical} which is not declared in {}.",
                                    scope.path.display()
                                ),
                            });
                        }
                    }
                    TargetKind::Envelope | TargetKind::Assembly => {}
                }
            }
        }

        if claim.status == ClaimStatus::Inferred {
            counts.inferred += 1;
            inferred_notes.push(InferredClaimNote {
                target: canonical.clone(),
                property: prop.to_owned(),
                value: claim.value.clone(),
                note: claim.note.clone(),
            });
        } else if claim.status.is_certifying() {
            if let Ok(tr) = parsed_target {
                if !claim_ok {
                    if tr.kind == TargetKind::Var && is_var_value_property(prop) {
                        blocked_var_value_targets.insert(canonical.clone());
                    } else if tr.kind == TargetKind::Part
                        && is_whole_part_measurement_property(prop)
                    {
                        blocked_part_dim_targets.insert(canonical.clone());
                    }
                }
                active_certifying.push(ActiveCertifying {
                    target_ref: tr,
                    canonical,
                    property: prop,
                    value: claim.value.as_ref(),
                    units: claim.units.as_deref(),
                    claim_ok,
                });
            }
        }
    }

    // 3. Detect conflicting values across active certifying claims on the same (target, property)
    let mut grouped: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    for (i, c) in active_certifying.iter().enumerate() {
        grouped
            .entry((c.canonical.clone(), c.property.to_ascii_lowercase()))
            .or_default()
            .push(i);
    }
    let mut conflicted_keys: BTreeSet<(String, String)> = BTreeSet::new();
    for (key, indices) in &grouped {
        if indices.len() < 2 {
            continue;
        }
        let default_units = scope_map
            .get(active_certifying[indices[0]].target_ref.scope.as_str())
            .map(|s| s.spec.meta.units);
        let mut first_val: Option<(&Value, Option<&str>)> = None;
        let mut conflict = false;
        for &i in indices {
            if let Some(v) = active_certifying[i].value {
                match first_val {
                    None => first_val = Some((v, active_certifying[i].units)),
                    Some((fv, fu)) => {
                        if values_conflict(fv, fu, v, active_certifying[i].units, default_units) {
                            conflict = true;
                            break;
                        }
                    }
                }
            }
        }
        if conflict {
            conflicted_keys.insert(key.clone());
            counts.disputed += 1;
            let sample = &active_certifying[indices[0]];
            if sample.target_ref.kind == TargetKind::Var && is_var_value_property(sample.property) {
                blocked_var_value_targets.insert(sample.canonical.clone());
            } else if sample.target_ref.kind == TargetKind::Part
                && is_whole_part_measurement_property(sample.property)
            {
                blocked_part_dim_targets.insert(sample.canonical.clone());
            }
            push_err(
                &mut blocking,
                "evidence_disputed",
                &sample.canonical,
                sample.property,
                &ev_path,
                format!(
                    "Multiple active certifying claims on {}.{} report conflicting values; mark superseded entries `rejected` or resolve the dispute.",
                    sample.canonical, sample.property
                ),
            );
        }
    }

    // 4. Record certified vars/parts from valid, non-conflicting certifying claims
    for c in &active_certifying {
        let key = (c.canonical.clone(), c.property.to_ascii_lowercase());
        if !c.claim_ok || conflicted_keys.contains(&key) {
            continue;
        }
        counts.certified += 1;
        match c.target_ref.kind {
            TargetKind::Var if is_var_value_property(c.property) => {
                certified_vars.insert(c.canonical.clone());
            }
            TargetKind::Part => {
                if is_whole_part_measurement_property(c.property) {
                    certified_parts.insert(c.canonical.clone());
                } else {
                    part_non_dimensional_props
                        .entry(c.canonical.clone())
                        .or_default()
                        .insert(c.property.to_owned());
                }
            }
            _ => {}
        }
    }

    // 5. Enforce Provenance::Measured across every loaded blueprint scope
    for scope in scopes {
        for (key, var) in &scope.spec.vars {
            if matches!(var, VarInput::Detailed(d) if d.provenance == Provenance::Measured) {
                let target = canonical_var_target(&scope.prefix, key);
                let spatial_ok =
                    scope.prefix.is_empty() && key == "W" && spatial_certifies_root_width(spatial, scope);
                if !certified_vars.contains(&target)
                    && !spatial_ok
                    && !blocked_var_value_targets.contains(&target)
                {
                    push_err(
                        &mut blocking,
                        "evidence_unverified_measured",
                        &target,
                        "value",
                        &scope.path,
                        format!(
                            "Measured variable {target} has no valid certifying evidence claim (property \"value\" from an authoritative source at current revision). Downgrade provenance to INFERRED or add a verified claim in {}.",
                            loaded.display_path
                        ),
                    );
                }
            }
        }
        for part in &scope.spec.parts {
            if part.provenance == Provenance::Measured {
                let target = canonical_part_target(&scope.prefix, &part.id);
                if !certified_parts.contains(&target) && !blocked_part_dim_targets.contains(&target)
                {
                    let msg = if let Some(props) = part_non_dimensional_props.get(&target) {
                        let list: Vec<&str> = props.iter().map(String::as_str).collect();
                        format!(
                            "Measured part {target} has only non-dimensional claim(s) [{}] — a documented part_id or metadata claim does NOT certify whole-part measurement. Downgrade part provenance to INFERRED or record a verified dimensional claim (dimensions|size|whole_part) in {}.",
                            list.join(", "),
                            loaded.display_path
                        )
                    } else {
                        format!(
                            "Measured part {target} has no whole-part dimensional measurement claim (dimensions|size|whole_part) in {}. Downgrade provenance to INFERRED or add a verified measurement.",
                            loaded.display_path
                        )
                    };
                    push_err(
                        &mut blocking,
                        "evidence_unverified_measured",
                        &target,
                        "dimensions",
                        &scope.path,
                        msg,
                    );
                }
            }
        }
    }

    counts.blocking = blocking.len();
    let passed = blocking.is_empty();
    EvidenceEvaluation {
        schema: doc.schema.clone(),
        objective: doc.objective,
        path: loaded.display_path.clone(),
        sha256: loaded.sha256.clone(),
        passed,
        counts,
        blocking,
        warnings,
        reopened_targets: reopened.into_iter().collect(),
        certified_vars,
        certified_parts,
        inferred_notes,
    }
}

/// Build a blocking `EvidenceEvaluation` when a required evidence file or binding is missing/invalid
/// (used by `plan` so Companion UI receives structured `measured_summary.evidence` even on binding failure).
pub fn failed_binding_evaluation(
    objective: Objective,
    path: String,
    issue: EvidenceIssue,
) -> EvidenceEvaluation {
    EvidenceEvaluation {
        schema: EVIDENCE_SCHEMA_V1.to_owned(),
        objective,
        path,
        sha256: String::new(),
        passed: false,
        counts: EvidenceCounts {
            blocking: 1,
            ..Default::default()
        },
        blocking: vec![issue],
        warnings: Vec::new(),
        reopened_targets: Vec::new(),
        certified_vars: BTreeSet::new(),
        certified_parts: BTreeSet::new(),
        inferred_notes: Vec::new(),
    }
}

/// Apply an `EvidenceEvaluation` onto a `MissingPiecesPlan`.
pub fn apply_to_plan(plan: &mut MissingPiecesPlan, eval: &EvidenceEvaluation) {
    plan.measured_summary["evidence"] = eval.summary_json();
    plan.ready_to_sculpt &= eval.passed;

    for issue in &eval.blocking {
        plan.decision_directions.push(DecisionDirection {
            axis: format!("evidence.{}.{}", issue.code, issue.target),
            priority: "high".to_owned(),
            trigger_evidence: format!(
                "{} on {}.{} ({})",
                issue.code, issue.target, issue.property, eval.path
            ),
            direction_for_ai: issue.message.clone(),
            impact_on_blueprint: vec![issue.target.clone(), eval.path.clone()],
        });
    }

    for note in &eval.inferred_notes {
        let val_s = note
            .value
            .as_ref()
            .map(|v| format!(" = {v}"))
            .unwrap_or_default();
        plan.decision_directions.push(DecisionDirection {
            axis: format!("evidence.inferred.{}.{}", note.target, note.property),
            priority: "advisory".to_owned(),
            trigger_evidence: format!(
                "Inferred claim on {}.{}{} ({})",
                note.target, note.property, val_s, eval.path
            ),
            direction_for_ai: note.note.clone().unwrap_or_else(|| {
                format!(
                    "Keep {}.{} as inferred/unverified unless authoritative specimen or manual evidence is supplied.",
                    note.target, note.property
                )
            }),
            impact_on_blueprint: vec![note.target.clone()],
        });
    }

    plan.readiness_notes.push(if eval.passed {
        format!(
            "Evidence ledger {} passed ({} certified, {} inferred, 0 blocking).",
            eval.path, eval.counts.certified, eval.counts.inferred
        )
    } else {
        format!(
            "Evidence ledger {} has {} blocking issue(s); resolve stale, disputed, or unsupported claims before strict build.",
            eval.path, eval.counts.blocking
        )
    });
}

/// Resolve, evaluate, and attach bound evidence + adjacent `reference-intent.json` onto a `MissingPiecesPlan`.
/// Shared by both `bluedraft plan` CLI and `plan_missing` MCP tool so behavior is identical.
pub fn apply_spec_evidence_to_plan(
    plan: &mut MissingPiecesPlan,
    spec_path: Option<&Path>,
    explicit_evidence: Option<&Path>,
    spatial: Option<&Interpretation>,
) {
    let mut loaded_intent: Option<LoadedReferenceIntent> = None;
    let mut intent_error: Option<EvidenceLoadError> = None;
    let mut scopes: Vec<OwnedSpecScope> = Vec::new();

    if let Some(sp) = spec_path {
        match load_adjacent_reference_intent(sp) {
            Ok(opt) => loaded_intent = opt,
            Err(e) => intent_error = Some(e),
        }
        if let Ok(collected) = collect_spec_scopes(sp, None) {
            scopes = collected;
        }
    }

    if let Some(ri) = &loaded_intent {
        plan.measured_summary["reference_intent"] = json!({
            "schema": ri.intent.schema,
            "objective": ri.intent.objective.as_str(),
            "path": REFERENCE_INTENT_FILE,
            "sha256": ri.sha256,
        });
    }

    if let Some(err) = intent_error {
        let eval = failed_binding_evaluation(
            Objective::ExactReplica,
            REFERENCE_INTENT_FILE.to_owned(),
            EvidenceIssue {
                severity: "error".to_owned(),
                code: err.intent_code(),
                target: "assembly:root".to_owned(),
                property: "reference_intent".to_owned(),
                path: err.path().to_path_buf(),
                message: err.message().to_owned(),
            },
        );
        apply_to_plan(plan, &eval);
        return;
    }

    let ev_res = match (spec_path, scopes.first()) {
        (Some(sp), Some(root)) => load_bound_evidence(sp, &root.spec, explicit_evidence),
        _ => match explicit_evidence {
            Some(p) => load_evidence_path(p).map(Some),
            None => Ok(None),
        },
    };

    match ev_res {
        Err(err) => {
            let objective = loaded_intent
                .as_ref()
                .map(|ri| ri.intent.objective)
                .unwrap_or(Objective::ExactReplica);
            let eval = failed_binding_evaluation(
                objective,
                err.path().display().to_string(),
                EvidenceIssue {
                    severity: "error".to_owned(),
                    code: err.code(),
                    target: "assembly:root".to_owned(),
                    property: "evidence".to_owned(),
                    path: err.path().to_path_buf(),
                    message: err.message().to_owned(),
                },
            );
            apply_to_plan(plan, &eval);
        }
        Ok(None) => {
            if let Some(ri) = &loaded_intent {
                if ri.intent.objective.requires_evidence_binding() {
                    let root_path = scopes
                        .first()
                        .map(|s| s.path.clone())
                        .or_else(|| spec_path.map(Path::to_path_buf))
                        .unwrap_or_else(|| PathBuf::from(REFERENCE_INTENT_FILE));
                    let eval = failed_binding_evaluation(
                        ri.intent.objective,
                        REFERENCE_INTENT_FILE.to_owned(),
                        EvidenceIssue {
                            severity: "error".to_owned(),
                            code: "missing_evidence_binding",
                            target: "assembly:root".to_owned(),
                            property: "evidence".to_owned(),
                            path: root_path,
                            message: format!(
                                "Adjacent {} (objective: {:?}) requires root [meta].evidence binding (e.g. evidence = \"evidence.json\").",
                                REFERENCE_INTENT_FILE,
                                ri.intent.objective.as_str()
                            ),
                        },
                    );
                    apply_to_plan(plan, &eval);
                }
            }
        }
        Ok(Some(loaded_ev)) => {
            let mut eval = evaluate_evidence_with_intent(
                &loaded_ev,
                &scopes,
                spatial,
                loaded_intent.as_ref(),
            );
            for child in scopes.iter().filter(|s| !s.prefix.is_empty()) {
                if child.spec.meta.evidence.is_some() {
                    eval.blocking.push(EvidenceIssue {
                        severity: "error".to_owned(),
                        code: "child_evidence_unsupported",
                        target: format!("{}/assembly:root", child.prefix),
                        property: "evidence".to_owned(),
                        path: child.path.clone(),
                        message: "Only the root blueprint may bind [meta].evidence; record nested targets in the root evidence file.".to_owned(),
                    });
                }
            }
            eval.counts.blocking = eval.blocking.len();
            eval.passed = eval.blocking.is_empty();
            apply_to_plan(plan, &eval);
        }
    }
}

/// Count explicit `Provenance::Measured` vars and parts in a blueprint spec
/// (used for legacy unbound-blueprint warnings).
pub fn count_measured_items(spec: &BlueprintSpec) -> (usize, usize) {
    let vars = spec
        .vars
        .values()
        .filter(|v| matches!(v, VarInput::Detailed(d) if d.provenance == Provenance::Measured))
        .count();
    let parts = spec
        .parts
        .iter()
        .filter(|p| p.provenance == Provenance::Measured)
        .count();
    (vars, parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_example_json() -> &'static str {
        r#"{
          "schema": "bluedraft.evidence.v1",
          "objective": "exact_replica",
          "sources": [
            {
              "id": "spec",
              "kind": "exact_specimen",
              "locator": "overall width",
              "revision": "s1"
            },
            {
              "id": "related",
              "kind": "sibling_reference",
              "locator": "catalog",
              "revision": "v2"
            }
          ],
          "claims": [
            {
              "target": "var:W",
              "property": "value",
              "value": 380,
              "units": "mm",
              "status": "measured",
              "source_ids": ["spec"],
              "revisions": { "spec": "s1" }
            },
            {
              "target": "part:board",
              "property": "part_id",
              "value": "B22",
              "status": "measured",
              "source_ids": ["related"],
              "revisions": { "related": "v2" }
            },
            {
              "target": "part:board",
              "property": "rear_join",
              "status": "inferred",
              "value": "unknown",
              "source_ids": []
            }
          ]
        }"#
    }

    fn sample_scope(prefix: &str, w_val: f64, w_prov: Provenance, board_prov: Provenance) -> OwnedSpecScope {
        let ev_line = if prefix.is_empty() {
            "evidence = \"evidence.json\""
        } else {
            ""
        };
        let w_prov_s = match w_prov {
            Provenance::Measured => "MEASURED",
            Provenance::Inferred => "INFERRED",
            Provenance::Solved => "SOLVED",
            Provenance::Standard => "STANDARD",
        };
        let board_prov_s = match board_prov {
            Provenance::Measured => "MEASURED",
            Provenance::Inferred => "INFERRED",
            Provenance::Solved => "SOLVED",
            Provenance::Standard => "STANDARD",
        };
        let toml_s = format!(
            r#"[meta]
name = "Test Unit"
units = "mm"
{ev_line}

[vars]
W = {{ expr = "{w_val}", provenance = "{w_prov_s}" }}

[[parts]]
id = "board"
label = "Board"
role = "internal"
layer = "board"
detail_level = "shell"
shape = "box"
pos = [0.0, 10.0, 0.0]
size = ["W", 2.0, 50.0]
provenance = "{board_prov_s}"
"#
        );
        let spec: BlueprintSpec = toml::from_str(&toml_s).expect("parse sample spec");
        let mut solved_vars = BTreeMap::new();
        solved_vars.insert("W".to_owned(), w_val);
        OwnedSpecScope {
            prefix: prefix.to_owned(),
            path: PathBuf::from(if prefix.is_empty() { "root.bp.toml" } else { "sub/board.bp.toml" }),
            spec,
            solved_vars,
        }
    }

    fn loaded(json_str: &str) -> LoadedEvidence {
        let bytes = json_str.as_bytes();
        LoadedEvidence {
            path: PathBuf::from("evidence.json"),
            display_path: "evidence.json".to_owned(),
            sha256: sha256_hex(bytes),
            document: parse_evidence_bytes(bytes).expect("parse fixture"),
        }
    }

    #[test]
    fn empty_initial_brief_parses_and_passes_without_measured_items() {
        let brief = r#"{
            "schema": "bluedraft.evidence.v1",
            "objective": "exact_replica",
            "sources": [],
            "claims": []
        }"#;
        let ev = loaded(brief);
        let scope = sample_scope("", 380.0, Provenance::Inferred, Provenance::Inferred);
        let eval = evaluate_evidence(&ev, &[scope], None);
        assert!(eval.passed, "{:?}", eval.blocking);
        assert_eq!(eval.counts.sources, 0);
        assert_eq!(eval.counts.claims, 0);
    }

    #[test]
    fn example_fixture_certifies_w_rejects_sibling_id_and_allows_unknown_join() {
        let ev = loaded(fixture_example_json());
        let scope = sample_scope("", 380.0, Provenance::Measured, Provenance::Inferred);
        let eval = evaluate_evidence(&ev, &[scope], None);
        assert!(!eval.passed);
        assert!(eval.certified_vars.contains("var:W"));
        assert_eq!(eval.counts.inferred, 1);
        assert_eq!(eval.blocking.len(), 1);
        assert_eq!(eval.blocking[0].code, "evidence_unsupported_source");
        assert_eq!(eval.blocking[0].target, "part:board");
        assert_eq!(eval.blocking[0].property, "part_id");
    }

    #[test]
    fn revision_change_reopens_dependent_claim() {
        let mut ev = loaded(fixture_example_json());
        // Downgrade sibling claim to inferred so only spec revision change is tested
        ev.document.claims[1].status = ClaimStatus::Inferred;
        let scope = sample_scope("", 380.0, Provenance::Measured, Provenance::Inferred);
        let ok_eval = evaluate_evidence(&ev, std::slice::from_ref(&scope), None);
        assert!(ok_eval.passed, "{:?}", ok_eval.blocking);

        ev.document.sources[0].revision = Some("s2".to_owned());
        let stale_eval = evaluate_evidence(&ev, &[scope], None);
        assert!(!stale_eval.passed);
        assert!(stale_eval.blocking.iter().any(|b| b.code == "evidence_stale" && b.target == "var:W"));
        assert!(stale_eval.reopened_targets.contains(&"var:W".to_owned()));
        assert!(!stale_eval.certified_vars.contains("var:W"));
    }

    #[test]
    fn documented_part_id_does_not_certify_whole_part_measurement() {
        let doc_json = r#"{
            "schema": "bluedraft.evidence.v1",
            "objective": "exact_replica",
            "sources": [
                { "id": "manual", "kind": "service_manual", "locator": "p.14", "revision": "r1" }
            ],
            "claims": [
                {
                    "target": "part:board",
                    "property": "part_id",
                    "value": "B22",
                    "status": "documented",
                    "source_ids": ["manual"],
                    "revisions": { "manual": "r1" }
                }
            ]
        }"#;
        let ev = loaded(doc_json);
        let scope_measured = sample_scope("", 380.0, Provenance::Inferred, Provenance::Measured);
        let eval_measured = evaluate_evidence(&ev, &[scope_measured], None);
        assert!(!eval_measured.passed);
        assert_eq!(eval_measured.blocking.len(), 1);
        assert_eq!(eval_measured.blocking[0].code, "evidence_unverified_measured");
        assert!(eval_measured.blocking[0].message.contains("part_id"));

        let scope_inferred = sample_scope("", 380.0, Provenance::Inferred, Provenance::Inferred);
        let eval_inferred = evaluate_evidence(&ev, &[scope_inferred], None);
        assert!(eval_inferred.passed, "{:?}", eval_inferred.blocking);
    }

    #[test]
    fn nested_child_targets_validate_cleanly() {
        let nested_json = r#"{
            "schema": "bluedraft.evidence.v1",
            "objective": "exact_replica",
            "sources": [
                { "id": "caliper", "kind": "exact_specimen", "locator": "bench", "revision": "c1" }
            ],
            "claims": [
                {
                    "target": "sub_pcb/var:W",
                    "property": "value",
                    "value": 120,
                    "units": "mm",
                    "status": "measured",
                    "source_ids": ["caliper"],
                    "revisions": { "caliper": "c1" }
                },
                {
                    "target": "sub_pcb/part:board",
                    "property": "dimensions",
                    "value": [120, 2, 50],
                    "units": "mm",
                    "status": "measured",
                    "source_ids": ["caliper"],
                    "revisions": { "caliper": "c1" }
                }
            ]
        }"#;
        let ev = loaded(nested_json);
        let root = sample_scope("", 380.0, Provenance::Inferred, Provenance::Inferred);
        let child = sample_scope("sub_pcb", 120.0, Provenance::Measured, Provenance::Measured);
        let eval = evaluate_evidence(&ev, &[root, child], None);
        assert!(eval.passed, "{:?}", eval.blocking);
        assert!(eval.certified_vars.contains("sub_pcb/var:W"));
        assert!(eval.certified_parts.contains("sub_pcb/part:board"));
    }

    #[test]
    fn certifying_numeric_value_cannot_be_omitted() {
        let missing_val = r#"{
            "schema": "bluedraft.evidence.v1",
            "objective": "exact_replica",
            "sources": [
                { "id": "spec", "kind": "exact_specimen", "locator": "caliper", "revision": "s1" }
            ],
            "claims": [
                {
                    "target": "var:W",
                    "property": "value",
                    "units": "mm",
                    "status": "measured",
                    "source_ids": ["spec"],
                    "revisions": { "spec": "s1" }
                }
            ]
        }"#;
        let ev = loaded(missing_val);
        let scope = sample_scope("", 380.0, Provenance::Measured, Provenance::Inferred);
        let eval = evaluate_evidence(&ev, &[scope], None);
        assert!(!eval.passed);
        assert!(eval
            .blocking
            .iter()
            .any(|b| b.code == "evidence_missing_value" && b.target == "var:W"));
        assert!(!eval.certified_vars.contains("var:W"));
    }

    #[test]
    fn reference_intent_requires_root_binding_and_matching_objective() {
        let brief = r#"{
            "schema": "bluedraft.evidence.v1",
            "objective": "original_design",
            "sources": [],
            "claims": []
        }"#;
        let ev = loaded(brief);
        let mut scope = sample_scope("", 380.0, Provenance::Inferred, Provenance::Inferred);
        scope.spec.meta.evidence = None;
        let intent = LoadedReferenceIntent {
            path: PathBuf::from("reference-intent.json"),
            sha256: "abc".to_owned(),
            intent: ReferenceIntent {
                schema: BRIEF_SCHEMA_V1.to_owned(),
                objective: Objective::ExactReplica,
                evidence: None,
            },
        };
        let eval = evaluate_evidence_with_intent(&ev, &[scope], None, Some(&intent));
        assert!(!eval.passed);
        assert!(eval.blocking.iter().any(|b| b.code == "missing_evidence_binding"));
        assert!(eval.blocking.iter().any(|b| b.code == "evidence_objective_mismatch"));
    }
}
