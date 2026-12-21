// Shared by the two public command surfaces. Only the engine measures a fit.
use anyhow::{ensure, Result};
use bluedraft_core::{
    hierarchy::RecursiveSolveReport, solve::SolvedBlueprint, verify_geo::GeoVerifyReport,
};
use serde_json::{json, Value};

/// Recursive solves historically return a contract summary, not the actual
/// constraints. Include the predictions there too, including expanded children.
pub fn recursive(report: &RecursiveSolveReport, tree: &SolvedBlueprint) -> Result<(String, bool)> {
    if tree.mates.is_empty() {
        return Ok((serde_json::to_string_pretty(report)?, report.all_passed));
    }
    let mut summary = serde_json::to_value(report)?;
    let ok = report.all_passed && tree.passed && tree.mates.iter().all(|m| m.passed);
    summary["all_passed"] = json!(ok);
    summary["spec_hash"] = json!(tree.spec_hash);
    summary["mates"] = serde_json::to_value(&tree.mates)?;
    Ok((serde_json::to_string_pretty(&summary)?, ok))
}

/// A matching mesh alone cannot turn a failed tolerance stack into a pass.
/// Preserve the native mesh results and expose the two verdicts separately.
pub fn geometry(tree: &SolvedBlueprint, report: &GeoVerifyReport) -> Result<Value> {
    let mut result = serde_json::to_value(report)?;
    if tree.mates.is_empty() {
        return Ok(result);
    }
    let checks = &report.mate_checks;
    ensure!(
        checks.len() == tree.mates.len()
            && tree.mates.iter().all(|m| checks.iter().any(|c| m.id == c.id
                && m.kind == c.kind
                && m.receiver_ids == c.receiver_ids
                && m.constraint_index == c.constraint_index
                && c.spec_hash == tree.spec_hash
                && c.glb_sha256 == report.glb_sha256)),
        "Incomplete or stale mate verification. Verify the current blueprint and GLB together."
    );
    let predicted = tree.mates.iter().all(|m| m.passed);
    result["spec_hash"] = json!(tree.spec_hash);
    result["mate_solve_passed"] = json!(predicted);
    result["passed"] = json!(report.passed && predicted && checks.iter().all(|m| m.passed));
    Ok(result)
}
