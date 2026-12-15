use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Case(PathBuf);

impl Case {
    fn new(tag: &str) -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "bd-evidence-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }

    fn write(&self, rel: &str, content: &str) {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(p, content).unwrap();
    }

    fn exec(&self, args: &[&str], expect_ok: bool) -> String {
        let out = Command::new(env!("CARGO_BIN_EXE_bluedraft"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap();
        assert_eq!(
            out.status.success(),
            expect_ok,
            "cmd={args:?}\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(if expect_ok || !out.stdout.is_empty() {
            out.stdout
        } else {
            out.stderr
        })
        .unwrap()
    }

    fn json(&self, args: &[&str], expect_ok: bool) -> Value {
        let raw = self.exec(args, expect_ok);
        serde_json::from_str(&raw).unwrap_or_else(|e| panic!("invalid JSON for {args:?}: {e}\n{raw}"))
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const EXAMPLE_FIXTURE: &str = r#"{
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
      "source_ids": [
        "spec"
      ],
      "revisions": {
        "spec": "s1"
      }
    },
    {
      "target": "part:board",
      "property": "part_id",
      "value": "B22",
      "status": "measured",
      "source_ids": [
        "related"
      ],
      "revisions": {
        "related": "v2"
      }
    },
    {
      "target": "part:board",
      "property": "rear_join",
      "status": "inferred",
      "value": "unknown",
      "source_ids": []
    }
  ]
}"#;

fn root_blueprint(evidence_line: &str, w_prov: &str, board_prov: &str) -> String {
    format!(
        r#"[meta]
name = "Evidence Test Unit"
units = "mm"
{evidence_line}

[envelope]
width = "W"
height = 20.0
depth = 100.0

[layout]
palette = {{ body = "polymer:3a3d42" }}
solids = """
:board
board_geo body box W,20,100
"""

[vars]
W = {{ expr = "380", provenance = "{w_prov}" }}

[[parts]]
id = "board"
label = "Main Board"
role = "structure"
layer = "board"
detail_level = "shell"
shape = "box"
pos = [0.0, 10.0, 0.0]
size = ["W", 20.0, 100.0]
provenance = "{board_prov}"
"#
    )
}

#[test]
fn example_fixture_verbatim_blocks_sibling_allows_unknown_and_passes_when_downgraded() {
    let c = Case::new("fixture");
    c.write(
        "root.bp.toml",
        &root_blueprint(r#"evidence = "evidence.json""#, "MEASURED", "INFERRED"),
    );
    c.write("evidence.json", EXAMPLE_FIXTURE);

    // 1. Plan surfaces var:W certified, unknown rear_join inferred, sibling part_id blocking
    let plan = c.json(&["plan", "--spec", "root.bp.toml"], true);
    let ev = &plan["measured_summary"]["evidence"];
    assert_eq!(ev["passed"], false, "{ev}");
    assert_eq!(plan["ready_to_sculpt"], false);
    assert_eq!(ev["counts"]["inferred"], 1);
    assert!(ev["certified_vars"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v == "var:W"));
    assert!(ev["blocking"].as_array().unwrap().iter().any(|b| {
        b["code"] == "evidence_unsupported_source"
            && b["target"] == "part:board"
            && b["property"] == "part_id"
    }));

    // 2. Strict preflight blocks with evidence_unsupported_source
    let pf_fail = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        false,
    );
    assert_eq!(pf_fail["passed"], false);
    assert!(pf_fail["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "evidence_unsupported_source" && d["severity"] == "error"));

    // 3. Downgrade sibling claim to inferred -> both plan and strict preflight pass
    let fixed = EXAMPLE_FIXTURE.replace(
        "\"value\": \"B22\",\n      \"status\": \"measured\"",
        "\"value\": \"B22\",\n      \"status\": \"inferred\"",
    );
    c.write("evidence.json", &fixed);

    let plan_ok = c.json(&["plan", "--spec", "root.bp.toml"], true);
    assert_eq!(plan_ok["measured_summary"]["evidence"]["passed"], true);

    let pf_ok = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        true,
    );
    assert_eq!(pf_ok["passed"], true, "{pf_ok}");

    // 4. Changing spec revision from s1 -> s2 reopens var:W and blocks strict preflight
    let drifted = fixed.replacen("\"revision\": \"s1\"", "\"revision\": \"s2\"", 1);
    c.write("evidence.json", &drifted);

    let plan_stale = c.json(&["plan", "--spec", "root.bp.toml"], true);
    assert_eq!(plan_stale["measured_summary"]["evidence"]["passed"], false);
    assert!(plan_stale["measured_summary"]["evidence"]["reopened_targets"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t == "var:W"));

    let pf_stale = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        false,
    );
    assert_eq!(pf_stale["passed"], false);
    assert!(pf_stale["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "evidence_stale" && d["severity"] == "error"));
}

#[test]
fn empty_brief_missing_numeric_value_and_part_id_vs_whole_part_checks() {
    let c = Case::new("semantics");
    let empty_brief = r#"{
      "schema": "bluedraft.evidence.v1",
      "objective": "exact_replica",
      "sources": [],
      "claims": []
    }"#;
    c.write(
        "root.bp.toml",
        &root_blueprint(r#"evidence = "evidence.json""#, "INFERRED", "INFERRED"),
    );
    c.write("evidence.json", empty_brief);
    let pf_empty_ok = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        true,
    );
    assert_eq!(pf_empty_ok["passed"], true, "{pf_empty_ok}");

    // Certifying numeric value cannot be omitted
    c.write(
        "root.bp.toml",
        &root_blueprint(r#"evidence = "evidence.json""#, "MEASURED", "INFERRED"),
    );
    c.write(
        "evidence.json",
        r#"{
          "schema": "bluedraft.evidence.v1",
          "objective": "exact_replica",
          "sources": [{ "id": "spec", "kind": "exact_specimen", "locator": "bench", "revision": "s1" }],
          "claims": [{
            "target": "var:W",
            "property": "value",
            "units": "mm",
            "status": "measured",
            "source_ids": ["spec"],
            "revisions": { "spec": "s1" }
          }]
        }"#,
    );
    let pf_no_val = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        false,
    );
    assert!(pf_no_val["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "evidence_missing_value"));

    // Documented part_id from service_manual does NOT certify whole-part MEASURED
    c.write(
        "root.bp.toml",
        &root_blueprint(r#"evidence = "evidence.json""#, "INFERRED", "MEASURED"),
    );
    c.write(
        "evidence.json",
        r#"{
          "schema": "bluedraft.evidence.v1",
          "objective": "exact_replica",
          "sources": [{ "id": "manual", "kind": "service_manual", "locator": "p.14", "revision": "r1" }],
          "claims": [{
            "target": "part:board",
            "property": "part_id",
            "value": "B22",
            "status": "documented",
            "source_ids": ["manual"],
            "revisions": { "manual": "r1" }
          }]
        }"#,
    );
    let pf_part_id = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        false,
    );
    assert!(pf_part_id["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "evidence_unverified_measured"
            && d["message"].as_str().unwrap_or("").contains("part_id")));
}

#[test]
fn missing_bound_file_blocks_hard_while_legacy_unbound_warns_and_passes() {
    // Missing bound file: NO silent fallback
    let bound = Case::new("missing-bound");
    bound.write(
        "root.bp.toml",
        &root_blueprint(r#"evidence = "evidence.json""#, "INFERRED", "INFERRED"),
    );
    let pf_missing = bound.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        false,
    );
    assert_eq!(pf_missing["passed"], false);
    assert!(pf_missing["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "missing_evidence" && d["severity"] == "error"));

    let plan_missing = bound.json(&["plan", "--spec", "root.bp.toml"], true);
    assert_eq!(plan_missing["ready_to_sculpt"], false);
    assert_eq!(plan_missing["measured_summary"]["evidence"]["passed"], false);
    assert_eq!(
        plan_missing["measured_summary"]["evidence"]["blocking"][0]["code"],
        "missing_evidence"
    );

    // Legacy unbound project without [meta].evidence and without reference-intent.json: warn only
    let legacy = Case::new("legacy-unbound");
    legacy.write("root.bp.toml", &root_blueprint("", "MEASURED", "INFERRED"));
    let pf_legacy = legacy.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        true,
    );
    assert_eq!(pf_legacy["passed"], true, "{pf_legacy}");
    assert!(pf_legacy["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "unbound_measured" && d["severity"] == "warning"));
}

#[test]
fn reference_intent_marker_enforces_root_binding_and_objective_parity() {
    let c = Case::new("ref-intent");
    c.write(
        "reference-intent.json",
        r#"{
          "schema": "bluedraft.brief.v1",
          "objective": "exact_replica",
          "created_by": "companion-test"
        }"#,
    );
    // Omitted [meta].evidence MUST block both plan and strict preflight
    c.write("root.bp.toml", &root_blueprint("", "INFERRED", "INFERRED"));

    let plan_unbound = c.json(&["plan", "--spec", "root.bp.toml"], true);
    assert_eq!(plan_unbound["ready_to_sculpt"], false);
    assert_eq!(
        plan_unbound["measured_summary"]["evidence"]["blocking"][0]["code"],
        "missing_evidence_binding"
    );

    let pf_unbound = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        false,
    );
    assert!(pf_unbound["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "missing_evidence_binding" && d["severity"] == "error"));

    // Bind evidence with mismatched objective -> blocks with evidence_objective_mismatch
    c.write(
        "root.bp.toml",
        &root_blueprint(r#"evidence = "evidence.json""#, "INFERRED", "INFERRED"),
    );
    c.write(
        "evidence.json",
        r#"{
          "schema": "bluedraft.evidence.v1",
          "objective": "original_design",
          "sources": [],
          "claims": []
        }"#,
    );
    let pf_mismatch = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        false,
    );
    assert!(pf_mismatch["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "evidence_objective_mismatch" && d["severity"] == "error"));

    // Matching objective -> passes!
    c.write(
        "evidence.json",
        r#"{
          "schema": "bluedraft.evidence.v1",
          "objective": "exact_replica",
          "sources": [],
          "claims": []
        }"#,
    );
    let pf_ok = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        true,
    );
    assert_eq!(pf_ok["passed"], true, "{pf_ok}");
}

#[test]
fn nested_targets_and_project_pack_edit_unpack_roundtrip() {
    let c = Case::new("nested-pack");
    c.write(
        "reference-intent.json",
        r#"{
          "schema": "bluedraft.brief.v1",
          "objective": "exact_replica"
        }"#,
    );
    c.write(
        "root.bp.toml",
        r#"[meta]
name = "Root Unit"
units = "mm"
evidence = "evidence.json"

[envelope]
width = "W"
height = 40.0
depth = 120.0

[layout]
palette = { shell = "polymer:444850" }
solids = """
:shell
shell_geo shell box W,40,120
"""

[vars]
W = { expr = "380", provenance = "MEASURED" }

[[parts]]
id = "shell"
label = "Outer Shell"
role = "shell_outer"
layer = "shell"
detail_level = "shell"
shape = "box"
pos = [0.0, 20.0, 0.0]
size = ["W", 40.0, 120.0]
provenance = "INFERRED"

[[parts]]
id = "sub_pcb"
label = "PCB Subassembly"
role = "internal"
layer = "pcb"
detail_level = "expanded"
sub_blueprint = "sub/pcb.bp.toml"
shape = "box"
pos = [0.0, 15.0, 0.0]
size = [120.0, 4.0, 50.0]
provenance = "INFERRED"
"#,
    );
    c.write(
        "sub/pcb.bp.toml",
        r#"[meta]
name = "Child PCB"
units = "mm"

[envelope]
width = "W"
height = 2.0
depth = 50.0

[layout]
palette = { fr4 = "polymer:1f5c35" }
solids = """
:board
pcb_geo fr4 box W,2,50
"""

[vars]
W = { expr = "120", provenance = "MEASURED" }

[[parts]]
id = "board"
label = "FR4 Board"
role = "internal"
layer = "board"
detail_level = "shell"
shape = "box"
pos = [0.0, 1.0, 0.0]
size = ["W", 2.0, 50.0]
provenance = "MEASURED"
"#,
    );
    c.write(
        "evidence.json",
        r#"{
          "schema": "bluedraft.evidence.v1",
          "objective": "exact_replica",
          "sources": [
            { "id": "spec", "kind": "exact_specimen", "locator": "bench", "revision": "s1" }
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
              "target": "sub_pcb/var:W",
              "property": "value",
              "value": 120,
              "units": "mm",
              "status": "measured",
              "source_ids": ["spec"],
              "revisions": { "spec": "s1" }
            },
            {
              "target": "sub_pcb/part:board",
              "property": "dimensions",
              "value": [120, 2, 50],
              "units": "mm",
              "status": "measured",
              "source_ids": ["spec"],
              "revisions": { "spec": "s1" }
            }
          ]
        }"#,
    );

    // Nested root + child targets pass strict preflight
    let pf_ok = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        true,
    );
    assert_eq!(pf_ok["passed"], true, "{pf_ok}");

    // Pack -> Inspect -> Edit evidence.json -> Unpack -> Re-preflight
    c.exec(&["project", "pack", "root.bp.toml", "--out", "unit.bdproject"], true);
    let insp = c.json(&["project", "inspect", "unit.bdproject"], true);
    assert_eq!(insp["evidence"]["path"], "evidence.json");
    assert_eq!(insp["evidence"]["objective"], "exact_replica");
    assert_eq!(insp["referenceIntent"]["path"], "reference-intent.json");

    c.write(
        "evidence_v2.json",
        r#"{
          "schema": "bluedraft.evidence.v1",
          "objective": "exact_replica",
          "notes": "updated revision",
          "sources": [
            { "id": "spec", "kind": "exact_specimen", "locator": "bench", "revision": "s2" }
          ],
          "claims": [
            {
              "target": "var:W",
              "property": "value",
              "value": 380,
              "units": "mm",
              "status": "measured",
              "source_ids": ["spec"],
              "revisions": { "spec": "s2" }
            },
            {
              "target": "sub_pcb/var:W",
              "property": "value",
              "value": 120,
              "units": "mm",
              "status": "measured",
              "source_ids": ["spec"],
              "revisions": { "spec": "s2" }
            },
            {
              "target": "sub_pcb/part:board",
              "property": "dimensions",
              "value": [120, 2, 50],
              "units": "mm",
              "status": "measured",
              "source_ids": ["spec"],
              "revisions": { "spec": "s2" }
            }
          ]
        }"#,
    );
    c.exec(
        &[
            "project",
            "edit",
            "unit.bdproject",
            "--file",
            "evidence.json",
            "--source",
            "evidence_v2.json",
            "--out",
            "unit_v2.bdproject",
        ],
        true,
    );
    let insp2 = c.json(&["project", "inspect", "unit_v2.bdproject"], true);
    assert_ne!(insp["revision"], insp2["revision"]);

    c.exec(&["project", "unpack", "unit_v2.bdproject", "--out", "reopened"], true);
    let pf_reopened = c.json(
        &[
            "build",
            "reopened/root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        true,
    );
    assert_eq!(pf_reopened["passed"], true, "{pf_reopened}");

    // Child blueprint attempting to bind [meta].evidence must be rejected
    c.write(
        "sub/pcb.bp.toml",
        r#"[meta]
name = "Child PCB"
units = "mm"
evidence = "child.json"

[envelope]
width = "W"
height = 2.0
depth = 50.0

[layout]
palette = { fr4 = "polymer:1f5c35" }
solids = """
:board
pcb_geo fr4 box W,2,50
"""

[vars]
W = { expr = "120", provenance = "MEASURED" }

[[parts]]
id = "board"
label = "FR4 Board"
role = "internal"
layer = "board"
detail_level = "shell"
shape = "box"
pos = [0.0, 1.0, 0.0]
size = ["W", 2.0, 50.0]
provenance = "MEASURED"
"#,
    );
    let pf_child_ev = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        false,
    );
    assert!(pf_child_ev["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "child_evidence_unsupported" && d["severity"] == "error"));
}

#[test]
fn build_solve_hash_invalidates_when_bound_evidence_changes() {
    let c = Case::new("cache-hash");
    c.write(
        "root.bp.toml",
        &root_blueprint(r#"evidence = "evidence.json""#, "MEASURED", "INFERRED"),
    );
    let ev_s1 = r#"{
      "schema": "bluedraft.evidence.v1",
      "objective": "exact_replica",
      "sources": [{ "id": "spec", "kind": "exact_specimen", "locator": "bench", "revision": "s1" }],
      "claims": [{
        "target": "var:W",
        "property": "value",
        "value": 380,
        "units": "mm",
        "status": "measured",
        "source_ids": ["spec"],
        "revisions": { "spec": "s1" }
      }]
    }"#;
    c.write("evidence.json", ev_s1);
    let r1 = c.json(
        &[
            "build",
            "root.bp.toml",
            "--dry-run",
            "--native-only",
            "--strict",
            "--skip-bake",
            "--skip-dfm",
            "--json",
        ],
        true,
    );
    let h1 = r1["stages"][0]["hash"].as_str().unwrap().to_owned();

    let ev_s2 = ev_s1.replace("\"s1\"", "\"s2\"");
    c.write("evidence.json", &ev_s2);
    let r2 = c.json(
        &[
            "build",
            "root.bp.toml",
            "--dry-run",
            "--native-only",
            "--strict",
            "--skip-bake",
            "--skip-dfm",
            "--json",
        ],
        true,
    );
    let h2 = r2["stages"][0]["hash"].as_str().unwrap().to_owned();
    assert_ne!(h1, h2, "solve stage hash must change when bound evidence.json changes");
}

#[test]
fn disputed_conflicting_and_value_mismatch_claims_block_strict_preflight() {
    let c = Case::new("disputes");
    c.write(
        "root.bp.toml",
        &root_blueprint(r#"evidence = "evidence.json""#, "MEASURED", "INFERRED"),
    );

    // 1. Two active certifying claims with conflicting numeric values block with evidence_disputed
    c.write(
        "evidence.json",
        r#"{
          "schema": "bluedraft.evidence.v1",
          "objective": "exact_replica",
          "sources": [
            { "id": "s_a", "kind": "exact_specimen", "locator": "caliper A", "revision": "r1" },
            { "id": "s_b", "kind": "service_manual", "locator": "p.4", "revision": "r1" }
          ],
          "claims": [
            {
              "target": "var:W",
              "property": "value",
              "value": 380,
              "units": "mm",
              "status": "measured",
              "source_ids": ["s_a"],
              "revisions": { "s_a": "r1" }
            },
            {
              "target": "var:W",
              "property": "value",
              "value": 382,
              "units": "mm",
              "status": "documented",
              "source_ids": ["s_b"],
              "revisions": { "s_b": "r1" }
            }
          ]
        }"#,
    );
    let pf_conflict = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        false,
    );
    assert!(pf_conflict["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "evidence_disputed" && d["severity"] == "error"));

    // 2. Marking the conflicting claim `rejected` resolves the dispute and passes
    let resolved = r#"{
      "schema": "bluedraft.evidence.v1",
      "objective": "exact_replica",
      "sources": [
        { "id": "s_a", "kind": "exact_specimen", "locator": "caliper A", "revision": "r1" },
        { "id": "s_b", "kind": "service_manual", "locator": "p.4", "revision": "r1" }
      ],
      "claims": [
        {
          "target": "var:W",
          "property": "value",
          "value": 380,
          "units": "mm",
          "status": "measured",
          "source_ids": ["s_a"],
          "revisions": { "s_a": "r1" }
        },
        {
          "target": "var:W",
          "property": "value",
          "value": 382,
          "units": "mm",
          "status": "rejected",
          "source_ids": ["s_b"],
          "revisions": { "s_b": "r1" }
        }
      ]
    }"#;
    c.write("evidence.json", resolved);
    let pf_resolved = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        true,
    );
    assert_eq!(pf_resolved["passed"], true, "{pf_resolved}");

    // 3. Value disagreement against solved blueprint blocks with evidence_value_mismatch
    let mismatch = resolved.replace("\"value\": 380", "\"value\": 375");
    c.write("evidence.json", &mismatch);
    let pf_mismatch = c.json(
        &[
            "build",
            "root.bp.toml",
            "--preflight",
            "--native-only",
            "--strict",
            "--json",
        ],
        false,
    );
    assert!(pf_mismatch["diagnostics"]
        .as_array()
        .unwrap()
        .iter()
        .any(|d| d["code"] == "evidence_value_mismatch" && d["severity"] == "error"));
}

#[test]
fn original_design_and_family_relative_allow_no_binding_but_validate_when_bound() {
    for objective in ["original_design", "family_relative"] {
        let c = Case::new(&format!("intent-{objective}"));
        c.write(
            "reference-intent.json",
            &format!(
                r#"{{
                  "schema": "bluedraft.brief.v1",
                  "objective": "{objective}",
                  "created_by": "companion-test"
                }}"#
            ),
        );

        // 1. Omitted [meta].evidence MUST pass plan, strict preflight, and project pack
        c.write("root.bp.toml", &root_blueprint("", "INFERRED", "INFERRED"));

        let plan_ok = c.json(&["plan", "--spec", "root.bp.toml"], true);
        assert_eq!(plan_ok["measured_summary"]["reference_intent"]["objective"], objective);
        assert!(
            plan_ok["measured_summary"].get("evidence").is_none()
                || plan_ok["measured_summary"]["evidence"].is_null(),
            "no synthetic blocking evidence summary when optional binding omitted: {plan_ok}"
        );

        let pf_unbound = c.json(
            &[
                "build",
                "root.bp.toml",
                "--preflight",
                "--native-only",
                "--strict",
                "--json",
            ],
            true,
        );
        assert_eq!(pf_unbound["passed"], true, "{objective} unbound failed: {pf_unbound}");
        assert!(!pf_unbound["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["code"] == "missing_evidence_binding"));

        c.exec(
            &["project", "pack", "root.bp.toml", "--out", "unbound.bdproject"],
            true,
        );
        let insp = c.json(&["project", "inspect", "unbound.bdproject"], true);
        assert_eq!(insp["referenceIntent"]["objective"], objective);

        // 2. When [meta].evidence IS bound, mismatched objective still blocks
        c.write(
            "root.bp.toml",
            &root_blueprint(r#"evidence = "evidence.json""#, "MEASURED", "INFERRED"),
        );
        c.write(
            "evidence.json",
            r#"{
              "schema": "bluedraft.evidence.v1",
              "objective": "exact_replica",
              "sources": [{ "id": "spec", "kind": "exact_specimen", "locator": "bench", "revision": "s1" }],
              "claims": [{
                "target": "var:W",
                "property": "value",
                "value": 380,
                "units": "mm",
                "status": "measured",
                "source_ids": ["spec"],
                "revisions": { "spec": "s1" }
              }]
            }"#,
        );
        let pf_mismatch = c.json(
            &[
                "build",
                "root.bp.toml",
                "--preflight",
                "--native-only",
                "--strict",
                "--json",
            ],
            false,
        );
        assert!(pf_mismatch["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["code"] == "evidence_objective_mismatch" && d["severity"] == "error"));

        // 3. Bound evidence with matching objective and invalid sibling claim still blocks
        c.write(
            "evidence.json",
            &format!(
                r#"{{
                  "schema": "bluedraft.evidence.v1",
                  "objective": "{objective}",
                  "sources": [
                    {{ "id": "spec", "kind": "exact_specimen", "locator": "bench", "revision": "s1" }},
                    {{ "id": "sib", "kind": "sibling_reference", "locator": "ref", "revision": "v1" }}
                  ],
                  "claims": [
                    {{
                      "target": "var:W",
                      "property": "value",
                      "value": 380,
                      "units": "mm",
                      "status": "measured",
                      "source_ids": ["spec"],
                      "revisions": {{ "spec": "s1" }}
                    }},
                    {{
                      "target": "part:board",
                      "property": "part_id",
                      "value": "B22",
                      "status": "measured",
                      "source_ids": ["sib"],
                      "revisions": {{ "sib": "v1" }}
                    }}
                  ]
                }}"#
            ),
        );
        let pf_bad_claim = c.json(
            &[
                "build",
                "root.bp.toml",
                "--preflight",
                "--native-only",
                "--strict",
                "--json",
            ],
            false,
        );
        assert!(pf_bad_claim["diagnostics"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["code"] == "evidence_unsupported_source" && d["severity"] == "error"));

        // 4. Bound evidence with matching objective and valid claim passes
        c.write(
            "evidence.json",
            &format!(
                r#"{{
                  "schema": "bluedraft.evidence.v1",
                  "objective": "{objective}",
                  "sources": [{{ "id": "spec", "kind": "exact_specimen", "locator": "bench", "revision": "s1" }}],
                  "claims": [{{
                    "target": "var:W",
                    "property": "value",
                    "value": 380,
                    "units": "mm",
                    "status": "measured",
                    "source_ids": ["spec"],
                    "revisions": {{ "spec": "s1" }}
                  }}]
                }}"#
            ),
        );
        let pf_bound_ok = c.json(
            &[
                "build",
                "root.bp.toml",
                "--preflight",
                "--native-only",
                "--strict",
                "--json",
            ],
            true,
        );
        assert_eq!(pf_bound_ok["passed"], true, "{pf_bound_ok}");
    }
}
