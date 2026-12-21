//! Common fit authority. Locate the original TOML tokens, never reserialize a
//! project on a solver write, and keep proposed source separate from commit.
use anyhow::{bail, ensure, Context, Result};
use bluedraft_engine::{
    digest::sha256_hex,
    schema::{BlueprintSpec, Provenance, VarInput},
    solve::solve_blueprint,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, io::Write, path::Path};

pub(crate) fn editable(spec: &BlueprintSpec, key: &str) -> Option<(f64, Option<f64>, Option<f64>)> {
    if key == "span"
        && spec
            .layout
            .as_ref()
            .is_some_and(|l| l.spatial_revision.is_some())
    {
        return None;
    }
    let scalar = match spec.vars.get(key)? {
        VarInput::Number(v) => (*v, None, None),
        VarInput::Expr(v) => (v.trim().parse().ok()?, None, None),
        VarInput::Detailed(d) if d.provenance == Provenance::Inferred && d.expr.is_none() => {
            (d.initial?, d.min, d.max)
        }
        _ => return None,
    };
    let (v, min, max) = scalar;
    (v.is_finite()
        && min.is_none_or(|a| a.is_finite() && v >= a)
        && max.is_none_or(|a| a.is_finite() && v <= a)
        && !matches!((min,max),(Some(a),Some(b)) if a>=b))
    .then_some(scalar)
}

// A free input can also move an indirectly locked measurement via the
// equation solver. Compare the actual solved values, in native units.
pub(crate) fn preserved(base: &BlueprintSpec, after: &BTreeMap<String, f64>) -> Result<()> {
    let guarded = |k: &str, v: &VarInput| {
        matches!(v,VarInput::Detailed(d) if d.provenance!=Provenance::Inferred)
            || (k == "span"
                && base
                    .layout
                    .as_ref()
                    .is_some_and(|l| l.spatial_revision.is_some()))
    };
    if base.vars.iter().any(|(k, v)| guarded(k, v)) {
        let before = solve_blueprint(base)?;
        for (k, v) in &base.vars {
            if guarded(k, v) {
                ensure!(
                    before.vars.get(k) == after.get(k),
                    "locked measurement {k} moved indirectly"
                );
            }
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct Locations {
    #[serde(default)]
    vars: BTreeMap<String, toml::Spanned<toml::Value>>,
}

pub fn validate_targets(spec: &BlueprintSpec, names: &[String]) -> Result<()> {
    for name in names {
        ensure!(
            editable(spec, name).is_some(),
            "locked, derived, unknown or unsupported fit target {name:?}"
        );
    }
    Ok(())
}

pub fn proposed_source(raw: &str, values: &BTreeMap<String, f64>) -> Result<String> {
    let spec: BlueprintSpec = toml::from_str(raw)?;
    let loc: Locations = toml::from_str(raw)?;
    let mut changes = Vec::new();
    for (key, &v) in values {
        let (_, lo, hi) = editable(&spec, key)
            .with_context(|| format!("locked, derived or unsupported variable {key:?}"))?;
        ensure!(
            v.is_finite() && lo.is_none_or(|x| v >= x) && hi.is_none_or(|x| v <= x),
            "out of range value for {key}"
        );
        let token = loc.vars.get(key).context("missing source location")?;
        let mut span = token.span();
        if matches!(spec.vars[key], VarInput::Detailed(_)) {
            let literal = raw.get(span.clone()).context("unsupported source range")?;
            ensure!(
                literal.starts_with('{'),
                "only inline initial values can be edited"
            );
            let table = BTreeMap::<String, toml::Spanned<toml::Value>>::deserialize(
                toml::de::ValueDeserializer::parse(literal)?,
            )?;
            let field = table
                .get("initial")
                .context("missing initial value")?
                .span();
            span = (span.start + field.start)..(span.start + field.end);
        }
        let old = raw
            .get(span.clone())
            .context("unsupported scalar location")?;
        let text = match old.as_bytes().first() {
            Some(b'"' | b'\'') if old.len() >= 2 && old.ends_with(&old[0..1]) => {
                ensure!(
                    old[1..old.len() - 1].trim().parse::<f64>().is_ok(),
                    "unsupported expression"
                );
                format!("{}{v}{}", &old[..1], &old[..1])
            }
            _ => {
                ensure!(
                    old.replace('_', "").parse::<f64>().is_ok(),
                    "unsupported literal"
                );
                format!("{v:?}")
            }
        };
        changes.push((span, text));
    }
    let mut out = raw.to_owned();
    changes.sort_by_key(|c| c.0.start);
    for (span, text) in changes.into_iter().rev() {
        out.replace_range(span, &text)
    }
    let parsed: BlueprintSpec = toml::from_str(&out)?;
    let solved = solve_blueprint(&parsed)?;
    ensure!(solved.passed, "patched blueprint failed constraints");
    for (k, v) in values {
        ensure!(
            solved
                .vars
                .get(k)
                .is_some_and(|a| (a - v).abs() <= 1e-8 * v.abs().max(1.0)),
            "solver moved requested variable {k}"
        );
    }
    preserved(&spec, &solved.vars)?;
    Ok(out)
}

/// Return source only to the local caller, never to an agent's tool prompt.
pub fn plan(path: &Path, expected: Option<&str>, values: &BTreeMap<String, f64>) -> Result<Value> {
    let raw = fs::read_to_string(path)?;
    let digest = sha256_hex(raw.as_bytes());
    ensure!(
        values.is_empty() || expected.is_some(),
        "a source digest is required for proposals"
    );
    ensure!(expected.is_none_or(|x| x == digest), "stale source digest");
    let spec: BlueprintSpec = toml::from_str(&raw)?;
    let mm = spec.meta.units.to_meters() * 1000.;
    let controls = spec
        .vars
        .keys()
        .map(|name| match editable(&spec, name) {
            Some((v, min, max)) => {
                json!({"name":name,"value":v,"min":min,"max":max,"editable":true})
            }
            None => json!({"name":name,"editable":false}),
        })
        .collect::<Vec<_>>();
    let mut result = json!({"schema":"bluedraft.reference-controls.v1","source_sha256":digest,"mm_per_unit":mm,"controls":controls});
    if !values.is_empty() {
        let next = proposed_source(&raw, values)?;
        result["candidate_sha256"] = json!(sha256_hex(next.as_bytes()));
        result["source"] = json!(next);
    }
    Ok(result)
}

pub fn commit(path: &Path, raw: &str, values: &BTreeMap<String, f64>) -> Result<()> {
    let edited = proposed_source(raw, values)?;
    let meta = fs::symlink_metadata(path)?;
    ensure!(meta.is_file(), "expected regular blueprint");
    let tmp = path.with_file_name(format!(".bd-fit-{}.tmp", sha256_hex(raw.as_bytes())));
    let mut out = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&tmp)?;
    let result = (|| -> Result<()> {
        out.set_permissions(meta.permissions())?;
        out.write_all(edited.as_bytes())?;
        out.sync_all()?;
        if fs::read(path)? != raw.as_bytes() {
            bail!("stale blueprint, discarded fit")
        }
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

/// Read-only pair evidence, never an inferred subject identity.
pub fn links(input: &Value) -> Result<Value> {
    use bluedraft_engine::spatial::reference::{
        propose_view_links, LinkBudget, ReferenceViewInput,
    };
    let views: Vec<ReferenceViewInput> = serde_json::from_value(input["views"].clone())?;
    ensure!((2..=4).contains(&views.len()), "supply two to four views");
    let mut ids = std::collections::BTreeSet::new();
    for v in &views {
        ensure!(
            !v.ref_id.is_empty() && v.ref_id.len() <= 96 && ids.insert(v.ref_id.clone()),
            "expected unique view IDs"
        );
        let file = Path::new(v.image_path.as_deref().context("missing image_path")?);
        let st = file.symlink_metadata()?;
        ensure!(
            st.is_file() && st.len() <= 40 * 1024 * 1024,
            "invalid reference image"
        );
    }
    let budget: LinkBudget = serde_json::from_value(json!({}))?;
    Ok(serde_json::to_value(propose_view_links(&views, &budget)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    const FIXTURE: &str = r#"[meta]
name = "Review"
category = "test"
units = "mm"
[envelope]
width=100
depth=20
height=40
[vars]
a = 20
b = { initial = 4.5, min = 1, max = 9, note = "keep 4.5" }  # keep formatting
known = { initial = 10, provenance = "measured" }
derived = { expr = "a * 2", provenance = "measured" }
catalog = { initial = 5, provenance = "standard" }
"#;
    #[test]
    fn source_tokens_and_locks() {
        let patch =
            |key: &str, v: f64| proposed_source(FIXTURE, &BTreeMap::from([(key.to_string(), v)]));
        for key in ["known", "derived", "catalog", "a", "absent"] {
            assert!(patch(key, 7.).is_err(), "{key}");
        }
        assert!(patch("b", 12.).is_err());
        assert_eq!(
            patch("b", 6.25).unwrap(),
            FIXTURE.replacen("initial = 4.5", "initial = 6.25", 1)
        );
    }
    #[test]
    fn stale_source_never_overwrites_newer_edits() {
        let p = std::env::temp_dir().join(format!(
            "bd-stale-{}-{}.toml",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut f = fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&p)
            .unwrap();
        f.write_all(b"newer").unwrap();
        assert!(commit(&p, FIXTURE, &BTreeMap::from([("b".to_string(), 5.)])).is_err());
        assert_eq!(fs::read(&p).unwrap(), b"newer");
        fs::remove_file(p).unwrap();
    }
}
