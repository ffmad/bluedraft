//! Compile an optional paper-to-surface treatment in bind space. No dynamic
//! shader source or file references are accepted from an imported project.
//! The PBR surface is the fallback for readers that ignore node extras.
use crate::{mesh::glob_matches, schema::JointKind, solve::SolvedBlueprint};
use anyhow::{ensure, Context, Result};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ink {
    pub parts: Vec<String>,
    /// Direction and fade interval along that direction in local blueprint units.
    pub axis: [f64; 3],
    pub fade: [f64; 2],
    /// Optional line of constant surface slope.
    pub rib: Option<[f64; 3]>,
    #[serde(default)]
    pub lines: Vec<f64>,
    /// The signed hinge excursion translates the fade in either direction.
    pub driver: Option<String>,
    pub angles: Option<[f64; 2]>,
    pub travel: Option<f64>,
}

fn direction(a: [f64; 3]) -> Result<[f64; 3]> {
    Ok(DVec3::from_array(a)
        .try_normalize()
        .context("ink axis must be finite and nonzero")?
        .to_array())
}

fn interval([a, b]: [f64; 2], scale: f64) -> Result<[f64; 2]> {
    let pair = [a * scale, b * scale];
    ensure!(
        pair.iter().all(|v| v.is_finite() && v.abs() <= 1e6) && pair[1] - pair[0] >= 1e-8,
        "ink interval must increase and be finite"
    );
    Ok(pair)
}

impl Ink {
    fn settings(&self, solved: &SolvedBlueprint) -> Result<Value> {
        let scale = solved.units.to_meters();
        ensure!(!self.parts.is_empty(), "ink needs at least one part");
        ensure!(
            self.rib.is_some() == !self.lines.is_empty()
                && self.lines.len() <= 4
                && self.lines.iter().all(|v| (-1.0..=1.0).contains(v)),
            "ink rib requires 1 to 4 slopes in [-1,1]"
        );
        let mut result = json!({
            "version":1, "axis":direction(self.axis)?, "fade":interval(self.fade,scale)?,
            "rib":self.rib.map(direction).transpose()?, "lines":self.lines
        });
        match (&self.driver, self.angles, self.travel) {
            (None, None, None) => (),
            (Some(id), Some(pair), Some(distance)) => {
                let joint = solved
                    .joints
                    .iter()
                    .find(|j| &j.id == id)
                    .with_context(|| format!("unknown ink driver {id}"))?;
                let travel = distance * scale;
                ensure!(
                    !id.is_empty()
                        && id.len() <= 128
                        && id
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'),
                    "invalid ink driver ID"
                );
                ensure!(
                    matches!(joint.kind, JointKind::Hinge)
                        && joint.range[0] > -180.
                        && joint.range[1] < 180.
                        && pair[0] >= joint.range[0]
                        && pair[1] <= joint.range[1],
                    "ink driver must be a hinge within (-180,180) and cover the transition"
                );
                ensure!(
                    travel.is_finite() && travel.abs() <= 1e6 && travel != 0.,
                    "invalid ink travel"
                );
                result["driver"] = json!({"node":format!("pivot_{id}"), "axis":direction(joint.axis)?,
                    "radians":interval(pair,std::f64::consts::PI/180.)?, "travel":travel});
            }
            _ => anyhow::bail!("ink requires driver, angles and travel together"),
        }
        Ok(result)
    }
}

pub(crate) fn apply(root: &mut Value, solved: &SolvedBlueprint, rules: &[Ink]) -> Result<()> {
    if rules.is_empty() {
        return Ok(());
    }
    let nodes = root["nodes"]
        .as_array_mut()
        .context("ink requires mesh nodes")?;
    let mut matched = BTreeSet::new();
    for rule in rules {
        let style = rule.settings(solved)?;
        if let Some(name) = style["driver"]["node"].as_str() {
            ensure!(
                nodes
                    .iter()
                    .filter(|n| n["name"].as_str() == Some(name))
                    .count()
                    == 1,
                "ink driver {name} must resolve to one emitted pivot"
            );
        }
        for id in &rule.parts {
            let part = solved
                .parts
                .iter()
                .find(|p| &p.id == id)
                .with_context(|| format!("unknown ink part {id}"))?;
            let mut found = false;
            for (i, node) in nodes.iter_mut().enumerate() {
                let name = node["name"].as_str().unwrap_or_default();
                if !node["mesh"].is_u64()
                    || !part.mesh_patterns.iter().any(|p| glob_matches(p, name))
                {
                    continue;
                }
                ensure!(matched.insert(i), "multiple ink rules for {name}");
                ensure!(
                    node["extras"].is_null() || node["extras"].is_object(),
                    "cannot merge non-object extras on {name}"
                );
                node["extras"]["bluedraftInk"] = style.clone();
                found = true;
            }
            ensure!(
                found,
                "ink part {id} has no separate mesh node. Preserve named parts in Baker."
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_bad_ranges_and_zero_vectors() {
        assert!(interval([3., 2.], 0.001).is_err());
        assert!(interval([0., f64::NAN], 0.001).is_err());
        assert!(direction([0.; 3]).is_err());
        assert_eq!(direction([-2., 0., 0.]).unwrap(), [-1., 0., 0.]);
        assert_eq!(interval([10., 20.], 0.001).unwrap(), [0.01, 0.02]);
    }
}
