//! Blueprint-driven, local-space geometry. Generate a standalone asset or
//! replace a named rigid primitive while keeping its material and scene graph.
//! Native assembly and trusted project detail previews use this same path.
mod curves;
mod hollow;
#[cfg(test)]
mod tests;
mod writer;

use crate::{
    expr::{eval_expr, extract_deps},
    hierarchy::{load_spec_file, read_glb_raw, write_glb_raw},
    schema::BlueprintSpec,
    solve::{solve_blueprint, SolvedBlueprint},
};
use anyhow::{ensure, Context, Result};
use glam::{DQuat, DVec3 as V, EulerRot};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Panel,
    Hollow,
    Sweep,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Form {
    pub target: String,
    pub kind: Kind,
    #[serde(default)]
    pub rotation_deg: [f64; 3],
    #[serde(default)]
    pub translation: [f64; 3],
    pub params: BTreeMap<String, Value>,
}

#[derive(Default, Debug)]
struct Surface {
    positions: Vec<[f64; 3]>,
    uv: Vec<[f64; 2]>,
    triangles: Vec<[u32; 3]>,
}
impl Surface {
    fn vertex(&mut self, p: V, uv: [f64; 2]) -> u32 {
        let idx = self.positions.len() as u32;
        self.positions.push(p.into());
        self.uv.push(uv);
        idx
    }

    // Merge exact positions for topology and normals only. Coincident
    // vertices on opposite sides of a texture seam retain distinct UVs.
    fn weld(&self) -> Vec<usize> {
        let mut seen = std::collections::HashMap::new();
        self.positions
            .iter()
            .enumerate()
            .map(|(i, p)| {
                *seen
                    .entry(p.map(|x| if x == 0. { 0 } else { x.to_bits() }))
                    .or_insert(i)
            })
            .collect()
    }

    fn check(&self) -> Result<()> {
        let n = self.positions.len();
        ensure!(
            (4..=262_144).contains(&n)
                && self.uv.len() == n
                && !self.triangles.is_empty()
                && self.triangles.len() <= 524_288,
            "invalid form vertex or triangle budget"
        );
        ensure!(
            self.positions
                .iter()
                .flatten()
                .chain(self.uv.iter().flatten())
                .all(|x| x.is_finite() && x.abs() < 1e10),
            "invalid form coordinate"
        );
        let weld = self.weld();
        let mut edges = Vec::with_capacity(3 * self.triangles.len());
        let mut volume = 0.;
        for &[a, b, c] in &self.triangles {
            ensure!((a.max(b).max(c) as usize) < n, "bad surface index");
            let [u, v, w] = [a, b, c].map(|i| V::from(self.positions[i as usize]));
            let cross = (v - u).cross(w - u);
            ensure!(cross.length_squared() > 0., "degenerate surface triangle");
            volume += u.dot(cross);
            for (x, y) in [(a, b), (b, c), (c, a)] {
                let (x, y) = (weld[x as usize], weld[y as usize]);
                edges.push((x.min(y), x.max(y), x < y));
            }
        }
        edges.sort_unstable();
        ensure!(
            edges.len().is_multiple_of(2)
                && edges
                    .chunks_exact(2)
                    .all(|e| e[0].0 == e[1].0 && e[0].1 == e[1].1 && !e[0].2 && e[1].2),
            "open or inconsistently wound form"
        );
        ensure!(volume > 0., "non-positive enclosed volume");
        Ok(())
    }
}
fn resolve(v: &mut Value, solved: &SolvedBlueprint, bindings: &mut BTreeSet<String>) -> Result<()> {
    match v {
        Value::String(s) => {
            let x = eval_expr(s, &solved.vars)?;
            bindings.extend(extract_deps(s)?);
            *v = if x.fract() == 0. && x.abs() < 9e15 {
                json!(x as i64)
            } else {
                json!(x)
            };
        }
        Value::Array(a) => {
            for item in a {
                resolve(item, solved, bindings)?
            }
        }
        Value::Object(m) => {
            for val in m.values_mut() {
                resolve(val, solved, bindings)?
            }
        }
        _ => {}
    }
    Ok(())
}

fn generate(
    form: &Form,
    solved: &SolvedBlueprint,
    bindings: &mut BTreeSet<String>,
) -> Result<Surface> {
    let mut params = serde_json::to_value(&form.params)?;
    resolve(&mut params, solved, bindings)?;
    let mut mesh = match form.kind {
        Kind::Panel => curves::panel(serde_json::from_value(params)?)?,
        Kind::Hollow => {
            // The profile kernel's fixed tolerances are expressed in mm.
            let mut profile: hollow::Hollow = serde_json::from_value(params)?;
            let mm = solved.units.to_meters() * 1000.;
            for v in profile.outer.iter_mut().chain(&mut profile.inner).flatten() {
                *v *= mm;
            }
            profile.lip_height *= mm;
            let mut mesh = hollow::generate(&profile)?;
            for v in mesh.positions.iter_mut().flatten() {
                *v /= mm;
            }
            mesh
        }
        Kind::Sweep => curves::sweep(serde_json::from_value(params)?)?,
    };
    let [x, y, z] = form.rotation_deg.map(f64::to_radians);
    let rotation = DQuat::from_euler(EulerRot::XYZ, x, y, z);
    for point in &mut mesh.positions {
        let pos =
            (rotation * V::from(*point) + V::from(form.translation)) * solved.units.to_meters();
        // Check the geometry at the precision actually written to glTF.
        *point = pos.as_vec3().as_dvec3().to_array();
    }
    mesh.check()?;
    Ok(mesh)
}

fn forms(spec: &BlueprintSpec) -> &[Form] {
    spec.build
        .as_ref()
        .map(|b| b.forms.as_slice())
        .unwrap_or_default()
}
pub fn enabled(spec: &BlueprintSpec) -> bool {
    !forms(spec).is_empty()
}

/// Fully authored local shells can start with an empty, in-memory template.
/// Expanded children and proxies are still handled by the scene assembler.
pub fn standalone(spec: &BlueprintSpec) -> bool {
    enabled(spec)
        && spec.layout.is_none()
        && spec.build.as_ref().is_none_or(|b| b.root_sculta.is_none())
        && spec
            .parts
            .iter()
            .filter(|p| p.detail_level == crate::schema::DetailLevel::Shell)
            .all(|p| forms(spec).iter().any(|f| f.target == p.id))
}

pub(crate) fn empty_source(spec: &BlueprintSpec) -> Result<(Value, Vec<u8>)> {
    ensure!(
        standalone(spec),
        "no complete local forms for this blueprint"
    );
    Ok((writer::blank(forms(spec)), Vec::new()))
}

fn evaluate<F: FnMut(&Form, &SolvedBlueprint, Surface) -> Result<()>>(
    spec: &BlueprintSpec,
    mut emit: F,
) -> Result<BTreeSet<String>> {
    let mut bindings = BTreeSet::new();
    if !enabled(spec) {
        return Ok(bindings);
    }
    let solved = solve_blueprint(spec)?;
    ensure!(solved.passed, "local blueprint constraints failed");
    let mut ids = BTreeSet::new();
    let mut vertices = 0;
    for form in forms(spec) {
        ensure!(
            ids.insert(&form.target)
                && solved
                    .parts
                    .iter()
                    .any(|p| p.id == form.target
                        && p.detail_level == crate::schema::DetailLevel::Shell),
            "unknown, non-local or duplicate form target {:?}",
            form.target
        );
        let mesh = generate(form, &solved, &mut bindings)
            .with_context(|| format!("form {:?}", form.target))?;
        vertices += mesh.positions.len();
        ensure!(vertices <= 1_000_000, "form vertex budget exceeded");
        emit(form, &solved, mesh)?;
    }
    Ok(bindings)
}

/// Validate all dimensions and bindings before the expensive assembly steps.
pub fn preflight(spec: &BlueprintSpec, source: Option<&Path>) -> Result<BTreeSet<String>> {
    if !enabled(spec) {
        return Ok(BTreeSet::new());
    }
    let template = source.map(read_glb_raw).transpose()?;
    evaluate(spec, |f, _, _| {
        if let Some((ref doc, _)) = template {
            writer::locate(doc, &f.target)?;
        }
        Ok(())
    })
}

pub(crate) fn apply(
    spec: &BlueprintSpec,
    doc: &mut Value,
    bin: &mut Vec<u8>,
) -> Result<Vec<Value>> {
    let mut report = Vec::new();
    if !enabled(spec) {
        return Ok(report);
    }
    let mut pending = BTreeMap::new();
    evaluate(spec, |f, s, mesh| {
        let bounds = mesh
            .positions
            .iter()
            .map(|p| V::from(*p) / s.units.to_meters())
            .fold(
                (V::splat(f64::INFINITY), V::splat(f64::NEG_INFINITY)),
                |(lo, hi), p| (lo.min(p), hi.max(p)),
            );
        report.push(json!({"target":f.target,"kind":f.kind,"vertices":mesh.positions.len(),"triangles":mesh.triangles.len(),"center":((bounds.0+bounds.1)*0.5).to_array(),"size":(bounds.1-bounds.0).to_array()}));
        writer::replace(doc, &f.target, &mesh, &mut pending)
    })?;
    writer::repack(doc, bin, pending)?;
    Ok(report)
}

pub fn export(path: &Path, source: Option<&Path>, out: &Path) -> Result<Value> {
    let spec = load_spec_file(path)?;
    ensure!(enabled(&spec), "expected [[build.forms]]");
    ensure!(
        !out.canonicalize().is_ok_and(|p| {
            path.canonicalize().ok().as_ref() == Some(&p)
                || source.and_then(|s| s.canonicalize().ok()).as_ref() == Some(&p)
        }) && out.extension().is_some_and(|s| s == "glb"),
        "use a distinct GLB output path"
    );
    let (mut doc, mut bin) = if let Some(p) = source {
        read_glb_raw(p)?
    } else {
        (writer::blank(forms(&spec)), Vec::new())
    };
    let shapes = apply(&spec, &mut doc, &mut bin)?;
    write_glb_raw(out, &mut doc, &mut bin)?;
    Ok(json!({"forms":shapes,"out":out}))
}
