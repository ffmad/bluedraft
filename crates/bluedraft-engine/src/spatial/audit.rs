//! Independent tests on final triangles in the original capture coordinates.
use super::{draft::Projection, load_evidence, MarkKind, Source};
use crate::{
    mesh::{load_glb_meshes, TriMesh},
    schema::BlueprintSpec,
};
use anyhow::{ensure, Context, Result};
use glam::{DVec2 as P, DVec3 as V};
use serde::Serialize;
use std::path::Path;

#[derive(Debug, Default, Serialize)]
pub struct Audit {
    pub revision: String,
    pub expected_samples: usize,
    pub missing_samples: usize,
    pub open_checks: usize,
    pub blocked: usize,
    pub unknown_checks: usize,
    pub filled_unknown: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub held_out: Option<serde_json::Value>,
    pub passed: bool,
}

fn point_dist(p: P, a: P, b: P) -> f64 {
    let d = b - a;
    let t = ((p - a).dot(d) / d.length_squared().max(1e-24)).clamp(0., 1.);
    p.distance(a + t * d)
}
pub(super) fn distance(a: P, b: P, c: P, d: P) -> f64 {
    let v = b - a;
    let w = d - c;
    let k = v.perp_dot(w);
    if k.abs() > 1e-14
        && (0.0..=1.).contains(&((c - a).perp_dot(w) / k))
        && (0.0..=1.).contains(&((c - a).perp_dot(v) / k))
    {
        return 0.;
    }
    point_dist(a, c, d)
        .min(point_dist(b, c, d))
        .min(point_dist(c, a, b))
        .min(point_dist(d, a, b))
}
fn inside(p: P, poly: &[P]) -> bool {
    let mut hit = false;
    for (&a, &b) in poly.iter().zip(poly.iter().cycle().skip(1)) {
        if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y) {
            hit = !hit;
        }
    }
    hit
}
fn overlaps(tri: &[P; 3], points: &[P], radius: Option<f64>) -> bool {
    if (radius.is_none() && inside(tri[0], points)) || inside(points[0], tri) {
        return true;
    }
    let count = points.len() - usize::from(radius.is_some());
    points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .take(count)
        .any(|(&a, &b)| {
            (0..3).any(|i| distance(a, b, tri[i], tri[(i + 1) % 3]) <= radius.unwrap_or(0.) + 1e-7)
        })
}
fn hit(meshes: &[TriMesh], p: V, v: V, len: f64) -> bool {
    meshes.iter().any(|m| m.raycast(p, v, len).is_some())
}
impl Audit {
    fn check(&mut self, found: bool, kind: MarkKind) {
        match kind {
            MarkKind::KeepOpen => {
                self.open_checks += 1;
                self.blocked += usize::from(found);
            }
            MarkKind::Unknown => {
                self.unknown_checks += 1;
                self.filled_unknown += usize::from(found);
            }
            _ => {
                self.expected_samples += 1;
                self.missing_samples += usize::from(!found);
            }
        }
    }
}
/// Check source registration after assembly, even when all cached stages pass.
pub fn audit(report: &Path, spec: &BlueprintSpec, glb: &Path) -> Result<Audit> {
    let (obs, r) = load_evidence(report)?;
    ensure!(
        r.ready
            && spec
                .layout
                .as_ref()
                .and_then(|l| l.spatial_revision.as_ref())
                == Some(&r.revision),
        "missing or stale spatial binding"
    );
    let meshes = load_glb_meshes(glb, 1.)?;
    ensure!(!meshes.is_empty(), "empty reconstruction");
    let mut result = Audit {
        revision: r.revision.clone(),
        ..Audit::default()
    };
    let vars = crate::solve::solve_blueprint(spec)?.vars;
    if let Some(a) = r.automatic.as_ref().and_then(|o| o.assembly.as_ref()) {
        let span = *vars.get("span").context("missing rolling span")?;
        if let Some(mm) = r.width_mm {
            ensure!(
                (span - mm * 0.001).abs() < 1e-6,
                "reviewed span has changed"
            )
        }
        super::contacts::structural(a, glb, &meshes, span, &mut result)?;
    } else if let Some(m) = r.automatic.as_ref().and_then(|o| o.projection.as_ref()) {
        let span = *vars.get("span").context("missing projected span")?;
        if let Some(mm) = r.width_mm {
            ensure!(
                (span - mm * 0.001).abs() < 1e-6,
                "reviewed span has changed"
            )
        }
        super::film::structural(m, glb, &meshes, span, &mut result)?;
    } else if let Some(s) = r.automatic.as_ref().and_then(|o| o.shape.as_ref()) {
        let span = *vars.get("span").context("missing shape span")?;
        if let Some(mm) = r.width_mm {
            ensure!(
                (span - mm * 0.001).abs() < 1e-6,
                "reviewed span has changed"
            );
        }
        let [x0, _, x1, y1] = s.bounds_px;
        let span_px = (x1 - x0).max(1.0);
        let px = span / span_px;
        let cx_px = 0.5 * (x0 + x1);
        let near = meshes.iter().map(|m| m.aabb.max[2]).fold(0., f64::max) + 1.;
        let projected = |x_px: f64, y_px: f64| {
            let x = (x_px - cx_px) * px;
            let y = (y1 - y_px) * px;
            hit(&meshes, V::new(x, y, near), -V::Z, f64::INFINITY)
        };
        if s.tiers.len() == 1 && !s.use_revolved && s.color_split.is_some() {
            let t = &s.tiers[0];
            let cs = s.color_split.as_ref().unwrap();
            let tx = 0.5 * (t.x_lo_px + t.x_hi_px);
            let y_split_px = t.y_lo_px + (1.0 - cs.y_split_frac) * (t.y_hi_px - t.y_lo_px);
            result.check(projected(tx, 0.5 * (t.y_lo_px + y_split_px)), MarkKind::Plate);
            result.check(projected(tx, 0.5 * (y_split_px + t.y_hi_px)), MarkKind::Plate);
        } else {
            for t in &s.tiers {
                let ty = 0.5 * (t.y_lo_px + t.y_hi_px);
                if let Some(runs) = &t.runs_px {
                    for &[rl, rr] in runs {
                        result.check(projected(0.5 * (rl + rr), ty), MarkKind::Plate);
                    }
                } else {
                    let tx = 0.5 * (t.x_lo_px + t.x_hi_px);
                    result.check(projected(tx, ty), MarkKind::Plate);
                }
            }
        }
        for f in &s.features {
            if !f.is_cutout && (s.include_features || f.protrusion_z_frac.is_some()) {
                let fx = 0.5 * (f.x_lo_px + f.x_hi_px);
                let fy = 0.5 * (f.y_lo_px + f.y_hi_px);
                result.check(projected(fx, fy), MarkKind::Plate);
            }
        }
    } else if r.source == Source::Image {
        let q = Projection::new(&r)?;
        let px = vars.get("span").context("missing spatial span")? / q.span;
        ensure!(px > 0. && px.is_finite(), "invalid scale");
        if let Some(mm) = r.width_mm {
            ensure!(
                (px * q.span - mm * 0.001).abs() < 1e-6,
                "reviewed span has changed"
            );
        }
        let near = meshes.iter().map(|m| m.aabb.max[2]).fold(0., f64::max) + 1.;
        let projected = |p: P| hit(&meshes, (q.xy(p) * px).extend(near), -V::Z, f64::INFINITY);
        for s in &q.profile.runs {
            // Both endpoints and the midpoint must still be supported. Probe
            // slightly inside to avoid precision ambiguity on the end cap.
            for t in [0.015, 0.5, 0.985] {
                result.check(projected(s.a.lerp(s.b, t)), MarkKind::Edge);
            }
        }
        for panel in &q.profile.panels {
            result.check(projected(panel.center), MarkKind::Plate);
        }
        let n: usize = meshes.iter().map(|m| m.tris.len()).sum();
        let masks: Vec<_> = r
            .marks
            .iter()
            .filter(|m| matches!(m.kind, MarkKind::KeepOpen | MarkKind::Unknown))
            .collect();
        ensure!(
            n.saturating_mul(masks.iter().map(|m| m.points_px.len()).sum::<usize>()) <= 100_000_000,
            "reduce mask/mesh complexity before verification"
        );
        for m in masks {
            let points: Vec<_> = m.points().into_iter().map(|p| q.xy(p)).collect();
            let radius = (m.kind == MarkKind::KeepOpen).then(|| m.radius());
            let found = meshes.iter().any(|mesh| {
                mesh.tris.iter().any(|idx| {
                    let tri = idx.map(|i| mesh.verts[i].truncate() / px);
                    overlaps(&tri, &points, radius)
                })
            });
            result.check(found, m.kind);
        }
    } else {
        let depth = obs.depth.context("missing depth")?;
        let world = |a: [f64; 3]| V::from(a) * V::new(1., -1., -1.);
        let skin = *vars
            .get("skin")
            .context("missing inferred skin thickness")?;
        ensure!(skin > 0. && skin <= 0.1, "unsupported skin thickness");
        // Traverse the local plane only, never a legitimate return in the room behind it.
        for (patches, kind) in [
            (&depth.patches, MarkKind::Plate),
            (&depth.openings, MarkKind::KeepOpen),
            (&depth.unknown, MarkKind::Unknown),
        ] {
            for p in patches {
                let (u, v) = (world(p.u), world(p.v));
                let n = u.cross(v).normalize();
                let [w, h] = p.size_m;
                let count = if kind == MarkKind::Plate { 3 } else { 11 };
                for i in 0..count {
                    for j in 0..count {
                        let at = |k: usize| (k as f64 + 0.5) / count as f64 - 0.5;
                        let point = world(p.center_m) + u * w * at(i) + v * h * at(j);
                        let reach = 0.002 + skin;
                        let found = hit(&meshes, point + n * reach, -n, 2. * reach);
                        result.check(found, kind);
                    }
                }
            }
        }
    }
    result.passed = result.expected_samples > 0
        && result.missing_samples == 0
        && result.blocked == 0
        && result.filled_unknown == 0;
    Ok(result)
}

/// Independent measurement against additional registered views. Return all
/// denominators so omitting surfaces cannot improve the headline fraction.
pub fn verify_extra(
    report: &Path,
    spec: &BlueprintSpec,
    glb: &Path,
    bundle: &Path,
) -> Result<serde_json::Value> {
    let (obs, r) = load_evidence(report)?;
    if let Some(a) = r.automatic.as_ref().and_then(|o| o.assembly.as_ref()) {
        let vars = crate::solve::solve_blueprint(spec)?.vars;
        return super::contacts::compare(
            a,
            &obs,
            *vars.get("span").context("missing rolling span")?,
            glb,
            bundle,
        );
    }
    if let Some(m) = r.automatic.as_ref().and_then(|o| o.projection.as_ref()) {
        let vars = crate::solve::solve_blueprint(spec)?.vars;
        return super::film::compare(
            m,
            &obs,
            *vars.get("span").context("missing projected span")?,
            glb,
            bundle,
        );
    }
    audit_held_out(report, glb, bundle)
}
pub fn audit_held_out(report: &Path, glb: &Path, bundle: &Path) -> Result<serde_json::Value> {
    let (obs, _) = load_evidence(report)?;
    ensure!(obs.depth.is_some(), "registered input required");
    let meshes = load_glb_meshes(glb, 1.)?;
    bluedraft_spatial::intake::compare_depth(bundle, &obs, crate::digest::sha256_hex, |o, d| {
        let world = V::new(1., -1., -1.);
        meshes
            .iter()
            .filter_map(|m| {
                m.raycast(o * world, d * world, f64::INFINITY)
                    .map(|h| h.0 / d.length())
            })
            .min_by(f64::total_cmp)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mask_and_triangle_containment_and_thin_crossings() {
        let t = [P::ZERO, P::X * 10., P::Y * 10.];
        assert!(overlaps(&t, &[P::ONE, P::ONE * 2.], Some(0.2)));
        assert!(overlaps(
            &t,
            &[P::new(-2., 1.), P::new(12., 1.)],
            Some(0.01)
        ));
        assert!(!overlaps(
            &t,
            &[P::new(10., 2.), P::new(12., 2.)],
            Some(0.5)
        ));
        assert!(overlaps(
            &t,
            &[P::splat(-10.), P::new(30., -10.), P::new(-10., 30.)],
            None
        ));
    }
}
