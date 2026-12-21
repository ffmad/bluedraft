//! Conservative, single-plane fracture preparation. This operation knows
//! nothing about failure strength. It produces geometry and an interface.
mod chain;
pub use chain::precut_chain;

use anyhow::{ensure, Context, Result};
use glam::DVec3;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
struct Input {
    positions: Vec<[f64; 3]>,
    indices: Vec<[usize; 3]>,
    normal: [f64; 3],
    point: [f64; 3],
}
#[derive(Clone, Copy)]
struct Corner {
    id: usize,
    bary: DVec3,
}
#[derive(Default)]
struct Half {
    faces: Vec<[usize; 3]>,
    sources: Vec<Value>,
}
impl Half {
    fn push(&mut self, face: [usize; 3], source: Value) {
        self.faces.push(face);
        self.sources.push(source);
    }
    fn pack(&self, points: &[DVec3], centre: DVec3, volume: f64) -> Value {
        let mut ids = BTreeMap::new();
        let mut pos = vec![];
        let faces: Vec<_> = self
            .faces
            .iter()
            .map(|f| {
                f.map(|i| {
                    *ids.entry(i).or_insert_with(|| {
                        pos.push(points[i].to_array());
                        pos.len() - 1
                    })
                })
            })
            .collect();
        json!({"positions":pos,"indices":faces,"origins":self.sources,"volume_m3":volume,"center_m":centre.to_array()})
    }
}
// Verify consistent winding, edge pairing, one closed convex boundary and
// positive volume. Tetrahedral moments are relative to an interior point.
fn audit(points: &[DVec3], faces: &[[usize; 3]], eps: f64) -> Result<(DVec3, f64)> {
    let active: BTreeSet<_> = faces.iter().flatten().copied().collect();
    ensure!(active.len() >= 4, "empty or planar section");
    let p = active.iter().map(|&i| points[i]).sum::<DVec3>() / active.len() as f64;
    let mut edges = BTreeSet::new();
    let mut vol = 0.;
    let mut moment = DVec3::ZERO;
    for &[i, j, k] in faces {
        for e in [(i, j), (j, k), (k, i)] {
            ensure!(edges.insert(e), "non-manifold edge");
        }
        let [a, b, c] = [i, j, k].map(|h| points[h] - p);
        let n = (b - a).cross(c - a);
        let d = n.dot(a) / 6.;
        ensure!(
            n.length() > eps * eps && d > 0.,
            "degenerate triangle or non-outward winding"
        );
        let u = n.normalize();
        ensure!(
            active.iter().all(|&h| u.dot(points[h] - p - a) <= eps),
            "concave or intersecting surface"
        );
        vol += d;
        moment += d * (a + b + c) * 0.25;
    }
    ensure!(
        edges.iter().all(|&(i, j)| edges.contains(&(j, i)))
            && active.len() + faces.len() == edges.len() / 2 + 2,
        "open or disconnected surface"
    );
    ensure!(vol > eps.powi(3) && vol.is_finite(), "invalid volume");
    Ok((p + moment / vol, vol))
}

/// Inputs are in metres in the same right-handed frame. Vertices may be
/// duplicated at a UV seam. Only positions are welded, never corner data.
pub fn precut(input: &Value) -> Result<Value> {
    let req: Input = serde_json::from_value(input.clone())?;
    ensure!(
        (4..=2048).contains(&req.indices.len()) && req.positions.len() <= 6144,
        "unsupported cut size"
    );
    let normal = DVec3::from_array(req.normal)
        .try_normalize()
        .context("bad plane normal")?;
    let point = DVec3::from_array(req.point);
    let mut points = vec![];
    let mut ids = BTreeMap::new();
    let mut remap = vec![];
    for x in req.positions {
        ensure!(x.iter().all(|v| v.abs() <= 1e5), "invalid point");
        let key = x.map(|v| if v == 0. { 0 } else { v.to_bits() });
        remap.push(*ids.entry(key).or_insert_with(|| {
            points.push(DVec3::from_array(x));
            points.len() - 1
        }));
    }
    let mut faces = vec![];
    for f in req.indices {
        ensure!(f.iter().all(|&i| i < remap.len()), "bad triangle");
        faces.push(f.map(|i| remap[i]));
    }
    ensure!(
        faces
            .iter()
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
            .len()
            == points.len(),
        "unused geometry"
    );
    let scale = points
        .iter()
        .map(|p| p.distance(points[0]))
        .fold(0.0, f64::max);
    let eps = (scale * 1e-9).max(1e-12);
    let (com, v) = audit(&points, &faces, eps)?;
    let distances: Vec<_> = points
        .iter()
        .map(|p| normal.dot(*p - point))
        .map(|x| if x.abs() <= eps { 0. } else { x })
        .collect();
    ensure!(
        distances.iter().any(|x| *x > eps) && distances.iter().any(|x| *x < -eps),
        "plane must cross the interior"
    );
    let mut seam = BTreeSet::new();
    let mut splits = BTreeMap::new();
    let mut halves = [Half::default(), Half::default()];
    for (face_id, f) in faces.iter().enumerate() {
        let mut rings = [Vec::new(), Vec::new()];
        for j in 0..3 {
            let k = (j + 1) % 3;
            let (a, b) = (f[j], f[k]);
            let (sa, sb) = (distances[a], distances[b]);
            let basis = [DVec3::X, DVec3::Y, DVec3::Z];
            let c = Corner {
                id: a,
                bary: basis[j],
            };
            if sa <= 0. {
                rings[0].push(c)
            }
            if sa >= 0. {
                rings[1].push(c)
            }
            if sa == 0. {
                seam.insert(a);
            }
            if sa * sb < 0. {
                let fraction = sa / (sa - sb);
                let ix = *splits.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    points.push(points[a].lerp(points[b], fraction));
                    points.len() - 1
                });
                let cut = Corner {
                    id: ix,
                    bary: basis[j].lerp(basis[k], fraction),
                };
                seam.insert(ix);
                for r in &mut rings {
                    r.push(cut)
                }
            }
        }
        for (h, r) in halves.iter_mut().zip(rings) {
            for j in 2..r.len() {
                let t = [r[0], r[j - 1], r[j]];
                h.push(
                    t.map(|c| c.id),
                    json!({"triangle":face_id,"barycentric":t.map(|c|c.bary.to_array())}),
                );
            }
        }
    }
    ensure!(seam.len() >= 3, "empty intersection");
    let centre = seam.iter().map(|&i| points[i]).sum::<DVec3>() / seam.len() as f64;
    let centre_id = points.len();
    points.push(centre);
    let u = normal.any_orthonormal_vector();
    let v_axis = normal.cross(u);
    let uv = |i: usize| {
        let d = points[i] - centre;
        [d.dot(u), d.dot(v_axis)]
    };
    let angle = |i: usize| {
        let [x, y] = uv(i);
        y.atan2(x)
    };
    let mut order: Vec<_> = seam.into_iter().collect();
    order.sort_by(|&i, &j| angle(i).total_cmp(&angle(j)));
    let mut area = 0.;
    let mut moment = DVec3::ZERO;
    for (j, &a) in order.iter().enumerate() {
        let b = order[(j + 1) % order.len()];
        let da = 0.5 * normal.dot((points[a] - centre).cross(points[b] - centre));
        ensure!(da > eps * eps, "degenerate or ambiguous section");
        area += da;
        moment += da * (centre + points[a] + points[b]) / 3.;
        for (h, f) in halves
            .iter_mut()
            .zip([[centre_id, a, b], [centre_id, b, a]])
        {
            h.push(f, json!({"interface_triangle":j,"uv_m":f.map(uv)}))
        }
    }
    let (c0, v0) = audit(&points, &halves[0].faces, eps)?;
    let (c1, v1) = audit(&points, &halves[1].faces, eps)?;
    let err = (v0 + v1 - v).abs() / v;
    ensure!(
        err <= 1e-8 && ((c0 - com) * v0 + (c1 - com) * v1).length() / v <= eps * 10.,
        "cut failed conservation"
    );
    let key = crate::digest::sha256_hex(&serde_json::to_vec(input)?);
    Ok(
        json!({"schema":"bluedraft.precut.v1","shape_digest":key,"volume_m3":v,"volume_error":err,
        "pieces":[halves[0].pack(&points,c0,v0),halves[1].pack(&points,c1,v1)],
        "interface":{"normal":normal.to_array(),"anchor_m":(moment/area).to_array(),"area_m2":area,"triangles":order.len()}}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cut_tetra_and_refuse_incomplete() {
        let mut x = json!({"positions":[[0,0,0],[1,0,0],[0,1,0],[0,0,1]],"indices":[[0,2,1],[0,1,3],[0,3,2],[1,2,3]],"normal":[1,0,0],"point":[0.5,0,0]});
        let result = precut(&x).unwrap();
        assert!((result["interface"]["area_m2"].as_f64().unwrap() - 0.125).abs() < 1e-10);
        assert!((result["pieces"][1]["volume_m3"].as_f64().unwrap() - 1. / 48.).abs() < 1e-10);
        x["point"] = json!([2, 0, 0]);
        assert!(precut(&x).is_err());
        x["point"] = json!([0.5, 0, 0]);
        x["indices"].as_array_mut().unwrap().pop();
        assert!(precut(&x).is_err());
    }
}
