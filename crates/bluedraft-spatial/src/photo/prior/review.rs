// Developer-only diagnostic. No files are read when constructing reference images,
// and no model output is used as a target. The two ensembles predict thickness.
// Render the same solid with only that axis scaled to isolate this error.
use super::*;
use image::{Rgb, RgbImage};
use serde_json::json;
use std::{fs, path::PathBuf};

const PER_FAMILY: usize = 6;
const POOL: usize = FAMILIES * PER_FAMILY;
const SEED: u64 = 0xB10E_DA47_0200;
const TILE: u32 = 176;
const VERSION: &str = "bluedraft.prior-review.v1";

fn example(i: usize) -> (Sample, Solid, [f32; 3]) {
    assert!(i < POOL);
    let mut rng = Rng::new(SEED + i as u64 * 991);
    // Spend review calls preferentially on disagreement. Keep a random
    // sample in each family as well. Never condition on a validation case.
    let (mut best, mut score) = (None, f32::NEG_INFINITY);
    // Include counterexamples where the optional depth signal misleads.
    let bucket = i % PER_FAMILY;
    for _ in 0..[1, 1, 9, 9, 24, 24][bucket] {
        let s = loop {
            if let Some(s) = sample_with_solid(&mut rng, i / PER_FAMILY) {
                break s;
            }
        };
        let a = super::super::infer_sil_ensemble(&s.0.f_sil);
        let b = super::super::infer_depth_ensemble(&s.0.f_dep);
        let gap = if bucket < 4 {
            (a.0 - b.0).abs() + a.1 + b.1
        } else {
            ((b.0 - s.0.log_depth).exp() - 1.).abs() - ((a.0 - s.0.log_depth).exp() - 1.).abs()
        };
        if gap > score {
            score = gap;
            best = Some(s);
        }
    }
    best.unwrap()
}

// Orthographic surface points project through two different directions. Use
// exactly the same pixels/unit for the reference and both alternatives.
fn sheet(solid: &Solid, [bx, by, bz]: [f32; 3], scales: [f32; 3]) -> RgbImage {
    let mut out = RgbImage::from_pixel(3 * TILE, 2 * TILE, Rgb([244, 245, 248]));
    let max_z = bz * scales.iter().copied().fold(0., f32::max);
    let rad = by.max(max_z).max(bx.hypot(max_z) * 0.93);
    let factor = TILE as f32 * 0.43 / rad;
    let n = 160usize;
    let angles: [f32; 2] = [0.78, PI * 0.5];
    for (row, angle) in angles.iter().enumerate() {
        let (sin, cos) = angle.sin_cos();
        for (col, &scale) in scales.iter().enumerate() {
            let radius = (TILE as f32 * 0.5) as i32;
            for yi in 0..TILE {
                let y = (radius as f32 - yi as f32 - 0.5) / factor;
                if y.abs() > by {
                    continue;
                }
                for xi in 0..TILE {
                    let x = (xi as f32 + 0.5 - radius as f32) / factor;
                    if x.abs() > bx * cos.abs() + bz * scale * sin.abs() {
                        continue;
                    }
                    // Step in unscaled local coordinates so thin parts are not missed.
                    let l = bx.hypot(bz * scale);
                    let count = (n as f32 * (l / bz / scale).clamp(1., 5.)) as usize;
                    let mut colour = None;
                    for j in (0..count).rev() {
                        let z = (2. * (j as f32 + 0.5) / count as f32 - 1.) * l;
                        let ox = x * cos - z * sin;
                        let oz = (x * sin + z * cos) / scale;
                        if ox.abs() <= bx && oz.abs() <= bz && solid.contains(ox, y, oz) {
                            let v = (100. + 52. * (z / l) + 18. * (y / by)) as u8;
                            colour = Some(Rgb([v.saturating_sub(14), v, v.saturating_add(17)]));
                            break;
                        }
                    }
                    if let Some(c) = colour {
                        out.put_pixel(col as u32 * TILE + xi, row as u32 * TILE + yi, c);
                    }
                }
            }
        }
    }
    out
}

#[test]
#[ignore = "dev-only training diagnostic, independent synthetic renders"]
fn prepare_prior_review() {
    let path =
        PathBuf::from(std::env::var_os("BLUEDRAFT_REVIEW_DIR").expect("new BLUEDRAFT_REVIEW_DIR"));
    fs::create_dir(&path).unwrap();
    let rows = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4).map(|worker| {
            let path = &path;
            scope.spawn(move || {
                (worker..POOL).step_by(4).map(|id| {
                    let (s, solid, dims) = example(id);
                    let a = super::super::infer_sil_ensemble(&s.f_sil);
                    let b = super::super::infer_depth_ensemble(&s.f_dep);
                    let scales = [1., (a.0-s.log_depth).exp(), (b.0-s.log_depth).exp()];
                    let atlas = sheet(&solid, dims, scales);
                    for (tag, columns) in [("ab",[0,1,2]),("ba",[0,2,1]),("equal",[0,1,1])] {
                        let image = RgbImage::from_fn(atlas.width(),atlas.height(),|x,y| {
                            *atlas.get_pixel(columns[(x/TILE) as usize]*TILE + x%TILE,y)
                        });
                        image.save(path.join(format!("{id}-{tag}.png"))).unwrap();
                    }
                    json!({"id":id,"family":s.family,"relative_depth":scales,"spread":[a.1,b.1],"random":id%PER_FAMILY<2})
                }).collect::<Vec<_>>()
            })
        }).collect();
        let mut rows = handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect::<Vec<_>>();
        rows.sort_by_key(|r| r["id"].as_u64().unwrap());
        rows
    });
    fs::write(
        path.join("cases.json"),
        serde_json::to_vec_pretty(&json!({"schema":VERSION,"cases":rows})).unwrap(),
    )
    .unwrap();
}

// Training accepts a finite set of synthetic seed IDs only. The model can
// prioritize existing errors; it cannot invent samples, targets, or weights.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Selection {
    schema: String,
    ids: Vec<usize>,
}
pub(super) fn resample(train: &mut Vec<usize>, samples: &[Sample]) -> bool {
    let Some(file) = std::env::var_os("BLUEDRAFT_PRIOR_REVIEW_SELECTION") else {
        return false;
    };
    let x: Selection = serde_json::from_slice(&fs::read(file).unwrap()).unwrap();
    assert_eq!(x.schema, VERSION);
    assert!(!x.ids.is_empty() && x.ids.len() <= 16);
    let mut picked = std::collections::BTreeSet::new();
    let mut seen = std::collections::BTreeSet::new();
    for &id in &x.ids {
        assert!(seen.insert(id));
        let s = example(id).0;
        let mut near: Vec<_> = train
            .iter()
            .copied()
            .filter(|&i| samples[i].family == s.family && !picked.contains(&i))
            .map(|i| {
                // Local shape / difficulty neighbourhood. Both targets come from analytical solids.
                let q = &samples[i];
                let d = (q.log_depth - s.log_depth).powi(2)
                    + (q.roundness - s.roundness).powi(2)
                    + (q.f_sil[0] - s.f_sil[0]).powi(2);
                (d, i)
            })
            .collect();
        near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        picked.extend(near.iter().take(16).map(|v| v.1));
    }
    println!(
        "Replaying {} verified neighbours from {} synthetic seeds",
        picked.len(),
        x.ids.len()
    );
    train.extend(picked);
    true
}
