//! Domain-agnostic catalog `ObjectProxy` footprint matcher (`bluedraft spatial match-proxies`).
//!
//! Matches non-planar scanned `ObjectProxy` bounding volumes in a spatial survey against any
//! local BlueDraft blueprint directories (e.g. Companion samples or user workspace libraries)
//! by physical 3D dimensions (up to 90° yaw rotation), height fidelity, and cylindrical vs
//! prismatic form factor — zero hardcoded object categories.

use super::load_evidence;
use crate::schema::{BlueprintSpec, ShapeKind};
use crate::solve::solve_blueprint;
use anyhow::{ensure, Result};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct CatalogEntry {
    pub name: String,
    pub spec_path: String,
    pub size_m: [f64; 3],
    pub cylindrical: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProxyCandidate {
    pub name: String,
    pub spec_path: String,
    pub score: f64,
    pub uniform_scale: f64,
    pub yaw_deg: f64,
    pub catalog_size_m: [f64; 3],
}

#[derive(Debug, Clone, Serialize)]
pub struct ProxyMatchRow {
    pub proxy_id: String,
    pub proxy_center_m: [f64; 3],
    pub proxy_size_m: [f64; 3],
    pub cylindrical_score: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_rgb: Option<[u8; 3]>,
    pub matches: Vec<ProxyCandidate>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MatchProxiesReport {
    pub report_path: String,
    pub catalog_blueprints_indexed: usize,
    pub proxies_evaluated: usize,
    pub results: Vec<ProxyMatchRow>,
}

fn collect_blueprints(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 4 || out.len() >= 256 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
    entries.sort();
    for p in entries {
        if out.len() >= 256 {
            break;
        }
        if p.is_dir() {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if !name.starts_with('.') && name != "node_modules" && name != "target" {
                collect_blueprints(&p, out, depth + 1);
            }
        } else if p
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.ends_with(".bp.toml"))
        {
            out.push(p);
        }
    }
}

fn measure_blueprint(path: &Path) -> Option<CatalogEntry> {
    let raw = fs::read_to_string(path).ok()?;
    let spec: BlueprintSpec = toml::from_str(&raw).ok()?;
    let solved = solve_blueprint(&spec).ok()?;
    let scale_m = solved.units.to_meters();
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut cyl_cnt = 0usize;
    let mut total_cnt = 0usize;

    for p in &solved.parts {
        if p.aabb.min.iter().all(|v| v.is_finite()) && p.aabb.max.iter().all(|v| v.is_finite()) {
            for k in 0..3 {
                lo[k] = lo[k].min(p.aabb.min[k]);
                hi[k] = hi[k].max(p.aabb.max[k]);
            }
            total_cnt += 1;
            if matches!(p.shape, ShapeKind::Cylinder | ShapeKind::Capsule) {
                cyl_cnt += 1;
            }
        }
    }
    if total_cnt == 0 {
        let env = &solved.envelope;
        if env.aabb.min.iter().all(|v| v.is_finite()) && env.aabb.max.iter().all(|v| v.is_finite()) {
            for k in 0..3 {
                lo[k] = lo[k].min(env.aabb.min[k]);
                hi[k] = hi[k].max(env.aabb.max[k]);
            }
            total_cnt = 1;
            if env.shape == "cylinder" {
                cyl_cnt = 1;
            }
        }
    }
    if !lo[0].is_finite() {
        return None;
    }
    let sz = [
        (hi[0] - lo[0]) * scale_m,
        (hi[1] - lo[1]) * scale_m,
        (hi[2] - lo[2]) * scale_m,
    ];
    if !sz.iter().all(|v| v.is_finite() && *v > 0.001) {
        return None;
    }
    let cylindrical = total_cnt > 0 && cyl_cnt * 2 >= total_cnt;
    Some(CatalogEntry {
        name: spec.meta.name.clone(),
        spec_path: path.display().to_string(),
        size_m: sz.map(|v| (v * 10000.0).round() / 10000.0),
        cylindrical,
    })
}

fn score_match(
    proxy_size: [f64; 3],
    proxy_cyl_score: f64,
    entry: &CatalogEntry,
) -> (f64, f64, f64) {
    // Compare both 0° and 90° Y-yaw orientations and pick the stronger dimensional fit.
    let mut best = (0.0f64, 1.0f64, 0.0f64);
    for (yaw_deg, cat_xz) in [
        (0.0, [entry.size_m[0], entry.size_m[2]]),
        (90.0, [entry.size_m[2], entry.size_m[0]]),
    ] {
        let cat = [cat_xz[0], entry.size_m[1], cat_xz[1]];
        let ratios = [
            proxy_size[0] / cat[0].max(1e-4),
            proxy_size[1] / cat[1].max(1e-4),
            proxy_size[2] / cat[2].max(1e-4),
        ];
        // Physical scale closeness (exact real-world size scores highest; gentle decay for scaled fits)
        let log_scale = (ratios[0].ln() + ratios[1].ln() + ratios[2].ln()) / 3.0;
        let uniform_scale = log_scale.exp();
        let abs_scale_err = log_scale.abs();
        let scale_score = (-abs_scale_err * 0.75).exp();

        // Aspect-ratio agreement independent of uniform scale
        let aspect_err = ((ratios[0] / uniform_scale).ln().abs()
            + (ratios[1] / uniform_scale).ln().abs()
            + (ratios[2] / uniform_scale).ln().abs())
            / 3.0;
        let aspect_score = (-aspect_err * 2.2).exp();

        // Cylindrical vs prismatic compatibility
        let cyl_compat = if entry.cylindrical {
            0.35 + 0.65 * proxy_cyl_score
        } else {
            0.35 + 0.65 * (1.0 - proxy_cyl_score)
        };

        let score = (0.45 * aspect_score + 0.35 * scale_score + 0.20 * cyl_compat).clamp(0.0, 1.0);
        if score > best.0 {
            best = (score, uniform_scale, yaw_deg);
        }
    }
    best
}

pub fn match_proxies(
    report_path: &Path,
    catalog_dirs: &[PathBuf],
    top_k: usize,
) -> Result<MatchProxiesReport> {
    let (obs, _) = load_evidence(report_path)?;
    let depth = obs
        .depth
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("match-proxies requires a 3D depth/scan spatial report"))?;
    ensure!(
        !catalog_dirs.is_empty(),
        "provide at least one --catalog directory to match against"
    );

    let mut bp_paths = Vec::new();
    for dir in catalog_dirs {
        if dir.is_file() {
            bp_paths.push(dir.clone());
        } else if dir.is_dir() {
            collect_blueprints(dir, &mut bp_paths, 0);
        }
    }
    bp_paths.sort();
    bp_paths.dedup();

    let catalog: Vec<CatalogEntry> = bp_paths
        .iter()
        .filter_map(|p| measure_blueprint(p))
        .collect();
    let k = top_k.clamp(1, 10);

    let mut results = Vec::with_capacity(depth.objects.len());
    for obj in &depth.objects {
        let size = [
            (obj.max_m[0] - obj.min_m[0]).abs(),
            (obj.max_m[1] - obj.min_m[1]).abs(),
            (obj.max_m[2] - obj.min_m[2]).abs(),
        ];
        // Convert Survey Y-down center back to glTF Y-up meters for placement.
        let center_yup = [
            (0.5 * (obj.min_m[0] + obj.max_m[0]) * 10000.0).round() / 10000.0,
            (-0.5 * (obj.min_m[1] + obj.max_m[1]) * 10000.0).round() / 10000.0,
            (-0.5 * (obj.min_m[2] + obj.max_m[2]) * 10000.0).round() / 10000.0,
        ];
        let mut scored: Vec<ProxyCandidate> = catalog
            .iter()
            .map(|entry| {
                let (score, uniform_scale, yaw_deg) =
                    score_match(size, obj.cylindrical_score, entry);
                ProxyCandidate {
                    name: entry.name.clone(),
                    spec_path: entry.spec_path.clone(),
                    score: (score * 1000.0).round() / 1000.0,
                    uniform_scale: (uniform_scale * 1000.0).round() / 1000.0,
                    yaw_deg,
                    catalog_size_m: entry.size_m,
                }
            })
            .collect();
        scored.sort_by(|a, b| b.score.total_cmp(&a.score));
        scored.truncate(k);
        results.push(ProxyMatchRow {
            proxy_id: obj.id.clone(),
            proxy_center_m: center_yup,
            proxy_size_m: size.map(|v| (v * 10000.0).round() / 10000.0),
            cylindrical_score: obj.cylindrical_score,
            color_rgb: obj.color_rgb,
            matches: scored,
        });
    }

    Ok(MatchProxiesReport {
        report_path: report_path.display().to_string(),
        catalog_blueprints_indexed: catalog.len(),
        proxies_evaluated: results.len(),
        results,
    })
}
