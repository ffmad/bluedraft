pub mod residuals;

use crate::mesh::{glob_matches, load_any_meshes, rasterize_ortho_silhouette_and_edges, OrthoView};
use anyhow::{bail, Context, Result};
use bluedraft_spatial::analyze::{mask_structure, Gap, StructuralEvidence};
use image::{GenericImageView, Rgb, RgbImage};
pub use residuals::{
    analyze_residuals, lab_delta_e76, srgb_to_lab, write_worst_crops_sheet, ResidualAnalysis,
    ResidualCrop, ResidualDefectKind,
};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriftCluster {
    pub quadrant: String,
    /// Normalized center `(nx, ny)` in `[-0.5..0.5, 0..1]` where `ny=0` is bottom, `ny=1` is top.
    pub norm_center: [f64; 2],
    /// Optional center in blueprint units when `ref_width_units` is provided.
    pub units_center: Option<[f64; 2]>,
    pub unmatched_ref_edge_px: usize,
    pub unmatched_cand_edge_px: usize,
    pub severity: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeDiffReport {
    pub reference_path: String,
    pub candidate_path: String,
    pub view: String,
    pub resolution: u32,
    pub silhouette_iou: f64,
    pub edge_f1_2px: f64,
    pub edge_f1_4px: f64,
    pub chamfer_px: f64,
    pub chamfer_units: Option<f64>,
    pub ref_edge_pixels: usize,
    pub cand_edge_pixels: usize,
    pub worst_drift_clusters: Vec<DriftCluster>,
    /// Mean CIE Lab ΔE76 across overlapping foreground pixels (when both inputs are RGB images).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_lab_delta_e: Option<f64>,
    /// 95th-percentile CIE Lab ΔE76 across overlapping foreground pixels (when both inputs are RGB images).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p95_lab_delta_e: Option<f64>,
    /// Residual-ranked non-overlapping worst crops sorted descending by severity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub worst_crops: Vec<ResidualCrop>,
    /// Optional path to the zoomed Worst-K residual contact sheet PNG (`>= 480 px` per crop tile).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_crops_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology: Option<TopologyDiff>,
    pub overlay_path: Option<String>,
    pub passed: bool,
}

#[derive(Debug, Clone, Default)]
pub struct EdgeDiffOptions<'a> {
    pub part_filter: Option<&'a str>,
    pub overlay_out: Option<&'a Path>,
    /// Maximum number of non-overlapping worst residual crops to extract (`0` disables crop ranking).
    pub top_k: usize,
    /// Optional output path for the zoomed Worst-K diagnostic contact sheet PNG.
    pub worst_crops_out: Option<&'a Path>,
}

/// Component and local support are measured before resizing the images.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopologyDiff {
    pub reference_components: usize,
    pub candidate_components: Option<usize>,
    pub reference_gaps: usize,
    pub unmatched_gaps: Vec<Gap>,
    pub passed: bool,
}

struct Projection {
    mask: Vec<bool>,
    edges: Vec<bool>,
    rgb: Option<RgbImage>,
    width: Option<f64>,
    structure: Option<StructuralEvidence>,
}

fn compare_structure(
    reference: &StructuralEvidence,
    candidate: Option<&StructuralEvidence>,
) -> TopologyDiff {
    let reference_components = reference.components.unwrap_or(0);
    let candidate_components = candidate.and_then(|s| s.components);
    let mut unmatched = Vec::new();
    let mut available = candidate
        .map(|s| s.gaps.iter().collect::<Vec<_>>())
        .unwrap_or_default();
    let registered = reference.bounds_px.zip(candidate.and_then(|s| s.bounds_px));
    for gap in &reference.gaps {
        let matched = registered.and_then(|(a, b)| {
            available
                .iter()
                .enumerate()
                .filter(|(_, g)| g.kind == gap.kind)
                .map(|(i, g)| (i, endpoint_error(gap, a, g, b)))
                .filter(|(_, error)| *error <= 1.)
                .min_by(|x, y| x.1.total_cmp(&y.1))
        });
        if let Some((i, _)) = matched {
            available.remove(i);
        } else {
            unmatched.push(gap.clone());
        }
    }
    // A candidate too cluttered to inspect cannot certify a known split.
    // Absence of a trusted reference silhouette never fabricates a claim.
    let passed = unmatched.is_empty()
        && candidate_components.map_or(reference_components == 1, |n| n == reference_components);
    TopologyDiff {
        reference_components,
        candidate_components,
        reference_gaps: reference.gaps.len(),
        unmatched_gaps: unmatched,
        passed,
    }
}

/// Register each local endpoint to its foreground bounds. Allow one sampling
/// interval or 2% of span (whichever is larger) and reversed line ordering.
fn endpoint_error(r: &Gap, a: [u32; 4], c: &Gap, b: [u32; 4]) -> f64 {
    let error = |p: [u32; 2], q: [u32; 2]| {
        let axis = |i: usize| {
            let da = (a[i + 2] - a[i]) as f64;
            let db = (b[i + 2] - b[i]) as f64;
            let u = (p[i] as f64 + 0.5 - a[i] as f64) / da;
            let v = (q[i] as f64 + 0.5 - b[i] as f64) / db;
            (u - v).abs() / 0.02_f64.max(1.01 / da.min(db))
        };
        axis(0).max(axis(1))
    };
    error(r.start_px, c.start_px)
        .max(error(r.end_px, c.end_px))
        .min(error(r.start_px, c.end_px).max(error(r.end_px, c.start_px)))
}

/// Inspect the original pixel lattice. Estimating connectivity on the
/// smoothed edge-diff canvas would erase narrow slots at small --size.
fn source_structure(img: &image::DynamicImage) -> Option<StructuralEvidence> {
    let (w, h) = img.dimensions();
    if w < 8 || h < 8 || u64::from(w) * u64::from(h) > 16_777_216 {
        return None;
    }
    let mut border = Vec::with_capacity(2 * (w + h) as usize);
    for x in 0..w {
        border.extend([img.get_pixel(x, 0), img.get_pixel(x, h - 1)]);
    }
    for y in 1..h - 1 {
        border.extend([img.get_pixel(0, y), img.get_pixel(w - 1, y)]);
    }
    let transparent = border.iter().all(|p| p[3] <= 40);
    let mut bg = [0; 3];
    if !transparent {
        for i in 0..3 {
            border.sort_unstable_by_key(|p| p[i]);
            let n = border.len();
            if border[n * 19 / 20][i] - border[n / 20][i] > 24 {
                return None;
            }
            bg[i] = border[n / 2][i];
        }
    }
    let mask: Vec<_> = img
        .pixels()
        .map(|(_, _, p)| p[3] > 40 && (transparent || (0..3).any(|i| p[i].abs_diff(bg[i]) > 28)))
        .collect();
    mask_structure(&mask, w as usize, h as usize)
}

/// Precomputed reference silhouette, edge map, and 2D Chamfer distance transform
/// so iterative fitting (`fit-vars`) avoids re-decoding and re-running the
/// reference distance transform on every candidate evaluation.
pub struct PreparedReference {
    pub reference_path: String,
    pub view: OrthoView,
    pub size: u32,
    pub scale_from_meters: f64,
    pub ref_width_units: Option<f64>,
    rm: Vec<bool>,
    re: Vec<bool>,
    rgb: Option<RgbImage>,
    dt_ref: Vec<f64>,
    ref_span_px: f64,
    ref_edge_count: usize,
    width: Option<f64>,
    structure: Option<StructuralEvidence>,
}

pub fn prepare_reference(
    ref_path: &Path,
    view: OrthoView,
    size: u32,
    ref_width_units: Option<f64>,
    scale_from_meters: f64,
) -> Result<PreparedReference> {
    anyhow::ensure!(
        size >= 4,
        "edge-diff canvas needs two border pixels on each side"
    );
    let reference = load_source_mask_and_edges(ref_path, view, size, scale_from_meters, None)?;
    let (rm, re, rgb, ref_span_px) = normalize_to_canvas(
        &reference.mask,
        &reference.edges,
        reference.rgb.as_ref(),
        size,
        size,
        0.12,
    )?;
    let w = size as usize;
    let h = size as usize;
    let dt_ref = distance_transform_2d(&re, w, h);
    let ref_edge_count = re.iter().filter(|&&b| b).count();
    Ok(PreparedReference {
        reference_path: ref_path.display().to_string(),
        view,
        size,
        scale_from_meters,
        ref_width_units,
        rm,
        re,
        rgb,
        dt_ref,
        ref_span_px,
        ref_edge_count,
        width: reference.width,
        structure: reference.structure,
    })
}

pub fn diff_against_prepared(
    prepared: &PreparedReference,
    cand_path: &Path,
    iou_threshold: f64,
    part_filter: Option<&str>,
    overlay_out: Option<&Path>,
) -> Result<EdgeDiffReport> {
    diff_against_prepared_with_options(
        prepared,
        cand_path,
        iou_threshold,
        &EdgeDiffOptions {
            part_filter,
            overlay_out,
            top_k: 0,
            worst_crops_out: None,
        },
    )
}

pub fn diff_against_prepared_with_options(
    prepared: &PreparedReference,
    cand_path: &Path,
    iou_threshold: f64,
    opts: &EdgeDiffOptions<'_>,
) -> Result<EdgeDiffReport> {
    let size = prepared.size;
    let candidate = load_source_mask_and_edges(
        cand_path,
        prepared.view,
        size,
        prepared.scale_from_meters,
        opts.part_filter,
    )?;
    let effective_width_units = prepared
        .ref_width_units
        .or(candidate.width)
        .or(prepared.width);

    let (cm, ce, cand_rgb, _) = normalize_to_canvas(
        &candidate.mask,
        &candidate.edges,
        candidate.rgb.as_ref(),
        size,
        size,
        0.12,
    )?;

    let w = size as usize;
    let h = size as usize;
    let rm = &prepared.rm;
    let re = &prepared.re;
    let dt_ref = &prepared.dt_ref;

    let mut inter = 0usize;
    let mut union = 0usize;
    for i in 0..w * h {
        if rm[i] && cm[i] {
            inter += 1;
        }
        if rm[i] || cm[i] {
            union += 1;
        }
    }
    let iou = if union > 0 {
        inter as f64 / union as f64
    } else {
        0.0
    };

    let dt_cand = distance_transform_2d(&ce, w, h);

    let ref_edge_count = prepared.ref_edge_count;
    let mut cand_edge_count = 0usize;
    let mut ref_hit_2 = 0usize;
    let mut ref_hit_4 = 0usize;
    let mut cand_hit_2 = 0usize;
    let mut cand_hit_4 = 0usize;
    let mut sum_ref_to_cand = 0.0_f64;
    let mut sum_cand_to_ref = 0.0_f64;

    for i in 0..w * h {
        if re[i] {
            let d = dt_cand[i];
            sum_ref_to_cand += d;
            if d <= 2.5 {
                ref_hit_2 += 1;
            }
            if d <= 4.5 {
                ref_hit_4 += 1;
            }
        }
        if ce[i] {
            cand_edge_count += 1;
            let d = dt_ref[i];
            sum_cand_to_ref += d;
            if d <= 2.5 {
                cand_hit_2 += 1;
            }
            if d <= 4.5 {
                cand_hit_4 += 1;
            }
        }
    }

    let f1 = |rh: usize, ch: usize| -> f64 {
        let rec = if ref_edge_count > 0 {
            rh as f64 / ref_edge_count as f64
        } else {
            0.0
        };
        let prec = if cand_edge_count > 0 {
            ch as f64 / cand_edge_count as f64
        } else {
            0.0
        };
        if rec + prec > 1e-9 {
            2.0 * rec * prec / (rec + prec)
        } else {
            0.0
        }
    };

    let edge_f1_2px = f1(ref_hit_2, cand_hit_2);
    let edge_f1_4px = f1(ref_hit_4, cand_hit_4);
    let chamfer_px = if ref_edge_count > 0 && cand_edge_count > 0 {
        0.5 * (sum_ref_to_cand / ref_edge_count as f64 + sum_cand_to_ref / cand_edge_count as f64)
    } else {
        size as f64
    };

    let chamfer_units = effective_width_units.map(|wu| {
        let px_w = prepared.ref_span_px.max(1.0);
        round3(chamfer_px * (wu / px_w))
    });

    let clusters = compute_drift_clusters(
        rm,
        re,
        &ce,
        dt_ref,
        &dt_cand,
        w,
        h,
        effective_width_units,
    );

    if let Some(out_path) = opts.overlay_out {
        write_red_blue_overlay(rm, re, &cm, &ce, dt_ref, &dt_cand, size, out_path)?;
    }

    let need_residuals =
        opts.top_k > 0 || opts.worst_crops_out.is_some() || (prepared.rgb.is_some() && cand_rgb.is_some());
    let (mean_lab_delta_e, p95_lab_delta_e, worst_crops, worst_crops_path) = if need_residuals {
        let effective_k = if opts.worst_crops_out.is_some() {
            opts.top_k.max(4)
        } else {
            opts.top_k
        };
        let analysis = analyze_residuals(
            rm,
            re,
            &cm,
            &ce,
            dt_ref,
            &dt_cand,
            prepared.rgb.as_ref(),
            cand_rgb.as_ref(),
            w,
            h,
            effective_width_units,
            effective_k,
        );
        if let Some(crops_out) = opts.worst_crops_out {
            write_worst_crops_sheet(
                rm,
                re,
                &cm,
                &ce,
                dt_ref,
                &dt_cand,
                prepared.rgb.as_ref(),
                cand_rgb.as_ref(),
                &analysis,
                size,
                iou,
                crops_out,
            )?;
        }
        (
            analysis.mean_lab_delta_e,
            analysis.p95_lab_delta_e,
            analysis.crops,
            opts.worst_crops_out.map(|p| p.display().to_string()),
        )
    } else {
        (None, None, Vec::new(), None)
    };

    let topology = prepared
        .structure
        .as_ref()
        .map(|r| compare_structure(r, candidate.structure.as_ref()));
    let passed = iou >= iou_threshold && topology.as_ref().is_none_or(|t| t.passed);
    Ok(EdgeDiffReport {
        reference_path: prepared.reference_path.clone(),
        candidate_path: cand_path.display().to_string(),
        view: format!("{:?}", prepared.view).to_lowercase(),
        resolution: size,
        silhouette_iou: round4(iou),
        edge_f1_2px: round4(edge_f1_2px),
        edge_f1_4px: round4(edge_f1_4px),
        chamfer_px: round3(chamfer_px),
        chamfer_units,
        ref_edge_pixels: ref_edge_count,
        cand_edge_pixels: cand_edge_count,
        worst_drift_clusters: clusters,
        mean_lab_delta_e,
        p95_lab_delta_e,
        worst_crops,
        worst_crops_path,
        topology,
        overlay_path: opts.overlay_out.map(|p| p.display().to_string()),
        passed,
    })
}

/// Compare a reference (2D image OR 3D mesh) against a candidate (2D render OR 3D mesh),
/// emitting a WrongNebula-style Red/Blue/Black edge-alignment diff overlay and quantitative metrics.
/// When `part_filter` is set (glob pattern e.g. `"earbud_left*"`), only matching meshes in a 3D candidate are rasterized.
#[allow(clippy::too_many_arguments)]
pub fn run_edge_diff(
    ref_path: &Path,
    cand_path: &Path,
    view: OrthoView,
    size: u32,
    ref_width_units: Option<f64>,
    scale_from_meters: f64,
    iou_threshold: f64,
    part_filter: Option<&str>,
    overlay_out: Option<&Path>,
) -> Result<EdgeDiffReport> {
    run_edge_diff_with_options(
        ref_path,
        cand_path,
        view,
        size,
        ref_width_units,
        scale_from_meters,
        iou_threshold,
        &EdgeDiffOptions {
            part_filter,
            overlay_out,
            top_k: 4,
            worst_crops_out: None,
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_edge_diff_with_options(
    ref_path: &Path,
    cand_path: &Path,
    view: OrthoView,
    size: u32,
    ref_width_units: Option<f64>,
    scale_from_meters: f64,
    iou_threshold: f64,
    opts: &EdgeDiffOptions<'_>,
) -> Result<EdgeDiffReport> {
    let prepared = prepare_reference(ref_path, view, size, ref_width_units, scale_from_meters)?;
    diff_against_prepared_with_options(&prepared, cand_path, iou_threshold, opts)
}

fn load_source_mask_and_edges(
    path: &Path,
    view: OrthoView,
    size: u32,
    scale_from_meters: f64,
    part_filter: Option<&str>,
) -> Result<Projection> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "glb" | "gltf" | "obj" | "pie" => {
            let mut meshes = load_any_meshes(path, scale_from_meters)?;
            if let Some(pat) = part_filter {
                meshes.retain(|m| glob_matches(pat, &m.node_name) || glob_matches(pat, &m.name));
                if meshes.is_empty() {
                    bail!("part filter {:?} matched 0 meshes in {:?}", pat, path);
                }
            }
            let mut u_min = f64::INFINITY;
            let mut u_max = f64::NEG_INFINITY;
            for m in &meshes {
                for &pt in &m.verts {
                    let pr = view.project(pt);
                    u_min = u_min.min(pr.x);
                    u_max = u_max.max(pr.x);
                }
            }
            let width_units = if u_min.is_finite() && u_max > u_min {
                Some(u_max - u_min)
            } else {
                None
            };
            let (m, e, _, _) = rasterize_ortho_silhouette_and_edges(&meshes, view, size, 0.08);
            let structure = mask_structure(&m, size as usize, size as usize);
            Ok(Projection {
                mask: m,
                edges: e,
                rgb: None,
                width: width_units,
                structure,
            })
        }
        "png" | "jpg" | "jpeg" | "webp" => {
            let img =
                image::open(path).with_context(|| format!("failed to open image {:?}", path))?;
            let structure = source_structure(&img);
            let (mask, edges, rgb) = extract_image_mask_edges_and_rgb(&img, size)?;
            Ok(Projection {
                mask,
                edges,
                rgb: Some(rgb),
                width: None,
                structure,
            })
        }
        _ => bail!("unsupported diff input {:?}", path),
    }
}

#[cfg(test)]
fn extract_image_mask_and_edges(
    img: &image::DynamicImage,
    target_size: u32,
) -> Result<(Vec<bool>, Vec<bool>)> {
    let (m, e, _) = extract_image_mask_edges_and_rgb(img, target_size)?;
    Ok((m, e))
}

pub(crate) fn extract_image_mask_edges_and_rgb(
    img: &image::DynamicImage,
    target_size: u32,
) -> Result<(Vec<bool>, Vec<bool>, RgbImage)> {
    // Estimate background color from the original border before aspect-preserving letterbox resize
    // so non-square reference photos (16:9, 4:3, 3:4) never suffer anisotropic squashing.
    let (ow, oh) = img.dimensions();
    let orig_rgba = img.to_rgba8();
    let mut bg = [0.0_f64; 3];
    let mut transparent = true;
    let mut n = 0.0_f64;
    for x in 0..ow {
        for y in [0, 1.min(oh - 1), oh.saturating_sub(2), oh - 1] {
            let p = orig_rgba.get_pixel(x, y);
            transparent &= p[3] <= 40;
            bg[0] += p[0] as f64;
            bg[1] += p[1] as f64;
            bg[2] += p[2] as f64;
            n += 1.0;
        }
    }
    for y in 0..oh {
        for x in [0, 1.min(ow - 1), ow.saturating_sub(2), ow - 1] {
            let p = orig_rgba.get_pixel(x, y);
            transparent &= p[3] <= 40;
            bg[0] += p[0] as f64;
            bg[1] += p[1] as f64;
            bg[2] += p[2] as f64;
            n += 1.0;
        }
    }
    bg[0] /= n.max(1.0);
    bg[1] /= n.max(1.0);
    bg[2] /= n.max(1.0);
    let pad_px = if transparent {
        image::Rgba([0, 0, 0, 0])
    } else {
        image::Rgba([
            bg[0].round().clamp(0.0, 255.0) as u8,
            bg[1].round().clamp(0.0, 255.0) as u8,
            bg[2].round().clamp(0.0, 255.0) as u8,
            255,
        ])
    };

    let resized = img
        .resize(
            target_size,
            target_size,
            image::imageops::FilterType::Triangle,
        )
        .to_rgba8();
    let (rw, rh) = resized.dimensions();
    let mut rgba = image::RgbaImage::from_pixel(target_size, target_size, pad_px);
    let ox = (target_size.saturating_sub(rw)) / 2;
    let oy = (target_size.saturating_sub(rh)) / 2;
    image::imageops::overlay(&mut rgba, &resized, ox as i64, oy as i64);

    let w = target_size as usize;
    let h = target_size as usize;

    let mut mask = vec![false; w * h];
    let mut gray = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let p = rgba.get_pixel(x as u32, y as u32);
            let idx = y * w + x;
            gray[idx] = 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64;
        }
    }

    if transparent {
        for y in 0..h {
            for x in 0..w {
                let p = rgba.get_pixel(x as u32, y as u32);
                mask[y * w + x] = p[3] > 40;
            }
        }
    } else {
        // Gradient-aware border-seeded flood-fill background separation:
        // Estimate per-row backdrop from left/right margins so vertical studio sweeps/cycloramas
        // (e.g. Jolteon, Blender, Three.js) separate as cleanly as flat-white product photos.
        let mut row_bg_l = vec![[bg[0], bg[1], bg[2]]; h];
        let mut row_bg_r = vec![[bg[0], bg[1], bg[2]]; h];
        let margin = (w / 64).clamp(2, 6);
        for y in 0..h {
            let (mut sl, mut sr) = ([0.0_f64; 3], [0.0_f64; 3]);
            for k in 0..margin {
                let pl = rgba.get_pixel(k as u32, y as u32).0;
                let pr = rgba.get_pixel((w - 1 - k) as u32, y as u32).0;
                for c in 0..3 {
                    sl[c] += pl[c] as f64;
                    sr[c] += pr[c] as f64;
                }
            }
            for c in 0..3 {
                row_bg_l[y][c] = sl[c] / margin as f64;
                row_bg_r[y][c] = sr[c] / margin as f64;
            }
        }
        // Check if left/right margins are background-like (consistent with each other on most rows)
        let mut lr_diffs: Vec<f64> = (0..h)
            .map(|y| {
                ((row_bg_l[y][0] - row_bg_r[y][0]).powi(2)
                    + (row_bg_l[y][1] - row_bg_r[y][1]).powi(2)
                    + (row_bg_l[y][2] - row_bg_r[y][2]).powi(2))
                .sqrt()
            })
            .collect();
        lr_diffs.sort_by(f64::total_cmp);
        let lr_med = lr_diffs[lr_diffs.len() / 2];
        let use_row_bg = lr_med <= 24.0;

        let bg_at = |x: usize, y: usize| -> [f64; 3] {
            if !use_row_bg {
                return bg;
            }
            let t = x as f64 / (w - 1).max(1) as f64;
            [
                row_bg_l[y][0] * (1.0 - t) + row_bg_r[y][0] * t,
                row_bg_l[y][1] * (1.0 - t) + row_bg_r[y][1] * t,
                row_bg_l[y][2] * (1.0 - t) + row_bg_r[y][2] * t,
            ]
        };

        let mut border_dists = Vec::with_capacity(2 * (w + h));
        for x in 0..w {
            for &y in &[0usize, h - 1] {
                let p = rgba.get_pixel(x as u32, y as u32).0;
                let b = bg_at(x, y);
                border_dists.push(
                    ((p[0] as f64 - b[0]).powi(2)
                        + (p[1] as f64 - b[1]).powi(2)
                        + (p[2] as f64 - b[2]).powi(2))
                    .sqrt(),
                );
            }
        }
        for y in 0..h {
            for &x in &[0usize, w - 1] {
                let p = rgba.get_pixel(x as u32, y as u32).0;
                let b = bg_at(x, y);
                border_dists.push(
                    ((p[0] as f64 - b[0]).powi(2)
                        + (p[1] as f64 - b[1]).powi(2)
                        + (p[2] as f64 - b[2]).powi(2))
                    .sqrt(),
                );
            }
        }
        border_dists.sort_by(f64::total_cmp);
        let p90 = border_dists[(border_dists.len() * 9) / 10];
        let thresh = (p90 * 1.45 + 14.0).clamp(16.0, 38.0);

        let mut is_bg = vec![false; w * h];
        let mut q = std::collections::VecDeque::new();
        let px_dist = |x: usize, y: usize| -> f64 {
            let p = rgba.get_pixel(x as u32, y as u32).0;
            let b = bg_at(x, y);
            ((p[0] as f64 - b[0]).powi(2)
                + (p[1] as f64 - b[1]).powi(2)
                + (p[2] as f64 - b[2]).powi(2))
            .sqrt()
        };
        let mut try_seed = |x: usize, y: usize| {
            let i = y * w + x;
            if !is_bg[i] && px_dist(x, y) <= thresh {
                is_bg[i] = true;
                q.push_back(i);
            }
        };
        for x in 0..w {
            try_seed(x, 0);
            try_seed(x, h - 1);
        }
        for y in 0..h {
            try_seed(0, y);
            try_seed(w - 1, y);
        }
        while let Some(i) = q.pop_front() {
            let x = i % w;
            let y = i / w;
            let cur = rgba.get_pixel(x as u32, y as u32).0;
            for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let ux = nx as usize;
                let uy = ny as usize;
                let ni = uy * w + ux;
                if is_bg[ni] {
                    continue;
                }
                let d_bg = px_dist(ux, uy);
                if d_bg <= thresh {
                    is_bg[ni] = true;
                    q.push_back(ni);
                } else if d_bg <= thresh * 1.45 {
                    let np = rgba.get_pixel(ux as u32, uy as u32).0;
                    let step = ((np[0] as f64 - cur[0] as f64).powi(2)
                        + (np[1] as f64 - cur[1] as f64).powi(2)
                        + (np[2] as f64 - cur[2] as f64).powi(2))
                    .sqrt();
                    if step <= 5.5 {
                        is_bg[ni] = true;
                        q.push_back(ni);
                    }
                }
            }
        }
        for i in 0..w * h {
            let p = rgba.get_pixel((i % w) as u32, (i / w) as u32);
            mask[i] = p[3] > 40 && !is_bg[i];
        }
    }

    // 3x3 Gaussian blur on gray before Sobel to suppress fine grain noise
    let mut blur = vec![0.0_f64; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let v = gray[(y - 1) * w + (x - 1)]
                + 2.0 * gray[(y - 1) * w + x]
                + gray[(y - 1) * w + (x + 1)]
                + 2.0 * gray[y * w + (x - 1)]
                + 4.0 * gray[y * w + x]
                + 2.0 * gray[y * w + (x + 1)]
                + gray[(y + 1) * w + (x - 1)]
                + 2.0 * gray[(y + 1) * w + x]
                + gray[(y + 1) * w + (x + 1)];
            blur[y * w + x] = v / 16.0;
        }
    }

    // Sobel gradient + non-max suppression + silhouette boundary edges
    let mut mag = vec![0.0_f64; w * h];
    let mut gx_arr = vec![0.0_f64; w * h];
    let mut gy_arr = vec![0.0_f64; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            if !mask[idx] {
                continue;
            }
            let gx = -blur[(y - 1) * w + (x - 1)] + blur[(y - 1) * w + (x + 1)]
                - 2.0 * blur[y * w + (x - 1)]
                + 2.0 * blur[y * w + (x + 1)]
                - blur[(y + 1) * w + (x - 1)]
                + blur[(y + 1) * w + (x + 1)];
            let gy = -blur[(y - 1) * w + (x - 1)]
                - 2.0 * blur[(y - 1) * w + x]
                - blur[(y - 1) * w + (x + 1)]
                + blur[(y + 1) * w + (x - 1)]
                + 2.0 * blur[(y + 1) * w + x]
                + blur[(y + 1) * w + (x + 1)];
            gx_arr[idx] = gx;
            gy_arr[idx] = gy;
            mag[idx] = (gx * gx + gy * gy).sqrt();
        }
    }

    let mut edges = vec![false; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            if !mask[idx] {
                continue;
            }
            // Silhouette boundary is always an edge
            if !mask[(y - 1) * w + x]
                || !mask[(y + 1) * w + x]
                || !mask[y * w + (x - 1)]
                || !mask[y * w + (x + 1)]
            {
                edges[idx] = true;
                continue;
            }
            let m = mag[idx];
            if m > 42.0 {
                // Simple 4-direction NMS
                let angle = gy_arr[idx].atan2(gx_arr[idx]).to_degrees();
                let a = if angle < 0.0 { angle + 180.0 } else { angle };
                let (n1, n2) = if !(22.5..157.5).contains(&a) {
                    (mag[y * w + (x - 1)], mag[y * w + (x + 1)])
                } else if a < 67.5 {
                    (mag[(y - 1) * w + (x - 1)], mag[(y + 1) * w + (x + 1)])
                } else if a < 112.5 {
                    (mag[(y - 1) * w + x], mag[(y + 1) * w + x])
                } else {
                    (mag[(y - 1) * w + (x + 1)], mag[(y + 1) * w + (x - 1)])
                };
                if m >= n1 && m >= n2 {
                    edges[idx] = true;
                }
            }
        }
    }

    let rgb_out = RgbImage::from_fn(target_size, target_size, |x, y| {
        let p = rgba.get_pixel(x, y);
        if p[3] <= 40 {
            Rgb([242, 245, 249])
        } else {
            Rgb([p[0], p[1], p[2]])
        }
    });

    Ok((mask, edges, rgb_out))
}

/// Center & normalize a foreground mask/edge map (and optional RGB image) onto a fixed
/// `size x size` canvas scaling uniformly by `max(bbox_w, bbox_h)` so true aspect-ratio errors are NEVER hidden!
pub(crate) fn normalize_to_canvas(
    mask: &[bool],
    edges: &[bool],
    rgb: Option<&RgbImage>,
    w: u32,
    h: u32,
    pad_frac: f64,
) -> Result<(Vec<bool>, Vec<bool>, Option<RgbImage>, f64)> {
    let wi = w as usize;
    let hi = h as usize;
    let mut x0 = wi;
    let mut x1 = 0usize;
    let mut y0 = hi;
    let mut y1 = 0usize;
    for y in 0..hi {
        for x in 0..wi {
            if mask[y * wi + x] {
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        }
    }
    if x0 >= x1 || y0 >= y1 {
        bail!("empty foreground mask during edge diff normalization");
    }
    let bw = (x1 - x0 + 1) as f64;
    let bh = (y1 - y0 + 1) as f64;
    let span = bw.max(bh);
    let target_span = (wi as f64) * (1.0 - 2.0 * pad_frac);
    let scale = target_span / span;
    let cx_src = 0.5 * (x0 as f64 + x1 as f64);
    let cy_src = 0.5 * (y0 as f64 + y1 as f64);
    let cx_dst = (wi as f64) * 0.5;
    let cy_dst = (hi as f64) * 0.5;

    let mut out_m = vec![false; wi * hi];
    let mut out_e = vec![false; wi * hi];
    let mut out_rgb = rgb.map(|src| {
        let bg = *src.get_pixel(0, 0);
        RgbImage::from_pixel(w, h, bg)
    });

    for dy in 0..hi {
        let sy_f = (dy as f64 - cy_dst) / scale + cy_src;
        let sy = sy_f.round() as isize;
        if sy < 0 || sy >= hi as isize {
            continue;
        }
        for dx in 0..wi {
            let sx_f = (dx as f64 - cx_dst) / scale + cx_src;
            let sx = sx_f.round() as isize;
            if sx < 0 || sx >= wi as isize {
                continue;
            }
            let si = (sy as usize) * wi + (sx as usize);
            let di = dy * wi + dx;
            out_m[di] = mask[si];
            if edges[si] {
                out_e[di] = true;
            }
            if let (Some(src), Some(dst)) = (rgb, out_rgb.as_mut()) {
                let x_lo = (sx_f.floor() as isize).clamp(0, (wi - 1) as isize) as u32;
                let y_lo = (sy_f.floor() as isize).clamp(0, (hi - 1) as isize) as u32;
                let x_hi = (x_lo + 1).min(w - 1);
                let y_hi = (y_lo + 1).min(h - 1);
                let tx = (sx_f - x_lo as f64).clamp(0.0, 1.0);
                let ty = (sy_f - y_lo as f64).clamp(0.0, 1.0);
                let p00 = src.get_pixel(x_lo, y_lo).0;
                let p10 = src.get_pixel(x_hi, y_lo).0;
                let p01 = src.get_pixel(x_lo, y_hi).0;
                let p11 = src.get_pixel(x_hi, y_hi).0;
                let mut ch = [0u8; 3];
                for c in 0..3 {
                    let top = p00[c] as f64 * (1.0 - tx) + p10[c] as f64 * tx;
                    let bot = p01[c] as f64 * (1.0 - tx) + p11[c] as f64 * tx;
                    ch[c] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
                }
                dst.put_pixel(dx as u32, dy as u32, Rgb(ch));
            }
        }
    }
    Ok((out_m, out_e, out_rgb, bw * scale))
}

/// Fast separable Euclidean distance transform (Felzenszwalb & Huttenlocher 2012) — exact L2 in O(W*H)!
fn distance_transform_2d(binary: &[bool], w: usize, h: usize) -> Vec<f64> {
    const INF: f64 = 1e12;
    let mut f = vec![INF; w * h];
    for i in 0..w * h {
        if binary[i] {
            f[i] = 0.0;
        }
    }
    // Pass 1: columns
    let mut tmp = vec![0.0_f64; w * h];
    let mut col_in = vec![0.0_f64; h];
    let mut col_out = vec![0.0_f64; h];
    for x in 0..w {
        for y in 0..h {
            col_in[y] = f[y * w + x];
        }
        dt_1d(&col_in, &mut col_out);
        for y in 0..h {
            tmp[y * w + x] = col_out[y];
        }
    }
    // Pass 2: rows
    let mut out = vec![0.0_f64; w * h];
    let mut row_out = vec![0.0_f64; w];
    for y in 0..h {
        let row_in = &tmp[y * w..(y + 1) * w];
        dt_1d(row_in, &mut row_out);
        for x in 0..w {
            out[y * w + x] = row_out[x].sqrt();
        }
    }
    out
}

fn dt_1d(f: &[f64], out: &mut [f64]) {
    let n = f.len();
    let mut v = vec![0usize; n];
    let mut z = vec![0.0_f64; n + 1];
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let mut s = ((f[q] + (q * q) as f64) - (f[v[k]] + (v[k] * v[k]) as f64))
            / (2.0 * q as f64 - 2.0 * v[k] as f64);
        while s <= z[k] {
            if k == 0 {
                break;
            }
            k -= 1;
            s = ((f[q] + (q * q) as f64) - (f[v[k]] + (v[k] * v[k]) as f64))
                / (2.0 * q as f64 - 2.0 * v[k] as f64);
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }

    let mut k = 0usize;
    for (q, distance) in out.iter_mut().take(n).enumerate() {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let d = q as f64 - v[k] as f64;
        *distance = d * d + f[v[k]];
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_drift_clusters(
    rm: &[bool],
    re: &[bool],
    ce: &[bool],
    dt_ref: &[f64],
    dt_cand: &[f64],
    w: usize,
    h: usize,
    ref_width_units: Option<f64>,
) -> Vec<DriftCluster> {
    let mut x0 = w;
    let mut x1 = 0;
    let mut y0 = h;
    let mut y1 = 0;
    for y in 0..h {
        for x in 0..w {
            if rm[y * w + x] {
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        }
    }
    if x0 >= x1 || y0 >= y1 {
        return Vec::new();
    }
    let bw = (x1 - x0 + 1) as f64;
    let bh = (y1 - y0 + 1) as f64;
    let grid = 4usize;
    let mut clusters = Vec::new();

    for gy in 0..grid {
        for gx in 0..grid {
            let cx0 = x0 + (gx * (x1 - x0 + 1)) / grid;
            let cx1 = x0 + ((gx + 1) * (x1 - x0 + 1)) / grid;
            let cy0 = y0 + (gy * (y1 - y0 + 1)) / grid;
            let cy1 = y0 + ((gy + 1) * (y1 - y0 + 1)) / grid;
            let mut un_ref = 0usize;
            let mut un_cand = 0usize;
            for y in cy0..cy1.min(h) {
                for x in cx0..cx1.min(w) {
                    let i = y * w + x;
                    if re[i] && dt_cand[i] > 4.0 {
                        un_ref += 1;
                    }
                    if ce[i] && dt_ref[i] > 4.0 {
                        un_cand += 1;
                    }
                }
            }
            let total = un_ref + un_cand;
            if total > 15 {
                let nx = ((0.5 * (cx0 + cx1) as f64 - x0 as f64) / bw) - 0.5;
                let ny = 1.0 - ((0.5 * (cy0 + cy1) as f64 - y0 as f64) / bh);
                let v_label = if gy < grid / 2 { "top" } else { "bottom" };
                let h_label = if gx < grid / 2 { "left" } else { "right" };
                let units_center = ref_width_units.map(|wu| {
                    let hu = wu * (bh / bw);
                    [round3(nx * wu), round3(ny * hu)]
                });
                clusters.push(DriftCluster {
                    quadrant: format!("{v_label}-{h_label} ({gx},{gy})"),
                    norm_center: [round3(nx), round3(ny)],
                    units_center,
                    unmatched_ref_edge_px: un_ref,
                    unmatched_cand_edge_px: un_cand,
                    severity: round3(total as f64 / (bw.max(bh) * 0.25)),
                });
            }
        }
    }
    clusters.sort_by(|a, b| {
        b.severity
            .partial_cmp(&a.severity)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    clusters.truncate(5);
    clusters
}

/// Write WrongNebula-style Red/Blue/Black crisp edge-alignment diff overlay PNG.
#[allow(clippy::too_many_arguments)]
fn write_red_blue_overlay(
    rm: &[bool],
    re: &[bool],
    cm: &[bool],
    ce: &[bool],
    dt_ref: &[f64],
    dt_cand: &[f64],
    size: u32,
    out_path: &Path,
) -> Result<()> {
    let w = size as usize;
    let h = size as usize;
    let mut img = RgbImage::from_pixel(size, size, Rgb([255, 255, 255]));

    // Subtle silhouette mismatch tint first
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if rm[i] && !cm[i] {
                img.put_pixel(x as u32, y as u32, Rgb([255, 232, 232])); // faint red (ref only)
            } else if !rm[i] && cm[i] {
                img.put_pixel(x as u32, y as u32, Rgb([228, 240, 255])); // faint blue (cand only)
            }
        }
    }

    // Crisp 1-2px edges: Red = Reference, Blue = Candidate, Near-Black = Matched within 2.5px
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let r_edge = re[i];
            let c_edge = ce[i];
            if (r_edge && dt_cand[i] <= 2.5) || (c_edge && dt_ref[i] <= 2.5) {
                img.put_pixel(x as u32, y as u32, Rgb([18, 20, 26])); // locked match
            } else if r_edge {
                img.put_pixel(x as u32, y as u32, Rgb([230, 32, 42])); // RED = missing ref edge
            } else if c_edge {
                img.put_pixel(x as u32, y as u32, Rgb([0, 122, 235])); // BLUE = extra cand edge
            }
        }
    }

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    img.save(out_path)
        .with_context(|| format!("failed to save edge diff overlay {:?}", out_path))?;
    Ok(())
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

#[cfg(test)]
mod structural_tests {
    use super::*;
    use image::{GrayImage, Luma};

    fn sample(shift: u32, hole: impl Fn(u32, u32) -> bool) -> StructuralEvidence {
        let g = GrayImage::from_fn(96, 64, |x, y| {
            let x = x.saturating_sub(shift);
            Luma([
                if (12..84).contains(&x) && (10..54).contains(&y) && !hole(x, y) {
                    40
                } else {
                    224
                },
            ])
        });
        source_structure(&g.into()).unwrap()
    }

    #[test]
    fn identical_orthos_and_translations_pass_but_closures_fail() {
        let solid = sample(0, |_, _| false);
        assert!(compare_structure(&solid, Some(&solid)).passed);
        for x0 in [21, 33, 47, 65] {
            for width in 1..=4 {
                let cut = |x, _| (x0..x0 + width).contains(&x);
                let before = sample(0, cut);
                let moved = sample(3, cut);
                assert!(compare_structure(&before, Some(&moved)).passed);
                assert!(!compare_structure(&before, Some(&solid)).passed);
                // A single bridging pixel row changes connectivity despite
                // preserving almost all the original interrupted channel.
                let bridge = sample(0, |x, y| cut(x, y) && y != 30);
                assert!(!compare_structure(&before, Some(&bridge)).passed);
            }
        }
        let notch = sample(0, |x, y| (24..28).contains(&x) && y < 19);
        let shifted = sample(0, |x, y| (35..39).contains(&x) && y < 19);
        assert!(compare_structure(&notch, Some(&notch)).passed);
        assert!(!compare_structure(&notch, Some(&solid)).passed);
        assert!(!compare_structure(&notch, Some(&shifted)).passed);
    }

    #[test]
    fn original_samples_survive_lossy_verification_canvas() {
        let photo = |split: bool| {
            image::DynamicImage::ImageLuma8(GrayImage::from_fn(640, 360, |x, y| {
                let inside =
                    (60..580).contains(&x) && (40..320).contains(&y) && (!split || x != 199);
                Luma([if inside { 40 } else { 224 }])
            }))
        };
        let split = photo(true);
        let solid = photo(false);
        // The only differing column disappears on the 32-pixel canvas.
        assert_eq!(
            extract_image_mask_and_edges(&split, 32).unwrap().0,
            extract_image_mask_and_edges(&solid, 32).unwrap().0
        );
        let a = source_structure(&split).unwrap();
        let b = source_structure(&solid).unwrap();
        let diff = compare_structure(&a, Some(&b));
        assert!(!diff.passed);
        assert_eq!(diff.unmatched_gaps[0].bbox_px, [199, 40, 200, 320]);
    }

    #[test]
    fn untidy_border_is_not_a_verified_mask() {
        let im = GrayImage::from_fn(96, 64, |x, y| Luma([((x + y) % 2 * 255) as u8]));
        assert!(source_structure(&im.into()).is_none());
    }

    #[test]
    fn diff_preserves_aspect_ratio_for_non_square_reference_images() {
        // 16:9 image (320x180) containing a true 2:1 rectangle (160x80)
        let wide = image::DynamicImage::ImageRgb8(RgbImage::from_fn(320, 180, |x, y| {
            if (80..240).contains(&x) && (50..130).contains(&y) {
                Rgb([42, 48, 56])
            } else {
                Rgb([245, 245, 245])
            }
        }));
        let (mask, _) = extract_image_mask_and_edges(&wide, 256).unwrap();
        let (mut x0, mut y0, mut x1, mut y1) = (256usize, 256usize, 0usize, 0usize);
        for y in 0..256 {
            for x in 0..256 {
                if mask[y * 256 + x] {
                    x0 = x0.min(x);
                    x1 = x1.max(x + 1);
                    y0 = y0.min(y);
                    y1 = y1.max(y + 1);
                }
            }
        }
        let aspect = (x1 - x0) as f64 / (y1 - y0).max(1) as f64;
        assert!(
            (aspect - 2.0).abs() <= 0.08,
            "expected preserved 2:1 aspect ratio, got {aspect:.3} (bbox [{x0},{y0},{x1},{y1}])"
        );
    }

    #[test]
    fn residual_crop_inspector_ranks_and_classifies_albedo_and_silhouette_defects() {
        let dir = std::env::temp_dir().join(format!(
            "bd-res-crop-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let ref_p = dir.join("ref.png");
        let cand_albedo_p = dir.join("cand_albedo.png");
        let cand_sil_p = dir.join("cand_sil.png");
        let sheet_p = dir.join("worst_crops.png");

        // Reference: uniform slate chassis with a clean centered square silhouette.
        let ref_img = RgbImage::from_fn(256, 256, |x, y| {
            if (48..208).contains(&x) && (48..208).contains(&y) {
                Rgb([96, 102, 112])
            } else {
                Rgb([246, 246, 246])
            }
        });
        ref_img.save(&ref_p).unwrap();

        // Candidate 1: identical silhouette, localized strong warm shadow/albedo error in upper-right quadrant.
        let cand_albedo = RgbImage::from_fn(256, 256, |x, y| {
            if (48..208).contains(&x) && (48..208).contains(&y) {
                if (138..198).contains(&x) && (56..116).contains(&y) {
                    Rgb([188, 126, 72])
                } else {
                    Rgb([96, 102, 112])
                }
            } else {
                Rgb([246, 246, 246])
            }
        });
        cand_albedo.save(&cand_albedo_p).unwrap();

        let rep1 = run_edge_diff_with_options(
            &ref_p,
            &cand_albedo_p,
            OrthoView::Front,
            256,
            Some(100.0),
            1000.0,
            0.85,
            &EdgeDiffOptions {
                part_filter: None,
                overlay_out: None,
                top_k: 3,
                worst_crops_out: Some(&sheet_p),
            },
        )
        .unwrap();
        assert!(rep1.mean_lab_delta_e.unwrap_or(0.0) > 2.0);
        assert!(rep1.p95_lab_delta_e.unwrap_or(0.0) > 20.0);
        assert!(!rep1.worst_crops.is_empty(), "expected worst residual crops");
        let top1 = &rep1.worst_crops[0];
        assert_eq!(top1.kind, ResidualDefectKind::AlbedoOrShadowMismatch);
        assert!(
            top1.norm_center[0] > 0.0 && top1.norm_center[1] > 0.5,
            "expected upper-right crop, got {:?}",
            top1.norm_center
        );
        // Verify contact sheet PNG exists and has >= 480px tiles (3 columns * 480 + 4*16 = 1504 px wide).
        let sheet_im = image::open(&sheet_p).unwrap();
        assert!(sheet_im.width() >= 1440 && sheet_im.height() >= 960);

        // Candidate 2: missing corner chunk in bottom-left silhouette.
        let cand_sil = RgbImage::from_fn(256, 256, |x, y| {
            let in_box = (48..208).contains(&x) && (48..208).contains(&y);
            let cut_bl = (48..108).contains(&x) && (148..208).contains(&y);
            if in_box && !cut_bl {
                Rgb([96, 102, 112])
            } else {
                Rgb([246, 246, 246])
            }
        });
        cand_sil.save(&cand_sil_p).unwrap();
        let rep2 = run_edge_diff(
            &ref_p,
            &cand_sil_p,
            OrthoView::Front,
            256,
            Some(100.0),
            1000.0,
            0.85,
            None,
            None,
        )
        .unwrap();
        assert!(!rep2.worst_crops.is_empty());
        assert_eq!(rep2.worst_crops[0].kind, ResidualDefectKind::SilhouetteMiss);
        assert!(
            rep2.worst_crops[0].norm_center[0] < 0.0 && rep2.worst_crops[0].norm_center[1] < 0.5,
            "expected lower-left silhouette crop, got {:?}",
            rep2.worst_crops[0].norm_center
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gradient_studio_backdrop_extracts_exact_foreground_silhouette() {
        // Vertical studio sweep gradient (155 at top -> 75 at bottom) with a centered dark/silver object.
        let img = image::DynamicImage::ImageRgb8(RgbImage::from_fn(256, 256, |x, y| {
            if (76..180).contains(&x) && (92..164).contains(&y) {
                if y < 118 {
                    Rgb([205, 206, 210])
                } else {
                    Rgb([34, 36, 40])
                }
            } else {
                let g = (155.0 - (y as f64 / 255.0) * 80.0).round() as u8;
                Rgb([g, g, g.saturating_add(4)])
            }
        }));
        let (mask, _, _) = extract_image_mask_edges_and_rgb(&img, 256).unwrap();
        let (mut inter, mut union) = (0usize, 0usize);
        for y in 0..256usize {
            for x in 0..256usize {
                let gt = (76..180).contains(&x) && (92..164).contains(&y);
                let pr = mask[y * 256 + x];
                if gt && pr {
                    inter += 1;
                }
                if gt || pr {
                    union += 1;
                }
            }
        }
        let iou = inter as f64 / union.max(1) as f64;
        assert!(
            iou >= 0.95,
            "expected gradient studio backdrop mask IoU >= 0.95, got {iou:.4}"
        );
    }
}
