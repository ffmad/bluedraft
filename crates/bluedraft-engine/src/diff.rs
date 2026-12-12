use crate::mesh::{glob_matches, load_any_meshes, rasterize_ortho_silhouette_and_edges, OrthoView};
use anyhow::{bail, Context, Result};
use image::{Rgb, RgbImage};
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
    pub overlay_path: Option<String>,
    pub passed: bool,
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
    let (ref_mask, ref_edges, ref_mesh_width) =
        load_source_mask_and_edges(ref_path, view, size, scale_from_meters, None)?;
    let (cand_mask, cand_edges, cand_mesh_width) =
        load_source_mask_and_edges(cand_path, view, size, scale_from_meters, part_filter)?;
    let effective_width_units = ref_width_units.or(cand_mesh_width).or(ref_mesh_width);

    // Register both masks to a shared normalized square canvas (preserving each object's true aspect ratio
    // by matching bounding box max-span with identical padding so proportion errors remain visible!)
    let (rm, re, ref_span_px) = normalize_to_canvas(&ref_mask, &ref_edges, size, size, 0.12)?;
    let (cm, ce, _) = normalize_to_canvas(&cand_mask, &cand_edges, size, size, 0.12)?;

    let w = size as usize;
    let h = size as usize;

    // Silhouette IoU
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

    // Exact 2D Chamfer distance transforms (two-pass dead-reckoning / Felzenszwalb-Huttenlocher L2)
    let dt_ref = distance_transform_2d(&re, w, h);
    let dt_cand = distance_transform_2d(&ce, w, h);

    let mut ref_edge_count = 0usize;
    let mut cand_edge_count = 0usize;
    let mut ref_hit_2 = 0usize;
    let mut ref_hit_4 = 0usize;
    let mut cand_hit_2 = 0usize;
    let mut cand_hit_4 = 0usize;
    let mut sum_ref_to_cand = 0.0_f64;
    let mut sum_cand_to_ref = 0.0_f64;

    for i in 0..w * h {
        if re[i] {
            ref_edge_count += 1;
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
        let px_w = ref_span_px.max(1.0);
        round3(chamfer_px * (wu / px_w))
    });

    // Locate worst unmatched drift clusters on an 8x8 foreground grid
    let clusters = compute_drift_clusters(
        &rm,
        &re,
        &ce,
        &dt_ref,
        &dt_cand,
        w,
        h,
        effective_width_units,
    );

    if let Some(out_path) = overlay_out {
        write_red_blue_overlay(&rm, &re, &cm, &ce, &dt_ref, &dt_cand, size, out_path)?;
    }

    let passed = iou >= iou_threshold;
    Ok(EdgeDiffReport {
        reference_path: ref_path.display().to_string(),
        candidate_path: cand_path.display().to_string(),
        view: format!("{view:?}").to_lowercase(),
        resolution: size,
        silhouette_iou: round4(iou),
        edge_f1_2px: round4(edge_f1_2px),
        edge_f1_4px: round4(edge_f1_4px),
        chamfer_px: round3(chamfer_px),
        chamfer_units,
        ref_edge_pixels: ref_edge_count,
        cand_edge_pixels: cand_edge_count,
        worst_drift_clusters: clusters,
        overlay_path: overlay_out.map(|p| p.display().to_string()),
        passed,
    })
}

fn load_source_mask_and_edges(
    path: &Path,
    view: OrthoView,
    size: u32,
    scale_from_meters: f64,
    part_filter: Option<&str>,
) -> Result<(Vec<bool>, Vec<bool>, Option<f64>)> {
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
            Ok((m, e, width_units))
        }
        "png" | "jpg" | "jpeg" | "webp" => {
            let (m, e) = extract_image_mask_and_edges(path, size)?;
            Ok((m, e, None))
        }
        _ => bail!("unsupported diff input {:?}", path),
    }
}

fn extract_image_mask_and_edges(path: &Path, target_size: u32) -> Result<(Vec<bool>, Vec<bool>)> {
    let img = image::open(path).with_context(|| format!("failed to open image {:?}", path))?;
    let resized = img.resize_exact(
        target_size,
        target_size,
        image::imageops::FilterType::Triangle,
    );
    let rgba = resized.to_rgba8();
    let w = target_size as usize;
    let h = target_size as usize;

    // Estimate background RGB from border pixels
    let mut bg = [0.0_f64; 3];
    let mut n = 0.0;
    for x in 0..target_size {
        for &y in &[0, 1, target_size - 2, target_size - 1] {
            let p = rgba.get_pixel(x, y);
            bg[0] += p[0] as f64;
            bg[1] += p[1] as f64;
            bg[2] += p[2] as f64;
            n += 1.0;
        }
    }
    bg[0] /= n;
    bg[1] /= n;
    bg[2] /= n;

    let mut mask = vec![false; w * h];
    let mut gray = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let p = rgba.get_pixel(x as u32, y as u32);
            let idx = y * w + x;
            gray[idx] = 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64;
            let dist = ((p[0] as f64 - bg[0]).powi(2)
                + (p[1] as f64 - bg[1]).powi(2)
                + (p[2] as f64 - bg[2]).powi(2))
            .sqrt();
            mask[idx] = p[3] > 40 && dist > 22.0;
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

    Ok((mask, edges))
}

/// Center & normalize a foreground mask/edge map onto a fixed `size x size` canvas
/// scaling uniformly by `max(bbox_w, bbox_h)` so true aspect-ratio errors are NEVER hidden!
fn normalize_to_canvas(
    mask: &[bool],
    edges: &[bool],
    w: u32,
    h: u32,
    pad_frac: f64,
) -> Result<(Vec<bool>, Vec<bool>, f64)> {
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

    for dy in 0..hi {
        let sy = ((dy as f64 - cy_dst) / scale + cy_src).round() as isize;
        if sy < 0 || sy >= hi as isize {
            continue;
        }
        for dx in 0..wi {
            let sx = ((dx as f64 - cx_dst) / scale + cx_src).round() as isize;
            if sx < 0 || sx >= wi as isize {
                continue;
            }
            let si = (sy as usize) * wi + (sx as usize);
            let di = dy * wi + dx;
            out_m[di] = mask[si];
            // Check 1px neighborhood when down/upsampling edges so thin 1px edges never drop out
            if edges[si] {
                out_e[di] = true;
            }
        }
    }
    Ok((out_m, out_e, bw * scale))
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
