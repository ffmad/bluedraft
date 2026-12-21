use anyhow::{bail, Context, Result};
use image::{codecs::jpeg::JpegEncoder, GenericImageView, Rgb, RgbImage};
use serde::Serialize;
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct SplitOptions {
    pub sheet: PathBuf,
    pub out_dir: PathBuf,
    /// Optional comma-separated view names in row-major order.
    /// When None, auto-selects "front,side,back" for wide strips (w/h >= 1.65)
    /// or "hero,front,side,back" for near-square 2x2 quad sheets.
    pub views: Option<String>,
    /// Grid layout: "auto" | "2x2" | "1x3" | "2x3" | "<R>x<C>".
    pub grid: String,
    pub bg_tol: f32,
    pub pad: f32,
    pub strip_captions: bool,
    /// Optional comma-separated panel names (or "*") from which to extract separate
    /// disconnected foreground sub-elements into `<out>/elements/<panel>_elem<N>.jpg`.
    pub extract_elements: Option<String>,
    /// Optional real-world width anchor (blueprint units, e.g. mm) for the front view.
    pub width_anchor: Option<f64>,
    /// Optional real-world height anchor (blueprint units, e.g. mm) for the front/side view.
    pub height_anchor: Option<f64>,
    /// When true, automatically swap likely-swapped `hero` <-> `front` panels before saving.
    pub auto_order: bool,
    /// Write `<out_dir>/sheet_manifest.json` alongside split images (default: true).
    pub write_manifest: bool,
}

impl Default for SplitOptions {
    fn default() -> Self {
        Self {
            sheet: PathBuf::new(),
            out_dir: PathBuf::new(),
            views: None,
            grid: "auto".into(),
            bg_tol: 18.0,
            pad: 0.10,
            strip_captions: true,
            extract_elements: None,
            width_anchor: None,
            height_anchor: None,
            auto_order: false,
            write_manifest: true,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SubElementReport {
    pub index: usize,
    /// Normalized [x, y, w, h] relative to the panel's cropped foreground bbox (0..1).
    pub rel_bbox: [f64; 4],
    pub px_bbox: [u32; 4],
    pub area_share: f64,
    /// Width and height ratio relative to the largest (primary) element in the same panel.
    pub rel_to_primary_w: f64,
    pub rel_to_primary_h: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub est_width: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub est_height: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mirror_of: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mirror_axis: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mirror_iou: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extracted_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extracted_rel: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MirrorPairReport {
    pub panel: String,
    pub elem_a: usize,
    pub elem_b: usize,
    pub mirror_axis: String,
    pub mirror_iou: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub est_width: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub est_height: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SplitPanelReport {
    pub name: String,
    pub file: String,
    pub path: PathBuf,
    pub row: usize,
    pub col: usize,
    /// Normalized cell rect [x0, y0, w, h] in 0..1 of source sheet (for UI clickable overlays).
    pub cell_norm: [f64; 4],
    pub cell_box: [u32; 4], // [x0, y0, x1, y1]
    pub fg_bbox: [u32; 4],  // [x, y, w, h]
    pub out_size: [u32; 2],
    pub fg_ratio: f64,
    pub symmetry_x: f64,
    pub axis_edge_ratio: f64,
    pub element_count: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub elements: Vec<SubElementReport>,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct EstimatedDims {
    pub width: f64,
    pub height: f64,
    pub depth: f64,
    pub units_per_px: f64,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct OrthoMetrics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub front_w_over_h: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub side_d_over_h: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inferred_d_over_w: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub front_back_height_drift_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub front_side_height_drift_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_dims: Option<EstimatedDims>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SplitSheetReport {
    pub schema: String,
    pub sheet: PathBuf,
    pub sheet_file: String,
    pub source_size: [u32; 2],
    pub grid: [usize; 2], // [rows, cols]
    pub background_rgb: [u8; 3],
    pub split_mode: String,
    pub auto_reordered: bool,
    pub views: Vec<SplitPanelReport>,
    pub ortho_metrics: OrthoMetrics,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub mirror_pairs: Vec<MirrorPairReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifest_path: Option<PathBuf>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

fn median_u8(vals: &mut [u8]) -> u8 {
    if vals.is_empty() {
        return 245;
    }
    vals.sort_unstable();
    vals[vals.len() / 2]
}

fn sample_border_bg(img: &RgbImage) -> [u8; 3] {
    let (w, h) = img.dimensions();
    let mut rs = Vec::with_capacity(((w + h) * 8) as usize);
    let mut gs = Vec::with_capacity(rs.capacity());
    let mut bs = Vec::with_capacity(rs.capacity());
    let band = 4u32.min(w / 4).min(h / 4).max(1);
    for y in 0..h {
        let on_tb = y < band || y >= h - band;
        for x in 0..w {
            if on_tb || x < band || x >= w - band {
                let p = img.get_pixel(x, y).0;
                rs.push(p[0]);
                gs.push(p[1]);
                bs.push(p[2]);
            }
        }
    }
    [median_u8(&mut rs), median_u8(&mut gs), median_u8(&mut bs)]
}

#[inline]
fn is_fg(px: [u8; 3], bg: [u8; 3], tol: f32) -> bool {
    let dr = (px[0] as f32 - bg[0] as f32).abs();
    let dg = (px[1] as f32 - bg[1] as f32).abs();
    let db = (px[2] as f32 - bg[2] as f32).abs();
    let max_d = dr.max(dg).max(db);
    let luma_d = (0.299 * dr + 0.587 * dg + 0.114 * db) * 1.15;
    max_d > tol || luma_d > tol
}

/// Shadow-resistant foreground predicate for pure-light studio sheets:
/// suppresses soft low-chroma floor contact shadows (e.g. RGB 212..245 on #FFFFFF)
/// that otherwise shift side elevation crops off-center or bridge separated kit elements.
#[inline]
fn is_fg_no_shadow(px: [u8; 3], bg: [u8; 3], tol: f32, shadow_luma_floor: u8) -> bool {
    if !is_fg(px, bg, tol) {
        return false;
    }
    let bg_min = bg[0].min(bg[1]).min(bg[2]);
    if bg_min >= 235 {
        let min_c = px[0].min(px[1]).min(px[2]);
        let max_c = px[0].max(px[1]).max(px[2]);
        let chroma = max_c.saturating_sub(min_c);
        if min_c >= shadow_luma_floor && chroma <= 14 {
            return false;
        }
    }
    true
}

fn parse_grid(spec: &str, n_views: usize, w: u32, h: u32) -> Result<(usize, usize)> {
    let s = spec.trim().to_ascii_lowercase();
    if s.is_empty() || s == "auto" {
        let aspect = w as f32 / h.max(1) as f32;
        return Ok(match n_views {
            1 => (1, 1),
            2 => {
                if aspect < 0.72 {
                    (2, 1)
                } else {
                    (1, 2)
                }
            }
            3 => {
                if aspect < 0.65 {
                    (3, 1)
                } else {
                    (1, 3)
                }
            }
            4 => {
                if aspect >= 2.2 {
                    (1, 4)
                } else {
                    (2, 2)
                }
            }
            5 | 6 => {
                if aspect >= 3.0 {
                    (1, n_views)
                } else if aspect < 0.8 {
                    (3, 2)
                } else {
                    (2, 3)
                }
            }
            7..=9 => (3, 3),
            _ => {
                let cols = ((n_views as f32 * aspect).sqrt().round() as usize).clamp(1, n_views);
                let rows = n_views.div_ceil(cols);
                (rows, cols)
            }
        });
    }
    let Some((rs, cs)) = s.split_once('x') else {
        bail!("Invalid --grid '{spec}'. Use 'auto' or '<rows>x<cols>' (e.g. '2x2', '1x3', '2x3').");
    };
    let rows: usize = rs
        .parse()
        .with_context(|| format!("invalid grid rows in '{spec}'"))?;
    let cols: usize = cs
        .parse()
        .with_context(|| format!("invalid grid cols in '{spec}'"))?;
    if rows == 0 || cols == 0 {
        bail!("--grid dimensions must be >= 1");
    }
    if rows * cols < n_views {
        bail!(
            "--grid {rows}x{cols} has {} cells but {} views were requested",
            rows * cols,
            n_views
        );
    }
    Ok((rows, cols))
}

fn split_axis_1d(energy: &[f32], count: usize) -> (Vec<(u32, u32)>, &'static str) {
    let len = energy.len() as u32;
    if count <= 1 || len < 8 {
        return (vec![(0, len.saturating_sub(1))], "single");
    }

    let mut raw_runs: Vec<(u32, u32)> = Vec::new();
    let mut in_run = false;
    let mut start = 0u32;
    for (i, &e) in energy.iter().enumerate() {
        let active = e > 0.015;
        if active && !in_run {
            in_run = true;
            start = i as u32;
        } else if !active && in_run {
            in_run = false;
            raw_runs.push((start, i as u32 - 1));
        }
    }
    if in_run {
        raw_runs.push((start, len - 1));
    }

    let merge_gap = ((len as f32) * 0.012).round() as u32;
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for r in raw_runs {
        if let Some(last) = runs.last_mut() {
            if r.0 <= last.1 + merge_gap {
                last.1 = r.1;
                continue;
            }
        }
        runs.push(r);
    }

    let min_run = ((len as f32) * 0.025).round().max(3.0) as u32;
    let mut major: Vec<(u32, u32)> = runs
        .into_iter()
        .filter(|(a, b)| b.saturating_sub(*a) + 1 >= min_run)
        .collect();

    let step = len as f32 / count as f32;
    let mode = if major.len() == count {
        "blank_gutter"
    } else if major.len() > count {
        while major.len() > count {
            let mut best_i = 0usize;
            let mut best_cost = f32::INFINITY;
            for i in 0..(major.len() - 1) {
                let gap = major[i + 1].0.saturating_sub(major[i].1) as f32;
                let mid = (major[i].1 + major[i + 1].0) as f32 * 0.5;
                let mut boundary_penalty = 0.0f32;
                for k in 1..count {
                    let expected = step * k as f32;
                    let dist = (mid - expected).abs();
                    if dist < step * 0.18 {
                        boundary_penalty = step * 0.45 * (1.0 - dist / (step * 0.18));
                    }
                }
                let cost = gap + boundary_penalty;
                if cost < best_cost {
                    best_cost = cost;
                    best_i = i;
                }
            }
            let right_end = major[best_i + 1].1;
            major[best_i].1 = right_end;
            major.remove(best_i + 1);
        }
        "clustered_gutter"
    } else {
        ""
    };

    if major.len() == count {
        let mut cuts = Vec::with_capacity(count + 1);
        cuts.push(0u32);
        let mut sane = true;
        for i in 1..count {
            let mid = (major[i - 1].1 + major[i].0) / 2;
            let expected = step * i as f32;
            if (mid as f32 - expected).abs() > step * 0.34 {
                sane = false;
                break;
            }
            cuts.push(mid);
        }
        cuts.push(len - 1);
        if sane {
            let intervals = (0..count)
                .map(|i| {
                    let a = cuts[i];
                    let b = if i + 1 == count {
                        cuts[i + 1]
                    } else {
                        cuts[i + 1].saturating_sub(1).max(a)
                    };
                    (a, b)
                })
                .collect();
            return (intervals, mode);
        }
    }

    let mut cuts = Vec::with_capacity(count + 1);
    cuts.push(0u32);
    let search_half = (step * 0.22).round() as i32;
    for i in 1..count {
        let center = (step * i as f32).round() as i32;
        let lo = (center - search_half).max(cuts[i - 1] as i32 + 12) as u32;
        let hi = (center + search_half)
            .min(len as i32 - 12)
            .max(lo as i32) as u32;
        let mut best_p = center.clamp(lo as i32, hi as i32) as u32;
        let mut best_score = f32::INFINITY;
        for p in lo..=hi {
            let p0 = p.saturating_sub(2);
            let p1 = (p + 2).min(len - 1);
            let mut sum = 0.0f32;
            for sp in p0..=p1 {
                sum += energy[sp as usize];
            }
            let avg = sum / (p1 - p0 + 1) as f32;
            let dist_bias = ((p as f32 - center as f32).abs() / step) * 0.004;
            let score = avg + dist_bias;
            if score < best_score {
                best_score = score;
                best_p = p;
            }
        }
        cuts.push(best_p);
    }
    cuts.push(len - 1);

    let intervals = (0..count)
        .map(|i| {
            let a = cuts[i];
            let b = if i + 1 == count {
                cuts[i + 1]
            } else {
                cuts[i + 1].saturating_sub(1).max(a)
            };
            (a, b)
        })
        .collect();
    (intervals, "valley_split")
}

fn find_grid_cells(
    img: &RgbImage,
    bg: [u8; 3],
    rows: usize,
    cols: usize,
    tol: f32,
) -> (Vec<(usize, usize, u32, u32, u32, u32)>, String) {
    let (w, h) = img.dimensions();

    let rx0 = (w as f32 * 0.04) as u32;
    let rx1 = (w as f32 * 0.96).ceil().min(w as f32) as u32;
    let span_x = rx1.saturating_sub(rx0).max(1) as f32;
    let mut row_energy = vec![0.0f32; h as usize];
    if rows > 1 {
        for y in 0..h {
            let mut fg = 0u32;
            for x in rx0..rx1 {
                if is_fg(img.get_pixel(x, y).0, bg, tol) {
                    fg += 1;
                }
            }
            row_energy[y as usize] = fg as f32 / span_x;
        }
    }
    let (row_bands, row_mode) = split_axis_1d(&row_energy, rows);

    let mut cells = Vec::with_capacity(rows * cols);
    let mut col_modes: Vec<&'static str> = Vec::with_capacity(rows);
    for (r_idx, &(ry0, ry1)) in row_bands.iter().enumerate() {
        let rh = ry1.saturating_sub(ry0) + 1;
        let cy0 = ry0 + (rh as f32 * 0.10) as u32;
        let cy1 = (ry0 + (rh as f32 * 0.90).ceil() as u32).min(ry1 + 1);
        let span_y = cy1.saturating_sub(cy0).max(1) as f32;
        let mut col_energy = vec![0.0f32; w as usize];
        if cols > 1 {
            for x in 0..w {
                let mut fg = 0u32;
                for y in cy0..cy1 {
                    if is_fg(img.get_pixel(x, y).0, bg, tol) {
                        fg += 1;
                    }
                }
                col_energy[x as usize] = fg as f32 / span_y;
            }
        }
        let (col_bands, col_mode) = split_axis_1d(&col_energy, cols);
        col_modes.push(col_mode);
        for (c_idx, &(cx0, cx1)) in col_bands.iter().enumerate() {
            cells.push((r_idx, c_idx, cx0, ry0, cx1, ry1));
        }
    }

    let mode_summary = if rows == 1 {
        col_modes[0].to_string()
    } else if col_modes.iter().all(|&m| m == row_mode) {
        row_mode.to_string()
    } else {
        format!("rows:{row_mode}+cols:{}", col_modes[0])
    };
    (cells, mode_summary)
}

fn tight_fg_bbox_in_cell(
    img: &RgbImage,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    bg: [u8; 3],
    tol: f32,
    strip_captions: bool,
) -> (u32, u32, u32, u32, f64) {
    let pw = x1.saturating_sub(x0) + 1;
    let ph = y1.saturating_sub(y0) + 1;
    let inset_x = 2u32.min(pw / 24);
    let inset_y = 2u32.min(ph / 24);
    let sx0 = x0 + inset_x;
    let sx1 = x1.saturating_sub(inset_x);
    let sy0 = y0 + inset_y;
    let sy1 = y1.saturating_sub(inset_y);
    let span_x = sx1.saturating_sub(sx0).max(1) as f32;
    let span_y = sy1.saturating_sub(sy0).max(1);

    let mut row_counts = vec![0u32; (span_y + 1) as usize];
    let mut row_xmin = vec![sx1; (span_y + 1) as usize];
    let mut row_xmax = vec![sx0; (span_y + 1) as usize];
    for y in sy0..=sy1 {
        let idx = (y - sy0) as usize;
        let mut cnt = 0u32;
        for x in sx0..=sx1 {
            if is_fg(img.get_pixel(x, y).0, bg, tol) {
                cnt += 1;
                row_xmin[idx] = row_xmin[idx].min(x);
                row_xmax[idx] = row_xmax[idx].max(x);
            }
        }
        row_counts[idx] = cnt;
    }

    struct YBand {
        y0: u32,
        y1: u32,
        x0: u32,
        x1: u32,
        mass: u64,
    }
    let mut y_bands: Vec<YBand> = Vec::new();
    let mut cur: Option<YBand> = None;
    for y in sy0..=sy1 {
        let idx = (y - sy0) as usize;
        let cnt = row_counts[idx];
        let active = cnt >= 2 && (cnt as f32 / span_x) > 0.004;
        if active {
            if let Some(ref mut b) = cur {
                b.y1 = y;
                b.x0 = b.x0.min(row_xmin[idx]);
                b.x1 = b.x1.max(row_xmax[idx]);
                b.mass += cnt as u64;
            } else {
                cur = Some(YBand {
                    y0: y,
                    y1: y,
                    x0: row_xmin[idx],
                    x1: row_xmax[idx],
                    mass: cnt as u64,
                });
            }
        } else if let Some(b) = cur.take() {
            y_bands.push(b);
        }
    }
    if let Some(b) = cur.take() {
        y_bands.push(b);
    }

    if y_bands.is_empty() {
        return (sx0, sy0, sx1, sy1, 0.0);
    }

    let main_idx = y_bands
        .iter()
        .enumerate()
        .max_by_key(|(_, b)| b.mass)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let main_mass = y_bands[main_idx].mass;
    let main_y0 = y_bands[main_idx].y0;
    let main_y1 = y_bands[main_idx].y1;

    let max_caption_h = ((ph as f32) * 0.075).ceil() as u32;
    let min_caption_gap = ((ph as f32) * 0.020).ceil() as u32;
    let edge_band = ((ph as f32) * 0.14).ceil() as u32;

    let mut keep_y0 = main_y0;
    let mut keep_y1 = main_y1;
    for (i, b) in y_bands.iter().enumerate() {
        if i == main_idx {
            continue;
        }
        let bh = b.y1 - b.y0 + 1;
        let bw = b.x1.saturating_sub(b.x0) + 1;
        let gap = if b.y1 < main_y0 {
            main_y0 - b.y1
        } else if b.y0 > main_y1 {
            b.y0 - main_y1
        } else {
            0
        };
        let near_edge = (b.y0 - sy0) <= edge_band || (sy1 - b.y1) <= edge_band;
        let fill_density = b.mass as f64 / ((bw as u64 * bh as u64).max(1) as f64);
        let looks_like_caption = strip_captions
            && near_edge
            && bh <= max_caption_h
            && gap >= min_caption_gap
            && b.mass * 10 < main_mass
            && fill_density < 0.60;
        if !looks_like_caption {
            keep_y0 = keep_y0.min(b.y0);
            keep_y1 = keep_y1.max(b.y1);
        }
    }

    let mut min_x = sx1;
    let mut max_x = sx0;
    let mut min_y = keep_y1;
    let mut max_y = keep_y0;
    let mut fg_px = 0u64;
    for y in keep_y0..=keep_y1 {
        for x in sx0..=sx1 {
            if is_fg(img.get_pixel(x, y).0, bg, tol) {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
                fg_px += 1;
            }
        }
    }
    if fg_px == 0 {
        return (sx0, sy0, sx1, sy1, 0.0);
    }
    // On pure-light studio sheets, trim outer columns that contain ONLY a low-chroma floor
    // contact shadow in the bottom 16% of the object height (zero pixels in the upper 84%).
    // Preserves bright specular highlights on light/silver products while preventing floor
    // shadow tails from shifting side elevations off-center or inflating depth estimates.
    if bg[0].min(bg[1]).min(bg[2]) >= 235 && max_y > min_y + 12 && max_x > min_x + 8 {
        let upper_cut = min_y + (((max_y - min_y) as f32) * 0.84).round() as u32;
        let is_floor_shadow_col = |x: u32| -> bool {
            for y in min_y..=upper_cut {
                if is_fg(img.get_pixel(x, y).0, bg, tol) {
                    return false;
                }
            }
            for y in (upper_cut + 1)..=max_y {
                let px = img.get_pixel(x, y).0;
                if is_fg(px, bg, tol) {
                    let min_c = px[0].min(px[1]).min(px[2]);
                    let max_c = px[0].max(px[1]).max(px[2]);
                    if min_c < 155 || max_c.saturating_sub(min_c) > 18 {
                        return false;
                    }
                }
            }
            true
        };
        while min_x + 4 < max_x && is_floor_shadow_col(min_x) {
            min_x += 1;
        }
        while max_x > min_x + 4 && is_floor_shadow_col(max_x) {
            max_x -= 1;
        }
        // Recompute fg_px inside the shadow-trimmed horizontal span
        fg_px = 0;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                if is_fg(img.get_pixel(x, y).0, bg, tol) {
                    fg_px += 1;
                }
            }
        }
    }
    let area = ((max_x - min_x + 1) as u64 * (max_y - min_y + 1) as u64).max(1);
    (min_x, min_y, max_x, max_y, fg_px as f64 / area as f64)
}

/// Sample a normalized `grid_n x grid_n` binary silhouette mask inside `[x0..=x1, y0..=y1]`.
fn sample_norm_mask(
    img: &RgbImage,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    bg: [u8; 3],
    tol: f32,
    grid_n: usize,
) -> Vec<bool> {
    let bw = (x1.saturating_sub(x0) + 1) as f32;
    let bh = (y1.saturating_sub(y0) + 1) as f32;
    let mut out = vec![false; grid_n * grid_n];
    for gy in 0..grid_n {
        let py = (y0 as f32 + (gy as f32 + 0.5) * bh / grid_n as f32)
            .floor()
            .clamp(y0 as f32, y1 as f32) as u32;
        for gx in 0..grid_n {
            let px = (x0 as f32 + (gx as f32 + 0.5) * bw / grid_n as f32)
                .floor()
                .clamp(x0 as f32, x1 as f32) as u32;
            out[gy * grid_n + gx] = is_fg(img.get_pixel(px, py).0, bg, tol);
        }
    }
    out
}

fn sample_norm_mask_no_floor_shadow(
    img: &RgbImage,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    bg: [u8; 3],
    tol: f32,
    grid_n: usize,
) -> Vec<bool> {
    let bw = (x1.saturating_sub(x0) + 1) as f32;
    let bh = (y1.saturating_sub(y0) + 1) as f32;
    let floor_y = y0 + (bh * 0.76).round() as u32;
    let light_bg = bg[0].min(bg[1]).min(bg[2]) >= 235;
    let mut out = vec![false; grid_n * grid_n];
    for gy in 0..grid_n {
        let py = (y0 as f32 + (gy as f32 + 0.5) * bh / grid_n as f32)
            .floor()
            .clamp(y0 as f32, y1 as f32) as u32;
        for gx in 0..grid_n {
            let px = (x0 as f32 + (gx as f32 + 0.5) * bw / grid_n as f32)
                .floor()
                .clamp(x0 as f32, x1 as f32) as u32;
            let rgb = img.get_pixel(px, py).0;
            out[gy * grid_n + gx] = if light_bg && py >= floor_y {
                is_fg_no_shadow(rgb, bg, tol.max(36.0), 194)
            } else {
                is_fg(rgb, bg, tol)
            };
        }
    }
    out
}

/// Compute horizontal mirror silhouette IoU between two masks of size `n x n`:
/// `IoU(a, flip_x(b))`.
fn mirror_mask_iou(a: &[bool], b: &[bool], n: usize) -> f64 {
    let mut inter = 0usize;
    let mut uni = 0usize;
    for y in 0..n {
        for x in 0..n {
            let av = a[y * n + x];
            let bv = b[y * n + (n - 1 - x)];
            if av && bv {
                inter += 1;
            }
            if av || bv {
                uni += 1;
            }
        }
    }
    if uni == 0 {
        0.0
    } else {
        inter as f64 / uni as f64
    }
}

/// Compute horizontal reflection symmetry (`0..1`) and axis-aligned silhouette boundary ratio (`0..1`)
/// for lightweight swapped-panel and perspective-leak detection (pure Rust, < 1ms).
fn panel_silhouette_diagnostics(
    img: &RgbImage,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    bg: [u8; 3],
    tol: f32,
) -> (f64, f64) {
    let n = 64usize;
    let mask = sample_norm_mask(img, x0, y0, x1, y1, bg, tol, n);
    let sym = mirror_mask_iou(&mask, &mask, n);

    // Count silhouette edge pixels whose 3x3 Sobel mask gradient is predominantly horizontal or vertical
    let mut edge_total = 0usize;
    let mut axis_aligned = 0usize;
    for y in 1..(n - 1) {
        for x in 1..(n - 1) {
            let at = |xx: usize, yy: usize| if mask[yy * n + xx] { 1.0f32 } else { 0.0f32 };
            let gx = -at(x - 1, y - 1) + at(x + 1, y - 1) - 2.0 * at(x - 1, y)
                + 2.0 * at(x + 1, y)
                - at(x - 1, y + 1)
                + at(x + 1, y + 1);
            let gy = -at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1)
                + at(x - 1, y + 1)
                + 2.0 * at(x, y + 1)
                + at(x + 1, y + 1);
            let mag = gx.hypot(gy);
            if mag > 0.5 {
                edge_total += 1;
                let ax = gx.abs();
                let ay = gy.abs();
                // Within ~15 deg of horizontal or vertical axis
                if ax.min(ay) <= ax.max(ay) * 0.28 {
                    axis_aligned += 1;
                }
            }
        }
    }
    let axis_ratio = if edge_total == 0 {
        0.0
    } else {
        axis_aligned as f64 / edge_total as f64
    };
    (round3(sym), round3(axis_ratio))
}

fn detect_sub_elements_with_pred<F>(
    img: &RgbImage,
    bx0: u32,
    by0: u32,
    bx1: u32,
    by1: u32,
    pred: F,
) -> Vec<(u32, u32, u32, u32, f64)>
where
    F: Fn([u8; 3], u32) -> bool,
{
    let bw = bx1.saturating_sub(bx0) + 1;
    let bh = by1.saturating_sub(by0) + 1;
    let stride = ((bw.max(bh) as f32) / 180.0).ceil().max(1.0) as u32;
    let gw = bw.div_ceil(stride) as usize;
    let gh = bh.div_ceil(stride) as usize;
    if gw < 4 || gh < 4 {
        return vec![(bx0, by0, bx1, by1, 1.0)];
    }

    let mut mask = vec![false; gw * gh];
    let mut total_fg = 0usize;
    for gy in 0..gh {
        let y = (by0 + gy as u32 * stride).min(by1);
        for gx in 0..gw {
            let x = (bx0 + gx as u32 * stride).min(bx1);
            if pred(img.get_pixel(x, y).0, y) {
                mask[gy * gw + gx] = true;
                total_fg += 1;
            }
        }
    }
    if total_fg == 0 {
        return vec![];
    }

    let mut visited = vec![false; gw * gh];
    let mut comps: Vec<(u32, u32, u32, u32, usize)> = Vec::new();
    let mut queue = VecDeque::new();
    for sy in 0..gh {
        for sx in 0..gw {
            let sidx = sy * gw + sx;
            if !mask[sidx] || visited[sidx] {
                continue;
            }
            visited[sidx] = true;
            queue.push_back((sx, sy));
            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            let mut count = 0usize;
            while let Some((cx, cy)) = queue.pop_front() {
                count += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);
                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < gw && (ny as usize) < gh {
                        let nidx = ny as usize * gw + nx as usize;
                        if mask[nidx] && !visited[nidx] {
                            visited[nidx] = true;
                            queue.push_back((nx as usize, ny as usize));
                        }
                    }
                }
            }
            if count * 100 >= total_fg * 2 || count >= 12 {
                let x0 = bx0 + min_x as u32 * stride;
                let y0 = by0 + min_y as u32 * stride;
                let x1 = (bx0 + (max_x as u32 + 1) * stride - 1).min(bx1);
                let y1 = (by0 + (max_y as u32 + 1) * stride - 1).min(by1);
                comps.push((x0, y0, x1, y1, count));
            }
        }
    }

    let kept_mass: usize = comps.iter().map(|c| c.4).sum::<usize>().max(1);
    let mut out: Vec<(u32, u32, u32, u32, f64)> = comps
        .into_iter()
        .filter(|c| (c.4 as f64 / kept_mass as f64) >= 0.015)
        .map(|(x0, y0, x1, y1, cnt)| (x0, y0, x1, y1, cnt as f64 / kept_mass as f64))
        .collect();
    out.sort_by_key(|c| (c.1 / bh.max(4) / 4, c.0));
    out
}

fn detect_sub_elements(
    img: &RgbImage,
    bx0: u32,
    by0: u32,
    bx1: u32,
    by1: u32,
    bg: [u8; 3],
    tol: f32,
) -> Vec<(u32, u32, u32, u32, f64)> {
    let base = detect_sub_elements_with_pred(img, bx0, by0, bx1, by1, |px, _y| is_fg(px, bg, tol));
    if base.len() >= 2 {
        return base;
    }
    // On pure-light studio sheets, retry suppressing soft neutral floor shadows strictly in
    // the lower 24% band so ground contact shadows connecting side-by-side kit items cleanly
    // separate without ever breaking specular top highlights on bright silver products.
    if bg[0].min(bg[1]).min(bg[2]) >= 235 && by1 > by0 + 12 {
        let floor_y = by0 + (((by1 - by0) as f32) * 0.76).round() as u32;
        for luma_floor in [210u8, 194u8, 178u8] {
            let trimmed = detect_sub_elements_with_pred(img, bx0, by0, bx1, by1, |px, y| {
                if y >= floor_y {
                    is_fg_no_shadow(px, bg, tol.max(36.0), luma_floor)
                } else {
                    is_fg(px, bg, tol)
                }
            });
            if trimmed.len() >= 2 {
                return trimmed;
            }
        }
    }
    base
}

fn save_padded_square_crop(
    rgb: &RgbImage,
    bx0: u32,
    by0: u32,
    bx1: u32,
    by1: u32,
    bg: [u8; 3],
    pad: f32,
    out_path: &Path,
) -> Result<[u32; 2]> {
    let cw = bx1.saturating_sub(bx0) + 1;
    let ch = by1.saturating_sub(by0) + 1;
    let max_dim = cw.max(ch);
    let canvas_side = ((max_dim as f32) / (1.0 - 2.0 * pad)).ceil().max(64.0) as u32;

    let mut canvas = RgbImage::from_pixel(canvas_side, canvas_side, Rgb(bg));
    let ox = (canvas_side.saturating_sub(cw)) / 2;
    let oy = (canvas_side.saturating_sub(ch)) / 2;
    for y in 0..ch {
        for x in 0..cw {
            canvas.put_pixel(ox + x, oy + y, *rgb.get_pixel(bx0 + x, by0 + y));
        }
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    if out_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png"))
    {
        canvas
            .save(out_path)
            .with_context(|| format!("saving {}", out_path.display()))?;
    } else {
        let file = File::create(out_path)
            .with_context(|| format!("creating {}", out_path.display()))?;
        let mut enc = JpegEncoder::new_with_quality(BufWriter::new(file), 94);
        enc.encode_image(&canvas)
            .with_context(|| format!("encoding JPEG {}", out_path.display()))?;
    }
    Ok([canvas_side, canvas_side])
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub fn split_turnaround_sheet_with_options(opts: &SplitOptions) -> Result<SplitSheetReport> {
    if !(0.0..0.45).contains(&opts.pad) {
        bail!("--pad must be in [0.0, 0.45)");
    }

    let dyn_img = image::open(&opts.sheet)
        .with_context(|| format!("opening turnaround sheet {}", opts.sheet.display()))?;
    let (w, h) = dyn_img.dimensions();
    if w < 32 || h < 32 {
        bail!("Turnaround sheet too small ({w}x{h})");
    }

    let views_csv = match opts.views.as_deref() {
        Some(v) if !v.trim().is_empty() && !v.trim().eq_ignore_ascii_case("auto") => v.to_string(),
        _ => {
            let aspect = w as f32 / h as f32;
            if aspect >= 1.65 && opts.grid.eq_ignore_ascii_case("auto") {
                "front,side,back".to_string()
            } else {
                "hero,front,side,back".to_string()
            }
        }
    };
    let mut views: Vec<String> = views_csv
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if views.is_empty() {
        bail!("--views must contain at least one view name (e.g. hero,front,side,back or front,side,back)");
    }

    let (rows, cols) = parse_grid(&opts.grid, views.len(), w, h)?;
    let rgb = dyn_img.to_rgb8();
    let global_bg = sample_border_bg(&rgb);
    let (cells, split_mode) = find_grid_cells(&rgb, global_bg, rows, cols, opts.bg_tol);

    // Pre-analyze each cell's tight bbox & silhouette symmetry before writing so `--auto-order`
    // can safely detect/correct swapped `hero` <-> `front` quadrants before writing files.
    struct CellPrep {
        row: usize,
        col: usize,
        cx0: u32,
        cy0: u32,
        cx1: u32,
        cy1: u32,
        bx0: u32,
        by0: u32,
        bx1: u32,
        by1: u32,
        fg_ratio: f64,
        sym_x: f64,
        axis_edge: f64,
    }
    let mut preps: Vec<CellPrep> = Vec::with_capacity(views.len());
    for &(r_idx, c_idx, cx0, cy0, cx1, cy1) in cells.iter().take(views.len()) {
        let (bx0, by0, bx1, by1, fg_ratio) = tight_fg_bbox_in_cell(
            &rgb,
            cx0,
            cy0,
            cx1,
            cy1,
            global_bg,
            opts.bg_tol,
            opts.strip_captions,
        );
        let (sym_x, axis_edge) =
            panel_silhouette_diagnostics(&rgb, bx0, by0, bx1, by1, global_bg, opts.bg_tol);
        preps.push(CellPrep {
            row: r_idx,
            col: c_idx,
            cx0,
            cy0,
            cx1,
            cy1,
            bx0,
            by0,
            bx1,
            by1,
            fg_ratio,
            sym_x,
            axis_edge,
        });
    }

    let mut warnings: Vec<String> = Vec::new();
    let mut auto_reordered = false;

    // Lightweight semantic role sanity check: detect likely `hero` <-> `front` swap
    let find_idx = |names: &[&str], list: &[String]| {
        list.iter().position(|n| {
            let low = n
                .trim_end_matches(".jpg")
                .trim_end_matches(".png")
                .to_ascii_lowercase();
            names.contains(&low.as_str())
        })
    };
    if let (Some(hi), Some(fi)) = (
        find_idx(&["hero", "concept_hero", "3q"], &views),
        find_idx(&["front"], &views),
    ) {
        let h_ortho_score = preps[hi].sym_x * 0.65 + preps[hi].axis_edge * 0.35;
        let f_ortho_score = preps[fi].sym_x * 0.65 + preps[fi].axis_edge * 0.35;
        // Only flag when `front` is strongly asymmetric/angled while `hero` is clearly orthographic & symmetric
        if preps[fi].sym_x < 0.68 && preps[hi].sym_x > 0.84 && (h_ortho_score - f_ortho_score) > 0.16
        {
            if opts.auto_order {
                views.swap(hi, fi);
                auto_reordered = true;
                warnings.push(format!(
                    "Auto-swapped panels '{}' and '{}' based on silhouette symmetry/axis-alignment (sym {:.2} vs {:.2}).",
                    views[fi], views[hi], preps[hi].sym_x, preps[fi].sym_x
                ));
            } else {
                warnings.push(format!(
                    "Likely swapped panels: '{}' looks strongly orthographic (sym={:.2}, axis={:.2}) while '{}' is asymmetric/angled (sym={:.2}, axis={:.2}). Re-run with --auto-order or verify sheet order.",
                    views[hi], preps[hi].sym_x, preps[hi].axis_edge, views[fi], preps[fi].sym_x, preps[fi].axis_edge
                ));
            }
        }
    }

    // Compute physical units-per-px anchor from front/side ortho dimensions if `--width` or `--height` provided
    let front_idx = find_idx(&["front"], &views);
    let side_idx = find_idx(&["side", "right", "left"], &views);
    let back_idx = find_idx(&["back", "rear"], &views);

    let units_per_px: Option<f64> = if let Some(fi) = front_idx {
        let fw = (preps[fi].bx1.saturating_sub(preps[fi].bx0) + 1) as f64;
        let fh = (preps[fi].by1.saturating_sub(preps[fi].by0) + 1) as f64;
        opts.width_anchor
            .map(|wa| wa / fw.max(1.0))
            .or_else(|| opts.height_anchor.map(|ha| ha / fh.max(1.0)))
    } else if let Some(si) = side_idx {
        let sh = (preps[si].by1.saturating_sub(preps[si].by0) + 1) as f64;
        opts.height_anchor.map(|ha| ha / sh.max(1.0))
    } else {
        None
    };

    let extract_filter: Vec<String> = opts
        .extract_elements
        .as_deref()
        .unwrap_or("")
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    fs::create_dir_all(&opts.out_dir)
        .with_context(|| format!("creating output directory {}", opts.out_dir.display()))?;

    let mut reports = Vec::with_capacity(views.len());
    let mut mirror_pairs: Vec<MirrorPairReport> = Vec::new();

    for (view_name, p) in views.iter().zip(preps.iter()) {
        let cw = p.bx1.saturating_sub(p.bx0) + 1;
        let ch = p.by1.saturating_sub(p.by0) + 1;

        let filename = if view_name.ends_with(".jpg")
            || view_name.ends_with(".jpeg")
            || view_name.ends_with(".png")
        {
            view_name.clone()
        } else {
            format!("{view_name}.jpg")
        };
        let out_path = opts.out_dir.join(&filename);
        let out_size = save_padded_square_crop(
            &rgb,
            p.bx0,
            p.by0,
            p.bx1,
            p.by1,
            global_bg,
            opts.pad,
            &out_path,
        )?;

        let stem = view_name
            .trim_end_matches(".jpg")
            .trim_end_matches(".jpeg")
            .trim_end_matches(".png");
        let stem_low = stem.to_ascii_lowercase();
        let should_extract = extract_filter.iter().any(|f| f == "*" || f == &stem_low);

        let raw_elems =
            detect_sub_elements(&rgb, p.bx0, p.by0, p.bx1, p.by1, global_bg, opts.bg_tol);

        // Identify largest (primary) sub-element for scale-locked relative ratios
        let primary_idx = raw_elems
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.4.partial_cmp(&b.4).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let primary_w = raw_elems
            .get(primary_idx)
            .map(|e| (e.2.saturating_sub(e.0) + 1) as f64)
            .unwrap_or(cw as f64)
            .max(1.0);
        let primary_h = raw_elems
            .get(primary_idx)
            .map(|e| (e.3.saturating_sub(e.1) + 1) as f64)
            .unwrap_or(ch as f64)
            .max(1.0);

        // Compute horizontal mirror-pair IoUs among similar-sized sub-elements in this panel
        let mut elem_masks: Vec<Vec<bool>> = Vec::new();
        let mut mirror_links: Vec<Option<(usize, f64)>> = vec![None; raw_elems.len()];
        if raw_elems.len() >= 2 {
            for &(ex0, ey0, ex1, ey1, _) in &raw_elems {
                elem_masks.push(sample_norm_mask_no_floor_shadow(
                    &rgb, ex0, ey0, ex1, ey1, global_bg, opts.bg_tol, 48,
                ));
            }
            for i in 0..raw_elems.len() {
                if mirror_links[i].is_some() {
                    continue;
                }
                let wi = (raw_elems[i].2.saturating_sub(raw_elems[i].0) + 1) as f64;
                let hi = (raw_elems[i].3.saturating_sub(raw_elems[i].1) + 1) as f64;
                let mut best_j: Option<(usize, f64)> = None;
                for j in (i + 1)..raw_elems.len() {
                    if mirror_links[j].is_some() {
                        continue;
                    }
                    let wj = (raw_elems[j].2.saturating_sub(raw_elems[j].0) + 1) as f64;
                    let hj = (raw_elems[j].3.saturating_sub(raw_elems[j].1) + 1) as f64;
                    let w_diff = (wi - wj).abs() / wi.max(wj).max(1.0);
                    let h_diff = (hi - hj).abs() / hi.max(hj).max(1.0);
                    if w_diff <= 0.14 && h_diff <= 0.14 {
                        let miou = mirror_mask_iou(&elem_masks[i], &elem_masks[j], 48);
                        if miou >= 0.78 && best_j.is_none_or(|(_, b)| miou > b) {
                            best_j = Some((j, miou));
                        }
                    }
                }
                if let Some((j, miou)) = best_j {
                    mirror_links[i] = Some((j + 1, miou));
                    mirror_links[j] = Some((i + 1, miou));
                    let avg_w = ((wi + (raw_elems[j].2.saturating_sub(raw_elems[j].0) + 1) as f64)
                        * 0.5)
                        * units_per_px.unwrap_or(0.0);
                    let avg_h = ((hi + (raw_elems[j].3.saturating_sub(raw_elems[j].1) + 1) as f64)
                        * 0.5)
                        * units_per_px.unwrap_or(0.0);
                    mirror_pairs.push(MirrorPairReport {
                        panel: stem.to_string(),
                        elem_a: i + 1,
                        elem_b: j + 1,
                        mirror_axis: "x".into(),
                        mirror_iou: round3(miou),
                        est_width: units_per_px.map(|_| round1(avg_w)),
                        est_height: units_per_px.map(|_| round1(avg_h)),
                    });
                }
            }
        }

        let mut elem_reports = Vec::with_capacity(raw_elems.len());
        for (ei, &(ex0, ey0, ex1, ey1, share)) in raw_elems.iter().enumerate() {
            let ew = ex1.saturating_sub(ex0) + 1;
            let eh = ey1.saturating_sub(ey0) + 1;
            let (extracted_path, extracted_rel) = if should_extract {
                let rel = format!("elements/{stem}_elem{}.jpg", ei + 1);
                let ep = opts.out_dir.join(&rel);
                save_padded_square_crop(&rgb, ex0, ey0, ex1, ey1, global_bg, opts.pad, &ep)?;
                (Some(ep), Some(rel))
            } else {
                (None, None)
            };
            let (mirror_of, mirror_axis, mirror_iou) = match mirror_links[ei] {
                Some((other, iou)) => (Some(other), Some("x".to_string()), Some(round3(iou))),
                None => (None, None, None),
            };
            elem_reports.push(SubElementReport {
                index: ei + 1,
                rel_bbox: [
                    round3((ex0.saturating_sub(p.bx0)) as f64 / cw.max(1) as f64),
                    round3((ey0.saturating_sub(p.by0)) as f64 / ch.max(1) as f64),
                    round3(ew as f64 / cw.max(1) as f64),
                    round3(eh as f64 / ch.max(1) as f64),
                ],
                px_bbox: [ex0, ey0, ew, eh],
                area_share: round3(share),
                rel_to_primary_w: round3(ew as f64 / primary_w),
                rel_to_primary_h: round3(eh as f64 / primary_h),
                est_width: units_per_px.map(|u| round1(ew as f64 * u)),
                est_height: units_per_px.map(|u| round1(eh as f64 * u)),
                mirror_of,
                mirror_axis,
                mirror_iou,
                extracted_path,
                extracted_rel,
            });
        }

        let elem_count = elem_reports.len();
        if elem_count >= 2
            && matches!(
                stem_low.as_str(),
                "front" | "side" | "back" | "left" | "right"
            )
        {
            warnings.push(format!(
                "Ortho panel '{stem}' contains {elem_count} disconnected sub-elements (pass --extract-elements {stem} to crop each piece individually)."
            ));
        }

        reports.push(SplitPanelReport {
            name: view_name.clone(),
            file: filename,
            path: out_path,
            row: p.row,
            col: p.col,
            cell_norm: [
                round3(p.cx0 as f64 / w as f64),
                round3(p.cy0 as f64 / h as f64),
                round3((p.cx1.saturating_sub(p.cx0) + 1) as f64 / w as f64),
                round3((p.cy1.saturating_sub(p.cy0) + 1) as f64 / h as f64),
            ],
            cell_box: [p.cx0, p.cy0, p.cx1, p.cy1],
            fg_bbox: [p.bx0, p.by0, cw, ch],
            out_size,
            fg_ratio: round3(p.fg_ratio),
            symmetry_x: p.sym_x,
            axis_edge_ratio: p.axis_edge,
            element_count: elem_count,
            elements: elem_reports,
        });
    }

    // Compute cross-view orthographic ratios, estimated physical W/H/D, and drift warnings
    let mut ortho = OrthoMetrics::default();
    if let Some(fi) = front_idx {
        let f = &reports[fi];
        let fw = f.fg_bbox[2] as f64;
        let fh = f.fg_bbox[3].max(1) as f64;
        ortho.front_w_over_h = Some(round3(fw / fh));

        if let Some(bi) = back_idx {
            let b = &reports[bi];
            let bh = b.fg_bbox[3].max(1) as f64;
            let drift = ((bh - fh).abs() / fh) * 100.0;
            ortho.front_back_height_drift_pct = Some((drift * 10.0).round() / 10.0);
            if drift > 6.0 {
                warnings.push(format!(
                    "Front vs Back height differs by {:.1}% (front={}px, back={}px) — verify sheet orthographic alignment.",
                    drift, f.fg_bbox[3], b.fg_bbox[3]
                ));
            }
        }
        if let Some(si) = side_idx {
            let s = &reports[si];
            let sw = s.fg_bbox[2] as f64;
            let sh = s.fg_bbox[3].max(1) as f64;
            ortho.side_d_over_h = Some(round3(sw / sh));
            ortho.inferred_d_over_w = Some(round3((sw / sh) / (fw / fh).max(1e-6)));
            let drift = ((sh - fh).abs() / fh) * 100.0;
            ortho.front_side_height_drift_pct = Some((drift * 10.0).round() / 10.0);
            if drift > 6.0 {
                warnings.push(format!(
                    "Front vs Side height differs by {:.1}% (front={}px, side={}px) — verify sheet orthographic alignment.",
                    drift, f.fg_bbox[3], s.fg_bbox[3]
                ));
            }
        }
        if let Some(u) = units_per_px {
            let est_w = round1(fw * u);
            let est_h = round1(fh * u);
            let est_d = if let Some(dw) = ortho.inferred_d_over_w {
                round1(est_w * dw)
            } else {
                round1(est_w * 0.45)
            };
            ortho.estimated_dims = Some(EstimatedDims {
                width: est_w,
                height: est_h,
                depth: est_d,
                units_per_px: round3(u),
            });
        }
    }

    let sheet_file = opts
        .sheet
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("concept_sheet.jpg")
        .to_string();

    let mut report = SplitSheetReport {
        schema: "bluedraft.sheet_manifest.v1".into(),
        sheet: opts.sheet.clone(),
        sheet_file,
        source_size: [w, h],
        grid: [rows, cols],
        background_rgb: global_bg,
        split_mode,
        auto_reordered,
        views: reports,
        ortho_metrics: ortho,
        mirror_pairs,
        manifest_path: None,
        warnings,
    };

    if opts.write_manifest {
        let mpath = opts.out_dir.join("sheet_manifest.json");
        report.manifest_path = Some(mpath.clone());
        let json = serde_json::to_string_pretty(&report)?;
        fs::write(&mpath, json + "\n")
            .with_context(|| format!("writing {}", mpath.display()))?;
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fill_rect(img: &mut RgbImage, x0: u32, y0: u32, x1: u32, y1: u32, col: Rgb<u8>) {
        for y in y0..=y1 {
            for x in x0..=x1 {
                img.put_pixel(x, y, col);
            }
        }
    }

    #[test]
    fn splits_three_panel_sheet_and_strips_caption_bar() {
        let mut img = RgbImage::from_pixel(900, 320, Rgb([242, 244, 246]));
        let boxes = [
            (60u32, 80u32, 220u32, 270u32, Rgb([40, 48, 56])),
            (370u32, 82u32, 460u32, 272u32, Rgb([55, 62, 70])),
            (660u32, 80u32, 820u32, 270u32, Rgb([35, 42, 50])),
        ];
        for (x0, y0, x1, y1, col) in boxes {
            fill_rect(&mut img, x0, y0, x1, y1, col);
            for k in 0..6u32 {
                fill_rect(
                    &mut img,
                    x0 + 20 + k * 14,
                    16,
                    x0 + 25 + k * 14,
                    26,
                    Rgb([85, 88, 92]),
                );
            }
        }
        let dir = std::env::temp_dir().join(format!("bd_refs_split_1x3_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let sheet = dir.join("ortho_sheet.png");
        img.save(&sheet).unwrap();

        let out = dir.join("refs");
        let rep = split_turnaround_sheet_with_options(&SplitOptions {
            sheet,
            out_dir: out.clone(),
            width_anchor: Some(60.0),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(rep.grid, [1, 3]);
        assert_eq!(rep.split_mode, "blank_gutter");
        assert_eq!(rep.views.len(), 3);
        assert!(out.join("front.jpg").is_file());
        assert!(out.join("side.jpg").is_file());
        assert!(out.join("back.jpg").is_file());
        assert!(out.join("sheet_manifest.json").is_file());
        assert!(rep.views[0].fg_bbox[1] >= 78);
        let dims = rep.ortho_metrics.estimated_dims.unwrap();
        assert!((dims.width - 60.0).abs() < 0.2);
        assert!(dims.depth > 30.0 && dims.depth < 38.0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn splits_2x2_quad_sheet_detects_mirror_pair_and_extracts_parts() {
        let mut img = RgbImage::from_pixel(800, 800, Rgb([240, 242, 245]));
        // Top-Left (hero): charging case + left L-shaped earbud + exact X-mirrored right L-shaped earbud
        fill_rect(&mut img, 50, 90, 170, 300, Rgb([42, 48, 58]));
        // Left earbud: stem on left, tip protruding right
        fill_rect(&mut img, 200, 150, 232, 275, Rgb([65, 72, 82]));
        fill_rect(&mut img, 232, 150, 256, 195, Rgb([65, 72, 82]));
        // Right earbud (X-mirror): stem on right, tip protruding left
        fill_rect(&mut img, 304, 150, 336, 275, Rgb([65, 72, 82]));
        fill_rect(&mut img, 280, 150, 304, 195, Rgb([65, 72, 82]));

        // Top-Right (front): 160x240
        fill_rect(&mut img, 520, 80, 679, 319, Rgb([45, 50, 60]));
        // Bottom-Left (side): 80x240
        fill_rect(&mut img, 160, 480, 239, 719, Rgb([52, 58, 66]));
        // Bottom-Right (back): 160x240
        fill_rect(&mut img, 520, 480, 679, 719, Rgb([40, 45, 55]));

        let dir = std::env::temp_dir().join(format!("bd_refs_split_2x2_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let sheet = dir.join("quad_sheet.png");
        img.save(&sheet).unwrap();

        let out = dir.join("refs");
        let rep = split_turnaround_sheet_with_options(&SplitOptions {
            sheet,
            out_dir: out.clone(),
            extract_elements: Some("hero".into()),
            width_anchor: Some(64.0),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(rep.grid, [2, 2]);
        assert_eq!(rep.views.len(), 4);
        assert_eq!(rep.views[0].element_count, 3);
        assert_eq!(rep.mirror_pairs.len(), 1, "expected 1 X-mirrored pair: {:?}", rep.mirror_pairs);
        assert_eq!(rep.mirror_pairs[0].elem_a, 2);
        assert_eq!(rep.mirror_pairs[0].elem_b, 3);
        assert_eq!(rep.mirror_pairs[0].mirror_axis, "x");
        assert!(rep.mirror_pairs[0].mirror_iou >= 0.85);
        assert!(out.join("elements/hero_elem1.jpg").is_file());
        assert!(out.join("elements/hero_elem2.jpg").is_file());
        assert!(out.join("elements/hero_elem3.jpg").is_file());
        assert!(out.join("sheet_manifest.json").is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_and_auto_orders_swapped_hero_and_front_panels() {
        let mut img = RgbImage::from_pixel(800, 800, Rgb([242, 244, 246]));
        // Put a crisp symmetric rectangle in Top-Left ("hero") and a heavily skewed L-shape in Top-Right ("front")
        fill_rect(&mut img, 110, 80, 270, 320, Rgb([40, 45, 55]));
        // Skewed asymmetric polygon in Top-Right
        for y in 90..310u32 {
            let shift = (y - 90) / 3;
            fill_rect(&mut img, 470 + shift, y, 560 + shift / 2, y, Rgb([45, 50, 60]));
        }
        fill_rect(&mut img, 150, 480, 230, 720, Rgb([50, 55, 65]));
        fill_rect(&mut img, 520, 480, 680, 720, Rgb([40, 45, 55]));

        let dir = std::env::temp_dir().join(format!("bd_refs_swap_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let sheet = dir.join("swapped.png");
        img.save(&sheet).unwrap();

        let out = dir.join("refs");
        let rep = split_turnaround_sheet_with_options(&SplitOptions {
            sheet,
            out_dir: out,
            auto_order: true,
            ..Default::default()
        })
        .unwrap();
        assert!(rep.auto_reordered, "expected auto swap: {:?}", rep.warnings);
        assert_eq!(rep.views[0].name, "front");
        assert_eq!(rep.views[1].name, "hero");
        let _ = fs::remove_dir_all(&dir);
    }
}
