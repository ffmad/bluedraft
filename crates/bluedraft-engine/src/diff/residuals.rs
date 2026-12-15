//! Residual-ranked worst-K crop inspector (`bluedraft diff --worst-crops`).
//!
//! Combines foreground silhouette mismatch, Euclidean edge-shift error, and
//! perceptual D65 CIE L*a*b* ΔE76 into a unified 2D residual field, extracts
//! top-K non-overlapping worst regions via 2D integral images + greedy NMS,
//! classifies each crop's dominant failure mode, and renders a zoomed diagnostic
//! contact sheet (`>= 480 px` per cropped tile) with built-in crisp typography.

use anyhow::{Context, Result};
use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualDefectKind {
    SilhouetteMiss,
    EdgeShift,
    AlbedoOrShadowMismatch,
}

impl ResidualDefectKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::SilhouetteMiss => "SILHOUETTE_MISS",
            Self::EdgeShift => "EDGE_SHIFT",
            Self::AlbedoOrShadowMismatch => "ALBEDO_SHADOW",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResidualCrop {
    pub rank: usize,
    pub kind: ResidualDefectKind,
    /// Bounding box `[x0, y0, x1, y1]` on the normalized `resolution x resolution` diff canvas.
    pub bbox_px: [u32; 4],
    /// Normalized center `(nx, ny)` relative to reference foreground bbox (`nx ∈ [-0.5..0.5], ny ∈ [0..1]` bottom-to-top).
    pub norm_center: [f64; 2],
    /// Optional center in blueprint units when `ref_width_units` is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub units_center: Option<[f64; 2]>,
    /// Combined residual severity score (`0..1+`, higher = worse).
    pub severity: f64,
    /// Fraction of pixels in the crop with foreground silhouette mismatch (`rm != cm`).
    pub silhouette_err: f64,
    /// Mean normalized edge-shift error density in the crop (`0..1`).
    pub edge_err: f64,
    /// Mean CIE Lab ΔE76 across overlapping foreground pixels in the crop (`None` when RGB unavailable).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_lab_delta_e: Option<f64>,
    /// 95th-percentile CIE Lab ΔE76 inside the crop (`None` when RGB unavailable).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p95_lab_delta_e: Option<f64>,
    /// Concise factual defect summary.
    pub summary: String,
}

#[derive(Debug, Clone)]
pub struct ResidualAnalysis {
    pub mean_lab_delta_e: Option<f64>,
    pub p95_lab_delta_e: Option<f64>,
    pub crops: Vec<ResidualCrop>,
    /// Per-pixel combined residual energy (`0..1`) for heatmap visualization.
    pub residual_map: Vec<f32>,
}

/// Convert sRGB `[0..255]` to CIE L*a*b* (D65 illuminant).
#[inline]
pub fn srgb_to_lab(rgb: [u8; 3]) -> [f64; 3] {
    let to_lin = |c: u8| -> f64 {
        let v = c as f64 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let r = to_lin(rgb[0]);
    let g = to_lin(rgb[1]);
    let b = to_lin(rgb[2]);

    // sRGB -> CIE XYZ (D65)
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;

    let f = |t: f64| -> f64 {
        if t > 0.008856451679 {
            t.cbrt()
        } else {
            7.787037037 * t + 16.0 / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

#[inline]
pub fn lab_delta_e76(a: [u8; 3], b: [u8; 3]) -> f64 {
    let la = srgb_to_lab(a);
    let lb = srgb_to_lab(b);
    let dl = la[0] - lb[0];
    let da = la[1] - lb[1];
    let db = la[2] - lb[2];
    (dl * dl + da * da + db * db).sqrt()
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

struct IntegralImage {
    w: usize,
    data: Vec<f64>,
}

impl IntegralImage {
    fn from_slice(src: &[f64], w: usize, h: usize) -> Self {
        let stride = w + 1;
        let mut data = vec![0.0_f64; stride * (h + 1)];
        for y in 0..h {
            let mut row_sum = 0.0;
            for x in 0..w {
                row_sum += src[y * w + x];
                data[(y + 1) * stride + (x + 1)] = data[y * stride + (x + 1)] + row_sum;
            }
        }
        Self { w, data }
    }

    #[inline]
    fn sum(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> f64 {
        let s = self.w + 1;
        self.data[y1 * s + x1] - self.data[y0 * s + x1] - self.data[y1 * s + x0]
            + self.data[y0 * s + x0]
    }
}

fn bbox_iou(a: [usize; 4], b: [usize; 4]) -> f64 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    if ix1 <= ix0 || iy1 <= iy0 {
        return 0.0;
    }
    let inter = ((ix1 - ix0) * (iy1 - iy0)) as f64;
    let area_a = ((a[2] - a[0]) * (a[3] - a[1])) as f64;
    let area_b = ((b[2] - b[0]) * (b[3] - b[1])) as f64;
    inter / (area_a + area_b - inter).max(1.0)
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[allow(clippy::too_many_arguments)]
pub fn analyze_residuals(
    rm: &[bool],
    re: &[bool],
    cm: &[bool],
    ce: &[bool],
    dt_ref: &[f64],
    dt_cand: &[f64],
    ref_rgb: Option<&RgbImage>,
    cand_rgb: Option<&RgbImage>,
    w: usize,
    h: usize,
    ref_width_units: Option<f64>,
    top_k: usize,
) -> ResidualAnalysis {
    let n = w * h;
    let has_rgb_pair = ref_rgb.is_some() && cand_rgb.is_some();

    let mut sil_err = vec![0.0_f64; n];
    let mut edge_raw = vec![0.0_f64; n];
    let mut lab_err = vec![0.0_f64; n];
    let mut lab_de = vec![0.0_f64; n];
    let mut fg_union = vec![0.0_f64; n];
    let mut fg_inter = vec![0.0_f64; n];

    let mut all_de = Vec::new();
    let (mut rx0, mut ry0, mut rx1, mut ry1) = (w, h, 0usize, 0usize);

    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if rm[i] {
                rx0 = rx0.min(x);
                ry0 = ry0.min(y);
                rx1 = rx1.max(x + 1);
                ry1 = ry1.max(y + 1);
            }
            if rm[i] || cm[i] {
                fg_union[i] = 1.0;
            }
            if rm[i] != cm[i] {
                sil_err[i] = 1.0;
            }
            let mut e_val = 0.0_f64;
            if re[i] && dt_cand[i] > 2.0 {
                e_val = e_val.max(((dt_cand[i] - 2.0) / 10.0).min(1.0));
            }
            if ce[i] && dt_ref[i] > 2.0 {
                e_val = e_val.max(((dt_ref[i] - 2.0) / 10.0).min(1.0));
            }
            edge_raw[i] = e_val;

            if has_rgb_pair && rm[i] && cm[i] {
                fg_inter[i] = 1.0;
                let pr = ref_rgb.unwrap().get_pixel(x as u32, y as u32).0;
                let pc = cand_rgb.unwrap().get_pixel(x as u32, y as u32).0;
                let de = lab_delta_e76(pr, pc);
                lab_de[i] = de;
                all_de.push(de);
                // Ignore subtle sensor jitter (< 4 ΔE), normalize strong perceptual mismatch (~32 ΔE -> 1.0).
                lab_err[i] = ((de - 4.0) / 28.0).clamp(0.0, 1.0);
            }
        }
    }

    // Dilate 1px edge residuals with a 3x3 max filter so thin shifted contours register clearly in patch scoring.
    let mut edge_err = vec![0.0_f64; n];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut mx = 0.0_f64;
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    mx = mx.max(edge_raw[ny * w + nx]);
                }
            }
            edge_err[y * w + x] = mx;
        }
    }

    let (w_sil, w_edge, w_lab) = if has_rgb_pair {
        (0.45, 0.35, 0.45)
    } else {
        (0.55, 0.45, 0.0)
    };

    let mut combined = vec![0.0_f64; n];
    let mut residual_map = vec![0.0_f32; n];
    for i in 0..n {
        let v = (w_sil * sil_err[i] + w_edge * edge_err[i] + w_lab * lab_err[i]).min(1.0);
        combined[i] = v;
        residual_map[i] = v as f32;
    }

    let (mean_lab_delta_e, p95_lab_delta_e) = if !all_de.is_empty() {
        let mean = all_de.iter().sum::<f64>() / all_de.len() as f64;
        all_de.sort_by(f64::total_cmp);
        let p95 = percentile_sorted(&all_de, 0.95);
        (Some(round3(mean)), Some(round3(p95)))
    } else {
        (None, None)
    };

    if top_k == 0 || rx0 >= rx1 || ry0 >= ry1 {
        return ResidualAnalysis {
            mean_lab_delta_e,
            p95_lab_delta_e,
            crops: Vec::new(),
            residual_map,
        };
    }

    let bw = (rx1 - rx0) as f64;
    let bh = (ry1 - ry0) as f64;
    let span = bw.max(bh);
    let win = ((span * 0.28).round() as usize).clamp(48.min(w.min(h)), (w.min(h) / 2).max(48.min(w.min(h))));
    let stride = (win / 8).max(4);

    let ii_comb = IntegralImage::from_slice(&combined, w, h);
    let ii_sil = IntegralImage::from_slice(&sil_err, w, h);
    let ii_edge = IntegralImage::from_slice(&edge_err, w, h);
    let ii_lab = IntegralImage::from_slice(&lab_err, w, h);
    let ii_union = IntegralImage::from_slice(&fg_union, w, h);
    let ii_inter = IntegralImage::from_slice(&fg_inter, w, h);

    let win_area = (win * win) as f64;
    let min_fg_px = (win_area * 0.12).max(16.0);

    // Search bounds tightly around the union foreground so we cover silhouette protrusions too.
    let mut ux0 = rx0;
    let mut uy0 = ry0;
    let mut ux1 = rx1;
    let mut uy1 = ry1;
    for y in 0..h {
        for x in 0..w {
            if cm[y * w + x] {
                ux0 = ux0.min(x);
                uy0 = uy0.min(y);
                ux1 = ux1.max(x + 1);
                uy1 = uy1.max(y + 1);
            }
        }
    }
    let sx0 = ux0.saturating_sub(win / 4);
    let sy0 = uy0.saturating_sub(win / 4);
    let sx1 = (ux1 + win / 4).min(w);
    let sy1 = (uy1 + win / 4).min(h);

    let mut cands: Vec<(f64, [usize; 4])> = Vec::new();
    let max_y = sy1.saturating_sub(win);
    let max_x = sx1.saturating_sub(win);
    let mut y = sy0;
    while y <= max_y {
        let mut x = sx0;
        while x <= max_x {
            let fg_px = ii_union.sum(x, y, x + win, y + win);
            if fg_px >= min_fg_px {
                let raw_sum = ii_comb.sum(x, y, x + win, y + win);
                // Normalize by active foreground support (with a gentle floor) so small edge defects
                // on narrow appendages stay detectable without empty-corner spikes.
                let denom = fg_px.max(win_area * 0.30);
                let sev = raw_sum / denom;
                if sev >= 0.015 {
                    cands.push((sev, [x, y, x + win, y + win]));
                }
            }
            if x == max_x {
                break;
            }
            x = (x + stride).min(max_x);
        }
        if y == max_y {
            break;
        }
        y = (y + stride).min(max_y);
    }

    cands.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut selected: Vec<(f64, [usize; 4])> = Vec::new();
    for (sev, bx) in cands {
        if selected.iter().any(|(_, prev)| bbox_iou(*prev, bx) > 0.15) {
            continue;
        }
        selected.push((sev, bx));
        if selected.len() >= top_k {
            break;
        }
    }

    let mut crops = Vec::with_capacity(selected.len());
    for (idx, (sev, [x0, y0, x1, y1])) in selected.into_iter().enumerate() {
        let fg_px = ii_union.sum(x0, y0, x1, y1).max(1.0);
        let inter_px = ii_inter.sum(x0, y0, x1, y1);
        let sil_sum = ii_sil.sum(x0, y0, x1, y1);
        let edge_sum = ii_edge.sum(x0, y0, x1, y1);
        let lab_sum = ii_lab.sum(x0, y0, x1, y1);

        let sil_frac = (sil_sum / fg_px).clamp(0.0, 1.0);
        let edge_frac = (edge_sum / fg_px).clamp(0.0, 1.0);

        let (crop_mean_de, crop_p95_de) = if has_rgb_pair && inter_px >= 8.0 {
            let mut vals = Vec::with_capacity(inter_px as usize);
            for yy in y0..y1 {
                for xx in x0..x1 {
                    let ii = yy * w + xx;
                    if rm[ii] && cm[ii] {
                        vals.push(lab_de[ii]);
                    }
                }
            }
            let mean = vals.iter().sum::<f64>() / vals.len().max(1) as f64;
            vals.sort_by(f64::total_cmp);
            let p95 = percentile_sorted(&vals, 0.95);
            (Some(round3(mean)), Some(round3(p95)))
        } else {
            (None, None)
        };

        let sil_contrib = w_sil * sil_sum;
        let edge_contrib = w_edge * edge_sum;
        let lab_contrib = w_lab * lab_sum;
        let kind = if has_rgb_pair && lab_contrib > sil_contrib && lab_contrib > edge_contrib {
            ResidualDefectKind::AlbedoOrShadowMismatch
        } else if sil_contrib >= edge_contrib && sil_frac >= 0.08 {
            ResidualDefectKind::SilhouetteMiss
        } else {
            ResidualDefectKind::EdgeShift
        };

        let cx = 0.5 * (x0 + x1) as f64;
        let cy = 0.5 * (y0 + y1) as f64;
        let nx = ((cx - rx0 as f64) / bw) - 0.5;
        let ny = 1.0 - ((cy - ry0 as f64) / bh);
        let units_center = ref_width_units.map(|wu| {
            let hu = wu * (bh / bw);
            [round3(nx * wu), round3(ny * hu)]
        });
        let pos_v = if ny > 0.62 {
            "upper"
        } else if ny < 0.38 {
            "lower"
        } else {
            "mid"
        };
        let pos_h = if nx < -0.16 {
            "left"
        } else if nx > 0.16 {
            "right"
        } else {
            "center"
        };
        let summary = match kind {
            ResidualDefectKind::SilhouetteMiss => {
                format!(
                    "silhouette mismatch ({:.1}% fg) at {pos_v}-{pos_h}",
                    sil_frac * 100.0
                )
            }
            ResidualDefectKind::EdgeShift => {
                format!(
                    "contour/edge shift (density {:.2}) at {pos_v}-{pos_h}",
                    edge_frac
                )
            }
            ResidualDefectKind::AlbedoOrShadowMismatch => {
                format!(
                    "albedo/shading mismatch (mean dE={:.1}, p95={:.1}) at {pos_v}-{pos_h}",
                    crop_mean_de.unwrap_or(0.0),
                    crop_p95_de.unwrap_or(0.0)
                )
            }
        };

        crops.push(ResidualCrop {
            rank: idx + 1,
            kind,
            bbox_px: [x0 as u32, y0 as u32, x1 as u32, y1 as u32],
            norm_center: [round3(nx), round3(ny)],
            units_center,
            severity: round3(sev),
            silhouette_err: round3(sil_frac),
            edge_err: round3(edge_frac),
            mean_lab_delta_e: crop_mean_de,
            p95_lab_delta_e: crop_p95_de,
            summary,
        });
    }

    ResidualAnalysis {
        mean_lab_delta_e,
        p95_lab_delta_e,
        crops,
        residual_map,
    }
}

/// Render a high-resolution zoomed Worst-K residual contact sheet PNG:
/// - Top overview row: Reference, Candidate, and Residual Heatmap with numbered locator boxes (`#1..#K`)
/// - One zoomed triptych row per worst crop (`480x480` per tile): Reference | Candidate | Heatmap+Edges
#[allow(clippy::too_many_arguments)]
pub fn write_worst_crops_sheet(
    rm: &[bool],
    re: &[bool],
    cm: &[bool],
    ce: &[bool],
    dt_ref: &[f64],
    dt_cand: &[f64],
    ref_rgb: Option<&RgbImage>,
    cand_rgb: Option<&RgbImage>,
    analysis: &ResidualAnalysis,
    size: u32,
    iou: f64,
    out_path: &Path,
) -> Result<()> {
    let ref_canvas = build_source_canvas(rm, re, ref_rgb, size, Rgb([215, 224, 236]), Rgb([22, 34, 52]));
    let cand_canvas = build_source_canvas(cm, ce, cand_rgb, size, Rgb([226, 220, 212]), Rgb([36, 30, 24]));
    let heat_canvas = build_residual_heatmap(
        rm,
        re,
        cm,
        ce,
        dt_ref,
        dt_cand,
        &analysis.residual_map,
        size,
    );

    const TILE: u32 = 480;
    const PAD: u32 = 16;
    const TITLE_H: u32 = 60;
    const ROW_HDR_H: u32 = 34;

    let rows = 1 + analysis.crops.len() as u32;
    let sheet_w = PAD * 4 + TILE * 3;
    let sheet_h = TITLE_H + PAD + rows * (ROW_HDR_H + TILE + PAD);
    let mut sheet = RgbImage::from_pixel(sheet_w, sheet_h, Rgb([16, 20, 27]));

    let header = match (analysis.mean_lab_delta_e, analysis.p95_lab_delta_e) {
        (Some(m), Some(p95)) => format!(
            "WORST-{} RESIDUAL CROPS | IOU={:.3} | LAB DE MEAN={:.2} P95={:.2}",
            analysis.crops.len(),
            iou,
            m,
            p95
        ),
        _ => format!(
            "WORST-{} RESIDUAL CROPS | IOU={:.3} | GEOMETRY+EDGE MODE",
            analysis.crops.len(),
            iou
        ),
    };
    draw_text(&mut sheet, PAD, 14, &header, 2, Rgb([238, 244, 250]));
    draw_text(
        &mut sheet,
        PAD,
        38,
        "LEFT: REFERENCE   |   CENTER: CANDIDATE   |   RIGHT: RESIDUAL HEATMAP + EDGE SHIFT (RED=REF, BLUE=CAND)",
        1,
        Rgb([155, 175, 198]),
    );

    let box_colors = [
        Rgb([255, 76, 76]),
        Rgb([255, 176, 46]),
        Rgb([56, 214, 168]),
        Rgb([86, 176, 255]),
        Rgb([214, 128, 255]),
        Rgb([255, 118, 186]),
    ];

    // Row 0: Full overview with numbered bounding boxes for each top-K crop.
    let y_ov = TITLE_H + PAD;
    fill_rect(&mut sheet, PAD, y_ov, sheet_w - PAD * 2, ROW_HDR_H, Rgb([26, 33, 44]));
    draw_text(
        &mut sheet,
        PAD + 10,
        y_ov + 10,
        "OVERVIEW WITH LOCATOR BOXES (#1 = WORST RESIDUAL)",
        2,
        Rgb([228, 236, 246]),
    );
    let mut ov_imgs = [
        resize_rgb(&ref_canvas, TILE, TILE),
        resize_rgb(&cand_canvas, TILE, TILE),
        resize_rgb(&heat_canvas, TILE, TILE),
    ];
    let scale = TILE as f64 / size as f64;
    for crop in &analysis.crops {
        let col = box_colors[(crop.rank - 1) % box_colors.len()];
        let bx0 = (crop.bbox_px[0] as f64 * scale).round() as u32;
        let by0 = (crop.bbox_px[1] as f64 * scale).round() as u32;
        let bx1 = ((crop.bbox_px[2] as f64 * scale).round() as u32).min(TILE - 1);
        let by1 = ((crop.bbox_px[3] as f64 * scale).round() as u32).min(TILE - 1);
        let tag = format!("#{}", crop.rank);
        for img in &mut ov_imgs {
            draw_rect_outline(img, bx0, by0, bx1, by1, 3, col);
            let ty = by0.saturating_sub(18);
            fill_rect(img, bx0, ty, 30, 18, col);
            draw_text(img, bx0 + 4, ty + 2, &tag, 2, Rgb([12, 16, 22]));
        }
    }
    for (ci, img) in ov_imgs.iter().enumerate() {
        blit(&mut sheet, img, PAD + ci as u32 * (TILE + PAD), y_ov + ROW_HDR_H);
    }

    // Rows 1..=K: Zoomed 480x480 crops per ranked defect.
    for (idx, crop) in analysis.crops.iter().enumerate() {
        let row_y = TITLE_H + PAD + (idx as u32 + 1) * (ROW_HDR_H + TILE + PAD);
        let col = box_colors[(crop.rank - 1) % box_colors.len()];
        fill_rect(&mut sheet, PAD, row_y, sheet_w - PAD * 2, ROW_HDR_H, Rgb([26, 33, 44]));
        fill_rect(&mut sheet, PAD, row_y, 8, ROW_HDR_H, col);
        let de_str = match (crop.mean_lab_delta_e, crop.p95_lab_delta_e) {
            (Some(m), Some(p95)) => format!(" | DE={:.1} (P95 {:.1})", m, p95),
            _ => String::new(),
        };
        let label = format!(
            "#{} [{}] SEV={:.3} | SIL={:.1}% EDGE={:.2}{} | PX=[{},{}..{},{}]",
            crop.rank,
            crop.kind.label(),
            crop.severity,
            crop.silhouette_err * 100.0,
            crop.edge_err,
            de_str,
            crop.bbox_px[0],
            crop.bbox_px[1],
            crop.bbox_px[2],
            crop.bbox_px[3]
        );
        draw_text(&mut sheet, PAD + 16, row_y + 10, &label, 2, Rgb([235, 242, 250]));

        let [x0, y0, x1, y1] = crop.bbox_px;
        let rc = crop_and_resize(&ref_canvas, x0, y0, x1, y1, TILE, TILE);
        let cc = crop_and_resize(&cand_canvas, x0, y0, x1, y1, TILE, TILE);
        let hc = crop_and_resize(&heat_canvas, x0, y0, x1, y1, TILE, TILE);
        blit(&mut sheet, &rc, PAD, row_y + ROW_HDR_H);
        blit(&mut sheet, &cc, PAD * 2 + TILE, row_y + ROW_HDR_H);
        blit(&mut sheet, &hc, PAD * 3 + TILE * 2, row_y + ROW_HDR_H);
    }

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    sheet
        .save(out_path)
        .with_context(|| format!("failed to save worst-crops contact sheet {:?}", out_path))?;
    Ok(())
}

fn build_source_canvas(
    mask: &[bool],
    edges: &[bool],
    rgb: Option<&RgbImage>,
    size: u32,
    fill_col: Rgb<u8>,
    edge_col: Rgb<u8>,
) -> RgbImage {
    if let Some(img) = rgb {
        return img.clone();
    }
    let w = size as usize;
    let mut out = RgbImage::from_pixel(size, size, Rgb([242, 245, 249]));
    for y in 0..w {
        for x in 0..w {
            let i = y * w + x;
            if edges[i] {
                out.put_pixel(x as u32, y as u32, edge_col);
            } else if mask[i] {
                out.put_pixel(x as u32, y as u32, fill_col);
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_residual_heatmap(
    rm: &[bool],
    re: &[bool],
    cm: &[bool],
    ce: &[bool],
    dt_ref: &[f64],
    dt_cand: &[f64],
    residual_map: &[f32],
    size: u32,
) -> RgbImage {
    let w = size as usize;
    let mut out = RgbImage::from_pixel(size, size, Rgb([20, 24, 32]));
    for y in 0..w {
        for x in 0..w {
            let i = y * w + x;
            let base = if rm[i] || cm[i] {
                heat_ramp(residual_map[i])
            } else {
                Rgb([26, 30, 38])
            };
            let px = if (re[i] && dt_cand[i] <= 2.5) || (ce[i] && dt_ref[i] <= 2.5) {
                Rgb([238, 244, 248]) // matched contour
            } else if re[i] {
                Rgb([255, 56, 68]) // missing ref edge
            } else if ce[i] {
                Rgb([48, 168, 255]) // extra cand edge
            } else {
                base
            };
            out.put_pixel(x as u32, y as u32, px);
        }
    }
    out
}

fn heat_ramp(v: f32) -> Rgb<u8> {
    let t = v.clamp(0.0, 1.0);
    // Dark slate -> teal -> amber -> vivid crimson
    let (r, g, b) = if t < 0.33 {
        let u = t / 0.33;
        (32.0 + u * 20.0, 48.0 + u * 86.0, 70.0 + u * 58.0)
    } else if t < 0.66 {
        let u = (t - 0.33) / 0.33;
        (52.0 + u * 195.0, 134.0 + u * 54.0, 128.0 - u * 96.0)
    } else {
        let u = (t - 0.66) / 0.34;
        (247.0, 188.0 - u * 136.0, 32.0 + u * 18.0)
    };
    Rgb([r.round() as u8, g.round() as u8, b.round() as u8])
}

fn resize_rgb(src: &RgbImage, dst_w: u32, dst_h: u32) -> RgbImage {
    image::imageops::resize(src, dst_w, dst_h, image::imageops::FilterType::Triangle)
}

fn crop_and_resize(
    src: &RgbImage,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    dst_w: u32,
    dst_h: u32,
) -> RgbImage {
    let cw = x1.saturating_sub(x0).max(1).min(src.width().saturating_sub(x0));
    let ch = y1.saturating_sub(y0).max(1).min(src.height().saturating_sub(y0));
    let sub = image::imageops::crop_imm(src, x0, y0, cw, ch).to_image();
    image::imageops::resize(&sub, dst_w, dst_h, image::imageops::FilterType::CatmullRom)
}

fn blit(dst: &mut RgbImage, src: &RgbImage, ox: u32, oy: u32) {
    let (dw, dh) = dst.dimensions();
    let (sw, sh) = src.dimensions();
    for y in 0..sh {
        let dy = oy + y;
        if dy >= dh {
            break;
        }
        for x in 0..sw {
            let dx = ox + x;
            if dx >= dw {
                break;
            }
            dst.put_pixel(dx, dy, *src.get_pixel(x, y));
        }
    }
}

fn fill_rect(img: &mut RgbImage, x0: u32, y0: u32, w: u32, h: u32, col: Rgb<u8>) {
    let (iw, ih) = img.dimensions();
    let x1 = (x0 + w).min(iw);
    let y1 = (y0 + h).min(ih);
    for y in y0.min(ih)..y1 {
        for x in x0.min(iw)..x1 {
            img.put_pixel(x, y, col);
        }
    }
}

fn draw_rect_outline(img: &mut RgbImage, x0: u32, y0: u32, x1: u32, y1: u32, t: u32, col: Rgb<u8>) {
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    fill_rect(img, x0, y0, x1 - x0, t, col);
    fill_rect(img, x0, y1.saturating_sub(t), x1 - x0, t, col);
    fill_rect(img, x0, y0, t, y1 - y0, col);
    fill_rect(img, x1.saturating_sub(t), y0, t, y1 - y0, col);
}

/// Compact built-in 5x7 ASCII bitmap font (uppercase/digits/symbols) for zero-dependency HUD labels.
pub(crate) fn draw_text(img: &mut RgbImage, x: u32, y: u32, text: &str, scale: u32, col: Rgb<u8>) {
    let (iw, ih) = img.dimensions();
    let mut cx = x;
    let adv = 6 * scale;
    for ch in text.chars() {
        let g = glyph_5x7(ch.to_ascii_uppercase());
        for (row, &bits) in g.iter().enumerate() {
            for col_i in 0..5u32 {
                if (bits & (1 << (4 - col_i))) != 0 {
                    for sy in 0..scale {
                        let py = y + row as u32 * scale + sy;
                        if py >= ih {
                            continue;
                        }
                        for sx in 0..scale {
                            let px = cx + col_i * scale + sx;
                            if px < iw {
                                img.put_pixel(px, py, col);
                            }
                        }
                    }
                }
            }
        }
        cx = cx.saturating_add(adv);
        if cx >= iw {
            break;
        }
    }
}

fn glyph_5x7(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        '%' => [0x19, 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '[' => [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E],
        ']' => [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '/' => [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        _ => [0x00; 7],
    }
}
