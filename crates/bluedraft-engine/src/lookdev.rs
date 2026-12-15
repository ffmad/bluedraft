//! Pure-Rust camera response / exposure / white-balance calibration and
//! edge-preserving intrinsic photo delighting (`bluedraft calibrate-camera`,
//! `bluedraft spatial project-pbr --delight --camera-response`).
//!
//! Separates global camera exposure, chromatic white balance, tone-curve
//! compression, and smooth directional illumination gradients from intrinsic
//! PBR surface albedo so photos relight cleanly under novel 3D lighting.
//! Runs 100% offline in pure Rust with zero external LLM/network dependencies.

use crate::diff::residuals::{draw_text, lab_delta_e76, srgb_to_lab};
use crate::diff::{extract_image_mask_edges_and_rgb, normalize_to_canvas};
use anyhow::{bail, Context, Result};
use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

pub const CAMERA_RESPONSE_SCHEMA: &str = "bluedraft.camera_response.v1";
pub const LIGHTING_SOLUTION_SCHEMA: &str = "bluedraft.lighting_basis_solution.v1";
/// Default radiometric additivity tolerance matching Jolteon's `LIGHT_BASIS_LINEARITY_TOLERANCE`.
pub const DEFAULT_LIGHT_BASIS_LINEARITY_TOLERANCE: f64 = 0.002;
/// Default minimum foreground pixels above `DEFAULT_SUPPORT_THRESHOLD` to classify a light as observed.
pub const DEFAULT_MIN_SUPPORT_PX: usize = 32;
/// Default linear radiance threshold for counting per-pixel pass support.
pub const DEFAULT_SUPPORT_THRESHOLD: f64 = 0.01;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegistrationMode {
    /// Use exact full-frame area resampling for authored full-frame scenes (matching aspect + wide/edge-touching mask)
    /// and isolated-subject bbox alignment for uncalibrated product photos.
    Auto,
    /// Always use exact full-frame area resampling preserving authored camera pixel registration.
    Exact,
    /// Always align the reference foreground bounding box onto the basis mask bounding box.
    Bbox,
}

impl RegistrationMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Exact => "exact",
            Self::Bbox => "bbox",
        }
    }
}

#[derive(Debug, Clone)]
pub struct LightingViewInput {
    pub name: String,
    pub reference_path: PathBuf,
    pub basis_manifest_path: PathBuf,
    pub camera_response_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TieGroupSpec {
    pub name: String,
    pub members: Vec<String>,
    /// `None` = hard shared gain variable across all members; `Some(tau)` = soft quadratic coupling `tau`.
    #[serde(default)]
    pub strength: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct SolveLightingOptions {
    pub train_views: Vec<LightingViewInput>,
    pub holdout_views: Vec<LightingViewInput>,
    pub camera_response_path: Option<PathBuf>,
    pub prior_weights: BTreeMap<String, f64>,
    pub prior_strength: f64,
    pub tie_groups: Vec<TieGroupSpec>,
    pub min_support_px: usize,
    pub support_threshold: f64,
    pub weight_bounds: (f64, f64),
    pub registration: RegistrationMode,
    pub max_holdout_regression: Option<f64>,
    pub out_json: Option<PathBuf>,
    pub out_sheet: Option<PathBuf>,
}

impl Default for SolveLightingOptions {
    fn default() -> Self {
        Self {
            train_views: Vec::new(),
            holdout_views: Vec::new(),
            camera_response_path: None,
            prior_weights: BTreeMap::new(),
            prior_strength: 0.0,
            tie_groups: Vec::new(),
            min_support_px: DEFAULT_MIN_SUPPORT_PX,
            support_threshold: DEFAULT_SUPPORT_THRESHOLD,
            weight_bounds: (0.0, 20.0),
            registration: RegistrationMode::Auto,
            max_holdout_regression: None,
            out_json: None,
            out_sheet: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BasisPassEntry {
    pub id: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub linear_png16: Option<String>,
    #[serde(default)]
    pub preview_png: Option<String>,
    #[serde(default)]
    pub exr: Option<String>,
    #[serde(default)]
    pub linear_scale: Option<f64>,
    #[serde(default)]
    pub fg_peak_linear: Option<f64>,
    #[serde(default)]
    pub fg_clipped_pixels: Option<usize>,
    #[serde(default = "default_one")]
    pub unit_intensity: f64,
    #[serde(default)]
    pub color_linear: Option<[f64; 3]>,
    #[serde(default)]
    pub direction: Option<[f64; 3]>,
}

fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightBasisManifest {
    pub schema_version: String,
    #[serde(default)]
    pub valid: Option<bool>,
    #[serde(default)]
    pub linearity_checked: Option<bool>,
    #[serde(default)]
    pub linearity_tolerance: Option<f64>,
    #[serde(default)]
    pub validation_error: Option<String>,
    pub width: u32,
    pub height: u32,
    #[serde(default = "default_one")]
    pub linear_scale: f64,
    #[serde(default)]
    pub per_pass_linear_scale: Option<bool>,
    #[serde(default)]
    pub fg_peak_linear: Option<f64>,
    #[serde(default)]
    pub combined_fg_clipped_pixels: Option<usize>,
    #[serde(default)]
    pub pass_fg_clipped_pixels: Option<usize>,
    pub passes: Vec<BasisPassEntry>,
    #[serde(default)]
    pub foreground_mask_png: Option<String>,
    #[serde(default)]
    pub linearity_check_max_err: Option<f64>,
    #[serde(default)]
    pub png16_roundtrip_max_err: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedLightWeight {
    pub id: String,
    pub kind: String,
    pub weight: f64,
    #[serde(default = "default_one")]
    pub prior_weight: f64,
    /// `"fitted"`, `"tied_fitted"`, `"measured_zero"`, `"locked"` (explicit gain, including hard
    /// ties), or `"unobserved"` (authored prior preserved).
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub observed: bool,
    #[serde(default)]
    pub support_px: usize,
    #[serde(default)]
    pub nonzero_px: usize,
    #[serde(default)]
    pub peak_linear: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tie_group: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observed_in_views: Vec<String>,
    pub energy_share_pct: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewLightingScore {
    pub name: String,
    pub role: String,
    pub reference_path: String,
    pub basis_manifest_path: String,
    pub width: u32,
    pub height: u32,
    pub foreground_px: usize,
    pub saturated_basis_px: usize,
    pub registration_used: String,
    pub mean_lab_delta_e_unit: f64,
    pub mean_lab_delta_e_solved: f64,
    pub p95_lab_delta_e_solved: f64,
    pub delta_e_improvement_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HoldoutValidationReport {
    pub holdout_views: usize,
    pub mean_lab_delta_e_unit: f64,
    pub mean_lab_delta_e_solved: f64,
    pub delta_e_improvement_pct: f64,
    pub worst_regression_delta_e: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LightingBasisSolution {
    pub schema_version: String,
    pub reference_path: String,
    pub basis_manifest_path: String,
    pub width: u32,
    pub height: u32,
    pub foreground_px: usize,
    #[serde(default)]
    pub saturated_basis_px: usize,
    pub weights: Vec<SolvedLightWeight>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_response_used: Option<CameraResponse>,
    pub mean_lab_delta_e_unit: f64,
    pub mean_lab_delta_e_solved: f64,
    pub p95_lab_delta_e_solved: f64,
    pub delta_e_improvement_pct: f64,
    pub basis_linearity_checked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_linearity_max_err: Option<f64>,
    #[serde(default)]
    pub unobserved_lights: usize,
    #[serde(default)]
    pub measured_zero_lights: usize,
    #[serde(default)]
    pub prior_strength: f64,
    #[serde(default)]
    pub registration_used: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub view_scores: Vec<ViewLightingScore>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holdout: Option<HoldoutValidationReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison_sheet_path: Option<String>,
    pub elapsed_ms: u64,
}

/// Analytically invertible global camera response model separating exposure,
/// chromatic white balance, shadow lift (`toe`), contrast (`gamma`), and
/// highlight roll-off (`shoulder`) from material albedo.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraResponse {
    /// Exposure offset in photographic stops (`linear_gain = 2^exposure_ev`).
    pub exposure_ev: f64,
    /// Unit-luminance linear RGB white-balance multipliers (`[r, g, b]`).
    pub wb_gain: [f64; 3],
    /// Monotone midtone power curve (`1.0` = neutral linear).
    pub gamma: f64,
    /// Linear black-floor / shadow lift (`0.0` = neutral).
    pub toe: f64,
    /// Smooth Reinhard-style highlight roll-off (`t / (1 + shoulder * t)`, `0.0` = off).
    pub shoulder: f64,
}

impl Default for CameraResponse {
    fn default() -> Self {
        Self {
            exposure_ev: 0.0,
            wb_gain: [1.0, 1.0, 1.0],
            gamma: 1.0,
            toe: 0.0,
            shoulder: 0.0,
        }
    }
}

impl CameraResponse {
    /// Combined per-channel linear gain `2^exposure_ev * wb_gain`.
    #[inline]
    pub fn channel_gains(&self) -> [f64; 3] {
        let exp_scale = 2.0_f64.powf(self.exposure_ev);
        [
            exp_scale * self.wb_gain[0],
            exp_scale * self.wb_gain[1],
            exp_scale * self.wb_gain[2],
        ]
    }

    /// Apply forward camera response to a linear RGB radiance triplet `[0..∞)`.
    #[inline]
    pub fn apply_linear(&self, lin: [f64; 3]) -> [f64; 3] {
        let g = self.channel_gains();
        let mut out = [0.0_f64; 3];
        for c in 0..3 {
            let y = (lin[c] * g[c] + self.toe).max(0.0);
            let t = y.powf(self.gamma);
            out[c] = (t / (1.0 + self.shoulder * t)).clamp(0.0, 1.0);
        }
        out
    }

    /// Apply forward camera response to an 8-bit sRGB pixel.
    #[inline]
    pub fn apply_srgb(&self, rgb: [u8; 3]) -> [u8; 3] {
        let lin = [
            srgb_u8_to_linear(rgb[0]),
            srgb_u8_to_linear(rgb[1]),
            srgb_u8_to_linear(rgb[2]),
        ];
        let mapped = self.apply_linear(lin);
        [
            linear_to_srgb_u8(mapped[0]),
            linear_to_srgb_u8(mapped[1]),
            linear_to_srgb_u8(mapped[2]),
        ]
    }

    /// Invert camera response from a recorded linear RGB pixel back to scene-linear radiance.
    #[inline]
    pub fn invert_linear(&self, recorded_lin: [f64; 3]) -> [f64; 3] {
        let g = self.channel_gains();
        let inv_gamma = 1.0 / self.gamma.clamp(0.25, 4.0);
        // Prevent asymptotic blow-up near shoulder asymptote `1 / shoulder`.
        let max_p = if self.shoulder > 1e-4 {
            (0.96 / (1.0 + self.shoulder)).min(0.985)
        } else {
            0.995
        };
        let mut out = [0.0_f64; 3];
        for c in 0..3 {
            let p = recorded_lin[c].clamp(0.0, max_p);
            let denom = (1.0 - self.shoulder * p).max(0.06);
            let t = (p / denom).max(0.0);
            let y = (t.powf(inv_gamma) - self.toe).max(0.0);
            out[c] = (y / g[c].max(1e-4)).clamp(0.0, 1.5);
        }
        out
    }

    /// Invert camera response on an 8-bit recorded sRGB pixel, returning continuous linear RGB.
    #[inline]
    pub fn invert_srgb_to_linear(&self, rgb: [u8; 3]) -> [f64; 3] {
        let rec = [
            srgb_u8_to_linear(rgb[0]),
            srgb_u8_to_linear(rgb[1]),
            srgb_u8_to_linear(rgb[2]),
        ];
        self.invert_linear(rec)
    }

    /// Apply forward camera response across an image (optionally restricted to foreground pixels).
    pub fn apply_to_image(&self, img: &RgbImage, fg: Option<&[bool]>) -> RgbImage {
        let (w, h) = img.dimensions();
        let mut out = img.clone();
        for y in 0..h {
            for x in 0..w {
                let idx = y as usize * w as usize + x as usize;
                if fg.is_none_or(|m| m[idx]) {
                    let p = img.get_pixel(x, y).0;
                    out.put_pixel(x, y, Rgb(self.apply_srgb(p)));
                }
            }
        }
        out
    }

    /// Invert camera response across an image (optionally restricted to foreground pixels).
    pub fn invert_image(&self, img: &RgbImage, fg: Option<&[bool]>) -> RgbImage {
        let (w, h) = img.dimensions();
        let mut out = img.clone();
        for y in 0..h {
            for x in 0..w {
                let idx = y as usize * w as usize + x as usize;
                if fg.is_none_or(|m| m[idx]) {
                    let p = img.get_pixel(x, y).0;
                    let lin = self.invert_srgb_to_linear(p);
                    out.put_pixel(
                        x,
                        y,
                        Rgb([
                            linear_to_srgb_u8(lin[0]),
                            linear_to_srgb_u8(lin[1]),
                            linear_to_srgb_u8(lin[2]),
                        ]),
                    );
                }
            }
        }
        out
    }

    /// Load a `CameraResponse` from either a bare `CameraResponse` JSON or a wrapped `CameraFitReport` JSON.
    pub fn load_json(path: &Path) -> Result<Self> {
        let txt = std::fs::read_to_string(path)
            .with_context(|| format!("reading camera response {}", path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&txt)
            .with_context(|| format!("parsing camera response JSON {}", path.display()))?;
        if let Some(inner) = val.get("response") {
            return serde_json::from_value(inner.clone())
                .with_context(|| format!("decoding `response` in {}", path.display()));
        }
        serde_json::from_value(val)
            .with_context(|| format!("decoding camera response fields in {}", path.display()))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraFitReport {
    pub schema_version: String,
    pub reference_path: String,
    pub candidate_path: String,
    pub resolution: u32,
    pub foreground_overlap_px: usize,
    pub response: CameraResponse,
    /// Intuitive chromatic cast description (`"warm"`, `"cool"`, or `"neutral"`).
    pub wb_cast_label: String,
    pub mean_lab_delta_e_before: f64,
    pub p95_lab_delta_e_before: f64,
    pub mean_lab_delta_e_after: f64,
    pub p95_lab_delta_e_after: f64,
    pub delta_e_improvement_pct: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibrated_sheet_path: Option<String>,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone)]
pub struct DelightOptions {
    /// Optional fitted camera response to invert before shading separation.
    pub camera_response: Option<CameraResponse>,
    /// Estimate gentle neutral-pixel white balance when no `camera_response` is supplied.
    pub auto_white_balance: bool,
    /// Strength of low-frequency directional shading removal (`0.0..=1.0`, default `0.65`).
    pub shading_strength: f64,
    /// Softly suppress localized achromatic specular glare hotspots (`true` by default).
    pub suppress_specular: bool,
}

impl Default for DelightOptions {
    fn default() -> Self {
        Self {
            camera_response: None,
            auto_white_balance: true,
            shading_strength: 0.65,
            suppress_specular: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DelightStats {
    pub camera_response_inverted: bool,
    pub wb_gains_applied: [f64; 3],
    pub shading_strength: f64,
    pub luma_std_before: f64,
    pub luma_std_after: f64,
    pub specular_pixels_suppressed: usize,
    pub elapsed_ms: u64,
}

#[inline]
pub(crate) fn srgb_u8_to_linear(c: u8) -> f64 {
    let v = c as f64 / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub(crate) fn linear_to_srgb_u8(v: f64) -> u8 {
    let clamped = v.clamp(0.0, 1.0);
    let s = if clamped <= 0.0031308 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn normalize_wb_gains(mut g: [f64; 3]) -> [f64; 3] {
    for c in &mut g {
        *c = c.clamp(0.65, 1.55);
    }
    let luma = (0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2]).max(1e-6);
    [
        (g[0] / luma).clamp(0.65, 1.55),
        (g[1] / luma).clamp(0.65, 1.55),
        (g[2] / luma).clamp(0.65, 1.55),
    ]
}

fn response_from_params(p: [f64; 6]) -> CameraResponse {
    let exposure_ev = p[0].clamp(-2.5, 2.5);
    let wb_r = p[1].clamp(-0.42, 0.42).exp();
    let wb_b = p[2].clamp(-0.42, 0.42).exp();
    let wb_gain = normalize_wb_gains([wb_r, 1.0, wb_b]);
    CameraResponse {
        exposure_ev,
        wb_gain,
        gamma: p[3].clamp(0.65, 1.45),
        toe: p[4].clamp(-0.03, 0.06),
        shoulder: p[5].clamp(0.0, 0.65),
    }
}

/// Fit an interpretable `CameraResponse` aligning a rendered candidate image to a real
/// reference photograph across their normalized overlapping foreground silhouette.
pub fn fit_camera_response(
    ref_path: &Path,
    cand_path: &Path,
    size: u32,
    out_json: Option<&Path>,
    out_calibrated_sheet: Option<&Path>,
) -> Result<CameraFitReport> {
    let t0 = std::time::Instant::now();
    let sz = size.clamp(128, 1024);

    let ref_img =
        image::open(ref_path).with_context(|| format!("opening reference {:?}", ref_path))?;
    let cand_img =
        image::open(cand_path).with_context(|| format!("opening candidate {:?}", cand_path))?;

    let (rm0, re0, rrgb0) = extract_image_mask_edges_and_rgb(&ref_img, sz)?;
    let (cm0, ce0, crgb0) = extract_image_mask_edges_and_rgb(&cand_img, sz)?;
    let (rm, _, ref_rgb_opt, _) = normalize_to_canvas(&rm0, &re0, Some(&rrgb0), sz, sz, 0.12)?;
    let (cm, _, cand_rgb_opt, _) = normalize_to_canvas(&cm0, &ce0, Some(&crgb0), sz, sz, 0.12)?;
    let ref_rgb = ref_rgb_opt.context("reference RGB missing")?;
    let cand_rgb = cand_rgb_opt.context("candidate RGB missing")?;

    let w = sz as usize;
    let h = sz as usize;

    // Erode foreground overlap by 2px so silhouette anti-aliasing never biases WB/exposure.
    let mut overlap_raw = vec![false; w * h];
    for i in 0..w * h {
        overlap_raw[i] = rm[i] && cm[i];
    }
    let mut interior = vec![false; w * h];
    let mut interior_coords = Vec::new();
    for y in 2..h.saturating_sub(2) {
        for x in 2..w.saturating_sub(2) {
            let mut ok = true;
            'erode: for dy in -2isize..=2 {
                for dx in -2isize..=2 {
                    if !overlap_raw[(y as isize + dy) as usize * w + (x as isize + dx) as usize] {
                        ok = false;
                        break 'erode;
                    }
                }
            }
            if ok {
                interior[y * w + x] = true;
                interior_coords.push((x as u32, y as u32));
            }
        }
    }
    if interior_coords.len() < 32 {
        // Fallback to uneroded overlap for very thin subjects.
        interior_coords.clear();
        for y in 0..h {
            for x in 0..w {
                if overlap_raw[y * w + x] {
                    interior[y * w + x] = true;
                    interior_coords.push((x as u32, y as u32));
                }
            }
        }
    }
    if interior_coords.len() < 16 {
        bail!(
            "insufficient foreground overlap ({} px) between reference and candidate",
            interior_coords.len()
        );
    }

    // Closed-form trimmed-median linear gain initialization across midtones.
    let mut ratios = [Vec::<f64>::new(), Vec::<f64>::new(), Vec::<f64>::new()];
    for &(x, y) in &interior_coords {
        let pr = ref_rgb.get_pixel(x, y).0;
        let pc = cand_rgb.get_pixel(x, y).0;
        if pr.iter().any(|&v| v > 250 || v < 4) || pc.iter().any(|&v| v > 250 || v < 4) {
            continue;
        }
        for c in 0..3 {
            let lr = srgb_u8_to_linear(pr[c]);
            let lc = srgb_u8_to_linear(pc[c]);
            if (0.03..=0.78).contains(&lc) && lr > 0.01 {
                ratios[c].push((lr / lc).clamp(0.15, 6.0));
            }
        }
    }
    let mut init_g = [1.0_f64; 3];
    for c in 0..3 {
        if !ratios[c].is_empty() {
            ratios[c].sort_by(f64::total_cmp);
            init_g[c] = percentile_sorted(&ratios[c], 0.50);
        }
    }
    let init_luma = (0.2126 * init_g[0] + 0.7152 * init_g[1] + 0.0722 * init_g[2]).max(1e-4);
    let init_wb = normalize_wb_gains([
        init_g[0] / init_luma,
        init_g[1] / init_luma,
        init_g[2] / init_luma,
    ]);
    let mut best_p = [
        init_luma.log2().clamp(-2.2, 2.2),
        (init_wb[0] / init_wb[1].max(1e-4)).ln().clamp(-0.38, 0.38),
        (init_wb[2] / init_wb[1].max(1e-4)).ln().clamp(-0.38, 0.38),
        1.0,
        0.0,
        0.0,
    ];

    // Uniform deterministic subsample (<= 3,500 pixels) for sub-30ms Huber Lab optimization.
    let stride = (interior_coords.len() / 3500).max(1);
    let mut samples: Vec<([f64; 3], [f64; 3])> = Vec::with_capacity(interior_coords.len() / stride + 1);
    for &(x, y) in interior_coords.iter().step_by(stride) {
        let pr = ref_rgb.get_pixel(x, y).0;
        let pc = cand_rgb.get_pixel(x, y).0;
        let cand_lin = [
            srgb_u8_to_linear(pc[0]),
            srgb_u8_to_linear(pc[1]),
            srgb_u8_to_linear(pc[2]),
        ];
        samples.push((cand_lin, srgb_to_lab(pr)));
    }

    let objective = |params: [f64; 6]| -> f64 {
        let resp = response_from_params(params);
        let mut loss_sum = 0.0_f64;
        const HUBER_DELTA: f64 = 15.0;
        for &(cand_lin, ref_lab) in &samples {
            let mapped_lin = resp.apply_linear(cand_lin);
            let mapped_srgb = [
                linear_to_srgb_u8(mapped_lin[0]),
                linear_to_srgb_u8(mapped_lin[1]),
                linear_to_srgb_u8(mapped_lin[2]),
            ];
            let cand_lab = srgb_to_lab(mapped_srgb);
            let dl = ref_lab[0] - cand_lab[0];
            let da = ref_lab[1] - cand_lab[1];
            let db = ref_lab[2] - cand_lab[2];
            let de = (dl * dl + da * da + db * db).sqrt();
            if de <= HUBER_DELTA {
                loss_sum += de;
            } else {
                loss_sum += HUBER_DELTA + (de - HUBER_DELTA).sqrt() * HUBER_DELTA.sqrt();
            }
        }
        let mean_loss = loss_sum / samples.len().max(1) as f64;
        // Mild physical regularization prevents trading exposure against extreme gamma/toe on flat scenes.
        let reg = 0.06 * (resp.gamma - 1.0).powi(2)
            + 0.40 * resp.toe.powi(2)
            + 0.08 * resp.shoulder.powi(2)
            + 0.04 * (params[1].powi(2) + params[2].powi(2));
        mean_loss + reg
    };

    let mut best_loss = objective(best_p);
    // Also evaluate pure identity start in case initialization overshot on a high-contrast mismatch.
    let id_p = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let id_loss = objective(id_p);
    if id_loss < best_loss {
        best_loss = id_loss;
        best_p = id_p;
    }

    let base_steps = [0.30, 0.14, 0.14, 0.14, 0.015, 0.14];
    for &scale in &[1.0_f64, 0.38, 0.14, 0.05] {
        for _pass in 0..3 {
            let mut improved = false;
            for dim in 0..6 {
                let step = base_steps[dim] * scale;
                for &sign in &[-1.0_f64, 1.0_f64] {
                    let mut cand_p = best_p;
                    cand_p[dim] += sign * step;
                    let loss = objective(cand_p);
                    if loss + 1e-5 < best_loss {
                        best_loss = loss;
                        best_p = cand_p;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }

    let mut response = response_from_params(best_p);
    response.exposure_ev = round4(response.exposure_ev);
    response.wb_gain = [
        round4(response.wb_gain[0]),
        round4(response.wb_gain[1]),
        round4(response.wb_gain[2]),
    ];
    response.gamma = round4(response.gamma);
    response.toe = round4(response.toe);
    response.shoulder = round4(response.shoulder);

    // Exact full-foreground before/after CIE Lab ΔE evaluation.
    let mut de_before = Vec::with_capacity(interior_coords.len());
    let mut de_after = Vec::with_capacity(interior_coords.len());
    for &(x, y) in &interior_coords {
        let pr = ref_rgb.get_pixel(x, y).0;
        let pc = cand_rgb.get_pixel(x, y).0;
        let pm = response.apply_srgb(pc);
        de_before.push(lab_delta_e76(pr, pc));
        de_after.push(lab_delta_e76(pr, pm));
    }
    let mean_before = de_before.iter().sum::<f64>() / de_before.len().max(1) as f64;
    let mean_after = de_after.iter().sum::<f64>() / de_after.len().max(1) as f64;
    de_before.sort_by(f64::total_cmp);
    de_after.sort_by(f64::total_cmp);
    let p95_before = percentile_sorted(&de_before, 0.95);
    let p95_after = percentile_sorted(&de_after, 0.95);
    let improvement_pct = if mean_before > 1e-6 {
        ((mean_before - mean_after) / mean_before * 100.0).max(-100.0)
    } else {
        0.0
    };

    let rb_ratio = response.wb_gain[0] / response.wb_gain[2].max(1e-4);
    let wb_cast_label = if rb_ratio > 1.07 {
        "warm".to_string()
    } else if rb_ratio < 0.93 {
        "cool".to_string()
    } else {
        "neutral".to_string()
    };

    if let Some(sheet_path) = out_calibrated_sheet {
        let cand_matched = response.apply_to_image(&cand_rgb, Some(&cm));
        let ref_inverted = response.invert_image(&ref_rgb, Some(&rm));
        write_camera_calibration_sheet(
            &ref_rgb,
            &cand_rgb,
            &cand_matched,
            &ref_inverted,
            &response,
            mean_before,
            mean_after,
            sheet_path,
        )?;
    }

    let report = CameraFitReport {
        schema_version: CAMERA_RESPONSE_SCHEMA.to_string(),
        reference_path: ref_path.display().to_string(),
        candidate_path: cand_path.display().to_string(),
        resolution: sz,
        foreground_overlap_px: interior_coords.len(),
        response,
        wb_cast_label,
        mean_lab_delta_e_before: round3(mean_before),
        p95_lab_delta_e_before: round3(p95_before),
        mean_lab_delta_e_after: round3(mean_after),
        p95_lab_delta_e_after: round3(p95_after),
        delta_e_improvement_pct: round3(improvement_pct),
        calibrated_sheet_path: out_calibrated_sheet.map(|p| p.display().to_string()),
        elapsed_ms: t0.elapsed().as_millis() as u64,
    };

    if let Some(jp) = out_json {
        if let Some(parent) = jp.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(jp, serde_json::to_string_pretty(&report)?)
            .with_context(|| format!("writing camera response JSON {:?}", jp))?;
    }

    Ok(report)
}

#[allow(clippy::too_many_arguments)]
fn write_camera_calibration_sheet(
    ref_rgb: &RgbImage,
    cand_raw: &RgbImage,
    cand_matched: &RgbImage,
    ref_inverted: &RgbImage,
    resp: &CameraResponse,
    de_before: f64,
    de_after: f64,
    out_path: &Path,
) -> Result<()> {
    const TILE: u32 = 480;
    const PAD: u32 = 16;
    const HDR_H: u32 = 62;
    const SUB_H: u32 = 30;
    let w = PAD * 5 + TILE * 4;
    let h = HDR_H + PAD + SUB_H + TILE + PAD;
    let mut sheet = RgbImage::from_pixel(w, h, Rgb([16, 20, 27]));

    let title = format!(
        "CAMERA RESPONSE CALIBRATION | EV={:+.2} WB=[{:.2},{:.2},{:.2}] G={:.2} TOE={:+.3} SH={:.2}",
        resp.exposure_ev,
        resp.wb_gain[0],
        resp.wb_gain[1],
        resp.wb_gain[2],
        resp.gamma,
        resp.toe,
        resp.shoulder
    );
    draw_text(&mut sheet, PAD, 14, &title, 2, Rgb([238, 244, 250]));
    let sub = format!(
        "FOREGROUND LAB DE: {:.2} -> {:.2} ({:+.1}% REDUCTION) | SEPARATES CAMERA/EXPOSURE FROM PBR ALBEDO",
        de_before,
        de_after,
        if de_before > 1e-6 {
            (de_before - de_after) / de_before * 100.0
        } else {
            0.0
        }
    );
    draw_text(&mut sheet, PAD, 38, &sub, 1, Rgb([155, 180, 205]));

    let panels = [
        (ref_rgb, "1. REFERENCE PHOTO"),
        (cand_raw, &format!("2. CANDIDATE RAW (DE={:.1})", de_before)),
        (
            cand_matched,
            &format!("3. CAMERA-MATCHED (DE={:.1})", de_after),
        ),
        (ref_inverted, "4. REF INVERTED (FOR ALBEDO)"),
    ];
    for (idx, (img, label)) in panels.iter().enumerate() {
        let x0 = PAD + idx as u32 * (TILE + PAD);
        let y0 = HDR_H + PAD;
        for yy in y0..y0 + SUB_H {
            for xx in x0..x0 + TILE {
                sheet.put_pixel(xx, yy, Rgb([26, 33, 44]));
            }
        }
        draw_text(&mut sheet, x0 + 8, y0 + 8, label, 2, Rgb([232, 240, 248]));
        let rz = image::imageops::resize(*img, TILE, TILE, image::imageops::FilterType::CatmullRom);
        for yy in 0..TILE {
            for xx in 0..TILE {
                sheet.put_pixel(x0 + xx, y0 + SUB_H + yy, *rz.get_pixel(xx, yy));
            }
        }
    }

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    sheet
        .save(out_path)
        .with_context(|| format!("saving camera calibration sheet {:?}", out_path))?;
    Ok(())
}

/// Edge-preserving intrinsic photo delighter for pure-Rust `project-pbr`.
///
/// 1. Inverts an explicit `CameraResponse` (or applies gentle neutral-pixel auto-WB).
/// 2. Computes a 1/4-res joint-bilateral shading field (`log_luma` + chromaticity stopped)
///    so smooth directional studio lighting / shadows are flattened while material boundaries,
///    stencils, dials, and screens keep zero halos.
/// 3. Softly attenuates localized achromatic specular glare hotspots.
pub fn delight_photo_rgb(
    rgb: &RgbImage,
    fg_mask: &[bool],
    bbox: [usize; 4],
    opts: &DelightOptions,
) -> (RgbImage, DelightStats) {
    let t0 = std::time::Instant::now();
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let [bx0, by0, bx1, by1] = bbox;
    let bw = bx1.saturating_sub(bx0);
    let bh = by1.saturating_sub(by0);
    if bw < 8 || bh < 8 || fg_mask.len() != w * h {
        return (
            rgb.clone(),
            DelightStats {
                camera_response_inverted: false,
                wb_gains_applied: [1.0, 1.0, 1.0],
                shading_strength: opts.shading_strength,
                luma_std_before: 0.0,
                luma_std_after: 0.0,
                specular_pixels_suppressed: 0,
                elapsed_ms: t0.elapsed().as_millis() as u64,
            },
        );
    }

    // Step 1: Convert foreground to linear RGB and apply camera response inversion or neutral-pixel auto-WB.
    let mut lin_buf = vec![[0.0_f64; 3]; w * h];
    let mut fg_count = 0usize;
    let mut lumas_before = Vec::new();
    for y in by0..by1 {
        for x in bx0..bx1 {
            let idx = y * w + x;
            if !fg_mask[idx] {
                continue;
            }
            let p = rgb.get_pixel(x as u32, y as u32).0;
            let orig_lin = [
                srgb_u8_to_linear(p[0]),
                srgb_u8_to_linear(p[1]),
                srgb_u8_to_linear(p[2]),
            ];
            let orig_y = 0.2126 * orig_lin[0] + 0.7152 * orig_lin[1] + 0.0722 * orig_lin[2];
            lumas_before.push(orig_y);
            lin_buf[idx] = match &opts.camera_response {
                Some(resp) => resp.invert_linear(orig_lin),
                None => orig_lin,
            };
            fg_count += 1;
        }
    }

    let mut wb_gains = [1.0_f64; 3];
    if opts.camera_response.is_none() && opts.auto_white_balance && fg_count >= 64 {
        // Planckian-axis near-neutral white-balance estimator:
        // Neutral silver/white/grey materials under warm tungsten (2800K) or cool daylight (7500K)
        // shift R and B in opposite directions while G stays close to 0.5*(R+B) (low green/magenta
        // tint). Filtering on Planckian tint <= 0.14 & sat <= 0.48 corrects real warm/cool illuminant
        // casts while leaving strongly saturated non-neutral surfaces untouched.
        let mut nr = Vec::new();
        let mut ng = Vec::new();
        let mut nb = Vec::new();
        for y in by0..by1 {
            for x in bx0..bx1 {
                let idx = y * w + x;
                if !fg_mask[idx] {
                    continue;
                }
                let c = lin_buf[idx];
                let y_lin = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
                if !(0.10..=0.88).contains(&y_lin) {
                    continue;
                }
                let mx = c[0].max(c[1]).max(c[2]).max(1e-5);
                let mn = c[0].min(c[1]).min(c[2]);
                let sat = (mx - mn) / mx;
                let gm_tint = (c[1] - 0.5 * (c[0] + c[2])).abs() / mx;
                if sat <= 0.48 && gm_tint <= 0.14 {
                    nr.push(c[0] / y_lin);
                    ng.push(c[1] / y_lin);
                    nb.push(c[2] / y_lin);
                }
            }
        }
        let neutral_frac = nr.len() as f64 / fg_count as f64;
        if nr.len() >= 48 && neutral_frac >= 0.04 {
            nr.sort_by(f64::total_cmp);
            ng.sort_by(f64::total_cmp);
            nb.sort_by(f64::total_cmp);
            let mr = percentile_sorted(&nr, 0.50).max(0.2);
            let mg = percentile_sorted(&ng, 0.50).max(0.2);
            let mb = percentile_sorted(&nb, 0.50).max(0.2);
            let raw_g = normalize_wb_gains([1.0 / mr, 1.0 / mg, 1.0 / mb]);
            let blend = (neutral_frac / 0.15).clamp(0.0, 1.0);
            for k in 0..3 {
                wb_gains[k] = (1.0 + blend * (raw_g[k] - 1.0)).clamp(0.72, 1.38);
            }
            wb_gains = normalize_wb_gains(wb_gains);
            for y in by0..by1 {
                for x in bx0..bx1 {
                    let idx = y * w + x;
                    if fg_mask[idx] {
                        lin_buf[idx][0] *= wb_gains[0];
                        lin_buf[idx][1] *= wb_gains[1];
                        lin_buf[idx][2] *= wb_gains[2];
                    }
                }
            }
        }
    } else if let Some(resp) = &opts.camera_response {
        wb_gains = [
            round4(1.0 / resp.wb_gain[0].max(1e-4)),
            round4(1.0 / resp.wb_gain[1].max(1e-4)),
            round4(1.0 / resp.wb_gain[2].max(1e-4)),
        ];
    }

    // Step 2: 1/4-res joint-bilateral intrinsic shading field inside foreground bbox.
    let strength = opts.shading_strength.clamp(0.0, 1.0);
    let max_side = bw.max(bh);
    let ds = (max_side as f64 / 144.0).ceil().max(1.0) as usize;
    let gw = bw.div_ceil(ds).max(4);
    let gh = bh.div_ceil(ds).max(4);

    let mut g_log_y = vec![0.0_f64; gw * gh];
    let mut g_cr = vec![0.33_f64; gw * gh];
    let mut g_cg = vec![0.33_f64; gw * gh];
    let mut g_valid = vec![false; gw * gh];

    for gy in 0..gh {
        let y_start = by0 + gy * ds;
        let y_end = (y_start + ds).min(by1);
        for gx in 0..gw {
            let x_start = bx0 + gx * ds;
            let x_end = (x_start + ds).min(bx1);
            let mut sum = [0.0_f64; 3];
            let mut cnt = 0usize;
            for y in y_start..y_end {
                for x in x_start..x_end {
                    let idx = y * w + x;
                    if fg_mask[idx] {
                        sum[0] += lin_buf[idx][0];
                        sum[1] += lin_buf[idx][1];
                        sum[2] += lin_buf[idx][2];
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                let r = sum[0] / cnt as f64;
                let g = sum[1] / cnt as f64;
                let b = sum[2] / cnt as f64;
                let y_lin = (0.2126 * r + 0.7152 * g + 0.0722 * b).max(0.012);
                let rgb_sum = (r + g + b).max(1e-4);
                let gi = gy * gw + gx;
                g_log_y[gi] = y_lin.ln();
                g_cr[gi] = r / rgb_sum;
                g_cg[gi] = g / rgb_sum;
                g_valid[gi] = true;
            }
        }
    }

    // Joint-bilateral shading solve on downsampled grid (stops cleanly at albedo & chroma boundaries!).
    let rad = ((gw.max(gh) as f64) * 0.18).round().clamp(6.0, 24.0) as isize;
    let step = if rad >= 14 { 2isize } else { 1isize };
    let inv_2sig_s2 = 1.0 / (2.0 * (rad as f64 * 0.65).powi(2));
    let inv_2sig_y2 = 1.0 / (2.0 * 0.42_f64.powi(2));
    let inv_2sig_c2 = 1.0 / (2.0 * 0.085_f64.powi(2));

    let mut g_shade = g_log_y.clone();
    let mut shade_vals = Vec::with_capacity(gw * gh);
    for gy in 0..gh {
        for gx in 0..gw {
            let gi = gy * gw + gx;
            if !g_valid[gi] {
                continue;
            }
            let cy = g_log_y[gi];
            let ccr = g_cr[gi];
            let ccg = g_cg[gi];
            let mut acc = 0.0_f64;
            let mut wsum = 0.0_f64;
            let mut dy = -rad;
            while dy <= rad {
                let ny = gy as isize + dy;
                if ny >= 0 && ny < gh as isize {
                    let mut dx = -rad;
                    while dx <= rad {
                        let nx = gx as isize + dx;
                        if nx >= 0 && nx < gw as isize {
                            let ni = ny as usize * gw + nx as usize;
                            if g_valid[ni] {
                                let d2 = (dx * dx + dy * dy) as f64;
                                let dly = g_log_y[ni] - cy;
                                let dc2 =
                                    (g_cr[ni] - ccr).powi(2) + (g_cg[ni] - ccg).powi(2);
                                let wt = (-d2 * inv_2sig_s2
                                    - dly * dly * inv_2sig_y2
                                    - dc2 * inv_2sig_c2)
                                    .exp();
                                acc += g_log_y[ni] * wt;
                                wsum += wt;
                            }
                        }
                        dx += step;
                    }
                }
                dy += step;
            }
            if wsum > 1e-9 {
                let s = acc / wsum;
                g_shade[gi] = s;
                shade_vals.push(s);
            }
        }
    }

    // Compute per-cluster reference target shading (median shading within each material band
    // via a wider 2x range-gated pass, ensuring dark bezels stay dark and bright panels stay bright!).
    let mut g_target = g_shade.clone();
    let rad_ref = ((gw.max(gh) as f64) * 0.45).round().clamp(14.0, 56.0) as isize;
    let step_ref = (rad_ref / 7).max(2);
    let inv_2sig_ry2 = 1.0 / (2.0 * 0.52_f64.powi(2));
    let inv_2sig_rc2 = 1.0 / (2.0 * 0.095_f64.powi(2));
    for gy in 0..gh {
        for gx in 0..gw {
            let gi = gy * gw + gx;
            if !g_valid[gi] {
                continue;
            }
            let cy = g_shade[gi];
            let ccr = g_cr[gi];
            let ccg = g_cg[gi];
            let mut acc = 0.0_f64;
            let mut wsum = 0.0_f64;
            let mut dy = -rad_ref;
            while dy <= rad_ref {
                let ny = gy as isize + dy;
                if ny >= 0 && ny < gh as isize {
                    let mut dx = -rad_ref;
                    while dx <= rad_ref {
                        let nx = gx as isize + dx;
                        if nx >= 0 && nx < gw as isize {
                            let ni = ny as usize * gw + nx as usize;
                            if g_valid[ni] {
                                let dly = g_shade[ni] - cy;
                                let dc2 =
                                    (g_cr[ni] - ccr).powi(2) + (g_cg[ni] - ccg).powi(2);
                                let wt = (-dly * dly * inv_2sig_ry2 - dc2 * inv_2sig_rc2).exp();
                                acc += g_shade[ni] * wt;
                                wsum += wt;
                            }
                        }
                        dx += step_ref;
                    }
                }
                dy += step_ref;
            }
            if wsum > 1e-9 {
                g_target[gi] = acc / wsum;
            }
        }
    }

    // Compute a ring 75th-percentile luminance baseline on the 1/4-res grid so localized
    // specular glare spikes stand out cleanly (`Y / ring_p75 > 1.35`) while flat two-tone
    // material boundaries (e.g., bright silver top plate next to black body, where >=25% of
    // the ring is still silver) have `Y / ring_p75 ~= 1.0` and suffer zero false darkening.
    let mut g_ring_p75 = vec![0.0_f64; gw * gh];
    let r_in = ((gw.max(gh) as f64) * 0.05).round().clamp(3.0, 8.0) as isize;
    let r_out = ((gw.max(gh) as f64) * 0.12).round().clamp(6.0, 16.0) as isize;
    let r_in2 = r_in * r_in;
    let r_out2 = r_out * r_out;
    let mut ring_vals = Vec::with_capacity(256);
    for gy in 0..gh {
        for gx in 0..gw {
            let gi = gy * gw + gx;
            if !g_valid[gi] {
                continue;
            }
            ring_vals.clear();
            for dy in -r_out..=r_out {
                let ny = gy as isize + dy;
                if ny < 0 || ny >= gh as isize {
                    continue;
                }
                for dx in -r_out..=r_out {
                    let d2 = dx * dx + dy * dy;
                    if d2 < r_in2 || d2 > r_out2 {
                        continue;
                    }
                    let nx = gx as isize + dx;
                    if nx < 0 || nx >= gw as isize {
                        continue;
                    }
                    let ni = ny as usize * gw + nx as usize;
                    if g_valid[ni] {
                        ring_vals.push(g_log_y[ni].exp());
                    }
                }
            }
            g_ring_p75[gi] = if ring_vals.len() >= 8 {
                ring_vals.sort_by(f64::total_cmp);
                percentile_sorted(&ring_vals, 0.75)
            } else {
                g_log_y[gi].exp()
            };
        }
    }

    // Step 3: Joint-bilateral upsample shading ratio back to full resolution + specular glare attenuation.
    let mut out = rgb.clone();
    let mut lumas_after = Vec::with_capacity(fg_count);
    let mut specular_suppressed = 0usize;

    for y in by0..by1 {
        let fy = (y - by0) as f64 / ds as f64;
        let gy0 = (fy.floor() as usize).min(gh - 1);
        let gy1 = (gy0 + 1).min(gh - 1);
        let ty = (fy - gy0 as f64).clamp(0.0, 1.0);
        for x in bx0..bx1 {
            let idx = y * w + x;
            if !fg_mask[idx] {
                continue;
            }
            let c = lin_buf[idx];
            let y_lin = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(0.008);
            let log_y = y_lin.ln();
            let rgb_sum = (c[0] + c[1] + c[2]).max(1e-4);
            let cr = c[0] / rgb_sum;
            let cg = c[1] / rgb_sum;

            let fx = (x - bx0) as f64 / ds as f64;
            let gx0 = (fx.floor() as usize).min(gw - 1);
            let gx1 = (gx0 + 1).min(gw - 1);
            let tx = (fx - gx0 as f64).clamp(0.0, 1.0);

            let taps = [
                (gx0, gy0, (1.0 - tx) * (1.0 - ty)),
                (gx1, gy0, tx * (1.0 - ty)),
                (gx0, gy1, (1.0 - tx) * ty),
                (gx1, gy1, tx * ty),
            ];
            let mut shade_acc = 0.0_f64;
            let mut target_acc = 0.0_f64;
            let mut w_acc = 0.0_f64;
            for (gx, gy, sw) in taps {
                let gi = gy * gw + gx;
                if !g_valid[gi] {
                    continue;
                }
                let dly = g_log_y[gi] - log_y;
                let dc2 = (g_cr[gi] - cr).powi(2) + (g_cg[gi] - cg).powi(2);
                let rw = (-dly * dly * inv_2sig_y2 - dc2 * inv_2sig_c2).exp();
                let wt = sw * rw.max(1e-4);
                shade_acc += g_shade[gi] * wt;
                target_acc += g_target[gi] * wt;
                w_acc += wt;
            }
            let (local_shade_log, target_shade_log) = if w_acc > 1e-9 {
                (shade_acc / w_acc, target_acc / w_acc)
            } else {
                (log_y, log_y)
            };

            let gain = if strength > 1e-4 {
                (strength * (target_shade_log - local_shade_log))
                    .exp()
                    .clamp(0.62, 1.65)
            } else {
                1.0
            };
            let mut dl = [c[0] * gain, c[1] * gain, c[2] * gain];

            // Soft highlight glare roll-off: gently compresses only near-clipped low-saturation
            // glare peaks (`y_after > 0.76`, `y_lin > 0.70`) above the surrounding ring's
            // 75th-percentile luminance, with a strict luminance floor (`knee >= 0.72`, `scale >= 0.75`)
            // so thin silver baseplates and chrome lens rims adjacent to dark leather never blotch.
            if opts.suppress_specular {
                let y_after = 0.2126 * dl[0] + 0.7152 * dl[1] + 0.0722 * dl[2];
                let ring_ref = (g_ring_p75[gy0 * gw + gx0] * gain).max(0.03);
                let ratio = y_after / ring_ref;
                let mx = dl[0].max(dl[1]).max(dl[2]).max(1e-5);
                let mn = dl[0].min(dl[1]).min(dl[2]);
                let sat = (mx - mn) / mx;
                if ratio > 1.38 && sat < 0.28 && y_after > 0.76 && y_lin > 0.70 {
                    let knee = 0.72_f64.max(ring_ref * 1.22);
                    let target_y = (knee + 0.30 * (y_after - knee).max(0.0)).min(y_after);
                    let scale = (target_y / y_after.max(1e-5)).clamp(0.75, 1.0);
                    dl[0] *= scale;
                    dl[1] *= scale;
                    dl[2] *= scale;
                    specular_suppressed += 1;
                }
            }

            let final_y = 0.2126 * dl[0] + 0.7152 * dl[1] + 0.0722 * dl[2];
            lumas_after.push(final_y);
            out.put_pixel(
                x as u32,
                y as u32,
                Rgb([
                    linear_to_srgb_u8(dl[0]),
                    linear_to_srgb_u8(dl[1]),
                    linear_to_srgb_u8(dl[2]),
                ]),
            );
        }
    }

    let std_dev = |vals: &[f64]| -> f64 {
        if vals.len() < 2 {
            return 0.0;
        }
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
        var.sqrt()
    };

    (
        out,
        DelightStats {
            camera_response_inverted: opts.camera_response.is_some(),
            wb_gains_applied: [
                round4(wb_gains[0]),
                round4(wb_gains[1]),
                round4(wb_gains[2]),
            ],
            shading_strength: round3(strength),
            luma_std_before: round4(std_dev(&lumas_before)),
            luma_std_after: round4(std_dev(&lumas_after)),
            specular_pixels_suppressed: specular_suppressed,
            elapsed_ms: t0.elapsed().as_millis() as u64,
        },
    )
}

/// Validate a `jolteon.light_basis.v1` manifest before running NNLS.
///
/// Rejects manifests marked `valid: false`, non-finite scales/metrics, or linearity error above
/// tolerance. Returns `(linearity_checked, warnings)` and explicitly flags legacy manifests that
/// omit `linearity_check_max_err`.
pub fn validate_light_basis_manifest(manifest: &LightBasisManifest) -> Result<(bool, Vec<String>)> {
    if manifest.passes.is_empty() {
        bail!("basis manifest contains 0 light passes");
    }
    if !manifest.linear_scale.is_finite() || manifest.linear_scale <= 0.0 {
        bail!(
            "basis manifest has invalid linear_scale ({}); refusing to solve lighting",
            manifest.linear_scale
        );
    }
    for pass in &manifest.passes {
        if let Some(ps) = pass.linear_scale {
            if !ps.is_finite() || ps <= 0.0 {
                bail!(
                    "basis pass {:?} has invalid linear_scale ({ps}); refusing to solve lighting",
                    pass.id
                );
            }
        }
    }
    if let Some(png_err) = manifest.png16_roundtrip_max_err {
        if !png_err.is_finite() || png_err < 0.0 {
            bail!(
                "basis manifest has invalid png16_roundtrip_max_err ({png_err}); refusing to solve lighting"
            );
        }
    }
    let tolerance = match manifest.linearity_tolerance {
        Some(t) if !t.is_finite() || t <= 0.0 => {
            bail!(
                "basis manifest has invalid linearity_tolerance ({t}); refusing to solve lighting"
            );
        }
        Some(t) => t,
        None => DEFAULT_LIGHT_BASIS_LINEARITY_TOLERANCE,
    };
    if manifest.valid == Some(false) {
        let reason = manifest
            .validation_error
            .as_deref()
            .unwrap_or("renderer marked basis manifest invalid");
        if let Some(err) = manifest.linearity_check_max_err {
            bail!(
                "basis manifest is invalid ({reason}; linearity_check_max_err={err:.6}, tolerance={tolerance:.6}); refusing to solve lighting"
            );
        }
        bail!("basis manifest is invalid ({reason}); refusing to solve lighting");
    }

    let mut warnings = Vec::new();
    let checked = match manifest.linearity_check_max_err {
        Some(err) => {
            if !err.is_finite() || err < 0.0 {
                bail!(
                    "basis manifest has non-finite or negative linearity_check_max_err ({err}); refusing to solve lighting"
                );
            }
            if err > tolerance {
                bail!(
                    "basis manifest failed radiometric additivity check (linearity_check_max_err={err:.6} > tolerance={tolerance:.6}); refusing to solve lighting on non-additive passes"
                );
            }
            if manifest.linearity_checked == Some(false) {
                warnings.push(format!(
                    "basis manifest reports linearity_checked=false (max_err={err:.6}); stochastic/unchecked basis passes may bias solved weights"
                ));
                false
            } else {
                true
            }
        }
        None => {
            warnings.push(
                "legacy or custom basis manifest omits linearity_check_max_err; radiometric additivity was not verified".to_string(),
            );
            false
        }
    };
    Ok((checked, warnings))
}

/// Load an authored prior-weights JSON file (either a flat `{"pass_id": weight}` map
/// or a prior `LightingBasisSolution` containing `weights: [{id, weight}]`).
pub fn load_prior_weights_json(path: &Path) -> Result<BTreeMap<String, f64>> {
    let txt = std::fs::read_to_string(path)
        .with_context(|| format!("reading prior weights {:?}", path))?;
    let val: serde_json::Value = serde_json::from_str(&txt)
        .with_context(|| format!("parsing prior weights JSON {:?}", path))?;
    let mut out = BTreeMap::new();
    if let Some(arr) = val.get("weights").and_then(|v| v.as_array()) {
        for item in arr {
            let Some(id) = item.get("id").and_then(|v| v.as_str()) else {
                continue;
            };
            if let Some(w) = item.get("weight").and_then(|v| v.as_f64()) {
                if w.is_finite() && w >= 0.0 {
                    out.insert(id.to_string(), w);
                }
            }
        }
        return Ok(out);
    }
    if let Some(obj) = val.as_object() {
        for (k, v) in obj {
            if let Some(w) = v.as_f64() {
                if w.is_finite() && w >= 0.0 {
                    out.insert(k.clone(), w);
                }
            }
        }
        return Ok(out);
    }
    bail!(
        "prior weights {:?} must be a JSON object map or LightingBasisSolution",
        path
    );
}

struct LoadedBasisView {
    name: String,
    role: &'static str,
    reference_path: PathBuf,
    basis_manifest_path: PathBuf,
    width: u32,
    height: u32,
    fg_indices: Vec<usize>,
    saturated_basis_mask: Vec<bool>,
    saturated_basis_px: usize,
    ref_aligned: RgbImage,
    registration_used: &'static str,
    camera_resp: Option<CameraResponse>,
    linearity_checked: bool,
    linearity_max_err: Option<f64>,
    /// Per-pass linear RGB buffers keyed by stable pass ID.
    pass_bufs: HashMap<String, Vec<[f64; 3]>>,
    /// Per-pass metadata (`kind`, `direction`) keyed by stable pass ID.
    pass_meta: HashMap<String, (String, Option<[f64; 3]>)>,
    /// Ordered pass IDs as listed in this view's manifest.
    pass_order: Vec<String>,
}

fn load_basis_view(
    input: &LightingViewInput,
    role: &'static str,
    default_camera_resp: Option<&CameraResponse>,
    reg_mode: RegistrationMode,
    warnings: &mut Vec<String>,
) -> Result<LoadedBasisView> {
    let txt = std::fs::read_to_string(&input.basis_manifest_path)
        .with_context(|| format!("reading basis manifest {:?}", input.basis_manifest_path))?;
    let manifest: LightBasisManifest = serde_json::from_str(&txt)
        .with_context(|| format!("parsing basis manifest {:?}", input.basis_manifest_path))?;
    let (linearity_checked, view_warns) = validate_light_basis_manifest(&manifest)?;
    for w in view_warns {
        warnings.push(format!("[{}] {w}", input.name));
    }

    let base_dir = input
        .basis_manifest_path
        .parent()
        .unwrap_or_else(|| Path::new("."));
    let default_linear_scale = manifest.linear_scale;
    let camera_resp = match &input.camera_response_path {
        Some(p) => Some(CameraResponse::load_json(p)?),
        None => default_camera_resp.cloned(),
    };

    let mut pass_bufs: HashMap<String, Vec<[f64; 3]>> = HashMap::with_capacity(manifest.passes.len());
    let mut pass_meta: HashMap<String, (String, Option<[f64; 3]>)> =
        HashMap::with_capacity(manifest.passes.len());
    let mut pass_order: Vec<String> = Vec::with_capacity(manifest.passes.len());
    let mut saturated_basis_mask: Vec<bool> = Vec::new();
    let mut bw = manifest.width;
    let mut bh = manifest.height;

    for pass in &manifest.passes {
        if pass_bufs.contains_key(&pass.id) {
            bail!(
                "view {:?}: duplicate pass id {:?} in {:?}",
                input.name,
                pass.id,
                input.basis_manifest_path
            );
        }
        let (path, is_lin16) = if let Some(rel) = &pass.linear_png16 {
            (base_dir.join(rel), true)
        } else if let Some(rel) = &pass.preview_png {
            (base_dir.join(rel), false)
        } else {
            bail!(
                "view {:?}: basis pass {:?} has neither `linear_png16` nor `preview_png`",
                input.name,
                pass.id
            );
        };
        let pass_scale = pass.linear_scale.unwrap_or(default_linear_scale);
        let dyn_img = image::open(&path).with_context(|| {
            format!(
                "opening basis pass {:?} for view {:?} at {:?}",
                pass.id, input.name, path
            )
        })?;
        bw = dyn_img.width();
        bh = dyn_img.height();
        let n = (bw * bh) as usize;
        if saturated_basis_mask.len() != n {
            saturated_basis_mask.resize(n, false);
        }
        let mut buf = Vec::with_capacity(n);
        if is_lin16 {
            let rgb16 = dyn_img.into_rgb16();
            for (idx, p) in rgb16.pixels().enumerate() {
                if p.0[0] == u16::MAX || p.0[1] == u16::MAX || p.0[2] == u16::MAX {
                    saturated_basis_mask[idx] = true;
                }
                buf.push([
                    (p.0[0] as f64 / 65535.0) * pass_scale,
                    (p.0[1] as f64 / 65535.0) * pass_scale,
                    (p.0[2] as f64 / 65535.0) * pass_scale,
                ]);
            }
        } else {
            let rgb8 = dyn_img.into_rgb8();
            for p in rgb8.pixels() {
                buf.push([
                    srgb_u8_to_linear(p.0[0]),
                    srgb_u8_to_linear(p.0[1]),
                    srgb_u8_to_linear(p.0[2]),
                ]);
            }
        }
        pass_order.push(pass.id.clone());
        pass_meta.insert(pass.id.clone(), (pass.kind.clone(), pass.direction));
        pass_bufs.insert(pass.id.clone(), buf);
    }

    let n_px = (bw * bh) as usize;
    let fg_mask: Vec<bool> = if let Some(rel) = &manifest.foreground_mask_png {
        let mp = base_dir.join(rel);
        let mask_img = image::open(&mp)
            .with_context(|| format!("opening foreground mask {:?}", mp))?
            .resize_exact(bw, bh, image::imageops::FilterType::Nearest)
            .into_luma8();
        mask_img.pixels().map(|p| p.0[0] >= 128).collect()
    } else {
        (0..n_px)
            .map(|i| {
                let mut sum = 0.0;
                for b in pass_bufs.values() {
                    sum += b[i][0] + b[i][1] + b[i][2];
                }
                sum > 1e-4
            })
            .collect()
    };

    let ref_img = image::open(&input.reference_path)
        .with_context(|| format!("opening reference photo {:?}", input.reference_path))?
        .into_rgb8();
    let (ref_aligned, registration_used) =
        register_reference_image(&ref_img, &fg_mask, bw, bh, reg_mode);

    let mut fg_indices = Vec::new();
    for i in 0..n_px {
        if fg_mask[i] {
            fg_indices.push(i);
        }
    }
    if fg_indices.len() < 16 {
        bail!(
            "view {:?}: basis foreground mask has too few pixels ({})",
            input.name,
            fg_indices.len()
        );
    }
    let saturated_basis_px = fg_indices
        .iter()
        .filter(|&&i| saturated_basis_mask.get(i).copied().unwrap_or(false))
        .count();
    if saturated_basis_px == 0 {
        if let Some(reported_clip) = manifest.pass_fg_clipped_pixels.filter(|&c| c > 0) {
            warnings.push(format!(
                "[{}] basis manifest reports {reported_clip} clipped foreground pixels across isolated passes",
                input.name
            ));
        }
    }

    Ok(LoadedBasisView {
        name: input.name.clone(),
        role,
        reference_path: input.reference_path.clone(),
        basis_manifest_path: input.basis_manifest_path.clone(),
        width: bw,
        height: bh,
        fg_indices,
        saturated_basis_mask,
        saturated_basis_px,
        ref_aligned,
        registration_used,
        camera_resp,
        linearity_checked,
        linearity_max_err: manifest.linearity_check_max_err,
        pass_bufs,
        pass_meta,
        pass_order,
    })
}

/// Solve support-aware linear lighting weights across 1+ training camera views (keyed by stable
/// pass ID), preserving authored priors for unobserved lights, supporting hard/soft tied lamp
/// groups, and optionally validating generalization on excluded/held-out views.
pub fn solve_lighting_multiview(opts: &SolveLightingOptions) -> Result<LightingBasisSolution> {
    solve_lighting_multiview_with_locks(opts, &BTreeMap::new())
}

/// Hold selected stable pass IDs at exact gains while fitting the residual. A hard tie
/// propagates a lock to the entire group. Soft ties retain their penalty against a lock.
/// Priors remain the reference baseline for scoring, including on locked passes.
pub fn solve_lighting_multiview_with_locks(
    opts: &SolveLightingOptions,
    locked_passes: &BTreeMap<String, f64>,
) -> Result<LightingBasisSolution> {
    let t0 = std::time::Instant::now();
    if opts.train_views.is_empty() {
        bail!("solve-lighting requires at least one training view");
    }
    if !opts.prior_strength.is_finite() || opts.prior_strength < 0.0 {
        bail!("invalid prior_strength ({}); must be >= 0", opts.prior_strength);
    }
    if !opts.support_threshold.is_finite() || opts.support_threshold < 0.0 {
        bail!(
            "invalid support_threshold ({}); must be >= 0",
            opts.support_threshold
        );
    }
    let (min_w, max_w) = opts.weight_bounds;
    if !min_w.is_finite() || !max_w.is_finite() || min_w < 0.0 || max_w < min_w {
        bail!(
            "invalid weight_bounds ({min_w}, {max_w}); require 0 <= min_w <= max_w"
        );
    }

    let default_camera_resp = match &opts.camera_response_path {
        Some(p) => Some(CameraResponse::load_json(p)?),
        None => None,
    };

    let mut warnings: Vec<String> = Vec::new();
    let mut train_views = Vec::with_capacity(opts.train_views.len());
    for tv in &opts.train_views {
        train_views.push(load_basis_view(
            tv,
            "train",
            default_camera_resp.as_ref(),
            opts.registration,
            &mut warnings,
        )?);
    }
    let mut holdout_views = Vec::with_capacity(opts.holdout_views.len());
    for hv in &opts.holdout_views {
        holdout_views.push(load_basis_view(
            hv,
            "holdout",
            default_camera_resp.as_ref(),
            opts.registration,
            &mut warnings,
        )?);
    }

    // Build canonical pass list keyed by stable pass ID (preserving view 0 order, then appending
    // any additional pass IDs seen in subsequent views stably).
    let mut canonical_ids: Vec<String> = Vec::new();
    let mut id_to_idx: HashMap<String, usize> = HashMap::new();
    let mut kind_by_idx: Vec<String> = Vec::new();
    let mut dir_by_idx: Vec<Option<[f64; 3]>> = Vec::new();
    for v in train_views.iter().chain(holdout_views.iter()) {
        for pid in &v.pass_order {
            if !id_to_idx.contains_key(pid) {
                let idx = canonical_ids.len();
                id_to_idx.insert(pid.clone(), idx);
                canonical_ids.push(pid.clone());
                let (k, d) = v
                    .pass_meta
                    .get(pid)
                    .cloned()
                    .unwrap_or_else(|| ("light".to_string(), None));
                kind_by_idx.push(k);
                dir_by_idx.push(d);
            }
        }
    }
    let m = canonical_ids.len();
    if m == 0 {
        bail!("no light passes found across views");
    }

    // Validate tie groups against canonical pass IDs.
    let mut hard_group_of: Vec<Option<usize>> = vec![None; m];
    let mut tie_group_name_of: Vec<Option<String>> = vec![None; m];
    let mut hard_groups: Vec<(String, Vec<usize>)> = Vec::new();
    let mut soft_groups: Vec<(String, Vec<usize>, f64)> = Vec::new();
    for grp in &opts.tie_groups {
        if grp.members.len() < 2 {
            bail!(
                "tie group {:?} must list at least 2 pass IDs (got {})",
                grp.name,
                grp.members.len()
            );
        }
        let mut idxs = Vec::with_capacity(grp.members.len());
        let mut seen = HashSet::new();
        for mem in &grp.members {
            let Some(&k) = id_to_idx.get(mem) else {
                bail!(
                    "tie group {:?} references unknown pass ID {:?} (available: {:?})",
                    grp.name,
                    mem,
                    canonical_ids
                );
            };
            if seen.insert(k) {
                idxs.push(k);
            }
        }
        if let Some(tau) = grp.strength {
            if !tau.is_finite() || tau <= 0.0 {
                bail!("tie group {:?} has invalid soft strength ({tau})", grp.name);
            }
            for &k in &idxs {
                if tie_group_name_of[k].is_none() {
                    tie_group_name_of[k] = Some(grp.name.clone());
                }
            }
            soft_groups.push((grp.name.clone(), idxs, tau));
        } else {
            let gid = hard_groups.len();
            for &k in &idxs {
                if hard_group_of[k].is_some() {
                    bail!(
                        "pass {:?} belongs to multiple hard tie groups",
                        canonical_ids[k]
                    );
                }
                hard_group_of[k] = Some(gid);
                tie_group_name_of[k] = Some(grp.name.clone());
            }
            hard_groups.push((grp.name.clone(), idxs));
        }
    }

    let mut locked = vec![None; m];
    for (id, &gain) in locked_passes {
        let Some(&k) = id_to_idx.get(id) else {
            bail!("cannot lock unknown pass ID {id:?} (available: {canonical_ids:?})");
        };
        if !gain.is_finite() || !(min_w..=max_w).contains(&gain) {
            bail!("locked gain for {id:?} must be finite and within bounds [{min_w}, {max_w}]");
        }
        locked[k] = Some(gain);
    }
    for (name, members) in &hard_groups {
        if let Some(gain) = members.iter().find_map(|&k| locked[k]) {
            for &k in members {
                if locked[k].is_some_and(|other| other != gain) {
                    bail!("conflicting locked gains in hard tie group {name:?}");
                }
                locked[k] = Some(gain);
            }
        }
    }

    let prior_w: Vec<f64> = canonical_ids
        .iter()
        .map(|id| {
            opts.prior_weights
                .get(id)
                .copied()
                .unwrap_or(1.0)
                .clamp(min_w, max_w)
        })
        .collect();

    // Determine valid fitting pixels per training view and measure per-pass radiometric support.
    let mut support_px = vec![0usize; m];
    let mut nonzero_px = vec![0usize; m];
    let mut peak_linear = vec![0.0_f64; m];
    let mut diag_energy = vec![0.0_f64; m];
    let mut observed_in_views: Vec<Vec<String>> = vec![Vec::new(); m];
    let mut train_fit_indices: Vec<Vec<usize>> = Vec::with_capacity(train_views.len());
    let mut train_targets: Vec<Vec<[f64; 3]>> = Vec::with_capacity(train_views.len());

    for tv in &train_views {
        let unsat_count = tv
            .fg_indices
            .iter()
            .filter(|&&i| {
                let p = tv
                    .ref_aligned
                    .get_pixel((i % tv.width as usize) as u32, (i / tv.width as usize) as u32)
                    .0;
                !tv.saturated_basis_mask.get(i).copied().unwrap_or(false)
                    && p[0] < 252
                    && p[1] < 252
                    && p[2] < 252
            })
            .count();
        let skip_clipped = unsat_count >= 64;
        if tv.saturated_basis_px > 0 {
            if skip_clipped {
                warnings.push(format!(
                    "excluded {} saturated PNG16 basis foreground pixels (u16=65535) from lighting fit [{}]",
                    tv.saturated_basis_px, tv.name
                ));
            } else {
                warnings.push(format!(
                    "detected {} saturated PNG16 basis foreground pixels (u16=65535) in [{}]; too few unsaturated pixels ({unsat_count}) to exclude them",
                    tv.saturated_basis_px, tv.name
                ));
            }
        }

        let mut fit_idxs = Vec::with_capacity(tv.fg_indices.len());
        let mut targets = Vec::with_capacity(tv.fg_indices.len());
        for &i in &tv.fg_indices {
            let x = (i % tv.width as usize) as u32;
            let y = (i / tv.width as usize) as u32;
            let pr = tv.ref_aligned.get_pixel(x, y).0;
            if skip_clipped
                && (tv.saturated_basis_mask.get(i).copied().unwrap_or(false)
                    || pr[0] >= 252
                    || pr[1] >= 252
                    || pr[2] >= 252)
            {
                continue;
            }
            let target = match &tv.camera_resp {
                Some(resp) => resp.invert_srgb_to_linear(pr),
                None => [
                    srgb_u8_to_linear(pr[0]),
                    srgb_u8_to_linear(pr[1]),
                    srgb_u8_to_linear(pr[2]),
                ],
            };
            fit_idxs.push(i);
            targets.push(target);
        }

        for k in 0..m {
            let Some(buf) = tv.pass_bufs.get(&canonical_ids[k]) else {
                continue;
            };
            let mut v_sup = 0usize;
            let mut v_nz = 0usize;
            for &i in &fit_idxs {
                let c = buf[i];
                let mx = c[0].max(c[1]).max(c[2]);
                if mx > 0.0 {
                    v_nz += 1;
                    if mx > peak_linear[k] {
                        peak_linear[k] = mx;
                    }
                    if mx >= opts.support_threshold {
                        v_sup += 1;
                    }
                    diag_energy[k] += c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
                }
            }
            nonzero_px[k] += v_nz;
            support_px[k] += v_sup;
            let view_obs = if opts.min_support_px == 0 {
                v_nz > 0
            } else {
                v_sup >= opts.min_support_px
            };
            if view_obs {
                observed_in_views[k].push(tv.name.clone());
            }
        }
        train_fit_indices.push(fit_idxs);
        train_targets.push(targets);
    }

    // Build active optimization variable mapping:
    // - Each hard tie group collapses its members into one shared variable if group support >= min_support_px.
    // - Soft tie groups keep individual variables; if any member in a soft group is observed, all members
    //   join the active set so soft coupling pulls weakly-seen partners smoothly toward observed partners.
    // - Unobserved untied lights are fixed at their authored prior (`state = "unobserved"`).
    let mut pass_observed = vec![false; m];
    for k in 0..m {
        let obs = if opts.min_support_px == 0 {
            nonzero_px[k] > 0 && diag_energy[k] > 1e-12
        } else {
            support_px[k] >= opts.min_support_px && diag_energy[k] > 1e-12
        };
        pass_observed[k] = obs;
    }
    // A lock or a tie is not evidence that a pass was visible.
    let direct_observed = pass_observed.clone();
    let mut hard_group_observed = vec![false; hard_groups.len()];
    for (gid, (_gname, members)) in hard_groups.iter().enumerate() {
        let g_sup: usize = members.iter().map(|&k| support_px[k]).sum();
        let g_nz: usize = members.iter().map(|&k| nonzero_px[k]).sum();
        let g_e: f64 = members.iter().map(|&k| diag_energy[k]).sum();
        let obs = if opts.min_support_px == 0 {
            g_nz > 0 && g_e > 1e-12
        } else {
            g_sup >= opts.min_support_px && g_e > 1e-12
        };
        hard_group_observed[gid] = obs;
        if obs {
            for &k in members {
                pass_observed[k] = true;
            }
        }
    }
    for (_gname, members, _tau) in &soft_groups {
        if members.iter().any(|&k| pass_observed[k]) {
            for &k in members {
                pass_observed[k] = true;
            }
        }
    }

    let mut pass_to_var: Vec<Option<usize>> = vec![None; m];
    let mut var_prior: Vec<f64> = Vec::new();
    for (gid, (_gname, members)) in hard_groups.iter().enumerate() {
        if hard_group_observed[gid] && locked[members[0]].is_none() {
            let v_idx = var_prior.len();
            let mean_p =
                members.iter().map(|&k| prior_w[k]).sum::<f64>() / members.len().max(1) as f64;
            var_prior.push(mean_p);
            for &k in members {
                pass_to_var[k] = Some(v_idx);
            }
        }
    }
    for k in 0..m {
        if hard_group_of[k].is_some() || locked[k].is_some() {
            continue;
        }
        if pass_observed[k] {
            let v_idx = var_prior.len();
            var_prior.push(prior_w[k]);
            pass_to_var[k] = Some(v_idx);
        }
    }
    let p_vars = var_prior.len();

    // Stack equal-view-weighted normal equations `H u = g` over all training views.
    let mut h_mat = vec![0.0_f64; p_vars * p_vars];
    let mut g_vec = vec![0.0_f64; p_vars];
    let n_train_f = train_views.len().max(1) as f64;

    for (vi, tv) in train_views.iter().enumerate() {
        let fit_idxs = &train_fit_indices[vi];
        let targets = &train_targets[vi];
        if fit_idxs.is_empty() || p_vars == 0 {
            continue;
        }
        let view_scale = 1.0 / (fit_idxs.len() as f64 * n_train_f);
        let pass_slices: Vec<Option<&[[f64; 3]]>> = canonical_ids
            .iter()
            .map(|id| tv.pass_bufs.get(id).map(|v| v.as_slice()))
            .collect();
        let mut var_px = vec![[0.0_f64; 3]; p_vars];
        let mut active_vars_px = Vec::with_capacity(p_vars);

        for (&i, &raw_target) in fit_idxs.iter().zip(targets.iter()) {
            let mut target = raw_target;
            for v in &mut var_px {
                *v = [0.0, 0.0, 0.0];
            }
            for k in 0..m {
                let Some(buf) = pass_slices[k] else {
                    continue;
                };
                let c = buf[i];
                if c[0] == 0.0 && c[1] == 0.0 && c[2] == 0.0 {
                    continue;
                }
                if let Some(va) = pass_to_var[k] {
                    var_px[va][0] += c[0];
                    var_px[va][1] += c[1];
                    var_px[va][2] += c[2];
                } else {
                    // Subtract fixed radiance before the solve so other passes cannot
                    // double-count it. Never clip the signed residual to black.
                    let wp = locked[k].unwrap_or(prior_w[k]);
                    target[0] -= wp * c[0];
                    target[1] -= wp * c[1];
                    target[2] -= wp * c[2];
                }
            }
            active_vars_px.clear();
            for (va, val) in var_px.iter().enumerate() {
                if val[0] != 0.0 || val[1] != 0.0 || val[2] != 0.0 {
                    active_vars_px.push(va);
                }
            }
            for (idx_a, &va) in active_vars_px.iter().enumerate() {
                let ba = var_px[va];
                g_vec[va] +=
                    view_scale * (ba[0] * target[0] + ba[1] * target[1] + ba[2] * target[2]);
                for &vb in &active_vars_px[idx_a..] {
                    let bb = var_px[vb];
                    let dot = view_scale * (ba[0] * bb[0] + ba[1] * bb[1] + ba[2] * bb[2]);
                    h_mat[va * p_vars + vb] += dot;
                    if va != vb {
                        h_mat[vb * p_vars + va] += dot;
                    }
                }
            }
        }
    }

    // Apply tiny numerical ridge for invertibility + user authored prior regularization toward `var_prior`.
    let reg = 1e-8 + opts.prior_strength;
    for a in 0..p_vars {
        h_mat[a * p_vars + a] += reg;
        g_vec[a] += opts.prior_strength * var_prior[a];
    }

    // Apply soft tie-group quadratic coupling `0.5 * tau * sum_{k in G} (w_k - mean_G)^2`.
    for (_gname, members, tau) in &soft_groups {
        let active_m: Vec<usize> = members.iter().filter_map(|&k| pass_to_var[k]).collect();
        let fixed = members.iter().filter_map(|&k| locked[k]);
        let count = active_m.len() + fixed.clone().count();
        if active_m.is_empty() || count < 2 {
            continue;
        }
        let inv_s = 1.0 / count as f64;
        let fixed_rhs = tau * inv_s * fixed.sum::<f64>();
        for (a, &va) in active_m.iter().enumerate() {
            g_vec[va] += fixed_rhs;
            h_mat[va * p_vars + va] += tau * (1.0 - inv_s);
            for (b, &vb) in active_m.iter().enumerate() {
                if a != b {
                    h_mat[va * p_vars + vb] -= tau * inv_s;
                }
            }
        }
    }

    // Solve bounded convex QP via projected Gauss-Seidel.
    let mut u = var_prior.clone();
    for _iter in 0..600 {
        let mut max_delta = 0.0_f64;
        for a in 0..p_vars {
            let diag = h_mat[a * p_vars + a];
            if diag <= 1e-15 {
                u[a] = var_prior[a].clamp(min_w, max_w);
                continue;
            }
            let mut rhs = g_vec[a];
            for b in 0..p_vars {
                if b != a {
                    rhs -= h_mat[a * p_vars + b] * u[b];
                }
            }
            let next = (rhs / diag).clamp(min_w, max_w);
            max_delta = max_delta.max((next - u[a]).abs());
            u[a] = next;
        }
        if max_delta < 1e-8 {
            break;
        }
    }

    // Map solved variables back to canonical pass weights & explicit states.
    let mut w = vec![0.0_f64; m];
    let mut states = Vec::with_capacity(m);
    let mut unobserved_lights = 0usize;
    let mut measured_zero_lights = 0usize;
    for k in 0..m {
        if let Some(gain) = locked[k] {
            w[k] = gain;
            states.push("locked".to_string());
        } else if let Some(va) = pass_to_var[k] {
            w[k] = u[va];
            let st = if w[k] <= 1e-3 && min_w <= 1e-3 {
                measured_zero_lights += 1;
                "measured_zero"
            } else if tie_group_name_of[k].is_some() {
                "tied_fitted"
            } else {
                "fitted"
            };
            states.push(st.to_string());
        } else {
            w[k] = prior_w[k];
            unobserved_lights += 1;
            states.push("unobserved".to_string());
        }
    }

    // Score every training and holdout view under unit/prior weights vs solved weights.
    let score_view = |v: &LoadedBasisView| -> (ViewLightingScore, RgbImage, RgbImage, RgbImage) {
        let render_combo = |weights: &[f64]| -> RgbImage {
            let mut out = RgbImage::from_pixel(v.width, v.height, Rgb([242, 245, 249]));
            let pass_slices: Vec<Option<&[[f64; 3]]>> = canonical_ids
                .iter()
                .map(|id| v.pass_bufs.get(id).map(|b| b.as_slice()))
                .collect();
            for &i in &v.fg_indices {
                let mut lin = [0.0_f64; 3];
                for (k, &wk) in weights.iter().enumerate() {
                    if let Some(buf) = pass_slices[k] {
                        let bp = buf[i];
                        lin[0] += wk * bp[0];
                        lin[1] += wk * bp[1];
                        lin[2] += wk * bp[2];
                    }
                }
                let mapped = match &v.camera_resp {
                    Some(resp) => resp.apply_linear(lin),
                    None => lin,
                };
                let x = (i % v.width as usize) as u32;
                let y = (i / v.width as usize) as u32;
                out.put_pixel(
                    x,
                    y,
                    Rgb([
                        linear_to_srgb_u8(mapped[0]),
                        linear_to_srgb_u8(mapped[1]),
                        linear_to_srgb_u8(mapped[2]),
                    ]),
                );
            }
            out
        };

        let img_unit = render_combo(&prior_w);
        let img_solved = render_combo(&w);
        let mut ref_masked = RgbImage::from_pixel(v.width, v.height, Rgb([242, 245, 249]));
        let mut de_unit = Vec::with_capacity(v.fg_indices.len());
        let mut de_solved = Vec::with_capacity(v.fg_indices.len());
        for &i in &v.fg_indices {
            let x = (i % v.width as usize) as u32;
            let y = (i / v.width as usize) as u32;
            let pr = v.ref_aligned.get_pixel(x, y).0;
            ref_masked.put_pixel(x, y, Rgb(pr));
            de_unit.push(lab_delta_e76(pr, img_unit.get_pixel(x, y).0));
            de_solved.push(lab_delta_e76(pr, img_solved.get_pixel(x, y).0));
        }
        let mean_u = de_unit.iter().sum::<f64>() / de_unit.len().max(1) as f64;
        let mean_s = de_solved.iter().sum::<f64>() / de_solved.len().max(1) as f64;
        de_solved.sort_by(f64::total_cmp);
        let p95_s = percentile_sorted(&de_solved, 0.95);
        let imp = if mean_u > 1e-6 {
            ((mean_u - mean_s) / mean_u * 100.0).max(-100.0)
        } else {
            0.0
        };
        let score = ViewLightingScore {
            name: v.name.clone(),
            role: v.role.to_string(),
            reference_path: v.reference_path.display().to_string(),
            basis_manifest_path: v.basis_manifest_path.display().to_string(),
            width: v.width,
            height: v.height,
            foreground_px: v.fg_indices.len(),
            saturated_basis_px: v.saturated_basis_px,
            registration_used: v.registration_used.to_string(),
            mean_lab_delta_e_unit: round3(mean_u),
            mean_lab_delta_e_solved: round3(mean_s),
            p95_lab_delta_e_solved: round3(p95_s),
            delta_e_improvement_pct: round3(imp),
        };
        (score, ref_masked, img_unit, img_solved)
    };

    let mut view_scores: Vec<ViewLightingScore> =
        Vec::with_capacity(train_views.len() + holdout_views.len());
    let mut sheet_rows: Vec<(ViewLightingScore, RgbImage, RgbImage, RgbImage)> = Vec::new();
    for tv in &train_views {
        let row = score_view(tv);
        view_scores.push(row.0.clone());
        if opts.out_sheet.is_some() {
            sheet_rows.push(row);
        }
    }
    let mut holdout_scores: Vec<ViewLightingScore> = Vec::with_capacity(holdout_views.len());
    for hv in &holdout_views {
        let row = score_view(hv);
        holdout_scores.push(row.0.clone());
        view_scores.push(row.0.clone());
        if opts.out_sheet.is_some() {
            sheet_rows.push(row);
        }
    }

    // Aggregate training summary metrics.
    let train_scores = &view_scores[..train_views.len()];
    let mean_unit =
        train_scores.iter().map(|s| s.mean_lab_delta_e_unit).sum::<f64>() / train_scores.len() as f64;
    let mean_solved = train_scores
        .iter()
        .map(|s| s.mean_lab_delta_e_solved)
        .sum::<f64>()
        / train_scores.len() as f64;
    let p95_solved = train_scores
        .iter()
        .map(|s| s.p95_lab_delta_e_solved)
        .sum::<f64>()
        / train_scores.len() as f64;
    let improvement_pct = if mean_unit > 1e-6 {
        ((mean_unit - mean_solved) / mean_unit * 100.0).max(-100.0)
    } else {
        0.0
    };

    let holdout_report = if !holdout_scores.is_empty() {
        let hu = holdout_scores
            .iter()
            .map(|s| s.mean_lab_delta_e_unit)
            .sum::<f64>()
            / holdout_scores.len() as f64;
        let hs = holdout_scores
            .iter()
            .map(|s| s.mean_lab_delta_e_solved)
            .sum::<f64>()
            / holdout_scores.len() as f64;
        let himp = if hu > 1e-6 {
            ((hu - hs) / hu * 100.0).max(-100.0)
        } else {
            0.0
        };
        let worst_reg = holdout_scores
            .iter()
            .map(|s| s.mean_lab_delta_e_solved - s.mean_lab_delta_e_unit)
            .fold(f64::NEG_INFINITY, f64::max);
        let limit = opts.max_holdout_regression.unwrap_or(0.0);
        let passed = worst_reg <= limit + 1e-9;
        if !passed {
            warnings.push(format!(
                "holdout validation regressed by {worst_reg:+.3} CIE76 ΔE (limit {limit:+.3})"
            ));
        }
        Some(HoldoutValidationReport {
            holdout_views: holdout_scores.len(),
            mean_lab_delta_e_unit: round3(hu),
            mean_lab_delta_e_solved: round3(hs),
            delta_e_improvement_pct: round3(himp),
            worst_regression_delta_e: round3(worst_reg),
            passed,
        })
    } else {
        None
    };

    // Per-pass radiometric energy share across training foreground pixels.
    let mut pass_energy = vec![0.0_f64; m];
    for tv in &train_views {
        let inv_n = 1.0 / (tv.fg_indices.len().max(1) as f64 * n_train_f);
        for (k, &wk) in w.iter().enumerate() {
            let Some(buf) = tv.pass_bufs.get(&canonical_ids[k]) else {
                continue;
            };
            let mut e = 0.0;
            for &i in &tv.fg_indices {
                let bp = buf[i];
                e += wk * (0.2126 * bp[0] + 0.7152 * bp[1] + 0.0722 * bp[2]);
            }
            pass_energy[k] += e * inv_n;
        }
    }
    let total_e = pass_energy.iter().sum::<f64>().max(1e-9);
    let weights_out: Vec<SolvedLightWeight> = (0..m)
        .map(|k| SolvedLightWeight {
            id: canonical_ids[k].clone(),
            kind: kind_by_idx[k].clone(),
            weight: locked[k].unwrap_or_else(|| round4(w[k])),
            prior_weight: round4(prior_w[k]),
            state: states[k].clone(),
            observed: if locked[k].is_some() {
                direct_observed[k]
            } else {
                pass_observed[k]
            },
            support_px: support_px[k],
            nonzero_px: nonzero_px[k],
            peak_linear: round4(peak_linear[k]),
            tie_group: tie_group_name_of[k].clone(),
            observed_in_views: observed_in_views[k].clone(),
            energy_share_pct: round3((pass_energy[k] / total_e) * 100.0),
            direction: dir_by_idx[k],
        })
        .collect();

    if let Some(sp) = &opts.out_sheet {
        if sheet_rows.len() == 1 {
            let (ref sc, ref r_im, ref u_im, ref s_im) = sheet_rows[0];
            write_lighting_solution_sheet(
                r_im,
                u_im,
                s_im,
                &weights_out,
                sc.mean_lab_delta_e_unit,
                sc.mean_lab_delta_e_solved,
                sp,
            )?;
        } else {
            write_multiview_lighting_sheet(&sheet_rows, &weights_out, holdout_report.as_ref(), sp)?;
        }
    }

    for warn in &warnings {
        eprintln!("WARN [solve-lighting]: {warn}");
    }

    let v0 = &train_views[0];
    let total_fg_px: usize = train_views.iter().map(|v| v.fg_indices.len()).sum();
    let total_sat_px: usize = train_views.iter().map(|v| v.saturated_basis_px).sum();
    let all_checked = train_views
        .iter()
        .chain(holdout_views.iter())
        .all(|v| v.linearity_checked);
    let max_lin_err = train_views
        .iter()
        .chain(holdout_views.iter())
        .filter_map(|v| v.linearity_max_err)
        .fold(None::<f64>, |acc, e| Some(acc.map_or(e, |a| a.max(e))));

    let solution = LightingBasisSolution {
        schema_version: LIGHTING_SOLUTION_SCHEMA.to_string(),
        reference_path: v0.reference_path.display().to_string(),
        basis_manifest_path: v0.basis_manifest_path.display().to_string(),
        width: v0.width,
        height: v0.height,
        foreground_px: total_fg_px,
        saturated_basis_px: total_sat_px,
        weights: weights_out,
        camera_response_used: default_camera_resp,
        mean_lab_delta_e_unit: round3(mean_unit),
        mean_lab_delta_e_solved: round3(mean_solved),
        p95_lab_delta_e_solved: round3(p95_solved),
        delta_e_improvement_pct: round3(improvement_pct),
        basis_linearity_checked: all_checked,
        basis_linearity_max_err: max_lin_err,
        unobserved_lights,
        measured_zero_lights,
        prior_strength: opts.prior_strength,
        registration_used: v0.registration_used.to_string(),
        view_scores,
        holdout: holdout_report.clone(),
        warnings,
        comparison_sheet_path: opts.out_sheet.as_ref().map(|p| p.display().to_string()),
        elapsed_ms: t0.elapsed().as_millis() as u64,
    };

    if let Some(jp) = &opts.out_json {
        if let Some(parent) = jp.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(jp, serde_json::to_string_pretty(&solution)?)
            .with_context(|| format!("writing lighting solution JSON {:?}", jp))?;
    }

    if let (Some(limit), Some(hr)) = (opts.max_holdout_regression, &holdout_report) {
        if !hr.passed {
            bail!(
                "holdout lighting validation failed: worst held-out regression {:+.3} CIE76 ΔE exceeds limit {:+.3}",
                hr.worst_regression_delta_e,
                limit
            );
        }
    }

    Ok(solution)
}

/// Solve non-negative linear lighting weights `w_i >= 0` over isolated unit-intensity
/// light-basis passes (`jolteon.light_basis.v1`) against a single reference photograph.
///
/// Strictly separates scene lighting (`lighting.json`) from PBR albedo and camera response.
pub fn solve_lighting_basis(
    ref_path: &Path,
    basis_manifest_path: &Path,
    camera_response_path: Option<&Path>,
    out_json: Option<&Path>,
    out_sheet: Option<&Path>,
) -> Result<LightingBasisSolution> {
    let view_name = ref_path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("view")
        .to_string();
    let opts = SolveLightingOptions {
        train_views: vec![LightingViewInput {
            name: view_name,
            reference_path: ref_path.to_path_buf(),
            basis_manifest_path: basis_manifest_path.to_path_buf(),
            camera_response_path: None,
        }],
        camera_response_path: camera_response_path.map(Path::to_path_buf),
        out_json: out_json.map(Path::to_path_buf),
        out_sheet: out_sheet.map(Path::to_path_buf),
        ..SolveLightingOptions::default()
    };
    solve_lighting_multiview(&opts)
}

/// Exact box-area downsampler matching `ffmpeg scale=W:H:flags=area` when shrinking,
/// falling back to Catmull-Rom when upscaling.
fn resample_exact_area(src: &RgbImage, dst_w: u32, dst_h: u32) -> RgbImage {
    let (sw, sh) = src.dimensions();
    if sw == dst_w && sh == dst_h {
        return src.clone();
    }
    if sw < dst_w || sh < dst_h {
        return image::imageops::resize(src, dst_w, dst_h, image::imageops::FilterType::CatmullRom);
    }
    let sx = sw as f64 / dst_w as f64;
    let sy = sh as f64 / dst_h as f64;
    RgbImage::from_fn(dst_w, dst_h, |dx, dy| {
        let x0 = dx as f64 * sx;
        let x1 = (dx + 1) as f64 * sx;
        let y0 = dy as f64 * sy;
        let y1 = (dy + 1) as f64 * sy;
        let ix0 = x0.floor() as u32;
        let ix1 = (x1.ceil() as u32).min(sw);
        let iy0 = y0.floor() as u32;
        let iy1 = (y1.ceil() as u32).min(sh);
        let mut acc = [0.0_f64; 3];
        let mut w_sum = 0.0_f64;
        for iy in iy0..iy1 {
            let wy = ((iy + 1) as f64).min(y1) - (iy as f64).max(y0);
            if wy <= 0.0 {
                continue;
            }
            for ix in ix0..ix1 {
                let wx = ((ix + 1) as f64).min(x1) - (ix as f64).max(x0);
                if wx <= 0.0 {
                    continue;
                }
                let w = wx * wy;
                let p = src.get_pixel(ix, iy).0;
                acc[0] += p[0] as f64 * w;
                acc[1] += p[1] as f64 * w;
                acc[2] += p[2] as f64 * w;
                w_sum += w;
            }
        }
        let inv = if w_sum > 0.0 { 1.0 / w_sum } else { 0.0 };
        Rgb([
            (acc[0] * inv).round().clamp(0.0, 255.0) as u8,
            (acc[1] * inv).round().clamp(0.0, 255.0) as u8,
            (acc[2] * inv).round().clamp(0.0, 255.0) as u8,
        ])
    })
}

fn register_reference_image(
    ref_img: &RgbImage,
    fg_mask: &[bool],
    dst_w: u32,
    dst_h: u32,
    mode: RegistrationMode,
) -> (RgbImage, &'static str) {
    let (rw, rh) = ref_img.dimensions();
    if rw == dst_w && rh == dst_h {
        return (ref_img.clone(), "exact");
    }
    match mode {
        RegistrationMode::Exact => (resample_exact_area(ref_img, dst_w, dst_h), "exact"),
        RegistrationMode::Bbox => (align_reference_to_mask(ref_img, fg_mask, dst_w, dst_h), "bbox"),
        RegistrationMode::Auto => {
            let src_ar = rw as f64 / rh.max(1) as f64;
            let dst_ar = dst_w as f64 / dst_h.max(1) as f64;
            let ar_match = ((src_ar - dst_ar).abs() / dst_ar.max(1e-6)) <= 0.025;
            let mut fg_count = 0usize;
            let (mut t_top, mut t_bot, mut t_left, mut t_right) = (false, false, false, false);
            for y in 0..dst_h {
                for x in 0..dst_w {
                    if fg_mask[(y * dst_w + x) as usize] {
                        fg_count += 1;
                        if y == 0 { t_top = true; }
                        if y + 1 == dst_h { t_bot = true; }
                        if x == 0 { t_left = true; }
                        if x + 1 == dst_w { t_right = true; }
                    }
                }
            }
            let edges_touched =
                usize::from(t_top) + usize::from(t_bot) + usize::from(t_left) + usize::from(t_right);
            let fg_frac = fg_count as f64 / (dst_w * dst_h).max(1) as f64;
            if ar_match && (edges_touched >= 2 || fg_frac >= 0.55) {
                (resample_exact_area(ref_img, dst_w, dst_h), "exact")
            } else {
                (align_reference_to_mask(ref_img, fg_mask, dst_w, dst_h), "bbox")
            }
        }
    }
}

fn align_reference_to_mask(ref_img: &RgbImage, fg_mask: &[bool], dst_w: u32, dst_h: u32) -> RgbImage {
    let (rw, rh) = ref_img.dimensions();
    if rw == dst_w && rh == dst_h {
        return ref_img.clone();
    }
    // Find foreground bbox of basis mask and map reference foreground bbox onto it uniformly.
    let mut mx0 = dst_w;
    let mut my0 = dst_h;
    let mut mx1 = 0u32;
    let mut my1 = 0u32;
    for y in 0..dst_h {
        for x in 0..dst_w {
            if fg_mask[(y * dst_w + x) as usize] {
                mx0 = mx0.min(x);
                my0 = my0.min(y);
                mx1 = mx1.max(x + 1);
                my1 = my1.max(y + 1);
            }
        }
    }
    if mx0 >= mx1 || my0 >= my1 {
        return image::imageops::resize(ref_img, dst_w, dst_h, image::imageops::FilterType::CatmullRom);
    }
    // Extract reference foreground bbox via simple border background distance.
    let bg = *ref_img.get_pixel(0, 0);
    let mut rx0 = rw;
    let mut ry0 = rh;
    let mut rx1 = 0u32;
    let mut ry1 = 0u32;
    for y in 0..rh {
        for x in 0..rw {
            let p = ref_img.get_pixel(x, y).0;
            let d = (p[0].abs_diff(bg.0[0]) as u32)
                + (p[1].abs_diff(bg.0[1]) as u32)
                + (p[2].abs_diff(bg.0[2]) as u32);
            if d > 36 {
                rx0 = rx0.min(x);
                ry0 = ry0.min(y);
                rx1 = rx1.max(x + 1);
                ry1 = ry1.max(y + 1);
            }
        }
    }
    if rx0 >= rx1 || ry0 >= ry1 {
        return image::imageops::resize(ref_img, dst_w, dst_h, image::imageops::FilterType::CatmullRom);
    }
    let sub = image::imageops::crop_imm(ref_img, rx0, ry0, rx1 - rx0, ry1 - ry0).to_image();
    let resized = image::imageops::resize(
        &sub,
        (mx1 - mx0).max(1),
        (my1 - my0).max(1),
        image::imageops::FilterType::CatmullRom,
    );
    let mut out = RgbImage::from_pixel(dst_w, dst_h, bg);
    image::imageops::overlay(&mut out, &resized, mx0 as i64, my0 as i64);
    out
}

fn write_lighting_solution_sheet(
    ref_rgb: &RgbImage,
    unit_rgb: &RgbImage,
    solved_rgb: &RgbImage,
    weights: &[SolvedLightWeight],
    de_unit: f64,
    de_solved: f64,
    out_path: &Path,
) -> Result<()> {
    const TILE: u32 = 480;
    const PAD: u32 = 16;
    const HDR_H: u32 = 62;
    const SUB_H: u32 = 30;
    let w = PAD * 4 + TILE * 3;
    let h = HDR_H + PAD + SUB_H + TILE + PAD;
    let mut sheet = RgbImage::from_pixel(w, h, Rgb([16, 20, 27]));

    let w_str: String = weights
        .iter()
        .map(|lw| format!("{}={:.2}", lw.id.to_ascii_uppercase(), lw.weight))
        .collect::<Vec<_>>()
        .join(" ");
    let title = format!("LINEAR LIGHT-BASIS SOLVER | {}", w_str);
    draw_text(&mut sheet, PAD, 14, &title, 2, Rgb([238, 244, 250]));
    let sub = format!(
        "LAB DE: UNIT={:.2} -> SOLVED={:.2} | NON-NEGATIVE LINEAR WEIGHTS OVER ISOLATED LIGHT PASSES",
        de_unit, de_solved
    );
    draw_text(&mut sheet, PAD, 38, &sub, 1, Rgb([155, 180, 205]));

    let panels = [
        (ref_rgb, "1. REFERENCE PHOTO"),
        (unit_rgb, &format!("2. UNIT BASIS (DE={:.1})", de_unit)),
        (
            solved_rgb,
            &format!("3. SOLVED LIGHTING (DE={:.1})", de_solved),
        ),
    ];
    for (idx, (img, label)) in panels.iter().enumerate() {
        let x0 = PAD + idx as u32 * (TILE + PAD);
        let y0 = HDR_H + PAD;
        for yy in y0..y0 + SUB_H {
            for xx in x0..x0 + TILE {
                sheet.put_pixel(xx, yy, Rgb([26, 33, 44]));
            }
        }
        draw_text(&mut sheet, x0 + 8, y0 + 8, label, 2, Rgb([232, 240, 248]));
        let rz = image::imageops::resize(*img, TILE, TILE, image::imageops::FilterType::CatmullRom);
        for yy in 0..TILE {
            for xx in 0..TILE {
                sheet.put_pixel(x0 + xx, y0 + SUB_H + yy, *rz.get_pixel(xx, yy));
            }
        }
    }

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    sheet
        .save(out_path)
        .with_context(|| format!("saving lighting basis sheet {:?}", out_path))?;
    Ok(())
}

fn write_multiview_lighting_sheet(
    rows: &[(ViewLightingScore, RgbImage, RgbImage, RgbImage)],
    weights: &[SolvedLightWeight],
    holdout: Option<&HoldoutValidationReport>,
    out_path: &Path,
) -> Result<()> {
    const TILE_W: u32 = 480;
    const PAD: u32 = 16;
    const HDR_H: u32 = 64;
    const SUB_H: u32 = 28;
    let tile_h: u32 = rows
        .first()
        .map(|(_, im, _, _)| {
            let (iw, ih) = im.dimensions();
            ((TILE_W as f64 * ih as f64 / iw.max(1) as f64).round() as u32).clamp(240, 480)
        })
        .unwrap_or(320);
    let w = PAD * 4 + TILE_W * 3;
    let row_h = SUB_H + tile_h + PAD;
    let h = HDR_H + PAD + row_h * rows.len().max(1) as u32;
    let mut sheet = RgbImage::from_pixel(w, h, Rgb([16, 20, 27]));

    let n_unobs = weights.iter().filter(|lw| !lw.observed).count();
    let n_zero = weights.iter().filter(|lw| lw.state == "measured_zero").count();
    let title = if let Some(hr) = holdout {
        format!(
            "MULTI-VIEW LIGHTING FIT | HOLDOUT={} DE {:.2}->{:.2} ({}) | UNOBS={} ZERO={}",
            hr.holdout_views,
            hr.mean_lab_delta_e_unit,
            hr.mean_lab_delta_e_solved,
            if hr.passed { "PASS" } else { "REGRESS" },
            n_unobs,
            n_zero
        )
    } else {
        format!(
            "MULTI-VIEW LIGHTING FIT | VIEWS={} | UNOBS={} ZERO={}",
            rows.len(),
            n_unobs,
            n_zero
        )
    };
    draw_text(&mut sheet, PAD, 14, &title, 2, Rgb([238, 244, 250]));
    let summary_w: String = weights
        .iter()
        .take(10)
        .map(|lw| format!("{}={:.2}", lw.id.to_ascii_uppercase(), lw.weight))
        .collect::<Vec<_>>()
        .join(" ");
    draw_text(&mut sheet, PAD, 40, &summary_w, 1, Rgb([155, 180, 205]));

    for (r_idx, (sc, ref_im, unit_im, solved_im)) in rows.iter().enumerate() {
        let y0 = HDR_H + PAD + r_idx as u32 * row_h;
        let role_tag = sc.role.to_ascii_uppercase();
        let name_up = sc.name.to_ascii_uppercase();
        let panels = [
            (ref_im, format!("[{role_tag}] {name_up} REF")),
            (unit_im, format!("UNIT DE={:.2}", sc.mean_lab_delta_e_unit)),
            (
                solved_im,
                format!(
                    "SOLVED DE={:.2} ({:+.1}%)",
                    sc.mean_lab_delta_e_solved, sc.delta_e_improvement_pct
                ),
            ),
        ];
        for (c_idx, (img, label)) in panels.iter().enumerate() {
            let x0 = PAD + c_idx as u32 * (TILE_W + PAD);
            let hdr_col = if sc.role == "holdout" {
                Rgb([42, 30, 52])
            } else {
                Rgb([26, 33, 44])
            };
            for yy in y0..y0 + SUB_H {
                for xx in x0..x0 + TILE_W {
                    sheet.put_pixel(xx, yy, hdr_col);
                }
            }
            draw_text(&mut sheet, x0 + 8, y0 + 8, label, 2, Rgb([232, 240, 248]));
            let rz = image::imageops::resize(
                *img,
                TILE_W,
                tile_h,
                image::imageops::FilterType::CatmullRom,
            );
            for yy in 0..tile_h {
                for xx in 0..TILE_W {
                    sheet.put_pixel(x0 + xx, y0 + SUB_H + yy, *rz.get_pixel(xx, yy));
                }
            }
        }
    }

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    sheet
        .save(out_path)
        .with_context(|| format!("saving multi-view lighting sheet {:?}", out_path))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_response_roundtrips_linear_and_recovers_synthetic_exposure_wb_and_gamma() {
        let true_resp = CameraResponse {
            exposure_ev: -0.65,
            wb_gain: normalize_wb_gains([1.24, 1.0, 0.80]),
            gamma: 1.15,
            toe: 0.012,
            shoulder: 0.18,
        };
        // Exact analytical forward -> inverse roundtrip inside non-clipped dynamic range.
        for &rgb in &[[48u8, 64, 92], [180, 140, 96], [210, 210, 206]] {
            let lin = [
                srgb_u8_to_linear(rgb[0]),
                srgb_u8_to_linear(rgb[1]),
                srgb_u8_to_linear(rgb[2]),
            ];
            let fwd = true_resp.apply_linear(lin);
            let inv = true_resp.invert_linear(fwd);
            for c in 0..3 {
                assert!(
                    (inv[c] - lin[c]).abs() < 1e-4,
                    "roundtrip drift on ch {c}: {} vs {}",
                    inv[c],
                    lin[c]
                );
            }
        }

        // Synthetic 2-panel object with varied colors + gradients; transform candidate by true_resp.
        let dir = std::env::temp_dir().join(format!("bd-lookdev-fit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cand_p = dir.join("cand.png");
        let ref_p = dir.join("ref.png");
        let json_p = dir.join("camera_response.json");
        let sheet_p = dir.join("calib_sheet.png");

        let cand = RgbImage::from_fn(256, 256, |x, y| {
            if (40..216).contains(&x) && (40..216).contains(&y) {
                let fx = (x - 40) as f64 / 176.0;
                let fy = (y - 40) as f64 / 176.0;
                if y < 128 {
                    let r = (70.0 + fx * 130.0) as u8;
                    let g = (80.0 + fy * 110.0) as u8;
                    let b = (95.0 + (1.0 - fx) * 110.0) as u8;
                    Rgb([r, g, b])
                } else {
                    let v = (52.0 + fx * 155.0) as u8;
                    Rgb([v, (v as f64 * 0.85) as u8, (v as f64 * 0.72) as u8])
                }
            } else {
                Rgb([246, 246, 246])
            }
        });
        let fg: Vec<bool> = (0..256 * 256)
            .map(|i| {
                let x = i % 256;
                let y = i / 256;
                (40..216).contains(&x) && (40..216).contains(&y)
            })
            .collect();
        let ref_img = true_resp.apply_to_image(&cand, Some(&fg));
        cand.save(&cand_p).unwrap();
        ref_img.save(&ref_p).unwrap();

        let rep =
            fit_camera_response(&ref_p, &cand_p, 256, Some(&json_p), Some(&sheet_p)).unwrap();
        assert!(
            rep.mean_lab_delta_e_before > 8.0,
            "expected large initial shift, got {}",
            rep.mean_lab_delta_e_before
        );
        assert!(
            rep.mean_lab_delta_e_after < 1.5,
            "expected tight camera fit < 1.5 dE, got {} (resp={:?})",
            rep.mean_lab_delta_e_after,
            rep.response
        );
        assert_eq!(rep.wb_cast_label, "warm");
        let reloaded = CameraResponse::load_json(&json_p).unwrap();
        assert!((reloaded.exposure_ev - rep.response.exposure_ev).abs() < 1e-6);
        let sheet_im = image::open(&sheet_p).unwrap();
        assert!(sheet_im.width() >= 1920);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn delight_flattens_directional_shading_without_haloing_material_boundary() {
        // Two-material plate (left = slate blue, right = charcoal black) under strong left->right
        // directional lighting gradient plus a white specular hotspot on the slate side.
        let w = 240usize;
        let h = 180usize;
        let mut fg = vec![false; w * h];
        let img = RgbImage::from_fn(w as u32, h as u32, |x, y| {
            let xi = x as usize;
            let yi = y as usize;
            if (20..220).contains(&xi) && (20..160).contains(&yi) {
                fg[yi * w + xi] = true;
                let u = (xi - 20) as f64 / 200.0;
                // Strong directional light gradient: bright on left (1.42x), dim on right (0.58x)
                let shade = 1.42 - 0.84 * u;
                // Warm light cast + two distinct materials split cleanly at x = 140,
                // plus a thin bright silver trim strip (y=146..158) adjacent to the dark panel
                // to guard against dark-neighbor glare-fill blotches.
                let base_lin = if yi >= 146 {
                    [0.78, 0.78, 0.78] // thin bright silver baseplate strip
                } else if xi < 140 {
                    [0.14, 0.24, 0.42] // slate blue
                } else {
                    [0.06, 0.06, 0.065] // charcoal dark panel
                };
                let mut r = base_lin[0] * shade * 1.12;
                let mut g = base_lin[1] * shade;
                let mut b = base_lin[2] * shade * 0.88;
                // Localized near-clipped specular glare blob at (75, 90)
                let d2 = ((xi as f64 - 75.0).powi(2) + (yi as f64 - 90.0).powi(2)) / 36.0;
                if d2 < 2.5 {
                    let spec = 0.85 * (-d2).exp();
                    r += spec;
                    g += spec;
                    b += spec;
                }
                Rgb([
                    linear_to_srgb_u8(r),
                    linear_to_srgb_u8(g),
                    linear_to_srgb_u8(b),
                ])
            } else {
                Rgb([245, 245, 245])
            }
        });

        let (delighted, stats) = delight_photo_rgb(&img, &fg, [20, 20, 220, 160], &DelightOptions::default());

        // Measure shading flatness across the slate-blue panel (x=35..130, avoiding glare center).
        let panel_std = |im: &RgbImage| -> f64 {
            let mut vals = Vec::new();
            for y in 30..65u32 {
                for x in 32..132u32 {
                    let p = im.get_pixel(x, y).0;
                    let l = 0.2126 * srgb_u8_to_linear(p[0])
                        + 0.7152 * srgb_u8_to_linear(p[1])
                        + 0.0722 * srgb_u8_to_linear(p[2]);
                    vals.push(l);
                }
            }
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            (vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64).sqrt()
        };
        let std_raw = panel_std(&img);
        let std_del = panel_std(&delighted);
        assert!(
            std_del < std_raw * 0.65,
            "expected directional gradient variance reduced >35%: raw={std_raw:.4} delighted={std_del:.4}"
        );
        assert!(
            stats.specular_pixels_suppressed > 0,
            "expected specular glare hotspot suppression"
        );

        // Verify zero boundary halo: charcoal side right next to x=140 seam stays dark, slate side stays blue!
        let dark_near_seam = delighted.get_pixel(143, 50).0;
        let dark_far = delighted.get_pixel(195, 50).0;
        assert!(
            (dark_near_seam[0] as i32 - dark_far[0] as i32).abs() <= 22,
            "unexpected bright halo on dark side near seam: near={dark_near_seam:?} far={dark_far:?}"
        );
        let slate_near_seam = delighted.get_pixel(136, 50).0;
        assert!(
            slate_near_seam[2] > slate_near_seam[0] + 15,
            "expected slate-blue chromaticity preserved near seam, got {slate_near_seam:?}"
        );
        // Thin bright silver baseplate strip adjacent to charcoal panel must NEVER blotch dark!
        let silver_trim = delighted.get_pixel(170, 152).0;
        assert!(
            silver_trim[0] >= 185 && silver_trim[1] >= 185 && silver_trim[2] >= 185,
            "thin silver trim adjacent to dark panel must stay bright silver, got {silver_trim:?}"
        );
    }

    #[test]
    fn solve_lighting_basis_recovers_non_negative_weights_from_linear_png16_passes() {
        use image::{GrayImage, ImageBuffer, Luma, Rgb};

        let dir = std::env::temp_dir().join(format!("bd-light-basis-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let sz = 128u32;
        let linear_scale = 4.0_f64;
        let true_w = [1.85_f64, 0.35, 0.90, 0.40]; // key, fill, rim, env

        let mut pass_lin = vec![vec![[0.0_f64; 3]; (sz * sz) as usize]; 4];
        let mut mask = GrayImage::from_pixel(sz, sz, Luma([0]));
        for y in 20..108u32 {
            for x in 20..108u32 {
                let u = (x as f64 - 64.0) / 44.0;
                let v = (y as f64 - 64.0) / 44.0;
                let r2 = u * u + v * v;
                if r2 > 0.95 {
                    continue;
                }
                let nz = (1.0 - r2).max(0.0).sqrt();
                mask.put_pixel(x, y, Luma([255]));
                let idx = (y * sz + x) as usize;
                let albedo = [0.24, 0.36, 0.52];
                // 4 linearly independent directional/ambient shading lobes on a sphere:
                let key = (0.7 * u + 0.5 * (-v) + 0.5 * nz).max(0.0);
                let fill = (-0.75 * u + 0.35 * nz).max(0.0);
                let rim = ((1.0 - nz).powf(2.0) * (-v + 0.5).max(0.0)).max(0.0);
                let env = 0.25 + 0.15 * nz;
                let lobes = [key * 0.45, fill * 0.45, rim * 0.65, env];
                for (k, &lobe) in lobes.iter().enumerate() {
                    pass_lin[k][idx] = [albedo[0] * lobe, albedo[1] * lobe, albedo[2] * lobe];
                }
            }
        }
        mask.save(dir.join("basis_mask.png")).unwrap();

        let names = ["key", "fill", "rim", "env"];
        let mut passes_json = Vec::new();
        for (k, &name) in names.iter().enumerate() {
            let fname = format!("basis_{name}_lin16.png");
            let im16: ImageBuffer<Rgb<u16>, Vec<u16>> = ImageBuffer::from_fn(sz, sz, |x, y| {
                let c = pass_lin[k][(y * sz + x) as usize];
                Rgb([
                    ((c[0] / linear_scale).clamp(0.0, 1.0) * 65535.0).round() as u16,
                    ((c[1] / linear_scale).clamp(0.0, 1.0) * 65535.0).round() as u16,
                    ((c[2] / linear_scale).clamp(0.0, 1.0) * 65535.0).round() as u16,
                ])
            });
            im16.save(dir.join(&fname)).unwrap();
            passes_json.push(BasisPassEntry {
                id: name.to_string(),
                kind: if k == 3 { "env_dome" } else { "area_light" }.to_string(),
                linear_png16: Some(fname),
                preview_png: None,
                exr: None,
                linear_scale: Some(linear_scale),
                fg_peak_linear: None,
                fg_clipped_pixels: Some(0),
                unit_intensity: 1.0,
                color_linear: Some([1.0, 1.0, 1.0]),
                direction: None,
            });
        }

        // Synthesize ground-truth reference photo from weighted linear sum.
        let ref_img = RgbImage::from_fn(sz, sz, |x, y| {
            let idx = (y * sz + x) as usize;
            if mask.get_pixel(x, y).0[0] == 0 {
                return Rgb([242, 245, 249]);
            }
            let mut lin = [0.0_f64; 3];
            for k in 0..4 {
                lin[0] += true_w[k] * pass_lin[k][idx][0];
                lin[1] += true_w[k] * pass_lin[k][idx][1];
                lin[2] += true_w[k] * pass_lin[k][idx][2];
            }
            Rgb([
                linear_to_srgb_u8(lin[0]),
                linear_to_srgb_u8(lin[1]),
                linear_to_srgb_u8(lin[2]),
            ])
        });
        let ref_p = dir.join("ref.png");
        ref_img.save(&ref_p).unwrap();

        let manifest = LightBasisManifest {
            schema_version: "jolteon.light_basis.v1".to_string(),
            valid: Some(true),
            linearity_checked: Some(true),
            linearity_tolerance: Some(DEFAULT_LIGHT_BASIS_LINEARITY_TOLERANCE),
            validation_error: None,
            width: sz,
            height: sz,
            linear_scale,
            per_pass_linear_scale: Some(true),
            fg_peak_linear: None,
            combined_fg_clipped_pixels: Some(0),
            pass_fg_clipped_pixels: Some(0),
            passes: passes_json,
            foreground_mask_png: Some("basis_mask.png".to_string()),
            linearity_check_max_err: Some(0.0001),
            png16_roundtrip_max_err: Some(0.0002),
        };
        let manifest_p = dir.join("basis_manifest.json");
        std::fs::write(&manifest_p, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();

        let out_json = dir.join("lighting.json");
        let out_sheet = dir.join("lighting_fit.png");
        let sol = solve_lighting_basis(&ref_p, &manifest_p, None, Some(&out_json), Some(&out_sheet))
            .unwrap();
        assert!(sol.basis_linearity_checked);
        assert!(sol.warnings.is_empty());
        for (k, &tw) in true_w.iter().enumerate() {
            let got = sol.weights[k].weight;
            assert!(
                (got - tw).abs() < 0.04,
                "light {} weight mismatch: got {got:.4}, expected {tw:.4}",
                sol.weights[k].id
            );
        }
        assert!(
            sol.mean_lab_delta_e_solved < 0.6,
            "expected near-zero solved dE, got {}",
            sol.mean_lab_delta_e_solved
        );
        assert!(image::open(&out_sheet).unwrap().width() >= 1440);

        // Failed manifest (exceeds tolerance, legacy schema without `valid`) must be rejected.
        let mut failed_legacy = manifest.clone();
        failed_legacy.valid = None;
        failed_legacy.linearity_checked = None;
        failed_legacy.linearity_tolerance = None;
        failed_legacy.linearity_check_max_err = Some(2.490647);
        let failed_legacy_p = dir.join("failed_legacy.json");
        std::fs::write(
            &failed_legacy_p,
            serde_json::to_string_pretty(&failed_legacy).unwrap(),
        )
        .unwrap();
        let err = solve_lighting_basis(&ref_p, &failed_legacy_p, None, None, None)
            .expect_err("over-tolerance basis manifest must fail");
        assert!(err.to_string().contains("additivity"), "unexpected err: {err}");

        // Manifest explicitly marked `valid: false` must be rejected even if error is small.
        let mut invalid_flag = manifest.clone();
        invalid_flag.valid = Some(false);
        invalid_flag.validation_error = Some("linearity check failed".to_string());
        let invalid_flag_p = dir.join("invalid_flag.json");
        std::fs::write(
            &invalid_flag_p,
            serde_json::to_string_pretty(&invalid_flag).unwrap(),
        )
        .unwrap();
        let err = solve_lighting_basis(&ref_p, &invalid_flag_p, None, None, None)
            .expect_err("valid=false manifest must fail");
        assert!(err.to_string().contains("invalid"), "unexpected err: {err}");

        // Non-finite error must be rejected by validator.
        let mut nan_manifest = manifest.clone();
        nan_manifest.linearity_check_max_err = Some(f64::NAN);
        assert!(validate_light_basis_manifest(&nan_manifest).is_err());

        // Older manifest omitting `linearity_check_max_err` succeeds with explicit warning & checked=false.
        let mut unchecked_legacy = manifest.clone();
        unchecked_legacy.valid = None;
        unchecked_legacy.linearity_checked = None;
        unchecked_legacy.linearity_tolerance = None;
        unchecked_legacy.linearity_check_max_err = None;
        let unchecked_p = dir.join("unchecked_legacy.json");
        std::fs::write(
            &unchecked_p,
            serde_json::to_string_pretty(&unchecked_legacy).unwrap(),
        )
        .unwrap();
        let sol_legacy = solve_lighting_basis(&ref_p, &unchecked_p, None, None, None).unwrap();
        assert!(!sol_legacy.basis_linearity_checked);
        assert!(
            sol_legacy
                .warnings
                .iter()
                .any(|w| w.contains("omits linearity_check_max_err")),
            "expected unchecked legacy warning, got {:?}",
            sol_legacy.warnings
        );

        // Per-pass linear_scale (dim 0.5 vs bright 16.0) decodes accurately, and saturated u16=65535
        // basis pixels are excluded with an explicit count and warning.
        let mut mixed_manifest = manifest.clone();
        mixed_manifest.linear_scale = 16.0;
        let per_scales = [16.0_f64, 1.0, 2.0, 0.5];
        for (k, &ps) in per_scales.iter().enumerate() {
            let fname = format!("basis_mixed_{k}_lin16.png");
            let im16: ImageBuffer<Rgb<u16>, Vec<u16>> = ImageBuffer::from_fn(sz, sz, |x, y| {
                // Inject 25 saturated foreground pixels on pass 0 to verify exclusion & warning.
                if k == 0 && (60..65).contains(&x) && (60..65).contains(&y) {
                    return Rgb([u16::MAX, u16::MAX, u16::MAX]);
                }
                let c = pass_lin[k][(y * sz + x) as usize];
                Rgb([
                    ((c[0] / ps).clamp(0.0, 1.0) * 65535.0).round() as u16,
                    ((c[1] / ps).clamp(0.0, 1.0) * 65535.0).round() as u16,
                    ((c[2] / ps).clamp(0.0, 1.0) * 65535.0).round() as u16,
                ])
            });
            im16.save(dir.join(&fname)).unwrap();
            mixed_manifest.passes[k].linear_png16 = Some(fname);
            mixed_manifest.passes[k].linear_scale = Some(ps);
        }
        let mixed_p = dir.join("mixed_scale_manifest.json");
        std::fs::write(
            &mixed_p,
            serde_json::to_string_pretty(&mixed_manifest).unwrap(),
        )
        .unwrap();
        let sol_mixed = solve_lighting_basis(&ref_p, &mixed_p, None, None, None).unwrap();
        assert_eq!(sol_mixed.saturated_basis_px, 25);
        assert!(
            sol_mixed.warnings.iter().any(|w| w.contains("excluded 25 saturated PNG16")),
            "expected saturation exclusion warning, got {:?}",
            sol_mixed.warnings
        );
        for (k, &tw) in true_w.iter().enumerate() {
            let got = sol_mixed.weights[k].weight;
            assert!(
                (got - tw).abs() < 0.06,
                "mixed-scale light {} mismatch: got {got:.4}, expected {tw:.4}",
                sol_mixed.weights[k].id
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn solve_lighting_multiview_preserves_unobserved_priors_ties_groups_and_validates_holdout() {
        use image::{GrayImage, ImageBuffer, Luma, Rgb};

        let dir = std::env::temp_dir().join(format!("bd-mv-light-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sz = 96u32;
        let scale = 4.0_f64;

        // 5 lights:
        // - env (visible in all views, true=0.60)
        // - head_l, head_r (paired headlights: true=1.80 each; in view_a head_l is visible & head_r is weak/occluded; in holdout both are visible!)
        // - rear_l (unobserved in train views -> MUST preserve authored prior 1.0, state="unobserved", NEVER zeroed! visible in holdout with true=1.0)
        // - beacon (visible in train view_b with true=0.0 -> MUST solve to "measured_zero", distinct from "unobserved"!)
        let ids_v0 = ["env", "head_l", "head_r", "rear_l", "beacon"];
        // Deliberately shuffle pass order in view_b & holdout to verify matching strictly by pass ID!
        let ids_v1 = ["beacon", "rear_l", "head_r", "env", "head_l"];
        let true_w = [0.60_f64, 1.80, 1.80, 1.00, 0.00];

        let make_view = |name: &str, order: &[&str], vis_mask: [bool; 5], lobe_phase: f64| -> (PathBuf, PathBuf) {
            let vdir = dir.join(name);
            std::fs::create_dir_all(&vdir).unwrap();
            let mut mask = GrayImage::from_pixel(sz, sz, Luma([0]));
            let mut bufs = vec![vec![[0.0_f64; 3]; (sz * sz) as usize]; 5];
            for y in 0..sz {
                for x in 0..sz {
                    // Full-frame mask (touches all borders -> Auto picks exact registration).
                    mask.put_pixel(x, y, Luma([255]));
                    let idx = (y * sz + x) as usize;
                    let u = x as f64 / sz as f64;
                    let v = y as f64 / sz as f64;
                    let patterns = [
                        0.28 + 0.08 * v,                                             // env
                        if vis_mask[1] { (0.65 * (1.0 - u) * (1.0 - 0.3 * v + lobe_phase * 0.1)).max(0.0) } else { 0.0 }, // head_l
                        if vis_mask[2] { (0.65 * u * (1.0 - 0.3 * v)).max(0.0) } else { 0.0 }, // head_r
                        if vis_mask[3] { (0.55 * (1.0 - (u - 0.5).abs() * 2.0).max(0.0) * v).max(0.0) } else { 0.0 }, // rear_l
                        if vis_mask[4] { (0.50 * (u * (1.0 - u) * 4.0) * (1.0 - v)).max(0.0) } else { 0.0 }, // beacon
                    ];
                    let cols = [
                        [0.30, 0.36, 0.48],
                        [0.45, 0.40, 0.30],
                        [0.45, 0.40, 0.30],
                        [0.52, 0.14, 0.10],
                        [0.18, 0.42, 0.52],
                    ];
                    for k in 0..5 {
                        bufs[k][idx] = [
                            patterns[k] * cols[k][0],
                            patterns[k] * cols[k][1],
                            patterns[k] * cols[k][2],
                        ];
                    }
                }
            }
            mask.save(vdir.join("basis_mask.png")).unwrap();
            let ref_img = RgbImage::from_fn(sz, sz, |x, y| {
                let idx = (y * sz + x) as usize;
                let mut lin = [0.0_f64; 3];
                for k in 0..5 {
                    lin[0] += true_w[k] * bufs[k][idx][0];
                    lin[1] += true_w[k] * bufs[k][idx][1];
                    lin[2] += true_w[k] * bufs[k][idx][2];
                }
                Rgb([
                    linear_to_srgb_u8(lin[0]),
                    linear_to_srgb_u8(lin[1]),
                    linear_to_srgb_u8(lin[2]),
                ])
            });
            let ref_p = vdir.join("reference.png");
            ref_img.save(&ref_p).unwrap();

            let mut passes_json = Vec::new();
            for &pid in order {
                let k = ids_v0.iter().position(|&id| id == pid).unwrap();
                let fname = format!("basis_{pid}_lin16.png");
                let im16: ImageBuffer<Rgb<u16>, Vec<u16>> = ImageBuffer::from_fn(sz, sz, |x, y| {
                    let c = bufs[k][(y * sz + x) as usize];
                    Rgb([
                        ((c[0] / scale).clamp(0.0, 1.0) * 65535.0).round() as u16,
                        ((c[1] / scale).clamp(0.0, 1.0) * 65535.0).round() as u16,
                        ((c[2] / scale).clamp(0.0, 1.0) * 65535.0).round() as u16,
                    ])
                });
                im16.save(vdir.join(&fname)).unwrap();
                passes_json.push(BasisPassEntry {
                    id: pid.to_string(),
                    kind: if k == 0 { "env_dome" } else { "point" }.to_string(),
                    linear_png16: Some(fname),
                    preview_png: None,
                    exr: None,
                    linear_scale: Some(scale),
                    fg_peak_linear: None,
                    fg_clipped_pixels: Some(0),
                    unit_intensity: 1.0,
                    color_linear: Some([1.0, 1.0, 1.0]),
                    direction: None,
                });
            }
            let man = LightBasisManifest {
                schema_version: "jolteon.light_basis.v1".to_string(),
                valid: Some(true),
                linearity_checked: Some(true),
                linearity_tolerance: Some(DEFAULT_LIGHT_BASIS_LINEARITY_TOLERANCE),
                validation_error: None,
                width: sz,
                height: sz,
                linear_scale: scale,
                per_pass_linear_scale: Some(true),
                fg_peak_linear: None,
                combined_fg_clipped_pixels: Some(0),
                pass_fg_clipped_pixels: Some(0),
                passes: passes_json,
                foreground_mask_png: Some("basis_mask.png".to_string()),
                linearity_check_max_err: Some(0.00001),
                png16_roundtrip_max_err: Some(0.0001),
            };
            let man_p = vdir.join("light_basis.json");
            std::fs::write(&man_p, serde_json::to_string_pretty(&man).unwrap()).unwrap();
            (ref_p, man_p)
        };

        // train_a sees env + head_l (head_r occluded, rear_l occluded, beacon occluded)
        let (ra, ma) = make_view("train_a", &ids_v0, [true, true, false, false, false], 0.0);
        // train_b sees env + beacon (shuffled pass order! rear_l still occluded)
        let (rb, mb) = make_view("train_b", &ids_v1, [true, false, false, false, true], 1.0);
        // holdout sees ALL 5 lights (including head_r and rear_l!)
        let (rh, mh) = make_view("holdout_c", &ids_v1, [true, true, true, true, true], 0.5);

        let sheet_p = dir.join("mv_sheet.png");
        let opts = SolveLightingOptions {
            train_views: vec![
                LightingViewInput { name: "train_a".into(), reference_path: ra, basis_manifest_path: ma, camera_response_path: None },
                LightingViewInput { name: "train_b".into(), reference_path: rb, basis_manifest_path: mb, camera_response_path: None },
            ],
            holdout_views: vec![
                LightingViewInput { name: "holdout_c".into(), reference_path: rh, basis_manifest_path: mh, camera_response_path: None },
            ],
            tie_groups: vec![TieGroupSpec {
                name: "headlights".into(),
                members: vec!["head_l".into(), "head_r".into()],
                strength: None, // hard shared gain
            }],
            registration: RegistrationMode::Exact,
            max_holdout_regression: Some(0.0),
            out_sheet: Some(sheet_p.clone()),
            ..SolveLightingOptions::default()
        };
        let sol = solve_lighting_multiview(&opts).expect("multiview solve must pass holdout");
        let by_id = |id: &str| sol.weights.iter().find(|w| w.id == id).unwrap();

        // 1. Unobserved rear_l preserves authored prior 1.0 (NOT zeroed!).
        let rear = by_id("rear_l");
        assert!(!rear.observed);
        assert_eq!(rear.state, "unobserved");
        assert!((rear.weight - 1.0).abs() < 1e-4);
        assert_eq!(sol.unobserved_lights, 1);

        // 2. Observed beacon with true weight 0.0 is explicitly `measured_zero`.
        let beacon = by_id("beacon");
        assert!(beacon.observed);
        assert_eq!(beacon.state, "measured_zero");
        assert!(beacon.weight <= 0.01);
        assert_eq!(sol.measured_zero_lights, 1);

        // 3. Hard-tied headlights transfer shared gain (~1.80) from head_l to occluded head_r!
        let hl = by_id("head_l");
        let hr = by_id("head_r");
        assert_eq!(hl.state, "tied_fitted");
        assert_eq!(hr.state, "tied_fitted");
        assert!((hl.weight - hr.weight).abs() < 1e-4);
        assert!((hl.weight - 1.80).abs() < 0.06, "got head_l={}", hl.weight);

        // 4. Holdout view improved strongly (near-zero dE) and passed gate!
        let hr_rep = sol.holdout.as_ref().unwrap();
        assert!(hr_rep.passed);
        assert!(
            hr_rep.mean_lab_delta_e_solved < 0.8 && hr_rep.mean_lab_delta_e_solved < hr_rep.mean_lab_delta_e_unit,
            "expected holdout improvement, got {:?}",
            hr_rep
        );
        assert!(image::open(&sheet_p).unwrap().width() >= 1440);

        check_locked_light_fit(opts);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn check_locked_light_fit(mut opts: SolveLightingOptions) {
        opts.out_sheet = None;
        opts.prior_weights.insert("env".into(), 2.5);
        let mut locks = BTreeMap::from([("env".into(), 0.600001), ("beacon".into(), 0.0)]);
        let fit = solve_lighting_multiview_with_locks(&opts, &locks).unwrap();
        let get = |id: &str| fit.weights.iter().find(|w| w.id == id).unwrap();
        assert_eq!(get("env").weight, 0.600001);
        assert_eq!(get("env").prior_weight, 2.5);
        assert_eq!(get("beacon").state, "locked");
        assert_eq!(fit.measured_zero_lights, 0);
        // Fits the residual after subtracting the lock, even when the prior differs.
        assert!((get("head_l").weight - 1.80).abs() < 0.02);
        assert!(fit.holdout.unwrap().mean_lab_delta_e_solved < 0.8);

        // A lock on a hidden member applies to its entire hard group, even if all
        // variables are now fixed. No observation may be invented for a locked light.
        locks.insert("head_r".into(), 1.8);
        locks.insert("rear_l".into(), 1.0);
        let fixed = solve_lighting_multiview_with_locks(&opts, &locks).unwrap();
        assert!(fixed.weights.iter().all(|w| w.state == "locked"));
        assert_eq!(fixed.weights[1].weight, 1.8);
        assert!(!fixed.weights[2].observed);
        assert!(!fixed.weights[3].observed);
        assert!(fixed.holdout.unwrap().mean_lab_delta_e_solved < 0.8);
        locks.insert("head_l".into(), 0.5);
        assert!(solve_lighting_multiview_with_locks(&opts, &locks)
            .unwrap_err()
            .to_string()
            .contains("conflicting locked gains"));

        // A soft tie pulls the free lamp toward the fixed member without changing it.
        opts.max_holdout_regression = None;
        opts.tie_groups[0].strength = Some(1.0);
        locks.remove("head_l");
        locks.insert("head_r".into(), 0.5);
        let soft = solve_lighting_multiview_with_locks(&opts, &locks).unwrap();
        assert_eq!(soft.weights[2].weight, 0.5);
        assert!((0.5..0.8).contains(&soft.weights[1].weight));

        for (id, gain, error) in [
            ("missing", 1.0, "unknown pass ID"),
            ("env", f64::NAN, "within bounds"),
            ("env", 21.0, "within bounds"),
        ] {
            let bad = BTreeMap::from([(id.to_string(), gain)]);
            assert!(solve_lighting_multiview_with_locks(&opts, &bad)
                .unwrap_err()
                .to_string()
                .contains(error));
        }
    }
}
