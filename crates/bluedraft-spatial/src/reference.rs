//! Pure-Rust, zero-new-weight multi-view reference correspondence, conservative spatial
//! coverage verification, relative camera support estimation, and repeat-ambiguity abstention.
//!
//! Designed for Wave 4 uncalibrated photo batches (`bluedraft.spatial-view-links.v1`):
//! - Extracts multi-scale DoG + dominant-orientation 128-D RootSIFT descriptors locally
//! - Applies reciprocal (MNN) + spatially-distinct Lowe ratio matching
//! - Evaluates Homography (planar / pure-rotation), Fundamental (3D multi-plane parallax),
//!   and Essential 4-way cheirality camera support independently
//! - Enforces Andrew's monotone-chain 2D convex-hull coverage in BOTH views
//! - Enforces F6 (F-coherent multi-plane guard) and F7 (epipolar-aligned repeat guard)
//! - Returns separate coordinate frames whenever geometric verification declines a link.

use crate::validate_id;
use crate::video::{
    linalg::{project_so3, smallest_eigenvector_sym, svd_3x3},
    sfm::{triangulate_multi_dlt, CameraPose, Intrinsics},
};
use anyhow::{bail, ensure, Context, Result};
use glam::{DMat3, DVec2, DVec3};
use image::{DynamicImage, GrayImage, ImageDecoder, ImageReader};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{PI, SQRT_2};
use std::path::Path;
use std::time::Instant;

pub const VIEW_LINKS_SCHEMA: &str = "bluedraft.spatial-view-links.v1";
pub const VIEW_LINKS_MATCHER: &str = "rust-rootsift-hf-v1";

fn default_max_working_dim() -> u32 {
    640
}
fn default_max_keypoints() -> usize {
    900
}
fn default_ransac_iters() -> usize {
    1200
}
fn default_max_pairs() -> usize {
    28
}
fn default_seed() -> u64 {
    0x5741_5645_3400_0001
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinkBudget {
    #[serde(default = "default_max_working_dim")]
    pub max_working_dim: u32,
    #[serde(default = "default_max_keypoints")]
    pub max_keypoints: usize,
    #[serde(default = "default_ransac_iters")]
    pub ransac_iters: usize,
    #[serde(default = "default_max_pairs")]
    pub max_pairs: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

impl Default for LinkBudget {
    fn default() -> Self {
        Self {
            max_working_dim: default_max_working_dim(),
            max_keypoints: default_max_keypoints(),
            ransac_iters: default_ransac_iters(),
            max_pairs: default_max_pairs(),
            seed: default_seed(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionMaskBox {
    pub obs_id: String,
    /// Normalized `[x0, y0, x1, y1]` in `[0, 1]`.
    pub bbox_norm: [f64; 4],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionPairCount {
    pub src_obs: String,
    pub dst_obs: String,
    pub inliers: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceViewInput {
    pub ref_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pixel_hash: Option<String>,
    /// Optional `[fx, fy, cx, cy]` in working-image pixels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intrinsics: Option<[f64; 4]>,
    /// Optional max-dim field of view in degrees when `intrinsics` is omitted (default 58.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fov_deg: Option<f64>,
    /// Normalized `[x0, y0, x1, y1]` boxes excluded from keypoint extraction (e.g. foreground occluders).
    #[serde(default)]
    pub exclude_boxes_norm: Vec<[f64; 4]>,
    /// Optional region boxes used to attribute verified inliers across candidate observations.
    #[serde(default)]
    pub region_boxes: Vec<RegionMaskBox>,
}

#[derive(Debug, Clone)]
pub struct DecodedReferenceView {
    pub meta: ReferenceViewInput,
    pub gray: GrayImage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewLinkStatus {
    RegisteredOverlap,
    PlanarOnly,
    PurePanRotation,
    LowOverlapOrWeak,
    AmbiguousRepeat,
    DuplicateView,
    RefusedUnrelated,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelativePoseHypothesis {
    pub hypothesis_id: String,
    pub rotation_row_major: [f64; 9],
    pub translation_unit: [f64; 3],
    pub cheirality_inliers: usize,
    pub median_parallax_deg: f64,
    pub median_reproj_err_px: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CameraSupport {
    pub usable_for_3d_pose: bool,
    pub usable_for_planar_transfer: bool,
    pub median_parallax_deg: f64,
    pub positive_depth_ratio: f64,
    pub conditioning: String,
    pub relative_poses: Vec<RelativePoseHypothesis>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub homography_row_major: Option<[f64; 9]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewLinkSupport {
    pub mnn_count: usize,
    pub lowe_kept: usize,
    pub homography_inliers: usize,
    pub secondary_homography_inliers: usize,
    pub secondary_f_consistent: bool,
    pub fundamental_inliers: usize,
    pub inlier_ratio: f64,
    pub hull_area_a: f64,
    pub hull_area_b: f64,
    pub median_err_px: Option<f64>,
    pub copy_ambiguity_frac: f64,
    pub strong_repeat_count: usize,
    pub disparity_iqr_frac: f64,
    pub region_pair_counts: Vec<RegionPairCount>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewSummary {
    pub ref_id: String,
    pub working_size: [u32; 2],
    pub keypoints: usize,
    pub extract_ms: f64,
    pub pixel_fingerprint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewLink {
    pub src_ref: String,
    pub dst_ref: String,
    pub status: ViewLinkStatus,
    pub best_model: String,
    pub camera_support: CameraSupport,
    pub support: ViewLinkSupport,
    pub declined_reasons: Vec<String>,
    pub uncertainty: Vec<String>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoordinateFrameSummary {
    pub frame_id: String,
    pub ref_ids: Vec<String>,
    pub relative_scale_only: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewLinkReport {
    pub schema: String,
    pub matcher: String,
    pub views: Vec<ViewSummary>,
    pub links: Vec<ViewLink>,
    pub coordinate_frames: Vec<CoordinateFrameSummary>,
}

// ---------------------------------------------------------------------------
// Public Entry Points
// ---------------------------------------------------------------------------

/// Decode each view from `image_path` (with EXIF orientation normalization and working resize)
/// and evaluate pairwise geometric links under `budget`.
pub fn propose_view_links(
    views: &[ReferenceViewInput],
    budget: &LinkBudget,
) -> Result<ViewLinkReport> {
    let max_dim = budget.max_working_dim.clamp(128, 1280);
    let mut decoded = Vec::with_capacity(views.len());
    for v in views {
        validate_id(&v.ref_id).with_context(|| format!("invalid ref_id '{}'", v.ref_id))?;
        let Some(path_str) = v.image_path.as_deref() else {
            bail!("ReferenceViewInput '{}' is missing image_path", v.ref_id);
        };
        let gray = decode_working_gray(Path::new(path_str), max_dim)
            .with_context(|| format!("failed to decode reference '{}'", v.ref_id))?;
        decoded.push(DecodedReferenceView {
            meta: v.clone(),
            gray,
        });
    }
    propose_view_links_from_images(&decoded, budget)
}

/// Evaluate pairwise geometric links directly from pre-decoded upright grayscale images.
pub fn propose_view_links_from_images(
    views: &[DecodedReferenceView],
    budget: &LinkBudget,
) -> Result<ViewLinkReport> {
    let max_dim = budget.max_working_dim.clamp(128, 1280);
    let max_kp = budget.max_keypoints.clamp(64, 2400);
    let ransac_iters = budget.ransac_iters.clamp(200, 4000);
    let max_pairs = budget.max_pairs.max(1);

    // Canonicalize input order by `ref_id` so reports & coordinate frames are reorder-invariant.
    let mut ordered: Vec<&DecodedReferenceView> = views.iter().collect();
    ordered.sort_by(|a, b| a.meta.ref_id.cmp(&b.meta.ref_id));
    for pair in ordered.windows(2) {
        ensure!(
            pair[0].meta.ref_id != pair[1].meta.ref_id,
            "duplicate ref_id '{}'",
            pair[0].meta.ref_id
        );
    }

    let mut extracted = Vec::with_capacity(ordered.len());
    let mut summaries = Vec::with_capacity(ordered.len());

    for view in &ordered {
        validate_id(&view.meta.ref_id)?;
        let working = resize_gray_if_needed(&view.gray, max_dim);
        let fp = gray_fingerprint(&working);
        let t0 = Instant::now();
        let feats = extract_rootsift(&working, max_kp, &view.meta.exclude_boxes_norm);
        let ext_ms = round_dp(t0.elapsed().as_secs_f64() * 1000.0, 2);
        let (w, h) = working.dimensions();
        summaries.push(ViewSummary {
            ref_id: view.meta.ref_id.clone(),
            working_size: [w, h],
            keypoints: feats.len(),
            extract_ms: ext_ms,
            pixel_fingerprint: fp.clone(),
        });
        let intr = intrinsics_for(&view.meta, w, h);
        extracted.push(PreparedView {
            meta: &view.meta,
            w,
            h,
            intrinsics: intr,
            fingerprint: fp,
            raw_bytes: working.into_raw(),
            features: feats,
        });
    }

    let mut links = Vec::new();
    let mut pairs_done = 0usize;
    'outer: for i in 0..extracted.len() {
        for j in (i + 1)..extracted.len() {
            if pairs_done >= max_pairs {
                break 'outer;
            }
            pairs_done += 1;
            let pair_seed = budget.seed ^ ((i as u64) << 16) ^ (j as u64).wrapping_mul(0x9E37_79B9);
            let link = match_and_verify_pair(&extracted[i], &extracted[j], ransac_iters, pair_seed);
            links.push(link);
        }
    }

    let coordinate_frames = build_coordinate_frames(&extracted, &links);
    Ok(ViewLinkReport {
        schema: VIEW_LINKS_SCHEMA.to_string(),
        matcher: VIEW_LINKS_MATCHER.to_string(),
        views: summaries,
        links,
        coordinate_frames,
    })
}

// ---------------------------------------------------------------------------
// Internal Structures & Decoding
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct KeypointDesc {
    x: f64,
    y: f64,
    desc: [f32; 128],
}

struct PreparedView<'a> {
    meta: &'a ReferenceViewInput,
    w: u32,
    h: u32,
    intrinsics: Intrinsics,
    fingerprint: String,
    raw_bytes: Vec<u8>,
    features: Vec<KeypointDesc>,
}

fn decode_working_gray(path: &Path, max_dim: u32) -> Result<GrayImage> {
    let mut decoder = ImageReader::open(path)?
        .with_guessed_format()?
        .into_decoder()?;
    let (w, h) = decoder.dimensions();
    ensure!(
        w.min(h) >= 48 && w.max(h) <= 16384 && (w as u64) * (h as u64) <= 48_000_000,
        "image dimensions out of bounds ({}x{})",
        w,
        h
    );
    let orientation = decoder.orientation()?;
    let mut img = DynamicImage::from_decoder(decoder)?;
    img.apply_orientation(orientation);
    let (rw, rh) = (img.width(), img.height());
    if rw.max(rh) > max_dim {
        img = img.resize(max_dim, max_dim, image::imageops::FilterType::Triangle);
    }
    Ok(img.into_luma8())
}

fn resize_gray_if_needed(gray: &GrayImage, max_dim: u32) -> GrayImage {
    let (w, h) = gray.dimensions();
    if w.max(h) <= max_dim {
        return gray.clone();
    }
    DynamicImage::ImageLuma8(gray.clone())
        .resize(max_dim, max_dim, image::imageops::FilterType::Triangle)
        .into_luma8()
}

fn gray_fingerprint(gray: &GrayImage) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let (w, ht) = gray.dimensions();
    for b in w.to_le_bytes().iter().chain(ht.to_le_bytes().iter()) {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in gray.as_raw() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{:016x}", h)
}

fn intrinsics_for(meta: &ReferenceViewInput, w: u32, h: u32) -> Intrinsics {
    if let Some([fx, fy, cx, cy]) = meta.intrinsics {
        if fx.is_finite() && fy.is_finite() && fx > 1.0 && fy > 1.0 && cx.is_finite() && cy.is_finite() {
            return Intrinsics {
                fx,
                fy,
                cx,
                cy,
                width: w,
                height: h,
            };
        }
    }
    Intrinsics::from_fov_deg(w, h, meta.fov_deg.unwrap_or(58.0))
}

fn round_dp(v: f64, dp: i32) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let scale = 10f64.powi(dp);
    let r = (v * scale).round() / scale;
    if r == 0.0 { 0.0 } else { r }
}

// ---------------------------------------------------------------------------
// Separable Gaussian Pyramid + DoG Extrema + 128-D RootSIFT (Pure Rust)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct PlaneF32 {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl PlaneF32 {
    #[inline]
    fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.w + x]
    }

    #[inline]
    fn sample_bilinear(&self, x: f32, y: f32) -> f32 {
        let cx = x.clamp(0.0, (self.w - 1) as f32);
        let cy = y.clamp(0.0, (self.h - 1) as f32);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let fx = cx - x0 as f32;
        let fy = cy - y0 as f32;
        let v00 = self.get(x0, y0);
        let v10 = self.get(x1, y0);
        let v01 = self.get(x0, y1);
        let v11 = self.get(x1, y1);
        (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11)
    }

    fn decimate2(&self) -> Self {
        let nw = self.w / 2;
        let nh = self.h / 2;
        let mut out = vec![0.0f32; nw * nh];
        for y in 0..nh {
            let sy = y * 2;
            for x in 0..nw {
                out[y * nw + x] = self.get(x * 2, sy);
            }
        }
        Self { w: nw, h: nh, data: out }
    }
}

fn gaussian_blur(src: &PlaneF32, sigma: f32) -> PlaneF32 {
    if sigma < 0.05 || src.w < 2 || src.h < 2 {
        return src.clone();
    }
    let rad = ((3.0 * sigma).ceil() as usize).clamp(1, 24);
    let mut kern = vec![0.0f32; 2 * rad + 1];
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f32;
    for k in 0..kern.len() {
        let d = k as f32 - rad as f32;
        let w = (-d * d * inv2s2).exp();
        kern[k] = w;
        sum += w;
    }
    for w in &mut kern {
        *w /= sum;
    }

    let mut tmp = vec![0.0f32; src.w * src.h];
    let wm1 = (src.w - 1) as isize;
    for y in 0..src.h {
        let row = y * src.w;
        for x in 0..src.w {
            let mut acc = 0.0f32;
            let xi = x as isize;
            for (k, &kw) in kern.iter().enumerate() {
                let sx = (xi + k as isize - rad as isize).clamp(0, wm1) as usize;
                acc += src.data[row + sx] * kw;
            }
            tmp[row + x] = acc;
        }
    }

    let mut out = vec![0.0f32; src.w * src.h];
    let hm1 = (src.h - 1) as isize;
    for y in 0..src.h {
        let yi = y as isize;
        for x in 0..src.w {
            let mut acc = 0.0f32;
            for (k, &kw) in kern.iter().enumerate() {
                let sy = (yi + k as isize - rad as isize).clamp(0, hm1) as usize;
                acc += tmp[sy * src.w + x] * kw;
            }
            out[y * src.w + x] = acc;
        }
    }
    PlaneF32 { w: src.w, h: src.h, data: out }
}

fn in_excluded_box(nx: f64, ny: f64, boxes: &[[f64; 4]]) -> bool {
    boxes.iter().any(|b| {
        let (x0, y0, x1, y1) = (b[0].min(b[2]), b[1].min(b[3]), b[0].max(b[2]), b[1].max(b[3]));
        nx >= x0 && nx <= x1 && ny >= y0 && ny <= y1
    })
}

fn extract_rootsift(gray: &GrayImage, max_kp: usize, exclude_boxes: &[[f64; 4]]) -> Vec<KeypointDesc> {
    let w0 = gray.width() as usize;
    let h0 = gray.height() as usize;
    if w0 < 36 || h0 < 36 {
        return Vec::new();
    }

    let raw_plane = PlaneF32 {
        w: w0,
        h: h0,
        data: gray.as_raw().iter().map(|&p| p as f32 / 255.0).collect(),
    };

    const NUM_OCTAVES: usize = 4;
    const S_INTERVALS: usize = 3;
    const SIGMA0: f32 = 1.6;
    const CONTRAST_THR: f32 = 0.005;
    const EDGE_THR: f32 = 12.1; // (r + 1)^2 / r with r = 10
    let k_mul = 2.0f32.powf(1.0 / S_INTERVALS as f32);

    let mut octaves: Vec<Vec<PlaneF32>> = Vec::with_capacity(NUM_OCTAVES);
    let init_sigma = (SIGMA0 * SIGMA0 - 0.25).max(0.01).sqrt();
    let mut base = gaussian_blur(&raw_plane, init_sigma);

    for o in 0..NUM_OCTAVES {
        if o > 0 {
            let prev = &octaves[o - 1][S_INTERVALS];
            base = prev.decimate2();
            if base.w < 36 || base.h < 36 {
                break;
            }
        }
        let mut scales = Vec::with_capacity(S_INTERVALS + 3);
        scales.push(base.clone());
        let mut prev_sig = SIGMA0;
        for s in 1..(S_INTERVALS + 3) {
            let sig_total = SIGMA0 * k_mul.powi(s as i32);
            let sig_inc = (sig_total * sig_total - prev_sig * prev_sig).max(1e-4).sqrt();
            let blurred = gaussian_blur(scales.last().unwrap(), sig_inc);
            scales.push(blurred);
            prev_sig = sig_total;
        }
        octaves.push(scales);
    }

    // Collect scale-space DoG extrema with Hessian edge rejection.
    struct RawKp {
        o: usize,
        s: usize,
        x: usize,
        y: usize,
        sig: f32,
        strength: f32,
    }
    let mut candidates: Vec<RawKp> = Vec::new();

    for (o, scales) in octaves.iter().enumerate() {
        let mut dogs: Vec<PlaneF32> = Vec::with_capacity(scales.len() - 1);
        for i in 0..(scales.len() - 1) {
            let a = &scales[i];
            let b = &scales[i + 1];
            let data = b.data.iter().zip(a.data.iter()).map(|(&vb, &va)| vb - va).collect();
            dogs.push(PlaneF32 { w: a.w, h: a.h, data });
        }
        let w = dogs[0].w;
        let h = dogs[0].h;
        let sf = (1usize << o) as f64;
        for s in 1..(dogs.len() - 1) {
            let sig_oct = SIGMA0 * k_mul.powi(s as i32);
            let border = (3.0 * sig_oct * 1.75).ceil() as usize + 2;
            if 2 * border >= w.min(h) {
                continue;
            }
            let d_prev = &dogs[s - 1];
            let d_cur = &dogs[s];
            let d_next = &dogs[s + 1];

            for y in border..(h - border) {
                for x in border..(w - border) {
                    let v = d_cur.get(x, y);
                    if v.abs() <= CONTRAST_THR {
                        continue;
                    }
                    let is_pos = v > 0.0;
                    let mut is_ext = true;
                    'nbr: for dy in -1isize..=1 {
                        let ny = (y as isize + dy) as usize;
                        for dx in -1isize..=1 {
                            let nx = (x as isize + dx) as usize;
                            let vp = d_prev.get(nx, ny);
                            let vn = d_next.get(nx, ny);
                            if is_pos {
                                if v <= vp || v <= vn {
                                    is_ext = false;
                                    break 'nbr;
                                }
                                if (dx != 0 || dy != 0) && v < d_cur.get(nx, ny) {
                                    is_ext = false;
                                    break 'nbr;
                                }
                            } else {
                                if v >= vp || v >= vn {
                                    is_ext = false;
                                    break 'nbr;
                                }
                                if (dx != 0 || dy != 0) && v > d_cur.get(nx, ny) {
                                    is_ext = false;
                                    break 'nbr;
                                }
                            }
                        }
                    }
                    if !is_ext {
                        continue;
                    }
                    // 2D Hessian edge response rejection
                    let dxx = d_cur.get(x + 1, y) + d_cur.get(x - 1, y) - 2.0 * v;
                    let dyy = d_cur.get(x, y + 1) + d_cur.get(x, y - 1) - 2.0 * v;
                    let dxy = 0.25
                        * (d_cur.get(x + 1, y + 1) - d_cur.get(x - 1, y + 1)
                            - d_cur.get(x + 1, y - 1)
                            + d_cur.get(x - 1, y - 1));
                    let tr = dxx + dyy;
                    let det = dxx * dyy - dxy * dxy;
                    if det <= 1e-10 || tr * tr >= EDGE_THR * det {
                        continue;
                    }
                    if !exclude_boxes.is_empty() {
                        let nx = (x as f64 * sf) / (w0 as f64);
                        let ny = (y as f64 * sf) / (h0 as f64);
                        if in_excluded_box(nx, ny, exclude_boxes) {
                            continue;
                        }
                    }
                    candidates.push(RawKp {
                        o,
                        s,
                        x,
                        y,
                        sig: sig_oct,
                        strength: v.abs(),
                    });
                }
            }
        }
    }

    if candidates.is_empty() {
        return Vec::new();
    }

    // Spatial grid bucketing (10x12) so descriptors distribute evenly across image space.
    candidates.sort_by(|a, b| b.strength.total_cmp(&a.strength));
    const NB_X: usize = 10;
    const NB_Y: usize = 12;
    let per_bin = (max_kp / (NB_X * NB_Y) + 3).max(3);
    let mut bin_counts = [0usize; NB_X * NB_Y];
    let mut selected: Vec<RawKp> = Vec::with_capacity(max_kp);
    for kp in candidates {
        let sf = 1usize << kp.o;
        let bx = ((kp.x * sf) * NB_X / w0.max(1)).min(NB_X - 1);
        let by = ((kp.y * sf) * NB_Y / h0.max(1)).min(NB_Y - 1);
        let slot = by * NB_X + bx;
        if bin_counts[slot] < per_bin {
            bin_counts[slot] += 1;
            selected.push(kp);
            if selected.len() >= max_kp {
                break;
            }
        }
    }

    // Precompute (gx, gy) gradients per used (o, s) plane so bilinear sampling never wraps across +-PI.
    let mut grad_cache: HashMap<(usize, usize), (PlaneF32, PlaneF32)> = HashMap::new();
    for kp in &selected {
        grad_cache.entry((kp.o, kp.s)).or_insert_with(|| {
            let im = &octaves[kp.o][kp.s];
            let mut gx_plane = vec![0.0f32; im.w * im.h];
            let mut gy_plane = vec![0.0f32; im.w * im.h];
            for y in 1..(im.h - 1) {
                for x in 1..(im.w - 1) {
                    let idx = y * im.w + x;
                    gx_plane[idx] = 0.5 * (im.get(x + 1, y) - im.get(x - 1, y));
                    gy_plane[idx] = 0.5 * (im.get(x, y + 1) - im.get(x, y - 1));
                }
            }
            (
                PlaneF32 { w: im.w, h: im.h, data: gx_plane },
                PlaneF32 { w: im.w, h: im.h, data: gy_plane },
            )
        });
    }

    // Precompute 8x8 sampling grid in normalized [-1.75..1.75] 4x4 bin frame.
    let mut lin = [0.0f32; 8];
    for (i, slot) in lin.iter_mut().enumerate() {
        *slot = -1.75 + 0.5 * (i as f32);
    }

    let mut out = Vec::with_capacity(selected.len());
    let two_pi = (2.0 * PI) as f32;
    let pi_f = PI as f32;

    for kp in selected {
        let (gx_plane, gy_plane) = &grad_cache[&(kp.o, kp.s)];
        let rad = (3.0 * kp.sig).round().max(3.0) as isize;
        let y0 = (kp.y as isize - rad).max(0) as usize;
        let y1 = (kp.y as isize + rad + 1).min(gx_plane.h as isize) as usize;
        let x0 = (kp.x as isize - rad).max(0) as usize;
        let x1 = (kp.x as isize + rad + 1).min(gx_plane.w as isize) as usize;
        let inv2s2 = 1.0 / (2.0 * (1.5 * kp.sig) * (1.5 * kp.sig));

        let mut ohist = [0.0f32; 36];
        for yy in y0..y1 {
            let dy = yy as f32 - kp.y as f32;
            for xx in x0..x1 {
                let dx = xx as f32 - kp.x as f32;
                let w = (-(dx * dx + dy * dy) * inv2s2).exp();
                let gx = gx_plane.get(xx, yy);
                let gy = gy_plane.get(xx, yy);
                let m = gx.hypot(gy) * w;
                let a = gy.atan2(gx);
                let b = (((a + pi_f) / two_pi) * 36.0).floor() as isize;
                let bin = b.rem_euclid(36) as usize;
                ohist[bin] += m;
            }
        }
        let mut smooth = [0.0f32; 36];
        for b in 0..36 {
            smooth[b] = 0.25 * ohist[(b + 35) % 36] + 0.5 * ohist[b] + 0.25 * ohist[(b + 1) % 36];
        }
        let mut bmax = 0usize;
        let mut peak = 0.0f32;
        for (b, &v) in smooth.iter().enumerate() {
            if v > peak {
                peak = v;
                bmax = b;
            }
        }
        if peak <= 1e-8 {
            continue;
        }
        let hl = smooth[(bmax + 35) % 36];
        let hc = smooth[bmax];
        let hr = smooth[(bmax + 1) % 36];
        let denom = hl - 2.0 * hc + hr;
        let delta = if denom.abs() > 1e-9 {
            0.5 * (hl - hr) / denom
        } else {
            0.0
        };
        let theta = ((bmax as f32 + 0.5 + delta).rem_euclid(36.0)) * (two_pi / 36.0) - pi_f;
        let ct = theta.cos();
        let st = theta.sin();
        let scale_step = 3.0 * kp.sig;

        let mut hist128 = [0.0f32; 128];
        for &gy in &lin {
            let by_c = gy + 1.5;
            let by0 = by_c.floor() as isize;
            let wy1 = by_c - by0 as f32;
            let wy0 = 1.0 - wy1;
            for &gx in &lin {
                let bx_c = gx + 1.5;
                let bx0 = bx_c.floor() as isize;
                let wx1 = bx_c - bx0 as f32;
                let wx0 = 1.0 - wx1;
                let sp_w = (-(gx * gx + gy * gy) / 8.0).exp();
                let sx = kp.x as f32 + scale_step * (ct * gx - st * gy);
                let sy = kp.y as f32 + scale_step * (st * gx + ct * gy);
                let sgx = gx_plane.sample_bilinear(sx, sy);
                let sgy = gy_plane.sample_bilinear(sx, sy);
                let sm = sgx.hypot(sgy) * sp_w;
                let sa = (sgy.atan2(sgx) - theta).rem_euclid(two_pi);
                let ob = sa * (8.0 / two_pi);
                let ob0 = (ob.floor() as usize) % 8;
                let ob1 = (ob0 + 1) % 8;
                let wo1 = ob - ob.floor();
                let wo0 = 1.0 - wo1;

                for (dy_off, wy) in [(0isize, wy0), (1, wy1)] {
                    let by_i = by0 + dy_off;
                    if !(0..4).contains(&by_i) {
                        continue;
                    }
                    for (dx_off, wx) in [(0isize, wx0), (1, wx1)] {
                        let bx_i = bx0 + dx_off;
                        if !(0..4).contains(&bx_i) {
                            continue;
                        }
                        let w_sp = sm * wy * wx;
                        let base_idx = (by_i as usize * 4 + bx_i as usize) * 8;
                        hist128[base_idx + ob0] += w_sp * wo0;
                        hist128[base_idx + ob1] += w_sp * wo1;
                    }
                }
            }
        }

        // SIFT clip-renorm -> RootSIFT (L1 -> sqrt -> L2)
        let norm2: f32 = hist128.iter().map(|&v| v * v).sum::<f32>().sqrt();
        if norm2 <= 1e-7 {
            continue;
        }
        let mut l1 = 1e-7f32;
        for v in &mut hist128 {
            *v = (*v / norm2).min(0.2);
            l1 += *v;
        }
        let mut l2 = 1e-7f32;
        for v in &mut hist128 {
            *v = (*v / l1).sqrt();
            l2 += *v * *v;
        }
        let inv_l2 = 1.0 / l2.sqrt();
        for v in &mut hist128 {
            *v *= inv_l2;
        }

        let sf = (1usize << kp.o) as f64;
        out.push(KeypointDesc {
            x: kp.x as f64 * sf,
            y: kp.y as f64 * sf,
            desc: hist128,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Matching: Reciprocal MNN + Spatially-Distinct Lowe Ratio + Repeat Metric
// ---------------------------------------------------------------------------

struct MatchResult {
    pairs: Vec<(usize, usize)>,
    mnn_count: usize,
    strong_total: usize,
    copy_ambiguity_frac: f64,
}

#[inline]
fn dot128(a: &[f32; 128], b: &[f32; 128]) -> f32 {
    let mut s = 0.0f32;
    for k in 0..128 {
        s += a[k] * b[k];
    }
    s
}

fn match_rootsift(a: &[KeypointDesc], b: &[KeypointDesc]) -> MatchResult {
    let na = a.len();
    let nb = b.len();
    if na < 8 || nb < 8 {
        return MatchResult {
            pairs: Vec::new(),
            mnn_count: 0,
            strong_total: 0,
            copy_ambiguity_frac: 0.0,
        };
    }

    const RATIO_THR: f64 = 0.80;
    const MIN_SIM: f64 = 0.85;
    const STRONG_SIM: f64 = 0.955; // calibrated above RootSIFT random-pair p99 (~0.93)
    const DISTINCT_PX2: f64 = 14.0 * 14.0;

    let mut sim_mat = vec![0.0f32; na * nb];
    let mut best_b = vec![0usize; na];
    let mut best_s_a = vec![-2.0f32; na];
    let mut best_a = vec![0usize; nb];
    let mut best_s_b = vec![-2.0f32; nb];

    for i in 0..na {
        let row = i * nb;
        let da = &a[i].desc;
        let mut jb = 0usize;
        let mut sb = -2.0f32;
        for j in 0..nb {
            let s = dot128(da, &b[j].desc);
            sim_mat[row + j] = s;
            if s > sb {
                sb = s;
                jb = j;
            }
            if s > best_s_b[j] {
                best_s_b[j] = s;
                best_a[j] = i;
            }
        }
        best_b[i] = jb;
        best_s_a[i] = sb;
    }

    let mut mnn_count = 0usize;
    let mut strong_total = 0usize;
    let mut strong_ambig = 0usize;
    let mut kept: Vec<(usize, usize, f64)> = Vec::new();

    for i in 0..na {
        let j1 = best_b[i];
        let s1 = (best_s_a[i] as f64).min(1.0);
        let row = i * nb;

        // Spatially-distinct 2nd best in B (distance >= 14 px from j1)
        let mut s2 = -1.0f64;
        if s1 >= MIN_SIM || s1 >= STRONG_SIM {
            let bx1 = b[j1].x;
            let by1 = b[j1].y;
            for j in 0..nb {
                let dx = b[j].x - bx1;
                let dy = b[j].y - by1;
                if dx * dx + dy * dy < DISTINCT_PX2 {
                    continue;
                }
                let sv = sim_mat[row + j] as f64;
                if sv > s2 {
                    s2 = sv;
                }
            }
        }

        let d1 = (2.0 - 2.0 * s1).max(1e-9).sqrt();
        let d2 = (2.0 - 2.0 * s2.min(1.0)).max(1e-9).sqrt();
        let ratio = d1 / d2.max(1e-6);

        if s1 >= STRONG_SIM {
            strong_total += 1;
            if ratio > 0.88 {
                strong_ambig += 1;
            }
        }

        if s1 < MIN_SIM {
            continue;
        }
        let rev = best_a[j1];
        let is_mutual = rev == i
            || ((a[rev].x - a[i].x).hypot(a[rev].y - a[i].y) <= 4.0);
        if !is_mutual {
            continue;
        }
        mnn_count += 1;
        if ratio <= RATIO_THR {
            kept.push((i, j1, ratio));
        }
    }

    kept.sort_by(|u, v| u.2.total_cmp(&v.2));
    MatchResult {
        pairs: kept.into_iter().map(|(i, j, _)| (i, j)).collect(),
        mnn_count,
        strong_total,
        copy_ambiguity_frac: if strong_total > 0 {
            strong_ambig as f64 / strong_total as f64
        } else {
            0.0
        },
    }
}

// ---------------------------------------------------------------------------
// Geometry: Deterministic RNG, Hartley Normalization, Homography, Fundamental,
// Neighborhood Coherence, Andrew's Convex Hull, Essential 4-Way Cheirality
// ---------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn sample_distinct(&mut self, n: usize, k: usize, out: &mut [usize]) {
        let mut filled = 0;
        while filled < k {
            let idx = (self.next_u64() as usize) % n;
            if !out[..filled].contains(&idx) {
                out[filled] = idx;
                filled += 1;
            }
        }
    }
}

fn hartley_norm(pts: &[DVec2]) -> (Vec<DVec2>, DMat3) {
    let n = pts.len().max(1) as f64;
    let mut mean = DVec2::ZERO;
    for &p in pts {
        mean += p;
    }
    mean /= n;
    let mut dist = 0.0;
    for &p in pts {
        dist += (p - mean).length();
    }
    let s = SQRT_2 / (dist / n).max(1e-9);
    let norm = pts.iter().map(|&p| (p - mean) * s).collect();
    let t = DMat3::from_cols(
        DVec3::new(s, 0.0, 0.0),
        DVec3::new(0.0, s, 0.0),
        DVec3::new(-s * mean.x, -s * mean.y, 1.0),
    );
    (norm, t)
}

#[inline]
fn mat3_is_finite(m: DMat3) -> bool {
    m.x_axis.is_finite() && m.y_axis.is_finite() && m.z_axis.is_finite()
}

fn is_pure_rotation_homography(h: DMat3, k1: &Intrinsics, k2: &Intrinsics) -> bool {
    let k1_m = DMat3::from_cols(
        DVec3::new(k1.fx, 0.0, 0.0),
        DVec3::new(0.0, k1.fy, 0.0),
        DVec3::new(k1.cx, k1.cy, 1.0),
    );
    let k2_m = DMat3::from_cols(
        DVec3::new(k2.fx, 0.0, 0.0),
        DVec3::new(0.0, k2.fy, 0.0),
        DVec3::new(k2.cx, k2.cy, 1.0),
    );
    let m = k2_m.inverse() * h * k1_m;
    if !mat3_is_finite(m) || m.determinant() <= 0.0 {
        return false;
    }
    let (_u, s, _v) = svd_3x3(m);
    s[2].is_finite() && s[2] > 1e-6 && (s[0] / s[2]) <= 1.08
}

fn fit_homography(p1: &[DVec2], p2: &[DVec2]) -> Option<DMat3> {
    if p1.len() < 4 || p1.len() != p2.len() {
        return None;
    }
    let (n1, t1) = hartley_norm(p1);
    let (n2, t2) = hartley_norm(p2);
    let mut ata = [0.0f64; 81];
    for (&q1, &q2) in n1.iter().zip(n2.iter()) {
        let r1 = [-q1.x, -q1.y, -1.0, 0.0, 0.0, 0.0, q2.x * q1.x, q2.x * q1.y, q2.x];
        let r2 = [0.0, 0.0, 0.0, -q1.x, -q1.y, -1.0, q2.y * q1.x, q2.y * q1.y, q2.y];
        for row in [r1, r2] {
            for r in 0..9 {
                let vr = row[r];
                for c in r..9 {
                    ata[r * 9 + c] += vr * row[c];
                }
            }
        }
    }
    for r in 0..9 {
        for c in 0..r {
            ata[r * 9 + c] = ata[c * 9 + r];
        }
    }
    let v = smallest_eigenvector_sym(&ata, 9);
    let hn = DMat3::from_cols(
        DVec3::new(v[0], v[3], v[6]),
        DVec3::new(v[1], v[4], v[7]),
        DVec3::new(v[2], v[5], v[8]),
    );
    let h_raw = t2.inverse() * hn * t1;
    let h22 = h_raw.z_axis.z;
    if !h22.is_finite() || h22.abs() < 1e-12 {
        return None;
    }
    let h = h_raw * (1.0 / h22);
    if mat3_is_finite(h) { Some(h) } else { None }
}

fn mat_to_row_major(m: DMat3) -> [f64; 9] {
    [
        round_dp(m.x_axis.x, 6),
        round_dp(m.y_axis.x, 6),
        round_dp(m.z_axis.x, 6),
        round_dp(m.x_axis.y, 6),
        round_dp(m.y_axis.y, 6),
        round_dp(m.z_axis.y, 6),
        round_dp(m.x_axis.z, 6),
        round_dp(m.y_axis.z, 6),
        round_dp(m.z_axis.z, 6),
    ]
}

fn homography_valid(h: DMat3, w: f64, ht: f64) -> bool {
    if !mat3_is_finite(h) || h.determinant().abs() < 1e-10 {
        return false;
    }
    for (fx, fy) in [(0.5, 0.5), (0.25, 0.25), (0.75, 0.75)] {
        let p = h * DVec3::new(w * fx, ht * fy, 1.0);
        if !p.z.is_finite() || p.z <= 0.15 || p.z > 8.0 {
            return false;
        }
    }
    // Check linearized local 2x2 Jacobian at center (orientation & conditioning)
    let xc = w * 0.5;
    let yc = ht * 0.5;
    let p = h * DVec3::new(xc, yc, 1.0);
    let d = p.z;
    let ux = p.x / d;
    let vy = p.y / d;
    let j00 = (h.x_axis.x - ux * h.x_axis.z) / d;
    let j01 = (h.y_axis.x - ux * h.y_axis.z) / d;
    let j10 = (h.x_axis.y - vy * h.x_axis.z) / d;
    let j11 = (h.y_axis.y - vy * h.y_axis.z) / d;
    let det = j00 * j11 - j01 * j10;
    if !det.is_finite() || det <= 0.05 || det > 20.0 {
        return false;
    }
    // Singular values of 2x2 Jacobian via J^T J eigenvalues
    let a = j00 * j00 + j10 * j10;
    let b = j00 * j01 + j10 * j11;
    let c = j01 * j01 + j11 * j11;
    let tr = a + c;
    let disc = ((a - c) * (a - c) + 4.0 * b * b).max(0.0).sqrt();
    let s_max = (0.5 * (tr + disc)).max(0.0).sqrt();
    let s_min = (0.5 * (tr - disc)).max(0.0).sqrt();
    s_min >= 0.2 && s_max <= 4.5 && (s_max / s_min.max(1e-6)) <= 4.0
}

fn homography_sym_err(h: DMat3, h_inv: DMat3, p1: DVec2, p2: DVec2) -> f64 {
    let q2 = h * DVec3::new(p1.x, p1.y, 1.0);
    let q1 = h_inv * DVec3::new(p2.x, p2.y, 1.0);
    if q2.z.abs() < 1e-6 || q1.z.abs() < 1e-6 {
        return 1e6;
    }
    let e_fwd = (DVec2::new(q2.x / q2.z, q2.y / q2.z) - p2).length();
    let e_bwd = (DVec2::new(q1.x / q1.z, q1.y / q1.z) - p1).length();
    0.5 * (e_fwd + e_bwd)
}

fn ransac_homography(
    pts1: &[DVec2],
    pts2: &[DVec2],
    w1: f64,
    h1: f64,
    thresh_px: f64,
    iters: usize,
    seed: u64,
) -> Option<(DMat3, Vec<bool>, Vec<f64>)> {
    let n = pts1.len();
    if n < 6 {
        return None;
    }
    let mut rng = Rng::new(seed);
    let mut sample = [0usize; 4];
    let mut best_h = None;
    let mut best_cnt = 0usize;
    let mut best_mask = vec![false; n];
    let mut best_errs = vec![1e6; n];

    for _ in 0..iters {
        rng.sample_distinct(n, 4, &mut sample);
        let a = pts1[sample[0]];
        let b = pts1[sample[1]];
        let c = pts1[sample[2]];
        if ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)).abs() < 10.0 {
            continue;
        }
        let s1 = [pts1[sample[0]], pts1[sample[1]], pts1[sample[2]], pts1[sample[3]]];
        let s2 = [pts2[sample[0]], pts2[sample[1]], pts2[sample[2]], pts2[sample[3]]];
        let Some(h) = fit_homography(&s1, &s2) else {
            continue;
        };
        if !homography_valid(h, w1, h1) {
            continue;
        }
        let h_inv = h.inverse();
        let mut cnt = 0usize;
        for i in 0..n {
            if homography_sym_err(h, h_inv, pts1[i], pts2[i]) <= thresh_px {
                cnt += 1;
            }
        }
        if cnt > best_cnt {
            best_cnt = cnt;
            best_h = Some(h);
        }
    }
    let mut h_final = best_h?;
    let h_inv = h_final.inverse();
    for i in 0..n {
        let e = homography_sym_err(h_final, h_inv, pts1[i], pts2[i]);
        best_errs[i] = e;
        best_mask[i] = e <= thresh_px;
    }
    if best_cnt >= 6 {
        let in1: Vec<DVec2> = (0..n).filter(|&i| best_mask[i]).map(|i| pts1[i]).collect();
        let in2: Vec<DVec2> = (0..n).filter(|&i| best_mask[i]).map(|i| pts2[i]).collect();
        if let Some(href) = fit_homography(&in1, &in2) {
            if homography_valid(href, w1, h1) {
                let hi = href.inverse();
                let mut ref_mask = vec![false; n];
                let mut ref_errs = vec![1e6; n];
                let mut rcnt = 0usize;
                for i in 0..n {
                    let e = homography_sym_err(href, hi, pts1[i], pts2[i]);
                    ref_errs[i] = e;
                    if e <= thresh_px {
                        ref_mask[i] = true;
                        rcnt += 1;
                    }
                }
                if rcnt >= best_cnt {
                    h_final = href;
                    best_mask = ref_mask;
                    best_errs = ref_errs;
                }
            }
        }
    }
    Some((h_final, best_mask, best_errs))
}

fn fit_fundamental_8pt(p1: &[DVec2], p2: &[DVec2]) -> Option<DMat3> {
    if p1.len() < 8 || p1.len() != p2.len() {
        return None;
    }
    let (n1, t1) = hartley_norm(p1);
    let (n2, t2) = hartley_norm(p2);
    let mut ata = [0.0f64; 81];
    for (&q1, &q2) in n1.iter().zip(n2.iter()) {
        let row = [
            q2.x * q1.x,
            q2.x * q1.y,
            q2.x,
            q2.y * q1.x,
            q2.y * q1.y,
            q2.y,
            q1.x,
            q1.y,
            1.0,
        ];
        for r in 0..9 {
            let vr = row[r];
            for c in r..9 {
                ata[r * 9 + c] += vr * row[c];
            }
        }
    }
    for r in 0..9 {
        for c in 0..r {
            ata[r * 9 + c] = ata[c * 9 + r];
        }
    }
    let v = smallest_eigenvector_sym(&ata, 9);
    let fn_mat = DMat3::from_cols(
        DVec3::new(v[0], v[3], v[6]),
        DVec3::new(v[1], v[4], v[7]),
        DVec3::new(v[2], v[5], v[8]),
    );
    let (u, s, v_svd) = svd_3x3(fn_mat);
    if !s[0].is_finite() || s[0] < 1e-12 {
        return None;
    }
    let f_rank2 = u * DMat3::from_diagonal(DVec3::new(s[0], s[1], 0.0)) * v_svd.transpose();
    let f_raw = t2.transpose() * f_rank2 * t1;
    let fnorm = (f_raw.x_axis.length_squared()
        + f_raw.y_axis.length_squared()
        + f_raw.z_axis.length_squared())
    .sqrt();
    if !fnorm.is_finite() || fnorm < 1e-12 {
        return None;
    }
    Some(f_raw * (1.0 / fnorm))
}

#[inline]
fn sampson_error_f(f: DMat3, p1: DVec2, p2: DVec2) -> f64 {
    let x1 = DVec3::new(p1.x, p1.y, 1.0);
    let x2 = DVec3::new(p2.x, p2.y, 1.0);
    let fx1 = f * x1;
    let ftx2 = f.transpose() * x2;
    let num = x2.dot(fx1);
    let den = (fx1.x * fx1.x + fx1.y * fx1.y + ftx2.x * ftx2.x + ftx2.y * ftx2.y).max(1e-12);
    num.abs() / den.sqrt()
}

fn neighborhood_coherent(pts1: &[DVec2], pts2: &[DVec2], mask: &[bool], diag_b: f64) -> Vec<bool> {
    let idx: Vec<usize> = (0..mask.len()).filter(|&i| mask[i]).collect();
    let m = idx.len();
    let mut out = vec![false; mask.len()];
    if m < 6 {
        return out;
    }
    let k = 6usize.min(m - 1);
    let max_b = 0.25 * diag_b;
    for a in 0..m {
        let pa = pts1[idx[a]];
        let pb = pts2[idx[a]];
        let mut dists: Vec<(f64, usize)> = (0..m)
            .filter(|&b| b != a)
            .map(|b| ((pts1[idx[b]] - pa).length_squared(), b))
            .collect();
        dists.sort_by(|u, v| u.0.total_cmp(&v.0));
        let close = dists
            .iter()
            .take(k)
            .filter(|&&(_, b)| (pts2[idx[b]] - pb).length() <= max_b)
            .count();
        if close >= (k / 2).max(2) {
            out[idx[a]] = true;
        }
    }
    out
}

fn ransac_fundamental(
    pts1: &[DVec2],
    pts2: &[DVec2],
    w2: f64,
    h2: f64,
    thresh_px: f64,
    iters: usize,
    seed: u64,
) -> Option<(DMat3, Vec<bool>, Vec<f64>)> {
    let n = pts1.len();
    if n < 10 {
        return None;
    }
    let mut rng = Rng::new(seed ^ 0xA5A5_5A5A);
    let mut sample = [0usize; 8];
    let mut s1 = [DVec2::ZERO; 8];
    let mut s2 = [DVec2::ZERO; 8];
    let mut best_f = None;
    let mut best_cnt = 0usize;

    for _ in 0..iters {
        rng.sample_distinct(n, 8, &mut sample);
        for k in 0..8 {
            s1[k] = pts1[sample[k]];
            s2[k] = pts2[sample[k]];
        }
        let Some(f) = fit_fundamental_8pt(&s1, &s2) else {
            continue;
        };
        let mut cnt = 0usize;
        for i in 0..n {
            if sampson_error_f(f, pts1[i], pts2[i]) <= thresh_px {
                cnt += 1;
            }
        }
        if cnt > best_cnt {
            best_cnt = cnt;
            best_f = Some(f);
        }
    }
    let mut f_final = best_f?;
    let mut errs: Vec<f64> = (0..n).map(|i| sampson_error_f(f_final, pts1[i], pts2[i])).collect();
    let mut mask: Vec<bool> = errs.iter().map(|&e| e <= thresh_px).collect();
    if best_cnt >= 10 {
        let in1: Vec<DVec2> = (0..n).filter(|&i| mask[i]).map(|i| pts1[i]).collect();
        let in2: Vec<DVec2> = (0..n).filter(|&i| mask[i]).map(|i| pts2[i]).collect();
        if let Some(fref) = fit_fundamental_8pt(&in1, &in2) {
            let rerrs: Vec<f64> = (0..n).map(|i| sampson_error_f(fref, pts1[i], pts2[i])).collect();
            let rmask: Vec<bool> = rerrs.iter().map(|&e| e <= thresh_px).collect();
            let rcnt = rmask.iter().filter(|&&b| b).count();
            if rcnt >= best_cnt {
                f_final = fref;
                errs = rerrs;
                mask = rmask;
            }
        }
    }
    let diag_b = w2.hypot(h2);
    let coh = neighborhood_coherent(pts1, pts2, &mask, diag_b);
    Some((f_final, coh, errs))
}

/// Andrew's monotone chain 2D convex hull polygon area normalized by `w * h`.
fn convex_hull_area_frac(pts: &[DVec2], w: f64, h: f64) -> f64 {
    if pts.len() < 3 || w <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let mut p: Vec<DVec2> = pts.to_vec();
    p.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    let cross = |o: DVec2, a: DVec2, b: DVec2| (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

    let mut lower: Vec<DVec2> = Vec::new();
    for &pt in &p {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], pt) <= 0.0 {
            lower.pop();
        }
        lower.push(pt);
    }
    let mut upper: Vec<DVec2> = Vec::new();
    for &pt in p.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], pt) <= 0.0 {
            upper.pop();
        }
        upper.push(pt);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    if lower.len() < 3 {
        return 0.0;
    }
    let mut area2 = 0.0;
    for i in 0..lower.len() {
        let a = lower[i];
        let b = lower[(i + 1) % lower.len()];
        area2 += a.x * b.y - b.x * a.y;
    }
    (0.5 * area2.abs()) / (w * h)
}

fn median_f64(mut vals: Vec<f64>) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    Some(vals[vals.len() / 2])
}

fn iqr_f64(mut vals: Vec<f64>) -> f64 {
    if vals.len() < 4 {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    let q25 = vals[vals.len() / 4];
    let q75 = vals[(3 * vals.len()) / 4];
    (q75 - q25).abs()
}

/// Derive Essential matrix `E = K_b^T F K_a` and test 4-way cheirality + triangulation parallax.
fn evaluate_essential_poses(
    f_mat: DMat3,
    pts1: &[DVec2],
    pts2: &[DVec2],
    inlier_mask: &[bool],
    k1: &Intrinsics,
    k2: &Intrinsics,
) -> (Vec<RelativePoseHypothesis>, f64, f64) {
    let k1_m = DMat3::from_cols(
        DVec3::new(k1.fx, 0.0, 0.0),
        DVec3::new(0.0, k1.fy, 0.0),
        DVec3::new(k1.cx, k1.cy, 1.0),
    );
    let k2_m = DMat3::from_cols(
        DVec3::new(k2.fx, 0.0, 0.0),
        DVec3::new(0.0, k2.fy, 0.0),
        DVec3::new(k2.cx, k2.cy, 1.0),
    );
    let e_raw = k2_m.transpose() * f_mat * k1_m;
    let (mut u, s, mut v) = svd_3x3(e_raw);
    if !s[0].is_finite() || s[0] < 1e-12 {
        return (Vec::new(), 0.0, 0.0);
    }
    if u.determinant() < 0.0 {
        u = DMat3::from_cols(u.x_axis, u.y_axis, -u.z_axis);
    }
    if v.determinant() < 0.0 {
        v = DMat3::from_cols(v.x_axis, v.y_axis, -v.z_axis);
    }
    let w_mat = DMat3::from_cols(
        DVec3::new(0.0, 1.0, 0.0),
        DVec3::new(-1.0, 0.0, 0.0),
        DVec3::new(0.0, 0.0, 1.0),
    );
    let r1 = project_so3(u * w_mat * v.transpose());
    let r2 = project_so3(u * w_mat.transpose() * v.transpose());
    let t = u.z_axis.normalize_or_zero();
    if t.length_squared() < 0.5 {
        return (Vec::new(), 0.0, 0.0);
    }

    let inliers: Vec<usize> = (0..inlier_mask.len()).filter(|&i| inlier_mask[i]).collect();
    if inliers.is_empty() {
        return (Vec::new(), 0.0, 0.0);
    }
    let pose_a = CameraPose::IDENTITY;
    let candidates = [(r1, t), (r1, -t), (r2, t), (r2, -t)];
    let mut hyps = Vec::new();

    for (cid, (r_b, t_b)) in candidates.iter().enumerate() {
        let pose_b = CameraPose { r: *r_b, t: *t_b };
        let c_b = pose_b.center();
        let mut cheiral_cnt = 0usize;
        let mut parallaxes = Vec::new();
        let mut reproj_errs = Vec::new();
        for &idx in &inliers {
            let x1 = k1.unproject(pts1[idx]);
            let x2 = k2.unproject(pts2[idx]);
            let Some(p3) = triangulate_multi_dlt(&[(pose_a, x1), (pose_b, x2)]) else {
                continue;
            };
            let pc_a = pose_a.world_to_cam(p3);
            let pc_b = pose_b.world_to_cam(p3);
            if pc_a.z <= 1e-4 || pc_b.z <= 1e-4 || pc_a.z > 500.0 || pc_b.z > 500.0 {
                continue;
            }
            let Some(pr1) = pose_a.project(k1, p3) else { continue };
            let Some(pr2) = pose_b.project(k2, p3) else { continue };
            let err = 0.5 * ((pr1 - pts1[idx]).length() + (pr2 - pts2[idx]).length());
            if !err.is_finite() || err > 12.0 {
                continue;
            }
            let ray_a = p3.normalize_or_zero();
            let ray_b = (p3 - c_b).normalize_or_zero();
            let angle_deg = ray_a.dot(ray_b).clamp(-1.0, 1.0).acos().to_degrees();
            cheiral_cnt += 1;
            parallaxes.push(angle_deg);
            reproj_errs.push(err);
        }
        if cheiral_cnt > 0 {
            let med_par = median_f64(parallaxes).unwrap_or(0.0);
            let med_err = median_f64(reproj_errs).unwrap_or(99.0);
            hyps.push(RelativePoseHypothesis {
                hypothesis_id: format!("pose_{}", cid),
                rotation_row_major: mat_to_row_major(*r_b),
                translation_unit: [round_dp(t_b.x, 6), round_dp(t_b.y, 6), round_dp(t_b.z, 6)],
                cheirality_inliers: cheiral_cnt,
                median_parallax_deg: round_dp(med_par, 3),
                median_reproj_err_px: round_dp(med_err, 3),
            });
        }
    }

    hyps.sort_by(|a, b| {
        b.cheirality_inliers
            .cmp(&a.cheirality_inliers)
            .then_with(|| a.median_reproj_err_px.total_cmp(&b.median_reproj_err_px))
    });
    if hyps.is_empty() {
        return (Vec::new(), 0.0, 0.0);
    }
    let best_inliers = hyps[0].cheirality_inliers;
    let best_parallax = hyps[0].median_parallax_deg;
    let pos_ratio = best_inliers as f64 / inliers.len() as f64;
    // Keep top hypothesis + optional near-tied runner-up (alternative pose hypothesis preservation)
    hyps.retain(|h| h.cheirality_inliers * 10 >= best_inliers * 7);
    hyps.truncate(2);
    (hyps, best_parallax, pos_ratio)
}

fn attribute_region_pairs(
    pts1: &[DVec2],
    pts2: &[DVec2],
    mask: &[bool],
    a: &PreparedView,
    b: &PreparedView,
) -> Vec<RegionPairCount> {
    if a.meta.region_boxes.is_empty() || b.meta.region_boxes.is_empty() {
        return Vec::new();
    }
    let mut counts: BTreeMap<(String, String), usize> = BTreeMap::new();
    let wa = a.w as f64;
    let ha = a.h as f64;
    let wb = b.w as f64;
    let hb = b.h as f64;
    for i in 0..mask.len() {
        if !mask[i] {
            continue;
        }
        let (nax, nay) = (pts1[i].x / wa, pts1[i].y / ha);
        let (nbx, nby) = (pts2[i].x / wb, pts2[i].y / hb);
        let hit_a = a.meta.region_boxes.iter().find(|r| {
            let bb = r.bbox_norm;
            nax >= bb[0].min(bb[2]) && nax <= bb[0].max(bb[2]) && nay >= bb[1].min(bb[3]) && nay <= bb[1].max(bb[3])
        });
        let hit_b = b.meta.region_boxes.iter().find(|r| {
            let bb = r.bbox_norm;
            nbx >= bb[0].min(bb[2]) && nbx <= bb[0].max(bb[2]) && nby >= bb[1].min(bb[3]) && nby <= bb[1].max(bb[3])
        });
        if let (Some(ra), Some(rb)) = (hit_a, hit_b) {
            *counts.entry((ra.obs_id.clone(), rb.obs_id.clone())).or_insert(0) += 1;
        }
    }
    counts
        .into_iter()
        .map(|((src_obs, dst_obs), inliers)| RegionPairCount {
            src_obs,
            dst_obs,
            inliers,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Pairwise Decision & F6/F7 Repeat Guards
// ---------------------------------------------------------------------------

fn match_and_verify_pair(
    a: &PreparedView,
    b: &PreparedView,
    ransac_iters: usize,
    seed: u64,
) -> ViewLink {
    let t0 = Instant::now();

    // 0. Exact duplicate decoded image check (duplicate_view contributes 1 witness only!)
    let pixel_hash_dup = match (&a.meta.pixel_hash, &b.meta.pixel_hash) {
        (Some(ha), Some(hb)) if !ha.is_empty() && ha.eq_ignore_ascii_case(hb) => true,
        _ => false,
    };
    if pixel_hash_dup || (a.fingerprint == b.fingerprint && a.w == b.w && a.h == b.h && a.raw_bytes == b.raw_bytes) {
        return ViewLink {
            src_ref: a.meta.ref_id.clone(),
            dst_ref: b.meta.ref_id.clone(),
            status: ViewLinkStatus::DuplicateView,
            best_model: "none".to_string(),
            camera_support: CameraSupport {
                usable_for_3d_pose: false,
                usable_for_planar_transfer: false,
                median_parallax_deg: 0.0,
                positive_depth_ratio: 0.0,
                conditioning: "none".to_string(),
                relative_poses: Vec::new(),
                homography_row_major: None,
            },
            support: ViewLinkSupport {
                mnn_count: 0,
                lowe_kept: 0,
                homography_inliers: 0,
                secondary_homography_inliers: 0,
                secondary_f_consistent: false,
                fundamental_inliers: 0,
                inlier_ratio: 0.0,
                hull_area_a: 0.0,
                hull_area_b: 0.0,
                median_err_px: None,
                copy_ambiguity_frac: 0.0,
                strong_repeat_count: 0,
                disparity_iqr_frac: 0.0,
                region_pair_counts: Vec::new(),
            },
            declined_reasons: vec!["duplicate_pixel_content".to_string()],
            uncertainty: vec!["single_independent_witness_only".to_string()],
            elapsed_ms: round_dp(t0.elapsed().as_secs_f64() * 1000.0, 2),
        };
    }

    let mr = match_rootsift(&a.features, &b.features);
    let n = mr.pairs.len();
    let is_rep_lowe = mr.strong_total >= 25 && mr.copy_ambiguity_frac >= 0.55;

    if n < 6 {
        let status = if is_rep_lowe {
            ViewLinkStatus::AmbiguousRepeat
        } else {
            ViewLinkStatus::RefusedUnrelated
        };
        return ViewLink {
            src_ref: a.meta.ref_id.clone(),
            dst_ref: b.meta.ref_id.clone(),
            status,
            best_model: "none".to_string(),
            camera_support: CameraSupport {
                usable_for_3d_pose: false,
                usable_for_planar_transfer: false,
                median_parallax_deg: 0.0,
                positive_depth_ratio: 0.0,
                conditioning: "none".to_string(),
                relative_poses: Vec::new(),
                homography_row_major: None,
            },
            support: ViewLinkSupport {
                mnn_count: mr.mnn_count,
                lowe_kept: n,
                homography_inliers: 0,
                secondary_homography_inliers: 0,
                secondary_f_consistent: false,
                fundamental_inliers: 0,
                inlier_ratio: 0.0,
                hull_area_a: 0.0,
                hull_area_b: 0.0,
                median_err_px: None,
                copy_ambiguity_frac: round_dp(mr.copy_ambiguity_frac, 4),
                strong_repeat_count: mr.strong_total,
                disparity_iqr_frac: 0.0,
                region_pair_counts: Vec::new(),
            },
            declined_reasons: vec![if is_rep_lowe {
                "repeated_motif_ambiguity".to_string()
            } else {
                "insufficient_geometric_inliers".to_string()
            }],
            uncertainty: vec![if is_rep_lowe {
                "copy_ambiguity".to_string()
            } else {
                "camera_unregistered".to_string()
            }],
            elapsed_ms: round_dp(t0.elapsed().as_secs_f64() * 1000.0, 2),
        };
    }

    let pts1: Vec<DVec2> = mr.pairs.iter().map(|&(i, _)| DVec2::new(a.features[i].x, a.features[i].y)).collect();
    let pts2: Vec<DVec2> = mr.pairs.iter().map(|&(_, j)| DVec2::new(b.features[j].x, b.features[j].y)).collect();
    let (wa, ha) = (a.w as f64, a.h as f64);
    let (wb, hb) = (b.w as f64, b.h as f64);

    const H_THRESH: f64 = 4.5;
    const F_THRESH: f64 = 3.0;
    const MIN_H_INLIERS: usize = 14;
    const MIN_F_INLIERS: usize = 18;
    const MIN_INLIER_RATIO: f64 = 0.35;
    const MIN_HULL_AREA: f64 = 0.04;

    let h_res = ransac_homography(&pts1, &pts2, wa, ha, H_THRESH, ransac_iters, seed);
    let f_res = ransac_fundamental(&pts1, &pts2, wb, hb, F_THRESH, ransac_iters, seed ^ 0x1337);

    let h1_cnt = h_res.as_ref().map(|(_, m, _)| m.iter().filter(|&&v| v).count()).unwrap_or(0);
    let f_cnt = f_res.as_ref().map(|(_, m, _)| m.iter().filter(|&&v| v).count()).unwrap_or(0);

    // F6-fixed Dual-Homography check: run H2 on remaining matches and verify whether H2 is
    // inconsistent with F (genuine 2nd 3D plane satisfies F; repeated tiled warp does NOT!).
    let mut h2_cnt = 0usize;
    let mut secondary_f_consistent = false;
    if let Some((h1_mat, h1_mask, _)) = h_res.as_ref() {
        if h1_cnt >= 10 {
            let rem_idx: Vec<usize> = (0..n).filter(|&i| !h1_mask[i]).collect();
            if rem_idx.len() >= 10 {
                let r1: Vec<DVec2> = rem_idx.iter().map(|&i| pts1[i]).collect();
                let r2: Vec<DVec2> = rem_idx.iter().map(|&i| pts2[i]).collect();
                if let Some((h2_mat, h2_mask, _)) = ransac_homography(&r1, &r2, wa, ha, H_THRESH, 600, seed ^ 0xBEEF) {
                    // Check warp separation >= 18px on interior 4x4 grid
                    let mut shifts = Vec::with_capacity(16);
                    for gy in 0..4 {
                        let y = ha * (0.25 + 0.5 * (gy as f64) / 3.0);
                        for gx in 0..4 {
                            let x = wa * (0.25 + 0.5 * (gx as f64) / 3.0);
                            let p1 = (*h1_mat) * DVec3::new(x, y, 1.0);
                            let p2 = h2_mat * DVec3::new(x, y, 1.0);
                            if p1.z.abs() > 1e-6 && p2.z.abs() > 1e-6 {
                                let d = (DVec2::new(p1.x / p1.z, p1.y / p1.z) - DVec2::new(p2.x / p2.z, p2.y / p2.z)).length();
                                shifts.push(d);
                            }
                        }
                    }
                    if median_f64(shifts).unwrap_or(0.0) >= 18.0 {
                        let h2_inliers: Vec<usize> = (0..h2_mask.len()).filter(|&k| h2_mask[k]).map(|k| rem_idx[k]).collect();
                        h2_cnt = h2_inliers.len();
                        if let Some((f_mat, _, _)) = f_res.as_ref() {
                            if h2_cnt > 0 {
                                let on_f = h2_inliers
                                    .iter()
                                    .filter(|&&idx| sampson_error_f(*f_mat, pts1[idx], pts2[idx]) <= F_THRESH)
                                    .count();
                                secondary_f_consistent = (on_f as f64 / h2_cnt as f64) >= 0.70;
                            }
                        }
                    }
                }
            }
        }
    }

    let prefer_h = h1_cnt >= MIN_H_INLIERS && (h1_cnt as f64) >= 0.80 * (f_cnt as f64);
    let (best_model, active_mask, active_errs, active_inliers) = if prefer_h {
        let (_, m, e) = h_res.as_ref().unwrap();
        ("homography", m.clone(), e.clone(), h1_cnt)
    } else if f_cnt >= MIN_F_INLIERS {
        let (_, m, e) = f_res.as_ref().unwrap();
        ("fundamental", m.clone(), e.clone(), f_cnt)
    } else if h1_cnt >= f_cnt && h_res.is_some() {
        let (_, m, e) = h_res.as_ref().unwrap();
        ("homography", m.clone(), e.clone(), h1_cnt)
    } else if let Some((_, m, e)) = f_res.as_ref() {
        ("fundamental", m.clone(), e.clone(), f_cnt)
    } else {
        ("none", vec![false; n], vec![1e6; n], 0)
    };

    let inl_pts1: Vec<DVec2> = (0..n).filter(|&i| active_mask[i]).map(|i| pts1[i]).collect();
    let inl_pts2: Vec<DVec2> = (0..n).filter(|&i| active_mask[i]).map(|i| pts2[i]).collect();
    let inl_errs: Vec<f64> = (0..n).filter(|&i| active_mask[i]).map(|i| active_errs[i]).collect();

    let hull_a = convex_hull_area_frac(&inl_pts1, wa, ha);
    let hull_b = convex_hull_area_frac(&inl_pts2, wb, hb);
    let med_err = median_f64(inl_errs).map(|v| round_dp(v, 3));
    let inlier_ratio = active_inliers as f64 / (n.max(1) as f64);

    // F7-fixed disparity jump metric on active inliers (catches epipolar-aligned repeated panels!)
    let dx_vals: Vec<f64> = inl_pts1.iter().zip(inl_pts2.iter()).map(|(p1, p2)| p2.x - p1.x).collect();
    let dy_vals: Vec<f64> = inl_pts1.iter().zip(inl_pts2.iter()).map(|(p1, p2)| p2.y - p1.y).collect();
    let disparity_iqr_frac = (iqr_f64(dx_vals) / wa.max(wb)).max(iqr_f64(dy_vals) / ha.max(hb));

    // Evaluate Essential 4-way cheirality & parallax when F exists
    let (poses, med_parallax, pos_depth_ratio) = if let Some((f_mat, f_mask, _)) = f_res.as_ref() {
        if f_cnt >= 12 {
            evaluate_essential_poses(*f_mat, &pts1, &pts2, f_mask, &a.intrinsics, &b.intrinsics)
        } else {
            (Vec::new(), 0.0, 0.0)
        }
    } else {
        (Vec::new(), 0.0, 0.0)
    };

    // Repeat ambiguity guards (F6 + F7 fixed)
    let repeat_by_dual_inconsistent =
        h1_cnt >= 10 && !secondary_f_consistent && (h2_cnt as f64) >= (0.55 * h1_cnt as f64).max(10.0);
    let repeat_by_lowe = is_rep_lowe && active_inliers < 60;
    let repeat_by_epipolar_panels = best_model == "fundamental"
        && f_cnt >= MIN_F_INLIERS
        && (h1_cnt as f64) < 0.45 * (f_cnt as f64)
        && disparity_iqr_frac > 0.25
        && (mr.copy_ambiguity_frac >= 0.15 || mr.strong_total >= 25);

    let min_req = if best_model == "homography" { MIN_H_INLIERS } else { MIN_F_INLIERS };
    let passes_count = active_inliers >= min_req && inlier_ratio >= MIN_INLIER_RATIO;
    let passes_spread = hull_a.min(hull_b) >= MIN_HULL_AREA;

    let mut declined_reasons = Vec::new();
    let mut uncertainty = Vec::new();
    let best_cheiral = poses.first().map(|p| p.cheirality_inliers).unwrap_or(0);
    let usable_3d = passes_count
        && passes_spread
        && best_cheiral >= 12
        && pos_depth_ratio >= 0.65
        && med_parallax >= 1.8;

    let status = if repeat_by_dual_inconsistent || repeat_by_lowe || repeat_by_epipolar_panels {
        if repeat_by_epipolar_panels {
            declined_reasons.push("epipolar_aligned_repeat_ambiguity".to_string());
        } else {
            declined_reasons.push("repeated_motif_ambiguity".to_string());
        }
        uncertainty.push("copy_ambiguity".to_string());
        ViewLinkStatus::AmbiguousRepeat
    } else if passes_count && passes_spread {
        if usable_3d {
            uncertainty.push("uncalibrated_scale".to_string());
            if poses.len() > 1 {
                uncertainty.push("alternative_pose_hypotheses".to_string());
            }
            ViewLinkStatus::RegisteredOverlap
        } else if h1_cnt >= MIN_H_INLIERS && med_parallax < 1.5 {
            declined_reasons.push("low_parallax_planar_or_rotation".to_string());
            uncertainty.push("planar_transfer_only".to_string());
            let pure_rot = h_res
                .as_ref()
                .map(|(hm, _, _)| is_pure_rotation_homography(*hm, &a.intrinsics, &b.intrinsics))
                .unwrap_or(false);
            if pure_rot && med_parallax < 0.8 && (f_cnt == 0 || h1_cnt >= (f_cnt * 85) / 100) {
                ViewLinkStatus::PurePanRotation
            } else {
                ViewLinkStatus::PlanarOnly
            }
        } else if h1_cnt >= MIN_H_INLIERS {
            declined_reasons.push("weak_3d_cheirality_planar_only".to_string());
            uncertainty.push("planar_transfer_only".to_string());
            ViewLinkStatus::PlanarOnly
        } else {
            declined_reasons.push("weak_3d_parallax_or_cheirality".to_string());
            uncertainty.push("camera_unregistered".to_string());
            ViewLinkStatus::LowOverlapOrWeak
        }
    } else if passes_count && !passes_spread {
        declined_reasons.push("insufficient_spatial_hull_coverage".to_string());
        uncertainty.push("narrow_overlap_sliver".to_string());
        ViewLinkStatus::LowOverlapOrWeak
    } else if active_inliers >= min_req.saturating_sub(4).max(10)
        && inlier_ratio >= 0.30
        && hull_a.min(hull_b) >= 0.015
    {
        declined_reasons.push("weak_geometric_support".to_string());
        uncertainty.push("camera_unregistered".to_string());
        ViewLinkStatus::LowOverlapOrWeak
    } else {
        declined_reasons.push("insufficient_geometric_inliers".to_string());
        uncertainty.push("camera_unregistered".to_string());
        ViewLinkStatus::RefusedUnrelated
    };

    let usable_for_3d_pose = status == ViewLinkStatus::RegisteredOverlap;
    let usable_for_planar_transfer =
        matches!(status, ViewLinkStatus::RegisteredOverlap | ViewLinkStatus::PlanarOnly) && h1_cnt >= MIN_H_INLIERS;
    let conditioning = if usable_for_3d_pose {
        if med_parallax >= 4.0 && hull_a.min(hull_b) >= 0.12 {
            "well_conditioned"
        } else {
            "weak_baseline"
        }
    } else if status == ViewLinkStatus::PlanarOnly {
        "planar_only"
    } else if status == ViewLinkStatus::PurePanRotation {
        "degenerate"
    } else {
        "none"
    };

    let region_pair_counts = if usable_for_3d_pose || usable_for_planar_transfer {
        attribute_region_pairs(&pts1, &pts2, &active_mask, a, b)
    } else {
        Vec::new()
    };

    ViewLink {
        src_ref: a.meta.ref_id.clone(),
        dst_ref: b.meta.ref_id.clone(),
        status,
        best_model: if active_inliers > 0 { best_model.to_string() } else { "none".to_string() },
        camera_support: CameraSupport {
            usable_for_3d_pose,
            usable_for_planar_transfer,
            median_parallax_deg: round_dp(med_parallax, 3),
            positive_depth_ratio: round_dp(pos_depth_ratio, 4),
            conditioning: conditioning.to_string(),
            relative_poses: if usable_for_3d_pose { poses } else { Vec::new() },
            homography_row_major: if usable_for_planar_transfer {
                h_res.as_ref().map(|(h, _, _)| mat_to_row_major(*h))
            } else {
                None
            },
        },
        support: ViewLinkSupport {
            mnn_count: mr.mnn_count,
            lowe_kept: n,
            homography_inliers: h1_cnt,
            secondary_homography_inliers: h2_cnt,
            secondary_f_consistent,
            fundamental_inliers: f_cnt,
            inlier_ratio: round_dp(inlier_ratio, 4),
            hull_area_a: round_dp(hull_a, 4),
            hull_area_b: round_dp(hull_b, 4),
            median_err_px: med_err,
            copy_ambiguity_frac: round_dp(mr.copy_ambiguity_frac, 4),
            strong_repeat_count: mr.strong_total,
            disparity_iqr_frac: round_dp(disparity_iqr_frac, 4),
            region_pair_counts,
        },
        declined_reasons,
        uncertainty,
        elapsed_ms: round_dp(t0.elapsed().as_secs_f64() * 1000.0, 2),
    }
}

fn build_coordinate_frames(views: &[PreparedView], links: &[ViewLink]) -> Vec<CoordinateFrameSummary> {
    let mut idx_by_id = HashMap::new();
    for (i, v) in views.iter().enumerate() {
        idx_by_id.insert(v.meta.ref_id.as_str(), i);
    }
    let mut parent: Vec<usize> = (0..views.len()).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for link in links {
        if link.status == ViewLinkStatus::RegisteredOverlap && link.camera_support.usable_for_3d_pose {
            if let (Some(&ia), Some(&ib)) = (
                idx_by_id.get(link.src_ref.as_str()),
                idx_by_id.get(link.dst_ref.as_str()),
            ) {
                let ra = find(&mut parent, ia);
                let rb = find(&mut parent, ib);
                if ra != rb {
                    if ra < rb {
                        parent[rb] = ra;
                    } else {
                        parent[ra] = rb;
                    }
                }
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for i in 0..views.len() {
        let root = find(&mut parent, i);
        groups.entry(root).or_default().push(views[i].meta.ref_id.clone());
    }
    groups
        .into_values()
        .map(|mut ref_ids| {
            ref_ids.sort();
            let frame_id = format!("frame_{}", ref_ids[0]);
            CoordinateFrameSummary {
                frame_id,
                ref_ids,
                relative_scale_only: true,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Unit Tests (zero external image fixtures, deterministic procedural scenes)
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    fn make_textured_scene(w: u32, h: u32, seed: u64) -> GrayImage {
        let mut rng = Rng::new(seed);
        let mut img = GrayImage::from_pixel(w, h, Luma([128u8]));
        // Draw crisp deterministic non-repeating geometric markers + multi-scale texture
        for y in 0..h {
            for x in 0..w {
                let fx = x as f64 / w as f64;
                let fy = y as f64 / h as f64;
                let base = 128.0
                    + 28.0 * (fx * 11.0 + fy * 7.0).sin()
                    + 20.0 * (fx * 23.0 - fy * 19.0).cos();
                let jitter = ((rng.next_u64() & 15) as f64) - 7.5;
                img.put_pixel(x, y, Luma([(base + jitter).clamp(15.0, 240.0) as u8]));
            }
        }
        for k in 0..32u32 {
            let cx = 28 + (rng.next_u64() as u32) % (w - 56);
            let cy = 28 + (rng.next_u64() as u32) % (h - 56);
            let rx = 8 + (rng.next_u64() as u32) % 18;
            let ry = 8 + (rng.next_u64() as u32) % 18;
            let val = if k % 2 == 0 { 22u8 } else { 235u8 };
            let inner = 255u8 - val;
            for y in cy.saturating_sub(ry)..=(cy + ry).min(h - 1) {
                for x in cx.saturating_sub(rx)..=(cx + rx).min(w - 1) {
                    let inside_inner =
                        x.abs_diff(cx) < rx / 2 && y.abs_diff(cy) < ry / 2;
                    img.put_pixel(x, y, Luma([if inside_inner { inner } else { val }]));
                }
            }
        }
        img
    }

    fn warp_homography(src: &GrayImage, h_src_to_dst: DMat3) -> GrayImage {
        let (w, ht) = src.dimensions();
        let h_inv = h_src_to_dst.inverse();
        let mut dst = GrayImage::from_pixel(w, ht, Luma([24u8]));
        for y in 0..ht {
            for x in 0..w {
                let p = h_inv * DVec3::new(x as f64, y as f64, 1.0);
                if p.z.abs() < 1e-6 {
                    continue;
                }
                let sx = p.x / p.z;
                let sy = p.y / p.z;
                if sx >= 0.0 && sy >= 0.0 && sx < (w - 1) as f64 && sy < (ht - 1) as f64 {
                    let x0 = sx.floor() as u32;
                    let y0 = sy.floor() as u32;
                    let fx = sx - x0 as f64;
                    let fy = sy - y0 as f64;
                    let v00 = src.get_pixel(x0, y0)[0] as f64;
                    let v10 = src.get_pixel(x0 + 1, y0)[0] as f64;
                    let v01 = src.get_pixel(x0, y0 + 1)[0] as f64;
                    let v11 = src.get_pixel(x0 + 1, y0 + 1)[0] as f64;
                    let v = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10)
                        + fy * ((1.0 - fx) * v01 + fx * v11);
                    dst.put_pixel(x, y, Luma([v.clamp(0.0, 255.0) as u8]));
                }
            }
        }
        dst
    }

    fn make_periodic_tile_wall(w: u32, h: u32, shift_x: u32, shift_y: u32) -> GrayImage {
        let mut img = GrayImage::from_pixel(w, h, Luma([185u8]));
        let period = 48u32;
        for y in 0..h {
            let ty = (y + shift_y) % period;
            for x in 0..w {
                let tx = (x + shift_x) % period;
                let v = if tx < 3 || ty < 3 {
                    30u8
                } else if tx.abs_diff(24) + ty.abs_diff(24) <= 13 && tx.abs_diff(24) + ty.abs_diff(24) >= 8 {
                    50u8
                } else if tx >= 8 && tx <= 14 && ty >= 8 && ty <= 14 {
                    20u8
                } else if tx >= 33 && tx <= 39 && ty >= 10 && ty <= 16 {
                    245u8
                } else {
                    185u8
                };
                img.put_pixel(x, y, Luma([v]));
            }
        }
        img
    }

    fn meta(id: &str) -> ReferenceViewInput {
        ReferenceViewInput {
            ref_id: id.to_string(),
            image_path: None,
            pixel_hash: None,
            intrinsics: None,
            fov_deg: Some(58.0),
            exclude_boxes_norm: Vec::new(),
            region_boxes: Vec::new(),
        }
    }

    #[test]
    fn known_transform_positive_passes_homography_with_subpixel_accuracy() {
        let a = make_textured_scene(360, 280, 101);
        let ang = 12.0f64.to_radians();
        let sc = 0.88;
        let (cx, cy) = (180.0, 140.0);
        let t_neg = DMat3::from_cols(DVec3::X, DVec3::Y, DVec3::new(-cx, -cy, 1.0));
        let t_pos = DMat3::from_cols(DVec3::X, DVec3::Y, DVec3::new(cx - 10.0, cy + 8.0, 1.0));
        let rot = DMat3::from_cols(
            DVec3::new(sc * ang.cos(), sc * ang.sin(), 0.0002),
            DVec3::new(-sc * ang.sin(), sc * ang.cos(), -0.0001),
            DVec3::Z,
        );
        let h_gt = t_pos * rot * t_neg;
        let b = warp_homography(&a, h_gt);

        let report = propose_view_links_from_images(
            &[
                DecodedReferenceView { meta: meta("ref_a"), gray: a },
                DecodedReferenceView { meta: meta("ref_b"), gray: b },
            ],
            &LinkBudget::default(),
        )
        .unwrap();
        assert_eq!(report.links.len(), 1);
        let link = &report.links[0];
        assert!(
            matches!(link.status, ViewLinkStatus::RegisteredOverlap | ViewLinkStatus::PlanarOnly),
            "expected verified overlap/planar link, got {:?}",
            link.status
        );
        assert!(link.support.homography_inliers >= 14);
        assert!(link.camera_support.usable_for_planar_transfer);
    }

    #[test]
    fn unrelated_scenes_are_cleanly_refused_with_separate_frames() {
        let a = make_textured_scene(360, 280, 201);
        let b = make_textured_scene(360, 280, 999);
        let report = propose_view_links_from_images(
            &[
                DecodedReferenceView { meta: meta("ref_a"), gray: a },
                DecodedReferenceView { meta: meta("ref_b"), gray: b },
            ],
            &LinkBudget::default(),
        )
        .unwrap();
        assert_eq!(report.links[0].status, ViewLinkStatus::RefusedUnrelated);
        assert!(!report.links[0].camera_support.usable_for_3d_pose);
        assert_eq!(report.coordinate_frames.len(), 2);
    }

    #[test]
    fn duplicate_images_flagged_as_duplicate_view_and_not_3d_baseline() {
        let a = make_textured_scene(320, 240, 303);
        let b = a.clone();
        let report = propose_view_links_from_images(
            &[
                DecodedReferenceView { meta: meta("ref_1"), gray: a },
                DecodedReferenceView { meta: meta("ref_2"), gray: b },
            ],
            &LinkBudget::default(),
        )
        .unwrap();
        assert_eq!(report.links[0].status, ViewLinkStatus::DuplicateView);
        assert_eq!(report.coordinate_frames.len(), 2);
    }

    #[test]
    fn repeated_periodic_pattern_abstains_as_ambiguous_repeat() {
        let a = make_periodic_tile_wall(360, 280, 0, 0);
        let b = make_periodic_tile_wall(360, 280, 22, 14);
        let report = propose_view_links_from_images(
            &[
                DecodedReferenceView { meta: meta("ref_tile_a"), gray: a },
                DecodedReferenceView { meta: meta("ref_tile_b"), gray: b },
            ],
            &LinkBudget::default(),
        )
        .unwrap();
        assert_eq!(report.links[0].status, ViewLinkStatus::AmbiguousRepeat);
        assert!(!report.links[0].camera_support.usable_for_3d_pose);
    }

    #[test]
    fn reorder_invariance_holds_across_input_permutations() {
        let a = make_textured_scene(300, 240, 401);
        let b = make_textured_scene(300, 240, 402);
        let r1 = propose_view_links_from_images(
            &[
                DecodedReferenceView { meta: meta("ref_a"), gray: a.clone() },
                DecodedReferenceView { meta: meta("ref_b"), gray: b.clone() },
            ],
            &LinkBudget::default(),
        )
        .unwrap();
        let r2 = propose_view_links_from_images(
            &[
                DecodedReferenceView { meta: meta("ref_b"), gray: b },
                DecodedReferenceView { meta: meta("ref_a"), gray: a },
            ],
            &LinkBudget::default(),
        )
        .unwrap();
        assert_eq!(r1.links[0].src_ref, r2.links[0].src_ref);
        assert_eq!(r1.links[0].dst_ref, r2.links[0].dst_ref);
        assert_eq!(r1.links[0].status, r2.links[0].status);
        assert_eq!(r1.coordinate_frames.len(), r2.coordinate_frames.len());
    }

    #[test]
    fn narrow_corner_overlap_sliver_is_refused_by_convex_hull_gate() {
        let mut a = GrayImage::from_pixel(360, 280, Luma([120u8]));
        let mut b = GrayImage::from_pixel(360, 280, Luma([120u8]));
        // 64x60 / (360x280) = 0.0381 < 0.04 MIN_HULL_AREA even at outer corners.
        let patch = make_textured_scene(64, 60, 777);
        for y in 0..60 {
            for x in 0..64 {
                let p = *patch.get_pixel(x, y);
                a.put_pixel(16 + x, 16 + y, p);
                b.put_pixel(24 + x, 20 + y, p);
            }
        }
        let report = propose_view_links_from_images(
            &[
                DecodedReferenceView { meta: meta("ref_sliver_a"), gray: a },
                DecodedReferenceView { meta: meta("ref_sliver_b"), gray: b },
            ],
            &LinkBudget::default(),
        )
        .unwrap();
        let link = &report.links[0];
        assert!(
            matches!(link.status, ViewLinkStatus::LowOverlapOrWeak | ViewLinkStatus::RefusedUnrelated),
            "expected sliver overlap to be declined, got {:?}",
            link.status
        );
        assert!(!link.camera_support.usable_for_3d_pose);
    }
}
