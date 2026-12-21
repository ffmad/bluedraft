//! Triangle-exact 3D source probe (`bluedraft.source-probe.v1`).
//!
//! Pure in-memory geometry analysis (no path I/O or external processes):
//!   - Exact scanline/plane triangle intersections producing sorted disjoint signed `[lo, hi]`
//!     intervals (preserving holes, asymmetry, and offsets, invariant under retessellation).
//!   - Shared-grid orthographic rasterization matching `mesh::OrthoView::project` plus explicit
//!     `bottom = (+x, +z, -y)` with row-major visibility RLE (`common`, `reference_only`,
//!     `candidate_only`, `unknown`, `background`).
//!   - Exact mirrored opposing-ray pairing separating rigid translation (`candidate - reference`)
//!     from total thickness delta (`> 0` outward growth on both sides), returning `null` for
//!     every unobservable axis.
//!   - Translation-compensated connected-component residual & silhouette peaks (`bbox_px` top-left
//!     exclusive maxima) that surface localized `<10%` latches/defects without histogram masking.

use anyhow::{bail, Result};
use glam::DVec3;
use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};

use crate::mesh::{Aabb, TriMesh};

pub const SOURCE_PROBE_SCHEMA: &str = "bluedraft.source-probe.v1";
pub const SECTION_TOLERANCE: f64 = 1e-4;
const MIN_RESOLUTION: usize = 16;
const MAX_RESOLUTION: usize = 512;
const MAX_SLICES: usize = 256;
const MIN_PEAKS: usize = 1;
const MAX_PEAKS: usize = 32;
const MAX_TRIANGLES_TOTAL: usize = 400_000;
const PAD_FRAC: f64 = 0.08;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ProbeView {
    Front,
    Back,
    Right,
    Left,
    Top,
    Bottom,
}

impl ProbeView {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "front" => Ok(Self::Front),
            "back" => Ok(Self::Back),
            "right" => Ok(Self::Right),
            "left" => Ok(Self::Left),
            "top" => Ok(Self::Top),
            "bottom" => Ok(Self::Bottom),
            _ => bail!("invalid view {:?}; expected front|back|right|left|top|bottom", s),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Front => "front",
            Self::Back => "back",
            Self::Right => "right",
            Self::Left => "left",
            Self::Top => "top",
            Self::Bottom => "bottom",
        }
    }

    /// Exact projection `(u_right, v_up, depth_toward_camera)` matching `mesh::OrthoView::project`
    /// for the first five views plus explicit `Bottom = (+x, +z, -y)`.
    #[inline]
    fn project(self, p: DVec3) -> DVec3 {
        match self {
            Self::Front => DVec3::new(p.x, p.y, p.z),
            Self::Back => DVec3::new(-p.x, p.y, -p.z),
            Self::Right => DVec3::new(-p.z, p.y, p.x),
            Self::Left => DVec3::new(p.z, p.y, -p.x),
            Self::Top => DVec3::new(p.x, -p.z, p.y),
            Self::Bottom => DVec3::new(p.x, p.z, -p.y),
        }
    }

    /// Unit vector pointing toward the camera in model XYZ.
    #[inline]
    fn toward_camera(self) -> DVec3 {
        match self {
            Self::Front => DVec3::Z,
            Self::Back => DVec3::NEG_Z,
            Self::Right => DVec3::X,
            Self::Left => DVec3::NEG_X,
            Self::Top => DVec3::Y,
            Self::Bottom => DVec3::NEG_Y,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScaleMode {
    Metric,
    Relative,
}

impl ScaleMode {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "metric" => Ok(Self::Metric),
            "relative" => Ok(Self::Relative),
            _ => bail!("invalid scale_mode {:?}; expected 'metric' or 'relative'", s),
        }
    }
    fn as_str(self) -> &'static str {
        match self {
            Self::Metric => "metric",
            Self::Relative => "relative",
        }
    }
    fn units_str(self) -> &'static str {
        match self {
            Self::Metric => "mm",
            Self::Relative => "relative",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Axis {
    X = 0,
    Y = 1,
    Z = 2,
}

impl Axis {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "x" => Ok(Self::X),
            "y" => Ok(Self::Y),
            "z" => Ok(Self::Z),
            _ => bail!("invalid axis {:?}; expected x|y|z", s),
        }
    }
    fn as_str(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        }
    }
    fn idx(self) -> usize {
        self as usize
    }
    fn remaining(a: Self, b: Self) -> Self {
        match 3 - a.idx() - b.idx() {
            0 => Self::X,
            1 => Self::Y,
            _ => Self::Z,
        }
    }
}

#[derive(Debug, Clone)]
struct SliceRequest {
    axis: Axis,
    at: f64,
    scan_axis: Axis,
    scan_at: f64,
}

struct ParsedOptions {
    views: Vec<ProbeView>,
    scale_mode: ScaleMode,
    resolution: usize,
    slices: Vec<SliceRequest>,
    max_peaks: usize,
}

fn parse_options(options: &Value) -> Result<ParsedOptions> {
    let obj = options
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("source_probe options must be a JSON object"))?;

    let views_arr = obj
        .get("views")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow::anyhow!("options.views must be a non-empty array of 1..=6 unique views"))?;
    if views_arr.is_empty() || views_arr.len() > 6 {
        bail!("options.views must contain 1..=6 views, got {}", views_arr.len());
    }
    let mut views = Vec::with_capacity(views_arr.len());
    let mut seen = HashSet::new();
    for item in views_arr {
        let s = item
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("options.views entries must be strings"))?;
        let v = ProbeView::parse(s)?;
        if !seen.insert(v) {
            bail!("duplicate view {:?} in options.views", s);
        }
        views.push(v);
    }

    let scale_str = obj
        .get("scale_mode")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("options.scale_mode is required ('metric' or 'relative')"))?;
    let scale_mode = ScaleMode::parse(scale_str)?;

    let resolution = match obj.get("resolution") {
        None | Some(Value::Null) => 128usize,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("options.resolution must be an integer in [16, 512]"))?;
            if !(MIN_RESOLUTION as u64..=MAX_RESOLUTION as u64).contains(&n) {
                bail!("options.resolution {} out of range [{}, {}]", n, MIN_RESOLUTION, MAX_RESOLUTION);
            }
            n as usize
        }
    };

    let max_peaks = match obj.get("max_peaks") {
        None | Some(Value::Null) => 8usize,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| anyhow::anyhow!("options.max_peaks must be an integer in [1, 32]"))?;
            if !(MIN_PEAKS as u64..=MAX_PEAKS as u64).contains(&n) {
                bail!("options.max_peaks {} out of range [{}, {}]", n, MIN_PEAKS, MAX_PEAKS);
            }
            n as usize
        }
    };

    let mut slices = Vec::new();
    if let Some(raw_slices) = obj.get("slices") {
        if !raw_slices.is_null() {
            let arr = raw_slices
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("options.slices must be an array"))?;
            if arr.len() > MAX_SLICES {
                bail!("options.slices length {} exceeds cap {}", arr.len(), MAX_SLICES);
            }
            for s in arr {
                let so = s
                    .as_object()
                    .ok_or_else(|| anyhow::anyhow!("each slice entry must be an object"))?;
                let axis = Axis::parse(
                    so.get("axis")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| anyhow::anyhow!("slice.axis is required"))?,
                )?;
                let scan_axis = Axis::parse(
                    so.get("scan_axis")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| anyhow::anyhow!("slice.scan_axis is required"))?,
                )?;
                if axis == scan_axis {
                    bail!("slice.axis and slice.scan_axis must be distinct (both {:?})", axis.as_str());
                }
                let at = so
                    .get("at")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| anyhow::anyhow!("slice.at must be a finite number"))?;
                let scan_at = so
                    .get("scan_at")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| anyhow::anyhow!("slice.scan_at must be a finite number"))?;
                if !at.is_finite() || !scan_at.is_finite() {
                    bail!("slice coordinates must be finite");
                }
                slices.push(SliceRequest {
                    axis,
                    at,
                    scan_axis,
                    scan_at,
                });
            }
        }
    }

    Ok(ParsedOptions {
        views,
        scale_mode,
        resolution,
        slices,
        max_peaks,
    })
}

fn validate_meshes(meshes: &[TriMesh], label: &str) -> Result<(Aabb, usize)> {
    let mut aabb = Aabb::empty();
    let mut tri_count = 0usize;
    for m in meshes {
        tri_count = tri_count
            .checked_add(m.tris.len())
            .ok_or_else(|| anyhow::anyhow!("{label} triangle count overflow"))?;
        for &v in &m.verts {
            if !v.x.is_finite() || !v.y.is_finite() || !v.z.is_finite() {
                bail!("{label} mesh {:?} contains non-finite vertex", m.name);
            }
            aabb.expand_point(v);
        }
        for &[i0, i1, i2] in &m.tris {
            if i0 >= m.verts.len() || i1 >= m.verts.len() || i2 >= m.verts.len() {
                bail!("{label} mesh {:?} has out-of-bounds triangle index", m.name);
            }
        }
    }
    if tri_count == 0 || !aabb.is_valid() {
        bail!("{label} mesh set is empty");
    }
    Ok((aabb, tri_count))
}

#[derive(Clone)]
struct DepthGrid {
    width: usize,
    height: usize,
    origin_u: f64,
    origin_v_top: f64,
    spacing: f64,
    depth_max: Vec<f64>,
    depth_min: Vec<f64>,
    well_hit: Vec<bool>,
    grazing_only: Vec<bool>,
    crossings: Vec<u16>,
}

impl DepthGrid {
    fn new(width: usize, height: usize, origin_u: f64, origin_v_top: f64, spacing: f64) -> Self {
        let n = width * height;
        Self {
            width,
            height,
            origin_u,
            origin_v_top,
            spacing,
            depth_max: vec![f64::NEG_INFINITY; n],
            depth_min: vec![f64::INFINITY; n],
            well_hit: vec![false; n],
            grazing_only: vec![false; n],
            crossings: vec![0; n],
        }
    }

    fn rasterize(&mut self, meshes: &[TriMesh], view: ProbeView, shift_model: DVec3) {
        let w = self.width;
        let h = self.height;
        let inv_s = 1.0 / self.spacing;
        let cam_dir = view.toward_camera();

        for m in meshes {
            for &[i0, i1, i2] in &m.tris {
                let p0 = m.verts[i0] + shift_model;
                let p1 = m.verts[i1] + shift_model;
                let p2 = m.verts[i2] + shift_model;

                let n_vec = (p1 - p0).cross(p2 - p0);
                let n_len = n_vec.length();
                if n_len < 1e-14 {
                    continue;
                }
                let cos_inc = (n_vec.dot(cam_dir) / n_len).abs();
                let is_grazing = cos_inc < 1e-3;

                let q0 = view.project(p0);
                let q1 = view.project(p1);
                let q2 = view.project(p2);

                let area2 = (q1.x - q0.x) * (q2.y - q0.y) - (q1.y - q0.y) * (q2.x - q0.x);
                if area2.abs() < 1e-12 {
                    continue;
                }
                let inv_area2 = 1.0 / area2;

                let u_min = q0.x.min(q1.x).min(q2.x);
                let u_max = q0.x.max(q1.x).max(q2.x);
                let v_min = q0.y.min(q1.y).min(q2.y);
                let v_max = q0.y.max(q1.y).max(q2.y);

                let c0 = (((u_min - self.origin_u) * inv_s - 0.5).floor() as isize).clamp(0, (w - 1) as isize) as usize;
                let c1 = (((u_max - self.origin_u) * inv_s - 0.5).ceil() as isize).clamp(0, (w - 1) as isize) as usize;
                let r0 = (((self.origin_v_top - v_max) * inv_s - 0.5).floor() as isize).clamp(0, (h - 1) as isize) as usize;
                let r1 = (((self.origin_v_top - v_min) * inv_s - 0.5).ceil() as isize).clamp(0, (h - 1) as isize) as usize;

                for row in r0..=r1 {
                    let py = self.origin_v_top - (row as f64 + 0.5) * self.spacing;
                    for col in c0..=c1 {
                        let px = self.origin_u + (col as f64 + 0.5) * self.spacing;
                        // Winding-invariant barycentric test with tiny tolerance for shared edges
                        let w0 = ((q1.x - px) * (q2.y - py) - (q1.y - py) * (q2.x - px)) * inv_area2;
                        let w1 = ((q2.x - px) * (q0.y - py) - (q2.y - py) * (q0.x - px)) * inv_area2;
                        let w2 = 1.0 - w0 - w1;
                        if w0 >= -1e-9 && w1 >= -1e-9 && w2 >= -1e-9 {
                            let d = w0 * q0.z + w1 * q1.z + w2 * q2.z;
                            let idx = row * w + col;
                            if is_grazing {
                                if !self.well_hit[idx] {
                                    self.grazing_only[idx] = true;
                                }
                            } else {
                                // Count distinct depth layers (avoid double-counting shared triangle edges)
                                let distinct = !self.well_hit[idx]
                                    || ((d - self.depth_max[idx]).abs() > 1e-6
                                        && (d - self.depth_min[idx]).abs() > 1e-6);
                                if distinct {
                                    self.crossings[idx] = self.crossings[idx].saturating_add(1);
                                }
                                self.well_hit[idx] = true;
                                self.grazing_only[idx] = false;
                                if d > self.depth_max[idx] {
                                    self.depth_max[idx] = d;
                                }
                                if d < self.depth_min[idx] {
                                    self.depth_min[idx] = d;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn is_likely_open_sheet(&self) -> bool {
        let mut hit_cells = 0usize;
        let mut single_layer = 0usize;
        for i in 0..self.well_hit.len() {
            if self.well_hit[i] {
                hit_cells += 1;
                if (self.depth_max[i] - self.depth_min[i]) <= 1e-5 {
                    single_layer += 1;
                }
            }
        }
        hit_cells > 0 && single_layer * 100 >= hit_cells * 95
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VisClass {
    Common,
    ReferenceOnly,
    CandidateOnly,
    Unknown,
    Background,
}

impl VisClass {
    fn as_str(self) -> &'static str {
        match self {
            Self::Common => "common",
            Self::ReferenceOnly => "reference_only",
            Self::CandidateOnly => "candidate_only",
            Self::Unknown => "unknown",
            Self::Background => "background",
        }
    }
}

fn classify_visibility(ref_g: &DepthGrid, cand_g: &DepthGrid) -> (Vec<VisClass>, [usize; 5]) {
    let n = ref_g.well_hit.len();
    let mut classes = Vec::with_capacity(n);
    let mut counts = [0usize; 5];
    for i in 0..n {
        let c = if ref_g.grazing_only[i] || cand_g.grazing_only[i] {
            VisClass::Unknown
        } else if ref_g.well_hit[i] && cand_g.well_hit[i] {
            VisClass::Common
        } else if ref_g.well_hit[i] {
            VisClass::ReferenceOnly
        } else if cand_g.well_hit[i] {
            VisClass::CandidateOnly
        } else {
            VisClass::Background
        };
        match c {
            VisClass::Common => counts[0] += 1,
            VisClass::ReferenceOnly => counts[1] += 1,
            VisClass::CandidateOnly => counts[2] += 1,
            VisClass::Unknown => counts[3] += 1,
            VisClass::Background => counts[4] += 1,
        }
        classes.push(c);
    }
    (classes, counts)
}

fn encode_rle(classes: &[VisClass]) -> Vec<Value> {
    if classes.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cur = classes[0];
    let mut run = 1usize;
    for &c in &classes[1..] {
        if c == cur {
            run += 1;
        } else {
            out.push(json!([cur.as_str(), run]));
            cur = c;
            run = 1;
        }
    }
    out.push(json!([cur.as_str(), run]));
    out
}

fn median(mut vals: Vec<f64>) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let m = vals.len();
    if m % 2 == 1 {
        Some(vals[m / 2])
    } else {
        Some(0.5 * (vals[m / 2 - 1] + vals[m / 2]))
    }
}

/// Pair exact mirrored opposing rays across `(pos_view, neg_view)` on the shared cubic grid.
/// Returns `(median_translation, median_thickness_delta, paired_count)`.
fn pair_opposing_rays(
    axis: Axis,
    pos_ref: &DepthGrid,
    pos_cand: &DepthGrid,
    neg_ref: &DepthGrid,
    neg_cand: &DepthGrid,
) -> (Option<f64>, Option<f64>, usize) {
    // Open single-sided sheets cannot separate translation from thickness via opposing faces.
    if pos_ref.is_likely_open_sheet()
        || pos_cand.is_likely_open_sheet()
        || neg_ref.is_likely_open_sheet()
        || neg_cand.is_likely_open_sheet()
    {
        return (None, None, 0);
    }
    let w = pos_ref.width;
    let h = pos_ref.height;
    let mut t_samples = Vec::new();
    let mut th_samples = Vec::new();

    for row in 0..h {
        for col in 0..w {
            let idx_p = row * w + col;
            if !pos_ref.well_hit[idx_p] || !pos_cand.well_hit[idx_p] {
                continue;
            }
            let (neg_col, neg_row) = match axis {
                // Right/Left & Front/Back mirror u -> -u, keep v -> +v
                Axis::X | Axis::Z => (w - 1 - col, row),
                // Top/Bottom keep u -> +u, mirror v -> -v
                Axis::Y => (col, h - 1 - row),
            };
            let idx_n = neg_row * w + neg_col;
            if !neg_ref.well_hit[idx_n] || !neg_cand.well_hit[idx_n] {
                continue;
            }
            let d_pos = pos_cand.depth_max[idx_p] - pos_ref.depth_max[idx_p];
            let d_neg = neg_cand.depth_max[idx_n] - neg_ref.depth_max[idx_n];
            t_samples.push(0.5 * (d_pos - d_neg));
            th_samples.push(d_pos + d_neg);
        }
    }
    let count = t_samples.len();
    if count == 0 {
        return (None, None, 0);
    }
    (median(t_samples), median(th_samples), count)
}

fn canonical_tri_key(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> [[i64; 3]; 3] {
    let q = |p: [f64; 3]| -> [i64; 3] {
        [
            (p[0] * 1e6).round() as i64,
            (p[1] * 1e6).round() as i64,
            (p[2] * 1e6).round() as i64,
        ]
    };
    let mut pts = [q(p0), q(p1), q(p2)];
    pts.sort();
    pts
}

fn union_intervals(mut all: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    if all.is_empty() {
        return all;
    }
    all.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    let mut merged: Vec<[f64; 2]> = Vec::with_capacity(all.len());
    for [lo, hi] in all {
        if hi - lo <= 1e-7 {
            continue;
        }
        if let Some(last) = merged.last_mut() {
            if lo - last[1] <= 1e-7 {
                last[1] = last[1].max(hi);
                continue;
            }
        }
        merged.push([clean_zero(lo), clean_zero(hi)]);
    }
    merged
}

/// Exact scanline-triangle intersection along `{ coord[axis] == at, coord[rem] == scan_at }`.
/// Computes exact closed intervals per `TriMesh` (deduplicating identical faces) and unions
/// across parts so overlapping multi-mesh assemblies never produce spurious interior gaps.
/// Returns `(intervals, is_closed_even, total_crossings)`.
fn extract_exact_slice_intervals(meshes: &[TriMesh], req: &SliceRequest) -> (Vec<[f64; 2]>, bool, usize) {
    let ax = req.axis.idx();
    let sc = req.scan_axis.idx();
    let rm = Axis::remaining(req.axis, req.scan_axis).idx();

    // Deterministic infinitesimal Simulation-of-Simplicity perturbation in the 2D cross-section
    // plane ONLY so rays never split across shared triangle edges or vertices on axis-aligned walls.
    let qa = req.at + 1.13e-9;
    let qr = req.scan_at + 2.71e-9;

    let mut all_intervals: Vec<[f64; 2]> = Vec::new();
    let mut total_crossings = 0usize;
    let mut all_closed = true;

    for m in meshes {
        let mut seen_tris: HashSet<[[i64; 3]; 3]> = HashSet::new();
        let mut hits = Vec::new();
        for &[i0, i1, i2] in &m.tris {
            let p0 = m.verts[i0].to_array();
            let p1 = m.verts[i1].to_array();
            let p2 = m.verts[i2].to_array();

            let a0 = p0[ax];
            let r0 = p0[rm];
            let a1 = p1[ax];
            let r1 = p1[rm];
            let a2 = p2[ax];
            let r2 = p2[rm];

            // Quick 2D bbox reject
            if qa < a0.min(a1).min(a2) || qa > a0.max(a1).max(a2) {
                continue;
            }
            if qr < r0.min(r1).min(r2) || qr > r0.max(r1).max(r2) {
                continue;
            }

            if !seen_tris.insert(canonical_tri_key(p0, p1, p2)) {
                continue;
            }

            let area2 = (a1 - a0) * (r2 - r0) - (r1 - r0) * (a2 - a0);
            if area2.abs() < 1e-14 {
                continue;
            }
            let inv = 1.0 / area2;
            let w0 = ((a1 - qa) * (r2 - qr) - (r1 - qr) * (a2 - qa)) * inv;
            let w1 = ((a2 - qa) * (r0 - qr) - (r2 - qr) * (a0 - qa)) * inv;
            let w2 = 1.0 - w0 - w1;
            if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                let s = w0 * p0[sc] + w1 * p1[sc] + w2 * p2[sc];
                if s.is_finite() {
                    hits.push(s);
                }
            }
        }

        hits.sort_by(|a, b| a.total_cmp(b));
        total_crossings += hits.len();
        if hits.is_empty() {
            continue;
        }
        if hits.len() % 2 != 0 {
            all_closed = false;
            continue;
        }
        for pair in hits.chunks_exact(2) {
            if pair[1] - pair[0] > 1e-7 {
                all_intervals.push([clean_zero(pair[0]), clean_zero(pair[1])]);
            }
        }
    }

    if !all_closed {
        return (Vec::new(), false, total_crossings);
    }
    (union_intervals(all_intervals), true, total_crossings)
}

#[inline]
fn clean_zero(v: f64) -> f64 {
    if v.abs() <= 1e-13 {
        0.0
    } else {
        v
    }
}

fn point_visible_in_views(
    pt: DVec3,
    views: &[ProbeView],
    grids: &[(ProbeView, &DepthGrid)],
    cell_res: f64,
) -> bool {
    let tol = (1.5 * cell_res).max(1e-3);
    for &view in views {
        let Some((_, grid)) = grids.iter().find(|(v, _)| *v == view) else {
            continue;
        };
        let pr = view.project(pt);
        let col_f = (pr.x - grid.origin_u) / grid.spacing - 0.5;
        let row_f = (grid.origin_v_top - pr.y) / grid.spacing - 0.5;
        let col = col_f.round() as isize;
        let row = row_f.round() as isize;
        if col < 0 || row < 0 || col >= grid.width as isize || row >= grid.height as isize {
            continue;
        }
        let idx = (row as usize) * grid.width + (col as usize);
        if grid.well_hit[idx] && (pr.z - grid.depth_max[idx]).abs() <= tol {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone)]
struct PeakCandidate {
    view: ProbeView,
    kind: &'static str,
    bbox_px: [usize; 4],
    area_cells: usize,
    signed_residual: Option<f64>,
    score: f64,
}

fn extract_peaks_for_view(
    view: ProbeView,
    ref_g: &DepthGrid,
    cand_aligned: &DepthGrid,
    cell_res: f64,
) -> (Vec<PeakCandidate>, Option<f64>, Option<f64>) {
    let w = ref_g.width;
    let h = ref_g.height;
    let n = w * h;
    let depth_thresh = (0.5 * cell_res).max(1e-4);

    let mut depth_res = vec![0.0f64; n];
    let mut is_common = vec![false; n];
    let mut sum_abs = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut common_cnt = 0usize;
    let mut common_vals = Vec::new();

    for i in 0..n {
        if ref_g.well_hit[i] && cand_aligned.well_hit[i] && !ref_g.grazing_only[i] && !cand_aligned.grazing_only[i] {
            let r = cand_aligned.depth_max[i] - ref_g.depth_max[i];
            depth_res[i] = r;
            is_common[i] = true;
            common_vals.push(r);
            let a = r.abs();
            sum_abs += a;
            if a > max_abs {
                max_abs = a;
            }
            common_cnt += 1;
        }
    }

    let broad_res = median(common_vals).unwrap_or(0.0);
    let has_broad_offset = broad_res.abs() > depth_thresh;
    let mut peaks = Vec::new();
    let mut emitted_local_excess = false;

    // 1a. Local excess depth peaks relative to broad face displacement (separates localized
    // tabs/recesses sitting atop a uniformly thickened/thinned face while preserving signed total)
    if has_broad_offset {
        for sign in [1.0f64, -1.0f64] {
            let mut visited = vec![false; n];
            for r0 in 0..h {
                for c0 in 0..w {
                    let start = r0 * w + c0;
                    if visited[start] || !is_common[start] {
                        continue;
                    }
                    let excess0 = depth_res[start] - broad_res;
                    if excess0 * sign <= depth_thresh {
                        continue;
                    }
                    let mut q = VecDeque::new();
                    visited[start] = true;
                    q.push_back((c0, r0));
                    let (mut x0, mut y0, mut x1, mut y1) = (c0, r0, c0, r0);
                    let mut area = 0usize;
                    let mut best_excess = 0.0f64;
                    let mut best_total_res = 0.0f64;
                    while let Some((cx, cy)) = q.pop_front() {
                        let idx = cy * w + cx;
                        area += 1;
                        x0 = x0.min(cx);
                        y0 = y0.min(cy);
                        x1 = x1.max(cx);
                        y1 = y1.max(cy);
                        let ex = depth_res[idx] - broad_res;
                        if ex.abs() > best_excess.abs() {
                            best_excess = ex;
                            best_total_res = depth_res[idx];
                        }
                        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                            let nx = cx as isize + dx;
                            let ny = cy as isize + dy;
                            if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                                let nidx = (ny as usize) * w + (nx as usize);
                                if !visited[nidx]
                                    && is_common[nidx]
                                    && (depth_res[nidx] - broad_res) * sign > depth_thresh
                                {
                                    visited[nidx] = true;
                                    q.push_back((nx as usize, ny as usize));
                                }
                            }
                        }
                    }
                    if area >= 1 && area < common_cnt {
                        emitted_local_excess = true;
                        peaks.push(PeakCandidate {
                            view,
                            kind: "depth",
                            bbox_px: [x0, y0, x1 + 1, y1 + 1],
                            area_cells: area,
                            signed_residual: Some(clean_zero(best_total_res)),
                            // Prioritize localized excess peaks above broad uniform face offsets
                            score: 1_000_000.0 + best_excess.abs() * (area as f64).sqrt(),
                        });
                    }
                }
            }
        }
    }

    // 1b. Connected-component depth peaks (split by sign so +protrusions & -recesses stay distinct;
    // preserves broad face displacement evidence alongside localized excess peaks above)
    for sign in [1.0f64, -1.0f64] {
        let mut visited = vec![false; n];
        for r0 in 0..h {
            for c0 in 0..w {
                let start = r0 * w + c0;
                if visited[start] || !is_common[start] || depth_res[start] * sign <= depth_thresh {
                    continue;
                }
                let mut q = VecDeque::new();
                visited[start] = true;
                q.push_back((c0, r0));
                let (mut x0, mut y0, mut x1, mut y1) = (c0, r0, c0, r0);
                let mut area = 0usize;
                let mut best_res = 0.0f64;
                let mut comp_vals = Vec::new();
                while let Some((cx, cy)) = q.pop_front() {
                    let idx = cy * w + cx;
                    area += 1;
                    x0 = x0.min(cx);
                    y0 = y0.min(cy);
                    x1 = x1.max(cx);
                    y1 = y1.max(cy);
                    comp_vals.push(depth_res[idx]);
                    if depth_res[idx].abs() > best_res.abs() {
                        best_res = depth_res[idx];
                    }
                    for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                        let nx = cx as isize + dx;
                        let ny = cy as isize + dy;
                        if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                            let nidx = (ny as usize) * w + (nx as usize);
                            if !visited[nidx] && is_common[nidx] && depth_res[nidx] * sign > depth_thresh {
                                visited[nidx] = true;
                                q.push_back((nx as usize, ny as usize));
                            }
                        }
                    }
                }
                if area >= 1 {
                    let bbox = [x0, y0, x1 + 1, y1 + 1];
                    // Avoid emitting an identical duplicate of a local-excess peak
                    if peaks.iter().any(|p| p.kind == "depth" && p.bbox_px == bbox) {
                        continue;
                    }
                    let is_broad_component = has_broad_offset && emitted_local_excess && area * 2 >= common_cnt;
                    let reported_res = if is_broad_component {
                        median(comp_vals).unwrap_or(broad_res)
                    } else {
                        best_res
                    };
                    let localized_bonus = if !has_broad_offset && area * 2 < common_cnt {
                        1_000_000.0
                    } else {
                        0.0
                    };
                    peaks.push(PeakCandidate {
                        view,
                        kind: "depth",
                        bbox_px: bbox,
                        area_cells: area,
                        signed_residual: Some(clean_zero(reported_res)),
                        score: localized_bonus + reported_res.abs() * (area as f64).sqrt(),
                    });
                }
            }
        }
    }

    // 2. Connected-component silhouette-miss peaks (reference_only / candidate_only after alignment)
    for &(kind, want_ref) in &[("reference_only", true), ("candidate_only", false)] {
        let mut visited = vec![false; n];
        let matches = |idx: usize| -> bool {
            if ref_g.grazing_only[idx] || cand_aligned.grazing_only[idx] {
                return false;
            }
            if want_ref {
                ref_g.well_hit[idx] && !cand_aligned.well_hit[idx]
            } else {
                !ref_g.well_hit[idx] && cand_aligned.well_hit[idx]
            }
        };
        for r0 in 0..h {
            for c0 in 0..w {
                let start = r0 * w + c0;
                if visited[start] || !matches(start) {
                    continue;
                }
                let mut q = VecDeque::new();
                visited[start] = true;
                q.push_back((c0, r0));
                let (mut x0, mut y0, mut x1, mut y1) = (c0, r0, c0, r0);
                let mut area = 0usize;
                while let Some((cx, cy)) = q.pop_front() {
                    area += 1;
                    x0 = x0.min(cx);
                    y0 = y0.min(cy);
                    x1 = x1.max(cx);
                    y1 = y1.max(cy);
                    for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                        let nx = cx as isize + dx;
                        let ny = cy as isize + dy;
                        if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                            let nidx = (ny as usize) * w + (nx as usize);
                            if !visited[nidx] && matches(nidx) {
                                visited[nidx] = true;
                                q.push_back((nx as usize, ny as usize));
                            }
                        }
                    }
                }
                if area >= 2 {
                    peaks.push(PeakCandidate {
                        view,
                        kind,
                        bbox_px: [x0, y0, x1 + 1, y1 + 1],
                        area_cells: area,
                        signed_residual: None,
                        score: 0.75 * cell_res * (area as f64).sqrt(),
                    });
                }
            }
        }
    }

    let mean_opt = if common_cnt > 0 {
        Some(clean_zero(sum_abs / common_cnt as f64))
    } else {
        None
    };
    let max_opt = if common_cnt > 0 {
        Some(clean_zero(max_abs))
    } else {
        None
    };
    (peaks, mean_opt, max_opt)
}

/// Shared pure-Rust 3D source probe (`bluedraft.source-probe.v1`).
/// Inputs MUST already be loaded by the host into one common registered Y-up frame.
pub fn source_probe(
    reference: &[TriMesh],
    candidate: &[TriMesh],
    options: &Value,
) -> Result<Value> {
    let opts = parse_options(options)?;
    let (ref_aabb, ref_tris) = validate_meshes(reference, "reference")?;
    let (cand_aabb, cand_tris) = validate_meshes(candidate, "candidate")?;
    if ref_tris + cand_tris > MAX_TRIANGLES_TOTAL {
        bail!(
            "total triangle count {} exceeds source_probe work cap {}",
            ref_tris + cand_tris,
            MAX_TRIANGLES_TOTAL
        );
    }

    // One shared cubic world-space frame across all views (zero independent centering/scaling/mirroring)
    let mut union = Aabb::empty();
    union.expand_aabb(&ref_aabb);
    union.expand_aabb(&cand_aabb);
    let u_size = union.size();
    let max_span = u_size.x.max(u_size.y).max(u_size.z);
    if !max_span.is_finite() || max_span <= 1e-12 {
        bail!("degenerate zero-span bounding box across reference and candidate");
    }
    let world_span = max_span * (1.0 + 2.0 * PAD_FRAC);
    let cell_res = world_span / (opts.resolution as f64);
    let center = union.center();

    let make_grid = |view: ProbeView| -> DepthGrid {
        let pc = view.project(center);
        let half = 0.5 * world_span;
        DepthGrid::new(
            opts.resolution,
            opts.resolution,
            pc.x - half,
            pc.y + half,
            cell_res,
        )
    };

    // Pass 1: Raw rasterization (preserving raw silhouette differences & checking open sheets)
    let mut ref_grids: Vec<(ProbeView, DepthGrid)> = Vec::with_capacity(opts.views.len());
    let mut cand_raw_grids: Vec<(ProbeView, DepthGrid)> = Vec::with_capacity(opts.views.len());
    let mut warnings: Vec<String> = Vec::new();
    let mut any_open_sheet = false;

    for &view in &opts.views {
        let mut rg = make_grid(view);
        rg.rasterize(reference, view, DVec3::ZERO);
        let mut cg = make_grid(view);
        cg.rasterize(candidate, view, DVec3::ZERO);
        if rg.is_likely_open_sheet() || cg.is_likely_open_sheet() {
            any_open_sheet = true;
        }
        ref_grids.push((view, rg));
        cand_raw_grids.push((view, cg));
    }
    if any_open_sheet {
        warnings.push("open_sheet_detected".to_string());
    }

    fn find_pair<'a>(grids: &'a [(ProbeView, DepthGrid)], v: ProbeView) -> Option<&'a DepthGrid> {
        grids.iter().find(|(gv, _)| *gv == v).map(|(_, g)| g)
    }

    // Pass 1 opposing-ray decomposition
    let axis_pairs = [
        (Axis::X, ProbeView::Right, ProbeView::Left, "x"),
        (Axis::Y, ProbeView::Top, ProbeView::Bottom, "y"),
        (Axis::Z, ProbeView::Front, ProbeView::Back, "z"),
    ];
    let mut t_est: [Option<f64>; 3] = [None, None, None];
    let mut th_est: [Option<f64>; 3] = [None, None, None];
    let mut paired_counts: [usize; 3] = [0, 0, 0];

    for (axis, pos_v, neg_v, ax_name) in axis_pairs {
        match (
            find_pair(&ref_grids, pos_v),
            find_pair(&cand_raw_grids, pos_v),
            find_pair(&ref_grids, neg_v),
            find_pair(&cand_raw_grids, neg_v),
        ) {
            (Some(pr), Some(pc), Some(nr), Some(nc)) => {
                let (t_ax, th_ax, cnt) = pair_opposing_rays(axis, pr, pc, nr, nc);
                t_est[axis.idx()] = t_ax;
                th_est[axis.idx()] = th_ax;
                paired_counts[axis.idx()] = cnt;
                if cnt == 0 {
                    warnings.push(format!("{ax_name}_axis_no_paired_opposing_rays"));
                }
            }
            _ => {
                warnings.push(format!("{ax_name}_axis_unobservable_without_opposing_view"));
            }
        }
    }

    // Pass 2: Re-rasterize candidate compensated by resolved translation axes (keeping unresolved axes at 0 shift)
    let shift_pass1 = DVec3::new(
        t_est[0].unwrap_or(0.0),
        t_est[1].unwrap_or(0.0),
        t_est[2].unwrap_or(0.0),
    );
    let mut cand_aligned_grids: Vec<(ProbeView, DepthGrid)> = Vec::with_capacity(opts.views.len());
    if shift_pass1.length_squared() > 1e-18 {
        for &view in &opts.views {
            let mut cg = make_grid(view);
            cg.rasterize(candidate, view, -shift_pass1);
            cand_aligned_grids.push((view, cg));
        }
        // Refine residual translation & thickness delta on aligned footprints
        let mut refine_shift = DVec3::ZERO;
        for (axis, pos_v, neg_v, _) in axis_pairs {
            if t_est[axis.idx()].is_some() {
                if let (Some(pr), Some(pc), Some(nr), Some(nc)) = (
                    find_pair(&ref_grids, pos_v),
                    find_pair(&cand_aligned_grids, pos_v),
                    find_pair(&ref_grids, neg_v),
                    find_pair(&cand_aligned_grids, neg_v),
                ) {
                    let (dt_ax, th_ax, cnt) = pair_opposing_rays(axis, pr, pc, nr, nc);
                    if cnt > 0 {
                        if let Some(dt) = dt_ax {
                            t_est[axis.idx()] = Some(t_est[axis.idx()].unwrap() + dt);
                            match axis {
                                Axis::X => refine_shift.x = dt,
                                Axis::Y => refine_shift.y = dt,
                                Axis::Z => refine_shift.z = dt,
                            }
                        }
                        if th_ax.is_some() {
                            th_est[axis.idx()] = th_ax;
                        }
                    }
                }
            }
        }
        if refine_shift.length_squared() > 1e-18 {
            let final_shift = shift_pass1 + refine_shift;
            cand_aligned_grids.clear();
            for &view in &opts.views {
                let mut cg = make_grid(view);
                cg.rasterize(candidate, view, -final_shift);
                cand_aligned_grids.push((view, cg));
            }
        }
    } else {
        cand_aligned_grids = cand_raw_grids.clone();
    }

    // Check for sub-cell displacement uncertainty
    for (i, &t_opt) in t_est.iter().enumerate() {
        if let Some(tv) = t_opt {
            if tv.abs() > 1e-6 && tv.abs() < cell_res {
                let ax = ["x", "y", "z"][i];
                warnings.push(format!("{ax}_axis_shift_below_cell_resolution"));
            }
        }
    }

    // Build view reports + collect connected-component peaks
    let mut views_out = Vec::with_capacity(opts.views.len());
    let mut all_peaks: Vec<PeakCandidate> = Vec::new();
    let mut global_max_local_res: Option<f64> = None;
    let mut total_common_all_views = 0usize;

    for idx in 0..opts.views.len() {
        let view = opts.views[idx];
        let rg = &ref_grids[idx].1;
        let cg_raw = &cand_raw_grids[idx].1;
        let cg_al = &cand_aligned_grids[idx].1;

        let (raw_classes, raw_counts) = classify_visibility(rg, cg_raw);
        let rle = encode_rle(&raw_classes);
        let raw_common = raw_counts[0];
        let raw_ref_only = raw_counts[1];
        let raw_cand_only = raw_counts[2];
        let raw_unknown = raw_counts[3];
        let raw_bg = raw_counts[4];
        total_common_all_views += raw_common;

        let (mut view_peaks, aligned_mean, aligned_max) =
            extract_peaks_for_view(view, rg, cg_al, cell_res);
        if let Some(m) = aligned_max {
            global_max_local_res = Some(global_max_local_res.map_or(m, |prev| prev.max(m)));
        }
        all_peaks.append(&mut view_peaks);

        let view_status = if raw_common == 0 || any_open_sheet {
            "unknown"
        } else if raw_unknown > 0 || opts.views.len() < 6 {
            "partial"
        } else {
            "measured"
        };

        views_out.push(json!({
            "view": view.as_str(),
            "common": raw_common,
            "reference_only": raw_ref_only,
            "candidate_only": raw_cand_only,
            "unknown": raw_unknown,
            "background": raw_bg,
            "status": view_status,
            "grid": {
                "width": rg.width,
                "height": rg.height,
                "origin_u": clean_zero(rg.origin_u),
                "origin_v": clean_zero(rg.origin_v_top),
                "spacing": cell_res,
            },
            "visibility_rle": rle,
            "raw_silhouette_mismatch_cells": raw_ref_only + raw_cand_only,
            "aligned_mean_abs_residual": aligned_mean,
            "aligned_max_abs_residual": aligned_max,
        }));
    }

    if total_common_all_views == 0 {
        warnings.push("no_common_rays_misregistered".to_string());
    }

    // Sort & cap peaks deterministically
    all_peaks.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.view.as_str().cmp(b.view.as_str()))
            .then_with(|| a.kind.cmp(b.kind))
            .then_with(|| a.bbox_px.cmp(&b.bbox_px))
    });
    all_peaks.truncate(opts.max_peaks);
    let peaks_out: Vec<Value> = all_peaks
        .into_iter()
        .map(|p| {
            json!({
                "view": p.view.as_str(),
                "kind": p.kind,
                "bbox_px": p.bbox_px,
                "area_cells": p.area_cells,
                "signed_residual": p.signed_residual,
            })
        })
        .collect();

    // Exact triangle-scanline signed intervals + explicit visibility-support assessment
    let ref_grid_refs: Vec<(ProbeView, &DepthGrid)> = ref_grids.iter().map(|(v, g)| (*v, g)).collect();
    let cand_grid_refs: Vec<(ProbeView, &DepthGrid)> = cand_raw_grids.iter().map(|(v, g)| (*v, g)).collect();
    let mut slices_out = Vec::with_capacity(opts.slices.len());
    for req in &opts.slices {
        let (ref_iv, ref_closed, ref_cross) = extract_exact_slice_intervals(reference, req);
        let (cand_iv, cand_closed, cand_cross) = extract_exact_slice_intervals(candidate, req);

        if !ref_closed || !cand_closed {
            warnings.push(format!(
                "open_sheet_or_unpaired_section_{}_at_{}",
                req.axis.as_str(),
                req.at
            ));
        }

        // Check whether all interval endpoints on reference & candidate are actually visible in supplied views
        let ax = req.axis.idx();
        let sc = req.scan_axis.idx();
        let rm = Axis::remaining(req.axis, req.scan_axis).idx();
        let mut total_pts = 0usize;
        let mut vis_pts = 0usize;
        for (ivs, grids) in [(&ref_iv, &ref_grid_refs), (&cand_iv, &cand_grid_refs)] {
            for &[lo, hi] in ivs {
                for &coord_sc in &[lo, hi] {
                    let mut arr = [0.0f64; 3];
                    arr[ax] = req.at;
                    arr[rm] = req.scan_at;
                    arr[sc] = coord_sc;
                    total_pts += 1;
                    if point_visible_in_views(DVec3::from_array(arr), &opts.views, grids, cell_res) {
                        vis_pts += 1;
                    }
                }
            }
        }
        let visibility_supported = ref_closed && cand_closed && total_pts > 0 && vis_pts == total_pts;
        let slice_status = if !ref_closed || !cand_closed || total_pts == 0 || vis_pts == 0 {
            "unknown"
        } else if vis_pts == total_pts {
            "measured"
        } else {
            "partial"
        };

        let exact_span_delta = if ref_closed && cand_closed && !ref_iv.is_empty() && !cand_iv.is_empty() {
            let ref_span: f64 = ref_iv.iter().map(|[a, b]| b - a).sum();
            let cand_span: f64 = cand_iv.iter().map(|[a, b]| b - a).sum();
            Some(clean_zero(cand_span - ref_span))
        } else {
            None
        };

        slices_out.push(json!({
            "axis": req.axis.as_str(),
            "at": req.at,
            "scan_axis": req.scan_axis.as_str(),
            "scan_at": req.scan_at,
            "reference_intervals": ref_iv,
            "candidate_intervals": cand_iv,
            "exact_span_delta": exact_span_delta,
            "reference_crossings": ref_cross,
            "candidate_crossings": cand_cross,
            "visibility_supported": visibility_supported,
            "status": slice_status,
        }));
    }

    let opt_f64_json = |v: Option<f64>| match v {
        Some(x) => json!(clean_zero(x)),
        None => Value::Null,
    };

    Ok(json!({
        "schema": SOURCE_PROBE_SCHEMA,
        "scale_mode": opts.scale_mode.as_str(),
        "units": opts.scale_mode.units_str(),
        "cell_resolution": cell_res,
        "sub_cell_uncertainty": cell_res,
        "section_tolerance": SECTION_TOLERANCE,
        "views": views_out,
        "slices": slices_out,
        "translation": [opt_f64_json(t_est[0]), opt_f64_json(t_est[1]), opt_f64_json(t_est[2])],
        "thickness_delta": [opt_f64_json(th_est[0]), opt_f64_json(th_est[1]), opt_f64_json(th_est[2])],
        "paired_opposing_rays": paired_counts,
        "max_local_residual": opt_f64_json(global_max_local_res),
        "peaks": peaks_out,
        "warnings": warnings,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec2;

    fn make_box_mesh(name: &str, min: [f64; 3], max: [f64; 3], flip_winding: bool) -> TriMesh {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let verts = vec![
            DVec3::new(x0, y0, z0), // 0
            DVec3::new(x1, y0, z0), // 1
            DVec3::new(x1, y1, z0), // 2
            DVec3::new(x0, y1, z0), // 3
            DVec3::new(x0, y0, z1), // 4
            DVec3::new(x1, y0, z1), // 5
            DVec3::new(x1, y1, z1), // 6
            DVec3::new(x0, y1, z1), // 7
        ];
        let mut tris = vec![
            // -Z back
            [0, 2, 1], [0, 3, 2],
            // +Z front
            [4, 5, 6], [4, 6, 7],
            // -X left
            [0, 4, 7], [0, 7, 3],
            // +X right
            [1, 2, 6], [1, 6, 5],
            // -Y bottom
            [0, 1, 5], [0, 5, 4],
            // +Y top
            [3, 7, 6], [3, 6, 2],
        ];
        if flip_winding {
            for t in &mut tris {
                t.swap(1, 2);
            }
        }
        let normals = vec![DVec3::Y; verts.len()];
        let uvs = vec![DVec2::ZERO; verts.len()];
        TriMesh::new(name.to_string(), name.to_string(), "mat".to_string(), None, verts, normals, uvs, tris)
    }

    fn subdivide_mesh(m: &TriMesh, levels: usize) -> TriMesh {
        let mut verts = m.verts.clone();
        let mut tris = m.tris.clone();
        for _ in 0..levels {
            let mut next_tris = Vec::with_capacity(tris.len() * 4);
            for [a, b, c] in tris {
                let va = verts[a];
                let vb = verts[b];
                let vc = verts[c];
                let mab = verts.len();
                verts.push(0.5 * (va + vb));
                let mbc = verts.len();
                verts.push(0.5 * (vb + vc));
                let mca = verts.len();
                verts.push(0.5 * (vc + va));
                next_tris.push([a, mab, mca]);
                next_tris.push([mab, b, mbc]);
                next_tris.push([mca, mbc, c]);
                next_tris.push([mab, mbc, mca]);
            }
            tris = next_tris;
        }
        let normals = vec![DVec3::Y; verts.len()];
        let uvs = vec![DVec2::ZERO; verts.len()];
        TriMesh::new(m.name.clone(), m.node_name.clone(), m.material_name.clone(), None, verts, normals, uvs, tris)
    }

    fn make_open_sheet(name: &str, x0: f64, x1: f64, y0: f64, y1: f64, z: f64) -> TriMesh {
        let verts = vec![
            DVec3::new(x0, y0, z),
            DVec3::new(x1, y0, z),
            DVec3::new(x1, y1, z),
            DVec3::new(x0, y1, z),
        ];
        let tris = vec![[0, 1, 2], [0, 2, 3]];
        let normals = vec![DVec3::Z; 4];
        let uvs = vec![DVec2::ZERO; 4];
        TriMesh::new(name.to_string(), name.to_string(), "mat".to_string(), None, verts, normals, uvs, tris)
    }

    #[test]
    fn probe_five_core_cases_and_edge_controls() {
        let base = vec![make_box_mesh("ref", [10.0, 5.0, -4.0], [50.0, 35.0, 20.0], false)];
        let all_views = json!(["front", "back", "right", "left", "top", "bottom"]);

        // 1. Shifted-only (+X, -Y, +Z) and negative shift
        let shifted = vec![make_box_mesh("cand", [13.5, 3.0, -1.5], [53.5, 33.0, 22.5], false)];
        let r_shift = source_probe(
            &base,
            &shifted,
            &json!({
                "views": all_views,
                "scale_mode": "metric",
                "resolution": 128,
                "slices": [{ "axis": "z", "at": 8.0, "scan_axis": "x", "scan_at": 20.0 }],
                "max_peaks": 8
            }),
        )
        .unwrap();
        let cell = r_shift["cell_resolution"].as_f64().unwrap();
        let tr = r_shift["translation"].as_array().unwrap();
        let th = r_shift["thickness_delta"].as_array().unwrap();
        assert!((tr[0].as_f64().unwrap() - 3.5).abs() <= cell);
        assert!((tr[1].as_f64().unwrap() - (-2.0)).abs() <= cell);
        assert!((tr[2].as_f64().unwrap() - 2.5).abs() <= cell);
        assert!(th[0].as_f64().unwrap().abs() <= 2.0 * cell);
        assert!(th[1].as_f64().unwrap().abs() <= 2.0 * cell);
        assert!(th[2].as_f64().unwrap().abs() <= 2.0 * cell);
        assert!(r_shift["max_local_residual"].as_f64().unwrap() <= 1e-4);

        // 2. Thickened-only (uniform symmetric +3.0 mm total on X, +2.0 Y, +4.0 Z -> zero shift!)
        let thick = vec![make_box_mesh("cand", [8.5, 4.0, -6.0], [51.5, 36.0, 22.0], false)];
        let r_thick = source_probe(
            &base,
            &thick,
            &json!({ "views": all_views, "scale_mode": "metric", "resolution": 128 }),
        )
        .unwrap();
        let cell_t = r_thick["cell_resolution"].as_f64().unwrap();
        for i in 0..3 {
            assert!(r_thick["translation"][i].as_f64().unwrap().abs() <= cell_t);
        }
        assert!((r_thick["thickness_delta"][0].as_f64().unwrap() - 3.0).abs() <= 2.0 * cell_t);
        assert!((r_thick["thickness_delta"][1].as_f64().unwrap() - 2.0).abs() <= 2.0 * cell_t);
        assert!((r_thick["thickness_delta"][2].as_f64().unwrap() - 4.0).abs() <= 2.0 * cell_t);

        // 3. Mixed: shift + small <10% localized latch on +X right face
        let latch = make_box_mesh("latch", [52.0, 22.0, 6.0], [55.5, 28.0, 12.0], false); // 6x6=36 / (30*24=720) = 5%
        let mixed = vec![
            make_box_mesh("cand", [12.0, 4.0, -3.0], [52.0, 34.0, 21.0], false),
            latch,
        ];
        let r_mixed = source_probe(
            &base,
            &mixed,
            &json!({ "views": all_views, "scale_mode": "metric", "resolution": 128, "max_peaks": 8 }),
        )
        .unwrap();
        let cm = r_mixed["cell_resolution"].as_f64().unwrap();
        assert!((r_mixed["translation"][0].as_f64().unwrap() - 2.0).abs() <= cm);
        assert!((r_mixed["translation"][1].as_f64().unwrap() - (-1.0)).abs() <= cm);
        assert!((r_mixed["translation"][2].as_f64().unwrap() - 1.0).abs() <= cm);
        assert!((r_mixed["max_local_residual"].as_f64().unwrap() - 3.5).abs() <= 0.1);
        let right_peak = r_mixed["peaks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["view"] == "right" && p["kind"] == "depth")
            .expect("must detect localized <10% latch peak on right view");
        assert!(right_peak["signed_residual"].as_f64().unwrap() > 3.0);

        // 4. Retessellated + reversed winding: exact signed intervals & zero error
        let retess = vec![subdivide_mesh(&make_box_mesh("rev", [10.0, 5.0, -4.0], [50.0, 35.0, 20.0], true), 2)];
        let r_ret = source_probe(
            &base,
            &retess,
            &json!({
                "views": all_views,
                "scale_mode": "metric",
                "resolution": 96,
                "slices": [{ "axis": "z", "at": 8.0, "scan_axis": "x", "scan_at": 20.0 }]
            }),
        )
        .unwrap();
        assert_eq!(r_ret["slices"][0]["reference_intervals"], r_ret["slices"][0]["candidate_intervals"]);
        assert_eq!(r_ret["slices"][0]["reference_intervals"], json!([[10.0, 50.0]]));
        assert!(r_ret["max_local_residual"].as_f64().unwrap() <= 1e-6);

        // 5. Occluded front-only view: normal Z translation & thickness MUST be null (never 0)
        let r_front = source_probe(
            &base,
            &shifted,
            &json!({ "views": ["front"], "scale_mode": "metric", "resolution": 96 }),
        )
        .unwrap();
        assert!(r_front["translation"][2].is_null());
        assert!(r_front["thickness_delta"][2].is_null());

        // 6. Open sheet, no common rays, sub-cell shift, relative mode, and invalid inputs
        let sheet_a = vec![make_open_sheet("s1", 0.0, 20.0, 0.0, 20.0, 0.0)];
        let sheet_b = vec![make_open_sheet("s2", 0.0, 20.0, 0.0, 20.0, 1.0)];
        let r_sheet = source_probe(
            &sheet_a,
            &sheet_b,
            &json!({ "views": ["front", "back"], "scale_mode": "metric", "resolution": 64 }),
        )
        .unwrap();
        assert!(r_sheet["translation"][2].is_null());
        assert!(r_sheet["warnings"].as_array().unwrap().iter().any(|w| w == "open_sheet_detected"));

        let far = vec![make_box_mesh("far", [200.0, 200.0, 200.0], [240.0, 230.0, 224.0], false)];
        let r_far = source_probe(
            &base,
            &far,
            &json!({ "views": all_views, "scale_mode": "metric", "resolution": 64 }),
        )
        .unwrap();
        assert!(r_far["translation"][0].is_null());
        assert!(r_far["warnings"].as_array().unwrap().iter().any(|w| w == "no_common_rays_misregistered"));

        let subcell = vec![make_box_mesh("sub", [10.1, 5.0, -4.0], [50.1, 35.0, 20.0], false)];
        let r_sub = source_probe(
            &base,
            &subcell,
            &json!({ "views": all_views, "scale_mode": "metric", "resolution": 64 }),
        )
        .unwrap();
        assert!(r_sub["warnings"].as_array().unwrap().iter().any(|w| w == "x_axis_shift_below_cell_resolution"));

        let r_rel = source_probe(
            &base,
            &shifted,
            &json!({ "views": all_views, "scale_mode": "relative", "resolution": 64 }),
        )
        .unwrap();
        assert_eq!(r_rel["units"], "relative");
        assert_eq!(r_rel["scale_mode"], "relative");

        // Reject invalid inputs explicitly
        assert!(source_probe(&base, &shifted, &json!({ "views": [], "scale_mode": "metric" })).is_err());
        assert!(source_probe(&base, &shifted, &json!({ "views": ["front", "front"], "scale_mode": "metric" })).is_err());
        assert!(source_probe(&base, &shifted, &json!({ "views": ["front"], "scale_mode": "inches" })).is_err());
        assert!(source_probe(&base, &shifted, &json!({ "views": ["front"], "scale_mode": "metric", "resolution": 8 })).is_err());
        assert!(source_probe(
            &base,
            &shifted,
            &json!({ "views": ["front"], "scale_mode": "metric", "slices": [{ "axis": "z", "at": 0.0, "scan_axis": "z", "scan_at": 0.0 }] })
        )
        .is_err());
    }

    #[test]
    fn probe_multimesh_union_duplicates_rle_and_occluded_back_recess() {
        // Multi-mesh overlapping parts union cleanly without fake interior slice gaps,
        // and duplicate triangles inside one mesh never flip parity.
        let mut ref_box = make_box_mesh("ref", [0.0, 0.0, 0.0], [40.0, 30.0, 20.0], false);
        let dup_tri = ref_box.tris[0];
        ref_box.tris.push(dup_tri);
        let overlap_latch = make_box_mesh("latch", [38.0, 10.0, 5.0], [44.0, 20.0, 15.0], false);
        let cand_union = vec![make_box_mesh("cand", [0.0, 0.0, 0.0], [40.0, 30.0, 20.0], false), overlap_latch];
        let res = source_probe(
            &[ref_box],
            &cand_union,
            &json!({
                "views": ["front", "back", "right", "left", "top", "bottom"],
                "scale_mode": "metric",
                "resolution": 96,
                "slices": [{ "axis": "z", "at": 10.0, "scan_axis": "x", "scan_at": 15.0 }]
            }),
        )
        .unwrap();
        assert_eq!(res["slices"][0]["reference_intervals"], json!([[0.0, 40.0]]));
        assert_eq!(res["slices"][0]["candidate_intervals"], json!([[0.0, 44.0]]));
        assert!((res["slices"][0]["exact_span_delta"].as_f64().unwrap() - 4.0).abs() <= SECTION_TOLERANCE);
        assert_eq!(res["slices"][0]["visibility_supported"], json!(true));
        assert_eq!(res["slices"][0]["status"], json!("measured"));

        // Verify RLE sums equal width * height on every view
        for v in res["views"].as_array().unwrap() {
            let w = v["grid"]["width"].as_u64().unwrap();
            let h = v["grid"]["height"].as_u64().unwrap();
            let rle_sum: u64 = v["visibility_rle"]
                .as_array()
                .unwrap()
                .iter()
                .map(|pair| pair[1].as_u64().unwrap())
                .sum();
            assert_eq!(rle_sum, w * h);
            let counts = v["common"].as_u64().unwrap()
                + v["reference_only"].as_u64().unwrap()
                + v["candidate_only"].as_u64().unwrap()
                + v["unknown"].as_u64().unwrap()
                + v["background"].as_u64().unwrap();
            assert_eq!(counts, w * h);
        }

        // Front-only view cannot visibility-support a back-face Z difference:
        // exact section still reports exact Z spans, but visibility_supported=false & status="partial".
        let ref_recess = vec![make_box_mesh("recess_ref", [0.0, 0.0, 6.0], [40.0, 30.0, 20.0], false)];
        let cand_full = vec![make_box_mesh("full_cand", [0.0, 0.0, 0.0], [40.0, 30.0, 20.0], false)];
        let front_only = source_probe(
            &ref_recess,
            &cand_full,
            &json!({
                "views": ["front"],
                "scale_mode": "metric",
                "resolution": 96,
                "slices": [{ "axis": "y", "at": 15.0, "scan_axis": "z", "scan_at": 20.0 }]
            }),
        )
        .unwrap();
        assert_eq!(front_only["slices"][0]["reference_intervals"], json!([[6.0, 20.0]]));
        assert_eq!(front_only["slices"][0]["candidate_intervals"], json!([[0.0, 20.0]]));
        assert_eq!(front_only["slices"][0]["visibility_supported"], json!(false));
        assert_eq!(front_only["slices"][0]["status"], json!("partial"));
        assert!(front_only["translation"][2].is_null());
        assert!(front_only["thickness_delta"][2].is_null());

        // Mixed shift + uniform thickening (+3 mm on front face, +6 mm total Z) + small +4 mm local tab
        // atop the thickened front face (+7 mm total on tab): must emit BOTH a localized tab peak
        // (preserving signed_residual ≈ +7.0 and small area) AND broad front-face displacement (≈ +3.0).
        let ref_m = vec![make_box_mesh("m_ref", [0.0, 0.0, 0.0], [50.0, 30.0, 20.0], false)];
        let cand_m = vec![
            make_box_mesh("m_body", [1.0, -5.0, -1.5], [53.0, 29.0, 24.5], false), // shift [2,-3,1.5], delta [2,4,6]
            make_box_mesh("m_tab", [22.0, 10.0, 24.5], [27.0, 18.0, 28.5], false), // 5x8 tab +4 mm atop +3 mm front
        ];
        let r_mix = source_probe(
            &ref_m,
            &cand_m,
            &json!({
                "views": ["front", "back", "right", "left", "top", "bottom"],
                "scale_mode": "metric",
                "resolution": 96,
                "max_peaks": 12
            }),
        )
        .unwrap();
        let cm = r_mix["cell_resolution"].as_f64().unwrap();
        assert!((r_mix["translation"][0].as_f64().unwrap() - 2.0).abs() <= cm);
        assert!((r_mix["translation"][1].as_f64().unwrap() - (-3.0)).abs() <= cm);
        assert!((r_mix["translation"][2].as_f64().unwrap() - 1.5).abs() <= cm);
        assert!((r_mix["thickness_delta"][0].as_f64().unwrap() - 2.0).abs() <= 2.0 * cm);
        assert!((r_mix["thickness_delta"][1].as_f64().unwrap() - 4.0).abs() <= 2.0 * cm);
        assert!((r_mix["thickness_delta"][2].as_f64().unwrap() - 6.0).abs() <= 2.0 * cm);
        let front_peaks: Vec<&Value> = r_mix["peaks"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["view"] == "front" && p["kind"] == "depth")
            .collect();
        let local_tab = front_peaks
            .iter()
            .find(|p| p["area_cells"].as_u64().unwrap() < 400 && (p["signed_residual"].as_f64().unwrap() - 7.0).abs() <= 0.2)
            .expect("must localize small +4mm tab atop +3mm thickened front face with signed_residual=+7");
        let broad_face = front_peaks
            .iter()
            .find(|p| p["area_cells"].as_u64().unwrap() > 1000 && (p["signed_residual"].as_f64().unwrap() - 3.0).abs() <= 0.2)
            .expect("must preserve broad +3mm front face peak alongside localized tab");
        assert!(local_tab["area_cells"].as_u64().unwrap() < broad_face["area_cells"].as_u64().unwrap() / 10);
    }
}
