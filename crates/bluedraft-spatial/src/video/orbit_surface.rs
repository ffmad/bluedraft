//! Pure-Rust multi-view object surface reconstruction from calibrated masks and optional depth.
//!
//! Drop-in self-contained module for `bluedraft-spatial/src/video/`.
//! Zero external engines, zero neural weights, zero object/category heuristics.
//!
//! # Coordinate & Projection Contract
//! - World coordinates are right-handed arbitrary Y-up (`[x, y, z]`).
//! - Each [`View::projection`] is a row-major `3×4` matrix `P` multiplying `(x, y, z, 1)^T`:
//!   - `p0 = P[0] · (x, y, z, 1)`
//!   - `p1 = P[1] · (x, y, z, 1)`
//!   - `p2 = P[2] · (x, y, z, 1)` (axial depth `z > 0` in front of the camera)
//!   - `u = p0 / p2` (rightward), `v = p1 / p2` (downward), pixel centers at `(i + 0.5, j + 0.5)`.
//! - [`View::mask`] is top-left row-major (`j * width + i`), `0` outside, `255` inside,
//!   with continuous alpha `0..=255` interpolated smoothly around `127.5`.
//! - [`View::depth`], when `Some`, is top-left row-major axial depth in the same units as `p2`;
//!   values `<= 0.0` or non-finite (`NaN`/`Inf`) denote missing measurements.
//!
//! # `Surface::support` Bitset Semantics
//! `Surface::support[t]` is a `u16` bitmask keyed by input view index `k` (`1u16 << k`):
//! - Bit `k` is set iff triangle `t`'s centroid projects strictly in front of camera `k`
//!   (`p2 > 0`), inside the image frame, inside `views[k].mask` (`alpha >= 0.5`), is
//!   front-facing toward camera `k`'s center, passes Z-buffer self-occlusion testing against
//!   the reconstructed mesh, **and** — when `views[k].depth` is `Some` and valid at the
//!   projected pixel — agrees with that measured axial depth within surface tolerance.
//! - **Important:** When `views[k].depth` is `None` (or missing at that pixel), bit `k`
//!   indicates **unoccluded front-facing silhouette visibility only**, NOT a depth-measured
//!   surface observation. Downstream callers must check `views[k].depth.is_some()` before
//!   treating `support` as measured surface geometry (e.g., an uncarved hollow cavity cannot
//!   be claimed as observed without depth measurements).

use anyhow::{bail, ensure, Result};
use glam::{DMat3, DVec3};

mod extract;
mod field;
pub(super) mod radial;
mod regularize;
mod support;

pub(super) fn agreement(surface: &Surface, v: &View<'_>) -> Option<f32> {
    support::compare(&surface.vertices, &surface.triangles, v)
}

/// One calibrated camera view with foreground silhouette mask and optional axial depth map.
pub struct View<'a> {
    pub width: usize,
    pub height: usize,
    pub mask: &'a [u8],
    pub projection: [[f64; 4]; 3],
    pub weight: f32,
    pub depth: Option<&'a [f32]>,
}

/// Reconstructed outward-wound triangle surface with per-triangle view-visibility support bits.
#[derive(Debug, Clone)]
pub struct Surface {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// Per-triangle bitset by input view index (`1u16 << k`).
    ///
    /// Bit `k` marks unoccluded front-facing visibility consistent with `views[k].mask`, and
    /// consistent with `views[k].depth` whenever a valid depth sample exists at the projected
    /// pixel. Without a valid depth sample in view `k`, bit `k` does **not** certify a measured
    /// 3D surface — only silhouette consistency.
    pub support: Vec<u16>,
}

/// Precomputed camera intrinsics/extrinsics derived directly from a `3×4` projection matrix `P`.
pub(crate) struct PreparedCamera {
    pub p: [[f64; 4]; 3],
    pub center: DVec3,
    /// Norm of the 3rd projection row `||P[2][0..3]||` (`1.0` for standard `K[R|t]`).
    /// Converts axial `p2` / `depth` deltas into world units: `world_dz = (p2 - d) / r2_norm`.
    pub r2_norm: f64,
    /// Focal length scaled by `r2_norm` so `world_dist_per_pixel = p2 / f_px_scaled`
    /// is strictly invariant to any uniform scaling of `P`.
    pub f_px_scaled: f64,
    pub width: usize,
    pub height: usize,
    pub weight: f32,
}

impl PreparedCamera {
    fn from_view(v: &View<'_>, idx: usize) -> Result<Self> {
        ensure!(
            v.width >= 4 && v.height >= 4,
            "view {idx}: dimensions {}x{} must be at least 4x4",
            v.width,
            v.height
        );
        ensure!(
            v.mask.len() == v.width.saturating_mul(v.height),
            "view {idx}: mask length {} does not match {}x{}",
            v.mask.len(),
            v.width,
            v.height
        );
        ensure!(
            v.weight.is_finite() && v.weight > 0.0 && v.weight <= 1.0,
            "view {idx}: weight {} must be finite and in (0, 1]",
            v.weight
        );
        if let Some(d) = v.depth {
            ensure!(
                d.len() == v.width.saturating_mul(v.height),
                "view {idx}: depth length {} does not match {}x{}",
                d.len(),
                v.width,
                v.height
            );
        }
        for row in &v.projection {
            for &val in row {
                ensure!(
                    val.is_finite(),
                    "view {idx}: non-finite entry in projection matrix"
                );
            }
        }

        // M * X + p4 = [p0, p1, p2]^T  =>  camera center C = -M^{-1} p4.
        let r0 = DVec3::new(v.projection[0][0], v.projection[0][1], v.projection[0][2]);
        let r1 = DVec3::new(v.projection[1][0], v.projection[1][1], v.projection[1][2]);
        let r2 = DVec3::new(v.projection[2][0], v.projection[2][1], v.projection[2][2]);
        let r2_norm = r2.length();
        ensure!(
            r2_norm > 1e-12,
            "view {idx}: degenerate principal-axis row in projection matrix"
        );
        let m = DMat3::from_cols(
            DVec3::new(r0.x, r1.x, r2.x),
            DVec3::new(r0.y, r1.y, r2.y),
            DVec3::new(r0.z, r1.z, r2.z),
        );
        let det = m.determinant();
        ensure!(
            det.abs() > 1e-12,
            "view {idx}: singular 3x3 projection submatrix (det={det:.3e})"
        );
        let p4 = DVec3::new(v.projection[0][3], v.projection[1][3], v.projection[2][3]);
        let center = -(m.inverse() * p4);
        ensure!(
            center.is_finite(),
            "view {idx}: non-finite derived camera center"
        );

        // Extract focal length scaled by r2_norm:
        // For P = s * K [R|t], ||r0 x r2|| / ||r2|| = s * fx, while p2 = s * z_world,
        // so p2 / f_px_scaled = z_world / fx (invariant to both principal point and P scale s!).
        let fx_s = r0.cross(r2).length() / r2_norm;
        let fy_s = r1.cross(r2).length() / r2_norm;
        let f_px_scaled = 0.5 * (fx_s + fy_s);
        ensure!(
            f_px_scaled.is_finite() && f_px_scaled / r2_norm > 1.0,
            "view {idx}: degenerate focal scale f_px={}",
            f_px_scaled / r2_norm
        );

        Ok(Self {
            p: v.projection,
            center,
            r2_norm,
            f_px_scaled,
            width: v.width,
            height: v.height,
            weight: v.weight,
        })
    }

    #[inline]
    pub fn project(&self, x: f64, y: f64, z: f64) -> Option<(f64, f64, f64)> {
        let p2 = self.p[2][0] * x + self.p[2][1] * y + self.p[2][2] * z + self.p[2][3];
        if p2 <= 1e-6 {
            return None;
        }
        let p0 = self.p[0][0] * x + self.p[0][1] * y + self.p[0][2] * z + self.p[0][3];
        let p1 = self.p[1][0] * x + self.p[1][1] * y + self.p[1][2] * z + self.p[1][3];
        let inv = 1.0 / p2;
        Some((p0 * inv, p1 * inv, p2))
    }

    fn normalized_signature(&self) -> [f64; 12] {
        let mut norm = 0.0;
        for row in &self.p {
            for &x in row {
                norm += x * x;
            }
        }
        let inv = 1.0 / norm.sqrt().max(1e-18);
        let mut out = [0.0; 12];
        for r in 0..3 {
            for c in 0..4 {
                out[r * 4 + c] = self.p[r][c] * inv;
            }
        }
        out
    }
}

/// Reconstruct an outward-wound 3D object surface from 2..=16 calibrated views inside `[min, max]`.
///
/// `resolution` sets the voxel count along the longest axis of `[min, max]`.
pub fn reconstruct(
    views: &[View<'_>],
    min: [f64; 3],
    max: [f64; 3],
    resolution: usize,
) -> Result<Surface> {
    reconstruct_impl(views, min, max, resolution, None)
}

/// In tracked video, visibility and depth agreement are recorded separately
/// by the atlas builder. Depth still contributes to the volume itself.
pub(super) fn tracked(
    views: &[View<'_>],
    min: [f64; 3],
    max: [f64; 3],
    resolution: usize,
    points: &[DVec3],
    repair_cuts: bool,
) -> Result<Surface> {
    reconstruct_impl(views, min, max, resolution, Some((points, repair_cuts)))
}

fn reconstruct_impl(
    views: &[View<'_>],
    min: [f64; 3],
    max: [f64; 3],
    resolution: usize,
    tracking: Option<(&[DVec3], bool)>,
) -> Result<Surface> {
    let tracked = tracking.is_some();
    let mode = match tracking {
        None => field::Fusion::Calibrated,
        Some((_, false)) => field::Fusion::Tracked,
        Some((_, true)) => field::Fusion::TrackedWithCuts,
    };
    ensure!(
        (2..=16).contains(&views.len()),
        "reconstruct requires 2..=16 views, got {}",
        views.len()
    );
    ensure!(
        (16..=512).contains(&resolution),
        "resolution {} must be in 16..=512",
        resolution
    );
    let mut extent = [0.0f64; 3];
    for a in 0..3 {
        ensure!(
            min[a].is_finite() && max[a].is_finite() && max[a] > min[a] + 1e-9,
            "invalid bounds on axis {a}: [{}, {}]",
            min[a],
            max[a]
        );
        extent[a] = max[a] - min[a];
    }

    // Prepare & validate cameras, enforcing view uniqueness.
    let mut cams = Vec::with_capacity(views.len());
    let mut sigs: Vec<[f64; 12]> = Vec::with_capacity(views.len());
    for (idx, v) in views.iter().enumerate() {
        let cam = PreparedCamera::from_view(v, idx)?;
        let sig = cam.normalized_signature();
        for (prev_idx, prev_sig) in sigs.iter().enumerate() {
            let diff: f64 = sig
                .iter()
                .zip(prev_sig.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            if diff < 1e-7 {
                bail!("views {prev_idx} and {idx} have duplicate projection matrices");
            }
        }
        sigs.push(sig);
        cams.push(cam);
    }

    // Precompute per-view exact 2D mask SDF + optional depth-edge guard maps in parallel.
    let threads = super::workers(8);
    let prepared_views: Vec<field::PreparedView<'_>> = if threads > 1 && views.len() >= 2 {
        let chunk = views.len().div_ceil(threads);
        std::thread::scope(|s| {
            let handles: Vec<_> = views
                .chunks(chunk)
                .zip(cams.chunks(chunk))
                .map(|(vb, cb)| {
                    s.spawn(move || {
                        vb.iter()
                            .zip(cb.iter())
                            .map(|(v, c)| field::PreparedView::build(v, c))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        })
    } else {
        views
            .iter()
            .zip(cams.iter())
            .map(|(v, c)| field::PreparedView::build(v, c))
            .collect()
    };

    // Evaluate multi-view robust silhouette + local depth-carved SDF on coarse-to-fine grid.
    let mut volume = field::evaluate_volume(&prepared_views, min, max, resolution, mode)?;
    if let Some((landmarks, _)) = tracking {
        let center = (DVec3::from(min) + DVec3::from(max)) * 0.5;
        regularize::condition(
            &mut volume,
            &prepared_views,
            center,
            extent.into_iter().fold(0f64, f64::max),
            landmarks,
        );
    }

    // Extract watertight manifold Surface Nets mesh with outward CCW winding & zero-shrinkage smooth.
    let (vertices, triangles) = extract::extract_surface_nets(&volume)?;
    ensure!(
        !triangles.is_empty(),
        "no consistent surface survived multi-view fusion inside bounds"
    );

    // Compute per-triangle u16 visibility/depth support bitset via exact per-view Z-buffer tests.
    let support = support::compute_support(
        &vertices,
        &triangles,
        &prepared_views,
        volume.voxel_size as f64,
        !tracked,
    );

    Ok(Surface {
        vertices,
        triangles,
        support,
    })
}
