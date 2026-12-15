//! Generic radial hollow shell surface kernel (`hollow`).
//!
//! Generates a deterministic, watertight, outward-wound Y-up triangle mesh from
//! an outer and inner 2D meridian profile `[radius, y]` in millimeters:
//! - Both profiles run bottom-to-rim starting on or near the revolution axis (`r >= 0`)
//!   and auto-close cleanly to `r = 0` at both base ends.
//! - `outer` may include a recessed base / re-entrant foot ring with undercut.
//! - `inner` must be non-decreasing in `y` (expanding flat bottom allowed).
//! - Both profiles terminate at the same `y` below the crown (`|y_out - y_in| <= 1e-3 mm`)
//!   and are joined by a `G1` tangent-continuous rolled lip rising by `lip_height`.
//! - Shape-preserving chord-length Fritsch-Carlson monotone cubic Hermite (PCHIP)
//!   interpolation avoids spline oscillation/undershoot even at small `steps`.
//! - Exact 2D self-intersection, signed-area orientation, and physical minimum wall
//!   thickness (`>= 0.2 mm`) validation reject crossing, pinched, or invalid profiles.
//! - Cylindrical seam UV parameterization (`u in [0, 1]`, `v in [0, 1]` by meridian arc
//!   length) with bit-identical 3D seam positions so welded topology is 100% watertight.

use anyhow::{bail, ensure, Result};
use serde::Deserialize;
use std::f64::consts::TAU;

pub const MIN_SEGMENTS: usize = 8;
pub const MAX_SEGMENTS: usize = 256;
pub const MIN_STEPS: usize = 1;
pub const MAX_STEPS: usize = 32;
pub const MAX_STATIONS: usize = 256;
pub const MAX_PROFILE_POINTS: usize = 4096;
pub const MAX_VERTICES: usize = 262_144;
pub const MAX_TRIANGLES: usize = 524_288;
pub const MAX_COORD_MM: f64 = 100_000.0;
pub const MIN_WALL_THICKNESS_MM: f64 = 0.2;
pub const RIM_Y_TOLERANCE_MM: f64 = 1e-3;
const AXIS_EPS_MM: f64 = 1e-5;
const DUP_STATION_EPS_MM: f64 = 1e-6;
const MIN_OFF_AXIS_R_MM: f64 = 1e-4;
const BEZIER_CIRCLE_KAPPA: f64 = 0.552_284_749_830_793_6; // 4/3 * (sqrt(2) - 1)

fn default_segments() -> usize {
    64
}

fn default_steps() -> usize {
    6
}

/// `0.0` selects a scale-invariant semicircular rolled lip (`0.5 * (r_outer_rim - r_inner_rim)`).
fn default_lip_height() -> f64 {
    0.0
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hollow {
    pub outer: Vec<[f64; 2]>,
    pub inner: Vec<[f64; 2]>,
    #[serde(default = "default_segments")]
    pub segments: usize,
    #[serde(default = "default_steps")]
    pub steps: usize,
    #[serde(default = "default_lip_height")]
    pub lip_height: f64,
}

/// Generate a watertight, outward-wound Y-up radial hollow shell mesh.
pub fn generate(spec: &Hollow) -> Result<super::Surface> {
    validate_params(spec)?;

    let outer_ctrl = prepare_profile(&spec.outer, "outer", false)?;
    let inner_ctrl = prepare_profile(&spec.inner, "inner", true)?;

    let outer_rim = *outer_ctrl.last().unwrap();
    let inner_rim = *inner_ctrl.last().unwrap();
    let outer_base = outer_ctrl[0];
    let inner_base = inner_ctrl[0];

    ensure!(
        (outer_rim[1] - inner_rim[1]).abs() <= RIM_Y_TOLERANCE_MM,
        "outer rim y ({:.4} mm) and inner rim y ({:.4} mm) must match within {:.4} mm",
        outer_rim[1],
        inner_rim[1],
        RIM_Y_TOLERANCE_MM
    );
    let rim_y = 0.5 * (outer_rim[1] + inner_rim[1]);

    let rim_thickness = outer_rim[0] - inner_rim[0];
    ensure!(
        rim_thickness >= MIN_WALL_THICKNESS_MM,
        "rim wall thickness ({:.4} mm) must be at least {:.2} mm (outer r={:.4}, inner r={:.4})",
        rim_thickness,
        MIN_WALL_THICKNESS_MM,
        outer_rim[0],
        inner_rim[0]
    );

    let base_thickness = inner_base[1] - outer_base[1];
    ensure!(
        base_thickness >= MIN_WALL_THICKNESS_MM,
        "base thickness at axis ({:.4} mm) must be at least {:.2} mm (inner y={:.4}, outer y={:.4})",
        base_thickness,
        MIN_WALL_THICKNESS_MM,
        inner_base[1],
        outer_base[1]
    );

    let lip_height = if spec.lip_height == 0.0 {
        0.5 * rim_thickness
    } else {
        spec.lip_height
    };
    ensure!(
        lip_height >= 0.05 && lip_height <= (rim_thickness * 10.0).max(50.0).min(MAX_COORD_MM),
        "lip_height ({:.4} mm) out of physical bounds for rim thickness {:.4} mm",
        lip_height,
        rim_thickness
    );

    for (idx, p) in outer_ctrl.iter().enumerate() {
        ensure!(
            p[1] <= rim_y + RIM_Y_TOLERANCE_MM,
            "outer station[{idx}] y ({:.4} mm) exceeds rim y ({:.4} mm)",
            p[1],
            rim_y
        );
    }

    // Interpolate outer and inner meridian profiles smoothly without oscillation.
    let (mut outer_samples, outer_end_tangent) = sample_monotone_hermite(&outer_ctrl, spec.steps)?;
    let (mut inner_samples, inner_end_tangent) = sample_monotone_hermite(&inner_ctrl, spec.steps)?;

    // Pin rim endpoints to exact shared rim_y so lip joins seamlessly.
    if let Some(last) = outer_samples.last_mut() {
        last[1] = rim_y;
    }
    if let Some(last) = inner_samples.last_mut() {
        last[1] = rim_y;
    }

    // Verify all interpolated samples stay safely off-axis (except index 0) and finite.
    check_sampled_radii(&outer_samples, "outer")?;
    check_sampled_radii(&inner_samples, "inner")?;

    // Check minimum physical wall thickness between outer and inner sampled profiles.
    let min_wall = min_polyline_distance(&outer_samples, &inner_samples);
    ensure!(
        min_wall >= MIN_WALL_THICKNESS_MM,
        "physical wall thickness ({:.4} mm) falls below minimum {:.2} mm (walls pinch or cross)",
        min_wall,
        MIN_WALL_THICKNESS_MM
    );

    // Build smooth G1 tangent-continuous rolled lip joining outer_rim -> crown -> inner_rim.
    let lip_interior = build_rolled_lip(
        [outer_rim[0], rim_y],
        outer_end_tangent,
        [inner_rim[0], rim_y],
        inner_end_tangent,
        lip_height,
        spec.steps,
    )?;

    // Assemble full open meridian chain from outer axis pole -> outer -> lip -> inner reversed -> inner axis pole.
    let total_profile_pts = outer_samples.len() + lip_interior.len() + inner_samples.len();
    ensure!(
        total_profile_pts <= MAX_PROFILE_POINTS,
        "sampled meridian exceeds budget ({total_profile_pts} > {MAX_PROFILE_POINTS} points)"
    );

    let mut profile = Vec::with_capacity(total_profile_pts);
    profile.extend_from_slice(&outer_samples);
    profile.extend_from_slice(&lip_interior);
    profile.extend(inner_samples.iter().rev().copied());

    // Validate exact 2D closed meridian polygon: no self-intersections, positive CCW signed area.
    validate_closed_meridian(&profile)?;

    // Revolve into watertight Y-up outward-wound Surface with cylindrical seam UVs.
    revolve_surface(&profile, spec.segments)
}

fn validate_params(spec: &Hollow) -> Result<()> {
    ensure!(
        (MIN_SEGMENTS..=MAX_SEGMENTS).contains(&spec.segments),
        "segments ({}) must be in {MIN_SEGMENTS}..={MAX_SEGMENTS}",
        spec.segments
    );
    ensure!(
        (MIN_STEPS..=MAX_STEPS).contains(&spec.steps),
        "steps ({}) must be in {MIN_STEPS}..={MAX_STEPS}",
        spec.steps
    );
    ensure!(
        spec.lip_height.is_finite() && spec.lip_height >= 0.0 && spec.lip_height <= MAX_COORD_MM,
        "lip_height ({}) must be finite and in 0..={MAX_COORD_MM}",
        spec.lip_height
    );
    ensure!(
        (2..=MAX_STATIONS).contains(&spec.outer.len()),
        "outer profile must have 2..={MAX_STATIONS} stations (got {})",
        spec.outer.len()
    );
    ensure!(
        (2..=MAX_STATIONS).contains(&spec.inner.len()),
        "inner profile must have 2..={MAX_STATIONS} stations (got {})",
        spec.inner.len()
    );
    Ok(())
}

fn prepare_profile(
    raw: &[[f64; 2]],
    label: &str,
    require_monotonic_y: bool,
) -> Result<Vec<[f64; 2]>> {
    for (i, &[r, y]) in raw.iter().enumerate() {
        ensure!(
            r.is_finite() && y.is_finite(),
            "{label}[{i}] contains non-finite coordinate [{r}, {y}]"
        );
        ensure!(
            r >= 0.0 && r <= MAX_COORD_MM && y.abs() <= MAX_COORD_MM,
            "{label}[{i}] out of bounds: radius={r}, y={y}"
        );
    }

    let mut out = Vec::with_capacity(raw.len() + 1);
    let first = raw[0];
    if first[0] > AXIS_EPS_MM {
        // Auto-close base end cleanly to the revolution axis at the first station's Y.
        out.push([0.0, first[1]]);
        out.push(first);
    } else {
        // Snap near-axis start onto exact r = 0.0.
        out.push([0.0, first[1]]);
    }

    for (i, &pt) in raw.iter().enumerate().skip(1) {
        ensure!(
            pt[0] > MIN_OFF_AXIS_R_MM,
            "{label}[{i}] radius ({:.6} mm) must stay strictly positive (> {:.4} mm) after axis start",
            pt[0],
            MIN_OFF_AXIS_R_MM
        );
        out.push(pt);
    }

    for i in 0..out.len() - 1 {
        let a = out[i];
        let b = out[i + 1];
        let seg_len = (b[0] - a[0]).hypot(b[1] - a[1]);
        ensure!(
            seg_len > DUP_STATION_EPS_MM,
            "{label} has duplicate or degenerate consecutive stations near index {i}: [{:.4}, {:.4}] -> [{:.4}, {:.4}]",
            a[0],
            a[1],
            b[0],
            b[1]
        );
        if require_monotonic_y {
            ensure!(
                b[1] >= a[1] - 1e-9,
                "{label} profile must be non-decreasing in Y (dropped from {:.4} to {:.4} at span {i})",
                a[1],
                b[1]
            );
            if (b[1] - a[1]).abs() <= 1e-9 {
                ensure!(
                    b[0] > a[0] + DUP_STATION_EPS_MM,
                    "{label} flat horizontal span at y={:.4} must increase in radius (index {i})",
                    a[1]
                );
            }
        }
    }

    let base_y = out[0][1];
    let rim_y = out.last().unwrap()[1];
    if require_monotonic_y {
        ensure!(
            rim_y > base_y + MIN_WALL_THICKNESS_MM,
            "{label} cavity depth ({:.4} mm) must exceed {:.2} mm",
            rim_y - base_y,
            MIN_WALL_THICKNESS_MM
        );
    } else {
        let min_y = out.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        ensure!(
            rim_y > min_y + MIN_WALL_THICKNESS_MM,
            "{label} height ({:.4} mm) must exceed {:.2} mm",
            rim_y - min_y,
            MIN_WALL_THICKNESS_MM
        );
    }

    Ok(out)
}

/// Shape-preserving chord-length Fritsch-Carlson monotone cubic Hermite (PCHIP)
/// interpolation for a 2D meridian `[r(s), y(s)]`.
///
/// Guarantees:
/// - Passes through every station exactly.
/// - Zero overshoot / ringing on flat bases, vertical walls, undercuts, or small `steps`.
/// - Returns sampled points and the unit outgoing tangent `[tr, ty]` at the rim station.
fn sample_monotone_hermite(pts: &[[f64; 2]], steps: usize) -> Result<(Vec<[f64; 2]>, [f64; 2])> {
    let n = pts.len();
    debug_assert!(n >= 2);

    let mut h = Vec::with_capacity(n - 1);
    let mut dr = Vec::with_capacity(n - 1);
    let mut dy = Vec::with_capacity(n - 1);
    for i in 0..n - 1 {
        let seg_r = pts[i + 1][0] - pts[i][0];
        let seg_y = pts[i + 1][1] - pts[i][1];
        let len = seg_r.hypot(seg_y);
        ensure!(len > DUP_STATION_EPS_MM, "degenerate station span {i}");
        h.push(len);
        dr.push(seg_r / len);
        dy.push(seg_y / len);
    }

    let mr = pchip_slopes(&h, &dr);
    let mut my = pchip_slopes(&h, &dy);

    // Keep smooth C1 horizontal tangent at the revolution axis pole when starting with a shallow floor,
    // while preserving steep conical tips and 2-point straight cones.
    if n >= 3 && pts[0][0] == 0.0 && dy[0].abs() < 0.7 * dr[0].abs() {
        my[0] = 0.0;
    }

    let mut samples = Vec::with_capacity((n - 1) * steps + 1);
    samples.push(pts[0]);

    for i in 0..n - 1 {
        let p0 = pts[i];
        let p1 = pts[i + 1];
        let hi = h[i];
        let mr0 = mr[i];
        let mr1 = mr[i + 1];
        let my0 = my[i];
        let my1 = my[i + 1];

        let linear_r = (p1[0] - p0[0]).abs() <= 1e-12 && mr0 == 0.0 && mr1 == 0.0;
        let linear_y = (p1[1] - p0[1]).abs() <= 1e-12 && my0 == 0.0 && my1 == 0.0;

        for step in 1..=steps {
            if step == steps {
                samples.push(p1);
                continue;
            }
            let t = step as f64 / steps as f64;
            let r = if linear_r {
                p0[0]
            } else if linear_y {
                // On exact flat horizontal spans (like axis cap or foot pad), space linearly
                // along radius to avoid unnecessary bunching while keeping y identically flat.
                p0[0] + t * (p1[0] - p0[0])
            } else {
                eval_hermite(p0[0], p1[0], hi, mr0, mr1, t)
            };
            let y = if linear_y {
                p0[1]
            } else if linear_r {
                // On exact vertical wall spans, space linearly in Y.
                p0[1] + t * (p1[1] - p0[1])
            } else {
                eval_hermite(p0[1], p1[1], hi, my0, my1, t)
            };
            samples.push([r, y]);
        }
    }

    // Compute unit tangent at the rim station (fallback to final chord direction if degenerate).
    let mut tr = mr[n - 1];
    let mut ty = my[n - 1];
    let t_norm = tr.hypot(ty);
    if t_norm < 1e-6 {
        tr = dr[n - 2];
        ty = dy[n - 2];
    } else {
        tr /= t_norm;
        ty /= t_norm;
    }

    Ok((samples, [tr, ty]))
}

/// Fritsch-Carlson / Brodlie monotone cubic Hermite slopes for 1D data `y(s)` with
/// span lengths `h[i]` and secant slopes `d[i]`.
fn pchip_slopes(h: &[f64], d: &[f64]) -> Vec<f64> {
    let spans = d.len();
    let n = spans + 1;
    let mut m = vec![0.0; n];
    if spans == 1 {
        m[0] = d[0];
        m[1] = d[0];
        return m;
    }

    // Interior points: Brodlie weighted harmonic mean when adjacent secants agree in sign,
    // zero at extrema or flat spans so there is strictly zero overshoot.
    for i in 1..spans {
        let d0 = d[i - 1];
        let d1 = d[i];
        if d0 * d1 <= 0.0 {
            m[i] = 0.0;
        } else {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            let hm = (w1 + w2) / (w1 / d0 + w2 / d1);
            let limit = 3.0 * d0.abs().min(d1.abs());
            m[i] = hm.clamp(-limit, limit);
        }
    }

    // Non-centered shape-preserving endpoint slopes.
    m[0] = endpoint_slope(h[0], h[1], d[0], d[1]);
    m[n - 1] = endpoint_slope(h[spans - 1], h[spans - 2], d[spans - 1], d[spans - 2]);
    m
}

fn endpoint_slope(h0: f64, h1: f64, d0: f64, d1: f64) -> f64 {
    if d0 == 0.0 {
        return 0.0;
    }
    let mut m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
    if m.signum() != d0.signum() {
        m = 0.0;
    } else if d0.signum() != d1.signum() && m.abs() > 3.0 * d0.abs() {
        m = 3.0 * d0;
    } else if m.abs() > 3.0 * d0.abs() {
        m = 3.0 * d0;
    }
    m
}

#[inline]
fn eval_hermite(p0: f64, p1: f64, h: f64, m0: f64, m1: f64, t: f64) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * p0 + h10 * h * m0 + h01 * p1 + h11 * h * m1
}

fn check_sampled_radii(samples: &[[f64; 2]], label: &str) -> Result<()> {
    for (i, &[r, y]) in samples.iter().enumerate() {
        ensure!(
            r.is_finite() && y.is_finite(),
            "interpolated {label}[{i}] is non-finite"
        );
        if i > 0 {
            ensure!(
                r > MIN_OFF_AXIS_R_MM,
                "interpolated {label}[{i}] crossed or touched axis (r={r:.6} mm)"
            );
        }
    }
    Ok(())
}

/// Build a smooth G1 tangent-continuous rolled lip connecting `outer_rim` (incoming
/// upward tangent `t_out`) across a crown at `y = rim_y + lip_height` down into
/// `inner_rim` (upward wall tangent `t_in`).
///
/// Uses two monotonic cubic Bezier halves separated strictly by `r = r_crown`,
/// guaranteeing non-self-intersection for every valid wall inclination and lip height.
/// Returns only the interior samples (excluding `outer_rim` and `inner_rim`).
fn build_rolled_lip(
    outer_rim: [f64; 2],
    t_out: [f64; 2],
    inner_rim: [f64; 2],
    t_in: [f64; 2],
    lip_height: f64,
    steps: usize,
) -> Result<Vec<[f64; 2]>> {
    ensure!(
        t_out[1] > 0.01,
        "outer wall tangent at rim must rise into the lip (ty={:.4})",
        t_out[1]
    );
    ensure!(
        t_in[1] > 0.01,
        "inner wall tangent at rim must rise into the lip (ty={:.4})",
        t_in[1]
    );

    let r_o = outer_rim[0];
    let r_i = inner_rim[0];
    let rim_y = outer_rim[1];
    let w = r_o - r_i;
    let crown_y = rim_y + lip_height;

    // Position the crown subtly biased by mean rim lean, strictly bounded inside [r_i + 0.25w, r_o - 0.25w].
    let lean_o = (t_out[0] / t_out[1].max(0.25)).clamp(-2.0, 2.0);
    let lean_i = (t_in[0] / t_in[1].max(0.25)).clamp(-2.0, 2.0);
    let slant_shift = (lip_height / 3.0 * 0.5 * (lean_o + lean_i)).clamp(-0.20 * w, 0.20 * w);
    let r_c = (0.5 * (r_o + r_i) + slant_shift).clamp(r_i + 0.25 * w, r_o - 0.25 * w);

    // Arc 1: outer_rim -> crown (monotonically increasing Y, r >= r_c).
    let mut s_o = (BEZIER_CIRCLE_KAPPA * lip_height / t_out[1].max(0.25))
        .min(0.85 * lip_height / t_out[1].max(0.25));
    if t_out[0] < -1e-6 {
        s_o = s_o.min(0.75 * (r_o - r_c) / (-t_out[0]));
    } else if t_out[0] > 1e-6 {
        s_o = s_o.min(0.5 * lip_height.min(w) / t_out[0]);
    }
    let b0 = [r_o, rim_y];
    let b1 = [r_o + s_o * t_out[0], rim_y + s_o * t_out[1]];
    let b2 = [r_c + BEZIER_CIRCLE_KAPPA * (r_o - r_c), crown_y];
    let b3 = [r_c, crown_y];

    // Arc 2: crown -> inner_rim (monotonically decreasing Y, 0 < r <= r_c).
    let mut s_i = (BEZIER_CIRCLE_KAPPA * lip_height / t_in[1].max(0.25))
        .min(0.85 * lip_height / t_in[1].max(0.25));
    if t_in[0] > 1e-6 {
        s_i = s_i.min(0.75 * (r_c - r_i) / t_in[0]);
    } else if t_in[0] < -1e-6 {
        s_i = s_i.min((0.75 * r_i).min(0.5 * lip_height.min(w)) / (-t_in[0]));
    }
    let q0 = [r_c, crown_y];
    let q1 = [r_c - BEZIER_CIRCLE_KAPPA * (r_c - r_i), crown_y];
    let q2 = [r_i + s_i * t_in[0], rim_y + s_i * t_in[1]];
    let q3 = [r_i, rim_y];

    let half_steps = steps.max(4);
    let mut lip_pts = Vec::with_capacity(half_steps * 2 - 1);
    for k in 1..=half_steps {
        let t = k as f64 / half_steps as f64;
        let p = eval_cubic_bezier(b0, b1, b2, b3, t);
        ensure!(
            p[0] > MIN_OFF_AXIS_R_MM,
            "rolled lip outer arc approached axis (r={:.6} mm)",
            p[0]
        );
        lip_pts.push(p);
    }
    for k in 1..half_steps {
        let t = k as f64 / half_steps as f64;
        let p = eval_cubic_bezier(q0, q1, q2, q3, t);
        ensure!(
            p[0] > MIN_OFF_AXIS_R_MM,
            "rolled lip inner arc approached axis (r={:.6} mm)",
            p[0]
        );
        lip_pts.push(p);
    }
    Ok(lip_pts)
}

#[inline]
fn eval_cubic_bezier(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], t: f64) -> [f64; 2] {
    let u = 1.0 - t;
    let u2 = u * u;
    let u3 = u2 * u;
    let t2 = t * t;
    let t3 = t2 * t;
    [
        u3 * p0[0] + 3.0 * u2 * t * p1[0] + 3.0 * u * t2 * p2[0] + t3 * p3[0],
        u3 * p0[1] + 3.0 * u2 * t * p1[1] + 3.0 * u * t2 * p2[1] + t3 * p3[1],
    ]
}

/// Validate that the closed 2D meridian polygon (including implicit axis segment
/// `last -> first`) has positive CCW signed area and zero non-adjacent self-intersections.
fn validate_closed_meridian(profile: &[[f64; 2]]) -> Result<()> {
    let n = profile.len();
    ensure!(n >= 4, "meridian profile must have at least 4 points");

    let mut area2 = 0.0;
    for i in 0..n {
        let a = profile[i];
        let b = profile[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    ensure!(
        area2 > 1e-6,
        "meridian cross-section has non-positive signed area ({:.6} mm^2); outer must enclose inner",
        0.5 * area2
    );

    // Exact non-adjacent segment-segment intersection test across the closed polygon.
    for i in 0..n {
        let a1 = profile[i];
        let a2 = profile[(i + 1) % n];
        let ax_min = a1[0].min(a2[0]);
        let ax_max = a1[0].max(a2[0]);
        let ay_min = a1[1].min(a2[1]);
        let ay_max = a1[1].max(a2[1]);

        for j in (i + 2)..n {
            // Skip wrap-around adjacent segment (i = 0, j = n - 1).
            if i == 0 && j == n - 1 {
                continue;
            }
            let b1 = profile[j];
            let b2 = profile[(j + 1) % n];
            if ax_max < b1[0].min(b2[0]) - 1e-9
                || b1[0].max(b2[0]) < ax_min - 1e-9
                || ay_max < b1[1].min(b2[1]) - 1e-9
                || b1[1].max(b2[1]) < ay_min - 1e-9
            {
                continue;
            }
            if segments_intersect(a1, a2, b1, b2) {
                bail!(
                    "meridian profile self-intersects between spans {i} ([{:.3},{:.3}]->[{:.3},{:.3}]) and {j} ([{:.3},{:.3}]->[{:.3},{:.3}])",
                    a1[0], a1[1], a2[0], a2[1], b1[0], b1[1], b2[0], b2[1]
                );
            }
        }
    }
    Ok(())
}

fn min_polyline_distance(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    let mut best_sq = f64::INFINITY;
    for sa in a.windows(2) {
        for sb in b.windows(2) {
            let d2 = segment_segment_dist_sq(sa[0], sa[1], sb[0], sb[1]);
            if d2 < best_sq {
                best_sq = d2;
                if best_sq == 0.0 {
                    return 0.0;
                }
            }
        }
    }
    best_sq.sqrt()
}

fn segment_segment_dist_sq(a1: [f64; 2], a2: [f64; 2], b1: [f64; 2], b2: [f64; 2]) -> f64 {
    if segments_intersect(a1, a2, b1, b2) {
        return 0.0;
    }
    point_segment_dist_sq(a1, b1, b2)
        .min(point_segment_dist_sq(a2, b1, b2))
        .min(point_segment_dist_sq(b1, a1, a2))
        .min(point_segment_dist_sq(b2, a1, a2))
}

fn point_segment_dist_sq(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let len2 = vx * vx + vy * vy;
    if len2 <= 1e-24 {
        let dx = p[0] - a[0];
        let dy = p[1] - a[1];
        return dx * dx + dy * dy;
    }
    let t = (((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / len2).clamp(0.0, 1.0);
    let dx = p[0] - (a[0] + t * vx);
    let dy = p[1] - (a[1] + t * vy);
    dx * dx + dy * dy
}

fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn on_segment(a: [f64; 2], b: [f64; 2], p: [f64; 2], eps: f64) -> bool {
    p[0] >= a[0].min(b[0]) - eps
        && p[0] <= a[0].max(b[0]) + eps
        && p[1] >= a[1].min(b[1]) - eps
        && p[1] <= a[1].max(b[1]) + eps
}

fn segments_intersect(a1: [f64; 2], a2: [f64; 2], b1: [f64; 2], b2: [f64; 2]) -> bool {
    const EPS: f64 = 1e-9;
    let o1 = orient2d(a1, a2, b1);
    let o2 = orient2d(a1, a2, b2);
    let o3 = orient2d(b1, b2, a1);
    let o4 = orient2d(b1, b2, a2);

    if (o1 > EPS && o2 < -EPS || o1 < -EPS && o2 > EPS)
        && (o3 > EPS && o4 < -EPS || o3 < -EPS && o4 > EPS)
    {
        return true;
    }
    if o1.abs() <= EPS && on_segment(a1, a2, b1, EPS) {
        return true;
    }
    if o2.abs() <= EPS && on_segment(a1, a2, b2, EPS) {
        return true;
    }
    if o3.abs() <= EPS && on_segment(b1, b2, a1, EPS) {
        return true;
    }
    if o4.abs() <= EPS && on_segment(b1, b2, a2, EPS) {
        return true;
    }
    false
}

/// Revolve the closed Y-up meridian `profile` (with `profile[0][0] == 0.0` outer base
/// pole and `profile[last][0] == 0.0` inner cavity pole) around the `+Y` axis.
///
/// Outward right-handed winding:
/// `P(r, y, theta) = (r cos(theta), y, r sin(theta))`, where `dP/ds x dP/dtheta` points
/// strictly outward across outer base (`-Y`), outer wall (`+R`), lip (`+Y`), inner wall (`-R`),
/// and inner cavity floor (`+Y`).
fn revolve_surface(profile: &[[f64; 2]], segments: usize) -> Result<super::Surface> {
    let m = profile.len();
    debug_assert!(m >= 4);
    debug_assert_eq!(profile[0][0], 0.0);
    debug_assert_eq!(profile[m - 1][0], 0.0);

    let ring_count = m - 2; // Strictly off-axis rings: indices 1..m-1
    let cols = segments + 1; // Explicit UV seam column at j = segments matching j = 0 bit-for-bit
    let vertex_count = 2 + ring_count * cols;
    let triangle_count = 2 * segments + (ring_count.saturating_sub(1)) * segments * 2;

    ensure!(
        vertex_count <= MAX_VERTICES,
        "generated vertex count ({vertex_count}) exceeds budget ({MAX_VERTICES})"
    );
    ensure!(
        triangle_count <= MAX_TRIANGLES,
        "generated triangle count ({triangle_count}) exceeds budget ({MAX_TRIANGLES})"
    );

    // Cumulative meridian arc length -> normalized V in [0, 1].
    let mut arc = Vec::with_capacity(m);
    arc.push(0.0);
    for w in profile.windows(2) {
        let seg = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        arc.push(arc.last().unwrap() + seg);
    }
    let total_arc = *arc.last().unwrap();
    ensure!(total_arc > 1e-6, "degenerate zero-length meridian");

    // Precompute deterministic azimuth (cos, sin) table; force exact (1.0, 0.0) at both seam ends.
    let mut cos_sin = Vec::with_capacity(cols);
    for j in 0..cols {
        if j == 0 || j == segments {
            cos_sin.push((1.0_f64, 0.0_f64));
        } else {
            let theta = TAU * (j as f64) / (segments as f64);
            cos_sin.push((theta.cos(), theta.sin()));
        }
    }

    let mut positions = Vec::with_capacity(vertex_count);
    let mut uv = Vec::with_capacity(vertex_count);
    let mut triangles = Vec::with_capacity(triangle_count);

    // Vertex 0: outer base pole on axis.
    let start_pole_idx = 0u32;
    positions.push([0.0, profile[0][1], 0.0]);
    uv.push([0.5, 0.0]);

    // Vertices for each off-axis meridian ring k in 1..m-1.
    for k in 1..(m - 1) {
        let r = profile[k][0];
        let y = profile[k][1];
        let v = arc[k] / total_arc;
        for (j, &(c, s)) in cos_sin.iter().enumerate() {
            let u = (j as f64) / (segments as f64);
            positions.push([r * c, y, r * s]);
            uv.push([u, v]);
        }
    }

    // Last vertex: inner floor pole on axis.
    let end_pole_idx = positions.len() as u32;
    positions.push([0.0, profile[m - 1][1], 0.0]);
    uv.push([0.5, 1.0]);

    let ring_idx = |ring: usize, col: usize| -> u32 { (1 + ring * cols + col) as u32 };

    // Bottom outer pole fan (outward normal -Y): [start_pole, ring(0, j), ring(0, j+1)].
    for j in 0..segments {
        triangles.push([start_pole_idx, ring_idx(0, j), ring_idx(0, j + 1)]);
    }

    // Quad strips between consecutive off-axis rings.
    for r_i in 0..(ring_count - 1) {
        for j in 0..segments {
            let a = ring_idx(r_i, j);
            let b = ring_idx(r_i + 1, j);
            let c = ring_idx(r_i + 1, j + 1);
            let d = ring_idx(r_i, j + 1);
            triangles.push([a, b, d]);
            triangles.push([b, c, d]);
        }
    }

    // Top/inner cavity floor pole fan (outward normal +Y): [ring(last, j), end_pole, ring(last, j+1)].
    let last_ring = ring_count - 1;
    for j in 0..segments {
        triangles.push([
            ring_idx(last_ring, j),
            end_pole_idx,
            ring_idx(last_ring, j + 1),
        ]);
    }

    Ok(super::Surface {
        positions,
        uv,
        triangles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn serde_defaults_and_deny_unknown_fields() {
        let mut params = serde_json::json!({
            "outer": [[0, 0], [25, 0], [25, 40]],
            "inner": [[0, 3], [21, 3], [21, 40]]
        });
        let spec: Hollow = serde_json::from_value(params.clone()).unwrap();
        assert_eq!((spec.segments, spec.steps, spec.lip_height), (64, 6, 0.0));
        let surface = generate(&spec).unwrap();
        let crown = surface
            .positions
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (crown - 42.0).abs() < 1e-9,
            "auto lip must rise by half the rim thickness"
        );
        params["segment"] = serde_json::json!(80);
        let err = serde_json::from_value::<Hollow>(params).unwrap_err();
        assert!(err.to_string().contains("unknown field `segment`"));
    }

    fn signed_volume(s: &super::super::Surface) -> f64 {
        let mut vol6 = 0.0;
        for &[ia, ib, ic] in &s.triangles {
            let a = s.positions[ia as usize];
            let b = s.positions[ib as usize];
            let c = s.positions[ic as usize];
            let cx = b[1] * c[2] - b[2] * c[1];
            let cy = b[2] * c[0] - b[0] * c[2];
            let cz = b[0] * c[1] - b[1] * c[0];
            vol6 += a[0] * cx + a[1] * cy + a[2] * cz;
        }
        vol6 / 6.0
    }

    fn verify_watertight_manifold(s: &super::super::Surface) {
        assert_eq!(s.positions.len(), s.uv.len());
        assert!(!s.triangles.is_empty());
        for p in &s.positions {
            assert!(p.iter().all(|v| v.is_finite()), "non-finite pos: {p:?}");
        }
        for uv in &s.uv {
            assert!(
                uv[0].is_finite()
                    && uv[1].is_finite()
                    && (-1e-9..=1.0 + 1e-9).contains(&uv[0])
                    && (-1e-9..=1.0 + 1e-9).contains(&uv[1]),
                "UV out of [0,1]: {uv:?}"
            );
        }

        // Weld vertices by quantized 3D position (1e-6 mm grid) matching BlueDraft's verifier.
        let mut weld_map: BTreeMap<(i64, i64, i64), usize> = BTreeMap::new();
        let mut welded = Vec::with_capacity(s.positions.len());
        for p in &s.positions {
            let key = (
                (p[0] * 1e6).round() as i64,
                (p[1] * 1e6).round() as i64,
                (p[2] * 1e6).round() as i64,
            );
            let next = weld_map.len();
            let id = *weld_map.entry(key).or_insert(next);
            welded.push(id);
        }

        let mut undirected: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut directed: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut degenerates = 0usize;

        for &[ia, ib, ic] in &s.triangles {
            let w0 = welded[ia as usize];
            let w1 = welded[ib as usize];
            let w2 = welded[ic as usize];
            if w0 == w1 || w1 == w2 || w2 == w0 {
                degenerates += 1;
                continue;
            }
            for (u, v) in [(w0, w1), (w1, w2), (w2, w0)] {
                let edge = if u < v { (u, v) } else { (v, u) };
                *undirected.entry(edge).or_insert(0) += 1;
                *directed.entry((u, v)).or_insert(0) += 1;
            }
        }

        assert_eq!(degenerates, 0, "degenerate welded triangles found");
        let boundary = undirected.values().filter(|&&c| c == 1).count();
        let non_manifold = undirected.values().filter(|&&c| c > 2).count();
        assert_eq!(boundary, 0, "mesh has {boundary} open boundary edges");
        assert_eq!(
            non_manifold, 0,
            "mesh has {non_manifold} non-manifold edges"
        );

        // Every directed half-edge must appear exactly once and have its opposite exactly once.
        for (&(u, v), &cnt) in &directed {
            assert_eq!(
                cnt, 1,
                "duplicate half-edge ({u}->{v}) breaks consistent winding"
            );
            assert_eq!(
                directed.get(&(v, u)).copied().unwrap_or(0),
                1,
                "missing opposite half-edge for ({u}->{v})"
            );
        }

        // Exact topological sphere: Euler characteristic V - E + F = 2.
        let v_cnt = weld_map.len() as isize;
        let e_cnt = undirected.len() as isize;
        let f_cnt = s.triangles.len() as isize;
        assert_eq!(
            v_cnt - e_cnt + f_cnt,
            2,
            "Euler characteristic != 2 (V={v_cnt}, E={e_cnt}, F={f_cnt})"
        );

        // Single connected component across welded vertices.
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); weld_map.len()];
        for &(u, v) in undirected.keys() {
            adj[u].push(v);
            adj[v].push(u);
        }
        let mut seen = BTreeSet::new();
        let mut stack = vec![0usize];
        while let Some(u) = stack.pop() {
            if seen.insert(u) {
                for &nxt in &adj[u] {
                    if !seen.contains(&nxt) {
                        stack.push(nxt);
                    }
                }
            }
        }
        assert_eq!(
            seen.len(),
            weld_map.len(),
            "mesh is not a single connected component"
        );
    }

    #[test]
    fn generic_urn_with_recessed_foot_ring_and_undercut() {
        let spec = Hollow {
            outer: vec![
                [12.0, 3.0],
                [18.0, 2.5],
                [21.0, 0.0],
                [24.5, 0.0],
                [25.5, 1.5],
                [25.5, 3.0],
                [46.0, 28.0],
                [52.0, 52.0],
                [38.0, 76.0],
                [40.0, 86.0],
            ],
            inner: vec![
                [10.0, 8.0],
                [22.0, 10.0],
                [40.0, 29.0],
                [46.0, 52.0],
                [33.0, 76.0],
                [35.0, 86.0],
            ],
            segments: 48,
            steps: 3, // Small steps: must still interpolate smoothly with zero foot-ring dip below Y=0!
            lip_height: 2.5,
        };
        let surf = generate(&spec).expect("urn should succeed");
        verify_watertight_manifold(&surf);
        let vol = signed_volume(&surf);
        assert!(
            vol > 10_000.0,
            "expected positive outward volume, got {vol}"
        );

        let min_y = surf
            .positions
            .iter()
            .map(|p| p[1])
            .fold(f64::INFINITY, f64::min);
        let max_y = surf
            .positions
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            min_y >= -1e-9,
            "foot ring oscillated below Y=0: min_y={min_y}"
        );
        assert!(
            (max_y - 88.5).abs() <= 1e-6,
            "crown should sit at 86 + 2.5 = 88.5, got {max_y}"
        );

        // Determinism check: identical runs produce bit-identical output.
        let surf2 = generate(&spec).unwrap();
        assert_eq!(surf.positions, surf2.positions);
        assert_eq!(surf.uv, surf2.uv);
        assert_eq!(surf.triangles, surf2.triangles);
    }

    #[test]
    fn straight_walled_tumbler_matches_analytic_volume() {
        // Cylinder outer R=30, inner r=26, bottom thick 5, height to rim=60, lip_height=2 (semicircular r_lip=2).
        let spec = Hollow {
            outer: vec![[0.0, 0.0], [30.0, 0.0], [30.0, 60.0]],
            inner: vec![[0.0, 5.0], [26.0, 5.0], [26.0, 60.0]],
            segments: 128,
            steps: 4,
            lip_height: 2.0,
        };
        let surf = generate(&spec).expect("tumbler should succeed");
        verify_watertight_manifold(&surf);

        let vol = signed_volume(&surf);
        // Analytic volume: bottom disc pi*30^2*5 + wall pi*(30^2-26^2)*55 + half-torus lip pi*28*(0.5*pi*2^2) * 2
        // Half-torus Pappus: 2*pi*R_c * (0.5*pi*r^2) = pi^2 * 28 * 4
        let v_bottom = std::f64::consts::PI * 30.0_f64.powi(2) * 5.0;
        let v_wall = std::f64::consts::PI * (30.0_f64.powi(2) - 26.0_f64.powi(2)) * 55.0;
        let v_lip = std::f64::consts::PI.powi(2) * 28.0 * 4.0;
        let expected = v_bottom + v_wall + v_lip;
        let rel_err = (vol - expected).abs() / expected;
        assert!(
            rel_err < 0.005,
            "volume {vol:.2} deviated from analytic {expected:.2} (rel_err={rel_err:.4})"
        );
    }

    #[test]
    fn shallow_flared_dish_with_default_lip_height_and_small_steps() {
        let spec = Hollow {
            outer: vec![[0.0, 0.0], [45.0, 0.0], [72.0, 14.0]],
            inner: vec![[0.0, 4.0], [42.0, 4.0], [66.0, 14.0]],
            segments: 36,
            steps: 1,
            lip_height: 0.0, // Auto semicircular lip: 0.5 * (72 - 66) = 3.0 mm
        };
        let surf = generate(&spec).expect("shallow dish should succeed");
        verify_watertight_manifold(&surf);
        assert!(signed_volume(&surf) > 0.0);
        let max_y = surf
            .positions
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            (max_y - 17.0).abs() <= 1e-6,
            "auto lip crown expected at 17.0, got {max_y}"
        );
    }

    #[test]
    fn rejects_invalid_crossing_thin_and_malformed_profiles() {
        // 1. Crossing walls
        let crossing = Hollow {
            outer: vec![[0.0, 0.0], [30.0, 0.0], [20.0, 40.0], [30.0, 60.0]],
            inner: vec![[0.0, 5.0], [25.0, 5.0], [25.0, 60.0]],
            segments: 32,
            steps: 4,
            lip_height: 2.0,
        };
        assert!(generate(&crossing).is_err(), "crossing walls must fail");

        // 2. Wafer-thin wall (< 0.2 mm)
        let thin = Hollow {
            outer: vec![[0.0, 0.0], [30.0, 0.0], [30.0, 60.0]],
            inner: vec![[0.0, 5.0], [29.9, 5.0], [29.9, 60.0]],
            segments: 32,
            steps: 4,
            lip_height: 0.1,
        };
        assert!(generate(&thin).is_err(), "wafer-thin wall must fail");

        // 3. Inner decreasing Y
        let non_mono = Hollow {
            outer: vec![[0.0, 0.0], [30.0, 0.0], [30.0, 60.0]],
            inner: vec![[0.0, 10.0], [20.0, 6.0], [25.0, 60.0]],
            segments: 32,
            steps: 4,
            lip_height: 2.0,
        };
        assert!(generate(&non_mono).is_err(), "inner decreasing Y must fail");

        // 4. Mismatched rim Y
        let rim_mismatch = Hollow {
            outer: vec![[0.0, 0.0], [30.0, 0.0], [30.0, 60.0]],
            inner: vec![[0.0, 5.0], [25.0, 5.0], [25.0, 58.0]],
            segments: 32,
            steps: 4,
            lip_height: 2.0,
        };
        assert!(
            generate(&rim_mismatch).is_err(),
            "mismatched rim Y must fail"
        );

        // 5. Negative lip_height / segments out of bounds / inner base below outer base
        let neg_lip = Hollow {
            outer: vec![[0.0, 0.0], [30.0, 0.0], [30.0, 60.0]],
            inner: vec![[0.0, 5.0], [25.0, 5.0], [25.0, 60.0]],
            segments: 32,
            steps: 4,
            lip_height: -1.0,
        };
        assert!(generate(&neg_lip).is_err(), "negative lip_height must fail");

        let inverted_base = Hollow {
            outer: vec![[0.0, 6.0], [20.0, 0.0], [30.0, 60.0]],
            inner: vec![[0.0, 5.0], [25.0, 60.0]],
            segments: 32,
            steps: 4,
            lip_height: 2.0,
        };
        assert!(
            generate(&inverted_base).is_err(),
            "inner base below outer recessed dome must fail"
        );

        let bad_segs = Hollow {
            outer: vec![[0.0, 0.0], [30.0, 0.0], [30.0, 60.0]],
            inner: vec![[0.0, 5.0], [25.0, 5.0], [25.0, 60.0]],
            segments: 3,
            steps: 4,
            lip_height: 2.0,
        };
        assert!(
            generate(&bad_segs).is_err(),
            "segments below MIN_SEGMENTS must fail"
        );

        let loop_outer = Hollow {
            outer: vec![
                [0.0, 0.0],
                [30.0, 0.0],
                [30.0, 30.0],
                [20.0, 20.0],
                [35.0, 10.0],
                [35.0, 50.0],
            ],
            inner: vec![[0.0, 5.0], [12.0, 5.0], [12.0, 50.0]],
            segments: 32,
            steps: 2,
            lip_height: 2.0,
        };
        assert!(
            generate(&loop_outer).is_err(),
            "self-intersecting outer must fail"
        );

        let hit_axis = Hollow {
            outer: vec![[0.0, 0.0], [30.0, 0.0], [0.0, 20.0], [30.0, 50.0]],
            inner: vec![[0.0, 5.0], [20.0, 50.0]],
            segments: 32,
            steps: 2,
            lip_height: 2.0,
        };
        assert!(generate(&hit_axis).is_err(), "revisiting axis must fail");

        let too_many_steps = Hollow {
            outer: vec![[0.0, 0.0], [30.0, 0.0], [30.0, 50.0]],
            inner: vec![[0.0, 5.0], [25.0, 5.0], [25.0, 50.0]],
            segments: 64,
            steps: 100,
            lip_height: 2.0,
        };
        assert!(
            generate(&too_many_steps).is_err(),
            "steps > MAX_STEPS must fail"
        );
    }

    #[test]
    fn two_station_conical_vessel_and_reentrant_undercut_succeed() {
        let cone = Hollow {
            outer: vec![[0.0, 0.0], [30.0, 60.0]],
            inner: vec![[0.0, 5.0], [25.0, 60.0]],
            segments: 32,
            steps: 3,
            lip_height: 2.5,
        };
        let surf_cone = generate(&cone).expect("conical cup should succeed");
        verify_watertight_manifold(&surf_cone);
        assert!(signed_volume(&surf_cone) > 0.0);

        let undercut = Hollow {
            outer: vec![
                [14.0, 2.9],
                [18.1, 2.82],
                [19.55, 2.4],
                [20.42, 0.51],
                [21.52, 0.0],
                [24.08, 0.0],
                [25.28, 0.6],
                [25.44, 1.53],
                [25.0, 2.4],
                [25.96, 3.14],
                [38.8, 12.65],
                [48.96, 37.21],
                [53.44, 51.58],
                [53.24, 53.49],
                [55.0, 65.0],
            ],
            inner: vec![
                [12.0, 7.0],
                [18.0, 7.35],
                [28.6, 9.94],
                [38.66, 18.86],
                [45.75, 38.24],
                [49.18, 54.04],
                [50.8, 65.0],
            ],
            segments: 64,
            steps: 2,
            lip_height: 2.2,
        };
        let surf_uc = generate(&undercut).expect("re-entrant undercut vessel should succeed");
        verify_watertight_manifold(&surf_uc);
        assert!(signed_volume(&surf_uc) > 0.0);
        let min_y = surf_uc
            .positions
            .iter()
            .map(|p| p[1])
            .fold(f64::INFINITY, f64::min);
        assert!(min_y >= -1e-9, "foot pad dipped below 0: {min_y}");
    }
}
