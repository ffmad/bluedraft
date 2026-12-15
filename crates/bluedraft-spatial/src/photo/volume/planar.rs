//! Single-view straight faces. Estimate local planes in isotropic image
//! coordinates. Agreement of their angles, convexity and opposing contours
//! supports a parallel-back hypothesis under weak perspective. Even then,
//! hidden geometry and absolute scale remain unknown. A registered second
//! view always takes precedence.
mod contour;
mod facets;
mod relief;
mod scale;

use contour::{boundary_metrics, trace_outer_contour};
use facets::{fit_piecewise_3_gradient, interleaved_pair};
pub(super) use relief::apply_surface;
use scale::analyze_oblique_geometry;
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Regime {
    #[default]
    Inactive,
    SinglePlane,
    MultiFacet,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum OrthoSupport {
    #[default]
    None,
    /// Only 1–2 orthogonal pairs (e.g., wedge/camera with a perpendicular side wall):
    /// provides calibrated metric front relief scale `lambda`, keeps conservative rim back.
    PartialFrontScale,
    /// Verified 2-face orthogonal prism (pure yaw, opposing parallel left/right silhouette edges).
    OrthoPrism2,
    /// Verified 3-face convex orthogonal parallelepiped (3 consistent `lambda_ij`,
    /// convex lower envelope, opposing parallel silhouette edges aligned to plane ridges).
    OrthoBox3,
}

#[derive(Clone, Debug, Default)]
pub(super) struct PlanarGuard {
    pub(super) regime: Regime,
    pub(super) ortho: OrthoSupport,
    pub(super) strength: f32,
    pub(super) ortho_conf: f32,
    pub(super) reason: &'static str,
    pub(super) long_edge_frac: f32,
    pub(super) sharp_corners: usize,
    pub(super) r2_plane: f32,
    pub(super) r2_quad: f32,
    pub(super) r2_pw3: f32,
    pub(super) lambda: f32,
    pub(super) lambda_spread: f32,
    pub(super) axis_align_frac: f32,
    pub(super) parallel_pairs: usize,
    pub(super) geom_front_span: f32,
    pub(super) geom_total_depth: f32,
    aspect: f32,
    /// Single global plane in isotropic camera coords: `x in [-0.5, 0.5]`, `y = (0.5 - v) * aspect`.
    plane1: [f32; 3],
    /// Up to 3 face planes in isotropic camera coords `[p, q, c]` where `d ≈ p*x + q*y + c`.
    planes: [[f32; 3]; 3],
    active_planes: [bool; 3],
    c_back: [f32; 3],
    d_p10: f32,
    d_p50: f32,
    d_p90: f32,
}

impl PlanarGuard {
    pub(super) fn scale_support(&self) -> &'static str {
        match self.ortho {
            OrthoSupport::OrthoBox3 => "three_face_hypothesis",
            OrthoSupport::OrthoPrism2 => "two_face_hypothesis",
            OrthoSupport::PartialFrontScale => "front_relief_only",
            OrthoSupport::None => "none",
        }
    }
    fn inactive(reason: &'static str) -> Self {
        Self {
            reason,
            ..Default::default()
        }
    }
    pub(super) fn is_active(&self) -> bool {
        self.regime != Regime::Inactive && self.strength > 0.0
    }
}

#[inline]
fn eval_p(p: &[f64; 3], x: f64, y: f64) -> f64 {
    p[0] * x + p[1] * y + p[2]
}

#[inline]
fn accum<const N: usize>(a: &mut [[f64; N]; N], b: &mut [f64; N], r: [f64; N], z: f64) {
    for p in 0..N {
        b[p] += r[p] * z;
        for q in 0..N {
            a[p][q] += r[p] * r[q];
        }
    }
}

fn solve_lin<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> [f64; N] {
    for i in 0..N {
        a[i][i] += 1e-8;
    }
    for col in 0..N {
        let mut piv = col;
        for r in col + 1..N {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        a.swap(col, piv);
        b.swap(col, piv);
        if a[col][col].abs() < 1e-12 {
            return [0.0; N];
        }
        for r in col + 1..N {
            let f = a[r][col] / a[col][col];
            for k in col..N {
                a[r][k] -= f * a[col][k];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0; N];
    for r in (0..N).rev() {
        let mut s = b[r];
        for k in r + 1..N {
            s -= a[r][k] * x[k];
        }
        x[r] = s / a[r][r];
    }
    x
}

/// Evaluate geometric boundary straightness, eroded-core disparity coherence, and
/// relative face orientation / silhouette parallelism.
/// Fails closed on registered multi-view inputs, missing/weak depth, or curved geometry.
pub(super) fn analyze(
    inside: &[bool],
    dep: &[f32],
    distance: &[f32],
    w: usize,
    h: usize,
    aspect: f32,
    has_depth: bool,
    registered: bool,
) -> PlanarGuard {
    if registered {
        return PlanarGuard::inactive("registered_views");
    }
    if !has_depth
        || w < 12
        || h < 12
        || inside.len() != w * h
        || dep.len() != w * h
        || distance.len() != w * h
        || !aspect.is_finite()
        || aspect <= 0.
    {
        return PlanarGuard::inactive("no_depth");
    }
    let asp_clamped = aspect.clamp(0.1, 10.0);
    let diag = 1.0f32.hypot(asp_clamped);
    let contour = trace_outer_contour(inside, w, h, asp_clamped);
    let (local_straight, long_edge_frac, curv_ratio, sharp_corners, dp_verts, poly) =
        boundary_metrics(&contour, diag);
    if local_straight < 0.40 || long_edge_frac < 0.58 || curv_ratio > 0.28 || sharp_corners < 2 {
        return PlanarGuard::inactive("curved_boundary");
    }
    let min_core = ((w.min(h) as f32) * 0.045).clamp(3.0, 9.0);
    let mut core_vals: Vec<f32> = (0..w * h)
        .filter_map(|i| {
            (inside[i] && distance[i] >= min_core && dep[i].is_finite()).then_some(dep[i])
        })
        .collect();
    if core_vals.len() < 96 {
        return PlanarGuard::inactive("thin_core");
    }
    core_vals.sort_by(f32::total_cmp);
    let (d_p10, d_p50, d_p90) = (
        core_vals[core_vals.len() / 10],
        core_vals[core_vals.len() / 2],
        core_vals[core_vals.len() * 9 / 10],
    );
    let span = d_p90 - d_p10;
    if !span.is_finite() || span <= 1e-4 {
        return PlanarGuard::inactive("flat_depth");
    }

    // Sample 64x64 eroded core in ISOTROPIC physical camera coords: x in [-0.5, 0.5], y = (0.5 - v) * aspect (Y UP)
    const G: usize = 64;
    let asp64 = asp_clamped as f64;
    let (mut grid_z, mut pts) = ([f32::NAN; G * G], Vec::with_capacity(G * G / 2));
    let (mut ymean, mut a3, mut b3, mut a6, mut b6) = (
        0.0f64,
        [[0.0f64; 3]; 3],
        [0.0f64; 3],
        [[0.0f64; 6]; 6],
        [0.0f64; 6],
    );
    for gy in 0..G {
        let sy = 2 + ((h - 5) * gy) / (G - 1);
        let py = (0.5 - gy as f64 / (G - 1) as f64) * asp64;
        for gx in 0..G {
            let si = sy * w + 2 + ((w - 5) * gx) / (G - 1);
            if !inside[si] || distance[si] < min_core || !dep[si].is_finite() {
                continue;
            }
            let z = ((dep[si] - d_p50) / span).clamp(-2.0, 2.0);
            grid_z[gy * G + gx] = z;
            let (px, zv) = (gx as f64 / (G - 1) as f64 - 0.5, z as f64);
            pts.push((px, py, zv));
            ymean += zv;
            accum(&mut a3, &mut b3, [px, py, 1.0], zv);
            accum(
                &mut a6,
                &mut b6,
                [px, py, 1.0, px * px, px * py, py * py],
                zv,
            );
        }
    }
    if pts.len() < 48 {
        return PlanarGuard::inactive("sparse_core");
    }
    ymean /= pts.len() as f64;
    let (c3, c6) = (solve_lin::<3>(a3, b3), solve_lin::<6>(a6, b6));
    let (mut sst, mut ss1, mut ss6) = (0.0f64, 0.0f64, 0.0f64);
    for &(px, py, zv) in &pts {
        sst += (zv - ymean).powi(2);
        ss1 += (zv - eval_p(&c3, px, py)).powi(2);
        ss6 += (zv
            - (c6[0] * px
                + c6[1] * py
                + c6[2]
                + c6[3] * px * px
                + c6[4] * px * py
                + c6[5] * py * py))
            .powi(2);
    }
    if sst <= 1e-6 {
        return PlanarGuard::inactive("degenerate_variance");
    }
    let (r2_plane, r2_quad) = (
        (1.0 - ss1 / sst).clamp(0.0, 1.0) as f32,
        (1.0 - ss6 / sst).clamp(0.0, 1.0) as f32,
    );
    let (hxx, hxy, hyy) = (2.0 * c6[3], c6[4], 2.0 * c6[5]);
    let quad_lam1 = (0.5
        * (hxx + hyy
            - ((hxx + hyy).powi(2) - 4.0 * (hxx * hyy - hxy * hxy))
                .max(0.0)
                .sqrt())) as f32;
    let (planes, p_cnt, sspw) = fit_piecewise_3_gradient(&grid_z, G, &pts, asp64, c3);
    let r2_pw3 = (1.0 - sspw / sst).clamp(0.0, 1.0) as f32;

    let (mut cur_n, mut cur_neg) = (0usize, 0usize);
    for gy in 4..G - 4 {
        for gx in 4..G - 4 {
            let i = gy * G + gx;
            let (zc, zl, zr, zu, zd) = (
                grid_z[i],
                grid_z[i - 4],
                grid_z[i + 4],
                grid_z[i - 4 * G],
                grid_z[i + 4 * G],
            );
            if zc.is_finite()
                && zl.is_finite()
                && zr.is_finite()
                && zu.is_finite()
                && zd.is_finite()
            {
                cur_n += 1;
                if zl - 2.0 * zc + zr < -0.025 || zu - 2.0 * zc + zd < -0.025 {
                    cur_neg += 1;
                }
            }
        }
    }
    let neg_curv_frac = cur_neg as f32 / cur_n.max(1) as f32;

    let mut out = PlanarGuard {
        regime: Regime::Inactive,
        ortho: OrthoSupport::None,
        strength: 0.0,
        ortho_conf: 0.0,
        reason: "non_planar",
        long_edge_frac,
        sharp_corners,
        r2_plane,
        r2_quad,
        r2_pw3,
        lambda: 0.0,
        lambda_spread: 0.0,
        axis_align_frac: 0.0,
        parallel_pairs: 0,
        geom_front_span: 0.0,
        geom_total_depth: 0.0,
        aspect: asp_clamped,
        plane1: [c3[0] as f32, c3[1] as f32, c3[2] as f32],
        planes: planes.map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]),
        active_planes: [
            p_cnt[0] * 20 >= pts.len(),
            p_cnt[1] * 20 >= pts.len(),
            p_cnt[2] * 20 >= pts.len(),
        ],
        c_back: [0.0; 3],
        d_p10,
        d_p50,
        d_p90,
    };

    // 1. Single plane, front-facing or tilted
    if r2_plane >= 0.90
        && quad_lam1 >= -2.2
        && local_straight >= 0.64
        && long_edge_frac >= 0.88
        && curv_ratio <= 0.11
        && dp_verts <= 8
        && sharp_corners >= 2
    {
        let s = (((r2_plane - 0.88) / 0.10).clamp(0.0, 1.0)
            * ((local_straight - 0.58) / 0.18).clamp(0.0, 1.0)
            * ((long_edge_frac - 0.82) / 0.14).clamp(0.0, 1.0))
        .sqrt();
        out.regime = Regime::SinglePlane;
        out.strength = (0.65 + 0.35 * s).clamp(0.65, 1.0);
        out.reason = "single_plane_polygon";
        return out;
    }

    // 2. Multi-facet piecewise-planar polyhedron regime
    let (pw_gain, var_ratio) = (r2_pw3 - r2_quad, (1.0 - r2_pw3) / (1.0 - r2_quad).max(1e-4));
    if r2_plane < 0.85
        && r2_pw3 >= 0.86
        && pw_gain >= 0.10
        && var_ratio <= 0.36
        && neg_curv_frac <= 0.66
        && local_straight >= 0.40
        && long_edge_frac >= 0.58
        && curv_ratio <= 0.28
        && sharp_corners >= 3
    {
        let d_s =
            ((pw_gain - 0.08) / 0.18).clamp(0.0, 1.0) * ((0.40 - var_ratio) / 0.25).clamp(0.0, 1.0);
        let b_s = ((local_straight - 0.35) / 0.30).clamp(0.0, 1.0)
            * ((long_edge_frac - 0.52) / 0.30).clamp(0.0, 1.0);
        out.regime = Regime::MultiFacet;
        out.strength = (0.72 + 0.28 * (d_s * b_s).sqrt()).clamp(0.72, 1.0);
        out.reason = "piecewise_planar_polyhedron";

        if let Some((facets, counts)) = interleaved_pair(&planes, &pts, asp64) {
            let mut candidate = out.clone();
            candidate.planes = facets.map(|p| p.map(|v| v as f32));
            analyze_oblique_geometry(
                &mut candidate,
                &facets,
                &counts,
                &pts,
                sst,
                &contour,
                &poly,
                diag,
                inside,
                w,
                h,
            );
            if candidate.ortho == OrthoSupport::OrthoPrism2 {
                return candidate;
            }
        }
        analyze_oblique_geometry(
            &mut out, &planes, &p_cnt, &pts, sst, &contour, &poly, diag, inside, w, h,
        );
        return out;
    }

    out.reason = if neg_curv_frac > 0.66 || (r2_quad >= r2_pw3 && r2_plane < 0.90) {
        "curved_surface"
    } else if local_straight < 0.40 || long_edge_frac < 0.58 {
        "curved_boundary"
    } else {
        "weak_planar_evidence"
    };
    out
}

/// Veto unsupported rounded inflation and apply purely geometric depth calibration when verified.

pub(super) fn adjust_fit(
    guard: &PlanarGuard,
    slab: f32,
    roundness: f32,
    depth: f32,
) -> (f32, f32, f32) {
    if !guard.is_active() {
        return (slab, roundness, depth);
    }
    let (s, nr) = (guard.strength, roundness * (1.0 - guard.strength));
    match guard.regime {
        Regime::SinglePlane => (
            slab.max(0.95 * s),
            nr,
            if slab > 0.75 {
                depth
            } else {
                depth.clamp(0.32, 0.72)
            },
        ),
        Regime::MultiFacet => {
            let new_depth = match guard.ortho {
                OrthoSupport::OrthoBox3 | OrthoSupport::OrthoPrism2 => {
                    // Use exact geometrically solved total depth (blended by verification confidence)
                    let c = guard.ortho_conf;
                    (depth * (1.0 - c) + guard.geom_total_depth * c).clamp(0.28, 2.2)
                }
                OrthoSupport::PartialFrontScale => {
                    // Calibrated front relief provides a geometric lower bound; no blanket shrink
                    let target = (guard.geom_front_span * 1.32).clamp(0.42, 1.35);
                    let c = guard.ortho_conf * 0.75;
                    (depth * (1.0 - c) + target * c).max(guard.geom_front_span * 1.08)
                }
                OrthoSupport::None => {
                    // Without orthogonal depth-scale evidence, preserve prior depth safely
                    depth.clamp(0.42, 1.15)
                }
            };
            (slab.max(0.88 * s), nr, new_depth)
        }
        Regime::Inactive => (slab, roundness, depth),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::photo::shape;
    #[test]
    fn planes_need_contour_and_depth_and_never_override_a_side() {
        for (w, h) in [(96usize, 72usize), (179, 128), (235, 141)] {
            let mask: Vec<_> = (0..w * h)
                .map(|i| (2..w - 2).contains(&(i % w)) && (2..h - 2).contains(&(i / w)))
                .collect();
            let distance = shape::distance(&mask, w, h);
            let z: Vec<_> = (0..w * h)
                .map(|i| 0.12 + 0.4 * (i % w) as f32 / w as f32 - 0.2 * (i / w) as f32 / h as f32)
                .collect();
            let solve = |d: &[f32], has, side| {
                analyze(&mask, d, &distance, w, h, h as f32 / w as f32, has, side)
            };
            let a = solve(&z, true, false);
            assert_eq!(a.regime, Regime::SinglePlane);
            let z2: Vec<_> = z.iter().map(|v| 4.7 * v + 1.3).collect();
            assert_eq!(solve(&z2, true, false).regime, a.regime);
            assert!(!solve(&z, true, true).is_active());
            assert!(!solve(&z, false, false).is_active());
            assert!(!solve(&vec![1.; w * h], true, false).is_active());
            let dome: Vec<_> = (0..w * h)
                .map(|i| {
                    let x = (i % w) as f32 / w as f32 - 0.5;
                    let y = (i / w) as f32 / h as f32 - 0.5;
                    1. - x * x - y * y
                })
                .collect();
            assert!(!solve(&dome, true, false).is_active());
        }
    }
}
