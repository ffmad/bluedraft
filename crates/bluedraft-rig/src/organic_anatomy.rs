//! General, domain-agnostic pure-Rust anatomy inference helpers for `organic_rig`.
//!
//! Zero external dependencies beyond `glam` + `std`, zero per-character or species rules,
//! zero assumed anatomical +Z facing, and zero ML weights.
//!
//! Responsibilities:
//! 1. Orientation-invariant 3D bilateral reflection-symmetry plane estimation (`SymmetryFrame`).
//! 2. Normal-coherent localized facial color/eye-pair cue extraction (`FaceColorCue`), rejecting
//!    ground-contact bands and 360-degree wrapped horns/stripes/collars.
//! 3. Multi-part surface-shell ornament detection, bilateral facial ornament pair verification,
//!    and neck-collar / anterior-beak child disambiguation for segmented characters (Regime A).
//! 4. Shared topology + ground-contact + optimal minimum-cost bilateral mirror matching + honest
//!    uncertainty appendage classification (`classify_appendages`) for both Regime A and Regime B.

use glam::DVec3;
use std::collections::VecDeque;

/// Orientation-invariant 3D bilateral reflection symmetry frame in the horizontal plane (perp `up`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SymmetryFrame {
    /// A point lying on the best bilateral symmetry plane (horizontal projection centered on the mesh).
    pub(crate) plane_origin: DVec3,
    /// Unit normal of the symmetry plane (Left <-> Right bilateral axis, perpendicular to `up`).
    pub(crate) side_axis: DVec3,
    /// Unit anterior/posterior axis lying inside the symmetry plane (perpendicular to `up` and `side_axis`).
    pub(crate) fwd_axis: DVec3,
    /// Reflection error on the orthogonal plane (`best_theta + pi/2`), used to detect radial vs bilateral symmetry.
    pub(crate) orth_err_norm: f64,
    /// Normalized bilateral symmetry confidence in `[0.0, 1.0]`.
    pub(crate) symmetry_score: f64,
    /// True when the mesh exhibits a clear planar reflection symmetry (`symmetry_score >= 0.52`).
    pub(crate) has_confident_plane: bool,
    /// True when one symmetry plane is distinctly better than its orthogonal plane (breaks front/back vs left/right).
    pub(crate) is_uniquely_bilateral: bool,
}

impl SymmetryFrame {
    /// Snap a near-midline point gently toward the symmetry plane (e.g. centering thick-neck heads).
    pub(crate) fn center_near_midline(&self, p: DVec3, max_offset: f64, blend: f64) -> DVec3 {
        if !self.has_confident_plane {
            return p;
        }
        let lat = (p - self.plane_origin).dot(self.side_axis);
        if lat.abs() <= max_offset {
            p - self.side_axis * (lat * blend.clamp(0.0, 1.0))
        } else {
            p
        }
    }

    /// Orient `fwd_axis` (and swap to the orthogonal plane only if the mesh has two equally valid
    /// orthogonal symmetry planes and `anterior_hint` clearly aligns with the orthogonal plane).
    pub(crate) fn orient_with_hint(&mut self, up: DVec3, anterior_hint: Option<DVec3>) {
        let Some(hint) = anterior_hint else {
            return;
        };
        let hint_h = (hint - up * hint.dot(up)).normalize_or_zero();
        if hint_h.length_squared() < 0.25 {
            return;
        }
        if !self.is_uniquely_bilateral
            && self.orth_err_norm < 0.062
            && hint_h.dot(self.side_axis).abs() > hint_h.dot(self.fwd_axis).abs() + 0.12
        {
            let new_fwd = if hint_h.dot(self.side_axis) >= 0.0 {
                self.side_axis
            } else {
                -self.side_axis
            };
            let new_side = up.cross(new_fwd).normalize_or_zero();
            if new_side.length_squared() > 0.25 {
                self.fwd_axis = new_fwd;
                self.side_axis = new_side;
                return;
            }
        }
        if self.fwd_axis.dot(hint_h) < 0.0 {
            self.fwd_axis = -self.fwd_axis;
            let s = up.cross(self.fwd_axis).normalize_or_zero();
            if s.length_squared() > 0.25 {
                self.side_axis = s;
            }
        }
    }
}

/// Build an arbitrary deterministic orthonormal basis `(e1, e2)` perpendicular to unit vector `up`.
fn horizontal_basis(up: DVec3) -> (DVec3, DVec3) {
    let ref_v = if up.dot(DVec3::X).abs() < 0.85 {
        DVec3::X
    } else {
        DVec3::Z
    };
    let e1 = (ref_v - up * ref_v.dot(up)).normalize();
    let e2 = up.cross(e1).normalize();
    (e1, e2)
}

fn stratified_pick(len: usize, max_n: usize) -> Vec<usize> {
    if len == 0 || max_n == 0 {
        return Vec::new();
    }
    if len <= max_n {
        return (0..len).collect();
    }
    let mut out = Vec::with_capacity(max_n);
    for i in 0..max_n {
        out.push((i * len) / max_n);
    }
    out
}

/// Evaluate area-weighted mean nearest reflected distance (normalized by `char_diag`) for plane `(origin, normal)`.
fn reflection_error_norm(
    samples: &[(DVec3, f64)],
    origin: DVec3,
    normal: DVec3,
    char_diag: f64,
) -> f64 {
    if samples.is_empty() || char_diag <= 1e-9 {
        return 1.0;
    }
    let mut err_sum = 0.0f64;
    let mut w_sum = 0.0f64;
    for &(p, w) in samples {
        let lat = (p - origin).dot(normal);
        let pref = p - normal * (2.0 * lat);
        let mut best2 = f64::INFINITY;
        for &(q, _) in samples {
            let d2 = (pref - q).length_squared();
            if d2 < best2 {
                best2 = d2;
            }
        }
        err_sum += best2.sqrt() * w;
        w_sum += w;
    }
    if w_sum > 1e-12 {
        (err_sum / w_sum) / char_diag
    } else {
        1.0
    }
}

/// Estimate the global 3D bilateral reflection symmetry plane in `< 1 ms` (orientation-invariant).
pub(crate) fn estimate_bilateral_frame(
    struct_verts: &[usize],
    weld_pos: &[DVec3],
    weld_area: &[f64],
    up: DVec3,
    char_diag: f64,
    fallback_origin: DVec3,
) -> SymmetryFrame {
    let (e1, e2) = horizontal_basis(up);
    if struct_verts.len() < 8 || char_diag <= 1e-9 {
        return SymmetryFrame {
            plane_origin: fallback_origin,
            side_axis: e1,
            fwd_axis: e2,
            orth_err_norm: 1.0,
            symmetry_score: 0.0,
            has_confident_plane: false,
            is_uniquely_bilateral: false,
        };
    }

    // Area-weighted structural centroid as initial symmetry-plane origin
    let mut c_sum = DVec3::ZERO;
    let mut a_sum = 0.0f64;
    for &v in struct_verts {
        let aw = weld_area[v].max(1e-9);
        c_sum += weld_pos[v] * aw;
        a_sum += aw;
    }
    let center0 = if a_sum > 1e-12 {
        c_sum / a_sum
    } else {
        fallback_origin
    };

    // Stratified subsamples for fast coarse (24 angles) + fine (1.5 deg + offset) search
    let coarse_idxs = stratified_pick(struct_verts.len(), 120);
    let coarse_samples: Vec<(DVec3, f64)> = coarse_idxs
        .into_iter()
        .map(|i| {
            let v = struct_verts[i];
            (weld_pos[v], weld_area[v].max(1e-9))
        })
        .collect();

    let n_coarse = 24usize;
    let mut coarse_scores: Vec<(f64, f64)> = Vec::with_capacity(n_coarse); // (err, theta)
    for k in 0..n_coarse {
        let theta = (k as f64) * std::f64::consts::PI / (n_coarse as f64);
        let n = (e1 * theta.cos() + e2 * theta.sin()).normalize();
        let err = reflection_error_norm(&coarse_samples, center0, n, char_diag);
        coarse_scores.push((err, theta));
    }
    coarse_scores.sort_by(|a, b| a.0.total_cmp(&b.0));

    let fine_idxs = stratified_pick(struct_verts.len(), 170);
    let fine_samples: Vec<(DVec3, f64)> = fine_idxs
        .into_iter()
        .map(|i| {
            let v = struct_verts[i];
            (weld_pos[v], weld_area[v].max(1e-9))
        })
        .collect();

    // Refine around the best 2 coarse candidates (protects against near-ties between orthogonal planes)
    let step_coarse = std::f64::consts::PI / (n_coarse as f64);
    let mut best_theta = coarse_scores[0].1;
    let mut best_err = f64::INFINITY;
    for &(_, seed_theta) in coarse_scores.iter().take(2) {
        for s in -4..=4 {
            let theta = seed_theta + (s as f64) * (step_coarse * 0.25);
            let n = (e1 * theta.cos() + e2 * theta.sin()).normalize();
            let err = reflection_error_norm(&fine_samples, center0, n, char_diag);
            if err < best_err {
                best_err = err;
                best_theta = theta;
            }
        }
    }

    let side_axis = (e1 * best_theta.cos() + e2 * best_theta.sin()).normalize();
    // Small lateral plane-origin refinement (handles a single asymmetric horn/tail pulling global COM)
    let mut best_origin = center0;
    for s in -3..=3 {
        if s == 0 {
            continue;
        }
        let cand_origin = center0 + side_axis * ((s as f64) * 0.012 * char_diag);
        let err = reflection_error_norm(&fine_samples, cand_origin, side_axis, char_diag);
        if err < best_err - 1e-5 {
            best_err = err;
            best_origin = cand_origin;
        }
    }

    let fwd_axis = up.cross(side_axis).normalize();
    let orth_err = reflection_error_norm(&fine_samples, best_origin, fwd_axis, char_diag);

    let symmetry_score = (1.0 - best_err / 0.095).clamp(0.0, 1.0);
    let has_confident_plane = symmetry_score >= 0.52 && best_err <= 0.052;
    let is_uniquely_bilateral =
        has_confident_plane && (orth_err > best_err * 1.20 + 0.007 || orth_err > 0.068);

    SymmetryFrame {
        plane_origin: best_origin,
        side_axis,
        fwd_axis,
        orth_err_norm: orth_err,
        symmetry_score,
        has_confident_plane,
        is_uniquely_bilateral,
    }
}

/// Normal-coherent localized facial color/material cue (rejects ground-band paws and 360-deg wrapped horns/stripes).
#[derive(Debug, Clone)]
pub(crate) struct FaceColorCue {
    pub(crate) centroid: DVec3,
    pub(crate) outward_dir: DVec3,
    pub(crate) confidence: f64,
    pub(crate) has_eye_pair: bool,
    pub(crate) radius: f64,
    pub(crate) face_verts: Vec<usize>,
}

#[derive(Debug, Clone)]
struct SalientPatch {
    verts: Vec<usize>,
    centroid: DVec3,
    area: f64,
    mean_norm_raw: DVec3,
    mean_norm: DVec3,
    coherence: f64,
    mean_rgb: DVec3,
    lum: f64,
    ring_lum: f64,
    elev: f64,
}

fn rgb_luma(c: DVec3) -> f64 {
    0.299 * c.x + 0.587 * c.y + 0.114 * c.z
}

/// Extract a localized, normal-coherent facial feature cue (preferring bilateral symmetric eye pairs
/// on a single outward hemisphere) from optional vertex colors / material base colors.
#[allow(clippy::too_many_arguments)]
pub(crate) fn detect_localized_face_cue(
    struct_verts: &[usize],
    is_struct_vert: &[bool],
    weld_pos: &[DVec3],
    weld_norm: &[DVec3],
    weld_area: &[f64],
    weld_adj: &[Vec<(usize, f64)>],
    weld_color: &[DVec3],
    weld_color_sal: &[f64],
    color_sal_thresh: f64,
    up: DVec3,
    g_min: DVec3,
    g_max: DVec3,
    char_diag: f64,
    total_area: f64,
    sym_frame: &SymmetryFrame,
) -> Option<FaceColorCue> {
    if !color_sal_thresh.is_finite() || struct_verts.is_empty() || char_diag <= 1e-9 {
        return None;
    }
    let up_min = g_min.dot(up);
    let up_span = (g_max.dot(up) - up_min).max(1e-6);
    let n_weld = weld_pos.len();

    // Mark eligible salient vertices above the floor-contact band (`elev >= 0.14`)
    let mut is_sal = vec![false; n_weld];
    for &u in struct_verts {
        let elev = (weld_pos[u].dot(up) - up_min) / up_span;
        if elev >= 0.14 && weld_color_sal[u] >= color_sal_thresh {
            is_sal[u] = true;
        }
    }

    // Connected components of salient vertices
    let mut visited = vec![false; n_weld];
    let mut patches: Vec<SalientPatch> = Vec::new();
    let mut q = VecDeque::new();
    for &seed in struct_verts {
        if !is_sal[seed] || visited[seed] {
            continue;
        }
        visited[seed] = true;
        q.push_back(seed);
        let mut verts = Vec::new();
        while let Some(u) = q.pop_front() {
            verts.push(u);
            for &(nb, _) in &weld_adj[u] {
                if nb < n_weld && is_struct_vert[nb] && is_sal[nb] && !visited[nb] {
                    visited[nb] = true;
                    q.push_back(nb);
                }
            }
        }
        if verts.len() < 2 {
            continue;
        }
        let mut p_sum = DVec3::ZERO;
        let mut n_sum = DVec3::ZERO;
        let mut c_sum = DVec3::ZERO;
        let mut a_sum = 0.0f64;
        let mut ring_lum_sum = 0.0f64;
        let mut ring_cnt = 0usize;
        for &u in &verts {
            let aw = weld_area[u].max(1e-9);
            p_sum += weld_pos[u] * aw;
            n_sum += weld_norm[u] * aw;
            c_sum += weld_color[u] * aw;
            a_sum += aw;
            for &(nb, _) in &weld_adj[u] {
                if nb < n_weld && is_struct_vert[nb] && !is_sal[nb] {
                    ring_lum_sum += rgb_luma(weld_color[nb]);
                    ring_cnt += 1;
                }
            }
        }
        if a_sum <= 1e-12 {
            continue;
        }
        let centroid = p_sum / a_sum;
        let mean_norm_raw = n_sum / a_sum;
        let coherence = mean_norm_raw.length().clamp(0.0, 1.0);
        let mean_norm = mean_norm_raw.normalize_or_zero();
        let mean_rgb = c_sum / a_sum;
        let lum = rgb_luma(mean_rgb);
        let ring_lum = if ring_cnt > 0 {
            ring_lum_sum / (ring_cnt as f64)
        } else {
            0.5
        };
        let elev = ((centroid.dot(up) - up_min) / up_span).clamp(0.0, 1.0);
        // Reject 360-degree wrapped horns, stripes, collars, or bottom rings via outward normal coherence!
        if coherence >= 0.42 {
            patches.push(SalientPatch {
                verts,
                centroid,
                area: a_sum,
                mean_norm_raw,
                mean_norm,
                coherence,
                mean_rgb,
                lum,
                ring_lum,
                elev,
            });
        }
    }

    if patches.is_empty() {
        return None;
    }

    // Option A: Bilateral symmetric eye-pair constellation (strongest domain-agnostic face cue!)
    let mut best_pair: Option<(f64, FaceColorCue)> = None;
    for i in 0..patches.len() {
        let a = &patches[i];
        if a.area > 0.045 * total_area || a.elev < 0.25 {
            continue;
        }
        for j in (i + 1)..patches.len() {
            let b = &patches[j];
            if b.area > 0.045 * total_area || b.elev < 0.25 {
                continue;
            }
            let sep_vec = b.centroid - a.centroid;
            let sep_h = (sep_vec - up * sep_vec.dot(up)).length();
            if sep_h < 0.030 * char_diag || sep_h > 0.34 * char_diag {
                continue;
            }
            let elev_diff = (a.elev - b.elev).abs();
            if elev_diff > 0.10 {
                continue;
            }
            let area_ratio = a.area.min(b.area) / a.area.max(b.area).max(1e-12);
            if area_ratio < 0.40 {
                continue;
            }
            let color_diff = (a.mean_rgb - b.mean_rgb).length();
            if color_diff > 0.36 {
                continue;
            }
            let norm_dot = a.mean_norm.dot(b.mean_norm);
            if norm_dot < 0.32 {
                continue;
            }
            let raw_sum = a.mean_norm_raw + b.mean_norm_raw;
            let raw_len = raw_sum.length();
            let horiz_raw = raw_sum - up * raw_sum.dot(up);
            // Reject upward-facing dorsal caps / crown / antenna tips whose normal points mainly +up!
            if raw_len < 1e-6 || horiz_raw.length() < 0.42 * raw_len {
                continue;
            }
            let out_dir = horiz_raw.normalize_or_zero();
            if out_dir.length_squared() < 0.25 {
                continue;
            }
            // Outward normal should be roughly perpendicular to the eye-to-eye separation axis
            let sep_dir = (sep_vec - up * sep_vec.dot(up)).normalize_or_zero();
            if out_dir.dot(sep_dir).abs() > 0.45 {
                continue;
            }
            // Symmetry plane check when confident
            let mut sym_bonus = 0.0f64;
            if sym_frame.has_confident_plane {
                let la = (a.centroid - sym_frame.plane_origin).dot(sym_frame.side_axis);
                let lb = (b.centroid - sym_frame.plane_origin).dot(sym_frame.side_axis);
                let fa = (a.centroid - sym_frame.plane_origin).dot(sym_frame.fwd_axis);
                let fb = (b.centroid - sym_frame.plane_origin).dot(sym_frame.fwd_axis);
                if la * lb < 0.0
                    && (la.abs() - lb.abs()).abs() <= 0.045 * char_diag + 0.32 * (la.abs() + lb.abs())
                    && (fa - fb).abs() <= 0.065 * char_diag
                {
                    sym_bonus = 0.55;
                } else if sym_frame.is_uniquely_bilateral {
                    // On a clearly bilateral body, reject eye pairs that violate mirror symmetry
                    continue;
                }
            }
            let dark_contrast = (((a.ring_lum - a.lum) + (b.ring_lum - b.lum)) * 0.5).max(0.0);
            let mid = 0.5 * (a.centroid + b.centroid);
            // Check for an optional nearby 3rd midline mouth/nose/beak/mask feature facing the same hemisphere
            let mut face_verts: Vec<usize> = Vec::with_capacity(a.verts.len() + b.verts.len());
            face_verts.extend_from_slice(&a.verts);
            face_verts.extend_from_slice(&b.verts);
            let mut has_midline = false;
            for (k, c) in patches.iter().enumerate() {
                if k != i
                    && k != j
                    && c.area <= 0.16 * total_area
                    && (c.centroid - mid).length() <= 0.22 * char_diag
                    && c.mean_norm.dot(out_dir) > 0.30
                {
                    has_midline = true;
                    face_verts.extend_from_slice(&c.verts);
                }
            }
            face_verts.sort_unstable();
            face_verts.dedup();
            let radius = face_verts
                .iter()
                .map(|&v| (weld_pos[v] - mid).length())
                .fold(0.5 * sep_h, f64::max)
                .clamp(0.04 * char_diag, 0.24 * char_diag);
            let score = 1.0
                + sym_bonus
                + 0.45 * (a.coherence + b.coherence) * 0.5
                + 0.40 * norm_dot
                + 0.55 * dark_contrast.min(0.60)
                + 0.40 * ((a.elev + b.elev) * 0.5)
                + if has_midline { 0.35 } else { 0.0 }
                - 0.30 * color_diff;
            let conf = (0.76 + 0.14 * sym_bonus.min(1.0) + if has_midline { 0.06 } else { 0.0 })
                .clamp(0.0, 0.96);
            if best_pair.as_ref().is_none_or(|(bs, _)| score > *bs) {
                best_pair = Some((
                    score,
                    FaceColorCue {
                        centroid: mid,
                        outward_dir: out_dir,
                        confidence: conf,
                        has_eye_pair: true,
                        radius,
                        face_verts,
                    },
                ));
            }
        }
    }

    // Option B: Single coherent localized facial patch (e.g. bright painted face mask containing dark eyes,
    // visor, or painted snout). Also inspect both internal contrasting sub-regions AND enclosed topological
    // holes (e.g. dark eyes matching the body tone surrounded by a bright face mask) for bilateral eye pairs!
    let mut best_single: Option<(f64, FaceColorCue)> = None;
    let mut in_patch = vec![false; n_weld];
    let mut in_dark = vec![false; n_weld];
    let mut sub_vis = vec![false; n_weld];
    let mut hole_vis = vec![false; n_weld];
    let mut touched_holes: Vec<usize> = Vec::new();
    for p in &patches {
        if p.coherence < 0.52 || p.elev < 0.28 || p.area > 0.16 * total_area {
            continue;
        }
        let raw_len = p.mean_norm_raw.length();
        let horiz_raw = p.mean_norm_raw - up * p.mean_norm_raw.dot(up);
        if raw_len < 1e-6 || horiz_raw.length() < 0.42 * raw_len {
            continue;
        }
        let out_dir = horiz_raw.normalize_or_zero();
        if out_dir.length_squared() < 0.25 {
            continue;
        }
        let mut midline_bonus = 0.0f64;
        if sym_frame.has_confident_plane {
            let lat = (p.centroid - sym_frame.plane_origin)
                .dot(sym_frame.side_axis)
                .abs();
            if lat <= 0.10 * char_diag {
                midline_bonus = 0.35;
            } else if sym_frame.is_uniquely_bilateral && lat > 0.22 * char_diag {
                continue;
            }
        }

        // Check for bilateral contrasting eye spots both as enclosed topological holes AND internal sub-patches
        let mut internal_eye_pair: Option<(DVec3, DVec3, f64)> = None; // (eye_mid, eye_out_dir, contrast)
        let mut enclosed_verts: Vec<usize> = Vec::new();
        if p.verts.len() >= 12 {
            for &u in &p.verts {
                in_patch[u] = true;
            }
            let mut spots: Vec<(DVec3, f64, DVec3, f64)> = Vec::new(); // (centroid, area, mean_norm, contrast)

            // Source 1: Enclosed topological holes completely surrounded by this coherent face mask
            let max_hole_verts = (p.verts.len() / 2).clamp(16, 480);
            touched_holes.clear();
            for &u in &p.verts {
                for &(nb, _) in &weld_adj[u] {
                    if nb >= n_weld || !is_struct_vert[nb] || in_patch[nb] || hole_vis[nb] {
                        continue;
                    }
                    hole_vis[nb] = true;
                    touched_holes.push(nb);
                    q.clear();
                    q.push_back(nb);
                    let mut comp: Vec<usize> = Vec::new();
                    let mut escaped = false;
                    while let Some(cur) = q.pop_front() {
                        comp.push(cur);
                        if comp.len() > max_hole_verts {
                            escaped = true;
                            break;
                        }
                        for &(v, _) in &weld_adj[cur] {
                            if v < n_weld && is_struct_vert[v] && !in_patch[v] && !hole_vis[v] {
                                hole_vis[v] = true;
                                touched_holes.push(v);
                                q.push_back(v);
                            }
                        }
                    }
                    if !escaped && !comp.is_empty() {
                        let mut sp_p = DVec3::ZERO;
                        let mut sp_n = DVec3::ZERO;
                        let mut sp_a = 0.0f64;
                        let mut sp_lum = 0.0f64;
                        for &v in &comp {
                            let aw = weld_area[v].max(1e-9);
                            sp_p += weld_pos[v] * aw;
                            sp_n += weld_norm[v] * aw;
                            sp_lum += rgb_luma(weld_color[v]) * aw;
                            sp_a += aw;
                        }
                        if sp_a > 1e-9 && sp_a <= 0.35 * p.area {
                            enclosed_verts.extend_from_slice(&comp);
                            let sn = (sp_n / sp_a).normalize_or_zero();
                            let contrast = (p.lum - sp_lum / sp_a).abs();
                            if contrast >= 0.18 && sn.dot(out_dir) > 0.25 {
                                spots.push((sp_p / sp_a, sp_a, sn, contrast));
                            }
                        }
                    }
                }
            }
            for &v in &touched_holes {
                hole_vis[v] = false;
            }

            // Source 2: Internal contrasting dark sub-patches already inside `p.verts`
            if p.verts.len() >= 16 {
                let mut lums: Vec<f64> = p.verts.iter().map(|&u| rgb_luma(weld_color[u])).collect();
                lums.sort_by(f64::total_cmp);
                let p75_lum = lums[(lums.len() * 3) / 4];
                let p10_lum = lums[lums.len() / 10];
                if p75_lum - p10_lum >= 0.24 {
                    let dark_cut = (p75_lum - 0.26).min(0.5 * (p75_lum + p10_lum) + 0.04);
                    for &u in &p.verts {
                        in_dark[u] = rgb_luma(weld_color[u]) <= dark_cut;
                        sub_vis[u] = false;
                    }
                    for &seed in &p.verts {
                        if !in_dark[seed] || sub_vis[seed] {
                            continue;
                        }
                        sub_vis[seed] = true;
                        q.clear();
                        q.push_back(seed);
                        let mut sp_p = DVec3::ZERO;
                        let mut sp_n = DVec3::ZERO;
                        let mut sp_a = 0.0f64;
                        let mut sp_lum = 0.0f64;
                        let mut sp_cnt = 0usize;
                        while let Some(u) = q.pop_front() {
                            sp_cnt += 1;
                            let aw = weld_area[u].max(1e-9);
                            sp_p += weld_pos[u] * aw;
                            sp_n += weld_norm[u] * aw;
                            sp_lum += rgb_luma(weld_color[u]) * aw;
                            sp_a += aw;
                            for &(nb, _) in &weld_adj[u] {
                                if nb < n_weld && in_patch[nb] && in_dark[nb] && !sub_vis[nb] {
                                    sub_vis[nb] = true;
                                    q.push_back(nb);
                                }
                            }
                        }
                        if sp_cnt >= 2 && sp_a > 1e-9 && sp_a <= 0.35 * p.area {
                            let sn = (sp_n / sp_a).normalize_or_zero();
                            let contrast = (p75_lum - sp_lum / sp_a).max(0.0);
                            if sn.dot(out_dir) > 0.25 {
                                spots.push((sp_p / sp_a, sp_a, sn, contrast));
                            }
                        }
                    }
                    for &u in &p.verts {
                        in_dark[u] = false;
                        sub_vis[u] = false;
                    }
                }
            }

            for &u in &p.verts {
                in_patch[u] = false;
            }

            let mut best_eye_s = -1.0f64;
            for si in 0..spots.len() {
                let (ca, aa, na, cta) = spots[si];
                for sj in (si + 1)..spots.len() {
                    let (cb, ab, nb, ctb) = spots[sj];
                    let dv = cb - ca;
                    let sep_h = (dv - up * dv.dot(up)).length();
                    let dy = dv.dot(up).abs();
                    let ar = aa.min(ab) / aa.max(ab).max(1e-12);
                    if sep_h < 0.025 * char_diag
                        || sep_h > 0.30 * char_diag
                        || dy > 0.06 * char_diag
                        || ar < 0.40
                    {
                        continue;
                    }
                    if sym_frame.has_confident_plane {
                        let la = (ca - sym_frame.plane_origin).dot(sym_frame.side_axis);
                        let lb = (cb - sym_frame.plane_origin).dot(sym_frame.side_axis);
                        let fa = (ca - sym_frame.plane_origin).dot(sym_frame.fwd_axis);
                        let fb = (cb - sym_frame.plane_origin).dot(sym_frame.fwd_axis);
                        if la * lb >= 0.0
                            || (la.abs() - lb.abs()).abs() > 0.04 * char_diag + 0.30 * (la.abs() + lb.abs())
                            || (fa - fb).abs() > 0.06 * char_diag
                        {
                            continue;
                        }
                    }
                    let e_out = ((na + nb) - up * (na + nb).dot(up)).normalize_or_zero();
                    if e_out.length_squared() < 0.25 || e_out.dot(out_dir) < 0.45 {
                        continue;
                    }
                    let contrast = 0.5 * (cta + ctb);
                    let sc = ar + 0.5 * e_out.dot(out_dir) + 0.45 * contrast + 0.25 * (aa + ab) / p.area.max(1e-9);
                    if sc > best_eye_s {
                        best_eye_s = sc;
                        internal_eye_pair = Some((0.5 * (ca + cb), e_out, contrast));
                    }
                }
            }
        }

        let (cue_centroid, cue_out, has_eye_pair, eye_contrast) =
            if let Some((em, eo, ec)) = internal_eye_pair {
                (p.centroid.lerp(em, 0.55), (out_dir + eo).normalize_or(out_dir), true, ec)
            } else {
                (p.centroid, out_dir, false, 0.0)
            };
        let mut face_verts = Vec::with_capacity(p.verts.len() + enclosed_verts.len());
        face_verts.extend_from_slice(&p.verts);
        face_verts.extend_from_slice(&enclosed_verts);
        face_verts.sort_unstable();
        face_verts.dedup();
        let radius = face_verts
            .iter()
            .map(|&v| (weld_pos[v] - cue_centroid).length())
            .fold(0.04 * char_diag, f64::max)
            .clamp(0.04 * char_diag, 0.26 * char_diag);
        let area_frac = (p.area / total_area.max(1e-9)).clamp(0.0, 0.16);
        let horizontality = (horiz_raw.length() / raw_len.max(1e-9)).clamp(0.0, 1.0);
        let score = 0.65 * p.coherence
            + 0.45 * p.elev
            + 0.45 * horizontality
            + midline_bonus
            + 1.5 * area_frac.min(0.06)
            + if has_eye_pair { 1.45 + 0.40 * eye_contrast.min(0.60) } else { 0.0 };
        let conf = if has_eye_pair {
            (0.84 + 0.10 * p.coherence + if midline_bonus > 0.0 { 0.04 } else { 0.0 }).clamp(0.0, 0.96)
        } else {
            (0.64 + 0.18 * p.coherence + if midline_bonus > 0.0 { 0.08 } else { 0.0 }).clamp(0.0, 0.88)
        };
        if best_single.as_ref().is_none_or(|(bs, _)| score > *bs) {
            best_single = Some((
                score,
                FaceColorCue {
                    centroid: cue_centroid,
                    outward_dir: cue_out,
                    confidence: conf,
                    has_eye_pair,
                    radius,
                    face_verts,
                },
            ));
        }
    }

    match (best_pair, best_single) {
        (Some((sa, ca)), Some((sb, cb))) => {
            if cb.has_eye_pair && sb > sa + 0.15 {
                Some(cb)
            } else {
                Some(ca)
            }
        }
        (Some((_, ca)), None) => Some(ca),
        (None, Some((_, cb))) => Some(cb),
        (None, None) => None,
    }
}

/// Detect whether a component is a volumetric, elongated tubular limb segment (e.g. a tucked
/// upper arm or forearm resting close alongside a torso or thigh) so Stage 1 ornament filters
/// never swallow real articulated limbs as flush inlays!
pub(crate) fn is_volumetric_limb_segment(
    rel_area: f64,
    rel_ext: f64,
    flatness: f64,
    elongation: f64,
    in_frac: f64,
) -> bool {
    rel_area >= 0.013
        && rel_ext >= 0.115
        && flatness >= 0.36
        && elongation >= 1.60
        && in_frac < 0.72
}

/// Detect larger flush surface shells OR partially-buried embedded ellipsoid caps (e.g. belly
/// patches, chest bibs, facial eye-discs, curved markings) using TRUE signed exterior protrusion
/// outside the host surface (ignoring buried interior volume inside the host).
#[allow(clippy::too_many_arguments)]
pub(crate) fn is_flush_surface_shell(
    rel_area: f64,
    rel_ext: f64,
    min_u: f64,
    p90_ext: f64,
    max_ext: f64,
    flush_ext_frac: f64,
    extent: f64,
    flatness: f64,
    char_diag: f64,
) -> bool {
    let protrusion_ratio = max_ext / extent.max(1e-6);
    let embedded_or_tight_cap = min_u <= 0.042 * char_diag
        && p90_ext <= 0.036 * char_diag
        && max_ext <= 0.060 * char_diag
        && flush_ext_frac >= 0.84
        && protrusion_ratio < 0.24;
    let thin_curvy_patch = min_u <= 0.035 * char_diag
        && p90_ext <= 0.046 * char_diag
        && max_ext <= 0.075 * char_diag
        && flush_ext_frac >= 0.76
        && flatness < 0.34
        && protrusion_ratio < 0.25;
    rel_area < 0.22 && rel_ext < 0.48 && (embedded_or_tight_cap || thin_curvy_patch)
}

/// Compact descriptor of a host-bound ornament for Regime A facial feature verification.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HostOrnamentSummary {
    pub(crate) host_comp: usize,
    pub(crate) centroid: DVec3,
    pub(crate) area: f64,
    pub(crate) extent: f64,
    pub(crate) mean_color: Option<DVec3>,
}

/// Evidence that a structural component hosts genuine bilateral facial features (eyes + optional nose/beak).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HostFacialEvidence {
    pub(crate) has_eye_pair: bool,
    pub(crate) has_midline_feature: bool,
    pub(crate) face_forward: Option<DVec3>,
    pub(crate) compact_count: usize,
}

/// Analyze detached ornaments hosted by `host_comp` to distinguish a true face (bilateral symmetric eye pair
/// on one outward hemisphere + optional midline nose/mouth/beak) from scattered torso/belly spots.
#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_host_facial_ornaments(
    host_comp: usize,
    host_centroid: DVec3,
    host_extent: f64,
    ornaments: &[HostOrnamentSummary],
    sym_frame: &SymmetryFrame,
    up: DVec3,
    char_diag: f64,
) -> HostFacialEvidence {
    let local: Vec<&HostOrnamentSummary> = ornaments
        .iter()
        .filter(|o| o.host_comp == host_comp && o.extent < 0.24 * char_diag)
        .collect();
    let compact_count = local.iter().filter(|o| o.extent < 0.14 * char_diag).count();
    if local.len() < 2 {
        return HostFacialEvidence {
            has_eye_pair: false,
            has_midline_feature: false,
            face_forward: None,
            compact_count,
        };
    }

    let mut best_pair: Option<(f64, DVec3, bool)> = None; // (score, fwd_dir, has_midline)
    for i in 0..local.len() {
        let a = local[i];
        let da = a.centroid - host_centroid;
        let da_h = da - up * da.dot(up);
        if da_h.length() < 0.12 * host_extent.max(0.03 * char_diag) {
            continue;
        }
        for j in (i + 1)..local.len() {
            let b = local[j];
            let db = b.centroid - host_centroid;
            let db_h = db - up * db.dot(up);
            if db_h.length() < 0.12 * host_extent.max(0.03 * char_diag) {
                continue;
            }
            let area_ratio = a.area.min(b.area) / a.area.max(b.area).max(1e-12);
            let ext_ratio = a.extent.min(b.extent) / a.extent.max(b.extent).max(1e-9);
            if area_ratio < 0.42 || ext_ratio < 0.55 {
                continue;
            }
            let h_diff = ((a.centroid - b.centroid).dot(up)).abs();
            if h_diff > 0.085 * char_diag {
                continue;
            }
            let sep_h = ((b.centroid - a.centroid) - up * (b.centroid - a.centroid).dot(up)).length();
            if sep_h < 0.025 * char_diag || sep_h > 0.36 * char_diag {
                continue;
            }
            let dir_a = da_h.normalize();
            let dir_b = db_h.normalize();
            // Both ornaments must lie on the same outward hemisphere of the host (not opposite sides!)
            if dir_a.dot(dir_b) < 0.15 {
                continue;
            }
            let fwd = (da_h + db_h).normalize_or_zero();
            if fwd.length_squared() < 0.25 {
                continue;
            }
            let side = up.cross(fwd).normalize();
            let la = da_h.dot(side);
            let lb = db_h.dot(side);
            if la * lb >= 0.0 {
                continue;
            }
            let lat_sym_err = (la.abs() - lb.abs()).abs() / (la.abs() + lb.abs()).max(1e-6);
            if lat_sym_err > 0.38 {
                continue;
            }
            if sym_frame.has_confident_plane && sym_frame.is_uniquely_bilateral {
                let s_la = (a.centroid - sym_frame.plane_origin).dot(sym_frame.side_axis);
                let s_lb = (b.centroid - sym_frame.plane_origin).dot(sym_frame.side_axis);
                if s_la * s_lb >= 0.0 {
                    continue;
                }
            }
            let mid = 0.5 * (a.centroid + b.centroid);
            let color_bonus = match (a.mean_color, b.mean_color) {
                (Some(ca), Some(cb)) => {
                    let cd = (ca - cb).length();
                    if cd > 0.45 {
                        continue;
                    }
                    0.35 * (1.0 - cd).max(0.0)
                }
                _ => 0.0,
            };
            let has_midline = local.iter().enumerate().any(|(k, c)| {
                if k == i || k == j {
                    return false;
                }
                let dc = c.centroid - host_centroid;
                let dc_h = dc - up * dc.dot(up);
                dc_h.dot(fwd) > 0.10 * host_extent
                    && dc_h.dot(side).abs() < 0.45 * sep_h
                    && (c.centroid - mid).length() < 0.22 * char_diag
            });
            let elev_local = ((mid - host_centroid).dot(up) / host_extent.max(1e-6)).clamp(-0.5, 0.5);
            let score = 1.0
                + 0.40 * (1.0 - lat_sym_err)
                + 0.30 * area_ratio
                + 0.25 * elev_local
                + color_bonus
                + if has_midline { 0.45 } else { 0.0 };
            if best_pair.is_none_or(|(bs, _, _)| score > bs) {
                best_pair = Some((score, fwd, has_midline));
            }
        }
    }

    if let Some((_, fwd, has_midline)) = best_pair {
        HostFacialEvidence {
            has_eye_pair: true,
            has_midline_feature: has_midline,
            face_forward: Some(fwd),
            compact_count,
        }
    } else {
        HostFacialEvidence {
            has_eye_pair: false,
            has_midline_feature: false,
            face_forward: None,
            compact_count,
        }
    }
}

/// Disposition for a direct structural child component attached to `c_head` in Regime A.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeadChildDisposition {
    /// Genuine ear / crown appendage attached to the head.
    Ear,
    /// Unpaired neck collar / scarf / ring or small anterior midline beak/nose -> demote to rigid ornament on host.
    DemoteToOrnament { bind_to_torso: bool },
    /// Wing or arm that sits below the head and actually touches the torso directly -> re-parent onto torso!
    ReparentToTorso,
}

/// Classify a structural child component attached to `c_head` so collars, beaks, and torso-touching wings
/// are never mislabeled as `"ear"`!
#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_head_child(
    kid_centroid: DVec3,
    kid_bmax: DVec3,
    kid_area: f64,
    kid_extent: f64,
    kid_flatness: f64,
    kid_protrusion_m: f64,
    kid_has_children: bool,
    kid_has_bilateral_twin: bool,
    kid_gap_to_torso: f64,
    head_centroid: DVec3,
    head_socket: DVec3,
    torso_centroid: DVec3,
    total_struct_area: f64,
    face_forward: Option<DVec3>,
    sym_frame: &SymmetryFrame,
    up: DVec3,
    char_diag: f64,
) -> HeadChildDisposition {
    let rel_area = kid_area / total_struct_area.max(1e-9);
    let dy_head = (kid_centroid - head_centroid).dot(up);
    let top_above_head = (kid_bmax.dot(up) - head_centroid.dot(up)) > 0.06 * char_diag;
    let below_head = dy_head < -0.015 * char_diag;
    let torso_y = torso_centroid.dot(up);
    let head_y = head_centroid.dot(up);
    let kid_y = kid_centroid.dot(up);
    let between_torso_and_head = head_y > torso_y + 0.05 * char_diag
        && kid_y >= torso_y - 0.04 * char_diag
        && kid_y <= head_y - 0.015 * char_diag;

    // 1. Unpaired neck collar / scarf / ring sitting at the torso-head junction below head centroid
    let near_neck_socket = (kid_centroid - head_socket).length() <= 0.16 * char_diag;
    let is_collar_shape = !kid_has_bilateral_twin
        && !kid_has_children
        && below_head
        && !top_above_head
        && (near_neck_socket || between_torso_and_head)
        && (rel_area < 0.14 || kid_flatness < 0.42);
    if is_collar_shape {
        let d_torso = (kid_centroid - torso_centroid).length();
        let d_head = (kid_centroid - head_centroid).length();
        return HeadChildDisposition::DemoteToOrnament {
            bind_to_torso: d_torso <= d_head * 1.15,
        };
    }

    // 2. Wing / arm below the head that actually touches the torso directly (MST tie broke to head)
    if below_head
        && !top_above_head
        && kid_gap_to_torso <= 0.032 * char_diag
        && (kid_extent >= 0.13 * char_diag || kid_protrusion_m >= 0.08 * char_diag)
    {
        return HeadChildDisposition::ReparentToTorso;
    }

    // 3. Small unpaired anterior midline beak / snout / nose / chin protruding from front of head
    if !kid_has_bilateral_twin
        && !kid_has_children
        && rel_area < 0.065
        && kid_extent < 0.19 * char_diag
        && !top_above_head
    {
        let dh = (kid_centroid - head_centroid) - up * dy_head;
        let on_midline = if sym_frame.has_confident_plane {
            (kid_centroid - sym_frame.plane_origin)
                .dot(sym_frame.side_axis)
                .abs()
                <= 0.065 * char_diag
        } else {
            true
        };
        let points_anterior = face_forward
            .is_some_and(|ff| dh.length() > 0.02 * char_diag && dh.normalize().dot(ff) > 0.40);
        if on_midline && points_anterior && dy_head <= 0.05 * char_diag {
            return HeadChildDisposition::DemoteToOrnament {
                bind_to_torso: false,
            };
        }
    }

    HeadChildDisposition::Ear
}

/// Unified descriptor for a non-core appendage (branch in Regime B or top subtree in Regime A).
#[derive(Debug, Clone)]
pub(crate) struct AppendageCandidate {
    pub(crate) id: usize,
    pub(crate) attach_pos: DVec3,
    pub(crate) centroid: DVec3,
    pub(crate) tip_pos: DVec3,
    /// Actual minimum mesh-vertex projection along `up` across the entire branch/subtree.
    pub(crate) lowest_up: f64,
    /// Actual maximum mesh-vertex projection along `up` across the entire branch/subtree.
    pub(crate) highest_up: f64,
    pub(crate) length: f64,
    pub(crate) median_radius: f64,
    pub(crate) area: f64,
    pub(crate) mean_color: Option<DVec3>,
}

/// Classification result for one `AppendageCandidate`.
#[derive(Debug, Clone)]
pub(crate) struct AppendageAssignment {
    pub(crate) id: usize,
    pub(crate) role_group: String,
    pub(crate) role_confidence: f64,
    pub(crate) topology_role: String,
    pub(crate) uncertainty_reason: Option<String>,
    pub(crate) candidate_roles: Vec<String>,
}

/// Input context shared across Regime A and Regime B for `classify_appendages`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AppendageContext {
    pub(crate) up: DVec3,
    pub(crate) fwd_axis: DVec3,
    pub(crate) side_axis: DVec3,
    pub(crate) body_mid: DVec3,
    pub(crate) root_pos: DVec3,
    pub(crate) head_pos: DVec3,
    pub(crate) has_head_branch: bool,
    pub(crate) is_horizontal_body: bool,
    pub(crate) floor_up: f64,
    pub(crate) char_height: f64,
    pub(crate) char_diag: f64,
    pub(crate) thick_core: f64,
    pub(crate) anterior_axis_confidence: f64,
    pub(crate) has_color_face_cue: bool,
    pub(crate) sym_frame: SymmetryFrame,
}

/// Optimal maximum-cardinality, minimum-cost undirected matching on a small graph (`n <= 14`).
fn optimal_bilateral_matching(n: usize, costs: &[Vec<Option<f64>>]) -> Vec<(usize, usize)> {
    fn dfs(
        first_free: usize,
        used_mask: u32,
        n: usize,
        costs: &[Vec<Option<f64>>],
        cur_pairs: &mut Vec<(usize, usize)>,
        cur_cost: f64,
        best_count: &mut usize,
        best_cost: &mut f64,
        best_pairs: &mut Vec<(usize, usize)>,
    ) {
        let mut i = first_free;
        while i < n && (used_mask & (1u32 << i)) != 0 {
            i += 1;
        }
        if i >= n {
            if cur_pairs.len() > *best_count
                || (cur_pairs.len() == *best_count && cur_cost < *best_cost - 1e-9)
            {
                *best_count = cur_pairs.len();
                *best_cost = cur_cost;
                *best_pairs = cur_pairs.clone();
            }
            return;
        }
        // Upper bound pruning on maximum achievable pair count
        let rem_free = (i..n).filter(|&k| (used_mask & (1u32 << k)) == 0).count();
        if cur_pairs.len() + (rem_free / 2) < *best_count {
            return;
        }
        // Option 1: pair `i` with a compatible `j > i`
        for j in (i + 1)..n {
            if (used_mask & (1u32 << j)) != 0 {
                continue;
            }
            if let Some(c) = costs[i][j] {
                cur_pairs.push((i, j));
                dfs(
                    i + 1,
                    used_mask | (1u32 << i) | (1u32 << j),
                    n,
                    costs,
                    cur_pairs,
                    cur_cost + c,
                    best_count,
                    best_cost,
                    best_pairs,
                );
                cur_pairs.pop();
            }
        }
        // Option 2: leave `i` unmatched
        dfs(
            i + 1,
            used_mask | (1u32 << i),
            n,
            costs,
            cur_pairs,
            cur_cost,
            best_count,
            best_cost,
            best_pairs,
        );
    }

    if n > 14 {
        // Greedy fallback if an extreme mesh somehow produced > 14 appendage branches
        let mut edges: Vec<(f64, usize, usize)> = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                if let Some(c) = costs[i][j] {
                    edges.push((c, i, j));
                }
            }
        }
        edges.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut used = vec![false; n];
        let mut out = Vec::new();
        for (_, i, j) in edges {
            if !used[i] && !used[j] {
                used[i] = true;
                used[j] = true;
                out.push((i, j));
            }
        }
        return out;
    }

    let mut cur_pairs = Vec::new();
    let mut best_count = 0usize;
    let mut best_cost = f64::INFINITY;
    let mut best_pairs = Vec::new();
    dfs(
        0,
        0,
        n,
        costs,
        &mut cur_pairs,
        0.0,
        &mut best_count,
        &mut best_cost,
        &mut best_pairs,
    );
    best_pairs
}

/// Shared topology + ground-contact + optimal bilateral pairing + honest-uncertainty appendage classifier.
pub(crate) fn classify_appendages(
    candidates: &[AppendageCandidate],
    ctx: &AppendageContext,
) -> Vec<AppendageAssignment> {
    let n = candidates.len();
    if n == 0 {
        return Vec::new();
    }

    let frame_origin = if ctx.sym_frame.has_confident_plane {
        ctx.sym_frame.plane_origin
    } else {
        ctx.body_mid
    };
    let mirror_pt = |p: DVec3| -> DVec3 {
        let lat = (p - frame_origin).dot(ctx.side_axis);
        p - ctx.side_axis * (2.0 * lat)
    };

    let mut ground_clear = vec![0.0f64; n];
    let mut is_grounded = vec![false; n];
    let mut lat_tip = vec![0.0f64; n];
    let mut lat_att = vec![0.0f64; n];
    let mut lat_ctr = vec![0.0f64; n];
    let mut points_upward = vec![false; n];

    let mut max_lat = 0.05 * ctx.char_diag;
    for (i, c) in candidates.iter().enumerate() {
        let clr = ((c.lowest_up - ctx.floor_up) / ctx.char_height.max(1e-6)).max(0.0);
        ground_clear[i] = clr;
        is_grounded[i] = clr <= 0.085;
        lat_tip[i] = (c.tip_pos - frame_origin).dot(ctx.side_axis);
        lat_att[i] = (c.attach_pos - frame_origin).dot(ctx.side_axis);
        lat_ctr[i] = (c.centroid - frame_origin).dot(ctx.side_axis);
        max_lat = max_lat
            .max(lat_tip[i].abs())
            .max(lat_ctr[i].abs())
            .max(lat_att[i].abs());

        let delta = c.tip_pos - c.attach_pos;
        let dlen = delta.length().max(1e-6);
        let dir = delta / dlen;
        let up_dot = dir.dot(ctx.up);
        let post_dir = -dir.dot(ctx.fwd_axis);
        let tip_elev = (c.tip_pos.dot(ctx.up) - ctx.floor_up) / ctx.char_height.max(1e-6);
        let top_elev = (c.highest_up - ctx.floor_up) / ctx.char_height.max(1e-6);
        let near_head = (c.tip_pos - ctx.head_pos).length() < 0.50 * ctx.char_diag
            || (c.attach_pos - ctx.head_pos).length() < 0.30 * ctx.char_diag;
        // Guard upward-pointing crown appendages (ears/antennae/horns/crests) WITHOUT swallowing
        // an elevated upward-curling posterior tail that extends predominantly rearward far from head!
        let posterior_curled_tail = !near_head && post_dir > 0.38 && post_dir > up_dot;
        points_upward[i] = !is_grounded[i]
            && !posterior_curled_tail
            && (tip_elev > 0.58 || top_elev > 0.68)
            && ((near_head && up_dot > 0.28) || up_dot > 0.58);
    }

    let mut out: Vec<Option<AppendageAssignment>> = vec![None; n];

    // Step 1: Guard elevated upward crown appendages (ears/antennae/horns/crests) BEFORE ground/limb pairing
    // when a confirmed head branch exists so crown horns NEVER become support legs or break bilateral leg pairing!
    if ctx.has_head_branch {
        let upward_idxs: Vec<usize> = (0..n).filter(|&i| points_upward[i]).collect();
        for &i in &upward_idxs {
            let c = &candidates[i];
            let near_head = (c.tip_pos - ctx.head_pos).length() < 0.50 * ctx.char_diag
                || (c.attach_pos - ctx.head_pos).length() < 0.30 * ctx.char_diag;
            let has_upward_twin = upward_idxs.iter().any(|&j| {
                if j == i {
                    return false;
                }
                let oj = &candidates[j];
                let d_tip = (c.tip_pos - mirror_pt(oj.tip_pos)).length() / ctx.char_diag;
                let lr = c.length.min(oj.length) / c.length.max(oj.length).max(1e-6);
                lat_tip[i] * lat_tip[j] < 0.0 && d_tip < 0.24 && lr > 0.55
            });
            if near_head && has_upward_twin {
                out[i] = Some(AppendageAssignment {
                    id: c.id,
                    role_group: "ear".into(),
                    role_confidence: 0.84,
                    topology_role: "bilateral_ear".into(),
                    uncertainty_reason: None,
                    candidate_roles: Vec::new(),
                });
            } else {
                out[i] = Some(AppendageAssignment {
                    id: c.id,
                    role_group: "attachment".into(),
                    role_confidence: if near_head { 0.78 } else { 0.72 },
                    topology_role: "secondary_leaf".into(),
                    uncertainty_reason: None,
                    candidate_roles: Vec::new(),
                });
            }
        }
    }

    // Step 2: Optimal minimum-cost bilateral mirror matching on all remaining appendage candidates!
    let rem: Vec<usize> = (0..n).filter(|&i| out[i].is_none()).collect();
    let m = rem.len();
    let mut cost_mat: Vec<Vec<Option<f64>>> = vec![vec![None; m]; m];
    for ai in 0..m {
        let i = rem[ai];
        let a = &candidates[i];
        let a_lat_max = lat_tip[i].abs().max(lat_ctr[i].abs()).max(lat_att[i].abs());
        if a_lat_max < (0.032 * ctx.char_diag).max(0.18 * max_lat) {
            continue;
        }
        for bi in (ai + 1)..m {
            let j = rem[bi];
            let b = &candidates[j];
            let b_lat_max = lat_tip[j].abs().max(lat_ctr[j].abs()).max(lat_att[j].abs());
            if b_lat_max < (0.032 * ctx.char_diag).max(0.18 * max_lat) {
                continue;
            }
            // Must straddle opposite sides of the symmetry plane (at attachment, centroid, or tip)
            let opp_side = (lat_tip[i] * lat_tip[j] < 0.0)
                || (lat_ctr[i] * lat_ctr[j] < 0.0)
                || (lat_att[i] * lat_att[j] < 0.0);
            if !opp_side {
                continue;
            }
            // Never pair a floor-planted foot with a high elevated wing/tail
            if is_grounded[i] != is_grounded[j]
                && (ground_clear[i] - ground_clear[j]).abs() > 0.16
            {
                continue;
            }
            let d_att = (a.attach_pos - mirror_pt(b.attach_pos)).length() / ctx.char_diag;
            let d_ctr = (a.centroid - mirror_pt(b.centroid)).length() / ctx.char_diag;
            let d_tip = (a.tip_pos - mirror_pt(b.tip_pos)).length() / ctx.char_diag;
            let pos_err = 0.35 * d_att + 0.35 * d_ctr + 0.30 * d_tip;

            let h_ctr_diff = ((a.centroid - b.centroid).dot(ctx.up)).abs() / ctx.char_diag;
            let h_tip_diff = ((a.tip_pos - b.tip_pos).dot(ctx.up)).abs() / ctx.char_diag;
            let f_att_diff = ((a.attach_pos - b.attach_pos).dot(ctx.fwd_axis)).abs() / ctx.char_diag;
            let f_tip_diff = ((a.tip_pos - b.tip_pos).dot(ctx.fwd_axis)).abs() / ctx.char_diag;

            let len_ratio = a.length.min(b.length) / a.length.max(b.length).max(1e-6);
            let area_ratio = if a.area > 1e-9 && b.area > 1e-9 {
                a.area.min(b.area) / a.area.max(b.area)
            } else {
                1.0
            };

            let pos_lim = if is_grounded[i] && is_grounded[j] && d_att <= 0.15 {
                0.30
            } else {
                0.26
            };
            if d_att > 0.25
                || pos_err > pos_lim
                || h_ctr_diff > 0.19
                || h_tip_diff > 0.24
                || f_att_diff > 0.22
                || f_tip_diff > 0.28
                || len_ratio < 0.50
                || area_ratio < 0.34
            {
                continue;
            }

            let ground_pen = if is_grounded[i] == is_grounded[j] {
                0.0
            } else {
                0.28
            };
            let color_pen = match (a.mean_color, b.mean_color) {
                (Some(ca), Some(cb)) => 0.12 * (ca - cb).length(),
                _ => 0.0,
            };
            let cost = 1.65 * pos_err
                + 0.45 * (1.0 - len_ratio)
                + 0.35 * (1.0 - area_ratio)
                + ground_pen
                + color_pen;
            if cost <= 0.88 {
                cost_mat[ai][bi] = Some(cost);
                cost_mat[bi][ai] = Some(cost);
            }
        }
    }

    let raw_pairs = optimal_bilateral_matching(m, &cost_mat);
    let mut is_matched_local = vec![false; m];
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(raw_pairs.len());
    for (ai, bi) in raw_pairs {
        is_matched_local[ai] = true;
        is_matched_local[bi] = true;
        pairs.push((rem[ai], rem[bi]));
    }
    let unmatched: Vec<usize> = (0..m)
        .filter(|&k| !is_matched_local[k])
        .map(|k| rem[k])
        .collect();

    // Step 3: Branch on `!has_head_branch` (integrated-head swimmer/ray/creature) vs `has_head_branch`!
    if !ctx.has_head_branch {
        let core_r = (0.5 * ctx.thick_core).max(1e-6);
        for &(i, j) in &pairs {
            let a = &candidates[i];
            let b = &candidates[j];
            let delta_a = a.tip_pos - a.attach_pos;
            let delta_b = b.tip_pos - b.attach_pos;
            let horiz_a = (delta_a - ctx.up * delta_a.dot(ctx.up)).length();
            let horiz_b = (delta_b - ctx.up * delta_b.dot(ctx.up)).length();
            let drop_a = (-delta_a.dot(ctx.up)).max(0.0);
            let drop_b = (-delta_b.dot(ctx.up)).max(0.0);
            let tip_elev_a = (a.tip_pos.dot(ctx.up) - ctx.floor_up) / ctx.char_height.max(1e-6);
            let tip_elev_b = (b.tip_pos.dot(ctx.up) - ctx.floor_up) / ctx.char_height.max(1e-6);
            let ungrounded_lat = !is_grounded[i]
                && !is_grounded[j]
                && horiz_a > 1.05 * drop_a
                && horiz_b > 1.05 * drop_b
                && tip_elev_a.min(tip_elev_b) > 0.16;
            for &idx in &[i, j] {
                let c = &candidates[idx];
                if ungrounded_lat {
                    if c.length >= 0.22 * ctx.char_diag || c.median_radius >= 0.24 * core_r {
                        out[idx] = Some(AppendageAssignment {
                            id: c.id,
                            role_group: "fin".into(),
                            role_confidence: 0.54,
                            topology_role: "bilateral_wing_fin".into(),
                            uncertainty_reason: Some(
                                "ungrounded_lateral_pair_ambiguous_wing_or_fin".into(),
                            ),
                            candidate_roles: vec![
                                "wing".into(),
                                "fin".into(),
                                "forelimb".into(),
                                "branch".into(),
                            ],
                        });
                    } else {
                        out[idx] = Some(AppendageAssignment {
                            id: c.id,
                            role_group: "branch".into(),
                            role_confidence: 0.42,
                            topology_role: "secondary_leaf".into(),
                            uncertainty_reason: Some(
                                "slender_ungrounded_pair_ambiguous_feeler_or_limb".into(),
                            ),
                            candidate_roles: vec![
                                "ear".into(),
                                "fin".into(),
                                "forelimb".into(),
                                "branch".into(),
                            ],
                        });
                    }
                } else {
                    out[idx] = Some(AppendageAssignment {
                        id: c.id,
                        role_group: "limb".into(),
                        role_confidence: 0.58,
                        topology_role: "bilateral_limb".into(),
                        uncertainty_reason: Some(
                            "paired_branch_without_confirmed_anterior_axis".into(),
                        ),
                        candidate_roles: vec![
                            "forelimb".into(),
                            "hindlimb".into(),
                            "fin".into(),
                            "branch".into(),
                        ],
                    });
                }
            }
        }
        for &idx in &unmatched {
            let c = &candidates[idx];
            let dir = (c.tip_pos - c.attach_pos).normalize_or_zero();
            let lat_frac = lat_tip[idx].abs() / max_lat;
            if lat_frac < 0.38 {
                let color_opposes_tail = ctx.has_color_face_cue
                    && ctx.anterior_axis_confidence >= 0.70
                    && (-dir.dot(ctx.fwd_axis) > 0.35);
                if color_opposes_tail {
                    out[idx] = Some(AppendageAssignment {
                        id: c.id,
                        role_group: "tail".into(),
                        role_confidence: 0.72,
                        topology_role: "midline_axis".into(),
                        uncertainty_reason: None,
                        candidate_roles: Vec::new(),
                    });
                } else {
                    out[idx] = Some(AppendageAssignment {
                        id: c.id,
                        role_group: "branch".into(),
                        role_confidence: 0.38,
                        topology_role: "midline_axis".into(),
                        uncertainty_reason: Some(
                            "slender_midline_branch_without_anterior_confirmation".into(),
                        ),
                        candidate_roles: vec!["tail".into(), "head".into(), "branch".into()],
                    });
                }
            } else {
                out[idx] = Some(AppendageAssignment {
                    id: c.id,
                    role_group: "branch".into(),
                    role_confidence: 0.40,
                    topology_role: "secondary_leaf".into(),
                    uncertainty_reason: Some(
                        "unpaired_branch_without_confirmed_anterior_axis".into(),
                    ),
                    candidate_roles: vec!["tail".into(), "head".into(), "branch".into()],
                });
            }
        }
    } else {
        // `has_head_branch == true`:
        // 3a. Extract at most ONE posterior unpaired tail from `unmatched` (supports both single- and
        // multi-segment tails, fluffy tails grazing near the floor, and slightly curved rear tails!)
        let mut chosen_tail: Option<usize> = None;
        if !unmatched.is_empty() && (pairs.len() >= 1 || unmatched.len() >= 1) {
            let single_unmatched_after_pairs = unmatched.len() == 1 && !pairs.is_empty();
            let mut best_tail: Option<(usize, f64)> = None;
            for &idx in &unmatched {
                let c = &candidates[idx];
                let delta_tip = c.tip_pos - c.attach_pos;
                let dir_tip = delta_tip.normalize_or_zero();
                let dir_ctr = (c.centroid - c.attach_pos).normalize_or_zero();

                let post_dir = -dir_tip.dot(ctx.fwd_axis);
                let post_ctr_dir = -dir_ctr.dot(ctx.fwd_axis);
                let post_att = -(c.attach_pos - ctx.body_mid).dot(ctx.fwd_axis);
                let post_tip = -(c.tip_pos - ctx.body_mid).dot(ctx.fwd_axis);

                let att_lat_frac = lat_att[idx].abs() / max_lat;
                let tip_lat_frac = lat_tip[idx].abs() / max_lat;

                let vert_drop = (-delta_tip.dot(ctx.up)).max(0.0);
                let horiz_span = (delta_tip - ctx.up * delta_tip.dot(ctx.up)).length();
                let steep_downward_leg = is_grounded[idx]
                    && dir_tip.dot(ctx.up) < -0.52
                    && horiz_span < 0.90 * vert_drop;
                if steep_downward_leg {
                    continue;
                }

                // Posterior evidence (strong rearward direction OR posterior attachment + posterior tip)
                let is_posterior = if ctx.is_horizontal_body {
                    post_dir > 0.22
                        || post_ctr_dir > 0.22
                        || (post_tip > 0.08 * ctx.char_diag && post_att > 0.02 * ctx.char_diag)
                } else {
                    post_dir > 0.30
                        || post_ctr_dir > 0.30
                        || (post_tip > 0.06 * ctx.char_diag
                            && post_att > -0.04 * ctx.char_diag
                            && dir_tip.dot(ctx.up).abs() < 0.72)
                };
                if !is_posterior {
                    continue;
                }

                // When grounded (e.g. fluffy tail touching near ground), require clear rearward trail
                if is_grounded[idx] && post_dir < 0.32 && post_ctr_dir < 0.32 {
                    continue;
                }

                // Lateral midline check: allow slightly curved posterior tail when 1 unpaired remains after bilateral legs
                let lat_ok = if single_unmatched_after_pairs && !is_grounded[idx] {
                    att_lat_frac < 0.62 && tip_lat_frac < 0.95
                } else if single_unmatched_after_pairs {
                    att_lat_frac < 0.42 && tip_lat_frac < 0.85
                } else {
                    att_lat_frac < 0.42 && tip_lat_frac < 0.50
                };
                if !lat_ok {
                    continue;
                }

                let score = 0.45 * post_dir.max(post_ctr_dir).max(0.0)
                    + 0.25 * (post_tip / ctx.char_diag).clamp(0.0, 1.0)
                    + 0.20 * (1.0 - att_lat_frac.min(1.0))
                    + if !is_grounded[idx] { 0.15 } else { 0.0 };
                if best_tail.is_none_or(|(_, bs)| score > bs) {
                    best_tail = Some((idx, score));
                }
            }
            if let Some((tidx, _)) = best_tail {
                chosen_tail = Some(tidx);
                out[tidx] = Some(AppendageAssignment {
                    id: candidates[tidx].id,
                    role_group: "tail".into(),
                    role_confidence: 0.86,
                    topology_role: "midline_axis".into(),
                    uncertainty_reason: None,
                    candidate_roles: Vec::new(),
                });
            }
        }

        // 3b. Mark ONLY genuinely unexplained remaining unmatched branches as uncertain `"branch"`
        // WITHOUT nuking confident bilaterally paired grounded limbs!
        for &idx in &unmatched {
            if chosen_tail == Some(idx) {
                continue;
            }
            out[idx] = Some(AppendageAssignment {
                id: candidates[idx].id,
                role_group: "branch".into(),
                role_confidence: 0.42,
                topology_role: "secondary_leaf".into(),
                uncertainty_reason: Some("unresolved_bilateral_pairing".into()),
                candidate_roles: vec![
                    "forelimb".into(),
                    "hindlimb".into(),
                    "tail".into(),
                    "fin".into(),
                    "wing".into(),
                    "branch".into(),
                ],
            });
        }

        // 3c. Assign bilateral pairs cleanly into `"forelimb"` vs `"hindlimb"` while keeping every
        // mirror pair together in the SAME anatomical role!
        if pairs.len() >= 2 {
            let mut pair_info: Vec<(usize, usize, bool, f64, f64, f64)> =
                Vec::with_capacity(pairs.len());
            // (i, j, pair_grounded, pair_att_up, pair_tip_up, pair_fwd)
            for &(i, j) in &pairs {
                let a = &candidates[i];
                let b = &candidates[j];
                let p_grounded = (is_grounded[i] && is_grounded[j])
                    || (ground_clear[i].min(ground_clear[j]) <= 0.085
                        && ground_clear[i].max(ground_clear[j]) <= 0.14);
                let p_att_up = 0.5 * ((a.attach_pos + b.attach_pos).dot(ctx.up));
                let p_tip_up = 0.5 * ((a.tip_pos + b.tip_pos).dot(ctx.up));
                let p_fwd = 0.5
                    * (0.55 * ((a.tip_pos - ctx.body_mid).dot(ctx.fwd_axis)
                        + (b.tip_pos - ctx.body_mid).dot(ctx.fwd_axis))
                        + 0.45
                            * ((a.attach_pos - ctx.body_mid).dot(ctx.fwd_axis)
                                + (b.attach_pos - ctx.body_mid).dot(ctx.fwd_axis)));
                pair_info.push((i, j, p_grounded, p_att_up, p_tip_up, p_fwd));
            }

            let any_grounded = pair_info.iter().any(|p| p.2);
            let any_ungrounded = pair_info.iter().any(|p| !p.2);
            let min_tip_up = pair_info
                .iter()
                .map(|p| p.4)
                .fold(f64::INFINITY, f64::min);
            let max_tip_up = pair_info
                .iter()
                .map(|p| p.4)
                .fold(f64::NEG_INFINITY, f64::max);
            let strong_ground_vs_elevated = any_grounded
                && pair_info
                    .iter()
                    .any(|p| !p.2 && ground_clear[p.0].min(ground_clear[p.1]) > 0.18)
                && (max_tip_up - min_tip_up) > 0.20 * ctx.char_height;
            let vertically_split_pairs = strong_ground_vs_elevated
                || (!ctx.is_horizontal_body && any_grounded && any_ungrounded)
                || (!ctx.is_horizontal_body && (max_tip_up - min_tip_up) > 0.22 * ctx.char_height);

            if vertically_split_pairs && any_grounded && any_ungrounded {
                // Upright bipeds (including birds/owls with wings + grounded feet):
                // grounded lower support pair(s) -> "hindlimb"; upper ungrounded pair(s) -> "forelimb"!
                for &(i, j, p_grounded, _, _, _) in &pair_info {
                    let grp = if p_grounded { "hindlimb" } else { "forelimb" };
                    for &idx in &[i, j] {
                        out[idx] = Some(AppendageAssignment {
                            id: candidates[idx].id,
                            role_group: grp.into(),
                            role_confidence: 0.88,
                            topology_role: "bilateral_limb".into(),
                            uncertainty_reason: None,
                            candidate_roles: Vec::new(),
                        });
                    }
                }
            } else if vertically_split_pairs {
                // Vertically separated pairs (e.g. arms above legs even if lifted off ground)
                pair_info.sort_by(|a, b| b.3.total_cmp(&a.3));
                let split = pair_info.len() / 2;
                for (pi, &(i, j, _, _, _, _)) in pair_info.iter().enumerate() {
                    let grp = if pi < split { "forelimb" } else { "hindlimb" };
                    for &idx in &[i, j] {
                        out[idx] = Some(AppendageAssignment {
                            id: candidates[idx].id,
                            role_group: grp.into(),
                            role_confidence: 0.88,
                            topology_role: "bilateral_limb".into(),
                            uncertainty_reason: None,
                            candidate_roles: Vec::new(),
                        });
                    }
                }
            } else {
                // All pairs share the ground plane (quadruped, hexapod, crawler): rank anterior-to-posterior!
                pair_info.sort_by(|a, b| b.5.total_cmp(&a.5));
                let p_cnt = pair_info.len();
                for (pi, &(i, j, _, _, _, p_fwd)) in pair_info.iter().enumerate() {
                    let grp = if p_cnt % 2 == 0 {
                        if pi < p_cnt / 2 {
                            "forelimb"
                        } else {
                            "hindlimb"
                        }
                    } else if pi == 0 {
                        "forelimb"
                    } else if pi == p_cnt - 1 {
                        "hindlimb"
                    } else if p_fwd >= 0.0 {
                        "forelimb"
                    } else {
                        "hindlimb"
                    };
                    for &idx in &[i, j] {
                        out[idx] = Some(AppendageAssignment {
                            id: candidates[idx].id,
                            role_group: grp.into(),
                            role_confidence: 0.88,
                            topology_role: "bilateral_limb".into(),
                            uncertainty_reason: None,
                            candidate_roles: Vec::new(),
                        });
                    }
                }
            }
        } else if pairs.len() == 1 {
            let (i, j) = pairs[0];
            let p_grounded = is_grounded[i] || is_grounded[j];
            let avg_tip_up = 0.5
                * (((candidates[i].tip_pos - ctx.root_pos).dot(ctx.up))
                    + ((candidates[j].tip_pos - ctx.root_pos).dot(ctx.up)));
            let grp = if p_grounded || avg_tip_up < 0.0 {
                "hindlimb"
            } else {
                "forelimb"
            };
            for &idx in &[i, j] {
                out[idx] = Some(AppendageAssignment {
                    id: candidates[idx].id,
                    role_group: grp.into(),
                    role_confidence: 0.84,
                    topology_role: "bilateral_limb".into(),
                    uncertainty_reason: None,
                    candidate_roles: Vec::new(),
                });
            }
        }
    }

    out.into_iter()
        .enumerate()
        .map(|(i, a)| {
            a.unwrap_or_else(|| AppendageAssignment {
                id: candidates[i].id,
                role_group: "branch".into(),
                role_confidence: 0.42,
                topology_role: "secondary_leaf".into(),
                uncertainty_reason: Some("unresolved_bilateral_pairing".into()),
                candidate_roles: vec![
                    "forelimb".into(),
                    "hindlimb".into(),
                    "tail".into(),
                    "branch".into(),
                ],
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilateral_frame_recovers_exact_rotated_quadruped_plane() {
        let mut pts = Vec::new();
        let mut areas = Vec::new();
        let turn = glam::DQuat::from_rotation_y(0.83);
        // Asymmetric front-vs-back bilateral body: wide front shoulders, narrow rear hips, long rear tail
        let raw = [
            DVec3::new(-0.22, 0.0, 0.35),
            DVec3::new(0.22, 0.0, 0.35),
            DVec3::new(-0.18, 0.40, 0.35),
            DVec3::new(0.18, 0.40, 0.35),
            DVec3::new(-0.14, 0.0, -0.35),
            DVec3::new(0.14, 0.0, -0.35),
            DVec3::new(-0.12, 0.38, -0.35),
            DVec3::new(0.12, 0.38, -0.35),
            DVec3::new(0.0, 0.65, 0.52),
            DVec3::new(0.0, 0.55, -0.68),
            DVec3::new(-0.10, 0.72, 0.48),
            DVec3::new(0.10, 0.72, 0.48),
        ];
        for p in raw {
            pts.push(turn * p);
            areas.push(0.02);
        }
        let idxs: Vec<usize> = (0..pts.len()).collect();
        let mut frame = estimate_bilateral_frame(&idxs, &pts, &areas, DVec3::Y, 1.5, DVec3::ZERO);
        assert!(frame.has_confident_plane);
        assert!(frame.is_uniquely_bilateral);
        frame.orient_with_hint(DVec3::Y, Some(turn * DVec3::Z));
        let expected_fwd = (turn * DVec3::Z).normalize();
        assert!(frame.fwd_axis.dot(expected_fwd) > 0.98);
    }

    #[test]
    fn flush_surface_shell_separates_belly_patch_from_wing() {
        // Large curved flush belly patch (11% area, tightly hugging host)
        assert!(is_flush_surface_shell(
            0.11, 0.36, 0.002, 0.018, 0.028, 0.94, 0.42, 0.24, 1.2
        ));
        // Protruding wing (10% area, sticks outward far from torso)
        assert!(!is_flush_surface_shell(
            0.10, 0.34, 0.002, 0.16, 0.26, 0.25, 0.40, 0.28, 1.2
        ));
    }

    #[test]
    fn classify_appendages_keeps_four_grounded_legs_when_tail_and_horn_are_unpaired() {
        let sym = SymmetryFrame {
            plane_origin: DVec3::new(0.0, 0.5, 0.0),
            side_axis: DVec3::X,
            fwd_axis: DVec3::Z,
            orth_err_norm: 0.085,
            symmetry_score: 0.84,
            has_confident_plane: true,
            is_uniquely_bilateral: true,
        };
        let ctx = AppendageContext {
            up: DVec3::Y,
            fwd_axis: DVec3::Z,
            side_axis: DVec3::X,
            body_mid: DVec3::new(0.0, 0.5, 0.0),
            root_pos: DVec3::new(0.0, 0.5, 0.0),
            head_pos: DVec3::new(0.0, 0.68, 0.42),
            has_head_branch: true,
            is_horizontal_body: true,
            floor_up: 0.0,
            char_height: 0.95,
            char_diag: 1.4,
            thick_core: 0.32,
            anterior_axis_confidence: 0.92,
            has_color_face_cue: true,
            sym_frame: sym,
        };
        let cands = vec![
            // 4 grounded legs
            AppendageCandidate {
                id: 0,
                attach_pos: DVec3::new(-0.18, 0.40, 0.24),
                centroid: DVec3::new(-0.19, 0.20, 0.25),
                tip_pos: DVec3::new(-0.19, 0.02, 0.25),
                lowest_up: 0.0,
                highest_up: 0.42,
                length: 0.40,
                median_radius: 0.06,
                area: 0.08,
                mean_color: Some(DVec3::new(0.2, 0.4, 0.8)),
            },
            AppendageCandidate {
                id: 1,
                attach_pos: DVec3::new(0.18, 0.40, 0.24),
                centroid: DVec3::new(0.19, 0.20, 0.25),
                tip_pos: DVec3::new(0.19, 0.02, 0.25),
                lowest_up: 0.0,
                highest_up: 0.42,
                length: 0.40,
                median_radius: 0.06,
                area: 0.08,
                mean_color: Some(DVec3::new(0.2, 0.4, 0.8)),
            },
            AppendageCandidate {
                id: 2,
                attach_pos: DVec3::new(-0.17, 0.40, -0.22),
                centroid: DVec3::new(-0.18, 0.20, -0.23),
                tip_pos: DVec3::new(-0.18, 0.02, -0.23),
                lowest_up: 0.0,
                highest_up: 0.42,
                length: 0.40,
                median_radius: 0.06,
                area: 0.08,
                mean_color: Some(DVec3::new(0.2, 0.4, 0.8)),
            },
            AppendageCandidate {
                id: 3,
                attach_pos: DVec3::new(0.17, 0.40, -0.22),
                centroid: DVec3::new(0.18, 0.20, -0.23),
                tip_pos: DVec3::new(0.18, 0.02, -0.23),
                lowest_up: 0.0,
                highest_up: 0.42,
                length: 0.40,
                median_radius: 0.06,
                area: 0.08,
                mean_color: Some(DVec3::new(0.2, 0.4, 0.8)),
            },
            // Slightly off-center elevated rear tail
            AppendageCandidate {
                id: 4,
                attach_pos: DVec3::new(0.03, 0.54, -0.32),
                centroid: DVec3::new(0.08, 0.62, -0.50),
                tip_pos: DVec3::new(0.12, 0.68, -0.62),
                lowest_up: 0.48,
                highest_up: 0.72,
                length: 0.34,
                median_radius: 0.04,
                area: 0.05,
                mean_color: Some(DVec3::new(0.2, 0.4, 0.8)),
            },
            // Single dorsal crown horn near head
            AppendageCandidate {
                id: 5,
                attach_pos: DVec3::new(0.0, 0.78, 0.36),
                centroid: DVec3::new(0.0, 0.86, 0.34),
                tip_pos: DVec3::new(0.0, 0.94, 0.32),
                lowest_up: 0.75,
                highest_up: 0.95,
                length: 0.17,
                median_radius: 0.03,
                area: 0.02,
                mean_color: Some(DVec3::new(0.85, 0.15, 0.15)),
            },
        ];
        let res = classify_appendages(&cands, &ctx);
        assert_eq!(res[0].role_group, "forelimb");
        assert_eq!(res[1].role_group, "forelimb");
        assert_eq!(res[2].role_group, "hindlimb");
        assert_eq!(res[3].role_group, "hindlimb");
        assert_eq!(res[4].role_group, "tail");
        assert_eq!(res[5].role_group, "attachment");
        assert!(res.iter().all(|a| a.uncertainty_reason.is_none()));
    }

    #[test]
    fn classify_appendages_preserves_uncertainty_on_unpaired_asymmetric_third_leg() {
        let sym = SymmetryFrame {
            plane_origin: DVec3::new(0.0, 0.5, 0.0),
            side_axis: DVec3::X,
            fwd_axis: DVec3::Z,
            orth_err_norm: 0.08,
            symmetry_score: 0.68,
            has_confident_plane: true,
            is_uniquely_bilateral: true,
        };
        let ctx = AppendageContext {
            up: DVec3::Y,
            fwd_axis: DVec3::Z,
            side_axis: DVec3::X,
            body_mid: DVec3::new(0.0, 0.5, 0.0),
            root_pos: DVec3::new(0.0, 0.5, 0.0),
            head_pos: DVec3::new(0.0, 0.85, 0.05),
            has_head_branch: true,
            is_horizontal_body: false,
            floor_up: 0.0,
            char_height: 1.0,
            char_diag: 1.2,
            thick_core: 0.28,
            anterior_axis_confidence: 0.85,
            has_color_face_cue: false,
            sym_frame: sym,
        };
        let cands = vec![
            // Two symmetric grounded legs
            AppendageCandidate {
                id: 0,
                attach_pos: DVec3::new(-0.14, 0.35, 0.0),
                centroid: DVec3::new(-0.15, 0.17, 0.0),
                tip_pos: DVec3::new(-0.15, 0.01, 0.0),
                lowest_up: 0.0,
                highest_up: 0.38,
                length: 0.35,
                median_radius: 0.05,
                area: 0.07,
                mean_color: None,
            },
            AppendageCandidate {
                id: 1,
                attach_pos: DVec3::new(0.14, 0.35, 0.0),
                centroid: DVec3::new(0.15, 0.17, 0.0),
                tip_pos: DVec3::new(0.15, 0.01, 0.0),
                lowest_up: 0.0,
                highest_up: 0.38,
                length: 0.35,
                median_radius: 0.05,
                area: 0.07,
                mean_color: None,
            },
            // Unpaired 3rd steep grounded leg pointing straight down on the right side
            AppendageCandidate {
                id: 2,
                attach_pos: DVec3::new(0.26, 0.42, 0.16),
                centroid: DVec3::new(0.27, 0.21, 0.16),
                tip_pos: DVec3::new(0.27, 0.01, 0.16),
                lowest_up: 0.0,
                highest_up: 0.44,
                length: 0.41,
                median_radius: 0.05,
                area: 0.07,
                mean_color: None,
            },
        ];
        let res = classify_appendages(&cands, &ctx);
        assert_eq!(res[0].role_group, "hindlimb");
        assert_eq!(res[1].role_group, "hindlimb");
        assert_eq!(res[2].role_group, "branch");
        assert!(res[2].role_confidence < 0.65);
        assert!(res[2].uncertainty_reason.is_some());
    }
}
