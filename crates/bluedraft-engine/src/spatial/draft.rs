//! Emit the same native layout for reviewed strokes and posed observations.
//! Bounds are in the evidence frame. Only the solver converts Y-up to Sculta.
use super::{load_evidence, lock, Action, Interpretation, MarkKind, Observations, Source};
use crate::{digest::sha256_hex, schema::BlueprintSpec, solve::solve_blueprint};
use anyhow::{bail, ensure, Context, Result};
use bluedraft_spatial::marks::{self, Profile};
use glam::DVec2 as P;
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    fmt::Write as _,
    fs,
    path::Path,
};

pub(super) struct Projection {
    pub origin: P,
    pub span: f64,
    pub profile: Profile,
}
impl Projection {
    pub fn new(r: &Interpretation) -> Result<Self> {
        let size = r.image_size.context("expected a still")?;
        let profile = marks::fit(&r.marks, size)?;
        let mut lo = P::splat(f64::INFINITY);
        let mut hi = P::splat(f64::NEG_INFINITY);
        for m in &r.marks {
            if matches!(m.kind, MarkKind::KeepOpen | MarkKind::Unknown) {
                continue;
            }
            for p in m.points() {
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        ensure!(
            !profile.runs.is_empty() || !profile.panels.is_empty(),
            "mark visible edges, plates or repeating fields before emission"
        );
        let span = hi.x - lo.x;
        ensure!(
            span > 0.001 || r.width_mm.is_none(),
            "cannot anchor width to a single vertical line"
        );
        Ok(Self {
            origin: P::new((lo.x + hi.x) * 0.5, hi.y),
            span: if span > 0.001 { span } else { hi.y - lo.y },
            profile,
        })
    }
    pub fn xy(&self, p: P) -> P {
        (p - self.origin) * P::new(1., -1.)
    }
}

#[derive(Default)]
pub(super) struct Draft {
    pub(super) tracks: String,
    pub(super) vars: String,
    pub(super) palette: String,
    pub(super) solids: String,
    pub(super) links: Vec<Value>,
    cuts: usize,
}
fn still(r: &Interpretation, sample: bool) -> Result<Draft> {
    let q = Projection::new(r)?;
    let mut d = Draft::default();
    let w = r.width_mm.unwrap_or(1000.) * 0.001;
    writeln!(d.vars,"# Reference span in m. Without a width anchor the scale is relative.\nspan={w:.10}\npixel=\"span/{:.9}\"",q.span)?;
    if q.profile.runs.iter().any(|s| s.weave == 0) {
        d.vars.push_str("edge_factor=1.0\n");
    }
    if q.profile.runs.iter().any(|s| s.weave != 0) {
        d.vars.push_str("strand_factor=1.0\n");
    }
    if !q.profile.panels.is_empty() {
        d.vars.push_str("skin_factor=1.0\nface_offset=0.23\n");
    }
    d.palette = r#"edge="steel:bfc9d3", strand="steel:86939e", face="b5483b""#.into();
    d.cuts = q.profile.split_count;
    // A run separated by an explicit cut is an independent fragment. Compute
    // contact groups in the projection rather than welding either side of it.
    let runs = &q.profile.runs;
    ensure!(
        runs.len() + q.profile.panels.len() <= 512,
        "draft exceeds 512 solids. Increase spacing or split the subject"
    );
    let groups = contact_groups(runs);
    for (i, s) in runs.iter().enumerate() {
        let a = q.xy(s.a);
        let b = q.xy(s.b);
        let (material, factor) = if s.weave == 0 {
            ("edge", "edge_factor")
        } else {
            ("strand", "strand_factor")
        };
        let radius = format!("pixel*{:.7}*{factor}", s.radius);
        let depth = if s.weave == 0 {
            String::new()
        } else {
            format!(" z={}*{radius}", s.weave as f64 * 0.92)
        };
        writeln!(d.solids,":fragment{}\nrun{i} {material} bar {radius},pixel*({:.7}),pixel*({:.7}),pixel*({:.7}),pixel*({:.7}){depth}",groups[i],a.x,a.y,b.x,b.y)?;
        d.links.push(json!({"solid":format!("run{i}"),"mark":s.layer,"inferred_pattern":s.weave!=0,"from_px":s.a.to_array(),"to_px":s.b.to_array()}));
    }
    for (i, p) in q.profile.panels.iter().enumerate() {
        let c = q.xy(p.center);
        let [x, y] = c.to_array();
        let [w, h] = p.size.to_array();
        let thickness = p.depth;
        let tilt = p.angle;
        writeln!(d.solids,":surface{i}\nface{i} face panel pixel*{w:.7},pixel*{h:.7},pixel*{thickness:.7}*skin_factor x=pixel*({x:.7}) y=pixel*({y:.7}) z=pixel*({:.7}*skin_factor+face_offset) r=pixel*{:.7} turn={tilt:.7}",thickness*0.5,w.min(h)*0.032)?;
        if sample {
            d.solids.pop();
            writeln!(
                d.solids,
                " decal=capture{i},pixel*{:.7},pixel*{:.7}",
                0.953 * w,
                0.953 * h
            )?;
        }
        d.links
            .push(json!({"solid":format!("face{i}"),"mark":p.layer}));
    }
    Ok(d)
}

// Group projected strokes only when they could physically touch. The build's
// normal 3D connectivity check remains authoritative. No hinges are inferred.
fn contact_groups(runs: &[marks::Run]) -> Vec<usize> {
    let mut sets = crate::mesh::UnionFind::new(runs.len());
    for (i, a) in runs.iter().enumerate() {
        for (j, b) in runs[..i].iter().enumerate() {
            let dz = (a.weave as f64 * a.radius - b.weave as f64 * b.radius) * 0.92;
            let r = (a.radius + b.radius) * 0.97;
            if super::audit::distance(a.a, a.b, b.a, b.b).powi(2) + dz * dz < r * r {
                sets.union(i, j);
            }
        }
    }
    (0..runs.len()).map(|i| sets.find(i)).collect()
}

fn srgb_to_linear(c: u8) -> f64 {
    let v = c as f64 / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f64) -> u8 {
    let clamped = v.clamp(0.0, 1.0);
    let s = if clamped <= 0.0031308 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Keep sampled sRGB albedo strictly inside physically plausible PBR
/// MattePolymer linear luminance `[0.038, 0.88]` while preserving hue.
fn clamp_albedo(rgb: [u8; 3]) -> [u8; 3] {
    let mut lin = [
        srgb_to_linear(rgb[0]),
        srgb_to_linear(rgb[1]),
        srgb_to_linear(rgb[2]),
    ];
    let luma = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
    if luma < 0.038 {
        if luma > 1e-6 {
            let scale = 0.038 / luma;
            for c in &mut lin {
                *c = (*c * scale).min(0.88);
            }
        } else {
            lin = [0.038, 0.038, 0.038];
        }
    } else if luma > 0.88 {
        let scale = 0.88 / luma;
        for c in &mut lin {
            *c *= scale;
        }
    }
    [
        linear_to_srgb(lin[0]),
        linear_to_srgb(lin[1]),
        linear_to_srgb(lin[2]),
    ]
}

fn quantize_color(
    rgb: [u8; 3],
    colors: &mut Vec<(String, [u8; 3])>,
    max_colors: usize,
) -> String {
    let c = clamp_albedo(rgb);
    let mut best: Option<(usize, f64)> = None;
    for (idx, (_, existing)) in colors.iter().enumerate() {
        let dr = c[0] as f64 - existing[0] as f64;
        let dg = c[1] as f64 - existing[1] as f64;
        let db = c[2] as f64 - existing[2] as f64;
        let dist = (dr * dr + dg * dg + db * db).sqrt();
        if best.is_none_or(|(_, d)| dist < d) {
            best = Some((idx, dist));
        }
    }
    if let Some((idx, dist)) = best {
        if dist <= 28.0 || colors.len() >= max_colors {
            return colors[idx].0.clone();
        }
    }
    let key = format!("c{}", colors.len());
    colors.push((key.clone(), c));
    key
}

fn aabb_overlaps_patch(
    center: glam::DVec3,
    half: glam::DVec3,
    patch: &bluedraft_spatial::analyze::Patch,
    skin: f64,
) -> bool {
    use glam::DVec3 as V;
    let pc = V::from(patch.center_m);
    let u = V::from(patch.u).normalize_or_zero();
    let v = V::from(patch.v).normalize_or_zero();
    let n = u.cross(v).normalize_or_zero();
    if n.length_squared() < 0.5 {
        return false;
    }
    let d = center - pc;
    let margin = skin + 0.025;
    let proj_ext = |axis: V| half.x * axis.x.abs() + half.y * axis.y.abs() + half.z * axis.z.abs();
    d.dot(u).abs() <= patch.size_m[0] * 0.5 + proj_ext(u) + 0.03
        && d.dot(v).abs() <= patch.size_m[1] * 0.5 + proj_ext(v) + 0.03
        && d.dot(n).abs() <= proj_ext(n) + margin
}

fn survey(obs: &Observations, openable_doors: bool) -> Result<Draft> {
    let s = obs
        .depth
        .as_ref()
        .context("supply registered depth and camera poses")?;
    ensure!(
        s.supported() && s.patches.len() <= 512,
        "need supported bounded patches within the layout limit"
    );
    let mut d = Draft::default();
    let mut captured_colors: Vec<(String, [u8; 3])> = Vec::new();
    let mut used_proxy_fallback = false;
    let mut used_door_material = false;
    // Base materials occupy 3 slots (+ optional proxy/door slots), leaving 10 dynamic
    // capture albedo slots inside the 16-material layout budget.
    let max_capture_colors = 10usize;
    let skin_m = 0.012f64;
    // Only skin depth is inferred. Never close the perimeter of a capture or
    // convert unsupported regions into walls. Leave a sub-mm expansion joint.
    d.vars.push_str("# Inferred display thickness in metres. Sensor returns only constrain surfaces.\nskin=0.012\n");
    use glam::DVec3 as V;

    // Pre-pass: miter near-orthogonal vertical wall corners separated by small scan corner gaps
    // (<= 15 cm), strictly refusing any extension that overlaps a verified opening or unknown patch.
    let mut patch_centers: Vec<V> = s.patches.iter().map(|p| V::from(p.center_m)).collect();
    let mut patch_sizes: Vec<[f64; 2]> = s.patches.iter().map(|p| p.size_m).collect();
    let patch_axes: Vec<[V; 2]> = s
        .patches
        .iter()
        .map(|p| [V::from(p.u).normalize(), V::from(p.v).normalize()])
        .collect();
    let is_horiz: Vec<bool> = s.patches.iter().map(|p| p.v[2].abs() > 0.99).collect();
    let mut mitered_corners = 0usize;
    let mut lapped_into_lower = vec![false; s.patches.len()];

    for i in 0..s.patches.len() {
        if is_horiz[i] {
            continue;
        }
        let ui = patch_axes[i][0];
        let vi = patch_axes[i][1];
        let y_lo_i = patch_centers[i].y - patch_sizes[i][1] * 0.5;
        let y_hi_i = patch_centers[i].y + patch_sizes[i][1] * 0.5;
        let mut ext = [0.0f64; 2]; // [neg_u_ext, pos_u_ext]
        for (side_idx, dir) in [(-1.0f64), 1.0f64].into_iter().enumerate() {
            let end_pt = patch_centers[i] + ui * (dir * patch_sizes[i][0] * 0.5);
            let mut best_ext: Option<(f64, bool)> = None;
            let mut already_meets = false;
            for j in 0..s.patches.len() {
                if i == j || is_horiz[j] {
                    continue;
                }
                let uj = patch_axes[j][0];
                // Near-orthogonal vertical walls only (60°..120° junction)
                if ui.dot(uj).abs() > 0.50 {
                    continue;
                }
                let y_lo_j = patch_centers[j].y - patch_sizes[j][1] * 0.5;
                let y_hi_j = patch_centers[j].y + patch_sizes[j][1] * 0.5;
                let y_ov = (y_hi_i.min(y_hi_j) - y_lo_i.max(y_lo_j)).max(0.0);
                if y_ov < patch_sizes[i][1].min(patch_sizes[j][1]) * 0.40 {
                    continue;
                }
                let nj = uj.cross(patch_axes[j][1]).normalize_or_zero();
                let denom = (ui * dir).dot(nj);
                if denom.abs() < 0.35 {
                    continue;
                }
                // Distance from wall i's endpoint along `dir * ui` to wall j's plane
                let dist_to_plane = (patch_centers[j] - end_pt).dot(nj) / denom;
                if !(-0.025..=0.15).contains(&dist_to_plane) {
                    continue;
                }
                let hit_pt = end_pt + ui * (dir * dist_to_plane);
                // Must land near wall j's horizontal span (within 15 cm of its ends)
                let along_j = (hit_pt - patch_centers[j]).dot(uj).abs();
                if along_j > patch_sizes[j][0] * 0.5 + 0.15 {
                    continue;
                }
                // If this wall endpoint already meets an orthogonal wall strictly within its span,
                // never punch outward through it toward a parallel outer skin behind it.
                if (-0.025..=0.002).contains(&dist_to_plane)
                    && along_j <= patch_sizes[j][0] * 0.5 + 0.025
                {
                    already_meets = true;
                }
                // Seat wall i (`i > j`) ~1.7 mm inside wall j's inner skin (still > 10 mm shy
                // of wall j's outer face), and stop wall i (`i < j`) 0.8 mm shy of wall j's
                // outer face (> verify_geo plane_tol 0.5 mm). Coupled with a 0.8 mm vertical
                // cap inset on the lapped wall, every face pair stays strictly non-coplanar
                // while sealing single-skin corners with zero daylight pinholes.
                let target_ext = if i > j {
                    dist_to_plane - skin_m * 0.5 + 0.0020
                } else if dist_to_plane > 0.001 {
                    (dist_to_plane + skin_m * 0.5 - 0.0005).max(0.0)
                } else {
                    continue;
                };
                if target_ext.abs() <= 0.0008 {
                    continue;
                }
                // Never snap outward across an observed doorway/opening or unknown region!
                if target_ext > 0.0 {
                    let seg_center = end_pt + ui * (dir * target_ext * 0.5);
                    let seg_half = (ui * (target_ext * 0.5 + 0.02)).abs()
                        + (vi * (patch_sizes[i][1] * 0.50 + 0.02)).abs()
                        + V::splat(skin_m * 2.0);
                    let hits_forbidden = s
                        .openings
                        .iter()
                        .chain(s.unknown.iter())
                        .any(|p| aabb_overlaps_patch(seg_center, seg_half, p, skin_m));
                    if hits_forbidden {
                        continue;
                    }
                }
                if best_ext.is_none_or(|(b, _)| target_ext < b) {
                    best_ext = Some((target_ext, i > j));
                }
            }
            if let Some((delta, from_lower)) = best_ext {
                if !already_meets || delta < 0.0 {
                    ext[side_idx] = delta;
                    if from_lower {
                        lapped_into_lower[i] = true;
                    }
                    mitered_corners += 1;
                }
            }
        }
        if (ext[0] != 0.0 || ext[1] != 0.0) && patch_sizes[i][0] + ext[0] + ext[1] > 0.05 {
            patch_centers[i] += ui * ((ext[1] - ext[0]) * 0.5);
            patch_sizes[i][0] += ext[0] + ext[1];
        }
    }
    let _ = mitered_corners;

    // Snap vertical wall bottom edges cleanly down to an underlying horizontal floor slab
    // when a small voxel-ownership gap (<= 15 cm) separates the wall base from the floor,
    // strictly refusing any downward extension that overlaps an observed opening or unknown patch.
    for i in 0..s.patches.len() {
        if is_horiz[i] || patch_sizes[i][1] < 0.35 {
            continue;
        }
        let ui = patch_axes[i][0];
        let y_hi_i = patch_centers[i].y + patch_sizes[i][1] * 0.5;
        let wx_lo = patch_centers[i].x - ui.x.abs() * patch_sizes[i][0] * 0.5;
        let wx_hi = patch_centers[i].x + ui.x.abs() * patch_sizes[i][0] * 0.5;
        let wz_lo = patch_centers[i].z - ui.z.abs() * patch_sizes[i][0] * 0.5;
        let wz_hi = patch_centers[i].z + ui.z.abs() * patch_sizes[i][0] * 0.5;
        let mut best_ext: Option<f64> = None;
        for j in 0..s.patches.len() {
            if !is_horiz[j] || patch_sizes[j][0] < 1.2 || patch_sizes[j][1] < 1.2 {
                continue;
            }
            let y_floor = patch_centers[j].y;
            // Spatial Y points down: wall bottom `y_hi_i` slightly above floor `y_floor` means `y_floor > y_hi_i`.
            let gap = y_floor - y_hi_i;
            if !(-0.005..=0.16).contains(&gap) {
                continue;
            }
            let fx_lo = patch_centers[j].x - patch_sizes[j][0] * 0.5 - 0.16;
            let fx_hi = patch_centers[j].x + patch_sizes[j][0] * 0.5 + 0.16;
            let fz_lo = patch_centers[j].z - patch_sizes[j][1] * 0.5 - 0.16;
            let fz_hi = patch_centers[j].z + patch_sizes[j][1] * 0.5 + 0.16;
            if wx_hi < fx_lo || wx_lo > fx_hi || wz_hi < fz_lo || wz_lo > fz_hi {
                continue;
            }
            // Extend cleanly past the floor underside (`y_floor + 1.18 * skin_m` in Y-down,
            // ~4.0 mm below the floor's bottom face at 0.85 * skin_m) when the floor is unposed,
            // hiding the floor lap edge from exterior views while keeping > 1.2 mm separation
            // even after lapped-corner insets (0.8 mm) and prior-sheet trimming (1.4 mm).
            let target = if s.patches[j].toward_camera.is_none() {
                gap + skin_m * 1.18
            } else {
                gap - 0.001
            };
            if target <= 0.001 {
                continue;
            }
            let seg_center = V::new(
                patch_centers[i].x,
                y_hi_i + target * 0.5,
                patch_centers[i].z,
            );
            let seg_half = (ui * (patch_sizes[i][0] * 0.48)).abs()
                + V::new(skin_m * 1.5, target * 0.5 + 0.01, skin_m * 1.5);
            let hits_forbidden = s
                .openings
                .iter()
                .chain(s.unknown.iter())
                .any(|p| aabb_overlaps_patch(seg_center, seg_half, p, skin_m));
            if hits_forbidden {
                continue;
            }
            if best_ext.is_none_or(|b| target > b) {
                best_ext = Some(target);
            }
        }
        if let Some(ext_down) = best_ext {
            patch_centers[i].y += ext_down * 0.5;
            patch_sizes[i][1] += ext_down;
        }
        if lapped_into_lower[i] && patch_sizes[i][1] > 0.05 {
            // Separate top/bottom caps of higher-index lapped walls by 0.8 mm (> verify_geo
            // 0.5 mm plane_tol) from lower-index walls while staying > 0.8 mm below unposed floors.
            patch_sizes[i][1] -= 0.0016;
        }
    }

    // Clamp large horizontal floor/ceiling slabs cleanly inside enclosing vertical wall
    // planes when a slab edge sits within 15 cm of a perpendicular wall, preventing voxelized
    // floor corners from poking outside exterior mitered wall corners.
    for i in 0..s.patches.len() {
        if !is_horiz[i] || patch_sizes[i][0] < 1.2 || patch_sizes[i][1] < 1.2 {
            continue;
        }
        let mut x_lo = patch_centers[i].x - patch_sizes[i][0] * 0.5;
        let mut x_hi = patch_centers[i].x + patch_sizes[i][0] * 0.5;
        let mut z_lo = patch_centers[i].z - patch_sizes[i][1] * 0.5;
        let mut z_hi = patch_centers[i].z + patch_sizes[i][1] * 0.5;
        let y_slab = patch_centers[i].y;
        // Seat the floor edge ~1.7 mm inside the enclosing wall's inner skin (staying ~10 mm
        // shy of the wall's outer face) so Top-view floor-to-wall seams show zero sky slits
        // while exterior corners stay completely flush without protruding floor tabs.
        let wall_inset = (skin_m * 0.5 - 0.0020).max(0.0);
        for j in 0..s.patches.len() {
            if is_horiz[j] {
                continue;
            }
            let y_lo_j = patch_centers[j].y - patch_sizes[j][1] * 0.5;
            let y_hi_j = patch_centers[j].y + patch_sizes[j][1] * 0.5;
            if y_slab < y_lo_j - 0.25 || y_slab > y_hi_j + 0.25 {
                continue;
            }
            let uj = patch_axes[j][0];
            let nj = uj.cross(patch_axes[j][1]).normalize_or_zero();
            if nj.x.abs() > 0.95 {
                // X-normal wall at x = wall_x spanning along Z
                let wall_x = patch_centers[j].x;
                let wz_lo = patch_centers[j].z - patch_sizes[j][0] * 0.5;
                let wz_hi = patch_centers[j].z + patch_sizes[j][0] * 0.5;
                let z_ov = (z_hi.min(wz_hi) - z_lo.max(wz_lo)).max(0.0);
                if z_ov >= patch_sizes[i][1] * 0.50 {
                    if (wall_x - x_lo).abs() <= 0.16 && wall_x < patch_centers[i].x {
                        x_lo = x_lo.max(wall_x + wall_inset);
                    }
                    if (wall_x - x_hi).abs() <= 0.16 && wall_x > patch_centers[i].x {
                        x_hi = x_hi.min(wall_x - wall_inset);
                    }
                }
            } else if nj.z.abs() > 0.95 {
                // Z-normal wall at z = wall_z spanning along X
                let wall_z = patch_centers[j].z;
                let wx_lo = patch_centers[j].x - patch_sizes[j][0] * 0.5;
                let wx_hi = patch_centers[j].x + patch_sizes[j][0] * 0.5;
                let x_ov = (x_hi.min(wx_hi) - x_lo.max(wx_lo)).max(0.0);
                if x_ov >= patch_sizes[i][0] * 0.50 {
                    if (wall_z - z_lo).abs() <= 0.16 && wall_z < patch_centers[i].z {
                        z_lo = z_lo.max(wall_z + wall_inset);
                    }
                    if (wall_z - z_hi).abs() <= 0.16 && wall_z > patch_centers[i].z {
                        z_hi = z_hi.min(wall_z - wall_inset);
                    }
                }
            }
        }
        if x_hi > x_lo + 0.5 && z_hi > z_lo + 0.5 {
            patch_centers[i].x = 0.5 * (x_lo + x_hi);
            patch_centers[i].z = 0.5 * (z_lo + z_hi);
            patch_sizes[i][0] = x_hi - x_lo;
            patch_sizes[i][1] = z_hi - z_lo;
        }
    }

    // Resolve coincident terminal faces of intersecting skins. Each boundary
    // is trimmed inward independently.
    let mut prior = Vec::<(V, [V; 2], [f64; 2])>::new();
    for (i, p) in s.patches.iter().enumerate() {
        let horizontal = is_horiz[i];
        let axes = patch_axes[i];
        let mut c = patch_centers[i];
        let mut size = patch_sizes[i];
        ensure!(
            axes.iter().all(|a| a.is_finite())
                && size.iter().all(|v| *v > 0.001)
                && p.rays > 0
                && p.views > 0,
            "unsupported patch {i}"
        );
        for (k, axis) in axes.into_iter().enumerate() {
            // A terminal plane can clash with a nonparallel sheet sharing
            // this boundary direction. Ignore separate parallel sheets.
            let half = size[k] * 0.5;
            let mut ends = [-half, half];
            for (side, tip) in ends.iter_mut().enumerate() {
                let dir = if side == 0 { -1. } else { 1. };
                for _ in 0..=s.patches.len() {
                    // A neighbouring one-sided skin can have its measured
                    // face exactly on this terminal cap. Test the shrunk face.
                    let hits_face = s.patches.iter().any(|other| {
                        let Some(normal) = other.toward_camera else {
                            return false;
                        };
                        let delta = V::from(other.center_m) - c;
                        V::from(normal).dot(axis) * dir > 0.9999
                            && (delta.dot(axis) - (*tip - dir * 0.0003)).abs() < 0.00065
                            && delta.length()
                                < size.iter().sum::<f64>() + other.size_m.iter().sum::<f64>()
                    });
                    let hit = hits_face
                        || prior.iter().any(|(other, uv, span)| {
                            let delta = *other - c;
                            if delta.length()
                                > size.iter().sum::<f64>() + span.iter().sum::<f64>() + 0.1
                            {
                                return false;
                            }
                            uv.iter().enumerate().any(|(j, u)| {
                                if u.dot(axis).abs() < 0.9999
                                    || uv[1 - j].dot(axes[1 - k]).abs() > 0.9999
                                {
                                    return false;
                                }
                                (delta.dot(axis) + dir * span[j] * 0.5 - *tip).abs() < 0.00065
                                    && delta.dot(axes[1 - k]).abs() < size[1 - k] * 0.5 + 0.05
                                    && delta.dot(uv[1 - j]).abs() < span[1 - j] * 0.5 + 0.05
                            })
                        });
                    if !hit {
                        break;
                    }
                    *tip -= dir * 0.0014;
                }
            }
            c += axis * ((ends[0] + ends[1]) * 0.5);
            size[k] = ends[1] - ends[0];
        }
        prior.push((c, axes, size));
        // Expose the measured face toward the sensor. Only the back
        // receives thickness. Where seen from both sides stay centered.
        let offset = V::from(p.toward_camera.unwrap_or_default()) * V::new(-0.5, 0.5, 0.5);
        let shift = |pos: f64, f: f64| {
            if f == 0. {
                format!("{pos:.7}")
            } else {
                format!("{pos:.7}+skin*({f:.7})")
            }
        };
        let y_off = if horizontal && offset.y == 0.0 {
            -0.35
        } else {
            offset.y
        };
        let (x, y, z) = (
            shift(c.x, offset.x),
            shift(-c.y, y_off),
            shift(-c.z, offset.z),
        );
        let [w, height] = size;
        let angle = p.u[2].atan2(p.u[0]).to_degrees();
        let kind = if let Some(rgb) = p.color_rgb {
            quantize_color(rgb, &mut captured_colors, max_capture_colors)
        } else if horizontal {
            "level".to_string()
        } else if p.u[2].abs().min(p.u[0].abs()) > 0.05 {
            "diagonal".to_string()
        } else {
            "sheet".to_string()
        };
        let sizes = if horizontal {
            format!(
                "{:.7},skin,{:.7}",
                (w - 0.0006).max(0.01),
                (height - 0.0006).max(0.01)
            )
        } else {
            format!("{:.7},{:.7},skin", w - 0.0006, height - 0.0006)
        };
        // Store distinct supports independently. Sharing a plane does not
        // establish connectivity between its disconnected observations.
        writeln!(
            d.solids,
            ":patch{i}\nsurface{i} {kind} box {sizes} x={x} y={y} z={z} yaw={angle:.7} r=0"
        )?;
        d.links.push(json!({
            "solid": format!("surface{i}"),
            "patch": i,
            "plane": p.plane,
            "rays": p.rays,
            "views": p.views,
            "color_rgb": p.color_rgb
        }));
    }

    // Emit bounded L1 proxies for non-planar depth return clusters (e.g. columns,
    // furniture, fixtures) while strictly preserving observed openings and unknowns.
    let mut emitted_proxies = 0usize;
    for (k, obj) in s.objects.iter().enumerate() {
        if d.links.len() >= 512 {
            break;
        }
        let min_v = V::from(obj.min_m);
        let max_v = V::from(obj.max_m);
        let size_v = max_v - min_v;
        let [sx, sy, sz] = size_v.to_array();
        if !(sx.is_finite() && sy.is_finite() && sz.is_finite())
            || sx <= 0.02
            || sy <= 0.02
            || sz <= 0.02
        {
            continue;
        }
        let c = (min_v + max_v) * 0.5;
        let half = size_v * 0.5;
        let conflicts_open_or_unknown = s
            .openings
            .iter()
            .chain(s.unknown.iter())
            .any(|p| aabb_overlaps_patch(c, half, p, skin_m));
        if conflicts_open_or_unknown {
            continue;
        }
        let mat = if let Some(rgb) = obj.color_rgb {
            quantize_color(rgb, &mut captured_colors, max_capture_colors)
        } else {
            used_proxy_fallback = true;
            "proxy".to_string()
        };
        let (x, y, z) = (c.x, -c.y, -c.z);
        let is_cyl = obj.cylindrical_score >= 0.74 && (sx - sz).abs() <= 0.25 * sx.max(sz);
        // Leave a 1.5mm machining clearance inward so proxies resting on floors or
        // near walls never generate coplanar Z-fighting with measured surface patches.
        let inset = 0.003;
        if is_cyl {
            let radius = (0.25 * (sx + sz) - inset * 0.5).max(0.01);
            let h = (sy - inset).max(0.01);
            writeln!(
                d.solids,
                ":proxy_obj{emitted_proxies}\nobj{emitted_proxies} {mat} cy {radius:.7},{h:.7} x={x:.7} y={y:.7} z={z:.7} segs=24 r=0"
            )?;
        } else {
            let (bx, by, bz) = ((sx - inset).max(0.01), (sy - inset).max(0.01), (sz - inset).max(0.01));
            writeln!(
                d.solids,
                ":proxy_obj{emitted_proxies}\nobj{emitted_proxies} {mat} box {bx:.7},{by:.7},{bz:.7} x={x:.7} y={y:.7} z={z:.7} r=0"
            )?;
        }
        d.links.push(json!({
            "solid": format!("obj{emitted_proxies}"),
            "object_proxy": k,
            "proxy": true,
            "cylindrical": is_cyl,
            "cylindrical_score": obj.cylindrical_score,
            "rays": obj.rays,
            "views": obj.views,
            "color_rgb": obj.color_rgb
        }));
        emitted_proxies += 1;
    }

    // Opt-in parametric hinged doors on verified floor-resting vertical openings.
    // Rest pose stands 90° open clear of the doorway plane so `spatial verify` KeepOpen
    // checks remain 100% unobstructed (`blocked = 0`) while `[[joints]]` swings smoothly
    // closed (-90°) <-> open (0°).
    if openable_doors && !s.openings.is_empty() {
        let floor_y_ydown = s
            .patches
            .iter()
            .filter(|p| p.v[2].abs() > 0.99)
            .map(|p| p.center_m[1])
            .fold(f64::NEG_INFINITY, f64::max);
        let has_floor = floor_y_ydown.is_finite();
        let mut door_idx = 0usize;
        for (oi, op) in s.openings.iter().enumerate() {
            if d.links.len() >= 512 {
                break;
            }
            if op.v[2].abs() > 0.05 {
                continue;
            }
            let [ow, oh] = op.size_m;
            if !(0.50..=1.60).contains(&ow) || !(1.20..=2.60).contains(&oh) {
                continue;
            }
            let bot_y_ydown = op.center_m[1] + oh * 0.5;
            if has_floor && (bot_y_ydown - floor_y_ydown).abs() > 0.28 {
                continue;
            }
            used_door_material = true;
            // Real-world 2 mm architectural reveal on both jambs and head/sill; with a
            // 28 mm leaf swung [-90°, 0°] around its left-jamb corner pin, the diagonal
            // corner sweep still clears the latch jamb by > 1.2 mm (> min_clearance 0.5 mm)
            // while closing symmetrically flush across the doorway with zero see-through gap.
            let reveal = 0.002_f64;
            let door_w = (ow - 2.0 * reveal).max(0.45);
            let door_h = (oh - 2.0 * reveal).max(1.10);
            let door_t = 0.028_f64;
            let oc = V::new(op.center_m[0], -op.center_m[1], -op.center_m[2]);
            let u_w = V::new(op.u[0], -op.u[1], -op.u[2]).normalize();
            let n_w = V::Y.cross(u_w).normalize();
            let angle = op.u[2].atan2(op.u[0]).to_degrees();
            // Anchor hinge pin at the left-jamb corner just past the wall skin along +n_w
            // (`skin + 4 mm` > KeepOpen `skin + 2 mm`). At rest (0°, open along +n_w), the
            // leaf spans `[0..door_t]` along +u_w and `[0..door_w]` along +n_w; rotating -90°
            // around +Y maps `n_w -> +u_w` and `u_w -> -n_w`, seating the leaf flush inside
            // `[oc - ow/2 + reveal .. oc + ow/2 - reveal]`.
            let jamb = oc - u_w * (ow * 0.5 - reveal) + n_w * (skin_m + 0.004);
            let leaf_c = jamb + u_w * (door_t * 0.5) + n_w * (door_w * 0.5);
            let open_yaw = angle + 90.0;
            writeln!(
                d.solids,
                ":door{door_idx}\ndoor_leaf{door_idx} door_wood box {door_w:.7},{door_h:.7},{door_t:.7} x={:.7} y={:.7} z={:.7} yaw={open_yaw:.7} r=0",
                leaf_c.x, leaf_c.y, leaf_c.z
            )?;
            writeln!(
                d.tracks,
                "\n[[joints]]\nid=\"door{door_idx}_hinge\"\nkind=\"hinge\"\npart_ids=[\"door{door_idx}\"]\npivot=[{:.7},{:.7},{:.7}]\naxis=[0,1,0]\nmin_clearance=0.0005\nrange=[-90,0]\nduration_s=1.2",
                jamb.x, jamb.y, jamb.z
            )?;
            d.links.push(json!({
                "solid": format!("door_leaf{door_idx}"),
                "opening": oi,
                "hinged_door": true,
                "pivot_m": [jamb.x, jamb.y, jamb.z]
            }));
            door_idx += 1;
        }
    }

    let mut palette_entries = vec![
        r#"sheet="dedbd1""#.to_string(),
        r#"level="ad9d86""#.to_string(),
        r#"diagonal="558d96""#.to_string(),
    ];
    if used_proxy_fallback {
        palette_entries.push(r#"proxy="7a838c""#.to_string());
    }
    if used_door_material {
        palette_entries.push(r#"door_wood="8f6544""#.to_string());
    }
    for (key, rgb) in &captured_colors {
        palette_entries.push(format!(
            r#"{key}="{:02x}{:02x}{:02x}""#,
            rgb[0], rgb[1], rgb[2]
        ));
    }
    d.palette = palette_entries.join(", ");
    Ok(d)
}

fn shape_draft(
    shape: &bluedraft_spatial::propose::shape::ShapeProfile,
    width_mm: Option<f64>,
) -> Result<Draft> {
    shape.validate()?;
    let [x0, y0, x1, y1] = shape.bounds_px;
    let span_px = (x1 - x0).max(1.0);
    let cx_px = 0.5 * (x0 + x1);
    let y_bot_px = y1;
    let w_m = width_mm.unwrap_or(1000.0) * 0.001;

    let mut d = Draft::default();
    let max_r_frac = 0.44_f64;
    let min_dim_px = (x1 - x0).min(y1 - y0).max(1.0);
    let has_two_tone_rounded = shape.tiers.len() == 1
        && !shape.use_revolved
        && shape.color_split.is_some()
        && shape.corner_radius_px >= 2.0;
    let min_r_frac = if has_two_tone_rounded { 0.04 } else { 0.0 };
    let init_r_frac = (shape.corner_radius_px / min_dim_px).clamp(min_r_frac, max_r_frac);
    writeln!(
        d.vars,
        "# Reference span in m. Image-derived depth_ratio stays INFERRED and editable.\nspan={w_m:.10}\npixel=\"span/{span_px:.7}\"\ndepth_ratio={{ initial={:.5}, min=0.06, max=2.4, provenance=\"INFERRED\" }}\ndepth=\"span*depth_ratio\"\ncorner_r_ratio={{ initial={init_r_frac:.5}, min={min_r_frac:.2}, max={max_r_frac:.2}, provenance=\"INFERRED\" }}\ntier_inset=\"min(span*0.015,max(0.00075,span*0.003))\"",
        shape.depth_ratio
    )?;

    let mut colors: Vec<(String, [u8; 3])> = Vec::new();
    let max_colors = 12usize;
    let _body_key = quantize_color(shape.body_rgb, &mut colors, max_colors);

    // Emit each tier as an editable parametric solid, stacked from y = 0 upward so the
    // assembly stays grounded and CC = 1 across arbitrary `fit-vars` edits without Z-fighting.
    let overlap_frac = 0.004_f64;
    let n_tiers = shape.tiers.len();
    let max_tier_w_px = shape
        .tiers
        .iter()
        .map(|t| (t.x_hi_px - t.x_lo_px).max(2.0))
        .fold(1.0_f64, f64::max);
    let widest_idx = shape
        .tiers
        .iter()
        .enumerate()
        .max_by(|a, b| {
            (a.1.x_hi_px - a.1.x_lo_px)
                .total_cmp(&(b.1.x_hi_px - b.1.x_lo_px))
        })
        .map(|(idx, _)| idx)
        .unwrap_or(0);

    if n_tiers == 1 && !shape.use_revolved && shape.top_contour_norm.is_some() {
        let contour = shape.top_contour_norm.as_ref().unwrap();
        let t = &shape.tiers[0];
        let tw_px = (t.x_hi_px - t.x_lo_px).max(2.0);
        let th_px = (t.y_hi_px - t.y_lo_px).max(2.0);
        let tcx = 0.5 * (t.x_lo_px + t.x_hi_px) - cx_px;
        let tw_ratio = tw_px / span_px;
        let th_ratio = th_px / span_px;
        let (z_lo, z_hi) = match (t.z_lo_frac, t.z_hi_frac) {
            (Some(a), Some(b)) => (a, b),
            _ => (-0.5, 0.5),
        };
        let tz_frac = 0.5 * (z_lo + z_hi);
        let td_frac = (z_hi - z_lo).max(0.04);

        writeln!(
            d.vars,
            "t0_h_ratio={th_ratio:.6}\nt0_w=\"span*{tw_ratio:.7}\"\nt0_h=\"span*t0_h_ratio\"\nt0_xc=\"pixel*({tcx:.7})\"\nt0_d=\"depth*{td_frac:.5}\"\nt0_zc=\"depth*({tz_frac:.5})\""
        )?;
        let pts_str = contour
            .iter()
            .map(|[nx, nz]| format!("t0_xc+t0_w*({nx:.5}),t0_zc+t0_d*({nz:.5})"))
            .collect::<Vec<_>>()
            .join(",");

        if let Some(cs) = &shape.color_split {
            writeln!(
                d.vars,
                "split_frac={:.5}\ny_split=\"t0_h*split_frac\"\nseam_gap=\"span*0.005\"\nbot_h=\"y_split-seam_gap*0.5\"\ntop_h=\"t0_h-y_split-seam_gap*0.5\"",
                cs.y_split_frac
            )?;
            let mat_bot = quantize_color(cs.bottom_rgb, &mut colors, max_colors);
            let mat_top = quantize_color(cs.top_rgb, &mut colors, max_colors);
            writeln!(
                d.solids,
                ":body\ntier0_bot {mat_bot} plan bot_h,{pts_str} y=bot_h*0.5 r=0"
            )?;
            writeln!(
                d.solids,
                ":upper_cap\ntier0_top {mat_top} plan top_h,{pts_str} y=y_split+seam_gap*0.5+top_h*0.5 r=0"
            )?;
            d.links.push(json!({
                "solid": "tier0_bot",
                "tier": 0,
                "band": "bottom",
                "plan_contour": true,
                "color_rgb": cs.bottom_rgb
            }));
            d.links.push(json!({
                "solid": "tier0_top",
                "tier": 0,
                "band": "top",
                "plan_contour": true,
                "color_rgb": cs.top_rgb
            }));
        } else {
            let mat = quantize_color(t.color_rgb, &mut colors, max_colors);
            writeln!(
                d.solids,
                ":body\ntier0 {mat} plan t0_h,{pts_str} y=t0_h*0.5 r=0"
            )?;
            d.links.push(json!({
                "solid": "tier0",
                "tier": 0,
                "plan_contour": true,
                "bounds_px": [t.x_lo_px, t.y_lo_px, t.x_hi_px, t.y_hi_px],
                "z_frac": t.z_lo_frac.zip(t.z_hi_frac),
                "color_rgb": t.color_rgb
            }));
        }
    } else if n_tiers == 1 && !shape.use_revolved && shape.color_split.is_some() {
        let cs = shape.color_split.as_ref().unwrap();
        let t = &shape.tiers[0];
        let tw_px = (t.x_hi_px - t.x_lo_px).max(2.0);
        let th_px = (t.y_hi_px - t.y_lo_px).max(2.0);
        let tcx = 0.5 * (t.x_lo_px + t.x_hi_px) - cx_px;
        let tw_ratio = tw_px / span_px;
        let th_ratio = th_px / span_px;
        let (z_lo, z_hi) = match (t.z_lo_frac, t.z_hi_frac) {
            (Some(a), Some(b)) => (a, b),
            _ => (-0.5, 0.5),
        };
        let tz_frac = 0.5 * (z_lo + z_hi);
        let td_frac = (z_hi - z_lo).max(0.04);

        writeln!(
            d.vars,
            "t0_h_ratio={th_ratio:.6}\nt0_w=\"span*{tw_ratio:.7}\"\nt0_h=\"span*t0_h_ratio\"\nt0_xc=\"pixel*({tcx:.7})\"\nt0_xl=\"t0_xc-t0_w*0.5\"\nt0_xr=\"t0_xc+t0_w*0.5\"\nsplit_frac={:.5}\ny_split=\"t0_h*split_frac\"\nseam_gap=\"span*0.005\"\nbot_top=\"y_split-seam_gap*0.5\"\ntop_bot=\"y_split+seam_gap*0.5\"",
            cs.y_split_frac
        )?;

        let mat_bot = quantize_color(cs.bottom_rgb, &mut colors, max_colors);
        let mat_top = quantize_color(cs.top_rgb, &mut colors, max_colors);
        let depth_expr = format!("depth*{td_frac:.5}");
        let z_expr = format!("depth*({tz_frac:.5})");

        if has_two_tone_rounded {
            writeln!(
                d.vars,
                "r_c_safe=\"max(span*0.015,min(t0_w,t0_h)*corner_r_ratio)\"\nr_bot=\"min(r_c_safe,min(t0_w*0.44,max(span*0.015,y_split-seam_gap*2.0)))\"\nr_top=\"min(r_c_safe,min(t0_w*0.44,max(span*0.015,t0_h-y_split-seam_gap*2.0)))\"\ncap_bevel=\"min(depth*0.08,min(seam_gap*0.55,min(r_bot,r_top)*0.11))\""
            )?;
            let steps = 5usize;
            // Lower shell (`:body`): rounded bottom corners, crisp flat top at `bot_top`
            let mut bot_pts: Vec<String> = Vec::with_capacity((steps + 1) * 2 + 2);
            for k in 0..=steps {
                let th = (k as f64) * std::f64::consts::FRAC_PI_2 / (steps as f64);
                let a = 1.0 - th.sin();
                let b = 1.0 - th.cos();
                bot_pts.push(format!("t0_xr-r_bot*{a:.6},r_bot*{b:.6}"));
            }
            bot_pts.push("t0_xr,bot_top".to_string());
            bot_pts.push("t0_xl,bot_top".to_string());
            for k in 0..=steps {
                let th = (k as f64) * std::f64::consts::FRAC_PI_2 / (steps as f64);
                let a = 1.0 - th.cos();
                let b = 1.0 - th.sin();
                bot_pts.push(format!("t0_xl+r_bot*{a:.6},r_bot*{b:.6}"));
            }
            writeln!(
                d.solids,
                ":body\ntier0_bot {mat_bot} profile {depth_expr},{} z={z_expr} r=cap_bevel",
                bot_pts.join(",")
            )?;

            // Upper shell (`:upper_cap`): crisp flat bottom at `top_bot`, rounded top corners
            let mut top_pts: Vec<String> = Vec::with_capacity((steps + 1) * 2 + 2);
            top_pts.push("t0_xl,top_bot".to_string());
            top_pts.push("t0_xr,top_bot".to_string());
            for k in 0..=steps {
                let th = (k as f64) * std::f64::consts::FRAC_PI_2 / (steps as f64);
                let a = 1.0 - th.cos();
                let b = 1.0 - th.sin();
                top_pts.push(format!("t0_xr-r_top*{a:.6},t0_h-r_top*{b:.6}"));
            }
            for k in 0..=steps {
                let th = (k as f64) * std::f64::consts::FRAC_PI_2 / (steps as f64);
                let a = 1.0 - th.sin();
                let b = 1.0 - th.cos();
                top_pts.push(format!("t0_xl+r_top*{a:.6},t0_h-r_top*{b:.6}"));
            }
            writeln!(
                d.solids,
                ":upper_cap\ntier0_top {mat_top} profile {depth_expr},{} z={z_expr} r=cap_bevel",
                top_pts.join(",")
            )?;
        } else {
            writeln!(
                d.solids,
                ":body\ntier0_bot {mat_bot} profile {depth_expr},t0_xl,0,t0_xr,0,t0_xr,bot_top,t0_xl,bot_top z={z_expr} r=0"
            )?;
            writeln!(
                d.solids,
                ":upper_cap\ntier0_top {mat_top} profile {depth_expr},t0_xl,top_bot,t0_xr,top_bot,t0_xr,t0_h,t0_xl,t0_h z={z_expr} r=0"
            )?;
        }
        d.links.push(json!({
            "solid": "tier0_bot",
            "tier": 0,
            "band": "bottom",
            "color_rgb": cs.bottom_rgb
        }));
        d.links.push(json!({
            "solid": "tier0_top",
            "tier": 0,
            "band": "top",
            "color_rgb": cs.top_rgb
        }));
    } else {
        // Emit bottom-up (image Y increases downward, so tiers are ordered top -> bottom).
        let mut y_acc_expr = String::new();
        for (stack_pos, i) in (0..n_tiers).rev().enumerate() {
            let t = &shape.tiers[i];
            let tw_px = (t.x_hi_px - t.x_lo_px).max(2.0);
            let th_px = (t.y_hi_px - t.y_lo_px).max(2.0);
            let tcx = 0.5 * (t.x_lo_px + t.x_hi_px) - cx_px;
            let tw_ratio = tw_px / span_px;
            let th_ratio = th_px / span_px;
            if i == widest_idx && (tw_px / max_tier_w_px) >= 0.96 {
                // Pin widest tier width to the physical `span` anchor so `fit-vars`
                // cannot drift overall physical scale (`width_mm`).
                writeln!(
                    d.vars,
                    "t{i}_h_ratio={th_ratio:.6}\nt{i}_w=\"span*{tw_ratio:.7}\"\nt{i}_h=\"span*t{i}_h_ratio\""
                )?;
            } else {
                writeln!(
                    d.vars,
                    "t{i}_w_ratio={tw_ratio:.6}\nt{i}_h_ratio={th_ratio:.6}\nt{i}_w=\"span*t{i}_w_ratio\"\nt{i}_h=\"span*t{i}_h_ratio\""
                )?;
            }

            let (y_expr, tier_h_expr) = if stack_pos == 0 {
                y_acc_expr = format!("t{i}_h");
                (format!("t{i}_h*0.5"), format!("t{i}_h"))
            } else {
                let center_expr = format!("{y_acc_expr}+t{i}_h*0.5-span*{:.5}", overlap_frac * 0.5);
                let h_ext = format!("t{i}_h+span*{overlap_frac:.4}");
                y_acc_expr = format!("{y_acc_expr}+t{i}_h");
                (center_expr, h_ext)
            };

            let mat = quantize_color(t.color_rgb, &mut colors, max_colors);
            let (z_lo, z_hi) = match (t.z_lo_frac, t.z_hi_frac) {
                (Some(a), Some(b)) => (a, b),
                _ => (-0.5, 0.5),
            };
            let td_frac = (z_hi - z_lo).max(0.04);
            let tz_frac = 0.5 * (z_lo + z_hi);

            if shape.use_revolved {
                // Slight radius jitter across identical-width adjacent tiers avoids coplanar seams
                let r_scale = 0.5 - (i % 2) as f64 * 0.0005;
                writeln!(
                    d.solids,
                    ":body\ntier{i} {mat} cy t{i}_w*{r_scale:.6},{tier_h_expr} x=pixel*({tcx:.7}) y={y_expr} z=0 segs=32 r=0"
                )?;
                d.links.push(json!({
                    "solid": format!("tier{i}"),
                    "tier": i,
                    "revolved": true,
                    "bounds_px": [t.x_lo_px, t.y_lo_px, t.x_hi_px, t.y_hi_px],
                    "z_frac": t.z_lo_frac.zip(t.z_hi_frac),
                    "color_rgb": t.color_rgb
                }));
            } else if t.circular == Some(true) {
                let d_expr = format!("depth*{td_frac:.5}");
                writeln!(
                    d.solids,
                    ":body\ntier{i} {mat} cz t{i}_w*0.5,{d_expr} x=pixel*({tcx:.7}) y={y_expr} z=depth*({tz_frac:.5}) segs=40 r=0"
                )?;
                d.links.push(json!({
                    "solid": format!("tier{i}"),
                    "tier": i,
                    "circular": true,
                    "bounds_px": [t.x_lo_px, t.y_lo_px, t.x_hi_px, t.y_hi_px],
                    "z_frac": t.z_lo_frac.zip(t.z_hi_frac),
                    "color_rgb": t.color_rgb
                }));
            } else if let Some(runs) = &t.runs_px {
                // Multi-run tier (e.g. twin lugs, legs, arches): emit each run as a separate solid.
                // When adjacent to a circular core tier, extend each run's inner end cleanly into the
                // circular rim so the assembly remains watertight CC = 1 while keeping the center open.
                let lower_circ = (i + 1 < n_tiers)
                    .then(|| &shape.tiers[i + 1])
                    .filter(|adj| adj.circular == Some(true));
                let upper_circ = i
                    .checked_sub(1)
                    .map(|idx| &shape.tiers[idx])
                    .filter(|adj| adj.circular == Some(true));
                let d_expr = format!("depth*{td_frac:.5}-tier_inset*2.0");
                for (rk, &[rl, rr]) in runs.iter().enumerate() {
                    let rw_px = (rr - rl).max(2.0);
                    let rcx_img = 0.5 * (rl + rr);
                    let rcx = rcx_img - cx_px;
                    let mut ext_down_px = 0.0_f64;
                    let mut ext_up_px = 0.0_f64;
                    if let Some(c) = lower_circ {
                        let c_r = 0.5 * (c.x_hi_px - c.x_lo_px).max(2.0);
                        let c_cx = 0.5 * (c.x_lo_px + c.x_hi_px);
                        let dx = (rcx_img - c_cx).abs().min(c_r * 0.94);
                        let rim_drop = c_r - (c_r * c_r - dx * dx).max(0.0).sqrt();
                        ext_down_px = (rim_drop + c_r * 0.10).min(c_r * 0.55);
                    }
                    if let Some(c) = upper_circ {
                        let c_r = 0.5 * (c.x_hi_px - c.x_lo_px).max(2.0);
                        let c_cx = 0.5 * (c.x_lo_px + c.x_hi_px);
                        let dx = (rcx_img - c_cx).abs().min(c_r * 0.94);
                        let rim_drop = c_r - (c_r * c_r - dx * dx).max(0.0).sqrt();
                        ext_up_px = (rim_drop + c_r * 0.10).min(c_r * 0.55);
                    }
                    let h_expr = if ext_up_px > 0.0 || ext_down_px > 0.0 {
                        format!("{tier_h_expr}+pixel*({:.7})", ext_up_px + ext_down_px)
                    } else {
                        tier_h_expr.clone()
                    };
                    let ry_expr = if ext_up_px > 0.0 || ext_down_px > 0.0 {
                        format!("{y_expr}+pixel*({:.7})", 0.5 * (ext_up_px - ext_down_px))
                    } else {
                        y_expr.clone()
                    };
                    let r_px = (rw_px.min(th_px) * 0.12).min(3.0);
                    writeln!(
                        d.solids,
                        ":body\ntier{i}_r{rk} {mat} panel pixel*{rw_px:.7},{h_expr},{d_expr} x=pixel*({rcx:.7}) y={ry_expr} z=depth*({tz_frac:.5}) r=pixel*{r_px:.7}"
                    )?;
                    d.links.push(json!({
                        "solid": format!("tier{i}_r{rk}"),
                        "tier": i,
                        "run": rk,
                        "bounds_px": [rl, t.y_lo_px, rr, t.y_hi_px],
                        "z_frac": t.z_lo_frac.zip(t.z_hi_frac),
                        "color_rgb": t.color_rgb
                    }));
                }
            } else {
                let (w_expr, d_expr) = if i % 2 == 1 {
                    (
                        format!("t{i}_w-tier_inset*2.0"),
                        format!("depth*{td_frac:.5}-tier_inset*2.0"),
                    )
                } else {
                    (format!("t{i}_w"), format!("depth*{td_frac:.5}"))
                };
                let r_expr = if n_tiers == 1 {
                    "min(t0_w,t0_h)*corner_r_ratio".to_string()
                } else {
                    let max_r = tw_px.min(th_px) * 0.44;
                    let r_px = (shape.corner_radius_px * 0.45).min(max_r * 0.6);
                    format!("pixel*{r_px:.7}")
                };
                writeln!(
                    d.solids,
                    ":body\ntier{i} {mat} panel {w_expr},{tier_h_expr},{d_expr} x=pixel*({tcx:.7}) y={y_expr} z=depth*({tz_frac:.5}) r={r_expr}"
                )?;
                d.links.push(json!({
                    "solid": format!("tier{i}"),
                    "tier": i,
                    "revolved": false,
                    "bounds_px": [t.x_lo_px, t.y_lo_px, t.x_hi_px, t.y_hi_px],
                    "z_frac": t.z_lo_frac.zip(t.z_hi_frac),
                    "color_rgb": t.color_rgb
                }));
            }
        }
    }

    if shape.include_features
        || shape
            .features
            .iter()
            .any(|f| !f.is_cutout && f.protrusion_z_frac.is_some())
    {
        let px_m = (w_m / span_px).max(1e-6);
        // Ensure flush features clear verify_geo's 0.50 mm coplanar plane tolerance in meters
        // even for compact precision objects (watches, keycaps, micro-sensors < 60 mm wide).
        let feat_protrude = (span_px * 0.014).max(0.0008 / px_m).max(1.0);
        let feat_embed = (span_px * 0.008).max(0.00055 / px_m).max(0.6);
        for (j, f) in shape.features.iter().enumerate() {
            if f.is_cutout || (!shape.include_features && f.protrusion_z_frac.is_none()) {
                continue;
            }
            // On curved/non-rectangular top plan extrusions, skip wide flat flush plates whose
            // corners would overhang past the curved plan flanks (photo projection textures them
            // cleanly onto the curved wall instead).
            if f.protrusion_z_frac.is_none() {
                if let Some(contour) = &shape.top_contour_norm {
                    let nx0 = ((f.x_lo_px - cx_px) / span_px).clamp(-0.5, 0.5);
                    let nx1 = ((f.x_hi_px - cx_px) / span_px).clamp(-0.5, 0.5);
                    let nxc = 0.5 * (nx0 + nx1);
                    let z_at = |qx: f64| -> f64 {
                        let mut zmax = -0.5_f64;
                        for k in 0..contour.len() {
                            let [ax, az] = contour[k];
                            let [bx, bz] = contour[(k + 1) % contour.len()];
                            if (ax <= qx && bx >= qx) || (bx <= qx && ax >= qx) {
                                let t = if (bx - ax).abs() > 1e-6 {
                                    (qx - ax) / (bx - ax)
                                } else {
                                    0.5
                                };
                                zmax = zmax.max(az + t * (bz - az));
                            }
                        }
                        zmax
                    };
                    if z_at(nx0).min(z_at(nx1)) < z_at(nxc) - 0.12 {
                        continue;
                    }
                }
            }
            let fw_px = (f.x_hi_px - f.x_lo_px).max(2.0);
            let fh_px = (f.y_hi_px - f.y_lo_px).max(2.0);
            let fcx = 0.5 * (f.x_lo_px + f.x_hi_px) - cx_px;
            let fcy_img = 0.5 * (f.y_lo_px + f.y_hi_px);
            let fcy = y_bot_px - fcy_img;
            let mat = quantize_color(f.color_rgb, &mut colors, max_colors);

            // Compute front surface Z and depth of the feature so both flush details and
            // cross-view localized 3D protrusions (lenses, barrels, dials) embed cleanly
            // into their host tier without coplanar Z-fighting.
            let (feat_depth_expr, z_expr) = if shape.use_revolved {
                let tier_r = shape
                    .tiers
                    .iter()
                    .find(|t| fcy_img >= t.y_lo_px && fcy_img <= t.y_hi_px)
                    .map(|t| 0.5 * (t.x_hi_px - t.x_lo_px))
                    .unwrap_or(0.5 * span_px);
                let z_surf = (tier_r * tier_r - fcx * fcx).max(0.0).sqrt();
                let feat_depth_px = feat_protrude + feat_embed;
                (
                    format!("pixel*{feat_depth_px:.7}"),
                    format!(
                        "pixel*({:.7})",
                        z_surf + 0.5 * (feat_protrude - feat_embed)
                    ),
                )
            } else {
                let (ti, tier) = shape
                    .tiers
                    .iter()
                    .enumerate()
                    .find(|(_, t)| fcy_img >= t.y_lo_px && fcy_img <= t.y_hi_px)
                    .or_else(|| {
                        shape.tiers.iter().enumerate().min_by(|(_, a), (_, b)| {
                            let da = (0.5 * (a.y_lo_px + a.y_hi_px) - fcy_img).abs();
                            let db = (0.5 * (b.y_lo_px + b.y_hi_px) - fcy_img).abs();
                            da.total_cmp(&db)
                        })
                    })
                    .unwrap();
                let (z_lo, z_hi) = match (tier.z_lo_frac, tier.z_hi_frac) {
                    (Some(a), Some(b)) => (a, b),
                    _ => (-0.5, 0.5),
                };
                let tier_d_px = ((z_hi - z_lo).max(0.04) * shape.depth_ratio * span_px).max(1.0);
                // Keep back face strictly inside the host tier (never coplanar with back face of thin straps).
                let local_embed = feat_embed.min(tier_d_px * 0.45).max(0.35);
                let inset_term = if !(n_tiers == 1 && (shape.color_split.is_some() || shape.top_contour_norm.is_some()))
                    && tier.circular != Some(true)
                    && ti % 2 == 1
                {
                    "-tier_inset"
                } else {
                    ""
                };
                if let Some(pz) = f.protrusion_z_frac {
                    (
                        format!("depth*{pz:.5}+pixel*{local_embed:.7}"),
                        format!(
                            "depth*({:.5}){inset_term}-pixel*({:.7})",
                            z_hi + 0.5 * pz,
                            0.5 * local_embed
                        ),
                    )
                } else {
                    let feat_depth_px = feat_protrude + local_embed;
                    (
                        format!("pixel*{feat_depth_px:.7}"),
                        format!(
                            "depth*({z_hi:.5}){inset_term}+pixel*({:.7})",
                            0.5 * (feat_protrude - local_embed)
                        ),
                    )
                }
            };

            if f.circular {
                let rad_px = 0.25 * (fw_px + fh_px);
                let segs = if f.protrusion_z_frac.is_some() { 32 } else { 24 };
                writeln!(
                    d.solids,
                    ":feature{j}\nfeat{j} {mat} cz pixel*{rad_px:.7},{feat_depth_expr} x=pixel*({fcx:.7}) y=pixel*({fcy:.7}) z={z_expr} segs={segs} r=0"
                )?;
            } else {
                let aspect = (fw_px / fh_px).max(fh_px / fw_px);
                let r_px = if aspect > 3.0 {
                    0.0
                } else {
                    (fw_px.min(fh_px) * 0.08).min(3.0)
                };
                writeln!(
                    d.solids,
                    ":feature{j}\nfeat{j} {mat} panel pixel*{fw_px:.7},pixel*{fh_px:.7},{feat_depth_expr} x=pixel*({fcx:.7}) y=pixel*({fcy:.7}) z={z_expr} r=pixel*{r_px:.7}"
                )?;
            }
            d.links.push(json!({
                "solid": format!("feat{j}"),
                "feature": j,
                "circular": f.circular,
                "protrusion_z_frac": f.protrusion_z_frac,
                "bounds_px": [f.x_lo_px, f.y_lo_px, f.x_hi_px, f.y_hi_px],
                "color_rgb": f.color_rgb
            }));
        }
    }

    let palette_entries: Vec<String> = colors
        .iter()
        .map(|(k, rgb)| format!(r#"{k}="{:02x}{:02x}{:02x}""#, rgb[0], rgb[1], rgb[2]))
        .collect();
    d.palette = palette_entries.join(", ");
    Ok(d)
}

fn sanitize_plan_id(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        return fallback.to_string();
    }
    if trimmed.as_bytes()[0].is_ascii_alphabetic() {
        trimmed.chars().take(48).collect()
    } else {
        format!("p_{}", trimmed.chars().take(46).collect::<String>())
    }
}

fn canonical_json_into(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            // Match JS `JSON.stringify` canonical numeric representation byte-for-byte:
            // whole floats serialize without `.0`, and `-0.0` serializes as `0`.
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    out.push_str("null");
                } else if f == 0.0 {
                    out.push('0');
                } else if f.fract() == 0.0 && f.abs() < 9007199254740992.0 {
                    out.push_str(&(f as i64).to_string());
                } else {
                    out.push_str(&n.to_string());
                }
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string())),
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                canonical_json_into(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()));
                out.push(':');
                canonical_json_into(&map[*k], out);
            }
            out.push('}');
        }
    }
}

fn compute_plan_body_digest(plan: &Value) -> Option<String> {
    let map = plan.as_object()?;
    let mut body = serde_json::Map::new();
    for (k, v) in map {
        if k == "plan_id" || k == "plan_digest" {
            continue;
        }
        body.insert(k.clone(), v.clone());
    }
    let mut canon = String::new();
    canonical_json_into(&Value::Object(body), &mut canon);
    Some(sha256_hex(canon.as_bytes()))
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn build_draft_from_brain_plan(
    plan: &Value,
    obs_sha256: &str,
    expected_spatial_revision: Option<&str>,
    expected_interpretation_digest: Option<&str>,
    width_mm_override: Option<f64>,
) -> Result<(Option<Draft>, Value)> {
    let schema = plan.get("schema").and_then(Value::as_str).unwrap_or("");
    let plan_id = plan.get("plan_id").and_then(Value::as_str).map(str::to_string);
    let plan_digest = plan.get("plan_digest").and_then(Value::as_str).map(str::to_string);
    let source_digest = plan.get("source_digest").and_then(Value::as_str).map(str::to_string);
    let revision = plan.get("revision").and_then(Value::as_str).map(str::to_string);
    let producer = plan.get("producer").and_then(Value::as_str);
    let emit_eligible = plan.get("emit_eligible").and_then(Value::as_bool);
    let entities = plan
        .get("entities")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut binding_reasons: Vec<String> = Vec::new();
    if schema != "bluedraft.component-plan.v1" && schema != "bluedraft.component-plan.v2" {
        binding_reasons.push(format!("unexpected_schema:{schema}"));
    }
    if emit_eligible == Some(false) {
        binding_reasons.push("plan_abstained_not_emit_eligible".to_string());
    }
    let stale_source = match source_digest.as_deref() {
        Some(sd) if sd == obs_sha256 => false,
        _ => {
            binding_reasons.push("stale_source_digest".to_string());
            true
        }
    };
    let computed_digest = compute_plan_body_digest(plan);
    match (plan_digest.as_deref(), computed_digest.as_deref()) {
        (Some(claimed), Some(actual)) if is_sha256_hex(claimed) && claimed == actual => {
            if let Some(pid) = plan_id.as_deref() {
                let expected_pid = format!("bplan_{}", &actual[..16]);
                if pid != expected_pid {
                    binding_reasons.push("plan_id_digest_mismatch".to_string());
                }
            }
        }
        (Some(claimed), _) if !is_sha256_hex(claimed) => {
            binding_reasons.push("invalid_plan_digest_format".to_string());
        }
        _ => {
            binding_reasons.push("plan_digest_mismatch".to_string());
        }
    }
    let mut stale_revision = false;
    match revision.as_deref() {
        Some(rev) if !rev.trim().is_empty() => {}
        _ => {
            binding_reasons.push("missing_plan_revision".to_string());
            stale_revision = true;
        }
    }
    if let Some(exp_rev) = expected_spatial_revision {
        match plan.get("spatial_revision").and_then(Value::as_str) {
            Some(plan_spatial_rev) if plan_spatial_rev != exp_rev => {
                binding_reasons.push("stale_spatial_revision".to_string());
                stale_revision = true;
            }
            None if producer == Some("spatial-brain-v2") => {
                binding_reasons.push("missing_spatial_revision".to_string());
                stale_revision = true;
            }
            _ => {}
        }
    }
    if let Some(exp_interp) = expected_interpretation_digest {
        match plan.get("interpretation_digest").and_then(Value::as_str) {
            Some(plan_interp) if plan_interp != exp_interp => {
                binding_reasons.push("stale_interpretation_digest".to_string());
                stale_revision = true;
            }
            None if producer == Some("spatial-brain-v2") => {
                binding_reasons.push("missing_interpretation_digest".to_string());
                stale_revision = true;
            }
            _ => {}
        }
    }
    let stale_plan = stale_source || stale_revision;
    if !binding_reasons.is_empty() || entities.is_empty() {
        let rejected_ids: Vec<Value> = entities
            .iter()
            .filter_map(|e| e.get("id").and_then(Value::as_str))
            .map(|id| {
                json!({
                    "id": id,
                    "reason": binding_reasons.first().cloned().unwrap_or_else(|| "empty_plan".to_string())
                })
            })
            .collect();
        let receipt = json!({
            "schema": "bluedraft.component-plan-receipt.v1",
            "consumer": "spatial-emit-layout",
            "plan_id": plan_id,
            "plan_digest": plan_digest,
            "verified_plan_digest": computed_digest,
            "source_digest": source_digest,
            "revision": revision,
            "binding_valid": binding_reasons.is_empty(),
            "stale_plan": stale_plan,
            "binding_reasons": binding_reasons,
            "applied_ids": [],
            "rejected_ids": rejected_ids,
            "unmatched_ids": [],
            "geometry_deltas": [],
            "actual_checks": [
                "verify_source_digest",
                "verify_plan_digest",
                "verify_plan_revision",
                "verify_spatial_revision"
            ]
        });
        return Ok((None, receipt));
    }

    // Parse entities & relations into a topologically ordered native `[layout]` Draft (units = meters)
    #[derive(Clone)]
    struct Ent {
        id: String,
        size_mm: [f64; 3],
        pos_mm: [f64; 3],
        primitive: String,
        fillet_mm: f64,
        bore_ratio: Option<f64>,
        finish_hex: String,
        finish_class: String,
        grounded: bool,
    }
    let mut parsed: Vec<Ent> = Vec::new();
    let mut by_id: HashMap<String, usize> = HashMap::new();
    let mut rejected_ids: Vec<Value> = Vec::new();
    let mut max_span_x = 0.0_f64;
    for (idx, e) in entities.iter().enumerate() {
        let raw_id = e
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("part");
        let id = sanitize_plan_id(raw_id, &format!("part_{}", idx + 1));
        if by_id.contains_key(&id) {
            rejected_ids.push(json!({
                "id": id,
                "raw_id": raw_id,
                "reason": "duplicate_entity_id"
            }));
            continue;
        }
        let hint = e.get("geometry_hint").unwrap_or(&Value::Null);
        let sz = hint.get("size_mm").and_then(Value::as_array);
        let ps = hint.get("pos_mm").and_then(Value::as_array);
        let size_mm = if let Some(a) = sz.filter(|a| a.len() == 3) {
            [
                a[0].as_f64().unwrap_or(50.0).max(4.0),
                a[1].as_f64().unwrap_or(50.0).max(4.0),
                a[2].as_f64().unwrap_or(50.0).max(4.0),
            ]
        } else {
            [50.0, 50.0, 50.0]
        };
        let pos_mm = if let Some(a) = ps.filter(|a| a.len() == 3) {
            [
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(size_mm[1] * 0.5).max(size_mm[1] * 0.5),
                a[2].as_f64().unwrap_or(0.0),
            ]
        } else {
            [0.0, size_mm[1] * 0.5, 0.0]
        };
        max_span_x = max_span_x.max((pos_mm[0].abs() + 0.5 * size_mm[0]) * 2.0);
        let hex_raw = hint.get("finish_hex").and_then(Value::as_str).unwrap_or("8c949e");
        let finish_hex = if hex_raw.len() == 6 && hex_raw.chars().all(|c| c.is_ascii_hexdigit()) {
            hex_raw.to_string()
        } else {
            "8c949e".to_string()
        };
        let finish_class = if hint.get("finish_class").and_then(Value::as_str) == Some("metal") {
            "steel"
        } else {
            "polymer"
        }
        .to_string();
        by_id.insert(id.clone(), parsed.len());
        parsed.push(Ent {
            id,
            size_mm,
            pos_mm,
            primitive: hint.get("primitive").and_then(Value::as_str).unwrap_or("box").to_string(),
            fillet_mm: hint.get("fillet_mm").and_then(Value::as_f64).unwrap_or(0.0).max(0.0),
            bore_ratio: hint.get("bore_ratio").and_then(Value::as_f64),
            finish_hex,
            finish_class,
            grounded: e.get("grounded").and_then(Value::as_bool).unwrap_or(false),
        });
    }
    if !parsed.is_empty() && !parsed.iter().any(|e| e.grounded) {
        if let Some((best_i, _)) = parsed.iter().enumerate().min_by(|a, b| {
            let ay = a.1.pos_mm[1] - 0.5 * a.1.size_mm[1];
            let by = b.1.pos_mm[1] - 0.5 * b.1.size_mm[1];
            ay.total_cmp(&by)
        }) {
            parsed[best_i].grounded = true;
        }
    }

    let scale = match (width_mm_override, max_span_x > 1.0) {
        (Some(w_mm), true) if w_mm > 1.0 => (w_mm / max_span_x) * 0.001,
        _ => 0.001,
    };

    let mut support_of: HashMap<String, (String, String)> = HashMap::new();
    if let Some(rels) = plan.get("relations").and_then(Value::as_array) {
        for rel in rels {
            if rel.get("kind").and_then(Value::as_str) == Some("rests_on") {
                if let (Some(from), Some(to)) = (
                    rel.get("from").and_then(Value::as_str),
                    rel.get("to").and_then(Value::as_str),
                ) {
                    let f_id = sanitize_plan_id(from, "");
                    let t_id = sanitize_plan_id(to, "");
                    if by_id.contains_key(&f_id) && by_id.contains_key(&t_id) && f_id != t_id {
                        let face = rel.get("face").and_then(Value::as_str).unwrap_or("top");
                        let valid_face = match face {
                            "top" | "bottom" | "left" | "right" | "front" | "back" => face,
                            _ => "top",
                        };
                        support_of
                            .entry(f_id)
                            .or_insert_with(|| (t_id, valid_face.to_string()));
                    }
                }
            }
        }
    }

    // Topological order: grounded first, parents before children
    let mut order_src: Vec<usize> = (0..parsed.len()).collect();
    order_src.sort_by(|&a, &b| {
        let ea = &parsed[a];
        let eb = &parsed[b];
        eb.grounded.cmp(&ea.grounded).then_with(|| {
            let ay = ea.pos_mm[1] - 0.5 * ea.size_mm[1];
            let by = eb.pos_mm[1] - 0.5 * eb.size_mm[1];
            ay.total_cmp(&by)
        })
    });
    let mut ordered: Vec<usize> = Vec::new();
    let mut placed: HashSet<String> = HashSet::new();
    let mut visiting: HashSet<String> = HashSet::new();
    fn visit_idx(
        idx: usize,
        parsed: &[Ent],
        by_id: &HashMap<String, usize>,
        support_of: &HashMap<String, (String, String)>,
        placed: &mut HashSet<String>,
        visiting: &mut HashSet<String>,
        ordered: &mut Vec<usize>,
    ) {
        let id = &parsed[idx].id;
        if placed.contains(id) || visiting.contains(id) {
            return;
        }
        visiting.insert(id.clone());
        if let Some((parent, _)) = support_of.get(id) {
            if let Some(&p_idx) = by_id.get(parent) {
                visit_idx(p_idx, parsed, by_id, support_of, placed, visiting, ordered);
            }
        }
        visiting.remove(id);
        placed.insert(id.clone());
        ordered.push(idx);
    }
    for idx in order_src {
        visit_idx(idx, &parsed, &by_id, &support_of, &mut placed, &mut visiting, &mut ordered);
    }

    let span_m = width_mm_override
        .filter(|&w| w > 1.0)
        .map(|w| w * 0.001)
        .unwrap_or_else(|| (max_span_x * scale).max(0.02));
    let mut d = Draft::default();
    writeln!(
        d.vars,
        "# Brain Component-Relationship Plan {} (digest {})\nspan = {span_m:.6}",
        plan_id.as_deref().unwrap_or("plan"),
        plan_digest.as_deref().unwrap_or("none")
    )?;
    let mut palette_entries: Vec<String> = Vec::new();
    let mut emitted: HashSet<String> = HashSet::new();
    let mut placed_pos: HashMap<String, [f64; 3]> = HashMap::new();
    let mut applied_ids: Vec<String> = Vec::new();
    let mut geometry_deltas: Vec<Value> = Vec::new();

    for idx in ordered {
        let ent = &parsed[idx];
        let w = (ent.size_mm[0] * scale).max(0.004);
        let h = (ent.size_mm[1] * scale).max(0.004);
        let dep = (ent.size_mm[2] * scale).max(0.004);
        let x = ent.pos_mm[0] * scale;
        let y = (ent.pos_mm[1] * scale).max(0.5 * h);
        let z = ent.pos_mm[2] * scale;

        palette_entries.push(format!(
            r#"{}="{}:{}""#,
            ent.id, ent.finish_class, ent.finish_hex
        ));

        let (prim, actual_mm) = if let Some(br) = ent.bore_ratio.filter(|&b| (0.18..=0.72).contains(&b)) {
            let outer_r = (0.5 * w.min(h)).max(0.003);
            let bore_r = (outer_r * br).clamp(0.0012, (outer_r - 0.0012).max(0.0012));
            (
                format!("rz {outer_r:.4},{bore_r:.4},{dep:.4}"),
                [2.0 * outer_r * 1000.0, 2.0 * outer_r * 1000.0, dep * 1000.0],
            )
        } else if ent.primitive == "cy" {
            // Preserve circular radius from `min(w, dep)` when near-circular; fall back to box
            // when elliptical so measured depth is never silently discarded!
            let aspect = w.max(dep) / w.min(dep).max(0.001);
            if aspect <= 1.35 {
                let cyl_r = (0.5 * w.min(dep)).max(0.002);
                (
                    format!("cy {cyl_r:.4},{h:.4}"),
                    [2.0 * cyl_r * 1000.0, h * 1000.0, 2.0 * cyl_r * 1000.0],
                )
            } else {
                (
                    format!("box {w:.4},{h:.4},{dep:.4}"),
                    [w * 1000.0, h * 1000.0, dep * 1000.0],
                )
            }
        } else if ent.primitive == "plate" {
            (
                format!("plate {w:.4},{h:.4},{dep:.4}"),
                [w * 1000.0, h * 1000.0, dep * 1000.0],
            )
        } else {
            (
                format!("box {w:.4},{h:.4},{dep:.4}"),
                [w * 1000.0, h * 1000.0, dep * 1000.0],
            )
        };

        let fillet = if !prim.starts_with("cy") && !prim.starts_with("rz") && ent.fillet_mm >= 0.4 {
            let r = (ent.fillet_mm * scale).min(w.min(h).min(dep) * 0.2);
            if r >= 0.0004 {
                format!(" r={r:.4}")
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        let placement = if ent.grounded {
            placed_pos.insert(ent.id.clone(), [x, 0.5 * h, z]);
            format!("on=ground x={x:.4} z={z:.4}")
        } else if let Some((parent, face)) = support_of.get(&ent.id).filter(|(p, _)| emitted.contains(p)) {
            let p_pos = placed_pos.get(parent).copied().unwrap_or([0.0, 0.0, 0.0]);
            let dx = x - p_pos[0];
            let dz = z - p_pos[2];
            placed_pos.insert(ent.id.clone(), [p_pos[0] + dx, y, p_pos[2] + dz]);
            format!("on={parent}.{face} x={dx:.4} z={dz:.4}")
        } else {
            placed_pos.insert(ent.id.clone(), [x, y, z]);
            format!("x={x:.4} y={y:.4} z={z:.4}")
        };

        writeln!(d.solids, ":lyr_{}", ent.id)?;
        writeln!(d.solids, "{} {} {} {}{}", ent.id, ent.id, prim, placement, fillet)?;
        d.links.push(json!({"part": ent.id, "grounded": ent.grounded}));
        emitted.insert(ent.id.clone());
        applied_ids.push(ent.id.clone());
        let max_delta = (actual_mm[0] - ent.size_mm[0])
            .abs()
            .max((actual_mm[1] - ent.size_mm[1]).abs())
            .max((actual_mm[2] - ent.size_mm[2]).abs());
        geometry_deltas.push(json!({
            "entity_id": ent.id,
            "planned_size_mm": ent.size_mm,
            "actual_size_mm": [(actual_mm[0]*100.0).round()/100.0, (actual_mm[1]*100.0).round()/100.0, (actual_mm[2]*100.0).round()/100.0],
            "max_delta_mm": (max_delta*100.0).round()/100.0
        }));
    }

    d.palette = palette_entries.join(", ");
    for ent in &parsed {
        if ent.grounded && emitted.contains(&ent.id) {
            writeln!(d.tracks, "\n[[constraints]]\nkind = \"grounded\"\npart = \"lyr_{}\"", ent.id)?;
        }
    }

    let receipt = json!({
        "schema": "bluedraft.component-plan-receipt.v1",
        "consumer": "spatial-emit-layout",
        "plan_id": plan_id,
        "plan_digest": plan_digest,
        "verified_plan_digest": computed_digest,
        "source_digest": source_digest,
        "revision": revision,
        "binding_valid": true,
        "stale_plan": false,
        "binding_reasons": [],
        "unique_entity_ids": rejected_ids.is_empty(),
        "applied_ids": applied_ids,
        "rejected_ids": rejected_ids,
        "unmatched_ids": [],
        "geometry_deltas": geometry_deltas,
        "actual_checks": ["verify_source_digest", "verify_plan_digest", "verify_spatial_revision", "solve_blueprint"]
    });
    Ok((Some(d), receipt))
}

pub fn emit_layout(report: &Path, out: &Path) -> Result<Value> {
    emit_with_brain_plan(report, out, None, false, None)
}
pub fn emit_with_surface(report: &Path, out: &Path, input: Option<&Path>) -> Result<Value> {
    emit_with_brain_plan(report, out, input, false, None)
}
pub fn emit_with_options(
    report: &Path,
    out: &Path,
    input: Option<&Path>,
    openable_doors: bool,
) -> Result<Value> {
    emit_with_brain_plan(report, out, input, openable_doors, None)
}
pub fn emit_with_brain_plan(
    report: &Path,
    out: &Path,
    input: Option<&Path>,
    openable_doors: bool,
    brain_plan: Option<&Path>,
) -> Result<Value> {
    let parent = report
        .parent()
        .context("expected spatial/interpretation.json")?;
    let out_dir = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    ensure!(
        out.to_string_lossy().ends_with(".bp.toml")
            && parent.canonicalize()? == out_dir.canonicalize()?.join("spatial"),
        "write a new .bp.toml in the parent of spatial/ so evidence travels with it"
    );
    let _lock = lock(parent)?;
    let (obs, r) = load_evidence(report)?;
    ensure!(
        r.ready
            && !r
                .claims
                .iter()
                .any(|c| c.action == Action::PreserveUnknown && c.target == r.subject),
        "resolve the review before emitting detailed geometry"
    );
    let mut brain_receipt: Option<Value> = None;
    let brain_draft: Option<Draft> = if let Some(bp_path) = brain_plan {
        let obs_bytes = fs::read(parent.join("observations.json"))
            .context("reading spatial/observations.json to verify Brain plan source_digest")?;
        let obs_sha256 = sha256_hex(&obs_bytes);
        let interp_bytes = fs::read(report)
            .context("reading spatial/interpretation.json to verify Brain plan interpretation_digest")?;
        let interp_sha256 = sha256_hex(&interp_bytes);
        let raw_plan: Value = serde_json::from_slice(
            &fs::read(bp_path).with_context(|| format!("reading brain plan {}", bp_path.display()))?,
        )
        .context("parsing brain plan JSON")?;
        let plan_obj = raw_plan.get("component_plan").unwrap_or(&raw_plan);
        let ent_count = plan_obj.get("entities").and_then(Value::as_array).map_or(0, Vec::len);
        let rel_count = plan_obj.get("relations").and_then(Value::as_array).map_or(0, Vec::len);
        let op_count = plan_obj.get("openings").and_then(Value::as_array).map_or(0, Vec::len);
        let plan_mode = plan_obj.get("plan_mode").and_then(Value::as_str).unwrap_or("");
        let has_multiview_auto = r.automatic.is_some();
        // NEVER bypass native `survey(&obs, openable_doors)` on depth bundles or openable-door requests!
        // Preserves all measured walls, openings, and hinged doors while still verifying & attaching the Brain receipt.
        let preserve_native_survey =
            matches!(r.source, Source::Bundle) || openable_doors || plan_mode == "delta_overlays";
        if preserve_native_survey {
            let (_, mut receipt) = build_draft_from_brain_plan(
                plan_obj,
                &obs_sha256,
                Some(&r.revision),
                Some(&interp_sha256),
                r.width_mm,
            )?;
            receipt["mode"] = json!("native_survey_preserved_with_verified_plan");
            receipt["native_baseline_preserved"] = json!(true);
            receipt["openable_doors_preserved"] = json!(openable_doors);
            if receipt.get("binding_valid").and_then(Value::as_bool) == Some(true) {
                let mut rej: Vec<Value> = receipt
                    .get("rejected_ids")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                for id in receipt
                    .get("applied_ids")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default()
                {
                    rej.push(json!({"id": id, "reason": "preserved_native_survey_baseline"}));
                }
                receipt["applied_ids"] = json!([]);
                receipt["rejected_ids"] = json!(rej);
            }
            brain_receipt = Some(receipt);
            None
        } else if has_multiview_auto && ent_count <= 1 && rel_count == 0 && op_count == 0 {
            let (_, mut receipt) = build_draft_from_brain_plan(
                plan_obj,
                &obs_sha256,
                Some(&r.revision),
                Some(&interp_sha256),
                r.width_mm,
            )?;
            if receipt.get("binding_valid").and_then(Value::as_bool) == Some(true) {
                let rej: Vec<Value> = receipt
                    .get("applied_ids")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|id| json!({"id": id, "reason": "superseded_by_multiview_automatic_shape"}))
                    .collect();
                receipt["applied_ids"] = json!([]);
                receipt["rejected_ids"] = json!(rej);
            }
            brain_receipt = Some(receipt);
            None
        } else {
            let (maybe_draft, receipt) = build_draft_from_brain_plan(
                plan_obj,
                &obs_sha256,
                Some(&r.revision),
                Some(&interp_sha256),
                r.width_mm,
            )?;
            brain_receipt = Some(receipt);
            maybe_draft
        }
    } else {
        None
    };

    let d = if let Some(bd) = brain_draft {
        bd
    } else if let Some(a) = r.automatic.as_ref().and_then(|o| o.assembly.as_ref()) {
        ensure!(
            input.is_none(),
            "rolling assembly does not embed reference media"
        );
        super::rolling::draft(a, r.width_mm)?
    } else if let Some(m) = r.automatic.as_ref().and_then(|o| o.projection.as_ref()) {
        ensure!(
            input.is_none(),
            "RGB projection does not embed reference media"
        );
        super::tracked::draft(m, r.width_mm)?
    } else if let Some(s) = r.automatic.as_ref().and_then(|o| o.shape.as_ref()) {
        ensure!(
            input.is_none(),
            "general shape draft uses sampled palette finishes instead of embedded media"
        );
        shape_draft(s, r.width_mm)?
    } else {
        match r.source {
            Source::Image => still(&r, input.is_some())?,
            Source::Bundle => survey(&obs, openable_doors)?,
            Source::Video => {
                bail!("choose a tracked proposal before drafting from a clip, or supply registered depth")
            }
        }
    };
    let text = format!(
        r#"# Native BlueDraft spatial draft. Review-derived dimensions are inferred.
[meta]
name="{}"
category="set"
units="m"
[meta.budget]
max_tris=250000
max_draw_calls=512
max_materials=16
max_vram_mb=256
max_texel_density_ratio=2.5
min_decal_px_per_mm=0.5

[vars]
{}
[layout]
spatial_revision="{}"
merge_layers=true
lock_faces=true
resolution=1536
palette={{{}}}
solids="""
{}"""
{}
"#,
        r.subject, d.vars, r.revision, d.palette, d.solids, d.tracks
    );
    let spec: BlueprintSpec = toml::from_str(&text)?;
    let solved = solve_blueprint(&spec)?;
    ensure!(solved.passed, "draft failed native constraints");
    let mut seen_solved_ids: HashSet<&str> = HashSet::new();
    let mut dup_solved_ids: Vec<String> = Vec::new();
    for p in &solved.parts {
        if !seen_solved_ids.insert(p.id.as_str()) && !dup_solved_ids.iter().any(|x| x == &p.id) {
            dup_solved_ids.push(p.id.clone());
        }
    }
    ensure!(
        dup_solved_ids.is_empty(),
        "draft failed unique solved part ID check: {}",
        dup_solved_ids.join(", ")
    );
    if let Some(ref mut receipt) = brain_receipt {
        receipt["unique_solved_ids"] = json!(true);
        receipt["solved_part_count"] = json!(solved.parts.len());
    }
    let mut entries = if let Some(src) = input {
        super::surface::material(&r, &spec, src)?
    } else {
        vec![]
    };
    entries.push((
        out.file_name().context("missing blueprint name")?.into(),
        text.into_bytes(),
    ));
    super::surface::save(out_dir, entries)?;
    let mut out_val = json!({
        "output": out,
        "revision": r.revision,
        "scale": r.scale,
        "solids": d.links.len(),
        "clipped_runs": d.cuts,
        "supports": d.links
    });
    if let Some(receipt) = brain_receipt {
        out_val["brain_receipt"] = receipt;
    }
    Ok(out_val)
}
