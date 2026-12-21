use crate::mesh::{extract_z_stations, load_any_meshes, Aabb};
use crate::schema::{
    BlueprintSpec, ConstraintSpec, EnvelopeSpec, ExprOrNum, MaterialClass, MetaSpec, PartRole,
    PartSpec, Provenance, ShapeKind, Units, VarDetail, VarInput,
};
use anyhow::{bail, Context, Result};
use image::{GenericImageView, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedFeature {
    pub kind: String,
    pub label: String,
    /// Center `(x, y)` in blueprint units (origin at horizontal center `x = 0`, bottom `y = 0`).
    pub center: [f64; 2],
    /// Bounding size `(w, h)` in blueprint units.
    pub size: [f64; 2],
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceProfile {
    /// Only explicitly supplied axes establish scale. Legacy 2D traces
    /// lack this information and must be treated as relative.
    #[serde(default)]
    pub width_anchored: bool,
    #[serde(default)]
    pub height_anchored: bool,
    pub source_path: String,
    pub source_kind: String,
    #[serde(default = "default_view_front")]
    pub view: String,
    pub units: Units,
    pub width: f64,
    pub height: f64,
    pub depth: Option<f64>,
    pub aspect_w_over_h: f64,
    pub estimated_corner_radius: f64,
    pub estimated_top_corner_radius: f64,
    pub estimated_bottom_corner_radius: f64,
    pub parting_seam_y: Option<f64>,
    pub parting_seam_ratio: Option<f64>,
    pub upper_zone_hex: Option<String>,
    pub lower_zone_hex: Option<String>,
    pub features: Vec<DetectedFeature>,
    pub loft_stations: Vec<[f64; 4]>,
    /// Simplified smooth CCW 2D outer silhouette contour in blueprint units (`x` centered at 0, `y` from `0..height`).
    #[serde(default)]
    pub contour_pts: Vec<[f64; 2]>,
    pub image_bbox_px: Option<[u32; 4]>,
}

fn default_view_front() -> String {
    "front".to_string()
}

/// Trace a 2D reference image (concept photo or orthographic elevation) into exact blueprint units.
pub fn trace_image(
    path: &Path,
    units: Units,
    view: &str,
    anchor_width: Option<f64>,
    anchor_height: Option<f64>,
    assumed_depth: Option<f64>,
    extract_contour: bool,
    debug_png_out: Option<&Path>,
) -> Result<ReferenceProfile> {
    for length in [anchor_width, anchor_height, assumed_depth]
        .into_iter()
        .flatten()
    {
        if !length.is_finite() || length <= 0. {
            bail!("dimensions must be positive and finite");
        }
    }
    let img = image::open(path).with_context(|| format!("failed to open image {:?}", path))?;
    let (w, h) = img.dimensions();
    if w < 16 || h < 16 {
        bail!("reference image too small ({w}x{h})");
    }
    let rgba = img.to_rgba8();

    // Estimate background RGB from border pixels
    let (bg_r, bg_g, bg_b) = estimate_border_rgb(&rgba);

    // Foreground mask: alpha > 32 AND color distance from border background > threshold
    let mut mask = vec![false; (w * h) as usize];
    let mut min_x = w;
    let mut max_x = 0u32;
    let mut min_y = h;
    let mut max_y = 0u32;

    for y in 0..h {
        for x in 0..w {
            let p = rgba.get_pixel(x, y);
            let is_fg = if p[3] < 40 {
                false
            } else {
                let dr = p[0] as f64 - bg_r;
                let dg = p[1] as f64 - bg_g;
                let db = p[2] as f64 - bg_b;
                (dr * dr + dg * dg + db * db).sqrt() > 26.0
            };
            if is_fg {
                mask[(y * w + x) as usize] = true;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }

    if min_x >= max_x || min_y >= max_y {
        bail!("could not segment foreground object from {:?}", path);
    }

    // Refine bounding box to ignore tiny 1-2px noise specks (require >= 2% row/col fill)
    let raw_w = (max_x - min_x + 1) as f64;
    let raw_h = (max_y - min_y + 1) as f64;
    let mut x0 = min_x;
    let mut x1 = max_x;
    let mut y0 = min_y;
    let mut y1 = max_y;
    for y in min_y..=max_y {
        let cnt = (min_x..=max_x)
            .filter(|&x| mask[(y * w + x) as usize])
            .count();
        if cnt as f64 >= raw_w * 0.05 {
            y0 = y;
            break;
        }
    }
    for y in (min_y..=max_y).rev() {
        let cnt = (min_x..=max_x)
            .filter(|&x| mask[(y * w + x) as usize])
            .count();
        if cnt as f64 >= raw_w * 0.05 {
            y1 = y;
            break;
        }
    }
    for x in min_x..=max_x {
        let cnt = (y0..=y1).filter(|&y| mask[(y * w + x) as usize]).count();
        if cnt as f64 >= raw_h * 0.05 {
            x0 = x;
            break;
        }
    }
    for x in (min_x..=max_x).rev() {
        let cnt = (y0..=y1).filter(|&y| mask[(y * w + x) as usize]).count();
        if cnt as f64 >= raw_h * 0.05 {
            x1 = x;
            break;
        }
    }

    let bbox_w_px = (x1 - x0 + 1) as f64;
    let bbox_h_px = (y1 - y0 + 1) as f64;
    let aspect = bbox_w_px / bbox_h_px;

    let (width_u, height_u) = match (anchor_width, anchor_height) {
        (Some(aw), Some(ah)) => (aw, ah),
        (Some(aw), None) => (aw, aw / aspect),
        (None, Some(ah)) => (ah * aspect, ah),
        (None, None) => (64.0, 64.0 / aspect),
    };
    let units_per_px_x = width_u / bbox_w_px;
    let units_per_px_y = height_u / bbox_h_px;
    let units_per_px = 0.5 * (units_per_px_x + units_per_px_y);

    // Measure corner radii via 45-degree diagonal distance from bbox corners to foreground mask:
    // For a circle of radius R inscribed in a corner, diagonal distance d = R * (sqrt(2) - 1) => R = d / 0.41421356
    let diag_inset = |cx: u32, cy: u32, dx: i32, dy: i32| -> f64 {
        let max_steps = (bbox_w_px.min(bbox_h_px) * 0.45) as i32;
        for step in 0..max_steps {
            let px = cx as i32 + dx * step;
            let py = cy as i32 + dy * step;
            if px >= 0
                && px < w as i32
                && py >= 0
                && py < h as i32
                && mask[(py as u32 * w + px as u32) as usize]
            {
                let dist_px = (step as f64) * std::f64::consts::SQRT_2;
                return (dist_px / (std::f64::consts::SQRT_2 - 1.0)) * units_per_px;
            }
        }
        0.0
    };
    let r_tl = diag_inset(x0, y0, 1, 1);
    let r_tr = diag_inset(x1, y0, -1, 1);
    let r_bl = diag_inset(x0, y1, 1, -1);
    let r_br = diag_inset(x1, y1, -1, -1);
    let top_r = 0.5 * (r_tl + r_tr);
    let bot_r = 0.5 * (r_bl + r_br);
    let avg_r = 0.5 * (top_r + bot_r);

    // Detect horizontal parting seam: row inside middle 18%..82% height with strongest vertical luminance gradient across object width
    let mut best_seam_row: Option<u32> = None;
    let mut best_seam_score = 0.0_f64;
    let y_start = y0 + (bbox_h_px * 0.18) as u32;
    let y_end = y0 + (bbox_h_px * 0.82) as u32;
    let x_margin = (bbox_w_px * 0.12) as u32;

    for y in y_start..=y_end {
        if y < 3 || y + 3 >= h {
            continue;
        }
        let mut grad_sum = 0.0;
        let mut step_sum = 0.0;
        let mut count = 0usize;
        for x in (x0 + x_margin)..=(x1.saturating_sub(x_margin)) {
            if !mask[(y * w + x) as usize] {
                continue;
            }
            let p_up = rgba.get_pixel(x, y - 3);
            let p_dn = rgba.get_pixel(x, y + 3);
            let p_mid = rgba.get_pixel(x, y);
            let l_up = luma(p_up[0], p_up[1], p_up[2]);
            let l_dn = luma(p_dn[0], p_dn[1], p_dn[2]);
            let l_mid = luma(p_mid[0], p_mid[1], p_mid[2]);
            // Dark groove OR strong material transition
            let groove = ((l_up + l_dn) * 0.5 - l_mid).max(0.0);
            let step = (l_dn - l_up).abs();
            grad_sum += groove * 1.4 + step;
            step_sum += step;
            count += 1;
        }
        if count as f64 > bbox_w_px * 0.4 {
            let score = grad_sum / count as f64;
            if score > best_seam_score && (score > 16.0 || step_sum / count as f64 > 14.0) {
                best_seam_score = score;
                best_seam_row = Some(y);
            }
        }
    }

    let (parting_seam_y, parting_seam_ratio, upper_hex, lower_hex) = if let Some(sy) = best_seam_row
    {
        let ratio = (y1 as f64 - sy as f64) / bbox_h_px;
        let y_u = ratio * height_u;
        let up_rgb = sample_zone_median(
            &rgba,
            &mask,
            w,
            x0 + x_margin,
            x1 - x_margin,
            y0 + 6,
            sy.saturating_sub(6),
        );
        let lo_rgb = sample_zone_median(
            &rgba,
            &mask,
            w,
            x0 + x_margin,
            x1 - x_margin,
            sy + 6,
            y1.saturating_sub(6),
        );
        (
            Some(y_u),
            Some(ratio),
            Some(format!(
                "#{:02x}{:02x}{:02x}",
                up_rgb[0], up_rgb[1], up_rgb[2]
            )),
            Some(format!(
                "#{:02x}{:02x}{:02x}",
                lo_rgb[0], lo_rgb[1], lo_rgb[2]
            )),
        )
    } else {
        let mid_rgb = sample_zone_median(
            &rgba,
            &mask,
            w,
            x0 + x_margin,
            x1 - x_margin,
            y0 + 6,
            y1.saturating_sub(6),
        );
        (
            None,
            None,
            None,
            Some(format!(
                "#{:02x}{:02x}{:02x}",
                mid_rgb[0], mid_rgb[1], mid_rgb[2]
            )),
        )
    };

    // Detect localized interior features:
    // 1. High-brightness / saturated region (unverified geometric highlight; never assumed to be an LED)
    // 2. Centered seam scoop / thumb notch along parting seam
    let mut features = Vec::new();
    let cx_px = 0.5 * (x0 as f64 + x1 as f64);

    if let Some(region) = detect_bright_region(
        &rgba,
        &mask,
        w,
        x0,
        y0,
        x1,
        y1,
        cx_px,
        units_per_px_x,
        units_per_px_y,
    ) {
        features.push(region);
    }
    if let Some(sy) = best_seam_row {
        if let Some(scoop) = detect_seam_scoop(
            &rgba,
            w,
            x0,
            x1,
            sy,
            y1,
            cx_px,
            units_per_px_x,
            units_per_px_y,
        ) {
            features.push(scoop);
        }
    }

    if let Some(out_path) = debug_png_out {
        write_trace_overlay(
            &rgba,
            &mask,
            x0,
            y0,
            x1,
            y1,
            best_seam_row,
            &features,
            cx_px,
            units_per_px_x,
            units_per_px_y,
            out_path,
        )?;
    }

    let contour_pts = if extract_contour {
        extract_smooth_contour_ccw(
            &mask,
            w,
            h,
            x0,
            y0,
            x1,
            y1,
            cx_px,
            units_per_px_x,
            units_per_px_y,
        )
    } else {
        Vec::new()
    };

    Ok(ReferenceProfile {
        source_path: path.display().to_string(),
        width_anchored: anchor_width.is_some(),
        height_anchored: anchor_height.is_some(),
        source_kind: "image_2d".to_string(),
        view: view.to_ascii_lowercase(),
        units,
        width: round3(width_u),
        height: round3(height_u),
        depth: assumed_depth.map(round3),
        aspect_w_over_h: round3(aspect),
        estimated_corner_radius: round3(avg_r),
        estimated_top_corner_radius: round3(top_r),
        estimated_bottom_corner_radius: round3(bot_r),
        parting_seam_y: parting_seam_y.map(round3),
        parting_seam_ratio: parting_seam_ratio.map(round3),
        upper_zone_hex: upper_hex,
        lower_zone_hex: lower_hex,
        features,
        loft_stations: Vec::new(),
        contour_pts,
        image_bbox_px: Some([x0, y0, x1, y1]),
    })
}

/// Trace a 3D reference mesh (`.glb`, `.obj`, `.pie`) into exact blueprint envelope & cross-section stations.
pub fn trace_mesh(path: &Path, units: Units, slices: usize) -> Result<ReferenceProfile> {
    let scale_from_m = 1.0 / units.to_meters();
    let meshes = load_any_meshes(path, scale_from_m)?;
    let mut aabb = Aabb::empty();
    for m in &meshes {
        aabb.expand_aabb(&m.aabb);
    }
    if !aabb.is_valid() {
        bail!("reference mesh {:?} has empty geometry", path);
    }
    let sz = aabb.size();
    let stations = extract_z_stations(&meshes, slices.max(5));
    Ok(ReferenceProfile {
        source_path: path.display().to_string(),
        width_anchored: true,
        height_anchored: true,
        source_kind: "mesh_3d".to_string(),
        view: "mesh_3d".to_string(),
        units,
        width: round3(sz.x),
        height: round3(sz.y),
        depth: Some(round3(sz.z)),
        aspect_w_over_h: round3(sz.x / sz.y.max(1e-6)),
        estimated_corner_radius: round3(sz.x.min(sz.y) * 0.08),
        estimated_top_corner_radius: round3(sz.x.min(sz.y) * 0.08),
        estimated_bottom_corner_radius: round3(sz.x.min(sz.y) * 0.08),
        parting_seam_y: None,
        parting_seam_ratio: None,
        upper_zone_hex: None,
        lower_zone_hex: None,
        features: Vec::new(),
        loft_stations: stations,
        contour_pts: Vec::new(),
        image_bbox_px: None,
    })
}

/// Generate a starter `BlueprintSpec` skeleton from a `ReferenceProfile`.
pub fn starter_blueprint_from_profile(name: &str, profile: &ReferenceProfile) -> BlueprintSpec {
    let mesh = profile.source_kind == "mesh_3d";
    let provenance = |supported| {
        if supported {
            Provenance::Measured
        } else {
            Provenance::Inferred
        }
    };
    let depth = profile
        .depth
        .unwrap_or_else(|| round3(profile.height * 0.54));
    let wall = match profile.units {
        Units::Mm => 1.6,
        Units::Cm => 0.16,
        Units::M => 0.03,
    };
    let mut vars = BTreeMap::new();
    vars.insert(
        "W".to_string(),
        VarInput::Detailed(VarDetail {
            expr: Some(format!("{}", profile.width)),
            initial: None,
            min: None,
            max: None,
            provenance: provenance(mesh || profile.width_anchored),
            note: Some("Outer width traced from reference".to_string()),
        }),
    );
    vars.insert(
        "H".to_string(),
        VarInput::Detailed(VarDetail {
            expr: Some(format!("{}", profile.height)),
            initial: None,
            min: None,
            max: None,
            provenance: provenance(mesh || profile.height_anchored),
            note: Some("Outer height traced from reference".to_string()),
        }),
    );
    vars.insert(
        "D".to_string(),
        VarInput::Detailed(VarDetail {
            expr: Some(format!("{depth}")),
            initial: None,
            min: None,
            max: None,
            provenance: if mesh && profile.depth.is_some() {
                Provenance::Measured
            } else {
                Provenance::Inferred
            },
            note: Some("Outer depth".to_string()),
        }),
    );
    vars.insert(
        "wall_t".to_string(),
        VarInput::Detailed(VarDetail {
            expr: Some(format!("{wall}")),
            initial: None,
            min: None,
            max: None,
            provenance: Provenance::Inferred,
            note: Some("Structural shell wall thickness".to_string()),
        }),
    );
    vars.insert(
        "corner_r".to_string(),
        VarInput::Detailed(VarDetail {
            expr: Some(format!("{}", profile.estimated_corner_radius)),
            initial: None,
            min: None,
            max: None,
            provenance: Provenance::Inferred,
            note: Some("Outer corner fillet radius".to_string()),
        }),
    );

    let mut parts = Vec::new();
    if let Some(py) = profile.parting_seam_y {
        vars.insert(
            "parting_y".to_string(),
            VarInput::Detailed(VarDetail {
                expr: Some(format!("{py}")),
                initial: None,
                min: None,
                max: None,
                provenance: Provenance::Inferred,
                note: Some("Detected horizontal parting seam height".to_string()),
            }),
        );
        parts.push(PartSpec {
            id: "lower_shell".to_string(),
            label: "Lower Body Shell".to_string(),
            role: PartRole::ShellOuter,
            layer: "base".to_string(),
            detail_level: crate::schema::DetailLevel::Shell,
            sub_blueprint: None,
            sub_glb: None,
            ecad_source: None,
            mount_port: None,
            mirror_axis: None,
            standard: None,
            shape: ShapeKind::RoundedBox,
            pos: [
                ExprOrNum::Num(0.0),
                ExprOrNum::Expr("parting_y / 2".to_string()),
                ExprOrNum::Num(0.0),
            ],
            size: Some([
                ExprOrNum::Expr("W".to_string()),
                ExprOrNum::Expr("parting_y".to_string()),
                ExprOrNum::Expr("D".to_string()),
            ]),
            corner_radius: Some(ExprOrNum::Expr("corner_r".to_string())),
            rot_deg: [0.0; 3],
            material_class: Some(MaterialClass::AnodizedMetal),
            color: profile.lower_zone_hex.clone(),
            density_g_cm3: Some(1.35),
            fill_factor: Some(0.28),
            explode_vec: [0.0, -10.0, 0.0],
            parent: None,
            mesh_patterns: vec!["lower_shell*".to_string()],
            provenance: Provenance::Inferred,
            inside_envelope: Some(false),
            min_bevel: Some(0.5),
        });
        parts.push(PartSpec {
            id: "upper_lid".to_string(),
            label: "Upper Clamshell Lid".to_string(),
            role: PartRole::ShellLid,
            layer: "lid".to_string(),
            detail_level: crate::schema::DetailLevel::Shell,
            sub_blueprint: None,
            sub_glb: None,
            ecad_source: None,
            mount_port: None,
            mirror_axis: None,
            standard: None,
            shape: ShapeKind::RoundedBox,
            pos: [
                ExprOrNum::Num(0.0),
                ExprOrNum::Expr("parting_y + (H - parting_y) / 2".to_string()),
                ExprOrNum::Num(0.0),
            ],
            size: Some([
                ExprOrNum::Expr("W".to_string()),
                ExprOrNum::Expr("H - parting_y - 0.3".to_string()),
                ExprOrNum::Expr("D".to_string()),
            ]),
            corner_radius: Some(ExprOrNum::Expr("corner_r".to_string())),
            rot_deg: [0.0; 3],
            material_class: Some(MaterialClass::MattePolymer),
            color: profile.upper_zone_hex.clone(),
            density_g_cm3: Some(1.35),
            fill_factor: Some(0.24),
            explode_vec: [0.0, 18.0, 0.0],
            parent: None,
            mesh_patterns: vec!["upper_lid*".to_string()],
            provenance: Provenance::Inferred,
            inside_envelope: Some(false),
            min_bevel: Some(0.5),
        });
    } else {
        parts.push(PartSpec {
            id: "main_shell".to_string(),
            label: "Main Outer Shell".to_string(),
            role: PartRole::ShellOuter,
            layer: "main".to_string(),
            detail_level: crate::schema::DetailLevel::Shell,
            sub_blueprint: None,
            sub_glb: None,
            ecad_source: None,
            mount_port: None,
            mirror_axis: None,
            standard: None,
            shape: ShapeKind::RoundedBox,
            pos: [
                ExprOrNum::Num(0.0),
                ExprOrNum::Expr("H / 2".to_string()),
                ExprOrNum::Num(0.0),
            ],
            size: Some([
                ExprOrNum::Expr("W".to_string()),
                ExprOrNum::Expr("H".to_string()),
                ExprOrNum::Expr("D".to_string()),
            ]),
            corner_radius: Some(ExprOrNum::Expr("corner_r".to_string())),
            rot_deg: [0.0; 3],
            material_class: Some(MaterialClass::AnodizedMetal),
            color: profile.lower_zone_hex.clone(),
            density_g_cm3: Some(1.5),
            fill_factor: Some(0.3),
            explode_vec: [0.0, 0.0, 0.0],
            parent: None,
            mesh_patterns: vec!["*shell*".to_string()],
            provenance: Provenance::Inferred,
            inside_envelope: Some(false),
            min_bevel: Some(0.5),
        });
    }

    BlueprintSpec {
        meta: MetaSpec {
            name: name.to_string(),
            category: "product".to_string(),
            units: profile.units,
            description: format!("Traced starter blueprint from {}", profile.source_path),
            budget: Default::default(),
            evidence: None,
        },
        envelope: EnvelopeSpec {
            implicit: false,
            source: Some(profile.source_path.clone()),
            shape: if profile.loft_stations.is_empty() {
                "rounded_box".to_string()
            } else {
                "loft".to_string()
            },
            width: ExprOrNum::Expr("W".to_string()),
            height: ExprOrNum::Expr("H".to_string()),
            depth: ExprOrNum::Expr("D".to_string()),
            corner_radius: ExprOrNum::Expr("corner_r".to_string()),
            wall_thickness: ExprOrNum::Expr("wall_t".to_string()),
            parting_y: profile
                .parting_seam_y
                .map(|_| ExprOrNum::Expr("parting_y".to_string())),
            origin: [
                ExprOrNum::Num(0.0),
                ExprOrNum::Num(0.0),
                ExprOrNum::Num(0.0),
            ],
            loft_stations: profile.loft_stations.clone(),
            parent_blueprint: None,
            parent_part_id: None,
        },
        vars,
        ports: Vec::new(),
        parts,
        joints: Vec::new(),
        sequences: Vec::new(),
        constraints: vec![ConstraintSpec::Grounded {
            part: if profile.parting_seam_y.is_some() {
                "lower_shell".to_string()
            } else {
                "main_shell".to_string()
            },
            tolerance: 0.05,
        }],
        material_rules: Vec::new(),
        contours: if profile.contour_pts.is_empty() {
            BTreeMap::new()
        } else {
            let mut m = BTreeMap::new();
            m.insert(profile.view.clone(), profile.contour_pts.clone());
            m
        },
        sketches: Vec::new(),
        sim: None,
        build: None,
        lighting: None,
        landmarks: Vec::new(),
        zones: Vec::new(),
        coat: None,
        layout: None,
        mechanics: None,
    }
}

/// Extract clean simplified CCW outer silhouette polygon from a binary foreground mask
/// using Moore-Neighbor boundary tracing + Ramer-Douglas-Peucker simplification.
#[allow(clippy::too_many_arguments)]
fn extract_smooth_contour_ccw(
    mask: &[bool],
    w: u32,
    h: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    cx_px: f64,
    upx: f64,
    upy: f64,
) -> Vec<[f64; 2]> {
    let wi = w as i32;
    let hi = h as i32;
    let is_fg = |x: i32, y: i32| -> bool {
        x >= 0 && y >= 0 && x < wi && y < hi && mask[(y as u32 * w + x as u32) as usize]
    };

    // Find start pixel: first foreground pixel scanning top-to-bottom, left-to-right inside bbox
    let mut start: Option<(i32, i32)> = None;
    'outer: for y in y0..=y1 {
        for x in x0..=x1 {
            if is_fg(x as i32, y as i32) {
                start = Some((x as i32, y as i32));
                break 'outer;
            }
        }
    }
    let Some(start_pt) = start else {
        return Vec::new();
    };

    // 8-connected clockwise offsets starting from West (-1, 0)
    const DIRS: [(i32, i32); 8] = [
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
    ];

    let mut raw: Vec<[f64; 2]> = Vec::new();
    let mut cur = start_pt;
    let mut back_dir = 0usize; // entered from west (0)
    let max_steps = ((w + h) * 8) as usize;

    for _ in 0..max_steps {
        raw.push([cur.0 as f64, cur.1 as f64]);
        let mut found = None;
        for step in 1..=8 {
            let d = (back_dir + step) % 8;
            let nx = cur.0 + DIRS[d].0;
            let ny = cur.1 + DIRS[d].1;
            if is_fg(nx, ny) {
                // Backtrack neighbor is previous direction in CW ring
                let prev_d = (d + 7) % 8;
                let bx = cur.0 + DIRS[prev_d].0;
                let by = cur.1 + DIRS[prev_d].1;
                // Find index of (bx - nx, by - ny) in DIRS
                let rel = (bx - nx, by - ny);
                let new_back = DIRS.iter().position(|&o| o == rel).unwrap_or(0);
                found = Some(((nx, ny), new_back));
                break;
            }
        }
        let Some((next_pt, next_back)) = found else {
            break;
        };
        if next_pt == start_pt && raw.len() > 8 {
            break;
        }
        cur = next_pt;
        back_dir = next_back;
    }

    if raw.len() < 6 {
        return Vec::new();
    }

    // Simplify closed polygon via RDP (tolerance ~0.45% of max bbox span)
    let bbox_span = ((x1 - x0 + 1).max(y1 - y0 + 1)) as f64;
    let eps = (bbox_span * 0.0045).max(1.2);
    let simp = rdp_closed(&raw, eps);

    // Convert from pixel coords to blueprint units (X centered at 0, Y = 0 at bottom y1)
    let mut pts: Vec<[f64; 2]> = simp
        .into_iter()
        .map(|p| {
            [
                round3((p[0] - cx_px) * upx),
                round3((y1 as f64 - p[1]) * upy),
            ]
        })
        .collect();

    // Ensure CCW winding (positive signed area)
    let mut area2 = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    if area2 < 0.0 {
        pts.reverse();
    }
    pts
}

fn rdp_closed(pts: &[[f64; 2]], eps: f64) -> Vec<[f64; 2]> {
    if pts.len() <= 4 {
        return pts.to_vec();
    }
    // Split closed loop at the vertex farthest from pts[0]
    let p0 = pts[0];
    let mut far_idx = 1usize;
    let mut far_d2 = -1.0_f64;
    for (i, p) in pts.iter().enumerate().skip(1) {
        let d2 = (p[0] - p0[0]).powi(2) + (p[1] - p0[1]).powi(2);
        if d2 > far_d2 {
            far_d2 = d2;
            far_idx = i;
        }
    }
    let mut a = rdp_open(&pts[0..=far_idx], eps);
    let mut tail = pts[far_idx..].to_vec();
    tail.push(pts[0]);
    let b = rdp_open(&tail, eps);
    a.pop();
    a.extend(b.into_iter().take(usize::MAX));
    if a.len() > 2 {
        let first = a[0];
        let last = *a.last().unwrap();
        if (first[0] - last[0]).hypot(first[1] - last[1]) < 1e-6 {
            a.pop();
        }
    }
    a
}

fn rdp_open(pts: &[[f64; 2]], eps: f64) -> Vec<[f64; 2]> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let a = pts[0];
    let b = *pts.last().unwrap();
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy).max(1e-9);

    let mut max_d = -1.0_f64;
    let mut max_i = 0usize;
    for (i, p) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
        let d = ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / len;
        if d > max_d {
            max_d = d;
            max_i = i;
        }
    }
    if max_d > eps {
        let mut left = rdp_open(&pts[0..=max_i], eps);
        let right = rdp_open(&pts[max_i..], eps);
        left.pop();
        left.extend(right);
        left
    } else {
        vec![a, b]
    }
}

fn estimate_border_rgb(rgba: &image::RgbaImage) -> (f64, f64, f64) {
    let (w, h) = rgba.dimensions();
    let mut r_sum = 0.0;
    let mut g_sum = 0.0;
    let mut b_sum = 0.0;
    let mut n = 0.0;
    for x in 0..w {
        for &y in &[0, 1, h - 2, h - 1] {
            let p = rgba.get_pixel(x, y);
            r_sum += p[0] as f64;
            g_sum += p[1] as f64;
            b_sum += p[2] as f64;
            n += 1.0;
        }
    }
    for y in 0..h {
        for &x in &[0, 1, w - 2, w - 1] {
            let p = rgba.get_pixel(x, y);
            r_sum += p[0] as f64;
            g_sum += p[1] as f64;
            b_sum += p[2] as f64;
            n += 1.0;
        }
    }
    (r_sum / n, g_sum / n, b_sum / n)
}

fn luma(r: u8, g: u8, b: u8) -> f64 {
    0.299 * r as f64 + 0.587 * g as f64 + 0.114 * b as f64
}

fn sample_zone_median(
    rgba: &image::RgbaImage,
    mask: &[bool],
    w: u32,
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
) -> [u8; 3] {
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    for y in (y0..=y1).step_by(3) {
        for x in (x0..=x1).step_by(3) {
            if mask[(y * w + x) as usize] {
                let p = rgba.get_pixel(x, y);
                rs.push(p[0]);
                gs.push(p[1]);
                bs.push(p[2]);
            }
        }
    }
    if rs.is_empty() {
        return [128, 128, 128];
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    [rs[mid], gs[mid], bs[mid]]
}

fn detect_bright_region(
    rgba: &image::RgbaImage,
    mask: &[bool],
    w: u32,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    cx_px: f64,
    upx: f64,
    upy: f64,
) -> Option<DetectedFeature> {
    // Look for bright colored pixels inside inner 70% of object; report strictly as
    // an unverified bright region without assuming emissive LED identity or confidence.
    let pad_x = ((x1 - x0) as f64 * 0.15) as u32;
    let pad_y = ((y1 - y0) as f64 * 0.12) as u32;
    let mut lx0 = x1;
    let mut lx1 = x0;
    let mut ly0 = y1;
    let mut ly1 = y0;
    let mut count = 0usize;

    for y in (y0 + pad_y)..=(y1.saturating_sub(pad_y)) {
        for x in (x0 + pad_x)..=(x1.saturating_sub(pad_x)) {
            if !mask[(y * w + x) as usize] {
                continue;
            }
            let p = rgba.get_pixel(x, y);
            let l = luma(p[0], p[1], p[2]);
            let max_c = p[0].max(p[1]).max(p[2]) as f64;
            let min_c = p[0].min(p[1]).min(p[2]) as f64;
            let sat = if max_c > 1.0 {
                (max_c - min_c) / max_c
            } else {
                0.0
            };
            if l > 218.0 && sat > 0.16 {
                lx0 = lx0.min(x);
                lx1 = lx1.max(x);
                ly0 = ly0.min(y);
                ly1 = ly1.max(y);
                count += 1;
            }
        }
    }
    if count >= 12 && lx1 > lx0 && ly1 > ly0 {
        let bw = (lx1 - lx0 + 1) as f64 * upx;
        let bh = (ly1 - ly0 + 1) as f64 * upy;
        let fcx = (0.5 * (lx0 as f64 + lx1 as f64) - cx_px) * upx;
        let fcy = (y1 as f64 - 0.5 * (ly0 as f64 + ly1 as f64)) * upy;
        Some(DetectedFeature {
            kind: "bright_region".to_string(),
            label: "Unverified Bright Region".to_string(),
            center: [round3(fcx), round3(fcy)],
            size: [round3(bw), round3(bh)],
            confidence: 0.0,
        })
    } else {
        None
    }
}

fn detect_seam_scoop(
    rgba: &image::RgbaImage,
    _w: u32,
    x0: u32,
    x1: u32,
    seam_y: u32,
    y1: u32,
    cx_px: f64,
    upx: f64,
    upy: f64,
) -> Option<DetectedFeature> {
    // Wide, shallow references may have fewer rows than the width-based
    // sampling band. The baseline must stay on both sides of the seam.
    let desired = ((x1 - x0) as f64 * 0.04).max(4.0) as u32;
    let band = desired
        .min(seam_y)
        .min(rgba.height().checked_sub(seam_y + 1)?);
    if band < 2 {
        return None;
    }
    let margin = ((x1 - x0) as f64 * 0.16) as u32;
    let mut sx0 = x1;
    let mut sx1 = x0;
    let mut sy0 = seam_y + band;
    let mut sy1 = seam_y.saturating_sub(band);
    let mut hits = 0usize;

    // Reference baseline just outside center band
    let ref_x_l = x0 + margin;
    let ref_x_r = x1.saturating_sub(margin);
    let ref_up = 0.5
        * (luma(
            rgba.get_pixel(ref_x_l, seam_y - band)[0],
            rgba.get_pixel(ref_x_l, seam_y - band)[1],
            rgba.get_pixel(ref_x_l, seam_y - band)[2],
        ) + luma(
            rgba.get_pixel(ref_x_r, seam_y - band)[0],
            rgba.get_pixel(ref_x_r, seam_y - band)[1],
            rgba.get_pixel(ref_x_r, seam_y - band)[2],
        ));
    let ref_dn = 0.5
        * (luma(
            rgba.get_pixel(ref_x_l, seam_y + band)[0],
            rgba.get_pixel(ref_x_l, seam_y + band)[1],
            rgba.get_pixel(ref_x_l, seam_y + band)[2],
        ) + luma(
            rgba.get_pixel(ref_x_r, seam_y + band)[0],
            rgba.get_pixel(ref_x_r, seam_y + band)[1],
            rgba.get_pixel(ref_x_r, seam_y + band)[2],
        ));

    for x in (x0 + margin)..=(x1.saturating_sub(margin)) {
        for y in (seam_y - band)..=(seam_y + band) {
            let p = rgba.get_pixel(x, y);
            let l = luma(p[0], p[1], p[2]);
            let base = if y < seam_y { ref_up } else { ref_dn };
            if (l - base).abs() > 20.0 && (y as i32 - seam_y as i32).abs() >= 2 {
                sx0 = sx0.min(x);
                sx1 = sx1.max(x);
                sy0 = sy0.min(y);
                sy1 = sy1.max(y);
                hits += 1;
            }
        }
    }
    if hits > 40 && sx1 > sx0 && sy1 > sy0 {
        let bw = (sx1 - sx0 + 1) as f64 * upx;
        let bh = (sy1 - sy0 + 1) as f64 * upy;
        let fcx = (0.5 * (sx0 as f64 + sx1 as f64) - cx_px) * upx;
        let fcy = (y1 as f64 - 0.5 * (sy0 as f64 + sy1 as f64)) * upy;
        Some(DetectedFeature {
            kind: "thumb_scoop".to_string(),
            label: "Front Seam Thumb Scoop".to_string(),
            center: [round3(fcx), round3(fcy)],
            size: [round3(bw), round3(bh)],
            confidence: 0.85,
        })
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn write_trace_overlay(
    rgba: &image::RgbaImage,
    mask: &[bool],
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    seam_row: Option<u32>,
    features: &[DetectedFeature],
    cx_px: f64,
    upx: f64,
    upy: f64,
    out_path: &Path,
) -> Result<()> {
    let (w, h) = rgba.dimensions();
    let mut out = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let p = rgba.get_pixel(x, y);
            out.put_pixel(x, y, Rgb([p[0], p[1], p[2]]));
        }
    }
    // Draw silhouette outline in electric cyan
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            if mask[(y * w + x) as usize]
                && (!mask[((y - 1) * w + x) as usize]
                    || !mask[((y + 1) * w + x) as usize]
                    || !mask[(y * w + (x - 1)) as usize]
                    || !mask[(y * w + (x + 1)) as usize])
            {
                out.put_pixel(x, y, Rgb([0, 210, 255]));
            }
        }
    }
    // Draw bounding box in blue
    draw_rect(&mut out, x0, y0, x1, y1, Rgb([30, 120, 255]));
    // Draw parting seam in orange
    if let Some(sy) = seam_row {
        for x in x0..=x1 {
            for dy in 0..2 {
                if sy + dy < h {
                    out.put_pixel(x, sy + dy, Rgb([255, 140, 0]));
                }
            }
        }
    }
    // Draw detected features in magenta
    for f in features {
        let fcx = cx_px + f.center[0] / upx;
        let fcy = y1 as f64 - f.center[1] / upy;
        let fw = f.size[0] / upx;
        let fh = f.size[1] / upy;
        let fx0 = (fcx - fw * 0.5).max(0.0) as u32;
        let fx1 = (fcx + fw * 0.5).min((w - 1) as f64) as u32;
        let fy0 = (fcy - fh * 0.5).max(0.0) as u32;
        let fy1 = (fcy + fh * 0.5).min((h - 1) as f64) as u32;
        draw_rect(&mut out, fx0, fy0, fx1, fy1, Rgb([255, 30, 180]));
    }
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    out.save(out_path)
        .with_context(|| format!("failed to write trace overlay {:?}", out_path))?;
    Ok(())
}

fn draw_rect(img: &mut RgbImage, x0: u32, y0: u32, x1: u32, y1: u32, color: Rgb<u8>) {
    let (w, h) = img.dimensions();
    for x in x0..=x1.min(w - 1) {
        if y0 < h {
            img.put_pixel(x, y0, color);
        }
        if y1 < h {
            img.put_pixel(x, y1, color);
        }
    }
    for y in y0..=y1.min(h - 1) {
        if x0 < w {
            img.put_pixel(x0, y, color);
        }
        if x1 < w {
            img.put_pixel(x1, y, color);
        }
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seam_sampling_stays_within_a_shallow_image() {
        let pixels = image::RgbaImage::new(800, 24);
        for y in [3, 20] {
            assert!(detect_seam_scoop(&pixels, 800, 2, 797, y, 22, 400.0, 1.0, 1.0).is_none());
        }
    }

    #[test]
    fn bright_region_does_not_assert_led_identity_or_hardcoded_confidence() {
        let mut pixels = image::RgbaImage::from_pixel(100, 100, image::Rgba([40, 40, 40, 255]));
        for y in 44..52 {
            for x in 42..58 {
                pixels.put_pixel(x, y, image::Rgba([255, 245, 160, 255]));
            }
        }
        let mask = vec![true; 100 * 100];
        let feat = detect_bright_region(&pixels, &mask, 100, 10, 10, 90, 90, 50.0, 1.0, 1.0)
            .expect("bright region detected");
        assert_eq!(feat.kind, "bright_region");
        assert!(!feat.label.to_ascii_lowercase().contains("led"));
        assert_eq!(feat.confidence, 0.0);
    }
}
