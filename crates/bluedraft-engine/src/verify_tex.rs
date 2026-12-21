use crate::mesh::{glob_matches, meshes_from_scene};
use crate::schema::{BudgetSpec, MaterialClass, MaterialRuleOverride};
use crate::solve::SolvedBlueprint;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TexDefect {
    pub severity: String, // "P0" | "P1"
    pub category: String,
    pub target: String,
    pub message: String,
    pub measured: Option<f64>,
    pub expected: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeshTexMetric {
    pub mesh_name: String,
    pub material_name: String,
    pub blueprint_part: Option<String>,
    pub material_class: Option<String>,
    pub tris: usize,
    pub has_uvs: bool,
    #[serde(default)]
    pub has_decal: bool,
    pub texel_density_px_per_unit: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub texel_density_px_per_mm: Option<f64>,
    pub uv_stretch_p95: Option<f64>,
    pub oob_uv_ratio: f64,
    pub mean_albedo_luma: f64,
    pub mean_roughness: f64,
    pub mean_metallic: f64,
    pub peak_emissive: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TexVerifyReport {
    pub glb_path: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub glb_sha256: String,
    pub blueprint_name: String,
    pub units: String,
    pub total_tris: usize,
    pub draw_calls: usize,
    pub material_count: usize,
    pub texture_count: usize,
    pub estimated_vram_mb: f64,
    pub texel_density_min: Option<f64>,
    pub texel_density_max: Option<f64>,
    pub texel_density_ratio: Option<f64>,
    pub normal_map_checks_passed: bool,
    pub mesh_metrics: Vec<MeshTexMetric>,
    pub p0_count: usize,
    pub p1_count: usize,
    pub passed: bool,
    pub defects: Vec<TexDefect>,
}

/// Physical-size-aware decal legibility thresholds (in px/mm).
/// - Small labels (`<= 70 mm`, e.g. buttons, dials, rating badges, compact shells) retain
///   the strict `14.0 px/mm` macro legibility floor regardless of the host part's overall size.
/// - Medium and large prints (`> 70 mm`, e.g. appliance panels, café menu boards, signage)
///   scale inversely with the decal's major physical span so every print maintains at least
///   `512 px` of intended detail across its major axis, capped at `7.0 px/mm` and floored at
///   `0.50 px/mm` for very large architectural signs (`> 1024 mm`).
pub const DECAL_SMALL_LABEL_MAX_SPAN_MM: f64 = 70.0;
pub const DECAL_SMALL_LABEL_MIN_PX_PER_MM: f64 = 14.0;
pub const DECAL_LARGE_PRINT_TARGET_PX: f64 = 512.0;
pub const DECAL_LARGE_PRINT_CAP_PX_PER_MM: f64 = 7.0;
pub const DECAL_LARGE_PRINT_FLOOR_PX_PER_MM: f64 = 0.50;

/// Compute the required decal texel density (`px/mm`) for a decal with physical major span
/// `span_mm` (falling back to the host mesh's major dimension when decal size is absent).
pub fn required_decal_px_per_mm(
    span_mm: f64,
    is_internal: bool,
    cfg_floor: Option<f64>,
) -> f64 {
    if cfg_floor == Some(0.0) {
        return 0.0;
    }
    let span = if span_mm.is_finite() && span_mm > 1e-3 {
        span_mm
    } else {
        DECAL_SMALL_LABEL_MAX_SPAN_MM
    };
    let exterior_req = if span <= DECAL_SMALL_LABEL_MAX_SPAN_MM {
        cfg_floor
            .map(|v| v.max(DECAL_SMALL_LABEL_MIN_PX_PER_MM))
            .unwrap_or(DECAL_SMALL_LABEL_MIN_PX_PER_MM)
    } else {
        let scaled = (DECAL_LARGE_PRINT_TARGET_PX / span)
            .clamp(DECAL_LARGE_PRINT_FLOOR_PX_PER_MM, DECAL_LARGE_PRINT_CAP_PX_PER_MM);
        cfg_floor.unwrap_or(scaled)
    };
    if is_internal {
        let internal_cap = cfg_floor.map(|v| (v * 0.65).min(5.0)).unwrap_or(4.5);
        if span <= DECAL_SMALL_LABEL_MAX_SPAN_MM {
            internal_cap
        } else {
            (exterior_req * 0.65).min(internal_cap)
        }
    } else {
        exterior_req
    }
}

/// Multi-stage UV, Material & Texture verifier guided by the blueprint's declared `MaterialClass`
/// zones and `BudgetSpec`. Runs directly on compiled/baked `.glb` files in `< 200 ms`.
pub fn verify_textures(
    glb_path: &Path,
    solved: &SolvedBlueprint,
    budget: &BudgetSpec,
    rule_overrides: &[MaterialRuleOverride],
) -> Result<TexVerifyReport> {
    verify_textures_with_options(glb_path, solved, budget, rule_overrides, false)
}

/// Same as `verify_textures`, with `skip_bake = true` relaxing baked-PBR albedo/glass-finish
/// calibration checks for fast `--skip-bake` raw clay/geometry previews.
pub fn verify_textures_with_options(
    glb_path: &Path,
    solved: &SolvedBlueprint,
    budget: &BudgetSpec,
    rule_overrides: &[MaterialRuleOverride],
    skip_bake: bool,
) -> Result<TexVerifyReport> {
    let scale_from_m = 1.0 / solved.units.to_meters();
    let (doc, buffers, glb_sha256) = crate::gltf_input::verified_input(glb_path)
        .with_context(|| format!("failed to import glTF/GLB {:?}", glb_path))?;
    let meshes = meshes_from_scene(&doc, &buffers, scale_from_m);
    let images = crate::gltf_input::images(&doc, &buffers, glb_path)
        .with_context(|| format!("failed to import glTF textures from {:?}", glb_path))?;
    drop(buffers);

    let mut defects = Vec::new();
    let total_tris: usize = meshes.iter().map(|m| m.tris.len()).sum();
    let draw_calls = meshes.len();
    let material_count = doc.materials().len();
    let texture_count = images.len();

    // Identify ECAD routed-board meshes (declared via `part.ecad_source` or tagged via `ECAD_`) so
    // third-party SMD component packages don't trip mechanical enclosure draw-call/material budgets.
    let ecad_part_ids: Vec<String> = solved
        .parts
        .iter()
        .filter(|p| p.ecad_source.is_some())
        .map(|p| p.id.clone())
        .collect();
    let is_ecad_mesh_fn = |m: &crate::mesh::TriMesh| -> bool {
        m.material_name.starts_with("ECAD_")
            || ecad_part_ids.iter().any(|pid| {
                m.node_name.starts_with(&format!("{pid}__"))
                    || m.node_name == *pid
                    || m.name.starts_with(&format!("{pid}__"))
            })
    };
    let mech_draw_calls = meshes.iter().filter(|m| !is_ecad_mesh_fn(m)).count();
    let mech_mat_indices: std::collections::HashSet<usize> = meshes
        .iter()
        .filter(|m| !is_ecad_mesh_fn(m))
        .filter_map(|m| m.material_index)
        .collect();
    let mech_material_count = mech_mat_indices.len();

    // Estimate uncompressed GPU texture VRAM (with 1.33x mipmap chain overhead)
    let vram_bytes: u64 = images
        .iter()
        .map(|im| (im.width as u64) * (im.height as u64) * 4 * 4 / 3)
        .sum();
    let estimated_vram_mb = (vram_bytes as f64) / (1024.0 * 1024.0);

    // 1. Asset Budget Gate
    if total_tris > budget.max_tris {
        defects.push(TexDefect {
            severity: "P1".to_string(),
            category: "budget_tris".to_string(),
            target: "scene".to_string(),
            message: format!(
                "triangle count {} exceeds budget {}",
                total_tris, budget.max_tris
            ),
            measured: Some(total_tris as f64),
            expected: Some(format!("<= {}", budget.max_tris)),
            suggestion: Some(format!(
                "Reduce cylinder/bevel `segs` in .sculta or raise `[meta.budget] max_tris = {}`.",
                total_tris
            )),
        });
    }
    if mech_draw_calls > budget.max_draw_calls {
        defects.push(TexDefect {
            severity: "P1".to_string(),
            category: "budget_draw_calls".to_string(),
            target: "scene".to_string(),
            message: format!(
                "mechanical draw calls {} exceeds budget {} (total incl. ECAD = {})",
                mech_draw_calls, budget.max_draw_calls, draw_calls
            ),
            measured: Some(mech_draw_calls as f64),
            expected: Some(format!("<= {}", budget.max_draw_calls)),
            suggestion: Some("Pack static opaque meshes into a single BakedPBR atlas or merge static sibling meshes.".to_string()),
        });
    }
    if !skip_bake && mech_material_count > budget.max_materials {
        defects.push(TexDefect {
            severity: "P1".to_string(),
            category: "budget_materials".to_string(),
            target: "scene".to_string(),
            message: format!(
                "mechanical materials {} exceeds budget {} (total incl. ECAD = {})",
                mech_material_count, budget.max_materials, material_count
            ),
            measured: Some(mech_material_count as f64),
            expected: Some(format!("<= {}", budget.max_materials)),
            suggestion: Some("Keep only emissive/glass meshes in `exclude_from_atlas` so remaining parts share one BakedPBR atlas.".to_string()),
        });
    }
    if estimated_vram_mb > budget.max_vram_mb {
        defects.push(TexDefect {
            severity: "P1".to_string(),
            category: "budget_vram".to_string(),
            target: "scene".to_string(),
            message: format!(
                "estimated VRAM {:.2} MB exceeds budget {:.2} MB",
                estimated_vram_mb, budget.max_vram_mb
            ),
            measured: Some(round3(estimated_vram_mb)),
            expected: Some(format!("<= {:.2} MB", budget.max_vram_mb)),
            suggestion: Some("Lower `resolution` in `bake_config.json` (e.g. 2048) or raise `[meta.budget] max_vram_mb`.".to_string()),
        });
    }

    // 2. Normal Map Tangent-Space Sanity sampled ONLY on occupied mesh triangle UVs (never empty atlas gutters!)
    let mut normal_map_checks_passed = true;
    let materials_vec: Vec<gltf::Material> = doc.materials().collect();
    for (mat_idx, mat) in materials_vec.iter().enumerate() {
        if let Some(nt) = mat.normal_texture() {
            let src_idx = nt.texture().source().index();
            if let Some(img) = images.get(src_idx) {
                let mut occ_uvs = Vec::new();
                for m in &meshes {
                    if m.material_index == Some(mat_idx) {
                        for t in m.tris.iter().step_by((m.tris.len() / 256).max(1)) {
                            occ_uvs.push((m.uvs[t[0]] + m.uvs[t[1]] + m.uvs[t[2]]) / 3.0);
                        }
                    }
                }
                let (mean_z, bad_len_ratio) = inspect_normal_image_at_uvs(img, &occ_uvs);
                if mean_z < 0.25 || bad_len_ratio > 0.20 {
                    normal_map_checks_passed = false;
                    defects.push(TexDefect {
                        severity: "P0".to_string(),
                        category: "normal_map_sanity".to_string(),
                        target: mat.name().unwrap_or("material").to_string(),
                        message: format!(
                            "invalid tangent normal map (mean_z={mean_z:.2}, non_unit_ratio={:.1}%)",
                            bad_len_ratio * 100.0
                        ),
                        measured: Some(round3(mean_z)),
                        expected: Some("mean_z > 0.25, unit-length normals".to_string()),
                        suggestion: Some("Ensure normal map is linear OpenGL tangent-space (RGB ~ 128,128,255) and baked via native bluedraft-baker.".to_string()),
                    });
                }
            }
        }
    }

    // 3. Per-Mesh UV Health, Texel Density, Decal Macro-Sharpness & Optical Atlas Waste Gate
    let transmissive_mesh_count = meshes
        .iter()
        .filter(|m| {
            m.material_index
                .and_then(|idx| materials_vec.get(idx))
                .and_then(|mat| mat.transmission())
                .map(|t| t.transmission_factor() > 0.10)
                .unwrap_or(false)
        })
        .count();

    // Count how many meshes share each glTF material (used to detect optical/display meshes burning shared atlas space)
    // and track non-ECAD material & primary texture image sharing so standalone direct maps (e.g. ExcludedPBR_*
    // or unique single-mesh textures) are never pooled against a shared atlas in texel_density_ratio.
    let mut mat_usage_count: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    let mut non_ecad_mat_usage: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    let mut shared_img_usage: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    let primary_tex_source_for_mat = |mat: &gltf::Material| -> Option<usize> {
        let pbr = mat.pbr_metallic_roughness();
        pbr.base_color_texture()
            .map(|t| t.texture().source().index())
            .or_else(|| {
                pbr.metallic_roughness_texture()
                    .map(|t| t.texture().source().index())
            })
    };
    for m in &meshes {
        if let Some(mi) = m.material_index {
            *mat_usage_count.entry(mi).or_insert(0) += 1;
            if !is_ecad_mesh_fn(m) {
                *non_ecad_mat_usage.entry(mi).or_insert(0) += 1;
                if !m.material_name.starts_with("ExcludedPBR_") {
                    if let Some(src) = materials_vec.get(mi).and_then(primary_tex_source_for_mat) {
                        *shared_img_usage.entry(src).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    // Extract embedded `sculta_decals` / `baked_decals` (from asset.extras, scene.extras, or node.extras) for decal-aware legibility checks
    let decal_targets = extract_decal_targets(&doc, scale_from_m);
    let live_display_targets: Vec<String> = solved
        .sim
        .as_ref()
        .map(|s| s.displays.iter().map(|d| d.target_part.clone()).collect())
        .unwrap_or_default();
    let check_optical_waste = budget.check_optical_atlas_waste.unwrap_or(true);
    let to_mm = solved.units.to_mm();

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    enum SharedAtlasKey {
        Image(usize),
        Material(usize),
    }

    let mut mesh_metrics = Vec::with_capacity(meshes.len());
    let mut shared_td_groups: std::collections::BTreeMap<SharedAtlasKey, Vec<(String, String, f64)>> =
        std::collections::BTreeMap::new();

    for m in &meshes {
        let bp_part = solved
            .parts
            .iter()
            .find(|p| {
                p.detail_level != crate::schema::DetailLevel::Expanded
                    && p.mesh_patterns
                        .iter()
                        .any(|pat| glob_matches(pat, &m.node_name) || glob_matches(pat, &m.name))
            })
            .or_else(|| {
                solved.parts.iter().find(|p| {
                    p.mesh_patterns
                        .iter()
                        .any(|pat| glob_matches(pat, &m.node_name) || glob_matches(pat, &m.name))
                })
            });

        let gltf_mat = m.material_index.and_then(|idx| materials_vec.get(idx));

        let (base_luma, rough, metal, peak_emissive, tex_dim) = if let Some(mat) = gltf_mat {
            evaluate_material_stats(mat, &images, &m.uvs, &m.tris)
        } else {
            (0.5, 0.5, 0.0, 0.0, None)
        };

        // UV checks
        let has_uvs = m.uvs.iter().any(|u| u.length_squared() > 1e-10);
        let mut oob_count = 0usize;
        if has_uvs {
            for uv in &m.uvs {
                if uv.x < -0.02 || uv.x > 1.02 || uv.y < -0.02 || uv.y > 1.02 {
                    oob_count += 1;
                }
            }
        }
        let oob_ratio = if !m.uvs.is_empty() {
            oob_count as f64 / m.uvs.len() as f64
        } else {
            0.0
        };

        let (td_px_per_u, uv_stretch_p95) = if has_uvs {
            if let Some((tw, th)) = tex_dim {
                compute_texel_density_and_stretch(m, tw as f64, th as f64)
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let td_px_per_mm = td_px_per_u.map(|td| td / to_mm);
        let has_decal = mesh_has_decal(m, bp_part.map(|p| p.id.as_str()), &decal_targets);
        let is_ecad_sub = is_ecad_mesh_fn(m);

        let is_alpha_card_atlas = gltf_mat
            .map(|mat| mat.alpha_mode() == gltf::material::AlphaMode::Mask)
            .unwrap_or(false)
            && {
                let nl = m.name.to_ascii_lowercase();
                let ml = m.material_name.to_ascii_lowercase();
                ["hair_card", "fur_card", "feather", "plumage", "foliage", "leaf", "frond"]
                    .iter()
                    .any(|k| nl.contains(k) || ml.contains(k))
            };
        let is_dedicated_optic = bp_part
            .map(|p| p.role == crate::schema::PartRole::Optics)
            .unwrap_or(false);

        if !is_ecad_sub {
            if let Some(td) = td_px_per_u {
                let primary_img_src = gltf_mat.and_then(primary_tex_source_for_mat);
                let is_excluded_direct = m.material_name.starts_with("ExcludedPBR_");
                let mat_shared_non_ecad = m
                    .material_index
                    .and_then(|idx| non_ecad_mat_usage.get(&idx).copied())
                    .unwrap_or(0)
                    >= 2;
                let img_shared_non_ecad = primary_img_src
                    .and_then(|src| shared_img_usage.get(&src).copied())
                    .unwrap_or(0)
                    >= 2;
                let is_standalone_map =
                    is_excluded_direct || (!mat_shared_non_ecad && !img_shared_non_ecad);
                if m.surface_area() > 0.0
                    && !is_alpha_card_atlas
                    && !is_dedicated_optic
                    && !is_standalone_map
                {
                    if let Some(key) = primary_img_src
                        .map(SharedAtlasKey::Image)
                        .or_else(|| m.material_index.map(SharedAtlasKey::Material))
                    {
                        shared_td_groups.entry(key).or_default().push((
                            m.name.clone(),
                            m.material_name.clone(),
                            td,
                        ));
                    }
                }
                if let Some(min_td) = budget.min_texel_density_px_per_unit {
                    if td < min_td {
                        defects.push(TexDefect {
                            severity: "P1".to_string(),
                            category: "texel_density_low".to_string(),
                            target: m.name.clone(),
                            message: format!(
                                "texel density {:.2} px/{} below minimum {:.2}",
                                td,
                                solved.units.label(),
                                min_td
                            ),
                            measured: Some(round3(td)),
                            expected: Some(format!(">= {:.2}", min_td)),
                            suggestion: Some(format!("Increase `resolution` in bake_config.json or add `\"texel_weight\"` boost on {:?}.", m.name)),
                        });
                    }
                }

                // Per-material-rule explicit minimum texel density override
                let rule_min_td = rule_overrides
                    .iter()
                    .filter(|ov| {
                        let pat = &ov.part_or_material;
                        glob_matches(pat, &m.name)
                            || glob_matches(pat, &m.node_name)
                            || glob_matches(pat, &m.material_name)
                            || bp_part.map(|p| glob_matches(pat, &p.id)).unwrap_or(false)
                    })
                    .filter_map(|ov| ov.min_texel_density)
                    .fold(None::<f64>, |acc, v| {
                        Some(acc.map(|a| a.max(v)).unwrap_or(v))
                    });

                if let Some(rm) = rule_min_td {
                    if td < rm {
                        defects.push(TexDefect {
                            severity: "P1".to_string(),
                            category: "rule_min_texel_density".to_string(),
                            target: m.name.clone(),
                            message: format!(
                                "texel density {:.2} px/{} below material_rule minimum {:.2}",
                                td,
                                solved.units.label(),
                                rm
                            ),
                            measured: Some(round3(td)),
                            expected: Some(format!(">= {:.2}", rm)),
                            suggestion: Some(format!("Boost `texel_weight` for {:?} in bake_config.json or raise atlas resolution.", m.name)),
                        });
                    }
                } else if has_decal {
                    // Physical-size-scaled decal legibility check (retains strict 14 px/mm on small labels <= 70 mm,
                    // scales large prints to >= 512 px along their major span, floored at 0.50 px/mm).
                    let cfg_floor = budget.min_decal_px_per_mm;
                    if cfg_floor != Some(0.0) {
                        let mesh_td_mm = td / to_mm;
                        let sz_mm = m.aabb.size() * to_mm;
                        let mesh_max_dim_mm = sz_mm.x.max(sz_mm.y).max(sz_mm.z);
                        let is_internal = bp_part
                            .map(|p| {
                                matches!(p.role, crate::schema::PartRole::Internal)
                                    || p.material_class == MaterialClass::BatteryCell
                            })
                            .unwrap_or(false);
                        let matched_decals = decals_for_mesh(
                            m,
                            bp_part.map(|p| p.id.as_str()),
                            &decal_targets,
                        );
                        for dt in matched_decals {
                            let decal_span_mm = dt
                                .size_mm
                                .map(|[w, h]| w.max(h))
                                .unwrap_or(mesh_max_dim_mm);
                            let eff_td_mm = dt.px_per_mm.unwrap_or(mesh_td_mm);
                            let min_req =
                                required_decal_px_per_mm(decal_span_mm, is_internal, cfg_floor);
                            if eff_td_mm < min_req {
                                let dlabel = dt.name.as_deref().unwrap_or(&m.name);
                                let suggestion = if decal_span_mm > 150.0 {
                                    format!(
                                        "For large print {:?} ({:.0} mm), bind a standalone `base_color_map` in `part_styles` (outside the shared room atlas) or route {:?} into a dedicated `atlas_groups` entry rather than raising whole-scene atlas resolution.",
                                        dlabel, decal_span_mm, m.name
                                    )
                                } else {
                                    format!(
                                        "For compact label {:?} ({:.0} mm), boost `texel_weight` for {:?} in bake_config.json, enable planar_decal_uv, split into a dedicated hero `atlas_groups` entry, or raise atlas `resolution`.",
                                        dlabel, decal_span_mm, m.name
                                    )
                                };
                                defects.push(TexDefect {
                                    severity: "P1".to_string(),
                                    category: "decal_low_texel_density".to_string(),
                                    target: m.name.clone(),
                                    message: format!(
                                        "decal {:?} ({:.0} mm span) on {:?} has {:.2} px/mm (< {:.2} px/mm print legibility floor)",
                                        dlabel, decal_span_mm, m.name, eff_td_mm, min_req
                                    ),
                                    measured: Some(round3(eff_td_mm)),
                                    expected: Some(format!(">= {:.2} px/mm", min_req)),
                                    suggestion: Some(suggestion),
                                });
                            }
                        }
                    }
                }
            }
        }

        // Optical / Emissive / Live-Display Shared Atlas Waste Check
        if check_optical_waste {
            let mat_shared = m
                .material_index
                .and_then(|idx| mat_usage_count.get(&idx).copied())
                .unwrap_or(0)
                >= 2;
            let has_base_tex = gltf_mat
                .and_then(|mat| mat.pbr_metallic_roughness().base_color_texture())
                .is_some();
            let is_live_display = live_display_targets.iter().any(|t| {
                m.name == *t
                    || m.node_name == *t
                    || m.node_name.ends_with(&format!("__{t}"))
                    || bp_part
                        .map(|p| p.id == *t || p.id.ends_with(&format!("__{t}")))
                        .unwrap_or(false)
            });
            let is_optical_or_led = bp_part
                .map(|p| {
                    matches!(
                        p.material_class,
                        MaterialClass::GlassOptic | MaterialClass::EmissiveLed
                    )
                })
                .unwrap_or(false);
            if mat_shared && has_base_tex && (is_optical_or_led || is_live_display) {
                let kind = if is_live_display {
                    "live [[sim.displays]] screen"
                } else {
                    "GlassOptic/EmissiveLed"
                };
                defects.push(TexDefect {
                    severity: "P1".to_string(),
                    category: "optical_or_display_in_atlas".to_string(),
                    target: m.name.clone(),
                    message: format!(
                        "{kind} mesh is packed into shared textured atlas {:?} — add it to `exclude_from_atlas` so optical/dynamic surfaces consume 0 atlas pixels",
                        m.material_name
                    ),
                    measured: td_px_per_mm.map(round3),
                    expected: Some("exclude_from_atlas (untextured optical/display material)".to_string()),
                    suggestion: Some(format!(
                        "Add {:?} to `bake_config.json` -> `\"exclude_from_atlas\": [{:?}]`.",
                        m.name, m.name
                    )),
                });
            }
        }

        if !is_ecad_sub {
            if let Some(stretch) = uv_stretch_p95 {
                if stretch > 4.5 {
                    defects.push(TexDefect {
                        severity: "P1".to_string(),
                        category: "uv_stretch".to_string(),
                        target: m.name.clone(),
                        message: format!("high UV distortion (p95 stretch factor {:.2}x)", stretch),
                        measured: Some(round3(stretch)),
                        expected: Some("<= 4.5x".to_string()),
                        suggestion: Some(format!("Re-unwrap {:?} in Sculta with `| unwrap(angle=45, margin=0.01)`.", m.name)),
                    });
                }
            }
        }

        // Blueprint Material-Class Physical Calibration Check (skip intentional Proxy stand-ins & third-party ECAD SMD packages)
        let is_proxy_mat = m.material_name.starts_with("ProxyMat_")
            || bp_part
                .map(|p| p.detail_level == crate::schema::DetailLevel::Proxy)
                .unwrap_or(false)
            || is_ecad_sub;
        if let Some(part) = bp_part.filter(|_| !is_proxy_mat) {
            let effective_class = solved
                .mesh_material_classes
                .get(&m.name)
                .copied()
                .unwrap_or(part.material_class);
            let mut bounds = material_bounds(
                effective_class,
                &part.id,
                &m.name,
                &m.material_name,
                rule_overrides,
            );
            let transmission_val = gltf_mat
                .and_then(|mat| mat.transmission())
                .map(|t| t.transmission_factor() as f64)
                .unwrap_or(0.0);
            let is_clear_blend_glass = gltf_mat
                .map(|mat| {
                    mat.alpha_mode() == gltf::material::AlphaMode::Blend
                        && mat.pbr_metallic_roughness().base_color_factor()[3] <= 0.25
                })
                .unwrap_or(false);
            let base_alpha = gltf_mat
                .map(|mat| mat.pbr_metallic_roughness().base_color_factor()[3] as f64)
                .unwrap_or(1.0);
            if is_clear_blend_glass || transmission_val >= 0.85 {
                bounds.luma_max = 1.0;
            }
            if !skip_bake
                && effective_class == MaterialClass::GlassOptic
                && !is_clear_blend_glass
                && transmission_val < 0.05
                && base_alpha >= 0.95
            {
                defects.push(TexDefect {
                    severity: "P1".to_string(),
                    category: "opaque_glass_optic".to_string(),
                    target: format!("{} ({:?})", m.name, effective_class),
                    message: "GlassOptic part uses an opaque material (alpha>=0.95, transmission<0.05) — missing clear BLEND glass or frosted transmission shader".to_string(),
                    measured: Some(round3(base_alpha)),
                    expected: Some("alphaMode=BLEND (alpha<=0.25) or KHR_materials_transmission >= 0.30".to_string()),
                    suggestion: Some(format!("Add {:?} to `exclude_from_atlas` in bake_config.json and configure glass alpha/transmission.", m.name)),
                });
            }
            if !skip_bake && (base_luma < bounds.luma_min || base_luma > bounds.luma_max) {
                defects.push(TexDefect {
                    severity: "P0".to_string(),
                    category: "pbr_albedo_calibration".to_string(),
                    target: format!("{} ({:?})", m.name, effective_class),
                    message: format!(
                        "albedo luma {:.3} outside calibrated range [{:.2}..{:.2}] for {:?}",
                        base_luma, bounds.luma_min, bounds.luma_max, effective_class
                    ),
                    measured: Some(round3(base_luma)),
                    expected: Some(format!("[{:.2}..{:.2}]", bounds.luma_min, bounds.luma_max)),
                    suggestion: Some(format!(
                        "Adjust base color on {:?} in .sculta/bake_config.json into luma [{:.2}..{:.2}], OR if {:?} is a distinct material sub-mesh under part {:?}, declare its own `[[parts]]` entry (with matching `material_class`) or add `[[material_rules]] part_or_material = {:?}`.",
                        m.name, bounds.luma_min, bounds.luma_max, m.name, part.id, m.name
                    )),
                });
            }
            if !skip_bake
                && effective_class == MaterialClass::GlassOptic
                && transmission_val >= 0.50
                && rough <= 0.12
            {
                if transmission_val < 0.99 && base_luma > 0.50 {
                    defects.push(TexDefect {
                        severity: "P1".to_string(),
                        category: "webgl2_transmission_haze".to_string(),
                        target: format!("{} ({:?})", m.name, effective_class),
                        message: format!(
                            "clear GlassOptic uses KHR_materials_transmission ({:.2} < 0.99) with baseColor luma {:.3}; partial transmission can blur underlying artwork and introduce a diffuse veil — use alphaMode=BLEND thin specular glass (alpha 0.05..0.12) for clear optical windows",
                            transmission_val, base_luma
                        ),
                        measured: Some(round3(transmission_val)),
                        expected: Some("alphaMode=BLEND (alpha<=0.12) or transmission=1.0".to_string()),
                        suggestion: Some(format!("Switch {:?} to alphaMode=BLEND (alpha 0.08) or transmission=1.0.", m.name)),
                    });
                }
                if transmissive_mesh_count > 1 {
                    defects.push(TexDefect {
                        severity: "P1".to_string(),
                        category: "webgl2_transmission_stack".to_string(),
                        target: format!("{} ({:?})", m.name, effective_class),
                        message: format!(
                            "clear GlassOptic uses KHR_materials_transmission alongside {} other transmissive meshes; single-pass transmission can omit sibling transmissive parts behind the window — use alphaMode=BLEND thin specular glass",
                            transmissive_mesh_count - 1
                        ),
                        measured: Some(transmissive_mesh_count as f64),
                        expected: Some("alphaMode=BLEND clear glass over frosted transmission".to_string()),
                        suggestion: Some(format!("Use alphaMode=BLEND on outer clear window {:?}.", m.name)),
                    });
                }
            }
            if rough < bounds.rough_min || rough > bounds.rough_max {
                defects.push(TexDefect {
                    severity: "P0".to_string(),
                    category: "pbr_roughness_calibration".to_string(),
                    target: format!("{} ({:?})", m.name, effective_class),
                    message: format!(
                        "roughness {:.3} outside calibrated range [{:.2}..{:.2}] for {:?}",
                        rough, bounds.rough_min, bounds.rough_max, effective_class
                    ),
                    measured: Some(round3(rough)),
                    expected: Some(format!(
                        "[{:.2}..{:.2}]",
                        bounds.rough_min, bounds.rough_max
                    )),
                    suggestion: Some(format!(
                        "Set roughness on {:?} into [{:.2}..{:.2}], OR if it is a separate material sub-mesh under {:?}, add a dedicated `[[parts]]` entry or `[[material_rules]] part_or_material = {:?}`.",
                        m.name, bounds.rough_min, bounds.rough_max, part.id, m.name
                    )),
                });
            }
            if metal < bounds.metal_min || metal > bounds.metal_max {
                defects.push(TexDefect {
                    severity: "P0".to_string(),
                    category: "pbr_metallic_calibration".to_string(),
                    target: format!("{} ({:?})", m.name, effective_class),
                    message: format!(
                        "metallic {:.3} outside calibrated range [{:.2}..{:.2}] for {:?}",
                        metal, bounds.metal_min, bounds.metal_max, effective_class
                    ),
                    measured: Some(round3(metal)),
                    expected: Some(format!(
                        "[{:.2}..{:.2}]",
                        bounds.metal_min, bounds.metal_max
                    )),
                    suggestion: Some(format!(
                        "Set metallic on {:?} into [{:.2}..{:.2}], OR if it is a separate material sub-mesh under {:?}, add a dedicated `[[parts]]` entry (e.g. `material_class = \"dark_rubber\"` / `\"matte_polymer\"`) or `[[material_rules]] part_or_material = {:?}`.",
                        m.name, bounds.metal_min, bounds.metal_max, part.id, m.name
                    )),
                });
            }
            if bounds.require_emissive && peak_emissive < 0.15 {
                defects.push(TexDefect {
                    severity: "P0".to_string(),
                    category: "pbr_emissive_missing".to_string(),
                    target: m.name.clone(),
                    message: format!(
                        "emissive part {:?} has peak emissive {:.3} (< 0.15); indicator/screen will appear dead",
                        part.id, peak_emissive
                    ),
                    measured: Some(round3(peak_emissive)),
                    expected: Some(">= 0.15".to_string()),
                    suggestion: Some(format!(
                        "Use `bd_lit(...)` (non-zero `emissive`) on {:?} AND add {:?} to `bake_config.json` -> `exclude_from_atlas`.",
                        m.name, m.name
                    )),
                });
            }
            if !bounds.require_emissive && peak_emissive > 0.25 {
                defects.push(TexDefect {
                    severity: "P1".to_string(),
                    category: "pbr_emissive_bleed".to_string(),
                    target: m.name.clone(),
                    message: format!(
                        "non-emissive part {:?} has unexpected emission {:.3}",
                        part.id, peak_emissive
                    ),
                    measured: Some(round3(peak_emissive)),
                    expected: Some("<= 0.25".to_string()),
                    suggestion: Some(format!("Remove `emissive` from {:?} or set its blueprint `material_class = \"emissive_led\"`.", m.name)),
                });
            }
        }

        mesh_metrics.push(MeshTexMetric {
            mesh_name: m.name.clone(),
            material_name: m.material_name.clone(),
            blueprint_part: bp_part.map(|p| p.id.clone()),
            material_class: bp_part.map(|p| {
                let effective = solved
                    .mesh_material_classes
                    .get(&m.name)
                    .copied()
                    .unwrap_or(p.material_class);
                format!("{:?}", effective)
            }),
            tris: m.tris.len(),
            has_uvs,
            has_decal,
            texel_density_px_per_unit: td_px_per_u.map(round3),
            texel_density_px_per_mm: td_px_per_mm.map(round3),
            uv_stretch_p95: uv_stretch_p95.map(round3),
            oob_uv_ratio: round3(oob_ratio),
            mean_albedo_luma: round3(base_luma),
            mean_roughness: round3(rough),
            mean_metallic: round3(metal),
            peak_emissive: round3(peak_emissive),
        });
    }

    // 4. Cross-Mesh Texel Density Uniformity Check (scoped per shared texture/atlas; standalone direct maps
    //    such as ExcludedPBR_* or unique per-mesh textures are evaluated individually, never pooled against shared atlases).
    let mut worst_group: Option<(f64, usize, f64, f64)> = None;
    for group in shared_td_groups.values() {
        if group.len() < 2 {
            continue;
        }
        let min_entry = group
            .iter()
            .min_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)))
            .unwrap();
        let max_entry = group
            .iter()
            .max_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)))
            .unwrap();
        let min_v = min_entry.2;
        let max_v = max_entry.2;
        let ratio = if min_v > 1e-6 { max_v / min_v } else { 99.0 };
        let replace_worst = match worst_group {
            None => true,
            Some((wr, wc, _, _)) => ratio > wr + 1e-9 || ((ratio - wr).abs() <= 1e-9 && group.len() > wc),
        };
        if replace_worst {
            worst_group = Some((ratio, group.len(), min_v, max_v));
        }
        if ratio > budget.max_texel_density_ratio {
            let min_name = min_entry.0.as_str();
            let max_name = max_entry.0.as_str();
            let mut mat_names: Vec<&str> = group.iter().map(|(_, mn, _)| mn.as_str()).collect();
            mat_names.sort_unstable();
            mat_names.dedup();
            let atlas_label = mat_names.join(" / ");
            defects.push(TexDefect {
                severity: "P1".to_string(),
                category: "texel_density_mismatch".to_string(),
                target: format!("{min_name} vs {max_name}"),
                message: format!(
                    "shared atlas {:?} texel density ratio {:.2}x exceeds max {:.2}x ({min_name}={min_v:.2} vs {max_name}={max_v:.2} px/{})",
                    atlas_label,
                    ratio,
                    budget.max_texel_density_ratio,
                    solved.units.label()
                ),
                measured: Some(round3(ratio)),
                expected: Some(format!("<= {:.2}x", budget.max_texel_density_ratio)),
                suggestion: Some(format!(
                    "Within shared atlas {:?}, rebalance UV allocation via `texel_weight` / `auto_balance_texels` in bake_config.json (raise weight on {:?} or lower on {:?}), move {:?} to a dedicated `atlas_groups` entry or standalone `base_color_map` if it intentionally needs higher detail, or fix UV island scale in Sculta.",
                    atlas_label, min_name, max_name, max_name
                )),
            });
        }
    }
    let (td_min, td_max, td_ratio) = match worst_group {
        Some((ratio, _, min_v, max_v)) => (
            Some(round3(min_v)),
            Some(round3(max_v)),
            Some(round3(ratio)),
        ),
        None => (None, None, None),
    };

    // Verify every baked decal resolves to a unique compiled mesh and actually wrote positive texels.
    for dt in decal_targets.iter().filter(|d| d.from_baked) {
        let dname = dt.name.as_deref().unwrap_or("decal");
        if let Some(ref pn) = dt.part_name {
            let matching_meshes: Vec<&str> = meshes
                .iter()
                .filter(|m| &m.name == pn || &m.node_name == pn)
                .map(|m| m.name.as_str())
                .collect();
            if matching_meshes.is_empty() {
                defects.push(TexDefect {
                    severity: "P0".to_string(),
                    category: "decal_target_missing".to_string(),
                    target: format!("{dname} -> {pn}"),
                    message: format!(
                        "baked decal '{dname}' targets part '{pn}', which matches 0 compiled meshes (check child instance prefix or target_part)"
                    ),
                    measured: Some(0.0),
                    expected: Some("1 matching mesh".to_string()),
                    suggestion: Some(format!(
                        "Ensure decal '{dname}' targets an exact compiled mesh/node name (e.g. `target_part` in bake_config.json or matching child instance prefix)."
                    )),
                });
                continue;
            }
            if matching_meshes.len() > 1 {
                defects.push(TexDefect {
                    severity: "P0".to_string(),
                    category: "decal_target_ambiguous".to_string(),
                    target: format!("{dname} -> {pn}"),
                    message: format!(
                        "baked decal '{dname}' targets part '{pn}', which ambiguously matches {} meshes: {:?}",
                        matching_meshes.len(),
                        matching_meshes
                    ),
                    measured: Some(matching_meshes.len() as f64),
                    expected: Some("1 unique mesh".to_string()),
                    suggestion: Some(format!(
                        "Disambiguate target mesh name for decal '{dname}' so each decal binds to one unique mesh."
                    )),
                });
            }
        }
        let zero_texels = match dt.written_texels {
            Some(n) => n == 0,
            None => {
                dt.px_per_mm.unwrap_or(0.0) <= 0.0
                    || dt.px_size.map_or(true, |[w, h]| w == 0 || h == 0)
            }
        };
        if zero_texels {
            defects.push(TexDefect {
                severity: "P0".to_string(),
                category: "decal_unbaked".to_string(),
                target: format!(
                    "{dname} ({})",
                    dt.part_name.as_deref().unwrap_or("unscoped")
                ),
                message: format!(
                    "baked decal '{dname}' wrote 0 texels into the PBR atlas (anchor missed target face, wrong normal/min_ndot, or target_part mismatch)"
                ),
                measured: Some(dt.written_texels.unwrap_or(0) as f64),
                expected: Some("> 0 written texels".to_string()),
                suggestion: Some(format!(
                    "Check `decal_anchor` origin/normal/depth and `target_part` for '{dname}' so the projection box intersects the target mesh face."
                )),
            });
        }
    }

    let p0_count = defects.iter().filter(|d| d.severity == "P0").count();
    let p1_count = defects.iter().filter(|d| d.severity == "P1").count();

    Ok(TexVerifyReport {
        glb_path: glb_path.display().to_string(),
        glb_sha256,
        blueprint_name: solved.name.clone(),
        units: solved.units.label().to_string(),
        total_tris,
        draw_calls,
        material_count,
        texture_count,
        estimated_vram_mb: round3(estimated_vram_mb),
        texel_density_min: td_min,
        texel_density_max: td_max,
        texel_density_ratio: td_ratio,
        normal_map_checks_passed,
        mesh_metrics,
        p0_count,
        p1_count,
        passed: p0_count == 0,
        defects,
    })
}

struct MatBounds {
    luma_min: f64,
    luma_max: f64,
    rough_min: f64,
    rough_max: f64,
    metal_min: f64,
    metal_max: f64,
    require_emissive: bool,
}

pub(crate) fn check_layout_finish(
    class: MaterialClass,
    rgb: [f64; 3],
    metallic: f64,
    roughness: f64,
) -> Result<()> {
    let bounds = material_bounds(class, "", "", "", &[]);
    let [r, g, b] = rgb.map(|v| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    });
    for (key, v, lo, hi) in [
        (
            "linear luminance",
            0.2126 * r + 0.7152 * g + 0.0722 * b,
            bounds.luma_min,
            bounds.luma_max,
        ),
        ("metallic", metallic, bounds.metal_min, bounds.metal_max),
        ("roughness", roughness, bounds.rough_min, bounds.rough_max),
    ] {
        anyhow::ensure!(
            (lo..=hi).contains(&v),
            "{class:?} {key} {v:.3} outside [{lo}, {hi}]"
        );
    }
    Ok(())
}

fn material_bounds(
    mc: MaterialClass,
    part_id: &str,
    mesh_name: &str,
    mat_name: &str,
    overrides: &[MaterialRuleOverride],
) -> MatBounds {
    let mut b = match mc {
        MaterialClass::MattePolymer => MatBounds {
            luma_min: 0.03,
            luma_max: 0.92,
            rough_min: 0.30,
            rough_max: 0.95,
            metal_min: 0.0,
            metal_max: 0.20,
            require_emissive: false,
        },
        MaterialClass::GlossyPolymer => MatBounds {
            luma_min: 0.03,
            luma_max: 0.96,
            rough_min: 0.04,
            rough_max: 0.42,
            metal_min: 0.0,
            metal_max: 0.20,
            require_emissive: false,
        },
        MaterialClass::AnodizedMetal => MatBounds {
            luma_min: 0.04,
            luma_max: 0.92,
            rough_min: 0.16,
            rough_max: 0.65,
            metal_min: 0.45,
            metal_max: 1.0,
            require_emissive: false,
        },
        MaterialClass::BrushedSteel => MatBounds {
            luma_min: 0.12,
            luma_max: 0.96,
            rough_min: 0.08,
            rough_max: 0.55,
            metal_min: 0.65,
            metal_max: 1.0,
            require_emissive: false,
        },
        MaterialClass::DarkRubber => MatBounds {
            luma_min: 0.01,
            luma_max: 0.30,
            rough_min: 0.48,
            rough_max: 0.98,
            metal_min: 0.0,
            metal_max: 0.10,
            require_emissive: false,
        },
        MaterialClass::PcbFr4 => MatBounds {
            luma_min: 0.02,
            luma_max: 0.55,
            rough_min: 0.25,
            rough_max: 0.85,
            metal_min: 0.0,
            metal_max: 0.45,
            require_emissive: false,
        },
        MaterialClass::BatteryCell => MatBounds {
            luma_min: 0.10,
            luma_max: 0.92,
            rough_min: 0.18,
            rough_max: 0.72,
            metal_min: 0.20,
            metal_max: 1.0,
            require_emissive: false,
        },
        MaterialClass::CopperGold => MatBounds {
            luma_min: 0.20,
            luma_max: 0.98,
            rough_min: 0.05,
            rough_max: 0.48,
            metal_min: 0.75,
            metal_max: 1.0,
            require_emissive: false,
        },
        MaterialClass::GlassOptic => MatBounds {
            luma_min: 0.02,
            luma_max: 1.0,
            rough_min: 0.0,
            rough_max: 0.28,
            metal_min: 0.0,
            metal_max: 0.25,
            require_emissive: false,
        },
        MaterialClass::EmissiveLed => MatBounds {
            luma_min: 0.10,
            luma_max: 1.0,
            rough_min: 0.0,
            rough_max: 0.80,
            metal_min: 0.0,
            metal_max: 0.30,
            require_emissive: true,
        },
        MaterialClass::TeamPaint => MatBounds {
            luma_min: 0.15,
            luma_max: 0.85,
            rough_min: 0.25,
            rough_max: 0.85,
            metal_min: 0.0,
            metal_max: 0.45,
            require_emissive: false,
        },
        MaterialClass::ConcreteStone => MatBounds {
            luma_min: 0.06,
            luma_max: 0.80,
            rough_min: 0.65,
            rough_max: 1.0,
            metal_min: 0.0,
            metal_max: 0.08,
            require_emissive: false,
        },
    };
    for ov in overrides {
        if glob_matches(&ov.part_or_material, part_id)
            || glob_matches(&ov.part_or_material, mesh_name)
            || glob_matches(&ov.part_or_material, mat_name)
        {
            if let Some(v) = ov.albedo_luma_min {
                b.luma_min = v;
            }
            if let Some(v) = ov.albedo_luma_max {
                b.luma_max = v;
            }
            if let Some(v) = ov.roughness_min {
                b.rough_min = v;
            }
            if let Some(v) = ov.roughness_max {
                b.rough_max = v;
            }
            if let Some(v) = ov.metallic_min {
                b.metal_min = v;
            }
            if let Some(v) = ov.metallic_max {
                b.metal_max = v;
            }
            if let Some(v) = ov.require_emissive {
                b.require_emissive = v;
            }
        }
    }
    b
}

fn evaluate_material_stats(
    mat: &gltf::Material,
    images: &[gltf::image::Data],
    uvs: &[glam::DVec2],
    tris: &[[usize; 3]],
) -> (f64, f64, f64, f64, Option<(u32, u32)>) {
    let pbr = mat.pbr_metallic_roughness();
    let bcf = pbr.base_color_factor();
    let mut base_luma = 0.2126 * bcf[0] as f64 + 0.7152 * bcf[1] as f64 + 0.0722 * bcf[2] as f64;
    let mut rough = pbr.roughness_factor() as f64;
    let mut metal = pbr.metallic_factor() as f64;
    let ef = mat.emissive_factor();
    let estrength = mat.emissive_strength().unwrap_or(1.0) as f64;
    let mut peak_emissive = (ef[0].max(ef[1]).max(ef[2]) as f64) * estrength;
    let mut tex_dim = None;

    // Sample triangle-centroid UVs inside actual textures when textures exist
    let sample_uvs: Vec<glam::DVec2> = tris
        .iter()
        .step_by((tris.len() / 256).max(1))
        .map(|t| (uvs[t[0]] + uvs[t[1]] + uvs[t[2]]) / 3.0)
        .collect();

    if let Some(bct) = pbr.base_color_texture() {
        let img = &images[bct.texture().source().index()];
        tex_dim = Some((img.width, img.height));
        if !sample_uvs.is_empty() {
            let mut lsum = 0.0;
            for &uv in &sample_uvs {
                let rgb = sample_gltf_image(img, uv.x, uv.y);
                let r = srgb_to_linear(rgb[0]) * bcf[0] as f64;
                let g = srgb_to_linear(rgb[1]) * bcf[1] as f64;
                let b = srgb_to_linear(rgb[2]) * bcf[2] as f64;
                lsum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
            }
            base_luma = lsum / sample_uvs.len() as f64;
        }
    }

    if let Some(mrt) = pbr.metallic_roughness_texture() {
        let img = &images[mrt.texture().source().index()];
        if tex_dim.is_none() {
            tex_dim = Some((img.width, img.height));
        }
        if !sample_uvs.is_empty() {
            let mut rsum = 0.0;
            let mut msum = 0.0;
            for &uv in &sample_uvs {
                let rgb = sample_gltf_image(img, uv.x, uv.y);
                // glTF ORM: G = roughness, B = metallic
                rsum += rgb[1] * pbr.roughness_factor() as f64;
                msum += rgb[2] * pbr.metallic_factor() as f64;
            }
            rough = rsum / sample_uvs.len() as f64;
            metal = msum / sample_uvs.len() as f64;
        }
    }

    if let Some(emt) = mat.emissive_texture() {
        let img = &images[emt.texture().source().index()];
        if !sample_uvs.is_empty() {
            let mut emax = 0.0_f64;
            for &uv in &sample_uvs {
                let rgb = sample_gltf_image(img, uv.x, uv.y);
                let v = (rgb[0] * ef[0] as f64)
                    .max(rgb[1] * ef[1] as f64)
                    .max(rgb[2] * ef[2] as f64)
                    * estrength;
                emax = emax.max(v);
            }
            // When emissiveTexture is bound, emissiveFactor multiplies the texture (so replace, don't max!)
            peak_emissive = emax;
        }
    }

    (base_luma, rough, metal, peak_emissive, tex_dim)
}

fn sample_gltf_image(img: &gltf::image::Data, u: f64, v: f64) -> [f64; 3] {
    let x = ((u.rem_euclid(1.0) * (img.width.saturating_sub(1)) as f64).round() as usize)
        .min(img.width.saturating_sub(1) as usize);
    let y = ((v.rem_euclid(1.0) * (img.height.saturating_sub(1)) as f64).round() as usize)
        .min(img.height.saturating_sub(1) as usize);
    let bpp = match img.format {
        gltf::image::Format::R8 => 1,
        gltf::image::Format::R8G8 => 2,
        gltf::image::Format::R8G8B8 => 3,
        gltf::image::Format::R8G8B8A8 => 4,
        _ => 4,
    };
    let idx = (y * img.width as usize + x) * bpp;
    if idx + bpp > img.pixels.len() {
        return [0.5, 0.5, 0.5];
    }
    match bpp {
        1 => {
            let g = img.pixels[idx] as f64 / 255.0;
            [g, g, g]
        }
        2 => [
            img.pixels[idx] as f64 / 255.0,
            img.pixels[idx + 1] as f64 / 255.0,
            0.0,
        ],
        _ => [
            img.pixels[idx] as f64 / 255.0,
            img.pixels[idx + 1] as f64 / 255.0,
            img.pixels[idx + 2] as f64 / 255.0,
        ],
    }
}

fn inspect_normal_image_at_uvs(img: &gltf::image::Data, uvs: &[glam::DVec2]) -> (f64, f64) {
    if uvs.is_empty() {
        return (1.0, 0.0);
    }
    let mut z_sum = 0.0;
    let mut bad_len = 0usize;
    for &uv in uvs {
        let rgb = sample_gltf_image(img, uv.x, uv.y);
        let nx = rgb[0] * 2.0 - 1.0;
        let ny = rgb[1] * 2.0 - 1.0;
        let nz = rgb[2] * 2.0 - 1.0;
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        z_sum += nz;
        if !(0.65..=1.35).contains(&len) {
            bad_len += 1;
        }
    }
    (z_sum / uvs.len() as f64, bad_len as f64 / uvs.len() as f64)
}

fn compute_texel_density_and_stretch(
    m: &crate::mesh::TriMesh,
    tw: f64,
    th: f64,
) -> (Option<f64>, Option<f64>) {
    let mut total_3d_area = 0.0;
    let mut total_px_area = 0.0;
    let mut tri_tds = Vec::new();

    for t in &m.tris {
        let a = m.verts[t[0]];
        let b = m.verts[t[1]];
        let c = m.verts[t[2]];
        let area_3d = 0.5 * (b - a).cross(c - a).length();
        if area_3d < 1e-9 {
            continue;
        }
        let ua = m.uvs[t[0]];
        let ub = m.uvs[t[1]];
        let uc = m.uvs[t[2]];
        let e1 = glam::DVec2::new((ub.x - ua.x) * tw, (ub.y - ua.y) * th);
        let e2 = glam::DVec2::new((uc.x - ua.x) * tw, (uc.y - ua.y) * th);
        let area_px = 0.5 * e1.perp_dot(e2).abs();
        total_3d_area += area_3d;
        total_px_area += area_px;
        if area_px > 1e-6 {
            tri_tds.push((area_px / area_3d).sqrt());
        }
    }
    if total_3d_area <= 1e-9 || total_px_area <= 1e-6 {
        return (None, None);
    }
    let td = (total_px_area / total_3d_area).sqrt();
    let stretch = if tri_tds.len() >= 10 {
        tri_tds.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p50 = tri_tds[tri_tds.len() / 2].max(1e-6);
        let p95 = tri_tds[(tri_tds.len() * 95) / 100];
        let p05 = tri_tds[(tri_tds.len() * 5) / 100].max(1e-6);
        Some((p95 / p50).max(p50 / p05))
    } else {
        Some(1.0)
    };
    (Some(td), stretch)
}

fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

struct DecalTarget {
    name: Option<String>,
    part_name: Option<String>,
    origin_bp: Option<glam::DVec3>,
    size_mm: Option<[f64; 2]>,
    px_per_mm: Option<f64>,
    px_size: Option<[u64; 2]>,
    written_texels: Option<u64>,
    from_baked: bool,
}

fn collect_decals_from_extras(
    raw: Option<&gltf::json::extras::RawValue>,
    fallback_node: Option<&str>,
    scale_from_m: f64,
    out: &mut Vec<DecalTarget>,
) {
    let Some(r) = raw else { return };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(r.get()) else {
        return;
    };
    for key in ["sculta_decals", "baked_decals"] {
        let Some(arr) = val.get(key).and_then(|v| v.as_array()) else {
            continue;
        };
        let from_baked = key == "baked_decals";
        for item in arr {
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let part_name = item
                .get("part")
                .or_else(|| item.get("target_part"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .or_else(|| fallback_node.map(|s| s.to_string()));
            let origin_bp = item.get("origin").and_then(|v| v.as_array()).and_then(|a| {
                if a.len() == 3 {
                    Some(
                        glam::DVec3::new(a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?)
                            * scale_from_m,
                    )
                } else {
                    None
                }
            });
            let px_per_mm = item.get("px_per_mm").and_then(|v| v.as_f64());
            let px_size = item.get("px_size").and_then(|v| v.as_array()).and_then(|a| {
                if a.len() == 2 {
                    Some([a[0].as_u64()?, a[1].as_u64()?])
                } else {
                    None
                }
            });
            let size_mm = item
                .get("size")
                .and_then(|v| v.as_array())
                .and_then(|a| {
                    if a.len() >= 2 {
                        let w = a[0].as_f64()?.abs() * 1000.0;
                        let h = a[1].as_f64()?.abs() * 1000.0;
                        (w.is_finite() && h.is_finite() && w > 1e-3 && h > 1e-3).then_some([w, h])
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    let d = px_per_mm.filter(|v| v.is_finite() && *v > 1e-6)?;
                    let [pw, ph] = px_size?;
                    (pw > 0 && ph > 0).then_some([pw as f64 / d, ph as f64 / d])
                });
            let written_texels = item.get("written_texels").and_then(|v| v.as_u64());
            out.push(DecalTarget {
                name,
                part_name,
                origin_bp,
                size_mm,
                px_per_mm,
                px_size,
                written_texels,
                from_baked,
            });
        }
    }
}

fn extract_decal_targets(doc: &gltf::Document, scale_from_m: f64) -> Vec<DecalTarget> {
    let mut out = Vec::new();
    collect_decals_from_extras(
        doc.as_json().asset.extras.as_deref(),
        None,
        scale_from_m,
        &mut out,
    );
    for sc in doc.scenes() {
        collect_decals_from_extras(sc.extras().as_deref(), None, scale_from_m, &mut out);
    }
    for n in doc.nodes() {
        collect_decals_from_extras(n.extras().as_deref(), n.name(), scale_from_m, &mut out);
    }
    out
}

fn decal_matches_mesh(
    t: &DecalTarget,
    m: &crate::mesh::TriMesh,
    bp_part_id: Option<&str>,
    pad_aabb: &crate::mesh::Aabb,
) -> bool {
    if let Some(ref pn) = t.part_name {
        // Exact match only (no suffix matching that hides unqualified child instance targets!)
        pn == &m.name
            || pn == &m.node_name
            || bp_part_id.map(|id| id == pn).unwrap_or(false)
    } else if let Some(orig) = t.origin_bp {
        orig.x >= pad_aabb.min[0]
            && orig.x <= pad_aabb.max[0]
            && orig.y >= pad_aabb.min[1]
            && orig.y <= pad_aabb.max[1]
            && orig.z >= pad_aabb.min[2]
            && orig.z <= pad_aabb.max[2]
    } else {
        false
    }
}

fn mesh_has_decal(
    m: &crate::mesh::TriMesh,
    bp_part_id: Option<&str>,
    targets: &[DecalTarget],
) -> bool {
    let pad_aabb = m.aabb.expanded_by(2.5);
    targets
        .iter()
        .any(|t| decal_matches_mesh(t, m, bp_part_id, &pad_aabb))
}

fn decals_for_mesh<'a>(
    m: &crate::mesh::TriMesh,
    bp_part_id: Option<&str>,
    targets: &'a [DecalTarget],
) -> Vec<&'a DecalTarget> {
    let pad_aabb = m.aabb.expanded_by(2.5);
    let matched: Vec<&'a DecalTarget> = targets
        .iter()
        .filter(|t| decal_matches_mesh(t, m, bp_part_id, &pad_aabb))
        .collect();
    let baked_names: std::collections::HashSet<&str> = matched
        .iter()
        .filter(|t| t.from_baked)
        .filter_map(|t| t.name.as_deref())
        .collect();
    matched
        .into_iter()
        .filter(|t| {
            t.from_baked
                || t.name
                    .as_deref()
                    .map(|n| !baked_names.contains(n))
                    .unwrap_or(baked_names.is_empty())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::parse_blueprint_toml;
    use crate::solve::solve_blueprint;

    struct TestMatSpec<'a> {
        name: &'a str,
        image_index: Option<usize>,
    }

    struct TestBoxSpec<'a> {
        name: &'a str,
        center_m: [f32; 3],
        size_m: [f32; 3],
        uv_scale: f32,
        mat_index: usize,
    }

    fn write_custom_glb(
        path: &Path,
        images_wh: &[(u32, u32)],
        mats: &[TestMatSpec<'_>],
        boxes: &[TestBoxSpec<'_>],
        asset_extras: Option<serde_json::Value>,
    ) {
        let mut bin = Vec::<u8>::new();
        let mut buffer_views = Vec::<serde_json::Value>::new();
        let mut accessors = Vec::<serde_json::Value>::new();
        let mut meshes = Vec::<serde_json::Value>::new();
        let mut nodes = Vec::<serde_json::Value>::new();

        let push_bv = |bin: &mut Vec<u8>,
                       bvs: &mut Vec<serde_json::Value>,
                       bytes: &[u8],
                       target: Option<u32>|
         -> usize {
            while !bin.len().is_multiple_of(4) {
                bin.push(0);
            }
            let off = bin.len();
            bin.extend_from_slice(bytes);
            let mut v = serde_json::json!({
                "buffer": 0,
                "byteOffset": off,
                "byteLength": bytes.len()
            });
            if let Some(t) = target {
                v["target"] = serde_json::json!(t);
            }
            bvs.push(v);
            bvs.len() - 1
        };

        for (bi, b) in boxes.iter().enumerate() {
            let hx = b.size_m[0] * 0.5;
            let hy = b.size_m[1] * 0.5;
            let hz = b.size_m[2] * 0.5;
            let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
                ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
                ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
                ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
                ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
                ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
                ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
            ];
            let mut pos_b = Vec::new();
            let mut nrm_b = Vec::new();
            let mut uv_b = Vec::new();
            let mut idx_b = Vec::new();
            let mut pmin = [f32::INFINITY; 3];
            let mut pmax = [f32::NEG_INFINITY; 3];
            let s = b.uv_scale;
            let q_uv = [[0.0f32, 0.0], [s, 0.0], [s, s], [0.0, s]];
            for (fi, (n, quad)) in faces.iter().enumerate() {
                let base = (fi * 4) as u16;
                for vi in 0..4 {
                    let p = [
                        b.center_m[0] + quad[vi][0],
                        b.center_m[1] + quad[vi][1],
                        b.center_m[2] + quad[vi][2],
                    ];
                    for k in 0..3 {
                        pmin[k] = pmin[k].min(p[k]);
                        pmax[k] = pmax[k].max(p[k]);
                        pos_b.extend_from_slice(&p[k].to_le_bytes());
                        nrm_b.extend_from_slice(&n[k].to_le_bytes());
                    }
                    uv_b.extend_from_slice(&q_uv[vi][0].to_le_bytes());
                    uv_b.extend_from_slice(&q_uv[vi][1].to_le_bytes());
                }
                for &i in &[base, base + 1, base + 2, base, base + 2, base + 3] {
                    idx_b.extend_from_slice(&i.to_le_bytes());
                }
            }
            let bv_p = push_bv(&mut bin, &mut buffer_views, &pos_b, Some(34962));
            let bv_n = push_bv(&mut bin, &mut buffer_views, &nrm_b, Some(34962));
            let bv_u = push_bv(&mut bin, &mut buffer_views, &uv_b, Some(34962));
            let bv_i = push_bv(&mut bin, &mut buffer_views, &idx_b, Some(34963));
            let a_p = accessors.len();
            accessors.push(serde_json::json!({"bufferView": bv_p, "componentType": 5126, "count": 24, "type": "VEC3", "min": pmin, "max": pmax}));
            let a_n = accessors.len();
            accessors.push(serde_json::json!({"bufferView": bv_n, "componentType": 5126, "count": 24, "type": "VEC3"}));
            let a_u = accessors.len();
            accessors.push(serde_json::json!({"bufferView": bv_u, "componentType": 5126, "count": 24, "type": "VEC2"}));
            let a_i = accessors.len();
            accessors.push(serde_json::json!({"bufferView": bv_i, "componentType": 5123, "count": 36, "type": "SCALAR"}));
            meshes.push(serde_json::json!({
                "name": b.name,
                "primitives": [{
                    "attributes": { "POSITION": a_p, "NORMAL": a_n, "TEXCOORD_0": a_u },
                    "indices": a_i,
                    "material": b.mat_index
                }]
            }));
            nodes.push(serde_json::json!({ "name": b.name, "mesh": bi }));
        }

        let mut gltf_images = Vec::new();
        let mut gltf_textures = Vec::new();
        for (idx, &(w, h)) in images_wh.iter().enumerate() {
            let img = image::RgbImage::from_pixel(w, h, image::Rgb([140, 140, 140]));
            let mut png_bytes = Vec::new();
            img.write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
                .unwrap();
            let bv_img = push_bv(&mut bin, &mut buffer_views, &png_bytes, None);
            gltf_images.push(serde_json::json!({ "bufferView": bv_img, "mimeType": "image/png" }));
            gltf_textures.push(serde_json::json!({ "source": idx }));
        }

        let mut gltf_mats = Vec::new();
        for m in mats {
            let mut pbr = serde_json::json!({
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.65
            });
            if let Some(ti) = m.image_index {
                pbr["baseColorTexture"] = serde_json::json!({ "index": ti });
            }
            gltf_mats.push(serde_json::json!({
                "name": m.name,
                "pbrMetallicRoughness": pbr
            }));
        }

        let mut gltf = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": (0..nodes.len()).collect::<Vec<_>>() }],
            "nodes": nodes,
            "meshes": meshes,
            "materials": gltf_mats,
            "images": gltf_images,
            "textures": gltf_textures,
            "accessors": accessors,
            "bufferViews": buffer_views,
            "buffers": [{ "byteLength": 0 }]
        });
        if let Some(ex) = asset_extras {
            gltf["asset"]["extras"] = ex;
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        gltf["buffers"][0]["byteLength"] = serde_json::json!(bin.len());
        let mut jb = serde_json::to_vec(&gltf).unwrap();
        while !jb.len().is_multiple_of(4) {
            jb.push(b' ');
        }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&0x46546C67u32.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        out.extend_from_slice(&jb);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E4942u32.to_le_bytes());
        out.extend_from_slice(&bin);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn required_decal_px_per_mm_scales_large_prints_and_retains_small_labels() {
        // Small labels <= 70 mm strictly retain 14.0 px/mm
        assert_eq!(required_decal_px_per_mm(30.0, false, None), 14.0);
        assert_eq!(required_decal_px_per_mm(40.0, false, None), 14.0);
        assert_eq!(required_decal_px_per_mm(70.0, false, None), 14.0);

        // Just above 70 mm caps cleanly at 7.0 px/mm
        assert_eq!(required_decal_px_per_mm(71.0, false, None), 7.0);

        // Medium to large prints scale inversely to retain >= 512 px along the major span
        assert!((required_decal_px_per_mm(150.0, false, None) - (512.0 / 150.0)).abs() < 1e-6);
        assert!((required_decal_px_per_mm(413.0, false, None) - (512.0 / 413.0)).abs() < 1e-6);
        assert!((required_decal_px_per_mm(800.0, false, None) - 0.64).abs() < 1e-6);

        // Very large architectural signage floors at 0.50 px/mm
        assert_eq!(required_decal_px_per_mm(1200.0, false, None), 0.50);
        assert_eq!(required_decal_px_per_mm(2500.0, false, None), 0.50);

        // Internal parts retain 4.5 for small labels and scale down for large panels
        assert_eq!(required_decal_px_per_mm(40.0, true, None), 4.5);
        assert!((required_decal_px_per_mm(800.0, true, None) - (0.64 * 0.65)).abs() < 1e-6);

        // Explicit budget override still honored; 0.0 disables
        assert_eq!(required_decal_px_per_mm(800.0, false, Some(0.0)), 0.0);
        assert_eq!(required_decal_px_per_mm(800.0, false, Some(2.5)), 2.5);
        assert_eq!(required_decal_px_per_mm(40.0, false, Some(18.0)), 18.0);
    }

    #[test]
    fn standalone_direct_maps_excluded_from_shared_atlas_density_ratio() {
        let tmp = std::env::temp_dir().join("bd_vtex_standalone_vs_shared");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let glb = tmp.join("cafe_standalone.glb");

        // Room shared atlas (image 0, 512x512) has 2 balanced room parts (~0.10 px/mm, ratio ~1.0x),
        // while 2 standalone menu prints (ExcludedPBR_menu_fall & ExcludedPBR_menu_notcoffee,
        // image 1, 768x768) have ~1.28 px/mm (>10x higher!). Also include one generic unique-material
        // standalone map (image 2, 512x512).
        write_custom_glb(
            &glb,
            &[(512, 512), (768, 768), (512, 512)],
            &[
                TestMatSpec { name: "BakedPBR", image_index: Some(0) },
                TestMatSpec { name: "ExcludedPBR_menu_fall", image_index: Some(1) },
                TestMatSpec { name: "ExcludedPBR_menu_notcoffee", image_index: Some(1) },
                TestMatSpec { name: "poster_unique_mat", image_index: Some(2) },
            ],
            &[
                // floor: 2000x2000x50 mm, uv_scale 0.40 -> ~0.102 px/mm
                TestBoxSpec { name: "floor_slab", center_m: [0.0, 0.025, 0.0], size_m: [2.0, 0.05, 2.0], uv_scale: 0.40, mat_index: 0 },
                // counter: 1000x1000x50 mm, uv_scale 0.20 -> ~0.102 px/mm
                TestBoxSpec { name: "counter_body", center_m: [0.0, 0.5, 0.0], size_m: [1.0, 0.05, 1.0], uv_scale: 0.20, mat_index: 0 },
                // menu boards: 800x450x20 mm, uv_scale 1.0 on 768x768 -> ~1.5 px/mm (>14x room!)
                TestBoxSpec { name: "menu_fall", center_m: [0.0, 1.5, 0.0], size_m: [0.8, 0.45, 0.02], uv_scale: 1.0, mat_index: 1 },
                TestBoxSpec { name: "menu_notcoffee", center_m: [1.0, 1.5, 0.0], size_m: [0.8, 0.45, 0.02], uv_scale: 1.0, mat_index: 2 },
                // generic standalone poster: 400x300x10 mm, uv_scale 1.0 on 512x512 -> ~1.5 px/mm
                TestBoxSpec { name: "poster_art", center_m: [-1.0, 1.5, 0.0], size_m: [0.4, 0.3, 0.01], uv_scale: 1.0, mat_index: 3 },
            ],
            None,
        );

        let spec = parse_blueprint_toml(
            r#"
[meta]
name = "cafe_standalone"
units = "mm"
[envelope]
shape = "box"
width = 4000.0
height = 2500.0
depth = 4000.0
[[parts]]
id = "floor_slab"
role = "structure"
shape = "box"
pos = [0.0, 25.0, 0.0]
size = [2000.0, 50.0, 2000.0]
material_class = "matte_polymer"
[[parts]]
id = "counter_body"
role = "structure"
shape = "box"
pos = [0.0, 500.0, 0.0]
size = [1000.0, 50.0, 1000.0]
material_class = "matte_polymer"
[[parts]]
id = "menu_fall"
role = "structure"
shape = "box"
pos = [0.0, 1500.0, 0.0]
size = [800.0, 450.0, 20.0]
material_class = "matte_polymer"
[[parts]]
id = "menu_notcoffee"
role = "structure"
shape = "box"
pos = [1000.0, 1500.0, 0.0]
size = [800.0, 450.0, 20.0]
material_class = "matte_polymer"
[[parts]]
id = "poster_art"
role = "structure"
shape = "box"
pos = [-1000.0, 1500.0, 0.0]
size = [400.0, 300.0, 10.0]
material_class = "matte_polymer"
"#,
        )
        .unwrap();
        let solved = solve_blueprint(&spec).unwrap();
        let rep = verify_textures(&glb, &solved, &spec.meta.budget, &spec.material_rules).unwrap();

        assert!(
            !rep.defects.iter().any(|d| d.category == "texel_density_mismatch"),
            "standalone maps must not trigger shared-atlas texel_density_mismatch: {:?}",
            rep.defects
        );
        assert!(
            rep.texel_density_ratio.unwrap_or(99.0) <= 1.25,
            "expected shared BakedPBR ratio ~1.0x, got {:?}",
            rep.texel_density_ratio
        );
        // Standalone meshes still report individual texel density metrics
        let mf = rep.mesh_metrics.iter().find(|m| m.mesh_name == "menu_fall").unwrap();
        assert!(mf.texel_density_px_per_mm.unwrap_or(0.0) > 1.0);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn shared_atlas_density_mismatch_not_waived_and_hint_actionable() {
        let tmp = std::env::temp_dir().join("bd_vtex_shared_mismatch");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let glb = tmp.join("shared_mismatch.glb");

        // Two meshes sharing the SAME atlas image via two different glTF materials (stronger test):
        // big_wall has low density while small_trim has ~8x higher density on the same shared atlas.
        write_custom_glb(
            &glb,
            &[(512, 512)],
            &[
                TestMatSpec { name: "BakedPBR_a", image_index: Some(0) },
                TestMatSpec { name: "BakedPBR_b", image_index: Some(0) },
            ],
            &[
                TestBoxSpec { name: "big_wall", center_m: [0.0, 0.5, 0.0], size_m: [1.0, 1.0, 0.1], uv_scale: 0.25, mat_index: 0 },
                TestBoxSpec { name: "small_trim", center_m: [0.0, 0.1, 0.2], size_m: [0.1, 0.1, 0.01], uv_scale: 0.25, mat_index: 1 },
            ],
            None,
        );

        let spec = parse_blueprint_toml(
            r#"
[meta]
name = "shared_mismatch"
units = "mm"
[envelope]
shape = "box"
width = 1200.0
height = 1200.0
depth = 400.0
[[parts]]
id = "big_wall"
role = "structure"
shape = "box"
pos = [0.0, 500.0, 0.0]
size = [1000.0, 1000.0, 100.0]
material_class = "matte_polymer"
[[parts]]
id = "small_trim"
role = "structure"
shape = "box"
pos = [0.0, 100.0, 200.0]
size = [100.0, 100.0, 10.0]
material_class = "matte_polymer"
"#,
        )
        .unwrap();
        let solved = solve_blueprint(&spec).unwrap();
        let rep = verify_textures(&glb, &solved, &spec.meta.budget, &spec.material_rules).unwrap();

        let defect = rep
            .defects
            .iter()
            .find(|d| d.category == "texel_density_mismatch")
            .expect("real shared-atlas mismatch MUST NOT be waived");
        assert!(defect.measured.unwrap_or(0.0) > 8.0);
        let hint = defect.suggestion.as_deref().unwrap_or("");
        assert!(
            hint.contains("texel_weight") && hint.contains("base_color_map"),
            "expected actionable rebalancing/dedicated-map hint, got: {hint}"
        );
        assert!(
            !hint.contains("exclude_from_atlas"),
            "hint must not blindly tell authors to add exclude_from_atlas: {hint}"
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn multi_atlas_checks_each_shared_group_independently() {
        let tmp = std::env::temp_dir().join("bd_vtex_multi_atlas");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let spec = parse_blueprint_toml(
            r#"
[meta]
name = "multi_atlas"
units = "mm"
[envelope]
shape = "box"
width = 3000.0
height = 2000.0
depth = 3000.0
[[parts]]
id = "room_a"
role = "structure"
shape = "box"
pos = [0.0, 500.0, 0.0]
size = [2000.0, 1000.0, 50.0]
material_class = "matte_polymer"
[[parts]]
id = "room_b"
role = "structure"
shape = "box"
pos = [0.0, 500.0, 1000.0]
size = [2000.0, 1000.0, 50.0]
material_class = "matte_polymer"
[[parts]]
id = "menu_a"
role = "structure"
shape = "box"
pos = [0.0, 1500.0, 0.0]
size = [800.0, 450.0, 20.0]
material_class = "matte_polymer"
[[parts]]
id = "menu_b"
role = "structure"
shape = "box"
pos = [900.0, 1500.0, 0.0]
size = [800.0, 450.0, 20.0]
material_class = "matte_polymer"
"#,
        )
        .unwrap();
        let solved = solve_blueprint(&spec).unwrap();

        // Case 1: Dedicated menu atlas is ~10x denser than room atlas, both internally uniform -> PASS
        let glb_ok = tmp.join("balanced_multi.glb");
        write_custom_glb(
            &glb_ok,
            &[(512, 512), (1024, 1024)],
            &[
                TestMatSpec { name: "BakedPBR_room", image_index: Some(0) },
                TestMatSpec { name: "BakedPBR_menus", image_index: Some(1) },
            ],
            &[
                TestBoxSpec { name: "room_a", center_m: [0.0, 0.5, 0.0], size_m: [2.0, 1.0, 0.05], uv_scale: 0.25, mat_index: 0 },
                TestBoxSpec { name: "room_b", center_m: [0.0, 0.5, 1.0], size_m: [2.0, 1.0, 0.05], uv_scale: 0.25, mat_index: 0 },
                TestBoxSpec { name: "menu_a", center_m: [0.0, 1.5, 0.0], size_m: [0.8, 0.45, 0.02], uv_scale: 0.50, mat_index: 1 },
                TestBoxSpec { name: "menu_b", center_m: [0.9, 1.5, 0.0], size_m: [0.8, 0.45, 0.02], uv_scale: 0.50, mat_index: 1 },
            ],
            None,
        );
        let rep_ok = verify_textures(&glb_ok, &solved, &spec.meta.budget, &spec.material_rules).unwrap();
        assert!(!rep_ok.defects.iter().any(|d| d.category == "texel_density_mismatch"));

        // Case 2: Menu atlas internally skewed 5x (menu_a vs menu_b) -> MUST FAIL P1
        let glb_bad = tmp.join("skewed_menu_atlas.glb");
        write_custom_glb(
            &glb_bad,
            &[(512, 512), (1024, 1024)],
            &[
                TestMatSpec { name: "BakedPBR_room", image_index: Some(0) },
                TestMatSpec { name: "BakedPBR_menus", image_index: Some(1) },
            ],
            &[
                TestBoxSpec { name: "room_a", center_m: [0.0, 0.5, 0.0], size_m: [2.0, 1.0, 0.05], uv_scale: 0.25, mat_index: 0 },
                TestBoxSpec { name: "room_b", center_m: [0.0, 0.5, 1.0], size_m: [2.0, 1.0, 0.05], uv_scale: 0.25, mat_index: 0 },
                TestBoxSpec { name: "menu_a", center_m: [0.0, 1.5, 0.0], size_m: [0.8, 0.45, 0.02], uv_scale: 0.15, mat_index: 1 },
                TestBoxSpec { name: "menu_b", center_m: [0.9, 1.5, 0.0], size_m: [0.8, 0.45, 0.02], uv_scale: 0.75, mat_index: 1 },
            ],
            None,
        );
        let rep_bad = verify_textures(&glb_bad, &solved, &spec.meta.budget, &spec.material_rules).unwrap();
        assert!(
            rep_bad.defects.iter().any(|d| d.category == "texel_density_mismatch" && d.message.contains("BakedPBR_menus")),
            "expected BakedPBR_menus intra-atlas mismatch defect, got {:?}",
            rep_bad.defects
        );
        assert!(rep_bad.texel_density_ratio.unwrap_or(0.0) >= 4.9);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn large_print_decal_passes_when_crisp_and_fails_when_blurry() {
        let tmp = std::env::temp_dir().join("bd_vtex_large_print_decal");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let spec = parse_blueprint_toml(
            r#"
[meta]
name = "cafe_menu_board"
units = "mm"
[envelope]
shape = "box"
width = 1000.0
height = 600.0
depth = 100.0
[[parts]]
id = "menu_screen_1"
role = "structure"
shape = "box"
pos = [0.0, 300.0, 0.0]
size = [800.0, 450.0, 20.0]
material_class = "matte_polymer"
"#,
        )
        .unwrap();
        let solved = solve_blueprint(&spec).unwrap();

        // Crisp 800x450 mm menu (0.96 px/mm -> 768x432 px >= 0.64 px/mm floor) -> PASS
        let glb_crisp = tmp.join("crisp_menu.glb");
        write_custom_glb(
            &glb_crisp,
            &[(512, 512)],
            &[TestMatSpec { name: "BakedPBR_menus", image_index: Some(0) }],
            &[TestBoxSpec { name: "menu_screen_1", center_m: [0.0, 0.3, 0.0], size_m: [0.8, 0.45, 0.02], uv_scale: 1.0, mat_index: 0 }],
            Some(serde_json::json!({
                "baked_decals": [{
                    "name": "menu_fall",
                    "part": "menu_screen_1",
                    "px_per_mm": 0.96,
                    "px_size": [768, 432],
                    "written_texels": 331776
                }]
            })),
        );
        let rep_crisp = verify_textures(&glb_crisp, &solved, &spec.meta.budget, &spec.material_rules).unwrap();
        assert!(
            !rep_crisp.defects.iter().any(|d| d.category == "decal_low_texel_density"),
            "crisp 768x432 menu on 800x450mm board should pass: {:?}",
            rep_crisp.defects
        );

        // Blurry room-atlas 800x450 mm menu (0.14 px/mm -> 112x63 px < 0.64 px/mm) -> MUST FAIL P1
        let glb_blurry = tmp.join("blurry_menu.glb");
        write_custom_glb(
            &glb_blurry,
            &[(512, 512)],
            &[TestMatSpec { name: "BakedPBR", image_index: Some(0) }],
            &[TestBoxSpec { name: "menu_screen_1", center_m: [0.0, 0.3, 0.0], size_m: [0.8, 0.45, 0.02], uv_scale: 0.15, mat_index: 0 }],
            Some(serde_json::json!({
                "baked_decals": [{
                    "name": "menu_fall",
                    "part": "menu_screen_1",
                    "px_per_mm": 0.14,
                    "px_size": [112, 63],
                    "written_texels": 7056
                }]
            })),
        );
        let rep_blurry = verify_textures(&glb_blurry, &solved, &spec.meta.budget, &spec.material_rules).unwrap();
        let d = rep_blurry
            .defects
            .iter()
            .find(|d| d.category == "decal_low_texel_density")
            .expect("blurry 0.14 px/mm menu MUST fail decal_low_texel_density");
        assert!(d.suggestion.as_deref().unwrap_or("").contains("base_color_map"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn small_label_on_large_host_part_retains_14_px_per_mm_floor() {
        let tmp = std::env::temp_dir().join("bd_vtex_small_label_large_host");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let spec = parse_blueprint_toml(
            r#"
[meta]
name = "counter_with_badge"
units = "mm"
[envelope]
shape = "box"
width = 2200.0
height = 1000.0
depth = 800.0
[[parts]]
id = "counter_body"
role = "structure"
shape = "box"
pos = [0.0, 450.0, 0.0]
size = [2000.0, 900.0, 600.0]
material_class = "matte_polymer"
"#,
        )
        .unwrap();
        let solved = solve_blueprint(&spec).unwrap();

        // Tiny 35x15 mm rating badge on a 2000 mm counter baked at only 4.0 px/mm (140x60 px) -> MUST FAIL (< 14.0 px/mm)
        let glb_low = tmp.join("small_badge_low.glb");
        write_custom_glb(
            &glb_low,
            &[(512, 512)],
            &[TestMatSpec { name: "BakedPBR", image_index: Some(0) }],
            &[TestBoxSpec { name: "counter_body", center_m: [0.0, 0.45, 0.0], size_m: [2.0, 0.9, 0.6], uv_scale: 0.5, mat_index: 0 }],
            Some(serde_json::json!({
                "baked_decals": [{
                    "name": "brand_badge",
                    "part": "counter_body",
                    "px_per_mm": 4.0,
                    "px_size": [140, 60],
                    "written_texels": 8400
                }]
            })),
        );
        let rep_low = verify_textures(&glb_low, &solved, &spec.meta.budget, &spec.material_rules).unwrap();
        let d = rep_low
            .defects
            .iter()
            .find(|d| d.category == "decal_low_texel_density")
            .expect("35mm small label on 2000mm host MUST still require >= 14 px/mm");
        assert_eq!(d.expected.as_deref(), Some(">= 14.00 px/mm"));

        // Same 35x15 mm badge at 15.0 px/mm (525x225 px) -> PASS
        let glb_hi = tmp.join("small_badge_hi.glb");
        write_custom_glb(
            &glb_hi,
            &[(512, 512)],
            &[TestMatSpec { name: "BakedPBR", image_index: Some(0) }],
            &[TestBoxSpec { name: "counter_body", center_m: [0.0, 0.45, 0.0], size_m: [2.0, 0.9, 0.6], uv_scale: 0.5, mat_index: 0 }],
            Some(serde_json::json!({
                "baked_decals": [{
                    "name": "brand_badge",
                    "part": "counter_body",
                    "px_per_mm": 15.0,
                    "px_size": [525, 225],
                    "written_texels": 118125
                }]
            })),
        );
        let rep_hi = verify_textures(&glb_hi, &solved, &spec.meta.budget, &spec.material_rules).unwrap();
        assert!(!rep_hi.defects.iter().any(|d| d.category == "decal_low_texel_density"));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn merged_layout_preserves_per_solid_material_classes_and_still_catches_bad_metallic() {
        let tmp = std::env::temp_dir().join("bd_vtex_merged_layout_classes");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let spec = parse_blueprint_toml(
            r#"
[meta]
name = "merged_layout_pbr"
units = "m"
[layout]
merge_layers = true
palette = { shade = "metal:414850", coat = "64686c", tread = "rubber:21252a" }
solids = """
:fixed
s0 shade box 0.4,0.2,0.2 x=0 y=0.2 z=0 r=0.01
s1 coat box 0.3,0.15,0.18 x=0 y=0.35 z=0 r=0.01
s2 tread box 0.2,0.1,0.18 x=0 y=0.05 z=0 r=0.01
"""
"#,
        )
        .unwrap();
        let solved = solve_blueprint(&spec).unwrap();
        assert_eq!(solved.mesh_material_classes.get("s0"), Some(&MaterialClass::AnodizedMetal));
        assert_eq!(solved.mesh_material_classes.get("s1"), Some(&MaterialClass::MattePolymer));
        assert_eq!(solved.mesh_material_classes.get("s2"), Some(&MaterialClass::DarkRubber));

        let write_raw_pbr_glb = |path: &Path, m_s0: f64, r_s0: f64, m_s1: f64, r_s1: f64, m_s2: f64, r_s2: f64| {
            let mut bin: Vec<u8> = Vec::new();
            let mut bvs = Vec::new();
            let mut accs = Vec::new();
            let mut meshes = Vec::new();
            let mut nodes = Vec::new();
            let specs = [
                ("s0", [0.0f32, 0.2, 0.0], [0.4f32, 0.2, 0.2], 0usize),
                ("s1", [0.0f32, 0.35, 0.0], [0.3f32, 0.15, 0.18], 1usize),
                ("s2", [0.0f32, 0.05, 0.0], [0.2f32, 0.1, 0.18], 2usize),
            ];
            for (bi, (name, c, sz, mat_idx)) in specs.iter().enumerate() {
                let (hx, hy, hz) = (sz[0] * 0.5, sz[1] * 0.5, sz[2] * 0.5);
                let verts: [[f32; 3]; 8] = [
                    [c[0] - hx, c[1] - hy, c[2] - hz],
                    [c[0] + hx, c[1] - hy, c[2] - hz],
                    [c[0] + hx, c[1] + hy, c[2] - hz],
                    [c[0] - hx, c[1] + hy, c[2] - hz],
                    [c[0] - hx, c[1] - hy, c[2] + hz],
                    [c[0] + hx, c[1] - hy, c[2] + hz],
                    [c[0] + hx, c[1] + hy, c[2] + hz],
                    [c[0] - hx, c[1] + hy, c[2] + hz],
                ];
                let idx: [u16; 36] = [
                    0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 2, 3, 7, 2, 7, 6,
                    0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
                ];
                let mut pos_b = Vec::new();
                let mut pmin = [f32::INFINITY; 3];
                let mut pmax = [f32::NEG_INFINITY; 3];
                for v in &verts {
                    for k in 0..3 {
                        pmin[k] = pmin[k].min(v[k]);
                        pmax[k] = pmax[k].max(v[k]);
                        pos_b.extend_from_slice(&v[k].to_le_bytes());
                    }
                }
                let mut idx_b = Vec::new();
                for i in idx {
                    idx_b.extend_from_slice(&i.to_le_bytes());
                }
                let off_p = bin.len();
                bin.extend_from_slice(&pos_b);
                while !bin.len().is_multiple_of(4) { bin.push(0); }
                let bv_p = bvs.len();
                bvs.push(serde_json::json!({"buffer": 0, "byteOffset": off_p, "byteLength": pos_b.len(), "target": 34962}));
                let off_i = bin.len();
                bin.extend_from_slice(&idx_b);
                while !bin.len().is_multiple_of(4) { bin.push(0); }
                let bv_i = bvs.len();
                bvs.push(serde_json::json!({"buffer": 0, "byteOffset": off_i, "byteLength": idx_b.len(), "target": 34963}));
                let a_p = accs.len();
                accs.push(serde_json::json!({"bufferView": bv_p, "componentType": 5126, "count": 8, "type": "VEC3", "min": pmin, "max": pmax}));
                let a_i = accs.len();
                accs.push(serde_json::json!({"bufferView": bv_i, "componentType": 5123, "count": 36, "type": "SCALAR"}));
                meshes.push(serde_json::json!({"name": name, "primitives": [{"attributes": {"POSITION": a_p}, "indices": a_i, "material": mat_idx}]}));
                nodes.push(serde_json::json!({"name": name, "mesh": bi}));
            }
            let gltf = serde_json::json!({
                "asset": {"version": "2.0"},
                "scene": 0,
                "scenes": [{"nodes": [0, 1, 2]}],
                "nodes": nodes,
                "meshes": meshes,
                "materials": [
                    {"name": "shade", "pbrMetallicRoughness": {"baseColorFactor": [0.25, 0.28, 0.31, 1.0], "metallicFactor": m_s0, "roughnessFactor": r_s0}},
                    {"name": "coat", "pbrMetallicRoughness": {"baseColorFactor": [0.4, 0.41, 0.42, 1.0], "metallicFactor": m_s1, "roughnessFactor": r_s1}},
                    {"name": "tread", "pbrMetallicRoughness": {"baseColorFactor": [0.13, 0.14, 0.16, 1.0], "metallicFactor": m_s2, "roughnessFactor": r_s2}}
                ],
                "accessors": accs,
                "bufferViews": bvs,
                "buffers": [{"byteLength": bin.len()}]
            });
            let mut jb = serde_json::to_vec(&gltf).unwrap();
            while !jb.len().is_multiple_of(4) { jb.push(b' '); }
            let mut out = Vec::new();
            out.extend_from_slice(&0x46546C67u32.to_le_bytes());
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&((12 + 8 + jb.len() + 8 + bin.len()) as u32).to_le_bytes());
            out.extend_from_slice(&(jb.len() as u32).to_le_bytes());
            out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
            out.extend_from_slice(&jb);
            out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
            out.extend_from_slice(&0x004E4942u32.to_le_bytes());
            out.extend_from_slice(&bin);
            std::fs::write(path, out).unwrap();
        };

        // Valid calibrated raw multi-material layout -> 0 P0 defects!
        let glb_ok = tmp.join("ok.glb");
        write_raw_pbr_glb(&glb_ok, 0.74, 0.39, 0.025, 0.46, 0.0, 0.67);
        let rep_ok = verify_textures_with_options(&glb_ok, &solved, &spec.meta.budget, &spec.material_rules, true).unwrap();
        assert_eq!(rep_ok.p0_count, 0, "calibrated merged layout must pass raw verify-tex: {:?}", rep_ok.defects);

        // Negative control 1: AnodizedMetal solid `s0` with low metallic (0.02) MUST still fail P0!
        let glb_bad_metal = tmp.join("bad_metal.glb");
        write_raw_pbr_glb(&glb_bad_metal, 0.02, 0.39, 0.025, 0.46, 0.0, 0.67);
        let rep_bad_metal = verify_textures_with_options(&glb_bad_metal, &solved, &spec.meta.budget, &spec.material_rules, true).unwrap();
        assert!(
            rep_bad_metal.defects.iter().any(|d| d.category == "pbr_metallic_calibration" && d.target.contains("s0 (AnodizedMetal)")),
            "bad metallic on s0 AnodizedMetal must still fail P0: {:?}",
            rep_bad_metal.defects
        );

        // Negative control 2: MattePolymer solid `s1` with high metallic (0.85) MUST still fail P0!
        let glb_bad_poly = tmp.join("bad_poly.glb");
        write_raw_pbr_glb(&glb_bad_poly, 0.74, 0.39, 0.85, 0.46, 0.0, 0.67);
        let rep_bad_poly = verify_textures_with_options(&glb_bad_poly, &solved, &spec.meta.budget, &spec.material_rules, true).unwrap();
        assert!(
            rep_bad_poly.defects.iter().any(|d| d.category == "pbr_metallic_calibration" && d.target.contains("s1 (MattePolymer)")),
            "bad metallic on s1 MattePolymer must still fail P0: {:?}",
            rep_bad_poly.defects
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
