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

/// Multi-stage UV, Material & Texture verifier guided by the blueprint's declared `MaterialClass`
/// zones and `BudgetSpec`. Runs directly on compiled/baked `.glb` files in `< 200 ms`.
pub fn verify_textures(
    glb_path: &Path,
    solved: &SolvedBlueprint,
    budget: &BudgetSpec,
    rule_overrides: &[MaterialRuleOverride],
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
        });
    }
    if mech_material_count > budget.max_materials {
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
    let mut mat_usage_count: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    for m in &meshes {
        if let Some(mi) = m.material_index {
            *mat_usage_count.entry(mi).or_insert(0) += 1;
        }
    }

    // Extract embedded `sculta_decals` (from asset.extras, scene.extras, or node.extras) for decal-aware macro legibility checks
    let decal_targets = extract_decal_targets(&doc, scale_from_m);
    let live_display_targets: Vec<String> = solved
        .sim
        .as_ref()
        .map(|s| s.displays.iter().map(|d| d.target_part.clone()).collect())
        .unwrap_or_default();
    let check_optical_waste = budget.check_optical_atlas_waste.unwrap_or(true);
    let to_mm = solved.units.to_mm();

    let mut mesh_metrics = Vec::with_capacity(meshes.len());
    let mut td_values: Vec<(String, f64)> = Vec::new();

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
                if m.surface_area() > 0.0 && !is_alpha_card_atlas && !is_dedicated_optic {
                    td_values.push((m.name.clone(), td));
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
                        });
                    }
                } else if has_decal {
                    // Decal-aware macro legibility floor (prevents unreadable glyphs on hero buttons/compact shells!)
                    let cfg_floor = budget.min_decal_px_per_mm;
                    if cfg_floor != Some(0.0) {
                        let mesh_td_mm = td / to_mm;
                        let measured_decal_td = min_decal_px_per_mm_for_mesh(
                            m,
                            bp_part.map(|p| p.id.as_str()),
                            &decal_targets,
                        );
                        let eff_td_mm = measured_decal_td.unwrap_or(mesh_td_mm);
                        let sz_mm = m.aabb.size() * to_mm;
                        let max_dim_mm = sz_mm.x.max(sz_mm.y).max(sz_mm.z);
                        let is_internal = bp_part
                            .map(|p| {
                                matches!(p.role, crate::schema::PartRole::Internal)
                                    || p.material_class == MaterialClass::BatteryCell
                            })
                            .unwrap_or(false);
                        let min_req = if is_internal {
                            cfg_floor.map(|v| (v * 0.65).min(5.0)).unwrap_or(4.5)
                        } else if max_dim_mm <= 70.0 {
                            cfg_floor.map(|v| v.max(14.0)).unwrap_or(14.0)
                        } else {
                            cfg_floor.unwrap_or(7.0)
                        };
                        if eff_td_mm < min_req {
                            defects.push(TexDefect {
                            severity: "P1".to_string(),
                            category: "decal_low_texel_density".to_string(),
                            target: m.name.clone(),
                            message: format!(
                                "decal-bearing mesh has {:.2} px/mm (< {:.1} px/mm macro legibility floor) — enable planar_decal_uv, boost texel_weight, or split into a dedicated exterior atlas_group",
                                eff_td_mm, min_req
                            ),
                            measured: Some(round3(eff_td_mm)),
                            expected: Some(format!(">= {:.1} px/mm", min_req)),
                        });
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
            let mut bounds = material_bounds(
                part.material_class,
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
            if part.material_class == MaterialClass::GlassOptic
                && !is_clear_blend_glass
                && transmission_val < 0.05
                && base_alpha >= 0.95
            {
                defects.push(TexDefect {
                    severity: "P1".to_string(),
                    category: "opaque_glass_optic".to_string(),
                    target: format!("{} ({:?})", m.name, part.material_class),
                    message: "GlassOptic part uses an opaque material (alpha>=0.95, transmission<0.05) — missing clear BLEND glass or frosted transmission shader".to_string(),
                    measured: Some(round3(base_alpha)),
                    expected: Some("alphaMode=BLEND (alpha<=0.25) or KHR_materials_transmission >= 0.30".to_string()),
                });
            }
            if base_luma < bounds.luma_min || base_luma > bounds.luma_max {
                defects.push(TexDefect {
                    severity: "P0".to_string(),
                    category: "pbr_albedo_calibration".to_string(),
                    target: format!("{} ({:?})", m.name, part.material_class),
                    message: format!(
                        "albedo luma {:.3} outside calibrated range [{:.2}..{:.2}] for {:?}",
                        base_luma, bounds.luma_min, bounds.luma_max, part.material_class
                    ),
                    measured: Some(round3(base_luma)),
                    expected: Some(format!("[{:.2}..{:.2}]", bounds.luma_min, bounds.luma_max)),
                });
            }
            if part.material_class == MaterialClass::GlassOptic
                && transmission_val >= 0.50
                && rough <= 0.12
            {
                if transmission_val < 0.99 && base_luma > 0.50 {
                    defects.push(TexDefect {
                        severity: "P1".to_string(),
                        category: "webgl2_transmission_haze".to_string(),
                        target: format!("{} ({:?})", m.name, part.material_class),
                        message: format!(
                            "clear GlassOptic uses KHR_materials_transmission ({:.2} < 0.99) with baseColor luma {:.3}; partial transmission can blur underlying artwork and introduce a diffuse veil — use alphaMode=BLEND thin specular glass (alpha 0.05..0.12) for clear optical windows",
                            transmission_val, base_luma
                        ),
                        measured: Some(round3(transmission_val)),
                        expected: Some("alphaMode=BLEND (alpha<=0.12) or transmission=1.0".to_string()),
                    });
                }
                if transmissive_mesh_count > 1 {
                    defects.push(TexDefect {
                        severity: "P1".to_string(),
                        category: "webgl2_transmission_stack".to_string(),
                        target: format!("{} ({:?})", m.name, part.material_class),
                        message: format!(
                            "clear GlassOptic uses KHR_materials_transmission alongside {} other transmissive meshes; single-pass transmission can omit sibling transmissive parts behind the window — use alphaMode=BLEND thin specular glass",
                            transmissive_mesh_count - 1
                        ),
                        measured: Some(transmissive_mesh_count as f64),
                        expected: Some("alphaMode=BLEND clear glass over frosted transmission".to_string()),
                    });
                }
            }
            if rough < bounds.rough_min || rough > bounds.rough_max {
                defects.push(TexDefect {
                    severity: "P0".to_string(),
                    category: "pbr_roughness_calibration".to_string(),
                    target: format!("{} ({:?})", m.name, part.material_class),
                    message: format!(
                        "roughness {:.3} outside calibrated range [{:.2}..{:.2}] for {:?}",
                        rough, bounds.rough_min, bounds.rough_max, part.material_class
                    ),
                    measured: Some(round3(rough)),
                    expected: Some(format!(
                        "[{:.2}..{:.2}]",
                        bounds.rough_min, bounds.rough_max
                    )),
                });
            }
            if metal < bounds.metal_min || metal > bounds.metal_max {
                defects.push(TexDefect {
                    severity: "P0".to_string(),
                    category: "pbr_metallic_calibration".to_string(),
                    target: format!("{} ({:?})", m.name, part.material_class),
                    message: format!(
                        "metallic {:.3} outside calibrated range [{:.2}..{:.2}] for {:?}",
                        metal, bounds.metal_min, bounds.metal_max, part.material_class
                    ),
                    measured: Some(round3(metal)),
                    expected: Some(format!(
                        "[{:.2}..{:.2}]",
                        bounds.metal_min, bounds.metal_max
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
                });
            }
        }

        mesh_metrics.push(MeshTexMetric {
            mesh_name: m.name.clone(),
            material_name: m.material_name.clone(),
            blueprint_part: bp_part.map(|p| p.id.clone()),
            material_class: bp_part.map(|p| format!("{:?}", p.material_class)),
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

    // 4. Cross-Mesh Texel Density Uniformity Check (prevents blurry tire vs crisp rim!)
    let (td_min, td_max, td_ratio) = if td_values.len() >= 2 {
        let min_v = td_values
            .iter()
            .map(|(_, v)| *v)
            .fold(f64::INFINITY, f64::min);
        let max_v = td_values.iter().map(|(_, v)| *v).fold(0.0_f64, f64::max);
        let ratio = if min_v > 1e-6 { max_v / min_v } else { 99.0 };
        if ratio > budget.max_texel_density_ratio {
            let min_name = td_values
                .iter()
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                .map(|x| x.0.as_str())
                .unwrap_or("?");
            let max_name = td_values
                .iter()
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                .map(|x| x.0.as_str())
                .unwrap_or("?");
            defects.push(TexDefect {
                severity: "P1".to_string(),
                category: "texel_density_mismatch".to_string(),
                target: format!("{min_name} vs {max_name}"),
                message: format!(
                    "texel density ratio {:.2}x exceeds max {:.2}x ({min_name}={min_v:.2} vs {max_name}={max_v:.2} px/{})",
                    ratio,
                    budget.max_texel_density_ratio,
                    solved.units.label()
                ),
                measured: Some(round3(ratio)),
                expected: Some(format!("<= {:.2}x", budget.max_texel_density_ratio)),
            });
        }
        (
            Some(round3(min_v)),
            Some(round3(max_v)),
            Some(round3(ratio)),
        )
    } else {
        (None, None, None)
    };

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
    part_name: Option<String>,
    origin_bp: Option<glam::DVec3>,
    px_per_mm: Option<f64>,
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
        for item in arr {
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
            out.push(DecalTarget {
                part_name,
                origin_bp,
                px_per_mm,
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
        pn == &m.name
            || pn == &m.node_name
            || m.node_name.ends_with(&format!("__{pn}"))
            || bp_part_id
                .map(|id| id == pn || id.ends_with(&format!("__{pn}")))
                .unwrap_or(false)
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

fn min_decal_px_per_mm_for_mesh(
    m: &crate::mesh::TriMesh,
    bp_part_id: Option<&str>,
    targets: &[DecalTarget],
) -> Option<f64> {
    let pad_aabb = m.aabb.expanded_by(2.5);
    targets
        .iter()
        .filter(|t| decal_matches_mesh(t, m, bp_part_id, &pad_aabb))
        .filter_map(|t| t.px_per_mm)
        .fold(None, |acc, v| Some(acc.map(|a: f64| a.min(v)).unwrap_or(v)))
}
