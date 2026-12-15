//! Pure-Rust Design-for-Manufacturability (DFM), Printability & Bore-Clearance Verifier.
//!
//! Zero external dependencies (no OpenCASCADE, CGAL, or slicer subprocesses).
//! Uses `TriMesh`'s BVH directly to measure:
//!   1. Ray-cast local wall thickness (`min_wall_mm`, `p05_wall_mm`, `median_wall_mm`, thin hot-spots)
//!   2. `> 45°` overhang & bed-contact footprint across all 6 cardinal build-plate orientations
//!   3. Radial mated-bore / sliding clearance between articulated joint parts and enclosure housings
//!   4. Optional per-part 3D scalar heatmap points for live `Stage3D.vue` DFM visualization

use crate::mesh::{glob_matches, meshes_min_distance, TriMesh};
use crate::schema::{DetailLevel, JointKind, MaterialClass, PartRole};
use crate::solve::SolvedBlueprint;
use crate::verify_cache::{CachedBorePair, CachedMeshDfm, VerifyMeshCache};
use anyhow::{bail, Result};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DfmProcess {
    Fdm,
    Sla,
    Mold,
    Cnc,
}

impl DfmProcess {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fdm" | "fff" | "print" => Ok(Self::Fdm),
            "sla" | "resin" | "sls" => Ok(Self::Sla),
            "mold" | "injection" | "thixomold" | "cast" => Ok(Self::Mold),
            "cnc" | "machined" | "mill" => Ok(Self::Cnc),
            _ => bail!("unsupported DFM process {s:?} (use fdm|sla|mold|cnc)"),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Fdm => "fdm",
            Self::Sla => "sla",
            Self::Mold => "mold",
            Self::Cnc => "cnc",
        }
    }

    pub fn default_min_wall_mm(self) -> f64 {
        match self {
            Self::Fdm => 1.2,
            Self::Sla => 0.8,
            Self::Mold => 0.8,
            Self::Cnc => 0.6,
        }
    }

    pub fn default_max_overhang_deg(self) -> f64 {
        match self {
            Self::Fdm | Self::Sla => 45.0,
            Self::Mold | Self::Cnc => 90.0,
        }
    }

    pub fn default_min_gap_mm(self) -> f64 {
        match self {
            Self::Fdm => 0.15,
            Self::Sla => 0.10,
            Self::Mold => 0.10,
            Self::Cnc => 0.08,
        }
    }

    pub fn default_max_bore_gap_mm(self) -> f64 {
        match self {
            Self::Fdm => 0.65,
            Self::Sla => 0.55,
            Self::Mold => 0.50,
            Self::Cnc => 0.45,
        }
    }

    pub fn checks_print_overhangs(self) -> bool {
        matches!(self, Self::Fdm | Self::Sla)
    }
}

#[derive(Debug, Clone)]
pub struct DfmOptions {
    pub process: DfmProcess,
    pub min_wall_mm: Option<f64>,
    pub max_overhang_deg: Option<f64>,
    pub min_gap_mm: Option<f64>,
    pub max_bore_gap_mm: Option<f64>,
    pub include_heatmap: bool,
    pub max_samples_per_part: usize,
}

impl Default for DfmOptions {
    fn default() -> Self {
        Self {
            process: DfmProcess::Fdm,
            min_wall_mm: None,
            max_overhang_deg: None,
            min_gap_mm: None,
            max_bore_gap_mm: None,
            include_heatmap: false,
            max_samples_per_part: 900,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DfmDefect {
    pub severity: String, // "P0" | "P1"
    pub category: String,
    pub part: String,
    pub message: String,
    pub measured: Option<f64>,
    pub expected: Option<String>,
    pub location_mm: Option<[f64; 3]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DfmHotspot {
    pub kind: String, // "thin_wall" | "overhang" | "clearance"
    pub severity: String,
    pub part: String,
    pub value: f64,
    pub pos_mm: [f64; 3],
    pub normal: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeatmapSample {
    pub pos_mm: [f64; 3],
    pub normal: [f64; 3],
    pub wall_mm: Option<f64>,
    pub overhang_deg: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrientationScore {
    pub up_axis: String,
    pub overhang_area_pct: f64,
    pub bed_contact_pct: f64,
    pub height_mm: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartDfmMetric {
    pub mesh_name: String,
    pub blueprint_part: Option<String>,
    pub role: Option<String>,
    pub tris: usize,
    pub volume_cm3: f64,
    pub surface_area_cm2: f64,
    pub wall_samples: usize,
    pub min_wall_mm: Option<f64>,
    pub p05_wall_mm: Option<f64>,
    pub median_wall_mm: Option<f64>,
    pub thin_wall_area_pct: f64,
    pub thinnest_point_mm: Option<[f64; 3]>,
    pub standing_overhang_pct: f64,
    pub best_print_orientation: String,
    pub best_overhang_pct: f64,
    pub best_bed_contact_pct: f64,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub heatmap_samples: Vec<HeatmapSample>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoreClearanceMetric {
    pub joint_id: String,
    pub moving_part: String,
    pub housing_part: String,
    pub radial_bore_gap_mm: Option<f64>,
    pub min_surface_dist_mm: f64,
    pub status: String, // "ok" | "tight" | "wide" | "contact_flange"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DfmReport {
    pub schema_version: String,
    pub glb_path: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub glb_sha256: String,
    pub blueprint_name: String,
    pub process: String,
    pub thresholds: DfmThresholds,
    pub parts_analyzed: usize,
    /// Explicit opt-outs by solved part ID. Expanded slots do not count as leaves.
    #[serde(default)]
    pub excluded_parts: Vec<String>,
    pub parts: Vec<PartDfmMetric>,
    pub bore_clearances: Vec<BoreClearanceMetric>,
    pub hotspots: Vec<DfmHotspot>,
    pub p0_count: usize,
    pub p1_count: usize,
    pub passed: bool,
    pub defects: Vec<DfmDefect>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DfmThresholds {
    pub min_wall_mm: f64,
    pub max_overhang_deg: f64,
    pub min_gap_mm: f64,
    pub max_bore_gap_mm: f64,
}

const CARDINAL_AXES: [(&str, DVec3); 6] = [
    ("+Y", DVec3::Y),
    ("-Y", DVec3::NEG_Y),
    ("+Z", DVec3::Z),
    ("-Z", DVec3::NEG_Z),
    ("+X", DVec3::X),
    ("-X", DVec3::NEG_X),
];

/// Run pure-Rust DFM wall-thickness, print overhang/orientation, and mated bore-clearance analysis.
pub fn run_dfm_check(
    glb_path: &Path,
    solved: &SolvedBlueprint,
    opts: &DfmOptions,
) -> Result<DfmReport> {
    // Load GLB meshes directly in millimeters for manufacturing tolerances
    let (meshes, glb_sha256) = crate::gltf_input::verified_meshes(glb_path, 1000.0)?;
    run_dfm_check_meshes(
        &glb_path.display().to_string(),
        &glb_sha256,
        &meshes,
        solved,
        opts,
        None,
    )
}

/// In-memory entrypoint sharing already-parsed millimeter `TriMesh`es (+ BVHs)
/// and an optional content-addressed per-mesh verification cache.
pub fn run_dfm_check_meshes(
    glb_label: &str,
    glb_sha256: &str,
    meshes: &[TriMesh],
    solved: &SolvedBlueprint,
    opts: &DfmOptions,
    mut cache: Option<&mut VerifyMeshCache>,
) -> Result<DfmReport> {
    let min_wall_mm = opts
        .min_wall_mm
        .unwrap_or_else(|| opts.process.default_min_wall_mm());
    let max_overhang_deg = opts
        .max_overhang_deg
        .unwrap_or_else(|| opts.process.default_max_overhang_deg());
    let min_gap_mm = opts
        .min_gap_mm
        .unwrap_or_else(|| opts.process.default_min_gap_mm());
    let max_bore_gap_mm = opts
        .max_bore_gap_mm
        .unwrap_or_else(|| opts.process.default_max_bore_gap_mm());
    let mesh_hashes: Vec<String> = if cache.is_some() {
        meshes.iter().map(TriMesh::content_sha256).collect()
    } else {
        Vec::new()
    };

    // Map each mesh to its deepest leaf SolvedPart
    let mut mesh_to_part: Vec<Option<usize>> = vec![None; meshes.len()];
    let mut part_to_meshes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (mi, m) in meshes.iter().enumerate() {
        let mut matched_leaf = None;
        let mut matched_any = None;
        for (pi, part) in solved.parts.iter().enumerate() {
            if part
                .mesh_patterns
                .iter()
                .any(|pat| glob_matches(pat, &m.node_name) || glob_matches(pat, &m.name))
            {
                part_to_meshes.entry(part.id.clone()).or_default().push(mi);
                if matched_any.is_none() {
                    matched_any = Some(pi);
                }
                if part.detail_level != DetailLevel::Expanded && matched_leaf.is_none() {
                    matched_leaf = Some(pi);
                }
            }
        }
        mesh_to_part[mi] = matched_leaf.or(matched_any);
    }

    let mut defects = Vec::new();
    let mut hotspots = Vec::new();
    let mut part_metrics = Vec::with_capacity(meshes.len());
    let overhang_dot_thresh = -max_overhang_deg.to_radians().sin();

    // 1. Per-part Ray-Cast Wall Thickness & Print Orientation / Overhang Analysis
    for (mi, m) in meshes.iter().enumerate() {
        let bp_part = mesh_to_part[mi].map(|pi| &solved.parts[pi]);
        let role = bp_part.map(|p| p.role);
        if role == Some(PartRole::NonManufactured) {
            continue;
        }
        let mat_class = bp_part.map(|p| p.material_class);

        let dfm_receipt = if let Some(c) = cache.as_deref_mut() {
            let key = format!(
                "{}:{}:{:016x}:{:016x}:{}",
                mesh_hashes[mi],
                opts.max_samples_per_part,
                min_wall_mm.to_bits(),
                overhang_dot_thresh.to_bits(),
                u8::from(opts.include_heatmap)
            );
            if let Some(hit) = c.mesh_dfm.get(&key) {
                c.hits += 1;
                hit.clone()
            } else {
                c.misses += 1;
                let computed = compute_mesh_dfm_receipt(
                    m,
                    opts.max_samples_per_part,
                    min_wall_mm,
                    overhang_dot_thresh,
                    opts.include_heatmap,
                );
                c.mesh_dfm.insert(key, computed.clone());
                computed
            }
        } else {
            compute_mesh_dfm_receipt(
                m,
                opts.max_samples_per_part,
                min_wall_mm,
                overhang_dot_thresh,
                opts.include_heatmap,
            )
        };
        let area_mm2 = dfm_receipt.area_mm2;
        let vol_mm3 = dfm_receipt.vol_mm3;
        let wall_sample_count = dfm_receipt.wall_sample_count;
        let min_w = dfm_receipt.min_w;
        let p05_w = dfm_receipt.p05_w;
        let med_w = dfm_receipt.med_w;
        let thin_pct = dfm_receipt.thin_pct;
        let thinnest = dfm_receipt
            .thinnest
            .map(|(w, p, n)| (w, DVec3::from_array(p), DVec3::from_array(n)));
        let standing_ov_pct = dfm_receipt.standing_ov_pct;
        let best_orient = dfm_receipt.best_orient;
        let heatmap_samples = dfm_receipt.heatmap_samples;

        // Gate manufacturable structural/enclosure/mechanical parts (skip optical lenses, LEDs, fasteners, thin decals, PCBs, batteries, and miniature COTS port receptacles <18mm)
        let aabb_sz = m.aabb.size();
        let min_dim = aabb_sz.x.min(aabb_sz.y).min(aabb_sz.z);
        let max_dim = aabb_sz.x.max(aabb_sz.y).max(aabb_sz.z);
        let is_cots_connector = matches!(role, Some(PartRole::PortHardware))
            && max_dim <= 18.0
            && (matches!(
                mat_class,
                Some(MaterialClass::BrushedSteel | MaterialClass::CopperGold)
            ) || m.name.contains("usbc")
                || m.name.contains("usb")
                || m.name.contains("jack")
                || m.name.contains("port"));
        let is_shell_or_mech =
            matches!(
                role,
                Some(PartRole::ShellOuter | PartRole::ShellLid | PartRole::Structure)
            ) || (matches!(role, Some(PartRole::Removable | PartRole::PortHardware))
                && !is_cots_connector
                && !matches!(
                    mat_class,
                    Some(MaterialClass::GlassOptic | MaterialClass::EmissiveLed)
                )
                && min_dim >= 1.5);

        let is_primary_shell = matches!(role, Some(PartRole::ShellOuter | PartRole::ShellLid));

        if is_shell_or_mech {
            if let (Some(p05), Some((tw, tpos, tn))) = (p05_w, thinnest) {
                if p05 < min_wall_mm && thin_pct >= 2.5 {
                    let sev = if is_primary_shell && p05 < min_wall_mm * 0.40 && thin_pct >= 5.0 {
                        "P0"
                    } else {
                        "P1"
                    };
                    hotspots.push(DfmHotspot {
                        kind: "thin_wall".to_string(),
                        severity: sev.to_string(),
                        part: m.name.clone(),
                        value: round3(p05),
                        pos_mm: [round3(tpos.x), round3(tpos.y), round3(tpos.z)],
                        normal: [round3(tn.x), round3(tn.y), round3(tn.z)],
                    });
                    defects.push(DfmDefect {
                        severity: sev.to_string(),
                        category: "dfm_thin_wall".to_string(),
                        part: m.name.clone(),
                        message: format!(
                            "thin wall p05={p05:.2} mm (min={tw:.2} mm, {thin_pct:.1}% of area < {min_wall_mm:.2} mm for {})",
                            opts.process.label()
                        ),
                        measured: Some(round3(p05)),
                        expected: Some(format!(">= {min_wall_mm:.2} mm")),
                        location_mm: Some([round3(tpos.x), round3(tpos.y), round3(tpos.z)]),
                    });
                }
            }

            if opts.process.checks_print_overhangs() && best_orient.overhang_area_pct > 25.0 {
                defects.push(DfmDefect {
                    severity: "P1".to_string(),
                    category: "dfm_overhang".to_string(),
                    part: m.name.clone(),
                    message: format!(
                        "high >{:.0}deg print overhang even in best orientation {} ({:.1}% unsupported; standing +Y={:.1}%)",
                        max_overhang_deg,
                        best_orient.up_axis,
                        best_orient.overhang_area_pct,
                        standing_ov_pct
                    ),
                    measured: Some(round3(best_orient.overhang_area_pct)),
                    expected: Some("<= 25.0% in optimal build orientation".to_string()),
                    location_mm: None,
                });
            }
        }

        part_metrics.push(PartDfmMetric {
            mesh_name: m.name.clone(),
            blueprint_part: bp_part.map(|p| p.id.clone()),
            role: role.map(|r| format!("{:?}", r).to_ascii_lowercase()),
            tris: m.tris.len(),
            volume_cm3: round3(vol_mm3 / 1000.0),
            surface_area_cm2: round3(area_mm2 / 100.0),
            wall_samples: wall_sample_count,
            min_wall_mm: min_w.map(round3),
            p05_wall_mm: p05_w.map(round3),
            median_wall_mm: med_w.map(round3),
            thin_wall_area_pct: round3(thin_pct),
            thinnest_point_mm: thinnest.map(|(_, p, _)| [round3(p.x), round3(p.y), round3(p.z)]),
            standing_overhang_pct: round3(standing_ov_pct),
            best_print_orientation: best_orient.up_axis,
            best_overhang_pct: round3(best_orient.overhang_area_pct),
            best_bed_contact_pct: round3(best_orient.bed_contact_pct),
            heatmap_samples,
        });
    }

    // 2. Mated Bore & Sliding Clearance Audit between articulated joint controls and shell housings
    let housing_indices: Vec<usize> = meshes
        .iter()
        .enumerate()
        .filter(|(mi, _)| {
            mesh_to_part[*mi]
                .map(|pi| {
                    matches!(
                        solved.parts[pi].role,
                        PartRole::ShellOuter | PartRole::ShellLid
                    )
                })
                .unwrap_or(false)
        })
        .map(|(mi, _)| mi)
        .collect();

    let mut bore_clearances = Vec::new();
    for joint in &solved.joints {
        if !matches!(
            joint.kind,
            JointKind::Slide
                | JointKind::Spin
                | JointKind::Screw
                | JointKind::Hinge
                | JointKind::PopPivot
        ) {
            continue;
        }
        let mut moving_indices = Vec::new();
        for pid in &joint.part_ids {
            if let Some(list) = part_to_meshes.get(pid) {
                moving_indices.extend(list.iter().copied());
            }
        }
        moving_indices.sort_unstable();
        moving_indices.dedup();

        let axis = DVec3::from_array(joint.axis).normalize_or_zero();
        for &mi in &moving_indices {
            // Skip housing lids themselves (e.g. battery_door / shell_lid) for bore-gap checks
            if let Some(pi) = mesh_to_part[mi] {
                if matches!(
                    solved.parts[pi].role,
                    PartRole::ShellOuter
                        | PartRole::ShellLid
                        | PartRole::Removable
                        | PartRole::NonManufactured
                        | PartRole::Internal
                ) {
                    continue;
                }
            }
            let moving = &meshes[mi];
            for &hi in &housing_indices {
                if hi == mi || moving_indices.contains(&hi) {
                    continue;
                }
                let housing = &meshes[hi];
                if !moving.aabb.expanded_by(2.5).overlaps(&housing.aabb) {
                    continue;
                }
                let wants_radial = axis.length_squared() > 0.5
                    && matches!(
                        joint.kind,
                        JointKind::Slide | JointKind::Spin | JointKind::Screw
                    );
                let bore = if let Some(c) = cache.as_deref_mut() {
                    let extra = if wants_radial {
                        format!(
                            "r:{:016x}:{:016x}:{:016x}",
                            axis.x.to_bits(),
                            axis.y.to_bits(),
                            axis.z.to_bits()
                        )
                    } else {
                        "n".to_string()
                    };
                    let key = VerifyMeshCache::ordered_pair_key(
                        &mesh_hashes[mi],
                        &mesh_hashes[hi],
                        &extra,
                    );
                    if let Some(hit) = c.bore_pair.get(&key) {
                        c.hits += 1;
                        hit.clone()
                    } else {
                        c.misses += 1;
                        let min_dist = meshes_min_distance(moving, housing, 3.0);
                        let radial_gap = if wants_radial {
                            measure_radial_bore_gap(moving, housing, axis)
                        } else {
                            None
                        };
                        let val = CachedBorePair {
                            min_dist,
                            radial_gap,
                        };
                        c.bore_pair.insert(key, val.clone());
                        val
                    }
                } else {
                    let min_dist = meshes_min_distance(moving, housing, 3.0);
                    let radial_gap = if wants_radial {
                        measure_radial_bore_gap(moving, housing, axis)
                    } else {
                        None
                    };
                    CachedBorePair {
                        min_dist,
                        radial_gap,
                    }
                };
                let min_dist = bore.min_dist;
                let radial_gap = bore.radial_gap;

                let status = if let Some(rg) = radial_gap {
                    if rg < min_gap_mm {
                        "tight"
                    } else if rg > max_bore_gap_mm {
                        "wide"
                    } else {
                        "ok"
                    }
                } else if min_dist < 0.02 {
                    "contact_flange"
                } else {
                    "ok"
                };

                if let Some(rg) = radial_gap {
                    if rg < min_gap_mm {
                        defects.push(DfmDefect {
                            severity: "P1".to_string(),
                            category: "dfm_tight_bore_gap".to_string(),
                            part: format!("{} <-> {}", moving.name, housing.name),
                            message: format!(
                                "joint {:?} radial bore clearance {:.3} mm < min {:.2} mm (binding risk for {})",
                                joint.id,
                                rg,
                                min_gap_mm,
                                opts.process.label()
                            ),
                            measured: Some(round3(rg)),
                            expected: Some(format!(">= {min_gap_mm:.2} mm")),
                            location_mm: Some([
                                round3(moving.aabb.center().x),
                                round3(moving.aabb.center().y),
                                round3(moving.aabb.center().z),
                            ]),
                        });
                    } else if rg > max_bore_gap_mm {
                        defects.push(DfmDefect {
                            severity: "P1".to_string(),
                            category: "dfm_wide_bore_gap".to_string(),
                            part: format!("{} <-> {}", moving.name, housing.name),
                            message: format!(
                                "joint {:?} radial bore gap {:.3} mm > max {:.2} mm (loose fit / exposed interior seam)",
                                joint.id, rg, max_bore_gap_mm
                            ),
                            measured: Some(round3(rg)),
                            expected: Some(format!("<= {max_bore_gap_mm:.2} mm")),
                            location_mm: Some([
                                round3(moving.aabb.center().x),
                                round3(moving.aabb.center().y),
                                round3(moving.aabb.center().z),
                            ]),
                        });
                    }
                }

                bore_clearances.push(BoreClearanceMetric {
                    joint_id: joint.id.clone(),
                    moving_part: moving.name.clone(),
                    housing_part: housing.name.clone(),
                    radial_bore_gap_mm: radial_gap.map(round3),
                    min_surface_dist_mm: round3(min_dist),
                    status: status.to_string(),
                });
            }
        }
    }

    let p0_count = defects.iter().filter(|d| d.severity == "P0").count();
    let p1_count = defects.iter().filter(|d| d.severity == "P1").count();

    Ok(DfmReport {
        schema_version: "bluedraft.dfm.v1".to_string(),
        glb_path: glb_label.to_string(),
        glb_sha256: glb_sha256.to_string(),
        blueprint_name: solved.name.clone(),
        process: opts.process.label().to_string(),
        thresholds: DfmThresholds {
            min_wall_mm: round3(min_wall_mm),
            max_overhang_deg: round3(max_overhang_deg),
            min_gap_mm: round3(min_gap_mm),
            max_bore_gap_mm: round3(max_bore_gap_mm),
        },
        parts_analyzed: part_metrics.len(),
        excluded_parts: solved
            .parts
            .iter()
            .filter(|p| {
                p.detail_level != DetailLevel::Expanded && p.role == PartRole::NonManufactured
            })
            .map(|p| p.id.clone())
            .collect(),
        parts: part_metrics,
        bore_clearances,
        hotspots,
        p0_count,
        p1_count,
        passed: p0_count == 0,
        defects,
    })
}

/// Measure median radial bore clearance between a moving control (button/shaft/wheel)
/// and its surrounding housing aperture by casting 16 radial rays perpendicular to `axis`
/// across multiple axial slices inside the overlapping axial band.
fn measure_radial_bore_gap(moving: &TriMesh, housing: &TriMesh, axis: DVec3) -> Option<f64> {
    let ref_v = if axis.y.abs() < 0.9 {
        DVec3::Y
    } else {
        DVec3::X
    };
    let u = axis.cross(ref_v).normalize();
    let v = axis.cross(u).normalize();

    let center = moving.aabb.center();
    // Find overlapping axial span along `axis`
    let mut m_min = f64::INFINITY;
    let mut m_max = f64::NEG_INFINITY;
    for &p in &moving.verts {
        let a = (p - center).dot(axis);
        m_min = m_min.min(a);
        m_max = m_max.max(a);
    }
    let mut h_min = f64::INFINITY;
    let mut h_max = f64::NEG_INFINITY;
    for &p in &housing.verts {
        let a = (p - center).dot(axis);
        h_min = h_min.min(a);
        h_max = h_max.max(a);
    }
    let ov_min = m_min.max(h_min);
    let ov_max = m_max.min(h_max);
    if ov_max - ov_min < 0.25 {
        return None;
    }

    let max_rad = moving.aabb.size().length() * 0.6 + 2.5;
    let mut best_slice_gap: Option<f64> = None;

    // Probe 3 axial slices inside the housing-overlap zone; pick the slice with full circumferential bore hits
    for frac in [0.25, 0.50, 0.75] {
        let a_slice = ov_min + (ov_max - ov_min) * frac;
        let origin = center + axis * a_slice;
        let mut gaps = Vec::new();
        for k in 0..16 {
            let ang = (k as f64) * std::f64::consts::TAU / 16.0;
            let dir = u * ang.cos() + v * ang.sin();
            if let Some((r_mov, _, _)) = moving.raycast(origin, dir, max_rad) {
                // Cast outward from just outside the moving part's surface to hit the housing bore wall
                let bore_orig = origin + dir * (r_mov + 0.01);
                if let Some((gap, _, hit_n)) = housing.raycast(bore_orig, dir, 3.0) {
                    // Bore inner wall faces inward toward the moving part (`hit_n.dot(dir) < -0.4`)
                    if hit_n.dot(dir) < -0.4 {
                        gaps.push(gap + 0.01);
                    }
                }
            }
        }
        // Require at least 8 of 16 radial rays to hit an enclosing bore wall (avoids open-edge side wheels/switches)
        if gaps.len() >= 8 {
            gaps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med = gaps[gaps.len() / 2];
            best_slice_gap = Some(best_slice_gap.map(|b| b.min(med)).unwrap_or(med));
        }
    }
    best_slice_gap
}

fn compute_mesh_dfm_receipt(
    m: &TriMesh,
    max_samples_per_part: usize,
    min_wall_mm: f64,
    overhang_dot_thresh: f64,
    include_heatmap: bool,
) -> CachedMeshDfm {
    let area_mm2 = m.surface_area();
    let vol_mm3 = m.signed_volume().abs();
    let span_mm = m.aabb.size().length().max(1.0);

    let step = (m.tris.len() / max_samples_per_part.max(64)).max(1);
    let mut wall_samples: Vec<(f64, f64, DVec3, DVec3)> = Vec::new();
    let mut heatmap_samples: Vec<HeatmapSample> = Vec::new();
    let mut measured_area = 0.0_f64;
    let mut thin_area = 0.0_f64;
    let mut thinnest: Option<(f64, [f64; 3], [f64; 3])> = None;

    for ti in (0..m.tris.len()).step_by(step) {
        let t = m.tris[ti];
        let v0 = m.verts[t[0]];
        let v1 = m.verts[t[1]];
        let v2 = m.verts[t[2]];
        let cross = (v1 - v0).cross(v2 - v0);
        let f_area = 0.5 * cross.length();
        if f_area < 1e-4 {
            continue;
        }
        let n = cross.normalize_or_zero();
        let centroid = (v0 + v1 + v2) / 3.0;
        let orig = centroid - n * 0.015;
        let mut local_wall: Option<f64> = None;

        if let Some((hit_t, _hit_ti, hit_n)) = m.raycast(orig, -n, span_mm * 1.1) {
            if hit_n.dot(n) < -0.55 && hit_t > 0.04 {
                let w_mm = hit_t + 0.015;
                local_wall = Some(w_mm);
                measured_area += f_area;
                if w_mm < min_wall_mm {
                    thin_area += f_area;
                }
                if thinnest.map(|x| w_mm < x.0).unwrap_or(true) {
                    thinnest = Some((w_mm, centroid.to_array(), n.to_array()));
                }
                wall_samples.push((w_mm, f_area, centroid, n));
            }
        }

        if include_heatmap {
            let ov_deg = (-n.dot(DVec3::Y))
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees()
                .max(0.0);
            heatmap_samples.push(HeatmapSample {
                pos_mm: [round3(centroid.x), round3(centroid.y), round3(centroid.z)],
                normal: [round3(n.x), round3(n.y), round3(n.z)],
                wall_mm: local_wall.map(round3),
                overhang_deg: round3(ov_deg),
            });
        }
    }

    wall_samples.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let (min_w, p05_w, med_w) = if !wall_samples.is_empty() {
        let n = wall_samples.len();
        (
            Some(wall_samples[0].0),
            Some(wall_samples[(n as f64 * 0.05) as usize].0),
            Some(wall_samples[n / 2].0),
        )
    } else {
        (None, None, None)
    };
    let thin_pct = if measured_area > 1e-6 {
        (thin_area / measured_area) * 100.0
    } else {
        0.0
    };

    let mut orient_scores: Vec<OrientationScore> = Vec::with_capacity(6);
    for (label, up) in CARDINAL_AXES {
        let mut h_min = f64::INFINITY;
        let mut h_max = f64::NEG_INFINITY;
        for &v in &m.verts {
            let h = v.dot(up);
            h_min = h_min.min(h);
            h_max = h_max.max(h);
        }
        let mut ov_area = 0.0_f64;
        let mut bed_area = 0.0_f64;
        let mut tot_area = 0.0_f64;
        for t in &m.tris {
            let v0 = m.verts[t[0]];
            let v1 = m.verts[t[1]];
            let v2 = m.verts[t[2]];
            let cross = (v1 - v0).cross(v2 - v0);
            let fa = 0.5 * cross.length();
            if fa < 1e-6 {
                continue;
            }
            tot_area += fa;
            let n = cross.normalize_or_zero();
            let c_h = ((v0 + v1 + v2) / 3.0).dot(up);
            let dn = n.dot(up);
            if c_h <= h_min + 0.35 && dn < -0.85 {
                bed_area += fa;
            } else if c_h > h_min + 0.40 && dn < overhang_dot_thresh {
                ov_area += fa;
            }
        }
        let ov_pct = if tot_area > 1e-6 {
            (ov_area / tot_area) * 100.0
        } else {
            0.0
        };
        let bed_pct = if tot_area > 1e-6 {
            (bed_area / tot_area) * 100.0
        } else {
            0.0
        };
        orient_scores.push(OrientationScore {
            up_axis: label.to_string(),
            overhang_area_pct: ov_pct,
            bed_contact_pct: bed_pct,
            height_mm: (h_max - h_min).max(0.0),
        });
    }
    let standing_ov_pct = orient_scores[0].overhang_area_pct;
    let best_orient = orient_scores
        .iter()
        .min_by(|a, b| {
            a.overhang_area_pct
                .partial_cmp(&b.overhang_area_pct)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.bed_contact_pct
                        .partial_cmp(&a.bed_contact_pct)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        })
        .cloned()
        .unwrap();

    CachedMeshDfm {
        area_mm2,
        vol_mm3,
        wall_sample_count: wall_samples.len(),
        min_w,
        p05_w,
        med_w,
        thin_pct,
        thinnest,
        standing_ov_pct,
        best_orient,
        heatmap_samples,
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
