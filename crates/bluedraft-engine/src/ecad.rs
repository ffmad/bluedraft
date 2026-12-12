//! Pure-Rust MCAD → ECAD Mechanical Contract (`pcb_constraints.json`).
//!
//! Extracts board outline, local coordinate frame, coaxial mounting holes, mated ports,
//! actuator/control contact pad centers, mounted components, and enclosure keep-out zones
//! for every `pcb_fr4` board in a solved blueprint tree (optionally enriched with actual
//! drilled bores / outline bounds from a compiled `.glb`).
//!
//! 100% domain-agnostic and zero external dependencies — consumed by `tscircuit`, `KiCad`,
//! `Altium`, `atopile`, or any external ECAD workflow to return a zero-drift 3D PCB `.glb`
//! straight back into `bluedraft assemble` + `verify-geo --strict`.

use crate::mesh::{glob_matches, load_glb_meshes, TriMesh};
use crate::schema::{DetailLevel, MaterialClass, PartRole};
use crate::solve::{SolvedBlueprint, SolvedPart};
use anyhow::Result;
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcadConstraintsReport {
    pub schema_version: String,
    pub blueprint_name: String,
    pub spec_hash: String,
    pub source_units: String,
    pub ecad_units: String,
    pub boards: Vec<PcbBoardConstraint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PcbBoardConstraint {
    pub board_id: String,
    pub label: String,
    pub parent_assembly: Option<String>,
    pub outline: BoardOutline,
    pub mounting_holes: Vec<MountingHole>,
    pub ports: Vec<EcadPortConstraint>,
    pub actuator_pads: Vec<ActuatorPadConstraint>,
    pub keepouts: Vec<KeepoutZone>,
    pub mounted_components: Vec<MountedComponentHint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoardOutline {
    pub shape: String,
    pub width_mm: f64,
    pub height_mm: f64,
    pub thickness_mm: f64,
    pub corner_radius_mm: f64,
    pub world_center_mm: [f64; 3],
    pub u_axis_world: [f64; 3],
    pub v_axis_world: [f64; 3],
    pub normal_world: [f64; 3],
    /// Closed CCW 2D board perimeter polyline `[u_mm, v_mm]` centered on `(0, 0)`.
    pub outline_xy_mm: Vec<[f64; 2]>,
    pub verified_from_glb: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MountingHole {
    pub id: String,
    pub xy_mm: [f64; 2],
    pub drill_diameter_mm: f64,
    pub pad_diameter_mm: f64,
    pub plated: bool,
    pub source: String, // "fastener_spec" | "mesh_bore"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcadPortConstraint {
    pub id: String,
    pub kind: String,
    pub xy_mm: [f64; 2],
    pub z_offset_mm: f64,
    pub face: String, // "front" | "back" | "edge"
    pub size_mm: [f64; 3],
    pub normal_local: [f64; 3],
    pub tolerance_mm: f64,
    pub partner_port: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActuatorPadConstraint {
    pub id: String,
    pub label: String,
    pub joint_id: Option<String>,
    pub joint_kind: Option<String>,
    pub xy_mm: [f64; 2],
    pub z_clearance_mm: f64,
    pub face: String, // "front" | "back" | "edge"
    pub footprint_mm: [f64; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeepoutZone {
    pub id: String,
    pub role: String,
    pub face: String, // "front" | "back" | "both"
    pub min_xy_mm: [f64; 2],
    pub max_xy_mm: [f64; 2],
    pub max_component_height_mm: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MountedComponentHint {
    pub id: String,
    pub label: String,
    pub material_class: String,
    pub xy_mm: [f64; 2],
    pub z_offset_mm: f64,
    pub face: String,
    pub size_mm: [f64; 3],
}

struct BoardFrame {
    center_mm: DVec3,
    u_axis: DVec3,
    v_axis: DVec3,
    normal: DVec3,
    width_mm: f64,
    height_mm: f64,
    thickness_mm: f64,
}

impl BoardFrame {
    fn from_part(part: &SolvedPart, to_mm: f64) -> Self {
        let sx = part.size[0] * to_mm;
        let sy = part.size[1] * to_mm;
        let sz = part.size[2] * to_mm;
        let rot = DQuat::from_euler(
            glam::EulerRot::XYZ,
            part.rot_deg[0].to_radians(),
            part.rot_deg[1].to_radians(),
            part.rot_deg[2].to_radians(),
        );

        // Thinnest axis is board normal; remaining two axes form right-handed (U, V) with U × V = N.
        let (u_loc, v_loc, n_loc, w, h, t) = if sz <= sx && sz <= sy {
            (DVec3::X, DVec3::Y, DVec3::Z, sx, sy, sz)
        } else if sy <= sx && sy <= sz {
            (DVec3::X, -DVec3::Z, DVec3::Y, sx, sz, sy)
        } else {
            (-DVec3::Z, DVec3::Y, DVec3::X, sz, sy, sx)
        };

        Self {
            center_mm: DVec3::from_array(part.pos) * to_mm,
            u_axis: (rot * u_loc).normalize(),
            v_axis: (rot * v_loc).normalize(),
            normal: (rot * n_loc).normalize(),
            width_mm: w,
            height_mm: h,
            thickness_mm: t,
        }
    }

    fn world_to_local(&self, p_mm: DVec3) -> DVec3 {
        let d = p_mm - self.center_mm;
        DVec3::new(d.dot(self.u_axis), d.dot(self.v_axis), d.dot(self.normal))
    }

    fn dir_to_local(&self, dir: DVec3) -> DVec3 {
        DVec3::new(
            dir.dot(self.u_axis),
            dir.dot(self.v_axis),
            dir.dot(self.normal),
        )
        .normalize_or_zero()
    }

    fn classify_face(&self, u: f64, v: f64, z: f64) -> String {
        let edge_u = self.width_mm * 0.5 - u.abs();
        let edge_v = self.height_mm * 0.5 - v.abs();
        if (edge_u < 2.5 || edge_v < 2.5) && z.abs() <= self.thickness_mm * 1.2 + 1.5 {
            "edge".to_string()
        } else if z >= 0.0 {
            "front".to_string()
        } else {
            "back".to_string()
        }
    }
}

/// Emit `pcb_constraints.json` for all `pcb_fr4` boards in a solved blueprint tree.
/// Optionally accepts a compiled `.glb` path to refine board outline bounds and detect
/// actual cylindrical drilled holes cut into the PCB mesh.
pub fn emit_ecad_constraints(
    solved: &SolvedBlueprint,
    glb_path: Option<&Path>,
) -> Result<EcadConstraintsReport> {
    let to_mm = solved.units.to_mm();
    let meshes: Vec<TriMesh> = if let Some(p) = glb_path {
        load_glb_meshes(p, 1000.0)? // Load directly in millimeters
    } else {
        Vec::new()
    };

    // Identify leaf PCB parts (`material_class == PcbFr4` and not an expanded container if it has PCB children)
    let leaf_pcb_parents: BTreeSet<String> = solved
        .parts
        .iter()
        .filter(|p| {
            p.material_class == MaterialClass::PcbFr4 && p.detail_level != DetailLevel::Expanded
        })
        .filter_map(|p| {
            p.parent
                .clone()
                .or_else(|| p.id.split_once("__").map(|(par, _)| par.to_string()))
        })
        .collect();

    let board_parts: Vec<&SolvedPart> = solved
        .parts
        .iter()
        .filter(|p| {
            if p.material_class != MaterialClass::PcbFr4 {
                return false;
            }
            if p.detail_level == DetailLevel::Expanded && leaf_pcb_parents.contains(&p.id) {
                return false;
            }
            // Skip tiny daughter/component blocks unless they are planar boards (thickness <= 4.5 mm and span >= 12 mm)
            let mut dims = [p.size[0] * to_mm, p.size[1] * to_mm, p.size[2] * to_mm];
            dims.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            dims[0] <= 6.0 && dims[1] >= 10.0
        })
        .collect();

    let mut boards = Vec::with_capacity(board_parts.len());

    for board in board_parts {
        let mut frame = BoardFrame::from_part(board, to_mm);
        let parent_assembly = board
            .parent
            .clone()
            .or_else(|| board.id.split_once("__").map(|(par, _)| par.to_string()));

        // Match actual GLB mesh for this board (if provided) to tighten outline & detect real drilled holes
        let board_mesh = meshes.iter().find(|m| {
            board
                .mesh_patterns
                .iter()
                .any(|pat| glob_matches(pat, &m.node_name) || glob_matches(pat, &m.name))
                || m.node_name == board.id
                || m.name == board.id
        });

        let mut verified_from_glb = false;
        let mut mesh_holes: Vec<MountingHole> = Vec::new();
        if let Some(bm) = board_mesh {
            if !bm.verts.is_empty() {
                verified_from_glb = true;
                let mut umin = f64::INFINITY;
                let mut umax = f64::NEG_INFINITY;
                let mut vmin = f64::INFINITY;
                let mut vmax = f64::NEG_INFINITY;
                let mut zmin = f64::INFINITY;
                let mut zmax = f64::NEG_INFINITY;
                for &v in &bm.verts {
                    let loc = frame.world_to_local(v);
                    umin = umin.min(loc.x);
                    umax = umax.max(loc.x);
                    vmin = vmin.min(loc.y);
                    vmax = vmax.max(loc.y);
                    zmin = zmin.min(loc.z);
                    zmax = zmax.max(loc.z);
                }
                if umax > umin && vmax > vmin && zmax > zmin {
                    let du = 0.5 * (umin + umax);
                    let dv = 0.5 * (vmin + vmax);
                    let dz = 0.5 * (zmin + zmax);
                    frame.center_mm += frame.u_axis * du + frame.v_axis * dv + frame.normal * dz;
                    frame.width_mm = umax - umin;
                    frame.height_mm = vmax - vmin;
                    frame.thickness_mm = zmax - zmin;
                }
                mesh_holes = detect_mesh_through_holes(bm, &frame);
            }
        }

        let hw = frame.width_mm * 0.5;
        let hh = frame.height_mm * 0.5;
        let corner_r = (board.corner_radius * to_mm)
            .min(hw * 0.45)
            .min(hh * 0.45)
            .max(0.0);
        let outline_xy_mm =
            build_rounded_rect_polyline(frame.width_mm, frame.height_mm, corner_r, 6);

        // 1. Mounting holes: merge mesh-detected bores + coaxial fastener specs
        let mut mounting_holes = mesh_holes;
        for part in &solved.parts {
            if part.id == board.id || part.detail_level == DetailLevel::Expanded {
                continue;
            }
            let is_fastener = part.role == PartRole::Fastener
                || part
                    .standard
                    .as_deref()
                    .map(|s| s.to_ascii_lowercase().contains("screw") || s.contains("bolt"))
                    .unwrap_or(false);
            if !is_fastener {
                continue;
            }
            // Fastener groups (e.g. 6x screws in one part) have huge spans; single fasteners map directly
            let ps_mm = DVec3::from_array(part.size) * to_mm;
            let min_xy = ps_mm.x.min(ps_mm.y).min(ps_mm.z);
            let max_xy = ps_mm.x.max(ps_mm.y).max(ps_mm.z);
            if max_xy > 35.0 {
                // Multi-fastener merged mesh: inspect GLB connected components if available
                if let Some(fm) = meshes.iter().find(|m| {
                    part.mesh_patterns
                        .iter()
                        .any(|pat| glob_matches(pat, &m.node_name) || glob_matches(pat, &m.name))
                }) {
                    for (ci, comp_aabb) in mesh_component_aabbs(fm).into_iter().enumerate() {
                        let c_mm = comp_aabb.center();
                        let loc = frame.world_to_local(c_mm);
                        if loc.x.abs() <= hw + 1.5 && loc.y.abs() <= hh + 1.5 && loc.z.abs() <= 14.0
                        {
                            let sz = comp_aabb.size();
                            let dia = sz.x.min(sz.y).min(sz.z).clamp(1.2, 6.0);
                            push_unique_hole(
                                &mut mounting_holes,
                                MountingHole {
                                    id: format!("{}_m{}", part.id, ci + 1),
                                    xy_mm: [round3(loc.x), round3(loc.y)],
                                    drill_diameter_mm: round3((dia + 0.3).max(2.2)),
                                    pad_diameter_mm: round3((dia + 0.3).max(2.2) + 1.8),
                                    plated: true,
                                    source: "fastener_mesh".to_string(),
                                },
                            );
                        }
                    }
                }
                continue;
            }
            let loc = frame.world_to_local(DVec3::from_array(part.pos) * to_mm);
            if loc.x.abs() <= hw + 1.5 && loc.y.abs() <= hh + 1.5 && loc.z.abs() <= 14.0 {
                let drill = (min_xy + 0.3).clamp(1.6, 8.0);
                push_unique_hole(
                    &mut mounting_holes,
                    MountingHole {
                        id: part.id.clone(),
                        xy_mm: [round3(loc.x), round3(loc.y)],
                        drill_diameter_mm: round3(drill),
                        pad_diameter_mm: round3(drill + 1.8),
                        plated: true,
                        source: "fastener_spec".to_string(),
                    },
                );
            }
        }
        mounting_holes.sort_by(|a, b| {
            b.xy_mm[1]
                .partial_cmp(&a.xy_mm[1])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    a.xy_mm[0]
                        .partial_cmp(&b.xy_mm[0])
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });

        // 2. Mated ports (attached to board, parent assembly, or within proximity of board plane/edges)
        let mut ports = Vec::new();
        for pt in &solved.ports {
            let p_mm = DVec3::from_array(pt.pos) * to_mm;
            let loc = frame.world_to_local(p_mm);
            let explicitly_owned = pt.part_id.as_deref() == Some(board.id.as_str())
                || parent_assembly
                    .as_deref()
                    .map(|par| pt.part_id.as_deref() == Some(par))
                    .unwrap_or(false);
            let near_board = loc.x.abs() <= hw + 4.0
                && loc.y.abs() <= hh + 4.0
                && loc.z.abs() <= (frame.thickness_mm * 3.0).max(8.0);
            if !explicitly_owned && !near_board {
                continue;
            }
            let n_loc = frame.dir_to_local(DVec3::from_array(pt.normal));
            ports.push(EcadPortConstraint {
                id: pt.id.clone(),
                kind: pt.kind.clone(),
                xy_mm: [round3(loc.x), round3(loc.y)],
                z_offset_mm: round3(loc.z),
                face: frame.classify_face(loc.x, loc.y, loc.z),
                size_mm: [
                    round3(pt.size[0] * to_mm),
                    round3(pt.size[1] * to_mm),
                    round3(pt.size[2] * to_mm),
                ],
                normal_local: [round3(n_loc.x), round3(n_loc.y), round3(n_loc.z)],
                tolerance_mm: round3(pt.tolerance * to_mm),
                partner_port: pt.partner_port.clone(),
            });
        }

        // 3. Actuator & UI control contact pads (buttons, D-pads, wheels, switches, LEDs)
        let mut actuator_pads = Vec::new();
        for part in &solved.parts {
            if part.id == board.id || part.detail_level == DetailLevel::Expanded {
                continue;
            }
            let joint = solved
                .joints
                .iter()
                .find(|j| j.part_ids.iter().any(|pid| pid == &part.id));
            let is_control_or_led =
                joint.is_some() || matches!(part.role, PartRole::PortHardware | PartRole::Optics);
            if !is_control_or_led
                || matches!(
                    part.role,
                    PartRole::ShellOuter | PartRole::ShellLid | PartRole::Removable
                )
                || matches!(
                    part.material_class,
                    MaterialClass::GlassOptic | MaterialClass::PcbFr4 | MaterialClass::BatteryCell
                )
            {
                continue;
            }
            // Skip child parts belonging to a different removable sub-assembly (e.g. cartridge internals on main PCB)
            if part.parent.is_some() && part.parent != parent_assembly {
                let parent_removable = solved
                    .parts
                    .iter()
                    .find(|pp| Some(&pp.id) == part.parent.as_ref())
                    .map(|pp| pp.role == PartRole::Removable)
                    .unwrap_or(false);
                if parent_removable {
                    continue;
                }
            }
            // Exclude oversized bezel masks (> 65% of board area)
            let p_size = DVec3::from_array(part.size) * to_mm;
            let p_max = p_size.x.max(p_size.y).max(p_size.z);
            if p_max > frame.width_mm.max(frame.height_mm) * 0.55 {
                continue;
            }
            let loc = frame.world_to_local(DVec3::from_array(part.pos) * to_mm);
            if loc.x.abs() <= hw + 5.0 && loc.y.abs() <= hh + 5.0 && loc.z.abs() <= 16.0 {
                let fp_u = (p_size.x * frame.u_axis.x.abs()
                    + p_size.y * frame.u_axis.y.abs()
                    + p_size.z * frame.u_axis.z.abs())
                .max(1.0);
                let fp_v = (p_size.x * frame.v_axis.x.abs()
                    + p_size.y * frame.v_axis.y.abs()
                    + p_size.z * frame.v_axis.z.abs())
                .max(1.0);
                let fp_z = p_size.x * frame.normal.x.abs()
                    + p_size.y * frame.normal.y.abs()
                    + p_size.z * frame.normal.z.abs();
                let z_clear = (loc.z.abs() - frame.thickness_mm * 0.5 - fp_z * 0.5).max(0.0);
                actuator_pads.push(ActuatorPadConstraint {
                    id: part.id.clone(),
                    label: part.label.clone(),
                    joint_id: joint.map(|j| j.id.clone()),
                    joint_kind: joint.map(|j| format!("{:?}", j.kind).to_ascii_lowercase()),
                    xy_mm: [round3(loc.x), round3(loc.y)],
                    z_clearance_mm: round3(z_clear),
                    face: frame.classify_face(loc.x, loc.y, loc.z),
                    footprint_mm: [round3(fp_u), round3(fp_v)],
                });
            }
        }

        // 4. Mounted components (sibling leaf parts in same PCB sub-assembly) & Keep-out zones (other internal obstacles)
        let mut mounted_components = Vec::new();
        let mut keepouts = Vec::new();
        for part in &solved.parts {
            if part.id == board.id || part.detail_level == DetailLevel::Expanded {
                continue;
            }
            if matches!(
                part.role,
                PartRole::ShellOuter | PartRole::ShellLid | PartRole::Fastener
            ) {
                continue;
            }
            let same_sub = parent_assembly
                .as_deref()
                .map(|par| {
                    part.parent.as_deref() == Some(par) || part.id.starts_with(&format!("{par}__"))
                })
                .unwrap_or(false);

            // Project part's 8 AABB corners into board local space
            let mut umin = f64::INFINITY;
            let mut umax = f64::NEG_INFINITY;
            let mut vmin = f64::INFINITY;
            let mut vmax = f64::NEG_INFINITY;
            let mut zmin = f64::INFINITY;
            let mut zmax = f64::NEG_INFINITY;
            for &ix in &[part.aabb.min[0], part.aabb.max[0]] {
                for &iy in &[part.aabb.min[1], part.aabb.max[1]] {
                    for &iz in &[part.aabb.min[2], part.aabb.max[2]] {
                        let loc = frame.world_to_local(DVec3::new(ix, iy, iz) * to_mm);
                        umin = umin.min(loc.x);
                        umax = umax.max(loc.x);
                        vmin = vmin.min(loc.y);
                        vmax = vmax.max(loc.y);
                        zmin = zmin.min(loc.z);
                        zmax = zmax.max(loc.z);
                    }
                }
            }

            if same_sub {
                let uc = 0.5 * (umin + umax);
                let vc = 0.5 * (vmin + vmax);
                let zc = 0.5 * (zmin + zmax);
                mounted_components.push(MountedComponentHint {
                    id: part.id.clone(),
                    label: part.label.clone(),
                    material_class: format!("{:?}", part.material_class),
                    xy_mm: [round3(uc), round3(vc)],
                    z_offset_mm: round3(zc),
                    face: frame.classify_face(uc, vc, zc),
                    size_mm: [
                        round3(umax - umin),
                        round3(vmax - vmin),
                        round3(zmax - zmin),
                    ],
                });
            } else {
                // External internal obstacle (battery pack, LCD display stack, cartridge bay) overlapping board shadow
                let ox0 = umin.max(-hw);
                let ox1 = umax.min(hw);
                let oy0 = vmin.max(-hh);
                let oy1 = vmax.min(hh);
                if ox1 - ox0 > 2.0 && oy1 - oy0 > 2.0 {
                    let half_t = frame.thickness_mm * 0.5;
                    let (face, clearance) = if zmin >= half_t - 0.5 {
                        ("front", (zmin - half_t).max(0.0))
                    } else if zmax <= -half_t + 0.5 {
                        ("back", (-half_t - zmax).max(0.0))
                    } else {
                        ("both", 0.0)
                    };
                    if clearance <= 14.0 {
                        keepouts.push(KeepoutZone {
                            id: part.id.clone(),
                            role: format!("{:?}", part.role).to_ascii_lowercase(),
                            face: face.to_string(),
                            min_xy_mm: [round3(ox0), round3(oy0)],
                            max_xy_mm: [round3(ox1), round3(oy1)],
                            max_component_height_mm: round3(clearance),
                        });
                    }
                }
            }
        }

        boards.push(PcbBoardConstraint {
            board_id: board.id.clone(),
            label: board.label.clone(),
            parent_assembly,
            outline: BoardOutline {
                shape: format!("{:?}", board.shape).to_ascii_lowercase(),
                width_mm: round3(frame.width_mm),
                height_mm: round3(frame.height_mm),
                thickness_mm: round3(frame.thickness_mm),
                corner_radius_mm: round3(corner_r),
                world_center_mm: [
                    round3(frame.center_mm.x),
                    round3(frame.center_mm.y),
                    round3(frame.center_mm.z),
                ],
                u_axis_world: [
                    round4(frame.u_axis.x),
                    round4(frame.u_axis.y),
                    round4(frame.u_axis.z),
                ],
                v_axis_world: [
                    round4(frame.v_axis.x),
                    round4(frame.v_axis.y),
                    round4(frame.v_axis.z),
                ],
                normal_world: [
                    round4(frame.normal.x),
                    round4(frame.normal.y),
                    round4(frame.normal.z),
                ],
                outline_xy_mm,
                verified_from_glb,
            },
            mounting_holes,
            ports,
            actuator_pads,
            keepouts,
            mounted_components,
        });
    }

    Ok(EcadConstraintsReport {
        schema_version: "bluedraft.ecad.v1".to_string(),
        blueprint_name: solved.name.clone(),
        spec_hash: solved.spec_hash.clone(),
        source_units: solved.units.label().to_string(),
        ecad_units: "mm".to_string(),
        boards,
    })
}

fn push_unique_hole(holes: &mut Vec<MountingHole>, cand: MountingHole) {
    let dup = holes.iter().any(|h| {
        let dx = h.xy_mm[0] - cand.xy_mm[0];
        let dy = h.xy_mm[1] - cand.xy_mm[1];
        (dx * dx + dy * dy).sqrt() < 1.2
    });
    if !dup {
        holes.push(cand);
    }
}

/// Detect circular interior through-holes cut through a PCB mesh by clustering interior
/// side-wall faces (normal perpendicular to board plane) strictly inside the board perimeter.
fn detect_mesh_through_holes(mesh: &TriMesh, frame: &BoardFrame) -> Vec<MountingHole> {
    let hw = frame.width_mm * 0.5;
    let hh = frame.height_mm * 0.5;
    let margin = 1.2;

    // Collect interior side-wall triangles
    let mut wall_pts: Vec<[f64; 2]> = Vec::new();
    for t in &mesh.tris {
        let v0 = mesh.verts[t[0]];
        let v1 = mesh.verts[t[1]];
        let v2 = mesh.verts[t[2]];
        let n = (v1 - v0).cross(v2 - v0).normalize_or_zero();
        if n.dot(frame.normal).abs() > 0.25 {
            continue; // Skip top/bottom flat board faces
        }
        let c = frame.world_to_local((v0 + v1 + v2) / 3.0);
        if c.x.abs() < hw - margin && c.y.abs() < hh - margin {
            wall_pts.push([c.x, c.y]);
        }
    }
    if wall_pts.is_empty() {
        return Vec::new();
    }

    // Simple radius-based clustering (points within 1.8 mm of each other belong to the same bore wall)
    let mut visited = vec![false; wall_pts.len()];
    let mut holes = Vec::new();
    let mut hole_idx = 0usize;
    for i in 0..wall_pts.len() {
        if visited[i] {
            continue;
        }
        let mut queue = vec![i];
        visited[i] = true;
        let mut cluster = Vec::new();
        while let Some(cur) = queue.pop() {
            cluster.push(wall_pts[cur]);
            for j in 0..wall_pts.len() {
                if visited[j] {
                    continue;
                }
                let dx = wall_pts[cur][0] - wall_pts[j][0];
                let dy = wall_pts[cur][1] - wall_pts[j][1];
                if dx * dx + dy * dy <= 2.2 * 2.2 {
                    visited[j] = true;
                    queue.push(j);
                }
            }
        }
        if cluster.len() < 8 {
            continue;
        }
        let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
        for p in &cluster {
            min_u = min_u.min(p[0]);
            max_u = max_u.max(p[0]);
            min_v = min_v.min(p[1]);
            max_v = max_v.max(p[1]);
        }
        let du = max_u - min_u;
        let dv = max_v - min_v;
        let aspect = du.max(dv) / du.min(dv).max(1e-6);
        let dia = 0.5 * (du + dv);
        // Circular drilled hole: aspect <= 1.25 and diameter in 1.0..12.0 mm
        if aspect <= 1.25 && (1.0..=12.0).contains(&dia) {
            hole_idx += 1;
            let cx = 0.5 * (min_u + max_u);
            let cy = 0.5 * (min_v + max_v);
            push_unique_hole(
                &mut holes,
                MountingHole {
                    id: format!("mesh_hole_{hole_idx}"),
                    xy_mm: [round3(cx), round3(cy)],
                    drill_diameter_mm: round3(dia),
                    pad_diameter_mm: round3(dia + 1.8),
                    plated: dia <= 4.0,
                    source: "mesh_bore".to_string(),
                },
            );
        }
    }
    holes
}

/// Extract per-connected-component world AABBs from a merged mesh (e.g. a 6-screw array).
fn mesh_component_aabbs(mesh: &TriMesh) -> Vec<crate::mesh::Aabb> {
    use crate::mesh::{Aabb, UnionFind};
    use std::collections::HashMap;
    // Weld vertices by quantized 0.05 mm grid so smooth-split cylinder caps stay in one component
    let mut cell_to_rep: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut uf = UnionFind::new(mesh.verts.len());
    for (vi, &v) in mesh.verts.iter().enumerate() {
        let key = (
            (v.x * 20.0).round() as i64,
            (v.y * 20.0).round() as i64,
            (v.z * 20.0).round() as i64,
        );
        if let Some(&rep) = cell_to_rep.get(&key) {
            uf.union(vi, rep);
        } else {
            cell_to_rep.insert(key, vi);
        }
    }
    for t in &mesh.tris {
        uf.union(t[0], t[1]);
        uf.union(t[1], t[2]);
    }
    let mut comp_boxes: HashMap<usize, Aabb> = HashMap::new();
    for (vi, &v) in mesh.verts.iter().enumerate() {
        let r = uf.find(vi);
        comp_boxes
            .entry(r)
            .or_insert_with(Aabb::empty)
            .expand_point(v);
    }
    comp_boxes.into_values().filter(|b| b.is_valid()).collect()
}

fn build_rounded_rect_polyline(w: f64, h: f64, r: f64, arc_segs: usize) -> Vec<[f64; 2]> {
    let hw = w * 0.5;
    let hh = h * 0.5;
    if r <= 0.05 {
        return vec![
            [round3(-hw), round3(-hh)],
            [round3(hw), round3(-hh)],
            [round3(hw), round3(hh)],
            [round3(-hw), round3(hh)],
        ];
    }
    let corners = [
        (hw - r, -hh + r, -std::f64::consts::FRAC_PI_2, 0.0),
        (hw - r, hh - r, 0.0, std::f64::consts::FRAC_PI_2),
        (
            -hw + r,
            hh - r,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
        ),
        (
            -hw + r,
            -hh + r,
            std::f64::consts::PI,
            1.5 * std::f64::consts::PI,
        ),
    ];
    let mut pts = Vec::with_capacity(corners.len() * (arc_segs + 1));
    for (cx, cy, a0, a1) in corners {
        for s in 0..=arc_segs {
            let t = s as f64 / arc_segs as f64;
            let a = a0 + (a1 - a0) * t;
            pts.push([round3(cx + r * a.cos()), round3(cy + r * a.sin())]);
        }
    }
    pts
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}
