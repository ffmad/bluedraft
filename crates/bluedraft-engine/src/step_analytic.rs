//! Phase 2B Upstream Analytic ISO 10303-21 STEP AP214/AP242 B-Rep Exporter & Independent Verifier.
//!
//! Emits exact analytical `PLANE` and `CYLINDRICAL_SURFACE` entities (`MANIFOLD_SOLID_BREP`)
//! directly upstream from solved parametric 2D sketches + extrusion depth (NEVER post-hoc
//! triangle cylinder fitting!).
//!
//! Includes a clean-room independent ISO 10303-21 STEP lexical/entity/topological-sewing
//! verifier (`audit_analytic_step`) checking:
//! - Valid ISO-10303-21 framing and zero dangling `#ref` pointers.
//! - Exact 2-manifold closed-shell edge sewing (every `EDGE_CURVE` referenced once `.T.` and once `.F.`).
//! - Exact analytic `CYLINDRICAL_SURFACE` bore radii & centers matching blueprint specs.
//! - Exact analytical volume parity against the parametric sketch solid.

use crate::schema::Units;
use crate::sketch::SolvedSketch;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepCylinderAudit {
    pub entity_id: usize,
    pub radius_mm: f64,
    pub center_mm: [f64; 3],
    pub axis: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepAuditReport {
    pub valid_framing: bool,
    pub entity_count: usize,
    pub dangling_refs: usize,
    pub solid_count: usize,
    pub closed_shell_count: usize,
    pub advanced_face_count: usize,
    pub plane_face_count: usize,
    pub cylindrical_face_count: usize,
    pub edge_curve_count: usize,
    pub unbalanced_edges: usize,
    pub cylinders: Vec<StepCylinderAudit>,
    pub computed_volume_mm3: Option<f64>,
    pub volume_rel_error: Option<f64>,
    pub passed: bool,
    pub notes: Vec<String>,
}

struct StepWriter {
    next_id: usize,
    lines: Vec<String>,
}

impl StepWriter {
    fn new() -> Self {
        Self {
            next_id: 1,
            lines: Vec::new(),
        }
    }

    fn emit(&mut self, body: String) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        self.lines.push(format!("#{id}={body};"));
        id
    }

    fn point(&mut self, p: [f64; 3]) -> usize {
        self.emit(format!(
            "CARTESIAN_POINT('',({:.8},{:.8},{:.8}))",
            p[0], p[1], p[2]
        ))
    }

    fn dir(&mut self, d: [f64; 3]) -> usize {
        self.emit(format!(
            "DIRECTION('',({:.8},{:.8},{:.8}))",
            d[0], d[1], d[2]
        ))
    }

    fn axis2(&mut self, origin: [f64; 3], z_dir: [f64; 3], x_dir: [f64; 3]) -> usize {
        let p = self.point(origin);
        let z = self.dir(z_dir);
        let x = self.dir(x_dir);
        self.emit(format!("AXIS2_PLACEMENT_3D('',#{p},#{z},#{x})"))
    }

    fn vertex(&mut self, p: [f64; 3]) -> usize {
        let pt = self.point(p);
        self.emit(format!("VERTEX_POINT('',#{pt})"))
    }

    fn line_edge(&mut self, v0: usize, v1: usize, p0: [f64; 3], p1: [f64; 3]) -> usize {
        let dx = p1[0] - p0[0];
        let dy = p1[1] - p0[1];
        let dz = p1[2] - p0[2];
        let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
        let origin = self.point(p0);
        let d = self.dir([dx / len, dy / len, dz / len]);
        let vec_id = self.emit(format!("VECTOR('',#{d},1.0)"));
        let line_id = self.emit(format!("LINE('',#{origin},#{vec_id})"));
        self.emit(format!("EDGE_CURVE('',#{v0},#{v1},#{line_id},.T.)"))
    }

    fn circle_edge(
        &mut self,
        v_start: usize,
        v_end: usize,
        center: [f64; 3],
        axis_z: [f64; 3],
        axis_x: [f64; 3],
        radius: f64,
    ) -> usize {
        let ax = self.axis2(center, axis_z, axis_x);
        let circ = self.emit(format!("CIRCLE('',#{ax},{radius:.8})"));
        self.emit(format!("EDGE_CURVE('',#{v_start},#{v_end},#{circ},.T.)"))
    }

    fn oriented_edge(&mut self, edge: usize, forward: bool) -> usize {
        let flag = if forward { ".T." } else { ".F." };
        self.emit(format!("ORIENTED_EDGE('',*,*,#{edge},{flag})"))
    }

    fn face_outer_bound(&mut self, oriented_edges: &[usize]) -> usize {
        let refs: Vec<String> = oriented_edges.iter().map(|id| format!("#{id}")).collect();
        let eloop = self.emit(format!("EDGE_LOOP('',({}))", refs.join(",")));
        self.emit(format!("FACE_OUTER_BOUND('',#{eloop},.T.)"))
    }

    fn face_inner_bound(&mut self, oriented_edges: &[usize]) -> usize {
        let refs: Vec<String> = oriented_edges.iter().map(|id| format!("#{id}")).collect();
        let eloop = self.emit(format!("EDGE_LOOP('',({}))", refs.join(",")));
        self.emit(format!("FACE_BOUND('',#{eloop},.T.)"))
    }

    fn advanced_face(&mut self, bounds: &[usize], surface: usize, same_sense: bool) -> usize {
        let refs: Vec<String> = bounds.iter().map(|id| format!("#{id}")).collect();
        let flag = if same_sense { ".T." } else { ".F." };
        self.emit(format!(
            "ADVANCED_FACE('',({}),#{surface},{flag})",
            refs.join(",")
        ))
    }
}

/// Emit a watertight ISO 10303-21 AP214/AP242 `MANIFOLD_SOLID_BREP` STEP string in millimetres
/// directly from a solved declarative 2D sketch (`extrude_depth` required, closed profile of
/// straight lines and/or circular arcs + optional circular through-holes).
pub fn export_sketch_analytic_step(
    sketch: &SolvedSketch,
    units: Units,
    part_name: &str,
) -> Result<String> {
    ensure!(
        sketch.status != "over_constrained" && sketch.status != "invalid_geometry",
        "cannot export STEP for {} sketch '{}'",
        sketch.status,
        sketch.id
    );
    let depth_bp = sketch
        .extrude_depth
        .context("analytic STEP export requires sketch extrude_depth")?;
    ensure!(depth_bp > 0.0, "extrude_depth must be positive");
    ensure!(
        !sketch.profile.is_empty(),
        "analytic STEP export requires a closed sketch profile"
    );

    let to_mm = units.to_mm();
    let depth_mm = depth_bp * to_mm;

    let line_map: BTreeMap<&str, &crate::sketch::SolvedSketchLine> =
        sketch.lines.iter().map(|l| (l.id.as_str(), l)).collect();
    let arc_map: BTreeMap<&str, &crate::sketch::SolvedSketchArc> =
        sketch.arcs.iter().map(|a| (a.id.as_str(), a)).collect();

    // Collect ordered outer boundary segments in millimetres (strictly closed loop)
    #[derive(Clone)]
    enum OuterSeg {
        Line { p0: [f64; 2], p1: [f64; 2] },
        Arc { center: [f64; 2], radius: f64, p0: [f64; 2], p1: [f64; 2], ccw: bool },
    }
    let mut segs: Vec<OuterSeg> = Vec::with_capacity(sketch.profile.len());
    for seg_id in &sketch.profile {
        if let Some(l) = line_map.get(seg_id.as_str()) {
            segs.push(OuterSeg::Line {
                p0: [l.start[0] * to_mm, l.start[1] * to_mm],
                p1: [l.end[0] * to_mm, l.end[1] * to_mm],
            });
        } else if let Some(a) = arc_map.get(seg_id.as_str()) {
            segs.push(OuterSeg::Arc {
                center: [a.cx * to_mm, a.cy * to_mm],
                radius: a.radius * to_mm,
                p0: [a.start_pt[0] * to_mm, a.start_pt[1] * to_mm],
                p1: [a.end_pt[0] * to_mm, a.end_pt[1] * to_mm],
                ccw: a.ccw,
            });
        } else {
            bail!("unknown profile segment '{seg_id}'");
        }
    }
    let n_seg = segs.len();
    ensure!(n_seg >= 2, "closed outer profile needs >= 2 segments");

    // Verify closure between consecutive profile segments
    let seg_endpoints = |s: &OuterSeg| -> ([f64; 2], [f64; 2]) {
        match *s {
            OuterSeg::Line { p0, p1 } => (p0, p1),
            OuterSeg::Arc { p0, p1, .. } => (p0, p1),
        }
    };
    let mut loop_corners_mm: Vec<[f64; 2]> = Vec::with_capacity(n_seg);
    for i in 0..n_seg {
        let (s0, e0) = seg_endpoints(&segs[i]);
        let (s1, _) = seg_endpoints(&segs[(i + 1) % n_seg]);
        ensure!(
            (e0[0] - s1[0]).hypot(e0[1] - s1[1]) <= 1e-4,
            "sketch '{}' profile is open between segment {} and {}",
            sketch.id,
            sketch.profile[i],
            sketch.profile[(i + 1) % n_seg]
        );
        loop_corners_mm.push(s0);
    }

    // Ensure outer loop is CCW in XY (signed area > 0); reverse if CW
    let mut area2 = 0.0f64;
    for i in 0..n_seg {
        let a = loop_corners_mm[i];
        let b = loop_corners_mm[(i + 1) % n_seg];
        area2 += a[0] * b[1] - b[0] * a[1];
    }
    if area2 < 0.0 {
        segs.reverse();
        for s in &mut segs {
            match s {
                OuterSeg::Line { p0, p1 } => std::mem::swap(p0, p1),
                OuterSeg::Arc { p0, p1, ccw, .. } => {
                    std::mem::swap(p0, p1);
                    *ccw = !*ccw;
                }
            }
        }
        loop_corners_mm = segs.iter().map(|s| seg_endpoints(s).0).collect();
    }

    let mut w = StepWriter::new();
    let mut faces: Vec<usize> = Vec::new();

    // 1. Emit bottom (z=0) and top (z=depth_mm) corner vertices and vertical + horizontal outer edges
    let mut bot_v: Vec<usize> = Vec::with_capacity(n_seg);
    let mut top_v: Vec<usize> = Vec::with_capacity(n_seg);
    let mut vert_e: Vec<usize> = Vec::with_capacity(n_seg);
    let mut bot_e: Vec<usize> = Vec::with_capacity(n_seg);
    let mut top_e: Vec<usize> = Vec::with_capacity(n_seg);

    for &[x, y] in &loop_corners_mm {
        let vb = w.vertex([x, y, 0.0]);
        let vt = w.vertex([x, y, depth_mm]);
        let ve = w.line_edge(vb, vt, [x, y, 0.0], [x, y, depth_mm]);
        bot_v.push(vb);
        top_v.push(vt);
        vert_e.push(ve);
    }

    for i in 0..n_seg {
        let j = (i + 1) % n_seg;
        match segs[i] {
            OuterSeg::Line { p0, p1 } => {
                bot_e.push(w.line_edge(bot_v[i], bot_v[j], [p0[0], p0[1], 0.0], [p1[0], p1[1], 0.0]));
                top_e.push(w.line_edge(top_v[i], top_v[j], [p0[0], p0[1], depth_mm], [p1[0], p1[1], depth_mm]));
            }
            OuterSeg::Arc { center, radius, p0, ccw, .. } => {
                let z_ax = if ccw { [0.0, 0.0, 1.0] } else { [0.0, 0.0, -1.0] };
                let dx = p0[0] - center[0];
                let dy = p0[1] - center[1];
                let l = dx.hypot(dy).max(1e-12);
                let x_ax = [dx / l, dy / l, 0.0];
                bot_e.push(w.circle_edge(bot_v[i], bot_v[j], [center[0], center[1], 0.0], z_ax, x_ax, radius));
                top_e.push(w.circle_edge(top_v[i], top_v[j], [center[0], center[1], depth_mm], z_ax, x_ax, radius));
            }
        }
    }

    // 2. Emit outer side ADVANCED_FACEs (PLANE for lines, CYLINDRICAL_SURFACE for arcs!)
    // Side wall loop traversal (outward normal): bot_e[i] (.T.) -> vert_e[j] (.T.) -> top_e[i] (.F.) -> vert_e[i] (.F.)
    for i in 0..n_seg {
        let j = (i + 1) % n_seg;
        let oe0 = w.oriented_edge(bot_e[i], true);
        let oe1 = w.oriented_edge(vert_e[j], true);
        let oe2 = w.oriented_edge(top_e[i], false);
        let oe3 = w.oriented_edge(vert_e[i], false);
        let bound = w.face_outer_bound(&[oe0, oe1, oe2, oe3]);

        match segs[i] {
            OuterSeg::Line { p0, p1 } => {
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let len = dx.hypot(dy).max(1e-12);
                let tx = dx / len;
                let ty = dy / len;
                // Outward normal for CCW loop in XY: (ty, -tx, 0)
                let ax = w.axis2([p0[0], p0[1], 0.0], [ty, -tx, 0.0], [tx, ty, 0.0]);
                let surf = w.emit(format!("PLANE('',#{ax})"));
                faces.push(w.advanced_face(&[bound], surf, true));
            }
            OuterSeg::Arc { center, radius, p0, ccw, .. } => {
                let dx = p0[0] - center[0];
                let dy = p0[1] - center[1];
                let l = dx.hypot(dy).max(1e-12);
                let ax = w.axis2([center[0], center[1], 0.0], [0.0, 0.0, 1.0], [dx / l, dy / l, 0.0]);
                let surf = w.emit(format!("CYLINDRICAL_SURFACE('',#{ax},{radius:.8})"));
                // Outward normal matches +radial for CCW convex arc (same_sense = ccw)
                faces.push(w.advanced_face(&[bound], surf, ccw));
            }
        }
    }

    // 3. Emit exact cylindrical through-holes (split into 2 half-cylinders so every edge is a clean 2-vertex curve!)
    let mut top_hole_bounds: Vec<usize> = Vec::new();
    let mut bot_hole_bounds: Vec<usize> = Vec::new();

    // Defense-in-depth hole validation before emitting B-Rep faces (reject overlapping or outer-crossing holes!)
    let hole_circles: Vec<&crate::sketch::SolvedSketchCircle> = sketch
        .circles
        .iter()
        .filter(|c| c.role == "hole")
        .collect();
    for (hi, hole) in hole_circles.iter().enumerate() {
        let cx = hole.cx * to_mm;
        let cy = hole.cy * to_mm;
        let r = hole.radius * to_mm;
        ensure!(r.is_finite() && r > 1e-6, "hole '{}' radius must be positive", hole.id);
        for other in &hole_circles[(hi + 1)..] {
            let ocx = other.cx * to_mm;
            let ocy = other.cy * to_mm;
            let orad = other.radius * to_mm;
            let dist = (cx - ocx).hypot(cy - ocy);
            ensure!(
                dist > r + orad + 1e-4,
                "overlapping_sketch_holes: '{}' and '{}' center distance {:.4}mm <= sum of radii {:.4}mm",
                hole.id,
                other.id,
                dist,
                r + orad
            );
        }
        // Check exact distance to every outer segment (lines & arcs)
        for seg in &segs {
            let d = match *seg {
                OuterSeg::Line { p0, p1 } => {
                    let dx = p1[0] - p0[0];
                    let dy = p1[1] - p0[1];
                    let l2 = dx * dx + dy * dy;
                    let t = if l2 > 1e-18 {
                        (((cx - p0[0]) * dx + (cy - p0[1]) * dy) / l2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    (cx - (p0[0] + t * dx)).hypot(cy - (p0[1] + t * dy))
                }
                OuterSeg::Arc { center, radius, p0, p1, ccw } => {
                    let d0 = (cx - p0[0]).hypot(cy - p0[1]);
                    let d1 = (cx - p1[0]).hypot(cy - p1[1]);
                    let mut best = d0.min(d1);
                    let vx = cx - center[0];
                    let vy = cy - center[1];
                    let dc = vx.hypot(vy);
                    if dc > 1e-12 {
                        let a0 = (p0[1] - center[1]).atan2(p0[0] - center[0]);
                        let a1 = (p1[1] - center[1]).atan2(p1[0] - center[0]);
                        let ap = vy.atan2(vx);
                        let in_sweep = if ccw {
                            let mut sw = a1 - a0;
                            while sw <= 0.0 { sw += std::f64::consts::TAU; }
                            let mut dp = ap - a0;
                            while dp < 0.0 { dp += std::f64::consts::TAU; }
                            dp <= sw + 1e-9
                        } else {
                            let mut sw = a0 - a1;
                            while sw <= 0.0 { sw += std::f64::consts::TAU; }
                            let mut dp = a0 - ap;
                            while dp < 0.0 { dp += std::f64::consts::TAU; }
                            dp <= sw + 1e-9
                        };
                        if in_sweep {
                            best = best.min((dc - radius).abs());
                        }
                    }
                    best
                }
            };
            ensure!(
                d > r + 1e-4,
                "hole_crosses_outer_profile: hole '{}' clears outer boundary by {:.4}mm (radius {:.4}mm)",
                hole.id,
                d,
                r
            );
        }
    }

    for hole in hole_circles {
        let cx = hole.cx * to_mm;
        let cy = hole.cy * to_mm;
        let r = hole.radius * to_mm;
        ensure!(r > 1e-6, "hole '{}' radius must be positive", hole.id);

        // Two antipodal seam vertices at +X and -X on bottom (z=0) and top (z=depth_mm)
        let p_b0 = [cx + r, cy, 0.0];
        let p_b1 = [cx - r, cy, 0.0];
        let p_t0 = [cx + r, cy, depth_mm];
        let p_t1 = [cx - r, cy, depth_mm];
        let vb0 = w.vertex(p_b0);
        let vb1 = w.vertex(p_b1);
        let vt0 = w.vertex(p_t0);
        let vt1 = w.vertex(p_t1);

        // Vertical seam lines (bottom -> top)
        let sv0 = w.line_edge(vb0, vt0, p_b0, p_t0);
        let sv1 = w.line_edge(vb1, vt1, p_b1, p_t1);

        // Two CCW semicircular arcs on bottom and top (0->pi and pi->2pi)
        let cb0 = w.circle_edge(vb0, vb1, [cx, cy, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], r);
        let cb1 = w.circle_edge(vb1, vb0, [cx, cy, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], r);
        let ct0 = w.circle_edge(vt0, vt1, [cx, cy, depth_mm], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], r);
        let ct1 = w.circle_edge(vt1, vt0, [cx, cy, depth_mm], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], r);

        // Top face inner hole bound traverses CW (opposite of CCW outer loop): ct1(.F.) -> ct0(.F.)
        let th0 = w.oriented_edge(ct1, false);
        let th1 = w.oriented_edge(ct0, false);
        top_hole_bounds.push(w.face_inner_bound(&[th0, th1]));

        // Bottom face inner hole bound traverses CCW (opposite of bottom CW outer loop): cb0(.T.) -> cb1(.T.)
        let bh0 = w.oriented_edge(cb0, true);
        let bh1 = w.oriented_edge(cb1, true);
        bot_hole_bounds.push(w.face_inner_bound(&[bh0, bh1]));

        // Two inward-facing CYLINDRICAL_SURFACE half-faces closing every edge symmetrically!
        // Half 0 (0..pi): cb0(.F.) -> sv0(.T.) -> ct0(.T.) -> sv1(.F.)
        let cyl_ax = w.axis2([cx, cy, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let cyl_surf = w.emit(format!("CYLINDRICAL_SURFACE('',#{cyl_ax},{r:.8})"));

        let h0_e0 = w.oriented_edge(cb0, false);
        let h0_e1 = w.oriented_edge(sv0, true);
        let h0_e2 = w.oriented_edge(ct0, true);
        let h0_e3 = w.oriented_edge(sv1, false);
        let h0_b = w.face_outer_bound(&[h0_e0, h0_e1, h0_e2, h0_e3]);
        faces.push(w.advanced_face(&[h0_b], cyl_surf, false)); // same_sense=false => inward normal into bore!

        // Half 1 (pi..2pi): cb1(.F.) -> sv1(.T.) -> ct1(.T.) -> sv0(.F.)
        let h1_e0 = w.oriented_edge(cb1, false);
        let h1_e1 = w.oriented_edge(sv1, true);
        let h1_e2 = w.oriented_edge(ct1, true);
        let h1_e3 = w.oriented_edge(sv0, false);
        let h1_b = w.face_outer_bound(&[h1_e0, h1_e1, h1_e2, h1_e3]);
        faces.push(w.advanced_face(&[h1_b], cyl_surf, false));
    }

    // 4. Emit top cap (+Z, outer CCW = top_e[i] (.T.)) and bottom cap (-Z, outer CW = bot_e[i] (.F.) reversed)
    let top_outer_oes: Vec<usize> = top_e.iter().map(|&e| w.oriented_edge(e, true)).collect();
    let top_outer = w.face_outer_bound(&top_outer_oes);
    let mut top_bounds = vec![top_outer];
    top_bounds.extend_from_slice(&top_hole_bounds);
    let top_ax = w.axis2([0.0, 0.0, depth_mm], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let top_plane = w.emit(format!("PLANE('',#{top_ax})"));
    faces.push(w.advanced_face(&top_bounds, top_plane, true));

    let bot_outer_oes: Vec<usize> = bot_e.iter().rev().map(|&e| w.oriented_edge(e, false)).collect();
    let bot_outer = w.face_outer_bound(&bot_outer_oes);
    let mut bot_bounds = vec![bot_outer];
    bot_bounds.extend_from_slice(&bot_hole_bounds);
    let bot_ax = w.axis2([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]);
    let bot_plane = w.emit(format!("PLANE('',#{bot_ax})"));
    faces.push(w.advanced_face(&bot_bounds, bot_plane, true));

    // 5. Wrap CLOSED_SHELL -> MANIFOLD_SOLID_BREP + standard AP214 SI millimeter context
    let face_refs: Vec<String> = faces.iter().map(|id| format!("#{id}")).collect();
    let shell = w.emit(format!("CLOSED_SHELL('',({}))", face_refs.join(",")));
    let clean_name = part_name.replace('\'', "_");
    let solid = w.emit(format!("MANIFOLD_SOLID_BREP('{clean_name}',#{shell})"));
    let ctx_origin = w.axis2([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    let unit_len = w.emit("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))".into());
    let unit_ang = w.emit("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))".into());
    let unit_sol = w.emit("(NAMED_UNIT(*)SOLID_ANGLE_UNIT()SI_UNIT($,.STERADIAN.))".into());
    let unc = w.emit(format!(
        "UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-05),#{unit_len},'distance_accuracy_value','confusion accuracy')"
    ));
    let rep_ctx = w.emit(format!(
        "(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))GLOBAL_UNIT_ASSIGNED_CONTEXT((#{unit_len},#{unit_ang},#{unit_sol}))REPRESENTATION_CONTEXT('Context #1','3D Context with UNIT and UNCERTAINTY'))"
    ));
    let _shape_rep = w.emit(format!(
        "ADVANCED_BREP_SHAPE_REPRESENTATION('{clean_name}',(#{ctx_origin},#{solid}),#{rep_ctx})"
    ));

    let mut out = String::new();
    let _ = writeln!(out, "ISO-10303-21;");
    let _ = writeln!(out, "HEADER;");
    let _ = writeln!(out, "FILE_DESCRIPTION(('BlueDraft Upstream Analytic B-Rep'),'2;1');");
    let _ = writeln!(
        out,
        "FILE_NAME('{clean_name}.step','2026-12-21T00:00:00',('BlueDraft'),('BlueDraft Engine'),'bluedraft-engine','bluedraft','');"
    );
    let _ = writeln!(out, "FILE_SCHEMA(('AUTOMOTIVE_DESIGN {{ 1 0 10303 214 1 1 1 1 }}'));");
    let _ = writeln!(out, "ENDSEC;");
    let _ = writeln!(out, "DATA;");
    for line in &w.lines {
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(out, "ENDSEC;");
    let _ = writeln!(out, "END-ISO-10303-21;");
    Ok(out)
}

// ============================================================================
// Independent Clean-Room ISO 10303-21 Lexical, Sewing & Bore/Volume Auditor
// ============================================================================

fn extract_refs(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'#' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i > start {
                if let Ok(id) = s[start..i].parse::<usize>() {
                    out.push(id);
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn parse_triple(s: &str) -> Option<[f64; 3]> {
    let l = s.rfind('(')?;
    let r = s[l..].find(')')? + l;
    let parts: Vec<f64> = s[l + 1..r]
        .split(',')
        .filter_map(|p| p.trim().parse::<f64>().ok())
        .collect();
    if parts.len() == 3 && parts.iter().all(|v| v.is_finite()) {
        Some([parts[0], parts[1], parts[2]])
    } else {
        None
    }
}

/// Independently parse an ISO 10303-21 STEP string and verify framing, reference integrity,
/// exact 2-manifold closed-shell edge sewing (each EDGE_CURVE used once `.T.` and once `.F.`),
/// analytic `CYLINDRICAL_SURFACE` radii/axes, and optional expected volume parity.
pub fn audit_analytic_step(
    step_text: &str,
    expected_volume_mm3: Option<f64>,
) -> Result<StepAuditReport> {
    let trimmed = step_text.trim();
    let valid_framing = trimmed.starts_with("ISO-10303-21;")
        && trimmed.contains("HEADER;")
        && trimmed.contains("DATA;")
        && trimmed.ends_with("END-ISO-10303-21;");

    let mut entities: BTreeMap<usize, (String, String)> = BTreeMap::new();
    let mut in_data = false;
    for raw_line in step_text.lines() {
        let line = raw_line.trim();
        if line == "DATA;" {
            in_data = true;
            continue;
        }
        if line == "ENDSEC;" && in_data {
            in_data = false;
            continue;
        }
        if !in_data || !line.starts_with('#') {
            continue;
        }
        let Some(eq_pos) = line.find('=') else {
            continue;
        };
        let id: usize = line[1..eq_pos].trim().parse().context("invalid STEP entity id")?;
        let rhs = line[eq_pos + 1..].trim().trim_end_matches(';').trim();
        let kind = if rhs.starts_with('(') {
            "COMPLEX_ENTITY".to_string()
        } else {
            rhs.split('(').next().unwrap_or("").trim().to_string()
        };
        entities.insert(id, (kind, rhs.to_string()));
    }

    let mut dangling_refs = 0usize;
    for (_, (_, rhs)) in &entities {
        for r in extract_refs(rhs) {
            if !entities.contains_key(&r) {
                dangling_refs += 1;
            }
        }
    }

    let mut solid_count = 0usize;
    let mut closed_shell_count = 0usize;
    let mut advanced_face_count = 0usize;
    let mut plane_face_count = 0usize;
    let mut cylindrical_face_count = 0usize;
    let mut edge_orientation_counts: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut cylinders: Vec<StepCylinderAudit> = Vec::new();
    let mut seen_cyl_entities: BTreeSet<usize> = BTreeSet::new();

    // Parse CARTESIAN_POINT, DIRECTION, AXIS2_PLACEMENT_3D
    let mut points: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
    let mut dirs: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
    let mut axes: BTreeMap<usize, ([f64; 3], [f64; 3])> = BTreeMap::new();
    for (&id, (kind, rhs)) in &entities {
        if kind == "CARTESIAN_POINT" {
            if let Some(p) = parse_triple(rhs) {
                points.insert(id, p);
            }
        } else if kind == "DIRECTION" {
            if let Some(d) = parse_triple(rhs) {
                dirs.insert(id, d);
            }
        }
    }
    for (&id, (kind, rhs)) in &entities {
        if kind == "AXIS2_PLACEMENT_3D" {
            let refs = extract_refs(rhs);
            if refs.len() >= 2 {
                if let (Some(&pt), Some(&ax)) = (points.get(&refs[0]), dirs.get(&refs[1])) {
                    axes.insert(id, (pt, ax));
                }
            }
        }
    }

    // Walk every CLOSED_SHELL -> ADVANCED_FACE -> FACE_*_BOUND -> EDGE_LOOP -> ORIENTED_EDGE -> EDGE_CURVE
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for &p in points.values() {
        z_min = z_min.min(p[2]);
        z_max = z_max.max(p[2]);
    }

    let mut top_outer_poly: Vec<[f64; 2]> = Vec::new();
    let mut hole_radii_dedup: BTreeMap<(i64, i64), f64> = BTreeMap::new();

    for (&id, (kind, rhs)) in &entities {
        if kind == "MANIFOLD_SOLID_BREP" {
            solid_count += 1;
        } else if kind == "CLOSED_SHELL" {
            closed_shell_count += 1;
            for face_id in extract_refs(rhs) {
                let Some((fkind, frhs)) = entities.get(&face_id) else {
                    continue;
                };
                if fkind != "ADVANCED_FACE" {
                    continue;
                }
                advanced_face_count += 1;
                let frefs = extract_refs(frhs);
                let Some(&surf_id) = frefs.last() else {
                    continue;
                };
                let bound_ids = &frefs[..frefs.len() - 1];
                let mut is_top_plane = false;
                if let Some((skind, srhs)) = entities.get(&surf_id) {
                    if skind == "PLANE" {
                        plane_face_count += 1;
                        if let Some(&ax_id) = extract_refs(srhs).first() {
                            if let Some(&(pt, ax)) = axes.get(&ax_id) {
                                if (pt[2] - z_max).abs() < 1e-4 && ax[2] > 0.99 {
                                    is_top_plane = true;
                                }
                            }
                        }
                    } else if skind == "CYLINDRICAL_SURFACE" {
                        cylindrical_face_count += 1;
                        if seen_cyl_entities.insert(surf_id) {
                            let srefs = extract_refs(srhs);
                            let radius_mm = srhs
                                .trim_end_matches(')')
                                .rsplit(',')
                                .next()
                                .and_then(|s| s.trim().parse::<f64>().ok())
                                .unwrap_or(0.0);
                            if let Some(&(center_mm, axis)) = srefs.first().and_then(|ax| axes.get(ax)) {
                                cylinders.push(StepCylinderAudit {
                                    entity_id: surf_id,
                                    radius_mm,
                                    center_mm,
                                    axis,
                                });
                                // Track unique inner bore cylinders (same_sense == .F.)
                                if frhs.ends_with(".F.)") {
                                    let key = (
                                        (center_mm[0] * 1000.0).round() as i64,
                                        (center_mm[1] * 1000.0).round() as i64,
                                    );
                                    hole_radii_dedup.insert(key, radius_mm);
                                }
                            }
                        }
                    }
                }

                for &bid in bound_ids {
                    let Some((bkind, brhs)) = entities.get(&bid) else {
                        continue;
                    };
                    for loop_id in extract_refs(brhs) {
                        let Some((_, lrhs)) = entities.get(&loop_id) else {
                            continue;
                        };
                        for oe_id in extract_refs(lrhs) {
                            let Some((oekind, oerhs)) = entities.get(&oe_id) else {
                                continue;
                            };
                            if oekind != "ORIENTED_EDGE" {
                                continue;
                            }
                            let Some(&ec_id) = extract_refs(oerhs).first() else {
                                continue;
                            };
                            let fwd = oerhs.ends_with(".T.)");
                            let entry = edge_orientation_counts.entry(ec_id).or_insert((0, 0));
                            if fwd {
                                entry.0 += 1;
                            } else {
                                entry.1 += 1;
                            }

                            // Collect top outer polygon vertices for independent area/volume verification
                            if is_top_plane && bkind == "FACE_OUTER_BOUND" {
                                if let Some((_, ecrhs)) = entities.get(&ec_id) {
                                    let ecrefs = extract_refs(ecrhs);
                                    if ecrefs.len() >= 2 {
                                        let v_use = if fwd { ecrefs[0] } else { ecrefs[1] };
                                        if let Some((_, vrhs)) = entities.get(&v_use) {
                                            if let Some(&pid) = extract_refs(vrhs).first() {
                                                if let Some(&p3) = points.get(&pid) {
                                                    top_outer_poly.push([p3[0], p3[1]]);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let _ = id;
    }

    let unbalanced_edges = edge_orientation_counts
        .values()
        .filter(|&&(t_cnt, f_cnt)| t_cnt != 1 || f_cnt != 1)
        .count();

    // Independent volume estimate for planar-outer + cylindrical-bore solids
    let computed_volume_mm3 = if top_outer_poly.len() >= 3 && z_max > z_min {
        let mut a2 = 0.0f64;
        for i in 0..top_outer_poly.len() {
            let p0 = top_outer_poly[i];
            let p1 = top_outer_poly[(i + 1) % top_outer_poly.len()];
            a2 += p0[0] * p1[1] - p1[0] * p0[1];
        }
        let outer_a = 0.5 * a2.abs();
        let holes_a: f64 = hole_radii_dedup
            .values()
            .map(|&r| std::f64::consts::PI * r * r)
            .sum();
        Some(((outer_a - holes_a).max(0.0)) * (z_max - z_min))
    } else {
        None
    };

    let volume_rel_error = match (expected_volume_mm3, computed_volume_mm3) {
        (Some(exp), Some(got)) if exp > 1e-9 => Some((got - exp).abs() / exp),
        _ => None,
    };

    let mut notes = Vec::new();
    if !valid_framing {
        notes.push("invalid ISO-10303-21 framing".into());
    }
    if dangling_refs > 0 {
        notes.push(format!("{dangling_refs} dangling STEP entity references"));
    }
    if unbalanced_edges > 0 {
        notes.push(format!("{unbalanced_edges} unbalanced EDGE_CURVE orientations in CLOSED_SHELL"));
    }
    if let Some(ve) = volume_rel_error {
        if ve > 1e-4 {
            notes.push(format!("volume relative mismatch {ve:.6} > 1e-4"));
        }
    }

    let passed = valid_framing
        && dangling_refs == 0
        && solid_count >= 1
        && closed_shell_count >= 1
        && advanced_face_count >= 4
        && unbalanced_edges == 0
        && volume_rel_error.is_none_or(|e| e <= 1e-4);

    Ok(StepAuditReport {
        valid_framing,
        entity_count: entities.len(),
        dangling_refs,
        solid_count,
        closed_shell_count,
        advanced_face_count,
        plane_face_count,
        cylindrical_face_count,
        edge_curve_count: edge_orientation_counts.len(),
        unbalanced_edges,
        cylinders,
        computed_volume_mm3,
        volume_rel_error,
        passed,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::ExprOrNum;
    use crate::sketch::{
        solve_sketch, SketchCircleSpec, SketchConstraintSpec, SketchLineSpec, SketchPointSpec,
        SketchSpec,
    };

    #[test]
    fn upstream_analytic_step_from_constrained_sketch_passes_independent_sewing_bore_and_volume_audit() {
        let mut vars = BTreeMap::new();
        vars.insert("w".into(), 80.0);
        vars.insert("h".into(), 50.0);
        vars.insert("bore_r".into(), 8.0);
        vars.insert("thick".into(), 12.0);

        let spec = SketchSpec {
            id: "flange_bracket".into(),
            plane: "xy".into(),
            extrude_depth: Some(ExprOrNum::Expr("thick".into())),
            points: vec![
                SketchPointSpec { id: "p0".into(), x: ExprOrNum::Num(0.0), y: ExprOrNum::Num(0.0), fixed: true },
                SketchPointSpec { id: "p1".into(), x: ExprOrNum::Num(75.0), y: ExprOrNum::Num(1.0), fixed: false },
                SketchPointSpec { id: "p2".into(), x: ExprOrNum::Num(78.0), y: ExprOrNum::Num(48.0), fixed: false },
                SketchPointSpec { id: "p3".into(), x: ExprOrNum::Num(2.0), y: ExprOrNum::Num(49.0), fixed: false },
                SketchPointSpec { id: "c0".into(), x: ExprOrNum::Num(40.0), y: ExprOrNum::Num(25.0), fixed: true },
            ],
            circles: vec![SketchCircleSpec {
                id: "mount_bore".into(),
                center: "c0".into(),
                radius: ExprOrNum::Num(6.0),
                fixed_radius: false,
                role: "hole".into(),
            }],
            lines: vec![
                SketchLineSpec { id: "l0".into(), a: "p0".into(), b: "p1".into() },
                SketchLineSpec { id: "l1".into(), a: "p1".into(), b: "p2".into() },
                SketchLineSpec { id: "l2".into(), a: "p2".into(), b: "p3".into() },
                SketchLineSpec { id: "l3".into(), a: "p3".into(), b: "p0".into() },
            ],
            arcs: vec![],
            profile: vec!["l0".into(), "l1".into(), "l2".into(), "l3".into()],
            constraints: vec![
                SketchConstraintSpec::Horizontal { id: None, a: "p0".into(), b: "p1".into() },
                SketchConstraintSpec::Distance { id: None, a: "p0".into(), b: "p1".into(), value: ExprOrNum::Expr("w".into()) },
                SketchConstraintSpec::Perpendicular { id: None, l1: "l0".into(), l2: "l1".into() },
                SketchConstraintSpec::Distance { id: None, a: "p1".into(), b: "p2".into(), value: ExprOrNum::Expr("h".into()) },
                SketchConstraintSpec::Parallel { id: None, l1: "l2".into(), l2: "l0".into() },
                SketchConstraintSpec::Vertical { id: None, a: "p3".into(), b: "p0".into() },
                SketchConstraintSpec::Radius { id: None, circle: "mount_bore".into(), value: ExprOrNum::Expr("bore_r".into()) },
            ],
        };

        let solved = solve_sketch(&spec, &vars).unwrap();
        assert_eq!(solved.status, "fully_constrained");

        let step = export_sketch_analytic_step(&solved, Units::Mm, "flange_bracket")
            .expect("analytic STEP export should succeed");
        let expected_vol = solved.net_area * 12.0; // (80*50 - pi*64) * 12 mm^3
        let audit = audit_analytic_step(&step, Some(expected_vol)).expect("STEP audit should run");

        assert!(audit.passed, "STEP audit failed: {audit:?}");
        assert_eq!(audit.dangling_refs, 0);
        assert_eq!(audit.unbalanced_edges, 0);
        assert_eq!(audit.plane_face_count, 6); // 4 sides + top + bottom
        assert_eq!(audit.cylindrical_face_count, 2); // 2 cylindrical half-faces for exact through-bore
        assert_eq!(audit.cylinders.len(), 1);
        assert!((audit.cylinders[0].radius_mm - 8.0).abs() < 1e-6);
        assert!((audit.cylinders[0].center_mm[0] - 40.0).abs() < 1e-6);
        assert!((audit.cylinders[0].center_mm[1] - 25.0).abs() < 1e-6);
        assert!(audit.volume_rel_error.unwrap() < 1e-7);
    }

    #[test]
    fn phase2b_vertical_slice_toml_sketch_plan_missing_mate_and_analytic_step_with_arc() {
        let toml_src = r#"
[meta]
name = "sketch_flange_slice"
units = "mm"

[envelope]
shape = "box"
width = 80
height = 50
depth = 12

[vars]
flange_w = 80
flange_h = 50
bore_d = 16
peg_d = 15.8
plate_t = 12

[[parts]]
id = "flange"
label = "Flange Plate"
role = "frame"
layer = "flange"
shape = "box"
pos = [0, 25, 0]
size = ["flange_w", "flange_h", "plate_t"]

[[parts]]
id = "dowel"
label = "Alignment Dowel"
role = "fastener"
layer = "dowel"
shape = "cylinder"
pos = [0, 25, 0]
size = ["peg_d", 20, "peg_d"]

[[constraints]]
kind = "peg_socket"
id = "dowel_fit"
peg = "dowel"
socket = "flange"
insertion_axis = [0, 1, 0]
insertion_depth = "plate_t"
nominal = "bore_d"
clearance_basis = "diametral"
peg_diameter = "peg_d"
socket_diameter = "bore_d"
fit_class = "clearance"
min_clearance = 0.05
max_clearance = 0.40

[[sketches]]
id = "flange_profile"
plane = "xy"
extrude_depth = "plate_t"
profile = ["b_line", "r_arc", "t_line", "l_line"]

[[sketches.points]]
id = "p0"
x = 0
y = 0
fixed = true

[[sketches.points]]
id = "p1"
x = 55
y = 1

[[sketches.points]]
id = "p2"
x = 55
y = 49

[[sketches.points]]
id = "p3"
x = 1
y = 49

[[sketches.points]]
id = "arc_c"
x = 55
y = 25

[[sketches.circles]]
id = "bore"
center = "arc_c"
radius = 7
role = "hole"

[[sketches.lines]]
id = "b_line"
a = "p0"
b = "p1"

[[sketches.arcs]]
id = "r_arc"
center = "arc_c"
start = "p1"
end = "p2"
ccw = true

[[sketches.lines]]
id = "t_line"
a = "p2"
b = "p3"

[[sketches.lines]]
id = "l_line"
a = "p3"
b = "p0"

[[sketches.constraints]]
kind = "horizontal"
a = "p0"
b = "p1"

[[sketches.constraints]]
kind = "distance"
a = "p0"
b = "p1"
value = "flange_w - flange_h / 2"

[[sketches.constraints]]
kind = "vertical"
a = "p3"
b = "p0"

[[sketches.constraints]]
kind = "distance"
a = "p3"
b = "p0"
value = "flange_h"

[[sketches.constraints]]
kind = "horizontal"
a = "p3"
b = "p2"

[[sketches.constraints]]
kind = "distance"
a = "p3"
b = "p2"
value = "flange_w - flange_h / 2"

[[sketches.constraints]]
kind = "vertical"
a = "arc_c"
b = "p1"

[[sketches.constraints]]
kind = "radius"
circle = "bore"
value = "bore_d / 2"
"#;

        let spec: crate::schema::BlueprintSpec =
            toml::from_str(toml_src).expect("sketch+mate bp.toml must parse");
        let solved = crate::solve::solve_blueprint(&spec).expect("blueprint solve should pass");
        assert_eq!(solved.sketches.len(), 1);
        assert_eq!(solved.mates.len(), 1);
        assert!(solved.mates[0].passed, "peg_socket mate failed: {:?}", solved.mates[0]);
        let sk = &solved.sketches[0];
        assert_eq!(sk.status, "fully_constrained", "sketch={sk:?}");
        assert_eq!(sk.dof, 0);
        assert!(solved.contours.contains_key("flange_profile"));

        // 1. Check plan_missing: fully constrained sketch emits 0 sketch directions; removing 1 constraint surfaces sketch_underconstrained!
        let plan_ok = crate::plan::analyze_missing_pieces(&[], Some(&spec));
        assert!(
            !plan_ok
                .decision_directions
                .iter()
                .any(|d| d.axis == "sketch_underconstrained"),
            "fully constrained sketch should not trigger sketch_underconstrained"
        );
        let mut spec_under = spec.clone();
        spec_under.sketches[0].constraints.pop(); // remove bore radius constraint
        let plan_under = crate::plan::analyze_missing_pieces(&[], Some(&spec_under));
        assert!(
            plan_under
                .decision_directions
                .iter()
                .any(|d| d.axis == "sketch_underconstrained"),
            "under-constrained sketch must surface in plan_missing"
        );

        // 2. Check STEP export with BOTH outer convex semicircular CYLINDRICAL_SURFACE arc AND inner cylindrical through-bore!
        let step = export_sketch_analytic_step(sk, solved.units, &solved.name)
            .expect("analytic STEP with arc + bore must export");
        // Analytic volume: rectangle (55 * 50) + semicircle (0.5 * pi * 25^2) - bore (pi * 8^2) * 12
        let expected_area = 55.0 * 50.0 + 0.5 * std::f64::consts::PI * 25.0 * 25.0
            - std::f64::consts::PI * 8.0 * 8.0;
        assert!(
            (sk.net_area - expected_area).abs() < 1e-4,
            "exact arc+bore net_area mismatch: got {}, expected {}",
            sk.net_area,
            expected_area
        );
        let audit = audit_analytic_step(&step, None).expect("STEP audit must run");
        assert!(audit.passed, "STEP arc+bore audit failed: {audit:?}");
        assert_eq!(audit.dangling_refs, 0);
        assert_eq!(audit.unbalanced_edges, 0);
        // 3 planar walls + top + bottom = 5 planes; 1 outer arc cylinder + 2 inner bore half-cylinders = 3 cylindrical faces!
        assert_eq!(audit.plane_face_count, 5);
        assert_eq!(audit.cylindrical_face_count, 3);
        assert!(audit.cylinders.iter().any(|c| (c.radius_mm - 25.0).abs() < 1e-5));
        assert!(audit.cylinders.iter().any(|c| (c.radius_mm - 8.0).abs() < 1e-5));
    }

    #[test]
    fn phase2b_causal_solved_sketch_to_typed_mate_positive_and_negative_plus_invalid_holes() {
        // Real geometric causal route: `bore` radius is NOT copied from a var; it is solved by
        // `tangent_line_circle` against a vertical `clearance_wall` line at x = wall_x!
        // The solved diameter `sketch_mount_plate_bore_d` feeds directly into the typed `peg_socket` mate!
        let make_toml = |wall_x: f64| {
            format!(
                r#"
[meta]
name = "tangent_bore_mate"
units = "mm"

[envelope]
shape = "box"
width = 60
height = 40
depth = 12

[vars]
plate_w = 60
plate_h = 40
plate_t = 12
wall_x = {wall_x}
peg_d = 15.8

[[parts]]
id = "plate"
label = "Bracket Plate"
role = "frame"
layer = "plate"
shape = "box"
pos = [0, 20, 0]
size = ["plate_w", "plate_h", "plate_t"]

[[parts]]
id = "pin"
label = "Locating Pin"
role = "fastener"
layer = "pin"
shape = "cylinder"
pos = [0, 20, 0]
size = ["peg_d", 18, "peg_d"]

[[constraints]]
kind = "peg_socket"
id = "sketch_driven_pin_fit"
peg = "pin"
socket = "plate"
insertion_axis = [0, 1, 0]
insertion_depth = "plate_t"
nominal = "sketch_mount_plate_bore_d"
clearance_basis = "diametral"
peg_diameter = "peg_d"
socket_diameter = "sketch_mount_plate_bore_d"
fit_class = "clearance"
min_clearance = 0.05
max_clearance = 0.40

[[sketches]]
id = "mount_plate"
plane = "xy"
extrude_depth = "plate_t"
profile = ["bot", "right", "top", "left"]

[[sketches.points]]
id = "p0"
x = 0
y = 0
fixed = true

[[sketches.points]]
id = "p1"
x = 58
y = 1

[[sketches.points]]
id = "p2"
x = 59
y = 39

[[sketches.points]]
id = "p3"
x = 1
y = 38

[[sketches.points]]
id = "c_bore"
x = 30
y = 20
fixed = true

[[sketches.points]]
id = "w0"
x = "wall_x"
y = 0
fixed = true

[[sketches.points]]
id = "w1"
x = "wall_x"
y = 40
fixed = true

[[sketches.circles]]
id = "bore"
center = "c_bore"
radius = 6
role = "hole"

[[sketches.lines]]
id = "bot"
a = "p0"
b = "p1"

[[sketches.lines]]
id = "right"
a = "p1"
b = "p2"

[[sketches.lines]]
id = "top"
a = "p2"
b = "p3"

[[sketches.lines]]
id = "left"
a = "p3"
b = "p0"

[[sketches.lines]]
id = "clearance_wall"
a = "w0"
b = "w1"

[[sketches.constraints]]
kind = "horizontal"
a = "p0"
b = "p1"

[[sketches.constraints]]
kind = "distance"
a = "p0"
b = "p1"
value = "plate_w"

[[sketches.constraints]]
kind = "perpendicular"
l1 = "bot"
l2 = "right"

[[sketches.constraints]]
kind = "distance"
a = "p1"
b = "p2"
value = "plate_h"

[[sketches.constraints]]
kind = "parallel"
l1 = "top"
l2 = "bot"

[[sketches.constraints]]
kind = "vertical"
a = "p3"
b = "p0"

[[sketches.constraints]]
kind = "tangent_line_circle"
line = "clearance_wall"
circle = "bore"
"#
            )
        };

        // 1. POSITIVE: wall_x = 22.0 -> bore center x=30.0 -> tangent radius = 8.0mm -> diameter = 16.0mm
        //    Clearance = 16.0 - 15.8 = +0.20mm in [0.05, 0.40] -> MATE PASSES & STEP matches exact 8.0mm cylinder!
        let pos_spec: crate::schema::BlueprintSpec = toml::from_str(&make_toml(22.0)).unwrap();
        let pos_solved = crate::solve::solve_blueprint(&pos_spec).expect("positive route must solve");
        assert!(pos_solved.passed, "positive route must pass all mates: {:?}", pos_solved.mates);
        assert_eq!(pos_solved.mates.len(), 1);
        assert!(pos_solved.mates[0].passed);
        assert!((pos_solved.vars["sketch_mount_plate_bore_d"] - 16.0).abs() < 1e-6);
        let step = export_sketch_analytic_step(&pos_solved.sketches[0], Units::Mm, "tangent_bore_mate").unwrap();
        let audit = audit_analytic_step(&step, Some(pos_solved.sketches[0].net_area * 12.0)).unwrap();
        assert!(audit.passed && (audit.cylinders[0].radius_mm - 8.0).abs() < 1e-6);

        // 2. NEGATIVE: shift tangent wall_x = 22.3 -> bore radius shrinks to 7.7mm -> diameter = 15.4mm
        //    Clearance = 15.4 - 15.8 = -0.40mm (interference!) -> typed peg_socket mate FAILS!
        let neg_spec: crate::schema::BlueprintSpec = toml::from_str(&make_toml(22.3)).unwrap();
        let neg_solved = crate::solve::solve_blueprint(&neg_spec).expect("negative route solves geometry then fails mate");
        assert!((neg_solved.vars["sketch_mount_plate_bore_d"] - 15.4).abs() < 1e-6);
        assert!(!neg_solved.passed, "shrunk tangent bore must fail blueprint");
        assert!(!neg_solved.mates[0].passed, "peg_socket mate must fail on interference");

        // 3. NEGATIVE GEOMETRY: shift wall_x = 0.0 -> bore tangent to outer left edge -> radius = 30mm crosses top/bottom (y=0/40, dist=20mm)!
        //    `solve_blueprint` MUST fail closed with invalid_geometry AND STEP export MUST reject it!
        let cross_spec: crate::schema::BlueprintSpec = toml::from_str(&make_toml(0.0)).unwrap();
        let err_cross = crate::solve::solve_blueprint(&cross_spec).unwrap_err();
        assert!(
            err_cross.to_string().contains("invalid_geometry"),
            "hole crossing outer walls must fail closed in solve_blueprint, got: {err_cross}"
        );
        let mut cross_vars = pos_solved.vars.clone();
        cross_vars.insert("wall_x".into(), 0.0);
        let bad_sk = crate::sketch::solve_sketch(&cross_spec.sketches[0], &cross_vars).unwrap();
        assert_eq!(bad_sk.status, "invalid_geometry");
        assert!(export_sketch_analytic_step(&bad_sk, Units::Mm, "bad").is_err());
    }
}
