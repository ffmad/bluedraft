//! Phase 2B Clean-Room Declarative 2D Levenberg-Marquardt Constraint Sketcher (`[[sketches]]`).
//!
//! Textbook damped Gauss-Newton / Levenberg-Marquardt nonlinear least squares (Nocedal & Wright)
//! with column-pivoted QR Jacobian rank analysis for exact Degrees-of-Freedom (DoF) diagnostics.
//!
//! Guarantees:
//! - Pure declarative blueprint authoring (`[[sketches]]` in `.bp.toml`): zero imperative mutation.
//! - Reports exact remaining DoF (`dof > 0`) to `plan_missing` (`sketch_underconstrained`).
//! - Fails closed on over-constrained or conflicting geometric loops with per-constraint residuals.
//! - Compiles solved closed profiles (lines + circular arcs) into CCW 2D contours (`solved.contours`)
//!   and exact analytic geometry consumed directly by upstream STEP B-Rep export (`step_analytic.rs`).

use crate::expr::eval_expr;
use crate::schema::ExprOrNum;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

const LM_MAX_ITERS: usize = 200;
const LM_CONVERGE_INF: f64 = 1e-10;
const LM_FAIL_INF: f64 = 1e-6;
const FD_STEP: f64 = 1e-7;
const RANK_REL_TOL: f64 = 1e-7;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SketchPointSpec {
    pub id: String,
    pub x: ExprOrNum,
    pub y: ExprOrNum,
    #[serde(default)]
    pub fixed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SketchCircleSpec {
    pub id: String,
    pub center: String,
    pub radius: ExprOrNum,
    #[serde(default)]
    pub fixed_radius: bool,
    #[serde(default = "default_circle_role")]
    pub role: String, // "hole" | "boss" | "construction"
}

fn default_circle_role() -> String {
    "hole".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SketchLineSpec {
    pub id: String,
    pub a: String,
    pub b: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SketchArcSpec {
    pub id: String,
    pub center: String,
    pub start: String,
    pub end: String,
    #[serde(default = "default_true")]
    pub ccw: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SketchConstraintSpec {
    Fix {
        #[serde(default)]
        id: Option<String>,
        point: String,
        x: ExprOrNum,
        y: ExprOrNum,
    },
    Coincident {
        #[serde(default)]
        id: Option<String>,
        a: String,
        b: String,
    },
    Horizontal {
        #[serde(default)]
        id: Option<String>,
        a: String,
        b: String,
    },
    Vertical {
        #[serde(default)]
        id: Option<String>,
        a: String,
        b: String,
    },
    Distance {
        #[serde(default)]
        id: Option<String>,
        a: String,
        b: String,
        value: ExprOrNum,
    },
    Parallel {
        #[serde(default)]
        id: Option<String>,
        l1: String,
        l2: String,
    },
    Perpendicular {
        #[serde(default)]
        id: Option<String>,
        l1: String,
        l2: String,
    },
    EqualLength {
        #[serde(default)]
        id: Option<String>,
        l1: String,
        l2: String,
    },
    Angle {
        #[serde(default)]
        id: Option<String>,
        l1: String,
        l2: String,
        degrees: ExprOrNum,
    },
    Radius {
        #[serde(default)]
        id: Option<String>,
        circle: String,
        value: ExprOrNum,
    },
    Concentric {
        #[serde(default)]
        id: Option<String>,
        c1: String,
        c2: String,
    },
    TangentLineCircle {
        #[serde(default)]
        id: Option<String>,
        line: String,
        circle: String,
    },
    PointOnCircle {
        #[serde(default)]
        id: Option<String>,
        point: String,
        circle: String,
    },
    Symmetric {
        #[serde(default)]
        id: Option<String>,
        a: String,
        b: String,
        axis: String, // "x" | "y"
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SketchSpec {
    pub id: String,
    #[serde(default = "default_plane")]
    pub plane: String, // "xy" | "xz" | "yz"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extrude_depth: Option<ExprOrNum>,
    #[serde(default)]
    pub points: Vec<SketchPointSpec>,
    #[serde(default)]
    pub circles: Vec<SketchCircleSpec>,
    #[serde(default)]
    pub lines: Vec<SketchLineSpec>,
    #[serde(default)]
    pub arcs: Vec<SketchArcSpec>,
    #[serde(default)]
    pub profile: Vec<String>,
    #[serde(default)]
    pub constraints: Vec<SketchConstraintSpec>,
}

fn default_plane() -> String {
    "xy".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedSketchPoint {
    pub id: String,
    pub x: f64,
    pub y: f64,
    pub fixed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedSketchCircle {
    pub id: String,
    pub center: String,
    pub cx: f64,
    pub cy: f64,
    pub radius: f64,
    pub role: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedSketchLine {
    pub id: String,
    pub a: String,
    pub b: String,
    pub start: [f64; 2],
    pub end: [f64; 2],
    pub length: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedSketchArc {
    pub id: String,
    pub center: String,
    pub start: String,
    pub end: String,
    pub cx: f64,
    pub cy: f64,
    pub radius: f64,
    pub start_pt: [f64; 2],
    pub end_pt: [f64; 2],
    pub ccw: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstraintResidualInfo {
    pub label: String,
    pub residual: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvedSketch {
    pub id: String,
    pub plane: String,
    pub extrude_depth: Option<f64>,
    pub status: String, // "fully_constrained" | "under_constrained" | "redundant_constraints" | "over_constrained" | "invalid_geometry"
    pub free_variables: usize,
    pub equations: usize,
    pub jacobian_rank: usize,
    pub dof: usize,
    pub iterations: usize,
    pub max_residual: f64,
    pub points: Vec<SolvedSketchPoint>,
    pub circles: Vec<SolvedSketchCircle>,
    pub lines: Vec<SolvedSketchLine>,
    pub arcs: Vec<SolvedSketchArc>,
    pub profile: Vec<String>,
    pub contour: Vec<[f64; 2]>,
    pub outer_area: f64,
    pub hole_area: f64,
    pub net_area: f64,
    pub offending_constraints: Vec<ConstraintResidualInfo>,
}

fn eval_e(e: &ExprOrNum, vars: &BTreeMap<String, f64>) -> Result<f64> {
    let v = match e {
        ExprOrNum::Num(n) => *n,
        ExprOrNum::Expr(s) => eval_expr(s, vars)?,
    };
    ensure!(v.is_finite(), "non-finite sketch expression result");
    Ok(v)
}

#[derive(Debug, Clone)]
enum CompiledEq {
    FixX { pt: usize, target: f64, label: String },
    FixY { pt: usize, target: f64, label: String },
    CoincX { a: usize, b: usize, label: String },
    CoincY { a: usize, b: usize, label: String },
    Horizontal { a: usize, b: usize, label: String },
    Vertical { a: usize, b: usize, label: String },
    Distance { a: usize, b: usize, target: f64, label: String },
    Parallel { a1: usize, b1: usize, a2: usize, b2: usize, label: String },
    Perpendicular { a1: usize, b1: usize, a2: usize, b2: usize, label: String },
    EqualLength { a1: usize, b1: usize, a2: usize, b2: usize, label: String },
    Angle { a1: usize, b1: usize, a2: usize, b2: usize, target_rad: f64, label: String },
    Radius { circle: usize, target: f64, label: String },
    TangentLineCircle { a: usize, b: usize, center: usize, circle: usize, label: String },
    PointOnCircle { pt: usize, center: usize, circle: usize, label: String },
    ArcEqualRadius { center: usize, start: usize, end: usize, label: String },
    SymX { a: usize, b: usize, label: String },
    SymY { a: usize, b: usize, label: String },
}

impl CompiledEq {
    fn label(&self) -> &str {
        match self {
            CompiledEq::FixX { label, .. }
            | CompiledEq::FixY { label, .. }
            | CompiledEq::CoincX { label, .. }
            | CompiledEq::CoincY { label, .. }
            | CompiledEq::Horizontal { label, .. }
            | CompiledEq::Vertical { label, .. }
            | CompiledEq::Distance { label, .. }
            | CompiledEq::Parallel { label, .. }
            | CompiledEq::Perpendicular { label, .. }
            | CompiledEq::EqualLength { label, .. }
            | CompiledEq::Angle { label, .. }
            | CompiledEq::Radius { label, .. }
            | CompiledEq::TangentLineCircle { label, .. }
            | CompiledEq::PointOnCircle { label, .. }
            | CompiledEq::ArcEqualRadius { label, .. }
            | CompiledEq::SymX { label, .. }
            | CompiledEq::SymY { label, .. } => label.as_str(),
        }
    }
}

struct EvalState<'a> {
    base_pts: &'a [[f64; 2]],
    pt_var: &'a [(Option<usize>, Option<usize>)],
    base_radii: &'a [f64],
    rad_var: &'a [Option<usize>],
}

impl<'a> EvalState<'a> {
    fn pt(&self, idx: usize, x: &[f64]) -> [f64; 2] {
        let px = self.pt_var[idx].0.map_or(self.base_pts[idx][0], |vi| x[vi]);
        let py = self.pt_var[idx].1.map_or(self.base_pts[idx][1], |vi| x[vi]);
        [px, py]
    }

    fn rad(&self, idx: usize, x: &[f64]) -> f64 {
        self.rad_var[idx].map_or(self.base_radii[idx], |vi| x[vi])
    }

    fn eval_eq(&self, eq: &CompiledEq, x: &[f64]) -> f64 {
        match *eq {
            CompiledEq::FixX { pt, target, .. } => self.pt(pt, x)[0] - target,
            CompiledEq::FixY { pt, target, .. } => self.pt(pt, x)[1] - target,
            CompiledEq::CoincX { a, b, .. } => self.pt(a, x)[0] - self.pt(b, x)[0],
            CompiledEq::CoincY { a, b, .. } => self.pt(a, x)[1] - self.pt(b, x)[1],
            CompiledEq::Horizontal { a, b, .. } => self.pt(a, x)[1] - self.pt(b, x)[1],
            CompiledEq::Vertical { a, b, .. } => self.pt(a, x)[0] - self.pt(b, x)[0],
            CompiledEq::Distance { a, b, target, .. } => {
                let pa = self.pt(a, x);
                let pb = self.pt(b, x);
                (pb[0] - pa[0]).hypot(pb[1] - pa[1]) - target
            }
            CompiledEq::Parallel { a1, b1, a2, b2, .. } => {
                let p1a = self.pt(a1, x);
                let p1b = self.pt(b1, x);
                let p2a = self.pt(a2, x);
                let p2b = self.pt(b2, x);
                let d1 = [p1b[0] - p1a[0], p1b[1] - p1a[1]];
                let d2 = [p2b[0] - p2a[0], p2b[1] - p2a[1]];
                let scale = (d1[0].hypot(d1[1]) * d2[0].hypot(d2[1])).max(1e-9);
                (d1[0] * d2[1] - d1[1] * d2[0]) / scale
            }
            CompiledEq::Perpendicular { a1, b1, a2, b2, .. } => {
                let p1a = self.pt(a1, x);
                let p1b = self.pt(b1, x);
                let p2a = self.pt(a2, x);
                let p2b = self.pt(b2, x);
                let d1 = [p1b[0] - p1a[0], p1b[1] - p1a[1]];
                let d2 = [p2b[0] - p2a[0], p2b[1] - p2a[1]];
                let scale = (d1[0].hypot(d1[1]) * d2[0].hypot(d2[1])).max(1e-9);
                (d1[0] * d2[0] + d1[1] * d2[1]) / scale
            }
            CompiledEq::EqualLength { a1, b1, a2, b2, .. } => {
                let p1a = self.pt(a1, x);
                let p1b = self.pt(b1, x);
                let p2a = self.pt(a2, x);
                let p2b = self.pt(b2, x);
                (p1b[0] - p1a[0]).hypot(p1b[1] - p1a[1]) - (p2b[0] - p2a[0]).hypot(p2b[1] - p2a[1])
            }
            CompiledEq::Angle { a1, b1, a2, b2, target_rad, .. } => {
                let p1a = self.pt(a1, x);
                let p1b = self.pt(b1, x);
                let p2a = self.pt(a2, x);
                let p2b = self.pt(b2, x);
                let d1 = [p1b[0] - p1a[0], p1b[1] - p1a[1]];
                let d2 = [p2b[0] - p2a[0], p2b[1] - p2a[1]];
                let cr = d1[0] * d2[1] - d1[1] * d2[0];
                let dt = d1[0] * d2[0] + d1[1] * d2[1];
                let ang = cr.atan2(dt);
                let mut diff = ang - target_rad;
                while diff > std::f64::consts::PI {
                    diff -= std::f64::consts::TAU;
                }
                while diff < -std::f64::consts::PI {
                    diff += std::f64::consts::TAU;
                }
                diff
            }
            CompiledEq::Radius { circle, target, .. } => self.rad(circle, x) - target,
            CompiledEq::TangentLineCircle { a, b, center, circle, .. } => {
                let pa = self.pt(a, x);
                let pb = self.pt(b, x);
                let pc = self.pt(center, x);
                let r = self.rad(circle, x);
                let dx = pb[0] - pa[0];
                let dy = pb[1] - pa[1];
                let len = dx.hypot(dy).max(1e-9);
                let dist = ((pc[0] - pa[0]) * dy - (pc[1] - pa[1]) * dx).abs() / len;
                dist - r.abs()
            }
            CompiledEq::PointOnCircle { pt, center, circle, .. } => {
                let pp = self.pt(pt, x);
                let pc = self.pt(center, x);
                let r = self.rad(circle, x);
                (pp[0] - pc[0]).hypot(pp[1] - pc[1]) - r.abs()
            }
            CompiledEq::ArcEqualRadius { center, start, end, .. } => {
                let pc = self.pt(center, x);
                let ps = self.pt(start, x);
                let pe = self.pt(end, x);
                (ps[0] - pc[0]).hypot(ps[1] - pc[1]) - (pe[0] - pc[0]).hypot(pe[1] - pc[1])
            }
            CompiledEq::SymX { a, b, .. } => self.pt(a, x)[0] + self.pt(b, x)[0],
            CompiledEq::SymY { a, b, .. } => self.pt(a, x)[1] + self.pt(b, x)[1],
        }
    }

    fn eval_residuals(&self, eqs: &[CompiledEq], x: &[f64]) -> Vec<f64> {
        eqs.iter().map(|e| self.eval_eq(e, x)).collect()
    }

    fn eval_jacobian(&self, eqs: &[CompiledEq], x: &[f64]) -> Vec<Vec<f64>> {
        let m = eqs.len();
        let n = x.len();
        let mut j = vec![vec![0.0; n]; m];
        let mut xp = x.to_vec();
        let mut xm = x.to_vec();
        for col in 0..n {
            let h = FD_STEP * (1.0 + x[col].abs());
            xp[col] = x[col] + h;
            xm[col] = x[col] - h;
            for row in 0..m {
                let rp = self.eval_eq(&eqs[row], &xp);
                let rm = self.eval_eq(&eqs[row], &xm);
                j[row][col] = (rp - rm) / (2.0 * h);
            }
            xp[col] = x[col];
            xm[col] = x[col];
        }
        j
    }
}

fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    if n == 0 {
        return Some(Vec::new());
    }
    for col in 0..n {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for row in (col + 1)..n {
            let v = a[row][col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if best < 1e-18 || !best.is_finite() {
            return None;
        }
        if piv != col {
            a.swap(piv, col);
            b.swap(piv, col);
        }
        let diag = a[col][col];
        for row in (col + 1)..n {
            let f = a[row][col] / diag;
            if f.abs() <= 1e-24 {
                continue;
            }
            for k in col..n {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut sol = vec![0.0; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for k in (row + 1)..n {
            sum -= a[row][k] * sol[k];
        }
        sol[row] = sum / a[row][row];
        if !sol[row].is_finite() {
            return None;
        }
    }
    Some(sol)
}

/// Column-pivoted Householder QR numerical rank of an m x n Jacobian matrix.
fn numerical_jacobian_rank(jac: &[Vec<f64>]) -> usize {
    let m = jac.len();
    if m == 0 {
        return 0;
    }
    let n = jac[0].len();
    if n == 0 {
        return 0;
    }
    // Work on column-major copy
    let mut cols: Vec<Vec<f64>> = (0..n)
        .map(|c| (0..m).map(|r| jac[r][c]).collect())
        .collect();
    let k_max = m.min(n);
    let mut diag_r = Vec::with_capacity(k_max);

    for k in 0..k_max {
        // Choose remaining column with largest residual norm
        let mut best_c = k;
        let mut best_norm_sq = 0.0f64;
        for c in k..n {
            let nsq: f64 = cols[c][k..m].iter().map(|v| v * v).sum();
            if nsq > best_norm_sq {
                best_norm_sq = nsq;
                best_c = c;
            }
        }
        if best_norm_sq <= 1e-24 {
            break;
        }
        cols.swap(k, best_c);

        // Householder reflection on cols[k][k..m]
        let norm = best_norm_sq.sqrt();
        let x0 = cols[k][k];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let alpha = -sign * norm;
        let mut v = vec![0.0; m - k];
        v[0] = x0 - alpha;
        for i in 1..(m - k) {
            v[i] = cols[k][k + i];
        }
        let v_norm_sq: f64 = v.iter().map(|x| x * x).sum();
        diag_r.push(alpha.abs());
        if v_norm_sq <= 1e-30 {
            continue;
        }
        for c in k..n {
            let dot: f64 = (0..(m - k)).map(|i| v[i] * cols[c][k + i]).sum();
            let factor = 2.0 * dot / v_norm_sq;
            for i in 0..(m - k) {
                cols[c][k + i] -= factor * v[i];
            }
        }
    }

    let max_r = diag_r.iter().copied().fold(0.0f64, f64::max);
    if max_r <= 1e-12 {
        return 0;
    }
    let thresh = max_r * RANK_REL_TOL;
    diag_r.iter().filter(|&&d| d > thresh).count()
}

fn polygon_signed_area(pts: &[[f64; 2]]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

/// Solve a declarative 2D `SketchSpec` using textbook Levenberg-Marquardt nonlinear least squares.
/// Returns `Ok(SolvedSketch)` for fully/under/redundant-constrained sketches, and returns
/// `Ok(SolvedSketch { status: "over_constrained", .. })` when conflicting constraints cannot be met
/// (so callers like `solve.rs` can fail closed with offending constraint details!).
pub fn solve_sketch(spec: &SketchSpec, vars: &BTreeMap<String, f64>) -> Result<SolvedSketch> {
    ensure!(!spec.id.trim().is_empty(), "sketch id must be non-empty");
    ensure!(
        matches!(spec.plane.as_str(), "xy" | "xz" | "yz"),
        "sketch '{}' plane must be 'xy', 'xz', or 'yz'",
        spec.id
    );
    let extrude_depth = spec
        .extrude_depth
        .as_ref()
        .map(|e| eval_e(e, vars))
        .transpose()?;
    if let Some(d) = extrude_depth {
        ensure!(d > 0.0, "sketch '{}' extrude_depth must be positive", spec.id);
    }

    let mut pt_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut base_pts: Vec<[f64; 2]> = Vec::with_capacity(spec.points.len());
    let mut pt_var: Vec<(Option<usize>, Option<usize>)> = Vec::with_capacity(spec.points.len());
    let mut x_vec: Vec<f64> = Vec::new();

    for p in &spec.points {
        ensure!(
            pt_idx.insert(p.id.clone(), base_pts.len()).is_none(),
            "sketch '{}' duplicate point id '{}'",
            spec.id,
            p.id
        );
        let px = eval_e(&p.x, vars)?;
        let py = eval_e(&p.y, vars)?;
        base_pts.push([px, py]);
        if p.fixed {
            pt_var.push((None, None));
        } else {
            let ix = x_vec.len();
            x_vec.push(px);
            let iy = x_vec.len();
            x_vec.push(py);
            pt_var.push((Some(ix), Some(iy)));
        }
    }

    let mut circle_idx: BTreeMap<String, usize> = BTreeMap::new();
    let mut circle_centers: Vec<usize> = Vec::with_capacity(spec.circles.len());
    let mut base_radii: Vec<f64> = Vec::with_capacity(spec.circles.len());
    let mut rad_var: Vec<Option<usize>> = Vec::with_capacity(spec.circles.len());

    for c in &spec.circles {
        ensure!(
            circle_idx.insert(c.id.clone(), base_radii.len()).is_none(),
            "sketch '{}' duplicate circle id '{}'",
            spec.id,
            c.id
        );
        let &ci = pt_idx
            .get(&c.center)
            .with_context(|| format!("sketch '{}' circle '{}' unknown center '{}'", spec.id, c.id, c.center))?;
        let r = eval_e(&c.radius, vars)?;
        ensure!(r > 0.0, "sketch '{}' circle '{}' radius must be positive", spec.id, c.id);
        circle_centers.push(ci);
        base_radii.push(r);
        if c.fixed_radius {
            rad_var.push(None);
        } else {
            let ir = x_vec.len();
            x_vec.push(r);
            rad_var.push(Some(ir));
        }
    }

    let mut line_idx: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for l in &spec.lines {
        let &a = pt_idx
            .get(&l.a)
            .with_context(|| format!("sketch '{}' line '{}' unknown point '{}'", spec.id, l.id, l.a))?;
        let &b = pt_idx
            .get(&l.b)
            .with_context(|| format!("sketch '{}' line '{}' unknown point '{}'", spec.id, l.id, l.b))?;
        ensure!(a != b, "sketch '{}' line '{}' connects point to itself", spec.id, l.id);
        ensure!(
            line_idx.insert(l.id.clone(), (a, b)).is_none(),
            "sketch '{}' duplicate line id '{}'",
            spec.id,
            l.id
        );
    }

    let mut eqs: Vec<CompiledEq> = Vec::new();
    let mut arc_ids: BTreeSet<String> = BTreeSet::new();
    for arc in &spec.arcs {
        ensure!(
            arc_ids.insert(arc.id.clone()),
            "sketch '{}' duplicate arc id '{}'",
            spec.id,
            arc.id
        );
        let &c = pt_idx
            .get(&arc.center)
            .with_context(|| format!("sketch '{}' arc '{}' unknown center '{}'", spec.id, arc.id, arc.center))?;
        let &s = pt_idx
            .get(&arc.start)
            .with_context(|| format!("sketch '{}' arc '{}' unknown start '{}'", spec.id, arc.id, arc.start))?;
        let &e = pt_idx
            .get(&arc.end)
            .with_context(|| format!("sketch '{}' arc '{}' unknown end '{}'", spec.id, arc.id, arc.end))?;
        eqs.push(CompiledEq::ArcEqualRadius {
            center: c,
            start: s,
            end: e,
            label: format!("arc_radius:{}", arc.id),
        });
    }

    for (ci, cons) in spec.constraints.iter().enumerate() {
        match cons {
            SketchConstraintSpec::Fix { id, point, x, y } => {
                let &p = pt_idx.get(point).with_context(|| format!("unknown point '{point}'"))?;
                let lbl = id.clone().unwrap_or_else(|| format!("fix_{ci}:{point}"));
                eqs.push(CompiledEq::FixX { pt: p, target: eval_e(x, vars)?, label: format!("{lbl}.x") });
                eqs.push(CompiledEq::FixY { pt: p, target: eval_e(y, vars)?, label: format!("{lbl}.y") });
            }
            SketchConstraintSpec::Coincident { id, a, b } => {
                let &pa = pt_idx.get(a).with_context(|| format!("unknown point '{a}'"))?;
                let &pb = pt_idx.get(b).with_context(|| format!("unknown point '{b}'"))?;
                let lbl = id.clone().unwrap_or_else(|| format!("coincident_{ci}:{a}_{b}"));
                eqs.push(CompiledEq::CoincX { a: pa, b: pb, label: format!("{lbl}.x") });
                eqs.push(CompiledEq::CoincY { a: pa, b: pb, label: format!("{lbl}.y") });
            }
            SketchConstraintSpec::Horizontal { id, a, b } => {
                let &pa = pt_idx.get(a).with_context(|| format!("unknown point '{a}'"))?;
                let &pb = pt_idx.get(b).with_context(|| format!("unknown point '{b}'"))?;
                let lbl = id.clone().unwrap_or_else(|| format!("horizontal_{ci}:{a}_{b}"));
                eqs.push(CompiledEq::Horizontal { a: pa, b: pb, label: lbl });
            }
            SketchConstraintSpec::Vertical { id, a, b } => {
                let &pa = pt_idx.get(a).with_context(|| format!("unknown point '{a}'"))?;
                let &pb = pt_idx.get(b).with_context(|| format!("unknown point '{b}'"))?;
                let lbl = id.clone().unwrap_or_else(|| format!("vertical_{ci}:{a}_{b}"));
                eqs.push(CompiledEq::Vertical { a: pa, b: pb, label: lbl });
            }
            SketchConstraintSpec::Distance { id, a, b, value } => {
                let &pa = pt_idx.get(a).with_context(|| format!("unknown point '{a}'"))?;
                let &pb = pt_idx.get(b).with_context(|| format!("unknown point '{b}'"))?;
                let d = eval_e(value, vars)?;
                ensure!(d >= 0.0, "distance constraint value must be non-negative");
                let lbl = id.clone().unwrap_or_else(|| format!("distance_{ci}:{a}_{b}"));
                eqs.push(CompiledEq::Distance { a: pa, b: pb, target: d, label: lbl });
            }
            SketchConstraintSpec::Parallel { id, l1, l2 } => {
                let &(a1, b1) = line_idx.get(l1).with_context(|| format!("unknown line '{l1}'"))?;
                let &(a2, b2) = line_idx.get(l2).with_context(|| format!("unknown line '{l2}'"))?;
                let lbl = id.clone().unwrap_or_else(|| format!("parallel_{ci}:{l1}_{l2}"));
                eqs.push(CompiledEq::Parallel { a1, b1, a2, b2, label: lbl });
            }
            SketchConstraintSpec::Perpendicular { id, l1, l2 } => {
                let &(a1, b1) = line_idx.get(l1).with_context(|| format!("unknown line '{l1}'"))?;
                let &(a2, b2) = line_idx.get(l2).with_context(|| format!("unknown line '{l2}'"))?;
                let lbl = id.clone().unwrap_or_else(|| format!("perpendicular_{ci}:{l1}_{l2}"));
                eqs.push(CompiledEq::Perpendicular { a1, b1, a2, b2, label: lbl });
            }
            SketchConstraintSpec::EqualLength { id, l1, l2 } => {
                let &(a1, b1) = line_idx.get(l1).with_context(|| format!("unknown line '{l1}'"))?;
                let &(a2, b2) = line_idx.get(l2).with_context(|| format!("unknown line '{l2}'"))?;
                let lbl = id.clone().unwrap_or_else(|| format!("equal_length_{ci}:{l1}_{l2}"));
                eqs.push(CompiledEq::EqualLength { a1, b1, a2, b2, label: lbl });
            }
            SketchConstraintSpec::Angle { id, l1, l2, degrees } => {
                let &(a1, b1) = line_idx.get(l1).with_context(|| format!("unknown line '{l1}'"))?;
                let &(a2, b2) = line_idx.get(l2).with_context(|| format!("unknown line '{l2}'"))?;
                let deg = eval_e(degrees, vars)?;
                let lbl = id.clone().unwrap_or_else(|| format!("angle_{ci}:{l1}_{l2}"));
                eqs.push(CompiledEq::Angle { a1, b1, a2, b2, target_rad: deg.to_radians(), label: lbl });
            }
            SketchConstraintSpec::Radius { id, circle, value } => {
                let &c = circle_idx.get(circle).with_context(|| format!("unknown circle '{circle}'"))?;
                let r = eval_e(value, vars)?;
                ensure!(r > 0.0, "radius constraint value must be positive");
                let lbl = id.clone().unwrap_or_else(|| format!("radius_{ci}:{circle}"));
                eqs.push(CompiledEq::Radius { circle: c, target: r, label: lbl });
            }
            SketchConstraintSpec::Concentric { id, c1, c2 } => {
                let &i1 = circle_idx.get(c1).with_context(|| format!("unknown circle '{c1}'"))?;
                let &i2 = circle_idx.get(c2).with_context(|| format!("unknown circle '{c2}'"))?;
                let lbl = id.clone().unwrap_or_else(|| format!("concentric_{ci}:{c1}_{c2}"));
                eqs.push(CompiledEq::CoincX { a: circle_centers[i1], b: circle_centers[i2], label: format!("{lbl}.x") });
                eqs.push(CompiledEq::CoincY { a: circle_centers[i1], b: circle_centers[i2], label: format!("{lbl}.y") });
            }
            SketchConstraintSpec::TangentLineCircle { id, line, circle } => {
                let &(a, b) = line_idx.get(line).with_context(|| format!("unknown line '{line}'"))?;
                let &c = circle_idx.get(circle).with_context(|| format!("unknown circle '{circle}'"))?;
                let lbl = id.clone().unwrap_or_else(|| format!("tangent_{ci}:{line}_{circle}"));
                eqs.push(CompiledEq::TangentLineCircle { a, b, center: circle_centers[c], circle: c, label: lbl });
            }
            SketchConstraintSpec::PointOnCircle { id, point, circle } => {
                let &p = pt_idx.get(point).with_context(|| format!("unknown point '{point}'"))?;
                let &c = circle_idx.get(circle).with_context(|| format!("unknown circle '{circle}'"))?;
                let lbl = id.clone().unwrap_or_else(|| format!("point_on_circle_{ci}:{point}_{circle}"));
                eqs.push(CompiledEq::PointOnCircle { pt: p, center: circle_centers[c], circle: c, label: lbl });
            }
            SketchConstraintSpec::Symmetric { id, a, b, axis } => {
                let &pa = pt_idx.get(a).with_context(|| format!("unknown point '{a}'"))?;
                let &pb = pt_idx.get(b).with_context(|| format!("unknown point '{b}'"))?;
                let lbl = id.clone().unwrap_or_else(|| format!("symmetric_{ci}:{a}_{b}"));
                match axis.as_str() {
                    "y" | "Y" => {
                        eqs.push(CompiledEq::SymX { a: pa, b: pb, label: format!("{lbl}.x") });
                        eqs.push(CompiledEq::Horizontal { a: pa, b: pb, label: format!("{lbl}.y") });
                    }
                    "x" | "X" => {
                        eqs.push(CompiledEq::Vertical { a: pa, b: pb, label: format!("{lbl}.x") });
                        eqs.push(CompiledEq::SymY { a: pa, b: pb, label: format!("{lbl}.y") });
                    }
                    other => bail!("symmetric constraint axis must be 'x' or 'y', got '{other}'"),
                }
            }
        }
    }

    let state = EvalState {
        base_pts: &base_pts,
        pt_var: &pt_var,
        base_radii: &base_radii,
        rad_var: &rad_var,
    };

    // Levenberg-Marquardt nonlinear least-squares loop
    let n = x_vec.len();
    let m = eqs.len();
    let mut lambda = 1e-3f64;
    let mut iters = 0usize;
    let mut residuals = state.eval_residuals(&eqs, &x_vec);
    let mut cost: f64 = residuals.iter().map(|r| r * r).sum();

    if n > 0 && m > 0 {
        for iter in 0..LM_MAX_ITERS {
            let max_r = residuals.iter().map(|r| r.abs()).fold(0.0f64, f64::max);
            if max_r < LM_CONVERGE_INF {
                iters = iter;
                break;
            }
            iters = iter + 1;
            let jac = state.eval_jacobian(&eqs, &x_vec);

            // Build J^T J and -J^T r
            let mut jtj = vec![vec![0.0; n]; n];
            let mut rhs = vec![0.0; n];
            for row in 0..m {
                for c1 in 0..n {
                    let j1 = jac[row][c1];
                    rhs[c1] -= j1 * residuals[row];
                    for c2 in c1..n {
                        jtj[c1][c2] += j1 * jac[row][c2];
                    }
                }
            }
            for c1 in 0..n {
                for c2 in 0..c1 {
                    jtj[c1][c2] = jtj[c2][c1];
                }
            }

            let mut accepted = false;
            for _damp_try in 0..10 {
                let mut a_mat = jtj.clone();
                for c in 0..n {
                    a_mat[c][c] += lambda * jtj[c][c].max(1.0);
                }
                if let Some(dx) = solve_linear_system(a_mat, rhs.clone()) {
                    let mut x_try = x_vec.clone();
                    for c in 0..n {
                        x_try[c] += dx[c];
                    }
                    let r_try = state.eval_residuals(&eqs, &x_try);
                    let c_try: f64 = r_try.iter().map(|r| r * r).sum();
                    if c_try.is_finite() && c_try < cost {
                        x_vec = x_try;
                        residuals = r_try;
                        let delta_cost = cost - c_try;
                        cost = c_try;
                        lambda = (lambda / 3.0).max(1e-12);
                        accepted = true;
                        if delta_cost < 1e-24 && residuals.iter().map(|r| r.abs()).fold(0.0f64, f64::max) < LM_CONVERGE_INF {
                            break;
                        }
                        break;
                    }
                }
                lambda = (lambda * 5.0).min(1e12);
            }
            if !accepted && lambda >= 1e11 {
                break;
            }
        }
    }

    let final_jac = state.eval_jacobian(&eqs, &x_vec);
    let rank = numerical_jacobian_rank(&final_jac);
    let dof = n.saturating_sub(rank);
    let max_residual = residuals.iter().map(|r| r.abs()).fold(0.0f64, f64::max);

    let mut offending: Vec<ConstraintResidualInfo> = eqs
        .iter()
        .zip(residuals.iter())
        .filter(|(_, &r)| r.abs() >= LM_FAIL_INF)
        .map(|(eq, &r)| ConstraintResidualInfo {
            label: eq.label().to_string(),
            residual: r,
        })
        .collect();
    offending.sort_by(|a, b| b.residual.abs().total_cmp(&a.residual.abs()));

    let status = if max_residual >= LM_FAIL_INF {
        "over_constrained"
    } else if dof > 0 {
        "under_constrained"
    } else if m > rank {
        "redundant_constraints"
    } else {
        "fully_constrained"
    };

    let solved_points: Vec<SolvedSketchPoint> = spec
        .points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let xy = state.pt(i, &x_vec);
            SolvedSketchPoint {
                id: p.id.clone(),
                x: xy[0],
                y: xy[1],
                fixed: p.fixed,
            }
        })
        .collect();

    let solved_circles: Vec<SolvedSketchCircle> = spec
        .circles
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let ctr = state.pt(circle_centers[i], &x_vec);
            SolvedSketchCircle {
                id: c.id.clone(),
                center: c.center.clone(),
                cx: ctr[0],
                cy: ctr[1],
                radius: state.rad(i, &x_vec).abs(),
                role: c.role.clone(),
            }
        })
        .collect();

    let solved_lines: Vec<SolvedSketchLine> = spec
        .lines
        .iter()
        .map(|l| {
            let (ia, ib) = line_idx[&l.id];
            let pa = state.pt(ia, &x_vec);
            let pb = state.pt(ib, &x_vec);
            SolvedSketchLine {
                id: l.id.clone(),
                a: l.a.clone(),
                b: l.b.clone(),
                start: pa,
                end: pb,
                length: (pb[0] - pa[0]).hypot(pb[1] - pa[1]),
            }
        })
        .collect();

    let solved_arcs: Vec<SolvedSketchArc> = spec
        .arcs
        .iter()
        .map(|arc| {
            let ic = pt_idx[&arc.center];
            let is = pt_idx[&arc.start];
            let ie = pt_idx[&arc.end];
            let pc = state.pt(ic, &x_vec);
            let ps = state.pt(is, &x_vec);
            let pe = state.pt(ie, &x_vec);
            let r = (ps[0] - pc[0]).hypot(ps[1] - pc[1]);
            SolvedSketchArc {
                id: arc.id.clone(),
                center: arc.center.clone(),
                start: arc.start.clone(),
                end: arc.end.clone(),
                cx: pc[0],
                cy: pc[1],
                radius: r,
                start_pt: ps,
                end_pt: pe,
                ccw: arc.ccw,
            }
        })
        .collect();

    // Compile ordered profile (lines & circular arcs) into a closed CCW 2D contour
    let mut contour: Vec<[f64; 2]> = Vec::new();
    let line_by_id: BTreeMap<&str, &SolvedSketchLine> =
        solved_lines.iter().map(|l| (l.id.as_str(), l)).collect();
    let arc_by_id: BTreeMap<&str, &SolvedSketchArc> =
        solved_arcs.iter().map(|a| (a.id.as_str(), a)).collect();

    for seg_id in &spec.profile {
        if let Some(l) = line_by_id.get(seg_id.as_str()) {
            if contour.last().is_none_or(|p| (p[0] - l.start[0]).hypot(p[1] - l.start[1]) > 1e-6) {
                contour.push(l.start);
            }
        } else if let Some(a) = arc_by_id.get(seg_id.as_str()) {
            let a0 = (a.start_pt[1] - a.cy).atan2(a.start_pt[0] - a.cx);
            let a1 = (a.end_pt[1] - a.cy).atan2(a.end_pt[0] - a.cx);
            let mut sweep = a1 - a0;
            if a.ccw {
                while sweep <= 0.0 {
                    sweep += std::f64::consts::TAU;
                }
            } else {
                while sweep >= 0.0 {
                    sweep -= std::f64::consts::TAU;
                }
            }
            let segs = ((sweep.abs() / (std::f64::consts::PI / 16.0)).ceil() as usize).clamp(4, 64);
            for k in 0..segs {
                let ang = a0 + sweep * (k as f64 / segs as f64);
                let pt = [a.cx + a.radius * ang.cos(), a.cy + a.radius * ang.sin()];
                if contour.last().is_none_or(|p| (p[0] - pt[0]).hypot(p[1] - pt[1]) > 1e-6) {
                    contour.push(pt);
                }
            }
        } else {
            bail!("sketch '{}' profile references unknown line/arc '{seg_id}'", spec.id);
        }
    }

    // Ensure CCW winding for exterior contour
    let mut signed_area = polygon_signed_area(&contour);
    if signed_area < 0.0 {
        contour.reverse();
        signed_area = -signed_area;
    }

    // Exact analytic outer area (exact circular segment area corrections on arcs!)
    let mut outer_area = signed_area;
    if !spec.profile.is_empty() && !solved_arcs.is_empty() {
        // Compute exact area using line segments + circular sector/chord correction per arc
        let mut exact_a = 0.0f64;
        for seg_id in &spec.profile {
            if let Some(l) = line_by_id.get(seg_id.as_str()) {
                exact_a += 0.5 * (l.start[0] * l.end[1] - l.end[0] * l.start[1]);
            } else if let Some(a) = arc_by_id.get(seg_id.as_str()) {
                let a0 = (a.start_pt[1] - a.cy).atan2(a.start_pt[0] - a.cx);
                let a1 = (a.end_pt[1] - a.cy).atan2(a.end_pt[0] - a.cx);
                let mut sweep = a1 - a0;
                if a.ccw {
                    while sweep <= 0.0 {
                        sweep += std::f64::consts::TAU;
                    }
                } else {
                    while sweep >= 0.0 {
                        sweep -= std::f64::consts::TAU;
                    }
                }
                // Green's theorem: chord contribution + exact circular segment area
                exact_a += 0.5 * (a.start_pt[0] * a.end_pt[1] - a.end_pt[0] * a.start_pt[1]);
                exact_a += 0.5 * a.radius * a.radius * (sweep - sweep.sin());
            }
        }
        outer_area = exact_a.abs();
    }

fn seg_intersect_2d(a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2], eps: f64) -> bool {
    let cross = |o: [f64; 2], u: [f64; 2], v: [f64; 2]| {
        (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    };
    let eps2 = eps * eps;
    let o1 = cross(a0, a1, b0);
    let o2 = cross(a0, a1, b1);
    let o3 = cross(b0, b1, a0);
    let o4 = cross(b0, b1, a1);
    if (o1 > eps2 && o2 < -eps2 || o1 < -eps2 && o2 > eps2)
        && (o3 > eps2 && o4 < -eps2 || o3 < -eps2 && o4 > eps2)
    {
        return true;
    }
    let on_seg = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        r[0] >= p[0].min(q[0]) - eps
            && r[0] <= p[0].max(q[0]) + eps
            && r[1] >= p[1].min(q[1]) - eps
            && r[1] <= p[1].max(q[1]) + eps
    };
    (o1.abs() <= eps2 && on_seg(a0, a1, b0))
        || (o2.abs() <= eps2 && on_seg(a0, a1, b1))
        || (o3.abs() <= eps2 && on_seg(b0, b1, a0))
        || (o4.abs() <= eps2 && on_seg(b0, b1, a1))
}

fn point_in_polygon_2d(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let crosses_y = (a[1] > pt[1]) != (b[1] > pt[1]);
        if crosses_y {
            let x_int = a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if pt[0] < x_int {
                inside = !inside;
            }
        }
    }
    inside
}

fn point_to_segment_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 <= 1e-18 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    let qx = a[0] + t * dx;
    let qy = a[1] + t * dy;
    (p[0] - qx).hypot(p[1] - qy)
}

fn point_to_arc_dist(p: [f64; 2], arc: &SolvedSketchArc) -> f64 {
    let d_start = (p[0] - arc.start_pt[0]).hypot(p[1] - arc.start_pt[1]);
    let d_end = (p[0] - arc.end_pt[0]).hypot(p[1] - arc.end_pt[1]);
    let mut best = d_start.min(d_end);
    let vx = p[0] - arc.cx;
    let vy = p[1] - arc.cy;
    let d_center = vx.hypot(vy);
    if d_center > 1e-12 {
        let a0 = (arc.start_pt[1] - arc.cy).atan2(arc.start_pt[0] - arc.cx);
        let a1 = (arc.end_pt[1] - arc.cy).atan2(arc.end_pt[0] - arc.cx);
        let ap = vy.atan2(vx);
        let in_sweep = if arc.ccw {
            let mut sweep = a1 - a0;
            while sweep <= 0.0 {
                sweep += std::f64::consts::TAU;
            }
            let mut dp = ap - a0;
            while dp < 0.0 {
                dp += std::f64::consts::TAU;
            }
            dp <= sweep + 1e-9
        } else {
            let mut sweep = a0 - a1;
            while sweep <= 0.0 {
                sweep += std::f64::consts::TAU;
            }
            let mut dp = a0 - ap;
            while dp < 0.0 {
                dp += std::f64::consts::TAU;
            }
            dp <= sweep + 1e-9
        };
        if in_sweep {
            best = best.min((d_center - arc.radius).abs());
        }
    }
    best
}

fn validate_sketch_geometry(
    profile: &[String],
    contour: &[[f64; 2]],
    line_by_id: &BTreeMap<&str, &SolvedSketchLine>,
    arc_by_id: &BTreeMap<&str, &SolvedSketchArc>,
    circles: &[SolvedSketchCircle],
) -> Vec<ConstraintResidualInfo> {
    let mut issues = Vec::new();
    let eps = 1e-5;

    // 1. Check outer contour simplicity (reject self-intersecting bowtie / figure-8 outer profiles)
    if contour.len() >= 4 {
        let n = contour.len();
        'outer_check: for i in 0..n {
            let i_next = (i + 1) % n;
            for j in (i + 2)..n {
                let j_next = (j + 1) % n;
                if i == 0 && j_next == 0 {
                    continue;
                }
                if seg_intersect_2d(contour[i], contour[i_next], contour[j], contour[j_next], 1e-7) {
                    issues.push(ConstraintResidualInfo {
                        label: format!("outer_self_intersection:edge_{i}_edge_{j}"),
                        residual: 1.0,
                    });
                    break 'outer_check;
                }
            }
        }
    }

    let holes: Vec<&SolvedSketchCircle> = circles.iter().filter(|c| c.role == "hole").collect();

    // 2. Validate every hole stays strictly inside the outer contour without touching or crossing any boundary segment/arc
    for h in &holes {
        if !h.radius.is_finite() || h.radius <= 1e-6 {
            issues.push(ConstraintResidualInfo {
                label: format!("hole_nonpositive_radius:{}", h.id),
                residual: h.radius,
            });
            continue;
        }
        if !contour.is_empty() {
            if !point_in_polygon_2d([h.cx, h.cy], contour) {
                issues.push(ConstraintResidualInfo {
                    label: format!("hole_outside_outer:{}", h.id),
                    residual: h.radius,
                });
                continue;
            }
            for seg_id in profile {
                let dist = if let Some(l) = line_by_id.get(seg_id.as_str()) {
                    point_to_segment_dist([h.cx, h.cy], l.start, l.end)
                } else if let Some(a) = arc_by_id.get(seg_id.as_str()) {
                    point_to_arc_dist([h.cx, h.cy], a)
                } else {
                    continue;
                };
                if dist <= h.radius + eps {
                    issues.push(ConstraintResidualInfo {
                        label: format!("hole_crosses_outer:{}:{}", h.id, seg_id),
                        residual: (h.radius + eps) - dist,
                    });
                }
            }
        }
    }

    // 3. Validate pairwise hole separation (reject overlapping or touching holes)
    for i in 0..holes.len() {
        for j in (i + 1)..holes.len() {
            let a = holes[i];
            let b = holes[j];
            let center_dist = (a.cx - b.cx).hypot(a.cy - b.cy);
            let min_dist = a.radius + b.radius + eps;
            if center_dist <= min_dist {
                issues.push(ConstraintResidualInfo {
                    label: format!("hole_overlap:{}_{}", a.id, b.id),
                    residual: min_dist - center_dist,
                });
            }
        }
    }

    issues
}

    let hole_area: f64 = solved_circles
        .iter()
        .filter(|c| c.role == "hole")
        .map(|c| std::f64::consts::PI * c.radius * c.radius)
        .sum();
    let net_area = (outer_area - hole_area).max(0.0);

    let mut final_status = status.to_string();
    if final_status != "over_constrained" {
        let geom_issues = validate_sketch_geometry(
            &spec.profile,
            &contour,
            &line_by_id,
            &arc_by_id,
            &solved_circles,
        );
        if !geom_issues.is_empty() {
            offending.extend(geom_issues);
            final_status = "invalid_geometry".to_string();
        }
    }

    Ok(SolvedSketch {
        id: spec.id.clone(),
        plane: spec.plane.clone(),
        extrude_depth,
        status: final_status,
        free_variables: n,
        equations: m,
        jacobian_rank: rank,
        dof,
        iterations: iters,
        max_residual,
        points: solved_points,
        circles: solved_circles,
        lines: solved_lines,
        arcs: solved_arcs,
        profile: spec.profile.clone(),
        contour,
        outer_area,
        hole_area,
        net_area,
        offending_constraints: offending,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sketch_lm_solves_constrained_bracket_detects_underconstrained_dof_and_fails_overconstrained() {
        let mut vars = BTreeMap::new();
        vars.insert("plate_w".into(), 60.0);
        vars.insert("plate_h".into(), 40.0);
        vars.insert("bore_r".into(), 6.0);

        let base_spec = SketchSpec {
            id: "mount_plate".into(),
            plane: "xy".into(),
            extrude_depth: Some(ExprOrNum::Num(10.0)),
            points: vec![
                SketchPointSpec { id: "p0".into(), x: ExprOrNum::Num(0.0), y: ExprOrNum::Num(0.0), fixed: true },
                SketchPointSpec { id: "p1".into(), x: ExprOrNum::Num(55.0), y: ExprOrNum::Num(2.0), fixed: false },
                SketchPointSpec { id: "p2".into(), x: ExprOrNum::Num(58.0), y: ExprOrNum::Num(36.0), fixed: false },
                SketchPointSpec { id: "p3".into(), x: ExprOrNum::Num(3.0), y: ExprOrNum::Num(39.0), fixed: false },
                SketchPointSpec { id: "c_bore".into(), x: ExprOrNum::Num(30.0), y: ExprOrNum::Num(20.0), fixed: true },
            ],
            circles: vec![SketchCircleSpec {
                id: "bore".into(),
                center: "c_bore".into(),
                radius: ExprOrNum::Num(5.0),
                fixed_radius: false,
                role: "hole".into(),
            }],
            lines: vec![
                SketchLineSpec { id: "bot".into(), a: "p0".into(), b: "p1".into() },
                SketchLineSpec { id: "right".into(), a: "p1".into(), b: "p2".into() },
                SketchLineSpec { id: "top".into(), a: "p2".into(), b: "p3".into() },
                SketchLineSpec { id: "left".into(), a: "p3".into(), b: "p0".into() },
            ],
            arcs: vec![],
            profile: vec!["bot".into(), "right".into(), "top".into(), "left".into()],
            constraints: vec![
                SketchConstraintSpec::Horizontal { id: None, a: "p0".into(), b: "p1".into() },
                SketchConstraintSpec::Distance { id: None, a: "p0".into(), b: "p1".into(), value: ExprOrNum::Expr("plate_w".into()) },
                SketchConstraintSpec::Perpendicular { id: None, l1: "bot".into(), l2: "right".into() },
                SketchConstraintSpec::Distance { id: None, a: "p1".into(), b: "p2".into(), value: ExprOrNum::Expr("plate_h".into()) },
                SketchConstraintSpec::Parallel { id: None, l1: "top".into(), l2: "bot".into() },
                SketchConstraintSpec::Vertical { id: None, a: "p3".into(), b: "p0".into() },
                SketchConstraintSpec::Radius { id: None, circle: "bore".into(), value: ExprOrNum::Expr("bore_r".into()) },
            ],
        };

        // 1. Fully constrained (7 free vars: p1(x,y), p2(x,y), p3(x,y), bore.r; 7 independent equations -> DoF = 0!)
        let solved = solve_sketch(&base_spec, &vars).expect("sketch solve should succeed");
        assert_eq!(solved.status, "fully_constrained", "solved={solved:?}");
        assert_eq!(solved.dof, 0);
        assert!(solved.max_residual < 1e-10);
        assert!((solved.outer_area - 2400.0).abs() < 1e-6);
        assert!((solved.hole_area - std::f64::consts::PI * 36.0).abs() < 1e-6);
        assert!((solved.circles[0].radius - 6.0).abs() < 1e-9);

        // 2. Under-constrained: drop 1 distance constraint -> exact DoF == 1!
        let mut under = base_spec.clone();
        under.constraints.remove(3); // remove plate_h
        let solved_under = solve_sketch(&under, &vars).unwrap();
        assert_eq!(solved_under.status, "under_constrained");
        assert_eq!(solved_under.dof, 1);

        // 3. Over-constrained conflict: add conflicting distance p0..p1 = 75 while already = 60 -> fails closed!
        let mut over = base_spec.clone();
        over.constraints.push(SketchConstraintSpec::Distance {
            id: Some("conflict_w".into()),
            a: "p0".into(),
            b: "p1".into(),
            value: ExprOrNum::Num(75.0),
        });
        let solved_over = solve_sketch(&over, &vars).unwrap();
        assert_eq!(solved_over.status, "over_constrained");
        assert!(solved_over.max_residual > 1.0);
        assert!(!solved_over.offending_constraints.is_empty());

        // 4. Overlapping holes MUST fail closed as invalid_geometry!
        let mut overlap = base_spec.clone();
        overlap.points.push(SketchPointSpec {
            id: "c_bore2".into(),
            x: ExprOrNum::Num(38.0),
            y: ExprOrNum::Num(20.0),
            fixed: true,
        });
        overlap.circles.push(SketchCircleSpec {
            id: "bore2".into(),
            center: "c_bore2".into(),
            radius: ExprOrNum::Num(5.0),
            fixed_radius: true,
            role: "hole".into(),
        }); // center dist = 8.0 < r1(6.0) + r2(5.0) = 11.0!
        let solved_ov = solve_sketch(&overlap, &vars).unwrap();
        assert_eq!(solved_ov.status, "invalid_geometry");
        assert!(
            solved_ov.offending_constraints.iter().any(|o| o.label.starts_with("hole_overlap:")),
            "expected hole_overlap diagnostic, got {:?}",
            solved_ov.offending_constraints
        );

        // 5. Hole crossing outer edge MUST fail closed as invalid_geometry!
        let mut cross_outer = base_spec.clone();
        cross_outer.points[4].x = ExprOrNum::Num(57.0); // only 3mm from right wall x=60, while r=6mm!
        let solved_xo = solve_sketch(&cross_outer, &vars).unwrap();
        assert_eq!(solved_xo.status, "invalid_geometry");
        assert!(
            solved_xo.offending_constraints.iter().any(|o| o.label.starts_with("hole_crosses_outer:")),
            "expected hole_crosses_outer diagnostic, got {:?}",
            solved_xo.offending_constraints
        );

        // 6. Hole outside outer profile MUST fail closed as invalid_geometry!
        let mut outside = base_spec.clone();
        outside.points[4].x = ExprOrNum::Num(90.0);
        let solved_out = solve_sketch(&outside, &vars).unwrap();
        assert_eq!(solved_out.status, "invalid_geometry");
        assert!(
            solved_out.offending_constraints.iter().any(|o| o.label.starts_with("hole_outside_outer:")),
            "expected hole_outside_outer diagnostic, got {:?}",
            solved_out.offending_constraints
        );
    }
}
