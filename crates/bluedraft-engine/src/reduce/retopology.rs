//! View-independent progressive retriangulation using Garland–Heckbert / Hoppe
//! optimal QEM vertex placement, attribute & topology protection, priority-queue
//! ordering with lazy invalidation, and post-collapse MikkTSpace-style tangent regeneration.
//! Keep split render vertices per chart. Only a position can be shared between
//! incompatible charts, never a texture coordinate or a shading frame.
use super::{Face, Geometry, Prepared, V};
use anyhow::{ensure, Context, Result};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

#[derive(Clone, Copy, Debug, serde::Deserialize, serde::Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    pub triangles: usize,
    pub shading: f64,
    pub boundary: f64,
    pub max_plane_error: Option<f64>,
    pub refit: f64,
    pub crease: f64,
    pub finish: f64,
    pub projection: f64,
    pub relax: f64,
    /// When true (default), place collapsed vertices at the optimal QEM minimum `v*`
    /// with per-chart UV/normal interpolation instead of snapping strictly to an endpoint.
    pub optimal_placement: bool,
}

impl Settings {
    /// Defaults balance geometric silhouette fidelity and shading error.
    /// Distances are in primitive-local coordinates. Quality still needs an image check.
    pub fn new(triangles: usize) -> Self {
        Self {
            triangles,
            shading: 18.,
            boundary: 1.,
            max_plane_error: None,
            refit: 0.55,
            crease: 0.24,
            finish: 6.,
            projection: 0.4,
            relax: 1.,
            optimal_placement: true,
        }
    }

    pub fn validate(self) -> Result<()> {
        let s = self;
        ensure!(
            s.triangles > 0
                && (0.0..=1.).contains(&s.relax)
                && (0.0..=1e6).contains(&s.projection)
                && (0.0..=12.).contains(&s.finish)
                && (0.0..=1.).contains(&s.refit)
                && (0.0..=100.).contains(&s.crease)
                && (0.0..=1e6).contains(&s.shading)
                && (0.0..=1e6).contains(&s.boundary)
                && s.max_plane_error.is_none_or(|d| d.is_finite() && d >= 0.),
            "invalid retopology limits"
        );
        Ok(())
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self::new(0)
    }
}

/// Symmetric 4x4 Garland–Heckbert fundamental error quadric.
#[derive(Clone, Copy, Debug, Default)]
struct Quadric {
    a00: f64,
    a01: f64,
    a02: f64,
    a03: f64,
    a11: f64,
    a12: f64,
    a13: f64,
    a22: f64,
    a23: f64,
    a33: f64,
    weight_sum: f64,
}

impl Quadric {
    fn from_plane(n: V, p: V, weight: f64) -> Self {
        let d = -n.dot(p);
        let (a, b, c) = (n.x, n.y, n.z);
        Self {
            a00: a * a * weight,
            a01: a * b * weight,
            a02: a * c * weight,
            a03: a * d * weight,
            a11: b * b * weight,
            a12: b * c * weight,
            a13: b * d * weight,
            a22: c * c * weight,
            a23: c * d * weight,
            a33: d * d * weight,
            weight_sum: weight,
        }
    }

    fn add(&self, o: &Self) -> Self {
        Self {
            a00: self.a00 + o.a00,
            a01: self.a01 + o.a01,
            a02: self.a02 + o.a02,
            a03: self.a03 + o.a03,
            a11: self.a11 + o.a11,
            a12: self.a12 + o.a12,
            a13: self.a13 + o.a13,
            a22: self.a22 + o.a22,
            a23: self.a23 + o.a23,
            a33: self.a33 + o.a33,
            weight_sum: self.weight_sum + o.weight_sum,
        }
    }

    fn add_assign(&mut self, o: &Self) {
        *self = self.add(o);
    }

    #[inline]
    fn eval(&self, p: V) -> f64 {
        let (x, y, z) = (p.x, p.y, p.z);
        let v = self.a00 * x * x
            + 2.0 * self.a01 * x * y
            + 2.0 * self.a02 * x * z
            + 2.0 * self.a03 * x
            + self.a11 * y * y
            + 2.0 * self.a12 * y * z
            + 2.0 * self.a13 * y
            + self.a22 * z * z
            + 2.0 * self.a23 * z
            + self.a33;
        v.max(0.0)
    }

    /// Solve for the optimal vertex position near `anchor` using Tikhonov-regularized 3x3 normal
    /// equations centered at `anchor` (handles planar rank-1, crease/cylinder rank-2, and corner
    /// rank-3 quadrics smoothly without shooting vertices to infinity).
    fn optimal_position(&self, pu: V, pv: V) -> V {
        let mid = (pu + pv) * 0.5;
        let edge_len = (pv - pu).length();
        if edge_len < 1e-14 || self.weight_sum <= 1e-20 {
            return mid;
        }
        let mat = glam::DMat3::from_cols(
            V::new(self.a00, self.a01, self.a02),
            V::new(self.a01, self.a11, self.a12),
            V::new(self.a02, self.a12, self.a22),
        );
        let b = V::new(self.a03, self.a13, self.a23);
        let trace = (self.a00 + self.a11 + self.a22).max(1e-20);
        // Solve (A + reg*I) * delta = -(A * mid + b) so singular directions stay at midpoint.
        let reg = trace * 1e-4;
        let reg_mat = mat + glam::DMat3::IDENTITY * reg;
        let det = reg_mat.determinant();
        let mut best_p = mid;
        let mut best_e = self.eval(mid);

        // Check endpoints and exact 1D line minimum along the edge segment.
        let dir = pv - pu;
        let a_dir = mat * dir;
        let denom = dir.dot(a_dir);
        if denom > 1e-20 {
            let num = -dir.dot(mat * pu + b);
            let t = (num / denom).clamp(0.0, 1.0);
            let seg_p = pu + dir * t;
            let e = self.eval(seg_p);
            if e < best_e {
                best_e = e;
                best_p = seg_p;
            }
        }
        for cand in [pu, pv] {
            let e = self.eval(cand);
            if e < best_e - 1e-18 {
                best_e = e;
                best_p = cand;
            }
        }
        if det.abs() > 1e-30 * trace * trace * trace {
            let rhs = -(mat * mid + b);
            let delta = reg_mat.inverse() * rhs;
            if delta.is_finite() {
                // Keep 3D optimal placement tightly bounded near the edge segment so convex
                // curved rims/bevels never inflate outward while still reducing chord error.
                let mut cand = mid + delta.clamp_length_max(edge_len * 0.50);
                let dir_n = dir / edge_len;
                let along = (cand - pu).dot(dir_n).clamp(0.0, edge_len);
                let on_seg = pu + dir_n * along;
                let perp = cand - on_seg;
                let max_perp = edge_len * 0.20;
                if perp.length_squared() > max_perp * max_perp {
                    cand = on_seg + perp.clamp_length_max(max_perp);
                }
                let e = self.eval(cand);
                if e < best_e {
                    best_p = cand;
                }
            }
        }
        best_p
    }
}

#[derive(Default, Clone)]
pub(super) struct Fan {
    pub(super) regular: bool,
    pub(super) incident: Vec<usize>,
    pub(super) planes: Vec<usize>,
}

#[path = "fit.rs"]
mod fit;

pub(super) struct State {
    pub(super) material: Vec<f64>,
    pub(super) fan: Vec<Fan>,
    pub(super) source: Vec<(V, V, f64)>,
    pub(super) scale: f64,
    quadrics: Vec<Quadric>,
    bnd_quadrics: Vec<Quadric>,
    /// Per-source-face Nyquist UV-density protection factor (`1.0` for well-sampled surfaces where
    /// normal baking absorbs shading change, up to `2.0` for low-texel-density bevels/rims).
    uv_boost: Vec<f64>,
    version: Vec<u32>,
    alive: Vec<bool>,
    is_boundary_v: Vec<bool>,
}

#[derive(Clone)]
struct Move {
    cost: f64,
    region: usize,
    u: usize,
    v: usize,
    ver_u: u32,
    ver_v: u32,
    dst_pos: V,
    alpha: f64,
    edges: usize,
    pairs: [(usize, usize); 2],
    move_v: bool,
}

impl PartialEq for Move {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits()
            && self.region == other.region
            && self.u == other.u
            && self.v == other.v
    }
}
impl Eq for Move {}
impl PartialOrd for Move {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Move {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by cost, with deterministic tie-breaking on (region, u, v).
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.region.cmp(&self.region))
            .then_with(|| other.u.cmp(&self.u))
            .then_with(|| other.v.cmp(&self.v))
    }
}

pub(super) const VOID: Face = [usize::MAX; 3];

impl Move {
    fn dst(&self, k: usize) -> usize {
        let [a, b] = self.pairs;
        if a.0 == k && (b.0 != k || b.1 == a.1) {
            a.1
        } else if b.0 == k && a.0 != k {
            b.1
        } else {
            k
        }
    }
}

// Compare the lost wedges against the local replacement surface. The
// centroid of a disappearing bevel still needs a plausible normal and
// position on the new surface. A plane quadric alone misses this.
fn residual(g: &Geometry, m: &Move, from: &Fan, to: &Fan, scale: f64) -> f64 {
    let mut sum = 0.;
    for &i in &from.incident {
        let t = g.faces[i];
        if !t.iter().any(|&k| g.point[k] == m.v) {
            continue;
        }
        let [a, b, c] = t.map(|k| g.pos[k]);
        let axis = (b - a).cross(c - a);
        let p = (a + b + c) / 3.;
        let normal = |f: Face| {
            if g.normals.is_empty() {
                V::ZERO
            } else {
                let [a, b, c] = f.map(|k| g.normals[k]);
                (a + b + c).normalize_or_zero()
            }
        };
        let orig = normal(t);
        let mut best = f64::INFINITY;
        let mut field = 0.;
        for &id in from.incident.iter().chain(&to.incident) {
            let f = g.faces[id];
            if f == VOID {
                continue;
            }
            if f.iter().any(|&k| g.point[k] == m.u) && f.iter().any(|&k| g.point[k] == m.v) {
                continue;
            }
            let [a, b, c] = f.map(|k| {
                let pt = g.point[k];
                if pt == m.u || (m.move_v && pt == m.v) {
                    m.dst_pos
                } else {
                    g.pos[k]
                }
            });
            let n = (b - a).cross(c - a);
            if n.dot(axis) <= 0. {
                continue;
            }
            let q = crate::mesh::closest_point_on_triangle(p, a, b, c);
            let d = q.distance_squared(p);
            if d >= best {
                continue;
            }
            best = d;
            if !g.normals.is_empty() {
                let div = n.length_squared();
                let x = (q - a).cross(c - a).dot(n) / div;
                let y = (b - a).cross(q - a).dot(n) / div;
                let [na, nb, nc] = f.map(|k| g.normals[m.dst(k)]);
                field = (na * (1. - x - y) + nb * x + nc * y)
                    .normalize_or_zero()
                    .distance_squared(orig);
            }
        }
        sum += axis.length() * (field + best.min(scale * scale * 4.) / (scale * scale));
    }
    sum
}

// The oriented edges opposite a manifold vertex form exactly one
// closed loop or one open chain, even where UVs split render vertices.
// Pin folds, duplicate edges, and coincident but disconnected sheets.
fn regular(ids: &[usize], g: &Geometry, u: usize) -> (bool, bool) {
    if ids.is_empty() || ids.len() > 96 {
        return (false, false);
    }
    let mut links = Vec::with_capacity(ids.len());
    for &id in ids {
        let f = g.faces[id];
        if f == VOID {
            return (false, false);
        }
        let t = f.map(|i| g.point[i]);
        let Some(j) = t.iter().position(|&p| p == u) else {
            return (false, false);
        };
        let a = t[(j + 1) % 3];
        let b = t[(j + 2) % 3];
        if a == b
            || a == u
            || b == u
            || links
                .iter()
                .any(|&(x, y)| x == a || y == b || (x == b && y == a))
        {
            return (false, false);
        }
        links.push((a, b));
    }
    let (mut left, mut right) = links.pop().unwrap();
    while !links.is_empty() {
        if left == right {
            return (false, false);
        }
        let Some(i) = links.iter().position(|&(a, b)| a == right || b == left) else {
            return (false, false);
        };
        let (a, b) = links.swap_remove(i);
        if a == right {
            right = b
        } else {
            left = a
        }
    }
    (true, left != right)
}

impl State {
    fn new(g: &Geometry, scale: f64, boundary_weight: f64) -> Self {
        let n_verts = g.pos.len();
        let mut fan = vec![Fan::default(); n_verts];
        let mut quadrics = vec![Quadric::default(); n_verts];
        let mut bnd_quadrics = vec![Quadric::default(); n_verts];
        let mut edge_faces: HashMap<(usize, usize), Vec<(usize, V, V, V)>> = HashMap::new();
        let mut source = Vec::with_capacity(g.faces.len());
        let mut raw_uv_density = Vec::with_capacity(g.faces.len());

        for (i, t) in g.faces.iter().enumerate() {
            let [a, b, c] = t.map(|k| g.pos[k]);
            let cross = (b - a).cross(c - a);
            let area2 = cross.length();
            let n = cross.normalize_or_zero();
            source.push((n, a, area2));
            if !g.uv.is_empty() && area2 > 1e-16 {
                let [ua, ub, uc] = t.map(|k| g.uv[k]);
                let uv_area2 = (ub - ua).perp_dot(uc - ua).abs();
                raw_uv_density.push((uv_area2 / area2).sqrt());
            } else {
                raw_uv_density.push(0.0);
            }
            let q = Quadric::from_plane(n, a, area2.max(1e-16));
            let pts = t.map(|k| g.point[k]);
            for &pt in &pts {
                fan[pt].planes.push(i);
                fan[pt].incident.push(i);
                quadrics[pt].add_assign(&q);
            }
            for e in 0..3 {
                let (u, v) = (pts[e], pts[(e + 1) % 3]);
                let key = (u.min(v), u.max(v));
                edge_faces.entry(key).or_default().push((
                    i,
                    n,
                    g.pos[t[e]],
                    g.pos[t[(e + 1) % 3]],
                ));
            }
        }

        // Nyquist UV-density factor: surfaces with sparse UV texel coverage cannot rely on
        // normal-map baking to reconstruct fine curvature, so protect their geometry more.
        let mut pos_dens: Vec<f64> = raw_uv_density
            .iter()
            .copied()
            .filter(|&d| d > 1e-9 && d.is_finite())
            .collect();
        let med_dens = if !pos_dens.is_empty() {
            let mid = pos_dens.len() / 2;
            pos_dens.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
            pos_dens[mid]
        } else {
            0.0
        };
        let uv_boost: Vec<f64> = if med_dens > 1e-9 {
            raw_uv_density
                .iter()
                .map(|&d| {
                    if d <= 1e-9 {
                        1.0
                    } else {
                        (med_dens / d).clamp(0.75, 4.0).sqrt()
                    }
                })
                .collect()
        } else {
            vec![1.0; g.faces.len()]
        };

        // Keep perpendicular boundary & UV-seam constraint planes in `bnd_quadrics` (used for
        // optimal placement only, never inflating flat-panel collapse costs!).
        let mut is_boundary_v = vec![false; n_verts];
        let b_scale = boundary_weight.max(0.1) * 8.0;
        for ((u, v), list) in &edge_faces {
            if list.len() == 1 {
                is_boundary_v[*u] = true;
                is_boundary_v[*v] = true;
                let (_, fnrm, p0, p1) = list[0];
                let e = p1 - p0;
                let elen = e.length();
                if elen > 1e-12 {
                    let bn = e.cross(fnrm).normalize_or_zero();
                    if bn.length_squared() > 0.5 {
                        let bq = Quadric::from_plane(bn, p0, elen * elen * b_scale);
                        bnd_quadrics[*u].add_assign(&bq);
                        bnd_quadrics[*v].add_assign(&bq);
                    }
                }
            } else if list.len() == 2 && !g.uv.is_empty() {
                let (f0, n0, p0, p1) = list[0];
                let (f1, n1, _, _) = list[1];
                let t0 = g.faces[f0];
                let t1 = g.faces[f1];
                let uv_seam = t0.iter().any(|&k0| {
                    let pt = g.point[k0];
                    (pt == *u || pt == *v)
                        && t1
                            .iter()
                            .any(|&k1| g.point[k1] == pt && (g.uv[k0] - g.uv[k1]).length_squared() > 1e-10)
                });
                if uv_seam {
                    let e = p1 - p0;
                    let elen = e.length();
                    let avg_n = (n0 + n1).normalize_or_zero();
                    if elen > 1e-12 && avg_n.length_squared() > 0.5 {
                        let sn = e.cross(avg_n).normalize_or_zero();
                        if sn.length_squared() > 0.5 {
                            let sq = Quadric::from_plane(sn, p0, elen * elen * 1.5);
                            bnd_quadrics[*u].add_assign(&sq);
                            bnd_quadrics[*v].add_assign(&sq);
                        }
                    }
                }
            }
        }

        let mut alive = vec![false; n_verts];
        for (u, f) in fan.iter_mut().enumerate() {
            if !f.incident.is_empty() {
                alive[u] = true;
                let (reg, bnd) = regular(&f.incident, g, u);
                f.regular = reg;
                is_boundary_v[u] |= bnd;
            }
        }

        Self {
            fan,
            source,
            scale,
            material: vec![],
            quadrics,
            bnd_quadrics,
            uv_boost,
            version: vec![0; n_verts],
            alive,
            is_boundary_v,
        }
    }

    fn refresh_vertex(&mut self, g: &Geometry, u: usize) {
        self.fan[u].incident.retain(|&id| g.faces[id] != VOID);
        if self.fan[u].incident.is_empty() {
            self.alive[u] = false;
            self.fan[u].regular = false;
            self.is_boundary_v[u] = false;
            return;
        }
        let (reg, bnd) = regular(&self.fan[u].incident, g, u);
        self.fan[u].regular = reg;
        self.is_boundary_v[u] = bnd;
    }

    fn gather(&mut self, g: &Geometry) {
        for star in &mut self.fan {
            star.incident.clear();
        }
        for (i, t) in g.faces.iter().enumerate() {
            if *t != VOID {
                for &k in t {
                    self.fan[g.point[k]].incident.push(i)
                }
            }
        }
        for (u, f) in self.fan.iter_mut().enumerate() {
            let (reg, bnd) = regular(&f.incident, g, u);
            f.regular = reg;
            self.is_boundary_v[u] = bnd;
            self.alive[u] = !f.incident.is_empty();
        }
    }

    // Gentle final QEM-bounded relaxation pass for vertices that absorbed multiple collapses.
    fn relax(&mut self, g: &mut Geometry, s: Settings) {
        if s.relax == 0. {
            return;
        }
        self.gather(g);
        for (k, f) in self.fan.iter().enumerate() {
            if !f.regular
                || self.is_boundary_v[k]
                || f.planes.len() <= f.incident.len()
                || f.incident.is_empty()
            {
                continue;
            }
            let p = g.pos[k];
            let mut mat = glam::DMat3::ZERO;
            let mut rhs = V::ZERO;
            let mut sum = 0.;
            for &id in &f.planes {
                let (n, o, w) = self.source[id];
                mat += glam::DMat3::from_cols(n * n.x, n * n.y, n * n.z) * w;
                rhs += n * (w * n.dot(o - p));
                sum += w;
            }
            if sum <= 0. {
                continue;
            }
            let offset = (mat + glam::DMat3::IDENTITY * (0.003 * sum)).inverse() * rhs;
            if !offset.is_finite() || offset.length() < self.scale * 1e-4 {
                continue;
            }
            let next = (p + s.relax * offset.clamp_length_max(self.scale * 0.45))
                .as_vec3()
                .as_dvec3();
            if s.max_plane_error.is_some_and(|d| {
                f.planes.iter().any(|&i| {
                    let (n, o, _) = self.source[i];
                    n.dot(next - o).abs() > d
                })
            }) {
                continue;
            }
            if f.incident.iter().any(|&id| {
                let t = g.faces[id];
                let j = t.iter().position(|&i| g.point[i] == k).unwrap();
                let a = g.pos[t[(j + 1) % 3]];
                let b = g.pos[t[(j + 2) % 3]];
                let old = (a - p).cross(b - p);
                let new = (a - next).cross(b - next);
                old.dot(new) < 0.7 * old.length() * new.length()
                    || new.length() < 0.25 * old.length()
                    || self.source[id].0.dot(new) < 0.25 * new.length()
            }) {
                continue;
            }
            g.pos[k] = next;
            for &id in &f.incident {
                for i in g.faces[id] {
                    if g.point[i] == k {
                        g.pos[i] = next;
                    }
                }
            }
        }
    }

    fn evaluate(
        &self,
        g: &Geometry,
        u: usize,
        v: usize,
        region: usize,
        s: Settings,
    ) -> Option<Move> {
        if !self.alive[u] || !self.alive[v] {
            return None;
        }
        let from = &self.fan[u];
        let to = &self.fan[v];
        if !from.regular || !to.regular {
            return None;
        }
        if !(2..=64).contains(&from.incident.len()) || to.incident.len() > 64 {
            return None;
        }

        let pu = g.pos[u];
        let pv = g.pos[v];
        let edge_vec = pv - pu;
        let edge = edge_vec.length();
        if edge < 1e-14 {
            return None;
        }

        let mut decision = Move {
            cost: 0.,
            region,
            u,
            v,
            ver_u: self.version[u],
            ver_v: self.version[v],
            dst_pos: pv,
            alpha: 1.0,
            edges: 0,
            pairs: [(usize::MAX, usize::MAX); 2],
            move_v: false,
        };

        let mut neighbours = Vec::with_capacity(from.incident.len() + 1);
        let mut opposite = [usize::MAX; 2];
        let mut balance = 0;
        for &i in &from.incident {
            let t = g.faces[i];
            let ids = t.map(|k| g.point[k]);
            let j = ids.iter().position(|&x| x == u)?;
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            if ids[a] == u || ids[b] == u || ids[a] == ids[b] {
                return None;
            }
            for x in [a, b] {
                if !neighbours.contains(&ids[x]) {
                    neighbours.push(ids[x]);
                }
            }
            if ids[a] == v || ids[b] == v {
                let n = decision.edges;
                if n == 2 {
                    return None;
                }
                let (k, l) = if ids[a] == v {
                    balance += 1;
                    (a, b)
                } else {
                    balance -= 1;
                    (b, a)
                };
                decision.pairs[n] = (t[j], t[k]);
                opposite[n] = ids[l];
                decision.edges += 1;
            }
        }

        // Strict link condition: keep open loops intact and never pinch or perforate sheets.
        if decision.edges == 0 || opposite[0] == opposite[1] {
            return None;
        }
        let u_boundary = neighbours.len() == from.incident.len() + 1;
        if decision.edges == 2 {
            if u_boundary || balance != 0 || neighbours.len() != from.incident.len() {
                return None;
            }
        } else if !u_boundary || from.incident.len() < 2 {
            return None;
        }
        for &i in &to.incident {
            let points = g.faces[i].map(|x| g.point[x]);
            if points.contains(&u) {
                continue;
            }
            if points
                .iter()
                .any(|k| *k != v && neighbours.contains(k) && !opposite.contains(k))
                || opposite.iter().all(|k| points.contains(k))
            {
                return None;
            }
        }

        // Determine candidate optimal placement position `dst_pos`.
        let v_boundary = self.is_boundary_v[v];
        let q_comb_pos = self.quadrics[u]
            .add(&self.quadrics[v])
            .add(&self.bnd_quadrics[u])
            .add(&self.bnd_quadrics[v]);
        // Only move `v` when optimal placement is enabled and neither endpoint is locked by a
        // mismatched boundary/chart-seam/material-finish boundary.
        let v_has_multi_charts = {
            let mut first_k: Option<usize> = None;
            let mut multi = false;
            for &id in &to.incident {
                for &k in &g.faces[id] {
                    if g.point[k] == v {
                        if let Some(fk) = first_k {
                            if k != fk {
                                multi = true;
                                break;
                            }
                        } else {
                            first_k = Some(k);
                        }
                    }
                }
                if multi {
                    break;
                }
            }
            multi
        };
        let u_has_multi_charts = decision.edges == 2 && decision.pairs[0].0 != decision.pairs[1].0;
        let finish_uniform = if self.material.is_empty() {
            true
        } else {
            let mut fmin = f64::INFINITY;
            let mut fmax = f64::NEG_INFINITY;
            for &i in from.incident.iter().chain(&to.incident) {
                let m = self.material[i];
                fmin = fmin.min(m);
                fmax = fmax.max(m);
            }
            (fmax - fmin) <= 0.12
        };
        let can_place_optimal = s.optimal_placement
            && !v_boundary
            && !u_boundary
            && !v_has_multi_charts
            && !u_has_multi_charts
            && finish_uniform;

        // Evaluate baseline endpoint error at `pv` first so optimal placement is accepted ONLY
        // when it genuinely lowers both worst-case plane deviation and squared plane error.
        let mut err_pv = 0f64;
        let mut q_pv = 0.0f64;
        for &id in &from.planes {
            let (n, p, a) = self.source[id];
            let d = n.dot(pv - p).abs();
            err_pv = err_pv.max(d);
            q_pv += a * d * d;
        }
        let mut dst = pv;
        let mut err = err_pv;
        let mut q_planes = q_pv;
        let mut move_v = false;

        if can_place_optimal && err_pv > self.scale * 1e-4 {
            let cand = q_comb_pos.optimal_position(pu, pv);
            if cand.distance_squared(pv) > 1e-22 {
                let mut err_c = 0f64;
                let mut q_c = 0.0f64;
                for &id in from.planes.iter().chain(&to.planes) {
                    let (n, p, a) = self.source[id];
                    let d = n.dot(cand - p).abs();
                    err_c = err_c.max(d);
                    q_c += a * d * d;
                }
                if err_c <= err_pv * 0.99 && q_c < q_pv * 0.98 {
                    dst = cand;
                    err = err_c;
                    q_planes = q_c;
                    move_v = true;
                }
            }
        }
        if s.max_plane_error.is_some_and(|e| err > e) {
            return None;
        }

        let mut rim = 0.;
        if u_boundary {
            let other = *neighbours.iter().find(|&&k| {
                k != v
                    && from
                        .incident
                        .iter()
                        .filter(|&&id| g.faces[id].iter().any(|&j| g.point[j] == k))
                        .count()
                        == 1
            })?;
            let ab = g.pos[other] - dst;
            let t = (pu - dst).dot(ab) / ab.length_squared().max(1e-30);
            if !(0.0..=1.).contains(&t) {
                return None;
            }
            rim = (pu - dst - t * ab).length();
            if s.max_plane_error.is_some_and(|e| rim > e) {
                return None;
            }
        }

        let alpha = if move_v {
            ((dst - pu).dot(edge_vec) / edge_vec.length_squared()).clamp(0.0, 1.0)
        } else {
            1.0
        };
        decision.dst_pos = dst;
        decision.alpha = alpha;
        decision.move_v = move_v;

        // Compute candidate interpolated UV & normal for `v` when `move_v` is active (single chart).
        let (interp_uv_v, interp_n_v) = if move_v && decision.edges >= 1 {
            let (u_r, v_r) = decision.pairs[0];
            let uv_v = if !g.uv.is_empty() {
                Some(g.uv[u_r] * (1.0 - alpha) + g.uv[v_r] * alpha)
            } else {
                None
            };
            let n_v = if !g.normals.is_empty() {
                Some((g.normals[u_r] * (1.0 - alpha) + g.normals[v_r] * alpha).normalize_or_zero())
            } else {
                None
            };
            (uv_v, n_v)
        } else {
            (None, None)
        };

        // Validate all surviving faces around `u` (and around `v` when `move_v` is true).
        let mut ridge = 0.;
        let mut shading = 0.;
        let mut wedge = 0.;
        let mut geom = 0.;
        let shift_u = dst - pu;

        let check_faces_u = |shading: &mut f64, geom: &mut f64, ridge: &mut f64| -> Option<()> {
            for &i in &from.incident {
                let t = g.faces[i];
                let j = t.iter().position(|&k| g.point[k] == u)?;
                let a = t[j];
                let b = t[(j + 1) % 3];
                let c = t[(j + 2) % 3];
                if g.point[b] == v || g.point[c] == v {
                    let k = if g.point[b] == v { b } else { c };
                    if !g.normals.is_empty() {
                        *ridge += self.source[i].2.min(self.scale * edge)
                            * g.normals[a].distance_squared(g.normals[k]);
                    }
                    continue;
                }
                let next = decision.dst(a);
                let x = g.pos[b] - dst;
                let y = g.pos[c] - dst;
                let n = x.cross(y);
                let area = n.length();
                let old = (g.pos[b] - pu).cross(g.pos[c] - pu);
                if area < 1e-18
                    || area < 0.004 * old.length()
                    || n.dot(old) < 0.25 * area * old.length()
                    || self.source[i].0.dot(n) < 0.2 * area
                {
                    return None;
                }
                let t1 = (-shift_u).cross(y).dot(n) / (area * area);
                let t2 = x.cross(-shift_u).dot(n) / (area * area);
                let overlap =
                    1. / (1. + (-t1).max(0.) + (-t2).max(0.) + (t1 + t2 - 1.).max(0.));
                let mut change = 0.;
                if !g.normals.is_empty() {
                    let n_next = interp_n_v.unwrap_or(g.normals[next]);
                    let interp = n_next * (1. - t1 - t2) + g.normals[b] * t1 + g.normals[c] * t2;
                    change += (interp - g.normals[a]).length() * overlap;
                    if !g.tangents.is_empty() {
                        let tn = |k: usize| V::from_slice(&g.tangents[k][..3]);
                        let t_v = tn(next) * (1. - t1 - t2) + tn(b) * t1 + tn(c) * t2;
                        change += s.crease * 0.05 * (tn(a) - t_v).length() * overlap;
                    }
                }
                if !g.uv.is_empty() {
                    let uv_next = interp_uv_v.unwrap_or(g.uv[next]);
                    let p = g.uv[b];
                    let r = g.uv[c];
                    let orig = (p - g.uv[a]).perp_dot(r - g.uv[a]);
                    let updated = (p - uv_next).perp_dot(r - uv_next);
                    if orig.abs() > 1e-16 && orig * updated <= 0. {
                        return None;
                    }
                    let diff = (uv_next * (1. - t1 - t2) + p * t1 + r * t2 - g.uv[a]).length()
                        * overlap;
                    let density = (orig.abs() / old.length().max(1e-20)).sqrt();
                    change += 0.12 * (diff / density.max(1e-8) / self.scale).min(3.);
                }
                *shading += change * change * area;
                *geom += area * (1. - n.dot(old) / (area * old.length()).max(1e-30)).max(0.);
            }
            Some(())
        };

        check_faces_u(&mut shading, &mut geom, &mut ridge)?;

        if move_v {
            let shift_v = dst - pv;
            let mut ok_v = true;
            for &i in &to.incident {
                let t = g.faces[i];
                if t.iter().any(|&k| g.point[k] == u) {
                    continue;
                }
                let Some(j) = t.iter().position(|&k| g.point[k] == v) else {
                    ok_v = false;
                    break;
                };
                let a = t[j];
                let b = t[(j + 1) % 3];
                let c = t[(j + 2) % 3];
                let x = g.pos[b] - dst;
                let y = g.pos[c] - dst;
                let n = x.cross(y);
                let area = n.length();
                let old = (g.pos[b] - pv).cross(g.pos[c] - pv);
                if area < 1e-18
                    || area < 0.004 * old.length()
                    || n.dot(old) < 0.25 * area * old.length()
                    || self.source[i].0.dot(n) < 0.2 * area
                {
                    ok_v = false;
                    break;
                }
                if !g.uv.is_empty() {
                    let uv_next = interp_uv_v.unwrap_or(g.uv[a]);
                    let p = g.uv[b];
                    let r = g.uv[c];
                    let orig = (p - g.uv[a]).perp_dot(r - g.uv[a]);
                    let updated = (p - uv_next).perp_dot(r - uv_next);
                    if orig.abs() > 1e-16 && orig * updated <= 0. {
                        ok_v = false;
                        break;
                    }
                    let t1 = (-shift_v).cross(y).dot(n) / (area * area);
                    let t2 = x.cross(-shift_v).dot(n) / (area * area);
                    let overlap =
                        1. / (1. + (-t1).max(0.) + (-t2).max(0.) + (t1 + t2 - 1.).max(0.));
                    let diff = (uv_next * (1. - t1 - t2) + p * t1 + r * t2 - g.uv[a]).length()
                        * overlap;
                    let density = (orig.abs() / old.length().max(1e-20)).sqrt();
                    let change = 0.12 * (diff / density.max(1e-8) / self.scale).min(3.);
                    shading += change * change * area;
                }
                geom += area * (1. - n.dot(old) / (area * old.length()).max(1e-30)).max(0.);
            }
            if !ok_v {
                // Retry at exact endpoint `pv` so we never lose valid collapses when optimal `v*` flips a neighbor!
                if can_place_optimal {
                    let mut s_ep = s;
                    s_ep.optimal_placement = false;
                    return self.evaluate(g, u, v, region, s_ep);
                }
                return None;
            }
        }

        for (a, b) in decision.pairs.into_iter().take(decision.edges) {
            if !g.normals.is_empty() {
                wedge += g.normals[a].distance_squared(g.normals[b]);
            }
        }

        let scale = self.scale;
        let uv_factor = from
            .incident
            .iter()
            .chain(if move_v { to.incident.as_slice() } else { &[] })
            .map(|&i| self.uv_boost[i])
            .fold(1.0f64, f64::max);

        // Separate purely geometric curvature + specular shading cost from the tiny flat-panel
        // edge-length tie-breaker so flat coplanar surfaces (even glossy ones!) collapse first,
        // while curved glossy & low-texel-density surfaces get full specular/Nyquist protection.
        let flat_tie = scale * scale * edge * edge * 0.00001 / (decision.edges as f64);
        let mut curve_cost = (q_planes
            + scale
                * scale
                * (err * err * 0.25
                    + geom * 0.04 * uv_factor
                    + s.shading * (shading + s.crease * ridge) * uv_factor
                    + s.boundary * rim * rim * 24.0
                    + edge * edge * wedge * 0.002 * uv_factor))
            / (decision.edges as f64);
        if s.projection > 0. {
            curve_cost += s.projection
                * scale
                * scale
                * residual(g, &decision, from, to, scale)
                * uv_factor
                / (decision.edges as f64);
        }
        if !self.material.is_empty() && s.finish > 0. {
            let sensitivity = from
                .incident
                .iter()
                .chain(if move_v { to.incident.as_slice() } else { &[] })
                .map(|&i| self.material[i])
                .fold(0f64, f64::max);
            curve_cost *= (s.finish * sensitivity).exp();
        }
        decision.cost = flat_tie + curve_cost;
        if !decision.cost.is_finite() {
            return None;
        }
        Some(decision)
    }

    fn commit(&mut self, g: &mut Geometry, m: &Move) {
        let (u, v) = (m.u, m.v);
        let alpha = m.alpha;
        if m.move_v && m.edges >= 1 {
            let (u_r, v_r) = m.pairs[0];
            if !g.uv.is_empty() {
                let new_uv = g.uv[u_r] * (1.0 - alpha) + g.uv[v_r] * alpha;
                g.uv[v_r] = new_uv;
            }
            if !g.normals.is_empty() {
                let new_n = (g.normals[u_r] * (1.0 - alpha) + g.normals[v_r] * alpha)
                    .normalize_or_zero();
                if new_n.length_squared() > 0.5 {
                    g.normals[v_r] = new_n;
                }
            }
        }

        let u_inc = std::mem::take(&mut self.fan[u].incident);
        for &i in &u_inc {
            let t = g.faces[i];
            if t == VOID {
                continue;
            }
            if t.iter().any(|&k| g.point[k] == v) {
                g.faces[i] = VOID;
                continue;
            }
            g.faces[i] = t.map(|k| if g.point[k] == u { m.dst(k) } else { k });
        }

        // Update vertex positions and welded point IDs after retessellation.
        for &i in &u_inc {
            if g.faces[i] != VOID {
                for k in g.faces[i] {
                    if g.point[k] == u {
                        g.pos[k] = m.dst_pos;
                        g.point[k] = v;
                    }
                }
                if !self.fan[v].incident.contains(&i) {
                    self.fan[v].incident.push(i);
                }
            }
        }
        if m.move_v {
            g.pos[v] = m.dst_pos;
            for &i in &self.fan[v].incident {
                if g.faces[i] != VOID {
                    for k in g.faces[i] {
                        if g.point[k] == v {
                            g.pos[k] = m.dst_pos;
                        }
                    }
                }
            }
        }

        let planes = std::mem::take(&mut self.fan[u].planes);
        self.fan[v].planes.extend(planes);
        let q_u = self.quadrics[u];
        self.quadrics[v].add_assign(&q_u);
        let bq_u = self.bnd_quadrics[u];
        self.bnd_quadrics[v].add_assign(&bq_u);
        self.fan[u].incident.clear();
        self.fan[u].regular = false;
        self.alive[u] = false;
        self.version[u] = self.version[u].wrapping_add(1);
        self.version[v] = self.version[v].wrapping_add(1);
    }

    fn push_vertex_edges(
        &self,
        g: &Geometry,
        u: usize,
        region: usize,
        s: Settings,
        heap: &mut BinaryHeap<Move>,
    ) {
        if !self.alive[u] || !self.fan[u].regular {
            return;
        }
        let fan = &self.fan[u];
        if !(2..=64).contains(&fan.incident.len()) {
            return;
        }
        let mut seen = Vec::with_capacity(fan.incident.len() + 2);
        for &id in &fan.incident {
            let f = g.faces[id];
            if f == VOID {
                continue;
            }
            let t = f.map(|k| g.point[k]);
            let Some(j) = t.iter().position(|&x| x == u) else {
                continue;
            };
            for v in [t[(j + 1) % 3], t[(j + 2) % 3]] {
                if v == u || seen.contains(&v) {
                    continue;
                }
                seen.push(v);
                if let Some(m) = self.evaluate(g, u, v, region, s) {
                    heap.push(m);
                }
            }
        }
    }
}

/// Re-orthonormalize per-vertex tangents on modified/dirty vertices against the updated
/// shading normals while preserving MikkTSpace tangent continuity and handedness with
/// unmodified neighbor vertices. Falls back to UV-derivative tangent generation ONLY when
/// an existing tangent is missing or nearly collinear with the updated normal.
pub(super) fn recompute_tangents(g: &mut Geometry, dirty_verts: Option<&[bool]>) {
    if g.tangents.is_empty() || g.normals.is_empty() || g.uv.is_empty() {
        return;
    }
    let n = g.pos.len();
    let mut need_fallback = false;
    for k in 0..n {
        if let Some(mask) = dirty_verts {
            if !mask[k] {
                continue;
            }
        }
        let normal = g.normals[k].normalize_or_zero();
        if normal.length_squared() < 0.5 {
            continue;
        }
        let old = V::from_slice(&g.tangents[k][..3]);
        let orth = old - normal * normal.dot(old);
        if orth.length_squared() > 1e-4 {
            let t = orth.normalize();
            g.tangents[k][..3].copy_from_slice(&t.to_array());
        } else {
            need_fallback = true;
        }
    }
    if !need_fallback {
        return;
    }
    let mut tan1 = vec![V::ZERO; n];
    let mut tan2 = vec![V::ZERO; n];
    for &t in &g.faces {
        if t == VOID {
            continue;
        }
        let [i0, i1, i2] = t;
        let e1 = g.pos[i1] - g.pos[i0];
        let e2 = g.pos[i2] - g.pos[i0];
        let du1 = g.uv[i1] - g.uv[i0];
        let du2 = g.uv[i2] - g.uv[i0];
        let det = du1.x * du2.y - du2.x * du1.y;
        if det.abs() < 1e-18 {
            continue;
        }
        let inv = 1.0 / det;
        let sdir = (e1 * du2.y - e2 * du1.y) * inv;
        let tdir = (e2 * du1.x - e1 * du2.x) * inv;
        let area = e1.cross(e2).length();
        if area < 1e-18 {
            continue;
        }
        let s_w = sdir.normalize_or_zero() * area;
        let t_w = tdir.normalize_or_zero() * area;
        for &k in &t {
            tan1[k] += s_w;
            tan2[k] += t_w;
        }
    }
    for k in 0..n {
        if let Some(mask) = dirty_verts {
            if !mask[k] {
                continue;
            }
        }
        let normal = g.normals[k].normalize_or_zero();
        if normal.length_squared() < 0.5 {
            continue;
        }
        let old = V::from_slice(&g.tangents[k][..3]);
        if (old - normal * normal.dot(old)).length_squared() > 1e-4 {
            continue;
        }
        let t_raw = tan1[k];
        if let Some(t) = (t_raw - normal * normal.dot(t_raw)).try_normalize() {
            let w = if normal.cross(t).dot(tan2[k]) < 0.0 {
                -1.0
            } else {
                1.0
            };
            g.tangents[k] = [t.x, t.y, t.z, w];
        }
    }
}

pub(super) fn rebuild(
    parts: &mut [Prepared<'_>],
    s: Settings,
    draws: &[usize],
    signals: &[Vec<f64>],
) -> Result<()> {
    s.validate()?;
    let old = parts
        .iter()
        .map(|p| (s.refit > 0.).then(|| p.g.clone()))
        .collect::<Vec<_>>();
    let mut states = Vec::with_capacity(parts.len());
    let mut total = 0usize;
    let mut diag = 0f64;
    for p in parts.iter() {
        let mut min = V::splat(f64::INFINITY);
        let mut max = -min;
        for v in &p.g.pos {
            min = min.min(*v);
            max = max.max(*v)
        }
        diag = diag.max((max - min).length());
        total = total
            .checked_add(
                p.g.faces
                    .len()
                    .checked_mul(draws[p.m])
                    .context("instance overflow")?,
            )
            .context("triangle count overflow")?;
    }
    ensure!(
        total > 0,
        "retopology needs an active scene with mesh instances"
    );
    let scale = diag.max(1e-10) * 0.001;
    for (p, weights) in parts.iter().zip(signals.iter().chain(std::iter::repeat(&Vec::new()))) {
        let mut st = State::new(&p.g, scale, s.boundary);
        if !weights.is_empty() {
            st.material.clone_from(weights);
        }
        states.push(st);
    }

    // Seed global min-heap priority queue across all active primitives.
    let mut heap: BinaryHeap<Move> = BinaryHeap::new();
    for (region, (part, state)) in parts.iter().zip(states.iter()).enumerate() {
        if draws[part.m] == 0 {
            continue;
        }
        for u in 0..state.fan.len() {
            state.push_vertex_edges(&part.g, u, region, s, &mut heap);
        }
    }

    let mut dirty_verts: Vec<Vec<bool>> = parts.iter().map(|p| vec![false; p.g.pos.len()]).collect();
    let mut ring_verts: Vec<usize> = Vec::with_capacity(64);
    let mut deferred_overshoot: Option<Move> = None;
    while total > s.triangles {
        let top = match heap.pop() {
            Some(m) => m,
            None => match deferred_overshoot.take() {
                Some(m) => m,
                None => break,
            },
        };
        let state = &mut states[top.region];
        if !state.alive[top.u]
            || !state.alive[top.v]
            || state.version[top.u] != top.ver_u
            || state.version[top.v] != top.ver_v
        {
            continue;
        }
        let part = &mut parts[top.region];
        let step_tris = top.edges * draws[part.m];
        if step_tris == 0 {
            continue;
        }
        // Prefer hitting the exact target triangle count if a smaller boundary move exists;
        // otherwise retain the cheapest overshoot move so we still satisfy `<= s.triangles`.
        if step_tris > total - s.triangles && !heap.is_empty() {
            if deferred_overshoot
                .as_ref()
                .is_none_or(|d| top.cost < d.cost)
            {
                deferred_overshoot = Some(top);
            }
            continue;
        }
        // Re-validate lazily in case an indirect 2-ring neighbor changed link condition.
        let Some(fresh) = state.evaluate(&part.g, top.u, top.v, top.region, s) else {
            continue;
        };
        if (fresh.cost - top.cost).abs() > top.cost.abs() * 1e-6 + 1e-18 {
            heap.push(fresh);
            continue;
        }
        deferred_overshoot = None;

        // Collect 1-ring neighbors of both `u` and `v` before commit so we refresh them afterward.
        ring_verts.clear();
        ring_verts.push(fresh.v);
        for &fid in state.fan[fresh.u]
            .incident
            .iter()
            .chain(&state.fan[fresh.v].incident)
        {
            let f = part.g.faces[fid];
            if f == VOID {
                continue;
            }
            for &k in &f {
                dirty_verts[top.region][k] = true;
                let pt = part.g.point[k];
                if pt != fresh.u && !ring_verts.contains(&pt) {
                    ring_verts.push(pt);
                }
            }
        }

        state.commit(&mut part.g, &fresh);
        total = total.saturating_sub(fresh.edges * draws[part.m]);

        // Refresh incident lists, regularity, and versions for affected 1-ring neighborhood.
        for &w in &ring_verts {
            state.refresh_vertex(&part.g, w);
            state.version[w] = state.version[w].wrapping_add(1);
        }
        // Re-enqueue outgoing edges from `ring_verts` AND incoming edges from 2-ring neighbors.
        let mut ring_set: Vec<usize> = Vec::with_capacity(ring_verts.len() * 2);
        for &w in &ring_verts {
            state.push_vertex_edges(&part.g, w, top.region, s, &mut heap);
            for &fid in &state.fan[w].incident {
                let f = part.g.faces[fid];
                if f == VOID {
                    continue;
                }
                for &k in &f {
                    let nb = part.g.point[k];
                    if !ring_verts.contains(&nb) && !ring_set.contains(&nb) {
                        ring_set.push(nb);
                        if let Some(m_in) = state.evaluate(&part.g, nb, w, top.region, s) {
                            heap.push(m_in);
                        }
                    }
                }
            }
        }
    }

    for (((p, state), original), dirty) in parts
        .iter_mut()
        .zip(&mut states)
        .zip(old)
        .zip(dirty_verts)
    {
        state.relax(&mut p.g, s);
        if let Some(o) = original {
            fit::project(state, &o, &mut p.g, s.refit);
        }
        p.g.faces.retain(|t| *t != VOID);
        ensure!(!p.g.faces.is_empty(), "cannot erase an entire primitive");
        recompute_tangents(&mut p.g, Some(&dirty));
    }
    Ok(())
}
