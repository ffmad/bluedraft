//! Deterministic endpoint collapse on the welded *geometric* 1-ring.
//! Preserve each UV/normal wedge independently via its incident edge. No
//! attribute is averaged across charts or synthesized outside the old atlas.
use super::{Face, Geometry, V};

fn normal([a, b, c]: [V; 3]) -> V {
    (b - a).cross(c - a).normalize_or_zero()
}

// Protect baked texture alignment and shading near bevels. Estimate the
// displaced vertex's attributes by projecting it onto each replacement
// triangle and evaluating that triangle's affine interpolation there.
// This catches shear even when the total UV area is unchanged.
fn compatible(g: &Geometry, old: Face, new: Face) -> bool {
    let Some(i) = old.iter().zip(new).position(|(&a, b)| a != b) else {
        return true;
    };
    let a = old[i];
    let b = new[i];
    let c = new[(i + 1) % 3];
    let d = new[(i + 2) % 3];
    let p = g.pos[a] - g.pos[b];
    let x = g.pos[c] - g.pos[b];
    let y = g.pos[d] - g.pos[b];
    let area = x.cross(y);
    let w = area.length_squared();
    if w == 0. {
        return false;
    }
    let u = p.cross(y).dot(area) / w;
    let v = x.cross(p).dot(area) / w;
    // Attenuate extrapolation outside the triangle. The corresponding
    // point inside the old/new overlap has this fractional displacement.
    let fraction = 1.0 / (1.0 + (-u).max(0.) + (-v).max(0.) + (u + v - 1.).max(0.));
    if !g.uv.is_empty() {
        let uv = &g.uv;
        let delta = uv[a] - (uv[b] * (1. - u - v) + uv[c] * u + uv[d] * v);
        if delta.length() * fraction > 0.00025 {
            return false;
        }
    }
    if !g.normals.is_empty() {
        let n = &g.normals;
        let delta = n[a] - (n[b] * (1. - u - v) + n[c] * u + n[d] * v);
        if delta.length() * fraction > 0.10 {
            return false;
        }
    }
    true
}

struct Candidate {
    cost: f64,
    from: usize,
    to: usize,
    wedges: [(usize, usize); 2],
}
impl Candidate {
    fn replace(&self, g: &Geometry, k: usize) -> Option<usize> {
        if g.point[k] != self.from {
            return Some(k);
        }
        self.wedges
            .iter()
            .find(|pair| pair.0 == k)
            .map(|pair| pair.1)
    }
}

struct Surface {
    // Indices into the original render vertices. Removed faces stay as
    // tombstones to keep reference planes and adjacency indices stable.
    tri: Vec<Face>,
    star: Vec<Vec<usize>>,
    reference: Vec<V>,
    planes: Vec<Vec<usize>>,
    tolerance: f64,
}
const GONE: Face = [usize::MAX; 3];

impl Surface {
    fn edge(&self, g: &Geometry, u: usize, v: usize) -> Option<Candidate> {
        let mut max_error = 0f64;
        // Original incident planes survive every intermediate collapse.
        for &j in &self.planes[u] {
            let n = self.reference[j];
            let e = n.dot(g.pos[v] - g.pos[g.faces[j][0]]).abs();
            if e > self.tolerance {
                return None;
            }
            max_error = max_error.max(e);
        }
        let mut adj = Vec::with_capacity(self.star[u].len());
        let mut wedges = [(0, 0); 2];
        let mut ns = 0;
        let mut opposite = [0; 2];
        let mut winding = 0;
        for &j in &self.star[u] {
            let tri = self.tri[j];
            let p = tri.map(|k| g.point[k]);
            let i = p.iter().position(|&x| x == u)?;
            let a = p[(i + 1) % 3];
            let b = p[(i + 2) % 3];
            if a == b || a == u || b == u || adj.contains(&a) {
                return None;
            }
            adj.push(a);
            if a == v || b == v {
                if ns == 2 {
                    return None;
                }
                winding += if a == v { 1 } else { -1 };
                let k = (i + if a == v { 1 } else { 2 }) % 3;
                wedges[ns] = (tri[i], tri[k]);
                opposite[ns] = if a == v { b } else { a };
                ns += 1;
            }
        }
        // No open boundary, material edge, duplicated face or broken link.
        if ns != 2
            || winding != 0
            || opposite[0] == opposite[1]
            || (wedges[0].0 == wedges[1].0) != (wedges[0].1 == wedges[1].1)
        {
            return None;
        }
        for &j in &self.star[u] {
            let p = self.tri[j].map(|k| g.point[k]);
            let i = p.iter().position(|&x| x == u)?;
            if !adj.contains(&p[(i + 2) % 3]) {
                return None;
            }
        }
        for &j in &self.star[v] {
            let p = self.tri[j].map(|k| g.point[k]);
            if p.contains(&u) {
                continue;
            }
            if p.iter()
                .any(|k| *k != v && adj.contains(k) && !opposite.contains(k))
                || opposite.iter().all(|k| p.contains(k))
            {
                return None;
            }
        }
        let mut candidate = Candidate {
            from: u,
            to: v,
            cost: max_error,
            wedges,
        };
        let mut normal_cost = 0f64;
        for (i, k) in wedges {
            if !g.normals.is_empty() {
                let diff = g.normals[i].distance(g.normals[k]);
                if diff > 0.65 {
                    return None;
                }
                normal_cost = normal_cost.max(diff);
            }
            if !g.tangents.is_empty() {
                let a = g.tangents[i];
                let b = g.tangents[k];
                if a[3] != b[3] || a[0] * b[0] + a[1] * b[1] + a[2] * b[2] < 0.75 {
                    return None;
                }
            }
        }
        for &j in &self.star[u] {
            let tri = self.tri[j];
            if tri.iter().any(|&k| g.point[k] == v) {
                continue;
            }
            let next = [
                candidate.replace(g, tri[0])?,
                candidate.replace(g, tri[1])?,
                candidate.replace(g, tri[2])?,
            ];
            let n = normal(next.map(|k| g.pos[k]));
            if self.reference[j].dot(n) < 0.88 || !compatible(g, tri, next) {
                return None;
            }
            if !g.uv.is_empty() {
                let area = |t: Face| {
                    let [a, b, c] = t.map(|k| g.uv[k]);
                    (b - a).perp_dot(c - a)
                };
                let scale = |t: Face| {
                    let [a, b, c] = t.map(|k| g.pos[k]);
                    (b - a).cross(c - a).length()
                };
                let ratio = area(next) * scale(g.faces[j]) / (area(g.faces[j]) * scale(next));
                if !(0.64..1.56).contains(&ratio) {
                    return None;
                }
            }
        }
        candidate.cost += self.tolerance * 0.18 * normal_cost + g.pos[u].distance(g.pos[v]) * 1e-5;
        Some(candidate)
    }
    fn pass(&mut self, g: &Geometry) -> bool {
        for s in &mut self.star {
            s.clear()
        }
        for (j, t) in self.tri.iter().enumerate() {
            if *t != GONE {
                for &k in t {
                    self.star[g.point[k]].push(j);
                }
            }
        }
        let mut proposals = Vec::new();
        for (u, ring) in self.star.iter().enumerate() {
            if !(3..=64).contains(&ring.len()) {
                continue;
            }
            let mut best: Option<Candidate> = None;
            for &j in ring {
                let f = self.tri[j].map(|k| g.point[k]);
                let v = f[(f.iter().position(|&x| x == u).unwrap() + 1) % 3];
                if self.star[v].len() > 64 {
                    continue;
                }
                if let Some(c) = self.edge(g, u, v) {
                    if best.as_ref().is_none_or(|b| c.cost < b.cost) {
                        best = Some(c);
                    }
                }
            }
            if let Some(c) = best {
                proposals.push(c)
            }
        }
        proposals.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        // One independent set per pass. No accepted endpoint may touch a
        // triangle in another accepted endpoint's star during this pass.
        let mut touched = vec![false; self.tri.len()];
        let mut any = false;
        for c in proposals {
            let (u, v) = (c.from, c.to);
            if self.star[u]
                .iter()
                .chain(&self.star[v])
                .any(|&j| touched[j])
            {
                continue;
            }
            for &j in self.star[u].iter().chain(&self.star[v]) {
                touched[j] = true;
            }
            for &j in &self.star[u] {
                let f = self.tri[j];
                self.tri[j] = if f.iter().any(|&k| g.point[k] == v) {
                    GONE
                } else {
                    f.map(|k| c.replace(g, k).expect("validated wedge"))
                };
            }
            let old = std::mem::take(&mut self.planes[u]);
            self.planes[v].extend(old);
            any = true;
        }
        any
    }
}
pub(super) fn simplify(g: &mut Geometry, tolerance: f64) {
    let mut planes = vec![Vec::new(); g.pos.len()];
    let mut reference = vec![];
    for (j, t) in g.faces.iter().enumerate() {
        reference.push(normal(t.map(|k| g.pos[k])));
        for &k in t {
            planes[g.point[k]].push(j);
        }
    }
    let mut s = Surface {
        tri: g.faces.clone(),
        star: vec![vec![]; g.pos.len()],
        planes,
        reference,
        tolerance,
    };
    for _ in 0..32 {
        if !s.pass(g) {
            break;
        }
    }
    s.tri.retain(|f| *f != GONE);
    g.faces = s.tri;
}
