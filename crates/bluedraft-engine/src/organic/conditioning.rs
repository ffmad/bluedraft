//! Pose-space corrective shapes for unsegmented skin. Keep the original
//! skeleton, paints, weights and sole geometry. The GLB contains ordinary
//! POSITION targets and a LINEAR animation track on the same clock.
use super::*;
use glam::DMat3;
const LIMIT: usize = 12;

struct Target {
    key: Vec<DQuat>,
    offsets: Vec<DVec3>,
    coord: Vec<DVec3>,
}

pub(super) struct Library {
    head: usize,
    neck: usize,
    limbs: Vec<usize>,
    mobile: Vec<bool>,
    targets: Vec<Target>,
    track: Vec<[f64; LIMIT]>,
    node: usize,
    mesh: usize,
    welded: Vec<usize>,
    faces: Vec<([usize; 3], f64, [f64; 3])>,
    total: f64,
}
fn linear(w: &World, v: &Point) -> DMat3 {
    let mut m = DMat3::ZERO;
    for i in 0..4 {
        if v.w[i] > 0. {
            m += DMat3::from_quat(w.rot[v.j[i] as usize]) * v.w[i]
        }
    }
    m
}
impl Library {
    pub(super) fn new(r: &Rig, doc: &Value, info: &Value) -> Option<Self> {
        let diag = &info["diagnostics"];
        if diag["structural_component_count"] != 1
            || diag["mesh_count"] != 1
            || r.points.len() > 160_000
            || r.faces.len() > 320_000
            || diag["binding_method"] == "authored_pivots"
        {
            return None;
        }
        let joints = info["joints"].as_array()?;
        let head = joints.iter().position(|j| j["role"] == "head")?;
        let neck = r.parent[head];
        if joints[neck]["role"] != "neck" {
            return None;
        }
        let node = doc["nodes"]
            .as_array()?
            .iter()
            .position(|n| n["skin"] == 0)?;
        let mesh = doc["nodes"][node]["mesh"].as_u64()? as usize;
        if doc["meshes"][mesh]["primitives"].as_array()?.len() != 1 {
            return None;
        }
        let limbs = joints
            .iter()
            .enumerate()
            .filter_map(|(i, j)| {
                matches!(j["role"].as_str()?, "forelimb_upper" | "forelimb_lower").then_some(i)
            })
            .collect();
        let scale = (r.hi - r.lo).length();
        let mut ids = HashMap::new();
        let mut mobile = vec![true; r.points.len()];
        let mut welded = Vec::new();
        for (i, v) in r.points.iter().enumerate() {
            let id = *ids
                .entry(((v.p - r.lo) * (1e6 / scale)).round().as_ivec3())
                .or_insert(i);
            welded.push(id);
            let role = joints[v.j[0] as usize]["role"].as_str()?;
            // A painted face, rigid island or gripping pad is a hard constraint.
            if v.p.y < r.lo.y + 0.19 * (r.hi.y - r.lo.y)
                || v.w[0] > 0.99999
                || role.ends_with("_tip")
            {
                mobile[id] = false;
            }
        }
        if let Some(a) = diag.pointer("/head_face/samples").and_then(Value::as_array) {
            for s in a {
                mobile[*welded.get(s["vertex"].as_u64()? as usize)?] = false;
            }
        }
        let mut faces = vec![];
        let mut total = 0.;
        for f in &r.faces {
            let t = f.map(|i| welded[i]);
            let [a, b, c] = t.map(|k| r.points[k].p);
            let area = (b - a).cross(c - a).length();
            total += area;
            if area > scale * scale * 1e-14 && t.iter().any(|&j| mobile[j]) {
                faces.push((t, area, [a.distance(b), b.distance(c), c.distance(a)]));
            }
        }
        (total > 0.).then_some(Self {
            head,
            neck,
            limbs,
            mobile,
            targets: vec![],
            track: vec![],
            node,
            mesh,
            welded,
            faces,
            total,
        })
    }
    fn coords(&self, q: &[DQuat]) -> Vec<DVec3> {
        let mut c = vec![
            (q[self.neck] * q[self.head]).to_scaled_axis(),
            q[self.neck].to_scaled_axis(),
        ];
        for &i in &self.limbs {
            c.push(q[i].to_scaled_axis() * 0.21)
        }
        c
    }
    pub(super) fn weights(&self, p: &Pose) -> [f64; LIMIT] {
        let c = self.coords(&p.local);
        let mut weights = [0.; LIMIT];
        let mut best = c.iter().map(|v| v.length_squared()).sum::<f64>();
        // Piecewise projection onto the nearest two samples in pose space.
        for (i, x) in self.targets.iter().enumerate() {
            for j in 0..=i {
                let from = |k: usize| {
                    if i == j {
                        DVec3::ZERO
                    } else {
                        self.targets[j].coord[k]
                    }
                };
                let (mut len, mut dot) = (0., 0.);
                for (k, a) in c.iter().enumerate() {
                    let d = x.coord[k] - from(k);
                    len += d.length_squared();
                    dot += d.dot(*a - from(k));
                }
                let t = (dot / len.max(1e-12)).clamp(0., 1.);
                let loss = c
                    .iter()
                    .enumerate()
                    .map(|(k, a)| a.distance_squared(from(k).lerp(x.coord[k], t)))
                    .sum::<f64>();
                let loss = loss + 0.08 * t * (1. - t) * len;
                if loss < best {
                    best = loss;
                    weights = [0.; LIMIT];
                    weights[i] = t;
                    if i != j {
                        weights[j] = 1. - t;
                    }
                }
            }
        }
        weights.map(|w| w as f32 as f64)
    }
    pub(super) fn offset(&self, k: usize, w: &[f64; LIMIT]) -> DVec3 {
        let mut d = DVec3::ZERO;
        for (t, &x) in self.targets.iter().zip(w) {
            if x > 0. {
                d += x * t.offsets[k]
            }
        }
        d
    }
    fn add(&mut self, r: &Rig, key: Vec<DQuat>) {
        let q = key
            .iter()
            .map(|x| DQuat::from_array(x.to_array().map(|v| v as f32 as f64)).normalize())
            .collect::<Vec<_>>();
        let mut offsets = vec![DVec3::ZERO; r.points.len()];
        // Continue from rest, retaining the same side of each fold.
        for phase in 1..=6 {
            let pose = Pose {
                root: r.p[0],
                local: q
                    .iter()
                    .map(|z| DQuat::IDENTITY.slerp(*z, phase as f64 / 6.))
                    .collect(),
            };
            let w = pose.world(r);
            let base = r.points.iter().map(|v| w.skin(r, v)).collect::<Vec<_>>();
            let mut x = base
                .iter()
                .enumerate()
                .map(|(i, &v)| v + linear(&w, &r.points[i]) * offsets[i])
                .collect::<Vec<_>>();
            let mut work = Vec::new();
            let mut live = offsets
                .iter()
                .map(|d| d.length_squared() > 1e-14)
                .collect::<Vec<_>>();
            // Include a halo around the disturbed triangles and seal it to the
            // unmodified surface. Solve area together with edge length, so that a
            // solution cannot trade a crease for a long thin spike.
            for &(ids, area, l) in &self.faces {
                let [a, b, c] = ids.map(|i| x[i]);
                let ratio = (b - a).cross(c - a).length() / area;
                if !(0.76..=1.43).contains(&ratio)
                    || [a.distance(b), b.distance(c), c.distance(a)]
                        .iter()
                        .zip(l)
                        .any(|(m, n)| *m > 1.65 * n)
                {
                    for i in ids {
                        live[i] = true
                    }
                }
            }
            for _ in 0..4 {
                let was = live.clone();
                for &(t, _, _) in &self.faces {
                    if t.iter().any(|&i| was[i]) {
                        for i in t {
                            live[i] = true
                        }
                    }
                }
            }
            for &(t, area, l) in &self.faces {
                if t.iter().any(|&i| live[i]) {
                    let inv = t.map(|i| if self.mobile[i] && live[i] { 1. } else { 0. });
                    work.push((t, area, l, inv));
                }
            }
            for step in 0..if phase == 6 { 28 } else { 10 } {
                let mut visit = |i: usize| {
                    let (t, area, l, inv) = work[i];
                    for a in 0..3 {
                        let b = (a + 1) % 3;
                        let d = x[t[b]] - x[t[a]];
                        let len = d.length();
                        if len < 1e-14 || inv[a] + inv[b] == 0. {
                            continue;
                        }
                        let delta = len - len.clamp(0.79 * l[a], 1.27 * l[a]);
                        let corr = d * (0.24 * delta / (len * (inv[a] + inv[b])));
                        x[t[a]] += inv[a] * corr;
                        x[t[b]] -= inv[b] * corr;
                    }
                    let [a, b, c] = t.map(|i| x[i]);
                    let n = (b - a).cross(c - a);
                    let now = n.length();
                    if now < 1e-20 {
                        return;
                    }
                    let diff = now.clamp(0.73 * area, 1.47 * area) - now;
                    if diff == 0. {
                        return;
                    }
                    let g = [b - c, c - a, a - b].map(|v| v.cross(n / now));
                    let norm = (0..3).map(|k| inv[k] * g[k].length_squared()).sum::<f64>();
                    if norm < 1e-20 {
                        return;
                    }
                    for k in 0..3 {
                        x[t[k]] += g[k] * (0.84 * diff * inv[k] / norm)
                    }
                };
                if step % 2 == 0 {
                    for i in 0..work.len() {
                        visit(i)
                    }
                } else {
                    for i in (0..work.len()).rev() {
                        visit(i)
                    }
                }
            }
            offsets = self
                .welded
                .iter()
                .map(|&k| {
                    if !live[k] || !self.mobile[k] {
                        return DVec3::ZERO;
                    }
                    let m = linear(&w, &r.points[k]);
                    if m.determinant().abs() < 1e-5 {
                        return DVec3::ZERO;
                    }
                    let d = (m.inverse() * (x[k] - base[k]))
                        .clamp_length_max((r.hi - r.lo).length() * 0.055);
                    d.as_vec3().as_dvec3()
                })
                .collect();
        }
        self.targets.push(Target {
            coord: self.coords(&q),
            key: key
                .iter()
                .map(|x| DQuat::from_array(x.to_array().map(|v| v as f32 as f64)))
                .collect(),
            offsets,
        });
    }
    pub(super) fn restore(&mut self, r: &Rig, keys: &Value) -> Result<()> {
        let a = keys.as_array().context("corrective keys")?;
        ensure!(a.len() <= LIMIT, "corrective target limit");
        for pose in a {
            let q = serde_json::from_value::<Vec<[f64; 4]>>(pose.clone())?
                .into_iter()
                .map(DQuat::from_array)
                .collect::<Vec<_>>();
            ensure!(
                q.len() == r.p.len()
                    && q.iter()
                        .all(|x| x.is_finite() && (x.length() - 1.).abs() < 1e-5),
                "corrective pose"
            );
            self.add(r, q)
        }
        Ok(())
    }
    pub(super) fn learn(&mut self, r: &Rig, poses: &[Pose], raw: &[f64]) {
        let mut indices = raw
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v > 0.0018).then_some(i))
            .collect::<Vec<_>>();
        indices.sort_by(|&i, &j| raw[j].total_cmp(&raw[i]));
        let mut candidates: Vec<(usize, Vec<DVec3>)> = vec![];
        for i in indices {
            let c = self.coords(&poses[i].local);
            if candidates.iter().all(|(_, a)| {
                a.iter()
                    .zip(&c)
                    .map(|(v, w)| v.distance_squared(*w))
                    .sum::<f64>()
                    > 0.002
            }) {
                candidates.push((i, c))
            }
            if candidates.len() >= 42 {
                break;
            }
        }
        let mut pts = vec![DVec3::ZERO; r.points.len()];
        while self.targets.len() < LIMIT && !candidates.is_empty() {
            let mut worst = 0.0017;
            let mut idx = None;
            for (k, (i, _)) in candidates.iter().enumerate() {
                let p = &poses[*i];
                let w = p.world(r);
                let wt = self.weights(p);
                for (j, v) in r.points.iter().enumerate() {
                    let mut point = *v;
                    point.p += self.offset(j, &wt);
                    pts[j] = w.skin(r, &point)
                }
                let mut error = 0.;
                for &(t, area, _) in &self.faces {
                    let [a, b, c] = t.map(|k| pts[k]);
                    let ratio = (b - a).cross(c - a).length() / area;
                    if !(0.55..=1.86).contains(&ratio) {
                        error += area
                    }
                }
                if error / self.total > worst {
                    worst = error / self.total;
                    idx = Some(k)
                }
            }
            let Some(k) = idx else { break };
            let (i, _) = candidates.remove(k);
            self.add(r, poses[i].local.clone())
        }
    }
    pub(super) fn frame(&self, t: usize) -> [f64; LIMIT] {
        self.track[t]
    }
    pub(super) fn track(&mut self, poses: &[Pose], req: &Value, prefix: usize) -> Result<()> {
        self.track = poses.iter().map(|p| self.weights(p)).collect();
        if prefix > 0 && !self.targets.is_empty() {
            let shapes = req
                .pointer("/lock/shapes")
                .and_then(Value::as_array)
                .and_then(|a| a.iter().find(|s| s["node"] == self.node))
                .context("missing protected corrective shapes")?;
            let w = self.targets.len();
            let keys: Vec<f64> = serde_json::from_value(shapes["keys"].clone())?;
            ensure!(
                shapes["width"] == w
                    && keys.len() == w * prefix
                    && keys.iter().all(|v| (0.0..=1.0).contains(v)),
                "protected corrective width"
            );
            for (row, values) in self.track.iter_mut().zip(keys.chunks_exact(w)) {
                row[..w].copy_from_slice(values)
            }
        }
        Ok(())
    }
    // A landing and a reaching pose can have similar joint angles. Where
    // interpolation stresses the skin, compare the actual surface against
    // the uncorrected pose and nearby blends before exporting that key.
    pub(super) fn refine(
        &mut self,
        r: &Rig,
        poses: &[Pose],
        fractions: &[f64],
        prefix: usize,
    ) -> bool {
        let mut changed = false;
        let mut pts = vec![DVec3::ZERO; r.points.len()];
        for (i, &strain) in fractions.iter().enumerate().skip(prefix) {
            if strain <= 0.0044 {
                continue;
            }
            let p = &poses[i];
            let world = p.world(r);
            let start = self.track[i];
            let mut best = start;
            let mut value = strain;
            let mut try_weight = |w: [f64; LIMIT]| {
                let w = w.map(|v| v as f32 as f64);
                for (k, v) in r.points.iter().enumerate() {
                    let mut point = *v;
                    point.p += self.offset(k, &w);
                    pts[k] = world.skin(r, &point);
                }
                let mut loss = 0.;
                for &(t, a, _) in &self.faces {
                    let [a0, b, c] = t.map(|j| pts[j]);
                    let s = (b - a0).cross(c - a0).length_squared();
                    if s < 0.25 * a * a || s > 4. * a * a {
                        loss += a
                    }
                }
                if loss / self.total < value {
                    value = loss / self.total;
                    best = w;
                }
                value <= 0.00385
            };
            if ![0., 0.75, 0.5, 0.25]
                .into_iter()
                .any(|s| try_weight(start.map(|w| w * s)))
            {
                'trial: for j in 0..self.targets.len() {
                    for t in [0.25, 0.5, 0.75, 1.] {
                        let mut w = start.map(|a| a * (1. - t));
                        w[j] += t;
                        if try_weight(w) {
                            break 'trial;
                        }
                    }
                }
            }
            if value < strain {
                self.track[i] = best;
                changed = true
            }
        }
        changed
    }
    pub(super) fn bind(&self, pack: &mut Pack) -> Result<()> {
        if self.targets.is_empty() {
            return Ok(());
        }
        if pack.d["meshes"][self.mesh]["primitives"][0]["targets"].is_null() {
            let mut shapes = vec![];
            for t in &self.targets {
                let (lo, hi) = extent(t.offsets.iter().copied());
                let idx = pack.floats(t.offsets.iter().map(|p| p.to_array()), "VEC3", true)?;
                pack.d["accessors"][idx]["min"] = json!(lo.to_array());
                pack.d["accessors"][idx]["max"] = json!(hi.to_array());
                shapes.push(json!({"POSITION":idx}));
            }
            pack.d["meshes"][self.mesh]["primitives"][0]["targets"] = json!(shapes);
            pack.d["meshes"][self.mesh]["weights"] = json!(vec![0.; self.targets.len()]);
        }
        Ok(())
    }
    pub(super) fn export(&self, pack: &mut Pack, poses: &[Pose]) -> Result<()> {
        if self.targets.is_empty() {
            return Ok(());
        }
        let o = pack.floats(
            self.track
                .iter()
                .take(poses.len())
                .flat_map(|p| p.iter().copied().take(self.targets.len()).map(|x| [x])),
            "SCALAR",
            false,
        )?;
        let a = &mut pack.d["animations"][0];
        let id = a["samplers"].as_array().context("missing clock")?.len();
        let input = a["samplers"][0]["input"].clone();
        a["samplers"]
            .as_array_mut()
            .unwrap()
            .push(json!({"input":input,"output":o,"interpolation":"LINEAR"}));
        a["channels"]
            .as_array_mut()
            .unwrap()
            .push(json!({"sampler":id,"target":{"node":self.node,"path":"weights"}}));
        Ok(())
    }
    pub(super) fn keys(&self) -> Value {
        json!(self
            .targets
            .iter()
            .map(|t| t.key.iter().map(|x| x.to_array()).collect::<Vec<_>>())
            .collect::<Vec<_>>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn corrective_poses_are_reproducible_and_leave_paint_and_welds_intact() -> Result<()> {
        let a = DVec3::new(0., 0.6, 0.);
        let b = DVec3::new(0.04, 0.6, 0.);
        let c = DVec3::new(0.02, 0.63, 0.);
        let single = |p| Point {
            p,
            j: [0; 4],
            w: [1., 0., 0., 0.],
        };
        let bend = Point {
            p: c,
            j: [2, 1, 0, 0],
            w: [0.75, 0.25, 0., 0.],
        };
        let r = Rig {
            p: vec![DVec3::ZERO, a, b],
            parent: vec![0, 0, 1],
            points: vec![single(a), single(b), bend, bend],
            faces: vec![[0, 1, 2]],
            lo: DVec3::ZERO,
            hi: DVec3::ONE,
        };
        let doc = json!({"nodes":[{"mesh":0,"skin":0}],"meshes":[{"primitives":[{}]}]});
        let info = json!({"diagnostics":{"structural_component_count":1,"mesh_count":1,"head_face":{"samples":[{"vertex":0}]}},
                   "joints":[{"role":"root"},{"role":"neck"},{"role":"head"}]});
        let mut l = Library::new(&r, &doc, &info).unwrap();
        let mut pose = Pose::rest(&r);
        pose.local[2] = DQuat::from_rotation_z(1.27);
        let world = pose.world(&r);
        let ratio = |v: Point| (world.skin(&r, &v).y - a.y).abs() / (c.y - a.y);
        assert!(ratio(bend) < 0.5);
        l.add(&r, pose.local.clone());
        let x = l.weights(&pose);
        assert_eq!(l.offset(0, &x), DVec3::ZERO);
        assert_eq!(l.offset(2, &x), l.offset(3, &x));
        let corrected = Point {
            p: c + l.offset(2, &x),
            ..bend
        };
        assert!((0.5..=2.).contains(&ratio(corrected)));
        let mut replay = Library::new(&r, &doc, &info).unwrap();
        replay.restore(
            &r,
            &serde_json::from_slice(&serde_json::to_vec(&l.keys())?)?,
        )?;
        assert_eq!(l.targets[0].offsets, replay.targets[0].offsets);
        assert!(replay.restore(&r, &json!([[[0., 0., 0., 0.]]])).is_err());
        Ok(())
    }
}
