//! Camera-dependent render copy for a pose or a sampled path. Mesh instances share
//! the union of their visible faces. Keep a reserve of indirect occluders.
//! Primary coverage is sampled geometrically, independently of the renderer.
use super::{Geometry, V};
use crate::mesh::TriMesh;
use anyhow::{ensure, Context, Result};
use glam::DMat4;
use std::collections::HashSet;

#[derive(Default)]
pub(super) struct Cameras(pub Vec<Vec<Vec<bool>>>);

#[derive(Default)]
struct World {
    verts: Vec<V>,
    tri: Vec<[usize; 3]>,
    ids: Vec<usize>,
    ranges: Vec<Vec<std::ops::Range<usize>>>,
    forced: Vec<bool>,
}
impl World {
    fn visit(
        &mut self,
        node: gltf::Node<'_>,
        parent: DMat4,
        bin: &[u8],
        seen: &mut HashSet<usize>,
    ) -> Result<()> {
        ensure!(seen.insert(node.index()), "invalid repeated node in scene");
        let local = DMat4::from_cols_array_2d(&node.transform().matrix().map(|v| v.map(f64::from)));
        let world = parent * local;
        if let Some(mesh) = node.mesh() {
            ensure!(
                world.determinant() > 0.,
                "camera export requires non-mirrored, nonsingular instance transforms"
            );
            for p in mesh.primitives() {
                ensure!(
                    p.mode() == gltf::mesh::Mode::Triangles
                        && p.material().alpha_mode() == gltf::material::AlphaMode::Opaque,
                    "expected opaque triangles"
                );
                let reader = p.reader(|buf| (buf.index() == 0).then_some(bin));
                let start = self.verts.len();
                self.verts.extend(
                    reader
                        .read_positions()
                        .context("missing positions")?
                        .map(|p| world.transform_point3(V::from(p.map(f64::from)))),
                );
                let ids = reader
                    .read_indices()
                    .context("expected indices")?
                    .into_u32()
                    .map(|i| i as usize + start)
                    .collect::<Vec<_>>();
                let r = &self.ranges[mesh.index()][p.index()];
                ensure!(
                    ids.len() == r.len() * 3 && ids.iter().all(|&k| k < self.verts.len()),
                    "invalid indices"
                );
                if p.material().double_sided() {
                    self.forced[r.clone()].fill(true);
                }
                self.tri
                    .extend(ids.chunks_exact(3).map(|a| [a[0], a[1], a[2]]));
                self.ids.extend(r.clone());
            }
        }
        for child in node.children() {
            self.visit(child, world, bin, seen)?;
        }
        Ok(())
    }
}

fn visible(scene: &TriMesh, idx: usize, points: [V; 3], eye: V, radius: f64, eps: f64) -> bool {
    let [a, b, c] = points;
    let normal = (b - a).cross(c - a).normalize_or_zero();
    let facing = normal.dot(eye - a);
    if facing < -radius - eps {
        return false;
    }
    let mid = (a + b + c) / 3.;
    let test = |p: V, view: V| {
        let ray = view - p;
        scene
            .raycast(view, -ray, ray.length() + eps)
            .is_none_or(|(t, k, _)| k == idx || t >= ray.length() - eps)
    };
    if test(mid, eye) {
        return true;
    }
    for k in 0..3 {
        let u = points[k];
        let v = points[(k + 1) % 3];
        for x in [u, (u + v) * 0.5] {
            let p = x.lerp(mid, 0.0002);
            if test(p, eye) {
                return true;
            }
        }
    }
    if radius > 0. {
        let d = (eye - mid).normalize_or_zero();
        if d == V::ZERO {
            return true;
        }
        let u = d.any_orthonormal_vector() * radius;
        let v = d.cross(u);
        for x in [u, v, -u, -v] {
            if test(mid, eye + x) {
                return true;
            }
        }
    }
    false
}
use super::AnimatedGlb;

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Probe {
    /// Camera in glTF coordinates.
    pub eye: [f64; 3],
    #[serde(default)]
    pub radius: f64,
    #[serde(default)]
    pub pose: Option<(String, f64)>,
}
struct Exposure {
    required: Vec<bool>,
    weights: Vec<f64>,
    instances: Vec<usize>,
    ranges: Vec<Vec<std::ops::Range<usize>>>,
}
impl Cameras {
    pub fn from_glb(input: &[u8], eye: [f64; 3], radius: f64, budget: usize) -> Result<Self> {
        let sample = Self::profile(input, eye, radius)?;
        Self::select(sample, budget)
    }
    pub fn path(input: &[u8], probes: &[Probe], budget: usize) -> Result<Self> {
        ensure!((1..=512).contains(&probes.len()), "expected 1..512 probes");
        let rest = AnimatedGlb::parse(input)?.rest_pose()?;
        let mut total: Option<Exposure> = None;
        let mut samplers = std::collections::BTreeMap::new();
        for probe in probes {
            let mut buf = vec![];
            let pose = if let Some((name, t)) = &probe.pose {
                let sampler = match samplers.entry(name) {
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let doc = AnimatedGlb::parse(input)?;
                        let c = doc
                            .clips()
                            .into_iter()
                            .find(|a| a.name.as_ref() == Some(name))
                            .context("unknown sampling clip")?;
                        entry.insert((doc.into_sampler(c.index)?, c.duration_s))
                    }
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                };
                ensure!(
                    *t >= 0. && *t <= sampler.1 as f64 + 1e-6,
                    "probe time outside clip"
                );
                sampler.0.write_pose(*t, &mut buf)?;
                &buf
            } else {
                &rest
            };
            let now = Self::profile(pose, probe.eye, probe.radius)?;
            if let Some(acc) = &mut total {
                ensure!(acc.ranges == now.ranges, "topology changed between poses");
                for (a, b) in acc.required.iter_mut().zip(now.required) {
                    *a |= b
                }
                for (a, b) in acc.weights.iter_mut().zip(now.weights) {
                    *a = a.max(b)
                }
            } else {
                total = Some(now)
            }
        }
        Self::select(total.context("no poses")?, budget)
    }
    fn profile(input: &[u8], eye: [f64; 3], radius: f64) -> Result<Exposure> {
        ensure!(
            eye.iter().all(|v| v.is_finite()) && radius >= 0. && radius.is_finite(),
            "invalid camera or radius"
        );
        let doc = gltf::Gltf::from_slice(input)?;
        ensure!(
            doc.animations().len() == 0,
            "sample a static pose before requesting a view"
        );
        let bin = doc.blob.as_deref().context("missing binary")?;
        let mut world = World::default();
        let mut n = 0;
        for mesh in doc.meshes() {
            let mut group = vec![];
            for p in mesh.primitives() {
                let first = n;
                n += p.indices().context("expected indexed triangles")?.count() / 3;
                group.push(first..n);
            }
            world.ranges.push(group);
        }
        world.forced = vec![false; n];
        let scene = doc
            .default_scene()
            .or_else(|| doc.scenes().next())
            .context("scene required")?;
        let mut seen = HashSet::new();
        for node in scene.nodes() {
            world.visit(node, DMat4::IDENTITY, bin, &mut seen)?;
        }
        ensure!(
            !world.tri.is_empty() && world.verts.iter().all(|p| p.is_finite()),
            "invalid camera scene"
        );
        let scene = TriMesh::new(
            String::new(),
            String::new(),
            String::new(),
            None,
            world.verts,
            vec![],
            vec![],
            world.tri,
        );
        let eye = V::from(eye);
        let eps = scene.aabb.size().length() * 2e-6;
        let mut required = world.forced;
        let mut weights = vec![0f64; n];
        let mut instances = vec![0usize; n];
        let mut result = vec![(false, 0.); world.ids.len()];
        let chunk = result.len().div_ceil(
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(12),
        );
        std::thread::scope(|scope| {
            let scene = &scene;
            for (group, block) in result.chunks_mut(chunk).enumerate() {
                scope.spawn(move || {
                    for (k, out) in block.iter_mut().enumerate() {
                        let i = group * chunk + k;
                        let points = scene.tris[i].map(|a| scene.verts[a]);
                        let [a, b, c] = points;
                        let area = (b - a).cross(c - a).length();
                        *out = (visible(scene, i, points, eye, radius, eps), area);
                    }
                });
            }
        });
        for (&id, (hit, area)) in world.ids.iter().zip(result) {
            required[id] |= hit;
            weights[id] += area;
            instances[id] += 1;
        }
        Ok(Exposure {
            required,
            weights,
            instances,
            ranges: world.ranges,
        })
    }
    fn select(e: Exposure, budget: usize) -> Result<Self> {
        let Exposure {
            mut required,
            weights,
            instances,
            ranges,
        } = e;
        let n = required.len();
        ensure!(budget > 0, "invalid budget");
        // Avoid empty primitives. A fully hidden group still participates in shadows.
        for r in ranges.iter().flatten() {
            if !required[r.clone()].iter().any(|&v| v) {
                if let Some(id) = r.clone().max_by(|&i, &j| weights[i].total_cmp(&weights[j])) {
                    required[id] = true;
                }
            }
        }
        let count: usize = (0..n).filter(|&i| required[i]).map(|i| instances[i]).sum();
        let mut available = budget.saturating_sub(count);
        let mut reserve = (0..n).filter(|&i| !required[i]).collect::<Vec<_>>();
        reserve.sort_by(|&i, &j| weights[j].total_cmp(&weights[i]));
        for i in reserve {
            if instances[i] <= available {
                required[i] = true;
                available -= instances[i];
            }
        }
        Ok(Self(
            ranges
                .into_iter()
                .map(|r| {
                    r.into_iter()
                        .map(|range| required[range].to_vec())
                        .collect()
                })
                .collect(),
        ))
    }
    pub fn trim(&self, g: &mut Geometry, mesh: usize, primitive: usize) -> Result<()> {
        let mask = &self.0[mesh][primitive];
        ensure!(mask.len() == g.faces.len(), "visibility mask mismatch");
        let mut iter = mask.iter();
        g.faces.retain(|_| *iter.next().unwrap());
        Ok(())
    }
}
