//! Optional simplification for render copies of rigid, indexed GLBs.
//! Primitive-local operations only. Keep all original node and animation
//! indices and surviving UVs. Retopology can move positions and refit
//! shading frames. Only opt-in normal transfer
//! changes a material image.
mod camera;
mod collapse;
mod material;
mod retopology;
pub use retopology::Settings as Retopology;
mod hidden;
mod visibility;
pub use camera::Probe;
mod transfer;
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Adaptive {
    pub tolerance: f64,
    pub budget: Option<usize>,
    pub samples: usize,
    pub resolution: usize,
    pub min_pixels: u32,
    pub bake: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retopology: Option<Retopology>,
}
use crate::sample::AnimatedGlb;
use anyhow::{ensure, Context, Result};
use glam::{DVec2, DVec3 as V};
use gltf::binary::Glb;
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    time::Instant,
};

type Face = [usize; 3];

#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// Only useful for opaque bodies viewed from the exterior.
    pub cull_buried: bool,
    /// Local coordinate tolerance for approximate edge collapses. Zero disables them.
    pub tolerance: f64,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub input_bytes: usize,
    pub output_bytes: usize,
    /// Sum over all instances in the default scene, including repeated draws.
    pub drawn_triangles: usize,
    pub triangles_before: usize,
    pub triangles_after: usize,
    pub vertices_before: usize,
    pub vertices_after: usize,
    /// True when buried triangles were deleted. Recheck closure before using this copy for physical tests.
    pub exterior_only: bool,
    pub clips: usize,
    pub meshes: Vec<Stats>,
    pub elapsed_ms: f64,
}
#[derive(Debug, Serialize)]
pub struct Stats {
    pub mesh: String,
    pub primitive: usize,
    pub triangles_before: usize,
    pub triangles_after: usize,
    pub vertices_before: usize,
    pub vertices_after: usize,
    pub simplified: usize,
    pub buried: usize,
    pub occluded: usize,
    pub retopologized: usize,
    pub baked_texels: usize,
    pub view_removed: usize,
}

#[derive(Clone)]
struct Geometry {
    pos: Vec<V>,
    // Exact position equivalence gives adjacency across normal and UV splits.
    // The original render indices stay separate, even at the same position.
    point: Vec<usize>,
    normals: Vec<V>,
    uv: Vec<DVec2>,
    tangents: Vec<[f64; 4]>,
    faces: Vec<Face>,
}
impl Geometry {
    fn weld_ids(pos: &[V]) -> Vec<usize> {
        let mut table = HashMap::new();
        pos.iter()
            .enumerate()
            .map(|(i, p)| {
                let key = p.to_array().map(|v| if v == 0. { 0 } else { v.to_bits() });
                *table.entry(key).or_insert(i)
            })
            .collect()
    }
}
fn index(v: &Value) -> Result<usize> {
    usize::try_from(v.as_u64().context("invalid or missing integer")?).context("invalid index")
}
fn list(v: &Value) -> Result<&[Value]> {
    Ok(v.as_array().context("expected array")?)
}
fn data<'a>(view: &Value, buf: &'a [u8]) -> Result<&'a [u8]> {
    let start = view.get("byteOffset").map(index).transpose()?.unwrap_or(0);
    let len = index(&view["byteLength"])?;
    buf.get(start..)
        .and_then(|b| b.get(..len))
        .context("invalid buffer view range")
}
#[derive(Clone)]
struct Row<'a> {
    accessor: usize,
    view: usize,
    width: usize,
    count: usize,
    bytes: &'a [u8],
}
impl Row<'_> {
    fn floats<const N: usize>(&self) -> Result<Vec<[f64; N]>> {
        ensure!(self.width == N * 4, "invalid float attribute");
        self.bytes
            .chunks_exact(self.width)
            .map(|chunk| {
                let row: [f64; N] = std::array::from_fn(|i| {
                    f32::from_le_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap()) as f64
                });
                ensure!(row.iter().all(|v| v.is_finite()), "invalid vertex data");
                Ok(row)
            })
            .collect()
    }
}

#[derive(Clone)]
struct Prepared<'a> {
    g: Geometry,
    rows: BTreeMap<String, Row<'a>>,
    indices: Row<'a>,
    m: usize,
    p: usize,
    mesh: String,
    high: Option<Geometry>,
    before: usize,
    middle: usize,
    trimmed: usize,
    original: usize,
}
struct Adapter<'a> {
    root: Value,
    bin: &'a [u8],
    updates: Vec<Option<Vec<u8>>>,
    refs: Vec<usize>,
    maps: transfer::Maps,
    cameras: camera::Cameras,
}
impl<'a> Adapter<'a> {
    fn row(&self, id: usize, attr: Option<&str>) -> Result<Row<'a>> {
        let a = &self.root["accessors"][id];
        let view = index(&a["bufferView"])?;
        let v = &self.root["bufferViews"][view];
        ensure!(
            self.refs.get(view) == Some(&1)
                && self.updates[view].is_none()
                && a.get("sparse").is_none()
                && a.get("byteOffset").map(index).transpose()?.unwrap_or(0) == 0,
            "use dedicated dense buffer views for geometry"
        );
        let ty = index(&a["componentType"])?;
        let dimensions = a["type"].as_str().context("missing accessor type")?;
        let width = match attr {
            Some(name) => {
                let (dims, n) = match name {
                    "POSITION" | "NORMAL" => ("VEC3", 3),
                    "TANGENT" => ("VEC4", 4),
                    "TEXCOORD_0" => ("VEC2", 2),
                    _ => anyhow::bail!("unsupported attribute {name}"),
                };
                ensure!(
                    ty == 5126 && dimensions == dims,
                    "expected float {dims} for {name}"
                );
                n * 4
            }
            None => {
                ensure!(dimensions == "SCALAR", "expected scalar indices");
                match ty {
                    5121 => 1,
                    5123 => 2,
                    5125 => 4,
                    _ => anyhow::bail!("unsupported index type"),
                }
            }
        };
        ensure!(
            v.get("byteStride")
                .is_none_or(|s| s.as_u64() == Some(width as u64)),
            "interleaved vertex data unsupported"
        );
        let bytes = data(v, self.bin)?;
        let count = index(&a["count"])?;
        ensure!(
            count > 0 && count.checked_mul(width) == Some(bytes.len()),
            "geometry bytes and count disagree"
        );
        Ok(Row {
            accessor: id,
            view,
            width,
            count,
            bytes,
        })
    }

    fn primitive(
        &mut self,
        m: usize,
        p: usize,
        opts: Options,
        profile: &Adaptive,
    ) -> Result<Prepared<'a>> {
        let obj = &self.root["meshes"][m];
        let mesh = obj["name"].as_str().unwrap_or("unnamed").to_owned();
        let prim = &obj["primitives"][p];
        ensure!(
            prim.get("mode").is_none_or(|v| v == 4)
                && prim.get("targets").is_none()
                && prim.get("extensions").is_none(),
            "expected uncompressed rigid triangles"
        );
        if let Some(id) = prim.get("material") {
            let mat = &self.root["materials"][index(id)?];
            ensure!(
                mat.get("alphaMode").is_none_or(|a| a == "OPAQUE")
                    && mat.get("extensions").is_none(),
                "expected an opaque, non-transmissive material"
            );
        }
        let mut rows = BTreeMap::new();
        for (name, id) in prim["attributes"].as_object().context("attributes")? {
            rows.insert(name.to_owned(), self.row(index(id)?, Some(name))?);
        }
        let position = rows.get("POSITION").context("missing positions")?;
        let n = position.count;
        ensure!(
            rows.values().all(|r| r.count == n),
            "inconsistent attribute counts"
        );
        let indices = self.row(index(&prim["indices"])?, None)?;
        ensure!(indices.count % 3 == 0, "incomplete triangles");
        let mut faces = Vec::with_capacity(indices.count / 3);
        for chunk in indices.bytes.chunks_exact(3 * indices.width) {
            let tri: Face = std::array::from_fn(|i| {
                let mut bytes = [0; 4];
                bytes[..indices.width]
                    .copy_from_slice(&chunk[i * indices.width..(i + 1) * indices.width]);
                u32::from_le_bytes(bytes) as usize
            });
            ensure!(tri.iter().all(|&v| v < n), "vertex out of range");
            faces.push(tri)
        }
        let pos = position
            .floats::<3>()?
            .into_iter()
            .map(V::from)
            .collect::<Vec<_>>();
        let mut g = Geometry {
            point: Geometry::weld_ids(&pos),
            pos,
            faces,
            normals: rows
                .get("NORMAL")
                .map(|r| r.floats::<3>())
                .transpose()?
                .unwrap_or_default()
                .into_iter()
                .map(V::from)
                .collect(),
            uv: rows
                .get("TEXCOORD_0")
                .map(|r| r.floats::<2>())
                .transpose()?
                .unwrap_or_default()
                .into_iter()
                .map(DVec2::from)
                .collect(),
            tangents: rows
                .get("TANGENT")
                .map(|r| r.floats::<4>())
                .transpose()?
                .unwrap_or_default(),
        };
        let before = g.faces.len();
        if opts.cull_buried {
            hidden::remove(&mut g);
        }
        let trimmed = g.faces.len();
        // Snapshot exterior-only high-poly surface AFTER buried-face removal so buried triangles
        // never pollute 3D normal baking or UV overlap checks.
        let high = profile.bake.then(|| g.clone());
        if opts.tolerance > 0. {
            collapse::simplify(&mut g, opts.tolerance);
        }
        let middle = g.faces.len();
        if profile.samples > 0 {
            ensure!(
                prim.get("material").is_none_or(|id| self.root["materials"]
                    [id.as_u64().unwrap() as usize]["doubleSided"]
                    != true),
                "visibility requires single-sided materials"
            );
            visibility::prune(
                &mut g,
                profile.samples,
                profile.resolution,
                profile.min_pixels.max(1),
            );
        }
        let original = g.faces.len();
        Ok(Prepared {
            g,
            rows,
            indices,
            m,
            p,
            mesh,
            high,
            before,
            middle,
            trimmed,
            original,
        })
    }
    fn encode(
        &mut self,
        part: Prepared<'a>,
        remesh: bool,
        pre_bvh: Option<&transfer::HighBvh>,
    ) -> Result<Stats> {
        let Prepared {
            mut g,
            rows,
            indices,
            m,
            p,
            mesh,
            high,
            before,
            middle,
            trimmed,
            original,
        } = part;
        let n = g.pos.len();
        let prim = &self.root["meshes"][m]["primitives"][p];
        let double_sided = prim.get("material").is_some_and(|id| {
            self.root["materials"][id.as_u64().unwrap() as usize]["doubleSided"] == true
        });
        let baked_texels = if let Some(high) = high {
            let id = index(&prim["material"])?;
            self.bake_normals(id, &g, &high, pre_bvh)?
        } else {
            0
        };
        let facing = g.faces.len();
        if !self.cameras.0.is_empty() {
            if !double_sided {
                self.cameras.trim(&mut g, m, p)?;
            }
        }
        let after = g.faces.len();
        ensure!(after > 0, "empty output primitive");
        let mut used = vec![false; n];
        for t in &g.faces {
            for &k in t {
                used[k] = true;
            }
        }
        let keep: Vec<_> = (0..n).filter(|&i| used[i]).collect();
        let mut map = vec![0u32; n];
        for (j, &i) in keep.iter().enumerate() {
            map[i] = u32::try_from(j)?;
        }
        for (name, row) in rows {
            let mut bytes = Vec::with_capacity(row.width * keep.len());
            for &k in &keep {
                if remesh && matches!(name.as_str(), "POSITION" | "NORMAL" | "TANGENT" | "TEXCOORD_0") {
                    let row: &[f64] = match name.as_str() {
                        "POSITION" => g.pos[k].as_ref(),
                        "NORMAL" => g.normals[k].as_ref(),
                        "TEXCOORD_0" => g.uv[k].as_ref(),
                        _ => &g.tangents[k],
                    };
                    for &x in row {
                        bytes.extend_from_slice(&(x as f32).to_le_bytes());
                    }
                } else {
                    bytes.extend_from_slice(&row.bytes[k * row.width..(k + 1) * row.width]);
                }
            }
            let a = &mut self.root["accessors"][row.accessor];
            a["count"] = json!(keep.len());
            if a.get("min").is_some() || a.get("max").is_some() {
                let mut low = vec![f32::INFINITY; row.width / 4];
                let mut high = vec![f32::NEG_INFINITY; row.width / 4];
                for chunk in bytes.chunks_exact(row.width) {
                    for (i, x) in chunk.chunks_exact(4).enumerate() {
                        let f = f32::from_le_bytes(x.try_into().unwrap());
                        low[i] = low[i].min(f);
                        high[i] = high[i].max(f);
                    }
                }
                a["min"] = json!(low);
                a["max"] = json!(high);
            }
            ensure!(
                self.updates[row.view].is_none(),
                "shared geometry accessors unsupported"
            );
            self.updates[row.view] = Some(bytes);
        }
        let mut bytes = Vec::with_capacity(after * 3 * indices.width);
        for t in &g.faces {
            for &k in t {
                bytes.extend_from_slice(&map[k].to_le_bytes()[..indices.width]);
            }
        }
        let a = &mut self.root["accessors"][indices.accessor];
        a["count"] = json!(after * 3);
        if a.get("min").is_some() || a.get("max").is_some() {
            a["min"] = json!([0]);
            a["max"] = json!([keep.len() - 1]);
        }
        ensure!(
            self.updates[indices.view].is_none(),
            "shared index accessors unsupported"
        );
        self.updates[indices.view] = Some(bytes);
        Ok(Stats {
            mesh,
            primitive: p,
            vertices_before: n,
            vertices_after: keep.len(),
            triangles_before: before,
            triangles_after: after,
            simplified: trimmed - middle,
            buried: before - trimmed,
            occluded: middle - original,
            retopologized: original - facing,
            baked_texels,
            view_removed: facing - after,
        })
    }
}
/// Preserve mesh, node, primitive, material, animation and accessor indices.
/// No positional welding or culling across primitives or independent joints.
pub fn reduce(input: &[u8], opts: Options) -> Result<(Vec<u8>, Report)> {
    adaptive(input, opts, &Adaptive::default())
}
fn instance_counts(root: &Value) -> Result<Vec<usize>> {
    let mut counts = vec![0; list(&root["meshes"])?.len()];
    let Some(scenes) = root.get("scenes") else {
        return Ok(counts);
    };
    let scene = &scenes[root.get("scene").map(index).transpose()?.unwrap_or(0)];
    let mut pending = Vec::new();
    if let Some(roots) = scene.get("nodes") {
        pending.extend(list(roots)?)
    }
    let mut visited = std::collections::BTreeSet::new();
    while let Some(id) = pending.pop() {
        let i = index(id)?;
        ensure!(visited.insert(i), "repeated node in active scene");
        let node = &root["nodes"][i];
        if let Some(children) = node.get("children") {
            pending.extend(list(children)?)
        }
        if let Some(mesh) = node.get("mesh") {
            *counts
                .get_mut(index(mesh)?)
                .context("invalid active mesh")? += 1;
        }
    }
    Ok(counts)
}
fn scene_triangles(root: &Value) -> Result<usize> {
    let mut count = 0usize;
    for (m, n) in instance_counts(root)?.into_iter().enumerate() {
        for p in list(&root["meshes"][m]["primitives"])? {
            let t = index(&root["accessors"][index(&p["indices"])?]["count"])? / 3;
            count = count
                .checked_add(t.checked_mul(n).context("instance overflow")?)
                .context("triangle count overflow")?;
        }
    }
    Ok(count)
}
/// Export the union of faces visible on a camera path in glTF coordinates.
/// Do not use the resulting open proxy for reflections, indirect illumination
/// or unsampled views. Radius adds probes and is not a visibility guarantee.
pub fn shot_lod(input: &[u8], probes: &[Probe], budget: usize) -> Result<(Vec<u8>, Report)> {
    let start = Instant::now();
    let cams = camera::Cameras::path(input, probes, budget)?;
    let (bytes, mut report) = apply(input, Options::default(), &Adaptive::default(), cams)?;
    report.elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
    Ok((bytes, report))
}
pub fn camera_lod(
    input: &[u8],
    eye: [f64; 3],
    radius: f64,
    budget: usize,
) -> Result<(Vec<u8>, Report)> {
    let start = Instant::now();
    let cams = camera::Cameras::from_glb(input, eye, radius, budget)?;
    let (bytes, mut report) = apply(input, Options::default(), &Adaptive::default(), cams)?;
    report.elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
    Ok((bytes, report))
}
pub fn adaptive(input: &[u8], opts: Options, profile: &Adaptive) -> Result<(Vec<u8>, Report)> {
    apply(input, opts, profile, camera::Cameras::default())
}

/// Shared preprocessed representation of a rigid animated GLB for multi-candidate search.
/// Runs GLB parsing, buried-face culling, tolerance simplification, exterior high-poly BVH
/// construction, ORM material sensitivity extraction, and source normal atlas decoding ONCE,
/// then evaluates arbitrary retopology budgets/presets cheaply from the same preprocessed state.
pub struct Preprocessed<'a> {
    root: Value,
    bin: &'a [u8],
    input_len: usize,
    clips: usize,
    refs: Vec<usize>,
    draws: Vec<usize>,
    parts: Vec<Prepared<'a>>,
    high_bvhs: Vec<Option<transfer::HighBvh>>,
    signals: Vec<Vec<f64>>,
    normal_maps: Vec<(usize, image::RgbImage)>,
    pub post_cull_triangles: usize,
    pub source_triangles: usize,
    pub preprocess_ms: f64,
}

impl<'a> Preprocessed<'a> {
    pub fn prepare(input: &'a [u8], opts: Options, bake: bool) -> Result<Self> {
        let start = Instant::now();
        ensure!(
            opts.tolerance.is_finite() && opts.tolerance >= 0.,
            "invalid edge tolerance"
        );
        let clips = AnimatedGlb::parse(input)?.clips().len();
        let glb = Glb::from_slice(input)?;
        let root: Value = serde_json::from_slice(&glb.json)?;
        ensure!(
            root.get("skins").is_none()
                && root.get("extensionsUsed").is_none()
                && root.get("extensionsRequired").is_none(),
            "use uncompressed core glTF with rigid node animation"
        );
        let count = list(&root["bufferViews"])?.len();
        let mut refs = vec![0usize; count];
        let mut note = |v: &Value| -> Result<()> {
            *refs.get_mut(index(v)?).context("invalid view")? += 1;
            Ok(())
        };
        for a in list(&root["accessors"])? {
            ensure!(a.get("sparse").is_none(), "sparse data unsupported");
            note(&a["bufferView"])?;
        }
        if let Some(images) = root["images"].as_array() {
            for i in images {
                if let Some(v) = i.get("bufferView") {
                    note(v)?;
                }
            }
        }
        if let Some(anims) = root["animations"].as_array() {
            for a in anims {
                for s in list(&a["samplers"])? {
                    for k in ["input", "output"] {
                        note(&root["accessors"][index(&s[k])?]["bufferView"])?;
                    }
                }
            }
        }
        let bin: &'a [u8] = match glb.bin {
            Some(Cow::Borrowed(b)) => b,
            _ => anyhow::bail!("embedded binary buffer required"),
        };
        let mut ctx = Adapter {
            root,
            bin,
            refs: refs.clone(),
            maps: transfer::Maps::default(),
            cameras: camera::Cameras::default(),
            updates: vec![None; count],
        };
        let profile = Adaptive {
            tolerance: opts.tolerance,
            bake,
            ..Adaptive::default()
        };
        let mut parts = Vec::new();
        for i in 0..list(&ctx.root["meshes"])?.len() {
            for p in 0..list(&ctx.root["meshes"][i]["primitives"])?.len() {
                parts.push(
                    ctx.primitive(i, p, opts, &profile)
                        .with_context(|| format!("mesh {i} primitive {p}"))?,
                );
            }
        }
        ensure!(!parts.is_empty(), "no geometry");
        let draws = instance_counts(&ctx.root)?;
        let signals = material::signals(&ctx, &parts)?;
        let high_bvhs: Vec<Option<transfer::HighBvh>> = parts
            .iter()
            .map(|p| p.high.as_ref().map(transfer::HighBvh::build))
            .collect();
        let mut normal_maps = Vec::new();
        if bake {
            let mut seen_views = std::collections::BTreeSet::new();
            for p in &parts {
                let prim = &ctx.root["meshes"][p.m]["primitives"][p.p];
                if let Some(mat_v) = prim.get("material") {
                    let mat_id = index(mat_v)?;
                    if ctx.root["materials"][mat_id].get("normalTexture").is_some() {
                        let (view, img) = ctx.preload_normal_map(mat_id)?;
                        if seen_views.insert(view) {
                            normal_maps.push((view, img));
                        }
                    }
                }
            }
        }
        let source_triangles: usize = parts.iter().map(|p| p.before * draws[p.m]).sum();
        let post_cull_triangles: usize = parts.iter().map(|p| p.g.faces.len() * draws[p.m]).sum();
        Ok(Self {
            root: ctx.root,
            bin,
            input_len: input.len(),
            clips,
            refs,
            draws,
            parts,
            high_bvhs,
            signals,
            normal_maps,
            post_cull_triangles,
            source_triangles,
            preprocess_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn retopologize(&self, settings: Retopology, bake: bool) -> Result<(Vec<u8>, Report)> {
        let start = Instant::now();
        settings.validate()?;
        let mut ctx = Adapter {
            root: self.root.clone(),
            bin: self.bin,
            refs: self.refs.clone(),
            maps: transfer::Maps::default(),
            cameras: camera::Cameras::default(),
            updates: vec![None; self.refs.len()],
        };
        if bake {
            for (view, img) in &self.normal_maps {
                ctx.seed_normal_map(*view, img.clone());
            }
        }
        let mut parts = self.parts.clone();
        if !bake {
            for p in &mut parts {
                p.high = None;
            }
        }
        let sig_slice = if settings.finish > 0. {
            self.signals.as_slice()
        } else {
            &[]
        };
        retopology::rebuild(&mut parts, settings, &self.draws, sig_slice)?;
        let meshes = parts
            .into_iter()
            .zip(self.high_bvhs.iter())
            .map(|(p, hbvh)| ctx.encode(p, true, hbvh.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        ctx.finish_maps()?;

        let mut output = Vec::with_capacity(self.bin.len());
        for (i, v) in ctx.root["bufferViews"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            let bytes = if let Some(new) = &ctx.updates[i] {
                new.as_slice()
            } else {
                data(v, self.bin)?
            };
            output.resize(output.len().next_multiple_of(4), 0);
            v["byteOffset"] = json!(output.len());
            v["byteLength"] = json!(bytes.len());
            output.extend_from_slice(bytes);
        }
        ctx.root["buffers"][0]["byteLength"] = json!(output.len());
        let drawn_triangles = scene_triangles(&ctx.root)?;
        let glb = Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: Cow::Owned(serde_json::to_vec(&ctx.root)?),
            bin: Some(Cow::Owned(output)),
        };
        let bytes = glb.to_vec()?;
        AnimatedGlb::parse(&bytes)?;
        let report = Report {
            drawn_triangles,
            input_bytes: self.input_len,
            output_bytes: bytes.len(),
            clips: self.clips,
            exterior_only: meshes
                .iter()
                .any(|m| m.buried > 0 || m.occluded > 0 || m.view_removed > 0),
            triangles_before: meshes.iter().map(|s| s.triangles_before).sum(),
            triangles_after: meshes.iter().map(|s| s.triangles_after).sum(),
            vertices_before: meshes.iter().map(|s| s.vertices_before).sum(),
            vertices_after: meshes.iter().map(|s| s.vertices_after).sum(),
            meshes,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        };
        Ok((bytes, report))
    }
}
fn apply(
    input: &[u8],
    opts: Options,
    profile: &Adaptive,
    cameras: camera::Cameras,
) -> Result<(Vec<u8>, Report)> {
    ensure!(
        (profile.samples == 0 && profile.resolution == 0 && profile.min_pixels == 0)
            || ((4..=512).contains(&profile.samples) && (64..=2048).contains(&profile.resolution)),
        "expected 4..512 views at 64..2048 pixels"
    );
    if let Some(settings) = profile.retopology {
        ensure!(
            profile.samples == 0 && cameras.0.is_empty() && profile.budget.is_none(),
            "retopology is independent of camera and sample masks"
        );
        settings.validate()?;
    }
    let start = Instant::now();
    ensure!(
        opts.tolerance.is_finite()
            && opts.tolerance >= 0.
            && (opts.cull_buried
                || opts.tolerance > 0.
                || !cameras.0.is_empty()
                || profile.retopology.is_some()),
        "choose --cull-buried, --triangles or a positive --tolerance"
    );
    let clips = AnimatedGlb::parse(input)?.clips().len();
    let mut glb = Glb::from_slice(input)?;
    let root: Value = serde_json::from_slice(&glb.json)?;
    ensure!(
        root.get("skins").is_none()
            && root.get("extensionsUsed").is_none()
            && root.get("extensionsRequired").is_none(),
        "use uncompressed core glTF with rigid node animation"
    );
    let count = list(&root["bufferViews"])?.len();
    let mut refs = vec![0usize; count];
    let mut note = |v: &Value| -> Result<()> {
        *refs.get_mut(index(v)?).context("invalid view")? += 1;
        Ok(())
    };
    for a in list(&root["accessors"])? {
        ensure!(a.get("sparse").is_none(), "sparse data unsupported");
        note(&a["bufferView"])?;
    }
    if let Some(images) = root["images"].as_array() {
        for i in images {
            if let Some(v) = i.get("bufferView") {
                note(v)?;
            }
        }
    }
    if let Some(anims) = root["animations"].as_array() {
        for a in anims {
            for s in list(&a["samplers"])? {
                for k in ["input", "output"] {
                    note(&root["accessors"][index(&s[k])?]["bufferView"])?;
                }
            }
        }
    }
    let bin = glb
        .bin
        .as_deref()
        .context("embedded binary buffer required")?;
    let mut ctx = Adapter {
        root,
        bin,
        refs,
        maps: transfer::Maps::default(),
        cameras,
        updates: vec![None; count],
    };
    let mut meshes = Vec::new();
    for i in 0..list(&ctx.root["meshes"])?.len() {
        for p in 0..list(&ctx.root["meshes"][i]["primitives"])?.len() {
            meshes.push(
                ctx.primitive(i, p, opts, profile)
                    .with_context(|| format!("mesh {i} primitive {p}"))?,
            );
        }
    }
    ensure!(!meshes.is_empty(), "no geometry");
    if let Some(settings) = profile.retopology {
        let signals = if settings.finish > 0. {
            material::signals(&ctx, &meshes)?
        } else {
            vec![]
        };
        retopology::rebuild(
            &mut meshes,
            settings,
            &instance_counts(&ctx.root)?,
            &signals,
        )?;
    }
    let meshes = meshes
        .into_iter()
        .map(|p| ctx.encode(p, profile.retopology.is_some(), None))
        .collect::<Result<Vec<_>>>()?;
    ctx.finish_maps()?;
    let mut output = Vec::with_capacity(bin.len());
    for (i, v) in ctx.root["bufferViews"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        let bytes = if let Some(new) = &ctx.updates[i] {
            new.as_slice()
        } else {
            data(v, bin)?
        };
        output.resize(output.len().next_multiple_of(4), 0);
        v["byteOffset"] = json!(output.len());
        v["byteLength"] = json!(bytes.len());
        output.extend_from_slice(bytes);
    }
    ctx.root["buffers"][0]["byteLength"] = json!(output.len());
    let drawn_triangles = scene_triangles(&ctx.root)?;
    glb.json = Cow::Owned(serde_json::to_vec(&ctx.root)?);
    glb.bin = Some(Cow::Owned(output));
    let bytes = glb.to_vec()?;
    AnimatedGlb::parse(&bytes)?;
    let report = Report {
        drawn_triangles,
        input_bytes: input.len(),
        output_bytes: bytes.len(),
        clips,
        exterior_only: meshes
            .iter()
            .any(|m| m.buried > 0 || m.occluded > 0 || m.view_removed > 0),
        triangles_before: meshes.iter().map(|s| s.triangles_before).sum(),
        triangles_after: meshes.iter().map(|s| s.triangles_after).sum(),
        vertices_before: meshes.iter().map(|s| s.vertices_before).sum(),
        vertices_after: meshes.iter().map(|s| s.vertices_after).sum(),
        meshes,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.,
    };
    Ok((bytes, report))
}

#[cfg(test)]
mod tests;
