//! Sample glTF 2.0 animations cleanly across rigid hierarchies, morph targets, and
//! linear-blend skinning.
//!
//! - Rigid GLBs stay on a zero-copy fast path (only updating local TRS in JSON).
//! - Morphed and/or skinned GLBs evaluate morph targets FIRST (glTF 2.0 §3.7.2.1) and
//!   linear-blend skinning SECOND (§3.7.3.2), baking exact deformed positions/normals/tangents
//!   into a validator-clean static pose GLB while preserving `extras` (including vertex remaps).
//! - Unsupported layouts (sparse morph/skin buffers, non-triangle deformed primitives,
//!   non-TRS animated nodes) are refused explicitly rather than silently skipped.
mod ink_pose;
use anyhow::{bail, ensure, Context, Result};
use glam::{DMat3, DMat4, DQuat, DVec3, Mat4, Quat, Vec3, Vec4};
use gltf::{
    accessor::{DataType, Dimensions},
    animation::{util::ReadOutputs, Channel, Interpolation, Property},
    binary::Glb,
    Document,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    io::Write,
};

#[derive(Debug, Serialize)]
pub struct ClipInfo {
    pub index: usize,
    pub name: Option<String>,
    pub duration_s: f32,
    pub channels: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct NodePoseTelemetry {
    pub node_index: usize,
    pub name: String,
    pub stable_node_id: String,
    pub parent_node_index: Option<usize>,
    pub parent_id: Option<String>,
    pub world_translation: [f64; 3],
    pub world_rotation: [f64; 4],
    pub world_scale: [f64; 3],
    pub world_matrix: [f32; 16],
    pub has_mesh: bool,
    pub has_skin: bool,
    pub has_morphs: bool,
    pub morph_weights: Vec<f32>,
    pub joint_count: usize,
    pub vertex_remap_id: Option<String>,
    pub aabb_world_min: Option<[f64; 3]>,
    pub aabb_world_max: Option<[f64; 3]>,
    pub centroid_world: Option<[f64; 3]>,
    /// Deterministic covariant deformed vertex landmarks in world meters (`v_first`, `v_mid`, `v_last`).
    pub extreme_landmarks_world: Vec<(String, [f64; 3])>,
    /// Canonical per-primitive PBR material summary (`prim:{idx}` -> `{ base_color, metallic, roughness, emissive }`).
    pub materials: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SampledPoseTelemetry {
    pub seconds: f64,
    pub clip_name: Option<String>,
    pub has_deformers: bool,
    pub nodes: Vec<NodePoseTelemetry>,
}

/// A self-contained GLB. The binary chunk, including all textures, stays borrowed.
pub struct AnimatedGlb<'a> {
    glb: Glb<'a>,
    doc: Document,
}

impl<'a> AnimatedGlb<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let length = bytes.get(8..12).context("truncated GLB header")?;
        ensure!(
            length == u32::try_from(bytes.len())?.to_le_bytes(),
            "invalid GLB length"
        );
        let glb = Glb::from_slice(bytes)?;
        let doc = crate::gltf_input::resolve_sources(serde_json::from_slice(&glb.json)?)?;
        let bin = glb.bin.as_deref().context("missing embedded GLB buffer")?;
        ensure!(
            doc.buffers().len() == 1
                && doc.buffers().all(|b| {
                    matches!(b.source(), gltf::buffer::Source::Bin) && b.length() <= bin.len()
                }),
            "expected a single embedded buffer"
        );
        ensure!(
            doc.images().all(|image| match image.source() {
                gltf::image::Source::View { .. } => true,
                gltf::image::Source::Uri { uri, .. } => uri.starts_with("data:"),
            }),
            "external images must be embedded before sampling"
        );
        for animation in &doc.as_json().animations {
            for channel in &animation.channels {
                ensure!(
                    channel.target.node.value() < doc.nodes().len()
                        && matches!(
                            channel.target.path,
                            gltf::json::validation::Checked::Valid(_)
                        ),
                    "invalid animation target"
                );
            }
        }
        Ok(Self { glb, doc })
    }

    pub(crate) fn into_glb(self) -> Glb<'a> {
        self.glb
    }

    pub fn has_deformers(&self) -> bool {
        self.doc.skins().len() > 0
            || self
                .doc
                .meshes()
                .any(|m| m.primitives().any(|p| p.morph_targets().next().is_some()))
    }

    pub fn clips(&self) -> Vec<ClipInfo> {
        self.doc
            .animations()
            .map(|clip| ClipInfo {
                index: clip.index(),
                name: clip.name().map(str::to_owned),
                duration_s: clip
                    .samplers()
                    .filter_map(|s| s.input().max()?.get(0)?.as_f64().map(|t| t as f32))
                    .fold(0.0, f32::max),
                channels: clip.channels().count(),
            })
            .collect()
    }

    /// Freeze the authored node transforms (and rest morph/skin pose if deformed) without advancing any clip.
    pub fn rest_pose(mut self) -> Result<Vec<u8>> {
        if self.has_deformers() {
            let mut sampler = self.into_rest_sampler()?;
            let mut out = Vec::new();
            sampler.write_pose(0.0, &mut out)?;
            return Ok(out);
        }
        let mut root: Value = serde_json::from_slice(&self.glb.json)?;
        root.as_object_mut()
            .context("glTF object")?
            .remove("animations");
        if let Some(len) = trim_track_suffix(&self.doc, &mut root) {
            if let Some(Cow::Borrowed(bin)) = self.glb.bin {
                self.glb.bin = Some(Cow::Borrowed(&bin[..len]));
            }
        }
        self.glb.json = Cow::Owned(serde_json::to_vec(&root)?);
        Ok(self.glb.to_vec()?)
    }

    /// Build a sampler with zero animation tracks (evaluates rest pose + landmarks).
    pub fn into_rest_sampler(self) -> Result<Sampler<'a>> {
        self.build_sampler(None)
    }

    /// Decode a clip once for arbitrary, independent seeks in any order.
    pub fn into_sampler(self, index: usize) -> Result<Sampler<'a>> {
        ensure!(
            index < self.doc.animations().len(),
            "animation index out of range"
        );
        self.build_sampler(Some(index))
    }

    fn build_sampler(self, clip_index: Option<usize>) -> Result<Sampler<'a>> {
        let mut root: Value = serde_json::from_slice(&self.glb.json)?;
        root.as_object_mut()
            .context("invalid glTF root")?
            .remove("animations");
        let bin = self.glb.bin.as_deref().context("missing GLB data")?;

        let mut clip_name = None;
        let mut tracks = Vec::new();
        let mut morph_tracks = Vec::new();
        let mut targets = BTreeSet::new();

        if let Some(index) = clip_index {
            let clip = self
                .doc
                .animations()
                .nth(index)
                .context("animation index out of range")?;
            clip_name = clip.name().map(str::to_owned);
            for channel in clip.channels() {
                let node_idx = channel.target().node().index();
                match channel.target().property() {
                    Property::MorphTargetWeights => {
                        let target_count = self
                            .doc
                            .nodes()
                            .nth(node_idx)
                            .and_then(|n| n.mesh())
                            .and_then(|m| m.primitives().next())
                            .map(|p| p.morph_targets().count())
                            .unwrap_or(0);
                        ensure!(
                            target_count > 0,
                            "clip {index}, channel {}: weights target node {node_idx} has no morph targets",
                            channel.index()
                        );
                        ensure!(
                            targets.insert((node_idx, "weights")),
                            "duplicate weights property on node {node_idx}"
                        );
                        let mt = MorphTrack::read(&channel, bin, target_count)
                            .with_context(|| format!("clip {index}, channel {}", channel.index()))?;
                        morph_tracks.push(mt);
                    }
                    _ => {
                        let track = Track::read(&channel, bin)
                            .with_context(|| format!("clip {index}, channel {}", channel.index()))?;
                        ensure!(
                            root["nodes"][track.node].get("matrix").is_none(),
                            "animated node {} must use TRS, not a matrix",
                            track.node
                        );
                        ensure!(
                            targets.insert((track.node, track.path)),
                            "duplicate node property in animation"
                        );
                        tracks.push(track);
                    }
                }
            }
            ensure!(
                !tracks.is_empty() || !morph_tracks.is_empty(),
                "clip has no channels"
            );
        }

        let has_deformers = self.has_deformers();
        let scene_state = SceneEvalState::parse(&self.doc, bin, &root)?;

        let mut glb = self.glb;
        if !has_deformers {
            if let Some(len) = trim_track_suffix(&self.doc, &mut root) {
                if let Some(Cow::Borrowed(bytes)) = glb.bin {
                    glb.bin = Some(Cow::Borrowed(&bytes[..len]));
                }
            }
        }

        Ok(Sampler {
            glb,
            root,
            clip_name,
            tracks,
            morph_tracks,
            has_deformers,
            scene_state,
        })
    }
}

fn trim_track_suffix(doc: &Document, root: &mut Value) -> Option<usize> {
    let d = doc.as_json();
    if doc
        .extensions_used()
        .any(|e| !e.starts_with("KHR_materials_"))
        || d.accessors.iter().any(|a| a.sparse.is_some())
    {
        return None;
    }
    let tracks: BTreeSet<_> = doc
        .animations()
        .flat_map(|a| {
            a.samplers()
                .flat_map(|s| [s.input().index(), s.output().index()])
        })
        .collect();
    let first = d.accessors.len().checked_sub(tracks.len())?;
    let view = d.buffer_views.len().checked_sub(tracks.len())?;
    if first == 0 || view == 0 || tracks.first() != Some(&first) {
        return None;
    }
    for (i, a) in d.accessors.iter().enumerate() {
        let v = a.buffer_view?.value();
        if (i < first && v >= view) || (i >= first && v != view + (i - first)) {
            return None;
        }
    }
    for p in d.meshes.iter().flat_map(|m| &m.primitives) {
        if p.targets.is_some()
            || p.indices
                .iter()
                .chain(p.attributes.values())
                .any(|i| i.value() >= first)
        {
            return None;
        }
    }
    if d.images
        .iter()
        .any(|i| i.buffer_view.is_some_and(|v| v.value() >= view))
    {
        return None;
    }
    let cut = doc.views().nth(view)?.offset();
    if cut % 4 != 0
        || cut == 0
        || cut > doc.buffers().next()?.length()
        || doc
            .views()
            .take(view)
            .any(|v| v.offset().saturating_add(v.length()) > cut)
        || doc.views().skip(view).any(|v| v.offset() < cut)
    {
        return None;
    }
    root["accessors"].as_array_mut()?.truncate(first);
    root["bufferViews"].as_array_mut()?.truncate(view);
    root["buffers"][0]["byteLength"] = json!(cut);
    Some(cut)
}

#[derive(Clone)]
struct NodeRest {
    name: String,
    stable_id: String,
    parent: Option<usize>,
    children: Vec<usize>,
    matrix: Option<DMat4>,
    t: DVec3,
    r: DQuat,
    s: DVec3,
    mesh: Option<usize>,
    skin: Option<usize>,
    default_weights: Vec<f32>,
    vertex_remap_id: Option<String>,
}

#[derive(Clone)]
struct SkinData {
    joints: Vec<usize>,
    inverse_bind_matrices: Vec<DMat4>,
}

#[derive(Clone)]
struct MorphTargetData {
    positions: Option<Vec<Vec3>>,
    normals: Option<Vec<Vec3>>,
    tangents: Option<Vec<Vec3>>,
}

#[derive(Debug, Clone)]
pub struct EvaluatedPrimitiveUv {
    pub primitive_index: usize,
    pub material_name: String,
    pub material_has_texture: bool,
    pub tex_coord_set: u32,
    pub has_uvs: bool,
    pub verts: Vec<glam::DVec3>,
    pub uvs: Vec<glam::DVec2>,
    pub tris: Vec<[usize; 3]>,
}

#[derive(Debug, Clone)]
pub struct EvaluatedNodeMesh {
    pub node_index: usize,
    pub node_name: String,
    pub stable_node_id: String,
    pub world_matrix: [f32; 16],
    /// Exact double-precision world transform matrix (preserving full JSON `f64` TRS/matrix precision).
    pub world_matrix_f64: [f64; 16],
    /// Unrotated local-space vertices in `f64` for rigid (`!is_deformed`) meshes so pair comparisons
    /// can evaluate in a common rigid frame without parent-transform rounding noise.
    pub local_verts: Option<Vec<DVec3>>,
    /// Rotation- and translation-invariant 3x3 metric tensor `M^T M` of the upper-left world matrix
    /// (changes iff uniform/non-uniform scale or parent-scale+rotation shear alters surface metric).
    pub world_metric: [f64; 9],
    pub is_mirrored: bool,
    pub is_deformed: bool,
    /// True iff this node or any ancestor in the active hierarchy has an animated `scale` channel.
    pub has_scale_animation: bool,
    pub mesh: crate::mesh::TriMesh,
    pub uv_primitives: Vec<EvaluatedPrimitiveUv>,
    /// Diagnostics for non-triangle primitives (points/lines) or empty mesh primitives.
    pub unsupported_primitives: Vec<String>,
}

#[derive(Clone, Debug)]
struct UvUsage {
    tex_coord: u32,
    offset: [f64; 2],
    rotation: f64,
    scale: [f64; 2],
}

impl UvUsage {
    fn apply(&self, u: f64, v: f64) -> glam::DVec2 {
        let (s, c) = self.rotation.sin_cos();
        let us = u * self.scale[0];
        let vs = v * self.scale[1];
        glam::DVec2::new(
            us * c + vs * s + self.offset[0],
            -us * s + vs * c + self.offset[1],
        )
    }

    fn dedup_key(&self) -> (u32, [i64; 5]) {
        let q = |x: f64| (x * 1e6).round() as i64;
        (
            self.tex_coord,
            [
                q(self.offset[0]),
                q(self.offset[1]),
                q(self.rotation),
                q(self.scale[0]),
                q(self.scale[1]),
            ],
        )
    }
}

#[derive(Clone)]
struct PrimitiveRest {
    primitive_index: usize,
    positions: Vec<Vec3>,
    normals: Option<Vec<Vec3>>,
    tangents: Option<Vec<Vec4>>,
    uv_sets: BTreeMap<u32, Vec<[f32; 2]>>,
    required_uv_usages: Vec<UvUsage>,
    tris: Vec<[usize; 3]>,
    unsupported_reason: Option<String>,
    material_name: String,
    material_has_texture: bool,
    material_summary: Value,
    joints_0: Option<Vec<[u16; 4]>>,
    weights_0: Option<Vec<[f32; 4]>>,
    joints_1: Option<Vec<[u16; 4]>>,
    weights_1: Option<Vec<[f32; 4]>>,
    targets: Vec<MorphTargetData>,
}

#[derive(Clone)]
struct MeshRest {
    default_weights: Vec<f32>,
    primitives: Vec<PrimitiveRest>,
}

#[derive(Clone)]
struct SceneEvalState {
    roots: Vec<usize>,
    nodes: Vec<NodeRest>,
    skins: Vec<SkinData>,
    meshes: Vec<MeshRest>,
}

fn read_accessor_vec2_opt(acc: &gltf::Accessor<'_>, bin: &[u8]) -> Option<Vec<[f32; 2]>> {
    if acc.sparse().is_some() || acc.dimensions() != Dimensions::Vec2 {
        return None;
    }
    let elem_sz = match acc.data_type() {
        DataType::F32 => 8,
        DataType::U16 => 4,
        DataType::U8 => 2,
        _ => return None,
    };
    let view = acc.view()?;
    let stride = view.stride().unwrap_or(elem_sz);
    let base = view.offset() + acc.offset();
    if stride < elem_sz || (acc.count() > 0 && base + (acc.count() - 1) * stride + elem_sz > bin.len()) {
        return None;
    }
    let mut out = Vec::with_capacity(acc.count());
    for i in 0..acc.count() {
        let o = base + i * stride;
        let (u, v) = match acc.data_type() {
            DataType::F32 => (
                f32::from_le_bytes(bin[o..o + 4].try_into().ok()?),
                f32::from_le_bytes(bin[o + 4..o + 8].try_into().ok()?),
            ),
            DataType::U16 => {
                let u_raw = u16::from_le_bytes([bin[o], bin[o + 1]]) as f32;
                let v_raw = u16::from_le_bytes([bin[o + 2], bin[o + 3]]) as f32;
                if acc.normalized() {
                    (u_raw / 65535.0, v_raw / 65535.0)
                } else {
                    (u_raw, v_raw)
                }
            }
            DataType::U8 => {
                let u_raw = bin[o] as f32;
                let v_raw = bin[o + 1] as f32;
                if acc.normalized() {
                    (u_raw / 255.0, v_raw / 255.0)
                } else {
                    (u_raw, v_raw)
                }
            }
            _ => return None,
        };
        if !u.is_finite() || !v.is_finite() {
            return None;
        }
        out.push([u, v]);
    }
    Some(out)
}

fn read_primitive_tris(
    prim: &gltf::Primitive<'_>,
    vert_count: usize,
    bin: &[u8],
) -> (Vec<[usize; 3]>, Option<String>) {
    let mode = prim.mode();
    if !matches!(
        mode,
        gltf::mesh::Mode::Triangles | gltf::mesh::Mode::TriangleStrip | gltf::mesh::Mode::TriangleFan
    ) {
        return (
            Vec::new(),
            Some(format!("unsupported primitive topology mode {mode:?}")),
        );
    }
    if vert_count == 0 {
        return (Vec::new(), Some("primitive has 0 vertices".to_string()));
    }
    let mut flat: Vec<usize> = Vec::new();
    if let Some(acc) = prim.indices() {
        if let Some(view) = acc.view() {
            let base = view.offset() + acc.offset();
            let elem_sz = match acc.data_type() {
                DataType::U8 => 1,
                DataType::U16 => 2,
                DataType::U32 => 4,
                _ => 0,
            };
            if elem_sz > 0 {
                let stride = view.stride().unwrap_or(elem_sz);
                for i in 0..acc.count() {
                    let o = base + i * stride;
                    if o + elem_sz > bin.len() {
                        break;
                    }
                    let idx = match acc.data_type() {
                        DataType::U8 => bin[o] as usize,
                        DataType::U16 => u16::from_le_bytes([bin[o], bin[o + 1]]) as usize,
                        DataType::U32 => {
                            u32::from_le_bytes([bin[o], bin[o + 1], bin[o + 2], bin[o + 3]]) as usize
                        }
                        _ => 0,
                    };
                    flat.push(idx);
                }
            }
        }
    } else {
        flat.extend(0..vert_count);
    }

    let mut tris = Vec::new();
    match mode {
        gltf::mesh::Mode::Triangles => {
            for c in flat.chunks_exact(3) {
                if c[0] < vert_count && c[1] < vert_count && c[2] < vert_count {
                    tris.push([c[0], c[1], c[2]]);
                }
            }
        }
        gltf::mesh::Mode::TriangleStrip => {
            if flat.len() >= 3 {
                for i in 0..(flat.len() - 2) {
                    let (a, b, c) = if i % 2 == 0 {
                        (flat[i], flat[i + 1], flat[i + 2])
                    } else {
                        (flat[i + 1], flat[i], flat[i + 2])
                    };
                    if a != b && b != c && a != c && a < vert_count && b < vert_count && c < vert_count {
                        tris.push([a, b, c]);
                    }
                }
            }
        }
        gltf::mesh::Mode::TriangleFan => {
            if flat.len() >= 3 {
                let v0 = flat[0];
                for i in 1..(flat.len() - 1) {
                    let (b, c) = (flat[i], flat[i + 1]);
                    if v0 != b && b != c && v0 != c && v0 < vert_count && b < vert_count && c < vert_count {
                        tris.push([v0, b, c]);
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    let reason = if tris.is_empty() {
        Some(format!("primitive ({mode:?}) produced 0 valid triangles"))
    } else {
        None
    };
    (tris, reason)
}

fn read_accessor_vec3(acc: &gltf::Accessor<'_>, bin: &[u8]) -> Result<Vec<Vec3>> {
    ensure!(
        acc.sparse().is_none(),
        "sparse accessor {} is unsupported for deformation",
        acc.index()
    );
    ensure!(
        acc.data_type() == DataType::F32 && acc.dimensions() == Dimensions::Vec3,
        "accessor {} must be F32 VEC3",
        acc.index()
    );
    let view = acc.view().context("missing buffer view")?;
    let stride = view.stride().unwrap_or(12);
    let base = view.offset() + acc.offset();
    ensure!(
        stride >= 12
            && (acc.count() == 0 || base + (acc.count() - 1) * stride + 12 <= bin.len()),
        "accessor {} out of bounds",
        acc.index()
    );
    let mut out = Vec::with_capacity(acc.count());
    for i in 0..acc.count() {
        let o = base + i * stride;
        let x = f32::from_le_bytes(bin[o..o + 4].try_into().unwrap());
        let y = f32::from_le_bytes(bin[o + 4..o + 8].try_into().unwrap());
        let z = f32::from_le_bytes(bin[o + 8..o + 12].try_into().unwrap());
        let v = Vec3::new(x, y, z);
        ensure!(v.is_finite(), "non-finite vec3 in accessor {}", acc.index());
        out.push(v);
    }
    Ok(out)
}

fn read_accessor_vec4(acc: &gltf::Accessor<'_>, bin: &[u8]) -> Result<Vec<Vec4>> {
    ensure!(
        acc.sparse().is_none(),
        "sparse accessor {} is unsupported for deformation",
        acc.index()
    );
    ensure!(
        acc.data_type() == DataType::F32 && acc.dimensions() == Dimensions::Vec4,
        "accessor {} must be F32 VEC4",
        acc.index()
    );
    let view = acc.view().context("missing buffer view")?;
    let stride = view.stride().unwrap_or(16);
    let base = view.offset() + acc.offset();
    ensure!(
        stride >= 16
            && (acc.count() == 0 || base + (acc.count() - 1) * stride + 16 <= bin.len()),
        "accessor {} out of bounds",
        acc.index()
    );
    let mut out = Vec::with_capacity(acc.count());
    for i in 0..acc.count() {
        let o = base + i * stride;
        let x = f32::from_le_bytes(bin[o..o + 4].try_into().unwrap());
        let y = f32::from_le_bytes(bin[o + 4..o + 8].try_into().unwrap());
        let z = f32::from_le_bytes(bin[o + 8..o + 12].try_into().unwrap());
        let w = f32::from_le_bytes(bin[o + 12..o + 16].try_into().unwrap());
        let v = Vec4::new(x, y, z, w);
        ensure!(v.is_finite(), "non-finite vec4 in accessor {}", acc.index());
        out.push(v);
    }
    Ok(out)
}

fn read_accessor_joints(acc: &gltf::Accessor<'_>, bin: &[u8]) -> Result<Vec<[u16; 4]>> {
    ensure!(
        acc.sparse().is_none(),
        "sparse JOINTS accessor {} is unsupported",
        acc.index()
    );
    ensure!(
        acc.dimensions() == Dimensions::Vec4,
        "JOINTS accessor {} must be VEC4",
        acc.index()
    );
    let view = acc.view().context("missing JOINTS buffer view")?;
    let elem_sz = match acc.data_type() {
        DataType::U8 => 4,
        DataType::U16 => 8,
        other => bail!("unsupported JOINTS component type {other:?}"),
    };
    let stride = view.stride().unwrap_or(elem_sz);
    let base = view.offset() + acc.offset();
    ensure!(
        stride >= elem_sz
            && (acc.count() == 0 || base + (acc.count() - 1) * stride + elem_sz <= bin.len()),
        "JOINTS accessor {} out of bounds",
        acc.index()
    );
    let mut out = Vec::with_capacity(acc.count());
    for i in 0..acc.count() {
        let o = base + i * stride;
        let j = match acc.data_type() {
            DataType::U8 => [
                bin[o] as u16,
                bin[o + 1] as u16,
                bin[o + 2] as u16,
                bin[o + 3] as u16,
            ],
            DataType::U16 => [
                u16::from_le_bytes(bin[o..o + 2].try_into().unwrap()),
                u16::from_le_bytes(bin[o + 2..o + 4].try_into().unwrap()),
                u16::from_le_bytes(bin[o + 4..o + 6].try_into().unwrap()),
                u16::from_le_bytes(bin[o + 6..o + 8].try_into().unwrap()),
            ],
            _ => unreachable!(),
        };
        out.push(j);
    }
    Ok(out)
}

fn read_accessor_weights(acc: &gltf::Accessor<'_>, bin: &[u8]) -> Result<Vec<[f32; 4]>> {
    ensure!(
        acc.sparse().is_none(),
        "sparse WEIGHTS accessor {} is unsupported",
        acc.index()
    );
    ensure!(
        acc.dimensions() == Dimensions::Vec4,
        "WEIGHTS accessor {} must be VEC4",
        acc.index()
    );
    let view = acc.view().context("missing WEIGHTS buffer view")?;
    let elem_sz = match acc.data_type() {
        DataType::F32 => 16,
        DataType::U8 => 4,
        DataType::U16 => 8,
        other => bail!("unsupported WEIGHTS component type {other:?}"),
    };
    let stride = view.stride().unwrap_or(elem_sz);
    let base = view.offset() + acc.offset();
    ensure!(
        stride >= elem_sz
            && (acc.count() == 0 || base + (acc.count() - 1) * stride + elem_sz <= bin.len()),
        "WEIGHTS accessor {} out of bounds",
        acc.index()
    );
    let mut out = Vec::with_capacity(acc.count());
    for i in 0..acc.count() {
        let o = base + i * stride;
        let w = match acc.data_type() {
            DataType::F32 => [
                f32::from_le_bytes(bin[o..o + 4].try_into().unwrap()),
                f32::from_le_bytes(bin[o + 4..o + 8].try_into().unwrap()),
                f32::from_le_bytes(bin[o + 8..o + 12].try_into().unwrap()),
                f32::from_le_bytes(bin[o + 12..o + 16].try_into().unwrap()),
            ],
            DataType::U8 => [
                bin[o] as f32 / 255.0,
                bin[o + 1] as f32 / 255.0,
                bin[o + 2] as f32 / 255.0,
                bin[o + 3] as f32 / 255.0,
            ],
            DataType::U16 => [
                u16::from_le_bytes(bin[o..o + 2].try_into().unwrap()) as f32 / 65535.0,
                u16::from_le_bytes(bin[o + 2..o + 4].try_into().unwrap()) as f32 / 65535.0,
                u16::from_le_bytes(bin[o + 4..o + 6].try_into().unwrap()) as f32 / 65535.0,
                u16::from_le_bytes(bin[o + 6..o + 8].try_into().unwrap()) as f32 / 65535.0,
            ],
            _ => unreachable!(),
        };
        ensure!(w.iter().all(|v| v.is_finite()), "non-finite skin weight");
        out.push(w);
    }
    Ok(out)
}

fn read_accessor_mat4(acc: &gltf::Accessor<'_>, bin: &[u8]) -> Result<Vec<Mat4>> {
    ensure!(
        acc.sparse().is_none(),
        "sparse IBM accessor {} is unsupported",
        acc.index()
    );
    ensure!(
        acc.data_type() == DataType::F32 && acc.dimensions() == Dimensions::Mat4,
        "inverseBindMatrices accessor {} must be F32 MAT4",
        acc.index()
    );
    let view = acc.view().context("missing IBM buffer view")?;
    let stride = view.stride().unwrap_or(64);
    let base = view.offset() + acc.offset();
    ensure!(
        stride >= 64
            && (acc.count() == 0 || base + (acc.count() - 1) * stride + 64 <= bin.len()),
        "IBM accessor {} out of bounds",
        acc.index()
    );
    let mut out = Vec::with_capacity(acc.count());
    for i in 0..acc.count() {
        let o = base + i * stride;
        let mut arr = [0.0f32; 16];
        for k in 0..16 {
            arr[k] = f32::from_le_bytes(bin[o + k * 4..o + k * 4 + 4].try_into().unwrap());
        }
        let m = Mat4::from_cols_array(&arr);
        ensure!(m.is_finite(), "non-finite inverseBindMatrix");
        out.push(m);
    }
    Ok(out)
}

impl SceneEvalState {
    fn parse(doc: &Document, bin: &[u8], root: &Value) -> Result<Self> {
        let node_count = doc.nodes().len();
        let mut parent_of = vec![None; node_count];
        for n in doc.nodes() {
            for ch in n.children() {
                parent_of[ch.index()] = Some(n.index());
            }
        }
        let roots: Vec<usize> = if let Some(sc) = doc.default_scene().or_else(|| doc.scenes().next())
        {
            sc.nodes().map(|n| n.index()).collect()
        } else {
            (0..node_count).filter(|&i| parent_of[i].is_none()).collect()
        };

        let mut nodes = Vec::with_capacity(node_count);
        for n in doc.nodes() {
            let ni = n.index();
            let name = n
                .name()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("node_{ni}"));
            let raw_node = &root["nodes"][ni];
            let stable_id = raw_node
                .get("extras")
                .and_then(|e| {
                    e.get("blueDraftPlacementId")
                        .or_else(|| e.get("bluedraft_node_id"))
                        .and_then(Value::as_str)
                })
                .map(str::to_owned)
                .unwrap_or_else(|| format!("node:{ni}/{name}"));
            let vertex_remap_id = raw_node
                .get("extras")
                .and_then(|e| e.get("bluedraft_vertex_remap_id").and_then(Value::as_str))
                .map(str::to_owned);
            let json_f64_arr = |key: &str, len: usize| -> Option<Vec<f64>> {
                let arr = raw_node.get(key)?.as_array()?;
                if arr.len() != len {
                    return None;
                }
                let mut out = Vec::with_capacity(len);
                for v in arr {
                    out.push(v.as_f64()?);
                }
                Some(out)
            };
            let (matrix, t, r, s) = if let Some(mv) = json_f64_arr("matrix", 16) {
                let mut arr = [0.0f64; 16];
                arr.copy_from_slice(&mv);
                let m = DMat4::from_cols_array(&arr);
                let (sv, rv, tv) = m.to_scale_rotation_translation();
                (Some(m), tv, rv, sv)
            } else {
                match n.transform() {
                    gltf::scene::Transform::Matrix { matrix } => {
                        let m32 = Mat4::from_cols_array_2d(&matrix);
                        let m = DMat4::from_cols_array(&m32.to_cols_array().map(|x| x as f64));
                        let (sv, rv, tv) = m.to_scale_rotation_translation();
                        (Some(m), tv, rv, sv)
                    }
                    gltf::scene::Transform::Decomposed {
                        translation,
                        rotation,
                        scale,
                    } => {
                        let tv = json_f64_arr("translation", 3)
                            .map(|a| DVec3::new(a[0], a[1], a[2]))
                            .unwrap_or_else(|| {
                                DVec3::new(
                                    translation[0] as f64,
                                    translation[1] as f64,
                                    translation[2] as f64,
                                )
                            });
                        let rv = json_f64_arr("rotation", 4)
                            .map(|a| DQuat::from_xyzw(a[0], a[1], a[2], a[3]).normalize())
                            .unwrap_or_else(|| {
                                DQuat::from_xyzw(
                                    rotation[0] as f64,
                                    rotation[1] as f64,
                                    rotation[2] as f64,
                                    rotation[3] as f64,
                                )
                                .normalize()
                            });
                        let sv = json_f64_arr("scale", 3)
                            .map(|a| DVec3::new(a[0], a[1], a[2]))
                            .unwrap_or_else(|| {
                                DVec3::new(scale[0] as f64, scale[1] as f64, scale[2] as f64)
                            });
                        (None, tv, rv, sv)
                    }
                }
            };
            let default_weights = n.weights().map(|w| w.to_vec()).unwrap_or_default();
            nodes.push(NodeRest {
                name,
                stable_id,
                parent: parent_of[ni],
                children: n.children().map(|c| c.index()).collect(),
                matrix,
                t,
                r,
                s,
                mesh: n.mesh().map(|m| m.index()),
                skin: n.skin().map(|sk| sk.index()),
                default_weights,
                vertex_remap_id,
            });
        }

        let mut skins = Vec::with_capacity(doc.skins().len());
        for sk in doc.skins() {
            let joints: Vec<usize> = sk.joints().map(|j| j.index()).collect();
            for &ji in &joints {
                ensure!(
                    ji < node_count,
                    "skin {} references out-of-range joint node {ji}",
                    sk.index()
                );
            }
            let inverse_bind_matrices = if let Some(acc) = sk.inverse_bind_matrices() {
                let ibms = read_accessor_mat4(&acc, bin)?;
                ensure!(
                    ibms.len() == joints.len(),
                    "skin {} inverseBindMatrices count {} != joints count {}",
                    sk.index(),
                    ibms.len(),
                    joints.len()
                );
                ibms.into_iter()
                    .map(|m| DMat4::from_cols_array(&m.to_cols_array().map(|x| x as f64)))
                    .collect()
            } else {
                vec![DMat4::IDENTITY; joints.len()]
            };
            skins.push(SkinData {
                joints,
                inverse_bind_matrices,
            });
        }

        let mut meshes = Vec::with_capacity(doc.meshes().len());
        for m in doc.meshes() {
            let default_weights = m.weights().map(|w| w.to_vec()).unwrap_or_default();
            let mut primitives = Vec::new();
            for (prim_idx, p) in m.primitives().enumerate() {
                let has_skin_attr = p.get(&gltf::Semantic::Joints(0)).is_some();
                let has_morphs = p.morph_targets().next().is_some();
                if has_skin_attr || has_morphs {
                    ensure!(
                        p.mode() == gltf::mesh::Mode::Triangles,
                        "deformed primitive in mesh {} must use TRIANGLES mode",
                        m.index()
                    );
                }
                let positions = match p.get(&gltf::Semantic::Positions) {
                    Some(acc) => read_accessor_vec3(&acc, bin)?,
                    None => Vec::new(),
                };
                let normals = match p.get(&gltf::Semantic::Normals) {
                    Some(acc) => Some(read_accessor_vec3(&acc, bin)?),
                    None => None,
                };
                let tangents = match p.get(&gltf::Semantic::Tangents) {
                    Some(acc) => Some(read_accessor_vec4(&acc, bin)?),
                    None => None,
                };
                let (tris, unsupported_reason) = read_primitive_tris(&p, positions.len(), bin);
                let mat = p.material();
                let material_name = mat
                    .name()
                    .map(str::to_owned)
                    .unwrap_or_else(|| {
                        mat.index()
                            .map(|i| format!("mat_{i}"))
                            .unwrap_or_else(|| "default".to_string())
                    });
                let pbr = mat.pbr_metallic_roughness();
                // Resolve effective texture-coordinate sets and KHR_texture_transform overrides
                // from raw glTF material JSON across all PBR & extension texture slots.
                let mut uv_usages_map: BTreeMap<(u32, [i64; 5]), UvUsage> = BTreeMap::new();
                let mut record_tex_info = |info: &Value| {
                    let Some(obj) = info.as_object() else { return };
                    if obj.get("index").and_then(Value::as_u64).is_none() {
                        return;
                    }
                    let base_tc = obj
                        .get("texCoord")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as u32;
                    let kt = obj
                        .get("extensions")
                        .and_then(|e| e.get("KHR_texture_transform"))
                        .and_then(Value::as_object);
                    let tex_coord = kt
                        .and_then(|k| k.get("texCoord").and_then(Value::as_u64))
                        .map(|v| v as u32)
                        .unwrap_or(base_tc);
                    let offset = kt
                        .and_then(|k| k.get("offset").and_then(Value::as_array))
                        .filter(|a| a.len() >= 2)
                        .map(|a| [a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0)])
                        .unwrap_or([0.0, 0.0]);
                    let rotation = kt
                        .and_then(|k| k.get("rotation").and_then(Value::as_f64))
                        .unwrap_or(0.0);
                    let scale = kt
                        .and_then(|k| k.get("scale").and_then(Value::as_array))
                        .filter(|a| a.len() >= 2)
                        .map(|a| [a[0].as_f64().unwrap_or(1.0), a[1].as_f64().unwrap_or(1.0)])
                        .unwrap_or([1.0, 1.0]);
                    let usage = UvUsage {
                        tex_coord,
                        offset,
                        rotation,
                        scale,
                    };
                    uv_usages_map.insert(usage.dedup_key(), usage);
                };
                if let Some(mat_idx) = mat.index() {
                    if let Some(raw_mat) = root.get("materials").and_then(|m| m.get(mat_idx)) {
                        if let Some(raw_pbr) = raw_mat.get("pbrMetallicRoughness") {
                            if let Some(v) = raw_pbr.get("baseColorTexture") {
                                record_tex_info(v);
                            }
                            if let Some(v) = raw_pbr.get("metallicRoughnessTexture") {
                                record_tex_info(v);
                            }
                        }
                        for key in ["normalTexture", "occlusionTexture", "emissiveTexture"] {
                            if let Some(v) = raw_mat.get(key) {
                                record_tex_info(v);
                            }
                        }
                        if let Some(exts) = raw_mat.get("extensions").and_then(Value::as_object) {
                            for ext_val in exts.values() {
                                if let Some(ext_obj) = ext_val.as_object() {
                                    for sub in ext_obj.values() {
                                        record_tex_info(sub);
                                    }
                                }
                            }
                        }
                    }
                }
                // Fallback to parsed gltf-crate texture slots if raw material JSON was absent.
                if uv_usages_map.is_empty() {
                    for tc in [
                        pbr.base_color_texture().map(|i| i.tex_coord()),
                        pbr.metallic_roughness_texture().map(|i| i.tex_coord()),
                        mat.normal_texture().map(|i| i.tex_coord()),
                        mat.occlusion_texture().map(|i| i.tex_coord()),
                        mat.emissive_texture().map(|i| i.tex_coord()),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        let u = UvUsage {
                            tex_coord: tc,
                            offset: [0.0, 0.0],
                            rotation: 0.0,
                            scale: [1.0, 1.0],
                        };
                        uv_usages_map.insert(u.dedup_key(), u);
                    }
                }
                let material_has_texture = !uv_usages_map.is_empty();
                let required_uv_usages: Vec<UvUsage> = uv_usages_map.into_values().collect();
                let bc = pbr.base_color_factor();
                let em = mat.emissive_factor();
                let material_summary = serde_json::json!({
                    "base_color": [bc[0] as f64, bc[1] as f64, bc[2] as f64, bc[3] as f64],
                    "metallic": pbr.metallic_factor() as f64,
                    "roughness": pbr.roughness_factor() as f64,
                    "emissive": [em[0] as f64, em[1] as f64, em[2] as f64],
                });
                let mut uv_sets = BTreeMap::new();
                for (sem, acc) in p.attributes() {
                    if let gltf::Semantic::TexCoords(set_idx) = sem {
                        if let Some(data) = read_accessor_vec2_opt(&acc, bin) {
                            uv_sets.insert(set_idx, data);
                        }
                    }
                }
                let joints_0 = match p.get(&gltf::Semantic::Joints(0)) {
                    Some(acc) => Some(read_accessor_joints(&acc, bin)?),
                    None => None,
                };
                let weights_0 = match p.get(&gltf::Semantic::Weights(0)) {
                    Some(acc) => Some(read_accessor_weights(&acc, bin)?),
                    None => None,
                };
                let joints_1 = match p.get(&gltf::Semantic::Joints(1)) {
                    Some(acc) => Some(read_accessor_joints(&acc, bin)?),
                    None => None,
                };
                let weights_1 = match p.get(&gltf::Semantic::Weights(1)) {
                    Some(acc) => Some(read_accessor_weights(&acc, bin)?),
                    None => None,
                };
                if joints_0.is_some() != weights_0.is_some() {
                    bail!(
                        "mesh {} primitive has mismatched JOINTS_0 / WEIGHTS_0 attributes",
                        m.index()
                    );
                }
                if joints_1.is_some() != weights_1.is_some() {
                    bail!(
                        "mesh {} primitive has mismatched JOINTS_1 / WEIGHTS_1 attributes",
                        m.index()
                    );
                }
                let mut targets = Vec::new();
                for tgt in p.morph_targets() {
                    let tp = match tgt.positions() {
                        Some(acc) => Some(read_accessor_vec3(&acc, bin)?),
                        None => None,
                    };
                    let tn = match tgt.normals() {
                        Some(acc) => Some(read_accessor_vec3(&acc, bin)?),
                        None => None,
                    };
                    let tt = match tgt.tangents() {
                        Some(acc) => Some(read_accessor_vec3(&acc, bin)?),
                        None => None,
                    };
                    targets.push(MorphTargetData {
                        positions: tp,
                        normals: tn,
                        tangents: tt,
                    });
                }
                primitives.push(PrimitiveRest {
                    primitive_index: prim_idx,
                    positions,
                    normals,
                    tangents,
                    uv_sets,
                    required_uv_usages,
                    tris,
                    unsupported_reason,
                    material_name,
                    material_has_texture,
                    material_summary,
                    joints_0,
                    weights_0,
                    joints_1,
                    weights_1,
                    targets,
                });
            }
            meshes.push(MeshRest {
                default_weights,
                primitives,
            });
        }

        Ok(Self {
            roots,
            nodes,
            skins,
            meshes,
        })
    }

    fn evaluate_worlds(
        &self,
        t_arr: &[DVec3],
        r_arr: &[DQuat],
        s_arr: &[DVec3],
    ) -> Vec<DMat4> {
        let mut locals = Vec::with_capacity(self.nodes.len());
        for (i, n) in self.nodes.iter().enumerate() {
            if let Some(m) = n.matrix {
                locals.push(m);
            } else {
                locals.push(DMat4::from_scale_rotation_translation(
                    s_arr[i], r_arr[i], t_arr[i],
                ));
            }
        }
        let mut worlds = vec![DMat4::IDENTITY; self.nodes.len()];
        let mut visited = vec![false; self.nodes.len()];
        fn visit(
            ni: usize,
            parent: DMat4,
            nodes: &[NodeRest],
            locals: &[DMat4],
            worlds: &mut [DMat4],
            visited: &mut [bool],
        ) {
            if visited[ni] {
                return;
            }
            visited[ni] = true;
            let wm = parent * locals[ni];
            worlds[ni] = wm;
            for &ci in &nodes[ni].children {
                if ci < nodes.len() {
                    visit(ci, wm, nodes, locals, worlds, visited);
                }
            }
        }
        for &ri in &self.roots {
            if ri < self.nodes.len() {
                visit(ri, DMat4::IDENTITY, &self.nodes, &locals, &mut worlds, &mut visited);
            }
        }
        for ni in 0..self.nodes.len() {
            if !visited[ni] && self.nodes[ni].parent.is_none() {
                visit(ni, DMat4::IDENTITY, &self.nodes, &locals, &mut worlds, &mut visited);
            }
        }
        worlds
    }

    /// Deform one primitive for `node_idx` at evaluated `worlds` + `morph_weights`.
    /// Order strictly follows glTF 2.0: morph targets FIRST (§3.7.2.1), linear-blend skinning SECOND (§3.7.3.2).
    /// Returns `(local_positions_f32, local_normals, local_tangents, world_positions_f64)`.
    fn deform_primitive(
        &self,
        node_idx: usize,
        prim: &PrimitiveRest,
        worlds: &[DMat4],
        morph_weights: &[f32],
    ) -> Result<(Vec<Vec3>, Option<Vec<Vec3>>, Option<Vec<Vec4>>, Vec<DVec3>)> {
        let n_verts = prim.positions.len();
        let mut pos = prim.positions.clone();
        let mut norm = prim.normals.clone();
        let mut tang = prim.tangents.clone();

        // Step 1: Morph target displacement (glTF 2.0 §3.7.2.1)
        for (ti, tgt) in prim.targets.iter().enumerate() {
            let w = morph_weights.get(ti).copied().unwrap_or(0.0);
            if w.abs() <= 1e-8 {
                continue;
            }
            if let Some(ref dp) = tgt.positions {
                ensure!(dp.len() == n_verts, "morph target {ti} POSITION length mismatch");
                for v in 0..n_verts {
                    pos[v] += dp[v] * w;
                }
            }
            if let (Some(ref mut nr), Some(ref dn)) = (&mut norm, &tgt.normals) {
                ensure!(dn.len() == n_verts, "morph target {ti} NORMAL length mismatch");
                for v in 0..n_verts {
                    nr[v] += dn[v] * w;
                }
            }
            if let (Some(ref mut tg), Some(ref dt)) = (&mut tang, &tgt.tangents) {
                ensure!(dt.len() == n_verts, "morph target {ti} TANGENT length mismatch");
                for v in 0..n_verts {
                    let d = dt[v] * w;
                    tg[v] = Vec4::new(tg[v].x + d.x, tg[v].y + d.y, tg[v].z + d.z, tg[v].w);
                }
            }
        }
        if let Some(ref mut nr) = norm {
            for n in nr.iter_mut() {
                let len = n.length();
                if len > 1e-8 {
                    *n /= len;
                }
            }
        }

        let node = &self.nodes[node_idx];
        let node_world = worlds[node_idx];

        // Step 2: Linear-blend skinning (glTF 2.0 §3.7.3.2)
        if let Some(skin_idx) = node.skin {
            let skin = self
                .skins
                .get(skin_idx)
                .with_context(|| format!("node {node_idx} references missing skin {skin_idx}"))?;
            let Some(ref j0) = prim.joints_0 else {
                bail!("skinned node {node_idx} primitive missing JOINTS_0");
            };
            let Some(ref w0) = prim.weights_0 else {
                bail!("skinned node {node_idx} primitive missing WEIGHTS_0");
            };
            ensure!(
                j0.len() == n_verts && w0.len() == n_verts,
                "skin attribute length mismatch on node {node_idx}"
            );
            let det = node_world.determinant();
            ensure!(
                det.is_finite() && det.abs() > 1e-12,
                "skinned mesh node {node_idx} has singular world transform"
            );
            let inv_node_world = node_world.inverse();

            let joint_world_mats: Vec<DMat4> = skin
                .joints
                .iter()
                .zip(skin.inverse_bind_matrices.iter())
                .map(|(&jn, &ibm)| worlds[jn] * ibm)
                .collect();
            let joint_local_mats: Vec<DMat4> = joint_world_mats
                .iter()
                .map(|&jw| inv_node_world * jw)
                .collect();

            let mut world_pos: Vec<DVec3> = Vec::with_capacity(n_verts);
            for v in 0..n_verts {
                let mut sum_w = 0.0f64;
                let mut local_m = DMat4::ZERO;
                let mut world_m = DMat4::ZERO;
                for k in 0..4 {
                    let w = w0[v][k] as f64;
                    if w.abs() <= 1e-8 {
                        continue;
                    }
                    let ji = j0[v][k] as usize;
                    ensure!(
                        ji < joint_local_mats.len(),
                        "JOINTS_0 index {ji} out of skin range {}",
                        joint_local_mats.len()
                    );
                    sum_w += w;
                    local_m += joint_local_mats[ji] * w;
                    world_m += joint_world_mats[ji] * w;
                }
                if let (Some(ref j1), Some(ref w1)) = (&prim.joints_1, &prim.weights_1) {
                    for k in 0..4 {
                        let w = w1[v][k] as f64;
                        if w.abs() <= 1e-8 {
                            continue;
                        }
                        let ji = j1[v][k] as usize;
                        ensure!(
                            ji < joint_local_mats.len(),
                            "JOINTS_1 index {ji} out of skin range {}",
                            joint_local_mats.len()
                        );
                        sum_w += w;
                        local_m += joint_local_mats[ji] * w;
                        world_m += joint_world_mats[ji] * w;
                    }
                }
                if sum_w > 1e-6 {
                    let inv_s = 1.0 / sum_w;
                    local_m *= inv_s;
                    world_m *= inv_s;
                } else {
                    local_m = DMat4::IDENTITY;
                    world_m = node_world;
                }
                let p_src = pos[v].as_dvec3();
                pos[v] = local_m.transform_point3(p_src).as_vec3();
                world_pos.push(world_m.transform_point3(p_src));

                let m3 = DMat3::from_mat4(local_m);
                let nmat = if m3.determinant().abs() > 1e-10 {
                    m3.inverse().transpose()
                } else {
                    m3
                };
                if let Some(ref mut nr) = norm {
                    let n_out = nmat * nr[v].as_dvec3();
                    let len = n_out.length();
                    nr[v] = if len > 1e-8 { (n_out / len).as_vec3() } else { nr[v] };
                }
                if let Some(ref mut tg) = tang {
                    let t_dir = m3 * tg[v].truncate().as_dvec3();
                    let len = t_dir.length();
                    let u = if len > 1e-8 { (t_dir / len).as_vec3() } else { tg[v].truncate() };
                    tg[v] = Vec4::new(u.x, u.y, u.z, tg[v].w);
                }
            }
            return Ok((pos, norm, tang, world_pos));
        }

        let world_pos: Vec<DVec3> = pos
            .iter()
            .map(|&p| node_world.transform_point3(p.as_dvec3()))
            .collect();
        Ok((pos, norm, tang, world_pos))
    }
}

pub struct Sampler<'a> {
    glb: Glb<'a>,
    root: Value,
    clip_name: Option<String>,
    tracks: Vec<Track>,
    morph_tracks: Vec<MorphTrack>,
    has_deformers: bool,
    scene_state: SceneEvalState,
}

impl Sampler<'_> {
    pub fn has_deformers(&self) -> bool {
        self.has_deformers
    }

    pub fn clip_name(&self) -> Option<&str> {
        self.clip_name.as_deref()
    }

    fn eval_node_state(
        &self,
        seconds: f64,
    ) -> Result<(Vec<DVec3>, Vec<DQuat>, Vec<DVec3>, BTreeMap<usize, Vec<f32>>)> {
        ensure!(
            (0.0..=f32::MAX as f64).contains(&seconds),
            "invalid time in seconds"
        );
        let t_f32 = seconds as f32;
        let mut t_arr: Vec<DVec3> = self.scene_state.nodes.iter().map(|n| n.t).collect();
        let mut r_arr: Vec<DQuat> = self.scene_state.nodes.iter().map(|n| n.r).collect();
        let mut s_arr: Vec<DVec3> = self.scene_state.nodes.iter().map(|n| n.s).collect();
        for track in &self.tracks {
            let v = track.at_vec4(t_f32)?;
            match track.path {
                "translation" => t_arr[track.node] = v.truncate().as_dvec3(),
                "rotation" => {
                    r_arr[track.node] =
                        DQuat::from_xyzw(v.x as f64, v.y as f64, v.z as f64, v.w as f64).normalize()
                }
                "scale" => s_arr[track.node] = v.truncate().as_dvec3(),
                _ => {}
            }
        }
        let mut morph_map = BTreeMap::new();
        for mt in &self.morph_tracks {
            morph_map.insert(mt.node, mt.at(t_f32)?);
        }
        Ok((t_arr, r_arr, s_arr, morph_map))
    }

    /// Evaluate exact world-space poses, AABBs, and deformed vertex landmarks for active-scene nodes at `seconds`.
    pub fn sample_world_telemetry(&self, seconds: f64) -> Result<SampledPoseTelemetry> {
        let active_nodes = self.active_scene_node_flags();
        let (t_arr, r_arr, s_arr, morph_map) = self.eval_node_state(seconds)?;
        let worlds = self.scene_state.evaluate_worlds(&t_arr, &r_arr, &s_arr);

        let mut out_nodes = Vec::with_capacity(self.scene_state.nodes.len());
        for (ni, node) in self.scene_state.nodes.iter().enumerate() {
            if !active_nodes.get(ni).copied().unwrap_or(false) {
                continue;
            }
            let wm = worlds[ni];
            let (ws, wr, wt) = wm.to_scale_rotation_translation();
            let mesh_weights = node
                .mesh
                .and_then(|mi| self.scene_state.meshes.get(mi))
                .map(|m| m.default_weights.clone())
                .unwrap_or_default();
            let active_weights = morph_map
                .get(&ni)
                .cloned()
                .or_else(|| (!node.default_weights.is_empty()).then(|| node.default_weights.clone()))
                .unwrap_or(mesh_weights);
            let joint_count = node
                .skin
                .and_then(|si| self.scene_state.skins.get(si))
                .map(|s| s.joints.len())
                .unwrap_or(0);
            let mut has_morphs = false;
            let mut bmin = DVec3::splat(f64::INFINITY);
            let mut bmax = DVec3::splat(f64::NEG_INFINITY);
            let mut sum_p = DVec3::ZERO;
            let mut all_world_pts: Vec<DVec3> = Vec::new();
            let mut materials: BTreeMap<String, Value> = BTreeMap::new();

            if let Some(mi) = node.mesh {
                if let Some(mesh) = self.scene_state.meshes.get(mi) {
                    for prim in &mesh.primitives {
                        materials.insert(
                            format!("prim:{}", prim.primitive_index),
                            prim.material_summary.clone(),
                        );
                        if !prim.targets.is_empty() {
                            has_morphs = true;
                        }
                        if prim.positions.is_empty() {
                            continue;
                        }
                        let (_, _, _, wpos) = self.scene_state.deform_primitive(
                            ni,
                            prim,
                            &worlds,
                            &active_weights,
                        )?;
                        for p in wpos {
                            bmin = bmin.min(p);
                            bmax = bmax.max(p);
                            sum_p += p;
                            all_world_pts.push(p);
                        }
                    }
                }
            }

            let count_p = all_world_pts.len();
            let (aabb_world_min, aabb_world_max, centroid_world, extreme_landmarks_world) =
                if count_p > 0 {
                    let c = sum_p / (count_p as f64);
                    let p_first = all_world_pts[0];
                    let p_mid = all_world_pts[count_p / 2];
                    let p_last = all_world_pts[count_p - 1];
                    let lms = vec![
                        ("v_first".to_string(), [p_first.x, p_first.y, p_first.z]),
                        ("v_mid".to_string(), [p_mid.x, p_mid.y, p_mid.z]),
                        ("v_last".to_string(), [p_last.x, p_last.y, p_last.z]),
                    ];
                    (
                        Some([bmin.x, bmin.y, bmin.z]),
                        Some([bmax.x, bmax.y, bmax.z]),
                        Some([c.x, c.y, c.z]),
                        lms,
                    )
                } else {
                    (None, None, None, Vec::new())
                };

            out_nodes.push(NodePoseTelemetry {
                node_index: ni,
                name: node.name.clone(),
                stable_node_id: node.stable_id.clone(),
                parent_node_index: node.parent,
                parent_id: node.parent.map(|pi| self.scene_state.nodes[pi].stable_id.clone()),
                world_translation: [wt.x, wt.y, wt.z],
                world_rotation: [wr.x, wr.y, wr.z, wr.w],
                world_scale: [ws.x, ws.y, ws.z],
                world_matrix: wm.to_cols_array().map(|x| x as f32),
                has_mesh: node.mesh.is_some(),
                has_skin: node.skin.is_some(),
                has_morphs,
                morph_weights: active_weights,
                joint_count,
                vertex_remap_id: node.vertex_remap_id.clone(),
                aabb_world_min,
                aabb_world_max,
                centroid_world,
                extreme_landmarks_world,
                materials,
            });
        }

        Ok(SampledPoseTelemetry {
            seconds,
            clip_name: self.clip_name.clone(),
            has_deformers: self.has_deformers,
            nodes: out_nodes,
        })
    }

    /// Return a boolean per glTF node indicating whether its evaluated world mesh can change
    /// across animation frames (animated TRS, animated ancestor, animated morph weights, or animated skin joints).
    pub fn node_dynamic_flags(&self) -> Vec<bool> {
        let n = self.scene_state.nodes.len();
        let mut animated = vec![false; n];
        for tr in &self.tracks {
            if tr.node < n {
                animated[tr.node] = true;
            }
        }
        for mt in &self.morph_tracks {
            if mt.node < n {
                animated[mt.node] = true;
            }
        }
        // Propagate down node hierarchy so children of animated parents are marked dynamic.
        let mut dynamic = animated.clone();
        let mut visited = vec![false; n];
        fn prop(
            ni: usize,
            parent_dyn: bool,
            nodes: &[NodeRest],
            dyn_arr: &mut [bool],
            visited: &mut [bool],
        ) {
            if visited[ni] {
                return;
            }
            visited[ni] = true;
            let is_d = parent_dyn || dyn_arr[ni];
            dyn_arr[ni] = is_d;
            for &ch in &nodes[ni].children {
                if ch < nodes.len() {
                    prop(ch, is_d, nodes, dyn_arr, visited);
                }
            }
        }
        for &r in &self.scene_state.roots {
            if r < n {
                prop(r, false, &self.scene_state.nodes, &mut dynamic, &mut visited);
            }
        }
        for ni in 0..n {
            if !visited[ni] && self.scene_state.nodes[ni].parent.is_none() {
                prop(ni, false, &self.scene_state.nodes, &mut dynamic, &mut visited);
            }
        }
        // Any skinned node whose skeleton contains a dynamic joint is also dynamic.
        for (ni, node) in self.scene_state.nodes.iter().enumerate() {
            if let Some(si) = node.skin {
                if let Some(skin) = self.scene_state.skins.get(si) {
                    if skin.joints.iter().any(|&ji| ji < n && dynamic[ji]) {
                        dynamic[ni] = true;
                    }
                }
            }
        }
        dynamic
    }

    /// Return a boolean per glTF node indicating whether it or any ancestor has an animated `scale` track.
    pub fn node_scale_animated_flags(&self) -> Vec<bool> {
        let n = self.scene_state.nodes.len();
        let mut scale_anim = vec![false; n];
        for tr in &self.tracks {
            if tr.node < n && tr.path == "scale" {
                scale_anim[tr.node] = true;
            }
        }
        let mut visited = vec![false; n];
        fn prop(
            ni: usize,
            parent_scale: bool,
            nodes: &[NodeRest],
            arr: &mut [bool],
            visited: &mut [bool],
        ) {
            if visited[ni] {
                return;
            }
            visited[ni] = true;
            let is_s = parent_scale || arr[ni];
            arr[ni] = is_s;
            for &ch in &nodes[ni].children {
                if ch < nodes.len() {
                    prop(ch, is_s, nodes, arr, visited);
                }
            }
        }
        for &r in &self.scene_state.roots {
            if r < n {
                prop(r, false, &self.scene_state.nodes, &mut scale_anim, &mut visited);
            }
        }
        for ni in 0..n {
            if !visited[ni] && self.scene_state.nodes[ni].parent.is_none() {
                prop(ni, false, &self.scene_state.nodes, &mut scale_anim, &mut visited);
            }
        }
        scale_anim
    }

    /// Return a boolean per glTF node indicating membership in the active scene hierarchy.
    pub fn active_scene_node_flags(&self) -> Vec<bool> {
        let n = self.scene_state.nodes.len();
        let mut active = vec![false; n];
        fn mark(ni: usize, nodes: &[NodeRest], active: &mut [bool]) {
            if active[ni] {
                return;
            }
            active[ni] = true;
            for &ch in &nodes[ni].children {
                if ch < nodes.len() {
                    mark(ch, nodes, active);
                }
            }
        }
        for &r in &self.scene_state.roots {
            if r < n {
                mark(r, &self.scene_state.nodes, &mut active);
            }
        }
        active
    }

    /// Evaluate world-space `TriMesh`es (with BVHs) and UV metadata for mesh-bearing nodes in the
    /// active scene at `seconds`. Flips triangle winding under negative-determinant mirrored transforms
    /// so world-space geometric normals stay outward, and reports unsupported/empty primitives explicitly.
    pub fn sample_world_meshes(
        &self,
        seconds: f64,
        skip_nodes: Option<&[bool]>,
    ) -> Result<Vec<EvaluatedNodeMesh>> {
        ensure!(
            (0.0..=f32::MAX as f64).contains(&seconds),
            "invalid time in seconds"
        );
        let active_nodes = self.active_scene_node_flags();
        let scale_animated = self.node_scale_animated_flags();
        let (t_arr, r_arr, s_arr, morph_map) = self.eval_node_state(seconds)?;
        let worlds = self.scene_state.evaluate_worlds(&t_arr, &r_arr, &s_arr);
        let mut out = Vec::new();
        for (ni, node) in self.scene_state.nodes.iter().enumerate() {
            if !active_nodes.get(ni).copied().unwrap_or(false) {
                continue;
            }
            let Some(mi) = node.mesh else { continue };
            if skip_nodes.and_then(|s| s.get(ni)).copied().unwrap_or(false) {
                continue;
            }
            let Some(mesh_rest) = self.scene_state.meshes.get(mi) else {
                continue;
            };
            let active_weights = morph_map
                .get(&ni)
                .cloned()
                .or_else(|| {
                    if !node.default_weights.is_empty() {
                        Some(node.default_weights.clone())
                    } else if !mesh_rest.default_weights.is_empty() {
                        Some(mesh_rest.default_weights.clone())
                    } else {
                        None
                    }
                })
                .unwrap_or_default();

            let wm = worlds[ni];
            let m3 = DMat3::from_mat4(wm);
            let is_mirrored = node.skin.is_none() && m3.determinant() < 0.0;
            let normal_mat = if m3.determinant().abs() > 1e-18 {
                m3.inverse().transpose()
            } else {
                m3
            };
            let is_deformed = node.skin.is_some()
                || mesh_rest.primitives.iter().any(|p| !p.targets.is_empty());

            let mut verts = Vec::new();
            let mut local_verts_buf = (!is_deformed).then(Vec::new);
            let mut normals = Vec::new();
            let mut uvs = Vec::new();
            let mut tris = Vec::new();
            let mut uv_primitives = Vec::new();
            let mut unsupported_primitives = Vec::new();
            let mut mat_name = "default".to_string();

            for (pi, prim) in mesh_rest.primitives.iter().enumerate() {
                if let Some(ref reason) = prim.unsupported_reason {
                    unsupported_primitives.push(format!("prim:{pi} ({}): {reason}", prim.material_name));
                    continue;
                }
                if prim.positions.is_empty() || prim.tris.is_empty() {
                    unsupported_primitives.push(format!("prim:{pi} ({}): empty geometry", prim.material_name));
                    continue;
                }
                if pi == 0 {
                    mat_name = prim.material_name.clone();
                }
                let (_, n_local_opt, _, prim_verts) = self.scene_state.deform_primitive(
                    ni,
                    prim,
                    &worlds,
                    &active_weights,
                )?;
                let base_v = verts.len();
                verts.extend_from_slice(&prim_verts);
                if let Some(ref mut lv) = local_verts_buf {
                    lv.extend(prim.positions.iter().map(|p| p.as_dvec3()));
                }
                if let Some(n_local) = n_local_opt {
                    for n in n_local {
                        let wn = if node.skin.is_some() {
                            n.as_dvec3()
                        } else {
                            (normal_mat * n.as_dvec3()).normalize_or_zero()
                        };
                        normals.push(wn);
                    }
                } else {
                    normals.resize(verts.len(), DVec3::Y);
                }

                // Flip winding under negative-determinant mirrored transforms so world-space
                // geometric normals and containment tests remain outward-oriented.
                let prim_world_tris: Vec<[usize; 3]> = if is_mirrored {
                    prim.tris.iter().map(|&[a, b, c]| [a, c, b]).collect()
                } else {
                    prim.tris.clone()
                };
                for &[a, b, c] in &prim_world_tris {
                    tris.push([base_v + a, base_v + b, base_v + c]);
                }

                // Populate primary UV channel on TriMesh (first required effective usage or TEXCOORD_0).
                let primary_usage = prim.required_uv_usages.first().cloned().unwrap_or(UvUsage {
                    tex_coord: 0,
                    offset: [0.0, 0.0],
                    rotation: 0.0,
                    scale: [1.0, 1.0],
                });
                if let Some(primary_uvs) = prim.uv_sets.get(&primary_usage.tex_coord) {
                    let d_uvs: Vec<glam::DVec2> = primary_uvs
                        .iter()
                        .map(|&[x, y]| primary_usage.apply(x as f64, y as f64))
                        .collect();
                    uvs.resize(base_v, glam::DVec2::ZERO);
                    uvs.extend_from_slice(&d_uvs);
                    uvs.resize(verts.len(), glam::DVec2::ZERO);
                }

                // Emit one `EvaluatedPrimitiveUv` per referenced effective UV usage (resolving
                // KHR_texture_transform texCoord + affine UV transform; falls back to TEXCOORD_0 if untextured).
                let usages_to_check: Vec<UvUsage> = if !prim.required_uv_usages.is_empty() {
                    prim.required_uv_usages.clone()
                } else {
                    vec![UvUsage {
                        tex_coord: 0,
                        offset: [0.0, 0.0],
                        rotation: 0.0,
                        scale: [1.0, 1.0],
                    }]
                };
                for usage in usages_to_check {
                    let uv_opt = prim.uv_sets.get(&usage.tex_coord);
                    let prim_uvs: Vec<glam::DVec2> = uv_opt
                        .map(|u| {
                            u.iter()
                                .map(|&[x, y]| usage.apply(x as f64, y as f64))
                                .collect()
                        })
                        .unwrap_or_default();
                    uv_primitives.push(EvaluatedPrimitiveUv {
                        primitive_index: prim.primitive_index,
                        material_name: prim.material_name.clone(),
                        material_has_texture: prim.material_has_texture,
                        tex_coord_set: usage.tex_coord,
                        has_uvs: uv_opt.is_some(),
                        verts: prim_verts.clone(),
                        uvs: prim_uvs,
                        tris: prim_world_tris.clone(),
                    });
                }
            }
            if tris.is_empty() && unsupported_primitives.is_empty() {
                continue;
            }
            let c0 = m3.x_axis;
            let c1 = m3.y_axis;
            let c2 = m3.z_axis;
            let world_metric = [
                c0.dot(c0), c0.dot(c1), c0.dot(c2),
                c1.dot(c0), c1.dot(c1), c1.dot(c2),
                c2.dot(c0), c2.dot(c1), c2.dot(c2),
            ];
            let wm_f64 = wm.to_cols_array();
            let tri_mesh = crate::mesh::TriMesh::new(
                node.name.clone(),
                node.stable_id.clone(),
                mat_name,
                None,
                verts,
                normals,
                uvs,
                tris,
            );
            out.push(EvaluatedNodeMesh {
                node_index: ni,
                node_name: node.name.clone(),
                stable_node_id: node.stable_id.clone(),
                world_matrix: wm_f64.map(|x| x as f32),
                world_matrix_f64: wm_f64,
                local_verts: local_verts_buf,
                world_metric,
                is_mirrored,
                is_deformed,
                has_scale_animation: scale_animated.get(ni).copied().unwrap_or(false),
                mesh: tri_mesh,
                uv_primitives,
                unsupported_primitives,
            });
        }
        Ok(out)
    }

    /// Write a standalone static pose GLB. Rigid GLBs use zero-copy TRS update;
    /// morphed/skinned GLBs bake exact deformed vertex buffers into a validator-clean static GLB.
    pub fn write_pose(&mut self, seconds: f64, output: impl Write) -> Result<()> {
        ensure!(
            (0.0..=f32::MAX as f64).contains(&seconds),
            "invalid time in seconds"
        );
        if !self.has_deformers {
            for track in &self.tracks {
                self.root["nodes"][track.node][track.path] = track.at(seconds as f32)?;
            }
            self.glb.json = Cow::Owned(serde_json::to_vec(&self.root)?);
            self.glb.to_writer(output)?;
            return Ok(());
        }

        let (t_arr, r_arr, s_arr, morph_map) = self.eval_node_state(seconds)?;
        let worlds = self.scene_state.evaluate_worlds(&t_arr, &r_arr, &s_arr);

        let mut root = self.root.clone();
        for track in &self.tracks {
            root["nodes"][track.node][track.path] = track.at(seconds as f32)?;
        }

        let mut bin = self
            .glb
            .bin
            .as_deref()
            .context("missing embedded BIN chunk")?
            .to_vec();
        while bin.len() % 4 != 0 {
            bin.push(0);
        }

        let append_vec3_accessor = |bin: &mut Vec<u8>,
                                    root: &mut Value,
                                    data: &[Vec3],
                                    with_minmax: bool|
         -> Result<usize> {
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let byte_offset = bin.len();
            let mut bmin = [f32::INFINITY; 3];
            let mut bmax = [f32::NEG_INFINITY; 3];
            for v in data {
                bin.extend_from_slice(&v.x.to_le_bytes());
                bin.extend_from_slice(&v.y.to_le_bytes());
                bin.extend_from_slice(&v.z.to_le_bytes());
                bmin[0] = bmin[0].min(v.x);
                bmin[1] = bmin[1].min(v.y);
                bmin[2] = bmin[2].min(v.z);
                bmax[0] = bmax[0].max(v.x);
                bmax[1] = bmax[1].max(v.y);
                bmax[2] = bmax[2].max(v.z);
            }
            let byte_length = bin.len() - byte_offset;
            let views = root["bufferViews"]
                .as_array_mut()
                .context("missing bufferViews")?;
            let view_idx = views.len();
            views.push(json!({
                "buffer": 0,
                "byteOffset": byte_offset,
                "byteLength": byte_length,
                "target": 34962
            }));
            let accs = root["accessors"]
                .as_array_mut()
                .context("missing accessors")?;
            let acc_idx = accs.len();
            let mut acc_obj = json!({
                "bufferView": view_idx,
                "componentType": 5126,
                "count": data.len(),
                "type": "VEC3"
            });
            if with_minmax && !data.is_empty() {
                acc_obj["min"] = json!(bmin);
                acc_obj["max"] = json!(bmax);
            }
            accs.push(acc_obj);
            Ok(acc_idx)
        };

        let append_vec4_accessor =
            |bin: &mut Vec<u8>, root: &mut Value, data: &[Vec4]| -> Result<usize> {
                while bin.len() % 4 != 0 {
                    bin.push(0);
                }
                let byte_offset = bin.len();
                for v in data {
                    bin.extend_from_slice(&v.x.to_le_bytes());
                    bin.extend_from_slice(&v.y.to_le_bytes());
                    bin.extend_from_slice(&v.z.to_le_bytes());
                    bin.extend_from_slice(&v.w.to_le_bytes());
                }
                let byte_length = bin.len() - byte_offset;
                let views = root["bufferViews"]
                    .as_array_mut()
                    .context("missing bufferViews")?;
                let view_idx = views.len();
                views.push(json!({
                    "buffer": 0,
                    "byteOffset": byte_offset,
                    "byteLength": byte_length,
                    "target": 34962
                }));
                let accs = root["accessors"]
                    .as_array_mut()
                    .context("missing accessors")?;
                let acc_idx = accs.len();
                accs.push(json!({
                    "bufferView": view_idx,
                    "componentType": 5126,
                    "count": data.len(),
                    "type": "VEC4"
                }));
                Ok(acc_idx)
            };

        // Bake each deformed mesh node into its own dedicated static mesh entry so shared
        // meshes used by two independently skinned/morphed nodes never overwrite each other.
        let mut baked_mesh_indices: BTreeSet<usize> = BTreeSet::new();
        for (ni, node) in self.scene_state.nodes.iter().enumerate() {
            let Some(mi) = node.mesh else {
                continue;
            };
            let mesh_rest = &self.scene_state.meshes[mi];
            let has_morphs = mesh_rest.primitives.iter().any(|p| !p.targets.is_empty());
            if node.skin.is_none() && !has_morphs {
                continue;
            }
            let active_weights = morph_map
                .get(&ni)
                .cloned()
                .or_else(|| (!node.default_weights.is_empty()).then(|| node.default_weights.clone()))
                .unwrap_or_else(|| mesh_rest.default_weights.clone());

            let mut mesh_json = root["meshes"][mi].clone();
            if let Some(mobj) = mesh_json.as_object_mut() {
                mobj.remove("weights");
            }
            let prims_json = mesh_json["primitives"]
                .as_array_mut()
                .context("mesh missing primitives")?;
            for (pi, prim_rest) in mesh_rest.primitives.iter().enumerate() {
                let (pos, norm, tang, _) =
                    self.scene_state
                        .deform_primitive(ni, prim_rest, &worlds, &active_weights)?;
                let pos_acc = append_vec3_accessor(&mut bin, &mut root, &pos, true)?;
                let norm_acc = if let Some(ref nr) = norm {
                    Some(append_vec3_accessor(&mut bin, &mut root, nr, false)?)
                } else {
                    None
                };
                let tang_acc = if let Some(ref tg) = tang {
                    Some(append_vec4_accessor(&mut bin, &mut root, tg)?)
                } else {
                    None
                };
                if let Some(pobj) = prims_json.get_mut(pi).and_then(Value::as_object_mut) {
                    pobj.remove("targets");
                    if let Some(attrs) = pobj.get_mut("attributes").and_then(Value::as_object_mut) {
                        attrs.insert("POSITION".to_string(), json!(pos_acc));
                        if let Some(na) = norm_acc {
                            attrs.insert("NORMAL".to_string(), json!(na));
                        }
                        if let Some(ta) = tang_acc {
                            attrs.insert("TANGENT".to_string(), json!(ta));
                        }
                        attrs.remove("JOINTS_0");
                        attrs.remove("WEIGHTS_0");
                        attrs.remove("JOINTS_1");
                        attrs.remove("WEIGHTS_1");
                    }
                }
            }

            let target_mesh_idx = if baked_mesh_indices.insert(mi) {
                root["meshes"][mi] = mesh_json;
                mi
            } else {
                let meshes_arr = root["meshes"].as_array_mut().context("missing meshes")?;
                let new_idx = meshes_arr.len();
                meshes_arr.push(mesh_json);
                new_idx
            };

            if let Some(nobj) = root["nodes"][ni].as_object_mut() {
                nobj.insert("mesh".to_string(), json!(target_mesh_idx));
                nobj.remove("skin");
                nobj.remove("weights");
            }
        }

        if let Some(robj) = root.as_object_mut() {
            robj.remove("skins");
        }
        root["buffers"][0]["byteLength"] = json!(bin.len());

        let out_glb = Glb {
            header: self.glb.header,
            json: Cow::Owned(serde_json::to_vec(&root)?),
            bin: Some(Cow::Owned(bin)),
        };
        out_glb.to_writer(output)?;
        Ok(())
    }
}

struct Track {
    node: usize,
    path: &'static str,
    interpolation: Interpolation,
    times: Vec<f32>,
    values: Vec<Vec4>,
}

impl Track {
    fn read(channel: &Channel<'_>, bin: &[u8]) -> Result<Self> {
        let sampler = channel.sampler();
        let input = sampler.input();
        let output = sampler.output();
        let (path, dims) = match channel.target().property() {
            Property::Translation => ("translation", Dimensions::Vec3),
            Property::Scale => ("scale", Dimensions::Vec3),
            Property::Rotation => ("rotation", Dimensions::Vec4),
            Property::MorphTargetWeights => unreachable!("handled by MorphTrack"),
        };
        ensure!(
            input.count() > 0
                && input.data_type() == DataType::F32
                && input.dimensions() == Dimensions::Scalar,
            "invalid animation times"
        );
        let interpolation = sampler.interpolation();
        let cubic = interpolation == Interpolation::CubicSpline;
        let keys = input
            .count()
            .checked_mul(if cubic { 3 } else { 1 })
            .context("too many keys")?;
        ensure!(
            output.count() == keys && output.dimensions() == dims,
            "invalid {path} key layout"
        );
        ensure!(
            output.data_type() == DataType::F32
                || (path == "rotation"
                    && output.normalized()
                    && matches!(
                        output.data_type(),
                        DataType::I8 | DataType::U8 | DataType::I16 | DataType::U16
                    )),
            "invalid {path} component type"
        );
        for acc in [input, output] {
            let view = acc.view().context("missing buffer view")?;
            ensure!(
                acc.sparse().is_none() && view.stride().is_none(),
                "expected dense, packed animation keys"
            );
            ensure!(
                acc.count() <= view.length().saturating_sub(acc.offset()) / acc.size()
                    && view.length() <= bin.len().saturating_sub(view.offset()),
                "animation buffer out of bounds"
            );
        }
        let reader = channel.reader(|_| Some(bin));
        let times: Vec<_> = reader.read_inputs().context("missing keys")?.collect();
        ensure!(
            times.iter().all(|t| t.is_finite() && *t >= 0.0)
                && times.windows(2).all(|p| p[0] < p[1]),
            "key times must be finite and strictly increasing"
        );
        let values: Vec<Vec4> = match reader.read_outputs().context("missing values")? {
            ReadOutputs::Translations(v) | ReadOutputs::Scales(v) => {
                v.map(|p| Vec3::from_array(p).extend(0.0)).collect()
            }
            ReadOutputs::Rotations(v) => v.into_f32().map(Vec4::from_array).collect(),
            ReadOutputs::MorphTargetWeights(_) => unreachable!(),
        };
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "non-finite animation value"
        );
        Ok(Self {
            node: channel.target().node().index(),
            path,
            interpolation,
            times,
            values,
        })
    }

    fn at_vec4(&self, t: f32) -> Result<Vec4> {
        let end = self.times.partition_point(|&time| time <= t);
        let i = end.saturating_sub(1);
        let cubic = self.interpolation == Interpolation::CubicSpline;
        let key = |n| self.values[if cubic { 3 * n + 1 } else { n }];
        let rotation = self.path == "rotation";
        let q = |v: Vec4| -> Result<Quat> {
            let unit = v.try_normalize().context("invalid zero quaternion")?;
            Ok(Quat::from_array(unit.to_array()))
        };
        let a = key(i);
        let value =
            if end == 0 || end == self.times.len() || self.interpolation == Interpolation::Step {
                a
            } else {
                let dt = self.times[end] - self.times[i];
                let u = (t - self.times[i]) / dt;
                let b = key(end);
                if cubic {
                    let d = 1.0 - u;
                    a * (d * d * (1.0 + 2.0 * u))
                        + b * (u * u * (3.0 - 2.0 * u))
                        + (self.values[3 * i + 2] * d - self.values[3 * end] * u) * (dt * u * d)
                } else if rotation {
                    Vec4::from_array(q(a)?.slerp(q(b)?, u).to_array())
                } else {
                    a.lerp(b, u)
                }
            };
        ensure!(value.is_finite(), "non-finite interpolated value");
        if rotation {
            Ok(Vec4::from_array(q(value)?.to_array()))
        } else {
            Ok(value)
        }
    }

    fn at(&self, t: f32) -> Result<Value> {
        let value = self.at_vec4(t)?;
        Ok(if self.path == "rotation" {
            json!(value.to_array())
        } else {
            json!(value.truncate().to_array())
        })
    }
}

struct MorphTrack {
    node: usize,
    target_count: usize,
    interpolation: Interpolation,
    times: Vec<f32>,
    /// Flat array of length `times.len() * target_count * (3 if cubic else 1)`.
    values: Vec<f32>,
}

impl MorphTrack {
    fn read(channel: &Channel<'_>, bin: &[u8], target_count: usize) -> Result<Self> {
        let sampler = channel.sampler();
        let input = sampler.input();
        let output = sampler.output();
        ensure!(
            input.count() > 0
                && input.data_type() == DataType::F32
                && input.dimensions() == Dimensions::Scalar,
            "invalid morph weights animation times"
        );
        let interpolation = sampler.interpolation();
        let cubic = interpolation == Interpolation::CubicSpline;
        let stride_keys = target_count * if cubic { 3 } else { 1 };
        let expected = input
            .count()
            .checked_mul(stride_keys)
            .context("too many morph weight keys")?;
        ensure!(
            output.count() == expected && output.dimensions() == Dimensions::Scalar,
            "invalid morph weights count {} (expected {})",
            output.count(),
            expected
        );
        for acc in [input, output] {
            let view = acc.view().context("missing morph buffer view")?;
            ensure!(
                acc.sparse().is_none() && view.stride().is_none(),
                "expected dense, packed morph weight animation keys"
            );
            ensure!(
                acc.count() <= view.length().saturating_sub(acc.offset()) / acc.size()
                    && view.length() <= bin.len().saturating_sub(view.offset()),
                "morph animation buffer out of bounds"
            );
        }
        let reader = channel.reader(|_| Some(bin));
        let times: Vec<_> = reader.read_inputs().context("missing keys")?.collect();
        ensure!(
            times.iter().all(|t| t.is_finite() && *t >= 0.0)
                && times.windows(2).all(|p| p[0] < p[1]),
            "morph key times must be finite and strictly increasing"
        );
        let values: Vec<f32> = match reader.read_outputs().context("missing morph values")? {
            ReadOutputs::MorphTargetWeights(w) => w.into_f32().collect(),
            _ => bail!("expected morph target weights output"),
        };
        ensure!(
            values.len() == expected && values.iter().all(|v| v.is_finite()),
            "non-finite morph weight value"
        );
        Ok(Self {
            node: channel.target().node().index(),
            target_count,
            interpolation,
            times,
            values,
        })
    }

    fn at(&self, t: f32) -> Result<Vec<f32>> {
        let tc = self.target_count;
        let end = self.times.partition_point(|&time| time <= t);
        let i = end.saturating_sub(1);
        let cubic = self.interpolation == Interpolation::CubicSpline;
        let slice_val = |idx: usize| -> &[f32] {
            if cubic {
                let off = idx * tc * 3 + tc;
                &self.values[off..off + tc]
            } else {
                let off = idx * tc;
                &self.values[off..off + tc]
            }
        };
        if end == 0 || end == self.times.len() || self.interpolation == Interpolation::Step {
            return Ok(slice_val(i).to_vec());
        }
        let dt = self.times[end] - self.times[i];
        let u = (t - self.times[i]) / dt;
        let a = slice_val(i);
        let b = slice_val(end);
        let mut out = vec![0.0f32; tc];
        if cubic {
            let d = 1.0 - u;
            let h00 = d * d * (1.0 + 2.0 * u);
            let h01 = u * u * (3.0 - 2.0 * u);
            let out_a = &self.values[i * tc * 3 + 2 * tc..i * tc * 3 + 3 * tc];
            let in_b = &self.values[end * tc * 3..end * tc * 3 + tc];
            for k in 0..tc {
                out[k] = h00 * a[k] + h01 * b[k] + (out_a[k] * d - in_b[k] * u) * (dt * u * d);
                ensure!(out[k].is_finite(), "non-finite interpolated morph weight");
            }
        } else {
            for k in 0..tc {
                out[k] = a[k] + (b[k] - a[k]) * u;
                ensure!(out[k].is_finite(), "non-finite interpolated morph weight");
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn track(path: &'static str, interpolation: Interpolation, values: Vec<Vec4>) -> Track {
        Track {
            node: 0,
            path,
            interpolation,
            times: vec![1.0, 3.0],
            values,
        }
    }

    #[test]
    fn step_holds_until_exact_key_and_linear_clamps() {
        let mut scale = track(
            "scale",
            Interpolation::Step,
            vec![Vec4::ONE, Vec4::splat(5.)],
        );
        assert_eq!(scale.at(2.999).unwrap(), json!([1., 1., 1.]));
        assert_eq!(scale.at(3.).unwrap(), json!([5., 5., 5.]));
        scale.interpolation = Interpolation::Linear;
        assert_eq!(scale.at(0.).unwrap(), json!([1., 1., 1.]));
        assert_eq!(scale.at(1.5).unwrap(), json!([2., 2., 2.]));
        assert_eq!(scale.at(5.).unwrap(), json!([5., 5., 5.]));
    }

    #[test]
    fn rotation_uses_shortest_arc_and_unit_quaternions() {
        let last = -Quat::from_rotation_z(2.0);
        let r = track(
            "rotation",
            Interpolation::Linear,
            vec![Vec4::W, Vec4::from_array(last.to_array())],
        );
        let value = Quat::from_array(serde_json::from_value(r.at(1.5).unwrap()).unwrap());
        assert!(value.abs_diff_eq(Quat::from_rotation_z(0.5), 1e-5));
        assert!(value.is_normalized());
    }

    #[test]
    fn cubic_tangents_are_scaled_by_key_duration() {
        let z = Vec4::ZERO;
        let curve = track(
            "translation",
            Interpolation::CubicSpline,
            vec![z, z, Vec4::X, -Vec4::Y, Vec4::Z, z],
        );
        assert_eq!(curve.at(2.).unwrap(), json!([0.25, 0.25, 0.5]));
        assert_eq!(curve.at(4.).unwrap(), json!([0., 0., 1.]));
        let q = track(
            "rotation",
            Interpolation::CubicSpline,
            vec![z, Vec4::W, z, z, Vec4::X, z],
        );
        let v: [f32; 4] = serde_json::from_value(q.at(2.).unwrap()).unwrap();
        assert!(Quat::from_array(v).is_normalized());
    }

    /// Build a minimal valid glTF 2.0 GLB with 2 bones (root + bending tip joint),
    /// linear-blend skinning, and 1 morph target (+X stretch) animated together.
    fn build_skinned_morphed_glb() -> Vec<u8> {
        let mut bin = Vec::<u8>::new();
        let push_bytes = |bin: &mut Vec<u8>, bytes: &[u8]| -> (usize, usize) {
            while bin.len() % 4 != 0 {
                bin.push(0);
            }
            let off = bin.len();
            bin.extend_from_slice(bytes);
            (off, bytes.len())
        };
        let push_f32s = |bin: &mut Vec<u8>, vals: &[f32]| -> (usize, usize) {
            let bytes: Vec<u8> = vals.iter().flat_map(|f| f.to_le_bytes()).collect();
            push_bytes(bin, &bytes)
        };
        // 1 triangle: v0=(0,0,0) bound to joint0, v1=(0.2,0,0) joint0, v2=(0,1,0) bound to joint1
        let pos = [0.0f32, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0, 0.0];
        let (pos_off, pos_len) = push_f32s(&mut bin, &pos);
        let norm = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let (norm_off, norm_len) = push_f32s(&mut bin, &norm);
        let idx_bytes: Vec<u8> = [0u16, 1, 2].iter().flat_map(|i| i.to_le_bytes()).collect();
        let (idx_off, idx_len) = push_bytes(&mut bin, &idx_bytes);
        // Morph target 0: shifts v2 by (+0.5, 0, 0) BEFORE skinning!
        let morph_dp = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0];
        let (mdp_off, mdp_len) = push_f32s(&mut bin, &morph_dp);
        // JOINTS_0 (u8 vec4) & WEIGHTS_0 (f32 vec4)
        let joints_u8 = [0u8, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0];
        let (j_off, j_len) = push_bytes(&mut bin, &joints_u8);
        let weights = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let (w_off, w_len) = push_f32s(&mut bin, &weights);
        // IBMs: joint0 at origin (I), joint1 at (0,0.5,0) -> IBM translates by (0,-0.5,0)
        let ibm0 = Mat4::IDENTITY.to_cols_array();
        let ibm1 = Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0)).to_cols_array();
        let mut ibms = Vec::new();
        ibms.extend_from_slice(&ibm0);
        ibms.extend_from_slice(&ibm1);
        let (ibm_off, ibm_len) = push_f32s(&mut bin, &ibms);
        // Animation: t=[0, 1]; joint1 rotates 90 deg around Z; mesh morph weight goes 0 -> 1
        let (t_off, t_len) = push_f32s(&mut bin, &[0.0, 1.0]);
        let q0 = Quat::IDENTITY.to_array();
        let q1 = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2).to_array();
        let mut rots = Vec::new();
        rots.extend_from_slice(&q0);
        rots.extend_from_slice(&q1);
        let (r_off, r_len) = push_f32s(&mut bin, &rots);
        let (mw_off, mw_len) = push_f32s(&mut bin, &[0.0, 1.0]);

        let doc = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [
                {
                    "name": "deformed_mesh",
                    "mesh": 0,
                    "skin": 0,
                    "weights": [0.0],
                    "extras": { "bluedraft_vertex_remap_id": "bake_vremap_01" }
                },
                { "name": "joint_root", "children": [2] },
                { "name": "joint_tip", "translation": [0.0, 0.5, 0.0] }
            ],
            "skins": [{
                "joints": [1, 2],
                "inverseBindMatrices": 6
            }],
            "meshes": [{
                "name": "deformed_mesh",
                "weights": [0.0],
                "primitives": [{
                    "attributes": {
                        "POSITION": 0,
                        "NORMAL": 1,
                        "JOINTS_0": 4,
                        "WEIGHTS_0": 5
                    },
                    "indices": 2,
                    "targets": [{ "POSITION": 3 }]
                }]
            }],
            "animations": [{
                "name": "bend_and_stretch",
                "samplers": [
                    { "input": 7, "output": 8, "interpolation": "LINEAR" },
                    { "input": 7, "output": 9, "interpolation": "LINEAR" }
                ],
                "channels": [
                    { "sampler": 0, "target": { "node": 2, "path": "rotation" } },
                    { "sampler": 1, "target": { "node": 0, "path": "weights" } }
                ]
            }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
                { "buffer": 0, "byteOffset": norm_off, "byteLength": norm_len },
                { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len },
                { "buffer": 0, "byteOffset": mdp_off, "byteLength": mdp_len },
                { "buffer": 0, "byteOffset": j_off, "byteLength": j_len },
                { "buffer": 0, "byteOffset": w_off, "byteLength": w_len },
                { "buffer": 0, "byteOffset": ibm_off, "byteLength": ibm_len },
                { "buffer": 0, "byteOffset": t_off, "byteLength": t_len },
                { "buffer": 0, "byteOffset": r_off, "byteLength": r_len },
                { "buffer": 0, "byteOffset": mw_off, "byteLength": mw_len }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [0.2, 1.0, 0.0] },
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR" },
                { "bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0.0, 0.0, 0.0], "max": [0.5, 0.0, 0.0] },
                { "bufferView": 4, "componentType": 5121, "count": 3, "type": "VEC4" },
                { "bufferView": 5, "componentType": 5126, "count": 3, "type": "VEC4" },
                { "bufferView": 6, "componentType": 5126, "count": 2, "type": "MAT4" },
                { "bufferView": 7, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0] },
                { "bufferView": 8, "componentType": 5126, "count": 2, "type": "VEC4" },
                { "bufferView": 9, "componentType": 5126, "count": 2, "type": "SCALAR" }
            ]
        });
        let glb = Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: Cow::Owned(serde_json::to_vec(&doc).unwrap()),
            bin: Some(Cow::Owned(bin)),
        };
        glb.to_vec().unwrap()
    }

    #[test]
    fn morph_evaluates_before_linear_blend_skinning_and_bakes_clean_static_glb() {
        let bytes = build_skinned_morphed_glb();
        let parsed = AnimatedGlb::parse(&bytes).unwrap();
        assert!(parsed.has_deformers());
        let mut sampler = parsed.into_sampler(0).unwrap();

        // At t=1.0: v2=(0,1,0) morphs FIRST -> (0.5, 1.0, 0.0);
        // relative to joint1=(0,0.5,0) that's (0.5, 0.5, 0.0);
        // rotating +90 deg around Z sends (x, y) -> (-y, x) = (-0.5, 0.5, 0.0);
        // translating back by joint1=(0,0.5,0) -> (-0.5, 1.0, 0.0)!
        let tel = sampler.sample_world_telemetry(1.0).unwrap();
        let mesh_node = &tel.nodes[0];
        assert_eq!(mesh_node.vertex_remap_id.as_deref(), Some("bake_vremap_01"));
        assert_eq!(mesh_node.morph_weights, vec![1.0]);
        let bmin = mesh_node.aabb_world_min.unwrap();
        let bmax = mesh_node.aabb_world_max.unwrap();
        assert!((bmin[0] - (-0.5)).abs() < 1e-4, "expected min_x=-0.5, got {}", bmin[0]);
        assert!((bmax[1] - 1.0).abs() < 1e-4, "expected max_y=1.0, got {}", bmax[1]);

        // Baked static GLB must strip skins/targets/animations and retain exact deformed positions
        let mut baked = Vec::new();
        sampler.write_pose(1.0, &mut baked).unwrap();
        let baked_glb = Glb::from_slice(&baked).unwrap();
        let baked_doc = Document::from_json(serde_json::from_slice(&baked_glb.json).unwrap()).unwrap();
        assert_eq!(baked_doc.skins().len(), 0);
        assert_eq!(baked_doc.animations().len(), 0);
        let prim = baked_doc.meshes().next().unwrap().primitives().next().unwrap();
        assert!(prim.morph_targets().next().is_none());
        let reader = prim.reader(|_| baked_glb.bin.as_deref());
        let verts: Vec<[f32; 3]> = reader.read_positions().unwrap().collect();
        assert!((verts[2][0] - (-0.5)).abs() < 1e-4);
        assert!((verts[2][1] - 1.0).abs() < 1e-4);
        assert!(verts[2][2].abs() < 1e-4);
    }
}
