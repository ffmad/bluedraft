//! Sample the actual glTF curves written by `animate`. Local TRS values replace
//! the rest pose on their target nodes. Parent pivots stay in the scene graph.
use anyhow::{bail, ensure, Context, Result};
use glam::{Quat, Vec3, Vec4};
use gltf::{
    accessor::{DataType, Dimensions},
    animation::{util::ReadOutputs, Channel, Interpolation, Property},
    binary::Glb,
    Document,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::{borrow::Cow, collections::BTreeSet, io::Write};

#[derive(Debug, Serialize)]
pub struct ClipInfo {
    pub index: usize,
    pub name: Option<String>,
    pub duration_s: f32,
    pub channels: usize,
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
        let doc = Document::from_json(serde_json::from_slice(&glb.json)?)?;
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
        // gltf-json 1.4 checks the sampler index but not the target. Its typed
        // channel accessors assume both are valid.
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

    /// Keep the validated GLB and its borrowed BIN for metadata-only changes.
    pub(crate) fn into_glb(self) -> Glb<'a> {
        self.glb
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

    /// Freeze the authored node transforms without advancing any clip.
    pub fn rest_pose(mut self) -> Result<Vec<u8>> {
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

    /// Decode a clip once for arbitrary, independent seeks in any order.
    pub fn into_sampler(self, index: usize) -> Result<Sampler<'a>> {
        let clip = self
            .doc
            .animations()
            .nth(index)
            .context("animation index out of range")?;
        ensure!(
            self.doc.skins().len() == 0,
            "skinning is unsupported, expected rigid node animation"
        );
        // Keep the original JSON including vendor extensions and extras.
        let mut root: Value = serde_json::from_slice(&self.glb.json)?;
        root.as_object_mut()
            .context("invalid glTF root")?
            .remove("animations");
        let bin = self.glb.bin.as_deref().context("missing GLB data")?;
        let mut tracks = Vec::new();
        let mut targets = BTreeSet::new();
        for channel in clip.channels() {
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
        ensure!(!tracks.is_empty(), "clip has no channels");
        let mut glb = self.glb;
        if let Some(len) = trim_track_suffix(&self.doc, &mut root) {
            if let Some(Cow::Borrowed(bytes)) = glb.bin {
                glb.bin = Some(Cow::Borrowed(&bytes[..len]));
            }
        }
        Ok(Sampler { glb, root, tracks })
    }
}

// BlueDraft appends one view per track accessor at the end of the BIN chunk.
// Trim that exact layout without renumbering anything. For shared storage,
// interleaved layouts or unknown extension references, retain the original BIN.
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

pub struct Sampler<'a> {
    glb: Glb<'a>,
    root: Value,
    tracks: Vec<Track>,
}

impl Sampler<'_> {
    /// Write a standalone static pose. Each channel holds its own end keys.
    pub fn write_pose(&mut self, seconds: f64, output: impl Write) -> Result<()> {
        ensure!(
            (0.0..=f32::MAX as f64).contains(&seconds),
            "invalid time in seconds"
        );
        for track in &self.tracks {
            self.root["nodes"][track.node][track.path] = track.at(seconds as f32)?;
        }
        self.glb.json = Cow::Owned(serde_json::to_vec(&self.root)?);
        self.glb.to_writer(output)?;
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
            Property::MorphTargetWeights => bail!("morph weights require vertex deformation"),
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
            ReadOutputs::MorphTargetWeights(_) => bail!("morph targets are unsupported"),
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

    fn at(&self, t: f32) -> Result<Value> {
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
                    // glTF stores [in tangent, value, out tangent]. Tangents are per second.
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
        Ok(if rotation {
            json!(q(value)?.to_array())
        } else {
            json!(value.truncate().to_array())
        })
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
}
