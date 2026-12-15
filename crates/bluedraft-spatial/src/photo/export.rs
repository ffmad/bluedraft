//! Self-contained glTF output. The source camera, EXIF and source files never leave the caller.
use super::*;
use image::{codecs::jpeg::JpegEncoder, ExtendedColorType};
use serde_json::{json, Value};

pub(super) struct RimChart {
    pub original_height: f32,
    pub coords: Vec<[[f32; 2]; 4]>,
}

#[derive(Default)]
pub(super) struct Mesh {
    pub name: &'static str,
    pub xyz: Vec<Vec3>,
    pub uv: Vec<[f32; 2]>,
    pub idx: Vec<u32>,
    pub fabric: RgbImage,
    pub double_sided: bool,
    // A volumetric surface needs per-face chart selection on all sides.
    pub sampled_volume: bool,
    pub mr: Option<RgbImage>,
    pub profile: Option<(f32, Vec<(usize, [f32; 2])>)>,
    // Textured rim triangles share welded positions but require a UV seam in glTF.
    pub rim: Vec<u32>,
    pub wall: Option<RimChart>,
}
impl Mesh {
    pub fn point(&mut self, p: Vec3, uv: [f32; 2]) -> u32 {
        let i = self.xyz.len() as u32;
        self.xyz.push(p);
        self.uv.push(uv);
        i
    }
    pub fn normals(&self) -> Vec<Vec3> {
        let mut normals = vec![Vec3::ZERO; self.xyz.len()];
        for t in self.idx.chunks_exact(3) {
            let p = |i: usize| self.xyz[t[i] as usize];
            let n = (p(1) - p(0)).cross(p(2) - p(0)).normalize_or_zero();
            for &i in t {
                normals[i as usize] += n;
            }
        }
        for n in &mut normals {
            *n = n.try_normalize().unwrap_or(Vec3::Z)
        }
        normals
    }
    pub(super) fn gltf_vertices(&self) -> (Vec<Vec3>, Vec<Vec3>, Vec<[f32; 2]>, Vec<u32>) {
        let mut xyz = self.xyz.clone();
        let mut normals = self.normals();
        let mut uv = self.uv.clone();
        let mut idx = self.idx.clone();
        let mut split = std::collections::HashMap::new();
        if let Some(wall) = &self.wall {
            let mut edges = std::collections::HashMap::new();
            let ratio = self.profile.as_ref().map_or(1., |p| p.0);
            for (slot, corners) in self.rim.chunks_exact(3).zip(&wall.coords) {
                for (offset, corner) in [0, 1, 2, 0, 2, 3].into_iter().enumerate() {
                    let i = slot[0] as usize - 1 + offset;
                    let v = idx[i] as usize;
                    let [u, t] = corners[corner];
                    idx[i] = *edges
                        .entry((v, u.to_bits(), t.to_bits()))
                        .or_insert_with(|| {
                            let id = xyz.len() as u32;
                            xyz.push(xyz[v]);
                            normals.push(normals[v]);
                            uv.push([u / ratio, t / wall.original_height]);
                            id
                        });
                }
            }
        } else {
            for &slot in self.rim.iter().step_by(3) {
                for i in (slot as usize - 1)..(slot as usize + 5) {
                    let v = idx[i] as usize;
                    if uv[v][0] >= 0.5 {
                        continue;
                    }
                    idx[i] = *split.entry(v).or_insert_with(|| {
                        let id = xyz.len() as u32;
                        xyz.push(xyz[v]);
                        normals.push(normals[v]);
                        uv.push([uv[v][0] + 0.5, uv[v][1]]);
                        id
                    });
                }
            }
        }
        if let Some((split, project)) = &self.profile {
            for coord in &mut uv {
                coord[0] *= split;
            }
            let mut chart = std::collections::HashMap::new();
            for &(slot, coord) in project {
                let v = self.idx[slot] as usize;
                idx[slot] = *chart
                    .entry((v, coord[0].to_bits(), coord[1].to_bits()))
                    .or_insert_with(|| {
                        let id = xyz.len() as u32;
                        xyz.push(xyz[v]);
                        normals.push(normals[v]);
                        uv.push(coord);
                        id
                    });
            }
        }
        if let Some(wall) = &self.wall {
            for coord in &mut uv {
                coord[1] *= wall.original_height;
            }
        }
        (xyz, normals, uv, idx)
    }
}
#[derive(Default)]
struct Writer {
    bin: Vec<u8>,
    views: Vec<Value>,
    attributes: Vec<Value>,
}
impl Writer {
    fn finish_view(&mut self, start: usize) -> usize {
        let n = self.views.len();
        self.views
            .push(json!({"buffer":0,"byteOffset":start,"byteLength":self.bin.len()-start}));
        while self.bin.len() % 4 != 0 {
            self.bin.push(0)
        }
        n
    }
    fn attribute(&mut self, dim: &str, count: usize, iter: impl Iterator<Item = [u8; 4]>) -> usize {
        let start = self.bin.len();
        for b in iter {
            self.bin.extend(b)
        }
        let v = self.finish_view(start);
        self.attributes.push(json!({"bufferView":v,"componentType":if dim=="SCALAR"{5125}else{5126},"count":count,"type":dim}));
        self.attributes.len() - 1
    }
}
pub(super) fn save(path: &Path, parts: &[(&Mesh, Vec3, f32)]) -> Result<()> {
    save_tagged(path, parts, None)
}

/// Losslessly encode spatial layers and preserve their evidence labels on
/// the glTF nodes. Product photo exports keep the original JPEG path.
pub(super) fn save_tagged(
    path: &Path,
    parts: &[(&Mesh, Vec3, f32)],
    tags: Option<&[Value]>,
) -> Result<()> {
    ensure!(
        tags.is_none_or(|items| items.len() == parts.len()),
        "Missing surface metadata"
    );
    let mut g = Writer::default();
    let (mut nodes, mut shapes, mut materials, mut textures, mut images) =
        (vec![], vec![], vec![], vec![], vec![]);
    for (mi, &(mesh, offset, scale)) in parts.iter().enumerate() {
        ensure!(
            !mesh.idx.is_empty()
                && mesh.uv.len() == mesh.xyz.len()
                && mesh.xyz.iter().all(|p| p.is_finite()),
            "Empty or invalid capture geometry"
        );
        let before = g.bin.len();
        let mime = if tags.is_some() {
            use image::ImageEncoder;
            image::codecs::png::PngEncoder::new_with_quality(
                &mut g.bin,
                image::codecs::png::CompressionType::Fast,
                image::codecs::png::FilterType::Sub,
            )
            .write_image(
                mesh.fabric.as_raw(),
                mesh.fabric.width(),
                mesh.fabric.height(),
                ExtendedColorType::Rgb8,
            )?;
            "image/png"
        } else {
            JpegEncoder::new_with_quality(&mut g.bin, 96).encode(
                mesh.fabric.as_raw(),
                mesh.fabric.width(),
                mesh.fabric.height(),
                ExtendedColorType::Rgb8,
            )?;
            "image/jpeg"
        };
        let view = g.finish_view(before);
        images.push(json!({"bufferView":view,"mimeType":mime}));
        let base_index = textures.len();
        textures.push(json!({"source":base_index,"sampler":0}));
        let mut pbr = json!({"baseColorTexture":{"index":base_index},"metallicFactor":0,"roughnessFactor":0.92});
        let mut extras = json!({});
        if let Some(mr) = &mesh.mr {
            use image::ImageEncoder;
            let offset = g.bin.len();
            image::codecs::png::PngEncoder::new_with_quality(
                &mut g.bin,
                image::codecs::png::CompressionType::Fast,
                image::codecs::png::FilterType::Sub,
            )
            .write_image(
                mr.as_raw(),
                mr.width(),
                mr.height(),
                ExtendedColorType::Rgb8,
            )?;
            let b = g.finish_view(offset);
            let id = textures.len();
            images.push(json!({"bufferView":b,"mimeType":"image/png"}));
            textures.push(json!({"source":id,"sampler":0}));
            pbr["metallicRoughnessTexture"] = json!({"index":id});
            pbr["roughnessFactor"] = json!(1.0);
            let split = mesh.profile.as_ref().map_or(1., |p| p.0);
            extras = json!({"frontEnd":split*0.5,"sideStart":split,"roughness":"inferred","rear":"inferred","wall":mesh.wall.as_ref().map(|w|json!({"source":"inferred","start_v":w.original_height}))});
        }
        materials.push(json!({"name":mesh.name,"doubleSided":mesh.double_sided,"pbrMetallicRoughness":pbr,"extras":extras}));
        let (positions, normals, coords, indices) = mesh.gltf_vertices();
        let n = positions.len();
        let vecdata = |p: &Vec3| p.to_array().into_iter().map(f32::to_le_bytes);
        let pos = g.attribute("VEC3", n, positions.iter().flat_map(vecdata));
        let lo = mesh
            .xyz
            .iter()
            .copied()
            .fold(Vec3::splat(f32::INFINITY), Vec3::min);
        let hi = mesh
            .xyz
            .iter()
            .copied()
            .fold(Vec3::splat(f32::NEG_INFINITY), Vec3::max);
        g.attributes[pos]["min"] = json!(lo.to_array());
        g.attributes[pos]["max"] = json!(hi.to_array());
        let norm = g.attribute("VEC3", n, normals.iter().flat_map(vecdata));
        let uv = g.attribute("VEC2", n, coords.iter().flatten().map(|n| n.to_le_bytes()));
        let idx = g.attribute(
            "SCALAR",
            indices.len(),
            indices.iter().map(|n| n.to_le_bytes()),
        );
        nodes.push(json!({"name":mesh.name,"mesh":mi,"translation":offset.to_array(),"scale":[scale,scale,scale]}));
        if let Some(tags) = tags {
            nodes[mi]["extras"] = tags[mi].clone();
        }
        shapes.push(json!({"name":mesh.name,"primitives":[{"attributes":{"POSITION":pos,"NORMAL":norm,"TEXCOORD_0":uv},"indices":idx,"material":mi}]}));
    }
    let obj = json!({"asset":{"version":"2.0","generator":"BlueDraft Spatial"},"scene":0,
        "scenes":[{"nodes":(0..parts.len()).collect::<Vec<_>>()}],"nodes":nodes,"meshes":shapes,"materials":materials,
        "images":images,"textures":textures,"samplers":[{"wrapS":33071,"wrapT":33071}],
        "buffers":[{"byteLength":g.bin.len()}],"bufferViews":g.views,"accessors":g.attributes});
    let mut j = serde_json::to_vec(&obj)?;
    while j.len() % 4 != 0 {
        j.push(b' ')
    }
    let mut out = Vec::with_capacity(28 + j.len() + g.bin.len());
    for n in [
        0x46546c67u32,
        2,
        (28 + j.len() + g.bin.len()) as u32,
        j.len() as u32,
        0x4e4f534a,
    ] {
        out.extend(n.to_le_bytes())
    }
    out.extend(j);
    out.extend((g.bin.len() as u32).to_le_bytes());
    out.extend(0x004e4942u32.to_le_bytes());
    out.extend(g.bin);
    write_new(path, &out)
}
