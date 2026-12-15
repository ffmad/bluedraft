//! Compact, self-contained terrain geometry for authoring and interchange.
//! Keep the parametric file. glTF cannot carry the editable brush history.
use crate::{
    noise::{mix, noise, smooth},
    Field,
};
use serde_json::{json, Value};
fn add(b: &mut Vec<u8>, v: f32) {
    b.extend_from_slice(&v.to_le_bytes())
}
fn u32le(b: &mut Vec<u8>, v: usize) {
    b.extend_from_slice(&(v as u32).to_le_bytes())
}
fn push_chunk(b: &mut Vec<u8>, kind: &[u8], v: &[u8]) {
    u32le(b, v.len());
    b.extend_from_slice(kind);
    b.extend_from_slice(v);
}
fn colour(f: &Field, i: usize, normal: f32, snow: f32, wet: f32) -> [u8; 4] {
    let x = (i % f.n) as f32;
    let z = (i / f.n) as f32;
    let k = noise(x * 0.041, z * 0.041, 213);
    let [rock, soil, white, water] = f.paint[i];
    let [edge, d, _, style] = f.path[i];
    let on_path = smooth(0.26, -0.28, edge);
    let dirt = [0.23, 0.182, 0.135];
    let stone = [0.117, 0.128, 0.149];
    let grass = [0.115, 0.168, 0.084];
    let dark = [0.055, 0.061, 0.07];
    let frost = [0.78, 0.845, 0.95];
    let surface = if style == 2. {
        dirt
    } else if style == 3. {
        [0.035, 0.127, 0.173]
    } else if style == 4. {
        [0.15, 0.16, 0.17]
    } else {
        dark
    };
    let incline = smooth(0.89, 0.58, normal);
    let natural = (snow * 1.42 - 0.12 + (k - 0.5) * 0.46 - incline * 0.76).clamp(0., 1.);
    let deposited = smooth(0., 0.47, natural) * natural;
    let ice_edge = smooth(-1.35, 0., edge);
    let shoulder = smooth(1.2, 4., d.abs());
    let contrast = 0.91 + noise(x * 0.39, z * 0.39, 41) * 0.16;
    let mut rgba = [255; 4];
    for j in 0..3 {
        let ground = mix(
            mix(dirt[j], grass[j], smooth(0.28, 0.84, k)),
            stone[j],
            incline,
        );
        let mut c = mix(ground, frost[j], deposited) * (1. - 0.22 * wet);
        let asphalt = mix(
            surface[j] * (1. - wet * 0.51),
            frost[j],
            (ice_edge * 0.33 + shoulder * 0.04) * snow,
        );
        c = mix(c, asphalt, on_path);
        let weights = rock + soil + white + water;
        let c = c * (1. - weights)
            + stone[j] * rock
            + dirt[j] * soil
            + frost[j] * white
            + [0.029, 0.092, 0.15][j] * water;
        rgba[j] = (255. * c * f.ao[i] * contrast).round().clamp(0., 255.) as u8;
    }
    rgba
}
pub fn terrain_glb(f: &Field, title: &str, snow: f32, wet: f32) -> Result<Vec<u8>, String> {
    let mut bin = vec![];
    let n = f.n;
    let mut ids = vec![usize::MAX; n * n];
    let mut vertex = Vec::with_capacity(n * n);
    let mut indices = Vec::with_capacity(6 * (n - 1) * (n - 1));
    for z in 0..n - 1 {
        for x in 0..n - 1 {
            let i = z * n + x;
            for tri in [[i, i + n, i + 1], [i + n + 1, i + 1, i + n]] {
                if tri.iter().any(|&j| f.mask[j] > 0.) {
                    continue;
                }
                for j in tri {
                    if ids[j] == usize::MAX {
                        ids[j] = vertex.len();
                        vertex.push(j)
                    }
                    indices.push(ids[j]);
                }
            }
        }
    }
    if indices.is_empty() {
        return Err("Every surface was cut away".into());
    }
    let count = vertex.len();
    let pitch = f.pitch();
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for &i in &vertex {
        let p = [
            (i % n) as f32 * pitch - f.span * 0.5,
            f.y[i],
            (i / n) as f32 * pitch - f.span * 0.5,
        ];
        for j in 0..3 {
            add(&mut bin, p[j]);
            min[j] = min[j].min(p[j]);
            max[j] = max[j].max(p[j]);
        }
    }
    let mut colours = Vec::with_capacity(4 * count);
    for &i in &vertex {
        let l = if i % n > 0 { i - 1 } else { i };
        let r = if i % n + 1 < n { i + 1 } else { i };
        let u = i.saturating_sub(n);
        let u = if i >= n { u } else { i };
        let v = if i + n < n * n { i + n } else { i };
        let gx = (f.y[r] - f.y[l]) / ((r - l) as f32 * pitch);
        let gz = (f.y[v] - f.y[u]) / (((v - u) / n) as f32 * pitch);
        let inv = 1. / (gx * gx + gz * gz + 1.).sqrt();
        for k in [-gx * inv, inv, -gz * inv] {
            add(&mut bin, k)
        }
        colours.extend_from_slice(&colour(f, i, inv, snow.clamp(0., 1.), wet.clamp(0., 1.)));
    }
    bin.extend_from_slice(&colours);
    for &i in &indices {
        u32le(&mut bin, i)
    }
    let v = json!({
        "asset":{"version":"2.0","generator":"BlueDraft Environment"},
        "scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":title,"mesh":0}],
        "meshes":[{"name":"Terrain","primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"COLOR_0":2},"indices":3,"material":0}]}],
        "materials":[{"name":"Ground","pbrMetallicRoughness":{"metallicFactor":0.0,"roughnessFactor":0.84}}],
        "buffers":[{"byteLength":bin.len()}],
        "bufferViews":[{"buffer":0,"byteLength":12*count,"target":34962},
                       {"buffer":0,"byteOffset":12*count,"byteLength":12*count,"target":34962},
                       {"buffer":0,"byteOffset":24*count,"byteLength":4*count,"target":34962},
                       {"buffer":0,"byteOffset":28*count,"byteLength":4*indices.len(),"target":34963}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":count,"type":"VEC3","min":min,"max":max},
                     {"bufferView":1,"componentType":5126,"count":count,"type":"VEC3"},
                     {"bufferView":2,"componentType":5121,"count":count,"normalized":true,"type":"VEC4"},
                     {"bufferView":3,"componentType":5125,"count":indices.len(),"type":"SCALAR"}]
    });
    let mut meta = serde_json::to_vec(&v).map_err(|e| e.to_string())?;
    while meta.len() % 4 != 0 {
        meta.push(b' ')
    }
    let size = 28 + meta.len() + bin.len();
    let mut glb = Vec::with_capacity(size);
    glb.extend_from_slice(b"glTF");
    u32le(&mut glb, 2);
    u32le(&mut glb, size);
    push_chunk(&mut glb, b"JSON", &meta);
    push_chunk(&mut glb, b"BIN\0", &bin);
    Ok(glb)
}
pub fn summary(field: &Field) -> Value {
    let (lo, hi) = field
        .y
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    let routes = field
        .routes
        .iter()
        .map(|r| {
            let length = r.last().map(|p| p.s).unwrap_or(0.);
            let grade = r.iter().map(|s| s.grade.abs()).fold(0., f32::max);
            json!({"samples":r.len(),"length_m":length,"max_grade":grade})
        })
        .collect::<Vec<_>>();
    json!({"schema":1,"axis":"Y-up","span_m":field.span,"pitch_m":field.pitch(),"side":field.n,"range_m":[lo,hi],"routes":routes,"instances":field.dressing.len(),"cut_samples":field.mask.iter().filter(|&&m|m>0.).count()})
}
