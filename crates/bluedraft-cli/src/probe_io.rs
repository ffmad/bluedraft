// Shared by the CLI and the read-only stdio tool. Both subjects are already
// registered. Never fit a box, choose an axis, or guess the scale of an OBJ.
use anyhow::{bail, ensure, Context, Result};
use bluedraft_core::{
    digest::sha256_hex,
    mesh::{load_glb_meshes, load_obj_mesh, TriMesh},
    source_probe::source_probe,
};
use serde_json::{json, Value};
use std::path::Path;

pub fn read_file(path: &Path, limit: u64) -> Result<Vec<u8>> {
    use std::io::Read;
    ensure!(path.is_file(), "expected a regular file");
    let mut bytes = vec![];
    std::fs::File::open(path)?
        .take(limit + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= limit,
        "probe input exceeds byte budget"
    );
    Ok(bytes)
}

fn check_glb(data: &[u8]) -> Result<()> {
    ensure!(
        data.len() >= 20 && data.starts_with(b"glTF") && &data[16..20] == b"JSON",
        "expected embedded GLB"
    );
    let len = u32::from_le_bytes(data[12..16].try_into()?) as usize;
    let doc: Value = serde_json::from_slice(data.get(20..20 + len).context("truncated GLB")?)?;
    ensure!(
        doc["scenes"].as_array().is_some_and(|s| s.len() == 1),
        "probe a single scene"
    );
    ensure!(
        doc["buffers"]
            .as_array()
            .is_some_and(|b| b.len() == 1 && b[0].get("uri").is_none()),
        "use one embedded buffer"
    );
    ensure!(
        doc.get("skins").is_none() && doc.get("animations").is_none(),
        "freeze a static comparison pose first"
    );
    let nodes = doc["nodes"].as_array().context("missing scene nodes")?;
    let mut stack = doc["scenes"][0]["nodes"]
        .as_array()
        .context("missing scene roots")?
        .clone();
    let mut seen = std::collections::HashSet::new();
    let mut visible_mesh = false;
    while let Some(v) = stack.pop() {
        let i = v.as_u64().context("invalid scene node")? as usize;
        ensure!(seen.insert(i), "scene must be a tree");
        let node = nodes.get(i).context("missing scene node")?;
        if let Some(children) = node["children"].as_array() {
            stack.extend(children.iter().cloned());
        }
        ensure!(
            node["extensions"].get("EXT_mesh_gpu_instancing").is_none(),
            "bake instances before comparison"
        );
        visible_mesh |= node["mesh"].as_u64().is_some();
    }
    ensure!(visible_mesh, "no mesh in active scene");
    for mesh in doc["meshes"].as_array().context("missing meshes")? {
        for p in mesh["primitives"]
            .as_array()
            .context("missing primitives")?
        {
            ensure!(
                p.get("targets").is_none()
                    && p["mode"].as_u64().unwrap_or(4) == 4
                    && p["extensions"].get("KHR_draco_mesh_compression").is_none(),
                "only static, uncompressed triangle primitives are supported"
            );
        }
    }
    for view in doc["bufferViews"]
        .as_array()
        .context("missing buffer views")?
    {
        ensure!(
            view["extensions"].get("EXT_meshopt_compression").is_none(),
            "decompress before probing"
        );
    }
    Ok(())
}

fn check_obj(data: &[u8]) -> Result<()> {
    let mut vertices = 0i64;
    let mut faces = 0usize;
    for line in std::str::from_utf8(data)?.lines() {
        let line = line.trim();
        let mut tokens = line.split_whitespace();
        match tokens.next() {
            Some("v") => {
                ensure!(
                    line.starts_with("v "),
                    "use a space after OBJ vertex prefix"
                );
                for _ in 0..3 {
                    ensure!(
                        tokens
                            .next()
                            .context("missing vertex")?
                            .parse::<f64>()?
                            .is_finite(),
                        "bad vertex"
                    );
                }
                vertices += 1;
            }
            Some("f") => {
                ensure!(line.starts_with("f "), "use a space after OBJ face prefix");
                // The shared OBJ reader would interpret numbers in a trailing
                // comment as additional corners of a fan.
                ensure!(!line.contains('#'), "put OBJ comments on their own lines");
                let mut n = 0;
                for t in tokens {
                    let id = t.split('/').next().context("bad face")?.parse::<i64>()?;
                    ensure!(
                        id != 0 && (-vertices..=vertices).contains(&id),
                        "bad OBJ index"
                    );
                    n += 1;
                }
                ensure!(n == 3, "triangulate OBJ before measuring");
                faces += 1;
            }
            _ => {}
        }
    }
    ensure!(
        faces > 0 && faces <= 1_000_000 && vertices <= 3_000_000,
        "missing or oversized triangles"
    );
    Ok(())
}

fn load(path: &Path, relative: bool, units: Option<&str>) -> Result<(Vec<TriMesh>, String)> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let bytes = read_file(path, 64 * 1024 * 1024)?;
    let hash = sha256_hex(&bytes);
    let meshes = match ext.as_str() {
        "glb" => {
            check_glb(&bytes)?;
            load_glb_meshes(path, if relative { 1.0 } else { 1000.0 })?
        }
        "obj" => {
            check_obj(&bytes)?;
            let scale=match (relative,units){
                (true,None)|(false,Some("mm"))=>1.0,
                (false,Some("cm"))=>10.0,
                (false,Some("m"))=>1000.0,
                _=>bail!("metric OBJ needs input_units mm, cm or m. Relative inputs must use a common unitless frame")
            };
            vec![load_obj_mesh(path, scale)?]
        }
        _ => bail!("use a self-contained static GLB or triangulated OBJ"),
    };
    ensure!(
        sha256_hex(&read_file(path, 64 * 1024 * 1024)?) == hash,
        "input changed during measurement"
    );
    Ok((meshes, hash))
}

pub fn run(reference: &Path, candidate: &Path, mut options: Value) -> Result<Value> {
    let options_hash = sha256_hex(&serde_json::to_vec(&options)?);
    let map = options.as_object_mut().context("expected options object")?;
    let unit = map.remove("input_units");
    let units = unit
        .as_ref()
        .map(|s| s.as_str().context("invalid input_units"))
        .transpose()?;
    let relative = match map.get("scale_mode").and_then(Value::as_str) {
        Some("relative") => true,
        Some("metric") => false,
        _ => bail!("set scale_mode to metric or relative"),
    };
    let is_obj = |p: &Path| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("obj"));
    ensure!(
        !relative || is_obj(reference) == is_obj(candidate),
        "relative meshes must use the same coordinate convention"
    );
    ensure!(
        units.is_none() || is_obj(reference) || is_obj(candidate),
        "GLB already specifies metres"
    );
    ensure!(
        map.keys().all(|k| matches!(
            k.as_str(),
            "views" | "scale_mode" | "resolution" | "slices" | "max_peaks"
        )),
        "unknown probe option"
    );
    let (a, ah) = load(reference, relative, units).context("loading reference")?;
    let (b, bh) = load(candidate, relative, units).context("loading candidate")?;
    let mut report = source_probe(&a, &b, &options)?;
    report["source_binding"] = json!({"reference_sha256":ah,"candidate_sha256":bh,
        "options_sha256":options_hash,"frame":"Y-up","pose":"rest"});
    Ok(report)
}
