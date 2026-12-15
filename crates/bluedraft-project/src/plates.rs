//! Resolve the same local image channels as the Rust baker. Built-ins live in
//! the baker binary. Do not glob entire material directories into a project.
use anyhow::{Context, Result};
use serde_json::Value;
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

const DIRECT: [&str; 4] = ["base_color_map", "normal_map", "orm_map", "emissive_map"];

pub fn recipe(path: &Path, bytes: &[u8]) -> Result<Value> {
    if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
    {
        Ok(toml::from_str(std::str::from_utf8(bytes)?)?)
    } else {
        Ok(serde_json::from_slice(bytes)?)
    }
}

// Local absolute maps must become paths relative to the recipe that owns
// them, including when packing a nested blueprint. Never read external files.
pub(crate) fn rebase_maps(config: &mut Value, base: &Path) -> Result<()> {
    let rebase = |map: &mut Value| -> Result<()> {
        let Some(name) = map.as_str().filter(|s| !s.is_empty()) else {
            return Ok(());
        };
        let path = Path::new(name);
        let relative = if path.is_absolute() {
            path.strip_prefix(base)
                .context("map lies outside the recipe directory")?
        } else {
            path
        };
        let key = relative.to_str().context("invalid map path")?;
        super::safe(key)?;
        if path.is_absolute() {
            *map = Value::String(key.to_owned());
        }
        Ok(())
    };
    for section in ["styles", "part_styles"] {
        if let Some(styles) = config.get_mut(section).and_then(Value::as_object_mut) {
            for style in styles.values_mut() {
                for channel in DIRECT {
                    if let Some(map) = style.get_mut(channel) {
                        rebase(map)?;
                        if let Some(name) = map.as_str().filter(|s| !s.is_empty()) {
                            let ext = Path::new(name)
                                .extension()
                                .and_then(|x| x.to_str())
                                .unwrap_or("");
                            anyhow::ensure!(
                                ["png", "jpeg", "jpg", "webp"]
                                    .iter()
                                    .any(|e| ext.eq_ignore_ascii_case(e)),
                                "unsupported direct texture: {name}"
                            );
                        }
                    }
                }
            }
        }
    }
    if let Some(decals) = config.get_mut("decals").and_then(Value::as_array_mut) {
        for decal in decals {
            if let Some(map) = decal.get_mut("map") {
                map.as_str()
                    .filter(|s| !s.is_empty())
                    .context("invalid decal map")?;
                rebase(map)?;
            }
        }
    }
    Ok(())
}

/// All referenced maps, whether the Baker embeds them directly, projects
/// them into an atlas or applies a decal. Share this set with the build DAG.
pub fn inputs(config: &Value, base: &Path) -> Result<BTreeSet<PathBuf>> {
    let mut result = BTreeSet::new();
    if let Some(decals) = config["decals"].as_array() {
        for decal in decals {
            if let Some(file) = decal["map"].as_str() {
                result.insert(base.join(file));
            }
        }
    }
    let styles = ["styles", "part_styles"]
        .into_iter()
        .filter_map(|key| config[key].as_object())
        .flat_map(|s| s.values());
    for style in styles {
        for channel in DIRECT {
            if let Some(file) = style[channel].as_str().filter(|s| !s.is_empty()) {
                result.insert(base.join(file));
            }
        }
        let plate = &style["plate"];
        if !plate.is_object() {
            continue;
        }
        let mut channels: [Option<PathBuf>; 3] = Default::default();
        if let Some(dir) = plate["dir"].as_str().filter(|d| !d.starts_with("builtin:")) {
            let path = base.join(dir);
            if path.is_dir() || !path.parent().is_some_and(|p| p.ends_with("baker/plates")) {
                let mut files = fs::read_dir(&path)
                    .with_context(|| format!("reading plate {}", path.display()))?
                    .collect::<std::io::Result<Vec<_>>>()?;
                files.sort_by_key(|e| e.file_name());
                for entry in files {
                    let name = entry.file_name().to_string_lossy().to_lowercase();
                    if ![".png", ".jpg", ".jpeg", ".webp"]
                        .iter()
                        .any(|s| name.ends_with(s))
                        || !entry.path().is_file()
                    {
                        continue;
                    }
                    for (i, names) in [
                        &["albedo", "basecolor", "diffuse"][..],
                        &["normal", "nrm"],
                        &["orm", "metalrough", "roughness"],
                    ]
                    .iter()
                    .enumerate()
                    {
                        if channels[i].is_none() && names.iter().any(|s| name.contains(s)) {
                            channels[i] = Some(entry.path());
                            break;
                        }
                    }
                }
            }
        }
        for (i, name) in ["albedo", "normal", "orm"].iter().enumerate() {
            if let Some(map) = plate[*name].as_str() {
                channels[i] = Some(base.join(map));
            }
        }
        result.extend(channels.into_iter().flatten());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Project;
    use serde_json::json;

    fn project_dir(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("bd-map-{tag}-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        root.canonicalize().unwrap()
    }

    const SPEC: &str = "[meta]\nname='map test'\n[envelope]\nwidth=1\nheight=1\ndepth=1\n";

    #[test]
    fn pack_nested_materials_roundtrips_only_declared_maps() {
        let root = project_dir("nested");
        let dir = root.join("textures");
        fs::create_dir(&dir).unwrap();
        let spec = root.join("sample.bp.toml");
        fs::write(
            &spec,
            format!("{SPEC}[build]\nbake_config='textures/paint.toml'\n"),
        )
        .unwrap();
        for name in [
            "color.png",
            "n.jpg",
            "orm.webp",
            "led.jpeg",
            "label.png",
            "private.png",
        ] {
            fs::write(dir.join(name), name.as_bytes()).unwrap();
        }
        let local = dir.join("color.png");
        fs::write(
            dir.join("paint.toml"),
            format!(
                r#"[styles.main]
base_color_map='{}'
normal_map='n.jpg'
[part_styles."glass*"]
orm_map='orm.webp'
emissive_map='led.jpeg'
[[decals]]
map='label.png'
"#,
                local.display()
            ),
        )
        .unwrap();
        let packed = Project::pack(&spec, &[]).unwrap();
        assert_eq!(packed.files.len(), 7);
        let copy = root.join("copy");
        let unpacked = packed.unpack(&copy).unwrap();
        assert!(!copy.join("textures/private.png").exists());
        assert_eq!(
            fs::read(copy.join("textures/color.png")).unwrap(),
            b"color.png"
        );
        let map = copy.join("textures/paint.toml");
        assert_eq!(
            recipe(&map, &fs::read(&map).unwrap()).unwrap()["styles"]["main"]["base_color_map"],
            "color.png"
        );
        assert_eq!(
            Project::pack(&unpacked, &[]).unwrap().revision,
            packed.revision
        );
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn project_map_rejects_missing_escaped_and_linked_files() {
        let root = project_dir("unsafe");
        let dir = root.join("src");
        fs::create_dir(&dir).unwrap();
        let spec = dir.join("sample.bp.toml");
        fs::write(&spec, SPEC).unwrap();
        let outer = root.join("outer.png");
        fs::write(&outer, b"outside").unwrap();
        fs::write(dir.join("private.txt"), b"private").unwrap();
        let assert_rejected = |file: &str| {
            let value = json!({"styles":{"x":{"base_color_map":file}}});
            fs::write(dir.join("bake_config.json"), value.to_string()).unwrap();
            assert!(Project::pack(&spec, &[]).is_err(), "accepted {file}");
        };
        for name in [
            "missing.png",
            "../outer.png",
            "private.txt",
            outer.to_str().unwrap(),
        ] {
            assert_rejected(name);
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(outer, dir.join("link.png")).unwrap();
            assert_rejected("link.png");
        }
        fs::remove_dir_all(&root).unwrap();
    }
    #[test]
    fn resolves_only_selected_channels_and_honours_explicit_overrides() {
        let dir = std::env::temp_dir().join(format!("bd-plates-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        for file in [
            "albedo.png",
            "diffuse.jpg",
            "normal.webp",
            "orm.png",
            "notes.txt",
            "unused.jpg",
        ] {
            fs::write(dir.join(file), b"test").unwrap();
        }
        let cfg = json!({"styles":{"a":{"plate":{"dir":".","albedo":"diffuse.jpg"}},
            "b":{"plate":{"dir":"builtin:embedded"}}}});
        let all = inputs(&cfg, &dir).unwrap();
        assert_eq!(
            all,
            ["diffuse.jpg", "normal.webp", "orm.png"]
                .map(|f| dir.join(f))
                .into_iter()
                .collect()
        );
        fs::remove_dir_all(dir).unwrap();
    }
}
