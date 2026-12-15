//! Bake-stage dependency tracking and optional per-project reuse of PNG atlases.
//! The complete baked GLB is reusable only when **all** inputs match. On a
//! miss the native Baker itself decides which individual atlases are unchanged.
use super::{atlas_store, baker_command, hash_file_into, sha256_hex, Sha256};
use anyhow::{Context, Result};
use bluedraft_project::plates;
use std::{
    collections::BTreeSet,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const CACHE: &str = "BLUEDRAFT_BAKER_CACHE";

/// Return whether the recipe can take the standalone atlas path. Leave
/// validation of unrecognized formats to the configured baker.
pub(super) fn hash_recipe(
    h: &mut Sha256,
    work: &Path,
    recipe: &Path,
    layout: Option<&[u8]>,
) -> Result<bool> {
    let (config, base) = if let Some(data) = layout {
        h.update(b"layout-bake-v1:");
        h.update(data);
        (serde_json::from_slice(data).ok(), work)
    } else {
        let data = fs::read(recipe).with_context(|| format!("reading {:?}", recipe))?;
        h.update(&(data.len() as u64).to_le_bytes());
        h.update(&data);
        (
            plates::recipe(recipe, &data).ok(),
            recipe.parent().unwrap_or(work),
        )
    };
    let mut files = BTreeSet::new();
    if let Some(cfg) = &config {
        files.extend(plates::inputs(cfg, base)?);
    }
    // Preserve implicit inputs of legacy decal generators and optical scripts.
    let decals = work.join("decals");
    if decals.is_dir() {
        for entry in fs::read_dir(decals)? {
            let path = entry?.path();
            if path.is_file() {
                files.insert(path);
            }
        }
    }
    for path in files {
        let name = path.as_os_str().as_encoded_bytes();
        h.update(&(name.len() as u64).to_le_bytes());
        h.update(name);
        // A style can be inactive for this mesh. Track absence, and leave
        // missing *required* map diagnostics to the Baker.
        let exists = path.try_exists()?;
        h.update(&[u8::from(exists)]);
        if exists {
            hash_file_into(h, &path)?;
        }
    }
    Ok(config.is_some_and(|c| c["decals"].as_array().is_none_or(Vec::is_empty)))
}

fn cache_root() -> Option<PathBuf> {
    let absolute = |var| {
        env::var_os(var)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    absolute("XDG_CACHE_HOME").or_else(|| {
        if cfg!(windows) {
            absolute("LOCALAPPDATA")
        } else {
            absolute("HOME").map(|home| {
                home.join(if cfg!(target_os = "macos") {
                    "Library/Caches"
                } else {
                    ".cache"
                })
            })
        }
    })
}

fn local_dir(root: &Path, spec: &Path) -> Option<PathBuf> {
    // No cache inside the project, including when an environment points there.
    let dir = root
        .join("bluedraft/atlases/managed-v1")
        .join(sha256_hex(spec.as_os_str().as_encoded_bytes()));
    (!dir.starts_with(spec.parent()?)).then_some(dir)
}

pub(super) fn configure(
    cmd: &mut Command,
    spec: &Path,
    force: bool,
    eligible: bool,
) -> Option<atlas_store::Store> {
    if force {
        // Force a real bake even when the caller normally opts into a shared cache.
        cmd.env_remove(CACHE);
        return None;
    }
    // The native tool reads its own override. An explicit empty value opts out.
    if !eligible || env::var_os(CACHE).is_some() {
        return None;
    }
    let setting = env::var_os("BLUEDRAFT_ATLAS_CACHE_MIB");
    let limit = atlas_store::limit(setting.as_deref().map(|s| s.to_str().unwrap_or("")))?;
    let root = cache_root()?;
    let ancestor = root.ancestors().find(|p| p.exists())?;
    let base = ancestor
        .canonicalize()
        .ok()?
        .join(root.strip_prefix(ancestor).ok()?);
    let dir = local_dir(&base, spec)?;
    // Version strings alone cannot distinguish two locally built releases.
    // Probe only a trusted native executable on an actual bake-stage miss.
    let supported = baker_command(Path::new(cmd.get_program()))
        .arg("--help")
        .output()
        .is_ok_and(|out| {
            out.status.success()
                && String::from_utf8_lossy(&out.stdout)
                    .split_ascii_whitespace()
                    .any(|s| s == "--atlas-cache")
        });
    if !supported {
        return None;
    }
    let store = atlas_store::Store::start(&dir, limit).ok()?;
    cmd.arg("--atlas-cache").arg(dir);
    Some(store)
}

// Best effort, never used for correctness or deciding which stages to skip.
pub(super) fn report(detail: &mut String, stdout: &[u8]) {
    let output = String::from_utf8_lossy(stdout);
    let hits = output
        .lines()
        .filter(|l| l.trim() == "Atlas cache hit")
        .count();
    let total = output.lines().filter(|l| l.starts_with("Atlas '")).count();
    if hits > 0 && hits <= total {
        detail.push_str(&format!(" ({hits}/{total} atlases reused)"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn named_and_inline_styles_and_external_decals_resolve_from_the_recipe() {
        let base = Path::new("root/config");
        let cfg = json!({
            "styles":{"x":{"base_color_map":"paint.png","normal_map":"normal.png","plate":{"dir":"builtin:example"}}},
            "part_styles":{"mesh*":{"orm_map":"orm.png","emissive_map":"lamp.png","plate":{"normal":"foil.png"}}, "y":"x"},
            "decals":[{"map":"markings/label.png"}]
        });
        assert_eq!(
            plates::inputs(&cfg, base).unwrap(),
            [
                "paint.png",
                "normal.png",
                "orm.png",
                "lamp.png",
                "foil.png",
                "markings/label.png"
            ]
            .map(|f| base.join(f))
            .into_iter()
            .collect()
        );
    }

    #[test]
    fn changed_map_pixels_force_rebake_even_at_same_length() {
        let root = env::temp_dir().join(format!(
            "bd-bake-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let config = root.join("bake.toml");
        fs::write(&config, "[styles.x]\nbase_color_map = 'paint.png'\n").unwrap();
        let layout = br#"{"part_styles":{"*":{"normal_map":"paint.png"}}}"#;
        let key = |data: Option<&[u8]>| {
            let mut h = Sha256::new();
            assert!(hash_recipe(&mut h, &root, &config, data).unwrap());
            h.finish_hex()
        };
        let both = || (key(None), key(Some(layout)));
        let missing = both();
        let map = root.join("paint.png");
        fs::write(&map, b"abc").unwrap();
        let first = both();
        fs::write(&map, b"def").unwrap();
        let changed = both();
        assert_ne!(first.0, missing.0);
        assert_ne!(first.1, missing.1);
        assert_ne!(first.0, changed.0);
        assert_ne!(first.1, changed.1);
        fs::write(&map, b"abc").unwrap();
        assert_eq!(first, both());
        assert!(!hash_recipe(
            &mut Sha256::new(),
            &root,
            &config,
            Some(br#"{"decals":[{"map":"paint.png"}]}"#)
        )
        .unwrap());
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn caches_are_scoped_to_the_spec_and_kept_out_of_the_project() {
        let root = Path::new("cache");
        let spec = Path::new("project/sample.bp.toml");
        let first = local_dir(root, spec).unwrap();
        assert_eq!(first, local_dir(root, spec).unwrap());
        assert_ne!(
            first,
            local_dir(root, Path::new("other/sample.bp.toml")).unwrap()
        );
        assert!(local_dir(Path::new("project/caches"), spec).is_none());
        let mut cmd = Command::new("inactive");
        configure(&mut cmd, spec, true, true);
        assert!(cmd.get_envs().any(|(k, v)| k == CACHE && v.is_none()));
        assert_eq!(cmd.get_args().count(), 0);
    }

    #[test]
    fn cache_hits_are_reported_only_when_observed() {
        let mut line = String::new();
        report(&mut line, b"old baker\n");
        assert_eq!(line, "");
        report(
            &mut line,
            b"Atlas 'a' (512px): parts=1\n  Atlas cache hit\nAtlas 'b' (512px): parts=2\n",
        );
        assert_eq!(line, " (1/2 atlases reused)");
    }
}
