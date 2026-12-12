//! Local tool discovery. Resolves executables without installing anything.
use std::{
    path::{Path, PathBuf},
    process::Command,
};

pub fn find_in_path(bin: &str) -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(bin);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

pub fn find_ktx_binary() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("KTX") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Some(p) = find_in_path("ktx") {
        return Some(p);
    }
    if let Ok(cwd) = std::env::current_dir() {
        let local = cwd.join(".cache/ktx/bin/ktx");
        if local.is_file() {
            return Some(local);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        for rel in [".local/share/ktx/bin/ktx", ".local/bin/ktx"] {
            let cand = PathBuf::from(&home).join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

pub fn find_optimizer_script() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("BLUEDRAFT_OPTIMIZE_GLB") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Ok(real) = std::fs::canonicalize(&exe) {
            // <repo>/target/release/bluedraft -> <repo>/scripts/optimize_glb.mjs
            if let Some(root) = real
                .parent()
                .and_then(|p| p.parent())
                .and_then(|p| p.parent())
            {
                let cand = root.join("scripts/optimize_glb.mjs");
                if cand.is_file() {
                    return Some(cand);
                }
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let cand = PathBuf::from(home).join(".local/share/bluedraft/scripts/optimize_glb.mjs");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

// Search relative to the running binary, never the untrusted project folder.
fn sibling(relative: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
    let checkout = exe
        .ancestors()
        .find(|dir| dir.join("crates/bluedraft-toolchain/Cargo.toml").is_file())?;
    let path = checkout.parent()?.join(relative);
    path.is_file().then_some(path)
}

fn configured(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

pub fn resolve_ecad_runner(dir: &Path, explicit: Option<&str>) -> Option<PathBuf> {
    explicit
        .map(|s| dir.join(s))
        .or_else(|| configured("BLUEDRAFT_ECAD_RUNNER"))
        .or_else(|| find_in_path("bluedraft-ecad"))
        .or_else(|| sibling("bluedraft-companion/server/ecad-runner.mjs"))
        .or_else(|| configured("HOME").map(|h| h.join(".local/bin/bluedraft-ecad")))
        .filter(|p| p.is_file())
}

/// A project override and the legacy Python environment setting retain priority.
/// Missing explicit overrides must not silently select a different baker.
pub fn resolve_baker(dir: &Path, explicit: Option<&str>) -> Option<PathBuf> {
    let name = format!("bluedraft-baker{}", std::env::consts::EXE_SUFFIX);
    let p = explicit
        .map(|s| dir.join(s))
        .or_else(|| configured("BLUEDRAFT_BAKER_SCRIPT"))
        .or_else(|| configured("BLUEDRAFT_BAKER"))
        .or_else(|| find_in_path(&name))
        .or_else(|| sibling(&format!("bluedraft-baker/target/release/{name}")))
        .or_else(|| sibling(&format!("bluedraft-baker/target/debug/{name}")))?;
    p.canonicalize().ok().filter(|p| p.is_file())
}

pub fn baker_command(program: &Path) -> Command {
    if program.extension().and_then(|s| s.to_str()) == Some("py") {
        let mut cmd = Command::new("python3");
        cmd.arg(program);
        cmd
    } else {
        let mut cmd = Command::new(program);
        cmd.arg("bake");
        cmd
    }
}

/// The native executable embeds the plate library and all baking kernels.
/// Only a user-supplied legacy script can still have external helpers.
pub fn baker_inputs(program: &Path) -> Vec<PathBuf> {
    let mut paths = vec![program.to_owned()];
    if !program
        .file_name()
        .is_some_and(|n| n == "bake_pbr_atlas.py")
    {
        return paths;
    }
    let Some(base) = program.parent() else {
        return paths;
    };
    for name in [
        "__init__.py",
        "cli.py",
        "bake_pbr_atlas.py",
        "bake_kernels.c",
    ] {
        let path = base.join(name);
        if path != program && path.is_file() {
            paths.push(path)
        }
    }
    let mut textures = Vec::new();
    if let Ok(groups) = base.join("plates").read_dir() {
        for group in groups.flatten() {
            if let Ok(files) = group.path().read_dir() {
                textures.extend(
                    files
                        .flatten()
                        .map(|f| f.path())
                        .filter(|p| p.extension().is_some_and(|ext| ext == "png") && p.is_file()),
                );
            }
        }
    }
    textures.sort();
    paths.extend(textures);
    paths
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_and_standalone_commands() {
        let legacy = baker_command(Path::new("adapter.py"));
        assert_eq!(legacy.get_program(), "python3");
        assert_eq!(legacy.get_args().next().unwrap(), "adapter.py");
        let cli = baker_command(Path::new("bluedraft-baker"));
        assert_eq!(cli.get_program(), "bluedraft-baker");
        assert_eq!(cli.get_args().next().unwrap(), "bake");
        assert!(resolve_baker(Path::new("."), Some("explicit-missing-program")).is_none());
    }
    #[test]
    fn native_binary_is_self_contained_and_legacy_overrides_keep_inputs() {
        let dir = std::env::temp_dir().join(format!("bd-tool-test-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let base = dir.join("legacy");
        std::fs::create_dir_all(base.join("plates/metal")).unwrap();
        let launcher = dir.join("bin/bluedraft-baker");
        for path in [
            "cli.py",
            "bake_pbr_atlas.py",
            "bake_kernels.c",
            "plates/metal/orm.png",
        ] {
            std::fs::write(base.join(path), "test").unwrap();
        }
        assert_eq!(baker_inputs(&launcher), vec![launcher]);
        assert_eq!(baker_inputs(&base.join("bake_pbr_atlas.py")).len(), 4);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
