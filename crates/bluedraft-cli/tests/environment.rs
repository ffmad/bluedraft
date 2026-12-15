use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Site(PathBuf);
impl Site {
    fn new(name: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("bd-environment-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let example = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/environments/lakeside.bdenv.json");
        fs::copy(example, dir.join("source.json")).unwrap();
        Self(dir)
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_bluedraft"))
            .current_dir(&self.0)
            .args(["environment", "source.json"])
            .args(args)
            .output()
            .unwrap()
    }
    fn data(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }
}
impl Drop for Site {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn example_compiles_through_the_installed_command_surface() {
    let site = Site::new("run");
    let original = site.data("source.json");
    let opts = [
        "--out",
        "mesh.glb",
        "--placements",
        "stage.json",
        "--field",
        "grid.bde",
        "--cells",
        "128",
    ];
    let result = site.run(&opts);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let summary: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(summary["side"], 129);
    let mesh = site.data("mesh.glb");
    assert_eq!(&mesh[0..4], b"glTF");
    assert_eq!(
        u32::from_le_bytes(mesh[8..12].try_into().unwrap()) as usize,
        mesh.len()
    );
    let placement: Value = serde_json::from_slice(&site.data("stage.json")).unwrap();
    assert_eq!(placement["axis"], "Y-up");
    assert_eq!(placement["paths"][0]["id"], "Shore road");
    assert_eq!(placement["stage"]["start"], "Overview");
    let field = site.data("grid.bde");
    assert_eq!(&field[0..4], b"BDE1");
    assert!(site.run(&opts).status.success());
    assert_eq!(site.data("grid.bde"), field);
    assert_eq!(site.data("source.json"), original);
}

#[test]
fn bad_targets_and_resolution_do_not_clobber_recipes() {
    let site = Site::new("invalid");
    let original = site.data("source.json");
    for args in [
        ["--placements", "./source.json"],
        ["--cells", "3000"],
        ["--out", "mesh.bde"],
    ] {
        assert!(!site.run(&args).status.success());
    }
    fs::hard_link(site.0.join("source.json"), site.0.join("copy.json")).unwrap();
    let result = site.run(&["--placements", "copy.json"]);
    assert!(result.status.success());
    assert_eq!(site.data("source.json"), original);
    assert_ne!(site.data("copy.json"), original);
}
