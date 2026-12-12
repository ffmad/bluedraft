use bluedraft_core::{build::bind_sculta, project::Project, solve_blueprint_tree};
use std::{collections::BTreeMap, fs, path::PathBuf};
fn scratch() -> PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "bd-project-test-{}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    dir
}
const ROOM: &str = r#"[meta]
name="room"
units="m"
[envelope]
width=5
height=4
depth=3
[[parts]]
id="left"
detail_level="expanded"
sub_blueprint="parts/table.bp.toml"
size=[1,1,1]
pos=[-1,0.5,0]
rot_deg=[0,90,0]
[[parts]]
id="right"
detail_level="expanded"
sub_blueprint="parts/table.bp.toml"
size=[1,1,1]
pos=[1,0.5,0]
mirror_axis="x"
"#;
const TABLE: &str = r#"[meta]
name="table"
units="mm"
[envelope]
width=1000
height=1000
depth=1000
[[parts]]
id="fixture"
detail_level="expanded"
sub_blueprint="fixture.bp.toml"
pos=[0,30,0]
size=[60,60,60]
"#;
const FIXTURE: &str = r#"[meta]
name="fixture"
units="mm"
[vars]
W=1.25
[envelope]
width=60
height=60
depth=60
[[parts]]
id="bolt"
pos=[10,5,0]
size=["W",9,2]
"#;
fn sample() -> Project {
    Project::new(
        "room.bp.toml".into(),
        BTreeMap::from([
            ("room.bp.toml".into(), ROOM.as_bytes().to_owned()),
            ("parts/table.bp.toml".into(), TABLE.as_bytes().to_owned()),
            (
                "parts/fixture.bp.toml".into(),
                FIXTURE.as_bytes().to_owned(),
            ),
        ]),
    )
    .unwrap()
}
#[test]
fn portable_tree_and_nested_instances() {
    let dir = scratch();
    let project = sample();
    let root = project.unpack(&dir.join("src")).unwrap();
    assert!(project.unpack(&dir.join("src")).is_err());
    let packed = Project::pack(&root, &[]).unwrap();
    assert_eq!(project.revision, packed.revision);
    let preview = packed.preview(&dir.join("preview")).unwrap();
    assert_eq!(preview["revision"], project.revision);
    let tree = solve_blueprint_tree(&root).unwrap();
    let bolts: Vec<_> = tree.parts.iter().filter(|p| p.depth == 2).collect();
    assert_eq!(bolts.len(), 2);
    assert_ne!(bolts[0].id, bolts[1].id);
    assert_eq!(bolts[1].instance_path, "right/fixture/bolt");
    for (bolt, expected, other) in [
        (bolts[0], "left__fixture__bolt", "right__fixture__bolt"),
        (bolts[1], "right__fixture__bolt", "left__fixture__bolt"),
    ] {
        let matches = |name| {
            bolt.mesh_patterns
                .iter()
                .any(|p| bluedraft_core::mesh::glob_matches(p, name))
        };
        assert!(matches(expected));
        assert!(!matches(other));
    }
    assert!((bolts[0].size[0] - 0.00125).abs() < 1e-9);
    assert!((bolts[0].pos[2] + 0.01).abs() < 1e-9);
    assert!((bolts[1].pos[0] - 0.99).abs() < 1e-9);
    assert!((bolts[0].rot_deg[1] - 90.).abs() < 1e-5);
    let edited = packed
        .edit("parts/fixture.bp.toml", &FIXTURE.replace("1.25", "1.75"))
        .unwrap();
    let b = edited.preview(&dir.join("changed")).unwrap();
    assert_ne!(b["revision"], preview["revision"]);
    assert_ne!(
        b["checksums"]["model.glb"],
        preview["checksums"]["model.glb"]
    );
    let fixture = solve_blueprint_tree(&dir.join("changed/source/parts/fixture.bp.toml")).unwrap();
    assert_eq!(
        bind_sculta("bd_width = 1 # @bluedraft W", &fixture)
            .unwrap()
            .trim(),
        "bd_width = 1.75"
    );
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn package_rejects_corruption_escape_cycles_and_missing_descendants() {
    let dir = scratch();
    let mut p = sample();
    assert!(p
        .edit("room.bp.toml", &ROOM.replace("parts/table", "../table"))
        .is_err());
    assert!(p
        .edit("room.bp.toml", &ROOM.replace("parts/table", "room"))
        .is_err());
    assert!(p
        .edit("room.bp.toml", &ROOM.replace("parts/table", "unknown"))
        .is_err());
    p.files[0].data.push('A');
    assert!(p.unpack(&dir.join("broken")).is_err());
    assert!(!dir.join("broken").exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn archive_rebases_local_decal_paths_and_preserves_bytes() {
    let dir = scratch();
    let root = sample().unpack(&dir.join("src")).unwrap();
    let base = root.parent().unwrap();
    fs::create_dir(base.join("decals")).unwrap();
    let image = base.join("decals/ink.png");
    fs::write(&image, b"ink").unwrap();
    fs::write(
        base.join("bake_config.json"),
        serde_json::json!({"decals":[{"map":image.canonicalize().unwrap()}]}).to_string(),
    )
    .unwrap();
    let packed = Project::pack(&root, &[]).unwrap();
    let copy = packed.unpack(&dir.join("copy")).unwrap();
    assert_eq!(fs::read(dir.join("copy/decals/ink.png")).unwrap(), b"ink");
    assert_eq!(packed.revision, Project::pack(&copy, &[]).unwrap().revision);
    fs::write(
        base.join("bake_config.json"),
        r#"{"decals":[{"map":"../external.png"}]}"#,
    )
    .unwrap();
    assert!(Project::pack(&root, &[]).is_err());
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn supplied_room_is_reproducible() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/portable-room");
    assert_eq!(
        Project::read(&dir.join("loft.bdproject")).unwrap().revision,
        Project::pack(&dir.join("loft.bp.toml"), &[])
            .unwrap()
            .revision
    );
}

#[test]
#[ignore = "requires sculta on PATH"]
fn repeated_real_geometry_follows_one_binding() {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/portable-room");
    let tmp = scratch();
    let base = Project::read(&src.join("loft.bdproject")).unwrap();
    let bolt = fs::read_to_string(src.join("bolt.bp.toml")).unwrap();
    let wider = base
        .edit("bolt.bp.toml", &bolt.replace("W=3.0", "W=4.0"))
        .unwrap();
    for (pkg, name, width) in [(&base, "a", 3.), (&wider, "b", 4.)] {
        let out = tmp.join(name);
        let report = pkg.render(&out, true).unwrap();
        assert_eq!(report["geometry"], "passed");
        let geo: serde_json::Value =
            serde_json::from_slice(&fs::read(out.join("verify_geo.json")).unwrap()).unwrap();
        assert_eq!(geo["mesh_count"], 23);
        assert_eq!(geo["watertight_meshes"], 23);
        assert_eq!(geo["blueprint_drift_max"], 0.);
        let meshes = bluedraft_core::mesh::load_glb_meshes(&out.join("model.glb"), 1000.).unwrap();
        let stems = meshes
            .iter()
            .filter(|m| m.node_name.ends_with("__stem"))
            .collect::<Vec<_>>();
        assert_eq!(stems.len(), 4);
        for m in stems {
            assert!((m.aabb.size().x - width).abs() < 0.001);
        }
    }
    fs::remove_dir_all(tmp).unwrap();
}

#[test]
fn assembly_mass_follows_active_depth() {
    use bluedraft_core::{solve_blueprint_tree_at_depth, solve_recursive_at_depth};
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/portable-room/loft.bp.toml");
    for depth in [Some(0), Some(1), Some(2), Some(3), None] {
        let solved = solve_blueprint_tree_at_depth(&root, depth).unwrap();
        let contract = solve_recursive_at_depth(&root, depth).unwrap();
        assert_eq!(
            solved.mass_balance.total_mass_g, contract.rolled_up_mass_g,
            "proxy and child masses disagree at depth {depth:?}"
        );
        let sum: f64 = solved.parts.iter().map(|part| part.mass_g).sum();
        assert!((sum - contract.rolled_up_mass_g).abs() < 0.0005);
    }
}

#[test]
fn assembly_mass_moves_with_the_parent_joint() {
    let dir = scratch();
    let room = format!(
        r#"{ROOM}
[[joints]]
id="slide"
kind="slide"
part_ids=["right"]
pivot=[0,0,0]
axis=[0,0,1]
range=[0,2]
"#
    );
    let project = sample().edit("room.bp.toml", &room).unwrap();
    let out = dir.join("preview");
    let report = project.preview(&out).unwrap();
    let solved = solve_blueprint_tree(&out.join("source/room.bp.toml")).unwrap();
    let balance = &solved.mass_balance;
    // Only the two bolts contribute. The slide carries one of them 2 m in +Z.
    assert_eq!(balance.com_closed, [-0.005, 0.005, -0.005]);
    assert_eq!(balance.worst_open_com, Some([-0.005, 0.005, 0.995]));
    assert_eq!(report["massG"], balance.total_mass_g);
    let svg = fs::read_to_string(out.join("blueprint_2d.svg")).unwrap();
    assert!(svg.contains(&format!("MASS: {:.1} g", balance.total_mass_g)));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn engine_requirements_are_checked_before_source_parsing_and_survive_edits() {
    let mut legacy = sample();
    legacy.engine = "0.10.0".into();
    assert_eq!(legacy.required_engine().unwrap().to_string(), "0.10.0");
    assert!(serde_json::to_value(&legacy)
        .unwrap()
        .get("minEngine")
        .is_none());
    let dir = scratch();
    let mut null_min = serde_json::to_value(&legacy).unwrap();
    null_min["minEngine"] = serde_json::Value::Null;
    assert!(serde_json::from_value::<Project>(null_min).is_err());
    let path = dir.join("compat.bdproject");
    let mut next = legacy.clone();
    next.engine = "1.0.0".into();
    let mut invalid = next.clone();
    invalid.files.clear();
    fs::write(&path, serde_json::to_vec(&invalid).unwrap()).unwrap();
    let err = Project::read(&path).unwrap_err().to_string();
    assert!(err.contains("requires BlueDraft >= 1.0.0"), "{err}");
    let next = next.with_min_engine(Some("0.10.1".into())).unwrap();
    assert_eq!(legacy.revision, next.revision);
    fs::write(&path, serde_json::to_vec(&next).unwrap()).unwrap();
    let package = Project::read(&path).unwrap();
    let edited = package
        .edit(&package.root, &format!("{ROOM}\n# revised"))
        .unwrap();
    assert_eq!(edited.engine, env!("CARGO_PKG_VERSION"));
    assert_eq!(edited.min_engine, next.min_engine);
    assert_ne!(edited.revision, next.revision);
    assert!(legacy
        .clone()
        .with_min_engine(Some("0.11.0".into()))
        .is_err());
    for bad in [
        "",
        "not-versioned",
        "01.0.0",
        "0.10.0-rc",
        "0.10.4294967296",
    ] {
        legacy.engine = bad.into();
        assert!(legacy.required_engine().is_err());
    }
    fs::remove_dir_all(dir).unwrap();
}
