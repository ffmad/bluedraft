use bluedraft_engine::{
    layout::{resolved, Assembly},
    schema::BlueprintSpec,
    solve::{solve_blueprint, try_var_overrides},
};
use std::collections::BTreeMap;

fn spec(lines: &str) -> BlueprintSpec {
    toml::from_str(&format!(
        r#"
[meta]
name="constraint fixture"
[vars]
w=120
s=10
clearance=2
[layout]
palette={{p="415668",g="rubber:454142",m="steel:c1c4c5"}}
solids='''
{lines}
'''
"#
    ))
    .unwrap()
}

fn geometry(lines: &str) -> Assembly {
    resolved(&spec(lines)).unwrap()
}

#[test]
fn anchors_layers_and_patterns_survive_parametric_edit() {
    let mut bp=spec("base p plate w,20,70 on=ground\n:carriage\npads g box s,4,10 on=base.top fit=x,2,10 fit=z,2,5\ncaps m cy 3,2 on=pads.top");
    bp.joints.push(serde_json::from_str(r#"{"id":"test","part_ids":["@carriage"],"pivot":["base.w/2","pads.y",0],"range":[0,20]}"#).unwrap());
    let a = resolved(&bp).unwrap();
    assert_eq!(a.solids[2].count, 4);
    assert_eq!(a.solids[1].size, [100., 4., 60.]);
    assert_eq!(a.solids[2].size, [96., 2., 56.]);
    assert_eq!(a.bindings.into_iter().collect::<Vec<_>>(), vec!["s", "w"]);
    let original = solve_blueprint(&bp).unwrap();
    assert_eq!(original.joints[0].part_ids, ["pads", "caps"]);
    assert_eq!(original.joints[0].pivot, [60., 21.65, 0.]);
    assert_eq!(original.vars.len(), 3);
    assert_eq!(original.envelope.width, 120.);
    assert_eq!(original.envelope.depth, 70.);
    assert!((original.envelope.height - 25.35).abs() < 1e-8);
    let (_, edited) = try_var_overrides(&bp, &BTreeMap::from([("w".into(), 150.)])).unwrap();
    let reload: BlueprintSpec = toml::from_str(&toml::to_string_pretty(&edited).unwrap()).unwrap();
    assert_eq!(solve_blueprint(&reload).unwrap().joints[0].pivot[0], 75.);
    let b = resolved(&reload).unwrap();
    assert_eq!(solve_blueprint(&reload).unwrap().envelope.width, 150.);
    assert_eq!(b.solids[2].size[0], 126.);
    assert_ne!(a.sculta, b.sculta);
    assert_eq!(resolved(&bp).unwrap().sculta, a.sculta);
}

#[test]
fn corrects_to_nearest_valid_interval_including_exact_fits() {
    let a=geometry("base p box 100,18,40\nstop p box 20,5,20 on=base.top\ntab m box 10,4,6 on=base.top avoid=x,clearance,stop\nlip p box 10,6,5 on=base.front x=88 inset=5");
    assert_eq!(a.solids[2].shift, [-17., 0., 0.]);
    assert_eq!(a.solids[3].center[0], 40.);
    let a=geometry("base p box 100,10,40\nposts p box 10,5,12 on=base.top row=x,2,24\ntab m box 10,4,6 on=base.top x=1 avoid=x,2,posts");
    assert_eq!(a.solids[2].center[0], 0.);
    let b=geometry("base p box 100,10,40\nstop p box 20,5,12 on=base.top\ntab m box 10,4,6 on=base.top x=1 avoid=x,2,stop");
    assert_eq!(b.solids[2].center[0], 17.);
}

#[test]
fn avoids_obstacle_on_second_instance_of_repeated_support() {
    let a=geometry("rails p box 40,10,40 row=x,2,70\nstop p box 8,10,8 x=35 y=10\ncaps m box 8,6,8 on=rails.top avoid=x,1,stop");
    assert_eq!(a.solids[2].shift[0], -9.);
    assert_eq!(a.solids[2].count, 2);
}

#[test]
fn impossible_or_ambiguous_layouts_fail_closed() {
    for (input, expected) in [
        (
            "a p box 40,10,20\nb p box 36,5,20 on=a.top\nc m cy 6,3 on=a.top avoid=x,1,b",
            "no feasible clearance",
        ),
        (
            "a p box 20,10,10\nb m cx 1,4 on=a.right seat=1 gap=1",
            "choose gap or seat",
        ),
        (
            "a p box 20,10,10\nb m cx 1,4 on=a.right fit=z,10,3",
            "overlap",
        ),
        (
            "a p box 12,12,10\nb p box 12,10,8 on=a.top inset=4",
            "cannot fit",
        ),
        ("a p box 3,2,4 y=bad", "bad"),
        ("a p cy 2,4 on=b.left", "earlier solid"),
        ("a p cy 2,4\nb p cy 2,3 on=a.top y=2", "contact axis"),
        ("a p ry 2,3,4", "inner radius"),
        ("a p box 4,5,1 r=0.6", "fillet"),
        ("a p cx 2,5 row=x,2.5,10", "integer"),
        ("a p cx 2,5 row=y,80,900 row=z,80,900", "too many"),
        ("a p cy 2,4\n a p cy 2,4", "duplicate"),
        ("a p cy 2,4 junk=1", "unsupported"),
        ("a p cy 2,4\n:bad;\nb p cy 2,4", "identifier"),
        ("a p cy 2,4\nb p load other", "unknown"),
    ] {
        let err = format!("{:#}", resolved(&spec(input)).unwrap_err());
        assert!(
            err.contains(expected) && err.contains("line "),
            "{input}: {err}"
        );
    }
}

#[test]
fn seat_is_physical_and_follows_axis_conventions() {
    let mut bp=spec("base p box 20,10,8 on=ground\nbutton m cz 1,2 on=base.front\nring g rx 3,2,1 on=base.left gap=1");
    bp.meta.units = bluedraft_engine::schema::Units::Cm;
    let a = resolved(&bp).unwrap();
    assert!((a.solids[1].center[2] - 4.965).abs() < 1e-9);
    assert_eq!(a.solids[2].center[0], -11.5);
    assert_eq!(a.solids[2].size, [1., 6., 6.]);
    assert!(a.sculta.contains("move(0,-4.965,5)"));
}

#[test]
fn invalid_preset_fails_before_baking() {
    let mut bp = spec("piece p box 20,20,20");
    bp.layout
        .as_mut()
        .unwrap()
        .palette
        .insert("p".into(), "rubber:ffffff".into());
    let err = format!("{:#}", resolved(&bp).unwrap_err());
    assert!(
        err.contains("layout.palette.p") && err.contains("luminance"),
        "{err}"
    );
}

#[test]
fn explicit_legacy_size_is_preserved_and_missing_legacy_size_unchanged() {
    let mut bp = spec("pad p box 100,80,60");
    bp.envelope = Default::default();
    let s = solve_blueprint(&bp).unwrap();
    assert_eq!(s.envelope.width, 64.);
    let mut bp = spec("pad p box 100,80,60");
    bp.layout = None;
    assert_eq!(solve_blueprint(&bp).unwrap().envelope.width, 64.);
    bp.envelope.width = bluedraft_engine::schema::ExprOrNum::Num(86.);
    let saved = toml::to_string(&bp).unwrap();
    let restored = toml::from_str(&saved).unwrap();
    assert_eq!(solve_blueprint(&restored).unwrap().envelope.width, 86.);
}

#[test]
fn implicit_panel_seats_clear_intersections_but_explicit_seats_stay_fixed() {
    let start="base p box w,20,50\nsides g box 8,15,46 on=base.top fit=x,2,2\nend p box w-8,12,6 on=base.top z=20";
    let a = geometry(start);
    assert!((a.solids[2].shift[1] + 0.06).abs() < 1e-9);
    let b = geometry(&format!("{start} seat=0.35"));
    assert_eq!(b.solids[2].shift, [0.; 3]);
    let c = geometry(&start.replace("w-8", "w-26"));
    assert_eq!(c.solids[2].shift, [0.; 3]);
}

#[test]
fn pitch_uses_neighbor_spacing_and_layout_defaults_avoid_baked_in_dirt() {
    let a = geometry("body p box w,10,20\nknobs m cy 12,10 on=body.top pitch=x,3,35");
    assert_eq!(a.solids[1].size[0], 94.);
    assert_eq!(a.bake["styles"]["p"]["grime"], 0.);
    assert_eq!(a.bake["preset"], "industrial_clean");
}

#[test]
fn covers_relieve_only_buried_faces_and_keep_the_design_datums() {
    let src = "core g plate w,80,40 on=ground r=9\nlower m plate w+1,7,41 y=3.5 r=9\nupper m plate w+1,10,41 y=75 r=9";
    let a = geometry(src);
    assert_eq!(a.solids[0].relief.unwrap()[1], [0.06; 2]);
    assert_eq!(a.solids[0].size, [120., 80., 40.]);
    assert_eq!(a.solids[0].center, [0., 40., 0.]);
    assert!(a.sculta.contains("box(120,40,79.88)"));
    assert_eq!(a.solids[1].relief, None);
    assert_eq!(a.bake["max_density_ratio"], 2.5);
    let mut b = spec(src);
    b.layout.as_mut().unwrap().lock_faces = true;
    assert!(resolved(&b)
        .unwrap()
        .solids
        .iter()
        .all(|s| s.relief.is_none()));
    for variant in [
        src.replace("w+1", "w-1"),
        src.replace("lower", ":mobile\nlower"),
        src.replace("41 y=", "41 x=4 y="),
    ] {
        assert_eq!(geometry(&variant).solids[0].relief, None);
    }
}

#[test]
fn mirrored_subassemblies_bind_local_anchors_and_merge_but_keep_raw_mesh_ids() {
    let mut bp=spec(":west,east\n@base m cy 12,5 x=side*w/2 on=ground segs=12\n@socket m cy 3,6 on=@base.top x=-side*s/2");
    bp.layout.as_mut().unwrap().merge_layers = true;
    bp.joints.push(
        serde_json::from_str(
            r#"{"id":"slide","part_ids":["@west"],"pivot":["west_socket.x",0,0],"range":[0,20]}"#,
        )
        .unwrap(),
    );
    let a = resolved(&bp).unwrap();
    assert_eq!(a.solids[2].center[0], -55.);
    assert_eq!(a.solids[3].center[0], 55.);
    assert!(a.sculta.contains("segs=12"));
    assert_eq!(a.bake["split_patterns"], serde_json::json!([]));
    let s = solve_blueprint(&bp).unwrap();
    assert_eq!(s.parts.len(), 2);
    assert_eq!(
        s.parts[0].mesh_patterns,
        ["west", "west_base", "west_socket"]
    );
    assert_eq!(s.joints[0].part_ids, ["west"]);
    assert!(!s.vars.contains_key("side"));
    assert!(resolved(&spec(
        ":a,b\n@base p box 10,10,10\n:c\ncube g box 1,1,1 x=side"
    ))
    .is_err());
}

#[test]
fn common_fillet_and_clip_follow_parametric_edits() {
    let bp=spec("rim m frame 2,-w,0,w,0,w,80,-w,60 r=s\nslats p grille 1,8,-20 ref=rim\nrail g bar 1,-w,10,w,30 z=2");
    let a = resolved(&bp).unwrap();
    assert_eq!(a.solids[0].size[0], 244.);
    assert_eq!(a.solids[1].size[0], 240.);
    assert_eq!(a.solids[1].center, a.solids[0].center);
    assert!(a.sculta.contains("intersect((extrude2d"));
    assert!(a.sculta.contains("unwrap(angle=52,margin=0.006)"));
    let (_, edited) = try_var_overrides(&bp, &BTreeMap::from([("w".into(), 90.)])).unwrap();
    let b = resolved(&edited).unwrap();
    assert_eq!(b.solids[1].size[0], 180.);
    assert_eq!(b.solids[2].center, [0., 20., 2.]);
    for bad in [
        "f p frame 1,0,0,5,0,5,4,0,5 r=4",
        "f p frame 1,0,0,5,0,0,4,5,4",
        "f p frame 1,0,0,5,0,5,4,0,5\np m grille 0.25,0.3,10 ref=f",
        "f p frame 1,0,0,5,0,5,4,0,5\np m bands 0.5,1 ref=f",
        "f p panel 5,6,1 decal=mark,6,4",
        "f p box 1,2,3 decal=evil(),1,1",
        ":a,a\n@post p cy 5,20",
    ] {
        assert!(resolved(&spec(bad)).is_err(), "{bad}");
    }
}
#[test]
fn decal_is_applied_in_local_coordinates_before_rotation() {
    let a = geometry("badge m panel 14,24,2 decal=logo,10,20 turn=90");
    assert!((a.solids[0].unit[0] - 24.).abs() < 1e-8);
    assert!(a.sculta.contains("silkscreen\") | rot(0,90,0)"));
}

#[test]
fn shared_reference_resolves_a_faceted_rod_against_implicit_panel_depth() {
    let lines = "mount p box 160,240,36\nrods m cx 6,135 ref=mount z=18 row=y,3,108 segs=10\nrails g box 12,195,48 ref=mount row=x,2,126";
    let mut bp = spec(lines);
    // A metre-scale scene uses the larger visual contact tolerance.
    bp.meta.units = bluedraft_engine::schema::Units::M;
    bp.layout.as_mut().unwrap().solids = "mount p box 0.16,0.24,0.036\nrods m cx 0.006,0.135 ref=mount z=0.018 row=y,3,0.108 segs=10\nrails g box 0.012,0.195,0.048 ref=mount row=x,2,0.126".into();
    let a = resolved(&bp).unwrap();
    let delta = 0.018 + 0.006 * (std::f64::consts::PI / 10.).cos() - 0.024;
    assert!((a.solids[2].shift[2] - delta - 0.0006).abs() < 1e-12);
    assert_eq!(a.solids[1].shift, [0.; 3]);
    let mut pinned = bp.clone();
    pinned.layout.as_mut().unwrap().solids.push_str(" z=0");
    assert_eq!(resolved(&pinned).unwrap().solids[2].shift, [0.; 3]);
    bp.layout.as_mut().unwrap().lock_faces = true;
    assert_eq!(resolved(&bp).unwrap().solids[2].shift, [0.; 3]);
    assert_eq!(geometry(lines).solids[2].shift, [0.; 3]);
}

#[test]
fn bands_follow_each_straight_run_and_reserve_the_corners() {
    let a = geometry("rim m frame 3,0,0,100,0,100,50,0,50 r=10\nclips g bands 0.5,10 ref=rim");
    assert_eq!(a.solids[0].center, a.solids[1].center);
    assert_eq!(a.sculta.matches("torus(").count(), 4);
    assert_eq!(a.sculta.matches("array(8,").count(), 2);
    assert_eq!(a.sculta.matches("array(3,").count(), 2);
}
