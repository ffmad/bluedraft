use super::*;
use serde_json::json;
fn doc() -> Recipe {
    serde_json::from_value(json!({"version":1,"terrain":{"seed":101,"span":64,"cells":96,"relief":6,"roughness":0.5,"erosion":3},"paths":[{"id":"approach","kind":"road","width":6,"shoulder":4,"points":[[-9.,-1.,26.],[-1.,0.,8.],[0.,2.,-5.],[0.,2.,-24.]]}],"scatter":{"rocks":200,"trees":35,"grass":100,"gap":0.5}})).unwrap()
}
#[test]
fn underground_entrances_keep_their_openings_across_resolutions() {
    for yaw in [0f32, 45., -70., 178.] {
        for cells in [64, 96, 173] {
            let mut r = doc();
            r.terrain.cells = cells;
            r.stage = json!({"corridors":[{"at":[0.2,2.0,-0.4],"yaw":yaw,"width":6.,"height":4.2,"depth":18.0,"grading":"covered"}]});
            let f = build(&r).unwrap();
            let (sn, cs) = yaw.to_radians().sin_cos();
            let at = |x: f32, z: f32| {
                f.surface(0.2 + x * cs + z * sn, -0.4 + z * cs - x * sn)
                    .unwrap()
            };
            for x in [-2.3, -1.1, 0., 1.1, 2.3] {
                assert!(at(x, 0.85).cut);
                assert!(at(x, -5.).y > 7.);
                assert!((at(x, 2.5).y - 2.).abs() < 0.1);
            }
        }
    }
}
#[test]
fn coarse_entrances_refuse_a_false_pass() {
    let mut r = doc();
    r.terrain.cells = 32;
    r.stage = json!({"corridors":[{"at":[0.,0.,1.],"yaw":30.,"width":5.,"height":4.2,"depth":5.,"grading":"covered"}]});
    assert!(build(&r).err().unwrap().contains("finer grid"));
    r.stage["corridors"][0]["grading"] = json!("level");
    let f = build(&r).unwrap();
    assert_eq!(f.surface(0., 0.).unwrap().y, 0.);
}

#[test]
fn outcrops_respond_to_slope_but_respect_grading_and_flat_land() {
    let mut r = doc();
    let old = build(&r).unwrap();
    r.terrain.crags = 0.92;
    let a = build(&r).unwrap();
    assert_ne!(old.y, a.y);
    assert_eq!(a.y, build(&r).unwrap().y);
    for (i, p) in a.path.iter().enumerate() {
        if p[0] < -0.2 {
            assert_eq!(a.y[i], old.y[i]);
        }
    }
    r.paths.clear();
    r.terrain.relief = 0.;
    let b = build(&r).unwrap();
    assert!(b.y.iter().all(|h| *h == 0.));
    r.terrain.crags = 1.01;
    assert!(r.validate().is_err());
}

#[test]
fn repeat() {
    let mut r = doc();
    let a = build(&r).unwrap();
    let b = build(&r).unwrap();
    let bytes = encode(&a);
    assert_eq!(bytes, encode(&b));
    assert_eq!(&bytes[0..4], b"BDE1");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 97);
    r.terrain.seed += 1;
    let c = build(&r).unwrap();
    assert_ne!(c.y, a.y);
}
#[test]
fn arc_length_follows_curve_and_elevation() {
    let f = build(&doc()).unwrap();
    let r = &f.routes[0];
    assert_eq!(r[0].s, 0.);
    assert!(r.windows(2).all(|x| x[1].s > x[0].s));
    assert!(r.last().unwrap().s > 51.);
    assert!(r.iter().all(|p| p.y <= 2.000001 && p.y >= -1.000001));
    for s in r {
        let p = f.surface(s.x, s.z).unwrap();
        assert!(p.path[0] < -1.);
        assert!((p.y - s.y).abs() < 0.02, "{:?} {}", s, p.y);
    }
    assert_eq!(station(r, -1.).unwrap().x, -9.);
    assert_eq!(station(r, 100000.).unwrap().y, 2.);
    assert!(station(r, f32::NAN).is_none())
}
#[test]
fn scatter_stays_outside_exclusions() {
    let mut r = doc();
    r.pads.push(Pad {
        at: [12., 2., 8.],
        size: [12., 13.],
        yaw: 20.,
        feather: 2.,
        cut: true,
        hardscape: false,
    });
    r.strokes.push(Stroke {
        op: Op::Exclude,
        radius: 10.,
        level: 0.,
        strength: 1.,
        points: vec![[-15., -15.]],
    });
    let f = build(&r).unwrap();
    assert!(f.dressing.len() > 180);
    for a in &f.dressing {
        let p = f.surface(a[1], a[3]).unwrap();
        assert!(!p.cut && p.blocked <= 0.45 && p.path[0] > 0.5);
        assert_eq!(a[2], p.y);
    }
    assert!(f.surface(12., 8.).unwrap().cut);
    assert!(f.surface(-15., -15.).unwrap().blocked > 0.95);
}
#[test]
fn earthwork_and_road_have_order() {
    let mut r = doc();
    r.strokes.push(Stroke {
        op: Op::Raise,
        radius: 7.,
        level: 0.,
        strength: 9.,
        points: vec![[0., -12.], [17., -12.]],
    });
    let a = build(&r).unwrap();
    assert!((a.surface(0., -12.).unwrap().y - 2.).abs() < 1e-5);
    r.strokes[0].points.insert(1, [8., -12.]);
    r.strokes[0].points.insert(1, [8., -12.]);
    let b = build(&r).unwrap();
    assert!(a.y.iter().zip(&b.y).all(|(u, v)| (u - v).abs() < 0.00001));
    r.strokes.clear();
    let c = build(&r).unwrap();
    assert!((c.surface(17., -12.).unwrap().y + 9. - a.surface(17., -12.).unwrap().y).abs() < 0.001);
}
#[test]
fn elevation_triangle_and_boundaries() {
    let mut r = doc();
    r.terrain.relief = 0.;
    r.terrain.erosion = 0;
    r.paths.clear();
    r.terrain.elevation = Some(Elevation {
        width: 2,
        depth: 2,
        heights: vec![-2., 0., 2., 4.],
    });
    let f = build(&r).unwrap();
    assert_eq!(f.surface(-32., -32.).unwrap().y, -2.);
    assert_eq!(f.surface(32., 32.).unwrap().y, 4.);
    assert!((f.surface(0., 0.).unwrap().y - 1.).abs() < 1e-5);
    for [x, z] in [[7.12, -8.6], [0.37, 0.3], [-31.01, 30.99]] {
        let h = f.surface(x, z).unwrap();
        assert!((h.y - (1. + x / 32. + z / 16.)).abs() < 1e-5);
        assert!((h.gradient[0] - 1. / 32.).abs() < 1e-5);
    }
    assert!(f.surface(32.1, 0.).is_none());
    assert!(f.surface(f32::NAN, 5.).is_none());
}
#[test]
fn erosion_conserves_material() {
    let mut r = doc();
    r.paths.clear();
    r.terrain.erosion = 0;
    let a = build(&r).unwrap();
    r.terrain.erosion = 9;
    let b = build(&r).unwrap();
    let sum = |f: &Field| f.y.iter().copied().map(f64::from).sum::<f64>();
    assert!((sum(&b) - sum(&a)).abs() < 0.003);
    assert_ne!(a.y, b.y);
}
#[test]
fn weighted_paint_does_not_overflow() {
    let mut r = doc();
    for op in [Op::Rock, Op::Snow, Op::Soil, Op::Water] {
        r.strokes.push(Stroke {
            op,
            radius: 12.,
            level: 0.,
            strength: 0.83,
            points: vec![[13., -22.]],
        })
    }
    let f = build(&r).unwrap();
    assert!(f.paint.iter().all(|p| p.iter().sum::<f32>() <= 1.00001));
    assert!(f.paint.iter().any(|p| p[3] > 0.82))
}
#[test]
fn invalid_data_rejected_before_allocation() {
    assert!(compile(br#"{"version":1,"terrain":{"cells":99999}}"#).is_err());
    assert!(compile(br#"{"version":1,"terrain":{},"hooks":["bad"]}"#).is_err());
    let mut r = doc();
    r.paths[0].points[1] = r.paths[0].points[0];
    assert!(build(&r).is_err());
    r.paths.clear();
    r.terrain.elevation = Some(Elevation {
        width: 5,
        depth: 9,
        heights: vec![],
    });
    assert!(build(&r).is_err());
}
#[test]
fn binary_mesh_matches_positions() {
    let f = build(&doc()).unwrap();
    let b = export::terrain_glb(&f, "Alpine", 0.8, 0.4).unwrap();
    assert_eq!(&b[..4], b"glTF");
    assert_eq!(
        u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize,
        b.len()
    );
    let n = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
    let json: serde_json::Value = serde_json::from_slice(&b[20..20 + n]).unwrap();
    assert_eq!(json["accessors"][0]["count"], f.n * f.n);
    assert_eq!(json["accessors"][3]["count"], (f.n - 1) * (f.n - 1) * 6);
}
