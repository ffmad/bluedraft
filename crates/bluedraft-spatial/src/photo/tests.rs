use super::*;
use image::{Luma, Rgb};
use std::collections::HashMap;

fn synthetic() -> (RgbImage, GrayImage) {
    let mask = GrayImage::from_fn(96, 112, |x, y| {
        let inside = (x as i32 - 48).pow(2) + (y as i32 - 56).pow(2) < 31 * 31
            || ((27..40).contains(&x) && (9..40).contains(&y));
        Luma([if inside { 255 } else { 0 }])
    });
    let rgb = RgbImage::from_fn(96, 112, |x, y| {
        if mask.get_pixel(x, y)[0] > 0 {
            Rgb([225, 125, 40])
        } else {
            Rgb([42, 62, 84])
        }
    });
    (rgb, mask)
}
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "bd-photo-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn options(out: PathBuf) -> Options {
    Options {
        image: None,
        out,
        room: None,
        side: None,
        room_depth: None,
        sparse_depth: None,
        object_depth: None,
        width_mm: None,
        focus: None,
        place: None,
        thickness: 1.,
        fov: 68.,
    }
}
#[test]
fn watertight_winding_and_no_texture_streaks() {
    let (rgb, mask) = synthetic();
    let mesh = volume::build(&rgb, &mask, None, None, 1.).unwrap();
    let mut edges = HashMap::new();
    for t in mesh.idx.chunks_exact(3) {
        let [a, b, c] = [
            mesh.xyz[t[0] as usize],
            mesh.xyz[t[1] as usize],
            mesh.xyz[t[2] as usize],
        ];
        assert!((b - a).cross(c - a).length() > 1e-10);
        for k in 0..3 {
            let (u, v) = (t[k], t[(k + 1) % 3]);
            let e = edges.entry((u.min(v), u.max(v))).or_insert((0, 0));
            e.0 += 1;
            e.1 += if u < v { 1 } else { -1 };
        }
    }
    assert!(edges.values().all(|&p| p == (2, 0)));
    let (p, n, uv, idx) = mesh.gltf_vertices();
    assert!(p.iter().all(|p| p.is_finite()) && n.iter().all(|v| v.is_normalized()));
    assert_eq!(p.iter().map(|p| p.x).fold(f32::NEG_INFINITY, f32::max), 0.5);
    assert_eq!(p.iter().map(|p| p.x).fold(f32::INFINITY, f32::min), -0.5);
    for t in idx.chunks_exact(3) {
        assert!(t
            .iter()
            .all(|&k| (uv[k as usize][0] < 0.5) == (uv[t[0] as usize][0] < 0.5)));
    }
    let side = GrayImage::from_fn(96, 112, |x, y| {
        Luma([if (38..57).contains(&x) && (13..87).contains(&y) {
            255
        } else {
            0
        }])
    });
    let narrow = volume::build(&rgb, &mask, None, Some(&side), 1.).unwrap();
    let extent = |m: &Mesh| m.xyz.iter().map(|p| p.z).fold(0., f32::max);
    assert!(extent(&narrow) < extent(&mesh) * 0.68);
}
#[test]
fn no_silent_scale_or_unregistered_subject() {
    let tmp = Temp::new();
    let (rgb, _) = synthetic();
    let obj = tmp.0.join("obj.png");
    rgb.save(&obj).unwrap();
    let wide = tmp.0.join("wide.png");
    RgbImage::from_pixel(384, 256, Rgb([22, 90, 225]))
        .save(&wide)
        .unwrap();
    let out = tmp.0.join("result");
    let opts = || Options {
        image: Some(obj.clone()),
        room: Some(wide.clone()),
        ..options(out.clone())
    };
    let a = reconstruct(opts()).unwrap();
    assert_eq!(a["scale"], "relative");
    assert_eq!(a["match"]["accepted"], false);
    assert_eq!(a["room"]["type"], "flat_reference");
    assert!(a.get("position").is_none());
    assert!(reconstruct(opts()).is_err());
    let q = reconstruct(Options {
        place: Some([0.25, 0.5]),
        width_mm: Some(234.),
        out: tmp.0.join("manual"),
        ..opts()
    })
    .unwrap();
    assert_eq!(q["match"]["automatic"], false);
    assert_eq!(q["scale"], "user_width");
    assert!((q["placed_width"].as_f64().unwrap() - 0.234).abs() < 1e-6);
    let bytes = fs::read(tmp.0.join("manual/scene.glb")).unwrap();
    assert_eq!(&bytes[0..4], b"glTF");
    let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let scene: Value = serde_json::from_slice(&bytes[20..20 + n]).unwrap();
    assert_eq!(scene["nodes"].as_array().unwrap().len(), 2);
    assert_eq!(scene["nodes"][1]["name"], "Subject");
}
#[test]
fn rejects_unusable_depth_and_invalid_selection() {
    let tmp = Temp::new();
    let p = tmp.0.join("bad.dpt");
    let (rgb, _) = synthetic();
    for n in [0.0, f32::NAN, f32::INFINITY] {
        let mut data = Vec::from([12u32.to_le_bytes(), 14u32.to_le_bytes()].concat());
        data.extend(n.to_le_bytes().repeat(12 * 14));
        fs::write(&p, &data).unwrap();
        assert!(Field::read(&p, &rgb).is_err());
    }
    assert!(coord(Some("nan,0.4".into())).is_err());
    assert!(coord(Some("-0.01,0.4".into())).is_err());
    assert_eq!(coord(Some("0.2,0.4".into())).unwrap(), Some([0.2, 0.4]));
}

#[test]
fn transparency_beats_hidden_rgb_and_a_duplicate_cannot_validate_depth() {
    let tmp = Temp::new();
    let png = tmp.0.join("cutout.png");
    // The entire RGB plane is uniform. Only alpha identifies the subject.
    image::RgbaImage::from_fn(124, 112, |x, y| {
        image::Rgba([
            27,
            95,
            121,
            if (16..108).contains(&x) && (9..100).contains(&y) {
                255
            } else {
                0
            },
        ])
    })
    .save(&png)
    .unwrap();
    let out = tmp.0.join("result");
    let a = reconstruct(Options {
        image: Some(png.clone()),
        side: Some(png.clone()),
        ..options(out.clone())
    })
    .unwrap();
    assert_eq!(a["object"]["bounds_px"], json!([16, 9, 108, 100]));
    assert_eq!(a["object"]["fit"]["segmentation"], "alpha");
    assert_eq!(a["object"]["fit"]["profile"], "rejected");
    assert_eq!(a["object"]["side_profile"], false);
    let second = tmp.0.join("single");
    reconstruct(Options {
        image: Some(png),
        ..options(second.clone())
    })
    .unwrap();
    let buf = fs::read(out.join("object.glb")).unwrap();
    assert_eq!(buf, fs::read(second.join("object.glb")).unwrap());
    let n = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
    let g: Value = serde_json::from_slice(&buf[20..20 + n]).unwrap();
    assert_eq!(g["images"].as_array().unwrap().len(), 2);
    assert_eq!(
        g["materials"][0]["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"],
        1
    );
    assert_eq!(g["materials"][0]["extras"]["rear"], "inferred");
}

#[test]
fn right_profile_constrains_both_extents_and_thickness_stays_editable() {
    let make = |x0: u32, x1: u32, h: u32| {
        GrayImage::from_fn(150, h + 20, |x, y| {
            Luma([if x >= x0 && x < x1 && y >= 10 && y < h + 10 {
                255
            } else {
                0
            }])
        })
    };
    let front = make(35, 115, 116);
    let face = RgbImage::from_pixel(150, 136, Rgb([80, 120, 160]));
    let profile = Subject {
        image: RgbImage::from_pixel(150, 107, Rgb([65, 100, 142])),
        mask: make(63, 87, 87),
        alpha: true,
    };
    let (m, a) = volume::fit(&face, &front, None, Some(&profile), 1., 235).unwrap();
    let (_, b) = volume::fit(&face, &front, None, Some(&profile), 1.4, 235).unwrap();
    assert_eq!(a["profile"], "registered");
    assert_eq!(a["depth_support"], "profile");
    assert!(a["hypotheses"].is_null());
    let (_, solo) = volume::fit(&face, &front, None, None, 1., 112).unwrap();
    assert_eq!(solo["depth_support"], "flat_outline");
    assert!(solo["hypotheses"]["combined"].is_number());
    assert_eq!(solo["thickness_observed"], false);
    let ratio = a["depth_width_ratio"].as_f64().unwrap();
    assert!((ratio - 0.40).abs() < 0.04);
    assert!((b["depth_width_ratio"].as_f64().unwrap() / ratio - 1.4).abs() < 0.02);
    let (points, norms, uv, indices) = m.gltf_vertices();
    assert_eq!(points.len(), norms.len());
    assert_eq!(points.len(), uv.len());
    assert!(indices.iter().all(|i| (*i as usize) < points.len()));
    assert!(uv.iter().flatten().all(|n| (0.0..=1.0).contains(n)));
    assert!(uv.iter().any(|u| u[0] > m.profile.as_ref().unwrap().0));
    check_area(&m);
}

#[test]
fn unrelated_appearance_rejects_vertical_overlap_and_seed_selects_opaque_island() {
    let im = image::RgbaImage::from_fn(124, 96, |x, y| {
        image::Rgba([
            245,
            205,
            24,
            if ((6..60).contains(&x) || (80..110).contains(&x)) && (14..82).contains(&y) {
                255
            } else {
                0
            },
        ])
    });
    let a = isolate(im.clone().into(), Some([0.8, 0.5])).unwrap();
    assert_eq!(volume::bounds(&a.mask).unwrap(), [80, 14, 110, 82]);
    assert!(isolate(im.into(), Some([0.55, 0.5])).is_err());
    let blue = RgbImage::from_pixel(124, 96, Rgb([10, 20, 60]));
    assert_eq!(
        incompatible_view(&blue, &a.mask, &a),
        Some("appearance_conflict")
    );
}

// Neither closed edges nor unit normals rule out an inverted projected cell.
// Exercise an acute tip, a narrow channel, a scalloped boundary, a sub-pixel
// diagonal contact, multiple scales and a mask with an interior ring.
#[test]
fn rounded_rims_never_fold_or_invert_either_sheet() {
    for (w, h) in [(96, 112), (281, 118), (142, 304)] {
        let mask = GrayImage::from_fn(w, h, |x, y| {
            let u = x as f32 / w as f32 - 0.5;
            let v = y as f32 / h as f32 - 0.5;
            let r2 = u * u + v * v;
            let disk = r2 < 0.093 + 0.009 * (v.atan2(u) * 19.).cos() && r2 > 0.015;
            let tip = u > 0.2 && u < 0.44 && (v - 0.06).abs() < 0.01 + (0.44 - u) * 0.53;
            let cut = u > 0.17 && u < 0.2 && v < -0.08;
            Luma([if (disk || tip) && !cut { 255 } else { 0 }])
        });
        let rgb = RgbImage::from_pixel(w, h, Rgb([102, 114, 86]));
        for resolution in [112, 235] {
            let (mesh, _) = volume::fit(&rgb, &mask, None, None, 0.35, resolution).unwrap();
            for pair in mesh.xyz.chunks_exact(2) {
                assert_eq!(pair[0].truncate(), pair[1].truncate());
                assert!(pair[0].z > pair[1].z);
            }
            for t in mesh.idx.chunks_exact(3) {
                let [i, j, k] = [t[0], t[1], t[2]];
                if (i ^ j) & 1 != 0 || (j ^ k) & 1 != 0 {
                    continue;
                }
                let [a, b, c] = [i, j, k].map(|v| mesh.xyz[v as usize]);
                let z = (b - a).cross(c - a).z;
                assert!(
                    if i & 1 == 0 { z > 0. } else { z < 0. },
                    "flipped face {t:?} at {w}x{h}"
                );
            }
        }
    }
}

#[test]
fn enclosed_backdrop_needs_geometry_and_colour_and_respects_user_masks() {
    // A plate with an off-centre aperture and a painted mark of identical colour.
    let (w, h) = (128u32, 104u32);
    let subject = |x, y| (15..108).contains(&x) && (10..89).contains(&y);
    let cut = |x, y| (78..96).contains(&x) && (31..63).contains(&y);
    let paint = |x, y| (25..43).contains(&x) && (31..63).contains(&y);
    let mask = GrayImage::from_fn(w, h, |x, y| Luma([if subject(x, y) { 255 } else { 0 }]));
    let image = RgbImage::from_fn(w, h, |x, y| {
        if !subject(x, y) || cut(x, y) || paint(x, y) {
            Rgb([17, 50, 79])
        } else {
            Rgb([243, 217, 163])
        }
    });
    let mut field = Field {
        w: w as usize,
        h: h as usize,
        low: 1.,
        high: 9.,
        data: (0..h)
            .flat_map(|y| {
                (0..w).map(move |x| {
                    if y > 96 {
                        9.
                    } else if subject(x, y) && !cut(x, y) {
                        3.
                    } else {
                        1.
                    }
                })
            })
            .collect(),
    };
    let (refined, n) = opening::recover(&image, &mask, &field, None).unwrap();
    assert_eq!(n, 1);
    assert_eq!(refined[(88, 45)], Luma([0]));
    assert_eq!(refined[(33, 45)], Luma([255]));
    assert!(opening::recover(&image, &mask, &field, Some([0.68, 0.45])).is_none());
    let mut decoration = image.clone();
    for (x, y, c) in decoration.enumerate_pixels_mut() {
        if cut(x, y) {
            *c = Rgb([94, 132, 31]);
        }
    }
    assert!(opening::recover(&decoration, &mask, &field, None).is_none());

    let tmp = Temp::new();
    let png = tmp.0.join("source.png");
    let dpt = tmp.0.join("field.dpt");
    let mut buf = Vec::from_iter([w, h].into_iter().flat_map(u32::to_le_bytes));
    buf.extend(field.data.iter().copied().flat_map(f32::to_le_bytes));
    fs::write(&dpt, buf).unwrap();
    image.save(&png).unwrap();
    let run = |label: &str, depth| {
        reconstruct(Options {
            image: Some(png.clone()),
            object_depth: depth,
            ..options(tmp.0.join(label))
        })
        .unwrap()
    };
    let mono = run("mono", None);
    assert!(mono["object"]["fit"].get("openings").is_none());
    image::RgbaImage::from_fn(w, h, |x, y| {
        let [r, g, b] = image[(x, y)].0;
        image::Rgba([r, g, b, mask[(x, y)][0]])
    })
    .save(&png)
    .unwrap();
    let supplied = run("alpha", Some(dpt));
    assert_eq!(supplied["object"]["fit"]["segmentation"], "alpha");
    assert!(supplied["object"]["fit"].get("openings").is_none());
    field.data.fill(1.);
    assert!(opening::recover(&image, &mask, &field, None).is_none());
}

// Test the exported primitive, where welded positions can still carry distinct UVs.
fn check_area(mesh: &Mesh) {
    let (p, _, uv, indices) = mesh.gltf_vertices();
    for ids in indices.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|k| ids[k] as usize);
        assert!((p[b] - p[a]).cross(p[c] - p[a]).length_squared() > 0.);
        let [a, b, c] = [a, b, c].map(|i| glam::Vec2::from_array(uv[i]));
        assert!(
            (b - a).perp_dot(c - a).abs() > 1e-13,
            "Texture collapsed at {a:?}, {b:?}, {c:?}"
        );
    }
}

#[test]
fn exterior_and_interior_walls_have_area_after_uv_split() {
    let (rgb, mut mask) = synthetic();
    for x in 37..55 {
        for y in 48..68 {
            mask.put_pixel(x, y, Luma([0]));
        }
    }
    let (m, fit) = volume::fit(&rgb, &mask, None, None, 1., 235).unwrap();
    assert!(fit["appearance"]["wall"].is_object());
    check_area(&m);
}

#[test]
fn registered_chart_projects_recesses_without_bleed_through() {
    let mut mesh = Mesh {
        fabric: RgbImage::new(160, 80),
        ..Default::default()
    };
    // Four disjoint test pieces in world space. A near face hides another.
    // The recessed face is visible at a different z despite having smaller x.
    for (x, z, flip) in [
        (0.4, 0.5, false),
        (0.3, 0.5, false),
        (-0.1, 0., false),
        (0.4, -0.28, true),
    ] {
        let v = mesh.xyz.len() as u32;
        for (y, d) in [(0.3, 0.), (-0.3, 0.), (-0.3, 0.2)] {
            mesh.point(Vec3::new(x, y, z - d), [0.25, 0.5 - y * 0.8]);
        }
        mesh.idx.extend(if flip {
            [v + 1, v, v + 2]
        } else {
            [v, v + 1, v + 2]
        });
    }
    let side = Subject {
        image: RgbImage::from_pixel(64, 64, Rgb([23, 71, 134])),
        mask: GrayImage::from_pixel(64, 64, Luma([255])),
        alpha: true,
    };
    appearance::attach_profile(&mut mesh, &side, [-0.5, 0.5]).unwrap();
    let chart = &mesh.profile.as_ref().unwrap().1;
    assert_eq!(
        chart.iter().map(|p| p.0).collect::<Vec<_>>(),
        [0, 1, 2, 6, 7, 8]
    );
}

#[test]
fn paired_gaps_have_no_open_edges_or_collapsed_charts() {
    // A slotted block seen from two directions. No depth prior.
    let image = RgbImage::from_pixel(128, 128, Rgb([92, 104, 17]));
    let mask = GrayImage::from_fn(128, 128, |x, y| {
        let inside = (10..118).contains(&x)
            && (10..118).contains(&y)
            && !((77..101).contains(&x) && (32..96).contains(&y));
        Luma([if inside { 255 } else { 0 }])
    });
    let side = Subject {
        image: image.clone(),
        mask: mask.clone(),
        alpha: true,
    };
    let (m, info) = volume::fit(&image, &mask, None, Some(&side), 1., 235).unwrap();
    assert_eq!(info["volume_model"], "paired_silhouettes");
    assert_eq!(info["section"]["provenance"], "inferred");
    let mut edges = HashMap::new();
    for t in m.idx.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let counts = edges.entry((a.min(b), a.max(b))).or_insert([0usize; 2]);
            counts[usize::from(a > b)] += 1;
        }
    }
    assert!(!edges.is_empty() && edges.values().all(|e| *e == [1, 1]));
    check_area(&m);
}
