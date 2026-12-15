use super::*;

fn geometry(positions: &[[f64; 3]], faces: &[Face]) -> Geometry {
    let pos = positions
        .iter()
        .map(|p| V::from_array(*p))
        .collect::<Vec<_>>();
    Geometry {
        point: Geometry::weld_ids(&pos),
        pos,
        normals: vec![],
        tangents: vec![],
        uv: vec![],
        faces: faces.to_vec(),
    }
}

fn shell() -> Geometry {
    // Last triangle is entirely inside the tetrahedron x+y+z <= 4.
    geometry(
        &[
            [0., 0., 0.],
            [4., 0., 0.],
            [0., 4., 0.],
            [0., 0., 4.],
            [0.5, 0.5, 0.5],
            [0.6, 0.5, 0.5],
            [0.5, 0.6, 0.5],
        ],
        &[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3], [4, 5, 6]],
    )
}

#[test]
fn only_closed_outward_shells_can_hide_detail() {
    let mut g = shell();
    hidden::remove(&mut g);
    assert_eq!(g.faces, &shell().faces[..4]);
    for (i, mut g) in [shell(), shell()].into_iter().enumerate() {
        if i == 0 {
            g.faces.remove(1);
        } else {
            g.faces[0].swap(0, 1);
        }
        let original = g.faces.clone();
        hidden::remove(&mut g);
        assert_eq!(g.faces, original);
    }
}

#[test]
fn retain_touching_and_crossing_faces_even_with_an_inside_centroid() {
    for z in [3., 3.2] {
        let mut g = shell();
        g.pos[4].z = z;
        hidden::remove(&mut g);
        assert_eq!(g.faces.len(), 5);
    }
}

#[test]
fn preserve_uv_splits_while_finding_connected_components() {
    let mut g = shell();
    g.pos.push(g.pos[0]);
    g.faces[0][0] = 7;
    g.point = Geometry::weld_ids(&g.pos);
    g.uv = vec![DVec2::ZERO; 8];
    g.uv[7] = DVec2::ONE;
    hidden::remove(&mut g);
    assert_eq!(g.faces.len(), 4);
    assert_eq!(g.faces[0][0], 7);
    assert_eq!(g.faces[1][0], 0);
}

#[test]
fn collapse_interior_in_plane_but_preserve_borders_and_uv_features() {
    fn panel() -> Geometry {
        let mut g = geometry(
            &[
                [0., 0., 0.],
                [1., 0., 0.],
                [1., 1., 0.],
                [0., 1., 0.],
                [0.5, 0.5, 0.],
            ],
            &[[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        );
        g.uv = g.pos.iter().map(|v| v.truncate()).collect();
        g
    }
    let mut g = panel();
    collapse::simplify(&mut g, 1e-6);
    assert_eq!(g.faces.len(), 2);
    assert!(g.faces.iter().flatten().all(|&k| k < 4));
    let mut g = panel();
    g.uv[4].x += 0.1;
    collapse::simplify(&mut g, 1e-6);
    assert_eq!(g.faces.len(), 4);
    let mut g = panel();
    g.pos[4].z = 0.05;
    collapse::simplify(&mut g, 1e-6);
    assert_eq!(g.faces.len(), 4);
}

// A closed octahedron with individually indexed UV and shading charts.
// There is no shared render index, only the positions identify neighbours.
fn faceted() -> Geometry {
    let vertices = [V::Z, -V::Z, V::X, V::Y, -V::X, -V::Y];
    let mut g = geometry(&[], &[]);
    for i in 0..4 {
        let a = i + 2;
        let b = (i + 1) % 4 + 2;
        for f in [[0, a, b], [1, b, a]] {
            let k = g.pos.len();
            let [a, b, c] = f.map(|j| vertices[j]);
            let n = (b - a).cross(c - a).normalize();
            g.faces.push([k, k + 1, k + 2]);
            g.pos.extend([a, b, c]);
            g.normals.extend([n; 3]);
            let tangent = (b - a).normalize().extend(1.).to_array();
            g.tangents.extend([tangent; 3]);
            g.uv.extend([DVec2::ZERO, DVec2::X, DVec2::Y]);
        }
    }
    g.point = Geometry::weld_ids(&g.pos);
    g
}
fn rebuild(g: Geometry, count: usize, s: Retopology) -> Geometry {
    let mut p = Prepared {
        g,
        rows: BTreeMap::new(),
        indices: Row {
            accessor: 0,
            view: 0,
            width: 0,
            count: 0,
            bytes: &[],
        },
        m: 0,
        p: 0,
        mesh: String::new(),
        high: None,
        before: 0,
        middle: 0,
        trimmed: 0,
        original: 0,
    };
    retopology::rebuild(std::slice::from_mut(&mut p), s, &[count], &[]).unwrap();
    p.g
}
#[test]
fn retopologizes_chart_splits_and_accounts_for_instancing() {
    let settings = Retopology::new(12);
    let a = rebuild(faceted(), 2, settings);
    let b = rebuild(faceted(), 2, settings);
    assert_eq!(a.faces.len(), 6);
    assert_eq!(rebuild(faceted(), 1, settings).faces.len(), 8);
    assert_eq!(a.pos, b.pos);
    assert_eq!(a.faces, b.faces);
    assert_eq!(a.uv, faceted().uv);
    let mut edges = BTreeMap::new();
    let ids = Geometry::weld_ids(&a.pos);
    for &f in &a.faces {
        for i in 0..3 {
            let (u, v) = (ids[f[i]], ids[f[(i + 1) % 3]]);
            assert_ne!(u, v);
            assert!(edges.insert((u, v), ()).is_none());
            let k = f[i];
            let t = V::from_slice(&a.tangents[k][..3]);
            assert!(t.dot(a.normals[k]).abs() < 1e-6);
        }
    }
    assert!(edges.keys().all(|&(u, v)| edges.contains_key(&(v, u))));
}
#[test]
fn retopology_respects_topological_and_geometric_stops() {
    let mut s = Retopology::new(1);
    assert_eq!(rebuild(shell(), 1, s).faces.len(), 5);
    s.max_plane_error = Some(0.);
    assert_eq!(rebuild(faceted(), 1, s).faces.len(), 8);
    s.refit = f64::NAN;
    assert!(s.validate().is_err());
    assert!(Retopology::new(0).validate().is_err());
}
#[test]
fn disconnected_stars_cannot_be_welded_into_one_sheet() {
    let g = geometry(
        &[
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [-1., 0., 0.],
            [0., -1., 0.],
        ],
        &[[0, 1, 2], [0, 3, 4]],
    );
    assert_eq!(rebuild(g, 1, Retopology::new(1)).faces.len(), 2);
}

#[test]
fn qem_optimal_placement_preserves_curved_cylinder_within_plane_bound() {
    // Build a smooth open-ended 24-segment cylinder strip with 3 rings (96 triangles).
    let segs = 24usize;
    let rings = 3usize;
    let r = 0.5f64;
    let mut pos = Vec::new();
    let mut normals = Vec::new();
    let mut uv = Vec::new();
    let mut tangents = Vec::new();
    for j in 0..rings {
        let z = j as f64 * 0.25;
        for i in 0..segs {
            let a = (i as f64 / segs as f64) * std::f64::consts::TAU;
            let (s, c) = a.sin_cos();
            pos.push(V::new(r * c, r * s, z));
            normals.push(V::new(c, s, 0.0));
            uv.push(DVec2::new(i as f64 / segs as f64, j as f64 / (rings - 1) as f64));
            tangents.push([-s, c, 0.0, 1.0]);
        }
    }
    let mut faces = Vec::new();
    for j in 0..(rings - 1) {
        for i in 0..segs {
            let ni = (i + 1) % segs;
            let a = j * segs + i;
            let b = j * segs + ni;
            let c = (j + 1) * segs + ni;
            let d = (j + 1) * segs + i;
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        }
    }
    let g = Geometry {
        point: Geometry::weld_ids(&pos),
        pos,
        normals,
        uv,
        tangents,
        faces,
    };
    let mut s = Retopology::new(64);
    s.max_plane_error = Some(0.02);
    s.optimal_placement = true;
    let out = rebuild(g, 1, s);
    assert!(out.faces.len() <= 64);
    // No vertex may balloon outward or collapse inward past the bounded radial error.
    for f in &out.faces {
        for &k in f {
            let rad = out.pos[k].x.hypot(out.pos[k].y);
            assert!(
                (rad - r).abs() <= 0.025,
                "vertex radius drifted too far from cylinder: rad={rad}"
            );
        }
    }
}
