//! Cull triangles strictly inside a different closed component of the same
//! opaque primitive. Boundary contacts and crossing triangles always survive.
//! An export with buried faces removed is unsuitable for sectioning or CAD.
use super::{Geometry, V};
use crate::mesh::{Aabb, TriMesh, UnionFind};
use std::collections::{BTreeMap, HashMap};

fn bounds(t: [V; 3]) -> Aabb {
    let mut b = Aabb::empty();
    for p in t {
        b.expand_point(p)
    }
    b
}
fn edges(t: [V; 3]) -> [V; 3] {
    [t[1] - t[0], t[2] - t[1], t[0] - t[2]]
}
fn touches(a: [V; 3], b: [V; 3], epsilon: f64) -> bool {
    // Separating axes of triangles. If inconclusive (e.g. coplanar),
    // retain detail. Axes need not be normalized for this test.
    let separate = |axis: V| {
        let margin = epsilon * axis.length();
        let interval = |t: [V; 3]| {
            let s = t.map(|p| p.dot(axis));
            (s[0].min(s[1]).min(s[2]), s[0].max(s[1]).max(s[2]))
        };
        let (l, r) = interval(a);
        let (u, v) = interval(b);
        r + margin < u || v + margin < l
    };
    let e = edges(a);
    let f = edges(b);
    !(separate(e[0].cross(e[1]))
        || separate(f[0].cross(f[1]))
        || e.iter().any(|u| f.iter().any(|v| separate(u.cross(*v)))))
}
fn crosses(m: &TriMesh, a: [V; 3], bb: &Aabb, epsilon: f64) -> bool {
    let mut stack = [0usize; 64];
    let mut sp = 1usize;
    while sp > 0 {
        sp -= 1;
        let i = stack[sp];
        let node = &m.bvh.nodes[i];
        if !node.aabb.overlaps_aabb(bb) {
            continue;
        }
        if !node.is_leaf() {
            if sp + 2 <= stack.len() {
                stack[sp] = node.right_child();
                stack[sp + 1] = crate::mesh::BvhNode::left_child(i);
                sp += 2;
            }
            continue;
        }
        for &k in &m.bvh.tri_indices[node.tri_range()] {
            let b = m.tris[k].map(|i| m.verts[i]);
            if bb.overlaps(&bounds(b)) && touches(a, b, epsilon) {
                return true;
            }
        }
    }
    false
}

fn solid(g: &Geometry, part: &[usize]) -> Option<TriMesh> {
    let mut verts = vec![];
    let mut map = HashMap::new();
    let mut triangles = vec![];
    let mut balance = HashMap::<(usize, usize), (i32, u32)>::new();
    let mut vol = 0.;
    for &i in part {
        let tri = g.faces[i].map(|k| {
            *map.entry(g.point[k]).or_insert_with(|| {
                verts.push(g.pos[k]);
                verts.len() - 1
            })
        });
        let [a, b, c] = tri.map(|k| verts[k] - verts[0]);
        let n = (b - a).cross(c - a);
        if n.length_squared() == 0. {
            return None;
        }
        vol += a.dot(n);
        for j in 0..3 {
            let (u, v) = (tri[j], tri[(j + 1) % 3]);
            let pair = balance.entry((u.min(v), u.max(v))).or_default();
            pair.0 += if u < v { 1 } else { -1 };
            pair.1 += 1;
        }
        triangles.push(tri);
    }
    if vol <= 0. || balance.values().any(|&v| v != (0, 2)) {
        return None;
    }
    Some(TriMesh::new(
        String::new(),
        String::new(),
        String::new(),
        None,
        verts,
        vec![],
        vec![],
        triangles,
    ))
}

fn inside(m: &TriMesh, tri: [V; 3]) -> bool {
    let eps = m.aabb.size().max_element() * 1e-7 + 1e-7;
    let bb = bounds(tri).expanded_by(eps);
    if (0..3).any(|k| bb.min[k] <= m.aabb.min[k] || bb.max[k] >= m.aabb.max[k]) {
        return false;
    }
    // On a closed outward-oriented shell, every ray starting inside exits
    // first. Reject a missing hit or a grazing hit in any of three directions.
    let p = (tri[0] + tri[1] + tri[2]) / 3.;
    for d in [
        V::new(1., 0.29, 0.57),
        V::new(-0.73, 1., -0.36),
        V::new(0.11, -0.66, -1.),
    ] {
        if !m
            .raycast(p, d, f64::INFINITY)
            .is_some_and(|(dist, _, n)| dist > eps && n.dot(d) > 1e-5)
        {
            return false;
        }
    }
    !crosses(m, tri, &bb, eps)
}

pub(super) fn remove(g: &mut Geometry) {
    let mut uf = UnionFind::new(g.pos.len());
    for face in &g.faces {
        let [x, y, z] = face.map(|i| g.point[i]);
        uf.union(x, y);
        uf.union(x, z);
    }
    let mut parts = BTreeMap::<usize, Vec<usize>>::new();
    for (i, tri) in g.faces.iter().enumerate() {
        parts.entry(uf.find(g.point[tri[0]])).or_default().push(i);
    }
    if parts.len() <= 1 {
        return;
    }
    let mut buried = vec![false; g.faces.len()];
    let mut solids = parts
        .iter()
        .filter_map(|(&id, part)| solid(g, part).map(|m| (id, m)))
        .collect::<Vec<_>>();
    solids.sort_by(|a, b| a.1.aabb.min[0].total_cmp(&b.1.aabb.min[0]));
    for (id, part) in parts {
        let mut bb = Aabb::empty();
        for &i in &part {
            for k in g.faces[i] {
                bb.expand_point(g.pos[k]);
            }
        }
        for &(other, ref m) in &solids {
            if m.aabb.min[0] >= bb.max[0] {
                break;
            }
            if id == other || !m.aabb.overlaps(&bb) {
                continue;
            }
            for &i in &part {
                if !buried[i] && inside(m, g.faces[i].map(|k| g.pos[k])) {
                    buried[i] = true;
                }
            }
        }
    }
    let mut ids = buried.into_iter();
    g.faces.retain(|_| !ids.next().unwrap());
}
