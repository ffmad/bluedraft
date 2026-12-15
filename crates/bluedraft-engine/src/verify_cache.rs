//! Content-addressed per-mesh & pairwise verification receipt cache.
//!
//! Keyed by each mesh's exact world-space `(verts, normals, tris)` SHA-256 so editing
//! one part in a multi-part assembly skips recomputing single-mesh topology/winding/DFM
//! stats and clean-clean pairwise BVH checks (`CC=1`, Z-fighting, swept-joint collisions,
//! parting gap, bore clearance) while preserving exact equivalence with a cold full run.
use crate::dfm::{HeatmapSample, OrientationScore};
use crate::mesh::TopologyStats;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const CACHE_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedMeshGeo {
    pub topo: TopologyStats,
    pub valid_tris: usize,
    pub reversed_tris: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedMeshDfm {
    pub area_mm2: f64,
    pub vol_mm3: f64,
    pub wall_sample_count: usize,
    pub min_w: Option<f64>,
    pub p05_w: Option<f64>,
    pub med_w: Option<f64>,
    pub thin_pct: f64,
    pub thinnest: Option<(f64, [f64; 3], [f64; 3])>,
    pub standing_ov_pct: f64,
    pub best_orient: OrientationScore,
    pub heatmap_samples: Vec<HeatmapSample>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedSweepHit {
    pub step_idx: usize,
    pub state: f64,
    pub point: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedBorePair {
    pub min_dist: f64,
    pub radial_gap: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyMeshCache {
    pub version: u32,
    #[serde(default)]
    pub mesh_geo: BTreeMap<String, CachedMeshGeo>,
    #[serde(default)]
    pub mesh_dfm: BTreeMap<String, CachedMeshDfm>,
    #[serde(default)]
    pub cc_touch: BTreeMap<String, bool>,
    #[serde(default)]
    pub zfight_area: BTreeMap<String, f64>,
    #[serde(default)]
    pub sweep_pair: BTreeMap<String, Option<CachedSweepHit>>,
    #[serde(default)]
    pub parting_dist: BTreeMap<String, f64>,
    #[serde(default)]
    pub bore_pair: BTreeMap<String, CachedBorePair>,
    #[serde(skip)]
    pub hits: usize,
    #[serde(skip)]
    pub misses: usize,
}

impl Default for VerifyMeshCache {
    fn default() -> Self {
        Self {
            version: CACHE_VERSION,
            mesh_geo: BTreeMap::new(),
            mesh_dfm: BTreeMap::new(),
            cc_touch: BTreeMap::new(),
            zfight_area: BTreeMap::new(),
            sweep_pair: BTreeMap::new(),
            parting_dist: BTreeMap::new(),
            bore_pair: BTreeMap::new(),
            hits: 0,
            misses: 0,
        }
    }
}

impl VerifyMeshCache {
    pub fn load(path: &Path) -> Self {
        let Ok(bytes) = std::fs::read(path) else {
            return Self::default();
        };
        let Ok(cache) = serde_json::from_slice::<Self>(&bytes) else {
            return Self::default();
        };
        if cache.version != CACHE_VERSION {
            return Self::default();
        }
        cache
    }

    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let bytes = serde_json::to_vec(self)?;
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn canonical_pair_key(a: &str, b: &str, param_bits: u64) -> String {
        if a <= b {
            format!("{a}|{b}|{param_bits:016x}")
        } else {
            format!("{b}|{a}|{param_bits:016x}")
        }
    }

    pub fn ordered_pair_key(a: &str, b: &str, extra: &str) -> String {
        format!("{a}>{b}|{extra}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dfm::{run_dfm_check_meshes, DfmOptions, DfmProcess};
    use crate::mesh::{Aabb, Aabb32, BvhNode, LoadedGlbScene, TriMesh};
    use crate::schema::BlueprintSpec;
    use crate::solve::solve_blueprint;
    use crate::verify_geo::verify_geometry_scene;
    use glam::DVec3;

    fn make_box_mesh(
        name: &str,
        mat: &str,
        lo: [f64; 3],
        hi: [f64; 3],
        flip_normals: bool,
    ) -> TriMesh {
        let [x0, y0, z0] = lo;
        let [x1, y1, z1] = hi;
        let faces: [([DVec3; 4], DVec3); 6] = [
            (
                [
                    DVec3::new(x0, y0, z1),
                    DVec3::new(x1, y0, z1),
                    DVec3::new(x1, y1, z1),
                    DVec3::new(x0, y1, z1),
                ],
                DVec3::Z,
            ),
            (
                [
                    DVec3::new(x1, y0, z0),
                    DVec3::new(x0, y0, z0),
                    DVec3::new(x0, y1, z0),
                    DVec3::new(x1, y1, z0),
                ],
                DVec3::NEG_Z,
            ),
            (
                [
                    DVec3::new(x1, y0, z1),
                    DVec3::new(x1, y0, z0),
                    DVec3::new(x1, y1, z0),
                    DVec3::new(x1, y1, z1),
                ],
                DVec3::X,
            ),
            (
                [
                    DVec3::new(x0, y0, z0),
                    DVec3::new(x0, y0, z1),
                    DVec3::new(x0, y1, z1),
                    DVec3::new(x0, y1, z0),
                ],
                DVec3::NEG_X,
            ),
            (
                [
                    DVec3::new(x0, y1, z1),
                    DVec3::new(x1, y1, z1),
                    DVec3::new(x1, y1, z0),
                    DVec3::new(x0, y1, z0),
                ],
                DVec3::Y,
            ),
            (
                [
                    DVec3::new(x0, y0, z0),
                    DVec3::new(x1, y0, z0),
                    DVec3::new(x1, y0, z1),
                    DVec3::new(x0, y0, z1),
                ],
                DVec3::NEG_Y,
            ),
        ];
        let mut verts = Vec::with_capacity(24);
        let mut normals = Vec::with_capacity(24);
        let mut tris = Vec::with_capacity(12);
        for (quad, n) in faces {
            let base = verts.len();
            let nn = if flip_normals { -n } else { n };
            for v in quad {
                verts.push(v);
                normals.push(nn);
            }
            tris.push([base, base + 1, base + 2]);
            tris.push([base, base + 2, base + 3]);
        }
        TriMesh::new(
            name.to_string(),
            name.to_string(),
            mat.to_string(),
            Some(0),
            verts,
            normals,
            Vec::new(),
            tris,
        )
    }

    fn empty_scene(meshes: Vec<TriMesh>) -> LoadedGlbScene {
        let doc = gltf::Document::from_json(gltf::json::Root::default()).unwrap();
        LoadedGlbScene {
            glb_path: "mem.glb".to_string(),
            glb_sha256: "deadbeef".to_string(),
            scale_from_m: 1000.0,
            meshes,
            doc,
            buffers: Vec::new(),
        }
    }

    #[test]
    fn bvh_node_is_32_bytes_and_conservatively_encloses_f64_aabb() {
        assert_eq!(std::mem::size_of::<BvhNode>(), 32);
        let aabb = Aabb {
            min: [1.0 + 1e-12, -1e-30, -123.456_789_012_3],
            max: [1.0 + 2e-12, 1e-30, 123.456_789_012_3],
        };
        let b32 = Aabb32::from_aabb(&aabb);
        for axis in 0..3 {
            assert!((b32.min[axis] as f64) <= aabb.min[axis]);
            assert!((b32.max[axis] as f64) >= aabb.max[axis]);
        }
        assert!(b32.overlaps_aabb(&aabb));
    }

    #[test]
    fn reversed_winding_is_reported_once_not_duplicated() {
        let toml = r#"
[meta]
name = "winding_test"
units = "mm"

[envelope]
kind = "box"
size = ["20", "20", "20"]

[[parts]]
id = "body"
role = "shell_outer"
layer = "chassis"
mesh_patterns = ["body*"]
pos = ["0", "0", "0"]
size = ["20", "20", "20"]
"#;
        let spec: BlueprintSpec = toml::from_str(toml).unwrap();
        let solved = solve_blueprint(&spec).unwrap();
        let scene = empty_scene(vec![make_box_mesh(
            "body",
            "abs",
            [-10.0, -10.0, -10.0],
            [10.0, 10.0, 10.0],
            true,
        )]);
        let rep = verify_geometry_scene(&scene, &solved, &[], None, 12, None).unwrap();
        let rw_count = rep
            .defects
            .iter()
            .filter(|d| d.category == "reversed_winding")
            .count();
        assert_eq!(rw_count, 1, "reversed_winding must not be emitted twice");
    }

    #[test]
    fn cache_hit_and_single_part_edit_match_cold_run_exactly() {
        let toml = r#"
[meta]
name = "cache_equiv_test"
units = "mm"

[envelope]
kind = "box"
size = ["60", "30", "30"]

[[parts]]
id = "body"
role = "shell_outer"
layer = "chassis"
mesh_patterns = ["body*"]
pos = ["-10", "0", "0"]
size = ["40", "20", "20"]

[[parts]]
id = "plate"
role = "structure"
layer = "chassis"
mesh_patterns = ["plate*"]
pos = ["20", "0", "0"]
size = ["20", "20", "20"]

[[parts]]
id = "slider"
role = "removable"
layer = "moving"
mesh_patterns = ["slider*"]
pos = ["0", "16", "0"]
size = ["8", "8", "8"]

[[joints]]
id = "slide_x"
kind = "slide"
part_ids = ["slider"]
obstacles = ["body", "plate"]
axis = [1.0, 0.0, 0.0]
pivot = [0.0, 16.0, 0.0]
range = [0.0, 12.0]
"#;
        let spec: BlueprintSpec = toml::from_str(toml).unwrap();
        let solved = solve_blueprint(&spec).unwrap();
        let dfm_opts = DfmOptions {
            process: DfmProcess::Mold,
            ..DfmOptions::default()
        };

        let m_body = make_box_mesh("body", "abs", [-30.0, -10.0, -10.0], [10.0, 10.0, 10.0], false);
        let m_plate = make_box_mesh("plate", "steel", [10.0, -10.0, -10.0], [30.0, 10.0, 10.0], false);
        let m_slider = make_box_mesh("slider", "pom", [-4.0, 12.0, -4.0], [4.0, 20.0, 4.0], false);

        let scene1 = empty_scene(vec![m_body.clone(), m_plate.clone(), m_slider.clone()]);

        // 1. Cold run without cache
        let cold_geo1 = verify_geometry_scene(&scene1, &solved, &[], None, 12, None).unwrap();
        let cold_dfm1 = run_dfm_check_meshes("mem.glb", "deadbeef", &scene1.meshes, &solved, &dfm_opts, None).unwrap();

        // 2. Populate cache
        let mut cache = VerifyMeshCache::default();
        let pop_geo1 = verify_geometry_scene(&scene1, &solved, &[], None, 12, Some(&mut cache)).unwrap();
        let pop_dfm1 = run_dfm_check_meshes("mem.glb", "deadbeef", &scene1.meshes, &solved, &dfm_opts, Some(&mut cache)).unwrap();
        assert_eq!(serde_json::to_string(&cold_geo1).unwrap(), serde_json::to_string(&pop_geo1).unwrap());
        assert_eq!(serde_json::to_string(&cold_dfm1).unwrap(), serde_json::to_string(&pop_dfm1).unwrap());
        assert!(cache.misses > 0);

        // 3. Full warm hit run (0 misses!)
        cache.hits = 0;
        cache.misses = 0;
        let warm_geo1 = verify_geometry_scene(&scene1, &solved, &[], None, 12, Some(&mut cache)).unwrap();
        let warm_dfm1 = run_dfm_check_meshes("mem.glb", "deadbeef", &scene1.meshes, &solved, &dfm_opts, Some(&mut cache)).unwrap();
        assert_eq!(cache.misses, 0, "identical scene should have 0 cache misses");
        assert!(cache.hits >= 6);
        assert_eq!(serde_json::to_string(&cold_geo1).unwrap(), serde_json::to_string(&warm_geo1).unwrap());
        assert_eq!(serde_json::to_string(&cold_dfm1).unwrap(), serde_json::to_string(&warm_dfm1).unwrap());

        // 4. Edit 1 part (`slider` lowered so it collides during slide) -> unchanged `body` & `plate` hit cache,
        // dirty `slider` misses & detects exact collision matching fresh cold run!
        let m_slider_dirty = make_box_mesh("slider", "pom", [-4.0, 4.0, -4.0], [4.0, 12.0, 4.0], false);
        let scene2 = empty_scene(vec![m_body, m_plate, m_slider_dirty]);
        cache.hits = 0;
        cache.misses = 0;
        let inc_geo2 = verify_geometry_scene(&scene2, &solved, &[], None, 12, Some(&mut cache)).unwrap();
        let inc_dfm2 = run_dfm_check_meshes("mem.glb", "deadbeef", &scene2.meshes, &solved, &dfm_opts, Some(&mut cache)).unwrap();
        assert!(cache.hits > 0, "unchanged meshes must hit cache");
        assert!(cache.misses > 0, "edited mesh must miss cache");

        let cold_geo2 = verify_geometry_scene(&scene2, &solved, &[], None, 12, None).unwrap();
        let cold_dfm2 = run_dfm_check_meshes("mem.glb", "deadbeef", &scene2.meshes, &solved, &dfm_opts, None).unwrap();
        assert_eq!(serde_json::to_string(&cold_geo2).unwrap(), serde_json::to_string(&inc_geo2).unwrap());
        assert_eq!(serde_json::to_string(&cold_dfm2).unwrap(), serde_json::to_string(&inc_dfm2).unwrap());
        assert!(!inc_geo2.sweep_checks[0].passed, "edited colliding slider must fail sweep check");
    }
}
