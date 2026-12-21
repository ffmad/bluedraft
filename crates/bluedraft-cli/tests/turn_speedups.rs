use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("bd-speedup-{tag}-{}-{n}-{nanos}", std::process::id()));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn path(&self) -> &std::path::Path {
        &self.0
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bluedraft_bin() -> String {
    env!("CARGO_BIN_EXE_bluedraft").to_string()
}

fn has_sculta() -> bool {
    Command::new("sculta")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

#[test]
fn schema_compact_and_toml_hints_work() {
    let out = Command::new(bluedraft_bin())
        .args(["schema", "--compact"])
        .output()
        .expect("run bluedraft schema --compact");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let txt = String::from_utf8_lossy(&out.stdout);
    assert!(txt.contains("bake_config.json"));
    assert!(txt.contains("production.json"));
    assert!(txt.contains("bd_shell_lower"));
    assert!(txt.contains("bd_cranium"));
    assert!(txt.contains("bd_body_quad"));
    assert!(txt.contains("bd_braid_trunk"));
    assert!(txt.contains("bd_wheel_tire"));
    assert!(txt.contains("bd_organic"));
    assert!(txt.contains("bluedraft check"));

    // Verify parse_blueprint_toml hints surface on CLI `solve`
    let dir = TempDir::new("schema");
    let bad_bp = dir.path().join("bad.bp.toml");
    fs::write(
        &bad_bp,
        r#"
[meta]
name = "Bad"
[[parts]]
id = "body"
label = "Body"
role = "shell_outer"
layer = "chassis"
shape = "box"
position = [0, 5, 0]
size = [20, 10, 10]
"#,
    )
    .unwrap();
    let res = Command::new(bluedraft_bin())
        .args(["solve", bad_bp.to_str().unwrap()])
        .output()
        .expect("run solve on bad blueprint");
    assert!(!res.status.success());
    let err = format!(
        "{}{}",
        String::from_utf8_lossy(&res.stdout),
        String::from_utf8_lossy(&res.stderr)
    );
    assert!(err.contains("Use `pos = [x, y, z]`"), "expected pos hint, got: {err}");
}

#[test]
fn kit_helpers_are_valid_single_line_library_and_watertight() {
    let dir = TempDir::new("schema");
    let kit_path = dir.path().join("kit.sculta");
    let out = Command::new(bluedraft_bin())
        .args(["kit", "--out", kit_path.to_str().unwrap()])
        .output()
        .expect("run bluedraft kit");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let src = fs::read_to_string(&kit_path).unwrap();
    for expected in [
        // 1. Solids, Shells & Capsules (15)
        "def bd_edge(",
        "def bd_rbox(",
        "def bd_shell_box(",
        "def bd_shell_lower(",
        "def bd_shell_upper(",
        "def bd_clamshell_lower(",
        "def bd_clamshell_upper(",
        "def bd_pill(",
        "def bd_pill_shell(",
        "def bd_oval(",
        "def bd_dome(",
        "def bd_capsule(",
        "def bd_ovoid(",
        "def bd_teardrop(",
        "def bd_lens(",
        // 2. Living Anatomy — Humans, Animals & Creatures (22)
        "def bd_cranium(",
        "def bd_hair_cap(",
        "def bd_nose_bridge(",
        "def bd_brow_lip(",
        "def bd_eye_globe(",
        "def bd_ear_cup(",
        "def bd_hair_lock(",
        "def bd_neck(",
        "def bd_torso(",
        "def bd_limb_seg(",
        "def bd_hand_palm(",
        "def bd_digit(",
        "def bd_paw_foot(",
        "def bd_body_quad(",
        "def bd_snout(",
        "def bd_beak(",
        "def bd_tail(",
        "def bd_horn(",
        "def bd_wing_blade(",
        "def bd_fish_tail(",
        "def bd_ball_joint(",
        "def bd_skirt_pleat(",
        // 3. Nature, Botany & Geology (12)
        "def bd_blade(",
        "def bd_branch(",
        "def bd_branch_fork(",
        "def bd_braid_trunk(",
        "def bd_leaf_fan(",
        "def bd_flower_bloom(",
        "def bd_canopy_tuft(",
        "def bd_mushroom(",
        "def bd_shell_spiral(",
        "def bd_rock(",
        "def bd_pebble(",
        "def bd_crystal(",
        // 4. Soft Goods, Garments, Textiles & Vessels (14)
        "def bd_cushion(",
        "def bd_bolster(",
        "def bd_drape(",
        "def bd_seat_shell(",
        "def bd_collar_cuff(",
        "def bd_taper_cyl(",
        "def bd_taper_box(",
        "def bd_wedge(",
        "def bd_vessel(",
        "def bd_vessel_curved(",
        "def bd_bowl(",
        "def bd_bottle(",
        "def bd_saucer(",
        "def bd_bevel_panel(",
        // 5. Structural Profiles, Architecture & Furniture (19)
        "def bd_board_slab(",
        "def bd_channel_u(",
        "def bd_channel_l(",
        "def bd_channel_t(",
        "def bd_channel_i(",
        "def bd_gusset(",
        "def bd_bracket_l(",
        "def bd_mount_tab(",
        "def bd_rect_frame(",
        "def bd_frame(",
        "def bd_molding(",
        "def bd_stair_run(",
        "def bd_spiral_stair(",
        "def bd_gable_roof(",
        "def bd_hip_roof(",
        "def bd_barrel_vault(",
        "def bd_column_turned(",
        "def bd_splay_leg(",
        "def bd_mullion_frame(",
        // 6. Openings, Cutouts & Seals (9)
        "def bd_recess_slot(",
        "def bd_arch_cut(",
        "def bd_gasket_rim(",
        "def bd_o_ring(",
        "def bd_counterbore(",
        "def bd_countersink(",
        "def bd_keyhole_slot(",
        "def bd_dovetail_slot(",
        "def bd_port_housing(",
        // 7. Turned, Vehicles, Robotics & Articulated Hardware (19)
        "def bd_boss(",
        "def bd_bush(",
        "def bd_bevel_cyl(",
        "def bd_collar(",
        "def bd_flange_ring(",
        "def bd_stepped_shaft(",
        "def bd_d_shaft(",
        "def bd_knurl_ring(",
        "def bd_dial(",
        "def bd_hinge_knuckle(",
        "def bd_clevis(",
        "def bd_hex_nut(",
        "def bd_hex_bolt(",
        "def bd_socket_bolt(",
        "def bd_wheel_tire(",
        "def bd_pulley(",
        "def bd_spring_coil(",
        "def bd_piston_strut(",
        "def bd_star_prism(",
        // 8. Vents, Grilles, Fins & Surface Relief (7)
        "def bd_fin_array(",
        "def bd_louver_panel(",
        "def bd_slot_grille(",
        "def bd_dot_grille(",
        "def bd_hex_grille(",
        "def bd_rib_strip(",
        "def bd_wire_run(",
        // 9. Tubes, Bends, Handles & Links (8)
        "def bd_span(",
        "def bd_elbow_90(",
        "def bd_arch_tube(",
        "def bd_u_handle(",
        "def bd_s_pipe(",
        "def bd_ergo_grip(",
        "def bd_chain_link(",
        "def bd_ring_row(",
        // 10. Patterns & PBR Material/UV Finishes (12)
        "def bd_bolt_circle(",
        "def bd_radial_array(",
        "def bd_grid_xy(",
        "def bd_stack(",
        "def bd_pair(",
        "def bd_finish(",
        "def bd_spun(",
        "def bd_lit(",
        "def bd_glass(",
        "def bd_organic(",
        "def bd_translucent(",
        "def bd_faceted(",
    ] {
        assert!(src.contains(expected), "kit.sculta missing {expected}");
    }

    // Confirm BlueDraft's own geometry_libraries parser accepts the generated kit without error
    let build_cfg = bluedraft_core::schema::BuildPipelineSpec {
        geometry_libraries: vec!["kit.sculta".to_string()],
        ..Default::default()
    };
    let loaded = bluedraft_core::project::recipe::library_source(dir.path(), Some(&build_cfg))
        .expect("kit.sculta must parse as a valid geometry_libraries file");
    assert_eq!(
        loaded.lines().filter(|l| l.trim_start().starts_with("def ")).count(),
        138,
        "expected 138 valid def lines in kit.sculta"
    );

    // Evaluate every single helper through `sculta eval --strict` to guarantee WT=ok NM=0 B=0
    if Command::new("sculta").arg("--version").output().is_ok() {
        let mut script = String::from("units(\"mm\")\n");
        script.push_str(&loaded);
        script.push_str(
            r#"
p001 = bd_finish(bd_edge(20,16,10,1.5), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p002 = bd_finish(bd_rbox(24,18,12,3.0,0.6), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p003 = bd_finish(bd_shell_box(30,24,14,2.0,4.0,0.6), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p004 = bd_finish(bd_shell_lower(40,30,16,2.0,5.0,0.6,1.2), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p005 = bd_finish(bd_shell_upper(40,30,10,2.0,5.0,0.6,1.2), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p006 = bd_finish(bd_clamshell_lower(40,30,16,2.0,5.0,0.6,1.2), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p007 = bd_finish(bd_clamshell_upper(40,30,10,2.0,5.0,0.6,1.2), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p008 = bd_finish(bd_pill(24,4.0,5.0), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p009 = bd_finish(bd_pill_shell(36,10.0,12.0,2.0), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p010 = bd_finish(bd_oval(16.0,10.0,12.0), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p011 = bd_finish(bd_dome(12.0,8.0), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p012 = bd_finish(bd_capsule(6.0,24.0), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p013 = bd_organic(bd_ovoid(10,12,15,0.22), "t", "m_org", (0.85,0.72,0.62))
p014 = bd_finish(bd_teardrop(10,24), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p015 = bd_glass(bd_lens(12,5), "t", "m_glass", (0.92,0.96,1.0), 0.05, 0.9, 1.52)
p016 = bd_organic(bd_cranium(16,20,24), "t", "m_org", (0.86,0.72,0.62))
p017 = bd_organic(bd_hair_cap(19,23,24,2.2), "t", "m_org", (0.24,0.16,0.11))
p018 = bd_organic(bd_nose_bridge(3.4,3.8,6.5), "t", "m_org", (0.86,0.72,0.62))
p019 = bd_organic(bd_brow_lip(5.2,1.6,1.6,0.18), "t", "m_org", (0.76,0.44,0.42))
p020 = bd_finish(bd_eye_globe(6.0,0.1), "t", "m1", (0.95,0.95,0.96), 0.0, 0.1)
p021 = bd_organic(bd_ear_cup(10,18,1.5), "t", "m_org", (0.74,0.52,0.34))
p022 = bd_organic(bd_hair_lock(6.0,3.0,24), "t", "m_org", (0.28,0.2,0.14))
p023 = bd_organic(bd_neck(5.5,4.5,14), "t", "m_org", (0.86,0.72,0.62))
p024 = bd_organic(bd_torso(32,20,22,15,28,18,42), "t", "m_org", (0.86,0.72,0.62))
p025 = bd_organic(bd_limb_seg(6.5,7.0,4.5,28,1.2), "t", "m_org", (0.86,0.72,0.62))
p026 = bd_organic(bd_hand_palm(10,12,3.5), "t", "m_org", (0.86,0.72,0.62))
p027 = bd_organic(bd_digit(2.2,1.2,12), "t", "m_org", (0.86,0.72,0.62))
p028 = bd_organic(bd_paw_foot(10,22,8), "t", "m_org", (0.74,0.52,0.34))
p029 = bd_organic(bd_body_quad(14,11,13,44), "t", "m_org", (0.74,0.52,0.34))
p030 = bd_organic(bd_snout(12,10,6,5,16), "t", "m_org", (0.74,0.52,0.34))
p031 = bd_finish(bd_beak(4.2,3.6,8.5,0.24), "t", "m1", (0.9,0.68,0.2), 0.0, 0.35)
p032 = bd_organic(bd_tail(4.0,1.0,32), "t", "m_org", (0.74,0.52,0.34))
p033 = bd_organic(bd_horn(4.5,0.8,24,0.45,30), "t", "m_org", (0.82,0.78,0.68))
p034 = bd_organic(bd_wing_blade(36,14,1.2), "t", "m_org", (0.88,0.88,0.9))
p035 = bd_organic(bd_fish_tail(22,28,2.4), "t", "m_org", (0.24,0.52,0.72))
p036 = bd_finish(bd_ball_joint(6.0,3.2,8.0), "t", "m1", (0.6,0.62,0.66), 0.7, 0.35)
p037 = bd_organic(bd_skirt_pleat(14,20,26,8,1.2,1.4), "t", "m_org", (0.22,0.32,0.46))
p038 = bd_organic(bd_blade(30,16,1.2,0.14,0.12), "t", "m_org", (0.3,0.6,0.3))
p039 = bd_organic(bd_branch(4.5,1.5,34), "t", "m_org", (0.48,0.36,0.24))
p040 = bd_organic(bd_branch_fork(4.0,1.4,32), "t", "m_org", (0.48,0.36,0.24))
p041 = bd_organic(bd_braid_trunk(3.0,3.2,34,1.5), "t", "m_org", (0.52,0.4,0.28))
p042 = bd_organic(bd_leaf_fan(22,8,0.9,5,160), "t", "m_org", (0.26,0.52,0.24))
p043 = bd_organic(bd_flower_bloom(14,10,6,0.35,0.8), "t", "m_org", (0.88,0.36,0.46))
p044 = bd_organic(bd_canopy_tuft(14,12,10,2), "t", "m_org", (0.24,0.48,0.22))
p045 = bd_organic(bd_mushroom(12,8,3.2,14), "t", "m_org", (0.82,0.35,0.26))
p046 = bd_organic(bd_shell_spiral(14,18,2.0), "t", "m_org", (0.86,0.78,0.66))
p047 = bd_faceted(bd_rock(24,20,16), "t", "m_fac", (0.52,0.5,0.48))
p048 = bd_organic(bd_pebble(22,18,12), "t", "m_org", (0.58,0.56,0.54))
p049 = bd_faceted(bd_crystal(6,28,8,6), "t", "m_fac", (0.62,0.84,0.96), 0.1, 0.15)
p050 = bd_finish(bd_cushion(40,32,12,3.0,2), "t", "m1", (0.6,0.6,0.6), 0.0, 0.8)
p051 = bd_organic(bd_bolster(7,28), "t", "m_org", (0.76,0.68,0.58))
p052 = bd_organic(bd_drape(32,28,1.2,4,3.0), "t", "m_org", (0.72,0.32,0.34))
p053 = bd_organic(bd_seat_shell(24,22,26,1.8), "t", "m_org", (0.68,0.48,0.32))
p054 = bd_finish(bd_collar_cuff(10,8,10,0.2), "t", "m1", (0.7,0.7,0.72), 0.2, 0.4)
p055 = bd_finish(bd_taper_cyl(10,6,18), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p056 = bd_finish(bd_taper_box(20,16,12,10,24), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p057 = bd_finish(bd_wedge(24,16,12), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p058 = bd_finish(bd_vessel(14,20,30,2.5,3.0), "t", "m1", (0.6,0.6,0.6), 0.0, 0.7)
p059 = bd_finish(bd_vessel_curved(12,20,15,32,2.5), "t", "m1", (0.6,0.6,0.6), 0.0, 0.7)
p060 = bd_finish(bd_bowl(18,12,2.0), "t", "m1", (0.84,0.8,0.75), 0.0, 0.3)
p061 = bd_finish(bd_bottle(11,4.5,24,10,1.8), "t", "m1", (0.3,0.58,0.42), 0.0, 0.18)
p062 = bd_finish(bd_saucer(16,22,5,2.0), "t", "m1", (0.6,0.6,0.6), 0.0, 0.7)
p063 = bd_finish(bd_bevel_panel(40,30,6,4.0,2.0,0.5), "t", "m1", (0.6,0.6,0.6), 0.2, 0.5)
p064 = bd_finish(bd_board_slab(40,30,2.0,2.0), "t", "m1", (0.2,0.5,0.3), 0.1, 0.5)
p065 = bd_finish(bd_channel_u(16,40,12,2.0), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p066 = bd_finish(bd_channel_l(16,40,16,2.0), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p067 = bd_finish(bd_channel_t(18,40,16,2.0), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p068 = bd_finish(bd_channel_i(16,40,20,2.0), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p069 = bd_finish(bd_gusset(14,14,2.5), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p070 = bd_finish(bd_bracket_l(20,16,20,2.5), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p071 = bd_finish(bd_mount_tab(12,12,4.0,3.0), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p072 = bd_finish(bd_rect_frame(40,30,6,4.0,0.4), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p073 = bd_finish(bd_frame(-20,-15,20,15,4.0,1.5), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p074 = bd_finish(bd_molding(40,10,18), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p075 = bd_finish(bd_stair_run(20,32,20,5), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p076 = bd_finish(bd_spiral_stair(3.5,16,34,10,0.75), "t", "m1", (0.6,0.62,0.66), 0.7, 0.35)
p077 = bd_finish(bd_gable_roof(28,32,12), "t", "m1", (0.65,0.32,0.26), 0.0, 0.7)
p078 = bd_finish(bd_hip_roof(32,24,12,12), "t", "m1", (0.65,0.32,0.26), 0.0, 0.7)
p079 = bd_finish(bd_barrel_vault(26,30,14,2.5), "t", "m1", (0.78,0.76,0.72), 0.0, 0.65)
p080 = bd_finish(bd_column_turned(8,4.5,7.5,34), "t", "m1", (0.86,0.84,0.8), 0.0, 0.5)
p081 = bd_finish(bd_splay_leg(3.5,1.8,32,6,4), "t", "m1", (0.58,0.42,0.28), 0.0, 0.55)
p082 = bd_finish(bd_mullion_frame(30,4,36,2.5,2,2), "t", "m1", (0.82,0.8,0.76), 0.0, 0.5)
p083 = bd_finish(bd_recess_slot(12,2.0,4.0), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p084 = bd_finish(bd_arch_cut(20,30,8.0), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p085 = bd_finish(bd_gasket_rim(36,26,3.0,2.0,4.0), "t", "m1", (0.2,0.2,0.2), 0.0, 0.8)
p086 = bd_finish(bd_o_ring(12.0,1.5), "t", "m1", (0.2,0.2,0.2), 0.0, 0.8)
p087 = bd_finish(bd_counterbore(2.0,4.0,12.0,4.0), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p088 = bd_finish(bd_countersink(2.5,5.5,12,3.5), "t", "m1", (0.7,0.7,0.7), 0.8, 0.3)
p089 = bd_finish(bd_keyhole_slot(4.0,2.0,10.0,4.0), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p090 = bd_finish(bd_dovetail_slot(14,8,24,6), "t", "m1", (0.7,0.7,0.7), 0.8, 0.3)
p091 = bd_finish(bd_port_housing(12.0,4.0,5.0,0.7), "t", "m1", (0.3,0.3,0.3), 0.8, 0.3)
p092 = bd_finish(bd_boss(6.0,8.0,0.8), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p093 = bd_finish(bd_bush(8.0,4.0,6.0,0.5), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p094 = bd_spun(bd_bevel_cyl(10.0,16.0,1.0), "t", "m2", (0.7,0.7,0.72), 0.9, 0.25)
p095 = bd_spun(bd_collar(16.0,12.0,5.0,0.6), "t", "m2", (0.7,0.7,0.72), 0.9, 0.25)
p096 = bd_spun(bd_flange_ring(16.0,10.0,6.0,3.0,10.0), "t", "m2", (0.7,0.7,0.72), 0.9, 0.25)
p097 = bd_spun(bd_stepped_shaft(8.0,10.0,5.0,14.0), "t", "m2", (0.7,0.7,0.72), 0.9, 0.25)
p098 = bd_spun(bd_d_shaft(6.0,20.0,2.0), "t", "m2", (0.7,0.7,0.72), 0.9, 0.25)
p099 = bd_spun(bd_knurl_ring(14.0,10.0,6.0,24,0.4), "t", "m2", (0.4,0.4,0.42), 0.8, 0.35)
p100 = bd_spun(bd_dial(12.0,8.0,24,0.35,0.5), "t", "m2", (0.4,0.4,0.42), 0.8, 0.35)
p101 = bd_finish(bd_hinge_knuckle(16.0,3.0,1.2), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p102 = bd_finish(bd_clevis(14.0,16.0,20.0,8.0,3.0), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p103 = bd_finish(bd_hex_nut(12.0,6.0,3.5), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p104 = bd_finish(bd_hex_bolt(10,4.5,3.0,16), "t", "m1", (0.72,0.74,0.78), 0.9, 0.22)
p105 = bd_finish(bd_socket_bolt(6,5,3.2,16), "t", "m1", (0.35,0.37,0.4), 0.85, 0.3)
p106 = bd_finish(bd_wheel_tire(16,9.5,11), "t", "m1", (0.18,0.19,0.21), 0.0, 0.8)
p107 = bd_finish(bd_pulley(14,10,4,7), "t", "m1", (0.68,0.7,0.74), 0.85, 0.25)
p108 = bd_finish(bd_spring_coil(8,1.2,28,5), "t", "m1", (0.72,0.74,0.78), 0.9, 0.22)
p109 = bd_finish(bd_piston_strut(5.5,2.8,18,16), "t", "m1", (0.72,0.74,0.78), 0.9, 0.22)
p110 = bd_finish(bd_star_prism(14,6,5,5), "t", "m1", (0.88,0.72,0.28), 0.8, 0.25)
p111 = bd_finish(bd_fin_array(30.0,20.0,12.0,3.0,6,1.8), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p112 = bd_finish(bd_louver_panel(30.0,6.0,24.0,2.5,5,30), "t", "m1", (0.6,0.6,0.6), 0.6, 0.4)
p113 = bd_finish(bd_slot_grille(14.0,1.0,4.0,5,3.5), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p114 = bd_finish(bd_dot_grille(1.0,4.0,4,3,3.5,3.5), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p115 = bd_finish(bd_hex_grille(2.0,4.0,4,4,5.0), "t", "m1", (0.5,0.55,0.6), 0.6, 0.4)
p116 = bd_finish(bd_rib_strip(28.0,16.0,4.0,1.5,8,1.5), "t", "m1", (0.3,0.3,0.3), 0.0, 0.8)
p117 = bd_finish(bd_wire_run(20,20,5,0.6,45,30), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p118 = bd_finish(bd_span(0,0,20,15,2.0), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p119 = bd_finish(bd_elbow_90(12.0,3.0), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p120 = bd_finish(bd_arch_tube(30.0,14.0,2.5), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p121 = bd_finish(bd_u_handle(32.0,16.0,2.5), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p122 = bd_finish(bd_s_pipe(24,20,2.8), "t", "m1", (0.72,0.74,0.78), 0.85, 0.25)
p123 = bd_organic(bd_ergo_grip(7,5,28,0.14), "t", "m_org", (0.28,0.3,0.34))
p124 = bd_finish(bd_chain_link(26,12,2.2), "t", "m1", (0.72,0.74,0.78), 0.88, 0.25)
p125 = bd_finish(bd_ring_row(0,0,20,0,4,3.0,0.8), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p126 = bd_finish(bd_bolt_circle(1.5,4.0,10.0,6,0), "t", "m1", (0.6,0.6,0.6), 0.8, 0.3)
p127 = bd_finish(bd_radial_array(box(4,4,4),10,6), "t", "m1", (0.6,0.7,0.6), 0.5, 0.4)
p128 = bd_finish(bd_grid_xy(box(4,4,2),3,2,8,8), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p129 = bd_finish(bd_stack(box(8,8,2),0,0,0,3,4), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p130 = bd_finish(bd_pair(box(4,4,4),-10,10,0,0), "t", "m1", (0.6,0.6,0.6), 0.5, 0.4)
p131 = bd_lit(bd_boss(3.0,1.5,0.2), "t", "m_led", (0.95,0.85,0.5), 0.0, 0.2, (1.0,0.85,0.4))
p132 = bd_translucent(bd_wing_blade(28,11,0.8), "t", "m_tr", (0.72,0.88,0.98), 0.45, 0.12)
"#,
        );
        let test_sculta = dir.path().join("all_kit_helpers.sculta");
        let test_glb = dir.path().join("all_kit_helpers.glb");
        fs::write(&test_sculta, &script).unwrap();
        let eval_out = Command::new("sculta")
            .args([
                "eval",
                "--strict",
                "--scene",
                "--out",
                test_glb.to_str().unwrap(),
                test_sculta.to_str().unwrap(),
            ])
            .output()
            .expect("run sculta eval --strict on all 137 kit helpers");
        let stdout = String::from_utf8_lossy(&eval_out.stdout);
        let stderr = String::from_utf8_lossy(&eval_out.stderr);
        assert!(
            eval_out.status.success(),
            "sculta strict eval failed on kit helpers:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        );
        assert!(stdout.contains("parts=132"), "expected 132 evaluated parts:\n{stdout}");
        assert!(!stdout.contains("WT=no"), "non-watertight helper detected:\n{stdout}");
        assert!(
            !stdout.contains("WARN:"),
            "unexpected sculta warning in kit helpers:\n{stdout}"
        );
        assert!(
            !stdout.contains("NM=")
                || !stdout
                    .lines()
                    .any(|l| l.contains("NM=") && !l.contains("NM=0")),
            "non-manifold helper detected:\n{stdout}"
        );
    }
}

#[test]
fn check_command_surfaces_actionable_fixes_and_passes_clean_project() {
    let dir = TempDir::new("schema");
    let kit_path = dir.path().join("kit.sculta");
    assert!(Command::new(bluedraft_bin())
        .args(["kit", "--out", kit_path.to_str().unwrap()])
        .status()
        .unwrap()
        .success());

    let bp_path = dir.path().join("mini.bp.toml");
    let sculta_path = dir.path().join("mini.sculta");
    fs::write(
        &bp_path,
        r#"
[meta]
name = "Mini Enclosure"
category = "product"
units = "mm"

[envelope]
width = "W"
height = "H"
depth = "D"

[vars]
W = 40.0
H = 20.0
D = 24.0

[build]
root_sculta = "mini.sculta"
geometry_libraries = ["kit.sculta"]
dfm_process = "cnc"
emit_ecad = false

[[parts]]
id = "body"
label = "Body"
role = "shell_outer"
layer = "chassis"
shape = "rounded_box"
pos = [0.0, "H * 0.5", 0.0]
size = ["W", "H", "D"]
material_class = "anodized_metal"
mesh_patterns = ["body"]

[[constraints]]
kind = "grounded"
part = "body"
"#,
    )
    .unwrap();
    fs::write(
        &sculta_path,
        r##"
units("mm")
_W = 40.0 # @bluedraft W
_H = 20.0 # @bluedraft H
_D = 24.0 # @bluedraft D
body = bd_finish(bd_shell_box(_W, _D, _H, 2.0, 3.0, 0.8) | move(0, 0, _H * 0.5), "body", "body_mat", (0.54, 0.56, 0.58), 0.75, 0.35)
"##,
    )
    .unwrap();

    // Only assert full check run if `sculta` binary is installed in PATH
    if Command::new("sculta").arg("--version").output().is_ok() {
        let out = Command::new(bluedraft_bin())
            .args([
                "check",
                bp_path.to_str().unwrap(),
                "--skip-bake",
                "--no-diffs",
                "--no-render",
                "--strict",
                "--json",
            ])
            .output()
            .expect("run bluedraft check");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "check failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}");
        let v: serde_json::Value = serde_json::from_str(&stdout).expect("valid JSON");
        assert_eq!(v["schema"], "bluedraft.check.v1");
        assert_eq!(v["passed"], true);
        assert_eq!(v["geo"]["passed"], true);
        assert_eq!(v["geo"]["p0"], 0);
        assert!(dir.path().join("checks/check.json").exists());

        // Now introduce a deliberate blueprint drift defect and confirm `bluedraft check` surfaces
        // an actionable fix in `next_fixes` AND inline in `build_error` without reading verify_geo.json.
        let drifted = fs::read_to_string(&bp_path).unwrap().replace("W = 40.0", "W = 40.0").replace("size = [\"W\", \"H\", \"D\"]", "size = [55.0, \"H\", \"D\"]");
        fs::write(&bp_path, drifted).unwrap();
        let out_bad = Command::new(bluedraft_bin())
            .args([
                "check",
                bp_path.to_str().unwrap(),
                "--skip-bake",
                "--no-diffs",
                "--no-render",
                "--strict",
                "--json",
            ])
            .output()
            .expect("run bluedraft check on drifted blueprint");
        assert!(!out_bad.status.success(), "strict check must fail on blueprint_drift P1");
        let v_bad: serde_json::Value =
            serde_json::from_slice(&out_bad.stdout).expect("valid JSON even on failure");
        assert_eq!(v_bad["passed"], false);
        let fixes = v_bad["next_fixes"].as_array().expect("next_fixes array");
        assert!(
            fixes.iter().any(|f| f.as_str().unwrap_or("").contains("Sync [[parts]]")),
            "expected actionable Sync [[parts]] fix in next_fixes: {fixes:?}"
        );

        // Now verify `--sync-proxies` auto-fixes pure numeric literal proxy `size = [...]`
        // while leaving parametric expression strings untouched.
        let lit_drifted = fs::read_to_string(&bp_path)
            .unwrap()
            .replace("size = [55.0, \"H\", \"D\"]", "size = [55.0, 20.0, 20.0]");
        fs::write(&bp_path, lit_drifted).unwrap();
        let out_sync = Command::new(bluedraft_bin())
            .args([
                "check",
                bp_path.to_str().unwrap(),
                "--skip-bake",
                "--no-diffs",
                "--no-render",
                "--no-stage",
                "--sync-proxies",
                "--strict",
                "--json",
            ])
            .output()
            .expect("run bluedraft check --sync-proxies");
        let sync_stdout = String::from_utf8_lossy(&out_sync.stdout);
        assert!(
            out_sync.status.success(),
            "--sync-proxies should auto-sync literal drift and pass:\n{sync_stdout}\n{}",
            String::from_utf8_lossy(&out_sync.stderr)
        );
        let v_sync: serde_json::Value = serde_json::from_str(&sync_stdout).unwrap();
        assert_eq!(v_sync["passed"], true);
        let synced = v_sync["synced_proxies"].as_array().expect("synced_proxies");
        assert_eq!(synced.len(), 1, "expected 1 synced proxy: {synced:?}");
    }
}

#[test]
fn init_bootstraps_workspace_and_scaffolds_valid_starter_files() {
    let dir = TempDir::new("init");
    let proj = dir.path().join("demo-widget");
    let out = Command::new(bluedraft_bin())
        .args([
            "init",
            proj.to_str().unwrap(),
            "--name",
            "Demo Widget",
            "--taxonomy",
            "products/hardware",
            "--from-refs",
            "--no-stage",
            "--json",
        ])
        .output()
        .expect("run bluedraft init");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "init failed:\n{stdout}\n{stderr}");
    let v: serde_json::Value = serde_json::from_str(&stdout).expect("valid init JSON");
    assert_eq!(v["schema"], "bluedraft.init.v1");
    assert_eq!(v["name"], "Demo Widget");
    assert_eq!(v["taxonomy"], serde_json::json!(["products", "hardware"]));
    for rel in [
        "bluedraft.meta.json",
        "kit.sculta",
        "root.bp.toml",
        "bake_config.json",
        "review.json",
        "production.json",
    ] {
        assert!(proj.join(rel).is_file(), "missing scaffolded file {rel}");
    }
    // Starter blueprint must solve strictly with zero edits
    let solve_out = Command::new(bluedraft_bin())
        .args(["solve", proj.join("root.bp.toml").to_str().unwrap(), "--strict"])
        .output()
        .expect("solve starter blueprint");
    assert!(
        solve_out.status.success(),
        "scaffolded root.bp.toml failed solve:\n{}",
        String::from_utf8_lossy(&solve_out.stderr)
    );
}

#[test]
fn build_enriches_minimal_bake_config_for_joints_and_metallic() {
    if Command::new("sculta").arg("--version").output().is_err()
        || Command::new("bluedraft-baker").arg("--version").output().is_err()
    {
        return;
    }
    let dir = TempDir::new("bake-auto");
    let kit_path = dir.path().join("kit.sculta");
    assert!(Command::new(bluedraft_bin())
        .args(["kit", "--out", kit_path.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    let bp_path = dir.path().join("box.bp.toml");
    fs::write(
        &bp_path,
        r#"
[meta]
name = "Auto Defaults Test"
category = "product"
units = "mm"

[envelope]
width = "W"
height = "H"
depth = "D"

[vars]
W = 40.0
H = 24.0
D = 20.0

[build]
root_sculta = "root.sculta"
geometry_libraries = ["kit.sculta"]
bake_config = "bake_config.json"
dfm_process = "cnc"
emit_ecad = false

[[parts]]
id = "base"
label = "Base"
role = "shell_outer"
layer = "base"
shape = "rounded_box"
pos = [0.0, 8.0, 0.0]
size = [40.0, 16.0, 20.0]
material_class = "brushed_steel"
mesh_patterns = ["base"]

[[parts]]
id = "lid"
label = "Lid"
role = "shell_lid"
layer = "lid"
shape = "rounded_box"
pos = [0.0, 20.2, 0.0]
size = [40.0, 7.6, 20.0]
material_class = "anodized_metal"
mesh_patterns = ["lid"]

[[joints]]
id = "open_lid"
kind = "hinge"
part_ids = ["lid"]
pivot = [0.0, 16.4, -10.0]
axis = [-1.0, 0.0, 0.0]
range = [0.0, 90.0]
motion_profile = "ping_pong"
obstacles = ["base"]

[[constraints]]
kind = "grounded"
part = "base"
"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("root.sculta"),
        r#"units("mm")
base = bd_finish(bd_rbox(40.0, 20.0, 16.0, 2.5, 0.5) | move(0, 0, 8.0), "base", "steel", (0.70, 0.71, 0.73), 0.90, 0.28)
lid = bd_finish(bd_rbox(40.0, 20.0, 7.6, 2.5, 0.5) | move(0, 0, 20.2), "lid", "dark", (0.30, 0.31, 0.33), 0.65, 0.45)
"#,
    )
    .unwrap();
    // Minimal bake_config with NO group_mode, NO env_calibration, NO isolated_ao_layers!
    fs::write(dir.path().join("bake_config.json"), r#"{"resolution": 512}"#).unwrap();

    let out = Command::new(bluedraft_bin())
        .args([
            "check",
            bp_path.to_str().unwrap(),
            "--no-diffs",
            "--no-render",
            "--no-stage",
            "--strict",
            "--json",
        ])
        .output()
        .expect("run bluedraft check with minimal bake_config");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "minimal bake_config should auto-enrich group_mode + env_calibration + isolated_ao_layers and pass verify-tex + animate:\n{stdout}\n{stderr}"
    );
    let v: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(v["passed"], true);
    assert_eq!(v["tex"]["passed"], true);
    // Confirm animate injected >= 1 clip (which only works if group_mode="layers" preserved separate nodes!)
    let anim_stage = v["stages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["stage"] == "animate")
        .expect("animate stage present");
    assert!(
        !anim_stage["detail"].as_str().unwrap_or("").starts_with("0 clip"),
        "expected >=1 clip injected via auto group_mode=layers, got: {anim_stage}"
    );
}

#[test]
fn parametric_joint_ranges_sequence_collision_and_mesh_bom_sync() {
    if Command::new("sculta").arg("--version").output().is_err() {
        eprintln!("skipping: sculta not on PATH");
        return;
    }
    let dir = TempDir::new("seq_bom");
    let kit_path = dir.path().join("kit.sculta");
    assert!(Command::new(bluedraft_bin())
        .args(["kit", "--out", kit_path.to_str().unwrap()])
        .status()
        .unwrap()
        .success());

    let bp_path = dir.path().join("slider.bp.toml");
    let sculta_src = r#"units("mm")
base = bd_finish(bd_rbox(40.0, 20.0, 20.0, 2.0, 0.4) | move(0, 0, 10.0), "base", "dark", (0.25, 0.27, 0.30), 0.7, 0.4)
cap = bd_finish(bd_rbox(40.0, 20.0, 10.0, 2.0, 0.4) | move(0, 0, 25.5), "cap", "steel", (0.72, 0.73, 0.75), 0.9, 0.25)
pin = bd_finish(bd_rbox(8.0, 8.0, 8.0, 1.0, 0.2) | move(0, -16.0, 24.0), "pin", "blue", (0.15, 0.4, 0.8), 0.8, 0.3)
"#;
    fs::write(dir.path().join("root.sculta"), sculta_src).unwrap();

    let make_bp = |pin_axis: &str| {
        format!(
            r#"
[meta]
name = "Parametric Slider"
category = "product"
units = "mm"

[envelope]
width = 40.0
height = 30.5
depth = 20.0

[vars]
cap_travel = 14.0
pin_travel = 14.0

[build]
root_sculta = "root.sculta"
geometry_libraries = ["kit.sculta"]
dfm_process = "cnc"
emit_ecad = false

[[parts]]
id = "base"
label = "Base"
role = "shell_outer"
layer = "chassis"
shape = "box"
pos = [0.0, 10.0, 0.0]
size = [40.0, 20.0, 20.0]
material_class = "anodized_metal"
mesh_patterns = ["base"]

[[parts]]
id = "cap"
label = "Cap"
role = "shell_lid"
layer = "lid"
shape = "box"
pos = [0.0, 25.5, 0.0]
size = [40.0, 10.0, 20.0]
material_class = "brushed_steel"
mesh_patterns = ["cap"]

[[parts]]
id = "pin"
label = "Pin"
role = "removable"
layer = "pin"
shape = "box"
pos = [0.0, 24.0, 16.0]
size = [8.0, 8.0, 8.0]
material_class = "anodized_metal"
mesh_patterns = ["pin"]

[[joints]]
id = "slide_cap"
kind = "slide"
part_ids = ["cap"]
pivot = [0.0, 20.5, 0.0]
axis = [0.0, 1.0, 0.0]
range = [0.0, "cap_travel"]
obstacles = ["base"]

[[joints]]
id = "slide_pin"
kind = "slide"
part_ids = ["pin"]
pivot = [0.0, 24.0, 16.0]
axis = {pin_axis}
range = [0.0, "pin_travel"]
obstacles = ["base"]

[[sequences]]
id = "demo"
label = "Demo"
duration_s = 2.0

[[sequences.steps]]
joint = "slide_cap"
start_s = 0.0
duration_s = 0.8
from = 0.0
to = "cap_travel"

[[sequences.steps]]
joint = "slide_pin"
start_s = 0.8
duration_s = 0.8
from = 0.0
to = "pin_travel"

[[constraints]]
kind = "grounded"
part = "base"
"#
        )
    };

    // 1. Pin moves diagonally UP-BACK (-Z, +Y) directly into the raised cap -> sequence_collision P0!
    fs::write(&bp_path, make_bp("[0.0, 0.707, -0.707]")).unwrap();
    let fail_out = Command::new(bluedraft_bin())
        .args([
            "check",
            bp_path.to_str().unwrap(),
            "--skip-bake",
            "--no-diffs",
            "--no-render",
            "--no-stage",
            "--strict",
            "--json",
        ])
        .output()
        .expect("run colliding sequence check");
    let fail_json: serde_json::Value =
        serde_json::from_slice(&fail_out.stdout).expect("parse colliding check json");
    assert_eq!(fail_json["passed"], false);
    let defs = fail_json["geo"]["defects"].as_array().unwrap();
    assert!(
        defs.iter().any(|d| d["category"] == "sequence_collision"),
        "expected sequence_collision defect, got: {defs:?}"
    );

    // 2. Pin moves cleanly FORWARD (+Z) away from raised cap -> passes & syncs mesh BOM + SVG!
    fs::write(&bp_path, make_bp("[0.0, 0.0, 1.0]")).unwrap();
    let ok_out = Command::new(bluedraft_bin())
        .args([
            "check",
            bp_path.to_str().unwrap(),
            "--skip-bake",
            "--no-diffs",
            "--no-render",
            "--no-stage",
            "--strict",
            "--force",
            "--json",
        ])
        .output()
        .expect("run clean sequence check");
    let ok_stdout = String::from_utf8_lossy(&ok_out.stdout);
    assert!(ok_out.status.success(), "clean slider failed:\n{ok_stdout}");
    let ok_json: serde_json::Value = serde_json::from_str(&ok_stdout).unwrap();
    assert_eq!(ok_json["passed"], true);

    let svg = fs::read_to_string(dir.path().join("blueprint_2d.svg")).unwrap();
    assert!(svg.contains("(MESH)"), "SVG missing real mesh mass stamp");
    assert!(svg.contains("SLIDE +14"), "SVG missing linear slide arrow annotation");

    let mech: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dir.path().join("verify_mech.json")).unwrap())
            .unwrap();
    let bp: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dir.path().join("blueprint.json")).unwrap())
            .unwrap();
    let total_mech = mech["total_mass_g"].as_f64().unwrap();
    let total_bp = bp["mass_balance"]["total_mass_g"].as_f64().unwrap();
    assert!(
        (total_mech - total_bp).abs() < 0.05,
        "blueprint.json mass ({total_bp}) should match verify_mech ({total_mech})"
    );
}

#[test]
fn unified_preflight_reports_all_schema_bake_and_plan_errors_in_one_pass() {
    let dir = TempDir::new("unified-preflight");
    let bp = dir.path().join("bad.bp.toml");
    fs::write(
        &bp,
        r#"
[meta]
name = "Bad Spec"
units = "mm"

[envelope]
width = 40.0
height = 20.0
depth = 20.0

[[parts]]
id = "body"
role = "bogus_role"
layer = "chassis"
shape = "octahedron"
pos = [0, 10, 0]
size = [40, 20, 20]
material_class = "titanium_fake"

[[joints]]
id = "j1"
kind = "teleporter"
part_ids = ["body"]
pivot = [0, 0, 0]
axis = [1, 0, 0]
range = [0, 10]

[build]
root_sculta = "bad.sculta"
bogus_build_key = 123

[sim]
[[sim.vars]]
name = "level"
initial = 1.0

[[sim.rules]]
trigger = "on_joint_change"
source = "j1"
target_var = "level"
op = "set"

[[sim.displays]]
id = "d1"
target_part = "body"
size_mm = [20.0, 10.0]
[[sim.displays.widgets]]
kind = "value"
rect = [0.1, 0.1, 0.8, 0.8]
bind = "level"
"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("bake_config.json"),
        r##"{
  "materials": { "body": { "color": "#444444" } },
  "decals": [
    { "name": "logo", "image": "decals/logo.png", "center": [0, 0.01, 0.01], "width": 0.02 }
  ]
}"##,
    )
    .unwrap();
    fs::write(
        dir.path().join("production.json"),
        r#"{
  "poses": [{ "name": "open", "clip": "j1", "time": 1.0 }],
  "extra_bogus_key": true
}"#,
    )
    .unwrap();

    let out = Command::new(bluedraft_bin())
        .args(["build", bp.to_str().unwrap(), "--preflight", "--native-only", "--strict", "--json"])
        .output()
        .expect("run unified preflight");
    assert!(!out.status.success(), "preflight must reject invalid files");
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid preflight JSON");
    assert_eq!(v["passed"], false);
    let diags = v["diagnostics"].as_array().unwrap();
    let joined: String = diags
        .iter()
        .map(|d| format!("{}: {}", d["code"].as_str().unwrap_or(""), d["message"].as_str().unwrap_or("")))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("titanium_fake"), "missing bad material_class: {joined}");
    assert!(joined.contains("bogus_role"), "missing bad role: {joined}");
    assert!(joined.contains("octahedron"), "missing bad shape: {joined}");
    assert!(joined.contains("teleporter"), "missing bad joint kind: {joined}");
    assert!(joined.contains("bogus_build_key"), "missing bad [build] key: {joined}");
    assert!(joined.contains("rename 'name' to 'id'"), "missing sim.vars name->id hint: {joined}");
    assert!(joined.contains("on_joint_change"), "missing sim.rules trigger hint: {joined}");
    assert!(joined.contains("unknown widget kind 'value'"), "missing sim widget kind hint: {joined}");
    assert!(joined.contains("use \"part_styles\""), "missing bake_config materials->part_styles hint: {joined}");
    assert!(joined.contains("use \"map\""), "missing decal image->map hint: {joined}");
    assert!(joined.contains("use \"at\""), "missing decal center->at hint: {joined}");
    assert!(joined.contains("extra_bogus_key"), "missing production.json key error: {joined}");
}

#[test]
fn stationary_seated_ports_pass_verify_geo_while_floating_part_still_fails() {
    if !has_sculta() {
        return;
    }
    let dir = TempDir::new("stationary-ports");
    let kit_path = dir.path().join("kit.sculta");
    assert!(Command::new(bluedraft_bin())
        .args(["kit", "--out", kit_path.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    let bp = dir.path().join("ports.bp.toml");
    fs::write(
        &bp,
        r#"
[meta]
name = "Seated Ports"
units = "mm"

[envelope]
width = 60.0
height = 20.0
depth = 30.0

[[parts]]
id = "chassis"
role = "shell_outer"
layer = "chassis"
shape = "box"
pos = [0, 10, 0]
size = [60, 20, 30]
material_class = "anodized_metal"
mesh_patterns = ["chassis"]

[[parts]]
id = "port_left"
role = "port_hardware"
layer = "ports"
shape = "box"
pos = [-20, 10, -15]
size = [8, 6, 4]
material_class = "brushed_steel"
mesh_patterns = ["port_left"]

[[parts]]
id = "port_right"
role = "port_hardware"
layer = "ports"
shape = "box"
pos = [20, 10, -15]
size = [8, 6, 4]
material_class = "brushed_steel"
mesh_patterns = ["port_right"]

[build]
root_sculta = "ports.sculta"
geometry_libraries = ["kit.sculta"]
"#,
    )
    .unwrap();
    // Both ports share stationary layer="ports" and sit physically in the chassis on opposite sides
    fs::write(
        dir.path().join("ports.sculta"),
        r#"units("mm")
chassis = bd_finish(box(60, 30, 20) | move(0, 0, 10), "chassis", "chassis_mat", (0.55, 0.57, 0.60), 0.85, 0.35)
port_left = bd_finish(box(8, 4, 6) | move(-20, 15, 10), "port_left", "port_mat", (0.70, 0.72, 0.75), 0.90, 0.30)
port_right = bd_finish(box(8, 4, 6) | move(20, 15, 10), "port_right", "port_mat", (0.70, 0.72, 0.75), 0.90, 0.30)
"#,
    )
    .unwrap();

    let ok = Command::new(bluedraft_bin())
        .args(["build", bp.to_str().unwrap(), "--skip-bake", "--skip-dfm", "--strict", "--native-only", "--json"])
        .output()
        .expect("build seated ports");
    assert!(
        ok.status.success(),
        "seated stationary ports on shared layer must pass:\n{}\n{}",
        String::from_utf8_lossy(&ok.stdout),
        String::from_utf8_lossy(&ok.stderr)
    );

    // Move port_right out into thin air (detached by 25mm) -> MUST still fail floating_parts!
    fs::write(
        dir.path().join("ports.sculta"),
        r#"units("mm")
chassis = bd_finish(box(60, 30, 20) | move(0, 0, 10), "chassis", "chassis_mat", (0.55, 0.57, 0.60), 0.85, 0.35)
port_left = bd_finish(box(8, 4, 6) | move(-20, 15, 10), "port_left", "port_mat", (0.70, 0.72, 0.75), 0.90, 0.30)
port_right = bd_finish(box(8, 4, 6) | move(65, 15, 10), "port_right", "port_mat", (0.70, 0.72, 0.75), 0.90, 0.30)
"#,
    )
    .unwrap();
    let fail = Command::new(bluedraft_bin())
        .args(["build", bp.to_str().unwrap(), "--skip-bake", "--skip-dfm", "--strict", "--native-only", "--force", "--json"])
        .output()
        .expect("build detached port");
    assert!(!fail.status.success(), "detached floating port must still fail verify-geo");
    let vgeo = fs::read_to_string(dir.path().join("verify_geo.json")).unwrap();
    assert!(vgeo.contains("floating_parts"), "expected floating_parts defect in verify_geo.json: {vgeo}");

    // Move BOTH ports off the chassis so they touch ONLY each other in mid-air (25mm detached from chassis).
    // Neither has a static support path back to a grounded/internal anchor -> MUST fail floating_parts!
    fs::write(
        dir.path().join("ports.sculta"),
        r#"units("mm")
chassis = bd_finish(box(60, 30, 20) | move(0, 0, 10), "chassis", "chassis_mat", (0.55, 0.57, 0.60), 0.85, 0.35)
port_left = bd_finish(box(8, 4, 6) | move(60, 15, 25), "port_left", "port_mat", (0.70, 0.72, 0.75), 0.90, 0.30)
port_right = bd_finish(box(8, 4, 6) | move(66, 15, 25), "port_right", "port_mat", (0.70, 0.72, 0.75), 0.90, 0.30)
"#,
    )
    .unwrap();
    let fail_pair = Command::new(bluedraft_bin())
        .args(["build", bp.to_str().unwrap(), "--skip-bake", "--skip-dfm", "--strict", "--native-only", "--force", "--json"])
        .output()
        .expect("build touching airborne pair");
    assert!(
        !fail_pair.status.success(),
        "airborne pair touching only each other must fail verify-geo (no non-grounded anchor bypass)"
    );
    let vgeo_pair = fs::read_to_string(dir.path().join("verify_geo.json")).unwrap();
    assert!(
        vgeo_pair.contains("floating_parts"),
        "expected floating_parts defect for airborne pair in verify_geo.json: {vgeo_pair}"
    );

    // Lone singleton part on its OWN unique stationary layer floating 25mm above chassis -> MUST also fail!
    let bp_singleton = dir.path().join("singleton_float.bp.toml");
    fs::write(
        &bp_singleton,
        r#"
[meta]
name = "Singleton Float"
units = "mm"

[envelope]
width = 60.0
height = 40.0
depth = 30.0

[[parts]]
id = "chassis"
role = "shell_outer"
layer = "chassis"
shape = "box"
pos = [0, 10, 0]
size = [60, 20, 30]
material_class = "anodized_metal"
mesh_patterns = ["chassis"]

[[parts]]
id = "lone_floater"
role = "port_hardware"
layer = "lone_layer"
shape = "box"
pos = [0, 35, 0]
size = [8, 6, 4]
material_class = "brushed_steel"
mesh_patterns = ["lone_floater"]

[build]
root_sculta = "singleton_float.sculta"
geometry_libraries = ["kit.sculta"]
"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("singleton_float.sculta"),
        r#"units("mm")
chassis = bd_finish(box(60, 30, 20) | move(0, 0, 10), "chassis", "chassis_mat", (0.55, 0.57, 0.60), 0.85, 0.35)
lone_floater = bd_finish(box(8, 4, 6) | move(0, 0, 38), "lone_floater", "port_mat", (0.70, 0.72, 0.75), 0.90, 0.30)
"#,
    )
    .unwrap();
    let fail_single = Command::new(bluedraft_bin())
        .args(["build", bp_singleton.to_str().unwrap(), "--skip-bake", "--skip-dfm", "--strict", "--native-only", "--force", "--json"])
        .output()
        .expect("build floating singleton");
    assert!(
        !fail_single.status.success(),
        "airborne singleton on its own stationary layer must fail verify-geo"
    );
    let vgeo_single = fs::read_to_string(dir.path().join("verify_geo.json")).unwrap();
    assert!(
        vgeo_single.contains("floating_parts"),
        "expected floating_parts defect for floating singleton in verify_geo.json: {vgeo_single}"
    );

    // Connected entirely anchorless scene in grounded mode (plus a PBR metallic mismatch) ->
    // MUST fail floating_parts AND emit verify-tex defects in the SAME build turn!
    let bp_anchorless = dir.path().join("anchorless_grounded.bp.toml");
    fs::write(
        &bp_anchorless,
        r#"
[meta]
name = "Anchorless Grounded"
units = "mm"

[envelope]
width = 60.0
height = 50.0
depth = 30.0

[[parts]]
id = "body"
role = "shell_outer"
layer = "chassis"
shape = "box"
pos = [0, 10, 0]
size = [60, 20, 30]
material_class = "matte_polymer"
mesh_patterns = ["body"]

[[constraints]]
kind = "grounded"
part = "body"
tolerance = 0.5

[build]
root_sculta = "anchorless_grounded.sculta"
geometry_libraries = ["kit.sculta"]
"#,
    )
    .unwrap();
    fs::write(
        dir.path().join("anchorless_grounded.sculta"),
        r#"units("mm")
# Entire connected body floats 25mm above Y=0 AND sets metallic=0.85 on MattePolymer
body = bd_finish(box(60, 30, 20) | move(0, 0, 35), "body", "bad_mat", (0.55, 0.57, 0.60), 0.85, 0.35)
"#,
    )
    .unwrap();
    let fail_anchorless = Command::new(bluedraft_bin())
        .args(["build", bp_anchorless.to_str().unwrap(), "--skip-bake", "--skip-dfm", "--strict", "--native-only", "--force", "--json"])
        .output()
        .expect("build anchorless grounded scene");
    assert!(
        !fail_anchorless.status.success(),
        "anchorless floating scene in grounded mode must fail verify-geo"
    );
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&fail_anchorless.stdout),
        String::from_utf8_lossy(&fail_anchorless.stderr)
    );
    assert!(
        combined.contains("floating_parts"),
        "expected floating_parts in batched failure output:\n{combined}"
    );
    assert!(
        combined.contains("pbr_metallic_calibration"),
        "expected batched verify-tex pbr_metallic_calibration in the SAME build pass:\n{combined}"
    );
}

#[test]
fn init_from_sheet_splits_quad_detects_mirror_pair_and_writes_manifest() {
    let dir = TempDir::new("init-from-sheet");
    let sheet = dir.path().join("quad.png");
    let mut img = image::RgbImage::from_pixel(800, 800, image::Rgb([242, 244, 246]));
    let mut fill = |x0: u32, y0: u32, x1: u32, y1: u32, rgb: [u8; 3]| {
        for y in y0..=y1 {
            for x in x0..=x1 {
                img.put_pixel(x, y, image::Rgb(rgb));
            }
        }
    };
    // Hero cell (top-left): main dock + 2 X-mirrored clip-on mics
    fill(45, 90, 165, 300, [42, 48, 58]);
    fill(195, 150, 228, 270, [68, 74, 84]);
    fill(228, 150, 252, 192, [68, 74, 84]);
    fill(304, 150, 337, 270, [68, 74, 84]);
    fill(280, 150, 304, 192, [68, 74, 84]);
    // Front (top-right): 160x240, Side (bottom-left): 80x240, Back (bottom-right): 160x240
    fill(520, 80, 679, 319, [45, 50, 60]);
    fill(160, 480, 239, 719, [52, 58, 66]);
    fill(520, 480, 679, 719, [40, 45, 55]);
    img.save(&sheet).unwrap();

    let proj = dir.path().join("mic-kit");
    let out = Command::new(bluedraft_bin())
        .args([
            "init",
            proj.to_str().unwrap(),
            "--name",
            "Mic Kit",
            "--from-sheet",
            sheet.to_str().unwrap(),
            "--width",
            "64",
            "--extract-elements",
            "hero",
            "--no-stage",
            "--json",
        ])
        .output()
        .expect("run bluedraft init --from-sheet");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "init --from-sheet failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rep: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(rep["sheet"]["grid"], serde_json::json!([2, 2]));
    assert_eq!(rep["sheet"]["mirror_pairs"].as_array().unwrap().len(), 1);
    assert!(proj.join("refs/sheet_manifest.json").is_file());
    assert!(proj.join("refs/hero.jpg").is_file());
    assert!(proj.join("refs/front.jpg").is_file());
    assert!(proj.join("refs/side.jpg").is_file());
    assert!(proj.join("refs/back.jpg").is_file());
    assert!(proj.join("refs/elements/hero_elem2.jpg").is_file());
    let bp = fs::read_to_string(proj.join("root.bp.toml")).unwrap();
    assert!(bp.contains("W = 64"), "expected width 64 in root.bp.toml: {bp}");
    assert!(bp.contains("mirror_axis = \"x\""), "expected auto mirror stub in root.bp.toml: {bp}");
}
