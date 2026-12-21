//! `bluedraft-engine` — Pure-Rust blueprint constraint solver, visual edge diff,
//! and multi-stage CAD/texture/kinematics verification engine.

pub mod animate;
pub mod dfm;
pub mod diff;
pub mod digest;
pub mod ecad;
pub mod emit;
pub mod evidence;
pub mod expr;
pub mod fbx_intake;
pub mod forms;
mod gltf_input;
pub mod hierarchy;
pub mod ink;
pub mod layout;
pub mod lint;
pub mod look;
pub mod lookdev;
pub mod mates;
pub mod mesh;
pub mod plan;
pub mod reduce;
pub mod observe_frames;
pub mod organic;
pub mod performance;
pub mod precut;
pub mod release;
pub mod sample;
pub mod scene_sample;
pub mod schema;
pub mod sketch;
pub mod solve;
pub mod source_probe;
pub mod spatial;
pub mod standards;
pub mod step_analytic;
pub mod trace;
pub mod verify_cache;
pub mod verify_geo;
pub mod verify_mech;
pub mod verify_tex;

pub use hierarchy::{
    assemble_glbs, assemble_glbs_at_depth, set_part_detail_level, solve_blueprint_tree,
    solve_blueprint_tree_at_depth, solve_recursive, solve_recursive_at_depth,
    spawn_child_blueprint,
};
pub use plan::{
    analyze_missing_pieces, build_scope_tree, format_scope_tree_text, MissingPiecesPlan,
    ScopeTreeReport,
};
pub use schema::BlueprintSpec;
pub use solve::{QueryRequest, QueryResponse, SolvedBlueprint};
