//! Stable library entry point shared by the CLI, MCP and existing clients.
//! Consumers that only need the solver can depend on bluedraft-engine.
pub use bluedraft_engine::*;
pub use bluedraft_pipeline::{build, fit_vars, publish, reference_controls};
pub use bluedraft_project as project;
pub use bluedraft_toolchain as toolchain;
