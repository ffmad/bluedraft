//! Batch capture analysis. No model clients, UI, CAD or network runtime.
pub mod analyze;
pub mod intake;
pub mod interpret;
pub mod marks;
pub mod photo;
pub mod propose;
pub mod reference;
pub mod rolling;
pub mod series;
pub mod video;

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

pub const VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observations {
    pub schema: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis_version: Option<u32>,
    pub subject: String,
    pub source: Source,
    pub width_mm: Option<f64>,
    pub frames: Vec<analyze::Frame>,
    pub keyframes: Vec<usize>,
    pub depth: Option<analyze::DepthReport>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Image,
    Video,
    Bundle,
}

pub fn validate_id(id: &str) -> Result<()> {
    ensure!(
        !id.is_empty()
            && id.len() <= 128
            && id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"_-.".contains(&c)),
        "expected a short entity identifier"
    );
    Ok(())
}
