//! Metre-scale Y-up landscape builder. The browser and the native CLI share
//! this kernel. A scene contains data, never executable geometry hooks.
mod cover;
#[cfg(not(target_arch = "wasm32"))]
pub mod export;
mod field;
mod noise;
mod path;
mod schema;
mod wire;
pub use field::{build, Field, Surface};
pub use path::{station, Station};
pub use schema::*;
pub use wire::{compile, encode};

#[cfg(test)]
mod tests;
