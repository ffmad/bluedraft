//! Project observed colour once, synthesize only on the unsupported chart, and
//! estimate bounded dielectric roughness. One exposure cannot measure metalness.
use super::*;
use image::imageops;

mod profile;
pub(super) use profile::attach as attach_profile;
mod reflectance;
mod rim;
pub(super) use reflectance::finish;
pub(super) use rim::bake as bake_rim;
