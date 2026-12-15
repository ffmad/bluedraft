//! Terrain is a height field. A covered passage has two distinct walking
//! surfaces at one XZ location, so only the *outer* skin belongs to the
//! terrain. Keep a sub-grid seam at the entrance; a separate floor, side
//! returns and roof close that seam in the scene.
use crate::{
    noise::{mix, smooth},
    Field,
};
use serde::Deserialize;

#[derive(Deserialize, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
enum Grading {
    #[default]
    Existing,
    Level,
    Covered,
}

#[derive(Deserialize)]
struct Corridor {
    at: [f32; 3],
    yaw: f32,
    width: f32,
    height: f32,
    depth: f32,
    #[serde(default)]
    grading: Grading,
}

pub(crate) fn apply(f: &mut Field, stage: &serde_json::Value) -> Result<(), String> {
    let Some(data) = stage.get("corridors") else {
        return Ok(());
    };
    let entries = data.as_array().ok_or("Expected a corridor list")?;
    if entries.len() > 24 {
        return Err("At most 24 corridors are supported".into());
    }
    let pitch = f.pitch();
    for spec in entries {
        let c: Corridor =
            serde_json::from_value(spec.clone()).map_err(|e| format!("Invalid corridor. {e}"))?;
        if !(1.0..=120.).contains(&c.width)
            || !(1.0..=120.).contains(&c.height)
            || !(1.0..=500.).contains(&c.depth)
            || !c.yaw.is_finite()
            || c.at.iter().any(|n| !n.is_finite() || n.abs() > 10000.)
        {
            return Err("Corridor coordinates or dimensions out of range".into());
        }
        if c.grading == Grading::Existing {
            continue;
        }
        let covered = c.grading == Grading::Covered;
        if covered && pitch > 1.05f32.min(c.width * 0.25) {
            let count = (f.span / 1.05f32.min(c.width * 0.25)).ceil() as usize;
            return Err(format!(
                "The entrance needs a finer grid. Use at least {count} cells or level the gallery."
            ));
        }
        let [cx, cy, cz] = c.at;
        let (sn, cs) = c.yaw.to_radians().sin_cos();
        let w = c.width * 0.5;
        let feather = (c.height * 1.35).max(pitch * 2.);
        let apron = (w + 1.2).max(2.2);
        let seam = 0.85;
        let roof = cy + c.height + 0.88;
        let max_u = w + 1.8 + feather;
        let reach = feather + apron + 2.;
        for row in 0..f.n {
            let dz = row as f32 * pitch - f.span * 0.5 - cz;
            for col in 0..f.n {
                let dx = col as f32 * pitch - f.span * 0.5 - cx;
                let v = dx * sn + dz * cs;
                let u = (dx * cs - dz * sn).abs();
                if u > max_u || v > reach || v < -c.depth - reach {
                    continue;
                }
                let i = row * f.n + col;
                let dist = (u - w - 1.2).max((-c.depth - 1. - v).max(v - apron));
                let falloff = 1. - smooth(0., feather, dist);
                if !covered {
                    f.y[i] = mix(f.y[i], cy, falloff);
                    f.block[i] = f.block[i].max(falloff);
                    continue;
                }
                let entry = v - seam;
                // A diagonal grid edge can span sqrt(2) pitches. Every edge
                // crossing the seam must have at least one endpoint masked.
                if entry.abs() <= pitch * std::f32::consts::FRAC_1_SQRT_2 + 1e-4
                    && u <= w + 0.8 * pitch
                {
                    f.mask[i] = 1.;
                }
                if entry > 0. {
                    let toe = 1. - smooth(0., feather, dist.max(entry - 1.6));
                    f.y[i] = mix(f.y[i], cy, toe);
                } else {
                    let foot = 1. - smooth(0., feather, dist);
                    let thickness = 1. - smooth(0., 3.2, dist.max(-entry - 2.));
                    let target = (roof + thickness * 0.79).max(f.y[i]);
                    let target = mix(target, roof + 0.79, thickness * 0.92);
                    f.y[i] = mix(f.y[i], target, foot);
                }
                f.block[i] = f.block[i]
                    .max((1. - smooth(0., feather, dist)) * (1. - smooth(3., 8., entry.abs())));
            }
        }
    }
    Ok(())
}
