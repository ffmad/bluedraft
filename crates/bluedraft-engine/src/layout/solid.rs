use super::{Finish, Placement};
use anyhow::{bail, ensure, Result};
use std::fmt::Write;

/// Sagitta of a circular arc, s = r (1 - cos(theta / 2)).
pub(super) fn subdivisions(radius: f64, sweep: f64, error: f64, limit: usize) -> usize {
    if radius <= 0. {
        return 1;
    }
    let half = (1. - error / radius).clamp(-1., 1.).acos();
    ((0.5 * sweep / half).ceil() as usize).clamp(1, limit)
}
/// Shape dimensions are always in blueprint order. Build on local Z, then
/// orient once. A symmetric cross-section keeps both axis signs equivalent.
pub(super) fn primitive(
    shape: &str,
    dims: &[f64],
    radius: Option<f64>,
    segments: usize,
    chord: Option<f64>,
) -> Result<([f64; 3], String)> {
    ensure!(
        dims.iter().all(|&v| v > 0. && v <= 1e8),
        "expected positive finite dimensions up to 1e8"
    );
    let (s, mut source, rot, limit, rounded) = match (shape, dims) {
        ("box" | "plate" | "panel", &[w, h, d]) => {
            let (b, t, rot) = if shape == "panel" {
                (h, d, " | rot(90,0,0)")
            } else {
                (d, h, "")
            };
            let limit = if shape == "box" {
                w.min(b).min(t)
            } else {
                w.min(b)
            };
            (
                [w, h, d],
                format!("box({w},{b},{t})"),
                rot,
                limit / 2.,
                shape != "box",
            )
        }
        ("cx" | "cy" | "cz", &[r, len]) | ("rx" | "ry" | "rz", &[r, _, len]) => {
            let (s, rot) = match shape.as_bytes()[1] {
                b'x' => ([len, 2. * r, 2. * r], " | rot(0,90,0)"),
                b'y' => ([2. * r, len, 2. * r], ""),
                _ => ([2. * r, 2. * r, len], " | rot(90,0,0)"),
            };
            let mut limit = (len / 2.).min(r);
            let body = if dims.len() == 3 {
                let bore = dims[1];
                ensure!(bore < r, "inner radius must be smaller than outer radius");
                limit = limit.min((r - bore) / 2.);
                format!("pipe({r},{bore},{len},segs={segments})")
            } else {
                format!("cyl({r},{len},segs={segments})")
            };
            (s, body, rot, limit, false)
        }
        _ => bail!(
            "expected box/plate/panel w,h,d, cx/cy/cz radius,length or rx/ry/rz radius,bore,length"
        ),
    };
    let r = radius.unwrap_or(limit * if rounded { 0.24 } else { 0.13 });
    ensure!(
        r >= 0. && r < limit,
        "fillet {r} must be nonnegative and below {limit}"
    );
    let bevel = |r: f64, default: usize| {
        chord.map_or(default, |error| {
            subdivisions(r, std::f64::consts::FRAC_PI_2, error, 16)
        })
    };
    if r > 0. {
        if rounded {
            let lip = (s[if shape == "panel" { 2 } else { 1 }] * 0.15).min(r * 0.3);
            write!(
                source,
                " | bevel(vertical,{r},segs={}) | bevel(sharp,{lip},segs={})",
                bevel(r, 6),
                bevel(lip, 2)
            )?;
        } else {
            write!(source, " | bevel(all,{r},segs={})", bevel(r, 2))?;
        }
    }
    source.push_str(rot);
    Ok((s, source))
}

impl Placement {
    pub(super) fn emit(&self, finish: &Finish, out: &mut String) {
        let mut first = self.center;
        if let Some(cuts) = self.relief {
            for (v, [lo, hi]) in first.iter_mut().zip(cuts) {
                *v += (lo - hi) / 2.;
            }
        }
        for &(axis, count, step) in &self.steps {
            first[axis] -= step * (count - 1) as f64 / 2.;
        }
        let [x, y, z] = first;
        write!(
            out,
            "{} = {} | move({x},{},{y})",
            self.id, self.primitive, -z
        )
        .unwrap();
        for &(axis, count, step) in &self.steps {
            let mut d = [0.; 3];
            d[axis] = step;
            write!(out, " | array({count},step=({},{},{}))", d[0], -d[2], d[1]).unwrap();
        }
        let [r, g, b] = finish.rgb;
        // Adjacent facets on the eight-sided bars meet at 45 degrees.
        // A cut at exactly that angle fragments long strips into tiny UV charts.
        let uv = if self.primitive.starts_with("extrude2d(") {
            "smooth(36) | unwrap(angle=25,margin=0.006)"
        } else if self.fine_bars {
            "smooth(48) | unwrap(angle=52,margin=0.006)"
        } else {
            "smooth(36) | unwrap(angle=45,margin=0.01)"
        };
        writeln!(
            out,
            " | {uv} | mat(\"{}\",color=({r},{g},{b}),metallic={},roughness={}) | group(\"{}\")",
            self.finish, finish.metal, finish.rough, self.layer
        )
        .unwrap();
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Flat {
    kind: &'static str,
    normal: Option<usize>,
    fillet: f64,
}
impl Flat {
    pub(super) fn new(shape: &str, [w, h, d]: [f64; 3], radius: Option<f64>) -> Option<Self> {
        let (kind, normal, default) = match shape {
            "plate" => ("plate", Some(1), w.min(d) * 0.12),
            "panel" => ("panel", Some(2), w.min(h) * 0.12),
            "box" => ("box", None, w.min(h).min(d) * 0.065),
            _ => return None,
        };
        Some(Self {
            kind,
            normal,
            fillet: radius.unwrap_or(default),
        })
    }
}

// Take a small machining allowance exclusively from buried ends. The nominal
// face remains the assembly datum for mounts, constraints, ground and pivots.
// Never move a visible cover or guess about partial covers or moving layers.
pub(super) fn relieve_caps(
    solids: &mut [Placement],
    units: super::Units,
    chord: Option<f64>,
) -> Result<()> {
    let eps = match units {
        super::Units::M => 0.0005,
        _ => 0.02 / units.to_mm(),
    };
    for index in 0..solids.len() {
        let core = &solids[index];
        let Some(flat) = core.flat else { continue };
        let mut cuts = [[0.0_f64; 2]; 3];
        for cover in solids.iter().filter(|c| c.layer == core.layer) {
            let Some(other) = cover.flat else { continue };
            if flat.kind != other.kind {
                continue;
            }
            for (i, ends) in cuts.iter_mut().enumerate() {
                if flat.normal.is_some_and(|n| n != i)
                    || cover.unit[i] >= core.unit[i]
                    || cover.unit[i] < 12. * eps
                {
                    continue;
                }
                // Require full coverage even when the outer corner is rounder.
                let margin = (other.fillet - flat.fillet).max(0.) + eps;
                if (0..3).any(|a| {
                    a != i
                        && (cover.unit[a] - core.unit[a]) * 0.5
                            - (cover.center[a] - core.center[a]).abs()
                            < margin
                }) {
                    continue;
                }
                for (cut, sign) in ends.iter_mut().zip([-1., 1.]) {
                    let delta = sign * (core.center[i] - cover.center[i])
                        + (core.unit[i] - cover.unit[i]) * 0.5;
                    if delta.abs() <= eps {
                        *cut = (*cut).max(3. * eps + delta);
                    }
                }
            }
        }
        if cuts.iter().flatten().all(|c| *c == 0.) {
            continue;
        }
        let mut dims = core.unit;
        for (v, [lo, hi]) in dims.iter_mut().zip(cuts) {
            *v -= lo + hi;
        }
        if flat.kind == "box" && dims.iter().any(|v| *v <= 2. * flat.fillet) {
            continue;
        }
        let (_, shape) = primitive(flat.kind, &dims, Some(flat.fillet), 40, chord)?;
        solids[index].primitive = shape;
        solids[index].relief = Some(cuts);
    }
    Ok(())
}

#[cfg(test)]
mod chord_tests {
    use super::*;
    #[test]
    fn chord_error_is_scale_sensitive_bounded_and_opt_in() {
        let tau = std::f64::consts::TAU;
        let small = subdivisions(0.2, tau, 0.002, 128);
        let large = subdivisions(1., tau, 0.002, 128);
        assert!(large > small);
        assert!(1. - (tau / (2. * large as f64)).cos() <= 0.002);
        assert_eq!(subdivisions(1., tau, 1e-30, 128), 128);
        let (_, original) = primitive("cz", &[4., 5.], Some(0.2), 28, None).unwrap();
        let (_, lod) = primitive("cz", &[4., 5.], Some(0.2), 28, Some(0.1)).unwrap();
        assert!(original.contains("segs=28") && original.contains("segs=2)"));
        assert!(lod.contains("segs=28") && lod.contains("segs=1)"));
    }
}
