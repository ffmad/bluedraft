//! Native layout for a stepped rigid body on co-moving circular supports.
//! Lengths are in contact radii. Cross-section, edge treatments, relief and
//! symmetry are design inferences; no catalogue mesh or metric size is used.
use super::draft::Draft;
use anyhow::{ensure, Result};
use bluedraft_spatial::rolling::Assembly;
use serde_json::json;
use std::fmt::Write;

struct Builder {
    draft: Draft,
    center: f64,
    layer: String,
    source: &'static str,
}
impl Builder {
    fn layer(&mut self, name: String) {
        writeln!(self.draft.solids, ":{name}").unwrap();
        self.layer = name;
    }
    fn add(
        &mut self,
        material: &str,
        kind: &str,
        dims: &[f64],
        [x, y, z]: [f64; 3],
        edge: f64,
        args: &str,
    ) {
        let args = if args.is_empty() {
            String::new()
        } else {
            format!(" {args}")
        };
        let key = format!("s{}", self.draft.links.len());
        let size = dims
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let binding = match (self.source, i) {
                    ("spine", 2) => "*depth_factor",
                    ("cap", 1) => "*cap_factor",
                    _ => "",
                };
                format!("u*{d:.7}{binding}")
            })
            .collect::<Vec<_>>()
            .join(",");
        let x = x - self.center;
        writeln!(self.draft.solids,"{key} {material} {kind} {size} x=u*({x:.7}) y=u*{y:.7} z=u*({z:.7}) r=u*{edge:.7}{args}").unwrap();
        self.draft.links.push(json!({"solid":key,"layer":self.layer,"region":self.source,"finish_and_relief":"inferred"}));
    }
    fn block(&mut self, material: &str, dims: [f64; 3], at: [f64; 3], edge: f64) {
        let r = dims.iter().fold(edge, |v, &d| v.min(0.42 * d));
        self.add(material, "box", &dims, at, r, "");
    }
    fn carriage(&mut self, a: &Assembly, u_scale: f64) {
        let (l, w) = (a.span, a.depth);
        self.layer("fixed".into());
        self.source = "spine";
        self.block(
            "shade",
            [l - 0.26, 0.85, w * 0.41],
            [l / 2., 1.73, 0.],
            0.08,
        );
        self.source = "sill";
        self.block("rim", [l - 0.1, 0.19, w * 0.99], [l / 2., 2.15, 0.], 0.048);
        // Seat each carriage axle housing onto its spinning axle (`y = 1.0 + 0.164`) via a
        // physical bearing saddle with ~0.6 mm radial running clearance (> 0.06 mm collide_eps,
        // <= 2.0 mm support_tol) so the carriage is statically supported without rubbing.
        let gap_u = (0.0006 / u_scale).clamp(0.002, 0.02);
        let saddle_bot = 1.164 + gap_u;
        let saddle_top = 1.32;
        for &x in &a.stations {
            self.block("shade", [0.69, 0.44, w * 0.46], [x, 1.45, 0.], 0.09);
            self.block(
                "shade",
                [0.34, saddle_top - saddle_bot, w * 0.36],
                [x, 0.5 * (saddle_top + saddle_bot), 0.],
                0.02,
            );
        }
        for run in a.stations.windows(2) {
            let d = run[1] - run[0] - 2.36;
            if d < 0.64 {
                continue;
            }
            let x = (run[1] + run[0]) / 2.;
            for side in [-1., 1.] {
                self.block(
                    "coat",
                    [d, 0.94, w * 0.28],
                    [x, 1.55, w * 0.34 * side],
                    0.14,
                );
                self.block(
                    "shade",
                    [d * 0.89, 0.54, w * 0.033],
                    [x, 1.58, w * 0.47 * side],
                    0.05,
                );
                for offset in [-0.33, 0.33] {
                    self.block(
                        "rim",
                        [0.083, 0.83, w * 0.075],
                        [x + d * offset, 1.56, w * 0.46 * side],
                        0.018,
                    );
                }
                self.block(
                    "trim",
                    [d, 0.089, w * 0.13],
                    [x, 1.19, w * 0.46 * side],
                    0.029,
                );
            }
        }
    }
    fn regions(&mut self, a: &Assembly) {
        let [lo, hi, last] = a.levels;
        let [p, q] = a.breaks;
        let (l, w) = (a.span, a.depth);
        let (mid, d) = (0.5 * (p + q), q - p);
        let base = 2.19;
        self.source = "leading_region";
        let offset = a.separation.min(w * 0.80) * 0.5;
        let h = lo - base;
        let face = 2. * offset + 0.12 * w;
        self.block(
            "coat",
            [p, h, face],
            [0.5 * p + 0.05, base + h * 0.5, 0.],
            0.18,
        );
        self.block(
            "rim",
            [p + 0.04, 0.095, face * 0.92],
            [0.5 * p + 0.04, lo - 0.02, 0.],
            0.035,
        );
        self.block(
            "shade",
            [0.11, h * 0.75, offset * 1.39],
            [0.065, lo - 0.52 * h, 0.],
            0.045,
        );
        let count = (offset * 9.).round().clamp(4., 18.) as usize;
        for i in 0..count {
            self.block(
                "rim",
                [0.06, h * 0.68, offset * 0.045],
                [
                    0.026,
                    lo - 0.52 * h,
                    offset * 1.25 * ((i as f64 + 0.5) / count as f64 - 0.5),
                ],
                0.01,
            );
        }
        self.block("shade", [0.36, 0.36, w * 0.97], [0.18, 1.91, 0.], 0.055);
        self.block("trim", [0.16, 0.105, w * 0.94], [0.086, 1.86, 0.], 0.025);
        self.source = "paired_highlights";
        let r = (0.17 * h).min(w * 0.062);
        for s in [-1., 1.] {
            let z = s * offset;
            let y = lo - 0.35 * a.band.min(1.35 * h);
            self.add("shade", "cx", &[r, 0.24], [0.151, y, z], 0.02, "segs=24");
            self.add(
                "trim",
                "cx",
                &[r * 0.84, 0.10],
                [0.064, y, z],
                0.013,
                "segs=24",
            );
            self.add(
                "light",
                "cx",
                &[r * 0.67, 0.076],
                [0.04, y, z],
                0.016,
                "segs=24",
            );
            let leading_length = p * 0.76;
            self.add(
                "shade",
                "panel",
                &[leading_length, h * 0.39, 0.047],
                [p * 0.53, base + h * 0.56, s * face * 0.5],
                0.061,
                "",
            );
            for j in 0..4 {
                self.block(
                    "rim",
                    [leading_length * 0.93, h * 0.044, 0.048],
                    [
                        p * 0.53,
                        base + h * (0.426 + 0.086 * j as f64),
                        s * (face * 0.5 + 0.023),
                    ],
                    0.012,
                );
            }
            self.block(
                "coat",
                [p + 0.12, 0.18, w * 0.21],
                [0.5 * p + 0.13, base + 0.25, s * w * 0.39],
                0.06,
            );
        }
        self.source = "upper_field";
        let top = hi - 0.26 * a.band;
        let low = top - a.band;
        let cy = (top + low) * 0.5;
        // Layered reveal, infill, exposed stiles. Infer thickness from the
        // narrowest observed span, not a known material or physical size.
        let t = (d * 0.066).min(w * 0.058).min(a.band * 0.18);
        self.block(
            "coat",
            [d, low - base + 0.03, w * 0.94],
            [mid, (low + base) * 0.5, 0.],
            t * 0.59,
        );
        self.block(
            "shade",
            [d * 0.96, a.band + 0.12, w * 0.91],
            [mid, cy, 0.],
            t * 0.53,
        );
        self.block(
            "field",
            [d - 0.07 * t, a.band * 0.875, w * 0.927],
            [mid, cy, 0.],
            t * 0.37,
        );
        for s in [-1., 1.] {
            for edge in [-1., 1.] {
                self.block(
                    "coat",
                    [t, a.band + 0.19, t],
                    [mid + edge * 0.5 * (d - t), cy, s * (0.47 * w - 0.5 * t)],
                    t * 0.21,
                );
            }
            self.block(
                "rim",
                [t * 0.54, a.band + 0.09, t * 0.41],
                [mid + d * 0.09, cy, s * w * 0.46],
                t * 0.11,
            );
            let h = low - base;
            self.add(
                "rim",
                "panel",
                &[d * 0.78, h * 0.85, 0.064],
                [mid, base + 0.5 * h, s * 0.47 * w],
                0.095,
                "",
            );
            self.add(
                "coat",
                "panel",
                &[d * 0.737, h * 0.79, 0.061],
                [mid, base + 0.5 * h, s * (0.47 * w + 0.02)],
                0.079,
                "",
            );
            self.block(
                "shade",
                [0.19 * d, 0.071, 0.077],
                [mid + d * 0.22, low - h * 0.24, s * (0.47 * w + 0.063)],
                0.023,
            );
            for f in [0.25, 0.75] {
                self.block(
                    "trim",
                    [t * 0.51, h * 0.105, 0.084],
                    [mid - d * 0.374, base + h * f, s * (0.47 * w + 0.054)],
                    0.012,
                );
            }
            self.block(
                "rim",
                [d * 0.93, 0.12, 0.14],
                [mid, base + 0.097, s * 0.468 * w],
                0.029,
            );
        }
        self.block(
            "coat",
            [t * 0.54, a.band + 0.14, t * 0.58],
            [p + 0.025, cy, 0.],
            0.018,
        );
        self.block("rim", [d, 0.135, w * 0.95], [mid, top, 0.], 0.047);
        self.source = "cap";
        self.block(
            "coat",
            [d + 0.12, hi - top, w * 0.974],
            [mid, 0.5 * (top + hi), 0.],
            0.14,
        );
        self.source = "ridge";
        let length = l - q;
        let rise = last - base;
        let center = 0.5 * (l + q);
        let bottom = base + rise * 0.32;
        let height = last - bottom;
        self.block(
            "coat",
            [length, rise * 0.35, w * 0.94],
            [center, base + rise * 0.175, 0.],
            0.077,
        );
        self.block(
            "cover",
            [length - 0.15, height, w * 0.976],
            [center, (last + bottom) * 0.5, 0.],
            height * 0.22,
        );
        let count = (length / a.band).round().clamp(2., 12.) as usize;
        for i in 0..count {
            let x = q + length * (i as f64 + 0.5) / count as f64;
            for s in [-1., 1.] {
                self.block(
                    "shade",
                    [length / count as f64 * 0.91, rise * 0.205, 0.045],
                    [x, base + 0.18 * rise, s * w * 0.47],
                    0.014,
                );
                self.block(
                    "rim",
                    [length / count as f64 * 0.86, rise * 0.158, 0.039],
                    [x, base + 0.18 * rise, s * (w * 0.47 + 0.018)],
                    0.013,
                );
            }
        }
        for i in 0..=count {
            let x = q + length * (0.09 + 0.82 * i as f64 / count as f64);
            // Rounded cross braces around the measured ridge.
            self.add(
                "strap",
                "panel",
                &[w * 0.987, height * 1.1, 0.095],
                [x, (last + bottom) * 0.5 - height * 0.033, 0.],
                height * 0.215,
                "yaw=90",
            );
        }
        self.block(
            "rim",
            [0.097, rise * 0.225, w * 0.83],
            [l - 0.02, base + rise * 0.179, 0.],
            0.022,
        );
        for s in [-1., 1.] {
            self.block(
                "shade",
                [0.08, rise * 0.232, 0.096],
                [l + 0.033, base + rise * 0.174, s * w * 0.333],
                0.018,
            );
            self.block(
                "trim",
                [0.101, rise * 0.06, 0.134],
                [l + 0.055, base + rise * 0.129, s * w * 0.333],
                0.015,
            );
        }
        self.source = "terminal_patch";
        self.block(
            "shade",
            [0.23, 0.37, w * 0.972],
            [l - 0.081, 2.19, 0.],
            0.051,
        );
        for s in [-1., 1.] {
            self.block(
                "signal",
                [0.15, 0.22, w * 0.154],
                [l - 0.015, 2.17, w * 0.37 * s],
                0.038,
            );
        }
    }

    fn supports(&mut self, a: &Assembly, scale: f64) {
        let w = a.depth;
        let t = (w * 0.19).min(0.94);
        let n = a.stations.len();
        let divisions = if n <= 4 { 20 } else { (88 / n).max(8) };
        let mut steps = String::new();
        for (i, &x) in a.stations.iter().enumerate() {
            self.layer(format!("rotor{i}"));
            self.source = "contact";
            self.add("shade", "cz", &[0.164, w - t], [x, 1., 0.], 0.03, "segs=16");
            for s in [-1., 1.] {
                let z = 0.5 * (w - t) * s;
                let at = |f: f64| [x, 1., z + t * f * s];
                self.add("tread", "rz", &[0.966, 0.516, t], at(0.), 0.11, "segs=32");
                self.add("rim", "cz", &[0.54, t * 0.955], at(0.), 0.032, "segs=28");
                self.add(
                    "trim",
                    "rz",
                    &[0.562, 0.463, t * 0.14],
                    at(0.45),
                    0.015,
                    "segs=28",
                );
                self.add(
                    "shade",
                    "cz",
                    &[0.445, t * 0.165],
                    at(0.41),
                    0.035,
                    "segs=28",
                );
                self.add(
                    "rim",
                    "cz",
                    &[0.265, t * 0.235],
                    at(0.484),
                    0.043,
                    "segs=24",
                );
                self.add(
                    "trim",
                    "cz",
                    &[0.165, t * 0.143],
                    at(0.574),
                    0.031,
                    "segs=16",
                );
                self.source = "inferred_relief";
                if n <= 4 {
                    for j in 0..8 {
                        let (dy, dx) = (std::f64::consts::TAU * j as f64 / 8.).sin_cos();
                        self.add(
                            "trim",
                            "cz",
                            &[0.047, 0.064],
                            [x + 0.351 * dx, 1. + 0.351 * dy, z + s * t * 0.516],
                            0.,
                            "segs=6",
                        );
                    }
                }
                for j in 0..divisions {
                    let deg = 360. * j as f64 / divisions as f64;
                    let (dx, dy) = deg.to_radians().sin_cos();
                    self.add(
                        "rib",
                        "box",
                        &[0.157, 0.081, t * 0.81],
                        [x + 0.956 * dx, 1. + 0.956 * dy, z],
                        0.,
                        &format!("turn={deg:.6}"),
                    );
                }
                self.source = "contact";
            }
            if a.animate {
                let px = (x - self.center) * scale;
                writeln!(self.draft.tracks,"\n[[joints]]\nid=\"turn{i}\"\nkind=\"spin\"\npart_ids=[\"rotor{i}\"]\npivot=[{px:.9},{scale:.9},0]\naxis=[0,0,1]\nmin_clearance=0.00001\nrange=[0,360]\nduration_s=2.0").unwrap();
                for k in 0..4 {
                    writeln!(steps,"[[sequences.steps]]\njoint=\"turn{i}\"\nstart_s={:.1}\nduration_s=0.5\nfrom={}\nto={}\neasing=\"linear\"",k as f64*0.5,k*90,(k+1)*90).unwrap();
                }
            }
        }
        if a.animate {
            writeln!(self.draft.tracks,"\n[[sequences]]\nid=\"roll\"\nlabel=\"Inferred rotation\"\ncamera=\"front\"\nduration_s=2.0\nloop=true\n{steps}").unwrap();
        }
    }
}
pub(super) fn draft(a: &Assembly, width: Option<f64>) -> Result<Draft> {
    a.validate()?;
    let scale = width.unwrap_or(1000.) * 0.001;
    ensure!(
        a.levels[1] - a.band * 1.26 > 2.55
            && a.levels[2] > 2.6
            && a.levels[0] > 2.6
            && a.separation > 0.45,
        "insufficient evidence for layered panels"
    );
    let mut b = Builder {
        draft: Draft::default(),
        center: a.span / 2.,
        layer: String::new(),
        source: "",
    };
    writeln!(b.draft.vars,"# u = one contact radius. Relief and demonstrative rotation are inferred.\nspan={scale:.9}\nu=\"span/{:.9}\"\ndepth_factor=1.0\ncap_factor=1.0",a.span)?;
    let shade = |c: [u8; 3], gain: f64, base: f64| {
        let low = *c.iter().min().unwrap() as f64;
        let [r, g, b] = c.map(|v| (base + gain * (v as f64 - low)).clamp(40., 234.) as u8);
        format!("{r:02x}{g:02x}{b:02x}")
    };
    let coat = shade(a.field_color, 0.38, 64.);
    let field = shade(a.field_color, 1.56, 99.);
    let cover = shade(a.field_color, 0.27, 53.);
    let signal = shade(a.end_color, 3.35, 40.);
    b.draft.palette = format!(
        r#"coat="{coat}", cover="{cover}", strap="metal:535953", shade="metal:414850", rim="metal:667068", trim="steel:949e9e", tread="rubber:21252a", rib="rubber:2b2e32", field="gloss:{field}", light="gloss:eee9d6", signal="gloss:{signal}""#
    );
    let u_scale = scale / a.span;
    b.carriage(a, u_scale);
    b.regions(a);
    b.supports(a, u_scale);
    Ok(b.draft)
}
