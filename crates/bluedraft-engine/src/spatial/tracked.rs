//! A projection in capture coordinates, with thickness and material kept
//! editable. Layer boundaries are the rigid groups used by the native baker.
use super::draft::Draft;
use anyhow::{ensure, Result};
use bluedraft_spatial::series::Motion;
use serde_json::json;
use std::fmt::Write as _;

type Pt = [f64; 2];

pub(super) fn draft(m: &Motion, width: Option<f64>) -> Result<Draft> {
    m.validate()?;
    let (_, _, span) = m.origin_span();
    let scale = width.unwrap_or(1000.) * 0.001;
    let px = scale / span;
    let mut d = Draft::default();
    let [t, b, l, r, x, y] = m.boundary;
    let [a, z, i, j, u, v] = m.aperture;
    let module = (j - i).min(v - u).min(z - a);
    let lip = (module * 0.05)
        .min((a - t) * 0.24)
        .min((i - l).min(r - j) * 0.32)
        .min((u - x).min(y - v) * 0.32);
    ensure!(lip > 0., "insufficient surround");
    d.palette=r#"body="555d68", border="metal:637081", reveal="metal:394756", sheet="metal:8190a2", inset="metal:505e6e", trim="steel:9aabbc""#.into();
    writeln!(d.vars,"# Skin, bevels and offsets are visual inferences. Units are relative without an anchor.\nspan={scale:.9}\npixel=\"span/{span:.9}\"\ndepth_factor=1.0\nskin_factor=1.0\ndepth=\"pixel*{:.7}\"\nskin=\"pixel*{:.7}\"\nrelief=\"pixel*{:.7}\"\nrecess=\"pixel*{:.7}\"",module*0.19,module*0.075,lip*0.58,lip*1.25)?;
    let mut face = |layer: &str,
                    id: &str,
                    finish: &str,
                    depth: &str,
                    zc: &str,
                    edge: f64,
                    points: &[Pt]|
     -> Result<()> {
        writeln!(d.solids, ":{layer}")?;
        let bind = |expr: &str| {
            expr.replace("depth", "(depth*depth_factor)")
                .replace("skin", "(skin*skin_factor)")
        };
        let depth = bind(depth);
        let zc = bind(zc);
        write!(d.solids, "{id} {finish} profile {depth}")?;
        for (k, &[s, t]) in points.iter().enumerate() {
            let [x, y] =
                if id.starts_with("edge") || (id.starts_with("core") && k + 2 < points.len()) {
                    m.edge_xy(s, t)
                } else {
                    m.xy(s, t)
                };
            write!(d.solids, ",pixel*({x:.8}),pixel*({y:.8})")?;
        }
        writeln!(d.solids, " z={zc} r=pixel*{edge:.7}")?;
        d.links
            .push(json!({"solid":id,"layer":layer,"profile_px":points,"depth":"inferred"}));
        Ok(())
    };
    let band = |start: f64, end: f64, top: f64, base: f64| {
        [
            [i - start, a - start],
            [j + start, a - start],
            [v + start, base],
            [v + end, base],
            [j + end, top],
            [i - end, top],
            [u - end, base],
            [u - start, base],
        ]
    };
    // Nested return faces overlap in depth, with separate front setbacks.
    let margin = lip * 0.62;
    face(
        "fixed",
        "shell",
        "body",
        "depth",
        "depth/2",
        lip * 0.16,
        &[
            [l, t],
            [r, t],
            [y, b],
            [v + margin, b],
            [j + margin, a - margin],
            [i - margin, a - margin],
            [u - margin, b],
            [x, b],
        ],
    )?;
    face(
        "perimeter",
        "flange",
        "border",
        "relief",
        "depth+relief*0.25",
        lip * 0.073,
        &band(lip * 0.31, lip * 1.48, a - lip * 1.48, b - lip * 0.22),
    )?;
    face(
        "perimeter",
        "returnEdge",
        "reveal",
        "depth+relief",
        "depth*0.5-relief*0.12",
        lip * 0.065,
        &band(0., lip * 0.78, a - lip * 0.78, b - lip * 0.44),
    )?;
    // Raised edge strips along the two observed exterior side lines.
    for (tag, side, p, q) in [("lo", -1., l, x), ("hi", 1., r, y)] {
        let s = t + lip * 0.5;
        let e = b - lip * 0.3;
        let at = |h: f64| p + (q - p) * (h - t) / (b - t) - side * lip * 0.23;
        let w = lip * side * 1.38;
        face(
            "fixed",
            &format!("rib{tag}"),
            "body",
            "relief",
            "depth+relief*0.26",
            lip * 0.105,
            &[[at(s), s], [at(e), e], [at(e) - w, e], [at(s) - w, s]],
        )?;
    }
    let duration = m.duration_ms as f64 * 0.001;
    let mut steps = String::new();
    for (layer, dir, o, p) in [("flowA", -1., i, u), ("flowB", 1., j, v)] {
        let mut seam = vec![];
        let mut start = a;
        for &[end, level] in &m.profile {
            let x = level + dir * m.separation / 2.;
            seam.extend([[x, start], [x, end]]);
            start = end;
        }
        let mut panel = seam.clone();
        panel.extend([[p + dir * lip * 0.48, z], [o + dir * lip * 0.48, a]]);
        let edge = (lip * 0.1).min(m.separation * 0.18);
        face(
            layer,
            &format!("core{layer}"),
            "sheet",
            "skin",
            "-recess-skin/2",
            edge,
            &panel,
        )?;
        if m.stepped {
            let offset = |delta: f64| {
                let mut line = seam.clone();
                for (k, p) in line.iter_mut().enumerate() {
                    p[0] += dir * delta;
                    if k == 0 {
                        p[1] += edge * 1.2
                    } else if k + 1 == seam.len() {
                        p[1] -= edge * 1.2
                    } else {
                        let a = if k % 2 == 1 { k } else { k - 1 };
                        p[1] -= dir * (seam[a + 1][0] - seam[a][0]).signum() * delta;
                    }
                }
                line
            };
            let width = (lip * 0.48).min(
                m.profile
                    .windows(2)
                    .map(|pair| pair[1][0] - pair[0][0])
                    .fold(f64::MAX, f64::min)
                    * 0.29,
            );
            let mut strip = offset(width * 0.18);
            strip.extend(offset(width).into_iter().rev());
            face(
                layer,
                &format!("edge{layer}"),
                "trim",
                "relief*0.52",
                "-recess+relief*0.16",
                0.,
                &strip,
            )?;
        }
        for (idx, &[y0, y1, x0, x1, x2, x3]) in m.accents.iter().enumerate() {
            let xy = |y: f64, w: f64| {
                [
                    m.center + (o + (p - o) * (y - a) / (z - a) - m.center) * w,
                    y,
                ]
            };
            let pts = [xy(y0, x0), xy(y0, x1), xy(y1, x3), xy(y1, x2)];
            if pts.iter().any(|p| (p[0] - m.center).abs() < (j - i) * 0.1) {
                continue;
            }
            face(
                layer,
                &format!("island{layer}{idx}"),
                "inset",
                "relief*0.65",
                "-recess+relief*0.21",
                lip * 0.066,
                &pts,
            )?;
        }
        if !m.animate {
            continue;
        }
        let axis = if m.transpose {
            [0., -dir, 0.]
        } else {
            [dir, 0., 0.]
        };
        let end_shift = m
            .samples
            .iter()
            .rev()
            .find(|s| s.accepted)
            .and_then(|s| s.drift)
            .unwrap_or_default();
        let range = (m.travel + dir * end_shift) * px * m.travel_scale();
        writeln!(d.tracks,"\n[[joints]]\nid=\"move{layer}\"\nkind=\"slide\"\npart_ids=[\"{layer}\"]\npivot=[0,0,0]\naxis={axis:?}\nmin_clearance=0.00001\nrange=[0,{range:.9}]\nduration_s={duration:.6}")?;
        let mut prev = 0.;
        let mut from = 0.;
        for s in m.samples.iter().filter(|s| s.accepted && s.time_ms > 0) {
            let end = s.time_ms as f64 / 1000.;
            let to = (((s.high - s.low - m.separation) * 0.5 + dir * s.drift.unwrap_or_default())
                * px
                * m.travel_scale())
            .clamp(from, range);
            writeln!(steps,"[[sequences.steps]]\njoint=\"move{layer}\"\nstart_s={prev:.6}\nduration_s={:.6}\nfrom={from:.9}\nto={to:.9}\neasing=\"linear\"",end-prev)?;
            prev = end;
            from = to;
        }
    }
    if m.animate {
        writeln!(d.tracks,"\n[[sequences]]\nid=\"reveal\"\nlabel=\"Observed separation\"\ncamera=\"front\"\nduration_s={duration:.6}\nloop=false\n{steps}")?;
    }
    Ok(d)
}
