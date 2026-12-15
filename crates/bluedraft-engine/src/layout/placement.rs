use super::{check_id, solid::primitive, Placement, Units, Vars};
use crate::expr::{eval_expr, extract_deps};
use anyhow::{bail, ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};

fn axis(s: &str) -> Result<usize> {
    match s {
        "x" => Ok(0),
        "y" => Ok(1),
        "z" => Ok(2),
        _ => bail!("unknown axis {s}"),
    }
}
fn face(s: &str) -> Result<(usize, f64)> {
    match s {
        "left" => Ok((0, -1.)),
        "right" => Ok((0, 1.)),
        "bottom" => Ok((1, -1.)),
        "top" => Ok((1, 1.)),
        "back" => Ok((2, -1.)),
        "front" => Ok((2, 1.)),
        _ => bail!("unknown face {s}"),
    }
}

fn offsets(steps: &[(usize, usize, f64)]) -> Vec<[f64; 3]> {
    let mut out = vec![[0.; 3]];
    for &(axis, n, step) in steps {
        let mut row = Vec::with_capacity(n * out.len());
        for anchor in out {
            for j in 0..n {
                let mut at = anchor;
                at[axis] += (j as f64 - (n - 1) as f64 / 2.) * step;
                row.push(at);
            }
        }
        out = row;
    }
    out
}

// Obstacles exclude open intervals, so an exact fit or exact clearance is legal.
// Choose the closest legal center. On a tie, prefer the lower coordinate.
fn nearest(preferred: f64, lo: f64, hi: f64, mut blocked: Vec<(f64, f64)>) -> Result<f64> {
    ensure!(lo <= hi, "does not fit support by {} units", lo - hi);
    blocked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut start = lo;
    let mut best = None;
    let mut score = f64::INFINITY;
    for (left, right) in blocked.into_iter().chain([(hi, hi)]) {
        if start > hi {
            break;
        }
        if left >= start {
            let x = preferred.clamp(start, left.min(hi));
            if (x - preferred).abs() < score {
                best = Some(x);
                score = (x - preferred).abs();
            }
        }
        start = start.max(right);
    }
    best.context("no feasible clearance on support")
}

fn tuple(s: &str) -> Result<Vec<&str>> {
    let mut start = 0;
    let mut depth = 0;
    let mut parts = vec![];
    for (i, b) in s.bytes().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth -= 1,
            b',' if depth == 0 => {
                parts.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        ensure!((0..=32).contains(&depth), "invalid expression nesting");
    }
    ensure!(depth == 0, "unbalanced parentheses");
    parts.push(&s[start..]);
    Ok(parts)
}

pub(super) fn place(
    line: &str,
    layer: &str,
    units: Units,
    layout: &super::LayoutSpec,
    previous: &[Placement],
    env: &Vars,
    bindings: &mut BTreeSet<String>,
) -> Result<Placement> {
    let lock_faces = layout.lock_faces;
    let mut words = line.split_whitespace();
    let (Some(id), Some(finish), Some(shape), Some(dims)) =
        (words.next(), words.next(), words.next(), words.next())
    else {
        bail!("expected id finish shape dimensions [option=value ...]")
    };
    check_id(id)?;
    check_id(finish)?;
    let mut params = BTreeMap::new();
    let mut patterns = vec![];
    for option in words {
        let (k, v) = option.split_once('=').context("expected option=value")?;
        ensure!(!v.is_empty(), "empty option {k}");
        match k {
            "row" | "fit" | "pitch" => patterns.push((k, tuple(v)?)),
            "x" | "y" | "z" | "r" | "on" | "ref" | "gap" | "seat" | "avoid" | "inset" | "decal"
            | "turn" | "yaw" | "segs" => {
                ensure!(params.insert(k, v).is_none(), "duplicate option {k}");
            }
            _ => bail!("unsupported placement option {k}"),
        }
    }
    let lookup = |key: &str| {
        previous
            .iter()
            .find(|s| s.id == key)
            .with_context(|| format!("reference {key} must name an earlier solid"))
    };
    let mut num = |s: &str| -> Result<f64> {
        ensure!(s.len() <= 192, "expression too long");
        bindings.extend(extract_deps(s)?);
        eval_expr(s, env)
    };
    let dims = tuple(dims)?
        .into_iter()
        .map(&mut num)
        .collect::<Result<Vec<_>>>()?;
    let radius = params.get("r").map(|s| num(s)).transpose()?;
    let mut center = [0.; 3];
    let mut contour = None;
    let plain = !params.contains_key("yaw")
        && !params.contains_key("turn")
        && !params.contains_key("decal");
    let round = matches!(shape, "cx" | "cy" | "cz" | "rx" | "ry" | "rz");
    let segments = if let Some(value) = params.get("segs") {
        let n = num(value)?;
        ensure!(
            (6.0..=128.).contains(&n) && n.fract() == 0. && round,
            "segs requires a round part and integer 6..128"
        );
        n as usize
    } else if let (true, Some(error), Some(&radius)) = (round, layout.chord_error, dims.first()) {
        // Preserve cardinal extrema for both signs of each axis.
        super::solid::subdivisions(radius, std::f64::consts::TAU, error, 128)
            .max(8)
            .next_multiple_of(4)
    } else {
        40
    };
    let (mut unit, mut primitive) = match (shape, dims.as_slice()) {
        ("profile", &[depth, ref pts @ ..]) => {
            ensure!(
                plain && !params.contains_key("ref") && !params.contains_key("on"),
                "profile vertices are absolute"
            );
            let (origin, dims, source) =
                super::profile::extrusion(depth, pts, radius.unwrap_or(0.))?;
            center = origin;
            (dims, source)
        }
        ("plan", &[height, ref pts @ ..]) => {
            ensure!(
                plain && !params.contains_key("ref") && !params.contains_key("on"),
                "plan vertices are absolute"
            );
            let (origin, dims, source) =
                super::profile::plan_extrusion(height, pts, radius.unwrap_or(0.))?;
            center = origin;
            (dims, source)
        }
        ("frame", _) => {
            ensure!(
                plain && !params.contains_key("ref") && !params.contains_key("on"),
                "frame points are absolute"
            );
            let path = super::profile::Contour::new(&dims, radius.unwrap_or(0.))?;
            center = path.center;
            let body = path.rail();
            contour = Some(path);
            body
        }
        ("bands", &[gauge, pitch]) => {
            ensure!(
                plain && radius.is_none(),
                "bands expects gauge,pitch ref=frame_id"
            );
            lookup(params.get("ref").context("bands requires ref=frame_id")?)?
                .contour
                .as_ref()
                .context("bands requires ref=frame_id")?
                .bands(gauge, pitch)?
        }
        ("grille", &[r, pitch, tilt]) => {
            ensure!(
                plain && radius.is_none(),
                "grille angle and radius are positional"
            );
            let support = lookup(params.get("ref").context("grille requires ref=frame_id")?)?;
            support
                .contour
                .as_ref()
                .context("grille requires ref=frame_id")?
                .grille(r, pitch, tilt)?
        }
        ("bar", &[r, x, y, u, v]) => {
            ensure!(
                plain
                    && radius.is_none()
                    && !params.contains_key("ref")
                    && !params.contains_key("on"),
                "bar endpoints are absolute"
            );
            let (dx, dy) = (u - x, v - y);
            let len = dx.hypot(dy);
            ensure!(r > 0. && len > 0., "bar needs positive radius and length");
            center = [(x + u) * 0.5, (y + v) * 0.5, 0.];
            let angle = dx.atan2(dy).to_degrees();
            (
                [
                    dx.abs() + 2. * r * dy.abs() / len,
                    dy.abs() + 2. * r * dx.abs() / len,
                    2. * r,
                ],
                format!("cyl({r},{len},segs=20) | rot(0,{angle},0)"),
            )
        }
        ("bar" | "grille" | "bands", _) => {
            bail!("expected bar radius,x1,y1,x2,y2, grille radius,pitch,tilt or bands gauge,pitch")
        }
        _ => primitive(shape, &dims, radius, segments, layout.chord_error)?,
    };
    let mut face_span = unit;
    if round {
        // A polygon's flat side is one apothem from its axis, even when
        // the envelope is specified by its circumscribed radius.
        let along = axis(&shape[1..])?;
        for (i, span) in face_span.iter_mut().enumerate() {
            if i != along {
                *span *= (std::f64::consts::PI / segments as f64).cos();
            }
        }
    }
    if let Some(value) = params.get("decal") {
        let fields = tuple(value)?;
        let [name, w, h] = fields.as_slice() else {
            bail!("expected decal=id,width,height")
        };
        check_id(name)?;
        let (w, h) = (num(w)?, num(h)?);
        ensure!(
            matches!(shape, "box" | "panel") && w > 0. && h > 0. && w <= unit[0] && h <= unit[1],
            "front decal must fit the box or panel"
        );
        primitive.push_str(&format!(" | decal_anchor(\"{name}\",size=({w},{h},{}),at=(0,{},0),normal=(0,-1,0),up=(0,0,1),mode=\"silkscreen\")",unit[2]/3.,-unit[2]/2.));
    }
    if let Some(value) = params.get("turn") {
        let angle = num(value)?;
        let (s, c) = angle.to_radians().sin_cos();
        let [w, h, d] = unit;
        unit = [c.abs() * w + s.abs() * h, s.abs() * w + c.abs() * h, d];
        primitive.push_str(&format!(" | rot(0,{angle},0)"));
    }
    if let Some(value) = params.get("yaw") {
        ensure!(
            matches!(shape, "box" | "panel" | "plate"),
            "yaw requires a box, plate or panel"
        );
        let angle = num(value)?;
        let (s, c) = angle.to_radians().sin_cos();
        let [w, h, d] = unit;
        unit = [c.abs() * w + s.abs() * d, h, s.abs() * w + c.abs() * d];
        primitive.push_str(&format!(" | rot(0,0,{angle})"));
        face_span = unit;
    }
    let mut size = unit;
    let mut steps = Vec::new();
    let mut count = 1;
    let mut contact = None;
    let mut parent = None;
    ensure!(
        !(params.contains_key("on") && params.contains_key("ref")),
        "choose on or ref"
    );
    if let Some(&name) = params.get("ref") {
        parent = Some(lookup(name)?);
    }
    if let Some(&on) = params.get("on") {
        if on == "ground" {
            center[1] = unit[1] / 2.;
        } else {
            let (name, side) = on.split_once('.').context("expected on=solid.face")?;
            parent = Some(lookup(name)?);
            contact = Some(face(side)?);
        }
    }
    if let Some(p) = parent {
        center = p.center;
    }
    let has_gap = params.contains_key("gap");
    let has_seat = params.contains_key("seat");
    ensure!(!(has_gap && has_seat), "choose gap or seat");
    if let (Some(p), Some((i, sign))) = (parent, contact) {
        let thickness = p.unit[i].min(unit[i]);
        let distance = if let Some(v) = params.get("gap") {
            let gap = num(v)?;
            ensure!(gap >= 0., "gap must be nonnegative");
            gap
        } else {
            let seat = match params.get("seat") {
                Some(s) => num(s)?,
                None => (0.35 / units.to_mm()).min(thickness * 0.15),
            };
            ensure!(
                (0.0..thickness).contains(&seat),
                "seat must be smaller than the thinner solid ({thickness})"
            );
            -seat
        };
        center[i] += sign * ((p.unit[i] + unit[i]) / 2. + distance);
    } else {
        ensure!(!has_gap && !has_seat, "seat/gap requires on=solid.face");
    }
    for (i, key) in ["x", "y", "z"].into_iter().enumerate() {
        if let Some(value) = params.get(key) {
            ensure!(
                contact.is_none_or(|(a, _)| a != i),
                "use seat/gap on the contact axis {key}"
            );
            center[i] += num(value)?;
        }
    }
    for (k, pattern) in patterns {
        let [ax, n, amount] = pattern.as_slice() else {
            bail!("expected {k}=axis,count,value")
        };
        let i = axis(ax)?;
        ensure!(
            contact.is_none_or(|(a, _)| a != i),
            "pattern cannot run through its mounting face"
        );
        let n = num(n)?;
        ensure!(
            (2.0..=256.0).contains(&n) && n.fract() == 0.,
            "count must be an integer 2..256"
        );
        let n = n as usize;
        let v = num(amount)?;
        ensure!(v >= 0., "negative array extent or margin");
        let span = if k == "pitch" {
            v * (n - 1) as f64
        } else if k == "fit" {
            let p = parent.context("fit requires a parent")?;
            ensure!(!params.contains_key(ax), "fit centers the array on {ax}");
            p.unit[i] - size[i] - 2. * v
        } else {
            v
        };
        let step = span / (n - 1) as f64;
        ensure!(
            step > size[i],
            "pattern would touch or overlap along {ax}: step {step}, need > {}",
            size[i]
        );
        size[i] += span;
        count *= n;
        ensure!(count <= 4096, "too many instances");
        steps.push((i, n, step));
    }
    let preferred = center;
    if params.contains_key("inset") || params.contains_key("avoid") {
        let p = parent.context("inset/avoid requires a parent")?;
        let inset = params
            .get("inset")
            .map(|s| num(s))
            .transpose()?
            .unwrap_or(0.);
        ensure!(inset >= 0., "negative inset");
        let mut room = [0.; 3];
        for i in 0..3 {
            if contact.is_some_and(|(a, _)| a == i) {
                continue;
            }
            room[i] = (p.unit[i] - size[i]) / 2. - inset;
            ensure!(
                room[i] >= -1e-9,
                "cannot fit {} on {} along {} (short by {})",
                id,
                p.id,
                ["x", "y", "z"][i],
                -2. * room[i]
            );
            room[i] = room[i].max(0.);
            center[i] = center[i].clamp(p.center[i] - room[i], p.center[i] + room[i]);
        }
        if let Some(value) = params.get("avoid") {
            let fields = tuple(value)?;
            let [ax, clearance, obstacles @ ..] = fields.as_slice() else {
                bail!("expected avoid=axis,gap,obstacle,...")
            };
            let i = axis(ax)?;
            let c = num(clearance)?;
            ensure!(
                !obstacles.is_empty() && c >= 0. && contact.is_none_or(|(a, _)| a != i),
                "avoid needs a free axis, nonnegative gap and at least one obstacle"
            );
            let mut blocked = Vec::new();
            // Offset the full set rigidly. Project each instance pair so that
            // the gaps in a repeated row stay usable for other features.
            ensure!(count * p.count <= 4096, "too many inherited instances");
            let mut pattern = steps.clone();
            pattern.extend_from_slice(&p.steps);
            let candidates = offsets(&pattern);
            let mut pairs = 0;
            for other in obstacles {
                let o = lookup(other)?;
                pairs += o.count * candidates.len();
                ensure!(
                    pairs <= 65536,
                    "avoid requires at most 65536 pair checks per row"
                );
                let radius = |k: usize| (o.unit[k] + unit[k]) / 2. + c;
                for offset in offsets(&o.steps) {
                    for at in &candidates {
                        let obstacle = |k: usize| o.center[k] + offset[k] - at[k];
                        if (0..3).all(|k| k == i || (center[k] - obstacle(k)).abs() < radius(k)) {
                            blocked.push((obstacle(i) - radius(i), obstacle(i) + radius(i)));
                        }
                    }
                }
            }
            center[i] = nearest(
                preferred[i],
                p.center[i] - room[i],
                p.center[i] + room[i],
                blocked,
            )?;
        }
    }
    if let Some(p) = parent {
        // Copy each instance, keeping a stack of offsets rather than emitting
        // a second list of manually maintained component transforms.
        for &(i, n, step) in &p.steps {
            ensure!(step > size[i], "inherited pattern overlaps for {id}");
            size[i] += step * (n - 1) as f64;
            count *= n;
            ensure!(count <= 4096, "too many inherited instances");
            steps.push((i, n, step));
        }
    }
    ensure!(
        center
            .into_iter()
            .chain(size)
            .all(|v| v.is_finite() && v.abs() <= 1e9),
        "out of range layout coordinates"
    );
    // Two adjoining panels placed on the same face would otherwise share
    // their underside. Only the implicit engagement may change. A requested
    // seat, gap, or explicit avoidance constraint is always authoritative.
    let mut support = params
        .get("on")
        .filter(|_| plain && matches!(shape, "box" | "plate" | "panel"))
        .map(|v| v.to_string());
    if let (Some(p), Some((i, sign))) = (parent, contact) {
        if !lock_faces
            && support.is_some()
            && !has_seat
            && !has_gap
            && !params.contains_key("avoid")
        {
            let mut blocked = vec![];
            let tol = match units {
                Units::M => 0.0006,
                _ => 0.06 / units.to_mm(),
            };
            let thickness = p.unit[i].min(unit[i]);
            let limit = (thickness * 0.2).min(4. * tol);
            let candidates = offsets(&steps);
            let mut pairs = 0;
            for other in previous
                .iter()
                .filter(|o| o.layer == layer && o.support == support)
            {
                pairs += candidates.len() * other.count;
                ensure!(pairs <= 65536, "complex panel stack requires explicit seat");
                for offset in offsets(&other.steps) {
                    for at in &candidates {
                        if (0..3).any(|k| {
                            k != i
                                && (center[k] + at[k] - other.center[k] - offset[k]).abs()
                                    >= (unit[k] + other.unit[k]) * 0.5
                        }) {
                            continue;
                        }
                        for face in [-0.5, 0.5] {
                            let plane = sign
                                * (center[i] + at[i] - other.center[i] - offset[i]
                                    + face * (unit[i] - other.unit[i]));
                            if plane.abs() < limit + tol {
                                blocked.push((plane - tol, plane + tol));
                            }
                        }
                    }
                }
            }
            center[i] -= sign
                * nearest(0., 0., limit, blocked)
                    .context("overlapping face seats, set seat explicitly")?;
        }
    }
    // Co-located accessories may meet on a flat facet even if one is a rod.
    // Restrict the adjustment to shared references and implicit coordinates.
    if let Some(reference) = params
        .get("ref")
        .filter(|_| plain && !lock_faces && !matches!(shape, "grille" | "bands"))
    {
        support = Some(format!("ref:{reference}"));
        if matches!(shape, "plate" | "panel" | "box")
            && !params.contains_key("inset")
            && !params.contains_key("avoid")
        {
            let tol = match units {
                Units::M => 0.0006,
                _ => 0.06 / units.to_mm(),
            };
            let candidates = offsets(&steps);
            let peers: Vec<_> = previous
                .iter()
                .filter(|o| o.layer == layer && o.support == support)
                .collect();
            ensure!(
                candidates.len() * peers.iter().map(|p| p.count).sum::<usize>() <= 65536,
                "complex surface stack requires explicit offsets"
            );
            for (i, key) in ["x", "y", "z"].into_iter().enumerate() {
                if params.contains_key(key) || unit[i] < 10. * tol || steps.iter().any(|s| s.0 == i)
                {
                    continue;
                }
                let mut blocked = Vec::new();
                for peer in &peers {
                    for offset in offsets(&peer.steps) {
                        for at in &candidates {
                            let delta = |k: usize| peer.center[k] + offset[k] - center[k] - at[k];
                            if (0..3)
                                .any(|k| k != i && delta(k).abs() >= (peer.unit[k] + unit[k]) * 0.5)
                            {
                                continue;
                            }
                            for face in [-0.5, 0.5] {
                                let plane = delta(i) + face * (peer.face_span[i] - unit[i]);
                                if plane.abs() < 3. * tol {
                                    blocked.push((plane - tol, plane + tol));
                                }
                            }
                        }
                    }
                }
                center[i] += nearest(0., -2. * tol, 2. * tol, blocked).with_context(|| {
                    format!("provide explicit {key} to separate coincident faces")
                })?;
            }
        }
    }
    let shift = std::array::from_fn(|i| center[i] - preferred[i]);
    Ok(Placement {
        contour,
        fine_bars: shape == "grille",
        face_span,
        flat: if count == 1 && parent.is_none() && plain {
            super::solid::Flat::new(shape, unit, radius)
        } else {
            None
        },
        relief: None,
        support,
        id: id.into(),
        layer: layer.into(),
        finish: finish.into(),
        center,
        size,
        unit,
        steps,
        count,
        shift,
        primitive,
    })
}
