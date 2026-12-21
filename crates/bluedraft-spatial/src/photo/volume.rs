//! Constrain planar, round and freeform cross sections with observed silhouettes.
//! Preserve the visible surface. The rear is a conservative completion with no mirrored decals.
use super::*;
mod axial;
mod hull;
mod planar;
mod chart;
pub(super) use chart::projection;
pub(super) fn bounds(mask: &GrayImage) -> Result<[u32; 4]> {
    let (mut l, mut t, mut r, mut b) = (mask.width(), mask.height(), 0, 0);
    let mut pixels = 0;
    for (x, y, c) in mask.enumerate_pixels() {
        if c.0[0] >= 128 {
            pixels += 1;
            l = l.min(x);
            r = r.max(x + 1);
            t = t.min(y);
            b = b.max(y + 1)
        }
    }
    ensure!(
        pixels > 128 && r > l + 9 && b > t + 9,
        "Could not isolate a usable subject. Tap its centre or move closer."
    );
    Ok([l, t, r, b])
}
fn neighbours(i: usize, w: usize, h: usize) -> impl Iterator<Item = usize> {
    let x = i % w;
    let y = i / w;
    [
        (x > 0, i.wrapping_sub(1)),
        (x + 1 < w, i + 1),
        (y > 0, i.wrapping_sub(w)),
        (y + 1 < h, i + w),
    ]
    .into_iter()
    .filter_map(|(ok, j)| ok.then_some(j))
}
pub(super) fn atlas(img: &RgbImage, mask: &GrayImage, b: [u32; 4]) -> RgbImage {
    projection(img, mask, b, true)
}

fn envelope(active: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut dist: Vec<f32> = active
        .iter()
        .map(|&a| if a { 10000. } else { 0. })
        .collect();
    for i in w + 1..w * (h - 1) - 1 {
        if active[i] {
            dist[i] = dist[i]
                .min(1. + dist[i - w].min(dist[i - 1]))
                .min(std::f32::consts::SQRT_2 + dist[i - w - 1].min(dist[i - w + 1]))
        }
    }
    for i in (w + 1..w * (h - 1) - 1).rev() {
        if active[i] {
            dist[i] = dist[i]
                .min(1. + dist[i + w].min(dist[i + 1]))
                .min(std::f32::consts::SQRT_2 + dist[i + w - 1].min(dist[i + w + 1]))
        }
    }
    let mut result = vec![0f32; w * h];
    for i in 0..w * h {
        if !active[i] {
            continue;
        }
        let r = dist[i];
        if neighbours(i, w, h).any(|j| dist[j] > r + 0.82) {
            continue;
        }
        let x = i % w;
        let y = i / w;
        let extent = r.ceil() as usize;
        for v in y.saturating_sub(extent)..=(y + extent).min(h - 1) {
            let s = r * r - (v as f32 - y as f32).powi(2);
            if s <= 0. {
                continue;
            }
            for u in x.saturating_sub(extent)..=(x + extent).min(w - 1) {
                let k = v * w + u;
                if active[k] {
                    result[k] = result[k].max(s - (u as f32 - x as f32).powi(2))
                }
            }
        }
    }
    for i in 0..w * h {
        result[i] = result[i].sqrt().max(dist[i]);
    }
    result
}
fn relax(v: &mut Vec<f32>, inside: &[bool], w: usize, h: usize, n: usize) {
    let mut next = v.clone();
    for _ in 0..n {
        for i in w + 1..w * (h - 1) - 1 {
            if inside[i] {
                next[i] = 0.36 * v[i] + 0.16 * (v[i - 1] + v[i + 1] + v[i - w] + v[i + w])
            }
        }
        std::mem::swap(&mut next, v);
    }
}
#[cfg(test)]
pub(super) fn build(
    img: &RgbImage,
    mask: &GrayImage,
    depth: Option<&Field>,
    side: Option<&GrayImage>,
    thickness: f32,
) -> Result<Mesh> {
    let other = side.map(|m| Subject {
        image: RgbImage::new(m.width(), m.height()),
        mask: m.clone(),
        alpha: false,
    });
    Ok(fit(img, mask, depth, other.as_ref(), thickness, 235)?.0)
}

// Smoothing a closed rim can still move a vertex across the opposite
// edge. Repair only inverted or nearly collapsed cells. In grid units
// the open L1 balls of radius < 1/2 about the three corners keep their
// right triangle positively oriented. The two layers share the same XY.
// Each corner is pulled back at most once. Recheck all incident cells
// so a local correction cannot just move the fold to a neighbour.
fn guard_projection(
    mesh: &mut Mesh,
    map: &[[u32; 2]],
    inside: &[bool],
    w: usize,
    dx: f32,
    dy: f32,
) {
    let mut fixed = vec![false; inside.len()];
    let mut cells = Vec::new();
    let mut initial = inside
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.then_some(i));
    while let Some(i) = cells.pop().or_else(|| initial.next()) {
        let corners = [i, i + w, i + w + 1, i + 1];
        let [a, b, c, d] = corners.map(|k| mesh.xyz[map[k][0] as usize]);
        let min_area = dx * dy * 0.01;
        if (b - a).cross(c - a).z > min_area && (c - a).cross(d - a).z > min_area {
            continue;
        }
        for k in corners {
            if fixed[k] {
                continue;
            }
            fixed[k] = true;
            let x = ((k % w) as f32 - 2.) * dx - 0.5;
            let y = ((inside.len() / w) as f32 * 0.5 - (k / w) as f32) * dy;
            let p = mesh.xyz[map[k][0] as usize];
            let delta = (p.x - x).abs() / dx + (p.y - y).abs() / dy;
            if delta <= 0.46 {
                continue;
            }
            let ratio = 0.46 / delta;
            for j in map[k] {
                let target = &mut mesh.xyz[j as usize];
                target.x = x + ratio * (p.x - x);
                target.y = y + ratio * (p.y - y);
            }
            cells.extend(
                [k - w - 1, k - w, k - 1, k]
                    .into_iter()
                    .filter(|&j| j != i && inside[j]),
            );
        }
    }
}

fn repair_pinches(inside: &mut [bool], w: usize, h: usize) {
    let mut pending = Vec::new();
    let mut repair = |i: usize, pending: &mut Vec<usize>| {
        let [a, b, c, d] = [inside[i], inside[i + 1], inside[i + w], inside[i + w + 1]];
        if a == d && b == c && a != b {
            // Bridge along the top edge. The two-cell outer guard is empty.
            let k = if a { i + 1 } else { i };
            inside[k] = true;
            pending.extend([k - w - 1, k - w, k - 1, k]);
        }
    };
    for y in 1..h - 2 {
        for x in 1..w - 2 {
            repair(y * w + x, &mut pending);
        }
    }
    while let Some(i) = pending.pop() {
        repair(i, &mut pending);
    }
}

#[cfg(any(test, target_arch = "wasm32"))]
pub(super) fn fit(
    img: &RgbImage,
    mask: &GrayImage,
    depth: Option<&Field>,
    side: Option<&Subject>,
    thickness: f32,
    limit: u32,
) -> Result<(Mesh, Value)> {
    fit_cameras(img, mask, depth, side, None, thickness, limit)
}

#[cfg(any(test, target_arch = "wasm32"))]
pub(super) fn fit_cameras(
    img: &RgbImage,
    mask: &GrayImage,
    depth: Option<&Field>,
    side: Option<&Subject>,
    profile_depth: Option<&Field>,
    thickness: f32,
    limit: u32,
) -> Result<(Mesh, Value)> {
    fit_guided(img, mask, depth, side, profile_depth, thickness, limit, None)
}

pub(super) fn fit_guided(
    img: &RgbImage,
    mask: &GrayImage,
    depth: Option<&Field>,
    side: Option<&Subject>,
    profile_depth: Option<&Field>,
    thickness: f32,
    limit: u32,
    field: Option<&shape_field::Field3>,
) -> Result<(Mesh, Value)> {
    let [l, t, r, b] = bounds(mask)?;
    let span = (r - l) as f32;
    let aspect = (b - t) as f32 / span;
    let step = (((r - l).max(b - t) as f32) / limit as f32).max(1.);
    let w = (span / step).ceil() as usize + 4;
    let h = ((b - t) as f32 / step).ceil() as usize + 4;
    let px = |x: usize, y: usize| {
        (
            (x as f32 - 1.5) * span / (w - 4) as f32,
            (y as f32 - 1.5) * (b - t) as f32 / (h - 4) as f32,
        )
    };
    let mut inside = vec![false; w * h];
    let mut dep = vec![0.; w * h];
    let mut tone = vec![0.; w * h];
    for y in 2..h - 2 {
        for x in 2..w - 2 {
            let i = y * w + x;
            let (u, v) = px(x, y);
            let (xx, yy) = (l + u as u32, t + v as u32);
            if mask.get_pixel(xx, yy)[0] < 128 {
                continue;
            }
            inside[i] = true;
            let c = img.get_pixel(xx, yy).0;
            tone[i] = (c[0] as f32 + c[1] as f32 + c[2] as f32) / 765.;
            if let Some(d) = depth {
                dep[i] = d.at(
                    (xx as f32 + 0.5) / img.width() as f32,
                    (yy as f32 + 0.5) / img.height() as f32,
                )
            }
        }
    }
    // Sampling can leave cells joined at just one vertex. Each repair
    // can introduce a pinch in an adjacent, already-visited cell. Recheck
    // those four neighbourhoods. Each insertion is permanent.
    repair_pinches(&mut inside, w, h);
    let mut shape = shape::solve(mask, side.map(|s| &s.mask), depth, h - 4)?;
    if shape.registered && limit > 128 {
        if let Some((profile, (mut mesh, section))) = side.and_then(|s| {
            hull::reconstruct(img, mask, s, &shape, thickness, [depth, profile_depth])
                .map(|m| (s, m))
        }) {
            let depth = shape.depth * thickness;
            appearance::attach_profile(&mut mesh, profile, [-depth * 0.5, depth * 0.5])?;
            shape.evidence["depth_width_ratio"] = json!(depth);
            shape.evidence["section"] = json!(section);
            shape.evidence["volume_model"] = json!("paired_silhouettes");
            shape.evidence["appearance"] = appearance::finish(&mut mesh);
            return Ok((mesh, shape.evidence));
        }
    }
    let distance = shape::distance(&inside, w, h);
    // Keep the section prior and the raw contour estimate separate. A
    // registered side or a no-depth draft never enters plane fitting.
    let planes = planar::analyze(
        &inside,
        &dep,
        &distance,
        w,
        h,
        aspect,
        depth.is_some(),
        shape.registered,
    );
    let (slab, roundness, goal) =
        planar::adjust_fit(&planes, shape.planar, shape.roundness, shape.depth);
    let mut detail_map = if planes.is_active() {
        shape.evidence["hypotheses"]["planar"] = json!(goal);
        shape.evidence["structural_prior"] = json!({
            "kind":planes.reason,"provenance":"inferred","support":planes.strength,
            "plane_r2":planes.r2_plane,"piecewise_r2":planes.r2_pw3,"round_r2":planes.r2_quad,
            "long_edges":planes.long_edge_frac,"corners":planes.sharp_corners,
            "orthogonal_fit":planes.scale_support(),
            "opposing_pairs":planes.parallel_pairs, "axis_alignment":planes.axis_align_frac,
            "scale_spread":(planes.lambda_spread>0.0).then_some(planes.lambda_spread),
            "back_observed":false
        });
        shape.depth = goal;
        shape.roundness = roundness;
        Some(vec![0.; w * h])
    } else {
        None
    };
    let half = if slab > 0.98 {
        distance.clone()
    } else {
        envelope(&inside, w, h)
    };
    // Round the shoulders of narrow branches instead of extruding one
    // constant-thickness ledge whenever an adjacent row gains a lobe.
    // A common cap with parallel sides is better supported by long straight
    // edges than a circle swept around the perimeter.
    let mut spans = vec![0.; h];
    for y in 2..h - 2 {
        let row = &inside[y * w..(y + 1) * w];
        if let (Some(l), Some(r)) = (row.iter().position(|a| *a), row.iter().rposition(|a| *a)) {
            spans[y] = (r + 1 - l) as f32 / (w - 4) as f32;
        }
    }
    let mut values: Vec<f32> = dep
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (inside[i] && half[i] > 2.).then_some(v))
        .collect();
    ensure!(
        !values.is_empty(),
        "The silhouette is too thin. Use a closer view."
    );
    values.sort_by(f32::total_cmp);
    let mid = values[values.len() / 2];
    let spread = values[values.len() * 95 / 100] - values[values.len() / 10];
    let unit = 1. / (w - 4) as f32;
    // A registered profile is stronger evidence than a circular fit.
    let core = if depth.is_some() && !shape.registered && !planes.is_active() && slab < 0.45 {
        axial::Core::solve(&dep, &inside, w, h, spread)
    } else {
        None
    };
    if let Some(core) = &core {
        let ratio = core.diameter() * unit;
        shape.evidence["hypotheses"]["axial"] = json!(ratio);
        shape.evidence["structural_prior"] = json!({"kind":"axial","axis":(core.axis-1.5)*unit,"support":core.support,"symmetry":core.symmetry,"area_support":core.fraction,"provenance":"inferred"});
        // A circular section is still a hypothesis. Keep a contribution
        // from the prior where it disagrees, particularly at oblique angles.
        let confidence = (core.support * core.fraction).sqrt().clamp(0.3, 0.85);
        shape.depth += confidence * (ratio - shape.depth);
    }
    let mut low = tone.clone();
    relax(&mut low, &inside, w, h, 7);
    let mut front = vec![0.; w * h];
    let mut rear = front.clone();
    let mut limits: Vec<f32> = shape.rows.iter().flatten().map(|q| q[1]).collect();
    limits.sort_unstable_by(f32::total_cmp);
    let plane = limits.get(limits.len() / 2).copied().unwrap_or(0.);
    // Each side scanline furnishes an upper bound, not a demand that the
    // entire facing row bulge to meet its most prominent feature.
    let mut row_base = vec![0.; h];
    let mut row_peak = vec![0.; h];
    let mut sample = Vec::with_capacity(w);
    for y in 2..h - 2 {
        sample.clear();
        sample.extend(
            (y * w..(y + 1) * w)
                .filter(|&i| distance[i] > 4.)
                .map(|i| dep[i]),
        );
        if !sample.is_empty() {
            sample.sort_unstable_by(f32::total_cmp);
            row_base[y] = sample[sample.len() / 2];
            row_peak[y] = sample[sample.len() * 98 / 100];
        }
    }
    let mut columns = vec![0f32; w];
    for (k, &ok) in inside.iter().enumerate() {
        if ok {
            columns[k % w] += 1. / (h - 4) as f32;
        }
    }
    let row_max: Vec<_> = half
        .chunks_exact(w)
        .map(|row| row.iter().copied().fold(1e-5, f32::max))
        .collect();
    let body_peak = row_max.iter().copied().fold(1e-5f32, f32::max);
    for i in 0..w * h {
        if !inside[i] {
            continue;
        }
        let inward = half[i];
        let conf = (inward / 5.).min(1.);
        let d = if spread > 0.01 {
            ((dep[i] - mid) / spread).clamp(-0.65, 0.7)
        } else {
            0.
        };
        let y = i / w;
        let row = shape.rows[y - 2];
        let fallback = 0.5 * shape.depth * if shape.registered { 0.14 } else { 1. };
        let [lo, hi] = row.unwrap_or([-fallback, fallback]);
        let radius = (hi - lo) * 0.5;
        let center = (hi + lo) * 0.5;
        let raw = inward * unit;
        let bevel = (radius * 0.24).min(0.035);
        let bend = (1. - (distance[i] - 0.45) * unit / bevel.max(unit)).clamp(0., 1.);
        let round_edge = bevel * (1. - (1. - bend * bend).max(0.).sqrt());
        let shell = (radius - round_edge).max(unit * 0.45);
        let cap = if shape.registered {
            radius
        } else {
            radius.max(0.45 * raw)
        };
        let curved = if shape.registered {
            (inward / row_max[y])
                .clamp(0., 1.)
                .powf(0.45 + shape.roundness * 0.55)
                * radius
        } else {
            let blend = 0.25 + 0.5 * shape.roundness;
            let local = (raw * (1. - blend) + cap.min(raw * 1.1) * blend).min(radius * 1.14);
            // Sparse profiles need not be limited to the local radius of
            // a thin leg or rail. Expand only well-supported central rows.
            let row_support = (row_max[y] * unit / (shape.depth * 0.1).max(unit)).clamp(0., 1.);
            // A small appendage may happen to be widest on its own row.
            // Limit its falloff with a local inscribed-ball bound instead
            // of normalizing it into another body-sized lobe.
            let main_span = (row_max[y] / body_peak).powi(4);
            let sweep =
                ((inward / row_max[y]).clamp(0., 1.) * radius).min(1.52 * raw + radius * main_span);
            local + (sweep - local).max(0.) * row_support * 0.72
        };
        let mass = shell * slab + curved * (1. - slab);
        let fine = (tone[i] - low[i]).clamp(-0.25, 0.25);
        let detail = conf * unit.min(0.012) * fine * 2.;
        if let Some(relief) = &mut detail_map {
            relief[i] = detail;
        }
        let mut f = center + mass;
        let mut z = center - mass;
        if let Some(core) = &core {
            let r = core.radius(i % w, y, inward, distance[i]) * unit;
            f = r + detail.min(r * 0.15).max(-r * 0.15);
            z = -r;
        } else if shape.registered {
            // Respect the full measured interval. Vary the visible surface
            // behind the envelope without inflating the registered width.
            let cue = ((dep[i] - row_base[y])
                / (row_peak[y] - row_base[y]).max(spread * 0.12).max(1e-5))
            .clamp(0., 1.);
            let peak = ((cue - 0.20) / 0.65).clamp(0., 1.);
            // A translated thin cross-section can be an inclined plate. Never
            // subtract the offset of that entire row as front-face relief.
            f -= (hi - plane).clamp(0., radius * 0.42) * slab * (1. - peak * peak * conf);
            f -= (0.45 - d).max(0.) * 0.055 * mass * conf;
            f = (f + detail).min(hi).max(center + mass * 0.35);
            z = z.max(lo);
        } else {
            // Shallow relief on extrusions, freer displacement on rounded
            // forms. Narrow projections keep their own thickness.
            let extent = (spans[y] / 0.85).clamp(0.14, 1.);
            let shift = mass * (1. - extent) * slab;
            let delta = d * conf;
            f += delta * (0.20 * mass * (1. - slab) + 0.036) + detail - shift * 0.65;
            z += delta * 0.048 * (1. - slab) + shift;
        }
        // Compact silhouette projections should not extrude all the way
        // through a slab. Keep the mid-plane of narrow attachments stable.
        let taper = slab * (1. - columns[i % w] * 3.).max(0.) * 0.85;
        f += (center - f) * taper;
        z += (center - z) * taper;
        front[i] = f * thickness;
        rear[i] = z * thickness;
    }
    if let Some(details) = detail_map {
        planar::apply_surface(
            &planes,
            &inside,
            &dep,
            &distance,
            &details,
            w,
            h,
            shape.planar,
            shape.depth,
            thickness,
            &mut front,
            &mut rear,
        );
    }
    if let Some(prior) = field {
        prior.guide(&inside, w, h, thickness, &mut front, &mut rear, &mut shape);
        if limit > 128 && side.is_none() {
            if let Some((mut mesh, gaps)) = prior
                .lateral(&shape)
                .and_then(|p| hull::separated_hull(img, mask, &p, &shape, thickness))
            {
                shape.evidence["depth_width_ratio"] = json!(shape.depth * thickness);
                shape.evidence["section"] = json!({"separated_rows":gaps,"provenance":"inferred"});
                shape.evidence["volume_model"] = json!("inferred_sections");
                shape.evidence["appearance"] = appearance::finish(&mut mesh);
                return Ok((mesh, shape.evidence));
            }
        }
    }
    // Smooth in the interior only. Zero-valued samples outside the subject
    // would bevel both faces all the way to the midplane.
    let smooth = |v: &mut Vec<f32>, n| {
        let mut next = v.clone();
        for _ in 0..n {
            for i in w + 1..w * (h - 1) - 1 {
                if !inside[i] {
                    continue;
                }
                let mut val = v[i] * 3.;
                let mut taps = 3.;
                for j in [i - 1, i + 1, i - w, i + w] {
                    if inside[j] {
                        val += v[j];
                        taps += 1.;
                    }
                }
                next[i] = val / taps;
            }
            std::mem::swap(v, &mut next);
        }
    };
    smooth(&mut front, if slab > 0.75 { 2 } else { 9 });
    smooth(&mut rear, if slab > 0.75 { 2 } else { 14 });
    let mut mesh = Mesh {
        name: "Subject",
        fabric: atlas(img, mask, [l, t, r, b]),
        ..Default::default()
    };
    let mut map = vec![[0u32; 2]; w * h];
    for y in 1..h {
        for x in 1..w {
            let index = y * w + x;
            let adjacent = [index - w - 1, index - w, index - 1, index];
            let n = adjacent.iter().filter(|&&i| inside[i]).count();
            if n == 0 {
                continue;
            }
            let mut u = 0.;
            let mut v = 0.;
            for &i in &adjacent {
                if inside[i] {
                    let (s, t) = px(i % w, i / w);
                    u += s;
                    v += t;
                }
            }
            u = u / n as f32;
            v = v / n as f32;
            let u = u * 0.34 + (x as f32 - 2.) * span / (w - 4) as f32 * 0.66;
            let v = v * 0.34 + (y as f32 - 2.) * (b - t) as f32 / (h - 4) as f32 * 0.66;
            let edge = if n == 4 { 1. } else { 0.31 + 0.67 * slab };
            let f = adjacent.iter().map(|&i| front[i]).sum::<f32>() * edge / n as f32;
            let z = adjacent.iter().map(|&i| rear[i]).sum::<f32>() * edge / n as f32;
            let center = (f + z) * 0.5;
            let rad = ((f - z) * 0.5).max(unit * 0.38);
            for side in 0..2 {
                map[index][side] = mesh.point(
                    Vec3::new(
                        u / span - 0.5,
                        aspect * 0.5 - v / span,
                        center + if side == 0 { rad } else { -rad },
                    ),
                    [
                        (u + 8.) / (2. * (span + 16.)) + 0.5 * side as f32,
                        (v + 8.) / ((b - t) as f32 + 16.),
                    ],
                );
            }
        }
    }
    for i in w..w * (h - 1) {
        if inside[i] {
            let corners = [i, i + w, i + w + 1, i + 1];
            let [a, b, c, d] = corners.map(|j| map[j][0]);
            mesh.idx.extend([a, b, c, a, c, d]);
            let [a, b, c, d] = corners.map(|j| map[j][1]);
            mesh.idx.extend([a, c, b, a, d, c]);
            for (j, nb) in [i - 1, i + w, i + 1, i - w].into_iter().enumerate() {
                if !inside[nb] {
                    let [a, b] = map[corners[j]];
                    let [c, d] = map[corners[(j + 1) % 4]];
                    let base = mesh.idx.len() as u32;
                    mesh.rim.extend([base + 1, base + 2, base + 4]);
                    mesh.idx.extend([a, b, d, a, d, c])
                }
            }
        }
    }
    // Relax the silhouette along the boundary graph. Both faces share
    // every boundary sample, so smoothing cannot open a crack in the rim.
    let mut edges = vec![Vec::<usize>::new(); mesh.xyz.len() / 2];
    for k in 0..mesh.rim.len() / 3 {
        let slot = mesh.rim[k * 3] as usize - 1;
        let a = mesh.idx[slot] as usize / 2;
        let b = mesh.idx[slot + 5] as usize / 2;
        edges[a].push(b);
        edges[b].push(a);
    }
    for _ in 0..if slab > 0.7 { 2 } else { 5 } {
        let old = mesh.xyz.clone();
        for (k, near) in edges.iter().enumerate() {
            if let &[a, b] = near.as_slice() {
                for j in 0..2 {
                    let idx = k * 2 + j;
                    let pos = old[idx] * 0.48 + (old[a * 2 + j] + old[b * 2 + j]) * 0.26;
                    mesh.xyz[idx] = pos;
                }
            }
        }
    }
    // Fair the sampled rim in its local tangent plane. Grid diagonals
    // otherwise produce a staircase of lighting bands on curved surfaces.
    if slab < 0.75 {
        for _ in 0..3 {
            let old = mesh.xyz.clone();
            for (k, adj) in edges.iter().enumerate() {
                if let &[a, b] = adj.as_slice() {
                    for side in 0..2 {
                        let p = k * 2 + side;
                        mesh.xyz[p].z =
                            old[p].z * 0.4 + (old[a * 2 + side].z + old[b * 2 + side].z) * 0.3;
                    }
                }
            }
        }
    }
    guard_projection(&mut mesh, &map, &inside, w, unit, aspect / (h - 4) as f32);
    // Match an optional measured width exactly, including after contour smoothing.
    let min = mesh.xyz.iter().map(|p| p.x).fold(f32::INFINITY, f32::min);
    let max = mesh
        .xyz
        .iter()
        .map(|p| p.x)
        .fold(f32::NEG_INFINITY, f32::max);
    ensure!(max > min, "No volume in subject");
    for p in &mut mesh.xyz {
        p.x = (p.x - min) / (max - min) - 0.5;
    }
    let mut limits = [f32::INFINITY, f32::NEG_INFINITY];
    for p in &mesh.xyz {
        limits[0] = limits[0].min(p.z);
        limits[1] = limits[1].max(p.z);
    }
    // Smoothing may shorten the ends of slanted or tapering profiles.
    // Preserve the registered extent. Keep inferred geometry bounded and
    // avoid magnifying the noise on extremely thin unsupported outlines.
    let got = limits[1] - limits[0];
    let goal = shape.depth * thickness;
    if got > 1e-6 && goal > 0. {
        let gain = if shape.registered {
            (goal / got).clamp(0.8, 1.3)
        } else {
            (goal / got).clamp(0.72, 1.45)
        };
        for p in &mut mesh.xyz {
            p.z *= gain;
        }
        limits[0] *= gain;
        limits[1] *= gain;
    }
    shape.evidence["depth_width_ratio"] = json!(limits[1] - limits[0]);
    if shape.registered {
        if let Some(side) = side {
            appearance::attach_profile(&mut mesh, side, limits)?;
        }
    }
    if limit > 128 {
        shape.evidence["appearance"] = appearance::finish(&mut mesh);
        shape.evidence["appearance"]["wall"] = appearance::bake_rim(&mut mesh);
    }
    Ok((mesh, shape.evidence))
}

