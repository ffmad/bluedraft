//! Verify rendered *GLB* silhouettes at the recorded times. Do not infer the
//! opening again from the fitted strokes. CPU projection works on baked groups,
//! including hierarchy transforms and the actual animation channel values.
use super::audit::Audit;
use crate::{
    mesh::{meshes_from_scene, TriMesh},
    sample::{AnimatedGlb, Sampler},
};
use anyhow::{ensure, Context, Result};
use bluedraft_spatial::{series::Motion, Observations};
use glam::DVec2 as P;
use serde_json::{json, Value};
use std::path::Path;

fn sampler<'a>(bytes: &'a [u8], m: &Motion) -> Result<Sampler<'a>> {
    let scene = AnimatedGlb::parse(bytes)?;
    let clip = scene
        .clips()
        .into_iter()
        .find(|v| v.name.as_deref() == Some("seq_reveal"))
        .context("tracked motion clip missing")?;
    ensure!(
        clip.channels >= 2 && clip.duration_s as f64 + 0.002 >= m.duration_ms as f64 / 1000.,
        "incomplete motion clip"
    );
    scene.into_sampler(clip.index)
}
pub(super) fn pose(player: &mut Sampler<'_>, ms: u64) -> Result<Vec<TriMesh>> {
    let mut data = vec![];
    player.write_pose(ms as f64 / 1000., &mut data)?;
    let posed = gltf::Gltf::from_slice(&data)?;
    Ok(meshes_from_scene(
        &posed.document,
        &[gltf::buffer::Data(posed.blob.context("missing binary")?)],
        1.,
    ))
}
fn mask(m: &Motion, meshes: &[TriMesh], span: f64) -> Result<Vec<bool>> {
    let (w, h) = m.axes();
    ensure!(span > 0. && span.is_finite(), "invalid span");
    let (_, _, extent) = m.origin_span();
    let mut occupied = vec![false; w * h];
    let mut work = 0usize;
    for mesh in meshes {
        let projected: Vec<_> = mesh
            .verts
            .iter()
            .map(|v| {
                let [x, y] = m.raster(v.x * extent / span, v.y * extent / span);
                ensure!(
                    x.is_finite() && y.is_finite(),
                    "camera projection outside valid range"
                );
                Ok(P::new(x, y))
            })
            .collect::<Result<Vec<_>>>()?;
        for tri in &mesh.tris {
            let [a, b, c] = tri.map(|i| projected[i]);
            let d = (b - a).perp_dot(c - a);
            if d.abs() < 1e-8 {
                continue;
            }
            let lo = a
                .min(b)
                .min(c)
                .floor()
                .max(P::ZERO)
                .min(P::new(w as f64, h as f64));
            let hi = a
                .max(b)
                .max(c)
                .ceil()
                .min(P::new(w as f64, h as f64))
                .max(lo);
            work += ((hi.x - lo.x) * (hi.y - lo.y)) as usize;
            ensure!(work < 100_000_000, "projection budget exceeded");
            for y in lo.y as usize..hi.y as usize {
                for x in lo.x as usize..hi.x as usize {
                    if occupied[y * w + x] {
                        continue;
                    }
                    let q = P::new(x as f64 + 0.5, y as f64 + 0.5) - a;
                    let u = q.perp_dot(c - a) / d;
                    let v = (b - a).perp_dot(q) / d;
                    if u >= -1e-6 && v >= -1e-6 && u + v <= 1.000001 {
                        occupied[y * w + x] = true
                    }
                }
            }
        }
    }
    Ok(occupied)
}
fn sides(bounds: [f64; 6], y: f64) -> (f64, f64) {
    let [t, b, l, r, u, v] = bounds;
    let f = (y - t) / (b - t);
    (l + (u - l) * f, r + (v - r) * f)
}
pub(super) fn structural(
    m: &Motion,
    glb: &Path,
    rest: &[TriMesh],
    span: f64,
    out: &mut Audit,
) -> Result<()> {
    let (w, _) = m.axes();
    let [a, b, ..] = m.aperture;
    let [top, ..] = m.boundary;
    let closed = mask(m, rest, span)?;
    let open = if m.animate {
        let bytes = std::fs::read(glb)?;
        let mut s = sampler(&bytes, m)?;
        Some(mask(m, &pose(&mut s, m.duration_ms)?, span)?)
    } else {
        None
    };
    let mut check = |ok: bool, gap: bool| {
        if gap {
            out.open_checks += 1;
            out.blocked += usize::from(!ok)
        } else {
            out.expected_samples += 1;
            out.missing_samples += usize::from(!ok)
        }
    };
    for j in 1..32 {
        let y = (a + (b - a) * j as f64 / 32.).floor() + 0.5;
        let (p, q) = sides(m.boundary, y);
        let (l, r) = sides(m.aperture, y);
        let mid = m.midpoint(y);
        let hit = |field: &[bool], x: f64| field[y as usize * w + (x as usize).min(w - 1)];
        for x in [
            (p + l) * 0.5,
            (q + r) * 0.5,
            (l + mid) * 0.5,
            (mid + r) * 0.5,
        ] {
            check(hit(&closed, x), false);
        }
        if let Some(open) = &open {
            let width = m.travel * (1. + m.perspective * (y - (a + b) * 0.5));
            let end_shift = m
                .samples
                .iter()
                .rev()
                .find(|s| s.accepted)
                .and_then(|s| s.drift)
                .unwrap_or_default();
            let mid = mid + end_shift * width / m.travel;
            let left = (mid - width).max(l);
            let right = (mid + width).min(r);
            for k in 1..10 {
                check(!hit(open, left + (right - left) * k as f64 / 10.), true)
            }
            for x in [(p + l) * 0.5, (q + r) * 0.5] {
                check(hit(open, x), false)
            }
        }
    }
    let (l, r) = sides(m.boundary, (top + a) * 0.5);
    for i in 1..16 {
        let x = (l + (r - l) * i as f64 / 16.) as usize;
        check(closed[((top + a) * 0.5) as usize * w + x], false)
    }
    Ok(())
}

/// Decode held-out exposures independently. Compare the complete silhouette of
/// the projected opening to raw contrast, counting foreground occlusions, bloom
/// and compression errors in the union. Also test outer contour support.
pub(super) fn compare(
    m: &Motion,
    obs: &Observations,
    span: f64,
    glb: &Path,
    path: &Path,
) -> Result<Value> {
    let (other, images) = bluedraft_spatial::intake::rasters(path, crate::digest::sha256_hex)?;
    ensure!(
        m.animate && images.len() >= 2,
        "use at least two timed verification images and an animated export"
    );
    let bytes = std::fs::read(glb)?;
    let mut s = sampler(&bytes, m)?;
    let mut seen = std::collections::BTreeSet::new();
    let (w, h) = m.axes();
    let [top, bottom, ..] = m.boundary;
    let [a, z, ..] = m.aperture;
    ensure!(
        other.frames.windows(2).all(|v| v[0].time_ms < v[1].time_ms),
        "verification timestamps must strictly increase"
    );
    let mut views = vec![];
    let (mut intersection, mut union, mut hit, mut tested) = (0, 0, 0, 0);
    let mut visible = 0;
    let mut accurate = 0;
    for (frame, image) in other.frames.iter().zip(images) {
        let ms = frame
            .time_ms
            .context("held-out RGB frames need timestamps")?;
        ensure!(
            frame.size == m.size && ms <= m.duration_ms,
            "held-out dimensions or timestamp outside capture"
        );
        ensure!(
            seen.insert(frame.digest.clone())
                && !obs
                    .frames
                    .iter()
                    .any(|f| f.digest == frame.digest || f.time_ms == Some(ms)),
            "verification view overlaps a fitting sample or repeated exposure"
        );
        let model = mask(m, &pose(&mut s, ms)?, span)?;
        let sample = |x: usize, y: usize| {
            image.as_raw()[if m.transpose { x * h + y } else { y * w + x }] as f64
        };
        let mut common = 0;
        let mut all = 0;
        let mut predicted = 0;
        let mut outer = 0;
        let mut count = 0;
        let radius = (w.min(h) / 80).clamp(2, 6);
        // Independent exterior check along the actual exported silhouette.
        for y in top.ceil() as usize + 1..(bottom as usize).saturating_sub(1) {
            let row = &model[y * w..(y + 1) * w];
            for x in [row.iter().position(|b| *b), row.iter().rposition(|b| *b)] {
                count += 1;
                if let Some(x) = x {
                    if x >= radius
                        && x + radius < w
                        && (sample(x - radius, y) - sample(x + radius, y)).abs() >= 8.
                    {
                        outer += 1
                    }
                }
            }
        }
        // Estimate exposure afresh on this image. Compare stationary flanks
        // with the inner region; polarity can invert during a flash.
        let mut field = Vec::new();
        let mut surround = Vec::new();
        for y in a as usize..z as usize {
            let (p, q) = sides(m.boundary, y as f64 + 0.5);
            let (l, r) = sides(m.aperture, y as f64 + 0.5);
            for x in p.ceil() as usize..(q.floor() as usize).min(w) {
                if (x as f64) < l || (x as f64) > r {
                    surround.push(sample(x, y))
                } else {
                    field.push(sample(x, y))
                }
            }
        }
        ensure!(
            !field.is_empty() && !surround.is_empty(),
            "no independent contrast"
        );
        let mid = surround.len() / 2;
        let reference = *surround.select_nth_unstable_by(mid, f64::total_cmp).1;
        // Estimate two classes from all the pixels inside the projected aperture.
        // The class closest to the flanks is the opaque surface.
        let mut hist = [0usize; 256];
        for &v in &field {
            hist[v as usize] += 1
        }
        let sum = field.iter().sum::<f64>();
        let (mut count_lo, mut sum_lo) = (0usize, 0.);
        let mut best = None;
        for (v, n) in hist.iter().enumerate() {
            count_lo += n;
            sum_lo += v as f64 * (*n as f64);
            if count_lo == 0 || count_lo == field.len() {
                continue;
            }
            let lo = sum_lo / count_lo as f64;
            let hi = (sum - sum_lo) / (field.len() - count_lo) as f64;
            let between = count_lo as f64 * (field.len() - count_lo) as f64 * (hi - lo).powi(2);
            if best.is_none_or(|(q, _)| between > q) {
                best = Some((between, (lo + hi) * 0.5))
            }
        }
        let mut cut = best
            .context("no distinct foreground and background in verification image")?
            .1;
        let bright = reference < cut;
        // Otsu can separate glints or shadows from the other two classes in
        // an overexposed shot. Use the outer flanks as a reference and locate
        // the most persistent contrasting mode away from them. This uses no
        // projected moving pixels, training luma, or animation timing.
        let contrast = (reference - cut).abs();
        let mode = (4usize..252)
            .filter(|&i| {
                let d = if bright {
                    i as f64 - reference
                } else {
                    reference - i as f64
                };
                d >= (contrast * 0.50).max(14.)
            })
            .max_by_key(|&i| hist[i - 4..=i + 4].iter().sum::<usize>());
        if let Some(i) = mode {
            let support = hist[i - 4..=i + 4].iter().sum::<usize>();
            let distance = (i as f64 - reference).abs();
            if support * 25 >= field.len() && distance < contrast {
                cut = (reference + i as f64) * 0.5;
            }
        }
        for y in a as usize..z as usize {
            let (l, r) = sides(m.aperture, y as f64 + 0.5);
            for x in l.ceil() as usize..(r.floor() as usize).min(w) {
                let gap = !model[y * w + x];
                let exposed = (sample(x, y) > cut) == bright;
                predicted += usize::from(gap);
                all += usize::from(gap || exposed);
                common += usize::from(gap && exposed);
            }
        }
        let iou = common as f64 / all.max(1) as f64;
        let support = outer as f64 / count.max(1) as f64;
        intersection += common;
        union += all;
        hit += outer;
        tested += count;
        if predicted > 0 {
            visible += 1
        }
        if iou >= 0.60 && support >= 0.60 {
            accurate += 1
        }
        views.push(json!({"time_ms":ms,"luma_boundary":cut,"bright":bright,"opening_iou":iou,"projected_open_px":predicted,"observed_contrast_px":all+common-predicted,"outer_edge_support":support}));
    }
    let iou = intersection as f64 / union.max(1) as f64;
    let edges = hit as f64 / tested.max(1) as f64;
    let passed = visible >= 2 && iou >= 0.75 && edges >= 0.70 && accurate * 3 >= views.len() * 2;
    Ok(
        json!({"method":"held_out_rgb_projection","passed":passed,"views":views,"pooled_opening_iou":iou,"outer_edge_support":edges,"passing_views":accurate,"training_luma":m.threshold}),
    )
}
