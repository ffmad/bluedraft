//! When multiple objects share a cluttered backdrop, look for one compact
//! chromatic region consistently isolated inside the putative foreground.
//! A tap always wins. Colour only proposes a region; its centre rays,
//! scale, and improved edge agreement must corroborate it over the arc.
use super::{foreground::quality, Intrinsics, Region, Sample};
use image::GrayImage;
use std::f32::consts::TAU;

const N: usize = 12;
fn direction(i: usize) -> [f32; 2] {
    let (s, c) = (i as f32 * TAU / N as f32).sin_cos();
    [c, s]
}
fn chroma([r, g, b]: [u8; 3]) -> [f32; 2] {
    [
        r as f32 - 0.5 * (g as f32 + b as f32),
        0.8660254 * (g as f32 - b as f32),
    ]
}
fn dot(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}
fn matches(d: [f32; 2], v: [f32; 2]) -> bool {
    let mag = dot(v, v);
    let proj = dot(d, v);
    mag > 55. * 55. && proj > 0. && proj * proj > 0.75 * mag
}
fn palette(s: &Sample) -> [usize; N] {
    let mut counts = [[0usize; 2]; N];
    let dirs: [_; N] = std::array::from_fn(direction);
    let mask = s.mask.as_raw();
    for (i, &p) in
        s.fr.rgb
            .as_raw()
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .step_by(5)
    {
        let v = chroma(p);
        if dot(v, v) < 55. * 55. {
            continue;
        }
        for (j, &d) in dirs.iter().enumerate() {
            if matches(d, v) {
                counts[j][usize::from(mask[i] >= 128)] += 1;
            }
        }
    }
    counts.map(|[b, f]| {
        if f > mask.len() / 1000 && b * 12 < f {
            f
        } else {
            0
        }
    })
}

fn envelope(s: &Sample, dir: [f32; 2]) -> Option<GrayImage> {
    let w = s.mask.width() as usize;
    let raw = s.mask.as_raw();
    let xy = |i: usize| [(i % w) as f32, (i / w) as f32];
    let rgb = s.fr.rgb.as_raw().as_chunks::<3>().0;
    let mut pts = Vec::new();
    let mut area = 0;
    for (i, &p) in rgb.iter().enumerate() {
        if raw[i] < 128 {
            continue;
        }
        area += 1;
        if matches(dir, chroma(p)) {
            pts.push(xy(i));
        }
    }
    if pts.len() < raw.len() / 320 || pts.len() * 4 > area {
        return None;
    }
    let center = pts
        .iter()
        .fold([0.; 2], |[x, y], p| [x + p[0], y + p[1]])
        .map(|c| c / pts.len() as f32);
    let var = pts
        .iter()
        .map(|p| (p[0] - center[0]).powi(2) + (p[1] - center[1]).powi(2))
        .sum::<f32>()
        / pts.len() as f32;
    if var > area as f32 * 0.08 {
        return None;
    }
    // Quantiles in multiple directions bound the patch without axis bias.
    // Permit an adjacent trim of different colour up to the nearest edge.
    let spread = var.sqrt();
    let mut vals = Vec::with_capacity(pts.len());
    let bounds: [_; N] = std::array::from_fn(|j| {
        let d = direction(j);
        vals.clear();
        vals.extend(pts.iter().map(|&p| dot(d, p)));
        (
            d,
            *vals
                .select_nth_unstable_by(pts.len() * 99 / 100, f32::total_cmp)
                .1,
        )
    });
    let mut out = GrayImage::new(w as u32, s.mask.height());
    // Infer polarity from local luminance, not a fixed material colour.
    let mean = pts
        .iter()
        .map(|p| s.fr.gray.as_raw()[p[1] as usize * w + p[0] as usize] as f32)
        .sum::<f32>()
        / pts.len() as f32;
    let mut count = 0;
    for (i, v) in out.as_mut().iter_mut().enumerate() {
        if raw[i] < 128 {
            continue;
        }
        let p = xy(i);
        if (p[0] - center[0]).abs() > spread * 3. || (p[1] - center[1]).abs() > spread * 3. {
            continue;
        }
        let excess = bounds
            .iter()
            .map(|&(d, c)| dot(d, p) - c)
            .fold(f32::NEG_INFINITY, f32::max);
        let l = s.fr.gray.as_raw()[i] as f32;
        let related = matches(dir, chroma(rgb[i])) || (l - 128.) * (mean - 128.) > 0.;
        if excess < 0.03 * spread || (excess < 0.38 * spread && related) {
            *v = 255;
            count += 1;
        }
    }
    if count < raw.len() / 60 || count * 2 > area || pts.len() * 12 < count {
        return None;
    }
    super::foreground::refit(
        &s.fr.rgb,
        &out,
        center,
        (count as f32 / std::f32::consts::PI).sqrt(),
    )
}

pub(super) fn propose(
    samples: &[&Sample],
    k: &Intrinsics,
    qualities: &[quality::MaskQuality],
) -> Option<(Vec<GrayImage>, Region)> {
    if samples.len() < 6
        || qualities
            .iter()
            .filter(|q| q.flat_cut > 0.05 && q.stable_fraction < 0.45)
            .count()
            * 3
            < samples.len() * 2
    {
        return None;
    }
    let mut weight = [0usize; N];
    let mut votes = [0usize; N];
    for s in samples {
        for (i, x) in palette(s).iter().enumerate() {
            weight[i] += *x;
            votes[i] += usize::from(*x > 0);
        }
    }
    let j = (0..N).max_by_key(|&i| (votes[i], weight[i]))?;
    if votes[j] * 4 < samples.len() * 3
        || (0..N)
            .any(|i| i.abs_diff(j) > 1 && i.abs_diff(j) < N - 1 && votes[i] * 2 >= samples.len())
    {
        return None;
    }
    let mut masks = vec![None; samples.len()];
    let chunk = samples.len().div_ceil(super::super::workers(6));
    std::thread::scope(|scope| {
        for (input, output) in samples.chunks(chunk).zip(masks.chunks_mut(chunk)) {
            scope.spawn(move || {
                for (s, m) in input.iter().zip(output) {
                    *m = envelope(s, direction(j));
                }
            });
        }
    });
    let masks = masks.into_iter().collect::<Option<Vec<_>>>()?;
    let better = samples
        .iter()
        .zip(&masks)
        .zip(qualities)
        .filter(|((s, m), q)| quality::measure(&s.fr.rgb, m).flat_cut < q.flat_cut * 0.8)
        .count();
    if better * 3 < 2 * samples.len() {
        return None;
    }
    let mut views = samples
        .iter()
        .zip(&masks)
        .map(|(s, m)| Sample::new(s.fr, m, s.pose, k))
        .collect::<Option<Vec<_>>>()?;
    let region = Region::estimate(&mut views, k.fx)?;
    if views.len() != samples.len() {
        return None;
    }
    // A clutter edge may be strong in one projection. Reject protrusions
    // with no consistent depth in the other keyframes.
    let refs: Vec<_> = views.iter().collect();
    let mut cleaned = masks.clone();
    super::feedback::trim(&refs, &region, &mut cleaned);
    Some((cleaned, region))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hue_votes_rotate_and_a_neutral_patch_cannot_anchor() {
        for j in 0..N {
            assert!(!matches(direction(j), chroma([154; 3])));
        }
        for (index, pixel) in [(0, [220, 30, 30]), (4, [30, 220, 30]), (8, [30, 30, 220])] {
            assert!(matches(direction(index), chroma(pixel)));
            assert!(!matches(direction((index + 6) % N), chroma(pixel)));
        }
    }
}
