use super::median;
use crate::analyze::lines;
use anyhow::{ensure, Context, Result};
use image::GrayImage;

type Bounds = [f64; 6];

/// Stationary contours enclosing the change. Lookup uses line support and
/// adjacency only, no subject names or reference-space coordinates.
pub(super) fn outlines(
    images: &[GrayImage],
    keep: &[bool],
    c: f64,
    t: usize,
    b: usize,
    span: f64,
) -> Result<(Bounds, Bounds)> {
    let first = &images[0];
    let (w, h) = (first.width() as f64, first.height() as f64);
    let height = (b - t) as f64;
    let segs: Vec<_> = lines::candidates(first)
        .into_iter()
        .map(|p| {
            let [x, y] = p.start_px.map(f64::from);
            let [u, v] = p.end_px.map(f64::from);
            [x, y, u, v, p.support]
        })
        .collect();
    let mut bars: Vec<_> = segs
        .iter()
        .copied()
        .filter(|[x, y, u, v, _]| {
            (x - u).abs() > span * 0.36 && (y - v).abs() <= 0.1 * (x - u).abs()
        })
        .collect();
    // A separating seam can divide a horizontal support into two short
    // collinear edges. Recover the complete span when both ends survive.
    let pieces = bars.len();
    for i in 0..pieces {
        let [x, y, u, v, w] = bars[i];
        let (lo, hi) = (x.min(u), x.max(u));
        if hi > c + 0.18 * span || hi < c - 0.18 * span {
            continue;
        }
        for j in 0..pieces {
            let [a, b, p, q, s] = bars[j];
            let gap = a.min(p) - hi;
            if (0.0..=0.19 * span).contains(&gap)
                && (y + v - b - q).abs() < 3.0
                && a.max(p) > c + span * 0.20
            {
                bars.push([lo, (y + v) * 0.5, a.max(p), (b + q) * 0.5, w.min(s)]);
            }
        }
    }
    bars.retain(|[x, _, u, ..]| x.min(*u) < c - span * 0.12 && x.max(*u) > c + span * 0.12);
    let outer = bars
        .iter()
        .filter(|p| p[1] < t as f64 && p[1] > 1. && (p[0] - p[2]).abs() > span * 0.69)
        .max_by(|a, b| ((a[0] - a[2]).abs() * a[4]).total_cmp(&((b[0] - b[2]).abs() * b[4])))
        .context("missing outer bound")?;
    let top = ((outer[1] + outer[3]) * 0.5).round();
    let cap = bars
        .iter()
        .filter(|p| p[1] > top + height * 0.02 && (p[1] - t as f64).abs() < height * 0.19)
        .min_by(|a, b| (a[1] - t as f64).abs().total_cmp(&(b[1] - t as f64).abs()));
    let a = cap.map_or(t as f64, |p| ((p[1] + p[3]) * 0.5).round());
    ensure!(a > top + 1. && a + 10. < b as f64, "unresolved surround");
    let mut left = vec![];
    let mut right = vec![];
    // Follow observed tangents. Never attach an image border to a diagonal.
    for side in [-1., 1.] {
        let refx = |p: &[f64; 5]| {
            if side < 0. {
                p[0].min(p[2])
            } else {
                p[0].max(p[2])
            }
        };
        let origin = refx(outer);
        let line = |yr: f64, xr: f64, min: f64| -> Option<(f64, f64)> {
            let mut best = None;
            for &[x, y, u, v, support] in &segs {
                let len = (v - y).abs();
                if len < min || (x - u).abs() > len * 0.85 || x.min(u) <= 1. || x.max(u) >= w - 2. {
                    continue;
                }
                let slope = (u - x) / (v - y);
                let at = x + (yr - y) * slope;
                let dx = (at - xr).abs();
                let gap = (y.min(v) - yr).max(yr - y.max(v)).max(0.);
                if dx > span * 0.08 + 2. || gap > height * 0.19 {
                    continue;
                }
                let q = support * len / (1. + dx * 0.4 + gap * 0.1);
                if best.is_none_or(|(s, _, _)| q > s) {
                    best = Some((q, at, slope))
                }
            }
            best.map(|(_, x, s)| (x, s))
        };
        let (x, slope) = line(top, origin, height * 0.31).context("missing exterior side")?;
        let y = b as f64;
        let base = (x + slope * (y - top)).clamp(0., w);
        // Check a fixed edge in multiple frames, excluding flashes.
        let stable = images
            .iter()
            .zip(keep)
            .filter(|(_, ok)| **ok)
            .filter(|(im, _)| {
                let hits = (1..16)
                    .filter(|&i| {
                        let v = (top + (y - top) * i as f64 / 16.).round().min(h - 1.) as u32;
                        let u = (x + slope * (v as f64 - top)).round().clamp(3., w - 4.) as u32;
                        im[(u - 3, v)][0].abs_diff(im[(u + 3, v)][0]) >= 9
                    })
                    .count();
                hits >= 7
            })
            .count();
        ensure!(
            stable * 2 >= keep.iter().filter(|f| **f).count(),
            "camera or exterior moved"
        );
        let (at, rate) = if let Some(p) = cap {
            let corner = refx(p);
            let (_, s) = line(a, corner, height * 0.16).unwrap_or((corner, 0.));
            (corner, s)
        } else {
            (c + side * span * 0.5, 0.)
        };
        let far = at + rate * (y - a);
        let item = vec![x.clamp(0., w), base, at, far];
        if side < 0. {
            left = item
        } else {
            right = item
        }
    }
    // A low-contrast side may only be visible on one side. Extend its
    // direction symmetrically if its opposite has no measured continuation.
    let dl = left[2] - left[3];
    let dr = right[3] - right[2];
    if dl.abs() < 1. && dr.abs() >= 1. {
        left[3] = left[2] - dr
    }
    if dr.abs() < 1. && dl.abs() >= 1. {
        right[3] = right[2] + dl
    }
    let z = b as f64;
    ensure!(
        left[0] < left[2] - 2.
            && right[0] > right[2] + 2.
            && left[3] > left[1] + 2.
            && right[3] < right[1] - 2.,
        "inconsistent contours"
    );
    Ok((
        [top, z, left[0], right[0], left[1], right[1]],
        [a, z, left[2], right[2], left[3], right[3]],
    ))
}

/// Quantize only persistent plateaus. A smooth or noisy offset keeps a plain seam.
pub(super) fn steps(values: &[f64], top: usize, center: f64, span: f64) -> Vec<[f64; 2]> {
    let plain = vec![[(top + values.len()) as f64, center]];
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let lo = sorted[sorted.len() / 5];
    let hi = sorted[sorted.len() * 4 / 5];
    if hi - lo < (0.018 * span).max(1.75) {
        return plain;
    }
    let min_len = (values.len() / 48).max(3);
    let mut ends = vec![];
    let mut prev = None;
    let mut start = 0;
    for i in 1..=values.len() {
        if i < values.len() && (values[i] < (lo + hi) * 0.5) == (values[start] < (lo + hi) * 0.5) {
            continue;
        }
        if i - start >= min_len {
            let mid = median(values[start..i].to_vec());
            if (mid - center).abs() > (hi - lo) * 0.18 {
                let upper = mid > center;
                if let Some((side, stop)) = prev {
                    if side != upper {
                        ends.push([
                            ((start + stop) / 2 + top) as f64,
                            if side { hi } else { lo },
                        ])
                    }
                }
                prev = Some((upper, i));
            }
        }
        start = i
    }
    if ends.len() < 2 || ends.len() > 58 {
        return plain;
    }
    let end = (top + values.len()) as f64;
    ends.push([end, if prev.unwrap().0 { hi } else { lo }]);
    ends
}
// Paired normalized contrast islands on opposite surfaces. Require coherent
// support across many rows on BOTH sides. Endpoints describe local quadrilaterals,
// not holes or measured recesses.
pub(super) fn islands(im: &GrayImage, bounds: Bounds, c: f64) -> Vec<[f64; 6]> {
    let [a, b, l, r, u, v] = bounds;
    let w = ((r - l).min(v - u) * 0.55).round().clamp(16., 192.) as usize;
    let mut runs: Vec<Vec<(usize, usize, usize)>> = vec![];
    let radius = (w / 30).max(1);
    let point = |y: usize, k: usize| {
        let ratio = (y as f64 - a) / (b - a);
        let dx = (k as f64 + 0.5) / w as f64;
        let val = |start: f64, end: f64| {
            let x = c + dx * (start + (end - start) * ratio - c);
            im[(x.floor().clamp(0., im.width() as f64 - 1.) as u32, y as u32)][0] as f64
        };
        (val(l, u) + val(r, v)) / 2.
    };
    for y in (a as usize + 2)..(b as usize).saturating_sub(2) {
        let mut row: Vec<_> = (0..w)
            .map(|k| (point(y - 1, k) + point(y, k) * 2. + point(y + 1, k)) * 0.25)
            .collect();
        let mut ordered = row.clone();
        ordered.sort_by(f64::total_cmp);
        let level = ordered[w * 3 / 5];
        if level - ordered[w / 6] < 3.0 || level - ordered[w / 6] > 50. {
            continue;
        }
        let floor = level - ((level - ordered[w / 6]) * 0.55).max(3.5);
        row.push(255.);
        let mut x = w / 9;
        while x < w - radius {
            if row[x] >= floor {
                x += 1;
                continue;
            }
            let start = x;
            while x < w - radius && row[x] < floor {
                x += 1
            }
            if x - start < radius + 1 || x - start > w / 3 {
                continue;
            }
            let best = runs
                .iter_mut()
                .filter_map(|run| {
                    let &(t, p, q) = run.last()?;
                    let dist = (p + q).abs_diff(start + x);
                    (y > t
                        && y - t <= ((b - a) * 0.055).max(3.) as usize
                        && dist <= w / 6
                        && p < x
                        && q > start)
                        .then_some((dist, run))
                })
                .min_by_key(|p| p.0);
            let item = (y, start, x);
            if let Some((_, track)) = best {
                track.push(item)
            } else {
                runs.push(vec![item])
            }
        }
    }
    let mut out = vec![];
    for run in runs {
        let n = run.len();
        if n < ((b - a) * 0.074).max(6.) as usize {
            continue;
        }
        let band = (n / 4).max(2);
        let pair = |s: &[(usize, usize, usize)]| {
            [
                median(s.iter().map(|x| x.1 as f64).collect()) / w as f64,
                median(s.iter().map(|x| x.2 as f64).collect()) / w as f64,
            ]
        };
        let [x0, x1] = pair(&run[..band]);
        let [x2, x3] = pair(&run[n - band..]);
        let y0 = run[0].0 as f64;
        let y1 = run[n - 1].0 as f64;
        if x0.min(x2) < 0.16 || x1.max(x3) > 0.95 || x1 - x0 < 0.04 || x3 - x2 < 0.04 {
            continue;
        }
        if out.iter().any(|&[s, t, i, j, k, m]: &[f64; 6]| {
            y0 <= t + 1. && s <= y1 + 1. && x0.min(x2) < j.max(m) && i.min(k) < x1.max(x3)
        }) {
            continue;
        }
        out.push([y0, y1, x0, x1, x2, x3]);
        if out.len() == 24 {
            break;
        }
    }
    out
}
