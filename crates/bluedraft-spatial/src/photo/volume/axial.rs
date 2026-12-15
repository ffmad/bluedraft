//! Find a shared axis using disparity on both sides of each cross-section.
//! A single symmetric outline is insufficient. Off-axis appendages remain
//! part of the mesh, but never set the radius of the entire body.

#[derive(Clone, Copy, Default)]
struct Chord {
    radius: f32,
    amplitude: f32,
    quality: f32,
    balance: f32,
}

#[derive(Default)]
pub(super) struct Core {
    pub(super) axis: f32,
    pub(super) support: f32,
    pub(super) fraction: f32,
    pub(super) symmetry: f32,
    pub(super) profile: Vec<f32>,
}

fn chord(values: &[f32], bounds: &[(usize, usize)], x: usize, span: f32) -> Chord {
    let (left, right) = bounds[x];
    if left == 0 && right == 0 {
        return Chord::default();
    }
    let r = left.min(right) as f32 + 0.5;
    let mut out = Chord {
        radius: r,
        ..Default::default()
    };
    let w = (values.len() - 4) as f32;
    if r < (w * 0.065).max(4.0) {
        return out;
    }
    let centre = (left as f32 - right as f32).abs();
    out.balance = (1.0 - centre / (r * 0.21 + 2.)).max(0.);
    if r < (w * 0.125).max(7.) {
        return out;
    }
    // y = offset + scale * sqrt(1 - (x/r)^2) in relative inverse depth.
    // Fit one offset for each scanline, with robust cross-row consensus below.
    let (mut x1, mut y1, mut xx, mut yy, mut xy, mut n) = (0., 0., 0., 0., 0., 0.);
    let mut asym = 0.;
    for j in 0..=10 {
        let dx = (0.092 * j as f32 * r).round() as usize;
        let model = (1. - (dx as f32 / r).powi(2)).max(0.).sqrt();
        let (a, b) = (values[x - dx], values[x + dx]);
        asym += (a - b).abs();
        for value in [a, b] {
            let d = (value - values[x]) / span;
            x1 += model;
            y1 += d;
            xx += model * model;
            xy += model * d;
            yy += d * d;
            n += 1.;
        }
    }
    let vx = xx - x1 * x1 / n;
    let vy = yy - y1 * y1 / n;
    let cov = xy - x1 * y1 / n;
    let amplitude = cov / vx.max(1e-5);
    if amplitude < 0.23 || vy < 1e-4 {
        return out;
    }
    let r2 = (cov * cov / (vx * vy)).clamp(0., 1.);
    let imbalance = asym / (11. * span * amplitude);
    out.amplitude = amplitude / r;
    out.quality = ((r2 - 0.76) / 0.21).clamp(0., 1.)
        * (1. - imbalance * 4.5).clamp(0., 1.)
        * ((amplitude - 0.23) / 0.36).clamp(0., 1.);
    out
}

pub(super) fn estimate(depth: &[f32], mask: &[bool], w: usize, h: usize, span: f32) -> Core {
    let mut best = Core::default();
    if w < 24 || h < 20 || span <= 0.01 {
        return best;
    }
    let mut rows = Vec::with_capacity(h);
    let mut slopes = Vec::with_capacity(h);
    let mut merit = 0.0;
    let total = mask.iter().filter(|a| **a).count() as f32;
    let mut bounds = vec![(0usize, 0usize); mask.len()];
    for (m, b) in mask.chunks_exact(w).zip(bounds.chunks_exact_mut(w)) {
        let mut x = 0;
        while x < w {
            if !m[x] {
                x += 1;
                continue;
            }
            let first = x;
            while x < w && m[x] {
                x += 1;
            }
            for j in first..x {
                b[j] = (j - first, x - 1 - j);
            }
        }
    }
    let step = (w / 56).max(1);
    let mut search = (w / 5..=4 * w / 5).step_by(step).collect::<Vec<_>>();
    let initial = search.len();
    let mut idx = 0;
    while idx < search.len() {
        let x = search[idx];
        idx += 1;
        rows.clear();
        slopes.clear();
        let mut mirrored = 0.;
        for (d, m) in depth.chunks_exact(w).zip(bounds.chunks_exact(w)) {
            let c = chord(d, m, x, span);
            if c.quality > 0.12 {
                slopes.push(c.amplitude);
            }
            mirrored += c.balance;
            rows.push(c);
        }
        if slopes.len() < 3 && idx != initial {
            continue;
        }
        if slopes.len() >= 3 {
            let mid = slopes.len() / 2;
            let scale = *slopes.select_nth_unstable_by(mid, f32::total_cmp).1;
            let mut area = 0.;
            let mut signals = 0.;
            for c in &rows {
                let ratio = c.amplitude / scale;
                let similar = (1. - (ratio - 1.).abs() * 0.90).clamp(0., 1.);
                let score = similar * c.quality;
                area += score * 2. * c.radius;
                signals += score;
            }
            let support = signals / (h - 4) as f32;
            let fraction = area / total.max(1.);
            let symmetry = mirrored / (h - 4) as f32;
            let score = support + fraction + symmetry * 0.6;
            if score > merit {
                merit = score;
                best = Core {
                    axis: x as f32,
                    support,
                    fraction,
                    symmetry,
                    profile: rows.iter().map(|c| c.radius).collect(),
                };
            }
        }
        if idx == initial && step > 1 && merit > 0. {
            let x = best.axis as usize;
            search.extend((x - step + 1..x + step).filter(|&j| j != x));
        }
    }
    best
}

impl Core {
    pub(super) fn solve(
        depth: &[f32],
        mask: &[bool],
        w: usize,
        h: usize,
        span: f32,
    ) -> Option<Self> {
        let mut core = estimate(depth, mask, w, h, span);
        if core.support < 0.22 || core.fraction < 0.20 || core.symmetry < 0.21 {
            return None;
        }
        // Remove short spikes caused by appendages overlapping both sides
        // at the same height. Keep genuine end contours and recessed necks.
        let raw = core.profile.clone();
        let reach = (h / 11).max(3);
        let top = raw.iter().position(|&v| v > 0.)?;
        let bottom = raw.iter().rposition(|&v| v > 0.)?;
        // The normal shell fit already handles smooth compact shapes.
        // Replace it only for a distinct projecting branch or a hole which
        // would otherwise pull the axis sideways or inflate the back.
        let span = (w - 4) as f32;
        let mut branches = 0;
        let mut gaps = 0;
        let axis = core.axis as usize;
        for (y, row) in mask.chunks_exact(w).enumerate() {
            if raw[y] < span * 0.14 {
                continue;
            }
            let mut extension = false;
            let mut separated = false;
            for (dir, n) in [(-1, axis), (1, w - 1 - axis)] {
                let mut gap = 0;
                let mut far = 0;
                let mut secondary = 0;
                for j in (raw[y] as usize)..=n {
                    let match_pixel = row[(axis as isize + dir * j as isize) as usize];
                    if !match_pixel {
                        gap += 1;
                        continue;
                    }
                    if j as f32 > raw[y] + 0.105 * span {
                        far += 1;
                    }
                    if gap >= (w / 60).max(2) {
                        secondary += 1;
                    }
                }
                extension |= far >= (w / 35).max(2);
                separated |= secondary >= (w / 50).max(2);
            }
            branches += usize::from(extension);
            gaps += usize::from(separated);
        }
        // An asymmetric contour alone can just be a tapered or tilted body.
        // Require unsupported space between the secondary form and the axis.
        if branches < (h / 9).max(4) || gaps < (h / 20).max(3) {
            return None;
        }
        let mut radius = raw.clone();
        for y in top..=bottom {
            let r = raw[y];
            if r < 0.20 * w as f32 || y < top + reach || y + reach > bottom {
                continue;
            }
            let slope = 0.12;
            let boundary = |step: isize| {
                (1..=reach)
                    .map(|k| raw[(y as isize + step * k as isize) as usize] + slope * k as f32)
                    .fold(r, f32::min)
            };
            let cleaned = boundary(-1).max(boundary(1));
            radius[y] = cleaned.max(0.78 * r);
        }
        for y in top..=bottom {
            let taper = if radius[y] > w as f32 * 0.24 {
                (h / 22).clamp(3, 9)
            } else {
                2
            };
            let a = y.saturating_sub(taper).max(top);
            let b = (y + taper).min(bottom);
            let mut val = 0.;
            let mut den = 0.;
            for j in a..=b {
                let t = (taper + 1 - j.abs_diff(y)) as f32;
                val += t * radius[j];
                den += t;
            }
            core.profile[y] = (val / den).min(raw[y] + 0.25);
        }
        Some(core)
    }

    pub(super) fn radius(&self, x: usize, y: usize, half: f32, distance: f32) -> f32 {
        let d = x as f32 - self.axis;
        let body = (self.profile[y].powi(2) - d * d).max(0.).sqrt();
        // Approximate thin branches around their own local medial axes.
        // A compact smooth maximum avoids a seam where a branch joins.
        let branch = half.min(1.55 * distance + 0.5);
        let shoulder = ((d.abs() / self.profile[y].max(0.5) - 0.42) / 0.52).clamp(0., 1.);
        let branch = branch * shoulder * shoulder * (3. - 2. * shoulder);
        let radius = body.max(branch);
        let blend = (0.23 * radius).max(0.01);
        radius + 0.25 * (blend - (branch - body).abs()).max(0.).powi(2) / blend
    }
    pub(super) fn diameter(&self) -> f32 {
        2. * self.profile.iter().copied().fold(0., f32::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const W: usize = 121;
    const H: usize = 96;

    fn sample(branch: bool, surface: impl Fn(f32, f32) -> f32) -> (Vec<f32>, Vec<bool>) {
        let mut mask = vec![false; W * H];
        let mut depth = vec![0.; W * H];
        for y in 3..H - 3 {
            let r = 33. + 6. * (y as f32 * 0.03).cos();
            for x in 2..W - 2 {
                let i = y * W + x;
                let offset = x as f32 - 45.;
                if offset.abs() < r {
                    mask[i] = true;
                    depth[i] = 1.3 + surface(offset, r) + 0.001 * y as f32;
                } else if branch
                    && (18..64).contains(&y)
                    && x > 65
                    && x < 115
                    && (x >= 109 || !(24..58).contains(&y))
                {
                    mask[i] = true;
                    depth[i] = 1.32;
                } else if !branch && x > 45 && x < 98 && y < 38 && x < 88 - y / 4 {
                    mask[i] = true;
                    depth[i] = 1.31;
                }
            }
        }
        (depth, mask)
    }
    fn turn(x: f32, r: f32) -> f32 {
        (r * r - x * x).max(0.).sqrt() / 37.
    }

    #[test]
    fn asymmetric_attachment_does_not_define_body_radius() {
        let (d, m) = sample(true, turn);
        let c = Core::solve(&d, &m, W, H, 1.).expect("consistent axis");
        assert!((c.axis - 45.).abs() <= 1.);
        assert!((c.diameter() - 78.).abs() < 4.);
        assert!(c.radius(112, 39, 3., 3.) < 3.5);
        assert!(c.radius(45, 39, 20., 20.) > 32.);
        let scaled: Vec<f32> = d.iter().map(|a| a * 4.25 + 0.4).collect();
        let d2 = Core::solve(&scaled, &m, W, H, 4.25).unwrap();
        assert_eq!(d2.axis, c.axis);
        assert_eq!(d2.profile, c.profile);
    }
    #[test]
    fn reject_unsupported_and_planar_sections() {
        for fun in [|_: f32, _: f32| 0., |x, _| x * 0.013, |x, r| -turn(x, r)] {
            let (d, m) = sample(true, fun);
            assert!(Core::solve(&d, &m, W, H, 1.).is_none());
        }
        let (d, m) = sample(false, turn);
        assert!(
            Core::solve(&d, &m, W, H, 1.).is_none(),
            "tilt cannot certify an appendage"
        );
        assert!(Core::solve(&d, &m, W, H, 0.).is_none());
    }
}
