//! Dynamic programming over opposing ridge tracks. Paths are data terms,
//! not design priors. A second path may not cross the first.
use super::sense::{Field, Rib};
use glam::DVec2 as P;
#[derive(Debug, Clone)]
pub(super) struct Strip {
    pub top: Vec<P>,
    pub bottom: Vec<P>,
    pub quality: f64,
    pub height: f64,
}

impl Field {
    fn follow(
        &self,
        x0: usize,
        x1: usize,
        lo: usize,
        hi: usize,
        limit: Option<(&[P], bool, usize)>,
    ) -> Option<(Vec<P>, f64)> {
        let size = hi + 1 - lo;
        let (w, u) = (self.w, self.unit);
        let mut prev = vec![0f32; size * 3];
        let mut next = prev.clone();
        let mut back = vec![0u8; size * 3 * (x1 - x0 + 1)];
        let mut allowed = vec![false; size];
        for x in x0..=x1 {
            let col = x - x0;
            for (i, ok) in allowed.iter_mut().enumerate() {
                let y = lo + i;
                *ok = limit.is_none_or(|(path, above, d)| {
                    if above {
                        y + d <= path[col].y as usize
                    } else {
                        y >= path[col].y as usize + d
                    }
                });
                if !*ok {
                    continue;
                }
                let value = self.horizontal[y * w + x];
                let gain = (value / 16.).min(1.25) + 0.10 * (value / 40.);
                for direction in 0..3 {
                    let old = i + 1 - direction.min(i + 1);
                    let mut top = f32::NEG_INFINITY;
                    let mut origin = 0;
                    if old < size && (i > 0 || direction < 2) {
                        for j in 0..3 {
                            let penalty = 0.17 * (direction.abs_diff(j) as f32)
                                + if direction == 1 { 0. } else { 0.08 };
                            let score = prev[3 * old + j] - penalty;
                            if score > top {
                                top = score;
                                origin = j;
                            }
                        }
                    }
                    next[i * 3 + direction] = top + gain;
                    back[(col * size + i) * 3 + direction] = origin as u8;
                }
            }
            for (i, &ok) in allowed.iter().enumerate() {
                if !ok {
                    next[i * 3..i * 3 + 3].fill(f32::NEG_INFINITY);
                }
            }
            std::mem::swap(&mut prev, &mut next);
        }
        let (mut pos, &score) = prev.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
        if !score.is_finite() {
            return None;
        }
        let mut points = vec![];
        for x in (x0..=x1).rev() {
            let y = lo + pos / 3;
            let (mut total, mut sum) = (0., 0.);
            for k in y.saturating_sub(u)..=(y + u).min(self.h - 1) {
                let v = self.horizontal[k * w + x] as f64;
                total += v;
                sum += v * k as f64;
            }
            let at = if total > 0. { sum / total } else { y as f64 };
            points.push(P::new(x as f64, at));
            let dir = back[(x - x0) * size * 3 + pos] as usize;
            pos = (pos / 3 + 1 - pos % 3) * 3 + dir;
        }
        points.reverse();
        Some((points, score as f64 / (x1 + 1 - x0) as f64))
    }

    pub fn strip(&self, a: &Rib, b: &Rib) -> Option<Strip> {
        let height = (a.hi - a.lo + b.hi - b.lo) as f64 / 2.;
        let u = self.unit;
        let d = (height * 0.12) as usize;
        let (lo, hi) = (
            a.lo.min(b.lo).saturating_sub(d),
            (a.hi.max(b.hi) + d).min(self.h - 1),
        );
        let x0 = a.x + 2 * u;
        let x1 = b.x - 2 * u;
        if x0 + 8 * u >= x1 {
            return None;
        }
        let (first, q1) = self.follow(x0, x1, lo, hi, None)?;
        let (above, (second, q2)) = [true, false]
            .into_iter()
            .filter_map(|s| {
                self.follow(x0, x1, lo, hi, Some((&first, s, d.max(4 * u))))
                    .map(|p| (s, p))
            })
            .max_by(|a, b| a.1 .1.total_cmp(&b.1 .1))?;
        if q2 < 0.23 {
            return None;
        }
        let (mut top, mut bottom) = if above {
            (second, first)
        } else {
            (first, second)
        };
        for pts in [&mut top, &mut bottom] {
            let n = pts.len();
            let span = (3 * u).min(n / 3);
            // Extrapolate on the observed end tangent up to the support.
            pts[0] = pts[0] + (pts[0] - pts[span]) * (2 * u) as f64 / span as f64;
            pts[n - 1] =
                pts[n - 1] + (pts[n - 1] - pts[n - 1 - span]) * (2 * u) as f64 / span as f64;
            *pts = simplify(pts, 1.2 * u as f64);
            if pts.len() > 15 {
                return None;
            }
        }
        Some(Strip {
            top,
            bottom,
            height,
            quality: q1.min(q2),
        })
    }
    pub fn transverse(
        &self,
        x0: usize,
        x1: usize,
        y: usize,
        range: usize,
    ) -> Option<(usize, usize, usize, f64)> {
        if x1 <= x0 || x1 >= self.w {
            return None;
        }
        let (row, score) = (y.saturating_sub(range)..=(y + range).min(self.h - 1))
            .map(|j| {
                let score = (x0..=x1)
                    .map(|x| self.horizontal[j * self.w + x].min(20.) as f64)
                    .sum::<f64>();
                (j, score / (x1 + 1 - x0) as f64)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        let support = |&x: &usize| self.horizontal[row * self.w + x] >= 5.;
        Some((
            row,
            (x0..=x1).find(support)?,
            (x0..=x1).rfind(support)?,
            score,
        ))
    }
}

fn simplify(path: &[P], eps: f64) -> Vec<P> {
    let a = path[0];
    let b = *path.last().unwrap();
    let normal = (b - a).normalize_or_zero().perp();
    if let Some((i, d)) = path
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, (p - a).dot(normal).abs()))
        .max_by(|a, b| a.1.total_cmp(&b.1))
    {
        if d > eps && i > 0 && i + 1 < path.len() {
            let mut left = simplify(&path[..=i], eps);
            left.pop();
            left.extend(simplify(&path[i..], eps));
            return left;
        }
    }
    vec![a, b]
}
