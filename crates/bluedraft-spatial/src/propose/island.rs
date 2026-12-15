//! Fit a rotated rectangle to a contrasting chromatic island. Discard
//! irregular blobs and those detached from the supported field.
use glam::DVec2 as P;
use image::RgbImage;
pub(super) fn find(im: &RgbImage, lo: P, hi: P) -> Option<[P; 3]> {
    let (w, h) = (im.width() as usize, im.height() as usize);
    let area = (hi.x - lo.x) * (hi.y - lo.y);
    let mut c: Vec<u8> = im
        .pixels()
        .map(|p| p.0.iter().max().unwrap() - p.0.iter().min().unwrap())
        .collect();
    let mut vals = c.clone();
    let gate = (*vals.select_nth_unstable(w * h * 95 / 100).1 as f64 * 1.45).clamp(38., 164.) as u8;
    let mut winner = None;
    let mut weight = 0.;
    for i in 0..w * h {
        if c[i] < gate {
            continue;
        }
        let mut stack = vec![i];
        c[i] = 0;
        let mut xy = vec![];
        while let Some(j) = stack.pop() {
            let x = j % w;
            let y = j / w;
            xy.push(P::new(x as f64, y as f64));
            for v in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for u in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    if c[v * w + u] >= gate {
                        stack.push(v * w + u);
                        c[v * w + u] = 0;
                    }
                }
            }
        }
        if (xy.len() as f64) < (area * 0.005).max(20.) || xy.len() as f64 > area * 0.6 {
            continue;
        }
        let center = xy.iter().sum::<P>() / (xy.len() as f64);
        if !center.cmpge(lo).all() || !center.cmple(hi).all() {
            continue;
        }
        let mut size = f64::MAX;
        let mut corners = None;
        for deg in -45..45 {
            let u = P::from_angle((deg as f64).to_radians());
            let v = u.perp();
            let (mut a, mut b) = (P::splat(f64::INFINITY), P::splat(f64::NEG_INFINITY));
            for p in &xy {
                let q = P::new(p.dot(u), p.dot(v));
                a = a.min(q);
                b = b.max(q);
            }
            let s = b - a;
            if s.min_element() < 3. {
                continue;
            }
            if s.x * s.y < size {
                size = s.x * s.y;
                corners = Some([u * a.x + v * a.y, u * b.x + v * a.y, u * b.x + v * b.y])
            }
        }
        if (xy.len() as f64) < size * 0.38 || size > area * 0.6 || size <= weight {
            continue;
        }
        if let Some(pts) = corners {
            if pts
                .iter()
                .all(|p| p.x >= 0. && p.x < w as f64 && p.y >= 0. && p.y < h as f64)
            {
                weight = size;
                winner = Some(pts);
            }
        }
    }
    winner
}
