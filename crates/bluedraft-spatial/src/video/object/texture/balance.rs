//! Align only the slow colour changes across charts. All detail comes from
//! the primary image. Other views contribute a bounded offset at shared
//! vertices, never a second image pasted over a mismatched edge.
use super::*;
use glam::Vec4;

type Point = (i32, i32);
const LIMIT: f32 = 30.0;
const RADIUS: i32 = 3;

// Read the *stamped* pixels. A visible face on the other side of a seam
// alone is insufficient to admit background or depth-conflicted pixels.
fn low_pass(rgb: &RgbImage, used: &[u8], (x, y): Point) -> Option<Vec3> {
    let w = rgb.width() as usize;
    let mut c = Vec3::ZERO;
    let mut weight = 0i32;
    for dy in -1i32..=1 {
        for dx in -1i32..=1 {
            let i = (y + dy) as usize * w + (x + dx) as usize;
            if used[i] == 0 {
                continue;
            }
            let k = (3 - dx.abs()) * (3 - dy.abs());
            weight += k;
            c += Vec3::from_array(rgb[((x + dx) as u32, (y + dy) as u32)].0.map(f32::from))
                * k as f32;
        }
    }
    (weight >= 12).then(|| c / weight as f32)
}

fn correction(own: Vec3, target: Vec3) -> Vec3 {
    // Strong changes at a boundary can be markings or different surfaces.
    // Fade the response out entirely on incompatible colours.
    let d = target - own;
    d * (1. - ((d.abs().max_element() - 38.) / 45.).clamp(0., 1.))
        .min(LIMIT / d.abs().max_element().max(1.))
}

pub(super) fn balance(
    rgb: &mut RgbImage,
    used: &[u8],
    coords: &[[[f32; 2]; 3]],
    primary: &[u8],
    mesh: &Surface,
    n: usize,
) -> u32 {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let mut first = vec![NONE; mesh.vertices.len()];
    let mut split = vec![false; first.len()];
    for (&tri, &id) in mesh.triangles.iter().zip(primary) {
        if id == NONE {
            continue;
        }
        for v in tri {
            let k = v as usize;
            split[k] |= first[k] != NONE && first[k] != id;
            first[k] = id;
        }
    }
    let mut at: Vec<Vec<(u8, Point, Vec3)>> = vec![Vec::new(); first.len()];
    for ((&tri, &id), uv) in mesh.triangles.iter().zip(primary).zip(coords) {
        if id == NONE {
            continue;
        }
        for (v, [u, vv]) in tri.into_iter().zip(*uv) {
            let k = v as usize;
            if !split[k] || at[k].iter().any(|a| a.0 == id) {
                continue;
            }
            let xy = ((u * w as f32) as i32, (vv * h as f32) as i32);
            // Each source tile has a margin of eight pixels on every edge.
            if xy.0 < RADIUS
                || xy.0 + RADIUS >= w as i32
                || xy.1 < RADIUS
                || xy.1 + RADIUS >= h as i32
            {
                continue;
            }
            if let Some(c) = low_pass(rgb, used, xy) {
                at[k].push((id, xy, c))
            }
        }
    }
    let mut jobs = vec![Vec::new(); n];
    for row in at.iter().filter(|a| a.len() >= 2) {
        let mean = row.iter().map(|v| v.2).sum::<Vec3>() / row.len() as f32;
        for &(id, xy, c) in row {
            let delta = correction(c, mean);
            if delta.abs().max_element() > 0.5 {
                jobs[id as usize].push((xy, delta));
            }
        }
    }
    // One scratch tile, independent of frame count. Normalized convolution
    // interpolates across neighbouring constraints and fades into the source.
    let mut changed = 0;
    let mut buf = Vec::new();
    for job in jobs.into_iter().filter(|j| !j.is_empty()) {
        let min_x = job.iter().map(|(p, _)| p.0).min().unwrap() - RADIUS;
        let min_y = job.iter().map(|(p, _)| p.1).min().unwrap() - RADIUS;
        let dx = (job.iter().map(|(p, _)| p.0).max().unwrap() + RADIUS + 1 - min_x) as usize;
        let dy = (job.iter().map(|(p, _)| p.1).max().unwrap() + RADIUS + 1 - min_y) as usize;
        buf.clear();
        buf.resize(dx * dy, Vec4::ZERO);
        for ((x, y), delta) in job {
            for b in -RADIUS..=RADIUS {
                for a in -RADIUS..=RADIUS {
                    let r = (a * a + b * b) as f32 / (RADIUS * RADIUS) as f32;
                    if r >= 1. {
                        continue;
                    }
                    let k = (y + b - min_y) as usize * dx + (x + a - min_x) as usize;
                    buf[k] += delta.extend(1.) * ((1. - r) * (1. - r));
                }
            }
        }
        for (y, row) in buf.chunks_exact(dx).enumerate() {
            for (x, d) in row.iter().enumerate() {
                if d.w < 0.02 {
                    continue;
                }
                let pt = (min_x as usize + x, min_y as usize + y);
                if used[pt.1 * w + pt.0] == 0 {
                    continue;
                }
                let dst = &mut rgb[(pt.0 as u32, pt.1 as u32)];
                let delta = d.truncate() / d.w.max(0.55);
                let c = (Vec3::from_array(dst.0.map(f32::from)) + delta).round();
                let next = c.to_array().map(|x| x as u8);
                changed += u32::from(next != dst.0);
                dst.0 = next;
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn correction_preserves_detail_and_rejects_conflicting_colours() {
        let c = Vec3::splat(110.);
        let a = correction(c, c + Vec3::splat(15.));
        assert!(a.x > 10. && a.max_element() <= LIMIT);
        assert_eq!(correction(c, c), Vec3::ZERO);
        assert_eq!(correction(c, Vec3::new(230., 115., 105.)), Vec3::ZERO);
        assert_eq!(
            correction(c, c + Vec3::splat(15.)),
            -correction(c + Vec3::splat(30.), c + Vec3::splat(15.))
        );
    }
}
