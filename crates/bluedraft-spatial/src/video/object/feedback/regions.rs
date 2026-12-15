//! Reconcile a disconnected local disagreement without letting a whole
//! background component through. The voxel preview undersamples narrow tips.
//! Test rays through actual image pixels against frozen first-pass masks,
//! so extensions cannot vote for one another. Rays do not measure depth.
use super::{contrast, Region, Sample};
use glam::{DMat3, DVec3};
use image::GrayImage;

struct Rays<'a, 'b> {
    sample: &'a Sample<'b>,
    others: &'a [&'a Sample<'b>],
    inv: DMat3,
    near: f64,
    step: f64,
}
const STEPS: usize = 64;
impl Rays<'_, '_> {
    fn supported(&self, ix: usize) -> bool {
        let s = self.sample;
        let width = s.mask.width() as usize;
        let ray = self.inv * DVec3::new((ix % width) as f64 + 0.5, (ix / width) as f64 + 0.5, 1.);
        let value = s.fr.rgb.as_raw().as_chunks::<3>().0[ix];
        let mut z = self.near;
        for _ in 0..=STEPS {
            let p = s.eye + ray * z;
            z += self.step;
            let (mut seen, mut hits, mut like) = (0usize, 0usize, 0usize);
            for view in self.others {
                if s.i == view.i {
                    continue;
                }
                let (uv, d) = view.project(p);
                if d <= 0.
                    || uv.x < 0.
                    || uv.y < 0.
                    || uv.x >= view.mask.width() as f64
                    || uv.y >= view.mask.height() as f64
                {
                    continue;
                }
                seen += 1;
                let at = (uv.x as u32, uv.y as u32);
                if view.mask[at][0] < 128 {
                    continue;
                }
                hits += 1;
                if value
                    .iter()
                    .zip(view.fr.rgb[at].0)
                    .map(|(a, b)| a.abs_diff(b) as u32)
                    .sum::<u32>()
                    <= 3 * 44
                {
                    like += 1;
                }
            }
            if seen >= 4
                && seen * 2 >= self.others.len()
                && hits * 2 >= seen
                && like >= 3
                && like * 2 >= hits
            {
                return true;
            }
        }
        false
    }
    fn corroborated(&self, group: &[usize]) -> bool {
        // Sample the whole extension, including points near its distal end.
        let n = group.len().min(15);
        let mut hits = 0;
        for t in 0..n {
            hits += usize::from(self.supported(group[((2 * t + 1) * group.len()) / (2 * n)]));
        }
        hits * 3 >= n * 2
    }
}

fn polarity(m: &[u8], l: &[u8]) -> Option<(i32, i32)> {
    let mut hist = [[0usize; 256]; 2];
    let mut count = [0; 2];
    for i in (0..m.len()).step_by(5) {
        let k = (m[i] >= 128) as usize;
        hist[k][l[i] as usize] += 1;
        count[k] += 1;
    }
    if count.contains(&0) {
        return None;
    }
    let [bg, fg] = [0, 1].map(|k| {
        let mut a = 0;
        hist[k]
            .iter()
            .position(|&v| {
                a += v;
                a > count[k] / 2
            })
            .unwrap_or(0) as i32
    });
    ((fg - bg).abs() >= 55).then_some((fg + bg, fg - bg))
}

pub(super) fn repair(
    s: &Sample,
    current: &GrayImage,
    views: &[&Sample],
    region: &Region,
) -> Option<GrayImage> {
    if views.len() < 5 {
        return None;
    }
    let m = current.as_raw();
    let l = s.fr.gray.as_raw();
    let (split, delta) = polarity(m, l)?;
    let [a, b, c] = s.projection.map(|r| DVec3::new(r[0], r[1], r[2]));
    let matrix = DMat3::from_cols(a, b, c).transpose();
    if matrix.determinant().abs() <= 1e-9 {
        return None;
    }
    let d = s.project(region.center).1;
    let near = (d - region.radius * 1.25).max(d * 0.25);
    let rays = Rays {
        sample: s,
        others: views,
        inv: matrix.inverse(),
        near,
        step: (d + region.radius * 1.25 - near) / STEPS as f64,
    };
    let colors = s.fr.rgb.as_raw().as_chunks::<3>().0;
    let w = current.width() as usize;
    let mut out = current.clone();
    let mut seen = vec![false; m.len()];
    let mut group = Vec::new();
    let want = |i: usize| (2 * l[i] as i32 - split) * delta > 0;
    let area = m.iter().filter(|&&b| b >= 128).count();
    let mut added = 0;
    let mut checked = 0;
    for i in 0..m.len() {
        if seen[i] || m[i] >= 128 || !want(i) {
            continue;
        }
        group.clear();
        group.push(i);
        seen[i] = true;
        let (mut old, mut new, mut old_len, mut new_len) = (0., 0., 0, 0);
        let mut step = 0;
        while step < group.len() {
            let p = group[step];
            step += 1;
            for q in [
                p.wrapping_sub(w),
                p + w,
                if p % w == 0 { p } else { p - 1 },
                if p % w == w - 1 { p } else { p + 1 },
            ] {
                if q >= m.len() || seen[q] {
                    continue;
                }
                if m[q] < 128 && want(q) {
                    seen[q] = true;
                    group.push(q);
                    continue;
                }
                let cost = 1. / (1. + contrast(colors[p], colors[q]) as f32 * 0.16);
                if m[q] >= 128 {
                    old += cost;
                    old_len += 1;
                } else {
                    new += cost;
                    new_len += 1;
                }
            }
        }
        // An attachment must cross a weak artificial cut into a significantly
        // clearer boundary. Bound the search independently of image clutter.
        if group.len() < 8
            || (added + group.len()) * 6 > area
            || old_len < 8
            || new_len < 8
            || old < 0.4 * old_len as f32
            || new * (old_len as f32) >= old * new_len as f32 * 0.4
        {
            continue;
        }
        checked += 1;
        if rays.corroborated(&group) {
            for &p in &group {
                out.as_mut()[p] = 255
            }
            added += group.len();
        }
        if checked >= 8 {
            break;
        }
    }
    (added > 0).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video::{decode::frames_from_rgb, VideoFramePose};
    use image::{Luma, Rgb, RgbImage};
    #[test]
    fn a_cut_requires_colour_and_other_view_support() {
        let inside = |x: u32, y: u32| {
            (16..80).contains(&x) && (16..60).contains(&y)
                || (42..54).contains(&x) && (60..84).contains(&y)
        };
        let fr = frames_from_rgb(vec![(
            0,
            RgbImage::from_fn(96, 96, |x, y| Rgb([if inside(x, y) { 22 } else { 222 }; 3])),
        )]);
        let full = GrayImage::from_fn(96, 96, |x, y| Luma([if inside(x, y) { 255 } else { 0 }]));
        let cut = GrayImage::from_fn(96, 96, |x, y| {
            Luma([if y < 60 { full[(x, y)][0] } else { 0 }])
        });
        let k = super::super::super::Intrinsics::from_fov_deg(96, 96, 56.);
        let poses: Vec<_> = (0..6)
            .map(|i| VideoFramePose {
                frame_index: i,
                time_ms: i as u64,
                eye: [0.1 * i as f64, 0., 3.],
                target: [0., 0., 0.],
                up: [0., 1., 0.],
                is_keyframe: true,
                pose_source: "measured".into(),
                inliers: 16,
                reproj_err_px: 0.,
                rgb_file: None,
                depth_file: None,
            })
            .collect();
        let bounds = Region {
            center: DVec3::ZERO,
            radius: 1.5,
        };
        let run = |witnesses: usize| {
            let views: Vec<_> = poses
                .iter()
                .enumerate()
                .map(|(j, p)| {
                    Sample::new(
                        &fr[0],
                        if j > 0 && j <= witnesses { &full } else { &cut },
                        p,
                        &k,
                    )
                    .unwrap()
                })
                .collect();
            repair(&views[0], &cut, &views.iter().collect::<Vec<_>>(), &bounds)
        };
        assert_eq!(run(5), Some(full.clone()));
        assert!(run(1).is_none());
        assert!(run(0).is_none());
        let sample = Sample::new(&fr[0], &cut, &poses[0], &k).unwrap();
        assert!(repair(&sample, &cut, &[&sample; 6], &bounds).is_none());
    }
}
