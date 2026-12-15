//! Bounded camera labelling on the triangle dual graph. No reprojected colour
//! is ever mixed with the chosen photo. Index order resolves all equal costs.
use super::*;

#[inline]
pub(super) fn interior(m: &GrayImage, x: u32, y: u32) -> bool {
    let (w, h) = m.dimensions();
    if x < 2 || y < 2 || x + 2 >= w || y + 2 >= h {
        return false;
    }
    let i = ((y - 2) * w + x - 2) as usize;
    let w = w as usize;
    let a = m.as_raw();
    for dy in 0..5 {
        let k = i + w * dy;
        let p = &a[k..k + 5];
        if p[0] & p[1] & p[2] & p[3] & p[4] < 128 {
            return false;
        }
    }
    true
}

pub(super) fn quality(samples: &[&Sample]) -> [f64; 16] {
    // A bounded preference for measured sharpness, not a reward for camera
    // noise or for a particular class of texture.
    let mut weight = [0.; 16];
    let peak = samples.iter().map(|s| s.sharpness).fold(1., f64::max);
    for (s, k) in samples.iter().zip(&mut weight) {
        *k = s.weight.sqrt() * (0.91 + 0.09 * (s.sharpness / peak).sqrt());
    }
    weight
}

const OPEN: u32 = u32::MAX;

// Linked buckets by low vertex. Two faces must share both endpoint indices.
// Never propagate across a point contact or an unobserved face.
fn adjacency(tri: &[[u32; 3]], vertices: usize, chosen: &[u8]) -> Vec<[u32; 3]> {
    let mut head = vec![OPEN; vertices];
    let mut dual = vec![[OPEN; 3]; tri.len()];
    let mut next = vec![OPEN; tri.len() * 3];
    for (i, &t) in tri.iter().enumerate() {
        if chosen[i] == NONE {
            continue;
        }
        for k in 0..3 {
            let a = t[k];
            let b = t[(k + 1) % 3];
            if a == b {
                continue;
            }
            let row = &mut head[a.min(b) as usize];
            let mut key = *row;
            let id = (3 * i + k) as u32;
            while key != OPEN {
                let j = (key / 3) as usize;
                let e = (key % 3) as usize;
                if tri[j][e].max(tri[j][(e + 1) % 3]) == a.max(b) {
                    if dual[j][e] == OPEN && i != j {
                        dual[i][k] = j as u32;
                        dual[j][e] = i as u32;
                    }
                    break;
                }
                key = next[key as usize]
            }
            next[id as usize] = *row;
            *row = id;
        }
    }
    dual
}

// At a cut, compare the actual photos after exposure calibration. An invalid
// projection must never make a cut appear cheap.
fn colour(p: Vec3, s: &Sample, gain: f32) -> Option<Vec3> {
    let uv = projected(s, p);
    if !inside(s.mask, uv.as_dvec2()) {
        return None;
    }
    Some(Vec3::from_array(s.fr.rgb[(uv.x as u32, uv.y as u32)].0.map(f32::from)) * gain)
}

// Estimate a camera's colour agreement on co-visible foreground. A view gets
// no vote about itself. Reject isolated highlights as decisive evidence by
// bounding each pair, and allow only an entire view's priority to change:
// a printed stroke never loses its own pixels to a local majority vote.
#[derive(Default)]
struct Agreement {
    error: [f64; 16],
    weight: [f64; 16],
}

impl Agreement {
    fn sample(&mut self, area: f32, scores: &Scores, rgb: &[Vec3; 16], valid: u16) {
        if valid.count_ones() < 3 {
            return;
        }
        let mut bits = valid;
        while bits != 0 {
            let j = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let mut others = bits;
            while others != 0 {
                let k = others.trailing_zeros() as usize;
                others &= others - 1;
                let weight = f64::from(area * scores[j] * scores[k]);
                let err = f64::from((rgb[j] - rgb[k]).abs().element_sum().min(216.) / 3.);
                self.weight[j] += weight;
                self.weight[k] += weight;
                self.error[j] += weight * err;
                self.error[k] += weight * err;
            }
        }
    }

    // When colours change across views, assigning one camera over a large
    // chart can project an oblique highlight or the wrong side of a fold.
    // Gradually favour the best local projection. Boundaries still use the
    // same adjacency and seam cost. The colour scale matches priorities().
    fn disagreement(&self) -> f32 {
        let total = self.weight.iter().sum::<f64>();
        if total <= 0. {
            return 0.;
        }
        let mean = self.error.iter().sum::<f64>() / total;
        ((mean / 18. - 1.).clamp(0., 1.)) as f32
    }

    fn priorities(&self) -> [f32; 16] {
        // A small prior pulls poorly observed views towards neutral. Limit
        // the effect so matching colour cannot justify a grazing view.
        let w = self.weight.iter().sum::<f64>();
        if w <= 0. {
            return [1.; 16];
        }
        let mean = self.error.iter().sum::<f64>() / w;
        let prior = 0.05 * self.weight.iter().copied().fold(0., f64::max);
        std::array::from_fn(|j| {
            let cost = (self.error[j] + prior * mean) / (self.weight[j] + prior);
            ((18. + mean) / (18. + cost)).clamp(0.75, 1.25) as f32
        })
    }
}

pub(super) fn assign(
    mesh: &Surface,
    verts: &[Vec3],
    scores: &mut [Scores],
    areas: &[f32],
    samples: &[&Sample],
    gains: &[f32],
) -> Vec<u8> {
    let n = samples.len();
    let mut labels = vec![NONE; scores.len()];
    let mut mass = [0f64; 16];
    // Estimate shared colour support on a sparse, deterministic subset.
    // The statistic is per camera. No face's pixel colours are averaged.
    let mut agreement = Agreement::default();
    for i in (0..scores.len()).step_by(13) {
        let s = &scores[i];
        let best = choose(s);
        if best == NONE {
            continue;
        }
        let norm = s[best as usize].recip();
        let [a, b, c] = mesh.triangles[i].map(|p| verts[p as usize]);
        let center = (a + b + c) / 3.;
        let mut rgb = [Vec3::ZERO; 16];
        let mut quality = [0.; 16];
        let mut valid = 0;
        for (j, &w) in s[..n].iter().enumerate() {
            let q = w * norm;
            if q >= 0.36 {
                if let Some(pixel) = colour(center, samples[j], gains[j]) {
                    rgb[j] = pixel;
                    quality[j] = q;
                    valid |= 1 << j;
                }
            }
        }
        agreement.sample(areas[i], &quality, &rgb, valid);
    }
    let trust = agreement.priorities();
    let disagreement = agreement.disagreement();
    // Admit a slightly less frontal camera when other observations support
    // it over the highest-resolution one. Limit concessions in both directions.
    let quality_floor: [Scores; 16] = std::array::from_fn(|b| {
        std::array::from_fn(|j| {
            let floor = (0.70 * (trust[b] / trust[j]).powi(2)).clamp(0.45, 0.85);
            floor + (1. - floor) * disagreement
        })
    });
    let mut options = vec![0u16; scores.len()];
    // Initialize coherent charts. Give priority to views that can explain a
    // large area close to its best projected resolution. A low-scoring face
    // always retains its own best view as a possible label.
    for (i, s) in scores.iter_mut().enumerate() {
        if mesh.support[i] == 0 {
            continue;
        }
        let best = choose(s);
        if best == NONE {
            continue;
        }
        let norm = s[best as usize].recip();
        for (j, w) in s[..n].iter_mut().enumerate() {
            *w *= norm;
            if j == best as usize || *w >= quality_floor[best as usize][j] {
                options[i] |= 1 << j;
                mass[j] += (areas[i] * *w) as f64;
            }
        }
    }
    let top = samples.iter().map(|s| s.sharpness).fold(1., f64::max);
    let bonus = samples
        .iter()
        .map(|s| (s.sharpness / top).sqrt())
        .collect::<Vec<_>>();
    for _ in 0..n {
        let mut utility = mass.map(|v| v as f32);
        for k in 0..n {
            utility[k] *= trust[k] * (0.70 + 0.30 * bonus[k] as f32);
        }
        let j = choose(&utility);
        if j == NONE {
            break;
        }
        let bit = 1 << j;
        for (i, r) in options.iter_mut().enumerate() {
            if *r & bit == 0 {
                continue;
            }
            labels[i] = j;
            while *r != 0 {
                let k = r.trailing_zeros() as usize;
                *r &= *r - 1;
                let q = scores[i][k];
                mass[k] -= (areas[i] * q) as f64;
            }
        }
        mass[j as usize] = 0.;
    }
    for (i, bits) in options.iter().enumerate() {
        if *bits != 0 {
            labels[i] = choose(&scores[i]);
        }
    }
    let adj = adjacency(&mesh.triangles, verts.len(), &labels);
    for pass in 0..2 {
        for ix in 0..scores.len() {
            let i = if pass % 2 == 0 {
                ix
            } else {
                scores.len() - 1 - ix
            };
            let cur = labels[i];
            if cur == NONE {
                continue;
            }
            let ids = adj[i].map(|k| if k == OPEN { NONE } else { labels[k as usize] });
            if ids.iter().all(|&a| a == cur || a == NONE) {
                continue;
            }
            let t = mesh.triangles[i].map(|k| verts[k as usize]);
            let mut winner = cur;
            let mut best = f32::INFINITY;

            let mut candidate = 1u16 << cur;
            for id in ids {
                if id != NONE && scores[i][id as usize] >= 0.36 {
                    candidate |= 1 << id
                }
            }
            // A stranded sliver may be forced off all neighbouring labels.
            // Offer alternative supported views if the seam is unavoidable.
            if candidate.count_ones() == 1 && pass == 0 && !ids.contains(&cur) {
                for (j, &v) in scores[i][..n].iter().enumerate() {
                    if v >= 0.55 {
                        candidate |= 1 << j;
                    }
                }
            }
            if candidate.count_ones() == 1 {
                continue;
            }
            while candidate != 0 {
                let id = candidate.trailing_zeros() as u8;
                candidate &= candidate - 1;
                let j = id as usize;
                let q = scores[i][j];

                let mut loss = (1. - q) * (1. - q) * 0.55 * areas[i].sqrt();
                for (e, &other) in ids.iter().enumerate() {
                    if other == NONE || other == id {
                        continue;
                    }
                    let p = (t[e] + t[(e + 1) % 3]) * 0.5;
                    let k = other as usize;
                    let mismatch = match (
                        colour(p, samples[j], gains[j]),
                        colour(p, samples[k], gains[k]),
                    ) {
                        (Some(a), Some(b)) => (a - b).abs().element_sum().min(240.) / 240.,
                        _ => 1.,
                    };
                    let len = t[e].distance(t[(e + 1) % 3]);
                    loss += (0.14 + 1.35 * mismatch) * len;
                }
                if loss < best {
                    best = loss;
                    winner = id
                }
            }
            labels[i] = winner;
        }
    }
    labels
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn co_visible_disagreement_limits_oblique_charts() {
        let mut a = Agreement::default();
        assert_eq!(a.disagreement(), 0.);
        let light = Vec3::splat(192.);
        let mut rgb = [light; 16];
        rgb[2] = Vec3::splat(36.);
        a.sample(1., &[1.; 16], &rgb, 0b011);
        assert_eq!(a.disagreement(), 0.);
        a.sample(1., &[1.; 16], &rgb, 0b111);
        assert_eq!(a.disagreement(), 1.);
        for _ in 0..4 {
            a.sample(1., &[1.; 16], &[light; 16], 0b111);
        }
        assert_eq!(a.disagreement(), 0.);
    }

    #[test]
    fn agreement_is_bounded_and_ignores_hidden_and_single_pair_evidence() {
        let mut a = Agreement::default();
        let mut rgb = [Vec3::splat(82.); 16];
        rgb[2] = Vec3::splat(205.);
        rgb[3] = Vec3::splat(255.);
        let q = [1.; 16];
        a.sample(1., &q, &rgb, 0b0101);
        assert_eq!(a.priorities(), [1.; 16]);
        a.sample(1., &q, &rgb, 0b0111);
        let w = a.priorities();
        assert_eq!(w[0], w[1]);
        assert!(w[0] > 1. && w[2] < 1.);
        assert_eq!(w[3], 1.);
        assert!(w.iter().all(|v| (0.75..=1.25).contains(v)));
    }

    #[test]
    fn edge_links_exclude_point_contacts_and_unobserved_faces() {
        let faces = [[0, 1, 2], [1, 0, 3], [2, 4, 5], [6, 2, 1]];
        let a = adjacency(&faces, 7, &[0, 1, 2, NONE]);
        assert_eq!(
            a,
            vec![[1, OPEN, OPEN], [0, OPEN, OPEN], [OPEN; 3], [OPEN; 3]]
        );
    }

    #[test]
    fn fringe_preserves_thin_regions_and_does_not_chain() {
        let mut rgb = RgbImage::from_pixel(24, 24, Rgb([190, 150, 140]));
        let mut used = vec![0u8; 24 * 24];
        let i = 12 * 24 + 10;
        rgb[(10, 12)] = Rgb([35, 44, 55]);
        used[i] = 1;
        for j in [1, 2, 3] {
            used[i + j] = 2;
        }
        trim(&mut rgb, &mut used);
        assert_eq!(rgb[(11, 12)], rgb[(10, 12)]);
        assert_eq!(rgb[(12, 12)], rgb[(10, 12)]);
        assert_eq!(rgb[(13, 12)], Rgb([190, 150, 140]));
        assert_eq!(used[i + 1], 2);
    }

    #[test]
    fn interior_requires_the_whole_two_pixel_margin() {
        let mut mask = GrayImage::from_pixel(13, 13, Luma([255]));
        assert!(!interior(&mask, 1, 7));
        assert!(interior(&mask, 6, 6));
        mask[(8, 5)] = Luma([127]);
        assert!(!interior(&mask, 6, 6));
        mask[(8, 5)] = Luma([128]);
        assert!(interior(&mask, 6, 6));
    }

    #[test]
    fn coherent_camera_cannot_override_measured_occlusion_or_mask() {
        let side = 16;
        let mut frame = DecodedVideoFrame {
            index: 0,
            time_ms: 0,
            width: side,
            height: side,
            sharpness: 12.,
            gray: GrayImage::from_pixel(side, side, Luma([90])),
            rgb: RgbImage::from_pixel(side, side, Rgb([16, 75, 32])),
        };
        let mut mask = GrayImage::from_pixel(side, side, Luma([255]));
        mask[(5, 5)] = Luma([0]);
        frame.rgb[(5, 5)] = Rgb([255, 1, 1]);
        frame.rgb[(4, 5)] = Rgb([255, 1, 1]);
        let pose = VideoFramePose {
            eye: [0.; 3],
            target: [0., 0., 1.],
            up: [0., -1., 0.],
            frame_index: 0,
            time_ms: 0,
            is_keyframe: true,
            inliers: 12,
            reproj_err_px: 0.,
            pose_source: "test".into(),
            rgb_file: None,
            depth_file: None,
        };
        let projection = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];
        let sample = Sample {
            i: 0,
            fr: &frame,
            mask: &mask,
            pose: &pose,
            eye: DVec3::ZERO,
            ray: DVec3::Z,
            span: 16.,
            rect: [0, 0, 16, 16],
            projection,
            weight: 1.,
            clipped: 0.,
            sharpness: 12.,
        };
        let mut depth = vec![1.; 256];
        depth[5 * 16 + 4] = 0.2;
        let mut rgb = RgbImage::new(32, 32);
        let mut used = vec![0u8; 1024];
        stamp(
            &mut rgb,
            &mut used,
            &sample,
            [Vec2::splat(2.), Vec2::new(2., 14.), Vec2::new(14., 2.)],
            [8; 2],
            1.,
            Some((&depth, [1.; 3], 0.035)),
        );
        assert_eq!(used[13 * 32 + 12], 0);
        assert_eq!(used[13 * 32 + 13], 0);
        assert_eq!(rgb[(11, 11)].0, [16, 75, 32]);
        // Both cameras see the same faces on the hull. The sharper first
        // view has an occluder, the second has positive corroboration.
        let mut samples = [sample.clone(), sample];
        samples[0].sharpness = 90.;
        for s in &mut samples {
            s.projection[0][0] = 10.;
            s.projection[1][1] = 10.;
        }
        let mesh = Surface {
            vertices: vec![
                [0.2, 0.2, 1.],
                [0.2, 1.45, 1.],
                [1.45, 0.2, 1.],
                [1.45, 1.45, 1.],
            ],
            triangles: vec![[0, 1, 2], [2, 1, 3]],
            support: vec![3, 1],
        };
        let near = vec![0.3; 256];
        let far = vec![1.; 256];
        let views = [near.as_slice(), far.as_slice()].map(|d| View {
            width: 16,
            height: 16,
            mask: mask.as_raw(),
            projection: samples[0].projection,
            weight: 1.,
            depth: Some(d),
        });
        let run = || bake(&mesh, &[&samples[0], &samples[1]], &views, 1.).unwrap();
        let a = run();
        let b = run();
        assert_eq!(a.primary, [1, NONE]);
        assert_eq!(a.conflicts, [1, 1]);
        assert_eq!(a.depths, [2, 0]);
        assert_eq!(a.image, b.image);
        assert_eq!(a.coords, b.coords);
        assert!((a.coverage - 0.5).abs() < 1e-5);
    }
}
