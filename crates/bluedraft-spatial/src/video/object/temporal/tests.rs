use super::*;
use crate::video::decode::frames_from_rgb;
use image::{Luma, Rgb, RgbImage};

fn replay(
    frames: &[DecodedVideoFrame],
    tracks: &[FeatureTrack],
    masks: &mut [GrayImage],
    seed: Option<[f32; 2]>,
) -> usize {
    let mut outputs = masks.iter().cloned().map(Some).collect::<Vec<_>>();
    refine(frames, tracks, masks, &mut outputs, seed);
    let mut changed = 0;
    for (m, output) in masks.iter_mut().zip(outputs) {
        let next = output.unwrap();
        changed += m
            .as_raw()
            .iter()
            .zip(next.as_raw())
            .filter(|(a, b)| a != b)
            .count();
        *m = next;
    }
    changed
}

fn fg_count(m: &GrayImage) -> usize {
    m.as_raw().iter().filter(|&&v| v >= 128).count()
}

fn exact_iou(a: &GrayImage, b: &GrayImage) -> f64 {
    let (mut inter, mut uni) = (0usize, 0usize);
    for (&x, &y) in a.as_raw().iter().zip(b.as_raw()) {
        let fa = x >= 128;
        let fb = y >= 128;
        if fa && fb {
            inter += 1;
        }
        if fa || fb {
            uni += 1;
        }
    }
    if uni == 0 {
        1.0
    } else {
        inter as f64 / uni as f64
    }
}

fn synth_clip(
    n: usize,
    w: u32,
    h: u32,
    fg_vel: (f64, f64),
    bg_vel: (f64, f64),
) -> (Vec<DecodedVideoFrame>, Vec<FeatureTrack>, Vec<GrayImage>) {
    let mut imgs = Vec::with_capacity(n);
    let mut gt_masks = Vec::with_capacity(n);
    let base_cx = w as f64 * 0.42;
    let base_cy = h as f64 * 0.50;
    let rx = 38.0f64;
    let ry = 46.0f64;

    for f in 0..n {
        let fcx = base_cx + fg_vel.0 * f as f64;
        let fcy = base_cy + fg_vel.1 * f as f64;
        let bdx = bg_vel.0 * f as f64;
        let bdy = bg_vel.1 * f as f64;

        let mut rgb = RgbImage::new(w, h);
        let mut mask = GrayImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let lx = x as f64 - fcx;
                let ly = y as f64 - fcy;
                let inside = (lx * lx) / (rx * rx) + (ly * ly) / (ry * ry) <= 1.0
                    || ((-12.0..=12.0).contains(&lx) && (ry - 6.0..=ry + 26.0).contains(&ly));
                if inside {
                    let pat = (((lx * 0.5).sin() * (ly * 0.5).cos()) * 22.0) as i32;
                    let r = (195 + pat).clamp(0, 255) as u8;
                    let g = (58 + pat / 2).clamp(0, 255) as u8;
                    let b = (44 - pat / 2).clamp(0, 255) as u8;
                    rgb.put_pixel(x, y, Rgb([r, g, b]));
                    mask.put_pixel(x, y, Luma([255]));
                } else {
                    let bx = x as f64 - bdx;
                    let by = y as f64 - bdy;
                    let checker = ((((bx / 12.0).floor() as i32 + (by / 12.0).floor() as i32) & 1)
                        * 34) as u8;
                    let wave = ((bx * 0.12).sin() * 14.0) as i32;
                    let r = (58 + checker as i32 + wave / 2).clamp(0, 255) as u8;
                    let g = (92 + checker as i32 + wave).clamp(0, 255) as u8;
                    let b = (138 + checker as i32 - wave / 2).clamp(0, 255) as u8;
                    rgb.put_pixel(x, y, Rgb([r, g, b]));
                }
            }
        }
        imgs.push((f as u64 * 83, rgb));
        gt_masks.push(mask);
    }

    let frames = frames_from_rgb(imgs);
    let mut tracks = Vec::new();
    let mut tid = 0usize;
    for dy in (-32i32..=32).step_by(12) {
        for dx in (-26i32..=26).step_by(12) {
            let mut obs = Vec::new();
            for f in 0..n {
                let x = base_cx + dx as f64 + fg_vel.0 * f as f64;
                let y = base_cy + dy as f64 + fg_vel.1 * f as f64;
                if x >= 2.0 && y >= 2.0 && x < (w - 2) as f64 && y < (h - 2) as f64 {
                    obs.push((f, DVec2::new(x, y)));
                }
            }
            if obs.len() >= 3 {
                tracks.push(FeatureTrack {
                    id: tid,
                    obs,
                    color: [195, 58, 44],
                });
                tid += 1;
            }
        }
    }
    for gy in (14..h - 14).step_by(24) {
        for gx in (14..w - 14).step_by(24) {
            let mut obs = Vec::new();
            for (f, gt) in gt_masks.iter().enumerate() {
                let x = gx as f64 + bg_vel.0 * f as f64;
                let y = gy as f64 + bg_vel.1 * f as f64;
                let ix = x.round() as i32;
                let iy = y.round() as i32;
                if ix >= 3
                    && iy >= 3
                    && ix < (w - 3) as i32
                    && iy < (h - 3) as i32
                    && gt.get_pixel(ix as u32, iy as u32)[0] == 0
                {
                    obs.push((f, DVec2::new(x, y)));
                }
            }
            if obs.len() >= 4 {
                tracks.push(FeatureTrack {
                    id: tid,
                    obs,
                    color: [75, 110, 155],
                });
                tid += 1;
            }
        }
    }
    (frames, tracks, gt_masks)
}

#[test]
fn recovers_transient_missing_part_under_motion() {
    let (frames, tracks, gt) = synth_clip(10, 240, 200, (3.2, 0.4), (-1.5, 0.2));
    let mut masks = gt.clone();
    for f in [4usize, 5usize] {
        for y in 140..200 {
            for x in 0..240 {
                masks[f].put_pixel(x, y, Luma([0]));
            }
        }
    }
    let before = 0.5 * (exact_iou(&masks[4], &gt[4]) + exact_iou(&masks[5], &gt[5]));
    let changed = replay(&frames, &tracks, &mut masks, None);
    let after = 0.5 * (exact_iou(&masks[4], &gt[4]) + exact_iou(&masks[5], &gt[5]));
    assert!(changed > 1000 && after > before + 0.10 && after >= 0.96);
}

#[test]
fn removes_transient_background_bleed_under_motion() {
    let (frames, tracks, gt) = synth_clip(10, 240, 200, (3.0, 0.0), (-2.0, 0.0));
    let mut masks = gt.clone();
    for f in [4usize, 5usize] {
        let fcx = (240.0 * 0.42 + 3.0 * f as f64) as u32;
        for y in 65..135 {
            for x in (fcx + 30)..(fcx + 62).min(238) {
                masks[f].put_pixel(x, y, Luma([255]));
            }
        }
    }
    let before = 0.5 * (exact_iou(&masks[4], &gt[4]) + exact_iou(&masks[5], &gt[5]));
    let changed = replay(&frames, &tracks, &mut masks, None);
    let after = 0.5 * (exact_iou(&masks[4], &gt[4]) + exact_iou(&masks[5], &gt[5]));
    assert!(changed > 2000 && after > before + 0.15 && after >= 0.95);
}

#[test]
fn guards_disocclusion_without_trailing_smear() {
    let (frames, tracks, gt) = synth_clip(10, 240, 200, (6.5, 0.0), (-2.5, 0.0));
    let mut masks = gt.clone();
    let changed = replay(&frames, &tracks, &mut masks, None);
    let min_iou = (0..10)
        .map(|f| exact_iou(&masks[f], &gt[f]))
        .fold(1.0f64, f64::min);
    assert_eq!(changed, 0);
    assert!(min_iou >= 0.99);
}

#[test]
fn never_crosses_shot_cut() {
    let (f_a, t_a, gt_a) = synth_clip(5, 240, 200, (2.5, 0.0), (-1.0, 0.0));
    let (mut f_b, mut t_b, gt_b) = synth_clip(5, 240, 200, (-2.5, 0.5), (1.5, -0.5));
    for f in &mut f_b {
        f.index += 5;
        f.time_ms += 5000;
        for px in f.rgb.pixels_mut() {
            px.0 = [255 - px.0[0], 255 - px.0[1], px.0[2]];
        }
    }
    for tr in &mut t_b {
        tr.id += 10_000;
        for (fi, _) in &mut tr.obs {
            *fi += 5;
        }
    }
    let mut frames = f_a;
    frames.extend(f_b);
    let mut tracks = t_a;
    tracks.extend(t_b);
    let mut masks = gt_a;
    masks.extend(gt_b.clone());
    for y in 10..60 {
        for x in 10..60 {
            masks[4].put_pixel(x, y, Luma([255]));
        }
    }
    let _ = replay(&frames, &tracks, &mut masks, None);
    let leaked = (10..60)
        .flat_map(|y| (10..60).map(move |x| (x, y)))
        .filter(|&(x, y)| masks[5].get_pixel(x, y)[0] >= 128 && gt_b[0].get_pixel(x, y)[0] == 0)
        .count();
    assert_eq!(leaked, 0);
}

#[test]
fn preserves_empty_lost_frames() {
    let (frames, tracks, gt) = synth_clip(10, 240, 200, (2.5, 0.0), (-1.2, 0.0));
    let mut masks = gt;
    masks[4] = GrayImage::new(240, 200);
    masks[5] = GrayImage::new(240, 200);
    let _ = replay(&frames, &tracks, &mut masks, None);
    assert_eq!(fg_count(&masks[4]), 0);
    assert_eq!(fg_count(&masks[5]), 0);
}

#[test]
fn protects_explicit_tap_seed() {
    let (frames, tracks, gt) = synth_clip(8, 240, 200, (2.0, 0.0), (-1.5, 0.0));
    let mut masks = gt;
    let seed = Some([0.42f32, 0.78f32]);
    let tx = (0.42f32 * 239.0).round() as u32;
    let ty = (0.78f32 * 199.0).round() as u32;
    assert!(masks[0].get_pixel(tx, ty)[0] >= 128);
    for mask in masks.iter_mut().skip(1) {
        for y in 140..200 {
            for x in 0..240 {
                mask.put_pixel(x, y, Luma([0]));
            }
        }
    }
    let _ = replay(&frames, &tracks, &mut masks, seed);
    assert_eq!(masks[0].get_pixel(tx, ty)[0], 255);
}

#[test]
fn trims_persistent_parallax_background_clutter() {
    let (frames, tracks, gt) = synth_clip(12, 240, 200, (3.0, 0.0), (-2.5, 0.0));
    let mut masks = gt.clone();
    for (f, mask) in masks.iter_mut().enumerate() {
        let fcx = (240.0 * 0.42 + 3.0 * f as f64) as u32;
        for y in 55..145 {
            for x in (fcx + 32)..(fcx + 76).min(238) {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
    }
    let before: f64 = (0..12).map(|f| exact_iou(&masks[f], &gt[f])).sum::<f64>() / 12.0;
    let _ = replay(&frames, &tracks, &mut masks, None);
    let after: f64 = (0..12).map(|f| exact_iou(&masks[f], &gt[f])).sum::<f64>() / 12.0;
    assert!(after > before + 0.08);
}

#[test]
fn preserves_3d_perspective_edge_and_static_turntable_axis() {
    // Orbit perspective edge with mild local parallax off centroid.
    let (frames, mut tracks, gt) = synth_clip(10, 240, 200, (3.0, 0.0), (-2.0, 0.0));
    for dy in [-20i32, -10, 0, 10, 20] {
        let mut obs = Vec::new();
        for f in 0..10 {
            let x = 240.0 * 0.42 - 30.0 + 1.5 * f as f64;
            let y = 200.0 * 0.50 + dy as f64;
            obs.push((f, DVec2::new(x, y)));
        }
        tracks.push(FeatureTrack {
            id: 99_000 + dy.unsigned_abs() as usize,
            obs,
            color: [195, 58, 44],
        });
    }
    let mut masks = gt.clone();
    let _ = replay(&frames, &tracks, &mut masks, None);
    let min_iou = (0..10)
        .map(|f| exact_iou(&masks[f], &gt[f]))
        .fold(1.0f64, f64::min);
    assert!(min_iou >= 0.99);

    // Turntable with static background (bg_vel = 0) and slow center axis track.
    let (t_frames, mut t_tracks, t_gt) = synth_clip(10, 240, 200, (2.2, 0.0), (0.0, 0.0));
    t_tracks.push(FeatureTrack {
        id: 99_500,
        obs: (0..10)
            .map(|f| (f, DVec2::new(240.0 * 0.42, 200.0 * 0.50)))
            .collect(),
        color: [195, 58, 44],
    });
    let mut t_masks = t_gt.clone();
    let _ = replay(&t_frames, &t_tracks, &mut t_masks, None);
    let t_min = (0..10)
        .map(|f| exact_iou(&t_masks[f], &t_gt[f]))
        .fold(1.0f64, f64::min);
    assert!(t_min >= 0.99);
}

#[test]
fn writes_only_requested_frames_and_keeps_the_context_immutable() {
    let (frames, tracks, mut masks) = synth_clip(10, 240, 200, (3.2, 0.4), (-1.5, 0.2));
    let full = masks[4].clone();
    for m in &mut masks[4..6] {
        m.as_mut()[140 * 240..].fill(0);
    }
    let mut all = masks.clone();
    replay(&frames, &tracks, &mut all, None);
    let mut selected = vec![None; frames.len()];
    selected[4] = Some(masks[4].clone());
    refine(&frames, &tracks, &masks, &mut selected, None);
    assert_eq!(selected.iter().flatten().count(), 1);
    assert_eq!(selected[4].as_ref(), Some(&all[4]));
    assert!(exact_iou(&all[4], &full) > exact_iou(&masks[4], &full) + 0.1);
    let pose = crate::video::VideoFramePose {
        frame_index: 4,
        time_ms: 332,
        eye: [0., 0., 2.],
        target: [0.; 3],
        up: [0., 1., 0.],
        is_keyframe: true,
        pose_source: "measured".into(),
        inliers: 40,
        reproj_err_px: 0.,
        rgb_file: None,
        depth_file: None,
    };
    let k = super::super::Intrinsics::from_fov_deg(240, 200, 60.);
    let s = super::super::Sample::new(&frames[4], &masks[4], &pose, &k).unwrap();
    let guarded =
        super::super::feedback::temporal_edits(&s, selected[4].take().unwrap(), None).unwrap();
    assert!(exact_iou(&guarded, &full) > exact_iou(&masks[4], &full) + 0.08);
}
