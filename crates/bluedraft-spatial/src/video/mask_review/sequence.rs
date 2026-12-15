//! Generated, test-only camera sweeps. No user pixels, file lists or model code.
use super::{compare, source_at, unsupported, GrayImage, Luma, Rgb, RgbImage, W};
use crate::video::foreground::{quality::measure, segment};
use serde_json::json;
use std::{fs, path::PathBuf};

/// A printed panel behind the subject, with independent image motion.
/// The sharp panel boundary can attract a matte even in a clean render.
fn frame(scene: usize, step: i32) -> (RgbImage, GrayImage, GrayImage) {
    let (mut rgb, truth, _) = source_at(scene, 0.11 * step as f32);
    let mut merged = truth.clone();
    let left = scene.is_multiple_of(2);
    for y in 0..W {
        for x in 0..W {
            let u = if left { x } else { W - x - 1 };
            let dx = u as i32 - 82 + step * 26;
            let dy = y as i32 - 163 - (scene % 3) as i32 * 25;
            if truth[(x, y)][0] != 0 || dx.abs() > 39 || dy.abs() > 30 {
                continue;
            }
            let ink = dx.abs() < 30 && (dy.abs() % 12 < 4);
            rgb.put_pixel(x, y, Rgb(if ink { [61, 58, 57] } else { [226, 220, 206] }));
            merged.put_pixel(x, y, Luma([255]));
        }
    }
    (rgb, truth, merged)
}

#[test]
#[ignore = "synthetic triplets for offline curriculum development"]
fn prepare_temporal_review() {
    let dir = PathBuf::from(std::env::var_os("BLUEDRAFT_REVIEW_DIR").unwrap());
    fs::create_dir(&dir).unwrap();
    let mut rows = Vec::new();
    for scene in 0..12 {
        let (rgb, truth, merged) = frame(scene, 0);
        let first = frame(scene, -1).0;
        let last = frame(scene, 1).0;
        let strip = RgbImage::from_fn(3 * W / 2, W / 2, |x, y| {
            let view = [&first, &rgb, &last][(2 * x / W) as usize];
            view[(2 * x % W, 2 * y)]
        });
        strip
            .save(dir.join(format!("context-{scene}.png")))
            .unwrap();
        rgb.save(dir.join(format!("source-{scene}.png"))).unwrap();
        let actual = segment(&rgb, None).unwrap_or_else(|_| GrayImage::new(W, W));
        let mut clipped = truth.clone();
        for (x, y, p) in clipped.enumerate_pixels_mut() {
            if (if scene.is_multiple_of(2) { y } else { W - y - 1 }) + x / 6 > W * 3 / 4 {
                *p = Luma([0]);
            }
        }
        for (kind, mask) in [(0, &truth), (1, &clipped), (2, &merged), (4, &actual)] {
            let id = 5 * scene + kind;
            let begin = std::time::Instant::now();
            let cpu = measure(&rgb, mask);
            let cpu_us = begin.elapsed().as_micros();
            let (edge_risk, center) = unsupported(&rgb, mask);
            let crop = center.map(|c| c.saturating_sub(60).min(W - 120));
            let cutout = RgbImage::from_fn(W, W, |x, y| {
                if mask[(x, y)][0] < 128 {
                    Rgb([30, 33, 39])
                } else {
                    rgb[(x, y)]
                }
            });
            // Match the original lab crop rule. The camera path, truth and
            // defect intervention cannot tell the reviewer where to look.
            let detail = RgbImage::from_fn(480, 240, |x, y| {
                let p = (crop[0] + x % 240 / 2, crop[1] + y / 2);
                if x < 240 {
                    rgb[p]
                } else {
                    cutout[p]
                }
            });
            cutout.save(dir.join(format!("cutout-{id}.png"))).unwrap();
            detail.save(dir.join(format!("detail-{id}.png"))).unwrap();
            rows.push(
                json!({"id":id,"scene":scene,"kind":kind,"iou":compare(mask,&truth),
                "crop":crop,"edge_risk":edge_risk,"cpu":cpu,"cpu_us":cpu_us,"cpu_risk":cpu.risk()}),
            );
        }
    }
    fs::write(
        dir.join("cases.json"),
        serde_json::to_vec_pretty(&rows).unwrap(),
    )
    .unwrap();
}
