//! Offline local video frame decoder: native Apple Media Engine on macOS
//! (`AVAssetReader` + `VideoToolbox` + `Accelerate` vImage) with transparent `ffmpeg` fallback.

#[cfg(target_os = "macos")]
mod macos;

use anyhow::{ensure, Context, Result};
use image::{GrayImage, RgbImage};
use std::{
    io::{BufRead, BufReader, Read},
    path::Path,
    process::{Command, Stdio},
};

/// Maximum decoded frames for bounded memory & runtime on ordinary handheld phone clips.
pub const MAX_VIDEO_FRAMES: usize = 600;

/// One decoded video frame at working resolution.
#[derive(Debug, Clone)]
pub struct DecodedVideoFrame {
    pub index: usize,
    pub time_ms: u64,
    pub width: u32,
    pub height: u32,
    pub rgb: RgbImage,
    pub gray: GrayImage,
    pub sharpness: f64,
}

/// Convert RGB24 buffer to Rec.709 grayscale + compute Laplacian energy (sharpness proxy).
pub fn rgb_to_gray_and_sharpness(rgb: &RgbImage) -> (GrayImage, f64) {
    let (w, h) = rgb.dimensions();
    let n = (w as usize) * (h as usize);
    let mut gray_raw = vec![0u8; n];
    let src = rgb.as_raw();
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let w_r = vdup_n_u8(54);
        let w_g = vdup_n_u8(183);
        let w_b = vdup_n_u8(19);
        while i + 8 <= n {
            let px = vld3_u8(src.as_ptr().add(i * 3));
            let acc = vmull_u8(px.0, w_r);
            let acc = vmlal_u8(acc, px.1, w_g);
            let acc = vmlal_u8(acc, px.2, w_b);
            vst1_u8(gray_raw.as_mut_ptr().add(i), vshrn_n_u16(acc, 8));
            i += 8;
        }
    }
    while i < n {
        let r = src[i * 3] as u32;
        let g = src[i * 3 + 1] as u32;
        let b = src[i * 3 + 2] as u32;
        gray_raw[i] = ((54 * r + 183 * g + 19 * b) >> 8) as u8;
        i += 1;
    }
    let mut lap_sum = 0.0f64;
    let mut lap_cnt = 0usize;
    let wu = w as usize;
    let hu = h as usize;
    if wu >= 4 && hu >= 4 {
        for y in (1..(hu - 1)).step_by(2) {
            let row = y * wu;
            for x in (1..(wu - 1)).step_by(2) {
                let c = gray_raw[row + x] as f64;
                let lap = -4.0 * c
                    + gray_raw[row + x - 1] as f64
                    + gray_raw[row + x + 1] as f64
                    + gray_raw[row - wu + x] as f64
                    + gray_raw[row + wu + x] as f64;
                lap_sum += lap * lap;
                lap_cnt += 1;
            }
        }
    }
    let sharpness = if lap_cnt > 0 {
        (lap_sum / lap_cnt as f64).sqrt()
    } else {
        0.0
    };
    let gray = GrayImage::from_raw(w, h, gray_raw).expect("gray buffer length matches");
    (gray, sharpness)
}

/// Decode a local video clip offline using `ffmpeg` into uniform presentation-time RGB frames.
/// Handles variable-frame-rate phone footage and portrait/landscape rotation tags automatically.
pub fn decode_local_video(
    path: &Path,
    sample_fps: f64,
    max_dim: u32,
    max_frames: usize,
) -> Result<Vec<DecodedVideoFrame>> {
    let mut frames = Vec::new();
    visit(path, sample_fps, max_dim, max_frames, |frame| {
        frames.push(frame);
        Ok(())
    })?;
    Ok(frames)
}

/// One ordered pass through the decoder. A failed consumer must also reap
/// the decoder, including a rejected frame or a dropped channel.
pub(super) fn visit(
    path: &Path,
    sample_fps: f64,
    max_dim: u32,
    max_frames: usize,
    mut consume: impl FnMut(DecodedVideoFrame) -> Result<()>,
) -> Result<()> {
    let canonical = path
        .canonicalize()
        .with_context(|| format!("video input not found: {}", path.display()))?;
    ensure!(canonical.is_file(), "expected a regular local video file");
    ensure!(
        sample_fps.is_finite() && sample_fps > 0.1 && sample_fps <= 30.0,
        "sample_fps must be in (0.1, 30.0]"
    );
    let max_dim = max_dim.clamp(160, 1280);
    let cap = max_frames.clamp(2, MAX_VIDEO_FRAMES);

    #[cfg(target_os = "macos")]
    {
        let force_ffmpeg = std::env::var("BLUEDRAFT_DECODE_BACKEND")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("ffmpeg"));
        if !force_ffmpeg {
            let max_workers = super::worker_limit().unwrap_or(0).min(4) as u32;
            match macos::try_visit(&canonical, sample_fps, max_dim, cap, max_workers, &mut consume)?
            {
                macos::Outcome::Decoded => return Ok(()),
                macos::Outcome::Unsupported => {}
            }
        }
    }

    let bin = bluedraft_toolchain::find_in_path("ffmpeg")
        .context("install ffmpeg on PATH to decode local video files")?;

    // Uniformly sample by presentation time (even on VFR phone clips); ffmpeg auto-applies
    // display-matrix rotation tags so portrait phone videos arrive upright.
    let vf = format!(
        "setpts=PTS-STARTPTS,fps={sample_fps:.4}:start_time=0:round=near,\
         scale={max_dim}:{max_dim}:force_original_aspect_ratio=decrease:flags=area,format=rgb24"
    );
    let mut command = Command::new(bin);
    if let Some(limit) = super::worker_limit() {
        command
            .arg("-threads")
            .arg(limit.to_string())
            .arg("-filter_threads")
            .arg(limit.to_string());
    }
    let mut child = command
        .args(["-hide_banner", "-nostdin", "-loglevel", "error"])
        .args(["-protocol_whitelist", "file,pipe"])
        .args(["-format_whitelist", "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm"])
        .arg("-i")
        .arg(&canonical)
        .args(["-map", "0:v:0", "-an", "-sn", "-dn", "-vf", &vf])
        .args(["-frames:v", &cap.to_string()])
        .args(["-f", "image2pipe", "-vcodec", "ppm", "pipe:1"])
        .stdout(Stdio::piped())
        .stdin(Stdio::null())
        .spawn()
        .context("failed to spawn ffmpeg")?;

    let mut index = 0;
    let step_ms = 1000.0 / sample_fps;
    let read_res = (|| -> Result<()> {
        let mut stream = BufReader::new(child.stdout.take().context("missing ffmpeg stdout")?);
        let mut line = String::new();
        while stream.read_line(&mut line)? > 0 {
            let magic = line.trim();
            if magic.is_empty() {
                line.clear();
                continue;
            }
            ensure!(magic == "P6", "expected PPM P6 frame from ffmpeg, got {magic:?}");
            line.clear();
            // Read width & height (skipping optional PPM comments).
            let (w, h) = loop {
                line.clear();
                let n = stream.read_line(&mut line)?;
                ensure!(n > 0, "unexpected EOF reading PPM dimensions");
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let mut parts = trimmed.split_whitespace();
                let w: u32 = parts.next().context("missing PPM width")?.parse()?;
                let h: u32 = parts.next().context("missing PPM height")?.parse()?;
                break (w, h);
            };
            ensure!(
                (16..=max_dim + 2).contains(&w) && (16..=max_dim + 2).contains(&h),
                "unexpected decoded dimensions {w}x{h}"
            );
            line.clear();
            stream.read_line(&mut line)?;
            ensure!(
                line.trim() == "255",
                "expected 8-bit PPM maxval 255, got {:?}",
                line.trim()
            );
            let mut buf = vec![0u8; (w as usize) * (h as usize) * 3];
            stream.read_exact(&mut buf)?;
            let rgb = RgbImage::from_raw(w, h, buf).context("invalid RGB buffer")?;
            let (gray, sharpness) = rgb_to_gray_and_sharpness(&rgb);
            let time_ms = (index as f64 * step_ms).round() as u64;
            consume(DecodedVideoFrame {
                index,
                time_ms,
                width: w,
                height: h,
                rgb,
                gray,
                sharpness,
            })?;
            index += 1;
            line.clear();
        }
        Ok(())
    })();

    if read_res.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    read_res?;
    ensure!(
        status.success(),
        "ffmpeg exited with {status} while decoding {}",
        canonical.display()
    );
    ensure!(index >= 2, "video must yield at least 2 decoded frames");
    Ok(())
}

/// Build synthetic `DecodedVideoFrame`s from in-memory `RgbImage`s (for deterministic unit tests).
pub fn frames_from_rgb(images: Vec<(u64, RgbImage)>) -> Vec<DecodedVideoFrame> {
    images
        .into_iter()
        .enumerate()
        .map(|(index, (time_ms, rgb))| {
            let (width, height) = rgb.dimensions();
            let (gray, sharpness) = rgb_to_gray_and_sharpness(&rgb);
            DecodedVideoFrame {
                index,
                time_ms,
                width,
                height,
                rgb,
                gray,
                sharpness,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn rgb_to_gray_neon_matches_scalar_exact() {
        let rgb = RgbImage::from_fn(73, 41, |x, y| {
            Rgb([
                ((x * 37 + y * 13) & 255) as u8,
                ((x * 11 + y * 53) & 255) as u8,
                ((x * 71 + y * 29) & 255) as u8,
            ])
        });
        let (gray, sharp) = rgb_to_gray_and_sharpness(&rgb);
        assert!(sharp > 0.0 && sharp.is_finite());
        for (i, px) in rgb.as_raw().chunks_exact(3).enumerate() {
            let exp = ((54 * px[0] as u32 + 183 * px[1] as u32 + 19 * px[2] as u32) >> 8) as u8;
            assert_eq!(gray.as_raw()[i], exp, "mismatch at pixel {i}");
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_media_engine_matches_ffmpeg_rotations_abort_and_vp9_fallback() {
        let Some(ffmpeg) = bluedraft_toolchain::find_in_path("ffmpeg") else {
            return;
        };
        let dir = std::env::temp_dir().join(format!("bd_mac_dec_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let base = dir.join("base.mov");
        let st = Command::new(&ffmpeg)
            .args([
                "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                "testsrc2=s=320x240:r=24:d=0.6", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            ])
            .arg(&base)
            .status()
            .unwrap();
        assert!(st.success(), "ffmpeg synthetic h264 clip generation failed");

        for rot in [0i32, 90, 180, -90] {
            let clip = if rot == 0 {
                base.clone()
            } else {
                let p = dir.join(format!("rot_{rot}.mov"));
                let st = Command::new(&ffmpeg)
                    .args([
                        "-y", "-hide_banner", "-loglevel", "error", "-display_rotation",
                        &rot.to_string(), "-i",
                    ])
                    .arg(&base)
                    .args(["-c", "copy"])
                    .arg(&p)
                    .status()
                    .unwrap();
                assert!(st.success());
                p
            };
            let canonical = clip.canonicalize().unwrap();
            let mut mac_frames = Vec::new();
            let out = macos::try_visit(&canonical, 12.0, 240, 30, 2, &mut |f| {
                mac_frames.push(f);
                Ok(())
            })
            .unwrap();
            assert!(matches!(out, macos::Outcome::Decoded));
            assert!(mac_frames.len() >= 5, "rot={rot}: expected >= 5 frames");

            // Verify upright dimensions match rotation
            if rot == 90 || rot == -90 {
                assert_eq!((mac_frames[0].width, mac_frames[0].height), (180, 240));
            } else {
                assert_eq!((mac_frames[0].width, mac_frames[0].height), (240, 180));
            }

            // Verify early consumer abort cleanly stops without hanging or leaking
            let mut seen = 0usize;
            let abort_res = macos::try_visit(&canonical, 12.0, 240, 30, 2, &mut |_| {
                seen += 1;
                if seen >= 2 {
                    anyhow::bail!("intentional abort");
                }
                Ok(())
            });
            assert!(abort_res.is_err());
            assert_eq!(seen, 2);
        }

        // Verify VP9 WebM returns Unsupported (0 frames emitted) so decode::visit falls back to ffmpeg
        let webm = dir.join("clip.webm");
        let st = Command::new(&ffmpeg)
            .args([
                "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                "testsrc2=s=160x120:r=12:d=0.5", "-c:v", "libvpx-vp9", "-b:v", "150k",
            ])
            .arg(&webm)
            .status()
            .unwrap();
        if st.success() {
            let mut mac_seen = 0usize;
            let out = macos::try_visit(&webm.canonicalize().unwrap(), 12.0, 160, 30, 2, &mut |_| {
                mac_seen += 1;
                Ok(())
            })
            .unwrap();
            assert!(matches!(out, macos::Outcome::Unsupported));
            assert_eq!(mac_seen, 0);
            // Full decode_local_video must transparently fall back to ffmpeg and succeed
            let ff_frames = decode_local_video(&webm, 12.0, 160, 30).unwrap();
            assert!(ff_frames.len() >= 2);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
