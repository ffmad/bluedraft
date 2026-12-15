use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

fn write_synthetic_room_mp4(mp4_path: &std::path::Path) -> bool {
    let w = 240usize;
    let h = 180usize;
    let fov_x_deg = 64.0f64;
    let fx = 0.5 * w as f64 / (0.5 * fov_x_deg.to_radians()).tan();
    let fy = fx;
    let cx = 0.5 * w as f64;
    let cy = 0.5 * h as f64;
    let n_frames = 14usize;

    let mut child = match Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-vcodec",
            "ppm",
            "-framerate",
            "8",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(mp4_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(_) => return false,
    };

    let tex = |u: f64, v: f64, base: [f64; 3]| -> [u8; 3] {
        let su = (u * 5.0).sin() * (v * 5.0).cos();
        let sv = (u * 13.0 + 1.1).cos() * (v * 11.0 - 0.7).sin();
        let chk = if ((u * 3.0).floor() as i32 + (v * 3.0).floor() as i32) & 1 == 0 {
            0.22
        } else {
            -0.22
        };
        let mod_v = (0.55 + 0.25 * su + 0.20 * sv + chk).clamp(0.08, 0.96);
        [
            (base[0] * mod_v * 255.0).clamp(0.0, 255.0) as u8,
            (base[1] * mod_v * 255.0).clamp(0.0, 255.0) as u8,
            (base[2] * mod_v * 255.0).clamp(0.0, 255.0) as u8,
        ]
    };

    {
        let stdin = child.stdin.as_mut().expect("ffmpeg stdin");
        let header = format!("P6\n{w} {h}\n255\n");
        let mut frame_buf = vec![0u8; w * h * 3];
        for fi in 0..n_frames {
            let t = fi as f64 / (n_frames - 1) as f64;
            let eye = [-0.55 + 1.10 * t, 1.35, 0.20 - 0.35 * t];
            let target = [0.0, 0.95, -3.2];
            let fwd_raw = [target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]];
            let fl = (fwd_raw[0].powi(2) + fwd_raw[1].powi(2) + fwd_raw[2].powi(2)).sqrt();
            let fwd = [fwd_raw[0] / fl, fwd_raw[1] / fl, fwd_raw[2] / fl];
            // right = normalize(fwd x Y)
            let rx = -fwd[2];
            let ry = 0.0;
            let rz = fwd[0];
            let rl = (rx * rx + rz * rz).sqrt();
            let right = [rx / rl, ry, rz / rl];
            // up = right x fwd
            let up = [
                right[1] * fwd[2] - right[2] * fwd[1],
                right[2] * fwd[0] - right[0] * fwd[2],
                right[0] * fwd[1] - right[1] * fwd[0],
            ];

            for py in 0..h {
                let ny = (cy - (py as f64 + 0.5)) / fy;
                for px in 0..w {
                    let nx = (px as f64 + 0.5 - cx) / fx;
                    let dx = right[0] * nx + up[0] * ny + fwd[0];
                    let dy = right[1] * nx + up[1] * ny + fwd[1];
                    let dz = right[2] * nx + up[2] * ny + fwd[2];
                    let dl = (dx * dx + dy * dy + dz * dz).sqrt();
                    let dir = [dx / dl, dy / dl, dz / dl];

                    let mut best_t = 1e9f64;
                    let mut col = [140u8, 155, 175];

                    // Floor: y = 0
                    if dir[1] < -1e-6 {
                        let tt = -eye[1] / dir[1];
                        if tt > 0.2 && tt < best_t {
                            let p = [eye[0] + dir[0] * tt, 0.0, eye[2] + dir[2] * tt];
                            if p[0].abs() <= 4.0 && (-6.0..=2.0).contains(&p[2]) {
                                best_t = tt;
                                col = tex(p[0], p[2], [0.85, 0.72, 0.52]);
                            }
                        }
                    }
                    // Back wall: z = -3.6
                    if dir[2].abs() > 1e-6 {
                        let tt = (-3.6 - eye[2]) / dir[2];
                        if tt > 0.2 && tt < best_t {
                            let p = [eye[0] + dir[0] * tt, eye[1] + dir[1] * tt, -3.6];
                            if p[0].abs() <= 3.5 && (0.0..=3.0).contains(&p[1]) {
                                best_t = tt;
                                col = tex(p[0], p[1], [0.76, 0.80, 0.86]);
                            }
                        }
                    }
                    // Left wall: x = -2.2
                    if dir[0].abs() > 1e-6 {
                        let tt = (-2.2 - eye[0]) / dir[0];
                        if tt > 0.2 && tt < best_t {
                            let p = [-2.2, eye[1] + dir[1] * tt, eye[2] + dir[2] * tt];
                            if (-5.0..=1.0).contains(&p[2]) && (0.0..=3.0).contains(&p[1]) {
                                best_t = tt;
                                col = tex(p[2], p[1], [0.70, 0.78, 0.72]);
                            }
                        }
                    }
                    // Foreground pillar: z = -1.9
                    if dir[2].abs() > 1e-6 {
                        let tt = (-1.9 - eye[2]) / dir[2];
                        if tt > 0.2 && tt < best_t {
                            let p = [eye[0] + dir[0] * tt, eye[1] + dir[1] * tt, -1.9];
                            if p[0].abs() <= 0.45 && (0.0..=1.3).contains(&p[1]) {
                                col = tex(p[0] * 1.8, p[1] * 1.8, [0.88, 0.55, 0.45]);
                            }
                        }
                    }
                    let off = (py * w + px) * 3;
                    frame_buf[off..off + 3].copy_from_slice(&col);
                }
            }
            stdin.write_all(header.as_bytes()).unwrap();
            stdin.write_all(&frame_buf).unwrap();
        }
    }

    let out = child.wait_with_output().unwrap();
    out.status.success()
}

#[test]
fn reconstruct_video_cli_emits_valid_video_json_keyframes_and_solvable_blueprint() {
    let dir = std::env::temp_dir().join(format!("bluedraft-rec-video-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let mp4 = dir.join("synthetic_room.mp4");
    if !write_synthetic_room_mp4(&mp4) {
        let _ = fs::remove_dir_all(&dir);
        eprintln!("skipping CLI video test: ffmpeg not available");
        return;
    }

    let out_dir = dir.join("out");
    let output = Command::new(env!("CARGO_BIN_EXE_bluedraft"))
        .args(["spatial", "reconstruct-video"])
        .arg(&mp4)
        .arg("--out")
        .arg(&out_dir)
        .args(["--fps", "8", "--max-dim", "240", "--fov-deg", "64"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "reconstruct-video failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let video_json_path = out_dir.join("video.json");
    assert!(video_json_path.exists(), "video.json missing");
    let v: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&video_json_path).unwrap()).unwrap();

    assert_eq!(v["schema"], serde_json::json!(1));
    assert_eq!(v["scale"], serde_json::json!("relative"));
    assert_eq!(v["coordinate_convention"]["up"], serde_json::json!("+Y"));
    assert_eq!(
        v["coordinate_convention"]["handedness"],
        serde_json::json!("right")
    );
    assert!(v["intrinsics"]["fx"].as_f64().unwrap() > 10.0);
    assert!(v["intrinsics"]["fov_y_deg"].as_f64().unwrap() > 10.0);

    let frames = v["frames"].as_array().expect("frames array");
    assert!(frames.len() >= 10, "expected >=10 frames, got {}", frames.len());
    for fr in frames {
        assert!(fr["time_ms"].is_u64());
        assert_eq!(fr["eye"].as_array().unwrap().len(), 3);
        assert_eq!(fr["target"].as_array().unwrap().len(), 3);
        let up = fr["up"].as_array().unwrap();
        assert_eq!(up.len(), 3);
        assert!(up[1].as_f64().unwrap() > 0.5, "expected +Y up, got {up:?}");
    }

    let points = v["points"].as_array().expect("points array");
    assert!(points.len() >= 40, "expected >=40 points, got {}", points.len());
    for pt in points.iter().take(32) {
        let a = pt.as_array().unwrap();
        assert_eq!(a.len(), 6);
        for c in &a[3..6] {
            let val = c.as_f64().unwrap();
            assert!((0.0..=255.0).contains(&val), "RGB out of 0..255: {val}");
        }
    }

    let surfaces = v["surfaces"].as_array().expect("surfaces array");
    assert!(!surfaces.is_empty(), "expected at least one planar surface");

    let kf_refs = v["keyframe_refs"].as_array().expect("keyframe_refs array");
    assert!(!kf_refs.is_empty(), "expected keyframe_refs");
    for kr in kf_refs {
        let rgb_rel = kr["rgb_file"].as_str().expect("rgb_file");
        assert!(
            out_dir.join(rgb_rel).exists(),
            "missing keyframe RGB {rgb_rel}"
        );
    }

    let bp_path = out_dir.join("scene.bp.toml");
    assert!(bp_path.exists(), "scene.bp.toml missing");
    let solve = Command::new(env!("CARGO_BIN_EXE_bluedraft"))
        .args(["solve"])
        .arg(&bp_path)
        .output()
        .unwrap();
    assert!(
        solve.status.success(),
        "bluedraft solve failed on emitted scene.bp.toml:\n{}",
        String::from_utf8_lossy(&solve.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}
