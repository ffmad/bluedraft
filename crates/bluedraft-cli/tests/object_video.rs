//! Exercise the ordinary decoder and CLI on a procedurally projected turntable.
use serde_json::Value;
use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

fn film(file: &Path, moving: bool) {
    // A sphere has no silhouette motion. Only the foreground texture
    // supplies pose information against the stationary stippled background.
    let mut child = Command::new("ffmpeg")
        .args([
            "-v", "error", "-f", "rawvideo", "-s", "256x256", "-r", "12", "-pix_fmt", "rgb24",
            "-i", "-", "-c:v", "ffv1",
        ])
        .arg(file)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stream = child.stdin.take().unwrap();
    let f = 128. / 32f64.to_radians().tan();
    for i in 0..if moving { 64 } else { 12 } {
        let (s, c) = (0.047 * i as f64).sin_cos();
        let mut pixels = Vec::with_capacity(256 * 256 * 3);
        for y in 0..256 {
            for x in 0..256 {
                let u = (x as f64 - 127.5) / f;
                let v = (y as f64 - 127.5) / f;
                let a = u * u + v * v + 1.;
                let d = 2.65;
                let q = d * d - a * (d * d - 1.);
                if q > 0. {
                    let depth = (d - q.sqrt()) / a;
                    let (xx, yy, zz) = (depth * u, depth * v, depth - d);
                    let (xx, zz) = if moving {
                        (xx * c - zz * s, xx * s + zz * c)
                    } else {
                        (xx, zz)
                    };
                    let texture = (22. * xx + 17. * zz + 9. * yy).sin()
                        * (28. * yy + 7. * xx).cos()
                        + 0.71 * (31. * xx - 29. * yy + 33. * zz).sin()
                        + 0.43 * (68. * xx + 62. * yy).cos();
                    let t = (130. + texture * 46.).round().clamp(35., 221.) as u8;
                    pixels.extend_from_slice(&[t + 29, t, t - 30]);
                } else {
                    let patch = ((x / 9 * 51 + y / 11 * 79 + x / 8 * y / 8 * 13) % 37) as u8;
                    pixels.extend_from_slice(&[38 + patch, 118 + patch, 167 + patch]);
                }
            }
        }
        stream.write_all(&pixels).unwrap();
    }
    drop(stream);
    assert!(child.wait().unwrap().success());
}

fn run(input: &Path, out: &Path, opts: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_bluedraft"))
        .args(["spatial", "reconstruct-video"])
        .arg(input)
        .args(["--object", "--out"])
        .arg(out)
        .args(opts)
        .env("BLUEDRAFT_DEPTH", "off")
        .env("BLUEDRAFT_SHAPE_HELPER", "")
        .env_remove("GEMINI_API_KEY")
        .env_remove("GOOGLE_API_KEY")
        .output()
        .unwrap()
}
fn read(file: &Path) -> Value {
    serde_json::from_slice(&fs::read(file).unwrap()).unwrap()
}
#[test]
fn local_object_orbit_private_evidence_and_repeatable_asset() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("requires ffmpeg");
        return;
    }
    let root = std::env::temp_dir().join(format!(
        "bd-orbit-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    let input = root.join("movie.mkv");
    film(&input, true);
    let out = root.join("object");
    let result = run(&input, &out, &["--object-seed", "0.5,0.5"]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let payload = read(&out.join("video.json"));
    let obj = &payload["object"];
    assert_eq!(obj["status"], "ok", "{obj}");
    assert_eq!(obj["mode"], "turntable");
    assert!(obj["span_deg"].as_f64().unwrap() > 80.);
    assert!(obj["coverage"].as_f64().unwrap() > 0.15);
    let timing = &obj["timing"];
    assert!(
        timing["decode_tracking_us"].as_u64().unwrap() >= timing["tracking_us"].as_u64().unwrap()
    );
    assert!(obj["next_view"].is_string());
    for key in ["preview_direction", "suggested_direction"] {
        if key == "suggested_direction" && obj[key].is_null() {
            continue;
        }
        let pos = obj[key].as_array().unwrap();
        assert_eq!(pos.len(), 3);
        let norm = pos.iter().map(|v| v.as_f64().unwrap().powi(2)).sum::<f64>();
        assert!((norm - 1.).abs() < 1e-5);
    }
    let mesh = fs::read(out.join("object.glb")).unwrap();
    assert_eq!(&mesh[..4], b"glTF");
    let obs = out.join("observations");
    let index = read(&obs.join("index.json"));
    let hash = bluedraft_core::project::sha256_hex;
    assert_eq!(index["glb_sha256"], hash(&mesh));
    assert_eq!(index["scale"], "relative");
    let records = fs::read(obs.join("faces.bin")).unwrap();
    assert_eq!(index["faces"]["sha256"], hash(&records));
    assert_eq!(
        records.len(),
        7 * obj["triangles"].as_u64().unwrap() as usize
    );
    let views = index["frames"].as_array().unwrap();
    assert!((3..=14).contains(&views.len()));
    for frame in views {
        assert!(matches!(
            frame["pose_status"].as_str(),
            Some("direct" | "recovered")
        ));
        let rgb = fs::read(obs.join(frame["rgb_file"].as_str().unwrap())).unwrap();
        assert_eq!(frame["source_sha256"], hash(&rgb));
        if let Some(file) = frame["depth"]["file"].as_str() {
            assert_eq!(
                frame["depth"]["sha256"],
                hash(&fs::read(obs.join(file)).unwrap())
            );
        }
    }
    for face in records.chunks_exact(7) {
        let mask = |i: usize| u16::from_le_bytes([face[i], face[i + 1]]);
        let (seen, depth, conflict, src) = (mask(0), mask(2), mask(4), face[6]);
        assert!(seen < (1 << views.len()));
        assert_eq!((depth | conflict) & !seen, 0);
        assert_eq!(depth & conflict, 0);
        assert!(src == 255 || ((src as usize) < views.len() && seen & !conflict & (1 << src) != 0));
    }
    assert!(!out.join("scene.bp.toml").exists());
    assert!(!run(&input, &out, &[]).status.success());
    assert_eq!(mesh, fs::read(out.join("object.glb")).unwrap());
    let dry = root.join("minimal");
    let result = run(
        &input,
        &dry,
        &[
            "--object-seed",
            "0.5,0.5",
            "--no-depth",
            "--no-keyframe-rgb",
        ],
    );
    assert!(result.status.success());
    assert_eq!(
        hash(&mesh),
        hash(&fs::read(dry.join("object.glb")).unwrap())
    );
    let no_pixels = read(&dry.join("observations/index.json"));
    for frame in no_pixels["frames"].as_array().unwrap() {
        assert!(
            frame["depth"].is_null()
                && frame["rgb_file"].is_null()
                && frame["source_sha256"].is_null()
        );
    }
    let mut stationary = root.join("static");
    stationary.set_extension("mkv");
    film(&stationary, false);
    let rejected = root.join("rejected");
    assert!(run(&stationary, &rejected, &[]).status.success());
    assert_eq!(
        read(&rejected.join("video.json"))["object"]["status"],
        "rejected"
    );
    assert!(!rejected.join("object.glb").exists());
    assert!(
        !run(&input, &root.join("invalid"), &["--object-seed", "NaN,3"])
            .status
            .success()
    );
    fs::remove_dir_all(root).unwrap();
}
