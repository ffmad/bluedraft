use anyhow::{bail, ensure, Context, Result};
use bluedraft_core::sample::{AnimatedGlb, ClipInfo};
use bluedraft_core::scene_sample::{
    compare_scene_samples, sample_glb_contract, GlbSampleRequest, SceneSampleContract,
};
use std::{
    fs, io,
    path::{Path, PathBuf},
};

#[derive(clap::Args)]
#[command(after_help = "Examples:
  bluedraft sample animated.glb --list
  bluedraft sample animated.glb --clip seq_open --time 0.5 --out pose.glb
  bluedraft sample animated.glb --clip seq_open --frame 12 --fps 24 --count 3 --out 'frames/{frame}.glb'
  bluedraft sample animated.glb --index 0 --frame 12 --out - | jolteon render - --format glb --out still.png")]
pub struct Args {
    /// Self-contained, uncompressed GLB with rigid, skinned, or morph-target animations.
    glb: PathBuf,
    /// Print clip names, indices and durations as JSON.
    #[arg(long, conflicts_with_all = ["clip", "index", "time", "frame", "out"])]
    list: bool,
    /// Exact animation name. Optional when the file has just one clip.
    #[arg(long, conflicts_with = "index")]
    clip: Option<String>,
    /// Zero-based clip index, including unnamed clips.
    #[arg(long)]
    index: Option<usize>,
    /// Time in seconds. Tracks hold their first and last values outside the key range.
    #[arg(long, conflicts_with = "frame", required_unless_present_any = ["frame", "list"])]
    time: Option<f64>,
    /// Zero-based frame on the clip timeline.
    #[arg(long)]
    frame: Option<u32>,
    /// Frames per second for --frame, including fractional rates [default 24].
    #[arg(long, requires = "frame")]
    fps: Option<f64>,
    /// Consecutive frames starting at --frame. Use {frame} in --out.
    #[arg(long, requires = "frame", value_parser = clap::value_parser!(u32).range(1..))]
    count: Option<u32>,
    /// Bake BlueDraft ink to ordinary PBR for a world-space X,Y,Z direction toward the camera (rigid Baker atlases).
    #[arg(long, value_delimiter=',', allow_hyphen_values=true, conflicts_with="list")]
    ink_view: Option<Vec<f64>>,
    /// New GLB path, with optional six-digit {frame} token. Use - for one binary GLB on stdout.
    #[arg(long, required_unless_present = "list")]
    out: Option<PathBuf>,
}

impl Args {
    fn select(&self, clips: &[ClipInfo]) -> Result<usize> {
        ensure!(!clips.is_empty(), "no animation clips in GLB");
        if let Some(name) = &self.clip {
            let mut matches = clips.iter().filter(|c| c.name.as_ref() == Some(name));
            let clip = matches
                .next()
                .with_context(|| format!("unknown clip {name:?}, use --list"))?;
            ensure!(
                matches.next().is_none(),
                "duplicate clip name {name:?}, use --index"
            );
            return Ok(clip.index);
        }
        match self.index {
            Some(i) => Ok(i),
            None if clips.len() == 1 => Ok(0),
            None => bail!("select an animation with --clip or --index, use --list to see clips"),
        }
    }

    pub fn run(self) -> Result<()> {
        let data =
            fs::read(&self.glb).with_context(|| format!("reading {}", self.glb.display()))?;
        let source = AnimatedGlb::parse(&data)?;
        let clips = source.clips();
        if self.list {
            println!("{}", serde_json::to_string_pretty(&clips)?);
            return Ok(());
        }

        let index = self.select(&clips)?;
        let mut sampler = source.into_sampler(index)?;
        let out = self.out.as_deref().context("missing --out")?;
        let pattern = out.to_str().filter(|s| s.contains("{frame}"));
        let count = self.count.unwrap_or(1);
        ensure!(
            count == 1 || pattern.is_some(),
            "--count needs {{frame}} in --out"
        );
        ensure!(
            pattern.is_none() || self.frame.is_some(),
            "{{frame}} requires --frame"
        );
        let first = self.frame.unwrap_or(0);
        let last = first
            .checked_add(count - 1)
            .context("frame number overflow")?;
        let fps = self.fps.unwrap_or(24.0);
        ensure!(
            fps.is_finite() && fps > 0.0,
            "--fps must be finite and positive"
        );
        let seconds = |f: u32| self.time.unwrap_or(f64::from(f) / fps);
        ensure!(
            (0.0..=f32::MAX as f64).contains(&seconds(last)),
            "invalid time in seconds"
        );
        let view = self.ink_view.map(|v| -> Result<[f64;3]> {
            v.try_into().map_err(|_| anyhow::anyhow!("--ink-view needs x,y,z"))
        }).transpose()?;
        let mut write_pose = |time:f64, output:&mut dyn io::Write| match view {
            Some(vector) => sampler.write_ink_pose(time, vector, output),
            None => sampler.write_pose(time, output),
        };
        if out == Path::new("-") {
            return write_pose(seconds(first), &mut io::stdout().lock());
        }

        for frame in first..=last {
            let path = match pattern {
                Some(p) => PathBuf::from(p.replace("{frame}", &format!("{frame:06}"))),
                None => out.to_owned(),
            };
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut file = fs::File::create_new(&path)
                .with_context(|| format!("creating {} (use a new path)", path.display()))?;
            if let Err(e) = write_pose(seconds(frame), &mut file) {
                let _ = fs::remove_file(&path);
                return Err(e.context(format!("writing {}", path.display())));
            }
        }
        println!(
            "{}",
            serde_json::json!({
                "clip": clips[index], "out": out, "count": count,
                "first_time_s": seconds(first), "last_time_s": seconds(last),
            })
        );
        Ok(())
    }
}

#[derive(clap::Args)]
#[command(after_help = "Examples:
  bluedraft scene-sample character.glb --clip walk --frames 0,15,29,30,60 --cuts 30 --fps 30 --up +Y --out sample.json
  bluedraft scene-sample character.glb --frames 0,12 --up +Z")]
pub struct SceneSampleArgs {
    /// Self-contained, uncompressed GLB (rigid, skinned, or morphed).
    glb: PathBuf,
    /// Animation clip name or 0-based index (defaults to clip 0 or rest pose).
    #[arg(long)]
    clip: Option<String>,
    /// Comma-separated rational frame indices to evaluate.
    #[arg(long, value_delimiter = ',', default_value = "0")]
    frames: Vec<i64>,
    /// Comma-separated frame indices that are shot cut boundaries.
    #[arg(long, value_delimiter = ',')]
    cuts: Vec<i64>,
    /// Rational timebase numerator (frames per second, e.g. 24, 30, 60, 24000).
    #[arg(long, default_value_t = 30)]
    fps: u32,
    /// Rational timebase denominator (e.g. 1 or 1001).
    #[arg(long, default_value_t = 1)]
    fps_den: u32,
    /// Output coordinate up-axis (`+Y` for glTF/Three.js/WebGPU, `+Z` for Jolteon).
    #[arg(long, default_value = "+Y")]
    up: String,
    /// Optional output JSON path (omit or `-` to print to stdout).
    #[arg(long)]
    out: Option<PathBuf>,
}

impl SceneSampleArgs {
    pub fn run(self) -> Result<()> {
        let bytes =
            fs::read(&self.glb).with_context(|| format!("reading {}", self.glb.display()))?;
        let req = GlbSampleRequest {
            clip: self.clip,
            frames: self.frames,
            cut_frames: self.cuts,
            fps_num: self.fps,
            fps_den: self.fps_den,
            up_axis: self.up,
        };
        let contract = sample_glb_contract(&self.glb, &bytes, &req)?;
        let json = serde_json::to_string_pretty(&contract)?;
        match self.out {
            Some(ref p) if p != Path::new("-") => {
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent)?;
                    }
                }
                fs::write(p, format!("{json}\n"))
                    .with_context(|| format!("writing {}", p.display()))?;
            }
            _ => println!("{json}"),
        }
        Ok(())
    }
}

#[derive(clap::Args)]
#[command(after_help = "Examples:
  bluedraft scene-compare ref_yup.json cand_zup.json --json")]
pub struct SceneCompareArgs {
    /// Reference `bluedraft.scene_sample.v1` JSON file.
    reference: PathBuf,
    /// Candidate `bluedraft.scene_sample.v1` JSON file.
    candidate: PathBuf,
    /// Optional override for max allowed landmark drift in mm.
    #[arg(long)]
    landmark_mm: Option<f64>,
    /// Emit machine-readable JSON (always printed).
    #[arg(long, default_value_t = false)]
    json: bool,
}

impl SceneCompareArgs {
    pub fn run(self) -> Result<()> {
        let ref_txt = fs::read_to_string(&self.reference)
            .with_context(|| format!("reading {}", self.reference.display()))?;
        let cand_txt = fs::read_to_string(&self.candidate)
            .with_context(|| format!("reading {}", self.candidate.display()))?;
        let mut ref_c: SceneSampleContract = serde_json::from_str(&ref_txt)
            .with_context(|| format!("parsing {}", self.reference.display()))?;
        let cand_c: SceneSampleContract = serde_json::from_str(&cand_txt)
            .with_context(|| format!("parsing {}", self.candidate.display()))?;
        if let Some(tol) = self.landmark_mm {
            ref_c.tolerances.landmark_mm = tol;
        }
        let report = compare_scene_samples(&ref_c, &cand_c);
        println!("{}", serde_json::to_string_pretty(&report)?);
        if !report.passed {
            bail!(
                "scene parity failed ({} blocker(s), max drift {:.3} mm)",
                report.blockers.len(),
                report.max_landmark_drift_mm
            );
        }
        Ok(())
    }
}
