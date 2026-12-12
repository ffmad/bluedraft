use anyhow::{bail, ensure, Context, Result};
use bluedraft_core::sample::{AnimatedGlb, ClipInfo};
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
    /// Self-contained, uncompressed GLB with rigid node animations.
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
        if out == Path::new("-") {
            return sampler.write_pose(seconds(first), io::stdout().lock());
        }

        for frame in first..=last {
            let path = match pattern {
                Some(p) => PathBuf::from(p.replace("{frame}", &format!("{frame:06}"))),
                None => out.to_owned(),
            };
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            let file = fs::File::create_new(&path)
                .with_context(|| format!("creating {} (use a new path)", path.display()))?;
            if let Err(e) = sampler.write_pose(seconds(frame), file) {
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
