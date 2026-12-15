use anyhow::{Context, Result};
use bluedraft_core::look::Look;
use std::{fs, io::Write, path::PathBuf};

#[derive(clap::Args)]
pub struct Args {
    /// Self-contained uncompressed source with embedded PNG/JPEG maps.
    glb: PathBuf,
    /// Version 1 presentation settings, normally look.bdlook.json.
    #[arg(long)]
    look: PathBuf,
    /// New derivative GLB. Never overwrites an existing file.
    #[arg(long)]
    out: PathBuf,
    /// Emit per-material changes, skipped cues and unsupported effects.
    #[arg(long)]
    json: bool,
}

impl Args {
    pub fn run(self) -> Result<()> {
        let raw =
            fs::read(&self.look).with_context(|| format!("reading {}", self.look.display()))?;
        let look = Look::parse(&raw).with_context(|| format!("invalid {}", self.look.display()))?;
        let input =
            fs::read(&self.glb).with_context(|| format!("reading {}", self.glb.display()))?;
        let (bytes, report) = look.apply(&input)?;
        let mut out = fs::File::create_new(&self.out)
            .with_context(|| format!("creating {} (use a new path)", self.out.display()))?;
        if let Err(error) = out.write_all(&bytes) {
            let _ = fs::remove_file(&self.out);
            return Err(error).context("writing derivative GLB");
        }
        if self.json {
            let mut summary = serde_json::to_value(&report)?;
            summary["output"] = serde_json::json!(self.out);
            println!("{}", serde_json::to_string_pretty(&summary)?);
        } else {
            println!(
                "{} changed, {} skipped → {}",
                report.applied.len(),
                report.skipped.len(),
                self.out.display()
            );
            println!("Approximation: {}", report.approximation);
            println!("Unsupported: {}", report.unsupported.join(", "));
        }
        Ok(())
    }
}
