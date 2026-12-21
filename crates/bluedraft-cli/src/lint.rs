use anyhow::{Context, Result};
use bluedraft_core::lint::{
    parse_frame_spec, run_glb_lint, ApprovedContact, FailOnMode, FindingStatus, LintBaseline,
    LintCamera, LintOptions, LintSeverity,
};
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;

pub const LINT_FAIL_EXIT_CODE: i32 = 6;

#[derive(clap::Args)]
#[command(after_help = "Examples:
  bluedraft lint scene.glb --frames 0:60 --step 2 --fps 24 --json
  bluedraft lint scene.glb --frames 0:60 --save-baseline baseline.json
  bluedraft lint scene.glb --frames 0:60 --baseline baseline.json --crops ./lint_crops --fail-on error
  bluedraft lint scene.glb --frames 0:30 --approved-contacts contacts.json --camera 2,1,2,0,0,0,35 --fail-on warning")]
pub struct Args {
    /// Self-contained, uncompressed GLB (static, rigid, skinned, or morphed).
    glb: PathBuf,
    /// Animation clip name or 0-based index (defaults to clip 0 or rest pose).
    #[arg(long)]
    clip: Option<String>,
    /// Frame range or comma-separated list (e.g. `0:60`, `0:60:5`, `0,15,30`, `12`).
    #[arg(long, default_value = "0")]
    frames: String,
    /// Step size for `start:end` frame ranges.
    #[arg(long, default_value_t = 1)]
    step: i64,
    /// Rational timebase numerator (frames per second, e.g. 24, 30, 60, 24000).
    #[arg(long, default_value_t = 30)]
    fps: u32,
    /// Rational timebase denominator (e.g. 1 or 1001).
    #[arg(long, default_value_t = 1)]
    fps_den: u32,
    /// Minimum penetration depth in millimeters before flagging clipping/containment.
    #[arg(long, default_value_t = 0.20)]
    contact_tol_mm: f64,
    /// Deepening tolerance in millimeters relative to the first sampled frame.
    #[arg(long, default_value_t = 0.25)]
    deepen_tol_mm: f64,
    /// JSON file listing approved contact tolerances (array or `{ \"approved_contacts\": [...] }`).
    #[arg(long)]
    approved_contacts: Option<PathBuf>,
    /// Optional shot camera in canonical glTF +Y meters (`ex,ey,ez,tx,ty,tz,fov`).
    #[arg(long, allow_hyphen_values = true)]
    camera: Option<String>,
    /// Save topology- and camera-bound baseline JSON from this run.
    #[arg(long)]
    save_baseline: Option<PathBuf>,
    /// Diff findings against a saved baseline JSON (only new or worse findings trigger `--fail-on`).
    #[arg(long)]
    baseline: Option<PathBuf>,
    /// Render highlighted defect crop PNGs + `lint_crops.json` manifest via Jolteon into this directory.
    #[arg(long)]
    crops: Option<PathBuf>,
    /// Maximum number of highlighted defect crops to render.
    #[arg(long, default_value_t = 8)]
    max_crops: usize,
    /// Skip UV checks (only run 3D motion-sweep collision/containment checks).
    #[arg(long, default_value_t = false)]
    no_uv: bool,
    /// Non-blocking exit policy: `never` (default, exit 0), `error` (exit 6 on new/worse errors), or `warning` (exit 6 on new/worse errors or warnings).
    #[arg(long, default_value = "never")]
    fail_on: String,
    /// Write full JSON report to this file path.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Emit machine-readable JSON report to stdout.
    #[arg(long, default_value_t = false)]
    json: bool,
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum ApprovedContactsFile {
    List(Vec<ApprovedContact>),
    Wrapped { approved_contacts: Vec<ApprovedContact> },
}

impl Args {
    pub fn run(self) -> Result<()> {
        let frames = parse_frame_spec(&self.frames, self.step)?;
        let fail_on = FailOnMode::parse(&self.fail_on)?;
        let camera = match self.camera {
            Some(ref spec) => Some(LintCamera::parse_csv(spec)?),
            None => None,
        };
        let approved_contacts = match self.approved_contacts {
            Some(ref path) => {
                let raw = fs::read_to_string(path)
                    .with_context(|| format!("reading approved contacts {}", path.display()))?;
                match serde_json::from_str::<ApprovedContactsFile>(&raw)
                    .with_context(|| format!("parsing approved contacts {}", path.display()))?
                {
                    ApprovedContactsFile::List(v) => v,
                    ApprovedContactsFile::Wrapped { approved_contacts } => approved_contacts,
                }
            }
            None => Vec::new(),
        };
        let baseline = match self.baseline {
            Some(ref path) => {
                let raw = fs::read_to_string(path)
                    .with_context(|| format!("reading baseline {}", path.display()))?;
                Some(
                    serde_json::from_str::<LintBaseline>(&raw)
                        .with_context(|| format!("parsing baseline {}", path.display()))?,
                )
            }
            None => None,
        };

        let bytes =
            fs::read(&self.glb).with_context(|| format!("reading {}", self.glb.display()))?;
        let opts = LintOptions {
            clip: self.clip,
            frames,
            fps_num: self.fps,
            fps_den: self.fps_den,
            contact_tol_mm: self.contact_tol_mm,
            deepen_tol_mm: self.deepen_tol_mm,
            approved_contacts,
            camera,
            baseline,
            crops_dir: self.crops,
            max_crops: self.max_crops,
            fail_on,
            check_uvs: !self.no_uv,
            ..LintOptions::default()
        };

        let report = run_glb_lint(&self.glb, &bytes, &opts)?;

        // Refuse to write/overwrite a baseline on a failing run so broken geometry cannot silently re-baseline itself.
        if let Some(ref save_path) = self.save_baseline {
            if !report.should_fail {
                if let Some(parent) = save_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent)?;
                    }
                }
                let base = report.to_baseline();
                fs::write(save_path, format!("{}\n", serde_json::to_string_pretty(&base)?))
                    .with_context(|| format!("writing baseline {}", save_path.display()))?;
            }
        }

        let report_json = serde_json::to_string_pretty(&report)?;
        if let Some(ref out_path) = self.out {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(out_path, format!("{report_json}\n"))
                .with_context(|| format!("writing report {}", out_path.display()))?;
        }

        if self.json {
            println!("{report_json}");
        } else {
            let status_tag = if report.should_fail {
                "FAIL"
            } else if report.new_or_worse_errors > 0 || report.new_or_worse_warnings > 0 {
                "WARN (non-blocking)"
            } else {
                "PASS"
            };
            println!(
                "BlueDraft Lint {status_tag} ({}) — {}ms | frames={} static={} dynamic={} bvh_reuses={} | new={} worse={} existing={} (err={} warn={})",
                self.glb.display(),
                report.stats.elapsed_ms,
                report.stats.frames_evaluated,
                report.stats.static_nodes,
                report.stats.dynamic_nodes,
                report.stats.static_bvh_reuses,
                report.new_findings,
                report.worse_findings,
                report.existing_findings,
                report.new_or_worse_errors,
                report.new_or_worse_warnings,
            );
            for f in &report.findings {
                let sev = match f.severity {
                    LintSeverity::Error => "ERR ",
                    LintSeverity::Warning => "WARN",
                    LintSeverity::Advisory => "INFO",
                };
                let st = match f.status {
                    FindingStatus::New => "NEW  ",
                    FindingStatus::Worse => "WORSE",
                    FindingStatus::Existing => "BASE ",
                };
                println!("  [{sev}][{st}] [{}] {}", f.category, f.message);
                if let Some(ref cp) = f.crop_path {
                    println!("      crop: {cp}");
                }
            }
            for w in &report.crop_warnings {
                println!("  [crop-warn] {w}");
            }
        }

        let _ = io::stdout().flush();
        if report.should_fail {
            std::process::exit(LINT_FAIL_EXIT_CODE);
        }
        Ok(())
    }
}
