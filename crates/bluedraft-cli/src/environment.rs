use anyhow::{Context, Result};
use bluedraft_environment::{build, encode, export, Recipe};
use std::{fs, path::PathBuf, time::Instant};
#[derive(clap::Args)]
pub(super) struct Options {
    /// Editable .bdenv.json recipe. Does not load project assets or execute hooks.
    pub source: PathBuf,
    /// Static metre-scale Y-up terrain mesh (.glb), with baked vertex colours.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Binary BDE1 grid, paths, material masks and scattering data.
    #[arg(long)]
    pub field: Option<PathBuf>,
    /// Optional portable JSON of sampled path frames and placements.
    #[arg(long)]
    pub placements: Option<PathBuf>,
    /// Override cell count for a proxy or final build.
    #[arg(long)]
    pub cells: Option<usize>,
}
// Never truncate an input through a hard link or leave a partial GLB
// visible to a file watcher. The temporary file is local to the target.
fn save(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let tmp = path.with_extension(format!("{}.partial", std::process::id()));
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&tmp)
        .with_context(|| format!("Staging {}", path.display()))?;
    let write = file.write_all(bytes);
    drop(file);
    if let Err(err) = write.and_then(|_| fs::rename(&tmp, path)) {
        let _ = fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("Writing {}", path.display()));
    }
    Ok(())
}

pub(super) fn run(o: Options) -> Result<()> {
    let start = Instant::now();
    let mut dest = std::collections::BTreeSet::new();
    for (path, ext) in [(&o.out, "glb"), (&o.field, "bde"), (&o.placements, "json")] {
        if let Some(p) = path {
            anyhow::ensure!(
                p.extension().and_then(|s| s.to_str()) == Some(ext),
                "Expected a .{ext} filename for {}",
                p.display()
            );
            anyhow::ensure!(
                !p.ends_with(&o.source)
                    && p != &o.source
                    && (p.canonicalize().is_err()
                        || p.canonicalize()? != o.source.canonicalize()?)
                    && dest.insert(p.clone()),
                "Output would overwrite the source or another export"
            );
        }
    }
    anyhow::ensure!(
        fs::metadata(&o.source)?.len() <= 8 * 1024 * 1024,
        "Environment exceeds 8 MiB"
    );
    let mut r = Recipe::read(&fs::read(&o.source)?).map_err(anyhow::Error::msg)?;
    if let Some(n) = o.cells {
        r.terrain.cells = n
    }
    let land = build(&r).map_err(anyhow::Error::msg)?;
    let build_ms = start.elapsed().as_secs_f64() * 1000.;
    if let Some(p) = o.out {
        let look = |k: &str| {
            r.stage
                .get("climate")
                .and_then(|v| v.get(k))
                .and_then(|v| v.as_f64())
                .unwrap_or_default() as f32
        };
        let data = export::terrain_glb(&land, &r.title, look("snow"), look("wet"))
            .map_err(anyhow::Error::msg)?;
        save(&p, &data)?;
    }
    if let Some(p) = o.field {
        save(&p, &encode(&land))?;
    }
    if let Some(p) = o.placements {
        let data = serde_json::json!({"axis":"Y-up","units":"m","paths":r.paths.iter().zip(&land.routes).map(|(p,line)|serde_json::json!({"id":p.id,"stations":line})).collect::<Vec<_>>(),"instances":land.dressing,"stage":r.stage});
        save(&p, &serde_json::to_vec(&data)?)?;
    }
    let mut report = export::summary(&land);
    report["build_ms"] = build_ms.into();
    report["elapsed_ms"] = (start.elapsed().as_secs_f64() * 1000.).into();
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
