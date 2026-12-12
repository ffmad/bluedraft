//! Portable source archives. Reading, editing and inspecting an archive never
//! runs its scripts. A package is an immutable input, never a build result.
pub mod digest;
use anyhow::{bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use bluedraft_engine::{hierarchy, BlueprintSpec};
pub use digest::sha256_hex;
use semver::Version;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
};

const FORMAT: &str = "bluedraft.project";
const LIMIT: usize = 32 * 1024 * 1024;
const COUNT: usize = 512;
const DEPTH: usize = 24;
type Files = BTreeMap<String, Vec<u8>>;

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub path: String,
    pub sha256: String,
    pub data: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Project {
    pub format: String,
    pub version: u32,
    /// Producer version. The optional minimum describes the solver needed to open the source.
    pub engine: String,
    #[serde(
        rename = "minEngine",
        default,
        deserialize_with = "minimum_if_present",
        skip_serializing_if = "Option::is_none"
    )]
    pub min_engine: Option<String>,
    pub root: String,
    pub revision: String,
    pub files: Vec<Entry>,
}

// Omission is the legacy v1 envelope. Explicit null is not a version.
fn minimum_if_present<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<String>, D::Error> {
    String::deserialize(d).map(Some)
}

fn safe(path: &str) -> Result<()> {
    ensure!(
        !path.is_empty()
            && path.len() <= 240
            && path.split('/').all(|s| !s.is_empty()
                && !s.starts_with('.')
                && !s.ends_with([' ', '.'])
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b" -_.".contains(&b))),
        "invalid project path {path:?}"
    );
    Ok(())
}

fn relative(parent: &str, file: &str) -> Result<String> {
    safe(file)?;
    let name = match parent.rsplit_once('/') {
        Some((prefix, _)) => format!("{prefix}/{file}"),
        None => file.to_owned(),
    };
    safe(&name)?;
    Ok(name)
}

fn spec_at(files: &Files, path: &str) -> Result<BlueprintSpec> {
    let bytes = files
        .get(path)
        .with_context(|| format!("missing dependency {path}"))?;
    ensure!(
        path.ends_with(".bp.toml") && bytes.len() <= 2_097_152,
        "invalid blueprint {path}"
    );
    toml::from_str(std::str::from_utf8(bytes)?).with_context(|| format!("invalid blueprint {path}"))
}

// Walk every declared blueprint including dormant branches. Bound expanded
// instance count too, because a small DAG can expand exponentially.
fn validate_tree(files: &Files, root: &str) -> Result<()> {
    fn visit(
        files: &Files,
        path: &str,
        stack: &mut BTreeSet<String>,
        budget: &mut usize,
    ) -> Result<()> {
        ensure!(
            stack.len() < DEPTH && stack.insert(path.into()),
            "cycle or depth limit at {path}"
        );
        let spec = spec_at(files, path)?;
        *budget = budget
            .checked_sub(1 + spec.parts.len() + spec.joints.len())
            .context("too many assembly instances")?;
        let mut ids = BTreeSet::new();
        for part in &spec.parts {
            ensure!(
                ids.insert(&part.id) && !part.id.is_empty(),
                "duplicate or empty part ID in {path}"
            );
            if let Some(child) = &part.sub_blueprint {
                visit(files, &relative(path, child)?, stack, budget)?;
            }
        }
        for dep in dependencies(&spec) {
            let key = relative(path, dep)?;
            ensure!(files.contains_key(&key), "missing dependency {key}");
        }
        stack.remove(path);
        Ok(())
    }
    safe(root)?;
    let mut folded = BTreeSet::new();
    let mut dirs = BTreeSet::new();
    for path in files.keys() {
        safe(path)?;
        let key = path.to_ascii_lowercase();
        ensure!(folded.insert(key.clone()), "case collision at {path}");
        for (i, _) in key.match_indices('/') {
            dirs.insert(key[..i].to_owned());
        }
    }
    ensure!(dirs.is_disjoint(&folded), "directory/file collision");
    let mut budget = 4096;
    visit(files, root, &mut BTreeSet::new(), &mut budget)
}

fn dependencies(spec: &BlueprintSpec) -> Vec<&str> {
    let mut deps = Vec::new();
    for p in &spec.parts {
        deps.extend(p.ecad_source.as_deref());
        deps.extend(p.sub_glb.as_deref());
    }
    if let Some(sim) = &spec.sim {
        for d in &sim.displays {
            deps.extend(d.firmware.as_deref());
        }
    }
    if let Some(b) = &spec.build {
        for f in [
            &b.root_sculta,
            &b.bake_config,
            &b.decal_script,
            &b.post_bake_script,
            &b.baker_script,
            &b.ecad_runner,
        ] {
            deps.extend(f.as_deref());
        }
    }
    deps
}

// Bake configs may contain author-machine absolute paths. Translate *only*
// maps under the project root. External data requires a deliberate local copy.
fn decal_paths(value: &mut Value, dir: &Path) -> Result<Vec<String>> {
    let mut paths = Vec::new();
    if let Some(decals) = value.get_mut("decals").and_then(Value::as_array_mut) {
        for decal in decals {
            if let Some(map) = decal.get_mut("map") {
                let name = map.as_str().context("invalid decal map")?;
                let relative = if Path::new(name).is_absolute() {
                    Path::new(name)
                        .strip_prefix(dir)
                        .context("decal lies outside project root")?
                        .to_str()
                        .context("invalid map path")?
                } else {
                    name
                };
                safe(relative)?;
                paths.push(relative.to_owned());
                *map = Value::String(relative.to_owned());
            }
        }
    }
    Ok(paths)
}

fn digest(root: &str, files: &[Entry]) -> String {
    let mut index = format!("bluedraft.project/1\n{root}\n");
    for f in files {
        index.push_str(&format!("{}\t{}\n", f.path, f.sha256));
    }
    sha256_hex(index.as_bytes())
}

// Portable engine versions are stable major.minor.patch triples. The JS
// runtime enforces the same bounds without losing integer precision.
fn engine_version(raw: &str, field: &str) -> Result<Version> {
    let v = Version::parse(raw)
        .with_context(|| format!("invalid project {field}, expected major.minor.patch"))?;
    ensure!(
        v.pre.is_empty()
            && v.build.is_empty()
            && v.major.max(v.minor).max(v.patch) <= u32::MAX.into(),
        "invalid project {field}, expected a stable major.minor.patch version"
    );
    Ok(v)
}

impl Project {
    /// Early check, before parsing any blueprint. Older v1 files have only
    /// the producer version and conservatively require that release line.
    pub fn required_engine(&self) -> Result<Version> {
        let producer = engine_version(&self.engine, "engine")?;
        let required = match self.min_engine.as_deref() {
            Some(s) => engine_version(s, "minEngine")?,
            None => Version::new(producer.major, producer.minor, 0),
        };
        ensure!(
            required <= producer,
            "project minEngine {required} exceeds producer {producer}"
        );
        let running = Version::parse(env!("CARGO_PKG_VERSION"))?;
        ensure!(required <= running,
            "project requires BlueDraft >= {required} (installed {running}, producer {producer}). Upgrade BlueDraft before opening it.");
        Ok(required)
    }

    pub fn with_min_engine(mut self, minimum: Option<String>) -> Result<Self> {
        self.min_engine = minimum;
        self.required_engine()?;
        Ok(self)
    }

    pub fn new(root: String, input: Files) -> Result<Self> {
        ensure!(
            input.len() <= COUNT && input.values().map(Vec::len).sum::<usize>() <= LIMIT,
            "archive too large"
        );
        validate_tree(&input, &root)?;
        let files: Vec<_> = input
            .into_iter()
            .map(|(path, data)| Entry {
                path,
                sha256: sha256_hex(&data),
                data: STANDARD.encode(data),
            })
            .collect();
        Ok(Self {
            format: FORMAT.into(),
            version: 1,
            engine: env!("CARGO_PKG_VERSION").into(),
            min_engine: None,
            revision: digest(&root, &files),
            root,
            files,
        })
    }

    fn decode(&self) -> Result<Files> {
        ensure!(
            self.format == FORMAT && self.version == 1,
            "unsupported project format or version"
        );
        self.required_engine()?;
        ensure!(
            self.files.len() <= COUNT && self.files.windows(2).all(|w| w[0].path < w[1].path),
            "duplicate or unsorted paths, or too many files"
        );
        let mut files = Files::new();
        let mut n = 0;
        for f in &self.files {
            let bytes = STANDARD.decode(&f.data)?;
            n += bytes.len();
            ensure!(
                n <= LIMIT && sha256_hex(&bytes) == f.sha256,
                "size limit or checksum failed at {}",
                f.path
            );
            files.insert(f.path.clone(), bytes);
        }
        ensure!(
            digest(&self.root, &self.files) == self.revision,
            "project revision mismatch"
        );
        validate_tree(&files, &self.root)?;
        Ok(files)
    }

    pub fn read(path: &Path) -> Result<Self> {
        ensure!(
            fs::metadata(path)?.len() <= 48 * 1024 * 1024,
            "project exceeds 48 MiB"
        );
        let p: Self = serde_json::from_reader(std::io::BufReader::new(fs::File::open(path)?))?;
        p.decode()?;
        Ok(p)
    }

    pub fn inspect(&self) -> Value {
        json!({"format":self.format, "version":self.version,"engine":self.engine, "minEngine":self.min_engine,
          "root":self.root, "revision":self.revision, "files":self.files.iter().map(|f|
              json!({"path":f.path, "sha256":f.sha256})).collect::<Vec<_>>()})
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.required_engine()?;
        let mut out = fs::File::create_new(path)?;
        out.write_all(&serde_json::to_vec(self)?)?;
        Ok(())
    }

    pub fn unpack(&self, dest: &Path) -> Result<PathBuf> {
        let files = self.decode()?;
        fs::create_dir(dest).context("destination must be new")?;
        for (name, bytes) in files {
            let p = dest.join(name);
            fs::create_dir_all(p.parent().unwrap())?;
            fs::File::create_new(p)?.write_all(&bytes)?;
        }
        Ok(dest.join(&self.root))
    }

    /// Only source files selected by declarations or explicit --include are
    /// bundled. No folder globbing, user credentials, Brain, or build cache.
    pub fn pack(spec: &Path, include: &[String]) -> Result<Self> {
        let dir = spec.parent().unwrap_or(Path::new("."));
        let root = spec
            .file_name()
            .and_then(|s| s.to_str())
            .context("missing root filename")?
            .to_owned();
        let mut files = Files::new();
        let mut total = 0;
        let root_dir = fs::canonicalize(if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        })?;
        let mut configs = BTreeSet::new();
        let mut pending = vec![root.clone()];
        pending.extend_from_slice(include);
        while let Some(path) = pending.pop() {
            safe(&path)?;
            if files.contains_key(&path) {
                continue;
            }
            let mut local = dir.to_owned();
            for c in path.split('/') {
                local.push(c);
                ensure!(
                    !fs::symlink_metadata(&local)
                        .with_context(|| format!("required file {path}"))?
                        .is_symlink(),
                    "symlink in {path}"
                );
            }
            let meta = fs::metadata(&local)?;
            total += meta.len();
            ensure!(
                meta.is_file() && total <= LIMIT as u64 && files.len() < COUNT,
                "unavailable file or size limit at {path}"
            );
            files.insert(path.clone(), fs::read(&local)?);
            if path.ends_with(".bp.toml") {
                let bp = spec_at(&files, &path)?;
                for dep in dependencies(&bp)
                    .into_iter()
                    .chain(bp.parts.iter().filter_map(|p| p.sub_blueprint.as_deref()))
                {
                    pending.push(relative(&path, dep)?);
                }
                if let Some(source) = &bp.envelope.source {
                    // A provenance string can also be a URL or a descriptive note.
                    // Include only local image references that exist in this project.
                    if safe(source).is_ok()
                        && matches!(
                            Path::new(source).extension().and_then(|s| s.to_str()),
                            Some("png" | "jpg" | "jpeg" | "webp")
                        )
                    {
                        let key = relative(&path, source)?;
                        if dir.join(&key).is_file() {
                            pending.push(key)
                        }
                    }
                }
                if let Some(cfg) = bp.build.as_ref().and_then(|b| b.bake_config.as_ref()) {
                    configs.insert(relative(&path, cfg)?);
                }
                configs.insert(relative(&path, "bake_config.json")?);
                let stem = path.trim_end_matches(".bp.toml");
                for candidate in [
                    format!("{stem}.sculta"),
                    format!("{stem}_root.sculta"),
                    format!("{stem}_chassis.sculta"),
                    relative(&path, "bake_config.json")?,
                    relative(&path, "root.sculta")?,
                ] {
                    if dir.join(&candidate).is_file() {
                        pending.push(candidate);
                    }
                }
            }
        }
        for cfg in configs {
            if let Some(bytes) = files.get_mut(&cfg) {
                let mut config: Value = serde_json::from_slice(bytes)?;
                let original = config.clone();
                let maps = decal_paths(&mut config, &root_dir)?;
                if config != original {
                    *bytes = serde_json::to_vec_pretty(&config)?;
                }
                for key in maps {
                    if files.contains_key(&key) {
                        continue;
                    }
                    let mut local = dir.to_owned();
                    for part in key.split('/') {
                        local.push(part);
                        ensure!(
                            !fs::symlink_metadata(&local)?.is_symlink(),
                            "symlink in {key}"
                        );
                    }
                    let meta = fs::metadata(&local)?;
                    total += meta.len();
                    ensure!(
                        meta.is_file() && total <= LIMIT as u64 && files.len() < COUNT,
                        "invalid decal {key}"
                    );
                    files.insert(key, fs::read(local)?);
                }
            }
        }
        Self::new(root, files)
    }

    /// Safe path for a new project or an edit. Reject partial existing
    /// archives rather than trusting edited data with stale hashes.
    pub fn edit(&self, path: &str, source: &str) -> Result<Self> {
        let mut files = self.decode()?;
        ensure!(
            path.ends_with(".bp.toml") && files.contains_key(path),
            "unknown blueprint"
        );
        if files[path] == source.as_bytes() {
            return Ok(self.clone());
        }
        files.insert(path.into(), source.as_bytes().to_vec());
        Self::new(self.root.clone(), files)?.with_min_engine(self.min_engine.clone())
    }

    /// A standalone, data-only solved preview. No user hooks, external file
    /// loaders, native CAD recipes, or scripts are permitted on this path.
    pub fn preview(&self, out: &Path) -> Result<Value> {
        self.render(out, false)
    }

    /// With detail enabled, run Sculta only for explicitly trusted CLI inputs
    /// or inside a sandboxed worker. Never dispatch a package's build hooks.
    pub fn render(&self, out: &Path, detail: bool) -> Result<Value> {
        fs::create_dir(out).context("preview directory must be new")?;
        let root = self.unpack(&out.join("source"))?;
        let mut solved = hierarchy::solve_blueprint_tree(&root)?;
        let contract = hierarchy::solve_recursive(&root)?;
        solved.passed &= contract.all_passed;
        if solved.parts.is_empty() {
            bail!("add at least one part before previewing")
        }
        let glb = out.join("model.glb");
        let geometry = if detail {
            let mut seen = BTreeSet::new();
            let raw = compile_part(&root, &mut seen)?;
            hierarchy::assemble_glbs(&root, &raw, &BTreeMap::new(), &glb)?;
            let mut check =
                bluedraft_engine::verify_geo::verify_geometry(&glb, &solved, &[], None, 36)?;
            check.glb_path = "model.glb".into();
            fs::write(out.join("verify_geo.json"), serde_json::to_vec(&check)?)?;
            if check.passed {
                "passed"
            } else {
                "failed"
            }
        } else {
            hierarchy::write_project_preview(&solved, &glb)?;
            "unchecked"
        };
        fs::write(out.join("blueprint.json"), serde_json::to_vec(&solved)?)?;
        fs::write(
            out.join("blueprint_2d.svg"),
            bluedraft_engine::emit::emit_blueprint_svg(&solved),
        )?;
        let mut checksums = BTreeMap::new();
        for name in ["model.glb", "blueprint.json", "blueprint_2d.svg"] {
            checksums.insert(name, sha256_hex(&fs::read(out.join(name))?));
        }
        if detail {
            checksums.insert(
                "verify_geo.json",
                sha256_hex(&fs::read(out.join("verify_geo.json"))?),
            );
        }
        let profile = if detail { "detail" } else { "layout" };
        let report = json!({"revision":self.revision,"engine":env!("CARGO_PKG_VERSION"),"profile":profile,
            "units":solved.units,"checksums":checksums,"constraints":solved.passed,"errors":contract.contract_errors,
            "failures":solved.fail_count,"massG":contract.rolled_up_mass_g,"geometry":geometry,"textures":"unchecked"});
        fs::write(out.join("build.json"), serde_json::to_vec_pretty(&report)?)?;
        Ok(report)
    }
}

fn compile_part(spec_path: &Path, seen: &mut BTreeSet<PathBuf>) -> Result<PathBuf> {
    let base = spec_path.parent().context("missing folder")?;
    let stem = spec_path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|s| s.strip_suffix(".bp.toml"))
        .context("invalid spec filename")?;
    let glb = base.join(format!("{stem}.glb"));
    if !seen.insert(spec_path.to_owned()) {
        return Ok(glb);
    }
    let spec = hierarchy::load_spec_file(spec_path)?;
    let params = bluedraft_engine::solve::solve_blueprint(&spec)?;
    for part in &params.parts {
        if part.detail_level == bluedraft_engine::schema::DetailLevel::Expanded
            && part.sub_glb.is_none()
        {
            if let Some(bp) = &part.sub_blueprint {
                compile_part(&base.join(bp), seen)?;
            }
        }
    }
    let file = spec
        .build
        .as_ref()
        .and_then(|b| b.root_sculta.as_deref())
        .map(|s| base.join(s))
        .or_else(|| {
            [
                format!("{stem}_root.sculta"),
                format!("{stem}_chassis.sculta"),
                format!("{stem}.sculta"),
                "root.sculta".to_owned(),
            ]
            .into_iter()
            .map(|n| base.join(n))
            .find(|p| p.is_file())
        })
        .with_context(|| {
            format!("Missing authored Sculta geometry for {stem}. Build a layout instead.")
        })?;
    ensure!(
        !glb.exists(),
        "assembly output collides with input {stem}.glb"
    );
    let bound = base.join(format!(".{stem}.bound.sculta"));
    let source = bind_sculta(&fs::read_to_string(file)?, &params)?;
    fs::File::create_new(&bound)?.write_all(source.as_bytes())?;
    let result = std::process::Command::new("sculta")
        .arg("eval")
        .arg(bound.canonicalize()?)
        .args(["--strict", "--scene", "--out"])
        .arg(base.canonicalize()?.join(glb.file_name().unwrap()))
        .current_dir(base)
        .output()
        .context("detail builds require sculta")?;
    fs::remove_file(bound)?;
    ensure!(
        result.status.success(),
        "Sculta {stem}: {}",
        String::from_utf8_lossy(&result.stderr)
            .chars()
            .take(600)
            .collect::<String>()
    );
    Ok(glb)
}

// An author can keep their .sculta valid for standalone use by writing
// width = 76.0 # @bluedraft W. Only replace annotated numeric bindings.
pub fn bind_sculta(
    source: &str,
    solved: &bluedraft_engine::solve::SolvedBlueprint,
) -> Result<String> {
    let mut result = String::new();
    for line in source.lines() {
        if let Some((lhs, variable)) = line.split_once("# @bluedraft ") {
            let (name, _) = lhs
                .split_once('=')
                .context("expected assignment for @bluedraft")?;
            let v = solved
                .vars
                .get(variable.trim())
                .with_context(|| format!("unknown binding {variable}"))?;
            if !v.is_finite() {
                bail!("non-finite binding")
            }
            result.push_str(&format!("{}= {v}", name));
        } else {
            result.push_str(line)
        }
        result.push('\n');
    }
    Ok(result)
}
