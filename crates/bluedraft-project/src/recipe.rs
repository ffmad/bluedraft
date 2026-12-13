//! Geometry source shared by incremental builds and portable detail previews.
//! Project functions are data for the Sculta interpreter. No compiler or
//! project-supplied executable is involved in loading a library.
use anyhow::{bail, ensure, Context, Result};
use bluedraft_engine::{schema::BuildPipelineSpec, SolvedBlueprint};
use std::{collections::BTreeSet, fs, path::Path};

/// Strip comments and mask quoted strings while preserving byte offsets.
pub fn code(line: &str) -> String {
    let mut text = String::new();
    let mut quote = None;
    for c in line.chars() {
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }

            for _ in 0..c.len_utf8() {
                text.push(' ');
            }
        } else if c == '#' {
            break;
        } else if matches!(c, '"' | '\'') {
            quote = Some(c);
            text.push(' ');
        } else {
            text.push(c);
        }
    }
    text
}

fn identifier(s: &str) -> bool {
    s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

pub fn definition(line: &str) -> Option<&str> {
    let rest = line
        .trim()
        .strip_prefix("def")?
        .strip_prefix(char::is_whitespace)?;
    let (name, args) = rest.split_once('(')?;
    let name = name.trim();
    let (_, body) = args.split_once(')')?;
    let body = body.trim_start().strip_prefix('=')?.trim();
    (identifier(name) && !body.is_empty()).then_some(name)
}

/// One named expression per line. Only the calling recipe creates scene nodes.
/// Explicit arguments allow the same library to serve different unit systems.
pub fn library_source(base: &Path, build: Option<&BuildPipelineSpec>) -> Result<String> {
    let mut result = String::new();
    let mut names = BTreeSet::new();
    for name in build.into_iter().flat_map(|b| &b.geometry_libraries) {
        ensure!(
            name.ends_with(".sculta"),
            "expected a .sculta library: {name}"
        );
        let source = fs::read_to_string(base.join(name))
            .with_context(|| format!("reading geometry library {name}"))?;
        for (i, line) in source.lines().enumerate() {
            let text = code(line);
            if text.trim().is_empty() {
                continue;
            }
            let at = format!("{name}:{}", i + 1);
            let function = definition(&text)
                .filter(|_| !text.contains(';') && !line.contains("# @bluedraft"))
                .with_context(|| format!("{at}: expected one def name(args) = expression. Bind dimensions in the calling recipe."))?;
            ensure!(
                names.insert(function.to_string()),
                "{at}: duplicate function {function}"
            );
            result.push_str(line);
            result.push('\n');
        }
    }
    Ok(result)
}

/// Only an explicit marker on a scalar assignment opts in to substitution.
pub fn binding(line: &str) -> Result<Option<(&str, &str)>> {
    if !line.contains("@bluedraft") {
        return Ok(None);
    }
    let pos = code(line).len();
    let Some(variable) = line[pos..].strip_prefix("# @bluedraft") else {
        return Ok(None);
    };
    let (name, value) = line[..pos]
        .split_once('=')
        .context("expected assignment for @bluedraft")?;
    ensure!(
        identifier(name.trim()) && !value.trim().is_empty(),
        "expected a scalar assignment for @bluedraft"
    );
    ensure!(
        variable.starts_with(char::is_whitespace) && !variable.trim().is_empty(),
        "expected # @bluedraft VARIABLE"
    );
    Ok(Some((name, variable.trim())))
}

pub fn bind_sculta(source: &str, solved: &SolvedBlueprint) -> Result<String> {
    let mut result = String::new();
    for (i, line) in source.lines().enumerate() {
        if let Some((name, variable)) = binding(line).with_context(|| format!("line {}", i + 1))? {
            let v = solved
                .vars
                .get(variable)
                .with_context(|| format!("line {}: unknown binding {variable}", i + 1))?;
            if !v.is_finite() {
                bail!("non-finite binding {variable}")
            }
            result.push_str(&format!("{name}= {v}"));
        } else {
            result.push_str(line)
        }
        result.push('\n');
    }
    Ok(result)
}
