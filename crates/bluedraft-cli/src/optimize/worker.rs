//! Persistent single-process Jolteon batch GPU worker client.
//! Keeps the GPU device, compiled shaders, environment caches, and loaded GLB
//! (meshes, textures, BLASes, rigid animation rig) resident across views & poses.
use super::View;
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub(super) struct JolteonWorker {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    pub(super) version: String,
    pub(super) backend: String,
    pub(super) fingerprint: String,
}

impl JolteonWorker {
    pub(super) fn spawn(backend: &str) -> Result<Self> {
        let mut child = Command::new("jolteon")
            .args(["batch-worker", "--backend", backend])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .context("launch persistent `jolteon batch-worker` (build/install updated jolteon CLI)")?;
        let stdin = child.stdin.take().context("worker stdin")?;
        let mut stdout = BufReader::new(child.stdout.take().context("worker stdout")?);
        let mut line = String::new();
        let n = stdout
            .read_line(&mut line)
            .context("read jolteon batch-worker ready banner")?;
        ensure!(n > 0, "jolteon batch-worker exited before READY");
        let banner: Value =
            serde_json::from_str(line.trim()).context("parse jolteon batch-worker ready JSON")?;
        ensure!(
            banner["ready"].as_bool() == Some(true),
            "unexpected jolteon batch-worker banner: {line}"
        );
        let version = banner["version"]
            .as_str()
            .unwrap_or("jolteon-unknown")
            .to_string();
        let backend = banner["backend"].as_str().unwrap_or(backend).to_string();
        let fingerprint = banner["renderer_fingerprint"]
            .as_str()
            .map(String::from)
            .or_else(|| {
                banner["binary_sha256"]
                    .as_str()
                    .map(|s| format!("sha256:{}", &s[..s.len().min(16)]))
            })
            .unwrap_or_else(|| "unfingerprinted".to_string());
        Ok(Self {
            child,
            stdin: Some(stdin),
            stdout,
            version,
            backend,
            fingerprint,
        })
    }

    fn rpc(&mut self, payload: &Value) -> Result<Value> {
        let mut bytes = serde_json::to_vec(payload)?;
        bytes.push(b'\n');
        let stdin = self.stdin.as_mut().context("worker stdin closed")?;
        stdin
            .write_all(&bytes)
            .context("write to jolteon batch-worker")?;
        stdin.flush().context("flush jolteon batch-worker")?;
        let mut line = String::new();
        let n = self
            .stdout
            .read_line(&mut line)
            .context("read from jolteon batch-worker")?;
        ensure!(n > 0, "jolteon batch-worker closed stdout unexpectedly");
        let resp: Value =
            serde_json::from_str(line.trim()).context("parse jolteon batch-worker JSON reply")?;
        if resp["ok"].as_bool() != Some(true) {
            bail!(
                "jolteon batch-worker error: {}",
                resp["error"].as_str().unwrap_or(&line)
            );
        }
        Ok(resp)
    }

    pub(super) fn load_model(&mut self, glb_path: &Path) -> Result<f64> {
        let abs = std::fs::canonicalize(glb_path).unwrap_or_else(|_| glb_path.to_path_buf());
        let resp = self.rpc(&json!({
            "cmd": "load",
            "model": abs.to_string_lossy(),
        }))?;
        Ok(resp["load_ms"].as_f64().unwrap_or(0.0))
    }

    pub(super) fn render_view(
        &mut self,
        view: &View,
        out_png: &Path,
        mask_png: Option<&Path>,
    ) -> Result<(bool, f64, String)> {
        let payload = json!({
            "cmd": "render",
            "out": out_png.to_string_lossy(),
            "mask_out": mask_png.map(|p| p.to_string_lossy().into_owned()),
            "eye": view.eye,
            "target": view.target,
            "fov": view.fov,
            "size": view.size,
            "ev": view.ev,
            "bg_ev": -3.0,
            "env": "studio_3point",
            "engine": if view.studio.is_some() { "pt" } else { "fast" },
            "transparent": view.studio.is_none(),
            "ssilvb": false,
            "ssr": false,
            "tone": "agx_punchy",
            "auto_ev": false,
            "bloom": 0.0,
            "strict": !view.crop,
            "pose": view.pose,
            "studio": view.studio,
        });
        let resp = self.rpc(&payload)?;
        let strict_pass = resp["strict_pass"].as_bool().unwrap_or(false);
        let render_ms = resp["render_ms"].as_f64().unwrap_or(0.0);
        let summary = resp["summary"].as_str().unwrap_or("").to_string();
        ensure!(
            view.crop || strict_pass,
            "camera {} failed strict render oracle: {summary}",
            view.id
        );
        Ok((strict_pass, render_ms, summary))
    }
}

impl Drop for JolteonWorker {
    fn drop(&mut self) {
        if let Some(mut stdin) = self.stdin.take() {
            let _ = stdin.flush();
            drop(stdin);
        }
        let _ = self.child.wait();
    }
}
