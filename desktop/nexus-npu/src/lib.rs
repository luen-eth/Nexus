//! Rust sessions for OpenVINO. Each session owns a private, local worker.
//! No network requests or implicit model installation. Drop closes the worker.
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
};
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    Tensor,
    Chat,
    Embedding,
    Whisper,
    Speech,
    Detect,
    Image,
    Vlm,
}
impl Task {
    pub fn enabled(self) -> bool {
        match self {
            Self::Tensor => true,
            Self::Chat => cfg!(feature = "llm"),
            Self::Embedding => cfg!(feature = "embedding"),
            Self::Whisper | Self::Speech => cfg!(feature = "audio"),
            Self::Detect | Self::Image => cfg!(feature = "vision"),
            Self::Vlm => cfg!(all(feature = "vision", feature = "llm")),
        }
    }
}
#[derive(Clone, Debug)]
pub struct Runtime {
    python: PathBuf,
}
/// Work reported by a loader, separate from generated text and its acknowledgements.
#[derive(Clone, Debug, Deserialize)]
pub struct LoadProgress {
    pub stage: String,
    pub completed: u64,
    pub total: u64,
    #[serde(default)]
    pub bytes: bool,
}

impl LoadProgress {
    /// Reserve 100% for the final successful response from the worker.
    pub fn percent(&self) -> u8 {
        (u128::from(self.completed) * 100 / u128::from(self.total.max(1))).min(99) as u8
    }
}

impl Runtime {
    pub fn new(python: impl Into<PathBuf>) -> Self {
        Self {
            python: python.into(),
        }
    }
    pub fn probe(&self) -> Result<Value> {
        let mut w = Session::spawn(&self.python)?;
        w.call(&json!({"op":"probe"}), |_| true)
    }
    pub fn load(&self, path: impl AsRef<Path>, task: Task, device: &str) -> Result<Session> {
        self.load_with_progress(path, task, device, |_| {})
    }
    pub fn load_with_progress(
        &self,
        path: impl AsRef<Path>,
        task: Task,
        device: &str,
        on_progress: impl FnMut(LoadProgress),
    ) -> Result<Session> {
        ensure!(
            task.enabled(),
            "Module for {task:?} was not enabled at build time"
        );
        ensure!(
            matches!(device, "NPU" | "CPU" | "GPU" | "HYBRID"),
            "Expected NPU, CPU, GPU or HYBRID"
        );
        let p = path.as_ref();
        ensure!(p.exists(), "Model does not exist");
        let mut w = Session::spawn(&self.python)?;
        w.info = w.call_with_progress(
            &json!({"op":"load","path":p,"task":task,"device":device}),
            |_| true,
            on_progress,
        )?;
        Ok(w)
    }
}
impl Default for Runtime {
    fn default() -> Self {
        Self::new(std::env::var_os("NEXUS_PYTHON").unwrap_or_else(|| "python".into()))
    }
}
pub struct Session {
    process: Child,
    reader: BufReader<ChildStdout>,
    pub info: Value,
}
impl Session {
    fn spawn(p: &Path) -> Result<Self> {
        let mut cmd = Command::new(p);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let mut child = cmd
            .args([
                "-I",
                "-u",
                "-X",
                "utf8",
                "-c",
                concat!(
                    include_str!("gemma3720.py"),
                    "\n",
                    include_str!("worker.py")
                ),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .context("Cannot launch the isolated OpenVINO worker")?;
        let reader = BufReader::new(child.stdout.take().unwrap());
        Ok(Self {
            process: child,
            reader,
            info: Value::Null,
        })
    }
    pub fn pid(&self) -> u32 {
        self.process.id()
    }
    pub fn infer(&mut self, data: Value) -> Result<Value> {
        self.stream(data, |_| true)
    }
    /// Return false in the callback to cancel decoding at the next token boundary.
    pub fn stream(&mut self, data: Value, on_chunk: impl FnMut(&str) -> bool) -> Result<Value> {
        self.call(&json!({"op":"infer","data":data}), on_chunk)
    }
    fn send(&mut self, v: &Value) -> Result<()> {
        let input = self.process.stdin.as_mut().context("Worker is closed")?;
        serde_json::to_writer(&mut *input, v)?;
        input.write_all(b"\n")?;
        input.flush()?;
        Ok(())
    }
    fn call(&mut self, v: &Value, callback: impl FnMut(&str) -> bool) -> Result<Value> {
        self.call_with_progress(v, callback, |_| {})
    }
    fn call_with_progress(
        &mut self,
        v: &Value,
        mut callback: impl FnMut(&str) -> bool,
        mut on_progress: impl FnMut(LoadProgress),
    ) -> Result<Value> {
        self.send(v)?;
        let mut line = String::new();
        loop {
            line.clear();
            if self.reader.read_line(&mut line)? == 0 {
                bail!("OpenVINO worker exited: {:?}", self.process.try_wait()?)
            }
            let Some(raw) = line.strip_prefix("@nexus ") else {
                continue;
            };
            let r: Value = serde_json::from_str(raw)?;
            if let Some(e) = r["error"].as_str() {
                bail!("{e}")
            }
            if let Some(update) = r.get("load_progress") {
                let progress: LoadProgress = serde_json::from_value(update.clone())?;
                ensure!(
                    progress.total > 0 && progress.completed <= progress.total,
                    "Invalid load progress"
                );
                on_progress(progress);
                continue;
            }
            if let Some(c) = r["chunk"].as_str() {
                let more = callback(c);
                self.send(&json!({"more":more}))?;
                continue;
            }
            return Ok(r["result"].clone());
        }
    }
    pub fn unload(self) {
        drop(self)
    }
    #[cfg(feature = "embedding")]
    pub fn embed(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        Ok(serde_json::from_value(
            self.infer(json!({"input":texts}))?["vectors"].clone(),
        )?)
    }
    #[cfg(feature = "llm")]
    pub fn generate(&mut self, prompt: &str, max_tokens: u32) -> Result<String> {
        Ok(serde_json::from_value(
            self.infer(json!({"prompt":prompt,"max_tokens":max_tokens}))?["text"].clone(),
        )?)
    }
    #[cfg(feature = "audio")]
    pub fn transcribe(&mut self, wav: &[u8]) -> Result<String> {
        use base64::Engine;
        Ok(serde_json::from_value(
            self.infer(json!({"audio":base64::engine::general_purpose::STANDARD.encode(wav)}))?
                ["text"]
                .clone(),
        )?)
    }
    #[cfg(feature = "vision")]
    pub fn detect(&mut self, image: &[u8]) -> Result<Value> {
        use base64::Engine;
        self.infer(json!({"image":base64::engine::general_purpose::STANDARD.encode(image)}))
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.process.stdin.take();
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_device_fails_before_spawn() {
        assert!(Runtime::new("missing")
            .load(".", Task::Tensor, "AUTO")
            .is_err());
    }
    #[test]
    fn modules() {
        assert!(Task::Tensor.enabled());
        assert_eq!(Task::Chat.enabled(), cfg!(feature = "llm"));
        assert_eq!(Task::Embedding.enabled(), cfg!(feature = "embedding"));
    }
}
