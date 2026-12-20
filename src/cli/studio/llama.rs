//! Windows GGUF runtime. Each model owns a private loopback llama.cpp worker.
use super::*;
use reqwest::blocking::Client;
use std::{
    io::{BufRead, BufReader},
    net::TcpListener,
    os::windows::process::CommandExt,
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
};
use tempfile::TempDir;
pub const LONG: usize = 1_048_576;
pub const LENGTHS: [usize; 12] = [
    512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, LONG,
];
// Read model metadata only. CUDA placement and the VRAM budget are independent limits.
pub fn context_limit(path: &Path) -> Option<usize> {
    use std::io::Read;
    let mut input = BufReader::new(fs::File::open(path).ok()?).take(128 * 1024 * 1024);
    let mut reader = nexus::gguf::GgufReader::new();
    reader.read_header(&mut input).ok()?;
    reader.read_metadata(&mut input).ok()?;
    let meta = reader.metadata();
    let arch = meta
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("llama");
    let value = meta.get(&format!("{arch}.context_length"))?;
    let n = value
        .as_u32()
        .map(u64::from)
        .or_else(|| value.as_u64())
        .or_else(|| value.as_i32().and_then(|v| v.try_into().ok()))?;
    usize::try_from(n).ok().filter(|n| *n > 0)
}
pub fn lengths(limit: usize) -> Vec<usize> {
    let max = limit.min(LONG) / 256 * 256;
    let mut values: Vec<_> = LENGTHS.into_iter().filter(|n| *n <= max).collect();
    if max >= 512 && !values.contains(&max) {
        values.push(max);
    }
    values
}
#[derive(Default)]
pub struct Limits(Option<(PathBuf, Option<usize>)>);
impl Limits {
    pub fn get(&mut self, path: &Path) -> Option<usize> {
        if let Some((p, n)) = &self.0 {
            if p == path {
                return *n;
            }
        }
        let limit = context_limit(path);
        self.0 = Some((path.to_owned(), limit));
        limit
    }
}
const FIRST: &str = "qwen4-35b-a3b-gsq-rco-iq3_xxs-00001-of-00002.gguf";
pub fn qwen(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|s| s.eq_ignore_ascii_case(FIRST))
}
fn program(name: &str) -> Result<Command> {
    let dir = std::env::current_exe()?
        .parent()
        .context("Missing app folder")?
        .join("llama");
    let exe = dir.join(name);
    ensure!(
        exe.is_file(),
        "Missing llama.cpp runtime. Install the Windows CUDA package."
    );
    let mut cmd = Command::new(exe);
    cmd.current_dir(dir)
        .creation_flags(0x08000000)
        .stdin(Stdio::null());
    for (k, _) in std::env::vars_os() {
        let key = k.to_string_lossy();
        if key.starts_with("LLAMA_")
            || key.starts_with("NEXUS_")
            || key.starts_with("HF_")
            || key.starts_with("DASHSCOPE_")
        {
            cmd.env_remove(k);
        }
    }
    Ok(cmd)
}
struct Files {
    path: PathBuf,
    _links: Option<TempDir>,
}
impl Files {
    fn open(path: &Path) -> Result<Self> {
        if !qwen(path) {
            return Ok(Self {
                path: std::path::absolute(path)?,
                _links: None,
            });
        }
        // The PLE shard has a different quantization label. Give the loader
        // conventional sibling names without touching the original files.
        let other = path.with_file_name("Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf");
        ensure!(other.is_file(), "Missing Qwen4 UD-Q6_K_XL PLE shard 2");
        let dir = tempfile::Builder::new()
            .prefix("nexus-gguf-")
            .tempdir_in(path.parent().context("Bad model path")?)?;
        let first = dir.path().join("Qwen4-00001-of-00002.gguf");
        fs::hard_link(path, &first)?;
        fs::hard_link(other, dir.path().join("Qwen4-00002-of-00002.gguf"))?;
        Ok(Self {
            path: std::path::absolute(first)?,
            _links: Some(dir),
        })
    }
}
fn configure(cmd: &mut Command, f: &Files, ctx: usize, cpu: bool) {
    cmd.arg("-m")
        .arg(&f.path)
        .arg("-c")
        .arg(ctx.to_string())
        .arg("-fitc")
        .arg(ctx.to_string());
    if cpu {
        cmd.args(["-ngl", "0", "--device", "none"]);
    } else {
        cmd.args(["-fit", "on", "-fitt", "1024"]);
    }
    if ctx >= 65536 {
        let ty = if ctx >= 262144 { "q4_0" } else { "q8_0" };
        cmd.args([
            "-fa", "on", "-ctk", ty, "-ctv", ty, "-ub", "64", "-b", "256",
        ]);
    }
}
fn memory(text: &str) -> Result<String> {
    let (mut ram, mut vram, mut mapped) = (0u64, 0u64, 0u64);
    for line in text.lines() {
        let mut cols = line.split_whitespace();
        let Some(name) = cols.next() else { continue };
        if !name.starts_with("CUDA") && name != "Host" && name != "CPU" {
            continue;
        }
        let nums = cols.map(str::parse::<u64>).collect::<Result<Vec<_>, _>>()?;
        ensure!(nums.len() == 3, "Bad memory estimate");
        if name.starts_with("CUDA") {
            vram += nums.iter().sum::<u64>();
        } else {
            ram += nums[1] + nums[2];
            mapped += nums[0];
        }
    }
    ensure!(ram + vram + mapped > 0, "No estimate available");
    ensure!(
        vram <= 9536,
        "Estimated VRAM {vram} MiB exceeds 10 GB. Choose a shorter context."
    );
    Ok(format!(
        "Estimated VRAM {:.1} GiB   •   Working RAM {:.1} GiB   •   File-backed weights {:.1} GiB",
        vram as f64 / 1024.,
        ram as f64 / 1024.,
        mapped as f64 / 1024.
    ))
}
pub fn estimate(path: &Path, ctx: usize, cpu: bool) -> Result<String> {
    let f = Files::open(path)?;
    let mut estimate = program("llama-fit-params.exe")?;
    configure(&mut estimate, &f, ctx, cpu);
    if !cpu {
        estimate.args(["-fit", "off", "-ngl", "999"]);
    }
    let out = estimate.args(["-fitp", "on"]).output()?;
    ensure!(out.status.success(), "Memory estimate unavailable");
    memory(&String::from_utf8(out.stdout)?)
}
fn client() -> Result<Client> {
    Ok(Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(2))
        .timeout(Duration::from_secs(600))
        .build()?)
}
pub struct Model {
    child: Child,
    _files: Files,
    url: String,
    key: String,
    ctx: usize,
}
impl Drop for Model {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Model {
    pub fn start(spec: &Spec) -> Result<(Self, String)> {
        let spec = spec.clone();
        thread::spawn(move || Self::launch(&spec))
            .join()
            .map_err(|_| anyhow::anyhow!("GGUF loader stopped"))?
    }
    fn launch(spec: &Spec) -> Result<(Self, String)> {
        let ctx = spec.window();
        let files = Files::open(&spec.path)?;
        let devices = program("llama-server.exe")?
            .arg("--list-devices")
            .output()?;
        let cuda = String::from_utf8_lossy(&devices.stdout).contains("CUDA0:")
            || String::from_utf8_lossy(&devices.stderr).contains("CUDA0:");
        let cpu = !cuda || spec.cpu();
        ensure!(
            cuda || !spec.backend.eq_ignore_ascii_case("cuda"),
            "NVIDIA CUDA device unavailable"
        );
        if !cpu {
            estimate(&spec.path, ctx, false)?;
        }
        let mut cmd = program("llama-server.exe")?;
        configure(&mut cmd, &files, ctx, cpu);
        let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        let key = format!(
            "{:032x}{:032x}",
            rand::random::<u128>(),
            rand::random::<u128>()
        );
        cmd.env("LLAMA_API_KEY", &key).args([
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "-np",
            "1",
            "--no-webui",
            "--no-agent",
            "--offline",
            "--no-mmproj",
            "--no-warmup",
            "-cram",
            "0",
            "--alias",
            "nexus",
        ]);
        {
            cmd.args(["--reasoning", "auto", "--reasoning-format", "deepseek"]);
        }
        let child = cmd.stdout(Stdio::null()).stderr(Stdio::null()).spawn()?;
        let mut model = Self {
            child,
            _files: files,
            url: format!("http://127.0.0.1:{port}"),
            key,
            ctx,
        };
        let http = client()?;
        let start = Instant::now();
        loop {
            ensure!(model.child.try_wait()?.is_none(),"llama.cpp failed to load this model. Check the shards or choose a shorter context.");
            ensure!(
                start.elapsed() < Duration::from_secs(240),
                "GGUF load timed out"
            );
            if let Ok(res) = http
                .get(format!("{}/props", model.url))
                .bearer_auth(&model.key)
                .timeout(Duration::from_secs(3))
                .send()
            {
                if res.status().is_success() {
                    let props = res.json::<Value>()?;
                    ensure!(
                        props["default_generation_settings"]["n_ctx"].as_u64() == Some(ctx as u64),
                        "llama.cpp did not accept the selected context"
                    );
                    break;
                }
            }
            thread::sleep(Duration::from_millis(150));
        }
        let device = if cpu {
            "llama.cpp • CPU"
        } else {
            "llama.cpp • CUDA"
        };
        Ok((model, device.to_owned()))
    }
    pub fn infer(&mut self, data: &Value, emit: impl FnMut(&str) -> bool) -> Result<Value> {
        ensure!(self.child.try_wait()?.is_none(), "Reload the model");
        let msgs = if let Some(m) = data["messages"].as_array() {
            json!(m)
        } else {
            json!([{"role":"user","content":data["prompt"].as_str().context("Missing prompt")?}])
        };
        let mut request = json!({"model":"nexus","messages":msgs,"stream":true,"stream_options":{"include_usage":true},"max_tokens":data["max_tokens"].as_u64().unwrap_or(128).clamp(1,8192),"temperature":0.0});
        let budget = data["thinking_budget"].as_u64().unwrap_or(0).min(1024);
        request["chat_template_kwargs"] = json!({"enable_thinking":budget>0});
        request["thinking_budget_tokens"] = json!(budget);
        for k in ["temperature", "top_p", "seed", "stop"] {
            if !data[k].is_null() {
                request[k] = data[k].clone();
            }
        }

        let url = format!("{}/v1/chat/completions", self.url);
        let key = self.key.clone();
        let ctx = self.ctx;
        stream(request, url, key, ctx, emit)
    }
}
fn stream(
    request: Value,
    url: String,
    key: String,
    ctx: usize,
    mut emit: impl FnMut(&str) -> bool,
) -> Result<Value> {
    let (tx, rx) = mpsc::sync_channel::<String>(1);
    let task = thread::spawn(move || -> Result<Value> {
        let start = Instant::now();
        let res = client()?.post(url).bearer_auth(key).json(&request).send()?;
        if !res.status().is_success() {
            let status = res.status();
            let e = res.json::<Value>().unwrap_or_default();
            bail!(
                "Model request {status} • {}",
                e["error"]["message"]
                    .as_str()
                    .unwrap_or("Check the context length")
            );
        }
        let mut text = String::new();
        let mut usage = Value::Null;
        let mut timings = Value::Null;
        let mut first = None;
        let mut ended = false;
        let mut reason = Value::Null;
        for l in BufReader::new(res).lines() {
            let l = l?;
            let Some(raw) = l.strip_prefix("data: ") else {
                continue;
            };
            if raw == "[DONE]" {
                ended = true;
                break;
            }
            let frame: Value = serde_json::from_str(raw)?;
            if let Some(e) = frame["error"]["message"].as_str() {
                bail!("{e}");
            }
            // Empty notifications let the UI cancel during reasoning without displaying it.
            if frame["choices"][0]["delta"]["reasoning_content"].is_string()
                && tx.send(String::new()).is_err()
            {
                ended = true;
                break;
            }
            if let Some(s) = frame["choices"][0]["delta"]["content"]
                .as_str()
                .filter(|s| !s.is_empty())
            {
                first.get_or_insert_with(|| start.elapsed().as_secs_f64() * 1000.);
                if tx.send(s.to_owned()).is_err() {
                    ended = true;
                    break;
                }
                text.push_str(s);
            }
            if frame["choices"][0]["finish_reason"].is_string() {
                reason = frame["choices"][0]["finish_reason"].clone();
            }
            if frame["usage"].is_object() {
                usage = frame["usage"].clone();
            }
            if frame["timings"].is_object() {
                timings = frame["timings"].clone();
            }
        }
        ensure!(ended, "Model stream interrupted");
        ensure!(
            !text.trim().is_empty(),
            "No answer generated. Increase the response token limit."
        );
        Ok(
            json!({"text":text,"finish_reason":reason,"tokens":usage["completion_tokens"].as_u64().or_else(||timings["predicted_n"].as_u64()).unwrap_or(0),"prompt_tokens":usage["prompt_tokens"],"context":ctx,"ttft_ms":first,"decode_tok_s":timings["predicted_per_second"],"timings":timings}),
        )
    });
    for chunk in rx {
        if !emit(&chunk) {
            break;
        }
    }
    task.join()
        .map_err(|_| anyhow::anyhow!("GGUF request stopped"))?
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn context_options_respect_model_limit() {
        assert_eq!(lengths(131072).last(), Some(&131072));
        assert_eq!(lengths(262144).last(), Some(&262144));
        assert_eq!(lengths(98304).last(), Some(&98304));
        assert!(lengths(0).is_empty());
        assert_eq!(lengths(2 * LONG).last(), Some(&LONG));
    }
    #[test]
    #[ignore = "Requires a local GGUF and its known context length"]
    fn file_context() {
        let path = PathBuf::from(std::env::var_os("NEXUS_TEST_GGUF").unwrap());
        let limit = std::env::var("NEXUS_TEST_LIMIT")
            .unwrap()
            .parse::<usize>()
            .unwrap();
        assert_eq!(context_limit(&path), Some(limit));
        let mut s = Spec::from_path(path);
        s.context = Some(limit);
        assert!(s.validate().is_ok());
        s.context = Some(limit + 256);
        assert!(s.validate().is_err());
    }
    #[test]
    fn memory_separates_mapped_weights() {
        let s = memory("CUDA0 1024 512 512\nHost 3072 768 256").unwrap();
        assert!(s.contains("VRAM 2.0") && s.contains("RAM 1.0") && s.contains("weights 3.0"));
        assert!(memory("error").is_err());
        assert!(memory("CUDA0 8000 1000 536").is_ok());
        assert!(memory("CUDA0 8000 1000 537").is_err());
    }
}

type EstimateKey = (PathBuf, usize, bool);
#[derive(Default)]
pub struct Estimates {
    results: std::collections::HashMap<EstimateKey, (Instant, String)>,
    pending: Option<(EstimateKey, mpsc::Receiver<String>)>,
}
impl Estimates {
    pub fn get(&mut self, spec: &Spec) -> String {
        let key = (spec.path.clone(), spec.window(), spec.cpu());
        if let Some((pending, rx)) = &self.pending {
            if let Ok(text) = rx.try_recv() {
                self.results.insert(pending.clone(), (Instant::now(), text));
                self.pending = None;
            }
        }
        if let Some((t, text)) = self.results.get(&key) {
            if t.elapsed() < Duration::from_secs(180) {
                return text.clone();
            }
        }
        if self.pending.is_none() {
            let (tx, rx) = mpsc::channel();
            let (path, n, cpu) = key.clone();
            thread::spawn(move || {
                let text = estimate(&path, n, cpu)
                    .unwrap_or_else(|e| format!("Memory estimate unavailable • {e}"));
                let _ = tx.send(text);
            });
            self.pending = Some((key, rx));
        }
        "Estimating RAM and VRAM…".into()
    }
}
