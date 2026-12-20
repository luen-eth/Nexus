//! Desktop application entry points. All clients share one registry.
use anyhow::{bail, ensure, Context, Result};
use clap::Parser;
use manager::{Manager, Slot, Spec, MODES};
use nexus_npu::{Runtime, Task};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    future::IntoFuture,
    path::{Path, PathBuf},
    sync::{atomic::AtomicBool, Arc, Mutex},
    time::{Duration, Instant},
};
mod access;
mod api;
mod brand;
mod hub;
#[cfg(windows)]
mod llama;
mod manager;
mod mcp;
#[cfg(any(target_os = "macos", test))]
mod metal;
mod runtime;
mod telemetry;
mod ui;

#[derive(Parser)]
#[command(
    name = "nexus",
    version,
    about = "Nexus Desktop and local model server",
    after_help = "Actions include desktop, probe, register, infer, run, mcp and serve. See the platform guides in docs for examples."
)]
struct Options {
    #[arg(default_value = "desktop")]
    action: String,
    #[arg(long, short)]
    model: Option<PathBuf>,
    #[arg(long)]
    id: Option<String>,
    #[arg(long, default_value = "Auto")]
    backend: String,
    #[arg(long)]
    task: Option<String>,
    #[arg(long, default_value_t = 15)]
    idle: u64,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    #[arg(long)]
    lan: Option<std::net::SocketAddr>,
    #[arg(long)]
    cert: Option<PathBuf>,
    #[arg(long)]
    key: Option<PathBuf>,
    #[arg(long, short)]
    prompt: Option<String>,
    #[arg(long)]
    input: Option<PathBuf>,
    #[arg(long, short = 'n', default_value_t = 128)]
    max_tokens: u32,
    /// Conversation context in tokens (Windows GGUF).
    #[arg(long)]
    context: Option<usize>,
    #[arg(long)]
    load: Vec<String>,
}
pub fn matches() -> bool {
    let args: Vec<_> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        None | Some("desktop" | "serve" | "probe" | "register" | "infer" | "mcp") => true,
        Some("run") => args.iter().enumerate().any(|(idx, s)| {
            let (key, value) = s.split_once('=').unwrap_or_else(|| {
                (
                    s.as_str(),
                    args.get(idx + 1).map(String::as_str).unwrap_or(""),
                )
            });
            match key {
                "--task" | "--id" | "--input" => true,
                "--backend" => {
                    matches!(value.to_ascii_lowercase().as_str(), "npu" | "hybrid")
                        || (cfg!(target_os = "macos") && value.eq_ignore_ascii_case("metal"))
                }
                "--model" | "-m" => {
                    Path::new(value).is_dir()
                        || value.to_ascii_lowercase().ends_with(".onnx")
                        || value.to_ascii_lowercase().ends_with(".xml")
                }
                _ => false,
            }
        }),
        _ => false,
    }
}
#[cfg(windows)]
fn finish_restart() {
    use windows_sys::Win32::System::Threading::{
        OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE,
    };
    if let Ok(value) = std::env::var("NEXUS_RESTART_PARENT") {
        if let Ok(pid) = value.parse::<u32>() {
            unsafe {
                let parent = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
                if !parent.is_null() {
                    WaitForSingleObject(parent, 15000);
                    windows_sys::Win32::Foundation::CloseHandle(parent);
                }
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let previous = exe.with_file_name(".nexus-previous.exe");
        if exe.with_file_name("nexus-installed.txt").is_file() && previous.is_file() {
            let _ = fs::remove_file(previous);
        }
    }
}
pub async fn start() -> Result<()> {
    #[cfg(windows)]
    finish_restart();
    let opts = Options::parse();
    let home = runtime::app_home()?;
    let rt = Runtime::new(runtime::python(&home)?);
    let db = Manager::open(home, rt)?;
    if opts.action == "mcp" {
        return mcp::run(&db);
    }
    if opts.action == "probe" {
        println!("{}", db.probe());
        return Ok(());
    }
    let mut slot = None;
    if let Some(path) = opts.model {
        let mut s = Spec::from_path(std::path::absolute(path)?);
        s.backend = opts.backend;
        s.context = opts.context;
        s.idle = opts.idle;
        if let Some(id) = opts.id {
            s.id = id
        }
        if let Some(task) = opts.task {
            s.task = serde_json::from_value(json!(task.to_lowercase()))?
        }
        let id = s.id.clone();
        let x = db.register(s)?;
        if opts.action == "register" {
            println!("{id}");
            return Ok(());
        }
        db.load(&x)?;
        slot = Some(x);
    } else if let Some(id) = opts.id {
        let x = db.get(&id)?;
        db.load(&x)?;
        slot = Some(x);
    }
    for id in opts.load {
        let x = db.get(&id)?;
        db.load(&x)?;
    }
    let cfg = api::Server {
        port: opts.port,
        lan: opts.lan,
        cert: opts.cert,
        key: opts.key,
        ..Default::default()
    };
    match opts.action.as_str() {
        "run" | "infer" => {
            let x = slot.context("Specify --model or --id")?;
            let v = if let Some(path) = opts.input {
                serde_json::from_slice(&fs::read(path)?)?
            } else {
                let text = opts
                    .prompt
                    .context("Pass --prompt or a JSON --input file")?;
                json!({"prompt":text,"input":text,"max_tokens":opts.max_tokens})
            };
            let out = db.infer(&x, v, |_| true)?;
            println!("{}", json!({"output":out,"model":x.snapshot()}));
            Ok(())
        }
        "serve" => {
            let (tx, rx) = tokio::sync::oneshot::channel();
            tokio::spawn(async move {
                let _ = tokio::signal::ctrl_c().await;
                let _ = tx.send(());
            });
            api::serve(db, cfg, rx, || {}).await
        }
        "desktop" => ui::open(db, cfg),
        _ => bail!("Specify a model with --model"),
    }
}
