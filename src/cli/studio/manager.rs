use super::*;
#[cfg(not(windows))]
use nexus::backend::BackendType;
#[cfg(not(windows))]
use nexus::engine::{GenerationConfig, InferenceConfig, InferenceEngine};
use nexus_npu::{LoadProgress, Runtime, Session, Task};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use sysinfo::System;

#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Spec {
    pub id: String,
    pub path: PathBuf,
    pub task: Task,
    pub backend: String,
    pub idle: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<usize>,
}
#[cfg(target_os = "macos")]
pub const MODES: [&str; 3] = ["Auto", "Metal", "CPU"];
#[cfg(windows)]
pub const MODES: [&str; 5] = ["Auto", "CPU", "CUDA", "NPU", "Hybrid"];
pub const TASKS: [Task; 8] = [
    Task::Chat,
    Task::Embedding,
    Task::Whisper,
    Task::Speech,
    Task::Detect,
    Task::Image,
    Task::Vlm,
    Task::Tensor,
];
pub fn guess(path: &Path) -> Task {
    let s = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();
    if path.join("openvino_vocoder.xml").exists() {
        Task::Speech
    } else if s.contains("whisper") || path.join("openvino_encoder_model.xml").exists() {
        Task::Whisper
    } else if s.contains("yolo") {
        Task::Detect
    } else if s.contains("embed") || s.contains("bge") || s.contains("minilm") {
        Task::Embedding
    } else if s.contains("tts") || s.contains("kokoro") || s.contains("speecht5") {
        Task::Speech
    } else if path.join("model_index.json").exists() {
        Task::Image
    } else if path
        .join("openvino_text_embeddings_per_layer_model.xml")
        .is_file()
    {
        Task::Chat
    } else if path.join("openvino_vision_embeddings_model.xml").exists() {
        Task::Vlm
    } else if s.ends_with(".onnx") || s.ends_with(".xml") {
        Task::Tensor
    } else {
        Task::Chat
    }
}
impl Spec {
    pub fn from_path(path: PathBuf) -> Self {
        let id = if path.is_dir() {
            path.file_name()
        } else {
            path.file_stem()
        }
        .unwrap_or_default()
        .to_string_lossy()
        .replace(' ', "-");
        Self {
            task: guess(&path),
            id,
            path,
            backend: "Auto".into(),
            idle: 15,
            context: None,
        }
    }
    #[cfg(windows)]
    pub fn cpu(&self) -> bool {
        matches!(
            self.backend.to_ascii_uppercase().as_str(),
            "CPU" | "CPU-SIMD"
        )
    }
    #[cfg(windows)]
    pub fn window(&self) -> usize {
        self.context.unwrap_or_else(|| {
            if llama::qwen(&self.path) {
                llama::LONG
            } else {
                8192
            }
        })
    }
    pub fn gguf(&self) -> bool {
        self.path
            .extension()
            .is_some_and(|v| v.eq_ignore_ascii_case("gguf"))
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.id.is_empty()
                && self.id.len() <= 160
                && !self.id.contains(['/', '\\'])
                && !self.id.chars().any(char::is_control),
            "Choose a valid local model ID"
        );
        ensure!(self.path.exists(), "Missing model");
        ensure!(matches!(self.idle, 0 | 5 | 15 | 30), "Invalid idle timeout");
        let ext = self
            .path
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase();
        ensure!(
            matches!(ext.as_str(), "gguf" | "onnx" | "xml")
                || self.path.join("openvino_model.xml").is_file()
                || self.path.join("openvino_encoder_model.xml").is_file()
                || self.path.join("openvino_language_model.xml").is_file()
                || self.path.join("model_index.json").is_file()
                || self.path.join("openvino_text_encoder.xml").is_file(),
            "Conversion required or incomplete model directory"
        );
        if let Some(n) = self.context {
            ensure!(
                cfg!(windows) && self.gguf() && (512..=1048576).contains(&n) && n % 256 == 0,
                "GGUF context must be a multiple of 256 between 512 and 1M"
            );
        }
        if self.gguf() {
            ensure!(self.task == Task::Chat, "GGUF requires Chat");
            #[cfg(windows)]
            {
                let max = llama::context_limit(&self.path)
                    .context("Missing or invalid GGUF context length")?;
                ensure!(
                    self.window() <= max,
                    "Model supports at most {max} tokens. Edit the conversation context."
                );
            }
        }
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub struct Status {
    pub phase: &'static str,
    pub loading: Option<LoadProgress>,
    pub actual: String,
    pub last: Instant,
    pub latency: f64,
    pub speed: f64,
    pub load_ms: u64,
    pub bytes: Option<u64>,
    pub error: String,
    pub calls: u64,
    pub verified: bool,
}
impl Default for Status {
    fn default() -> Self {
        Self {
            phase: "Unloaded",
            loading: None,
            actual: String::new(),
            last: Instant::now(),
            latency: 0.,
            speed: 0.,
            bytes: None,
            load_ms: 0,
            error: String::new(),
            calls: 0,
            verified: false,
        }
    }
}
impl Status {
    fn start_progress(&mut self, stage: &str) {
        self.loading = Some(LoadProgress {
            stage: stage.to_owned(),
            completed: 0,
            total: 2,
            bytes: false,
        });
    }
}
pub fn remaining(idle: u64, elapsed: u64) -> Option<u64> {
    (idle != 0).then(|| idle.saturating_mul(60).saturating_sub(elapsed))
}
enum Engine {
    #[cfg(windows)]
    Llama(Box<llama::Model>),
    #[cfg(target_os = "macos")]
    Metal(super::metal::Model),
    #[cfg(not(windows))]
    Native(Box<InferenceEngine>),
    Ov(Session),
}
pub struct Slot {
    pub spec: Mutex<Spec>,
    pub status: Mutex<Status>,
    pub pending: AtomicUsize,
    engine: Mutex<Option<Engine>>,
    accepting: AtomicBool,
}
impl Slot {
    fn new(spec: Spec) -> Self {
        Self {
            spec: Mutex::new(spec),
            engine: Mutex::new(None),
            pending: AtomicUsize::new(0),
            status: Mutex::new(Status::default()),
            accepting: AtomicBool::new(false),
        }
    }
    pub fn ready(&self) -> bool {
        self.accepting.load(SeqCst)
    }
    pub fn snapshot(&self) -> Value {
        let spec = self.spec.lock().unwrap().clone();
        let s = self.status.lock().unwrap();
        let mut data = json!({"id":spec.id,"task":spec.task,"requested":spec.backend,"device":s.actual,"device_source":if s.actual.is_empty(){"unavailable"}else if spec.gguf(){"native_backend"}else if s.actual=="NPU + CPU" || matches!(spec.task,Task::Tensor|Task::Detect){"execution_devices"}else{"pipeline_target"},"state":s.phase,"queued":self.pending.load(SeqCst).saturating_sub((s.phase=="Running") as usize),"latency_ms":s.latency,"tokens_per_second":s.speed,"load_ms":s.load_ms,"requests":s.calls,"idle_minutes":spec.idle,"remaining_seconds":if s.phase=="Ready"{remaining(spec.idle,s.last.elapsed().as_secs())}else{None},"npu_allocated_bytes":s.bytes,"validated":s.verified});
        if let Some(progress) = &s.loading {
            data["load_percent"] = json!(progress.percent());
            data["load_stage"] = json!(progress.stage);
        }
        data
    }
    pub fn unload(&self, manual: bool) {
        if manual {
            self.accepting.store(false, SeqCst);
            while self.pending.load(SeqCst) > 0 {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        let Ok(mut engine) = (if manual {
            Ok(self.engine.lock().unwrap())
        } else {
            self.engine.try_lock()
        }) else {
            return;
        };
        let spec = self.spec.lock().unwrap().clone();
        let mut s = self.status.lock().unwrap();
        if !manual
            && (self.pending.load(SeqCst) > 0
                || s.phase != "Ready"
                || remaining(spec.idle, s.last.elapsed().as_secs()) != Some(0))
        {
            return;
        }
        if manual {
            self.accepting.store(false, SeqCst);
        }
        s.phase = if manual { "Unloaded" } else { "Sleeping" };
        s.bytes = None;
        if manual {
            s.actual.clear();
            s.verified = false;
        }
        *engine = None
    }
}
pub struct Manager {
    pub home: PathBuf,
    pub rt: Runtime,
    pub devices: Mutex<Value>,
    pub slots: Mutex<BTreeMap<String, Arc<Slot>>>,
    npu: Mutex<()>,
    files: Mutex<()>,
}
struct Count<'a>(&'a AtomicUsize);
impl Drop for Count<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}
impl Manager {
    pub fn open(home: PathBuf, rt: Runtime) -> Result<Arc<Self>> {
        let file = home.join("models.json");
        let list: Vec<Spec> = if file.exists() {
            serde_json::from_slice(&fs::read(file)?)?
        } else {
            vec![]
        };
        let db = Arc::new(Self {
            slots: Mutex::new(
                list.into_iter()
                    .map(|v| (v.id.clone(), Arc::new(Slot::new(v))))
                    .collect(),
            ),
            home,
            rt,
            devices: Mutex::new(Value::Null),
            npu: Mutex::new(()),
            files: Mutex::new(()),
        });
        let weak = Arc::downgrade(&db);
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(1));
            let Some(m) = weak.upgrade() else { break };
            for s in m.list() {
                s.unload(false)
            }
        });
        Ok(db)
    }
    pub fn probe(&self) -> Value {
        let mut d = self.devices.lock().unwrap();
        if d.is_null() {
            #[cfg(target_os = "macos")]
            {
                let mut host = System::new();
                host.refresh_cpu_all();
                host.refresh_memory();
                *d = json!({"CPU":{"name":host.cpus().first().map(|c|c.brand()).unwrap_or("CPU"),"architecture":std::env::consts::ARCH, "memory_bytes":host.total_memory()}});
                if let Some(device) = super::metal::device() {
                    d["Metal"] = json!({"name":device.description,"backend":device.backend,"memory_bytes":device.memory_total});
                }
            }
            #[cfg(windows)]
            {
                *d = self
                    .rt
                    .probe()
                    .unwrap_or_else(|e| json!({"error":e.to_string()}));
            }
        }
        d.clone()
    }
    pub fn list(&self) -> Vec<Arc<Slot>> {
        self.slots.lock().unwrap().values().cloned().collect()
    }
    pub fn get(&self, id: &str) -> Result<Arc<Slot>> {
        self.slots
            .lock()
            .unwrap()
            .get(id)
            .cloned()
            .context("Unknown model ID")
    }
    // Hardware tests exercise a pre-existing library without enabling imports in the app.
    #[cfg(test)]
    pub fn fixture(&self, spec: Spec) -> Result<Arc<Slot>> {
        spec.validate()?;
        let slot = Arc::new(Slot::new(spec.clone()));
        self.slots.lock().unwrap().insert(spec.id, slot.clone());
        Ok(slot)
    }
    pub fn register(&self, spec: Spec) -> Result<Arc<Slot>> {
        self.save(spec, None)
    }
    pub fn save(&self, spec: Spec, installed: Option<&hub::Installed>) -> Result<Arc<Slot>> {
        spec.validate()?;
        let _guard = self.files.lock().unwrap();
        let mut slots = self.slots.lock().unwrap();
        let slot = if let Some(old) = slots.get(&spec.id) {
            ensure!(
                !old.ready() && old.engine.try_lock().is_ok(),
                "Unload before editing this model"
            );
            ensure!(
                old.spec.lock().unwrap().path == spec.path,
                "Choose another model ID"
            );
            *old.spec.lock().unwrap() = spec;
            old.clone()
        } else {
            ensure!(
                installed.is_some_and(|i| i.spec().path == spec.path),
                "New models must be installed from the Nexus catalog"
            );
            let id = spec.id.clone();
            let x = Arc::new(Slot::new(spec));
            slots.insert(id, x.clone());
            x
        };
        let models: Vec<_> = slots
            .values()
            .map(|s| s.spec.lock().unwrap().clone())
            .collect();
        let tmp = self.home.join("models.json.tmp");
        fs::write(&tmp, serde_json::to_vec_pretty(&models)?)?;
        fs::rename(tmp, self.home.join("models.json"))?;
        Ok(slot)
    }
    fn build(&self, s: &Spec, status: &Mutex<Status>) -> Result<(Engine, String)> {
        s.validate()?;
        let mut sys = System::new();
        sys.refresh_memory();
        let free = sys.available_memory();
        let mode = s.backend.to_ascii_uppercase();
        #[cfg(target_os = "macos")]
        ensure!(
            matches!(mode.as_str(), "AUTO" | "CPU" | "CPU-SIMD") || mode == "METAL" && s.gguf(),
            "Choose Auto or CPU, or use Metal with a supported GGUF model"
        );
        #[cfg(windows)]
        if s.gguf() {
            ensure!(
                matches!(mode.as_str(), "AUTO" | "CPU" | "CPU-SIMD" | "CUDA"),
                "GGUF requires Auto, CUDA or CPU"
            );
            let (m, device) = llama::Model::start(s)?;
            return Ok((Engine::Llama(Box::new(m)), device));
        }
        #[cfg(not(windows))]
        if s.gguf() {
            // sysinfo 0.35 on macOS subtracts compressed pages from free and
            // inactive pages, which can yield zero even for small models.
            // used_memory already counts the compressor and wired pages.
            #[cfg(target_os = "macos")]
            let free = sys.total_memory().saturating_sub(sys.used_memory());
            ensure!(
                fs::metadata(&s.path)?.len() < free,
                "Insufficient available RAM"
            );
            #[cfg(target_os = "macos")]
            if matches!(mode.as_str(), "AUTO" | "METAL") {
                match super::metal::Model::load(&s.path) {
                    Ok(model) => return Ok((Engine::Metal(model), "Metal".into())),
                    Err(err) if mode == "METAL" => {
                        return Err(err.context("Metal model load failed"))
                    }
                    Err(err) => tracing::warn!("Metal unavailable, using CPU: {err}"),
                }
            }
            let b = match mode.as_str() {
                "CUDA" if cfg!(feature = "cuda") => BackendType::Cuda,
                "AUTO" | "CPU" | "CPU-SIMD" => BackendType::CpuSimd,
                _ => bail!("Native GGUF supports CPU or CUDA only"),
            };
            let mut e = InferenceEngine::new(Some(InferenceConfig {
                backend: b,
                max_seq_len: 2048,
                ..Default::default()
            }));
            e.load_model(&s.path)?;
            return Ok((
                Engine::Native(Box::new(e)),
                if b == BackendType::Cuda {
                    "CUDA"
                } else {
                    "CPU"
                }
                .into(),
            ));
        }
        #[cfg(target_os = "macos")]
        ensure!(runtime::python(&self.home)?.is_file(),"This export requires a local OpenVINO interpreter. Set NEXUS_PYTHON or choose a supported GGUF model.");
        let weights = if s.path.is_dir() {
            fs::read_dir(&s.path)?
                .flatten()
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        } else {
            fs::metadata(&s.path)?.len()
        };
        let d = self.probe();
        let available = d["NPU"]["NPU_DEVICE_TOTAL_MEM_SIZE"]
            .as_u64()
            .unwrap_or(free)
            .min(free);
        let available =
            available.saturating_sub(d["NPU"]["NPU_DEVICE_ALLOC_MEM_SIZE"].as_u64().unwrap_or(0));
        // Avoid long, unsupported compiles for CPU-oriented generative exports.
        let prefer_npu = !d["NPU"].is_null()
            && weights < available
            && !matches!(s.task, Task::Image | Task::Vlm | Task::Speech);
        let choices = match mode.as_str() {
            "AUTO" if prefer_npu => vec!["NPU", "CPU"],
            "AUTO" => vec!["CPU"],
            "CUDA" => {
                bail!("CUDA uses the native GGUF engine. Select an OpenVINO device for this model.")
            }
            _ => vec![mode.as_str()],
        };
        let mut errors = Vec::new();
        for dev in choices {
            // Do not keep a percentage from a failed Auto attempt on another device.
            status
                .lock()
                .unwrap()
                .start_progress(&format!("Starting {dev} runtime"));
            match self.rt.load_with_progress(&s.path, s.task, dev, |update| {
                status.lock().unwrap().loading = Some(update);
            }) {
                Ok(ov) => {
                    let actual = ov.info["devices"]
                        .as_array()
                        .context("Missing device report")?
                        .iter()
                        .filter_map(|x| x.as_str())
                        .collect::<Vec<_>>()
                        .join(" + ");
                    return Ok((Engine::Ov(ov), actual));
                }
                Err(e) => errors.push(format!("{dev}: {e}")),
            }
        }
        bail!("{}", errors.join(" / "))
    }
    fn install(&self, slot: &Slot, engine: &mut Option<Engine>) -> Result<()> {
        let spec = slot.spec.lock().unwrap().clone();
        let start = Instant::now();
        {
            let mut st = slot.status.lock().unwrap();
            st.phase = "Loading";
            st.loading = None;
            if !spec.gguf() {
                st.start_progress("Checking model");
            }
            st.error.clear();
        }
        #[cfg(windows)]
        if spec.gguf() {
            *engine = None;
        }
        let result = self.build(&spec, &slot.status);
        let mut st = slot.status.lock().unwrap();
        match result {
            Ok((new, actual)) => {
                *engine = Some(new);
                *st = Status {
                    actual,
                    phase: "Ready",
                    load_ms: start.elapsed().as_millis() as u64,
                    ..Default::default()
                };
                Ok(())
            }
            Err(e) => {
                if engine.is_none() {
                    slot.accepting.store(false, SeqCst);
                }
                st.phase = if engine.is_some() { "Ready" } else { "Failed" };
                st.loading = None;
                st.error = e.to_string();
                Err(e)
            }
        }
    }
    pub fn load(&self, slot: &Slot) -> Result<()> {
        let mut e = slot.engine.lock().unwrap();
        self.install(slot, &mut e)?;
        slot.accepting.store(true, SeqCst);
        Ok(())
    }
    pub fn infer(
        &self,
        slot: &Slot,
        mut data: Value,
        mut emit: impl FnMut(&str) -> bool,
    ) -> Result<Value> {
        ensure!(data.is_object(), "Expected a JSON object");
        let previous = slot.pending.fetch_add(1, SeqCst);
        let _count = Count(&slot.pending);
        ensure!(previous < 16, "Model queue full");
        ensure!(slot.ready(), "Model is unloaded. Load it first.");
        let mut engine = slot.engine.lock().unwrap();
        if engine.is_none() {
            self.install(slot, &mut engine)?
        }
        let actual = slot.status.lock().unwrap().actual.clone();
        let _device = if actual.contains("NPU") {
            Some(self.npu.lock().unwrap())
        } else {
            None
        };
        {
            let mut st = slot.status.lock().unwrap();
            st.phase = "Running";
            st.error.clear();
        }
        let started = Instant::now();
        let result = match engine.as_mut().unwrap() {
            Engine::Ov(w) => {
                if slot.spec.lock().unwrap().task == Task::Vlm && data["prompt"].is_null() {
                    data["prompt"] = data["messages"]
                        .as_array()
                        .and_then(|a| a.last())
                        .map(|m| m["content"].clone())
                        .unwrap_or(Value::Null)
                }
                w.stream(data, &mut emit)
            }
            #[cfg(windows)]
            Engine::Llama(e) => e.infer(&data, emit),
            #[cfg(not(windows))]
            Engine::Native(e) => native(e, &data, emit),
            #[cfg(target_os = "macos")]
            Engine::Metal(model) => model.infer(&data, emit),
        };
        let task = slot.spec.lock().unwrap().task;
        let mut s = slot.status.lock().unwrap();
        s.phase = "Ready";
        s.last = Instant::now();
        s.calls += 1;
        s.latency = started.elapsed().as_secs_f64() * 1000.;
        match &result {
            Ok(v) => {
                s.verified = match task {
                    Task::Chat | Task::Vlm | Task::Whisper => {
                        v["text"].as_str().is_some_and(|t| !t.is_empty())
                    }
                    Task::Embedding => v["vectors"][0].as_array().is_some_and(|a| !a.is_empty()),
                    Task::Detect => v["objects"].is_array(),
                    Task::Tensor => v["outputs"].is_array(),
                    Task::Speech => v["audio"].is_string(),
                    Task::Image => v["image"].is_string(),
                };
                s.speed = v["decode_tok_s"]
                    .as_f64()
                    .filter(|v| v.is_finite() && *v > 0.)
                    .unwrap_or_else(|| {
                        v["tokens"].as_f64().unwrap_or(0.) * 1000. / s.latency.max(0.001)
                    });
                s.bytes = v["allocated"].as_u64();
            }
            Err(e) => {
                s.error = e.to_string();
            }
        }
        result
    }
}
#[cfg(not(windows))]
fn native(e: &mut InferenceEngine, v: &Value, mut emit: impl FnMut(&str) -> bool) -> Result<Value> {
    let tok = e.tokenizer.clone().context("Missing tokenizer")?;
    let text = if let Some(a) = v["messages"].as_array() {
        tok.try_render_chat_messages(
            a.iter().map(|m| {
                (
                    m["role"].as_str().unwrap_or("user"),
                    m["content"].as_str().unwrap_or(""),
                )
            }),
            true,
        )
        .map_err(anyhow::Error::msg)?
    } else {
        v["prompt"].as_str().unwrap_or("").to_owned()
    };
    let tokens = tok.try_encode(&text).map_err(anyhow::Error::msg)?;
    let cfg = GenerationConfig {
        temperature: 0.,
        max_tokens: v["max_tokens"].as_u64().unwrap_or(128).clamp(1, 2048) as usize,
        ..Default::default()
    };
    let mut session = e.start_session(&tokens, &cfg).map_err(anyhow::Error::msg)?;
    let mut output = String::new();
    while !session.finished {
        e.step_session(&mut session).map_err(anyhow::Error::msg)?;
        let now = tok
            .try_decode(session.visible_output())
            .map_err(anyhow::Error::msg)?;
        if let Some(chunk) = now.strip_prefix(&output) {
            if !chunk.is_empty() && !now.ends_with('\u{fffd}') {
                if !emit(chunk) {
                    break;
                }
                output = now;
            }
        }
    }
    Ok(json!({"text":output,"tokens":session.visible_output().len()}))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retention_is_independent() {
        assert_eq!(remaining(0, 5000), None);
        assert_eq!(remaining(5, 299), Some(1));
        assert_eq!(remaining(15, 301), Some(599));
        assert_eq!(remaining(30, 1801), Some(0));
        let a = Slot::new(Spec::from_path("test.onnx".into()));
        a.accepting.store(true, SeqCst);
        {
            let mut status = a.status.lock().unwrap();
            status.phase = "Ready";
            status.last = Instant::now() - Duration::from_secs(901);
        }
        a.pending.store(1, SeqCst);
        a.unload(false);
        assert_eq!(a.snapshot()["state"], "Ready");
        a.pending.store(0, SeqCst);
        a.unload(false);
        assert!(a.ready());
        assert_eq!(a.snapshot()["state"], "Sleeping");
        a.unload(true);
        assert!(!a.ready());
        assert_eq!(a.snapshot()["state"], "Unloaded");
    }
    #[test]
    fn strict_gguf_cannot_route_to_npu() -> Result<()> {
        let d = tempfile::tempdir()?;
        let p = d.path().join("model.gguf");
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend(0u64.to_le_bytes());
        header.extend(1u64.to_le_bytes());
        let key = b"llama.context_length";
        header.extend((key.len() as u64).to_le_bytes());
        header.extend(key);
        header.extend(4u32.to_le_bytes());
        header.extend(8192u32.to_le_bytes());
        fs::write(&p, header)?;
        let mut s = Spec::from_path(p);
        s.backend = "NPU".into();
        let db = Manager::open(d.path().into(), Runtime::new("missing"))?;
        assert!(db.register(s.clone()).is_err());
        let model = Arc::new(Slot::new(s));
        assert!(db.load(&model).is_err());
        assert_eq!(model.snapshot()["state"], "Failed");
        assert!(!model.ready());
        Ok(())
    }
}
