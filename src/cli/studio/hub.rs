//! Public Hugging Face Hub. Download weights and tokenizer data only.
use super::*;
use reqwest::blocking::Client;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};

#[cfg(target_os = "macos")]
pub const CATALOG: [(&str, &str); 1] = [(
    "bartowski/SmolLM2-135M-Instruct-GGUF",
    "Chat  /  GGUF  /  Try Q8_0 on CPU",
)];
#[cfg(windows)]
pub const CATALOG: [(&str, &str); 27] = [
    (
        "OpenVINO/gemma-4-E2B-it-int4-cw-ov",
        "Chat  /  Gemma 4 E2B  /  INT4  /  Experimental NPU",
    ),
    ("OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov", "Chat  /  INT4"),
    ("OpenVINO/Qwen3-0.6B-int4-ov", "Chat  /  INT4"),
    ("OpenVINO/Qwen3-1.7B-int4-ov", "Chat  /  INT4"),
    ("OpenVINO/bge-m3-int8-ov", "Embeddings  /  INT8"),
    (
        "OpenVINO/whisper-base.en-fp16-ov",
        "Speech recognition  /  FP16",
    ),
    (
        "OpenVINO/whisper-small-fp16-ov",
        "Speech recognition  /  FP16",
    ),
    (
        "OpenVINO/whisper-tiny-fp16-ov",
        "Speech recognition  /  FP16",
    ),
    ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "Chat  /  GGUF"),
    ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "Chat  /  GGUF"),
    ("Qwen/Qwen2.5-3B-Instruct-GGUF", "Chat  /  GGUF"),
    ("Qwen/Qwen2.5-7B-Instruct-GGUF", "Chat  /  GGUF"),
    ("Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", "Chat  /  GGUF"),
    (
        "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
        "Chat  /  GGUF",
    ),
    ("bartowski/Llama-3.2-1B-Instruct-GGUF", "Chat  /  GGUF"),
    ("bartowski/Llama-3.2-3B-Instruct-GGUF", "Chat  /  GGUF"),
    ("bartowski/Mistral-7B-Instruct-v0.3-GGUF", "Chat  /  GGUF"),
    ("bartowski/SmolLM2-1.7B-Instruct-GGUF", "Chat  /  GGUF"),
    ("bartowski/SmolLM2-135M-Instruct-GGUF", "Chat  /  GGUF"),
    ("bartowski/SmolLM2-360M-Instruct-GGUF", "Chat  /  GGUF"),
    ("OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov", "Chat  /  INT4"),
    ("OpenVINO/bge-base-en-v1.5-int8-ov", "Embeddings  /  INT8"),
    ("OpenVINO/whisper-base-fp16-ov", "Speech recognition"),
    ("webml/yolov8n", "Object detection  /  ONNX"),
    (
        "llmware/speech-t5-tts-ov",
        "Speech synthesis  /  CPU recommended",
    ),
    (
        "OpenVINO/stable-diffusion-v1-5-int8-ov",
        "Image generation  /  Experimental",
    ),
    (
        "OpenVINO/Qwen3-VL-2B-Instruct-int4-ov",
        "Visual chat  /  Experimental",
    ),
];
fn client() -> Result<Client> {
    Ok(Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(3600))
        .user_agent("NexusDesktop/0.3")
        .build()?)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    All,
    Chat,
    Audio,
    Video,
    Embedding,
    Image,
    Other,
}
use Category::*;

pub const FILTERS: [Category; 7] = [All, Chat, Audio, Video, Embedding, Image, Other];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Gpu,
    Npu,
}

impl Device {
    pub fn for_path(path: &Path) -> Self {
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
        {
            Self::Gpu
        } else {
            Self::Npu
        }
    }
    pub fn matches(self, device: Self) -> bool {
        !cfg!(windows) || self == device
    }
}

pub struct Entry {
    pub device: Device,
    pub id: String,
    pub category: Category,
    pub description: String,
}

pub fn catalog() -> Vec<Entry> {
    let mut entries: Vec<_> = CATALOG
        .iter()
        .map(|&(id, desc)| Entry {
            id: id.into(),
            category: classify(id, ""),
            device: if id.ends_with("GGUF") {
                Device::Gpu
            } else {
                Device::Npu
            },
            description: desc.into(),
        })
        .collect();
    entries.push(Entry {
        id: "Wan-AI/Wan2.1-T2V-1.3B-Diffusers".into(),
        category: Video,
        device: Device::Gpu,
        description: "Text to video".into(),
    });
    entries
}

fn classify(id: &str, tag: &str) -> Category {
    match tag {
        t if t.contains("video") => return Video,
        t if t.contains("audio") || t.contains("speech") => return Audio,
        "feature-extraction" | "sentence-similarity" => return Embedding,
        "text-generation" | "text2text-generation" | "image-text-to-text" | "conversational" => {
            return Chat
        }
        t if t.contains("image") || t == "object-detection" => return Image,
        _ => {}
    }
    let name = id.rsplit('/').next().unwrap_or(id).to_ascii_lowercase();
    let has = |words: &[&str]| words.iter().any(|word| name.contains(word));
    if has(&["video", "t2v", "i2v"]) {
        Video
    } else if has(&["embed", "bge-", "minilm", "e5-"]) {
        Embedding
    } else if has(&["whisper", "speech", "tts", "audio", "wav2vec"]) {
        Audio
    } else if has(&["yolo", "stable-diffusion", "sdxl"]) {
        Image
    } else if has(&[
        "chat", "instruct", "llama", "qwen", "lfm", "smollm", "gemma", "mistral", "deepseek",
    ]) {
        Chat
    } else {
        Other
    }
}

#[test]
fn model_categories() {
    assert_eq!(Device::for_path(Path::new("model.GGUF")), Device::Gpu);
    assert_eq!(Device::for_path(Path::new("model.onnx")), Device::Npu);
    assert_eq!(Device::for_path(Path::new("OpenVINO")), Device::Npu);
    #[cfg(windows)]
    for device in [Device::Gpu, Device::Npu] {
        assert!(
            catalog()
                .iter()
                .filter(|e| device.matches(e.device))
                .count()
                >= 12
        );
    }
    assert_eq!(classify("Qwen3-Embedding", "feature-extraction"), Embedding);
    assert_eq!(classify("x", "automatic-speech-recognition"), Audio);
    assert_eq!(classify("x", "image-to-video"), Video);
    assert_eq!(classify("x", "image-text-to-text"), Chat);
    assert!(catalog().iter().all(|e| e.category != Other));
}

pub fn repository(input: &str) -> Option<String> {
    let text = input.trim().trim_end_matches('/');
    let slug = text.strip_prefix("https://huggingface.co/").unwrap_or(text);
    let slug = slug.split(['?', '#']).next()?;
    let (repo, rev) = slug
        .split_once("/tree/")
        .or_else(|| slug.split_once('@'))
        .unwrap_or((slug, ""));
    (repo.split('/').count() == 2
        && safe(repo)
        && (rev.is_empty() || (safe(rev) && !rev.contains('/'))))
    .then(|| {
        if rev.is_empty() {
            repo.to_owned()
        } else {
            format!("{repo}@{rev}")
        }
    })
}

pub fn search(query: &str, device: Device) -> Result<Vec<Entry>> {
    let client = client()?;
    let terms = query.split_whitespace().collect::<Vec<_>>().join(" ");
    let filters: &[&str] = match device {
        Device::Gpu => &["gguf"],
        Device::Npu => &["openvino", "onnx"],
    };
    let mut entries = vec![];
    let mut seen = std::collections::HashSet::new();
    let mut problem = None;
    for &format in filters {
        let result = client
            .get("https://huggingface.co/api/models")
            .query(&[
                ("search", terms.as_str()),
                ("filter", format),
                ("limit", "60"),
                ("sort", "downloads"),
            ])
            .timeout(Duration::from_secs(18))
            .send()
            .and_then(|r| r.error_for_status())
            .and_then(|r| r.json::<Vec<Value>>());
        let results = match result {
            Ok(v) => v,
            Err(e) => {
                problem = Some(e);
                continue;
            }
        };
        for x in results {
            let Some(id) = x["id"].as_str() else { continue };
            if !seen.insert(id.to_ascii_lowercase()) {
                continue;
            }
            let tag = x["pipeline_tag"].as_str().unwrap_or("");
            let label = match format {
                "gguf" => "GGUF",
                "onnx" => "ONNX",
                _ => "OpenVINO",
            };
            entries.push(Entry {
                id: id.into(),
                device,
                category: classify(id, tag),
                description: if tag.is_empty() {
                    label.into()
                } else {
                    format!("{}  /  {}", label, tag.replace('-', " "))
                },
            });
        }
    }
    if entries.is_empty() {
        if let Some(err) = problem {
            return Err(err.into());
        }
    }
    Ok(entries)
}

#[test]
fn repository_inputs() {
    assert_eq!(
        repository(" https://huggingface.co/OpenVINO/whisper-base-fp16-ov/tree/main "),
        Some("OpenVINO/whisper-base-fp16-ov@main".into())
    );
    assert_eq!(
        repository("org/model@rev").as_deref(),
        Some("org/model@rev")
    );
    assert!(repository("llama 3").is_none());
    assert!(repository("org/../model").is_none());
}

#[test]
#[ignore = "Queries Hugging Face metadata only"]
fn discovery_live() -> Result<()> {
    assert!(search("whisper", Device::Npu)?
        .iter()
        .any(|e| e.category == Audio && e.id.starts_with("OpenVINO/")));
    assert!(search("muse-glimmer", Device::Gpu)?
        .iter()
        .any(|e| e.id == "unsloth/Muse-Glimmer-1.5-30B-GGUF"));
    let p = inspect("unsloth/Muse-Glimmer-1.5-30B-GGUF")?;
    assert!(p.options.len() > 4 && p.size(&p.options[0]).is_some());
    assert!(p.options[0].contains("Q4_K_M"));
    Ok(())
}

fn safe(name: &str) -> bool {
    !name.is_empty()
        && name.split('/').all(|s| {
            !s.is_empty()
                && !s.starts_with('.')
                && !s.ends_with('.')
                && s.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
                && !matches!(
                    s.split('.')
                        .next()
                        .unwrap_or("")
                        .to_ascii_uppercase()
                        .as_str(),
                    "NUL"
                        | "CON"
                        | "PRN"
                        | "AUX"
                        | "LPT1"
                        | "COM1"
                        | "LPT2"
                        | "COM2"
                        | "LPT3"
                        | "COM3"
                        | "LPT4"
                        | "COM4"
                        | "LPT5"
                        | "COM5"
                        | "LPT6"
                        | "COM6"
                        | "LPT7"
                        | "COM7"
                        | "LPT8"
                        | "COM8"
                        | "LPT9"
                        | "COM9"
                )
        })
}
#[derive(Clone, Debug)]
pub struct Package {
    pub repo: String,
    pub rev: String,
    files: Vec<Value>,
    pub options: Vec<String>,
}
fn name(x: &Value) -> &str {
    x["rfilename"].as_str().unwrap_or("")
}
pub fn inspect(repo: &str) -> Result<Package> {
    let (repo, suffix) = if let Some((repo, revision)) = repo.split_once('@') {
        ensure!(
            safe(revision) && !revision.contains('/'),
            "Expected a tag or a commit hash"
        );
        (repo, format!("/revision/{revision}"))
    } else {
        (repo, String::new())
    };
    ensure!(
        safe(repo) && repo.split('/').count() == 2,
        "Expected owner/model"
    );
    let response: Value = client()?
        .get(format!(
            "https://huggingface.co/api/models/{repo}{suffix}?blobs=true"
        ))
        .send()?
        .error_for_status()?
        .json()?;
    let files = response["siblings"].as_array().context("No files")?.clone();
    let rev = response["sha"]
        .as_str()
        .context("No public revision")?
        .to_string();
    ensure!(
        rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit()),
        "Invalid revision"
    );
    let mut options: Vec<String> = Vec::new();
    if files.iter().any(|x| name(x).ends_with(".xml")) {
        options.push("OpenVINO package".into());
    }
    for f in &files {
        let n = name(f);
        // The installer downloads a single GGUF file, never a partial shard.
        if safe(n)
            && (n.ends_with(".onnx")
                || (n.ends_with(".gguf") && !n.contains("-of-") && !n.contains("mmproj")))
        {
            options.push(n.into())
        }
    }
    ensure!(
        !options.is_empty(),
        "Conversion required. Choose an IR, ONNX or GGUF package."
    );
    options.sort_by_key(|n| priority(n));
    Ok(Package {
        repo: repo.into(),
        rev,
        files,
        options,
    })
}
fn priority(file: &str) -> usize {
    let name = file.to_ascii_uppercase();
    [
        "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q4_0", "Q3_K_M",
    ]
    .iter()
    .position(|k| name.ends_with(&format!("-{k}.GGUF")))
    .unwrap_or(20)
}
pub fn variant(file: &str) -> String {
    if !file.ends_with(".gguf") {
        return file.to_owned();
    }
    let stem = file.trim_end_matches(".gguf");
    let code = stem.rsplit('-').next().unwrap_or(stem);
    let quality = match code.to_ascii_uppercase().as_str() {
        "Q4_K_M" | "Q4_K_S" | "Q4_0" => "Balanced",
        "Q5_K_M" | "Q5_K_S" | "Q6_K" => "Higher precision",
        "Q8_0" | "F16" | "BF16" | "F32" => "Large",
        v if v.starts_with("IQ") || v.starts_with("Q2") || v.starts_with("Q3") => "Compact",
        _ => "GGUF",
    };
    let suffix = if stem.contains("-UD-") {
        format!("UD-{code}")
    } else {
        code.into()
    };
    format!("{suffix}  /  {quality}")
}
#[test]
fn file_order() {
    assert!(priority("m-Q4_K_M.gguf") < priority("m-BF16.gguf"));
    assert!(variant("m-UD-IQ2_M.gguf").contains("UD-IQ2_M"));
}
fn ir_file(n: &str) -> bool {
    ["xml", "bin", "json", "txt", "model", "jinja", "tiktoken"]
        .contains(&n.rsplit('.').next().unwrap_or(""))
        && !n.starts_with("pytorch_model")
}
impl Package {
    pub fn size(&self, choice: &str) -> Option<u64> {
        let mut total = 0u64;
        for item in &self.files {
            let n = name(item);
            if safe(n)
                && (if choice == "OpenVINO package" {
                    ir_file(n)
                } else {
                    n == choice || n.starts_with(&format!("{choice}_data"))
                })
            {
                total = total.checked_add(item["size"].as_u64()?)?;
            }
        }
        (total > 0).then_some(total)
    }

    pub fn install(
        &self,
        dir: &Path,
        choice: &str,
        mut notify: impl FnMut(String),
    ) -> Result<Spec> {
        let client = client()?;
        let ir = choice == "OpenVINO package";
        let root = dir.join(format!(
            "{}-{}-{}",
            self.repo.replace('/', "--"),
            &self.rev[..10],
            if ir {
                "ov".into()
            } else {
                format!("{:x}", Sha256::digest(choice.as_bytes()))[..8].to_string()
            }
        ));
        let stage = dir.join(format!("{}.partial", uuid::Uuid::new_v4()));
        let filename = if ir { "" } else { choice };
        ensure!(ir || safe(choice), "Invalid filename");
        fs::create_dir_all(dir)?;
        if !root.is_dir() {
            fs::create_dir(&stage)?;
            let download = (|| -> Result<()> {
                for f in &self.files {
                    let n = name(f);
                    if !safe(n) {
                        continue;
                    }
                    if (ir && !ir_file(n))
                        || (!ir && n != choice && !n.starts_with(&format!("{choice}_data")))
                    {
                        continue;
                    }
                    let path = stage.join(n);
                    fs::create_dir_all(path.parent().unwrap())?;
                    let mut dst = fs::File::create_new(&path)?;
                    let mut res = client
                        .get(format!(
                            "https://huggingface.co/{}/resolve/{}/{n}",
                            self.repo, self.rev
                        ))
                        .send()?
                        .error_for_status()?;
                    let mut sha = Sha256::new();
                    let mut buf = vec![0; 262144];
                    let mut written = 0u64;
                    let total = f["size"].as_u64().or(res.content_length()).unwrap_or(0);
                    loop {
                        let count = res.read(&mut buf)?;
                        if count == 0 {
                            break;
                        }
                        dst.write_all(&buf[..count])?;
                        sha.update(&buf[..count]);
                        written += count as u64;
                        notify(format!(
                            "{n}   {:.1} / {:.1} MB",
                            written as f64 / 1e6,
                            total as f64 / 1e6
                        ))
                    }
                    if total > 0 {
                        ensure!(written == total, "Incomplete download")
                    }
                    if let Some(digest) = f["lfs"]["sha256"].as_str() {
                        ensure!(
                            format!("{:x}", sha.finalize()) == digest,
                            "Weight checksum mismatch"
                        )
                    }
                }
                fs::rename(&stage, &root)?;
                Ok(())
            })();
            if download.is_err() {
                let _ = fs::remove_dir_all(&stage);
            }
            download?;
        }
        let mut path = root.join(filename);
        if ir
            && !path.join("openvino_model.xml").exists()
            && !path.join("openvino_encoder_model.xml").exists()
            && !path.join("openvino_language_model.xml").exists()
            && !path.join("model_index.json").exists()
        {
            if let Some(x) = self
                .files
                .iter()
                .find(|x| safe(name(x)) && name(x).ends_with(".xml"))
            {
                path = root.join(name(x));
            }
        }
        let mut spec = Spec::from_path(path);
        if ir {
            spec.id = self.repo.split('/').next_back().unwrap().into();
        }
        if ir && spec.path.is_dir() {
            spec.task = super::manager::guess(&spec.path);
        }
        if cfg!(windows)
            && self
                .repo
                .eq_ignore_ascii_case("OpenVINO/gemma-4-E2B-it-int4-cw-ov")
        {
            spec.backend = "NPU".into();
            spec.id = "Gemma-4-E2B-IT-NPU".into();
        }
        Ok(spec)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn file_filter() {
        for x in [
            "../escape",
            "a/../b",
            "C:/a",
            "a\\b",
            "NUL.bin",
            ".git/config",
        ] {
            assert!(!safe(x))
        }
        assert!(safe("A/B-2.1_Q8.onnx"))
    }
}
#[test]
#[ignore = "Downloads a public ONNX model from Hugging Face"]
fn hub_download() -> Result<()> {
    let temp = tempfile::tempdir()?;
    ensure!(search("webml/yolov8n", Device::Npu)?
        .iter()
        .any(|s| s.id == "webml/yolov8n"));
    for (repo, _) in CATALOG {
        let pkg = inspect(repo)?;
        assert_eq!(inspect(&format!("{repo}@{}", pkg.rev))?.rev, pkg.rev);
        if repo.ends_with("GGUF") {
            ensure!(pkg.options.iter().any(|name| name.ends_with("Q8_0.gguf")));
        }
        if repo == "webml/yolov8n" {
            let f = pkg
                .options
                .iter()
                .find(|s| s.ends_with("yolov8n.onnx"))
                .context("Missing detector")?;
            let m = pkg.install(temp.path(), f, |_| {})?;
            ensure!(m.task == Task::Detect && m.path.metadata()?.len() > 1_000_000);
        }
    }
    Ok(())
}
