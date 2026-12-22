//! Public Hugging Face Hub. Download weights and tokenizer data only.
use super::*;
use reqwest::blocking::Client;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};

use nexus::download::catalog as approved;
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
    pub choice: String,
    pub size: Option<u64>,
    pub vram_mib: u64,
}

pub const GEMMA_12B: &str = "OpenVINO/gemma-4-12B-it-int4-ov";
pub const GEMMA_12B_ID: &str = "Gemma-4-12B-IT-NPU";

fn gemma_12b_profile(spec: &mut Spec) {
    spec.backend = "NPU".into();
    spec.task = Task::Chat;
    spec.id = GEMMA_12B_ID.into();
}

#[cfg(windows)]
#[test]
fn gemma_12b_npu_catalog() -> Result<()> {
    let rows = search("gemma 12b", Device::Npu)?;
    assert!(rows.iter().any(|e| e.id == GEMMA_12B && e.category == Chat));
    assert!(!search("gemma 12b", Device::Gpu)?
        .iter()
        .any(|e| e.id == GEMMA_12B));
    let package = inspect(GEMMA_12B)?;
    assert_eq!(package.size("OpenVINO package"), Some(8003221013));
    let mut spec = Spec::from_path("gemma".into());
    gemma_12b_profile(&mut spec);
    assert_eq!(spec.task, Task::Chat);
    assert_eq!(spec.backend, "NPU");
    assert_eq!(spec.id, GEMMA_12B_ID);
    Ok(())
}

pub fn catalog() -> Vec<Entry> {
    approved()
        .iter()
        .map(|m| Entry {
            id: m.repo.clone(),
            category: classify(&m.repo, ""),
            device: Device::for_path(Path::new(&m.choice)),
            description: m.description.clone(),
            choice: m.choice.clone(),
            vram_mib: m.vram_mib,
            size: package_size(&m.files, &m.choice),
        })
        .collect()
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
        "bonsai",
        "nemotron",
        "muse-glimmer",
        "gpt-oss",
        "chat",
        "instruct",
        "llama",
        "qwen",
        "lfm",
        "smollm",
        "gemma",
        "mistral",
        "deepseek",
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
    let normalize = |s: &str| {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    let terms = query.split_whitespace().map(normalize).collect::<Vec<_>>();
    Ok(catalog()
        .into_iter()
        .filter(|e| {
            device.matches(e.device) && {
                let text = normalize(&format!("{} {:?} {}", e.id, e.category, e.description));
                terms.iter().all(|q| text.contains(q))
            }
        })
        .collect())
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
fn catalog_limits() -> Result<()> {
    assert!(inspect("external/model").is_err());
    assert!(inspect("bartowski/SmolLM2-135M-Instruct-GGUF@main").is_err());
    assert!(!search("smollm 135", Device::Gpu)?.is_empty());
    for m in approved() {
        let p = inspect(&m.repo)?;
        assert!(p.size(&m.choice).is_some_and(|n| n <= 10_000_000_000));
        assert!(p.files.iter().all(|f| safe(name(f))));
        if m.choice.ends_with(".gguf") {
            assert!((1..=9000).contains(&m.vram_mib));
            assert_eq!(p.files.len(), 1);
            assert!(main_gguf(&m.choice, &p.files));
            assert_eq!(p.files[0]["sha256"].as_str().unwrap().len(), 64);
        }
    }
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
    let (id, revision) = repo
        .split_once('@')
        .map_or((repo, None), |(id, r)| (id, Some(r)));
    let m = approved()
        .iter()
        .find(|m| m.repo.eq_ignore_ascii_case(id) && revision.is_none_or(|r| r == m.rev))
        .context("Only models and revisions from the Nexus catalog can be installed")?;
    Ok(Package {
        repo: m.repo.clone(),
        rev: m.rev.clone(),
        files: m.files.clone(),
        options: vec![m.choice.clone()],
    })
}

// Only a verified package can authorize a new registry entry.
pub struct Installed(Spec);
impl Installed {
    pub fn spec(&self) -> &Spec {
        &self.0
    }
}

#[derive(Clone)]
pub struct Downloaded {
    pub repo: String,
    pub choice: String,
    pub folder: PathBuf,
    pub size: u64,
}
// Older installations can have several profiles pointing at one model.
pub fn include_saved(rows: &mut Vec<Downloaded>, spec: &Spec) {
    let path = &spec.path;
    if !path.exists()
        || path
            .components()
            .any(|part| part.as_os_str().to_string_lossy().ends_with(".partial"))
        || rows.iter().any(|r| path.starts_with(&r.folder))
    {
        return;
    }
    fn model_bytes(path: &Path, depth: usize) -> u64 {
        let Ok(m) = path.symlink_metadata() else {
            return 0;
        };
        if m.is_file() {
            return m.len();
        }
        if !m.is_dir() || depth == 0 || path.is_symlink() {
            return 0;
        }
        fs::read_dir(path)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| model_bytes(&e.path(), depth - 1))
            .sum()
    }
    let size = model_bytes(path, 4);
    if size == 0 {
        return;
    }
    let choice = if spec.gguf() {
        path.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    } else if path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
    {
        "ONNX".into()
    } else {
        "OpenVINO package".into()
    };
    rows.push(Downloaded {
        repo: spec.id.clone(),
        folder: path.clone(),
        choice,
        size,
    });
}
#[test]
fn saved_profiles_share_a_download() -> Result<()> {
    let t = tempfile::tempdir()?;
    let path = t.path().join("old.onnx");
    fs::write(&path, [1, 2, 3])?;
    let mut spec = Spec::from_path(path);
    let mut rows = vec![];
    include_saved(&mut rows, &spec);
    spec.id = "alternate".into();
    include_saved(&mut rows, &spec);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].size, 3);
    Ok(())
}
pub fn downloaded(dir: &Path) -> Vec<Downloaded> {
    approved()
        .iter()
        .filter_map(|m| {
            let p = inspect(&m.repo).ok()?;
            let folder = p.folder(dir, &m.choice);
            if !folder.is_dir()
                || !p.files.iter().all(|f| {
                    let path = folder.join(name(f));
                    path.metadata()
                        .is_ok_and(|v| v.is_file() && Some(v.len()) == f["size"].as_u64())
                })
            {
                return None;
            }
            Some(Downloaded {
                repo: m.repo.clone(),
                choice: m.choice.clone(),
                folder,
                size: p.size(&m.choice)?,
            })
        })
        .collect()
}
#[test]
fn disk_inventory_ignores_partial_and_wrong_sizes() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let p = inspect("bartowski/SmolLM2-135M-Instruct-GGUF")?;
    let choice = &p.options[0];
    let root = p.folder(temp.path(), choice);
    fs::create_dir(temp.path().join("test.partial"))?;
    fs::create_dir(&root)?;
    let file = fs::File::create(root.join(choice))?;
    assert!(downloaded(temp.path()).is_empty());
    file.set_len(p.size(choice).unwrap())?;
    let rows = downloaded(temp.path());
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].folder, root);
    Ok(())
}
fn first_shard(n: &str) -> Option<(&str, usize)> {
    let (base, count) = n.strip_suffix(".gguf")?.rsplit_once("-00001-of-")?;
    let total = count.parse::<usize>().ok()?;
    (count.len() == 5 && (2..=512).contains(&total)).then_some((base, total))
}
#[cfg(test)]
fn main_gguf(n: &str, files: &[Value]) -> bool {
    let lower = n.to_ascii_lowercase();
    if !lower.ends_with(".gguf")
        || [
            "mmproj",
            "mtp-",
            "mtp/",
            "dflash",
            "dspark",
            "eagle3",
            "projector",
            "ngram/",
        ]
        .iter()
        .any(|tag| lower.contains(tag))
    {
        return false;
    }
    if let Some((base, count)) = first_shard(n) {
        return (2..=count).all(|i| {
            let wanted = format!("{base}-{i:05}-of-{count:05}.gguf");
            files.iter().any(|f| name(f) == wanted)
        });
    }
    !n.contains("-of-")
}
fn selected(n: &str, choice: &str) -> bool {
    if n == choice || n.starts_with(&format!("{choice}_data")) {
        return true;
    }
    let Some((base, count)) = first_shard(choice) else {
        return false;
    };
    n.strip_prefix(base)
        .and_then(|v| v.strip_prefix('-'))
        .and_then(|v| v.strip_suffix(&format!("-of-{count:05}.gguf")))
        .is_some_and(|v| v.len() == 5 && v.parse::<usize>().is_ok_and(|i| (1..=count).contains(&i)))
}
fn stem(file: &str) -> &str {
    first_shard(file)
        .map(|(base, _)| base)
        .unwrap_or_else(|| file.trim_end_matches(".gguf"))
}
#[cfg(test)]
fn priority(file: &str) -> usize {
    let name = format!("{}.GGUF", stem(file).to_ascii_uppercase());
    if name.ends_with("-Q1_0.GGUF") {
        return 0;
    }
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
    let stem = stem(file);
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
        package_size(&self.files, choice)
    }

    fn folder(&self, dir: &Path, choice: &str) -> PathBuf {
        let ir = choice == "OpenVINO package";
        dir.join(format!(
            "{}-{}-{}",
            self.repo.replace('/', "--"),
            &self.rev[..10],
            if ir {
                "ov".into()
            } else {
                format!("{:x}", Sha256::digest(choice.as_bytes()))[..8].to_string()
            }
        ))
    }
    pub fn install(
        &self,
        dir: &Path,
        choice: &str,
        mut notify: impl FnMut(&str, u64, bool),
    ) -> Result<Installed> {
        ensure!(
            approved().iter().any(|m| m.repo == self.repo
                && m.rev == self.rev
                && m.choice == choice
                && m.files == self.files),
            "Not a catalog package"
        );
        let client = client()?;
        let ir = choice == "OpenVINO package";
        let root = self.folder(dir, choice);
        let stage = dir.join(format!("{}.partial", uuid::Uuid::new_v4()));
        let filename = if ir { "" } else { choice };
        ensure!(
            self.options.iter().any(|v| v == choice) && (ir || safe(choice)),
            "Invalid filename"
        );
        fs::create_dir_all(dir)?;
        let mut completed = 0u64;
        if root.is_dir() {
            for f in &self.files {
                notify(name(f), completed, true);
                let path = root.join(name(f));
                ensure!(
                    path.canonicalize()?.starts_with(dir.canonicalize()?)
                        && path.metadata()?.len() == f["size"].as_u64().context("Missing size")?,
                    "Invalid cached catalog file"
                );
                if let Some(expected) = f["sha256"].as_str() {
                    let mut sha = Sha256::new();
                    std::io::copy(&mut fs::File::open(&path)?, &mut sha)?;
                    ensure!(
                        format!("{:x}", sha.finalize()) == expected,
                        "Cached weight checksum mismatch"
                    );
                }
                completed += path.metadata()?.len();
            }
        } else {
            fs::create_dir(&stage)?;
            let download = (|| -> Result<()> {
                for f in &self.files {
                    let n = name(f);
                    if !safe(n) {
                        continue;
                    }
                    if (ir && !ir_file(n)) || (!ir && !selected(n, choice)) {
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
                        ensure!(written + count as u64 <= total, "File exceeds catalog size");
                        dst.write_all(&buf[..count])?;
                        sha.update(&buf[..count]);
                        written += count as u64;
                        notify(n, completed + written, false);
                    }
                    completed += written;
                    if total > 0 {
                        ensure!(written == total, "Incomplete download")
                    }
                    if let Some(digest) = f["sha256"].as_str() {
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
        if cfg!(windows) && self.repo.eq_ignore_ascii_case(GEMMA_12B) {
            gemma_12b_profile(&mut spec);
        }
        Ok(Installed(spec))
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
    for item in approved() {
        let repo = item.repo.as_str();
        let pkg = inspect(repo)?;
        assert_eq!(inspect(&format!("{repo}@{}", pkg.rev))?.rev, pkg.rev);
        if repo.to_ascii_lowercase().ends_with("gguf") {
            ensure!(pkg.options.iter().any(|name| main_gguf(name, &pkg.files)));
        }
        if repo == "webml/yolov8n" {
            let f = pkg
                .options
                .iter()
                .find(|s| s.ends_with("yolov8n.onnx"))
                .context("Missing detector")?;
            let mut bytes = 0;
            let installed = pkg.install(temp.path(), f, |file, done, cached| {
                assert_eq!(file, f);
                assert!(!cached && done > bytes);
                bytes = done;
            })?;
            assert_eq!(Some(bytes), pkg.size(f));
            let m = installed.spec();
            let db = Manager::open(temp.path().into(), Runtime::new("missing"))?;
            ensure!(db.register(m.clone()).is_err());
            db.save(m.clone(), Some(&installed))?;
            ensure!(m.task == Task::Detect && m.path.metadata()?.len() > 1_000_000);
        }
    }
    Ok(())
}

#[test]
fn gguf_shards_and_auxiliary_files() {
    let a = "Q4/a-Q4_K_M-00001-of-00002.gguf";
    let b = "Q4/a-Q4_K_M-00002-of-00002.gguf";
    assert!(!main_gguf(a, &[]));
    assert!(main_gguf(a, &[json!({"rfilename":b})]));
    assert!(selected(b, a) && !selected("Q4/b-00002-of-00002.gguf", a));
    assert!(variant(a).contains("Q4_K_M"));
    for f in [
        "eagle3-gpt-oss-20b-Q8_0.gguf",
        "MTP/mtp-example.gguf",
        "mmproj-Q8_0.gguf",
        "Bonsai-dspark-Q4_1.gguf",
        b,
    ] {
        assert!(!main_gguf(f, &[]));
    }
}

fn package_size(files: &[Value], choice: &str) -> Option<u64> {
    let mut total = 0u64;
    for item in files {
        let n = name(item);
        if safe(n)
            && (if choice == "OpenVINO package" {
                ir_file(n)
            } else {
                selected(n, choice)
            })
        {
            total = total.checked_add(item["size"].as_u64()?)?;
        }
    }
    (total > 0).then_some(total)
}
