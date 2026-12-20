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
pub const CATALOG: [(&str, &str); 7] = [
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
pub fn search(query: &str) -> Result<Vec<String>> {
    let results: Vec<Value> = client()?
        .get("https://huggingface.co/api/models")
        .query(&[("search", query), ("limit", "25")])
        .send()?
        .error_for_status()?
        .json()?;
    Ok(results
        .into_iter()
        .filter_map(|x| x["id"].as_str().map(String::from))
        .collect())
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
    let mut options = Vec::new();
    if files.iter().any(|x| name(x).ends_with(".xml")) {
        options.push("OpenVINO package".into());
    }
    for f in &files {
        let n = name(f);
        if safe(n) && (n.ends_with(".onnx") || n.ends_with(".gguf")) {
            options.push(n.into())
        }
    }
    ensure!(
        !options.is_empty(),
        "Conversion required. Choose an IR, ONNX or GGUF package."
    );
    Ok(Package {
        repo: repo.into(),
        rev,
        files,
        options,
    })
}
impl Package {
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
                    let supported = ["xml", "bin", "json", "txt", "model", "jinja", "tiktoken"]
                        .contains(&n.rsplit('.').next().unwrap_or(""));
                    if (ir && (!supported || n.starts_with("pytorch_model")))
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
    ensure!(search("webml/yolov8n")?
        .iter()
        .any(|s| s == "webml/yolov8n"));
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
