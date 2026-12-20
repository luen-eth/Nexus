//! Local MCP over stdio. Only registered models are callable.
use super::*;
use std::io::{self, BufRead, Read, Write};

const VERSION: &str = "2025-11-25";
pub fn config() -> Result<String> {
    let exe = std::env::current_exe()?;
    Ok(serde_json::to_string_pretty(
        &json!({"mcpServers":{"nexus":{
            "command":exe, "args":["mcp"]
        }}}),
    )?)
}

const MAX_REQUEST: u64 = 32 * 1024 * 1024;
const TOOLS: &[(Task, &str, &str)] = &[
    (
        Task::Chat,
        "chat",
        "Send a message to a registered local chat model.",
    ),
    (
        Task::Embedding,
        "embed",
        "Embed text using a local embedding model.",
    ),
    (
        Task::Whisper,
        "transcribe",
        "Transcribe a base64-encoded PCM WAV recording.",
    ),
    (Task::Speech, "speech", "Synthesize speech as WAV audio."),
    (
        Task::Detect,
        "detect",
        "Detect objects in a base64-encoded JPEG or PNG image.",
    ),
    (
        Task::Image,
        "generate_image",
        "Generate a PNG image from a text prompt.",
    ),
    (
        Task::Vlm,
        "visual_chat",
        "Ask a question about a base64-encoded JPEG or PNG image.",
    ),
    (
        Task::Tensor,
        "infer",
        "Run a tensor model with a map of input names to numeric tensors.",
    ),
];

fn schema(task: Task) -> Value {
    let mut fields = json!({"model":{"type":"string","minLength":1,"maxLength":160}});
    let mut required = vec!["model"];
    if matches!(
        task,
        Task::Chat | Task::Embedding | Task::Speech | Task::Image | Task::Vlm
    ) {
        fields["text"] = json!({"type":"string","minLength":1,"maxLength":16384});
        required.push("text");
    }
    if matches!(task, Task::Chat | Task::Vlm) {
        fields["max_tokens"] = json!({"type":"integer","minimum":1,"maximum":2048,"default":128});
    }
    if matches!(task, Task::Detect | Task::Vlm) {
        fields["image"] = json!({"type":"string","contentEncoding":"base64","minLength":1});
        required.push("image");
    }
    if task == Task::Whisper {
        fields["audio"] = json!({"type":"string","contentEncoding":"base64","contentMediaType":"audio/wav","minLength":1});
        fields["language"] = json!({"type":"string","pattern":"^[a-z]{2,3}$","description":"Optional language code, e.g. tr or en."});
        required.push("audio");
    }
    if task == Task::Tensor {
        fields["inputs"] = json!({"type":"object","minProperties":1,"additionalProperties":{"type":["array","number","boolean"]}});
        required.push("inputs");
    }
    json!({"type":"object","properties":fields,"required":required,"additionalProperties":false})
}

fn tools() -> Value {
    let mut tools = vec![
        json!({"name":"list_models","description":"List all registered Nexus models with their tasks and callable tools. Models load on demand.",
        "inputSchema":{"type":"object","properties":{},"additionalProperties":false}}),
    ];
    for &(task, name, description) in TOOLS {
        tools.push(json!({"name":name,"description":description,"inputSchema":schema(task)}));
    }
    json!({"tools":tools})
}

fn numeric_tensor(v: &Value) -> bool {
    match v {
        Value::Array(a) => !a.is_empty() && a.iter().all(numeric_tensor),
        Value::Number(_) | Value::Bool(_) => true,
        _ => false,
    }
}

fn input(task: Task, args: &Value) -> Result<Value> {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    let schema = schema(task);
    let fields = &schema["properties"];
    ensure!(
        args.as_object()
            .context("Expected arguments")?
            .keys()
            .all(|k| fields.get(k).is_some()),
        "Unknown argument"
    );
    let mut data = json!({});
    if fields.get("text").is_some() {
        let text = args["text"].as_str().context("Expected text")?;
        ensure!(
            !text.trim().is_empty() && text.chars().count() <= 16384,
            "Expected 1 to 16384 characters"
        );
        match task {
            Task::Chat => data["messages"] = json!([{"role":"user","content":text}]),
            Task::Embedding | Task::Speech => data["input"] = json!(text),
            _ => data["prompt"] = json!(text),
        }
    }
    if fields.get("max_tokens").is_some() {
        let n = args
            .get("max_tokens")
            .map_or(Some(128), Value::as_u64)
            .context("Expected integer max_tokens")?;
        ensure!(
            (1..=2048).contains(&n),
            "Expected max_tokens between 1 and 2048"
        );
        data["max_tokens"] = json!(n);
    }
    for key in ["image", "audio"] {
        if fields.get(key).is_some() {
            let raw = STANDARD
                .decode(
                    args[key]
                        .as_str()
                        .with_context(|| format!("Expected {key}"))?,
                )
                .context("Invalid base64 media")?;
            if key == "audio" {
                ensure!(
                    raw.starts_with(b"RIFF") && raw.get(8..12) == Some(&b"WAVE"[..]),
                    "Expected a WAV recording"
                );
            } else {
                ensure!(
                    raw.starts_with(b"\xff\xd8\xff") || raw.starts_with(b"\x89PNG\r\n\x1a\n"),
                    "Expected a JPEG or PNG image"
                );
            }
            data[key] = args[key].clone();
        }
    }
    if let Some(language) = args.get("language") {
        let code = language.as_str().context("Expected language code")?;
        ensure!(
            (2..=3).contains(&code.len()) && code.bytes().all(|b| b.is_ascii_lowercase()),
            "Expected a lowercase language code"
        );
        data["language"] = language.clone();
    }
    if task == Task::Tensor {
        let tensors = args["inputs"]
            .as_object()
            .context("Expected named tensors")?;
        ensure!(
            !tensors.is_empty()
                && tensors
                    .iter()
                    .all(|(k, v)| !k.is_empty() && numeric_tensor(v)),
            "Expected nonempty numeric tensors"
        );
        data["inputs"] = args["inputs"].clone();
    }
    Ok(data)
}

fn text_block(text: impl AsRef<str>) -> Value {
    json!({"type":"text","text":text.as_ref()})
}

fn output(task: Task, out: Value) -> Result<Value> {
    Ok(match task {
        Task::Speech => {
            json!({"type":"audio","mimeType":"audio/wav","data":out["audio"].as_str().context("Missing audio")?})
        }
        Task::Image => {
            json!({"type":"image","mimeType":"image/png","data":out["image"].as_str().context("Missing image")?})
        }
        Task::Chat | Task::Vlm | Task::Whisper => {
            text_block(out["text"].as_str().context("Missing text")?)
        }
        Task::Embedding => text_block(out["vectors"].to_string()),
        Task::Detect => text_block(out["objects"].to_string()),
        Task::Tensor => text_block(out["outputs"].to_string()),
    })
}

fn call(db: &Manager, name: &str, args: &Value) -> Result<Value> {
    let obj = args.as_object().context("Expected an arguments object")?;
    if name == "list_models" {
        ensure!(obj.is_empty(), "No arguments expected");
        let models: Vec<_> = db.list().iter().map(|s| {
            let spec = s.spec.lock().unwrap();
            let tool = TOOLS.iter().find(|t| t.0 == spec.task).map(|t| t.1);
            json!({"id":spec.id,"task":spec.task,"tool":tool,"backend":spec.backend,"loaded":s.ready()})
        }).collect();
        return Ok(text_block(json!(models).to_string()));
    }
    let id = args["model"].as_str().context("Expected model ID")?;
    let slot = db.get(id)?;
    let task = slot.spec.lock().unwrap().task;
    ensure!(
        TOOLS.iter().any(|t| t.0 == task && t.1 == name),
        "Incompatible model. Call list_models to check the task."
    );
    let data = input(task, args)?;
    if !slot.ready() {
        db.load(&slot)?;
    }
    output(task, db.infer(&slot, data, |_| true)?)
}
#[derive(Default)]
enum Phase {
    #[default]
    New,
    Starting,
    Ready,
}

fn error(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}

fn dispatch(db: &Manager, phase: &mut Phase, msg: Value) -> Option<Value> {
    let id = &msg["id"];
    let method = msg["method"].as_str().unwrap_or_default();
    if msg["jsonrpc"] != "2.0"
        || method.is_empty()
        || (msg.get("id").is_some() && !id.is_string() && !id.is_i64() && !id.is_u64())
    {
        return Some(error(&Value::Null, -32600, "Invalid request"));
    }
    if msg.get("id").is_none() {
        if method == "notifications/initialized" && matches!(phase, Phase::Starting) {
            *phase = Phase::Ready;
        }
        return None;
    }
    let params = &msg["params"];
    let result = match method {
        "ping" => json!({}),
        "initialize" if matches!(phase, Phase::New) => {
            let version = match params["protocolVersion"].as_str() {
                Some(v @ ("2024-11-05" | "2025-03-26" | "2025-06-18" | VERSION)) => v,
                Some(_) => VERSION,
                None => return Some(error(id, -32602, "Missing protocolVersion")),
            };
            *phase = Phase::Starting;
            json!({"protocolVersion":version,"capabilities":{"tools":{"listChanged":false}},
                "serverInfo":{"name":"nexus","version":env!("CARGO_PKG_VERSION")}})
        }
        _ if !matches!(phase, Phase::Ready) => {
            return Some(error(id, -32002, "Initialize Nexus first"))
        }
        "tools/list" => tools(),
        "tools/call" => {
            let Some(name) = params["name"]
                .as_str()
                .filter(|n| *n == "list_models" || TOOLS.iter().any(|t| t.1 == *n))
            else {
                return Some(error(id, -32602, "Unknown tool"));
            };
            let empty = json!({});
            let (failed, block) = match call(db, name, params.get("arguments").unwrap_or(&empty)) {
                Ok(s) => (false, s),
                Err(e) => (true, text_block(e.to_string())),
            };
            json!({"content":[block],"isError":failed})
        }
        _ => return Some(error(id, -32601, "Method not found")),
    };
    Some(json!({"jsonrpc":"2.0","id":id,"result":result}))
}

pub fn run(db: &Manager) -> Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut phase = Phase::New;
    let mut line = Vec::new();
    loop {
        line.clear();
        if input
            .by_ref()
            .take(MAX_REQUEST + 1)
            .read_until(b'\n', &mut line)?
            == 0
        {
            break;
        }
        ensure!(
            line.len() as u64 <= MAX_REQUEST,
            "MCP request exceeds 32 MiB"
        );
        let reply = match serde_json::from_slice(&line) {
            Ok(msg) => dispatch(db, &mut phase, msg),
            Err(_) => Some(error(&Value::Null, -32700, "Parse error")),
        };
        if let Some(reply) = reply {
            writeln!(output, "{reply}")?;
            output.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tools_cover_registered_tasks() {
        assert_eq!(TOOLS.len(), manager::TASKS.len());
        for task in manager::TASKS {
            assert_eq!(TOOLS.iter().filter(|t| t.0 == task).count(), 1);
        }
        assert!(input(Task::Detect, &json!({"image":"file:///tmp/photo"})).is_err());
        assert!(input(Task::Whisper, &json!({"audio":"AAAA"})).is_err());
        assert!(input(Task::Chat, &json!({"text":"hi","max_tokens":0})).is_err());
        assert!(input(Task::Tensor, &json!({"inputs":{"x":["bad"]}})).is_err());
    }

    #[test]
    fn media_and_tensor_mapping() -> Result<()> {
        let photo = json!({"image":"iVBORw0KGgo=","text":"describe"});
        assert_eq!(input(Task::Vlm, &photo)?["prompt"], "describe");
        assert_eq!(
            input(Task::Image, &json!({"text":"tree"}))?["prompt"],
            "tree"
        );
        assert_eq!(
            input(Task::Speech, &json!({"text":"hello"}))?["input"],
            "hello"
        );
        let wav = json!({"audio":"UklGRgAAAABXQVZF","language":"tr"});
        assert_eq!(input(Task::Whisper, &wav)?, wav);
        let tensors = json!({"inputs":{"x":[[1,2],[3,4]]}});
        assert_eq!(input(Task::Tensor, &tensors)?, tensors);
        assert_eq!(output(Task::Image, photo)?["mimeType"], "image/png");
        assert_eq!(output(Task::Speech, wav)?["mimeType"], "audio/wav");
        Ok(())
    }

    #[test]
    fn stdio_lifecycle() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let db = Manager::open(dir.path().into(), Runtime::new("missing"))?;
        let mut phase = Phase::New;
        let mut send = |method: &str, params: Value| {
            let mut req = json!({"jsonrpc":"2.0","method":method,"params":params});
            if !method.starts_with("notifications/") {
                req["id"] = json!("test");
            }
            dispatch(&db, &mut phase, req)
        };
        assert_eq!(
            send("tools/list", json!({})).unwrap()["error"]["code"],
            -32002
        );
        let init = send("initialize", json!({"protocolVersion":"2025-06-18"})).unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
        assert!(send("notifications/initialized", json!({})).is_none());
        assert_eq!(
            send("tools/list", json!({})).unwrap()["result"]["tools"]
                .as_array()
                .unwrap()
                .len(),
            9
        );
        let list = send("tools/call", json!({"name":"list_models"})).unwrap();
        assert_eq!(list["result"]["content"][0]["text"], "[]");
        assert_eq!(
            send(
                "tools/call",
                json!({"name":"chat","arguments":{"model":"missing","text":"Hello"}})
            )
            .unwrap()["result"]["isError"],
            true
        );
        assert_eq!(
            send("tools/call", json!({"name":"unknown"})).unwrap()["error"]["code"],
            -32602
        );
        Ok(())
    }
}
