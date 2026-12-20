//! Local MCP over stdio. Only registered text models are callable.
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

fn tools() -> Value {
    let mut tools = vec![
        json!({"name":"list_models","description":"List registered Nexus chat and embedding models in this local session.",
        "inputSchema":{"type":"object","properties":{},"additionalProperties":false}}),
    ];
    for (name, description) in [
        (
            "chat",
            "Send a message to a registered local chat model. Loads it on demand.",
        ),
        (
            "embed",
            "Embed text using a registered local embedding model. Loads it on demand.",
        ),
    ] {
        let mut fields = json!({"model":{"type":"string","minLength":1},"text":{"type":"string","minLength":1,"maxLength":16384}});
        if name == "chat" {
            fields["max_tokens"] =
                json!({"type":"integer","minimum":1,"maximum":2048,"default":128});
        }
        tools.push(json!({"name":name,"description":description,"inputSchema":{
            "type":"object","properties":fields,"required":["model","text"],"additionalProperties":false
        }}));
    }
    json!({"tools":tools})
}

fn call(db: &Manager, name: &str, args: &Value) -> Result<String> {
    let args = args.as_object().context("Expected an arguments object")?;
    if name == "list_models" {
        ensure!(args.is_empty(), "No arguments expected");
        let models: Vec<_> = db
            .list()
            .iter()
            .filter_map(|s| {
                let spec = s.spec.lock().unwrap();
                matches!(spec.task, Task::Chat | Task::Embedding).then(|| {
                    json!({
                        "id":spec.id,"task":spec.task,"backend":spec.backend,"loaded":s.ready()
                    })
                })
            })
            .collect();
        return Ok(json!(models).to_string());
    }
    ensure!(
        args.keys().all(
            |k| matches!(k.as_str(), "model" | "text") || (name == "chat" && k == "max_tokens")
        ),
        "Unknown argument"
    );
    let id = args
        .get("model")
        .and_then(Value::as_str)
        .context("Expected model ID")?;
    let text = args
        .get("text")
        .and_then(Value::as_str)
        .context("Expected text")?;
    ensure!(
        !text.trim().is_empty() && text.chars().count() <= 16384,
        "Expected 1 to 16384 characters"
    );
    let slot = db.get(id)?;
    let task = slot.spec.lock().unwrap().task;
    let input = match (name, task) {
        ("chat", Task::Chat) => {
            let n = args
                .get("max_tokens")
                .map_or(Some(128), Value::as_u64)
                .context("Expected integer max_tokens")?;
            ensure!(
                (1..=2048).contains(&n),
                "Expected max_tokens between 1 and 2048"
            );
            json!({"messages":[{"role":"user","content":text}],"max_tokens":n})
        }
        ("embed", Task::Embedding) => json!({"input":text}),
        _ => bail!("Incompatible model. Call list_models to check the task."),
    };
    if !slot.ready() {
        db.load(&slot)?;
    }
    let out = db.infer(&slot, input, |_| true)?;
    if name == "chat" {
        Ok(out["text"].as_str().context("No chat output")?.to_owned())
    } else {
        Ok(out["vectors"].to_string())
    }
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
            let Some(name @ ("list_models" | "chat" | "embed")) = params["name"].as_str() else {
                return Some(error(id, -32602, "Unknown tool"));
            };
            let empty = json!({});
            let (failed, text) = match call(db, name, params.get("arguments").unwrap_or(&empty)) {
                Ok(s) => (false, s),
                Err(e) => (true, e.to_string()),
            };
            json!({"content":[{"type":"text","text":text}],"isError":failed})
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
            .take(1_048_577)
            .read_until(b'\n', &mut line)?
            == 0
        {
            break;
        }
        ensure!(line.len() <= 1_048_576, "MCP request exceeds 1 MiB");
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
            3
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
