use super::*;
use axum::{
    body::{to_bytes, Body},
    extract::{DefaultBodyLimit, FromRequest, Multipart, Request, State},
    http::{HeaderMap, Method, StatusCode as Code},
    response::{IntoResponse, Response},
    Json, Router,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use std::{
    io,
    net::{IpAddr, SocketAddr},
};
use subtle::ConstantTimeEq;
use tokio_stream::wrappers::ReceiverStream;

#[derive(Clone)]
pub struct Keys {
    pub user: String,
    pub admin: String,
}
impl Keys {
    pub fn from_env() -> Self {
        let key = |k| {
            std::env::var(k)
                .ok()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| uuid::Uuid::new_v4().simple().to_string())
        };
        Self {
            user: std::env::var("NEXUS_API_KEY")
                .unwrap_or_default()
                .trim()
                .to_string(),
            admin: key("NEXUS_ADMIN_KEY"),
        }
    }
    fn role(&self, h: &HeaderMap, home: &Path, local: bool) -> Option<bool> {
        if !h.contains_key("authorization") && !h.contains_key("x-api-key") {
            if !local
                || !self.user.is_empty()
                || h.contains_key("origin")
                || h.contains_key("sec-fetch-site")
            {
                return None;
            }
            let host = h
                .get("host")?
                .to_str()
                .ok()?
                .parse::<axum::http::uri::Authority>()
                .ok()?;
            if !matches!(
                host.host().to_ascii_lowercase().as_str(),
                "localhost" | "127.0.0.1" | "host.docker.internal"
            ) {
                return None;
            }
            return (!access::List::read(home).ok()?.protected).then_some(false);
        }
        let key = h
            .get("authorization")
            .and_then(|s| s.to_str().ok())
            .and_then(|s| s.split_once(' '))
            .filter(|p| p.0.eq_ignore_ascii_case("bearer"))
            .map(|p| p.1)
            .or_else(|| h.get("x-api-key")?.to_str().ok())?;
        if key.is_empty() {
            None
        } else if bool::from(key.as_bytes().ct_eq(self.admin.as_bytes())) {
            Some(true)
        } else if bool::from(key.as_bytes().ct_eq(self.user.as_bytes()))
            || access::List::read(home)
                .ok()?
                .accepts(key, chrono::Utc::now().timestamp())
        {
            Some(false)
        } else {
            None
        }
    }
}
#[derive(Clone)]
pub struct Server {
    pub port: u16,
    pub lan: Option<SocketAddr>,
    pub cert: Option<PathBuf>,
    pub key: Option<PathBuf>,
    pub keys: Keys,
}
impl Default for Server {
    fn default() -> Self {
        Self {
            port: 8080,
            lan: None,
            cert: None,
            key: None,
            keys: Keys::from_env(),
        }
    }
}
#[derive(Clone)]
struct Shared {
    local: bool,
    db: Arc<Manager>,
    keys: Keys,
}
pub async fn serve(
    db: Arc<Manager>,
    cfg: Server,
    stop: tokio::sync::oneshot::Receiver<()>,
    started: impl FnOnce(),
) -> Result<()> {
    ensure!(
        cfg.keys.admin != cfg.keys.user && !cfg.keys.admin.trim().is_empty(),
        "Choose a distinct admin key"
    );
    let local = tokio::net::TcpListener::bind(("127.0.0.1", cfg.port)).await?;
    let router = |local: bool| {
        Router::new()
            .fallback(dispatch)
            .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
            .with_state(Shared {
                local,
                db: db.clone(),
                keys: cfg.keys.clone(),
            })
    };
    let local_serve = axum::serve(local, router(true)).into_future();
    if let Some(addr) = cfg.lan {
        ensure!(
            matches!(addr.ip(),IpAddr::V4(ip) if ip.is_private()||ip.is_loopback()),
            "Choose a private IPv4 address"
        );
        ensure!(
            (cfg.keys.user.is_empty() || cfg.keys.user.len() >= 16) && cfg.keys.admin.len() >= 16,
            "Use at least 16 characters for each network key"
        );
        let _ = rustls::crypto::ring::default_provider().install_default();
        let (cert, key) = match (cfg.cert, cfg.key) {
            (Some(a), Some(b)) => (a, b),
            (None, None) => {
                let dir = db.home.join("tls").join(addr.ip().to_string());
                fs::create_dir_all(&dir)?;
                let (a, b) = (dir.join("certificate.pem"), dir.join("private-key.pem"));
                if !a.exists() || !b.exists() {
                    let pair = rcgen::generate_simple_self_signed(vec![
                        addr.ip().to_string(),
                        "localhost".into(),
                    ])?;
                    #[cfg(unix)]
                    {
                        use std::{io::Write, os::unix::fs::OpenOptionsExt};
                        let mut file = fs::OpenOptions::new()
                            .write(true)
                            .create(true)
                            .truncate(true)
                            .mode(0o600)
                            .open(&b)?;
                        file.write_all(pair.key_pair.serialize_pem().as_bytes())?;
                    }
                    #[cfg(windows)]
                    fs::write(&b, pair.key_pair.serialize_pem())?;
                    fs::write(&a, pair.cert.pem())?;
                }
                (a, b)
            }
            _ => bail!("Choose both the PEM certificate and its private key"),
        };
        let tls = axum_server::tls_rustls::RustlsConfig::from_pem_file(cert, key).await?;
        let handle = axum_server::Handle::new();
        let socket = std::net::TcpListener::bind(addr)?;
        socket.set_nonblocking(true)?;
        let lan = axum_server::from_tcp_rustls(socket, tls)
            .handle(handle.clone())
            .serve(router(false).into_make_service());
        started();
        tokio::select! {r=local_serve=>r?,r=lan=>r?,_=stop=>handle.shutdown()}
    } else {
        started();
        tokio::select! {r=local_serve=>r?,_=stop=>()}
    }
    Ok(())
}
fn error(status: Code, msg: &str) -> Response {
    (
        status,
        Json(json!({"error":{"message":msg,"code":status.as_u16()}})),
    )
        .into_response()
}
fn reply(v: Value) -> Response {
    Json(v).into_response()
}
fn public_slot(s: &Slot) -> Value {
    let mut info = s.snapshot();
    info["object"] = json!("model");
    info["owned_by"] = json!("nexus");
    info["created"] = json!(0);
    info
}
async fn read_request(req: Request) -> Result<Value> {
    if req
        .headers()
        .get("content-type")
        .and_then(|t| t.to_str().ok())
        .unwrap_or("")
        .starts_with("multipart/form-data")
    {
        let mut mp = Multipart::from_request(req, &())
            .await
            .map_err(|_| anyhow::anyhow!("Invalid multipart body"))?;
        let mut v = json!({});
        while let Some(f) = mp.next_field().await? {
            let k = f.name().unwrap_or("").to_owned();
            if k == "file" {
                v["audio"] = json!(STANDARD.encode(f.bytes().await?))
            } else if matches!(k.as_str(), "model" | "language" | "response_format") {
                v[k] = json!(f.text().await?)
            }
        }
        Ok(v)
    } else {
        let body = to_bytes(req.into_body(), 32 * 1024 * 1024).await?;
        Ok(serde_json::from_slice(&body)?)
    }
}
async fn dispatch(State(st): State<Shared>, req: Request) -> Response {
    let Some(admin) = st.keys.role(req.headers(), &st.db.home, st.local) else {
        return error(Code::UNAUTHORIZED, "API key required");
    };
    let db = st.db;
    let route = req.uri().path().to_string();
    let path = route.as_str();
    let slots = db.list();
    if req.method() == Method::GET {
        let models = || {
            slots
                .iter()
                .filter(|s| admin || s.ready())
                .map(|s| public_slot(s))
                .collect::<Vec<_>>()
        };
        return match path {
            "/health" => {
                reply(json!({"status":"ok","model_loaded":slots.iter().any(|s|s.ready())}))
            }
            "/metrics" => reply(json!({"models":models()})),
            "/v1/models" => reply(json!({"object":"list","data":models()})),
            "/v1/model" => {
                if slots.len() == 1 {
                    reply(public_slot(&slots[0]))
                } else {
                    error(Code::CONFLICT, "Select an explicit model ID via /v1/models")
                }
            }
            "/v1/backends" => reply(json!(MODES)),
            "/api/version" => reply(json!({"version":env!("CARGO_PKG_VERSION")})),
            "/api/tags" | "/api/ps" => reply(
                json!({"models":models().into_iter().filter(|m|path=="/api/tags"||matches!(m["state"].as_str(),Some("Ready"|"Running"))).map(|m|json!({"name":m["id"],"model":m["id"],"details":{"family":m["task"]},"device":m["device"]})).collect::<Vec<_>>()}),
            ),
            _ => error(Code::NOT_FOUND, "Unknown endpoint"),
        };
    }
    if req.method() != Method::POST {
        return error(Code::METHOD_NOT_ALLOWED, "Use GET or POST");
    }
    let management = matches!(
        path,
        "/v1/model/load" | "/v1/model/reload" | "/v1/model/unload"
    );
    if management && !admin {
        return error(Code::FORBIDDEN, "Administrator key required");
    }
    if !management
        && !matches!(
            path,
            "/v1/chat/completions"
                | "/v1/completions"
                | "/api/chat"
                | "/api/generate"
                | "/api/embed"
                | "/v1/embeddings"
                | "/v1/audio/transcriptions"
                | "/v1/audio/speech"
                | "/v1/images/generations"
                | "/v1/vision/detect"
                | "/v1/infer"
                | "/api/show"
        )
    {
        return error(Code::NOT_FOUND, "Unknown endpoint");
    }
    let mut v = match read_request(req).await {
        Ok(v) if v.is_object() => v,
        _ => return error(Code::BAD_REQUEST, "Invalid request body"),
    };
    let Some(id) = v["model"].as_str().or(v["name"].as_str()).map(String::from) else {
        return error(Code::BAD_REQUEST, "Specify model ID");
    };
    let Ok(slot) = db.get(&id) else {
        return error(Code::NOT_FOUND, "Unknown model");
    };
    if path == "/api/show" {
        return reply(public_slot(&slot));
    }
    if management {
        let unload = path.ends_with("/unload");
        let res = tokio::task::spawn_blocking(move || -> Result<Value> {
            if unload {
                slot.unload(true)
            } else {
                db.load(&slot)?
            }
            Ok(slot.snapshot())
        })
        .await;
        return match res {
            Ok(Ok(a)) => reply(a),
            Ok(Err(e)) => error(Code::UNPROCESSABLE_ENTITY, &e.to_string()),
            _ => error(Code::INTERNAL_SERVER_ERROR, "Worker error"),
        };
    }
    if !slot.ready() && !admin {
        return error(Code::CONFLICT, "Model is not loaded");
    }
    let task = slot.spec.lock().unwrap().task;
    let expected = match path {
        "/v1/embeddings" | "/api/embed" => Task::Embedding,
        "/v1/audio/transcriptions" => Task::Whisper,
        "/v1/audio/speech" => Task::Speech,
        "/v1/images/generations" => Task::Image,
        "/v1/vision/detect" => Task::Detect,
        "/v1/infer" => Task::Tensor,
        _ if task == Task::Vlm => Task::Vlm,
        _ => Task::Chat,
    };
    if expected != task {
        return error(Code::BAD_REQUEST, "Endpoint does not match the model task");
    }
    if !v["keep_alive"].is_null() && !admin {
        return error(
            Code::FORBIDDEN,
            "Only the administrator can override retention",
        );
    }
    let unload =
        matches!(v["keep_alive"].as_str(), Some("0" | "0s")) || v["keep_alive"].as_i64() == Some(0);
    if !v["keep_alive"].is_null() && !unload {
        return error(
            Code::BAD_REQUEST,
            "Use the desktop idle settings for non-zero retention",
        );
    }
    if unload && v["prompt"].as_str().unwrap_or("").is_empty() && v["messages"].is_null() {
        let _ = tokio::task::spawn_blocking(move || slot.unload(true)).await;
        return reply(json!({"done":true,"done_reason":"unload","model":id}));
    }
    let ollama = path.starts_with("/api/");
    let chat = path.ends_with("/chat") || path.contains("/chat/");
    let stream = matches!(task, Task::Chat | Task::Vlm) && v["stream"].as_bool().unwrap_or(ollama);
    if v["max_tokens"].is_null() {
        v["max_tokens"] = v
            .get("max_completion_tokens")
            .cloned()
            .unwrap_or_else(|| v["options"]["num_predict"].clone())
    }
    if task == Task::Chat
        && v["prompt"].as_str().is_none()
        && !v["messages"].as_array().is_some_and(|a| {
            !a.is_empty()
                && a.iter()
                    .all(|m| m["role"].is_string() && m["content"].is_string())
        })
    {
        return error(Code::BAD_REQUEST, "Provide a text prompt or messages");
    }
    if task == Task::Vlm {
        if let Some(m) = v["messages"].as_array().and_then(|a| a.last()).cloned() {
            if let Some(a) = m["content"].as_array() {
                for part in a {
                    if part["type"] == "text" {
                        v["prompt"] = part["text"].clone()
                    } else if let Some(s) = part["image_url"]["url"]
                        .as_str()
                        .filter(|s| s.starts_with("data:image/"))
                    {
                        v["image"] = json!(s)
                    }
                }
            }
            if m["images"][0].is_string() {
                v["image"] = m["images"][0].clone()
            }
        }
    }
    let stamp = chrono::Utc::now();
    let uid = uuid::Uuid::new_v4().to_string();
    let (tx, rx) = tokio::sync::mpsc::channel::<io::Result<axum::body::Bytes>>(32);
    let job = tokio::task::spawn_blocking(move || {
        // A non-reading client must not monopolize a model and the NPU queue.
        let send = |data: String| {
            let mut msg = Ok(data.into());
            let until = Instant::now() + Duration::from_secs(15);
            loop {
                match tx.try_send(msg) {
                    Ok(()) => return true,
                    Err(tokio::sync::mpsc::error::TrySendError::Full(item))
                        if Instant::now() < until =>
                    {
                        msg = item;
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    _ => return false,
                }
            }
        };
        let frame = |chunk: &str, done: bool| {
            let msg = if ollama {
                let mut item = json!({"model":id,"created_at":stamp.to_rfc3339(),"done":done});
                if chat {
                    item["message"] = json!({"role":"assistant","content":chunk})
                } else {
                    item["response"] = json!(chunk)
                };
                format!("{item}\n")
            } else {
                let mut choice =
                    json!({"index":0,"finish_reason":if done{json!("stop")}else{Value::Null}});
                if chat {
                    choice["delta"] = json!({"role":"assistant","content":chunk})
                } else {
                    choice["text"] = json!(chunk)
                }
                let obj = json!({"id":uid,"created":stamp.timestamp(),"model":id,"object":if chat{"chat.completion.chunk"}else{"text_completion"},"choices":[choice]});
                format!(
                    "data: {obj}\n\n{}",
                    if done { "data: [DONE]\n\n" } else { "" }
                )
            };
            send(msg)
        };
        // Preserve the inference key's loaded-only scope. Admin calls may wake any registered task.
        let result = (|| {
            if admin && !slot.ready() {
                db.load(&slot)?;
            }
            db.infer(&slot, v, |s| !stream || frame(s, false))
        })();
        if unload {
            slot.unload(true)
        }
        let output = match result {
            Ok(o) => o,
            Err(e) => {
                let msg = if admin {
                    e.to_string()
                } else {
                    "Inference failed. Check the input and model limits.".into()
                };
                if stream {
                    let v = json!({"error":msg});
                    let _ = send(if ollama {
                        format!("{v}\n")
                    } else {
                        format!("data: {v}\n\ndata: [DONE]\n\n")
                    });
                }
                return error(Code::UNPROCESSABLE_ENTITY, &msg);
            }
        };
        if stream {
            frame("", true);
            return reply(Value::Null);
        }
        match task {
            Task::Embedding if ollama => reply(json!({"model":id,"embeddings":output["vectors"]})),
            Task::Embedding => reply(
                json!({"object":"list","model":id,"data":output["vectors"].as_array().into_iter().flatten().enumerate().map(|(i,x)|json!({"object":"embedding","index":i,"embedding":x})).collect::<Vec<_>>()}),
            ),
            Task::Chat | Task::Vlm if ollama => {
                let mut obj = json!({"model":id,"created_at":stamp.to_rfc3339(),"done":true,"eval_count":output["tokens"]});
                if chat {
                    obj["message"] = json!({"role":"assistant","content":output["text"]})
                } else {
                    obj["response"] = output["text"].clone()
                }
                reply(obj)
            }
            Task::Chat | Task::Vlm => {
                let mut c = json!({"index":0,"finish_reason":"stop"});
                if chat {
                    c["message"] = json!({"role":"assistant","content":output["text"]})
                } else {
                    c["text"] = output["text"].clone()
                }
                reply(
                    json!({"id":uid,"model":id,"created":stamp.timestamp(),"object":if chat{"chat.completion"}else{"text_completion"},"choices":[c]}),
                )
            }
            Task::Image => {
                reply(json!({"created":stamp.timestamp(),"data":[{"b64_json":output["image"]}]}))
            }
            Task::Speech => (
                [("content-type", "audio/wav")],
                STANDARD
                    .decode(output["audio"].as_str().unwrap_or(""))
                    .unwrap_or_default(),
            )
                .into_response(),
            Task::Whisper => reply(json!({"text":output["text"]})),
            _ => reply(output),
        }
    });
    if stream {
        Response::builder()
            .header(
                "content-type",
                if ollama {
                    "application/x-ndjson"
                } else {
                    "text/event-stream"
                },
            )
            .body(Body::from_stream(ReceiverStream::new(rx)))
            .unwrap()
    } else {
        drop(rx);
        job.await
            .unwrap_or_else(|_| error(Code::INTERNAL_SERVER_ERROR, "Worker error"))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roles() {
        let dir = tempfile::tempdir().unwrap();
        let keys = Keys {
            user: "client".into(),
            admin: "operator".into(),
        };
        let mut h = HeaderMap::new();
        assert_eq!(keys.role(&h, dir.path(), true), None);
        h.insert("x-api-key", "wrong".parse().unwrap());
        assert_eq!(keys.role(&h, dir.path(), true), None);
        h.insert("x-api-key", "client".parse().unwrap());
        assert_eq!(keys.role(&h, dir.path(), true), Some(false));
        h.insert("authorization", "Bearer operator".parse().unwrap());
        assert_eq!(keys.role(&h, dir.path(), true), Some(true));
    }
}

#[test]
fn local_anonymous_only_until_protected() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let keys = Keys {
        user: String::new(),
        admin: "operator".into(),
    };
    let mut h = HeaderMap::new();
    h.insert("host", "127.0.0.1:8080".parse()?);
    let role = |h: &HeaderMap, local| keys.role(h, dir.path(), local);
    assert_eq!(role(&h, true), Some(false));
    assert_eq!(role(&h, false), None);
    h.insert("origin", "https://example.org".parse()?);
    assert_eq!(role(&h, true), None);
    h.remove("origin");
    let secret = access::List::generate(dir.path(), "Test", 24)?;
    assert_eq!(role(&h, true), None);
    h.insert("authorization", format!("Bearer {secret}").parse()?);
    assert_eq!(role(&h, true), Some(false));
    assert_eq!(role(&h, false), Some(false));
    access::List::read(dir.path())?.entries[0].revoke(dir.path())?;
    assert_eq!(role(&h, true), None);
    h.remove("authorization");
    assert_eq!(role(&h, true), None);
    Ok(())
}
