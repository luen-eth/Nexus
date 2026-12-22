use super::*;
use sound::{Mic, Playback};

#[derive(Default)]
pub(super) struct Voice {
    pub(super) files: bool,
    mic: Option<Mic>,
    player: Option<Playback>,
    recognition: String,
    chat: String,
    history: Vec<(String, String)>,
    waveform: std::collections::VecDeque<f32>,
    status: String,
    error: String,
    job: Option<mpsc::Receiver<Update>>,
    cancelled: Arc<AtomicBool>,
    last_audio: Option<Vec<u8>>,
    muted: bool,
    tick: Option<Instant>,
}
enum Update {
    Stage(&'static str),
    Answer(String, String, String),
    Done(Option<Vec<u8>>),
    Error(String),
}
struct Turn {
    recognition: String,
    chat: String,
    language: &'static str,
    previous: Option<(String, String)>,
    wav: Vec<u8>,
    muted: bool,
}
fn load(db: &Manager, id: &str, task: Task) -> Result<Arc<Slot>> {
    let slot = db.get(id)?;
    ensure!(
        slot.spec.lock().unwrap().task == task,
        "Choose a compatible model"
    );
    if !slot.ready() {
        db.load(&slot)
            .with_context(|| format!("Cannot load {id}"))?;
    }
    Ok(slot)
}
pub(super) fn english_only(spec: &Spec) -> bool {
    let name = spec
        .path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();
    name.contains(".en-") || name.ends_with(".en") || spec.id.contains(".en-")
}
fn turn(db: &Manager, request: Turn, tx: &mpsc::Sender<Update>, cancel: &AtomicBool) -> Result<()> {
    let active = || !cancel.load(Ordering::Relaxed);
    let send = |event| -> Result<()> {
        ensure!(active(), "Cancelled");
        tx.send(event).map_err(|_| anyhow::anyhow!("Audio closed"))
    };
    send(Update::Stage("Transcribing…"))?;
    let stt = load(db, &request.recognition, Task::Whisper)?;
    let mut input = json!({"audio":STANDARD.encode(request.wav)});
    if !english_only(&stt.spec.lock().unwrap()) {
        input["language"] = json!(request.language);
    }
    ensure!(active(), "Cancelled");
    let out = db.infer(&stt, input, |_| active())?;
    let heard = out["text"].as_str().unwrap_or("").trim();
    ensure!(!heard.is_empty(), "No speech recognized. Try again.");
    send(Update::Stage("Thinking…"))?;
    let chat = load(db, &request.chat, Task::Chat)?;
    let instruction=match request.language {
        "tr"=>"Sen bir sesli asistansın. Soruyu kısa ve doğru bir Türkçe cümleyle cevapla. Bilmiyorsan bilmiyorum de.",
        "de"=>"Antworte auf Deutsch in einem kurzen Satz.",
        "fr"=>"Réponds en français en une phrase courte.",
        "ru"=>"Ответь по-русски одним коротким предложением.",
        _=>"Answer in one short spoken sentence in English.",
    };
    let mut messages = vec![json!({"role":"system","content":instruction})];
    if let Some((user, response)) = request.previous {
        messages.push(json!({"role":"user","content":user.chars().take(180).collect::<String>()}));
        messages.push(
            json!({"role":"assistant","content":response.chars().take(220).collect::<String>()}),
        );
    }
    messages.push(json!({"role":"user","content":heard}));
    ensure!(active(), "Cancelled");
    let response = db.infer(&chat, json!({"messages":messages,"max_tokens":120}), |_| {
        active()
    })?;
    let text = response["text"]
        .as_str()
        .unwrap_or("")
        .rsplit("</think>")
        .next()
        .unwrap_or("")
        .trim();
    ensure!(
        !text.is_empty() && !text.starts_with("<think>"),
        "No spoken answer. Try a shorter question or a non-reasoning chat model."
    );
    let a = stt.status.lock().unwrap().actual.clone();
    let b = chat.status.lock().unwrap().actual.clone();
    send(Update::Answer(
        heard.into(),
        text.into(),
        format!("Speech • {a}     Chat • {b}"),
    ))?;
    if request.muted {
        return send(Update::Done(None));
    }
    send(Update::Stage("Preparing speech…"))?;
    let spoken = text.replace(['*', '#', '`'], "");
    let audio = sound::speak(&spoken, request.language)?;
    send(Update::Done(Some(audio)))
}

impl Voice {
    pub(super) fn busy(&self) -> bool {
        self.mic.is_some() || self.job.is_some() || self.player.is_some()
    }
    pub(super) fn stop(&mut self) {
        self.mic = None;
        self.player = None;
        self.cancelled.store(true, Ordering::Relaxed);
        self.job = None;
        self.status.clear();
        self.waveform.clear();
    }
    pub(super) fn reset(&mut self) {
        self.stop();
        self.history.clear();
        self.last_audio = None;
        self.error.clear();
    }
    fn play(&mut self) {
        if let Some(bytes) = &self.last_audio {
            match Playback::play(bytes.clone()) {
                Ok(player) => self.player = Some(player),
                Err(e) => self.error = format!("Check your speakers • {e}"),
            }
        }
    }
    fn poll(&mut self) {
        while let Some(rx) = &self.job {
            match rx.try_recv() {
                Ok(Update::Stage(status)) => self.status = status.into(),
                Ok(Update::Answer(heard, reply, devices)) => {
                    self.history.push((heard, reply));
                    if self.history.len() > 12 {
                        self.history.remove(0);
                    }
                    self.status = devices;
                }
                Ok(Update::Done(audio)) => {
                    self.job = None;
                    self.last_audio = audio;
                    self.status.clear();
                    self.play();
                }
                Ok(Update::Error(e)) => {
                    self.stop();
                    self.error = e;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(_) => {
                    self.stop();
                    self.error = "Voice worker stopped".into();
                }
            }
        }
    }
    fn draw(&mut self, ui: &mut Ui) {
        let mut amplitude = 0.;
        if let Some(mic) = &self.mic {
            match mic.level() {
                Ok(v) => amplitude = v,
                Err(err) => {
                    self.stop();
                    self.error = err.to_string();
                }
            }
        } else if let Some(player) = &self.player {
            if let Some(v) = player.level() {
                amplitude = v;
            } else {
                self.player = None;
            }
        }
        let active = self.busy();
        if active {
            ui.ctx().request_repaint_after(Duration::from_millis(32));
        }
        let (rect, _) =
            ui.allocate_exact_size(Vec2::new(ui.available_width(), 80.), eg::Sense::hover());
        let bars = (rect.width() / 6.).floor().max(1.) as usize;
        if self.tick.is_none_or(|t| t.elapsed().as_millis() >= 30) {
            self.waveform.push_back(amplitude);
            while self.waveform.len() > bars {
                self.waveform.pop_front();
            }
            self.tick = Some(Instant::now());
        }
        let p = ui.painter();
        let dark = ui.visuals().dark_mode;
        p.rect_filled(
            rect,
            12,
            if dark {
                C::from_rgb(36, 40, 63)
            } else {
                C::from_rgb(241, 242, 255)
            },
        );
        let ink = if self.player.is_some() {
            if dark {
                MINT
            } else {
                C::from_rgb(0, 134, 109)
            }
        } else if dark {
            C::from_rgb(165, 155, 255)
        } else {
            ACC
        };
        let t = ui.input(|i| i.time) as f32;
        for i in 0..bars {
            let offset = i as f32 - (bars as f32 - 1.) / 2.;
            let age = (offset.abs() * 0.7) as usize;
            let level = if self.job.is_some() {
                0.15 + 0.09 * (t * 6. - offset * 0.25).cos()
            } else if active {
                self.waveform.iter().rev().nth(age).copied().unwrap_or(0.)
            } else {
                0.
            };
            let h = 1.7 + level * 32. * (1. - 0.9 * offset.abs() / bars as f32);
            let center = rect.center() + eg::vec2(offset * 6., 0.);
            p.rect_filled(
                eg::Rect::from_center_size(center, eg::vec2(3.5, 2. * h)),
                2,
                if active {
                    ink
                } else {
                    ink.gamma_multiply(0.45)
                },
            );
        }
    }
}
fn choose(db: &Manager, ui: &mut Ui, title_text: &str, id: &mut String, models: &[Spec]) -> bool {
    let prior = id.clone();
    if !models.iter().any(|s| s.id == *id) {
        *id = models.first().map(|s| s.id.clone()).unwrap_or_default();
    }
    ui.horizontal(|ui| {
        if let Some(spec) = models.iter().find(|s| s.id == *id) {
            brand::show(ui, &spec.path, id);
        }
        ui.strong(title_text);
    });
    eg::ComboBox::from_id_salt(title_text)
        .width((ui.available_width() - 10.).max(100.))
        .selected_text(if id.is_empty() {
            "No model installed".to_string()
        } else {
            chat_header::title_for(id)
        })
        .show_ui(ui, |ui| {
            for s in models {
                ui.selectable_value(id, s.id.clone(), format!("{}   /   {}", s.id, s.backend));
            }
        });
    if let Ok(slot) = db.get(id) {
        let state = slot.status.lock().unwrap().clone();
        let preferred = slot.spec.lock().unwrap().backend.clone();
        label(
            ui,
            format!(
                "{} · {}",
                state.phase,
                execution(&preferred, if slot.ready() { &state.actual } else { "" })
            ),
        );
    }
    prior != *id
}
impl App {
    pub(in super::super) fn leave_audio(&mut self) {
        if self.tab != 4 && self.audio.voice.busy() {
            self.audio.voice.stop();
        }
    }
    pub(super) fn conversation(&mut self, ui: &mut Ui) {
        let (_, lang, _) = LANGUAGES[self.audio.language];
        let db = self.db.clone();
        let mut chats = vec![];
        let mut ears = vec![];
        for slot in db.list() {
            let spec = slot.spec.lock().unwrap().clone();
            match spec.task {
                Task::Chat => chats.push(spec),
                Task::Whisper if lang == "en" || !english_only(&spec) => ears.push(spec),
                _ => {}
            }
        }
        for group in [&mut chats, &mut ears] {
            group.sort_by_key(|s| match s.backend.as_str() {
                "NPU"
                    if s.path
                        .join("openvino_text_embeddings_per_layer_model.xml")
                        .is_file() =>
                {
                    3
                }
                "NPU" => 0,
                "Auto"
                    if !s
                        .path
                        .extension()
                        .is_some_and(|e| e.eq_ignore_ascii_case("gguf")) =>
                {
                    1
                }
                _ => 2,
            });
        }
        let v = &mut self.audio.voice;
        v.poll();
        let mut open = None;
        panel(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                title(ui, "Voice conversation");
                right(ui, |ui| {
                    if ui
                        .add_enabled(!v.busy(), Button::new("New conversation"))
                        .clicked()
                    {
                        v.reset();
                    }
                });
            });
            ui.add_enabled_ui(!v.busy(), |ui| {
                ui.columns(2, |cols| {
                    choose(
                        &db,
                        &mut cols[0],
                        "Speech recognition",
                        &mut v.recognition,
                        &ears,
                    );
                    choose(&db, &mut cols[1], "Reply model", &mut v.chat, &chats);
                });
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut v.muted, "Text reply only");
                    if !v.muted {
                        label(ui, "Local system voice");
                    }
                });
            });
            if chats.iter().any(|s| {
                s.id == v.chat
                    && s.backend == "NPU"
                    && s.path
                        .join("openvino_text_embeddings_per_layer_model.xml")
                        .is_file()
            }) {
                label(ui,"Gemma 4 • NPU compatibility mode. The first reply may take longer while the model loads.");
            }
            v.draw(ui);
            let ready = !v.recognition.is_empty() && !v.chat.is_empty();
            let mut submit = None;
            ui.horizontal_wrapped(|ui|{
                if let Some(mic)=&v.mic{
                    let elapsed=mic.seconds();
                    ui.colored_label(if ui.visuals().dark_mode{C::LIGHT_RED}else{C::DARK_RED},format!("Recording  {:02} / 60 s",elapsed as u32));
                    if primary(ui,"Stop and send") || elapsed>=60.{
                        submit=v.mic.take().map(|m|m.finish());
                    }
                    if ui.button("Cancel").clicked(){submit=None;v.stop();}
                }else if v.busy(){
                    if v.player.is_some(){ui.strong("Speaking");}else{label(ui,&v.status);}
                    if ui.button("Stop").clicked(){v.stop();}
                }else{
                    let record=ui.add_enabled(ready,Button::new(Text::new("      Start microphone").color(C::WHITE)).fill(ACC).corner_radius(8));
                    let center=record.rect.left_center()+eg::vec2(16.,-2.);
                    let pen=ui.painter();
                    pen.rect_filled(eg::Rect::from_center_size(center,eg::vec2(6.,10.)),3,C::WHITE);
                    let stroke=Stroke::new(1.4_f32,C::WHITE);
                    pen.add(eg::Shape::line((0..=12).map(|i|center+eg::vec2(0.,1.)+Vec2::angled(i as f32*std::f32::consts::PI/12.)*6.).collect(),stroke));
                    pen.line_segment([center+eg::vec2(0.,7.),center+eg::vec2(0.,10.)],stroke);
                    if record.clicked(){
                        v.error.clear();
                        v.waveform.clear();
                        match Mic::start(){
                            Ok(m)=>v.mic=Some(m),
                            Err(e)=>v.error=format!("Microphone unavailable. Check microphone permissions in system settings. {e:#}"),
                        }
                    }
                    if ui.add_enabled(ready,Button::new("Ask from WAV")).clicked(){
                        if let Some(path)=rfd::FileDialog::new().add_filter("WAV",&["wav"]).pick_file(){
                            submit=Some((||->Result<_>{ensure!(fs::metadata(&path)?.len()<=32*1024*1024,"WAV exceeds 32 MiB");Ok(fs::read(path)?)})());
                        }
                    }
                    if v.last_audio.is_some() && ui.button("Replay").clicked(){v.play();}
                }
            });
            if let Some(result) = submit {
                match result {
                    Err(e) => v.error = e.to_string(),
                    Ok(wav) => {
                        v.last_audio = None;
                        v.error.clear();
                        v.waveform.clear();
                        let req = Turn {
                            recognition: v.recognition.clone(),
                            chat: v.chat.clone(),
                            language: lang,
                            previous: v.history.last().cloned(),
                            wav,
                            muted: v.muted,
                        };
                        let (tx, rx) = mpsc::channel();
                        v.job = Some(rx);
                        v.cancelled = Arc::default();
                        let cancel = v.cancelled.clone();
                        let db = db.clone();
                        std::thread::spawn(move || {
                            if let Err(e) = turn(&db, req, &tx, &cancel) {
                                let _ = tx.send(Update::Error(format!("{e:#}")));
                            }
                        });
                    }
                }
            }
            if !v.error.is_empty() {
                ui.label(Text::new(&v.error).color(ui.visuals().error_fg_color));
            }
            if !ready {
                label(ui, "Add a Whisper model and a chat model below to start.");
            } else {
                label(ui,"Local recording • Stops and sends after 60 s • Leaving Audio cancels recording");
            }
            if !v.history.is_empty() {
                ui.separator();
                eg::ScrollArea::vertical()
                    .id_salt("voice-turns")
                    .max_height(180.)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for (heard, reply) in &v.history {
                            label(ui, format!("You   /   {heard}"));
                            ui.add(eg::Label::new(reply).wrap().selectable(true));
                            ui.add_space(6.);
                        }
                    });
            }
        });
        if !v.busy() {
            panel(ui, |ui| {
                title(
                    ui,
                    &format!("Recommended for {}", LANGUAGES[self.audio.language].0),
                );
                label(
                    ui,
                    if cfg!(windows) {
                        "Choose NPU or Auto when saving each model. Speech is read by the operating system."
                    } else {
                        "Whisper needs a local OpenVINO runtime. Use a GGUF chat model with Metal."
                    },
                );
                let chat = if cfg!(windows) {
                    "OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov"
                } else {
                    "bartowski/SmolLM2-135M-Instruct-GGUF"
                };
                let mut choices: Vec<_> = recommendations(lang)
                    .into_iter()
                    .filter(|(repo, _)| repo.contains("whisper"))
                    .map(|(repo, caption)| (caption, repo))
                    .collect();
                choices.push(("Chat", chat));
                if cfg!(windows) {
                    choices.push(("Chat", "OpenVINO/gemma-4-E2B-it-int4-cw-ov"));
                    choices.push(("Chat", hub::GEMMA_12B));
                    choices.push(("Chat", "OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov"));
                }
                for (kind, repo) in choices {
                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        brand::show(ui, Path::new(""), repo);
                        ui.strong(repo);
                        label(
                            ui,
                            if repo.contains("whisper") {
                                if repo.contains(".en-") {
                                    "English only"
                                } else {
                                    "Multilingual"
                                }
                            } else {
                                kind
                            },
                        );
                        right(ui, |ui| {
                            if recommended(
                                ui,
                                &db,
                                repo,
                                if repo.contains("whisper") {
                                    &mut v.recognition
                                } else {
                                    &mut v.chat
                                },
                            ) {
                                open = Some(repo);
                            }
                        });
                    });
                }
            });
        }
        if let Some(repo) = open {
            self.tab = 2;
            self.device = if repo.ends_with("GGUF") {
                hub::Device::Gpu
            } else {
                hub::Device::Npu
            };
            self.search.clear();
            self.results = None;
            self.category = hub::Category::All;
            self.discover(repo.into());
        }
    }
}

#[cfg(windows)]
#[test]
#[ignore = "Requires Intel NPU, Whisper, LFM2.5, English and Turkish system voices"]
fn npu_conversation() -> Result<()> {
    let root =
        PathBuf::from(std::env::var_os("NEXUS_AUDIO_FIXTURES").context("Missing model fixtures")?);
    let home = tempfile::tempdir()?;
    let db = Manager::open(
        home.path().to_owned(),
        Runtime::new(runtime::python(home.path())?),
    )?;
    for (id, path) in [
        ("stt", "whisper-base-fp16-ov"),
        ("chat", "LFM2.5-1.2B-Instruct-int4-gq-ov"),
    ] {
        let path = if id == "chat" {
            std::env::var_os("NEXUS_TEST_CHAT")
                .map(PathBuf::from)
                .unwrap_or_else(|| root.join(path))
        } else {
            root.join(path)
        };
        let mut s = Spec::from_path(path);
        s.id = id.into();
        s.backend = if id == "chat" && std::env::var_os("NEXUS_TEST_CHAT_CPU").is_some() {
            "CPU"
        } else {
            "NPU"
        }
        .into();
        db.fixture(s)?;
    }
    for (lang, sentence) in [
        ("tr", "Türkiye'nin başkenti neresidir?"),
        ("en", "What is the capital of France?"),
    ] {
        let wav = sound::speak(sentence, lang)?;
        let (tx, rx) = mpsc::channel();
        turn(
            &db,
            Turn {
                recognition: "stt".into(),
                chat: "chat".into(),
                language: lang,
                previous: None,
                wav,
                muted: false,
            },
            &tx,
            &AtomicBool::new(false),
        )?;
        drop(tx);
        let mut spoken = false;
        for u in rx {
            match u {
                Update::Answer(q, a, devices) => {
                    println!("{lang} {devices} {q} => {a}");
                    assert!(devices.contains("Speech • NPU"));
                    assert!(devices.contains(
                        if std::env::var_os("NEXUS_TEST_CHAT_CPU").is_some() {
                            "Chat • CPU"
                        } else {
                            "Chat • NPU"
                        }
                    ));
                    if std::env::var_os("NEXUS_TEST_CAPITALS").is_some() {
                        assert!(a.to_lowercase().contains(if lang == "tr" {
                            "ankara"
                        } else {
                            "paris"
                        }));
                    }
                    assert!(!q.is_empty() && !a.is_empty());
                }
                Update::Done(Some(bytes)) => {
                    let levels = sound::envelope(&bytes)?;
                    assert!(levels.iter().any(|v| *v > 0.1));
                    assert!(rodio::Decoder::new_wav(std::io::Cursor::new(bytes)).is_ok());
                    spoken = true;
                }
                _ => {}
            }
        }
        assert!(spoken);
    }
    Ok(())
}

#[test]
fn changing_inputs_keeps_history_until_explicit_reset() {
    let mut v = Voice::default();
    v.history.push(("hello".into(), "hi".into()));
    v.stop();
    assert_eq!(v.history.len(), 1);
    v.reset();
    assert!(v.history.is_empty());
}
