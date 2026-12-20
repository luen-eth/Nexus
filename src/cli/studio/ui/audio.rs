mod sound;
mod voice;
use super::*;

const LANGUAGES: [(&str, &str, &str); 5] = [
    (
        "English",
        "en",
        "English • Try saying “The next train leaves at seven.”",
    ),
    (
        "Русский",
        "ru",
        "Русский • «Следующий поезд отправляется в семь часов.»",
    ),
    (
        "Français",
        "fr",
        "Français • «Le prochain train part à sept heures.»",
    ),
    (
        "Deutsch",
        "de",
        "Deutsch • „Der nächste Zug fährt um sieben Uhr ab.“",
    ),
    (
        "Türkçe",
        "tr",
        "Türkçe • “Bir sonraki tren saat yedide kalkıyor.”",
    ),
];

#[derive(Default)]
pub(super) struct Audio {
    voice: voice::Voice,
    pub id: String,
    language: usize,
    file: Option<PathBuf>,
    prompt: String,
    pub output: String,
    pub running: bool,
}

fn recommended(ui: &mut Ui, db: &Manager, repo: &str, selected: &mut String) -> bool {
    let folder = repo.replace('/', "--").to_ascii_lowercase();
    let name = repo.rsplit('/').next().unwrap_or(repo);
    let mut installed = vec![];
    for slot in db.list() {
        let spec = slot.spec.lock().unwrap();
        if spec
            .path
            .to_string_lossy()
            .to_ascii_lowercase()
            .contains(&folder)
            || spec.id.eq_ignore_ascii_case(name)
        {
            installed.push(spec.id.clone());
        }
    }
    if installed.contains(selected) {
        label(ui, "Selected");
    } else if let Some(id) = installed.first() {
        if ui.button("Use installed").clicked() {
            *selected = id.clone();
        }
    } else {
        return ui.button("Get model").clicked();
    }
    false
}
fn recommendations(lang: &str) -> Vec<(&'static str, &'static str)> {
    let recommendation = match lang {
        "ru" => "Russian • выберите для русской речи",
        "fr" => "French • conseillé pour la transcription en français",
        "de" => "German • für deutsche Sprache empfohlen",
        "tr" => "Turkish • Türkçe konuşma için önerilen model",
        _ => "English • multilingual alternative",
    };
    let mut models = vec![
        ("OpenVINO/whisper-base-fp16-ov", recommendation),
        ("OpenVINO/whisper-small-fp16-ov", "Larger • multilingual"),
        (
            "OpenVINO/whisper-tiny-fp16-ov",
            "Lightweight • multilingual",
        ),
    ];
    if lang == "en" {
        models.insert(0, ("OpenVINO/whisper-base.en-fp16-ov", "English only"));
        models.push((
            "llmware/speech-t5-tts-ov",
            "Text to speech • CPU recommended",
        ));
    }
    models
}
fn request(file: &Path, lang: &str, english_only: bool) -> Result<Value> {
    ensure!(
        !english_only || lang == "en",
        "Choose a multilingual Whisper model for this language."
    );
    ensure!(
        fs::metadata(file)?.len() <= 32 * 1024 * 1024,
        "WAV exceeds 32 MiB"
    );
    let wav = fs::read(file)?;
    ensure!(
        wav.starts_with(b"RIFF") && wav.get(8..12) == Some(b"WAVE"),
        "Choose a PCM WAV file."
    );
    let mut data = json!({"audio":STANDARD.encode(wav)});
    if !english_only {
        data["language"] = json!(lang);
    }
    Ok(data)
}
impl App {
    pub(super) fn audio_page(&mut self, ui: &mut Ui) {
        ui.add_enabled_ui(!self.audio.running && !self.audio.voice.busy(), |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut self.audio.voice.files, false, "Voice chat");
                ui.selectable_value(&mut self.audio.voice.files, true, "Audio files");
            });
            ui.horizontal_wrapped(|ui| {
                ui.strong("Language");
                for (i, (name, _, _)) in LANGUAGES.iter().enumerate() {
                    if ui
                        .selectable_value(&mut self.audio.language, i, *name)
                        .changed()
                    {
                        self.audio.output.clear();
                        self.audio.voice.stop();
                    }
                }
            });
        });
        let (_, lang, desc) = LANGUAGES[self.audio.language];
        label(ui, desc);
        if !self.audio.voice.files {
            self.conversation(ui);
            return;
        }
        let models: Vec<_> = self
            .db
            .list()
            .into_iter()
            .filter_map(|slot| {
                let spec = slot.spec.lock().unwrap().clone();
                (matches!(spec.task, Task::Whisper | Task::Speech)
                    && (lang == "en"
                        || (spec.task == Task::Whisper && !voice::english_only(&spec))))
                .then_some((spec, slot))
            })
            .collect();
        if !models.iter().any(|(spec, _)| spec.id == self.audio.id) {
            self.audio.id = models
                .first()
                .map(|(s, _)| s.id.clone())
                .unwrap_or_default();
        }
        panel(ui, |ui| {
            title(ui, "Audio studio");
            ui.add_enabled_ui(!self.audio.running,|ui|{
                ui.separator();
                if models.is_empty(){
                    label(ui,"Choose a model below, download it and save it to your library.");
                    return;
                }
                eg::ComboBox::from_id_salt("audio-model").width(300.).selected_text(&self.audio.id).show_ui(ui,|ui|{
                    for (spec,_) in &models{
                        if ui.selectable_value(&mut self.audio.id,spec.id.clone(),&spec.id).changed(){self.audio.output.clear();}
                    }
                });
                let Some((spec,slot))=models.iter().find(|(s,_)|s.id==self.audio.id) else{return};
                let state=slot.status.lock().unwrap().clone();
                let stt=spec.task==Task::Whisper;
                let only_en=spec.path.to_string_lossy().to_ascii_lowercase().contains(".en-") || spec.path.file_name().is_some() && spec.id.contains(".en.");
                ui.horizontal_wrapped(|ui|{
                    brand::show(ui,&spec.path,&spec.id);
                    ui.strong(if stt {"Speech to text"}else{"Text to speech"});
                    label(ui,format!("{}   /   {}",execution(&spec.backend,if slot.ready(){&state.actual}else{""}),state.phase));
                    if slot.ready(){
                        if ui.button("Unload").clicked(){self.manage(slot.clone(),false)}
                    }else if state.phase!="Loading"{
                        if primary(ui,"Load"){self.manage(slot.clone(),true)}
                        #[cfg(windows)]
                        if stt && !spec.backend.eq_ignore_ascii_case("NPU") && ui.button("Use NPU").on_hover_text("Save NPU as the model backend and load it").clicked(){
                            let mut updated=spec.clone();
                            updated.backend="NPU".into();
                            match self.db.register(updated){
                                Ok(s)=>self.manage(s,true),
                                Err(e)=>self.notice=e.to_string(),
                            }
                        }
                    }
                });
                if !state.error.is_empty(){label(ui,&state.error);}
                if stt {
                    label(ui,"16-bit PCM WAV • mono or stereo • up to 32 MiB");
                    ui.horizontal_wrapped(|ui|{
                        if ui.button("Choose WAV").clicked(){
                            if let Some(file)=rfd::FileDialog::new().add_filter("WAV",&["wav"]).pick_file(){
                                self.audio.file=Some(file);self.audio.output.clear();
                            }
                        }
                        if let Some(file)=&self.audio.file{label(ui,file.file_name().unwrap_or_default().to_string_lossy());}
                    });
                    if only_en && lang!="en" {label(ui,"English-only model. Choose multilingual Whisper below.");return;}
                } else {
                    if lang!="en" { label(ui,"SpeechT5 is recommended for English. For other languages, check the model card."); }
                    ui.add(eg::TextEdit::multiline(&mut self.audio.prompt).desired_width(f32::INFINITY).hint_text("Type a sentence to synthesize"));
                }
                let ready=if stt{self.audio.file.is_some()}else{!self.audio.prompt.trim().is_empty()};
                if ui.add_enabled(ready && state.phase!="Loading",Button::new(if stt{"Transcribe WAV"}else{"Generate and save WAV"})).clicked(){
                    let dest=if stt{None}else{
                        let Some(p)=rfd::FileDialog::new().set_file_name("speech.wav").save_file() else{return};
                        Some(p)
                    };
                    let file=self.audio.file.clone();
                    let prompt=self.audio.prompt.clone();
                    let slot=slot.clone();
                    self.audio.running=true;
                    self.audio.output.clear();
                    self.job("Running audio model…",move|db|{
                        let run=||->Result<String>{
                            let input=if stt{request(file.as_deref().context("Choose a WAV file")?,lang,only_en)?}else{json!({"input":prompt})};
                            if !slot.ready(){db.load(&slot)?;}
                            let result=db.infer(&slot,input,|_|true)?;
                            if let Some(p)=dest{
                                fs::write(&p,STANDARD.decode(result["audio"].as_str().context("No audio returned")?)?)?;
                                Ok(format!("Saved {}",p.display()))
                            }else{ Ok(result["text"].as_str().context("No transcript returned")?.to_owned()) }
                        };
                        Ok(Event::Audio(run().map_err(|e|e.to_string())))
                    });
                }
            });
            if self.audio.running {
                ui.spinner();
            }
            if !self.audio.output.is_empty() {
                ui.separator();
                ui.horizontal(|ui| {
                    title(ui, "Result");
                    if ui.small_button("Copy").clicked() {
                        ui.ctx().copy_text(self.audio.output.clone());
                    }
                });
                ui.add(eg::Label::new(&self.audio.output).wrap().selectable(true));
            }
        });
        panel(ui, |ui| {
            let (language, lang, _) = LANGUAGES[self.audio.language];
            title(ui, &format!("Recommended for {language}"));
            if cfg!(target_os = "macos") {
                label(ui, "Audio models require a local OpenVINO environment.");
            }
            for (repo, description) in recommendations(lang) {
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    brand::show(ui, Path::new(""), repo);
                    ui.vertical(|ui| {
                        ui.set_max_width((ui.available_width() - 140.).max(150.));
                        ui.strong(repo);
                        label(ui, description);
                    });
                    right(ui, |ui| {
                        if recommended(ui, &self.db, repo, &mut self.audio.id) {
                            self.tab = 2;
                            self.device = hub::Device::Npu;
                            self.category = hub::Category::Audio;
                            self.search.clear();
                            self.results = None;
                            self.discover(repo.into());
                        }
                    });
                });
            }
        });
    }
}

#[test]
fn audio_languages() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("test.wav");
    fs::write(&path, b"RIFF0000WAVE").unwrap();
    for (_, lang, _) in LANGUAGES {
        assert_eq!(request(&path, lang, false).unwrap()["language"], lang);
        assert_eq!(request(&path, lang, true).is_ok(), lang == "en");
        assert_eq!(
            recommendations(lang)
                .iter()
                .any(|(id, _)| id.contains(".en-")),
            lang == "en"
        );
    }
}

#[cfg(windows)]
#[test]
#[ignore = "Requires Intel NPU, OpenVINO, Whisper base and the JFK test fixture"]
fn audio_npu() -> Result<()> {
    let fixtures =
        PathBuf::from(std::env::var_os("NEXUS_AUDIO_FIXTURES").context("Missing fixtures")?);
    let home = tempfile::tempdir()?;
    let db = Manager::open(
        home.path().to_owned(),
        Runtime::new(runtime::python(home.path())?),
    )?;
    let mut spec = Spec::from_path(fixtures.join("whisper-base-fp16-ov"));
    spec.backend = "NPU".into();
    let slot = db.fixture(spec)?;
    db.load(&slot)?;
    assert!(slot.status.lock().unwrap().actual.contains("NPU"));
    let out = db.infer(
        &slot,
        request(&fixtures.join("jfk.wav"), "en", false)?,
        |_| true,
    )?;
    assert!(out["text"].as_str().unwrap_or_default().contains("country"));
    slot.unload(true);
    Ok(())
}
impl Audio {
    pub(super) fn open_file(&mut self, id: String) {
        self.id = id;
        self.voice.files = true;
    }
}
