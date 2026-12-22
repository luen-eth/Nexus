use super::*;
use image::ImageReader;
use std::io::Cursor;
type Progress = Mutex<(usize, usize)>;

fn generation_stage(loading: bool, step: usize, total: usize) -> (String, Option<f32>) {
    if loading {
        return ("Loading and compiling model".into(), None);
    }
    if step == 0 || total == 0 {
        return ("Processing prompt and first step".into(), None);
    }
    if step >= total {
        return ("Decoding image".into(), None);
    }
    (
        format!("Denoising • {step} / {total}"),
        Some(step as f32 / total as f32),
    )
}

#[derive(Default)]
pub(super) struct Images {
    generate: bool,
    modes: [Workspace; 2],
}
#[derive(Default)]
struct Workspace {
    model: String,
    prompt: String,
    preview: Option<Preview>,
    job: Option<mpsc::Receiver<Result<Output>>>,
    status: String,
    started: Option<Instant>,
    step: Arc<Progress>,
    cancel: Arc<AtomicBool>,
}
struct Preview {
    bytes: Vec<u8>,
    dimensions: (u32, u32),
    texture: eg::TextureHandle,
    boxes: Vec<Value>,
}
struct Output {
    image: Option<Vec<u8>>,
    objects: Vec<Value>,
    summary: String,
}
impl Images {
    pub(super) fn running(&self) -> bool {
        self.modes.iter().any(|w| w.job.is_some())
    }
    pub(super) fn select(&mut self, task: Task, id: String) {
        self.generate = task == Task::Image;
        let view = &mut self.modes[self.generate as usize];
        if view.job.is_none() && !id.is_empty() {
            view.model = id;
        }
    }
}
fn decode(bytes: &[u8]) -> Result<(eg::ColorImage, (u32, u32))> {
    let reader = || ImageReader::new(Cursor::new(bytes)).with_guessed_format();
    let (w, h) = reader()?.into_dimensions()?;
    ensure!(
        u64::from(w) * u64::from(h) <= 25_000_000,
        "Choose an image up to 25 megapixels"
    );
    let img = reader()?
        .decode()?
        .thumbnail(1600.min(w), 1600.min(h))
        .to_rgba8();
    Ok((
        eg::ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], &img),
        (w, h),
    ))
}
impl Preview {
    fn new(ctx: &eg::Context, bytes: Vec<u8>) -> Result<Self> {
        let (pixels, dimensions) = decode(&bytes)?;
        let texture = ctx.load_texture("image-preview", pixels, eg::TextureOptions::LINEAR);
        Ok(Self {
            bytes,
            dimensions,
            texture,
            boxes: vec![],
        })
    }
    fn show(&self, ui: &mut Ui) {
        let size = self.texture.size_vec2();
        let scale = (ui.available_width() / size.x).min(420. / size.y).min(1.);
        let rect = ui.image((self.texture.id(), size * scale)).rect;
        if self.boxes.is_empty() {
            return;
        }
        let (w, h) = self.dimensions;
        for obj in &self.boxes {
            let b = &obj["box"];
            let point = |i: usize| {
                rect.min
                    + eg::vec2(
                        rect.width() * b[i].as_f64().unwrap_or_default() as f32 / w as f32,
                        rect.height() * b[i + 1].as_f64().unwrap_or_default() as f32 / h as f32,
                    )
            };
            let area = eg::Rect::from_two_pos(point(0), point(2)).intersect(rect);
            if !area.is_positive() {
                continue;
            }
            let p = ui.painter().with_clip_rect(rect);
            p.rect_stroke(area, 3, Stroke::new(2.0_f32, MINT), eg::StrokeKind::Inside);
            let name = format!(
                "{} {:.0}%",
                obj["label"].as_str().unwrap_or("Object"),
                100. * obj["confidence"].as_f64().unwrap_or_default()
            );
            let galley = p.layout_no_wrap(name, eg::FontId::proportional(13.), C::WHITE);
            let pos = eg::pos2(
                area.left().min(rect.right() - galley.size().x - 8.),
                (area.top() - galley.size().y - 4.).max(rect.top()),
            );
            p.rect_filled(
                eg::Rect::from_min_size(pos, galley.size() + eg::vec2(8., 4.)),
                3,
                NAV,
            );
            p.galley(pos + eg::vec2(4., 2.), galley, C::WHITE);
        }
    }
}
fn run(
    db: &Manager,
    id: String,
    task: Task,
    input: Value,
    step: &Progress,
    cancel: &AtomicBool,
) -> Result<Output> {
    let slot = db.get(&id)?;
    ensure!(
        slot.spec.lock().unwrap().task == task,
        "Choose a compatible model"
    );
    if !slot.ready() {
        db.load(&slot)?
    }
    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
    let output = db.infer(&slot, input, |chunk| {
        if let Some((i, total)) = chunk.split_once('/') {
            if let (Ok(i), Ok(n)) = (i.parse::<usize>(), total.parse::<usize>()) {
                *step.lock().unwrap() = (i.min(n), n);
            }
        }
        !cancel.load(Ordering::Relaxed)
    });
    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
    let result = output?;
    let device = slot.status.lock().unwrap().actual.clone();
    let (image, objects, summary) = if task == Task::Image {
        (
            Some(STANDARD.decode(result["image"].as_str().context("Missing PNG")?)?),
            vec![],
            String::from("Generated image"),
        )
    } else {
        let objects = result["objects"]
            .as_array()
            .context("Missing detections")?
            .clone();
        let summary = format!("Objects found • {}", objects.len());
        (None, objects, summary)
    };
    Ok(Output {
        image,
        objects,
        summary: format!("{id}   /   {device}   /   {summary}"),
    })
}
impl App {
    pub(super) fn image_page(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.images.generate, false, "Object detection");
            ui.selectable_value(&mut self.images.generate, true, "Text to image");
        });
        ui.add_space(10.);
        let generate = self.images.generate;
        let (task, repo) = if generate {
            (Task::Image, "OpenVINO/stable-diffusion-v1-5-int8-ov")
        } else {
            (Task::Detect, "webml/yolov8n")
        };
        let ids: Vec<_> = self
            .db
            .list()
            .iter()
            .filter_map(|slot| {
                let s = slot.spec.lock().unwrap();
                (s.task == task).then(|| s.id.clone())
            })
            .collect();
        let view = &mut self.images.modes[generate as usize];
        if let Some(result) = view.job.as_ref().and_then(|rx| match rx.try_recv() {
            Ok(out) => Some(out),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(_) => Some(Err(anyhow::anyhow!("Image worker stopped"))),
        }) {
            view.job = None;
            view.status = result
                .and_then(|out| {
                    if let Some(bytes) = out.image {
                        view.preview = Some(Preview::new(ui.ctx(), bytes)?)
                    }
                    if let Some(p) = &mut view.preview {
                        p.boxes = out.objects;
                    }
                    Ok(out.summary)
                })
                .unwrap_or_else(|e| format!("{e:#}"));
        }
        let mut download = false;
        panel(ui, |ui| {
            title(
                ui,
                if generate {
                    "Generate an image"
                } else {
                    "Find objects in a photo"
                },
            );
            if ids.is_empty() {
                label(
                    ui,
                    format!("Add {repo} to your library to run this test locally."),
                );
                if !generate && view.preview.is_some() {
                    label(
                        ui,
                        "Photo ready · Get the model, then select Detect objects.",
                    );
                }
                download = primary(ui, "Get required model");
            } else {
                if !ids.contains(&view.model) {
                    view.model = ids[0].clone();
                }
                ui.add_enabled_ui(view.job.is_none(), |ui| {
                    ui.horizontal_wrapped(|ui| {
                        if let Ok(slot) = self.db.get(&view.model) {
                            let spec = slot.spec.lock().unwrap().clone();
                            let state = slot.status.lock().unwrap().clone();
                            brand::show(ui, &spec.path, &spec.id);
                            if view.job.is_none() {
                                let device = if slot.ready() {
                                    execution(&spec.backend, &state.actual)
                                } else {
                                    format!("Target {}", spec.backend)
                                };
                                label(ui, device);
                            }
                        }
                        if generate {
                            label(ui, "512 × 512 PNG   /   20 steps");
                        }
                    });
                    eg::ComboBox::from_id_salt("image-model")
                        .width(ui.available_width())
                        .selected_text(&view.model)
                        .show_ui(ui, |ui| {
                            for id in &ids {
                                ui.selectable_value(&mut view.model, id.clone(), id);
                            }
                        });
                });
            }
            ui.add_space(6.);
            ui.add_enabled_ui(view.job.is_none(), |ui| {
                if generate {
                    ui.strong("Image description");
                    let field = ui.add(
                        eg::TextEdit::multiline(&mut view.prompt)
                            .margin(9)
                            .background_color(ui.visuals().faint_bg_color)
                            .desired_width(f32::INFINITY)
                            .desired_rows(3)
                            .hint_text("Describe a scene, lighting and style…"),
                    );
                    ui.painter().rect_stroke(
                        field.rect,
                        6,
                        Stroke::new(
                            if field.has_focus() { 2_f32 } else { 1_f32 },
                            if field.has_focus() {
                                ACC
                            } else {
                                ui.visuals().weak_text_color()
                            },
                        ),
                        eg::StrokeKind::Outside,
                    );
                    if view.job.is_none() {
                        label(ui, "First generation may take several minutes");
                    }
                }
                ui.horizontal_wrapped(|ui| {
                    if !generate && ui.button("Choose photo").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Image", &["jpeg", "jpg", "png"])
                            .pick_file()
                        {
                            view.preview = None;
                            view.status = (|| -> Result<String> {
                                ensure!(
                                    fs::metadata(&path)?.len() <= 32 * 1024 * 1024,
                                    "Choose an image up to 32 MiB"
                                );
                                view.preview = Some(Preview::new(ui.ctx(), fs::read(&path)?)?);
                                Ok(path
                                    .file_name()
                                    .unwrap_or_default()
                                    .to_string_lossy()
                                    .into_owned())
                            })()
                            .unwrap_or_else(|e| e.to_string());
                        }
                    }
                    let ready = !ids.is_empty()
                        && if generate {
                            !view.prompt.trim().is_empty()
                        } else {
                            view.preview.is_some()
                        };
                    if ui
                        .add_enabled_ui(ready, |ui| {
                            primary(
                                ui,
                                if generate {
                                    "Generate"
                                } else {
                                    "Detect objects"
                                },
                            )
                        })
                        .inner
                    {
                        let input = if generate {
                            json!({"prompt":view.prompt.trim()})
                        } else {
                            let p = view.preview.as_mut().unwrap();
                            p.boxes.clear();
                            json!({"image":STANDARD.encode(&p.bytes)})
                        };
                        if generate {
                            view.preview = None;
                        }
                        let db = self.db.clone();
                        let id = view.model.clone();
                        let (tx, rx) = mpsc::channel();
                        view.job = Some(rx);
                        view.started = Some(Instant::now());
                        view.step = Arc::new(Progress::new((0, 0)));
                        view.cancel = Arc::new(AtomicBool::new(false));
                        let step = view.step.clone();
                        let cancel = view.cancel.clone();
                        view.status.clear();
                        std::thread::spawn(move || {
                            let _ = tx.send(run(&db, id, task, input, &step, &cancel));
                        });
                    }
                    if let Some(p) = &view.preview {
                        if generate && ui.button("Save PNG").clicked() {
                            if let Some(dest) = rfd::FileDialog::new()
                                .set_file_name("nexus.png")
                                .save_file()
                            {
                                view.status = match fs::write(&dest, &p.bytes) {
                                    Ok(()) => format!("Saved {}", dest.display()),
                                    Err(e) => e.to_string(),
                                };
                            }
                        }
                        if ui.button("Clear").clicked() {
                            view.preview = None;
                            view.status.clear();
                        }
                    }
                });
            });
            if view.job.is_some() {
                let (step, total) = *view.step.lock().unwrap();
                let secs = view
                    .started
                    .map(|t| t.elapsed().as_secs())
                    .unwrap_or_default();
                let (device, loading) = self
                    .db
                    .get(&view.model)
                    .map(|slot| {
                        let requested = slot.spec.lock().unwrap().backend.clone();
                        let s = slot.status.lock().unwrap();
                        if s.phase == "Loading" || !slot.ready() {
                            (format!("Target {requested}"), true)
                        } else {
                            (execution(&requested, &s.actual), false)
                        }
                    })
                    .unwrap_or_default();
                let cancelling = view.cancel.load(Ordering::Relaxed);
                let (phase, fraction) = if cancelling {
                    (
                        if loading {
                            "Stopping after model preparation"
                        } else {
                            "Stopping after current step"
                        }
                        .to_string(),
                        None,
                    )
                } else if !generate {
                    ("Detecting objects".into(), None)
                } else {
                    generation_stage(loading, step, total)
                };
                ui.horizontal_wrapped(|ui| {
                    ui.spinner();
                    ui.label(format!(
                        "{device}   /   {phase}   /   {}:{:02}",
                        secs / 60,
                        secs % 60
                    ));
                    if generate
                        && !cancelling
                        && (total == 0 || step < total)
                        && ui.button("Cancel").clicked()
                    {
                        view.cancel.store(true, Ordering::Relaxed);
                    }
                });
                if let Some(value) = fraction {
                    ui.add(eg::ProgressBar::new(value).show_percentage());
                } else if generate && loading && !cancelling {
                    label(ui, "OpenVINO prepares the model on the CPU. Accelerator use may stay at 0% until inference starts.");
                }
                ui.ctx().request_repaint_after(Duration::from_millis(200));
            }
            if !view.status.is_empty() {
                ui.label(&view.status);
            }
        });
        if let Some(preview) = &view.preview {
            panel(ui, |ui| preview.show(ui));
        }
        if download {
            self.tab = 2;
            self.device = hub::Device::Npu;
            self.category = hub::Category::Image;
            self.discover(repo.into());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generation_percent_requires_measured_steps() {
        assert_eq!(generation_stage(true, 0, 0).1, None);
        assert_ne!(
            generation_stage(true, 0, 0).0,
            generation_stage(false, 0, 0).0
        );
        assert_eq!(generation_stage(false, 0, 20).1, None);
        assert_eq!(generation_stage(false, 1, 0).1, None);
        assert_eq!(generation_stage(false, 7, 21).1, Some(1.0 / 3.0));
        assert_eq!(generation_stage(false, 21, 21).1, None);
    }
    #[test]
    fn preview_limits_and_modes() -> Result<()> {
        assert!(decode(b"not a photo").is_err());
        let mut png = Cursor::new(Vec::new());
        image::RgbImage::new(1800, 900).write_to(&mut png, image::ImageFormat::Png)?;
        let (preview, size) = decode(png.get_ref())?;
        assert_eq!(size, (1800, 900));
        assert_eq!(preview.size, [1600, 800]);
        let mut views = Images::default();
        views.select(Task::Image, "sd".into());
        views.select(Task::Detect, "yolo".into());
        assert_eq!(views.modes[0].model, "yolo");
        assert_eq!(views.modes[1].model, "sd");
        Ok(())
    }
    #[test]
    #[ignore = "Requires OpenVINO, YOLOv8n, bus.jpg and Stable Diffusion"]
    fn playground_models() -> Result<()> {
        let root =
            PathBuf::from(std::env::var_os("NEXUS_AUDIO_FIXTURES").context("Set fixture path")?);
        let home = tempfile::tempdir()?;
        let db = Manager::open(
            home.path().into(),
            Runtime::new(runtime::python(home.path())?),
        )?;
        for (path, task) in [
            ("yolov8n.onnx", Task::Detect),
            ("stable-diffusion-v1-5-int8-ov", Task::Image),
        ] {
            let mut spec = Spec::from_path(root.join(path));
            assert_eq!(spec.task, task);
            spec.backend = "CPU".into();
            let id = spec.id.clone();
            let slot = db.fixture(spec)?;
            let step = Progress::new((0, 0));
            let cancel = AtomicBool::new(false);
            if task == Task::Detect {
                let photo = fs::read(root.join("bus.jpg"))?;
                decode(&photo)?;
                let output = run(
                    &db,
                    id,
                    task,
                    json!({"image":STANDARD.encode(photo)}),
                    &step,
                    &cancel,
                )?;
                assert!(output
                    .objects
                    .iter()
                    .any(|o| o["label"] == "bus" && o["box"][2].as_i64() > o["box"][0].as_i64()));
            } else {
                let output = run(
                    &db,
                    id,
                    task,
                    json!({"prompt":"A green tree in a meadow"}),
                    &step,
                    &cancel,
                )?;
                let (done, total) = *step.lock().unwrap();
                assert!(total > 0 && done == total);
                assert_eq!(decode(&output.image.unwrap())?.1, (512, 512));
            }
            slot.unload(true);
        }
        Ok(())
    }
}
